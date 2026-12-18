using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;

namespace MobileI2V.Core;

public enum Backend
{
    /// <summary>ONNX Runtime CPU execution provider.</summary>
    Cpu,
    /// <summary>NNAPI EP (fp32), unsupported ops fall back to the ORT CPU EP.</summary>
    Nnapi,
    /// <summary>NNAPI EP with relaxed fp16 computation.</summary>
    NnapiFp16,
}

public enum Precision
{
    /// <summary>int8 for CPU (smallest RAM), fp32 for NNAPI (NNAPI cannot run dynamic-quant ops).</summary>
    Auto,
    Fp32,
    Int8,
}

public sealed record GenerationOptions
{
    public string Preset { get; init; } = "360p";
    public string Orientation { get; init; } = "landscape";
    public int Frames { get; init; } = 17;
    public SamplerKind Sampler { get; init; } = SamplerKind.FlowEuler;
    /// <summary>Only used by <see cref="SamplerKind.FlowEuler"/> (official default 30).</summary>
    public int Steps { get; init; } = 30;
    /// <summary>Official test.sh uses 2.0.</summary>
    public float FlowScore { get; init; } = 2.0f;
    public ulong Seed { get; init; } = 42;
    public Backend Backend { get; init; } = Backend.Cpu;
    public Precision Precision { get; init; } = Precision.Auto;
    /// <summary>Intra-op threads (0 = ORT default). 4 = the big cores of Snapdragon 888.</summary>
    public int Threads { get; init; } = 4;
}

public sealed record PipelineProgress(string Stage, int Step, int TotalSteps, double Overall);

public sealed class GenerationOutput
{
    public required byte[][] FramesRgba { get; init; }
    public required int Width { get; init; }
    public required int Height { get; init; }
    public required float[] FinalLatent { get; init; }
    public Dictionary<string, double> Seconds { get; } = new();
    public List<string> Log { get; } = new();
}

/// <summary>
/// Image → video. Same algorithm as scripts/convert/run_pipeline.py:
/// noise → VAE encode (posterior sample) → N flow-Euler steps with the first
/// latent frame clamped to the image latent → Turbo-VAED decode.
/// Models are loaded one at a time and released before the next stage to keep
/// peak RAM at roughly the largest single model + its activations.
/// </summary>
public sealed class I2VPipeline
{
    private readonly string _dir;
    private readonly ModelManifest _manifest;

    public I2VPipeline(string modelsDirectory, ModelManifest manifest)
    {
        _dir = modelsDirectory;
        _manifest = manifest;
    }

    public PresetEntry ResolvePreset(GenerationOptions o) =>
        _manifest.Find(o.Preset, o.Orientation)
        ?? throw new InvalidOperationException($"preset {o.Preset}/{o.Orientation} is not in the model set");

    public GenerationOutput Generate(ReadOnlySpan<byte> rgb, GenerationOptions o,
        IProgress<PipelineProgress>? progress = null, CancellationToken ct = default)
    {
        var p = ResolvePreset(o);
        if (!p.Frames.TryGetValue(o.Frames.ToString(), out var fe))
            throw new InvalidOperationException($"{o.Frames} frames are not available for {p.Name} (available: {string.Join(",", p.FrameCounts)})");
        if (rgb.Length != p.PixelH * p.PixelW * 3)
            throw new ArgumentException($"input must be {p.PixelW}x{p.PixelH} RGB");

        int T = Spec.LatentFrames(o.Frames);
        int h = p.LatentH, w = p.LatentW, C = Spec.LatentChannels;
        int plane = h * w;
        var (timesteps, sigmas) = Schedules.Get(o.Sampler, o.Steps);
        int totalUnits = timesteps.Length + 2;
        var log = new List<string>();
        var sw = Stopwatch.StartNew();
        var rng = new SplitMixNormal(o.Seed);

        // 1. initial noise (same draw order as the official script / run_pipeline.py)
        var z = new float[C * T * plane];
        rng.FillNormal(z);

        // 2. VAE encoder → posterior sample of the first-frame latent
        progress?.Report(new("Encoding image", 0, totalUnits, 0));
        var image = Spec.ImageToTensor(rgb, p.PixelH, p.PixelW);
        float[] refLatent;
        using (var enc = CreateSession(p.VaeEncoder, o.Backend, o.Threads, log))
        {
            using var img = OrtValue.CreateTensorValueFromMemory(image, new long[] { 1, 3, 1, p.PixelH, p.PixelW });
            using var outs = Run(enc, new() { ["image"] = img }, new[] { "latent_mean", "latent_std" }, ct);
            var mean = outs.ElementAt(0).GetTensorDataAsSpan<float>();
            var std = outs.ElementAt(1).GetTensorDataAsSpan<float>();
            if (mean.Length != C * plane) throw new InvalidDataException($"encoder output {mean.Length} != {C * plane}");
            var eps = new float[mean.Length];
            rng.FillNormal(eps);
            refLatent = new float[mean.Length];
            for (int i = 0; i < refLatent.Length; i++) refLatent[i] = mean[i] + std[i] * eps[i];
        }
        image = null!;
        Trim();
        AddTime("encode", sw, log);
        ClampFirstFrame(z, refLatent, C, T, plane);

        // 3. transformer, flow-Euler
        var precision = o.Precision == Precision.Auto
            ? (o.Backend == Backend.Cpu ? Precision.Int8 : Precision.Fp32)
            : o.Precision;
        string trFile = precision == Precision.Int8
            ? fe.TransformerInt8 ?? fe.TransformerFp32 ?? throw new InvalidOperationException("no transformer")
            : fe.TransformerFp32 ?? fe.TransformerInt8 ?? throw new InvalidOperationException("no transformer");
        log.Add($"transformer: {trFile}");
        using (var tr = CreateSession(trFile, o.Backend, o.Threads, log))
        {
            var shape = new long[] { 1, C, T, h, w };
            var tsBuf = new float[1];
            var fsBuf = new[] { o.FlowScore };
            for (int i = 0; i < timesteps.Length; i++)
            {
                ct.ThrowIfCancellationRequested();
                progress?.Report(new($"Denoising {i + 1}/{timesteps.Length}", i + 1, totalUnits, (double)(i + 1) / totalUnits));
                tsBuf[0] = timesteps[i];
                using var lat = OrtValue.CreateTensorValueFromMemory(z, shape);
                using var tsv = OrtValue.CreateTensorValueFromMemory(tsBuf, new long[] { 1 });
                using var fsv = OrtValue.CreateTensorValueFromMemory(fsBuf, new long[] { 1 });
                using var outs = Run(tr, new() { ["latent"] = lat, ["timestep"] = tsv, ["flow_score"] = fsv },
                    new[] { "velocity" }, ct);
                var v = outs.ElementAt(0).GetTensorDataAsSpan<float>();
                if (v.Length != z.Length) throw new InvalidDataException("transformer output size mismatch");
                float delta = sigmas[i + 1] - sigmas[i];
                for (int j = 0; j < z.Length; j++) z[j] = z[j] + delta * v[j];
                ClampFirstFrame(z, refLatent, C, T, plane);
            }
        }
        Trim();
        AddTime("denoise", sw, log);

        // 4. Turbo-VAED decoder
        progress?.Report(new("Decoding video", totalUnits - 1, totalUnits, (double)(totalUnits - 1) / totalUnits));
        byte[][] frames;
        using (var dec = CreateSession(fe.VaeDecoder, o.Backend, o.Threads, log))
        {
            using var lat = OrtValue.CreateTensorValueFromMemory(z, new long[] { 1, C, T, h, w });
            using var outs = Run(dec, new() { ["latent"] = lat }, new[] { "video" }, ct);
            var shape = outs.ElementAt(0).GetTensorTypeAndShape().Shape;
            if (shape.Length != 5 || shape[1] != 3 || shape[2] != o.Frames || shape[3] != p.PixelH || shape[4] != p.PixelW)
                throw new InvalidDataException($"decoder output shape [{string.Join(",", shape)}]");
            frames = Spec.ToRgbaFrames(outs.ElementAt(0).GetTensorDataAsSpan<float>(), o.Frames, p.PixelH, p.PixelW, p.OutH, p.OutW);
        }
        Trim();
        AddTime("decode", sw, log);
        progress?.Report(new("Done", totalUnits, totalUnits, 1.0));

        var result = new GenerationOutput { FramesRgba = frames, Width = p.OutW, Height = p.OutH, FinalLatent = z };
        result.Log.AddRange(log);
        foreach (var l in log)
            if (l.StartsWith("time ")) { var parts = l.Split(' '); result.Seconds[parts[1]] = double.Parse(parts[2], System.Globalization.CultureInfo.InvariantCulture); }
        return result;
    }

    private static void ClampFirstFrame(float[] z, float[] refLatent, int C, int T, int plane)
    {
        for (int c = 0; c < C; c++)
            Array.Copy(refLatent, c * plane, z, c * T * plane, plane);
    }

    private static void AddTime(string stage, Stopwatch sw, List<string> log)
    {
        log.Add(FormattableString.Invariant($"time {stage} {sw.Elapsed.TotalSeconds:F2}"));
        sw.Restart();
    }

    private static void Trim()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }

    private static IDisposableReadOnlyCollection<OrtValue> Run(InferenceSession s, Dictionary<string, OrtValue> inputs,
        string[] outputs, CancellationToken ct)
    {
        using var ro = new RunOptions();
        using var reg = ct.Register(() => ro.Terminate = true);
        try
        {
            return s.Run(ro, inputs, outputs);
        }
        catch (OnnxRuntimeException) when (ct.IsCancellationRequested)
        {
            throw new OperationCanceledException(ct);
        }
    }

    private InferenceSession CreateSession(string file, Backend backend, int threads, List<string> log)
    {
        var path = Path.Combine(_dir, file);
        if (!File.Exists(path)) throw new FileNotFoundException($"model file missing: {file}", path);
        if (backend != Backend.Cpu)
        {
            try
            {
                using var so = SessionFactory.Options(backend, threads);
                var s = new InferenceSession(path, so);
                log.Add($"{file}: {backend}");
                return s;
            }
            catch (Exception ex)
            {
                log.Add($"{file}: {backend} failed ({ex.GetType().Name}: {ex.Message}); falling back to CPU");
            }
        }
        using var cpu = SessionFactory.Options(Backend.Cpu, threads);
        var session = new InferenceSession(path, cpu);
        log.Add($"{file}: CPU");
        return session;
    }
}

public static class SessionFactory
{
    public static SessionOptions Options(Backend backend, int threads)
    {
        var so = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            // Do not keep freed activation buffers around between stages.
            EnableCpuMemArena = false,
            EnableMemoryPattern = false,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
        };
        if (threads > 0) so.IntraOpNumThreads = threads;
        so.InterOpNumThreads = 1;
        // Weights are allocated outside the arena so they are returned to the OS on dispose.
        so.AddSessionConfigEntry("session.use_device_allocator_for_initializers", "1");
        switch (backend)
        {
            case Backend.Nnapi:
                so.AppendExecutionProvider_Nnapi(NnapiFlags.NNAPI_FLAG_USE_NONE);
                break;
            case Backend.NnapiFp16:
                so.AppendExecutionProvider_Nnapi(NnapiFlags.NNAPI_FLAG_USE_FP16);
                break;
        }
        return so;
    }
}
