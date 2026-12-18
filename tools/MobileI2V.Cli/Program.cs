using System.Globalization;
using System.Text.Json;
using MobileI2V.Core;

// Usage:
//   MobileI2V.Cli --models DIR --raw-input input.rgb --preset 256p [--orientation landscape]
//                 [--frames 17] [--sampler flow_euler|distilled2] [--steps 30] [--flow-score 2]
//                 [--seed 42] [--precision fp32|int8|auto] [--backend cpu] --out DIR
var a = ParseArgs(args);
string Get(string k, string d) => a.TryGetValue(k, out var v) ? v : d;

var modelsDir = Get("models", "");
var manifest = ModelManifest.Load(Path.Combine(modelsDir, "models_manifest.json"));
var options = new GenerationOptions
{
    Preset = Get("preset", "256p"),
    Orientation = Get("orientation", "landscape"),
    Frames = int.Parse(Get("frames", "17"), CultureInfo.InvariantCulture),
    Sampler = Get("sampler", "flow_euler") == "distilled2" ? SamplerKind.Distilled2 : SamplerKind.FlowEuler,
    Steps = int.Parse(Get("steps", "30"), CultureInfo.InvariantCulture),
    FlowScore = float.Parse(Get("flow-score", "2.0"), CultureInfo.InvariantCulture),
    Seed = ulong.Parse(Get("seed", "42"), CultureInfo.InvariantCulture),
    Precision = Get("precision", "fp32") switch { "int8" => Precision.Int8, "auto" => Precision.Auto, _ => Precision.Fp32 },
    Backend = Get("backend", "cpu") switch { "nnapi" => Backend.Nnapi, "nnapi-fp16" => Backend.NnapiFp16, _ => Backend.Cpu },
    Threads = int.Parse(Get("threads", "0"), CultureInfo.InvariantCulture),
};

var pipeline = new I2VPipeline(modelsDir, manifest);
var preset = pipeline.ResolvePreset(options);
var rgb = File.ReadAllBytes(Get("raw-input", ""));
var outDir = Get("out", "cli_out");
Directory.CreateDirectory(outDir);

var progress = new Progress<PipelineProgress>(p => Console.WriteLine($"[{p.Overall:P0}] {p.Stage}"));
var result = pipeline.Generate(rgb, options, progress, CancellationToken.None);

// RGB dump in the same layout as run_pipeline.py (frames.rgb)
using (var fs = File.Create(Path.Combine(outDir, "frames.rgb")))
{
    foreach (var f in result.FramesRgba)
        for (int i = 0; i < f.Length; i += 4) { fs.WriteByte(f[i]); fs.WriteByte(f[i + 1]); fs.WriteByte(f[i + 2]); }
}
using (var fs = File.Create(Path.Combine(outDir, "final_latent.f32")))
{
    var bytes = new byte[result.FinalLatent.Length * 4];
    Buffer.BlockCopy(result.FinalLatent, 0, bytes, 0, bytes.Length);
    fs.Write(bytes);
}
var meta = new Dictionary<string, object>
{
    ["width"] = result.Width, ["height"] = result.Height, ["frames"] = result.FramesRgba.Length,
    ["pixel_h"] = preset.PixelH, ["pixel_w"] = preset.PixelW,
    ["log"] = result.Log, ["seconds"] = result.Seconds,
};
File.WriteAllText(Path.Combine(outDir, "meta.json"), JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));
foreach (var l in result.Log) Console.WriteLine(l);
return 0;

static Dictionary<string, string> ParseArgs(string[] args)
{
    var d = new Dictionary<string, string>();
    for (int i = 0; i < args.Length; i++)
    {
        if (!args[i].StartsWith("--")) throw new ArgumentException($"unexpected argument {args[i]}");
        var key = args[i][2..];
        if (i + 1 >= args.Length || args[i + 1].StartsWith("--")) throw new ArgumentException($"missing value for {args[i]}");
        d[key] = args[++i];
    }
    return d;
}
