namespace MobileI2V.Core;

/// <summary>
/// Constants, RNG and sampling schedules. Mirrors
/// scripts/convert/mobilei2v_onnx/spec.py exactly (checked by the CI parity test).
/// </summary>
public static class Spec
{
    public const int LatentChannels = 128;
    public const int SpatialCompression = 32;
    public const int TemporalCompression = 8;
    public const int TrainedFrameCount = 17;
    public static readonly int[] SupportedFrameCounts = { 9, 17 };

    public static int LatentFrames(int frames)
    {
        if (frames < 1 || (frames - 1) % TemporalCompression != 0)
            throw new ArgumentOutOfRangeException(nameof(frames), "frame count must be 1 + 8k");
        return (frames - 1) / TemporalCompression + 1;
    }

    /// <summary>uint8 RGB [H,W,3] → float [1,3,1,H,W] in [-1,1].</summary>
    public static float[] ImageToTensor(ReadOnlySpan<byte> rgb, int height, int width)
    {
        int plane = height * width;
        if (rgb.Length != plane * 3) throw new ArgumentException("rgb size mismatch");
        var x = new float[plane * 3];
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                float v = rgb[i * 3 + c] / 255f;
                x[c * plane + i] = (v - 0.5f) / 0.5f;
            }
        }
        return x;
    }

    /// <summary>[1,3,F,H,W] in [-1,1] → F RGBA frames cropped to outH×outW (official rounding).</summary>
    public static byte[][] ToRgbaFrames(ReadOnlySpan<float> video, int frames, int h, int w, int outH, int outW)
    {
        var result = new byte[frames][];
        int plane = h * w;
        for (int f = 0; f < frames; f++)
        {
            var dst = new byte[outH * outW * 4];
            for (int y = 0; y < outH; y++)
            {
                for (int x = 0; x < outW; x++)
                {
                    int o = (y * outW + x) * 4;
                    for (int c = 0; c < 3; c++)
                    {
                        float v = video[(c * frames + f) * plane + y * w + x];
                        if (!float.IsFinite(v)) throw new InvalidDataException("non-finite decoder output");
                        v = Math.Clamp(v, -1f, 1f);
                        v = (v + 1f) / 2f;
                        v = v * 255f + 0.5f;
                        v = Math.Clamp(v, 0f, 255f);
                        dst[o + c] = (byte)MathF.Floor(v);
                    }
                    dst[o + 3] = 255;
                }
            }
            result[f] = dst;
        }
        return result;
    }
}

/// <summary>SplitMix64 + Box-Muller. Same sequence as spec.SplitMixNormal (Python).</summary>
public sealed class SplitMixNormal
{
    private ulong _state;
    public SplitMixNormal(ulong seed) => _state = seed;

    private ulong NextU64()
    {
        unchecked
        {
            _state += 0x9E3779B97F4A7C15UL;
            ulong z = _state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
    }

    private double NextDouble() => (NextU64() >> 11) * (1.0 / 9007199254740992.0);

    public void FillNormal(Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i += 2)
        {
            double u1 = 1.0 - NextDouble();
            double u2 = NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            dst[i] = (float)(r * Math.Cos(theta));
            if (i + 1 < dst.Length) dst[i + 1] = (float)(r * Math.Sin(theta));
        }
    }
}

public enum SamplerKind
{
    /// <summary>Official: diffusers FlowMatchEulerDiscreteScheduler(shift=3), N steps (default 30).</summary>
    FlowEuler,
    /// <summary>2-step schedule of the official iOS demo (for a distilled checkpoint).</summary>
    Distilled2,
}

public static class Schedules
{
    /// <summary>Returns (timesteps[N], sigmas[N+1]); update x += (σ[i+1]-σ[i])·v.</summary>
    public static (float[] Timesteps, float[] Sigmas) Get(SamplerKind kind, int steps) => kind switch
    {
        SamplerKind.FlowEuler => FlowEulerOfficial(steps),
        SamplerKind.Distilled2 => (new[] { 1000f, 760f }, new[] { 1f, 0.76f, 0f }),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    public static (float[] Timesteps, float[] Sigmas) FlowEulerOfficial(int steps, double shift = 3.0, int numTrain = 1000)
    {
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps));
        double Shifted(double s) => shift * s / (1.0 + (shift - 1.0) * s);
        double start = Shifted(1.0) * numTrain;
        double stop = Shifted(1.0 / numTrain) * numTrain;
        var ts = new float[steps];
        var sg = new float[steps + 1];
        double step = steps > 1 ? (stop - start) / (steps - 1) : 0;
        for (int i = 0; i < steps; i++)
        {
            double t = (steps > 1 && i == steps - 1) ? stop : start + i * step; // numpy.linspace
            float s = (float)Shifted(t / numTrain);
            sg[i] = s;
            ts[i] = s * (float)numTrain;
        }
        sg[steps] = 0f;
        return (ts, sg);
    }
}
