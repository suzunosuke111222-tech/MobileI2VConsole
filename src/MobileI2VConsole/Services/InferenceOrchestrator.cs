using MobileI2V.Core;
using MobileI2VConsole.Models;
using SkiaSharp;

namespace MobileI2VConsole.Services;

public sealed record GeneratedVideo(byte[][] FramesRgba, int Width, int Height, IReadOnlyList<string> Log);

/// <summary>
/// App-side glue: decodes/resizes the picked image with SkiaSharp and runs
/// the shared C# pipeline (src/MobileI2V.Core). All computation is local.
/// </summary>
public class InferenceOrchestrator : IInferenceOrchestrator
{
    private readonly IModelStore _store;

    public InferenceOrchestrator(IModelStore store) => _store = store;

    public Task<GeneratedVideo> GenerateVideoAsync(GenerationRequest request,
        IProgress<GenerationProgress>? progress = null, CancellationToken ct = default)
    {
        return Task.Run(() =>
        {
            var state = _store.State;
            if (!state.Ready || state.Manifest is null || state.Directory is null)
                throw new InvalidOperationException(state.Message);

            using var bitmap = DecodeUpright(request.ImagePath);
            var orientation = request.Orientation == "auto"
                ? (bitmap.Height > bitmap.Width ? "portrait" : "landscape")
                : request.Orientation;
            var options = new GenerationOptions
            {
                Preset = request.Preset,
                Orientation = orientation,
                Frames = request.FrameCount,
                Sampler = request.Sampler == "distilled2" ? SamplerKind.Distilled2 : SamplerKind.FlowEuler,
                Steps = request.Steps,
                FlowScore = request.FlowScore,
                Seed = request.Seed,
                Backend = request.Backend switch { "nnapi" => Backend.Nnapi, "nnapi-fp16" => Backend.NnapiFp16, _ => Backend.Cpu },
                Precision = request.Precision switch { "fp32" => Precision.Fp32, "int8" => Precision.Int8, _ => Precision.Auto },
                Threads = request.Threads,
            };
            var pipeline = new I2VPipeline(state.Directory, state.Manifest);
            var preset = pipeline.ResolvePreset(options);
            var rgb = ToRgb(bitmap, preset.PixelW, preset.PixelH, request.Fit == "stretch");

            var p = new Progress<PipelineProgress>(x => progress?.Report(new GenerationProgress
            {
                StepName = x.Stage,
                OverallProgress = x.Overall * 0.95,
                CurrentFrame = x.Step,
                TotalFrames = x.TotalSteps,
            }));
            var result = pipeline.Generate(rgb, options, p, ct);
            return new GeneratedVideo(result.FramesRgba, result.Width, result.Height, result.Log);
        }, ct);
    }

    private static SKBitmap DecodeUpright(string path)
    {
        using var stream = File.OpenRead(path);
        using var codec = SKCodec.Create(stream) ?? throw new InvalidDataException("Unsupported image file.");
        var info = new SKImageInfo(codec.Info.Width, codec.Info.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        var raw = new SKBitmap(info);
        var res = codec.GetPixels(info, raw.GetPixels());
        if (res != SKCodecResult.Success && res != SKCodecResult.IncompleteInput)
            throw new InvalidDataException($"Image decode failed: {res}");

        // Apply EXIF orientation (camera photos are often stored rotated).
        var o = codec.EncodedOrigin;
        if (o == SKEncodedOrigin.TopLeft || o == SKEncodedOrigin.Default) return raw;
        bool swap = o is SKEncodedOrigin.LeftTop or SKEncodedOrigin.RightTop or SKEncodedOrigin.RightBottom or SKEncodedOrigin.LeftBottom;
        var outInfo = new SKImageInfo(swap ? raw.Height : raw.Width, swap ? raw.Width : raw.Height, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        var rotated = new SKBitmap(outInfo);
        using (var canvas = new SKCanvas(rotated))
        {
            canvas.SetMatrix(OriginMatrix(o, raw.Width, raw.Height));
            canvas.DrawBitmap(raw, 0, 0);
        }
        raw.Dispose();
        return rotated;
    }

    private static SKMatrix OriginMatrix(SKEncodedOrigin o, int w, int h) => o switch
    {
        SKEncodedOrigin.TopRight => new SKMatrix(-1, 0, w, 0, 1, 0, 0, 0, 1),
        SKEncodedOrigin.BottomRight => new SKMatrix(-1, 0, w, 0, -1, h, 0, 0, 1),
        SKEncodedOrigin.BottomLeft => new SKMatrix(1, 0, 0, 0, -1, h, 0, 0, 1),
        SKEncodedOrigin.LeftTop => new SKMatrix(0, 1, 0, 1, 0, 0, 0, 0, 1),
        SKEncodedOrigin.RightTop => new SKMatrix(0, -1, h, 1, 0, 0, 0, 0, 1),
        SKEncodedOrigin.RightBottom => new SKMatrix(0, -1, h, -1, 0, w, 0, 0, 1),
        SKEncodedOrigin.LeftBottom => new SKMatrix(0, 1, 0, -1, 0, w, 0, 0, 1),
        _ => SKMatrix.Identity,
    };

    /// <summary>Resize to exactly width×height (cover = scale to fill + centre crop) → RGB bytes.</summary>
    private static byte[] ToRgb(SKBitmap src, int width, int height, bool stretch)
    {
        var info = new SKImageInfo(width, height, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        using var dst = new SKBitmap(info);
        using (var canvas = new SKCanvas(dst))
        using (var image = SKImage.FromBitmap(src))
        {
            SKRect srcRect;
            if (stretch)
            {
                srcRect = new SKRect(0, 0, src.Width, src.Height);
            }
            else
            {
                float scale = Math.Max((float)width / src.Width, (float)height / src.Height);
                float cw = width / scale, ch = height / scale;
                float x0 = (src.Width - cw) / 2f, y0 = (src.Height - ch) / 2f;
                srcRect = new SKRect(x0, y0, x0 + cw, y0 + ch);
            }
            canvas.DrawImage(image, srcRect, new SKRect(0, 0, width, height),
                new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear), null);
        }
        var rgba = dst.GetPixelSpan();
        int rowBytes = dst.RowBytes;
        var rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            int s = y * rowBytes + x * 4, d = (y * width + x) * 3;
            rgb[d] = rgba[s]; rgb[d + 1] = rgba[s + 1]; rgb[d + 2] = rgba[s + 2];
        }
        return rgb;
    }
}
