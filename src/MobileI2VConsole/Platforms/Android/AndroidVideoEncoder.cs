using Android.Media;
using Java.Nio;
using MobileI2VConsole.Services;
using AImage = Android.Media.Image;

namespace MobileI2VConsole.Platforms.Android;

/// <summary>
/// H.264/MP4 encoder on Android MediaCodec + MediaMuxer (hardware encoder, offline).
///
/// Changes vs. the previous version:
/// * uses COLOR_FormatYUV420Flexible + MediaCodec.GetInputImage(), i.e. honours the
///   encoder's real plane layout / row stride / pixel stride instead of assuming a
///   TI-specific format (0x7F000100) and a packed buffer,
/// * fixes the swapped U/V order of the old NV12 writer,
/// * adds the track on INFO_OUTPUT_FORMAT_CHANGED and uses the non-deprecated
///   GetInputBuffer/GetOutputBuffer API,
/// * BT.601 limited range with 2×2 chroma averaging.
/// </summary>
public class AndroidVideoEncoder : IVideoEncoder
{
    public Task<string> EncodeFramesAsync(byte[][] frames, string outputPath, int width, int height, int fps,
        IProgress<double>? progress = null, CancellationToken ct = default)
        => Task.Run(() => Encode(frames, outputPath, width, height, fps, progress, ct), ct);

    private static string Encode(byte[][] frames, string outputPath, int width, int height, int fps,
        IProgress<double>? progress, CancellationToken ct)
    {
        if (frames.Length == 0) throw new ArgumentException("At least one frame is required");
        if ((width & 1) != 0 || (height & 1) != 0) throw new ArgumentException("width/height must be even");
        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
        if (File.Exists(outputPath)) File.Delete(outputPath);

        var mime = MediaFormat.MimetypeVideoAvc;
        var format = MediaFormat.CreateVideoFormat(mime, width, height);
        format.SetInteger(MediaFormat.KeyColorFormat, (int)MediaCodecCapabilities.Formatyuv420flexible);
        format.SetInteger(MediaFormat.KeyBitRate, Math.Max(1_000_000, width * height * fps / 4));
        format.SetInteger(MediaFormat.KeyFrameRate, fps);
        format.SetInteger(MediaFormat.KeyIFrameInterval, 1);

        var codec = MediaCodec.CreateEncoderByType(mime)
                    ?? throw new InvalidOperationException("No H.264 encoder available");
        MediaMuxer? muxer = null;
        try
        {
            codec.Configure(format, null, null, MediaCodecConfigFlags.Encode);
            codec.Start();
            muxer = new MediaMuxer(outputPath, MuxerOutputType.Mpeg4);
            int track = -1;
            bool muxerStarted = false, inputDone = false, outputDone = false;
            int next = 0, written = 0;
            long frameUs = 1_000_000L / fps;
            var info = new MediaCodec.BufferInfo();

            while (!outputDone)
            {
                ct.ThrowIfCancellationRequested();
                if (!inputDone)
                {
                    int inIdx = codec.DequeueInputBuffer(10_000);
                    if (inIdx >= 0)
                    {
                        long pts = next * frameUs;
                        if (next < frames.Length)
                        {
                            int capacity = codec.GetInputBuffer(inIdx)!.Capacity();
                            using var image = codec.GetInputImage(inIdx)
                                              ?? throw new InvalidOperationException("Encoder has no Image input");
                            WriteYuv(image, frames[next], width, height);
                            codec.QueueInputBuffer(inIdx, 0, capacity, pts, 0);
                            next++;
                        }
                        else
                        {
                            codec.QueueInputBuffer(inIdx, 0, 0, pts, MediaCodecBufferFlags.EndOfStream);
                            inputDone = true;
                        }
                    }
                }

                int outIdx = codec.DequeueOutputBuffer(info, 10_000);
                if (outIdx == (int)MediaCodecInfoState.OutputFormatChanged)
                {
                    if (muxerStarted) throw new InvalidOperationException("format changed twice");
                    track = muxer.AddTrack(codec.OutputFormat);
                    muxer.Start();
                    muxerStarted = true;
                }
                else if (outIdx >= 0)
                {
                    var buf = codec.GetOutputBuffer(outIdx)!;
                    if ((info.Flags & MediaCodecBufferFlags.CodecConfig) != 0) info.Size = 0;
                    if (info.Size > 0)
                    {
                        if (!muxerStarted) throw new InvalidOperationException("muxer not started");
                        buf.Position(info.Offset);
                        buf.Limit(info.Offset + info.Size);
                        muxer.WriteSampleData(track, buf, info);
                        written++;
                        progress?.Report(Math.Min(1.0, (double)written / frames.Length));
                    }
                    codec.ReleaseOutputBuffer(outIdx, false);
                    if ((info.Flags & MediaCodecBufferFlags.EndOfStream) != 0) outputDone = true;
                }
            }
            muxer.Stop();
        }
        finally
        {
            try { codec.Stop(); } catch { }
            codec.Release();
            muxer?.Release();
        }
        if (!File.Exists(outputPath) || new FileInfo(outputPath).Length == 0)
            throw new InvalidOperationException("Video encoding failed: no output");
        return outputPath;
    }

    private static void WriteYuv(AImage image, byte[] rgba, int w, int h)
    {
        var planes = image.GetPlanes()!;
        int cw = w / 2, ch = h / 2;
        // --- luma ---
        var yPlane = planes[0];
        var yBuf = yPlane.Buffer!;
        var row = new byte[Math.Max(w, cw * 2)];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int s = (y * w + x) * 4;
                row[x] = (byte)((66 * rgba[s] + 129 * rgba[s + 1] + 25 * rgba[s + 2] + 128 + 4096) >> 8);
            }
            yBuf.Position(y * yPlane.RowStride);
            if (yPlane.PixelStride == 1) yBuf.Put(row, 0, w);
            else for (int x = 0; x < w; x++) yBuf.Put(y * yPlane.RowStride + x * yPlane.PixelStride, (sbyte)row[x]);
        }
        // --- chroma (2x2 average) ---
        var u = new byte[cw * ch];
        var v = new byte[cw * ch];
        for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++)
        {
            int r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++)
            {
                int s = ((2 * y + dy) * w + 2 * x + dx) * 4;
                r += rgba[s]; g += rgba[s + 1]; b += rgba[s + 2];
            }
            r = (r + 2) >> 2; g = (g + 2) >> 2; b = (b + 2) >> 2;
            u[y * cw + x] = (byte)Math.Clamp((-38 * r - 74 * g + 112 * b + 128 + 32768) >> 8, 0, 255);
            v[y * cw + x] = (byte)Math.Clamp((112 * r - 94 * g - 18 * b + 128 + 32768) >> 8, 0, 255);
        }
        var uPlane = planes[1];
        var vPlane = planes[2];
        var uBuf = uPlane.Buffer!;
        var vBuf = vPlane.Buffer!;
        if (uPlane.PixelStride == 1 && vPlane.PixelStride == 1)
        {
            WritePlanar(uBuf, uPlane.RowStride, u, cw, ch);
            WritePlanar(vBuf, vPlane.RowStride, v, cw, ch);
            return;
        }
        if (uPlane.PixelStride == 2 && vPlane.PixelStride == 2 && uPlane.RowStride == vPlane.RowStride)
        {
            // Semi-planar: find out whether V follows U (NV12) or U follows V (NV21).
            bool nv12 = Aliases(uBuf, 1, vBuf, 0);
            bool nv21 = !nv12 && Aliases(vBuf, 1, uBuf, 0);
            if (nv12 || nv21)
            {
                var (first, second, buf) = nv12 ? (u, v, uBuf) : (v, u, vBuf);
                int stride = uPlane.RowStride;
                for (int y = 0; y < ch; y++)
                {
                    for (int x = 0; x < cw; x++)
                    {
                        row[2 * x] = first[y * cw + x];
                        row[2 * x + 1] = second[y * cw + x];
                    }
                    buf.Position(y * stride);
                    // the last byte of the last row may lie beyond this view's limit
                    int len = Math.Min(2 * cw, buf.Limit() - y * stride);
                    buf.Put(row, 0, len);
                }
                if (2 * cw > (nv12 ? uBuf : vBuf).Limit() - (ch - 1) * stride)
                {
                    var other = nv12 ? vBuf : uBuf;
                    var otherArr = nv12 ? v : u;
                    other.Put((ch - 1) * stride + 2 * (cw - 1), (sbyte)otherArr[ch * cw - 1]);
                }
                return;
            }
        }
        // Generic fallback (slow, element-wise).
        for (int y = 0; y < ch; y++)
        for (int x = 0; x < cw; x++)
        {
            uBuf.Put(y * uPlane.RowStride + x * uPlane.PixelStride, (sbyte)u[y * cw + x]);
            vBuf.Put(y * vPlane.RowStride + x * vPlane.PixelStride, (sbyte)v[y * cw + x]);
        }
    }

    /// <summary>True if a[ia] and b[ib] are the same memory byte.</summary>
    private static bool Aliases(ByteBuffer a, int ia, ByteBuffer b, int ib)
    {
        if (a.Limit() <= ia || b.Limit() <= ib) return false;
        a.Put(ia, (sbyte)0x5A);
        if (b.Get(ib) != 0x5A) return false;
        a.Put(ia, (sbyte)0x25);
        return b.Get(ib) == 0x25;
    }

    private static void WritePlanar(ByteBuffer buf, int stride, byte[] src, int cw, int ch)
    {
        for (int y = 0; y < ch; y++)
        {
            buf.Position(y * stride);
            buf.Put(src, y * cw, cw);
        }
    }
}
