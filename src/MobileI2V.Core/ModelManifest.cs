using System.Text.Json;
using System.Text.Json.Serialization;

namespace MobileI2V.Core;

/// <summary>models_manifest.json written by scripts/convert/export_all.py.</summary>
public sealed class ModelManifest
{
    [JsonPropertyName("format")] public int Format { get; set; }
    [JsonPropertyName("official_repo_commit")] public string? OfficialRepoCommit { get; set; }
    [JsonPropertyName("vae_scaling_factor")] public double VaeScalingFactor { get; set; }
    [JsonPropertyName("trained_frame_count")] public int TrainedFrameCount { get; set; }
    [JsonPropertyName("presets")] public List<PresetEntry> Presets { get; set; } = new();
    [JsonPropertyName("files")] public Dictionary<string, FileEntry> Files { get; set; } = new();

    public static ModelManifest Load(string path)
    {
        using var s = File.OpenRead(path);
        return Load(s);
    }

    public static ModelManifest Load(Stream s)
    {
        var m = JsonSerializer.Deserialize(s, ManifestJsonContext.Default.ModelManifest)
                ?? throw new InvalidDataException("empty manifest");
        if (m.Format != 1) throw new InvalidDataException($"unsupported manifest format {m.Format}");
        return m;
    }

    public PresetEntry? Find(string name, string orientation) =>
        Presets.FirstOrDefault(p => p.Name == name && p.Orientation == orientation);

    /// <summary>Checks that every file the manifest lists exists with the recorded size.</summary>
    public List<string> FindMissingOrTruncated(string dir)
    {
        var bad = new List<string>();
        foreach (var (name, f) in Files)
        {
            var path = Path.Combine(dir, name);
            if (!File.Exists(path) || new FileInfo(path).Length != f.Size) bad.Add(name);
        }
        return bad;
    }
}

public sealed class PresetEntry
{
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("orientation")] public string Orientation { get; set; } = "landscape";
    [JsonPropertyName("latent_h")] public int LatentH { get; set; }
    [JsonPropertyName("latent_w")] public int LatentW { get; set; }
    [JsonPropertyName("pixel_h")] public int PixelH { get; set; }
    [JsonPropertyName("pixel_w")] public int PixelW { get; set; }
    [JsonPropertyName("out_h")] public int OutH { get; set; }
    [JsonPropertyName("out_w")] public int OutW { get; set; }
    [JsonPropertyName("vae_encoder")] public string VaeEncoder { get; set; } = "";
    [JsonPropertyName("frames")] public Dictionary<string, FrameEntry> Frames { get; set; } = new();

    public IEnumerable<int> FrameCounts => Frames.Keys.Select(int.Parse).OrderBy(x => x);
}

public sealed class FrameEntry
{
    [JsonPropertyName("transformer_fp32")] public string? TransformerFp32 { get; set; }
    [JsonPropertyName("transformer_int8")] public string? TransformerInt8 { get; set; }
    [JsonPropertyName("vae_decoder")] public string VaeDecoder { get; set; } = "";
}

public sealed class FileEntry
{
    [JsonPropertyName("size")] public long Size { get; set; }
    [JsonPropertyName("sha256")] public string? Sha256 { get; set; }
}

[JsonSerializable(typeof(ModelManifest))]
internal partial class ManifestJsonContext : JsonSerializerContext { }
