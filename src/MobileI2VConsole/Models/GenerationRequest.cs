namespace MobileI2VConsole.Models;

/// <summary>
/// Input parameters for an image-to-video generation request (serialised
/// between pages, therefore plain strings/numbers only).
/// </summary>
public record GenerationRequest
{
    /// <summary>Local path to the input image file.</summary>
    public required string ImagePath { get; init; }

    /// <summary>Resolution preset name from the model manifest: 256p, 360p, 480p, 720p.</summary>
    public string Preset { get; init; } = "360p";

    /// <summary>"landscape" or "portrait"; "auto" = chosen from the image aspect ratio.</summary>
    public string Orientation { get; init; } = "auto";

    /// <summary>"cover" (scale + centre crop, default) or "stretch" (official script behaviour).</summary>
    public string Fit { get; init; } = "cover";

    /// <summary>9 or 17 (17 = training length of the released model).</summary>
    public int FrameCount { get; init; } = 17;

    /// <summary>Playback rate of the output file (official: 17).</summary>
    public int Fps { get; init; } = 17;

    /// <summary>"flow_euler" (official) or "distilled2".</summary>
    public string Sampler { get; init; } = "flow_euler";

    /// <summary>Number of flow-Euler steps (official default 30).</summary>
    public int Steps { get; init; } = 30;

    /// <summary>Motion strength conditioning (official test.sh: 2.0).</summary>
    public float FlowScore { get; init; } = 2.0f;

    public ulong Seed { get; init; } = 42;

    /// <summary>"cpu", "nnapi", "nnapi-fp16".</summary>
    public string Backend { get; init; } = "cpu";

    /// <summary>"auto", "fp32", "int8".</summary>
    public string Precision { get; init; } = "auto";

    public int Threads { get; init; } = 4;
}
