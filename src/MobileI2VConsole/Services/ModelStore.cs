using Microsoft.Maui.Storage;
using MobileI2V.Core;

namespace MobileI2VConsole.Services;

public sealed record ModelStoreState(bool Ready, string? Directory, ModelManifest? Manifest, string Message);

public interface IModelStore
{
    ModelStoreState State { get; }
    /// <summary>
    /// Locates a complete model set. Search order:
    /// 1. app-specific external storage  …/Android/data/com.mobilei2v.console/files/models
    ///    (filled with `adb push`, no storage permission needed)
    /// 2. internal app storage  …/files/models  (extracted copy of bundled assets)
    /// 3. assets bundled in the APK under models/ (Resources/Raw/models) → extracted to 2.
    /// Never touches the network.
    /// </summary>
    Task<ModelStoreState> PrepareAsync(IProgress<string>? progress = null, CancellationToken ct = default);
}

public sealed class ModelStore : IModelStore
{
    private const string ManifestName = "models_manifest.json";
    private const string AssetPrefix = "models/";
    private readonly IFileService _files;

    public ModelStoreState State { get; private set; } = new(false, null, null, "Models not checked yet");

    public ModelStore(IFileService files) => _files = files;

    public static string? ExternalModelsDirectory()
    {
#if ANDROID
        var dir = Android.App.Application.Context.GetExternalFilesDir(null)?.AbsolutePath;
        return dir is null ? null : Path.Combine(dir, "models");
#else
        return null;
#endif
    }

    public async Task<ModelStoreState> PrepareAsync(IProgress<string>? progress = null, CancellationToken ct = default)
    {
        await _files.InitializeAsync();
        var problems = new List<string>();

        foreach (var dir in new[] { ExternalModelsDirectory(), _files.GetModelsDirectory() })
        {
            if (dir is null) continue;
            var st = TryDirectory(dir, problems);
            if (st is not null) return State = st;
        }

        // Bundled assets → internal storage (copied once; ~sizes of the model set).
        progress?.Report("Checking bundled models…");
        try
        {
            if (await FileSystem.AppPackageFileExistsAsync(AssetPrefix + ManifestName))
            {
                var target = _files.GetModelsDirectory();
                Directory.CreateDirectory(target);
                ModelManifest manifest;
                await using (var s = await FileSystem.OpenAppPackageFileAsync(AssetPrefix + ManifestName))
                    manifest = ModelManifest.Load(s);
                foreach (var (name, entry) in manifest.Files)
                {
                    ct.ThrowIfCancellationRequested();
                    var dst = Path.Combine(target, name);
                    if (File.Exists(dst) && new FileInfo(dst).Length == entry.Size) continue;
                    progress?.Report($"Extracting {name} ({entry.Size / 1_000_000} MB)…");
                    var tmp = dst + ".part";
                    await using (var src = await FileSystem.OpenAppPackageFileAsync(AssetPrefix + name))
                    await using (var o = File.Create(tmp))
                        await src.CopyToAsync(o, 1 << 20, ct);
                    File.Move(tmp, dst, overwrite: true);
                }
                await using (var src = await FileSystem.OpenAppPackageFileAsync(AssetPrefix + ManifestName))
                await using (var o = File.Create(Path.Combine(target, ManifestName)))
                    await src.CopyToAsync(o, ct);
                var st = TryDirectory(target, problems);
                if (st is not null) return State = st;
            }
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            problems.Add($"bundled models: {ex.Message}");
        }

        var hint = $"No complete model set found. Copy the converted models to:\n{ExternalModelsDirectory() ?? "(external storage unavailable)"}";
        if (problems.Count > 0) hint += "\n\n" + string.Join("\n", problems);
        return State = new ModelStoreState(false, null, null, hint);
    }

    private static ModelStoreState? TryDirectory(string dir, List<string> problems)
    {
        var manifestPath = Path.Combine(dir, ManifestName);
        if (!File.Exists(manifestPath)) return null;
        try
        {
            var manifest = ModelManifest.Load(manifestPath);
            var bad = manifest.FindMissingOrTruncated(dir);
            if (bad.Count > 0)
            {
                problems.Add($"{dir}: missing or incomplete files: {string.Join(", ", bad.Take(6))}{(bad.Count > 6 ? "…" : "")}");
                return null;
            }
            var presets = string.Join(", ", manifest.Presets.Select(p => p.Name).Distinct());
            return new ModelStoreState(true, dir, manifest, $"Models ready ({presets})\n{dir}");
        }
        catch (Exception ex)
        {
            problems.Add($"{manifestPath}: {ex.Message}");
            return null;
        }
    }
}
