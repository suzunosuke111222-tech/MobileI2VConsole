using Microsoft.Maui.Storage;
using System.Collections.ObjectModel;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using MobileI2VConsole.Models;
using MobileI2VConsole.Services;

namespace MobileI2VConsole.ViewModels;

public partial class HomeViewModel : ObservableObject
{
    private readonly IMediaPickerService _mediaPicker;
    private readonly IModelStore _store;

    [ObservableProperty] private string? selectedImagePath;
    [ObservableProperty] private ImageSource? imagePreview;
    [ObservableProperty] [NotifyPropertyChangedFor(nameof(HasNoImage))] private bool hasImage;
    public bool HasNoImage => !HasImage;
    [ObservableProperty] private bool modelsReady;
    [ObservableProperty] private bool isChecking;
    [ObservableProperty] private string modelStatusText = "Checking models…";

    // Options (filled from the model manifest)
    public ObservableCollection<string> Presets { get; } = new();
    public ObservableCollection<string> FrameCounts { get; } = new();
    public string[] Orientations { get; } = new[] { "auto", "landscape", "portrait" };
    public string[] Fits { get; } = new[] { "cover", "stretch" };
    public string[] Samplers { get; } = new[] { "flow_euler", "distilled2" };
    public string[] Backends { get; } = new[] { "cpu", "nnapi", "nnapi-fp16" };
    public string[] Precisions { get; } = new[] { "auto", "int8", "fp32" };

    [ObservableProperty] private string? selectedPreset;
    [ObservableProperty] private string? selectedFrames;
    [ObservableProperty] private string selectedOrientation = "auto";
    [ObservableProperty] private string selectedFit = "cover";
    [ObservableProperty] private string selectedSampler = "flow_euler";
    [ObservableProperty] private string selectedBackend = "cpu";
    [ObservableProperty] private string selectedPrecision = "auto";
    [ObservableProperty] private double steps = 30;
    [ObservableProperty] private double flowScore = 2.0;
    [ObservableProperty] private string seedText = "42";
    [ObservableProperty] private string externalModelsPath = ModelStore.ExternalModelsDirectory() ?? "";

    public bool IsStepsEnabled => SelectedSampler == "flow_euler";
    public string StepsLabel => SelectedSampler == "flow_euler" ? $"Steps: {(int)Steps}" : "Steps: 2 (fixed schedule)";
    public string FlowScoreLabel => $"Flow score (motion): {FlowScore:F1}";

    partial void OnSelectedSamplerChanged(string value)
    {
        OnPropertyChanged(nameof(IsStepsEnabled));
        OnPropertyChanged(nameof(StepsLabel));
    }

    partial void OnStepsChanged(double value) => OnPropertyChanged(nameof(StepsLabel));
    partial void OnFlowScoreChanged(double value) => OnPropertyChanged(nameof(FlowScoreLabel));

    partial void OnSelectedPresetChanged(string? value) => RefreshFrameCounts();

    public HomeViewModel(IMediaPickerService mediaPicker, IModelStore store)
    {
        _mediaPicker = mediaPicker;
        _store = store;
        _ = CheckModelsAsync();
    }

    partial void OnSelectedImagePathChanged(string? value)
    {
        HasImage = value != null && File.Exists(value);
        ImagePreview = HasImage ? ImageSource.FromFile(value!) : null;
    }

    [RelayCommand]
    private async Task CheckModelsAsync()
    {
        if (IsChecking) return;
        IsChecking = true;
        ModelStatusText = "Checking models…";
        try
        {
            var progress = new Progress<string>(s => ModelStatusText = s);
            var state = await _store.PrepareAsync(progress);
            ModelsReady = state.Ready;
            ModelStatusText = state.Message;
            Presets.Clear();
            if (state.Manifest != null)
            {
                foreach (var name in state.Manifest.Presets.Select(p => p.Name).Distinct())
                    Presets.Add(name);
                SelectedPreset = Presets.Contains("360p") ? "360p" : Presets.FirstOrDefault();
            }
            RefreshFrameCounts();
        }
        catch (Exception ex)
        {
            ModelsReady = false;
            ModelStatusText = $"Model check failed: {ex.Message}";
        }
        finally
        {
            IsChecking = false;
        }
    }

    private void RefreshFrameCounts()
    {
        var manifest = _store.State.Manifest;
        FrameCounts.Clear();
        if (manifest == null || SelectedPreset == null) return;
        var counts = manifest.Presets.Where(p => p.Name == SelectedPreset)
            .SelectMany(p => p.FrameCounts).Distinct().OrderBy(x => x);
        foreach (var c in counts) FrameCounts.Add(c.ToString());
        SelectedFrames = FrameCounts.Contains("17") ? "17" : FrameCounts.LastOrDefault();
    }

    [RelayCommand]
    private async Task PickImageAsync()
    {
        var result = await _mediaPicker.PickImageAsync();
        if (result != null) SelectedImagePath = await CopyToCacheAsync(result);
    }

    [RelayCommand]
    private async Task CaptureImageAsync()
    {
        var result = await _mediaPicker.CaptureImageAsync();
        if (result != null) SelectedImagePath = await CopyToCacheAsync(result);
    }

    private static async Task<string> CopyToCacheAsync(FileResult file)
    {
        // Content URIs from the photo picker are not always plain file paths.
        var dst = Path.Combine(FileSystem.CacheDirectory, "input" + Path.GetExtension(file.FileName));
        await using var src = await file.OpenReadAsync();
        await using var o = File.Create(dst);
        await src.CopyToAsync(o);
        return dst;
    }

    [RelayCommand]
    private async Task GenerateAsync()
    {
        if (!HasImage)
        {
            await Shell.Current.DisplayAlert("No image", "Please select an image first.", "OK");
            return;
        }
        if (!ModelsReady || SelectedPreset == null || SelectedFrames == null)
        {
            await Shell.Current.DisplayAlert("Models not ready", ModelStatusText, "OK");
            return;
        }
        if (!ulong.TryParse(SeedText, out var seed)) seed = (ulong)Random.Shared.NextInt64();

        var request = new GenerationRequest
        {
            ImagePath = SelectedImagePath!,
            Preset = SelectedPreset,
            Orientation = SelectedOrientation,
            Fit = SelectedFit,
            FrameCount = int.Parse(SelectedFrames),
            Sampler = SelectedSampler,
            Steps = (int)Math.Round(Steps),
            FlowScore = (float)FlowScore,
            Seed = seed,
            Backend = SelectedBackend,
            Precision = SelectedPrecision,
        };
        await Shell.Current.GoToAsync("generation", new Dictionary<string, object>
        {
            ["Request"] = JsonSerializer.Serialize(request),
        });
    }
}
