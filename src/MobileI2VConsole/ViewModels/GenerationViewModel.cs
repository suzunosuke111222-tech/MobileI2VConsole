using System.Diagnostics;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using MobileI2VConsole.Models;
using MobileI2VConsole.Services;

namespace MobileI2VConsole.ViewModels;

[QueryProperty(nameof(Request), "Request")]
public partial class GenerationViewModel : ObservableObject
{
    private readonly IInferenceOrchestrator _orchestrator;
    private readonly IVideoEncoder _videoEncoder;
    private readonly IFileService _fileService;
    private CancellationTokenSource? _cts;

    [ObservableProperty] private string? request;
    [ObservableProperty] private string stepName = "Preparing…";
    [ObservableProperty] private double progress;
    [ObservableProperty] private string progressText = "";
    [ObservableProperty] private bool isRunning = true;
    [ObservableProperty] private bool isCompleted;
    [ObservableProperty] private string? resultPath;
    [ObservableProperty] private string? errorMessage;
    [ObservableProperty] private bool hasError;
    [ObservableProperty] private string details = "";

    public GenerationViewModel(IInferenceOrchestrator orchestrator, IVideoEncoder videoEncoder, IFileService fileService)
    {
        _orchestrator = orchestrator;
        _videoEncoder = videoEncoder;
        _fileService = fileService;
    }

    partial void OnRequestChanged(string? value)
    {
        if (value != null) _ = StartGenerationAsync();
    }

    partial void OnErrorMessageChanged(string? value) => HasError = !string.IsNullOrEmpty(value);

    private async Task StartGenerationAsync()
    {
        if (string.IsNullOrEmpty(Request)) return;
        _cts = new CancellationTokenSource();
        IsRunning = true;
        IsCompleted = false;
        ErrorMessage = null;
        var sw = Stopwatch.StartNew();
        try
        {
            var genRequest = JsonSerializer.Deserialize<GenerationRequest>(Request)
                             ?? throw new InvalidOperationException("Invalid generation request");
            var reporter = new Progress<GenerationProgress>(p =>
            {
                StepName = p.StepName;
                Progress = p.OverallProgress;
                ProgressText = $"{p.OverallProgress:P0} · {sw.Elapsed:mm\\:ss}";
            });

            var video = await _orchestrator.GenerateVideoAsync(genRequest, reporter, _cts.Token);
            Details = string.Join("\n", video.Log);

            StepName = "Encoding MP4";
            await _fileService.InitializeAsync();
            var outputPath = Path.Combine(_fileService.GetOutputDirectory(), $"video_{DateTime.Now:yyyyMMdd_HHmmss}.mp4");
            var encodeProgress = new Progress<double>(p => Progress = 0.95 + p * 0.05);
            ResultPath = await _videoEncoder.EncodeFramesAsync(video.FramesRgba, outputPath, video.Width, video.Height,
                genRequest.Fps, encodeProgress, _cts.Token);
            StepName = $"Done in {sw.Elapsed:mm\\:ss} ({video.Width}x{video.Height}, {video.FramesRgba.Length} frames)";
            Progress = 1;
            IsCompleted = true;
        }
        catch (OperationCanceledException)
        {
            ErrorMessage = "Generation was cancelled";
        }
        catch (Exception ex)
        {
            ErrorMessage = $"Generation failed: {ex.GetType().Name}: {ex.Message}";
        }
        finally
        {
            IsRunning = false;
            GC.Collect();
        }
    }

    [RelayCommand]
    private void Cancel()
    {
        _cts?.Cancel();
        StepName = "Cancelling…";
    }

    [RelayCommand]
    private async Task ViewResultAsync()
    {
        if (!string.IsNullOrEmpty(ResultPath))
            await Shell.Current.GoToAsync("result", new Dictionary<string, object> { ["VideoPath"] = ResultPath });
    }
}
