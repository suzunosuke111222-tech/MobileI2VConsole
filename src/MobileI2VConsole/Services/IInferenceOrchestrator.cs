using MobileI2VConsole.Models;

namespace MobileI2VConsole.Services;

/// <summary>Runs the on-device image-to-video pipeline.</summary>
public interface IInferenceOrchestrator
{
    Task<GeneratedVideo> GenerateVideoAsync(GenerationRequest request,
                                            IProgress<GenerationProgress>? progress = null,
                                            CancellationToken ct = default);
}
