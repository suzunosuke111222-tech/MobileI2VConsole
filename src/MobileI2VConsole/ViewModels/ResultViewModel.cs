using Microsoft.Maui.ApplicationModel.DataTransfer;
using CommunityToolkit.Maui.Views;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace MobileI2VConsole.ViewModels;

[QueryProperty(nameof(VideoPath), "VideoPath")]
public partial class ResultViewModel : ObservableObject
{
    [ObservableProperty] private string? videoPath;
    [ObservableProperty] private MediaSource? videoSource;

    partial void OnVideoPathChanged(string? value)
    {
        VideoSource = !string.IsNullOrEmpty(value) && File.Exists(value) ? MediaSource.FromFile(value) : null;
    }

    [RelayCommand]
    private async Task ShareVideoAsync()
    {
        if (string.IsNullOrEmpty(VideoPath) || !File.Exists(VideoPath))
        {
            await Shell.Current.DisplayAlert("Error", "Video file not found.", "OK");
            return;
        }
        await Share.Default.RequestAsync(new ShareFileRequest { Title = "Share Video", File = new ShareFile(VideoPath) });
    }

    [RelayCommand]
    private async Task SaveToGalleryAsync()
    {
        if (string.IsNullOrEmpty(VideoPath) || !File.Exists(VideoPath))
        {
            await Shell.Current.DisplayAlert("Error", "Video file not found.", "OK");
            return;
        }
        try
        {
            var name = $"MobileI2V_{DateTime.Now:yyyyMMdd_HHmmss}.mp4";
            var context = Android.App.Application.Context;
            if (OperatingSystem.IsAndroidVersionAtLeast(29))
            {
                // Scoped storage: MediaStore, no storage permission required.
                var values = new Android.Content.ContentValues();
                values.Put(Android.Provider.MediaStore.IMediaColumns.DisplayName, name);
                values.Put(Android.Provider.MediaStore.IMediaColumns.MimeType, "video/mp4");
                values.Put(Android.Provider.MediaStore.IMediaColumns.RelativePath, "Movies/MobileI2V");
                var uri = context.ContentResolver!.Insert(Android.Provider.MediaStore.Video.Media.ExternalContentUri!, values)
                          ?? throw new IOException("MediaStore insert failed");
                await using var o = context.ContentResolver.OpenOutputStream(uri)
                                    ?? throw new IOException("cannot open MediaStore stream");
                await using var i = File.OpenRead(VideoPath);
                await i.CopyToAsync(o);
            }
            else
            {
                var dir = Path.Combine(Android.OS.Environment.GetExternalStoragePublicDirectory(
                    Android.OS.Environment.DirectoryMovies)!.AbsolutePath, "MobileI2V");
                Directory.CreateDirectory(dir);
                var dest = Path.Combine(dir, name);
                File.Copy(VideoPath, dest, overwrite: true);
                Android.Media.MediaScannerConnection.ScanFile(context, new[] { dest }, null, null);
            }
            await Shell.Current.DisplayAlert("Saved", "Video saved to Movies/MobileI2V.", "OK");
        }
        catch (Exception ex)
        {
            await Shell.Current.DisplayAlert("Error", $"Failed to save: {ex.Message}", "OK");
        }
    }

    [RelayCommand]
    private async Task GenerateNewAsync() => await Shell.Current.GoToAsync("//home");
}
