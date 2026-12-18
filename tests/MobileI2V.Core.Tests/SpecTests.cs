using MobileI2V.Core;

public class SpecTests
{
    // Values produced by scripts/convert/mobilei2v_onnx/spec.py (SplitMixNormal(42).normal(8)).
    [Fact]
    public void Rng_matches_python_reference()
    {
        var expected = new[] { 0.8822488784790039f, 1.3884732723236084f, -0.45084986090660095f, 0.6707164645195007f,
                               0.18835262954235077f, -0.2051040232181549f, 0.21958637237548828f, -0.666797935962677f };
        var r = new SplitMixNormal(42);
        var got = new float[8];
        r.FillNormal(got);
        for (int i = 0; i < 8; i++) Assert.Equal(expected[i], got[i], 6);
    }

    [Fact]
    public void FlowEuler_schedule_matches_python_reference()
    {
        var (ts, sg) = Schedules.FlowEulerOfficial(4);
        Assert.Equal(new[] { 1000f, 857.6923217773438f, 602.1505737304688f, 8.928571701049805f }, ts);
        Assert.Equal(new[] { 1f, 0.857692301273346f, 0.602150559425354f, 0.008928571827709675f, 0f }, sg);
        var (t30, s30) = Schedules.FlowEulerOfficial(30);
        Assert.Equal(30, t30.Length);
        Assert.Equal(988.2713623046875f, t30[1]);
        Assert.Equal(0f, s30[30]);
    }

    [Fact]
    public void Distilled_schedule_is_ios_schedule()
    {
        var (ts, sg) = Schedules.Get(SamplerKind.Distilled2, 99);
        Assert.Equal(new[] { 1000f, 760f }, ts);
        Assert.Equal(new[] { 1f, 0.76f, 0f }, sg);
    }

    [Theory]
    [InlineData(9, 2)]
    [InlineData(17, 3)]
    [InlineData(25, 4)]
    public void LatentFrames(int frames, int latent) => Assert.Equal(latent, Spec.LatentFrames(frames));

    [Fact]
    public void LatentFrames_rejects_invalid() => Assert.Throws<ArgumentOutOfRangeException>(() => Spec.LatentFrames(16));

    [Fact]
    public void Rgba_conversion_uses_official_rounding()
    {
        // 1 frame, 1x2 pixels, channels planar
        var video = new float[] { -1f, 1f, 0f, 0.5f, 2f, -3f };
        var f = Spec.ToRgbaFrames(video, 1, 1, 2, 1, 2)[0];
        Assert.Equal(new byte[] { 0, 128, 255, 255, 255, 191, 0, 255 }, f);
    }
}
