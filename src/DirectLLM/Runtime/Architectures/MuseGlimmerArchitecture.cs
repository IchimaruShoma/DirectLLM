using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>Muse Glimmer (<c>muse-glimmer</c>): the dense blocks with QK norm, interleaved RoPE and a gate matrix of its
/// own on the attention's output, and
/// <list type="bullet">
/// <item>a norm on each block's output besides the one on its input (<see cref="ModelConfig.PostNormEps"/>);</item>
/// <item>sliding-window layers (three of four), the only ones with RoPE: the full layers have no position
/// encoding;</item>
/// <item>an RMSNorm without weight on the token embedding;</item>
/// <item>scaled and soft-capped logits (<see cref="LogitTransform"/>).</item>
/// </list>
/// CPU only so far.</summary>
internal sealed class MuseGlimmerArchitecture : DenseArchitecture
{
    /// <summary>llama.cpp's constant; the GGUF has no key for it.</summary>
    private const float PostNormEps = 1e-8f;

    /// <summary>llama.cpp's sliding-window period for a file without a pattern: the last layer of each four is
    /// full.</summary>
    private const int DefaultPatternPeriod = 4;

    public override string Name => "Muse Glimmer";
    public override IReadOnlyList<string> GgufNames { get; } = ["muse-glimmer"];

    protected override AttentionStyle Style(GgufFile f, ModelConfig common) =>
        new(QkNorm: true, Bias: false, Interleaved: true, SeparateGate: true);

    public override ModelConfig Configure(GgufFile f, ModelConfig common)
    {
        string p = common.Architecture + ".";
        bool[] sliding = SlidingLayers(f, p + "attention.sliding_window_pattern", common.BlockCount);
        return base.Configure(f, common) with
        {
            SlidingWindow = f.GetInt32(p + "attention.sliding_window"),
            SlidingLayers = sliding,
            RopeLayers = sliding,
            // Only the sliding layers rotate, so their base is the only one in use.
            RopeFreqBase = f.GetFloatOrDefault(p + "rope.freq_base_swa", common.RopeFreqBase),
            PostNormEps = PostNormEps,
            LogitScale = f.GetFloat(p + "logit_scale"),
            LogitSoftcap = f.GetFloatOrDefault(p + "final_logit_softcapping", 0f),
        };
    }

    /// <summary>The pattern as llama.cpp reads it: a flag per layer, or a period n (the last layer of each n is
    /// full).</summary>
    private static bool[] SlidingLayers(GgufFile f, string key, int layers)
    {
        if (f.GetArrayOrDefault<bool>(key) is { } pattern)
        {
            return pattern;
        }
        int period = f.GetInt32OrDefault(key, DefaultPatternPeriod);
        return Enumerable.Range(0, layers).Select(i => period == 0 || i % period < period - 1).ToArray();
    }

    public override IEmbedding CreateEmbedding(BlockBuild b) =>
        new CpuNormedEmbedding(base.CreateEmbedding(b), b.Config.RmsEps);

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? throw NoGpu() : base.CreateAttention(b, layer, onGpu);

    public override IBlockExecutor CreateFfn(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? throw NoGpu() : base.CreateFfn(b, layer, onGpu);

    public override IOutputHead CreateHead(BlockBuild b, bool onGpu) =>
        onGpu ? throw NoGpu() : base.CreateHead(b, onGpu);

    /// <summary>The dense layer with the gate and the post norms, so the byte counts are right; the check rejects every
    /// GPU placement.</summary>
    public override LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer)
    {
        LayerManifest dense = base.DescribeLayer(f, c, layer);
        string p = $"blk.{layer}.";
        return dense with
        {
            Attention = dense.Attention.Then(BlockManifest.Of(0,
            [
                WeightSpec.Matrix(f, p + "attn_gate.weight"),
                WeightSpec.Vectors(c.EmbeddingLength, p + ModelConfig.AttentionPostNorm),
            ], () => throw NoGpu())).As(WeightRole.Attention),
            Ffn = dense.Ffn.Then(BlockManifest.Of(0,
            [
                WeightSpec.Vectors(c.EmbeddingLength, p + ModelConfig.FfnPostNorm),
            ], () => throw NoGpu())).As(WeightRole.DenseFfn),
        };
    }

    public override BlockManifest DescribeHead(GgufFile f, ModelConfig c) =>
        base.DescribeHead(f, c).Then(BlockManifest.Of(0, [], () => throw NoGpu()));

    private NotSupportedException NoGpu() => new($"{Name} runs on the CPU only");

    public override IChatTemplate ChatTemplate(string? ggufTemplate) => MuseGlimmerChatTemplate.ForGguf(ggufTemplate);

    public override SamplingOptions DefaultSampling(bool thinking) => SamplingOptions.MuseGlimmer;
}
