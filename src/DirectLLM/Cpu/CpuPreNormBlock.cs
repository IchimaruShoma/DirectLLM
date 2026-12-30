using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>The pre-norm wrapper around a CPU body, for every family but Qwen4 (as <see cref="Gpu.GpuPreNormBlock"/> on the GPU):
/// x += body(rms_norm(x)). The body adds its output into the hidden state, which it also reads as the residual. With a
/// post norm (Muse Glimmer) the output is normalized first: x += rms_norm(body(rms_norm(x))).</summary>
internal unsafe class CpuPreNormBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly float* _norm;
    private readonly float* _postNorm;
    private readonly CpuStep? _prefetch;

    /// <param name="normTensor">The norm in front of the body.</param>
    /// <param name="prefetch">The step a one-token batch announces before the norm, so idle threads prefetch the
    /// next one meanwhile (<see cref="CpuBackend.PrefetchNext"/>; null: none).</param>
    /// <param name="postNorm">The norm on the body's output, with <see cref="ModelConfig.PostNormEps"/> (null:
    /// none).</param>
    public CpuPreNormBlock(CpuBackend backend, GgufFile f, int layer, BlockKind kind, string normTensor, ICpuBody body,
        CpuStep? prefetch = null, string? postNorm = null)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _norm = CpuBlockUtil.F32Vector(f, normTensor, backend.Config.EmbeddingLength);
        _postNorm = postNorm is null ? null : CpuBlockUtil.F32Vector(f, postNorm, backend.Config.EmbeddingLength);
        _prefetch = prefetch;
        Body = body;
    }

    public int Layer { get; }
    public BlockKind Kind { get; }
    public string Device => "cpu";
    public ICpuBody Body { get; }

    /// <summary>The MoE block of layer <paramref name="layer"/> under the layer's FFN norm (ffn_norm, Qwen3.5's
    /// post_attention_norm): the routed experts, with the shared expert when the model has one
    /// (<see cref="CpuSharedExpertBody.CreateMoe"/>). The experts come from <paramref name="store"/> (null: the
    /// mmap).</summary>
    public static CpuPreNormBlock Moe(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null) =>
        new(backend, f, layer, BlockKind.Moe, $"blk.{layer}.{backend.Config.FfnNormName}",
            CpuSharedExpertBody.CreateMoe(backend, f, layer, store), CpuStep.FfnIn);

    /// <summary>The dense FFN block of layer <paramref name="layer"/> under the layer's FFN norm.</summary>
    public static CpuPreNormBlock DenseFfn(CpuBackend backend, GgufFile f, int layer) =>
        new(backend, f, layer, BlockKind.Ffn, $"blk.{layer}.{backend.Config.FfnNormName}",
            new CpuDenseFfnBody(backend, f, layer), CpuStep.FfnIn,
            PostNorm(backend.Config, layer, ModelConfig.FfnPostNorm));

    /// <summary>The post norm tensor <paramref name="name"/> of a layer, or null when the family has none.</summary>
    protected static string? PostNorm(ModelConfig c, int layer, string name) =>
        c.PostNormEps is null ? null : $"blk.{layer}.{name}";

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        if (n == 1 && _prefetch is { } step)
        {
            _b.PrefetchNext(Layer, step);
        }
        float* norm = Normed(hidden);
        float* x = hidden.Pointer;
        if (_postNorm is null)
        {
            Body.Forward(norm, n, x, accumulate: true, residual: x, ctx);
            return;
        }
        int nEmbd = _b.Config.EmbeddingLength;
        float* y = _b.Scratch("post_norm", (long)n * nEmbd);
        Body.Forward(norm, n, y, accumulate: false, residual: x, ctx);
        long t0 = CpuProfiler.Start();
        CpuBlockUtil.NormRows(_b.Pool, y, _postNorm, y, n, nEmbd, _b.Config.PostNormEps!.Value);
        CpuOps.Add(x, y, (long)n * nEmbd);
        CpuProfiler.Stop("post_norm", t0);
    }

    /// <summary>The body's input: the hidden state's rows normed (scratch).</summary>
    protected float* Normed(HiddenState hidden)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        long t0 = CpuProfiler.Start();
        CpuBlockUtil.NormRows(_b.Pool, hidden.Pointer, _norm, norm, n, nEmbd, c.RmsEps);
        CpuProfiler.Stop("norm", t0);
        return norm;
    }

    public void Dispose() => Body.Dispose();
}

/// <summary>A pre-norm token mixer (the dense attention, Qwen3.5's gated attention and Gated DeltaNet): the layer's
/// attn_norm, then the body, which also creates the layer's session state.</summary>
internal sealed class CpuPreNormAttention(CpuBackend backend, GgufFile f, int layer, ICpuAttentionBody body,
    CpuStep? prefetch = null, string? postNorm = null)
    : CpuPreNormBlock(backend, f, layer, BlockKind.Attention, $"blk.{layer}.attn_norm.weight", body, prefetch, postNorm), IKvFillBlock
{
    /// <summary>The dense attention block of layer <paramref name="layer"/>.</summary>
    public static CpuPreNormAttention Dense(CpuBackend backend, GgufFile f, int layer) =>
        new(backend, f, layer, new CpuDenseAttention(backend, f, layer), CpuStep.AttnIn,
            PostNorm(backend.Config, layer, ModelConfig.AttentionPostNorm));

    public IKvLayer CreateKvLayer(int capacity) => ((ICpuAttentionBody)Body).CreateKvLayer(capacity);

    public bool CanFillKv => Body is ICpuKvFillBody;

    public unsafe void FillKv(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        float* norm = Normed(hidden);
        ((ICpuKvFillBody)Body).FillKv(norm, n, ctx);
    }
}
