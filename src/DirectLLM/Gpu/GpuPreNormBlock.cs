using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The pre-norm wrapper around a GPU body, for every family but Qwen4: x += body(rms_norm(x)). The norm of
/// <see cref="GpuBackend.Hidden"/> goes to <see cref="GpuBackend.Norm"/>, the body's input; the body adds its output
/// into the hidden state. With a post norm (Muse Glimmer) the body writes to scratch instead and its normalized output is
/// added: x += rms_norm(body(rms_norm(x))). An FFN or MoE block ends the layer (<see cref="GpuBackend.EndLayer"/> may submit).</summary>
internal class GpuPreNormBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _norm;
    private readonly GpuBufferRange? _postNorm;
    private GpuBodyOutput _output;

    /// <summary>Uploads the norm <paramref name="normTensor"/>, then creates the body, then uploads the norm on its output
    /// (<paramref name="postNorm"/>, with <see cref="ModelConfig.PostNormEps"/>; null: none): the weight arena is filled in
    /// <see cref="Manifest"/> order.</summary>
    public GpuPreNormBlock(GpuBackend backend, GgufFile f, int layer, BlockKind kind, string normTensor,
        Func<IGpuBody> body, string? postNorm = null)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _norm = UploadNorm(backend, f, normTensor);
        Body = body();
        _postNorm = postNorm is null ? default(GpuBufferRange?) : UploadNorm(backend, f, postNorm);
        _output = new GpuBodyOutput(_postNorm is null ? backend.Hidden : backend.Scratch[ScratchNames.PostNorm]);
    }

    private static GpuBufferRange UploadNorm(GpuBackend b, GgufFile f, string tensor) =>
        b.UploadVectors(f, tensor[..tensor.LastIndexOf('.')], b.Config.EmbeddingLength, tensor);

    public int Layer { get; }
    public BlockKind Kind { get; }
    public string Device => "gpu";
    public IGpuBody Body { get; }

    /// <summary>The FFN or MoE block of layer <paramref name="layer"/> over <paramref name="body"/>, normalized by the
    /// layer's FFN norm (ffn_norm, Qwen3.5's post_attention_norm).</summary>
    public static GpuPreNormBlock Ffn(GpuBackend backend, GgufFile f, int layer, BlockKind kind, Func<IGpuBody> body) =>
        new(backend, f, layer, kind, FfnNorm(backend.Config, layer), body);

    /// <summary>The MoE block of layer <paramref name="layer"/>: the routed experts (<see cref="GpuMoeBody"/>), with
    /// the shared expert when the model has one (<see cref="GpuSharedExpertBody"/>).</summary>
    public static GpuPreNormBlock Moe(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer) =>
        Ffn(backend, f, layer, BlockKind.Moe, () => GpuSharedExpertBody.CreateMoe(backend, moe, f, layer));

    /// <summary>The dense FFN block of layer <paramref name="layer"/>.</summary>
    public static GpuPreNormBlock DenseFfn(GpuBackend backend, GgufFile f, int layer) =>
        new(backend, f, layer, BlockKind.Ffn, FfnNorm(backend.Config, layer), () => new GpuDenseFfnBody(backend, f, layer),
            PostNorm(backend.Config, layer, ModelConfig.FfnPostNorm));

    /// <summary>The manifest of <see cref="DenseFfn"/>.</summary>
    public static BlockManifest DenseFfnManifest(GgufFile f, ModelConfig c, int layer) =>
        Manifest(c, FfnNorm(c, layer), GpuDenseFfnBody.Manifest(f, layer), PostNorm(c, layer, ModelConfig.FfnPostNorm))
            .As(WeightRole.DenseFfn);

    /// <summary>A pre-norm block's manifest: the norm <paramref name="normTensor"/> and its kernel, the body's, then the
    /// post norm's.</summary>
    public static BlockManifest Manifest(ModelConfig c, string normTensor, BlockManifest body, string? postNorm = null)
    {
        BlockManifest Norm(string tensor) => BlockManifest.Of(1, [WeightSpec.Vectors(c.EmbeddingLength, tensor)]);
        BlockManifest block = Norm(normTensor).Then(body);
        return postNorm is null ? block : block.Then(Norm(postNorm));
    }

    /// <summary>The post norm tensor <paramref name="name"/> of a layer, or null when the family has none.</summary>
    protected static string? PostNorm(ModelConfig c, int layer, string name) =>
        c.PostNormEps is null ? null : $"blk.{layer}.{name}";

    /// <summary>Scratch of the wrapper: the body's output before its post norm, when the family has one.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
        c.PostNormEps is null ? [] : [ScratchBuffer.PerToken(ScratchNames.PostNorm, c.EmbeddingLength)];

    /// <summary>The FFN norm tensor of layer <paramref name="layer"/> (ffn_norm, Qwen3.5's post_attention_norm).</summary>
    public static string FfnNorm(ModelConfig c, int layer) => $"blk.{layer}.{c.FfnNormName}";

    /// <summary>The attention norm tensor of layer <paramref name="layer"/>.</summary>
    public static string AttentionNorm(int layer) => $"blk.{layer}.attn_norm.weight";

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        int n = hidden.NTokens;
        b.EnsureOnGpu(hidden);
        Body.Begin(n, ctx);
        b.Kernels.RmsNorm(b.Hidden, _norm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        if (_postNorm is { } post)
        {
            Body.Record(b.Norm, n, ctx, _output, accumulate: false);
            b.Kernels.AddRmsNorm(_output.Range, post, b.Hidden, n, c.EmbeddingLength, c.PostNormEps!.Value);
        }
        else
        {
            if (!ReferenceEquals(_output.Range.Buffer, b.Hidden))
            {
                _output = new GpuBodyOutput(b.Hidden); // the MTP layer runs on its own hidden state (UseHidden)
            }
            Body.Record(b.Norm, n, ctx, _output, accumulate: true);
        }
        hidden.MarkOnDevice(b);
        Body.End(n, ctx);
        if (Kind != BlockKind.Attention)
        {
            b.EndLayer(n);
        }
    }

    public void Dispose() => Body.Dispose();
}

/// <summary>A pre-norm token mixer (the dense attention, Qwen3.5's gated attention and Gated DeltaNet): the layer's
/// attn_norm, then the body, which also creates the layer's session state.</summary>
internal sealed class GpuPreNormAttention(GpuBackend backend, GgufFile f, int layer, Func<IGpuAttentionBody> body,
    string? postNorm = null)
    : GpuPreNormBlock(backend, f, layer, BlockKind.Attention, AttentionNorm(layer), body, postNorm), IAttentionBlock
{
    /// <summary>The dense attention block of layer <paramref name="layer"/>.</summary>
    public static GpuPreNormAttention Dense(GpuBackend backend, GgufFile f, int layer) =>
        new(backend, f, layer, () => new GpuDenseAttention(backend, f, layer),
            PostNorm(backend.Config, layer, ModelConfig.AttentionPostNorm));

    /// <summary>The manifest of <see cref="Dense"/>.</summary>
    public static BlockManifest DenseManifest(GgufFile f, ModelConfig c, int layer) =>
        Manifest(c, AttentionNorm(layer), GpuDenseAttention.Manifest(f, c, layer),
            PostNorm(c, layer, ModelConfig.AttentionPostNorm)).As(WeightRole.Attention);

    public IKvLayer CreateKvLayer(int capacity) => ((IGpuAttentionBody)Body).CreateKvLayer(capacity);
}
