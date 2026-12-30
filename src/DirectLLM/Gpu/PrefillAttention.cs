namespace DirectLLM.Gpu;

/// <summary>Which path prefill attention takes (selector <c>attn-prefill</c>): the own kernels (tiled or grouped by
/// <see cref="PrefillAttention.OwnKernelFor"/>), or DirectML MultiheadAttention for the batches it applies to.</summary>
internal enum PrefillAttentionPath
{
    /// <summary>attn_tile.hlsl, attn_group.hlsl or attn.hlsl (the safe candidate, the default and the prior).</summary>
    Own,

    /// <summary>DirectML MultiheadAttention (<see cref="DmlAttention"/>) for batches of at least
    /// <see cref="DmlAttention.MinQueries"/> rows over <see cref="KernelPaths.DmlAttentionMinKeys"/> keys, where the
    /// load's plan reserved its VRAM; the own kernels elsewhere.</summary>
    Dml,
}

/// <summary>The kernel a prefill attention batch runs (<see cref="PrefillAttention.KernelFor"/>).</summary>
internal enum PrefillAttentionKernel
{
    /// <summary><c>attn_tile.hlsl</c>: one group per KV head, key chunk and tile of query tokens.</summary>
    Tiled,

    /// <summary><c>attn_group.hlsl</c>: one group per KV head, key chunk and token.</summary>
    Grouped,

    /// <summary><c>attn.hlsl</c>: one group per query head, key chunk and token.</summary>
    PerHead,

    /// <summary>DirectML MultiheadAttention.</summary>
    DirectML,

    /// <summary>Qwen4's QSA layers past their dense window: the selected keys of each token (the planner's estimate;
    /// those layers call <see cref="GpuKernels.SparseAttention"/> themselves, which runs attn_group.hlsl SPARSE, or
    /// attn.hlsl SPARSE where the grouped kernel does not cover the shape).</summary>
    Sparse,
}

/// <summary>The one rule for which kernel runs a prefill attention batch: <see cref="GpuKernels.Attention"/> follows
/// it, and the planner's prefill estimate (Runtime.PlacementSolver.PrefillOf) prices the batch by it.</summary>
internal static class PrefillAttention
{
    /// <summary>Smallest batch <see cref="TiledAttentionMode.Auto"/> runs tiled where the grouped kernel covers the
    /// shape: below it, or below <see cref="TiledMinKeys"/> keys, the two are within about 10% of each other and the
    /// grouped kernel is ahead at head dim 256 (RX 6800, GpuBench attntile).</summary>
    public const int TiledMinRows = 64;

    /// <summary>Smallest key count (pos0 + n) <see cref="TiledAttentionMode.Auto"/> runs tiled where the grouped kernel
    /// covers the shape.</summary>
    public const int TiledMinKeys = 2048;

    /// <summary>Smallest batch <see cref="TiledAttentionMode.Auto"/> runs tiled where only the per-head kernel covers
    /// the shape (Qwen3-0.6B's GQA groups of 2, head dim 64): 3.5x it already at 16 rows and 512 keys.</summary>
    public const int TiledMinRowsPerHeadShapes = 16;

    /// <summary>GQA group from which <see cref="TiledAttentionMode.Auto"/> runs tiled on either bound alone:
    /// <see cref="TiledMinRowsPerHeadShapes"/> rows or <see cref="TiledMinKeys"/> keys, decode included. The grouped
    /// kernel reads the keys once per token whatever the group, so its gain ends where the query rows are the work.
    /// RX 6800, Muse Glimmer's 32 heads over 2 of 128 (GpuBench attntile): one token over 512, 1024, 2048 and 4096
    /// keys takes the grouped kernel 8, 18, 30 and 64 us and the tiled one 22, 22, 23 and 28; from 16 rows the tiled
    /// one is 1.1-1.9x ahead at every key count. The per-head kernel takes 23, 30, 58 and 109 us.</summary>
    public const int TiledWideGroup = 16;

    /// <summary>The kernel for <paramref name="n"/> query rows whose last row sees <paramref name="keys"/> keys
    /// (pos0 + n) of an attention with <paramref name="nHead"/> query heads over <paramref name="nKv"/> KV heads of
    /// <paramref name="hd"/>: DirectML where <paramref name="paths"/> take it
    /// (<see cref="KernelPaths.PrefillAttention"/>) and the batch has <see cref="DmlAttention.MinQueries"/> rows over
    /// <see cref="KernelPaths.DmlAttentionMinKeys"/> keys, else <see cref="OwnKernelFor"/>.</summary>
    public static PrefillAttentionKernel KernelFor(int nHead, int nKv, int hd, int n, int keys, KernelPaths paths) =>
        paths.PrefillAttention == PrefillAttentionPath.Dml && n >= DmlAttention.MinQueries &&
        keys >= paths.DmlAttentionMinKeys
            ? PrefillAttentionKernel.DirectML
            : OwnKernelFor(nHead, nKv, hd, n, keys, paths.TiledAttention);

    /// <summary>The own kernel for the batch: the tiled kernel where <paramref name="tiled"/> and
    /// <see cref="AttnTileConfig.Covers"/> take it (auto: at least <see cref="TiledMinRows"/> rows over
    /// <see cref="TiledMinKeys"/> keys where the grouped kernel covers the shape, either bound for groups of
    /// <see cref="TiledWideGroup"/>, <see cref="TiledMinRowsPerHeadShapes"/> rows elsewhere), else the grouped kernel where it covers the
    /// shape (<see cref="GpuKernels.GroupedShape"/>), else the per-head one; per-head takes that one for every batch.</summary>
    public static PrefillAttentionKernel OwnKernelFor(int nHead, int nKv, int hd, int n, int keys,
        TiledAttentionMode tiled)
    {
        bool grouped = Grouped(nHead, nKv, hd, tiled);
        bool tile = AttnTileConfig.Covers(nHead, nKv, hd) && tiled switch
        {
            TiledAttentionMode.On => true,
            TiledAttentionMode.Auto => !grouped ? n >= TiledMinRowsPerHeadShapes
                : nHead / nKv >= TiledWideGroup ? n >= TiledMinRowsPerHeadShapes || keys >= TiledMinKeys
                : n >= TiledMinRows && keys >= TiledMinKeys,
            _ => false,
        };
        return tile ? PrefillAttentionKernel.Tiled
            : grouped ? PrefillAttentionKernel.Grouped
            : PrefillAttentionKernel.PerHead;
    }

    /// <summary>Whether the batches that are not tiled take the grouped kernel: it covers the shape
    /// (<see cref="GpuKernels.GroupedShape"/>), and <paramref name="tiled"/> is not per-head.</summary>
    public static bool Grouped(int nHead, int nKv, int hd, TiledAttentionMode tiled) =>
        tiled != TiledAttentionMode.PerHead && GpuKernels.GroupedShape(nHead, nKv, hd);
}
