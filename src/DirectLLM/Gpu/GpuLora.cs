using DirectLLM.Adapters;
using DirectLLM.Runtime;

namespace DirectLLM.Gpu;

/// <summary>One adapter pair in VRAM: A [experts][rank][n_in] and B [experts][n_out][rank] as fp32 (see
/// <see cref="LoraTensor"/>) with its effective scale; <see cref="NIn"/> and <see cref="NOut"/> are the pair's, or a tile's
/// of its matrix (<see cref="GpuLoraSet.Parts(MatrixTile)"/>).</summary>
internal sealed record GpuLoraPair(LoraTensor Host, GpuBufferRange A, GpuBufferRange B)
{
    public int Rank => Host.Rank;
    public int NIn { get; init; } = Host.NIn;
    public int NOut { get; init; } = Host.NOut;
    public float Scale => Host.Scale;
}

/// <summary>A pair of a matrix stacked by rows with others (<see cref="GpuWeight.UploadRows"/>): its outputs start at
/// row <paramref name="RowStart"/> of the stack.</summary>
internal readonly record struct GpuLoraPart(int RowStart, GpuLoraPair Pair);

/// <summary>The pairs of one layer's routed experts in VRAM (see <see cref="LoraExperts"/>).</summary>
internal sealed record GpuLoraExperts(GpuLoraPair[] Gate, GpuLoraPair[] Up, GpuLoraPair[] Down)
{
    public bool GateUp => Gate.Length > 0 || Up.Length > 0;
}

/// <summary>The adapters' pairs on the GPU: uploaded on first use, when a GPU layer's weight that one targets is
/// uploaded, into an arena of their own next to the weights (small adapters stay resident; the planner reserves
/// their bytes, <see cref="PlanBytes"/>). Owned by the <see cref="GpuBackend"/>.</summary>
internal sealed unsafe class GpuLoraSet : IDisposable
{
    private readonly GpuDevice _device;
    private readonly GpuArena _arena;
    private readonly Dictionary<LoraTensor, GpuLoraPair> _pairs = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<LoraTensor, GpuBufferRange> _b = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<string, GpuLoraPart[]?> _parts = new(StringComparer.Ordinal);
    private GpuBuffer? _expertTerms;

    public GpuLoraSet(GpuDevice device, LoraSet set)
    {
        _device = device;
        Host = set;
        _arena = new GpuArena(device, "lora", 64UL << 20) { ExpectedBytes = PlanBytes(set) };
    }

    /// <summary>The adapters in host memory.</summary>
    public LoraSet Host { get; }

    /// <summary>VRAM taken so far.</summary>
    public ulong AllocatedBytes => _arena.AllocatedBytes;

    /// <summary>VRAM every pair takes when every layer they target is on the GPU (fp32 A and B with the arena's
    /// alignment; the embedding's lookup pairs stay on the CPU): what the planner reserves.</summary>
    public static ulong PlanBytes(LoraSet? set) =>
        set is null ? 0 : set.Adapters.SelectMany(a => a.Tensors).Where(t => !t.Embedding)
            .Aggregate(0UL, (s, t) => s + GpuArena.Footprint((ulong)t.ALength * 4) + GpuArena.Footprint((ulong)t.BLength * 4));

    /// <summary>The pairs of the matrix <paramref name="tensor"/> as parts of a weight whose rows start at
    /// <paramref name="rowStart"/>; null when no adapter targets it.</summary>
    public GpuLoraPart[]? Parts(string tensor, int rowStart = 0)
    {
        if (!_parts.TryGetValue(tensor, out GpuLoraPart[]? parts))
        {
            LoraTensor[] host = Host.Matmul(tensor);
            parts = host.Length == 0 ? null : host.Select(t => new GpuLoraPart(0, Upload(t))).ToArray();
            _parts[tensor] = parts;
        }
        return parts is null || rowStart == 0 ? parts
            : parts.Select(p => p with { RowStart = p.RowStart + rowStart }).ToArray();
    }

    /// <summary>The pairs of a tile of a matrix: the rows of B and the columns of A that it covers; null when no adapter
    /// targets the matrix. The columns are not one range of A, so a tile of them has its own copy: together they take what A
    /// does.</summary>
    public GpuLoraPart[]? Parts(MatrixTile tile)
    {
        LoraTensor[] host = Host.Matmul(tile.Name);
        if (host.Length == 0 || host.All(t => (t.NOut, t.NIn) == (tile.Rows, tile.Cols)))
        {
            return Parts(tile.Name);
        }
        return host.Select(t =>
        {
            ulong row = (ulong)t.Rank * 4;
            GpuBufferRange a = tile.Cols == t.NIn ? Upload(t).A : UploadColumns(t, tile.Col, tile.Cols);
            GpuBufferRange b = tile.Cols == t.NIn ? Upload(t).B : UploadB(t);
            return new GpuLoraPart(0, new GpuLoraPair(t, a, b.Slice((ulong)tile.Row * row, (ulong)tile.Rows * row))
            {
                NIn = tile.Cols,
                NOut = tile.Rows,
            });
        }).ToArray();
    }

    /// <summary>Columns [<paramref name="col"/>, col + <paramref name="cols"/>) of A, for a tile.</summary>
    private GpuBufferRange UploadColumns(LoraTensor t, int col, int cols)
    {
        var tile = new float[t.Rank * cols];
        for (int j = 0; j < t.Rank; j++)
        {
            new ReadOnlySpan<float>(t.A() + (long)j * t.NIn + col, cols).CopyTo(tile.AsSpan(j * cols));
        }
        GpuBufferRange a = _arena.Allocate((ulong)tile.Length * 4, $"{t.Target}.lora_a[{col}:{col + cols}]");
        fixed (float* p = tile)
        {
            _device.Upload(a, (byte*)p, (ulong)tile.Length * 4);
        }
        return a;
    }

    private GpuBufferRange UploadB(LoraTensor t)
    {
        if (!_b.TryGetValue(t, out GpuBufferRange b))
        {
            CheckRank(t);
            ulong bytes = (ulong)t.BLength * 4;
            b = _arena.Allocate(bytes, t.Target + ".lora_b");
            _device.Upload(b, (byte*)t.B(), bytes);
            _b[t] = b;
        }
        return b;
    }

    private static void CheckRank(LoraTensor t)
    {
        if (t.Rank > LoraAdapter.MaxGpuRank)
        {
            throw new UnsupportedModelException(UnsupportedModelReason.Feature,
                $"LoRA {t.Target}: rank {t.Rank} is more than the GPU kernels take ({LoraAdapter.MaxGpuRank})")
            {
                Device = ComputeDevice.Gpu,
            };
        }
    }

    /// <summary>The pairs of layer <paramref name="layer"/>'s routed experts; null when no adapter targets them.</summary>
    public GpuLoraExperts? Experts(int layer)
    {
        if (LoraExperts.For(Host, layer) is not { } e)
        {
            return null;
        }
        return new GpuLoraExperts(e.Gate.Select(Upload).ToArray(), e.Up.Select(Upload).ToArray(),
            e.Down.Select(Upload).ToArray());
    }

    /// <summary>The buffer the routed experts' gate and up terms go to (<see cref="GpuKernels.MoeSwiglu"/> adds
    /// them), shared by every MoE layer: at least <paramref name="bytes"/>.</summary>
    public GpuBuffer ExpertTerms(ulong bytes)
    {
        if (_expertTerms is null || _expertTerms.Size < bytes)
        {
            _expertTerms?.Dispose();
            _expertTerms = null;
            _expertTerms = _device.CreateBuffer(bytes, GpuBufferKind.Device, "lora-expert-terms");
        }
        return _expertTerms;
    }

    private GpuLoraPair Upload(LoraTensor t)
    {
        if (_pairs.TryGetValue(t, out GpuLoraPair? pair))
        {
            return pair;
        }
        CheckRank(t);
        ulong aBytes = (ulong)t.ALength * 4;
        GpuBufferRange a = _arena.Allocate(aBytes, t.Target + ".lora_a");
        _device.Upload(a, (byte*)t.A(), aBytes);
        GpuBufferRange b = UploadB(t);
        pair = new GpuLoraPair(t, a, b);
        _pairs[t] = pair;
        return pair;
    }

    public void Dispose()
    {
        _expertTerms?.Dispose();
        _arena.Dispose();
    }
}
