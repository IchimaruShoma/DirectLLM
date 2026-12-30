using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Gpu;

/// <summary>A block of a matrix: rows [<see cref="Row"/>, Row + <see cref="Rows"/>) and columns [<see cref="Col"/>, Col +
/// <see cref="Cols"/>) of tensor <see cref="Name"/>, starting on a block of its type.</summary>
internal readonly record struct MatrixTile(string Name, int Row, int Rows, int Col, int Cols);

/// <summary>How a dense layer goes through the prefill stream's one VRAM buffer (<see cref="GpuLayerStream"/>): its
/// matrices in the order its blocks use them, packed into parts of at most <see cref="PartBytes"/>, each part copied over
/// the one before. The FFN's hidden units are cut into tiles, since W_down (silu(W_gate x) * (W_up x)) is a sum over them:
/// rows of gate and up with the same columns of down are an FFN of their own (<see cref="GpuDenseFfnBody"/> adds the
/// tiles up). So a layer needs a buffer of 16 MiB, whatever its size, unless one attention matrix is larger. The norms and
/// biases (<see cref="Vectors"/>) are small and stay in VRAM.</summary>
internal sealed class StreamedLayer
{
    /// <summary>Most bytes of a part (a larger attention matrix is a part of its own): what one staging buffer holds.</summary>
    public const ulong PartBytes = 16UL << 20;

    /// <summary>Tests: parts of at most this size (in this async flow), so that a small model's FFN is cut into tiles.</summary>
    internal static readonly AsyncLocal<ulong?> PartBytesForTest = new();

    /// <summary>Hidden units of an FFN tile are a multiple of this: a K-quant block of the down projection's rows.</summary>
    private const int TileUnits = 256;

    /// <summary>Where a tile is: its part and its bytes there, with the padding the kernels read past a matrix.</summary>
    public readonly record struct Place(int Part, ulong Offset, ulong Bytes);

    private readonly Dictionary<MatrixTile, Place> _places = [];

    private StreamedLayer(int layer, int ffnTile, ulong[] vectors)
    {
        Layer = layer;
        FfnTile = ffnTile;
        Vectors = vectors;
    }

    public int Layer { get; }

    /// <summary>Hidden units of an FFN tile (the last one may have fewer).</summary>
    public int FfnTile { get; }

    /// <summary>The bytes of the layer's F32 vectors, in upload order.</summary>
    public IReadOnlyList<ulong> Vectors { get; }

    /// <summary>The tiles in the order they are used, each with its place.</summary>
    public IReadOnlyDictionary<MatrixTile, Place> Places => _places;

    /// <summary>Bytes of the largest part.</summary>
    public ulong MaxPartBytes { get; private set; }

    /// <summary>The plan for a dense layer, or null when a matrix has a type the GPU does not read as it is in the file, or
    /// the shapes are not the kernels'.</summary>
    public static StreamedLayer? TryCreate(GgufFile f, ModelConfig c, int layer)
    {
        if (c.IsMoe)
        {
            return null;
        }
        BlockManifest attention = GpuPreNormAttention.DenseManifest(f, c, layer), ffn = GpuPreNormBlock.DenseFfnManifest(f, c, layer);
        try
        {
            attention.CheckGpu(f);
            ffn.CheckGpu(f);
        }
        catch (UnsupportedModelException)
        {
            return null;
        }
        GgufTensor[] Matrices(BlockManifest block) =>
            block.Weights.Where(w => w.Form == WeightForm.Matrix).SelectMany(w => w.Tensors).Select(f.GetTensor).ToArray();
        GgufTensor[] projections = Matrices(attention), swiglu = Matrices(ffn);
        if (projections.Concat(swiglu).Any(t => GpuWeight.StoredType(t.Type) != t.Type))
        {
            return null; // widened on upload; the stream copies a file's bytes
        }
        ulong partBytes = PartBytesForTest.Value ?? PartBytes;
        int units = c.FeedForwardLength;
        // Most bytes 256 hidden units take in one of the three matrices (rows of gate and up, columns of down).
        ulong perTile = swiglu.Max(t => (ulong)t.ByteSize * TileUnits / (ulong)units + 1);
        int most = Math.Max(1, (int)((partBytes - GpuArena.Footprint(0)) / perTile)), tiles = (units + most * TileUnits - 1) / (most * TileUnits);
        int step = tiles == 1 ? units : (units / tiles + TileUnits - 1) / TileUnits * TileUnits;
        var l = new StreamedLayer(layer, step,
            attention.Weights.Concat(ffn.Weights).Where(w => w.Form == WeightForm.Vectors).Select(w => w.ArenaBytes).ToArray());
        int part = 0;
        ulong used = 0;
        void Add(MatrixTile tile)
        {
            GgmlType type = f.GetTensor(tile.Name).Type;
            ulong bytes = GpuArena.Padded((ulong)GgmlTypeInfo.RowSize(type, tile.Cols) * (ulong)tile.Rows);
            ulong offset = GpuArena.Aligned(used);
            if (used > 0 && offset + bytes > partBytes)
            {
                (part, offset) = (part + 1, 0);
            }
            used = offset + bytes;
            l.MaxPartBytes = Math.Max(l.MaxPartBytes, used);
            l._places.Add(tile, new Place(part, offset, bytes));
        }
        foreach (GgufTensor t in projections)
        {
            Add(Whole(t));
        }
        for (int at = 0; at < units; at += step)
        {
            int n = Math.Min(step, units - at);
            Add(Whole(swiglu[0]) with { Row = at, Rows = n });
            Add(Whole(swiglu[1]) with { Row = at, Rows = n });
            Add(Whole(swiglu[2]) with { Col = at, Cols = n });
        }
        return l;
    }

    private static MatrixTile Whole(GgufTensor t) => new(t.Name, 0, checked((int)t.Ne(1)), 0, checked((int)t.Ne(0)));
}

/// <summary>What a GPU block built for the prefill stream takes its weights from, in place of uploading them
/// (<see cref="GpuBackend.Streamed"/>): the vectors, in VRAM, and the matrices, which are copied there when a kernel is
/// about to read them (<see cref="StreamedMatrix"/>).</summary>
internal sealed class StreamedWeights(GpuLayerStream stream, StreamedLayer plan, GpuArena vectors)
{
    /// <summary>Holds the norms and biases.</summary>
    public GpuArena Vectors { get; } = vectors;

    /// <summary>Hidden units of one of the FFN's tiles.</summary>
    public int FfnTile => plan.FfnTile;

    public GpuWeight Matrix(GgufFile f, MatrixTile tile, GpuLoraSet? lora)
    {
        StreamedLayer.Place place = plan.Places[tile];
        return new GpuWeight(tile.Name, f.GetTensor(tile.Name).Type, tile.Cols, tile.Rows, default)
        {
            Streamed = new StreamedMatrix(stream, plan.Layer, place),
            Lora = lora?.Parts(tile),
        };
    }
}

/// <summary>A matrix of a streamed layer: not in VRAM until <see cref="Load"/>.</summary>
internal sealed class StreamedMatrix(GpuLayerStream stream, int layer, StreamedLayer.Place place)
{
    /// <summary>Records the copy of the matrix's part into the stream's buffer, unless it is the one there. The range holds
    /// the matrix until another part is loaded.</summary>
    public GpuBufferRange Load() => stream.Load(layer, place.Part).Slice(place.Offset, place.Bytes);
}
