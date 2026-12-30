using System.Numerics.Tensors;
using DirectLLM.Gpu;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Attention over a sliding window (<see cref="GpuKernels.Attention"/>'s window) in each kernel against
/// <see cref="Reference.Attention"/>: the cache rows before the ones the batch reads hold NaN, so a kernel that reads
/// one shows it.</summary>
public abstract class WindowedAttentionChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    /// <summary>Window, first position and tokens: a batch the window does not reach, reaches inside, on its edge and
    /// left behind; one token on both sides of the edge; a window over several key chunks, and a batch longer than
    /// it.</summary>
    private static readonly (int Window, int Pos0, int N)[] Batches =
    [
        (48, 0, 40), (48, 0, 130), (48, 47, 1), (48, 48, 1), (48, 200, 1), (48, 47, 70), (48, 200, 7), (48, 203, 64),
        (1, 5, 20), (300, 1100, 150), (1100, 1500, 90), (2048, 2500, 70),
    ];

    private enum Path
    {
        PerHead,
        Grouped,
        Tiled,
        DirectML,
    }

    [SkippableTheory]
    [InlineData(32, 2, 128)] // Muse Glimmer
    [InlineData(4, 2, 64)]
    public void PerHead(int nHead, int nKv, int hd) => Check(Path.PerHead, nHead, nKv, hd);

    [SkippableTheory]
    [InlineData(8, 2, 128)]
    [InlineData(16, 2, 256)]
    [InlineData(32, 2, 128)] // Muse Glimmer
    public void Grouped(int nHead, int nKv, int hd) => Check(Path.Grouped, nHead, nKv, hd);

    [SkippableTheory]
    [InlineData(32, 2, 128)]
    [InlineData(8, 2, 128)]
    [InlineData(4, 2, 64)]
    public void Tiled(int nHead, int nKv, int hd) => Check(Path.Tiled, nHead, nKv, hd);

    [SkippableTheory]
    [InlineData(32, 2, 128)]
    [InlineData(4, 2, 64)]
    public void DirectML(int nHead, int nKv, int hd)
    {
        string? unsupported = DmlAttention.Unsupported(fixture.Require(), nHead, nKv, hd);
        Skip.If(unsupported is not null, unsupported);
        Check(Path.DirectML, nHead, nKv, hd);
    }

    /// <summary>Muse Glimmer's largest scores: q_norm is 3.87, so a query that points where its key does scores
    /// 3.87 sqrt(head_dim), 43.8 at 128. exp of that is past fp16, in which DirectML's softmax computes.</summary>
    [SkippableFact]
    public void DirectMLTakesTheLargestScores()
    {
        const int nHead = 32, nKv = 2, hd = 128;
        string? unsupported = DmlAttention.Unsupported(fixture.Require(), nHead, nKv, hd);
        Skip.If(unsupported is not null, unsupported);
        GpuDevice gpu = fixture.Require();
        using var dml = new DmlAttention(gpu, nHead, nKv, hd, new DmlAttentionOptions { MinKeys = 1 });
        var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with
        {
            PrefillAttention = PrefillAttentionPath.Dml,
            DmlAttentionMinKeys = 1,
        }) { DmlAttention = dml };
        double err = Run(kernels, 48, 200, 128, nHead, nKv, hd, out bool usedDml, out _, aligned: true);
        output.WriteLine($"rel err {err:E2}");
        Assert.True(usedDml);
        Assert.True(err < 2e-3, $"{err}");
    }

    /// <summary>After <see cref="GpuKernels.PrepareWindowedAttention"/> and the first batches, the first batch the window
    /// cuts builds nothing: it does not compile in the middle of a prompt.</summary>
    [SkippableTheory]
    [InlineData(32, 2, 128)]
    [InlineData(8, 2, 128)]
    [InlineData(4, 2, 64)]
    public void TheWindowBuildsNoKernelInAPrompt(int nHead, int nKv, int hd)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with { TiledAttention = TiledAttentionMode.Auto });
        kernels.PrepareWindowedAttention(nHead, nKv, hd);
        int[] batches = [64, 3];
        foreach (int n in batches)
        {
            Run(kernels, 48, 0, Math.Min(n, 48), nHead, nKv, hd, out _, out _);
        }
        int built = kernels.BuiltKernels;
        foreach (int n in batches)
        {
            Run(kernels, 48, 100, n, nHead, nKv, hd, out _, out _);
        }
        Assert.Equal(built, kernels.BuiltKernels);
    }

    private void Check(Path path, int nHead, int nKv, int hd)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with
        {
            TiledAttention = path switch
            {
                Path.Tiled => TiledAttentionMode.On,
                Path.PerHead => TiledAttentionMode.PerHead,
                _ => TiledAttentionMode.Off,
            },
            PrefillAttention = path == Path.DirectML ? PrefillAttentionPath.Dml : PrefillAttentionPath.Own,
            DmlAttentionMinKeys = 1,
        });
        using DmlAttention? dml = path == Path.DirectML
            ? new DmlAttention(gpu, nHead, nKv, hd, new DmlAttentionOptions { MinKeys = 1 })
            : null;
        kernels.DmlAttention = dml;
        int checkedBatches = 0;
        foreach ((int window, int pos0, int n) in Batches)
        {
            if (path == Path.DirectML && n < DmlAttention.MinQueries)
            {
                continue;
            }
            // Slices small enough to split the longest batches: each takes its own part of the cache.
            foreach (long budget in new[] { GpuKernels.DefaultAttentionWorkBudget, 20L * window * nHead })
            {
                double err = Run(kernels.With(kernels.Paths with { AttentionWorkBudget = budget }), window, pos0, n, nHead, nKv, hd,
                    out bool usedDml, out int passes);
                output.WriteLine($"{path} {nHead}/{nKv}x{hd}, window {window}, {n} at {pos0}: {passes} passes, rel err {err:E2}");
                Assert.Equal(path == Path.DirectML, usedDml);
                // DirectML computes in fp16.
                Assert.True(err < (usedDml ? 2e-3 : 1e-5), $"window {window}, {n} at {pos0}: rel err {err}");
                checkedBatches++;
            }
        }
        Assert.True(checkedBatches > 5);
    }

    private static double Run(GpuKernels kernels, int window, int pos0, int n, int nHead, int nKv, int hd, out bool usedDml,
        out int passes, bool aligned = false)
    {
        // DirectML's passes take 128 or 256 rows: the buffers have them.
        const int rows = 256;
        GpuDevice gpu = kernels.Device;
        int qDim = nHead * hd, kvDim = nKv * hd, len = pos0 + n, capacity = (len + 3) / 4 * 4;
        var rng = new Random(window * 31 + pos0 + n);
        float[] q = CheckData.Floats(rows * qDim, rng, 3f);
        (float[] k, ushort[] kHalf) = CheckData.HalfFloats(capacity * kvDim, rng);
        (float[] v, ushort[] vHalf) = CheckData.HalfFloats(capacity * kvDim, rng);
        if (aligned)
        {
            // Unit-RMS keys, and each token's queries along its own key.
            for (int i = 0; i < k.Length; i += hd)
            {
                float norm = MathF.Sqrt(hd) / MathF.Sqrt(TensorPrimitives.SumOfSquares(k.AsSpan(i, hd)));
                for (int d = i; d < i + hd; d++)
                {
                    kHalf[d] = BitConverter.HalfToUInt16Bits((Half)(k[d] * norm));
                    k[d] = (float)BitConverter.UInt16BitsToHalf(kHalf[d]);
                }
            }
            for (int i = 0; i < n * qDim; i++)
            {
                int t = i / qDim, h = i % qDim / hd;
                q[i] = 3.87f * k[(pos0 + t) * kvDim + h / (nHead / nKv) * hd + i % hd];
            }
        }
        double[] want = Reference.Attention(q, k, v, n, pos0, nHead, nKv, hd, window: window);
        // DirectML's cache range starts at a multiple of 4 rows.
        int unread = Math.Max(0, pos0 - (window - 1)) / 4 * 4;
        kHalf.AsSpan(0, unread * kvDim).Fill(0x7E00);
        vHalf.AsSpan(0, unread * kvDim).Fill(0x7E00);
        int slots = Math.Max(65536, rows * nHead);
        using GpuBuffer qb = GpuTestData.Buffer<float>(gpu, q, "q", extra: 0);
        using GpuBuffer kb = GpuTestData.Buffer<ushort>(gpu, kHalf, "k", extra: 0);
        using GpuBuffer vb = GpuTestData.Buffer<ushort>(gpu, vHalf, "v", extra: 0);
        using GpuBuffer o = gpu.CreateBuffer((ulong)(rows * qDim) * 4, GpuBufferKind.Device, "o");
        using GpuBuffer partials = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "partials");
        kernels.Attention(qb, kb, vb, o, partials, slots, n, pos0, nHead, nKv, hd, window);
        (usedDml, passes) = (kernels.LastAttentionUsedDml, kernels.LastAttentionPasses);
        return CheckData.RelError(GpuTestData.Read(gpu, o, n * qDim), want);
    }
}

/// <summary><see cref="WindowedAttentionChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class WindowedAttentionGpuTests(GpuFixture fixture, ITestOutputHelper output) : WindowedAttentionChecks(fixture, output);

/// <summary><see cref="WindowedAttentionChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class WindowedAttentionWarpTests(WarpFixture fixture, ITestOutputHelper output) : WindowedAttentionChecks(fixture, output);

/// <summary>The synthetic Muse Glimmer models with layers on the GPU, in each attention path, against llama.cpp.</summary>
public abstract class MuseGlimmerGpuChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const string Auto = "auto", Tiled = "tiled", Grouped = "grouped", PerHead = "per-head", Dml = "dml",
        Stream = "stream", StreamTiles = "stream-tiles";

    private Engine Load(string model, int batch, int gpuLayers = -1, string path = Auto)
    {
        fixture.Require();
        return Engine.Load(SyntheticModels.All[model](), new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            AdapterIndex = fixture.AdapterIndex,
            Log = output.WriteLine,
            Debug = new DebugOptions
            {
                PrefillBatch = batch,
                GpuLayers = gpuLayers < 0 ? null : gpuLayers,
                PrefillStream = path is Stream or StreamTiles ? PrefillStreamMode.On : PrefillStreamMode.Off,
                TiledAttention = path switch
                {
                    Tiled => TiledAttentionMode.On,
                    Grouped => TiledAttentionMode.Off,
                    PerHead => TiledAttentionMode.PerHead,
                    _ => TiledAttentionMode.Auto,
                },
                DmlAttentionMinKeys = path == Dml ? 1 : null,
                Kernels = path is Auto or Stream or StreamTiles
                    ? []
                    : [new KernelForce(AttnPrefillSelector.SelectorId, path == Dml ? AttnPrefillSelector.Dml : AttnPrefillSelector.Own)],
            },
        });
    }

    public static TheoryData<string, int, int, string> Cases
    {
        get
        {
            var data = new TheoryData<string, int, int, string>();
            foreach (string quantized in new[] { "muse-glimmer", "muse-glimmer-grouped" })
            {
                int layers = SyntheticModels.MuseLayers(quantized);
                string model = quantized + "-f32";
                foreach (int batch in new[] { 1, 7, 64, 256 })
                {
                    data.Add(quantized, batch, -1, Auto);
                    data.Add(model, batch, -1, Auto);
                    data.Add(model, batch, layers / 2, Auto);
                    data.Add(model, batch, -1, Tiled);
                    data.Add(model, batch, -1, PerHead);
                    if (quantized == "muse-glimmer-grouped" && batch >= 64)
                    {
                        // Auto takes the grouped kernel below 16 rows and tiles these.
                        data.Add(model, batch, -1, Grouped);
                    }
                }
                data.Add(model, 64, 0, Auto);
                foreach (int batch in new[] { 7, 64, 256 })
                {
                    data.Add(quantized, batch, layers / 2, Stream);
                    data.Add(model, batch, layers / 2, Stream);
                    // Each batch shape has kernels of its own, and all of them add the tiles up. Every tile is a
                    // submission, so batches of 7 (and of the 4 tokens after them, as matvecs) stream only the last
                    // sliding layer and the full one.
                    data.Add(model, batch, batch == 7 ? layers - 2 : 1, StreamTiles);
                }
                // Its passes take at least 128 rows (DmlAttention.RowFloor); the second batch starts past the window.
                data.Add(model, 128, -1, Dml);
                data.Add(model, 256, -1, Dml);
            }
            return data;
        }
    }

    /// <summary>Chunks of the reference that the <see cref="StreamTiles"/> cases compare, instead of all 8.</summary>
    private const int TiledChunks = 2;

    private Engine LoadTiled(string model, int batch, int gpuLayers)
    {
        StreamedLayer.PartBytesForTest.Value = 300_000;
        try
        {
            return Load(model, batch, gpuLayers, StreamTiles);
        }
        finally
        {
            StreamedLayer.PartBytesForTest.Value = null;
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void TeacherForcedLogits(string model, int batch, int gpuLayers, string path)
    {
        using Engine engine = path == StreamTiles ? LoadTiled(model, batch, gpuLayers) : Load(model, batch, gpuLayers, path);
        Assert.Equal(gpuLayers < 0 ? engine.Config.LayerCount : gpuLayers, engine.Placement?.GpuLayers ?? 0);
        if (path is Tiled or Grouped or PerHead)
        {
            Model.ModelConfig c = engine.Config;
            Assert.Equal(path switch
                {
                    Tiled => PrefillAttentionKernel.Tiled,
                    Grouped => PrefillAttentionKernel.Grouped,
                    _ => PrefillAttentionKernel.PerHead,
                },
                PrefillAttention.KernelFor(c.HeadCount, c.HeadCountKv, c.HeadDim, batch, 256,
                    engine.Model.Owned.OfType<GpuBackend>().Single().Kernels.Paths));
        }
        DmlAttention? dml = path == Dml ? engine.Model.Owned.OfType<GpuBackend>().Single().Kernels.DmlAttention : null;
        if (path == Dml)
        {
            Skip.If(dml is null, "no DirectML attention on this device");
        }
        // Batches this small run as matvecs, which do not round the activations: they give the F32 weights' logits.
        string reference = batch <= GpuKernels.MatVecMaxRows && !model.EndsWith("-f32", StringComparison.Ordinal)
            ? model + "-f32"
            : model;
        LlamaLogitsFile expected = MuseGlimmerTests.Reference(reference);
        int chunks = path == StreamTiles ? TiledChunks : expected.NChunk;
        ParityReport r = LogitsParity.Compare(engine, expected, chunks);
        output.WriteLine($"{model}, batches of {batch}, {engine.DeviceSummary}, {path}: {r}");
        // DirectML computes the attention in fp16.
        ParityBounds bounds = path == Dml
            ? new ParityBounds(MinTop1: 0.995, MaxMeanKl: 4e-5, MaxMedianKl: 5e-6)
            : MuseGlimmerTests.Bounds(reference);
        if (path == StreamTiles)
        {
            // Two chunks score 254 positions, so 0.999 would allow no flipped near-tie: allow two. The KL limits stay
            // and find the faults: a query scale off by 0.3% gives a mean KL of 7e-6 there and flips nothing.
            bounds = bounds with { MinTop1 = Math.Min(bounds.MinTop1, 0.992) };
        }
        bounds.Check(r);
        if (path is Stream or StreamTiles)
        {
            // Every batch but one of a single token (256 = 36 x 7 + 4 has none).
            GpuLayerStream stream = engine.Model.Owned.OfType<GpuLayerStream>().Single();
            int batches = (256 + batch - 1) / batch, layers = engine.Config.LayerCount - gpuLayers;
            Assert.True(stream.LayersStreamed >= chunks * batches * layers, $"{stream.LayersStreamed} layers streamed");
        }
        if (dml is not null)
        {
            Assert.True(dml.Enabled, dml.DisabledReason);
            Assert.True(dml.Passes >= 8 * (256 / batch) * engine.Config.LayerCount, $"{dml.Passes} DirectML passes");
        }
    }

    /// <summary>The CPU layers' cache holds the rows the stream computed: a prompt in streamed batches, one token on the CPU,
    /// then streamed batches again, which read their window back from the cache, against every layer on the GPU.</summary>
    [SkippableTheory]
    [InlineData("muse-glimmer-f32")]
    [InlineData("muse-glimmer-grouped-f32")]
    public void StreamedBatchesAndCpuStepsShareTheCache(string model)
    {
        int layers = SyntheticModels.MuseLayers(model);
        var rng = new Random(6);
        int[] tokens = Enumerable.Range(0, 200).Select(_ => rng.Next(256)).ToArray();
        float[] Logits(int gpuLayers, string path)
        {
            using Engine engine = Load(model, 32, gpuLayers, path);
            using Session s = engine.CreateSession();
            return [.. s.EvalAll(tokens.AsSpan(0, 90)), .. s.Eval(tokens.AsSpan(90, 1)), .. s.EvalAll(tokens.AsSpan(91))];
        }
        float[] expected = Logits(layers, Auto);
        double err = ErrorMetrics.L2Rel(Logits(layers / 2, Stream), expected);
        output.WriteLine($"{model}: rel err {err:E2}");
        Assert.True(err < 1e-3, $"{err}");
    }

    /// <summary>A conversation three windows long, rewound to half a window and continued, gives the bits of one that
    /// never went further: the default reserve keeps every row of a context this short.</summary>
    [SkippableTheory]
    [InlineData("muse-glimmer")]
    [InlineData("muse-glimmer-grouped")]
    public void RewindsBehindTheWindow(string model)
    {
        using Engine engine = Load(model, 64);
        int window = engine.Config.SlidingWindow;
        var rng = new Random(5);
        int[] tokens = Enumerable.Range(0, 3 * window).Select(_ => rng.Next(256)).ToArray();
        int[] other = Enumerable.Range(0, 2 * window).Select(_ => rng.Next(256)).ToArray();
        int kept = window / 2;
        float[] Continue(Session s) => [.. s.EvalAll(other.AsSpan(0, window)), .. s.Eval(other.AsSpan(window, 1)), .. s.EvalAll(other.AsSpan(window + 1))];

        float[] rewound, fresh;
        using (Session s = engine.CreateSession())
        {
            s.Eval(tokens.AsSpan(0, kept));
            foreach (int t in tokens.AsSpan(kept))
            {
                s.Eval([t]);
            }
            s.Kv.Truncate(kept);
            Assert.Equal(kept, s.Kv.Length);
            rewound = Continue(s);
        }
        using (Session s = engine.CreateSession())
        {
            s.Eval(tokens.AsSpan(0, kept));
            fresh = Continue(s);
        }
        Assert.Equal(fresh, rewound);
    }
}

/// <summary><see cref="MuseGlimmerGpuChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class MuseGlimmerGpuTests(GpuFixture fixture, ITestOutputHelper output) : MuseGlimmerGpuChecks(fixture, output);

/// <summary><see cref="MuseGlimmerGpuChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class MuseGlimmerWarpTests(WarpFixture fixture, ITestOutputHelper output) : MuseGlimmerGpuChecks(fixture, output);

/// <summary>Teacher-forced parity of the 14.6 GB Muse Glimmer 1.5 30B against llama.cpp, on the default plan: short
/// chunks, and chunks past the 2048-token window. Slow (a load of its own, and llama-perplexity on first use): set
/// DLLM_SLOW_TESTS=1.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class MuseGlimmerModelTests(GpuFixture gpu, ITestOutputHelper output)
{
    /// <summary>Measured with 51 layers and the head on the RX 6800: top-1 98.8% and 98.1%, mean KL 2.9e-3 and 2.8e-3,
    /// median 9.7e-5 and 1.6e-3. The long text's median is the rounding of the activations to int8, which chance alone moves:
    /// llama.cpp is as far from itself there with an fp32 KV cache and without flash attention (1.6e-3, mean 2.8e-3,
    /// top-1 98.4%), and we are 1.3e-3 from it with fp32 GEMMs, at every depth alike.</summary>
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.MuseGlimmer)]
    [SkippableTheory]
    [InlineData("parity_corpus.txt", 512, 1e-3)]
    [InlineData("parity_corpus_long.txt", 3072, 2.5e-3)]
    public void TeacherForcedLogits(string corpus, int ctx, double maxMedianKl)
    {
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.MuseGlimmer_30B, ctx, 2, ComputeDevice.Gpu,
            configure: o => o with { Debug = o.Debug with { PrefillBatch = null } }, corpus: TestModels.DataFile(corpus));
        new ParityBounds(MinTop1: 0.97, MaxMeanKl: 5e-3, MaxMedianKl: maxMedianKl).Check(r);
    }
}
