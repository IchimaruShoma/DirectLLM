using DirectLLM.Models;

namespace DirectLLM.Tests;

/// <summary>Quantization tags taken apart, and what the catalog's files hold by their stored headers.</summary>
public sealed class QuantTagTests
{
    [Theory]
    [InlineData("Q4_0", QuantFamily.Block, 4, null)]
    [InlineData("Q5_1", QuantFamily.BlockOffset, 5, null)]
    [InlineData("Q8_0", QuantFamily.Block, 8, null)]
    [InlineData("Q4_K_M", QuantFamily.KQuant, 4, "M")]
    [InlineData("q6_k", QuantFamily.KQuant, 6, null)]
    [InlineData("UD-Q4_K_XL", QuantFamily.KQuant, 4, "XL", true)]
    [InlineData("IQ2_XXS", QuantFamily.Codebook, 2, "XXS")]
    [InlineData("IQ4_XS", QuantFamily.NonLinear, 4, "XS")]
    [InlineData("IQ4_NL", QuantFamily.NonLinear, 4, "NL")]
    [InlineData("MXFP4", QuantFamily.Mxfp4, 4, null)]
    [InlineData("MXFP4_MOE", QuantFamily.Mxfp4, 4, "MOE")]
    [InlineData("TQ1_0", QuantFamily.Ternary, 1, null)]
    [InlineData("BF16", QuantFamily.Unquantized, 16, null)]
    [InlineData("F32", QuantFamily.Unquantized, 32, null)]
    [InlineData("Q4_X_Y", QuantFamily.Unknown, 0, null)]
    [InlineData("Q4_K_M_L", QuantFamily.Unknown, 0, null)]
    [InlineData(null, QuantFamily.Unknown, 0, null)]
    public void TagsAreTakenApart(string? raw, QuantFamily family, int bits, string? suffix, bool ownMix = false)
    {
        QuantTag tag = QuantTag.Parse(raw);
        Assert.Equal((raw ?? "").ToUpperInvariant(), tag.Raw);
        Assert.Equal((family, bits, suffix, ownMix), (tag.Family, tag.Bits, tag.Suffix, tag.OwnMix));
    }

    private static QuantMix Mix(string id)
    {
        using Gguf.GgufFile header = Catalog.Embedded().Entries.Single(e => e.Id == id).OpenHeader();
        return QuantMix.Of(header)!;
    }

    [Fact]
    public void MixesComeFromTheTensorTable()
    {
        QuantMix qwen3 = Mix("qwen3-8b-q4_k_m");
        Assert.Equal(["Q4_K", "Q6_K"], qwen3.Shares.Take(2).Select(s => s.Type));
        Assert.Equal(0.80, qwen3.Shares[0].Share, 0.01);
        Assert.Equal(0.20, qwen3.Shares[1].Share, 0.01);
        Assert.Equal(4.9, qwen3.BitsPerWeight, 0.05);

        // This publisher's Q8_0 keeps over a third of the weights at 4 bits.
        CatalogEntry q8 = Catalog.Embedded().Entries.Single(e => e.Name == "Qwen4-35B-A3B" && e.Quant == "Q8_0");
        Assert.Equal(7.1, Mix(q8.Id).BitsPerWeight, 0.05);
    }

    [Fact]
    public void EveryCatalogTagIsKnownAndEveryHeaderHasAMix()
    {
        foreach (CatalogEntry e in Catalog.Embedded().Entries)
        {
            Assert.NotEqual(QuantFamily.Unknown, QuantTag.Parse(e.Quant).Family);
            QuantMix mix = Mix(e.Id);
            Assert.Equal(1, mix.Shares.Sum(s => s.Share), 6);
            Assert.InRange(mix.BitsPerWeight, 1, 32);
        }
    }
}
