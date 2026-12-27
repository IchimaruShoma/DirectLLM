using System.Text.RegularExpressions;

namespace DirectLLM.Models;

/// <summary>The method a quantization tag names, by how it stores a block of weights (llama.cpp's
/// <c>ggml-common.h</c> and <c>ggml-quants.c</c>).</summary>
public enum QuantFamily
{
    /// <summary>A tag this build does not know (or none).</summary>
    Unknown,

    /// <summary><c>Qn_0</c>: n-bit integers with one scale per block.</summary>
    Block,

    /// <summary><c>Qn_1</c>: n-bit integers with a scale and an offset per block.</summary>
    BlockOffset,

    /// <summary><c>Qn_K</c>: n-bit integers in blocks grouped into super-blocks, the block scales quantized too. Q2_K,
    /// Q4_K and Q5_K also have an offset per block; Q3_K and Q6_K have none.</summary>
    KQuant,

    /// <summary><c>IQ1</c> to <c>IQ3</c>: groups of weights stored as entries of a fixed codebook.</summary>
    Codebook,

    /// <summary><c>IQ4</c>: 4-bit indices into a fixed table of 16 unevenly spaced values.</summary>
    NonLinear,

    /// <summary><c>MXFP4</c>: 4-bit floating-point numbers with a power-of-two scale per block.</summary>
    Mxfp4,

    /// <summary><c>TQn_0</c>: -1, 0 or 1 times the block's scale.</summary>
    Ternary,

    /// <summary><c>F16</c>, <c>BF16</c> and <c>F32</c>: floating point, not quantized.</summary>
    Unquantized,
}

/// <summary>A quantization tag (<c>Q4_K_M</c>, <c>UD-IQ2_XXS</c>) taken apart. A tag names a mix: what a file really
/// holds is in its tensor table (<see cref="QuantMix"/>).</summary>
public sealed partial record QuantTag
{
    private QuantTag(string raw) => Raw = raw;

    /// <summary>The tag, upper case.</summary>
    public string Raw { get; }

    public QuantFamily Family { get; private init; }

    /// <summary>The nominal width: the n of <c>Qn</c>, or the float's width; 0 for an unknown tag.</summary>
    public int Bits { get; private init; }

    /// <summary><c>S</c>, <c>M</c>, <c>XXS</c>, <c>NL</c> and so on, or <c>MOE</c>; null without one.</summary>
    public string? Suffix { get; private init; }

    /// <summary>The <c>UD-</c> prefix: the publisher uses its own mix.</summary>
    public bool OwnMix { get; private init; }

    public static QuantTag Parse(string? tag)
    {
        string raw = (tag ?? "").Trim().ToUpperInvariant();
        if (Known().Match(raw) is not { Success: true } m)
        {
            return new QuantTag(raw);
        }
        string? suffix = m.Groups["suffix"] is { Success: true } s ? s.Value : null;
        (QuantFamily family, int bits) = m.Groups["base"].Value switch
        {
            "F16" or "BF16" => (QuantFamily.Unquantized, 16),
            "F32" => (QuantFamily.Unquantized, 32),
            "MXFP4" => (QuantFamily.Mxfp4, 4),
            ['T', ..] b => (QuantFamily.Ternary, b[2] - '0'),
            ['I', _, '4', ..] => (QuantFamily.NonLinear, 4),
            ['I', _, char n, ..] => (QuantFamily.Codebook, n - '0'),
            [_, char n, _, 'K'] => (QuantFamily.KQuant, n - '0'),
            [_, char n, _, '1'] => (QuantFamily.BlockOffset, n - '0'),
            { } b => (QuantFamily.Block, b[1] - '0'),
        };
        return new QuantTag(raw) { Family = family, Bits = bits, Suffix = suffix, OwnMix = m.Groups["own"].Success };
    }

    // Only what llama.cpp defines (plus the L and XL mixes publishers add to K-quants), so that every description of a
    // family holds for every tag in it.
    [GeneratedRegex("^(?<own>UD-)?(?:(?<base>Q[12458]_0|Q[45]_1|F16|BF16|F32|TQ[12]_0)|(?<base>Q[2-6]_K)(?:_(?<suffix>XXS|XS|S|M|L|XL))?|" +
                    "(?<base>IQ[1-3])_(?<suffix>XXS|XS|S|M)|(?<base>IQ4)_(?<suffix>XS|NL)|(?<base>MXFP4)(?:_(?<suffix>MOE))?)$",
        RegexOptions.CultureInvariant)]
    private static partial Regex Known();
}
