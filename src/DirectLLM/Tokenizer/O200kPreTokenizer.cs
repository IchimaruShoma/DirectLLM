using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>The o200k pre-tokenizer (GPT-4o's), which llama.cpp uses for <c>inkling2</c>: a hand-written matcher for
/// llama.cpp's LLAMA_VOCAB_PRE_TYPE_GPT4O pattern (src/llama-vocab.cpp), leftmost alternative first:
/// <code>
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
/// \p{N}{1,3}
///  ?[^\s\p{L}\p{N}]+[\r\n/]*
/// \s*[\r\n]+|\s+(?!\S)|\s+
/// </code>
/// So a word splits where its case changes from lower to upper, and a contraction stays with its word. Code point classes
/// come from llama.cpp's tables (<see cref="UnicodeFlags"/>), not from .NET.</summary>
internal static class O200kPreTokenizer
{
    private const byte Letter = UnicodeFlags.Letter, Number = UnicodeFlags.Number, Whitespace = UnicodeFlags.Whitespace;
    private const byte LetterOrMark = UnicodeFlags.Letter | UnicodeFlags.Mark;

    /// <summary>[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]</summary>
    private static bool IsUpper(byte f) => (f & LetterOrMark) != 0 && (f & UnicodeFlags.Lower) == 0;

    /// <summary>[\p{Ll}\p{Lm}\p{Lo}\p{M}]</summary>
    private static bool IsLower(byte f) => (f & LetterOrMark) != 0 && (f & UnicodeFlags.UpperOrTitle) == 0;

    /// <summary>[^\s\p{L}\p{N}]</summary>
    private static bool IsPunctuation(byte f) => (f & (Whitespace | Letter | Number)) == 0;

    /// <summary>Splits <paramref name="text"/> into words.</summary>
    public static List<string> Split(string text)
    {
        var cpts = new List<int>(text.Length);
        var offsets = new List<int>(text.Length + 1);
        int charPos = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            cpts.Add(r.Value);
            offsets.Add(charPos);
            charPos += r.Utf16SequenceLength;
        }
        offsets.Add(charPos);
        int n = cpts.Count;
        var flags = new byte[n];
        for (int i = 0; i < n; i++)
        {
            flags[i] = UnicodeFlags.Get(cpts[i]);
        }

        var words = new List<string>();
        for (int pos = 0; pos < n;)
        {
            int end = MatchAt(cpts, flags, pos);
            words.Add(text[offsets[pos]..offsets[end]]);
            pos = end;
        }
        return words;
    }

    /// <summary>The end of the match at <paramref name="pos"/>; every code point starts one.</summary>
    private static int MatchAt(List<int> cpts, byte[] flags, int pos)
    {
        int n = flags.Length;
        // The two word alternatives, each with its optional leading character taken first, then without it.
        bool prefix = (flags[pos] & (Letter | Number)) == 0 && cpts[pos] is not ('\r' or '\n');
        int end = prefix ? MatchLowerWord(flags, pos + 1) : -1;
        end = end < 0 ? MatchLowerWord(flags, pos) : end;
        end = end < 0 && prefix ? MatchUpperWord(flags, pos + 1) : end;
        end = end < 0 ? MatchUpperWord(flags, pos) : end;
        if (end >= 0)
        {
            return end + ContractionLength(cpts, end);
        }

        // \p{N}{1,3}
        if ((flags[pos] & Number) != 0)
        {
            end = pos + 1;
            while (end < n && end < pos + 3 && (flags[end] & Number) != 0)
            {
                end++;
            }
            return end;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
        int first = cpts[pos] == ' ' ? pos + 1 : pos;
        if (first < n && IsPunctuation(flags[first]))
        {
            end = first + 1;
            while (end < n && IsPunctuation(flags[end]))
            {
                end++;
            }
            while (end < n && cpts[end] is '\r' or '\n' or '/')
            {
                end++;
            }
            return end;
        }

        // Only whitespace is left.
        int lastNewline = -1;
        for (end = pos; end < n && (flags[end] & Whitespace) != 0; end++)
        {
            if (cpts[end] is '\r' or '\n')
            {
                lastNewline = end;
            }
        }
        // \s*[\r\n]+
        if (lastNewline >= 0)
        {
            return lastNewline + 1;
        }
        // \s+(?!\S), else \s+: the last space before a word is left to it.
        return end < n && end - pos > 1 ? end - 1 : end;
    }

    /// <summary>[upper]*[lower]+ at <paramref name="pos"/>: its end, or -1. The classes share the caseless letters and
    /// the marks, so without a lowercase letter after the first run the regex backtracks to the last of those.</summary>
    private static int MatchLowerWord(byte[] flags, int pos)
    {
        int end = pos, shared = -1;
        for (; end < flags.Length && IsUpper(flags[end]); end++)
        {
            if (IsLower(flags[end]))
            {
                shared = end;
            }
        }
        if (end == flags.Length || !IsLower(flags[end]))
        {
            return shared < 0 ? -1 : shared + 1;
        }
        while (end < flags.Length && IsLower(flags[end]))
        {
            end++;
        }
        return end;
    }

    /// <summary>[upper]+[lower]* at <paramref name="pos"/>: its end, or -1.</summary>
    private static int MatchUpperWord(byte[] flags, int pos)
    {
        int end = pos;
        while (end < flags.Length && IsUpper(flags[end]))
        {
            end++;
        }
        if (end == pos)
        {
            return -1;
        }
        while (end < flags.Length && IsLower(flags[end]))
        {
            end++;
        }
        return end;
    }

    /// <summary>The length of (?i:'s|'t|'re|'ve|'m|'ll|'d)? at <paramref name="pos"/>.</summary>
    private static int ContractionLength(List<int> cpts, int pos)
    {
        if (pos + 1 >= cpts.Count || cpts[pos] != '\'')
        {
            return 0;
        }
        int a = Fold(cpts[pos + 1]);
        if (a is 's' or 't' or 'm' or 'd')
        {
            return 2;
        }
        int b = pos + 2 < cpts.Count ? Fold(cpts[pos + 2]) : -1;
        return (a, b) is ('r', 'e') or ('v', 'e') or ('l', 'l') ? 3 : 0;
    }

    /// <summary>Simple case folding, as far as the contractions need it: U+017F (long s) folds to s.</summary>
    private static int Fold(int c) => c is >= 'A' and <= 'Z' ? c + 32 : c == 0x017F ? 's' : c;
}
