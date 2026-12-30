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

    /// <summary>[^\s\p{L}\p{N}], and past the end.</summary>
    private static bool IsPunctuation(byte f) => (f & (Whitespace | Letter | Number)) == 0;

    /// <summary>Splits <paramref name="source"/> into words.</summary>
    public static List<string> Split(string source)
    {
        var text = new CodePoints(source);
        var words = new List<string>();
        for (int pos = 0; pos < text.Count;)
        {
            int end = MatchAt(text, pos);
            words.Add(text.Slice(pos, end));
            pos = end;
        }
        return words;
    }

    /// <summary>The end of the match at <paramref name="pos"/>; every code point starts one.</summary>
    private static int MatchAt(in CodePoints text, int pos)
    {
        int n = text.Count;
        // The two word alternatives, each with its optional leading character taken first, then without it.
        bool prefix = (text.Flags(pos) & (Letter | Number)) == 0 && text[pos] is not ('\r' or '\n');
        int end = prefix ? MatchLowerWord(text, pos + 1) : -1;
        end = end < 0 ? MatchLowerWord(text, pos) : end;
        end = end < 0 && prefix ? MatchUpperWord(text, pos + 1) : end;
        end = end < 0 ? MatchUpperWord(text, pos) : end;
        if (end >= 0)
        {
            return end + ContractionLength(text, end);
        }

        // \p{N}{1,3}
        if ((text.Flags(pos) & Number) != 0)
        {
            end = pos + 1;
            while (end < pos + 3 && (text.Flags(end) & Number) != 0)
            {
                end++;
            }
            return end;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n/]*
        int first = text[pos] == ' ' ? pos + 1 : pos;
        if (first < n && IsPunctuation(text.Flags(first)))
        {
            end = first + 1;
            while (end < n && IsPunctuation(text.Flags(end)))
            {
                end++;
            }
            while (text[end] is '\r' or '\n' or '/')
            {
                end++;
            }
            return end;
        }

        // Only whitespace is left.
        int lastNewline = -1;
        for (end = pos; (text.Flags(end) & Whitespace) != 0; end++)
        {
            if (text[end] is '\r' or '\n')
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
    private static int MatchLowerWord(in CodePoints text, int pos)
    {
        int end = pos, shared = -1;
        for (; IsUpper(text.Flags(end)); end++)
        {
            if (IsLower(text.Flags(end)))
            {
                shared = end;
            }
        }
        if (!IsLower(text.Flags(end)))
        {
            return shared < 0 ? -1 : shared + 1;
        }
        while (IsLower(text.Flags(end)))
        {
            end++;
        }
        return end;
    }

    /// <summary>[upper]+[lower]* at <paramref name="pos"/>: its end, or -1.</summary>
    private static int MatchUpperWord(in CodePoints text, int pos)
    {
        int end = pos;
        while (IsUpper(text.Flags(end)))
        {
            end++;
        }
        if (end == pos)
        {
            return -1;
        }
        while (IsLower(text.Flags(end)))
        {
            end++;
        }
        return end;
    }

    /// <summary>The length of (?i:'s|'t|'re|'ve|'m|'ll|'d)? at <paramref name="pos"/>.</summary>
    private static int ContractionLength(in CodePoints text, int pos)
    {
        if (text[pos] != '\'')
        {
            return 0;
        }
        int a = Fold(text[pos + 1]);
        if (a is 's' or 't' or 'm' or 'd')
        {
            return 2;
        }
        int b = Fold(text[pos + 2]);
        return (a, b) is ('r', 'e') or ('v', 'e') or ('l', 'l') ? 3 : 0;
    }

    /// <summary>Simple case folding, as far as the contractions need it: U+017F (long s) folds to s.</summary>
    private static int Fold(int c) => c is >= 'A' and <= 'Z' ? c + 32 : c == 0x017F ? 's' : c;
}
