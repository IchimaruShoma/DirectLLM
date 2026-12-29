using DirectLLM.Gguf;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>The o200k splitter (the <c>inkling2</c> pre-tokenizer).</summary>
public class O200kPreTokenizerTests
{
    [Theory]
    // Words split where the case goes from lower to upper; an uppercase run takes the lowercase letters after it.
    [InlineData("HTTPServer parseJSONValue ABC", "HTTPServer", " parse", "JSONValue", " ABC")]
    [InlineData("aBcD", "a", "Bc", "D")]
    // Titlecase (U+01C5) counts as uppercase only.
    [InlineData("a\u01C5b\u01C5", "a", "\u01C5b", "\u01C5")]
    // Caseless letters and marks belong to both classes: without a lowercase letter the word ends at the last of them.
    [InlineData("中ABC文abc字Abc", "中ABC文abc字", "Abc")]
    [InlineData("中ABC", "中", "ABC")]
    [InlineData("AB\u0301C", "AB\u0301", "C")]
    [InlineData("\u0301AB", "\u0301", "AB")]
    [InlineData("e\u0301a!\u0301.\u0301 !\u0301.\u0301", "e\u0301a", "!\u0301", ".\u0301", " !\u0301.\u0301")]
    [InlineData("\u02B0A", "\u02B0", "A")]
    // One leading character that is no letter, digit or newline joins the word.
    [InlineData("你好，世界 (x) _y", "你好", "，世界", " (", "x", ")", " _", "y")]
    // Contractions stay with their word, in both cases (U+017F folds to s).
    [InlineData("I'm WE'RE it'S x'\u017F don't", "I'm", " WE'RE", " it'S", " x'\u017F", " don't")]
    [InlineData("'s a'b 'll' l'l", "'s", " a", "'b", " '", "ll", "'", " l", "'l")]
    // Digits in threes, from the left.
    [InlineData("1234567 a12", "123", "456", "7", " a", "12")]
    // Punctuation takes the newlines and slashes after it.
    [InlineData("a.\r\n\n/b //\n/\n c", "a", ".\r\n\n/", "b", " //\n/\n", " c")]
    [InlineData("/usr/bin://x", "/usr", "/bin", "://", "x")]
    // Whitespace: up to the last newline, else all but the one before a word.
    [InlineData("a \n\t\n  b   1", "a", " \n\t\n", " ", " b", "  ", " ", "1")]
    [InlineData("a   ", "a", "   ")]
    [InlineData(" \u3000\u00A0b", " \u3000", "\u00A0b")]
    [InlineData("\rA\n", "\r", "A", "\n")]
    [InlineData("👋🏽Hi", "👋🏽", "Hi")]
    [InlineData("")]
    public void Splits(string text, params string[] words) => Assert.Equal(words, O200kPreTokenizer.Split(text));

    /// <summary>Muse Glimmer's vocabulary gives llama-tokenize's ids (Data/gen_tokenizer_data.py).</summary>
    [Trait("Category", "Model")]
    [SkippableFact]
    public void MatchesLlamaTokenizeOnCorpus()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.MuseGlimmer_30B));
        BpeTokenizer tok = BpeTokenizer.FromGguf(f);
        Assert.True(tok.AddBos);
        Assert.Equal(200000, tok.BosId);
        TokenizerCorpus.AssertMatches(tok, "tokenizer_inkling2.json");
        foreach (TokenizerCorpus.Case c in TokenizerCorpus.Load("tokenizer_inkling2.json"))
        {
            Assert.Equal(c.Text, tok.Decode(c.Ids));
        }
    }
}
