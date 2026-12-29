using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>What the session knows of a reply token by token (<see cref="ReplyTracker"/>), on a byte vocabulary: which
/// tokens are reasoning, and where a grammar holds, for a think block and for messages to recipients.</summary>
public class ReplyTrackerTests
{
    private static readonly string[] Specials =
        ["<|end|>", "<think>", "</think>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];

    private static BpeTokenizer Tokenizer()
    {
        string[] tokens = [.. Enumerable.Range(0, 256).Select(b => ByteLevel.Encode((byte)b).ToString()), .. Specials];
        int[] types = [.. Enumerable.Repeat((int)TokenType.Normal, 256), .. Enumerable.Repeat((int)TokenType.Control, Specials.Length)];
        var tok = new BpeTokenizer(tokens, types, [], -1, 256, -1, false, "qwen2");
        tok.AddEog("<|eot|>");
        return tok;
    }

    /// <summary>The reply's characters that are reasoning (r), answer under the grammar (a) or neither (.); a special
    /// token is one character.</summary>
    private static string Trace(ChatTemplateKind kind, string prompt, string reply)
    {
        BpeTokenizer tok = Tokenizer();
        var tracker = new ReplyTracker(tok, ChatTemplate.For(kind), tok.Encode(prompt),
            new GenerationOptions { Grammar = Grammar.FromJsonSchema("""{"type": "integer"}""") });
        TokenConstraint constraint = tracker.Constraint!;
        string trace = "";
        foreach (int token in tok.Encode(reply))
        {
            bool held = constraint.Active && token != constraint.ExtraToken;
            Assert.True(constraint.Allows(token), $"{tok.TokenText(token)} after {trace}");
            TokenPiece piece = tracker.Push(token, out bool stop);
            Assert.False(stop);
            trace += piece.IsReasoning ? 'r' : held ? 'a' : '.';
        }
        // The answer is complete, and nothing but the end may follow it.
        Assert.True(constraint.Active);
        Assert.True(constraint.Allows(tok.Find("<|eot|>")!.Value));
        Assert.False(constraint.Allows(tok.Find("<|eom|>")!.Value));
        Assert.False(constraint.Allows(tok.Encode("x")[0]));
        return trace;
    }

    [Theory]
    [InlineData("q", "<think>x</think>12", "rrraa")]
    [InlineData("q", "12", "aa")]
    [InlineData("q<think>", "x</think>12", "rraa")]
    [InlineData("q<think></think>", "12", "aa")]
    public void ThinkBlock(string prompt, string reply, string trace) => Assert.Equal(trace, Trace(ChatTemplateKind.Qwen4, prompt, reply));

    [Theory]
    [InlineData("<|start|>user<|message|>q<|eot|><|start|>assistant", " to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>12",
        ".........r....................aa")]
    [InlineData("<|start|>assistant", "<|message|>12", ".aa")]
    [InlineData("<|start|>assistant to=user<|message|>", "12", "aa")]
    [InlineData("a plain text", "12", "aa")]
    public void Messages(string prompt, string reply, string trace) => Assert.Equal(trace, Trace(ChatTemplateKind.MuseGlimmer15, prompt, reply));

    /// <summary>A choice (<see cref="GenerationOptions.Choice"/>) holds from the first token, wherever the framing says the
    /// reply is: one of the texts, whole, and then only its end token, which ends the generation.</summary>
    [Fact]
    public void AChoiceIsOneOfItsTexts()
    {
        BpeTokenizer tok = Tokenizer();
        int end = tok.Find("<|message|>")!.Value;
        var tracker = new ReplyTracker(tok, ChatTemplate.For(ChatTemplateKind.MuseGlimmer15), tok.Encode("<|start|>assistant"),
            new GenerationOptions { Choice = new TokenChoice(Grammar.OneOf([" to=f", " to=foo", " to=bar"]), end) });
        TokenConstraint constraint = tracker.Constraint!;
        // What may come next, by the token check and by the mask.
        string Next()
        {
            var logits = new float[tok.VocabSize];
            constraint.Mask(logits);
            int[] allowed = Enumerable.Range(0, tok.VocabSize).Where(t => constraint.Allows(t)).ToArray();
            Assert.Equal(allowed, Enumerable.Range(0, tok.VocabSize).Where(t => logits[t] == 0));
            return string.Join(' ', allowed.Select(t => t < 256 ? ((char)ByteLevel.Decode(tok.TokenText(t))[0]).ToString() : tok.TokenText(t)).Order(StringComparer.Ordinal));
        }
        string trace = "";
        foreach (int token in tok.Encode(" to=foo"))
        {
            trace += Next() + ",";
            tracker.Push(token, out bool stop);
            Assert.False(stop);
        }
        Assert.Equal(" ,t,o,=,b f,<|message|> o,o,", trace);
        Assert.Equal("<|message|>", Next());
        tracker.Push(end, out bool ended);
        Assert.True(ended);
    }

    /// <summary>Marks written as ordinary text are text, and a message start ends an open message.</summary>
    [Fact]
    public void QuotedMarksAreText()
    {
        BpeTokenizer tok = Tokenizer();
        ReplyState state = ChatTemplate.For(ChatTemplateKind.MuseGlimmer15).ReplyFraming.Track(tok, tok.Encode("<|start|>assistant to=user<|message|>"));
        Assert.All(tok.EncodeText("a <|eom|> b"), t => Assert.Equal(ReplyPart.Answer, state.Push(t)));
        Assert.True(state.InAnswer);
        Assert.Equal(ReplyPart.Frame, state.Push(tok.Find("<|start|>")!.Value));
        Assert.False(state.InAnswer);
        // Text where the header should be is an answer.
        Assert.All(tok.EncodeText("assistant"), t => Assert.Equal(ReplyPart.Frame, state.Push(t)));
        Assert.All(tok.EncodeText("Hi"), t => Assert.Equal(ReplyPart.Answer, state.Push(t)));
    }
}
