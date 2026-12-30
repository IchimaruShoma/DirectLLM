using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests;

/// <summary>Replies made of messages to recipients (Muse Glimmer): the cases of llama.cpp's tests/test-chat.cpp ("Muse
/// Glimmer" and "Muse Spark", whose commentary recipient 1.5 has too), each read whole, character by character and
/// split at every position (a mark is a special token, never split), and what llama.cpp's grammar rules out but an unconstrained model may write.</summary>
public class ChannelParserTests
{
    private static JsonNode Tool(string name, string properties) =>
        JsonNode.Parse($"{{\"type\": \"function\", \"function\": {{\"name\": \"{name}\", \"parameters\": {{\"type\": \"object\", \"properties\": {properties}}}}}}}")!;

    private static readonly ToolSchemas Schemas = new([
        Tool("special_function", """{"arg1": {"type": "integer"}}"""),
        Tool("special_function_with_opt", """{"arg1": {"type": "integer"}, "arg2": {"type": "integer"}}"""),
        Tool("typed", """{"s": {"type": "string"}, "n": {"type": ["string", "null"]}, "u": {"type": ["string", "integer"]}, "o": {"type": "object"}, "b": {"type": "boolean"}, "e": {"enum": ["1", "2"]}}"""),
    ]);

    private const string Next = "<|eom|><|start|>assistant";

    private static string Markup(string name, params (string Key, string Value)[] args) =>
        $"<atem:function_calls>\n<atem:invoke name=\"{name}\">\n" +
        string.Concat(args.Select(a => $"<atem:parameter name=\"{a.Key}\">{a.Value}</atem:parameter>\n")) + "</atem:invoke>\n</atem:function_calls>";

    private static readonly string Call = Markup("special_function", ("arg1", "1"));

    private sealed record Result(string Reasoning, string Content, string Calls, bool Truncated, bool Stopped);

    /// <summary>Stands for a mark's first character where the model writes the mark as ordinary text.</summary>
    private const char Quoted = '\u0001';

    private static readonly string[] Marks = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];

    /// <summary>The marks and the text between them.</summary>
    private static string[] Tokens(string text) =>
        Regex.Split(text, "(" + string.Join('|', Marks.Select(Regex.Escape)) + ")").Where(p => p.Length > 0).ToArray();

    private static Result Run(IEnumerable<string> pieces, bool tools, bool parallel, string prompt, string[] stops)
    {
        ToolCallParser? parser = tools ? ToolCallParser.For(ToolCallSyntax.Atem, Schemas, parallel, () => "id") : null;
        ReplyFormat format = ReplyFormat.For(ChatTemplate.For(ChatTemplateKind.MuseGlimmer15).ReplyFraming);
        var filter = new OutputFilter(stops, format.Reader(prompt, parser));
        var deltas = new List<TextDelta>();
        foreach (string p in pieces)
        {
            deltas.AddRange(Marks.Contains(p) ? filter.Mark(p) : filter.Push(p.Replace(Quoted, '<')));
        }
        deltas.AddRange(filter.Flush());
        // The streamed call events assemble into the finished calls.
        var calls = new List<(string Name, string Args)>();
        foreach (ToolCallDelta t in deltas.Where(d => d.ToolCall is not null).Select(d => d.ToolCall!))
        {
            if (t.Name is not null)
            {
                calls.Add((t.Name, ""));
            }
            calls[^1] = calls[^1] with { Args = calls[^1].Args + t.Arguments };
        }
        Assert.Equal((parser?.Calls ?? []).Select(c => (c.Name, c.Arguments)), calls);
        return new Result(string.Concat(deltas.Where(d => d.IsReasoning).Select(d => d.Text)),
            string.Concat(deltas.Where(d => !d.IsReasoning && d.ToolCall is null).Select(d => d.Text)),
            string.Join(" ", calls.Select(c => c.Name + c.Args)), parser?.Truncated == true, filter.Stopped);
    }

    /// <summary>Reads <paramref name="text"/> whole, by character and split in two everywhere, with one result.</summary>
    private static Result Read(string text, bool tools = true, bool parallel = true, string prompt = "<|start|>assistant", string[]? stops = null)
    {
        string[] tokens = Tokens(text);
        Result whole = Run(tokens, tools, parallel, prompt, stops ?? []);
        Assert.Equal(whole, Run(tokens.SelectMany(t => Marks.Contains(t) ? [t] : t.Select(c => c.ToString())), tools, parallel, prompt, stops ?? []));
        for (int t = 0; t < tokens.Length; t++)
        {
            for (int i = 1; i < tokens[t].Length && !Marks.Contains(tokens[t]); i++)
            {
                Assert.Equal(whole, Run([.. tokens[..t], tokens[t][..i], tokens[t][i..], .. tokens[(t + 1)..]], tools, parallel, prompt, stops ?? []));
            }
        }
        return whole;
    }

    private static void Check(string text, string reasoning = "", string content = "", string calls = "", bool tools = true) =>
        Assert.Equal((reasoning, content, calls, false), Read(text, tools) is var r ? (r.Reasoning, r.Content, r.Calls, r.Truncated) : default);

    // ---- llama.cpp, Muse Glimmer

    [Fact]
    public void PlainAnswer() => Check(" to=user<|message|>Hello, world!\nWhat's up?", content: "Hello, world!\nWhat's up?", tools: false);

    [Fact]
    public void CallFirst() => Check(" to=special_function<|message|>" + Call, calls: "special_function{\"arg1\": 1}");

    [Fact]
    public void ACarriageReturnMayEndTheHeader() => Check(" to=special_function\r<|message|>" + Call, calls: "special_function{\"arg1\": 1}");

    [Fact]
    public void ParallelCalls() => Check(
        " to=special_function<|message|>" + Call + Next + " to=special_function_with_opt<|message|>" +
        Markup("special_function_with_opt", ("arg1", "1"), ("arg2", "2")),
        calls: "special_function{\"arg1\": 1} special_function_with_opt{\"arg1\": 1, \"arg2\": 2}");

    [Fact]
    public void CallAfterReasoning() => Check(" to=self<|message|>I'm\nthinking" + Next + " to=special_function<|message|>" + Call,
        reasoning: "I'm\nthinking", calls: "special_function{\"arg1\": 1}");

    [Fact]
    public void AnswerThenCall() => Check(" to=user<|message|>Hello, world!\nWhat's up?" + Next + " to=special_function<|message|>" + Call,
        content: "Hello, world!\nWhat's up?", calls: "special_function{\"arg1\": 1}");

    [Fact]
    public void MarkupInAnAnswerIsText() => Check(" to=user<|message|>You invoke it like this:\n" + Call, content: "You invoke it like this:\n" + Call);

    [Fact]
    public void StructuredOutput() => Check(" to=user<|message|>{\"amount\": 123.45, \"date\": \"2025-12-03\"}",
        content: "{\"amount\": 123.45, \"date\": \"2025-12-03\"}", tools: false);

    [Fact]
    public void StructuredOutputAfterReasoning() => Check(
        " to=self<|message|>I need to output the invoice details in JSON" + Next + " to=user<|message|>{\"amount\": 123.45, \"date\": \"2025-12-03\"}",
        reasoning: "I need to output the invoice details in JSON", content: "{\"amount\": 123.45, \"date\": \"2025-12-03\"}", tools: false);

    [Fact]
    public void MarkupInReasoningIsReasoning() => Check(
        " to=self<|message|>I could use " + Call + " here" + Next + " to=user<|message|>Hello!",
        reasoning: "I could use " + Call + " here", content: "Hello!");

    // ---- llama.cpp, Muse Spark

    [Fact]
    public void AnswerWithEndOfTurn()
    {
        Result r = Read(" to=user<|message|>Hello, world!\nWhat's up?<|eot|>");
        Assert.Equal(("Hello, world!\nWhat's up?", true), (r.Content, r.Stopped));
    }

    [Fact]
    public void CommentaryIsContent() => Check(" to=commentary<|message|>Hello, world!\nWhat's up?" + Next + " to=user<|message|>Done!<|eot|>",
        content: "Hello, world!\nWhat's up?Done!", tools: false);

    [Fact]
    public void CommentaryThenCall() => Check(" to=commentary<|message|>Let me look that up." + Next + " to=special_function<|message|>" + Call,
        content: "Let me look that up.", calls: "special_function{\"arg1\": 1}");

    [Fact]
    public void ReasoningCommentaryAnswer() => Check(
        " to=self<|message|>Thinking." + Next + " to=commentary<|message|>Working on it." + Next + " to=user<|message|>Hello!<|eot|>",
        reasoning: "Thinking.", content: "Working on it.Hello!", tools: false);

    // ---- beyond llama.cpp's cases

    [Fact]
    public void TextIsKeptAsWritten() => Check(" to=self<|message|>\n think \n" + Next + " to=user<|message|> <|eo a < b \n<|eot|>",
        reasoning: "\n think \n", content: " <|eo a < b \n");

    [Fact]
    public void ArgumentsAreTypedByTheSchema() => Check(
        " to=typed<|message|>" + Markup("typed", ("s", "  12\n"), ("n", "null"), ("u", "42"), ("o", "{\"a\": [1, \"é\"]}"), ("b", "true"), ("other", "<b>x</b>")),
        calls: "typed{\"s\": \"  12\\n\", \"n\": null, \"u\": 42, \"o\": {\"a\":[1,\"é\"]}, \"b\": true, \"other\": \"<b>x</b>\"}");

    /// <summary>Marks count only as special tokens: written out, they are text like any other.</summary>
    [Fact]
    public void QuotedMarksAreText()
    {
        Check(" to=user<|message|>Use \u0001|eot|> to end a turn, \u0001|eom|> between, \u0001|start|>user\u0001|message|>x to open one.<|eot|>",
            content: "Use <|eot|> to end a turn, <|eom|> between, <|start|>user<|message|>x to open one.");
        Check(" to=self<|message|>a \u0001|eom|> b" + Next + " to=user<|message|>c", reasoning: "a <|eom|> b", content: "c");
        Check(" to=typed<|message|>" + Markup("typed", ("s", "print('\u0001|eom|>\u0001|eot|>')")) + "<|eot|>",
            calls: "typed{\"s\": \"print('<|eom|><|eot|>')\"}");
        // In place of a header, too.
        Check(" to=user\u0001|message|>Hi", content: " to=user<|message|>Hi");
    }

    [Fact]
    public void AMessageStartEndsAnOpenMessage()
    {
        Check(" to=self<|message|>x<|start|>assistant to=user<|message|>Hi", reasoning: "x", content: "Hi");
        Check(" to=special_function<|message|>" + Call + "<|start|>assistant to=user<|message|>Hi", calls: "special_function{\"arg1\": 1}", content: "Hi");
    }

    /// <summary>The session's view of a reply (<see cref="ReplyFraming.Track"/>) agrees with the parser's about what is
    /// reasoning and what is an answer or a call, token by token, wherever the marks stand.</summary>
    [Fact]
    public void TheSessionAgreesWithTheParser()
    {
        string[] parts = [" to=self", " to=user", " to=f", "assistant", "user", "x", " ", "\n", "\u0001|eom|>", .. Marks];
        BpeTokenizer tok = TinyModel.MuseTokens.Tokenizer;
        var framing = (ChannelFraming)ChatTemplate.For(ChatTemplateKind.MuseGlimmer15).ReplyFraming;
        var random = new Random(1);
        for (int n = 0; n < 3000; n++)
        {
            ReplyState state = framing.Track(tok, tok.Encode("<|start|>user<|message|>q<|eot|><|start|>assistant", parseSpecial: true));
            var parser = new ChannelParser(framing, "<|start|>assistant", ToolCallParser.For(ToolCallSyntax.Atem));
            string trace = "";
            for (int i = 0; i < 12 && !parser.Ended; i++)
            {
                // Mostly well-formed messages, so the walk gets somewhere.
                string part = parts[random.Next(parts.Length)];
                trace += part;
                foreach (int token in Marks.Contains(part) ? [tok.Find(part)!.Value] : tok.EncodeText(part.Replace(Quoted, '<')))
                {
                    state.Push(token);
                }
                List<TextDelta> deltas = Marks.Contains(part) ? parser.Mark(part) : parser.Push(part.Replace(Quoted, '<'));
                Assert.True(parser.InReasoning == state.InReasoning, trace);
                Assert.True(!deltas.Any(d => d.IsReasoning) || state.InReasoning, trace);
                Assert.True(deltas.All(d => d.IsReasoning) || state.InAnswer || Marks.Contains(part), trace);
                Assert.True(!parser.Ended || !state.InAnswer, trace);
            }
        }
    }

    /// <summary>The name ends at its quote, and is a single line.</summary>
    [Fact]
    public void TagNamesEndAtTheQuote()
    {
        Check(" to=f<|message|><atem:function_calls>\n<atem:invoke name=\"typed\" >\n<atem:parameter name=\"s\"  >x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            calls: "typed{\"s\": \"x\"}");
        const string Broken = "<atem:function_calls>\n<atem:invoke name=\"f\n\">\n</atem:invoke>";
        Check(" to=f<|message|>" + Broken, content: Broken);
        const string Attribute = "<atem:invoke name=\"f\" x=\"\">\n</atem:invoke>";
        Check(" to=f<|message|>" + Attribute, content: Attribute);
    }

    [Fact]
    public void NoArguments() => Check(" to=now<|message|>" + Markup("now"), calls: "now{}");

    [Fact]
    public void TheInvokeNamesTheTool() => Check(" to=tool<|message|>" + Markup("web.a&amp;b", ("k&quot;", "&amp;")),
        calls: "web.a&b{\"k\\\"\": \"&amp;\"}");

    [Fact]
    public void AMessageWithTwoCalls() => Check(
        " to=special_function<|message|><atem:function_calls>\n<atem:invoke name=\"a\">\n</atem:invoke>\n<atem:invoke name=\"b\">\n</atem:invoke>\n</atem:function_calls>\n<|eot|>",
        calls: "a{} b{}");

    [Fact]
    public void AToolMessageThatIsNoCallIsText()
    {
        Check(" to=special_function<|message|>{\"arg1\": 1}" + Next + " to=special_function<|message|>" + Call,
            content: "{\"arg1\": 1}", calls: "special_function{\"arg1\": 1}");
        // As written, also after a message that was one.
        Check(" to=special_function<|message|>" + Call + Next + " to=special_function<|message|> \nHi", content: " \nHi", calls: "special_function{\"arg1\": 1}");
        Check(" to=special_function<|message|><atem:function_calls>\nnothing", content: "<atem:function_calls>\nnothing");
        // Without tools nothing is a call.
        Check(" to=special_function<|message|>" + Call, content: Call, tools: false);
    }

    [Fact]
    public void AMissingClosingTagStillEndsTheCall()
    {
        Check(" to=special_function<|message|><atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n<|eot|>",
            calls: "special_function{\"arg1\": 1}");
        Check(" to=special_function<|message|><atem:function_calls>\n<atem:invoke name=\"special_function\">\n<atem:parameter name=\"arg1\">1\n</atem:invoke>\n</atem:function_calls><|eot|>",
            calls: "special_function{\"arg1\": 1}");
    }

    [Fact]
    public void ACutOffCallIsTruncated()
    {
        Result r = Read(" to=special_function_with_opt<|message|><atem:function_calls>\n<atem:invoke name=\"special_function_with_opt\">\n<atem:parameter name=\"arg1\">1</atem:parameter>\n<atem:parameter name=\"arg2\">2");
        Assert.Equal(("special_function_with_opt{\"arg1\": 1}", true), (r.Calls, r.Truncated));
    }

    [Fact]
    public void ACutOffReplyKeepsItsText()
    {
        Check(" to=self<|message|>thin", reasoning: "thin");
        Check(" to=user<|message|>a <|eo", content: "a <|eo");
        Assert.False(Read(" to=user<|message|>a").Stopped);
        Check(" to=us");
        Check(" to=self<|message|>x<|eom|><|start|>ass", reasoning: "x");
        Check("");
    }

    [Fact]
    public void AMissingHeaderIsAnAnswer()
    {
        Check("<|message|>Hi", content: "Hi");
        Check("Hello there", content: "Hello there");
        Check(" to=a < b\nx", content: " to=a < b\nx");
        Check(" to=self<|message|>x<|eom|>Hello", reasoning: "x", content: "Hello");
    }

    [Theory]
    [InlineData("user<|message|>What else?")]
    [InlineData("tool f<|message|>out")]
    public void AnotherRolesHeaderEndsTheReply(string header)
    {
        Result r = Read(" to=user<|message|>Hi" + "<|eom|><|start|>" + header);
        Assert.Equal(("Hi", true), (r.Content, r.Stopped));
        // Text held back for a stop string is still released.
        r = Read(" to=user<|message|>Hi EN" + "<|eom|><|start|>" + header, stops: ["END"]);
        Assert.Equal(("Hi EN", true), (r.Content, r.Stopped));
    }

    [Fact]
    public void ThePromptMayOpenTheMessage()
    {
        Assert.Equal("Hi", Read("Hi", prompt: "<|start|>assistant to=user<|message|>").Content);
        Assert.Equal("Hi", Read("Hi<|eot|>", prompt: "<|start|>assistant to=self<|message|>").Reasoning);
    }

    [Fact]
    public void StopStringsApplyToTheAnswerOnly()
    {
        Result r = Read(" to=self<|message|>a STOP b" + Next + " to=user<|message|>c STOP d", stops: ["STOP", "to=user"]);
        Assert.Equal(("a STOP b", "c ", true), (r.Reasoning, r.Content, r.Stopped));
    }

    [Fact]
    public void WithoutParallelCallsTheReplyEndsAfterTheFirst()
    {
        Result r = Read(" to=a<|message|>" + Markup("a") + Next + " to=b<|message|>" + Markup("b"), parallel: false);
        Assert.Equal(("a{}", true), (r.Calls, r.Stopped));
    }
}
