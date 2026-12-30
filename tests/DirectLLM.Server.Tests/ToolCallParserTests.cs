using System.Text.Json.Nodes;
using DirectLLM.Server;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests;

/// <summary>The streaming tool call parser on whole, split and character-by-character output, for both syntaxes, and
/// on malformed and cut-off calls.</summary>
public class ToolCallParserTests
{
    private static readonly ToolSchemas Schemas = new([
        JsonNode.Parse("""
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
              "city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"}, "opts": {"type": ["object", "null"]}}}}}
            """)!,
    ]);

    /// <summary>A parameter that may be a string keeps text that only looks like another type, as llama.cpp's
    /// may_be_string: whichever keyword of the schema says so.</summary>
    [Theory]
    [InlineData("""{"enum": ["1", "2"]}""", "1", "\"1\"")]
    [InlineData("""{"enum": ["a", 1]}""", "1", "1")]
    [InlineData("""{"enum": ["a", 1]}""", "2", "\"2\"")]
    [InlineData("""{"enum": [1, 2]}""", "1", "1")]
    [InlineData("""{"const": "true"}""", "true", "\"true\"")]
    [InlineData("""{"const": true}""", "true", "true")]
    [InlineData("""{"anyOf": [{"type": "string"}, {"type": "null"}]}""", "90210", "\"90210\"")]
    [InlineData("""{"anyOf": [{"type": "string"}, {"type": "null"}]}""", "null", "null")]
    [InlineData("""{"oneOf": [{"type": "integer"}, {"type": "string"}]}""", "42", "42")]
    [InlineData("""{"oneOf": [{"type": "integer"}, {"type": "string"}]}""", "4.5", "\"4.5\"")]
    [InlineData("""{"type": ["string", "null"]}""", "90210", "\"90210\"")]
    [InlineData("""{"type": ["string", "null"]}""", "\"x\"", "\"\\\"x\\\"\"")]
    [InlineData("""{"type": ["string", "object"]}""", "{\"a\": 1}", "{\"a\":1}")]
    [InlineData("""{"$ref": "#/$defs/zip"}""", "90210", "\"90210\"")]
    [InlineData("""{"$ref": "#/$defs/loop"}""", "90210", "90210")]
    [InlineData("""{"$ref": "#/$defs/missing"}""", "90210", "90210")]
    [InlineData("""{"allOf": [{"type": "string"}, {"description": "x"}]}""", "90210", "\"90210\"")]
    [InlineData("""{"allOf": [{"type": ["string", "integer"]}, {"type": "integer"}]}""", "90210", "90210")]
    [InlineData("""{"pattern": "^[0-9]+$"}""", "90210", "\"90210\"")]
    [InlineData("""{"description": "anything"}""", "90210", "90210")]
    [InlineData("true", "90210", "90210")]
    public void ArgumentsThatMayBeStrings(string schema, string value, string expected)
    {
        var schemas = new ToolSchemas([JsonNode.Parse($$$"""
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {{{schema}}} },
             "$defs": {"zip": {"type": "string"}, "loop": {"anyOf": [{"$ref": "#/$defs/loop"}, {"$ref": "#/$defs/loop"}]} } } } }
            """)!]);
        var xml = ToolCallParser.For(ToolCallSyntax.Xml, schemas);
        xml.Push($"<tool_call>\n<function=f>\n<parameter=x>\n{value}\n</parameter>\n</function>\n</tool_call>");
        var atem = ToolCallParser.For(ToolCallSyntax.Atem, schemas);
        atem.Push($"<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"x\">{value}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        Assert.Equal($"{{\"x\": {expected}}}", Assert.Single(xml.Calls).Arguments);
        Assert.Equal($"{{\"x\": {expected}}}", Assert.Single(atem.Calls).Arguments);
    }

    /// <summary>The content text and the calls (id, name, arguments assembled from the deltas) of a run.</summary>
    private static (string Content, List<(string Id, string Name, string Args)> Calls, List<TextDelta> Deltas) Run(
        ToolCallParser p, IEnumerable<string> pieces)
    {
        var deltas = new List<TextDelta>();
        foreach (string piece in pieces)
        {
            deltas.AddRange(p.Push(piece));
        }
        deltas.AddRange(p.Flush());
        var calls = new List<(string Id, string Name, string Args)>();
        foreach (TextDelta d in deltas)
        {
            if (d.ToolCall is not { } t)
            {
                continue;
            }
            if (t.Id is not null)
            {
                Assert.Equal(calls.Count, t.Index);
                Assert.Equal("", t.Arguments);
                calls.Add((t.Id, t.Name!, ""));
            }
            else
            {
                Assert.Equal(calls.Count - 1, t.Index);
                calls[^1] = calls[^1] with { Args = calls[^1].Args + t.Arguments };
            }
        }
        // The assembled deltas are the finished calls.
        Assert.Equal(p.Calls.Select(c => (c.Id, c.Name, c.Arguments)), calls);
        return (string.Concat(deltas.Where(d => d.ToolCall is null).Select(d => d.Text)), calls, deltas);
    }

    private static int _ids;

    private static ToolCallParser Xml(bool parallel = true) => ToolCallParser.For(ToolCallSyntax.Xml, Schemas, parallel, () => $"call_{_ids++}");

    private static ToolCallParser Json() => ToolCallParser.For(ToolCallSyntax.Json, null, true, () => $"call_{_ids++}");

    private const string XmlOutput =
        "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n" +
        "<parameter=zip>\n10001\n</parameter>\n<parameter=opts>\n{\"a\": [1, true]}\n</parameter>\n</function>\n</tool_call>\n" +
        "<tool_call>\n<function=other>\n<parameter=x>\n1.5\n</parameter>\n<parameter=y>\nnot json\n</parameter>\n</function>\n</tool_call>";

    private static void CheckXml((string Content, List<(string Id, string Name, string Args)> Calls, List<TextDelta> Deltas) r)
    {
        Assert.Equal("Let me check.", r.Content);
        Assert.Equal(2, r.Calls.Count);
        Assert.Equal("get_weather", r.Calls[0].Name);
        // String-typed parameters stay strings even when they look like numbers; others are JSON when they parse.
        Assert.Equal("""{"city": "New York", "days": 3, "zip": "10001", "opts": {"a":[1,true]}}""", r.Calls[0].Args);
        Assert.Equal("other", r.Calls[1].Name);
        Assert.Equal("""{"x": 1.5, "y": "not json"}""", r.Calls[1].Args);
        Assert.NotEqual(r.Calls[0].Id, r.Calls[1].Id);
        Assert.True(JsonNode.Parse(r.Calls[0].Args) is JsonObject);
    }

    [Fact]
    public void XmlWhole() => CheckXml(Run(Xml(), [XmlOutput]));

    [Fact]
    public void XmlCharacterByCharacter()
    {
        var r = Run(Xml(), XmlOutput.Select(c => c.ToString()));
        CheckXml(r);
        // The call is announced before its arguments, which grow one parameter at a time.
        int start = r.Deltas.FindIndex(d => d.ToolCall?.Name == "get_weather");
        Assert.Equal(["{\"city\": \"New York\"", ", \"days\": 3"], r.Deltas.Skip(start + 1).Take(2).Select(d => d.ToolCall!.Arguments));
        // No content delta carries tag text.
        Assert.DoesNotContain(r.Deltas, d => d.ToolCall is null && d.Text.Contains('<'));
    }

    [Fact]
    public void XmlEverySplitPoint()
    {
        for (int i = 0; i <= XmlOutput.Length; i += 3)
        {
            for (int j = i; j <= XmlOutput.Length; j += 7)
            {
                CheckXml(Run(Xml(), [XmlOutput[..i], XmlOutput[i..j], XmlOutput[j..]]));
            }
        }
    }

    [Fact]
    public void JsonCalls()
    {
        const string Output = "Sure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>\n" +
                              "<tool_call>\n{\"name\": \"s\", \"arguments\": \"{\\\"q\\\": 1}\"}\n</tool_call>";
        foreach (string[] pieces in new[] { new[] { Output }, Output.Select(c => c.ToString()).ToArray() })
        {
            var r = Run(Json(), pieces);
            Assert.Equal("Sure.", r.Content);
            Assert.Equal([("get_weather", """{"city":"Paris","days":2}"""), ("s", """{"q": 1}""")], r.Calls.Select(c => (c.Name, c.Args)));
        }
    }

    [Fact]
    public void TextWithoutCallsPassesThrough()
    {
        foreach (ToolCallParser p in new[] { Xml(), Json() })
        {
            var r = Run(p, ["a < b and <tool", "s> are fine\n", "\n"]);
            Assert.Equal("a < b and <tools> are fine\n\n", r.Content);
            Assert.Empty(r.Calls);
        }
    }

    [Fact]
    public void MalformedCallsBecomeText()
    {
        // No <function=...>: the call text is answer text.
        var r = Run(Xml(), ["x <tool_call>\nhello</tool_call> y"]);
        Assert.Empty(r.Calls);
        Assert.Equal("x<tool_call>\nhello</tool_call> y", r.Content);
        // Invalid JSON.
        r = Run(Json(), ["<tool_call>\n{\"name\": oops}\n</tool_call>after"]);
        Assert.Empty(r.Calls);
        Assert.Equal("<tool_call>\n{\"name\": oops}\n</tool_call>after", r.Content);
        // A call that never starts its function before the end.
        r = Run(Xml(), ["text<tool_call>\n<func"]);
        Assert.Empty(r.Calls);
        Assert.Equal("text<tool_call>\n<func", r.Content);
    }

    [Fact]
    public void LenientXml()
    {
        // Missing </parameter> and </tool_call>; a call after a malformed one still parses.
        var p = Xml();
        var r = Run(p, ["<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n<parameter=days>\n2\n</function>"]);
        Assert.Equal([("get_weather", """{"city": "Rome", "days": 2}""")], r.Calls.Select(c => (c.Name, c.Args)));
        Assert.False(p.Truncated);
        Assert.Equal("", r.Content);
    }

    [Fact]
    public void CutOffCallIsClosed()
    {
        var p = Xml();
        var r = Run(p, ["<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n4"]);
        Assert.True(p.Truncated);
        Assert.Equal([("get_weather", """{"city": "Oslo"}""")], r.Calls.Select(c => (c.Name, c.Args)));
    }

    [Fact]
    public void SingleCallWhenNotParallel()
    {
        var p = Xml(parallel: false);
        var r = Run(p, [XmlOutput]);
        Assert.Single(r.Calls);
        Assert.True(p.Done);
    }

    [Fact]
    public void OutputFilterSplitsThinkingContentAndCalls()
    {
        // Qwen4 compact layout: the prompt opened <think>; the model may also start a call without closing the block.
        foreach (string output in new[]
                 {
                     "plan it</think>I will call.<tool_call>\n<function=f>\n</function>\n</tool_call>",
                     "plan it<tool_call>\n<function=f>\n</function>\n</tool_call>",
                 })
        {
            for (int split = 0; split <= output.Length; split++)
            {
                var filter = new OutputFilter(["call"], parseThinking: true, startInReasoning: true,
                    ToolCallParser.For(ToolCallSyntax.Xml, newId: () => "id"));
                var deltas = filter.Push(output[..split]);
                deltas.AddRange(filter.Push(output[split..]));
                deltas.AddRange(filter.Flush());
                Assert.Equal("plan it", string.Concat(deltas.Where(d => d.IsReasoning).Select(d => d.Text)));
                // The stop string "call" cuts the answer text but not the call itself.
                Assert.Equal(output.Contains("I will") ? "I will " : "", string.Concat(deltas.Where(d => !d.IsReasoning && d.ToolCall is null).Select(d => d.Text)));
                Assert.Equal(output.Contains("I will") ? 0 : 2, deltas.Count(d => d.ToolCall is not null));
            }
        }
    }

    /// <summary>The answer text (trimmed) and the parser of a Llama 3 bare-JSON run.</summary>
    private static (string Content, ToolCallParser Parser) Bare(IEnumerable<string> pieces)
    {
        var parser = ToolCallParser.For(ToolCallSyntax.BareJson);
        var deltas = new List<TextDelta>();
        foreach (string piece in pieces)
        {
            deltas.AddRange(parser.Push(piece));
        }
        deltas.AddRange(parser.Flush());
        return (string.Concat(deltas.Where(d => d.ToolCall is null).Select(d => d.Text)).Trim(), parser);
    }

    [Theory]
    [InlineData("<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}")]
    [InlineData("{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}")]
    [InlineData("  {\"type\": \"function\", \"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}\n")]
    [InlineData("<|python_tag|>{\"type\": \"function\", \"function\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}")]
    [InlineData("{\"function\": {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}}")]
    public void BareJsonReplyIsACall(string reply)
    {
        // Llama 3: the call is the whole reply, optionally after <|python_tag|>; character by character it is held whole.
        (string content, ToolCallParser parser) = Bare(reply.Select(c => c.ToString()));
        Assert.Equal("", content);
        ParsedToolCall call = Assert.Single(parser.Calls);
        Assert.Equal("get_weather", call.Name);
        Assert.Equal("{\"city\":\"Paris\"}", call.Arguments);
    }

    [Fact]
    public void BareJsonCallsFollowEachOtherAndCutOffObjectsStayText()
    {
        const string Calls = "{\"name\": \"a\", \"parameters\": {\"s\": \"}{\"}}; {\"name\": \"b\", \"parameters\": {}};";
        foreach (IEnumerable<string> pieces in new[] { [Calls], Calls.Select(c => c.ToString()) })
        {
            (string content, ToolCallParser calls) = Bare(pieces);
            Assert.Equal(["a", "b"], calls.Calls.Select(c => c.Name));
            Assert.Equal("{\"s\":\"}{\"}", calls.Calls[0].Arguments);
            Assert.Equal("", content);
        }

        // A second call cut off is dropped, not shown as text.
        (string cutContent, ToolCallParser cut) = Bare(["{\"name\": \"a\", \"parameters\": {}}; {\"type\": \"function\", \"func"]);
        Assert.Equal("a", Assert.Single(cut.Calls).Name);
        Assert.Equal("", cutContent);

        (string text, ToolCallParser none) = Bare(["{\"name\": \"a\", \"param"]);
        Assert.Empty(none.Calls);
        Assert.Equal("{\"name\": \"a\", \"param", text);
    }

    [Fact]
    public void BareJsonAnswersStreamAndJsonWithoutANameStaysText()
    {
        var parser = ToolCallParser.For(ToolCallSyntax.BareJson);
        Assert.Equal([new TextDelta(false, "It is")], parser.Push("It is"));
        Assert.Equal([new TextDelta(false, " {\"name\": 1}")], parser.Push(" {\"name\": 1}"));

        (string content, ToolCallParser json) = Bare(["{\"answer\": ", "42}"]);
        Assert.Empty(json.Calls);
        Assert.Equal("{\"answer\": 42}", content);
    }

    [Fact]
    public void FlushReleasesHeldBackTextWhenTheReplyStops()
    {
        // "<tool" might start a call: held back until the reply ends, then shown as text.
        var parser = ToolCallParser.For(ToolCallSyntax.Xml);
        List<TextDelta> pushed = [.. parser.Push("a "), .. parser.Push("<tool")];
        Assert.DoesNotContain("<tool", string.Concat(pushed.Select(p => p.Text)));
        Assert.Equal("a <tool", string.Concat(pushed.Concat(parser.Flush()).Select(p => p.Text)));
    }
}
