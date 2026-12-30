using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>What each chat template declares beyond its render (which <see cref="ChatTemplateGoldenTests"/> checks):
/// the call syntax and forced call openings, the reasoning mapping, the turn-end tags.</summary>
public class ChatTemplateFormatTests
{
    [Fact]
    public void EveryKindHasOneTemplate()
    {
        foreach (ChatTemplateKind kind in Enum.GetValues<ChatTemplateKind>())
        {
            Assert.Equal(kind, Assert.Single(ChatTemplate.All, t => t.Kind == kind).Kind);
        }
    }

    /// <summary>Qwen2.5 writes Qwen3's Hermes JSON, Granite 4.2 the Qwen3-Coder XML, Llama 3 bare JSON objects.</summary>
    [Theory]
    [InlineData(ChatTemplateKind.Qwen3, ToolCallSyntax.Json)]
    [InlineData(ChatTemplateKind.Qwen25, ToolCallSyntax.Json)]
    [InlineData(ChatTemplateKind.Qwen35, ToolCallSyntax.Xml)]
    [InlineData(ChatTemplateKind.Qwen4, ToolCallSyntax.Xml)]
    [InlineData(ChatTemplateKind.Granite, ToolCallSyntax.Xml)]
    [InlineData(ChatTemplateKind.Llama3, ToolCallSyntax.BareJson)]
    [InlineData(ChatTemplateKind.MuseGlimmer10, ToolCallSyntax.Atem)]
    [InlineData(ChatTemplateKind.MuseGlimmer15, ToolCallSyntax.Atem)]
    public void SyntaxPerTemplate(Enum kindArg, Enum syntaxArg) =>
        Assert.Equal((ToolCallSyntax)syntaxArg, ChatTemplate.For((ChatTemplateKind)kindArg).ToolCallSyntax);

    [Theory]
    [InlineData(ChatTemplateKind.Qwen3, null, "<tool_call>", "\n")]
    [InlineData(ChatTemplateKind.Qwen3, "f", "<tool_call>", "\n{\"name\": \"f\", \"arguments\": ")]
    [InlineData(ChatTemplateKind.Qwen4, "f", "<tool_call>", "\n<function=f>\n")]
    [InlineData(ChatTemplateKind.Llama3, null, null, "{\"name\": \"")]
    [InlineData(ChatTemplateKind.Llama3, "f<|eot_id|>", null, "{\"name\": \"f<|eot_id|>\", \"parameters\": ")]
    public void ForcedCallOpensTheSyntax(Enum kindArg, string? name, string? tag, string text)
    {
        ChatTemplateKind kind = (ChatTemplateKind)kindArg;
        List<ChatSegment> segments = ChatTemplate.For(kind).ForcedToolCall(name);
        Assert.Equal(tag is null ? [new ChatSegment(text, false)] : [new ChatSegment(tag, true), new ChatSegment(text, false)], segments);
    }

    [Theory]
    [InlineData("off", ReasoningEffort.Off)]
    [InlineData("none", ReasoningEffort.Off)]
    [InlineData("minimal", ReasoningEffort.Low)]
    [InlineData("low", ReasoningEffort.Low)]
    [InlineData("medium", ReasoningEffort.Medium)]
    [InlineData(" High ", ReasoningEffort.High)]
    [InlineData("XHIGH", ReasoningEffort.XHigh)]
    [InlineData("default", null)]
    [InlineData("", null)]
    public void EffortNames(string name, ReasoningEffort? expected) =>
        Assert.Equal(expected, ReasoningEfforts.TryParse(name, out ReasoningEffort effort) ? effort : null);

    [Fact]
    public void EffortsSettleOnTheTemplatesLevels()
    {
        foreach (IChatTemplate t in ChatTemplate.All)
        {
            Assert.Equal(t.DefaultEffort, t.SettleEffort(true, ReasoningEffort.Default));
            Assert.Equal(ReasoningEffort.Off, t.SettleEffort(true, ReasoningEffort.Off));
            Assert.Equal(ReasoningEffort.Off, t.SettleEffort(false, ReasoningEffort.Off));
            Assert.Equal(ReasoningEffort.Off, t.SettleEffort(false, ReasoningEffort.Default));
            Assert.Throws<ArgumentException>(() => t.SettleEffort(false, ReasoningEffort.Low));
            Assert.All(t.Efforts, e => Assert.Equal(e, t.SettleEffort(true, e)));
            Assert.Equal(t.Efforts.Order(), t.Efforts);
        }
        Assert.Equal(ReasoningEffort.High, ChatTemplate.For(ChatTemplateKind.Qwen4).SettleEffort(true, ReasoningEffort.Medium));
        Assert.Equal(ReasoningEffort.High, ChatTemplate.For(ChatTemplateKind.Qwen4).DefaultEffort);
        Assert.False(ChatTemplate.For(ChatTemplateKind.Llama3).Thinks);
        Assert.True(ChatTemplate.For(ChatTemplateKind.Granite).Thinks);
    }

    /// <summary>Muse Glimmer has no "off": it is the lowest strength, and the reply starts addressed to the user unless
    /// it may have to address a tool.</summary>
    [Theory]
    [InlineData(ChatTemplateKind.MuseGlimmer10, "low", "medium", "high", "high")]
    [InlineData(ChatTemplateKind.MuseGlimmer15, "8", "32", "256", "512")]
    public void MuseGlimmerEfforts(Enum kindArg, string low, string medium, string high, string byDefault)
    {
        IChatTemplate muse = ChatTemplate.For((ChatTemplateKind)kindArg);
        string Render(ReasoningEffort effort, bool tools = false)
        {
            var options = new ChatTemplateOptions
            {
                ReasoningEffort = effort,
                Tools = tools ? [System.Text.Json.Nodes.JsonNode.Parse("""{"type": "function", "function": {"name": "f"}}""")!] : null,
            };
            string text = string.Concat(muse.RenderSegments([ChatMessage.User("q")], options).Select(s => s.Text));
            Assert.EndsWith("<|start|>user<|message|>q<|eot|>" + muse.GenerationPrompt(options), text);
            return text;
        }
        foreach ((ReasoningEffort effort, string strength) in new[]
                 {
                     (ReasoningEffort.Low, low), (ReasoningEffort.Medium, medium), (ReasoningEffort.High, high), (ReasoningEffort.Default, byDefault),
                 })
        {
            string text = Render(effort);
            Assert.Contains($"Reasoning strength: {strength}.", text);
            Assert.EndsWith("<|eot|><|start|>assistant", text);
        }
        Assert.Contains($"Reasoning strength: {low}.", Render(ReasoningEffort.Off));
        Assert.EndsWith("<|start|>assistant to=user<|message|>", Render(ReasoningEffort.Off));
        Assert.Contains($"Reasoning strength: {low}.", Render(ReasoningEffort.Off, tools: true));
        Assert.EndsWith("<|eot|><|start|>assistant", Render(ReasoningEffort.Off, tools: true));
    }

    [Fact]
    public void MuseGlimmerVersionsAreToldApartByTheirSource()
    {
        string Source(string name) => File.ReadAllText(Path.Combine(TestModels.RepoRoot(), "tests", "DirectLLM.Tests", "Data", "templates", name + ".jinja"));
        foreach ((string name, ChatTemplateKind kind) in new[] { ("muse10", ChatTemplateKind.MuseGlimmer10), ("muse15", ChatTemplateKind.MuseGlimmer15) })
        {
            Assert.Equal(kind, MuseGlimmerChatTemplate.ForGguf(Source(name)).Kind);
            Assert.Equal([kind], ChatTemplate.All.Where(t => t.LooksLike(Source(name))).Select(t => t.Kind));
        }
        Assert.False(ChatTemplate.LooksLike(ChatTemplateKind.MuseGlimmer10, Source("llama3")));
    }

    [Fact]
    public void MuseGlimmerForcesACallInTheHeader()
    {
        IChatTemplate muse = ChatTemplate.For(ChatTemplateKind.MuseGlimmer15);
        Assert.True(muse.ReplyFraming.AddressesCalls);
        Assert.Throws<ArgumentNullException>(() => muse.ForcedToolCall(null));
        Assert.Equal(
            [new ChatSegment(" to=f", false), new ChatSegment("<|message|>", true), new ChatSegment("<atem:function_calls>\n<atem:invoke name=\"f\">\n", false)],
            muse.ForcedToolCall("f"));
        Assert.Equal("<|start|>assistant", muse.AfterThink);
        Assert.Equal(["<|eot|>"], muse.StopTags);
    }

    [Fact]
    public void MuseGlimmerSampling() =>
        Assert.Equal(new SamplingOptions { Temperature = 1, TopP = 0.95f, TopK = 64, MinP = 0 }, SamplingOptions.MuseGlimmer);

    [Fact]
    public void Llama3EndsTurnsAtEotAndEom()
    {
        IChatTemplate llama = ChatTemplate.For(ChatTemplateKind.Llama3);
        Assert.Equal(["<|eot_id|>", "<|eom_id|>"], llama.StopTags);
        Assert.Equal(["<|python_tag|>"], llama.ToolCallTags);
        Assert.Equal(["<|im_end|>"], ChatTemplate.For(ChatTemplateKind.Qwen35).StopTags);
    }

    [Fact]
    public void Llama3RendersIpythonResultsLikeToolResults()
    {
        ChatMessage[] Conversation(string role) =>
        [
            ChatMessage.User("q"),
            new ChatMessage("assistant", "") { ToolCalls = [new ToolCall("f", "{\"x\": 1}")] },
            new ChatMessage(role, "{\"temp\": 18}"),
        ];
        var options = new ChatTemplateOptions { Kind = ChatTemplateKind.Llama3, Date = new DateOnly(2024, 7, 26) };
        string rendered = ChatTemplate.Render(Conversation("ipython"), options);
        Assert.Equal(ChatTemplate.Render(Conversation("tool"), options), rendered);
        Assert.Contains("<|start_header_id|>ipython<|end_header_id|>\n\n\"{\\\"temp\\\": 18}\"<|eot_id|>", rendered);
    }
}
