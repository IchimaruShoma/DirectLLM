using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Hosting.Chat.Tools;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests;

/// <summary>Muse Glimmer's turns through the shared chat pipeline (<see cref="ChatTurnBuilder"/>,
/// <see cref="ChatRunner"/>) with scripted replies: the prompt's opening, reasoning and answer, calls, forced calls, and
/// a history that continues the generated tokens.</summary>
public class MuseGlimmerPipelineTests
{
    private static Engine Engine => TinyModel.MuseTokens;

    private static readonly IChatTemplate Muse = ChatTemplate.For(ChatTemplateKind.MuseGlimmer15);

    private static readonly JsonNode Weather = JsonNode.Parse(
        """{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}""")!;

    private static readonly JsonNode Time = JsonNode.Parse("""{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}""")!;

    private static readonly ChatMessage Question = ChatMessage.User("Weather in Paris?");

    private const string Reasoning = " to=self<|message|>I should look. <|eom|><|start|>assistant";
    private const string Opening = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n";
    private const string Call = Opening + "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

    private static GenerationRequest Build(ChatTurn turn) => ChatTurnBuilder.Build(turn, Engine, template: Muse);

    private static async Task<(ChatReply Reply, ScriptedGenerator Generator)> Run(ChatTurn turn, string reply)
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer) { Reply = _ => reply };
        return (await ChatRunner.RunAsync(generator, Build(turn), _ => ValueTask.CompletedTask, CancellationToken.None), generator);
    }

    private static JsonElement Body(string json) => JsonDocument.Parse(json).RootElement;

    private static string CallText(ChatReply r) => string.Join(" ", r.ToolCalls.Select(c => c.Name + c.Arguments));

    [Fact]
    public async Task ReasoningAnswerAndHistory()
    {
        const string Text = " to=self<|message|>Hm.\n<|eom|><|start|>assistant to=user<|message|> Mild. ";
        var turn = new ChatTurn { Messages = [Question], ReasoningEffort = ReasoningEffort.Medium };
        (ChatReply reply, ScriptedGenerator generator) = await Run(turn, Text);
        Assert.Equal(("Hm.\n", " Mild. ", "stop"), (reply.Reasoning, reply.Content, reply.FinishReason));
        string prompt = generator.Calls.Single().PromptText;
        Assert.Contains("Reasoning strength: 32.", prompt);
        Assert.EndsWith("<|eot|><|start|>assistant", prompt);

        // The next turn's prompt goes on from the generated tokens, whitespace included.
        List<int> next = Build(turn with { Messages = [Question, reply.ToMessage(), ChatMessage.User("And Tokyo?")] }).Prompt;
        List<int> cached = [.. generator.Calls.Single().Prompt, .. Engine.Tokenizer.Encode(Text + "<|eot|>")];
        Assert.Equal(cached, next.Take(cached.Count));
    }

    [Fact]
    public async Task OffStartsWithTheAnswer()
    {
        (ChatReply reply, ScriptedGenerator generator) = await Run(new ChatTurn { Messages = [Question], EnableThinking = false }, "Mild.");
        Assert.Equal(("", "Mild."), (reply.Reasoning, reply.Content));
        Assert.EndsWith("<|start|>assistant to=user<|message|>", generator.Calls.Single().PromptText);
    }

    [Fact]
    public async Task TheAppsToolsRun()
    {
        const string Opened = " to=calculate<|message|><atem:function_calls>\n<atem:invoke name=\"calculate\">\n";
        const string Calculate = Opened + "<atem:parameter name=\"expression\">6 * 7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        int step = 0;
        var generator = new ScriptedGenerator(Engine.Tokenizer)
        {
            Reply = _ => step++ == 0 ? Calculate : " to=user<|message|>It is 42.",
        };
        ToolLoopResult result = await ToolLoop.RunAsync(generator, Engine, new ChatTurn { Messages = [Question] }, new ChatDefaults(),
            BuiltInTools.Create(webFetch: false), _ => ValueTask.CompletedTask, _ => ValueTask.CompletedTask, CancellationToken.None, template: Muse);
        Assert.Equal("It is 42.", result.Reply.Content);
        Assert.Equal("42", result.ToolTurns[1].Content);
        Assert.All(generator.Calls, c => Assert.Contains("\"name\": \"calculate\"", c.PromptText));
    }

    [Fact]
    public async Task ACallAndItsResult()
    {
        var turn = new ChatTurn { Messages = [Question], Tools = [Weather] };
        (ChatReply reply, ScriptedGenerator generator) = await Run(turn, Reasoning + Call);
        Assert.Equal(("I should look. ", "", "get_weather{\"city\": \"Paris\"}", "tool_calls"),
            (reply.Reasoning, reply.Content, CallText(reply), reply.FinishReason));
        ChatMessage result = ChatMessage.Tool("18C", reply.ToolCalls[0].Id);
        List<int> next = Build(turn with { Messages = [Question, reply.ToMessage(), result] }).Prompt;
        List<int> cached = [.. generator.Calls.Single().Prompt, .. Engine.Tokenizer.Encode(Reasoning + Call + "<|eot|>")];
        Assert.Equal(cached, next.Take(cached.Count));
        Assert.EndsWith("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n18C\n</tool_output><|eot|><|start|>assistant",
            Engine.Tokenizer.Decode(next));
    }

    /// <summary>A message to <c>user</c> is an answer, so no tool can have that name, nor one that no header can hold.
    /// Tools the model is not told about do not matter, nor do other families.</summary>
    [Theory]
    [InlineData("user")]
    [InlineData("self")]
    [InlineData("commentary")]
    [InlineData("a<b")]
    [InlineData("a\nb")]
    [InlineData("a\rb")]
    [InlineData(" ")]
    [InlineData(" user")]
    [InlineData("self ")]
    public void ToolsCannotTakeTheModelsRecipients(string name)
    {
        JsonNode tool = new JsonObject { ["type"] = "function", ["function"] = new JsonObject { ["name"] = name } };
        var turn = new ChatTurn { Messages = [Question], Tools = [Weather, tool] };
        ChatTurnException e = Assert.Throws<ChatTurnException>(() => Build(turn));
        Assert.Equal("tools", e.Field);
        Assert.Contains($"'{name}'", e.Message);
        Build(turn with { Choice = new ToolChoice(ToolChoiceMode.None) });
        ChatTurnBuilder.Build(turn, TinyModel.Qwen3, template: ChatTemplate.For(ChatTemplateKind.Qwen3));
    }

    /// <summary>The longest name a tool can have is still read as one.</summary>
    [Fact]
    public async Task TheLongestToolName()
    {
        ChatTurn Turn(string name) => new()
        {
            Messages = [Question], Tools = [new JsonObject { ["type"] = "function", ["function"] = new JsonObject { ["name"] = name } }],
        };
        string longest = new('x', 256);
        (ChatReply reply, _) = await Run(Turn(longest), $" to={longest}<|message|><atem:function_calls>\n<atem:invoke name=\"{longest}\">\n</atem:invoke>\n</atem:function_calls>");
        Assert.Equal(longest, Assert.Single(reply.ToolCalls).Name);
        Assert.Equal("tools", Assert.Throws<ChatTurnException>(() => Build(Turn(longest + "x"))).Field);
    }

    /// <summary>A named call is written after the reasoning, or in place of the header of an answer.</summary>
    [Theory]
    [InlineData(Reasoning + " to=user<|message|>No.", "I should look. ", Reasoning)]
    [InlineData(" to=user<|message|>No.", "", "")]
    [InlineData("<|message|>No.", "", "")]
    [InlineData(" to=self<|message|>Hm.<|start|>assistant to=user<|message|>No.", "Hm.", " to=self<|message|>Hm.<|start|>assistant")]
    public async Task ANamedCallIsForcedAfterTheReasoning(string first, string reasoning, string kept)
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer);
        generator.Reply = c => generator.Calls.Count == 1 ? first : Call;
        var turn = new ChatTurn { Messages = [Question], Tools = [Weather], Choice = new ToolChoice(ToolChoiceMode.Named, "get_weather") };
        GenerationRequest req = Build(turn);
        ChatReply reply = await ChatRunner.RunAsync(generator, req, _ => ValueTask.CompletedTask, CancellationToken.None);
        Assert.Equal((reasoning, "", "get_weather{\"city\": \"Paris\"}", "tool_calls"), (reply.Reasoning, reply.Content, CallText(reply), reply.FinishReason));
        Assert.Equal(2, generator.Calls.Count);
        Assert.Equal([.. req.Prompt, .. Engine.Tokenizer.Encode(kept + Opening)], generator.Calls.Last().Prompt);
    }

    /// <summary>A reply that opens as another role's message gives way to the call at once, not when its tokens run
    /// out.</summary>
    [Fact]
    public async Task AnotherRolesHeaderGivesWayToTheCall()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer);
        generator.Reply = c => generator.Calls.Count == 1 ? "<|start|>user<|message|>" + new string('x', 500) : Call;
        GenerationRequest req = Build(new ChatTurn
        {
            Messages = [Question], Tools = [Weather], Choice = new ToolChoice(ToolChoiceMode.Named, "get_weather"),
            Knobs = new GenerationKnobs { MaxTokens = 200 },
        });
        ChatReply reply = await ChatRunner.RunAsync(generator, req, _ => ValueTask.CompletedTask, CancellationToken.None);
        Assert.Equal(("", "", "get_weather{\"city\": \"Paris\"}", "tool_calls"), (reply.Reasoning, reply.Content, CallText(reply), reply.FinishReason));
        Assert.Equal([.. req.Prompt, .. Engine.Tokenizer.Encode(Opening)], generator.Calls.Last().Prompt);
    }

    /// <summary>The replies of a model that would not call by itself.</summary>
    public static TheoryData<bool, string, string> Reluctant => new()
    {
        { true, " to=user<|message|>No.", "" },
        { true, " to=commentary<|message|>No.", "" },
        { true, " to=other<|message|>No.", "" },
        { true, "No.", "" },
        { true, "", "" },
        { true, Reasoning + " to=user<|message|>No.", "I should look. " },
        { true, " to=self<|message|>hm", "hm" }, // and the turn ends
        { false, "", "" },
    };

    /// <summary>tool_choice required with one tool is a call of that tool.</summary>
    [Theory, MemberData(nameof(Reluctant))]
    public async Task RequiredWithOneToolNamesIt(bool thinking, string first, string reasoning)
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer);
        generator.Reply = c => c.PromptText.EndsWith(Opening, StringComparison.Ordinal) ? Call : first;
        GenerationRequest req = Build(new ChatTurn
        {
            Messages = [Question], Tools = [Weather], EnableThinking = thinking, Choice = new ToolChoice(ToolChoiceMode.Required),
        });
        ChatReply reply = await ChatRunner.RunAsync(generator, req, _ => ValueTask.CompletedTask, CancellationToken.None);
        Assert.Equal((reasoning, "", "get_weather{\"city\": \"Paris\"}", "tool_calls"), (reply.Reasoning, reply.Content, CallText(reply), reply.FinishReason));
        Assert.All(generator.Calls, c => Assert.Null(c.Options.Choice));
    }

    /// <summary>With several tools the model picks one, and can pick nothing else.</summary>
    [Theory, MemberData(nameof(Reluctant))]
    public async Task RequiredWithSeveralToolsLetsTheModelPick(bool thinking, string first, string reasoning)
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer);
        generator.Reply = c => c.Options.Choice is not null ? " to=get_time<|message|>"
            : c.PromptText.EndsWith("<atem:invoke name=\"get_time\">\n", StringComparison.Ordinal) ? "</atem:invoke>\n</atem:function_calls>" : first;
        GenerationRequest req = Build(new ChatTurn
        {
            Messages = [Question], Tools = [Weather, Time], EnableThinking = thinking, Choice = new ToolChoice(ToolChoiceMode.Required),
        });
        ChatReply reply = await ChatRunner.RunAsync(generator, req, _ => ValueTask.CompletedTask, CancellationToken.None);
        Assert.Equal((reasoning, "", "get_time{}", "tool_calls"), (reply.Reasoning, reply.Content, CallText(reply), reply.FinishReason));
        TokenChoice choice = Assert.Single(generator.Calls, c => c.Options.Choice is not null).Options.Choice!;
        Assert.True(choice.Grammar.Matches(" to=get_time") && choice.Grammar.Matches(" to=get_weather"));
        Assert.False(choice.Grammar.Matches(" to=user") || choice.Grammar.Matches(" to=get_"));
        // The tokens of the pick count, once.
        Assert.Equal(generator.Calls.First().Prompt.Count, reply.Stats.PromptTokens);
    }

    [Fact]
    public async Task APickThatDoesNotFitIsALengthStop()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer) { Reply = _ => " to=get_time<|message|>" };
        GenerationRequest req = Build(new ChatTurn
        {
            Messages = [Question], Tools = [Weather, Time], EnableThinking = false, Choice = new ToolChoice(ToolChoiceMode.Required),
            Knobs = new GenerationKnobs { MaxTokens = 2 },
        });
        ChatReply reply = await ChatRunner.RunAsync(generator, req, _ => ValueTask.CompletedTask, CancellationToken.None);
        Assert.Equal(("", "", "length"), (reply.Content, CallText(reply), reply.FinishReason));
    }

    /// <summary>The engine itself (a tiny model with random weights) under a forced call: whatever it would say, the reply
    /// is a call of one of the tools.</summary>
    [Fact]
    public async Task AnUntrainedModelStillCallsATool()
    {
        using Session session = Engine.CreateSession();
        for (int seed = 0; seed < 5; seed++)
        {
            GenerationRequest req = Build(new ChatTurn
            {
                Messages = [Question], Tools = [Weather, Time], EnableThinking = seed % 2 == 0, Choice = new ToolChoice(ToolChoiceMode.Required),
                Knobs = new GenerationKnobs { MaxTokens = 60, Seed = seed, Temperature = 1 },
            });
            ChatReply reply = await ChatRunner.RunAsync(new SessionGenerator(session), req, _ => ValueTask.CompletedTask, CancellationToken.None);
            Assert.Contains(Assert.Single(reply.ToolCalls).Name, (string[])["get_weather", "get_time"]);
        }
    }

    [Fact]
    public async Task QuotedMarksPassThrough()
    {
        // The scripted reply's marks are special tokens: the quoted one is made of ordinary ones.
        int split = 0;
        var turn = new ChatTurn { Messages = [Question], EnableThinking = false };
        GenerationRequest req = Build(turn);
        List<int> quoted = Engine.Tokenizer.EncodeText("Use <|eom|> here.");
        ChatReply reply = await ChatRunner.RunAsync(new Tokens(Engine.Tokenizer, quoted), req, _ => { split++; return ValueTask.CompletedTask; }, CancellationToken.None);
        Assert.Equal("Use <|eom|> here.", reply.Content);
        Assert.True(split > 1);
        // And back into the prompt as text.
        List<int> next = Build(turn with { Messages = [Question, reply.ToMessage(), Question] }).Prompt;
        Assert.DoesNotContain(Engine.Tokenizer.Find("<|eom|>")!.Value, next);
    }

    /// <summary>A generator of the given tokens.</summary>
    private sealed class Tokens(BpeTokenizer tok, List<int> reply) : ITokenGenerator
    {
        public BpeTokenizer Tokenizer => tok;
        public GenerationStats LastStats { get; } = new();

        public void Clear()
        {
        }

        public async IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
            [EnumeratorCancellation] CancellationToken ct)
        {
            var detok = new StreamingDetokenizer(tok, options.RenderSpecial, options.RenderTokens);
            foreach (int token in reply)
            {
                await Task.Yield();
                yield return new TokenPiece(token, detok.Push(token), false);
            }
        }
    }

    [Fact]
    public async Task ACutOffAnswerIsALengthStop()
    {
        var turn = new ChatTurn { Messages = [Question], EnableThinking = false, Knobs = new GenerationKnobs { MaxTokens = 1 } };
        Assert.Equal("length", (await Run(turn, "It is mild today.")).Reply.FinishReason);
    }

    [Fact]
    public async Task WithoutThinkingTheCallIsForcedAtOnce()
    {
        var turn = new ChatTurn
        {
            Messages = [Question], Tools = [Weather], EnableThinking = false, Choice = new ToolChoice(ToolChoiceMode.Named, "get_weather"),
        };
        (ChatReply reply, ScriptedGenerator generator) = await Run(turn, Call);
        Assert.Equal("get_weather{\"city\": \"Paris\"}", CallText(reply));
        Assert.EndsWith("<|start|>assistant" + Opening, generator.Calls.Single().PromptText);
    }

    [Fact]
    public async Task ACutOffHeaderInAForcedReplyIsNoText()
    {
        var turn = new ChatTurn
        {
            Messages = [Question], Tools = [Weather], Choice = new ToolChoice(ToolChoiceMode.Required), Knobs = new GenerationKnobs { MaxTokens = 3 },
        };
        (ChatReply reply, _) = await Run(turn, Reasoning);
        Assert.Equal(("", "", "length"), (reply.Reasoning, reply.Content, reply.FinishReason));
    }

    [Fact]
    public void EachApiPassesTheResponseSchemaOn()
    {
        const string Schema = """{"type": "object", "properties": {"n": {"type": "integer"}}}""";
        ChatTurn Chat(string format) => OpenAiRequest.ReadChat(Body($$"""{"messages": [{"role": "user", "content": "q"}], {{format}}}"""), ImageInput.DataOnly).Turn;
        ChatTurn[] turns =
        [
            Chat($$$"""  "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {{{Schema}}} } }  """),
            Chat($$$"""  "response_format": {"type": "json_object", "schema": {{{Schema}}} }  """),
            Chat($$$"""  "json_schema": {{{Schema}}}  """),
            MessagesRequest.Parse(Body($$$"""{"max_tokens": 9, "messages": [{"role": "user", "content": "q"}], "output_format": {"type": "json_schema", "schema": {{{Schema}}} } }""")).Turn,
            ResponsesRequest.Parse(Body($$$"""{"input": "q", "text": {"format": {"type": "json_schema", "name": "x", "schema": {{{Schema}}} } } }"""), new ResponseStore(1)).Chat.Turn,
        ];
        Assert.All(turns, turn => Assert.Contains($"must adhere to the following json schema: {Schema}\n\n", Engine.Tokenizer.Decode(Build(turn).Prompt)));
        Assert.Null(Chat("""  "response_format": {"type": "json_object"}  """).ResponseSchema);
    }

    [Theory]
    [InlineData("medium", 32)]
    [InlineData("minimal", 8)]
    [InlineData("High", 256)]
    [InlineData("none", 8)]
    public void BothOpenAiApisTakeEveryEffort(string effort, int strength)
    {
        ChatTurn[] turns =
        [
            OpenAiRequest.ReadChat(Body($$"""{"messages": [{"role": "user", "content": "q"}], "reasoning_effort": "{{effort}}"}"""), ImageInput.DataOnly).Turn,
            ResponsesRequest.Parse(Body($$"""{"input": "q", "reasoning": {"effort": "{{effort}}"} }"""), new ResponseStore(1)).Chat.Turn,
        ];
        Assert.All(turns, turn => Assert.Contains($"Reasoning strength: {strength}.", Engine.Tokenizer.Decode(Build(turn).Prompt)));
        Assert.All(turns, turn => Assert.Equal(effort != "none", Build(turn).Thinking));
    }

    [Theory]
    [InlineData(1024, 8)]
    [InlineData(5000, 32)]
    [InlineData(8192, 256)]
    [InlineData(16384, 512)]
    public void TheMessagesApisBudgetIsALevel(int budget, int strength)
    {
        ChatTurn turn = MessagesRequest.Parse(Body(
            $$"""{"max_tokens": 9, "messages": [{"role": "user", "content": "q"}], "thinking": {"type": "enabled", "budget_tokens": {{budget}}} }""")).Turn;
        Assert.Contains($"Reasoning strength: {strength}.", Engine.Tokenizer.Decode(Build(turn).Prompt));
    }

    [Fact]
    public void TheResponseSchemaIsInThePrompt()
    {
        GenerationRequest req = Build(new ChatTurn { Messages = [Question], ResponseSchema = JsonNode.Parse("""{"type": "object"}""") });
        Assert.Contains("must adhere to the following json schema: {\"type\": \"object\"}\n\n", Engine.Tokenizer.Decode(req.Prompt));
    }
}
