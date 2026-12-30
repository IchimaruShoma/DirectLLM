using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests;

/// <summary>Where a forced call goes in a reply with a leading think block (<see cref="ForcedCallGate"/>); messages by
/// recipient are in <see cref="MuseGlimmerPipelineTests"/>.</summary>
public class ForcedCallTests
{
    private static readonly JsonNode Weather = JsonNode.Parse("""{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}""")!;

    /// <param name="opened">The generation prompt opens the think block (Qwen3.5), or the model does (Qwen3).</param>
    /// <param name="first">What the model says at first.</param>
    /// <param name="kept">What of it stays in front of the forced call; null if no call is forced.</param>
    [Theory]
    // Without reasoning the call takes the answer's place.
    [InlineData(false, "It is mild.", "")]
    [InlineData(false, "</think>It is mild.", "")]
    [InlineData(false, "<tool_call>\n", "")]
    // After the reasoning.
    [InlineData(false, "<think>\nHm.\n</think>\n\nIt is mild.", "<think>\nHm.\n</think>\n\n")]
    [InlineData(true, "Hm.\n</think>\n\nIt is mild.", "Hm.\n</think>\n\n")]
    // The model ends the reply inside its reasoning.
    [InlineData(false, "<think>\nHm.", null)]
    [InlineData(true, "Hm.", null)]
    [InlineData(true, "", null)]
    public async Task TheCallGoesAfterTheReasoning(bool opened, string first, string? kept)
    {
        (ChatReply reply, GenerationRequest req, ScriptedGenerator generator) = await Run(opened, (n, call) => n == 1 ? first : call);
        if (kept is null)
        {
            Assert.Equal(("Hm."[..Math.Min(first.Length, 3)], "", 0), (reply.Reasoning.Trim(), reply.Content, reply.ToolCalls.Count));
            Assert.Single(generator.Calls);
            return;
        }
        Assert.Equal((kept.Length > 0 ? "Hm." : "", ""), (reply.Reasoning.Trim(), reply.Content));
        AssertCall(reply);
        Assert.Equal(2, generator.Calls.Count);
        Assert.Equal(Engine(opened).Tokenizer.Decode(req.Prompt) + kept + Opening(opened), generator.Calls.Last().PromptText);
    }

    /// <summary>A call that the model starts inside its reasoning is the call: nothing is forced after it, whether or not
    /// it closes the think block later.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ACallInsideTheReasoningIsLeftToTheModel(bool opened)
    {
        (ChatReply reply, _, ScriptedGenerator generator) = await Run(opened, (_, call) => (opened ? "" : "<think>\n") + "Hm.\n" + call + "</think>");
        AssertCall(reply);
        Assert.Equal("Hm.", reply.Reasoning.Trim());
        Assert.Single(generator.Calls);
    }

    private static void AssertCall(ChatReply reply)
    {
        ParsedToolCall call = Assert.Single(reply.ToolCalls);
        Assert.Equal(("get_weather", "Paris"), (call.Name, (string?)JsonNode.Parse(call.Arguments)!["city"]));
    }

    private static Engine Engine(bool opened) => opened ? TinyModel.Qwen35Flavour : TinyModel.Qwen3;

    private static string Opening(bool opened) =>
        opened ? "<tool_call>\n<function=get_weather>\n" : "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ";

    private static async Task<(ChatReply Reply, GenerationRequest Request, ScriptedGenerator Generator)> Run(bool opened, Func<int, string, string> reply)
    {
        string call = Opening(opened) + (opened ? "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>" : "{\"city\": \"Paris\"}}\n</tool_call>");
        var generator = new ScriptedGenerator(Engine(opened).Tokenizer);
        generator.Reply = _ => reply(generator.Calls.Count, call);
        GenerationRequest req = ChatTurnBuilder.Build(new ChatTurn
        {
            Messages = [ChatMessage.User("Weather in Paris?")], Tools = [Weather], EnableThinking = true,
            Choice = new ToolChoice(ToolChoiceMode.Named, "get_weather"),
        }, Engine(opened));
        return (await ChatRunner.RunAsync(generator, req, _ => ValueTask.CompletedTask, CancellationToken.None), req, generator);
    }
}
