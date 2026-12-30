using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>How the hosts read a reply of one <see cref="ReplyFraming"/>: the parser of its text and how a
/// forced call picks its tool. <see cref="ChatRunner"/> and <see cref="OutputFilter"/> work on these and do not know the
/// framing.</summary>
internal abstract class ReplyFormat
{
    /// <summary>The format of <paramref name="framing"/>; null is plain text (a text completion).</summary>
    public static ReplyFormat For(ReplyFraming? framing) => framing switch
    {
        null => new ThinkTagFormat(null),
        ThinkTagFraming tags => new ThinkTagFormat(tags),
        ChannelFraming channels => new ChannelFormat(channels),
        _ => throw new NotSupportedException($"No reply parser for {framing.GetType().Name}"),
    };

    /// <summary>The parser of a reply that continues <paramref name="generationPrompt"/>.</summary>
    public abstract ReplyReader Reader(string generationPrompt, ToolCallParser? tools);

    /// <summary>How the model picks one of several forced openings of a call (each names its tool).</summary>
    public virtual CallPick Pick(IReadOnlyList<List<ChatSegment>> openings, BpeTokenizer tok) =>
        throw new NotSupportedException("The opening of a call names no tool");

    /// <summary>The template renders an earlier reply's text as it was generated, so the history keeps it
    /// untrimmed.</summary>
    public virtual bool KeepsText => false;
}

/// <summary>Splits generated text into reasoning, answer text and tool call events, incrementally.</summary>
internal abstract class ReplyReader
{
    /// <summary>The parser of the calls, if the request has tools.</summary>
    public abstract ToolCallParser? Tools { get; }

    public abstract bool InReasoning { get; }

    /// <summary>The model's own marks ended the reply: what follows is not the model's turn.</summary>
    public virtual bool Ended => false;

    /// <summary>Adds text and returns the deltas that can be emitted now.</summary>
    public abstract List<TextDelta> Push(string text);

    /// <summary>Adds a special token the model wrote (rendered as <paramref name="mark"/>).</summary>
    public virtual List<TextDelta> Mark(string mark) => Push(mark);

    /// <summary>Resolves held-back text at the end of the stream.</summary>
    public abstract List<TextDelta> Flush();
}

/// <summary>What to do with a token of a reply that must end in a call (<see cref="ForcedCallGate"/>).</summary>
internal enum GateStep
{
    /// <summary>Part of the reply.</summary>
    Take,

    /// <summary>Undecided: a later step takes or drops it.</summary>
    Hold,

    /// <summary>The reply would answer without reasoning first: drop this token and the held ones, and force the call in
    /// their place.</summary>
    Replace,

    /// <summary>The reasoning ends with this token: the call goes after it.</summary>
    ForceAfter,
}

/// <summary>Watches the first step of a forced call: the reply after <paramref name="prompt"/> up to the end of its
/// reasoning, as the framing follows it (<see cref="ReplyFraming.Track"/>).</summary>
internal sealed class ForcedCallGate(ReplyFraming framing, BpeTokenizer tok, IReadOnlyList<int> prompt)
{
    private readonly ReplyState _at = framing.Track(tok, prompt);
    private readonly int _call = Find(tok, framing.CallInReasoning);
    private bool _calling;

    public GateStep Next(TokenPiece piece)
    {
        if (_calling)
        {
            return GateStep.Take;
        }
        bool reasoning = _at.InReasoning;
        if (piece.Token < 0)
        {
            return reasoning ? GateStep.Take : GateStep.Hold;
        }
        _at.Push(piece.Token);
        if (_at.InReasoning)
        {
            // A call that the model starts by itself is left to it.
            _calling = piece.Token == _call;
            return GateStep.Take;
        }
        return reasoning ? GateStep.ForceAfter : _at.InAnswer || _at.Ended ? GateStep.Replace : GateStep.Hold;
    }

    /// <summary>The model ended the reply without a call: where the call can still go (<see cref="GateStep.Take"/>:
    /// nowhere, the reply stays as it is), after the tokens <paramref name="close"/>.</summary>
    public GateStep End(out IReadOnlyList<int> close)
    {
        close = [];
        if (_calling || framing.ReasoningEnd is not { } end)
        {
            return GateStep.Take;
        }
        if (!_at.InReasoning)
        {
            return GateStep.Replace;
        }
        close = Find(tok, end) is >= 0 and int id ? [id] : [];
        return GateStep.ForceAfter;
    }

    private static int Find(BpeTokenizer tok, string? tag) => tag is null ? -1 : tok.Find(tag) ?? -1;
}

/// <summary>A leading think block (<see cref="ThinkParser"/>), then text with marked calls.</summary>
internal sealed class ThinkTagFormat(ThinkTagFraming? tags) : ReplyFormat
{
    public override ReplyReader Reader(string generationPrompt, ToolCallParser? tools) =>
        new ThinkTagReader(tags is not null, tags?.OpenAfter(generationPrompt) == true, tools);
}

/// <summary>Reads a leading think block, then the calls in the rest.</summary>
internal sealed class ThinkTagReader(bool parseThinking, bool startInReasoning, ToolCallParser? tools) : ReplyReader
{
    private readonly ThinkParser? _think = parseThinking ? new ThinkParser(startInReasoning, tools is null ? null : TaggedCallParser.OpenTag) : null;

    public override ToolCallParser? Tools => tools;
    public override bool InReasoning => _think?.InReasoning == true;

    public override List<TextDelta> Push(string text) => _think is null ? Content(text) : Route(_think.Push(text));

    public override List<TextDelta> Flush()
    {
        List<TextDelta> output = _think is null ? [] : Route(_think.Flush());
        if (tools is not null)
        {
            output.AddRange(tools.Flush());
        }
        return output;
    }

    private List<TextDelta> Route(List<TextDelta> deltas) =>
        tools is null ? deltas : [.. deltas.SelectMany(d => d.IsReasoning ? [d] : tools.Push(d.Text))];

    private List<TextDelta> Content(string text) => tools?.Push(text) ?? [new TextDelta(false, text)];
}
