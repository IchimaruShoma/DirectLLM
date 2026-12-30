using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>Messages that each name their recipient (<see cref="ChannelFraming"/>).</summary>
internal sealed class ChannelFormat(ChannelFraming framing) : ReplyFormat
{
    public override bool KeepsText => true;

    public override ReplyReader Reader(string generationPrompt, ToolCallParser? tools) => new ChannelParser(framing, generationPrompt, tools);

    /// <summary>The model writes the header of the call's message, limited to the headers of the openings.</summary>
    public override CallPick Pick(IReadOnlyList<List<ChatSegment>> openings, BpeTokenizer tok)
    {
        var byHeader = new Dictionary<string, IReadOnlyList<int>>(StringComparer.Ordinal);
        foreach (List<ChatSegment> opening in openings)
        {
            byHeader[string.Concat(opening.TakeWhile(s => !s.IsTag).Select(s => s.Text))] = ChatTemplate.Tokenize(tok, opening);
        }
        int end = tok.Find(framing.BodyStart) ?? throw new NotSupportedException($"The vocabulary has no {framing.BodyStart}");
        return new CallPick(new TokenChoice(Grammar.OneOf(byHeader.Keys), end), byHeader);
    }
}

/// <summary>Reads a reply of <see cref="ChannelFraming"/> messages, incrementally (<see cref="ChannelCursor"/> has the
/// rules). It starts inside the header (or the message) the generation prompt opened. A message's body goes to the
/// reasoning, the answer or the call parser by its recipient; bodies are passed on as written, whitespace included, and
/// consecutive ones of a kind follow each other directly. A message to a tool in a turn without tools is an
/// answer.</summary>
internal sealed class ChannelParser : ReplyReader
{
    private readonly ChannelCursor _at;
    private readonly ToolCallParser? _tools;

    public ChannelParser(ChannelFraming framing, string generationPrompt, ToolCallParser? tools = null)
    {
        (_at, _tools) = (new ChannelCursor(framing), tools);
        if (framing.OpenHeader(generationPrompt) is { } header)
        {
            _at.Mark(framing.MessageStart);
            int body = header.IndexOf(framing.BodyStart, StringComparison.Ordinal);
            _at.Text(body < 0 ? header : header[..body]);
            if (body >= 0)
            {
                _at.Mark(framing.BodyStart);
            }
        }
    }

    public override ToolCallParser? Tools => _tools;
    public override bool InReasoning => _at.InBody && _at.Channel == ReplyChannel.Reasoning;
    public override bool Ended => _at.Ended;

    private bool InCall => _at.InBody && _at.Channel == ReplyChannel.Call && _tools is not null;

    public override List<TextDelta> Push(string text) => Body(_at.Text(text));

    public override List<TextDelta> Mark(string mark)
    {
        bool call = InCall;
        string text = _at.Mark(mark);
        return call && !_at.InBody ? _tools!.EndBody(cut: false) : Body(text);
    }

    /// <summary>An unfinished header says nothing.</summary>
    public override List<TextDelta> Flush() => InCall ? _tools!.EndBody(cut: true) : [];

    private List<TextDelta> Body(string text) =>
        text.Length == 0 ? [] : InCall ? _tools!.Push(text) : [new TextDelta(InReasoning, text)];
}
