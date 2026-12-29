namespace DirectLLM.Hosting.Chat;

/// <summary>Turns raw generated text into reasoning, content and tool call deltas: first the reply's parser
/// (<see cref="ReplyReader"/>: a think-block split and marked calls, or messages by recipient), then stop strings on the
/// content only, so reasoning, the framing's tags and tool calls never trigger a stop.</summary>
public sealed class OutputFilter
{
    private readonly ReplyReader _reader;
    private readonly StopStringFilter _stop;

    /// <summary>A filter for replies with a leading think block (when enabled).</summary>
    public OutputFilter(IEnumerable<string> stops, bool parseThinking, bool startInReasoning = false, ToolCallParser? tools = null)
        : this(stops, new ThinkTagReader(parseThinking, startInReasoning, tools))
    {
    }

    internal OutputFilter(IEnumerable<string> stops, ReplyReader reader)
    {
        _reader = reader;
        _stop = new StopStringFilter(stops);
    }

    /// <summary>True once a stop string ended the content, a single tool call finished or the reply's own marks ended it;
    /// further input is ignored.</summary>
    public bool Stopped => Cut || _reader.Ended;

    /// <summary>The reply was ended from here, whatever the model would have said next: held-back text is dropped.</summary>
    private bool Cut => _stop.Stopped || Tools?.Done == true;

    /// <summary>True while the output is reasoning.</summary>
    public bool InReasoning => _reader.InReasoning;

    /// <summary>The stop string that ended the content, if one did.</summary>
    public string? MatchedStop => _stop.MatchedStop;

    /// <summary>The tool call parser, if the request has tools.</summary>
    public ToolCallParser? Tools => _reader.Tools;

    /// <summary>Adds generated text and returns what can be emitted now.</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (!Stopped && text.Length > 0)
        {
            Route(output, _reader.Push(text));
        }
        return output;
    }

    /// <summary>Adds a special token the model wrote (rendered as <paramref name="mark"/>).</summary>
    internal List<TextDelta> Mark(string mark)
    {
        var output = new List<TextDelta>();
        if (!Stopped)
        {
            Route(output, _reader.Mark(mark));
        }
        return output;
    }

    /// <summary>Releases held-back text at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        if (!Cut)
        {
            Route(output, _reader.Flush());
            Add(output, new TextDelta(false, _stop.Flush()));
        }
        return output;
    }

    /// <summary>Content text goes through the stop strings; nothing follows one.</summary>
    private void Route(List<TextDelta> output, List<TextDelta> deltas)
    {
        foreach (TextDelta d in deltas)
        {
            if (_stop.Stopped)
            {
                return;
            }
            Add(output, d.ToolCall is null && !d.IsReasoning ? new TextDelta(false, _stop.Push(d.Text)) : d);
        }
    }

    private static void Add(List<TextDelta> output, TextDelta d)
    {
        if (d.ToolCall is null && d.Text.Length == 0)
        {
            return;
        }
        if (d.ToolCall is null && output.Count > 0 && output[^1].ToolCall is null && output[^1].IsReasoning == d.IsReasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + d.Text };
        }
        else
        {
            output.Add(d);
        }
    }
}
