using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>Calls inside &lt;tool_call&gt; tags after (or between) answer text. Text that might start a tag is held back,
/// and so is whitespace before it (the templates put newlines between the answer and the calls).</summary>
internal abstract class TaggedCallParser(ToolSchemas? schemas, bool parallel, Func<string>? newId) : ToolCallParser(schemas, parallel, newId)
{
    public const string OpenTag = ChatTemplateBase.ToolCallOpen;
    public const string CloseTag = ChatTemplateBase.ToolCallClose;

    private bool _inTag;

    /// <summary>Reads what it can of a call, <paramref name="all"/> being the pending text after its tag; false if it needs
    /// more.</summary>
    private protected abstract bool ProcessCall(List<TextDelta> output, string all, bool final);

    private protected sealed override void Process(List<TextDelta> output, bool final)
    {
        while (!Done)
        {
            string all = Pending.ToString();
            if (_inTag)
            {
                if (!ProcessCall(output, all, final))
                {
                    return;
                }
                continue;
            }
            int at = all.IndexOf(OpenTag, StringComparison.Ordinal);
            if (at >= 0)
            {
                // Whitespace between the answer and the call belongs to neither.
                EmitText(output, all[..at].TrimEnd());
                Pending.Clear().Append(all, at + OpenTag.Length, all.Length - at - OpenTag.Length);
                _inTag = true;
                continue;
            }
            if (final)
            {
                EmitText(output, all);
                Pending.Clear();
                return;
            }
            int hold = ThinkParser.PartialSuffix(all, OpenTag);
            // Trailing whitespace may turn out to precede a call: hold it too.
            string emit = all[..^hold].TrimEnd();
            EmitText(output, emit);
            Pending.Remove(0, emit.Length);
            return;
        }
    }

    /// <summary>The call failed to parse: its text, tag included, becomes answer text, and parsing goes on after it.</summary>
    private protected void Malformed(List<TextDelta> output, string callText, string rest)
    {
        EmitText(output, OpenTag + callText);
        EndTag(rest);
    }

    /// <summary>The call's text ended; <paramref name="rest"/> follows it.</summary>
    private protected void EndTag(string rest)
    {
        Pending.Clear().Append(rest);
        _inTag = false;
    }
}
