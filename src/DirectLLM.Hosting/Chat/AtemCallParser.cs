using System.Text;
using DirectLLM.Tokenizer;
using static DirectLLM.Tokenizer.MuseGlimmerChatTemplate;

namespace DirectLLM.Hosting.Chat;

/// <summary><see cref="ToolCallSyntax.Atem"/> (Muse Glimmer): the text pushed is the body of a message to a tool, so all of
/// it is calls until <see cref="EndBody"/>.</summary>
internal sealed class AtemCallParser(ToolSchemas? schemas, bool parallel, Func<string>? newId) : ToolCallParser(schemas, parallel, newId)
{
    /// <summary>The rest of the message is text.</summary>
    private bool _plain;

    /// <summary>The tags read since the last call, which are text if no call follows.</summary>
    private readonly StringBuilder _lead = new();

    internal override List<TextDelta> EndBody(bool cut)
    {
        var output = new List<TextDelta>();
        if (!Done)
        {
            Process(output, final: true, cut);
        }
        Pending.Clear();
        _lead.Clear();
        _plain = false;
        AfterCall = false;
        return output;
    }

    private protected override void Process(List<TextDelta> output, bool final) => Process(output, final, cut: final);

    private void Process(List<TextDelta> output, bool final, bool cut)
    {
        while (!Done)
        {
            string all = Pending.ToString();
            if (_plain)
            {
                EmitText(output, all);
                Pending.Clear();
                return;
            }
            string s = all.TrimStart();
            if (!InCall)
            {
                if (s.Length == 0 && (!final || _lead.Length == 0))
                {
                    return;
                }
                string? wrapper = s.StartsWith(CallsOpen, StringComparison.Ordinal) ? CallsOpen
                    : AfterCall && s.StartsWith(CallsClose, StringComparison.Ordinal) ? CallsClose : null;
                if (wrapper is not null)
                {
                    int next = all.Length - s.Length + wrapper.Length;
                    // The tag that closes the calls belongs to them.
                    _lead.Append(wrapper == CallsOpen ? all[..next] : "");
                    Pending.Remove(0, next);
                    continue;
                }
                AtemTag tag = ReadTag(s, InvokeOpen, out string name, out int rest);
                if (tag == AtemTag.Complete)
                {
                    _lead.Clear();
                    BeginCall(output, name);
                    Pending.Clear().Append(s, rest, s.Length - rest);
                    continue;
                }
                if (!final && (tag == AtemTag.Partial || MayBecome(s, CallsOpen, CallsClose)))
                {
                    return;
                }
                // Not a call: the message, its tags included, is text.
                Pending.Insert(0, _lead.ToString());
                _lead.Clear();
                _plain = true;
                continue;
            }

            AtemTag parameter = ReadTag(s, ParameterOpen, out string key, out int value);
            if (parameter == AtemTag.Complete || (parameter == AtemTag.Partial && s.StartsWith(ParameterOpen, StringComparison.Ordinal)))
            {
                int end = parameter == AtemTag.Partial ? -1 : s.IndexOf(ParameterClose, value, StringComparison.Ordinal);
                int skip = ParameterClose.Length;
                if (parameter == AtemTag.Complete && end < 0 && final)
                {
                    // The closing tag may be all that is missing.
                    end = s.IndexOf("\n" + InvokeClose, value, StringComparison.Ordinal);
                    skip = 0;
                }
                if (end < 0)
                {
                    if (final)
                    {
                        Close(output, "", truncated: true);
                    }
                    return;
                }
                // Spaces and line breaks belong to the value.
                AddParameter(output, key, s[value..end]);
                Pending.Clear().Append(s, end + skip, s.Length - end - skip);
                continue;
            }
            if (s.StartsWith(InvokeClose, StringComparison.Ordinal))
            {
                Close(output, s[InvokeClose.Length..], truncated: false);
                continue;
            }
            if (MayBecome(s, ParameterOpen, InvokeClose, CallsClose) && !final)
            {
                return;
            }
            // The closing tag is missing, or text the format does not allow: the call ends here.
            Close(output, s, truncated: final && cut);
        }
    }

    private void Close(List<TextDelta> output, string rest, bool truncated)
    {
        CloseCall(output, truncated);
        Pending.Clear().Append(rest);
    }

    private enum AtemTag
    {
        /// <summary>Something else.</summary>
        None,

        /// <summary>More text may complete it.</summary>
        Partial,
        Complete,
    }

    /// <summary>Reads the tag <paramref name="open"/> (up to the quote before its name) at the start of
    /// <paramref name="s"/>: the name ends at the closing quote, on the same line, and only whitespace may stand between
    /// that and the bracket. <paramref name="next"/> is what follows the tag.</summary>
    private static AtemTag ReadTag(string s, string open, out string name, out int next)
    {
        (name, next) = ("", 0);
        if (!s.StartsWith(open, StringComparison.Ordinal))
        {
            return MayBecome(s, open) ? AtemTag.Partial : AtemTag.None;
        }
        int end = s.AsSpan(open.Length).IndexOfAny('"', '\r', '\n');
        if (end < 0)
        {
            return AtemTag.Partial;
        }
        end += open.Length;
        if (end == open.Length || s[end] != '"')
        {
            return AtemTag.None;
        }
        int close = end + 1;
        while (close < s.Length && char.IsWhiteSpace(s[close]))
        {
            close++;
        }
        if (close == s.Length)
        {
            return AtemTag.Partial;
        }
        if (s[close] != '>')
        {
            return AtemTag.None;
        }
        (name, next) = (UnescapeAttribute(s[open.Length..end]), close + 1);
        return AtemTag.Complete;
    }

    /// <summary>True if more text may complete one of <paramref name="tags"/>.</summary>
    private static bool MayBecome(string text, params ReadOnlySpan<string> tags)
    {
        foreach (string tag in tags)
        {
            if (text.Length < tag.Length && tag.StartsWith(text, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }
}
