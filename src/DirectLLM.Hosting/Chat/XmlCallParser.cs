namespace DirectLLM.Hosting.Chat;

/// <summary><see cref="Tokenizer.ToolCallSyntax.Xml"/> (Qwen3.5, Qwen4, Granite): a call is announced as soon as its
/// <c>&lt;function=name&gt;</c> line is complete.</summary>
internal sealed class XmlCallParser(ToolSchemas? schemas, bool parallel, Func<string>? newId) : TaggedCallParser(schemas, parallel, newId)
{
    private const string FunctionOpen = "<function=";
    private const string FunctionClose = "</function>";
    private const string ParamOpen = "<parameter=";
    private const string ParamClose = "</parameter>";

    private protected override bool ProcessCall(List<TextDelta> output, string all, bool final)
    {
        if (!InCall)
        {
            // Expect "<function=name>" after optional whitespace.
            string trimmed = all.TrimStart();
            if (trimmed.Length == 0 || (trimmed.Length < FunctionOpen.Length && FunctionOpen.StartsWith(trimmed, StringComparison.Ordinal)))
            {
                if (final)
                {
                    Malformed(output, all, "");
                    return false;
                }
                return false;
            }
            if (!trimmed.StartsWith(FunctionOpen, StringComparison.Ordinal))
            {
                Malformed(output, "", all);
                return true;
            }
            int gt = trimmed.IndexOf('>', FunctionOpen.Length);
            int nl = trimmed.IndexOf('\n', FunctionOpen.Length);
            if (gt < 0 || (nl >= 0 && nl < gt))
            {
                if (final || nl >= 0)
                {
                    Malformed(output, "", all);
                    return true;
                }
                return false;
            }
            string name = trimmed[FunctionOpen.Length..gt].Trim();
            if (name.Length == 0)
            {
                Malformed(output, "", all);
                return true;
            }
            BeginCall(output, name);
            Pending.Clear().Append(trimmed, gt + 1, trimmed.Length - gt - 1);
            return true;
        }

        // Inside the function: parameters, then </function> and </tool_call>.
        string s = all.TrimStart();
        if (s.StartsWith(ParamOpen, StringComparison.Ordinal))
        {
            int gt = s.IndexOf('>', ParamOpen.Length);
            if (gt < 0)
            {
                return final && Close(output, "", truncated: true);
            }
            string key = s[ParamOpen.Length..gt].Trim();
            string valueAndRest = s[(gt + 1)..];
            // The value ends at </parameter>; a model that leaves it out ends it at the next parameter or the end of
            // the function.
            int end = valueAndRest.IndexOf(ParamClose, StringComparison.Ordinal);
            int skip = ParamClose.Length;
            if (end < 0)
            {
                int next = IndexOfAny(valueAndRest, [ParamOpen, FunctionClose, CloseTag]);
                if (next < 0)
                {
                    return final && Close(output, "", truncated: true);
                }
                end = next;
                skip = 0;
            }
            // The template writes "\n" around each value.
            string value = valueAndRest[..end];
            value = value.StartsWith('\n') ? value[1..] : value;
            AddParameter(output, key, value.EndsWith('\n') ? value[..^1] : value);
            Pending.Clear().Append(valueAndRest, end + skip, valueAndRest.Length - end - skip);
            return true;
        }
        if (s.StartsWith(FunctionClose, StringComparison.Ordinal))
        {
            string after = s[FunctionClose.Length..];
            string afterTrim = after.TrimStart();
            if (afterTrim.StartsWith(CloseTag, StringComparison.Ordinal))
            {
                return Close(output, afterTrim[CloseTag.Length..], truncated: false);
            }
            if (afterTrim.Length == 0 || CloseTag.StartsWith(afterTrim, StringComparison.Ordinal))
            {
                // </tool_call> may still come; at the end it is only missing.
                return final && Close(output, "", truncated: false);
            }
            // Something else after </function>: the call is complete anyway.
            return Close(output, after, truncated: false);
        }
        if (s.StartsWith(CloseTag, StringComparison.Ordinal))
        {
            return Close(output, s[CloseTag.Length..], truncated: false);
        }
        if (s.Length == 0 || ParamOpen.StartsWith(s, StringComparison.Ordinal) || FunctionClose.StartsWith(s, StringComparison.Ordinal) ||
            CloseTag.StartsWith(s, StringComparison.Ordinal))
        {
            return final && Close(output, "", truncated: true);
        }
        // Text the format does not allow inside a function: close the call here and keep the text as answer.
        return Close(output, s, truncated: false);
    }

    private bool Close(List<TextDelta> output, string rest, bool truncated)
    {
        CloseCall(output, truncated);
        EndTag(rest);
        return true;
    }

    private static int IndexOfAny(string s, string[] needles)
    {
        int best = -1;
        foreach (string n in needles)
        {
            int i = s.IndexOf(n, StringComparison.Ordinal);
            if (i >= 0 && (best < 0 || i < best))
            {
                best = i;
            }
        }
        return best;
    }
}
