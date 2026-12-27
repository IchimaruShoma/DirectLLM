using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents.Config;

public enum TomlLineKind
{
    Blank,
    Comment,

    /// <summary><c>key = value</c>, with every line its value takes.</summary>
    Key,

    /// <summary>A <c>[table]</c> or <c>[[array of tables]]</c> header.</summary>
    Table,
}

/// <summary>One statement of a TOML file: its name (dotted, quotes removed; empty for blanks and comments) and its range,
/// the line break at its end included.</summary>
public readonly record struct TomlLine(TomlLineKind Kind, string Name, int Start, int End, bool MultiLine)
{
    public string In(string text) => text[Start..End];
}

/// <summary>Splits a TOML file into statements without parsing values, so an edit can add and remove whole lines and
/// leave every other byte alone. It follows strings, multi-line strings, arrays and inline tables only far enough to know
/// where a statement ends: a bracket inside one is not a table header.</summary>
public static class TomlLines
{
    /// <exception cref="FormatException">A string or an array does not end, or a line is no TOML statement.</exception>
    public static List<TomlLine> Scan(string text)
    {
        var lines = new List<TomlLine>();
        int at = 0;
        while (at < text.Length)
        {
            int start = at;
            int p = SkipSpace(text, at);
            if (p >= text.Length || text[p] is '\r' or '\n')
            {
                at = NextLine(text, p);
                lines.Add(new TomlLine(TomlLineKind.Blank, "", start, at, false));
            }
            else if (text[p] == '#')
            {
                at = NextLine(text, p);
                lines.Add(new TomlLine(TomlLineKind.Comment, "", start, at, false));
            }
            else if (text[p] == '[')
            {
                p += p + 1 < text.Length && text[p + 1] == '[' ? 2 : 1;
                string name = Name(text, ref p, ']');
                at = NextLine(text, p);
                lines.Add(new TomlLine(TomlLineKind.Table, name, start, at, false));
            }
            else
            {
                string name = Name(text, ref p, '=');
                int end = SkipValue(text, p);
                bool multiLine = text.AsSpan(start, end - start).Contains('\n');
                at = NextLine(text, end);
                lines.Add(new TomlLine(TomlLineKind.Key, name, start, at, multiLine));
            }
        }
        return lines;
    }

    private static int SkipSpace(string text, int p)
    {
        while (p < text.Length && text[p] is ' ' or '\t')
        {
            p++;
        }
        return p;
    }

    private static int NextLine(string text, int p)
    {
        int nl = p >= text.Length ? -1 : text.IndexOf('\n', p);
        return nl < 0 ? text.Length : nl + 1;
    }

    private static FormatException Bad(string text, int p) =>
        new(Loc.Format("Agents_Toml_BadLine", text.AsSpan(0, Math.Min(p, text.Length)).Count('\n') + 1));

    /// <summary>A dotted name up to <paramref name="end"/>, its quotes and spaces removed; <paramref name="p"/> moves past
    /// <paramref name="end"/>.</summary>
    private static string Name(string text, ref int p, char end)
    {
        int start = p;
        var name = new System.Text.StringBuilder();
        for (; p < text.Length; p++)
        {
            char c = text[p];
            if (c == end)
            {
                p++;
                return name.Length > 0 ? name.ToString() : throw Bad(text, start);
            }
            if (c is '\r' or '\n')
            {
                break;
            }
            if (c is '"' or '\'')
            {
                int close = SkipString(text, p);
                name.Append(text, p + 1, close - p - 2);
                p = close - 1;
            }
            else if (c is not (' ' or '\t'))
            {
                name.Append(c);
            }
        }
        throw Bad(text, start);
    }

    /// <summary>The end of the value at <paramref name="p"/>: its line's end, once every bracket is closed.</summary>
    private static int SkipValue(string text, int p)
    {
        int start = p, depth = 0;
        while (p < text.Length)
        {
            switch (text[p])
            {
                case '"' or '\'':
                    p = SkipString(text, p);
                    continue;
                case '[' or '{':
                    depth++;
                    break;
                case ']' or '}':
                    depth--;
                    break;
                case '#':
                    int nl = text.IndexOf('\n', p);
                    p = nl < 0 ? text.Length : nl;
                    continue;
                case '\n' when depth <= 0:
                    return p;
            }
            p++;
        }
        return depth <= 0 ? p : throw Bad(text, start);
    }

    /// <summary>The position after the string that starts at <paramref name="p"/>.</summary>
    private static int SkipString(string text, int p)
    {
        int start = p;
        char quote = text[p];
        bool multi = p + 2 < text.Length && text[p + 1] == quote && text[p + 2] == quote;
        for (p += multi ? 3 : 1; p < text.Length; p++)
        {
            char c = text[p];
            if (c == '\\' && quote == '"')
            {
                p++;
            }
            else if (c == quote && !multi)
            {
                return p + 1;
            }
            else if (c == quote && p + 2 < text.Length && text[p + 1] == quote && text[p + 2] == quote)
            {
                p += 3;
                // Up to two quotes may stand right before the closing three.
                while (p < text.Length && text[p] == quote)
                {
                    p++;
                }
                return p;
            }
            else if (c == '\n' && !multi)
            {
                break;
            }
        }
        throw Bad(text, start);
    }
}
