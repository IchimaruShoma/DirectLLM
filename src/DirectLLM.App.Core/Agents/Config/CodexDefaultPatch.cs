using System.Text;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents.Config;

/// <summary>Makes DirectLLM the default of Codex's <c>config.toml</c>, which the ChatGPT desktop app reads and which has
/// no way to be told a model for one run (docs/design-app.md, "Desktop apps"). Four top-level keys go first in the
/// file, the user's own lines of those keys become comments where they stand, and the provider's table goes last.
/// <para>The desktop app rewrites this file while it runs: it puts keys between ours and appends tables. So every line
/// of ours is recognised by itself (a <see cref="Mark"/> at its end), and <see cref="Revert"/> takes those lines out and
/// nothing else, whatever now stands between them. In a file nobody changed since, that gives the original back byte
/// for byte.</para></summary>
/// <param name="file">Codex's <c>config.toml</c>.</param>
/// <param name="keys">The top-level keys with their values as TOML.</param>
/// <param name="provider">The provider's name: its table is <c>[model_providers.NAME]</c>.</param>
/// <param name="table">The lines of the provider's table.</param>
/// <param name="companion">The model catalog the keys point to.</param>
public sealed class CodexDefaultPatch(string file, IReadOnlyList<(string Key, string Value)> keys, string provider,
    IReadOnlyList<string> table, LaunchFile companion) : ConfigPatch(file)
{
    public const string Mark = "# DirectLLM";

    /// <summary>Before the user's own line of a key we set.</summary>
    public const string Kept = "# DirectLLM keeps: ";

    /// <summary>The comment above our keys.</summary>
    public const string Intro = "# DirectLLM: these lines make the local model Codex's default. Restore in DirectLLM removes them.";

    private string Table => "model_providers." + provider;

    public override PatchKind Kind => PatchKind.TomlDefault;

    public override LaunchFile? Companion => companion;

    public override string What => Loc.Format("Agents_What_CodexDefault", string.Join(", ", keys.Select(k => k.Key)), $"[{Table}]");

    public override string Apply(string? before)
    {
        string text = before ?? "";
        List<TomlLine> lines = TomlLines.Scan(text);
        // Only a file that has lines of ours is cleaned of them: in any other file every line is the user's, whatever it says.
        bool again = HasMark(text, lines);
        string current = "";
        foreach (TomlLine l in lines)
        {
            // A provider of that name (or all providers in one inline value) that is not ours: a second one would be an error
            // to Codex, and replacing it would lose the user's.
            bool taken = false;
            if (l.Kind == TomlLineKind.Table)
            {
                current = l.Name;
                taken = !again && IsOurTable(l.Name);
            }
            else if (l.Kind == TomlLineKind.Key && !IsOurTable(current))
            {
                string path = current.Length == 0 ? l.Name : current + "." + l.Name;
                taken = path == "model_providers" || IsOurTable(path);
            }
            if (taken)
            {
                throw new FormatException(Loc.Format("Agents_Toml_ProviderTaken", $"[{Table}]"));
            }
        }
        if (again)
        {
            text = Strip(text);
        }
        string nl = text.Contains("\r\n") ? "\r\n" : "\n";
        var result = new StringBuilder();
        result.Append(Intro).Append(nl);
        foreach ((string key, string value) in keys)
        {
            result.Append($"{key} = {value} {Mark}").Append(nl);
        }
        foreach (TomlLine l in TopLevel(TomlLines.Scan(text)))
        {
            if (l.Kind == TomlLineKind.Key && IsOurKey(l.Name))
            {
                if (l.MultiLine)
                {
                    throw new FormatException(Loc.Format("Agents_Toml_MultiLine", l.Name));
                }
                result.Append(Kept);
            }
            result.Append(text, l.Start, l.End - l.Start);
        }
        int tables = TopLevel(TomlLines.Scan(text)).Select(l => l.End).DefaultIfEmpty(0).Last();
        result.Append(text, tables, text.Length - tables);
        // After a blank line, or after the missing final line break; Strip takes one line break away again.
        result.Append(nl).Append($"[{Table}] {Mark}").Append(nl);
        foreach (string line in table)
        {
            result.Append(line).Append(nl);
        }
        return result.ToString();
    }

    public override string? Revert(string current, bool createdFile, int createdParents = 0)
    {
        string text = Strip(current);
        return createdFile && text.Trim().Length == 0 ? null : text;
    }

    /// <summary>The keys and the table as they stand, without what the desktop app put between them; null when none of our
    /// lines is there. Without any mark (something rewrote the file without its comments), our provider's table and a
    /// default that names it still count: Codex then still uses this server.</summary>
    public override string? Entry(string? text)
    {
        if (text is null)
        {
            return null;
        }
        List<TomlLine> lines = TomlLines.Scan(text);
        if (!HasMark(text, lines) && !(ProviderIsOurs(text, lines) && lines.Any(l => l.Kind == TomlLineKind.Table && l.Name == Table)))
        {
            return null;
        }
        IEnumerable<string> top = TopLevel(lines).Where(l => l.Kind == TomlLineKind.Key && IsOurKey(l.Name))
            .Select(l => Unmarked(l.In(text))).Order(StringComparer.Ordinal);
        return string.Join("\n", top.Concat(OurTable(lines).Select(l => Unmarked(l.In(text)))));
    }

    private static bool HasMark(string text, List<TomlLine> lines) =>
        lines.Any(l => l.Kind is TomlLineKind.Key or TomlLineKind.Table && IsMarked(l.In(text)));

    private bool ProviderIsOurs(string text, List<TomlLine> lines) =>
        TopLevel(lines).Any(l => l is { Kind: TomlLineKind.Key, Name: "model_provider" } && IsOurValue(l.Name, l.In(text)));

    private bool IsOurTable(string name) => name == Table || name.StartsWith(Table + ".", StringComparison.Ordinal);

    private bool IsOurKey(string name) => keys.Any(k => k.Key == name);

    private static bool IsMarked(string line) => line.TrimEnd().EndsWith(Mark, StringComparison.Ordinal);

    private static string Unmarked(string line)
    {
        line = line.Trim();
        return line.EndsWith(Mark, StringComparison.Ordinal) ? line[..^Mark.Length].TrimEnd() : line;
    }

    /// <summary>The statements before the first table header.</summary>
    private static IEnumerable<TomlLine> TopLevel(IEnumerable<TomlLine> lines) => lines.TakeWhile(l => l.Kind != TomlLineKind.Table);

    /// <summary>The header and the keys of our provider's table and of tables under it, up to the next header. Blank
    /// lines and comments are not ours: those at its end belong to the next table.</summary>
    private IEnumerable<TomlLine> OurTable(IEnumerable<TomlLine> lines)
    {
        bool inside = false;
        foreach (TomlLine l in lines)
        {
            if (l.Kind == TomlLineKind.Table)
            {
                inside = IsOurTable(l.Name);
            }
            if (inside && (l.Kind is TomlLineKind.Table or TomlLineKind.Key))
            {
                yield return l;
            }
        }
    }

    /// <summary><paramref name="text"/> without our lines and with the user's own lines active again.</summary>
    private string Strip(string text)
    {
        List<TomlLine> lines = TomlLines.Scan(text);
        var top = TopLevel(lines).ToHashSet();
        var ours = OurTable(lines).ToHashSet();
        bool providerIsOurs = ProviderIsOurs(text, lines);
        var kept = new HashSet<string>(StringComparer.Ordinal);
        foreach (TomlLine l in top.Where(l => l.Kind == TomlLineKind.Comment))
        {
            if (KeptLine(l.In(text)) is { } line)
            {
                kept.UnionWith(TomlLines.Scan(line).Select(k => k.Name));
            }
        }
        var result = new StringBuilder(text.Length);
        bool cut = false;
        foreach (TomlLine l in lines)
        {
            string line = l.In(text);
            if (ours.Contains(l))
            {
                if (l.Kind == TomlLineKind.Table && l.Name == Table)
                {
                    DropLineBreak(result);
                    cut = true;
                }
                continue;
            }
            if (top.Contains(l))
            {
                if (l.Kind == TomlLineKind.Comment && KeptLine(line) is { } own)
                {
                    line = own;
                }
                else if (l.Kind == TomlLineKind.Comment && line.TrimEnd() == Intro)
                {
                    continue;
                }
                // A key of ours is out when we wrote it, or when it replaced the user's line that comes back (the key would
                // stand twice). While our provider is the default, the window and the catalog are ours too, whatever became
                // of their marks. A model picked anew stays.
                else if (l.Kind == TomlLineKind.Key && IsOurKey(l.Name) && (IsMarked(line) || kept.Contains(l.Name) || IsOurValue(l.Name, line) || (providerIsOurs && l.Name != "model")))
                {
                    continue;
                }
            }
            if (cut && result.Length > 0 && result[^1] != '\n' && line[0] is not ('\r' or '\n'))
            {
                result.Append(text.Contains("\r\n") ? "\r\n" : "\n"); // the line break belonged to the user after all
            }
            cut = false;
            result.Append(line);
        }
        return result.ToString();
    }

    private static string? KeptLine(string line) => line.StartsWith(Kept, StringComparison.Ordinal) ? line[Kept.Length..] : null;

    private bool IsOurValue(string name, string line) => keys.Any(k => k.Key == name && Unmarked(line) == $"{k.Key} = {k.Value}");

    private static void DropLineBreak(StringBuilder text)
    {
        if (text.Length > 0 && text[^1] == '\n')
        {
            text.Length -= text.Length > 1 && text[^2] == '\r' ? 2 : 1;
        }
    }
}
