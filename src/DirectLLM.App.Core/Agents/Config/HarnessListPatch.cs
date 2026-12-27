using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents.Config;

/// <summary>The marked block in a patch file of DeepSeek Harness (<c>cordis.patch.yml</c>), which is one YAML list. The
/// block adds items at its end, so the list must be written as block items without indentation: after <c>[]</c> or an
/// indented list our items would make the file invalid, and the harness then does not start. Such a file is
/// refused.</summary>
public sealed class HarnessListPatch(string file, string body) : MarkedBlockPatch(file, body)
{
    /// <summary>The id of our row. A second row of that id would stop the harness too.</summary>
    public const string RowId = "llm-pi-ai-directllm";

    public override string Apply(string? before)
    {
        bool first = true;
        foreach (string line in MarkedBlock.Remove(before ?? "").Split('\n').Select(l => l.TrimEnd()))
        {
            string text = line.TrimStart('\uFEFF');
            if (text.Length == 0 || text.TrimStart().StartsWith('#'))
            {
                continue;
            }
            if (text == "..." || (first && text != "-" && !text.StartsWith("- ", StringComparison.Ordinal)))
            {
                throw new FormatException(Loc.Get("Agents_Yaml_NotAList"));
            }
            first = false;
            if (text.EndsWith("id: " + RowId, StringComparison.Ordinal))
            {
                throw new FormatException(Loc.Format("Agents_Toml_ProviderTaken", RowId));
            }
        }
        return base.Apply(before);
    }
}
