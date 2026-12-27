using DirectLLM.Gguf;
using DirectLLM.Models;

namespace DirectLLM.App.Services;

/// <summary>How the app shows a model file. Only for the screen: a model's identity stays its path and file name.</summary>
/// <param name="Name">The catalog's name, or the file name of a model outside the catalog.</param>
/// <param name="Quant">The quantization tag of a catalog model; null outside the catalog (its file name has it).</param>
/// <param name="Title"><paramref name="Name"/>, with the tag, and the publisher if needed, when another model on this PC
/// has the same name.</param>
public sealed record ModelLabel(string Name, string? Quant, string Title)
{
    /// <summary>The tag to show beside <see cref="Title"/>; null when the title has it.</summary>
    public string? Tag => Title == Name ? Quant : null;

    /// <summary>"Qwen3-8B · Q4_K_M".</summary>
    public string Line => Tag is null ? Title : $"{Title} · {Tag}";
}

/// <summary>Names models by the catalog entry they are: as the last survey matched them, else by file name and size
/// (<see cref="Match"/>). Used on the UI thread only.</summary>
public sealed class ModelNames
{
    private readonly Dictionary<string, CatalogEntry?> _entries = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The catalog entry of a file the survey has not seen (the app sets it).</summary>
    public Func<string, CatalogEntry?> Match
    {
        get;
        set
        {
            field = value;
            _entries.Clear();
        }
    } = static _ => null;

    /// <summary>Takes the survey's matches and forgets earlier ones.</summary>
    public void Learn(IEnumerable<LibraryModel> library)
    {
        _entries.Clear();
        foreach (LibraryModel m in library)
        {
            _entries[m.Path] = m.Entry;
        }
    }

    private CatalogEntry? EntryOf(string path)
    {
        if (!_entries.TryGetValue(path, out CatalogEntry? entry))
        {
            _entries[path] = entry = Match(path);
        }
        return entry;
    }

    /// <summary>The label of <paramref name="path"/> among the models <paramref name="known"/> on this PC.</summary>
    public ModelLabel Label(string path, IEnumerable<string> known)
    {
        if (EntryOf(path) is not { } entry)
        {
            string file = GgufFile.ModelName(path);
            return new ModelLabel(file, null, file);
        }
        CatalogEntry[] same = known.Where(p => !string.Equals(p, path, StringComparison.OrdinalIgnoreCase))
            .Select(EntryOf).OfType<CatalogEntry>().Where(e => e.Name == entry.Name).ToArray();
        string title = same.Length == 0 ? entry.Name
            : same.All(e => e.Quant != entry.Quant) ? $"{entry.Name} {entry.Quant}"
            : $"{entry.Name} {entry.Quant} ({PublisherOf(entry)})";
        return new ModelLabel(entry.Name, entry.Quant, title);
    }

    /// <summary>The owner of the entry's repository.</summary>
    public static string PublisherOf(CatalogEntry entry) => entry.Repo[..entry.Repo.IndexOf('/')];
}
