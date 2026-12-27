using DirectLLM.Gguf;
using DirectLLM.Models;

namespace DirectLLM.App.Services;

/// <summary>How the app shows a model file. Only for the screen: a model's identity stays its path and file name.</summary>
/// <param name="Name">The catalog's name, or the file name of a model outside the catalog.</param>
/// <param name="Quant">The quantization tag of a catalog model; null outside the catalog (its file name has it).</param>
/// <param name="Title"><paramref name="Name"/>, with the tag, and if needed the publisher and the folder, when another
/// model on this PC has the same name.</param>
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
        (string Path, CatalogEntry Entry)[] same = known.Where(p => !string.Equals(p, path, StringComparison.OrdinalIgnoreCase))
            .Select(p => (Path: p, Entry: EntryOf(p)!)).Where(m => m.Entry?.Name == entry.Name).ToArray();
        (string Path, CatalogEntry Entry)[] sameTag = same.Where(m => m.Entry.Quant == entry.Quant).ToArray();
        string[] copies = sameTag.Where(m => PublisherOf(m.Entry) == PublisherOf(entry)).Select(m => m.Path).ToArray();
        string title = same.Length == 0 ? entry.Name
            : sameTag.Length == 0 ? $"{entry.Name} {entry.Quant}"
            : copies.Length == 0 ? $"{entry.Name} {entry.Quant} ({PublisherOf(entry)})"
            : $"{entry.Name} {entry.Quant} ({PublisherOf(entry)}, {FolderAmong(path, copies)})";
        return new ModelLabel(entry.Name, entry.Quant, title);
    }

    /// <summary>The name of the folder <paramref name="path"/> is in, or its full path when a copy's folder has the same
    /// name.</summary>
    private static string FolderAmong(string path, IEnumerable<string> copies)
    {
        static string Folder(string p) => Path.GetFileName(Path.GetDirectoryName(p) ?? "");
        string name = Folder(path);
        return name.Length > 0 && !copies.Any(c => string.Equals(Folder(c), name, StringComparison.OrdinalIgnoreCase))
            ? name : Path.GetDirectoryName(path) ?? "";
    }

    /// <summary>The owner of the entry's repository.</summary>
    public static string PublisherOf(CatalogEntry entry) => entry.Repo[..entry.Repo.IndexOf('/')];
}
