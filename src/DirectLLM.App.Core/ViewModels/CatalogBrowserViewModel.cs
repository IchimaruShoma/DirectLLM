using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>A size bucket of the catalog browser's filter (download size).</summary>
public sealed record SizeFilter(string Label, long Min, long Max)
{
    public static IReadOnlyList<SizeFilter> All { get; } =
    [
        new(Loc.Get("Catalog_SizeAny"), 0, long.MaxValue),
        new(Loc.Get("Catalog_SizeUpTo2"), 0, 2L << 30),
        new(Loc.Get("Catalog_Size2To10"), 2L << 30, 10L << 30),
        new(Loc.Get("Catalog_Size10To25"), 10L << 30, 25L << 30),
        new(Loc.Get("Catalog_SizeOver25"), 25L << 30, long.MaxValue),
    ];

    public bool Contains(long bytes) => bytes >= Min && bytes < Max;

    public override string ToString() => Label;
}

/// <summary>The catalog browser (docs/design-app.md, "Models page", "Browse all models"): one row per model with
/// its variants (quantizations and publishers), the shown one's estimated speed and fit on this PC and whether it is on
/// this PC, filtered by family and size; models of which nothing runs at a usable speed here are listed only with
/// "Everything". Download starts the download in the landing
/// screen's list (the dialog stays open); Use closes the dialog and goes through the plan dialog.</summary>
public sealed partial class CatalogBrowserViewModel : ObservableObject
{
    /// <summary>The family filter's "everything" choice.</summary>
    public static string AllFamilies { get; } = Loc.Get("Catalog_AllFamilies");

    private readonly LandingViewModel _landing;
    private readonly List<CatalogRowViewModel> _all = [];

    public CatalogBrowserViewModel(LandingViewModel landing, LandingData data)
    {
        _landing = landing;
        Rough = data.Recommendation.Rough;
        foreach (IGrouping<string, Estimate> model in data.Recommendation.All.GroupBy(e => e.Entry.Name))
        {
            _all.Add(new CatalogRowViewModel(model.Select(e => new CatalogVariantViewModel(this, e,
                data.Installed.GetValueOrDefault(e.Entry.Id), QuantInfoViewModel.Of(e, model, Rough))).ToArray()));
        }
        Families = [AllFamilies, .. _all.Select(r => r.Family).Distinct()];
        _landing.DownloadsChanged += OnDownloadsChanged;
        UpdateDownloads();
        Filter();
    }

    /// <summary>The family of a catalog entry: its name up to the first dash ("Qwen4-35B-A3B" is "Qwen4").</summary>
    public static string FamilyOf(CatalogEntry entry) =>
        entry.Name.IndexOf('-') is > 0 and int dash ? entry.Name[..dash] : entry.Name;

    /// <summary>Uncalibrated: every speed is a rough estimate.</summary>
    public bool Rough { get; }

    public IReadOnlyList<string> Families { get; }

    public IReadOnlyList<SizeFilter> Sizes => SizeFilter.All;

    [ObservableProperty]
    public partial string Family { get; set; } = AllFamilies;

    [ObservableProperty]
    public partial SizeFilter Size { get; set; } = SizeFilter.All[0];

    /// <summary>Also list the models that do not run at a usable speed here (greyed).</summary>
    [ObservableProperty]
    public partial bool ShowEverything { get; set; }

    partial void OnFamilyChanged(string value) => Filter();

    partial void OnSizeChanged(SizeFilter value) => Filter();

    partial void OnShowEverythingChanged(bool value) => Filter();

    /// <summary>The models with a variant the filters let through, highest rank first. Each shows such a variant; the
    /// user can still pick any other in the row's menu.</summary>
    public ObservableCollection<CatalogRowViewModel> Rows { get; } = [];

    /// <summary>"12 models · 3 more are too slow here (Everything shows them)".</summary>
    [ObservableProperty]
    public partial string Summary { get; private set; } = "";

    /// <summary>"Speeds are estimates for this PC" (rough when uncalibrated).</summary>
    public string SpeedNote => Rough
        ? Loc.Get("Catalog_SpeedNoteRough")
        : Loc.Get("Catalog_SpeedNote");

    /// <summary>The note on the speeds in parentheses (<see cref="Recommender.ShortSpeed"/>).</summary>
    public string SpeculationNote => Loc.Get("Catalog_SpeculationNote");

    /// <summary>A model on this PC the user chose with Use: the landing screen offers it once the dialog has
    /// closed.</summary>
    public string? ChosenPath { get; private set; }

    /// <summary>The view model asks the dialog to close (after Use).</summary>
    public event Action? CloseRequested;

    private void Filter()
    {
        Rows.Clear();
        int hidden = 0;
        foreach (CatalogRowViewModel r in _all)
        {
            CatalogVariantViewModel[] sized = r.Variants.Where(v => Size.Contains(v.Entry.Size)).ToArray();
            if ((Family != AllFamilies && r.Family != Family) || sized.Length == 0)
            {
                continue;
            }
            CatalogVariantViewModel[] passing = sized.Where(v => ShowEverything || v.RunsHere || v.HasOpenDownload).ToArray();
            if (passing.Length == 0)
            {
                hidden++;
                continue;
            }
            r.ShowOneOf(passing);
            Rows.Add(r);
        }
        string count = Rows.Count == 1 ? Loc.Get("Catalog_CountOne") : Loc.Format("Catalog_CountOther", Rows.Count);
        Summary = hidden == 0 ? count : Loc.Format("Catalog_SummaryHidden", count, hidden);
    }

    private void OnDownloadsChanged() => UpdateDownloads();

    private void UpdateDownloads()
    {
        foreach (CatalogRowViewModel r in _all)
        {
            r.UpdateDownloads(v => _landing.FindDownload(v.Entry.Id));
        }
    }

    internal void Go(CatalogVariantViewModel variant)
    {
        if (variant.InstalledPath is { } path)
        {
            ChosenPath = path;
            CloseRequested?.Invoke();
            return;
        }
        _landing.DownloadAsync(variant.Entry).Forget("the download");
        UpdateDownloads();
    }

    /// <summary>Stops following the landing screen's downloads (the dialog closed).</summary>
    public void Detach() => _landing.DownloadsChanged -= OnDownloadsChanged;
}
