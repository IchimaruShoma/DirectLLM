using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>A GGUF model of a repository in the Add dialog: one file or a shard set.</summary>
public sealed partial class HubFileViewModel(GgufChoice choice, bool recommended) : ObservableObject
{
    public GgufChoice Choice { get; } = choice;
    public string Name => Choice.Name;

    /// <summary>The quantization tag, or the file name without one.</summary>
    public string Title => Choice.Quant ?? Name;

    /// <summary>The file name is not the title: it shows under it.</summary>
    public bool HasFileName => Choice.Quant is not null;

    /// <summary>The one to take without a preference, until its header says this build cannot run it.</summary>
    [ObservableProperty]
    public partial bool IsRecommended { get; internal set; } = recommended;

    /// <summary>"19.9 GiB" or "34.7 GiB in 3 files".</summary>
    public string Size => Choice.Files.Count > 1 ? Loc.Format("AddModel_SizeInFiles", Format.Bytes(Choice.Size), Choice.Files.Count) : Format.Bytes(Choice.Size);
}

/// <summary>"Add from Hugging Face" (docs/design-app.md, "Model catalog"): a repository (<c>owner/name</c>,
/// <c>owner/name:QUANT</c>) or a <c>huggingface.co</c>/<c>hf.co</c> URL of a repository or a file; the repository's
/// GGUF files with their sizes; the header of the chosen one (a few MiB) checked against what this build runs and
/// planned on this PC; then Download (into the landing screen's list) or Use when it is already here.</summary>
public sealed partial class AddModelViewModel(IModelService models) : ObservableObject
{
    private CancellationTokenSource? _cts;
    private HubListing? _listing;

    /// <summary>What the user pasted.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(ListCommand))]
    public partial string Input { get; set; } = "";

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(ListCommand), nameof(DownloadCommand))]
    public partial bool IsBusy { get; private set; }

    /// <summary>"Listing Qwen/Qwen3-8B-GGUF…", "Reading the header of …", or the listing's summary.</summary>
    [ObservableProperty]
    public partial string Status { get; private set; } = Loc.Get("AddModel_Prompt");

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    public partial string? Error { get; private set; }

    public bool HasError => Error is not null;

    /// <summary>The repository's GGUF models (projector and draft-head files left out).</summary>
    public ObservableCollection<HubFileViewModel> Files { get; } = [];

    [ObservableProperty]
    public partial bool HasFiles { get; private set; }

    [ObservableProperty]
    public partial HubFileViewModel? Selected { get; set; }

    partial void OnSelectedChanged(HubFileViewModel? value)
    {
        Check = null;
        if (value is not null)
        {
            CheckAsync(value).Forget("checking the model");
        }
    }

    /// <summary>The header check of <see cref="Selected"/>.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasCheck), nameof(CheckText), nameof(PlanText), nameof(SourceText), nameof(ActionText),
        nameof(IsSupported), nameof(Info), nameof(HasInfo))]
    [NotifyCanExecuteChangedFor(nameof(DownloadCommand))]
    public partial HubCheck? Check { get; private set; }

    public bool HasCheck => Check is not null;

    public bool IsSupported => Check is { Unsupported: null };

    /// <summary>"DirectLLM can run this model (architecture qwen35)" or "Cannot run here: …". How well it runs is
    /// <see cref="PlanText"/>'s to say.</summary>
    public string CheckText => Check switch
    {
        null => "",
        { Unsupported: { } why } => Loc.Format("AddModel_Unsupported", why),
        { } c => Loc.Format("AddModel_Supported", c.Architecture),
    };

    /// <summary>"est. 41 tok/s · GPU, experts partly in RAM" from the plan on this PC.</summary>
    public string PlanText => Check?.Estimate is not { } e ? ""
        : e.Error is { } err ? Loc.Format("AddModel_CannotPlan", err)
        : EstimateText.Line(e, Check.Rough);

    /// <summary>The explanation of the file's quantization.</summary>
    public QuantInfoViewModel? Info => Check is { } c ? new QuantInfoViewModel(c.Choice.Quant, c.Mix, c.Choice.Size) : null;

    public bool HasInfo => HasCheck;

    /// <summary>Whether the file comes from the catalog (pinned) or from a pasted repository (verified against the
    /// endpoint's hash only).</summary>
    public string SourceText => Check switch
    {
        { Unsupported: not null } or null => "",
        { CatalogEntry: { } entry } => Loc.Format("AddModel_InCatalog", entry.Id),
        _ => Loc.Get("AddModel_NotInCatalog"),
    };

    /// <summary>"Use" when the file is already here, else "Download 4.7 GiB".</summary>
    public string ActionText => Check is { InstalledPath: not null } ? Loc.Get("Models_Use")
        : Check?.Request is { } r ? Loc.Format("AddModel_DownloadSize", Format.Bytes(r.TotalBytes)) : Loc.Get("Models_Download");

    /// <summary>The checked file to download, once the user chose Download.</summary>
    public HubCheck? Accepted { get; private set; }

    /// <summary>The file already on this PC the user chose with Use.</summary>
    public string? ChosenPath { get; private set; }

    /// <summary>The view model asks the dialog to close (after Download or Use).</summary>
    public event Action? CloseRequested;

    private bool CanList() => !IsBusy && Input.Trim().Length > 0;

    /// <summary>Parses the input and lists the repository's GGUF files; a quant or file in the input is
    /// preselected (and checked), else the recommended one.</summary>
    [RelayCommand(CanExecute = nameof(CanList))]
    private async Task ListAsync()
    {
        Error = null;
        Files.Clear();
        HasFiles = false;
        Selected = null;
        Check = null;
        _listing = null;
        ModelReference? reference = ModelReference.Parse(Input);
        if (reference?.Repo is not { } repo)
        {
            Error = Loc.Get("AddModel_BadInput");
            return;
        }
        CancellationToken ct = Restart();
        IsBusy = true;
        Status = Loc.Format("AddModel_Listing", repo);
        try
        {
            _listing = await models.ListRepositoryAsync(repo, reference.Revision, ct);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = Loc.Format("AddModel_ListFailed", repo, e.Message);
            Status = "";
            return;
        }
        catch (OperationCanceledException)
        {
            return;
        }
        finally
        {
            IsBusy = false;
        }
        GgufChoice? recommended = reference.Quant is null && reference.File is null ? RepoFiles.Recommended(_listing.Choices) : null;
        foreach (GgufChoice c in _listing.Choices.OrderBy(c => c.Size))
        {
            Files.Add(new HubFileViewModel(c, c == recommended));
        }
        HasFiles = Files.Count > 0;
        if (!HasFiles)
        {
            Error = Loc.Format("AddModel_NoGguf", repo);
            Status = "";
            return;
        }
        string commit = _listing.Commit[..Math.Min(10, _listing.Commit.Length)];
        Status = Files.Count == 1 ? Loc.Format("AddModel_ListedOne", repo, commit, Files.Count)
            : Loc.Format("AddModel_ListedOther", repo, commit, Files.Count);
        Selected = Files.FirstOrDefault(f => f.IsRecommended) ?? Requested(reference);
    }

    /// <summary>The file the reference names; null, with the reason in <see cref="Error"/>, when it is not there or
    /// several match.</summary>
    private HubFileViewModel? Requested(ModelReference reference)
    {
        IReadOnlyList<GgufChoice> matches = RepoFiles.Matches(_listing!.Choices, reference.Quant, reference.File);
        if (matches.Count == 1)
        {
            return Files.First(f => f.Choice == matches[0]);
        }
        string what = reference.File ?? reference.Quant!;
        Error = matches.Count == 0 ? Loc.Format("AddModel_NoMatch", reference.Repo, what) : Loc.Format("AddModel_SeveralMatch", reference.Repo, what);
        return null;
    }

    private async Task CheckAsync(HubFileViewModel file)
    {
        if (_listing is not { } listing)
        {
            return;
        }
        CancellationToken ct = Restart();
        IsBusy = true;
        Error = null;
        Status = Loc.Format("AddModel_Reading", file.Name);
        try
        {
            HubCheck check = await models.CheckAsync(listing, file.Choice, ct);
            if (Selected == file)
            {
                Check = check;
                file.IsRecommended &= check.Unsupported is null;
                Status = check.InstalledPath is not null ? Loc.Format("AddModel_AlreadyHere", file.Name) : Loc.Format("AddModel_FileSize", file.Name, file.Size);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception e)
        {
            if (Selected == file)
            {
                Error = Loc.Format("AddModel_ReadFailed", file.Name, e.Message);
                Status = "";
            }
        }
        finally
        {
            if (Selected == file)
            {
                IsBusy = false;
            }
        }
    }

    private bool CanDownload() => !IsBusy && Check is { Unsupported: null, Request: not null };

    /// <summary>Download (or Use, when it is already on this PC): closes the dialog.</summary>
    [RelayCommand(CanExecute = nameof(CanDownload))]
    private void Download()
    {
        if (Check is not { } check)
        {
            return;
        }
        if (check.InstalledPath is { } path)
        {
            ChosenPath = path;
        }
        else
        {
            Accepted = check;
        }
        CloseRequested?.Invoke();
    }

    private CancellationToken Restart()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        return _cts.Token;
    }

    /// <summary>Stops a listing or header read in progress (the dialog closed).</summary>
    public void Cancel()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = null;
    }
}
