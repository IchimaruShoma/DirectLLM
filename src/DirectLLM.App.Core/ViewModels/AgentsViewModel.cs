using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Agents;
using DirectLLM.App.Agents.Config;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>One agent's card on the Agents page (docs/design-app.md 3.9): its detection, Launch and the folder it
/// opens in, Apply config, Revert, Update, Snippet, Details and its notes. The vendor's desktop app
/// (<see cref="Desktop"/>) is a card of its own inside it.</summary>
public sealed partial class AgentCardViewModel : ObservableObject
{
    private readonly AgentsViewModel _owner;

    public AgentCardViewModel(AgentsViewModel owner, AgentDefinition definition)
    {
        _owner = owner;
        Definition = definition;
        Detection = AgentDetection.None;
        IsDetecting = definition.Support == AgentSupport.Supported;
        Desktop = definition.Desktop is { } d ? new AgentCardViewModel(owner, d) { IsDesktop = true } : null;
        Refresh();
    }

    /// <summary>The desktop app of this agent (docs/design-app.md 11.8), or null.</summary>
    public AgentCardViewModel? Desktop { get; }

    public bool HasDesktop => Desktop is not null;

    /// <summary>This is the desktop app's part of a card.</summary>
    public bool IsDesktop { get; private init; }

    /// <summary>The agent or its desktop app is on this PC, or a configuration of ours is still in place: the card is
    /// shown, not folded away.</summary>
    public bool IsFound => IsInstalled || Config != ConfigState.None || Desktop?.IsFound == true;

    public AgentDefinition Definition { get; }
    public string Id => Definition.Id;
    public string Name => Definition.Name;
    public string ApiText => Definition.ApiText;

    [ObservableProperty]
    public partial AgentDetection Detection { get; private set; }

    [ObservableProperty]
    public partial bool IsDetecting { get; private set; }

    [ObservableProperty]
    public partial ConfigState Config { get; private set; }

    /// <summary>"2.1.346 · installed · config applied", "not installed", "detecting…".</summary>
    [ObservableProperty]
    public partial string StatusText { get; private set; } = "";

    public bool IsInstalled => Detection.Installed;
    public bool IsSupported => Definition.Support == AgentSupport.Supported;
    public bool IsUnsupported => !IsSupported;
    public string? SupportNote => Definition.SupportNote;

    /// <summary>Launch is offered (installed, a tier-1 agent, and its version has a launch).</summary>
    [ObservableProperty]
    public partial bool HasLaunch { get; private set; }

    /// <summary>Launch works now (an agent that reads only its own file needs Apply config first).</summary>
    [ObservableProperty]
    public partial bool CanLaunch { get; private set; }

    /// <summary>Why Launch is not available yet, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasLaunchHint))]
    public partial string? LaunchHint { get; private set; }

    public bool HasLaunchHint => LaunchHint is not null;

    /// <summary>A warning before launching (the user's settings override the launch), or null.</summary>
    [ObservableProperty]
    public partial string? LaunchWarning { get; private set; }

    [ObservableProperty]
    public partial bool CanApply { get; private set; }

    public bool CanRevert => Config != ConfigState.None;
    public bool CanUpdate => Config == ConfigState.OutOfDate;
    public bool CanSnippet => IsSupported;

    /// <summary>With Launch as the card's one main action, the others are in its More menu; without it they are
    /// buttons.</summary>
    public bool ShowsApply => CanApply && !HasLaunch;

    public bool ShowsSnippet => CanSnippet && !HasLaunch;

    /// <summary>A configuration to import can be saved (Claude Desktop).</summary>
    public bool CanExport => Definition.Export is not null;

    /// <summary>The folder Launch opens the agent in, or null: it asks for one.</summary>
    public string? LaunchFolder => _owner.FolderFor(this);

    /// <summary>The folder button's text: the folder's own name, or that one is asked for.</summary>
    public string LaunchFolderText => LaunchFolder is { } f
        ? Path.GetFileName(Path.TrimEndingDirectorySeparator(f)) is { Length: > 0 } name ? name : f
        : Loc.Get("Agents_ChooseFolder");

    public string LaunchFolderTip => LaunchFolder ?? Loc.Get("Agents_ChooseFolder");

    /// <summary>Update and Snippet work now: the window agents are told is known or being planned.</summary>
    public bool CanTell => _owner.WindowBlock is null;

    /// <summary>This agent was launched with a larger window than the model now gives (docs/design-agent-context.md
    /// 5.4).</summary>
    public bool NeedsRestart => _owner.IsStale(Id);
    public bool ShowInstall => IsSupported && !IsInstalled && !IsDetecting && Definition.Url is not null;

    public string NotesText => string.Join("\n", (RoomText is { } room ? [room] : Array.Empty<string>()).Concat(Definition.Notes).Concat(
        Definition.NeedsTools && _owner.TakesTools == false ? [Loc.Get("Agents_NeedsTools")] : []));

    /// <summary>The conversation the window leaves after the agent's own prompt ("About 33K tokens of conversation
    /// after its own 20.5K prompt"), or the warning that the window is smaller than that prompt; null when the window
    /// or the prompt is not known (docs/design-agent-context.md 7.3).</summary>
    public string? RoomText
    {
        get
        {
            if (!IsSupported || Definition.BasePromptTokens is not { } own || _owner.Window is not { } w)
            {
                return null;
            }
            string ownK = (own / 1000.0).ToString("0.#", CultureInfo.CurrentCulture);
            int room = w.Input - own;
            return room < AgentRoomMinimum
                ? Loc.Format("Agents_WindowTooSmall", w.Advertised, Name, ownK)
                : Loc.Format("Agents_Room", (room / 1000).ToString(CultureInfo.CurrentCulture), ownK);
        }
    }

    /// <summary>The least conversation room that counts as room (below it the card warns).</summary>
    internal const int AgentRoomMinimum = 2048;

    public bool HasNotes => NotesText.Length > 0;

    /// <summary>The folders of the folder menu, most recent first.</summary>
    public IReadOnlyList<string> RecentFolders => _owner.RecentFolders;

    /// <summary>Detection runs again: the card says so and keeps what it showed until the result is there.</summary>
    internal void Detecting()
    {
        IsDetecting = true;
        Refresh();
    }

    /// <summary>Takes a detection result.</summary>
    internal void Detected(AgentDetection detection)
    {
        Detection = detection;
        IsDetecting = false;
        Refresh();
    }

    /// <summary>Recomputes what the card offers from the detection, the endpoint and the applied configuration.</summary>
    public void Refresh()
    {
        AgentContext c = _owner.ContextFor(this);
        ConfigPatch? patch = IsInstalled || IsSupported ? _owner.PatchFor(this, c) : null;
        Config = patch is null ? ConfigState.None : _owner.Store.State(Id, patch);
        LaunchPlan? plan = IsInstalled ? Definition.Launch?.Invoke(c) : null;
        HasLaunch = plan is not null;
        bool needsConfig = Definition.LaunchNeedsConfig(c) && Config == ConfigState.None;
        string? block = _owner.WindowBlock;
        CanLaunch = HasLaunch && !needsConfig && block is null;
        LaunchHint = !HasLaunch ? null : needsConfig ? Loc.Format("Agents_LaunchNeedsConfig", Name) : block;
        LaunchWarning = HasLaunch ? Definition.LaunchWarning(c) : null;
        CanApply = IsInstalled && patch is not null && Config == ConfigState.None && block is null;
        var parts = new List<string>();
        if (IsDetecting)
        {
            parts.Add(Loc.Get("Agents_Status_Detecting"));
        }
        else if (!IsSupported)
        {
            parts.Add(Definition.Support == AgentSupport.Discontinued ? Loc.Get("Agents_Status_Discontinued") : Loc.Get("Agents_Status_NotSupported"));
        }
        else if (IsInstalled)
        {
            if (Detection.Version is { } v)
            {
                parts.Add(v);
            }
            parts.Add(Detection.FoundAs == "VS Code extension" ? Loc.Get("Agents_Status_InstalledInVsCode") : Loc.Get("Agents_Status_Installed"));
        }
        else
        {
            parts.Add(Loc.Get("Agents_Status_NotInstalled"));
        }
        parts.Add(Config switch
        {
            ConfigState.Applied when IsDesktop => Loc.Get("Agents_Status_Connected"),
            ConfigState.OutOfDate when IsDesktop => Loc.Get("Agents_Status_ConnectedOutOfDate"),
            ConfigState.Modified when IsDesktop => Loc.Get("Agents_Status_ConnectedModified"),
            ConfigState.Applied => Loc.Get("Agents_Status_ConfigApplied"),
            ConfigState.OutOfDate => Loc.Get("Agents_Status_ConfigOutOfDate"),
            ConfigState.Modified => Loc.Get("Agents_Status_ConfigModified"),
            _ => "",
        });
        if (NeedsRestart)
        {
            parts.Add(Loc.Get("Agents_Status_RestartNeeded"));
        }
        StatusText = string.Join(" · ", parts.Where(p => p.Length > 0));
        OnPropertyChanged(nameof(IsInstalled));
        OnPropertyChanged(nameof(CanRevert));
        OnPropertyChanged(nameof(CanUpdate));
        OnPropertyChanged(nameof(CanTell));
        OnPropertyChanged(nameof(NeedsRestart));
        OnPropertyChanged(nameof(ShowInstall));
        OnPropertyChanged(nameof(NotesText));
        OnPropertyChanged(nameof(HasNotes));
        OnPropertyChanged(nameof(RecentFolders));
        OnPropertyChanged(nameof(LaunchFolder));
        OnPropertyChanged(nameof(LaunchFolderText));
        OnPropertyChanged(nameof(LaunchFolderTip));
        OnPropertyChanged(nameof(ShowsApply));
        OnPropertyChanged(nameof(ShowsSnippet));
        OnPropertyChanged(nameof(IsFound));
    }

    /// <summary>Launch in the folder the card shows (asks for one when there is none).</summary>
    [RelayCommand]
    private Task LaunchAsync() => _owner.LaunchAsync(this, folder: null);

    /// <summary>Sets the folder of the next launches; launches nothing.</summary>
    [RelayCommand]
    private void UseFolder(string folder) => _owner.UseFolder(this, folder);

    [RelayCommand]
    private Task BrowseAsync() => _owner.BrowseFolderAsync(this);

    /// <summary>Opens the desktop app.</summary>
    [RelayCommand]
    private void Open() => _owner.OpenDesktop(this);

    [RelayCommand]
    private Task ExportAsync() => _owner.ExportAsync(this);

    [RelayCommand]
    private Task ApplyAsync() => _owner.ApplyAsync(this);

    [RelayCommand]
    private Task UpdateAsync() => _owner.ApplyAsync(this);

    [RelayCommand]
    private Task RevertAsync() => _owner.RevertAsync(this);

    [RelayCommand]
    private Task SnippetAsync() => _owner.ShowSnippetAsync(this);

    [RelayCommand]
    private Task DetailsAsync() => _owner.ShowDetailsAsync(this);

    [RelayCommand]
    private void HowToInstall()
    {
        if (Definition.Url is { } url)
        {
            _owner.Dialogs.OpenFile(url);
        }
    }
}

/// <summary>An agent launched in this run of the app, when, and the window it was told (it travels in the launched
/// process's environment, so a later change does not reach it).</summary>
public sealed record AgentLaunch(string Id, string Name, DateTimeOffset Time, AgentWindow Told);

/// <summary>The Agents page (docs/design-app.md 3.9, 11): a card per catalog agent, installed ones first, and
/// the strip of what agents need from the server. Every launch, configuration and snippet tells the agent the
/// <see cref="AgentWindow"/> of the server's real context: the loaded model's, else a fresh plan of the model in use,
/// which is then promised to its next load (docs/design-agent-context.md 5.3); with neither, those actions are refused
/// with the reason. Detection runs off the UI thread when the page opens (cards fill in
/// as results arrive) and on Rescan. Launch starts the server first when it is off; it changes no file the user owns.
/// Apply config and Revert go through the preview dialog.</summary>
public sealed partial class AgentsViewModel : ObservableObject
{
    public const int MaxRecentFolders = 10;

    /// <summary>The most agents the tray lists.</summary>
    public const int MaxTrayAgents = 3;

    private readonly Func<AgentDefinition, CancellationToken, Task<AgentDetection>> _detect;
    private readonly ITerminalLauncher _launcher;
    private readonly ServerViewModel _server;
    private readonly ServerDashboardViewModel _dashboard;
    private readonly IClipboard _clipboard;
    private readonly IUiDispatcher _ui;
    private readonly IAgentEnvironment _env;
    private readonly string _agentsDir;
    private Task? _detecting;
    private readonly Dictionary<string, string> _folders = [];
    private readonly List<AgentLaunch> _launches = [];
    private string _staleKey = "";
    private string? _windowKey;

    public AgentsViewModel(Func<AgentDefinition, CancellationToken, Task<AgentDetection>> detect, IAgentEnvironment env, ITerminalLauncher launcher,
        AppliedConfigStore store, ServerDashboardViewModel dashboard, IDialogs dialogs, IClipboard clipboard, IUiDispatcher ui, string agentsDir,
        IReadOnlyList<AgentDefinition>? catalog = null)
    {
        _detect = detect;
        _env = env;
        _launcher = launcher;
        Store = store;
        _dashboard = dashboard;
        _server = dashboard.Server;
        Dialogs = dialogs;
        _clipboard = clipboard;
        _ui = ui;
        _agentsDir = agentsDir;
        foreach (AgentDefinition a in catalog ?? AgentCatalog.All)
        {
            Cards.Add(new AgentCardViewModel(this, a));
        }
        _server.PropertyChanged += OnServerChanged;
        _dashboard.PropertyChanged += OnServerChanged;
        OtherCards.CollectionChanged += (_, _) => OnPropertyChanged(nameof(OthersTitle));
        RefreshStrip();
    }

    public AppliedConfigStore Store { get; }
    public IDialogs Dialogs { get; }
    private AppSettings Settings => _server.Shell.Settings;

    /// <summary>The packaged app cannot write files under AppData in place (docs/design-app.md 8.9): those agents get
    /// a snippet only.</summary>
    public bool Packaged { get; init; }

    public ObservableCollection<AgentCardViewModel> Cards { get; } = [];

    /// <summary>The cards and the desktop apps on them: everything that is detected and configured.</summary>
    private IEnumerable<AgentCardViewModel> AllCards => Cards.SelectMany(c => c.Desktop is { } d ? new[] { c, d } : [c]);

    /// <summary>What the page shows first: the agents on this PC. Filled once detection has run.</summary>
    public ObservableCollection<AgentCardViewModel> FoundCards { get; } = [];

    /// <summary>The rest, folded: agents not installed and those that cannot be connected.</summary>
    public ObservableCollection<AgentCardViewModel> OtherCards { get; } = [];

    /// <summary>The first detection has not finished: the page has no cards yet.</summary>
    [ObservableProperty]
    public partial bool IsLooking { get; private set; } = true;

    [ObservableProperty]
    public partial bool HasOthers { get; private set; }

    /// <summary>The rest is unfolded (it starts so when no agent was found).</summary>
    [ObservableProperty]
    public partial bool OthersExpanded { get; set; }

    public string OthersTitle => Loc.Format("Agents_Others", OtherCards.Count);

    /// <summary>Drops what detection cached (versions), so a rescan sees an updated agent.</summary>
    public Action? ForgetDetections { get; init; }

    /// <summary>The model takes tools (from the dashboard), or null.</summary>
    public bool? TakesTools => _dashboard.TakesTools;

    public IReadOnlyList<string> RecentFolders => Settings.AgentFolders;

    /// <summary>Raised after a launch (the tray lists launched agents).</summary>
    public event Action? Launched;

    /// <summary>Raised when the launched agents that need a restart change (the tray lists them).</summary>
    public event Action? StaleChanged;

    /// <summary>The time launches record (tests replace it).</summary>
    public IClock Clock { get; init; } = SystemClock.Instance;

    /// <summary>Opens a page (Change model… opens Models).</summary>
    public event Action<AppPage>? NavigateRequested;

    // ---- The strip ----

    [ObservableProperty]
    public partial string StripText { get; private set; } = "";

    public bool ServerOff => !_server.IsRunning;
    public bool NoModel => !_server.Shell.HasModel;
    public bool ContextLow => _dashboard.HasContextWarning;

    /// <summary>Reload for agents is offered (a chat goal with a short context).</summary>
    public bool CanReloadForAgents => _dashboard.CanReloadForAgents;
    public bool NoTools => _dashboard.TakesTools == false;
    public bool HasStripWarning => ServerOff || NoModel || ContextLow || NoTools;

    /// <summary>The window agents are told now (the loaded model's context, else the plan's), or null while it is
    /// planned or when it cannot be.</summary>
    public AgentWindow? Window => _dashboard.Window;

    /// <summary>Why no window can be told (no model, or the plan failed), or null. Launch, Apply config, Update and
    /// Snippet are off meanwhile; while a plan runs they wait for it instead.</summary>
    public string? WindowBlock => !_server.Shell.HasModel ? Loc.Get("Agents_NeedsModel")
        : Window is null && _dashboard.PlanError is { } e ? Loc.Format("Agents_PlanFailed", _server.Shell.ModelName, e)
        : null;

    /// <summary>The plan failure for the strip (no model has its own fix), or null.</summary>
    public string? PlanProblem => _server.Shell.HasModel ? WindowBlock : null;

    public bool HasPlanProblem => PlanProblem is not null;

    /// <summary>The agents launched in this run that were told a larger window than the model now gives.</summary>
    public IReadOnlyList<AgentLaunch> StaleLaunches => Window is { } w ? [.. _launches.Where(l => l.Told.Advertised > w.Advertised)] : [];

    public bool IsStale(string id) => StaleLaunches.Any(l => l.Id == id);

    /// <summary>"Claude Code (started 14:02) was told a window of 61440 tokens; the model now gives agents 30720.
    /// Restart it.", one line per agent.</summary>
    public string StaleText => Window is { } w
        ? string.Join("\n", StaleLaunches.Select(l => Loc.Format("Agents_Stale_Launched", l.Name,
            l.Time.ToLocalTime().ToString("t", CultureInfo.CurrentCulture), l.Told.Advertised, w.Advertised)))
        : "";

    public bool HasStale => StaleLaunches.Count > 0;

    /// <summary>Forgets the stale launches (the user closed or restarted them).</summary>
    [RelayCommand]
    private void DismissStale()
    {
        _launches.RemoveAll(l => StaleLaunches.Contains(l));
        RefreshCards();
    }

    /// <summary>An error of the last action (a launch that failed), or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    public partial string? Error { get; private set; }

    public bool HasError => Error is not null;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasMessage))]
    public partial string? Message { get; private set; }

    public bool HasMessage => Message is not null;

    private void OnServerChanged(object? sender, PropertyChangedEventArgs e) => RefreshStrip();

    private void RefreshStrip()
    {
        string windowKey = $"{Window?.Context}|{WindowBlock}";
        if (windowKey != _windowKey)
        {
            // The window or the reason there is none changed: what the cards would write, whether they can, and who
            // needs a restart.
            _windowKey = windowKey;
            foreach (AgentCardViewModel card in AllCards)
            {
                card.Refresh();
            }
        }
        var parts = new List<string>
        {
            _server.IsRunning ? Loc.Get("Agents_Strip_ServerRunning") : Loc.Get("Agents_Strip_ServerOff"),
            _server.Shell.HasModel ? _server.Shell.ModelName : Loc.Get("Agents_Strip_NoModel"),
        };
        if (Window is { } w)
        {
            parts.Add(Loc.Format("Agents_Strip_Window", w.Advertised, w.Context, w.Output));
        }
        else if (_server.Shell.HasModel && _dashboard.PlanError is null)
        {
            parts.Add(Loc.Get("Agents_Strip_Planning"));
        }
        parts.Add(_dashboard.ToolsText);
        StripText = string.Join(" · ", parts);
        OnPropertyChanged(nameof(Window));
        OnPropertyChanged(nameof(PlanProblem));
        OnPropertyChanged(nameof(HasPlanProblem));
        OnPropertyChanged(nameof(StaleText));
        OnPropertyChanged(nameof(HasStale));
        string staleKey = string.Join(",", StaleLaunches.Select(l => l.Id));
        if (staleKey != _staleKey)
        {
            _staleKey = staleKey;
            StaleChanged?.Invoke();
        }
        OnPropertyChanged(nameof(ServerOff));
        OnPropertyChanged(nameof(NoModel));
        OnPropertyChanged(nameof(ContextLow));
        OnPropertyChanged(nameof(CanReloadForAgents));
        OnPropertyChanged(nameof(NoTools));
        OnPropertyChanged(nameof(HasStripWarning));
        OnPropertyChanged(nameof(TakesTools));
    }

    /// <summary>What the builders read: today's port, key, window and capabilities; null while the window is not
    /// known.</summary>
    public AgentEndpoint? Endpoint => Window is { } w ? EndpointFor(w) : null;

    private AgentEndpoint EndpointFor(AgentWindow window) => new()
    {
        Port = _server.Port,
        ApiKey = _server.ApiKey,
        Window = window,
        Tools = _dashboard.TakesTools,
        Images = _server.Shell.ModelPath is { } model && Settings.Mmproj.ContainsKey(model),
    };

    /// <summary>The builders' input for <paramref name="card"/> with <paramref name="endpoint"/>; without one, the
    /// endpoint the card shows its state with: today's window, else the one its applied configuration recorded,
    /// else the smallest context. That one only decides what the card offers (whether an entry is out of date,
    /// whether the agent has a launch) and is never written or handed to an agent.</summary>
    internal AgentContext ContextFor(AgentCardViewModel card, AgentEndpoint? endpoint = null) =>
        new(endpoint ?? Endpoint ?? EndpointFor(AgentWindow.For(Store.Find(card.Id) is { Context: > 0 } r ? r.Context : Runtime.ContextSize.AutoFloor)),
            _env, card.Detection, _agentsDir);

    /// <summary>The endpoint to hand to an agent now, with the window of <see cref="ServerDashboardViewModel.ContextForAgentsAsync"/>;
    /// null with <see cref="Error"/> set when there is no model or no plan. Once it is handed over,
    /// <see cref="Promise"/> pins its context for the model's next load.</summary>
    private async Task<AgentEndpoint?> TellAsync()
    {
        int? context = _server.Shell.HasModel ? await _dashboard.ContextForAgentsAsync() : null;
        if (context is not { } c)
        {
            Error = WindowBlock ?? Loc.Get("Agents_NeedsModel");
            RefreshCards();
            return null;
        }
        return EndpointFor(AgentWindow.For(c));
    }

    /// <summary>An agent was told <paramref name="endpoint"/>'s window: the next load of the model keeps its
    /// context.</summary>
    private void Promise(AgentEndpoint endpoint) => _server.Shell.PromiseContext(endpoint.Window.Context);

    /// <summary>The card's patch, or null (none, or under AppData in the packaged app).</summary>
    internal ConfigPatch? PatchFor(AgentCardViewModel card, AgentContext c)
    {
        ConfigPatch? patch = card.Definition.Patch?.Invoke(c);
        if (patch is not null && Packaged && (IsUnder(patch.File, _env.RoamingAppData) || IsUnder(patch.File, _env.LocalAppData)))
        {
            return null;
        }
        return patch;
    }

    private static bool IsUnder(string file, string folder) =>
        Path.GetFullPath(file).StartsWith(Path.GetFullPath(folder).TrimEnd('\\') + "\\", StringComparison.OrdinalIgnoreCase);

    // ---- Detection ----

    /// <summary>Detects every agent once (the page opened); later calls wait for the same run.</summary>
    public Task EnsureDetectedAsync() => _detecting ??= DetectAllAsync();

    [RelayCommand]
    private Task RescanAsync()
    {
        ForgetDetections?.Invoke();
        foreach (AgentCardViewModel card in AllCards.Where(c => c.IsSupported))
        {
            card.Detecting();
        }
        _detecting = DetectAllAsync();
        return _detecting;
    }

    private async Task DetectAllAsync()
    {
        // At the same time, but shown one after the other as they finish.
        await foreach (Task<(AgentCardViewModel Card, AgentDetection Found)> done in Task.WhenEach([.. AllCards.Where(c => c.IsSupported).Select(DetectAsync)]))
        {
            (AgentCardViewModel card, AgentDetection found) = await done;
            _ui.Post(() =>
            {
                card.Detected(found);
                Sort(); // a card shows as soon as its agent is found
            });
        }
        _ui.Post(() =>
        {
            bool first = IsLooking;
            IsLooking = false;
            Sort();
            if (first)
            {
                OthersExpanded = FoundCards.Count == 0;
            }
        });
    }

    private async Task<(AgentCardViewModel Card, AgentDetection Found)> DetectAsync(AgentCardViewModel card)
    {
        try
        {
            return (card, await Task.Run(() => _detect(card.Definition, CancellationToken.None)));
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            return (card, AgentDetection.None);
        }
    }

    /// <summary>Agents on this PC first, then the others in catalog order, the unsupported ones last.</summary>
    private void Sort()
    {
        AgentCardViewModel[] sorted = [.. Cards.OrderBy(c => c.IsFound ? 0 : c.IsSupported ? 1 : 2)
            .ThenBy(c => AgentCatalog.All.ToList().FindIndex(a => a.Id == c.Id))];
        for (int i = 0; i < sorted.Length; i++)
        {
            int at = Cards.IndexOf(sorted[i]);
            if (at != i)
            {
                Cards.Move(at, i);
            }
        }
        Fill(FoundCards, [.. sorted.Where(c => c.IsFound)]);
        if (!IsLooking)
        {
            Fill(OtherCards, [.. sorted.Where(c => !c.IsFound)]);
            HasOthers = OtherCards.Count > 0;
        }
    }

    /// <summary>Makes a list hold <paramref name="cards"/>, moving and inserting only what differs (the page keeps its
    /// scroll position).</summary>
    private static void Fill(ObservableCollection<AgentCardViewModel> list, AgentCardViewModel[] cards)
    {
        for (int i = 0; i < cards.Length; i++)
        {
            int at = list.IndexOf(cards[i]);
            if (at < 0)
            {
                list.Insert(i, cards[i]);
            }
            else if (at != i)
            {
                list.Move(at, i);
            }
        }
        while (list.Count > cards.Length)
        {
            list.RemoveAt(list.Count - 1);
        }
    }

    /// <summary>Recomputes every card (the endpoint or a configuration changed).</summary>
    public void RefreshCards()
    {
        foreach (AgentCardViewModel card in AllCards)
        {
            card.Refresh();
        }
        RefreshStrip();
    }

    // ---- Launch ----

    /// <summary>The folder the next launch of <paramref name="card"/> uses: the one chosen on the card, else its last
    /// one, else the last of any agent; null when there is none.</summary>
    internal string? FolderFor(AgentCardViewModel card) => _folders.GetValueOrDefault(card.Id)
        ?? Settings.LaunchedAgents.FirstOrDefault(l => l.Id == card.Id)?.Folder ?? Settings.AgentFolders.FirstOrDefault();

    internal void UseFolder(AgentCardViewModel card, string folder)
    {
        _folders[card.Id] = folder;
        card.Refresh();
    }

    internal async Task BrowseFolderAsync(AgentCardViewModel card)
    {
        if (await Dialogs.PickFolderAsync() is { } folder)
        {
            UseFolder(card, folder);
        }
    }

    /// <summary>Launches <paramref name="card"/>'s agent in <paramref name="folder"/> (null: the folder the card shows,
    /// or a picked one when it has none). Starts the server first when it is off.</summary>
    public async Task LaunchAsync(AgentCardViewModel card, string? folder)
    {
        Error = null;
        Message = null;
        folder ??= FolderFor(card);
        if (folder is null || !Directory.Exists(folder))
        {
            folder = await Dialogs.PickFolderAsync();
            if (folder is null)
            {
                return;
            }
        }
        // The executable may have gone since detection.
        if (card.Detection.Executable is { } exe && !_env.FileExists(exe))
        {
            card.Detected(await _detect(card.Definition, CancellationToken.None));
            if (!card.IsInstalled)
            {
                Error = Loc.Format("Agents_NoLongerInstalled", card.Name);
                Sort();
                return;
            }
        }
        if (card.LaunchWarning is { } warning && !await Dialogs.ConfirmAsync(Loc.Format("Agents_LaunchWarningTitle", card.Name), warning, Loc.Get("Agents_LaunchAnyway")))
        {
            return;
        }
        if (await TellAsync() is not { } endpoint)
        {
            return;
        }
        if (!_server.IsRunning)
        {
            await _server.StartAsync();
            if (!_server.IsRunning)
            {
                Error = Loc.Format("Agents_ServerDidNotStart", _server.Error);
                return;
            }
        }
        AgentContext c = ContextFor(card, endpoint);
        if (card.Definition.Launch?.Invoke(c) is not { } plan)
        {
            Error = Loc.Format("Agents_NoLaunch", card.Name, card.Detection.Version);
            return;
        }
        // The executable detection found: it may be in a known folder that is not on the PATH.
        LaunchPlan run = card.Detection is { FoundAs: "command", Executable: { } exe2 } ? plan with { Command = exe2 } : plan;
        try
        {
            await _launcher.LaunchAsync(run, folder);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            if (await Dialogs.ConfirmAsync(Loc.Get("Agents_TerminalFailedTitle"), Loc.Format("Agents_TerminalFailed", e.Message, plan.CommandLine), Loc.Get("Agents_CopyCommand")))
            {
                _clipboard.SetText(plan.CommandLine);
            }
            return;
        }
        Promise(endpoint);
        _launches.RemoveAll(l => l.Id == card.Id);
        _launches.Add(new AgentLaunch(card.Id, card.Name, Clock.Now, endpoint.Window));
        Remember(card.Id, folder);
        Message = Loc.Format("Agents_Launched", card.Name, folder);
        RefreshStrip();
        Launched?.Invoke();
    }

    private void Remember(string id, string folder)
    {
        Settings.AgentFolders.RemoveAll(f => string.Equals(f, folder, StringComparison.OrdinalIgnoreCase));
        Settings.AgentFolders.Insert(0, folder);
        if (Settings.AgentFolders.Count > MaxRecentFolders)
        {
            Settings.AgentFolders.RemoveRange(MaxRecentFolders, Settings.AgentFolders.Count - MaxRecentFolders);
        }
        _folders.Remove(id); // the last folder says the same from now on
        Settings.LaunchedAgents.RemoveAll(l => l.Id == id);
        Settings.LaunchedAgents.Insert(0, new LaunchedAgent { Id = id, Folder = folder });
        _server.Shell.Save();
        foreach (AgentCardViewModel c in Cards)
        {
            c.Refresh();
        }
    }

    /// <summary>The tray's entries: agents launched from the window, up to <see cref="MaxTrayAgents"/>, with their
    /// last folder.</summary>
    public IReadOnlyList<(string Id, string Name, string Folder)> TrayAgents => [.. Settings.LaunchedAgents
        .Select(l => (l.Id, Name: AgentCatalog.Find(l.Id)?.Name, l.Folder))
        .Where(l => l.Name is not null && Cards.Any(c => c.Id == l.Id))
        .Take(MaxTrayAgents)
        .Select(l => (l.Id, l.Name!, l.Folder))];

    /// <summary>Launches an agent from the tray, in its last folder (detecting it first if the page never opened).</summary>
    public async Task LaunchFromTrayAsync(string id)
    {
        if (Cards.FirstOrDefault(c => c.Id == id) is not { } card)
        {
            return;
        }
        if (card.IsDetecting || !card.IsInstalled)
        {
            card.Detected(await _detect(card.Definition, CancellationToken.None));
        }
        if (Settings.LaunchedAgents.FirstOrDefault(l => l.Id == id) is { } last && Directory.Exists(last.Folder))
        {
            await LaunchAsync(card, last.Folder);
        }
    }

    // ---- Apply config and Revert ----

    public async Task ApplyAsync(AgentCardViewModel card)
    {
        Error = null;
        Message = null;
        if (await TellAsync() is not { } e)
        {
            return;
        }
        if (PatchFor(card, ContextFor(card, e)) is not { } patch)
        {
            await ShowSnippetAsync(card, e);
            return;
        }
        ConfigPreview preview = Store.PreviewApply(card.Id, card.Name, patch, e.Mask, e.HasKey);
        if (preview.CanApply && card.Definition.ApplyWarning is { } more)
        {
            preview = preview with { Warning = preview.Warning is { } w ? Loc.Format("Agents_TwoSentences", w, more) : more };
        }
        ConfigChoice choice = await Dialogs.ShowConfigPreviewAsync(preview);
        if (choice == ConfigChoice.Snippet)
        {
            await ShowSnippetAsync(card, e);
            return;
        }
        if (choice != ConfigChoice.Apply || !preview.CanApply)
        {
            return;
        }
        try
        {
            Store.Apply(preview, e);
            Promise(e);
            Message = card.IsDesktop ? Loc.Format("Agents_Connected", card.Name, preview.File) : Loc.Format("Agents_Applied", card.Name, preview.File);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            Error = ex.Message;
        }
        card.Refresh();
    }

    public async Task RevertAsync(AgentCardViewModel card)
    {
        Error = null;
        Message = null;
        AgentContext c = ContextFor(card); // a revert removes the entry whatever window it holds
        ConfigPatch? patch = card.Definition.Patch?.Invoke(c);
        if (patch is null || Store.PreviewRevert(card.Id, card.Name, patch, c.Endpoint.Mask) is not { } preview)
        {
            card.Refresh();
            return;
        }
        ConfigChoice choice = await Dialogs.ShowConfigPreviewAsync(preview);
        if (choice is not (ConfigChoice.Apply or ConfigChoice.RestoreBackup) || !preview.CanApply)
        {
            return;
        }
        try
        {
            Store.Revert(preview, restoreBackup: choice == ConfigChoice.RestoreBackup);
            Message = card.IsDesktop ? Loc.Format("Agents_Restored", card.Name, preview.File) : Loc.Format("Agents_Reverted", card.Name, preview.File);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            Error = ex.Message;
        }
        card.Refresh();
    }

    /// <summary>After a port or key change: the configurations written for the old values are out of date; offers
    /// Update all (one preview per file).</summary>
    public async Task OfferUpdateAllAsync()
    {
        RefreshCards();
        AgentCardViewModel[] stale = [.. AllCards.Where(c => c.Config == ConfigState.OutOfDate)];
        if (stale.Length == 0)
        {
            return;
        }
        string names = string.Join(Loc.Get("Agents_ListSeparator"), stale.Select(c => c.Name));
        if (await Dialogs.ConfirmAsync(Loc.Get("Agents_UpdateAllTitle"),
                stale.Length == 1 ? Loc.Format("Agents_UpdateAll_One", names) : Loc.Format("Agents_UpdateAll_Other", names),
                Loc.Get("Agents_UpdateAllButton")))
        {
            foreach (AgentCardViewModel card in stale)
            {
                await ApplyAsync(card);
            }
        }
    }

    /// <summary>Removes every recorded configuration without previews (Settings, before uninstalling); an entry the
    /// user edited is removed too. Returns what happened, in words.</summary>
    public async Task<string> RevertAllAsync()
    {
        await EnsureDetectedAsync();
        var done = new List<string>();
        var failed = new List<string>();
        foreach (AppliedConfig record in Store.Records)
        {
            AgentCardViewModel? card = AllCards.FirstOrDefault(c => c.Id == record.Agent);
            (card is not null && RevertNow(card) is null ? done : failed).Add(card?.Name ?? record.Agent);
        }
        RefreshCards();
        string separator = Loc.Get("Agents_ListSeparator");
        string removed = Loc.Format("Agents_RevertAll_Removed", string.Join(separator, done));
        string notRemoved = Loc.Format("Agents_RevertAll_NotRemoved", string.Join(separator, failed));
        return done.Count == 0 && failed.Count == 0 ? Loc.Get("Agents_RevertAll_None")
            : done.Count == 0 ? notRemoved
            : failed.Count == 0 ? removed
            : Loc.Format("Agents_TwoSentences", removed, notRemoved);
    }

    /// <summary>Removes <paramref name="card"/>'s recorded configuration without a preview; null when it is out, else
    /// why not.</summary>
    private string? RevertNow(AgentCardViewModel card)
    {
        AgentContext c = ContextFor(card);
        if (card.Definition.Patch?.Invoke(c) is not { } patch || Store.PreviewRevert(card.Id, card.Name, patch, c.Endpoint.Mask) is not { } preview)
        {
            return Loc.Get("Agents_Config_NothingToWrite");
        }
        if (!preview.CanApply)
        {
            return preview.Refusal;
        }
        try
        {
            Store.Revert(preview);
            return null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            return ex.Message;
        }
    }

    // ---- Desktop apps ----

    /// <summary>The desktop apps whose default model is this server now: they fail while it is off.</summary>
    private AgentCardViewModel[] ConnectedDesktops()
    {
        AgentCardViewModel[] desktops = [.. AllCards.Where(c => c.IsDesktop)];
        foreach (AgentCardViewModel card in desktops)
        {
            card.Refresh();
        }
        return [.. desktops.Where(c => c.Config != ConfigState.None)];
    }

    public bool HasConnectedDesktop => ConnectedDesktops().Length > 0;

    /// <summary>Before the server stops or the app quits: a connected desktop app would then have no model, so the
    /// user may restore it first. False: do not stop (cancelled, or a restore that did not work).</summary>
    public Task<bool> ConfirmServerStopAsync()
    {
        // Stop and Quit may both ask, from the window and the tray: one question, one answer.
        if (_confirmingStop is not { IsCompleted: false })
        {
            _confirmingStop = AskBeforeStopAsync();
        }
        return _confirmingStop;
    }

    private Task<bool>? _confirmingStop;

    private async Task<bool> AskBeforeStopAsync()
    {
        AgentCardViewModel[] connected = ConnectedDesktops();
        if (connected.Length == 0)
        {
            return true;
        }
        string names = string.Join(Loc.Get("Agents_ListSeparator"), connected.Select(c => c.Name));
        switch (await Dialogs.ChooseAsync(Loc.Format("Agents_StopConnectedTitle", names), Loc.Format("Agents_StopConnected", names),
            Loc.Get("Agents_StopRestore"), Loc.Get("Agents_StopKeep")))
        {
            case DialogAnswer.Secondary:
                return true;
            case DialogAnswer.Primary:
                foreach (AgentCardViewModel card in connected)
                {
                    if (card.Config == ConfigState.Modified)
                    {
                        await RevertAsync(card); // the user edited it: with the preview that shows what goes
                    }
                    else
                    {
                        Error = RevertNow(card);
                        card.Refresh();
                    }
                    if (card.Config != ConfigState.None)
                    {
                        if (Error is not null)
                        {
                            NavigateRequested?.Invoke(AppPage.Agents); // the page that shows why
                        }
                        return false;
                    }
                }
                return true;
            default:
                return false;
        }
    }

    /// <summary>Opens the desktop app, in the agent's folder when it takes one.</summary>
    internal void OpenDesktop(AgentCardViewModel card)
    {
        // Only a folder the card shows: without the command-line agent there is no folder button.
        string? folder = Cards.FirstOrDefault(c => c.Desktop == card) is { HasLaunch: true } agent ? agent.LaunchFolder : null;
        string? target = card.Definition.OpenLink is { } link && folder is not null && Directory.Exists(folder) ? link(folder) : card.Detection.Executable;
        if (target is not null)
        {
            Dialogs.OpenFile(target);
        }
    }

    /// <summary>Saves the configuration the program imports itself, then says how.</summary>
    internal async Task ExportAsync(AgentCardViewModel card)
    {
        Error = null;
        Message = null;
        if (card.Definition is not { Export: { } export, Snippet: { } snippet } || await TellAsync() is not { } e)
        {
            return;
        }
        AgentContext c = ContextFor(card, e);
        LaunchFile file = export(c);
        if (await Dialogs.PickSaveFileAsync(file.Path) is not { } path)
        {
            return;
        }
        try
        {
            AtomicFile.WriteAllText(path, file.Content);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Error = ex.Message;
            return;
        }
        Promise(e);
        await Dialogs.ShowTextAsync(Loc.Format("Agents_ExportTitle", card.Name), Loc.Format("Agents_ExportIntro", path, snippet(c).HowToSelect), file.Content);
    }

    // ---- Snippet and Details ----

    public async Task ShowSnippetAsync(AgentCardViewModel card, AgentEndpoint? endpoint = null)
    {
        if (card.Definition.Snippet is not { } build)
        {
            return;
        }
        Error = null;
        if ((endpoint ?? await TellAsync()) is not { } e)
        {
            return;
        }
        AgentSnippet s = build(ContextFor(card, e));
        Promise(e);
        await Dialogs.ShowTextAsync(Loc.Format("Agents_SnippetTitle", card.Name), Loc.Format("Agents_SnippetIntro", s.File, s.HowToSelect), s.Text);
    }

    /// <summary>The launch's command, variables and files with the window a launch would tell now (planned if
    /// needed, promised to nothing: Details hands nothing to an agent).</summary>
    public async Task ShowDetailsAsync(AgentCardViewModel card)
    {
        Error = null;
        int? context = _server.Shell.HasModel ? await _dashboard.ContextForAgentsAsync() : null;
        if (context is not { } n)
        {
            Error = WindowBlock ?? Loc.Get("Agents_NeedsModel");
            return;
        }
        AgentEndpoint e = EndpointFor(AgentWindow.For(n));
        string text = card.Definition.Launch?.Invoke(ContextFor(card, e)) is { } plan ? plan.Describe(e) : Loc.Get("Agents_DetailsNoLaunch");
        if (card.Detection.Executable is { } exe)
        {
            text = Loc.Format("Agents_DetailsFoundAt", exe, text);
        }
        await Dialogs.ShowTextAsync(Loc.Format("Agents_DetailsTitle", card.Name), Loc.Get("Agents_DetailsIntro"), text);
    }

    // ---- The strip's fixes ----

    [RelayCommand]
    private Task StartServerAsync() => _server.StartAsync();

    [RelayCommand]
    private Task ReloadForAgentsAsync() => _dashboard.ReloadForAgentsAsync();

    [RelayCommand]
    private void ChangeModel() => NavigateRequested?.Invoke(AppPage.Models);
}
