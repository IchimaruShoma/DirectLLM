namespace DirectLLM.Runtime;

/// <summary>How much the model thinks before it answers, in order. A chat template takes some of the levels
/// (<see cref="Tokenizer.IChatTemplate.Efforts"/>): a level it lacks is its next higher one, and for one that only
/// thinks or not every level but <see cref="Off"/> means thinking on.</summary>
public enum ReasoningEffort
{
    /// <summary>The model's default: thinking on (Qwen4 and Muse Glimmer 1.0: high, Muse Glimmer 1.5: xhigh).</summary>
    Default,
    Off,
    Low,
    Medium,
    High,
    XHigh,
}

internal static class ReasoningEfforts
{
    /// <summary>The names of the efforts (<see cref="Name"/>), in order.</summary>
    public static IReadOnlyList<string> Names { get; } = ["off", "low", "medium", "high", "xhigh"];

    /// <summary>Reads one of <see cref="Names"/> or OpenAI's <c>none</c> (off) and <c>minimal</c> (low), in any case.</summary>
    public static bool TryParse(string name, out ReasoningEffort effort)
    {
        effort = name.Trim().ToLowerInvariant() switch
        {
            "off" or "none" => ReasoningEffort.Off,
            "low" or "minimal" => ReasoningEffort.Low,
            "medium" => ReasoningEffort.Medium,
            "high" => ReasoningEffort.High,
            "xhigh" => ReasoningEffort.XHigh,
            _ => ReasoningEffort.Default,
        };
        return effort != ReasoningEffort.Default;
    }

    /// <summary>The effort's name as the templates write it, null for <see cref="ReasoningEffort.Default"/>.</summary>
    public static string? Name(this ReasoningEffort effort) => effort switch
    {
        ReasoningEffort.Off => "off",
        ReasoningEffort.Low => "low",
        ReasoningEffort.Medium => "medium",
        ReasoningEffort.High => "high",
        ReasoningEffort.XHigh => "xhigh",
        _ => null,
    };

    /// <summary>Whether the model thinks at this effort.</summary>
    public static bool Thinks(this ReasoningEffort effort) => effort != ReasoningEffort.Off;
}
