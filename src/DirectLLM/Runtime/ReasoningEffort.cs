namespace DirectLLM.Runtime;

/// <summary>How much the model thinks before it answers. Qwen4 and Muse Glimmer have effort levels (Qwen4 no
/// medium: it is high there); Qwen3 and Qwen3.5 only think or not, so every level but <see cref="Off"/> means thinking on for
/// them. The chat template maps it to its options (<see cref="Tokenizer.IChatTemplate.Reasoning"/>).</summary>
public enum ReasoningEffort
{
    /// <summary>The model's default: thinking on (Qwen4 and Muse Glimmer 1.0: high, Muse Glimmer 1.5: xhigh).</summary>
    Default,
    Off,
    Low,
    High,
    XHigh,

    /// <summary>Between low and high.</summary>
    Medium,
}

internal static class ReasoningEfforts
{
    /// <summary>The names <see cref="Parse"/> accepts (the OpenAI and Qwen4 spellings).</summary>
    public static IReadOnlyList<string> Names { get; } = ["off", "low", "medium", "high", "xhigh"];

    /// <summary>Parses off, low, medium, high or xhigh (case-insensitive); throws <see cref="ArgumentException"/> otherwise.</summary>
    public static ReasoningEffort Parse(string name) => name.Trim().ToLowerInvariant() switch
    {
        "off" => ReasoningEffort.Off,
        "low" => ReasoningEffort.Low,
        "medium" => ReasoningEffort.Medium,
        "high" => ReasoningEffort.High,
        "xhigh" => ReasoningEffort.XHigh,
        _ => throw new ArgumentException($"Unexpected reasoning effort '{name}'. Supported efforts are off, low, medium, high and xhigh.", nameof(name)),
    };

    /// <summary>The template's name for the effort (<c>reasoning_effort</c>), null for <see cref="ReasoningEffort.Default"/>.</summary>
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
