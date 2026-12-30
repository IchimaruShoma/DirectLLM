using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>A tool call event while streaming: the first event of a call has its <see cref="Id"/> and <see cref="Name"/>
/// (and empty arguments), later ones append <see cref="Arguments"/> (JSON text) to it.</summary>
public sealed record ToolCallDelta(int Index, string? Id, string? Name, string Arguments);

/// <summary>A finished tool call: <see cref="Arguments"/> is a JSON object's text.</summary>
public sealed record ParsedToolCall(string Id, string Name, string Arguments);

/// <summary>Splits the content of a reply into answer text and tool calls, incrementally (<see cref="Push"/> any
/// pieces); a class per <see cref="ToolCallSyntax"/> (<see cref="For"/>) reads the markup. Text that might start a call is
/// held back until resolved. A call written parameter by parameter is announced as soon as its name is complete, and its
/// arguments grow one parameter at a time; their values are typed like llama.cpp's parser: JSON if they parse as JSON and
/// the parameter's schema does not ask for a string (<see cref="ToolSchemas"/>), else a string. Malformed calls are not
/// lost: a call whose start cannot be parsed comes out as answer text, and a call cut off after its start is closed with
/// the arguments seen so far (<see cref="Truncated"/>).</summary>
public abstract class ToolCallParser
{
    private protected static readonly JsonSerializerOptions Compact = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private readonly ToolSchemas _schemas;
    private readonly bool _parallel;
    private readonly Func<string> _newId;
    private readonly List<ParsedToolCall> _calls = [];
    private OpenCall? _open;

    /// <summary>The call being written parameter by parameter.</summary>
    private sealed record OpenCall(string Id, string Name)
    {
        public StringBuilder Arguments { get; } = new();
    }

    private protected ToolCallParser(ToolSchemas? schemas, bool parallel, Func<string>? newId)
    {
        _schemas = schemas ?? ToolSchemas.Empty;
        _parallel = parallel;
        _newId = newId ?? NewCallId;
    }

    /// <summary>The parser of <paramref name="syntax"/>.</summary>
    /// <param name="parallel">False: the reply ends after its first call (<see cref="Done"/>).</param>
    /// <param name="newId">Call ids; default "call_" and 24 random characters.</param>
    internal static ToolCallParser For(ToolCallSyntax syntax, ToolSchemas? schemas = null, bool parallel = true, Func<string>? newId = null) => syntax switch
    {
        ToolCallSyntax.Json => new JsonCallParser(schemas, parallel, newId),
        ToolCallSyntax.Xml => new XmlCallParser(schemas, parallel, newId),
        ToolCallSyntax.BareJson => new BareJsonCallParser(schemas, parallel, newId),
        ToolCallSyntax.Atem => new AtemCallParser(schemas, parallel, newId),
        _ => throw new NotSupportedException($"No parser for {syntax} calls"),
    };

    /// <summary>The finished calls so far.</summary>
    public IReadOnlyList<ParsedToolCall> Calls => _calls;

    /// <summary>True when a call was cut off by the end of the stream (it was closed with the arguments seen).</summary>
    public bool Truncated { get; private protected set; }

    /// <summary>True once nothing more is wanted: a call finished and parallel calls are off.</summary>
    public bool Done => !_parallel && _calls.Count > 0;

    /// <summary>The text not resolved yet.</summary>
    private protected StringBuilder Pending { get; } = new();

    /// <summary>A call was the last thing read (of the message, where calls are messages to tools).</summary>
    private protected bool AfterCall { get; set; }

    /// <summary>A call is open (<see cref="BeginCall"/>).</summary>
    private protected bool InCall => _open is not null;

    public static string NewCallId()
    {
        const string Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        return "call_" + RandomNumberGenerator.GetString(Alphabet, 24);
    }

    /// <summary>Adds content text and returns the deltas that can be emitted now (answer text and tool call events).</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (text.Length == 0 || Done)
        {
            return output;
        }
        Pending.Append(text);
        Process(output, final: false);
        return output;
    }

    /// <summary>Resolves held-back text at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        if (!Done)
        {
            Process(output, final: true);
        }
        Pending.Clear();
        return output;
    }

    /// <summary>Ends a message to a tool and returns what it held back. <paramref name="cut"/>: the reply broke off here,
    /// so an open call is truncated. The next <see cref="Push"/> starts another message.</summary>
    internal virtual List<TextDelta> EndBody(bool cut) => throw new NotSupportedException($"{GetType().Name} reads no messages to tools");

    /// <summary>Resolves what it can of <see cref="Pending"/>, all of it when <paramref name="final"/>.</summary>
    private protected abstract void Process(List<TextDelta> output, bool final);

    /// <summary>Answer text; after a call, whitespace is dropped (the templates allow no text after the calls, but
    /// any that comes is kept).</summary>
    private protected void EmitText(List<TextDelta> output, string text)
    {
        if (AfterCall)
        {
            text = text.TrimStart();
            if (text.Length == 0)
            {
                return;
            }
            AfterCall = false;
        }
        if (text.Length == 0)
        {
            return;
        }
        if (output.Count > 0 && output[^1].ToolCall is null && !output[^1].IsReasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + text };
        }
        else
        {
            output.Add(new TextDelta(false, text));
        }
    }

    /// <summary>Adds a call read whole.</summary>
    private protected void AddCall(List<TextDelta> output, string name, string arguments)
    {
        BeginCall(output, name);
        Append(output, arguments);
        EndCall();
    }

    /// <summary>Starts a call that is written parameter by parameter.</summary>
    private protected void BeginCall(List<TextDelta> output, string name)
    {
        _open = new OpenCall(_newId(), name);
        output.Add(new TextDelta(false, "", new ToolCallDelta(_calls.Count, _open.Id, name, "")));
    }

    private protected void AddParameter(List<TextDelta> output, string key, string value) =>
        Append(output, (_open!.Arguments.Length == 0 ? "{" : ", ") + JsonString(key) + ": " + JsonValueOf(key, value));

    private protected void CloseCall(List<TextDelta> output, bool truncated)
    {
        Append(output, _open!.Arguments.Length == 0 ? "{}" : "}");
        EndCall();
        Truncated |= truncated;
    }

    private void Append(List<TextDelta> output, string arguments)
    {
        _open!.Arguments.Append(arguments);
        output.Add(new TextDelta(false, "", new ToolCallDelta(_calls.Count, null, null, arguments)));
    }

    private void EndCall()
    {
        _calls.Add(new ParsedToolCall(_open!.Id, _open.Name, _open.Arguments.ToString()));
        _open = null;
        AfterCall = true;
    }

    private static string JsonString(string s) => JsonSerializer.Serialize(s, Compact);

    /// <summary>The text of an argument as JSON, typed by the parameter's schema.</summary>
    private string JsonValueOf(string key, string value)
    {
        JsonNode? node = null;
        bool isJson = !string.IsNullOrWhiteSpace(value);
        try
        {
            node = isJson ? JsonNode.Parse(value.Trim()) : null;
        }
        catch (JsonException)
        {
            isJson = false;
        }
        return !isJson || _schemas.IsString(_open!.Name, key, node) ? JsonString(value) : node?.ToJsonString(Compact) ?? "null";
    }
}
