using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.Hosting.Chat;

/// <summary>The tools of a request as the parser needs them: the schemas of each function's parameters, which say
/// whether a value written as bare text is a string or JSON.</summary>
public sealed class ToolSchemas
{
    /// <summary>Each function's parameters schema, the document its references point into.</summary>
    private readonly Dictionary<string, JsonNode?> _functions = new(StringComparer.Ordinal);

    public static ToolSchemas Empty { get; } = new([]);

    /// <param name="tools">OpenAI tool definitions (<c>{"type": "function", "function": {name, parameters}}</c>).</param>
    public ToolSchemas(IEnumerable<JsonNode> tools)
    {
        foreach (JsonNode tool in tools)
        {
            JsonNode? f = tool["function"] ?? tool;
            if (f?["name"] is JsonValue name && name.GetValueKind() == JsonValueKind.String)
            {
                _functions[name.GetValue<string>()] = f["parameters"];
            }
        }
    }

    /// <summary>True if an argument whose text reads as <paramref name="json"/> (null: JSON null) is a string all the same:
    /// the parameter may be a string (llama.cpp's <c>may_be_string</c>), and the value is not of another type that it
    /// may be as well (the null of a nullable string, the number of a string or integer).</summary>
    internal bool IsString(string function, string parameter, JsonNode? json)
    {
        if (!_functions.TryGetValue(function, out JsonNode? root) || (root as JsonObject)?["properties"] is not JsonObject properties ||
            properties[parameter] is not JsonObject schema || new Walk(root).MayBeString(schema) != true)
        {
            return false;
        }
        return json?.GetValueKind() == JsonValueKind.String || !new Walk(root).Allows(schema, json);
    }

    private static bool HasStringKeywords(JsonObject schema) =>
        schema.ContainsKey("pattern") || schema.ContainsKey("minLength") || schema.ContainsKey("maxLength");

    private static bool IsText(JsonNode? value) => value?.GetValueKind() == JsonValueKind.String;

    private static IEnumerable<string> Types(JsonNode type) =>
        (type is JsonArray several ? several.Where(IsText) : IsText(type) ? [type] : []).Select(t => t!.GetValue<string>());

    private static bool IsOfType(JsonNode? value, string type) => (value?.GetValueKind() ?? JsonValueKind.Null) switch
    {
        JsonValueKind.Null => type == "null",
        JsonValueKind.True or JsonValueKind.False => type == "boolean",
        JsonValueKind.Number => type == "number" || (type == "integer" && decimal.TryParse(value!.ToJsonString(),
            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out decimal n) && n == decimal.Truncate(n)),
        JsonValueKind.Array => type == "array",
        JsonValueKind.Object => type == "object",
        _ => false,
    };

    /// <summary>One question about a schema of the document <paramref name="root"/>.</summary>
    private sealed class Walk(JsonNode root)
    {
        /// <summary>Schemas still looked at before the rest counts as unknown: references may multiply without
        /// end.</summary>
        private int _left = 1000;

        /// <summary>The references being followed.</summary>
        private readonly HashSet<string> _open = [];

        /// <summary>Whether <paramref name="schema"/> takes a string; null if it says nothing about the type.</summary>
        public bool? MayBeString(JsonNode? schema)
        {
            if (schema is not JsonObject s || _left-- <= 0)
            {
                return null;
            }
            // Each keyword must allow a string, and one of them must ask for one.
            bool? result = null;
            void And(bool? next) => result = next is null ? result : result != false && next.Value;
            if (s["type"] is { } type)
            {
                And(Types(type).Contains("string"));
            }
            if (s.TryGetPropertyValue("const", out JsonNode? value))
            {
                And(IsText(value));
            }
            if (s["enum"] is JsonArray values)
            {
                And(values.Any(IsText));
            }
            if (s["$ref"] is { } reference)
            {
                // A reference that leads nowhere, or back to itself, is no string.
                string target = reference.ToJsonString();
                if (!_open.Add(target))
                {
                    return false;
                }
                And(MayBeString(Resolve(reference)) == true);
                _open.Remove(target);
            }
            foreach (string any in (string[])["anyOf", "oneOf"])
            {
                if (s[any] is JsonArray options)
                {
                    And(options.Any(o => MayBeString(o) == true));
                }
            }
            foreach (JsonNode? part in s["allOf"] as JsonArray ?? [])
            {
                And(MayBeString(part));
            }
            // Without a type, the keywords of strings speak for one.
            return result ?? (HasStringKeywords(s) ? true : null);
        }

        /// <summary>Whether <paramref name="value"/>, which is no string, may be what <paramref name="schema"/> asks for: by its
        /// type and listed values, not by its size or contents.</summary>
        public bool Allows(JsonNode? schema, JsonNode? value)
        {
            if (schema is not JsonObject s || _left-- <= 0)
            {
                return true;
            }
            return (s["type"] is not { } type ? !HasStringKeywords(s) : Types(type).Any(t => IsOfType(value, t))) &&
                   (!s.TryGetPropertyValue("const", out JsonNode? only) || JsonNode.DeepEquals(only, value)) &&
                   (s["enum"] is not JsonArray values || values.Any(v => JsonNode.DeepEquals(v, value))) &&
                   (s["$ref"] is not { } reference || Allows(Resolve(reference), value)) &&
                   (s["anyOf"] is not JsonArray any || any.Any(o => Allows(o, value))) &&
                   (s["oneOf"] is not JsonArray one || one.Any(o => Allows(o, value))) &&
                   (s["allOf"] is not JsonArray all || all.All(o => Allows(o, value)));
        }

        /// <summary>The schema a <c>#/...</c> pointer names in <paramref name="root"/>, or null.</summary>
        private JsonNode? Resolve(JsonNode reference)
        {
            if (!IsText(reference) || reference.GetValue<string>() is not ['#', .. string path])
            {
                return null;
            }
            JsonNode? at = root;
            foreach (string part in path.Split('/').Skip(1))
            {
                string key = Uri.UnescapeDataString(part).Replace("~1", "/", StringComparison.Ordinal).Replace("~0", "~", StringComparison.Ordinal);
                at = at switch
                {
                    JsonObject o => o[key],
                    JsonArray a => int.TryParse(key, out int i) && i >= 0 && i < a.Count ? a[i] : null,
                    _ => null,
                };
            }
            return at;
        }
    }
}
