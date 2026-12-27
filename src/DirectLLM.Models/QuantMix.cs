using DirectLLM.Gguf;

namespace DirectLLM.Models;

/// <summary>The part of a model's weights stored as <paramref name="Type"/> (a ggml type name, <c>Q4_K</c>).</summary>
public sealed record QuantShare(string Type, double Share);

/// <summary>What a model file holds, from its tensor table: the types by weight count, largest share first, and the
/// average width. The average is of the tensor data, so metadata and padding do not count.</summary>
public sealed record QuantMix(IReadOnlyList<QuantShare> Shares, double BitsPerWeight)
{
    /// <summary>The mix of <paramref name="file"/> (every shard; a header is enough), or null without tensors.</summary>
    internal static QuantMix? Of(GgufFile file)
    {
        double weights = file.Tensors.Sum(t => (double)t.ElementCount);
        return weights == 0 ? null : new QuantMix(
            file.Tensors.GroupBy(t => t.Type)
                .Select(g => new QuantShare(g.Key.ToString(), g.Sum(t => (double)t.ElementCount) / weights))
                .OrderByDescending(s => s.Share).ToArray(),
            file.Tensors.Sum(t => (double)t.ByteSize) * 8 / weights);
    }
}
