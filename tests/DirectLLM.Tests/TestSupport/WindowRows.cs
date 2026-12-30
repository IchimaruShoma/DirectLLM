using DirectLLM.Model;

namespace DirectLLM.TestSupport;

/// <summary>While it lives, the KV caches created in this async flow keep <c>reserve</c> tokens behind a sliding
/// window and <c>gap</c> rows of room (<see cref="KvWindow.ForTest"/>), so that a small model drops rows; null:
/// the defaults, which keep every row of a short context.</summary>
internal sealed class WindowRows : IDisposable
{
    public WindowRows(int? reserve, int gap) => KvWindow.ForTest.Value = reserve is { } r ? (r, gap) : null;

    public void Dispose() => KvWindow.ForTest.Value = null;
}
