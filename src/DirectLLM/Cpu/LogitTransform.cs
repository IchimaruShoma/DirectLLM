using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>What a family does to its logits after the output projection, on the host whichever device projected them:
/// the scale (<see cref="ModelConfig.LogitScale"/>), then the soft cap (<see cref="ModelConfig.LogitSoftcap"/>). The
/// output heads apply it, so every reader of logits sees the transformed values.</summary>
internal static unsafe class LogitTransform
{
    /// <summary>x = cap · tanh(x · scale / cap) in place, or x · scale without a cap.</summary>
    public static void Apply(CpuThreadPool pool, ModelConfig c, Span<float> logits)
    {
        float scale = c.LogitScale, cap = c.LogitSoftcap;
        if (scale == 1f && cap == 0f)
        {
            return;
        }
        fixed (float* pinned = logits)
        {
            float* x = pinned;
            pool.For(logits.Length, (s, e) =>
            {
                if (cap == 0f)
                {
                    CpuOps.Scale(x + s, scale, e - s);
                    return;
                }
                float inverse = 1f / cap;
                for (int i = s; i < e; i++)
                {
                    x[i] = MathF.Tanh(x[i] * scale * inverse) * cap;
                }
            });
        }
    }
}
