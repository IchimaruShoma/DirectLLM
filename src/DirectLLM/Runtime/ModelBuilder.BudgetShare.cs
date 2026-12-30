using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Runtime;

// ModelBuilder: the check behind a larger share of the DXGI budget (debug key vram-budget-share).
internal static partial class ModelBuilder
{
    /// <summary>High-priority bytes a load may find in system memory before its share of the budget counts as too
    /// large.</summary>
    internal const ulong DemotedAtLoadBytes = 32UL << 20;

    /// <summary>After the uploads: throws (<see cref="OutOfVideoMemoryException.Demoted"/>) when Windows put weights or
    /// scratch of this load in system memory and the plan at <see cref="PlacementSolver.BudgetFraction"/> would take
    /// less, for <see cref="CreateGpu"/> to plan once more with that share. A session's KV cache comes later and is not
    /// covered: what does not fit the budget is refused (<see cref="GpuBackend.CheckKvBudget"/>).</summary>
    internal static void CheckPlacedInVram(PlanReport report, Options options, MemorySnapshot loaded)
    {
        HardwareInfo hw = report.Hardware;
        if (hw.EffectiveBudgetShare <= PlacementSolver.BudgetFraction)
        {
            return;
        }
        if (loaded.KmtDemotedCritical is not { } now)
        {
            options.Log?.Invoke($"GPU: the plan may fill {hw.EffectiveBudgetShare * 100:F0}% of the VRAM budget, and whether " +
                                "Windows moved part of the model to system memory could not be read");
            return;
        }
        ulong before = hw.DemotedCritical ?? 0;
        if (now < before + DemotedAtLoadBytes)
        {
            return;
        }
        // With another bound in charge, or room to spare, the smaller share plans the same and a reload gains nothing.
        HardwareInfo smaller = hw with { BudgetShare = PlacementSolver.BudgetFraction };
        if (PlanGpu(report.Inventory, options, _ => smaller).Plan.TotalBytes < report.Plan.TotalBytes)
        {
            throw new OutOfVideoMemoryException($"Windows placed {(now - before) >> 20} MiB of the model in system memory")
            {
                Demoted = true,
            };
        }
    }

    private static (Options Options, string What) SmallerBudgetShare(Options options) =>
        (options with { Debug = options.Debug with { VramBudgetShare = PlacementSolver.BudgetFraction } },
            $"{PlacementSolver.BudgetFraction * 100:F0}% of the VRAM budget");
}
