"""Run reproducible slide-aligned scenarios and save explanatory figures."""

import argparse
from pathlib import Path
import numpy as np
from moe import SparseMoE


SLIDE_LOGITS = np.array([0.8, 3.4, -1.2, 0.3, -0.6, 2.9, -2.1, 0.1])


def run_demo(output_directory, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_directory.mkdir(parents=True, exist_ok=True)
    model = SparseMoE.create()
    diverse = np.stack([np.roll(SLIDE_LOGITS, shift) for shift in range(8)])
    repeated = np.tile(SLIDE_LOGITS, (8, 1))
    scenarios = [
        ("slide_example", SLIDE_LOGITS[None, :], 2, None),
        ("diverse_top1", diverse, 1, None),
        ("diverse_top2", diverse, 2, None),
        ("diverse_all_experts", diverse, 8, None),
        ("overflow", repeated, 2, 2),
    ]
    lines = ["Sparse Top-k MoE: inference-only proof of concept",
             f"8 experts, d=8, h=16; {model.parameter_count} float64 parameters",
             f"Parameter bytes: {model.parameter_count * 8} (unchanged when k changes)",
             "Fixed identity router and seeded, untrained two-layer ReLU experts."]
    for name, tokens, k, capacity in scenarios:
        result = model.forward(tokens, k, capacity)
        lines.extend([f"\n{name}: N={len(tokens)}, k={k}, capacity={capacity}",
                      f"Expert evaluations: {result.expert_evaluations}; all-expert baseline: {len(tokens)*8}",
                      f"Requested load: {result.requested_load.tolist()}",
                      f"Executed load:  {result.executed_load.tolist()}",
                      f"Dropped routes: {int(result.requested_load.sum()) - result.expert_evaluations}",
                      f"First token gate weights: {np.round(result.gates[0], 6).tolist()}",
                      f"First layer output: {np.round(result.outputs[0], 6).tolist()}"])
        if name == "overflow":
            lines.extend([f"Last layer output (fully dropped): {result.outputs[-1].tolist()}",
                          f"Last residual output x + MoE(x): {(tokens + result.outputs)[-1].tolist()}"])

        figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        heatmap = axes[0].imshow(result.gates, vmin=0, vmax=1, aspect="auto", cmap="Blues")
        axes[0].set(title="Selected gate weights (before capacity)", xlabel="Expert", ylabel="Token")
        figure.colorbar(heatmap, ax=axes[0])
        expert_positions = np.arange(8)
        axes[1].bar(expert_positions - .2, result.requested_load, .4, label="Requested")
        axes[1].bar(expert_positions + .2, result.executed_load, .4, label="Executed")
        if capacity is not None:
            axes[1].axhline(capacity, color="red", linestyle="--", label="Capacity")
        axes[1].set(title="Expert utilization", xlabel="Expert", ylabel="Token count")
        axes[1].legend()
        axes[2].bar(["Sparse execution", "All experts"], [result.expert_evaluations, len(tokens)*8])
        axes[2].set(title="Actual expert evaluation count", ylabel="Token–expert evaluations")
        for axis in axes[:2]:
            axis.set_xticks(expert_positions, expert_positions + 1)
        figure.suptitle(f"{name}: N={len(tokens)}, k={k}, capacity={capacity}")
        figure.savefig(output_directory / f"{name}.png", dpi=150)
        np.savez(output_directory / f"{name}.npz", tokens=tokens, logits=result.logits,
                 gates=result.gates, accepted=result.accepted, outputs=result.outputs,
                 residual_outputs=tokens + result.outputs,
                 requested_load=result.requested_load, executed_load=result.executed_load)
    report = "\n".join(lines) + "\n"
    (output_directory / "results.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Charts and numerical results saved to {output_directory.resolve()}")
    if show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Open scenario charts after execution.")
    parser.add_argument("--output", type=Path, default=Path("sample_output"))
    arguments = parser.parse_args()
    run_demo(arguments.output, arguments.show)
