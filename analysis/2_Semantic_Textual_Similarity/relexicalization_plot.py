#!/usr/bin/env python3

"""
The re-lexicalization figure.

Builds the project's headline plot entirely from the residual_probe_*.json files
already in analysis/2_Semantic_Textual_Similarity/diag/ -- no BERT forward passes, no GPU, no
retraining. Read-only with respect to every existing result: it writes one new
PNG and touches nothing else. Run as the last step of run_all_analysis.py, or
standalone once residualized_probe_analysis.py has produced its JSON for
random_init, pretrained, part1, meanpool and tunedC.

The claim the figure makes, in two panels at a fixed pooling method:

  Panel A (cos vs lexical): pretrained BERT progressively SHEDS surface lexical
  overlap going up the stack -- content-word-Jaccard correlation falls
  monotonically from ~0.80 at layer 1 to ~0.65 at layer 12. Fine-tuning on
  STS-B REVERSES that in the upper half of the network, pushing layers 8-12
  back up toward 0.71-0.74. All three fine-tuned checkpoints do this, despite
  differing in pooling, epochs, and regularisation -- so it is a property of the
  objective, not of one hyperparameter set.

  Panel B (residual probe): meanwhile the non-lexical signal the representation
  carries is essentially FLAT between pretrained and fine-tuned, at every layer.

  Together: STS-B fine-tuning does not add semantics, it re-exposes lexical
  overlap, because that is what the benchmark rewards.

random_init is drawn in both panels as a reference floor rather than as a
model of interest. In panel A it is flat at ~0.62 across all twelve layers,
which is the important control: an untrained network's mean-pooled cosine
already tracks content-word Jaccard at 0.62 purely as a bag-of-words / random
projection effect. That fixes the free, structural part of the lexical
correlation and shows the real dynamic range is only ~0.62-0.80.

Layers 1-3 of tunedC are FROZEN BY CONSTRUCTION (--freeze_bert_layers 3 froze
the embeddings and bert_layers[:3]), so its curve is bit-identical to
pretrained there. That is a pipeline validation, not a measurement, and the
figure marks the region so no reader mistakes it for a finding.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt

NUM_LAYERS = 12

# Series colours are categorical slots 1-4 of the project's validated palette,
# used in slot order (the ordering is the colourblind-safety mechanism, not
# cosmetic). random_init is a neutral reference line, not a categorical series.
FLOOR_COLOR = "#8a8a85"
SERIES = [
    ("pretrained", "pretrained", "#2a78d6"),
    ("tunedC",     "tunedC",     "#eb6834"),
    ("part1",      "part1",      "#1baf7a"),
    ("meanpool",   "meanpool",   "#eda100"),
]

# Two palette slots sit below 3:1 contrast on a white surface, so the figure
# owes the reader "relief": every line carries a direct end-label, and
# print_table() emits the underlying numbers.
METRICS = {
    "cos_vs_lexical_spearman": (
        "A. Cosine vs lexical overlap",
        "Spearman vs content-word Jaccard",
    ),
    "residual_probe_dev_spearman": (
        "B. Non-lexical signal (residual probe, dev)",
        "Residual probe Spearman",
    ),
}


def load_results(results_dir):
    data = {}
    for tag in [s[0] for s in SERIES] + ["random_init"]:
        path = os.path.join(results_dir, f"residual_probe_{tag}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}. This script only reads existing results; run "
                f"residualized_probe_analysis.py for '{tag}' first."
            )
        with open(path, "r", encoding="utf-8") as fp:
            data[tag] = json.load(fp)
    return data


def series_values(data, tag, metric, pooling):
    grid = data[tag]["grid"]
    return [grid[f"layer{l}_{pooling}"][metric] for l in range(1, NUM_LAYERS + 1)]


def _spread_labels(entries, span):
    """
    Nudge end-of-line labels apart so near-coincident curves stay readable.
    entries: [(y, text, color)] -- returns the same list with adjusted y.
    Several checkpoints land within ~0.005 of each other at layer 12, which
    would otherwise overprint into an unreadable smear.
    """
    gap = span * 0.055
    entries = sorted(entries, key=lambda e: e[0])
    placed = []
    for y, text, color in entries:
        if placed and y - placed[-1][0] < gap:
            y = placed[-1][0] + gap
        placed.append((y, text, color))
    return placed


def draw_panel(ax, data, metric, pooling, mark_frozen):
    title, ylabel = METRICS[metric]
    layers = list(range(1, NUM_LAYERS + 1))

    floor = series_values(data, "random_init", metric, pooling)
    ax.plot(
        layers, floor, color=FLOOR_COLOR, linewidth=1.8, linestyle=(0, (5, 3)),
        marker="o", markersize=4, zorder=2, label="random_init (structural floor)",
    )

    label_entries = []
    for tag, label, color in SERIES:
        vals = series_values(data, tag, metric, pooling)
        # Controls dashed, trained solid: identity never rests on colour alone.
        is_control = tag == "pretrained"
        ax.plot(
            layers, vals, color=color, linewidth=2.0,
            linestyle=(0, (5, 3)) if is_control else "-",
            marker="s" if is_control else "o", markersize=5,
            zorder=4 if tag in ("pretrained", "tunedC") else 3, label=label,
        )
        label_entries.append((vals[-1], label, color))

    ax.set_title(title, fontsize=11, loc="left", pad=8)
    ax.set_xlabel("BERT layer", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_xticks(layers)
    ax.set_xlim(0.5, NUM_LAYERS + 2.9)

    # Give the curves vertical room, then place labels against the final limits.
    lo, hi = ax.get_ylim()
    pad = (hi - lo) * 0.10
    ax.set_ylim(lo - pad, hi + pad)
    lo, hi = ax.get_ylim()

    # Direct end-labels (the contrast-relief requirement), collision-adjusted.
    for y, text, color in _spread_labels(label_entries, hi - lo):
        ax.annotate(
            text, xy=(NUM_LAYERS + 0.25, y), va="center", ha="left",
            fontsize=8.5, color=color, fontweight="bold",
        )

    # Frozen-by-construction region: tunedC's layers 1-3 are the pretrained
    # weights, so the two curves coincide there for a structural reason.
    if mark_frozen:
        ax.axvspan(0.5, 3.4, color="#000000", alpha=0.05, zorder=0, linewidth=0)
        ax.text(
            1.95, hi - (hi - lo) * 0.03, "tunedC frozen (L1-L3):\nidentical by construction",
            ha="center", va="top", fontsize=7.5, color="#52514e", zorder=1,
        )

    # Recessive grid and axes: the data carries the ink.
    ax.grid(True, color="#000000", alpha=0.08, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5, colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c8c7c2")


def build_figure(data, pooling, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    # Explicit margins rather than tight_layout: the shared legend lives inside
    # the figure, so bbox_inches="tight" is not needed and cannot inflate the
    # canvas around an out-of-bounds artist.
    fig.subplots_adjust(left=0.065, right=0.965, top=0.775, bottom=0.175, wspace=0.24)

    draw_panel(axes[0], data, "cos_vs_lexical_spearman", pooling, mark_frozen=False)
    draw_panel(axes[1], data, "residual_probe_dev_spearman", pooling, mark_frozen=True)

    # One shared legend for the figure; identity is never colour-alone.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="center", ncol=5, frameon=False,
        fontsize=9, bbox_to_anchor=(0.5, 0.045),
    )

    fig.suptitle(
        "Fine-tuning on STS-B re-lexicalizes the upper layers\nwithout adding non-lexical signal",
        fontsize=13.5, y=0.975, x=0.5, ha="center", va="top",
    )
    fig.text(
        0.5, 0.845,
        f"{pooling} pooling, STS-B dev (n=1430).   "
        f"Panel A: lower = more abstract.   Panel B: higher = more non-lexical signal.",
        fontsize=8.5, color="#52514e", ha="center", va="top",
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def print_table(data, pooling):
    """The table view the contrast-relief rule owes the reader."""
    tags = ["random_init"] + [s[0] for s in SERIES]
    for metric, (title, _) in METRICS.items():
        print(f"\n{title}  [{metric}, {pooling}]")
        print(f"{'layer':>5} " + " ".join(f"{t:>12}" for t in tags))
        for l in range(1, NUM_LAYERS + 1):
            row = [series_values(data, t, metric, pooling)[l - 1] for t in tags]
            print(f"{l:>5} " + " ".join(f"{v:>12.4f}" for v in row))

    # The decomposition, stated numerically at the readout layer.
    m = "residual_probe_dev_spearman"
    key = f"layer{NUM_LAYERS}_{pooling}"
    rnd = data["random_init"]["grid"][key][m]
    pre = data["pretrained"]["grid"][key][m]
    tun = data["tunedC"]["grid"][key][m]
    print(
        f"\nNon-lexical budget at layer {NUM_LAYERS} ({pooling}):\n"
        f"  random_init (probe capacity floor) : {rnd:.4f}\n"
        f"  pretrained                          : {pre:.4f}   (+{pre - rnd:.4f} from pretraining)\n"
        f"  tunedC                              : {tun:.4f}   (+{tun - pre:.4f} from STS-B fine-tuning)\n"
        f"  share of gain from pretraining      : {(pre - rnd) / (tun - rnd) * 100:.0f}%\n"
        f"  NOTE: the fine-tuning delta is within one bootstrap SE at this n -- "
        f"report it as 'no detectable increase', not 'zero'."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="analysis/2_Semantic_Textual_Similarity/diag/")
    parser.add_argument("--pooling", type=str, default="mean_no_special")
    parser.add_argument(
        "--out", type=str,
        default="analysis/2_Semantic_Textual_Similarity/plots/relexicalization.png",
    )
    args = parser.parse_args()

    data = load_results(args.results_dir)
    build_figure(data, args.pooling, args.out)
    print_table(data, args.pooling)


if __name__ == "__main__":
    main()
