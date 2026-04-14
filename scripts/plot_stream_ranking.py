"""
Plot ranked horizontal bar charts of most-perturbed streams with
errorbars computed across the Galacticus tree runs.

Generates one PDF per mass bin:
  - 10^6 – 10^9 M_sun  (all)
  - 10^6 – 10^7 M_sun
  - 10^7 – 10^8 M_sun
  - 10^8 – 10^9 M_sun

Run from the project root:
    python scripts/plot_stream_ranking.py
"""

import pickle
import glob
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.style.use("streamhit.mplstyle")

# ── Mass bins to plot ────────────────────────────────────────────────────────
# Each entry: (key_or_index, xlabel, output_suffix)
#   key_or_index = "total_N"  → use total_N field
#                = int        → use decades[int]
MASS_BINS = [
    ("total_N", r"$\langle N_{\rm enc} \rangle$ $(10^6 \!-\! 10^9\,M_\odot)$",
     "stream_ranking_galacticus_6_9"),
    (0,         r"$\langle N_{\rm enc} \rangle$ $(10^6 \!-\! 10^7\,M_\odot)$",
     "stream_ranking_galacticus_6_7"),
    (1,         r"$\langle N_{\rm enc} \rangle$ $(10^7 \!-\! 10^8\,M_\odot)$",
     "stream_ranking_galacticus_7_8"),
    (2,         r"$\langle N_{\rm enc} \rangle$ $(10^8 \!-\! 10^9\,M_\odot)$",
     "stream_ranking_galacticus_8_9"),
]

# ── Load all tree results ───────────────────────────────────────────────────
tree_files = sorted(glob.glob("stats/rates_galacticus_tree*.pkl"),
                    key=lambda p: int(os.path.basename(p)
                                       .replace("rates_galacticus_tree", "")
                                       .replace(".pkl", "")))

if not tree_files:
    raise FileNotFoundError(
        "No stats/rates_galacticus_tree*.pkl files found. "
        "Run scripts/run_all_trees.sh first."
    )

print(f"Found {len(tree_files)} tree files.")

# Load raw data once: raw[stream_name] = {key_or_index: [N_tree1, N_tree2, ...]}
raw: dict[str, dict] = {}

for fp in tree_files:
    with open(fp, "rb") as f:
        data = pickle.load(f)
    for filename, entries in data.items():
        name = filename.replace(".pkl", "")
        entry = entries[0]
        if name not in raw:
            raw[name] = {"total_N": [], 0: [], 1: [], 2: []}
        raw[name]["total_N"].append(float(entry["total_N"]))
        for idx in range(3):
            raw[name][idx].append(float(entry["decades"][idx]))

# ── Helper: compute Poisson stats and make one ranked bar chart ─────────────
N_SIM = 1000
rng   = np.random.default_rng(42)

color_main = "#2C3E7A"
color_err  = "#C0392B"

os.makedirs("figures", exist_ok=True)

for key, xlabel, out_stem in MASS_BINS:
    # Gather per-stream lambda lists for this bin
    names_list = list(raw.keys())
    means = np.empty(len(names_list))
    stds  = np.empty(len(names_list))

    for i, name in enumerate(names_list):
        lambdas = np.array(raw[name][key])
        samples = rng.poisson(lambdas[:, None], size=(len(lambdas), N_SIM)).ravel()
        means[i] = samples.mean()
        stds[i]  = samples.std(ddof=1)

    # Rank by mean (highest first)
    order = np.argsort(means)[::-1]
    names = np.array(names_list)[order]
    means = means[order]
    stds  = stds[order]

    n_streams  = len(names)
    fig_height = max(4.0, 0.32 * n_streams)
    fig, ax    = plt.subplots(figsize=(6.5, fig_height))

    y = np.arange(n_streams)
    ax.barh(y, means, height=0.6, color=color_main, alpha=0.85, zorder=2)
    ax.errorbar(means, y,
                xerr=stds, fmt="none",
                ecolor=color_err, elinewidth=1.1, capsize=3.0, capthick=1.0,
                zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.set_xlim(left=0)

    out_path = f"figures/{out_stem}.pdf"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}  ({n_streams} streams)")

    csv_path = f"figures/{out_stem}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stream", "mean_N_enc", "std_N_enc"])
        for name, mean, std in zip(names, means, stds):
            writer.writerow([name, f"{mean:.4f}", f"{std:.4f}"])
    print(f"Saved {csv_path}")
