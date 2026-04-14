"""
Four scatter plots summarising stream impact statistics averaged over
all available Galacticus tree runs.

  1. Stream length (x) vs age (y),          colour = N_enc
  2. r_peri (x)        vs age (y),          colour = N_enc
  3. Age (x)           vs eccentricity (y), colour = N_enc
  4. Stream length (x) vs N_enc (y, ±1σ),   colour = t_age

All 28 streams are labelled; plots are saved to figures/.

Run from the project root:
    python scripts/plot_impact_stats.py
"""

import glob
import os
import pickle

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

plt.style.use("streamhit.mplstyle")

# ── 1. Load tree files ────────────────────────────────────────────────────────
tree_files = sorted(
    glob.glob("stats/rates_galacticus_tree*.pkl"),
    key=lambda p: int(
        os.path.basename(p)
        .replace("rates_galacticus_tree", "")
        .replace(".pkl", "")
    ),
)

if not tree_files:
    raise FileNotFoundError(
        "No stats/rates_galacticus_tree*.pkl files found. "
        "Run scripts/fit_streams.py + scripts/calc_rates.py first."
    )

print(f"Found {len(tree_files)} tree files.")

# ── 2. Aggregate per-stream data across trees ─────────────────────────────────
# Orbital properties are fixed per stream; N_enc varies across trees.
# We average N_enc over trees and take orbital props from the first tree seen.

streams: dict[str, dict] = {}

for fp in tree_files:
    with open(fp, "rb") as f:
        data = pickle.load(f)
    for filename, entries in data.items():
        name = filename.replace(".pkl", "")
        e = entries[0]
        N = float(e["total_N"])
        if name not in streams:
            streams[name] = {
                "t_age": float(e["t_age"]),
                "r_peri": float(e["r_peri"]),
                "r_apo": float(e["r_apo"]),
                "length_kpc": float(e["observed_length_kpc"]),
                "N_enc_list": [],
            }
        streams[name]["N_enc_list"].append(N)

ABBREV = {"ATLAS-Aliqa Uma": "AAU"}
names = sorted(streams.keys())
labels = [ABBREV.get(n, n) for n in names]
ages       = np.array([streams[n]["t_age"]  for n in names])          # Myr (negative)
r_peri     = np.array([streams[n]["r_peri"] for n in names])          # kpc
r_apo      = np.array([streams[n]["r_apo"]  for n in names])          # kpc
lengths    = np.array([streams[n]["length_kpc"] for n in names])      # kpc
N_enc      = np.array([np.mean(streams[n]["N_enc_list"]) for n in names])
N_enc_std  = np.array([np.std(streams[n]["N_enc_list"], ddof=1) for n in names])
ecc        = (r_apo - r_peri) / (r_apo + r_peri)
age_gyr    = np.abs(ages) / 1000.0                                     # |Myr| → Gyr

print(f"Streams loaded: {len(names)}")

# ── 3. Plotting helpers ───────────────────────────────────────────────────────
CMAP     = "plasma"
LABEL_KW = dict(fontsize=10.5, ha="left", va="center",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])


def add_labels(ax, xs, ys, labels, x_offset_frac=0.015):
    """Offset labels slightly to the right of each point."""
    xlim = ax.get_xlim()
    dx   = (xlim[1] - xlim[0]) * x_offset_frac
    for x, y, lbl in zip(xs, ys, labels):
        ax.text(x + dx, y, lbl, **LABEL_KW)


def scatter_with_cbar(fig, ax, x, y, c, xlabel, ylabel, title):
    vmin, vmax = np.nanpercentile(c, [2, 98])
    sc = ax.scatter(x, y, c=c, cmap=CMAP, vmin=vmin, vmax=vmax,
                    s=40, zorder=3, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"$\langle N_{\rm enc} \rangle$", fontsize=15)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    #ax.set_title(title, fontsize=11)
    return sc


# ── 4. Plot 1: length vs age ──────────────────────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(8, 6))
scatter_with_cbar(
    fig1, ax1,
    lengths, age_gyr, N_enc,
    xlabel="Observed stream length (kpc)",
    ylabel="Age (Gyr)",
    title="Stream length vs. age",
)
add_labels(ax1, lengths, age_gyr, labels)
fig1.tight_layout()
fig1.savefig("figures/impact_length_vs_age.pdf")
print("Saved figures/impact_length_vs_age.pdf")

# ── 5. Plot 2: r_peri vs age ──────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 6))
scatter_with_cbar(
    fig2, ax2,
    r_peri, age_gyr, N_enc,
    xlabel=r"$r_{\rm peri}$ (kpc)",
    ylabel="Age (Gyr)",
    title=r"Pericenter distance vs. age",
)
add_labels(ax2, r_peri, age_gyr, labels)
fig2.tight_layout()
fig2.savefig("figures/impact_rperi_vs_age.pdf")
print("Saved figures/impact_rperi_vs_age.pdf")

# ── 6. Plot 3: age vs eccentricity ───────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(8, 6))
scatter_with_cbar(
    fig3, ax3,
    age_gyr, ecc, N_enc,
    xlabel="Age (Gyr)",
    ylabel="Eccentricity",
    title="Age vs. orbital eccentricity",
)
add_labels(ax3, age_gyr, ecc, labels)
fig3.tight_layout()
fig3.savefig("figures/impact_age_vs_eccentricity.pdf")
print("Saved figures/impact_age_vs_eccentricity.pdf")

# ── 7. Plot 4: length vs N_enc (with errorbars), colour = t_age ───────────────
fig4, ax4 = plt.subplots(figsize=(8, 6))

vmin_age, vmax_age = age_gyr.min(), age_gyr.max()
sc4 = ax4.scatter(lengths, N_enc, c=age_gyr, cmap="viridis",
                  vmin=vmin_age, vmax=vmax_age,
                  s=40, zorder=3, edgecolors="none")
ax4.errorbar(lengths, N_enc, yerr=N_enc_std,
             fmt="none", ecolor="gray", elinewidth=0.8,
             capsize=3, capthick=0.8, zorder=2, alpha=0.7)

cbar4 = fig4.colorbar(sc4, ax=ax4, pad=0.02)
cbar4.set_label("Age (Gyr)", fontsize=15)

ax4.set_xlabel("Observed stream length (kpc)", fontsize=15)
ax4.set_ylabel(r"$\langle N_{\rm enc} \rangle$", fontsize=15)
#ax4.set_title("Stream length vs. encounter rate", fontsize=11)

add_labels(ax4, lengths, N_enc, labels)

fig4.tight_layout()
fig4.savefig("figures/impact_length_vs_Nenc.pdf")
print("Saved figures/impact_length_vs_Nenc.pdf")
