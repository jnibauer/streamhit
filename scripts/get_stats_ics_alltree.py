"""
Encounter-rate calculator using ICs directly from ics_withlmc.csv.

Skips the orbit-pickle loading and stream-fitting passes entirely.
For each stream, uses x/y/z/vx/vy/vz/age_gyr/m_prog from the CSV
to generate a stream and compute rates across all Galacticus trees.

Example usage (from project root):
    python scripts/get_stats_ics_alltree.py
    python scripts/get_stats_ics_alltree.py \\
        --interp_glob "data/galacticus_interp_tree*.npy" \\
        --output_prefix rates_galacticus_tree
"""

import argparse
import glob
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Force CPU backend: Metal (macOS GPU) does not support float64.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import astropy.units as u
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from astropy import table

jax.config.update("jax_enable_x64", True)

import streamsculptor as ssc
from subhalostatistics_v2 import RateCalculator

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Compute encounter rates for all Galacticus trees using ICs "
                "directly from ics_withlmc.csv (no stream fitting required)."
)
parser.add_argument(
    "--ics_path", type=str, default="data/ics_withlmc.csv",
    help="Path to the ICs CSV file (default: 'data/ics_withlmc.csv')",
)
parser.add_argument(
    "--interp_glob", type=str,
    default="data/galacticus_interp_tree*.npy",
    help="Glob pattern for per-tree interpolator files "
         "(default: 'data/galacticus_interp_tree*.npy')",
)
parser.add_argument(
    "--output_prefix", type=str, default="rates_galacticus_tree",
    help="Prefix for output pickle files; tree index is appended "
         "(default: 'rates_galacticus_tree')",
)
parser.add_argument(
    "--output_dir", type=str, default="stats",
    help="Directory to save result pickles (default: 'stats')",
)
parser.add_argument(
    "--figure_dir", type=str, default="figures",
    help="Directory to save stream plots (default: 'figures')",
)
parser.add_argument(
    "--m_hm", type=float, default=0.0,
    help="Half-mode mass for WDM suppression (default: 0.0 for CDM)",
)
parser.add_argument(
    "--b_max_fac", type=float, default=5.0,
    help="Impact parameter factor (default: 5.0)",
)
parser.add_argument(
    "--sigma", type=float,
    default=180.0 * (u.km / u.s).to(u.kpc / u.Myr),
    help="Velocity dispersion in kpc/Myr (default: 180 km/s)",
)
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(args.figure_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Load potential (once)
# ---------------------------------------------------------------------------
print("Loading potential…", flush=True)
pot = ssc.potential.MW_LMC_Potential_truncNFW(units=ssc.usys)
print("Done.", flush=True)

# ---------------------------------------------------------------------------
# Discover and load all tree interpolators
# ---------------------------------------------------------------------------
interp_files = sorted(glob.glob(args.interp_glob))
if not interp_files:
    raise FileNotFoundError(
        f"No interpolator files matched: {args.interp_glob}"
    )
print(f"Found {len(interp_files)} tree interpolator(s).", flush=True)


def _tree_label(path):
    m = re.search(r"tree(\w+)\.npy$", os.path.basename(path))
    return m.group(1) if m else os.path.splitext(os.path.basename(path))[0]


tree_interps = []
for fp in interp_files:
    label = _tree_label(fp)
    interp = np.load(fp, allow_pickle=True).item()
    tree_interps.append((label, interp))
    print(f"  Loaded tree {label}: {fp}")

# ---------------------------------------------------------------------------
# Load ICs table
# ---------------------------------------------------------------------------
print(f"Reading ICs from {args.ics_path}…", flush=True)
ics_table = table.Table.read(args.ics_path, format="csv")
print(f"Found {len(ics_table)} streams.", flush=True)

M_hm = args.m_hm
b_max_fac = args.b_max_fac

# ---------------------------------------------------------------------------
# Accumulate results keyed by tree label
# ---------------------------------------------------------------------------
results_by_tree = {label: {} for label, _ in tree_interps}

pbar = tqdm.tqdm(ics_table, desc="Processing streams")

for row in pbar:
    name = str(row["name"])
    pbar.set_description(f"Processing {name}")

    try:
        # ---- Phase-space IC from CSV (Galactocentric, kpc / kpc·Myr⁻¹) ----
        w0_jax = jnp.array([
            float(row["x"]),  float(row["y"]),  float(row["z"]),
            float(row["vx"]), float(row["vy"]), float(row["vz"]),
        ])
        Msat   = jnp.array(float(row["m_prog"]))
        t_age  = -float(row["age_gyr"]) * 1_000.0   # Gyr → Myr, negative

        # ---- Integrate back to formation time to get launch IC ----
        IC = pot.integrate_orbit(
            w0=w0_jax, t0=0.0, t1=t_age,
            ts=jnp.array([t_age])
        ).ys[0]

        # ---- Integrate forward to get full orbital history ----
        ts_orb = jnp.linspace(t_age, 0.0, 1000)
        orb    = pot.integrate_orbit(w0=IC, t0=t_age, t1=0.0, ts=ts_orb)

        # ---- Generate stream ----
        ts_stream = jnp.linspace(t_age, 0.0, 4_000)
        l, t_stream = pot.gen_stream_vmapped(
            prog_w0=IC, ts=ts_stream, Msat=Msat,
            seed_num=239,
            solver=diffrax.Dopri8(),
            rtol=1e-8, atol=1e-8,
        )
        stream = jnp.vstack([l, t_stream])

        # ---- Compute simulated stream length via PCA (no frame fitting) ----
        # Project positions onto the first principal axis, trim outliers, arc-length.
        pos = np.array(stream[:, :3])                    # (N, 3)
        pc1 = np.linalg.svd(pos - pos.mean(0), full_matrices=False)[2][0]
        proj = pos @ pc1                                 # scalar coord along stream
        lo, hi = np.quantile(proj, 0.005), np.quantile(proj, 0.995)
        mask = (proj >= lo) & (proj <= hi)
        sort_idx = np.argsort(proj[mask])
        pos_trimmed = pos[mask][sort_idx]
        length_today = float(np.sum(np.linalg.norm(np.diff(pos_trimmed, axis=0), axis=1)))

        # ---- Diagnostic plot (x/y projected positions) ----
        try:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.scatter(pos[:, 0], pos[:, 1], s=3, c="tomato", alpha=0.4,
                       label=f"t_age={t_age:.0f} Myr", zorder=2)
            ax.set_xlabel("x [kpc]")
            ax.set_ylabel("y [kpc]")
            ax.set_title(f"{name}  |  sim length {length_today:.1f} kpc  "
                         f"|  age {abs(t_age)/1000:.2f} Gyr")
            ax.legend(fontsize=8, markerscale=2)
            ax.set_aspect("equal")
            fig.tight_layout()
            fig_path = os.path.join(args.figure_dir, f"{name}_stream_xy.pdf")
            fig.savefig(fig_path)
            plt.close(fig)
        except Exception as e_plot:
            tqdm.tqdm.write(f"  Plot failed for {name}: {e_plot}")

        # ---- Length oscillations (shared across trees) ----
        length_osc = ssc.compute_length_oscillations(
            pot=pot, prog_today=w0_jax,
            first_stripped_lead=l[0], first_stripped_trail=t_stream[0],
            length_today=length_today, t_age=jnp.abs(t_age),
        )
        lengths_at_ts = jnp.interp(ts_orb, length_osc["ts"], length_osc["length_func"])

        # ---- Orbital radii ----
        positions = orb.ys[:, :3]
        radii     = jnp.linalg.norm(positions, axis=1)
        r_peri    = float(jnp.min(radii))
        r_apo     = float(jnp.max(radii))
        r_now     = float(radii[-1])

        # ---- Rate calculation — one pass per tree ----
        for label, interp_func in tree_interps:
            RC = RateCalculator(
                orbit=orb,
                t_age=jnp.abs(t_age),
                b_max_fac=b_max_fac,
                stream_length=lengths_at_ts,
                custom_interp=interp_func,
            )

            total_N = RC.N_encounter(log10M_min=6.0, log10M_max=9.0, M_hm=M_hm)
            decades = [
                RC.N_encounter(log10M_min=6.0, log10M_max=7.0, M_hm=M_hm),
                RC.N_encounter(log10M_min=7.0, log10M_max=8.0, M_hm=M_hm),
                RC.N_encounter(log10M_min=8.0, log10M_max=9.0, M_hm=M_hm),
            ]

            results_by_tree[label][f"{name}.pkl"] = [{
                "t_age":               t_age,
                "total_N":             total_N,
                "decades":             decades,
                "r_peri":              r_peri,
                "r_apo":               r_apo,
                "r_now":               r_now,
                "length_kpc":          length_today,
                "m_prog":              float(Msat),
            }]

    except Exception as e:
        tqdm.tqdm.write(f"Error processing {name}: {e}")

# ---------------------------------------------------------------------------
# Save one pickle per tree
# ---------------------------------------------------------------------------
for label, results in results_by_tree.items():
    out_name  = f"{args.output_prefix}{label}.pkl"
    save_path = os.path.join(args.output_dir, out_name)
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved {len(results)} streams → {save_path}")

print("All done.")
