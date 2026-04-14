"""
Pass 2: compute encounter rates from cached stream fits.

Loads per-stream cache pickles written by fit_streams.py, then loops over all
Galacticus tree interpolators and computes encounter rates — no stream
regeneration required.

Run from the project root:
    python scripts/calc_rates.py
    python scripts/calc_rates.py \\
        --cache_dir data/stream_cache \\
        --interp_glob "data/galacticus_interp_tree*.npy" \\
        --output_prefix rates_galacticus_tree
"""

import argparse
import glob
import os
import pickle
import re
import types

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import tqdm

jax.config.update("jax_enable_x64", True)

from subhalostatistics_v2 import RateCalculator

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Pass 2: compute encounter rates from cached stream fits."
)
parser.add_argument(
    "--cache_dir", type=str, default="data/stream_cache",
    help="Directory of per-stream cache pickles from fit_streams.py "
         "(default: 'data/stream_cache')",
)
parser.add_argument(
    "--interp_glob", type=str, default="data/galacticus_interp_tree*.npy",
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
    "--m_hm", type=float, default=0.0,
    help="Half-mode mass for WDM suppression (default: 0.0 for CDM)",
)
parser.add_argument(
    "--b_max_fac", type=float, default=5.0,
    help="Impact parameter factor (default: 5.0)",
)
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Load tree interpolators
# ---------------------------------------------------------------------------
def _tree_label(path):
    m = re.search(r"tree(\w+)\.npy$", os.path.basename(path))
    return m.group(1) if m else os.path.splitext(os.path.basename(path))[0]

interp_files = sorted(glob.glob(args.interp_glob))
if not interp_files:
    raise FileNotFoundError(f"No interpolator files matched: {args.interp_glob}")
print(f"Found {len(interp_files)} tree interpolator(s).", flush=True)

tree_interps = []
for fp in interp_files:
    label  = _tree_label(fp)
    interp = np.load(fp, allow_pickle=True).item()
    tree_interps.append((label, interp))
    print(f"  Loaded tree {label}: {fp}")

# ---------------------------------------------------------------------------
# Load stream cache pickles
# ---------------------------------------------------------------------------
cache_files = sorted(glob.glob(os.path.join(args.cache_dir, "*.pkl")))
if not cache_files:
    raise FileNotFoundError(
        f"No cache pickles found in '{args.cache_dir}'. "
        "Run fit_streams.py first."
    )
print(f"Found {len(cache_files)} cached stream(s).", flush=True)

# ---------------------------------------------------------------------------
# Rate calculation — loop over streams, then trees
# ---------------------------------------------------------------------------
results_by_tree = {label: {} for label, _ in tree_interps}
M_hm      = args.m_hm
b_max_fac = args.b_max_fac

pbar = tqdm.tqdm(cache_files, desc="Computing rates")

for cache_path in pbar:
    filename = os.path.basename(cache_path)

    try:
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)

        # Reconstruct a minimal orbit-like object from the saved arrays.
        # RateCalculator only accesses orbit.ys[:, 0:3] and orbit.ts.
        orb = types.SimpleNamespace(
            ys=jnp.array(cache["orb_ys"]),
            ts=jnp.array(cache["orb_ts"]),
        )
        t_age          = cache["t_age"]
        lengths_at_ts  = jnp.array(cache["lengths_at_ts"])
        r_peri         = cache["r_peri"]
        r_apo          = cache["r_apo"]
        r_now          = cache["r_now"]
        length_kpc_sim = cache["length_kpc_sim"]
        length_kpc_obs = cache["length_kpc_obs"]

        for label, interp_func in tree_interps:
            RC = RateCalculator(
                orbit=orb,
                t_age=jnp.abs(jnp.array(t_age)),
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

            results_by_tree[label][filename] = [{
                "t_age":               t_age,
                "total_N":             total_N,
                "decades":             decades,
                "r_peri":              r_peri,
                "r_apo":               r_apo,
                "r_now":               r_now,
                "length_kpc":          length_kpc_sim,
                "observed_length_kpc": length_kpc_obs,
            }]

    except Exception as e:
        tqdm.tqdm.write(f"Error processing {filename}: {e}")

# ---------------------------------------------------------------------------
# Save one pickle per tree
# ---------------------------------------------------------------------------
for label, results in results_by_tree.items():
    out_name  = f"{args.output_prefix}{label}.pkl"
    save_path = os.path.join(args.output_dir, out_name)
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved {len(results)} streams → {save_path}")

print("All done. Run plot_stream_ranking.py to plot ranking results.")
