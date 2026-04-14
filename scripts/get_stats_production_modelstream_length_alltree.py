"""
Efficient all-tree version of get_stats_production_modelstream_length.py.

For each stream, the expensive stream-generation pass (finding best t_age) is
done ONCE.  The cheap rate-calculation pass is then repeated for every
Galacticus tree interpolator without regenerating streams.

Example usage:
    python scripts/get_stats_production_modelstream_length_alltree.py
    python scripts/get_stats_production_modelstream_length_alltree.py \\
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

# Force CPU backend: Metal (macOS GPU) does not support float64, which combined
# with jax_enable_x64=True and large vmapped streams causes a hard segfault.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# Always run with the project root as cwd, regardless of where the script is invoked from
# _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# _PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
# os.chdir(_PROJECT_ROOT)
# sys.path.insert(0, _SCRIPT_DIR)

import astropy.coordinates as coord
import astropy.units as u
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from astropy import table
from scipy.interpolate import interp1d
from streamframe import streamframe as sf

jax.config.update("jax_enable_x64", True)

import streamsculptor as ssc
from subhalostatistics_v2 import RateCalculator

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Compute encounter rates for all Galacticus trees without "
                "redundant stream generation."
)
parser.add_argument(
    "--interp_glob", type=str,
    default="data/galacticus_interp_tree*.npy",
    help="Glob pattern for the per-tree interpolator files "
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
    "--input_path", type=str, default="data/orbits/fits_v/*.pkl",
    help="Glob path to stream orbit pickles (default: 'data/orbits/fits_v/*.pkl')",
)
parser.add_argument(
    "--figure_dir", type=str, default="figures",
    help="Directory to save best-fit stream plots (default: 'figures')",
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
parser.add_argument(
    "--n_bisect", type=int, default=6,
    help="Bisection refinement iterations after bracketing (default: 6)",
)
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(args.figure_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Load potential (once)
# ---------------------------------------------------------------------------
print("Loading potential…", flush=True)
pot = ssc.potential.MW_LMC_Potential(units=ssc.usys)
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

# Extract a human-readable tree label from each file name (e.g. "1" from
# "galacticus_interp_tree1.npy") so output files mirror the old naming.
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
# Load stream files and IC table
# ---------------------------------------------------------------------------
stream_files = sorted(glob.glob(args.input_path))
print(f"Found {len(stream_files)} stream pickle(s).", flush=True)

print("Reading ICs table…", flush=True)
ics_table = table.Table.read("data/ics_withlmc.csv", format="csv")
print("Done.", flush=True)

print("Building JAX arrays…", flush=True)
t_age_arr = jnp.array([-250., -500., -1000., -1500., -2000., -2500., -3000., -3500., -4000., -4500., -5000.])
print("Done.", flush=True)
M_hm = args.m_hm
b_max_fac = args.b_max_fac

# ---------------------------------------------------------------------------
# Helper: progenitor location + observed stream length from pickle
# ---------------------------------------------------------------------------
def make_candidate(t_age, w0_jax, Msat):
    """Generate a stream at a given t_age and return a candidate dict."""
    IC = pot.integrate_orbit(
        w0=w0_jax, t0=0.0, t1=t_age,
        ts=jnp.array([t_age])
    ).ys[0]

    ts_orb = jnp.linspace(t_age, 0.0, 1000)
    orb = pot.integrate_orbit(w0=IC, t0=t_age, t1=0.0, ts=ts_orb)
    ts = jnp.linspace(t_age, 0.0, 4_000)

    l, t = pot.gen_stream_vmapped(
        prog_w0=IC, ts=ts, Msat=Msat,
        seed_num=239,
        solver=diffrax.Dopri8(),
        rtol=1e-8, atol=1e-8,
    )
    stream = jnp.vstack([l, t])
    frame = sf.streamframe(stream, w0_jax).coordsfrom_fit(lr=1e-1)

    phi1_low = np.quantile(frame["phi1"], 0.005)
    phi1_high = np.quantile(frame["phi1"], 0.995)
    mask = (frame["phi1"] >= phi1_low) & (frame["phi1"] <= phi1_high)
    simulated_length = ssc.compute_stream_length(stream[mask], frame["phi1"][mask])

    return {
        "t_age": t_age,
        "w0_jax": w0_jax,
        "l": l,
        "t": t,
        "ts_orb": ts_orb,
        "orb": orb,
        "length_today": simulated_length,
        "stream": stream,
        "frame": frame,
    }


def get_prog_and_length(data):
    phi1_orb = data["orbit_fr"].phi1.value
    phi2_orb = data["orbit_fr"].phi2.value
    galcen = data["orbit_fr"].transform_to(coord.Galactocentric())

    cart_orb = galcen.cartesian.xyz.T.value
    vel_orb = galcen.velocity.d_xyz.T.to(u.kpc / u.Myr).value
    all_orb_6d = np.hstack([cart_orb, vel_orb])

    phi1_actual_data = data["c_fr"].phi1.value
    low = np.quantile(phi1_actual_data, 0.005)
    high = np.quantile(phi1_actual_data, 0.995)
    mask = (phi1_actual_data >= low) & (phi1_actual_data <= high)
    data["c_fr"] = data["c_fr"][mask]
    phi1_actual_data = data["c_fr"].phi1.value
    phi2_actual_data = data["c_fr"].phi2.value

    orb_near = (
        (phi1_orb > phi1_actual_data.min() - 1)
        & (phi1_orb < phi1_actual_data.max() + 1)
        & (phi2_orb > phi2_actual_data.min() - 2)
        & (phi2_orb < phi2_actual_data.max() + 2)
    )
    all_orb_6d = all_orb_6d[orb_near]
    phi1_orb = phi1_orb[orb_near]
    cart_orb = cart_orb[orb_near]

    target_phi1 = (phi1_actual_data.max() + phi1_actual_data.min()) / 2.0
    idx = np.argmin(np.abs(phi1_orb - target_phi1))
    prog_loc_6d = all_orb_6d[idx]

    sort_idx = np.argsort(phi1_orb)
    phi1_sorted = phi1_orb[sort_idx]
    cart_sorted = cart_orb[sort_idx]

    phi1_min = np.min(phi1_actual_data)
    phi1_max = np.max(phi1_actual_data)
    safe_min = max(phi1_min, np.min(phi1_sorted))
    safe_max = min(phi1_max, np.max(phi1_sorted))

    phi1_grid = np.linspace(safe_min, safe_max, 500)
    cart_interp = interp1d(phi1_sorted, cart_sorted, axis=0, kind="cubic")
    cart_grid = cart_interp(phi1_grid)
    diffs = np.diff(cart_grid, axis=0)
    total_length_kpc = float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))

    return prog_loc_6d, total_length_kpc


# ---------------------------------------------------------------------------
# Main loop — two passes per stream, trees only touched in Pass 2
# ---------------------------------------------------------------------------

# Accumulate results keyed by tree label
results_by_tree = {label: {} for label, _ in tree_interps}

pbar = tqdm.tqdm(stream_files, desc="Processing streams")

for file_path in pbar:
    filename = os.path.basename(file_path)
    name = filename.replace(".pkl", "")

    ics_row = ics_table[ics_table["name"] == name]
    Msat = jnp.array(ics_row["m_prog"])

    try:
        with open(file_path, "rb") as f:
            data = np.load(f, allow_pickle=True)

        prog_loc_6d, length_kpc = get_prog_and_length(data)

        # ------------------------------------------------------------------
        # Pass 1: find the best t_age via coarse bracketing + bisection.
        #
        # Coarse sweep (shortest → longest age) to bracket the target length.
        # Stream length grows monotonically with |t_age|, so we stop as soon
        # as the simulated length first exceeds the observed length, giving us
        # an undershoot candidate and an overshoot candidate.  We then bisect
        # between those two ages for a tight match.
        # ------------------------------------------------------------------
        w0_jax = jnp.array(prog_loc_6d)

        undershoot = None  # last candidate with length < observed
        overshoot = None   # first candidate with length >= observed

        for t_age in t_age_arr:
            cand = make_candidate(t_age, w0_jax, Msat)
            if cand["length_today"] >= length_kpc:
                overshoot = cand
                break
            undershoot = cand

        # ---- bisection refinement ----------------------------------------
        if undershoot is not None and overshoot is not None:
            t_lo = float(undershoot["t_age"])   # less negative → shorter stream
            t_hi = float(overshoot["t_age"])    # more negative → longer stream
            for _ in range(args.n_bisect):
                t_mid = (t_lo + t_hi) / 2.0
                cand = make_candidate(jnp.array(t_mid), w0_jax, Msat)
                if cand["length_today"] >= length_kpc:
                    overshoot = cand
                    t_hi = t_mid
                else:
                    undershoot = cand
                    t_lo = t_mid
            # Pick whichever bracket end is closer to the observed length
            diff_under = abs(undershoot["length_today"] - length_kpc)
            diff_over  = abs(overshoot["length_today"]  - length_kpc)
            best_match = undershoot if diff_under <= diff_over else overshoot

        elif overshoot is not None:
            # Even the shortest age already overshoots — use it
            best_match = overshoot
        elif undershoot is not None:
            # Never reached the target length — use the longest age tried
            best_match = undershoot
        else:
            tqdm.tqdm.write(f"Skipping {filename}: no valid t_age found.")
            continue

        t_age = best_match["t_age"]
        w0_jax = best_match["w0_jax"]
        l = best_match["l"]
        t_stream = best_match["t"]
        ts_orb = best_match["ts_orb"]
        orb = best_match["orb"]
        length_today = best_match["length_today"]

        if length_today < 0.5 * length_kpc or length_today > 2.0 * length_kpc:
            tqdm.tqdm.write(
                f"Warning: {filename} best t_age={t_age} gave length "
                f"{length_today:.2f} kpc vs observed {length_kpc:.2f} kpc."
            )

        # ------------------------------------------------------------------
        # Save phi1/phi2 plot of the best-fit stream vs observed data
        # Both are projected into the observed stream's coordinate frame.
        # ------------------------------------------------------------------
        try:
            obs_frame = data["c_fr"].frame  # GreatCircleICRSFrame from observed data

            stream_arr = np.array(best_match["stream"])  # (N, 6) Galactocentric kpc/kpc/Myr
            galcen_sim = coord.SkyCoord(
                x=stream_arr[:, 0] * u.kpc,
                y=stream_arr[:, 1] * u.kpc,
                z=stream_arr[:, 2] * u.kpc,
                v_x=stream_arr[:, 3] * u.kpc / u.Myr,
                v_y=stream_arr[:, 4] * u.kpc / u.Myr,
                v_z=stream_arr[:, 5] * u.kpc / u.Myr,
                frame="galactocentric",
            )
            sim_in_obs = galcen_sim.transform_to(obs_frame)
            phi1_sim = sim_in_obs.phi1.deg
            phi2_sim = sim_in_obs.phi2.deg

            phi1_obs = data["c_fr"].phi1.value
            phi2_obs = data["c_fr"].phi2.value

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.scatter(phi1_obs, phi2_obs, s=4, c="steelblue", alpha=0.6,
                       label="Observed", zorder=3)
            ax.scatter(phi1_sim, phi2_sim, s=3, c="tomato", alpha=0.4,
                       label=f"Best-fit (t_age={float(t_age):.0f} Myr)", zorder=2)
            ax.set_xlabel(r"$\phi_1$ [deg]")
            ax.set_ylabel(r"$\phi_2$ [deg]")
            ax.set_title(f"{name}  |  sim {length_today:.1f} kpc  /  obs {length_kpc:.1f} kpc")
            ax.legend(fontsize=8, markerscale=2)
            fig.tight_layout()
            fig_path = os.path.join(args.figure_dir, f"{name}_bestfit_phi1phi2.pdf")
            fig.savefig(fig_path)
            plt.close(fig)
        except Exception as e_plot:
            tqdm.tqdm.write(f"  Plot failed for {filename}: {e_plot}")

        # Compute quantities shared across all trees
        length_osc = ssc.compute_length_oscillations(
            pot=pot, prog_today=w0_jax,
            first_stripped_lead=l[0], first_stripped_trail=t_stream[0],
            length_today=length_today, t_age=jnp.abs(t_age),
        )
        lengths_at_ts = jnp.interp(
            ts_orb, length_osc["ts"], length_osc["length_func"]
        )

        positions = orb.ys[:, :3]
        radii = jnp.linalg.norm(positions, axis=1)
        r_peri = float(jnp.min(radii))
        r_apo = float(jnp.max(radii))
        r_now = float(radii[-1])

        # ------------------------------------------------------------------
        # Pass 2: rate calculation — loop over trees, NO stream re-generation
        # ------------------------------------------------------------------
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

            results_by_tree[label][filename] = [{
                "t_age": float(t_age),
                "total_N": total_N,
                "decades": decades,
                "r_peri": r_peri,
                "r_apo": r_apo,
                "r_now": r_now,
                "length_kpc": float(length_today),
                "observed_length_kpc": float(length_kpc),
            }]

    except Exception as e:
        tqdm.tqdm.write(f"Error processing {filename}: {e}")

# ---------------------------------------------------------------------------
# Save one pickle per tree (same format / naming as the old per-tree outputs)
# ---------------------------------------------------------------------------
for label, results in results_by_tree.items():
    out_name = f"{args.output_prefix}{label}.pkl"
    save_path = os.path.join(args.output_dir, out_name)
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved {len(results)} streams → {save_path}")

print("All done.")
