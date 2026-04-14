"""
Pass 1: find the best-fit t_age for each stream and cache results.

For each stream, runs the expensive bisection search to find the t_age that
best matches the observed stream length, saves a per-stream cache pickle, and
writes a diagnostic phi1/phi2 plot.  Already-cached streams are skipped, so
the script is safe to re-run after partial completion.

Run from the project root:
    python scripts/fit_streams.py
    python scripts/fit_streams.py \\
        --cache_dir data/stream_cache \\
        --input_path "data/orbits/fits_v/*.pkl"
"""

import argparse
import glob
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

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

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Pass 1: find best-fit t_age per stream and cache results."
)
parser.add_argument(
    "--input_path", type=str, default="data/orbits/fits_v/*.pkl",
    help="Glob path to stream orbit pickles (default: 'data/orbits/fits_v/*.pkl')",
)
parser.add_argument(
    "--cache_dir", type=str, default="data/stream_cache",
    help="Directory to save per-stream cache pickles (default: 'data/stream_cache')",
)
parser.add_argument(
    "--figure_dir", type=str, default="figures",
    help="Directory to save best-fit diagnostic plots (default: 'figures')",
)
parser.add_argument(
    "--n_bisect", type=int, default=6,
    help="Bisection refinement iterations after coarse bracketing (default: 6)",
)
args = parser.parse_args()

os.makedirs(args.cache_dir, exist_ok=True)
os.makedirs(args.figure_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Load potential (once)
# ---------------------------------------------------------------------------
print("Loading potential…", flush=True)
pot = ssc.potential.MW_LMC_Potential(units=ssc.usys)
print("Done.", flush=True)

# ---------------------------------------------------------------------------
# Load stream files and IC table
# ---------------------------------------------------------------------------
stream_files = sorted(glob.glob(args.input_path))
print(f"Found {len(stream_files)} stream pickle(s).", flush=True)

print("Reading ICs table…", flush=True)
ics_table = table.Table.read("data/ics_withlmc.csv", format="csv")
print("Done.", flush=True)

t_age_arr = jnp.array([
    -250., -500., -1000., -1500., -2000., -2500.,
    -3000., -3500., -4000., -4500., -5000.,
])

# ---------------------------------------------------------------------------
# Helpers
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

    phi1_low  = np.quantile(frame["phi1"], 0.005)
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
    galcen   = data["orbit_fr"].transform_to(coord.Galactocentric())

    cart_orb  = galcen.cartesian.xyz.T.value
    vel_orb   = galcen.velocity.d_xyz.T.to(u.kpc / u.Myr).value
    all_orb_6d = np.hstack([cart_orb, vel_orb])

    phi1_actual_data = data["c_fr"].phi1.value
    low  = np.quantile(phi1_actual_data, 0.005)
    high = np.quantile(phi1_actual_data, 0.995)
    mask = (phi1_actual_data >= low) & (phi1_actual_data <= high)
    data["c_fr"]     = data["c_fr"][mask]
    phi1_actual_data = data["c_fr"].phi1.value
    phi2_actual_data = data["c_fr"].phi2.value

    orb_near = (
        (phi1_orb > phi1_actual_data.min() - 1)
        & (phi1_orb < phi1_actual_data.max() + 1)
        & (phi2_orb > phi2_actual_data.min() - 2)
        & (phi2_orb < phi2_actual_data.max() + 2)
    )
    all_orb_6d = all_orb_6d[orb_near]
    phi1_orb   = phi1_orb[orb_near]
    cart_orb   = cart_orb[orb_near]

    target_phi1 = (phi1_actual_data.max() + phi1_actual_data.min()) / 2.0
    idx = np.argmin(np.abs(phi1_orb - target_phi1))
    prog_loc_6d = all_orb_6d[idx]

    sort_idx     = np.argsort(phi1_orb)
    phi1_sorted  = phi1_orb[sort_idx]
    cart_sorted  = cart_orb[sort_idx]

    phi1_min = np.min(phi1_actual_data)
    phi1_max = np.max(phi1_actual_data)
    safe_min = max(phi1_min, np.min(phi1_sorted))
    safe_max = min(phi1_max, np.max(phi1_sorted))

    phi1_grid   = np.linspace(safe_min, safe_max, 500)
    cart_interp = interp1d(phi1_sorted, cart_sorted, axis=0, kind="cubic")
    cart_grid   = cart_interp(phi1_grid)
    diffs       = np.diff(cart_grid, axis=0)
    total_length_kpc = float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))

    return prog_loc_6d, total_length_kpc


# ---------------------------------------------------------------------------
# Main loop — Pass 1 only
# ---------------------------------------------------------------------------
pbar = tqdm.tqdm(stream_files, desc="Fitting streams")

for file_path in pbar:
    filename = os.path.basename(file_path)
    name     = filename.replace(".pkl", "")

    cache_path = os.path.join(args.cache_dir, filename)
    if os.path.exists(cache_path):
        tqdm.tqdm.write(f"  Skipping {name}: cache already exists.")
        continue

    ics_row = ics_table[ics_table["name"] == name]
    Msat    = jnp.array(ics_row["m_prog"])

    try:
        with open(file_path, "rb") as f:
            data = np.load(f, allow_pickle=True)

        prog_loc_6d, length_kpc = get_prog_and_length(data)
        w0_jax = jnp.array(prog_loc_6d)

        # ---- coarse sweep + bisection ------------------------------------
        undershoot = None
        overshoot  = None

        for t_age in t_age_arr:
            cand = make_candidate(t_age, w0_jax, Msat)
            if cand["length_today"] >= length_kpc:
                overshoot = cand
                break
            undershoot = cand

        if undershoot is not None and overshoot is not None:
            t_lo = float(undershoot["t_age"])
            t_hi = float(overshoot["t_age"])
            for _ in range(args.n_bisect):
                t_mid = (t_lo + t_hi) / 2.0
                cand  = make_candidate(jnp.array(t_mid), w0_jax, Msat)
                if cand["length_today"] >= length_kpc:
                    overshoot = cand
                    t_hi = t_mid
                else:
                    undershoot = cand
                    t_lo = t_mid
            diff_under = abs(undershoot["length_today"] - length_kpc)
            diff_over  = abs(overshoot["length_today"]  - length_kpc)
            best_match = undershoot if diff_under <= diff_over else overshoot
        elif overshoot is not None:
            best_match = overshoot
        elif undershoot is not None:
            best_match = undershoot
        else:
            tqdm.tqdm.write(f"Skipping {filename}: no valid t_age found.")
            continue

        t_age        = best_match["t_age"]
        w0_jax       = best_match["w0_jax"]
        l            = best_match["l"]
        t_stream     = best_match["t"]
        ts_orb       = best_match["ts_orb"]
        orb          = best_match["orb"]
        length_today = best_match["length_today"]

        if length_today < 0.5 * length_kpc or length_today > 2.0 * length_kpc:
            tqdm.tqdm.write(
                f"Warning: {filename} best t_age={t_age:.0f} Myr gave length "
                f"{length_today:.2f} kpc vs observed {length_kpc:.2f} kpc."
            )

        # ---- diagnostic plot ---------------------------------------------
        try:
            obs_frame  = data["c_fr"].frame
            stream_arr = np.array(best_match["stream"])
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
            phi1_sim   = sim_in_obs.phi1.deg
            phi2_sim   = sim_in_obs.phi2.deg
            phi1_obs   = data["c_fr"].phi1.value
            phi2_obs   = data["c_fr"].phi2.value

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.scatter(phi1_obs, phi2_obs, s=4, c="steelblue", alpha=0.6,
                       label="Observed", zorder=3)
            ax.scatter(phi1_sim, phi2_sim, s=3, c="tomato", alpha=0.4,
                       label=f"Best-fit (t_age={float(t_age):.0f} Myr)", zorder=2)
            ax.set_xlabel(r"$\phi_1$ [deg]")
            ax.set_ylabel(r"$\phi_2$ [deg]")
            ax.set_title(
                f"{name}  |  sim {length_today:.1f} kpc  /  obs {length_kpc:.1f} kpc"
            )
            ax.legend(fontsize=8, markerscale=2)
            fig.tight_layout()
            fig.savefig(os.path.join(args.figure_dir, f"{name}_bestfit_phi1phi2.pdf"))
            plt.close(fig)
        except Exception as e_plot:
            tqdm.tqdm.write(f"  Plot failed for {filename}: {e_plot}")

        # ---- compute length oscillations (tree-independent) --------------
        length_osc = ssc.compute_length_oscillations(
            pot=pot, prog_today=w0_jax,
            first_stripped_lead=l[0], first_stripped_trail=t_stream[0],
            length_today=length_today, t_age=jnp.abs(t_age),
        )
        lengths_at_ts = jnp.interp(
            ts_orb, length_osc["ts"], length_osc["length_func"]
        )

        positions = orb.ys[:, :3]
        radii     = jnp.linalg.norm(positions, axis=1)
        r_peri    = float(jnp.min(radii))
        r_apo     = float(jnp.max(radii))
        r_now     = float(radii[-1])

        # ---- save cache pickle -------------------------------------------
        # diffrax Solution objects are not picklable (jaxtyping issue), so
        # save only the two arrays RateCalculator needs: ys and ts.
        cache = {
            "t_age":          float(t_age),
            "orb_ys":         np.array(orb.ys),
            "orb_ts":         np.array(orb.ts),
            "lengths_at_ts":  np.array(lengths_at_ts),
            "r_peri":         r_peri,
            "r_apo":          r_apo,
            "r_now":          r_now,
            "length_kpc_sim": float(length_today),
            "length_kpc_obs": float(length_kpc),
        }
        with open(cache_path, "wb") as f:
            pickle.dump(cache, f)
        tqdm.tqdm.write(f"  Cached {name} → {cache_path}")

    except Exception as e:
        tqdm.tqdm.write(f"Error processing {filename}: {e}")

print("All done. Run calc_rates.py to compute encounter rates.")
