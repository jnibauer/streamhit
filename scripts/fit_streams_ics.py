"""
Pass 1 (ICS variant): generate and cache streams using ICs directly from
ics_withlmc.csv — no orbit-pickle loading, no bisection fitting.

For each row in the ICS table, uses x/y/z/vx/vy/vz as the present-day
progenitor location, age_gyr as the formation age, and m_prog as the
satellite mass.  Writes the same per-stream cache pickles that calc_rates.py
expects, so the two scripts work together exactly as before.

Run from the project root:
    python scripts/fit_streams_ics.py
    python scripts/fit_streams_ics.py \\
        --ics_path data/ics_withlmc.csv \\
        --cache_dir data/stream_cache_ics
"""

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import glob

import astropy.coordinates as coord
import astropy.units as u
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from astropy import table
from streamframe import streamframe as sf

jax.config.update("jax_enable_x64", True)

import streamsculptor as ssc

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Pass 1 (ICS): generate and cache streams from ics_withlmc.csv "
                "without any fitting."
)
parser.add_argument(
    "--ics_path", type=str, default="data/ics_withlmc.csv",
    help="Path to the ICs CSV file (default: 'data/ics_withlmc.csv')",
)
parser.add_argument(
    "--cache_dir", type=str, default="data/stream_cache_ics",
    help="Directory to save per-stream cache pickles (default: 'data/stream_cache_ics')",
)
parser.add_argument(
    "--figure_dir", type=str, default="figures",
    help="Directory to save diagnostic stream plots (default: 'figures')",
)
parser.add_argument(
    "--orbit_dir", type=str, default="data/orbits/fits_all",
    help="Directory containing observed orbit pickles for overlay (default: 'data/orbits/fits_all')",
)
args = parser.parse_args()

os.makedirs(args.cache_dir, exist_ok=True)
os.makedirs(args.figure_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Load potential (once)
# ---------------------------------------------------------------------------
print("Loading potential…", flush=True)
pot = ssc.potential.MW_LMC_Potential_truncNFW(units=ssc.usys)
print("Done.", flush=True)

# ---------------------------------------------------------------------------
# Load ICs table
# ---------------------------------------------------------------------------
print(f"Reading ICs from {args.ics_path}…", flush=True)
ics_table = table.Table.read(args.ics_path, format="csv")
print(f"Found {len(ics_table)} streams.", flush=True)


# ---------------------------------------------------------------------------
# Helper: generate stream at a given t_age (identical to fit_streams.py)
# ---------------------------------------------------------------------------
def make_candidate(t_age, w0_jax, Msat):
    IC = pot.integrate_orbit(
        w0=w0_jax, t0=0.0, t1=t_age,
        ts=jnp.array([t_age])
    ).ys[0]

    ts_orb = jnp.linspace(t_age, 0.0, 1000)
    orb    = pot.integrate_orbit(w0=IC, t0=t_age, t1=0.0, ts=ts_orb)
    ts     = jnp.linspace(t_age, 0.0, 4_000)

    l, t = pot.gen_stream_vmapped(
        prog_w0=IC, ts=ts, Msat=Msat,
        seed_num=239,
        solver=diffrax.Dopri8(),
        rtol=1e-8, atol=1e-8,
    )
    stream = jnp.vstack([l, t])
    frame  = sf.streamframe(stream, w0_jax).coordsfrom_fit(lr=1e-1)

    phi1_low  = np.quantile(frame["phi1"], 0.005)
    phi1_high = np.quantile(frame["phi1"], 0.995)
    mask      = (frame["phi1"] >= phi1_low) & (frame["phi1"] <= phi1_high)
    simulated_length = ssc.compute_stream_length(stream[mask], frame["phi1"][mask])

    return {
        "t_age":        t_age,
        "w0_jax":       w0_jax,
        "l":            l,
        "t":            t,
        "ts_orb":       ts_orb,
        "orb":          orb,
        "length_today": simulated_length,
        "stream":       stream,
        "frame":        frame,
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
pbar = tqdm.tqdm(ics_table, desc="Generating streams")

for row in pbar:
    name = str(row["name"])
    pbar.set_description(f"Processing {name}")

    cache_path = os.path.join(args.cache_dir, f"{name}.pkl")
    if os.path.exists(cache_path):
        tqdm.tqdm.write(f"  Skipping {name}: cache already exists.")
        continue

    try:
        kms_to_kpcMyr = (1*u.km / u.s).to(u.kpc/u.Myr).value
        w0_jax = jnp.array([
            float(row["x"]),  float(row["y"]),  float(row["z"]),
            float(row["vx"]*kms_to_kpcMyr), float(row["vy"]*kms_to_kpcMyr), float(row["vz"]*kms_to_kpcMyr),
        ])
        Msat  = jnp.array(float(row["m_prog"]))
        t_age = jnp.array(-float(row["age_gyr"]) * 1_000.0)  # Gyr → Myr, negative

        cand         = make_candidate(t_age, w0_jax, Msat)
        t_age        = cand["t_age"]
        w0_jax       = cand["w0_jax"]
        l            = cand["l"]
        t_stream     = cand["t"]
        ts_orb       = cand["ts_orb"]
        orb          = cand["orb"]
        length_today = cand["length_today"]

        # ---- diagnostic plot -----------------------------------------------
        # Try to load the observed orbit pickle so we can plot in the same
        # frame as the data and overlay the observed stream members.
        try:
            stream_arr = np.array(cand["stream"])
            galcen_sim = coord.SkyCoord(
                x=stream_arr[:, 0] * u.kpc,
                y=stream_arr[:, 1] * u.kpc,
                z=stream_arr[:, 2] * u.kpc,
                v_x=stream_arr[:, 3] * u.kpc / u.Myr,
                v_y=stream_arr[:, 4] * u.kpc / u.Myr,
                v_z=stream_arr[:, 5] * u.kpc / u.Myr,
                frame="galactocentric",
            )

            # Look for a matching orbit pickle in orbit_dir
            orbit_pkl = os.path.join(args.orbit_dir, f"{name}.pkl")
            obs_matches = glob.glob(orbit_pkl)

            if obs_matches:
                with open(obs_matches[0], "rb") as f_obs:
                    obs_data = np.load(f_obs, allow_pickle=True)
                obs_frame = obs_data["c_fr"].frame
                sim_in_obs = galcen_sim.transform_to(obs_frame)
                phi1_sim = sim_in_obs.phi1.deg
                phi2_sim = sim_in_obs.phi2.deg
                phi1_obs = obs_data["c_fr"].phi1.value
                phi2_obs = obs_data["c_fr"].phi2.value

                fig, ax = plt.subplots(figsize=(9, 4))
                ax.scatter(phi1_obs, phi2_obs, s=4, c="steelblue", alpha=0.6,
                           label="Observed", zorder=3)
                ax.scatter(phi1_sim, phi2_sim, s=3, c="tomato", alpha=0.4,
                           label=f"Simulated (t_age={float(t_age):.0f} Myr)", zorder=2)
            else:
                # No orbit pickle found — fall back to the sim's own frame
                tqdm.tqdm.write(f"  No orbit pickle found for {name}; plotting in sim frame.")
                phi1_sim = cand["frame"]["phi1"]
                phi2_sim = cand["frame"]["phi2"]

                fig, ax = plt.subplots(figsize=(9, 4))
                ax.scatter(phi1_sim, phi2_sim, s=3, c="tomato", alpha=0.4,
                           label=f"Simulated (t_age={float(t_age):.0f} Myr)", zorder=2)

            ax.set_xlabel(r"$\phi_1$ [deg]")
            ax.set_ylabel(r"$\phi_2$ [deg]")
            ax.set_title(f"{name}  |  sim {float(length_today):.1f} kpc  "
                         f"|  age {abs(float(t_age))/1000:.2f} Gyr")
            ax.legend(fontsize=8, markerscale=2)
            fig.tight_layout()
            fig.savefig(os.path.join(args.figure_dir, f"{name}_stream_phi1phi2.pdf"))
            plt.close(fig)
        except Exception as e_plot:
            tqdm.tqdm.write(f"  Plot failed for {name}: {e_plot}")

        # ---- length oscillations -------------------------------------------
        length_osc = ssc.compute_length_oscillations(
            pot=pot, prog_today=w0_jax,
            first_stripped_lead=l[0], first_stripped_trail=t_stream[0],
            length_today=length_today, t_age=jnp.abs(t_age),
        )
        lengths_at_ts = jnp.interp(ts_orb, length_osc["ts"], length_osc["length_func"])

        positions = orb.ys[:, :3]
        radii     = jnp.linalg.norm(positions, axis=1)
        r_peri    = float(jnp.min(radii))
        r_apo     = float(jnp.max(radii))
        r_now     = float(radii[-1])

        # ---- save cache (same format as fit_streams.py) --------------------
        cache = {
            "t_age":          float(t_age),
            "orb_ys":         np.array(orb.ys),
            "orb_ts":         np.array(orb.ts),
            "lengths_at_ts":  np.array(lengths_at_ts),
            "r_peri":         r_peri,
            "r_apo":          r_apo,
            "r_now":          r_now,
            "length_kpc_sim": float(length_today),
            "length_kpc_obs": float(length_today),  # no observed target; sim = obs
        }
        with open(cache_path, "wb") as f:
            pickle.dump(cache, f)
        tqdm.tqdm.write(f"  Cached {name} → {cache_path}")

    except Exception as e:
        tqdm.tqdm.write(f"Error processing {name}: {e}")

print("All done. Run calc_rates.py --cache_dir data/stream_cache_ics to compute encounter rates.")
