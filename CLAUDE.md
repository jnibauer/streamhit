# StreamHit: Stellar Stream Subhalo Impact Rate Calculator

## Project Overview

This project computes the **impact rates of stellar streams** with dark matter subhalos for different subhalo mass functions `dnsub/dM` (units: kpc⁻³/M☉). It implements the formalism from Yoon et al. (2011) and Erkal et al. (2016), and compares predictions from two cosmological models:

- **CDM (Cold Dark Matter)**: Baseline from Erkal+2016 / Via Lactea II simulation
- **Galacticus**: Predictions from Galacticus N-body simulations

The core physical quantity is the differential encounter rate:
```
dN_enc/dlog10M = ∫[along orbit] dn/dlog10M(r, M) * L(t) * √(2π) * σ * b_max(M) * dt
```
where `L(t)` is the stream length, `σ = 180 km/s` is the velocity dispersion, and `b_max(M)` is the impact parameter.

---

## Directory Structure

```
streamhit_c/
├── scripts/                    # All Python source files
│   ├── subhalostatistics_v2.py     # Core RateCalculator class (JAX/Equinox)
│   ├── get_stats.py                # Basic rate computation
│   ├── get_stats_production.py     # Production script with WDM support
│   ├── get_stats_production_modelstream.py        # Galacticus SHMF + synthetic streams
│   ├── get_stats_production_modelstream_length.py # Optimized: match age to observed length
│   ├── get_stats_production_modelstream_length_alltree.py  # All-tree combined version (legacy)
│   ├── fit_streams.py              # Two-stage pipeline Pass 1: bisection + stream gen + cache
│   ├── calc_rates.py               # Two-stage pipeline Pass 2: rate calc from cache (fast)
│   └── plot_stream_ranking.py      # Ranked bar chart of stream encounter rates
│
├── notebooks/                  # All Jupyter notebooks
│   ├── streamhit.ipynb             # Demo: single stream walkthrough
│   ├── ratecalc_revised.ipynb      # Advanced: custom SHMF interpolators
│   ├── streamhit_setup.ipynb       # Setup and initialization
│   ├── analyze_stats.ipynb         # CDM/WDM comparison & visualization
│   ├── analyze_stats_erkal_galacticus.ipynb  # Erkal vs Galacticus comparison
│   └── make_vedant_MWLMC_pot.ipynb # MW+LMC potential construction
│
├── data/                       # All input data files
│   ├── orbits/
│   │   ├── fits/           # ~200 stream orbit pickles (primary)
│   │   ├── fits_all/       # Extended orbit catalog
│   │   ├── fits_v/         # Velocity-focused fits
│   │   └── tails/          # Stream tail data
│   ├── stream_cache/               # Per-stream best-fit cache pickles (from fit_streams.py)
│   ├── galacticus_nodisk_alltrees_subhalos.fits  # Full Galacticus catalog (172,352 halos)
│   ├── galacticus_nodisk_tree1_subhalos.fits     # Single tree subset
│   ├── galacticus_interp.npy                     # Pre-computed 2D RegularGridInterpolator
│   ├── galacticus_interp_tree*.npy               # Per-tree interpolators
│   ├── ics_withlmc.csv                           # ICs for 28 streams (x,y,z,vx,vy,vz,age,mass)
│   ├── streams_full_summary.fits                 # Full stream summary table
│   └── summary_stream_orbits.fits                # Orbital parameter summary
│
├── stats/                      # Computed encounter rate results (*.pkl output)
├── figures/                    # Output PDF plots
└── CLAUDE.md
```

## Running Scripts

All scripts are designed to be run **from the project root**:

```bash
# CDM baseline
python scripts/get_stats.py

# WDM model
python scripts/get_stats_production.py --m_hm 1e7 --output_name rates_wdm_7.pkl

# Galacticus SHMF with synthetic streams
python scripts/get_stats_production_modelstream.py --output_name rates_galacticus.pkl

# Optimized length-matching version
python scripts/get_stats_production_modelstream_length.py --output_name rates_best_age.pkl

# Two-stage pipeline (preferred for all-tree Galacticus runs)
python scripts/fit_streams.py   # Pass 1: slow, run once; caches best-fit stream per stream
python scripts/calc_rates.py    # Pass 2: fast, re-run freely (e.g. different M_hm or trees)

# Ranking plot
python scripts/plot_stream_ranking.py
```

## Running Notebooks

Each notebook has a setup cell at the top that handles the working directory automatically — it works whether Jupyter is launched from the project root **or** from within `notebooks/`. Simply run all cells normally.

---

## Core Module: `scripts/subhalostatistics_v2.py`

The central scientific class is `RateCalculator` (an `equinox.Module`), accelerated with **JAX**.

### Key Parameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| `sigma` | 0.0168 kpc/Myr (180 km/s) | Velocity dispersion |
| `r_minus2` | 162.4 kpc | Spatial density scale radius |
| `alpha` | fitted | Spatial profile exponent |
| `m0` | 2.52×10⁷ M☉ | SHMF normalization mass |
| `a0`, `c0` | fitted | SHMF amplitude constants |

### Key Methods
- **`dN_dlog10M(M)`** — Differential number of subhalos per log10 mass (SHMF)
- **`spatial_density(r)`** — Spatial density profile: `ρ(r) ~ exp(-2/α * ((r/r_-2)^α - 1))`
- **`dn_dlog10M(r, M)`** — Combined spatial + mass distribution; supports custom interpolators
- **`b_max_func(M)`** — Maximum impact parameter as function of subhalo mass [kpc]
- **`N_encounter(log10Mmin, log10Mmax)`** — Total encounters in a mass range (1000-point quadrature)
- **`sample_masses()`** — Monte Carlo sampling of encounter masses via Poisson statistics

### WDM Suppression
```
WDM_suppression = (1 + γ*(M_hm/M))^(-β)
```
Controlled by `M_hm` (half-mode mass). Set `M_hm=0` for CDM.

---

## Production Scripts

### `get_stats_production.py`
- Loads orbit pickles from `orbits/fits/*.pkl`
- Estimates 6D progenitor position from stream median phi1
- Integrates orbit backward to formation time, then forward
- Tests 5 formation ages: -3000, -3500, -4000, -4500, -5000 Myr; saves average
- Supports WDM via `M_hm` parameter

### `get_stats_production_modelstream.py`
- Uses Galacticus interpolated SHMF (`galacticus_interp.npy`)
- Generates synthetic streams via `pot.gen_stream_vmapped()`
- Matches simulated to observed stream lengths using quantile ranges

### `get_stats_production_modelstream_length.py`
- Optimized version: finds best-matching `t_age` first (minimizes length residual)
- Reads satellite masses from `ics_withlmc.csv`
- Tests ages: -1000, -2000, -3000, -4000, -5000 Myr
- Produces one best-fit result per stream

### Two-stage pipeline: `fit_streams.py` + `calc_rates.py`
The preferred approach for all-tree Galacticus runs. Separates the expensive stream-fitting from the cheap rate calculation.

**`fit_streams.py`** (Pass 1 — run once):
- Coarse sweep over ages (-250 to -5000 Myr) + bisection (default 6 iterations) to match observed stream length
- Saves per-stream cache pickle to `data/stream_cache/<name>.pkl` containing: `orb_ys`, `orb_ts`, `lengths_at_ts`, `t_age`, `r_peri/apo/now`, observed and simulated lengths
- Generates diagnostic phi1/phi2 plots to `figures/`
- Skips streams whose cache already exists (safe to re-run after interruption)
- Note: diffrax `Solution` objects are not picklable; `orb.ys` and `orb.ts` are saved as numpy arrays instead

**`calc_rates.py`** (Pass 2 — run freely):
- Loads cache pickles and all per-tree interpolators (`data/galacticus_interp_tree*.npy`)
- Reconstructs a minimal orbit-like `SimpleNamespace` from saved arrays for `RateCalculator`
- Outputs one `stats/rates_galacticus_tree<N>.pkl` per tree; format identical to legacy scripts

### `plot_stream_ranking.py`
- Loads all `stats/rates_galacticus_tree*.pkl` files
- For each stream and tree, draws 1000 Poisson samples from `total_N` (the Poisson mean λ), pools all 16×1000 samples, and computes mean and ±1σ
- Saves ranked horizontal bar chart to `figures/stream_ranking_galacticus.pdf`

---

## Data Formats

### Orbit Pickle Files (`orbits/fits/*.pkl`)
Dictionary with keys:
- `c_fr` — Stream member stars in stream frame coordinates
- `orbit_fr` — Orbit in stream frame
- `obj_data` — Metadata
- `p` — Parameters

### Statistics Pickle Files (`stats/*.pkl`)
Dictionary keyed by stream name; each entry contains encounter rates in different mass bins (total, low-mass, high-mass).

### Galacticus FITS Catalog
Columns: `tree` (integer tree index), `x, y, z` (kpc), `mass` (M☉), `rs` (scale radius kpc), `mpeak` (peak mass, M☉).
172,352 subhalos total across all trees.
Used to construct 2D histogram → `RegularGridInterpolator(r_centers, log10M_centers)`.

### Stream Cache Pickles (`data/stream_cache/<name>.pkl`)
Written by `fit_streams.py`; read by `calc_rates.py`. Keys:
- `t_age` — best-fit formation age (Myr, float)
- `orb_ys` — orbit phase-space array, shape (1000, 6), numpy (kpc, kpc/Myr)
- `orb_ts` — orbit time array, shape (1000,), numpy (Myr)
- `lengths_at_ts` — stream length at each orbit timestep, numpy (kpc)
- `r_peri`, `r_apo`, `r_now` — orbital radii (kpc, float)
- `length_kpc_sim` — best-fit simulated stream length (kpc)
- `length_kpc_obs` — observed stream length (kpc)

---

## Analysis Notebooks

| Notebook | Purpose |
|----------|---------|
| `streamhit.ipynb` | End-to-end demo for single stream (Jet) |
| `ratecalc_revised.ipynb` | Custom SHMF interpolators from Galacticus |
| `analyze_stats.ipynb` | CDM vs WDM comparison, orbital property scatter plots |
| `analyze_stats_erkal_galacticus.ipynb` | Erkal vs Galacticus encounter rate comparison |

---

## Key Dependencies

| Package | Role |
|---------|------|
| `jax`, `equinox` | GPU-accelerated autodiff; `RateCalculator` is an `equinox.Module` |
| `diffrax` | ODE integrator (Dopri8) for orbit integration |
| `interpax` | Differentiable interpolation on JAX arrays |
| `streamsculptor` | Custom galactic dynamics library (orbit fitting, stream generation) |
| `streamframe` | Stream coordinate frame fitting |
| `astropy` | Units, coordinates, FITS I/O |
| `scipy.interpolate` | `RegularGridInterpolator` for Galacticus SHMF |

---

## Typical Workflow

1. **Load stream data** — orbit pickle from `orbits/fits/<name>.pkl`
2. **Estimate progenitor** — find 6D phase-space position at median stream phi1
3. **Integrate orbit** — backward to formation time, then forward to present (~1000 steps)
4. **Create `RateCalculator`** — pass orbital history + stream length function
5. **Compute rates** — `N_encounter(log10Mmin, log10Mmax)` for total/low/high mass bins
6. **Save results** — pickle to `stats/`
7. **Visualize** — load pickle in analysis notebooks, plot vs orbital properties

---

## Physical Outputs

- **`N_encounter`** — Total expected number of subhalo impacts per stream
- Typically ranges from ~1–20 depending on orbital eccentricity and pericenter depth
- WDM strongly suppresses low-mass (10⁵–10⁶ M☉) encounters; minimal effect at 10⁸–10⁹ M☉
- Galacticus SHMF generally predicts higher encounter rates than Erkal+2016 baseline
