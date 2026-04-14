#!/usr/bin/env python3
"""build_galacticus_interpolators.py

For each tree (MW realization) in galacticus_nodisk_alltrees_subhalos.fits:
  1. Build a smooth 2D interpolator for dn/dlog10M(r, log10M) [kpc^-3] using
     kernel density estimation (KDE) in (log10r, log10M) space.  This avoids
     histogram bin-sensitivity and gives uniform resolution per decade of r.
  2. Plot nsub(r) = integral dn/dlog10M d(log10M) vs the Erkal+2016 baseline.
  3. Save the interpolator to data/galacticus_interp_tree{i}.npy

Run from the project root:
    python scripts/build_galacticus_interpolators.py

KDE details
-----------
We fit a 2D Gaussian KDE on (log10r, log10M) for each tree.  The resulting
joint PDF p(log10r, log10M) is converted to physical number density via

    dn/dlog10M(r, log10M) = N_total * p(log10r, log10M)
                             / (4π r³ ln10)

which follows from dV = 4π r² dr = 4π r³ ln10 d(log10r).

The KDE is evaluated on a fine regular grid in (log10r, log10M), and a JAX
RegularGridInterpolator is built on the corresponding physical (r, log10M)
grid so that the downstream RateCalculator interface is unchanged.
"""

import os
import argparse

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.interpolate import RegularGridInterpolator
from jax.scipy.integrate import trapezoid
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from astropy.table import Table

jax.config.update("jax_enable_x64", True)

try:
    import scienceplots
    plt.style.use("science")
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Erkal+2016 (Via Lactea II) analytical model
# ---------------------------------------------------------------------------
_A0    = 1.77e-5    # Msun^-1
_C0    = 2.02e-13   # Msun^-1 kpc^-3
_M0    = 2.52e7     # Msun
_ALPHA = 0.678
_R_M2  = 162.4      # kpc
_SLOPE = -1.9


def erkal_dn_dlog10M(r, log10M):
    """Erkal+2016 differential number density [kpc^-3 per unit log10M]."""
    M = 10.0 ** log10M
    dN_dlog10M = _A0 * (M / _M0) ** _SLOPE * M * np.log(10)
    rho = np.exp(-(2.0 / _ALPHA) * ((r / _R_M2) ** _ALPHA - 1.0))
    return (_C0 / _A0) * dN_dlog10M * rho


def erkal_nsub(r_eval, log10M_min, log10M_max, n_pts=200):
    """Integrate Erkal dn/dlog10M over log10M at each r in r_eval."""
    log10M_arr = np.linspace(log10M_min, log10M_max, n_pts)
    return np.array([
        np.trapezoid(erkal_dn_dlog10M(float(r), log10M_arr), log10M_arr)
        for r in r_eval
    ])


# ---------------------------------------------------------------------------
# KDE-based interpolator
# ---------------------------------------------------------------------------
def build_subhalo_interpolator(
    xyz, msub,
    n_r_grid=100,
    n_m_grid=60,
    bw_factor=1.0,
):
    """
    Build a smooth 2D interpolator for dn/dlog10M(r, log10M) via KDE.

    Parameters
    ----------
    xyz       : (N, 3) float array, galactocentric positions [kpc]
    msub      : (N,)   float array, subhalo masses [Msun]
    n_r_grid  : number of evaluation points along log10r
    n_m_grid  : number of evaluation points along log10M
    bw_factor : scalar multiplier on Scott's bandwidth (< 1 → narrower,
                > 1 → wider smoothing); default 1.0

    Returns
    -------
    interpolator   : JAX RegularGridInterpolator for dn/dlog10M(r, log10M)
    r_centers      : 1D array  (length n_r_grid)  physical r [kpc]
    log10M_centers : 1D array  (length n_m_grid)  log10(M/Msun)
    dn_dlog10M_grid: 2D array  shape (n_r_grid, n_m_grid)
    """
    r      = np.sqrt(np.sum(xyz ** 2, axis=1))
    log10r = np.log10(np.clip(r, 1e-3, None))
    log10M = np.log10(msub)
    N_total = len(r)

    # --- NEW: Reflection Method for Boundary Bias ---
    # Identify the hard boundary (the minimum mass resolution limit)
    log10M_bound = log10M.min() 
    
    # Mirror the masses across the boundary
    log10M_mirrored = 2.0 * log10M_bound - log10M
    
    # Augment the dataset (radii stay the same, masses are duplicated and mirrored)
    log10r_aug = np.concatenate([log10r, log10r])
    log10M_aug = np.concatenate([log10M, log10M_mirrored])

    # --- KDE in (log10r, log10M) space (Fit on augmented data) ---
    kde = gaussian_kde(
        np.vstack([log10r_aug, log10M_aug]),
        bw_method=lambda kde_obj: bw_factor * kde_obj.scotts_factor(),
    )

    # --- Evaluation grid in log10-space ---
    margin_r = 0.05 * (log10r.max() - log10r.min())
    margin_m = 0.05 * (log10M.max() - log10M.min())

    log10r_grid = np.linspace(log10r.min() - margin_r,
                               log10r.max() + margin_r, n_r_grid)
    log10M_grid = np.linspace(log10M.min() - margin_m,
                               log10M.max() + margin_m, n_m_grid)

    log10r_2d, log10M_2d = np.meshgrid(log10r_grid, log10M_grid, indexing="ij")
    pts = np.vstack([log10r_2d.ravel(), log10M_2d.ravel()])

    pdf_flat = kde(pts)
    pdf_2d   = pdf_flat.reshape(n_r_grid, n_m_grid)

    # --- Convert PDF → physical number density ---
    r_grid = 10.0 ** log10r_grid
    
    # IMPORTANT: Multiply by 2.0 here!
    # Because we doubled the dataset, the KDE normalizes the PDF over both the 
    # real and mirrored domains. Only half the probability mass is in our real domain.
    dn_dlog10M_grid = (
        2.0 * N_total * pdf_2d
        / (4.0 * np.pi * r_grid[:, np.newaxis] ** 3 * np.log(10.0))
    )
    dn_dlog10M_grid = np.clip(dn_dlog10M_grid, 0.0, None)

    # # --- KDE in (log10r, log10M) space ------------------------------------
    # kde = gaussian_kde(
    #     np.vstack([log10r, log10M]),
    #     bw_method=lambda kde_obj: bw_factor * kde_obj.scotts_factor(),
    # )

    # # --- Evaluation grid in log10-space -----------------------------------
    # # Extend slightly beyond data range so the interpolator has safe margins.
    # margin_r = 0.05 * (log10r.max() - log10r.min())
    # margin_m = 0.05 * (log10M.max() - log10M.min())

    # log10r_grid = np.linspace(log10r.min() - margin_r,
    #                            log10r.max() + margin_r, n_r_grid)
    # log10M_grid = np.linspace(log10M.min() - margin_m,
    #                            log10M.max() + margin_m, n_m_grid)

    # log10r_2d, log10M_2d = np.meshgrid(log10r_grid, log10M_grid, indexing="ij")
    # pts = np.vstack([log10r_2d.ravel(), log10M_2d.ravel()])

    # # p(log10r, log10M)  [units: per log10r per log10M]
    # pdf_flat = kde(pts)
    # pdf_2d   = pdf_flat.reshape(n_r_grid, n_m_grid)

    # # Convert PDF → physical number density:
    # #   dn/dlog10M(r, log10M) = N_total * p(log10r, log10M) / (4π r³ ln10)
    # r_grid = 10.0 ** log10r_grid
    # dn_dlog10M_grid = (
    #     N_total * pdf_2d
    #     / (4.0 * np.pi * r_grid[:, np.newaxis] ** 3 * np.log(10.0))
    # )
    # dn_dlog10M_grid = np.clip(dn_dlog10M_grid, 0.0, None)

    # --- Build JAX interpolator on (r, log10M) ----------------------------
    interpolator = RegularGridInterpolator(
        (jnp.array(r_grid), jnp.array(log10M_grid)),
        jnp.array(dn_dlog10M_grid),
        bounds_error=False,
        fill_value=0.0,
    )
    return interpolator, r_grid, log10M_grid, dn_dlog10M_grid


# ---------------------------------------------------------------------------
# Integrate interpolator over log10M → nsub(r)
# ---------------------------------------------------------------------------
def compute_nsub_from_interp(interp, r_eval, log10M_min, log10M_max, n_pts=200):
    log10M_vals = jnp.linspace(log10M_min, log10M_max, n_pts)

    def nsub_at_r(r):
        r_arr = jnp.full_like(log10M_vals, r)
        pts   = jnp.stack([r_arr, log10M_vals], axis=-1)
        return trapezoid(interp(pts), log10M_vals)

    return jax.vmap(nsub_at_r)(r_eval)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Build smooth Galacticus interpolators (KDE) for all trees"
    )
    parser.add_argument("--fits",       default="data/galacticus_nodisk_alltrees_subhalos.fits")
    parser.add_argument("--outdir",     default="data",    help="Directory for saved interpolators")
    parser.add_argument("--figdir",     default="figures", help="Directory for saved figures")
    parser.add_argument("--rcut",       type=float, default=500.0,
                        help="Galactocentric radius cut [kpc]")
    parser.add_argument("--n_r_grid",   type=int,   default=100,
                        help="KDE evaluation points along log10r (default: 100)")
    parser.add_argument("--n_m_grid",   type=int,   default=60,
                        help="KDE evaluation points along log10M (default: 60)")
    parser.add_argument("--bw_factor",  type=float, default=2.0,
                        help="Bandwidth multiplier on Scott's rule (default: 2.0); "
                             "decrease for sharper features, increase to smooth more")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    print(f"Loading {args.fits} ...")
    data     = Table.read(args.fits, format="fits")
    tree_ids = np.unique(np.array(data["tree"]))
    print(f"Found {len(tree_ids)} trees: {tree_ids}\n")

    r_eval  = jnp.logspace(np.log10(2.0), np.log10(args.rcut), 80)
    colors  = plt.cm.tab20(np.linspace(0, 1, len(tree_ids)))

    fig_all, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_nsub, ax_ratio = axes
    ax_nsub.set_title("nsub(r): all trees vs Erkal+2016")
    ax_ratio.set_title(r"nsub ratio: Galacticus / Erkal+2016")

    for color, tree_id in zip(colors, tree_ids):
        mask = np.array(data["tree"]) == tree_id
        sub  = data[mask]

        x    = np.array(sub["x"],    dtype=float)
        y    = np.array(sub["y"],    dtype=float)
        z    = np.array(sub["z"],    dtype=float)
        msub = np.array(sub["mass"], dtype=float)

        xyz   = np.vstack([x, y, z]).T
        r_all = np.sqrt(np.sum(xyz ** 2, axis=1))
        in_cut = r_all < args.rcut
        xyz   = xyz[in_cut]
        msub  = msub[in_cut]
        print(f"Tree {tree_id:2d}: {int(in_cut.sum()):5d} subhalos within {args.rcut} kpc")

        interp, r_grid, log10M_grid, grid = build_subhalo_interpolator(
            xyz, msub,
            n_r_grid=args.n_r_grid,
            n_m_grid=args.n_m_grid,
            bw_factor=args.bw_factor,
        )

        # Save interpolator
        out_path = os.path.join(args.outdir, f"galacticus_interp_tree{tree_id}.npy")
        np.save(out_path, interp)
        print(f"           saved -> {out_path}")

        log10M_min = float(log10M_grid.min())
        log10M_max = float(log10M_grid.max())

        nsub_tree  = np.array(compute_nsub_from_interp(interp, r_eval, log10M_min, log10M_max))
        nsub_erkal = erkal_nsub(r_eval, log10M_min, log10M_max)
        ratio      = np.where(nsub_erkal > 0, nsub_tree / nsub_erkal, np.nan)

        label = f"Tree {tree_id}"
        ax_nsub.plot(r_eval, nsub_tree, color=color, lw=1.0, alpha=0.8, label=label)
        ax_ratio.plot(r_eval, ratio,    color=color, lw=1.0, alpha=0.8, label=label)

        # ---- Per-tree figure ------------------------------------------------
        fig_i, ax_i = plt.subplots(figsize=(6, 4))
        ax_i.plot(r_eval, nsub_erkal, color="r",         lw=2.0, label="Erkal+2016 (Via Lactea II)")
        ax_i.plot(r_eval, nsub_tree,  color="steelblue", lw=1.8, label=f"Galacticus tree {tree_id}")
        ax_i.set_xscale("log")
        ax_i.set_yscale("log")
        ax_i.set_xlabel("r [kpc]", fontsize=13)
        ax_i.set_ylabel(r"$n_\mathrm{sub}\ [\mathrm{kpc}^{-3}]$", fontsize=13)
        ax_i.legend(fontsize=11)
        ax_i.tick_params(axis="both", which="major", labelsize=11, length=6)
        ax_i.tick_params(axis="both", which="minor", length=3)
        ax_i.set_title(f"Galacticus tree {tree_id} vs Erkal+2016  (KDE bw×{args.bw_factor})", fontsize=11)
        fig_i.tight_layout()
        fig_path_i = os.path.join(args.figdir, f"nsub_tree{tree_id}_vs_erkal.pdf")
        fig_i.savefig(fig_path_i)
        plt.close(fig_i)
        print(f"           figure -> {fig_path_i}\n")

    # Erkal reference line on combined plot
    log10M_min_ref, log10M_max_ref = 6.0, 10.0
    nsub_erkal_ref = erkal_nsub(r_eval, log10M_min_ref, log10M_max_ref)
    ax_nsub.plot(r_eval, nsub_erkal_ref, color="k", lw=2.5,
                 ls="--", label="Erkal+2016", zorder=10)
    ax_ratio.axhline(1.0, color="k", lw=2.0, ls="--", label="Erkal+2016")

    for ax in (ax_nsub, ax_ratio):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("r [kpc]", fontsize=13)
        ax.tick_params(axis="both", which="major", labelsize=11, length=6)
        ax.tick_params(axis="both", which="minor", length=3)
        ax.legend(fontsize=7, ncol=2)

    ax_nsub.set_ylabel(r"$n_\mathrm{sub}\ [\mathrm{kpc}^{-3}]$", fontsize=13)
    ax_ratio.set_ylabel(
        r"$n_\mathrm{sub}^\mathrm{Gal}\ /\ n_\mathrm{sub}^\mathrm{Erkal}$", fontsize=13
    )
    ax_ratio.set_yscale("linear")

    fig_all.tight_layout()
    fig_path_all = os.path.join(args.figdir, "nsub_all_trees_vs_erkal.pdf")
    fig_all.savefig(fig_path_all)
    plt.close(fig_all)
    print(f"Combined figure -> {fig_path_all}")
    print("Done.")


if __name__ == "__main__":
    main()
