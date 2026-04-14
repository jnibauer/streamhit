"""
Example usage
python get_stats_production.py --m_hm 1e7 --output_name rates_wdm_7.pkl
"""

import argparse
import jax.numpy as jnp
import jax
import streamsculptor as ssc

jax.config.update("jax_enable_x64", True)

#from streamsculptor.subhalostatistics import RateCalculator
from subhalostatistics_v2 import RateCalculator 


import astropy.coordinates as coord

from astropy import table
import astropy.units as u
import numpy as np
from scipy.interpolate import interp1d
import tqdm as tqdm
import glob
import os
from streamframe import streamframe as sf
import pickle
import diffrax


parser = argparse.ArgumentParser(description="Calculate stream encounter rates with configurable DM parameters.")

parser.add_argument("--m_hm", type=float, default=0.0, 
                    help="Half-mode mass for WDM/suppression models (default: 0.0 for CDM)")
parser.add_argument("--b_max_fac", type=float, default=5.0, 
                    help="Impact parameter factor (default: 5.0)")
parser.add_argument("--output_dir", type=str, default="stats", 
                    help="Directory to save the results (default: 'stats')")
parser.add_argument("--output_name", type=str, default="stream_encounter_rates.pkl", 
                    help="Filename for the saved pickle (default: 'stream_encounter_rates.pkl')")
parser.add_argument("--input_path", type=str, default="data/orbits/fits_v/*.pkl",
                    help="Glob path to the input pickle files (default: 'data/orbits/fits/*.pkl')")
parser.add_argument("--interp_path", type=str, default="data/galacticus_interp.npy",
                    help="Path to the Galacticus interpolator .npy file (default: 'data/galacticus_interp.npy')")

parser.add_argument("--sigma", type=float, default=180.0*(u.km/u.s).to(u.kpc/u.Myr), 
                    help="Velocity dispersion for subhalo encounters in kpc/Myr (default: 180 km/s)")

args = parser.parse_args()
# Ensure output directory exists
if not os.path.exists(args.output_dir):
    os.makedirs(args.output_dir)
print('loading in pot')
pot = ssc.potential.MW_LMC_Potential(units=ssc.usys)#GalaMilkyWayPotential(units=ssc.usys)#MW_LMC_Potential
print('done loading pot')
#MW_LMC_Potential(units=ssc.usys)
interp_func = np.load(args.interp_path, allow_pickle=True).item()

# 1. Define the path (make sure the 'fits' folder name in your path matches your local setup)
path = args.input_path 
#'orbits/fits/*.pkl'
files = glob.glob(path)

ics_table = table.Table.read('data/ics_withlmc.csv', format='csv')


print(f"Found {len(files)} pickle files.")

def get_prog_and_length(data):
    """
    Estimate the 6d progenitor location and the physical length of the 
    stream segment based on the phi1 range of the data.
    """
    # 1. Coordinate transformations
    phi1_orb = data['orbit_fr'].phi1.value
    phi2_orb =  data['orbit_fr'].phi2.value
    galcen = data['orbit_fr'].transform_to(coord.Galactocentric())
    
    # Cartesian positions and velocities (N, 3)
    cart_orb = galcen.cartesian.xyz.T.value           # kpc
    vel_orb = galcen.velocity.d_xyz.T.to(u.kpc/u.Myr).value 
    all_orb_6d = np.hstack([cart_orb, vel_orb])       # (N, 6)

    # 2. Progenitor Estimation (Median Phi1)
    phi1_actual_data = data['c_fr'].phi1.value

    # Clip phi1_actual_data to take the 99% central range to avoid outliers
    # This is imporortant for some streams that have member stars way out there like C-19
    # We are making the choice to remove those far from the bulk.
    low = np.quantile(phi1_actual_data, 0.005)
    high = np.quantile(phi1_actual_data, 0.995)
    mask = (phi1_actual_data >= low) & (phi1_actual_data <= high)
    data['c_fr'] = data['c_fr'][mask]
    phi1_actual_data = data['c_fr'].phi1.value
    phi2_actual_data = data['c_fr'].phi2.value 

    orb_near_data_bool = (phi1_orb > phi1_actual_data.min()-1) & (phi1_orb < phi1_actual_data.max()+1) & (phi2_orb > phi2_actual_data.min()-2) & (phi2_orb < phi2_actual_data.max()+2)
    all_orb_6d = all_orb_6d[orb_near_data_bool]
    phi1_orb = phi1_orb[orb_near_data_bool]
    cart_orb = cart_orb[orb_near_data_bool]
    vel_orb = vel_orb[orb_near_data_bool]

    # get the midpoint of the stream:
    max_data = max(phi1_actual_data)
    min_data = min(phi1_actual_data)
    target_phi1 = (max_data + min_data) / 2.0
    
    #target_phi1 = np.mean(phi1_actual_data)

    
    
    idx = np.argmin(np.abs(phi1_orb - target_phi1))
    prog_loc_6d = all_orb_6d[idx]

    
    # Sort orbit to ensure monotonicity for interpolation
    sort_idx = np.argsort(phi1_orb)
    phi1_sorted = phi1_orb[sort_idx]
    cart_sorted = cart_orb[sort_idx]


    # 3. Physical Length Calculation
    # Define the data extent in phi1
    orb_min, orb_max = np.min(phi1_sorted), np.max(phi1_sorted)
    data_min, data_max = np.min(phi1_actual_data), np.max(phi1_actual_data)
    
    phi1_min, phi1_max = np.min(phi1_actual_data), np.max(phi1_actual_data)
    safe_min = max(phi1_min, orb_min)
    safe_max = min(phi1_max, orb_max)
    
    # Create a fine grid for arc length integration
    # 500 points is usually plenty for typical stream curvatures
    phi1_grid = np.linspace(safe_min, safe_max, num=500)
    interp_func = interp1d(phi1_sorted, cart_sorted, axis=0, kind='cubic')
    cart_grid = interp_func(phi1_grid)
    
    # Sum Euclidean distances between grid points
    
    diffs = np.diff(cart_grid, axis=0)
    segment_lengths = np.sqrt(np.sum(diffs**2, axis=1))
    total_length_kpc = np.sum(segment_lengths)

    return prog_loc_6d, total_length_kpc


# try three different t_age
t_age_arr = jnp.array([-1000.0, -2000.0, -3_000., -4_000., -5_000.0]) 
M_hm = args.m_hm
b_max_fac = args.b_max_fac
pbar = tqdm.tqdm(files, desc="Processing Streams")

results = {} 

for file_path in pbar:
    filename = os.path.basename(file_path)
    # get the name of the stream removing .pkl
    name = filename.replace('.pkl', '')
    ics_table_row = ics_table[ics_table['name'] == name]
    Msat = jnp.array(ics_table_row['m_prog'])

    try:
        with open(file_path, 'rb') as f:
            data = np.load(f, allow_pickle=True)

        prog_loc_6d, length_kpc = get_prog_and_length(data)
        
        best_match = None
        best_diff = np.inf

        # Pass 1: Find the t_age that produces a stream length closest to the data
        for t_age in t_age_arr:
            w0_jax = jnp.array(prog_loc_6d)
            
            # 1. Integrate back to formation time
            IC = pot.integrate_orbit(w0=w0_jax, t0=0.0, t1=t_age, ts=jnp.array([t_age])).ys[0]
            
            # 2. Integrate forward to present to get the full orbital history
            ts_orb = jnp.linspace(t_age, 0.0, 1000)
            orb = pot.integrate_orbit(w0=IC, t0=t_age, t1=0.0, ts=ts_orb)
            ts = jnp.linspace(t_age, 0.0, 4_000)
            
            l, t = pot.gen_stream_vmapped(prog_w0=IC, ts=ts, Msat=Msat, seed_num=239, solver=diffrax.Dopri8(), rtol=1e-8, atol=1e-8)
            stream = jnp.vstack([l,t])
            frame = sf.streamframe(stream, w0_jax).coordsfrom_fit(lr=1e-1)
            
            # Trim the extreme 99% of particles to avoid outliers dominating the length calculation
            phi1_low = np.quantile(frame['phi1'], 0.005)
            phi1_high = np.quantile(frame['phi1'], 0.995)
            mask = (frame['phi1'] >= phi1_low) & (frame['phi1'] <= phi1_high)
            
            # Calculate the length of the stream using only the central 90% of particles
            simulated_length = ssc.compute_stream_length(stream[mask], frame['phi1'][mask])
            
            # Once the simulated stream exceeds the observed length, favour the
            # longer (current) age and stop searching — no need to go further.
            if simulated_length > length_kpc:
                best_match = {
                    't_age': t_age,
                    'w0_jax': w0_jax,
                    'l': l,
                    't': t,
                    'ts_orb': ts_orb,
                    'orb': orb,
                    'length_today': simulated_length
                }
                break

            length_diff = np.abs(simulated_length - length_kpc)

            # Track the closest match for ages that are still under the data length
            if length_diff < best_diff:
                best_diff = length_diff
                best_match = {
                    't_age': t_age,
                    'w0_jax': w0_jax,
                    'l': l,
                    't': t,
                    'ts_orb': ts_orb,
                    'orb': orb,
                    'length_today': simulated_length
                }

        # Pass 2: Run the expensive calculations ONLY for the best matching t_age
        if best_match is not None:
            t_age = best_match['t_age']
            w0_jax = best_match['w0_jax']
            l = best_match['l']
            t = best_match['t']
            ts_orb = best_match['ts_orb']
            orb = best_match['orb']
            length_today = best_match['length_today']
            
            # Warn if even the best match is terribly off
            if length_today < 0.5 * length_kpc or length_today > 2.0 * length_kpc:
                tqdm.tqdm.write(f"Warning: For {filename}, the best t_age={t_age} gave length {length_today:.2f} kpc, which is still quite different from data length {length_kpc:.2f} kpc.")

            # Calculate oscillations based on the best stream
            length_osc = ssc.compute_length_oscillations(pot=pot, prog_today=w0_jax, 
                                                         first_stripped_lead=l[0], first_stripped_trail=t[0], 
                                                         length_today=length_today, t_age=jnp.abs(t_age))
            lengths_at_ts = jnp.interp(ts_orb, length_osc['ts'], length_osc['length_func'])

            # 3. Calculate orbital radii
            positions = orb.ys[:, :3] 
            radii = jnp.linalg.norm(positions, axis=1)
            
            r_peri = jnp.min(radii)
            r_apo = jnp.max(radii)
            r_now = radii[-1]

            # 4. Calculate Rates
            RC = RateCalculator(orbit=orb, t_age=jnp.abs(t_age), b_max_fac=b_max_fac, stream_length=lengths_at_ts, custom_interp=interp_func) 

            total_N = RC.N_encounter(log10M_min=6.0, log10M_max=9.0, M_hm=M_hm)
            decades = [RC.N_encounter(log10M_min=6.0, log10M_max=7.0, M_hm=M_hm), 
                       RC.N_encounter(log10M_min=7.0, log10M_max=8.0, M_hm=M_hm), 
                       RC.N_encounter(log10M_min=8.0, log10M_max=9.0, M_hm=M_hm)]

            # Save the single best result for this file
            results[filename] = [{
                't_age': float(t_age),
                'total_N': total_N,
                'decades': decades,
                'r_peri': float(r_peri),
                'r_apo': float(r_apo),
                'r_now': float(r_now),
                'length_kpc': float(length_today),
                'observed_length_kpc': float(length_kpc)
            }]

    except Exception as e:
        tqdm.tqdm.write(f"Error loading {filename}: {e}")

## Save results
save_path = os.path.join(args.output_dir, args.output_name)
with open(save_path, 'wb') as f:
    pickle.dump(results, f)

print(f"Done! Saved results to {save_path}")