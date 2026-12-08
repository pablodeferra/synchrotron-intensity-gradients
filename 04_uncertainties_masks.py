#%%
# ==========================================
# Uncertainty of the angle of every map, and its mask
# ==========================================
import os
import numpy as np
import healpy as hp
from tqdm import tqdm
import functions as fn
from config import (intensity, polarization, n_real, nside_out, fwhm_list, path_results, apo_deg, edge_k, hole_k,
                    b_max_deg, sigma_max_deg, sources)

npix = hp.nside2npix(nside_out)
surveys = list(intensity)
pol_maps = list(polarization)
block = 50 # realisations read from disk at once

# ------------------------------------------
# Latitude, sources and footprints
# ------------------------------------------
theta, _ = hp.pix2ang(nside_out, np.arange(npix))
abs_b = np.abs(90.0 - np.degrees(theta))
distance_sources = fn.distance_to_sources(sources, nside_out)
geometry = {survey: np.load(intensity[survey]['products'] + f'{survey}_geometry.npz') for survey in surveys}

#%%
for fwhm in fwhm_list:
    folder = path_results + f'fwhm{fwhm:.1f}/'
    os.makedirs(folder, exist_ok=True)

    # ------------------------------------------
    # Data and noise at this FWHM_end
    # ------------------------------------------
    data_I, data_P = {}, {}
    for survey in surveys:
        d = np.load(intensity[survey]['products'] + f'fwhm{fwhm:.1f}/{survey}_signal.npz')
        data_I[survey] = d[f'{survey}_gl'].astype(np.float64), d[f'{survey}_gb'].astype(np.float64)
    for pol_map in pol_maps:
        d = np.load(polarization[pol_map]['products'] + f'fwhm{fwhm:.1f}/{pol_map}_signal.npz')
        data_P[pol_map] = d[f'{pol_map}_Q'].astype(np.float64), d[f'{pol_map}_U'].astype(np.float64)

    noise_I = {survey: np.load(intensity[survey]['products'] + f'noise/I_{survey}_fwhm{fwhm:.1f}.npy', mmap_mode='r')
               for survey in surveys}
    noise_P = {pol_map: np.load(polarization[pol_map]['products'] + f'noise/P_{pol_map}_fwhm{fwhm:.1f}.npy', mmap_mode='r')
               for pol_map in pol_maps}

    # ------------------------------------------
    # Angle of every map on data + noise
    # ------------------------------------------
    sum_I = {survey: np.zeros((2, npix)) for survey in surveys}
    sum_P = {pol_map: np.zeros((2, npix)) for pol_map in pol_maps}

    for k0 in tqdm(range(0, n_real, block), desc=f'FWHM_end = {fwhm:.1f} deg'):
        block_I = {survey: np.asarray(noise_I[survey][k0:k0 + block]) for survey in surveys}
        block_P = {pol_map: np.asarray(noise_P[pol_map][k0:k0 + block]) for pol_map in pol_maps}
        for k in range(k0, min(k0 + block, n_real)):
            for survey in surveys:
                n_k = block_I[survey][k - k0].astype(np.float64)
                orientation = fn.orientation_from_gradient(data_I[survey][0] + n_k[0], data_I[survey][1] + n_k[1])
                sum_I[survey] += fn.doubled_angle(*orientation)
            for pol_map in pol_maps:
                n_k = block_P[pol_map][k - k0].astype(np.float64)
                orientation = fn.orientation_from_qu(data_P[pol_map][0] + n_k[0], data_P[pol_map][1] + n_k[1],
                                                     polarization[pol_map]['cosmo_convention'])
                sum_P[pol_map] += fn.doubled_angle(*orientation)

    # ------------------------------------------
    # Uncertainty of the angle
    # ------------------------------------------
    uncertainties = {}
    for survey in surveys:
        uncertainties[f'SIG_{survey}_sigma'] = fn.std_from_resultant(np.hypot(*sum_I[survey]) / n_real)
    for pol_map in pol_maps:
        uncertainties[f'B_{pol_map}_sigma'] = fn.std_from_resultant(np.hypot(*sum_P[pol_map]) / n_real)
    np.savez(folder + 'uncertainties.npz', **{key: value.astype(np.float32) for key, value in uncertainties.items()})

    # ------------------------------------------
    # Mask of every map
    # ------------------------------------------
    no_sources = np.ones(npix, dtype=bool)
    for name, (l, b, radius) in sources.items():
        no_sources &= distance_sources[name] >= radius + fwhm
    masks = {} # footprint: the sky the map can use before the cut in sigma (for the figures)
    for survey in surveys:
        g = geometry[survey]
        footprint = g['inside'] & (g['d_edge'] >= apo_deg + edge_k * fwhm) & (g['d_hole'] >= hole_k * fwhm)
        masks[f'SIG_{survey}_footprint'] = footprint & no_sources & (abs_b < b_max_deg)
        sigma = np.degrees(uncertainties[f'SIG_{survey}_sigma'])
        for sigma_max in sigma_max_deg:
            masks[f'SIG_{survey}_s{sigma_max:g}'] = masks[f'SIG_{survey}_footprint'] & (sigma <= sigma_max)
    for pol_map in pol_maps:
        masks[f'B_{pol_map}_footprint'] = no_sources & (abs_b < b_max_deg)
        sigma = np.degrees(uncertainties[f'B_{pol_map}_sigma'])
        for sigma_max in sigma_max_deg:
            masks[f'B_{pol_map}_s{sigma_max:g}'] = no_sources & (sigma <= sigma_max)
    np.savez(folder + 'masks.npz', **masks)
