#%%
# ==========================================
# V/Vmax of every comparison
# ==========================================
import csv
from itertools import combinations
import numpy as np
import healpy as hp
from tqdm import tqdm
import functions as fn
from config import (intensity, polarization, nside_out, fwhm_list, fiducial_fwhm, path_results, latitude_cuts_deg,
                    sigma_max_deg, common_south, n_real, nside_local)

npix = hp.nside2npix(nside_out)
surveys = list(intensity)
pol_maps = list(polarization)
sig_maps = [f'SIG_{survey}' for survey in surveys]
b_maps = [f'B_{pol_map}' for pol_map in pol_maps]
sig_vs_b = [(sig, b) for sig in sig_maps for b in b_maps]
sig_vs_sig = list(combinations(sig_maps, 2)) # every pair of intensity maps

# ------------------------------------------
# Latitude and superpixel of every pixel
# ------------------------------------------
theta, lon = hp.pix2ang(nside_out, np.arange(npix)) # colatitude, longitude [rad]
abs_b = np.abs(90.0 - np.degrees(theta))
superpixel = hp.ang2pix(nside_local, theta, lon) # for the local V/Vmax maps

#%%
rows = []
for fwhm in fwhm_list:
    folder = path_results + f'fwhm{fwhm:.1f}/'

    # ------------------------------------------
    # Data, noise and masks at this FWHM_end
    # ------------------------------------------
    data, noise = {}, {}
    for survey in surveys:
        d = np.load(intensity[survey]['products'] + f'fwhm{fwhm:.1f}/{survey}_signal.npz')
        data[f'SIG_{survey}'] = d[f'{survey}_gl'].astype(np.float64), d[f'{survey}_gb'].astype(np.float64)
        file = intensity[survey]['products'] + f'noise/I_{survey}_fwhm{fwhm:.1f}.npy'
        noise[f'SIG_{survey}'] = np.ascontiguousarray(np.load(file, mmap_mode='r')[:n_real])
    for pol_map in pol_maps:
        d = np.load(polarization[pol_map]['products'] + f'fwhm{fwhm:.1f}/{pol_map}_signal.npz')
        data[f'B_{pol_map}'] = d[f'{pol_map}_Q'].astype(np.float64), d[f'{pol_map}_U'].astype(np.float64)
        file = polarization[pol_map]['products'] + f'noise/P_{pol_map}_fwhm{fwhm:.1f}.npy'
        noise[f'B_{pol_map}'] = np.ascontiguousarray(np.load(file, mmap_mode='r')[:n_real])
    masks = dict(np.load(folder + 'masks.npz'))
    south = {sigma_max: np.logical_and.reduce([masks[f'SIG_{survey}_s{sigma_max:g}'] for survey in common_south])
             for sigma_max in sigma_max_deg} # the sky where every southern survey is good
    phi_maps, local_maps = {}, {}

    for map_1, map_2 in tqdm(sig_vs_b + sig_vs_sig, desc=f'FWHM_end = {fwhm:.1f} deg'):
        name = f'{map_1}__{map_2}'

        # ------------------------------------------
        # Masks of the comparison: own (both maps) and, for the southern SIGs vs B, common_south (the same sky for all)
        # ------------------------------------------
        comparison_masks = {}
        for sigma_max in sigma_max_deg:
            s = f'_s{sigma_max:g}'
            comparison_masks['own', sigma_max] = masks[map_1 + s] & masks[map_2 + s]
            if (map_1, map_2) in sig_vs_b and map_1[4:] in common_south:
                comparison_masks['common_south', sigma_max] = south[sigma_max] & masks[map_2 + s]
        selections = [] # (what it is, True/False map): every mask with every latitude cut
        for (kind, sigma_max), mask in comparison_masks.items():
            for b_min in latitude_cuts_deg:
                label = dict(sigma_max_deg=sigma_max, b_min=b_min, mask=kind)
                selections.append((label, mask & (abs_b >= b_min)))

        # ------------------------------------------
        # Angle between the two maps, on the data and on data + noise realisation k
        # ------------------------------------------
        phi = fn.relative_angle(*fn.orientation(map_1, *data[map_1], polarization),
                                *fn.orientation(map_2, *data[map_2], polarization))
        phi_maps[name] = phi.astype(np.float32)

        pixels = np.where(np.any([mask for _, mask in selections], axis=0))[0] # the pixels in at least one mask
        if pixels.size == 0:
            continue
        cos2phi = np.cos(2 * phi[pixels])
        cos2phi_mc = np.empty((pixels.size, n_real)) # one column per realisation
        x1, y1 = [a[pixels] for a in data[map_1]]
        x2, y2 = [a[pixels] for a in data[map_2]]
        for k in range(n_real): # realisation k of one map goes with realisation k of the other
            n1, n2 = noise[map_1][k][:, pixels], noise[map_2][k][:, pixels]
            phi_k = fn.relative_angle(*fn.orientation(map_1, x1 + n1[0], y1 + n1[1], polarization),
                                      *fn.orientation(map_2, x2 + n2[0], y2 + n2[1], polarization))
            cos2phi_mc[:, k] = np.cos(2 * phi_k)

        # ------------------------------------------
        # V/Vmax in every mask, on the data and on every realisation
        # ------------------------------------------
        for label, mask in selections:
            in_mask = mask[pixels] # True/False for each of the pixels
            n_pix = in_mask.sum()
            if n_pix == 0:
                continue
            vvmax = cos2phi[in_mask].mean()
            vvmax_mc = cos2phi_mc[in_mask].mean(axis=0) # one value per realisation
            rows.append(dict(map1=map_1, map2=map_2, fwhm=fwhm, **label, n_pix=n_pix, vvmax=vvmax,
                             sigma_noise=vvmax_mc.std()))

        # ------------------------------------------
        # Local V/Vmax maps: V/Vmax in every superpixel (own mask, no latitude cut), one for each sigma_max
        # ------------------------------------------
        superpixel_of = superpixel[pixels] # the superpixel of each of the pixels
        for sigma_max in sigma_max_deg:
            in_mask = comparison_masks['own', sigma_max][pixels]
            local = np.full(hp.nside2npix(nside_local), hp.UNSEEN) # UNSEEN: no pixel of the mask in the superpixel
            for i in np.unique(superpixel_of[in_mask]):
                local[i] = cos2phi[in_mask & (superpixel_of == i)].mean()
            local_maps[name + f'_s{sigma_max:g}'] = local

    np.savez(folder + 'phi.npz', **phi_maps)
    np.savez(folder + 'local_vvmax.npz', **local_maps)
    del noise

#%%
# ------------------------------------------
# Save
# ------------------------------------------
with open(path_results + 'summary.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'{len(rows)} rows in {path_results}summary.csv')

# SIG vs B at the fiducial FWHM_end and sigma_max, own mask, no latitude cut
for row in rows:
    if (row['fwhm'] == fiducial_fwhm and row['mask'] == 'own' and row['sigma_max_deg'] == sigma_max_deg[0]
            and row['b_min'] == 0.0 and row['map2'].startswith('B_')):
        print(f"{row['map1']} vs {row['map2']}: N = {row['n_pix']}, V/Vmax = {row['vvmax']:+.3f} +- {row['sigma_noise']:.3f} (noise)")
