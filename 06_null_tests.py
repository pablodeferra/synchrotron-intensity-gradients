#%%
# ==========================================
# Null tests: SIG vs B with B moved over another part of the sky
# ==========================================
import csv
import numpy as np
import healpy as hp
from tqdm import tqdm
import functions as fn
from config import (intensity, polarization, nside_out, nside_pol, fwhm_list, path_results, latitude_cuts_deg,
                    sigma_max_deg)

npix = hp.nside2npix(nside_out)
lmax = 3 * nside_pol - 1
surveys = list(intensity)
pol_maps = list(polarization)
shifts_deg = np.arange(0, 360, 30) # 0 = B as it is
mirrors = ['l', 'b', 'lb'] # l -> -l, b -> -b, both (a 180 deg rotation about the axis through the Galactic centre)

# ------------------------------------------
# Latitude of every pixel, and where it comes from after each mirror
# ------------------------------------------
theta, lon = hp.pix2ang(nside_out, np.arange(npix)) # colatitude, longitude [rad]
abs_b = np.abs(90.0 - np.degrees(theta))
mirror_source = {kind: fn.mirror_pixels(nside_out, kind) for kind in mirrors}

#%%
rows = []
for fwhm in tqdm(fwhm_list, desc='FWHM_end'):
    folder = path_results + f'fwhm{fwhm:.1f}/'
    masks = dict(np.load(folder + 'masks.npz'))

    # ------------------------------------------
    # Orientation of every SIG
    # ------------------------------------------
    orientation_I = {}
    for survey in surveys:
        d = np.load(intensity[survey]['products'] + f'fwhm{fwhm:.1f}/{survey}_signal.npz')
        orientation_I[survey] = fn.orientation_from_gradient(d[f'{survey}_gl'].astype(np.float64),
                                                             d[f'{survey}_gb'].astype(np.float64))

    for pol_map in pol_maps:
        d = np.load(polarization[pol_map]['products'] + f'fwhm{fwhm:.1f}/{pol_map}_signal.npz')
        Q, U = d[f'{pol_map}_Q'].astype(np.float64), d[f'{pol_map}_U'].astype(np.float64)

        # ------------------------------------------
        # B moved
        # ------------------------------------------
        moved = []
        for dl in shifts_deg:
            if dl == 0:
                Q_moved, U_moved = Q, U
            else: # rotation about the Galactic pole in harmonic space (exact): B moves by +dl in longitude
                rotator = hp.Rotator(rot=(-dl, 0, 0), deg=True)
                _, Q_moved, U_moved = rotator.rotate_map_alms([np.zeros_like(Q), Q, U], lmax=lmax, use_pixel_weights=False)
            moved.append(('longitude', str(dl), Q_moved, U_moved, hp.ang2pix(nside_out, theta, lon - np.radians(dl))))
        for kind in mirrors:
            source = mirror_source[kind]
            sign = -1.0 if kind in ('l', 'b') else 1.0 # a reflection reverses the angles (U -> -U), the rotation 'lb' does not
            moved.append(('mirror', kind, Q[source], sign * U[source], source))

        # ------------------------------------------
        # V/Vmax of every SIG vs every moved B
        # ------------------------------------------
        for test, move, Q_moved, U_moved, source in moved:
            orientation_P = fn.orientation_from_qu(Q_moved, U_moved, polarization[pol_map]['cosmo_convention'])
            for survey in surveys:
                cos2phi = np.cos(2 * fn.relative_angle(*orientation_I[survey], *orientation_P))
                for sigma_max in sigma_max_deg:
                    s = f'_s{sigma_max:g}'
                    mask_both = masks[f'SIG_{survey}' + s] & masks[f'B_{pol_map}' + s][source] # the mask of B moves with B
                    for b_min in latitude_cuts_deg:
                        mask = mask_both & (abs_b >= b_min)
                        if mask.any():
                            rows.append(dict(map1=f'SIG_{survey}', map2=f'B_{pol_map}', fwhm=fwhm, sigma_max_deg=sigma_max,
                                             b_min=b_min, test=test, move=move, n_pix=int(mask.sum()),
                                             vvmax=cos2phi[mask].mean()))

#%%
# ------------------------------------------
# Save
# ------------------------------------------
with open(path_results + 'null_tests.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'{len(rows)} rows in {path_results}null_tests.csv')
