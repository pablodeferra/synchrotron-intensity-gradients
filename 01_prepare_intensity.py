#%%
# ==========================================
# Prepare every intensity map
# ==========================================
import os
import numpy as np
import healpy as hp
import functions as fn
from config import intensity, nside_out, nside_pol, apo_deg, map2alm_iter

lmax = 3 * nside_pol - 1
surveys = list(intensity) # or only some of them, e.g. ['STAPS', 'GMIMS-HBN']

#%%
for survey in surveys:
    settings = intensity[survey]
    folder = settings['products']
    os.makedirs(folder, exist_ok=True)

    # ------------------------------------------
    # Read the map
    # ------------------------------------------
    I, sigma_I, valid = fn.read_intensity(settings)
    nside = hp.npix2nside(I.size)

    # ------------------------------------------
    # Fill the holes inside the footprint
    # ------------------------------------------
    outside, holes = fn.split_missing(valid, nside, settings.get('outside_pole', 'N'))
    footprint = ~outside
    I = fn.inpaint(I, holes, nside)

    # ------------------------------------------
    # a_lm of the map
    # ------------------------------------------
    apodization = fn.apodize(footprint, apo_deg)
    I_mean = I[footprint].mean() # NOTES.md (1)
    alm = hp.map2alm((I - I_mean) * apodization, lmax=lmax, iter=map2alm_iter)
    np.save(folder + f'{survey}_alm.npy', alm)

    # ------------------------------------------
    # Footprint and distances for the masks
    # ------------------------------------------
    outside_256 = hp.ud_grade(outside.astype(np.float64), 256) > 0.5 # NOTES.md (2)
    np.savez(folder + f'{survey}_geometry.npz',
             inside=hp.ud_grade(footprint.astype(np.float64), nside_out) > 0.5,
             d_edge=fn.distance_to(outside_256, 256, nside_out),
             d_hole=fn.distance_to(holes, nside, nside_out),
             I_mean=I_mean)

    print(f'{survey}: footprint {footprint.mean():.1%} of the sky, {holes.sum()} hole pixels, <I> = {I_mean:.3f} K')

    # ------------------------------------------
    # Input of the noise realisations (not BeyondPlanck: its noise comes from the Gibbs samples)
    # ------------------------------------------
    if sigma_I is not None:
        np.savez(folder + f'{survey}_noise_input.npz',
                 var=np.where(valid, sigma_I**2, 0.0).astype(np.float32),
                 apodization=apodization.astype(np.float32),
                 nside_native=nside)
        print(f'{survey}: median sigma_I = {1e3 * np.median(sigma_I[valid]):.1f} mK')
