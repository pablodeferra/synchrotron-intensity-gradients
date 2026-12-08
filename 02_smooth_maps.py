#%%
# ==========================================
# Smooth every map to the same resolution
# ==========================================
import os
import numpy as np
import healpy as hp
import functions as fn
from config import intensity, polarization, nside_out, nside_pol, fwhm_list, taper_lstart_frac

lmax = 3 * nside_pol - 1

#%%
# ------------------------------------------
# Intensity maps
# ------------------------------------------
for survey in intensity:
    folder = intensity[survey]['products']
    alm = np.load(folder + f'{survey}_alm.npy')
    for fwhm in fwhm_list:
        F_l = fn.smoothing_filter(intensity[survey]['beam_fwhm_arcmin'], fwhm, lmax, nside_out, taper_lstart_frac) # NOTES.md (3)
        I, grad_l, grad_b = fn.smoothed_map_and_gradient(alm, F_l, nside_out)
        os.makedirs(folder + f'fwhm{fwhm:.1f}', exist_ok=True)
        np.savez(folder + f'fwhm{fwhm:.1f}/{survey}_signal.npz',
                 **{f'{survey}_I': I.astype(np.float32), # smoothed I - <I> [K]
                    f'{survey}_gl': grad_l.astype(np.float32), # dI/dl [K/deg]
                    f'{survey}_gb': grad_b.astype(np.float32)}) # dI/db [K/deg]
    print(f'{survey}: smoothed to {fwhm_list} deg')

#%%
# ------------------------------------------
# Roke's Q, U
# ------------------------------------------
settings = polarization['full']
folder = settings['products']
for fwhm in fwhm_list:
    file = settings['maps'].format(fwhm=f'{fwhm:.1f}'.replace('.', 'p'))
    Q, U = fn.read_polarization(file, settings['cosmo_convention'])
    os.makedirs(folder + f'fwhm{fwhm:.1f}', exist_ok=True)
    np.savez(folder + f'fwhm{fwhm:.1f}/full_signal.npz', full_Q=Q.astype(np.float32), full_U=U.astype(np.float32))
print(f'full: Q, U at {fwhm_list} deg')

#%%
# ------------------------------------------
# Delabrouille's Q, U
# ------------------------------------------
settings = polarization['Delabrouille']
folder = settings['products']
alm_e, alm_b = fn.read_eb_alm(settings['alm'], lmax)
for fwhm in fwhm_list:
    F_l = fn.smoothing_filter(settings['beam_fwhm_arcmin'], fwhm, lmax, nside_out, taper_lstart_frac, pol=True)
    Q, U = fn.qu_from_eb_alm(hp.almxfl(alm_e, F_l), hp.almxfl(alm_b, F_l), nside_out)
    os.makedirs(folder + f'fwhm{fwhm:.1f}', exist_ok=True)
    np.savez(folder + f'fwhm{fwhm:.1f}/Delabrouille_signal.npz',
             Delabrouille_Q=Q.astype(np.float32), Delabrouille_U=U.astype(np.float32))
print(f'Delabrouille: Q, U at {fwhm_list} deg')
