#%%
# ==========================================
# Noise realisations of every map
# ==========================================
import os
import numpy as np
import healpy as hp
from tqdm import tqdm
import functions as fn
from config import intensity, polarization, n_real, seed, nside_out, nside_pol, fwhm_list, taper_lstart_frac

lmax = 3 * nside_pol - 1
npix = hp.nside2npix(nside_out)

#%%
# ------------------------------------------
# Intensity maps with Gaussian noise
# ------------------------------------------
surveys = ['CHIPASS', 'SPASS', 'Haslam', 'Reich', 'STAPS', 'GMIMS-HBN'] # every intensity map but BeyondPlanck

for survey in surveys:
    settings = intensity[survey]
    folder = settings['products']
    os.makedirs(folder + 'noise', exist_ok=True)

    noise_input = np.load(folder + f'{survey}_noise_input.npz')
    rms = fn.beam_noise_rms(noise_input['var'], noise_input['apodization'], settings['beam_fwhm_arcmin'])
    beam = hp.gauss_beam(np.radians(settings['beam_fwhm_arcmin'] / 60.0), lmax=lmax)
    rng = np.random.default_rng([seed, settings['noise_stream']]) # NOTES.md (5)

    filters = {fwhm: fn.smoothing_filter(settings['beam_fwhm_arcmin'], fwhm, lmax, nside_out, taper_lstart_frac)
               for fwhm in fwhm_list}
    out = {fwhm: np.lib.format.open_memmap(folder + f'noise/I_{survey}_fwhm{fwhm:.1f}.npy', mode='w+',
                                           dtype=np.float32, shape=(n_real, 2, npix))
           for fwhm in fwhm_list} # written realisation by realisation as they do not fit in memory

    for k in tqdm(range(n_real), desc=survey):
        alm = hp.map2alm(rng.standard_normal(rms.size) * rms, lmax=lmax, iter=0)
        alm = hp.almxfl(alm, beam) # NOTES.md (4)
        for fwhm in fwhm_list:
            _, out[fwhm][k, 0], out[fwhm][k, 1] = fn.smoothed_map_and_gradient(alm, filters[fwhm], nside_out)
    for array in out.values():
        array.flush()

#%%
# ------------------------------------------
# BeyondPlanck
# ------------------------------------------
settings = intensity['BeyondPlanck']
folder = settings['products']
os.makedirs(folder + 'noise', exist_ok=True)

samples = np.load(settings['noise']['samples_file'], mmap_mode='r')[:, :(lmax + 1)**2] # Commander real a_lm, one row per sample
mean = samples.mean(axis=0, dtype=np.float64) # mean of all the stored samples
step = len(samples) // n_real # 5: every 5th sample of each chain, spread over the whole chain
used = np.flatnonzero((np.arange(len(samples)) // 4) % step == 0)[:n_real] # sample k = 4 j + (chain - 1)
beam = hp.gauss_beam(np.radians(settings['noise']['samples_beam_arcmin'] / 60.0), lmax=lmax)

filters = {fwhm: fn.smoothing_filter(settings['beam_fwhm_arcmin'], fwhm, lmax, nside_out, taper_lstart_frac)
           for fwhm in fwhm_list}
out = {fwhm: np.lib.format.open_memmap(folder + f'noise/I_BeyondPlanck_fwhm{fwhm:.1f}.npy', mode='w+',
                                       dtype=np.float32, shape=(n_real, 2, npix))
       for fwhm in fwhm_list}

for k in tqdm(range(n_real), desc='BeyondPlanck'):
    alm = fn.commander_alm((samples[used[k]].astype(np.float64) - mean) * settings['unit_to_K'], lmax)
    alm = hp.almxfl(alm, beam)
    for fwhm in fwhm_list:
        _, out[fwhm][k, 0], out[fwhm][k, 1] = fn.smoothed_map_and_gradient(alm, filters[fwhm], nside_out)
for array in out.values():
    array.flush()

#%%
# ------------------------------------------
# Roke's Q, U noise
# ------------------------------------------
settings = polarization['full']
folder = settings['products']
os.makedirs(folder + 'noise', exist_ok=True)

for fwhm in tqdm(fwhm_list, desc='full (one file per FWHM_end)'):
    file = settings['noise'].format(fwhm=f'{fwhm:.1f}'.replace('.', 'p'))
    np.save(folder + f'noise/P_full_fwhm{fwhm:.1f}.npy', fn.read_polarization_noise(file, n_real)) # the first n_real of his 1000

#%%
# ------------------------------------------
# Delabrouille's Q, U noise
# ------------------------------------------
settings = polarization['Delabrouille']
folder = settings['products']
os.makedirs(folder + 'noise', exist_ok=True)

filters = {fwhm: fn.smoothing_filter(settings['beam_fwhm_arcmin'], fwhm, lmax, nside_out, taper_lstart_frac, pol=True)
           for fwhm in fwhm_list}
out = {fwhm: np.lib.format.open_memmap(folder + f'noise/P_Delabrouille_fwhm{fwhm:.1f}.npy', mode='w+',
                                       dtype=np.float32, shape=(n_real, 2, npix))
       for fwhm in fwhm_list}

for k in tqdm(range(n_real), desc='Delabrouille'):
    alm_e, alm_b = fn.read_eb_alm(settings['noise'].format(k=k + 1), lmax)
    for fwhm in fwhm_list:
        out[fwhm][k] = fn.qu_from_eb_alm(hp.almxfl(alm_e, filters[fwhm]), hp.almxfl(alm_b, filters[fwhm]), nside_out)
for array in out.values():
    array.flush()
