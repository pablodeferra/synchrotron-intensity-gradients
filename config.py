# Settings of the SIGs analysis. Every program imports what it needs from here.

# ==========================================
# Which analysis
# ==========================================
mask_sources = False # True: bright sources masked; False: not masked. Keep False: the source mask must be changed (user, 2026-12-04)

# ==========================================
# Paths
# ==========================================
path_maps = '/media/pablo/cmb_ssd/maps/'
path_sigs = '/home/pablo/Desktop/Chalmers/SIGs/'

if mask_sources:
    path_results = path_sigs + 'results_sources_masked/'
else:
    path_results = path_sigs + 'results/'
path_figures = path_results + 'figures/'
path_latex = path_results + 'latex/' # the table and the numbers of the LaTeX report

# ==========================================
# Resolution and smoothing
# ==========================================
nside_out = 128 # Nside of the smoothed maps and of the statistics
fwhm_list = [1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] # FWHM_end [deg]
fiducial_fwhm = 3.0 # FWHM_end of the single-scale figures

taper_lstart_frac = 0.75 # cos^2 taper of the intensity filter, from 0.75 lmax to lmax
map2alm_iter = 3

# ==========================================
# Intensity maps
# ==========================================
# products: folder of what the programs make from the map (alm, smoothed maps, noise realisations)
# noise_stream: number of the random stream of the noise realisations of the map (NOTES.md (5))
intensity = {
    'CHIPASS': {
        'file': path_maps + 'CHIPASS/lambda_chipass_healpix_r10.fits',
        'field': 0,
        'unit_to_K': 1.0e-3, # mK
        'beam_fwhm_arcmin': 14.4,
        'products': path_maps + 'CHIPASS/sigs/',
        'noise_stream': 0,
        # sigma_I = sigma0 / SENSITIVITY (column `field` of the same file): 8 mK x 7 / n, Calabretta et al. 2014, Sect. 4
        'noise': {'kind': 'sensitivity', 'field': 1, 'sigma0_K': 0.056},
    },
    'SPASS': {
        'file': path_maps + 'SPASS/spass_dr1_1902_healpix_Tb.i.fits',
        'field': 0,
        'unit_to_K': 1.0,
        'beam_fwhm_arcmin': 8.9,
        'products': path_maps + 'SPASS/sigs/',
        'noise_stream': 1,
        # Confusion limit, 9 mK at the 8.9' beam (Carretti et al. 2019, abstract and Sect. 6)
        'noise': {'kind': 'constant', 'sigma_K': 0.009},
    },
    'Haslam': {
        'file': path_maps + 'Haslam/haslam408_dsds_Remazeilles2014.fits',
        'field': 0,
        'unit_to_K': 1.0,
        'beam_fwhm_arcmin': 56.0,
        'products': path_maps + 'Haslam/sigs/',
        'noise_stream': 2,
        # Zones of the component surveys: [sigma_K, RA_min_h, RA_max_h, Dec_min_deg], later rows overwrite
        # earlier ones. sigma = quoted value x (survey beam / 56').
        'noise': {'kind': 'zones', 'zones': [
            [0.455, 0, 24, -90], # Parkes: 0.50 K at 51' (Haslam et al. 1981, Sect. 5b; 1982, Sect. 3)
            [0.471, 4, 12, -20], # Jodrell Bank anticentre: 0.55 K at 48' (Haslam et al. 1970, Sect. 5c; 1982, Table I)
            [0.562, 12, 4, -8], # Effelsberg: 0.85 K at 37' (Haslam et al. 1974, Sects. 5.1, 5.2)
            [1.093, 0, 24, 45], # Jodrell Bank north polar: 1.20 K at 51' (Haslam et al. 1981, Sect. 5b; 1982, Sect. 3)
        ]},
    },
    'Reich': {
        'file': path_maps + 'Reich/STOCKERT+VILLA-ELISA_1420MHz_1_256.fits',
        'field': 0,
        'unit_to_K': 1.0e-3, # mK
        'blank': -32768.0, # blank pixels (Cas A) are a hole
        'beam_fwhm_arcmin': 35.4,
        'products': path_maps + 'Reich/sigs/',
        'noise_stream': 3,
        # Zones as for Haslam; "sensitivity" = 3 x rms in every paper
        'noise': {'kind': 'zones', 'zones': [
            [0.0167, 0, 24, -90], # Stockert part II and Villa-Elisa: 50 mK (Reich & Reich 1986, Table I; Testori et al. 2001, Table 2)
            [0.0133, 0, 24, 24], # Stockert part I: 40 mK (Reich 1982, Table I)
        ]},
    },
    'BeyondPlanck': {
        'file': path_maps + 'BeyondPlanck/BP_synch_IQU_n1024_v2.fits',
        'field': 0, # I_MEAN, uK_RJ at 408 MHz
        'unit_to_K': 1.0e-6,
        'beam_fwhm_arcmin': 60.0,
        'products': path_maps + 'BeyondPlanck/sigs/',
        # n_real of the 1000 stored samples, spread over each chain; realisation = (sample - mean of the 1000) x b_l(60')
        'noise': {'kind': 'samples',
                  'samples_file': path_maps + 'BeyondPlanck/samples/BP_synch_I_alm_samples_lmax383.npy',
                  'samples_beam_arcmin': 60.0},
    },
    'STAPS': {
        'file': path_maps + 'STAPS/STAPS_I_1324-1418MHz_gal_hpx512.fits',
        'field': 0,
        'unit_to_K': 1.0,
        'beam_fwhm_arcmin': 20.0,
        'products': path_maps + 'STAPS/sigs/',
        'noise_stream': 6,
        # 16 mK at 20', uniform (Sun et al. 2025, Sect. 4.1)
        'noise': {'kind': 'constant', 'sigma_K': 0.016},
    },
    'GMIMS-HBN': {
        'file': path_maps + 'GMIMS-HBN/GMIMS-HBN_I_1355-1418MHz_hpx256.fits',
        'field': 0,
        'unit_to_K': 1.0,
        'beam_fwhm_arcmin': 40.0,
        'outside_pole': 'S', # northern sky: the outside is around the south celestial pole
        'products': path_maps + 'GMIMS-HBN/sigs/',
        'noise_stream': 7,
        # 20 mK at 40', uniform (Wolleben et al. 2021, Table 5)
        'noise': {'kind': 'constant', 'sigma_K': 0.020},
    },
}

# ==========================================
# Polarization maps
# ==========================================
nside_pol = 128 # Nside of Roke's maps; sets lmax = 3 nside_pol - 1 = 383 for every map
path_pol = path_maps + 'qj_wm_pl/' # Roke's v1.0 release

polarization = {
    # QUIJOTE + WMAP + Planck at 10 GHz (Cepeda-Arroita et al., in prep.), mK_RJ. Q, U and 1000 noise
    # realisations already smoothed by Roke to each FWHM_end ({fwhm} = 2p0, 2p5, ...)
    'full': {
        'maps': path_pol + 'pablo_fwhm_n128_v1.0/maps/quijote_loops_full_10ghz_128_fwhm{fwhm}deg_v1.fits',
        'noise': path_pol + 'pablo_fwhm_n128_v1.0/noise/quijote_loops_full_10ghz_128_fwhm{fwhm}deg_noise_v1.fits',
        'cosmo_convention': True, # POLCONV = COSMO: psi_IAU = -psi
        'products': path_pol + 'sigs/',
    },
    # WMAP K, Ka, Q + Planck LFI 30, 44 GHz, at 30 GHz (Delabrouille 2024, arXiv:2403.18123), uK_RJ. E, B a_lm
    # of the map and of 200 noise realisations at 1 deg ({k} = 1 ... 200), smoothed here to each FWHM_end
    'Delabrouille': {
        'alm': path_maps + 'Delabrouille2024/synchrotron_alm_EB_60arcmin.fits',
        'noise': path_maps + 'Delabrouille2024/Noise-MC/noise_alm_EB_60arcmin_{k:03d}.fits',
        'beam_fwhm_arcmin': 60.0,
        'cosmo_convention': True, # no POLCONV in the files: COSMO found from the data (2026-11-18)
        'products': path_maps + 'Delabrouille2024/sigs/',
    },
}

# ==========================================
# Noise
# ==========================================
n_real = 200 # noise realisations of every map (Delabrouille gives 200); realisation k of one map goes with realisation k of the others
seed = 20261110

# ==========================================
# Masks
# ==========================================
apo_deg = 4.0 # C2 apodization of the I footprints
edge_k = 1.0 # keep pixels at >= apo_deg + edge_k * FWHM_end from the footprint edge
hole_k = 1.0 # ... and at >= hole_k * FWHM_end from the holes
latitude_cuts_deg = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0] # |b| >= each cut
b_max_deg = 88.0 # keep |b| < b_max_deg (the gradient is singular at the poles)
sigma_max_deg = [10.0, 5.0] # keep sigma <= sigma_max for both tracers; the first is the fiducial
common_south = ['Haslam', 'Reich', 'BeyondPlanck', 'STAPS', 'SPASS', 'CHIPASS'] # mask common_south: the same southern sky for all of them

# Bright sources: [l, b, radius_deg], masked within radius + FWHM_end
if mask_sources:
    sources = {
        'LMC': [280.47, -32.89, 6.0],
        'SMC': [302.81, -44.33, 3.0],
        'CenA': [309.52, 19.42, 5.0],
        'FornaxA': [240.16, -56.69, 1.0],
        'PictorA': [251.60, -34.64, 0.5],
        'HydraA': [242.93, 25.09, 0.5],
        'VirgoA': [283.78, 74.49, 0.5],
        '3C273': [289.95, 64.36, 0.5],
        'TauA': [184.56, -5.78, 0.5],
    }
else:
    sources = {}

# ==========================================
# Statistics
# ==========================================
nside_local = 8 # local V/Vmax maps: V/Vmax in every Nside-8 superpixel (54 deg^2)
phi_bins = 36 # histograms of phi: 5 deg bins

# ==========================================
# Figures
# ==========================================
text_width = 180 / 25.4 # A&A text width [in]
figure_surveys = ['Haslam', 'BeyondPlanck', 'Reich', 'CHIPASS', 'STAPS', 'GMIMS-HBN', 'SPASS'] # column order
survey_label = {'Haslam': 'Haslam', 'BeyondPlanck': 'BeyondPlanck', 'Reich': 'Reich', 'CHIPASS': 'CHIPASS',
                'STAPS': 'STAPS', 'GMIMS-HBN': 'GMIMS-HBN', 'SPASS': 'S-PASS'}
survey_color = {'Haslam': 'k', 'BeyondPlanck': 'magenta', 'Reich': 'goldenrod', 'CHIPASS': 'steelblue',
                'STAPS': '#ff6347', 'GMIMS-HBN': '#008080', 'SPASS': '#74c476'}
b_color = 'dimgray' # B (Roke's map)
delabrouille_color = 'chocolate'
