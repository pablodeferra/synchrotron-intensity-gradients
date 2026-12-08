# Programs

- **01_prepare_intensity.py**: reads every intensity map and gives its a_lm, its footprint and its noise level.
- **02_smooth_maps.py**: smooths every map to the same resolution at each FWHM_end and computes the intensity gradients.
- **03_noise_realisations.py**: makes the noise realisations of every map, smoothed like the data.
- **04_uncertainties_masks.py**: computes the uncertainty of the angle of every map and its mask.
- **05_statistics.py**: computes V/Vmax of every comparison with its noise error, the maps of phi and the local V/Vmax maps.
- **06_null_tests.py**: computes V/Vmax of the SIGs against B moved to another part of the sky.
- **07_figures.py**: makes the figures, the table and the numbers of the report.
