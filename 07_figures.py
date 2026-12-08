#%%
# ==========================================
# Figures of the report, its table of V/Vmax and the numbers its text quotes
# ==========================================
import os
import csv
import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import functions as fn
from config import (intensity, polarization, nside_out, fwhm_list, fiducial_fwhm, path_results, path_figures, path_latex,
                    latitude_cuts_deg, sigma_max_deg, nside_local, phi_bins, n_real, mask_sources, text_width,
                    figure_surveys, survey_label, survey_color, b_color, delabrouille_color)

pol_map = 'full' # B of the figures: Roke's map (Delabrouille's only in its comparison with it)
B = f'B_{pol_map}'
surveys = figure_surveys
cuts = latitude_cuts_deg
npix = hp.nside2npix(nside_out)
os.makedirs(path_figures, exist_ok=True)
os.makedirs(path_latex, exist_ok=True)

theta, _ = hp.pix2ang(nside_out, np.arange(npix))
abs_b = np.abs(90.0 - np.degrees(theta))

# ------------------------------------------
# Style: serif font, ticks outside (none on the top and right), PDF
# ------------------------------------------
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'legend.frameon': False,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.top': False, 'ytick.right': False,
    'lines.linewidth': 1.0, 'lines.markersize': 3.5,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})
cut_alpha = np.linspace(1.0, 0.4, len(cuts)) # each latitude cut: the dataset's colour with less opacity...
cut_marker = ['o', 's', 'D', '^', '*', 'P'][:len(cuts)] # ... and its own marker (one triangle only)
cut_label = ['no latitude cut' if b == 0 else rf'$|b| \geq {b:g}^\circ$' for b in cuts]
outside = '#efefef' # pixels outside a mask
vvmax_cmap = 'RdBu_r'


def save(fig, name, sigma_max=None):
    """Save the figure; name_s10.pdf for the masks with sigma <= 10 deg, and so on."""
    if sigma_max is not None:
        name += f'_s{sigma_max:g}'
    fig.savefig(path_figures + name + '.pdf')
    plt.close(fig)
    print(f'saved {path_figures}{name}.pdf')


def cut_legend(lines=True):
    """Legend of the latitude cuts: marker and opacity."""
    return [Line2D([], [], color='0.25', alpha=a, marker=mk, ms=4, lw=1.2 if lines else 0, label=label)
            for label, a, mk in zip(cut_label, cut_alpha, cut_marker)]


#%%
# ------------------------------------------
# Results of 04, 05 and 06
# ------------------------------------------
masks, uncertainties, phi, local = {}, {}, {}, {}
for fwhm in fwhm_list:
    folder = path_results + f'fwhm{fwhm:.1f}/'
    masks[fwhm] = dict(np.load(folder + 'masks.npz'))
    uncertainties[fwhm] = {key: np.degrees(value.astype(np.float64)) for key, value in np.load(folder + 'uncertainties.npz').items()}
    phi_file = np.load(folder + 'phi.npz')
    phi[fwhm] = {survey: np.degrees(phi_file[f'SIG_{survey}__{B}'].astype(np.float64)) for survey in surveys}
    local_file = np.load(folder + 'local_vvmax.npz')
    local[fwhm] = {(survey, sigma_max): local_file[f'SIG_{survey}__{B}_s{sigma_max:g}']
                   for survey in surveys for sigma_max in sigma_max_deg}

# V/Vmax and its noise error of SIG vs B: own mask
vvmax, sigma_noise = {}, {}
with open(path_results + 'summary.csv') as f:
    for row in csv.DictReader(f):
        if row['map2'] == B and row['mask'] == 'own':
            key = (row['map1'][4:], float(row['fwhm']), float(row['sigma_max_deg']), float(row['b_min']))
            vvmax[key], sigma_noise[key] = float(row['vvmax']), float(row['sigma_noise'])

# Null tests: V/Vmax of SIG vs B moved
null = {}
with open(path_results + 'null_tests.csv') as f:
    for row in csv.DictReader(f):
        if row['map2'] == B:
            key = (row['map1'][4:], float(row['fwhm']), float(row['sigma_max_deg']), float(row['b_min']), row['test'], row['move'])
            null[key] = float(row['vvmax'])
shifts = sorted({int(key[5]) for key in null if key[4] == 'longitude'})


def comparison_mask(survey, fwhm, sigma_max, b_min=0.0):
    """Mask of SIG survey vs B (both sigma <= sigma_max) with |b| >= b_min."""
    s = f'_s{sigma_max:g}'
    return masks[fwhm][f'SIG_{survey}' + s] & masks[fwhm][B + s] & (abs_b >= b_min)


#%%
# ------------------------------------------
# Masks of every map: dark sigma <= sigma_max, light sigma > sigma_max, grey outside the footprint
# ------------------------------------------
maps = [(f'SIG_{survey}', survey_color[survey], 'SIG ' + survey_label[survey]) for survey in surveys]
maps.append((B, b_color, '$B$ (Roke)'))
for sigma_max in sigma_max_deg:
    fig, rect, legend_y = fn.sky_grid(len(fwhm_list), len(maps), text_width, label_w=0.45, top=0.4, bottom=0.45)
    for j, (name, color, title) in enumerate(maps):
        cmap = ListedColormap([outside, fn.tint(color, 0.35), color])
        for i, fwhm in enumerate(fwhm_list):
            footprint = masks[fwhm][name + '_footprint']
            precise = uncertainties[fwhm][name + '_sigma'] <= sigma_max
            m = np.where(footprint, np.where(precise, 2.0, 1.0), 0.0)
            fn.sky(fig, rect(i, j), m, cmap, -0.5, 2.5, f'{np.mean(footprint & precise):.0%}')
        fn.col_label(fig, rect, j, title)
    for i, fwhm in enumerate(fwhm_list):
        fn.row_label(fig, rect, i, f'{fwhm:g}$^\\circ$')
    fig.legend(handles=[Patch(color='0.3', label=rf'$\sigma_\theta \leq {sigma_max:g}^\circ$'),
                        Patch(color=fn.tint('0.3', 0.35), label=rf'$\sigma_\theta > {sigma_max:g}^\circ$'),
                        Patch(color=outside, label='no data and bright sources' if mask_sources else 'no data')],
               loc='center', ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.5 * legend_y), frameon=False)
    save(fig, 'masks_tracers', sigma_max)

#%%
# ------------------------------------------
# Latitude cuts: the bands between two cuts, from the plane (light) to the last cut (dark)
# ------------------------------------------
edges = cuts + [90.0]
band = np.digitize(abs_b, edges[1:-1]) # 0: |b| < second cut, 1: between the second and the third, ...
band_colors = [plt.get_cmap('viridis')(x) for x in np.linspace(0.95, 0.0, len(cuts))]
band_labels = ([rf'$|b| < {edges[1]:g}^\circ$']
               + [rf'${lo:g}^\circ \leq |b| < {hi:g}^\circ$' for lo, hi in zip(edges[1:-2], edges[2:-1])]
               + [rf'$|b| \geq {edges[-2]:g}^\circ$'])
fig = plt.figure(figsize=(0.62 * text_width, 0.43 * text_width))
fn.sky(fig, [0.02, 0.27, 0.96, 0.71], band.astype(float), ListedColormap(band_colors), -0.5, len(cuts) - 0.5)
fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(band_colors[::-1], band_labels[::-1])],
           loc='lower center', ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), frameon=False)
save(fig, 'masks_latitude')

#%%
# ------------------------------------------
# Mask of every comparison SIG vs B, no latitude cut
# ------------------------------------------
for sigma_max in sigma_max_deg:
    fig, rect, _ = fn.sky_grid(len(fwhm_list), len(surveys), text_width, label_w=0.45, top=0.4, bottom=0.1)
    for j, survey in enumerate(surveys):
        cmap = ListedColormap([outside, survey_color[survey]])
        for i, fwhm in enumerate(fwhm_list):
            m = comparison_mask(survey, fwhm, sigma_max)
            fn.sky(fig, rect(i, j), m.astype(float), cmap, 0, 1, f'{m.mean():.0%}')
        fn.col_label(fig, rect, j, f'SIG {survey_label[survey]} vs $B$')
    for i, fwhm in enumerate(fwhm_list):
        fn.row_label(fig, rect, i, f'{fwhm:g}$^\\circ$')
    save(fig, 'masks_comparisons', sigma_max)

#%%
# ------------------------------------------
# V/Vmax of every dataset +- noise error: one row per FWHM_end, one marker per latitude cut
# ------------------------------------------
def value(survey, fwhm, sigma_max, b_min, table=vvmax):
    return table.get((survey, fwhm, sigma_max, b_min), np.nan)


all_values = [value(survey, fwhm, sigma_max, b_min) for survey in surveys for fwhm in fwhm_list for sigma_max in sigma_max_deg
              for b_min in cuts]
ylim = (min(0.0, np.nanmin(all_values)) - 0.05, np.nanmax(all_values) + 0.05) # the same for every sigma_max

for sigma_max in sigma_max_deg:
    fig, axes = plt.subplots(len(fwhm_list), 1, figsize=(text_width, 0.175 * text_width * len(fwhm_list) + 0.5),
                             sharex=True, sharey=True, squeeze=False)
    for ax, fwhm in zip(axes[:, 0], fwhm_list):
        for k, (b_min, alpha, marker) in enumerate(zip(cuts, cut_alpha, cut_marker)):
            x = np.arange(len(surveys)) + 0.08 * (k - (len(cuts) - 1) / 2) # the cuts side by side
            ax.plot(x, [value(survey, fwhm, sigma_max, b_min) for survey in surveys], color='0.6', alpha=alpha, lw=0.8, zorder=1)
            for xi, survey in zip(x, surveys):
                ax.errorbar(xi, value(survey, fwhm, sigma_max, b_min), yerr=value(survey, fwhm, sigma_max, b_min, sigma_noise),
                            color=survey_color[survey], alpha=alpha, marker=marker, ms=4.0, elinewidth=1.2, capsize=0,
                            ls='none', zorder=2)
        ax.axhline(0.0, color='0.5', lw=0.5, ls=':')
        ax.set_ylabel(rf'$V/V_{{\max}}$ at {fwhm:g}$^\circ$', fontsize=7.5)
        ax.tick_params(labelsize=6.5)
    axes[-1, 0].set_xticks(np.arange(len(surveys)))
    axes[-1, 0].set_xticklabels([survey_label[survey] for survey in surveys], fontsize=7.5)
    axes[-1, 0].set_xlim(-0.5, len(surveys) - 0.5)
    axes[-1, 0].set_ylim(*ylim)
    fig.tight_layout(h_pad=0.3, rect=(0, 0.04, 1, 1))
    fig.legend(handles=cut_legend(lines=False), loc='lower center', ncol=len(cuts), bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    save(fig, 'vvmax_datasets', sigma_max)

#%%
# ------------------------------------------
# V/Vmax against FWHM_end: one panel per dataset, one line per latitude cut
# ------------------------------------------
n_cols = 3
n_rows = int(np.ceil(len(surveys) / n_cols))
height = 0.33 * text_width * n_rows
legend_h = 0.33 # [in]
for sigma_max in sigma_max_deg:
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(text_width, height), sharex=True, sharey=True, squeeze=False)
    for ax, survey in zip(axes.flat, surveys):
        for b_min, alpha, marker in zip(cuts, cut_alpha, cut_marker):
            ax.plot(fwhm_list, [value(survey, fwhm, sigma_max, b_min) for fwhm in fwhm_list], color=survey_color[survey],
                    alpha=alpha, marker=marker, ms=3, lw=1.0)
        ax.axhline(0.0, color='0.5', lw=0.5, ls=':')
        ax.set_title(f'SIG {survey_label[survey]} vs $B$')
        ax.set_ylim(*ylim)
    for ax in axes.flat[len(surveys):]:
        ax.set_visible(False)
    for ax in axes.flat:
        ax.xaxis.set_tick_params(labelbottom=True)
        ax.set_xlabel(r'FWHM$_{\rm end}$ [deg]')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$V/V_{\max}$')
    fig.tight_layout(rect=(0, legend_h / height, 1, 1))
    fig.legend(handles=cut_legend(), loc='lower center', ncol=len(cuts), bbox_to_anchor=(0.5, 0.0))
    save(fig, 'vvmax_vs_fwhm', sigma_max)

#%%
# ------------------------------------------
# Histograms of phi: one row per FWHM_end, one column per dataset, one curve per latitude cut
# ------------------------------------------
legend_h = 0.33 # [in]
height = 0.13 * text_width * len(fwhm_list) + 0.47 + legend_h
for sigma_max in sigma_max_deg:
    fig, axes = plt.subplots(len(fwhm_list), len(surveys), figsize=(text_width, height), sharex=True, sharey=True,
                             squeeze=False)
    for i, fwhm in enumerate(fwhm_list):
        for j, survey in enumerate(surveys):
            ax = axes[i, j]
            for b_min, alpha in zip(cuts, cut_alpha):
                density, bin_edges = np.histogram(phi[fwhm][survey][comparison_mask(survey, fwhm, sigma_max, b_min)],
                                                  bins=phi_bins, range=(-90, 90), density=True)
                ax.stairs(density, bin_edges, color=survey_color[survey], alpha=alpha, lw=1.0)
            ax.axhline(1 / 180, color='0.5', lw=0.6, ls='--') # random orientations: phi uniform
            ax.set_xlim(-90, 90)
            ax.set_xticks([-90, -45, 0, 45, 90], ['', '$-45$', '0', '45', ''])
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(survey_label[survey], fontsize=8)
            if j == 0:
                ax.set_ylabel(rf'PDF at {fwhm:g}$^\circ$', fontsize=7.5)
            if i == len(fwhm_list) - 1:
                ax.set_xlabel(r'$\phi$ [deg]', fontsize=7.5)
    fig.tight_layout(h_pad=0.2, w_pad=0.2, rect=(0, legend_h / height, 1, 1))
    fig.legend(handles=[Line2D([], [], color='0.2', alpha=a, lw=1.2, label=t) for t, a in zip(cut_label, cut_alpha)]
               + [Line2D([], [], color='0.5', lw=0.6, ls='--', label='random orientations')],
               loc='lower center', ncol=len(cuts) + 1, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    save(fig, 'hist_uniform', sigma_max)

#%%
# ------------------------------------------
# Local V/Vmax maps: one row per FWHM_end, one column per dataset
# ------------------------------------------
for sigma_max in sigma_max_deg:
    fig, rect, legend_y = fn.sky_grid(len(fwhm_list), len(surveys), text_width, label_w=0.45, bottom=0.55, title_h=0.22)
    for i, fwhm in enumerate(fwhm_list):
        for j, survey in enumerate(surveys):
            fn.sky(fig, rect(i, j), local[fwhm][survey, sigma_max], vvmax_cmap, -1, 1, survey_label[survey] if i == 0 else '',
                   bad=outside, title_size=8)
        fn.row_label(fig, rect, i, f'{fwhm:g}$^\\circ$')
    cax = fig.add_axes([0.35, 0.55 * legend_y, 0.4, 0.18 * legend_y])
    fig.colorbar(ScalarMappable(Normalize(-1, 1), vvmax_cmap), cax=cax, orientation='horizontal')
    cax.set_xlabel(rf'local $V/V_{{\max}}$ (Nside {nside_local} superpixels, '
                   rf'{hp.nside2pixarea(nside_local, degrees=True):.0f} deg$^2$)', fontsize=7)
    save(fig, 'local_maps', sigma_max)

#%%
# ------------------------------------------
# Null tests: V/Vmax against the shift of B in longitude (0 = B as it is), one line per latitude cut
# ------------------------------------------
for sigma_max in sigma_max_deg:
    fig, axes = plt.subplots(len(fwhm_list), len(surveys), figsize=(text_width, 0.14 * text_width * len(fwhm_list) + 0.7),
                             sharex=True, sharey=True, squeeze=False)
    for i, fwhm in enumerate(fwhm_list):
        for j, survey in enumerate(surveys):
            ax = axes[i, j]
            ax.axhline(0, color='0.5', lw=0.4, ls=':', zorder=0)
            for b_min, alpha, marker in zip(cuts, cut_alpha, cut_marker):
                ax.plot(shifts, [null.get((survey, fwhm, sigma_max, b_min, 'longitude', str(dl)), np.nan) for dl in shifts],
                        color=survey_color[survey], alpha=alpha, marker=marker, ms=2.2, lw=0.9)
            ax.set_xticks([0, 90, 180, 270, 360], ['0', '90', '180', '270', '360'])
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(survey_label[survey], fontsize=8)
            if j == 0:
                ax.set_ylabel(rf'$V/V_{{\max}}$ at {fwhm:g}$^\circ$', fontsize=7.5)
            if i == len(fwhm_list) - 1:
                ax.set_xlabel(r'$\Delta l$ [deg]', fontsize=7.5)
    fig.tight_layout(h_pad=0.2, w_pad=0.3, rect=(0, 0.035, 1, 1))
    fig.legend(handles=cut_legend(), loc='lower center', ncol=len(cuts), bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    save(fig, 'null_longitude', sigma_max)

#%%
# ------------------------------------------
# Null tests: V/Vmax of B as it is and mirrored, one row per latitude cut, one column per dataset
# ------------------------------------------
mirror_style = {'l': dict(marker='*', ms=5.0, dx=-0.12, label=r'mirror $l \to -l$'),
                'b': dict(marker='v', ms=3.6, dx=0.0, label=r'mirror $b \to -b$'),
                'lb': dict(marker='s', ms=3.0, dx=0.12, label=r'both (180$^\circ$ rotation)')}
for sigma_max in sigma_max_deg:
    fig, axes = plt.subplots(len(cuts), len(surveys), figsize=(text_width, 0.16 * text_width * len(cuts) + 0.7), sharex=True,
                             sharey=True, squeeze=False)
    for j, survey in enumerate(surveys):
        for i, b_min in enumerate(cuts):
            ax = axes[i, j]
            ax.axhline(0, color='0.5', lw=0.4, ls=':', zorder=0)
            for kind, style in mirror_style.items():
                ax.plot(np.array(fwhm_list) + style['dx'],
                        [null.get((survey, fwhm, sigma_max, b_min, 'mirror', kind), np.nan) for fwhm in fwhm_list],
                        ls='none', marker=style['marker'], ms=style['ms'], mew=0, color='0.3', zorder=3)
            ax.plot(fwhm_list, [null.get((survey, fwhm, sigma_max, b_min, 'longitude', '0'), np.nan) for fwhm in fwhm_list],
                    color=survey_color[survey], marker='o', ms=3, lw=1.4, zorder=4)
            ax.set_xticks([fwhm for fwhm in fwhm_list if fwhm == int(fwhm)])
            ax.set_xlim(fwhm_list[0] - 0.3, fwhm_list[-1] + 0.3)
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(survey_label[survey], fontsize=8)
            if j == 0:
                ax.set_ylabel(r'$V/V_{\max}$, ' + ('no cut' if b_min == 0 else rf'$|b| \geq {b_min:g}^\circ$'), fontsize=7.5)
            if i == len(cuts) - 1:
                ax.set_xlabel(r'FWHM$_{\rm end}$ [deg]', fontsize=7.5)
    fig.tight_layout(h_pad=0.3, w_pad=0.3, rect=(0, 0.04, 1, 1))
    fig.legend(handles=[Line2D([], [], color='0.2', marker='o', ms=3, lw=1.4, label="measured (dataset's colour)")]
               + [Line2D([], [], ls='none', ms=style['ms'] + 0.5, color='0.3', marker=style['marker'], label=style['label'])
                  for style in mirror_style.values()],
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    save(fig, 'null_summary', sigma_max)

#%%
# ------------------------------------------
# Roke vs Delabrouille: polarization angle psi (IAU, from Galactic north towards increasing l) of both maps
# ------------------------------------------
psi, dpsi = {}, {}
for fwhm in fwhm_list:
    for p in ['full', 'Delabrouille']:
        d = np.load(polarization[p]['products'] + f'fwhm{fwhm:.1f}/{p}_signal.npz')
        Q, U = d[f'{p}_Q'].astype(np.float64), d[f'{p}_U'].astype(np.float64)
        U_iau = -U if polarization[p]['cosmo_convention'] else U
        psi[p, fwhm] = (np.degrees(0.5 * np.arctan2(U_iau, Q)) + 90.0) % 180.0 - 90.0 # in [-90, 90)
    dpsi[fwhm] = (psi['full', fwhm] - psi['Delabrouille', fwhm] + 90.0) % 180.0 - 90.0

# psi of both maps and their difference at the fiducial FWHM_end
fig, rect, legend_y = fn.sky_grid(1, 3, text_width, label_w=0.1, bottom=0.55, title_h=0.25)
fn.sky(fig, rect(0, 0), psi['full', fiducial_fwhm], 'twilight', -90, 90, r'$\psi$ Roke (QUIJOTE+WMAP+$Planck$, 10 GHz)',
       title_size=7.5)
fn.sky(fig, rect(0, 1), psi['Delabrouille', fiducial_fwhm], 'twilight', -90, 90, r'$\psi$ Delabrouille (WMAP+$Planck$, 30 GHz)',
       title_size=7.5)
fn.sky(fig, rect(0, 2), dpsi[fiducial_fwhm], 'twilight_shifted', -90, 90, r'$\Delta\psi$ = Roke $-$ Delabrouille', title_size=7.5)
for x0, cmap, label in [(0.05, 'twilight', r'$\psi$ [deg] (IAU)'), (0.69, 'twilight_shifted', r'$\Delta\psi$ [deg]')]:
    cax = fig.add_axes([x0 + 0.03, 0.5 * legend_y, 0.25, 0.15 * legend_y])
    fig.colorbar(ScalarMappable(Normalize(-90, 90), cmap), cax=cax, orientation='horizontal', ticks=[-90, -45, 0, 45, 90])
    cax.set_xlabel(label, fontsize=7)
fig.text(0.5, 0.3 * legend_y, rf'FWHM$_{{\rm end}}$ = {fiducial_fwhm:g}$^\circ$, Nside {nside_out}', ha='center', fontsize=7)
save(fig, 'psi_Delabrouille2024')

# Delta psi at every FWHM_end where both maps have sigma <= sigma_max, and its distribution
n_cols = 4 # the maps, then the histogram in the next free place
for sigma_max in sigma_max_deg:
    fig, rect, legend_y = fn.sky_grid(int(np.ceil((len(fwhm_list) + 1) / n_cols)), n_cols, text_width, label_w=0.1,
                                      bottom=0.45, title_h=0.22)
    both_precise = {fwhm: (uncertainties[fwhm]['B_full_sigma'] <= sigma_max)
                          & (uncertainties[fwhm]['B_Delabrouille_sigma'] <= sigma_max) for fwhm in fwhm_list}
    for k, fwhm in enumerate(fwhm_list):
        m = both_precise[fwhm]
        fn.sky(fig, rect(k // n_cols, k % n_cols), np.where(m, dpsi[fwhm], hp.UNSEEN), 'twilight_shifted', -90, 90,
               rf'$\Delta\psi$, {fwhm:g}$^\circ$: {m.mean():.0%} of the sky', title_size=7.5, bad='0.55')
    r = rect(len(fwhm_list) // n_cols, len(fwhm_list) % n_cols)
    ax = fig.add_axes([r[0] + 0.03, r[1] + 0.02, r[2] - 0.05, r[3] - 0.02])
    for fwhm, alpha in zip(fwhm_list, np.linspace(0.3, 1.0, len(fwhm_list))):
        ax.stairs(*np.histogram(dpsi[fwhm][both_precise[fwhm]], bins=60, range=(-90, 90), density=True), color=b_color,
                  alpha=alpha, lw=0.9)
    ax.set_yscale('log')
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, 0, 90])
    ax.tick_params(labelsize=6)
    ax.set_xlabel(rf'$\Delta\psi$ [deg] (both $\sigma_\theta \leq {sigma_max:g}^\circ$)', fontsize=6)
    cax = fig.add_axes([0.25, 0.5 * legend_y, 0.3, 0.15 * legend_y])
    fig.colorbar(ScalarMappable(Normalize(-90, 90), 'twilight_shifted'), cax=cax, orientation='horizontal',
                 ticks=[-90, -45, 0, 45, 90])
    cax.set_xlabel(r'$\Delta\psi$ = Roke $-$ Delabrouille [deg]', fontsize=7)
    fig.legend(handles=[Patch(color='0.55', label=rf'either map has $\sigma_\theta > {sigma_max:g}^\circ$')],
               loc='center left', bbox_to_anchor=(0.6, 0.57 * legend_y), fontsize=7, frameon=False)
    save(fig, 'dpsi_Delabrouille2024', sigma_max)

#%%
# ------------------------------------------
# Roke vs Delabrouille: the masks sigma <= sigma_max of both maps, and their uncertainties at the fiducial FWHM_end
# ------------------------------------------
for sigma_max in sigma_max_deg:
    fig, rect, _ = fn.sky_grid(2, len(fwhm_list), text_width, bottom=0.05)
    for j, fwhm in enumerate(fwhm_list):
        for i, (p, color) in enumerate([('full', b_color), ('Delabrouille', delabrouille_color)]):
            m = uncertainties[fwhm][f'B_{p}_sigma'] <= sigma_max
            fn.sky(fig, rect(i, j), m.astype(float), ListedColormap([outside, color]), 0, 1,
                   f'{fwhm:g}$^\\circ$: {m.mean():.0%}')
    fn.row_label(fig, rect, 0, f'Roke\n({n_real} real.)')
    fn.row_label(fig, rect, 1, f'Delabrouille\n({n_real} real.)')
    save(fig, 'mask_compare_Delabrouille2024', sigma_max)

sigma_r = uncertainties[fiducial_fwhm]['B_full_sigma']
sigma_d = uncertainties[fiducial_fwhm]['B_Delabrouille_sigma']
panels = [(sigma_r, r'$\sigma_\theta$ Roke', 'viridis_r', 0.3, 30, True, r'$\sigma_\theta$ [deg]'),
          (sigma_d, r'$\sigma_\theta$ Delabrouille', 'viridis_r', 0.3, 30, True, r'$\sigma_\theta$ [deg]'),
          (sigma_d / sigma_r, r'$\sigma_\theta$ Delabrouille / Roke', 'RdBu_r', 0.1, 10, True, 'ratio'),
          (dpsi[fiducial_fwhm] / np.hypot(sigma_r, sigma_d), r'$\Delta\psi / \sqrt{\sigma_R^2 + \sigma_D^2}$', 'RdBu_r', -5, 5,
           False, 'combined standard deviations')]
fig, rect, legend_y = fn.sky_grid(1, len(panels), text_width, label_w=0.1, bottom=0.6, title_h=0.3)
for j, (m, title, cmap, vmin, vmax, log, label) in enumerate(panels):
    fn.sky(fig, rect(0, j), np.clip(m, vmin, vmax), cmap, vmin, vmax, title, title_size=7.5, norm='log' if log else None)
    r = rect(0, j)
    cax = fig.add_axes([r[0] + 0.1 * r[2], 0.55 * legend_y, 0.8 * r[2], 0.12 * legend_y])
    fig.colorbar(ScalarMappable(LogNorm(vmin, vmax) if log else Normalize(vmin, vmax), cmap), cax=cax, orientation='horizontal')
    cax.tick_params(labelsize=6)
    cax.set_xlabel(label, fontsize=6.5)
save(fig, 'sigma_compare_Delabrouille2024')

#%%
# ------------------------------------------
# STAPS and GMIMS-HBN at every FWHM_end with the mask of their comparison with B
# ------------------------------------------
for survey in ['STAPS', 'GMIMS-HBN']:
    I_mean = float(np.load(intensity[survey]['products'] + f'{survey}_geometry.npz')['I_mean'])
    I = {}
    for fwhm in fwhm_list:
        d = np.load(intensity[survey]['products'] + f'fwhm{fwhm:.1f}/{survey}_signal.npz')
        I[fwhm] = d[f'{survey}_I'].astype(np.float64) + I_mean # the smoothed map with its mean back
    for sigma_max in sigma_max_deg:
        shown_maps, shown_values = {}, []
        for fwhm in fwhm_list:
            m = comparison_mask(survey, fwhm, sigma_max)
            shown_maps[fwhm] = np.where(m, I[fwhm], hp.UNSEEN)
            shown_values.append(I[fwhm][m])
        shown_values = np.concatenate(shown_values)
        vmin, vmax = shown_values.min(), np.percentile(shown_values, 90) # the brightest 10 % (mostly the plane) saturate
        n_cols = 4
        fig, rect, _ = fn.sky_grid(int(np.ceil((len(fwhm_list) + 1) / n_cols)), n_cols, text_width, label_w=0.1, bottom=0.05)
        for k, fwhm in enumerate(fwhm_list):
            fn.sky(fig, rect(k // n_cols, k % n_cols), shown_maps[fwhm], 'viridis', vmin, vmax, f'{fwhm:g}$^\\circ$',
                   bad=outside, title_size=7.5)
        r = rect(len(fwhm_list) // n_cols, len(fwhm_list) % n_cols) # the colour bar in the next free place
        cax = fig.add_axes([r[0] + 0.1 * r[2], r[1] + 0.5 * r[3], 0.8 * r[2], 0.12 * r[3]])
        fig.colorbar(ScalarMappable(Normalize(vmin, vmax), 'viridis'), cax=cax, orientation='horizontal')
        cax.set_xlabel(f'{survey_label[survey]} $I$ [K]', fontsize=7)
        cax.tick_params(labelsize=6)
        save(fig, f'data_{survey}', sigma_max)

#%%
# ------------------------------------------
# Table of V/Vmax +- noise error for each sigma_max, and the numbers the text quotes
# ------------------------------------------
for sigma_max in sigma_max_deg:
    with open(path_latex + f'table_vvmax_all_s{sigma_max:g}.tex', 'w') as f:
        f.write('\\begin{tabular}{ll' + 'c' * len(cuts) + '}\n\\hline\\hline\n\\noalign{\\smallskip}\n'
                f'Dataset & FWHM$_{{\\rm end}}$ & \\multicolumn{{{len(cuts)}}}{{c}}{{Latitude cut}} \\\\\n'
                f'\\cline{{3-{len(cuts) + 2}}}\n\\noalign{{\\smallskip}}\n'
                ' & & ' + ' & '.join(f'$|b| \\geq {b:g}^\\circ$' for b in cuts) + ' \\\\\n'
                '\\noalign{\\smallskip}\n\\hline\n\\noalign{\\smallskip}\n')
        for k, survey in enumerate(surveys):
            for i, fwhm in enumerate(fwhm_list):
                cells = []
                for b_min in cuts:
                    v, e = value(survey, fwhm, sigma_max, b_min), value(survey, fwhm, sigma_max, b_min, sigma_noise)
                    cells.append(f'${v:.3f} \\pm {e:.3f}$' if np.isfinite(v) else '--')
                f.write(f'{survey_label[survey] if i == 0 else ""} & ${fwhm:g}^\\circ$ & ' + ' & '.join(cells) + ' \\\\\n')
            f.write('\\noalign{\\smallskip}\n' + ('\\hline\n\\noalign{\\smallskip}\n' if k < len(surveys) - 1 else ''))
        f.write('\\hline\n\\end{tabular}\n')

numbers = {'sigmazero': f'{sigma_max_deg[0]:g}', 'sigmasecond': f'{sigma_max_deg[1]:g}', 'fwhmzero': f'{fiducial_fwhm:g}',
           'fwhmmin': f'{fwhm_list[0]:g}', 'fwhmmax': f'{fwhm_list[-1]:g}', 'nsidelocal': nside_local, 'dlstep': shifts[1],
           'dlsecond': shifts[2], 'dlmax': shifts[-1]}
with open(path_latex + 'numbers.tex', 'w') as f:
    for key, number in numbers.items():
        f.write(f'\\newcommand{{\\{key}}}{{{number}}}\n')
    f.write('\\newif\\ifobjects\n' + ('\\objectstrue\n' if mask_sources else '\\objectsfalse\n')) # are the bright sources masked?
print(f'table and numbers in {path_latex}')
