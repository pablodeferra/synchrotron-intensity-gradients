# Functions of the SIGs analysis, in the order the programs use them.
# Maps are HEALPix, RING ordering, Galactic coordinates.
import numpy as np
import healpy as hp
import pymaster as nmt
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from astropy.io import fits
from scipy.spatial import cKDTree


# ==========================================
# Reading the maps
# ==========================================

def read_map(file, field):
    """One or several columns of a HEALPix file, in RING ordering, as float64."""
    return np.asarray(hp.read_map(file, field=field, nest=False, dtype=np.float64))


def read_intensity(survey):
    """Stokes I [K], noise rms per pixel [K] and valid pixels of an intensity map (its entry of config.intensity).
    No noise rms (None) for BeyondPlanck: its noise comes from the Gibbs samples."""
    I = read_map(survey['file'], survey['field'])
    valid = np.isfinite(I) & (I > -1e20)
    if 'blank' in survey: # the map's own blank value (Reich: Cas A)
        valid &= I != survey['blank']
    I = np.where(valid, I * survey['unit_to_K'], 0.0)

    noise = survey['noise']
    sigma = None
    if noise['kind'] == 'sensitivity': # sigma0 / SENSITIVITY column (CHIPASS)
        sens = read_map(survey['file'], noise['field'])
        valid &= sens > 0
        sigma = noise['sigma0_K'] / np.where(valid, sens, 1.0)
    elif noise['kind'] == 'zones': # constant sigma in zones of equatorial coordinates (Haslam, Reich)
        theta, phi = hp.pix2ang(hp.npix2nside(I.size), np.arange(I.size))
        theta_eq, phi_eq = hp.Rotator(coord=['G', 'C'])(theta, phi)
        ra_h, dec = (np.degrees(phi_eq) % 360.0) / 15.0, 90.0 - np.degrees(theta_eq)
        sigma = np.zeros(I.size)
        for s, ra0, ra1, dec0 in noise['zones']: # later rows overwrite earlier ones; RA min > max wraps through 0h
            in_ra = (ra_h >= ra0) & (ra_h < ra1) if ra0 < ra1 else (ra_h >= ra0) | (ra_h < ra1)
            sigma[in_ra & (dec >= dec0)] = s
        if np.any(sigma[valid] <= 0):
            raise ValueError('the noise zones do not cover every valid pixel')
    elif noise['kind'] == 'constant': # the same sigma everywhere (S-PASS, STAPS, GMIMS-HBN)
        sigma = np.full(I.size, float(noise['sigma_K']))
    if sigma is not None:
        sigma = np.where(valid, sigma, 0.0)
    return np.where(valid, I, 0.0), sigma, valid


def read_eb_alm(file, lmax):
    """E and B a_lm of a file (HDUs 1 and 2), cut at lmax, complex128."""
    out = []
    for hdu in (1, 2):
        alm = hp.read_alm(file, hdu=hdu)
        lmax_file = hp.Alm.getlmax(alm.size)
        out.append(hp.resize_alm(alm, lmax_file, lmax_file, lmax, lmax).astype(np.complex128))
    return out


def read_polarization(file, cosmo_convention):
    """Q, U [mK_RJ] of one of Roke's maps, after checking its polarization convention (POLCONV)."""
    polconv = fits.getheader(file, 1).get('POLCONV', '').strip()
    if (polconv == 'COSMO') != cosmo_convention:
        raise ValueError(f'{file}: POLCONV = {polconv} does not match cosmo_convention of config.py')
    return read_map(file, (0, 1))


def read_polarization_noise(file, n_real):
    """The first n_real noise realisations (Q, U) of one of Roke's files: shape (n_real, 2, npix), float32."""
    with fits.open(file, memmap=True) as hdul:
        return np.ascontiguousarray(hdul[0].data[:n_real], dtype=np.float32)

# ==========================================
# Footprints, holes and apodization
# ==========================================

def split_missing(valid, nside, pole='N'):
    """Split the missing pixels into the outside of the footprint and holes inside it.

    The outside is the missing region around the celestial pole the survey does not see: the north
    one for a southern survey (pole = 'N'), the south one for a northern survey (pole = 'S'). It is
    grown from the pole through missing pixels until it meets observed pixels. The missing pixels it
    does not reach are holes. A full-sky map observes the pole, so all its missing pixels are holes.
    """
    missing = ~valid
    outside = np.zeros(valid.size, dtype=bool)

    # Pixel of the celestial pole
    theta, phi = hp.Rotator(coord=['C', 'G'])(0.0 if pole == 'N' else np.pi, 0.0)
    pole_pixel = hp.ang2pix(nside, theta, phi)

    # Grow the outside from the pole, adding at each round the missing neighbours of the pixels added before
    if missing[pole_pixel]:
        outside[pole_pixel] = True
        new = np.array([pole_pixel])
        while new.size > 0:
            neighbours = hp.get_all_neighbours(nside, new).ravel() # 8 per pixel, -1 if none
            neighbours = neighbours[neighbours >= 0]
            new = np.unique(neighbours[missing[neighbours] & ~outside[neighbours]])
            outside[new] = True

    holes = missing & ~outside
    return outside, holes


def inpaint(m, holes, nside):
    """Fill the holes ring by ring, from their edges inwards: each pixel gets the mean of its neighbours already filled."""
    m = m.copy()
    filled = ~holes
    todo = np.where(holes)[0] # hole pixels still to fill
    neighbours = hp.get_all_neighbours(nside, todo) # (8, number of pixels), -1 if none
    while todo.size > 0:
        usable = (neighbours >= 0) & filled[neighbours] # neighbours already filled
        n_usable = usable.sum(axis=0)
        edge = n_usable > 0 # pixels with a filled neighbour: filled now
        total = np.where(usable, m[neighbours], 0.0).sum(axis=0)
        m[todo[edge]] = total[edge] / n_usable[edge]
        filled[todo[edge]] = True
        todo, neighbours = todo[~edge], neighbours[:, ~edge] # the others wait for the next ring
    return m


def apodize(footprint, apo_deg):
    """C2 apodization of a footprint (NaMaster): 0 outside, rising to 1 over apo_deg inside."""
    return nmt.mask_apodization(footprint.astype(np.float64), aposize=apo_deg, apotype='C2')


def distance_to(flagged, nside_flagged, nside_out):
    """Angle [deg] from the centre of each nside_out pixel to the nearest flagged pixel (+inf if there is none)."""
    npix_out = hp.nside2npix(nside_out)
    if not flagged.any():
        return np.full(npix_out, np.inf)

    # Pixel centres as unit vectors (x, y, z)
    flagged_xyz = np.array(hp.pix2vec(nside_flagged, np.where(flagged)[0])).T
    out_xyz = np.array(hp.pix2vec(nside_out, np.arange(npix_out))).T

    # Straight-line distance to the nearest flagged pixel; the tree finds it without trying every flagged pixel
    chord, _ = cKDTree(flagged_xyz).query(out_xyz)

    # Straight-line distance between unit vectors -> angle on the sphere: chord = 2 sin(angle / 2)
    return np.degrees(2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)))


# ==========================================
# Smoothing and gradients (in harmonic space)
# ==========================================

def smoothing_filter(beam_fwhm_arcmin, fwhm, lmax, nside_out, taper_lstart_frac, pol=False):
    """F_l that takes a map from its own Gaussian beam to the beam of Roke's Q, U maps at FWHM_end.

    pol=False for the a_lm of an intensity map, pol=True for the E, B a_lm of a polarization map.
    """
    # cos^2 taper from taper_lstart_frac * lmax to lmax
    ell = np.arange(lmax + 1)
    lstart = int(taper_lstart_frac * lmax)
    taper = np.cos(0.5 * np.pi * np.clip((ell - lstart) / (lmax - lstart), 0.0, 1.0))**2

    # Target: Gaussian of FWHM_end with the taper; native: the map's own Gaussian beam.
    # Roke's maps also carry the pixel window of nside_out (NOTES.md (3))
    if pol: # healpy's beam and pixel window for E and B
        target = hp.gauss_beam(np.radians(fwhm), lmax=lmax, pol=True)[:, 1] * taper
        native = hp.gauss_beam(np.radians(beam_fwhm_arcmin / 60.0), lmax=lmax, pol=True)[:, 1]
        F_l = target / native * hp.pixwin(nside_out, pol=True, lmax=lmax)[1][:lmax + 1]
        F_l[:2] = 0.0 # a spin-2 field has no monopole or dipole
    else:
        target = hp.gauss_beam(np.radians(fwhm), lmax=lmax) * taper
        native = hp.gauss_beam(np.radians(beam_fwhm_arcmin / 60.0), lmax=lmax)
        F_l = target / native * hp.pixwin(nside_out, lmax=lmax)[:lmax + 1]
    return F_l


def smoothed_map_and_gradient(alm, F_l, nside):
    """Map filtered by F_l and its exact gradient (d/dl, d/db) [per deg], at nside."""
    lmax = hp.Alm.getlmax(alm.size)
    m, d_theta, d_phi = hp.alm2map_der1(hp.almxfl(alm, F_l), nside, lmax=lmax) # d_phi is already divided by sin(theta)
    return m, d_phi * (np.pi / 180.0), -d_theta * (np.pi / 180.0) # d/db = -d/dtheta


def qu_from_eb_alm(alm_e, alm_b, nside):
    """Q, U maps of E, B a_lm, at nside."""
    lmax = hp.Alm.getlmax(alm_e.size)
    _, Q, U = hp.alm2map([np.zeros_like(alm_e), alm_e, alm_b], nside, lmax=lmax, pol=True)
    return Q, U


# ==========================================
# Noise of the intensity maps
# ==========================================

def beam_noise_rms(var, apodization, beam_fwhm_arcmin):
    """rms per pixel of the white noise that, multiplied by the beam, has variance var per pixel (NOTES.md (4)).

    Noise correlated on the beam scale: C_l = 4 pi sigma_beam^2 sigma_I^2 b_l^2. Apodized like the data.
    """
    nside = hp.npix2nside(var.size)
    sigma_beam = np.radians(beam_fwhm_arcmin / 60.0) / np.sqrt(8.0 * np.log(2.0))
    area = 4.0 * np.pi * sigma_beam**2
    return np.sqrt(var * area / hp.nside2pixarea(nside)) * apodization


def commander_alm(real, lmax):
    """Commander real a_lm (index l^2 + l + m, m = -l ... l) -> healpy complex a_lm up to lmax.

    a_l0 = r_l0 and a_lm = (r_l,m + i r_l,-m) / sqrt(2) for m > 0 (checked against the BeyondPlanck mean map).
    """
    ell, m = hp.Alm.getlm(lmax)
    base = ell * ell + ell
    return np.where(m == 0, real[base], (real[base + m] + 1j * real[base - m]) / np.sqrt(2.0)).astype(np.complex128)


# ==========================================
# Angles of the field, their uncertainty and the masks
# ==========================================

def orientation_from_gradient(g_l, g_b):
    """Field orientation (u, v) given by an intensity gradient: the gradient rotated by -90 deg."""
    return g_b, -g_l


def orientation_from_qu(Q, U, cosmo_convention):
    """Field orientation (u, v) given by Q, U: the polarization angle rotated by 90 deg.

    psi_IAU = 0.5 arctan2(U_IAU, Q), from Galactic north towards increasing l, with U_IAU = -U for COSMO maps.
    """
    psi = 0.5 * np.arctan2(-U if cosmo_convention else U, Q)
    return np.cos(psi), -np.sin(psi)


def doubled_angle(u, v):
    """cos 2a, sin 2a of the angle a of the orientation (u, v)."""
    r2 = u**2 + v**2
    with np.errstate(invalid='ignore', divide='ignore'): # r2 = 0 outside the footprint
        return (u**2 - v**2) / r2, 2.0 * u * v / r2


def relative_angle(u1, v1, u2, v2):
    """Angle phi [rad] in [-90, 90) deg from orientation 1 to orientation 2: 0 parallel, +-90 deg perpendicular."""
    phi = np.arctan2(u1 * v2 - v1 * u2, u1 * u2 + v1 * v2)
    return (phi + 0.5 * np.pi) % np.pi - 0.5 * np.pi


def std_from_resultant(R):
    """Circular std [rad] of an orientation, 0.5 sqrt(-2 ln R), from the mean resultant length R of the
    doubled angle (as in Roke's release)."""
    return 0.5 * np.sqrt(-2.0 * np.log(np.clip(R, 1e-12, 1.0)))


def distance_to_sources(sources, nside):
    """Angle [deg] from every pixel centre to each bright source of config.sources: {name: map}."""
    vec = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
    out = {}
    for name, (l, b, _) in sources.items():
        cos_d = np.clip(hp.ang2vec(l, b, lonlat=True) @ vec, -1.0, 1.0)
        out[name] = np.degrees(np.arccos(cos_d))
    return out


# ==========================================
# Statistics of the relative angle
# ==========================================

def orientation(map_name, x, y, polarization):
    """Field orientation (u, v) given by a map: SIG_{survey} from its gradient (x, y = dI/dl, dI/db),
    B_{pol_map} from its polarization (x, y = Q, U; its convention from config.polarization)."""
    if map_name.startswith('SIG_'):
        return orientation_from_gradient(x, y)
    return orientation_from_qu(x, y, polarization[map_name[2:]]['cosmo_convention'])


# ==========================================
# Null tests: B moved over another part of the sky
# ==========================================

def mirror_pixels(nside, kind):
    """Pixel whose centre is the mirror image of each pixel centre: kind 'l' (l -> -l), 'b' (b -> -b) or 'lb' (both).
    Exact: the mirror image of a HEALPix pixel centre is a pixel centre, so nothing is interpolated."""
    theta, phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    if 'l' in kind:
        phi = (-phi) % (2 * np.pi)
    if 'b' in kind:
        theta = np.pi - theta
    return hp.ang2pix(nside, theta, phi)


# ==========================================
# Figures
# ==========================================

def tint(color, alpha):
    """Opaque colour: color at opacity alpha over white."""
    return tuple(1.0 - alpha * (1.0 - np.array(to_rgb(color))))


def sky_grid(n_rows, n_cols, width, label_w=0.95, bottom=0.45, top=0.1, title_h=0.2):
    """Figure of n_rows x n_cols Mollweide panels on a fixed grid [inches], so that titles, labels, legends and
    colour bars never overlap a map. Returns the figure, rect(i, j) (the place of panel i, j) and the height of
    the space below the panels, as a fraction of the figure."""
    panel_w = (width - label_w) / n_cols
    map_h = 0.5 * panel_w
    row_h = map_h + title_h
    height = top + n_rows * row_h + bottom
    fig = plt.figure(figsize=(width, height))

    def rect(i, j):
        return [(label_w + j * panel_w + 0.02) / width, (bottom + (n_rows - 1 - i) * row_h) / height,
                (panel_w - 0.04) / width, map_h / height]
    return fig, rect, bottom / height


def sky(fig, rect, m, cmap, vmin, vmax, title='', bad='white', title_size=6.5, norm=None):
    """Mollweide panel of map m at rect of fig, with a graticule every 30 deg in b and 60 deg in l."""
    fig.add_axes(rect)
    hp.mollview(m, fig=fig.number, hold=True, title=title, cmap=cmap, min=vmin, max=vmax, cbar=False, notext=True,
                badcolor=bad, bgcolor='white', xsize=700, norm=norm)
    ax = plt.gca()
    ax.title.set_fontsize(title_size)
    ax.graticule(dpar=30, dmer=60, lw=0.2, color='0.45', alpha=0.5) # the panel's own method: hp.graticule draws on every panel
    return ax


def row_label(fig, rect, i, text):
    """Label at the left of row i of a sky grid."""
    r = rect(i, 0)
    fig.text(r[0] - 0.08 / fig.get_figwidth(), r[1] + 0.5 * r[3], text, ha='right', va='center', fontsize=7)


def col_label(fig, rect, j, text, pad_in=0.2, size=7.5):
    """Label above column j of a sky grid (above the titles of the panels)."""
    r = rect(0, j)
    fig.text(r[0] + 0.5 * r[2], r[1] + r[3] + pad_in / fig.get_figheight(), text, ha='center', va='bottom', fontsize=size)
