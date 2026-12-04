import numpy as np

# Reproducibility seed (Section VII-A)
DEFAULT_SEED = 20260914

# Wavelengths (nm) and source-detector separations (mm -> cm)
WAVELENGTHS_NM = np.array([460.0, 550.0, 660.0, 850.0, 940.0])
SDS_MM = np.array([2.0, 5.0])
SDS_CM = SDS_MM / 10.0

# Extinction spectra (Table III). Bilirubin/Hb tabulated in cm^-1 M^-1,
# converted here to cm^-1 uM^-1 (x1e-6); melanin in cm^-1 per unit C_mel.
EPSILON = np.array([
    [5.5e4 * 1e-6, 4.5e4 * 1e-6, 8.0e4 * 1e-6, 1.98],    # 460 nm
    [6.0e3 * 1e-6, 4.6e4 * 1e-6, 5.0e4 * 1e-6, 1.09],    # 550 nm
    [0.0,          3.2e2 * 1e-6, 3.23e3 * 1e-6, 0.60],   # 660 nm
    [0.0,          1.06e3 * 1e-6, 6.9e2 * 1e-6, 0.26],   # 850 nm
    [0.0,          1.21e3 * 1e-6, 6.9e2 * 1e-6, 0.18],   # 940 nm
], dtype=float)

# Simulation coefficients (Table IV)
A_SCAT = 15.0       # cm^-1
B_SCAT = 1.2
D_RES = 0.05
GAMMA_RES = 1.0
G0 = 0.30           # cm^-1
L0_CM = 0.3         # 3 mm
W0_G = 3000.0       # g
KAPPA = 0.15
K_CAL = 1.17        # mg/dL per uM

# Nominal reference composition for mu_a,ref (HbO2 10 uM, HHb 3 uM, C_mel 0.4)
C_REF = np.array([0.0, 10.0, 3.0, 0.4], dtype=float)
MU_A_REF = EPSILON @ C_REF


def compute_dpf(wavelengths, sds_cm, w_p, a_scat=A_SCAT, b_scat=B_SCAT,
                l0_cm=L0_CM, w0_g=W0_G, kappa=KAPPA, mu_a_ref=MU_A_REF):
    """DPF(lambda, Ls, Wp) via Eqs. (3) and (4). Returns (5, 2)."""
    mu_s_prime = a_scat * (wavelengths / 500.0) ** (-b_scat)
    base_dpf = 0.5 * np.sqrt((3.0 * mu_s_prime) / mu_a_ref)
    geom_factor = 1.0 - np.exp(-sds_cm / l0_cm)
    weight_factor = (w_p / w0_g) ** kappa
    return np.outer(base_dpf, geom_factor) * weight_factor


def build_forward_matrix(w_p, wavelengths=WAVELENGTHS_NM, sds_cm=SDS_CM,
                         epsilon=EPSILON, a_scat=A_SCAT, b_scat=B_SCAT, kappa=KAPPA):
    """10x4 Modified Beer-Lambert sensitivity matrix M (rows: SDS-major, then wavelength)."""
    dpf = compute_dpf(wavelengths, sds_cm, w_p, a_scat=a_scat, b_scat=b_scat, kappa=kappa)
    eff = dpf * sds_cm[None, :]
    M = np.zeros((len(wavelengths) * len(sds_cm), 4), dtype=float)
    row = 0
    for s_idx in range(len(sds_cm)):
        for w_idx in range(len(wavelengths)):
            M[row, :] = epsilon[w_idx, :] * eff[w_idx, s_idx]
            row += 1
    return M


def compute_background_terms(wavelengths=WAVELENGTHS_NM, sds_cm=SDS_CM,
                             g0=G0, d_res=D_RES, gamma_res=GAMMA_RES):
    """Stacked 10-element G(Ls) and S(lambda) vectors (Eqs. 2, 5)."""
    g_vec = np.repeat(g0 * sds_cm, len(wavelengths))
    s_vec = np.tile(d_res * (wavelengths / 500.0) ** (-gamma_res), len(sds_cm))
    return g_vec, s_vec
