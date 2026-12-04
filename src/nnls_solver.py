import numpy as np
from scipy.optimize import nnls
from src.optical_model import K_CAL


def invert_spectrum_nnls(psi_measured, M, g_vec, s_vec, k_cal=K_CAL):
    """Algorithm 1 steps 2-5: baseline subtraction, NNLS (Eq. 7), TcB = k*C_TcB (Eq. 8)."""
    psi_corr = psi_measured - g_vec - s_vec
    theta_hat, residual_norm = nnls(M, psi_corr)
    return float(k_cal * theta_hat[0]), theta_hat, float(residual_norm)


def compute_rate_of_rise(tcb_series, time_hours):
    """Eq. (9): d(TcB)/dt in mg/dL/h."""
    return np.diff(tcb_series) / np.diff(time_hours)
