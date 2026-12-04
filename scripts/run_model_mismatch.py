import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.optical_model import A_SCAT, B_SCAT, DEFAULT_SEED, KAPPA, K_CAL, build_forward_matrix, compute_background_terms
from src.nnls_solver import invert_spectrum_nnls
from scripts.run_simulation import ANALYSIS_HOURS, N_TRAJECTORIES, compute_metrics


def run_mismatch_scenario(name, scat_a_scale=1.0, scat_b_shift=0.0, wp_misestimation_g=0.0,
                          bg_drift_scale=1.0, dpf_rand_sd=0.0):
    """Data are generated with perturbed physics (M_true, background) and inverted with the
    nominal matrix, so forward and inverse models differ (avoids the inverse crime).
    dpf_rand_sd: per-infant random multiplicative DPF error on each of the 10 channels."""
    rng = np.random.default_rng(DEFAULT_SEED)
    g_nom, s_nom = compute_background_terms()
    y_true_list, y_pred_list = [], []
    for _ in range(N_TRAJECTORIES):
        w_p_true = float(np.clip(rng.normal(3100.0, 450.0), 2000.0, 4200.0))
        w_p_assumed = float(np.clip(w_p_true + wp_misestimation_g, 2000.0, 4200.0))
        c_mel = float(rng.uniform(0.12, 0.75))
        c_hbo2_base = float(rng.uniform(8.0, 16.0))
        c_hhb_base = float(rng.uniform(2.0, 6.0))
        peak_tcb = float(rng.uniform(4.0, 21.4))
        peak_hour = float(rng.uniform(60.0, 120.0))
        width = float(rng.uniform(0.75, 1.05))
        M_true = build_forward_matrix(w_p=w_p_true, a_scat=A_SCAT * scat_a_scale,
                                      b_scat=B_SCAT + scat_b_shift, kappa=KAPPA)
        if dpf_rand_sd > 0:
            M_true = M_true * rng.normal(1.0, dpf_rand_sd, size=(10, 1))
        M_nominal = build_forward_matrix(w_p=w_p_assumed)
        for age_h in ANALYSIS_HOURS:
            tcb_ref = float(np.clip(peak_tcb * np.exp(-0.5 * ((np.log(age_h / peak_hour)) / width) ** 2), 1.2, 21.5))
            c_bil = tcb_ref / K_CAL
            c_hbo2 = float(max(0.1, c_hbo2_base * rng.normal(1.0, 0.03)))
            c_hhb = float(max(0.1, c_hhb_base * rng.normal(1.0, 0.03)))
            theta_true = np.array([c_bil, c_hbo2, c_hhb, c_mel])
            psi_clean = M_true @ theta_true + (g_nom + s_nom) * bg_drift_scale
            ratio_noisy = np.exp(-psi_clean) * rng.normal(1.0, 0.004, size=10) + rng.normal(0.0, 0.0008, size=10)
            ratio_noisy = np.clip(ratio_noisy, 1e-6, 1.0)
            psi_noisy = -np.log(ratio_noisy)
            tcb_est, _, _ = invert_spectrum_nnls(psi_noisy, M_nominal, g_nom, s_nom)
            y_true_list.append(tcb_ref)
            y_pred_list.append(tcb_est)
    m = compute_metrics(np.array(y_true_list), np.array(y_pred_list))
    print(f"[{name}] MAE: {m['MAE_mg_dL']} | RMSE: {m['RMSE_mg_dL']} | R2: {m['R2']} | "
          f"Bias: {m['Bland_Altman_Bias']} | LoA: {m['LoA_Lower']}..{m['LoA_Upper']}")
    return m


def main():
    print("=== Model-Mismatch Sensitivity Evaluation (Seed=20260914) ===")
    run_mismatch_scenario("0. Baseline (matched)")
    run_mismatch_scenario("1. Scattering amplitude +15%", scat_a_scale=1.15)
    run_mismatch_scenario("2. Scattering exponent +0.20", scat_b_shift=0.20)
    run_mismatch_scenario("3. Wp proxy error +300 g", wp_misestimation_g=300.0)
    run_mismatch_scenario("4. Uncompensated background +10%", bg_drift_scale=1.10)
    run_mismatch_scenario("5. Random per-channel DPF error (SD 5%)", dpf_rand_sd=0.05)
    run_mismatch_scenario("6. Random per-channel DPF error (SD 10%)", dpf_rand_sd=0.10)
    run_mismatch_scenario("7. Combined (a+15%, b+0.15, Wp+250 g, bg+5%)", scat_a_scale=1.15,
                          scat_b_shift=0.15, wp_misestimation_g=250.0, bg_drift_scale=1.05)


if __name__ == "__main__":
    main()
