import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.optical_model import DEFAULT_SEED, K_CAL, build_forward_matrix, compute_background_terms
from src.nnls_solver import invert_spectrum_nnls

N_TRAJECTORIES = 1500
ANALYSIS_HOURS = np.array([12.0, 24.0, 36.0, 48.0, 72.0, 96.0, 168.0, 336.0])


def compute_metrics(y_true, y_pred):
    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mape = float(np.mean(np.abs(diff) / np.maximum(y_true, 1e-6)) * 100.0)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    return {"N": len(y_true), "MAE_mg_dL": round(mae, 3), "RMSE_mg_dL": round(rmse, 3),
            "R2": round(1 - ss_res / ss_tot, 4), "MAPE_pct": round(mape, 2),
            "Bland_Altman_Bias": round(bias, 3),
            "LoA_Lower": round(bias - 1.96 * sd, 3), "LoA_Upper": round(bias + 1.96 * sd, 3)}


def main():
    rng = np.random.default_rng(DEFAULT_SEED)
    g_vec, s_vec = compute_background_terms()
    records = []
    for traj_idx in range(1, N_TRAJECTORIES + 1):
        w_p = float(np.clip(rng.normal(3100.0, 450.0), 2000.0, 4200.0))
        c_mel = float(rng.uniform(0.12, 0.75))
        c_hbo2_base = float(rng.uniform(8.0, 16.0))
        c_hhb_base = float(rng.uniform(2.0, 6.0))
        peak_tcb = float(rng.uniform(4.0, 21.4))
        peak_hour = float(rng.uniform(60.0, 120.0))
        width = float(rng.uniform(0.75, 1.05))
        M = build_forward_matrix(w_p=w_p)
        for age_h in ANALYSIS_HOURS:
            tcb_ref = float(np.clip(peak_tcb * np.exp(-0.5 * ((np.log(age_h / peak_hour)) / width) ** 2), 1.2, 21.5))
            c_bil = tcb_ref / K_CAL
            c_hbo2 = float(max(0.1, c_hbo2_base * rng.normal(1.0, 0.03)))
            c_hhb = float(max(0.1, c_hhb_base * rng.normal(1.0, 0.03)))
            theta_true = np.array([c_bil, c_hbo2, c_hhb, c_mel])
            psi_clean = M @ theta_true + g_vec + s_vec
            ratio_noisy = np.exp(-psi_clean) * rng.normal(1.0, 0.004, size=10) + rng.normal(0.0, 0.0008, size=10)
            ratio_noisy = np.clip(ratio_noisy, 1e-6, 1.0)
            psi_noisy = -np.log(ratio_noisy)
            tcb_est, theta_hat, res_norm = invert_spectrum_nnls(psi_noisy, M, g_vec, s_vec)
            records.append({"trajectory_id": f"SIM_{traj_idx:04d}", "Wp_g": round(w_p, 1), "age_h": int(age_h),
                            "Psi_460_2mm": round(float(psi_noisy[0]), 4), "Psi_550_2mm": round(float(psi_noisy[1]), 4),
                            "Psi_660_2mm": round(float(psi_noisy[2]), 4), "B_ref_mg_dL": round(tcb_ref, 3),
                            "TcB_est_mg_dL": round(tcb_est, 3), "C_mel": round(c_mel, 4),
                            "residual_norm": round(res_norm, 6)})
    df = pd.DataFrame(records)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/synthetic_dataset_results.csv", index=False)
    print("=== Overall Synthetic Reconstruction Metrics (Seed=20260914) ===")
    for k, v in compute_metrics(df["B_ref_mg_dL"].values, df["TcB_est_mg_dL"].values).items():
        print(f"  {k}: {v}")
    print("\n=== Pigmentation-Stratified Error Breakdown ===")
    bins = [0.12, 0.35, 0.55, 0.7501]
    labels = ["Low (0.12-<0.35)", "Intermediate (0.35-<0.55)", "High (0.55-0.75)"]
    df["melanin_group"] = pd.cut(df["C_mel"], bins=bins, labels=labels, right=False)
    for label in labels:
        sub = df[df["melanin_group"] == label]
        m = compute_metrics(sub["B_ref_mg_dL"].values, sub["TcB_est_mg_dL"].values)
        print(f"  {label}: n={m['N']}, MAE={m['MAE_mg_dL']}, RMSE={m['RMSE_mg_dL']}")


if __name__ == "__main__":
    main()
