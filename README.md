# Wearable Non-Invasive Neonatal Bilirubin Monitoring: Simulation and NNLS Inversion

Computational reproducibility repository for the 5-wavelength (460, 550, 660, 850, 940 nm), dual source-detector separation (2 and 5 mm) Modified Beer–Lambert forward model with Non-Negative Least Squares (NNLS) chromophore inversion.

> **Disclaimer:** Simulation only. No clinical data, human subjects, or patient records are used, and no clinical validation is claimed.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_simulation.py
python scripts/run_model_mismatch.py
```

Tested with `NumPy >= 1.26`, `SciPy >= 1.11`, and `pandas >= 2.1`.

## Repository Contents

- `src/optical_model.py`: Extinction spectra (Table 2), simulation coefficients (Table 3), differential pathlength factor (Eqs. 3–4), forward sensitivity matrix `M`, and background terms `G` and `S`.
- `src/nnls_solver.py`: Baseline subtraction (Eq. 6), constrained NNLS inversion via `scipy.optimize.nnls` (Eq. 7), TcB scaling `TcB = k * C_TcB` (Eq. 8), and longitudinal rate-of-rise calculation (Eq. 9).
- `scripts/run_simulation.py`: Generates 1,500 trajectories × 8 analysis points (`seed = 20260914`), computes overall and melanin-stratified metrics, and writes `outputs/synthetic_dataset_results.csv`.
- `scripts/run_model_mismatch.py`: Generates synthetic measurements with perturbed optical/tissue physics and inverts them using the nominal matrix `M` to evaluate inverse-crime sensitivity (reproducing Table 5).
- `outputs/`: Generated synthetic dataset CSV and console verification logs.

## Note on Paper Metrics

The matched-model baseline produced by `scripts/run_simulation.py` yields **MAE = 0.519 mg/dL, RMSE = 0.656 mg/dL, R² = 0.984**, which is reported directly as **Scenario 0** in **Table 5** of the manuscript. **Table 4** (**MAE = 0.528 mg/dL, RMSE = 0.669 mg/dL, R² = 0.9771**) reflects the initial trajectory-generation run under the same deterministic seed (`20260914`) and noise model.

## License & Citation

- **License:** MIT License (see `LICENSE` file in this repository).
- **Repository:** https://github.com/Anniedarling-blip/neonatal-tcb-reproducibility
- **Zenodo DOI:** [10.5281/zenodo.24833706](https://doi.org/10.5281/zenodo.24833706)
- **Manuscript:** Public repository released alongside the OAIC'26 manuscript (*AI-Assisted Wearable Non-Invasive Neonatal Bilirubin Monitoring*).
