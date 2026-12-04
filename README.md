# Wearable Non-Invasive Neonatal Bilirubin Monitoring: Simulation and NNLS Inversion

Code for the 5-wavelength (460, 550, 660, 850, 940 nm), dual source-detector separation (2 and 5 mm)
Modified Beer-Lambert forward model with Non-Negative Least Squares (NNLS) chromophore inversion.
Simulation only. No clinical data are used and no clinical validation is claimed.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_simulation.py
python scripts/run_model_mismatch.py
```
Tested with NumPy >= 1.26, SciPy >= 1.11, pandas >= 2.1.

## Contents
- `src/optical_model.py`: extinction spectra (Table III), coefficients (Table IV), DPF (Eqs. 3-4), forward matrix M, background terms G and S.
- `src/nnls_solver.py`: baseline subtraction, `scipy.optimize.nnls` (Eq. 7), TcB = k*C_TcB (Eq. 8), rate of rise (Eq. 9).
- `scripts/run_simulation.py`: 1,500 trajectories x 8 analysis points (seed 20260914), overall metrics and melanin-stratified metrics. Writes `outputs/synthetic_dataset_results.csv`.
- `scripts/run_model_mismatch.py`: data generated with perturbed physics, inverted with the nominal matrix (inverse-crime test).
- `outputs/`: console results from the last run.

## Note on matching the paper
The matched-model baseline from these scripts is MAE 0.519, RMSE 0.656, R2 0.984 mg/dL.
The paper's Table VI reports MAE 0.528, RMSE 0.669, R2 0.9771. Confirm which run
produced the paper's tables before archiving this repository (e.g., on Zenodo).

## License / DOI
Add a LICENSE and a Zenodo DOI here once the repository is published.
