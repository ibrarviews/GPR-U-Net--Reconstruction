# GPR-UNetpp-Reconstruction

**A Multi-Scale U-Net++ Framework for Robust Reconstruction of 
Incomplete Ground-Penetrating Radar Data**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20487657.svg)](https://doi.org/10.5281/zenodo.20487657)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![MATLAB](https://img.shields.io/badge/MATLAB-R2019b%2B-blue.svg)]()
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)]()

## Overview

This repository contains the complete MATLAB and Python source code 
for the manuscript:

> **A Multi-Scale U-Net++ Framework for Robust Reconstruction of 
> Incomplete Ground-Penetrating Radar Data**  
> Ibrar Iqbal, Wang Honghua, Bin Xiong, Lu Yuguo  
> *Journal of Applied Geophysics*, 2026  
> Manuscript No. APPGEO-D-25-00590R1

The proposed framework reconstructs missing and corrupted GPR B-scan 
traces using a U-Net++ architecture enhanced with nested dense skip 
connections, multi-scale feature aggregation, and squeeze-and-excitation 
(SE) attention blocks. It is evaluated against linear trace interpolation, 
curvelet-domain POCS, RFDB-U-Net, and standard U-Net baselines on both 
synthetic and field-acquired GPR datasets. The repository also includes 
a downstream layered Kirchhoff migration validation experiment 
demonstrating that high-fidelity reconstruction directly improves 
geophysical imaging accuracy.
GPR-UNetpp-Reconstruction/
│
├── matlab/ # MATLAB scripts
│ ├── ricker_wavelet.m # Ricker wavelet (300 MHz)
│ ├── gpr_synthetic_figure6.m # Synthetic B-scan generation (Fig. 6)
│ ├── generate_figure5.m # Training convergence + bar chart
│ ├── generate_figure10.m # Synthetic waveform comparison (Fig. 10)
│ ├── generate_figure14.m # Field waveform comparison (Fig. 14)
│ ├── generate_FK_spectra_figure13.m # Field F-K spectra (Fig. 13)
│ ├── generate_downstream_metrics_figure.m # Downstream metrics (Fig. 12)
│ ├── kirchhoff_layered_v2.m # Layered Kirchhoff migration
│ ├── downstream_migration_rigorous.m # Downstream migration experiment
│ ├── linear_interp_reconstruction.m # Linear interpolation baseline
│ ├── statistical_significance_figure.m # Box plots + Wilcoxon tests
│ ├── simulate_loss.m # Trace removal and gap simulation
│ ├── compute_fk.m # 2D F-K transform
│ ├── load_bscan.m # B-scan data loading utility
│ ├── custom_fk_colormap.m # Custom F-K colormap
│ └── redwhiteblue.m # Diverging colormap
│
├── python/ # Python deep learning scripts
│ ├── unetpp_gpr.py # U-Net++ model (PyTorch)
│ ├── unetpp_architecture.py # Architecture diagram
│ ├── gpr_data_and_training.py # Dataset, training loop, evaluation
│ ├── gpr_reconstruction_comparison.py # Reconstruction pipeline
│ ├── rfdb_unet_inference.py # RFDB-U-Net inference script
│ ├── fk_spectra_comparison.py # F-K spectral analysis
│ ├── waveform_comparison.py # Waveform comparison plots
│ ├── training_metrics_comparison.py # Training metrics visualization
│ └── generate_figure.py # Figure generation utilities
│
├── data/ # Data (see Zenodo link below)
│ └── README.md
│
├── requirements.txt
├── LICENSE
└── README.md


---

## Key Features

- **U-Net++ with SE attention** — squeeze-and-excitation blocks at all 
  five nested intermediate nodes (reduction ratio r = 16)
- **Composite loss function** — MAE (λ₁=1.0) + SSIM (λ₂=0.5) + 
  Total Variation (λ₃=0.1)
- **Five-method comparison** — linear interpolation, curvelet POCS, 
  RFDB-U-Net, U-Net, and proposed U-Net++
- **Statistical validation** — Wilcoxon signed-rank tests across 100 
  test samples, p < 0.001
- **Downstream migration validation** — layered Kirchhoff migration 
  experiment confirming reconstruction quality improves geophysical 
  imaging accuracy
- **Architecture** — 3 encoder levels (64/128/256 ch), bottleneck 
  (512 ch), 5 nested nodes with SE, 3 decoder levels, ~2M parameters

---

## Reconstruction Results (Synthetic Dataset)

| Method | MAE ± std | SNR ± std (dB) | PSNR ± std (dB) |
|---|---|---|---|
| Linear Interpolation | 0.2515 ± 0.031 | −3.31 ± 1.18 | 7.12 ± 1.24 |
| Curvelet POCS | 0.0312 ± 0.0008 | 22.67 ± 0.06 | 28.53 ± 0.10 |
| RFDB-U-Net | 0.0416 ± 0.0048 | 3.26 ± 0.86 | 18.26 ± 0.96 |
| U-Net | 0.0184 ± 0.0019 | 27.21 ± 0.93 | 33.12 ± 0.93 |
| **U-Net++ (proposed)** | **0.0117 ± 0.0023** | **30.86 ± 0.95** | **36.97 ± 0.95** |

All U-Net++ improvements are statistically significant (p < 0.001, 
paired one-sided Wilcoxon signed-rank test, n=100).

---

## Downstream Migration Results

Layered Kirchhoff migration experiment validates that reconstruction 
quality directly improves downstream geophysical imaging. Metrics 
computed against the complete-data migration reference over 5 
reflectors and 246 lateral positions.

| Method | Pos. Error (mm) | NRMSE | SSIM |
|---|---|---|---|
| Corrupted input | 3.419 ± 3.431 | 0.3667 | 0.8721 |
| Linear interpolation | 2.227 ± 2.165 | 0.0231 | 0.9925 |
| POCS | 2.169 ± 2.233 | 0.1568 | 0.9752 |
| U-Net | 1.916 ± 2.209 | 0.0213 | 0.9945 |
| **U-Net++ (proposed)** | **2.066 ± 2.187** | **0.0212** | **0.9940** |

U-Net++ achieves the lowest migrated image NRMSE (0.0212) and 
maintains positioning accuracy substantially better than the corrupted 
baseline, directly demonstrating that high-fidelity reconstruction 
improves downstream migration imaging quality.

---

## RFDB-U-Net Additional Baseline

RFDB-U-Net (Dai et al., 2022) was added as an additional deep learning 
baseline in response to reviewer comments. Training details:

- **Architecture:** DoubleConv + RFDBBlock encoder-decoder, 11.9M parameters
- **Training:** 140 epochs, Adam lr=1×10⁻⁴, batch size 8, GPU T4
- **Loss:** Same composite loss as U-Net++ for fair comparison
- **Weights:** Available on Zenodo (DOI: 10.5281/zenodo.20487657)
- **Code:** `python/rfdb_unet_inference.py`

> Dai, Q., et al., 2022, DMRF-UNet: IEEE Transactions on Antennas 
> and Propagation, 70, 6313–6328.

---

## Dataset

Synthetic and field GPR datasets are archived on Zenodo:

> **Zenodo DOI:** [10.5281/zenodo.20487657](https://doi.org/10.5281/zenodo.20487657)

Contents:
- Synthetic GPR dataset (800 training / 100 validation / 100 test)
- RFDB-U-Net trained weights (`rfdb_checkpoint_140.pth`)
- Reconstructed B-scan arrays (`.npy` format)

Field GPR dataset available from the corresponding author upon 
reasonable request.

---

## Requirements

### Python

torch>=1.9.0
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.4.0
scikit-image>=0.18.0
pytorch-msssim>=1.0.0
h5py>=3.3.0

```bash
pip install -r requirements.txt
```

### MATLAB
- MATLAB R2019b or later
- Signal Processing Toolbox
- Image Processing Toolbox
- npy-matlab reader (for loading `.npy` files):
  `readNPY.m`, `readNPYheader.m`, `constructNPYheader.m`

---

## Usage

### Train U-Net++
```bash
python python/gpr_data_and_training.py --epochs 100 --lr 1e-4 --batch_size 8
```

### Run reconstruction comparison
```bash
python python/gpr_reconstruction_comparison.py --input data/synthetic_test/
```

### Run downstream migration experiment
```matlab
% In MATLAB — from the matlab/ directory
addpath('path/to/corrupt_bscan')
downstream_migration_rigorous
```

### Generate figures
```matlab
run('generate_figure5.m')    % Fig. 5 — training convergence
run('gpr_synthetic_figure6.m')  % Fig. 6 — synthetic data generation
run('statistical_significance_figure.m')  % Fig. 16 — box plots
run('downstream_migration_rigorous.m')    % Figs. 11-12 — migration
run('generate_downstream_metrics_figure.m')  % Fig. 12 — bar charts
```

---

## Citation

```bibtex
@article{iqbal2026unetpp,
  title   = {A Multi-Scale U-Net++ Framework for Robust Reconstruction 
             of Incomplete Ground-Penetrating Radar Data},
  author  = {Iqbal, Ibrar and Honghua, Wang and Xiong, Bin and Yuguo, Lu},
  journal = {Journal of Applied Geophysics},
  year    = {2026},
  doi     = {10.5281/zenodo.20487657},
  note    = {Manuscript No. APPGEO-D-25-00590R1}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Contact

**Ibrar Iqbal** (Corresponding Author)  
Associate Professor, College of Earth Sciences  
Guilin University of Technology, China  
📧 ibrariqbal@glut.edu.cn  
🔗 https://github.com/ibrarviews/GPR-UNetpp-Reconstruction

---

## Repository Structure
