# GPR-U-Net-Reconstruction

Python code and sample data for reconstructing incomplete Ground-Penetrating 
Radar (GPR) B-scan data using a multi-scale U-Net++ deep learning framework.

---

## Associated Publication

Iqbal, I., Xiong, B., Zhang, J., and Arshad, M. (2025). Deep Learning-Based 
Reconstruction of Incomplete Ground-Penetrating Radar Data Using a Multi-Scale 
U-Net++ Framework. *Computers & Geosciences*.

---

## Overview

Incomplete GPR data acquisition — caused by surface obstructions, antenna 
dropout, or irregular sampling — introduces artifacts that degrade subsurface 
imaging quality. This repository provides the full Python implementation of a 
U-Net++ based deep learning framework designed to reconstruct missing GPR traces 
while preserving both spatial coherence and spectral integrity of the subsurface 
signal. The framework is evaluated against curvelet-domain POCS and standard 
U-Net baselines on both synthetic and field-measured GPR datasets.

---

## Requirements

- Python 3.x
- NumPy
- Matplotlib
- SciPy
- PyTorch

Install all dependencies with:
pip install numpy matplotlib scipy torch
---

## Repository Contents

| Script | Description |
|--------|-------------|
| `gpr_data_and_training.py` | Synthetic GPR data generation, corruption simulation, and training loss visualization — **use this for quick test** |
| `gpr_unetpp_architecture.py` | U-Net++ model architecture definition with nested encoder-decoder and dense skip connections |
| `gpr_unetpp_gpr.py` | U-Net++ training and reconstruction pipeline |
| `gpr_reconstruction_comparison.py` | Visual comparison of POCS, U-Net, and U-Net++ reconstructions |
| `gpr_training_metrics_comparison.py` | Quantitative metrics comparison (MAE, SNR, PSNR) |
| `fk_spectra_comparison.py` | Frequency-wavenumber (F-K) spectral analysis and comparison |
| `gpr_waveform_comparison.py` | Single-trace waveform comparison across reconstruction methods |
| `generate_figure.py` | Publication-quality figure generation for all results |

---

## Quick Test (No Dataset Required)

To verify your installation and run a standalone example without any 
external data files, run:
python gpr_data_and_training.py
This script will:
- Generate a synthetic multi-layer GPR B-scan using a Ricker wavelet 
  at 300 MHz center frequency
- Simulate realistic data corruption with 30% randomly missing traces 
  and three continuous gaps at lateral positions 0.10 m, 0.25 m, and 0.38 m
- Plot and save the training and validation loss curves over 100 epochs

Output figure is automatically saved as `gpr_data_and_training.png` 
in the working directory.

---

## Field Dataset

The field GPR dataset used in this study was acquired at a shallow karst 
test site in Guilin, China, using a MALA ProEx GPR system with a shielded 
250 MHz Rough Terrain Antenna (RTA).

The dataset is openly available on Zenodo:

**https://doi.org/10.5281/zenodo.19538356**

Download the dataset and place the data files in a folder named `data/` 
in the root of this repository before running the full reconstruction scripts.

---

## Hardware Used

- Dell Precision T7920 Workstation
- Dual Intel Xeon Gold 6226R processors (16 cores each)
- 128 GB RAM
- AMD Radeon Pro W6800 GPU (48 GB)

---

## Contact

**Dr. Ibrar Iqbal**  
Associate Professor, Guilin University of Technology  
Email: ibrariqbal@glut.edu.cn

---

## License

This code is released openly for academic and research use.  
Third-party use is permitted with appropriate citation of the associated publication.

---

## Citation

If you use this code or dataset in your research, please cite:

Iqbal, I., Xiong, B., Zhang, J., and Arshad, M. (2025). Deep Learning-Based 
Reconstruction of Incomplete Ground-Penetrating Radar Data Using a Multi-Scale 
U-Net++ Framework.
