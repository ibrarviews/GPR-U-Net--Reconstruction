**GPR Data Reconstruction using U-Net++**



**Overview**

This repository contains Python scripts and sample data for reconstructing incomplete Ground-Penetrating Radar (GPR) data using a multi-scale U-Net++ deep learning framework. The framework leverages nested encoder-decoder structures with dense skip connections and squeeze-and-excitation (SE) attention modules to recover missing traces, preserve structural continuity, and maintain spectral fidelity.



Included scripts generate publication-quality figures for the schematic framework, network architecture, F-K spectra, and waveform comparisons. The repository supports reproducibility of figures and results reported in the manuscript.



\---



&#x20;**Repository Structure**



GPR-UNetpp-Reconstruction/

├── scripts/

│   ├── generate\_figure.py

│   ├── unetpp\_architecture.py

│   ├── fk\_spectra\_comparison.py

│   ├── waveform\_comparison.py

├── data/

│   ├── gpr\_sample.npy

├── README.md



\---

&#x20;**Scripts**



| Script | Description |

|--------|-------------|

| generate\_figure.py | Creates high-quality schematic of U-Net++ reconstruction pipeline (raw GPR → missing traces → network → reconstructed output). |

| unetpp\_architecture.py | Generates vector-style diagram of the U-Net++ network architecture with dense skip connections and multi-scale feature fusion. |

| fk\_spectra\_comparison.py | Generates F-K spectral comparison of original, POCS, U-Net, and U-Net++ reconstructed data. |

| waveform\_comparison.py | Produces single-trace waveform comparison at a specified lateral position, highlighting reconstruction differences. |



> Note: All scripts include placeholder synthetic data. Replace with real `.npy` GPR files to reproduce field data figures.



\---

&#x20;**Data**



\- `gpr\_sample.npy` contains a representative subset of field GPR data for demonstration.  

\- The full dataset is hosted on Google Drive:



\[Full GPR Dataset](https://drive.google.com/drive/folders/1h7C9bUA0-cuOS4IvmYNMXKFRokqKTGNW)



\- To use the full dataset, download and place it in a folder such as `data/full/`, then update the paths in scripts accordingly.



\---

&#x20;**Requirements**



\- Python 3.8 or higher  

\- Required packages:



```bash

pip install numpy matplotlib

Usage



Run scripts directly from the scripts/ folder:

python generate\_figure.py

python unetpp\_architecture.py

python fk\_spectra\_comparison.py

python waveform\_comparison.py

Citation / Acknowledgment



If you use this code or data, please cite:



Ibrar et al., “A Multi-Scale Deep Learning Framework for Inverse Reconstruction under Incomplete Sampling: Application to Ground-Penetrating Radar,” Catena, 2026.

**Notes for Reproducibility**

Figures are high-resolution (300 DPI), suitable for journal submission.

Sample data is minimal for GitHub; full dataset is on Google Drive.

Scripts include clear comments and instructions for replacing data.

Framework is generalizable to other computational imaging applications with incomplete measurements.

