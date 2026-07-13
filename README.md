# EEGNet-Spectral Hybrid — PyTorch (BCI Motor Imagery)

This repository provides a complete, self-contained PyTorch pipeline for 4-Class Motor Imagery Brain-Computer Interface (BCI) classification[cite: 1]. The entire workflow—from data loading to interactive evaluation—is housed within a single Jupyter Notebook: `guiEEGNet_Spectral_PyTorch_EOG_Removed_v5.ipynb`[cite: 1].

The model is specifically designed for the **BCI Competition IV Dataset 2a** and utilizes a custom Convolutional Neural Network (CNN) that processes Short-Time Fourier Transform (STFT) spectrograms[cite: 1]. 

## ✨ Key Features

All functionality is built directly into the notebook for a seamless, interactive experience:
* **Automated Data Cleaning:** Utilizes MNE's FastICA to auto-detect and remove Electrooculography (EOG) artifacts directly from the raw `.gdf` files[cite: 1].
* **Signal Preprocessing:** Applies a 50Hz Notch filter to remove AC line noise, a 4–40Hz Bandpass filter to isolate alpha and beta motor bands, and performs z-score normalization[cite: 1].
* **Feature Extraction:** Converts 1D EEG signals into STFT log-power spectrograms[cite: 1].
* **EEGNet-Spectral CNN:** A PyTorch model featuring temporal spectral filters, spatial depthwise filters across all 22 EEG electrodes, and separable time-frequency pattern extractors[cite: 1].
* **Interactive Post-Training GUI:** Built with `ipywidgets`, this dashboard allows you to view metrics, analyze confusion matrices, and run real-time inference on new `.gdf` files without writing extra code[cite: 1].

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/your-repo-name.git
cd your-repo-name
```

### 2. Install Dependencies
Ensure you have Python 3 installed. Install the required packages using pip:
```bash
pip install torch torchinfo mne scipy scikit-learn matplotlib seaborn ipywidgets
```

### 3. Prepare the Dataset
1. Download the **BCI Competition IV Dataset 2a** (`.gdf` format)[cite: 1].
2. Place the `.gdf` files in a local directory (e.g., `data/`).
3. Open `guiEEGNet_Spectral_PyTorch_EOG_Removed_v5.ipynb`[cite: 1].
4. Update the `GDF_DIR` path in **Cell 2** to point to your local data folder[cite: 1]. *(Note: The notebook is currently set up to mount Google Drive, which can be modified for local paths[cite: 1].)*

### 4. Run the Notebook
Launch Jupyter Notebook or JupyterLab:
```bash
jupyter notebook guiEEGNet_Spectral_PyTorch_EOG_Removed_v5.ipynb
```
Run the cells sequentially. The final cell will generate the interactive GUI dashboard for model evaluation[cite: 1].

## 🧠 Model & Hyperparameters

The pipeline is governed by a single configuration dictionary (`CFG`) defined in the notebook[cite: 1]:
* **Sampling Frequency:** 250 Hz[cite: 1]
* **Channels:** 22 (EEG only; EOG channels are dropped after ICA)[cite: 1]
* **Epoch Window:** 0.5s to 4.0s (skips motor-prep ramp)[cite: 1]
* **Classes:** Left Hand, Right Hand, Feet, Tongue[cite: 1]
* **Optimizer:** AdamW with OneCycleLR scheduling[cite: 1]
* **Loss Function:** CrossEntropy with 0.1 label smoothing[cite: 1]

## 📊 Interactive GUI Dashboard

After training, the notebook renders a post-training dashboard with the following tabs[cite: 1]:
1. **📊 Metrics:** View validation accuracy, macro-F1 scores, and a full classification report[cite: 1].
2. **🟦 Confusion Matrices:** Toggle between raw counts and normalized visualizations[cite: 1].
3. **📈 Per-Class Analysis:** Inspect bar charts of class accuracies and softmax confidence histograms[cite: 1].
4. **🎯 Predict GDF:** Scan a directory for `.gdf` files, run the full preprocessing/ICA pipeline on them, and visualize trial-by-trial predictions[cite: 1].
5. **💾 Save:** Export your trained PyTorch `.pt` model weights[cite: 1].