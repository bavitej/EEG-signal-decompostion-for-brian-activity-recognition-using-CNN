# EEGNet-Spectral Hybrid — PyTorch (BCI Motor Imagery)

This repository provides a complete, self-contained PyTorch pipeline for 4-Class Motor Imagery Brain-Computer Interface (BCI) classification. The entire workflow—from data loading to interactive evaluation—is housed within a single Jupyter Notebook: `guiEEGNet_Spectral_PyTorch_EOG_Removed_v5.ipynb`.

The model is specifically designed for the **BCI Competition IV Dataset 2a** and utilizes a custom Convolutional Neural Network (CNN) that processes Short-Time Fourier Transform (STFT) spectrograms. 

## ✨ Key Features

All functionality is built directly into the notebook for a seamless, interactive experience:
* **Automated Data Cleaning:** Utilizes MNE's FastICA to auto-detect and remove Electrooculography (EOG) artifacts directly from the raw `.gdf` files.
* **Signal Preprocessing:** Applies a 50Hz Notch filter to remove AC line noise, a 4–40Hz Bandpass filter to isolate alpha and beta motor bands, and performs z-score normalization.
* **Feature Extraction:** Converts 1D EEG signals into STFT log-power spectrograms.
* **EEGNet-Spectral CNN:** A PyTorch model featuring temporal spectral filters, spatial depthwise filters across all 22 EEG electrodes, and separable time-frequency pattern extractors.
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
1. Download the **BCI Competition IV Dataset 2a** (`.gdf` format).
2. Place the `.gdf` files in a local directory (e.g., `data/`).
3. Open `guiEEGNet_Spectral_PyTorch_EOG_Removed_v5.ipynb`.
4. Update the `GDF_DIR` path in **Cell 2** to point to your local data folder. *(Note: The notebook is currently set up to mount Google Drive, which can be modified for local paths.)*

### 4. Run the Notebook
Launch Jupyter Notebook or JupyterLab:
```bash
jupyter notebook guiEEGNet_Spectral_PyTorch_EOG_Removed_v5.ipynb
```
Run the cells sequentially. The final cell will generate the interactive GUI dashboard for model evaluation.

## 🧠 Model & Hyperparameters

The pipeline is governed by a single configuration dictionary (`CFG`) defined in the notebook:
* **Sampling Frequency:** 250 Hz
* **Channels:** 22 (EEG only; EOG channels are dropped after ICA)
* **Epoch Window:** 0.5s to 4.0s (skips motor-prep ramp)
* **Classes:** Left Hand, Right Hand, Feet, Tongue
* **Optimizer:** AdamW with OneCycleLR scheduling
* **Loss Function:** CrossEntropy with 0.1 label smoothing

## 📊 Interactive GUI Dashboard

After training, the notebook renders a post-training dashboard with the following tabs:
1. **📊 Metrics:** View validation accuracy, macro-F1 scores, and a full classification report.
2. **🟦 Confusion Matrices:** Toggle between raw counts and normalized visualizations.
3. **📈 Per-Class Analysis:** Inspect bar charts of class accuracies and softmax confidence histograms.
4. **🎯 Predict GDF:** Scan a directory for `.gdf` files, run the full preprocessing/ICA pipeline on them, and visualize trial-by-trial predictions.
5. **💾 Save:** Export your trained PyTorch `.pt` model weights.

## 📊 Evaluation baseline and example F1 score

The checked-in notebook loads **2,592 training trials across four equally represented motor-imagery classes** (648 trials per class), then creates a stratified 85%/15% train/validation split. Its evaluation GUI calculates accuracy, macro-F1, a classification report, and a confusion matrix when the user runs evaluation.

### Baselines supported by the class distribution

| Baseline | Accuracy | Macro-F1 | Interpretation |
|---|---:|---:|---|
| Uniform random guessing (4 classes) | 25% expected | ≈0.25 expected | Chance-level reference |
| Always predict one class (balanced labels) | 25% | 0.10 | Majority-class reference; all classes are tied in frequency |

### Illustrative CNN score (NOT a measured result)

**Example only:** Macro-F1 = **0.78**.

This value is a placeholder to demonstrate how a result could be presented. It was **not obtained by running this notebook**, and must not be cited as the model's performance or included as an experimental result. Replace it with the macro-F1 shown by the notebook's **Run Evaluation** button after training and validating on the dataset.

### Reporting the actual result

For a defensible comparison, report the measured validation accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix from the same held-out split. For stronger evaluation, use a subject-independent test protocol and report the split strategy; the notebook's current random trial-level split should not be interpreted as cross-subject generalization.
