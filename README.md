# 3D Glioma Segmentation with U-Net

A deep learning web application for automated 3D glioma segmentation from multimodal brain MRI scans using a 3D U-Net architecture.

The application accepts four MRI modalities in NIfTI format — T1-weighted, T1-contrast enhanced (T1c), T2-weighted, and T2-FLAIR — and produces a predicted tumour segmentation using a trained 3D U-Net model.

## 🚀 Live Demo

**Streamlit App:**  
[Launch the application](https://brain-tumor-segementation-on-cpu-hq5fly24zawhc3anteslsr.streamlit.app/)

**GitHub Repository:**  
https://github.com/toluwalope-id/Brain-Tumor-Segementation-on-CPU

---

## 📌 Project Overview

Glioma segmentation is an important step in brain tumour analysis because accurately identifying tumour regions from MRI scans can support subsequent assessment and research.

This project implements a 3D U-Net-based segmentation pipeline designed to process multimodal MRI volumes and classify voxels into four classes:

| Class | Label | Description |
|---|---:|---|
| Background | 0 | Non-tumour tissue |
| NETC | 1 | Necrotic / non-enhancing tumour core |
| SNFH | 2 | Surrounding non-enhancing FLAIR hyperintensity |
| ET | 3 | Enhancing tumour |

The trained model operates on 3D image patches of:

`96 × 96 × 96 × 4`

where the four channels correspond to the four MRI modalities.

---

## 🧠 Model Architecture

The project uses a **3D U-Net** architecture for volumetric medical image segmentation.

The model was trained using a combined loss function consisting of:

- Dice Loss
- Categorical Focal Loss

This combination was selected to emphasize segmentation overlap while addressing class imbalance during training.

### Optimizer

The model was trained using the **Nadam optimizer** with:

- Learning rate: `0.001`
- Gradient clipping: `clipnorm=1.0`

### Training strategy

The training pipeline incorporates:

- Batch-based data loading
- Training and validation data generators
- Patch-based 3D processing
- Early stopping
- Model checkpointing
- Learning-rate reduction when validation loss plateaus
- Resource monitoring during training

The model was trained for up to **100 epochs** with a batch size of **2**.

---

## 📊 Model Evaluation

Model performance was evaluated using region-specific:

- Dice Score
- Intersection over Union (IoU)
- 95th percentile Hausdorff Distance (HD95)

Evaluation was performed for:

- Enhancing Tumour (ET)
- Non-enhancing Tumour Core (NETC)
- Surrounding FLAIR Hyperintensity (SNFH)
- Whole Tumour (WT)

The evaluation pipeline also generates visual comparisons between the ground-truth segmentation and model predictions.

> Evaluation results reported here correspond to the trained model and evaluation procedure implemented in this repository.

---

## ⚙️ Technologies

The project was implemented using:

- Python
- TensorFlow / Keras
- NumPy
- NiBabel
- Matplotlib
- Streamlit

---

## 📂 Repository Structure

```text
Brain-Tumor-Segementation-on-CPU/
│
├── app.py
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── uploaded-mri.png
    └── segmentation-result.png
