# Brain Tumor MRI Classification AI 🧠

A production-grade medical imaging application that leverages **Deep Learning (EfficientNetB0)** and **Explainable AI (Grad-CAM)** to classify brain tumors from MRI scans. The system provides a diagnostic interface using **Streamlit** and an AI-powered medical assistant via **Groq (LLM)**.

## 🚀 Project Overview
This project classifies brain MRI images into four categories:
1.  **Glioma**
2.  **Meningioma**
3.  **Pituitary Tumor**
4.  **No Tumor**

It features a high-accuracy classification model, heatmaps for interpretability, and a chatbot to provide clinical context.

---

## 📊 Dataset Information
- **Source**: [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Content**: 7,000+ MRI images (Training and Testing sets).
- **Format**: JPG images resized to **150x150 pixels**.
- **Preprocessing**: Model trained on raw pixel values (No normalization applied).

---

## 🤖 Model Architecture
- **Base Model**: **EfficientNetB0** (Transfer Learning).
- **Framework**: TensorFlow 2.19.0 / Keras 3.10.0.
- **Input Size**: (150, 150, 3).
- **Output**: Softmax layer with 4 classes.
- **Explainable AI**: Integrated **Grad-CAM** to visualize the regions of the brain the model focuses on during prediction.

---

## ✅ Pros and Cons

### **Pros**
- **Interpretability**: Grad-CAM visualizations provide "heatmaps," helping clinicians understand model decisions.
- **Efficiency**: EfficientNetB0 offers a great balance between accuracy and computational cost (ideal for edge deployment).
- **Conversational AI**: Integrated LLM helps explain medical terms and provide context based on findings.
- **Modular Design**: Clean separation of preprocessing, inference, and UI.

### **Cons**
- **Input Sensitivity**: Requires precise 150x150 input; variations in scan quality/centering may affect performance.
- **No Normalization**: Relying on raw pixels makes the model sensitive to brightness/contrast variations across different scanners.
- **Medical Disclaimer**: This is an AI tool and must not be used as a primary diagnostic tool without professional oversight.

---

## 🛠 Libraries and Versions
| Library | Version |
| :--- | :--- |
| **TensorFlow** | 2.19.0 |
| **Keras** | 3.10.0 |
| **Streamlit** | 1.55.0 |
| **OpenCV** | 4.12.0 |
| **NumPy** | 2.0.2 |
| **Groq** | 1.1.1 |
| **Matplotlib** | 3.10.0 |

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone <repository-url>
cd brain-tumor-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```

### 4. Run standalone test
```bash
python test.py
```

---

## 📁 Project Structure
- `app.py`: Streamlit dashboard.
- `utils/`: Core logic (preprocessing, inference, XAI, LLM).
- `model/`: Pre-trained weights (`.keras` and `.h5`).
- `notebook/`: Training and development history.
- `AGENTS.md`: Technical contributor guidelines.
