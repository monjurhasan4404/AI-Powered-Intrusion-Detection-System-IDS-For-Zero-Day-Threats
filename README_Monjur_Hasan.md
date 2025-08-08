# AI-Powered Intrusion Detection System (IDS) For Zero Day Threats

This project presents a hybrid Intrusion Detection System (IDS) that integrates unsupervised anomaly detection with supervised classification. It was developed as part of an academic thesis and deployed as a user-friendly web application using Streamlit.

## Overview

The goal of this system is to enhance intrusion detection capabilities by combining the strengths of Isolation Forest (for detecting unknown or zero-day attacks) and Random Forest (for classifying known threats). The application allows users to upload network traffic data in CSV format and receive immediate predictions along with performance evaluations.
This work is just for educational purpose for better result further research and models fine-tuning needed.
## Key Features

- **Hybrid Architecture**: Unsupervised anomaly detection (Isolation Forest) followed by supervised classification (Random Forest).
- **Top-30 Feature Selection**: Based on Random Forest feature importance scores.
- **SMOTE**: Synthetic Minority Over-sampling to balance class distribution.
- **Performance Metrics**: Classification report, confusion matrix, and ROC curve.
- **Web-Based UI**: Built using Streamlit for ease of use and deployment.

## Application Flow

1. **Upload CSV** file with a `Label` column.
2. System preprocesses the data and checks for required features.
3. Isolation Forest flags anomalies.
4. Anomalies are passed to Random Forest for final classification.
5. Evaluation metrics and visualizations are displayed.

## How to Run

1. **Install dependencies**:
```
pip install -r requirements.txt
```

2. **Launch the application**:
```
streamlit run hybrid_ids_app.py
```

3. **Use the UI**:
   - Upload a CSV test file.
   - Click “🚀 Run Hybrid Detection” to start evaluation.

## Directory Structure

- `hybrid_ids_app.py`: Streamlit app source code.
- `requirements.txt`: Required Python libraries.
- `model/`: Contains serialized `.pkl` files for the trained models and selected features.
- `test_set_top30.csv`: Sample test dataset with top features.

## Model Details

- **Isolation Forest**: Trained on benign traffic to detect anomalies.
- **Random Forest**: Trained on balanced dataset (via SMOTE) for known attack detection.
- **Threshold Tuning**: Isolation Forest threshold adjusted to enhance sensitivity.

## Evaluation Summary

- **Accuracy**: 89%
- **Precision (ATTACK)**: 1.00
- **Recall (ATTACK)**: 0.44
- **AUC**: 0.72

The system shows high confidence in attack predictions but tends to miss some actual attacks. Further tuning may improve recall while maintaining precision.

---

### Submitted by  
**Monjur Hasan**  
**Student Number:** 30140210  

