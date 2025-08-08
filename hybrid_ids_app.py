# hybrid_ids_app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc


# ------------------------------
# Load Saved Models and Features
# ------------------------------
@st.cache_resource
def load_models():
    iso_forest = joblib.load(
        'C:/Users/ASUS/Desktop/Thesis/Thesis Document/7_Code_or_Technical/models/isolation_forest_model.pkl')
    rf_model = joblib.load(
        'C:/Users/ASUS/Desktop/Thesis/Thesis Document/7_Code_or_Technical/models/random_forest_model.pkl')
    top_features = joblib.load(
        'C:/Users/ASUS/Desktop/Thesis/Thesis Document/7_Code_or_Technical/models/top_features.pkl')
    return iso_forest, rf_model, top_features


iso_forest, rf_model, top_features = load_models()

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🔐 Hybrid Intrusion Detection System")
st.markdown("Combining Isolation Forest & Random Forest for Zero-Day & Known Attack Detection")

uploaded_file = st.file_uploader("📤 Upload a test CSV file with a 'Label' column", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if 'Label' not in df.columns:
        st.error("❌ Uploaded file must contain a 'Label' column.")
        st.stop()

    # Clean and encode labels
    df['Label'] = df['Label'].apply(lambda x: 'BENIGN' if 'BENIGN' in str(x).upper() else 'ATTACK')
    df['Label'] = df['Label'].map({'BENIGN': 1, 'ATTACK': 0})

    X_test = df.drop('Label', axis=1)
    y_test = df['Label']

    # Ensure top features exist in test data
    if not all(f in X_test.columns for f in top_features):
        st.error("❌ Test data does not contain all required top 30 features.")
        st.stop()

    # Filter top features
    X_test_top = X_test[top_features]

    # ------------------------------
    # Run Prediction Button
    # ------------------------------
    if st.button(" Run Hybrid Detection"):
        # --- Hybrid Prediction ---
        iso_scores = iso_forest.decision_function(X_test_top)
        anomaly_flags = (iso_scores < 0).astype(int)

        X_anomalies = X_test_top[anomaly_flags == 1]
        rf_preds = rf_model.predict(X_anomalies)

        final_preds = []
        j = 0
        for i in range(len(X_test_top)):
            if anomaly_flags[i] == 1:
                final_preds.append(rf_preds[j])
                j += 1
            else:
                final_preds.append(1)  # BENIGN (not anomalous)

        final_preds = pd.Series(final_preds, index=X_test.index)

        # ------------------------------
        # Evaluation Metrics and Plots
        # ------------------------------
        st.subheader("📊 Classification Report")
        report_dict = classification_report(y_test, final_preds, target_names=["ATTACK", "BENIGN"], output_dict=True)
        report_df = pd.DataFrame(report_dict).transpose()
        st.dataframe(report_df.style.format("{:.2f}"))

        st.subheader("📉 Confusion Matrix")
        cm = confusion_matrix(y_test, final_preds)
        fig_cm, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=["ATTACK", "BENIGN"],
                    yticklabels=["ATTACK", "BENIGN"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig_cm)

        st.subheader("🧮 ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, final_preds)
        roc_auc = auc(fpr, tpr)
        fig_roc, ax2 = plt.subplots()
        ax2.plot(fpr, tpr, label=f"Hybrid AUC = {roc_auc:.2f}", color='darkorange')
        ax2.plot([0, 1], [0, 1], linestyle='--', color='gray')
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.set_title("ROC Curve")
        ax2.legend()
        st.pyplot(fig_roc)

        st.subheader("📌 Sample Predictions")
        result_df = X_test_top.copy()
        result_df["Actual_Label"] = y_test
        result_df["Predicted_Label"] = final_preds
        st.dataframe(result_df.head(10))
