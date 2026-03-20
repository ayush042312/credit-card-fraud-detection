import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io

# 🎨 Page setup
st.set_page_config(page_title="💳 Credit Card Fraud Detection", layout="wide")
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>💳 Credit Card Fraud Detection App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload your transaction data and detect potential fraud using Machine Learning</p>", unsafe_allow_html=True)
st.markdown("---")

# ✅ Load models
@st.cache_resource
def load_models():
    log_model = joblib.load(
        r'D:\Ayush\ZyNova Solution Internship\MACHINE-LEARNING PROJECT\credit_card_fraud_detection\models\Logistic_Regression_model.pkl')
    iso_model_path = r'D:\Ayush\ZyNova Solution Internship\MACHINE-LEARNING PROJECT\credit_card_fraud_detection\models\Isolation_Regression_model.pkl'
    isolation_model = joblib.load(iso_model_path) if os.path.exists(iso_model_path) else None
    scaler = joblib.load(
        r'D:\Ayush\ZyNova Solution Internship\MACHINE-LEARNING PROJECT\credit_card_fraud_detection\models\scaler.pkl')
    return log_model, isolation_model, scaler

log_model, iso_model, scaler = load_models()

# 📤 File upload
st.sidebar.header("📁 Upload Your Data")
uploaded_file = st.sidebar.file_uploader("Upload your credit card transaction CSV file", type=["csv"])

# 🤖 Model selection
st.sidebar.header("🤖 Choose a Model")
model_option = st.sidebar.selectbox("Select the model to predict fraud", ["Logistic Regression", "Isolation Forest"])
st.sidebar.success(f"✅ You selected: **{model_option}**")

# 🧠 Main logic
if uploaded_file:
    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("🧾 Uploaded Dataset Overview")
        st.markdown("""
        The uploaded dataset contains transactional records. Each row represents a transaction, and each column is a feature such as:
        - **Time**: Seconds since the first transaction  
        - **V1 to V28**: Anonymized features via PCA  
        - **Amount**: Transaction amount  
        - **Class**: (optional) 1 = fraud, 0 = non-fraud — ignored during prediction
        """)
        st.dataframe(data.head(10), use_container_width=True)

        # Prepare data
        X = data.drop(columns=['Class']) if 'Class' in data.columns else data.copy()

        # Validate shape
        if X.shape[1] != scaler.mean_.shape[0]:
            st.error("❌ The uploaded CSV does not have the correct number of features required by the model.")
            st.stop()

        # Scale input
        X_scaled = scaler.transform(X)

        # Predict
        if model_option == "Logistic Regression":
            input_df = pd.DataFrame(X_scaled, columns=X.columns)
            probs = log_model.predict_proba(input_df)[:, 1]
            preds = (probs >= 0.9).astype(int)

        elif model_option == "Isolation Forest":
            if iso_model is None:
                st.error("❌ Isolation Forest model file not found. Please ensure the model file exists in the correct path.")
                st.stop()
            preds = iso_model.predict(X_scaled)
            preds = np.where(preds == -1, 1, 0)
            probs = preds

        else:
            st.error("❌ Unknown model selected.")
            st.stop()

        # Add results to DataFrame
        result_df = data.copy()
        result_df['Predictions'] = preds
        result_df['Fraud Probability'] = probs

        # 📉 Graph
        st.subheader("📉 Fraud Prediction Summary")
        st.markdown("""
        This chart shows how many transactions were predicted as **Non-Fraud (0)** and **Fraud (1)**.

        - A taller **Non-Fraud bar** means most transactions were safe.  
        - A taller **Fraud bar** indicates suspicious activity.  
        - Use this to quickly understand fraud patterns.
        """)

        fraud_counts = pd.Series(preds).value_counts().sort_index()
        x_labels = ['Non-Frauds (0)', 'Fraud (1)']

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(x=x_labels, y=fraud_counts.values, palette='coolwarm', ax=ax)
        ax.set_ylabel("Number of Transactions")
        ax.set_xlabel("Prediction Class")
        ax.set_title("📊 Fraud vs Non-Fraud Predictions")
        st.pyplot(fig)

        # 📥 Download section
        st.subheader("📦 Download Your Results")
        st.markdown("You can download the full predictions and the fraud graph for reporting or analysis.")

        st.download_button(
            label="⬇️ Download Predictions CSV",
            data=result_df.to_csv(index=False),
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )

        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        buf.seek(0)
        st.download_button(
            label="🖼️ Download Fraud Graph (PNG)",
            data=buf,
            file_name="fraud_prediction_chart.png",
            mime="image/png"
        )

    except ValueError as ve:
        st.error(f"⚠️ Error during processing: {ve}")
    except Exception as e:
        st.error(f"⚠️ An unexpected error occurred: {e}")
