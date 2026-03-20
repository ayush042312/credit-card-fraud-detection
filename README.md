# 💳 Credit Card Fraud Detection using Machine Learning

## 📌 Project Overview

This project focuses on detecting fraudulent credit card transactions using Machine Learning techniques.
Due to the highly imbalanced nature of the dataset, special preprocessing and sampling techniques were applied to improve fraud detection performance.

---

## 🚀 Features

* Detect fraudulent transactions using ML models
* Handles highly imbalanced dataset using **SMOTE**
* Implements both:

  * **Logistic Regression (Supervised Learning)**
  * **Isolation Forest (Anomaly Detection)**
* Interactive UI for uploading CSV files
* Visualization of:

  * Confusion Matrix
  * ROC Curve (AUC Score)
* Model comparison and performance analysis

---

## 📊 Dataset

* Source: Kaggle Credit Card Fraud Detection Dataset
* Total Transactions: **284,807**
* Features: **30 (PCA-transformed)**
* Highly imbalanced dataset

🔗 Dataset Link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

## ⚙️ Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* Imbalanced-learn (SMOTE)
* Streamlit (for UI)

---

## 🧠 Machine Learning Pipeline

1. Data Cleaning (Duplicate Removal)
2. Feature Scaling (StandardScaler)
3. Train-Test Split
4. Handling Imbalance using **SMOTE**
5. Model Training:

   * Logistic Regression
   * Isolation Forest
6. Model Evaluation:

   * Confusion Matrix
   * Classification Report
   * ROC Curve & AUC Score

---

## 📈 Results

### 🔹 Logistic Regression

* Recall (Fraud Detection): ~90%
* ROC-AUC Score: ~0.97
* High fraud detection capability

### 🔹 Isolation Forest

* Lower false positives
* Lower recall (~25%)
* Suitable for anomaly detection but less effective in this case

---

## ⚖️ Model Comparison

| Metric    | Logistic Regression | Isolation Forest  |
| --------- | ------------------- | ----------------- |
| Recall    | 🔥 High (~90%)      | ❌ Low (~25%)      |
| Precision | ❌ Low               | ✔ Moderate        |
| Best Use  | Fraud Detection     | Anomaly Filtering |

👉 Final Conclusion:
**Logistic Regression performs better for fraud detection as it minimizes missed fraud cases.**

---

## 🖥️ How to Run the Project

### 1. Clone Repository

```
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install Dependencies

```
pip install -r requirements.txt
```

### 3. Run Application

```
streamlit run app/app.py
```

---

## 📂 Project Structure

```
credit-card-fraud-detection/
│
├── app/
├── src/
├── visuals/
├── reports/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 📁 Input Format

* Upload a CSV file with the same structure as the dataset
* Or use the provided **sample_data.csv** for testing

---

## 💡 Key Insights

* Fraud detection is a **highly imbalanced classification problem**
* **Recall is more important than accuracy**
* No single feature predicts fraud — requires pattern learning

---

## 🎯 Future Improvements

* Add Random Forest / XGBoost
* Improve precision using threshold tuning
* Deploy model on cloud (Streamlit / Flask API)

---

## 👨‍💻 Author

**Ayush Radadiya**

* LinkedIn: https://www.linkedin.com/in/your-profile
* GitHub: https://github.com/your-username

---

## ⭐ If you like this project, give it a star!
