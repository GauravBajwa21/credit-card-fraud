# 💳 Credit Card Fraud Detection & Risk Analytics Engine

An end-to-end Machine Learning and Interactive Streamlit Dashboard system built for credit card fraud detection using dataset `credit_card_fraud_10k.csv`.

---

## 🌟 Key Features

- 📊 **Analytics Dashboard**: High-level KPIs, fraud rate by merchant category, and hourly fraud distributions.
- ⚡ **Live Fraud Risk Simulator**: Real-time fraud scoring for custom transaction parameters with risk indicator explanations.
- 🔍 **Interactive Dataset Explorer**: Filterable, paginated transaction dataset explorer with CSV export.
- 🤖 **Machine Learning Models**:
  - Random Forest Classifier (Stratified, Class Weighted)
  - Gradient Boosting Classifier
  - Extra Trees Classifier
  - AdaBoost Classifier
  - Isolation Forest Classifier (Unsupervised Anomaly Detection)
  - Logistic Regression (Balanced) with ROC-AUC curves and Feature Importance rankings.

---

## 📁 Repository Structure

```
Creditcard_project/
├── app.py                      # Main Streamlit Web Application (Deployment Entry Point)
├── requirements.txt            # Streamlit Cloud Dependencies
├── data/
│   ├── credit_card_fraud_10k.csv  # Dataset (10,000 transaction records)
│   ├── summary.json            # Pre-aggregated dataset statistics
│   └── metrics.json            # Model evaluation metrics & ROC curves
├── src/
│   ├── ml/
│   │   └── train_model.py      # ML Model Training & Pipeline
│   └── backend/
│       └── app.py              # Streamlit entrypoint wrapper
├── start.sh                    # Automated startup script
└── README.md
```

---

## 🚀 How to Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the Streamlit App:
   ```bash
   streamlit run app.py
   ```
   Or execute the startup script:
   ```bash
   ./start.sh
   ```

---

## ☁️ Deployment on Streamlit Cloud

1. Push your repository to **GitHub**:
   ```bash
   git add .
   git commit -m "Deploy Credit Card Fraud Detection App on Streamlit"
   git push origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/)
3. Click **New app**, select your repository `Creditcard_project`, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy**!
