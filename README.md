# 🔬 PCOS Early Detection System — Enhanced v2.0

A machine learning-based PCOS screening system with login, database, real-time monitoring, and cloud deployment.

## ✅ New Features in v2.0
- 🔐 **Login System** — Doctor, Patient, Admin roles
- 🗄️ **SQLite Database** — All predictions saved permanently
- 📈 **Real-Time Risk Gauge** — Live risk score updates as sliders move
- 📊 **Patient History Tracking** — Risk trends across visits
- 📂 **Large Dataset Support** — Auto-augments small datasets to 2000 samples
- ☁️ **Streamlit Cloud Ready** — Deploy in 5 minutes

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this folder to a GitHub repository
2. Go to https://share.streamlit.io
3. Click **New App**
4. Select your repository and set `app.py` as the main file
5. Click **Deploy** — done!

## 🔑 Demo Login Accounts

| Role    | Username  | Password    |
|---------|-----------|-------------|
| Doctor  | doctor1   | doctor123   |
| Doctor  | doctor2   | doctor456   |
| Patient | patient1  | patient123  |
| Admin   | admin     | admin123    |

## 📁 Project Structure

```
pcos_enhanced/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── PCOS_data.csv           # Dataset (upload this when training)
├── .streamlit/
│   └── config.toml        # Streamlit theme config
└── README.md
```

## 🧠 ML Models Used
- Logistic Regression
- SVM (RBF Kernel)
- Random Forest (200 trees) ← Primary model
- Neural Network (MLP: 128-64-32)

## 📊 Dataset
- 541 original patients
- Auto-augmented to 2000 samples using Gaussian noise
- SMOTE applied for class balancing
- 9 key clinical features used
