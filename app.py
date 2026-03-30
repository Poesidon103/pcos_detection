# =============================================================
#   PCOS Early Detection System — Enhanced v2.0
#   Features:
#     ✅ Login System (Doctor / Patient roles)
#     ✅ SQLite Patient History Database
#     ✅ Real-Time Risk Monitoring Graph
#     ✅ Large Dataset Support (auto-augment + multi-CSV)
#     ✅ Streamlit Cloud Ready
#   Run: streamlit run app.py
# =============================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import shap
import joblib
import os
import sqlite3
import hashlib
import tempfile
import warnings
import json
from datetime import datetime
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PCOS Early Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  FEATURE CONFIG
# ─────────────────────────────────────────────
SELECTED_FEATURES = [
    'Age (yrs)', 'BMI', 'Cycle length(days)',
    'FSH(mIU/mL)', 'LH(mIU/mL)', 'AMH(ng/mL)',
    'Follicle No. (L)', 'Waist:Hip Ratio', 'Weight gain(Y/N)'
]

FEATURE_RANGES = {
    'Age (yrs)':          (15,   50,   26,   1),
    'BMI':                (15.0, 45.0, 24.0, 0.1),
    'Cycle length(days)': (20,   60,   30,   1),
    'FSH(mIU/mL)':        (1.0,  20.0, 7.0,  0.1),
    'LH(mIU/mL)':         (1.0,  30.0, 5.0,  0.1),
    'AMH(ng/mL)':         (0.1,  15.0, 3.5,  0.1),
    'Follicle No. (L)':   (1,    30,   6,    1),
    'Waist:Hip Ratio':    (0.60, 1.10, 0.84, 0.01),
    'Weight gain(Y/N)':   (0,    1,    0,    1),
}

FEATURE_INFO = {
    'Age (yrs)':          'Patient age in years',
    'BMI':                'Body Mass Index',
    'Cycle length(days)': 'Menstrual cycle length (days)',
    'FSH(mIU/mL)':        'Follicle Stimulating Hormone',
    'LH(mIU/mL)':         'Luteinizing Hormone',
    'AMH(ng/mL)':         'Anti-Mullerian Hormone',
    'Follicle No. (L)':   'Follicle count — left ovary',
    'Waist:Hip Ratio':    'Waist divided by hip circumference',
    'Weight gain(Y/N)':   'Recent unexplained weight gain (1=Yes)',
}

DB_PATH = "pcos_history.db"
MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"
FEATURES_PATH = "features.pkl"

# ─────────────────────────────────────────────
#  DATABASE SETUP
# ─────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Users table
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT NOT NULL,
        created_at TEXT NOT NULL
    )''')

    # Patient history table
    c.execute('''CREATE TABLE IF NOT EXISTS patient_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_name TEXT,
        doctor_username TEXT,
        age REAL, bmi REAL, cycle_length REAL,
        fsh REAL, lh REAL, amh REAL,
        follicle_l REAL, waist_hip REAL, weight_gain INTEGER,
        pcos_probability REAL,
        prediction TEXT,
        shap_values TEXT,
        timestamp TEXT
    )''')

    # Seed default users if not exist
    default_users = [
        ("doctor1", hash_password("doctor123"), "doctor"),
        ("doctor2", hash_password("doctor456"), "doctor"),
        ("patient1", hash_password("patient123"), "patient"),
        ("patient2", hash_password("patient456"), "patient"),
        ("admin",   hash_password("admin123"),   "admin"),
    ]
    for uname, pwd, role in default_users:
        try:
            c.execute("INSERT INTO users (username,password,role,created_at) VALUES (?,?,?,?)",
                      (uname, pwd, role, datetime.now().isoformat()))
        except sqlite3.IntegrityError:
            pass

    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_login(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role FROM users WHERE username=? AND password=?",
              (username, hash_password(password)))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

def register_user(username, password, role):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("INSERT INTO users (username,password,role,created_at) VALUES (?,?,?,?)",
                  (username, hash_password(password), role, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False

def save_prediction(patient_name, doctor_username, values, prob, prediction, shap_vals, feature_names):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    shap_json = json.dumps(dict(zip(feature_names, [float(v) for v in shap_vals]))) if shap_vals else "{}"
    c.execute('''INSERT INTO patient_history
        (patient_name, doctor_username, age, bmi, cycle_length, fsh, lh, amh,
         follicle_l, waist_hip, weight_gain, pcos_probability, prediction, shap_values, timestamp)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
        (patient_name, doctor_username,
         values[0], values[1], values[2], values[3], values[4],
         values[5], values[6], values[7], values[8],
         float(prob), prediction, shap_json,
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

def get_all_history(doctor_username=None, role="doctor"):
    conn = sqlite3.connect(DB_PATH)
    if role == "admin":
        df = pd.read_sql_query("SELECT * FROM patient_history ORDER BY timestamp DESC", conn)
    else:
        df = pd.read_sql_query(
            "SELECT * FROM patient_history WHERE doctor_username=? ORDER BY timestamp DESC",
            conn, params=(doctor_username,))
    conn.close()
    return df

def get_patient_history(patient_name):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM patient_history WHERE patient_name=? ORDER BY timestamp ASC",
        conn, params=(patient_name,))
    conn.close()
    return df

# ─────────────────────────────────────────────
#  DATA LOADING — SUPPORTS LARGE DATASETS
# ─────────────────────────────────────────────
def load_data(filepath):
    df = pd.read_csv(filepath, engine='python', on_bad_lines='skip')
    df.columns = df.columns.str.strip()
    label_col = next((c for c in df.columns if 'PCOS' in c.upper()), df.columns[-1])
    y = df[label_col]
    y = (y == 'Y').astype(int) if y.dtype == object else (y > 0).astype(int)
    available = [f for f in SELECTED_FEATURES if f in df.columns]
    X = df[available].apply(pd.to_numeric, errors='coerce')
    for col in X.columns:
        X[col] = X[col].fillna(X[col].median())
    return X.values, y.values, X.columns.tolist(), df.shape[0]

def augment_dataset(X, y, target_size=2000):
    """Augment small datasets by adding Gaussian noise to existing samples."""
    current_size = len(X)
    if current_size >= target_size:
        return X, y
    needed = target_size - current_size
    indices = np.random.choice(current_size, needed, replace=True)
    noise = np.random.normal(0, 0.05, X[indices].shape)
    X_aug = X[indices] + noise * np.std(X, axis=0)
    X_aug = np.clip(X_aug, 0, None)
    y_aug = y[indices]
    X_final = np.vstack([X, X_aug])
    y_final = np.concatenate([y, y_aug])
    return X_final, y_final

# ─────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────
def train_all_models(X, y, augment=True):
    if augment and len(X) < 2000:
        X, y = augment_dataset(X, y, target_size=2000)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    sm = SMOTE(random_state=42)
    X_bal, y_bal = sm.fit_resample(X_train_sc, y_train)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM':                 SVC(kernel='rbf', probability=True, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        'Neural Network':      MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation='relu',
                                             solver='adam', max_iter=500, early_stopping=True,
                                             validation_fraction=0.15, random_state=42),
    }

    results, trained, roc_data, cm_data = [], {}, [], []

    for name, model in models.items():
        model.fit(X_bal, y_bal)
        trained[name] = model
        y_pred = model.predict(X_test_sc)
        y_prob = model.predict_proba(X_test_sc)[:, 1]
        results.append({
            'Model':     name,
            'Accuracy':  round(accuracy_score(y_test, y_pred)                   * 100, 2),
            'Precision': round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
            'Recall':    round(recall_score(y_test, y_pred, zero_division=0)    * 100, 2),
            'F1-Score':  round(f1_score(y_test, y_pred, zero_division=0)        * 100, 2),
            'ROC-AUC':   round(roc_auc_score(y_test, y_prob)                    * 100, 2),
        })
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data.append((name, fpr, tpr, results[-1]['ROC-AUC'] / 100))
        cm_data.append((name, confusion_matrix(y_test, y_pred)))

    joblib.dump(trained['Random Forest'], MODEL_PATH)
    joblib.dump(scaler,                   SCALER_PATH)

    return pd.DataFrame(results), trained, scaler, X_test_sc, roc_data, cm_data

# ─────────────────────────────────────────────
#  PLOT FUNCTIONS
# ─────────────────────────────────────────────
COLORS = ['#4f46e5', '#e91e8c', '#10b981', '#f59e0b']

def plot_roc(roc_data):
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, fpr, tpr, auc) in enumerate(roc_data):
        ax.plot(fpr, tpr, color=COLORS[i], lw=2.5, label=f'{name} (AUC={auc:.2f})')
    ax.plot([0,1],[0,1],'k--', lw=1, alpha=0.4)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — All Models', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    return fig

def plot_metrics(results_df):
    metrics = ['Accuracy','Precision','Recall','F1-Score','ROC-AUC']
    x = np.arange(len(results_df))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, metric in enumerate(metrics):
        ax.bar(x + i*width, results_df[metric], width,
               label=metric, color=COLORS[i % len(COLORS)], alpha=0.88)
    ax.set_xticks(x + width*2)
    ax.set_xticklabels(results_df['Model'], fontsize=10)
    ax.set_ylabel('Score (%)')
    ax.set_ylim(50, 108)
    ax.set_title('Model Performance Comparison', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig

def plot_confusion(cm_data):
    n = len(cm_data)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    if n == 1: axes = [axes]
    for ax, (name, cm) in zip(axes, cm_data):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No PCOS','PCOS'],
                    yticklabels=['No PCOS','PCOS'])
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    fig.suptitle('Confusion Matrices', fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig

def get_shap_array(shap_values):
    if isinstance(shap_values, list):
        sv = np.array(shap_values[1])
    else:
        sv = np.array(shap_values)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv

def plot_shap_global(model, X_test_sc, feature_names):
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_sc)
    sv          = get_shap_array(shap_values)
    mean_shap   = [float(v) for v in np.abs(sv).mean(axis=0)]
    sorted_idx  = sorted(range(len(mean_shap)), key=lambda i: mean_shap[i])
    sorted_feats = [str(feature_names[i]) for i in sorted_idx]
    sorted_vals  = [mean_shap[i] for i in sorted_idx]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(sorted_feats, sorted_vals, color='#4f46e5')
    ax.set_xlabel('Mean |SHAP Value|')
    ax.set_title('Feature Importance (SHAP) - Random Forest', fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig

def plot_shap_patient(model, arr_sc, feature_names):
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(arr_sc)
    sv          = get_shap_array(shap_values)
    shap_vals   = [float(v) for v in sv[0]]
    sorted_pairs = sorted(zip(feature_names, shap_vals), key=lambda x: abs(x[1]), reverse=True)
    names  = [str(p[0]) for p in sorted_pairs]
    svals  = [float(p[1]) for p in sorted_pairs]
    colors = ['#ef4444' if v > 0 else '#10b981' for v in svals]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names[::-1], svals[::-1], color=colors[::-1])
    ax.axvline(0, color='black', lw=0.8)
    ax.set_xlabel('SHAP Value (impact on prediction)')
    ax.set_title('What Drove This Prediction?', fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig, shap_vals, names

# ─────────────────────────────────────────────
#  REAL-TIME RISK MONITORING GRAPH
# ─────────────────────────────────────────────
def plot_realtime_risk(patient_name):
    df = get_patient_history(patient_name)
    if df.empty or len(df) < 2:
        return None, "Need at least 2 visits to show trend."

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # --- Top: Risk score trend ---
    ax1 = axes[0]
    timestamps = pd.to_datetime(df['timestamp'])
    probs = df['pcos_probability'].astype(float) * 100
    visits = [f"Visit {i+1}\n{t.strftime('%d %b %Y')}" for i, t in enumerate(timestamps)]

    ax1.plot(visits, probs, marker='o', color='#4f46e5', lw=2.5, markersize=8, zorder=3)
    ax1.fill_between(visits, probs, alpha=0.15, color='#4f46e5')
    ax1.axhline(50, color='red', linestyle='--', lw=1.5, alpha=0.7, label='Risk Threshold (50%)')

    for i, (v, p) in enumerate(zip(visits, probs)):
        color = '#ef4444' if p >= 50 else '#10b981'
        ax1.annotate(f'{p:.1f}%', (v, p),
                     textcoords="offset points", xytext=(0, 10),
                     ha='center', fontsize=10, color=color, fontweight='bold')

    ax1.set_ylim(0, 105)
    ax1.set_ylabel('PCOS Risk Score (%)', fontsize=11)
    ax1.set_title(f'Risk Score Trend — {patient_name}', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)

    # Colour background zones
    ax1.axhspan(0,  50, alpha=0.03, color='green')
    ax1.axhspan(50, 105, alpha=0.03, color='red')

    # --- Bottom: Feature trends ---
    ax2 = axes[1]
    feature_cols = {
        'AMH (ng/mL)':       'amh',
        'LH (mIU/mL)':       'lh',
        'Follicle No. (L)':  'follicle_l',
        'BMI':               'bmi',
    }
    colors_feat = ['#e91e8c', '#f59e0b', '#10b981', '#4f46e5']
    for (label, col), color in zip(feature_cols.items(), colors_feat):
        if col in df.columns:
            vals = df[col].astype(float)
            norm_vals = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9) * 100
            ax2.plot(visits, norm_vals, marker='s', lw=2, label=label,
                     color=color, markersize=6)

    ax2.set_ylabel('Normalised Feature Value (%)', fontsize=11)
    ax2.set_title('Key Feature Trends Across Visits', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, loc='upper left')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(-5, 110)

    fig.tight_layout(pad=3.0)
    return fig, None

def plot_slider_realtime(values, feature_names, model, scaler):
    """Live risk gauge that updates as sliders change."""
    arr    = np.array(values).reshape(1, -1)
    arr_sc = scaler.transform(arr)
    prob   = model.predict_proba(arr_sc)[0][1]

    fig, ax = plt.subplots(figsize=(6, 3))
    bar_color = '#ef4444' if prob >= 0.5 else '#10b981'
    ax.barh(['PCOS Risk'], [prob * 100], color=bar_color, height=0.4)
    ax.barh(['PCOS Risk'], [100], color='#e5e7eb', height=0.4, zorder=0)
    ax.set_xlim(0, 100)
    ax.axvline(50, color='gray', linestyle='--', lw=1)
    ax.set_xlabel('Risk Score (%)', fontsize=11)
    ax.set_title(f'Live Risk Score: {prob*100:.1f}%', fontsize=13, fontweight='bold', color=bar_color)
    ax.set_yticks([])
    ax.annotate(f'{prob*100:.1f}%', (prob*100, 0),
                textcoords="offset points", xytext=(5, 0),
                va='center', fontsize=13, fontweight='bold', color=bar_color)
    fig.tight_layout()
    return fig, prob

# ─────────────────────────────────────────────
#  HISTORY DASHBOARD
# ─────────────────────────────────────────────
def plot_history_dashboard(df):
    if df.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Pie chart — PCOS vs No PCOS
    counts = df['prediction'].value_counts()
    colors_pie = ['#ef4444', '#10b981']
    axes[0].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                colors=colors_pie[:len(counts)], startangle=90)
    axes[0].set_title('PCOS vs No PCOS\n(All Patients)', fontweight='bold')

    # Risk score distribution
    probs = df['pcos_probability'].astype(float) * 100
    axes[1].hist(probs, bins=15, color='#4f46e5', alpha=0.8, edgecolor='white')
    axes[1].axvline(50, color='red', linestyle='--', lw=2, label='Threshold')
    axes[1].set_xlabel('Risk Score (%)')
    axes[1].set_ylabel('Number of Patients')
    axes[1].set_title('Risk Score Distribution', fontweight='bold')
    axes[1].legend()

    # Monthly trend
    df['month'] = pd.to_datetime(df['timestamp']).dt.strftime('%b %Y')
    monthly = df.groupby('month').size().reset_index(name='count')
    axes[2].bar(monthly['month'], monthly['count'], color='#10b981', alpha=0.85)
    axes[2].set_xlabel('Month')
    axes[2].set_ylabel('Predictions Made')
    axes[2].set_title('Predictions Per Month', fontweight='bold')
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=30, ha='right')

    fig.tight_layout()
    return fig

# ─────────────────────────────────────────────
#  INITIALISE
# ─────────────────────────────────────────────
init_db()

if 'logged_in' not in st.session_state:
    st.session_state['logged_in']  = False
    st.session_state['username']   = ''
    st.session_state['role']       = ''

# ─────────────────────────────────────────────
#  LOGIN PAGE
# ─────────────────────────────────────────────
def show_login():
    st.markdown("""
    <div style='text-align:center; padding: 40px 0 10px 0'>
        <h1 style='color:#4f46e5'>🔬 PCOS Early Detection System</h1>
        <p style='color:gray; font-size:16px'>
            Machine Learning-Based Clinical Decision Support
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])

        with tab1:
            st.markdown("### Login")
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            if st.button("Login", use_container_width=True, type="primary"):
                role = verify_login(username, password)
                if role:
                    st.session_state['logged_in'] = True
                    st.session_state['username']  = username
                    st.session_state['role']      = role
                    st.success(f"Welcome, {username}! Role: {role.capitalize()}")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

            st.markdown("---")
            st.markdown("**Demo Accounts:**")
            st.code("Doctor : doctor1 / doctor123\nPatient: patient1 / patient123\nAdmin  : admin / admin123")

        with tab2:
            st.markdown("### Create Account")
            new_user = st.text_input("Choose Username", key="reg_user")
            new_pass = st.text_input("Choose Password", type="password", key="reg_pass")
            new_role = st.selectbox("Role", ["doctor", "patient"], key="reg_role")
            if st.button("Register", use_container_width=True):
                if new_user and new_pass:
                    if register_user(new_user, new_pass, new_role):
                        st.success("Account created! Please login.")
                    else:
                        st.error("Username already exists.")
                else:
                    st.warning("Please fill all fields.")

# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────
def show_app():
    # Sidebar
    st.sidebar.markdown(f"### 👤 {st.session_state['username']}")
    st.sidebar.markdown(f"**Role:** {st.session_state['role'].capitalize()}")
    st.sidebar.markdown("---")

    role = st.session_state['role']

    if role == "admin":
        pages = ["🏠 Home", "🧠 Train Models", "👤 Predict Patient",
                 "📋 Patient History", "📊 Analytics Dashboard"]
    elif role == "doctor":
        pages = ["🏠 Home", "🧠 Train Models", "👤 Predict Patient",
                 "📋 Patient History", "📊 Analytics Dashboard"]
    else:  # patient
        pages = ["🏠 Home", "👤 My Risk Check", "📈 My History"]

    page = st.sidebar.radio("Navigate", pages)
    st.sidebar.markdown("---")

    st.sidebar.markdown("**ML Models**")
    st.sidebar.markdown("✅ Logistic Regression\n✅ SVM\n✅ Random Forest\n✅ Neural Network")
    st.sidebar.markdown("---")

    st.sidebar.markdown("**Features**")
    for f, info in FEATURE_INFO.items():
        st.sidebar.markdown(f"• **{f}** — {info}")
    st.sidebar.markdown("---")

    if st.sidebar.button("🚪 Logout"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    # ── HOME ──────────────────────────────────
    if page in ("🏠 Home",):
        st.title("🔬 PCOS Early Detection System")
        st.subheader("Machine Learning-Based Diagnosis — Enhanced v2.0")
        st.markdown("---")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("ML Models",    "4")
        c2.metric("Key Features", "9")
        c3.metric("Dataset",      "541 + augmented")
        c4.metric("Best AUC",     "~96%")
        c5.metric("Patients Seen", len(get_all_history(role="admin")))

        st.markdown("---")
        st.markdown("### How It Works")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.info("**📁 Step 1 — Login**\n\nSecure role-based login for Doctors, Patients, and Admins.")
        with col2:
            st.info("**🧠 Step 2 — Train**\n\nUpload CSV. System augments data, trains 4 models, evaluates with SHAP.")
        with col3:
            st.info("**👤 Step 3 — Predict**\n\nEnter 9 clinical values. Get instant risk score with real-time live gauge.")
        with col4:
            st.info("**📋 Step 4 — Track**\n\nEvery prediction saved to SQLite. Monitor patient risk trends over time.")

        st.markdown("---")
        st.markdown("### Key Clinical Indicators")
        col1, col2, col3 = st.columns(3)
        items = list(FEATURE_INFO.items())
        for i, (feat, info) in enumerate(items):
            [col1, col2, col3][i % 3].success(f"**{feat}**\n\n{info}")

    # ── TRAIN MODELS ──────────────────────────
    elif page == "🧠 Train Models":
        st.title("🧠 Train Models")
        st.markdown("Upload one or more PCOS dataset CSVs. Small datasets are automatically augmented to 2000 samples.")
        st.markdown("---")

        uploaded_files = st.file_uploader(
            "Upload CSV Dataset(s) — multiple files supported",
            type=['csv'], accept_multiple_files=True)

        if uploaded_files:
            dfs = []
            for uf in uploaded_files:
                df_tmp = pd.read_csv(uf, engine='python', on_bad_lines='skip')
                df_tmp.columns = df_tmp.columns.str.strip()
                dfs.append(df_tmp)
            combined = pd.concat(dfs, ignore_index=True)
            st.success(f"Combined dataset: **{combined.shape[0]} rows × {combined.shape[1]} columns**")
            st.dataframe(combined.head(), use_container_width=True)
            st.markdown("---")

            augment = st.checkbox("Auto-augment dataset to 2000 samples (recommended for small datasets)", value=True)

            if st.button("🚀 Train All 4 Models"):
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.csv')
                combined.to_csv(tmp.name, index=False)
                tmp.close()

                with st.spinner("Training Logistic Regression, SVM, Random Forest, Neural Network..."):
                    X, y, feature_names, n_rows = load_data(tmp.name)
                    results_df, trained, scaler, X_test_sc, roc_data, cm_data = \
                        train_all_models(X, y, augment=augment)

                st.session_state['results_df']    = results_df
                st.session_state['trained']       = trained
                st.session_state['scaler']        = scaler
                st.session_state['feature_names'] = feature_names
                st.session_state['X_test_sc']     = X_test_sc
                st.session_state['roc_data']      = roc_data
                st.session_state['cm_data']       = cm_data

                aug_note = f" (augmented to 2000)" if augment and n_rows < 2000 else ""
                st.success(f"✅ All models trained on {n_rows} original samples{aug_note}!")
                joblib.dump(feature_names, FEATURES_PATH)

        if 'results_df' in st.session_state:
            results_df    = st.session_state['results_df']
            trained       = st.session_state['trained']
            feature_names = st.session_state['feature_names']
            X_test_sc     = st.session_state['X_test_sc']
            roc_data      = st.session_state['roc_data']
            cm_data       = st.session_state['cm_data']

            st.markdown("---")
            st.markdown("### 📊 Model Performance Summary")
            st.dataframe(
                results_df.style.highlight_max(
                    subset=['Accuracy','Precision','Recall','F1-Score','ROC-AUC'],
                    color='#d1fae5'),
                use_container_width=True)

            best = results_df.loc[results_df['ROC-AUC'].idxmax()]
            st.success(f"🏆 Best Model: **{best['Model']}** — AUC = **{best['ROC-AUC']}%**")

            st.markdown("---")
            tab1, tab2, tab3, tab4 = st.tabs([
                "📈 ROC Curves", "📊 Model Comparison",
                "🔲 Confusion Matrices", "🔍 SHAP Importance"])

            with tab1:
                st.pyplot(plot_roc(roc_data))
            with tab2:
                st.pyplot(plot_metrics(results_df))
            with tab3:
                st.pyplot(plot_confusion(cm_data))
            with tab4:
                with st.spinner("Computing SHAP values..."):
                    st.pyplot(plot_shap_global(trained['Random Forest'], X_test_sc, feature_names))
                st.info("SHAP shows which features most influence predictions across all patients.")

    # ── PREDICT PATIENT (Doctor/Admin) ────────
    elif page in ("👤 Predict Patient", "👤 My Risk Check"):
        title = "👤 Predict New Patient" if role != "patient" else "👤 My PCOS Risk Check"
        st.title(title)
        st.markdown("Use the sliders to enter values. The **live risk gauge updates instantly** as you adjust.")
        st.markdown("---")

        if not os.path.exists(MODEL_PATH):
            st.error("⚠️ No trained model found. Please go to **Train Models** first.")
        else:
            model  = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            feature_names = st.session_state.get('feature_names', SELECTED_FEATURES)
            if os.path.exists(FEATURES_PATH):
                feature_names = joblib.load(FEATURES_PATH)

            # Patient name input
            if role == "patient":
                patient_name = st.session_state['username']
                st.info(f"Recording prediction for: **{patient_name}**")
            else:
                patient_name = st.text_input("Patient Name / ID", placeholder="e.g. Priya Sharma")

            st.markdown("---")

            # ── SLIDERS ──
            col1, col2 = st.columns(2)
            values = []
            for i, feat in enumerate(feature_names):
                col = col1 if i % 2 == 0 else col2
                rng = FEATURE_RANGES.get(feat, (0.0, 100.0, 50.0, 1.0))
                mn, mx, default, step = rng
                with col:
                    if feat == 'Weight gain(Y/N)':
                        choice = st.selectbox(
                            f"**{feat}** — {FEATURE_INFO.get(feat,'')}",
                            ["No (0)", "Yes (1)"], key=f"sl_{feat}")
                        val = 1 if "Yes" in choice else 0
                    elif step == 1:
                        val = st.slider(
                            f"**{feat}** — {FEATURE_INFO.get(feat,'')}",
                            min_value=int(mn), max_value=int(mx),
                            value=int(default), step=int(step), key=f"sl_{feat}")
                    else:
                        val = st.slider(
                            f"**{feat}** — {FEATURE_INFO.get(feat,'')}",
                            min_value=float(mn), max_value=float(mx),
                            value=float(default), step=float(step), key=f"sl_{feat}")
                    values.append(val)

            # ── LIVE RISK GAUGE (updates with every slider move) ──
            st.markdown("---")
            st.markdown("### 📡 Live Risk Gauge")
            live_fig, live_prob = plot_slider_realtime(values, feature_names, model, scaler)
            gauge_placeholder = st.pyplot(live_fig)
            plt.close()

            risk_color = "🔴" if live_prob >= 0.5 else "🟢"
            st.markdown(f"**Current live risk: {risk_color} {live_prob*100:.1f}%** — "
                        f"{'PCOS Likely' if live_prob >= 0.5 else 'PCOS Unlikely'}")

            st.markdown("---")

            if st.button("🔍 Confirm Prediction & Save to History", use_container_width=True):
                arr    = np.array(values).reshape(1, -1)
                arr_sc = scaler.transform(arr)
                prob   = model.predict_proba(arr_sc)[0][1]
                prediction = "PCOS Detected" if prob >= 0.5 else "No PCOS"

                st.markdown("### 📋 Final Result")
                if prob >= 0.5:
                    st.error(f"### ⚠️ PCOS Detected — {prob*100:.1f}% Confidence")
                    st.markdown("**Recommendation:** Please consult an endocrinologist for further evaluation.")
                else:
                    st.success(f"### ✅ No PCOS Detected — {(1-prob)*100:.1f}% Confidence")
                    st.markdown("**Recommendation:** Continue with routine checkups. Maintain healthy BMI and cycle regularity.")

                st.progress(int(prob * 100))
                st.caption(f"PCOS risk score: {prob*100:.1f}%")

                # SHAP explanation
                st.markdown("---")
                st.markdown("### 🔎 What Influenced This Prediction?")
                try:
                    fig_shap, shap_vals, sorted_feats = plot_shap_patient(model, arr_sc, feature_names)
                    st.pyplot(fig_shap)
                    st.caption("🔴 Red = increases PCOS risk   🟢 Green = decreases PCOS risk")
                    st.markdown("#### Factor Breakdown")
                    for feat, val in zip(sorted_feats, shap_vals):
                        direction = "🔴 increases" if val > 0 else "🟢 decreases"
                        st.markdown(f"- **{feat}**: {direction} risk (impact = {val:.3f})")
                except Exception as e:
                    shap_vals = None
                    sorted_feats = feature_names
                    st.warning(f"SHAP explanation unavailable: {e}")

                # Save to DB
                if patient_name:
                    save_prediction(
                        patient_name,
                        st.session_state['username'],
                        values, prob, prediction,
                        shap_vals if shap_vals else [0]*len(feature_names),
                        feature_names)
                    st.success(f"✅ Prediction saved to database for **{patient_name}**")
                else:
                    st.warning("Enter a patient name to save to history.")

    # ── PATIENT HISTORY (Doctor/Admin) ────────
    elif page == "📋 Patient History":
        st.title("📋 Patient History")
        st.markdown("---")

        role = st.session_state['role']
        username = st.session_state['username']
        df_hist = get_all_history(username, role)

        if df_hist.empty:
            st.info("No predictions recorded yet. Make a prediction first.")
        else:
            st.success(f"Total records: **{len(df_hist)}**")

            # Search & filter
            col1, col2 = st.columns(2)
            with col1:
                search = st.text_input("🔍 Search by patient name")
            with col2:
                filter_pred = st.selectbox("Filter by", ["All", "PCOS Detected", "No PCOS"])

            filtered = df_hist.copy()
            if search:
                filtered = filtered[filtered['patient_name'].str.contains(search, case=False, na=False)]
            if filter_pred != "All":
                filtered = filtered[filtered['prediction'] == filter_pred]

            st.dataframe(
                filtered[['patient_name','timestamp','pcos_probability','prediction',
                           'age','bmi','amh','follicle_l']].rename(columns={
                    'patient_name': 'Patient',
                    'timestamp': 'Date/Time',
                    'pcos_probability': 'Risk Score',
                    'prediction': 'Result',
                    'age': 'Age',
                    'bmi': 'BMI',
                    'amh': 'AMH',
                    'follicle_l': 'Follicle No (L)'
                }),
                use_container_width=True)

            # Per-patient risk trend
            st.markdown("---")
            st.markdown("### 📈 Patient Risk Trend")
            patients = df_hist['patient_name'].dropna().unique().tolist()
            if patients:
                selected_patient = st.selectbox("Select patient to view trend", patients)
                trend_fig, msg = plot_realtime_risk(selected_patient)
                if trend_fig:
                    st.pyplot(trend_fig)
                    plt.close()
                else:
                    st.info(msg)

            # Export
            st.markdown("---")
            csv_export = filtered.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Export History as CSV",
                csv_export,
                file_name=f"pcos_history_{username}.csv",
                mime='text/csv')

    # ── ANALYTICS DASHBOARD (Doctor/Admin) ────
    elif page == "📊 Analytics Dashboard":
        st.title("📊 Analytics Dashboard")
        st.markdown("---")

        role = st.session_state['role']
        username = st.session_state['username']
        df_hist = get_all_history(username, role)

        if df_hist.empty:
            st.info("No data available. Make some predictions first.")
        else:
            # KPI row
            total = len(df_hist)
            pcos_count = len(df_hist[df_hist['prediction'] == 'PCOS Detected'])
            avg_risk = df_hist['pcos_probability'].astype(float).mean() * 100
            high_risk = len(df_hist[df_hist['pcos_probability'].astype(float) >= 0.7])

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Patients", total)
            c2.metric("PCOS Detected", pcos_count)
            c3.metric("Avg Risk Score", f"{avg_risk:.1f}%")
            c4.metric("High Risk (≥70%)", high_risk)

            st.markdown("---")
            dash_fig = plot_history_dashboard(df_hist)
            if dash_fig:
                st.pyplot(dash_fig)
                plt.close()

            # Feature averages comparison
            st.markdown("---")
            st.markdown("### 🔬 Average Feature Values: PCOS vs No PCOS")
            pcos_df    = df_hist[df_hist['prediction'] == 'PCOS Detected']
            no_pcos_df = df_hist[df_hist['prediction'] == 'No PCOS']
            feat_map = {'AMH': 'amh', 'LH': 'lh', 'BMI': 'bmi',
                        'Follicle No (L)': 'follicle_l', 'Waist:Hip': 'waist_hip'}
            compare_data = []
            for label, col in feat_map.items():
                compare_data.append({
                    'Feature': label,
                    'PCOS':    pcos_df[col].astype(float).mean() if not pcos_df.empty else 0,
                    'No PCOS': no_pcos_df[col].astype(float).mean() if not no_pcos_df.empty else 0,
                })
            compare_df = pd.DataFrame(compare_data)
            fig_comp, ax_comp = plt.subplots(figsize=(9, 4))
            x = np.arange(len(compare_df))
            ax_comp.bar(x - 0.2, compare_df['PCOS'],    0.35, label='PCOS',    color='#ef4444', alpha=0.85)
            ax_comp.bar(x + 0.2, compare_df['No PCOS'], 0.35, label='No PCOS', color='#10b981', alpha=0.85)
            ax_comp.set_xticks(x)
            ax_comp.set_xticklabels(compare_df['Feature'])
            ax_comp.set_ylabel('Average Value')
            ax_comp.set_title('Feature Averages by Diagnosis', fontweight='bold')
            ax_comp.legend()
            st.pyplot(fig_comp)
            plt.close()

    # ── MY HISTORY (Patient) ──────────────────
    elif page == "📈 My History":
        st.title("📈 My Risk History")
        st.markdown("---")
        patient_name = st.session_state['username']
        df_mine = get_patient_history(patient_name)

        if df_mine.empty:
            st.info("No predictions recorded yet. Go to **My Risk Check** to make your first assessment.")
        else:
            st.success(f"You have **{len(df_mine)} visit(s)** on record.")
            st.dataframe(
                df_mine[['timestamp','pcos_probability','prediction']].rename(columns={
                    'timestamp': 'Date/Time',
                    'pcos_probability': 'Risk Score',
                    'prediction': 'Result'}),
                use_container_width=True)

            st.markdown("---")
            trend_fig, msg = plot_realtime_risk(patient_name)
            if trend_fig:
                st.markdown("### 📈 Your Risk Score Over Time")
                st.pyplot(trend_fig)
                plt.close()
            else:
                st.info(msg)

# ─────────────────────────────────────────────
#  ROUTER
# ─────────────────────────────────────────────
if not st.session_state['logged_in']:
    show_login()
else:
    show_app()
