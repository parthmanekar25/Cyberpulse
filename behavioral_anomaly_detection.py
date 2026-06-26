"""
CyberPulseAI — Stage II: Behavioral Anomaly Detection (LSTM Autoencoder)
========================================================================
Purpose : Detect ransomware & insider threats via file I/O behavior
Method  : LSTM Autoencoder trained ONLY on normal behavior
          During inference, anomalies are flagged when reconstruction
          error exceeds a dynamic threshold:

              anomaly = 1  if  RE(x) > μ_RE + k · σ_RE

          where RE = ||x - x̂||², μ_RE and σ_RE are computed from
          normal validation data, and k is a sensitivity parameter.

Dataset : NSL-KDD (same dataset, different approach)
          - Train autoencoder on NORMAL traffic only
          - Test: normal traffic should reconstruct well (low error)
                  attack traffic should reconstruct poorly (high error)

Integration: Works alongside Flow IDS (Stage I):
  - Stage I (Bi-LSTM classifier) → multi-class attack detection
  - Stage II (Autoencoder)       → zero-day / unknown anomaly detection
  Both outputs feed into the Threat Correlation GNN module

=== COLAB INSTRUCTIONS ===
  1. Open in Google Colab
  2. Set Runtime → Change runtime type → GPU (T4 recommended)
  3. Run all cells — dataset downloads automatically from Kaggle
  4. Plots display inline, models save to /content/output_autoencoder/
  5. (Optional) Mount Google Drive to persist saved models
"""

# ═══════════════════════════════════════════════
# COLAB SETUP — run this first
# ═══════════════════════════════════════════════
import subprocess
import sys

def install_if_missing(package, import_name=None):
    """Install package if not already available."""
    import_name = import_name or package
    try:
        __import__(import_name)
    except ImportError:
        print(f"  Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

# Ensure all dependencies are present
install_if_missing("scikit-learn", "sklearn")
install_if_missing("seaborn")
install_if_missing("joblib")
print("✅ All dependencies ready.")

# ── Download NSL-KDD dataset automatically ──
def download_nsl_kdd(data_dir):
    """Download NSL-KDD dataset if not already present."""
    import urllib.request
    import zipfile

    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path  = os.path.join(data_dir, "KDDTest+.txt")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print("✅ NSL-KDD dataset already downloaded.")
        return

    print("📥 Downloading NSL-KDD dataset...")
    base_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
    files = {
        "KDDTrain+.txt": base_url + "KDDTrain%2B.txt",
        "KDDTest+.txt":  base_url + "KDDTest%2B.txt",
    }
    for fname, url in files.items():
        dest = os.path.join(data_dir, fname)
        print(f"  Downloading {fname}...")
        urllib.request.urlretrieve(url, dest)
        print(f"  ✅ {fname} ({os.path.getsize(dest) / 1e6:.1f} MB)")

    print("✅ NSL-KDD dataset ready.")

# ── Optional: Mount Google Drive for persisting models ──
def mount_google_drive():
    """Mount Google Drive in Colab (optional, for saving models)."""
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print("✅ Google Drive mounted at /content/drive")
        return True
    except (ImportError, Exception):
        print("ℹ️  Not running in Colab or Drive not mounted. Using local storage.")
        return False

# ═══════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════
import os
import numpy as np
import pandas as pd
import json
import time
import joblib
import warnings

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, auc, roc_auc_score,
    f1_score, precision_score, recall_score
)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# For inline plots in Colab
try:
    from google.colab import output
    from IPython import get_ipython
    get_ipython().run_line_magic('matplotlib', 'inline')
except Exception:
    pass

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ═══════════════════════════════════════════════
# CONFIG  (Colab-compatible paths)
# ═══════════════════════════════════════════════
class AEConfig:
    # ── Paths (local execution) ──
    DATA_DIR       = "/Users/parth/Downloads/archive-4"
    TRAIN_FILE     = os.path.join(DATA_DIR, "KDDTrain+.txt")
    TEST_FILE      = os.path.join(DATA_DIR, "KDDTest+.txt")
    OUTPUT_DIR     = "/Users/parth/final yeara project/output_autoencoder"

    # (Optional) Save to Google Drive for persistence across sessions
    # Uncomment the line below if you mounted Drive:
    # OUTPUT_DIR   = "/content/drive/MyDrive/CyberPulseAI/output_autoencoder"

    # ── Autoencoder Architecture ──
    SEQ_LENGTH     = 10         # window of flows for temporal context
    ENCODING_DIM   = 32         # bottleneck dimension
    LSTM_ENC_1     = 64         # encoder LSTM units
    LSTM_ENC_2     = 32         # encoder LSTM units (deeper)
    LSTM_DEC_1     = 32         # decoder LSTM units
    LSTM_DEC_2     = 64         # decoder LSTM units (deeper)
    DROPOUT        = 0.2

    # ── Training ──
    LEARNING_RATE  = 1e-3
    BATCH_SIZE     = 128
    EPOCHS         = 3
    PATIENCE       = 3
    LR_PATIENCE    = 2

    # ── Anomaly Threshold ──
    THRESHOLD_K    = 3.0        # μ + k·σ (higher k = fewer false positives)


# ═══════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def load_and_preprocess():
    """
    Load NSL-KDD and split into:
      - normal_train: ONLY normal traffic (autoencoder learns "normal")
      - normal_val:   normal traffic for threshold calibration
      - test_normal:  normal traffic for testing
      - test_attack:  attack traffic for testing
    """
    print("=" * 60)
    print("LOADING DATA FOR AUTOENCODER")
    print("=" * 60)

    train = pd.read_csv(AEConfig.TRAIN_FILE, header=None, names=NSL_KDD_COLUMNS)
    test  = pd.read_csv(AEConfig.TEST_FILE,  header=None, names=NSL_KDD_COLUMNS)

    train.drop("difficulty_level", axis=1, inplace=True)
    test.drop("difficulty_level", axis=1, inplace=True)

    # Binary labels: normal vs attack
    train["is_attack"] = (~train["label"].str.strip(".").eq("normal")).astype(int)
    test["is_attack"]  = (~test["label"].str.strip(".").eq("normal")).astype(int)

    # Keep original attack type for analysis
    test["attack_type"] = test["label"].str.strip(".")

    print(f"  Train: {len(train):,} samples ({(train['is_attack']==0).sum():,} normal, "
          f"{(train['is_attack']==1).sum():,} attack)")
    print(f"  Test:  {len(test):,} samples ({(test['is_attack']==0).sum():,} normal, "
          f"{(test['is_attack']==1).sum():,} attack)")

    # Separate features
    feature_cols = [c for c in train.columns if c not in ["label", "is_attack", "attack_type"]]

    # One-hot encode categoricals on combined data for alignment
    combined = pd.concat([train[feature_cols], test[feature_cols]], axis=0)
    combined = pd.get_dummies(combined, columns=CATEGORICAL_COLS)
    feature_names = list(combined.columns)

    X_train = combined.iloc[:len(train)].values
    X_test  = combined.iloc[len(train):].values

    y_train = train["is_attack"].values
    y_test  = test["is_attack"].values
    test_attack_types = test["attack_type"].values

    # Scale using ONLY normal training data (autoencoder should only learn normal)
    normal_mask_train = y_train == 0
    scaler = MinMaxScaler()
    scaler.fit(X_train[normal_mask_train])   # fit only on normal!

    X_train = scaler.transform(X_train)
    X_test  = scaler.transform(X_test)

    n_features = X_train.shape[1]
    print(f"  Features after encoding: {n_features}")

    # Split normal training data into train/val
    normal_indices = np.where(normal_mask_train)[0]
    np.random.shuffle(normal_indices)
    split = int(0.85 * len(normal_indices))
    train_idx = normal_indices[:split]
    val_idx   = normal_indices[split:]

    X_normal_train = X_train[train_idx]
    X_normal_val   = X_train[val_idx]

    print(f"  Normal train: {len(X_normal_train):,}")
    print(f"  Normal val:   {len(X_normal_val):,}")

    return (X_normal_train, X_normal_val, X_test, y_test,
            test_attack_types, scaler, n_features, feature_names)


# ═══════════════════════════════════════════════
# 2. SEQUENCE CREATION
# ═══════════════════════════════════════════════
def create_sequences(X, seq_length):
    """Create overlapping windows for LSTM input."""
    n = len(X)
    n_seq = n - seq_length + 1
    if n_seq <= 0:
        return X.reshape(1, n, X.shape[1])

    sequences = np.zeros((n_seq, seq_length, X.shape[1]), dtype=np.float32)
    for i in range(n_seq):
        sequences[i] = X[i:i + seq_length]
    return sequences


def create_sequences_with_labels(X, y, seq_length):
    """Create sequences with corresponding labels (label of last timestep)."""
    n = len(X)
    n_seq = n - seq_length + 1
    sequences = np.zeros((n_seq, seq_length, X.shape[1]), dtype=np.float32)
    labels = np.zeros(n_seq, dtype=np.int32)
    for i in range(n_seq):
        sequences[i] = X[i:i + seq_length]
        labels[i] = y[i + seq_length - 1]
    return sequences, labels


# ═══════════════════════════════════════════════
# 3. LSTM AUTOENCODER MODEL
# ═══════════════════════════════════════════════
def build_lstm_autoencoder(seq_length, n_features):
    """
    LSTM Autoencoder architecture:

    Encoder:
      Input(seq_length, n_features)
        → LSTM(64, return_sequences=True)
        → Dropout(0.2)
        → LSTM(32, return_sequences=False)  ← bottleneck

    Decoder:
        → RepeatVector(seq_length)
        → LSTM(32, return_sequences=True)
        → Dropout(0.2)
        → LSTM(64, return_sequences=True)
        → TimeDistributed(Dense(n_features))

    The model learns to reconstruct normal behavior.
    Anomalies produce high reconstruction error.
    """

    # ── Encoder ──
    inputs = layers.Input(shape=(seq_length, n_features), name="encoder_input")

    encoded = layers.LSTM(
        AEConfig.LSTM_ENC_1, return_sequences=True,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="encoder_lstm1"
    )(inputs)
    encoded = layers.Dropout(AEConfig.DROPOUT)(encoded)

    encoded = layers.LSTM(
        AEConfig.LSTM_ENC_2, return_sequences=False,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="encoder_lstm2"
    )(encoded)
    # This is the bottleneck — compressed representation of normal behavior

    # ── Decoder ──
    decoded = layers.RepeatVector(seq_length, name="repeat")(encoded)

    decoded = layers.LSTM(
        AEConfig.LSTM_DEC_1, return_sequences=True,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="decoder_lstm1"
    )(decoded)
    decoded = layers.Dropout(AEConfig.DROPOUT)(decoded)

    decoded = layers.LSTM(
        AEConfig.LSTM_DEC_2, return_sequences=True,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="decoder_lstm2"
    )(decoded)

    outputs = layers.TimeDistributed(
        layers.Dense(n_features), name="output"
    )(decoded)

    model = models.Model(inputs, outputs, name="LSTM_Autoencoder")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=AEConfig.LEARNING_RATE),
        loss="mse"   # reconstruction loss
    )

    return model


# ═══════════════════════════════════════════════
# 4. TRAINING
# ═══════════════════════════════════════════════
def train_autoencoder(model, X_train_seq, X_val_seq):
    """
    Train autoencoder on NORMAL data only.
    Target = Input (model learns to reconstruct normal behavior).
    """
    os.makedirs(AEConfig.OUTPUT_DIR, exist_ok=True)

    cb = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=AEConfig.PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=AEConfig.LR_PATIENCE,
            min_lr=1e-6, verbose=1
        ),
        callbacks.ModelCheckpoint(
            os.path.join(AEConfig.OUTPUT_DIR, "best_autoencoder.keras"),
            monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    print("\n" + "=" * 60)
    print("TRAINING LSTM AUTOENCODER (normal behavior only)")
    print("=" * 60)
    print(f"  Train sequences : {X_train_seq.shape}")
    print(f"  Val sequences   : {X_val_seq.shape}")
    print(f"  Target          : reconstruct input (self-supervised)")
    print()

    history = model.fit(
        X_train_seq, X_train_seq,       # input = target (reconstruction)
        validation_data=(X_val_seq, X_val_seq),
        epochs=AEConfig.EPOCHS,
        batch_size=AEConfig.BATCH_SIZE,
        callbacks=cb,
        verbose=1
    )

    return history


# ═══════════════════════════════════════════════
# 5. DYNAMIC THRESHOLD COMPUTATION
# ═══════════════════════════════════════════════
def compute_reconstruction_error(model, X_seq):
    """Compute per-sample MSE reconstruction error."""
    X_pred = model.predict(X_seq, verbose=0)
    # MSE per sample (averaged over timesteps and features)
    mse = np.mean(np.square(X_seq - X_pred), axis=(1, 2))
    return mse


def compute_dynamic_threshold(model, X_normal_val_seq, k=3.0):
    """
    Dynamic threshold based on normal validation data:
        threshold = μ_RE + k · σ_RE

    where RE = reconstruction error on normal data.
    Higher k → fewer false positives, might miss subtle anomalies.
    Lower k  → more sensitive, but more false alarms.
    """
    print("\n" + "=" * 60)
    print("COMPUTING DYNAMIC THRESHOLD")
    print("=" * 60)

    errors = compute_reconstruction_error(model, X_normal_val_seq)

    mu    = np.mean(errors)
    sigma = np.std(errors)
    threshold = mu + k * sigma

    print(f"  Normal validation errors:")
    print(f"    μ (mean)     : {mu:.6f}")
    print(f"    σ (std)      : {sigma:.6f}")
    print(f"    min          : {np.min(errors):.6f}")
    print(f"    max          : {np.max(errors):.6f}")
    print(f"    P95          : {np.percentile(errors, 95):.6f}")
    print(f"    P99          : {np.percentile(errors, 99):.6f}")
    print(f"  k              : {k}")
    print(f"  Threshold      : {threshold:.6f}")
    print(f"  Formula        : anomaly if RE > μ + {k}·σ = {threshold:.6f}")

    return threshold, mu, sigma, errors


# ═══════════════════════════════════════════════
# 6. ANOMALY DETECTION (INFERENCE)
# ═══════════════════════════════════════════════
def detect_anomalies(model, X_test_seq, y_test_seq, threshold, test_attack_types_seq):
    """
    Run anomaly detection on test data.
    Flag as anomaly if reconstruction error > threshold.
    """
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION ON TEST DATA")
    print("=" * 60)

    errors = compute_reconstruction_error(model, X_test_seq)
    predictions = (errors > threshold).astype(int)   # 1 = anomaly

    # Metrics
    acc  = np.mean(predictions == y_test_seq)
    f1   = f1_score(y_test_seq, predictions, average="binary")
    prec = precision_score(y_test_seq, predictions, average="binary")
    rec  = recall_score(y_test_seq, predictions, average="binary")

    # AUC using continuous error as score
    try:
        auc_score = roc_auc_score(y_test_seq, errors)
    except Exception:
        auc_score = None

    # Detection rate (recall for attacks)
    attack_mask = y_test_seq == 1
    det_rate = np.mean(predictions[attack_mask] == 1) if attack_mask.sum() > 0 else 0

    # FPR (normal flagged as anomaly)
    normal_mask = y_test_seq == 0
    fpr = np.mean(predictions[normal_mask] == 1) if normal_mask.sum() > 0 else 0

    print(f"\n  {'Metric':<25s} {'Value':>10s}")
    print(f"  {'-'*37}")
    print(f"  {'Accuracy':<25s} {acc*100:>9.2f}%")
    print(f"  {'F1 Score':<25s} {f1*100:>9.2f}%")
    print(f"  {'Precision':<25s} {prec*100:>9.2f}%")
    print(f"  {'Recall (Detection Rate)':<25s} {rec*100:>9.2f}%")
    print(f"  {'False Positive Rate':<25s} {fpr*100:>9.2f}%")
    if auc_score:
        print(f"  {'AUC-ROC':<25s} {auc_score:>9.4f}")
    print(f"  {'Threshold':<25s} {threshold:>9.6f}")

    # Per attack type analysis
    print(f"\n  Per-Attack-Type Detection:")
    print(f"  {'Attack Type':<20s} {'Count':>6s} {'Detected':>9s} {'Rate':>8s}")
    print(f"  {'-'*47}")
    unique_attacks = np.unique(test_attack_types_seq)
    for atk in sorted(unique_attacks):
        mask = test_attack_types_seq == atk
        count = mask.sum()
        if count > 0:
            detected = predictions[mask].sum()
            rate = detected / count
            print(f"  {atk:<20s} {count:>6d} {detected:>9d} {rate:>7.1%}")

    results = {
        "accuracy": round(float(acc), 4),
        "f1_score": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "detection_rate": round(float(det_rate), 4),
        "false_positive_rate": round(float(fpr), 4),
        "auc_roc": round(float(auc_score), 4) if auc_score else None,
        "threshold": round(float(threshold), 6),
    }

    return predictions, errors, results


# ═══════════════════════════════════════════════
# 7. VISUALISATIONS
# ═══════════════════════════════════════════════
def plot_autoencoder_results(errors, y_test_seq, threshold, history, predictions):
    """Generate all plots for the autoencoder module."""
    os.makedirs(AEConfig.OUTPUT_DIR, exist_ok=True)

    # ── 1. Training loss curve ──
    if history is not None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history.history["loss"], label="Train Loss", linewidth=2)
        ax.plot(history.history["val_loss"], label="Val Loss", linewidth=2)
        ax.set_title("Autoencoder Training Loss (MSE)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction Error (MSE)")
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(AEConfig.OUTPUT_DIR, "ae_training_loss.png"),
                    dpi=150, bbox_inches="tight")
        plt.show()

    # ── 2. Reconstruction error distribution ──
    fig, ax = plt.subplots(figsize=(12, 6))
    normal_errors = errors[y_test_seq == 0]
    attack_errors = errors[y_test_seq == 1]

    ax.hist(normal_errors, bins=100, alpha=0.7, label=f"Normal ({len(normal_errors):,})",
            color="#4CAF50", edgecolor="black", density=True)
    ax.hist(attack_errors, bins=100, alpha=0.7, label=f"Attack ({len(attack_errors):,})",
            color="#F44336", edgecolor="black", density=True)
    ax.axvline(threshold, color="black", linestyle="--", linewidth=2,
               label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Reconstruction Error (MSE)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Reconstruction Error Distribution: Normal vs Attack",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(AEConfig.OUTPUT_DIR, "ae_error_distribution.png"),
                dpi=150, bbox_inches="tight")
    plt.show()

    # ── 3. ROC curve ──
    from sklearn.metrics import roc_curve
    fpr_arr, tpr_arr, thresholds = roc_curve(y_test_seq, errors)
    roc_auc = auc(fpr_arr, tpr_arr)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(fpr_arr, tpr_arr, linewidth=2, color="#1976D2",
            label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — LSTM Autoencoder", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(AEConfig.OUTPUT_DIR, "ae_roc_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.show()

    # ── 4. Precision-Recall curve ──
    prec_arr, rec_arr, _ = precision_recall_curve(y_test_seq, errors)
    pr_auc = auc(rec_arr, prec_arr)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(rec_arr, prec_arr, linewidth=2, color="#FF9800",
            label=f"PR-AUC = {pr_auc:.4f}")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — LSTM Autoencoder",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(AEConfig.OUTPUT_DIR, "ae_pr_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.show()

    # ── 5. Confusion matrix ──
    cm = confusion_matrix(y_test_seq, predictions)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"],
                linewidths=0.5, ax=ax)
    ax.set_title("Confusion Matrix — LSTM Autoencoder",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(AEConfig.OUTPUT_DIR, "ae_confusion_matrix.png"),
                dpi=150, bbox_inches="tight")
    plt.show()

    # ── 6. Threshold sensitivity analysis ──
    k_values = np.arange(0.5, 6.0, 0.25)
    f1_scores = []
    fpr_scores = []
    recall_scores = []

    normal_val_mu = np.mean(errors[y_test_seq == 0])
    normal_val_sigma = np.std(errors[y_test_seq == 0])

    for k in k_values:
        t = normal_val_mu + k * normal_val_sigma
        preds = (errors > t).astype(int)
        f1_scores.append(f1_score(y_test_seq, preds, average="binary", zero_division=0))
        normal_mask = y_test_seq == 0
        fpr_scores.append(np.mean(preds[normal_mask] == 1))
        attack_mask = y_test_seq == 1
        recall_scores.append(np.mean(preds[attack_mask] == 1))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(k_values, f1_scores,     label="F1 Score",       linewidth=2, marker="o", markersize=4)
    ax.plot(k_values, recall_scores, label="Detection Rate", linewidth=2, marker="s", markersize=4)
    ax.plot(k_values, fpr_scores,    label="FPR",            linewidth=2, marker="^", markersize=4)
    ax.axvline(AEConfig.THRESHOLD_K, color="red", linestyle="--", alpha=0.7,
               label=f"Selected k={AEConfig.THRESHOLD_K}")
    ax.set_xlabel("k (threshold sensitivity)", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Threshold Sensitivity Analysis", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(AEConfig.OUTPUT_DIR, "ae_threshold_sensitivity.png"),
                dpi=150, bbox_inches="tight")
    plt.show()

    print(f"\n  All plots saved to: {AEConfig.OUTPUT_DIR}/")


# ═══════════════════════════════════════════════
# 8. REAL-TIME ANOMALY DETECTOR
# ═══════════════════════════════════════════════
class BehavioralAnomalyDetector:
    """
    Real-time anomaly detector using the trained autoencoder.
    Buffers incoming flows and flags anomalies when reconstruction
    error exceeds the dynamic threshold.

    Integration with Stage I (Flow IDS):
      - Stage I classifies known attack types (DoS, Probe, R2L, U2R)
      - Stage II detects unknown/zero-day anomalies
      - Both feed into the Threat Correlation module
    """

    def __init__(self, model, scaler, threshold, mu, sigma,
                 seq_length=10, k=3.0):
        self.model = model
        self.scaler = scaler
        self.threshold = threshold
        self.mu = mu
        self.sigma = sigma
        self.seq_length = seq_length
        self.k = k
        self.buffer = []

    def add_flow(self, raw_features: np.ndarray):
        """
        Process a new flow observation.
        Returns anomaly verdict when window is full.
        """
        scaled = self.scaler.transform(raw_features.reshape(1, -1))
        self.buffer.append(scaled.flatten())

        if len(self.buffer) >= self.seq_length:
            return self._detect()
        return None

    def _detect(self):
        window = np.array(self.buffer[-self.seq_length:])
        x = window.reshape(1, self.seq_length, -1)

        t0 = time.perf_counter()
        x_reconstructed = self.model.predict(x, verbose=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Reconstruction error
        re = float(np.mean(np.square(x - x_reconstructed)))
        is_anomaly = re > self.threshold

        # Anomaly severity score (0-1 scale)
        # How many std deviations above the mean
        z_score = (re - self.mu) / (self.sigma + 1e-10)
        severity = min(1.0, max(0.0, z_score / (2 * self.k)))

        return {
            "is_anomaly": bool(is_anomaly),
            "reconstruction_error": round(re, 6),
            "threshold": round(self.threshold, 6),
            "severity": round(severity, 4),
            "z_score": round(z_score, 2),
            "inference_ms": round(elapsed_ms, 2),
        }

    def update_threshold(self, new_normal_errors: np.ndarray):
        """
        Dynamically update threshold with new normal data.
        Enables the model to adapt to evolving normal behavior.
        """
        self.mu = np.mean(new_normal_errors)
        self.sigma = np.std(new_normal_errors)
        self.threshold = self.mu + self.k * self.sigma

    def reset(self):
        self.buffer = []


# ═══════════════════════════════════════════════
# 9. MAIN
# ═══════════════════════════════════════════════
def main():
    # ── Colab setup: download dataset ──
    download_nsl_kdd(AEConfig.DATA_DIR)

    # ── (Optional) Uncomment to mount Google Drive ──
    # mount_google_drive()
    # AEConfig.OUTPUT_DIR = "/content/drive/MyDrive/CyberPulseAI/output_autoencoder"

    os.makedirs(AEConfig.OUTPUT_DIR, exist_ok=True)

    # ── Check GPU ──
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✅ GPU detected: {gpus[0].name}")
    else:
        print("⚠️  No GPU detected. Training will be slower on CPU.")
        print("   Go to Runtime → Change runtime type → GPU")

    # ── Load & preprocess ──
    (X_normal_train, X_normal_val, X_test, y_test,
     test_attack_types, scaler, n_features, feature_names) = load_and_preprocess()

    # ── Create sequences ──
    print("\n  Creating sequences...")
    X_train_seq = create_sequences(X_normal_train, AEConfig.SEQ_LENGTH)
    X_val_seq   = create_sequences(X_normal_val,   AEConfig.SEQ_LENGTH)
    X_test_seq, y_test_seq = create_sequences_with_labels(
        X_test, y_test, AEConfig.SEQ_LENGTH
    )

    # Also get attack types for the sequenced test data
    n_test_seq = len(y_test_seq)
    test_attack_types_seq = test_attack_types[AEConfig.SEQ_LENGTH - 1:][:n_test_seq]

    print(f"  Train sequences : {X_train_seq.shape}")
    print(f"  Val sequences   : {X_val_seq.shape}")
    print(f"  Test sequences  : {X_test_seq.shape}")

    # ── Build model ──
    model = build_lstm_autoencoder(AEConfig.SEQ_LENGTH, n_features)
    model.summary()

    # ── Train ──
    history = train_autoencoder(model, X_train_seq, X_val_seq)

    # ── Compute threshold from normal validation data ──
    threshold, mu, sigma, val_errors = compute_dynamic_threshold(
        model, X_val_seq, k=AEConfig.THRESHOLD_K
    )

    # ── Detect anomalies on test set ──
    predictions, errors, results = detect_anomalies(
        model, X_test_seq, y_test_seq, threshold, test_attack_types_seq
    )

    # ── Visualisations (displayed inline in Colab) ──
    plot_autoencoder_results(errors, y_test_seq, threshold, history, predictions)

    # ── Save artifacts ──
    model.save(os.path.join(AEConfig.OUTPUT_DIR, "lstm_autoencoder_final.keras"))
    joblib.dump(scaler, os.path.join(AEConfig.OUTPUT_DIR, "ae_scaler.joblib"))

    threshold_info = {
        "mu": float(mu),
        "sigma": float(sigma),
        "k": AEConfig.THRESHOLD_K,
        "threshold": float(threshold),
    }
    with open(os.path.join(AEConfig.OUTPUT_DIR, "threshold_config.json"), "w") as f:
        json.dump(threshold_info, f, indent=2)
    with open(os.path.join(AEConfig.OUTPUT_DIR, "threshold_info.json"), "w") as f:
        json.dump(threshold_info, f, indent=2)

    with open(os.path.join(AEConfig.OUTPUT_DIR, "ae_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ── Summary ──
    print("\n" + "=" * 60)
    print("✅ AUTOENCODER TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Detection Rate : {results['detection_rate']*100:.2f}%")
    print(f"  F1 Score       : {results['f1_score']*100:.2f}%")
    print(f"  FPR            : {results['false_positive_rate']*100:.2f}%")
    print(f"  AUC-ROC        : {results.get('auc_roc', 'N/A')}")
    print(f"\n  Output dir: {AEConfig.OUTPUT_DIR}")
    for f in sorted(os.listdir(AEConfig.OUTPUT_DIR)):
        print(f"    - {f}")
    print("=" * 60)
    print("\n  💡 To persist models, mount Google Drive:")
    print("     Uncomment mount_google_drive() at the top of main()")
    print("     Then set AEConfig.OUTPUT_DIR to a Drive path")


if __name__ == "__main__":
    main()
