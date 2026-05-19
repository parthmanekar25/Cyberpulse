"""
CyberPulseAI — Stage I: Flow-Based Intrusion Detection  (v3 — Attention + Feature Engineering)
==============================================================================================
Architecture : Bidirectional LSTM + Self-Attention  (matches architecture diagram)
Baseline     : XGBoost  (for comparison)
Dataset      : NSL-KDD
Target       : High detection rate across ALL classes including R2L/U2R

v3 Changes (from v2 results: 75.9% accuracy, 64.9% detection rate):
  1. Added Feature Engineering pipeline (byte ratios, rates, log transforms, interaction features)
  2. Added Self-Attention after Bi-LSTM (architecture says Bi-LSTM/Attention)
  3. Switched from Sequential to Functional API for attention support
  4. All v2 fixes preserved (no SMOTE, class weights, focal loss)
"""

import os
import numpy as np
import pandas as pd
import warnings
import time
import json
import joblib

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ═══════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════
class Config:
    # ── Paths ──
    DATA_DIR        = "/Users/parth/Downloads/archive-4"
    TRAIN_FILE      = os.path.join(DATA_DIR, "KDDTrain+.txt")
    TEST_FILE       = os.path.join(DATA_DIR, "KDDTest+.txt")
    OUTPUT_DIR      = "/Users/parth/final yeara project/output"

    # ── Model ──
    WINDOW_SIZE     = 5        # reduced from 10: less boundary loss for minority classes
    LSTM_UNITS_1    = 128      # first Bi-LSTM layer
    LSTM_UNITS_2    = 64       # second LSTM layer
    DENSE_UNITS     = 128      # larger dense for more expressive classification head
    DROPOUT         = 0.3
    LEARNING_RATE   = 1e-3
    BATCH_SIZE      = 256
    EPOCHS          = 80
    PATIENCE        = 15       # early stopping patience
    LR_PATIENCE     = 7        # reduce-LR patience
    FOCAL_GAMMA     = 3.0      # increased from 2: harder focus on misclassified minority
    FOCAL_ALPHA     = 0.25     # focal loss alpha (overridden by per-class weights)

    # ── XGBoost ──
    XGB_ESTIMATORS  = 300
    XGB_MAX_DEPTH   = 8
    XGB_LR          = 0.1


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

# Fine-grained → 5 attack categories
LABEL_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def load_nsl_kdd():
    """Load NSL-KDD train and test CSVs with feature engineering."""
    from feature_engineering import engineer_features

    print("=" * 60)
    print("LOADING NSL-KDD DATASET")
    print("=" * 60)

    train = pd.read_csv(Config.TRAIN_FILE, header=None, names=NSL_KDD_COLUMNS)
    test  = pd.read_csv(Config.TEST_FILE,  header=None, names=NSL_KDD_COLUMNS)

    train.drop("difficulty_level", axis=1, inplace=True)
    test.drop("difficulty_level",  axis=1, inplace=True)

    # Map labels
    train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("Other")
    test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("Other")

    # ── Feature Engineering (v3) ──
    print("  Applying feature engineering...")
    label_train = train["label"].copy()
    label_test  = test["label"].copy()
    train = engineer_features(train.drop("label", axis=1))
    test  = engineer_features(test.drop("label", axis=1))
    train["label"] = label_train
    test["label"]  = label_test

    print(f"  Train shape : {train.shape}")
    print(f"  Test shape  : {test.shape}")
    print(f"\n  Train label distribution:")
    for lbl, cnt in train["label"].value_counts().items():
        print(f"    {lbl:8s} : {cnt:>6d}  ({cnt/len(train)*100:.1f}%)")
    print()

    return train, test


# ═══════════════════════════════════════════════
# 2. PREPROCESSING
# ═══════════════════════════════════════════════
def preprocess(train_df, test_df):
    """
    Pipeline (v2 — NO SMOTE):
      1. One-hot encode categoricals
      2. MinMax scale numerics
      3. Train/Val split (85/15) stratified
      4. Compute aggressive class weights (replaces SMOTE)
      5. Encode labels

    Why no SMOTE: SMOTE creates synthetic samples between real ones.
    When we then create sliding windows, these fake flows create
    temporal sequences that don't match real attack patterns.
    Result: LSTM learns noise for minority classes → R2L 8%, U2R 6%.
    Fix: Use inverse-frequency-squared class weights + focal loss.
    """
    print("=" * 60)
    print("PREPROCESSING (v2 — No SMOTE, aggressive class weights)")
    print("=" * 60)

    X_train = train_df.drop("label", axis=1).copy()
    X_test  = test_df.drop("label",  axis=1).copy()
    y_train = train_df["label"].copy()
    y_test  = test_df["label"].copy()

    # One-hot encode
    X_train = pd.get_dummies(X_train, columns=CATEGORICAL_COLS)
    X_test  = pd.get_dummies(X_test,  columns=CATEGORICAL_COLS)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    feature_names = list(X_train.columns)

    # Scale
    scaler = MinMaxScaler()
    X_train_np = scaler.fit_transform(X_train)
    X_test_np  = scaler.transform(X_test)

    # Encode labels
    le = LabelEncoder()
    y_train_np = le.fit_transform(y_train)
    y_test_np  = le.transform(y_test)

    print(f"  Classes       : {list(le.classes_)}")
    print(f"  Feature count : {X_train_np.shape[1]}")

    # Train/Val split (stratified)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_np, y_train_np,
        test_size=0.15, stratify=y_train_np, random_state=SEED
    )

    print(f"  Train samples : {X_tr.shape[0]:,}")
    print(f"  Val samples   : {X_val.shape[0]:,}")
    print(f"  Test samples  : {X_test_np.shape[0]:,}")

    # Show class distribution
    print(f"\n  Train class distribution:")
    unique, counts = np.unique(y_tr, return_counts=True)
    for cls_idx, cnt in zip(unique, counts):
        cls_name = le.inverse_transform([cls_idx])[0]
        print(f"    {cls_name:8s} : {cnt:>6d}  ({cnt/len(y_tr)*100:.2f}%)")

    n_features = X_tr.shape[1]
    n_classes  = len(le.classes_)

    return (X_tr, X_val, X_test_np,
            y_tr, y_val, y_test_np,
            le, scaler, n_features, n_classes, feature_names)


# ═══════════════════════════════════════════════
# 3. SEQUENCE WINDOWING
# ═══════════════════════════════════════════════
def create_sequences(X, y, window_size):
    """
    Group consecutive flows into sliding windows.
    Input  : X (n_samples, n_features), y (n_samples,)
    Output : X_seq (n_windows, window_size, n_features), y_seq (n_windows,)

    This gives the LSTM actual temporal context to work with,
    unlike the original code which used timestep=1 (defeating the purpose).
    """
    n_samples, n_features = X.shape
    n_windows = n_samples - window_size + 1

    if n_windows <= 0:
        # Fallback: pad to create at least one window
        X_seq = np.expand_dims(X, axis=0)
        y_seq = np.array([y[-1]])
        return X_seq, y_seq

    X_seq = np.zeros((n_windows, window_size, n_features), dtype=np.float32)
    y_seq = np.zeros(n_windows, dtype=np.int32)

    for i in range(n_windows):
        X_seq[i] = X[i : i + window_size]
        y_seq[i] = y[i + window_size - 1]   # label of last flow in window

    return X_seq, y_seq


# ═══════════════════════════════════════════════
# 4. FOCAL LOSS  (v2: per-class alpha weighting)
# ═══════════════════════════════════════════════
def focal_loss(gamma=3.0, alpha=0.25, class_weights_tensor=None):
    """
    Focal Loss with per-class weighting:
      FL(p_t) = -alpha_c * (1 - p_t)^gamma * log(p_t)

    v2 changes:
      - gamma increased 2→3 (harder focus on misclassified samples)
      - alpha_c is per-class (not uniform), weighted by inverse frequency
      - Combined with class_weight in fit() for double emphasis on R2L/U2R
    """
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        num_classes = tf.shape(y_pred)[-1]
        y_true_one_hot = tf.one_hot(y_true, depth=num_classes)
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())

        cross_entropy = -y_true_one_hot * tf.math.log(y_pred)

        # Per-class alpha weighting
        if class_weights_tensor is not None:
            alpha_weight = tf.gather(class_weights_tensor, y_true)
            alpha_weight = tf.reshape(alpha_weight, [-1, 1])
        else:
            alpha_weight = alpha

        modulating_factor = tf.pow(1 - y_pred, gamma) * y_true_one_hot
        focal = alpha_weight * modulating_factor * cross_entropy

        return tf.reduce_mean(tf.reduce_sum(focal, axis=-1))

    return focal_loss_fn


# ═══════════════════════════════════════════════
# 5. Bi-LSTM + ATTENTION MODEL  (v3)
# ═══════════════════════════════════════════════
def build_bilstm(input_shape, num_classes):
    """
    Bidirectional LSTM + Self-Attention for flow intrusion detection.

    Architecture (v3 — matches architecture diagram):
      Input(window_size, features)
        → Bi-LSTM(128, return_sequences=True)
        → BatchNorm + Dropout
        → LSTM(64, return_sequences=True)
        → SelfAttention(64)   ← NEW: learns which timesteps matter
        → Dense(128, relu)
        → Dense(64, relu)
        → Dense(num_classes, softmax)

    Inference: y = σ(W₂ · Attention(LSTM(BiLSTM(x))) + b₂)
    """
    from attention_layer import SelfAttention

    # Functional API (needed for custom attention layer)
    inp = layers.Input(shape=input_shape, name="flow_input")

    # ── Bi-LSTM: forward + backward temporal patterns ──
    x = layers.Bidirectional(
        layers.LSTM(Config.LSTM_UNITS_1, return_sequences=True,
                    kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        name="bilstm1"
    )(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(Config.DROPOUT)(x)

    # ── LSTM: deeper temporal encoding ──
    x = layers.LSTM(Config.LSTM_UNITS_2, return_sequences=True,
                    kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                    name="lstm2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(Config.DROPOUT)(x)

    # ── Self-Attention: learn which timesteps are important ──
    x = SelfAttention(units=64, name="self_attention")(x)

    # ── Classification head ──
    x = layers.Dense(Config.DENSE_UNITS, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                     name="dense1")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu", name="dense2")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="BiLSTM_Attention")
    return model  # compile happens in main() after class weights are computed


# ═══════════════════════════════════════════════
# 6. TRAINING
# ═══════════════════════════════════════════════
def compute_class_weights(y_train, n_classes, power=1.5):
    """
    Compute aggressive class weights using inverse frequency raised to a power.

    v1 used 'balanced' weights → R2L got ~1.0x (useless after SMOTE equalized classes).
    v2 uses inverse-frequency^1.5 → R2L gets ~50-100x, U2R gets ~500x+.

    The 'power' parameter controls aggressiveness:
      1.0 = standard balanced weights
      1.5 = moderate boost (default)
      2.0 = very aggressive
    """
    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)

    # Inverse frequency weights raised to power
    weights = {}
    for cls, cnt in zip(unique, counts):
        w = (total / (n_classes * cnt)) ** power
        weights[int(cls)] = float(w)

    # Normalize so min weight = 1.0
    min_w = min(weights.values())
    weights = {k: v / min_w for k, v in weights.items()}

    return weights


def train_bilstm(model, X_train, y_train, X_val, y_val, class_weights):
    """Train Bi-LSTM with early stopping, LR scheduling, and class weights."""
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    cb = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=Config.PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=Config.LR_PATIENCE,
            min_lr=1e-6, verbose=1
        ),
        callbacks.ModelCheckpoint(
            os.path.join(Config.OUTPUT_DIR, "best_bilstm_model.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    print("\n" + "=" * 60)
    print("TRAINING Bi-LSTM MODEL")
    print("=" * 60)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=Config.EPOCHS,
        batch_size=Config.BATCH_SIZE,
        callbacks=cb,
        class_weight=class_weights,
        verbose=1
    )
    return history


# ═══════════════════════════════════════════════
# 7. XGBOOST BASELINE
# ═══════════════════════════════════════════════
def train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, le):
    """Train XGBoost as a strong baseline for comparison."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("  [SKIP] XGBoost not installed. Run: pip install xgboost")
        return None

    print("\n" + "=" * 60)
    print("TRAINING XGBOOST BASELINE")
    print("=" * 60)

    xgb = XGBClassifier(
        n_estimators=Config.XGB_ESTIMATORS,
        max_depth=Config.XGB_MAX_DEPTH,
        learning_rate=Config.XGB_LR,
        objective="multi:softmax",
        num_class=len(le.classes_),
        tree_method="hist",        # fast GPU-compatible
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
        verbosity=1
    )

    t0 = time.time()
    xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=True
    )
    train_time = time.time() - t0

    y_pred = xgb.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")

    print(f"\n  XGBoost Results:")
    print(f"    Accuracy      : {acc*100:.2f}%")
    print(f"    F1 (weighted) : {f1*100:.2f}%")
    print(f"    Train time    : {train_time:.1f}s")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save
    xgb_path = os.path.join(Config.OUTPUT_DIR, "xgboost_baseline.joblib")
    joblib.dump(xgb, xgb_path)
    print(f"  Saved: {xgb_path}")

    return xgb


# ═══════════════════════════════════════════════
# 8. EVALUATION
# ═══════════════════════════════════════════════
def evaluate(model, X_test, y_test, label_encoder, history, model_name="Bi-LSTM"):
    """Comprehensive evaluation with metrics, plots, and confusion matrix."""
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    # Predict
    t0 = time.time()
    y_pred_probs = model.predict(X_test, verbose=0)
    inference_time = time.time() - t0
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Core metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1_w     = f1_score(y_test, y_pred, average="weighted")

    # Detection rate (recall for attack classes)
    normal_idx  = label_encoder.transform(["Normal"])[0]
    attack_mask = y_test != normal_idx
    det_rate = np.mean(y_pred[attack_mask] == y_test[attack_mask]) if attack_mask.sum() > 0 else 0

    # False positive rate
    normal_mask = y_test == normal_idx
    fpr = np.mean(y_pred[normal_mask] != normal_idx) if normal_mask.sum() > 0 else 0

    # Per-sample inference time
    n_test = len(y_test)
    ms_per_sample = (inference_time / n_test) * 1000

    print("\n" + "=" * 60)
    print(f"{model_name} EVALUATION RESULTS")
    print("=" * 60)
    print(classification_report(
        y_test, y_pred, target_names=label_encoder.classes_
    ))
    print(f"  Multi-class Accuracy : {accuracy*100:.2f}%")
    print(f"  F1 Score (weighted)  : {f1_w*100:.2f}%")
    print(f"  Detection Rate       : {det_rate*100:.2f}%")
    print(f"  False Positive Rate  : {fpr*100:.2f}%")
    print(f"  Inference Time       : {ms_per_sample:.3f} ms/sample")
    print("=" * 60)

    # Save metrics to JSON
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy, 4),
        "f1_weighted": round(f1_w, 4),
        "detection_rate": round(det_rate, 4),
        "false_positive_rate": round(fpr, 4),
        "ms_per_sample": round(ms_per_sample, 4),
        "total_test_samples": n_test,
    }
    with open(os.path.join(Config.OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Training curves ──
    if history is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(history.history["accuracy"],     label="Train", linewidth=2)
        axes[0].plot(history.history["val_accuracy"],  label="Validation", linewidth=2)
        axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(history.history["loss"],     label="Train", linewidth=2)
        axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2)
        axes[1].set_title("Model Loss (Focal Loss)", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        curves_path = os.path.join(Config.OUTPUT_DIR, "training_curves.png")
        plt.savefig(curves_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {curves_path}")

    # ── Confusion matrix ──
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdYlBu_r",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        linewidths=0.5, linecolor="gray"
    )
    plt.title(f"Confusion Matrix — {model_name} Flow IDS", fontsize=14, fontweight="bold")
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    cm_path = os.path.join(Config.OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {cm_path}")

    # ── Per-class bar chart ──
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
    classes = label_encoder.classes_
    f1_scores = [report[c]["f1-score"] for c in classes]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(classes, f1_scores, color=sns.color_palette("viridis", len(classes)), edgecolor="black")
    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{score:.3f}", ha="center", fontsize=11, fontweight="bold")
    plt.title(f"Per-Class F1 Score — {model_name}", fontsize=14, fontweight="bold")
    plt.ylabel("F1 Score")
    plt.ylim(0, 1.15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    f1_path = os.path.join(Config.OUTPUT_DIR, "per_class_f1.png")
    plt.savefig(f1_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {f1_path}")

    return metrics


# ═══════════════════════════════════════════════
# 9. REAL-TIME INFERENCE HELPER
# ═══════════════════════════════════════════════
class FlowPredictor:
    """
    Stateful predictor that buffers flows and runs inference
    when a full window is collected.
    Target: <150ms per prediction.
    """

    def __init__(self, model, scaler, label_encoder, window_size):
        self.model = model
        self.scaler = scaler
        self.le = label_encoder
        self.window_size = window_size
        self.buffer = []

    def add_flow(self, raw_features: np.ndarray):
        """Add a flow and return prediction if window is full."""
        scaled = self.scaler.transform(raw_features.reshape(1, -1))
        self.buffer.append(scaled.flatten())

        if len(self.buffer) >= self.window_size:
            return self._predict()
        return None

    def _predict(self):
        window = np.array(self.buffer[-self.window_size:])
        x = window.reshape(1, self.window_size, -1)

        t0 = time.perf_counter()
        probs = self.model.predict(x, verbose=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        class_idx  = np.argmax(probs)
        confidence = float(probs[0][class_idx])
        label      = self.le.inverse_transform([class_idx])[0]

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "inference_ms": round(elapsed_ms, 2),
            "all_probs": {
                self.le.inverse_transform([i])[0]: round(float(probs[0][i]), 4)
                for i in range(len(self.le.classes_))
            }
        }

    def reset(self):
        self.buffer = []


# ═══════════════════════════════════════════════
# 10. MAIN ENTRYPOINT
# ═══════════════════════════════════════════════
def main():
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    # ── Load data ──
    train_df, test_df = load_nsl_kdd()

    # ── Preprocess (NO SMOTE) ──
    (X_tr, X_val, X_test,
     y_tr, y_val, y_test,
     le, scaler, n_features, n_classes, feature_names) = preprocess(train_df, test_df)

    # ── Save preprocessing artifacts ──
    joblib.dump(scaler, os.path.join(Config.OUTPUT_DIR, "scaler.joblib"))
    joblib.dump(le,     os.path.join(Config.OUTPUT_DIR, "label_encoder.joblib"))

    # ────────────────────────────────────────
    # XGBOOST BASELINE  (flat features, no windowing)
    # ────────────────────────────────────────
    xgb_model = train_xgboost(X_tr, y_tr, X_val, y_val, X_test, y_test, le)

    # ────────────────────────────────────────
    # Bi-LSTM  (windowed sequences)
    # ────────────────────────────────────────
    print("\n  Creating flow sequences (window_size={})...".format(Config.WINDOW_SIZE))
    X_tr_seq,  y_tr_seq  = create_sequences(X_tr,   y_tr,   Config.WINDOW_SIZE)
    X_val_seq, y_val_seq = create_sequences(X_val,  y_val,  Config.WINDOW_SIZE)
    X_te_seq,  y_te_seq  = create_sequences(X_test, y_test, Config.WINDOW_SIZE)

    print(f"  Train sequences : {X_tr_seq.shape}")
    print(f"  Val   sequences : {X_val_seq.shape}")
    print(f"  Test  sequences : {X_te_seq.shape}")

    # ── Compute aggressive class weights ──
    class_weights = compute_class_weights(y_tr_seq, n_classes, power=1.0)
    print(f"\n  Class weights (inverse-freq^1.5):")
    for cls_idx, w in sorted(class_weights.items()):
        cls_name = le.inverse_transform([cls_idx])[0]
        print(f"    {cls_name:8s} : {w:.2f}x")

    # ── Build model with per-class focal alpha ──
    # Create per-class weight tensor for focal loss
    weight_values = [class_weights.get(i, 1.0) for i in range(n_classes)]
    class_weights_tensor = tf.constant(weight_values, dtype=tf.float32)
    # Normalize for focal alpha
    class_weights_tensor = class_weights_tensor / tf.reduce_sum(class_weights_tensor)

    model = build_bilstm(
        input_shape=(Config.WINDOW_SIZE, n_features),
        num_classes=n_classes
    )

    # Compile with per-class focal loss
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
        loss=focal_loss(
            gamma=Config.FOCAL_GAMMA,
            class_weights_tensor=class_weights_tensor
        ),
        metrics=["accuracy"]
    )
    model.summary()

    # Train with class weights applied at sample level too
    history = train_bilstm(model, X_tr_seq, y_tr_seq, X_val_seq, y_val_seq, class_weights)

    # Evaluate
    metrics = evaluate(model, X_te_seq, y_te_seq, le, history, model_name="Bi-LSTM")

    # ── Save final model ──
    model_path = os.path.join(Config.OUTPUT_DIR, "bilstm_flow_ids_final.keras")
    model.save(model_path)
    print(f"\n  Model saved: {model_path}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE (v2)")
    print("=" * 60)
    print(f"  Accuracy       : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted)  : {metrics['f1_weighted']*100:.2f}%")
    print(f"  Detection Rate : {metrics['detection_rate']*100:.2f}%")
    print(f"  FPR            : {metrics['false_positive_rate']*100:.2f}%")
    print(f"\n  Output dir     : {Config.OUTPUT_DIR}")
    print(f"  Files saved    :")
    for f in os.listdir(Config.OUTPUT_DIR):
        print(f"    - {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
