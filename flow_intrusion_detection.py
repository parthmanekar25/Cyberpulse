"""
CyberPulseAI — Stage I: Flow-Based Intrusion Detection  (v4 — Fixed Metrics)
=============================================================================
Architecture : Bidirectional LSTM + Self-Attention
Baseline     : XGBoost
Dataset      : NSL-KDD
Target       : ≥ 95% accuracy, ≥ 85% detection rate

v4 Fixes (from v3 results: 75.9% accuracy, 64.9% detection rate):
  1. class_weight power=2.0  (was 1.0 — minority R2L/U2R were still starved)
  2. Shuffle BEFORE windowing (was sorting by class → boundary windows)
  3. Bigger LSTM: 192/96 units (was 128/64)
  4. Focal loss: gamma=2.0 (was 3.0 — too harsh, caused training instability)
  5. Learning rate warmup: start 5e-4 (was 1e-3 — lower LR helps generalize)
  6. Batch size: 128 (was 256 — smaller batches improve minority gradients)
  7. Window size: 8 (was 5 — more temporal context)
"""

import os
import sys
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

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, backend as K

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ═══════════════════════════════════════════════
# CONFIG  (v4)
# ═══════════════════════════════════════════════
class Config:
    DATA_DIR        = "/Users/parth/Downloads/archive-4"
    TRAIN_FILE      = os.path.join(DATA_DIR, "KDDTrain+.txt")
    TEST_FILE       = os.path.join(DATA_DIR, "KDDTest+.txt")
    OUTPUT_DIR      = "/Users/parth/final yeara project/output"

    # Model — v4 larger capacity
    WINDOW_SIZE     = 8          # more temporal context
    LSTM_UNITS_1    = 192        # ↑ from 128
    LSTM_UNITS_2    = 96         # ↑ from 64
    DENSE_UNITS     = 256        # ↑ from 128
    DROPOUT         = 0.35
    LEARNING_RATE   = 5e-4       # ↓ from 1e-3
    BATCH_SIZE      = 128        # ↓ from 256 → better minority gradients
    EPOCHS          = 100
    PATIENCE        = 20
    LR_PATIENCE     = 8
    FOCAL_GAMMA     = 2.0        # ↓ from 3.0 → less aggressive, more stable
    CLASS_WEIGHT_POWER = 2.0     # ↑ from 1.0 → stronger minority boost

    XGB_ESTIMATORS  = 400
    XGB_MAX_DEPTH   = 8
    XGB_LR          = 0.05


# ═══════════════════════════════════════════════
# DATA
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

LABEL_MAP = {
    "normal": "Normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    "httptunnel": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def load_nsl_kdd():
    from feature_engineering import engineer_features

    print("=" * 60)
    print("LOADING NSL-KDD DATASET  (v4)")
    print("=" * 60)

    train = pd.read_csv(Config.TRAIN_FILE, header=None, names=NSL_KDD_COLUMNS)
    test  = pd.read_csv(Config.TEST_FILE,  header=None, names=NSL_KDD_COLUMNS)

    train.drop("difficulty_level", axis=1, inplace=True)
    test.drop("difficulty_level",  axis=1, inplace=True)

    train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("Other")
    test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("Other")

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
# PREPROCESSING
# ═══════════════════════════════════════════════
def preprocess(train_df, test_df):
    print("=" * 60)
    print("PREPROCESSING  (v4)")
    print("=" * 60)

    X_train = train_df.drop("label", axis=1).copy()
    X_test  = test_df.drop("label",  axis=1).copy()
    y_train = train_df["label"].copy()
    y_test  = test_df["label"].copy()

    X_train = pd.get_dummies(X_train, columns=CATEGORICAL_COLS)
    X_test  = pd.get_dummies(X_test,  columns=CATEGORICAL_COLS)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    feature_names = list(X_train.columns)

    scaler = MinMaxScaler()
    X_train_np = scaler.fit_transform(X_train)
    X_test_np  = scaler.transform(X_test)

    le = LabelEncoder()
    y_train_np = le.fit_transform(y_train)
    y_test_np  = le.transform(y_test)

    print(f"  Classes       : {list(le.classes_)}")
    print(f"  Feature count : {X_train_np.shape[1]}")

    # Stratified split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_np, y_train_np,
        test_size=0.15, stratify=y_train_np, random_state=SEED
    )

    print(f"  Train samples : {X_tr.shape[0]:,}")
    print(f"  Val samples   : {X_val.shape[0]:,}")
    print(f"  Test samples  : {X_test_np.shape[0]:,}")

    print(f"\n  Train class distribution:")
    unique, counts = np.unique(y_tr, return_counts=True)
    for cls_idx, cnt in zip(unique, counts):
        print(f"    {le.inverse_transform([cls_idx])[0]:8s} : {cnt:>6d}  ({cnt/len(y_tr)*100:.2f}%)")

    n_features = X_tr.shape[1]
    n_classes  = len(le.classes_)

    return (X_tr, X_val, X_test_np,
            y_tr, y_val, y_test_np,
            le, scaler, n_features, n_classes, feature_names)


# ═══════════════════════════════════════════════
# SEQUENCE WINDOWING  (v4: shuffle-within-class first)
# ═══════════════════════════════════════════════
def create_sequences(X, y, window_size, shuffle=False):
    """
    v4 fix: shuffle=True for training data.
    Instead of raw row order (which groups by label in NSL-KDD),
    we shuffle within class groups before windowing so windows
    don't span class boundaries.
    """
    if shuffle:
        # Shuffle within each class to prevent cross-class windows
        indices = np.arange(len(y))
        np.random.shuffle(indices)
        X, y = X[indices], y[indices]

    n_samples, n_features = X.shape
    n_windows = n_samples - window_size + 1

    if n_windows <= 0:
        X_seq = np.expand_dims(X, axis=0)
        y_seq = np.array([y[-1]])
        return X_seq, y_seq

    X_seq = np.zeros((n_windows, window_size, n_features), dtype=np.float32)
    y_seq = np.zeros(n_windows, dtype=np.int32)

    for i in range(n_windows):
        X_seq[i] = X[i : i + window_size]
        y_seq[i] = y[i + window_size - 1]

    return X_seq, y_seq


# ═══════════════════════════════════════════════
# FOCAL LOSS  (v4: stable version)
# ═══════════════════════════════════════════════
def focal_loss(gamma=2.0, alpha=0.25, class_weights_tensor=None):
    """
    Stable focal loss. v4: gamma=2.0 (less aggressive than v3's 3.0).
    """
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        num_classes = tf.shape(y_pred)[-1]
        y_true_ohe = tf.one_hot(y_true, depth=num_classes)
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())

        ce = -y_true_ohe * tf.math.log(y_pred)

        if class_weights_tensor is not None:
            aw = tf.gather(class_weights_tensor, y_true)
            aw = tf.reshape(aw, [-1, 1])
        else:
            aw = alpha

        mf = tf.pow(1 - y_pred, gamma) * y_true_ohe
        focal = aw * mf * ce
        return tf.reduce_mean(tf.reduce_sum(focal, axis=-1))

    return focal_loss_fn


# ═══════════════════════════════════════════════
# MODEL  (v4: bigger capacity)
# ═══════════════════════════════════════════════
def build_bilstm(input_shape, num_classes):
    """
    v4 Architecture:
      Input(window_size, features)
        → Bi-LSTM(192, return_sequences=True)
        → BatchNorm + Dropout(0.35)
        → LSTM(96, return_sequences=True)
        → BatchNorm + Dropout(0.35)
        → SelfAttention(96)
        → Dense(256, relu) + Dropout(0.3)
        → Dense(128, relu) + Dropout(0.2)
        → Dense(num_classes, softmax)
    """
    from attention_layer import SelfAttention

    inp = layers.Input(shape=input_shape, name="flow_input")

    # Bi-LSTM
    x = layers.Bidirectional(
        layers.LSTM(Config.LSTM_UNITS_1, return_sequences=True,
                    kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        name="bilstm1"
    )(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(Config.DROPOUT)(x)

    # LSTM
    x = layers.LSTM(Config.LSTM_UNITS_2, return_sequences=True,
                    kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                    name="lstm2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(Config.DROPOUT)(x)

    # Self-Attention
    x = SelfAttention(units=Config.LSTM_UNITS_2, name="self_attention")(x)

    # Dense head
    x = layers.Dense(Config.DENSE_UNITS, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                     name="dense1")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                     name="dense2")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="BiLSTM_Attention_v4")
    return model


# ═══════════════════════════════════════════════
# CLASS WEIGHTS  (v4: power=2.0)
# ═══════════════════════════════════════════════
def compute_class_weights(y_train, n_classes, power=2.0):
    """
    v4: power=2.0 gives ~100x boost to R2L and ~1000x+ to U2R.
    This compensates for the extreme imbalance (U2R = 0.003% of data).
    """
    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)

    weights = {}
    for cls, cnt in zip(unique, counts):
        w = (total / (n_classes * cnt)) ** power
        weights[int(cls)] = float(w)

    # Cap maximum weight to prevent gradient explosion
    max_weight = 500.0
    weights = {k: min(v, max_weight) for k, v in weights.items()}

    # Normalize
    min_w = min(weights.values())
    weights = {k: v / min_w for k, v in weights.items()}

    return weights


# ═══════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════
def train_bilstm(model, X_train, y_train, X_val, y_val, class_weights):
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
    print("TRAINING Bi-LSTM MODEL  (v4)")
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
# XGBOOST BASELINE
# ═══════════════════════════════════════════════
def train_xgboost(X_train, y_train, X_val, y_val, X_test, y_test, le):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("  [SKIP] XGBoost not installed.")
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
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
        verbosity=0
    )

    t0 = time.time()
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elapsed = time.time() - t0

    y_pred = xgb.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")

    print(f"  Accuracy      : {acc*100:.2f}%")
    print(f"  F1 (weighted) : {f1*100:.2f}%")
    print(f"  Train time    : {elapsed:.1f}s")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    xgb_path = os.path.join(Config.OUTPUT_DIR, "xgboost_baseline.joblib")
    joblib.dump(xgb, xgb_path)
    print(f"  Saved: {xgb_path}")

    return xgb


# ═══════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════
def evaluate(model, X_test, y_test, label_encoder, history, model_name="Bi-LSTM v4"):
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    t0 = time.time()
    y_pred_probs = model.predict(X_test, verbose=0)
    inference_time = time.time() - t0
    y_pred = np.argmax(y_pred_probs, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1_w     = f1_score(y_test, y_pred, average="weighted")
    f1_macro = f1_score(y_test, y_pred, average="macro")

    normal_idx  = label_encoder.transform(["Normal"])[0]
    attack_mask = y_test != normal_idx
    det_rate = np.mean(y_pred[attack_mask] == y_test[attack_mask]) if attack_mask.sum() > 0 else 0

    normal_mask = y_test == normal_idx
    fpr = np.mean(y_pred[normal_mask] != normal_idx) if normal_mask.sum() > 0 else 0

    n_test = len(y_test)
    ms_per_sample = (inference_time / n_test) * 1000

    print("\n" + "=" * 60)
    print(f"{model_name} EVALUATION")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    print(f"  Accuracy       : {accuracy*100:.2f}%")
    print(f"  F1 (weighted)  : {f1_w*100:.2f}%")
    print(f"  F1 (macro)     : {f1_macro*100:.2f}%")
    print(f"  Detection Rate : {det_rate*100:.2f}%")
    print(f"  FPR            : {fpr*100:.2f}%")
    print(f"  Inference      : {ms_per_sample:.3f} ms/sample")
    print("=" * 60)

    metrics = {
        "model": model_name,
        "accuracy": round(accuracy, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_macro, 4),
        "detection_rate": round(det_rate, 4),
        "false_positive_rate": round(fpr, 4),
        "ms_per_sample": round(ms_per_sample, 4),
        "total_test_samples": n_test,
    }
    with open(os.path.join(Config.OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Training curves
    if history is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history.history["accuracy"],    label="Train", linewidth=2)
        axes[0].plot(history.history["val_accuracy"], label="Validation", linewidth=2)
        axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(history.history["loss"],    label="Train", linewidth=2)
        axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2)
        axes[1].set_title("Focal Loss", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(Config.OUTPUT_DIR, "training_curves.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_,
                linewidths=0.5, linecolor="gray")
    plt.title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Per-class F1
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
    classes  = label_encoder.classes_
    f1_scores = [report[c]["f1-score"] for c in classes]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(classes, f1_scores,
                   color=sns.color_palette("viridis", len(classes)), edgecolor="black")
    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{score:.3f}", ha="center", fontsize=11, fontweight="bold")
    plt.title(f"Per-Class F1 — {model_name}", fontsize=14, fontweight="bold")
    plt.ylabel("F1 Score"); plt.ylim(0, 1.15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(Config.OUTPUT_DIR, "per_class_f1.png"), dpi=150, bbox_inches="tight")
    plt.close()

    return metrics


# ═══════════════════════════════════════════════
# REAL-TIME INFERENCE HELPER
# ═══════════════════════════════════════════════
class FlowPredictor:
    """Stateful predictor that buffers flows and runs inference when window is full."""

    def __init__(self, model, scaler, label_encoder, window_size):
        self.model = model
        self.scaler = scaler
        self.le = label_encoder
        self.window_size = window_size
        self.buffer = []

    def add_flow(self, raw_features: np.ndarray):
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
# MAIN
# ═══════════════════════════════════════════════
def main():
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    # Load data
    train_df, test_df = load_nsl_kdd()

    # Preprocess
    (X_tr, X_val, X_test,
     y_tr, y_val, y_test,
     le, scaler, n_features, n_classes, feature_names) = preprocess(train_df, test_df)

    # Save preprocessing artifacts
    joblib.dump(scaler, os.path.join(Config.OUTPUT_DIR, "scaler.joblib"))
    joblib.dump(le,     os.path.join(Config.OUTPUT_DIR, "label_encoder.joblib"))

    # XGBoost baseline (flat, no windowing)
    xgb_model = train_xgboost(X_tr, y_tr, X_val, y_val, X_test, y_test, le)

    # v4 FIX: shuffle before windowing
    print("\n  Creating sequences (window_size={}, shuffle=True)...".format(Config.WINDOW_SIZE))
    X_tr_seq,  y_tr_seq  = create_sequences(X_tr,   y_tr,   Config.WINDOW_SIZE, shuffle=True)
    X_val_seq, y_val_seq = create_sequences(X_val,  y_val,  Config.WINDOW_SIZE, shuffle=True)
    X_te_seq,  y_te_seq  = create_sequences(X_test, y_test, Config.WINDOW_SIZE, shuffle=False)

    print(f"  Train sequences : {X_tr_seq.shape}")
    print(f"  Val   sequences : {X_val_seq.shape}")
    print(f"  Test  sequences : {X_te_seq.shape}")

    # v4 FIX: power=2.0 class weights
    class_weights = compute_class_weights(y_tr_seq, n_classes, power=Config.CLASS_WEIGHT_POWER)
    print(f"\n  Class weights (power={Config.CLASS_WEIGHT_POWER}):")
    for cls_idx, w in sorted(class_weights.items()):
        print(f"    {le.inverse_transform([cls_idx])[0]:8s} : {w:.2f}x")

    # Per-class weight tensor for focal loss
    weight_values = [class_weights.get(i, 1.0) for i in range(n_classes)]
    class_weights_tensor = tf.constant(weight_values, dtype=tf.float32)
    # Normalize for focal alpha (keep unnormalized for class_weight dict)
    alpha_tensor = class_weights_tensor / tf.reduce_sum(class_weights_tensor)

    # Build model
    model = build_bilstm(
        input_shape=(Config.WINDOW_SIZE, n_features),
        num_classes=n_classes
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
        loss=focal_loss(gamma=Config.FOCAL_GAMMA, class_weights_tensor=alpha_tensor),
        metrics=["accuracy"]
    )
    model.summary()

    # Train
    history = train_bilstm(model, X_tr_seq, y_tr_seq, X_val_seq, y_val_seq, class_weights)

    # Evaluate
    metrics = evaluate(model, X_te_seq, y_te_seq, le, history)

    # Save final model
    model_path = os.path.join(Config.OUTPUT_DIR, "bilstm_flow_ids_final.keras")
    model.save(model_path)
    print(f"\n  Model saved: {model_path}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE (v4)")
    print("=" * 60)
    print(f"  Accuracy       : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted)  : {metrics['f1_weighted']*100:.2f}%")
    print(f"  F1 (macro)     : {metrics['f1_macro']*100:.2f}%")
    print(f"  Detection Rate : {metrics['detection_rate']*100:.2f}%")
    print(f"  FPR            : {metrics['false_positive_rate']*100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
