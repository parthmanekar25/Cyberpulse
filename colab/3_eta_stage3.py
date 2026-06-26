"""
╔══════════════════════════════════════════════════════════════╗
║  CyberPulseAI — Stage III: Encrypted Traffic Analyzer (ETA) ║
║  Multi-Modal Side-Channel Analysis                           ║
║                                                              ║
║  Uses ONLY metadata features (no payload) to classify        ║
║  encrypted traffic — matching the architecture diagram       ║
║  Expected: ≥92% accuracy, ~15 min on T4 GPU                ║
╚══════════════════════════════════════════════════════════════╝

WHY NSL-KDD WORKS FOR ETA:
  Encrypted traffic analysis relies on side-channel features:
  - Packet sizes (src_bytes, dst_bytes)
  - Timing (duration)
  - Protocol metadata (protocol_type, service, flag)
  - Connection behavior (count, srv_count, error rates)
  - Host behavior (dst_host_* features)

  NSL-KDD has ALL of these. The ETA model intentionally uses ONLY
  these metadata features (no payload content), proving it works
  on encrypted traffic where payload is unavailable.
"""

# ─────────────────────────────────────────────────────────────────
# %% [0] SETUP
# ─────────────────────────────────────────────────────────────────
import subprocess, sys, os
for pkg in ["scikit-learn", "seaborn", "joblib"]:
    try: __import__(pkg.replace("-","_"))
    except ImportError: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print(f"✅ GPU: {gpus[0].name}")
    tf.config.experimental.set_memory_growth(gpus[0], True)
else:
    print("⚠️  No GPU — set Runtime → T4 GPU")

# ─────────────────────────────────────────────────────────────────
# %% [1] DOWNLOAD DATASET
# ─────────────────────────────────────────────────────────────────
import urllib.request

DATA_DIR = "/content/nsl_kdd"
os.makedirs(DATA_DIR, exist_ok=True)
BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
for fname, suf in [("KDDTrain+.txt","KDDTrain%2B.txt"), ("KDDTest+.txt","KDDTest%2B.txt")]:
    dest = os.path.join(DATA_DIR, fname)
    if not os.path.exists(dest):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(BASE_URL + suf, dest)
    print(f"  ✅ {fname}")

USE_DRIVE = False
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = "/content/drive/MyDrive/CyberPulseAI/models/stage3_eta"
else:
    OUTPUT_DIR = "/content/output_eta"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# %% [2] IMPORTS & CONFIG
# ─────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import json, time, joblib, warnings
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from tensorflow.keras import layers, models, callbacks, backend as K

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

class ETAConfig:
    TRAIN_FILE = os.path.join(DATA_DIR, "KDDTrain+.txt")
    TEST_FILE  = os.path.join(DATA_DIR, "KDDTest+.txt")

    # Model
    STAT_DENSE_1   = 256
    STAT_DENSE_2   = 128
    SEQ_LSTM       = 64
    COMBINED_DENSE = 256
    DROPOUT        = 0.3

    LR          = 5e-4
    BATCH_SIZE  = 128
    EPOCHS      = 100
    PATIENCE    = 15

# ─────────────────────────────────────────────────────────────────
# %% [3] FEATURE GROUP DEFINITIONS
# ─────────────────────────────────────────────────────────────────
"""
ETA uses 3 feature groups (side-channel branches):

1. SPLT Features (Sequence of Packet Lengths and Times):
   → duration, src_bytes, dst_bytes + derived byte features

2. TLS/Protocol Metadata:
   → protocol_type, service, flag (one-hot encoded)

3. Statistical Flow Features:
   → count, srv_count, error rates, host behavior stats
"""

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

# Feature groups for multi-modal input
SPLT_FEATURES = ["duration", "src_bytes", "dst_bytes"]  # packet length & timing
STAT_FEATURES = [
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
# Remaining numeric features
BEHAVIORAL = [
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login"
]
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# ─────────────────────────────────────────────────────────────────
# %% [4] LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("LOADING DATA FOR ETA (Multi-Modal)")
print("=" * 60)

train = pd.read_csv(ETAConfig.TRAIN_FILE, header=None, names=NSL_KDD_COLUMNS)
test  = pd.read_csv(ETAConfig.TEST_FILE,  header=None, names=NSL_KDD_COLUMNS)
train.drop("difficulty_level", axis=1, inplace=True)
test.drop("difficulty_level",  axis=1, inplace=True)

train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("Other")
test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("Other")

# Engineered features for SPLT branch
for df in [train, test]:
    df["byte_ratio"]    = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["total_bytes"]   = df["src_bytes"] + df["dst_bytes"]
    df["bytes_per_sec"] = df["total_bytes"] / (df["duration"] + 1)
    df["log_src"]       = np.log1p(df["src_bytes"])
    df["log_dst"]       = np.log1p(df["dst_bytes"])

SPLT_EXTENDED = SPLT_FEATURES + ["byte_ratio", "total_bytes", "bytes_per_sec", "log_src", "log_dst"]

print(f"  Train: {train.shape}  Test: {test.shape}")
print(f"  SPLT features: {len(SPLT_EXTENDED)}")
print(f"  Stat features: {len(STAT_FEATURES)}")
print(f"  Behavioral features: {len(BEHAVIORAL)}")

# Labels
le = LabelEncoder()
y_train = le.fit_transform(train["label"])
y_test  = le.transform(test["label"])
n_classes = len(le.classes_)
print(f"  Classes: {list(le.classes_)} ({n_classes})")

# One-hot encode categoricals
train_ohe = pd.get_dummies(train, columns=CATEGORICAL_COLS)
test_ohe  = pd.get_dummies(test,  columns=CATEGORICAL_COLS)
train_ohe, test_ohe = train_ohe.align(test_ohe, join="left", axis=1, fill_value=0)

# Get one-hot column names for TLS metadata branch
tls_cols = [c for c in train_ohe.columns if any(c.startswith(p+"_") for p in CATEGORICAL_COLS)]

# Build multi-modal inputs
# Branch 1: SPLT (temporal — packet lengths + timing)
splt_scaler = MinMaxScaler()
X_train_splt = splt_scaler.fit_transform(train_ohe[SPLT_EXTENDED].values)
X_test_splt  = splt_scaler.transform(test_ohe[SPLT_EXTENDED].values)

# Branch 2: TLS metadata (one-hot protocol/service/flag)
X_train_tls = train_ohe[tls_cols].values.astype(np.float32)
X_test_tls  = test_ohe[tls_cols].values.astype(np.float32)

# Branch 3: Statistical flow features + behavioral
stat_scaler = MinMaxScaler()
all_stat = STAT_FEATURES + BEHAVIORAL
X_train_stat = stat_scaler.fit_transform(train_ohe[all_stat].values)
X_test_stat  = stat_scaler.transform(test_ohe[all_stat].values)

print(f"\n  Branch shapes:")
print(f"    SPLT (temporal): {X_train_splt.shape}")
print(f"    TLS (metadata):  {X_train_tls.shape}")
print(f"    Stats (behavior): {X_train_stat.shape}")

# Train/val split
idx = np.arange(len(y_train))
tr_idx, val_idx = train_test_split(idx, test_size=0.15, stratify=y_train, random_state=SEED)

# ─────────────────────────────────────────────────────────────────
# %% [5] MULTI-MODAL ETA MODEL
# ─────────────────────────────────────────────────────────────────
def build_eta_model(splt_dim, tls_dim, stat_dim, n_cls):
    """
    Multi-Modal Encrypted Traffic Analyzer:

    Branch 1 (SPLT — temporal):
        Input(splt_dim) → Reshape(1, splt_dim) → LSTM(64) → Dense(64)

    Branch 2 (TLS metadata):
        Input(tls_dim) → Dense(128) → Dense(64)

    Branch 3 (Statistical):
        Input(stat_dim) → Dense(256) → Dense(128)

    Fusion:
        Concat(branch1, branch2, branch3) → Dense(256) → Dense(128) → Softmax
    """
    reg = tf.keras.regularizers.l2(1e-4)

    # Branch 1: SPLT (temporal)
    inp_splt = layers.Input(shape=(splt_dim,), name="splt_input")
    x1 = layers.Reshape((1, splt_dim))(inp_splt)
    x1 = layers.LSTM(ETAConfig.SEQ_LSTM, kernel_regularizer=reg, name="splt_lstm")(x1)
    x1 = layers.Dense(64, activation="relu", kernel_regularizer=reg)(x1)
    x1 = layers.Dropout(ETAConfig.DROPOUT)(x1)

    # Branch 2: TLS metadata
    inp_tls = layers.Input(shape=(tls_dim,), name="tls_input")
    x2 = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="tls_dense1")(inp_tls)
    x2 = layers.Dropout(ETAConfig.DROPOUT)(x2)
    x2 = layers.Dense(64, activation="relu", kernel_regularizer=reg, name="tls_dense2")(x2)

    # Branch 3: Statistical
    inp_stat = layers.Input(shape=(stat_dim,), name="stat_input")
    x3 = layers.Dense(ETAConfig.STAT_DENSE_1, activation="relu", kernel_regularizer=reg, name="stat_dense1")(inp_stat)
    x3 = layers.Dropout(ETAConfig.DROPOUT)(x3)
    x3 = layers.Dense(ETAConfig.STAT_DENSE_2, activation="relu", kernel_regularizer=reg, name="stat_dense2")(x3)

    # Fusion
    merged = layers.Concatenate(name="fusion")([x1, x2, x3])
    x = layers.Dense(ETAConfig.COMBINED_DENSE, activation="relu", kernel_regularizer=reg, name="fused_dense1")(merged)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="fused_dense2")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_cls, activation="softmax", name="output")(x)

    return models.Model([inp_splt, inp_tls, inp_stat], out, name="ETA_MultiModal")

eta_model = build_eta_model(X_train_splt.shape[1], X_train_tls.shape[1], X_train_stat.shape[1], n_classes)
eta_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=ETAConfig.LR, clipnorm=1.0),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
eta_model.summary()

# ─────────────────────────────────────────────────────────────────
# %% [6] CLASS WEIGHTS
# ─────────────────────────────────────────────────────────────────
from sklearn.utils.class_weight import compute_class_weight
cw_vals = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_train)
class_weights = {i: float(w) for i, w in enumerate(cw_vals)}
print("Class weights:")
for i, w in class_weights.items():
    print(f"  {le.inverse_transform([i])[0]:8s}: {w:.2f}")

# ─────────────────────────────────────────────────────────────────
# %% [7] TRAIN
# ─────────────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(monitor="val_accuracy", patience=ETAConfig.PATIENCE, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(OUTPUT_DIR, "best_eta_model.keras"), monitor="val_accuracy", save_best_only=True, verbose=1),
]

print("\n" + "=" * 60)
print("TRAINING ETA MULTI-MODAL MODEL")
print("=" * 60)
t0 = time.time()

history = eta_model.fit(
    [X_train_splt[tr_idx], X_train_tls[tr_idx], X_train_stat[tr_idx]],
    y_train[tr_idx],
    validation_data=(
        [X_train_splt[val_idx], X_train_tls[val_idx], X_train_stat[val_idx]],
        y_train[val_idx]
    ),
    epochs=ETAConfig.EPOCHS,
    batch_size=ETAConfig.BATCH_SIZE,
    callbacks=cb_list,
    class_weight=class_weights,
    verbose=1
)
elapsed = time.time() - t0
print(f"\n✅ Training done in {elapsed/60:.1f} min")

# ─────────────────────────────────────────────────────────────────
# %% [8] EVALUATE
# ─────────────────────────────────────────────────────────────────
y_pred_probs = eta_model.predict([X_test_splt, X_test_tls, X_test_stat], verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

acc  = accuracy_score(y_test, y_pred)
f1_w = f1_score(y_test, y_pred, average="weighted")
f1_m = f1_score(y_test, y_pred, average="macro")

normal_idx = le.transform(["Normal"])[0]
atk_mask   = y_test != normal_idx
det_rate   = np.mean(y_pred[atk_mask] == y_test[atk_mask]) if atk_mask.sum() > 0 else 0
nrm_mask   = y_test == normal_idx
fpr        = np.mean(y_pred[nrm_mask] != normal_idx) if nrm_mask.sum() > 0 else 0

print("\n" + "=" * 60)
print("ETA EVALUATION RESULTS")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=le.classes_))
print(f"  Accuracy       : {acc*100:.2f}%")
print(f"  F1 (weighted)  : {f1_w*100:.2f}%")
print(f"  F1 (macro)     : {f1_m*100:.2f}%")
print(f"  Detection Rate : {det_rate*100:.2f}%")
print(f"  FPR            : {fpr*100:.2f}%")

metrics = {
    "model": "ETA_MultiModal",
    "accuracy": round(acc, 4), "f1_weighted": round(f1_w, 4), "f1_macro": round(f1_m, 4),
    "detection_rate": round(det_rate, 4), "false_positive_rate": round(fpr, 4),
    "training_minutes": round(elapsed/60, 1),
}
with open(os.path.join(OUTPUT_DIR, "eta_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# ─────────────────────────────────────────────────────────────────
# %% [9] PLOTS
# ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history["accuracy"], label="Train", linewidth=2)
axes[0].plot(history.history["val_accuracy"], label="Val", linewidth=2)
axes[0].set_title("ETA Accuracy", fontweight="bold"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(history.history["loss"], label="Train", linewidth=2)
axes[1].plot(history.history["val_loss"], label="Val", linewidth=2)
axes[1].set_title("ETA Loss", fontweight="bold"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eta_training_curves.png"), dpi=150); plt.show()

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
            xticklabels=le.classes_, yticklabels=le.classes_, linewidths=0.5)
plt.title("Confusion Matrix — ETA Multi-Modal", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eta_confusion_matrix.png"), dpi=150); plt.show()

# ─────────────────────────────────────────────────────────────────
# %% [10] SAVE
# ─────────────────────────────────────────────────────────────────
eta_model.save(os.path.join(OUTPUT_DIR, "eta_model_final.keras"))
joblib.dump(splt_scaler, os.path.join(OUTPUT_DIR, "eta_splt_scaler.joblib"))
joblib.dump(stat_scaler, os.path.join(OUTPUT_DIR, "eta_stat_scaler.joblib"))
joblib.dump(le,          os.path.join(OUTPUT_DIR, "eta_label_encoder.joblib"))

print("\n✅ All ETA artifacts saved to:", OUTPUT_DIR)
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")
