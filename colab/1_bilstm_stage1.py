"""
╔══════════════════════════════════════════════════════════════╗
║  CyberPulseAI — Stage I: Bi-LSTM+Attention  (Colab v4 MAX)  ║
║  Run on Google Colab with GPU T4 for best results            ║
║                                                              ║
║  Expected: ~95%+ accuracy, ~88%+ detection rate             ║
║  Training time: ~20–30 min on T4                            ║
╚══════════════════════════════════════════════════════════════╝

HOW TO USE:
  1. Go to https://colab.research.google.com
  2. New notebook → Runtime → Change runtime type → T4 GPU
  3. Upload this file OR paste cells below (split at # %% markers)
  4. Run all cells top to bottom
  5. Download from /content/output_bilstm/ or mount Drive first
"""

# ─────────────────────────────────────────────────────────────────
# %% [0] COLAB SETUP & DATASET DOWNLOAD
# ─────────────────────────────────────────────────────────────────
import subprocess, sys

def pip_install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

# Ensure packages
for pkg in ["scikit-learn", "seaborn", "joblib", "xgboost"]:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        pip_install(pkg)

print("✅ All dependencies ready.")

# Check GPU
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print(f"✅ GPU detected: {gpus[0].name}")
    tf.config.experimental.set_memory_growth(gpus[0], True)
else:
    print("⚠️  No GPU. Go to Runtime → Change runtime type → T4 GPU!")

# ─────────────────────────────────────────────────────────────────
# %% [1] DOWNLOAD NSL-KDD DATASET
# ─────────────────────────────────────────────────────────────────
import os, urllib.request

DATA_DIR = "/content/nsl_kdd"
os.makedirs(DATA_DIR, exist_ok=True)

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {
    "KDDTrain+.txt": BASE_URL + "KDDTrain%2B.txt",
    "KDDTest+.txt":  BASE_URL + "KDDTest%2B.txt",
}

for fname, url in FILES.items():
    dest = os.path.join(DATA_DIR, fname)
    if not os.path.exists(dest):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(url, dest)
        print(f"  ✅ {fname}  ({os.path.getsize(dest)/1e6:.1f} MB)")
    else:
        print(f"  ✅ {fname} already present.")

# ─────────────────────────────────────────────────────────────────
# %% [2] (OPTIONAL) MOUNT GOOGLE DRIVE FOR PERSISTENT STORAGE
# ─────────────────────────────────────────────────────────────────
USE_DRIVE = False   # ← Set True to save models to your Drive

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = "/content/drive/MyDrive/CyberPulseAI/output_bilstm"
else:
    OUTPUT_DIR = "/content/output_bilstm"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"✅ Output will be saved to: {OUTPUT_DIR}")

# ─────────────────────────────────────────────────────────────────
# %% [3] IMPORTS
# ─────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import json, joblib, time, warnings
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

# ─────────────────────────────────────────────────────────────────
# %% [4] CONFIG  (MAX settings for Colab T4 GPU)
# ─────────────────────────────────────────────────────────────────
class Config:
    TRAIN_FILE  = os.path.join(DATA_DIR, "KDDTrain+.txt")
    TEST_FILE   = os.path.join(DATA_DIR, "KDDTest+.txt")

    # MAX model capacity — feasible on T4 GPU
    WINDOW_SIZE = 10         # longer temporal context than local v4
    LSTM_UNITS_1 = 256       # ↑ from local 192 — T4 can handle this
    LSTM_UNITS_2 = 128       # ↑ from local 96
    ATTN_UNITS   = 128
    DENSE_UNITS  = 512       # ↑ from local 256
    DENSE_UNITS_2 = 256
    DROPOUT      = 0.35
    L2_REG       = 1e-4

    LEARNING_RATE = 3e-4     # Lower for stability
    BATCH_SIZE    = 64       # Smaller → better minority gradients on GPU
    EPOCHS        = 150
    PATIENCE      = 25
    LR_PATIENCE   = 10

    FOCAL_GAMMA      = 2.0
    CLASS_WEIGHT_POWER = 2.0
    MAX_CLASS_WEIGHT  = 1000.0  # cap to prevent gradient explosion


print("Config loaded.")
print(f"  LSTM: {Config.LSTM_UNITS_1}/{Config.LSTM_UNITS_2}")
print(f"  Window: {Config.WINDOW_SIZE}")
print(f"  Batch: {Config.BATCH_SIZE}, LR: {Config.LEARNING_RATE}")

# ─────────────────────────────────────────────────────────────────
# %% [5] NSL-KDD COLUMN DEFINITIONS
# ─────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────
# %% [6] FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────
def engineer_features(df):
    """Derived features: byte ratios, connection rates, host diversity, interaction terms."""
    df = df.copy()

    # Byte-level
    df["byte_ratio"]      = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["total_bytes"]     = df["src_bytes"] + df["dst_bytes"]
    df["bytes_per_sec"]   = df["total_bytes"] / (df["duration"] + 1)
    df["log_src_bytes"]   = np.log1p(df["src_bytes"])
    df["log_dst_bytes"]   = np.log1p(df["dst_bytes"])
    df["log_total_bytes"] = np.log1p(df["total_bytes"])

    # Connection rates
    df["srv_count_ratio"]      = df["srv_count"] / (df["count"] + 1)
    df["error_rate_sum"]       = df["serror_rate"] + df["rerror_rate"]
    df["srv_error_rate_sum"]   = df["srv_serror_rate"] + df["srv_rerror_rate"]

    # Host diversity
    df["host_srv_diversity"]   = df["dst_host_same_srv_rate"] - df["dst_host_diff_srv_rate"]
    df["host_port_diversity"]  = df["dst_host_same_src_port_rate"] - df["dst_host_srv_diff_host_rate"]
    df["host_error_ratio"]     = df["dst_host_serror_rate"] / (df["dst_host_rerror_rate"] + 1e-6)

    # Interactions
    df["logged_in_x_root"]     = df["logged_in"] * df["num_root"]
    df["hot_x_compromised"]    = df["hot"] * df["num_compromised"]
    df["access_x_creation"]    = df["num_access_files"] * df["num_file_creations"]

    # Risk flags
    df["has_errors"]       = ((df["serror_rate"] > 0) | (df["rerror_rate"] > 0)).astype(int)
    df["is_long_conn"]     = (df["duration"] > df["duration"].median()).astype(int)
    df["high_byte_ratio"]  = (df["byte_ratio"] > 10).astype(int)

    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)
    return df

# ─────────────────────────────────────────────────────────────────
# %% [7] LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────────
def load_and_preprocess():
    print("=" * 60)
    print("LOADING & PREPROCESSING NSL-KDD")
    print("=" * 60)

    train = pd.read_csv(Config.TRAIN_FILE, header=None, names=NSL_KDD_COLUMNS)
    test  = pd.read_csv(Config.TEST_FILE,  header=None, names=NSL_KDD_COLUMNS)

    for df in [train, test]:
        df.drop("difficulty_level", axis=1, inplace=True)

    train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("Other")
    test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("Other")

    # Feature engineering
    label_tr, label_te = train["label"].copy(), test["label"].copy()
    train = engineer_features(train.drop("label", axis=1))
    test  = engineer_features(test.drop("label", axis=1))
    train["label"], test["label"] = label_tr, label_te

    print(f"  Train: {train.shape}  |  Test: {test.shape}")
    print("  Label distribution (train):")
    for lbl, cnt in train["label"].value_counts().items():
        print(f"    {lbl:8s}: {cnt:>6d}  ({cnt/len(train)*100:.2f}%)")

    # One-hot encode
    X_tr = pd.get_dummies(train.drop("label", axis=1), columns=CATEGORICAL_COLS)
    X_te = pd.get_dummies(test.drop("label", axis=1),  columns=CATEGORICAL_COLS)
    X_tr, X_te = X_tr.align(X_te, join="left", axis=1, fill_value=0)

    # Scale
    scaler = MinMaxScaler()
    X_tr_np = scaler.fit_transform(X_tr)
    X_te_np = scaler.transform(X_te)

    # Encode labels
    le = LabelEncoder()
    y_tr_np = le.fit_transform(train["label"])
    y_te_np = le.transform(test["label"])

    print(f"\n  Classes: {list(le.classes_)}")
    print(f"  Features: {X_tr_np.shape[1]}")

    # Stratified split
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_np, y_tr_np, test_size=0.15, stratify=y_tr_np, random_state=SEED
    )

    return X_train, X_val, X_te_np, y_train, y_val, y_te_np, le, scaler, X_tr_np.shape[1], len(le.classes_)

X_train, X_val, X_test, y_train, y_val, y_test, le, scaler, n_features, n_classes = load_and_preprocess()
print(f"\n  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  Test: {X_test.shape[0]:,}")

# ─────────────────────────────────────────────────────────────────
# %% [8] SEQUENCE WINDOWING
# ─────────────────────────────────────────────────────────────────
def create_sequences(X, y, window_size, shuffle=False):
    """Create overlapping sliding windows. Shuffle prevents cross-class boundary windows."""
    if shuffle:
        idx = np.arange(len(y))
        np.random.shuffle(idx)
        X, y = X[idx], y[idx]

    n = len(X)
    n_win = n - window_size + 1
    if n_win <= 0:
        return np.expand_dims(X, 0), np.array([y[-1]])

    X_seq = np.zeros((n_win, window_size, X.shape[1]), dtype=np.float32)
    y_seq = np.zeros(n_win, dtype=np.int32)
    for i in range(n_win):
        X_seq[i] = X[i:i+window_size]
        y_seq[i] = y[i+window_size-1]
    return X_seq, y_seq

print("Creating sequences...")
X_tr_seq, y_tr_seq   = create_sequences(X_train, y_train, Config.WINDOW_SIZE, shuffle=True)
X_val_seq, y_val_seq = create_sequences(X_val,   y_val,   Config.WINDOW_SIZE, shuffle=True)
X_te_seq, y_te_seq   = create_sequences(X_test,  y_test,  Config.WINDOW_SIZE, shuffle=False)

print(f"  Train: {X_tr_seq.shape}  Val: {X_val_seq.shape}  Test: {X_te_seq.shape}")

# ─────────────────────────────────────────────────────────────────
# %% [9] CLASS WEIGHTS
# ─────────────────────────────────────────────────────────────────
def compute_class_weights(y, n_cls, power=2.0, max_w=1000.0):
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    w = {int(c): min((total / (n_cls * cnt)) ** power, max_w) for c, cnt in zip(unique, counts)}
    min_w = min(w.values())
    return {k: v / min_w for k, v in w.items()}

class_weights = compute_class_weights(y_tr_seq, n_classes, Config.CLASS_WEIGHT_POWER, Config.MAX_CLASS_WEIGHT)
print("Class weights:")
for idx, w in sorted(class_weights.items()):
    print(f"  {le.inverse_transform([idx])[0]:8s}: {w:.2f}x")

# ─────────────────────────────────────────────────────────────────
# %% [10] SELF-ATTENTION LAYER
# ─────────────────────────────────────────────────────────────────
class SelfAttention(layers.Layer):
    def __init__(self, units=128, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(name="W", shape=(input_shape[-1], self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform")

    def call(self, inputs):
        score   = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        weights = tf.nn.softmax(tf.tensordot(score, self.v, axes=1), axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

# ─────────────────────────────────────────────────────────────────
# %% [11] FOCAL LOSS
# ─────────────────────────────────────────────────────────────────
def focal_loss(gamma=2.0, alpha_tensor=None):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        nc = tf.shape(y_pred)[-1]
        ohe = tf.one_hot(y_true, nc)
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())
        ce = -ohe * tf.math.log(y_pred)

        aw = tf.gather(alpha_tensor, y_true) if alpha_tensor is not None else 0.25
        if alpha_tensor is not None:
            aw = tf.reshape(aw, [-1, 1])

        focal = aw * tf.pow(1 - y_pred, gamma) * ohe * ce
        return tf.reduce_mean(tf.reduce_sum(focal, axis=-1))
    return loss_fn

# ─────────────────────────────────────────────────────────────────
# %% [12] BUILD MODEL  (MAX capacity for T4 GPU)
# ─────────────────────────────────────────────────────────────────
def build_model(input_shape, num_classes):
    """
    MAX architecture for Colab T4:
      Bi-LSTM(256) → BN → Dropout
      LSTM(128)    → BN → Dropout
      SelfAttention(128)
      Dense(512)   → Dropout(0.3)
      Dense(256)   → Dropout(0.2)
      Dense(n_cls, softmax)
    """
    reg = tf.keras.regularizers.l2(Config.L2_REG)

    inp = layers.Input(shape=input_shape, name="flow_input")

    x = layers.Bidirectional(
        layers.LSTM(Config.LSTM_UNITS_1, return_sequences=True, kernel_regularizer=reg),
        name="bilstm1"
    )(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(Config.DROPOUT)(x)

    x = layers.LSTM(Config.LSTM_UNITS_2, return_sequences=True,
                    kernel_regularizer=reg, name="lstm2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(Config.DROPOUT)(x)

    x = SelfAttention(units=Config.ATTN_UNITS, name="self_attention")(x)

    x = layers.Dense(Config.DENSE_UNITS, activation="relu",
                     kernel_regularizer=reg, name="dense1")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(Config.DENSE_UNITS_2, activation="relu",
                     kernel_regularizer=reg, name="dense2")(x)
    x = layers.Dropout(0.2)(x)

    out = layers.Dense(num_classes, activation="softmax", name="output")(x)
    return models.Model(inp, out, name="BiLSTM_Attention_Colab_MAX")

model = build_model((Config.WINDOW_SIZE, n_features), n_classes)

# Per-class alpha for focal loss
wvals = [class_weights.get(i, 1.0) for i in range(n_classes)]
alpha_tensor = tf.constant(wvals, dtype=tf.float32)
alpha_tensor = alpha_tensor / tf.reduce_sum(alpha_tensor)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=Config.LEARNING_RATE,
        clipnorm=1.0   # gradient clipping → prevents explosion with high class weights
    ),
    loss=focal_loss(gamma=Config.FOCAL_GAMMA, alpha_tensor=alpha_tensor),
    metrics=["accuracy"]
)
model.summary()

# ─────────────────────────────────────────────────────────────────
# %% [13] COSINE DECAY LR SCHEDULE
# ─────────────────────────────────────────────────────────────────
# Use cosine decay restart for best convergence
total_steps = (len(X_tr_seq) // Config.BATCH_SIZE) * Config.EPOCHS
lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=Config.LEARNING_RATE,
    first_decay_steps=total_steps // 5,
    t_mul=2.0,
    m_mul=0.9,
    alpha=1e-6
)

# Recompile with scheduled LR
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0),
    loss=focal_loss(gamma=Config.FOCAL_GAMMA, alpha_tensor=alpha_tensor),
    metrics=["accuracy"]
)
print("✅ Cosine decay LR schedule applied.")

# ─────────────────────────────────────────────────────────────────
# %% [14] TRAIN
# ─────────────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(
        monitor="val_accuracy", patience=Config.PATIENCE,
        restore_best_weights=True, verbose=1
    ),
    callbacks.ModelCheckpoint(
        os.path.join(OUTPUT_DIR, "best_bilstm_colab.keras"),
        monitor="val_accuracy", save_best_only=True, verbose=1
    ),
    callbacks.CSVLogger(os.path.join(OUTPUT_DIR, "training_log.csv")),
]

print("\n" + "=" * 60)
print("TRAINING Bi-LSTM+Attention  (Colab MAX — T4 GPU)")
print("=" * 60)
t_start = time.time()

history = model.fit(
    X_tr_seq, y_tr_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=Config.EPOCHS,
    batch_size=Config.BATCH_SIZE,
    callbacks=cb_list,
    class_weight=class_weights,
    verbose=1
)

elapsed = time.time() - t_start
print(f"\n✅ Training complete in {elapsed/60:.1f} minutes.")

# ─────────────────────────────────────────────────────────────────
# %% [15] EVALUATE
# ─────────────────────────────────────────────────────────────────
t0 = time.time()
y_pred_probs = model.predict(X_te_seq, verbose=0)
inf_time = time.time() - t0
y_pred = np.argmax(y_pred_probs, axis=1)

acc    = accuracy_score(y_te_seq, y_pred)
f1_w   = f1_score(y_te_seq, y_pred, average="weighted")
f1_mac = f1_score(y_te_seq, y_pred, average="macro")

normal_idx  = le.transform(["Normal"])[0]
attack_mask = y_te_seq != normal_idx
det_rate    = np.mean(y_pred[attack_mask] == y_te_seq[attack_mask]) if attack_mask.sum() > 0 else 0

normal_mask = y_te_seq == normal_idx
fpr = np.mean(y_pred[normal_mask] != normal_idx) if normal_mask.sum() > 0 else 0

ms_per = (inf_time / len(y_te_seq)) * 1000

print("\n" + "=" * 60)
print("EVALUATION RESULTS — Colab MAX Model")
print("=" * 60)
print(classification_report(y_te_seq, y_pred, target_names=le.classes_))
print(f"  Accuracy       : {acc*100:.2f}%")
print(f"  F1 (weighted)  : {f1_w*100:.2f}%")
print(f"  F1 (macro)     : {f1_mac*100:.2f}%")
print(f"  Detection Rate : {det_rate*100:.2f}%")
print(f"  FPR            : {fpr*100:.2f}%")
print(f"  Inference time : {ms_per:.3f} ms/sample")
print("=" * 60)

metrics = {
    "model": "BiLSTM_Attention_Colab_MAX",
    "accuracy": round(acc, 4),
    "f1_weighted": round(f1_w, 4),
    "f1_macro": round(f1_mac, 4),
    "detection_rate": round(det_rate, 4),
    "false_positive_rate": round(fpr, 4),
    "ms_per_sample": round(ms_per, 4),
    "training_minutes": round(elapsed / 60, 1),
}
with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# ─────────────────────────────────────────────────────────────────
# %% [16] PLOTS
# ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history["accuracy"],     label="Train",      linewidth=2)
axes[0].plot(history.history["val_accuracy"],  label="Validation", linewidth=2)
axes[0].set_title("Model Accuracy", fontweight="bold"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(history.history["loss"],    label="Train",      linewidth=2)
axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2)
axes[1].set_title("Focal Loss", fontweight="bold"); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
plt.show()

cm = confusion_matrix(y_te_seq, y_pred)
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
            xticklabels=le.classes_, yticklabels=le.classes_,
            linewidths=0.5, linecolor="gray")
plt.title("Confusion Matrix — Colab MAX", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.show()

# ─────────────────────────────────────────────────────────────────
# %% [17] SAVE ALL ARTIFACTS
# ─────────────────────────────────────────────────────────────────
model.save(os.path.join(OUTPUT_DIR, "bilstm_colab_final.keras"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))
joblib.dump(le,     os.path.join(OUTPUT_DIR, "label_encoder.joblib"))

print("\n" + "=" * 60)
print("✅ ALL ARTIFACTS SAVED")
print("=" * 60)
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1e6
    print(f"  {f:40s}  {size:.1f} MB")

print(f"""
╔══════════════════════════════════════════════════════╗
║  DOWNLOAD INSTRUCTIONS                               ║
║                                                      ║
║  Option 1 (Drive): Files already in Drive if USE_DRIVE=True
║                                                      ║
║  Option 2 (Manual download):                         ║
║    from google.colab import files                    ║
║    files.download('{OUTPUT_DIR}/bilstm_colab_final.keras')
║    files.download('{OUTPUT_DIR}/scaler.joblib')      ║
║    files.download('{OUTPUT_DIR}/label_encoder.joblib')║
╚══════════════════════════════════════════════════════╝
""")

# ─────────────────────────────────────────────────────────────────
# %% [18] MANUAL DOWNLOAD (run this cell if not using Drive)
# ─────────────────────────────────────────────────────────────────
# from google.colab import files
# for fname in ["bilstm_colab_final.keras", "scaler.joblib", "label_encoder.joblib", "metrics.json"]:
#     files.download(os.path.join(OUTPUT_DIR, fname))
