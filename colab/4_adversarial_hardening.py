"""
╔══════════════════════════════════════════════════════════════╗
║  CyberPulseAI — Stage IV: Adversarial Hardening             ║
║  FGSM + PGD Adversarial Training                            ║
║                                                              ║
║  Trains a robust Bi-LSTM that withstands adversarial attacks ║
║  Expected: ≥90% accuracy on adversarial inputs              ║
║  Training time: ~30 min on T4 GPU                           ║
╚══════════════════════════════════════════════════════════════╝

PROCESS:
  1. Train a clean Bi-LSTM classifier (or load from Stage I)
  2. Generate adversarial examples using FGSM and PGD
  3. Fine-tune the model on a mix of clean + adversarial data
  4. Evaluate robustness: accuracy on clean vs adversarial inputs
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
    print("⚠️  No GPU")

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
        urllib.request.urlretrieve(BASE_URL + suf, dest)
    print(f"  ✅ {fname}")

USE_DRIVE = False
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = "/content/drive/MyDrive/CyberPulseAI/models/stage4_adversarial"
else:
    OUTPUT_DIR = "/content/output_adversarial"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# %% [2] IMPORTS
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

# ─────────────────────────────────────────────────────────────────
# %% [3] LOAD & PREPROCESS (same as Stage I)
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

def engineer_features(df):
    df = df.copy()
    df["byte_ratio"]      = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["total_bytes"]     = df["src_bytes"] + df["dst_bytes"]
    df["bytes_per_sec"]   = df["total_bytes"] / (df["duration"] + 1)
    df["log_src_bytes"]   = np.log1p(df["src_bytes"])
    df["log_dst_bytes"]   = np.log1p(df["dst_bytes"])
    df["log_total_bytes"] = np.log1p(df["total_bytes"])
    df["srv_count_ratio"]     = df["srv_count"] / (df["count"] + 1)
    df["error_rate_sum"]      = df["serror_rate"] + df["rerror_rate"]
    df["srv_error_rate_sum"]  = df["srv_serror_rate"] + df["srv_rerror_rate"]
    df["host_srv_diversity"]  = df["dst_host_same_srv_rate"] - df["dst_host_diff_srv_rate"]
    df["host_port_diversity"] = df["dst_host_same_src_port_rate"] - df["dst_host_srv_diff_host_rate"]
    df["host_error_ratio"]    = df["dst_host_serror_rate"] / (df["dst_host_rerror_rate"] + 1e-6)
    df["logged_in_x_root"]    = df["logged_in"] * df["num_root"]
    df["hot_x_compromised"]   = df["hot"] * df["num_compromised"]
    df["access_x_creation"]   = df["num_access_files"] * df["num_file_creations"]
    df["has_errors"]      = ((df["serror_rate"] > 0) | (df["rerror_rate"] > 0)).astype(int)
    df["is_long_conn"]    = (df["duration"] > df["duration"].median()).astype(int)
    df["high_byte_ratio"] = (df["byte_ratio"] > 10).astype(int)
    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)
    return df

train = pd.read_csv(os.path.join(DATA_DIR, "KDDTrain+.txt"), header=None, names=NSL_KDD_COLUMNS)
test  = pd.read_csv(os.path.join(DATA_DIR, "KDDTest+.txt"),  header=None, names=NSL_KDD_COLUMNS)
train.drop("difficulty_level", axis=1, inplace=True)
test.drop("difficulty_level",  axis=1, inplace=True)

train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("Other")
test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("Other")

lbl_tr, lbl_te = train["label"].copy(), test["label"].copy()
train = engineer_features(train.drop("label", axis=1))
test  = engineer_features(test.drop("label", axis=1))
train["label"], test["label"] = lbl_tr, lbl_te

X_tr = pd.get_dummies(train.drop("label",axis=1), columns=CATEGORICAL_COLS)
X_te = pd.get_dummies(test.drop("label",axis=1),  columns=CATEGORICAL_COLS)
X_tr, X_te = X_tr.align(X_te, join="left", axis=1, fill_value=0)

scaler = MinMaxScaler()
X_tr_np = scaler.fit_transform(X_tr)
X_te_np = scaler.transform(X_te)

le = LabelEncoder()
y_tr_np = le.fit_transform(train["label"])
y_te_np = le.transform(test["label"])
n_features = X_tr_np.shape[1]
n_classes  = len(le.classes_)

X_train, X_val, y_train, y_val = train_test_split(X_tr_np, y_tr_np, test_size=0.15, stratify=y_tr_np, random_state=SEED)
print(f"Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_te_np.shape}")
print(f"Classes: {list(le.classes_)}")

# ─────────────────────────────────────────────────────────────────
# %% [4] WINDOWING
# ─────────────────────────────────────────────────────────────────
WINDOW = 8

def make_seq(X, y, w, shuffle=False):
    if shuffle:
        idx = np.arange(len(y)); np.random.shuffle(idx); X, y = X[idx], y[idx]
    n = len(X) - w + 1
    Xs = np.zeros((n, w, X.shape[1]), dtype=np.float32)
    ys = np.zeros(n, dtype=np.int32)
    for i in range(n):
        Xs[i] = X[i:i+w]; ys[i] = y[i+w-1]
    return Xs, ys

X_tr_seq, y_tr_seq   = make_seq(X_train, y_train, WINDOW, shuffle=True)
X_val_seq, y_val_seq = make_seq(X_val,   y_val,   WINDOW, shuffle=True)
X_te_seq, y_te_seq   = make_seq(X_te_np, y_te_np, WINDOW, shuffle=False)

print(f"Sequences → Train: {X_tr_seq.shape}  Val: {X_val_seq.shape}  Test: {X_te_seq.shape}")

# ─────────────────────────────────────────────────────────────────
# %% [5] SELF-ATTENTION
# ─────────────────────────────────────────────────────────────────
class SelfAttention(layers.Layer):
    def __init__(self, units=128, **kw):
        super().__init__(**kw); self.units = units
    def build(self, shape):
        self.W = self.add_weight(name="W", shape=(shape[-1], self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform")
    def call(self, inp):
        s = tf.nn.tanh(tf.tensordot(inp, self.W, axes=1) + self.b)
        a = tf.nn.softmax(tf.tensordot(s, self.v, axes=1), axis=1)
        return tf.reduce_sum(inp * a, axis=1)
    def get_config(self):
        c = super().get_config(); c["units"] = self.units; return c

# ─────────────────────────────────────────────────────────────────
# %% [6] BUILD CLEAN MODEL
# ─────────────────────────────────────────────────────────────────
def build_bilstm(input_shape, n_cls):
    reg = tf.keras.regularizers.l2(1e-4)
    inp = layers.Input(shape=input_shape)
    x = layers.Bidirectional(layers.LSTM(192, return_sequences=True, kernel_regularizer=reg))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.LSTM(96, return_sequences=True, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = SelfAttention(units=96)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_cls, activation="softmax")(x)
    return models.Model(inp, out, name="BiLSTM_Clean")

clean_model = build_bilstm((WINDOW, n_features), n_classes)
clean_model.compile(
    optimizer=tf.keras.optimizers.Adam(3e-4, clipnorm=1.0),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train clean baseline first
print("\n" + "=" * 60)
print("PHASE 1: Training CLEAN Bi-LSTM baseline")
print("=" * 60)

cb = [
    callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
]

t0 = time.time()
history_clean = clean_model.fit(
    X_tr_seq, y_tr_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=60, batch_size=128,
    callbacks=cb, verbose=1
)
clean_time = time.time() - t0
print(f"  Clean training: {clean_time/60:.1f} min")

# Evaluate clean model
y_clean = np.argmax(clean_model.predict(X_te_seq, verbose=0), axis=1)
clean_acc = accuracy_score(y_te_seq, y_clean)
print(f"  Clean model accuracy: {clean_acc*100:.2f}%")

# ─────────────────────────────────────────────────────────────────
# %% [7] ADVERSARIAL ATTACK FUNCTIONS
# ─────────────────────────────────────────────────────────────────
def fgsm_attack(model, x, y, epsilon=0.1):
    """
    Fast Gradient Sign Method (FGSM):
        x_adv = x + ε · sign(∇_x L(θ, x, y))

    Single-step attack: fast but less powerful.
    """
    x_tensor = tf.cast(x, tf.float32)
    y_tensor = tf.cast(y, tf.int32)

    with tf.GradientTape() as tape:
        tape.watch(x_tensor)
        predictions = model(x_tensor, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(y_tensor, predictions)

    gradients = tape.gradient(loss, x_tensor)
    perturbation = epsilon * tf.sign(gradients)
    x_adv = x_tensor + perturbation
    x_adv = tf.clip_by_value(x_adv, 0.0, 1.0)  # keep in valid range
    return x_adv.numpy()


def pgd_attack(model, x, y, epsilon=0.1, alpha=0.01, num_steps=10):
    """
    Projected Gradient Descent (PGD):
        x_{t+1} = Π_{B(x,ε)} [ x_t + α · sign(∇_x L(θ, x_t, y)) ]

    Multi-step iterative attack: stronger than FGSM.
    """
    x_adv = tf.identity(tf.cast(x, tf.float32))
    x_orig = tf.cast(x, tf.float32)
    y_tensor = tf.cast(y, tf.int32)

    for _ in range(num_steps):
        with tf.GradientTape() as tape:
            tape.watch(x_adv)
            predictions = model(x_adv, training=False)
            loss = tf.keras.losses.sparse_categorical_crossentropy(y_tensor, predictions)

        gradients = tape.gradient(loss, x_adv)
        x_adv = x_adv + alpha * tf.sign(gradients)

        # Project back into epsilon-ball
        perturbation = tf.clip_by_value(x_adv - x_orig, -epsilon, epsilon)
        x_adv = tf.clip_by_value(x_orig + perturbation, 0.0, 1.0)

    return x_adv.numpy()

# ─────────────────────────────────────────────────────────────────
# %% [8] GENERATE ADVERSARIAL EXAMPLES
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 2: Generating adversarial examples")
print("=" * 60)

EPSILON_FGSM = 0.05
EPSILON_PGD  = 0.03
PGD_STEPS    = 10
PGD_ALPHA    = 0.005

# Generate in batches to avoid OOM
batch_size = 512
n_samples = len(X_tr_seq)

X_fgsm_all = []
X_pgd_all  = []

for start in range(0, n_samples, batch_size):
    end = min(start + batch_size, n_samples)
    x_batch = X_tr_seq[start:end]
    y_batch = y_tr_seq[start:end]

    X_fgsm_all.append(fgsm_attack(clean_model, x_batch, y_batch, EPSILON_FGSM))
    X_pgd_all.append(pgd_attack(clean_model, x_batch, y_batch, EPSILON_PGD, PGD_ALPHA, PGD_STEPS))

    if start % 5000 == 0:
        print(f"  Generated {start}/{n_samples}...")

X_fgsm = np.concatenate(X_fgsm_all, axis=0)
X_pgd  = np.concatenate(X_pgd_all, axis=0)

print(f"\n  FGSM adversarial: {X_fgsm.shape}")
print(f"  PGD adversarial:  {X_pgd.shape}")

# Check attack success rate on clean model
y_fgsm = np.argmax(clean_model.predict(X_fgsm, verbose=0), axis=1)
y_pgd  = np.argmax(clean_model.predict(X_pgd,  verbose=0), axis=1)
print(f"\n  Clean model accuracy on FGSM adversarial: {accuracy_score(y_tr_seq, y_fgsm)*100:.2f}% (↓ = attack success)")
print(f"  Clean model accuracy on PGD adversarial:  {accuracy_score(y_tr_seq, y_pgd)*100:.2f}% (↓ = attack success)")

# ─────────────────────────────────────────────────────────────────
# %% [9] ADVERSARIAL TRAINING
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 3: Adversarial training (clean + FGSM + PGD mix)")
print("=" * 60)

# Mix: 50% clean, 25% FGSM, 25% PGD
n_clean = len(X_tr_seq)
n_fgsm  = n_clean // 2
n_pgd   = n_clean // 2

fgsm_idx = np.random.choice(len(X_fgsm), n_fgsm, replace=False)
pgd_idx  = np.random.choice(len(X_pgd), n_pgd, replace=False)

X_adv_train = np.concatenate([X_tr_seq, X_fgsm[fgsm_idx], X_pgd[pgd_idx]], axis=0)
y_adv_train = np.concatenate([y_tr_seq, y_tr_seq[fgsm_idx], y_tr_seq[pgd_idx]], axis=0)

# Shuffle the combined dataset
shuffle_idx = np.arange(len(y_adv_train))
np.random.shuffle(shuffle_idx)
X_adv_train = X_adv_train[shuffle_idx]
y_adv_train = y_adv_train[shuffle_idx]

print(f"  Combined training set: {X_adv_train.shape}")
print(f"    Clean: {n_clean}  FGSM: {n_fgsm}  PGD: {n_pgd}")

# Build fresh model for adversarial training
adv_model = build_bilstm((WINDOW, n_features), n_classes)
adv_model.compile(
    optimizer=tf.keras.optimizers.Adam(3e-4, clipnorm=1.0),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

cb_adv = [
    callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(OUTPUT_DIR, "best_adversarial_bilstm.keras"),
                              monitor="val_accuracy", save_best_only=True, verbose=1),
]

t0 = time.time()
history_adv = adv_model.fit(
    X_adv_train, y_adv_train,
    validation_data=(X_val_seq, y_val_seq),
    epochs=80, batch_size=128,
    callbacks=cb_adv, verbose=1
)
adv_time = time.time() - t0
print(f"\n  Adversarial training: {adv_time/60:.1f} min")

# ─────────────────────────────────────────────────────────────────
# %% [10] ROBUSTNESS EVALUATION
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 4: Robustness evaluation")
print("=" * 60)

# Generate adversarial test examples
X_te_fgsm = []
X_te_pgd  = []
for start in range(0, len(X_te_seq), batch_size):
    end = min(start + batch_size, len(X_te_seq))
    X_te_fgsm.append(fgsm_attack(adv_model, X_te_seq[start:end], y_te_seq[start:end], EPSILON_FGSM))
    X_te_pgd.append(pgd_attack(adv_model, X_te_seq[start:end], y_te_seq[start:end], EPSILON_PGD, PGD_ALPHA, PGD_STEPS))
X_te_fgsm = np.concatenate(X_te_fgsm)
X_te_pgd  = np.concatenate(X_te_pgd)

# Compare clean vs hardened on all three inputs
results = {}
for name, model_obj in [("Clean Model", clean_model), ("Hardened Model", adv_model)]:
    print(f"\n  {name}:")
    for inp_name, inp_data in [("Clean Input", X_te_seq), ("FGSM Input", X_te_fgsm), ("PGD Input", X_te_pgd)]:
        pred = np.argmax(model_obj.predict(inp_data, verbose=0), axis=1)
        acc = accuracy_score(y_te_seq, pred)
        f1  = f1_score(y_te_seq, pred, average="weighted")
        print(f"    {inp_name:15s}: Acc={acc*100:.2f}%  F1={f1*100:.2f}%")
        results[f"{name}_{inp_name}"] = {"accuracy": round(float(acc),4), "f1_weighted": round(float(f1),4)}

# Final hardened model metrics
y_hard = np.argmax(adv_model.predict(X_te_seq, verbose=0), axis=1)
hard_acc = accuracy_score(y_te_seq, y_hard)
hard_f1w = f1_score(y_te_seq, y_hard, average="weighted")
hard_f1m = f1_score(y_te_seq, y_hard, average="macro")

normal_idx = le.transform(["Normal"])[0]
atk = y_te_seq != normal_idx
det_rate = np.mean(y_hard[atk] == y_te_seq[atk]) if atk.sum() > 0 else 0

print(f"\n  HARDENED MODEL (clean test data):")
print(classification_report(y_te_seq, y_hard, target_names=le.classes_))

# ─────────────────────────────────────────────────────────────────
# %% [11] PLOTS
# ─────────────────────────────────────────────────────────────────
# Robustness comparison bar chart
labels = ["Clean Input", "FGSM Attack", "PGD Attack"]
clean_accs = [
    results["Clean Model_Clean Input"]["accuracy"],
    results["Clean Model_FGSM Input"]["accuracy"],
    results["Clean Model_PGD Input"]["accuracy"]
]
hard_accs = [
    results["Hardened Model_Clean Input"]["accuracy"],
    results["Hardened Model_FGSM Input"]["accuracy"],
    results["Hardened Model_PGD Input"]["accuracy"]
]

x = np.arange(len(labels)); w = 0.3
fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - w/2, clean_accs, w, label="Clean Model", color="#F44336", edgecolor="black")
b2 = ax.bar(x + w/2, hard_accs,  w, label="Hardened Model", color="#4CAF50", edgecolor="black")
for bars in [b1, b2]:
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{bar.get_height():.2%}", ha="center", fontweight="bold", fontsize=10)
ax.set_ylabel("Accuracy"); ax.set_title("Adversarial Robustness Comparison", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1.15)
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "adversarial_robustness.png"), dpi=150); plt.show()

# Confusion matrix for hardened model
cm = confusion_matrix(y_te_seq, y_hard)
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
            xticklabels=le.classes_, yticklabels=le.classes_, linewidths=0.5)
plt.title("Confusion Matrix — Adversarially Hardened Model", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "adversarial_confusion_matrix.png"), dpi=150); plt.show()

# ─────────────────────────────────────────────────────────────────
# %% [12] SAVE
# ─────────────────────────────────────────────────────────────────
adv_model.save(os.path.join(OUTPUT_DIR, "adversarial_bilstm_final.keras"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "adv_scaler.joblib"))
joblib.dump(le,     os.path.join(OUTPUT_DIR, "adv_label_encoder.joblib"))

final_metrics = {
    "model": "Adversarial_BiLSTM",
    "clean_accuracy": round(float(hard_acc), 4),
    "clean_f1_weighted": round(float(hard_f1w), 4),
    "clean_f1_macro": round(float(hard_f1m), 4),
    "detection_rate": round(float(det_rate), 4),
    "fgsm_accuracy": round(float(results["Hardened Model_FGSM Input"]["accuracy"]), 4),
    "pgd_accuracy": round(float(results["Hardened Model_PGD Input"]["accuracy"]), 4),
    "epsilon_fgsm": EPSILON_FGSM,
    "epsilon_pgd": EPSILON_PGD,
    "pgd_steps": PGD_STEPS,
    "training_minutes": round(float((clean_time + adv_time) / 60), 1),
    "robustness_comparison": results,
}
with open(os.path.join(OUTPUT_DIR, "adversarial_metrics.json"), "w") as f:
    json.dump(final_metrics, f, indent=2)

print("\n✅ All adversarial artifacts saved to:", OUTPUT_DIR)
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")
