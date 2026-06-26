"""
╔══════════════════════════════════════════════════════════════╗
║  CyberPulseAI — Stage II: LSTM Autoencoder (Colab)          ║
║  Behavioral Anomaly Detection                                ║
║                                                              ║
║  Train on NORMAL traffic only → flag anomalies by recon error║
║  Expected: ≥90% AUC-ROC, ~15 min on T4 GPU                 ║
╚══════════════════════════════════════════════════════════════╝

HOW TO USE:
  1. Colab → Runtime → T4 GPU
  2. Run all cells
  3. Download from /content/output_ae/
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
for fname, url_suffix in [("KDDTrain+.txt", "KDDTrain%2B.txt"), ("KDDTest+.txt", "KDDTest%2B.txt")]:
    dest = os.path.join(DATA_DIR, fname)
    if not os.path.exists(dest):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(BASE_URL + url_suffix, dest)
    print(f"  ✅ {fname}")

# ─────────────────────────────────────────────────────────────────
# %% [2] DRIVE MOUNT (Optional)
# ─────────────────────────────────────────────────────────────────
USE_DRIVE = False
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUTPUT_DIR = "/content/drive/MyDrive/CyberPulseAI/models/stage2_lstm_ae"
else:
    OUTPUT_DIR = "/content/output_ae"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# %% [3] IMPORTS & CONFIG
# ─────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import json, time, joblib, warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_curve, auc, roc_auc_score,
                             f1_score, precision_score, recall_score, roc_curve)
from tensorflow.keras import layers, models, callbacks, backend as K

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

class AEConfig:
    TRAIN_FILE  = os.path.join(DATA_DIR, "KDDTrain+.txt")
    TEST_FILE   = os.path.join(DATA_DIR, "KDDTest+.txt")

    SEQ_LENGTH  = 10
    LSTM_ENC_1  = 128       # ↑ bigger encoder
    LSTM_ENC_2  = 64
    LSTM_DEC_1  = 64
    LSTM_DEC_2  = 128
    DROPOUT     = 0.2
    L2_REG      = 1e-4

    LR          = 1e-3
    BATCH_SIZE  = 128
    EPOCHS      = 80
    PATIENCE    = 12
    LR_PATIENCE = 5
    THRESHOLD_K = 3.0

# ─────────────────────────────────────────────────────────────────
# %% [4] DATA LOADING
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
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

print("=" * 60)
print("LOADING DATA FOR AUTOENCODER")
print("=" * 60)

train = pd.read_csv(AEConfig.TRAIN_FILE, header=None, names=NSL_KDD_COLUMNS)
test  = pd.read_csv(AEConfig.TEST_FILE,  header=None, names=NSL_KDD_COLUMNS)
train.drop("difficulty_level", axis=1, inplace=True)
test.drop("difficulty_level",  axis=1, inplace=True)

train["is_attack"] = (~train["label"].str.strip(".").eq("normal")).astype(int)
test["is_attack"]  = (~test["label"].str.strip(".").eq("normal")).astype(int)
test["attack_type"] = test["label"].str.strip(".")

print(f"  Train: {len(train):,} ({(train['is_attack']==0).sum():,} normal, {(train['is_attack']==1).sum():,} attack)")
print(f"  Test:  {len(test):,} ({(test['is_attack']==0).sum():,} normal, {(test['is_attack']==1).sum():,} attack)")

# Encode
feat_cols = [c for c in train.columns if c not in ["label", "is_attack", "attack_type"]]
combined  = pd.concat([train[feat_cols], test[feat_cols]], axis=0)
combined  = pd.get_dummies(combined, columns=CATEGORICAL_COLS)

X_train = combined.iloc[:len(train)].values
X_test  = combined.iloc[len(train):].values
y_train = train["is_attack"].values
y_test  = test["is_attack"].values
test_attack_types = test["attack_type"].values

# Scale on NORMAL only
normal_mask = y_train == 0
scaler = MinMaxScaler()
scaler.fit(X_train[normal_mask])
X_train = scaler.transform(X_train)
X_test  = scaler.transform(X_test)
n_features = X_train.shape[1]

# Split normal → train/val
normal_idx = np.where(normal_mask)[0]
np.random.shuffle(normal_idx)
split = int(0.85 * len(normal_idx))
X_norm_tr  = X_train[normal_idx[:split]]
X_norm_val = X_train[normal_idx[split:]]

print(f"  Features: {n_features}")
print(f"  Normal train: {len(X_norm_tr):,}  |  Normal val: {len(X_norm_val):,}")

# ─────────────────────────────────────────────────────────────────
# %% [5] SEQUENCES
# ─────────────────────────────────────────────────────────────────
def make_seqs(X, seq_len):
    n = len(X) - seq_len + 1
    if n <= 0: return X.reshape(1, len(X), X.shape[1])
    s = np.zeros((n, seq_len, X.shape[1]), dtype=np.float32)
    for i in range(n): s[i] = X[i:i+seq_len]
    return s

def make_seqs_labels(X, y, seq_len):
    n = len(X) - seq_len + 1
    s = np.zeros((n, seq_len, X.shape[1]), dtype=np.float32)
    l = np.zeros(n, dtype=np.int32)
    for i in range(n):
        s[i] = X[i:i+seq_len]
        l[i] = y[i+seq_len-1]
    return s, l

X_tr_seq  = make_seqs(X_norm_tr,  AEConfig.SEQ_LENGTH)
X_val_seq = make_seqs(X_norm_val, AEConfig.SEQ_LENGTH)
X_te_seq, y_te_seq = make_seqs_labels(X_test, y_test, AEConfig.SEQ_LENGTH)

test_atk_seq = test_attack_types[AEConfig.SEQ_LENGTH - 1:][:len(y_te_seq)]

print(f"  Train seq: {X_tr_seq.shape}  Val seq: {X_val_seq.shape}  Test seq: {X_te_seq.shape}")

# ─────────────────────────────────────────────────────────────────
# %% [6] BUILD LSTM AUTOENCODER
# ─────────────────────────────────────────────────────────────────
def build_autoencoder(seq_len, n_feat):
    reg = tf.keras.regularizers.l2(AEConfig.L2_REG)
    inp = layers.Input(shape=(seq_len, n_feat), name="encoder_input")

    # Encoder
    enc = layers.LSTM(AEConfig.LSTM_ENC_1, return_sequences=True, kernel_regularizer=reg, name="enc1")(inp)
    enc = layers.Dropout(AEConfig.DROPOUT)(enc)
    enc = layers.LSTM(AEConfig.LSTM_ENC_2, return_sequences=False, kernel_regularizer=reg, name="enc2")(enc)

    # Decoder
    dec = layers.RepeatVector(seq_len, name="repeat")(enc)
    dec = layers.LSTM(AEConfig.LSTM_DEC_1, return_sequences=True, kernel_regularizer=reg, name="dec1")(dec)
    dec = layers.Dropout(AEConfig.DROPOUT)(dec)
    dec = layers.LSTM(AEConfig.LSTM_DEC_2, return_sequences=True, kernel_regularizer=reg, name="dec2")(dec)
    out = layers.TimeDistributed(layers.Dense(n_feat), name="output")(dec)

    model = models.Model(inp, out, name="LSTM_Autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=AEConfig.LR), loss="mse")
    return model

ae_model = build_autoencoder(AEConfig.SEQ_LENGTH, n_features)
ae_model.summary()

# ─────────────────────────────────────────────────────────────────
# %% [7] TRAIN
# ─────────────────────────────────────────────────────────────────
cb_list = [
    callbacks.EarlyStopping(monitor="val_loss", patience=AEConfig.PATIENCE, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=AEConfig.LR_PATIENCE, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(OUTPUT_DIR, "best_autoencoder.keras"), monitor="val_loss", save_best_only=True, verbose=1),
]

print("\n" + "=" * 60)
print("TRAINING LSTM AUTOENCODER (normal traffic only)")
print("=" * 60)
t0 = time.time()

history = ae_model.fit(
    X_tr_seq, X_tr_seq,     # input = target (reconstruction)
    validation_data=(X_val_seq, X_val_seq),
    epochs=AEConfig.EPOCHS,
    batch_size=AEConfig.BATCH_SIZE,
    callbacks=cb_list,
    verbose=1
)
elapsed = time.time() - t0
print(f"\n✅ Training done in {elapsed/60:.1f} minutes.")

# ─────────────────────────────────────────────────────────────────
# %% [8] THRESHOLD COMPUTATION
# ─────────────────────────────────────────────────────────────────
def recon_error(model, X):
    pred = model.predict(X, verbose=0)
    return np.mean(np.square(X - pred), axis=(1, 2))

val_errors = recon_error(ae_model, X_val_seq)
mu, sigma = np.mean(val_errors), np.std(val_errors)
threshold = mu + AEConfig.THRESHOLD_K * sigma

print(f"\n  Normal val errors: μ={mu:.6f}, σ={sigma:.6f}")
print(f"  Threshold (k={AEConfig.THRESHOLD_K}): {threshold:.6f}")

# ─────────────────────────────────────────────────────────────────
# %% [9] EVALUATE
# ─────────────────────────────────────────────────────────────────
test_errors = recon_error(ae_model, X_te_seq)
predictions = (test_errors > threshold).astype(int)

acc   = np.mean(predictions == y_te_seq)
f1    = f1_score(y_te_seq, predictions, average="binary")
prec  = precision_score(y_te_seq, predictions, average="binary")
rec   = recall_score(y_te_seq, predictions, average="binary")
try:    auc_roc = roc_auc_score(y_te_seq, test_errors)
except: auc_roc = None

atk_mask = y_te_seq == 1
det_rate = np.mean(predictions[atk_mask] == 1) if atk_mask.sum() > 0 else 0
nrm_mask = y_te_seq == 0
fpr      = np.mean(predictions[nrm_mask] == 1) if nrm_mask.sum() > 0 else 0

print("\n" + "=" * 60)
print("AUTOENCODER EVALUATION")
print("=" * 60)
print(f"  Accuracy       : {acc*100:.2f}%")
print(f"  F1 Score       : {f1*100:.2f}%")
print(f"  Precision      : {prec*100:.2f}%")
print(f"  Recall (DR)    : {rec*100:.2f}%")
print(f"  FPR            : {fpr*100:.2f}%")
if auc_roc: print(f"  AUC-ROC        : {auc_roc:.4f}")

# Per-attack-type
print(f"\n  Per-Attack Detection:")
for atk in sorted(np.unique(test_atk_seq)):
    m = test_atk_seq == atk
    if m.sum() > 0:
        det = predictions[m].sum()
        print(f"    {atk:20s}: {det:>4d}/{m.sum():<5d} ({det/m.sum():.1%})")

# ─────────────────────────────────────────────────────────────────
# %% [10] PLOTS
# ─────────────────────────────────────────────────────────────────
# Training loss
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(history.history["loss"], label="Train", linewidth=2)
ax.plot(history.history["val_loss"], label="Val", linewidth=2)
ax.set_title("Autoencoder Training Loss (MSE)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, "ae_training_loss.png"), dpi=150); plt.show()

# Error distribution
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(test_errors[y_te_seq==0], bins=100, alpha=0.7, label="Normal", color="#4CAF50", density=True)
ax.hist(test_errors[y_te_seq==1], bins=100, alpha=0.7, label="Attack", color="#F44336", density=True)
ax.axvline(threshold, color="black", linestyle="--", linewidth=2, label=f"Threshold={threshold:.4f}")
ax.set_title("Reconstruction Error Distribution", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, "ae_error_distribution.png"), dpi=150); plt.show()

# ROC
fpr_arr, tpr_arr, _ = roc_curve(y_te_seq, test_errors)
roc_auc_val = auc(fpr_arr, tpr_arr)
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot(fpr_arr, tpr_arr, linewidth=2, label=f"AUC={roc_auc_val:.4f}")
ax.plot([0,1],[0,1],"k--",alpha=0.5)
ax.set_title("ROC Curve — LSTM Autoencoder", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, "ae_roc_curve.png"), dpi=150); plt.show()

# Confusion matrix
cm = confusion_matrix(y_te_seq, predictions)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
            xticklabels=["Normal","Anomaly"], yticklabels=["Normal","Anomaly"], ax=ax)
ax.set_title("Confusion Matrix — LSTM Autoencoder", fontweight="bold")
plt.savefig(os.path.join(OUTPUT_DIR, "ae_confusion_matrix.png"), dpi=150); plt.show()

# ─────────────────────────────────────────────────────────────────
# %% [11] SAVE
# ─────────────────────────────────────────────────────────────────
ae_model.save(os.path.join(OUTPUT_DIR, "lstm_autoencoder_final.keras"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "ae_scaler.joblib"))

threshold_info = {"mu": float(mu), "sigma": float(sigma), "k": AEConfig.THRESHOLD_K, "threshold": float(threshold)}
with open(os.path.join(OUTPUT_DIR, "threshold_info.json"), "w") as f:
    json.dump(threshold_info, f, indent=2)

results = {"accuracy": round(acc,4), "f1_score": round(f1,4), "precision": round(prec,4),
           "recall": round(rec,4), "detection_rate": round(det_rate,4),
           "false_positive_rate": round(fpr,4), "auc_roc": round(auc_roc,4) if auc_roc else None}
with open(os.path.join(OUTPUT_DIR, "ae_metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ All artifacts saved to:", OUTPUT_DIR)
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")
