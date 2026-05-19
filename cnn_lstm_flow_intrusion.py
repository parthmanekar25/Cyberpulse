"""
CyberPulseAI — Stage I: CNN+LSTM Flow-Based Intrusion Detection
Dataset: NSL-KDD (recommended first), UNSW-NB15 (harder generalization)
Target: 98.9% multi-class accuracy (NSL-KDD) per paper
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. DATASET DOWNLOAD INSTRUCTIONS
# ─────────────────────────────────────────────
"""
NSL-KDD (RECOMMENDED for starting):
  URL: https://www.unb.ca/cic/datasets/nsl.html
  Files needed: KDDTrain+.txt, KDDTest+.txt
  Columns: 41 features + label + difficulty_level

UNSW-NB15 (for harder generalization after NSL-KDD):
  URL: https://research.unsw.edu.au/projects/unsw-nb15-dataset
  Files needed: UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv

CIC-IDS2017 (real-world pcap flows, optional):
  URL: https://www.unb.ca/cic/datasets/ids-2017.html
"""

# ─────────────────────────────────────────────
# 2. DATA LOADING
# ─────────────────────────────────────────────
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

# Map fine-grained labels → 5 attack categories (as in paper)
LABEL_MAP = {
    "normal": "normal",
    # DoS
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos", "apache2": "dos",
    "processtable": "dos", "udpstorm": "dos",
    # Probe
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe", "satan": "probe",
    "mscan": "probe", "saint": "probe",
    # R2L
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "sendmail": "r2l", "named": "r2l", "snmpgetattack": "r2l",
    "snmpguess": "r2l", "worm": "r2l", "xlock": "r2l", "xsnoop": "r2l",
    "httptunnel": "r2l",
    # U2R
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r",
    "rootkit": "u2r", "ps": "u2r", "sqlattack": "u2r", "xterm": "u2r",
}


def load_nsl_kdd(train_path="KDDTrain+.txt", test_path="KDDTest+.txt"):
    """Load and map NSL-KDD to 5 attack categories."""
    train = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    test  = pd.read_csv(test_path,  header=None, names=NSL_KDD_COLUMNS)

    # Drop difficulty column
    train.drop("difficulty_level", axis=1, inplace=True)
    test.drop("difficulty_level",  axis=1, inplace=True)

    # Map labels
    train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("other")
    test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("other")

    print(f"Train shape: {train.shape}  |  Test shape: {test.shape}")
    print(f"Train label dist:\n{train['label'].value_counts()}\n")
    return train, test


# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def preprocess(train_df, test_df):
    """
    Applies:
      - One-hot encoding for categorical columns
      - Min-Max scaling for numeric columns  (paper §4.1)
      - SMOTE oversampling for class imbalance (paper §2.1)
    Returns: X_train, X_test, y_train, y_test as numpy arrays
    """
    # Separate features and labels
    X_train = train_df.drop("label", axis=1).copy()
    X_test  = test_df.drop("label",  axis=1).copy()
    y_train = train_df["label"].copy()
    y_test  = test_df["label"].copy()

    # One-hot encode categoricals
    X_train = pd.get_dummies(X_train, columns=CATEGORICAL_COLS)
    X_test  = pd.get_dummies(X_test,  columns=CATEGORICAL_COLS)

    # Align columns (test may be missing some dummies)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    # Min-Max scaling
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test  = le.transform(y_test)

    print(f"Classes: {le.classes_}")
    print(f"Feature count after encoding: {X_train.shape[1]}")

    # SMOTE to handle class imbalance (R2L/U2R are rare)
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE — X_train: {X_train.shape}")

    return X_train, X_test, y_train, y_test, le, X_train.shape[1]


# ─────────────────────────────────────────────
# 4. CNN+LSTM MODEL
# ─────────────────────────────────────────────
def build_cnn_lstm(input_shape, num_classes):
    """
    Hybrid 1D-CNN + LSTM as described in paper §3.2:
      y = σ(W2 · LSTM(CNN(x)) + b2)

    CNN captures local spatial dependencies in flow statistics.
    LSTM models temporal evolution to detect sequential anomalies
    (DDoS, slow-loris, etc.).
    """
    model = models.Sequential([
        # Input: (batch, timesteps=1, features)
        layers.Input(shape=input_shape),

        # ── CNN block ──────────────────────────────
        # First conv: learns low-level feature combos
        layers.Conv1D(filters=64, kernel_size=1, activation="relu",
                      padding="same", name="conv1"),
        layers.BatchNormalization(),

        # Second conv: higher-level pattern combos
        layers.Conv1D(filters=128, kernel_size=1, activation="relu",
                      padding="same", name="conv2"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=1),   # keeps timestep=1 shape
        layers.Dropout(0.3),

        # ── LSTM block ─────────────────────────────
        # First LSTM: sequential pattern modeling
        layers.LSTM(128, return_sequences=True, name="lstm1"),
        layers.Dropout(0.3),

        # Second LSTM: refined temporal summary
        layers.LSTM(64, return_sequences=False, name="lstm2"),
        layers.Dropout(0.3),

        # ── Dense output ───────────────────────────
        layers.Dense(64, activation="relu", name="dense1"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax", name="output"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ─────────────────────────────────────────────
# 5. TRAINING
# ─────────────────────────────────────────────
def train_model(model, X_train, y_train, X_test, y_test,
                epochs=50, batch_size=256):
    """
    Training with:
      - EarlyStopping (patience=10, restore best weights)
      - ReduceLROnPlateau (factor=0.5, patience=5)
      - ModelCheckpoint (save best model)
    """
    cb = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=10,
            restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5,
            min_lr=1e-6, verbose=1
        ),
        callbacks.ModelCheckpoint(
            "best_cnn_lstm_model.h5",
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb,
        verbose=1
    )
    return history


# ─────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test, label_encoder, history):
    """Full evaluation: accuracy, detection rate, FPR, confusion matrix."""
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_
    ))

    # Overall metrics
    accuracy = np.mean(y_pred == y_test)
    print(f"Multi-class Accuracy : {accuracy*100:.2f}%")

    # Detection rate (recall for non-normal classes)
    attack_mask = y_test != label_encoder.transform(["normal"])[0]
    det_rate = np.mean(y_pred[attack_mask] == y_test[attack_mask])
    print(f"Detection Rate       : {det_rate*100:.2f}%")

    # FPR (normal samples classified as attack)
    normal_idx = label_encoder.transform(["normal"])[0]
    normal_mask = y_test == normal_idx
    fpr = np.mean(y_pred[normal_mask] != normal_idx)
    print(f"False Positive Rate  : {fpr*100:.2f}%")
    print("="*60)

    # ── Plot training curves ──────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],    label="Train")
    axes[0].plot(history.history["val_accuracy"],label="Validation")
    axes[0].set_title("Accuracy"); axes[0].legend()

    axes[1].plot(history.history["loss"],    label="Train")
    axes[1].plot(history.history["val_loss"],label="Validation")
    axes[1].set_title("Loss"); axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.close()

    # ── Confusion matrix ─────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title("Confusion Matrix — CNN+LSTM Flow IDS")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved: training_curves.png  |  confusion_matrix.png")


# ─────────────────────────────────────────────
# 7. REAL-TIME INFERENCE HELPER
# ─────────────────────────────────────────────
def predict_flow(model, flow_features: np.ndarray, scaler, label_encoder):
    """
    Single flow inference for real-time use.
    flow_features: 1D array of raw feature values (pre-encoded).
    Returns: (attack_class, confidence, inference_time_ms)
    Target: <150ms per paper §5.3
    """
    import time
    x = scaler.transform(flow_features.reshape(1, -1))
    x = x.reshape(1, 1, -1)   # (batch=1, timestep=1, features)

    t0 = time.perf_counter()
    probs = model.predict(x, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    class_idx  = np.argmax(probs)
    confidence = probs[0][class_idx]
    label      = label_encoder.inverse_transform([class_idx])[0]

    return label, float(confidence), elapsed_ms


# ─────────────────────────────────────────────
# 8. MAIN ENTRYPOINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # ── Load data ──────────────────────────────
    train_df, test_df = load_nsl_kdd(
        train_path="KDDTrain+.txt",
        test_path="KDDTest+.txt"
    )

    # ── Preprocess ─────────────────────────────
    X_train, X_test, y_train, y_test, le, n_features = preprocess(train_df, test_df)

    # Reshape for CNN (batch, timestep=1, features)
    X_train = X_train.reshape(-1, 1, n_features)
    X_test  = X_test.reshape(-1, 1, n_features)

    # ── Build model ────────────────────────────
    num_classes = len(le.classes_)
    model = build_cnn_lstm(
        input_shape=(1, n_features),
        num_classes=num_classes
    )
    model.summary()

    # ── Train ──────────────────────────────────
    history = train_model(
        model, X_train, y_train, X_test, y_test,
        epochs=50, batch_size=256
    )

    # ── Evaluate ───────────────────────────────
    evaluate(model, X_test, y_test, le, history)

    # ── Save final model ───────────────────────
    model.save("cnn_lstm_flow_ids_final.h5")
    print("Model saved: cnn_lstm_flow_ids_final.h5")
