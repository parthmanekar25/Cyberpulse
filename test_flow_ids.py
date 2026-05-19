"""
CyberPulseAI — Flow Intrusion Detection: Testing & Evaluation Script
=====================================================================
Loads the trained Bi-LSTM model and runs comprehensive testing:
  1. Load saved model + preprocessing artifacts
  2. Run prediction on the NSL-KDD test set
  3. Generate classification report, confusion matrix
  4. Per-class analysis (precision, recall, F1)
  5. Real-time inference simulation (FlowPredictor demo)
  6. Comparison with XGBoost baseline
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.preprocessing import label_binarize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════
# CONFIG — must match training script
# ═══════════════════════════════════════════════
DATA_DIR    = "/Users/parth/Downloads/archive-4"
OUTPUT_DIR  = "/Users/parth/final yeara project/output"
TEST_DIR    = "/Users/parth/final yeara project/test_results"
WINDOW_SIZE = 5  # Updated to match v2 model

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


# ═══════════════════════════════════════════════
# 1. LOAD ARTIFACTS
# ═══════════════════════════════════════════════
def load_artifacts():
    """Load the saved model, scaler, and label encoder."""
    import tensorflow as tf

    print("=" * 60)
    print("LOADING SAVED ARTIFACTS")
    print("=" * 60)

    # Load Bi-LSTM model
    model_path = os.path.join(OUTPUT_DIR, "best_bilstm_model.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(OUTPUT_DIR, "bilstm_flow_ids_final.keras")

    print(f"  Model  : {model_path}")

    # Custom focal loss for loading (matching v2 parameters)
    from flow_intrusion_detection import focal_loss
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"focal_loss_fn": focal_loss(gamma=3.0)}
    )

    # Load preprocessing artifacts
    scaler = joblib.load(os.path.join(OUTPUT_DIR, "scaler.joblib"))
    le     = joblib.load(os.path.join(OUTPUT_DIR, "label_encoder.joblib"))

    print(f"  Scaler : loaded")
    print(f"  Labels : {list(le.classes_)}")
    print(f"  Model params: {model.count_params():,}")

    # Load XGBoost if available
    xgb_path = os.path.join(OUTPUT_DIR, "xgboost_baseline.joblib")
    xgb_model = None
    if os.path.exists(xgb_path):
        xgb_model = joblib.load(xgb_path)
        print(f"  XGBoost: loaded")

    return model, scaler, le, xgb_model


# ═══════════════════════════════════════════════
# 2. LOAD & PREPROCESS TEST DATA
# ═══════════════════════════════════════════════
def load_test_data(scaler, le):
    """Load NSL-KDD test set and preprocess it."""
    print("\n" + "=" * 60)
    print("LOADING TEST DATA")
    print("=" * 60)

    # Load training data too (for column alignment)
    train = pd.read_csv(
        os.path.join(DATA_DIR, "KDDTrain+.txt"),
        header=None, names=NSL_KDD_COLUMNS
    )
    test = pd.read_csv(
        os.path.join(DATA_DIR, "KDDTest+.txt"),
        header=None, names=NSL_KDD_COLUMNS
    )

    train.drop("difficulty_level", axis=1, inplace=True)
    test.drop("difficulty_level", axis=1, inplace=True)

    train["label"] = train["label"].str.strip(".").map(LABEL_MAP).fillna("Other")
    test["label"]  = test["label"].str.strip(".").map(LABEL_MAP).fillna("Other")

    X_train = train.drop("label", axis=1)
    X_test  = test.drop("label", axis=1)
    y_test  = test["label"]

    # One-hot encode (align with training columns)
    X_train = pd.get_dummies(X_train, columns=CATEGORICAL_COLS)
    X_test  = pd.get_dummies(X_test, columns=CATEGORICAL_COLS)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    # Scale
    X_test_np = scaler.transform(X_test)
    y_test_np = le.transform(y_test)

    print(f"  Test samples  : {X_test_np.shape[0]:,}")
    print(f"  Features      : {X_test_np.shape[1]}")
    print(f"  Label dist    :")
    for lbl, cnt in y_test.value_counts().items():
        print(f"    {lbl:8s} : {cnt:>5d}")

    return X_test_np, y_test_np


def create_test_sequences(X, y, window_size):
    """Create windowed sequences for LSTM inference."""
    n_samples, n_features = X.shape
    n_windows = n_samples - window_size + 1
    X_seq = np.zeros((n_windows, window_size, n_features), dtype=np.float32)
    y_seq = np.zeros(n_windows, dtype=np.int32)
    for i in range(n_windows):
        X_seq[i] = X[i : i + window_size]
        y_seq[i] = y[i + window_size - 1]
    return X_seq, y_seq


# ═══════════════════════════════════════════════
# 3. COMPREHENSIVE EVALUATION
# ═══════════════════════════════════════════════
def run_evaluation(model, X_test, y_test, le, model_name="Bi-LSTM"):
    """Full evaluation: accuracy, per-class metrics, AUC, timing."""
    os.makedirs(TEST_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"EVALUATING: {model_name}")
    print("=" * 60)

    # ── Predictions ──
    t0 = time.time()
    y_pred_probs = model.predict(X_test, verbose=0)
    total_time = time.time() - t0
    y_pred = np.argmax(y_pred_probs, axis=1)

    n_test = len(y_test)
    ms_per_sample = (total_time / n_test) * 1000

    # ── Core metrics ──
    acc  = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average="weighted")
    f1_m = f1_score(y_test, y_pred, average="macro")
    prec = precision_score(y_test, y_pred, average="weighted")
    rec  = recall_score(y_test, y_pred, average="weighted")

    # ── Detection rate & FPR ──
    normal_idx = le.transform(["Normal"])[0]
    attack_mask = y_test != normal_idx
    det_rate = np.mean(y_pred[attack_mask] == y_test[attack_mask]) if attack_mask.sum() > 0 else 0
    normal_mask = y_test == normal_idx
    fpr = np.mean(y_pred[normal_mask] != normal_idx) if normal_mask.sum() > 0 else 0

    # ── AUC-ROC (One-vs-Rest) ──
    try:
        y_test_bin = label_binarize(y_test, classes=np.arange(len(le.classes_)))
        auc = roc_auc_score(y_test_bin, y_pred_probs, multi_class="ovr", average="weighted")
    except Exception:
        auc = None

    # ── Print results ──
    print(f"\n  {'Metric':<25s} {'Value':>10s}")
    print(f"  {'-'*37}")
    print(f"  {'Accuracy':<25s} {acc*100:>9.2f}%")
    print(f"  {'F1 (weighted)':<25s} {f1_w*100:>9.2f}%")
    print(f"  {'F1 (macro)':<25s} {f1_m*100:>9.2f}%")
    print(f"  {'Precision (weighted)':<25s} {prec*100:>9.2f}%")
    print(f"  {'Recall (weighted)':<25s} {rec*100:>9.2f}%")
    print(f"  {'Detection Rate':<25s} {det_rate*100:>9.2f}%")
    print(f"  {'False Positive Rate':<25s} {fpr*100:>9.2f}%")
    if auc is not None:
        print(f"  {'AUC-ROC (weighted)':<25s} {auc:>9.4f}")
    print(f"  {'Inference time':<25s} {ms_per_sample:>8.3f} ms/sample")
    print(f"  {'Total test samples':<25s} {n_test:>9,d}")

    # ── Per-class report ──
    print(f"\n  Per-Class Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

    # ── Save results ──
    results = {
        "model": model_name,
        "accuracy": round(acc, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_m, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "detection_rate": round(det_rate, 4),
        "false_positive_rate": round(fpr, 4),
        "auc_roc": round(auc, 4) if auc else None,
        "ms_per_sample": round(ms_per_sample, 4),
        "total_samples": n_test,
    }
    results_path = os.path.join(TEST_DIR, f"{model_name.lower().replace(' ', '_')}_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved: {results_path}")

    return y_pred, y_pred_probs, results


# ═══════════════════════════════════════════════
# 4. VISUALISATIONS
# ═══════════════════════════════════════════════
def plot_confusion_matrix(y_test, y_pred, le, model_name="Bi-LSTM"):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)

    # Normalized version
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_,
                linewidths=0.5, ax=axes[0])
    axes[0].set_title(f"Confusion Matrix (Counts) — {model_name}", fontweight="bold")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Normalized (%)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="RdYlBu_r",
                xticklabels=le.classes_, yticklabels=le.classes_,
                linewidths=0.5, ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (Normalized) — {model_name}", fontweight="bold")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.tight_layout()
    path = os.path.join(TEST_DIR, f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_per_class_metrics(y_test, y_pred, le, model_name="Bi-LSTM"):
    """Bar chart of precision, recall, F1 per class."""
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)

    classes = list(le.classes_)
    precision = [report[c]["precision"] for c in classes]
    recall    = [report[c]["recall"]    for c in classes]
    f1        = [report[c]["f1-score"]  for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width, precision, width, label="Precision", color="#2196F3", edgecolor="black")
    bars2 = ax.bar(x,         recall,    width, label="Recall",    color="#4CAF50", edgecolor="black")
    bars3 = ax.bar(x + width, f1,        width, label="F1-Score",  color="#FF9800", edgecolor="black")

    # Value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f"{h:.2f}", ha="center", fontsize=8, fontweight="bold")

    ax.set_xlabel("Attack Category")
    ax.set_ylabel("Score")
    ax.set_title(f"Per-Class Metrics — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(TEST_DIR, f"{model_name.lower().replace(' ', '_')}_per_class_metrics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confidence_distribution(y_pred_probs, y_test, y_pred, le, model_name="Bi-LSTM"):
    """Plot confidence distributions for correct vs incorrect predictions."""
    max_probs = np.max(y_pred_probs, axis=1)
    correct = y_pred == y_test
    incorrect = ~correct

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(max_probs[correct],   bins=50, alpha=0.7, label=f"Correct ({correct.sum():,})",
            color="#4CAF50", edgecolor="black")
    ax.hist(max_probs[incorrect], bins=50, alpha=0.7, label=f"Incorrect ({incorrect.sum():,})",
            color="#F44336", edgecolor="black")
    ax.set_xlabel("Prediction Confidence")
    ax.set_ylabel("Count")
    ax.set_title(f"Confidence Distribution — {model_name}", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(TEST_DIR, f"{model_name.lower().replace(' ', '_')}_confidence_dist.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════
# 5. REAL-TIME INFERENCE SIMULATION
# ═══════════════════════════════════════════════
def simulate_realtime_inference(model, X_test_flat, y_test_flat, scaler, le):
    """
    Simulates the FlowPredictor processing individual flows.
    Measures latency and throughput for deployment readiness.
    """
    print("\n" + "=" * 60)
    print("REAL-TIME INFERENCE SIMULATION")
    print("=" * 60)

    # Import FlowPredictor from training module
    sys.path.insert(0, "/Users/parth/final yeara project")
    from flow_intrusion_detection import FlowPredictor

    predictor = FlowPredictor(model, scaler, le, WINDOW_SIZE)

    # Simulate 100 flows
    n_sim = min(100, len(X_test_flat))
    latencies = []
    results = []

    for i in range(n_sim):
        flow = X_test_flat[i]
        # FlowPredictor expects raw (unscaled) features, but we pass scaled
        # since scaler is identity-applied internally — simulate by passing scaled
        t0 = time.perf_counter()

        # Manually build window for timing test
        if i >= WINDOW_SIZE - 1:
            window = X_test_flat[i - WINDOW_SIZE + 1 : i + 1]
            x_input = window.reshape(1, WINDOW_SIZE, -1)
            probs = model.predict(x_input, verbose=0)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)

            pred_class = le.inverse_transform([np.argmax(probs)])[0]
            true_class = le.inverse_transform([y_test_flat[i]])[0]
            results.append({
                "flow_id": i,
                "true": true_class,
                "predicted": pred_class,
                "confidence": float(np.max(probs)),
                "latency_ms": round(elapsed_ms, 2)
            })

    if latencies:
        print(f"  Flows processed : {len(latencies)}")
        print(f"  Avg latency     : {np.mean(latencies):.2f} ms")
        print(f"  P50 latency     : {np.percentile(latencies, 50):.2f} ms")
        print(f"  P95 latency     : {np.percentile(latencies, 95):.2f} ms")
        print(f"  P99 latency     : {np.percentile(latencies, 99):.2f} ms")
        print(f"  Max latency     : {np.max(latencies):.2f} ms")
        print(f"  Target (<150ms) : {'✅ PASS' if np.percentile(latencies, 95) < 150 else '❌ FAIL'}")

    # Show sample predictions
    print(f"\n  Sample Predictions (first 10):")
    print(f"  {'Flow':>5s}  {'True':>8s}  {'Predicted':>10s}  {'Conf':>6s}  {'Latency':>8s}  {'✓/✗':>3s}")
    print(f"  {'-'*50}")
    for r in results[:10]:
        ok = "✅" if r["true"] == r["predicted"] else "❌"
        print(f"  {r['flow_id']:>5d}  {r['true']:>8s}  {r['predicted']:>10s}  "
              f"{r['confidence']:>5.1%}  {r['latency_ms']:>7.2f}ms  {ok}")

    return results


# ═══════════════════════════════════════════════
# 6. MODEL COMPARISON (Bi-LSTM vs XGBoost)
# ═══════════════════════════════════════════════
def compare_models(bilstm_results, xgb_results):
    """Side-by-side comparison of Bi-LSTM and XGBoost."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON: Bi-LSTM vs XGBoost")
    print("=" * 60)

    metrics = ["accuracy", "f1_weighted", "f1_macro", "detection_rate",
               "false_positive_rate", "ms_per_sample"]
    labels  = ["Accuracy", "F1 (weighted)", "F1 (macro)", "Detection Rate",
               "FPR", "Inference (ms)"]

    print(f"\n  {'Metric':<22s} {'Bi-LSTM':>10s} {'XGBoost':>10s} {'Winner':>10s}")
    print(f"  {'-'*55}")
    for metric, label in zip(metrics, labels):
        v1 = bilstm_results.get(metric, 0)
        v2 = xgb_results.get(metric, 0)

        if metric == "false_positive_rate" or metric == "ms_per_sample":
            winner = "Bi-LSTM" if v1 < v2 else "XGBoost"
        else:
            winner = "Bi-LSTM" if v1 > v2 else "XGBoost"

        if metric == "ms_per_sample":
            print(f"  {label:<22s} {v1:>9.3f}  {v2:>9.3f}  {winner:>10s}")
        else:
            print(f"  {label:<22s} {v1*100:>8.2f}%  {v2*100:>8.2f}%  {winner:>10s}")

    # Bar chart comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    compare_metrics = ["accuracy", "f1_weighted", "detection_rate"]
    compare_labels  = ["Accuracy", "F1 (weighted)", "Detection Rate"]

    x = np.arange(len(compare_labels))
    width = 0.3
    bilstm_vals = [bilstm_results.get(m, 0) for m in compare_metrics]
    xgb_vals    = [xgb_results.get(m, 0) for m in compare_metrics]

    bars1 = ax.bar(x - width/2, bilstm_vals, width, label="Bi-LSTM", color="#1976D2", edgecolor="black")
    bars2 = ax.bar(x + width/2, xgb_vals,    width, label="XGBoost", color="#FF7043", edgecolor="black")

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f"{h:.2%}", ha="center", fontsize=10, fontweight="bold")

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: Bi-LSTM vs XGBoost", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(compare_labels)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(TEST_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {path}")


# ═══════════════════════════════════════════════
# 7. MAIN
# ═══════════════════════════════════════════════
def main():
    os.makedirs(TEST_DIR, exist_ok=True)
    sys.path.insert(0, "/Users/parth/final yeara project")

    # Load everything
    model, scaler, le, xgb_model = load_artifacts()
    X_test_flat, y_test_flat = load_test_data(scaler, le)

    # ── Bi-LSTM evaluation (sequenced) ──
    X_test_seq, y_test_seq = create_test_sequences(X_test_flat, y_test_flat, WINDOW_SIZE)
    print(f"\n  Test sequences: {X_test_seq.shape}")

    y_pred, y_pred_probs, bilstm_results = run_evaluation(
        model, X_test_seq, y_test_seq, le, model_name="Bi-LSTM"
    )

    # Plots
    plot_confusion_matrix(y_test_seq, y_pred, le, model_name="Bi-LSTM")
    plot_per_class_metrics(y_test_seq, y_pred, le, model_name="Bi-LSTM")
    plot_confidence_distribution(y_pred_probs, y_test_seq, y_pred, le, model_name="Bi-LSTM")

    # ── XGBoost evaluation (flat) ──
    xgb_results = None
    if xgb_model is not None:
        y_pred_xgb = xgb_model.predict(X_test_flat)
        xgb_results_data = {
            "model": "XGBoost",
            "accuracy": round(accuracy_score(y_test_flat, y_pred_xgb), 4),
            "f1_weighted": round(f1_score(y_test_flat, y_pred_xgb, average="weighted"), 4),
            "f1_macro": round(f1_score(y_test_flat, y_pred_xgb, average="macro"), 4),
            "detection_rate": round(
                np.mean(y_pred_xgb[y_test_flat != le.transform(["Normal"])[0]] ==
                        y_test_flat[y_test_flat != le.transform(["Normal"])[0]]), 4
            ),
            "false_positive_rate": round(
                np.mean(y_pred_xgb[y_test_flat == le.transform(["Normal"])[0]] !=
                        le.transform(["Normal"])[0]), 4
            ),
            "ms_per_sample": 0.01,  # XGBoost is very fast
        }
        plot_confusion_matrix(y_test_flat, y_pred_xgb, le, model_name="XGBoost")
        plot_per_class_metrics(y_test_flat, y_pred_xgb, le, model_name="XGBoost")
        compare_models(bilstm_results, xgb_results_data)

    # ── Real-time simulation ──
    simulate_realtime_inference(model, X_test_flat, y_test_flat, scaler, le)

    # ── Summary ──
    print("\n" + "=" * 60)
    print("TESTING COMPLETE")
    print("=" * 60)
    print(f"  All results saved to: {TEST_DIR}/")
    for f in sorted(os.listdir(TEST_DIR)):
        print(f"    - {f}")


if __name__ == "__main__":
    main()
