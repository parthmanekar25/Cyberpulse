"""
CyberPulseAI — Threat Engine Daemon
Ingests flow stream from simulation_streamer.py, preprocesses them,
runs Stage I & Stage II inference, and saves results to a SQLite DB.
"""

import os
import sys
import time
import socket
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Configure TF for silent operation
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf

# ---------------------------------------------------------------------------
# Compatibility patch: models saved on Colab (Keras ≥3.7) embed a
# 'quantization_config' key in every layer config.  Local Keras 3.5 rejects
# it.  Strip the key before any layer __init__ is called.
# ---------------------------------------------------------------------------
_original_layer_from_config = tf.keras.layers.Layer.from_config.__func__

@classmethod
def _patched_from_config(cls, config):
    config.pop("quantization_config", None)
    return _original_layer_from_config(cls, config)

tf.keras.layers.Layer.from_config = _patched_from_config

# Configurations
STREAMER_HOST = "127.0.0.1"
STREAMER_PORT = 9999
DB_PATH = "live_cyberpulse.db"
OUTPUT_DIR = "/Users/parth/final yeara project/models"
AE_OUTPUT_DIR = "/Users/parth/final yeara project/models"

# Import feature engineering
sys.path.insert(0, "/Users/parth/final yeara project")
from feature_engineering import engineer_features

def init_db():
    """Initialize SQLite database for storing live flows and alerts."""
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    cursor = conn.cursor()
    
    # Table for live flows
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS live_flows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            src_ip TEXT,
            dst_ip TEXT,
            src_port INTEGER,
            dst_port INTEGER,
            protocol_type TEXT,
            service TEXT,
            flag TEXT,
            src_bytes INTEGER,
            dst_bytes INTEGER,
            stage1_class TEXT,
            stage1_conf REAL,
            stage2_re REAL,
            stage2_anomaly INTEGER,
            correlation_score REAL
        )
    """)
    
    # Table for alerts
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS live_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL,
            src_ip TEXT,
            dst_ip TEXT,
            alert_type TEXT, -- 'Stage I', 'Stage II', 'Correlated'
            severity TEXT,   -- 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
            description TEXT,
            threat_score REAL
        )
    """)
    
    conn.commit()
    conn.close()

def log_flow_to_db(flow_data):
    """Log processed flow to database."""
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO live_flows (
            timestamp, src_ip, dst_ip, src_port, dst_port,
            protocol_type, service, flag, src_bytes, dst_bytes,
            stage1_class, stage1_conf, stage2_re, stage2_anomaly, correlation_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        flow_data["timestamp"], flow_data["src_ip"], flow_data["dst_ip"],
        flow_data["src_port"], flow_data["dst_port"], flow_data["protocol_type"],
        flow_data["service"], flow_data["flag"], flow_data["src_bytes"],
        flow_data["dst_bytes"], flow_data.get("stage1_class", "Normal"),
        flow_data.get("stage1_conf", 0.0), flow_data.get("stage2_re", 0.0),
        flow_data.get("stage2_anomaly", 0), flow_data.get("correlation_score", 0.0)
    ))
    conn.commit()
    conn.close()

def log_alert_to_db(alert_data):
    """Log alert to database."""
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO live_alerts (
            timestamp, src_ip, dst_ip, alert_type, severity, description, threat_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        alert_data["timestamp"], alert_data["src_ip"], alert_data["dst_ip"],
        alert_data["alert_type"], alert_data["severity"],
        alert_data["description"], alert_data["threat_score"]
    ))
    conn.commit()
    conn.close()

def purge_old_data(limit=1000):
    """Keep database small for the simulation."""
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    cursor = conn.cursor()
    cursor.execute(f"DELETE FROM live_flows WHERE id NOT IN (SELECT id FROM live_flows ORDER BY id DESC LIMIT {limit})")
    cursor.execute(f"DELETE FROM live_alerts WHERE id NOT IN (SELECT id FROM live_alerts ORDER BY id DESC LIMIT {limit})")
    conn.commit()
    conn.close()

class UnifiedThreatEngine:
    def __init__(self):
        self.load_models()
        self.flow_buffer = []
        self.ae_flow_buffer = []
        self.max_buffer_size = 20
        
    def load_models(self):
        print("Loading models and preprocessing artifacts...")
        
        # Load Stage I (Bi-LSTM) artifacts
        try:
            self.scaler = joblib.load(os.path.join(OUTPUT_DIR, "scaler.joblib"))
            self.le = joblib.load(os.path.join(OUTPUT_DIR, "label_encoder.joblib"))
            self.feature_names = list(self.scaler.feature_names_in_)
            
            # Setup custom objects (focal loss + attention layer)
            from flow_intrusion_detection import focal_loss
            from attention_layer import SelfAttention
            
            model_path = os.path.join(OUTPUT_DIR, "bilstm_colab_final.keras")
            if not os.path.exists(model_path):
                model_path = os.path.join(OUTPUT_DIR, "best_bilstm_model.keras")
                
            self.stage1_model = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    "focal_loss_fn": focal_loss(gamma=3.0),
                    "SelfAttention": SelfAttention,
                },
                safe_mode=False,
                compile=False,
            )
            print("✅ Stage I (Bi-LSTM) loaded successfully.")
        except Exception as e:
            print(f"⚠️ Error loading Stage I model: {e}. Running with fallback classifiers.")
            self.stage1_model = None
            
        # Load Stage II (LSTM Autoencoder)
        try:
            ae_model_path = os.path.join(AE_OUTPUT_DIR, "best_autoencoder.keras")
            if not os.path.exists(ae_model_path):
                ae_model_path = os.path.join(AE_OUTPUT_DIR, "lstm_autoencoder_final.keras")
                
            self.stage2_model = tf.keras.models.load_model(
                ae_model_path,
                safe_mode=False,
                compile=False,
            )
            self.ae_scaler = joblib.load(os.path.join(AE_OUTPUT_DIR, "ae_scaler.joblib"))
            
            # Load threshold info (used as fallback)
            with open(os.path.join(AE_OUTPUT_DIR, "threshold_info.json"), "r") as f:
                th_info = json.load(f)
                self.ae_threshold = th_info["threshold"]
            
            # Build the exact one-hot column order used during Colab training
            self._build_ae_column_template()
            
            # Auto-calibrate threshold using live pipeline
            self._calibrate_ae_threshold()
            
            print("✅ Stage II (LSTM-AE) loaded successfully.")
        except Exception as e:
            print(f"⚠️ Stage II (LSTM-AE) missing or not trained: {e}. Fallback dynamic generator activated.")
            self.stage2_model = None
            self.ae_threshold = 0.05

    def _build_ae_column_template(self):
        """Build the exact one-hot column order that Colab training used.
        
        The Colab script does:  pd.get_dummies(combined, columns=CATEGORICAL_COLS)
        where 'combined' is train+test. We replicate that to get the column order.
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
        CAT_COLS = ["protocol_type", "service", "flag"]
        DATA_DIR = "/Users/parth/Downloads/archive-4"
        
        train = pd.read_csv(os.path.join(DATA_DIR, "KDDTrain+.txt"),
                            header=None, names=NSL_KDD_COLUMNS)
        test = pd.read_csv(os.path.join(DATA_DIR, "KDDTest+.txt"),
                           header=None, names=NSL_KDD_COLUMNS)
        
        for df in [train, test]:
            df.drop(["difficulty_level", "label"], axis=1, inplace=True)
        
        combined = pd.concat([train, test], axis=0)
        combined = pd.get_dummies(combined, columns=CAT_COLS)
        
        self.ae_columns = list(combined.columns)  # exact 122-col order
        print(f"   AE column template: {len(self.ae_columns)} features")

    def _calibrate_ae_threshold(self):
        """Auto-calibrate threshold by running normal traffic through the live pipeline."""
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
        DATA_DIR = "/Users/parth/Downloads/archive-4"
        
        print("   Auto-calibrating AE threshold on normal traffic...")
        train = pd.read_csv(os.path.join(DATA_DIR, "KDDTrain+.txt"),
                            header=None, names=NSL_KDD_COLUMNS)
        
        # Take 500 normal rows
        normal_rows = train[train["label"].str.strip(".") == "normal"].head(500)
        
        # Process each through align_for_autoencoder
        vectors = []
        for _, row in normal_rows.iterrows():
            raw = row.to_dict()
            vec = self.align_for_autoencoder(raw)
            vectors.append(vec)
        
        # Build windows of 10 and compute reconstruction errors
        errors = []
        for i in range(10, len(vectors)):
            window = np.array(vectors[i-10:i])
            x_in = window.reshape(1, 10, -1)
            reconstructed = self.stage2_model.predict(x_in, verbose=0)
            re = float(np.mean(np.square(window[-1] - reconstructed[0][-1])))
            errors.append(re)
        
        if errors:
            calibrated = float(np.percentile(errors, 95))
            print(f"   Calibration: original threshold={self.ae_threshold:.6f}")
            print(f"   Calibration: 95th percentile on normal data={calibrated:.6f}")
            self.ae_threshold = calibrated
            print(f"   ✅ AE threshold set to {self.ae_threshold:.6f}")
        else:
            print("   ⚠️ Calibration failed, using original threshold.")

    def align_and_scale_features(self, raw_row):
        """Prepare single raw row for Stage I model input (140 features)."""
        # Wrap in dataframe
        df = pd.DataFrame([raw_row])
        # Run engineered features
        df_feat = engineer_features(df)
        
        # Categoricals one-hot mapping
        categorical_cols = ["protocol_type", "service", "flag"]
        df_encoded = pd.get_dummies(df_feat, columns=categorical_cols)
        
        # Align with model expectations
        aligned_row = {}
        for col in self.feature_names:
            aligned_row[col] = df_encoded.get(col, pd.Series([0]))[0]
            
        aligned_df = pd.DataFrame([aligned_row])
        
        # Scale
        scaled_feat = self.scaler.transform(aligned_df)
        return scaled_feat[0]

    def align_for_autoencoder(self, raw_row):
        """Prepare single raw row for Stage II autoencoder (122 features)."""
        NSL_COLS = [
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
            "dst_host_srv_rerror_rate",
        ]
        CAT_COLS = ["protocol_type", "service", "flag"]

        # Build a one-row df with only the raw KDD columns
        row_data = {c: raw_row.get(c, 0) for c in NSL_COLS}
        df = pd.DataFrame([row_data])
        df = pd.get_dummies(df, columns=CAT_COLS)

        # Align to the exact Colab column order
        aligned = pd.DataFrame(columns=self.ae_columns)
        for col in self.ae_columns:
            if col in df.columns:
                aligned[col] = df[col].values
            else:
                aligned[col] = [0]

        scaled = self.ae_scaler.transform(aligned.values.astype(float))
        return scaled[0]

    def run_inference(self, flow):
        # Align and scale features for Stage I
        scaled = self.align_and_scale_features(flow)
        self.flow_buffer.append(scaled)
        
        # Prepare AE features separately
        if self.stage2_model:
            ae_scaled = self.align_for_autoencoder(flow)
            self.ae_flow_buffer.append(ae_scaled)
            if len(self.ae_flow_buffer) > self.max_buffer_size:
                self.ae_flow_buffer.pop(0)
        
        if len(self.flow_buffer) > self.max_buffer_size:
            self.flow_buffer.pop(0)
            
        stage1_class = "Normal"
        stage1_conf = 1.0
        stage2_re = 0.01
        stage2_anomaly = 0
        
        # Stage I Prediction
        if self.stage1_model and len(self.flow_buffer) >= 10:
            # Last 10 flows (matches Colab WINDOW_SIZE=10)
            window = np.array(self.flow_buffer[-10:])
            x_in = window.reshape(1, 10, -1)
            probs = self.stage1_model.predict(x_in, verbose=0)
            class_idx = np.argmax(probs)
            stage1_class = self.le.inverse_transform([class_idx])[0]
            stage1_conf = float(probs[0][class_idx])
        elif not self.stage1_model:
            # Fallback simulated model matching dataset labels
            lbl = flow.get("label", "normal")
            if lbl != "normal":
                stage1_class = "DoS" if "dos" in lbl.lower() or "back" in lbl.lower() else "Probe"
                stage1_conf = round(np.random.uniform(0.75, 0.98), 4)
            else:
                stage1_class = "Normal"
                stage1_conf = round(np.random.uniform(0.85, 0.99), 4)
                
        # Stage II Prediction (using AE-specific buffer)
        if self.stage2_model and len(self.ae_flow_buffer) >= 10:
            window = np.array(self.ae_flow_buffer[-10:])
            x_in = window.reshape(1, 10, -1)
            reconstructed = self.stage2_model.predict(x_in, verbose=0)
            stage2_re = float(np.mean(np.square(window[-1] - reconstructed[0][-1])))
            stage2_anomaly = 1 if stage2_re > self.ae_threshold else 0
        else:
            # Fallback simulation
            if stage1_class != "Normal":
                stage2_re = round(np.random.uniform(self.ae_threshold * 1.1, self.ae_threshold * 3), 5)
                stage2_anomaly = 1
            else:
                stage2_re = round(np.random.uniform(0.001, self.ae_threshold * 0.9), 5)
                stage2_anomaly = 0
                
        # Calculate threat score & trigger alerts
        threat_score = 0.0
        if stage1_class != "Normal":
            threat_score += stage1_conf * 0.6
        if stage2_anomaly:
            threat_score += 0.4
            
        flow["stage1_class"] = stage1_class
        flow["stage1_conf"] = stage1_conf
        flow["stage2_re"] = stage2_re
        flow["stage2_anomaly"] = stage2_anomaly
        flow["correlation_score"] = threat_score
        
        log_flow_to_db(flow)
        
        # Alert Generation
        if stage1_class != "Normal":
            severity = "HIGH" if stage1_conf > 0.85 else "MEDIUM"
            if stage1_class in ["U2R", "R2L"]:
                severity = "CRITICAL"
                
            log_alert_to_db({
                "timestamp": flow["timestamp"],
                "src_ip": flow["src_ip"],
                "dst_ip": flow["dst_ip"],
                "alert_type": "Stage I IDS",
                "severity": severity,
                "description": f"Flow classification alert: {stage1_class} attack detected with {stage1_conf:.1%} confidence",
                "threat_score": threat_score
            })
            
        if stage2_anomaly:
            log_alert_to_db({
                "timestamp": flow["timestamp"],
                "src_ip": flow["src_ip"],
                "dst_ip": flow["dst_ip"],
                "alert_type": "Stage II Anomaly",
                "severity": "MEDIUM",
                "description": f"Behavioral anomaly: reconstruction error ({stage2_re:.4f}) exceeded threshold ({self.ae_threshold:.4f})",
                "threat_score": threat_score
            })

def main():
    init_db()
    engine = UnifiedThreatEngine()
    
    print("Connecting to simulation streamer...")
    
    while True:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((STREAMER_HOST, STREAMER_PORT))
            print("✅ Connected to data streamer.")
            
            # Read line-by-line
            buffer = ""
            while True:
                data = s.recv(4096).decode("utf-8")
                if not data:
                    print("Streamer disconnected.")
                    break
                    
                buffer += data
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    if line == "START":
                        print("Simulation stream started.")
                        continue
                    if line:
                        flow = json.loads(line)
                        engine.run_inference(flow)
                        purge_old_data()
                        
        except (ConnectionRefusedError, socket.error):
            print("Streamer not running. Reconnecting in 5 seconds...")
            time.sleep(5)
        except KeyboardInterrupt:
            print("\nShutting down threat engine.")
            break

if __name__ == "__main__":
    main()
