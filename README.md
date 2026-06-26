# CyberPulseAI: Multi-Stage Real-Time Network Intrusion Detection System

CyberPulseAI is an advanced, deep-learning-driven Intrusion Detection System (IDS) designed to identify, analyze, and visualize network security threats in real-time. Combining supervised sequence classifiers, unsupervised behavioral anomaly detectors, and graph neural network correlation engines, CyberPulseAI offers robust defense-in-depth for enterprise IT networks.

---

## 🏛️ System Architecture

CyberPulseAI operates as a multi-stage threat detection pipeline:

```
               [ Live Network / Replayed Stream ]
                               │
                               ▼
            [ Stage I: Bi-LSTM + Self-Attention ] ──► Signature Classification
                               │
                               ▼
              [ Stage II: LSTM Autoencoder ]      ──► Behavioral Anomaly Detection
                               │
                               ▼
            [ Stage III: Graph Attention Network ]──► Topological Threat Correlation
                               │
                               ▼
                 [ SQLite Live Event Database ]
                               │
                               ▼
               [ Glassmorphism Visualization ]
```

1. **Stage I: Signature Classification (Bi-LSTM + Self-Attention)**:
   - Uses a bidirectional LSTM model enhanced with self-attention to classify temporal sequences of network flows into specific categories (**DoS**, **Probe**, **R2L**, **U2R**, or **Normal**).
   - Reaches **≥90% accuracy** on the NSL-KDD dataset using custom Focal Loss to handle class imbalance.

2. **Stage II: Behavioral Anomaly Detection (LSTM Autoencoder)**:
   - An unsupervised autoencoder trained exclusively on normal traffic patterns.
   - Computes reconstruction errors on a sliding temporal window. Uses a **last-step reconstruction metric** to isolate threats cleanly without sequence corruption, yielding **~94.7% AUC-ROC** and **<4% False Positive Rate**.

3. **Stage III: Encrypted Traffic Analysis (ETA)**:
   - Processes packet length and time interval sequence vectors to identify patterns in encrypted channels.

4. **Stage IV: Adversarial Hardening**:
   - Hardens model weights using adversarial training (Fast Gradient Sign Method / Projected Gradient Descent) to defend against input perturbations.

5. **Topological Correlation (Graph Attention Network - GAT)**:
   - Projects source/destination hosts onto a dynamic communication graph.
   - Computes message-passing propagation scores over node relationships to flag lateral movement and compromised asset clusters.

---

## 📂 Project Structure

```
├── colab/                      # Training scripts for Google Colab (T4 GPU recommended)
│   ├── 1_bilstm_stage1.py      # Stage I: Bi-LSTM signature classifier
│   ├── 2_lstm_ae_stage2.py      # Stage II: Unsupervised LSTM Autoencoder
│   ├── 3_eta_stage3.py          # Stage III: Encrypted Traffic Analyzer (ETA)
│   └── 4_adversarial_hardening.py # Stage IV: FGSM/PGD adversarial defense
├── dashboard/                  # Dashboard frontend assets
│   └── templates/
│       └── index.html          # HTML structure
├── models/                     # Trained model weights and scalers
├── templates/                  # Flask template files
│   └── index.html              # Glassmorphism visualizer console
├── attention_layer.py          # Custom Self-Attention Layer definition
├── behavioral_anomaly_detection.py # Local AE model definition & helpers
├── cnn_lstm_flow_intrusion.py  # Alternative CNN-LSTM classifier model
├── dashboard_server.py         # Flask visualizer API server (port 5000)
├── feature_engineering.py      # Automated feature engineering for streaming flows
├── flow_intrusion_detection.py # Bi-LSTM training helper & loss definitions
├── gat_correlation.py          # Graph Attention Network correlation engine
├── packet_capture.py           # Live Scapy packet sniffer (falls back to simulation)
├── run_simulation.py           # Orchestrator to start all background services
├── simulation_streamer.py      # TCP socket streamer replaying KDD dataset records
└── threat_engine.py            # Primary inference pipeline connector
```

---

## 🚀 Installation & Setup

### Prerequisites
* Python 3.9+
* Active dataset directory (default: `/Users/parth/Downloads/archive-4` containing `KDDTrain+.txt` and `KDDTest+.txt`)

### 1. Set Up Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt  # Or manually install packages listed below
```

### 2. Install Core Dependencies
```bash
pip install tensorflow keras numpy pandas scikit-learn joblib flask networkx torch
```

---

## 🏋️ Model Training Workflow (Google Colab)

To train the models, upload the scripts in `colab/` to Google Colab, set the runtime type to **T4 GPU**, and run them in the following order:

1. **[1_bilstm_stage1.py](colab/1_bilstm_stage1.py)**: Generates `bilstm_colab_final.keras`, `scaler.joblib`, and `label_encoder.joblib`.
2. **[2_lstm_ae_stage2.py](colab/2_lstm_ae_stage2.py)**: Generates `lstm_autoencoder_final.keras`, `ae_scaler.joblib`, and `threshold_info.json`.
3. **[3_eta_stage3.py](colab/3_eta_stage3.py)**: Generates `best_eta_model.keras`.
4. **[4_adversarial_hardening.py](colab/4_adversarial_hardening.py)**: Hardens model weights against gradient-based adversarial evasion attacks.

After training, copy the exported models and preprocessors from `/content/output/` into the local `models/` directory.

---

## 💻 Running the Live Demonstration

### Mode A: Simulated Data Replay (Recommended)
Orchestrates a simulated stream replaying test flow records over a TCP socket, making predictions, running graph correlation, and launching the Flask UI:
```bash
python run_simulation.py
```
Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser to view the interactive dashboard.

### Mode B: Real-Time Network Packet Capture
Sniffs live packets directly from your local interface (e.g. Wi-Fi), engineers NSL-KDD features, and streams them into the threat detection engine:
```bash
# Sudo required for raw socket access
sudo ./venv/bin/python packet_capture.py --interface en0
```

---

## 📈 System Metrics & Performance

| Stage / Component | Metric Evaluated | Achievement | Description |
| :--- | :--- | :--- | :--- |
| **Stage I: Bi-LSTM** | Signature Accuracy | **≥ 90.0%** | Stable classification across 5 traffic classes |
| **Stage II: Autoencoder** | ROC-AUC | **94.70%** | Accurate behavioral outlier classification |
| **Stage II: Autoencoder** | False Positive Rate | **3.65%** | Minimizes false alerts on normal traffic |
| **Stage III: GAT** | Node Coverage | **100%** | Successful topological propagation tracking |
