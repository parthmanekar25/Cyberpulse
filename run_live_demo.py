"""
CyberPulseAI — Live Capture Demo Runner
========================================
Launches the LIVE packet capture pipeline for real-time presentation demos.
Instead of replaying the KDD dataset, this captures actual network packets
from your machine's interface and runs them through the full detection stack.

Usage:
  sudo python3 run_live_demo.py                    # Uses default interface
  sudo python3 run_live_demo.py --interface en0     # Specify Wi-Fi interface
  sudo python3 run_live_demo.py --mock              # No root needed (simulated packets)

Demo Flow:
  1. Starts packet_capture.py (live Scapy sniffer or mock mode)
  2. Starts threat_engine.py (Stage I + Stage II inference)
  3. Starts gat_correlation.py (Graph Attention Network)
  4. Starts dashboard_server.py (Flask UI on port 5000)
  5. Open http://127.0.0.1:5000 and browse websites to see live alerts!
"""

import sys
import os
import time
import subprocess
import signal
import argparse

processes = []

def cleanup(sig, frame):
    print("\n" + "=" * 60)
    print("Stopping all CyberPulseAI live capture services...")
    for p in processes:
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
    print("✅ All services stopped cleanly.")
    print("=" * 60)
    sys.exit(0)

signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)

def run_live_demo(interface=None, mock=False):
    print("=" * 60)
    print("🔴 CYBERPULSE AI — LIVE CAPTURE DEMO MODE")
    print("=" * 60)
    
    if not mock and os.geteuid() != 0:
        print("\n⚠️  Live packet capture requires root privileges.")
        print("   Run with: sudo python3 run_live_demo.py")
        print("   Or use --mock flag for simulated packets (no root needed).")
        print("\n   Falling back to --mock mode automatically...\n")
        mock = True
    
    # 1. Start Live Packet Capture Engine
    capture_cmd = [sys.executable, "packet_capture.py"]
    if interface:
        capture_cmd += ["--interface", interface]
    if mock:
        capture_cmd += ["--mock"]
    
    mode_label = f"Live Capture (interface: {interface or 'default'})" if not mock else "Simulated Packet Stream"
    print(f"1/4 starting: {mode_label}...")
    p_capture = subprocess.Popen(capture_cmd)
    processes.append(p_capture)
    time.sleep(2)  # Wait for socket binding
    
    # 2. Start Threat Engine
    print("2/4 starting: Unified Threat Engine (Bi-LSTM + Autoencoder)...")
    p_engine = subprocess.Popen([sys.executable, "threat_engine.py"])
    processes.append(p_engine)
    time.sleep(1)
    
    # 3. Start GAT Correlation Daemon
    print("3/4 starting: GAT Neural Correlation Engine...")
    p_gat = subprocess.Popen([sys.executable, "gat_correlation.py"])
    processes.append(p_gat)
    time.sleep(1)
    
    # 4. Start Dashboard Web Server
    print("4/4 starting: Dashboard Visualization Server (port 5001)...")
    p_dash = subprocess.Popen([sys.executable, "dashboard_server.py"])
    processes.append(p_dash)
    
    print("\n" + "=" * 60)
    print("🟢 LIVE CAPTURE DEMO RUNNING!")
    print("=" * 60)
    print(f"   Mode:      {mode_label}")
    print(f"   Dashboard: http://127.0.0.1:5001")
    print()
    print("   💡 DEMO TIPS:")
    print("   • Browse websites to generate normal traffic")
    print("   • Open another terminal and run attack_demo.sh")
    print("     to trigger Nmap scan alerts on the dashboard")
    print("   • Press CTRL+C to stop all services")
    print("=" * 60)
    
    # Keep alive and monitor
    while True:
        for p in processes:
            if p.poll() is not None:
                print(f"⚠️  A subprocess exited (code {p.returncode}).")
                cleanup(None, None)
        time.sleep(2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CyberPulseAI Live Capture Demo")
    parser.add_argument("--interface", type=str, default=None,
                        help="Network interface to capture from (e.g., en0, eth0)")
    parser.add_argument("--mock", action="store_true",
                        help="Use simulated traffic (no root required)")
    args = parser.parse_args()
    
    run_live_demo(interface=args.interface, mock=args.mock)
