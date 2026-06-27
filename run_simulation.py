"""
CyberPulseAI — Live Simulation Runner
Launches all simulation pipeline services simultaneously and handles clean shutdown on Ctrl+C.
"""

import sys
import os
import time
import subprocess
import signal

processes = []

def cleanup(sig, frame):
    print("\nStopping all CyberPulseAI simulation services...")
    for p in processes:
        try:
            p.terminate()
            p.wait(timeout=2)
        except Exception:
            pass
    print("✅ All services stopped.")
    sys.exit(0)

# Register signal handler for clean exit
signal.signal(signal.SIGINT, cleanup)

def run_services():
    print("=" * 60)
    print("CYBERPULSE AI — REAL-TIME SIMULATION ORCHESTRATOR")
    print("=" * 60)
    
    # 1. Start Simulation Streamer
    print("1/4 starting: Data Streamer (looping KDDTest+)...")
    p_streamer = subprocess.Popen([sys.executable, "simulation_streamer.py"])
    processes.append(p_streamer)
    time.sleep(1) # wait for port binding
    
    # 2. Start Threat Engine
    print("2/4 starting: Unified Threat Engine (inference)...")
    p_engine = subprocess.Popen([sys.executable, "threat_engine.py"])
    processes.append(p_engine)
    time.sleep(1)
    
    # 3. Start GAT Correlation Daemon
    print("3/4 starting: GAT Correlation Daemon (graph correlation)...")
    p_gat = subprocess.Popen([sys.executable, "gat_correlation.py"])
    processes.append(p_gat)
    time.sleep(1)
    
    # 4. Start Dashboard Web Server
    print("4/4 starting: Dashboard Web Server (port 5001)...")
    p_dash = subprocess.Popen([sys.executable, "dashboard_server.py"])
    processes.append(p_dash)
    
    print("\n" + "=" * 60)
    print("✅ Simulation successfully initialized and running!")
    print("   Open dashboard: http://127.0.0.1:5001")
    print("   Press CTRL+C to stop all services.")
    print("=" * 60)
    
    # Keep main thread alive and monitor processes
    while True:
        for p in processes:
            if p.poll() is not None:
                print(f"⚠️ Warning: A subprocess has exited (code {p.returncode}). Restarting or stopping...")
                cleanup(None, None)
        time.sleep(2)

if __name__ == "__main__":
    run_services()
