#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# CyberPulseAI — Attack Demonstration Script
# ═══════════════════════════════════════════════════════════════
# 
# Run this script in a SEPARATE terminal while run_live_demo.py
# (or run_simulation.py) is running. It generates real attack
# traffic that the CyberPulseAI pipeline will detect and display
# on the dashboard.
#
# Prerequisites:
#   brew install nmap    (macOS)
#   sudo apt install nmap (Linux)
#
# Usage:
#   chmod +x attack_demo.sh
#   ./attack_demo.sh
#
# ═══════════════════════════════════════════════════════════════

echo "═══════════════════════════════════════════════════════════"
echo "🔴 CYBERPULSE AI — ATTACK DEMONSTRATION SCRIPT"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "This script generates real attack traffic patterns that"
echo "CyberPulseAI will detect in real-time on the dashboard."
echo ""
echo "Make sure run_live_demo.py is running in another terminal!"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Get the default gateway IP (router)
GATEWAY=$(route -n get default 2>/dev/null | grep gateway | awk '{print $2}')
if [ -z "$GATEWAY" ]; then
    GATEWAY="192.168.1.1"
fi

echo "🎯 Target: $GATEWAY (default gateway / router)"
echo ""

# Check if nmap is installed
if ! command -v nmap &> /dev/null; then
    echo "❌ nmap is not installed."
    echo "   Install with: brew install nmap"
    echo ""
    echo "Falling back to basic port scan with netcat..."
    echo ""
    
    echo "═══════════════════════════════════════════════════════"
    echo "Phase 1: TCP Connect Scan (netcat-based)"
    echo "═══════════════════════════════════════════════════════"
    for port in 22 80 443 8080 21 23 25 53 110 143; do
        echo "  Scanning port $port..."
        nc -z -w 1 "$GATEWAY" "$port" 2>/dev/null
        if [ $? -eq 0 ]; then
            echo "    ✅ Port $port: OPEN"
        else
            echo "    ❌ Port $port: CLOSED/FILTERED"
        fi
        sleep 0.3
    done
    
    echo ""
    echo "═══════════════════════════════════════════════════════"
    echo "Phase 2: Rapid Connection Flood (DoS simulation)"
    echo "═══════════════════════════════════════════════════════"
    echo "  Sending 50 rapid TCP SYN probes..."
    for i in $(seq 1 50); do
        nc -z -w 1 "$GATEWAY" 80 2>/dev/null &
    done
    wait
    echo "  ✅ Flood complete."
    
    echo ""
    echo "═══════════════════════════════════════════════════════"
    echo "✅ Attack demo complete! Check the dashboard for alerts."
    echo "═══════════════════════════════════════════════════════"
    exit 0
fi

# ─── Phase 1: SYN Stealth Scan (Probe Attack) ───
echo "═══════════════════════════════════════════════════════════"
echo "Phase 1/3: SYN Stealth Scan (Probe / Reconnaissance)"
echo "  This mimics an attacker scanning for open services."
echo "  Stage I should classify this as: Probe"
echo "═══════════════════════════════════════════════════════════"
echo ""
sudo nmap -sS -T4 --top-ports 20 "$GATEWAY" 2>/dev/null || \
nmap -sT -T4 --top-ports 20 "$GATEWAY" 2>/dev/null
echo ""
echo "  ✅ Phase 1 complete. Check dashboard for Probe alerts!"
echo ""
sleep 3

# ─── Phase 2: Service Version Detection (Deeper Probe) ───
echo "═══════════════════════════════════════════════════════════"
echo "Phase 2/3: Service Version Detection (Deep Probe)"
echo "  This mimics an attacker fingerprinting server software."
echo "  Stage I should classify this as: Probe"
echo "  Stage II should flag behavioral anomaly (unusual patterns)"
echo "═══════════════════════════════════════════════════════════"
echo ""
nmap -sV --top-ports 10 "$GATEWAY" 2>/dev/null
echo ""
echo "  ✅ Phase 2 complete. Check dashboard for anomaly alerts!"
echo ""
sleep 3

# ─── Phase 3: Rapid SYN Flood (DoS Simulation) ───
echo "═══════════════════════════════════════════════════════════"
echo "Phase 3/3: Rapid Connection Flood (DoS Simulation)"
echo "  This generates a burst of rapid TCP connections to"
echo "  simulate a Denial-of-Service attack pattern."
echo "  Stage I should classify this as: DoS"
echo "  GAT should flag the target node as compromised (red)"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "  Sending 100 rapid TCP connections to port 80..."
for i in $(seq 1 100); do
    nc -z -w 1 "$GATEWAY" 80 2>/dev/null &
    if [ $((i % 10)) -eq 0 ]; then
        echo "    Sent $i/100 connections..."
    fi
done
wait
echo ""
echo "  ✅ Phase 3 complete."

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "🟢 ATTACK DEMO COMPLETE"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "  Check the CyberPulseAI dashboard at:"
echo "  👉 http://127.0.0.1:5000"
echo ""
echo "  You should see:"
echo "  • Stage I alerts for Probe and DoS attacks"
echo "  • Stage II behavioral anomaly spikes"
echo "  • GAT topology map showing red glowing nodes"
echo "═══════════════════════════════════════════════════════════"
