"""
CyberPulseAI — Real-Time Dashboard Server
Flask web server that pulls data from the live SQLite database and hosts the premium UI.
"""

import os
import sqlite3
import time
from flask import Flask, jsonify, render_template, request

DB_PATH = "live_cyberpulse.db"

app = Flask(__name__, template_folder="templates")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/data")
def get_data():
    if not os.path.exists(DB_PATH):
        return jsonify({
            "status": "error",
            "message": "Database not initialized yet. Please start threat_engine.py first."
        })
        
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    cursor = conn.cursor()
    
    # 1. Fetch live metrics (cumulative totals using MAX of auto-incrementing ID)
    cursor.execute("SELECT MAX(id) FROM live_flows")
    total_flows = cursor.fetchone()[0] or 0
    
    cursor.execute("SELECT MAX(id) FROM live_alerts")
    total_alerts = cursor.fetchone()[0] or 0
    
    # 2. Fetch Stage I distribution (last 100 flows)
    cursor.execute("""
        SELECT stage1_class, COUNT(*) 
        FROM (SELECT stage1_class FROM live_flows ORDER BY id DESC LIMIT 100) 
        GROUP BY stage1_class
    """)
    stage1_rows = cursor.fetchall()
    stage1_dist = {row[0]: row[1] for row in stage1_rows}
    
    # 3. Fetch Stage II anomaly rate (last 100 flows)
    cursor.execute("""
        SELECT SUM(stage2_anomaly), COUNT(*) 
        FROM (SELECT stage2_anomaly FROM live_flows ORDER BY id DESC LIMIT 100)
    """)
    anomaly_sum, buffer_len = cursor.fetchone()
    anomaly_rate = (anomaly_sum / buffer_len) if buffer_len and anomaly_sum else 0.0
    
    # 4. Fetch recent alerts (last 10)
    cursor.execute("""
        SELECT timestamp, src_ip, dst_ip, alert_type, severity, description, threat_score 
        FROM live_alerts 
        ORDER BY id DESC LIMIT 10
    """)
    alert_rows = cursor.fetchall()
    alerts = []
    for row in alert_rows:
        alerts.append({
            "time": time.strftime("%H:%M:%S", time.localtime(row[0])),
            "src_ip": row[1],
            "dst_ip": row[2],
            "type": row[3],
            "severity": row[4],
            "description": row[5],
            "threat_score": round(row[6], 2)
        })
        
    # 5. Fetch graph data (recent flows)
    cursor.execute("""
        SELECT src_ip, dst_ip, stage1_class, stage2_anomaly, correlation_score 
        FROM live_flows 
        ORDER BY id DESC LIMIT 30
    """)
    flow_rows = cursor.fetchall()
    
    # Build unique nodes and edges
    nodes_set = set()
    edges_set = set()
    node_details = {}
    
    for src, dst, s1_class, s2_anom, corr_score in flow_rows:
        nodes_set.add(src)
        nodes_set.add(dst)
        
        # Track highest scores and classifications for each host
        for ip in [src, dst]:
            if ip not in node_details:
                node_details[ip] = {"threat": 0.0, "status": "Normal"}
            if corr_score > node_details[ip]["threat"]:
                node_details[ip]["threat"] = round(corr_score, 2)
            if s1_class != "Normal" and node_details[ip]["status"] == "Normal":
                node_details[ip]["status"] = s1_class
                
        # Deduplicate edges
        edge_key = (src, dst)
        edges_set.add(edge_key)
        
    # Fetch blocked IPs to show mitigation status
    cursor.execute("CREATE TABLE IF NOT EXISTS blocked_ips (ip TEXT PRIMARY KEY, timestamp REAL)")
    cursor.execute("SELECT ip FROM blocked_ips")
    blocked_ips = {r[0] for r in cursor.fetchall()}

    nodes = []
    for ip in nodes_set:
        details = node_details.get(ip, {"threat": 0.0, "status": "Normal"})
        if ip in blocked_ips:
            nodes.append({
                "id": ip,
                "label": f"{ip}\n[QUARANTINED]",
                "threat": 0.0,
                "status": "Quarantined",
                "color": {
                    "background": "#4b5563",
                    "border": "#1f2937",
                    "highlight": {
                        "background": "#6b7280",
                        "border": "#374151"
                    }
                }
            })
        else:
            nodes.append({
                "id": ip,
                "label": ip,
                "threat": details["threat"],
                "status": details["status"]
            })
        
    edges = [{"from": e[0], "to": e[1]} for e in edges_set]
    
    # 6. Fetch recent raw flows for console table (last 15)
    cursor.execute("""
        SELECT timestamp, src_ip, dst_ip, src_port, dst_port, protocol_type, service, stage1_class, stage2_re, correlation_score
        FROM live_flows
        ORDER BY id DESC LIMIT 15
    """)
    raw_flow_rows = cursor.fetchall()
    recent_flows = []
    for r in raw_flow_rows:
        recent_flows.append({
            "time": time.strftime("%H:%M:%S", time.localtime(r[0])),
            "src": f"{r[1]}:{r[3]}",
            "dst": f"{r[2]}:{r[4]}",
            "proto_service": f"{r[5].upper()} / {r[6]}",
            "stage1": r[7],
            "stage2_re": round(r[8], 5),
            "threat": round(r[9], 2)
        })
        
    conn.close()
    
    return jsonify({
        "status": "success",
        "total_flows": total_flows,
        "total_alerts": total_alerts,
        "stage1_dist": stage1_dist,
        "anomaly_rate": round(anomaly_rate, 4),
        "alerts": alerts,
        "recent_flows": recent_flows,
        "graph": {
            "nodes": nodes,
            "edges": edges
        }
    })

@app.route('/api/toggle_mode', methods=['POST'])
def toggle_mode():
    data = request.get_json() or {}
    mode = data.get("mode", "normal")
    try:
        with open("simulation_mode.txt", "w") as f:
            f.write(mode)
        return jsonify({"status": "success", "mode": mode})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/api/get_mode', methods=['GET'])
def get_mode():
    mode = "normal"
    if os.path.exists("simulation_mode.txt"):
        try:
            with open("simulation_mode.txt", "r") as f:
                mode = f.read().strip()
        except Exception:
            pass
    return jsonify({"status": "success", "mode": mode})

@app.route('/api/block_ip', methods=['POST'])
def block_ip():
    data = request.get_json() or {}
    ip = data.get("ip")
    if not ip:
        return jsonify({"status": "error", "message": "IP required"})
    try:
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS blocked_ips (ip TEXT PRIMARY KEY, timestamp REAL)")
        cursor.execute("INSERT OR REPLACE INTO blocked_ips (ip, timestamp) VALUES (?, ?)", (ip, time.time()))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "ip": ip})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    print("Starting CyberPulseAI Dashboard Server on http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=True)
