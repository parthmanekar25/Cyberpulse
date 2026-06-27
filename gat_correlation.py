"""
CyberPulseAI — Heterogeneous Neural Correlation Engine (GAT)
Constructs a network communication graph from live flows and applies
Graph Attention message passing to correlate threats across hosts (e.g. lateral movement).
"""

import sqlite3
import numpy as np
import time

DB_PATH = "live_cyberpulse.db"

# Try importing torch, otherwise fallback to custom numpy GAT
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

class GATCorrelation:
    def __init__(self, in_features=4, out_features=4):
        self.in_features = in_features
        self.out_features = out_features
        
        # Initialize GAT parameters (W projection and attention vector a)
        np.random.seed(42)
        self.W = np.random.randn(in_features, out_features) * 0.1
        self.a = np.random.randn(2 * out_features, 1) * 0.1
        
        if HAS_TORCH:
            class TorchGAT(nn.Module):
                def __init__(self, inf, outf):
                    super().__init__()
                    self.W = nn.Parameter(torch.randn(inf, outf) * 0.1)
                    self.a = nn.Parameter(torch.randn(2 * outf, 1) * 0.1)
                    self.leaky_relu = nn.LeakyReLU(0.2)
                def forward(self, h, adj):
                    # h shape: (N, in_features)
                    Wh = torch.mm(h, self.W) # (N, out_features)
                    N = Wh.size(0)
                    
                    # Attention mechanism
                    a_input = torch.cat([Wh.repeat(1, N).view(N * N, -1), Wh.repeat(N, 1)], dim=1).view(N, N, -1)
                    e = self.leaky_relu(torch.matmul(a_input, self.a).squeeze(2))
                    
                    # Masked attention (only connected neighbors)
                    zero_vec = -9e15 * torch.ones_like(e)
                    attention = torch.where(adj > 0, e, zero_vec)
                    attention = F.softmax(attention, dim=1)
                    
                    h_prime = torch.matmul(attention, Wh)
                    return h_prime
            
            self.torch_gat = TorchGAT(in_features, out_features)
            
    def compute_gat_numpy(self, h, adj):
        """Pure NumPy implementation of GAT for environment independence."""
        # Project features: Wh = h * W
        Wh = np.dot(h, self.W) # (N, out_features)
        N = Wh.shape[0]
        
        # Calculate attention scores
        e = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                if adj[i, j] > 0 or i == j: # Self-loop or neighbor
                    # Concatenate projections of node i and node j
                    concat = np.hstack((Wh[i], Wh[j])) # (2*out_features,)
                    # LeakyReLU activation on dot product with attention vector a
                    val = np.dot(concat, self.a.flatten())
                    e[i, j] = val if val > 0 else val * 0.2
                else:
                    e[i, j] = -1e9 # Masked out
                    
        # Softmax over columns
        attention = np.exp(e)
        for i in range(N):
            row_sum = np.sum(attention[i])
            if row_sum > 0:
                attention[i] /= row_sum
                
        # Aggregate features
        h_prime = np.dot(attention, Wh)
        return h_prime

    def build_graph_from_db(self):
        """Query recent database entries and construct adjacency matrix and node features."""
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        cursor = conn.cursor()
        
        # Get flows from the last 2 minutes
        cutoff = time.time() - 120
        cursor.execute("""
            SELECT src_ip, dst_ip, stage1_conf, stage2_anomaly, src_bytes, stage1_class 
            FROM live_flows 
            WHERE timestamp > ?
        """, (cutoff,))
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            return None, None, None
            
        # Get all unique IPs
        ips = list(set([r[0] for r in rows] + [r[1] for r in rows]))
        ip_map = {ip: i for i, ip in enumerate(ips)}
        N = len(ips)
        
        # Initialize node features: [outbound_count, mean_stage1_conf, anomaly_sum, log_bytes]
        # Index: 0 = normal, 1 = malicious weight
        node_stats = {ip: {"out": 0, "s1_conf": 0.0, "s2_anom": 0, "bytes": 0.0, "attacks": 0} for ip in ips}
        adj = np.zeros((N, N))
        
        for src, dst, s1_conf, s2_anom, s_bytes, s1_class in rows:
            i, j = ip_map[src], ip_map[dst]
            adj[i, j] = 1 # Directed communication edge
            
            node_stats[src]["out"] += 1
            node_stats[src]["bytes"] += s_bytes
            if s1_class != "Normal":
                node_stats[src]["s1_conf"] += s1_conf
                node_stats[src]["attacks"] += 1
            node_stats[src]["s2_anom"] += s2_anom
            
        # Build feature matrix
        h = np.zeros((N, 4))
        for ip, stats in node_stats.items():
            idx = ip_map[ip]
            mean_s1 = stats["s1_conf"] / stats["attacks"] if stats["attacks"] > 0 else 0.0
            log_b = np.log1p(stats["bytes"])
            
            h[idx] = [
                stats["out"],
                mean_s1,
                stats["s2_anom"],
                log_b
            ]
            
        # Add self-loops to adjacency
        np.fill_diagonal(adj, 1)
        
        return ips, h, adj

    def run_correlation(self):
        """Execute GAT to calculate risk values."""
        ips, h, adj = self.build_graph_from_db()
        if ips is None or len(ips) == 0:
            return {}
            
        if HAS_TORCH:
            h_tensor = torch.tensor(h, dtype=torch.float32)
            adj_tensor = torch.tensor(adj, dtype=torch.float32)
            with torch.no_grad():
                h_prime = self.torch_gat(h_tensor, adj_tensor).numpy()
        else:
            h_prime = self.compute_gat_numpy(h, adj)
            
        # Calculate final threat score based on GAT output magnitude
        # We take a weighted norm of GAT-transformed features as threat index
        scores = np.linalg.norm(h_prime, axis=1)
        
        # Scale scores to 0.0 - 1.0 range
        if len(scores) > 0:
            s_min, s_max = scores.min(), scores.max()
            if s_max > s_min:
                scores = (scores - s_min) / (s_max - s_min)
            else:
                scores = np.zeros_like(scores)
                
        # Map back to IP
        correlated_threats = {ips[i]: float(scores[i]) for i in range(len(ips))}
        
        # Write GAT correlation scores back to DB for the most recent flow records
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        cursor = conn.cursor()
        for ip, score in correlated_threats.items():
            # Apply to both src and dst IP records
            cursor.execute("""
                UPDATE live_flows 
                SET correlation_score = ? 
                WHERE (src_ip = ? OR dst_ip = ?) AND timestamp > ?
            """, (score, ip, ip, time.time() - 30))
            
            # Generate GAT Correlation alert for critical hosts
            if score > 0.75:
                cursor.execute("""
                    SELECT COUNT(*) FROM live_alerts 
                    WHERE src_ip = ? AND alert_type = 'GAT Correlation' AND timestamp > ?
                """, (ip, time.time() - 60))
                if cursor.fetchone()[0] == 0:
                    cursor.execute("""
                        INSERT INTO live_alerts (timestamp, src_ip, dst_ip, alert_type, severity, description, threat_score)
                        VALUES (?, ?, '', 'GAT Correlation', 'HIGH', ?, ?)
                    """, (
                        time.time(), ip,
                        f"GAT Graph alert: High correlation risk score ({score:.2f}) on host. Graph propagation flags lateral movement risk.",
                        score
                    ))
        conn.commit()
        conn.close()
        
        return correlated_threats

def run_gat_daemon():
    print("Starting GAT Neural Correlation Engine...")
    gat = GATCorrelation()
    while True:
        try:
            threats = gat.run_correlation()
            if threats:
                active_threats = {ip: f"{score:.2f}" for ip, score in threats.items() if score > 0.5}
                if active_threats:
                    print(f"[{time.strftime('%H:%M:%S')}] Active GAT threats: {active_threats}")
            time.sleep(5) # run GAT every 5 seconds
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error in GAT daemon: {e}")
            time.sleep(5)

if __name__ == "__main__":
    run_gat_daemon()
