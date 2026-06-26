"""
CyberPulseAI — Live Packet Capture & Feature Extraction Engine
============================================================
Purpose: Capture live network traffic, aggregate packets into flows,
         extract NSL-KDD features, and stream them to the Threat Engine.
Usage:
  - Run with root/sudo for live capture: sudo python packet_capture.py --interface en0
  - Run without root for simulation/mock mode: python packet_capture.py --mock
"""

import os
import sys
import time
import socket
import json
import argparse
import threading
import random
from collections import defaultdict

# Flag to check if scapy is available
SCAPY_AVAILABLE = False
try:
    from scapy.all import sniff, IP, TCP, UDP, ICMP, conf
    SCAPY_AVAILABLE = True
except ImportError:
    pass

# Port mapping for services
SERVICE_PORTS = {
    80: "http", 443: "http_443", 21: "ftp", 20: "ftp_data", 25: "smtp",
    110: "pop_3", 143: "imap4", 22: "ssh", 23: "telnet", 53: "domain",
    67: "dhcp", 68: "dhcp", 69: "tftp", 79: "finger", 70: "gopher",
    119: "nntp", 179: "bgp", 389: "ldap", 1521: "oracle", 194: "irc"
}

# Fallback column list matching threat engine alignment
KDD_COLUMNS = [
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
    "dst_host_srv_rerror_rate"
]

class ActiveFlow:
    def __init__(self, src_ip, dst_ip, src_port, dst_port, protocol):
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.src_port = src_port
        self.dst_port = dst_port
        self.protocol = protocol
        self.start_time = time.time()
        self.last_seen = time.time()
        
        self.src_bytes = 0
        self.dst_bytes = 0
        self.packet_count = 0
        
        # TCP states
        self.syn_count = 0
        self.rst_count = 0
        self.fin_count = 0
        self.urg_count = 0
        self.wrong_fragment = 0
        self.established = False
        
    def update(self, packet, direction="src_to_dst"):
        self.last_seen = time.time()
        self.packet_count += 1
        
        # Byte counters
        p_len = len(packet)
        if direction == "src_to_dst":
            self.src_bytes += p_len
        else:
            self.dst_bytes += p_len
            
        # Parse layer flags if TCP
        if packet.haslayer(TCP):
            flags = packet[TCP].flags
            if flags & 0x02:  # SYN
                self.syn_count += 1
            if flags & 0x04:  # RST
                self.rst_count += 1
            if flags & 0x01:  # FIN
                self.fin_count += 1
            if flags & 0x20:  # URG
                self.urg_count += 1
            if flags & 0x10 and self.syn_count > 0:  # ACK after SYN
                self.established = True
                
        # Fragments
        if packet.haslayer(IP) and packet[IP].frag > 0:
            self.wrong_fragment += 1

    def get_duration(self):
        return max(0.0, self.last_seen - self.start_time)

    def get_flag(self):
        """Estimate connection flag state based on standard KDD mapping."""
        if self.protocol != "tcp":
            return "SF"
        if self.rst_count > 0:
            return "REJ" if self.syn_count == 0 else "RSTR"
        if self.fin_count > 0:
            return "SF"
        if self.syn_count > 0 and not self.established:
            return "S0"
        if self.syn_count > 0 and self.established:
            return "S1"
        return "SF"

    def get_service(self):
        """Map destination port to service name."""
        return SERVICE_PORTS.get(self.dst_port, "private")

class LivePacketCaptureEngine:
    def __init__(self, interface=None, host="127.0.0.1", port=9999, mock_mode=False):
        self.interface = interface
        self.host = host
        self.port = port
        self.mock_mode = mock_mode
        self.running = False
        
        self.active_flows = {}
        self.recent_flows = []  # rolling history for stats computation
        self.max_history = 500
        
        self.clients = []
        self.clients_lock = threading.Lock()
        
    def add_client(self, client_sock):
        with self.clients_lock:
            self.clients.append(client_sock)
            client_sock.sendall(b"START\n")
            print(f"  Stream client registered. Total: {len(self.clients)}")

    def remove_client(self, client_sock):
        with self.clients_lock:
            if client_sock in self.clients:
                self.clients.remove(client_sock)
                print(f"  Stream client disconnected. Total: {len(self.clients)}")

    def broadcast_flow(self, flow_data):
        raw_json = json.dumps(flow_data) + "\n"
        raw_bytes = raw_json.encode("utf-8")
        
        disconnected = []
        with self.clients_lock:
            for c in self.clients:
                try:
                    c.sendall(raw_bytes)
                except (socket.error, BrokenPipeError):
                    disconnected.append(c)
                    
            for c in disconnected:
                if c in self.clients:
                    self.clients.remove(c)
        if disconnected:
            print(f"  Cleaned up {len(disconnected)} disconnected clients.")

    def process_packet(self, packet):
        """Sniff callback to process a single packet."""
        if not packet.haslayer(IP):
            return
            
        ip_layer = packet[IP]
        src_ip = ip_layer.src
        dst_ip = ip_layer.dst
        proto_num = ip_layer.proto
        
        # Resolve ports & protocol names
        src_port, dst_port = 0, 0
        protocol_name = "other"
        
        if proto_num == 6 and packet.haslayer(TCP):
            protocol_name = "tcp"
            src_port = packet[TCP].sport
            dst_port = packet[TCP].dport
        elif proto_num == 17 and packet.haslayer(UDP):
            protocol_name = "udp"
            src_port = packet[UDP].sport
            dst_port = packet[UDP].dport
        elif proto_num == 1 and packet.haslayer(ICMP):
            protocol_name = "icmp"
            
        # Unique flow keys (forward and backward directions)
        flow_key = (src_ip, dst_ip, src_port, dst_port, protocol_name)
        reverse_key = (dst_ip, src_ip, dst_port, src_port, protocol_name)
        
        if flow_key in self.active_flows:
            self.active_flows[flow_key].update(packet, "src_to_dst")
        elif reverse_key in self.active_flows:
            self.active_flows[reverse_key].update(packet, "dst_to_src")
        else:
            # Create a new active flow
            new_flow = ActiveFlow(src_ip, dst_ip, src_port, dst_port, protocol_name)
            new_flow.update(packet, "src_to_dst")
            self.active_flows[flow_key] = new_flow
            
        # Periodic cleanup of expired or completed flows
        self.cleanup_expired_flows()

    def cleanup_expired_flows(self):
        now = time.time()
        expired_keys = []
        
        for k, flow in self.active_flows.items():
            # TCP connection is closed/reset or idle for 15s, UDP/ICMP idle for 10s
            is_tcp_finished = flow.protocol == "tcp" and (flow.fin_count >= 2 or flow.rst_count > 0)
            idle_timeout = 15.0 if flow.protocol == "tcp" else 10.0
            
            if is_tcp_finished or (now - flow.last_seen > idle_timeout):
                expired_keys.append(k)
                
        for k in expired_keys:
            flow = self.active_flows.pop(k)
            flow_features = self.extract_features_from_flow(flow)
            self.broadcast_flow(flow_features)
            
            # Store in rolling history for window statistics
            self.recent_flows.append(flow_features)
            if len(self.recent_flows) > self.max_history:
                self.recent_flows.pop(0)

    def extract_features_from_flow(self, flow):
        """Converts completed flow stats to the full 41-feature NSL-KDD format."""
        now = time.time()
        duration = flow.get_duration()
        service = flow.get_service()
        flag = flow.get_flag()
        
        # Basic features
        features = {
            "timestamp": now,
            "src_ip": flow.src_ip,
            "dst_ip": flow.dst_ip,
            "src_port": flow.src_port,
            "dst_port": flow.dst_port,
            "duration": round(duration, 4),
            "protocol_type": flow.protocol,
            "service": service,
            "flag": flag,
            "src_bytes": flow.src_bytes,
            "dst_bytes": flow.dst_bytes,
            "land": 1 if (flow.src_ip == flow.dst_ip and flow.src_port == flow.dst_port) else 0,
            "wrong_fragment": flow.wrong_fragment,
            "urgent": flow.urg_count,
            "hot": 0,
            "num_failed_logins": 0,
            "logged_in": 1 if (flow.protocol == "tcp" and flow.dst_port in [80, 443, 22, 23] and flow.established) else 0,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
        }
        
        # Calculate time-based window statistics (last 2 seconds)
        window_flows = [f for f in self.recent_flows if now - f["timestamp"] <= 2.0]
        same_host = [f for f in window_flows if f["dst_ip"] == flow.dst_ip]
        same_srv = [f for f in window_flows if f["service"] == service]
        
        features["count"] = len(same_host)
        features["srv_count"] = len(same_srv)
        
        # Error rate approximations
        features["serror_rate"] = round(sum(1 for f in same_host if f["flag"] == "S0") / (len(same_host) + 1e-5), 2)
        features["srv_serror_rate"] = round(sum(1 for f in same_srv if f["flag"] == "S0") / (len(same_srv) + 1e-5), 2)
        features["rerror_rate"] = round(sum(1 for f in same_host if f["flag"] in ["REJ", "RSTR"]) / (len(same_host) + 1e-5), 2)
        features["srv_rerror_rate"] = round(sum(1 for f in same_srv if f["flag"] in ["REJ", "RSTR"]) / (len(same_srv) + 1e-5), 2)
        
        # Same/diff rates
        features["same_srv_rate"] = round(sum(1 for f in same_host if f["service"] == service) / (len(same_host) + 1e-5), 2)
        features["diff_srv_rate"] = round(sum(1 for f in same_host if f["service"] != service) / (len(same_host) + 1e-5), 2)
        features["srv_diff_host_rate"] = round(sum(1 for f in same_srv if f["dst_ip"] != flow.dst_ip) / (len(same_srv) + 1e-5), 2)
        
        # Host-based window statistics (last 100 connections to same host)
        host_history = [f for f in self.recent_flows if f["dst_ip"] == flow.dst_ip][-100:]
        srv_history = [f for f in self.recent_flows if f["service"] == service][-100:]
        
        features["dst_host_count"] = len(host_history)
        features["dst_host_srv_count"] = sum(1 for f in host_history if f["service"] == service)
        
        features["dst_host_same_srv_rate"] = round(sum(1 for f in host_history if f["service"] == service) / (len(host_history) + 1e-5), 2)
        features["dst_host_diff_srv_rate"] = round(sum(1 for f in host_history if f["service"] != service) / (len(host_history) + 1e-5), 2)
        features["dst_host_same_src_port_rate"] = round(sum(1 for f in host_history if f["src_port"] == flow.src_port) / (len(host_history) + 1e-5), 2)
        features["dst_host_srv_diff_host_rate"] = round(sum(1 for f in srv_history if f["dst_ip"] != flow.dst_ip) / (len(srv_history) + 1e-5), 2)
        features["dst_host_serror_rate"] = round(sum(1 for f in host_history if f["flag"] == "S0") / (len(host_history) + 1e-5), 2)
        features["dst_host_srv_serror_rate"] = round(sum(1 for f in srv_history if f["flag"] == "S0") / (len(srv_history) + 1e-5), 2)
        features["dst_host_rerror_rate"] = round(sum(1 for f in host_history if f["flag"] in ["REJ", "RSTR"]) / (len(host_history) + 1e-5), 2)
        features["dst_host_srv_rerror_rate"] = round(sum(1 for f in srv_history if f["flag"] in ["REJ", "RSTR"]) / (len(srv_history) + 1e-5), 2)
        
        # Fallback fields ensuring alignment
        for col in KDD_COLUMNS:
            if col not in features:
                features[col] = 0
                
        return features

    def run_scapy_sniffer(self):
        """Starts real packet capture."""
        print(f"[*] Starting live packet capture on interface '{self.interface or 'default'}'...")
        try:
            sniff_args = {"prn": self.process_packet, "store": 0}
            if self.interface:
                sniff_args["iface"] = self.interface
            sniff(**sniff_args)
        except Exception as e:
            print(f"[!] Scapy sniffer failed: {e}. Check root/sudo privileges.")
            print("[*] Switching to Dynamic Simulation Mode...")
            self.mock_mode = True
            self.run_simulated_sniffer()

    def run_simulated_sniffer(self):
        """Simulates traffic dynamically based on typical server traffic and mock anomalies."""
        print("[*] Starting Simulated Network Packet Streamer...")
        mock_ips = [f"192.168.1.{i}" for i in range(10, 100)]
        external_ips = [f"198.51.100.{i}" for i in range(1, 20)]
        servers = ["10.0.0.10", "10.0.0.20", "10.0.0.30"]
        services = ["http", "http_443", "ssh", "smtp", "dns", "private"]
        
        while self.running:
            # Generate normal vs mock attack traffic
            is_anomaly = random.random() < 0.15
            proto = random.choice(["tcp", "tcp", "udp", "icmp"])
            
            if is_anomaly:
                src = random.choice(external_ips)
                dst = random.choice(servers)
                service = random.choice(["ssh", "private", "http"])
                flag = random.choice(["S0", "REJ", "RSTR"])
                duration = random.uniform(0.1, 8.5)
                src_bytes = random.randint(10000, 500000)
                dst_bytes = random.randint(0, 1000)
            else:
                src = random.choice(mock_ips)
                dst = random.choice(servers + external_ips)
                service = random.choice(services)
                flag = "SF"
                duration = random.uniform(0.01, 1.2)
                src_bytes = random.randint(100, 4000)
                dst_bytes = random.randint(200, 15000)
                
            sport = random.randint(32768, 61000)
            dport = 80 if service == "http" else (443 if service == "http_443" else (22 if service == "ssh" else random.choice([80, 443, 22, 53])))
            
            # Form flow representation
            now = time.time()
            flow_features = {
                "timestamp": now,
                "src_ip": src,
                "dst_ip": dst,
                "src_port": sport,
                "dst_port": dport,
                "duration": round(duration, 4),
                "protocol_type": proto,
                "service": service,
                "flag": flag,
                "src_bytes": src_bytes,
                "dst_bytes": dst_bytes,
                "land": 0,
                "wrong_fragment": 0,
                "urgent": 0,
                "hot": 0,
                "num_failed_logins": 0,
                "logged_in": 1 if flag == "SF" and service in ["http", "http_443"] else 0,
                "num_compromised": 0,
                "root_shell": 0,
                "su_attempted": 0,
                "num_root": 0,
                "num_file_creations": 0,
                "num_shells": 0,
                "num_access_files": 0,
                "num_outbound_cmds": 0,
                "is_host_login": 0,
                "is_guest_login": 0,
            }
            
            # Add sliding statistics
            self.recent_flows.append(flow_features)
            if len(self.recent_flows) > self.max_history:
                self.recent_flows.pop(0)
                
            window_flows = [f for f in self.recent_flows if now - f["timestamp"] <= 2.0]
            same_host = [f for f in window_flows if f["dst_ip"] == dst]
            same_srv = [f for f in window_flows if f["service"] == service]
            
            flow_features["count"] = len(same_host)
            flow_features["srv_count"] = len(same_srv)
            flow_features["serror_rate"] = round(sum(1 for f in same_host if f["flag"] == "S0") / (len(same_host) + 1e-5), 2)
            flow_features["srv_serror_rate"] = round(sum(1 for f in same_srv if f["flag"] == "S0") / (len(same_srv) + 1e-5), 2)
            flow_features["rerror_rate"] = round(sum(1 for f in same_host if f["flag"] in ["REJ", "RSTR"]) / (len(same_host) + 1e-5), 2)
            flow_features["srv_rerror_rate"] = round(sum(1 for f in same_srv if f["flag"] in ["REJ", "RSTR"]) / (len(same_srv) + 1e-5), 2)
            flow_features["same_srv_rate"] = round(sum(1 for f in same_host if f["service"] == service) / (len(same_host) + 1e-5), 2)
            flow_features["diff_srv_rate"] = round(sum(1 for f in same_host if f["service"] != service) / (len(same_host) + 1e-5), 2)
            flow_features["srv_diff_host_rate"] = round(sum(1 for f in same_srv if f["dst_ip"] != dst) / (len(same_srv) + 1e-5), 2)
            
            # Host-based stats
            host_hist = [f for f in self.recent_flows if f["dst_ip"] == dst][-100:]
            srv_hist = [f for f in self.recent_flows if f["service"] == service][-100:]
            
            flow_features["dst_host_count"] = len(host_hist)
            flow_features["dst_host_srv_count"] = sum(1 for f in host_hist if f["service"] == service)
            flow_features["dst_host_same_srv_rate"] = round(sum(1 for f in host_hist if f["service"] == service) / (len(host_hist) + 1e-5), 2)
            flow_features["dst_host_diff_srv_rate"] = round(sum(1 for f in host_hist if f["service"] != service) / (len(host_hist) + 1e-5), 2)
            flow_features["dst_host_same_src_port_rate"] = round(sum(1 for f in host_hist if f["src_port"] == sport) / (len(host_hist) + 1e-5), 2)
            flow_features["dst_host_srv_diff_host_rate"] = round(sum(1 for f in srv_hist if f["dst_ip"] != dst) / (len(srv_hist) + 1e-5), 2)
            flow_features["dst_host_serror_rate"] = round(sum(1 for f in host_hist if f["flag"] == "S0") / (len(host_hist) + 1e-5), 2)
            flow_features["dst_host_srv_serror_rate"] = round(sum(1 for f in srv_hist if f["flag"] == "S0") / (len(srv_hist) + 1e-5), 2)
            flow_features["dst_host_rerror_rate"] = round(sum(1 for f in host_hist if f["flag"] in ["REJ", "RSTR"]) / (len(host_hist) + 1e-5), 2)
            flow_features["dst_host_srv_rerror_rate"] = round(sum(1 for f in srv_hist if f["flag"] in ["REJ", "RSTR"]) / (len(srv_hist) + 1e-5), 2)
            
            # Align format
            for col in KDD_COLUMNS:
                if col not in flow_features:
                    flow_features[col] = 0
                    
            self.broadcast_flow(flow_features)
            time.sleep(random.uniform(0.5, 2.5))

    def start(self):
        self.running = True
        
        # Start TCP Socket Server to listen for connections from threat_engine
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(5)
        
        print(f"[*] Packet Capture server listening on {self.host}:{self.port}")
        
        # Client listener thread
        def accept_clients():
            while self.running:
                try:
                    c, addr = self.server_sock.sock.accept() if hasattr(self.server_sock, "sock") else self.server_sock.accept()
                    print(f"[*] Client connected to capture stream: {addr}")
                    self.add_client(c)
                except socket.error:
                    break
        
        self.client_thread = threading.Thread(target=accept_clients, daemon=True)
        self.client_thread.start()
        
        # Sniffer thread
        if SCAPY_AVAILABLE and not self.mock_mode:
            self.sniffer_thread = threading.Thread(target=self.run_scapy_sniffer, daemon=True)
        else:
            if not SCAPY_AVAILABLE:
                print("[!] Scapy package not installed. Run 'pip install scapy' to capture real network packets.")
            print("[*] Running in SIMULATOR mode.")
            self.sniffer_thread = threading.Thread(target=self.run_simulated_sniffer, daemon=True)
            
        self.sniffer_thread.start()

    def stop(self):
        print("[*] Stopping packet capture engine...")
        self.running = False
        if hasattr(self, "server_sock"):
            self.server_sock.close()
        with self.clients_lock:
            for c in self.clients:
                try:
                    c.close()
                except Exception:
                    pass
            self.clients.clear()

def main():
    parser = argparse.ArgumentParser(description="CyberPulseAI Live Packet Capture Engine")
    parser.options = []
    parser.add_argument("--interface", type=str, default=None, help="Interface to capture packets from (e.g. eth0, en0)")
    parser.add_argument("--port", type=int, default=9999, help="TCP Port to stream data to (default: 9999)")
    parser.add_argument("--mock", action="store_true", help="Force simulator mode without accessing live interfaces")
    args = parser.parse_args()
    
    engine = LivePacketCaptureEngine(interface=args.interface, port=args.port, mock_mode=args.mock)
    engine.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        engine.stop()
        print("[+] Engine stopped cleanly.")

if __name__ == "__main__":
    main()
