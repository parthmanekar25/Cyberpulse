"""
CyberPulseAI — Real-Time Data Streamer
Streams NSL-KDD test set flow records with mock IPs and ports over a TCP socket.
"""

import os
import sys
import time
import socket
import json
import random
import urllib.request

# Configuration
HOST = "127.0.0.1"
PORT = 9999
DATA_DIR = "/Users/parth/Downloads/archive-4"
TEST_FILE = os.path.join(DATA_DIR, "KDDTest+.txt")
DEFAULT_SPEED = 2.0  # Flows per second

# Fallback download url
KDD_TEST_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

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

# Service to Port mapping
SERVICE_PORTS = {
    "http": 80, "http_443": 443, "ftp": 21, "ftp_data": 20, "smtp": 25,
    "pop_3": 110, "imap4": 143, "ssh": 22, "telnet": 23, "domain": 53,
    "dhcp": 67, "tftp": 69, "finger": 79, "gopher": 70, "link": 87,
    "systat": 11, "netstat": 15, "time": 37, "echo": 7, "discard": 9,
    "daytime": 13, "chargen": 19, "whois": 43, "sql_net": 1521,
    "oracle": 1521, "irc": 194, "pop_2": 109, "nntp": 119, "uucp": 540,
    "uucp_path": 540, "bgp": 179, "netbios_ns": 137, "netbios_dgm": 138,
    "netbios_ssn": 139, "ldap": 389, "https": 443
}

# Generate stable IP pools
MOCK_INTERNAL_IPS = [f"192.168.1.{i}" for i in range(10, 100)]
MOCK_SERVERS = {
    "web_server": "10.0.0.10",
    "db_server": "10.0.0.20",
    "mail_server": "10.0.0.30",
    "dns_server": "10.0.0.40",
}
MOCK_EXTERNAL_IPS = [f"198.51.100.{i}" for i in range(1, 50)]

def check_dataset():
    """Ensure KDDTest+.txt is available, download if missing."""
    if os.path.exists(TEST_FILE):
        return TEST_FILE
    
    # Try local workspace directory fallback
    local_path = "./KDDTest+.txt"
    if os.path.exists(local_path):
        return local_path
        
    print(f"Dataset not found at {TEST_FILE}. Downloading to current directory...")
    try:
        urllib.request.urlretrieve(KDD_TEST_URL, local_path)
        print("✅ Download complete.")
        return local_path
    except Exception as e:
        print(f"❌ Failed to download dataset: {e}")
        sys.exit(1)

def generate_mock_endpoints(row):
    """Generate source/dest IP and ports based on record behavior."""
    service = row.get("service", "private")
    label = row.get("label", "normal")
    
    # Determine destination port
    dst_port = SERVICE_PORTS.get(service, random.choice([8080, 8443, 2222, 445, 139]))
    
    # Normal traffic is usually internal clients talking to local servers or web
    if label == "normal":
        src_ip = random.choice(MOCK_INTERNAL_IPS)
        # Randomly choose internal server or external internet site
        if random.random() < 0.7:
            dst_ip = random.choice(list(MOCK_SERVERS.values()))
        else:
            dst_ip = random.choice(MOCK_EXTERNAL_IPS)
        src_port = random.randint(32768, 61000)
    else:
        # Attack traffic
        # External hacker attacking internal network
        if random.random() < 0.6:
            src_ip = random.choice(MOCK_EXTERNAL_IPS)
            dst_ip = random.choice(list(MOCK_SERVERS.values()))
        else:
            # Internal compromised host scanning or lateral movement
            src_ip = random.choice(MOCK_INTERNAL_IPS)
            dst_ip = random.choice([ip for ip in MOCK_INTERNAL_IPS if ip != src_ip] + list(MOCK_SERVERS.values()))
        
        src_port = random.randint(1024, 65535)
        
    return src_ip, dst_ip, src_port, dst_port

def start_server():
    test_path = check_dataset()
    print(f"Loading dataset from {test_path}...")
    
    # Load all flows into memory for looping stream
    flows = []
    with open(test_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= len(NSL_KDD_COLUMNS):
                row = dict(zip(NSL_KDD_COLUMNS, parts))
                # Convert numbers
                for k, v in row.items():
                    if k not in ["protocol_type", "service", "flag", "label"]:
                        try:
                            if "." in v:
                                row[k] = float(v)
                            else:
                                row[k] = int(v)
                        except ValueError:
                            pass
                flows.append(row)
                
    normal_flows = [f for f in flows if f["label"].strip(".") == "normal"]
    attack_flows = [f for f in flows if f["label"].strip(".") != "normal"]
    print(f"Loaded {len(flows)} flows successfully. (Normal: {len(normal_flows)}, Attack: {len(attack_flows)})")
    
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((HOST, PORT))
    server_socket.listen(1)
    
    print(f"Streamer server listening on {HOST}:{PORT}...")
    
    try:
        while True:
            conn, addr = server_socket.accept()
            print(f"Client connected: {addr}")
            
            # Reset generator seed for consistency across connections
            random.seed(42)
            
            # Send flow rate configuration first
            conn.sendall(b"START\n")
            
            idx = 0
            try:
                while True:
                    # Read mode from shared file dynamically
                    mode = "normal"
                    if os.path.exists("simulation_mode.txt"):
                        try:
                            with open("simulation_mode.txt", "r") as f:
                                mode = f.read().strip()
                        except Exception:
                            pass
                            
                    if mode == "normal":
                        # Normal mode: stream 100% normal flows
                        row = random.choice(normal_flows).copy() if len(normal_flows) > 0 else flows[idx % len(flows)].copy()
                    else:
                        # Attack mode: stream 50% normal and 50% attack flows to make it highly active
                        if random.random() < 0.50 and len(normal_flows) > 0:
                            row = random.choice(normal_flows).copy()
                        elif len(attack_flows) > 0:
                            row = random.choice(attack_flows).copy()
                        else:
                            row = flows[idx % len(flows)].copy()
                        
                    src_ip, dst_ip, src_port, dst_port = generate_mock_endpoints(row)
                    
                    row["src_ip"] = src_ip
                    row["dst_ip"] = dst_ip
                    row["src_port"] = src_port
                    row["dst_port"] = dst_port
                    row["timestamp"] = time.time()
                    
                    # Send as JSON line
                    data_str = json.dumps(row) + "\n"
                    conn.sendall(data_str.encode("utf-8"))
                    
                    idx += 1
                    time.sleep(1.0 / DEFAULT_SPEED)
            except (socket.error, BrokenPipeError):
                print("Client disconnected.")
            finally:
                conn.close()
    except KeyboardInterrupt:
        print("\nStopping streamer server.")
    finally:
        server_socket.close()

if __name__ == "__main__":
    start_server()
