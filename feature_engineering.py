"""
CyberPulseAI — Feature Engineering Module
Maps to: "Feature Extraction and Preprocessing pipeline (SPLT, TLS Feature, stats)"
"""
import numpy as np
import pandas as pd


def engineer_features(df):
    """
    Create derived features from raw NSL-KDD columns.
    These map to the 'stats' portion of the architecture's
    Feature Extraction pipeline.
    """
    df = df.copy()

    # ── Byte-level features ──
    df['byte_ratio'] = df['src_bytes'] / (df['dst_bytes'] + 1)
    df['total_bytes'] = df['src_bytes'] + df['dst_bytes']
    df['bytes_per_sec'] = df['total_bytes'] / (df['duration'] + 1)
    df['log_src_bytes'] = np.log1p(df['src_bytes'])
    df['log_dst_bytes'] = np.log1p(df['dst_bytes'])
    df['log_total_bytes'] = np.log1p(df['total_bytes'])

    # ── Connection rate features ──
    df['srv_count_ratio'] = df['srv_count'] / (df['count'] + 1)
    df['error_rate_sum'] = df['serror_rate'] + df['rerror_rate']
    df['srv_error_rate_sum'] = df['srv_serror_rate'] + df['srv_rerror_rate']

    # ── Host behavior diversity ──
    df['host_srv_diversity'] = df['dst_host_same_srv_rate'] - df['dst_host_diff_srv_rate']
    df['host_port_diversity'] = df['dst_host_same_src_port_rate'] - df['dst_host_srv_diff_host_rate']
    df['host_error_ratio'] = df['dst_host_serror_rate'] / (df['dst_host_rerror_rate'] + 1e-6)

    # ── Interaction features ──
    df['logged_in_x_root'] = df['logged_in'] * df['num_root']
    df['hot_x_compromised'] = df['hot'] * df['num_compromised']
    df['access_x_creation'] = df['num_access_files'] * df['num_file_creations']

    # ── Binary risk indicators ──
    df['has_errors'] = ((df['serror_rate'] > 0) | (df['rerror_rate'] > 0)).astype(int)
    df['is_long_conn'] = (df['duration'] > df['duration'].median()).astype(int)
    df['high_byte_ratio'] = (df['byte_ratio'] > 10).astype(int)

    # Replace inf/nan
    df.replace([np.inf, -np.inf], 0, inplace=True)
    df.fillna(0, inplace=True)

    return df
