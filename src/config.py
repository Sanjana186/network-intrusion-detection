"""
Configuration and constants for UNSW-NB15 Intrusion Detection & Classification.
Handles dynamic path resolution and standardizes feature metadata across scripts.
"""

import os
from pathlib import Path

# Base directories
SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"
APP_DIR = PROJECT_DIR / "app"

# Data file paths
TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

# Verify critical files exist
def check_paths():
    for name, p in [("Train dataset", TRAIN_FILE), ("Test dataset", TEST_FILE)]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {name} at {p}")

# Columns
ID_COL = "id"
BINARY_TARGET = "label"
MULTICLASS_TARGET = "attack_cat"
DROP_COLS = [ID_COL, BINARY_TARGET, MULTICLASS_TARGET]

# Categorical & Numerical feature groups
CATEGORICAL_FEATURES = ["proto", "service", "state"]

# 42 Raw network flow features (in standard dataset order)
RAW_FEATURES = [
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt",
    "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt",
    "synack", "ackdat", "smean", "dmean", "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
    "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports"
]

NUMERICAL_FEATURES = [f for f in RAW_FEATURES if f not in CATEGORICAL_FEATURES]

# Binary class mapping
BINARY_NAMES = {0: "Normal", 1: "Attack"}

# Multiclass attack categories (10 classes present in UNSW-NB15)
ATTACK_CATEGORIES = [
    "Normal",
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms"
]

# Reproducibility seed
SEED = 42
JOBS = -1  # Utilize available CPU cores
