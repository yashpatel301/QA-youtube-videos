import os
import sys
from pathlib import Path

# Offline, deterministic models for every test (see configs/test_fake.yaml).
os.environ["ACTIVE_CONFIG"] = "test_fake"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
