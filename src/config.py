"""Shared paths and constants for the BMSP epileptic-seizure project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "Epileptic Seizure Recognition.csv"
FEATURE_CSV = ROOT / "results" / "features.csv"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

SEED = 42
FS = 173.61          # sampling frequency in Hz (178 samples / 23.6 s)
N_SAMPLES = 178

# Label meanings as defined in the Kaggle dataset description:
# 1 = seizure activity; 2 = tumour region; 3 = healthy brain area;
# 4 = eyes closed; 5 = eyes open.
CLASS_NAMES_5 = {
    1: "Seizure",
    2: "Tumor region",
    3: "Healthy area",
    4: "Eyes closed",
    5: "Eyes open",
}
CLASS_NAMES_BINARY = {0: "Non-seizure", 1: "Seizure"}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)