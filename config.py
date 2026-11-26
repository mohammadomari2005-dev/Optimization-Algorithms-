
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEED = 42
LABEL_COL = "attack_cat"
SAMPLE_SIZE = 150_000

NEW_PERIOD_START = 1_423_000_000  # stime: before = 22 Jan 2015 (old), after = 17 Feb 2015 (new)
TRAIN, VAL, TEST = 0.70, 0.15, 0.15

EMERGING_CLASS = "Reconnaissance"
FLIP_RATES = [0.15, 0.30, 0.45]