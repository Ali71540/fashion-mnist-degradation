"""Settings shared by all scripts. Every random choice is seeded from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CHECKPOINTS = ROOT / "checkpoints"
for _d in (DATA, RESULTS, FIGURES, CHECKPOINTS):
    _d.mkdir(exist_ok=True)

SPLIT_SEED = 42
VAL_SIZE = 10_000
SEEDS = (0, 1, 2)                 # repeated training runs of the networks
VAL_OCCLUSION_SEED = 1
TEST_OCCLUSION_SEED = 2
OCCLUDER_VALUE = 128              # grey square

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Candidate strengths, screened on VALIDATION ONLY by 03b_calibrate_stress.py
BLUR_CANDIDATES = (0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0)     # Gaussian sigma, pixels
OCCLUSION_CANDIDATES = (4, 6, 8, 10, 12, 14, 16)           # square side, pixels
MILD_DROP, STRONG_DROP = 0.05, 0.20   # required loss of clean-CNN validation macro F1
