# config.py
from pathlib import Path
import logging
import torch

ROOT = Path(__file__).parent
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"

for p in (CHECKPOINT_DIR, LOG_DIR, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Model/training defaults
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONE = "vit_base_patch16_224"
NUM_CLASSES = 2
BATCH_SIZE = 16
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4

# Logging (singleton-ish)
def init_logger(name: str = "pipeline", level=logging.INFO):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(LOG_DIR / f"{name}.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

logger = init_logger()