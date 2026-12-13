"""Where data, caches and runs live. Everything big goes to the HDD, never to elgin's root disk."""
import os

ROOT = os.environ.get("SMOLDAM_DATA", "/mnt/ravindu/rvk_HDD/SmolDAM")
RAW = f"{ROOT}/raw"          # downloads as they come (deleted after conversion)
DATA = f"{ROOT}/data"        # converted images + jsonl annotations
RUNS = f"{ROOT}/runs"        # checkpoints, metrics
LOGS = f"{ROOT}/logs"
