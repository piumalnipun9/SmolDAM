"""Download the Describe Anything (DLC) training data, one subset at a time, into $SMOLDAM_DATA/raw/dam/<subset>.

Usage: python scripts/download_dam.py COCOStuff LVIS PACO OpenImages SAM Mapillary
Files that are already there are skipped, so the script can be re-run after an interruption.
"""
import os
import sys
import time

from huggingface_hub import snapshot_download

ROOT = os.environ.get("SMOLDAM_DATA", "/mnt/ravindu/rvk_HDD/SmolDAM")
REPO = "nvidia/describe-anything-dataset"

for subset in sys.argv[1:]:
    t = time.time()
    for attempt in range(5):
        try:
            snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{subset}/*"],
                              local_dir=f"{ROOT}/raw/dam", max_workers=8)
            break
        except Exception as e:  # network hiccups: retry, already-downloaded files are skipped
            print(f"{subset}: attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(30)
    print(f"{subset}: done in {(time.time() - t) / 60:.1f} min", flush=True)
