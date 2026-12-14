"""Download NASA's C-MAPSS turbofan engine degradation dataset (Saxena et al., 2008).
Official source: NASA Prognostics Center of Excellence data repository
(https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
This script pulls the same text files from a public GitHub mirror for convenience."""
import os, urllib.request
BASE = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
os.makedirs("data/cmapss", exist_ok=True)
for s in ["FD001", "FD002", "FD003", "FD004"]:
    for k in ["train", "test", "RUL"]:
        f = f"{k}_{s}.txt"; dst = f"data/cmapss/{f}"
        if not os.path.exists(dst):
            urllib.request.urlretrieve(f"{BASE}/{f}", dst); print("downloaded", f)
print("C-MAPSS ready in data/cmapss/")
