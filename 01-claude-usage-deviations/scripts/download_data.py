"""Download the public Anthropic Economic Index files this study needs into data/raw/.

Run from the study folder:  python scripts/download_data.py
The main file is about 220 MB.
"""
import pathlib
import urllib.request

BASE = "https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/main/"
FILES = [
    "release_2026_06_26/data/aei_claude_ai_2026-06-26.csv",
    "release_2025_02_10/bls_employment_may_2023.csv",
    "release_2025_09_15/data/intermediate/gdp_2024_country.csv",
    "release_2025_09_15/data/intermediate/working_age_pop_2024_country.csv",
]

raw = pathlib.Path("data") / "raw"
raw.mkdir(parents=True, exist_ok=True)
for f in FILES:
    target = raw / pathlib.Path(f).name
    if target.exists():
        print(f"skip {target} (already there)")
        continue
    print(f"get  {f}")
    urllib.request.urlretrieve(BASE + f, target)
print("done")
