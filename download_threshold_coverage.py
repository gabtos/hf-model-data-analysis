"""How many models, and what share of all downloads, each minimum-download cutoff keeps.

Supports the >=100-download rule used in get_data_from_hf.py. Reads the full census
(get_all_model_downloads.py), so every public model on the Hub is counted.

Run:  python3 download_threshold_coverage.py
"""
import pandas as pd

from model_lineage_analysis import DOWNLOADS_CSV, OUT_DIR

THRESHOLDS = [1, 10, 100, 1_000]


def coverage(downloads: pd.Series) -> pd.DataFrame:
    total_models, total_downloads = len(downloads), downloads.sum()
    groups = [("0 (never downloaded)", downloads == 0)]
    groups += [(f">={t:,}", downloads >= t) for t in THRESHOLDS]
    groups.append(("All models", downloads >= 0))
    return pd.DataFrame([{
        "threshold": name,
        "models": int(mask.sum()),
        "share_of_models": mask.sum() / total_models,
        "downloads": int(downloads[mask].sum()),
        "share_of_downloads": downloads[mask].sum() / total_downloads,
    } for name, mask in groups])


if __name__ == "__main__":
    raw = pd.read_csv(DOWNLOADS_CSV)["downloads_all_time"]
    if raw.isna().any():
        print(f"{raw.isna().sum():,} models without a download count excluded")
    table = coverage(raw.dropna())
    table.to_csv(f"{OUT_DIR}/download_threshold_coverage.csv", index=False)
    print(table.to_string(index=False))
