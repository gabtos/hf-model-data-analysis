"""Does the >=100-download cutoff drive the lineage results? Repeats the headline shares at >=10 and >=1,000.

Input: raw_data/lineage_ge10_12_20_26.jsonl, the parent links of every model with >=10 downloads that declares
a parent, saved during the 2026-12-20 metadata pull (the main metadata file only keeps >=100 downloads).

Run:  python3 threshold_sensitivity.py
"""
import pandas as pd

import model_lineage_analysis as mla

LINEAGE_JSONL = "raw_data/lineage_ge10_12_20_26.jsonl"
THRESHOLDS = [10, 100, 1_000]
TESTS = {
    "big_tech": {mla.BIG_FRONTIER, mla.BIG_ONLY},
    "frontier": {mla.BIG_FRONTIER, mla.FRONTIER_ONLY},
    "either": {mla.BIG_FRONTIER, mla.BIG_ONLY, mla.FRONTIER_ONLY},
}


def main():
    orgs = mla.classify_frontier(mla.read_csv_str(mla.ORG_CLASSIFICATION_CSV).set_index("org"))
    types = mla.read_csv_str(mla.AUTHOR_TYPES_CSV).set_index("author")
    attr = mla.Attribution(types, mla.read_csv_str(mla.PUBLISHER_OVERRIDES_CSV), orgs)
    downloads = pd.read_csv(mla.DOWNLOADS_CSV).set_index("id")["downloads_all_time"]
    links = pd.read_json(LINEAGE_JSONL, lines=True, dtype={"id": str})
    links["has_parent"] = True
    links["pipeline_tag"] = None
    links["publisher"] = links["id"].map(mla.publisher_of)

    rows = []
    for cutoff in THRESHOLDS:
        kept = links[links["downloads"] >= cutoff].reset_index(drop=True)
        kids = mla.add_roots(mla.apply_undeclared_parents(kept, downloads))
        root_type, _ = attr.type_and_org_many(kids["root"])
        row = {"min_downloads": cutoff, "models": int((downloads >= cutoff).sum()), "derivatives": len(kids)}
        for name, groups in TESTS.items():
            hit = root_type.isin(groups)
            row[f"{name}_share_of_derivatives"] = hit.mean()
            row[f"{name}_share_of_derivative_downloads"] = kids.loc[hit, "downloads"].sum() / kids["downloads"].sum()
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(f"{mla.OUT_DIR}/threshold_sensitivity.csv", index=False)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
