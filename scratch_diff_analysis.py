"""submission_exp01_xlmr.csv ile gemma_labels.csv arasındaki anlaşmazlık
satırlarını, query (arama terimi) ve item (ürün) bilgisiyle birlikte
bir CSV'ye döker."""

import pandas as pd

sub = pd.read_csv("outputs/submission_exp01_xlmr.csv", dtype={"id": str, "prediction": "int64"})
gemma = pd.read_csv("data/gemma_labels.csv", dtype={"id": str, "prediction": "int64"})
pairs = pd.read_csv("data/submission_pairs.csv", dtype=str)
terms = pd.read_csv("data/terms.csv", dtype=str)
items = pd.read_csv("data/items.csv", dtype=str)

sub = sub.rename(columns={"prediction": "xlmr_submission_pred"})
gemma = gemma.rename(columns={"prediction": "gemma_label_pred"})

merged = pairs.merge(sub, on="id", how="left").merge(gemma, on="id", how="left")
merged = merged.merge(terms[["term_id", "query"]], on="term_id", how="left")
merged = merged.merge(items[["item_id", "title", "category", "brand"]], on="item_id", how="left")

diff = merged[merged["xlmr_submission_pred"] != merged["gemma_label_pred"]].copy()
diff = diff[
    [
        "id",
        "term_id",
        "query",
        "item_id",
        "title",
        "category",
        "brand",
        "xlmr_submission_pred",
        "gemma_label_pred",
    ]
]

out_path = "outputs/diff_xlmr_vs_gemma.csv"
diff.to_csv(out_path, index=False)
print(f"{len(diff):,} anlaşmazlık satırı yazıldı: {out_path}")
print(diff.head(10).to_string())
