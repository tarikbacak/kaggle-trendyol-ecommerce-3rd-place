"""Qwen relabel'in etkisini analiz eder:
  gemma (teacher)  vs  xlmr-only submission (qwen'siz, eski snapshot)  vs  qwen dahil final merge

Not: outputs/diff_xlmr_vs_gemma.csv, pipeline'da Qwen relabel dosyası henüz
yokken alınmış bir snapshot (n_relabel_files=0). Bu script o snapshot'ı
"qwen'siz" referans olarak kullanıp güncel merge/submission.csv (qwen
dahil) ile kıyaslıyor.
"""

import pandas as pd

gemma = pd.read_csv("data/gemma_labels.csv", dtype={"id": str, "prediction": "int64"})
gemma = gemma.rename(columns={"prediction": "gemma_label_pred"})

final = pd.read_csv(
    "outputs/runs/exp01_xlmr_20260716_121950/merge/submission.csv",
    dtype={"id": str, "prediction": "int64"},
)
final = final.rename(columns={"prediction": "final_with_qwen_pred"})

pairs = pd.read_csv("data/submission_pairs.csv", dtype=str)
terms = pd.read_csv("data/terms.csv", dtype=str)
items = pd.read_csv("data/items.csv", dtype=str)

qwen = pd.read_csv("outputs/relabels/exp01_xlmr_qwen_relabel.csv", dtype={"id": str})
qwen = qwen.rename(columns={"prob": "qwen_prob"})

slice_df = pd.read_parquet("outputs/slices/exp01_xlmr.parquet")[
    ["id", "student_prob", "contradiction", "uncertain"]
]

merged = pairs.merge(gemma, on="id", how="left")
merged = merged.merge(final, on="id", how="left")
merged = merged.merge(slice_df, on="id", how="left")
merged = merged.merge(qwen, on="id", how="left")
merged = merged.merge(terms[["term_id", "query"]], on="term_id", how="left")
merged = merged.merge(items[["item_id", "title", "category", "brand"]], on="item_id", how="left")

# xlmr-only (qwen'siz) tahmin: prob_mean stratejisi qwen yokken sadece student_prob kullanır
merged["xlmr_only_pred"] = merged["gemma_label_pred"]
in_slice = merged["student_prob"].notna()
merged.loc[in_slice, "xlmr_only_pred"] = (merged.loc[in_slice, "student_prob"] >= 0.5).astype(int)

diff_gemma_vs_xlmr = (merged["xlmr_only_pred"] != merged["gemma_label_pred"]).sum()
diff_gemma_vs_final = (merged["final_with_qwen_pred"] != merged["gemma_label_pred"]).sum()
diff_xlmr_vs_final = (merged["xlmr_only_pred"] != merged["final_with_qwen_pred"]).sum()

print(f"gemma vs xlmr-only (qwen'siz)   fark: {diff_gemma_vs_xlmr:,}")
print(f"gemma vs final (qwen dahil)     fark: {diff_gemma_vs_final:,}")
print(f"xlmr-only vs final (qwen etkisi) fark: {diff_xlmr_vs_final:,}")
print()

# Qwen'in devreye girmesiyle DEĞİŞEN satırlar (xlmr-only karar != final karar)
changed_by_qwen = merged[merged["xlmr_only_pred"] != merged["final_with_qwen_pred"]].copy()
print(f"Qwen'in kararı değiştirdiği satır sayısı: {len(changed_by_qwen):,} (dilim = {in_slice.sum():,} satırın içinde)")

# Kaç tanesi teacher'a geri döndü (qwen teacher'la aynı fikirde), kaç tanesi teacher'dan da uzaklaştı
back_to_teacher = (changed_by_qwen["final_with_qwen_pred"] == changed_by_qwen["gemma_label_pred"]).sum()
away_from_teacher = (changed_by_qwen["final_with_qwen_pred"] != changed_by_qwen["gemma_label_pred"]).sum()
print(f"  -> qwen teacher (gemma) ile aynı fikirde çıktı: {back_to_teacher:,}")
print(f"  -> qwen teacher'dan da farklı yeni bir karara vardı: {away_from_teacher:,}")

out_cols = [
    "id", "query", "title", "category", "brand",
    "gemma_label_pred", "xlmr_only_pred", "qwen_prob", "final_with_qwen_pred",
    "contradiction", "uncertain",
]
changed_by_qwen[out_cols].to_csv("outputs/qwen_effect_changed_rows.csv", index=False)
print(f"\nQwen'in karar değiştirdiği satırlar yazıldı: outputs/qwen_effect_changed_rows.csv ({len(changed_by_qwen):,} satır)")

# Genel 3'lü tablo (tüm dilim, referans için)
slice_full = merged[in_slice][out_cols].copy()
slice_full.to_csv("outputs/three_way_slice_comparison.csv", index=False)
print(f"Tüm dilimin 3'lü karşılaştırması yazıldı: outputs/three_way_slice_comparison.csv ({len(slice_full):,} satır)")
