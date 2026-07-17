"""
Merge varyantları: dilim + Qwen relabel + teacher'dan, farklı birleştirme
kurallarıyla birden fazla aday submission üretir (pipeline'ı yeniden koşturmadan).

Kullanım: .venv/bin/python scratch_merge_variants.py
Çıktılar: outputs/submission_v_*.csv + her biri için teacher'dan fark istatistiği.
"""
import numpy as np
import pandas as pd

SLICE = "outputs/slices/exp03_ensemble.parquet"
RELABEL = "outputs/relabels/exp01_xlmr_qwen_relabel.csv"

sp = pd.read_csv("data/submission_pairs.csv", dtype=str)[["id"]]
teacher = pd.read_csv("data/gemma_labels.csv", dtype={"id": str, "prediction": "int64"}).rename(
    columns={"prediction": "teacher_label"}
)
sl = pd.read_parquet(SLICE)
qw = pd.read_csv(RELABEL).rename(columns={"prob": "qwen_prob"})
sl = sl.merge(qw, on="id", how="left")
print(f"dilim: {len(sl):,}  qwen kapsaması: {sl['qwen_prob'].notna().mean():.4f}")

base = sp.merge(teacher, on="id", how="left")
assert base["teacher_label"].notna().all()

def write_variant(name: str, final_label: pd.Series):
    out = base.copy()
    upd = pd.Series(final_label.values, index=sl["id"].values)
    mask = out["id"].isin(upd.index)
    out["prediction"] = out["teacher_label"].astype(int)
    out.loc[mask, "prediction"] = out.loc[mask, "id"].map(upd).astype(int)
    assert out["prediction"].isin([0, 1]).all() and len(out) == len(sp)
    diff = (out["prediction"] != out["teacher_label"]).mean()
    path = f"outputs/submission_v_{name}.csv"
    out[["id", "prediction"]].to_csv(path, index=False)
    print(f"{name:32s} teacher'dan fark: {diff:.4%}  -> {path}")

s, q, t = sl["student_prob"], sl["qwen_prob"], sl["teacher_label"].astype(int)

# v1: mevcut üretim kuralı (referans) — prob_mean(s, q) >= 0.5
write_variant("probmean_t050", ((pd.concat([s, q], axis=1).mean(axis=1)) >= 0.5).astype(int))

# v2/v3: threshold taraması
pm = pd.concat([s, q], axis=1).mean(axis=1)
write_variant("probmean_t045", (pm >= 0.45).astype(int))
write_variant("probmean_t055", (pm >= 0.55).astype(int))

# v4: qwen 2x ağırlık
pw = (s + 2 * q.fillna(s)) / 3
write_variant("qwen2x_t050", (pw >= 0.5).astype(int))

# v5: majority vote (teacher + student + qwen)
votes = (
    t + (s >= 0.5).astype(int) + (q.fillna(s) >= 0.5).astype(int)
)
write_variant("majority_tsq", (votes >= 2).astype(int))

# v6: asimetrik — teacher=1'i 0'a çevirmek için güçlü kanıt iste (FN pahalıysa)
pm_f = pm.copy()
final = t.copy()
flip_to_0 = (t == 1) & (pm_f < 0.35)
flip_to_1 = (t == 0) & (pm_f >= 0.5)
final[flip_to_0] = 0
final[flip_to_1] = 1
write_variant("asym_keep1", final)

# v7: asimetrik ters yönde — teacher=0'ı 1'e çevirmek için güçlü kanıt iste
final = t.copy()
flip_to_0 = (t == 1) & (pm_f < 0.5)
flip_to_1 = (t == 0) & (pm_f >= 0.65)
final[flip_to_0] = 0
final[flip_to_1] = 1
write_variant("asym_keep0", final)
