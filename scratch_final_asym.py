"""
FINAL submission üretimi (2026-07-17, son gün) — kalibre edilmiş asimetrik kural.

Girdi:
  outputs/slices/exp03_ensemble.parquet        (margin 0.35, 117.698 satır)
  outputs/relabels/exp01_xlmr_qwen_relabel.csv (Qwen tur-1, kalibre edilen hakem)
  outputs/relabels/exp04_qwen_p2.csv           (Qwen tur-2, sadece tur-1'in
                                                cevapsız satırlarını yamalamak için)

Kural (dilim içi; dilim dışı 3.24M satırda teacher+ensemble'ın hemfikir sonucu aynen):
  q  = tur-1 Qwen olasılığı; tur-1 cevapsızsa (fallback 0.5) tur-2'nin cevabı
  pm = (student_ensemble_prob + q) / 2
  teacher=1 -> 0 çevirisi SADECE pm < 0.35 ise   (güçlü kanıt şartı)
  teacher=0 -> 1 çevirisi pm >= 0.5 ise          (önceki davranış, değişmedi)

Gerekçe (bkz. scratch_calib_analyze.py çıktısı ve README "Son gün" bölümü):
  250K bilinen-pozitif kalibrasyonu, pm>=0.5 kuralının kararsız bantta gerçek
  pozitiflerin %37'sini yanlışlıkla 0'a çevirdiğini gösterdi (0.35 eşiğiyle %10).
  Tur-2 ortalamaya KATILMADI: iki turun uyumu %74 ve tur-2 stres kümesinde
  ölçülemedi (train satırlarını kapsamıyor) — kalibre edilmemiş davranış
  final dosyaya sokulmadı.

Çıktı: outputs/submission_FINAL_asym.csv (+ fark/yön raporu stdout'a)
"""
import pandas as pd

FLIP_TO_0_THRESHOLD = 0.35
FLIP_TO_1_THRESHOLD = 0.50

sl = pd.read_parquet("outputs/slices/exp03_ensemble.parquet")
p1 = pd.read_csv("outputs/relabels/exp01_xlmr_qwen_relabel.csv").rename(columns={"prob": "q1"})
p2 = pd.read_csv("outputs/relabels/exp04_qwen_p2.csv").rename(columns={"prob": "q2"})
m = sl.merge(p1, on="id", how="left").merge(p2, on="id", how="left")
assert m.q1.notna().all() and m.q2.notna().all(), "dilimin tamamı iki turda da etiketli olmalı"

q = m.q1.where(m.q1.ne(0.5), m.q2)  # tur-1 cevapsızsa tur-2
pm = (m.student_prob + q) / 2
t = m.teacher_label.astype(int)

final = t.copy()
final[(t == 1) & (pm < FLIP_TO_0_THRESHOLD)] = 0
final[(t == 0) & (pm >= FLIP_TO_1_THRESHOLD)] = 1
print(f"dilim {len(m):,} | tur-2 ile yamalanan cevapsız satır: {int((m.q1.eq(0.5) & m.q2.ne(0.5)).sum()):,}")
print(f"1->0 çeviri: {int(((t == 1) & (final == 0)).sum()):,}   0->1 çeviri: {int(((t == 0) & (final == 1)).sum()):,}")

sp = pd.read_csv("data/submission_pairs.csv", dtype=str)[["id"]]
teacher = pd.read_csv("data/gemma_labels.csv", dtype={"id": str, "prediction": "int64"}).rename(
    columns={"prediction": "teacher_label"}
)
out = sp.merge(teacher, on="id", how="left")
assert out.teacher_label.notna().all()
out["prediction"] = out.teacher_label.astype(int)
upd = pd.Series(final.values, index=m["id"].values)
mask = out["id"].isin(upd.index)
out.loc[mask, "prediction"] = out.loc[mask, "id"].map(upd).astype(int)

assert len(out) == 3359679, len(out)
assert set(out.id) == set(sp.id)
assert out.prediction.isin([0, 1]).all()
out[["id", "prediction"]].to_csv("outputs/submission_FINAL_asym.csv", index=False)

tdiff = (out.prediction != out.teacher_label).sum()
print(f"teacher'dan toplam fark: {int(tdiff):,} ({tdiff / len(out):.4%})")
print("YAZILDI: outputs/submission_FINAL_asym.csv")
