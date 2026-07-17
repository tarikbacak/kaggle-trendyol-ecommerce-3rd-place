"""
Kalibrasyon adım 3: student + Qwen sonuçlarını bilinen-pozitifler üzerinde analiz et.

Girdi:
  outputs/calib/train_pos_probs.parquet   (scratch_calib_students.py)
  outputs/relabels_eval/qwen_recall_qwen_relabel.csv  (run.sh qwen_recall relabel)

Sorular:
  1. Qwen'in bilinen pozitiflerdeki recall'u — genel, zor katman, çok-zor katman.
  2. Student ens ile Qwen AYRIŞTIĞINDA kim daha sık haklı? (merge ağırlığını belirler)
  3. prob_mean threshold'u düşürmek/yükseltmek bilinen pozitiflerde kaç FN üretir?
"""
import pandas as pd

df = pd.read_parquet("outputs/calib/train_pos_probs.parquet")
qw = pd.read_csv("outputs/relabels_eval/qwen_recall_qwen_relabel.csv").rename(columns={"prob": "qwen_prob"})
m = df.merge(qw, on="id", how="inner")
print(f"Ortak satır: {len(m):,} (tamamı GERÇEK pozitif, doğru cevap her zaman 1)\n")

m["ens_pred"] = (m["prob_ens"] >= 0.5).astype(int)
m["qwen_pred"] = (m["qwen_prob"] >= 0.5).astype(int)

def strata(name, sel):
    s = m[sel]
    if len(s) == 0:
        return
    print(f"--- {name}  (n={len(s):,}) ---")
    print(f"  student-ens recall : {s['ens_pred'].mean():.4f}")
    print(f"  qwen recall        : {s['qwen_pred'].mean():.4f}")
    both_wrong = ((s.ens_pred == 0) & (s.qwen_pred == 0)).mean()
    print(f"  ikisi de yanlış    : {both_wrong:.4f}")
    dis = s[s.ens_pred != s.qwen_pred]
    if len(dis):
        print(f"  ayrıştıkları satır : {len(dis):,} — qwen haklı: {(dis.qwen_pred == 1).mean():.4f}, "
              f"ens haklı: {(dis.ens_pred == 1).mean():.4f}")
    # prob_mean birleşimi (mevcut merge stratejisi) çeşitli threshold'larla
    pm = (s["prob_ens"] + s["qwen_prob"]) / 2
    for thr in [0.4, 0.45, 0.5, 0.55, 0.6]:
        print(f"  prob_mean>={thr:.2f} recall: {(pm >= thr).mean():.4f}")
    # ağırlıklı: qwen'e 2x ağırlık
    pw = (s["prob_ens"] + 2 * s["qwen_prob"]) / 3
    print(f"  qwen-2x prob_mean>=0.5 recall: {(pw >= 0.5).mean():.4f}")
    print()

strata("TÜM örneklem (zor + 10K kolay)", m.index == m.index)
strata("KOLAY (ens>=0.75)", m["prob_ens"] >= 0.75)
strata("ZOR (ens<0.75)", m["prob_ens"] < 0.75)
strata("ÇOK ZOR (ens<0.5 — student 'alakasız' diyor ama gerçek pozitif)", m["prob_ens"] < 0.5)
strata("KARARSIZ BANT (0.25<=ens<0.75 — dilime düşen tipik satırlar)",
       (m["prob_ens"] >= 0.25) & (m["prob_ens"] < 0.75))
