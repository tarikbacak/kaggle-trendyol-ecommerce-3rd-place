"""
Kalibrasyon adım 1: 250K bilinen-pozitif training çiftine iki student ile infer.

Amaç: merge stratejisini/threshold'unu gerçek etiketle kalibre etmek.
training_pairs.csv'nin TAMAMI label=1 (gerçek pozitif) olduğundan, burada
ölçtüğümüz şey her modelin "bilinen pozitifleri 1 deme" oranı (recall).
Student'lar bu satırları eğitimde gördü (kontamine, iyimser) — ama eğitimde
görmesine RAĞMEN düşük olasılık verdiği satırlar gerçekten zor demektir;
Qwen recall ölçümü için mükemmel bir stres kümesi oluşturur.

Çıktı: outputs/calib/train_pos_probs.parquet
       (id, term_id, item_id, text, prob_exp01, prob_exp02, prob_ens)
Ek çıktı: outputs/slices/qwen_recall.parquet — Qwen'e gönderilecek
       katmanlı örneklem (tüm zor satırlar + rastgele kolay satırlar).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import load_config
from src.data_prep import _attach_text
from src.utils import set_seed

OUT_DIR = Path("outputs/calib")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROBS_PATH = OUT_DIR / "train_pos_probs.parquet"

cfg = load_config("src/configs/exp01_xlmr.yaml")
set_seed(42)

print("Veri yükleniyor...", flush=True)
tables = {
    "terms": pd.read_csv("data/terms.csv", dtype=str),
    "items": pd.read_csv("data/items.csv", dtype=str),
}
df = pd.read_csv("data/training_pairs.csv", dtype=str)[["id", "term_id", "item_id"]]

import logging

logger = logging.getLogger("calib")
logging.basicConfig(level=logging.INFO)
df = _attach_text(df, tables, cfg, logger)
df = df[["id", "term_id", "item_id", "text"]].reset_index(drop=True)
print(f"{len(df):,} satır, text hazır.", flush=True)

device = torch.device("cuda")

for exp in ["exp01_xlmr", "exp02_bertturk"]:
    col = f"prob_{exp.split('_')[0]}"
    model_dir = f"models/{exp}"
    print(f"[{exp}] model yükleniyor...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    probs = np.zeros(len(df), dtype=np.float32)
    B = 512
    with torch.no_grad():
        for start in range(0, len(df), B):
            batch_texts = df["text"].iloc[start : start + B].tolist()
            enc = tok(
                batch_texts, truncation=True, max_length=256, padding=True, return_tensors="pt"
            ).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits
            probs[start : start + B] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
            if (start // B) % 50 == 0:
                print(f"[{exp}] {start:,}/{len(df):,}", flush=True)
    df[col] = probs
    del model
    torch.cuda.empty_cache()

df["prob_ens"] = (df["prob_exp01"] + df["prob_exp02"]) / 2
df.to_parquet(PROBS_PATH, index=False)
print(f"Kaydedildi: {PROBS_PATH}", flush=True)

# ---- Özet: bilinen pozitiflerde student recall (kontamine ama bilgilendirici)
for col in ["prob_exp01", "prob_exp02", "prob_ens"]:
    print(f"{col}: recall@0.5={float((df[col] >= 0.5).mean()):.4f}  "
          f"p<0.25 olan={int((df[col] < 0.25).sum()):,}  "
          f"0.25<=p<0.75 olan={int(((df[col] >= 0.25) & (df[col] < 0.75)).sum()):,}", flush=True)

# ---- Qwen stres kümesi: tüm "zor" satırlar + rastgele kolay örneklem
hard = df[df["prob_ens"] < 0.75]
easy_pool = df[df["prob_ens"] >= 0.75]
easy = easy_pool.sample(n=min(10000, len(easy_pool)), random_state=42)
qslice = pd.concat([hard, easy], ignore_index=True)
# relabel aşamasının beklediği slice şeması; teacher_label=1 burada GERÇEK etiket,
# böylece relabel'ın raporladığı agree_with_teacher doğrudan Qwen recall olur.
qslice["teacher_label"] = 1
qslice["student_prob"] = qslice["prob_ens"]
qslice["contradiction"] = qslice["prob_ens"] < 0.5
qslice["uncertain"] = (qslice["prob_ens"] - 0.5).abs() < 0.25
qslice = qslice[
    ["id", "term_id", "item_id", "text", "teacher_label", "student_prob", "contradiction", "uncertain"]
]
qslice.to_parquet("outputs/slices/qwen_recall.parquet", index=False)
print(f"Qwen stres kümesi: {len(qslice):,} satır (zor={len(hard):,}, kolay örneklem={len(easy):,})", flush=True)
print("BITTI", flush=True)
