"""
Aşama 4: slice

Amaç: Yeniden etiketlenmesi gereken satırları (dilimi) belirlemek. İki
kriterden biri yeterli:
  (a) çelişki: student'ın kararı (prob>=0.5 -> 1) teacher'ın etiketiyle
      uyuşmuyor. Bu, ya teacher'ın ya da student'ın yanıldığı, güçlü bir
      LLM ile hakemliğe ihtiyaç duyan satırlar.
  (b) kararsızlık: student prob 0.5'e çok yakın (|prob-0.5| < margin).
      Teacher ile aynı yönde karar vermiş olsa bile, student bu örnekte
      "emin değil" — bu genelde veride belirsiz/sınırda kalan (arama
      terimi, ürün) çiftlerine işaret eder ve teacher'ın tek başına
      etiketi güvenilir kabul edilmemelidir.

Dilim, insanın (ya da güçlü bir LLM'in) tekrar bakması için outputs/slices/
altına, okunabilir metniyle birlikte parquet olarak yazılır. Bu pipeline
dilimi kendisi etiketlemez — o adım pipeline dışında, ayrıca yapılıyor
(bkz. README); burada sadece dilim çıkarılıp raporlanıyor.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src.utils import check_files_exist, ensure_dir, log_stage_timing, mark_stage_done, stage_done


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False) -> dict:
    exp_name = cfg.experiment.name
    slice_stage_dir = run_dir / "slice"
    slices_dir = ensure_dir(cfg.paths.slices_dir)
    slice_out_path = slices_dir / f"{exp_name}.parquet"

    if stage_done(slice_stage_dir) and not force:
        logger.info(f"slice aşaması zaten tamamlanmış ({slice_stage_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    probs_path = run_dir / "infer" / "probs.parquet"
    text_lookup_path = run_dir / "prepared" / "text_lookup.parquet"
    check_files_exist(
        {
            "infer/probs.parquet": probs_path,
            "prepared/text_lookup.parquet": text_lookup_path,
            "gemma_labels_csv": cfg.paths.gemma_labels_csv,
        }
    )
    slice_stage_dir.mkdir(parents=True, exist_ok=True)

    with log_stage_timing(logger, "slice"):
        probs = pd.read_parquet(probs_path)
        text_lookup = pd.read_parquet(text_lookup_path)
        teacher = pd.read_csv(cfg.paths.gemma_labels_csv, dtype={"id": str, "prediction": "int64"})
        teacher = teacher.rename(columns={"prediction": "teacher_label"})

        df = text_lookup.merge(probs, on="id", how="left").merge(teacher, on="id", how="left")
        missing_prob = df["prob"].isna().sum()
        if missing_prob:
            logger.warning(
                f"UYARI: {missing_prob:,} satır için student olasılığı bulunamadı "
                f"(infer aşaması tam bitmemiş olabilir); bu satırlar dilime dahil edilmeyecek."
            )
        df = df.dropna(subset=["prob", "teacher_label"])

        margin = cfg.slice.uncertainty_margin
        df["student_pred"] = (df["prob"] >= 0.5).astype(int)
        df["contradiction"] = df["student_pred"] != df["teacher_label"]
        df["uncertain"] = (df["prob"] - 0.5).abs() < margin
        df["in_slice"] = df["contradiction"] | df["uncertain"]

        slice_df = df[df["in_slice"]].copy()
        slice_df = slice_df.rename(columns={"prob": "student_prob"})
        slice_df = slice_df[
            ["id", "term_id", "item_id", "text", "teacher_label", "student_prob", "contradiction", "uncertain"]
        ]
        slice_df.to_parquet(slice_out_path, index=False)
        logger.info(f"Dilim yazıldı: {slice_out_path} ({len(slice_df):,} satır)")

        n_total = len(df)
        n_slice = len(slice_df)
        n_contradiction = int(slice_df["contradiction"].sum())
        n_uncertain = int(slice_df["uncertain"].sum())
        n_both = int((slice_df["contradiction"] & slice_df["uncertain"]).sum())

        stats = {
            "n_total": n_total,
            "n_slice": n_slice,
            "slice_ratio": round(n_slice / n_total, 4) if n_total else 0.0,
            "n_contradiction": n_contradiction,
            "n_uncertain": n_uncertain,
            "n_both": n_both,
            "uncertainty_margin": margin,
        }
        logger.info(f"Dilim istatistikleri: {stats}")

        with open(slice_stage_dir / "slice_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        n_samples = min(20, len(slice_df))
        if n_samples:
            samples = slice_df.sample(n=n_samples, random_state=cfg.seed)
            samples.to_csv(slice_stage_dir / "slice_samples.csv", index=False)
            logger.info(f"{n_samples} örnek satır incelenmek üzere kaydedildi: {slice_stage_dir / 'slice_samples.csv'}")

        mark_stage_done(slice_stage_dir, stats)
        return stats
