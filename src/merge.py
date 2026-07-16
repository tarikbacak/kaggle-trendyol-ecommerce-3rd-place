"""
Aşama 5: merge

Amaç: Nihai submission'ı üretmek.
  - Dilim DIŞINDAKİ satırlar: teacher (gemma) etiketi aynen korunur.
  - Dilim İÇİNDEKİ satırlar: config'deki merge.strategy'ye göre teacher,
    student ve (varsa) outputs/relabels/ altındaki harici LLM tahminleri
    birleştirilerek karar verilir.

outputs/relabels/ altına konan dosyalar bu pipeline'ın DIŞINDA, kullanıcı
tarafından (güçlü bir LLM ile dilimi yeniden etiketleyerek) üretiliyor.
Burada 0..N tane böyle dosya bulunup otomatik olarak ensemble'a katılıyor;
hiç dosya yoksa merge yine de çalışır ama sadece teacher+student ile karar
verir (bu durum loglanır, submission üretimini engellemez).

Sanity check'ler başarısız olursa submission YAZILMAZ — yarım/bozuk bir
submission dosyasının farkedilmeden Kaggle'a yüklenmesindense, pipeline'ın
burada durup açıkça hata vermesi tercih ediliyor.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import check_files_exist, ensure_dir, log_stage_timing, mark_stage_done, stage_done


def _load_relabel_files(relabels_dir: Path, logger: logging.Logger) -> dict[str, pd.DataFrame]:
    """outputs/relabels/ altındaki id,prob formatlı dosyaları bulur.
    Her dosya bağımsız bir 'hakem' (harici LLM koşusu) olarak ele alınır."""
    relabels_dir = ensure_dir(relabels_dir)
    files = sorted(list(relabels_dir.glob("*.csv")) + list(relabels_dir.glob("*.parquet")))
    result: dict[str, pd.DataFrame] = {}
    for f in files:
        df = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
        if not {"id", "prob"}.issubset(df.columns):
            raise ValueError(
                f"Harici relabel dosyası beklenen formatta değil: {f}\n"
                f"'id' ve 'prob' kolonları bulunmalı, bulunanlar: {list(df.columns)}"
            )
        df = df[["id", "prob"]].rename(columns={"prob": f"relabel_{f.stem}"})
        result[f.stem] = df
        logger.info(f"Relabel dosyası bulundu: {f} ({len(df):,} satır)")
    if not result:
        logger.warning(
            "outputs/relabels/ altında hiç dosya bulunamadı; dilim içindeki satırlar için "
            "sadece teacher + student tahmini kullanılacak."
        )
    return result


def _resolve_slice_labels(slice_df: pd.DataFrame, relabel_frames: dict[str, pd.DataFrame], cfg, logger: logging.Logger) -> pd.DataFrame:
    """Dilim içindeki satırlar için, config'deki stratejiye göre nihai etiketi hesaplar."""
    df = slice_df.copy()
    for stem, rdf in relabel_frames.items():
        df = df.merge(rdf, on="id", how="left")
    relabel_cols = [f"relabel_{stem}" for stem in relabel_frames]

    strategy = cfg.merge.strategy
    if strategy == "teacher_only":
        df["final_label"] = df["teacher_label"].astype(int)

    elif strategy == "majority_vote":
        # Her satır için mevcut oyları (teacher, student, her relabel) topluyoruz.
        # NaN olan relabel'lar (o dosyanın o id'yi kapsamaması) oylamaya katılmaz.
        vote_cols = ["teacher_label"] + ["student_pred_vote"] + [f"{c}_vote" for c in relabel_cols]
        df["student_pred_vote"] = (df["student_prob"] >= 0.5).astype(int)
        for c in relabel_cols:
            df[f"{c}_vote"] = (df[c] >= 0.5).astype("float")  # NaN kalabilir, aşağıda ortalamada göz ardı edilir

        vote_matrix = df[["teacher_label", "student_pred_vote"] + [f"{c}_vote" for c in relabel_cols]]
        vote_mean = vote_matrix.mean(axis=1, skipna=True)
        n_votes = vote_matrix.notna().sum(axis=1)
        is_tie = (vote_mean == 0.5)
        df["final_label"] = np.where(vote_mean > 0.5, 1, np.where(vote_mean < 0.5, 0, df["teacher_label"])).astype(int)
        n_ties = int(is_tie.sum())
        if n_ties:
            logger.info(f"Oylamada berabere kalan {n_ties:,} satırda teacher etiketi tie-break olarak kullanıldı.")

    elif strategy == "prob_mean":
        # Teacher'ın kendisi bir olasılık değil sabit bir etiket olduğu için
        # (0 ya da 1), prob_mean stratejisinde bilinçli olarak ortalamaya
        # KATILMIYOR: amaç, teacher'ın zaten şüpheli olduğu bu dilimde
        # sürekli olasılık üreten kaynaklara (student + harici relabel'lar)
        # güvenmek. Sadece student varsa (relabel henüz gelmediyse) student
        # tek başına ortalamayı belirler.
        prob_cols = ["student_prob"] + relabel_cols
        df["prob_mean"] = df[prob_cols].mean(axis=1, skipna=True)
        threshold = cfg.merge.prob_mean_threshold
        df["final_label"] = (df["prob_mean"] >= threshold).astype(int)

    else:
        raise ValueError(
            f"Bilinmeyen merge.strategy: '{strategy}'. Geçerli değerler: "
            f"majority_vote | prob_mean | teacher_only"
        )

    return df


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False) -> dict:
    exp_name = cfg.experiment.name
    merge_dir = run_dir / "merge"

    if stage_done(merge_dir) and not force:
        logger.info(f"merge aşaması zaten tamamlanmış ({merge_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    slice_path = Path(cfg.paths.slices_dir) / f"{exp_name}.parquet"
    check_files_exist(
        {
            "submission_pairs_csv": cfg.paths.submission_pairs_csv,
            "gemma_labels_csv": cfg.paths.gemma_labels_csv,
            f"slice ({slice_path})": slice_path,
        }
    )
    merge_dir.mkdir(parents=True, exist_ok=True)

    with log_stage_timing(logger, "merge"):
        submission_pairs = pd.read_csv(cfg.paths.submission_pairs_csv, dtype=str)
        teacher = pd.read_csv(cfg.paths.gemma_labels_csv, dtype={"id": str, "prediction": "int64"})
        teacher = teacher.rename(columns={"prediction": "teacher_label"})
        slice_df = pd.read_parquet(slice_path)

        relabel_frames = _load_relabel_files(Path(cfg.paths.relabels_dir), logger)
        resolved_slice = _resolve_slice_labels(slice_df, relabel_frames, cfg, logger)

        # Baz: teacher etiketi TÜM submission satırları için (dilim dışı dahil).
        final_df = submission_pairs[["id"]].merge(teacher, on="id", how="left")
        if final_df["teacher_label"].isna().any():
            missing_ids = final_df.loc[final_df["teacher_label"].isna(), "id"].tolist()[:5]
            raise RuntimeError(
                f"Sanity check BAŞARISIZ: {final_df['teacher_label'].isna().sum():,} submission satırı için "
                f"teacher etiketi bulunamadı (örnek id'ler: {missing_ids}). Submission yazılmadı."
            )
        final_df["prediction"] = final_df["teacher_label"].astype(int)

        # Dilim içindeki satırları hesaplanan final_label ile güncelle.
        update_map = resolved_slice.set_index("id")["final_label"]
        mask = final_df["id"].isin(update_map.index)
        final_df.loc[mask, "prediction"] = final_df.loc[mask, "id"].map(update_map).astype(int)

        # ------------------------------------------------------------------
        # Zorunlu sanity check'ler — herhangi biri başarısız olursa submission
        # YAZILMAZ, hata fırlatılır.
        # ------------------------------------------------------------------
        submission_ids = set(submission_pairs["id"])
        final_ids = set(final_df["id"])
        if len(final_df) != len(submission_pairs) or final_ids != submission_ids:
            raise RuntimeError(
                "Sanity check BAŞARISIZ: satır sayısı ya da id kümesi submission_pairs.csv ile "
                f"birebir eşleşmiyor (final={len(final_df):,}, beklenen={len(submission_pairs):,}, "
                f"id kümesi eşit mi={final_ids == submission_ids}). Submission yazılmadı."
            )
        if not final_df["prediction"].isin([0, 1]).all() or final_df["prediction"].isna().any():
            bad_values = sorted(set(final_df["prediction"].unique()) - {0, 1})
            raise RuntimeError(
                f"Sanity check BAŞARISIZ: prediction kolonu {{0,1}} dışında değer içeriyor: {bad_values}. "
                f"Submission yazılmadı."
            )

        diff_mask = final_df["prediction"] != final_df["teacher_label"]
        diff_ratio = float(diff_mask.mean())
        diff_count = int(diff_mask.sum())
        logger.info(f"Teacher'dan farklı satır oranı: {diff_ratio:.4%} ({diff_count:,} / {len(final_df):,})")

        # Değişen satırlardan (varsa) küçük bir örnek her koşulda kaydedilir;
        # incelemeyi kolaylaştırır. Oran uyarı eşiğini aşarsa ek olarak
        # WARNING loglanır (dosya içeriği aynı, sadece dikkat çekmek amaçlı).
        max_diff = cfg.merge.get("max_diff_ratio_warn", 0.10)
        if diff_ratio > max_diff:
            logger.warning(
                f"UYARI: teacher'dan farklılaşan satır oranı %{max_diff*100:.0f} eşiğini aştı "
                f"({diff_ratio:.2%}). Değişen 20 örnek satır incelenmek üzere kaydedildi "
                f"(merge/changed_samples.csv)."
            )
        if diff_count:
            changed_ids = final_df.loc[diff_mask, "id"]
            sample_ids = changed_ids.sample(n=min(20, len(changed_ids)), random_state=cfg.seed)
            sample_context = resolved_slice[resolved_slice["id"].isin(sample_ids)].copy()
            sample_context = sample_context.merge(final_df[["id", "prediction"]], on="id", how="left")
            sample_context.to_csv(merge_dir / "changed_samples.csv", index=False)

        # submission_pairs.csv ile aynı satır SIRASINI koruyoruz (Kaggle id
        # bazlı değerlendirse de, sıra tutarlılığı ekstra bir güvence).
        output = submission_pairs[["id"]].merge(final_df[["id", "prediction"]], on="id", how="left")
        submission_path = merge_dir / "submission.csv"
        output.to_csv(submission_path, index=False)

        canonical_path = Path(cfg.paths.outputs_dir) / f"submission_{exp_name}.csv"
        output.to_csv(canonical_path, index=False)
        logger.info(f"Submission yazıldı: {submission_path} ve {canonical_path}")

        stats = {
            "n_total": len(output),
            "n_slice": len(slice_df),
            "n_relabel_files": len(relabel_frames),
            "strategy": cfg.merge.strategy,
            "diff_ratio": round(diff_ratio, 4),
            "diff_count": diff_count,
        }
        with open(merge_dir / "merge_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        mark_stage_done(merge_dir, stats)
        return stats
