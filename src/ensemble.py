"""
Aşama: ensemble (opsiyonel — birden fazla deneyin student'ını birleştirir)

Amaç: Farklı student modellerin (ör. exp01 XLM-R-large ile exp02 BERTurk)
infer aşamasında ürettiği P(relevant) olasılıklarını id bazında ağırlıklı
ortalayıp, sonucu sanki TEK bir student'ın çıktısıymış gibi yeni bir run
dizinine yazmak. Böylece pipeline'ın geri kalanı (slice -> relabel -> merge)
HİÇBİR değişiklik olmadan bu "sanal student" üzerinde çalışır:

  - slice: ortalama olasılık teacher ile çelişiyor ya da kararsızsa dilime alır
  - relabel: config'de output_filename mevcut Qwen dosyasına işaret ederse,
    delta-only mantık sayesinde sadece dilime YENİ giren satırlar Qwen'e gider
  - merge: teacher + ensemble olasılığı + Qwen ile normal şekilde birleşir

Neden ayrı bir aşama (merge içinde bir strateji değil): Ensemble'ın asıl
gücü sadece merge'deki karara değil, DİLİMİN KENDİSİNİN yeniden
tanımlanmasına yansımasında. İki model bireysel olarak %0.83 oranında
farklı karar veriyor; ortalama olasılık, tek modelin "emin ama yanlış"
olduğu satırları kararsızlık bölgesine çekip Qwen hakemliğine gönderebilir.
Merge içinde geç bir ortalama bu satırları hiç göremezdi çünkü dilim çoktan
tek modelin olasılığına göre kesilmiş olurdu.

Kullanım: kaynak deneylerin infer aşamalarının tamamlanmış olması gerekir.
Ağırlıklar config'den ayarlanabilir (varsayılan eşit ağırlık); leaderboard
skorları farklılaşırsa iyi modele daha yüksek ağırlık vermek için.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pandas as pd

from src.utils import (
    check_files_exist,
    get_or_create_run_dir,
    log_stage_timing,
    mark_stage_done,
    stage_done,
)


def _resolve_source_run_dir(source_exp_name: str, runs_root: str | Path) -> Path:
    """Kaynak deney adından ('exp01_xlmr' gibi) en güncel run dizinini bulur.
    get_or_create_run_dir'ın 'var olanı bul' davranışını kullanıyoruz; kaynak
    deney hiç koşulmamışsa yeni boş dizin yaratmak yerine anlaşılır bir hata
    vermek için önce glob ile varlık kontrolü yapıyoruz."""
    runs_root = Path(runs_root)
    candidates = sorted(p for p in runs_root.glob(f"{source_exp_name}_*") if p.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"Ensemble kaynağı '{source_exp_name}' için {runs_root} altında hiç run dizini yok.\n"
            f"Önce o deneyin prepare/train/infer aşamalarını çalıştırın."
        )
    return candidates[-1]


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False) -> dict:
    infer_out_dir = run_dir / "infer"
    if stage_done(infer_out_dir) and not force:
        logger.info(f"ensemble aşaması zaten tamamlanmış ({infer_out_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    sources = cfg.get("ensemble", {}).get("sources")
    if not sources:
        raise ValueError(
            "Config'de ensemble.sources tanımlı değil. Örnek:\n"
            "ensemble:\n  sources: [\"exp01_xlmr\", \"exp02_bertturk\"]"
        )
    weights = cfg.get("ensemble", {}).get("weights")
    if weights is None:
        weights = [1.0] * len(sources)
    if len(weights) != len(sources):
        raise ValueError(
            f"ensemble.weights uzunluğu ({len(weights)}) sources ile ({len(sources)}) eşleşmiyor."
        )

    with log_stage_timing(logger, "ensemble"):
        source_dirs = [_resolve_source_run_dir(s, cfg.paths.runs_dir) for s in sources]
        probs_paths = {s: d / "infer" / "probs.parquet" for s, d in zip(sources, source_dirs)}
        check_files_exist({f"{s} infer çıktısı": p for s, p in probs_paths.items()})

        frames = []
        for source, path in probs_paths.items():
            df = pd.read_parquet(path).rename(columns={"prob": f"prob_{source}"})
            frames.append(df.set_index("id"))
            logger.info(f"Kaynak yüklendi: {source} -> {path} ({len(df):,} satır)")

        combined = pd.concat(frames, axis=1, join="outer")
        n_missing = int(combined.isna().any(axis=1).sum())
        if n_missing:
            # Kaynaklar aynı submission_pairs üzerinde koştuğu için id kümeleri
            # normalde birebir aynı olmalı; değilse bir infer yarım kalmış
            # demektir ve sessizce ortalamak yanıltıcı bir submission üretir.
            raise RuntimeError(
                f"Sanity check BAŞARISIZ: {n_missing:,} satır bazı kaynaklarda eksik — "
                f"kaynak infer'lardan biri tamamlanmamış olabilir. Ensemble üretilmedi."
            )

        total_w = sum(weights)
        ensemble_prob = sum(
            combined[f"prob_{s}"] * w for s, w in zip(sources, weights)
        ) / total_w
        out_df = ensemble_prob.rename("prob").reset_index()

        infer_out_dir.mkdir(parents=True, exist_ok=True)
        out_path = infer_out_dir / "probs.parquet"
        out_df.to_parquet(out_path, index=False)
        logger.info(f"Ensemble olasılıkları yazıldı: {out_path} ({len(out_df):,} satır)")

        # Kaynak modellerin ortalamadan sapmasını raporla — iki model ne kadar
        # ayrışıyorsa ensemble'ın (ve sonrasında Qwen hakemliğinin) katkı
        # potansiyeli o kadar yüksek.
        disagreement = (
            (combined[f"prob_{sources[0]}"] >= 0.5) != (combined[f"prob_{sources[-1]}"] >= 0.5)
        ).mean()
        logger.info(f"Kaynaklar arası karar ayrışma oranı: {disagreement:.4%}")

        # slice aşaması run_dir/prepared/text_lookup.parquet bekliyor; metin
        # şablonu deneyler arasında aynı olduğu için ilk kaynağınkini kopyalamak
        # yeterli (tokenizer farkı text_lookup'ı etkilemez, o ham metindir).
        text_lookup_src = source_dirs[0] / "prepared" / "text_lookup.parquet"
        text_lookup_dst = run_dir / "prepared" / "text_lookup.parquet"
        if not text_lookup_dst.exists():
            check_files_exist({f"{sources[0]} text_lookup": text_lookup_src})
            text_lookup_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(text_lookup_src, text_lookup_dst)
            logger.info(f"text_lookup kopyalandı: {text_lookup_src} -> {text_lookup_dst}")

        stats = {
            "n_rows": len(out_df),
            "sources": list(sources),
            "weights": list(weights),
            "source_disagreement_ratio": round(float(disagreement), 4),
        }
        mark_stage_done(infer_out_dir, stats)
        return stats
