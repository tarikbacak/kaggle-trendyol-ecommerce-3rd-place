"""
CLI giriş noktası: `python -m src.run --config <yaml> --stage <aşama>`

Bu script sadece YÖNLENDİRME yapar: config'i yükler, run dizinini bulur/
oluşturur, logging'i kurar ve ilgili aşama modülünün run() fonksiyonunu
çağırır. İş mantığının kendisi src/data_prep.py, train.py, infer.py,
slice.py, merge.py içinde. Böylece her aşama hem CLI'dan hem de (istenirse)
başka bir Python scriptinden bağımsız olarak çağrılabilir.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

from src import data_prep, ensemble, infer, merge, slice as slice_stage, train
from src.config import load_config
from src.utils import append_registry, get_or_create_run_dir, registry_row, save_resolved_config, setup_logging

# relabel BİLEREK burada import edilmiyor: vLLM gibi ağır/kırılgan bir
# bağımlılık getiriyor, sadece "relabel" aşaması gerçekten çağrıldığında
# (bkz. _run_single_stage) lazy olarak import ediliyor ki vLLM kurulu
# değilse/bozuksa diğer aşamalar (prepare/train/infer/slice/merge) bundan
# hiç etkilenmesin.
STAGE_ORDER = ["prepare", "train", "infer", "slice", "relabel", "merge"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trendyol distillation + re-labeling pipeline")
    parser.add_argument("--config", required=True, help="src/configs/ altındaki deney config dosyası")
    parser.add_argument(
        "--stage",
        required=True,
        # "ensemble" sıralı akışın (all) parçası değil: kaynak deneylerin
        # infer'ları bitmişken, train/infer gerektirmeyen bir birleştirme
        # aşamasıdır ve slice'tan önce elle çağrılır (bkz. README).
        choices=STAGE_ORDER + ["ensemble", "all"],
        help="Çalıştırılacak aşama ('all' hepsini sırayla koşturur; 'ensemble' yalnızca elle çağrılır)",
    )
    parser.add_argument("--resume", action="store_true", help="train aşamasında son checkpoint'ten devam et")
    parser.add_argument(
        "--force", action="store_true", help="Aşama daha önce tamamlanmış olsa bile yeniden çalıştır"
    )
    parser.add_argument(
        "--new-run",
        action="store_true",
        help="Aynı deney için var olan run dizinini kullanmak yerine yepyeni bir run başlat",
    )
    return parser.parse_args()


def _run_single_stage(stage: str, cfg, run_dir, logger, args) -> dict:
    if stage == "prepare":
        return data_prep.run(cfg, run_dir, logger, force=args.force)
    if stage == "train":
        return train.run(cfg, run_dir, logger, force=args.force, resume=args.resume)
    if stage == "infer":
        return infer.run(cfg, run_dir, logger, force=args.force)
    if stage == "ensemble":
        return ensemble.run(cfg, run_dir, logger, force=args.force)
    if stage == "slice":
        return slice_stage.run(cfg, run_dir, logger, force=args.force)
    if stage == "relabel":
        from src import relabel  # lazy import — bkz. yukarıdaki STAGE_ORDER notu

        return relabel.run(cfg, run_dir, logger, force=args.force)
    if stage == "merge":
        return merge.run(cfg, run_dir, logger, force=args.force)
    raise ValueError(f"Bilinmeyen aşama: {stage}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    exp_name = cfg.experiment.name

    run_dir = get_or_create_run_dir(exp_name, cfg.paths.runs_dir, new_run=args.new_run)
    stages = STAGE_ORDER if args.stage == "all" else [args.stage]

    for stage in stages:
        logger = setup_logging(run_dir, stage)
        save_resolved_config(cfg, run_dir)
        start = time.time()
        try:
            stats = _run_single_stage(stage, cfg, run_dir, logger, args)
            elapsed = time.time() - start
            status = "skipped" if stats.get("skipped") else "success"
            logger.info(f"AŞAMA TAMAMLANDI: {stage} ({status}), süre={elapsed:.1f}sn")
            append_registry(cfg.paths.runs_dir, registry_row(run_dir, cfg, stage, status, stats))
        except Exception as exc:  # noqa: BLE001 - pipeline'ın en dış katmanı, hatayı loglayıp registry'e yazmalı
            logger.error(f"AŞAMA BAŞARISIZ: {stage} — {exc}")
            logger.error(traceback.format_exc())
            append_registry(cfg.paths.runs_dir, registry_row(run_dir, cfg, stage, "failed", {"error": str(exc)}))
            sys.exit(1)


if __name__ == "__main__":
    main()
