"""
Aşama 3: infer

Amaç: Eğitilen student model ile submission_pairs.csv'deki 3.36M satırın
TAMAMI için P(relevant) olasılığını üretmek.

Neden shard'lara bölüyoruz: 3.36M satırlık bir inference işlemi saatler
sürebilir; SSH kopması/sunucu yeniden başlaması gibi durumlarda en baştan
başlamak büyük zaman kaybı olur. Bunun yerine veri örn. 50K'lık parçalara
(shard) bölünür, her shard kendi parquet dosyasına yazılır ve zaten
tamamlanmış shard'lar bir sonraki çalıştırmada atlanır. Bu da "her aşama
kaldığı yerden devam edebilmeli" gereksinimini shard granülerliğinde
karşılar (checkpoint mantığının inference karşılığı).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.utils import check_files_exist, log_stage_timing, mark_stage_done, set_seed, stage_done, tqdm_kwargs


def _predict_shard(model, loader, device) -> tuple[list[str], list[float]]:
    """Tek bir shard için batch batch forward pass; bf16 autocast ile H100'de
    hızlandırılmış. id'ler ve olasılıklar TEK geçişte, aynı batch sırasıyla
    toplanır (DataLoader shuffle=False olduğundan sıra deterministiktir)."""
    ids: list[str] = []
    probs: list[float] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="shard içi batch", leave=False, **tqdm_kwargs()):
            batch_ids = batch["id"]
            model_inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "id"}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**model_inputs).logits
            batch_probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            ids.extend(batch_ids)
            probs.extend(batch_probs.cpu().tolist())
    return ids, probs


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False) -> dict:
    infer_out_dir = run_dir / "infer"
    combined_path = infer_out_dir / "probs.parquet"
    if stage_done(infer_out_dir) and not force:
        logger.info(f"infer aşaması zaten tamamlanmış ({infer_out_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    exp_name = cfg.experiment.name
    model_dir = Path(cfg.paths.models_dir) / exp_name
    prepared_dir = run_dir / "prepared"
    check_files_exist(
        {
            f"models/{exp_name} (eğitilmiş model)": model_dir,
            "prepared/infer": prepared_dir / "infer",
        }
    )

    set_seed(cfg.seed)
    shards_dir = infer_out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    with log_stage_timing(logger, "infer"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Model yükleniyor: {model_dir} (device={device})")
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
        model.eval()

        infer_ds = load_from_disk(str(prepared_dir / "infer"))
        n_total = len(infer_ds)
        shard_size = cfg.infer.shard_size
        n_shards = (n_total + shard_size - 1) // shard_size
        logger.info(f"Toplam {n_total:,} satır, {n_shards} shard'a bölünüyor (shard_size={shard_size:,})")

        collator = DataCollatorWithPadding(tokenizer=tokenizer)

        def collate_with_id(features):
            ids = [f["id"] for f in features]
            stripped = [{k: v for k, v in f.items() if k != "id"} for f in features]
            batch = collator(stripped)
            batch["id"] = ids
            return batch

        n_skipped = 0
        for shard_idx in tqdm(range(n_shards), desc="shard'lar", **tqdm_kwargs()):
            shard_path = shards_dir / f"shard_{shard_idx:05d}.parquet"
            if shard_path.exists():
                n_skipped += 1
                continue

            start = shard_idx * shard_size
            end = min(start + shard_size, n_total)
            shard_ds = infer_ds.select(range(start, end))
            loader = DataLoader(
                shard_ds,
                batch_size=cfg.infer.batch_size,
                shuffle=False,
                collate_fn=collate_with_id,
                num_workers=2,
                pin_memory=True,
            )

            ids, probs = _predict_shard(model, loader, device)

            shard_df = pd.DataFrame({"id": ids, "prob": probs})
            shard_df.to_parquet(shard_path, index=False)

        if n_skipped:
            logger.info(f"{n_skipped} shard zaten tamamlanmıştı, atlandı (resume).")

        logger.info("Tüm shard'lar birleştiriliyor...")
        shard_files = sorted(shards_dir.glob("shard_*.parquet"))
        all_df = pd.concat([pd.read_parquet(f) for f in shard_files], axis=0, ignore_index=True)
        all_df = all_df.drop_duplicates(subset="id", keep="last")
        all_df.to_parquet(combined_path, index=False)
        logger.info(f"Birleştirilmiş olasılıklar kaydedildi: {combined_path} ({len(all_df):,} satır)")

        stats = {"n_rows": len(all_df), "n_shards": n_shards}
        mark_stage_done(infer_out_dir, stats)
        return stats
