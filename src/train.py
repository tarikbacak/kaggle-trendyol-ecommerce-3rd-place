"""
Aşama 2: train

Amaç: Gemma teacher'ın etiketlerini (+ gerçek pozitifleri) pseudo-label
olarak kullanarak bir student model (binary classification) eğitmek. Bu,
distillation'ın kalbi: 3.36M satırlık teacher tahminini, çok daha küçük ve
hızlı bir modele (xlm-roberta-large gibi) "damıtıyoruz". Metrik olarak
teacher etiketine karşı macro-F1 kullanılıyor çünkü bu aşamada "gerçek"
etiket teacher'ın kendisi; amaç student'ın teacher'ı ne kadar iyi taklit
ettiğini ölçmek (aşama 4'te zaten teacher ile student'ın ayrıştığı yerleri
ayrıca bulacağız).

Kopma dayanıklılığı: HF Trainer'ın checkpoint mekanizması (save_steps,
save_total_limit) açık; son checkpoint bulunursa otomatik olarak oradan
devam edilir (bkz. _find_resume_checkpoint). Böylece SSH bağlantısı
kopsa/işlem sonlansa bile `train.py` yeniden çalıştırıldığında kaldığı
yerden devam eder; kullanıcı isterse --resume bayrağıyla bu niyeti açıkça
belirtebilir ama davranış otomatik-devam olduğu için bayrak zorunlu değil.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from src.utils import (
    JsonlMetricsLogger,
    check_files_exist,
    log_stage_timing,
    mark_stage_done,
    set_seed,
    stage_done,
    tqdm_kwargs,
)


class MetricsJsonlCallback(TrainerCallback):
    """HF Trainer'ın on_log olayını yakalayıp metrics.jsonl'a yazan callback.
    Konsol/pipeline.log'daki dağınık metin çıktısından bağımsız, sonradan
    grafik çizmek için makine-okunabilir bir kayıt tutuyoruz."""

    def __init__(self, jsonl_logger: JsonlMetricsLogger):
        self.jsonl_logger = jsonl_logger

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        record = {"step": state.global_step, "epoch": state.epoch, **logs}
        self.jsonl_logger.log(record)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"macro_f1": macro_f1}


def _find_resume_checkpoint(checkpoints_dir: Path, logger: logging.Logger) -> str | None:
    if not checkpoints_dir.exists():
        return None
    last_ckpt = get_last_checkpoint(str(checkpoints_dir))
    if last_ckpt:
        logger.info(f"Var olan checkpoint bulundu, oradan devam edilecek: {last_ckpt}")
    return last_ckpt


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False, resume: bool = False) -> dict:
    exp_name = cfg.experiment.name
    final_model_dir = Path(cfg.paths.models_dir) / exp_name

    if stage_done(final_model_dir) and not force:
        logger.info(f"train aşaması zaten tamamlanmış ({final_model_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    prepared_dir = run_dir / "prepared"
    check_files_exist(
        {
            "prepared/train": prepared_dir / "train",
            "prepared/val": prepared_dir / "val",
        }
    )

    set_seed(cfg.seed)

    # TF32: H100'de matmul/conv hızlanması için açılıyor; bf16 ile birlikte
    # kullanıldığında sayısal doğruluktan neredeyse ödün vermeden hız kazandırır.
    if cfg.train.get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    with log_stage_timing(logger, "train"):
        logger.info(f"Model yükleniyor: {cfg.model.name}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
        model = AutoModelForSequenceClassification.from_pretrained(cfg.model.name, num_labels=2)

        train_ds = load_from_disk(str(prepared_dir / "train"))
        val_ds = load_from_disk(str(prepared_dir / "val"))
        logger.info(f"Veri yüklendi: train={len(train_ds):,}  val={len(val_ds):,}")

        collator = DataCollatorWithPadding(tokenizer=tokenizer)

        checkpoints_dir = run_dir / "checkpoints"
        resume_ckpt = _find_resume_checkpoint(checkpoints_dir, logger)
        if resume and not resume_ckpt:
            logger.warning("--resume verildi ama checkpoints/ altında devam edilecek bir checkpoint bulunamadı; sıfırdan başlanıyor.")

        args = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=cfg.train.batch_size,
            per_device_eval_batch_size=cfg.train.batch_size,
            gradient_accumulation_steps=cfg.train.grad_accum,
            learning_rate=cfg.train.lr,
            num_train_epochs=cfg.train.epochs,
            warmup_ratio=cfg.train.warmup_ratio,
            weight_decay=cfg.train.weight_decay,
            bf16=cfg.train.get("bf16", True),
            tf32=cfg.train.get("tf32", True),
            eval_strategy="steps",
            eval_steps=cfg.train.eval_steps,
            save_strategy="steps",
            save_steps=cfg.train.save_steps,
            save_total_limit=cfg.train.save_total_limit,
            logging_steps=cfg.train.logging_steps,
            logging_dir=str(run_dir / "tb_logs"),
            dataloader_num_workers=cfg.train.dataloader_num_workers,
            dataloader_pin_memory=cfg.train.get("dataloader_pin_memory", True),
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            report_to=[],  # wandb vb. harici servislere göndermiyoruz
            seed=cfg.seed,
            disable_tqdm=False,
        )

        jsonl_logger = JsonlMetricsLogger(run_dir / "metrics.jsonl")
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=_compute_metrics,
            callbacks=[MetricsJsonlCallback(jsonl_logger)],
        )

        logger.info(f"Eğitim başlıyor (resume_from_checkpoint={resume_ckpt})")
        trainer.train(resume_from_checkpoint=resume_ckpt)

        eval_metrics = trainer.evaluate()
        logger.info(f"Final validasyon metrikleri: {eval_metrics}")
        jsonl_logger.log({"event": "final_eval", **eval_metrics})

        final_model_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_model_dir))
        tokenizer.save_pretrained(str(final_model_dir))
        logger.info(f"Final model kaydedildi: {final_model_dir}")

        stats = {"val_macro_f1": eval_metrics.get("eval_macro_f1"), "n_train": len(train_ds), "n_val": len(val_ds)}
        mark_stage_done(final_model_dir, stats)
        return stats
