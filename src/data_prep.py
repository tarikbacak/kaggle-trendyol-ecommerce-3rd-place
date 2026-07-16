"""
Aşama 1: prepare

Amaç: Ham CSV'leri (pairs + terms + items + gemma etiketleri) birleştirip,
her (arama terimi, ürün) çifti için tek bir metin oluşturmak, tokenize etmek
ve sonucu Arrow formatında diske yazmak. Bu aşama bir kez çalışır; train/
infer aşamaları burada üretilen dataset'i okur, ham CSV'lere bir daha
dokunmaz. Böylece hem tekrar tekrar aynı pahalı join/tokenize işini
yapmayız hem de her deney kendi tokenizer/max_length/şablon ayarıyla
bağımsız bir "prepared" veri kümesine sahip olur.

Üretilen iki veri kümesi:
  - "labeled" (train + val'e bölünür): training_pairs.csv'deki gerçek
    pozitifler + submission_pairs.csv'nin TAMAMI (gemma pseudo-label'ları
    ile). Bu, aşama 2'de student modelin öğreneceği veri.
  - "infer": submission_pairs.csv'nin tamamı (id + tokenize edilmiş metin,
    etiketsiz) — aşama 3'te student'ın P(relevant) üreteceği veri kümesi.
    (İçerik olarak "labeled" kümesindeki pseudo-label satırlarıyla aynı
    çiftleri kapsar, ama burada etiket YOK; amaç student'ın kendi
    tahminini üretmesi.)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.utils import build_text_template, check_files_exist, log_stage_timing, mark_stage_done, stage_done


def _load_raw_tables(cfg, logger: logging.Logger) -> dict[str, pd.DataFrame]:
    """Ham CSV'leri okur. dtype=str kullanıyoruz çünkü term_id/item_id/id
    kolonları saf anahtar (join key); sayısal yorumlanıp hassasiyet
    kaybetmesin ya da baştaki sıfırlar silinmesin istiyoruz."""
    paths = cfg.paths
    check_files_exist(
        {
            "items_csv": paths.items_csv,
            "terms_csv": paths.terms_csv,
            "training_pairs_csv": paths.training_pairs_csv,
            "submission_pairs_csv": paths.submission_pairs_csv,
            "gemma_labels_csv": paths.gemma_labels_csv,
        }
    )

    items = pd.read_csv(paths.items_csv, dtype=str, keep_default_na=False, na_values=[""])
    terms = pd.read_csv(paths.terms_csv, dtype=str, keep_default_na=False, na_values=[""])
    training_pairs = pd.read_csv(paths.training_pairs_csv, dtype=str)
    submission_pairs = pd.read_csv(paths.submission_pairs_csv, dtype=str)
    gemma_labels = pd.read_csv(paths.gemma_labels_csv, dtype={"id": str, "prediction": "int64"})

    logger.info(
        f"Ham veriler yüklendi: items={len(items):,}  terms={len(terms):,}  "
        f"training_pairs={len(training_pairs):,}  submission_pairs={len(submission_pairs):,}  "
        f"gemma_labels={len(gemma_labels):,}"
    )
    return {
        "items": items,
        "terms": terms,
        "training_pairs": training_pairs,
        "submission_pairs": submission_pairs,
        "gemma_labels": gemma_labels,
    }


def _build_labeled_and_infer_frames(
    tables: dict[str, pd.DataFrame], logger: logging.Logger, debug_n_rows: int | None, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    training_pairs (gerçek pozitifler) ile submission_pairs+gemma
    (pseudo-label'lı test çiftleri) birleştirilerek "labeled" küme
    oluşturulur; ayrıca "infer" kümesi (submission_pairs'ın tamamı,
    etiketsiz) döndürülür.

    Çakışma kuralı: "id çakışması varsa test çifti öncelikli" — hem 'id'
    hem de (term_id, item_id) çifti üzerinden dedup yapılıyor, ve pseudo
    (test) satırları concat sırasında SONRA eklenip keep='last' ile
    tutuluyor; böylece bir çakışma olursa test çiftinin (gemma etiketli)
    versiyonu kazanır, training_pairs'daki zorla label=1 versiyonu değil.
    """
    submission_pairs = tables["submission_pairs"]
    gemma_labels = tables["gemma_labels"]
    training_pairs = tables["training_pairs"]

    pseudo = submission_pairs.merge(gemma_labels, on="id", how="inner")
    if len(pseudo) != len(submission_pairs):
        logger.warning(
            f"UYARI: submission_pairs ({len(submission_pairs):,}) ile gemma_labels eşleşmesi "
            f"tam değil, {len(pseudo):,} satır eşleşti. Eksik satırlar atlanacak."
        )
    pseudo = pseudo.rename(columns={"prediction": "label"})
    pseudo["label"] = pseudo["label"].astype("int64")
    pseudo["source"] = "test_pseudo"

    true_pos = training_pairs.copy()
    true_pos["label"] = 1
    true_pos["label"] = true_pos["label"].astype("int64")
    true_pos["source"] = "train_true_positive"

    if debug_n_rows:
        # Hızlı uçtan-uca test için: hem pseudo hem true_pos'tan orantılı,
        # deterministik (seed'li) bir örneklem alınır. head() değil sample()
        # kullanıyoruz ki dosyanın başındaki sıralı bloklara bağımlı
        # olmayan, rastgele ama tekrarlanabilir bir küme elde edelim.
        n_pseudo = min(debug_n_rows, len(pseudo))
        n_true = min(max(debug_n_rows // 10, 1), len(true_pos))
        pseudo = pseudo.sample(n=n_pseudo, random_state=seed).reset_index(drop=True)
        true_pos = true_pos.sample(n=n_true, random_state=seed).reset_index(drop=True)
        logger.info(f"[debug_n_rows={debug_n_rows}] pseudo={len(pseudo):,} true_pos={len(true_pos):,} satıra düşürüldü")

    combined = pd.concat([true_pos, pseudo], axis=0, ignore_index=True)
    n_before = len(combined)
    combined = combined.drop_duplicates(subset="id", keep="last")
    combined = combined.drop_duplicates(subset=["term_id", "item_id"], keep="last")
    n_after = len(combined)
    if n_before != n_after:
        logger.info(
            f"Çakışan {n_before - n_after:,} satır dedup edildi (test çifti önceliklendi); "
            f"labeled küme boyutu={n_after:,}"
        )

    infer_frame = pseudo[["id", "term_id", "item_id"]].copy()
    return combined, infer_frame


def _attach_text(df: pd.DataFrame, tables: dict[str, pd.DataFrame], cfg, logger: logging.Logger) -> pd.DataFrame:
    """terms ve items tablolarını join edip 'text' kolonunu üretir."""
    terms = tables["terms"]
    items = tables["items"]

    df = df.merge(terms, on="term_id", how="left")
    df = df.merge(items, on="item_id", how="left")

    missing_query = df["query"].isna().sum()
    missing_title = df["title"].isna().sum()
    if missing_query or missing_title:
        logger.warning(
            f"UYARI: join sonrası eksik alan var — query eksik={missing_query:,}, "
            f"title eksik={missing_title:,}. Bu satırlar boş metinle devam edecek."
        )

    df["text"] = build_text_template(
        query=df["query"],
        title=df["title"],
        category=df["category"],
        brand=df["brand"],
        gender=df["gender"],
        age_group=df["age_group"],
        attributes=df["attributes"],
        template_cfg=cfg.text_template,
    )
    return df


def _tokenize_to_dataset(
    df: pd.DataFrame, tokenizer, max_length: int, num_proc: int, has_label: bool, logger: logging.Logger
) -> Dataset:
    keep_cols = ["id", "text"] + (["label"] if has_label else [])
    ds = Dataset.from_pandas(df[keep_cols].reset_index(drop=True), preserve_index=False)

    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    # Padding burada yapılmıyor (dynamic padding train/infer aşamasında
    # DataCollatorWithPadding ile yapılacak) — böylece diskte gereksiz
    # dolgu (padding) baytı taşımıyoruz, batch'ler kendi içindeki en uzun
    # örneğe göre pad edilir, bu da daha az gereksiz hesaplama demektir.
    ds = ds.map(
        _tok,
        batched=True,
        num_proc=max(1, num_proc),
        remove_columns=["text"],
        desc="tokenize",
    )
    logger.info(f"Tokenize edildi: {len(ds):,} satır (has_label={has_label})")
    return ds


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False) -> dict:
    prepared_dir = run_dir / "prepared"
    if stage_done(prepared_dir) and not force:
        logger.info(f"prepare aşaması zaten tamamlanmış ({prepared_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    prepared_dir.mkdir(parents=True, exist_ok=True)

    with log_stage_timing(logger, "prepare"):
        tables = _load_raw_tables(cfg, logger)

        debug_n = cfg.data_prep.get("debug_n_rows")
        labeled_df, infer_df = _build_labeled_and_infer_frames(tables, logger, debug_n, cfg.seed)

        labeled_df = _attach_text(labeled_df, tables, cfg, logger)
        infer_df = _attach_text(infer_df, tables, cfg, logger)

        # text_lookup: slice aşamasında harici LLM'e verilecek okunabilir
        # metni tekrar join etmeden bulabilmek için (id, term_id, item_id, text)
        # şeklinde ayrı bir parquet olarak saklıyoruz.
        text_lookup_path = prepared_dir / "text_lookup.parquet"
        infer_df[["id", "term_id", "item_id", "text"]].to_parquet(text_lookup_path, index=False)
        logger.info(f"text_lookup.parquet yazıldı: {text_lookup_path} ({len(infer_df):,} satır)")

        logger.info(f"Tokenizer yükleniyor: {cfg.model.name}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)

        val_ratio = cfg.data_prep.val_ratio
        train_df, val_df = train_test_split(
            labeled_df,
            test_size=val_ratio,
            random_state=cfg.seed,
            stratify=labeled_df["label"],
        )
        logger.info(
            f"train/val bölündü: train={len(train_df):,}  val={len(val_df):,}  "
            f"(val_ratio={val_ratio}, seed={cfg.seed}, stratify=label)"
        )

        num_proc = cfg.data_prep.get("num_proc", 8)
        train_ds = _tokenize_to_dataset(train_df, tokenizer, cfg.model.max_length, num_proc, True, logger)
        val_ds = _tokenize_to_dataset(val_df, tokenizer, cfg.model.max_length, num_proc, True, logger)
        infer_ds = _tokenize_to_dataset(infer_df, tokenizer, cfg.model.max_length, num_proc, False, logger)

        train_ds.save_to_disk(str(prepared_dir / "train"))
        val_ds.save_to_disk(str(prepared_dir / "val"))
        infer_ds.save_to_disk(str(prepared_dir / "infer"))
        logger.info(f"Arrow dataset'ler diske kaydedildi: {prepared_dir}")

        label_balance = labeled_df["label"].value_counts(normalize=True).to_dict()
        stats = {
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_infer": len(infer_ds),
            "label_balance": {str(k): round(v, 4) for k, v in label_balance.items()},
            "debug_n_rows": debug_n,
        }
        mark_stage_done(prepared_dir, stats)
        logger.info(f"prepare aşaması tamamlandı: {stats}")
        return stats
