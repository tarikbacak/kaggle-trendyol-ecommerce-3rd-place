"""
Pipeline genelinde kullanılan ortak yardımcı fonksiyonlar:
- seed sabitleme
- Türkçe'ye duyarlı metin normalizasyonu ve satır metni şablonu
- logging kurulumu (konsol + dosya)
- run dizini bulma/oluşturma (resume için kritik)
- registry.csv'ye satır ekleme
- metrics.jsonl'a satır ekleme
- girdi dosyalarının varlığını kontrol etme
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import resource
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Seed sabitleme
# --------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """
    numpy/random/torch'u aynı seed ile sabitler. Deneyler arası karşılaştırma
    yapılabilmesi için (örn. val split'in her koşuda aynı satırları içermesi)
    bu şart. torch import'u burada (fonksiyon içinde) yapılıyor çünkü
    utils.py, torch'a ihtiyaç duymayan hafif scriptler (status.py gibi)
    tarafından da import ediliyor; gereksiz yere ağır bir bağımlılığı en
    üstte import etmek istemiyoruz.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------
# Türkçe'ye duyarlı metin normalizasyonu
# --------------------------------------------------------------------------
#
# Neden özel bir fonksiyon gerekiyor: Python'un standart .lower() metodu
# Türkçe'deki noktalı/noktasız I harflerini yanlış çevirir
# ("İstanbul".lower() -> "i̇stanbul", nokta karakteri kalır; "I".lower() -> "i",
# oysa Türkçe'de büyük I'nın küçüğü ı'dır). Bu yüzden İ/I dönüşümünü
# .lower() çağrısından ÖNCE, açıkça yapıyoruz. Sıra önemli: önce İ->i ve
# I->ı çevrilir, SONRA geri kalan her şey (Ç, Ş, Ğ, Ü, Ö, A-Z, ...) normal
# .lower() ile küçültülür.

_TR_UPPER_MAP = str.maketrans({"İ": "i", "I": "ı"})


def normalize_text_tr(text: str) -> str:
    """Tek bir string için Türkçe-uyumlu normalizasyon (boşluk sadeleştirme dahil)."""
    if text is None:
        return ""
    text = str(text).translate(_TR_UPPER_MAP).lower()
    return " ".join(text.split())


def normalize_series_tr(series: pd.Series) -> pd.Series:
    """
    Pandas Series için vektörize normalizasyon. 3.36M satırlık veride
    python-level .apply(normalize_text_tr) çok yavaş kalır; bunun yerine
    pandas'ın C-implementasyonlu .str metodlarını kullanıyoruz.
    """
    series = series.fillna("").astype(str)
    series = series.str.replace("İ", "i", regex=False).str.replace("I", "ı", regex=False)
    series = series.str.lower()
    series = series.str.split().str.join(" ")
    return series


def truncate(text: str, max_chars: int | None) -> str:
    """max_chars None ise kırpma yapılmaz (sınırsız)."""
    if not max_chars or max_chars <= 0:
        return text
    return text[:max_chars]


def build_text_template(
    query: pd.Series,
    title: pd.Series,
    category: pd.Series,
    brand: pd.Series,
    gender: pd.Series,
    age_group: pd.Series,
    attributes: pd.Series,
    template_cfg: dict,
) -> pd.Series:
    """
    (arama terimi, ürün) çiftini modelin göreceği tek bir metne çevirir.
    Alanları ayrı satırlar halinde etiketleyerek veriyoruz çünkü XLM-R gibi
    modeller alan sınırlarını (query nerede bitiyor, title nerede başlıyor)
    ayırt edebildiğinde eşleşme/eşleşmeme sinyalini daha kolay öğreniyor.
    attributes serbest metin gibi çok uzun olabildiğinden (bazı ürünlerde
    onlarca özellik listeleniyor) token bütçesinin tamamını yemesin diye
    ayrı bir karakter limitiyle kırpılıyor; böylece title ve category her
    zaman bütünüyle modele ulaşır.
    """
    attr_max = template_cfg.get("attributes_max_chars")
    title_max = template_cfg.get("title_max_chars")
    cat_max = template_cfg.get("category_max_chars")

    q = normalize_series_tr(query)
    t = normalize_series_tr(title).str.slice(0, title_max) if title_max else normalize_series_tr(title)
    c = normalize_series_tr(category).str.slice(0, cat_max) if cat_max else normalize_series_tr(category)
    b = normalize_series_tr(brand)
    g = normalize_series_tr(gender)
    a_group = normalize_series_tr(age_group)
    a = normalize_series_tr(attributes).str.slice(0, attr_max) if attr_max else normalize_series_tr(attributes)

    text = (
        "arama: " + q
        + " | başlık: " + t
        + " | kategori: " + c
        + " | marka: " + b
        + " | cinsiyet: " + g
        + " | yaş grubu: " + a_group
        + " | özellikler: " + a
    )
    return text


# --------------------------------------------------------------------------
# Dosya varlık kontrolü
# --------------------------------------------------------------------------


def check_files_exist(paths: dict[str, str | Path]) -> None:
    """
    Bir aşama başlamadan önce ihtiyaç duyduğu girdi dosyalarının var olup
    olmadığını kontrol eder. Eksikse, iş yarıda (örn. birkaç saat süren
    eğitimin ortasında) değil en başta, anlaşılır bir Türkçe hata mesajıyla
    durur.
    """
    missing = [f"  - {name}: {path}" for name, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Aşağıdaki gerekli dosya(lar) bulunamadı:\n"
            + "\n".join(missing)
            + "\n\nLütfen 'data/' klasörünün doğru yerde olduğundan ve dosya adlarının "
            "beklenen isimlerle eşleştiğinden emin olun."
        )


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# Logging kurulumu
# --------------------------------------------------------------------------


def setup_logging(run_dir: Path, stage: str) -> logging.Logger:
    """
    Hem konsola hem de run_dir/pipeline.log dosyasına yazan bir logger kurar.
    tqdm ilerleme çubukları logging üzerinden DEĞİL doğrudan stderr'e
    yazıldığı için (bkz. utils.tqdm_kwargs) pipeline.log satır kirliliğinden
    etkilenmez; sadece anlamlı özet/olay satırları dosyaya düşer.
    """
    logger = logging.getLogger("trendyol")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    log_path = run_dir / "pipeline.log"
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.info("=" * 70)
    logger.info(f"AŞAMA BAŞLADI: {stage}  |  run_dir={run_dir}")
    logger.info("=" * 70)
    return logger


def tqdm_kwargs(logger: logging.Logger | None = None) -> dict:
    """
    tqdm çubuklarının log dosyasını kirletmemesi için ortak ayarlar:
    mininterval yüksek tutulur (çok sık yeniden çizim yapılmaz) ve çıktı
    doğrudan stderr'e gider (logging handler'larından bağımsız). Eğer
    stdout bir terminale bağlı değilse (nohup ile arka planda çalışıyorsa)
    tqdm zaten akıllıca satır satır yazmaya geçer; bu da console.log'u
    şişirmemesi için mininterval'i büyütmemizin sebebi.
    """
    return dict(mininterval=2.0, maxinterval=10.0, file=sys.stderr)


@contextmanager
def log_stage_timing(logger: logging.Logger, stage_desc: str):
    """
    Bir bloğun başında/sonunda süre ve bellek kullanımını loglayan context
    manager. Uzun süren aşamaların (prepare, train, infer) ne kadar sürdüğünü
    geriye dönük incelemek (README'deki süre tahminlerini güncellemek) için.
    """
    start = time.time()
    logger.info(f"[{stage_desc}] başladı")
    try:
        yield
    finally:
        elapsed = time.time() - start
        mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        gpu_msg = ""
        try:
            import torch

            if torch.cuda.is_available():
                gpu_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                gpu_msg = f", GPU peak={gpu_mb:.0f}MB"
        except ImportError:
            pass
        logger.info(
            f"[{stage_desc}] bitti — süre={elapsed:.1f}sn, RAM peak={mem_mb:.0f}MB{gpu_msg}"
        )


# --------------------------------------------------------------------------
# metrics.jsonl
# --------------------------------------------------------------------------


class JsonlMetricsLogger:
    """
    Eğitim sırasında loss/metrik akışını satır satır JSON olarak diske
    yazar. Amaç: eğitim bittikten sonra (ya da SSH kopup devam ederken)
    bu dosyayı okuyup loss eğrisini çizebilmek. HF Trainer'ın kendi log
    çıktısı konsola/pipeline.log'a karışık metin olarak gittiği için
    ayrıca yapılandırılmış bir kayıt tutuyoruz.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        record = {**record, "ts": datetime.now().isoformat(timespec="seconds")}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Run dizini yönetimi
# --------------------------------------------------------------------------


def get_or_create_run_dir(exp_name: str, runs_root: str | Path, new_run: bool = False) -> Path:
    """
    Bir deney için run dizinini bulur ya da oluşturur.

    Neden "en son eşleşeni bul, yoksa oluştur" mantığı: Kullanıcı SSH
    bağlantısı koptuktan sonra tekrar bağlanıp aynı komutu (`train --resume`
    gibi) çalıştırdığında, her seferinde YENİ bir zaman damgalı dizin
    açılırsa checkpoint'ler/loglar dağılır ve resume imkansızlaşır. Bu
    yüzden aynı exp_name için varsayılan davranış, "{exp_name}_" ile
    başlayan en güncel dizini bulup onu kullanmaktır. Gerçekten sıfırdan
    yeni bir deney koşusu isteniyorsa (`new_run=True`, run.py'de
    --new-run bayrağıyla tetiklenir) yeni bir zaman damgalı dizin açılır.
    """
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    if not new_run:
        candidates = sorted(
            p for p in runs_root.glob(f"{exp_name}_*") if p.is_dir()
        )
        if candidates:
            return candidates[-1]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = runs_root / f"{exp_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def marker_path(directory: str | Path) -> Path:
    return Path(directory) / "_SUCCESS"


def stage_done(directory: str | Path) -> bool:
    return marker_path(directory).exists()


def mark_stage_done(directory: str | Path, info: dict | None = None) -> None:
    path = marker_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"completed_at": datetime.now().isoformat(timespec="seconds"), **(info or {})}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# registry.csv
# --------------------------------------------------------------------------

REGISTRY_COLUMNS = [
    "run_name",
    "exp_name",
    "config_path",
    "stage",
    "status",
    "timestamp",
    "metrics_json",
]


def append_registry(runs_root: str | Path, row: dict) -> None:
    """
    Her aşama tamamlandığında (veya başarısız olduğunda) registry.csv'ye
    tek satır ekler. Böylece "hangi deney hangi ayarla ne sonuç verdi"
    sorusunun cevabı tek bir CSV'de, run dizinlerini tek tek açmaya gerek
    kalmadan görülebilir.
    """
    registry_path = Path(runs_root) / "registry.csv"
    is_new = not registry_path.exists()
    row = {col: row.get(col, "") for col in REGISTRY_COLUMNS}
    with open(registry_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def registry_row(
    run_dir: Path, cfg, stage: str, status: str, metrics: dict | None = None
) -> dict:
    return {
        "run_name": run_dir.name,
        "exp_name": cfg.get("experiment", {}).get("name", ""),
        "config_path": cfg.get("_config_path", ""),
        "stage": stage,
        "status": status,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics_json": json.dumps(metrics or {}, ensure_ascii=False),
    }


def save_resolved_config(cfg, run_dir: Path) -> None:
    """Her aşama çalıştığında, o an kullanılan (merge edilmiş) config'in bir
    kopyasını run dizinine yazar; böylece 'bu run hangi ayarlarla koştu'
    sorusunun cevabı config dosyaları değişse bile run dizininde saklı kalır."""
    import yaml

    plain = json.loads(json.dumps(dict(cfg)))  # Config -> düz dict
    with open(run_dir / "config.resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(plain, f, allow_unicode=True, sort_keys=False)
