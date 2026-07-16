"""
Config yükleme ve miras (inheritance) mantığı.

Neden ayrı bir modül: Her deney (exp01, exp02, ...) base.yaml'ı miras alıp
sadece değiştirmek istediği alanları yazsın istiyoruz. Böylece deneyler
arasındaki FARK tek bakışta config dosyasında görülebilir; ortak ayarları
her deneyde tekrar tekrar yazmak hem hataya açık hem de "hangi deney hangi
ayarla koşuldu" sorusunu zorlaştırır. Ağır bir config framework'ü (hydra vb.)
yerine basit bir deep-merge yeterli çünkü tek seviyeli deney hiyerarşimiz var.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

BASE_CONFIG_NAME = "base.yaml"


class Config(dict):
    """
    Nokta notasyonuyla erişime izin veren basit bir dict alt sınıfı
    (cfg.train.lr gibi). Ağır bir kütüphane eklemek yerine ~15 satırlık
    bu sınıf yeterli; her nested dict otomatik olarak Config'e çevrilir.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def get_nested(self, dotted_key: str, default: Any = None) -> Any:
        """'train.lr' gibi noktalı bir anahtarla güvenli erişim (varsayılan destekli)."""
        node: Any = self
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _deep_merge(base: dict, override: dict) -> dict:
    """
    base sözlüğü üzerine override'ı recursive olarak uygular.
    Dict'ler içiçe birleştirilir; liste/skaler değerler DOĞRUDAN değiştirilir
    (listeleri birleştirmiyoruz çünkü "bu listeyi tamamen değiştirmek
    istiyorum" deney config'lerinde çok daha sık karşılaşılan senaryo).
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f) or {}
    if not isinstance(content, dict):
        raise ValueError(f"Config dosyası bir sözlük (mapping) olmalı: {path}")
    return content


def load_config(config_path: str | Path) -> Config:
    """
    Verilen deney config'ini, aynı klasördeki base.yaml ile deep-merge ederek
    yükler. Deney dosyası base.yaml'ın kendisiyse (veya explicit olarak
    inherit: null derse) merge atlanır.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config dosyası bulunamadı: {config_path}\n"
            f"Lütfen 'src/configs/' altında geçerli bir .yaml dosyası belirtin."
        )

    exp_config = load_yaml(config_path)
    base_path = config_path.parent / BASE_CONFIG_NAME

    if config_path.name == BASE_CONFIG_NAME or exp_config.get("inherit") is False:
        merged = exp_config
    else:
        if not base_path.exists():
            raise FileNotFoundError(
                f"Base config bulunamadı: {base_path}\n"
                f"Her deney config'i '{BASE_CONFIG_NAME}' dosyasını miras alır, "
                f"bu dosyanın '{config_path.parent}' altında bulunması gerekir."
            )
        base_config = load_yaml(base_path)
        merged = _deep_merge(base_config, exp_config)

    cfg = Config(merged)

    # Deney adı: config'de açıkça verilmediyse dosya adından türetilir
    # (exp01_xlmr.yaml -> "exp01_xlmr"). Bu isim run dizini ve model
    # dizini adlandırmasında kullanılır, bu yüzden stabil olmalı.
    if not cfg.get("experiment", {}).get("name"):
        cfg.setdefault("experiment", {})
        cfg["experiment"]["name"] = config_path.stem

    cfg["_config_path"] = str(config_path)
    return cfg
