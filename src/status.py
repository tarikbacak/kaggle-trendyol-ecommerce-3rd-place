"""
`python -m src.status`

Sunucuya (yeniden) bağlanınca ilk çalıştırılacak script. Amaç: hangi run'ların
var olduğunu, her birinin hangi aşamaya kadar tamamlandığını, hâlâ çalışan bir
işlem olup olmadığını ve GPU'nun ne durumda olduğunu TEK bakışta özetlemek.
Ağır kütüphaneler (torch/transformers) import ETMİYORUZ ki bu script her
zaman hızlı ve GPU'yu meşgul etmeden çalışsın.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

STAGES = ["prepare", "train", "infer", "slice", "relabel", "merge"]


def _stage_marker(run_dir: Path, stage: str, models_dir: Path, exp_name: str, slices_dir: Path) -> str:
    """Her aşama için tamamlanma durumunu ('✓ tamam' / '… sürüyor/eksik') döndürür.
    train'in tamamlanma göstergesi models/{exp_name}/_SUCCESS'tir (run_dir içinde
    değil, çünkü final model deneyler arası ortak bir konumda tutulur)."""
    if stage == "train":
        marker = models_dir / exp_name / "_SUCCESS"
    elif stage == "slice":
        marker = slices_dir / f"{exp_name}.parquet"
    else:
        marker = run_dir / stage / "_SUCCESS" if stage != "prepare" else run_dir / "prepared" / "_SUCCESS"
    return "tamam" if marker.exists() else "-"


def _tail(path: Path, n: int = 5) -> list[str]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return [l.rstrip("\n") for l in lines[-n:]]


def _find_pid_files(nohup_dir: Path) -> list[dict]:
    """run.sh tarafından yazılan .pid dosyalarını tarayıp hâlâ canlı olanları bulur."""
    active = []
    if not nohup_dir.exists():
        return active
    for pid_file in sorted(nohup_dir.glob("*.pid")):
        try:
            pid = int(pid_file.read_text().strip())
        except ValueError:
            continue
        alive = Path(f"/proc/{pid}").exists()
        if alive:
            active.append({"name": pid_file.stem, "pid": pid})
    return active


def _gpu_summary() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return f"nvidia-smi çalıştırılamadı: {out.stderr.strip()}"
        return out.stdout.strip()
    except FileNotFoundError:
        return "nvidia-smi bulunamadı (GPU sürücüsü kurulu değil olabilir)."


def main() -> None:
    runs_root = Path("outputs/runs")
    models_dir = Path("models")
    slices_dir = Path("outputs/slices")
    nohup_dir = runs_root / "_nohup"

    print("=" * 78)
    print("GPU DURUMU")
    print("=" * 78)
    print(_gpu_summary())

    print()
    print("=" * 78)
    print("AKTİF İŞLEMLER (run.sh ile başlatılıp hâlâ süren)")
    print("=" * 78)
    active = _find_pid_files(nohup_dir)
    if active:
        for a in active:
            print(f"  PID {a['pid']:<8} {a['name']}")
    else:
        print("  (aktif işlem bulunamadı)")

    print()
    print("=" * 78)
    print("RUN'LAR")
    print("=" * 78)
    if not runs_root.exists():
        print("  Henüz hiç run başlatılmamış (outputs/runs/ bulunamadı).")
        return

    run_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir() and not p.name.startswith("_")])
    if not run_dirs:
        print("  Henüz hiç run başlatılmamış.")
        return

    for run_dir in run_dirs:
        resolved_cfg_path = run_dir / "config.resolved.yaml"
        exp_name = run_dir.name.rsplit("_", 2)[0]  # {exp_name}_{YYYYMMDD}_{HHMMSS}
        print(f"\n[{run_dir.name}]")
        markers = {s: _stage_marker(run_dir, s, models_dir, exp_name, slices_dir) for s in STAGES}
        print("  aşamalar : " + "  ".join(f"{s}={markers[s]}" for s in STAGES))

        metrics_path = run_dir / "metrics.jsonl"
        if metrics_path.exists():
            last_lines = _tail(metrics_path, 1)
            if last_lines:
                try:
                    last_metric = json.loads(last_lines[0])
                    print(f"  son metrik: {last_metric}")
                except json.JSONDecodeError:
                    pass

        log_tail = _tail(run_dir / "pipeline.log", 5)
        if log_tail:
            print("  son log satırları:")
            for line in log_tail:
                print(f"    {line}")

    print()
    print("=" * 78)
    print("REGISTRY (tüm run'ların özet metrikleri: outputs/runs/registry.csv)")
    print("=" * 78)
    registry_path = runs_root / "registry.csv"
    if registry_path.exists():
        with open(registry_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in lines[-15:]:
            print("  " + line.rstrip("\n"))
    else:
        print("  Henüz registry.csv oluşmamış.")


if __name__ == "__main__":
    main()
