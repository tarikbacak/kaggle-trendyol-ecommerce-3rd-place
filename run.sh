#!/usr/bin/env bash
# =============================================================================
# run.sh — uzun süren aşamaları arka planda (nohup) başlatan sarmalayıcı.
#
# Kullanım:
#   bash run.sh <exp_config_adı> <aşama> [ek argümanlar...]
# Örnekler:
#   bash run.sh exp01_xlmr prepare
#   bash run.sh exp01_xlmr train --resume
#   bash run.sh exp01_xlmr all --force
#
# Neden nohup: SSH bağlantısı kopsa bile iş arka planda devam etsin diye.
# Konsol çıktısı (traceback dahil ham stdout/stderr) outputs/runs/_nohup/
# altına yazılır; asıl detaylı/yapılandırılmış log ise ilgili run
# dizinindeki pipeline.log'dadır (bkz. src/status.py — ilk bakılacak yer).
# tmux tercih ederseniz README'deki alternatif bölüme bakın.
# =============================================================================
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Kullanım: bash run.sh <exp_config_adı> <aşama> [ek argümanlar]"
  echo "Örnek   : bash run.sh exp01_xlmr train --resume"
  exit 1
fi

EXP_NAME="$1"
STAGE="$2"
shift 2
EXTRA_ARGS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

CONFIG_PATH="src/configs/${EXP_NAME}.yaml"
if [ ! -f "$CONFIG_PATH" ]; then
  echo "HATA: Config dosyası bulunamadı: $CONFIG_PATH"
  echo "Kullanılabilir config'ler:"
  ls src/configs/*.yaml 2>/dev/null | sed 's/^/  - /'
  exit 1
fi

NOHUP_DIR="outputs/runs/_nohup"
mkdir -p "$NOHUP_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
JOB_NAME="${EXP_NAME}_${STAGE}_${TS}"
CONSOLE_LOG="${NOHUP_DIR}/${JOB_NAME}.console.log"
PID_FILE="${NOHUP_DIR}/${JOB_NAME}.pid"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "HATA: Python bulunamadı: $PYTHON_BIN (PYTHON_BIN ortam değişkeniyle override edebilirsiniz)"
  exit 1
fi

# relabel aşaması vLLM kullanıyor; bu sunucuda flashinfer'in JIT derlemeli
# top-k/top-p sampling kernel'i derlenemediği için (uyumlu nvcc yok) ve
# zaten greedy sampling kullandığımızdan bu yolu tamamen kapatıyoruz.
# Diğer aşamalar bu değişkenden etkilenmiyor, o yüzden her zaman ayarlamak
# zararsız (bkz. src/relabel.py başındaki not).
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

# HF/vLLM cache konumu — bu sunucuda ölçülmüş iki gerçek (2026-07-16):
#   * /workspace bir network volume ve KOTA SINIRLI: df 138TB boş gösterse de
#     yazma testi ~81GB toplam kotayı doğruladı (63GB kullanımda, ~18GB boş).
#     Qwen3.6-27B ~55GB istediği için buraya indirme "Disk quota exceeded"
#     (os error 122) ile çöküyor.
#   * Container kök diski (/) 100GB ve ~96GB boş; 60GB'lık yazma testi
#     başarılı. Model cache'i için doğru yer burası. (Not: kök disk pod
#     yeniden oluşturulursa silinir — cache olduğu için kabul edilebilir,
#     model gerekirse tekrar indirilir.)
# DİKKAT: ~/.bashrc içinde "export HF_HOME=/workspace/hf_cache" tanımlı;
# bu yüzden burada ${HF_HOME:-...} (yalnızca boşsa ata) KULLANMIYORUZ,
# bilerek üzerine yazıyoruz — aksi halde .bashrc'deki değer kota sınırlı
# /workspace'i geri getirip aynı hatayı tekrarlatıyor.
export HF_HOME="/root/.cache/huggingface"
export VLLM_CACHE_ROOT="/root/.cache/vllm"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"

echo "Başlatılıyor: ${EXP_NAME} / ${STAGE}  (konsol log: ${CONSOLE_LOG})"
nohup "$PYTHON_BIN" -m src.run --config "$CONFIG_PATH" --stage "$STAGE" "${EXTRA_ARGS[@]}" \
  > "$CONSOLE_LOG" 2>&1 &
echo $! > "$PID_FILE"

echo "PID: $(cat "$PID_FILE")"
echo "Durum özeti için  : ${PYTHON_BIN} -m src.status"
echo "Canlı log izlemek için: tail -f ${CONSOLE_LOG}"
