# Trendyol Yarışması — Distillation + Re-labeling Pipeline

(arama terimi, ürün) çiftlerinin alakalı (1) / alakasız (0) olduğunu tahmin
eden uçtan uca bir pipeline. Gemma teacher'ın 3.36M satırlık tahminini bir
student modele (`xlm-roberta-large`) damıtır, student'ın teacher ile
çeliştiği ya da kararsız kaldığı satırları bir dilim olarak çıkarır, bu
dilim harici güçlü bir LLM ile yeniden etiketlendikten sonra sonucu
teacher etiketiyle birleştirip Kaggle submission'ı üretir.

Tek H100 GPU'lu bir Linux sunucuda, SSH bağlantısı kopsa bile devam
edecek ve kaldığı yerden resume edebilecek şekilde tasarlandı.

## Kurulum

```bash
# Repo kökünde, mevcut .venv kullanılıyor (torch+CUDA zaten kurulu):
.venv/bin/pip install -r requirements.txt
```

Veri dosyalarının `data/` altında olduğundan emin olun (`items.csv`,
`terms.csv`, `training_pairs.csv`, `submission_pairs.csv`,
`gemma_labels.csv`, `sample_submission.csv`). Her aşama başlarken bu
dosyaların varlığını kontrol eder; eksikse anlaşılır bir hata verir.

## Pipeline aşamaları

| # | Aşama     | Girdi                                   | Çıktı                                              |
|---|-----------|------------------------------------------|-----------------------------------------------------|
| 1 | prepare   | data/*.csv                               | `outputs/runs/{run}/prepared/` (tokenize edilmiş Arrow dataset'ler) |
| 2 | train     | prepared/train, prepared/val             | `models/{exp}/` (final model), `outputs/runs/{run}/checkpoints/` |
| 3 | infer     | models/{exp}, prepared/infer             | `outputs/runs/{run}/infer/probs.parquet`             |
| 4 | slice     | infer/probs.parquet, gemma_labels.csv    | `outputs/slices/{exp}.parquet` + istatistikler       |
| 5 | merge     | slice + outputs/relabels/*.csv           | `outputs/submission_{exp}.csv`                       |

Aşama 4 ile 5 arasında **manuel bir adım var**: `outputs/slices/{exp}.parquet`
dosyasındaki satırları güçlü bir LLM ile (bu pipeline'ın dışında, örn. bir
Kaggle notebook'unda ya da başka bir scriptle) yeniden etiketleyip, sonucu
`id,prob` kolonlarıyla `outputs/relabels/` altına bir CSV/parquet olarak
koymanız gerekiyor. `outputs/relabels/` altında 0..N dosya olabilir; hepsi
otomatik bulunup merge stratejisine göre ensemble'a katılır. Hiç dosya
yoksa merge yine çalışır ama dilim için sadece teacher+student kullanır.

## Örnek iş akışı

```bash
# 1) Veri hazırlığı (bir kez, deney başına)
bash run.sh exp01_xlmr prepare

# 2) Eğitim (bağlantı kopsa da checkpoint'ten devam eder)
bash run.sh exp01_xlmr train

# ... SSH koptu, tekrar bağlandım:
.venv/bin/python -m src.status          # hangi aşamadaydık, hâlâ çalışıyor mu?
bash run.sh exp01_xlmr train --resume   # gerekirse (aslında son checkpoint otomatik bulunur,
                                         # --resume sadece niyeti açıkça belirtir)

# 3) Inference + dilim çıkarma
bash run.sh exp01_xlmr infer
bash run.sh exp01_xlmr slice

# 4) outputs/slices/exp01_xlmr.parquet dosyasını harici güçlü bir LLM ile
#    yeniden etiketleyip sonucu outputs/relabels/ altına (id,prob) koyun.

# 5) Birleştir + submission üret (sanity check'ler otomatik çalışır)
bash run.sh exp01_xlmr merge
```

Tüm aşamaları arka arkaya koşturmak isterseniz (merge'i relabel dosyası
olmadan da çalıştırır, sonra relabel ekleyip tekrar `merge --force`
çağırabilirsiniz):

```bash
bash run.sh exp01_xlmr all
```

### nohup yerine tmux kullanmak isterseniz

```bash
tmux new -s trendyol
.venv/bin/python -m src.run --config src/configs/exp01_xlmr.yaml --stage train
# Ctrl-b d ile detach edin, pane arka planda çalışmaya devam eder
tmux attach -t trendyol   # tekrar bağlanmak için
```

## Durum kontrolü

```bash
.venv/bin/python -m src.status
```

Aktif/tamamlanmış run'ları, her run'ın hangi aşamaya kadar tamamlandığını,
son log satırlarını, en son metrikleri ve `nvidia-smi` GPU özetini basar.
Sunucuya her bağlandığınızda ilk çalıştırmanız gereken komut budur.

## Yeni bir senaryo (deney) eklemek

`src/configs/` altına yeni bir YAML dosyası ekleyin; `base.yaml`'ı otomatik
miras alır, sadece değiştirmek istediğiniz alanları yazmanız yeterli:

```yaml
# src/configs/exp02_daha_uzun.yaml
experiment:
  name: "exp02_daha_uzun"

model:
  name: "xlm-roberta-large"
  max_length: 320

train:
  epochs: 3
  lr: 1.0e-5

merge:
  strategy: "majority_vote"
```

Sonra: `bash run.sh exp02_daha_uzun prepare` ile başlayıp aynı akışı izleyin.
Her deney kendi `outputs/runs/{exp}_{timestamp}/` dizininde izole çalışır;
hangi deneyin hangi ayarla ne sonuç verdiği `outputs/runs/registry.csv`
dosyasında ve her run dizinindeki `config.resolved.yaml` içinde saklanır.

### Config'de ayarlanabilir önemli alanlar

- `model.name`, `model.max_length`
- `train.batch_size`, `train.grad_accum`, `train.lr`, `train.epochs`, `seed`
- `data_prep.val_ratio`, `data_prep.debug_n_rows` (küçük örneklemle hızlı test)
- `slice.uncertainty_margin` (|prob-0.5| < margin -> kararsız)
- `merge.strategy` (`majority_vote` | `prob_mean` | `teacher_only`), `merge.prob_mean_threshold`
- `text_template.title_max_chars` / `category_max_chars` / `attributes_max_chars`

## Resume / kaldığı yerden devam etme mantığı

- Her aşamanın bir "tamamlandı" işareti vardır (`_SUCCESS` dosyası). Bu
  işaret varsa ve `--force` verilmediyse aşama atlanır.
- `train`: HF Trainer checkpoint'leri (`save_steps`, `save_total_limit=2`)
  `outputs/runs/{run}/checkpoints/` altında tutulur; script yeniden
  çalıştırıldığında son checkpoint otomatik bulunup oradan devam edilir.
- `infer`: 3.36M satır `infer.shard_size` (varsayılan 50.000) boyutunda
  parçalara bölünür; her shard ayrı parquet dosyasına yazılır, zaten var
  olan shard'lar atlanır. Sonda tüm shard'lar tek dosyada birleştirilir.
- Aynı deney (`experiment.name`) için art arda çağrılan komutlar aynı run
  dizinini bulup kullanır (`--new-run` ile bilerek yeni bir run
  başlatabilirsiniz).

## Kalite / doğruluk notları

- Türkçe normalizasyon: `İ→i`, `I→ı` dönüşümü **lowercase'ten önce**
  yapılıyor (bkz. `src/utils.py::normalize_text_tr`).
- `merge` aşamasında zorunlu sanity check'ler var (satır sayısı/id kümesi
  submission_pairs ile birebir eşleşmeli, prediction sadece {0,1} olmalı);
  başarısız olursa submission dosyası YAZILMAZ, hata fırlatılır.
- Teacher'dan farklılaşan satır oranı `merge.max_diff_ratio_warn` (varsayılan
  %10) eşiğini aşarsa uyarı verilir ve değişen 20 örnek satır
  `outputs/runs/{run}/merge/changed_samples.csv` dosyasına yazılır.
- Tüm seed'ler (`numpy`, `torch`, `random`) config'deki `seed` ile sabitlenir.
- bf16 + TF32 açık, H100'e göre ayarlanmış `dataloader_num_workers`/`pin_memory`.

## Beklenen süreler (H100, xlm-roberta-large, tüm veri — kaba tahmin)

Bunlar ilk koşuda gözlemlenecek gerçek sürelerle güncellenmeli; aşağıdaki
rakamlar sadece kabaca planlama içindir:

- **prepare** (join + tokenize, ~3.6M satır): ~14-15 dakika (2026-07-16'da ölçüldü, RAM peak ~30GB)
- **train** (2 epoch, ~3.6M satır, batch 64×grad_accum 2): **~4 saat 11 dakika**
  (2026-07-16'da ölçüldü — xlm-roberta-large, 55.274 step, 3.67 it/s, GPU peak
  sadece ~25GB/80GB kullanıldı; batch_size artırılırsa hızlanabilir)
- **infer** (3.36M satır, batch 256): **~21.5 dakika** (2026-07-16'da ölçüldü,
  68 shard, GPU peak ~4.5GB — forward-only olduğu için train'den çok daha hafif)
- **slice**: **~16 saniye** (2026-07-16'da ölçüldü — sadece join + filtre)
- **merge**: **~14-15 saniye** (2026-07-16'da ölçüldü, 3 farklı stratejiyle test edildi)

## requirements.txt

`torch`, `transformers`, `datasets`, `accelerate`, `pandas`, `pyarrow`,
`scikit-learn`, `pyyaml`, `tqdm` — bilinçli olarak minimal tutuldu.

## Dosya yapısı

```
src/
├── configs/base.yaml, exp01_xlmr.yaml
├── run.py            # CLI giriş noktası, aşama yönlendirme
├── config.py          # YAML yükleme + miras/merge
├── data_prep.py       # aşama 1
├── train.py           # aşama 2
├── infer.py           # aşama 3
├── slice.py           # aşama 4
├── merge.py           # aşama 5 + sanity check
├── status.py          # durum özeti
└── utils.py            # logging kurulumu, seed, metin şablonu, ortak yardımcılar
run.sh                  # nohup ile arka planda başlatma sarmalayıcısı
```
