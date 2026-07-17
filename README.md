# Trendyol Yarışması — Distillation + Re-labeling Pipeline

(arama terimi, ürün) çiftlerinin alakalı (1) / alakasız (0) olduğunu tahmin
eden uçtan uca bir pipeline. Gemma teacher'ın 3.36M satırlık tahminini bir
student modele (`xlm-roberta-large`) damıtır, student'ın teacher ile
çeliştiği ya da kararsız kaldığı satırları bir dilim olarak çıkarır, bu
dilimi kendi sunucumuzda ayağa kaldırdığımız güçlü bir modelle (Qwen3.6-27B
— yarışma kuralları harici API'ye izin vermiyor) otomatik olarak yeniden
etiketler ve sonucu teacher etiketiyle birleştirip Kaggle submission'ı üretir.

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
| 4.5 | relabel | outputs/slices/{exp}.parquet             | `outputs/relabels/{exp}_qwen_relabel.csv` (id,prob)  |
| 5 | merge     | slice + outputs/relabels/*.csv           | `outputs/submission_{exp}.csv`                       |

`relabel` aşaması, dilimi kendi sunucumuzda ayağa kaldırdığımız bir modelle
(varsayılan config: Qwen3.6-27B) otomatik olarak yeniden etiketler ve
sonucu doğrudan `outputs/relabels/` altına `id,prob` formatında yazar —
`merge` aşaması bunu otomatik bulup ensemble'a katar, elle bir şey
yapmanıza gerek yok. `outputs/relabels/` altında 0..N dosya olabilir
(örn. birden fazla model/konfigürasyonla relabel denerseniz), hepsi
otomatik bulunur. `relabel` aşamasını atlarsanız (ya da hiç dosya yoksa)
`merge` yine çalışır, sadece dilim için teacher+student kullanır.

### vLLM kurulum notu (relabel aşaması için önemli)

Bu sunucudaki NVIDIA sürücüsü (550.163.01, `nvidia-smi`'ye göre CUDA 12.4
destekliyor) ile PyPI'daki varsayılan vLLM paketi uyumsuz — `pip install
vllm` CUDA 13 gerektiren derlenmiş kernel'lerle geliyor ve model
yüklerken "CUDA driver version is insufficient for CUDA runtime version"
hatasıyla çöküyor. Çözüm, vLLM'in GitHub release'lerinde ayrıca
yayınlanan CUDA 12.9 için derlenmiş paketi kurmak (torch'un zaten
kullandığımız cu129 derlemesiyle aynı aile, bu sürücüyle uyumlu):

```bash
VLLM_VERSION=0.25.1   # kurulu vllm sürümünüzle eşleştirin: pip show vllm
.venv/bin/pip install \
  "https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
```

İkinci bir ayar daha gerekiyor: vLLM'in flashinfer tabanlı top-k/top-p
sampling kernel'i ilk kullanımda JIT derleme yapmaya çalışıyor ve bu
ortamda uyumlu bir CUDA derleyicisi (nvcc) kurulu olmadığı için derleme
başarısız oluyor. relabel için zaten greedy (temperature=0) sampling
kullandığımızdan bu kernel'e hiç ihtiyaç yok; `VLLM_USE_FLASHINFER_SAMPLER=0`
ortam değişkeniyle bu yol tamamen atlanıyor — `run.sh` bunu otomatik
ayarlıyor, doğrudan `python -m src.run` çalıştırıyorsanız elle export
etmeniz gerekir:

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
```

Üçüncü nokta — **disk yeri** (2026-07-16'da yazma testleriyle ölçüldü,
sezgilere aykırı olduğu için önemli): `df` çıktısı `/workspace` için
138TB boş gösterse de bu bir network volume ve **kullanıcı kotası
~81GB** — pipeline verileri (~63GB) zaten çoğunu kullanıyor, Qwen3.6-27B
indirmesi (~55GB) "Disk quota exceeded (os error 122)" ile yarıda
kesiliyor. Container'ın kök diski (`/`) ise 100GB ve ~96GB gerçekten boş;
model cache'i için doğru yer burası (pod yeniden oluşturulursa silinir,
ama cache olduğu için tekrar indirilir). Ek tuzak: `~/.bashrc` içinde
`export HF_HOME=/workspace/hf_cache` tanımlı — bu, "sadece boşsa ata"
mantığındaki her scripti sessizce kota sınırlı volume'e geri yönlendirir.
Bu yüzden `run.sh` ve `relabel.py`, `HF_HOME`/`VLLM_CACHE_ROOT`'u
**bilerek ezerek** `/root/.cache/` altına ayarlar. Elle çalıştırıyorsanız:

```bash
export HF_HOME=/root/.cache/huggingface
export VLLM_CACHE_ROOT=/root/.cache/vllm
```

Bu üç ayar da (cu129 wheel, flashinfer kapatma, cache yönlendirme) küçük
bir modelle (Qwen3-0.6B) uçtan uca doğrulandı; detaylı gerekçe
`src/relabel.py` dosyasının başındaki yorumda.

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

# 4) Dilimi Qwen3.6-27B ile otomatik yeniden etiketle (kendi sunucumuzda,
#    yarışma kurallarına uygun). Bu da uzun sürebilir, run.sh ile başlatın.
bash run.sh exp01_xlmr relabel

# 5) Birleştir + submission üret (sanity check'ler otomatik çalışır)
bash run.sh exp01_xlmr merge
```

Tüm aşamaları arka arkaya koşturmak isterseniz:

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

## Birden fazla student'ı ensemble'lamak (ensemble aşaması)

İki (veya daha fazla) deneyin infer çıktısı hazırsa, `ensemble` aşaması
olasılıklarını id bazında ağırlıklı ortalayıp sanki tek bir "sanal
student"mış gibi yeni bir run dizinine yazar; slice/relabel/merge bu
ortalama üzerinde hiçbir değişiklik olmadan çalışır. Kritik nokta: dilim
de ortalamaya göre yeniden kesilir — tek modelin "emin ama yanlış" olduğu
satırlar kararsızlık bölgesine kayıp Qwen hakemliğine gidebilir (merge
içinde geç bir ortalama bu satırları hiç göremezdi).

```bash
# Örnek config: src/configs/exp03_ensemble.yaml
# (ensemble.sources: ["exp01_xlmr", "exp02_bertturk"], istenirse weights)
bash run.sh exp03_ensemble ensemble   # olasılıkları ortala (~5 sn, GPU'suz)
bash run.sh exp03_ensemble slice
bash run.sh exp03_ensemble relabel    # delta-only: relabel.output_filename mevcut
                                       # Qwen dosyasına işaret ederse sadece dilime
                                       # YENİ giren satırlar etiketlenir
bash run.sh exp03_ensemble merge
```

`ensemble`, `--stage all` akışına dahil DEĞİLDİR (train/infer gerektirmeyen,
kaynak deneyler bittikten sonra elle çağrılan bir birleştirme adımıdır).

## Dilim marjinini kademeli genişletmek (relabel'ı daha geniş bir kesime uygulamak)

`slice.uncertainty_margin` (varsayılan 0.15), teacher'ın "sessiz hatalarını"
ne kadar agresif yakalamaya çalıştığınızı belirler — büyütmek daha fazla
satırı Qwen'in hakemliğine gönderir. Bunu kademeli denemek için:

```bash
# exp01_xlmr.yaml içinde slice.uncertainty_margin'i ör. 0.15 -> 0.25 yapın, sonra:
bash run.sh exp01_xlmr slice --force     # dilimi yeni marjinle yeniden üret
bash run.sh exp01_xlmr relabel --force   # SADECE yeni eklenen satırları Qwen'e gönder
bash run.sh exp01_xlmr merge --force     # submission'ı güncelle
```

`relabel` aşaması, `outputs/relabels/{exp}_qwen_relabel.csv` dosyasında
zaten olasılığı bulunan id'leri otomatik atlar — yani marjini 0.15'ten
0.25'e çıkarmak, önceki 68.881 satırı yeniden etiketlemez, sadece
genişlemeyle eklenen delta'yı işler. Bu sayede marjini adım adım
(0.20, 0.25, 0.30...) deneyip her adımda submission skorunu ölçmek,
tüm dilimi baştan etiketlemekten çok daha ucuza gelir.

## Son gün: gerçek-etiket kalibrasyonu + asimetrik merge (2026-07-17)

Yarışmanın son gününde, merge kuralı ilk kez GERÇEK etiketle kalibre edildi
ve final submission bu kalibrasyona göre üretildi. Metrik: macro-F1 (iki
sınıfın F1 ortalaması — azınlık sınıfı olan 1'in recall'u bu yüzden değerli).
Akış, sırasıyla şu scriptlerle tekrar üretilebilir:

1. `scratch_calib_students.py` — 250K bilinen-pozitif training çiftine
   (training_pairs.csv, tamamı label=1) iki student ile infer; ensemble'ın
   zorlandığı satırlar + 10K rastgele kolay satırdan 12.436 satırlık
   "stres kümesi" üretir (`outputs/slices/qwen_recall.parquet`).
   Ayrıca test setiyle (term_id,item_id) sızıntı kontrolü yapıldı: çakışma 0.
2. `bash run.sh qwen_recall relabel` — stres kümesini Qwen'e etiketletir
   (config: `qwen_recall.yaml`; çıktı bilerek `outputs/relabels_eval/`
   altına gider ki merge onu hakem sanmasın).
3. `scratch_calib_analyze.py` — ana bulgular: (a) kararsız bantta student
   ensemble Qwen'den isabetli (recall 0.72 vs 0.58) -> Qwen ağırlığını
   ARTIRMA yolu elendi; (b) mevcut prob_mean>=0.5 kuralı bantta gerçek
   pozitiflerin %37'sini yanlışlıkla 0'a çeviriyor (eşik 0.35'te %10) ->
   asimetrik kural doğdu; (c) LB aritmetiği (teacher 0.971 -> exp03 0.974,
   42K çeviriden net +10K) aynı sonucu bağımsız doğruluyor.
4. exp03 marjini 0.25 -> 0.35 genişletildi, `slice --force` + delta-only
   `relabel --force` (sadece yeni 21K satır Qwen'e gitti).
5. `bash run.sh exp04_qwen_p2 relabel` — aynı dilime FARKLI prompt'la ikinci
   Qwen turu (config: `exp04_qwen_p2.yaml`; önce dilim parquet'i
   `outputs/slices/exp04_qwen_p2.parquet` adına kopyalanır). İki turun uyumu
   %74 çıktı ve tur-2 stres kümesinde ölçülemediği için ortalamaya ALINMADI;
   sadece tur-1'in cevapsız (fallback 0.5) bıraktığı 4.314 satırın yaması
   olarak kullanıldı.
6. `scratch_merge_variants.py` — 7 aday kuralın karşılaştırması.
7. `scratch_final_asym.py` — FINAL dosya: dilim içinde teacher=1 -> 0
   çevirisi SADECE pm<0.35 ise, teacher=0 -> 1 çevirisi pm>=0.5 ise.
   Çıktı: `outputs/submission_FINAL_asym.csv` (teacher'dan fark %0.92;
   0.974'lük exp03 dosyasından 14.131 satır farklı, 13.781'i "yanlış 1->0
   çevirisinin geri alınması" yönünde).

Kaggle final seçiminde exp03 (0.974) + FINAL_asym BİRLİKTE seçilmeli:
public LB verinin %15'i, sıralamayı private %85 belirliyor; kalibrasyon
LB'den bağımsız gerçek etiketle yapıldığı için kazanç beklentisi private'a
aynen taşınır, kötü senaryoda exp03 yedek kalır.

DİKKAT: `outputs/relabels/` altında artık İKİ dosya var (tur-1 ve
exp04_qwen_p2.csv). Pipeline'ın `merge` aşaması ikisini de otomatik hakem
olarak katar — final dosya bu yüzden pipeline merge'iyle DEĞİL,
`scratch_final_asym.py` ile üretildi. Pipeline merge'i yeniden koşacaksanız
bunu hesaba katın (gerekirse p2 dosyasını geçici taşıyın).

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
- `relabel.model_name` (varsayılan Qwen3.6-27B), `relabel.batch_size`,
  `relabel.prompt_template`, `relabel.debug_n_rows` (küçük örneklemle hızlı test —
  bkz. `src/configs/debug_relabel.yaml`, küçük bir modelle mekanizmayı
  doğrulamak için hazır bir örnek)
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
- `relabel`: aynı shard mantığı (`relabel.shard_size`, varsayılan 5.000)
  dilim üzerinde uygulanır.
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
- **relabel** (68.881 satırlık dilim, Qwen3.6-27B, vLLM continuous batching):
  henüz tam ölçek ölçülmedi — mekanizma küçük bir modelle (Qwen3-0.6B, 20
  satır) uçtan uca doğrulandı, 27B ölçeğinde muhtemelen 30-90 dakika
  civarında olması bekleniyor (vLLM'in batching'i sayesinde infer'a yakın
  bir hızda); ilk gerçek koşudan sonra bu tahmin güncellenmeli
- **merge**: **~14-15 saniye** (2026-07-16'da ölçüldü, 3 farklı stratejiyle test edildi)

## requirements.txt

`torch`, `transformers`, `datasets`, `accelerate`, `pandas`, `pyarrow`,
`scikit-learn`, `pyyaml`, `tqdm` — bilinçli olarak minimal tutuldu. `relabel`
aşaması ek olarak `vllm` gerektirir; bu sunucuda özel bir kurulum komutu
gerekiyor, bkz. yukarıdaki "vLLM kurulum notu" bölümü — sıradan
`pip install vllm` çalışmıyor.

## Dosya yapısı

```
src/
├── configs/base.yaml, exp01_xlmr.yaml, debug_smoke.yaml, debug_relabel.yaml
├── run.py            # CLI giriş noktası, aşama yönlendirme
├── config.py          # YAML yükleme + miras/merge
├── data_prep.py       # aşama 1
├── train.py           # aşama 2
├── infer.py           # aşama 3
├── slice.py           # aşama 4
├── relabel.py          # aşama 4.5 (opsiyonel, otomatik — Qwen ile relabel)
├── merge.py           # aşama 5 + sanity check
├── status.py          # durum özeti
└── utils.py            # logging kurulumu, seed, metin şablonu, ortak yardımcılar
run.sh                  # nohup ile arka planda başlatma sarmalayıcısı
```
