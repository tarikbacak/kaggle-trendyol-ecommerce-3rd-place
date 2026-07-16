"""
Aşama 4.5: relabel (opsiyonel, otomatik)

Amaç: `slice` aşamasının çıkardığı zor/şüpheli dilimi (teacher ile student'ın
çeliştiği ya da student'ın kararsız kaldığı satırlar), yarışma kuralları
gereği KENDİ sunucumuzda ayağa kaldırdığımız güçlü bir modelle (Qwen3.6-27B)
otomatik olarak yeniden etiketlemek. Çıktı, `merge` aşamasının zaten
otomatik bulup ensemble'a kattığı `outputs/relabels/*.csv` (id,prob)
formatında yazılır — yani bu aşama, kullanıcının elle yapması planlanan
işi pipeline içine taşıyor, merge.py'de HİÇBİR değişikliğe gerek kalmadan.

Neden vLLM (ve bu sunucuda çalışması için gereken iki özel ayar): İlk
denemede vLLM'in PyPI'daki varsayılan paketi (`pip install vllm`) CUDA 13
gerektiren kernel'lerle geldi, ama bu sunucunun NVIDIA sürücüsü
(550.163.01) sadece CUDA 12.4'e kadar destekliyor — model yüklerken "CUDA
driver version is insufficient" hatası alındı. Çözüm: vLLM'in GitHub
release'lerinde ayrıca CUDA 12.9 için derlenmiş bir paket (`+cu129` etiketli
wheel) yayınlanıyor; bu, torch'un zaten kullandığımız cu129 derlemesiyle
aynı CUDA ailesinde olduğu için bu sürücüyle uyumlu (bkz. README kurulum
notu). İkinci bir engel: vLLM'in flashinfer tabanlı top-k/top-p sampling
kernel'i ilk kullanımda JIT derleme yapmaya çalışıyor ve bu ortamda uyumlu
bir nvcc/CUDA toolkit kurulu olmadığından derleme başarısız oluyordu.
Zaten greedy (temperature=0) sampling kullandığımız için bu kernel'e hiç
ihtiyacımız yok; `VLLM_USE_FLASHINFER_SAMPLER=0` ortam değişkeniyle bu
JIT derlemeli yol tamamen devre dışı bırakılıyor (run.sh bunu otomatik
ayarlıyor).

Neden logprob tabanlı olasılık çıkarımı: merge.py'nin prob_mean stratejisi
sürekli bir olasılık (0..1) bekliyor, sert bir 0/1 etiket değil. Modelden
tek bir "0" ya da "1" token'ı üretmesini isteyip, o token pozisyonundaki
logprob'lardan iki adayın (0 ve 1) göreli olasılığını hesaplıyoruz — bu,
modelin kendi "ne kadar eminim" bilgisini de submission'a taşımamızı
sağlıyor (tek başına sert bir 0/1'den çok daha bilgilendirici).

Delta-only relabel (dilim marjini genişletildiğinde): `slice.uncertainty_margin`
büyütülüp `slice --force` ile dilim yeniden üretildiğinde, bu dilim eskisinin
bir üst kümesidir. relabel aşaması, `outputs/relabels/{exp}_qwen_relabel.csv`
dosyasında zaten olasılığı bulunan id'leri baştan çıkarıp SADECE yeni eklenen
satırları Qwen'e gönderir; sonda eski+yeni sonuçlar birleştirilip aynı
dosyaya yazılır. Böylece marjini kademeli genişletmek, daha önce harcanan
GPU saatini tekrar harcamaz.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.utils import check_files_exist, log_stage_timing, mark_stage_done, set_seed, stage_done, tqdm_kwargs

# Greedy (temperature=0) sampling kullandığımız için flashinfer'in JIT
# derlemeli top-k/top-p kernel'ine hiç ihtiyacımız yok; bu ortamda uyumlu
# bir CUDA derleyicisi kurulu olmayabileceğinden, bu satırı import
# ZAMANINDAN önce (vLLM'in engine'i başlatmadan) ayarlıyoruz. run.sh de
# aynı değişkeni ayarlıyor; burada tekrar etmemizin sebebi, birisi
# relabel.py'yi run.sh dışında (ör. doğrudan `python -m src.run`) çalıştırırsa
# da güvenlik ağı olması.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

# HF/vLLM cache'inin KONUMU bu sunucuda kritik (2026-07-16'da yazma
# testleriyle doğrulandı): /workspace network volume'ü kota sınırlı
# (~81GB toplam; Qwen3.6-27B'nin ~55GB'ı sığmıyor, indirme "Disk quota
# exceeded" ile çöküyor), container kök diski (/) ise ~96GB boş ve modeli
# rahatça alıyor. Üstelik ~/.bashrc "HF_HOME=/workspace/hf_cache" export
# ettiği için setdefault yeterli DEĞİL — ortamdan gelen bu değeri bilerek
# eziyoruz. run.sh de aynısını yapıyor; buradaki kopya, relabel'ın run.sh
# dışında (doğrudan `python -m src.run`) çalıştırıldığı durum için.
# (Kök disk pod yeniden oluşturulunca silinir; cache olduğu için kabul
# edilebilir, model gerekirse tekrar indirilir.)
os.environ["HF_HOME"] = os.environ.get("TRENDYOL_HF_HOME", "/root/.cache/huggingface")
os.environ["VLLM_CACHE_ROOT"] = os.environ.get("TRENDYOL_VLLM_CACHE", "/root/.cache/vllm")


def _build_prompt(tokenizer, text: str, template: str, enable_thinking: bool) -> str:
    """Chat template'i uygulayıp tek bir prompt string'i üretir. Qwen3 ailesi
    'thinking' (uzun düşünme zinciri) ve 'non-thinking' (direkt cevap) iki
    modda çalışabiliyor; sınıflandırma görevi için hız ve tek-token cevap
    alabilmek amacıyla thinking KAPALI tutuluyor (config'den açılabilir).
    Chat template bu argümanı desteklemiyorsa (ör. farklı bir model ailesi
    denenirse) sessizce görmezden geliyoruz."""
    messages = [{"role": "user", "content": template.format(text=text)}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _extract_prob(output, positive_answer: str, negative_answer: str) -> float:
    """İlk üretilen token'ın logprob'larından ikili olasılık çıkarır.

    Neden top-k logprob araması gerekiyor: greedy decoding (temperature=0)
    zaten en olası token'ı seçiyor, ama biz sadece 'hangi token seçildi'
    değil 'model ne kadar eminmiş' bilgisini de istiyoruz. Bu yüzden
    SamplingParams(logprobs=K) ile üretilen token pozisyonundaki top-K
    adayın hepsine bakıp, aralarında "0" ve "1" var mı diye arıyoruz ve
    ikisinin göreli kütlesinden (softmax) bir olasılık hesaplıyoruz.

    Modelin ürettiği token ne "0" ne "1"e tam eşitse (nadir, ör. boşluk
    veya farklı bir karakter) ürettiği metnin ilk karakterine bakan kaba
    bir fallback'e düşüyoruz; o da başarısız olursa 0.5 (nötr) döndürüyoruz
    — bu durumda merge aşamasında bu satır diğer kaynaklarla (student
    olasılığı gibi) dengelenmiş olur, sert bir yanlış karara yol açmaz.
    """
    first_token_logprobs = output.outputs[0].logprobs[0] if output.outputs[0].logprobs else None
    pos_mass = 0.0
    neg_mass = 0.0
    if first_token_logprobs:
        for logprob_obj in first_token_logprobs.values():
            decoded = (logprob_obj.decoded_token or "").strip()
            if decoded == positive_answer:
                pos_mass += math.exp(logprob_obj.logprob)
            elif decoded == negative_answer:
                neg_mass += math.exp(logprob_obj.logprob)
    if pos_mass + neg_mass > 0:
        return pos_mass / (pos_mass + neg_mass)

    text = output.outputs[0].text.strip()
    if text.startswith(positive_answer):
        return 0.95
    if text.startswith(negative_answer):
        return 0.05
    return 0.5


def run(cfg, run_dir: Path, logger: logging.Logger, force: bool = False) -> dict:
    exp_name = cfg.experiment.name
    relabel_stage_dir = run_dir / "relabel"
    output_name = cfg.relabel.get("output_filename") or f"{exp_name}_qwen_relabel.csv"
    output_path = Path(cfg.paths.relabels_dir) / output_name

    if stage_done(relabel_stage_dir) and not force:
        logger.info(f"relabel aşaması zaten tamamlanmış ({relabel_stage_dir}), atlanıyor. (--force ile zorlayabilirsiniz)")
        return {"skipped": True}

    slice_path = Path(cfg.paths.slices_dir) / f"{exp_name}.parquet"
    check_files_exist({f"slice ({slice_path})": slice_path})
    relabel_stage_dir.mkdir(parents=True, exist_ok=True)

    # Dilim genişledikçe (ör. uncertainty_margin büyütülünce) --force ile
    # tekrar çağrıldığında, DAHA ÖNCE Qwen'den geçmiş satırları yeniden
    # etiketlemek hem GPU saatini boşa harcar hem de (temperature=0 olsa da)
    # gereksiz bir tekrar iş demektir. Bu yüzden output_path'te zaten bir
    # olasılığı olan id'leri baştan çıkarıp sadece YENİ (henüz etiketlenmemiş)
    # satırları işliyoruz; sonda eski + yeni sonuçlar birleştirilip aynı
    # dosyaya geri yazılıyor. Böylece "marjini genişlet, delta'yı etiketle"
    # iş akışı hiçbir satırı tekrar Qwen'e göndermeden çalışır.
    previously_labeled = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame(columns=["id", "prob"])

    set_seed(cfg.seed)

    with log_stage_timing(logger, "relabel"):
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer

        full_slice_df = pd.read_parquet(slice_path)
        debug_n = cfg.relabel.get("debug_n_rows")
        if debug_n:
            full_slice_df = full_slice_df.sample(n=min(debug_n, len(full_slice_df)), random_state=cfg.seed).reset_index(drop=True)
            logger.info(f"[debug_n_rows={debug_n}] relabel için {len(full_slice_df):,} satıra düşürüldü")

        already_ids = set(previously_labeled["id"]) if not previously_labeled.empty else set()
        slice_df = full_slice_df[~full_slice_df["id"].isin(already_ids)].reset_index(drop=True)
        n_already = len(full_slice_df) - len(slice_df)
        if n_already:
            logger.info(
                f"{n_already:,} satır önceki bir relabel çalışmasından zaten etiketlenmiş, "
                f"tekrar Qwen'e gönderilmeyecek. Sadece {len(slice_df):,} yeni satır işlenecek."
            )

        # shard dizini, İŞLENECEK DELTA'nın GERÇEK İÇERİĞİNİN hash'ine göre
        # ad alanına ayrılıyor (margin değeri gibi dolaylı bir proxy'ye göre
        # DEĞİL): aynı delta ile yarıda kalan bir çalışma doğru resume
        # edilir; delta herhangi bir sebeple değişirse (margin genişletme,
        # prepare/infer'ın yeniden çalıştırılması, ...) farklı bir hash
        # üretilir ve eski shard'lar YANLIŞLIKLA "tamamlanmış" sayılmaz.
        # Sadece margin'e göre adlandırmak, dilim içeriği başka bir sebeple
        # değişip margin aynı kalırsa sessizce hatalı sonuç üretebilirdi.
        content_fingerprint = hashlib.md5(
            "|".join(sorted(slice_df["id"].astype(str))).encode("utf-8")
        ).hexdigest()[:12]
        shards_dir = relabel_stage_dir / "shards" / f"delta_{content_fingerprint}"
        shards_dir.mkdir(parents=True, exist_ok=True)

        if len(slice_df) == 0:
            logger.info("İşlenecek yeni satır yok, mevcut relabel çıktısı aynen korunuyor.")
            merged = full_slice_df.merge(previously_labeled, on="id", how="left")
            qwen_pred = (merged["prob"] >= 0.5).astype(int)
            stats = {
                "n_rows": len(previously_labeled),
                "n_new_rows": 0,
                "n_already_labeled": n_already,
                "model_name": cfg.relabel.model_name,
                "agree_with_teacher": round(float((qwen_pred == merged["teacher_label"]).mean()), 4),
                "agree_with_student": round(
                    float((qwen_pred == (merged["student_prob"] >= 0.5).astype(int)).mean()), 4
                ),
                "output_path": str(output_path),
            }
            mark_stage_done(relabel_stage_dir, stats)
            return stats

        model_name = cfg.relabel.model_name
        logger.info(f"Relabel modeli yükleniyor: {model_name} (27B ölçeğinde bir model için birkaç dakika sürebilir)")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        # Qwen3.6-27B'ye özgü iki ek ayar (ilk gerçek koşuda öğrenildi, 2026-07-16):
        #   * max_num_seqs: Qwen3.6 hibrit mimarili (attention + Mamba/GDN
        #     linear-attention katmanları) ve her decode dizisi bir Mamba cache
        #     bloğu istiyor. 27B model + %90 GPU'da yalnızca ~296 blok
        #     sığdığından vLLM'in varsayılanı (1024 eşzamanlı dizi) engine'i
        #     "max_num_seqs exceeds available Mamba cache blocks" hatasıyla
        #     çökertti. 256'ya düşürüyoruz — throughput'u sınırlamaz çünkü
        #     zaten kısa (max 4 token) üretimler yapıyoruz.
        #   * gdn_prefill_backend="triton": GDN prefill kernel'inin varsayılan
        #     flashinfer yolu ilk kullanımda nvcc ile JIT derleme istiyor ve bu
        #     ortamda uyumlu nvcc olmadığı için derlenemiyor (warmup'ta her
        #     katman için uyarı yağdı). Triton backend'i JIT gerektirmeden
        #     çalışıyor; vLLM'in kendi log mesajı da bunu öneriyor.
        llm = LLM(
            model=model_name,
            dtype=cfg.relabel.get("dtype", "bfloat16"),
            gpu_memory_utilization=cfg.relabel.get("gpu_memory_utilization", 0.90),
            max_model_len=cfg.relabel.get("max_model_len", 2048),
            max_num_seqs=cfg.relabel.get("max_num_seqs", 256),
            gdn_prefill_backend=cfg.relabel.get("gdn_prefill_backend", "triton"),
            trust_remote_code=True,
        )
        sampling_params = SamplingParams(
            temperature=cfg.relabel.get("temperature", 0.0),
            max_tokens=cfg.relabel.get("max_tokens", 4),
            logprobs=cfg.relabel.get("logprobs", 20),
        )

        template = cfg.relabel.prompt_template
        positive_answer = str(cfg.relabel.get("positive_answer", "1"))
        negative_answer = str(cfg.relabel.get("negative_answer", "0"))
        enable_thinking = cfg.relabel.get("enable_thinking", False)

        shard_size = cfg.relabel.get("shard_size", 5000)
        n_total = len(slice_df)
        n_shards = (n_total + shard_size - 1) // shard_size
        logger.info(f"İşlenecek {n_total:,} yeni satır, {n_shards} shard'a bölünüyor (shard_size={shard_size:,})")

        n_skipped = 0
        n_fallback = 0
        for shard_idx in tqdm(range(n_shards), desc="relabel shard'lar", **tqdm_kwargs()):
            shard_path = shards_dir / f"shard_{shard_idx:05d}.parquet"
            if shard_path.exists():
                n_skipped += 1
                continue

            start = shard_idx * shard_size
            end = min(start + shard_size, n_total)
            shard_df = slice_df.iloc[start:end]

            prompts = [
                _build_prompt(tokenizer, text, template, enable_thinking) for text in shard_df["text"]
            ]
            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

            probs = []
            for out in outputs:
                prob = _extract_prob(out, positive_answer, negative_answer)
                if prob == 0.5:
                    n_fallback += 1
                probs.append(prob)

            out_df = pd.DataFrame({"id": shard_df["id"].values, "prob": probs})
            out_df.to_parquet(shard_path, index=False)

        if n_skipped:
            logger.info(f"{n_skipped} shard zaten tamamlanmıştı, atlandı (resume).")
        if n_fallback:
            logger.warning(
                f"UYARI: {n_fallback:,} satırda model beklenen '{positive_answer}'/'{negative_answer}' "
                f"token'ını üretmedi, nötr (0.5) olasılık kullanıldı. Bu sayı yüksekse "
                f"prompt_template ya da max_tokens ayarını gözden geçirin."
            )

        logger.info("Yeni satırların shard'ları birleştiriliyor...")
        shard_files = sorted(shards_dir.glob("shard_*.parquet"))
        new_df = pd.concat([pd.read_parquet(f) for f in shard_files], axis=0, ignore_index=True)
        new_df = new_df.drop_duplicates(subset="id", keep="last")

        # Önceki çalıştırmada etiketlenmiş satırlarla birleştir — bu, marjin
        # genişletilip sadece delta işlendiğinde eski sonuçların kaybolmamasını
        # sağlıyor. Çakışma teorik olarak olmamalı (already_ids zaten
        # çıkarılmıştı) ama olursa yeni sonuç kazansın diye keep='last'.
        all_df = (
            new_df
            if previously_labeled.empty
            else pd.concat([previously_labeled, new_df], axis=0, ignore_index=True)
        )
        all_df = all_df.drop_duplicates(subset="id", keep="last")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        all_df.to_csv(output_path, index=False)
        logger.info(
            f"Relabel sonucu yazıldı: {output_path} (toplam {len(all_df):,} satır, "
            f"bunun {len(new_df):,} tanesi bu çalıştırmada yeni etiketlendi)"
        )

        # Teşhis amaçlı: Qwen'in kararı teacher/student ile ne kadar örtüşüyor?
        # Dilimin TAMAMI (eski + yeni) üzerinden hesaplanıyor. Bunlar merge'e
        # dahil edilmiyor, sadece log/rapor amaçlı.
        merged = full_slice_df.merge(all_df, on="id", how="left")
        qwen_pred = (merged["prob"] >= 0.5).astype(int)
        agree_teacher = float((qwen_pred == merged["teacher_label"]).mean())
        agree_student = float((qwen_pred == (merged["student_prob"] >= 0.5).astype(int)).mean())
        logger.info(
            f"Qwen relabel <-> teacher uyuşma oranı: {agree_teacher:.4f}  |  "
            f"Qwen relabel <-> student uyuşma oranı: {agree_student:.4f}"
        )

        stats = {
            "n_rows": len(all_df),
            "n_new_rows": len(new_df),
            "n_already_labeled": n_already,
            "n_fallback": n_fallback,
            "model_name": model_name,
            "agree_with_teacher": round(agree_teacher, 4),
            "agree_with_student": round(agree_student, 4),
            "output_path": str(output_path),
        }
        mark_stage_done(relabel_stage_dir, stats)
        return stats
