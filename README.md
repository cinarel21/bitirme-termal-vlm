# Termal Görüntülerde Görsel Dil Modellerinin Düşünme Sürecinin Mekanistik Analizi ve İyileştirilmesi

**Drone tespiti uygulaması**

Görsel dil modelleri (VLM) bir görüntüye bakıp adım adım düşünerek karar verebiliyor. Bu proje, termal (kızılötesi) görüntülerde bu düşünme sürecinin **içeride nasıl işlediğini** inceliyor ve bu bilgiyi düşünmeyi daha kısa ve görsel kanıta daha bağlı hale getirmek için kullanıyor.

- Sunum: [docs/sunum_hoca/Termal_VLM_Sunum_10dk.pdf](docs/sunum_hoca/Termal_VLM_Sunum_10dk.pdf)
- Çalışma raporu (taslak): [docs/rapor_taslak.md](docs/rapor_taslak.md)
- Literatür taraması: [docs/literatur.md](docs/literatur.md)
- Çalışma günlüğü: [docs/gunluk.md](docs/gunluk.md)

## Araştırma soruları

| | Soru | Yöntem |
|---|---|---|
| **AS1 — Ne zaman?** | Drone kararı modelin iç temsillerinde ne zaman oluşuyor? Düşünmenin kaçıncı tokenında, kaçıncı katmanında? | Logit lens, doğrusal probe |
| **AS2 — Nereye bakıyor?** | Düşünme ilerledikçe dikkatin görüntüye ve drone bölgesine giden payı nasıl değişiyor? | Dikkat payı analizi |
| **AS3 — Neden?** | Karar gerçekten termal kanıttan mı, yoksa dil önyargısından mı geliyor? | Aktivasyon yamalama |
| **AS4 — Kullanım** | Kararın erken oluştuğunu gösteren iç sinyal gereksiz düşünmeyi kesmek için kullanılabilir mi? | Probe tabanlı erken durdurma |
| **AS5 — Müdahale** | Eğitimsiz müdahale ile model daha kısa düşünüp termali daha iyi kullanabilir mi? | Durma yönü, görsel dikkat güçlendirme, termal→RGB kaydırma |

## Klasör yapısı

```
src/tvlm/
  budget.py         kararlı minimum yeterli bütçe (B*), kararsızlık oranı
  geometry.py       kutu/kırpma hesapları, drone kutusunu token ızgarasına eşleme
  data_antiuav.py   Anti-UAV300 okuyucu, pozitif/negatif/silinmiş kırpma üretimi
  vlm.py            model yükleme, bütçe zorlama, logit lens, dikkat payı, aktivasyon yamalama
  probe.py          doğrusal probe ve iç sinyalle erken durdurma
  steer.py          düşünmeye müdahale: durma yönü, görsel dikkat güçlendirme, termal->RGB
scripts/
  00_smoke_test.py         birkaç görüntüyle hızlı deneme
  01_inspect_dataset.py    veri setinin gerçek yapısını göster
  02_build_crops.py        kırpmaları üret (video düzeyinde bölme korunur)
  03_reason_and_measure.py ana deney: muhakeme + bütçe + logit lens + dikkat + probe özellikleri
  04_patching.py           nedensellik deneyi (aktivasyon yamalama)
  05_analyze.py            özet rapor: B*, karar katmanı, dikkat, probe, erken durdurma
  06_intervene.py          müdahale deneyleri: doğruluk, token, süre karşılaştırması
  07_figures.py            şekiller (veri örnekleri, bütçe, logit lens, dikkat)
  08_weightwatcher.py      ağırlık spektrumu analizi: katman başına α (GPU gerekmez)
notebooks/
  01_ilk_veriler.ipynb     Kaggle: veri incelemesi + ilk deneme + şekiller
tests/                     modelden bağımsız birim testleri (CPU)
docs/                      sunum, rapor taslağı, literatür, Kaggle rehberi, günlük
```

## Hızlı başlangıç

```bash
pip install -r requirements.txt
pytest -q tests
```

GPU deneyleri Kaggle Notebook'ta çalışır: [docs/kaggle_calistirma.md](docs/kaggle_calistirma.md).

## Protokol özeti

- **Veri:** Anti-UAV300 (RGB + IR). Hazır video düzeyindeki train/val/test bölmesi korunur.
- **Örnekler:** Drone'lu bağlamlı kırpma (pozitif), aynı kareden drone'suz kırpma (negatif), drone'u silinmiş kırpma (yamalama için).
- **Model:** Qwen3-VL-2B-Thinking (ana), Qwen3-VL-2B-Instruct (karşılaştırma). Apache-2.0.
- **Bütçeler:** 0, 32, 64, 128, 256, 512 token; her bütçede `DECISION:` ile karara zorlanır.
- **B\*:** Kararın doğru olduğu ve sonraki hiçbir bütçede bozulmadığı en küçük bütçe.
- **Kayıt kuralı:** Sonuç tablolarına yalnızca koşulan deneylerin sayıları girer.

## Etik

Yalnızca savunma amaçlı tespit ve doğrulama. Kişisel veri işlenmez. Anti-UAV veri seti MIT lisanslıdır.
