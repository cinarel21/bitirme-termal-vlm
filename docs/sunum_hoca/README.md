# Hoca görüşmesi sunumları

## 10 dakikalık sunum (güncel)

- `Termal_VLM_Sunum_10dk.pdf`: 15 ana slayt + 5 yedek slayt (16:9). Yedekler özetten sonra; soru gelirse açılır.
- `Sunum_Metni_10dk.pdf`: slayt slayt konuşma metni (~9,5 dakika), yöntem notları ve olası sorular.
- `slaytlar10.html`: PDF'in kaynağı (Chromium ile 1920×1080 sayfa olarak yazdırılır; `img/` klasörünü kullanır).

Akış: ne yapıyorum (1–4) → literatür ve boşluk (5) → ne buldum (6–9) → ağırlıkları değiştirdim (10–13) → ileride ve özet (14–15).

## 20 dakikalık sunum

- `Termal_VLM_Sunum_20dk.pdf`, `Sunum_Metni_20dk.pdf`, `slaytlar20.html`: aynı içerik, literatür ve bulgular daha ayrıntılı.

## Sayıların kaynağı

Bütün sayılar koşulmuş deneylerden gelir: `docs/sonuclar.md` (tablolar) ve `docs/veri/` (özet JSON ve resim başına CSV).
- Ağırlık kırpma ve doz–cevap: `scripts/10_agirlik_duzenleme.py` (val 129, test 178 kırpma).
- Yalnız eşik ayarı: `scripts/12_esik_kiyas.py`.
- Hedefli LoRA: `scripts/11_lora_hedefli.py` (tek tohum).
- "45 kat → 610 kat", bina (logit lens) ve dikkat bulguları 4 resimlik ilk denemeden; büyük örneklemde tekrarlanacak.
- 45 kat → 610 kat, ortalama YES−NO logit farkından gelir: e^3,81 ≈ 45 (B = 0), e^6,42 ≈ 614 (B = 128).

Önceki 13 slaytlık 10 dakikalık sürüm (ağırlık deneylerinden önce) git geçmişinde: `f47c401`. `slaytlar.html` ve `prova.html` o sürüme aittir.
