# Hoca görüşmesi sunumları

## 10 dakikalık sunum (güncel)

- `Termal_VLM_Sunum_10dk.pdf`: 25 ana slayt (içindekiler dahil) + 1 kaynakça slaytı (16:9). Her slaytta tek fikir, grafik/şekil ağırlıklı; kaynakça özetten sonra.
- `Sunum_Metni_10dk.pdf`: slayt slayt konuşma metni (~9 dakika), yöntem notları ve olası sorular.
- `slaytlar10.html`: PDF'in kaynağı (Chromium ile 1920×1080 sayfa olarak yazdırılır; `img/` klasörünü kullanır).
- `prova.html`: prova sayfası (25 slaytın metni, ezber kelimeleri, zamanlı prova, kavram dersleri, hoca soruları, sayılar).

Akış: kapak ve içindekiler (1–2) → motivasyon, model ve veri (3–7) → problem ve sorular (8–9) → literatür (10) → bulgular (11–15) → hipotez ve deneyler (16–23) → sıradaki adımlar ve özet (24–25) → kaynakça.

## 20 dakikalık sunum

- `Termal_VLM_Sunum_20dk.pdf`, `Sunum_Metni_20dk.pdf`, `slaytlar20.html`: aynı içerik, literatür ve bulgular daha ayrıntılı.

## Sayıların kaynağı

Bütün sayılar koşulmuş deneylerden gelir: `docs/sonuclar.md` (tablolar) ve `docs/veri/` (özet JSON ve resim başına CSV).
- Ağırlık kırpma ve doz–cevap: `scripts/10_agirlik_duzenleme.py` (val 129, test 178 kırpma).
- Yalnız eşik ayarı: `scripts/12_esik_kiyas.py`.
- Hedefli LoRA: `scripts/11_lora_hedefli.py` (tek tohum).
- Düşünme açıkken LoRA ön sonucu (slayt 19): `scripts/10_agirlik_duzenleme.py --adapter ... --think-neg`; koşu yarıda durduruldu, ayrıntı `docs/sonuclar.md`.
- "45 kat → 610 kat", bina (logit lens) ve dikkat bulguları 4 resimlik ilk denemeden; büyük örneklemde tekrarlanacak.
- 45 kat → 610 kat, ortalama YES−NO logit farkından gelir: e^3,81 ≈ 45 (B = 0), e^6,42 ≈ 614 (B = 128).

Önceki 13 slaytlık 10 dakikalık sürüm (ağırlık deneylerinden önce) git geçmişinde: `f47c401`. `slaytlar.html` o sürüme aittir.
