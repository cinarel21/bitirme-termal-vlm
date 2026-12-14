# Sonuçlar

Yalnızca koşulan deneylerin sayıları. Ortam: Kaggle, T4 GPU, `farhanzzzzz/anti-uav-rgbt` (Anti-UAV300 kopyası).

## 2026-12-14 · Veri seti özeti (`07_figures.py data`)

| Ölçü | Değer |
|---|---|
| Video (IR / RGB) | 318 / 318 |
| Bölme (train / val / test) | 160 / 67 / 91 |
| Etiketli IR drone kutusu | 292.907 |
| Drone boyutu √(w·h), ortanca | 37,1 px (IR kare 640×512) |
| Boyut sınıfları | medium 213.309 · small 77.917 · tiny 1.411 · large 270 |
| Drone görünen kare oranı (ortalama) | %98,6 |

Kopyanın yapısı resmi sürümle aynı: `train|val|test/<video>/{infrared,visible}.{json,mp4}`. Ek olarak `label_new/` klasörü var (incelenmedi).

## 2026-12-14 · İlk deneme (`00_smoke_test.py --n 4`)

Qwen3-VL-2B-Thinking, serbest istem, greedy, en fazla 128 düşünce tokenı. 4 IR pozitif kırpma (test bölmesi, `20190925_111757_1_{1,10,2,3}`, ilk drone'lu kare, hepsi medium). Değer = YES − NO logit farkı.

| Kırpma | B=0 | B=32 | B=64 | B=128 | Karar katmanı (B=0 → 128) | Görüntüye dikkat (ilk 16 / son 16 token) |
|---|---|---|---|---|---|---|
| 1_1 | −4,48 | −5,45 | −8,41 | −7,23 | 22 → 20 | 0,076 / 0,037 |
| 1_10 | −3,33 | −4,70 | −4,08 | −5,45 | 22 | 0,035 / 0,042 |
| 1_2 | −4,69 | −6,42 | −6,98 | −7,80 | 22 → 19 | 0,034 / 0,055 |
| 1_3 | −2,73 | −4,19 | −4,31 | −5,19 | 22 | 0,035 / 0,044 |
| Ortalama | −3,81 | −5,19 | −5,95 | −6,42 | | |

Gözlemler (n = 4, genelleme yok):
- 4/4 kırpmada model her bütçede "drone değil" dedi (hepsi yanlış).
- Düşünce uzadıkça YES−NO farkı daha negatif: yanlış karara güven artıyor.
- Karar katmanı 28 katmanın 19–22. katları.
- Düşüncede "bright spot / blurry shape in the center" ifadesi geçiyor: model nesneyi fark ediyor ama drone olarak adlandırmıyor.
- Görüntüye giden dikkat payı (ilk/son 16 token) %3,4–7,6. Adım adım bakınca (8 token kayan ortalama): 20–60. tokenlarda %10–13'e çıkıyor, 70. tokendan sonra %2–4'e iniyor ([şekil](figures/06_dikkat.png)).
- Düşünce 128 tokenda kesildi, hiçbirinde düşünme bitmedi.

Sınırlar ve sıradakiler: yalnız pozitif örnek olduğu için "her zaman HAYIR" önyargısı ayrılamıyor → negatif kırpmalar; termal ipuçlu istem; daha uzun düşünce (512); val bölmesinde daha çok örnek.

## 2026-12-14 · WeightWatcher (`08_weightwatcher.py`)

Qwen3-VL-2B-Thinking, yalnızca dil modelinin 28 katmanı (katman başına 7 matris: q, k, v, o, gate, up, down), fp32, CPU. Değer = katmandaki matrislerin ortalama α'sı.

| Katmanlar | Ortalama α | Not |
|---|---|---|
| 0–16 | 5,19 | hepsi 4,6–6,0 arası (iyi eğitilmiş bant 2–6) |
| 17–23 | 6,99 | 17: 7,99 · 18: 6,64 · 19: 6,91 · 20: 8,03 · 21: 5,30 · 22: 7,48 · 23: 6,55 |
| 24–27 | 5,54 | |

En yüksek tek matris α'ları: katman 17 (22,3) ve 20 (17,1). Tam tablo: Kaggle çıktısı `ww_alpha_per_layer.csv`.

Gözlem: bandın üstüne çıkan (WeightWatcher'a göre daha az eğitilmiş) katmanlar 17–23; ilk denemede karar katmanı 19–22. Örtüşme ilginç ama n = 4'e dayanıyor; α'nın büyük dil modellerinde yorumu da tartışmalı. 2. aşamada hedefli ince ayar için aday katmanlar.
