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

## 2026-12-14 · Ağırlıkları doğrudan değiştirme (`10_agirlik_duzenleme.py`)

Ortam: bulut makinesi, CPU (4 çekirdek), bf16, model HuggingFace'ten. Veri: Anti-UAV300 kopyası
`CornBac0n/Anti-UAV-RGBT` (HF; yapı resmi sürümle aynı, 318 video), `02_build_crops.py --frames-per-video 2`.
Her videodan ilk seçilen kare: drone'lu kırpma + aynı kareden drone'suz kırpma (`--per-video 1`).
Karar B=0 (düşünmeden hemen "DECISION:" ile zorlanmış), Δ = logit YES − logit NO, istem `free`.
TPR = drone'lu kırpmada Δ>0, TNR = drone'suzda Δ≤0, denge = (TPR+TNR)/2, AUROC Δ'dan.
ΔAUROC için 1000 eşli bootstrap. Dil sağlığı: 6 sabit İngilizce cümlede token başına kayıp (düşük = iyi).
`@-9`: aynı matris türleri, aynı tutulan rank oranı, 8–14. katmanlarda (kontrol).

### Doğrulama taraması (val, 129 kırpma: 67 drone'lu + 62 drone'suz)

| Koşul | AUROC | ΔAUROC %95 | Denge | TPR | TNR | Dil kaybı |
|---|---|---|---|---|---|---|
| düzenlemesiz | 0,975 | | 0,619 | 0,24 | 1,00 | 2,83 |
| WW kuyruğu, α>6 (17–23, 26 matris) | 0,854 | [−0,181, −0,065] | 0,649 | 0,30 | 1,00 | 4,50 |
| aynısı 8–14 | 0,668 | [−0,415, −0,202] | 0,524 | 1,00 | 0,05 | 3,39 |
| %50 rank tut, 49 matris (17–23) | 0,897 | [−0,134, −0,024] | 0,649 | 0,30 | 1,00 | 4,59 |
| aynısı 8–14 | 0,782 | [−0,271, −0,124] | 0,604 | 0,22 | 0,98 | 3,30 |
| %10 rank tut, MLP (17–23, LASER tarzı) | 0,985 | [−0,001, +0,030] | 0,500 | 1,00 | 0,00 | 4,51 |
| aynısı 8–14 | 0,307 | [−0,758, −0,567] | 0,500 | 1,00 | 0,00 | 3,53 |
| WW kuyruğu, yalnız dikkat (17–23, 13 matris) | 0,785 | [−0,269, −0,123] | 0,619 | 0,24 | 1,00 | 3,47 |
| aynısı 8–14 | 0,846 | [−0,194, −0,060] | 0,798 | 0,81 | 0,79 | 2,94 |
| WW kuyruğu, tüm katmanlar (0–27) | 0,131 | [−0,917, −0,756] | 0,191 | 0,27 | 0,11 | 16,24 |

Gözlemler:
- Düzenlemesiz model drone'lu/drone'suz kırpmaları içeride çok iyi ayırıyor (AUROC 0,975) ama eşik 0'da
  drone'ların yalnız %24'üne EVET diyor. Doğrulamada en iyi eşik (Δ = −4,9) ile denge doğruluğu 0,947
  (örneklem içi): hatanın çoğu ayırt etmede değil, karar eşiğinde.
- Hiçbir veri gerektirmeyen düzenleme AUROC'u belirgin artırmadı; hepsi dil kaybını artırdı.
- Aynı düzenleme 17–23'te yapılınca 4 çiftin 3'ünde ayırt etme 8–14'tekinden daha iyi korundu.
  En büyük fark LASER tarzı MLP kırpmada: 17–23'te 0,985, 8–14'te 0,307. İstisna: yalnız dikkat
  matrislerinde kontrol (8–14) daha iyi çıktı ve eşiği kaydırdı (denge 0,798).
- WeightWatcher SVDSmoothing kuralını bütün modele uygulamak modeli çökertiyor (dil kaybı 16,2).
- 17–23'teki "zayıf" (α > 6) matrislerin küçük bileşenleri gürültü değil: atılınca dil bozuluyor.

### Test kümesi (178 kırpma: 91 drone'lu + 87 drone'suz; seçim kuralı teste bakmadan önce)

Seçim kuralı: doğrulamada AUROC'u en yüksek 17–23 düzenlemesi → `frac:17-23:0.1:mlp`. Testte bir kez ölçüldü.

| Koşul | AUROC | ΔAUROC %95 | Denge | TPR | TNR | Dil kaybı |
|---|---|---|---|---|---|---|
| düzenlemesiz | 0,949 | | 0,527 | 0,05 | 1,00 | 2,83 |
| %10 rank tut, MLP (17–23) | 0,964 | [+0,005, +0,026] | 0,500 | 1,00 | 0,00 | 4,51 |
| aynısı 8–14 | 0,381 | [−0,650, −0,490] | 0,500 | 1,00 | 0,00 | 3,53 |

- 17–23 kırpması testte AUROC'u küçük ama anlamlı artırdı (+0,015); 8–14'te ayırt etme çöktü.
- İkisi de eşik 0'da her şeye EVET diyor (Δ hep pozitif); karar için tek başına kullanılamaz.
- Düşünme açıkken (128 token, 8 drone'lu kırpma) düzenlemesiz modelin Δ'ları hep negatif (−21,4 … −1,25).
  %90 atılmış modeller (17–23 ve 8–14) düşüncede yalnız boşluk/yeni satır üretti: 0/8 okunur metin.

### Kıyas çizgisi: yalnız eşik ayarı, ağırlık değişikliği yok (`12_esik_kiyas.py`)

Düzenlemesiz modelin Δ'sı için eşik doğrulamada seçildi (denge doğruluğunu en yükselten orta nokta: Δ = −4,94),
testte bir kez uygulandı. %95 aralık: 2000 bootstrap (sınıf içinde yeniden örnekleme).

| | TPR | TNR | Denge |
|---|---|---|---|
| eşik 0 | 0,05 | 1,00 | 0,527 |
| eşik −4,94 (val'de seçildi) | 0,87 | 0,94 | **0,905** [0,861, 0,945] |

Sorunun büyük kısmı ayırt etmede değil, karar eşiğinde. Her ağırlık düzeltmesi bu kıyas çizgisiyle karşılaştırılmalı.

## 2026-12-14 · Hedefli LoRA (`11_lora_hedefli.py`)

Aynı bütçe: rank 8, 7 matris türü × 7 katman = 2.179.072 eğitilebilir parametre (modelin ~%0,1'i), 300 adım,
AdamW 1e-4, eğitim bölmesinden 609 kırpma (her videodan 2 kare; val/test videolarından ayrı). Kayıp: B=0'da
[NO, YES] logitleri üzerinde çapraz entropi, sırayla drone'lu/drone'suz. Ana ağırlıklar donuk. Tek tohum (0).

| Koşul (test, 178) | AUROC | Denge (eşik 0) | TPR | TNR | Dil kaybı | Denge (val'de seçilen eşik) |
|---|---|---|---|---|---|---|
| düzenlemesiz | 0,949 | 0,527 | 0,05 | 1,00 | 2,83 | 0,905 (eşik −4,94) |
| LoRA 17–23 | 0,963 | 0,769 | 0,55 | 0,99 | 2,84 | 0,927 (eşik −2,94) |
| LoRA 8–14 (kontrol) | 0,982 | **0,928** | 0,87 | 0,99 | 2,84 | 0,938 (eşik −2,19) |

Doğrulamada (129): LoRA 17–23 denge 0,873 (TPR 0,75), LoRA 8–14 denge 0,925 (TPR 0,85).

Eşli bootstrap (2000, sınıf içi), test:
- Eşik 0'da 8–14 − 17–23: +0,159 [+0,110, +0,209] → anlamlı.
- Eşik 0'da 8–14 − yalnız eşik ayarı (düzenlemesiz, −4,94): +0,023 [−0,016, +0,067] → fark yok.
- Val eşiğiyle LoRA − yalnız eşik ayarı: 17–23 +0,022 [−0,001, +0,049]; 8–14 +0,032 [−0,001, +0,071] → fark yok.

Gözlemler:
- İkisi de dili bozmadı (2,83 → 2,84); kırpmanın tersine (2,9–4,6).
- Beklentinin tersine kontrol katları (8–14) çok daha iyi çıktı. Olası açıklama: logit lense göre drone kanıtı
  8–17'de oluşuyor; ek parça orada sinyali güçlendirip üst katlara taşıyor olabilir. 17–23 kırpmada "kararın yeri"
  gibi davrandı (kırpılınca ayırt etme korundu), ama düzeltmenin en etkili olduğu yer orası değil.
- 8–14 LoRA modelin kendi cevabıyla (eşik 0) yalnız eşik ayarı kadar iyi; dışarıdan eşik gerektirmiyor.
- Sınırlar: tek tohum, tek bütçe (rank 8, 300 adım). Sırada: her 7'li blokta (0–6, 7–13, 14–20, 21–27) ve 3 tohumla
  katman taraması; düşünme açıkken (B>0) değerlendirme.

## 2026-12-14 · Doz–cevap: 17–23 MLP kırpması (`10_agirlik_duzenleme.py`)

Önceden yazılmış kural: doğrulamada eşik 0'daki denge doğruluğu en yüksek tutulan oran seçilir (eşitlikte büyük oran),
testte o oran + 8–14 kontrolü bir kez ölçülür.

Doğrulama (129), 17–23'te yalnız MLP matrisleri (21 matris), tutulan rank oranı ρ:

| Atılan pay (1−ρ) | AUROC | Denge | TPR | TNR | Δ+ | Δ− | Dil kaybı |
|---|---|---|---|---|---|---|---|
| 0 (düzenlemesiz) | 0,975 | 0,619 | 0,24 | 1,00 | −1,55 | −9,04 | 2,83 |
| %50 | 0,981 | 0,657 | 0,31 | 1,00 | −0,30 | −5,30 | 3,01 |
| %70 | 0,986 | 0,746 | 0,49 | 1,00 | +0,89 | −3,16 | 3,76 |
| **%80** | 0,987 | **0,953** | 0,97 | 0,94 | +2,34 | −0,72 | 4,18 |
| %90 | 0,985 | 0,500 | 1,00 | 0,00 | +2,93 | +0,92 | 4,51 |

Test (178), seçilen %80:

| Koşul | AUROC | Denge | TPR | TNR | Dil kaybı |
|---|---|---|---|---|---|
| düzenlemesiz | 0,949 | 0,527 | 0,05 | 1,00 | 2,83 |
| %80 kırpma, 17–23 MLP | 0,962 | **0,904** | 0,95 | 0,86 | 4,18 |
| aynısı 8–14 | 0,385 | 0,500 | 1,00 | 0,00 | 3,35 |

- Kırpma arttıkça iki sınıfın Δ'sı da yukarı kayıyor (terazi "evet"e); ayırt etme (AUROC) neredeyse sabit.
  "Hayır" itmesinin bir kısmı 17–23'ün MLP matrislerinin küçük tekil bileşenlerinde.
- Testte %80 kırpma yalnız eşik ayarı kadar iyi (0,904'e karşı 0,905); 8–14'te aynı işlem ayırt etmeyi yıkıyor.
- Bedeli: dil kaybı 2,83 → 4,18; düşünme açıkken (128 token, 8 drone'lu kırpma) 0/8 okunur metin, yalnız boş satır.
  Yani düzeltme yalnız düşünmeden zorlanan kararda geçerli.

## 2026-12-14 · Düşünme açıkken LoRA 8–14 (ön sonuç, koşu yarıda durduruldu)

`10_agirlik_duzenleme.py --adapter runs/lora_8_14/adapter --split test --per-video 1 --limit 16 --think-n 8 --think-neg --think-budget 128`, 128 token düşünme,
sonra zorlanmış "DECISION:" ile Δ = logit(YES) − logit(NO). Koşu 8 drone'lu + 4 boş kırpmadan sonra durduruldu;
sonuçlar JSON'a yazılmadı, yalnız günlükte (log) var.

| Model | Drone'lu kırpmada Δ > 0 | Boş kırpmada Δ < 0 |
|---|---|---|
| düzenlemesiz (aynı 8 + 8 kırpma) | 0/8 | 8/8 |
| LoRA 8–14 | 7/8 | 4/4 (Δ ≈ −19) |

- LoRA 8–14, drone'lu kırpmalarda Δ: +2,00, +10,00, +5,25, +8,75, +0,38, +8,50, +4,62, −6,75.
  Düşünme metninde açıkça "YES" yazılan kırpma 2/8; diğerlerinde karar zorlanmış adımda YES tarafında.
- Az örnek ve tek koşu: ön sonuç. Tam test (bütün test kümesi, 17–23 ile birlikte) sırada.

