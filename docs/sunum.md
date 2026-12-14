# Sunum

**Termal Görüntülerde Görsel Dil Modellerinin Düşünme Sürecinin Mekanistik Analizi ve İyileştirilmesi: Drone Tespiti Uygulaması**

Elif Beyza Çınar · İTÜ Fizik Mühendisliği · 10 dakikalık, herkesin anlayacağı dilde sunum

---

### 1. Yapay zekâ nasıl "düşünür"?
- Model cevaptan önce düşüncesini kelime kelime yazar (`<think> … </think>`), sonra karar verir.
- Her parça bir token; her token zaman ve işlem gücü harcar.
- Kedi örneği: "İki gözü var mı? Kuyruğu var mı? Bıyığı var mı?" **3 soru yerine 1 soru yetiyorsa?**

### 2. Sorun: iki kötü alışkanlık
1. **Gereğinden fazla düşünüyor:** karar belliyken yazmaya devam ediyor; bazen doğru cevabı bozuyor.
2. **Düşündükçe görüntüden kopuyor:** dikkat resimden kendi yazdığı metne kayıyor (More Thinking, Less Seeing, 2025).
- Termalde durum daha kötü: modeller çoğunlukla renkli fotoğrafla eğitildi (ThermEval, 2026).

### 3. Neden termal ve drone?
- Gece, sis, duman: renkli kamera kör, termal kamera ısıyı görür.
- Drone birkaç piksellik sıcak nokta: model gerçekten bakmazsa göremez.
- Savunmada karar hızlı ve açıklanabilir olmalı.
- Veri: Anti-UAV (termal + renkli video, drone konumları işaretli, MIT lisansı).

### 4. Mekanistik yorumlanabilirlik: modelin içine bakmak
- "Hastaya *neren ağrıyor?* diye sormak yerine MR çekmek."
- Model ~28 katlı bir bina: görüntü ve soru alttan girer, cevap en üstten çıkar. Her katta "şu an ne düşünüyorsun?" diye bakıyoruz.

### 5. Bu alanda neler yapılmış?
| Çalışma | Ne gösterdi? |
|---|---|
| Logit lens (2020) | Ara katlarda "model şu an ne diyor?" okunabilir |
| Neo vd., ICLR 2025 | VLM'de görüntü bilgisi hangi katlarda işleniyor |
| Zhang vd., 2025 | Model cevabının doğru olduğunu içeriden "biliyor" |
| More Thinking, Less Seeing | Uzun düşünce görüntüye dikkati azaltıyor |
| Efficiency Steering (2025) | İç bir yönle model daha kısa düşündürülebilir |
| ThermEval (2026) | VLM'ler termal görüntüde belirgin şekilde zayıf |
| WeightWatcher | Veri olmadan, ağırlıklardan katman kalitesi ölçülür |

**Eksik:** termal görüntüde VLM'in düşünmesinin içine bakan bir çalışma bulamadık.

### 6. Dört soru, dört araç
1. **Ne zaman karar veriyor?** — logit lens + doğrusal probe
2. **Nereye bakıyor?** — dikkat payı ölçümü
3. **Neden öyle karar verdi?** — drone'u silip tekrar sormak (aktivasyon yamalama)
4. **Düşünmeyi değiştirebilir miyiz?** — iç yönlendirme (steering)

### 7. Deney düzeneği
Termal video kareleri → drone'lu / drone'suz kırpmalar → Qwen3-VL (2B) düşünür → düşünce 0/32/64/128/256/512 tokenda kesilir → "DECISION:" → EVET / HAYIR

**B\*** = doğru cevaba ulaşıp bir daha bozmadığı en kısa düşünme. Her bütçede ayrıca kararın oluştuğu kat ve görüntüye giden dikkat ölçülür.

### 7a. Veri seti: Anti-UAV300
318 video (termal + renkli) · bölme 160 / 67 / 91 · 292.907 etiketli drone kutusu · ortanca drone ≈37 px (640×512 karede) · drone karelerin %98,6'sında görünüyor.

### 7a'. Veriden örnekler
![Termal ve renkli örnek](figures/02_termal_rgb_ornekler.png)
![Kırpmalar](figures/03_kirpmalar.png)

### 7b. İlk deneme: 4 termal görüntü
- 4/4 yanlış: drone var ama model her bütçede "drone değil" diyor.
- Düşündükçe kötüleşiyor: YES−NO ortalaması −3,8 (B=0) → −6,4 (B=128).
- Karar 19–22. katlarda oluşuyor; düşüncede "ortada parlak bir nokta" diyor ama drone demiyor; dikkatin %3–8'i görüntüde.
- n = 4: genel sonuç değil. Ayrıntı: [sonuclar.md](sonuclar.md)

### 7c. Düşündükçe görüntüden kopuyor
![Görüntüye giden dikkat](figures/06_dikkat.png)
- 20–60. tokenlar: dikkatin %10–13'ü görüntüde; 70. tokendan sonra %2–4.

### 8. Düşünmeyi değiştirmek: üç düğme
- **Fren** (durma yönü): karar belli olunca düşünmeyi bitirmeye iten iç yön.
- **Gözlük** (görsel dikkat güçlendirme): düşünürken görüntüye daha çok bakmak.
- **Tercüman** (termal → renkli kaydırma): termal temsili, modelin iyi tanıdığı renkli fotoğraf temsiline yaklaştırmak.
- Yeniden eğitim yok: model çalışırken içine küçük dokunuşlar.

### 9. Ağırlıklara bakmak: WeightWatcher
- Her katmanın ağırlık matrisinin özdeğer dağılımından α üssü; α ≈ 2–6 iyi eğitilmiş, büyük α az eğitilmiş. Veri gerekmez. (Rastgele matris teorisi)
- Plan: katmanları tara → zayıf katmanlar kararın oluştuğu katlarla örtüşüyor mu? → yalnızca o katmanlarda küçük termal veriyle ince ayar (LoRA) → önce/sonra karşılaştırma.

### 9a. İlk ağırlık analizi
- Ortalama α: katman 0–16 → 5,2 · katman 17–23 → 7,0 · katman 24–27 → 5,5
- 17–23. katlar iyi eğitilmiş bandın (2–6) üstünde; ilk denemede karar 19–22. katlarda oluşmuştu. Örtüşme ilginç ama henüz ipucu düzeyinde.

![WeightWatcher α](figures/07_weightwatcher_alpha.png)

### 10. Uygulanırsa ne kazanırız?
- **Daha hızlı, daha ucuz:** daha az token, küçük saha cihazlarında çalışabilir.
- **Daha güvenilir:** model emin olduğunu içeriden belli eder; emin değilse insana sorar.
- **Açıklanabilir:** kararın görüntüdeki hangi bölgeye dayandığı gösterilebilir.
- **Başka alanlara taşınır:** arama-kurtarma, termal tıbbi görüntü, endüstriyel denetim.

### 11. Yol haritası
- **1. aşama:** kod altyapısı (tamam), Kaggle'da veri ve ilk testler, AS1–AS2 ölçümleri.
- **2. aşama:** AS3–AS4, müdahaleler, termal–renkli karşılaştırma, WeightWatcher + hedefli ince ayar, büyük deneyler (İTÜ UHeM), makale.

### 12. Özetle
> Modele sadece ne dediğini değil, **içinde ne olduğunu** soruyoruz.
