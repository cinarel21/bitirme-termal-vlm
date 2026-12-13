# Taslak rapor (FIZ4901E · teslim: 11 Ocak 2027)

> Çalışma metni. Köşeli parantezli `[...]` yerler deney sonuçlarıyla doldurulacak. Sonuç bölümüne yalnızca koşulan deneylerin sayıları girer.

**Başlık:** Termal Görüntülerde Görsel Dil Modellerinin Düşünme Sürecinin Mekanistik Analizi ve İyileştirilmesi: Drone Tespiti Uygulaması

**Öğrenci:** Elif Beyza Çınar · **Danışman:** Prof. Dr. Emre Onur Kahya

---

## Özet (taslak)

Düşünen (reasoning) görsel dil modelleri (VLM) bir görüntü hakkında karar vermeden önce uzun bir ara akıl yürütme metni üretir. Bu süreç hesaplama maliyetini artırır ve literatürde düşünce uzadıkça modelin görsel kanıttan uzaklaştığı gösterilmiştir. Termal (kızılötesi) görüntülerde ise VLM'lerin başarımı renkli görüntülere göre belirgin şekilde düşüktür. Bu çalışmada açık ağırlıklı Qwen3-VL-2B-Thinking modelinin termal görüntülerde drone olup olmadığına karar verirken iç temsillerinde neler olduğu mekanistik yorumlanabilirlik araçlarıyla incelenmektedir: kararın düşüncenin hangi anında ve hangi katmanda oluştuğu (logit lens, doğrusal probe), düşünme boyunca dikkatin görüntüye ve drone bölgesine ne kadar yöneldiği (dikkat payı) ve kararın gerçekten termal kanıta dayanıp dayanmadığı (aktivasyon yamalama). Bitirme 1 kapsamında ölçüm altyapısı kurulmuş ve ilk iki soru için deneyler başlatılmıştır. Bitirme 2'de bu bulgular, modeli yeniden eğitmeden düşünme sürecine müdahale ederek daha kısa ve görsel kanıta daha bağlı akıl yürütme elde etmek için kullanılacaktır.

## 1. Giriş

### 1.1 Motivasyon
- Büyük dil modelleri ve VLM'ler, "düşünme" (chain-of-thought) ile karmaşık sorularda daha başarılı olur; ancak her düşünce tokenı ek süre ve işlem maliyeti demektir.
- Düşünme her zaman gerekli değildir: cevap çoğu zaman düşüncenin erken bir noktasında belirlenmiştir, model buna rağmen yazmaya devam eder (aşırı düşünme).
- Görsel modellerde ek bir sorun vardır: düşünce uzadıkça dikkat görüntüden üretilen metne kayar ve halüsinasyon artar [More Thinking, Less Seeing, 2025].
- Termal görüntü, gece, sis ve duman koşullarında tek güvenilir algı kaynağıdır; savunma ve arama-kurtarma için kritiktir. Buna karşın VLM'ler termalde zayıftır [ThermEval, 2026] ve doğru cevaplarının önemli bir kısmı termal kanıta dayanmaz [Right Answer, Wrong Heat, 2026].
- Drone termal görüntüde genellikle birkaç piksellik sıcak bir lekedir. Bu, modelin gerçekten görüntüye bakıp bakmadığını sınamak için zor ve anlamlı bir test sağlar.

### 1.2 Araştırma soruları
| | Soru | Dönem |
|---|---|---|
| AS1 | Drone kararı iç temsillerde ne zaman (hangi token, hangi katman) oluşuyor? | Bitirme 1 |
| AS2 | Düşünme boyunca dikkatin görüntüye ve drone bölgesine giden payı nasıl değişiyor? | Bitirme 1 |
| AS3 | Karar termal kanıttan mı, dil önyargısından mı geliyor? | Bitirme 2 |
| AS4 | Kararın erken oluştuğunu gösteren iç sinyal gereksiz düşünmeyi kesmek için kullanılabilir mi? | Bitirme 2 |
| AS5 | Eğitimsiz müdahalelerle (durma yönü, görsel dikkat güçlendirme, termal→RGB temsil kaydırma) daha kısa ve daha doğru düşünme elde edilebilir mi? | Bitirme 2 |

### 1.3 Katkı (bildiğimiz kadarıyla)
Mekanistik yorumlanabilirlik, düşünme verimliliği ve termal VLM başarımı literatürde ayrı ayrı çalışılmıştır. Bu üçünü birleştirip termal görüntüde düşünen bir VLM'in iç işleyişini inceleyen bir çalışma taramamızda bulunamamıştır (bkz. `literatur.md`, "Boşluk").

## 2. Kuramsal arka plan

### 2.1 Görsel dil modelleri
- Görüntü kodlayıcı (ViT) görüntüyü yamalara böler; her yama bir vektöre dönüşür. Qwen3-VL'de komşu yamalar birleştirilir; bir görüntü tokenı yaklaşık 32×32 piksele karşılık gelir.
- Bu görsel tokenlar metin tokenlarıyla birlikte dil modeline (transformer kod çözücü) verilir. Dil modeli katman katman bir "artık akış" (residual stream) üzerinde çalışır; her katman bu akışa dikkat ve MLP çıktısını ekler.
- Model bir sonraki tokenı son katmandaki temsilden, çıkış (unembedding) matrisiyle kelime olasılıklarına çevirerek seçer.

### 2.2 Düşünen modeller ve bütçe
- "Thinking" modelleri cevaptan önce `<think> ... </think>` arasında akıl yürütme üretir.
- **Bütçe zorlama:** Düşünce belirli bir token sayısında kesilir ve model `DECISION:` ile karara zorlanır. Böylece aynı örnek için farklı düşünme uzunluklarındaki karar karşılaştırılabilir.
- **Kararlı yeterli bütçe (B\*):** Kararın doğru olduğu ve daha büyük hiçbir bütçede bozulmadığı en küçük bütçe. B\* dağılımı, düşüncenin ne kadarının gerçekten gerekli olduğunu gösterir.

### 2.3 Mekanistik yorumlanabilirlik araçları
- **Logit lens:** Ara katmanlardaki temsil doğrudan çıkış matrisine uygulanır; böylece "model bu katmanda olsaydı ne derdi?" okunur. Biz YES ile NO tokenlarının logit farkını katman katman izliyoruz.
- **Doğrusal probe:** Belirli bir katman ve düşünce anındaki temsilden nihai kararı tahmin eden basit bir lojistik regresyon. Yüksek başarı, bilginin o noktada temsilde doğrusal olarak bulunduğunu gösterir.
- **Dikkat payı:** Üretilen her düşünce tokenının dikkatinin ne kadarının görüntü tokenlarına, ne kadarının drone kutusuna karşılık gelen tokenlara gittiği.
- **Aktivasyon yamalama:** Drone'u silinmiş (inpaint) görüntüyle çalıştırılan modelin belirli katmanlarına temiz görüntünün aktivasyonları yerleştirilir; kararın geri gelmesi o katmanın nedensel rolünü gösterir.
- **Ağırlık spektrumu (WeightWatcher):** Her katmanın ağırlık matrisi W için WᵀW'nin özdeğer dağılımına güç yasası uydurulur; üs α, rastgele matris teorisine göre katmanın ne kadar iyi eğitildiğinin veri gerektirmeyen bir göstergesidir (α≈2–6 iyi, büyük α az eğitilmiş) [Martin & Mahoney, 2021]. Bitirme 2'de karar katmanlarıyla karşılaştırılacak.

## 3. İlgili çalışmalar
Ayrıntılı ve kaynaklı liste: `docs/literatur.md`. Rapor için özet gruplar:
1. **VLM'lerde mekanistik yorumlama:** görsel bilginin hangi katmanlarda işlendiği [Neo vd., ICLR 2025], güvenilirliğin iç devreleri [Where Reliability Lives, 2026].
2. **Düşünme ve görsel temellendirme:** uzun düşüncenin görsel dikkati azaltması [More Thinking, Less Seeing, 2025; Qwen Look Again, 2025].
3. **İç sinyal ve verimlilik:** gizli durumlardan doğruluğun okunabilmesi [Reasoning Models Know When They're Right, 2025], erken çıkış [DEER, FlashThink], yönlendirme ile kısa düşünme [Efficiency Steering, 2025; Halt Vector, 2026].
4. **Termal VLM'ler:** başarısızlık ölçümleri [ThermEval, 2026; RGB-Th-Bench, 2025], doğru cevap–yanlış kanıt sorunu [Right Answer, Wrong Heat, 2026].
5. **Küçük nesne algısı:** modelin nereye bakacağını bilip göremediği bulgusu [ViCrop, ICLR 2025].

## 4. Yöntem

### 4.1 Veri
- **Anti-UAV300** [Jiang vd., 2021]: eşlenmiş RGB ve IR videolar, kare başına `exist` ve `gt_rect` etiketleri, hazır video düzeyinde train/val/test bölmesi. MIT lisansı.
- Bölme korunur: probe'lar train'de eğitilir, eşikler val'de seçilir, test en sona saklanır.
- Veri özeti (Kaggle çıktısından doldurulacak): video sayısı `[...]`, drone boyutu medyanı `[...]` piksel, boyut sınıfları (tiny <16, small <32, medium <96, large) `[...]`.

### 4.2 Örnek üretimi
- **Pozitif:** drone kutusunun 4 katı bağlamla kare kırpma (en az 112 px), 448×448'e ölçeklenir.
- **Negatif:** aynı kareden, drone ile örtüşmeyen (IoU = 0) aynı boyutta kırpma.
- **Bozuk (yamalama için):** pozitif kırpmada drone bölgesi OpenCV TELEA inpaint ile silinir.

### 4.3 Model ve istem
- Qwen3-VL-2B-Thinking (Apache-2.0), fp16, greedy çözümleme. Karşılaştırma: Qwen3-VL-2B-Instruct.
- İki istem: serbest ("Bu görüntüde drone var mı?") ve termal ipuçlu (sıcak, kompakt, simetrik leke tarifi). İkisi de `DECISION: YES/NO` ile biter.

### 4.4 Ölçümler
1. Bütçeler {0, 32, 64, 128, 256, 512}: her birinde YES−NO logit farkı ve karar; B\* ve kararsızlık oranı.
2. Logit lens: her bütçede, işaretin bir daha değişmediği ilk katman ("karar katmanı").
3. Probe: düşünce noktaları {0, 16, 32, 64, 128, 256, 512} × katmanlar; doğruluk ve AUROC.
4. Dikkat payı: her düşünce adımında görüntü tokenlarına ve drone bölgesi tokenlarına giden dikkat; ilk 32 ve son 32 token karşılaştırması.

### 4.5 Yazılım
Tüm kod `github.com/cinarel21/bitirme-termal-vlm` adresindedir. Model gerektirmeyen bileşenler birim testleriyle doğrulanmıştır. GPU deneyleri Kaggle (T4, 16 GB) üzerinde koşulur.

## 5. Bitirme 1 bulguları
> Kaggle deneyleri tamamlandıkça doldurulacak. Burada uydurma sayı yok.

- 5.1 Veri seti özeti ve örnek görüntüler: `[Şekil: 01_veri_ozeti, 02_termal_rgb_ornekler, 03_kirpmalar]`
- 5.2 İlk deneme (n = `[...]`): bütçeye göre karar `[Şekil: 04_butce_karar]`, karar katmanı `[Şekil: 05_logit_lens]`, görsel dikkat `[Şekil: 06_dikkat]`
- 5.3 IR val üzerinde AS1/AS2 (n = `[...]`): B\* dağılımı `[...]`, kararsızlık oranı `[...]`, probe sonuçları `[...]`

## 6. Bitirme 2 planı
- AS3: aktivasyon yamalama (tüm görüntü tokenları ve yalnız drone bölgesi).
- AS4: probe tabanlı erken durdurma; token tasarrufu ve doğruluk kaybı.
- AS5: durma yönü, görsel dikkat güçlendirme, termal→RGB temsil kaydırma; doğruluk, token, süre.
- WeightWatcher ile katman analizi ve yalnızca seçilen katmanlarda LoRA ince ayarı.
- Termal ile RGB karşılaştırması; büyük ölçekli deneyler İTÜ UHeM'de; makale.

## 7. Takvim
| Tarih | İş |
|---|---|
| Aralık 2026 | Kaggle'da veri incelemesi, ilk deneme, şekiller |
| Aralık 2026 – Ocak 2027 | IR val üzerinde AS1/AS2 (≈200 kırpma) |
| 11 Ocak 2027 | Taslak rapor |
| 18–20 Ocak 2027 | Sunum |
| 20 Ocak 2027 | Son rapor |

## Kaynaklar (taslak)
BibTeX kayıtları arXiv sayfalarından alınacak; yazar adları elle yazılmayacak. Liste: `docs/literatur.md`.
