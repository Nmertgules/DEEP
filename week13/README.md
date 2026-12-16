# 13. Hafta · Öznitelik vektörleri

**Nasır Mert Güleş · Bireysel çalışma**

10. haftadaki [Tsukuba stereo verisi](../week10/assets/) ile çalıştım. Col3 görüntüsünde düzenli aralıklarla `48 × 48` piksel ROI seçtim. Her bölgenin Col1’deki gerçek eşini, geçerli fark değerlerinin medyanıyla yatay kaydırarak buldum. Her sorgu, 48 aday bölgenin tamamıyla karşılaştırıldı. Fark haritası adayların doğru eşini belirlemek için kullanıldı. [ROI çiftleri](results/01_roi_ciftleri.png)

## Görevler

| Görev | İşlem |
| --- | --- |
| 1. Renk histogramı | RGB kanallarını birlikte `4 × 4 × 4`, HSV kanallarını `8 × 3 × 3` kutuya ayırdım. Her vektörü toplamı 1 olacak şekilde normalize ettim ve çubukları kutularının merkez rengiyle çizdim. |
| 2. LBP, HOG ve diğer öznitelikler | Sekiz komşulu yönlü uniform LBP `59`, `64 × 64` ROI’den çıkarılan 9 yönlü HOG `1764` boyutlu. Ortalama, standart sapma ve üçüncü renk momenti, beş GLCM ölçüsü ve iki kenar ölçüsü `16` değer daha veriyor. `72 + 59 + 1764 + 16 = 1911` boyutlu birleşik vektör oluşuyor. [Öznitelik grafikleri](results/02_oznitelik_vektorleri.png) |
| 3. Yakınlık | Öklid, kosinüs, kesişim, ki-kare ve Bhattacharyya ile adayları sıraladım. Birleşik ölçü renk için histogram kesişimi, LBP için `1 − Bhattacharyya`, HOG için kosinüs ve diğer öznitelikler için ölçeklenmiş Öklid’den gelen benzerliği ağırlıklandırıyor. [Benzerlik matrisi ve dayanıklılık](results/03_eslesme_ve_dayaniklilik.png) |

HOG’da gradyan oyları komşu iki yön kutusuna bölünüyor, kayan `2 × 2` hücrelik bloklara L2-Hys normalizasyonu uygulanıyor. GLCM dört yönde hesaplanıp ortalanıyor. Renk, LBP, HOG ve karşılaştırma hesapları NumPy ile yazıldı. Pillow görüntü okuma ve yeniden boyutlandırmada, Matplotlib çizimlerde kullanıldı.

## 48 aday arasından doğru eşleşme

| Deney | HOG | Eşit ağırlıklı ölçü | HOG üç kat ağırlıklı |
| --- | ---: | ---: | ---: |
| Normal | 48/48 | 48/48 | 48/48 |
| Parlaklık %30 artış | 48/48 | 46/48 | 48/48 |
| Parlaklık %30 azalış | 48/48 | 48/48 | 48/48 |
| Gauss gürültüsü | 45/48 | 44/48 | 46/48 |
| Karanlık ve gürültü | 43/48 | 33/48 | 41/48 |
| ROI 90° dönmüş | 0/48 | 42/48 | 34/48 |

HOG ağırlığı arttığında gürültülü denemede doğru eş sayısı yükseldi. 90° dönüşte HSV histogramı tek başına `47/48` eşleşme verdi. HOG yönleri döndüğü için aynı ağırlık seçimi o deneyde doğruluğu düşürdü. Sonuçlar tek Tsukuba çiftine ve seçilen adaylara ait. [Tüm ölçümler](results/sonuclar.json) · [Kaydedilen vektörler](results/roi_vektorleri.npz)

## Çalıştırma

```shell
python -m pip install -r week13/requirements.txt
python week13/week13.py
```

Alternatif olarak [notebook’u](week13.ipynb) aç. Betik varsayılan olarak `week10/assets/` klasörünü okur. `--assets` aynı üç Tsukuba dosyasının bulunduğu başka bir klasörü seçer.
