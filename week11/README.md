# 11. Hafta · Görüntü öznitelikleri

**Nasır Mert Güleş · Bireysel çalışma**

`skimage.data.coins()` görüntüsü, madeni paraların kenarlarını ve birbirinden farklı yüzey dokularını aynı karede gösteriyor. Beş görüntü işlemi bu girdi üzerinde ölçüldü.

## Görevler ve sonuçlar

| Görev | Yöntem | Çıktı |
| --- | --- | --- |
| 1. Parlaklık histogramı | Pikseller `değer // 32` ile sekiz aralığa ayrıldı. Sekiz ikili maskeye `5 × 5` pencere toplamı uygulandı. En çok oy alan aralığın numarası 32 ile çarpıldı. Eşitlikte küçük aralık, kenarlarda yansıtma kullanıldı. | [Ham sonuç PNG](results/01_yerel_histogram_ham.png) · [Yerel mod görseli](results/01_yerel_histogram.png) · [3, 5 ve 9 piksel karşılaştırması](results/01_pencere_etkisi.png) |
| 2. LBP | Merkez çevresinde `R=2`, `P=16`, `uniform` kodlama. Paraların üstündeki desenler ile düz bölgeler farklı kod dağılımları oluşturuyor. | [LBP görüntüsü](results/02_lbp.png) |
| 3. HOG | `16 × 16` piksellik hücreler, `1 × 1` bloklar ve 8 yön kutusu. Bu görüntüde 3.456 elemanlı vektör çıktı. | [HOG görüntüsü](results/03_hog.png) |
| 4. SIFT | OpenCV, 655 nokta ve nokta başına 128 bileşen üretti. Çizimde dairenin boyutu ölçeği ve yarıçap çizgisi yönü gösteriyor. | [SIFT noktaları](results/04_sift.png) |
| 5. ORB | `nfeatures=500` ile 500 nokta ve nokta başına 32 baytlık ikili tanımlayıcı çıktı. | [ORB noktaları](results/05_orb.png) |

Pencere boyutu büyüdükçe küçük parlaklık geçişleri çevredeki baskın seviyeye çekildi. HOG görselinde madeni paraların dış hatları belirgin. SIFT ve ORB sayıları girişe ve OpenCV sürümüne göre değişebilir. [Ölçümler](results/sonuclar.json)

## 6. Görev · Yöntemlerin karşılaştırması

| Yöntem | Güçlü tarafı | Sınırı | Kullanım |
| --- | --- | --- | --- |
| FAST | Az sayıda parlaklık karşılaştırmasıyla hızlı köşe tespiti | Tanımlayıcı için ayrı bir yöntem gerekir | Gerçek zamanlı köşe takibi |
| BRIEF | Kompakt ikili kod ve hızlı Hamming karşılaştırması | Temel sürüm dönüşe duyarlı | Benzer yöndeki yama eşleştirmesi |
| ORB | Yönlü FAST ile döndürülmüş BRIEF’i hızlı birleştirir | Büyük ölçek değişimlerinde eşleşme zorlaşabilir | Mobil kamera takibi |
| HOG | Hücrelere göre kenar yönlerini özetler | Dönüş yön histogramını ve hücre düzenini değiştirir | Silüet ve şekil tanıma |
| SIFT | Noktanın ölçeğini ve baskın yönünü hesaba katar | Hesap ve bellek maliyeti daha yüksek | Farklı görüşlerde nokta eşleştirme |
| LBP | Yerel doku için kısa bir kod üretir | Merkeze yakın parlaklıklar gürültüyle kolayca yer değiştirebilir | Yüzey ve doku sınıflandırma |
| Renk histogramı | Renk oranlarını az sayıda değerle özetler | Renklerin konumu ve görüntünün şekli kaybolur | Renklere göre görüntü arama |

## Çalıştırma

Repo kökünden aşağıdaki komutları çalıştır veya [notebook’u](week11.ipynb) aç.

```shell
python -m pip install -r week11/requirements.txt
python week11/week11.py
```

`--image` ile kendi gri veya renkli görüntünü seçebilirsin. Renkli girdi yüklenirken gri seviyeye çevrilir. Sonuçlar varsayılan olarak `week11/results/` klasörüne yazılır.
