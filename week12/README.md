# 12. Hafta · Şablon eşleştirme

**Nasır Mert Güleş · Bireysel çalışma**

Fikstürde tek ve çoklu parça bulma, cep durumu sınıflandırma, NumPy ile SSD/NCC ve konveyör videosunda çizgi geçişi sayımı. [Notebook](week12.ipynb) · [Python giriş noktası](week12.py)

## Çalıştırma

```shell
python -m pip install -r week12/requirements.txt
python week12/week12.py --data template_matching_veri_seti.zip --out week12/results/ders
```

`--data` ZIP arşivini veya arşivin açıldığı klasörü kabul eder. Ders verisinde iki fikstür, iki video, iki şablon, cep ve geçiş cevapları ile kare etiketleri beklenir. `--demo` seçeneği aynı dosya şemasında iki fikstür ve iki kısa video üretir. `--threshold` ile video eşiği değiştirilebilir. Varsayılan eşik ders verisinde `0,80`, demoda `0,76`.

```shell
python week12/week12.py --demo --out week12/results/demo
```

Tablodaki ölçümler **bağımsız üretilen sentetik demoya** ait. Ders arşivi ile elde edilen sonuçlar ayrı klasöre yazılır.

## Görevler

| Görev | Uygulama ve çıktı |
| --- | --- |
| 1. Altı OpenCV yöntemi | Her yöntemin skor haritasını göster. `SQDIFF` çeşitleri için minimum, `CCORR` ve `CCOEFF` çeşitleri için maksimum konumu işaretle. [Altı harita](results/demo/01_alti_skor_haritasi.png) |
| 2. Fikstür cepleri | Eşik ve NMS ile tek kutu bırak. Tespit merkezlerinden `4 × 6` düzenini çıkar. Boşluk için cep ve plaka parlaklığını karşılaştır. Eğiklik için döndürülmüş şablonla en iyi açıyı ara. Sonuçları dört sınıfta ver ve 24 gerçek etiketle karşılaştır. [Cep sınıfları](results/demo/02_cep_siniflari.png) |
| 3. NumPy ile SSD ve NCC | Doğrudan kayan pencere ve FFT ile skor üret. Hata ve süreyi OpenCV ile karşılaştır. FFT sürümünde pencere toplamları integral görüntüden alınır. NCC, yerel ortalamayı ve ölçeği giderdiği için eğimli ışıkta daha çok gerçek eşleşme buldu. [Dayanıklılık](results/demo/03_ssd_ncc.png) |
| 4. Konveyörde sayım | Her karede şablon + NMS çalıştır. Tespitleri öngörülen konuma göre bire bir ilişkilendir. Merkez `x=480` çizgisini soldan sağa geçtiğinde her izi bir kez say. Geçişleri cevap dosyasıyla ±2 kare içinde eşleştir. [Kolay video](results/demo/04_sayim_kolay.mp4) · [Zor video](results/demo/04_sayim_zor.mp4) |
| 5. Eşik ve şablon analizi | Zor videoyu `0,50–0,90` aralığında karşılaştır. Nesne türüne göre skorları, tam fikstür şablonunu ve merkezden kırpılmış iki boyutu incele. [Grafikler](results/demo/05_esik_ve_sablon.png) · [Tam eşik tabloları](results/demo/sonuclar.json) |

## Sentetik demo sonuçları

| Deneme | Sonuç |
| --- | --- |
| Fikstür A, eşik `0,80` | `24/24` uyum |
| Fikstür B, `0,60` veya `0,80` | `23/24` uyum. 6° eğik parça düz göründü. |
| Fikstür B, `0,80` ve açı doğrulama | `24/24` uyum |
| Temiz A, en güçlü 20 tepe | SSD `20/20`, NCC `20/20` |
| A ve eğimli ışık, en güçlü 20 tepe | SSD `16/20`, NCC `20/20` |
| Kolay ve zor konveyör, eşik `0,76` | Sırasıyla `8/8` ve `7/7` doğru geçiş |

Zor demoda `0,50` eşiği altı yabancı nesneyi de saydı. Bant şablonuyla `0,74–0,79` arasında yanlış ve kaçan geçiş çıkmadı. `0,90` eşiğinde iki hedef kaçtı. Aynı videoda tam fikstür şablonu `0,80` eşiğinde yedi hedefin tamamını kaçırdı. Merkezden kırpılan `56 × 56` şablonun hatasız aralığı `0,61–0,68`, `44 × 44` şablonun aralığı `0,61–0,75` oldu. Temiz plakada özdeş parçalar aynı en iyi skora çok yakın çıkabildiği için konum eşitliği ile skor farkı ayrı ayrı kaydedildi. [Ölçüm dosyası](results/demo/sonuclar.json)
