# Week 14

**Nesne sınıflandırma · Nasır Mert Güleş**

Caltech-101 arşivinden `airplanes`, `Motorbikes`, `watch`, `bonsai` ve `butterfly` sınıfları kullanıldı. Çalıştırılmış notebook, kaynak kod ve ölçüm çıktıları aşağıda. [CaltechDATA](https://data.caltech.edu/records/mzrjq-6wc02) · [Notebook](week14.ipynb)

## Beş görev

| Görev | Yapılan çalışma |
| --- | --- |
| 1. Eğitim ve test ayrımı | Seed `14` ile sınıf başına en fazla 100 resim seçtim ve her sınıfı yaklaşık %70/%30 ayırdım. İlk dört sınıfta 70 eğitim ve 30 test, kelebekte 64 eğitim ve 27 test var. Toplam **344 eğitim ve 147 test** resmi. Aynı dosya ya da aynı resim baytları iki kümede birlikte bulunmadı. [Dosya listesi](results/bolunme.csv) |
| 2. Öznitelik matrisi | Resmi `128 × 128` boyutuna getirip [Week 13 fonksiyonlarıyla](../week13/features_week13.py) HSV histogramı (72), LBP (59) ve HOG (1764) çıkardım. HOG kendi içinde `64 × 64` çalışma boyutunu kullanıyor. Grupları ayrı L2 normalize edip birleştirdim. `X_train` ve `X_test` sırasıyla `(344, 1895)` ve `(147, 1895)` boyutunda `float32/CV_32F`. Etiketler tek sütunlu `int32/CV_32S`. |
| 3. k-NN | Week 13’teki renk histogramı kesişimi, LBP için Bhattacharyya tabanlı benzerlik ve HOG için kosinüs eşit ağırlıkla birleştirildi. Histogram blokları k-NN skoru öncesinde yeniden L1 ölçeğine alındı. `1 − benzerlik` uzaklığıyla komşuları sıraladım. Oy eşitliğini en yakın komşu çözüyor. Aynı bölünmede `k=1, 3, 5` için OpenCV KNearest ile karşılaştırdım. |
| 4. SVM ve RTrees | Doğrusal ve RBF SVM parametrelerini yalnız eğitim verisinde beş katlı `trainAuto` ile seçtim. Ayrıca OpenCV RTrees eğittim. Her model sıkıştırılmış XML olarak kaydedildi ve test tahmini dosyadan yüklenen modelle alındı. |
| 5. Değerlendirme | Dokuz model/ayar için doğruluk ve karışıklık matrisi çıktı. Dört öznitelik kombinasyonunun modelleri aynı eğitim kümesiyle ayrı ayrı eğitildi. Sonraki tabloda tam vektörle en yüksek doğruluğu alan modelin dört sonucu var. Beş yanlış tahminin olası nedenleri görsellerle açıklandı. [Karışıklık matrisleri](results/karisiklik_matrisleri.png) · [Hata analizi](results/hata_analizi.md) |

## Test sonuçları

| Model | Doğru / toplam | Doğruluk |
| --- | ---: | ---: |
| Kendi k-NN, k=1 | 122/147 | %82,99 |
| Kendi k-NN, k=3 | 128/147 | %87,07 |
| Kendi k-NN, k=5 | 124/147 | %84,35 |
| OpenCV k-NN, k=1 | 113/147 | %76,87 |
| OpenCV k-NN, k=3 | 111/147 | %75,51 |
| OpenCV k-NN, k=5 | 105/147 | %71,43 |
| SVM doğrusal | 136/147 | %92,52 |
| **SVM RBF** | **137/147** | **%93,20** |
| RTrees | 129/147 | %87,76 |

| SVM RBF’ye verilen öznitelik | Boyut | Doğruluk |
| --- | ---: | ---: |
| Yalnız renk | 72 | %57,82 |
| Yalnız LBP | 59 | %68,71 |
| Yalnız HOG | 1764 | %92,52 |
| Hepsi | 1895 | %93,20 |

HOG tek başına 136 doğru tahmin verdi. Renk ve LBP eklenince bir doğru tahmin daha geldi. RBF SVM, 30 motosiklet görüntüsünün tamamını doğru tanıdı ve testteki 27 kelebeğin 4’ünü saat olarak sınıflandırdı. [Ölçüm dosyası](results/sonuclar.json) · [Resim bazında tahminler](results/tahminler.csv)

## Çalıştırma

Python 3.11 ve üzeri gerekir. Kayıtlı sonuçlar OpenCV 4.14.0 ile alındı.

```shell
python -m pip install -r week14/requirements.txt
python week14/week14.py --data week14/caltech-101.zip
```

`--data` bir arşivi veya sınıf klasörlerinin bulunduğu dizini alır. Bu seçenek verilmezse resmî arşiv `week14/run/` içinde aranır ve gerektiğinde CaltechDATA’dan indirilir. Notebook da aynı betiği çalıştırır. Yeni sonuçlar, eğitim ve test matrisleri ile model dosyaları `week14/run/` altında üretilir. [Colab](https://colab.research.google.com/github/Nmertgules/DEEP/blob/week14/week14/week14.ipynb)

Kaydedilmiş tam vektör modelleri OpenCV’nin `SVM_load` ve `RTrees_load` işlevleriyle doğrudan yüklenebilir. [Doğrusal SVM](results/models/SVM_LINEAR.xml.gz) · [RBF SVM](results/models/SVM_RBF.xml.gz) · [RTrees](results/models/RTREES.xml.gz) · [Test matrisi ve etiketler](results/test_ozellikleri.npz)
