# Hata analizi

RBF SVM, 147 test resminden 10’unu yanlış sınıflandırdı. Aşağıdaki beş örnek aynı modelin tahminleridir. Olası nedenler resimde görülen renk, doku ve kenarlara dayanıyor.

![RBF SVM ile yanlış sınıflandırılan beş test resmi](yanlis_siniflandirmalar.jpg)

| Görüntü | Gerçek → Tahmin | Olası neden |
| --- | --- | --- |
| `watch/image_0069.jpg` | Saat → Kelebek | Açık renk kadran sarı zeminden zor ayrılıyor. Eğik ve parlak metal kayış, kadran çizgilerinden daha belirgin kenarlar oluşturuyor. |
| `butterfly/image_0044.jpg` | Kelebek → Saat | Dokuma üzerindeki kelebek deseni çok sayıda düzenli ve parlak motif içeriyor. Dikdörtgen dokuma kenarı da tüm resimden çıkarılan şekil vektörüne giriyor. |
| `bonsai/image_0083.jpg` | Bonsai → Kelebek | Çok sayıda yaprak kümesi ve pencere çizgisi güçlü kenarlar oluşturuyor. Ağacın gövdesi yaprakların altında daha küçük bir alan kaplıyor. |
| `butterfly/image_0020.jpg` | Kelebek → Saat | Koyu oval çerçeve ve mavi kanatlardaki merkezden yayılan parlak çizgiler, kadran benzeri bir yön dağılımı oluşturabiliyor. |
| `watch/image_0100.jpg` | Saat → Uçak | Dikdörtgen kadrana göre metal bilezik çok geniş. Ortadan iki yana uzanan yatay silüet, modelin daha baskın gördüğü bir şekil olabiliyor. |
