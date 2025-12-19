# NewsMatch — Haber Metinleri Benzerlik Bulucu

Bu projede 10 farklı haber metni, anlamsal vektörlere (embedding)
dönüştürülmüş ve cosine similarity yöntemi kullanılarak
birbirine en yakın haber çiftleri belirlenmiştir.

## Projenin Amacı
Haber metinlerini sayısal vektör temsillerine dönüştürerek,
anlamsal olarak birbirine en yakın olan haber çiftlerini tespit etmek.

## Kullanılan platformlar
- Python
- sentence-transformers (all-MiniLM-L6-v2)
- scikit-learn
- numpy

## Çalışma Mantığı
1. Haber metinleri `data/news.txt` dosyasından okundu.
2. Her haber metni embedding modeli ile vektöre dönüştürüldü.
3. Tüm haber çiftleri arasında cosine similarity hesaplandı.
4. En yüksek benzerlik skoruna sahip haber çiftleri ekrana yazdırıldı.

##Çıktı
En benzer haber çiftleri:

Haber 5 ↔ Haber 6 | Benzerlik: 0.529
Haber 1 ↔ Haber 3 | Benzerlik: 0.302
Haber 5 ↔ Haber 7 | Benzerlik: 0.262

