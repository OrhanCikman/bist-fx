# API Katmanı

FastAPI kullanılarak oluşturulan web sunucusudur. Front-end istemcileriyle (örneğin Flutter mobil/web uygulaması) iletişimi sağlayan RESTful endpoint'leri tanımlar.

Dış dünyaya açılan kapıdır.

## İçerik
- **`main.py`**: FastAPI uygulamasının (app) başlatıldığı ve rotaların uygulamaya eklendiği asıl sunucu dosyasıdır.
- **`schemas.py`**: API istekleri ve cevaplarının veri yapılarını (Pydantic modelleri) tanımlar.
- **`server.py`**: Eğitilmiş LSTM modelini hafızaya yükleyen, Yahoo Finance üzerinden canlı veriyi güncelleyen ve "tahmin" (predict) işlemini gerçekleştiren ana sınıftır.
- **`routes/`**: API endpoint'lerinin mantıksal olarak ayrılmış modülleridir.
    - `assets.py`: İzlenen enstrümanların bilgisini döner.
    - `predict.py`: Anlık ve geçmiş fiyat/yön tahminlerini döner.
    - `metrics.py`: Eğitilmiş model ve baseline'ların metriklerini döner.
    - `history.py`: Bir enstrümanın geçmiş fiyat hareketlerini döner.
    - `forecast.py`: Çoklu zaman aralıkları için (1 Ay, 3 Ay, 1 Yıl) tahmin senaryolarını döner.
    - `summary.py`: Projenin genel durumunu ve eğitim historysini döner.
