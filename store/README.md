# Mağaza klasörü

Mağazalara girilecek her şey burada: metinler, gizlilik sayfası ve görseller. Adım adım yayın rehberi: [docs/mobil/YAYINLAMA.md](../docs/mobil/YAYINLAMA.md). Form yanıtları: [docs/mobil/FORMLAR.md](../docs/mobil/FORMLAR.md).

| Klasör | İçinde ne var |
|---|---|
| `google-play/tr-TR`, `google-play/en-US` | Google Play metinleri |
| `app-store/tr`, `app-store/en-US` | App Store metinleri |
| `privacy/index.html` | Gizlilik politikası ve destek sayfası (Türkçe ve İngilizce) |
| `raw/` | Oyundan alınmış ham resimler. Buraya elle konur. |
| `gorseller/` | Mağazaya yüklenecek hazır resimler. Komut üretir, elle değiştirme. |

## Metinler hangi kutuya gider

| Dosya | Google Play Console |
|---|---|
| `title.txt` | Uygulama adı |
| `short_description.txt` | Kısa açıklama |
| `full_description.txt` | Tam açıklama |
| `release_notes.txt` | Sürüm notları (sürüm yükleme ekranında) |

| Dosya | App Store Connect |
|---|---|
| `name.txt` | Name |
| `subtitle.txt` | Subtitle |
| `keywords.txt` | Keywords |
| `promotional_text.txt` | Promotional Text |
| `description.txt` | Description |
| `whats_new.txt` | What's New in This Version. İlk sürümde bu kutu görünmeyebilir, o zaman atla. |
| `en-US/review_notes.txt` | App Review Information → Notes. Tek kutudur, İngilizce olanı yapıştır. |

Metinleri denetle:

```
node store/kontrol.mjs
```

Komut uzunlukları, yasak sözleri, boş kalan `[E-POSTA]` gibi yerleri ve metinde sözü geçen haritaların oyunda gerçekten açık olup olmadığını yazar. Yüklemeden hemen önce `node store/kontrol.mjs --yayin` hatasız bitmeli.

**Önemli:** Metinler bitmiş oyunu anlatır: beş harita, sonsuz mod ve garaj. Bunlardan biri ilk sürümde yoksa o satırı metinden sil. Mağazalar, oyunda olmayan şeyi anlatan metni reddeder.

## Hangi resim nereye, kaç tane

Oyun yatay oynandığı için bütün ekran görüntüleri yataydır.

### Google Play

| Görsel | Boyut (piksel) | Kaç tane | Hazır dosya | Play Console'da yeri |
|---|---|---|---|---|
| Simge | 512 × 512, PNG, en çok 1 MB | 1 | `gorseller/google-play/simge-512.png` | Uygulama simgesi |
| Tanıtım görseli | 1024 × 500, saydamlık yok | 1 | `gorseller/google-play/tanitim-1024x500.png` | Öne çıkan grafik |
| Telefon | 1920 × 1080 | En az 3, en çok 8 | `gorseller/google-play/telefon/` | Telefon ekran görüntüleri |
| 7 inç tablet | 1920 × 1080 | En az 4, en çok 8 | `gorseller/google-play/tablet-7/` | 7 inç tablet |
| 10 inç tablet | 2560 × 1440 | En az 4, en çok 8 | `gorseller/google-play/tablet-10/` | 10 inç tablet |

Yayın için telefonda 2 görüntü yeter. Google oyunlara en az 3 yatay görüntü öneriyor; tablet görüntüleri de öneridir.

### App Store

| Görsel | Boyut (piksel) | Kaç tane | Hazır dosya | App Store Connect'te yeri |
|---|---|---|---|---|
| iPhone, büyük (6,9 inç) | 2868 × 1320 | 1-10, önerilen 5-6 | `gorseller/app-store/iphone-6.9/` | iPhone, large display |
| iPhone, orta (6,3 inç) | 2622 × 1206 | 1-10, **zorunlu** | `gorseller/app-store/iphone-6.3/` | iPhone, medium display |
| iPad 13 inç | 2752 × 2064 | 1-10, iPad destekleniyorsa **zorunlu** | `gorseller/app-store/ipad-13/` | iPad 13" display |
| iPhone Duo, dış ekran | 2034 × 1398 | Nisan 2027'den sonra | `gorseller/app-store/iphone-duo-dis/` | iPhone Duo |
| iPhone Duo, iç ekran | 2853 × 2007 | Nisan 2027'den sonra | `gorseller/app-store/iphone-duo-ic/` | iPhone Duo |

App Store simgesi buradan yüklenmez, uygulama paketinin içinden gelir. App Store resimlerinde saydamlık olamaz; hazır dosyalarda yoktur.

## Resimleri hazırlama

1. Oyundan 5-6 iyi an seç. İlk iki resim en önemlisidir. Öneri: çatıdan çatıya uçuş, takla, merdiven inişi, gece Galata, Uludağ ormanı, garaj.
2. Resimleri `store/raw/` içine `01.png`, `02.png` diye koy. Mağazadaki sıra budur. Oran 16:9, en iyisi 3840 × 2160.
3. Tanıtım görselini `store/raw/feature.png` diye koy. Önemli şeyler ortada olsun, yazı kenara yakın durmasın.
4. Simgeyi `store/raw/icon.png` diye koy (1024 × 1024, kare).
5. Çalıştır:

```
node tools/mobile/screens.mjs
```

Komut her boyutu üretir ve her dosyayı geri okuyup boyutunu, saydamlığını ve ağırlığını denetler. Nisan 2027'den sonra `--duo` ekle. ImageMagick gerekir.

**Kesme:** iPhone ekranı 16:9'dan daha uzundur. Resim esnetilmez, üstten ve alttan toplam %18 kesilir. iPad'de soldan ve sağdan toplam %25 kesilir. Köşelerdeki puan ve süre yazısı kesilirse üç yol var:

- En iyisi: aynı anı oyunda o ekran oranıyla çek ve `01@iphone.png` (2868 × 1320) ya da `01@ipad.png` (2752 × 2064) adıyla koy. Komut o boyutlarda bunu kullanır.
- `store/raw/ayar.json` ile kesilen yeri kaydır: `{ "01": { "focus": [0.4, 0.5] } }`. İlk sayı soldan sağa, ikinci sayı yukarıdan aşağıya, 0 ile 1 arasında.
- Resmi kesmeden sığdır: `{ "01": { "mode": "extend" } }`. Boş kalan yer resmin bulanık hâliyle dolar.

## Resimlerde uyulacaklar

- Oyunun gerçek görüntüsü olsun, yalnız kapak resmi olmasın (Apple 2.3.3).
- "Ücretsiz", "en iyi", "1 numara", fiyat, ödül, mağaza adı ya da logosu yazma.
- App Store resimlerinde başka telefon markası ya da mağaza görünmesin.
- İlk sürümde olmayan haritanın resmini koyma.
- Tanıtım görseli yapay zekâ ile üretildiyse Google sorduğunda bunu işaretle.
