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

**Önemli:** Metinler bitmiş oyunu anlatır: 12 parkur, yedi oynama biçimi, dört bisiklet ve garaj. Bunlardan biri ilk sürümde yoksa o satırı metinden sil. Mağazalar, oyunda olmayan şeyi anlatan metni reddeder.

## Hangi resim nereye, kaç tane

Oyun telefonu dik tutarak oynandığı için bütün ekran görüntüleri dikeydir.

### Google Play

| Görsel | Boyut (piksel) | Kaç tane | Hazır dosya | Play Console'da yeri |
|---|---|---|---|---|
| Simge | 512 × 512, PNG, en çok 1 MB | 1 | `gorseller/google-play/simge-512.png` | Uygulama simgesi |
| Tanıtım görseli | 1024 × 500, saydamlık yok | 1 | `gorseller/google-play/tanitim-1024x500.png` | Öne çıkan grafik |
| Telefon | 1080 × 1920 | En az 3, en çok 8 | `gorseller/google-play/telefon/` | Telefon ekran görüntüleri |
| 7 inç tablet | 1080 × 1920 | En az 4, en çok 8 | `gorseller/google-play/tablet-7/` | 7 inç tablet |
| 10 inç tablet | 1440 × 2560 | En az 4, en çok 8 | `gorseller/google-play/tablet-10/` | 10 inç tablet |

Yayın için telefonda 2 görüntü yeter. Google oyunlara en az 3 görüntü öneriyor (dikeyde 9:16, en az 1080 × 1920); tablet görüntüleri de öneridir.

### App Store

| Görsel | Boyut (piksel) | Kaç tane | Hazır dosya | App Store Connect'te yeri |
|---|---|---|---|---|
| iPhone, büyük (6,9 inç) | 1320 × 2868 | 1-10, önerilen 5-6 | `gorseller/app-store/iphone-6.9/` | iPhone, large display |
| iPhone, orta (6,3 inç) | 1206 × 2622 | 1-10, **zorunlu** | `gorseller/app-store/iphone-6.3/` | iPhone, medium display |
| iPad 13 inç | 2064 × 2752 | 1-10, iPad destekleniyorsa **zorunlu** | `gorseller/app-store/ipad-13/` | iPad 13" display |
| iPhone Duo, dış ekran | 1398 × 2034 | Nisan 2027'den sonra | `gorseller/app-store/iphone-duo-dis/` | iPhone Duo |
| iPhone Duo, iç ekran | 2007 × 2853 | Nisan 2027'den sonra | `gorseller/app-store/iphone-duo-ic/` | iPhone Duo |

App Store simgesi buradan yüklenmez, uygulama paketinin içinden gelir. App Store resimlerinde saydamlık olamaz; hazır dosyalarda yoktur.

## Resimleri hazırlama

İki komut yeter. Birincisi oyunu açar, her haritada en iyi anlarda durur ve `store/raw/` içine ham resimleri çeker; ikincisi bütün boyları üretir ve her dosyayı geri okuyup denetler.

```
node tools/mobile/raw.mjs
node tools/mobile/screens.mjs
```

- `01.png`, `02.png` … mağazadaki sıradır. `01@iphone.png` ve `01@ipad.png` aynı anın o ekran oranıyla çekilmiş hâlidir; böylece hiçbir resim kesilmez.
- Başka bir an istersen `tools/mobile/raw.mjs` içindeki listeyi değiştir: harita, metre, sürücü.
- Tanıtım görseli `store/raw/feature.png`, simge `store/raw/icon.png`. Simgeyi `node tools/mobile/icon.mjs` oyunun kendi modelinden yapar.
- Nisan 2027'den sonra ikinci komuta `--duo` ekle. ImageMagick gerekir.

## Resimlerde uyulacaklar

- Oyunun gerçek görüntüsü olsun, yalnız kapak resmi olmasın (Apple 2.3.3).
- "Ücretsiz", "en iyi", "1 numara", fiyat, ödül, mağaza adı ya da logosu yazma.
- App Store resimlerinde başka telefon markası ya da mağaza görünmesin.
- İlk sürümde olmayan haritanın resmini koyma.
- Tanıtım görseli yapay zekâ ile üretildiyse Google sorduğunda bunu işaretle.
