# Oyunu telefona kurma ve mağazalara koyma

Bilgisayarına program kurman gerekmez. Paketleri GitHub derler: [Actions sayfası](https://github.com/omerexe34/proje2/actions). Mac de gerekmez.

## 1. Hemen denemek: Android telefona kur

1. Telefonunda [Actions](https://github.com/omerexe34/proje2/actions/workflows/android.yml) sayfasını aç, GitHub hesabınla gir.
2. En üstteki yeşil işaretli **Android** satırına dokun, sayfanın altındaki **dik-inis-android** dosyasını indir.
3. İnen zip dosyasını aç, içindeki `dik-inis-deneme.apk` dosyasına dokun. Telefon "bilinmeyen uygulama" diye sorarsa bu kaynağa izin ver.

Bu paket yalnız denemek içindir, mağazaya yüklenmez. iPhone'a mağaza dışından kurulmaz; iPhone'da deneme 3. bölümdeki TestFlight ile olur.

## 2. Google Play

**Bir kez yapılacaklar**

1. [play.google.com/console](https://play.google.com/console) adresinde hesap aç. Kayıt bir kez 25 dolar.
2. Uygulama kimliğini seç. Şu an `com.dikinis.oyun`; `mobile/app.json` içindeki `id` satırıdır. İlk yüklemeden sonra değişmez.
3. İmza anahtarını oluştur. Java kurulu bir bilgisayarda:

   ```
   keytool -genkeypair -v -keystore dik-inis.jks -alias dikinis -keyalg RSA -keysize 4096 -validity 10000
   ```

   Sorduğu parolayı ve `dik-inis.jks` dosyasını iki ayrı yerde sakla. **Bu dosyayı depoya koyma, kimseye gönderme.** Depo herkese açık.
4. Anahtarı GitHub'a gizli olarak ver: depo → Settings → Secrets and variables → Actions → New repository secret. Dört tane:

   | Ad | Değer |
   |---|---|
   | `DIK_KEYSTORE_BASE64` | `base64 -w0 dik-inis.jks` komutunun çıktısı (Mac'te `base64 -i dik-inis.jks`) |
   | `DIK_KEYSTORE_PASSWORD` | anahtar dosyasının parolası |
   | `DIK_KEY_ALIAS` | `dikinis` |
   | `DIK_KEY_PASSWORD` | anahtarın parolası (ayrı sormadıysa aynısı) |

**Her sürümde**

1. `mobile/app.json` içindeki `version` satırını büyüt (`1.0.0` → `1.0.1`). Yapı numarası kendiliğinden artar.
2. Actions → Android → **Run workflow**. Bitince `dik-inis-play.aab` dosyasını indir.
3. Play Console → uygulaman → Test → Kapalı test → Yeni sürüm → `.aab` dosyasını yükle.
4. Mağaza sayfasını [store/README.md](../../store/README.md) içindeki tabloya göre, formları [FORMLAR.md](FORMLAR.md) içindeki yanıtlarla doldur.

**12 kişi şartı:** yeni açılan kişisel hesapta oyunu en az 12 kişinin 14 gün kesintisiz denemesi gerekir. Önce kapalı teste yükle, bu kişilerin e-postalarını ekle, 14 gün sonra "üretime erişim" iste. Bu kişileri erken bul.

## 3. App Store

**Bir kez yapılacaklar**

1. [Apple Developer Program](https://developer.apple.com/programs/) üyeliği al. Her yıl 99 dolar.
2. [App Store Connect](https://appstoreconnect.apple.com) → Apps → + → New App. Kimlik listede yoksa önce [Identifiers](https://developer.apple.com/account/resources/identifiers/list) sayfasında `mobile/app.json` içindekiyle aynısını oluştur.
3. App Store Connect → Users and Access → Integrations → App Store Connect API → yeni anahtar, yetki **Admin**. `.p8` dosyasını indir; yalnız bir kez indirilebilir.
4. GitHub'da dört gizli değer daha:

   | Ad | Değer |
   |---|---|
   | `APPLE_TEAM_ID` | Apple hesabındaki on harflik ekip numarası (Membership details) |
   | `ASC_KEY_ID` | anahtarın yanındaki Key ID |
   | `ASC_ISSUER_ID` | aynı sayfanın üstündeki Issuer ID |
   | `ASC_KEY_P8` | `.p8` dosyasının bütün metni |

5. Uygulama oluşunca Apple'ın verdiği sayıyı (App Information → Apple ID) `mobile/app.json` içindeki `appleId` alanına yaz. Oyundaki "Değerlendir" düğmesi bununla çalışır.

**Her sürümde**

1. Actions → iOS → **Run workflow** → "Sign and send" kutusunu işaretle.
2. Paket biraz sonra App Store Connect → TestFlight altında görünür. iPhone'una TestFlight uygulamasını kurup dene.
3. App Store sekmesinde metinleri ve resimleri koy, paketi seç, **Submit for Review**.

## 4. Gizlilik sayfası

İki mağaza da internette duran bir gizlilik sayfası ister. Hazır sayfa: `store/privacy/index.html`.

1. İçindeki `[GELİŞTİRİCİ ADI]` ve `[E-POSTA]` yerlerini doldur. Bu adres herkese görünür; ayrı bir adres kullan.
2. Sayfayı internete koy. En kolayı GitHub Pages: depo → Settings → Pages → Deploy from a branch. Adres `https://omerexe34.github.io/proje2/store/privacy/` olur.
3. Bu adresi iki mağazadaki gizlilik kutusuna yaz.

## 5. Göndermeden önce

```
node store/kontrol.mjs --yayin
```

hatasız bitmeli. Uçak modunda, bir eski ve bir yeni telefonda her haritayı bir kez sür; arama gelince ve kulaklık çıkınca oyunun durduğuna bak.

Bisikletleri gerçek parayla satmak istersen: [SATIS.md](SATIS.md). Kuralların kaynakları ve yaklaşan tarihler: [KURALLAR.md](KURALLAR.md).
