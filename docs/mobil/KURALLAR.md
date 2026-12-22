# Mağaza kuralları: Google Play ve App Store

Okuma tarihi: **22 Aralık 2026**. Kurallar değişir. Her yüklemeden önce ilgili bağlantıya yeniden bak.

**Kaynak işareti**

- İşaretsiz bağlantı: resmi sayfanın kendisi açıldı ve okundu.
- **(özet)**: sayfa bu çalışmada açılamadı, yalnız arama özeti görüldü. Google'ın yardım sitesi (support.google.com) buradan kapalıydı. Bu satırları yüklemeden önce bağlantıyı açıp bir kez doğrula.

## Kısa özet

1. **Para:** Google Play'e kayıt bir kez 25 dolar. Apple üyeliği her yıl 99 dolar.
2. **En uzun adım Google'daki deneme şartı:** yeni açılan kişisel hesapta en az 12 kişi oyunu 14 gün kesintisiz denemeli. Oyun ancak ondan sonra herkese açılabilir. Bu kişileri erken bul.
3. **Mac almak gerekmiyor.** iPhone sürümü internetteki kiralık Mac'lerde derlenebilir. Google hesabını doğrulamak için ise gerçek bir Android telefon gerekir.
4. **Gizlilik politikası sayfası iki mağazada da zorunlu**, oyun hiç veri toplamasa bile. Apple bağlantının oyunun içinde de olmasını ister.
5. **Formların çoğunda yanıt "yok":** oyun bugün internete veri göndermiyor, içinde reklam ve satın alma yok (22 Aralık 2026'da kaynak kodunda arandı). Bunlardan biri eklenirse aşağıdaki yanıtlar değişir.
6. **Yeni bir kural geliyor:** Google 15 Şubat 2027'den sonra fazla bellek kullanan oyunları mağazada geri plana atabilir.

## Uygulama kimliği: `com.dikinis.oyun`

Bu, mağazaların oyunu tanıdığı addır; oyunun görünen adı değildir. Şu anki değer geçicidir ve **ilk yüklemeye kadar** değiştirilebilir (`mobile/app.json` içinde durur, Android ve iOS projelerine de işlenmelidir). Yüklemeden sonra değişmez:

- Google: yayımlandıktan sonra kimlik değişirse Play bunu bambaşka bir uygulama sayar ([Android belgesi](https://developer.android.com/build/configure-app-module)). Kimlik, deneme için bile olsa ilk dosya yüklenince sabitlenir ([yardım](https://support.google.com/googleplay/android-developer/answer/9845334) (özet)).
- Apple: ilk derleme yüklendikten sonra kimlik değiştirilemez ([App Store Connect](https://developer.apple.com/help/app-store-connect/reference/app-information/app-information/)).
- Yazım kuralı: en az iki parça, araya nokta, her parça harfle başlar, yalnız a-z, 0-9 ve alt çizgi.

Kimliğe karar vermeden hiçbir mağazaya dosya yükleme. Görünen ad ise sonradan değişebilir.

---

## 1. Google Play

### Hesap ve yayın izni

| Konu | Kural | Tarih | Kaynak |
|---|---|---|---|
| Ücret | Bir kez 25 dolar. Ön ödemeli kart geçmiyor. | Yürürlükte | [Hesap açma](https://support.google.com/googleplay/android-developer/answer/6112435) (özet). 25 dolar [burada](https://developer.android.com/developer-verification/guides/faq) da yazıyor |
| Hesap türü | Kişisel ya da kuruluş. Sonradan değişmez. Kuruluş için D-U-N-S numarası (ücretsiz, 28 güne kadar sürebilir) ve web sitesi gerekir. | Yürürlükte | [Gerekli bilgiler](https://support.google.com/googleplay/android-developer/answer/13628312) (özet), [D-U-N-S](https://developer.android.com/developer-verification/guides/faq) |
| Belge (Türkiye) | Kimlik, ehliyet, pasaport ya da ikamet izni; ayrıca adres belgesi (fatura, banka ekstresi). Ad ve adres, Google ödeme profiliyle aynı olmalı. | Yürürlükte | [Türkiye belgeleri](https://support.google.com/googleplay/android-developer/answer/15633622?hl=tr&co=GENIE.CountryCode%3DTR) (özet) |
| Telefon | Kişisel hesap sahibi, Android 10 veya üstü gerçek bir telefonda Play Console uygulamasıyla hesabı doğrular. | Yürürlükte | [Cihaz doğrulama](https://support.google.com/googleplay/android-developer/answer/14316361) (özet) |
| **Kapalı test** | Başvurudan önceki 14 gün boyunca en az **12 kişi** kesintisiz testte kalmalı. Ayrılıp dönen kişinin günleri baştan sayılır. Sonra "Üretime başvur" formu doldurulur; inceleme genelde 7 günü geçmez. "Dahili test" bunun yerine geçmez. Kural kişisel hesaplar içindir, kuruluş hesaplarını kapsamaz. | 13 Kasım 2023'ten sonra açılan kişisel hesaplar | [Test şartı](https://support.google.com/googleplay/android-developer/answer/14151465) (özet) |
| Ticari satıcı beyanı | Yeni hesap açılırken hemen yapılır. Hobi olarak, para kazanmadan yayımlayan kişi büyük olasılıkla "satıcı" sayılmaz. Ücretli oyun, satın alma ve reklam satıcı işaretidir; satıcının adresi ve telefonu mağazada görünür. | Eski hesaplar için son gün 1 Şubat 2027 | [Satıcı beyanı](https://support.google.com/googleplay/android-developer/answer/17594752) (özet) |
| Geliştirici doğrulaması | Android telefonlara kurulan uygulamalar doğrulanmış bir geliştiriciye kayıtlı olmalı. Play hesabında kimlik doğrulanmışsa ek iş yok, uygulama kimliği kendiliğinden kaydedilir. | 30 Eylül 2026: Brezilya, Endonezya, Singapur, Tayland. 2027: dünya geneli | [Genel](https://developer.android.com/developer-verification), [Play için](https://developer.android.com/developer-verification/guides/google-play-console) |

### Yüklenecek paket

| Konu | Kural | Tarih | Bizim için |
|---|---|---|---|
| Hedef sürüm | Yeni uygulama Android 16'yı (API 36) ya da üstünü hedeflemeli. [Kaynak](https://developer.android.com/google/play/requirements/target-sdk) | 31 Ağustos 2026 | Uygun: Capacitor 9, API 37 hedefler |
| Dosya türü | Google'a APK değil, **AAB** denen paket yüklenir. [Kaynak](https://developer.android.com/guide/app-bundle) | Ağustos 2021 | AAB üretilecek |
| Boyut | Ana bölüm en çok 500 MB, bir telefona inen toplam en çok 4 GB (sıkıştırılmış). [Kaynak](https://developer.android.com/guide/app-bundle/faq). 200 MB üstünde mobil veride uyarı çıkar. [Kaynak](https://support.google.com/googleplay/android-developer/answer/9859372) (özet) | Yürürlükte | 200 MB'ın altında kal |
| İmza | Asıl imza anahtarını Google saklar (Play App Signing). Bizde "yükleme anahtarı" durur; kaybolursa sıfırlatılabilir. [Kaynak](https://developer.android.com/studio/publish/app-signing) | Yürürlükte | Anahtar hiçbir zaman depoya konmaz |
| 16 KB bellek sayfası | Android 15 ve üstünü hedefleyen her uygulama desteklemeli. Yalnız Java/Kotlin kodu olan uygulama (kitaplıkları dahil) zaten destekler. [Kaynak](https://developer.android.com/guide/practices/page-sizes) | 1 Şubat 2027'den sonra desteklemeyen güncelleme yayımlanamaz | Capacitor ve kullandığımız eklentilerde `.so` dosyası (telefona özel derlenmiş kod) yok. İlk AAB'de `unzip -l uygulama.aab` çıktısında `.so` aranıp doğrulanmalı |
| Tam ekran çizim | API 36'dan itibaren uygulama saat ve gezinme çubuklarının altına da çizer, bundan çıkılamaz. [Kaynak](https://developer.android.com/about/versions/16/behavior-changes-16) | API 36 hedefi | Düğmeler çentikten ve çubuklardan uzak durmalı |
| Yatay ekran | Tablet gibi büyük ekranlarda yön kilidi yok sayılır; **oyunlar bunun dışında**. API 37'de de öyle. [Kaynak](https://developer.android.com/about/versions/17/changes/ff-restrictions-ignored) | API 36 hedefi | `AndroidManifest.xml` içinde `android:appCategory="game"` olmalı |
| Geri hareketi | "Önizlemeli geri" açık gelir, eski geri tuşu kodu çalışmaz. [Kaynak](https://developer.android.com/about/versions/16/behavior-changes-16) | API 36 hedefi | `@capacitor/app` eklentisinin `backButton` olayı kullanılmalı |
| Bellek | Oyun açıkken kullanılan bellek için sınır: 4 GB'lık telefonda 2,25 GB; 6 GB'ta 2,75; 8 GB'ta 3,5; 12 GB'ta 4. Arka planda 2 ile 3,2 GB arası. Aşan oyun mağazada daha az gösterilebilir. [Kaynak](https://developer.android.com/google/play/vitals) | 15 Şubat 2027 | Gerçek telefonda ölçülmeli |
| Kod küçültme (R8) | Yalnız 50 MB'tan fazla Android kodu olan oyunlara. [Kaynak](https://developer.android.com/google/play/vitals) | 15 Şubat 2027 | Bizi bağlamaz, Capacitor 9 yine de açık getirir |

### Mağaza sayfası

| Parça | Sınır | Kaynak |
|---|---|---|
| Ad | En çok 30 karakter. Emoji, tamamı büyük harf, "1 numara", "bedava" gibi sözler yasak. | [Uygulama kurma](https://support.google.com/googleplay/android-developer/answer/9859152) (özet), [Metin kuralları](https://support.google.com/googleplay/android-developer/answer/9898842) (özet) |
| Kısa / uzun açıklama | En çok 80 / 4000 karakter. | [Uygulama kurma](https://support.google.com/googleplay/android-developer/answer/9859152) (özet) |
| Simge | 512 × 512, 32 bit PNG, en çok 1024 KB. Tam kare; köşeleri Google yuvarlar. | [Simge kuralı](https://developer.android.com/distribute/google-play/resources/icon-design-specifications) |
| Tanıtım görseli | 1024 × 500, JPEG ya da saydam olmayan PNG. Zorunlu. | [Görseller](https://support.google.com/googleplay/android-developer/answer/9866151) (özet) |
| Telefon ekran görüntüsü | Yayın için en az 2, en çok 8; her biri en çok 8 MB, kenarlar 320-3840 piksel. Oyunlar için en az **3 yatay görüntü, 1920 × 1080 ya da üstü (16:9)**. | [Görseller](https://support.google.com/googleplay/android-developer/answer/9866151) (özet) |
| Tablet ekran görüntüsü | Güçlü öneri: en az 4 görüntü, kenarlar 1080-7680 piksel, 16:9. | [Görseller](https://support.google.com/googleplay/android-developer/answer/9866151) (özet) |

### Doldurulacak formlar (Play Console, "Uygulama içeriği")

| Form | Kural | Bugünkü oyun için yanıt |
|---|---|---|
| [Gizlilik politikası](https://support.google.com/googleplay/android-developer/answer/9859455) (özet) | İnternette açık bir sayfanın adresi istenir. | [GİZLİLİK SAYFASI ADRESİ] |
| [Veri güvenliği](https://support.google.com/googleplay/android-developer/answer/10787469) (özet) | Veri toplamayan uygulama da doldurur. Yalnız telefonda kalan veri "toplanmış" sayılmaz. | Veri toplanmıyor ve paylaşılmıyor |
| [Reklam ve uygulamaya erişim](https://support.google.com/googleplay/android-developer/answer/9859455) (özet) | Reklam olup olmadığı ve giriş gerekip gerekmediği sorulur. | Reklam yok, giriş gerekmiyor |
| [İçerik derecesi (IARC)](https://support.google.com/googleplay/android-developer/answer/9898843) (özet) | Anket zorunlu. Derecesiz uygulama kaldırılır. | Düşme ve kaza sahneleri dürüstçe yazılmalı |
| [Hedef yaş](https://support.google.com/googleplay/android-developer/answer/9867159) (özet) | 13 yaş altı seçilirse ek "Aile" kuralları gelir. | 13 ve üstü grupları seçmek işi kolaylaştırır |
| [Finans](https://support.google.com/googleplay/android-developer/answer/13849271) (özet) ve [sağlık](https://support.google.com/googleplay/android-developer/answer/14738291) (özet) | Böyle bir özelliği olmayan uygulama da doldurur. | "Yok" |
| [Yapay zekâ beyanı](https://support.google.com/googleplay/android-developer/answer/17262077) (özet) | Yapay zekâ ile üretilen mağaza görseli ve videosu, kural kapsamındaysa, yüklenirken tek tek işaretlenir. | Görseller hazırlanınca her biri için karar ver |

---

## 2. App Store

### Hesap ve yayın izni

| Konu | Kural | Tarih | Kaynak |
|---|---|---|---|
| Ücret | Yılda 99 dolar ya da yerel karşılığı. | Yürürlükte | [Üyelik](https://developer.apple.com/programs/enroll/) |
| Kişisel üyelik | İki adımlı doğrulaması açık Apple hesabı, reşit olmak, gerçek ad, e-posta, telefon, adres. **Gerçek adın mağazada satıcı adı olarak görünür.** | Yürürlükte | [Üyelik](https://developer.apple.com/programs/enroll/) |
| Kuruluş üyeliği | Tüzel kişilik, D-U-N-S numarası, kendi alan adında e-posta ve web sitesi. Satıcı adı kuruluşun adı olur. | Yürürlükte | [Üyelik](https://developer.apple.com/programs/enroll/) |
| Avrupa satıcı beyanı (DSA) | Herkes "satıcıyım" ya da "değilim" demek zorunda; demeyenin uygulaması AB mağazasında yer almaz. Ticari amacı olmayan hobici satıcı sayılmayabilir. Satıcının adresi, telefonu, e-postası AB'de görünür. | 17 Şubat 2025 | [DSA](https://developer.apple.com/help/app-store-connect/manage-compliance-information/manage-european-union-digital-services-act-trader-requirements/) |
| Çin ve Vietnam | Oyunlar için devlet izni istenir. İlk yayında bu iki ülkeyi seçmemek en kolayı. | Yürürlükte | [Uygulama bilgileri](https://developer.apple.com/help/app-store-connect/reference/app-information/app-information/) |

### Yüklenecek paket

| Konu | Kural | Tarih | Bizim için |
|---|---|---|---|
| Derleme aracı | Xcode 26 ve iOS 26 SDK ya da üstü; en eski desteklenen iOS en az 13. [Kaynak](https://developer.apple.com/news/upcoming-requirements/) | 28 Nisan 2026; 9 Eylül 2026 | Uygun: Capacitor 9, Xcode 27 ve iOS 16 ister |
| Sıradaki adım | iOS 27 SDK ve en az iOS 15. [Kaynak](https://developer.apple.com/app-store/submitting/) | Nisan 2027 | Uygun |
| Açılış ekranı | iOS 27 SDK ile derlenen uygulamada zorunlu, yoksa yükleme reddedilir (ITMS-90870). [Kaynak](https://developer.apple.com/documentation/technotes/tn3208-preparing-your-apps-launch-screen-to-meet-app-store-requirements) | iOS 27 SDK | Capacitor şablonunda var, silme |
| Yatay ekran | iOS 27'de yön bir "tercih"tir; iPad'de ve Mac'e yansıtmada pencere boyutu değişebilir. Oyunlar `UIRequiresFullScreen` anahtarını kullanabilir: yön korunur, boyut adım adım değişir. Apple bu anahtarı ileride yok sayacak. [Video](https://developer.apple.com/videos/play/wwdc2026/278/), [belge](https://developer.apple.com/documentation/technotes/tn3192-migrating-your-app-from-the-deprecated-uirequiresfullscreen-key) | iOS 27 SDK | Oyun her pencere boyutunda düzgün çizmeli |
| Gizlilik bildirimi | Bazı sistem işlevlerini kullanan uygulama nedenini `PrivacyInfo.xcprivacy` dosyasında yazar. [Kaynak](https://developer.apple.com/documentation/bundleresources/describing-use-of-required-reason-api) | 1 Mayıs 2024 | Kayıt için `@capacitor/preferences` kullanılıyorsa dosyayı **biz** eklemeliyiz: UserDefaults, neden `CA92.1`. [Kaynak](https://github.com/ionic-team/capacitor-docs/blob/main/docs/main/ios/privacy-manifest.md) |
| Şifreleme sorusu | `ITSAppUsesNonExemptEncryption` anahtarı `NO` yazılırsa her yüklemede sorulmaz. [Kaynak](https://developer.apple.com/documentation/security/complying-with-encryption-export-regulations) | Yürürlükte | Oyunda özel şifreleme yok, `NO` |
| Boyut | Açılmış hâli en çok 4 GB. [Kaynak](https://developer.apple.com/help/app-store-connect/reference/app-uploads/maximum-build-file-sizes) | Yürürlükte | Sorun yok |

### Mağaza sayfası ve formlar

| Parça | Kural | Kaynak |
|---|---|---|
| Ad / alt başlık | 2-30 / en çok 30 karakter | [Bilgiler](https://developer.apple.com/help/app-store-connect/reference/app-information/app-information/) |
| Tanıtım metni / açıklama | En çok 170 / 4000 karakter | [Sürüm bilgileri](https://developer.apple.com/help/app-store-connect/reference/app-information/platform-version-information/) |
| Anahtar kelimeler | En çok 100 **bayt**. Türkçe ş, ğ, ı, ö, ü, ç harfleri ikişer bayt tutar. | [Sürüm bilgileri](https://developer.apple.com/help/app-store-connect/reference/app-information/platform-version-information/) |
| Simge | 1024 × 1024, tam kare. Köşeleri sistem yuvarlar. | [Simge](https://developer.apple.com/design/human-interface-guidelines/app-icons) |
| iPhone ekran görüntüsü | 1-10 adet, JPEG ya da saydam olmayan PNG. Zorunlu boy (yatay): **2556 × 1179** ya da **2622 × 1206**. Büyük boyu da ekle: 2868 × 1320, 2796 × 1290 ya da 2736 × 1260. | [Boyutlar](https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications/) |
| iPad ekran görüntüsü | iPad destekleniyorsa zorunlu: 2752 × 2064 ya da 2732 × 2048. | [Boyutlar](https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications/) |
| Katlanan iPhone (iPhone Duo) | Nisan 2027'den sonra ekran görüntüsü zorunlu: 2034 × 1398 ve 2853 × 2007. Bir Apple sayfası bunu yalnız iOS 27.1 SDK ve üstü için yazıyor, diğeri herkes için. | [Boyutlar](https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications/), [duyuru](https://developer.apple.com/news/?id=kkphp5qo) |
| Destek sayfası | Zorunlu; içinde gerçek iletişim bilgisi olmalı, örneğin [E-POSTA]. | [Sürüm bilgileri](https://developer.apple.com/help/app-store-connect/reference/app-information/platform-version-information/) |
| Gizlilik politikası | Adresi hem mağaza kaydında hem oyunun içinde, kolay bulunur yerde olmalı. | [İnceleme kuralları 5.1.1](https://developer.apple.com/app-store/review/guidelines/#5.1.1) |
| Gizlilik etiketi | Telefondan dışarı veri çıkmıyorsa "Bu uygulamadan veri toplamıyoruz" seçilir. | [Gizlilik](https://developer.apple.com/help/app-store-connect/manage-app-information/manage-app-privacy/) |
| Yaş derecesi | Dereceler 4+, 9+, 13+, 16+, 18+. Anket zorunlu; yeni sorular 12 Ocak 2027'ye kadar yanıtlanmalı. Seyrek çizgi film şiddeti 9+, sık olanı 13+. | [Dereceler](https://developer.apple.com/help/app-store-connect/reference/app-information/age-ratings-values-and-definitions/), [duyuru](https://developer.apple.com/news/?id=yxkh08us) |
| Metinlerde yasak | Android ya da Google Play adını anma; fiyat, başka uygulama adı, marka yazma. | [Kurallar 2.3](https://developer.apple.com/app-store/review/guidelines/#2.3) |

**TestFlight:** oyunu yayımlamadan kendi iPhone'unda denemenin yolu. En çok 100 iç, 10.000 dış deneyici; her derleme 90 gün çalışır. Dış deneyicilere giden ilk derlemeyi Apple inceler. [Kaynak](https://developer.apple.com/testflight/)

---

## 3. "Bu bir web sayfası" diye reddedilir mi?

- **Apple 4.2:** Uygulama, paketlenmiş bir web sitesinden fazlası olmalı; kalıcı bir eğlence ya da yarar sunmalı. [Kural](https://developer.apple.com/app-store/review/guidelines/#4.2)
- **Apple 4.7:** Mini oyunlar için ek kurallar yalnız uygulamanın içinde **olmayan** (sonradan indirilen) oyunlar içindir. Bizim oyun bütünüyle paketin içinde olduğu için bu maddeye girmediğini düşünüyoruz. [Kural](https://developer.apple.com/app-store/review/guidelines/#4.7)
- **Apple 2.5.2:** Uygulama kendi içinde tam olmalı; özellik değiştiren kod sonradan indirilemez. [Kural](https://developer.apple.com/app-store/review/guidelines/#2.5.2)
- **Google:** Başkasının sitesini izinsiz gösteren uygulama ve çöken, donan, içeriği çok az olan uygulama yasak. Kendi oyunumuzu içinde taşıyan uygulama bu tanıma uymuyor. [Kural](https://support.google.com/googleplay/android-developer/answer/9899034) (özet)

Kararı insanlar verir, kabul garantisi yoktur. Riski azaltan şeyler:

- Bütün dosyalar pakette, oyun internetsiz çalışıyor.
- Tarayıcı izi yok: adres çubuğu, sayfa kaydırma, metin seçme, "siteye git" ekranı.
- Telefona özgü davranış var: titreşim, geri hareketi, çentiğe uyum, arka plana geçince duraklama ve sesin susması.
- Yarım bölüm, "yakında" yazısı, deneme menüsü ve gizli geliştirici aracı yok (Apple 2.1 ve 2.5.19).

## 4. Mac olmadan iPhone sürümü

| Yol | Ücretsiz pay | Sonrası | Not |
|---|---|---|---|
| **GitHub Actions**, `xcode-27` makinesi | Herkese açık depoda sınırsız. Özel depoda ayda 12 dolarlık kullanım: macOS'ta yaklaşık 193 dakika. | macOS dakikası 0,062 dolar | Xcode 27.0-27.3 ve Node 24 kurulu. [Makine](https://github.com/actions/runner-images/blob/main/images/macos/xcode-27-arm64-Readme.md), [pay](https://github.com/github/docs/blob/main/content/billing/reference/product-usage-included.md), [fiyat](https://github.com/github/docs/blob/main/data/reusables/billing/actions-standard-runner-prices.md) |
| **Codemagic** | Kişisel hesapta ayda 250 dakika (M2) | Dakikası 0,095 dolar | Xcode 27.0-27.3 var. [Fiyat](https://github.com/codemagic-ci-cd/codemagic-docs/blob/master/content/billing/pricing.md) |
| **Xcode Cloud** | Üyelikle ayda 25 saat | Ayda 100 saat 49,99 dolar | İlk kurulum Xcode içinden yapılır, yani **bir kez Mac gerekir**. [Kurulum](https://developer.apple.com/documentation/xcode/configuring-your-first-xcode-cloud-workflow), [fiyat](https://developer.apple.com/xcode-cloud/) |

- Dikkat: `macos-latest` ve `macos-26` makinelerinde yalnız Xcode 26 var; Capacitor 9 bununla derlenmez. `xcode-27` seçilmeli. [Kaynak](https://github.com/actions/runner-images/blob/main/images/macos/macos-26-arm64-Readme.md)
- İmza için Mac gerekmez: App Store Connect'ten alınan bir API anahtarı ile `xcodebuild` kendisi imzalayabilir. [Kaynak](https://developer.apple.com/documentation/xcode-release-notes/xcode-13-release-notes). Anahtar yalnız bir kez indirilir; depoya değil, derleme hizmetinin gizli değişkenlerine konur. [Kaynak](https://developer.apple.com/help/app-store-connect/get-started/app-store-connect-api/)
- Dosya Apple'a `altool`, Transporter ya da API ile gönderilir. [Kaynak](https://developer.apple.com/help/app-store-connect/manage-builds/upload-builds/)
- Android sürümü GitHub'ın `ubuntu-26.04` makinesinde derlenebilir: Android 37 SDK, Java 21 ve Node 24 kurulu. Özel depoda dakikası 0,006 dolar. [Kaynak](https://github.com/actions/runner-images/blob/main/images/ubuntu/Ubuntu2604-Readme.md)

## 5. Capacitor (oyunu telefon uygulamasına çeviren araç)

| Konu | Değer |
|---|---|
| Güncel sürüm | **9** (30 Kasım 2026); son sürüm 9.2.0 (11 Aralık 2026). Sürüm 8'in bakımı 30 Mayıs 2027'de biter. |
| En eski telefon | Android 8.0 (API 26), iOS 16 |
| Geliştirme araçları | Node 24, Android Studio 2026.1.4, Xcode 27 ya da üstü |
| Android derlemesi | Gradle 9.8.2, Android Gradle eklentisi 9.4.1, Java 21, hedef API 37 |
| iOS paketleri | Swift Package Manager (varsayılan). CocoaPods yalnız özellikle istenirse. |

Kaynak: [sürüm politikası](https://github.com/ionic-team/capacitor-docs/blob/main/docs/main/reference/support-policy.mdx), [9'a geçiş](https://github.com/ionic-team/capacitor-docs/blob/main/docs/main/updating/9-0.md), [Swift Package Manager](https://github.com/ionic-team/capacitor-docs/blob/main/docs/main/ios/spm.md), [npm paketi 9.2.0](https://registry.npmjs.org/@capacitor/android/9.2.0) (şablon dosyaları açılıp okundu).

**Tam ekran yatay oyun için ayarlar**

- Yön için Capacitor ayarı yoktur, iki yere elle yazılır. Android: `android:screenOrientation="sensorLandscape"` ve `android:appCategory="game"`. iOS: `UISupportedInterfaceOrientations` ve `UISupportedInterfaceOrientations~ipad` içinde yalnız iki yatay yön.
- `plugins.SystemBars.hidden: true` çubukları gizler; sayfada `viewport-fit=cover` ve `env(safe-area-inset-*)` gerekir.
- `backgroundColor`, `zoomEnabled: false`, `ios.contentInset: 'never'`, `ios.scrollEnabled: false`, `ios.allowsLinkPreview: false`, `android.minWebViewVersion`.
- Yayımlanan sürümde **kullanılmaz**: `server.url`, `server.cleartext`, `server.allowNavigation`, `android.webContentsDebuggingEnabled: true`.
- Kayıt: Capacitor belgesi `localStorage` için "bir gün silineceğini varsay" der, çünkü telefon yer açarken silebilir. İlerleme `@capacitor/preferences` ile saklanmalı. [Kaynak](https://github.com/ionic-team/capacitor-docs/blob/main/docs/main/guides/storage.md)

## 6. Yaklaşan tarihler

| Tarih | Ne oluyor |
|---|---|
| 12 Ocak 2027 | Apple: yeni yaş soruları yanıtlanmış olmalı |
| 1 Şubat 2027 | Google: 16 KB desteklemeyen güncelleme yayımlanamaz; eski hesaplar için satıcı beyanı son günü (özet) |
| 15 Şubat 2027 | Google: bellek ve kod küçültme sınırları |
| Nisan 2027 | Apple: iOS 27 SDK zorunlu; iPhone Duo ekran görüntüleri |
| 2027 | Google: geliştirici doğrulaması dünya geneline yayılıyor |

## 7. Türkiye'deki oyun kuralı

7578 sayılı Kanun ile 5651 sayılı Kanun'a eklenen Ek Madde 5, 1 Kasım 2026'da yürürlüğe girdi. Oyun platformu, usulüne göre yaş derecesi almamış oyunu sunamaz; ancak en yüksek yaş derecesiyle sunabilir. Görev platformundur, yani mağazanındır. Bizim payımıza düşen, iki mağazadaki yaş anketini eksiksiz doldurmaktır. Ayrıntıları belirleyecek yönetmeliğin çıkıp çıkmadığı bulunamadı. [Resmî Gazete, 1 Mayıs 2026](https://www.resmigazete.gov.tr/eskiler/2026/05/20260501-1.htm) (özet). Bu bölüm hukuki görüş değildir.

## 8. Emin olunmayanlar

- Google yardım sayfalarının (özet) hiçbiri doğrudan okunmadı. Özellikle 12 kişi / 14 gün şartını, satıcı beyanını ve görsel ölçülerini panelde doğrula. Kuruluş hesabının bu şarttan muaf olduğu bir topluluk yazısından geliyor; aksini yazan bir kullanıcı da var.
- Google'ın "reklam kimliği" ve "devlet uygulaması" formları arama özetlerinde çıkmadı. Panelde sorulursa ikisinin de yanıtı bugünkü oyun için "hayır".
- Yalnız yatay çalışan bir iPad uygulamasının, dört yönü de bildirmeden yüklenip yüklenemeyeceği denenmedi. İlk TestFlight yüklemesinde belli olur.
- Capacitor'ın kullandığı AndroidX kitaplıklarında `.so` dosyası olup olmadığı burada bakılamadı. İlk AAB'de bakılmalı.
- Hiçbir şey derlenmedi ve telefonda denenmedi. Bu belge yalnız kuralları toplar.

**Nasıl okundu:** Android ve Apple belge sayfaları, aynı sayfanın düz metin ya da veri hâlinden okundu. Capacitor, GitHub ve Codemagic belgeleri, resmi depolarındaki kaynak dosyalardan okundu.
