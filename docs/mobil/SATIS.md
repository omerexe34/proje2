# Bisikletleri gerçek parayla satma

Bugün bütün bisikletler dişliyle alınıyor. Oyunun içinde gerçek para için yer de hazır, ama kapalı: mağaza hesabın ve ürünlerin olmadan açılamaz. Açıldığında garajda bisikletin yanında iki fiyat görünür, dişli ya da para. Oyuncu hangisini isterse onunla alır.

Bu düzen sahte bir mağazayla denendi (satın alma, vazgeçme, bekleyen ödeme, geri yükleme). **Gerçek mağazayla denenmedi**, çünkü bunun için senin hesapların gerekiyor.

## 1. Senin yapacakların

**Google Play**

1. [YAYINLAMA.md](YAYINLAMA.md) 2. bölümdeki adımlarla uygulamayı kapalı teste yükle.
2. Play Console → Ayarlar → **Ödeme profili**. Para bu hesaba gelir. Ad ve adres kimliğinle aynı olmalı.
3. Uygulaman → Para kazanma → Ürünler → **Tek seferlik ürünler** → aşağıdaki üç ürünü ekle ve etkinleştir.

**App Store**

1. App Store Connect → Business → **Paid Apps Agreement** sözleşmesini onayla, banka ve vergi bilgilerini doldur. Bu bitmeden mağaza fiyat göstermez.
2. Uygulaman → Monetization → **In-App Purchases** → aşağıdaki üç ürünü ekle. Tür: **Non-Consumable** (bir kez alınır, hep kalır).
3. İlk ürünler uygulamanın yeni bir sürümüyle birlikte incelemeye gider. Her ürün için garajdan bir ekran görüntüsü istenir.

**Ürünler** (kimlikler iki mağazada da harfi harfine böyle olmalı, sonradan değişmez)

| Ürün kimliği | Ad | Oyunda |
|---|---|---|
| `bike_yaman` | Yaman | 1.500 dişli |
| `bike_zipkin` | Zıpkın | 4.500 dişli |
| `bike_fisek` | Fişek | 9.000 dişli |

Fiyatı mağazada sen belirlersin, oyun oradan okur. Fiyatı değiştirmek için yeni sürüm gerekmez. Bir ürünü eklemezsen o bisiklet yalnız dişliyle satılır.

**Mağazanın payı:** App Store, [küçük geliştirici programına](https://developer.apple.com/app-store/small-business-program/) yazılana %15 keser. Google'ın payı ülkeye göre değişiyor ve 2026'da düştü; güncel oran [bu sayfada](https://support.google.com/googleplay/android-developer/answer/112622).

## 2. Kodda yapılacaklar

Bunu bana bırakabilirsin: hesaplar ve ürünler hazır olunca "satışı aç" demen yeter. Kendin yapacaksan:

1. `mobile` klasöründe `npm install @capgo/native-purchases@9` ve ardından `npm run sync`.
2. `mobile/android/app/src/main/AndroidManifest.xml` içine, öteki izinlerin yanına: `<uses-permission android:name="com.android.vending.BILLING" />`
3. iOS için ek dosya gerekmez. [Identifiers](https://developer.apple.com/account/resources/identifiers/list) sayfasında uygulamanın **In-App Purchase** kutusu işaretli olmalı.
4. `mobile/app.json` içinde `version` satırını büyüt, iki paketi yeniden derle, kapalı teste yükle.

Oyun eklentiyi açılışta kendisi bulur. Ürünler mağazada yoksa ya da telefon mağazaya bağlı değilse garajda para fiyatı hiç görünmez.

Yeni bir bisikleti de satmak istersen kimliğini `src/game/market.js` içindeki `PRODUCTS` listesine ekle.

## 3. Deneme (para çekilmez)

- **Android:** Play Console → Ayarlar → **Lisans testi** → kendi Gmail adresini ekle. Oyunu Play'deki test bağlantısından kur; elden kurulan APK satın alma yapamaz.
- **iPhone:** App Store Connect → Users and Access → **Sandbox** → deneme hesabı aç. Oyunu TestFlight'tan kur.

Bak: al, vazgeç, oyunu silip yeniden kur ve Ayarlar → **Satın almaları geri yükle**. Bisiklet geri gelmeli.

## 4. Formlarda değişecekler

Satış açılınca şu yanıtlar eskir; aynı sürümde düzelt:

- [store/privacy](../../store/privacy/index.html): "satın alma yoktur" cümleleri. Ödemeyi mağaza alır, kart bilgisi oyuna gelmez.
- [FORMLAR.md](FORMLAR.md): Play'de "Uygulama içi satın alma" ve içerik derecelendirmesindeki "dijital ürün satın alma" soruları **evet** olur; App Store yaş formunda da aynısı.
- Satış yapan kişi mağazada **ticari satıcı** sayılır: adın ve adresin AB'deki oyunculara gösterilir. Bkz. [KURALLAR.md](KURALLAR.md).
- Vergi: gelir senin adına yazılır. Başlamadan bir mali müşavire sor.

## 5. Bilmen gerekenler

- Alınan bisiklet hesaba bağlıdır, telefon değişince geri gelir. Dişliler ve puanlar yalnız telefonda durur.
- Satın alma telefonda doğrulanır, ayrı bir sunucu yok. Kırılmış bir telefonda biri bisikletleri parasız açabilir. Tek kişilik bir oyunda bu göze alınabilir; çevrimiçi yarış eklenirse sunucu da gerekir.
- Bir bisiklet daha hızlı olsa da her yıldız başlangıç bisikletiyle kazanılabilir. Bunu bozma: parayla kazanılan oyun kötü puan alır.
