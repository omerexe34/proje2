# Dik İniş

Dik ekranda oynanan üç boyutlu downhill ve freeride bisiklet oyunu. Android, iPhone ve tarayıcıda çalışır, internet istemez.

- **On iki parkur:** Balat, Mardin, Fener, Liman, Kapadokya, Uludağ, Midyat, Karadeniz, Galata, Tersane, Sarıalan, Karaköy. Gündüz, gün batımı, gece, sis ve yağmur; sokak, merdiven, dam, liman, vadi, çay bahçesi ve dağ.
- **Oynama biçimleri:** Yarış, Günün Parkuru, Serbest, Ölene Kadar, Dayıdan Kaç, Düello, Türkiye Turu.
- **Sürücüler:** Kaan, Defne, Baran, Deniz. Kask, gözlük, forma, eldiven, koruyucu ve bisiklet boyası garajda değişir.
- **Bisikletler:** arka amortisörlü, çift tablalı maşalı dört downhill bisikleti, hepsinin adı uydurma. **Boran**: ham alüminyum, yuvarlak borular, bej yanaklı lastik. **Yaman**: haki yeşili, alttan çift bağlantılı karbon yarış gövdesi. **Zıpkın**: turkuaz, düz üst borulu, havalı amortisörlü karbon. **Fişek**: turuncudan siyaha geçen karbon ön, ham metal arka.

## Nasıl oynanır

Bisiklet senin elinde: sol başparmak çubuk, sağ başparmak büyük düğme.

| | Yerde | Havada |
|---|---|---|
| Çubuk sola, sağa | yön | yana kay |
| Çubuk yukarı | hızlı pedal | ileri takla, bırakınca durur |
| Çubuk aşağı | fren | geri takla, bırakınca durur |
| ZIPLA düğmesi | basılı tut, bırakınca zıpla | dokun: oyun bir hareket seçer |
| Hareket düğmeleri (Geri takla, İleri takla, Superman, Whip, 360, No-Hander) | rampadan önce basılı tut: uçta kendi zıplar ve hareketi yapar | bir kez dokun, hareket kendi tamamlanır; soluk düğmeye süre yetmez |

**Duvar ve çatı:** merdivende sola it, duvarın üstüne çık. Sağa it ya da zıpla, çatıya atla.

**Mahalleli:** Dayı peşinden koşar ve terlik atar. Kenara kaç ya da zıpla. Yavaşlarsan yakalar, dişlilerini alır.

Ayarlarda **Kolay** seçilirse bisiklet kendi pedal çevirir ve taklayı kendi bitirir. Klavyede ok tuşları, boşluk, taklalar için Q ve E, hareketler için 1-6. Hareketler ZIPLA düğmesinin çevresindeki halkayı doldurur; dolunca **Deli Mod** açılır, puanlar sekize katlanır.

## Oynama biçimleri

| | |
|---|---|
| Yarış | Puan, süre ve dişliler: her parkurda üç yıldız. Yıldızlar yeni parkurları açar. |
| Günün Parkuru | Her gün başka bir parkur, başka bir kural. Bitirene dişli. |
| Serbest | Süre ve bitiş yok, bütün parkurlar açık. Düşünce geri sarabilirsin. |
| Ölene Kadar | Tek can. Tünelden geçen yol başa bağlanır, her turda hız ve engel artar. |
| Dayıdan Kaç | Dayı mobiletle arkanda. |
| Düello | Çırak, Usta, Efsane: üç rakip. |
| Türkiye Turu | Üç can, bütün parkurlar art arda. |

**Görevler:** aynı anda üç görev açık durur, biten görevin yerine yenisi gelir. Görevler seviye ve dişli getirir.

**Dükkân:** dişliyle yeni bisiklet alınır; hız, zıplama, tutuş ve sağlamlık bisikletin üstünde beşer adım geliştirilir. Bisikletleri gerçek parayla satmak için: [docs/mobil/SATIS.md](docs/mobil/SATIS.md).

## Bilgisayarda çalıştırma

```
node tools/serve.mjs
```

Çıkan adresi tarayıcıda aç. Kurulum adımı yoktur.

## Oyun takılırsa

Ayarlar → **Oyun bilgisi**: hangi görüntünün nerede ve neden geciktiği yazar. **Hepsini kopyala** ile alıp gönderebilirsin. Oyun kendiliğinden hiçbir yere bilgi yollamaz.

## Telefona kurma ve mağazaya koyma

Adım adım: [docs/mobil/YAYINLAMA.md](docs/mobil/YAYINLAMA.md). Android paketi ve iPhone derlemesi GitHub'da kendiliğinden yapılır. Mağaza metinleri ve resimleri: [store/README.md](store/README.md).

## Klasörler

| Klasör | İçinde |
|---|---|
| `src/game` | fizik, parkurlar, hareketler, puan |
| `src/render` | haritalar, sürücü, bisiklet, kamera, ışık |
| `src/ui`, `src/audio` | ekranlar, düğmeler, ses |
| `assets` | modeller, yüzeyler, gökyüzü, müzik |
| `tools` | modelleri ve ışığı üreten programlar, denemeler |
| `mobile` | Android ve iOS uygulaması |
| `store` | mağaza metinleri, resimler, gizlilik sayfası |

Yeni parkur yapmak için: [docs/CITY.md](docs/CITY.md) ve [docs/WORLD.md](docs/WORLD.md). Işığı, gökyüzünü ve resimleri hesaplayan işler GitHub'ın makinelerinde de çalışır: `tools/make.sh` ve elle başlatılan "Assets" iş akışı. Modlar, görevler, dükkân ve ekranlar: [docs/PLAY.md](docs/PLAY.md).

## Kaynaklar

Modeller, yüzeyler, sesler ve müzik bu depodaki kodla üretildi. Başkalarından alınanlar: three.js (MIT), meshoptimizer (MIT), Capacitor (MIT), Barlow yazı tipi (OFL). İnsanların anatomisi (yüz, el, ayak) MakeHuman projesinin kamu malı temel modeline dayanır (CC0 1.0): [tools/human](tools/human/README.md).
