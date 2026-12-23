# Dik İniş

Dik ekranda oynanan üç boyutlu downhill ve freeride bisiklet oyunu. Android, iPhone ve tarayıcıda çalışır, internet istemez.

- **Haritalar:** Balat, Mardin, Liman, gece Galata, Uludağ.
- **Oynama biçimleri:** Yarış, Günün Parkuru, Serbest, Ölene Kadar, Dayı Kaçışı, Düello, Türkiye Turu.
- **Sürücüler:** Kaan, Defne, Baran, Deniz. Kask, gözlük, forma, eldiven, koruyucu ve bisiklet boyası garajda değişir.
- **Bisiklet:** arka amortisörlü ve çift tablalı maşalı iki downhill bisikleti. **Yarış**: karbon gövde, alçak amortisör, iki kısa kol. **Park**: yüksek pivot, dört kol.

## Nasıl oynanır

Bisiklet senin elinde: sol başparmak çubuk, sağ başparmak büyük düğme.

| | Yerde | Havada |
|---|---|---|
| Çubuk sola, sağa | yön | yana kay |
| Çubuk yukarı | hızlı pedal | ileri takla, bırakınca durur |
| Çubuk aşağı | fren | geri takla, bırakınca durur |
| ZIPLA düğmesi | basılı tut, bırakınca zıpla | dokun: oyun bir hareket seçer |
| Hareket düğmeleri (Geri takla, İleri takla, Superman, Whip, 360, No-Hander) | rampadan önce basılı tut: uçta kendi zıplar ve hareketi yapar | bir kez dokun, hareket kendi tamamlanır; soluk düğmeye süre yetmez |

**Transfer:** merdivenin yanında sola it, duvarın üstüne çık. Sağa it ya da zıpla, dama atla.

**Mahalleli:** Dayı peşinden koşar ve terlik atar. Kenara kaç ya da zıpla. Yavaşlarsan yakalar, dişlilerini alır.

Ayarlarda **Yardımlı** seçilirse bisiklet kendi pedal çevirir ve taklayı kendi bitirir. Klavyede ok tuşları, boşluk, taklalar için Q ve E, hareketler için 1-6. Hareketler ekranın üstündeki çubuğu doldurur; dolunca **Deli Mod** açılır, puan ikiye katlanır.

## Oynama biçimleri

| | |
|---|---|
| Yarış | Puan, süre ve dişliler: her haritada üç yıldız. Yıldızlar yeni haritaları açar. |
| Günün Parkuru | Her gün başka bir harita, başka bir kural. Bitirene dişli. |
| Serbest | Süre ve bitiş yok, bütün haritalar açık. Düşünce geri sarabilirsin. |
| Ölene Kadar | Tek can. Tünelden geçen yol başa bağlanır, her turda hız ve engel artar. |
| Dayı Kaçışı | Dayı mobiletle arkanda. |
| Düello | Çırak, Usta, Efsane: üç rakip. |
| Türkiye Turu | Üç can, bütün haritalar art arda. |

**Görevler:** aynı anda üç görev açık durur, biten görevin yerine yenisi gelir. Görevler seviye ve dişli getirir.

**Dükkân:** dişliyle yeni bisiklet alınır; hız, zıplama, tutuş ve sağlamlık bisikletin üstünde beşer adım geliştirilir. Bisikletleri gerçek parayla satmak için: [docs/mobil/SATIS.md](docs/mobil/SATIS.md).

## Bilgisayarda çalıştırma

```
node tools/serve.mjs
```

Çıkan adresi tarayıcıda aç. Kurulum adımı yoktur.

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

Yeni harita yapmak için: [docs/CITY.md](docs/CITY.md) ve [docs/WORLD.md](docs/WORLD.md). Modlar, görevler, dükkân ve ekranlar: [docs/PLAY.md](docs/PLAY.md).

## Kaynaklar

Modeller, yüzeyler, sesler ve müzik bu depodaki kodla üretildi. Başkalarından alınanlar: three.js (MIT), meshoptimizer (MIT), Capacitor (MIT), Barlow yazı tipi (OFL).
