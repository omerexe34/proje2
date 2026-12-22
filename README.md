# Dik İniş

Dik ekranda oynanan üç boyutlu downhill ve freeride bisiklet oyunu. Android, iPhone ve tarayıcıda çalışır, internet istemez.

- **Haritalar:** Balat, Mardin, Liman, gece Galata, Uludağ. Sonsuz İniş hepsini üç canla art arda sürdürür.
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

Ayarlarda **Yardımlı** seçilirse bisiklet kendi pedal çevirir ve taklayı kendi bitirir. Klavyede ok tuşları, boşluk, taklalar için Q ve E, hareketler için 1-6. Hareketler sarı çubuğu doldurur; dolunca **Deli Mod** açılır, puan ikiye katlanır.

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

Yeni harita yapmak için: [docs/CITY.md](docs/CITY.md) ve [docs/WORLD.md](docs/WORLD.md).

## Kaynaklar

Modeller, yüzeyler, sesler ve müzik bu depodaki kodla üretildi. Başkalarından alınanlar: three.js (MIT), meshoptimizer (MIT), Capacitor (MIT), Barlow yazı tipi (OFL).
