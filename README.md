# Dik İniş

Dik ekranda oynanan üç boyutlu downhill ve freeride bisiklet oyunu. Android, iPhone ve tarayıcıda çalışır, internet istemez.

- **Haritalar:** Balat, Mardin, Liman, gece Galata, Uludağ. Sonsuz İniş hepsini üç canla art arda sürdürür.
- **Sürücüler:** Kaan, Defne, Baran, Deniz. Kask, gözlük, forma, eldiven, koruyucu ve bisiklet boyası garajda değişir.
- **Bisiklet:** Keçi Sarp 200, arka amortisörlü ve çift tablalı maşalı downhill bisikleti.

## Nasıl oynanır

Bisiklet kendi pedal çevirir.

| Düğme | Yerde | Havada |
|---|---|---|
| Sol, sağ | sola ve sağa kay | geri takla, ileri takla |
| Zıpla | basılı tut, rampanın ucunda bırak | hareket yap, basılı tutarsan uzar |

Klavyede ok tuşları ve boşluk. Hareketler sarı çubuğu doldurur; dolunca **Deli Mod** açılır, puan ikiye katlanır.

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
