// Entry point: boots the game and runs the main loop.
import { Game } from './game.js';
import { KEY } from './core/save.js';
import { platform, store } from './core/platform.js';

function start() {
  const game = new Game(document.getElementById('view'), document.getElementById('ui'));
  window.__game = game;
  game.boot().catch((e) => { console.error(e); const b = document.getElementById('boot'); if (b) b.textContent = `${/webgl/i.test(e.message) ? 'Grafik çipi oyuna açılmadı.' : 'Oyun açılamadı.'} ${platform.native ? 'Uygulamayı kapatıp yeniden aç.' : 'Sayfayı yenile, olmazsa tarayıcını güncelle.'}`; });
}
// In the app the phone's copy of the save game is looked at first
if (platform.native) store.restore(KEY).then(start).finally(platform.shown); else start();
