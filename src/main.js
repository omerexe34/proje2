// Entry point: boots the game and runs the main loop.
import { Game } from './game.js';

const game = new Game(document.getElementById('view'), document.getElementById('ui'));
window.__game = game;
game.boot().catch((e) => { console.error(e); const b = document.getElementById('boot'); if (b) b.textContent = 'Oyun açılamadı: ' + (e?.message || e) + '. Sayfayı yenilemeyi dene.'; });
