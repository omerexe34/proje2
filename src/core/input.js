// Keyboard, touch buttons and gamepad, merged into one small state object.
const KEYS = {
  ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', Space: 'action', ArrowUp: 'up', KeyW: 'up', ArrowDown: 'brake', KeyS: 'brake',
  // optional direct trick keys for players who want a certain trick
  Digit1: 'bar', Digit2: 'whip', Digit3: 'spin', Digit4: 'super', Digit5: 'nohand', Digit6: 'table', KeyJ: 'bar', KeyK: 'whip', KeyL: 'spin', KeyU: 'super', KeyI: 'nohand', KeyO: 'table', KeyQ: 'flipb', KeyE: 'flipf',
};
export class Input {
  constructor() {
    this.held = {}; this.src = {}; this.on = {}; this.kind = 'keyboard'; this.enabled = true; this.pad = null; this.padPrev = {};
    addEventListener('keydown', (e) => { if (e.repeat) { if (KEYS[e.code] && this.enabled) e.preventDefault(); return; } const t = e.target; if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) && t.type !== 'range') return; this.kind = 'keyboard';
      if (e.code === 'Escape' || e.code === 'KeyP') this.emit('pause'); else if (e.code === 'KeyR') this.emit('restart'); else if (e.code === 'KeyF') this.emit('fullscreen'); else if (e.code === 'KeyM') this.emit('mute'); else if (e.code === 'Enter') this.emit('confirm'); const k = KEYS[e.code]; if (k && this.enabled) { e.preventDefault(); this.set(k, true, e.code); } });
    addEventListener('keyup', (e) => { const k = KEYS[e.code]; if (k) this.set(k, false, e.code); });
    addEventListener('blur', () => this.clear()); document.addEventListener('visibilitychange', () => { if (document.hidden) { this.clear(); this.emit('hidden'); } });
  }
  // Several keys or fingers may hold the same action; it is released when the last one lets go
  set(name, down, source = 'touch') { const s = this.src[name] || (this.src[name] = new Set()); down ? s.add(source) : s.delete(source); const was = !!this.held[name]; this.held[name] = s.size > 0; if (!was && this.held[name]) this.emit('press', name); if (source.startsWith?.('touch') && down) this.kind = 'touch'; }
  // Is this being done right now, on whatever the player uses? (stick, keys, pad)
  is(k) { const h = this.held; return !!h[k] || (k === 'left' ? h.x < -0.4 : k === 'right' ? h.x > 0.4 : k === 'up' ? h.y > 0.4 : k === 'brake' ? h.y < -0.4 : false); }
  clear() { for (const s of Object.values(this.src)) s.clear(); this.held = {}; }
  listen(ev, f) { (this.on[ev] || (this.on[ev] = [])).push(f); return this; }
  emit(ev, a) { for (const f of this.on[ev] || []) f(a); }
  poll() {
    let p = null; try { p = [...(navigator.getGamepads?.() || [])].find((g) => g && g.connected && g.mapping === 'standard'); } catch { /* blocked */ } if (!p) return this.held; const b = (i) => !!p.buttons[i]?.pressed, x = p.axes[0] || 0, y = -(p.axes[1] || 0); if (Math.abs(x) > 0.15 || Math.abs(y) > 0.15 || this.padMoved) { this.held.x = Math.abs(x) > 0.15 ? x : 0; this.held.y = b(12) ? 1 : Math.abs(y) > 0.2 ? y : 0; this.padMoved = Math.abs(x) > 0.15 || Math.abs(y) > 0.2; }
    const m = { left: x < -0.45 || b(14), right: x > 0.45 || b(15), action: b(0), up: b(7) || b(12), brake: b(6) || b(13), bar: b(2), whip: b(3), spin: b(1), super: b(5), nohand: b(4), table: b(10) }; for (const k of Object.keys(m)) if (m[k] !== !!this.padPrev[k]) { this.set(k, m[k], 'pad'); if (m[k]) this.kind = 'gamepad'; } if (b(9) && !this.padPrev.start) this.emit('pause'); this.padPrev = { ...m, start: b(9) }; return this.held;
  }
}
