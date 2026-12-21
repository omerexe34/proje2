// Keyboard, touch buttons and gamepad, merged into one small state object.
const KEYS = {
  ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', Space: 'action', ArrowUp: 'action', KeyW: 'action', ArrowDown: 'brake', KeyS: 'brake',
  // optional direct trick keys for players who want a certain trick
  Digit1: 'bar', Digit2: 'whip', Digit3: 'spin', Digit4: 'super', Digit5: 'nohand', Digit6: 'table', KeyJ: 'bar', KeyK: 'whip', KeyL: 'spin', KeyU: 'super', KeyI: 'nohand', KeyO: 'table',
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
  clear() { for (const s of Object.values(this.src)) s.clear(); this.held = {}; }
  listen(ev, f) { (this.on[ev] || (this.on[ev] = [])).push(f); return this; }
  emit(ev, a) { for (const f of this.on[ev] || []) f(a); }
  poll() {
    let p = null; try { p = [...(navigator.getGamepads?.() || [])].find((g) => g && g.connected && g.mapping === 'standard'); } catch { /* blocked */ } if (!p) return this.held; const b = (i) => !!p.buttons[i]?.pressed, x = p.axes[0] || 0;
    const m = { left: x < -0.45 || b(14), right: x > 0.45 || b(15), action: b(0), brake: b(6) || b(13), bar: b(2), whip: b(3), spin: b(1), super: b(5), nohand: b(4), table: b(7) }; for (const k of Object.keys(m)) if (m[k] !== !!this.padPrev[k]) { this.set(k, m[k], 'pad'); if (m[k]) this.kind = 'gamepad'; } if (b(9) && !this.padPrev.start) this.emit('pause'); this.padPrev = { ...m, start: b(9) }; return this.held;
  }
}
