// Size of the window in points. Whoever asks the window itself makes the browser lay out the whole page first (in a ride, where the display changes in every picture,
// that is work in every picture), so the size is kept here and only read again when it changes.
export const view = { w: 412, h: 915 };
const keep = () => { view.w = globalThis.innerWidth || view.w; view.h = globalThis.innerHeight || view.h; };
keep(); globalThis.addEventListener?.('resize', keep); globalThis.addEventListener?.('orientationchange', keep);
