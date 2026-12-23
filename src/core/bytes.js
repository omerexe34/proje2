// The bytes of a file. On the web page models and lists lie gzipped under their own names (a quarter smaller, tools/web.sh); the app keeps them as they are.
// A file that begins with the two marks of gzip is opened here, so nobody else has to know.
export async function bytes(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); const b = await r.arrayBuffer(), h = new Uint8Array(b, 0, Math.min(2, b.byteLength));
  return h[0] === 0x1f && h[1] === 0x8b ? new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : b;
}
