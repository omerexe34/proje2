"""Rider generator A, part 2: small C kernels (cloth solver, UV rasteriser, ray casting), compiled on first use with gcc.

No third-party code. The shared object is cached in the scratch directory under a hash of the source.
"""
import ctypes as C, hashlib, os, subprocess, tempfile
import numpy as np

SRC = r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef float f; typedef int i32;

/* ---- cloth: XPBD with one iteration per small step, signed-distance-grid collision, hashed self-collision ---- */
static inline f grid(const f* G, const i32* n, const f* lo, f ih, const f* p, f* g) {
  f q[3]; i32 c[3];
  for (int k = 0; k < 3; k++) { f t = (p[k] - lo[k]) * ih; if (t < 0) t = 0; f m = n[k] - 1.001f; if (t > m) t = m; c[k] = (i32)t; q[k] = t - c[k]; }
  const f* a = G + ((size_t)c[0] * n[1] + c[1]) * n[2] + c[2]; const size_t sx = (size_t)n[1] * n[2], sy = n[2];
  f v000 = a[0], v001 = a[1], v010 = a[sy], v011 = a[sy + 1], v100 = a[sx], v101 = a[sx + 1], v110 = a[sx + sy], v111 = a[sx + sy + 1];
  f x = q[0], y = q[1], z = q[2];
  f c00 = v000 + (v100 - v000) * x, c01 = v001 + (v101 - v001) * x, c10 = v010 + (v110 - v010) * x, c11 = v011 + (v111 - v011) * x;
  f c0 = c00 + (c10 - c00) * y, c1 = c01 + (c11 - c01) * y;
  f dx0 = (v100 - v000) + ((v110 - v010) - (v100 - v000)) * y, dx1 = (v101 - v001) + ((v111 - v011) - (v101 - v001)) * y;
  g[0] = (dx0 + (dx1 - dx0) * z) * ih; g[1] = ((c10 - c00) + ((c11 - c01) - (c10 - c00)) * z) * ih; g[2] = (c1 - c0) * ih;
  return c0 + (c1 - c0) * z;
}
/* par: dt, gx, gy, gz, damp, friction, thickness, self_thickness, pressure, max_speed */
void cloth(i32 n, f* x, f* v, const f* w, i32 m, const i32* ij, const f* L, const f* al, const f* alc,
           const f* G, const i32* gn, const f* glo, f gih, const f* thick, i32 nt, const i32* tri,
           const f* pin, const f* pink, i32 steps, i32 selfevery, const f* par, const f* selfr) {
  f dt = par[0], damp = par[4], mu = par[5], st = par[7], pr = par[8], vmax = par[9];
  f* p = malloc(sizeof(f) * 3 * n); f idt2 = 1 / (dt * dt); f* nr = calloc(3 * n, sizeof(f));
  i32 hs = 1; while (hs < 2 * n) hs <<= 1; i32* head = malloc(sizeof(i32) * hs); i32* next = malloc(sizeof(i32) * n);
  f* x0 = malloc(sizeof(f) * 3 * n);
  for (i32 s = 0; s < steps; s++) {
    if (pr != 0) {
      memset(nr, 0, sizeof(f) * 3 * n);
      for (i32 t = 0; t < nt; t++) { const f *a = x + 3 * tri[3 * t], *b = x + 3 * tri[3 * t + 1], *c = x + 3 * tri[3 * t + 2];
        f u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, q[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        f N[3] = {u[1] * q[2] - u[2] * q[1], u[2] * q[0] - u[0] * q[2], u[0] * q[1] - u[1] * q[0]};
        for (int k = 0; k < 3; k++) { f* o = nr + 3 * tri[3 * t + k]; o[0] += N[0]; o[1] += N[1]; o[2] += N[2]; } }
    }
    memcpy(x0, x, sizeof(f) * 3 * n);
    for (i32 i = 0; i < n; i++) if (w[i] > 0) {
      f* vi = v + 3 * i; f sp = 0;
      for (int k = 0; k < 3; k++) { vi[k] = (vi[k] + dt * par[1 + k]) * (1 - damp); if (pr != 0) vi[k] += dt * pr * nr[3 * i + k] * w[i]; }
      if (pink && pink[i] > 0) for (int k = 0; k < 3; k++) vi[k] += dt * pink[i] * (pin[3 * i + k] - x[3 * i + k]);
      sp = sqrtf(vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2]); if (sp > vmax) { f q = vmax / sp; vi[0] *= q; vi[1] *= q; vi[2] *= q; }
      for (int k = 0; k < 3; k++) x[3 * i + k] += dt * vi[k];
    }
    /* distance constraints, alternating sweep direction (compliance differs in compression: cloth buckles, seams do not stretch) */
    for (i32 e_ = 0; e_ < m; e_++) { i32 e = (s & 1) ? m - 1 - e_ : e_;
      i32 a = ij[2 * e], b = ij[2 * e + 1]; f wa = w[a], wb = w[b], ws = wa + wb; if (ws == 0) continue;
      f *A = x + 3 * a, *B = x + 3 * b; f d[3] = {A[0] - B[0], A[1] - B[1], A[2] - B[2]}; f l = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-9f;
      f c = l - L[e]; f lam = -c / (ws + (c > 0 ? al[e] : alc[e]) * idt2) / l;
      f q = lam * wa; A[0] += q * d[0]; A[1] += q * d[1]; A[2] += q * d[2]; q = lam * wb; B[0] -= q * d[0]; B[1] -= q * d[1]; B[2] -= q * d[2]; }
    /* self collision: vertex-vertex repulsion through a hash grid */
    if (selfevery > 0 && s % selfevery == 0 && st > 0) {
      memset(head, 0xff, sizeof(i32) * hs); f ic = 1 / st;
      #define H(a, b, c) ((((unsigned)(a) * 73856093u) ^ ((unsigned)(b) * 19349663u) ^ ((unsigned)(c) * 83492791u)) & (hs - 1))
      for (i32 i = 0; i < n; i++) { i32 a = (i32)floorf(x[3 * i] * ic), b = (i32)floorf(x[3 * i + 1] * ic), c = (i32)floorf(x[3 * i + 2] * ic); i32 h = H(a, b, c); next[i] = head[h]; head[h] = i; }
      for (i32 i = 0; i < n; i++) { i32 a = (i32)floorf(x[3 * i] * ic), b = (i32)floorf(x[3 * i + 1] * ic), c = (i32)floorf(x[3 * i + 2] * ic);
        for (i32 da = -1; da <= 1; da++) for (i32 db = -1; db <= 1; db++) for (i32 dc = -1; dc <= 1; dc++)
          for (i32 j = head[H(a + da, b + db, c + dc)]; j >= 0; j = next[j]) if (j > i) {
            f d[3] = {x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]}; f l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if (l2 < st * st && l2 > 1e-14f) { f r[3] = {selfr[3 * i] - selfr[3 * j], selfr[3 * i + 1] - selfr[3 * j + 1], selfr[3 * i + 2] - selfr[3 * j + 2]};
              if (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < 5 * st * st) continue;          /* neighbours in the pattern */
              f ws = w[i] + w[j]; if (ws == 0) continue; f l = sqrtf(l2), q = 0.5f * (st - l) / l / ws;
              for (int k = 0; k < 3; k++) { x[3 * i + k] += q * w[i] * d[k]; x[3 * j + k] -= q * w[j] * d[k]; } } } }
    }
    /* body collision with friction */
    for (i32 i = 0; i < n; i++) if (w[i] > 0) { f* X = x + 3 * i; f g[3]; f d = grid(G, gn, glo, gih, X, g) - thick[i];
      if (d < 0) { f gl = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) + 1e-6f; f q = -d / gl; if (q > 0.01f) q = 0.01f; f N[3] = {g[0] / gl, g[1] / gl, g[2] / gl};
        for (int k = 0; k < 3; k++) X[k] += q * N[k];
        f* O = x0 + 3 * i; f u[3] = {X[0] - O[0], X[1] - O[1], X[2] - O[2]}; f un = u[0] * N[0] + u[1] * N[1] + u[2] * N[2];
        f t[3] = {u[0] - un * N[0], u[1] - un * N[1], u[2] - un * N[2]}; f tl = sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) + 1e-12f; f fr = mu * q; f r = fr >= tl ? 1 : fr / tl;
        for (int k = 0; k < 3; k++) X[k] -= r * t[k]; } }
    for (i32 i = 0; i < 3 * n; i++) v[i] = (x[i] - x0[i]) / dt;
  }
  free(p); free(nr); free(head); free(next); free(x0);
}

/* ---- swept cross-section table: nearest axis point, arc parameter, section coordinates and distance ---- */
void sweep(i32 np, const f* P, i32 n, const f* C, const f* T, const f* U, const f* W, const f* R, f ds, f* dist, f* s, f* uo, f* wo) {
  for (i32 i = 0; i < np; i++) { const f* p = P + 3 * i; f best = 1e9f, bt = 0; i32 bk = 0;
    for (i32 k = 0; k < n - 1; k++) { const f *a = C + 3 * k, *b = a + 3; f x = b[0] - a[0], y = b[1] - a[1], z = b[2] - a[2], qx = p[0] - a[0], qy = p[1] - a[1], qz = p[2] - a[2];
      f t = (qx * x + qy * y + qz * z) / (x * x + y * y + z * z); t = t < 0 ? 0 : t > 1 ? 1 : t; qx -= t * x; qy -= t * y; qz -= t * z; f d = qx * qx + qy * qy + qz * qz; if (d < best) { best = d; bt = t; bk = k; } }
    f g = 1 - bt, q[3], TT[3], UU[3], WW[3], RR[5]; const i32 k = bk;
    for (int j = 0; j < 3; j++) { q[j] = p[j] - (C[3 * k + j] * g + C[3 * k + 3 + j] * bt); TT[j] = T[3 * k + j] * g + T[3 * k + 3 + j] * bt; UU[j] = U[3 * k + j] * g + U[3 * k + 3 + j] * bt; WW[j] = W[3 * k + j] * g + W[3 * k + 3 + j] * bt; }
    for (int j = 0; j < 5; j++) RR[j] = R[5 * k + j] * g + R[5 * k + 5 + j] * bt;
    f o = q[0] * TT[0] + q[1] * TT[1] + q[2] * TT[2], u = q[0] * UU[0] + q[1] * UU[1] + q[2] * UU[2], w = q[0] * WW[0] + q[1] * WW[1] + q[2] * WW[2];
    f t = k + bt; s[i] = t * ds + o; uo[i] = u; wo[i] = w; if (t > 0 && t < n - 1) o = 0;
    f ru = u > 0 ? RR[0] : RR[1], rw = w > 0 ? RR[2] : RR[3], e = RR[4]; f rad = sqrtf(u * u + w * w) + 1e-6f;
    f c = fabsf(u) / ru, d = fabsf(w) / rw; f h = (fabsf(e - 2) < 1e-3f ? sqrtf(c * c + d * d) : powf(powf(c, e) + powf(d, e), 1 / e)) + 1e-6f; f rr = rad / h;
    if (o == 0) dist[i] = rad - rr; else { f cap = ru < rw ? ru : rw; f z = fabsf(o) * rr / cap; dist[i] = sqrtf(rad * rad + z * z) - rr; } }
}

/* signed distance to a closed polygon; t: index + fraction of the nearest edge point */
void poly(i32 np, const f* X, const f* Y, i32 n, const f* Q, f* out, f* par) {
  for (i32 i = 0; i < np; i++) { f x = X[i], y = Y[i], best = 1e18f, bt = 0; int in = 0;
    for (i32 a = 0, b = n - 1; a < n; b = a++) { f ax = Q[2 * b], ay = Q[2 * b + 1], ex = Q[2 * a] - ax, ey = Q[2 * a + 1] - ay, wx = x - ax, wy = y - ay; f t = (wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-14f); t = t < 0 ? 0 : t > 1 ? 1 : t;
      f dx = wx - t * ex, dy = wy - t * ey, d = dx * dx + dy * dy; if (d < best) { best = d; bt = b + t; }
      f by = Q[2 * a + 1], bx_ = Q[2 * a]; if (((ay > y) != (by > y)) && (x < (bx_ - ax) * (y - ay) / (by - ay) + ax)) in = !in; }
    out[i] = in ? -sqrtf(best) : sqrtf(best); if (par) par[i] = bt; }
}

/* superellipsoid with separate front/back and up/down radii; value = distance along the ray from the centre */
void egg(i32 np, const f* P, const f* c, const f* r, f n, f* out) { f in = 1 / n;
  for (i32 i = 0; i < np; i++) { f x = P[3 * i] - c[0], y = P[3 * i + 1] - c[1], z = P[3 * i + 2] - c[2]; f l = sqrtf(x * x + y * y + z * z);
    f a = fabsf(x) / (x > 0 ? r[0] : r[1]), b = fabsf(y) / r[2], d = fabsf(z) / (z > 0 ? r[3] : r[4]); f k = powf(powf(a, n) + powf(b, n) + powf(d, n), in) + 1e-6f; out[i] = l - l / k; } }

/* ---- UV rasteriser: triangle id and barycentrics of every texel centre (row 0 = v 0) ---- */
void raster(i32 nt, const f* uv, i32 W, i32 H, i32* id, f* bc, f grow) {
  for (i32 t = 0; t < nt; t++) { const f* a = uv + 6 * t; f x0 = a[0] * W, y0 = a[1] * H, x1 = a[2] * W, y1 = a[3] * H, x2 = a[4] * W, y2 = a[5] * H;
    f det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); if (fabsf(det) < 1e-9f) continue; f inv = 1 / det;
    f mnx = fminf(x0, fminf(x1, x2)) - grow, mxx = fmaxf(x0, fmaxf(x1, x2)) + grow, mny = fminf(y0, fminf(y1, y2)) - grow, mxy = fmaxf(y0, fmaxf(y1, y2)) + grow;
    i32 i0 = (i32)floorf(mnx - .5f), i1 = (i32)ceilf(mxx - .5f), j0 = (i32)floorf(mny - .5f), j1 = (i32)ceilf(mxy - .5f);
    if (i0 < 0) i0 = 0; if (j0 < 0) j0 = 0; if (i1 >= W) i1 = W - 1; if (j1 >= H) j1 = H - 1;
    f e = 1e-5f;
    for (i32 j = j0; j <= j1; j++) for (i32 i = i0; i <= i1; i++) { f px = i + .5f - x0, py = j + .5f - y0; f b = (px * (y2 - y0) - (x2 - x0) * py) * inv, c = ((x1 - x0) * py - px * (y1 - y0)) * inv, aa = 1 - b - c;
      if (aa < -e || b < -e || c < -e) continue; size_t k = (size_t)j * W + i; id[k] = t; bc[3 * k] = aa; bc[3 * k + 1] = b; bc[3 * k + 2] = c; } }
}

/* ---- BVH over triangles: ambient occlusion and closest hits ---- */
typedef struct { f lo[3], hi[3]; i32 a, n; } Node;
typedef struct { Node* nd; i32* id; const f* T; i32 nn; } Bvh;
static void bx(const Bvh* B, i32 a, i32 n, f* lo, f* hi) { for (int k = 0; k < 3; k++) { lo[k] = 1e9f; hi[k] = -1e9f; } for (i32 i = a; i < a + n; i++) { const f* t = B->T + 9 * B->id[i]; for (int q = 0; q < 9; q++) { int k = q % 3; if (t[q] < lo[k]) lo[k] = t[q]; if (t[q] > hi[k]) hi[k] = t[q]; } } }
static void build(Bvh* B, i32 me, i32 a, i32 n) { Node* N = B->nd + me; bx(B, a, n, N->lo, N->hi); if (n <= 4) { N->a = a; N->n = n; return; }
  int ax = 0; f best = -1; f cl[3] = {1e9f, 1e9f, 1e9f}, ch[3] = {-1e9f, -1e9f, -1e9f};
  for (i32 i = a; i < a + n; i++) { const f* t = B->T + 9 * B->id[i]; for (int k = 0; k < 3; k++) { f c = t[k] + t[3 + k] + t[6 + k]; if (c < cl[k]) cl[k] = c; if (c > ch[k]) ch[k] = c; } }
  for (int k = 0; k < 3; k++) if (ch[k] - cl[k] > best) { best = ch[k] - cl[k]; ax = k; }
  f mid = .5f * (cl[ax] + ch[ax]); i32 i = a, j = a + n - 1; while (i <= j) { const f* t = B->T + 9 * B->id[i]; if (t[ax] + t[3 + ax] + t[6 + ax] < mid) i++; else { i32 q = B->id[i]; B->id[i] = B->id[j]; B->id[j] = q; j--; } }
  i32 l = i - a; if (l == 0 || l == n) l = n / 2; i32 c = B->nn; B->nn += 2; B->nd[me].a = c; B->nd[me].n = 0; build(B, c, a, l); build(B, c + 1, a + l, n - l); }
void* bvh_new(i32 nt, const f* T) { Bvh* B = malloc(sizeof(Bvh)); f* t = malloc(sizeof(f) * 9 * nt); memcpy(t, T, sizeof(f) * 9 * nt); B->T = t; B->id = malloc(4 * nt); for (i32 i = 0; i < nt; i++) B->id[i] = i; B->nd = malloc(sizeof(Node) * (2 * nt + 2)); B->nn = 1; build(B, 0, 0, nt); return B; }
void bvh_free(void* b) { Bvh* B = b; free((void*)B->T); free(B->id); free(B->nd); free(B); }
static i32 cast(const Bvh* B, const f* o, const f* d, f tmax, f* th, f* side) { i32 st[64]; int sp = 0; st[sp++] = 0; i32 hit = -1; f id[3]; for (int k = 0; k < 3; k++) id[k] = 1 / (fabsf(d[k]) < 1e-12f ? 1e-12f : d[k]);
  while (sp) { const Node* N = B->nd + st[--sp]; f t0 = 0, t1 = tmax; for (int k = 0; k < 3; k++) { f a = (N->lo[k] - o[k]) * id[k], b = (N->hi[k] - o[k]) * id[k]; if (a > b) { f q = a; a = b; b = q; } if (a > t0) t0 = a; if (b < t1) t1 = b; } if (t0 > t1) continue;
    if (!N->n) { st[sp++] = N->a; st[sp++] = N->a + 1; continue; }
    for (i32 i = N->a; i < N->a + N->n; i++) { const f* t = B->T + 9 * B->id[i]; f e1[3] = {t[3] - t[0], t[4] - t[1], t[5] - t[2]}, e2[3] = {t[6] - t[0], t[7] - t[1], t[8] - t[2]};
      f h[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]}; f a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2]; if (fabsf(a) < 1e-14f) continue; f q = 1 / a;
      f s[3] = {o[0] - t[0], o[1] - t[1], o[2] - t[2]}; f u = q * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]); if (u < 0 || u > 1) continue; f c[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
      f v = q * (d[0] * c[0] + d[1] * c[1] + d[2] * c[2]); if (v < 0 || u + v > 1) continue; f T = q * (e2[0] * c[0] + e2[1] * c[1] + e2[2] * c[2]); if (T > 1e-6f && T < tmax) { tmax = T; hit = B->id[i]; if (side) *side = a; } } }
  if (th) *th = tmax; return hit; }
/* cosine-weighted occlusion of n points; dirs: ns unit-hemisphere samples (z up), rotated per point by an index-based angle */
void ao(void* b, i32 n, const f* P, const f* N, i32 ns, const f* dirs, f dist, f bias, f* out) { const Bvh* B = b;
  for (i32 i = 0; i < n; i++) { const f *p = P + 3 * i, *N_ = N + 3 * i; f nx = N_[0], ny = N_[1], nz = N_[2]; f sg = nz >= 0 ? 1 : -1, a = -1 / (sg + nz), bb = nx * ny * a; f T[3] = {1 + sg * nx * nx * a, sg * bb, -sg * nx}, U[3] = {bb, sg + ny * ny * a, -ny};
    f an = 6.2831853f * fmodf((f)((i * 2654435761u) >> 8) * 5.9604645e-8f, 1.f), ca = cosf(an), sa = sinf(an); f o[3] = {p[0] + nx * bias, p[1] + ny * bias, p[2] + nz * bias}; f occ = 0;
    for (i32 s = 0; s < ns; s++) { f x = dirs[3 * s] * ca - dirs[3 * s + 1] * sa, y = dirs[3 * s] * sa + dirs[3 * s + 1] * ca, z = dirs[3 * s + 2]; f d[3] = {T[0] * x + U[0] * y + nx * z, T[1] * x + U[1] * y + ny * z, T[2] * x + U[2] * y + nz * z}; f t; if (cast(B, o, d, dist, &t, 0) >= 0) occ += 1 - t / dist; }
    out[i] = 1 - occ / ns; } }
void rays(void* b, i32 n, const f* O, const f* D, f tmax, i32* hit, f* t, f* side) { for (i32 i = 0; i < n; i++) { side[i] = 0; hit[i] = cast(b, O + 3 * i, D + 3 * i, tmax, t + i, side + i); } }
'''

_lib = None


def lib():
    global _lib
    if _lib: return _lib
    h = hashlib.sha1(SRC.encode()).hexdigest()[:12]
    d = os.environ.get('RIDER_A_CACHE', os.path.join(tempfile.gettempdir(), 'rider_a_cache')); os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f'native_{h}.so')
    if not os.path.exists(so):
        c = so[:-3] + '.c'; open(c, 'w').write(SRC)
        subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC', '-o', so, c, '-lm'], check=True)
    _lib = C.CDLL(so)
    _lib.bvh_new.restype = C.c_void_p
    return _lib


F = lambda a: np.ascontiguousarray(a, dtype=np.float32)
I = lambda a: np.ascontiguousarray(a, dtype=np.int32)
ptr = lambda a: a.ctypes.data_as(C.c_void_p) if a is not None else None


def cloth(x, v, w, ij, L, al, alc, grid, thick, tri, steps, dt=1 / 600, g=(0, 0, -9.81), damp=0.002, mu=0.4, self_t=0.0, self_every=0,
          pressure=0.0, vmax=2.0, pin=None, pink=None, selfr=None):
    """Advances the cloth in place. grid = (values, origin, cell). thick: collision offset per vertex."""
    G, lo, h = grid
    par = F([dt, *g, damp, mu, 0, self_t, pressure, vmax])
    ij, L, al, alc, w = I(ij), F(L), F(al), F(alc), F(w); G = F(G); thick = F(np.broadcast_to(thick, len(x))); tri = I(tri)
    pin = F(pin) if pin is not None else None; pink = F(pink) if pink is not None else None; selfr = F(selfr if selfr is not None else x)
    lib().cloth(len(x), ptr(x), ptr(v), ptr(w), len(ij), ptr(ij), ptr(L), ptr(al), ptr(alc), ptr(G), ptr(I(G.shape)), ptr(F(lo)), C.c_float(1 / h),
                ptr(thick), len(tri), ptr(tri), ptr(pin), ptr(pink), steps, self_every, ptr(par), ptr(selfr))


def raster(uv, W, H, grow=0.0):
    """uv: (nt,3,2). Returns (tri id or -1, barycentrics), arrays of shape (H, W[,3]); row 0 is v = 0."""
    uv = F(uv).reshape(-1, 6); idm = np.full(W * H, -1, np.int32); bc = np.zeros((W * H, 3), np.float32)
    lib().raster(len(uv), ptr(uv), W, H, ptr(idm), ptr(bc), C.c_float(grow))
    return idm.reshape(H, W), bc.reshape(H, W, 3)


def poly(X, Y, Q, param=False):
    X, Y, Q = F(X), F(Y), F(Q); d = np.empty(len(X), np.float32); t = np.empty(len(X), np.float32) if param else None
    lib().poly(len(X), ptr(X), ptr(Y), len(Q), ptr(Q), ptr(d), ptr(t)); return (d, t) if param else d


def egg(P, c, r, n):
    P = F(P); o = np.empty(len(P), np.float32); lib().egg(len(P), ptr(P), ptr(F(c)), ptr(F(r)), C.c_float(n), ptr(o)); return o


def sweep(P, C_, T, U, W, R, ds):
    P = F(P); n = len(P); o = [np.empty(n, np.float32) for _ in range(4)]
    lib().sweep(n, ptr(P), len(C_), ptr(C_), ptr(T), ptr(U), ptr(W), ptr(R), C.c_float(ds), *[ptr(a) for a in o]); return o


class BVH:
    def __init__(self, V, T):
        self.T = F(np.asarray(V)[np.asarray(T)].reshape(-1, 9)); self.h = C.c_void_p(lib().bvh_new(len(self.T), ptr(self.T)))

    def ao(self, P, N, ns=64, dist=0.06, bias=0.0008):
        i = np.arange(ns) + 0.5; r = np.sqrt(i / ns); a = np.pi * (1 + 5 ** .5) * i
        D = F(np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)); P, N = F(P), F(N); out = np.ones(len(P), np.float32)
        lib().ao(self.h, len(P), ptr(P), ptr(N), ns, ptr(D), C.c_float(dist), C.c_float(bias), ptr(out)); return out

    def cast(self, O, D, tmax=10.0):
        O, D = F(O), F(D); n = len(O); hit = np.empty(n, np.int32); t = np.empty(n, np.float32); s = np.empty(n, np.float32)
        lib().rays(self.h, n, ptr(O), ptr(D), C.c_float(tmax), ptr(hit), ptr(t), ptr(s)); return hit, t, s

    def __del__(self):
        try: lib().bvh_free(self.h)
        except Exception: pass
