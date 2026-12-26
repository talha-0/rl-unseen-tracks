// JavaScript copy of rl/track.py, rl/env.py and rl/policy.py. tests/test_browser.py
// checks that it drives the same laps as the Python version.
function buildTrack(center, width, mirror) {
  const c = center.map(p => [p[0], mirror ? -p[1] : p[1]]), n = c.length;
  let length = 0;
  for (let i = 0; i < n; i++) { const q = c[(i + 1) % n]; length += Math.hypot(q[0] - c[i][0], q[1] - c[i][1]); }
  const tangent = [], normal = [], left = [], right = [];
  for (let i = 0; i < n; i++) {
    const a = c[(i + n - 1) % n], b = c[(i + 1) % n], dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy);
    tangent.push([dx / l, dy / l]); normal.push([-dy / l, dx / l]);
    left.push([c[i][0] - dy / l * width / 2, c[i][1] + dx / l * width / 2]);
    right.push([c[i][0] + dy / l * width / 2, c[i][1] - dx / l * width / 2]);
  }
  return { center: c, tangent, normal, left, right, length, width };
}
function ray(t, x, y, angle, max) {
  const dx = Math.cos(angle), dy = Math.sin(angle); let best = max;
  for (const w of [t.left, t.right]) for (let k = 0; k < w.length; k++) {
    const a = w[k], b = w[(k + 1) % w.length], ax = a[0] - x, ay = a[1] - y, ex = b[0] - a[0], ey = b[1] - a[1];
    const den = dx * ey - dy * ex; if (den === 0) continue;
    const s = (ax * ey - ay * ex) / den; if (s < 0 || s >= best) continue;
    const u = (ax * dy - ay * dx) / den; if (u >= 0 && u <= 1) best = s;
  }
  return best;
}
function newCar(t) {
  return { x: t.center[0][0], y: t.center[0][1], h: Math.atan2(t.tangent[0][1], t.tangent[0][0]), progress: 0, steps: 0, state: "driving", trail: [[t.center[0][0], t.center[0][1]]] };
}
function sense(t, car, C) { return [Math.PI / 4, 0, -Math.PI / 4].map(a => ray(t, car.x, car.y, car.h + a, C.sensor_max)); }
function think(net, d, C) {               // the network's three probabilities
  const x = d.map(v => v / C.sensor_max);
  const h = net.b1.map((b, i) => Math.tanh(b + net.w1[i][0] * x[0] + net.w1[i][1] * x[1] + net.w1[i][2] * x[2]));
  const o = net.b2.map((b, i) => b + net.w2[i].reduce((s, w, j) => s + w * h[j], 0));
  const m = Math.max(...o), e = o.map(v => Math.exp(v - m)), s = e[0] + e[1] + e[2];
  return e.map(v => v / s);
}
function rule(d, threshold) { const k = d[0] - d[2]; return k > threshold ? 0 : k < -threshold ? 2 : 1; }
function step(t, car, action, C) {
  car.h += [C.turn, 0, -C.turn][action];
  car.x += C.speed * C.dt * Math.cos(car.h); car.y += C.speed * C.dt * Math.sin(car.h); car.steps++;
  let best = Infinity, i = 0;
  t.center.forEach((p, k) => { const d = (car.x - p[0]) ** 2 + (car.y - p[1]) ** 2; if (d < best) { best = d; i = k; } });
  const ox = car.x - t.center[i][0], oy = car.y - t.center[i][1], L = t.length;
  const side = ox * t.normal[i][0] + oy * t.normal[i][1];
  const along = i * L / t.center.length + ox * t.tangent[i][0] + oy * t.tangent[i][1];
  const m = along - car.progress + L / 2;
  car.progress += m - Math.floor(m / L) * L - L / 2;
  car.trail.push([car.x, car.y]);
  if (Math.abs(side) > t.width / 2 - C.radius) car.state = "crashed";
  else if (car.progress >= L) car.state = "finished";
}
// Turn a hand-drawn loop into a centre line the car can physically follow, using the
// same limits as the training tracks. Returns {center} or {error}.
function evenly(p, n) {
  const q = p.concat([p[0]]), s = [0];
  for (let i = 1; i < q.length; i++) s.push(s[i - 1] + Math.hypot(q[i][0] - q[i - 1][0], q[i][1] - q[i - 1][1]));
  const L = s[s.length - 1], out = []; let k = 0;
  for (let i = 0; i < n; i++) {
    const at = L * i / n; while (k < q.length - 2 && s[k + 1] <= at) k++;
    const f = s[k + 1] > s[k] ? (at - s[k]) / (s[k + 1] - s[k]) : 0;
    out.push([q[k][0] + f * (q[k + 1][0] - q[k][0]), q[k][1] + f * (q[k + 1][1] - q[k][1])]);
  }
  return { points: out, length: L };
}
function bends(p) { const n = p.length; return p.map((b, i) => tightest3(p[(i + n - 1) % n], b, p[(i + 1) % n])); }
function tightest3(a, b, c) {             // bend radius at b
  const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - b[0], vy = c[1] - b[1];
  const m = Math.hypot(ux, uy) * Math.hypot(vx, vy) * Math.hypot(c[0] - a[0], c[1] - a[1]);
  const k = m ? Math.abs(2 * (ux * vy - uy * vx) / m) : Infinity;
  return k ? 1 / k : Infinity;
}
function crowded(p, length, room) {       // places where two parts of the road would touch
  const n = p.length, gap = length / n, out = new Set();
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++)
    if (Math.min(j - i, n - j + i) * gap > Math.PI * room / 2 + 2 && Math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1]) < room) { out.add(i); out.add(j); }
  return out;
}
// Rounding cuts corners more than it has to. Nudge the road back toward the drawn line,
// keeping a nudge only if every bend stays drivable and the road keeps clear of itself.
function hug(r, drawn, T) {
  const limit = T.draw_radius * 1.02, room = T.width + 1, SKIP = 4;
  let p = r.points.map(q => q.slice()), good = r.points;
  const n = p.length, spare = Array.from({ length: 60 }, () => [0, 0]);
  const settle = () => {                   // keep this version only if it is drivable
    const e = evenly(p, n);
    if (Math.min(...bends(e.points)) >= T.draw_radius && !crowded(e.points, e.length, T.width + 1).size) good = e.points;
    return e;
  };
  let length = r.length;
  for (let sweep = 0; sweep < 40; sweep++) {
    const gap = length / n, far = Math.PI * room / 2 + 2, sum = p.map(() => [0, 0, 0]);
    for (const d of drawn) {               // which part of the road is closest to each drawn point
      let best = Infinity, w = 0;
      for (let i = 0; i < n; i++) { const m = (d[0] - p[i][0]) ** 2 + (d[1] - p[i][1]) ** 2; if (m < best) { best = m; w = i; } }
      sum[w][0] += d[0]; sum[w][1] += d[1]; sum[w][2]++;
    }
    let any = false;
    for (let i = 0; i < n; i++) {
      if (!sum[i][2]) continue;
      const dx = sum[i][0] / sum[i][2] - p[i][0], dy = sum[i][1] / sum[i][2] - p[i][1], off = Math.hypot(dx, dy);
      if (off < 0.8) continue;
      tries: for (const go of [1.5, 0.5]) for (const w of [24, 14, 8]) {
        const size = Math.min(go, off) / off, id = k => (i + k + n) % n;
        for (let k = -w; k <= w; k++) { const q = p[id(k)], f = size * (1 + Math.cos(Math.PI * k / (w + 1))) / 2; spare[k + w][0] = q[0]; spare[k + w][1] = q[1]; q[0] += f * dx; q[1] += f * dy; }
        let ok = true;
        for (let k = -w - 1; ok && k <= w + 1; k++) ok = tightest3(p[id(k - 1)], p[id(k)], p[id(k + 1)]) >= limit;
        for (let k = -w; ok && k <= w; k += SKIP) { const j = id(k), q = p[j];
          for (let m = 0; m < n; m += SKIP) { const a = Math.abs(m - j); if (Math.min(a, n - a) * gap > far && Math.hypot(p[m][0] - q[0], p[m][1] - q[1]) < room + 0.5) { ok = false; break; } } }
        if (ok) { any = true; break tries; }
        for (let k = -w; k <= w; k++) { p[id(k)][0] = spare[k + w][0]; p[id(k)][1] = spare[k + w][1]; }
      }
    }
    const e = settle(); p = e.points.map(q => q.slice()); length = e.length;
    if (!any) break;
  }
  p = good;                                // take out the small wobbles the nudges leave
  for (let i = 0; i < 40; i++) p = p.map((q, k) => [0, 1].map(j => (p[(k + n - 1) % n][j] + 2 * q[j] + p[(k + 1) % n][j]) / 4));
  settle();
  return good;
}
function trackFromDrawing(points, T) {
  const small = { error: "That loop is too small for the car. Draw a bigger one." };
  if (points.length < 3) return small;
  let r = evenly(points, T.points);
  if (r.length < 130) return small;
  const count = L => Math.max(T.points, Math.min(1000, Math.round(L)));
  const blend = (p, on) => p.map((q, k) => on[k] ? [0, 1].map(j => (p[(k + p.length - 1) % p.length][j] + 2 * q[j] + p[(k + 1) % p.length][j]) / 4) : q);
  r = evenly(points, count(r.length));
  for (let i = 0; i < 4; i++) r.points = blend(r.points, r.points.map(() => true));   // a shaky hand
  // Round only the places the car could not take, and leave the rest as drawn.
  const reach = 3, drawn = r.points;
  for (let round = 0; round < 1500; round++) {
    r = evenly(r.points, count(r.length));
    if (r.length < 130) return small;
    const n = r.points.length, bad = bends(r.points).map(v => v < T.draw_radius);
    if (round % 10 === 0 || !bad.includes(true)) for (const k of crowded(r.points, r.length, T.width + 1)) bad[k] = true;
    if (!bad.includes(true)) return { center: hug(r, drawn, T) };
    const on = bad.map((_, k) => { for (let d = -reach; d <= reach; d++) if (bad[(k + d + n) % n]) return true; return false; });
    for (let i = 0; i < 3; i++) r.points = blend(r.points, on);
  }
  return { error: "The road would cross or touch itself. Leave more space between its sides." };
}
if (typeof module !== "undefined") module.exports = { buildTrack, newCar, sense, think, rule, step, trackFromDrawing };
