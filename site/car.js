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
function tightest(p) {                    // smallest bend radius
  let worst = 0; const n = p.length;
  for (let i = 0; i < n; i++) {
    const a = p[(i + n - 1) % n], b = p[i], c = p[(i + 1) % n];
    const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - b[0], vy = c[1] - b[1];
    const m = Math.hypot(ux, uy) * Math.hypot(vx, vy) * Math.hypot(c[0] - a[0], c[1] - a[1]);
    worst = Math.max(worst, m ? Math.abs(2 * (ux * vy - uy * vx) / m) : Infinity);
  }
  return 1 / worst;
}
function trackFromDrawing(points, T) {
  const small = { error: "That loop is too small for the car. Draw a bigger one." };
  if (points.length < 3) return small;
  let r = evenly(points, T.points);
  if (r.length < 130) return small;
  for (let i = 1; i <= 500; i++) {        // smooth out the shaky hand, then only as much as needed
    const p = r.points, n = p.length;
    r.points = p.map((q, k) => [0, 1].map(j => (p[(k + n - 1) % n][j] + 2 * q[j] + p[(k + 1) % n][j]) / 4));
    if (i % 10) continue;
    r = evenly(r.points, T.points);
    if (i >= 20 && tightest(r.points) >= T.min_radius) break;
  }
  if (r.length < 130) return small;
  const p = r.points, n = p.length, gap = r.length / n;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    if (Math.min(j - i, n - j + i) * gap > 16 && Math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1]) < T.width + 2)
      return { error: "The road would cross or touch itself. Leave more space between its sides." };
  }
  if (tightest(p) < T.min_radius) return { error: "One bend is too tight for the car. Try rounder corners." };
  return { center: p };
}
if (typeof module !== "undefined") module.exports = { buildTrack, newCar, sense, think, rule, step, trackFromDrawing };
