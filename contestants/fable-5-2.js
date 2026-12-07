// ============================================================================
// Fable tank AI: "replay the engine, then choose"
//
// Overall strategy
//  * The engine's rules are replicated inside the AI. Bullets are traced
//    exactly (flat faces and rounded wall corners) for their whole life and
//    cached per bullet id; my own tank is stepped with the engine's turn /
//    move / push-out-of-walls order.
//  * Dodging is model-predictive: every frame a set of short plans (the
//    preferred behaviour, the previous dodge, stand still, "face direction X
//    and drive" forwards or backwards, arcs) is simulated 100 frames ahead
//    against every bullet on the field (mine included) and against "virtual"
//    bullets along the guns of nearby enemies; the first command of the
//    cheapest surviving plan is executed.
//  * Shooting: candidate angles (direct and lead solutions, plus a rolling
//    full-circle sweep that finds bank shots) are scored by tracing the shot
//    and testing it against 13 predicted enemy behaviours (keep going, stop,
//    chase me, forward, back, eight escape directions). The score becomes a
//    hit chance that trusts only short flights and boxed-in targets once an
//    enemy has shown that it dodges. The surer the shot, the fewer spare
//    bullets it needs: the last bullets are kept for the close exchange.
//    A shot is never fired if my own bullet would trap me (the dodge planner
//    is re-run with the new bullet in play).
//  * Movement: BFS over the cell graph. The tank always goes after the nearest
//    opponent (duels and free-for-all alike); once it has a line of sight at
//    short range it charges to point-blank range, where a shot cannot be
//    dodged, unless the enemy's loaded gun is pointing at it (then it stands
//    and shoots). With no bullet left it backs off to the safest cell.
// ============================================================================
var PI = Math.PI, TAU = PI * 2;

// ---- rules (defaults from the brief; replaced by obs.rules on the first frame)
var CELL = 64, COLS = 10, ROWS = 7, FW = 640, FH = 448, DT = 1 / 60;
var TR = 13, TR2 = 169, BR = 3, HITR = 16, HIT2 = 256, MUZ = 17;
var SPD = 92 / 60, RSPD = 62 / 60, TURN = 3.4 / 60, BSTEP = 185 / 60;
var LIFE = 330, MAXB = 5, SAFE_FR = 7, CD_FR = 20, ROUND_FR = 4800;
var EPS = 1e-9;

// ---- tuning
var KH = 100;              // frames of enemy behaviour prediction
var NH = 13;               // number of behaviour hypotheses per enemy
var KS = 140;              // frames a candidate shot is followed during the sweep
var NA = 240;              // sweep directions over the full circle
var SWEEP_PER_FRAME = 24;
var AEPS = 0.012;          // angular jitter used to reject knife-edge shots
var HPLAN = 100;           // dodge horizon (frames)
var SOFTR = 23;            // soft keep-away radius from bullet paths
var DEATH = 1e5;

var G = null;              // per-round state (also kept in mem)

function wrap(a) { while (a > PI) a -= TAU; while (a < -PI) a += TAU; return a; }
function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

function initRules(r) {
  if (!r) return;
  DT = r.dt > 0 ? r.dt : 1 / 60;
  if (r.cell > 0) CELL = r.cell;
  if (r.cols > 0) COLS = r.cols | 0;
  if (r.rows > 0) ROWS = r.rows | 0;
  FW = r.width > 0 ? r.width : CELL * COLS; FH = r.height > 0 ? r.height : CELL * ROWS;
  if (r.tankRadius > 0) TR = r.tankRadius;
  TR2 = TR * TR;
  if (r.bulletRadius > 0) BR = r.bulletRadius;
  HITR = r.hitRadius > 0 ? r.hitRadius : TR + BR; HIT2 = HITR * HITR;
  if (r.muzzle > 0) MUZ = r.muzzle;
  if (r.speed > 0) SPD = r.speed * DT;
  if (r.reverseSpeed > 0) RSPD = r.reverseSpeed * DT;
  if (r.turnRate > 0) TURN = r.turnRate * DT;
  if (r.bulletSpeed > 0) BSTEP = r.bulletSpeed * DT;
  if (r.bulletLife > 0) LIFE = Math.round(r.bulletLife / DT);
  if (r.maxBullets > 0) MAXB = r.maxBullets | 0;
  if (r.selfSafe > 0) SAFE_FR = Math.floor(r.selfSafe / DT + 1e-6);
  if (r.fireCooldown > 0) CD_FR = Math.ceil(r.fireCooldown / DT - 1e-6);
  if (r.roundTime > 0) ROUND_FR = Math.round(r.roundTime / DT);
  SOFTR = HITR + 7;
}

// ---------------------------------------------------------------- map
var nW = 0, wx0, wy0, wx1, wy1, gx0, gy0, gx1, gy1;
var NC = 70, copen, cdist, cnext, tankWalls;

function buildMap(obs) {
  var ws = (obs.walls && obs.walls.length) ? obs.walls : [];
  var i, n = 0, L = ws.length;
  wx0 = new Float64Array(L); wy0 = new Float64Array(L); wx1 = new Float64Array(L); wy1 = new Float64Array(L);
  gx0 = new Float64Array(L); gy0 = new Float64Array(L); gx1 = new Float64Array(L); gy1 = new Float64Array(L);
  for (i = 0; i < L; i++) {
    var w = ws[i];
    if (!w || !(w.x1 >= w.x0) || !(w.y1 >= w.y0)) continue;
    wx0[n] = w.x0; wy0[n] = w.y0; wx1[n] = w.x1; wy1[n] = w.y1;
    gx0[n] = w.x0 - BR; gy0[n] = w.y0 - BR; gx1[n] = w.x1 + BR; gy1[n] = w.y1 + BR;
    n++;
  }
  nW = n;
  NC = COLS * ROWS;
  copen = new Uint8Array(NC);
  var op = obs.open, r, c;
  for (r = 0; r < ROWS; r++) for (c = 0; c < COLS; c++) {
    var m = (op && op[r] && typeof op[r][c] === 'number') ? (op[r][c] & 15) : 0;
    if (c === COLS - 1) m &= ~1;
    if (r === ROWS - 1) m &= ~2;
    if (c === 0) m &= ~4;
    if (r === 0) m &= ~8;
    copen[r * COLS + c] = m;
  }
  // all-pairs BFS: cdist[a*NC+b] = cells from a to b, cnext[a*NC+b] = next cell on the way
  cdist = new Int16Array(NC * NC); cnext = new Int16Array(NC * NC);
  for (i = 0; i < NC * NC; i++) { cdist[i] = 999; cnext[i] = -1; }
  var q = new Int16Array(NC + 1);
  for (var t = 0; t < NC; t++) {
    var qh = 0, qt = 0;
    q[qt++] = t; cdist[t * NC + t] = 0; cnext[t * NC + t] = t;
    while (qh < qt) {
      var u = q[qh++], du = cdist[u * NC + t], mu = copen[u];
      for (var k = 0; k < 4; k++) {
        if (!(mu & (1 << k))) continue;
        var v = u + (k === 0 ? 1 : k === 1 ? COLS : k === 2 ? -1 : -COLS);
        if (v < 0 || v >= NC) continue;
        if (cdist[v * NC + t] > du + 1) { cdist[v * NC + t] = du + 1; cnext[v * NC + t] = u; q[qt++] = v; }
      }
    }
  }
  // walls a tank standing in each cell can touch (kept in obs.walls order)
  tankWalls = [];
  var reach = (TR + 8) * (TR + 8);
  for (var ci = 0; ci < NC; ci++) {
    var cx0 = (ci % COLS) * CELL, cy0 = ((ci / COLS) | 0) * CELL, cx1 = cx0 + CELL, cy1 = cy0 + CELL;
    var lst = [];
    for (i = 0; i < nW; i++) {
      var ddx = wx0[i] > cx1 ? wx0[i] - cx1 : (wx1[i] < cx0 ? cx0 - wx1[i] : 0);
      var ddy = wy0[i] > cy1 ? wy0[i] - cy1 : (wy1[i] < cy0 ? cy0 - wy1[i] : 0);
      if (ddx * ddx + ddy * ddy < reach) lst.push(i);
    }
    tankWalls.push(lst);
  }
}

function cellOf(x, y) {
  var c = (x / CELL) | 0, r = (y / CELL) | 0;
  if (c < 0) c = 0; else if (c >= COLS) c = COLS - 1;
  if (r < 0) r = 0; else if (r >= ROWS) r = ROWS - 1;
  return r * COLS + c;
}
function cellX(i) { return (i % COLS) * CELL + CELL / 2; }
function cellY(i) { return ((i / COLS) | 0) * CELL + CELL / 2; }

// Can a tank-wide straight line be driven from (x0,y0) to (x1,y1)?
function tankLineClear(x0, y0, x1, y1, grow) {
  var dx = x1 - x0, dy = y1 - y0;
  for (var i = 0; i < nW; i++) {
    var X0 = wx0[i] - grow, X1 = wx1[i] + grow, Y0 = wy0[i] - grow, Y1 = wy1[i] + grow;
    var t0 = 0, t1 = 1, a, b, t;
    if (dx > 1e-12 || dx < -1e-12) {
      a = (X0 - x0) / dx; b = (X1 - x0) / dx;
      if (a > b) { t = a; a = b; b = t; }
      if (a > t0) t0 = a;
      if (b < t1) t1 = b;
    } else if (x0 <= X0 || x0 >= X1) continue;
    if (t0 > t1) continue;
    if (dy > 1e-12 || dy < -1e-12) {
      a = (Y0 - y0) / dy; b = (Y1 - y0) / dy;
      if (a > b) { t = a; a = b; b = t; }
      if (a > t0) t0 = a;
      if (b < t1) t1 = b;
    } else if (y0 <= Y0 || y0 >= Y1) continue;
    if (t0 <= t1) return false;
  }
  return true;
}

// ---------------------------------------------------------------- bullets
// First contact of a ray (unit direction) with the walls grown by the bullet
// radius, corners rounded. Result in rcT / rcNx / rcNy.
var rcT = 0, rcNx = 0, rcNy = 0;
function castRay(px, py, dx, dy, maxT) {
  var best = maxT, hit = false, bnx = 0, bny = 0;
  for (var i = 0; i < nW; i++) {
    var X0 = gx0[i], X1 = gx1[i], Y0 = gy0[i], Y1 = gy1[i];
    var tx0, tx1, ty0, ty1;
    if (dx > 0) { if (px >= X1) continue; tx0 = (X0 - px) / dx; if (tx0 >= best) continue; tx1 = (X1 - px) / dx; }
    else if (dx < 0) { if (px <= X0) continue; tx0 = (X1 - px) / dx; if (tx0 >= best) continue; tx1 = (X0 - px) / dx; }
    else { if (px <= X0 || px >= X1) continue; tx0 = -Infinity; tx1 = Infinity; }
    if (dy > 0) { if (py >= Y1) continue; ty0 = (Y0 - py) / dy; if (ty0 >= best) continue; ty1 = (Y1 - py) / dy; }
    else if (dy < 0) { if (py <= Y0) continue; ty0 = (Y1 - py) / dy; if (ty0 >= best) continue; ty1 = (Y0 - py) / dy; }
    else { if (py <= Y0 || py >= Y1) continue; ty0 = -Infinity; ty1 = Infinity; }
    var tEnter = tx0 > ty0 ? tx0 : ty0, tExit = tx1 < ty1 ? tx1 : ty1;
    if (tEnter > tExit || tExit <= EPS) continue;
    var cx, cy;
    if (tEnter >= -EPS) {
      if (tx0 > ty0) {            // enters through an x face
        var qy = py + dy * tEnter;
        if (qy >= wy0[i] && qy <= wy1[i]) { best = tEnter > 0 ? tEnter : 0; bnx = dx > 0 ? -1 : 1; bny = 0; hit = true; continue; }
        cx = dx > 0 ? wx0[i] : wx1[i]; cy = qy < wy0[i] ? wy0[i] : wy1[i];
      } else {                    // enters through a y face
        var qx = px + dx * tEnter;
        if (qx >= wx0[i] && qx <= wx1[i]) { best = tEnter > 0 ? tEnter : 0; bnx = 0; bny = dy > 0 ? -1 : 1; hit = true; continue; }
        cy = dy > 0 ? wy0[i] : wy1[i]; cx = qx < wx0[i] ? wx0[i] : wx1[i];
      }
    } else {                      // starts inside the grown box: only a corner zone is legal
      if (px < wx0[i]) cx = wx0[i]; else if (px > wx1[i]) cx = wx1[i]; else continue;
      if (py < wy0[i]) cy = wy0[i]; else if (py > wy1[i]) cy = wy1[i]; else continue;
    }
    var ox = px - cx, oy = py - cy;
    var b = ox * dx + oy * dy;
    if (b >= 0) continue;
    var c = ox * ox + oy * oy - BR * BR;
    var disc = b * b - c;
    if (disc < 0) continue;
    var t = -b - Math.sqrt(disc);
    if (t < -EPS) continue;
    if (t < 0) t = 0;
    if (t >= best) continue;
    best = t; bnx = (ox + dx * t) / BR; bny = (oy + dy * t) / BR; hit = true;
  }
  rcT = best; rcNx = bnx; rcNy = bny;
  return hit;
}

// Trace a bullet's polyline (vertices at bounces) for a total length L.
var MAXV = 160;
var PVX = new Float64Array(MAXV), PVY = new Float64Array(MAXV), PVS = new Float64Array(MAXV);
var pvCorner = 1e9;        // path length at which the trace first glances off a rounded wall corner
function tracePath(x, y, dx, dy, L) {
  var n = 1, s = 0, guard = 0;
  pvCorner = 1e9;
  PVX[0] = x; PVY[0] = y; PVS[0] = 0;
  while (s < L - 1e-9 && n < MAXV - 1) {
    if (castRay(x, y, dx, dy, L - s)) {
      x += dx * rcT; y += dy * rcT; s += rcT;
      if (rcNy === 0) dx = -dx;
      else if (rcNx === 0) dy = -dy;
      else {
        if (s < pvCorner) pvCorner = s;
        var dot = dx * rcNx + dy * rcNy;
        dx -= 2 * dot * rcNx; dy -= 2 * dot * rcNy;
        var m = Math.sqrt(dx * dx + dy * dy); dx /= m; dy /= m;
      }
      PVX[n] = x; PVY[n] = y; PVS[n] = s; n++;
      if (rcT < 1e-7) { if (++guard > 8) break; } else guard = 0;
    } else {
      x += dx * (L - s); y += dy * (L - s); s = L;
      PVX[n] = x; PVY[n] = y; PVS[n] = s; n++;
    }
  }
  return n;
}

function newTraj() {
  var cap = LIFE + 8;
  return { id: 0, owner: -1, f0: 0, o: 0, n: 0, age0: 0, virt: 0, w: 1, dr2: 0, seen: 0, stale: 0,
    X: new Float64Array(cap), Y: new Float64Array(cap), BX: new Float64Array(cap), BY: new Float64Array(cap), nb: new Uint8Array(cap) };
}

// Sample the traced polyline once per frame: X[k], Y[k] = position after k steps.
function sampleInto(T, nV, n) {
  var X = T.X, Y = T.Y, BX = T.BX, BY = T.BY, nb = T.nb;
  var vi = 0, last = nV - 1, total = PVS[last];
  X[0] = PVX[0]; Y[0] = PVY[0]; nb[0] = 0;
  for (var k = 1; k <= n; k++) {
    var s = k * BSTEP;
    if (s >= total || last < 1) { X[k] = PVX[last]; Y[k] = PVY[last]; nb[k] = 0; continue; }
    var v0 = vi;
    while (vi < last - 1 && PVS[vi + 1] <= s) vi++;
    var seg = PVS[vi + 1] - PVS[vi];
    var f = seg > 0 ? (s - PVS[vi]) / seg : 0;
    X[k] = PVX[vi] + (PVX[vi + 1] - PVX[vi]) * f;
    Y[k] = PVY[vi] + (PVY[vi + 1] - PVY[vi]) * f;
    if (vi !== v0) { nb[k] = 1; BX[k] = PVX[v0 + 1]; BY[k] = PVY[v0 + 1]; } else nb[k] = 0;
  }
  T.n = n;
}

function psd(px, py, ax, ay, bx, by) { // squared distance point - segment
  var vx = bx - ax, vy = by - ay, wx = px - ax, wy = py - ay;
  var c1 = vx * wx + vy * wy;
  if (c1 <= 0) return wx * wx + wy * wy;
  var c2 = vx * vx + vy * vy;
  if (c2 <= c1) { var ex = px - bx, ey = py - by; return ex * ex + ey * ey; }
  var t = c1 / c2, qx = wx - t * vx, qy = wy - t * vy;
  return qx * qx + qy * qy;
}
// squared distance from a point to the path a bullet travels in its k-th step
function stepDist2(T, k, px, py) {
  var X = T.X, Y = T.Y;
  if (T.nb[k]) {
    var a = psd(px, py, X[k - 1], Y[k - 1], T.BX[k], T.BY[k]);
    var b = psd(px, py, T.BX[k], T.BY[k], X[k], Y[k]);
    return a < b ? a : b;
  }
  return psd(px, py, X[k - 1], Y[k - 1], X[k], Y[k]);
}

function updateBullets(obs) {
  var bs = obs.bullets || [], f = G.frame, bmap = G.bmap, bl = G.bl, i;
  bl.length = 0;
  G.stamp++;
  for (i = 0; i < bs.length; i++) {
    var b = bs[i];
    if (!b) continue;
    var T = bmap.get(b.id);
    if (T) {
      var k = f - T.f0;
      // prediction and reality disagree: trace this bullet again
      if (k < 0 || k > T.n || Math.abs(T.X[k] - b.x) + Math.abs(T.Y[k] - b.y) > 1e-3) T.stale = 1;
    }
    if (!T || T.stale) {
      if (!T) { T = G.pool.pop() || newTraj(); bmap.set(b.id, T); }
      var sp = Math.sqrt(b.vx * b.vx + b.vy * b.vy);
      var done = Math.round((b.age || 0) / DT);
      var rem = LIFE - done + 1;
      if (rem < 1) rem = 1; else if (rem > LIFE + 1) rem = LIFE + 1;
      var nV;
      if (sp > 1e-9) nV = tracePath(b.x, b.y, b.vx / sp, b.vy / sp, rem * BSTEP);
      else { PVX[0] = b.x; PVY[0] = b.y; PVS[0] = 0; nV = 1; }
      sampleInto(T, nV, rem);
      T.id = b.id; T.owner = b.owner; T.f0 = f; T.age0 = done; T.virt = 0; T.w = 1; T.stale = 0;
      T.dr2 = (HITR + 1.5) * (HITR + 1.5);
    }
    T.o = f - T.f0; T.seen = G.stamp;
    bl.push(T);
  }
  if (bmap.size > bl.length) {
    var st = G.stamp, pool = G.pool;
    bmap.forEach(function (T2, id) { if (T2.seen !== st) { bmap.delete(id); pool.push(T2); } });
  }
}

// ---------------------------------------------------------------- tank model
var sx = 0, sy = 0, sa = 0, sc = 1, ss = 0, saC = NaN;
function simStep(mv, tr) {
  if (tr !== 0) { sa += tr * TURN; if (sa > PI) sa -= TAU; else if (sa < -PI) sa += TAU; }
  if (mv === 0) return;
  if (sa !== saC) { sc = Math.cos(sa); ss = Math.sin(sa); saC = sa; }
  var d = mv > 0 ? mv * SPD : mv * RSPD;
  sx += sc * d; sy += ss * d;
  var c = (sx / CELL) | 0, r = (sy / CELL) | 0;
  if (c < 0) c = 0; else if (c >= COLS) c = COLS - 1;
  if (r < 0) r = 0; else if (r >= ROWS) r = ROWS - 1;
  var list = tankWalls[r * COLS + c], ln = list.length;
  for (var pass = 0; pass < 2; pass++) {
    var moved = false;
    for (var q = 0; q < ln; q++) {
      var i = list[q];
      var qx = sx < wx0[i] ? wx0[i] : (sx > wx1[i] ? wx1[i] : sx);
      var qy = sy < wy0[i] ? wy0[i] : (sy > wy1[i] ? wy1[i] : sy);
      var ddx = sx - qx, ddy = sy - qy, d2 = ddx * ddx + ddy * ddy;
      if (d2 < TR2) {
        if (d2 > 0) { var k = TR / Math.sqrt(d2); sx = qx + ddx * k; sy = qy + ddy * k; }
        else {
          var dl = sx - wx0[i], dr = wx1[i] - sx, du = sy - wy0[i], dd = wy1[i] - sy;
          var mn = Math.min(dl, dr, du, dd);
          if (mn === dl) sx = wx0[i] - TR; else if (mn === dr) sx = wx1[i] + TR; else if (mn === du) sy = wy0[i] - TR; else sy = wy1[i] + TR;
        }
        moved = true;
      }
    }
    if (!moved) break;
  }
  if (sx < TR) sx = TR; else if (sx > FW - TR) sx = FW - TR;
  if (sy < TR) sy = TR; else if (sy > FH - TR) sy = FH - TR;
}

// ---------------------------------------------------------------- enemies
function newEnemy(id) {
  var e = { id: id, x: 0, y: 0, a: 0, vx: 0, vy: 0, alive: false, seen: -9, turnEst: 0, moveEst: 0, cd: 0, nb: 0, canFire: false,
    name: '', cell: 0, cd2: 0, d: 0, ally: false, skill: 0.65, hf: -1, hx: [], hy: [], hd: new Int32Array(NH), hw: new Float64Array(NH) };
  for (var h = 0; h < NH; h++) { e.hx.push(new Float64Array(KH + 1)); e.hy.push(new Float64Array(KH + 1)); }
  return e;
}

function updateEnemies(obs) {
  var ts = obs.tanks || [], me = obs.me, i;
  G.alive.length = 0;
  for (i = 0; i < ts.length; i++) {
    var t = ts[i];
    if (!t || t.id === me.id) continue;
    var e = G.E[t.id];
    if (!e) e = G.E[t.id] = newEnemy(t.id);
    if (!t.alive) { e.alive = false; continue; }
    var da = e.seen === G.frame - 1 ? wrap(t.angle - e.a) : 0;
    e.turnEst = clamp(da / TURN, -1, 1);
    if (Math.abs(e.turnEst) < 0.05) e.turnEst = 0;
    var fwd = (t.vx * Math.cos(t.angle) + t.vy * Math.sin(t.angle)) * DT;
    e.moveEst = fwd >= 0 ? Math.min(1, fwd / SPD) : Math.max(-1, fwd / RSPD);
    if (Math.abs(e.moveEst) < 0.05) e.moveEst = 0;
    e.x = t.x; e.y = t.y; e.a = t.angle; e.vx = t.vx; e.vy = t.vy; e.alive = true; e.seen = G.frame;
    e.cd = t.cooldown || 0; e.nb = t.bullets || 0; e.canFire = !!t.canFire; e.name = t.name;
    e.cell = cellOf(t.x, t.y);
    e.cd2 = cdist[G.myCell * NC + e.cell];
    e.d = Math.sqrt((t.x - me.x) * (t.x - me.x) + (t.y - me.y) * (t.y - me.y));
    e.ally = !G.duel && t.name === me.name;
    G.alive.push(e);
  }
}

// Predicted behaviours of one enemy: 0 keep doing the same, 1 stop, 2 chase me,
// 3 straight ahead, 4 straight back, 5.. escape along 8 compass directions.
function simHyp(e, h, kind, ang) {
  var HX = e.hx[h], HY = e.hy[h], k;
  sx = e.x; sy = e.y; sa = e.a; saC = NaN;
  HX[0] = sx; HY[0] = sy;
  if (kind === 1) { for (k = 1; k <= KH; k++) { HX[k] = sx; HY[k] = sy; } return; }
  var mv = 0, tr = 0, face = 0, sign = 1, dl, ad;
  if (kind === 5) {
    if (Math.abs(wrap(ang - sa)) <= PI / 2) { face = ang; sign = 1; } else { face = wrap(ang + PI); sign = -1; }
  }
  var myC = G.myCell;
  for (k = 1; k <= KH; k++) {
    if (kind === 0) { mv = e.moveEst; tr = k <= 10 ? e.turnEst : 0; }
    else if (kind === 3) { mv = 1; tr = 0; }
    else if (kind === 4) { mv = -1; tr = 0; }
    else if (kind === 5) {
      dl = face - sa; if (dl > PI) dl -= TAU; else if (dl < -PI) dl += TAU;
      tr = dl / TURN; if (tr > 1) tr = 1; else if (tr < -1) tr = -1;
      mv = (dl < 0.5 && dl > -0.5) ? sign : 0;
    } else {
      var c = cellOf(sx, sy), tx, ty;
      if (c === myC) { tx = G.mx; ty = G.my; }
      else { var nx = cnext[c * NC + myC]; if (nx < 0) { tx = sx; ty = sy; } else { tx = cellX(nx); ty = cellY(nx); } }
      var ddx = tx - sx, ddy = ty - sy;
      if (ddx * ddx + ddy * ddy < 900) { mv = 0; tr = 0; }
      else {
        dl = wrap(Math.atan2(ddy, ddx) - sa); ad = dl < 0 ? -dl : dl;
        tr = dl / TURN; if (tr > 1) tr = 1; else if (tr < -1) tr = -1;
        mv = ad < 0.5 ? 1 : (ad < 1.1 ? 0.4 : 0);
      }
    }
    simStep(mv, tr);
    HX[k] = sx; HY[k] = sy;
  }
}

function buildHyps(e) {
  if (e.hf === G.frame) return;
  e.hf = G.frame;
  var h, b, bl = G.bl, hw = e.hw;
  simHyp(e, 0, 0, 0); simHyp(e, 1, 1, 0); simHyp(e, 2, 2, 0); simHyp(e, 3, 3, 0); simHyp(e, 4, 4, 0);
  for (h = 5; h < NH; h++) simHyp(e, h, 5, (h - 5) * PI / 4);
  hw[0] = 0.30; hw[1] = 0.12; hw[2] = 0.12; hw[3] = 0.05; hw[4] = 0.05;
  for (h = 5; h < NH; h++) hw[h] = 0.045;
  // frame at which each behaviour is already killed by a bullet on the field
  for (h = 0; h < NH; h++) {
    var hd = 99999, HX = e.hx[h], HY = e.hy[h];
    for (b = 0; b < bl.length; b++) {
      var T = bl[b], lim = T.n - T.o, j = 1;
      if (lim > KH) lim = KH;
      if (lim > hd) lim = hd;
      while (j <= lim) {
        var k = T.o + j;
        if (T.owner === e.id && T.age0 + k <= SAFE_FR) { j++; continue; }
        var d2 = stepDist2(T, k, HX[j], HY[j]);
        if (d2 < HIT2) { hd = j; break; }
        var m = ((Math.sqrt(d2) - HITR) / (BSTEP + SPD)) | 0;
        j += m > 1 ? m : 1;
      }
    }
    e.hd[h] = hd;
  }
}

// ---------------------------------------------------------------- shooting
var ST = null, NT = null;          // scratch trajectories (candidate shot / shot about to be fired)
var evTgt = -1, evT = 9999, evSelf = 9999, evTw = 9999, evPas = 0, evFrac = 0, evV = 0;

function gT(t) { var u = t / 110; return 1 / (1 + u * u); }

// Trace a shot fired from (px,py) at angle ang after `delay` frames (standing still)
// and return how much of the target's predicted behaviour it catches (0..1).
function evalShot(px, py, ang, delay, K, selfCheck) {
  evTgt = -1; evT = 9999; evSelf = 9999; evTw = 9999; evPas = 0; evFrac = 0; evV = 0;
  var dx = Math.cos(ang), dy = Math.sin(ang);
  if (castRay(px, py, dx, dy, MUZ)) return -1;            // muzzle against a wall: no shot
  var nV = tracePath(px + dx * MUZ, py + dy * MUZ, dx, dy, K * BSTEP);
  sampleInto(ST, nV, K);
  var cornerJ = pvCorner / BSTEP;                    // hits after a corner bounce are unreliable
  var best = 0, tg = G.tg, r = HITR - 1.5, r2 = r * r, close = BSTEP + SPD;
  for (var ti = 0; ti < tg.length; ti++) {
    var e = tg[ti], v = 0, tmin = 9999, wTop = 0, tTop = 9999, pas = 0, nesc = 0;
    for (var h = 0; h < NH; h++) {
      var w = e.hw[h], hdh = e.hd[h];
      if (w <= 0 || hdh <= delay) continue;
      var HX = e.hx[h], HY = e.hy[h], j = 1, hitJ = 0;
      while (j <= K) {
        var k = delay + j;
        if (k >= hdh) break;
        if (k > KH) k = KH;
        var d2 = stepDist2(ST, j, HX[k], HY[k]);
        if (d2 < r2) { hitJ = j; break; }
        var m = ((Math.sqrt(d2) - r) / close) | 0;
        j += m > 1 ? m : 1;
      }
      if (hitJ) {
        if (hitJ > cornerJ) w *= 0.3;
        v += w * gT(delay + hitJ);
        if (hitJ < tmin) tmin = hitJ;
        if (w > wTop) { wTop = w; tTop = hitJ; }
        if (hitJ > cornerJ) continue;
        if (h === 0) pas += 0.5; else if (h <= 2) pas += 0.25;
        if (h !== 2) nesc++;
      }
    }
    if (v > best) { best = v; evTgt = e.id; evT = tmin; evTw = tTop; evPas = pas; evFrac = nesc / (NH - 1); }
  }
  if (selfCheck) {
    var j2 = SAFE_FR + 1, rs = HITR + 6;
    while (j2 <= K) {
      var d3 = Math.sqrt(stepDist2(ST, j2, px, py));
      if (d3 < rs) { evSelf = j2; break; }
      var m2 = ((d3 - rs) / BSTEP) | 0;
      j2 += m2 > 1 ? m2 : 1;
    }
  }
  evV = best;
  return best;
}

// Chance that a shot connects: coverage v, frames to impact tw, share of escape
// moves covered (frac), and how well the target has dodged so far (sk).
// Good dodgers are only hit by short flights or when boxed in.
function hitProb(v, tw, frac, sk, delay) {
  // a dodger is hit when (nearly) every escape move is covered, or when the
  // flight is too short to react to
  var f3 = frac * frac * frac, pd = f3 * f3 / (1 + tw * tw / 3600);
  var quick = tw <= 5 ? 0.85 : (tw <= 7 ? 0.6 : (tw <= 9 ? 0.3 : 0));
  if (quick > 0) { var c = v / 0.4; if (c > 1) c = 1; if (quick * c > pd) pd = quick * c; }
  pd /= 1 + delay * delay / 2025;
  return (1 - sk) * v + sk * pd;
}
function shotP(px, py, ang, delay, K, selfCheck) {
  var v = evalShot(px, py, ang, delay, K, selfCheck);
  if (v <= 0) return v;
  var e = G.E[evTgt];
  return hitProb(v, evTw, evFrac, e ? e.skill : 0.65, delay);
}

function fireDelay(ang) {
  var rot = Math.ceil(Math.abs(wrap(ang - G.ma)) / TURN - 0.02);
  return rot > G.cdF ? rot : G.cdF;
}
function aimVal(ang) { return shotP(G.mx, G.my, ang, fireDelay(ang), KS, false); }
function aimRobust(ang) {
  var v = aimVal(ang);
  if (v <= 0) return v;
  var tg = evTgt, tt = evT;
  var a = aimVal(ang - AEPS), b = aimVal(ang + AEPS);
  evTgt = tg; evT = tt;
  return 0.5 * v + 0.25 * ((a > 0 ? a : 0) + (b > 0 ? b : 0));
}

function considerAim(ang, v) {
  if (v > G.aimVal) { G.aimVal = v; G.aimAng = ang; G.aimTgt = evTgt; G.aimT = evT; }
}

function aimUpdate() {
  var prevAng = G.aimAng, prevOk = G.aimVal > 0, i, v, a;
  G.aimVal = 0; G.aimTgt = -1;
  // 1. keep refining last frame's best angle
  if (prevOk) {
    var bestA = prevAng, bestV = -1;
    var vals = [];
    for (i = -2; i <= 2; i++) vals.push(aimVal(prevAng + i * AEPS));
    for (i = 1; i <= 3; i++) {
      var c = vals[i];
      if (c <= 0) continue;
      var rb = 0.5 * c + 0.25 * ((vals[i - 1] > 0 ? vals[i - 1] : 0) + (vals[i + 1] > 0 ? vals[i + 1] : 0));
      if (rb > bestV) { bestV = rb; bestA = prevAng + (i - 2) * AEPS; }
    }
    if (bestV > 0) { aimVal(bestA); considerAim(wrap(bestA), bestV); }
  }
  // 2. direct shots: at the current position, with full lead on the "keeps going"
  //    behaviour, and part-way between (covers a target that jinks back and forth)
  var tg = G.tg;
  for (var ti = 0; ti < tg.length; ti++) {
    var e = tg[ti];
    a = Math.atan2(e.y - G.my, e.x - G.mx);
    var HX = e.hx[0], HY = e.hy[0], al = a;
    for (i = 0; i < 3; i++) {
      var dl = fireDelay(al);
      var ddx = HX[Math.min(KH, dl)] - G.mx, ddy = HY[Math.min(KH, dl)] - G.my;
      var k = Math.min(KH, Math.round(dl + (Math.sqrt(ddx * ddx + ddy * ddy) - MUZ) / BSTEP));
      al = Math.atan2(HY[k] - G.my, HX[k] - G.mx);
    }
    var lead = wrap(al - a), bestL = a, bestLV = aimVal(a);
    if (Math.abs(lead) > 0.004) {
      for (i = 1; i <= 4; i++) {
        v = aimVal(a + lead * i / 4);
        if (v > bestLV) { bestLV = v; bestL = a + lead * i / 4; }
      }
    }
    if (bestLV > 0) { v = aimRobust(bestL); considerAim(wrap(bestL), v); }
  }
  // 3. rolling full-circle sweep (finds bank shots)
  var bestSw = 0, bestSwA = 0;
  for (i = 0; i < SWEEP_PER_FRAME; i++) {
    G.swPos = (G.swPos + 89) % NA;
    a = -PI + (G.swPos + 0.5) * TAU / NA;
    v = aimVal(a);
    if (v > bestSw) { bestSw = v; bestSwA = a; }
  }
  if (bestSw > 0.6 * G.aimVal && bestSw > 0.03) { v = aimRobust(bestSwA); considerAim(bestSwA, v); }
}

// How sure a shot must be, by bullets still available: the last ones are kept
// for the close-range exchange that decides most rounds.
function fireThreshold(free) {
  var th = free >= 5 ? 0.07 : (free === 4 ? 0.10 : (free === 3 ? 0.30 : (free === 2 ? 0.40 : 0.50)));
  if (!G.duel) th += 0.05;
  return th;
}

function visible(ax, ay, bx, by) {
  var dx = bx - ax, dy = by - ay, d = Math.sqrt(dx * dx + dy * dy);
  if (d < 1e-6) return true;
  return !castRay(ax, ay, dx / d, dy / d, d);
}

// ---------------------------------------------------------------- navigation
var WPX = new Float64Array(40), WPY = new Float64Array(40), WPN = 0, nwi = 0, holdR2 = 36;
var cmv = 0, ctr = 0, navSpin = 1;

function setRoute(mx, my, gx, gy, gcell, toPoint) {
  var c = cellOf(mx, my), n = 0, guard = 0;
  while (c !== gcell && guard++ < 36) {
    c = cnext[c * NC + gcell];
    if (c < 0) break;
    WPX[n] = cellX(c); WPY[n] = cellY(c); n++;
  }
  if (toPoint) { if (n > 0 && c === gcell) n--; WPX[n] = gx; WPY[n] = gy; n++; }
  else if (n === 0) { WPX[0] = cellX(gcell); WPY[0] = cellY(gcell); n = 1; }
  WPN = n;
  var first = 0;
  for (var i = Math.min(2, n - 1); i >= 1; i--) if (tankLineClear(mx, my, WPX[i], WPY[i], TR - 0.5)) { first = i; break; }
  return first;
}

// route-following controller on the simulated pose; result in cmv / ctr
function navCtl() {
  var ddx = WPX[nwi] - sx, ddy = WPY[nwi] - sy, d2 = ddx * ddx + ddy * ddy;
  while (nwi < WPN - 1 && d2 < 196) { nwi++; ddx = WPX[nwi] - sx; ddy = WPY[nwi] - sy; d2 = ddx * ddx + ddy * ddy; }
  if (nwi >= WPN - 1 && d2 < holdR2) { cmv = 0; ctr = 0; return; }
  var dl = Math.atan2(ddy, ddx) - sa;
  if (dl > PI) dl -= TAU; else if (dl < -PI) dl += TAU;
  var ad = dl < 0 ? -dl : dl;
  if (ad > 2.2 && d2 < 8100 && nwi >= WPN - 1) {
    // a short hop to a point behind me: back up instead of turning round
    var dr = dl > 0 ? dl - PI : dl + PI, adr = dr < 0 ? -dr : dr;
    ctr = dr / TURN; if (ctr > 1) ctr = 1; else if (ctr < -1) ctr = -1;
    cmv = adr < 0.5 ? -1 : 0;
    return;
  }
  if (ad > 2.75) dl = navSpin * ad;                   // nearly opposite: keep turning one way
  ctr = dl / TURN; if (ctr > 1) ctr = 1; else if (ctr < -1) ctr = -1;
  cmv = ad < 0.5 ? 1 : (ad < 1.2 ? 0.35 : 0);
}

function pathLen(x, y) { // rough remaining distance to the route's goal
  var c = cellOf(x, y), gc = G.goalCell, d = cdist[c * NC + gc];
  if (d === 0 || d >= 999) { var ax = G.goalX - x, ay = G.goalY - y; return Math.sqrt(ax * ax + ay * ay); }
  var nx = cnext[c * NC + gc], bx = cellX(nx) - x, by = cellY(nx) - y;
  return Math.sqrt(bx * bx + by * by) + (d - 1) * CELL;
}

function safestCell() {
  var best = G.safeCell >= 0 ? G.safeCell : G.myCell, bestS = 1e9, cur = 1e9, al = G.alive;
  for (var c = 0; c < NC; c++) {
    var myd = cdist[G.myCell * NC + c];
    if (myd >= 999) continue;
    var s = 0.12 * myd;
    for (var i = 0; i < al.length; i++) {
      var d = cdist[al[i].cell * NC + c];
      s += 30 / ((1 + d) * (1 + d));
      if (d < myd) s += 0.6;               // an enemy gets there first
    }
    var m = copen[c], deg = (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1);
    if (deg <= 1) s += 3; else if (deg >= 3) s -= 0.4;
    if (c === G.safeCell) cur = s;
    if (s < bestS) { bestS = s; best = c; }
  }
  if (G.safeCell >= 0 && cur < bestS + 0.8) return G.safeCell;
  return best;
}

// ---------------------------------------------------------------- dodge planner
var NCAND = 0, MAXC = 128;
var CT = new Int8Array(MAXC), CA = new Float64Array(MAXC), CM = new Float64Array(MAXC), CD = new Int16Array(MAXC), CTr = new Float64Array(MAXC);
var RL = [], RJ0 = new Int32Array(96), RNC = new Int32Array(96), RMin = new Float64Array(96), RFlag = new Uint8Array(96), RLn = 0;
var c1mv = 0, c1tr = 0, c1x = 0, c1y = 0, c1a = 0, cex = 0, cey = 0, cea = 0, cDeath = 0, cDur = 0;
var VPEN = 60, SOFTW = 40, ACCEPT = 14, HYST = 7, VLEN = 36;

function addRel(T, x0, y0, t0, H) {
  if (RLn >= 96) return;
  var o = T.o, jj = t0 + 1, end = t0 + H;
  if (jj < 1 - o) jj = 1 - o;
  if (T.n - o < end) end = T.n - o;
  var close = BSTEP + SPD;
  while (jj <= end) {
    var d = Math.sqrt(stepDist2(T, o + jj, x0, y0));
    var slack = d - SOFTR - 2 - (jj - t0) * SPD;
    if (slack <= 0) { RL[RLn] = T; RJ0[RLn] = jj; RLn++; return; }
    var m = (slack / close) | 0;
    jj += m > 1 ? m : 1;
  }
}

function addCand(type, ang, mv, dur, tr) {
  if (NCAND >= MAXC) return;
  CT[NCAND] = type; CA[NCAND] = ang; CM[NCAND] = mv; CD[NCAND] = dur; CTr[NCAND] = tr; NCAND++;
}

// Simulate candidate i from a pose at t0 frames from now; returns the threat cost.
// types: 0 stay, 1 constant command, 2 face CA then drive CM for CD frames (-1: keep going),
//        3 follow the route, 4 turn to CA (aim) while moving CM.
function simCand(i, x0, y0, a0, t0, H, limit) {
  sx = x0; sy = y0; sa = a0; saC = NaN;
  var type = CT[i], ang = CA[i], cm = CM[i], dur = CD[i], ct = CTr[i];
  var cost = 0, b, mv, tr, dl, myId = G.myId, close = BSTEP + SPD;
  nwi = G.wp0;
  cDeath = 0;
  for (b = 0; b < RLn; b++) { RNC[b] = RJ0[b]; RMin[b] = 1e9; RFlag[b] = 0; }
  for (var j = 1; j <= H; j++) {
    if (type === 0) { mv = 0; tr = 0; }
    else if (type === 1) { mv = cm; tr = ct; }
    else if (type === 2) {
      dl = ang - sa; if (dl > PI) dl -= TAU; else if (dl < -PI) dl += TAU;
      tr = dl / TURN; if (tr > 1) tr = 1; else if (tr < -1) tr = -1;
      if (dl < 0.5 && dl > -0.5 && dur !== 0) { mv = cm; if (dur > 0) dur--; } else mv = 0;
    } else if (type === 3) { navCtl(); mv = cmv; tr = ctr; }
    else {
      dl = ang - sa; if (dl > PI) dl -= TAU; else if (dl < -PI) dl += TAU;
      tr = dl / TURN; if (tr > 1) tr = 1; else if (tr < -1) tr = -1;
      mv = cm;
    }
    simStep(mv, tr);
    if (j === 1) { c1mv = mv; c1tr = tr; c1x = sx; c1y = sy; c1a = sa; cDur = dur; }
    var jj = t0 + j;
    for (b = 0; b < RLn; b++) {
      if (RNC[b] > jj) continue;
      var T = RL[b], k = T.o + jj;
      if (k < 1) { RNC[b] = 1 - T.o; continue; }
      if (k > T.n) { RNC[b] = 1e9; continue; }
      if (T.owner === myId && T.age0 + k <= SAFE_FR) continue;
      var d2 = stepDist2(T, k, sx, sy);
      if (d2 < SOFTR * SOFTR) {
        if (d2 < RMin[b]) RMin[b] = d2;
        if (d2 < T.dr2) {
          if (!T.virt) { cDeath = jj; cex = sx; cey = sy; cea = sa; return cost + DEATH * (2 - jj / (t0 + H + 1)); }
          if (!RFlag[b]) { RFlag[b] = 1; cost += T.w * VPEN / (1 + jj / 25); }
        }
      } else {
        var m = ((Math.sqrt(d2) - SOFTR) / close) | 0;
        if (m > 1) RNC[b] = jj + m;
      }
    }
    if (cost > limit) { cex = sx; cey = sy; cea = sa; return cost; }
  }
  for (b = 0; b < RLn; b++) {
    if (RMin[b] < 1e8 && !RL[b].virt) { var u = (SOFTR - Math.sqrt(RMin[b])) / (SOFTR - HITR); if (u > 1) u = 1; cost += SOFTW * u * u; }
  }
  cex = sx; cey = sy; cea = sa;
  return cost;
}

function goalCost(mode, x0, y0) {
  if (mode === 3) return 0.12 * pathLen(cex, cey);
  var dx = cex - x0, dy = cey - y0, c = 0.05 * Math.sqrt(dx * dx + dy * dy);
  if (mode === 4) c += 5 * Math.abs(wrap(cea - G.aimAng));
  return c;
}

var plMv = 0, plTr = 0, plX = 0, plY = 0, plA = 0, plCost = 0, plDeath = 0, plDodge = false;
// Choose a plan from pose (x0,y0,a0) at t0 frames from now. prim* describes the preferred behaviour.
function plan(x0, y0, a0, t0, H, primType, primAng, primMv, primTr, extraT, commit) {
  var i, bl = G.bl;
  RLn = 0;
  for (i = 0; i < bl.length; i++) addRel(bl[i], x0, y0, t0, H);
  for (i = 0; i < G.vn; i++) addRel(G.vt[i], x0, y0, t0, H);
  if (extraT) addRel(extraT, x0, y0, t0, H);
  NCAND = 0;
  addCand(primType, primAng, primMv, -1, primTr);
  var c0 = simCand(0, x0, y0, a0, t0, H, 1e18);
  var bestC = c0 + goalCost(primType, x0, y0), bestI = 0;
  plMv = c1mv; plTr = c1tr; plX = c1x; plY = c1y; plA = c1a; plDeath = cDeath; plDodge = false;
  var bDur = cDur;
  if (c0 > ACCEPT) {
    // the preferred behaviour is threatened: search the alternatives
    var hasPrev = commit && G.pvType >= 0;
    if (hasPrev) addCand(G.pvType, G.pvAng, G.pvMv, G.pvDur, G.pvTr);
    addCand(0, 0, 0, 0, 0);
    var d, k;
    for (d = 0; d < 12; d++) {
      var th = -PI + d * PI / 6;
      var fwd = Math.abs(wrap(th - a0)) <= PI / 2;
      // the quicker way to get moving along th first, then the other one
      addCand(2, fwd ? th : wrap(th + PI), fwd ? 1 : -1, -1, 0);
      addCand(2, fwd ? th : wrap(th + PI), fwd ? 1 : -1, 10, 0);
      addCand(2, fwd ? th : wrap(th + PI), fwd ? 1 : -1, 22, 0);
      addCand(2, fwd ? wrap(th + PI) : th, fwd ? -1 : 1, -1, 0);
      addCand(2, fwd ? wrap(th + PI) : th, fwd ? -1 : 1, 14, 0);
    }
    addCand(1, 0, 1, -1, 0); addCand(1, 0, -1, -1, 0);
    addCand(1, 0, 1, -1, 1); addCand(1, 0, 1, -1, -1);
    addCand(1, 0, -1, -1, 1); addCand(1, 0, -1, -1, -1);
    addCand(1, 0, 0, -1, 1); addCand(1, 0, 0, -1, -1);
    for (i = 1; i < NCAND; i++) {
      if (G.ops > G.opsMax) break;
      G.ops += H;
      var hy = (hasPrev && i === 1) ? 0 : HYST;
      var c = simCand(i, x0, y0, a0, t0, H, bestC - hy);
      if (c + hy >= bestC) continue;
      c += hy + goalCost(primType, x0, y0);
      if (c < bestC) {
        bestC = c; bestI = i; plMv = c1mv; plTr = c1tr; plX = c1x; plY = c1y; plA = c1a; plDeath = cDeath; bDur = cDur;
      }
    }
    plDodge = bestI !== 0;
  }
  plCost = bestC;
  if (commit) {
    if (bestI === 0) G.pvType = -1;
    else { G.pvType = CT[bestI]; G.pvAng = CA[bestI]; G.pvMv = CM[bestI]; G.pvDur = bDur; G.pvTr = CTr[bestI]; }
  }
}

// "virtual" bullets: what each enemy gun would fire along its current heading
function buildVirtual(me) {
  var al = G.alive, n = 0, vt = G.vt;
  for (var i = 0; i < al.length && n + 2 <= vt.length; i++) {
    var e = al[i];
    if (e.nb >= MAXB || e.cd > 14 * DT || e.d > 200) continue;
    var dx = Math.cos(e.a), dy = Math.sin(e.a);
    if (castRay(e.x, e.y, dx, dy, MUZ)) continue;
    var T = vt[n], T2 = vt[n + 1];
    var nV = tracePath(e.x + dx * MUZ, e.y + dy * MUZ, dx, dy, VLEN * BSTEP);
    sampleInto(T, nV, VLEN);
    T.owner = e.id; T.f0 = G.frame; T.o = 0; T.age0 = 0; T.virt = 1; T.w = G.vw; T.dr2 = (HITR + 2) * (HITR + 2);
    T2.X = T.X; T2.Y = T.Y; T2.BX = T.BX; T2.BY = T.BY; T2.nb = T.nb; T2.n = T.n;
    T2.owner = e.id; T2.f0 = G.frame + 10; T2.o = -10; T2.age0 = 0; T2.virt = 1; T2.w = G.vw * 0.7; T2.dr2 = T.dr2;
    n += 2;
  }
  G.vn = n;
}

// ---------------------------------------------------------------- main
function newState(obs) {
  initRules(obs.rules);
  buildMap(obs);
  ST = newTraj(); NT = newTraj();
  var g = { round: 0, frame: 0, myId: obs.me.id, duel: (obs.tanks || []).length <= 2,
    bmap: new Map(), bl: [], pool: [], stamp: 0,
    E: {}, alive: [], tg: [], mx: 0, my: 0, ma: 0, myCell: 0, cdF: 0,
    aimAng: 0, aimVal: 0, aimTgt: -1, aimT: 0, swPos: 0, aimFrames: 0, noAimUntil: 0,
    goalX: 0, goalY: 0, goalCell: 0, wp0: 0, safeCell: -1, safeAt: -99, pend: [],
    vt: [], vn: 0, vw: 1, pvType: -1, pvAng: 0, pvMv: 0, pvDur: 0, pvTr: 0,
    ops: 0, opsMax: 14000, stuck: 0, unstickUntil: 0, unstickTr: 1 };
  for (var i = 0; i < 16; i++) g.vt.push(newTraj());
  return g;
}

function isNum(v) { return typeof v === 'number' && v === v; }

function think(obs, mem) {
  var me = obs.me;
  if (!me || !isNum(me.x) || !isNum(me.y) || !isNum(me.angle)) return { move: 0, turn: 0, fire: false };
  var rd = (typeof obs.round === 'number' && obs.round === obs.round) ? obs.round : 0;
  G = mem.G;
  if (!G || G.round !== rd || obs.frame < G.frame) { G = mem.G = newState(obs); G.round = rd; }
  G.frame = typeof obs.frame === 'number' ? obs.frame : G.frame + 1;
  G.mx = me.x; G.my = me.y; G.ma = me.angle; G.myCell = cellOf(me.x, me.y); G.ops = 0;
  updateBullets(obs);
  updateEnemies(obs);

  // ---- who can be shot at (same-named tanks only when nobody else is left)
  var al = G.alive, tg = G.tg, i, e;
  tg.length = 0;
  for (i = 0; i < al.length; i++) if (!al[i].ally) tg.push(al[i]);
  if (!tg.length) for (i = 0; i < al.length; i++) tg.push(al[i]);
  tg.sort(function (p, q) { return (p.cd2 * CELL + p.d) - (q.cd2 * CELL + q.d); });
  var foes = tg.length;
  if (tg.length > 3) tg.length = 3;
  var hunt = true;                                  // always go after the nearest opponent
  var main = tg.length ? tg[0] : null;
  var los = main ? visible(me.x, me.y, main.x, main.y) : false;

  // ---- did targets dodge the shots that should have hit them?
  var pend = G.pend;
  for (i = pend.length - 1; i >= 0; i--) {
    if (pend[i].due > G.frame) continue;
    e = G.E[pend[i].tgt];
    if (e && e.alive) e.skill = Math.min(1, e.skill + 0.12);
    pend.splice(i, 1);
  }

  // ---- when can I fire next
  var free = MAXB - (me.bullets || 0);
  var cdF = me.canFire ? 0 : Math.max(free > 0 ? 1 : 0, Math.ceil((me.cooldown || 0) / DT - 1 - 1e-6));
  if (free <= 0) {
    var soon = 9999, bl = G.bl;
    for (i = 0; i < bl.length; i++) if (bl[i].owner === G.myId) soon = Math.min(soon, bl[i].n - bl[i].o + 1);
    if (soon < 9999) cdF = Math.max(cdF, soon);
  }
  G.cdF = cdF;
  var noAmmo = free <= 0 && cdF > 10;

  // ---- aiming
  var th = fireThreshold(free > 0 ? free : 1);
  var near = main && (main.cd2 <= 1 || (los && main.d < 150));
  if (near && th < 0.25) th = 0.25;                 // keep the gun ready when it is close
  var closeFight = !!main && los && main.d < 100 && !noAmmo;
  if (tg.length && cdF <= 40) {
    for (i = 0; i < tg.length; i++) buildHyps(tg[i]);
    aimUpdate();
  } else { G.aimVal = 0; G.aimTgt = -1; }

  // ---- behaviour
  var primType = 3, primAng = 0, primMv = 0, primTr = 0, say = 'hunt', holdR = 6;
  var wantAim = G.aimVal >= th * 0.9 && G.frame >= G.noAimUntil;
  var goSafe = !hunt || !main || noAmmo;
  if (goSafe) {
    // no bullet left (or nobody to hunt): go where the enemies are not
    if (G.frame - G.safeAt >= 20 || G.safeCell < 0) { G.safeCell = safestCell(); G.safeAt = G.frame; }
    G.goalCell = G.safeCell; G.goalX = cellX(G.safeCell); G.goalY = cellY(G.safeCell);
    G.wp0 = setRoute(me.x, me.y, G.goalX, G.goalY, G.safeCell, false);
    say = noAmmo ? 'evade' : 'safe';
  } else {
    G.goalX = main.x; G.goalY = main.y; G.goalCell = main.cell; holdR = 74;
    G.wp0 = setRoute(me.x, me.y, main.x, main.y, main.cell, true);
  }
  holdR2 = holdR * holdR;

  if (closeFight) {
    // short range, in view: only shooting first helps
    primType = 4; primMv = 0; say = 'fight';
    primAng = (G.aimVal > 0.1 && G.aimTgt === main.id) ? G.aimAng : Math.atan2(main.y - me.y, main.x - me.x);
    // charge: at point-blank range a shot cannot be dodged; but never drive
    // straight down a loaded gun that is pointing at me
    var gunOnMe = main.nb < MAXB && main.cd <= 0.25 && Math.abs(wrap(Math.atan2(me.y - main.y, me.x - main.x) - main.a)) < 0.6;
    if (main.d > 48 && free >= 2 && !gunOnMe && Math.abs(wrap(primAng - me.angle)) < 0.4) primMv = 1;
  } else if (wantAim) {
    primType = 4; primAng = G.aimAng; primMv = 0; say = 'aim';
    if (++G.aimFrames > 70) { G.noAimUntil = G.frame + 25; G.aimFrames = 0; }
  } else {
    G.aimFrames = 0;
    if (!goSafe && main.d < holdR + 6 && cdist[G.myCell * NC + main.cell] <= 1) {
      primType = 4; primAng = Math.atan2(main.y - me.y, main.x - me.x); primMv = 0; say = 'face';
    }
  }
  // stuck against something: back out with a turn
  if ((me.blocked || 0) > 0.8 && primType === 3) G.stuck++; else G.stuck = 0;
  if (G.stuck > 14 && G.frame >= G.unstickUntil) { G.unstickUntil = G.frame + 16; G.unstickTr = Math.random() < 0.5 ? 1 : -1; G.stuck = 0; }
  if (G.frame < G.unstickUntil && primType === 3) { primType = 1; primMv = -1; primTr = G.unstickTr; say = 'unstick'; }

  // ---- threats and the plan
  G.vw = (closeFight || (wantAim && G.duel && cdF <= 3)) ? 0 : 1;
  buildVirtual(me);
  plan(me.x, me.y, me.angle, 0, HPLAN, primType, primAng, primMv, primTr, null, true);
  var mv = plMv, tr = plTr, px = plX, py = plY, pa = plA, dodging = plDodge;

  // ---- fire? (the shot leaves from the pose after this frame's move)
  var fire = false;
  if (me.canFire && tg.length) {
    var doomed = plDeath;
    var p0 = shotP(px, py, pa, 0, LIFE, true);
    // a clearly better shot a few frames of turning away is worth waiting for
    var better = G.aimVal > p0 * 1.3 + 0.05 && fireDelay(G.aimAng) <= 14 && !doomed;
    if (!better && (p0 >= th || (doomed && p0 >= 0.1))) {
      var self = evSelf, tW = evTw, tgtId = evTgt, pas = evPas, tmp = NT;
      NT = ST; ST = tmp;                       // keep the full-life trace of this shot
      var va = shotP(px, py, pa - AEPS, 0, KS, false), vb = shotP(px, py, pa + AEPS, 0, KS, false);
      var vr = 0.5 * p0 + 0.25 * ((va > 0 ? va : 0) + (vb > 0 ? vb : 0));
      if (doomed) {
        // nothing to lose: fire if the shot itself does not kill me even sooner
        if (self > doomed) fire = true;
      } else if (vr >= th) {
        // a likely hit is absorbed by the target: only its path up to then can hurt me
        var sure = vr >= 0.45;
        if (sure) { if (tW + 2 < NT.n) NT.n = tW + 2; }
        if (sure || self > 9000 || (self > 60 && vr >= th + 0.05)) {
          NT.owner = G.myId; NT.f0 = G.frame; NT.o = 0; NT.age0 = 0; NT.virt = 0; NT.w = 1; NT.dr2 = (HITR + 2.5) * (HITR + 2.5);
          var sMv = plMv, sTr = plTr;
          plan(px, py, pa, 1, HPLAN, primType, primAng, primMv, primTr, NT, false);
          if (plDeath === 0 && plCost < 200) fire = true;
          plMv = sMv; plTr = sTr;
        }
      }
      if (fire) {
        G.aimFrames = 0;
        if (tW >= 18 && pas >= 0.5) pend.push({ due: G.frame + tW + 3, tgt: tgtId });
      }
    }
  }

  // ---- command, plus the optional fields for the viewer
  var out = { move: mv, turn: tr, fire: fire, say: dodging ? 'dodge' : say, dodging: dodging };
  if (G.aimVal > 0) out.aim = G.aimAng;
  var path = [{ x: me.x, y: me.y }];
  for (i = G.wp0; i < WPN && path.length < 30; i++) path.push({ x: WPX[i], y: WPY[i] });
  out.path = path;
  return out;
}

var FALLBACK = {};
registerAI({
  name: 'Fable',
  act: function (obs, mem) {
    var m = mem || FALLBACK;
    try {
      return think(obs || {}, m);
    } catch (err) {
      // never crash: forget the state so that the next frame rebuilds it
      m.G = null; G = null;
      return { move: 0, turn: 0, fire: false };
    }
  }
});
