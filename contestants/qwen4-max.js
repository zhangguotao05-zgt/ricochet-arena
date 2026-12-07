/*
 * QwenGoHunter — 2D maze tank battle AI (tournament entry).
 *
 * Overall strategy: survive first, kill second.
 * 1) DODGE: every frame, simulate every nearby bullet (own ones included)
 *    ~0.9 s ahead with exact rounded-wall bounces. Score escape options
 *    (stay / drive forward / reverse / turn-and-run in 8 directions) by the
 *    minimum time-matched distance to all threat paths, and run the best one.
 * 2) HUNT: BFS on the 10x7 cell graph from obs.open to the nearest enemy;
 *    follow cell centres, turn in place for large heading errors, reverse
 *    out when obs.me.blocked says we are stuck.
 * 3) SHOOT: only validated shots. Direct lead angles at every enemy plus a
 *    periodic full-circle bank-shot scan (up to 3 bounces, leading targets
 *    with vx/vy). Each candidate must clear the muzzle, hit an enemy fast,
 *    and pass a self-hit simulation of its remaining flight (cut shortly
 *    after the predicted hit, since a hit removes the bullet). Fire with an
 *    exact fractional turn so the shot leaves at the validated angle.
 * 4) DISCIPLINE: cap own bullets on the field, prefer quick hits, never fire
 *    while dodging, and keep moving whenever not aligning a shot.
 */

'use strict';

const TAU = Math.PI * 2;

function wrapAng(a) {
  a = (a + Math.PI) % TAU;
  if (a < 0) a += TAU;
  return a - Math.PI;
}
function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }

/* squared distance from point to wall rectangle (0 if inside) */
function ptRectD2(px, py, w) {
  const dx = Math.max(w.x0 - px, 0, px - w.x1);
  const dy = Math.max(w.y0 - py, 0, py - w.y1);
  return dx * dx + dy * dy;
}
function minWallD2(px, py, walls) {
  let m = Infinity;
  for (let i = 0; i < walls.length; i++) {
    const d = ptRectD2(px, py, walls[i]);
    if (d < m) m = d;
  }
  return m;
}

/* squared distance from point to segment */
function segPtD2(ax, ay, bx, by, px, py) {
  const vx = bx - ax, vy = by - ay;
  const L2 = vx * vx + vy * vy;
  let t = L2 > 0 ? ((px - ax) * vx + (py - ay) * vy) / L2 : 0;
  t = t < 0 ? 0 : (t > 1 ? 1 : t);
  const dx = ax + vx * t - px, dy = ay + vy * t - py;
  return dx * dx + dy * dy;
}

/* Does segment a->b touch rectangle w grown by pad? (slab test) */
function segHitsRect(ax, ay, bx, by, w, pad) {
  const dx = bx - ax, dy = by - ay;
  const x0 = w.x0 - pad, y0 = w.y0 - pad, x1 = w.x1 + pad, y1 = w.y1 + pad;
  let tmin = 0, tmax = 1;
  if (dx > 1e-12 || dx < -1e-12) {
    let t1 = (x0 - ax) / dx, t2 = (x1 - ax) / dx;
    if (t1 > t2) { const s = t1; t1 = t2; t2 = s; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return false;
  } else if (ax < x0 || ax > x1) return false;
  if (dy > 1e-12 || dy < -1e-12) {
    let t1 = (y0 - ay) / dy, t2 = (y1 - ay) / dy;
    if (t1 > t2) { const s = t1; t1 = t2; t2 = s; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return false;
  } else if (ay < y0 || ay > y1) return false;
  return true;
}

/*
 * Earliest hit of ray (p + t*d, d unit) against the wall rectangle grown
 * by bullet radius 3 with rounded corners. Returns {t, nx, ny} or null.
 * Flat faces span the original rect extent; corners are radius-3 arcs.
 */
function rayWall(px, py, dx, dy, w, maxT) {
  const ex0 = w.x0 - 3, ey0 = w.y0 - 3, ex1 = w.x1 + 3, ey1 = w.y1 + 3;
  /* cheap slab pre-test on the grown box */
  let tmin = 1e-9, tmax = maxT;
  if (dx > 1e-12 || dx < -1e-12) {
    let t1 = (ex0 - px) / dx, t2 = (ex1 - px) / dx;
    if (t1 > t2) { const s = t1; t1 = t2; t2 = s; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  } else if (px < ex0 || px > ex1) return null;
  if (dy > 1e-12 || dy < -1e-12) {
    let t1 = (ey0 - py) / dy, t2 = (ey1 - py) / dy;
    if (t1 > t2) { const s = t1; t1 = t2; t2 = s; }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  } else if (py < ey0 || py > ey1) return null;

  let bt = Infinity, nx = 0, ny = 0;
  /* flat faces */
  if (dx > 1e-12) {
    const t = (w.x0 - 3 - px) / dx;
    if (t > 1e-9 && t < bt && t <= maxT) {
      const y = py + dy * t;
      if (y >= w.y0 && y <= w.y1) { bt = t; nx = -1; ny = 0; }
    }
  } else if (dx < -1e-12) {
    const t = (w.x1 + 3 - px) / dx;
    if (t > 1e-9 && t < bt && t <= maxT) {
      const y = py + dy * t;
      if (y >= w.y0 && y <= w.y1) { bt = t; nx = 1; ny = 0; }
    }
  }
  if (dy > 1e-12) {
    const t = (w.y0 - 3 - py) / dy;
    if (t > 1e-9 && t < bt && t <= maxT) {
      const x = px + dx * t;
      if (x >= w.x0 && x <= w.x1) { bt = t; nx = 0; ny = -1; }
    }
  } else if (dy < -1e-12) {
    const t = (w.y1 + 3 - py) / dy;
    if (t > 1e-9 && t < bt && t <= maxT) {
      const x = px + dx * t;
      if (x >= w.x0 && x <= w.x1) { bt = t; nx = 0; ny = 1; }
    }
  }
  /* rounded corners: radius-3 circles at the original corners */
  for (let k = 0; k < 4; k++) {
    const cx = (k & 1) ? w.x1 : w.x0;
    const cy = (k & 2) ? w.y1 : w.y0;
    const ox = px - cx, oy = py - cy;
    const b = ox * dx + oy * dy;
    const c = ox * ox + oy * oy - 9;
    if (c < 0) continue; /* starts inside the corner circle: skip */
    const disc = b * b - c;
    if (disc < 0) continue;
    const t = -b - Math.sqrt(disc);
    if (t <= 1e-9 || t >= bt || t > maxT) continue;
    const hx = px + dx * t - cx, hy = py + dy * t - cy;
    const sx = (k & 1) ? 1 : -1, sy = (k & 2) ? 1 : -1;
    if (hx * sx < -1e-7 || hy * sy < -1e-7) continue; /* wrong quadrant */
    bt = t; nx = hx / 3; ny = hy / 3;
  }
  if (bt === Infinity) return null;
  return { t: bt, nx: nx, ny: ny };
}

/*
 * Simulate a bullet travelling `dist` units at `speed`, bouncing exactly.
 * Returns {segs:[{x0,y0,x1,y1,t0,t1}], bounces}. Times in seconds.
 */
function simPath(px, py, dx, dy, dist, walls, maxBounce, speed) {
  const segs = [];
  let x = px, y = py, rem = dist, t0 = 0, bounces = 0;
  for (let i = 0; i < 80 && rem > 1e-7; i++) {
    let bt = Infinity, bnx = 0, bny = 0;
    for (let j = 0; j < walls.length; j++) {
      const h = rayWall(x, y, dx, dy, walls[j], rem);
      if (h && h.t < bt) { bt = h.t; bnx = h.nx; bny = h.ny; }
    }
    if (bt === Infinity || bt >= rem || bounces >= maxBounce) {
      segs.push({ x0: x, y0: y, x1: x + dx * rem, y1: y + dy * rem, t0: t0, t1: t0 + rem / speed });
      break;
    }
    const hx = x + dx * bt, hy = y + dy * bt;
    segs.push({ x0: x, y0: y, x1: hx, y1: hy, t0: t0, t1: t0 + bt / speed });
    t0 += bt / speed; rem -= bt; bounces++;
    const dot = dx * bnx + dy * bny;
    dx -= 2 * dot * bnx; dy -= 2 * dot * bny;
    const L = Math.hypot(dx, dy) || 1;
    dx /= L; dy /= L;
    x = hx + dx * 1e-6; y = hy + dy * 1e-6; rem -= 1e-6;
  }
  return { segs: segs, bounces: bounces };
}

/* muzzle segment (centre -> 17 ahead) must not touch any wall grown by 3 */
function muzzleClear(x, y, ang, walls) {
  const dx = Math.cos(ang), dy = Math.sin(ang);
  const bx = x + dx * 17, by = y + dy * 17;
  for (let i = 0; i < walls.length; i++) {
    if (segHitsRect(x, y, bx, by, walls[i], 3)) return false;
  }
  return true;
}

/* lead angle: iterate flight time against enemy velocity (capped, it is noisy) */
function leadAngle(me, e, speed) {
  let t = Math.hypot(e.x - me.x, e.y - me.y) / speed;
  let ex = e.x, ey = e.y;
  for (let i = 0; i < 3; i++) {
    const lt = Math.min(t, 0.55);
    ex = e.x + e.vx * lt; ey = e.y + e.vy * lt;
    t = Math.hypot(ex - me.x, ey - me.y) / speed;
  }
  return Math.atan2(ey - me.y, ex - me.x);
}

/*
 * Evaluate a shot angle: muzzle clear, then follow up to 3 bounces / 1.5 s
 * and find the first enemy (current or led position) within hit radius.
 */
function evalShot(ang, me, enemies, walls, speed) {
  if (!muzzleClear(me.x, me.y, ang, walls)) return null;
  const dx = Math.cos(ang), dy = Math.sin(ang);
  const path = simPath(me.x + dx * 17, me.y + dy * 17, dx, dy, 1.5 * speed, walls, 3, speed);
  let hitT = Infinity, hitId = -1;
  for (let si = 0; si < path.segs.length && hitT === Infinity; si++) {
    const s = path.segs[si];
    const tm = Math.min((s.t0 + s.t1) / 2, 0.5);
    for (let ei = 0; ei < enemies.length; ei++) {
      const e = enemies[ei];
      const ex = e.x + e.vx * tm, ey = e.y + e.vy * tm;
      if (segPtD2(s.x0, s.y0, s.x1, s.y1, ex, ey) < 225 ||
          segPtD2(s.x0, s.y0, s.x1, s.y1, e.x, e.y) < 225) {
        hitT = s.t0; hitId = e.id;
        break;
      }
    }
  }
  if (hitT === Infinity) return null;
  return { ang: ang, hitT: hitT, hitId: hitId, bounces: path.bounces, score: 0 };
}

/*
 * Self-hit safety: simulate the shot until shortly after the predicted hit
 * (a hit removes the bullet; the +0.35 s tail covers a dodging target).
 * Reject if any sampled point at age >= 0.12 s comes too close to us.
 */
function shotSafe(ang, hitT, me, walls, speed) {
  const dx = Math.cos(ang), dy = Math.sin(ang);
  const life = Math.min(5.5, hitT + 0.35);
  const path = simPath(me.x + dx * 17, me.y + dy * 17, dx, dy, life * speed, walls, 48, speed);
  for (let si = 0; si < path.segs.length; si++) {
    const s = path.segs[si];
    const len = Math.hypot(s.x1 - s.x0, s.y1 - s.y0);
    const n = Math.max(1, Math.ceil(len / 6));
    for (let k = 0; k <= n; k++) {
      const f = k / n;
      const t = s.t0 + (s.t1 - s.t0) * f;
      if (t < 0.12) continue; /* self-immune while younger */
      const px = s.x0 + (s.x1 - s.x0) * f - me.x;
      const py = s.y0 + (s.y1 - s.y0) * f - me.y;
      const rad = t < 0.8 ? 26 : 20;
      if (px * px + py * py < rad * rad) return false;
    }
  }
  return true;
}

/*
 * Dodging: simulate all bullets that could reach us within 0.9 s, then pick
 * the escape option maximising the minimum time-matched distance to them.
 * Returns a unit direction [x,y] to flee along, or null when staying is safe.
 */
function findDodge(obs, mem) {
  const me = obs.me, walls = mem.walls, speed = mem.bs;
  const bullets = obs.bullets || [];
  const threats = [];
  for (let bi = 0; bi < bullets.length; bi++) {
    const b = bullets[bi];
    const ddx = b.x - me.x, ddy = b.y - me.y;
    if (ddx * ddx + ddy * ddy > 185 * 185) continue; /* path length < 167: can't reach */
    const sp = Math.hypot(b.vx, b.vy);
    if (sp < 1) continue;
    const path = simPath(b.x, b.y, b.vx / sp, b.vy / sp, 0.9 * speed, walls, 12, speed);
    const pts = [];
    let near = false;
    for (let si = 0; si < path.segs.length; si++) {
      const s = path.segs[si];
      const len = Math.hypot(s.x1 - s.x0, s.y1 - s.y0);
      const n = Math.max(1, Math.ceil(len / 8));
      for (let k = 0; k <= n; k++) {
        const f = k / n;
        const t = s.t0 + (s.t1 - s.t0) * f;
        if (b.owner === me.id && b.age + t < 0.12) continue; /* still self-immune */
        const x = s.x0 + (s.x1 - s.x0) * f, y = s.y0 + (s.y1 - s.y0) * f;
        pts.push(x, y, t);
        const dx = x - me.x, dy = y - me.y;
        if (dx * dx + dy * dy < 2025) near = true;
      }
    }
    if (near && pts.length) threats.push(pts);
  }
  if (!threats.length) return null;

  const hdx = Math.cos(me.angle), hdy = Math.sin(me.angle);
  const dirs = [[0, 0], [hdx, hdy], [-hdx, -hdy]];
  for (let k = 0; k < 8; k++) {
    const a = k * Math.PI / 4;
    dirs.push([Math.cos(a), Math.sin(a)]);
  }
  let stayScore = Infinity, bestScore = -1, bestDir = null;
  for (let di = 0; di < dirs.length; di++) {
    const c = dirs[di];
    const moving = c[0] !== 0 || c[1] !== 0;
    let cap = 0, spd = 92, delay = 0;
    if (moving) {
      cap = 83;
      for (let d = 12; d <= 84; d += 12) {
        const px = me.x + c[0] * d, py = me.y + c[1] * d;
        if (px < 13 || px > 627 || py < 13 || py > 435 || minWallD2(px, py, walls) < 196) {
          cap = d - 12; break;
        }
      }
      const dot = c[0] * hdx + c[1] * hdy;
      if (dot > 0.98) spd = 92;
      else if (dot < -0.98) spd = 62;
      else {
        const ca = Math.atan2(c[1], c[0]);
        const da = Math.abs(wrapAng(ca - me.angle));
        const dr = Math.abs(wrapAng(ca + Math.PI - me.angle));
        delay = Math.min(da, dr) / 3.4 * 0.7; /* turn first, then run */
        if (dr < da) spd = 62;
      }
    }
    let sc = Infinity;
    for (let ti = 0; ti < threats.length; ti++) {
      const pts = threats[ti];
      for (let i = 0; i < pts.length; i += 3) {
        const t = pts[i + 2];
        const trav = Math.min(cap, spd * Math.max(0, t - delay));
        const mx = me.x + c[0] * trav, my = me.y + c[1] * trav;
        const dx = pts[i] - mx, dy = pts[i + 1] - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < sc) sc = d2;
      }
    }
    sc = Math.sqrt(sc);
    if (!moving) { stayScore = sc; continue; }
    if (sc > bestScore) { bestScore = sc; bestDir = c; }
  }
  if (stayScore >= 23) return null; /* 16 hit radius + margin: staying is safe */
  if (bestDir && bestScore > stayScore + 0.5) return bestDir;
  return null;
}

/* BFS over the cell graph; returns dist[] and prev[] from start */
function bfs(start, adj, n) {
  const dist = new Array(n).fill(-1);
  const prev = new Array(n).fill(-1);
  const q = [start];
  dist[start] = 0;
  for (let h = 0; h < q.length; h++) {
    const u = q[h];
    const nb = adj[u];
    for (let i = 0; i < nb.length; i++) {
      const v = nb[i];
      if (dist[v] < 0) { dist[v] = dist[u] + 1; prev[v] = u; q.push(v); }
    }
  }
  return { dist: dist, prev: prev };
}

registerAI({
  name: 'QwenGoHunter',
  act(obs, mem) {
    try {
      const R = obs.rules || {};
      const dt = R.dt || 1 / 60;
      const turnStep = (R.turnRate || 3.4) * dt;
      const bs = R.bulletSpeed || 185;
      const cols = R.cols || 10, rows = R.rows || 7, cell = R.cell || 64;

      /* first call of the round: precompute static data */
      if (!mem.init) {
        mem.init = true;
        mem.walls = obs.walls || [];
        mem.bs = bs; mem.turnStep = turnStep;
        mem.cols = cols; mem.rows = rows; mem.cell = cell;
        const N = cols * rows;
        const adj = [];
        for (let i = 0; i < N; i++) adj.push([]);
        const open = obs.open || [];
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const m = (open[r] && open[r][c]) || 0;
            const i = r * cols + c;
            if ((m & 1) && c + 1 < cols) adj[i].push(i + 1);
            if ((m & 2) && r + 1 < rows) adj[i].push(i + cols);
            if ((m & 4) && c > 0) adj[i].push(i - 1);
            if ((m & 8) && r > 0) adj[i].push(i - cols);
          }
        }
        mem.adj = adj; mem.N = N;
        mem.pathFrame = -999; mem.revUntil = 0; mem.revTurn = 1;
        mem.scanFrame = -99; mem.scanAng = null;
        mem.wps = []; mem.wpi = 0; mem.targetId = -1; mem.targetCell = -1;
      }

      const me = obs.me;
      const frame = obs.frame || 0;
      const enemies = [];
      const tanks = obs.tanks || [];
      for (let i = 0; i < tanks.length; i++) {
        const t = tanks[i];
        if (t && t.alive && t.id !== me.id) enemies.push(t);
      }
      if (!enemies.length) return { move: 0, turn: 0, fire: false, say: 'last stand' };

      /* stuck: reverse and twist for a while, then replan */
      if (me.blocked > 0.62 && frame >= mem.revUntil) {
        mem.revUntil = frame + 16;
        mem.revTurn = -mem.revTurn;
        mem.pathFrame = -999;
      }
      if (frame < mem.revUntil) {
        return { move: -1, turn: 0.7 * mem.revTurn, fire: false, say: 'unstuck' };
      }

      /* 1) dodge first — it overrides everything */
      const dodge = findDodge(obs, mem);
      if (dodge) {
        const ca = Math.atan2(dodge[1], dodge[0]);
        const eF = wrapAng(ca - me.angle);
        const eR = wrapAng(ca + Math.PI - me.angle);
        let move, turn;
        if (Math.abs(eF) <= Math.abs(eR)) {
          turn = clamp(eF / turnStep, -1, 1);
          move = Math.abs(eF) < 1.0 ? 1 : 0;
        } else {
          turn = clamp(eR / turnStep, -1, 1);
          move = Math.abs(eR) < 1.0 ? -1 : 0;
        }
        return { move: move, turn: turn, fire: false, dodging: true, say: 'dodge' };
      }

      /* 2) pick a validated shot */
      let best = null;
      const consider = function (ang) {
        const s = evalShot(ang, me, enemies, mem.walls, bs);
        if (!s) return;
        if (!shotSafe(s.ang, s.hitT, me, mem.walls, bs)) return;
        s.score = s.hitT + 0.12 * s.bounces + 0.18 * Math.abs(wrapAng(s.ang - me.angle));
        if (!best || s.score < best.score) best = s;
      };
      for (let i = 0; i < enemies.length; i++) {
        const e = enemies[i];
        consider(Math.atan2(e.y - me.y, e.x - me.x));
        consider(leadAngle(me, e, bs));
      }
      if (!best && mem.scanAng != null && frame - mem.scanFrame <= 10) consider(mem.scanAng);
      /* periodic full-circle bank-shot scan (amortised: every 6 frames) */
      if (!best && frame - mem.scanFrame >= 6 && me.cooldown < 0.5) {
        mem.scanFrame = frame;
        mem.scanAng = null;
        const NS = 72;
        for (let k = 0; k < NS; k++) {
          const a = -Math.PI + k * TAU / NS;
          const s = evalShot(a, me, enemies, mem.walls, bs);
          if (!s) continue;
          const sc0 = s.hitT + 0.12 * s.bounces + 0.18 * Math.abs(wrapAng(a - me.angle));
          if (best && sc0 >= best.score) continue;
          if (!shotSafe(a, s.hitT, me, mem.walls, bs)) continue;
          s.score = sc0;
          best = s;
          mem.scanAng = a;
        }
      }

      if (best) {
        const err = wrapAng(best.ang - me.angle);
        /* fire discipline: few own bullets on field, or a very fast hit */
        const maxOwn = (obs.t || 0) > 65 ? 4 : 2;
        const okCount = me.bullets <= maxOwn || best.hitT < 0.45;
        if (Math.abs(err) <= turnStep + 1e-9 && me.canFire && okCount && best.hitT < 1.5) {
          /* exact fractional turn: the shot leaves at the validated angle */
          return { move: 0, turn: clamp(err / turnStep, -1, 1), fire: true, aim: best.ang, say: 'fire ' + best.hitId };
        }
        if (Math.abs(err) < 1.5) {
          /* close enough: turn in place to align, hold fire */
          return { move: 0, turn: clamp(err / turnStep, -1, 1), fire: false, aim: best.ang, say: 'aim ' + best.hitId };
        }
      }

      /* 3) navigate: BFS to the nearest enemy, refresh every 12 frames */
      const cellOf = function (t) {
        const c = clamp(Math.floor(t.x / cell), 0, cols - 1);
        const r = clamp(Math.floor(t.y / cell), 0, rows - 1);
        return r * cols + c;
      };
      const mc = cellOf(me);
      let target = null;
      for (let i = 0; i < enemies.length; i++) if (enemies[i].id === mem.targetId) target = enemies[i];
      if (frame - mem.pathFrame >= 12 || !target) {
        const res = bfs(mc, mem.adj, mem.N);
        let bd = Infinity, bc = -1, bid = -1;
        for (let i = 0; i < enemies.length; i++) {
          const e = enemies[i];
          const ec = cellOf(e);
          const d = res.dist[ec] < 0 ? 999 : res.dist[ec];
          const sc = d * 1000 + Math.hypot(e.x - me.x, e.y - me.y);
          if (sc < bd) { bd = sc; bc = ec; bid = e.id; }
        }
        mem.targetId = bid; mem.targetCell = bc;
        const cells = [];
        let u = bc;
        while (u >= 0 && u !== mc && cells.length < mem.N) { cells.push(u); u = res.prev[u]; }
        cells.reverse();
        mem.wps = [];
        for (let i = 0; i < cells.length; i++) {
          mem.wps.push({ x: (cells[i] % cols) * cell + cell / 2, y: Math.floor(cells[i] / cols) * cell + cell / 2 });
        }
        mem.wpi = 0;
        mem.pathFrame = frame;
        for (let i = 0; i < enemies.length; i++) if (enemies[i].id === bid) target = enemies[i];
      }

      let wx = me.x, wy = me.y;
      if (mc === mem.targetCell && target) {
        wx = target.x; wy = target.y; /* same cell: go straight at it */
      } else {
        while (mem.wpi < mem.wps.length &&
               Math.hypot(me.x - mem.wps[mem.wpi].x, me.y - mem.wps[mem.wpi].y) < 12) mem.wpi++;
        if (mem.wpi < mem.wps.length) {
          wx = mem.wps[mem.wpi].x; wy = mem.wps[mem.wpi].y;
        } else if (target) {
          wx = target.x; wy = target.y;
        }
      }
      const desired = Math.atan2(wy - me.y, wx - me.x);
      const err = wrapAng(desired - me.angle);
      const turn = clamp(err / turnStep, -1, 1);
      /* turn in place for big errors, crawl for medium, full speed when aligned */
      const move = Math.abs(err) > 1.0 ? 0 : (Math.abs(err) > 0.5 ? 0.4 : 1);
      const out = { move: move, turn: turn, fire: false, say: 'hunt ' + mem.targetId };
      if (mem.wps.length) {
        out.path = mem.wps.slice(mem.wpi, mem.wpi + 30);
      }
      return out;
    } catch (err) {
      /* never crash the round: a zero frame is survivable */
      return { move: 0, turn: 0, fire: false };
    }
  }
});
