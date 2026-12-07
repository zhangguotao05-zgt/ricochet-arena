// Ricochet combines cell-graph pathfinding, bounced-bullet prediction, led bank shots,
// whole-life self-fire checks, and short-horizon movement rollouts to dodge every bullet.
'use strict';

const TAU = Math.PI * 2;
const INF = 1e30;

function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
function wrap(a) {
  while (a > Math.PI) a -= TAU;
  while (a < -Math.PI) a += TAU;
  return a;
}
function dist2(ax, ay, bx, by) {
  const x = ax - bx, y = ay - by;
  return x * x + y * y;
}
function segmentDist2(ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const d = dx * dx + dy * dy;
  const t = d > 1e-12 ? clamp(-(ax * dx + ay * dy) / d, 0, 1) : 0;
  return dist2(0, 0, ax + dx * t, ay + dy * t);
}
function cellOf(mem, x, y) {
  const c = clamp(Math.floor(x / mem.cell), 0, mem.cols - 1);
  const r = clamp(Math.floor(y / mem.cell), 0, mem.rows - 1);
  return r * mem.cols + c;
}
function cellPoint(mem, i) {
  return {
    x: (i % mem.cols) * mem.cell + mem.cell / 2,
    y: Math.floor(i / mem.cols) * mem.cell + mem.cell / 2
  };
}

// Exact swept collision against a rectangle grown by r with rounded corners.
function wallHit(mem, px, py, dx, dy, r) {
  let bt = INF, bnx = 0, bny = 0;
  const walls = mem.walls;
  for (let i = 0; i < walls.length; i++) {
    const w = walls[i];
    const l = w.x0 - r, rr = w.x1 + r, t = w.y0 - r, b = w.y1 + r;
    if (Math.max(px, px + dx) < l || Math.min(px, px + dx) > rr ||
        Math.max(py, py + dy) < t || Math.min(py, py + dy) > b) continue;

    let q, z;
    if (dx > 1e-12) {
      q = (w.x0 - r - px) / dx;
      if (q >= -1e-9 && q <= 1 && q < bt) {
        z = py + q * dy;
        if (z >= w.y0 - 1e-8 && z <= w.y1 + 1e-8) {
          bt = q; bnx = -1; bny = 0;
        }
      }
    } else if (dx < -1e-12) {
      q = (w.x1 + r - px) / dx;
      if (q >= -1e-9 && q <= 1 && q < bt) {
        z = py + q * dy;
        if (z >= w.y0 - 1e-8 && z <= w.y1 + 1e-8) {
          bt = q; bnx = 1; bny = 0;
        }
      }
    }
    if (dy > 1e-12) {
      q = (w.y0 - r - py) / dy;
      if (q >= -1e-9 && q <= 1 && q < bt) {
        z = px + q * dx;
        if (z >= w.x0 - 1e-8 && z <= w.x1 + 1e-8) {
          bt = q; bnx = 0; bny = -1;
        }
      }
    } else if (dy < -1e-12) {
      q = (w.y1 + r - py) / dy;
      if (q >= -1e-9 && q <= 1 && q < bt) {
        z = px + q * dx;
        if (z >= w.x0 - 1e-8 && z <= w.x1 + 1e-8) {
          bt = q; bnx = 0; bny = 1;
        }
      }
    }

    const aa = dx * dx + dy * dy;
    if (aa < 1e-16) continue;
    for (let k = 0; k < 4; k++) {
      const cx = (k & 1) ? w.x1 : w.x0;
      const cy = (k & 2) ? w.y1 : w.y0;
      const ox = px - cx, oy = py - cy;
      const bb = 2 * (ox * dx + oy * dy);
      const cc = ox * ox + oy * oy - r * r;
      const disc = bb * bb - 4 * aa * cc;
      if (disc < 0) continue;
      q = (-bb - Math.sqrt(disc)) / (2 * aa);
      if (q < -1e-9 || q > 1 || q >= bt) continue;
      const hx = px + q * dx, hy = py + q * dy;
      const outsideX = (k & 1) ? hx >= w.x1 - 1e-7 : hx <= w.x0 + 1e-7;
      const outsideY = (k & 2) ? hy >= w.y1 - 1e-7 : hy <= w.y0 + 1e-7;
      if (!outsideX || !outsideY) continue;
      const nx = (hx - cx) / r, ny = (hy - cy) / r;
      if (dx * nx + dy * ny < 0) {
        bt = q; bnx = nx; bny = ny;
      }
    }
  }
  return bt < INF ? { t: Math.max(0, bt), nx: bnx, ny: bny } : null;
}

// Advance one bullet for one frame, retaining every bounce point.
function stepBullet(mem, s) {
  const points = [{ x: s.x, y: s.y, u: 0 }];
  let left = mem.bulletStep, used = 0;
  for (let n = 0; n < 9 && left > 1e-9; n++) {
    const dx = s.dx * left, dy = s.dy * left;
    const h = wallHit(mem, s.x, s.y, dx, dy, mem.bulletRadius);
    if (!h) {
      s.x += dx; s.y += dy;
      points.push({ x: s.x, y: s.y, u: 1 });
      return points;
    }
    s.x += dx * h.t;
    s.y += dy * h.t;
    used += left * h.t / mem.bulletStep;
    points.push({ x: s.x, y: s.y, u: clamp(used, 0, 1) });
    const dot = s.dx * h.nx + s.dy * h.ny;
    s.dx -= 2 * dot * h.nx;
    s.dy -= 2 * dot * h.ny;
    s.x += h.nx * 1e-7;
    s.y += h.ny * 1e-7;
    left *= 1 - h.t;
    s.bounces++;
  }
  return points;
}

function pushOut(mem, p) {
  const R = mem.tankRadius;
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < mem.walls.length; i++) {
      const w = mem.walls[i];
      if (p.x >= w.x0 && p.x <= w.x1 && p.y >= w.y0 && p.y <= w.y1) {
        const dl = p.x - w.x0, dr = w.x1 - p.x;
        const dt = p.y - w.y0, db = w.y1 - p.y;
        const m = Math.min(dl, dr, dt, db);
        if (m === dl) p.x = w.x0 - R;
        else if (m === dr) p.x = w.x1 + R;
        else if (m === dt) p.y = w.y0 - R;
        else p.y = w.y1 + R;
        continue;
      }
      const qx = clamp(p.x, w.x0, w.x1);
      const qy = clamp(p.y, w.y0, w.y1);
      let dx = p.x - qx, dy = p.y - qy;
      const d = Math.hypot(dx, dy);
      if (d < R && d > 1e-12) {
        p.x = qx + dx * R / d;
        p.y = qy + dy * R / d;
      }
    }
    p.x = clamp(p.x, mem.tankRadius, mem.width - mem.tankRadius);
    p.y = clamp(p.y, mem.tankRadius, mem.height - mem.tankRadius);
  }
  return p;
}

function spawnClear(mem, x, y, a) {
  const dx = Math.cos(a) * mem.muzzle, dy = Math.sin(a) * mem.muzzle;
  return !wallHit(mem, x, y, dx, dy, mem.bulletRadius);
}

function predictEnemy(e, t) {
  // Recent velocity is useful initially, but is discounted as the enemy turns.
  const k = t <= 0.45 ? t : 0.45 + (t - 0.45) * 0.4;
  return { x: e.x + e.vx * k, y: e.y + e.vy * k };
}

// Trace a prospective shot. With enemies=true it stops at the first predicted hit.
function shotTrace(mem, obs, angle, frames, enemies) {
  const me = obs.me;
  if (!spawnClear(mem, me.x, me.y, angle)) {
    return { blocked: true, hit: null, selfTime: INF, minSelf: INF };
  }
  const s = {
    x: me.x + Math.cos(angle) * mem.muzzle,
    y: me.y + Math.sin(angle) * mem.muzzle,
    dx: Math.cos(angle), dy: Math.sin(angle), bounces: 0
  };
  let minSelf2 = INF;
  const targets = [];
  if (enemies) {
    for (const e of obs.tanks || []) {
      if (e.alive && e.id !== me.id) targets.push(e);
    }
  }
  for (let f = 0; f < frames; f++) {
    const pts = stepBullet(mem, s);
    for (let j = 1; j < pts.length; j++) {
      const a = pts[j - 1], b = pts[j];
      if ((f + b.u) * mem.dt >= mem.selfSafe) {
        const d = segmentDist2(a.x - me.x, a.y - me.y, b.x - me.x, b.y - me.y);
        if (d < minSelf2) minSelf2 = d;
        if (d <= mem.hitRadius * mem.hitRadius) {
          return {
            blocked: false, hit: null,
            selfTime: (f + a.u) * mem.dt,
            minSelf: Math.sqrt(minSelf2)
          };
        }
      }
      for (let k = 0; k < targets.length; k++) {
        const e = targets[k];
        const p0 = predictEnemy(e, (f + a.u) * mem.dt);
        const p1 = predictEnemy(e, (f + b.u) * mem.dt);
        const d = segmentDist2(a.x - p0.x, a.y - p0.y, b.x - p1.x, b.y - p1.y);
        if (d <= mem.hitRadius * mem.hitRadius) {
          return {
            blocked: false,
            hit: {
              id: e.id,
              time: (f + (a.u + b.u) * 0.5) * mem.dt,
              bounces: s.bounces
            },
            selfTime: INF,
            minSelf: Math.sqrt(minSelf2)
          };
        }
      }
    }
  }
  return {
    blocked: false, hit: null, selfTime: INF,
    minSelf: minSelf2 < INF ? Math.sqrt(minSelf2) : INF
  };
}

function predictBullets(mem, obs, frames) {
  const out = [];
  for (const b of obs.bullets || []) {
    const speed = Math.hypot(b.vx, b.vy);
    if (speed < 1e-9) continue;
    const s = {
      x: b.x, y: b.y,
      dx: b.vx / speed, dy: b.vy / speed,
      bounces: b.bounces || 0
    };
    const p = { owner: b.owner, age: b.age, frames: [] };
    for (let f = 0; f < frames; f++) {
      if (b.age + f * mem.dt >= mem.bulletLife) {
        p.frames.push(null);
      } else {
        p.frames.push(stepBullet(mem, s));
      }
    }
    out.push(p);
  }
  return out;
}

function dangerFrame(mem, pred, f, x0, y0, x1, y1) {
  const pts = pred.frames[f];
  if (!pts) return INF;
  let best = INF;
  for (let j = 1; j < pts.length; j++) {
    const a = pts[j - 1], b = pts[j];
    if (pred.owner === mem.id &&
        pred.age + (f + b.u) * mem.dt <= mem.selfSafe + 1e-9) continue;
    const tx0 = x0 + (x1 - x0) * a.u, ty0 = y0 + (y1 - y0) * a.u;
    const tx1 = x0 + (x1 - x0) * b.u, ty1 = y0 + (y1 - y0) * b.u;
    const d = segmentDist2(a.x - tx0, a.y - ty0, b.x - tx1, b.y - ty1);
    if (d < best) best = d;
  }
  return best;
}

function turnTo(mem, angle, current) {
  return clamp(wrap(angle - current) / (mem.turnRate * mem.dt), -1, 1);
}

function evalCommand(mem, obs, cmd, frames, predictions, goal) {
  let x = obs.me.x, y = obs.me.y, angle = obs.me.angle;
  let min2 = INF, blocked = 0;
  for (let f = 0; f < frames; f++) {
    const ox = x, oy = y;
    const tr = cmd.aim === undefined ? cmd.turn : turnTo(mem, cmd.aim, angle);
    angle = wrap(angle + tr * mem.turnRate * mem.dt);
    const mv = clamp(cmd.move, -1, 1);
    const d = mv * (mv >= 0 ? mem.speed : mem.reverseSpeed) * mem.dt;
    const p = pushOut(mem, { x: x + Math.cos(angle) * d, y: y + Math.sin(angle) * d });
    x = p.x; y = p.y;
    blocked += Math.max(0, Math.abs(d) - Math.hypot(x - ox, y - oy));

    for (let k = 0; k < predictions.length; k++) {
      const d2 = dangerFrame(mem, predictions[k], f, ox, oy, x, y);
      if (d2 < min2) min2 = d2;
      if (d2 <= mem.hitRadius * mem.hitRadius) {
        return {
          hit: f, minClear: Math.sqrt(min2), blocked,
          goalDist: goal ? Math.hypot(x - goal.x, y - goal.y) : 0
        };
      }
    }
  }
  return {
    hit: INF,
    minClear: min2 < INF ? Math.sqrt(min2) : INF,
    blocked,
    goalDist: goal ? Math.hypot(x - goal.x, y - goal.y) : 0
  };
}

function buildRoute(mem, start, target) {
  const n = mem.cols * mem.rows;
  const dist = new Int16Array(n);
  dist.fill(-1);
  const queue = new Int16Array(n);
  let h = 0, t = 0;
  queue[t++] = target;
  dist[target] = 0;
  while (h < t) {
    const cur = queue[h++];
    const ns = mem.graph[cur] || [];
    for (let i = 0; i < ns.length; i++) {
      const v = ns[i];
      if (dist[v] < 0) {
        dist[v] = dist[cur] + 1;
        queue[t++] = v;
      }
    }
  }
  const route = [start];
  let cur = start;
  for (let guard = 0; guard < n && cur !== target; guard++) {
    const ns = mem.graph[cur] || [];
    let next = -1;
    for (let i = 0; i < ns.length; i++) {
      if (dist[ns[i]] >= 0 && dist[ns[i]] === dist[cur] - 1) {
        next = ns[i];
        break;
      }
    }
    if (next < 0) break;
    route.push(next);
    cur = next;
  }
  mem.route = route;
  mem.routeStart = start;
  mem.routeTarget = target;
}

function chooseTarget(mem, obs) {
  const me = obs.me;
  const enemies = (obs.tanks || []).filter(e => e.alive && e.id !== me.id);
  if (!enemies.length) {
    mem.targetId = -1;
    return null;
  }
  let old = null;
  for (const e of enemies) if (e.id === mem.targetId) old = e;
  if (old && obs.frame - (mem.targetChosen || 0) < 45) return old;
  let best = enemies[0], bs = INF;
  for (const e of enemies) {
    let s = Math.hypot(e.x - me.x, e.y - me.y);
    if (e.id === mem.targetId) s -= 55;
    if (obs.tanks.length > 3) s += e.bullets * 4;
    if (s < bs) { bs = s; best = e; }
  }
  mem.targetId = best.id;
  mem.targetChosen = obs.frame;
  return best;
}

function leadAngle(mem, e, me) {
  let t = Math.hypot(e.x - me.x, e.y - me.y) / mem.bulletSpeed;
  for (let i = 0; i < 2; i++) {
    const p = predictEnemy(e, t);
    t = Math.hypot(p.x - me.x, p.y - me.y) / mem.bulletSpeed;
  }
  const p = predictEnemy(e, t);
  return Math.atan2(p.y - me.y, p.x - me.x);
}

function scanShots(mem, obs) {
  const me = obs.me;
  const enemies = (obs.tanks || []).filter(e => e.alive && e.id !== me.id);
  mem.aim = null;
  if (!enemies.length || me.bullets >= mem.maxBullets) return;

  const first = obs.frame <= 1;
  const n = first ? 220 : ((obs.tanks || []).length > 4 ? 112 : 144);
  const horizon = first ? 120 : 84;
  const angles = [];
  for (let i = 0; i < n; i++) angles.push({ a: -Math.PI + TAU * i / n, direct: false });
  for (const e of enemies) angles.push({ a: leadAngle(mem, e, me), direct: true });
  if (mem.previousAim !== undefined) angles.push({ a: mem.previousAim, direct: false });

  let best = null, bs = INF;
  for (const c of angles) {
    const r = shotTrace(mem, obs, c.a, horizon, true);
    if (!r.hit) continue;
    let score = r.hit.time * 24 + r.hit.bounces * 2.5;
    score += Math.abs(wrap(c.a - me.angle)) * 1.4;
    if (r.hit.id === mem.targetId) score -= 5;
    if (c.direct) score -= 5;
    if (score < bs) {
      bs = score;
      best = { angle: c.a, frame: obs.frame, hit: r.hit, score };
    }
  }
  mem.aim = best;
  mem.previousAim = best ? best.angle : undefined;
  mem.nextScan = obs.frame + (first ? 8 : 12);
}

function safeWholeLife(mem, obs, angle) {
  const r = shotTrace(mem, obs, angle, Math.ceil(mem.bulletLife / mem.dt), false);
  // Never knowingly send a bullet back through our present position.
  return !r.blocked && r.selfTime === INF && r.minSelf > mem.hitRadius + 1.2;
}

function clearAhead(mem, obs, distance) {
  const me = obs.me;
  const dx = Math.cos(me.angle), dy = Math.sin(me.angle);
  let x = me.x, y = me.y;
  const steps = 8;
  for (let i = 0; i < steps; i++) {
    const p = pushOut(mem, { x: x + dx * distance / steps, y: y + dy * distance / steps });
    x = p.x; y = p.y;
  }
  return Math.hypot(x - me.x, y - me.y) > distance * 0.72;
}

function enemyAiming(mem, obs) {
  const me = obs.me;
  for (const e of obs.tanks || []) {
    if (!e.alive || e.id === me.id || e.bullets >= mem.maxBullets || e.cooldown > 0.25) continue;
    const d = Math.hypot(me.x - e.x, me.y - e.y);
    if (d > 340 || d < 20) continue;
    const a = Math.atan2(me.y - e.y, me.x - e.x);
    if (Math.abs(wrap(a - e.angle)) > 0.065) continue;
    const len = Math.max(0, d - 18);
    if (!wallHit(mem, e.x, e.y, Math.cos(a) * len, Math.sin(a) * len, mem.bulletRadius)) {
      return true;
    }
    return false;
  }
  return false;
}

function initialize(mem, obs) {
  const r = obs.rules || {};
  mem.id = obs.me.id;
  mem.cell = r.cell || 64;
  mem.cols = r.cols || 10;
  mem.rows = r.rows || 7;
  mem.width = r.width || 640;
  mem.height = r.height || 448;
  mem.tankRadius = r.tankRadius || 13;
  mem.bulletRadius = r.bulletRadius || 3;
  mem.hitRadius = r.hitRadius || 16;
  mem.muzzle = r.muzzle || 17;
  mem.speed = r.speed || 92;
  mem.reverseSpeed = r.reverseSpeed || 62;
  mem.turnRate = r.turnRate || 3.4;
  mem.bulletSpeed = r.bulletSpeed || 185;
  mem.bulletLife = r.bulletLife || 5.5;
  mem.maxBullets = r.maxBullets || 5;
  mem.selfSafe = r.selfSafe || 0.12;
  mem.dt = r.dt || 1 / 60;
  mem.bulletStep = mem.bulletSpeed * mem.dt;
  mem.walls = obs.walls || [];
  mem.graph = [];
  const open = obs.open || [];
  for (let y = 0; y < mem.rows; y++) {
    for (let x = 0; x < mem.cols; x++) {
      const i = y * mem.cols + x;
      const mask = open[y] && open[y][x] !== undefined ? open[y][x] : 0;
      const ns = [];
      if ((mask & 1) && x + 1 < mem.cols) ns.push(i + 1);
      if ((mask & 2) && y + 1 < mem.rows) ns.push(i + mem.cols);
      if ((mask & 4) && x > 0) ns.push(i - 1);
      if ((mask & 8) && y > 0) ns.push(i - mem.cols);
      mem.graph[i] = ns;
    }
  }
  mem.targetId = -1;
  mem.nextScan = 0;
  mem.recover = 0;
  mem.route = [];
  mem.initialized = true;
}

registerAI({
  name: 'Ricochet',
  act(obs, mem) {
    try {
      if (!mem.initialized) initialize(mem, obs);
      const me = obs.me;
      const target = chooseTarget(mem, obs);
      const start = cellOf(mem, me.x, me.y);

      if (me.blocked > 0.72 && mem.recover <= 0) mem.recover = 22;
      if (mem.recover > 0) mem.recover--;

      // Keep roughly 1.1 seconds of every real bullet, including our own.
      const predictions = predictBullets(mem, obs, 66);
      if (obs.frame >= mem.nextScan) scanShots(mem, obs);

      let goal = null;
      let desired = me.angle;
      if (target) {
        const targetCell = cellOf(mem, target.x, target.y);
        if (mem.routeStart !== start || mem.routeTarget !== targetCell || obs.frame % 30 === 0) {
          buildRoute(mem, start, targetCell);
        }
        let ri = mem.route.length > 1 ? 1 : 0;
        if (mem.route.length > 2) {
          const p = cellPoint(mem, mem.route[1]);
          if (Math.hypot(p.x - me.x, p.y - me.y) < 17) ri = 2;
        }
        if (mem.route.length && start !== targetCell) goal = cellPoint(mem, mem.route[ri]);
        else goal = { x: target.x, y: target.y };
        desired = Math.atan2(goal.y - me.y, goal.x - me.x);
      }

      const usefulAim = mem.aim && obs.frame - mem.aim.frame < 36;
      let normal;
      if (mem.recover > 0) {
        normal = {
          move: -1,
          turn: ((mem.id + (obs.round || 0)) & 1) ? 0.9 : -0.9
        };
      } else if (usefulAim) {
        desired = mem.aim.angle;
        const diff = Math.abs(wrap(desired - me.angle));
        let mv = 0;
        if (diff < 0.035 && !me.canFire && clearAhead(mem, obs, 26)) mv = 0.22;
        normal = { move: mv, turn: turnTo(mem, desired, me.angle), aim: desired };
        goal = null;
      } else if (target) {
        const d = Math.hypot(target.x - me.x, target.y - me.y);
        if (d < 48) {
          desired = Math.atan2(target.y - me.y, target.x - me.x);
          normal = { move: -0.75, turn: turnTo(mem, desired, me.angle), aim: desired };
        } else if ((obs.tanks || []).length > 3 && d < 115 && obs.t < 68) {
          desired = Math.atan2(me.y - target.y, me.x - target.x);
          normal = { move: 0.85, turn: turnTo(mem, desired, me.angle), aim: desired };
        } else {
          const diff = Math.abs(wrap(desired - me.angle));
          const mv = diff > 0.95 ? 0 : diff > 0.45 ? 0.35 : 1;
          normal = { move: mv, turn: turnTo(mem, desired, me.angle), aim: desired };
        }
        if (!usefulAim && enemyAiming(mem, obs)) {
          normal = {
            move: 0.85,
            turn: (mem.id & 1) ? 0.7 : -0.7
          };
        }
      } else {
        normal = { move: 0, turn: 0 };
      }

      // Roll out the intended command first; only search widely when it is unsafe.
      const horizon = 54;
      const nr = evalCommand(mem, obs, normal, horizon, predictions, goal);
      let chosen = normal, chosenRisk = nr;
      let dodging = false;
      if (nr.hit < INF || nr.minClear < mem.hitRadius + 5) {
        const candidates = [
          normal,
          { move: 0, turn: 0 },
          { move: 1, turn: 0 },
          { move: -1, turn: 0 },
          { move: 1, turn: 1 },
          { move: 1, turn: -1 },
          { move: -1, turn: 1 },
          { move: -1, turn: -1 },
          { move: 0.65, turn: 0.55 },
          { move: 0.65, turn: -0.55 },
          { move: -0.65, turn: 0.55 },
          { move: -0.65, turn: -0.55 },
          { move: 0, turn: 1 },
          { move: 0, turn: -1 }
        ];
        if (usefulAim) {
          candidates.push(
            { move: 1, turn: normal.turn, aim: desired },
            { move: -1, turn: normal.turn, aim: desired }
          );
        }
        let bs = INF;
        for (const c of candidates) {
          const r = evalCommand(mem, obs, c, horizon, predictions, goal);
          let score = r.hit < INF ? 100000 - r.hit * 100 : 0;
          if (r.minClear < 25) score += (25 - r.minClear) * 28;
          score += r.goalDist * 0.012 + r.blocked * 0.1;
          score += Math.abs(c.move - normal.move) * 0.4;
          if (score < bs) {
            bs = score;
            chosen = c;
            chosenRisk = r;
          }
        }
        dodging = chosen !== normal || nr.hit < INF;
      }

      let fire = false;
      if (!dodging && usefulAim && me.canFire && mem.recover <= 0) {
        const after = wrap(me.angle + clamp(chosen.turn, -1, 1) * mem.turnRate * mem.dt);
        if (Math.abs(wrap(mem.aim.angle - after)) < 0.012) {
          const check = shotTrace(mem, obs, mem.aim.angle, 132, true);
          if (check.hit && check.hit.time < 2.2 && safeWholeLife(mem, obs, mem.aim.angle)) {
            fire = true;
            mem.lastFire = obs.frame;
          }
        }
      }

      const path = [];
      for (let i = 0; i < mem.route.length && path.length < 30; i++) {
        path.push(cellPoint(mem, mem.route[i]));
      }
      return {
        move: clamp(chosen.move || 0, -1, 1),
        turn: clamp(chosen.turn || 0, -1, 1),
        fire,
        say: dodging ? 'dodge' : mem.recover > 0 ? 'recover' : usefulAim ? 'bank shot' :
          target ? 'hunt ' + target.id : 'hold',
        path,
        aim: usefulAim ? mem.aim.angle : desired,
        dodging
      };
    } catch (e) {
      return { move: 0, turn: 0, fire: false };
    }
  }
});
