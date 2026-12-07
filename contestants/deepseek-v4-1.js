// Strategy: Stay alive by predicting every bullet (including bounces), dodge when
// threatened, otherwise find a safe bank shot at an enemy using up to three
// bounces. Move toward the nearest enemy with BFS on the cell graph when no
// shot is available. Every shot is simulated for self-danger before firing.

const PI = Math.PI;
const TAU = PI * 2;
const DT = 1 / 60;
const BULLET_SPEED = 185;
const EPS = 1e-5;

function clamp(v, a, b) {
  return v < a ? a : v > b ? b : v;
}

function wrapAngle(a) {
  while (a > PI) a -= TAU;
  while (a < -PI) a += TAU;
  return a;
}

function dist2(x1, y1, x2, y2) {
  const dx = x1 - x2;
  const dy = y1 - y2;
  return dx * dx + dy * dy;
}

function rayRect(px, py, dx, dy, r) {
  let tmin = 0;
  let tmax = 1;

  if (Math.abs(dx) < 1e-9) {
    if (px < r.x0 || px > r.x1) return null;
  } else {
    let t1 = (r.x0 - px) / dx;
    let t2 = (r.x1 - px) / dx;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  }

  if (Math.abs(dy) < 1e-9) {
    if (py < r.y0 || py > r.y1) return null;
  } else {
    let t1 = (r.y0 - py) / dy;
    let t2 = (r.y1 - py) / dy;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tmin) tmin = t1;
    if (t2 < tmax) tmax = t2;
    if (tmin > tmax) return null;
  }

  if (tmin <= EPS || tmin > 1) return null;
  return tmin;
}

function earliestWallHit(px, py, dx, dy, walls) {
  let bestT = Infinity;
  let bestRect = null;

  for (let i = 0; i < walls.length; i++) {
    const t = rayRect(px, py, dx, dy, walls[i]);
    if (t !== null && t < bestT) {
      bestT = t;
      bestRect = walls[i];
    }
  }

  if (!bestRect) return null;

  const x = px + dx * bestT;
  const y = py + dy * bestT;
  let nx = false;
  let ny = false;
  const e = 0.02;

  if (Math.abs(x - bestRect.x0) < e || Math.abs(x - bestRect.x1) < e) nx = true;
  if (Math.abs(y - bestRect.y0) < e || Math.abs(y - bestRect.y1) < e) ny = true;

  if (!nx && !ny) {
    if (Math.abs(dx) > Math.abs(dy)) nx = true;
    else ny = true;
  }

  return { t: bestT, nx, ny };
}

function traceBullet(x, y, angle, maxTime, maxBounces, walls, cb) {
  let vx = Math.cos(angle) * BULLET_SPEED;
  let vy = Math.sin(angle) * BULLET_SPEED;
  let t = 0;
  let bounces = 0;
  const steps = Math.ceil(maxTime / DT) + 1;

  for (let i = 0; i < steps; i++) {
    if (t >= maxTime - 1e-9) break;

    let rem = Math.min(DT, maxTime - t);
    let guard = 0;

    while (rem > 1e-7 && guard++ < 15) {
      const hit = earliestWallHit(x, y, vx * rem, vy * rem, walls);

      if (!hit) {
        x += vx * rem;
        y += vy * rem;
        t += rem;
        rem = 0;
        if (cb(x, y, t, vx, vy, bounces)) return true;
      } else {
        let segT = hit.t;
        if (segT < 1e-6) segT = 1e-6;
        if (segT > 1) segT = 1;

        const moveT = rem * segT;
        x += vx * moveT;
        y += vy * moveT;
        t += moveT;

        if (cb(x, y, t, vx, vy, bounces)) return true;

        if (hit.nx) vx = -vx;
        if (hit.ny) vy = -vy;
        bounces++;

        if (bounces > maxBounces) return false;

        rem -= moveT;
        x += vx * 1e-4;
        y += vy * 1e-4;
      }
    }
  }

  return false;
}

function pointInWalls(x, y, walls) {
  for (let i = 0; i < walls.length; i++) {
    const w = walls[i];
    if (x > w.x0 && x < w.x1 && y > w.y0 && y < w.y1) return true;
  }
  return false;
}

function segmentHitsWalls(x1, y1, x2, y2, walls) {
  for (let i = 0; i <= 6; i++) {
    const t = i / 6;
    const x = x1 + (x2 - x1) * t;
    const y = y1 + (y2 - y1) * t;
    if (pointInWalls(x, y, walls)) return true;
  }
  return false;
}

function wallClearance(x, y, rawWalls) {
  let minD = 1e9;
  for (let i = 0; i < rawWalls.length; i++) {
    const w = rawWalls[i];
    const cx = clamp(x, w.x0, w.x1);
    const cy = clamp(y, w.y0, w.y1);
    const dx = x - cx;
    const dy = y - cy;
    const d = Math.sqrt(dx * dx + dy * dy);
    if (d < minD) minD = d;
  }
  return minD;
}

function canMoveDir(obs, x, y, angle, dist) {
  const ex = x + Math.cos(angle) * dist;
  const ey = y + Math.sin(angle) * dist;

  if (ex < 13 || ex > 627 || ey < 13 || ey > 435) return false;
  if (wallClearance(ex, ey, obs.walls || []) < 14) return false;

  const mx = x + Math.cos(angle) * dist * 0.5;
  const my = y + Math.sin(angle) * dist * 0.5;
  if (wallClearance(mx, my, obs.walls || []) < 14) return false;

  return true;
}

function getEnemies(obs) {
  const arr = [];
  const tanks = obs.tanks || [];
  for (let i = 0; i < tanks.length; i++) {
    const t = tanks[i];
    if (t.alive && t.id !== obs.me.id) arr.push(t);
  }
  return arr;
}

function initMem(obs, mem) {
  if (mem.init) return;

  mem.init = true;
  mem.rules = obs.rules;
  mem.cell = obs.rules.cell;
  mem.cols = obs.rules.cols;
  mem.rows = obs.rules.rows;
  mem.dt = obs.rules.dt;
  mem.turnRate = obs.rules.turnRate;

  mem.walls = [];
  const walls = obs.walls || [];
  for (let i = 0; i < walls.length; i++) {
    const w = walls[i];
    mem.walls.push({
      x0: w.x0 - 3,
      y0: w.y0 - 3,
      x1: w.x1 + 3,
      y1: w.y1 + 3
    });
  }

  mem.rawWalls = walls;
  mem.path = [];
  mem.pathIdx = 0;
  mem.pathFrame = -99999;
  mem.aimFrame = -99999;
  mem.aimAngle = null;
  mem.aimTarget = -1;
  mem.dodgeUntil = 0;
  mem.reverseUntil = 0;
  mem.stuckTurn = 1;
}

function cellOf(x, y, mem) {
  let c = Math.floor(x / mem.cell);
  let r = Math.floor(y / mem.cell);

  if (c < 0) c = 0;
  if (c >= mem.cols) c = mem.cols - 1;
  if (r < 0) r = 0;
  if (r >= mem.rows) r = mem.rows - 1;

  return { c, r, idx: r * mem.cols + c };
}

function cellCenter(c, r, mem) {
  return { x: c * mem.cell + mem.cell / 2, y: r * mem.cell + mem.cell / 2 };
}

function bfsAll(obs, mem, startIdx) {
  const n = mem.cols * mem.rows;
  const dist = new Int16Array(n);
  const prev = new Int16Array(n);
  dist.fill(-1);
  prev.fill(-1);

  const queue = new Int16Array(n);
  let head = 0;
  let tail = 0;

  dist[startIdx] = 0;
  queue[tail++] = startIdx;

  const open = obs.open;
  const cols = mem.cols;
  const rows = mem.rows;

  while (head < tail) {
    const v = queue[head++];
    const r = Math.floor(v / cols);
    const c = v % cols;
    const mask = open[r][c];

    if (mask & 1) {
      const nc = c + 1;
      if (nc < cols) {
        const ni = r * cols + nc;
        if (dist[ni] < 0) {
          dist[ni] = dist[v] + 1;
          prev[ni] = v;
          queue[tail++] = ni;
        }
      }
    }

    if (mask & 2) {
      const nr = r + 1;
      if (nr < rows) {
        const ni = nr * cols + c;
        if (dist[ni] < 0) {
          dist[ni] = dist[v] + 1;
          prev[ni] = v;
          queue[tail++] = ni;
        }
      }
    }

    if (mask & 4) {
      const nc = c - 1;
      if (nc >= 0) {
        const ni = r * cols + nc;
        if (dist[ni] < 0) {
          dist[ni] = dist[v] + 1;
          prev[ni] = v;
          queue[tail++] = ni;
        }
      }
    }

    if (mask & 8) {
      const nr = r - 1;
      if (nr >= 0) {
        const ni = nr * cols + c;
        if (dist[ni] < 0) {
          dist[ni] = dist[v] + 1;
          prev[ni] = v;
          queue[tail++] = ni;
        }
      }
    }
  }

  return { dist, prev };
}

function reconstructPath(mem, prev, startIdx, targetIdx) {
  const arr = [];
  let cur = targetIdx;
  let guard = 0;

  while (cur !== -1 && guard++ < 1000) {
    const r = Math.floor(cur / mem.cols);
    const c = cur % mem.cols;
    arr.push(cellCenter(c, r, mem));

    if (cur === startIdx) break;
    cur = prev[cur];
  }

  arr.reverse();
  return arr;
}

function updatePath(obs, mem, me) {
  const start = cellOf(me.x, me.y, mem);
  const res = bfsAll(obs, mem, start.idx);
  const dist = res.dist;
  const prev = res.prev;

  const enemies = getEnemies(obs);
  let bestIdx = start.idx;
  let bestD = 1e9;

  for (let i = 0; i < enemies.length; i++) {
    const ec = cellOf(enemies[i].x, enemies[i].y, mem);
    const d = dist[ec.idx];
    if (d >= 0 && d < bestD) {
      bestD = d;
      bestIdx = ec.idx;
    }
  }

  if (bestIdx !== start.idx && dist[bestIdx] < 0) {
    bestIdx = start.idx;
  }

  let path = reconstructPath(mem, prev, start.idx, bestIdx);
  if (!path.length) path = [cellCenter(start.c, start.r, mem)];

  mem.path = path;
  mem.pathIdx = 0;
  mem.pathFrame = obs.frame;
}

function driveToAngle(me, desired, mem, urgent) {
  const diff1 = wrapAngle(desired - me.angle);
  const diff2 = wrapAngle(desired + PI - me.angle);

  let target;
  let sign;

  if (Math.abs(diff2) + 0.25 < Math.abs(diff1)) {
    target = diff2;
    sign = -1;
  } else {
    target = diff1;
    sign = 1;
  }

  const turn = clamp(target / (mem.turnRate * mem.dt), -1, 1);
  let move = 0;

  if (urgent) {
    move = sign * (Math.abs(target) > 2.8 ? 0.5 : 1);
  } else {
    if (Math.abs(target) < 0.45) move = sign * 1;
    else if (Math.abs(target) < 1.0) move = sign * 0.35;
    else move = 0;
  }

  return { move, turn };
}

function turnToAngle(me, angle, mem) {
  const diff = wrapAngle(angle - me.angle);
  const turn = clamp(diff / (mem.turnRate * mem.dt), -1, 1);
  return { turn, diff };
}

function followPath(obs, mem, me) {
  const enemies = getEnemies(obs);
  if (!enemies.length) return { move: 0, turn: 0 };

  if (obs.frame - mem.pathFrame > 30 || !mem.path || !mem.path.length) {
    updatePath(obs, mem, me);
  }

  if (!mem.path || !mem.path.length) return { move: 0, turn: 0 };

  while (mem.pathIdx < mem.path.length - 1) {
    const wp = mem.path[mem.pathIdx];
    const dx = wp.x - me.x;
    const dy = wp.y - me.y;
    if (dx * dx + dy * dy < 22 * 22) mem.pathIdx++;
    else break;
  }

  let wp = mem.path[mem.pathIdx];

  if (mem.pathIdx >= mem.path.length - 1) {
    let bestE = null;
    let bestD2 = 1e9;

    for (let i = 0; i < enemies.length; i++) {
      const e = enemies[i];
      const d2 = dist2(e.x, e.y, me.x, me.y);
      if (d2 < bestD2) {
        bestD2 = d2;
        bestE = e;
      }
    }

    if (bestE && bestD2 < 140 * 140) {
      wp = { x: bestE.x, y: bestE.y };
    }
  }

  const dx = wp.x - me.x;
  const dy = wp.y - me.y;
  const d = Math.sqrt(dx * dx + dy * dy);

  if (d < 12) return { move: 0, turn: 0 };

  const desired = Math.atan2(dy, dx);
  return driveToAngle(me, desired, mem, false);
}

function evaluateShot(obs, mem, angle, maxTime, maxBounces, enemies) {
  const me = obs.me;
  const r = obs.rules;
  const sx = me.x + Math.cos(angle) * r.muzzle;
  const sy = me.y + Math.sin(angle) * r.muzzle;

  if (pointInWalls(sx, sy, mem.walls)) return null;
  if (segmentHitsWalls(me.x, me.y, sx, sy, mem.walls)) return null;

  if (!enemies) enemies = getEnemies(obs);

  const result = {
    hit: false,
    hitId: -1,
    hitTime: Infinity,
    bounces: 0,
    self: false
  };

  traceBullet(sx, sy, angle, maxTime, maxBounces, mem.walls, (x, y, t, vx, vy, bounces) => {
    if (t > 0.12) {
      const d2 = dist2(x, y, me.x, me.y);
      if (d2 < 18 * 18) {
        result.self = true;
        return true;
      }
    }

    for (let i = 0; i < enemies.length; i++) {
      const e = enemies[i];
      const ex = e.x + e.vx * t;
      const ey = e.y + e.vy * t;

      if (dist2(x, y, ex, ey) < 15 * 15) {
        result.hit = true;
        result.hitId = e.id;
        result.hitTime = t;
        result.bounces = bounces;
        return true;
      }
    }

    return false;
  });

  if (result.self) result.hit = false;
  return result;
}

function updateAim(obs, mem) {
  const me = obs.me;
  const enemies = getEnemies(obs);

  if (!enemies.length) {
    mem.aimAngle = null;
    mem.aimTarget = -1;
    mem.aimFrame = obs.frame;
    return;
  }

  if (obs.frame - mem.aimFrame < 8) {
    if (mem.aimAngle !== null && mem.aimAngle !== undefined) {
      let alive = false;
      for (let i = 0; i < enemies.length; i++) {
        if (enemies[i].id === mem.aimTarget) {
          alive = true;
          break;
        }
      }
      if (alive) return;
    } else {
      return;
    }
  }

  let best = null;

  function evalAngle(ang) {
    const res = evaluateShot(obs, mem, ang, 2.0, 3, enemies);
    if (res && res.hit && !res.self) {
      const score =
        res.hitTime +
        res.bounces * 0.12 +
        Math.abs(wrapAngle(ang - me.angle)) * 0.02;

      if (!best || score < best.score) {
        best = { angle: ang, score, id: res.hitId };
      }
    }
  }

  for (let i = 0; i < 48; i++) {
    evalAngle(-PI + i * (TAU / 48));
  }

  for (let i = 0; i < enemies.length; i++) {
    const e = enemies[i];
    const base = Math.atan2(e.y - me.y, e.x - me.x);

    for (let k = -3; k <= 3; k++) {
      evalAngle(wrapAngle(base + k * 0.05));
    }
  }

  if (best) {
    const base = best.angle;

    for (let k = -4; k <= 4; k++) {
      if (k === 0) continue;
      evalAngle(wrapAngle(base + k * 0.008));
    }
  }

  if (best) {
    mem.aimAngle = best.angle;
    mem.aimTarget = best.id;
  } else {
    mem.aimAngle = null;
    mem.aimTarget = -1;
  }

  mem.aimFrame = obs.frame;
}

function findDodge(obs, mem) {
  const me = obs.me;
  const bullets = obs.bullets || [];
  let best = null;

  for (let i = 0; i < bullets.length; i++) {
    const b = bullets[i];
    const maxT = Math.min(1.0, obs.rules.bulletLife - b.age);
    if (maxT <= 0.05) continue;

    const ang = Math.atan2(b.vy, b.vx);
    let minD = 1e9;
    let minT = 0;
    let minX = 0;
    let minY = 0;
    let minVX = 0;
    let minVY = 0;

    traceBullet(b.x, b.y, ang, maxT, 20, mem.walls, (x, y, t, vx, vy, bounces) => {
      if (t < 0.03) return false;

      const d = Math.sqrt(dist2(x, y, me.x, me.y));
      if (d < minD) {
        minD = d;
        minT = t;
        minX = x;
        minY = y;
        minVX = vx;
        minVY = vy;
      }
      return false;
    });

    if (minD < 21 && minT < 0.9) {
      if (!best || minT < best.t) {
        best = {
          t: minT,
          d: minD,
          bx: minX,
          by: minY,
          vx: minVX,
          vy: minVY
        };
      }
    }
  }

  if (!best) return null;

  let awayX = me.x - best.bx;
  let awayY = me.y - best.by;

  if (Math.abs(awayX) + Math.abs(awayY) < 0.5) {
    awayX = -best.vy;
    awayY = best.vx;
  }

  const base = Math.atan2(awayY, awayX);
  const candidates = [
    base,
    base + 0.5,
    base - 0.5,
    base + PI / 2,
    base - PI / 2,
    base + PI
  ];

  let chosen = base;
  for (let i = 0; i < candidates.length; i++) {
    if (canMoveDir(obs, me.x, me.y, candidates[i], 26)) {
      chosen = candidates[i];
      break;
    }
  }

  return { angle: chosen, urgent: best.t < 0.35, t: best.t };
}

function canFireSafe(obs, mem, angle) {
  const me = obs.me;
  if (!me.canFire) return false;

  const enemies = getEnemies(obs);
  const res = evaluateShot(obs, mem, angle, 5.5, 40, enemies);

  return !!(res && res.hit && !res.self);
}

function actImpl(obs, mem) {
  initMem(obs, mem);

  const me = obs.me;
  const cmd = { move: 0, turn: 0, fire: false };
  let dodging = false;

  if (obs.t < mem.reverseUntil) {
    cmd.move = -1;
    cmd.turn = mem.stuckTurn * 0.8;
    return cmd;
  }

  const threat = findDodge(obs, mem);

  if (threat) {
    dodging = true;
    const d = driveToAngle(me, threat.angle, mem, true);
    cmd.move = d.move;
    cmd.turn = d.turn;
    cmd.dodging = true;
  } else {
    updateAim(obs, mem);

    if (mem.aimAngle !== null && mem.aimAngle !== undefined) {
      const tr = turnToAngle(me, mem.aimAngle, mem);
      cmd.turn = tr.turn;

      if (Math.abs(tr.diff) < 0.035) {
        cmd.move = 0;
        if (canFireSafe(obs, mem, mem.aimAngle)) {
          cmd.fire = true;
          mem.aimFrame = -99999;
        }
      } else {
        cmd.move = 0;
      }
    } else {
      const d = followPath(obs, mem, me);
      cmd.move = d.move;
      cmd.turn = d.turn;
    }
  }

  if (!dodging && me.blocked > 0.8) {
    mem.reverseUntil = obs.t + 0.45;
    mem.stuckTurn = mem.stuckTurn > 0 ? -1 : 1;
    mem.pathFrame = -99999;
    mem.aimAngle = null;
  }

  if (mem.aimAngle !== null && mem.aimAngle !== undefined) {
    cmd.aim = mem.aimAngle;
  }

  if (dodging) cmd.dodging = true;

  if (mem.path && mem.path.length && !dodging) {
    cmd.path = mem.path.slice(0, 30);
  }

  return cmd;
}

registerAI({
  name: 'BankTank',
  act(obs, mem) {
    try {
      return actImpl(obs, mem);
    } catch (e) {
      return { move: 0, turn: 0, fire: false };
    }
  }
});
