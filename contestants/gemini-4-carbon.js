/*
 * ApexRicochet — Tournament Tank AI
 *
 * Overall Strategy:
 * 1. Exact Physics Core: Replicates the simulator's exact continuous Minkowski-rounded
 *    wall collision (radius-3 corner arcs + flat faces) for bullet bounces, muzzle-block
 *    checks, and multi-pass tank wall-sliding + tank-tank separation.
 * 2. 75-Frame Trajectory Dodging (Top Priority): Pre-traces every bullet on the field
 *    (including our own once age >= 0.12s) 1.25s ahead with exact bounces. Evaluates 24
 *    two-phase maneuver rollouts (curves, pivots, reverses, jukes) using exact tank
 *    wall-sliding physics to guarantee survival and avoid getting pinned in corners.
 * 3. Two-Stage 360-Degree Bank-Shot Solver & Full 5.5s Safety Gate: Scans 144 angles +
 *    direct lead seeds through 0-4 bounces against wall-clamped enemy trajectories,
 *    accounting for the exact hull rotation delay needed to aim. Refines hit cones at
 *    sub-degree resolution and simulates the full 5.5s bullet lifetime to reject any shot
 *    that could bounce back near our planned trajectory. Enforces ammo reserve discipline.
 * 4. Mode-Adaptive 70-Cell Tactical Planner (FFA vs 1v1 Duel): Precomputes all-pairs
 *    maze distances and sightlines on frame 1. In FFA (3+ tanks), avoids dead ends,
 *    bullet storms, and multi-enemy crossfire while sniping from flanks. In 1v1 Duels,
 *    pressures from 1-bounce corner angles and tightens engagement range to prevent draws.
 * 5. Fixed-Hull Navigation: Uses slab-padded string-pulling for corner-clear paths,
 *    pivots in place on sharp turns, reverses smoothly when retreating or unsticking,
 *    and locks hull aim cleanly right before firing.
 */

const PI = Math.PI;
const TWO_PI = PI * 2;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function wrapPi(a) {
  if (a > 10 || a < -10) a = a % TWO_PI;
  while (a > PI) a -= TWO_PI;
  while (a < -PI) a += TWO_PI;
  return a;
}

function pointSegDistSq(px, py, ax, ay, bx, by) {
  const abx = bx - ax;
  const aby = by - ay;
  const len2 = abx * abx + aby * aby;
  let t = 0;
  if (len2 > 1e-12) {
    t = ((px - ax) * abx + (py - ay) * aby) / len2;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const dx = px - (ax + abx * t);
  const dy = py - (ay + aby * t);
  return dx * dx + dy * dy;
}

// Flat Float64Array [x0, y0, x1, y1, ...] for fast wall iteration
function buildWallData(walls) {
  if (!walls || !walls.length) return new Float64Array(0);
  const n = walls.length;
  const data = new Float64Array(n * 4);
  for (let i = 0; i < n; i++) {
    const w = walls[i];
    const j = i * 4;
    data[j] = Math.min(w.x0, w.x1);
    data[j + 1] = Math.min(w.y0, w.y1);
    data[j + 2] = Math.max(w.x0, w.x1);
    data[j + 3] = Math.max(w.y0, w.y1);
  }
  return data;
}

function filterLocalWalls(wallData, cx, cy, reach) {
  const indices = [];
  for (let i = 0; i < wallData.length; i += 4) {
    if (
      cx + reach >= wallData[i] &&
      cx - reach <= wallData[i + 2] &&
      cy + reach >= wallData[i + 1] &&
      cy - reach <= wallData[i + 3]
    ) {
      indices.push(i);
    }
  }
  const local = new Float64Array(indices.length * 4);
  for (let k = 0; k < indices.length; k++) {
    const src = indices[k];
    const dst = k * 4;
    local[dst] = wallData[src];
    local[dst + 1] = wallData[src + 1];
    local[dst + 2] = wallData[src + 2];
    local[dst + 3] = wallData[src + 3];
  }
  return local;
}

// Exact Step 2 wall push: two passes over walls + arena clamp
function pushOutTank(pos, wallData, tankR, width, height) {
  let x = pos.x;
  let y = pos.y;
  const r2 = tankR * tankR;
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < wallData.length; i += 4) {
      const x0 = wallData[i];
      const y0 = wallData[i + 1];
      const x1 = wallData[i + 2];
      const y1 = wallData[i + 3];
      const cx = x < x0 ? x0 : x > x1 ? x1 : x;
      const cy = y < y0 ? y0 : y > y1 ? y1 : y;
      const dx = x - cx;
      const dy = y - cy;
      const d2 = dx * dx + dy * dy;
      if (d2 === 0) {
        const dl = x - x0;
        const dr = x1 - x;
        const dt = y - y0;
        const db = y1 - y;
        const m = Math.min(dl, dr, dt, db);
        if (m === dl) x = x0 - tankR;
        else if (m === dr) x = x1 + tankR;
        else if (m === dt) y = y0 - tankR;
        else y = y1 + tankR;
      } else if (d2 < r2) {
        const d = Math.sqrt(d2);
        x = cx + (dx / d) * tankR;
        y = cy + (dy / d) * tankR;
      }
    }
  }
  pos.x = clamp(x, tankR, width - tankR);
  pos.y = clamp(y, tankR, height - tankR);
}

// Segment vs padded-wall slab test for corner-safe tank navigation
function isSegmentBlockedByWalls(ax, ay, bx, by, pad, wallData) {
  const dx = bx - ax;
  const dy = by - ay;
  for (let i = 0; i < wallData.length; i += 4) {
    const x0 = wallData[i] - pad;
    const y0 = wallData[i + 1] - pad;
    const x1 = wallData[i + 2] + pad;
    const y1 = wallData[i + 3] + pad;
    let t0 = 0;
    let t1 = 1;
    if (Math.abs(dx) < 1e-12) {
      if (ax < x0 || ax > x1) continue;
    } else {
      const inv = 1 / dx;
      let s0 = (x0 - ax) * inv;
      let s1 = (x1 - ax) * inv;
      if (s0 > s1) { const tmp = s0; s0 = s1; s1 = tmp; }
      if (s0 > t0) t0 = s0;
      if (s1 < t1) t1 = s1;
      if (t0 > t1) continue;
    }
    if (Math.abs(dy) < 1e-12) {
      if (ay < y0 || ay > y1) continue;
    } else {
      const inv = 1 / dy;
      let s0 = (y0 - ay) * inv;
      let s1 = (y1 - ay) * inv;
      if (s0 > s1) { const tmp = s0; s0 = s1; s1 = tmp; }
      if (s0 > t0) t0 = s0;
      if (s1 < t1) t1 = s1;
      if (t0 > t1) continue;
    }
    return true;
  }
  return false;
}

// Exact Step 5 raycast against wall rectangles grown by r=3 with rounded radius-3 corners
const _rayHit = { hit: false, s: 0, nx: 0, ny: 0 };
function raycastExpandedWalls(px, py, ux, uy, maxDist, wallData, bulletR) {
  let bestS = maxDist + 1;
  let hitNx = 0;
  let hitNy = 0;
  let found = false;
  const r = bulletR;
  const r2 = r * r;
  const pad = r + 0.002;
  const minX = ux >= 0 ? px - 0.002 : px + ux * maxDist - 0.002;
  const maxX = ux >= 0 ? px + ux * maxDist + 0.002 : px + 0.002;
  const minY = uy >= 0 ? py - 0.002 : py + uy * maxDist - 0.002;
  const maxY = uy >= 0 ? py + uy * maxDist + 0.002 : py + 0.002;

  for (let i = 0; i < wallData.length; i += 4) {
    const x0 = wallData[i];
    const y0 = wallData[i + 1];
    const x1 = wallData[i + 2];
    const y1 = wallData[i + 3];
    if (maxX < x0 - pad || minX > x1 + pad || maxY < y0 - pad || minY > y1 + pad) {
      continue;
    }

    // Flat faces (approaching only)
    if (ux > 1e-12) {
      const s = (x0 - r - px) / ux;
      if (s >= -1e-7 && s <= maxDist && s < bestS) {
        const sc = s < 0 ? 0 : s;
        const hy = py + uy * sc;
        if (hy >= y0 - 1e-7 && hy <= y1 + 1e-7) {
          bestS = sc; hitNx = -1; hitNy = 0; found = true;
        }
      }
    } else if (ux < -1e-12) {
      const s = (x1 + r - px) / ux;
      if (s >= -1e-7 && s <= maxDist && s < bestS) {
        const sc = s < 0 ? 0 : s;
        const hy = py + uy * sc;
        if (hy >= y0 - 1e-7 && hy <= y1 + 1e-7) {
          bestS = sc; hitNx = 1; hitNy = 0; found = true;
        }
      }
    }

    if (uy > 1e-12) {
      const s = (y0 - r - py) / uy;
      if (s >= -1e-7 && s <= maxDist && s < bestS) {
        const sc = s < 0 ? 0 : s;
        const hx = px + ux * sc;
        if (hx >= x0 - 1e-7 && hx <= x1 + 1e-7) {
          bestS = sc; hitNx = 0; hitNy = -1; found = true;
        }
      }
    } else if (uy < -1e-12) {
      const s = (y1 + r - py) / uy;
      if (s >= -1e-7 && s <= maxDist && s < bestS) {
        const sc = s < 0 ? 0 : s;
        const hx = px + ux * sc;
        if (hx >= x0 - 1e-7 && hx <= x1 + 1e-7) {
          bestS = sc; hitNx = 0; hitNy = 1; found = true;
        }
      }
    }

    // 4 rounded corners of radius r
    for (let cIdx = 0; cIdx < 4; cIdx++) {
      const cx = (cIdx & 1) === 0 ? x0 : x1;
      const cy = cIdx < 2 ? y0 : y1;
      const dx = px - cx;
      const dy = py - cy;
      const b = ux * dx + uy * dy;
      if (b >= -1e-12) continue;
      const c = dx * dx + dy * dy - r2;
      const disc = b * b - c;
      if (disc <= 0) continue;
      const s = -b - Math.sqrt(disc);
      if (s >= -1e-7 && s <= maxDist && s < bestS) {
        const sc = s < 0 ? 0 : s;
        const hx = px + ux * sc;
        const hy = py + uy * sc;
        const okX = (cIdx & 1) === 0 ? hx <= x0 + 1e-5 : hx >= x1 - 1e-5;
        const okY = cIdx < 2 ? hy <= y0 + 1e-5 : hy >= y1 - 1e-5;
        if (okX && okY) {
          const inv = 1 / Math.hypot(hx - cx, hy - cy);
          bestS = sc;
          hitNx = (hx - cx) * inv;
          hitNy = (hy - cy) * inv;
          found = true;
        }
      }
    }
  }

  _rayHit.hit = found;
  _rayHit.s = bestS;
  _rayHit.nx = hitNx;
  _rayHit.ny = hitNy;
  return _rayHit;
}

// Exact Step 4 check: radius-3 bullet from tank center to muzzle touching any wall
function isMuzzleBlocked(tx, ty, angle, muzzleLen, bulletR, wallData) {
  const r2 = bulletR * bulletR;
  for (let i = 0; i < wallData.length; i += 4) {
    const cx = clamp(tx, wallData[i], wallData[i + 2]);
    const cy = clamp(ty, wallData[i + 1], wallData[i + 3]);
    const dx = tx - cx;
    const dy = ty - cy;
    if (dx * dx + dy * dy <= r2) return true;
  }
  const ux = Math.cos(angle);
  const uy = Math.sin(angle);
  const h = raycastExpandedWalls(tx, ty, ux, uy, muzzleLen + 0.02, wallData, bulletR);
  return h.hit && h.s <= muzzleLen + 1e-5;
}

// Continuous bounce-to-bounce bullet tracer (fast for multi-second shot simulation)
function traceBulletPath(startX, startY, ux, uy, speed, maxTime, maxBounces, wallData, bulletR) {
  const segs = [];
  let x = startX;
  let y = startY;
  let dx = ux;
  let dy = uy;
  let t = 0;
  let bounces = 0;

  for (let iter = 0; iter < 48 && t < maxTime - 1e-7; iter++) {
    const remDist = (maxTime - t) * speed;
    const h = raycastExpandedWalls(x, y, dx, dy, remDist, wallData, bulletR);
    if (!h.hit) {
      const nx = x + dx * remDist;
      const ny = y + dy * remDist;
      segs.push({ ax: x, ay: y, bx: nx, by: ny, ux: dx, uy: dy, t0: t, t1: maxTime, bounces });
      break;
    }
    const dtHit = h.s / speed;
    const nx = x + dx * h.s;
    const ny = y + dy * h.s;
    if (h.s > 1e-8) {
      segs.push({ ax: x, ay: y, bx: nx, by: ny, ux: dx, uy: dy, t0: t, t1: t + dtHit, bounces });
    }
    t += dtHit;
    bounces++;
    if (bounces > maxBounces) break;
    const dot = dx * h.nx + dy * h.ny;
    dx -= 2 * dot * h.nx;
    dy -= 2 * dot * h.ny;
    const inv = 1 / Math.hypot(dx, dy);
    dx *= inv;
    dy *= inv;
    x = nx + h.nx * 1e-7;
    y = ny + h.ny * 1e-7;
  }
  return segs;
}

// Precompute maze shortest paths, degrees, and sightlines on frame 1 of each round
function initRoundMemory(obs, mem, rules, wallData) {
  const cols = rules.cols;
  const rows = rules.rows;
  const cell = rules.cell;
  const total = cols * rows;

  mem.round = obs.round;
  mem.wallData = wallData;
  mem.cols = cols;
  mem.rows = rows;
  mem.cell = cell;
  mem.enemies = {};
  mem.goalCell = -1;
  mem.unstickFrames = 0;
  mem.unstickTurn = 1;
  mem.lastCmdMove = 0;
  mem.strafeDir = Math.random() < 0.5 ? 1 : -1;
  mem.strafeTimer = 35;

  const openDeg = new Int8Array(total);
  const cellX = new Float64Array(total);
  const cellY = new Float64Array(total);
  const distMat = new Int16Array(total * total);
  distMat.fill(999);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      cellX[idx] = c * cell + cell * 0.5;
      cellY[idx] = r * cell + cell * 0.5;
      const mask = (obs.open && obs.open[r] && obs.open[r][c]) || 0;
      let deg = 0;
      if (mask & 1) deg++;
      if (mask & 2) deg++;
      if (mask & 4) deg++;
      if (mask & 8) deg++;
      openDeg[idx] = deg;
    }
  }

  // BFS from every cell (70 cells -> ~4900 ops, < 0.2ms)
  const queue = new Int16Array(total);
  const dirs = [
    [1, 0, 1],
    [2, 1, 0],
    [4, 0, -1],
    [8, -1, 0]
  ];
  for (let src = 0; src < total; src++) {
    const base = src * total;
    distMat[base + src] = 0;
    let head = 0;
    let tail = 0;
    queue[tail++] = src;
    while (head < tail) {
      const u = queue[head++];
      const ur = (u / cols) | 0;
      const uc = u - ur * cols;
      const mask = (obs.open && obs.open[ur] && obs.open[ur][uc]) || 0;
      const dNext = distMat[base + u] + 1;
      for (let d = 0; d < 4; d++) {
        if (mask & dirs[d][0]) {
          const nr = ur + dirs[d][1];
          const nc = uc + dirs[d][2];
          if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
            const v = nr * cols + nc;
            if (distMat[base + v] > dNext) {
              distMat[base + v] = dNext;
              queue[tail++] = v;
            }
          }
        }
      }
    }
  }

  // Cell-to-cell direct bullet LoS matrix
  const cellLoS = new Uint8Array(total * total);
  for (let a = 0; a < total; a++) {
    cellLoS[a * total + a] = 1;
    for (let b = a + 1; b < total; b++) {
      const dx = cellX[b] - cellX[a];
      const dy = cellY[b] - cellY[a];
      const dist = Math.hypot(dx, dy);
      const h = raycastExpandedWalls(cellX[a], cellY[a], dx / dist, dy / dist, dist, wallData, rules.bulletRadius);
      const clear = !h.hit ? 1 : 0;
      cellLoS[a * total + b] = clear;
      cellLoS[b * total + a] = clear;
    }
  }

  mem.openDeg = openDeg;
  mem.cellX = cellX;
  mem.cellY = cellY;
  mem.distMat = distMat;
  mem.cellLoS = cellLoS;
}

// Precompute 75-frame exact per-frame bullet danger segments & cell bullet heat
function buildBulletField(obs, me, rules, wallData, cols, rows, cell) {
  const H = 75;
  const dt = rules.dt;
  const speed = rules.bulletSpeed;
  const stepDist = speed * dt;
  const frameSegs = new Array(H + 1);
  for (let f = 0; f <= H; f++) frameSegs[f] = [];
  const cellHeat = new Float64Array(cols * rows);

  const bullets = obs.bullets || [];
  for (let i = 0; i < bullets.length; i++) {
    const b = bullets[i];
    const bSpd = Math.hypot(b.vx, b.vy);
    if (bSpd < 1e-6) continue;
    let ux = b.vx / bSpd;
    let uy = b.vy / bSpd;
    let x = b.x;
    let y = b.y;
    let age = b.age;

    for (let f = 1; f <= H; f++) {
      if (age > rules.bulletLife + 1e-6) break;
      age += dt;
      const lethalToMe = !(b.owner === me.id && age < rules.selfSafe - 1e-6);
      // Max distance our tank could reach by frame f + hitRadius + margin
      const maxReach = rules.speed * (f * dt) + rules.hitRadius + 16;

      let rem = stepDist;
      for (let sub = 0; sub < 8 && rem > 1e-8; sub++) {
        const h = raycastExpandedWalls(x, y, ux, uy, rem, wallData, rules.bulletRadius);
        if (!h.hit) {
          const nx = x + ux * rem;
          const ny = y + uy * rem;
          if (lethalToMe && pointSegDistSq(me.x, me.y, x, y, nx, ny) <= maxReach * maxReach) {
            frameSegs[f].push(x, y, nx, ny);
          }
          x = nx;
          y = ny;
          rem = 0;
        } else {
          const nx = x + ux * h.s;
          const ny = y + uy * h.s;
          if (lethalToMe && h.s > 1e-8 && pointSegDistSq(me.x, me.y, x, y, nx, ny) <= maxReach * maxReach) {
            frameSegs[f].push(x, y, nx, ny);
          }
          rem -= h.s;
          const dot = ux * h.nx + uy * h.ny;
          ux -= 2 * dot * h.nx;
          uy -= 2 * dot * h.ny;
          const inv = 1 / Math.hypot(ux, uy);
          ux *= inv;
          uy *= inv;
          x = nx + h.nx * 1e-7;
          y = ny + h.ny * 1e-7;
        }
      }

      if (f <= 45) {
        const c = clamp((x / cell) | 0, 0, cols - 1);
        const r = clamp((y / cell) | 0, 0, rows - 1);
        cellHeat[r * cols + c] += (46 - f) * 0.04;
      }
    }
  }

  return { H, frameSegs, cellHeat };
}

// Track enemy smoothed velocity & predict future positions (clamped against walls)
function updateAndPredictEnemies(enemies, mem, rules, wallData) {
  const preds = [];
  const dt = rules.dt;
  const knotFrames = 3; // every 0.05s up to 2.25s (45 knots)
  const numKnots = 46;
  const knotDt = knotFrames * dt;

  for (let i = 0; i < enemies.length; i++) {
    const e = enemies[i];
    let rec = mem.enemies[e.id];
    if (!rec) {
      rec = { svx: e.vx, svy: e.vy, prevAngle: e.angle, angRate: 0 };
      mem.enemies[e.id] = rec;
    } else {
      const dAng = wrapPi(e.angle - rec.prevAngle) / dt;
      rec.angRate = 0.6 * rec.angRate + 0.4 * dAng;
      rec.prevAngle = e.angle;
      // Blend velocity; trust raw vx/vy less if enemy is turning sharply or blocked
      const alpha = e.blocked > 0.5 ? 0.55 : 0.42;
      rec.svx = (1 - alpha) * rec.svx + alpha * e.vx;
      rec.svy = (1 - alpha) * rec.svy + alpha * e.vy;
    }

    const localW = filterLocalWalls(wallData, e.x, e.y, 190);
    const xs = new Float64Array(numKnots);
    const ys = new Float64Array(numKnots);
    xs[0] = e.x;
    ys[0] = e.y;

    let vx = rec.svx;
    let vy = rec.svy;
    const spd = Math.hypot(vx, vy);
    if (spd > rules.speed) {
      vx = (vx / spd) * rules.speed;
      vy = (vy / spd) * rules.speed;
    }
    // Faster velocity decay if enemy is actively turning
    const turnDecay = Math.abs(rec.angRate) > 1.2 ? 0.88 : 0.965;
    const p = { x: e.x, y: e.y };

    for (let k = 1; k < numKnots; k++) {
      p.x += vx * knotDt;
      p.y += vy * knotDt;
      pushOutTank(p, localW, rules.tankRadius, rules.width, rules.height);
      // Update effective velocity after wall slide so enemy doesn't push into walls forever
      vx = ((p.x - xs[k - 1]) / knotDt) * turnDecay;
      vy = ((p.y - ys[k - 1]) / knotDt) * turnDecay;
      xs[k] = p.x;
      ys[k] = p.y;
    }

    preds.push({
      tank: e,
      xs,
      ys,
      knotDt,
      svx: rec.svx,
      svy: rec.svy
    });
  }
  return preds;
}

// Check closest approach between a bullet segment [t0, t1] and an enemy's knot trajectory
function checkSegmentHitsEnemy(seg, ep, maxEvalTime, hitRadiusSq) {
  const tStart = seg.t0;
  const tEnd = Math.min(seg.t1, maxEvalTime);
  if (tEnd <= tStart + 1e-7) return -1;

  const knotDt = ep.knotDt;
  const maxK = ep.xs.length - 2;
  let k0 = (tStart / knotDt) | 0;
  let k1 = (tEnd / knotDt) | 0;
  if (k0 > maxK) return -1;
  if (k1 > maxK) k1 = maxK;

  const bvx = (seg.bx - seg.ax) / (seg.t1 - seg.t0);
  const bvy = (seg.by - seg.ay) / (seg.t1 - seg.t0);

  for (let k = k0; k <= k1; k++) {
    const ia = Math.max(tStart, k * knotDt);
    const ib = Math.min(tEnd, (k + 1) * knotDt);
    const dur = ib - ia;
    if (dur <= 1e-8) continue;

    const bx0 = seg.ax + bvx * (ia - seg.t0);
    const by0 = seg.ay + bvy * (ia - seg.t0);

    const evx = (ep.xs[k + 1] - ep.xs[k]) / knotDt;
    const evy = (ep.ys[k + 1] - ep.ys[k]) / knotDt;
    const ex0 = ep.xs[k] + evx * (ia - k * knotDt);
    const ey0 = ep.ys[k] + evy * (ia - k * knotDt);

    const rx = bx0 - ex0;
    const ry = by0 - ey0;
    const dvx = bvx - evx;
    const dvy = bvy - evy;
    const dv2 = dvx * dvx + dvy * dvy;
    let u = 0;
    if (dv2 > 1e-12) {
      u = clamp(-(rx * dvx + ry * dvy) / dv2, 0, dur);
    }
    const dx = rx + dvx * u;
    const dy = ry + dvy * u;
    const d2 = dx * dx + dy * dy;
    if (d2 <= hitRadiusSq) {
      return ia + u;
    }
  }
  return -1;
}

// Verify full 5.5s bullet life does not endanger our tank
function checkShotSelfSafe(segs, meX, meY, trajX, trajY, dt, selfSafeTime, allowCloseOverride) {
  const strictSq = 25 * 25;
  const lateSq = 19.5 * 19.5;
  const maxTrajF = trajX ? trajX.length - 1 : 0;

  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (s.t1 <= selfSafeTime - 0.008) continue;
    const tA = Math.max(s.t0, selfSafeTime - 0.008);
    const segDur = s.t1 - s.t0;
    if (segDur <= 1e-8) continue;

    // Sample against frame-exact planned trajectory during first 1.25s
    if (tA < maxTrajF * dt && trajX) {
      const f0 = Math.max(7, (tA / dt) | 0);
      const f1 = Math.min(maxTrajF, Math.ceil(s.t1 / dt));
      const bvx = (s.bx - s.ax) / segDur;
      const bvy = (s.by - s.ay) / segDur;
      for (let f = f0; f <= f1; f++) {
        const ta = Math.max(tA, (f - 1) * dt);
        const tb = Math.min(s.t1, f * dt);
        if (tb <= ta) continue;
        const ax = s.ax + bvx * (ta - s.t0);
        const ay = s.ay + bvy * (ta - s.t0);
        const bx = s.ax + bvx * (tb - s.t0);
        const by = s.ay + bvy * (tb - s.t0);
        if (pointSegDistSq(trajX[f], trajY[f], ax, ay, bx, by) < strictSq) {
          return false;
        }
      }
    }

    // Also guard static/end position for the remainder of the 5.5s life
    if (s.t1 > 0.35) {
      const refX = trajX && maxTrajF > 0 ? trajX[maxTrajF] : meX;
      const refY = trajY && maxTrajF > 0 ? trajY[maxTrajF] : meY;
      if (s.t0 < 1.35) {
        if (pointSegDistSq(meX, meY, s.ax, s.ay, s.bx, s.by) < 22 * 22) return false;
      } else if (!allowCloseOverride) {
        if (pointSegDistSq(refX, refY, s.ax, s.ay, s.bx, s.by) < lateSq) return false;
        if (s.t0 < 2.4 && pointSegDistSq(meX, meY, s.ax, s.ay, s.bx, s.by) < 18.5 * 18.5) return false;
      }
    }
  }
  return true;
}

// Two-stage 360° bank-shot search with turn-delay lead compensation
function findBestShot(obs, me, enemyPreds, activeBullets, rules, wallData) {
  if (!enemyPreds.length || me.bullets >= rules.maxBullets || me.cooldown > 0.22) {
    return null;
  }

  const isFFA = enemyPreds.length >= 2;
  const dt = rules.dt;
  const maxTurnStep = rules.turnRate * dt;
  const cdFrames = Math.max(0, Math.ceil(me.cooldown / dt - 1e-6));

  // Ammo reserve discipline: save last bullets for faster, higher-probability shots
  let maxBounces = isFFA ? 2 : (obs.t > 52 ? 4 : 3);
  let maxFlightTime = isFFA ? 1.55 : (obs.t > 52 ? 2.15 : 1.85);
  let maxTurnFrames = 18;
  if (me.bullets === 3) {
    maxBounces = Math.min(maxBounces, 2);
    maxFlightTime = Math.min(maxFlightTime, 1.15);
    maxTurnFrames = 13;
  } else if (me.bullets >= 4) {
    maxBounces = 1;
    maxFlightTime = 0.68;
    maxTurnFrames = 9;
  }

  // Check if one of our existing bullets is already about to hit each enemy
  const alreadyCovered = new Set();
  for (let bIdx = 0; bIdx < activeBullets.length; bIdx++) {
    const b = activeBullets[bIdx];
    if (b.owner !== me.id) continue;
    const bSpd = Math.hypot(b.vx, b.vy);
    if (bSpd < 1e-6) continue;
    const bSegs = traceBulletPath(b.x, b.y, b.vx / bSpd, b.vy / bSpd, rules.bulletSpeed, 0.55, 1, wallData, rules.bulletRadius);
    for (let eIdx = 0; eIdx < enemyPreds.length; eIdx++) {
      const ep = enemyPreds[eIdx];
      for (let sIdx = 0; sIdx < bSegs.length; sIdx++) {
        if (checkSegmentHitsEnemy(bSegs[sIdx], ep, 0.55, 12 * 12) >= 0) {
          alreadyCovered.add(ep.tank.id);
          break;
        }
      }
    }
  }

  // Stage 1: 144 uniform angles + direct/lead seed angles
  const candAngles = [];
  const N = 144;
  for (let i = 0; i < N; i++) {
    candAngles.push(-PI + (TWO_PI * i) / N);
  }
  for (let eIdx = 0; eIdx < enemyPreds.length; eIdx++) {
    const ep = enemyPreds[eIdx];
    const d = Math.hypot(ep.tank.x - me.x, ep.tank.y - me.y);
    const tEst = d / rules.bulletSpeed;
    candAngles.push(Math.atan2(ep.tank.y - me.y, ep.tank.x - me.x));
    candAngles.push(Math.atan2(ep.tank.y + ep.svy * tEst - me.y, ep.tank.x + ep.svx * tEst - me.x));
  }

  const coarseHits = [];
  const broadRadSq = 25 * 25;

  for (let i = 0; i < candAngles.length; i++) {
    const ang = wrapPi(candAngles[i]);
    const turnF = Math.ceil(Math.abs(wrapPi(ang - me.angle)) / maxTurnStep - 1e-7);
    const delayF = Math.max(cdFrames, turnF);
    if (delayF > maxTurnFrames) continue;
    if (isMuzzleBlocked(me.x, me.y, ang, rules.muzzle, rules.bulletRadius, wallData)) continue;

    const ux = Math.cos(ang);
    const uy = Math.sin(ang);
    // Reject firing nearly perpendicular into a very close wall (< 28px ahead of muzzle)
    const firstWall = raycastExpandedWalls(
      me.x + ux * rules.muzzle,
      me.y + uy * rules.muzzle,
      ux,
      uy,
      28,
      wallData,
      rules.bulletRadius
    );
    if (firstWall.hit && (firstWall.s < 10 || Math.abs(ux * firstWall.nx + uy * firstWall.ny) > 0.82)) {
      continue;
    }

    const delayT = delayF * dt;
    const segs = traceBulletPath(
      me.x + ux * rules.muzzle,
      me.y + uy * rules.muzzle,
      ux,
      uy,
      rules.bulletSpeed,
      maxFlightTime,
      maxBounces,
      wallData,
      rules.bulletRadius
    );

    // Shift segment times by delayT so checkSegmentHitsEnemy evaluates enemy at delayT + flightTime
    for (let s = 0; s < segs.length; s++) {
      segs[s].t0 += delayT;
      segs[s].t1 += delayT;
    }

    let bestT = 999;
    let bestBounces = 99;
    let bestEnemy = null;
    for (let s = 0; s < segs.length; s++) {
      const seg = segs[s];
      for (let eIdx = 0; eIdx < enemyPreds.length; eIdx++) {
        const ep = enemyPreds[eIdx];
        const hitT = checkSegmentHitsEnemy(seg, ep, delayT + maxFlightTime, broadRadSq);
        if (hitT >= 0 && hitT < bestT) {
          bestT = hitT;
          bestBounces = seg.bounces;
          bestEnemy = ep;
        }
      }
      if (bestEnemy) break;
    }

    if (bestEnemy) {
      const score = (bestT - delayT) + bestBounces * 0.28 + delayT * 1.1;
      coarseHits.push({ ang, score });
    }
  }

  if (!coarseHits.length) return null;
  coarseHits.sort((a, b) => a.score - b.score);

  // Deduplicate top 6 angular seeds and refine with sub-degree sweep + full 5.5s safety check
  const seeds = [];
  for (let i = 0; i < coarseHits.length && seeds.length < 6; i++) {
    const a = coarseHits[i].ang;
    let dup = false;
    for (let j = 0; j < seeds.length; j++) {
      if (Math.abs(wrapPi(a - seeds[j])) < 0.05) { dup = true; break; }
    }
    if (!dup) seeds.push(a);
  }

  const offsets = [0, -0.008, 0.008, -0.017, 0.017, -0.028, 0.028];
  let best = null;

  for (let sIdx = 0; sIdx < seeds.length; sIdx++) {
    for (let oIdx = 0; oIdx < offsets.length; oIdx++) {
      const ang = wrapPi(seeds[sIdx] + offsets[oIdx]);
      const turnF = Math.ceil(Math.abs(wrapPi(ang - me.angle)) / maxTurnStep - 1e-7);
      const delayF = Math.max(cdFrames, turnF);
      if (delayF > maxTurnFrames) continue;
      if (isMuzzleBlocked(me.x, me.y, ang, rules.muzzle, rules.bulletRadius, wallData)) continue;

      const ux = Math.cos(ang);
      const uy = Math.sin(ang);
      const startX = me.x + ux * rules.muzzle;
      const startY = me.y + uy * rules.muzzle;

      const fw = raycastExpandedWalls(startX, startY, ux, uy, 28, wallData, rules.bulletRadius);
      if (fw.hit && (fw.s < 11 || Math.abs(ux * fw.nx + uy * fw.ny) > 0.8)) continue;

      // Full 5.5s simulation for exact safety verification
      const fullSegs = traceBulletPath(startX, startY, ux, uy, rules.bulletSpeed, rules.bulletLife, 36, wallData, rules.bulletRadius);
      const delayT = delayF * dt;

      let hitFlightT = -1;
      let hitBounces = 0;
      let hitEp = null;

      for (let k = 0; k < fullSegs.length; k++) {
        const seg = fullSegs[k];
        if (seg.t0 > maxFlightTime || seg.bounces > maxBounces) break;
        // Tighter hit radius at longer flight times so moving enemies don't easily slip out
        const effRad = clamp(14.0 - seg.t0 * 2.4 - seg.bounces * 0.7, 9.2, 14.0);
        const shifted = {
          ax: seg.ax, ay: seg.ay, bx: seg.bx, by: seg.by,
          t0: seg.t0 + delayT, t1: Math.min(seg.t1, maxFlightTime) + delayT
        };
        for (let eIdx = 0; eIdx < enemyPreds.length; eIdx++) {
          const ep = enemyPreds[eIdx];
          const ht = checkSegmentHitsEnemy(shifted, ep, delayT + maxFlightTime, effRad * effRad);
          if (ht >= 0) {
            hitFlightT = ht - delayT;
            hitBounces = seg.bounces;
            hitEp = ep;
            break;
          }
        }
        if (hitEp) break;
      }

      if (!hitEp) continue;
      // Avoid redundant long-range spam on an already-covered target
      if (alreadyCovered.has(hitEp.tank.id) && hitFlightT > 0.65 && me.bullets >= 2) continue;

      const pointBlank = hitFlightT < 0.32 && hitBounces === 0;
      if (!checkShotSelfSafe(fullSegs, me.x, me.y, null, null, dt, rules.selfSafe, pointBlank)) {
        continue;
      }

      // Utility: fast arrival, low bounces, low turn delay, bonus for blocked/close enemies
      let val = 100 - hitFlightT * 26 - hitBounces * 8.5 - delayT * 28;
      if (hitEp.tank.blocked > 0.5) val += 8;
      if (alreadyCovered.has(hitEp.tank.id)) val -= 12;

      if (!best || val > best.val) {
        best = { angle: ang, val, flightT: hitFlightT, bounces: hitBounces, delayF, targetId: hitEp.tank.id };
      }
    }
  }

  return best;
}

// Choose tactical goal cell & compute corner-safe path + desired (move, turn)
function computeNavigation(obs, me, enemies, mem, bulletField, rules, wallData) {
  const cols = mem.cols;
  const rows = mem.rows;
  const cell = mem.cell;
  const total = cols * rows;
  const myC = clamp((me.x / cell) | 0, 0, cols - 1);
  const myR = clamp((me.y / cell) | 0, 0, rows - 1);
  const myIdx = myR * cols + myC;

  if (!enemies.length) {
    return { move: 0, turn: 0, path: [] };
  }

  const isFFA = enemies.length >= 2;
  const distMat = mem.distMat;
  const openDeg = mem.openDeg;
  const cellLoS = mem.cellLoS;
  const cellX = mem.cellX;
  const cellY = mem.cellY;
  const heat = bulletField.cellHeat;

  // Locate enemy cells
  const eCells = new Int16Array(enemies.length);
  for (let i = 0; i < enemies.length; i++) {
    const ec = clamp((enemies[i].x / cell) | 0, 0, cols - 1);
    const er = clamp((enemies[i].y / cell) | 0, 0, rows - 1);
    eCells[i] = er * cols + ec;
  }

  let bestCell = myIdx;
  let bestScore = -1e9;

  for (let idx = 0; idx < total; idx++) {
    const dFromMe = distMat[myIdx * total + idx];
    if (dFromMe >= 900) continue;

    let score = 0;
    const deg = openDeg[idx];
    const cx = cellX[idx];
    const cy = cellY[idx];

    // Penalize bullet-dense cells and dead-end traps
    score -= heat[idx] * 22;
    if (deg <= 1) score -= isFFA ? 42 : 24;
    else if (deg === 2) score += 4;
    else if (deg === 3) score += isFFA ? 7 : 5;

    if (isFFA) {
      // FFA: survive crossfire, stay away from multi-tank clusters, snipe from 3..5 cells
      let minEDist = 999;
      let losCount = 0;
      for (let i = 0; i < enemies.length; i++) {
        const md = distMat[idx * total + eCells[i]];
        if (md < minEDist) minEDist = md;
        if (md <= 1) score -= 45;
        else if (md === 2) score -= 18;
        if (cellLoS[idx * total + eCells[i]]) {
          losCount++;
          // Penalize standing down an enemy's current barrel
          const angFromE = Math.atan2(cy - enemies[i].y, cx - enemies[i].x);
          if (Math.abs(wrapPi(angFromE - enemies[i].angle)) < 0.35 && enemies[i].cooldown < 0.2) {
            score -= 18;
          }
        }
      }
      if (losCount >= 2) score -= (losCount - 1) * 26;
      // Sweet spot distance from nearest enemy: 3 to 5 cells
      if (minEDist >= 3 && minEDist <= 5) score += 18;
      else if (minEDist > 5) score += 18 - (minEDist - 5) * 3.5;
      score -= dFromMe * 2.2;
    } else {
      // 1v1 Duel: close in to ideal bank-shot / flank distance; tighten late in round
      const e = enemies[0];
      const eCell = eCells[0];
      const md = distMat[idx * total + eCell];
      const idealDist = obs.t > 58 ? 1.5 : obs.t > 40 ? 2.2 : 2.8;
      score -= Math.abs(md - idealDist) * 11;
      if (md === 0) score -= 28;

      const hasLoS = cellLoS[idx * total + eCell] === 1;
      // At dist 2..3 without direct LoS, corner bank shots give huge advantage
      if (!hasLoS && (md === 2 || md === 3) && obs.t < 62) {
        score += 10;
      }
      if (hasLoS) {
        const angFromE = Math.atan2(cy - e.y, cx - e.x);
        if (Math.abs(wrapPi(angFromE - e.angle)) < 0.32) {
          score -= 15; // flank rather than walking straight into enemy barrel
        } else {
          score += 6;
        }
      }
      score -= dFromMe * 1.8;
    }

    // Hysteresis to prevent waypoint jitter
    if (idx === mem.goalCell) score += 7.5;

    if (score > bestScore) {
      bestScore = score;
      bestCell = idx;
    }
  }

  mem.goalCell = bestCell;

  // Build greedy shortest cell chain from myIdx to bestCell using precomputed distMat
  const cellChain = [myIdx];
  let cur = myIdx;
  const dirs = [
    [1, 0, 1],
    [2, 1, 0],
    [4, 0, -1],
    [8, -1, 0]
  ];
  for (let step = 0; step < 28 && cur !== bestCell; step++) {
    const ur = (cur / cols) | 0;
    const uc = cur - ur * cols;
    const mask = (obs.open && obs.open[ur] && obs.open[ur][uc]) || 0;
    let nextBest = -1;
    let nextBestD = distMat[cur * total + bestCell];
    for (let d = 0; d < 4; d++) {
      if (mask & dirs[d][0]) {
        const nr = ur + dirs[d][1];
        const nc = uc + dirs[d][2];
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
          const v = nr * cols + nc;
          const dv = distMat[v * total + bestCell];
          if (dv < nextBestD) {
            nextBestD = dv;
            nextBest = v;
          }
        }
      }
    }
    if (nextBest < 0) break;
    cellChain.push(nextBest);
    cur = nextBest;
  }

  const pathPts = [];
  for (let i = 0; i < cellChain.length; i++) {
    pathPts.push({ x: cellX[cellChain[i]], y: cellY[cellChain[i]] });
  }

  // If already in goal cell, strafe gently along open directions so we aren't a sitting duck
  let targetX = cellX[myIdx];
  let targetY = cellY[myIdx];

  if (cellChain.length <= 1) {
    mem.strafeTimer--;
    if (mem.strafeTimer <= 0) {
      mem.strafeDir = -mem.strafeDir;
      mem.strafeTimer = 32 + ((Math.random() * 20) | 0);
    }
    const mask = (obs.open && obs.open[myR] && obs.open[myR][myC]) || 0;
    const e0 = enemies[0];
    const perpAng = Math.atan2(e0.y - me.y, e0.x - me.x) + (PI * 0.5) * mem.strafeDir;
    let sx = cellX[myIdx] + Math.cos(perpAng) * 14;
    let sy = cellY[myIdx] + Math.sin(perpAng) * 14;
    // Allow slightly wider weave toward open neighbor side
    if ((mask & 1) && Math.cos(perpAng) > 0.4) sx = cellX[myIdx] + 22;
    else if ((mask & 4) && Math.cos(perpAng) < -0.4) sx = cellX[myIdx] - 22;
    if ((mask & 2) && Math.sin(perpAng) > 0.4) sy = cellY[myIdx] + 22;
    else if ((mask & 8) && Math.sin(perpAng) < -0.4) sy = cellY[myIdx] - 22;
    targetX = sx;
    targetY = sy;
  } else {
    // Corner-safe string-pulling: pick furthest waypoint clear with 15.2px wall pad
    let chosen = pathPts[1];
    if (isSegmentBlockedByWalls(me.x, me.y, chosen.x, chosen.y, 15.2, wallData)) {
      // Center in our own cell first if close to a wall corner
      const dCenter = Math.hypot(cellX[myIdx] - me.x, cellY[myIdx] - me.y);
      chosen = dCenter > 6 ? { x: cellX[myIdx], y: cellY[myIdx] } : pathPts[1];
    } else {
      for (let i = 2; i < Math.min(pathPts.length, 6); i++) {
        if (!isSegmentBlockedByWalls(me.x, me.y, pathPts[i].x, pathPts[i].y, 15.5, wallData)) {
          chosen = pathPts[i];
        } else {
          break;
        }
      }
    }
    targetX = chosen.x;
    targetY = chosen.y;
  }

  // Unstick handler when blocked by wall/tank
  if (me.blocked > 0.72 && mem.unstickFrames <= 0) {
    mem.unstickFrames = 16;
    mem.unstickMove = mem.lastCmdMove >= 0 ? -1 : 1;
    mem.unstickTurn = Math.random() < 0.5 ? 1 : -1;
  }
  if (mem.unstickFrames > 0) {
    mem.unstickFrames--;
    return { move: mem.unstickMove, turn: mem.unstickTurn, path: pathPts };
  }

  const dx = targetX - me.x;
  const dy = targetY - me.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 4) {
    return { move: 0, turn: 0, path: pathPts };
  }

  const desiredAng = Math.atan2(dy, dx);
  const fwdErr = wrapPi(desiredAng - me.angle);
  const revErr = wrapPi(desiredAng + PI - me.angle);
  const maxTurnStep = rules.turnRate * rules.dt;

  // Use reverse gear for short hops behind us or retreating in FFA while facing enemies
  const useReverse =
    Math.abs(fwdErr) > 2.05 && (dist < 105 || cellChain.length <= 2 || (isFFA && dist < 165));

  if (useReverse) {
    const turn = clamp(revErr / maxTurnStep, -1, 1);
    const absErr = Math.abs(revErr);
    const move = absErr > 0.85 ? 0 : -clamp(dist / 18, 0.35, 1) * Math.cos(absErr * 0.7);
    return { move, turn, path: pathPts };
  }

  const turn = clamp(fwdErr / maxTurnStep, -1, 1);
  const absErr = Math.abs(fwdErr);
  // Pivot in place when turn angle is large so we never swing wide into walls
  let move = 0;
  if (absErr < 0.82) {
    move = clamp(dist / 16, 0.35, 1) * Math.max(0.2, Math.cos(absErr));
  } else if (absErr < 1.15) {
    move = 0.15;
  }

  return { move, turn, path: pathPts };
}

// Simulate a single 75-frame candidate maneuver and evaluate exact bullet survival & utility
function evaluateManeuver(
  m1, t1, splitF, m2, t2,
  me, nearbyEnemies, localWalls, bulletField, softThreats,
  goalMove, goalTurn, goalX, goalY, aimAngle, rules, saveTraj
) {
  const H = bulletField.H;
  const frameSegs = bulletField.frameSegs;
  const dt = rules.dt;
  const hitThreshSq = (rules.hitRadius + 0.45) * (rules.hitRadius + 0.45);

  let x = me.x;
  let y = me.y;
  let ang = me.angle;
  const pos = { x, y };

  let firstHit = 9999;
  let minClearSq = 1e9;
  let weightedDanger = 0;

  const trajX = saveTraj ? new Float64Array(H + 1) : null;
  const trajY = saveTraj ? new Float64Array(H + 1) : null;
  if (saveTraj) {
    trajX[0] = x;
    trajY[0] = y;
  }

  for (let f = 1; f <= H; f++) {
    const mv = f <= splitF ? m1 : m2;
    const tr = f <= splitF ? t1 : t2;

    ang = wrapPi(ang + tr * rules.turnRate * dt);
    const spd = mv >= 0 ? mv * rules.speed : mv * rules.reverseSpeed;
    pos.x = x + Math.cos(ang) * spd * dt;
    pos.y = y + Math.sin(ang) * spd * dt;
    pushOutTank(pos, localWalls, rules.tankRadius, rules.width, rules.height);

    // Approximate Step 3 separation against nearby live enemies
    for (let i = 0; i < nearbyEnemies.length; i++) {
      const ne = nearbyEnemies[i];
      const ex = ne.x + ne.vx * (f * dt);
      const ey = ne.y + ne.vy * (f * dt);
      const dx = pos.x - ex;
      const dy = pos.y - ey;
      const d2 = dx * dx + dy * dy;
      const minD = rules.tankRadius * 2;
      if (d2 > 1e-9 && d2 < minD * minD) {
        const d = Math.sqrt(d2);
        const push = (minD - d) * 0.5;
        pos.x += (dx / d) * push;
        pos.y += (dy / d) * push;
        pushOutTank(pos, localWalls, rules.tankRadius, rules.width, rules.height);
      }
    }

    x = pos.x;
    y = pos.y;
    if (saveTraj) {
      trajX[f] = x;
      trajY[f] = y;
    }

    const segs = frameSegs[f];
    for (let s = 0; s < segs.length; s += 4) {
      const d2 = pointSegDistSq(x, y, segs[s], segs[s + 1], segs[s + 2], segs[s + 3]);
      if (d2 < minClearSq) minClearSq = d2;
      if (d2 <= hitThreshSq && firstHit === 9999) {
        firstHit = f;
      }
      if (d2 < 30 * 30) {
        const d = Math.sqrt(d2);
        weightedDanger += ((30 - d) * (H + 10 - f)) * 0.06;
      }
    }

    // Soft penalty for lingering on an imminent enemy firing line during first 0.35s
    if (f <= 21 && softThreats.length > 0) {
      for (let s = 0; s < softThreats.length; s += 4) {
        const d2 = pointSegDistSq(x, y, softThreats[s], softThreats[s + 1], softThreats[s + 2], softThreats[s + 3]);
        if (d2 < 20 * 20) weightedDanger += (20 - Math.sqrt(d2)) * 0.35;
      }
    }
  }

  const minClear = Math.sqrt(minClearSq);
  // Tactical tie-breaker among safe trajectories
  const endDistGoal = Math.hypot(goalX - x, goalY - y);
  const cmdDiff = Math.abs(m1 - goalMove) * 3.5 + Math.abs(t1 - goalTurn) * 2.5;
  let aimBonus = 0;
  if (aimAngle !== null) {
    const angAfter1 = wrapPi(me.angle + t1 * rules.turnRate * dt);
    aimBonus = -Math.abs(wrapPi(aimAngle - angAfter1)) * 8;
  }
  // Slight wall-hugging penalty at end of rollout so dodge prefers open corridors
  let wallClearPen = 0;
  for (let i = 0; i < localWalls.length; i += 4) {
    const cx = clamp(x, localWalls[i], localWalls[i + 2]);
    const cy = clamp(y, localWalls[i + 1], localWalls[i + 3]);
    const wd = Math.hypot(x - cx, y - cy);
    if (wd < 15.5) wallClearPen += (15.5 - wd) * 2.2;
  }

  const clearanceBonus = Math.min(minClear, 25) * 4.5;
  const utility = clearanceBonus - weightedDanger - endDistGoal * 0.08 - cmdDiff + aimBonus - wallClearPen;

  return { firstHit, minClear, utility, move: m1, turn: t1, trajX, trajY };
}

registerAI({
  name: 'ApexRicochet',

  act(obs, mem) {
    try {
      const rules = obs.rules || {
        cell: 64, cols: 10, rows: 7, width: 640, height: 448,
        tankRadius: 13, bulletRadius: 3, hitRadius: 16, muzzle: 17,
        speed: 92, reverseSpeed: 62, turnRate: 3.4, bulletSpeed: 185,
        bulletLife: 5.5, maxBullets: 5, selfSafe: 0.12, dt: 1 / 60
      };

      const me = obs.me || (obs.tanks && obs.tanks.find(t => t.me));
      if (!me || !me.alive) {
        return { move: 0, turn: 0, fire: false };
      }

      if (!mem.wallData || mem.round !== obs.round) {
        initRoundMemory(obs, mem, rules, buildWallData(obs.walls));
      }
      const wallData = mem.wallData;

      const tanks = obs.tanks || [];
      const enemies = [];
      for (let i = 0; i < tanks.length; i++) {
        const t = tanks[i];
        if (t && t.alive && t.id !== me.id) enemies.push(t);
      }

      // 1. Pre-trace all active bullets for 75 frames (1.25s) & enemy trajectories
      const bulletField = buildBulletField(obs, me, rules, wallData, mem.cols, mem.rows, mem.cell);
      const enemyPreds = updateAndPredictEnemies(enemies, mem, rules, wallData);

      // Build soft threat lines for close enemies ready to shoot right now
      const softThreats = [];
      for (let i = 0; i < enemies.length; i++) {
        const e = enemies[i];
        if (e.cooldown <= 0.1 && e.bullets < rules.maxBullets) {
          const d = Math.hypot(e.x - me.x, e.y - me.y);
          if (d < 280) {
            const ux = Math.cos(e.angle);
            const uy = Math.sin(e.angle);
            const h = raycastExpandedWalls(e.x, e.y, ux, uy, 280, wallData, rules.bulletRadius);
            const len = h.hit ? h.s : 280;
            softThreats.push(e.x, e.y, e.x + ux * len, e.y + uy * len);
          }
        }
      }

      // 2. Tactical Navigation (FFA survival/flank vs 1v1 Duel hunter)
      const nav = computeNavigation(obs, me, enemies, mem, bulletField, rules, wallData);

      // 3. Two-Stage 360° Bank-Shot Search
      const bestShot = findBestShot(obs, me, enemyPreds, obs.bullets || [], rules, wallData);

      let goalMove = nav.move;
      let goalTurn = nav.turn;
      let aimAngle = null;

      // Engage Aim-Lock when a validated shot is ready within a short hull rotation
      if (bestShot && me.cooldown <= 0.18) {
        aimAngle = bestShot.angle;
        const angDiff = wrapPi(bestShot.angle - me.angle);
        const maxTurnStep = rules.turnRate * rules.dt;
        goalTurn = clamp(angDiff / maxTurnStep, -1, 1);
        // Hold steady while lining up the shot, with tiny safe drift if nearly aligned
        if (Math.abs(angDiff) > 0.14) {
          goalMove = 0;
        } else {
          goalMove = clamp(nav.move, -0.3, 0.3);
        }
      }

      // 4. Multi-Maneuver Predictive Dodge & Command Selection
      const localWalls = filterLocalWalls(wallData, me.x, me.y, 130);
      const nearbyEnemies = [];
      for (let i = 0; i < enemies.length; i++) {
        if (Math.hypot(enemies[i].x - me.x, enemies[i].y - me.y) < 100) {
          nearbyEnemies.push(enemies[i]);
        }
      }

      const goalPt = nav.path.length > 1 ? nav.path[Math.min(2, nav.path.length - 1)] : { x: me.x, y: me.y };

      // Check if any danger exists in the 75-frame window
      let hasNearbyBullets = softThreats.length > 0;
      if (!hasNearbyBullets) {
        for (let f = 1; f <= bulletField.H; f++) {
          if (bulletField.frameSegs[f].length > 0) {
            hasNearbyBullets = true;
            break;
          }
        }
      }

      let chosen = evaluateManeuver(
        goalMove, goalTurn, 75, goalMove, goalTurn,
        me, nearbyEnemies, localWalls, bulletField, softThreats,
        goalMove, goalTurn, goalPt.x, goalPt.y, aimAngle, rules, true
      );

      let isDodging = false;

      if (hasNearbyBullets && (chosen.firstHit < 9999 || chosen.minClear < 22.5)) {
        isDodging = chosen.firstHit < 9999 || chosen.minClear < 19.5;
        // 24 diverse two-phase maneuvers: straight, curves, pivots-then-burst, jukes
        const cands = [
          [1, 0, 75, 1, 0],
          [-1, 0, 75, -1, 0],
          [0, 0, 75, 0, 0],
          [1, 1, 75, 1, 1],
          [1, -1, 75, 1, -1],
          [-1, 1, 75, -1, 1],
          [-1, -1, 75, -1, -1],
          [1, 1, 12, 1, 0],
          [1, -1, 12, 1, 0],
          [-1, 1, 12, -1, 0],
          [-1, -1, 12, -1, 0],
          [0, 1, 9, 1, 0],
          [0, -1, 9, 1, 0],
          [0, 1, 9, -1, 0],
          [0, -1, 9, -1, 0],
          [0, 1, 16, 1, 0],
          [0, -1, 16, 1, 0],
          [0, 1, 16, -1, 0],
          [0, -1, 16, -1, 0],
          [1, 0, 12, -1, 0],
          [-1, 0, 12, 1, 0],
          [0.5, 1, 18, 1, 0],
          [0.5, -1, 18, 1, 0],
          [nav.move, nav.turn, 75, nav.move, nav.turn]
        ];

        for (let i = 0; i < cands.length; i++) {
          const c = cands[i];
          const ev = evaluateManeuver(
            c[0], c[1], c[2], c[3], c[4],
            me, nearbyEnemies, localWalls, bulletField, softThreats,
            goalMove, goalTurn, goalPt.x, goalPt.y, aimAngle, rules, false
          );
          const curSafe = chosen.firstHit === 9999;
          const evSafe = ev.firstHit === 9999;
          let better = false;
          if (evSafe && !curSafe) {
            better = true;
          } else if (evSafe && curSafe) {
            const curComfy = chosen.minClear >= 21.5;
            const evComfy = ev.minClear >= 21.5;
            if (evComfy && !curComfy) better = true;
            else if (!evComfy && !curComfy) better = ev.minClear > chosen.minClear + 0.25;
            else if (evComfy && curComfy) better = ev.utility > chosen.utility;
          } else if (!evSafe && !curSafe) {
            if (ev.firstHit > chosen.firstHit) better = true;
            else if (ev.firstHit === chosen.firstHit && ev.minClear > chosen.minClear) better = true;
          }

          if (better) {
            chosen = evaluateManeuver(
              c[0], c[1], c[2], c[3], c[4],
              me, nearbyEnemies, localWalls, bulletField, softThreats,
              goalMove, goalTurn, goalPt.x, goalPt.y, aimAngle, rules, true
            );
          }
        }
      }

      const finalMove = clamp(chosen.move, -1, 1);
      const finalTurn = clamp(chosen.turn, -1, 1);
      mem.lastCmdMove = finalMove;

      // 5. Exact Post-Step Fire Gate: verify shot from exact post-move pose & chosen trajectory
      let fire = false;
      if (me.canFire && enemies.length > 0) {
        const postAng = wrapPi(me.angle + finalTurn * rules.turnRate * rules.dt);
        const spd = finalMove >= 0 ? finalMove * rules.speed : finalMove * rules.reverseSpeed;
        const postPos = {
          x: me.x + Math.cos(postAng) * spd * rules.dt,
          y: me.y + Math.sin(postAng) * spd * rules.dt
        };
        pushOutTank(postPos, localWalls, rules.tankRadius, rules.width, rules.height);

        if (!isMuzzleBlocked(postPos.x, postPos.y, postAng, rules.muzzle, rules.bulletRadius, wallData)) {
          const ux = Math.cos(postAng);
          const uy = Math.sin(postAng);
          const sx = postPos.x + ux * rules.muzzle;
          const sy = postPos.y + uy * rules.muzzle;

          const fw = raycastExpandedWalls(sx, sy, ux, uy, 28, wallData, rules.bulletRadius);
          const wallSafe = !fw.hit || (fw.s >= 11 && Math.abs(ux * fw.nx + uy * fw.ny) <= 0.8);

          if (wallSafe) {
            const isFFA = enemies.length >= 2;
            let maxB = isFFA ? 2 : (obs.t > 52 ? 4 : 3);
            let maxT = isFFA ? 1.55 : (obs.t > 52 ? 2.15 : 1.85);
            if (me.bullets === 3) { maxB = Math.min(maxB, 2); maxT = Math.min(maxT, 1.15); }
            else if (me.bullets >= 4) { maxB = 1; maxT = 0.68; }

            const shotSegs = traceBulletPath(sx, sy, ux, uy, rules.bulletSpeed, rules.bulletLife, 36, wallData, rules.bulletRadius);
            let hitsEnemy = false;
            let pointBlank = false;

            for (let k = 0; k < shotSegs.length; k++) {
              const seg = shotSegs[k];
              if (seg.t0 > maxT || seg.bounces > maxB) break;
              const effR = clamp(14.2 - seg.t0 * 2.3 - seg.bounces * 0.7, 9.2, 14.2);
              for (let eIdx = 0; eIdx < enemyPreds.length; eIdx++) {
                const ht = checkSegmentHitsEnemy(seg, enemyPreds[eIdx], maxT, effR * effR);
                if (ht >= 0) {
                  hitsEnemy = true;
                  if (ht < 0.32 && seg.bounces === 0) pointBlank = true;
                  break;
                }
              }
              if (hitsEnemy) break;
            }

            if (
              hitsEnemy &&
              checkShotSelfSafe(shotSegs, postPos.x, postPos.y, chosen.trajX, chosen.trajY, rules.dt, rules.selfSafe, pointBlank)
            ) {
              fire = true;
              aimAngle = postAng;
            }
          }
        }
      }

      // Optional viewer telemetry (strictly bounded per spec)
      let say = enemies.length >= 2 ? 'flank ffa' : 'hunt duel';
      if (isDodging) say = 'evade!';
      else if (fire) say = bestShot && bestShot.bounces > 0 ? `bank x${bestShot.bounces}` : 'snipe!';
      else if (aimAngle !== null) say = `lock t${bestShot.targetId}`;

      const res = {
        move: finalMove,
        turn: finalTurn,
        fire,
        say: say.slice(0, 14),
        path: nav.path.slice(0, 30),
        dodging: isDodging
      };
      if (aimAngle !== null) res.aim = aimAngle;
      return res;
    } catch (_err) {
      return { move: 0, turn: 0, fire: false };
    }
  }
});
