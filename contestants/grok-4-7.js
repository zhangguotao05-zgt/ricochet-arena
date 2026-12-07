// Stillwater: survive first, then take clean shots.
// Bullet flight (including bounces) is simulated with the engine's rounded-wall
// rules. We only fire a bearing that is predicted to hit an enemy before the
// bullet can catch us, and we keep a short escape line for the return window.
// Incoming fire, our own shells included, is dodged by trying several short
// drives and keeping the one that stays farthest from every bullet. Movement
// between fights follows a BFS on the maze graph, slows for corners, and
// reverses when the tank is stuck.

function wrap(a) {
  if (!isFinite(a)) return 0;
  var p = Math.PI;
  var t = p * 2;
  a = (a + p) % t;
  if (a < 0) a += t;
  return a - p;
}

function clamp(v, a, b) {
  if (!(v > a)) return a;
  if (v > b) return b;
  return v;
}

function distPointSeg(px, py, x0, y0, x1, y1) {
  var dx = x1 - x0;
  var dy = y1 - y0;
  var l2 = dx * dx + dy * dy;
  var u = 0;
  if (l2 > 1e-12) {
    u = ((px - x0) * dx + (py - y0) * dy) / l2;
    if (u < 0) u = 0;
    else if (u > 1) u = 1;
  }
  var qx = x0 + dx * u;
  var qy = y0 + dy * u;
  var ex = px - qx;
  var ey = py - qy;
  return Math.sqrt(ex * ex + ey * ey);
}

function minDistMoving(ax, ay, bx, by, cx, cy, dx, dy) {
  var fx = ax - cx;
  var fy = ay - cy;
  var rx = (bx - ax) - (dx - cx);
  var ry = (by - ay) - (dy - cy);
  var aa = rx * rx + ry * ry;
  var u = 0;
  if (aa > 1e-12) {
    u = -(fx * rx + fy * ry) / aa;
    if (u < 0) u = 0;
    else if (u > 1) u = 1;
  }
  var px = fx + rx * u;
  var py = fy + ry * u;
  return Math.sqrt(px * px + py * py);
}

function closerCircle(best, x, y, dirx, diry, cx, cy, rad, sx, sy) {
  var fx = x - cx;
  var fy = y - cy;
  var b = fx * dirx + fy * diry;
  var c = fx * fx + fy * fy - rad * rad;
  var disc = b * b - c;
  if (disc < 0) return best;
  var s = Math.sqrt(disc);
  var dist = -b - s;
  if (dist <= 0.001) dist = -b + s;
  if (dist <= 0.001) return best;
  if (best && dist >= best.dist) return best;
  var px = x + dirx * dist;
  var py = y + diry * dist;
  if ((px - cx) * sx < -0.001 || (py - cy) * sy < -0.001) return best;
  var nx = (px - cx) / rad;
  var ny = (py - cy) / rad;
  if (dirx * nx + diry * ny >= -0.0001) return best;
  return { dist: dist, x: px, y: py, nx: nx, ny: ny };
}

function firstHit(x, y, dirx, diry, walls, rad) {
  var best = null;
  if (!walls) return null;
  var n = walls.length;
  for (var i = 0; i < n; i++) {
    var w = walls[i];
    if (!w) continue;
    var x0 = w.x0, y0 = w.y0, x1 = w.x1, y1 = w.y1;
    if (!(x1 > x0) || !(y1 > y0)) continue;
    var ex0 = x0 - rad, ey0 = y0 - rad, ex1 = x1 + rad, ey1 = y1 + rad;
    if (dirx >= 0 && x > ex1) continue;
    if (dirx <= 0 && x < ex0) continue;
    if (diry >= 0 && y > ey1) continue;
    if (diry <= 0 && y < ey0) continue;
    if (dirx > 1e-8) {
      var dl = (x0 - rad - x) / dirx;
      if (dl > 0.001 && (!best || dl < best.dist)) {
        var py = y + diry * dl;
        if (py >= y0 && py <= y1) best = { dist: dl, x: x0 - rad, y: py, nx: -1, ny: 0 };
      }
    } else if (dirx < -1e-8) {
      var dr = (x1 + rad - x) / dirx;
      if (dr > 0.001 && (!best || dr < best.dist)) {
        var py2 = y + diry * dr;
        if (py2 >= y0 && py2 <= y1) best = { dist: dr, x: x1 + rad, y: py2, nx: 1, ny: 0 };
      }
    }
    if (diry > 1e-8) {
      var dt = (y0 - rad - y) / diry;
      if (dt > 0.001 && (!best || dt < best.dist)) {
        var px = x + dirx * dt;
        if (px >= x0 && px <= x1) best = { dist: dt, x: px, y: y0 - rad, nx: 0, ny: -1 };
      }
    } else if (diry < -1e-8) {
      var db = (y1 + rad - y) / diry;
      if (db > 0.001 && (!best || db < best.dist)) {
        var px2 = x + dirx * db;
        if (px2 >= x0 && px2 <= x1) best = { dist: db, x: px2, y: y1 + rad, nx: 0, ny: 1 };
      }
    }
    best = closerCircle(best, x, y, dirx, diry, x0, y0, rad, -1, -1);
    best = closerCircle(best, x, y, dirx, diry, x1, y0, rad, 1, -1);
    best = closerCircle(best, x, y, dirx, diry, x0, y1, rad, -1, 1);
    best = closerCircle(best, x, y, dirx, diry, x1, y1, rad, 1, 1);
  }
  return best;
}

function traceBullet(x, y, vx, vy, maxTime, walls, rad, speed, maxBounces) {
  var segs = [];
  var sp = Math.sqrt(vx * vx + vy * vy);
  if (!(sp > 1e-6) || !(maxTime > 0) || !(speed > 0)) return segs;
  var dirx = vx / sp;
  var diry = vy / sp;
  var t = 0;
  var bounces = 0;
  var cap = maxBounces || 16;
  var guard = 0;
  while (t < maxTime - 1e-5 && bounces <= cap && guard < 28) {
    guard++;
    var remain = (maxTime - t) * speed;
    var hit = firstHit(x, y, dirx, diry, walls, rad);
    var travel = remain;
    if (hit && hit.dist < travel) travel = hit.dist;
    if (!(travel > 0.0005)) break;
    var nt = t + travel / speed;
    var nx = x + dirx * travel;
    var ny = y + diry * travel;
    segs.push({ x0: x, y0: y, x1: nx, y1: ny, t0: t, t1: nt, bounces: bounces });
    if (!hit || hit.dist >= remain - 1e-4) break;
    var dot = dirx * hit.nx + diry * hit.ny;
    dirx = dirx - 2 * dot * hit.nx;
    diry = diry - 2 * dot * hit.ny;
    var ns = Math.sqrt(dirx * dirx + diry * diry);
    if (!(ns > 1e-8)) break;
    dirx /= ns;
    diry /= ns;
    x = nx + dirx * 0.03;
    y = ny + diry * 0.03;
    t = nt;
    bounces++;
  }
  return segs;
}

function clearance(samples, packs, tStart, tEnd) {
  var minD = 1e9;
  if (!samples || samples.length < 2 || !(tEnd > tStart)) return minD;
  var pc = packs ? packs.length : 0;
  for (var i = 0; i < samples.length - 1; i++) {
    var a = samples[i];
    var b = samples[i + 1];
    var span = b.t - a.t;
    if (!(span > 1e-6)) continue;
    for (var p = 0; p < pc; p++) {
      var pack = packs[p];
      if (!pack || !pack.segs) continue;
      var lo = tStart > pack.tMin ? tStart : pack.tMin;
      var segs = pack.segs;
      for (var s = 0; s < segs.length; s++) {
        var seg = segs[s];
        var sd = seg.t1 - seg.t0;
        if (!(sd > 1e-8)) continue;
        var c0 = a.t > lo ? a.t : lo;
        if (seg.t0 > c0) c0 = seg.t0;
        var c1 = b.t < tEnd ? b.t : tEnd;
        if (seg.t1 < c1) c1 = seg.t1;
        if (!(c1 - c0 > 1e-5)) continue;
        var bu0 = (c0 - seg.t0) / sd;
        var bu1 = (c1 - seg.t0) / sd;
        var bx0 = seg.x0 + (seg.x1 - seg.x0) * bu0;
        var by0 = seg.y0 + (seg.y1 - seg.y0) * bu0;
        var bx1 = seg.x0 + (seg.x1 - seg.x0) * bu1;
        var by1 = seg.y0 + (seg.y1 - seg.y0) * bu1;
        var tu0 = (c0 - a.t) / span;
        var tu1 = (c1 - a.t) / span;
        var tx0 = a.x + (b.x - a.x) * tu0;
        var ty0 = a.y + (b.y - a.y) * tu0;
        var tx1 = a.x + (b.x - a.x) * tu1;
        var ty1 = a.y + (b.y - a.y) * tu1;
        var d = minDistMoving(tx0, ty0, tx1, ty1, bx0, by0, bx1, by1);
        if (d < minD) minD = d;
      }
    }
  }
  return minD;
}

function stationaryMin(segs, px, py, t0, t1) {
  var samples = [{ t: t0, x: px, y: py }, { t: t1 > t0 ? t1 : t0 + 0.001, x: px, y: py }];
  return clearance(samples, [{ segs: segs, tMin: t0 }], t0, t1 > t0 ? t1 : t0 + 0.001);
}

function muzzleBlocked(x, y, angle, walls, rad, muzzle) {
  var hit = firstHit(x, y, Math.cos(angle), Math.sin(angle), walls, rad);
  return !!(hit && hit.dist < muzzle - 0.05);
}

function buildFaces(walls, rad) {
  var faces = [];
  if (!walls) return faces;
  for (var i = 0; i < walls.length; i++) {
    var w = walls[i];
    if (!w || !(w.x1 > w.x0) || !(w.y1 > w.y0)) continue;
    faces.push({ axis: 'x', p: w.x0 - rad, n: -1, a0: w.y0, a1: w.y1, wi: i });
    faces.push({ axis: 'x', p: w.x1 + rad, n: 1, a0: w.y0, a1: w.y1, wi: i });
    faces.push({ axis: 'y', p: w.y0 - rad, n: -1, a0: w.x0, a1: w.x1, wi: i });
    faces.push({ axis: 'y', p: w.y1 + rad, n: 1, a0: w.x0, a1: w.x1, wi: i });
  }
  return faces;
}

function onFree(f, x, y) {
  if (f.axis === 'x') return f.n * (x - f.p) >= -0.75;
  return f.n * (y - f.p) >= -0.75;
}

function reflectXY(f, x, y) {
  if (f.axis === 'x') return { x: 2 * f.p - x, y: y };
  return { x: x, y: 2 * f.p - y };
}

function bouncePoint(ax, ay, tx, ty, f) {
  if (f.axis === 'x') {
    var dx = tx - ax;
    if (Math.abs(dx) < 1e-6) return null;
    var u = (f.p - ax) / dx;
    if (u < 0.03 || u > 0.97) return null;
    var y = ay + (ty - ay) * u;
    if (y < f.a0 + 0.4 || y > f.a1 - 0.4) return null;
    return { x: f.p, y: y };
  }
  var dy = ty - ay;
  if (Math.abs(dy) < 1e-6) return null;
  var v = (f.p - ay) / dy;
  if (v < 0.03 || v > 0.97) return null;
  var x = ax + (tx - ax) * v;
  if (x < f.a0 + 0.4 || x > f.a1 - 0.4) return null;
  return { x: x, y: f.p };
}

function faceDist(f, x, y) {
  if (!onFree(f, x, y)) return 1e9;
  if (f.axis === 'x') {
    if (y < f.a0) return Math.hypot(x - f.p, y - f.a0);
    if (y > f.a1) return Math.hypot(x - f.p, y - f.a1);
    return Math.abs(x - f.p);
  }
  if (x < f.a0) return Math.hypot(y - f.p, x - f.a0);
  if (x > f.a1) return Math.hypot(y - f.p, x - f.a1);
  return Math.abs(y - f.p);
}

function predictPos(e, t, B) {
  var lead = t;
  if (lead > 0.45) lead = 0.45 + (lead - 0.45) * 0.25;
  var scale = (e.blocked || 0) > 0.65 ? 0.15 : 1;
  var lx = (e.vx || 0) * lead * scale;
  var ly = (e.vy || 0) * lead * scale;
  var lm = Math.hypot(lx, ly);
  if (lm > 140) {
    lx *= 140 / lm;
    ly *= 140 / lm;
  }
  var x = e.x + lx;
  var y = e.y + ly;
  var m = 4;
  if (x < B.minX + m) x = B.minX + m;
  else if (x > B.maxX - m) x = B.maxX - m;
  if (y < B.minY + m) y = B.minY + m;
  else if (y > B.maxY - m) y = B.maxY - m;
  return { x: x, y: y };
}

function relHit(bx0, by0, bx1, by1, ex0, ey0, ex1, ey1, rad) {
  var fx = bx0 - ex0;
  var fy = by0 - ey0;
  var rx = (bx1 - bx0) - (ex1 - ex0);
  var ry = (by1 - by0) - (ey1 - ey0);
  var c = fx * fx + fy * fy - rad * rad;
  if (c <= 0) return { u: 0, d: 0 };
  var a = rx * rx + ry * ry;
  var b = 2 * (fx * rx + fy * ry);
  if (a < 1e-12) return null;
  var disc = b * b - 4 * a * c;
  if (disc < 0) return null;
  var s = Math.sqrt(disc);
  var u = (-b - s) / (2 * a);
  if (u < 0 || u > 1) {
    u = (-b + s) / (2 * a);
    if (u < 0 || u > 1) return null;
  }
  return { u: u, d: 0 };
}

function firstEnemyHit(segs, enemies, B) {
  var bestT = 1e9;
  var best = null;
  var rad = B.hitR;
  if (!segs || !enemies) return null;
  for (var s = 0; s < segs.length; s++) {
    var seg = segs[s];
    var dur = seg.t1 - seg.t0;
    if (!(dur > 1e-8)) continue;
    var len = Math.hypot(seg.x1 - seg.x0, seg.y1 - seg.y0);
    var parts = Math.max(1, Math.ceil(len / 30));
    for (var i = 0; i < parts; i++) {
      var u0 = i / parts;
      var u1 = (i + 1) / parts;
      var t0 = seg.t0 + dur * u0;
      var t1 = seg.t0 + dur * u1;
      if (t0 >= bestT) continue;
      var x0 = seg.x0 + (seg.x1 - seg.x0) * u0;
      var y0 = seg.y0 + (seg.y1 - seg.y0) * u0;
      var x1 = seg.x0 + (seg.x1 - seg.x0) * u1;
      var y1 = seg.y0 + (seg.y1 - seg.y0) * u1;
      for (var k = 0; k < enemies.length; k++) {
        var e = enemies[k];
        if (!e || e.alive === false) continue;
        var p0 = predictPos(e, t0, B);
        var p1 = predictPos(e, t1, B);
        var hit = relHit(x0, y0, x1, y1, p0.x, p0.y, p1.x, p1.y, rad);
        if (!hit) continue;
        var t = t0 + (t1 - t0) * hit.u;
        if (t < bestT) {
          var approach = minDistMoving(x0, y0, x1, y1, p0.x, p0.y, p1.x, p1.y);
          bestT = t;
          best = {
            t: t,
            enemy: e,
            bounces: seg.bounces || 0,
            approach: approach
          };
        }
      }
    }
  }
  return best;
}

function cellAt(x, y, B) {
  var c = Math.floor(x / B.cell);
  var r = Math.floor(y / B.cell);
  if (c < 0) c = 0;
  if (r < 0) r = 0;
  if (c >= B.cols) c = B.cols - 1;
  if (r >= B.rows) r = B.rows - 1;
  return { c: c, r: r };
}

function bfsMaps(open, sc, sr, B) {
  var cols = B.cols;
  var rows = B.rows;
  var N = cols * rows;
  var dist = new Int16Array(N);
  var parent = new Int16Array(N);
  for (var i = 0; i < N; i++) {
    dist[i] = -1;
    parent[i] = -1;
  }
  if (sc < 0 || sr < 0 || sc >= cols || sr >= rows) return { dist: dist, parent: parent };
  var q = new Int16Array(N);
  var qs = 0;
  var qe = 0;
  var start = sr * cols + sc;
  dist[start] = 0;
  q[qe++] = start;
  var dc = [1, 0, -1, 0];
  var dr = [0, 1, 0, -1];
  var bit = [1, 2, 4, 8];
  while (qs < qe) {
    var cur = q[qs++];
    var c = cur % cols;
    var r = (cur - c) / cols;
    var mask = 0;
    if (open && open[r] && open[r][c]) mask = open[r][c];
    var d0 = dist[cur];
    for (var k = 0; k < 4; k++) {
      if ((mask & bit[k]) === 0) continue;
      var nc = c + dc[k];
      var nr = r + dr[k];
      if (nc < 0 || nr < 0 || nc >= cols || nr >= rows) continue;
      var ni = nr * cols + nc;
      if (dist[ni] !== -1) continue;
      dist[ni] = d0 + 1;
      parent[ni] = cur;
      q[qe++] = ni;
    }
  }
  return { dist: dist, parent: parent };
}

function pathTo(maps, sc, sr, gc, gr, B) {
  var cols = B.cols;
  var goal = gr * cols + gc;
  var start = sr * cols + sc;
  if (!maps || goal < 0 || goal >= maps.dist.length || maps.dist[goal] < 0) return [];
  var cells = [];
  var cur = goal;
  var guard = 0;
  while (cur !== -1 && guard < 80) {
    guard++;
    var c = cur % cols;
    var r = (cur - c) / cols;
    cells.push({
      c: c,
      r: r,
      x: c * B.cell + B.cell * 0.5,
      y: r * B.cell + B.cell * 0.5
    });
    if (cur === start) break;
    cur = maps.parent[cur];
  }
  cells.reverse();
  return cells;
}

function chooseWaypoint(me, path) {
  if (!path || path.length === 0) return { x: me.x, y: me.y };
  if (path.length === 1) return { x: path[0].x, y: path[0].y };
  var here = path[0];
  var next = path[1];
  var toNextX = next.x - here.x;
  var toNextY = next.y - here.y;
  var along = toNextX * (me.x - here.x) + toNextY * (me.y - here.y);
  var distHere = Math.hypot(me.x - here.x, me.y - here.y);
  // A positive "along" means the cell center is already behind us. Never turn
  // back to it, or the tank oscillates on the near side of the next doorway.
  if (along < 0 && distHere > 16 && path.length >= 3) {
    var afterX = path[2].x - next.x;
    var afterY = path[2].y - next.y;
    var turnDot = toNextX * afterX + toNextY * afterY;
    if (turnDot < 400) return { x: here.x, y: here.y };
  }
  var idx = 1;
  while (idx < path.length - 1 && Math.hypot(me.x - path[idx].x, me.y - path[idx].y) < 14) idx++;
  return { x: path[idx].x, y: path[idx].y };
}

function pushOut(x, y, walls, B) {
  var r = B.tankR;
  var r2 = r * r;
  var list = walls || [];
  for (var pass = 0; pass < 2; pass++) {
    for (var i = 0; i < list.length; i++) {
      var w = list[i];
      if (!w) continue;
      var cx = x < w.x0 ? w.x0 : (x > w.x1 ? w.x1 : x);
      var cy = y < w.y0 ? w.y0 : (y > w.y1 ? w.y1 : y);
      var dx = x - cx;
      var dy = y - cy;
      var d2 = dx * dx + dy * dy;
      if (d2 > 1e-12 && d2 < r2) {
        var d = Math.sqrt(d2);
        var k = (r - d) / d;
        x += dx * k;
        y += dy * k;
      } else if (d2 <= 1e-12) {
        var dl = x - w.x0;
        var dr = w.x1 - x;
        var du = y - w.y0;
        var dd = w.y1 - y;
        var m = dl;
        var side = 0;
        if (dr < m) { m = dr; side = 1; }
        if (du < m) { m = du; side = 2; }
        if (dd < m) { side = 3; }
        if (side === 0) x = w.x0 - r;
        else if (side === 1) x = w.x1 + r;
        else if (side === 2) y = w.y0 - r;
        else y = w.y1 + r;
      }
    }
  }
  if (x < B.minX) x = B.minX;
  else if (x > B.maxX) x = B.maxX;
  if (y < B.minY) y = B.minY;
  else if (y > B.maxY) y = B.maxY;
  return { x: x, y: y };
}

function applyDrive(x, y, angle, move, turn, walls, B) {
  var maxTurn = B.turnRate * B.dt;
  angle = wrap(angle + clamp(turn, -1, 1) * maxTurn);
  var spd = move >= 0 ? B.speed : B.reverse;
  var step = clamp(move, -1, 1) * spd * B.dt;
  x += Math.cos(angle) * step;
  y += Math.sin(angle) * step;
  var p = pushOut(x, y, walls, B);
  return { x: p.x, y: p.y, angle: angle };
}

function moveScale(errAbs, urgent) {
  if (urgent) {
    if (errAbs < 1.55) return 1;
    if (errAbs < 2.35) return 0.55;
    return 0;
  }
  if (errAbs < 0.42) return 1;
  if (errAbs < 0.8) return 0.35;
  return 0;
}

function driveChoice(angle, bearing, B) {
  var fwdErr = Math.abs(wrap(bearing - angle));
  var backHeading = wrap(bearing + Math.PI);
  var backErr = Math.abs(wrap(backHeading - angle));
  var tFwd = fwdErr / B.turnRate + 18 / B.speed;
  var tBack = backErr / B.turnRate + 18 / B.reverse;
  if (tBack + 0.02 < tFwd) return { move: -1, want: backHeading };
  return { move: 1, want: bearing };
}

function commandToward(angle, want, moveSign, B, urgent) {
  var maxTurn = B.turnRate * B.dt;
  var err = wrap(want - angle);
  var turn = clamp(err / maxTurn, -1, 1);
  var move = moveSign * moveScale(Math.abs(err), urgent);
  return { move: move, turn: turn };
}

function simSteer(me, want, moveSign, time, walls, B, urgent) {
  var x = me.x;
  var y = me.y;
  var angle = me.angle;
  var samples = [{ t: 0, x: x, y: y }];
  var frames = Math.max(1, Math.round(time / B.dt));
  for (var f = 0; f < frames; f++) {
    var cmd = commandToward(angle, want, moveSign, B, urgent);
    var n = applyDrive(x, y, angle, cmd.move, cmd.turn, walls, B);
    x = n.x;
    y = n.y;
    angle = n.angle;
    if (f === 0 || (f & 1) === 1 || f === frames - 1) {
      samples.push({ t: (f + 1) * B.dt, x: x, y: y });
    }
  }
  return samples;
}

function controlEscape(angle, aim, mode, sign, age, B, fireFrame, fireMove) {
  var maxTurn = B.turnRate * B.dt;
  if (fireFrame) {
    var err0 = wrap(aim - angle);
    return { move: fireMove, turn: clamp(err0 / maxTurn, -1, 1) };
  }
  if (mode === 'still') return { move: 0, turn: 0 };
  if (mode === 'rev' && age < 0.30) {
    var err1 = wrap(aim - angle);
    return { move: -1, turn: clamp(err1 / maxTurn, -1, 1) };
  }
  var want = wrap(aim + sign * Math.PI / 2);
  var err = wrap(want - angle);
  var turn = clamp(err / maxTurn, -1, 1);
  var move = Math.abs(err) > 0.82 ? 0 : 1;
  return { move: move, turn: turn };
}

function simControl(me, aim, mode, sign, duration, walls, B, startAge, firstIsFire, fireMove) {
  var x = me.x;
  var y = me.y;
  var angle = me.angle;
  var samples = [{ t: 0, x: x, y: y }];
  var frames = Math.max(1, Math.round(duration / B.dt));
  var muzzle = null;
  var blocked = false;
  var fireAngle = angle;
  for (var f = 0; f < frames; f++) {
    var age = startAge + f * B.dt;
    var fireFrame = !!(firstIsFire && f === 0);
    var cmd = controlEscape(angle, aim, mode, sign, age, B, fireFrame, fireMove);
    var n = applyDrive(x, y, angle, cmd.move, cmd.turn, walls, B);
    x = n.x;
    y = n.y;
    angle = n.angle;
    if (fireFrame) {
      fireAngle = angle;
      blocked = muzzleBlocked(x, y, fireAngle, walls, B.bulletR, B.muzzle);
      muzzle = {
        x: x + Math.cos(fireAngle) * B.muzzle,
        y: y + Math.sin(fireAngle) * B.muzzle
      };
    }
    if (f === 0 || (f & 1) === 1 || f === frames - 1) {
      samples.push({ t: (f + 1) * B.dt, x: x, y: y });
    }
  }
  return { samples: samples, blocked: blocked, fireAngle: fireAngle, muzzle: muzzle, x: x, y: y, angle: angle };
}

function readRules(obs) {
  var r = (obs && obs.rules) || {};
  var cell = r.cell || 64;
  var cols = r.cols || 10;
  var rows = r.rows || 7;
  var width = r.width || 640;
  var height = r.height || 448;
  var tankR = r.tankRadius || 13;
  return {
    cell: cell,
    cols: cols,
    rows: rows,
    width: width,
    height: height,
    tankR: tankR,
    bulletR: r.bulletRadius || 3,
    hitR: r.hitRadius || 16,
    muzzle: r.muzzle || 17,
    speed: r.speed || 92,
    reverse: r.reverseSpeed || 62,
    turnRate: r.turnRate || 3.4,
    bulletSpeed: r.bulletSpeed || 185,
    life: r.bulletLife || 5.5,
    maxBullets: r.maxBullets || 5,
    selfSafe: r.selfSafe || 0.12,
    dt: r.dt || (1 / 60),
    minX: tankR,
    maxX: width - tankR,
    minY: tankR,
    maxY: height - tankR
  };
}

function leadAngle(me, e, B) {
  var ang = Math.atan2(e.y - me.y, e.x - me.x);
  for (var i = 0; i < 3; i++) {
    var mx = me.x + Math.cos(ang) * B.muzzle;
    var my = me.y + Math.sin(ang) * B.muzzle;
    var t = Math.hypot(e.x - mx, e.y - my) / B.bulletSpeed;
    var p = predictPos(e, t, B);
    t = Math.hypot(p.x - mx, p.y - my) / B.bulletSpeed;
    var p2 = predictPos(e, t, B);
    ang = Math.atan2(p2.y - my, p2.x - mx);
  }
  return ang;
}

function addCand(list, angle, pri) {
  angle = wrap(angle);
  for (var i = 0; i < list.length; i++) {
    if (Math.abs(wrap(list[i].angle - angle)) < 0.028) {
      if (pri < list[i].pri) list[i] = { angle: angle, pri: pri };
      return;
    }
  }
  list.push({ angle: angle, pri: pri });
}

function searchShots(me, enemies, walls, faces, B, primaryId, maxT, prevAngle) {
  var found = [];
  if (!enemies || enemies.length === 0) return found;
  var cands = [];
  var limitE = enemies.length < 4 ? enemies.length : 4;
  for (var i = 0; i < limitE; i++) {
    var e = enemies[i];
    addCand(cands, Math.atan2(e.y - me.y, e.x - me.x), 1);
    addCand(cands, leadAngle(me, e, B), 0);
  }
  if (isFinite(prevAngle)) addCand(cands, prevAngle, 0.5);

  var one = [];
  var faceN = faces.length;
  for (var ei = 0; ei < limitE; ei++) {
    var en = enemies[ei];
    var rough = Math.hypot(en.x - me.x, en.y - me.y) * 1.35 / B.bulletSpeed;
    if (rough < 0.12) rough = 0.12;
    var targets = [en, predictPos(en, rough, B)];
    for (var ti = 0; ti < 2; ti++) {
      var target = ti === 0 ? { x: en.x, y: en.y } : targets[1];
      for (var fi = 0; fi < faceN; fi++) {
        var f = faces[fi];
        if (!onFree(f, me.x, me.y) || !onFree(f, target.x, target.y)) continue;
        var mir = reflectXY(f, target.x, target.y);
        var bp = bouncePoint(me.x, me.y, mir.x, mir.y, f);
        if (!bp) continue;
        var ang = Math.atan2(bp.y - me.y, bp.x - me.x);
        var sx = me.x + Math.cos(ang) * B.muzzle;
        var sy = me.y + Math.sin(ang) * B.muzzle;
        if (!onFree(f, sx, sy)) continue;
        mir = reflectXY(f, target.x, target.y);
        bp = bouncePoint(sx, sy, mir.x, mir.y, f);
        if (!bp) continue;
        ang = Math.atan2(bp.y - sy, bp.x - sx);
        var len = Math.hypot(bp.x - sx, bp.y - sy) + Math.hypot(target.x - bp.x, target.y - bp.y);
        if (len > 20 && len < 780) one.push({ angle: ang, len: len });
      }
    }
  }
  one.sort(function (a, b) { return a.len - b.len; });
  var oneCap = one.length < 12 ? one.length : 12;
  for (var oi = 0; oi < oneCap; oi++) addCand(cands, one[oi].angle, 10 + one[oi].len);

  var near = [];
  for (var nfi = 0; nfi < faceN; nfi++) {
    var fd = faceDist(faces[nfi], me.x, me.y);
    if (fd < 360) near.push({ f: faces[nfi], d: fd });
  }
  near.sort(function (a, b) { return a.d - b.d; });
  if (near.length > 7) near.length = 7;
  var two = [];
  var eCap = enemies.length < 2 ? enemies.length : 2;
  for (var a1 = 0; a1 < near.length; a1++) {
    for (var a2 = 0; a2 < near.length; a2++) {
      if (a1 === a2) continue;
      var f1 = near[a1].f;
      var f2 = near[a2].f;
      if (f1.wi === f2.wi) continue;
      for (var ej = 0; ej < eCap; ej++) {
        var et = enemies[ej];
        if (!onFree(f1, me.x, me.y) || !onFree(f2, et.x, et.y)) continue;
        var e1 = reflectXY(f2, et.x, et.y);
        var e2 = reflectXY(f1, e1.x, e1.y);
        var b1 = bouncePoint(me.x, me.y, e2.x, e2.y, f1);
        if (!b1) continue;
        var b2 = bouncePoint(b1.x, b1.y, e1.x, e1.y, f2);
        if (!b2) continue;
        var len2 = Math.hypot(b1.x - me.x, b1.y - me.y) + Math.hypot(b2.x - b1.x, b2.y - b1.y) + Math.hypot(et.x - b2.x, et.y - b2.y);
        if (len2 < 40 || len2 > 900) continue;
        two.push({ angle: Math.atan2(b1.y - me.y, b1.x - me.x), len: len2 });
      }
    }
  }
  two.sort(function (a, b) { return a.len - b.len; });
  var twoCap = two.length < 8 ? two.length : 8;
  for (var ti2 = 0; ti2 < twoCap; ti2++) addCand(cands, two[ti2].angle, 80 + two[ti2].len);

  cands.sort(function (a, b) { return a.pri - b.pri; });
  if (cands.length > 26) cands.length = 26;

  function consider(angle) {
    if (muzzleBlocked(me.x, me.y, angle, walls, B.bulletR, B.muzzle)) return;
    var mx = me.x + Math.cos(angle) * B.muzzle;
    var my = me.y + Math.sin(angle) * B.muzzle;
    var horizon = maxT + 0.15;
    if (horizon < 0.8) horizon = 0.8;
    if (horizon > 2.15) horizon = 2.15;
    var segs = traceBullet(
      mx, my,
      Math.cos(angle) * B.bulletSpeed,
      Math.sin(angle) * B.bulletSpeed,
      horizon, walls, B.bulletR, B.bulletSpeed, 8
    );
    var hit = firstEnemyHit(segs, enemies, B);
    if (!hit || hit.t > maxT) return;
    var reliable = hit.bounces === 0 ? 15.5 : (hit.bounces === 1 ? 14.2 : 12.8);
    if (hit.approach > reliable) return;
    var selfD = 1e9;
    if (hit.t > B.selfSafe) selfD = stationaryMin(segs, me.x, me.y, B.selfSafe, hit.t);
    var score = 1200 - hit.t * 250 - hit.bounces * 85;
    if (hit.bounces === 0) score += 190;
    if (hit.enemy.id === primaryId) score += 45;
    if (hit.approach < 8) score += 50;
    if (selfD < B.hitR) score -= 420;
    else if (selfD < 30) score -= (30 - selfD) * 7;
    found.push({
      angle: angle,
      tHit: hit.t,
      bounces: hit.bounces,
      score: score,
      targetId: hit.enemy.id,
      selfD: selfD,
      approach: hit.approach
    });
  }

  for (var ci = 0; ci < cands.length; ci++) consider(cands[ci].angle);

  var haveGood = false;
  for (var g = 0; g < found.length; g++) {
    if (found[g].tHit < 1.45 && found[g].selfD > B.hitR) haveGood = true;
  }
  if (!haveGood) {
    var fanN = found.length ? 18 : 30;
    for (var fan = 0; fan < fanN; fan++) {
      consider(-Math.PI + (fan + 0.5) * (Math.PI * 2 / fanN));
    }
  }

  found.sort(function (a, b) { return b.score - a.score; });
  if (found.length > 0) {
    var base = found[0].angle;
    var offsets = [-0.1, -0.05, -0.025, 0.025, 0.05, 0.1];
    for (var oi2 = 0; oi2 < offsets.length; oi2++) consider(wrap(base + offsets[oi2]));
    found.sort(function (a, b) { return b.score - a.score; });
  }
  if (found.length > 3) found.length = 3;
  return found;
}

function openBearings(me, open, B) {
  var cell = cellAt(me.x, me.y, B);
  var mask = 0;
  if (open && open[cell.r] && open[cell.r][cell.c]) mask = open[cell.r][cell.c];
  var out = [];
  var spec = [
    { b: 1, dc: 1, dr: 0 },
    { b: 2, dc: 0, dr: 1 },
    { b: 4, dc: -1, dr: 0 },
    { b: 8, dc: 0, dr: -1 }
  ];
  for (var i = 0; i < 4; i++) {
    if ((mask & spec[i].b) === 0) continue;
    var nc = cell.c + spec[i].dc;
    var nr = cell.r + spec[i].dr;
    if (nc < 0 || nr < 0 || nc >= B.cols || nr >= B.rows) continue;
    var x = nc * B.cell + B.cell * 0.5;
    var y = nr * B.cell + B.cell * 0.5;
    out.push(Math.atan2(y - me.y, x - me.x));
  }
  return out;
}

function dedupeBearings(list) {
  var out = [];
  for (var i = 0; i < list.length; i++) {
    var a = list[i];
    if (!isFinite(a)) continue;
    var dup = false;
    for (var j = 0; j < out.length; j++) {
      if (Math.abs(wrap(out[j] - a)) < 0.26) { dup = true; break; }
    }
    if (!dup) out.push(a);
    if (out.length >= 8) break;
  }
  return out;
}

function think(obs, mem) {
  var B = readRules(obs);
  var me = obs.me;
  var walls = obs.walls || [];
  var bullets = obs.bullets || [];
  var tanks = obs.tanks || [];
  var open = obs.open || [];
  var enemies = [];
  for (var ti = 0; ti < tanks.length; ti++) {
    var tk = tanks[ti];
    if (!tk || tk.alive === false) continue;
    if (tk.id === me.id || tk.me) continue;
    enemies.push(tk);
  }

  if (!mem.faces || mem.faceN !== walls.length) {
    mem.faces = buildFaces(walls, B.bulletR);
    mem.faceN = walls.length;
  }

  var myCell = cellAt(me.x, me.y, B);
  var maps = null;
  if (B.cols > 0 && B.rows > 0 && B.cols * B.rows <= 500) {
    maps = bfsMaps(open, myCell.c, myCell.r, B);
  }

  var primary = null;
  var primaryDist = 1e9;
  var nearEnemy = null;
  var nearD = 1e9;
  for (var ei = 0; ei < enemies.length; ei++) {
    var e = enemies[ei];
    var ed = Math.hypot(e.x - me.x, e.y - me.y);
    if (ed < nearD) { nearD = ed; nearEnemy = e; }
    var ec = cellAt(e.x, e.y, B);
    var pd = 1e9;
    if (maps) {
      var idx = ec.r * B.cols + ec.c;
      if (maps.dist[idx] >= 0) pd = maps.dist[idx];
    }
    if (pd < primaryDist || (pd === primaryDist && ed < (primary ? Math.hypot(primary.x - me.x, primary.y - me.y) : 1e9))) {
      primaryDist = pd;
      primary = e;
    }
  }
  if (!primary) primary = nearEnemy;

  enemies.sort(function (a, b) {
    var ac = cellAt(a.x, a.y, B);
    var bc = cellAt(b.x, b.y, B);
    var ad = maps ? maps.dist[ac.r * B.cols + ac.c] : 999;
    var bd = maps ? maps.dist[bc.r * B.cols + bc.c] : 999;
    if (ad < 0) ad = 999;
    if (bd < 0) bd = 999;
    if (ad !== bd) return ad - bd;
    return a.id - b.id;
  });

  var path = [];
  var hunt = primary;
  if (hunt && maps) {
    var hc = cellAt(hunt.x, hunt.y, B);
    path = pathTo(maps, myCell.c, myCell.r, hc.c, hc.r, B);
  }
  var drawPath = [];
  for (var pi = 0; pi < path.length && pi < 30; pi++) drawPath.push({ x: path[pi].x, y: path[pi].y });

  var packs = [];
  var horizon = 1.35;
  for (var bi = 0; bi < bullets.length; bi++) {
    var b = bullets[bi];
    if (!b || !isFinite(b.x) || !isFinite(b.vx) || !isFinite(b.vy)) continue;
    var age = b.age || 0;
    var remain = B.life - age;
    if (remain <= 0.02) continue;
    var bt = remain < horizon ? remain : horizon;
    var segs = traceBullet(b.x, b.y, b.vx, b.vy, bt, walls, B.bulletR, B.bulletSpeed, 10);
    if (!segs.length) continue;
    var tMin = b.owner === me.id ? Math.max(0, B.selfSafe - age) : 0;
    packs.push({ segs: segs, tMin: tMin, owner: b.owner, vx: b.vx, vy: b.vy });
  }
  var virtuals = 0;
  for (var vi = 0; vi < enemies.length && virtuals < 4; vi++) {
    var ve = enemies[vi];
    if (!ve.canFire || (ve.bullets || 0) >= B.maxBullets) continue;
    var va = ve.angle || 0;
    if (muzzleBlocked(ve.x, ve.y, va, walls, B.bulletR, B.muzzle)) continue;
    var vmx = ve.x + Math.cos(va) * B.muzzle;
    var vmy = ve.y + Math.sin(va) * B.muzzle;
    var vsegs = traceBullet(
      vmx, vmy,
      Math.cos(va) * B.bulletSpeed,
      Math.sin(va) * B.bulletSpeed,
      0.72, walls, B.bulletR, B.bulletSpeed, 6
    );
    var vd = stationaryMin(vsegs, me.x, me.y, 0, 0.72);
    if (vd < B.hitR + 3) {
      packs.push({ segs: vsegs, tMin: 0, owner: ve.id, vx: Math.cos(va) * B.bulletSpeed, vy: Math.sin(va) * B.bulletSpeed });
      virtuals++;
    }
  }

  var stand = [{ t: 0, x: me.x, y: me.y }, { t: horizon, x: me.x, y: me.y }];
  var standD = packs.length ? clearance(stand, packs, 0, horizon) : 1e9;

  var enemyCount = enemies.length;
  var duel = enemyCount === 1;
  var myBullets = me.bullets || 0;
  var maxT = 2.0;
  if (myBullets >= 4) maxT = 0.55;
  else if (myBullets >= 3) maxT = 0.85;
  else if (myBullets >= 2) maxT = 1.25;
  else if (myBullets >= 1) maxT = 1.7;
  if (enemyCount >= 3) {
    if (maxT > 1.3) maxT = 1.3;
  }
  if (duel) maxT += 0.3;
  if (duel && obs.t > 50) maxT += 0.55;
  if (duel && obs.t > 65) maxT += 0.35;

  var prevAngle = (mem.cache && mem.cache.list && mem.cache.list.length) ? mem.cache.list[0].angle : NaN;
  var cache = mem.cache;
  var moved = 999;
  if (cache) moved = Math.hypot(me.x - cache.x, me.y - cache.y);
  var ageF = cache ? (obs.frame - cache.frame) : 999;
  var needSearch = enemyCount > 0 && (!cache || ageF >= 6 || moved > 22 || ((me.cooldown <= 0.16 || me.canFire) && ageF >= 2));
  if (needSearch) {
    var list = searchShots(me, enemies, walls, mem.faces, B, primary ? primary.id : -1, maxT, prevAngle);
    mem.cache = { frame: obs.frame, x: me.x, y: me.y, list: list };
    cache = mem.cache;
  } else if (cache && cache.list && cache.list.length && cache.list[0].bounces === 0) {
    var track = null;
    for (var tr = 0; tr < enemies.length; tr++) {
      if (enemies[tr].id === cache.list[0].targetId) track = enemies[tr];
    }
    if (track) {
      var na = leadAngle(me, track, B);
      if (Math.abs(wrap(na - cache.list[0].angle)) < 0.4) cache.list[0].angle = na;
    }
  }

  var best = null;
  var listNow = (cache && cache.list) ? cache.list : [];
  for (var li = 0; li < listNow.length; li++) {
    var shot = listNow[li];
    if (shot.tHit > maxT) continue;
    if (mem.bad && obs.frame < mem.bad.until && Math.abs(wrap(shot.angle - mem.bad.angle)) < 0.06) continue;
    best = shot;
    break;
  }

  var wp = chooseWaypoint(me, path);
  if (nearEnemy && nearD < (duel && obs.t > 55 ? 30 : 44) && !(best && best.tHit < 0.7)) {
    var away = Math.atan2(me.y - nearEnemy.y, me.x - nearEnemy.x);
    var ac = cellAt(me.x, me.y, B);
    var step = 48;
    wp = {
      x: clamp(me.x + Math.cos(away) * step, B.minX + 8, B.maxX - 8),
      y: clamp(me.y + Math.sin(away) * step, B.minY + 8, B.maxY - 8)
    };
    if (maps && open[ac.r]) {
      var bearings = openBearings(me, open, B);
      var bestB = null;
      var bestAway = -1e9;
      for (var ob = 0; ob < bearings.length; ob++) {
        var dot = Math.cos(bearings[ob]) * Math.cos(away) + Math.sin(bearings[ob]) * Math.sin(away);
        if (dot > bestAway) { bestAway = dot; bestB = bearings[ob]; }
      }
      if (bestB !== null) {
        wp = {
          x: me.x + Math.cos(bestB) * 64,
          y: me.y + Math.sin(bestB) * 64
        };
      }
    }
  }
  if ((!path || path.length === 0) && hunt) wp = { x: hunt.x, y: hunt.y };

  var huntBearing = Math.atan2(wp.y - me.y, wp.x - me.x);
  var huntChoice = driveChoice(me.angle, huntBearing, B);
  var huntSamples = simSteer(me, huntChoice.want, huntChoice.move, 0.62, walls, B);
  var huntScore = { minD: 1e9 };
  if (packs.length) {
    huntScore.minD = clearance(huntSamples, packs, 0, 0.62);
  }

  var aimErr = best ? wrap(best.angle - me.angle) : 0;
  var aimAbs = Math.abs(aimErr);
  var clean = best && best.selfD > 22;
  var shouldAim = !!(best && aimAbs < 1.25 && (aimAbs < 0.62 || best.bounces === 0 || (clean && best.tHit < 2.05)));
  if (shouldAim) {
    if (!mem.aimSince) mem.aimSince = obs.t;
    if (obs.t - mem.aimSince > 1.7) {
      shouldAim = false;
      mem.aimSince = 0;
      mem.bad = { angle: best.angle, until: obs.frame + 18 };
    }
  } else if (!best) {
    mem.aimSince = 0;
  }

  var escaping = false;
  if (mem.esc && obs.t < mem.esc.until) {
    var escAge = obs.t - mem.esc.t0;
    var escSim = simControl(
      { x: me.x, y: me.y, angle: me.angle },
      mem.esc.aim, mem.esc.mode, mem.esc.sign,
      0.5, walls, B, escAge, false, 0
    );
    var escD = packs.length ? clearance(escSim.samples, packs, 0, 0.5) : 1e9;
    if (escD < B.hitR - 0.5) {
      mem.esc = null;
    } else {
      escaping = true;
    }
  } else {
    mem.esc = null;
  }

  var dangerous = false;
  if (packs.length) {
    if (shouldAim || escaping) dangerous = standD < B.hitR + 5;
    else dangerous = huntScore.minD < B.hitR + 4 || standD < B.hitR + 4;
  }

  var dodgeCmd = null;
  if (!dangerous) mem.dlock = null;
  if (dangerous && !escaping) {
    var locked = mem.dlock && obs.t < mem.dlock.until;
    if (locked) {
      var lockSamples = simSteer(me, mem.dlock.want, mem.dlock.move, 0.5, walls, B, true);
      var lockD = clearance(lockSamples, packs, 0, 0.5);
      if (lockD < B.hitR) locked = false;
    }
    if (locked) {
      dodgeCmd = commandToward(me.angle, mem.dlock.want, mem.dlock.move, B, true);
    } else {
      var bearings = [];
      bearings.push(me.angle);
      bearings.push(wrap(me.angle + Math.PI));
      bearings.push(wrap(me.angle + Math.PI / 2));
      bearings.push(wrap(me.angle - Math.PI / 2));
      var threatD = 1e9;
      var threatAng = 0;
      for (var tp = 0; tp < packs.length; tp++) {
        var pd = stationaryMin(packs[tp].segs, me.x, me.y, packs[tp].tMin, 1.1);
        if (pd < threatD) {
          threatD = pd;
          threatAng = Math.atan2(packs[tp].vy || 0, packs[tp].vx || 1);
        }
      }
      if (threatD < B.hitR + 10) {
        bearings.unshift(wrap(threatAng + Math.PI / 2));
        bearings.unshift(wrap(threatAng - Math.PI / 2));
      }
      var opens = openBearings(me, open, B);
      for (var obi = 0; obi < opens.length; obi++) bearings.push(opens[obi]);
      bearings.push(huntBearing);
      if (best) {
        bearings.push(wrap(best.angle + Math.PI / 2));
        bearings.push(wrap(best.angle - Math.PI / 2));
      }
      var useB = dedupeBearings(bearings);
      var bestMan = null;
      var planD = shouldAim ? standD : huntScore.minD;
      for (var mi = 0; mi < useB.length; mi++) {
        var ch = driveChoice(me.angle, useB[mi], B);
        var samples = simSteer(me, ch.want, ch.move, 0.7, walls, B, true);
        var minD = clearance(samples, packs, 0, 0.7);
        var soon = clearance(samples, packs, 0, 0.3);
        var end = samples[samples.length - 1];
        var prog = Math.hypot(me.x - wp.x, me.y - wp.y) - Math.hypot(end.x - wp.x, end.y - wp.y);
        var score = minD + prog * 0.06;
        if (minD < B.hitR) score -= 140;
        else if (minD < B.hitR + 5) score -= 10;
        else score += 16;
        if (soon < B.hitR + 1) score -= 35;
        if (!bestMan || score > bestMan.score) {
          bestMan = { score: score, minD: minD, want: ch.want, move: ch.move };
        }
      }
      if (bestMan && (bestMan.minD + 0.8 < planD || planD < B.hitR + 2.5)) {
        mem.dlock = { want: bestMan.want, move: bestMan.move, until: obs.t + 0.3 };
        dodgeCmd = commandToward(me.angle, bestMan.want, bestMan.move, B, true);
      }
    }
  }

  function finish(move, turn, fire, say, dodging, aim) {
    var out = {
      move: clamp(move, -1, 1),
      turn: clamp(turn, -1, 1),
      fire: !!fire
    };
    if (say) out.say = String(say).slice(0, 14);
    if (aim !== undefined && isFinite(aim)) out.aim = aim;
    if (dodging) out.dodging = true;
    if (drawPath.length) out.path = drawPath;
    return out;
  }

  if (escaping) {
    var ageNow = obs.t - mem.esc.t0;
    var ecNow = controlEscape(me.angle, mem.esc.aim, mem.esc.mode, mem.esc.sign, ageNow, B, false, 0);
    return finish(ecNow.move, ecNow.turn, false, 'peel', true, mem.esc.aim);
  }

  if (dodgeCmd) {
    mem.forceRev = 0;
    return finish(dodgeCmd.move, dodgeCmd.turn, false, 'dodge', true, best ? best.angle : undefined);
  }

  var blk = me.blocked || 0;
  if (blk > 0.6) mem.blk = (mem.blk || 0) + 1;
  else mem.blk = Math.max(0, (mem.blk || 0) - 1);
  if (!mem.anchor) mem.anchor = { x: me.x, y: me.y, t: obs.t };
  if (obs.t - mem.anchor.t > 1.35) {
    var drift = Math.hypot(me.x - mem.anchor.x, me.y - mem.anchor.y);
    mem.anchor = { x: me.x, y: me.y, t: obs.t };
    if (drift < 6) mem.forceRev = 12;
  }
  if (mem.blk > 12) mem.forceRev = 14;

  var maxTurnCmd = B.turnRate * B.dt;
  var aligned = !!(best && aimAbs <= maxTurnCmd + 1e-4);
  if (aligned && me.canFire && !dodgeCmd) {
    var tried = mem.lastTry && obs.frame - mem.lastTry < 5 && Math.abs(wrap(best.angle - mem.lastTryAngle)) < 0.04;
    if (!tried) {
      mem.lastTry = obs.frame;
      mem.lastTryAngle = best.angle;
      var policies = [
        { mode: 'still', fireMove: 0, sign: 1 },
        { mode: 'peel', fireMove: 0, sign: 1 },
        { mode: 'peel', fireMove: 0, sign: -1 },
        { mode: 'rev', fireMove: -1, sign: 1 },
        { mode: 'rev', fireMove: -1, sign: -1 }
      ];
      var dur = best.tHit + 0.12;
      if (dur < 1.0) dur = 1.0;
      if (dur > 2.05) dur = 2.05;
      var winner = null;
      for (var polI = 0; polI < policies.length; polI++) {
        var pol = policies[polI];
        var preview = simControl(
          { x: me.x, y: me.y, angle: me.angle },
          best.angle, pol.mode, pol.sign, B.dt, walls, B, 0, true, pol.fireMove
        );
        if (preview.blocked || !preview.muzzle) continue;
        var shotSegs = traceBullet(
          preview.muzzle.x, preview.muzzle.y,
          Math.cos(preview.fireAngle) * B.bulletSpeed,
          Math.sin(preview.fireAngle) * B.bulletSpeed,
          dur, walls, B.bulletR, B.bulletSpeed, 12
        );
        var hit = firstEnemyHit(shotSegs, enemies, B);
        if (!hit || hit.t > maxT) continue;
        var reliable2 = hit.bounces === 0 ? 15.5 : (hit.bounces === 1 ? 14.2 : 12.8);
        if (hit.approach > reliable2) continue;
        var poseMe = { x: preview.samples[preview.samples.length - 1].x, y: preview.samples[preview.samples.length - 1].y, angle: preview.fireAngle };
        // preview of only one frame ends at the fire pose; resim escape from that pose
        var after = simControl(poseMe, best.angle, pol.mode, pol.sign, dur, walls, B, B.dt, false, 0);
        var ownPack = [{ segs: shotSegs, tMin: B.selfSafe }];
        var ownD = hit.t <= B.selfSafe ? 1e9 : clearance(after.samples, ownPack, B.selfSafe, hit.t);
        var othD = packs.length ? clearance(after.samples, packs, 0, dur < 1.2 ? dur : 1.2) : 1e9;
        var ownOK = ownD > B.hitR + 2;
        var othOK = othD > B.hitR + 1;
        if (!ownOK || !othOK) continue;
        var rank = ownD * 2 + othD;
        if (pol.mode === 'still' && ownD > 24) rank += 36;
        if (!winner || rank > winner.rank) {
          winner = { rank: rank, pol: pol, ownD: ownD, hit: hit };
        }
      }
      if (winner) {
        mem.aimSince = 0;
        mem.bad = null;
        if (winner.pol.mode !== 'still') {
          mem.esc = {
            mode: winner.pol.mode,
            aim: best.angle,
            sign: winner.pol.sign,
            t0: obs.t,
            until: obs.t + (winner.pol.mode === 'rev' ? 0.62 : 0.5)
          };
        } else {
          mem.esc = null;
        }
        var fireTurn = clamp(aimErr / maxTurnCmd, -1, 1);
        return finish(winner.pol.fireMove, fireTurn, true, 'fire', false, best.angle);
      }
      mem.bad = { angle: best.angle, until: obs.frame + 10 };
    }
  }

  if ((mem.forceRev || 0) > 0 && !shouldAim) {
    mem.forceRev--;
    var spin = (me.id % 2 === 0) ? 1 : -1;
    return finish(-1, spin, false, 'reverse', false, best ? best.angle : undefined);
  }

  if (shouldAim && best) {
    var turnAim = clamp(aimErr / maxTurnCmd, -1, 1);
    var say = aimAbs < 0.2 ? 'locked' : 'lining up';
    return finish(0, turnAim, false, say, false, best.angle);
  }

  if (enemyCount === 0) {
    return finish(0, 0, false, '', false, undefined);
  }

  var huntCmd = commandToward(me.angle, huntChoice.want, huntChoice.move, B);
  var huntSay = duel ? 'closing in' : 'hunt';
  return finish(huntCmd.move, huntCmd.turn, false, huntSay, false, best ? best.angle : huntBearing);
}

registerAI({
  name: 'Stillwater',
  act: function (obs, mem) {
    try {
      if (!obs || !obs.me || !isFinite(obs.me.x) || !isFinite(obs.me.y)) {
        return { move: 0, turn: 0, fire: false };
      }
      return think(obs, mem || {});
    } catch (err) {
      if (mem) mem._err = String(err && err.stack ? err.stack : err);
      return { move: 0, turn: 0, fire: false };
    }
  }
});
