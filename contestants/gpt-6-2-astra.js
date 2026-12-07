// MirrorMink uses maze routes to hunt in duels and find cover in crowds.
// It tests bank shots over their full lifetime and drives the safest useful arc.
(() => {
  "use strict";
  const PI = Math.PI, TAU = 2 * PI, DT = 1 / 60, TURN = 3.4 * DT;
  const BS = 185, LIFE = 5.5 + DT, ARM = 7 * DT, MUZ = 17;
  const F = [0, 1, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72];
  const T = F.map(f => f * DT), N = F.length - 1, H = T[N];
  const P = .25, K = 18, FORE = K * P, EPS = 1e-8;
  const AMMO = [.19, .24, .31, .43, .58];
  const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
  const wrap = a => a > PI ? a - TAU : a < -PI ? a + TAU : a;
  const sq = x => x * x;
  const cell = (x, y) => clamp(Math.floor(y / 64), 0, 6) * 10 +
                          clamp(Math.floor(x / 64), 0, 9);
  const cx = i => (i % 10) * 64 + 32, cy = i => Math.floor(i / 10) * 64 + 32;

  function minSq(x, y, dx, dy) {
    const z = dx * dx + dy * dy;
    const f = z > 1e-12 ? clamp(-(x * dx + y * dy) / z, 0, 1) : 0;
    return sq(x + f * dx) + sq(y + f * dy);
  }

  // Enter the expanded box first. In a corner square the actual entry is
  // the near root of a ray/circle intersection, not the box intersection.
  function cast(g, x, y, u, v, len, r, touch = false) {
    let best = Infinity, nx = 0, ny = 0;
    const ix = Math.abs(u) > 1e-12 ? 1 / u : 0;
    const iy = Math.abs(v) > 1e-12 ? 1 / v : 0;
    const walls = len + r <= 27 ? g.local[cell(x, y)] : g.walls;
    for (let j = 0; j < walls.length; j++) {
      const w = walls[j], l = w.x0 - r, h = w.x1 + r;
      const t = w.y0 - r, b = w.y1 + r;
      let ax = -Infinity, bx = Infinity, ay = -Infinity, by = Infinity;
      if (ix) {
        ax = ((ix > 0 ? l : h) - x) * ix;
        bx = ((ix > 0 ? h : l) - x) * ix;
      } else if (x < l || x > h) continue;
      if (iy) {
        ay = ((iy > 0 ? t : b) - y) * iy;
        by = ((iy > 0 ? b : t) - y) * iy;
      } else if (y < t || y > b) continue;
      let d = Math.max(0, ax, ay);
      if (d > len || d >= best || Math.min(bx, by) + EPS < d) continue;
      const px = x + d * u, py = y + d * v;
      let a = px - clamp(px, w.x0, w.x1), c = py - clamp(py, w.y0, w.y1);
      if (a && c) {
        const k = -(a * u + c * v), z = a * a + c * c - r * r;
        const disc = k * k - z;
        if (k <= 0 || disc < -1e-10) continue;
        const extra = Math.max(0, z / (k + Math.sqrt(Math.max(0,disc))));
        d += extra;
        if (d > len || d >= best) continue;
        a += u * extra; c += v * extra;
        const mag = Math.sqrt(a * a + c * c);
        if (!mag) continue;
        a /= mag; c /= mag;
      } else if (a) a = a < 0 ? -1 : 1;
      else if (c) c = c < 0 ? -1 : 1;
      else { g.nx = -u; g.ny = -v; return d; }
      if (!touch && a * u + c * v >= -1e-10) continue;
      best = d; nx = a; ny = c;
    }
    g.nx = nx; g.ny = ny;
    return best;
  }

  function clear(g, x, y, X, Y, r) {
    const dx = X - x, dy = Y - y, d = Math.sqrt(dx * dx + dy * dy);
    return d < EPS || cast(g, x, y, dx / d, dy / d, d, r) > d;
  }

  function push(g, x, y) {
    for (let pass = 0; pass < 2; pass++) {
      let changed = false;
      const ws = g.local[cell(x, y)];
      for (let j = 0; j < ws.length; j++) {
        const w = ws[j], dx = x - clamp(x, w.x0, w.x1);
        const dy = y - clamp(y, w.y0, w.y1), d2 = dx * dx + dy * dy;
        if (d2 >= 169) continue;
        if (d2 > 0) {
          const f = 13 / Math.sqrt(d2) - 1;
          x += dx * f; y += dy * f;
        } else {
          const a = x - w.x0, b = w.x1 - x, c = y - w.y0, d = w.y1 - y;
          const m = Math.min(a, b, c, d);
          if (a === m) x = w.x0 - 13;
          else if (b === m) x = w.x1 + 13;
          else if (c === m) y = w.y0 - 13;
          else y = w.y1 + 13;
        }
        changed = true;
      }
      if (!changed) break;
    }
    g.x = clamp(x, 13, 627); g.y = clamp(y, 13, 435);
  }

  function setup(obs) {
    const lists = n => Array.from({length: n}, () => []);
    const g = {
      walls: obs.walls || [], local: lists(70), nb: lists(70),
      dist: new Uint8Array(4900), vis: new Uint8Array(4900),
      danger: lists(N), history: [], enemies: [], close: [], route: [],
      seen: new Int32Array(4096), stamp: 0, lock: NaN, goal: -1,
      tx: new Float64Array(N + 1), ty: new Float64Array(N + 1),
      planX: new Float64Array(N + 1), planY: new Float64Array(N + 1),
      arc: Array.from({length: 4}, () => new Float64Array(F[N] + 1)),
      cs: Math.cos(TURN), sn: Math.sin(TURN), escape: -1, prevMove: 0,
      anchorX: obs.me.x, anchorY: obs.me.y, since: obs.frame, lastShot: -100,
      flankUntil: -1, vetoUntil: -1
    };
    for (let i = 0; i < 70; i++) {
      const x = cx(i), y = cy(i);
      for (const w of g.walls)
        if (w.x0 <= x + 61 && w.x1 >= x - 61 && w.y0 <= y + 61 && w.y1 >= y - 61)
          g.local[i].push(w);
    }
    for (let i = 0; i < 70; i++) {
      const c = i % 10, r = (i / 10) | 0;
      const mask = obs.open && obs.open[r] ? obs.open[r][c] : undefined;
      for (const [j, bit, ok] of [[i+1,1,c<9],[i+10,2,r<6],[i-1,4,c>0],[i-10,8,r>0]])
        if (ok && (mask == null ? clear(g,cx(i),cy(i),cx(j),cy(j),13) : mask & bit))
          g.nb[i].push(j);
    }
    g.dist.fill(250);
    const q = new Uint8Array(70);
    for (let i = 0; i < 70; i++) {
      const off = i * 70;
      let h = 0, n = 1; q[0] = i; g.dist[off + i] = 0;
      while (h < n) {
        const j = q[h++];
        for (const k of g.nb[j]) if (g.dist[off + k] === 250) {
          g.dist[off + k] = g.dist[off + j] + 1; q[n++] = k;
        }
      }
      for (let j = i; j < 70; j++)
        g.vis[off + j] = g.vis[j * 70 + i] = +clear(g,cx(i),cy(i),cx(j),cy(j),3);
    }
    return g;
  }

  function forecast(g, me, tanks) {
    const es = g.enemies, close = g.close;
    es.length = close.length = 0;
    for (const t of tanks) {
      if (!t.alive || t.id === me.id) continue;
      let e = g.history[t.id];
      if (!e) e = g.history[t.id] = {
        x: [], y: [], u: [], v: [], bx: [], by: [], lastA: t.angle, omega: 0
      };
      e.omega = .65 * e.omega + .35 * clamp(wrap(t.angle - e.lastA) / DT, -3.4, 3.4);
      e.lastA = t.angle; e.t = t; e.cell = cell(t.x,t.y);
      let x = t.x, y = t.y, u = t.vx, v = t.vy;
      e.x[0] = x; e.y[0] = y;
      e.l = e.r = x; e.top = e.bot = y;
      e.mobile = Math.min(1, Math.sqrt(u*u + v*v) / 85);
      e.range = Math.sqrt(sq(x-me.x) + sq(y-me.y));
      e.rank = e.range + 19 * g.dist[cell(me.x,me.y)*70 + e.cell];
      for (let i = 0; i < K; i++) {
        if (e.mobile > .015) {
          if (i < 4 && Math.abs(e.omega) > .08) {
            const a = e.omega * (.105/(1+.6*i)), c = Math.cos(a), s = Math.sin(a);
            const nu = c*u - s*v; v = s*u + c*v; u = nu;
          }
          const dt = P/2 * (i < 4 ? 1 : i < 8 ? .8 : .55);
          for (let j = 0; j < 2; j++) {
            push(g, x + u*dt, y + v*dt); x = g.x; y = g.y;
          }
        }
        e.x[i+1] = x; e.y[i+1] = y;
        e.u[i] = (x-e.x[i])/P; e.v[i] = (y-e.y[i])/P;
        e.l = Math.min(e.l,x); e.r = Math.max(e.r,x);
        e.top = Math.min(e.top,y); e.bot = Math.max(e.bot,y);
      }
      if (e.range < 26 + 2*92*H + 3) {
        for (let j = 0; j <= N; j++) {
          const k = Math.floor(T[j]/P), dt = T[j] - P*k;
          e.bx[j] = e.x[k] + e.u[k]*dt; e.by[j] = e.y[k] + e.v[k]*dt;
        }
        // The first step uses the actual last-frame velocity.
        push(g,t.x+t.vx*DT,t.y+t.vy*DT); e.bx[1] = g.x; e.by[1] = g.y;
        close.push(e);
      }
      es.push(e);
    }
    es.sort((a,b) => a.rank-b.rank || a.t.id-b.t.id);
  }

  function navigate(g, obs) {
    const me = obs.me, es = g.enemies, here = cell(me.x,me.y);
    g.urgent = es.length === 1 ? clamp(((obs.t || 0)-60)/17,0,1) : 0;
    if (es.length === 1) {
      const target = es[0].cell;
      if (sq(me.x-g.anchorX)+sq(me.y-g.anchorY)>324 || g.count!==1) {
        g.anchorX=me.x; g.anchorY=me.y; g.since=obs.frame;
      }
      if (obs.frame-Math.max(g.since,g.lastShot)>90-32*g.urgent &&
          obs.frame>g.flankUntil && g.nb[here].length) {
        // Change firing lanes when repeated peeks from one spot get nowhere.
        let best=-Infinity;
        for (let i=0; i<70; i++) {
          const d=g.dist[here*70+i];
          if (d<1 || d>3 || i===target) continue;
          const z=5*g.vis[i*70+target]-1.2*g.dist[i*70+target]-d+
            .6*g.nb[i].length-(i===g.flank?2:0);
          if (z>best) { best=z; g.flank=i; }
        }
        if (best>-Infinity) g.flankUntil=obs.frame+100;
        g.since=obs.frame;
      }
      if (here===g.flank) g.flankUntil=-1;
      g.goal=obs.frame<g.flankUntil ? g.flank : target;
    }
    else if (g.goal < 0 || g.count !== es.length || obs.frame % 12 === 1) {
      let best = -Infinity, goal = here;
      for (let i = 0; i < 70; i++) {
        const walk = g.dist[here*70+i];
        if (walk === 250) continue;
        let nearest = 20, exposure = 0;
        for (const e of es) {
          const d = g.dist[i*70+e.cell];
          nearest = Math.min(nearest,d);
          if (g.vis[i*70+e.cell]) exposure += 7/(1+.22*d);
          if (d < 3) exposure += (3-d)*2;
        }
        const val = 3.7*Math.min(nearest,7) - 1.15*walk - exposure +
          Math.min(3,g.nb[i].length) - (g.nb[i].length < 2 ? 5 : 0) + (i===g.goal ? 1.8 : 0);
        if (val > best) { best = val; goal = i; }
      }
      g.goal = goal;
    }
    g.count = es.length;
    const route = g.route; route.length = 0;
    let cur = here, last = -1;
    while (cur !== g.goal && route.length < 8) {
      let next = -1, best = -Infinity;
      for (const j of g.nb[cur]) {
        if (g.dist[j*70+g.goal] >= g.dist[cur*70+g.goal]) continue;
        let z = .35*g.nb[j].length + (last >= 0 && j-cur === cur-last ? .65 : 0);
        if (es.length > 1) for (const e of es)
          z -= 3/(.4+g.dist[j*70+e.cell]) + .45*g.vis[j*70+e.cell];
        if (z > best) { best = z; next = j; }
      }
      if (next < 0) break;
      route.push(next); last = cur; cur = next;
    }
    g.wx = cx(here); g.wy = cy(here);
    for (let j = Math.min(3,route.length-1); j >= 0; j--) {
      const x = cx(route[j]), y = cy(route[j]);
      if (clear(g,me.x,me.y,x,y,14)) { g.wx=x; g.wy=y; break; }
    }
    const prey = es[0].t;
    if (es.length===1 && g.goal===es[0].cell && es[0].range < 140 &&
        clear(g,me.x,me.y,prey.x,prey.y,13)) {
      g.wx=prey.x; g.wy=prey.y;
    }
  }

  // A bucket stores only the part of a bullet segment in that time slice.
  function hazard(g, me, x, y, u, v, start, end, armed, weight) {
    if (end <= start || sq(x-me.x)+sq(y-me.y) > sq((BS+92)*H+42)) return;
    for (let k=0; k<32 && start < end-EPS; k++) {
      const left = (end-start)*BS, hit = cast(g,x,y,u,v,left,3);
      const nx = g.nx, ny = g.ny, len = Math.min(left,hit), t1 = start+len/BS;
      for (let j=0; j<N; j++) {
        const a = Math.max(T[j],start,armed), b = Math.min(T[j+1],t1);
        if (a >= b) continue;
        const X=x+(a-start)*BS*u, Y=y+(a-start)*BS*v, d=(b-a)*BS;
        const dx=d*u, dy=d*v, reach=39+92*b;
        if (Math.min(X,X+dx)>me.x+reach || Math.max(X,X+dx)<me.x-reach ||
            Math.min(Y,Y+dy)>me.y+reach || Math.max(Y,Y+dy)<me.y-reach) continue;
        const dt=T[j+1]-T[j];
        g.danger[j].push(X,Y,dx,dy,(a-T[j])/dt,(b-a)/dt,weight);
      }
      if (hit >= left) break;
      x+=len*u+nx*1e-6; y+=len*v+ny*1e-6;
      const dot=2*(u*nx+v*ny); u-=dot*nx; v-=dot*ny; start=t1;
    }
  }

  function threats(g, obs) {
    const me=obs.me;
    for (const b of g.danger) b.length=0;
    for (const b of obs.bullets || [])
      hazard(g,me,b.x,b.y,b.vx/BS,b.vy/BS,0,Math.min(H,LIFE-b.age),
             b.owner===me.id ? ARM-b.age : 0,1);
    for (const e of g.enemies) {
      const t=e.t, delay=Math.max(0,t.cooldown-DT);
      if (e.range>285 || delay>.40 || t.bullets>=5) continue;
      const j=Math.floor(delay/P);
      const x=e.x[j]+e.u[j]*(delay-P*j), y=e.y[j]+e.v[j]*(delay-P*j);
      const direct=Math.atan2(me.y-y,me.x-x);
      let a=t.angle+clamp(e.omega*delay,-.45,.45);
      if (Math.abs(wrap(direct-t.angle)) < .07+3.4*delay) a=direct;
      const u=Math.cos(a), v=Math.sin(a);
      if (cast(g,x,y,u,v,MUZ,3,true)>MUZ)
        hazard(g,me,x+MUZ*u,y+MUZ*v,u,v,delay,H,0,.18-.06*g.urgent);
    }
  }

  // A positive rating requires an intercept AND a complete safe life trace.
  function shot(g, ox, oy, a, plan) {
    let u=Math.cos(a), v=Math.sin(a);
    if (cast(g,ox,oy,u,v,MUZ,3,true)<=MUZ) return 0;
    let x=ox+MUZ*u, y=oy+MUZ*v, t=0, best=0;
    for (let k=0; k<64; k++) {
      const left=(LIFE-t)*BS, hit=cast(g,x,y,u,v,left,3);
      const nx=g.nx, ny=g.ny, len=Math.min(left,hit), t1=t+len/BS;
      const vx=u*BS, vy=v*BS, X=x+len*u, Y=y+len*v;
      const armed=Math.max(t,ARM);
      if (armed<t1 && minSq(x+(armed-t)*vx-ox,y+(armed-t)*vy-oy,
                            (t1-armed)*vx,(t1-armed)*vy) < sq(17.6)) return 0;
      if (plan && armed<H) for (let j=1; j<=N; j++) {
        const lo=Math.max(armed,T[j-1]), hi=Math.min(t1,T[j]);
        if (hi<=lo) continue;
        const dt=T[j]-T[j-1], U=(g.planX[j]-g.planX[j-1])/dt;
        const V=(g.planY[j]-g.planY[j-1])/dt;
        if (minSq(x+(lo-t)*vx-g.planX[j-1]-(lo-T[j-1])*U,
                  y+(lo-t)*vy-g.planY[j-1]-(lo-T[j-1])*V,
                  (hi-lo)*(vx-U),(hi-lo)*(vy-V)) < sq(18.5)) return 0;
      }
      if (k<=3 && t<FORE) for (const e of g.enemies) {
        if (Math.min(x,X)>e.r+16 || Math.max(x,X)<e.l-16 ||
            Math.min(y,Y)>e.bot+16 || Math.max(y,Y)<e.top-16) continue;
        for (let j=Math.floor(t/P); j<K && P*j<t1; j++) {
          const lo=Math.max(t,P*j), hi=Math.min(t1,P*(j+1));
          const rx=x+(lo-t)*vx-e.x[j]-(lo-P*j)*e.u[j];
          const ry=y+(lo-t)*vy-e.y[j]-(lo-P*j)*e.v[j];
          const dx=vx-e.u[j], dy=vy-e.v[j];
          const h=clamp(-(rx*dx+ry*dy)/(dx*dx+dy*dy+1e-12),0,hi-lo);
          const miss=sq(rx+h*dx)+sq(ry+h*dy);
          if (miss<256) best=Math.max(best,(1-.48*miss/256)/
            (1+(.43+.42*e.mobile)*(lo+h)+.11*k));
        }
      }
      if (hit>=left || t1>=LIFE-EPS) return best;
      if (k>=3 && !best) return 0;
      x=X+nx*1e-6; y=Y+ny*1e-6;
      const dot=2*(u*nx+v*ny); u-=dot*nx; v-=dot*ny; t=t1;
    }
    return 0;
  }

  function aim(g, obs) {
    const m=obs.me, old=g.lock, es=g.enemies;
    let best=0, angle=NaN, quality=0;
    g.stamp++;
    function test(a) {
      a=wrap(a);
      const idx=clamp(Math.floor((a+PI)*4096/TAU),0,4095);
      if (g.seen[idx]===g.stamp) return;
      g.seen[idx]=g.stamp;
      const q=shot(g,m.x,m.y,a,false);
      if (q<Math.max(.16,(AMMO[m.bullets] || .19)-.075-.04*g.urgent)) return;
      let val=q/(1+.22*Math.abs(wrap(a-m.angle)));
      if (m.bullets && obs.frame-g.lastShot<50) {
        const spread=Math.abs(wrap(a-g.lastAngle))*Math.min(es[0].range,300);
        val*=.72+.28*Math.min(1,spread/12);
      }
      if (Number.isFinite(old) && Math.abs(wrap(a-old))<.035) val*=1.025;
      if (obs.frame<g.vetoUntil && Math.abs(wrap(a-g.veto))<.045) val*=.73;
      if (val>best) { best=val; angle=a; quality=q; }
    }
    test(m.angle); test(m.angle+TURN); test(m.angle-TURN);
    if (Number.isFinite(old)) { test(old); test(old+.028); test(old-.028); }
    for (let i=0; i<Math.min(es.length,3); i++) {
      const e=es[i];
      let d=e.range, dx=e.t.x-m.x, dy=e.t.y-m.y;
      for (let j=0; j<3; j++) {
        const t=clamp((d-MUZ)/BS,0,FORE), k=Math.min(K-1,Math.floor(t/P));
        dx=e.x[k]+e.u[k]*(t-P*k)-m.x; dy=e.y[k]+e.v[k]*(t-P*k)-m.y;
        d=Math.sqrt(dx*dx+dy*dy);
      }
      const a=Math.atan2(dy,dx), off=Math.min(.38,10/Math.max(20,d));
      test(a); test(a+off); test(a-off);
    }
    const count=g.walls.length, e=es[0];
    for (let i=0; i<Math.min(count,8); i++) {
      const w=g.walls[(obs.frame*8+i)%count], vert=w.y1-w.y0>w.x1-w.x0;
      const A=vert?m.x:m.y, B=vert?m.y:m.x;
      const edge=A<(vert?w.x0:w.y0) ? (vert?w.x0:w.y0)-3 : (vert?w.x1:w.y1)+3;
      const U=vert?e.t.x:e.t.y, V=vert?e.t.y:e.t.x;
      const dt=clamp((Math.sqrt(sq(2*edge-U-A)+sq(V-B))-MUZ)/BS,0,FORE);
      const j=Math.min(K-1,Math.floor(dt/P));
      const ex=e.x[j]+e.u[j]*(dt-P*j), ey=e.y[j]+e.v[j]*(dt-P*j);
      const du=2*edge-(vert?ex:ey)-A, dv=(vert?ey:ex)-B;
      if (Math.abs(du)<EPS) continue;
      const f=(edge-A)/du, b=B+f*dv;
      if (f>0 && f<1 && b>=(vert?w.y0:w.x0) && b<=(vert?w.y1:w.x1))
        test(vert?Math.atan2(dv,du):Math.atan2(du,dv));
    }
    for (let i=0; i<14; i++)
      test(-PI+TAU*(i+(obs.frame%13)/13)/14);
    g.lock=angle; g.quality=quality;
  }

  function drive(g, obs) {
    const m=obs.me, c=Math.cos(m.angle), s=Math.sin(m.angle);
    // Prefix sums integrate discrete turn-before-move frames in either gear.
    for (let side=0; side<2; side++) {
      let u=c, v=s; const sn=side?g.sn:-g.sn, ax=g.arc[2*side], ay=g.arc[2*side+1];
      for (let j=1; j<=F[N]; j++) {
        const nu=u*g.cs-v*sn; v=v*g.cs+u*sn; u=nu;
        ax[j]=ax[j-1]+u; ay[j]=ay[j-1]+v;
      }
    }
    const wx=g.wx-m.x, wy=g.wy-m.y, d0=Math.sqrt(wx*wx+wy*wy);
    const nav=Math.atan2(wy,wx), has=Number.isFinite(g.lock) && m.bullets<5;
    const duel=g.enemies.length===1;
    const navW=(has ? (duel ? .41 : .52) : .92)+.10*g.urgent;
    let best=-Infinity, bm=0, bt=0, br=0, idleRisk=0;
    function tryPlan(a, gear, wait, extra, stop=F[N]) {
      a=wrap(a);
      const diff=wrap(a-m.angle), ad=Math.abs(diff), full=Math.floor(ad/TURN);
      const turn=clamp(diff/TURN,-1,1), move=wait>0?0:gear;
      const p=diff>=0?2:0, ax=g.arc[p], ay=g.arc[p+1];
      const ca=Math.cos(a), sa=Math.sin(a), speed=gear*(gear<0?62:92)*DT;
      let x=m.x, y=m.y, worst=0, soft=0, ghost=0, bump=0, mid=d0;
      g.tx[0]=x; g.ty[0]=y;
      for (let j=0; j<N; j++) {
        const end=F[j+1], to=Math.min(end,stop), from=Math.min(to,Math.max(wait,F[j]));
        const k=clamp(full,from,to);
        const dx=speed*(ax[k]-ax[from]+(to-k)*ca);
        const dy=speed*(ay[k]-ay[from]+(to-k)*sa);
        const ox=x, oy=y;
        push(g,x+dx,y+dy); x=g.x; y=g.y;
        bump+=Math.abs(x-ox-dx)+Math.abs(y-oy-dy);
        for (const e of g.close) {
          const ex=x-e.bx[j+1], ey=y-e.by[j+1], z=ex*ex+ey*ey;
          if (z<676 && z>1e-10) {
            const f=13/Math.sqrt(z)-.5;
            push(g,x+ex*f,y+ey*f); x=g.x; y=g.y; bump+=1;
          }
        }
        const mx=x-ox, my=y-oy, bs=g.danger[j];
        for (let h=0; h<bs.length; h+=7) {
          const f=bs[h+4], hlen=bs[h+5];
          const z=minSq(bs[h]-ox-f*mx,bs[h+1]-oy-f*my,
                        bs[h+2]-hlen*mx,bs[h+3]-hlen*my);
          if (z>=1156) continue;
          const d=Math.sqrt(z), weight=bs[h+6]/(1+.85*T[j]);
          const cost=weight*(.34*sq(34-d)+(d<17.7?850+21*(17.7-d):0));
          if (bs[h+6]===1) worst=Math.max(worst,cost);
          else ghost=Math.max(ghost,cost);
          soft+=cost;
        }
        g.tx[j+1]=x; g.ty[j+1]=y;
        if (end===30) mid=Math.sqrt(sq(x-g.wx)+sq(y-g.wy));
      }
      const dist=Math.sqrt(sq(x-g.wx)+sq(y-g.wy));
      if (!gear) idleRisk=worst;
      let val=extra+navW*(d0-.55*mid-.45*dist)-.24*bump-worst-ghost-.035*soft;
      if (has) {
        const err=Math.abs(wrap(a-g.lock));
        const near=Math.abs(wrap(m.angle+TURN*turn-g.lock));
        val+=(.45+g.quality)*(34/(1+6*err)+
          (m.cooldown<.18 && m.bullets<5 ? 13/(1+13*near) : 3/(1+near)));
      }
      if (m.bullets>=3 && duel && g.enemies[0].range<68)
        val-=.45*Math.max(0,58-Math.sqrt(sq(x-g.enemies[0].t.x)+sq(y-g.enemies[0].t.y)));
      if (move*g.prevMove<0) val-=1.4;
      if (turn*g.turn<-.15) val-=.7;
      if (val>best) {
        best=val; bm=move; bt=turn; br=worst;
        g.planX.set(g.tx); g.planY.set(g.ty);
      }
    }
    if (m.blocked>.69 && Math.abs(g.prevMove)>.3 && obs.frame>g.escape) {
      g.escape=obs.frame+13; g.gear=-Math.sign(g.prevMove);
      const here=cell(m.x,m.y), dx=cx(here)-m.x, dy=cy(here)-m.y;
      g.back=dx*dx+dy*dy>25 ? wrap(Math.atan2(dy,dx)+(g.gear<0?PI:0)) :
        wrap(m.angle+((m.id+here)%2?1:-1)*.85);
    }
    if (obs.frame<=g.escape) tryPlan(g.back,g.gear,0,24);
    if (has) {
      tryPlan(g.lock,0,0,0); tryPlan(g.lock,1,0,0); tryPlan(g.lock,-1,0,0);
    }
    for (const gear of [1,-1]) if (d0>2.5) {
      const a=wrap(nav+(gear<0?PI:0)), diff=Math.abs(wrap(a-m.angle));
      const wait=Math.max(0,Math.ceil((diff-.68)/TURN)-1);
      tryPlan(a,gear,wait,1.8,wait+Math.ceil(d0/((gear>0?92:62)*DT)));
    }
    tryPlan(m.angle,0,0,0);
    for (const da of [0,.54,-.54,1.22,-1.22,2.35,-2.35]) {
      tryPlan(m.angle+da,1,0,0); tryPlan(m.angle+da,-1,0,0);
    }
    if (idleRisk>20 || br>20) {
      for (const a of [has?g.lock:m.angle,m.angle+1.5,m.angle-1.5])
        for (const gear of [1,-1]) {
          tryPlan(a,gear,0,0,24);
          tryPlan(a,gear,8,0);
        }
    }
    g.prevMove=bm; g.turn=bt; g.dodging=idleRisk>25 && br<idleRisk-12;
  }

  registerAI({
    name: "MirrorMink",
    act(obs, mem) {
      const m=obs.me;
      if (!m || m.alive===false) return {move:0,turn:0,fire:false};
      const g=mem.mink || (mem.mink=setup(obs));
      forecast(g,m,obs.tanks || []);
      if (!g.enemies.length) return {move:0,turn:0,fire:false};
      navigate(g,obs); threats(g,obs); aim(g,obs); drive(g,obs);
      let fire=false;
      if (m.canFire && m.bullets<5) {
        const a=wrap(m.angle+g.turn*TURN);
        const q=shot(g,g.planX[1],g.planY[1],a,true);
        const threshold=(AMMO[m.bullets] || .19)-.04*g.urgent;
        const err=Number.isFinite(g.lock) ? Math.abs(wrap(a-g.lock)) : PI;
        const refining=!g.dodging && err>.008 && err<2*TURN &&
          err<Math.abs(wrap(m.angle-g.lock)) && q<.76*g.quality;
        fire=q>=threshold && !refining;
        if (fire) { g.lastShot=obs.frame; g.lastAngle=a; }
        if (!q && Number.isFinite(g.lock) && Math.abs(wrap(a-g.lock))<.02) {
          g.veto=a; g.vetoUntil=obs.frame+7;
        }
      }
      const cmd={move:g.prevMove,turn:g.turn,fire,dodging:g.dodging};
      if (Number.isFinite(g.lock)) cmd.aim=g.lock;
      return cmd;
    }
  });
})();
