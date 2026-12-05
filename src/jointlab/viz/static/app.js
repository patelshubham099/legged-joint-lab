/* Legged Joint Lab - in-browser live simulation (JavaScript port of the Python plant).
 * 2-link leg (hip + knee) on a fixed-hip treadmill stand. Each joint: BLDC motor ->
 * reducer with stiffness, backlash, Coulomb + load-dependent friction, current and
 * back-EMF limits. Penalty ground contact. RK4 integration, 1 kHz control (ZOH).
 */
(() => {
  "use strict";
  // ---------------- model parameters (mirror jointlab.robot.model.two_link_leg) -------
  const L1 = 0.22, L2 = 0.22, M1 = 0.9, M2 = 0.25, R1 = 0.08, R2 = 0.10;
  const I1 = 0.006, I2 = 0.0015, G = 9.81;
  const MOTORS = {
    "outrunner-60mm": { kt: 0.055, R: 0.30, J: 2.0e-5, V: 24, ipk: 30, mass: 0.22 },
    "outrunner-90mm": { kt: 0.090, R: 0.17, J: 6.5e-5, V: 24, ipk: 45, mass: 0.45 },
    "frameless-115mm": { kt: 0.140, R: 0.12, J: 1.6e-4, V: 48, ipk: 50, mass: 0.80 },
  };
  const K_TRANS = 4000, GROUND = { y: -0.33, k: 3e4, d: 300, mu: 0.8, ct: 400 };
  const DT_CTRL = 1e-3;

  // ---------------- UI ----------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const ui = {
    ctrl: $("ctrl"), motor: $("motor"), ratio: $("ratio"), k: $("k"), zeta: $("zeta"),
    bl: $("bl"), fr: $("fr"), per: $("per"), mass: $("mass"),
  };
  for (const name of Object.keys(MOTORS)) {
    const o = document.createElement("option");
    o.value = name; o.textContent = name; ui.motor.appendChild(o);
  }
  ui.motor.value = "outrunner-90mm";
  let task = "gait";
  document.querySelectorAll("#task-seg button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#task-seg button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active"); task = b.dataset.task; $("b-mode").textContent = task;
    integ = [0, 0];
  }));

  function params() {
    const m = MOTORS[ui.motor.value];
    const N = +ui.ratio.value;
    const stages = N <= 1 ? 0 : Math.ceil(Math.log(N) / Math.log(10) - 1e-9);
    const eta = Math.pow(0.975, stages);
    const Jr = N * N * m.J * 1.15;
    return {
      m, N, eta, Jr, K: +ui.k.value, zeta: +ui.zeta.value, bl: (+ui.bl.value * Math.PI) / 180,
      tc: +ui.fr.value, period: +ui.per.value, mass: +ui.mass.value,
      c: 2 * 0.05 * Math.sqrt(K_TRANS * Jr), ctrl: ui.ctrl.value,
    };
  }

  // ---------------- kinematics & dynamics ----------------------------------------------
  function fk(q) {
    const a = q[0], b = q[0] + q[1];
    const kx = L1 * Math.cos(a), ky = L1 * Math.sin(a);
    return { knee: [kx, ky], foot: [kx + L2 * Math.cos(b), ky + L2 * Math.sin(b)] };
  }
  function jac(q) {
    const s1 = Math.sin(q[0]), c1 = Math.cos(q[0]);
    const s12 = Math.sin(q[0] + q[1]), c12 = Math.cos(q[0] + q[1]);
    return [[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]];
  }
  function jdot(q, qd) {
    const w1 = qd[0], w12 = qd[0] + qd[1];
    const c1 = Math.cos(q[0]), s1 = Math.sin(q[0]);
    const c12 = Math.cos(q[0] + q[1]), s12 = Math.sin(q[0] + q[1]);
    return [[-L1 * c1 * w1 - L2 * c12 * w12, -L2 * c12 * w12],
            [-L1 * s1 * w1 - L2 * s12 * w12, -L2 * s12 * w12]];
  }
  function ik(x, y) {
    let r2 = x * x + y * y; const rmax = (L1 + L2) * 0.995, rmin = Math.abs(L1 - L2) + 0.02;
    let r = Math.sqrt(r2);
    if (r > rmax) { x *= rmax / r; y *= rmax / r; } else if (r < rmin) { x *= rmin / r; y *= rmin / r; }
    r2 = x * x + y * y;
    const c2 = Math.max(-1, Math.min(1, (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)));
    const s2 = Math.sqrt(1 - c2 * c2);
    const q2 = Math.atan2(s2, c2);
    const q1 = Math.atan2(y, x) - Math.atan2(L2 * s2, L1 + L2 * c2);
    return [q1, q2];
  }
  function massMatrix(q) {
    const c2 = Math.cos(q[1]);
    const m11 = I1 + M1 * R1 * R1 + I2 + M2 * (L1 * L1 + R2 * R2 + 2 * L1 * R2 * c2);
    const m12 = I2 + M2 * (R2 * R2 + L1 * R2 * c2);
    const m22 = I2 + M2 * R2 * R2;
    return [[m11, m12], [m12, m22]];
  }
  function gravity(q) {
    const c1 = Math.cos(q[0]), c12 = Math.cos(q[0] + q[1]);
    return [(M1 * R1 + M2 * L1) * G * c1 + M2 * R2 * G * c12, M2 * R2 * G * c12];
  }
  function bias(q, qd) {
    const h = M2 * L1 * R2 * Math.sin(q[1]);
    const g = gravity(q);
    return [-h * (2 * qd[0] * qd[1] + qd[1] * qd[1]) + g[0], h * qd[0] * qd[0] + g[1]];
  }
  const mv = (A, v) => [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]];
  const mtv = (A, v) => [A[0][0] * v[0] + A[1][0] * v[1], A[0][1] * v[0] + A[1][1] * v[1]];
  function solve2(A, b) {
    const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    return [(A[1][1] * b[0] - A[0][1] * b[1]) / det, (-A[1][0] * b[0] + A[0][0] * b[1]) / det];
  }

  // ---------------- gait (mirror jointlab.robot.trajectory.SteppingGait) ---------------
  function quintic(q0, q1, T, v0, v1, t) {
    const d = q1 - q0;
    const c3 = (20 * d - (8 * v1 + 12 * v0) * T) / (2 * T ** 3);
    const c4 = (-30 * d + (14 * v1 + 16 * v0) * T) / (2 * T ** 4);
    const c5 = (12 * d - 6 * (v1 + v0) * T) / (2 * T ** 5);
    return [q0 + v0 * t + c3 * t ** 3 + c4 * t ** 4 + c5 * t ** 5,
            v0 + 3 * c3 * t ** 2 + 4 * c4 * t ** 3 + 5 * c5 * t ** 4,
            6 * c3 * t + 12 * c4 * t ** 2 + 20 * c5 * t ** 3];
  }
  function gait(t, P) {
    const T = P.period, b = 0.5, Ls = 0.12, H = 0.06, gy = GROUND.y;
    const ph = (t % T) / T, vs = -Ls / (b * T);
    if (ph < b) {
      const s = ph / b;
      const Fpk = (Math.PI * P.mass * G) / (2 * b);
      return { p: [Ls / 2 - Ls * s, gy], v: [vs, 0], a: [0, 0], contact: true,
               F: [0, Fpk * Math.sin(Math.PI * s)], belt: vs };
    }
    const Tsw = (1 - b) * T, ts = (ph - b) * T, s = ts / Tsw;
    const [x, vx, ax] = quintic(-Ls / 2, Ls / 2, Tsw, vs, vs, ts);
    const bump = 64 * s ** 3 * (1 - s) ** 3;
    const db = (64 * (3 * s ** 2 * (1 - s) ** 3 - 3 * s ** 3 * (1 - s) ** 2)) / Tsw;
    const ddb = (64 * (6 * s * (1 - s) ** 3 - 18 * s ** 2 * (1 - s) ** 2 + 6 * s ** 3 * (1 - s))) / Tsw ** 2;
    return { p: [x, gy + H * bump], v: [vx, H * db], a: [ax, H * ddb], contact: false, F: [0, 0], belt: vs };
  }

  // ---------------- simulation state ------------------------------------------------
  let S, t, integ, target, pushUntil, paused, hist, EST;
  // Encoder (4096 cpr, quantised) + alpha-beta filter (steady-state Kalman form). Feeding the
  // raw link velocity of a compliant transmission straight into the D-term excites the
  // transmission resonance (non-collocated control); the filter is what keeps it quiet.
  const ENC = (2 * Math.PI) / 4096, AB_ALPHA = 0.5, AB_BETA = 0.12;
  function estimate() {
    for (let j = 0; j < 2; j++) {
      const z = Math.round(S.q[j] / ENC) * ENC;
      const xp = EST.q[j] + EST.qd[j] * DT_CTRL;
      const r = z - xp;
      EST.q[j] = xp + AB_ALPHA * r;
      EST.qd[j] = EST.qd[j] + (AB_BETA / DT_CTRL) * r;
    }
  }
  function reset() {
    const P = params();
    const r = gait(0, P);
    const q0 = ik(r.p[0], r.p[1]);
    S = { q: q0.slice(), qd: [0, 0], phi: q0.slice(), phid: [0, 0] };
    EST = { q: q0.slice(), qd: [0, 0] };
    t = 0; integ = [0, 0]; target = [0.05, -0.25]; pushUntil = -1; paused = false;
    hist = { t: [], err: [], tau0: [], tau1: [] };
    $("pause").textContent = "Pause";
  }

  function reference(P) {
    if (task === "gait") {
      const r = gait(t, P);
      const q = ik(r.p[0], r.p[1]);
      const J = jac(q);
      const qd = solve2(J, r.v);
      const jd = mv(jdot(q, qd), qd);
      const qdd = solve2(J, [r.a[0] - jd[0], r.a[1] - jd[1]]);
      return { x: r.p, xd: r.v, q, qd, qdd, F: r.contact ? r.F : null, belt: r.belt, contact: r.contact };
    }
    const q = ik(target[0], target[1]);
    return { x: fk(q).foot, xd: [0, 0], q, qd: [0, 0], qdd: [0, 0], F: null, belt: 0, contact: false };
  }

  function controller(P, ref) {
    const q = EST.q, qd = EST.qd, J = jac(q);
    let tau;
    const ff = ref.F ? mtv(J, [-ref.F[0], -ref.F[1]]) : [0, 0];
    if (P.ctrl === "impedance") {
      const x = fk(q).foot, v = mv(J, qd);
      const D = 2 * P.zeta * Math.sqrt(P.K * 0.8);
      const F = [P.K * (ref.x[0] - x[0]) + D * (ref.xd[0] - v[0]),
                 P.K * (ref.x[1] - x[1]) + D * (ref.xd[1] - v[1])];
      const g = gravity(q), jt = mtv(J, F);
      tau = [jt[0] + g[0] + ff[0], jt[1] + g[1] + ff[1]];
    } else if (P.ctrl === "ct") {
      const wn = Math.sqrt(P.K / 1.5), kp = wn * wn, kd = 2 * P.zeta * wn;
      const M = massMatrix(q); M[0][0] += P.Jr; M[1][1] += P.Jr;
      const a = [0, 1].map((j) => ref.qdd[j] + kd * (ref.qd[j] - qd[j]) + kp * (ref.q[j] - q[j]));
      const Ma = mv(M, a), h = bias(q, qd);
      tau = [Ma[0] + h[0] + ff[0], Ma[1] + h[1] + ff[1]];
    } else {
      const kp = P.K * 0.05, kd = 2 * P.zeta * Math.sqrt(kp * 0.03), ki = 20;
      const g = gravity(q);
      tau = [0, 1].map((j) => {
        const e = ref.q[j] - q[j];
        integ[j] = Math.max(-5, Math.min(5, integ[j] + ki * e * DT_CTRL));
        return kp * e + kd * (ref.qd[j] - qd[j]) + integ[j] + g[j] + ff[j];
      });
    }
    let sat = false;
    const cur = [0, 1].map((j) => {
      const i = tau[j] / (P.N * P.m.kt);
      const w = P.N * S.phid[j], emf = P.m.kt * w;
      const hi = Math.min(P.m.ipk, (P.m.V - emf) / P.m.R);
      const lo = Math.max(-P.m.ipk, (-P.m.V - emf) / P.m.R);
      const ic = Math.max(lo, Math.min(hi, i));
      if (Math.abs(ic - i) > 1e-6) sat = true;
      return ic;
    });
    return { tau, cur, sat };
  }

  function deadzone(x, w) { const h = w / 2; return x > h ? x - h : x < -h ? x + h : 0; }

  function deriv(st, cur, P, belt, push) {
    const tt = [0, 0], dphid = [0, 0];
    for (let j = 0; j < 2; j++) {
      const d = st.phi[j] - st.q[j];
      let tq = K_TRANS * deadzone(d, P.bl);
      if (Math.abs(d) > P.bl / 2) tq += P.c * (st.phid[j] - st.qd[j]);
      tt[j] = tq;
      const tcf = P.tc + (1 - P.eta) * Math.abs(tq);
      const fr = tcf * Math.tanh(st.phid[j] / 0.05) + 0.02 * st.phid[j];
      dphid[j] = (P.N * P.m.kt * cur[j] - tq - fr) / P.Jr;
    }
    const foot = fk(st.q).foot, J = jac(st.q), v = mv(J, st.qd);
    const Fc = [0, 0];
    const pen = GROUND.y - foot[1];
    if (pen > 0) {
      const fn = Math.max(0, GROUND.k * pen - GROUND.d * v[1]);
      let ft = -GROUND.ct * (v[0] - belt);
      ft = Math.max(-GROUND.mu * fn, Math.min(GROUND.mu * fn, ft));
      Fc[0] = ft; Fc[1] = fn;
    }
    const F = [Fc[0] + push[0], Fc[1] + push[1]];
    const h = bias(st.q, st.qd), jf = mtv(J, F);
    const rhs = [tt[0] - 0.02 * st.qd[0] - h[0] + jf[0], tt[1] - 0.02 * st.qd[1] - h[1] + jf[1]];
    const qdd = solve2(massMatrix(st.q), rhs);
    return { dq: st.qd, dqd: qdd, dphi: st.phid, dphid, tt, Fc };
  }
  const add = (st, k, h) => ({
    q: [st.q[0] + h * k.dq[0], st.q[1] + h * k.dq[1]],
    qd: [st.qd[0] + h * k.dqd[0], st.qd[1] + h * k.dqd[1]],
    phi: [st.phi[0] + h * k.dphi[0], st.phi[1] + h * k.dphi[1]],
    phid: [st.phid[0] + h * k.dphid[0], st.phid[1] + h * k.dphid[1]],
  });

  let last = { tt: [0, 0], Fc: [0, 0], sat: false, ref: null };
  function stepControl(P) {
    estimate();
    const ref = reference(P);
    const { cur, sat } = controller(P, ref);
    const push = t < pushUntil ? [30, 0] : [0, 0];
    const wmax = Math.sqrt(K_TRANS / P.Jr);
    const n = Math.max(2, Math.ceil(DT_CTRL / Math.min(2e-4, 1.0 / wmax)));
    const h = DT_CTRL / n;
    let k1;
    for (let s = 0; s < n; s++) {
      k1 = deriv(S, cur, P, ref.belt, push);
      const k2 = deriv(add(S, k1, h / 2), cur, P, ref.belt, push);
      const k3 = deriv(add(S, k2, h / 2), cur, P, ref.belt, push);
      const k4 = deriv(add(S, k3, h), cur, P, ref.belt, push);
      for (const key of ["q", "qd", "phi", "phid"]) {
        const dk = { q: "dq", qd: "dqd", phi: "dphi", phid: "dphid" }[key];
        for (let j = 0; j < 2; j++) {
          S[key][j] += (h / 6) * (k1[dk][j] + 2 * k2[dk][j] + 2 * k3[dk][j] + k4[dk][j]);
        }
      }
    }
    if (!S.q.every(Number.isFinite)) reset();
    t += DT_CTRL;
    const foot = fk(S.q).foot;
    const err = Math.hypot(foot[0] - ref.x[0], foot[1] - ref.x[1]) * 1000;
    last = { tt: k1.tt, Fc: k1.Fc, sat, ref, push };
    hist.t.push(t); hist.err.push(err); hist.tau0.push(k1.tt[0]); hist.tau1.push(k1.tt[1]);
    if (hist.t.length > 4000) for (const a of Object.values(hist)) a.shift();
  }

  // ---------------- rendering ------------------------------------------------------
  const cv = $("leg"), ctx = cv.getContext("2d");
  const SC = 900, OX = cv.width / 2, OY = 150;
  const px = (p) => [OX + p[0] * SC, OY - p[1] * SC];
  const world = (x, y) => [(x - OX) / SC, (OY - y) / SC];

  function drawJoint(p, label, P) {
    const [x, y] = px(p);
    ctx.fillStyle = "#0f172a"; ctx.beginPath(); ctx.arc(x, y, 16, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = "#60a5fa"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(x, y, 11, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillStyle = "#334155"; ctx.font = "11px system-ui"; ctx.fillText(`${label} ${P.N}:1`, x + 20, y - 8);
  }
  function arrow(p, F, color, scale) {
    const [x, y] = px(p); const x2 = x + F[0] * scale, y2 = y - F[1] * scale;
    if (Math.hypot(x2 - x, y2 - y) < 3) return;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x2, y2); ctx.stroke();
    const a = Math.atan2(y2 - y, x2 - x);
    ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 10 * Math.cos(a - 0.4), y2 - 10 * Math.sin(a - 0.4));
    ctx.lineTo(x2 - 10 * Math.cos(a + 0.4), y2 - 10 * Math.sin(a + 0.4)); ctx.fill();
  }
  function render(P) {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const gyp = px([0, GROUND.y])[1];
    ctx.fillStyle = "#cbd5e1"; ctx.fillRect(0, gyp, cv.width, cv.height - gyp);
    ctx.strokeStyle = "#475569"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(0, gyp); ctx.lineTo(cv.width, gyp); ctx.stroke();
    if (task === "gait") {  // moving treadmill marks
      const vs = -0.12 / (0.5 * P.period);
      const off = ((t * vs * SC) % 40 + 40) % 40;
      ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 2;
      for (let x = -40 + off; x < cv.width; x += 40) { ctx.beginPath(); ctx.moveTo(x, gyp + 6); ctx.lineTo(x + 16, gyp + 6); ctx.stroke(); }
      ctx.setLineDash([5, 5]); ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let k = 0; k <= 100; k++) { const r = gait((k / 100) * P.period, P); const [x, y] = px(r.p); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);
    } else {
      const [tx, ty] = px(target);
      ctx.fillStyle = "#f97316"; ctx.beginPath(); ctx.arc(tx, ty, 9, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
    }
    // stand
    ctx.fillStyle = "#1e293b"; ctx.fillRect(OX - 60, OY - 40, 120, 18);
    ctx.fillRect(OX - 8, OY - 30, 16, 30);
    const { knee, foot } = fk(S.q);
    ctx.lineCap = "round";
    ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 14;
    ctx.beginPath(); ctx.moveTo(...px([0, 0])); ctx.lineTo(...px(knee)); ctx.stroke();
    ctx.strokeStyle = "#3b82f6"; ctx.lineWidth = 10;
    ctx.beginPath(); ctx.moveTo(...px(knee)); ctx.lineTo(...px(foot)); ctx.stroke();
    drawJoint([0, 0], "hip", P); drawJoint(knee, "knee", P);
    ctx.fillStyle = "#0f172a"; ctx.beginPath(); ctx.arc(...px(foot), 7, 0, 2 * Math.PI); ctx.fill();
    arrow(foot, last.Fc, "#16a34a", 2.2);
    if (last.push && last.push[0]) arrow(foot, [-last.push[0], 0], "#dc2626", 2.2);
    $("b-sat").classList.toggle("hidden", !last.sat);
    $("b-contact").classList.toggle("hidden", !(last.Fc[1] > 0.5));
  }
  function scope(id, series, colors, lo, hi) {
    const c = $(id), g = c.getContext("2d"); const W = c.width, H = c.height;
    g.clearRect(0, 0, W, H); g.fillStyle = "#0f172a"; g.fillRect(0, 0, W, H);
    g.strokeStyle = "#1e293b"; g.lineWidth = 1;
    for (let k = 1; k < 4; k++) { g.beginPath(); g.moveTo(0, (k * H) / 4); g.lineTo(W, (k * H) / 4); g.stroke(); }
    const all = series.flat(); if (!all.length) return;
    let mn = lo ?? Math.min(...all), mx = hi ?? Math.max(...all);
    if (mx - mn < 1e-6) { mx += 1; mn -= 1; }
    const pad = (mx - mn) * 0.1; mn -= pad; mx += pad;
    series.forEach((s, i) => {
      g.strokeStyle = colors[i]; g.lineWidth = 1.5; g.beginPath();
      s.forEach((v, k) => { const x = (k / (s.length - 1)) * W, y = H - ((v - mn) / (mx - mn)) * H; k ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
    });
    g.fillStyle = "#94a3b8"; g.font = "10px system-ui";
    g.fillText(mx.toFixed(1), 4, 11); g.fillText(mn.toFixed(1), 4, H - 3);
    if (mn < 0 && mx > 0) { const y0 = H - ((0 - mn) / (mx - mn)) * H; g.strokeStyle = "#334155"; g.beginPath(); g.moveTo(0, y0); g.lineTo(W, y0); g.stroke(); }
  }
  function stats(P) {
    $("s-jr").textContent = `${(P.Jr * 1e4).toFixed(2)} kg·cm²`;
    $("s-tpk").textContent = `${(P.eta * P.N * P.m.kt * P.m.ipk).toFixed(1)} N·m`;
    $("s-wmax").textContent = `${(P.m.V / P.m.kt / P.N).toFixed(1)} rad/s`;
    const n = Math.min(hist.err.length, 2000);
    if (n > 10) {
      const e = hist.err.slice(-n); const rms = Math.sqrt(e.reduce((a, b) => a + b * b, 0) / n);
      $("s-err").textContent = `${rms.toFixed(1)} mm`;
    }
    $("v-ratio").textContent = `${P.N}:1`; $("v-k").textContent = P.K; $("v-zeta").textContent = P.zeta.toFixed(2);
    $("v-bl").textContent = (+ui.bl.value).toFixed(1); $("v-fr").textContent = P.tc.toFixed(2);
    $("v-per").textContent = P.period.toFixed(2); $("v-mass").textContent = P.mass.toFixed(2);
  }

  // ---------------- interaction ----------------------------------------------------
  let dragging = false;
  function pointer(e) {
    const r = cv.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * cv.width, y = ((e.clientY - r.top) / r.height) * cv.height;
    return world(x, y);
  }
  cv.addEventListener("pointerdown", (e) => {
    if (task !== "hold") {
      document.querySelector('#task-seg button[data-task="hold"]').click();
    }
    dragging = true; target = pointer(e); cv.setPointerCapture(e.pointerId);
  });
  cv.addEventListener("pointermove", (e) => { if (dragging) target = pointer(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  $("push").addEventListener("click", () => { pushUntil = t + 0.06; });
  $("pause").addEventListener("click", () => { paused = !paused; $("pause").textContent = paused ? "Resume" : "Pause"; });
  $("reset").addEventListener("click", reset);
  ui.motor.addEventListener("change", () => { integ = [0, 0]; });

  // ---------------- main loop ------------------------------------------------------
  reset();
  let prev = performance.now(), acc = 0;
  function frame(now) {
    const P = params();
    acc += Math.min(0.05, (now - prev) / 1000); prev = now;
    if (!paused) { while (acc >= DT_CTRL) { stepControl(P); acc -= DT_CTRL; } } else acc = 0;
    render(P);
    const N = 1500;
    scope("scope-err", [hist.err.slice(-N)], ["#fbbf24"], 0);
    scope("scope-tau", [hist.tau0.slice(-N), hist.tau1.slice(-N)], ["#60a5fa", "#f87171"]);
    stats(P);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  // test hook (used by the headless smoke test in CI-less local checks)
  window.__jointlab = { stepControl, params, reset, get hist() { return hist; }, get S() { return S; },
    setTask: (k) => { task = k; } };

  // ---------------- CI-generated data tables ----------------------------------------
  const fmt = (v) => (typeof v === "number" ? (Math.abs(v) < 1e-2 && v !== 0 ? v.toExponential(2) : +v.toFixed(3)) : v);
  function table(rows, cols, labels) {
    let h = "<table><thead><tr>" + cols.map((c, i) => `<th>${labels ? labels[i] : c}</th>`).join("") + "</tr></thead><tbody>";
    for (const r of rows) h += "<tr>" + cols.map((c) => `<td>${Array.isArray(r[c]) ? r[c].map(fmt).join(" / ") : fmt(r[c])}</td>`).join("") + "</tr>";
    return h + "</tbody></table>";
  }
  fetch("data.json").then((r) => r.json()).then((d) => {
    const cols = Object.keys(d.sizing[0]);
    $("sizing-table").innerHTML = table(d.sizing, cols);
    const rows = Object.entries(d.controllers).map(([k, v]) => ({ controller: k, ...v }));
    $("ctrl-table").innerHTML = "<h3>Closed-loop results (after 0.5 s, push included)</h3>" +
      table(rows, ["controller", "rms_tip_error_mm", "max_tip_error_mm", "peak_joint_torque_Nm", "peak_current_A", "max_winding_temp_C", "rms_velocity_estimation_error"],
        ["controller", "RMS tip error [mm]", "max tip error [mm]", "peak torque hip/knee [N·m]", "peak current [A]", "max winding T [°C]", "KF velocity RMS err [rad/s]"]);
    const knee = d.sizing[d.sizing.length - 1];
    if (knee && knee.target_ratio) { ui.ratio.value = Math.round(knee.target_ratio * 2) / 2; }
    if (knee && knee.motor && MOTORS[knee.motor]) ui.motor.value = knee.motor;
    reset();
  }).catch(() => { $("sizing-table").innerHTML = '<p class="muted">Run <code>jointlab build-site</code> to generate data.json.</p>'; });
})();
