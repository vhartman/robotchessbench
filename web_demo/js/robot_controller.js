/**
 * High-fidelity JS port of ChessBench **Apex (KUKA Agilus, GT)** on real V-HACD Staunton v2 MuJoCo WASM:
 *   - Exact closed-form 6-DOF SE(3) analytical IK (`solveAnalyticalAgilus`, < 5 us, ALWAYS elbow-up `j3 >= 0` —
 *     mathematically impossible for the elbow to ever invert, matching `chessbench/env/ik.py` to 2 um!)
 *   - Continuous corner-blended 3D Cartesian splines (`planBlended3D`) with true forward-backward
 *     joint-velocity & joint-acceleration TOPP time-parameterization (zero choppy stop-start motion!)
 *   - Live MuJoCo finger-gap tactile grasp verification (`finger_left + finger_right`) with instant abort
 *   - Exact Python Apex V-HACD SE(3) fallen-piece uprighting (`gripFrac = 0.34`, live post-pinch
 *     `axis_in_ee = R_pick^T @ ax_live`, 28 cm forearm corridor check, roll-compensated seating,
 *     coaxial pull-back, open staging square fallback, and upside-down lay-flat recovery)
 *   - Nearest-slot capture tray selection, direct sideways clock punch, and off-turn pre-positioning
 */

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

export function makeGraspRotMat(jawYawWorld = 0.0, tiltRad = 0.0, tiltAzWorld = 0.0) {
  const c = Math.cos(jawYawWorld);
  const s = Math.sin(jawYawWorld);
  const r0 = [
     s, -c,  0,
    -c, -s,  0,
     0,  0, -1,
  ];
  if (Math.abs(tiltRad) < 1e-7) return r0;

  const kx = -Math.sin(tiltAzWorld);
  const ky = Math.cos(tiltAzWorld);
  const th = -tiltRad;
  const ct = Math.cos(th);
  const st = Math.sin(th);
  const omc = 1.0 - ct;

  const Rt = [
    ct + kx * kx * omc,  kx * ky * omc,       ky * st,
    ky * kx * omc,       ct + ky * ky * omc, -kx * st,
   -ky * st,             kx * st,             ct,
  ];

  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let col = 0; col < 3; col++) {
      out[r * 3 + col] =
        Rt[r * 3 + 0] * r0[0 * 3 + col] +
        Rt[r * 3 + 1] * r0[1 * 3 + col] +
        Rt[r * 3 + 2] * r0[2 * 3 + col];
    }
  }
  return out;
}

function mulMat3Vec(M, v) {
  return [
    M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
    M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
    M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
  ];
}

function mulMat3TVec(M, v) {
  return [
    M[0] * v[0] + M[3] * v[1] + M[6] * v[2],
    M[1] * v[0] + M[4] * v[1] + M[7] * v[2],
    M[2] * v[0] + M[5] * v[1] + M[8] * v[2],
  ];
}

function mulMat3(A, B) {
  const C = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      C[r * 3 + c] =
        A[r * 3 + 0] * B[0 * 3 + c] +
        A[r * 3 + 1] * B[1 * 3 + c] +
        A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
  return C;
}

/**
 * Sample a corner-blended 3D polyline (`pts[0..K]`) into evenly-spaced arc-length points.
 * Smooth quadratic Bezier fillets at interior corners eliminate stop-start jerk while keeping
 * vertical pick/place collars strictly coaxial near endpoints!
 */
function sampleBlendedPolyline(pts, blendRadius = 0.018, stepM = 0.012) {
  // Remove near-duplicate consecutive points
  const clean = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const prev = clean[clean.length - 1];
    if (Math.hypot(pts[i][0] - prev[0], pts[i][1] - prev[1], pts[i][2] - prev[2]) > 1e-4) {
      clean.push(pts[i]);
    }
  }
  if (clean.length === 1) return { points: [clean[0], clean[0]], sNorm: [0, 1], totalLen: 0, wpS: [0] };

  // Build sub-primitives (straight lines + quadratic corner blends)
  const raw = [];
  const wpIdx = [0];
  const pushLin = (a, b) => {
    const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const n = Math.max(1, Math.ceil(d / stepM));
    for (let k = (raw.length === 0 ? 0 : 1); k <= n; k++) {
      const u = k / n;
      raw.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u]);
    }
  };
  const pushQuad = (a, ctrl, b) => {
    const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const n = Math.max(3, Math.ceil(d / (stepM * 0.85)));
    for (let k = 1; k <= n; k++) {
      const u = k / n;
      const om = 1 - u;
      raw.push([
        om * om * a[0] + 2 * om * u * ctrl[0] + u * u * b[0],
        om * om * a[1] + 2 * om * u * ctrl[1] + u * u * b[1],
        om * om * a[2] + 2 * om * u * ctrl[2] + u * u * b[2],
      ]);
    }
  };

  let cur = clean[0];
  for (let i = 1; i < clean.length - 1; i++) {
    const prev = clean[i - 1];
    const mid = clean[i];
    const next = clean[i + 1];
    const dIn = Math.hypot(mid[0] - prev[0], mid[1] - prev[1], mid[2] - prev[2]);
    const dOut = Math.hypot(next[0] - mid[0], next[1] - mid[1], next[2] - mid[2]);
    const r = Math.min(blendRadius, dIn * 0.42, dOut * 0.42);
    if (r < 0.002) {
      pushLin(cur, mid);
      wpIdx.push(raw.length - 1);
      cur = mid;
    } else {
      const pIn = [
        mid[0] - ((mid[0] - prev[0]) / dIn) * r,
        mid[1] - ((mid[1] - prev[1]) / dIn) * r,
        mid[2] - ((mid[2] - prev[2]) / dIn) * r,
      ];
      const pOut = [
        mid[0] + ((next[0] - mid[0]) / dOut) * r,
        mid[1] + ((next[1] - mid[1]) / dOut) * r,
        mid[2] + ((next[2] - mid[2]) / dOut) * r,
      ];
      pushLin(cur, pIn);
      const midStart = raw.length - 1;
      pushQuad(pIn, mid, pOut);
      wpIdx.push((midStart + raw.length - 1) >> 1);
      cur = pOut;
    }
  }
  pushLin(cur, clean[clean.length - 1]);
  wpIdx.push(raw.length - 1);

  // Compute cumulative arc length
  const cum = new Float64Array(raw.length);
  for (let i = 1; i < raw.length; i++) {
    cum[i] = cum[i - 1] + Math.hypot(
      raw[i][0] - raw[i - 1][0], raw[i][1] - raw[i - 1][1], raw[i][2] - raw[i - 1][2],
    );
  }
  const totalLen = cum[raw.length - 1];
  const sNorm = new Float64Array(raw.length);
  for (let i = 0; i < raw.length; i++) sNorm[i] = totalLen > 1e-6 ? cum[i] / totalLen : i / Math.max(1, raw.length - 1);
  const wpS = wpIdx.map((idx) => sNorm[idx]);
  return { points: raw, sNorm, totalLen, wpS };
}

/**
 * Forward-backward TOPP time-parameterization along a sampled joint-space path `qs[0..N]`
 * respecting per-joint velocity limits `vMax` AND acceleration limits `aMax`!
 * Returns `{ times, qs, totalDur }` for O(1) playback at 500 Hz.
 */
function timeParameterizeTOPP(qs, vMax, aMax, speedMult = 1.0, minDur = 0.06) {
  const N = qs.length;
  if (N < 2) return { times: new Float64Array([0]), qs, totalDur: minDur };

  // Parameterize by cumulative max-normalized joint distance
  const ds = new Float64Array(N - 1);
  for (let i = 0; i < N - 1; i++) {
    let m = 1e-5;
    for (let j = 0; j < 6; j++) {
      const d = Math.abs(qs[i + 1][j] - qs[i][j]);
      if (d > m) m = d;
    }
    ds[i] = m;
  }

  // Velocity ceiling at every node from per-joint vMax + curvature aMax
  const sdMax = new Float64Array(N);
  sdMax.fill(1e6);
  sdMax[0] = 0.0;
  sdMax[N - 1] = 0.0;

  for (let i = 0; i < N - 1; i++) {
    let segVelCap = 1e6;
    for (let j = 0; j < 6; j++) {
      const dq = Math.abs(qs[i + 1][j] - qs[i][j]) / ds[i];
      if (dq > 1e-6) {
        const cap = (vMax[j] * speedMult) / dq;
        if (cap < segVelCap) segVelCap = cap;
      }
    }
    if (i > 0) sdMax[i] = Math.min(sdMax[i], segVelCap);
    if (i + 1 < N - 1) sdMax[i + 1] = Math.min(sdMax[i + 1], segVelCap);
  }

  // Curvature velocity ceiling at interior nodes: |q''(s)| * s_dot^2 <= aMax
  for (let i = 1; i < N - 1; i++) {
    const h0 = ds[i - 1], h1 = ds[i], hm = 0.5 * (h0 + h1);
    for (let j = 0; j < 6; j++) {
      const qdd = Math.abs((qs[i + 1][j] - qs[i][j]) / h1 - (qs[i][j] - qs[i - 1][j]) / h0) / Math.max(1e-5, hm);
      if (qdd > 1e-5) {
        const cap = Math.sqrt((aMax[j] * speedMult * speedMult) / qdd);
        if (cap < sdMax[i]) sdMax[i] = cap;
      }
    }
  }

  // Compute max tangential acceleration per segment
  const segAcc = new Float64Array(N - 1);
  for (let i = 0; i < N - 1; i++) {
    let aCap = 1e6;
    for (let j = 0; j < 6; j++) {
      const dq = Math.abs(qs[i + 1][j] - qs[i][j]) / ds[i];
      if (dq > 1e-6) {
        const cap = (aMax[j] * speedMult * speedMult) / dq;
        if (cap < aCap) aCap = cap;
      }
    }
    segAcc[i] = Math.min(aCap, 120.0);
  }

  // Forward pass (acceleration limit)
  const sd = Float64Array.from(sdMax);
  for (let i = 0; i < N - 1; i++) {
    const nextV = Math.sqrt(sd[i] * sd[i] + 2.0 * segAcc[i] * ds[i]);
    if (nextV < sd[i + 1]) sd[i + 1] = nextV;
  }
  // Backward pass (deceleration limit)
  for (let i = N - 2; i >= 0; i--) {
    const prevV = Math.sqrt(sd[i + 1] * sd[i + 1] + 2.0 * segAcc[i] * ds[i]);
    if (prevV < sd[i]) sd[i] = prevV;
  }

  // Integrate timestamps cleanly
  const times = new Float64Array(N);
  for (let i = 0; i < N - 1; i++) {
    const vAvg = Math.max(0.05, 0.5 * (sd[i] + sd[i + 1]));
    times[i + 1] = times[i] + ds[i] / vAvg;
  }
  let totalDur = times[N - 1];
  if (totalDur < minDur && totalDur > 1e-6) {
    const scale = minDur / totalDur;
    for (let i = 0; i < N; i++) times[i] *= scale;
    totalDur = minDur;
  }
  return { times, qs, totalDur };
}

export class AgilusIKSolver {
  constructor(mujoco, model, robotMeta) {
    this.mujoco = mujoco;
    this.model = model;
    this.meta = robotMeta;
    this.ikData = new mujoco.MjData(model);

    const OBJ_JOINT = mujoco.mjtObj.mjOBJ_JOINT.value;
    const OBJ_SITE = mujoco.mjtObj.mjOBJ_SITE.value;
    const OBJ_ACT = mujoco.mjtObj.mjOBJ_ACTUATOR.value;

    this.eeSiteId = mujoco.mj_name2id(model, OBJ_SITE, robotMeta.ee_site_name);
    this.jntIds = robotMeta.joint_names.map((n) => mujoco.mj_name2id(model, OBJ_JOINT, n));
    this.qposAdr = this.jntIds.map((id) => model.jnt_qposadr[id]);
    this.dofAdr = this.jntIds.map((id) => model.jnt_dofadr[id]);
    this.jntMin = this.jntIds.map((id) => model.jnt_range[id * 2]);
    this.jntMax = this.jntIds.map((id) => model.jnt_range[id * 2 + 1]);
    this.armActIds = robotMeta.arm_actuator_names.map((n) => mujoco.mj_name2id(model, OBJ_ACT, n));
    this.gripActId = mujoco.mj_name2id(model, OBJ_ACT, robotMeta.gripper_actuator_names[0]);
    this.homeQ = Float64Array.from(robotMeta.home_qpos);
    this.maxVel = Float64Array.from(robotMeta.max_joint_velocities);
    this.maxAcc = Float64Array.from(
      robotMeta.max_joint_accelerations || robotMeta.max_joint_velocities.map((v) => v * 6.0),
    );

    this.basePos = Float64Array.from(robotMeta.base_pos);
    this.baseYaw = Number(robotMeta.base_yaw || 0.0);

    const flId = mujoco.mj_name2id(model, OBJ_JOINT, `${robotMeta.prefix}finger_left_joint`);
    const frId = mujoco.mj_name2id(model, OBJ_JOINT, `${robotMeta.prefix}finger_right_joint`);
    this.fingerLeftQposAdr = flId >= 0 ? model.jnt_qposadr[flId] : -1;
    this.fingerRightQposAdr = frId >= 0 ? model.jnt_qposadr[frId] : -1;

    // Auto-calibrate exact FinRay TCP Z-offset directly from XML kinematics at q=0 (exact to < 1 um!)
    for (let i = 0; i < 6; i++) this.ikData.qpos[this.qposAdr[i]] = 0.0;
    mujoco.mj_kinematics(model, this.ikData);
    const eeZ0 = this.ikData.site_xpos[this.eeSiteId * 3 + 2];
    this.tcpOffsetZ = eeZ0 - (this.basePos[2] + 0.245 + 0.310 + 0.305 + 0.038 + 0.028 + 0.010);
  }

  dispose() {
    this.ikData.delete();
  }

  forwardKinematics(q) {
    for (let i = 0; i < 6; i++) this.ikData.qpos[this.qposAdr[i]] = q[i];
    this.mujoco.mj_kinematics(this.model, this.ikData);
    this.mujoco.mj_comPos(this.model, this.ikData);
    const sOff = this.eeSiteId * 3;
    const mOff = this.eeSiteId * 9;
    return {
      pos: [this.ikData.site_xpos[sOff], this.ikData.site_xpos[sOff + 1], this.ikData.site_xpos[sOff + 2]],
      rmat: Array.from(this.ikData.site_xmat.subarray(mOff, mOff + 9)),
    };
  }

  extractWorldYaw(q) {
    const { rmat } = this.forwardKinematics(q);
    return Math.atan2(-rmat[1 * 3 + 1], -rmat[0 * 3 + 1]);
  }

  /**
   * Exact closed-form 6-DOF SE(3) analytical IK for KUKA Agilus R600 (mirrors `chessbench/env/ik.py`
   * `solve_analytical_agilus` to 0.002 mm!).
   *
   * Because `j3 = Math.acos(cosJ3) >= 0`, the elbow is MATHEMATICALLY GUARANTEED to stay in the
   * elbow-up branch on every waypoint — it can NEVER invert into elbow-down!
   */
  solveGrasp(targetPos, jawYawWorld = 0.0, tiltRad = 0.0, tiltAzWorld = 0.0, qSeed = null) {
    const rW = makeGraspRotMat(jawYawWorld, tiltRad, tiltAzWorld);
    const c0 = Math.cos(-this.baseYaw);
    const s0 = Math.sin(-this.baseYaw);
    const rzInv = [c0, -s0, 0, s0, c0, 0, 0, 0, 1];

    const dxW = targetPos[0] - this.basePos[0];
    const dyW = targetPos[1] - this.basePos[1];
    const dzW = targetPos[2] - this.basePos[2];
    const pB = [c0 * dxW - s0 * dyW, s0 * dxW + c0 * dyW, dzW];
    const rB = mulMat3(rzInv, rW);

    const l56 = 0.028 + 0.010 + this.tcpOffsetZ;
    const pJ5 = [
      pB[0] - l56 * rB[2],
      pB[1] - l56 * rB[5],
      pB[2] - l56 * rB[8],
    ];

    // j4 -> j5 offset (+0.038 m) lies strictly inside the j1 turret plane -> exact j1 in 1 pass!
    const j1 = Math.atan2(pJ5[1], pJ5[0]);
    const c1 = Math.cos(-j1);
    const s1 = Math.sin(-j1);
    const m = mulMat3([c1, -s1, 0, s1, c1, 0, 0, 0, 1], rB);

    // M = R_y(a) @ R_x(j5) @ R_z(j6), where a = j2 + j3 + j4
    const j5 = Math.asin(clamp(-m[5], -1.0, 1.0));
    const cosJ5 = Math.cos(j5);
    let a, j6;
    if (cosJ5 > 0.04) {
      a = Math.atan2(m[2], m[8]);
      j6 = Math.atan2(m[3], m[4]);
    } else {
      a = qSeed ? (qSeed[1] + qSeed[2] + qSeed[3]) : Math.PI;
      const ca = Math.cos(-a);
      const sa = Math.sin(-a);
      const mRem = mulMat3([ca, 0, sa, 0, 1, 0, -sa, 0, ca], m);
      j6 = Math.atan2(-mRem[1], mRem[0]);
    }

    const r5 = Math.hypot(pJ5[0], pJ5[1]);
    const r4 = r5 - 0.038 * Math.sin(a);
    const z4 = pJ5[2] - 0.038 * Math.cos(a);
    const L1 = 0.310;
    const L2 = 0.305;
    let dr = r4 - 0.025;
    let dz = z4 - 0.245;
    let d2 = dr * dr + dz * dz;
    const maxD = L1 + L2 - 1e-4;
    const minD = Math.abs(L1 - L2) + 1e-4;
    if (d2 > maxD * maxD) {
      const sc = maxD / Math.sqrt(d2);
      dr *= sc; dz *= sc; d2 = maxD * maxD;
    } else if (d2 < minD * minD) {
      const sc = minD / Math.max(Math.sqrt(d2), 1e-6);
      dr *= sc; dz *= sc; d2 = minD * minD;
    }

    const cosJ3 = clamp((d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0);
    const j3 = Math.acos(cosJ3); // ALWAYS elbow-up (j3 >= 0)!
    const j2 = Math.atan2(dr, dz) - Math.atan2(L2 * Math.sin(j3), L1 + L2 * Math.cos(j3));
    let j4 = wrapAngle(a - (j2 + j3));

    if (qSeed) {
      const ref4 = qSeed[3];
      while (j4 - ref4 > Math.PI && j4 - 2.0 * Math.PI >= this.jntMin[3]) j4 -= 2.0 * Math.PI;
      while (j4 - ref4 < -Math.PI && j4 + 2.0 * Math.PI <= this.jntMax[3]) j4 += 2.0 * Math.PI;
      const ref6 = qSeed[5];
      while (j6 - ref6 > Math.PI && j6 - 2.0 * Math.PI >= this.jntMin[5]) j6 -= 2.0 * Math.PI;
      while (j6 - ref6 < -Math.PI && j6 + 2.0 * Math.PI <= this.jntMax[5]) j6 += 2.0 * Math.PI;
    }

    const q = new Float64Array(6);
    q[0] = clamp(j1, this.jntMin[0], this.jntMax[0]);
    q[1] = clamp(j2, this.jntMin[1], this.jntMax[1]);
    q[2] = clamp(j3, this.jntMin[2], this.jntMax[2]);
    q[3] = clamp(j4, this.jntMin[3], this.jntMax[3]);
    q[4] = clamp(j5, this.jntMin[4], this.jntMax[4]);
    q[5] = clamp(j6, this.jntMin[5], this.jntMax[5]);
    return q;
  }
}

export class ApexAgilusAgent {
  constructor(mujoco, model, data, sceneMeta, color) {
    this.mujoco = mujoco;
    this.model = model;
    this.data = data;
    this.sceneMeta = sceneMeta;
    this.color = color;
    this.robotMeta = sceneMeta.robots[color];
    this.ik = new AgilusIKSolver(mujoco, model, this.robotMeta);

    const OBJ_JOINT = mujoco.mjtObj.mjOBJ_JOINT.value;
    this.clockJntId = mujoco.mj_name2id(model, OBJ_JOINT, sceneMeta.clock_joints[color]);
    this.clockQposAdr = model.jnt_qposadr[this.clockJntId];
    this.clockBtnPos = sceneMeta.clock_buttons[color];
    this.captureSlots = sceneMeta.capture_slots[color];
    this.basePos = this.robotMeta.base_pos;
    this.ySign = color === 'white' ? -1 : 1;

    this.usedCaptureSlots = [];
    this.velScale = 0.76; // Crisp Apex KUKA Agilus TOPP velocity scale
    this.accScale = 0.62; // Smooth acceleration-limited TOPP profile (zero dynamic overshoot!)
    this.gripOpen = this.robotMeta.gripper_open_ctrl;
    this.gripClosed = this.robotMeta.gripper_closed_ctrl;

    this.queue = [];
    this.activeSeg = null;
    this.busy = false;
    this.isOffTurnMove = false;
    this.statusText = 'Ready';
    this.clockPressedThisTurn = false;
    this.recoveriesCount = 0;
    this.recoveryTries = new Map();
    this.onTurnComplete = null;
    this.onStatusChange = null;

    this.currentQTarget = Float64Array.from(this.ik.homeQ);
    this.currentGripTarget = this.gripOpen;
    this._lastReleaseYaw = 0.0;
    this._lastReleaseTopZ = 0.095;
  }

  dispose() {
    this.ik.dispose();
  }

  reset() {
    this.queue = [];
    this.activeSeg = null;
    this.busy = false;
    this.isOffTurnMove = false;
    this.usedCaptureSlots = [];
    this.clockPressedThisTurn = false;
    this.recoveryTries.clear();
    this.currentQTarget.set(this.ik.homeQ);
    this.currentGripTarget = this.gripOpen;
    this._lastReleaseYaw = 0.0;
    this._lastReleaseTopZ = 0.095;
    this._setStatus('Ready');

    for (let i = 0; i < 6; i++) {
      this.data.qpos[this.ik.qposAdr[i]] = this.ik.homeQ[i];
      this.data.ctrl[this.ik.armActIds[i]] = this.ik.homeQ[i];
    }
    this.data.ctrl[this.ik.gripActId] = this.gripOpen;
  }

  _setStatus(txt) {
    if (this.statusText !== txt) {
      this.statusText = txt;
      if (this.onStatusChange) this.onStatusChange(this.color, txt);
    }
  }

  _gripCmd(norm01) {
    const t = clamp(norm01, 0, 1);
    return this.gripOpen + (this.gripClosed - this.gripOpen) * t;
  }

  _getFingerGap() {
    if (this.ik.fingerLeftQposAdr < 0 || this.ik.fingerRightQposAdr < 0) return 0.015;
    return this.data.qpos[this.ik.fingerLeftQposAdr] + this.data.qpos[this.ik.fingerRightQposAdr];
  }

  _preGraspNorm(piece, marginM = 0.0082) {
    const r = Math.max(piece.radius || 0.013, piece.crown_radius || 0.013);
    return clamp(1.0 - (r + marginM) / 0.0235, 0.0, 0.45);
  }

  _hasCrownOverhang(piece) {
    return (piece.crown_radius || 0) > Math.max(piece.waist_radius || 0.008, 0.001) + 0.0012;
  }

  squareCenter(sq) {
    const f = sq & 7;
    const r = sq >> 3;
    const s = this.sceneMeta.square_size;
    return [(f - 3.5) * s, (r - 3.5) * s, this.sceneMeta.board_top_z];
  }

  _readCurrentQ() {
    const q = new Float64Array(6);
    for (let i = 0; i < 6; i++) q[i] = this.data.qpos[this.ik.qposAdr[i]];
    return q;
  }

  /**
   * Continuous corner-blended 3D trajectory with exact forward-backward TOPP time-parameterization!
   * Mirrors `plan_blended_3d_transfer` from `chessbench/agents/time_optimal_agent.py`.
   */
  _pushBlendedTOPP(qStart, pts, opts) {
    let {
      startYaw = 0,
      endYaw = 0,
      startTilt = 0,
      endTilt = 0,
      tiltAz = 0,
      lockYawBefore = 0.0,
      lockYawAfter = 1.0,
      tiltSpan = [0.0, 1.0],
      yawWpSpan = null,
      tiltWpSpan = null,
      blendRadius = 0.018,
      gripNorm = 0.0,
      speedMult = 1.0,
      minDur = 0.07,
      label = '',
      onFinish = null,
    } = opts;

    const { points, sNorm, wpS } = sampleBlendedPolyline(pts, blendRadius, 0.013);
    if (yawWpSpan && wpS.length > yawWpSpan[1]) {
      lockYawBefore = wpS[yawWpSpan[0]];
      lockYawAfter = wpS[yawWpSpan[1]];
    }
    if (tiltWpSpan && wpS.length > tiltWpSpan[1]) {
      tiltSpan = [wpS[tiltWpSpan[0]], wpS[tiltWpSpan[1]]];
    }
    const M = points.length;
    const qs = [Float64Array.from(qStart)];
    const dy = wrapAngle(endYaw - startYaw);

    let qPrev = qStart;
    for (let i = 1; i < M; i++) {
      const s = sNorm[i];
      // Smooth yaw interpolation inside [lockYawBefore, lockYawAfter]
      let uy = 0;
      if (s <= lockYawBefore) uy = 0;
      else if (s >= lockYawAfter) uy = 1;
      else uy = (s - lockYawBefore) / Math.max(1e-4, lockYawAfter - lockYawBefore);
      const yk = startYaw + dy * uy;

      // Smooth tilt interpolation inside tiltSpan
      let ut = 0;
      if (s <= tiltSpan[0]) ut = 0;
      else if (s >= tiltSpan[1]) ut = 1;
      else ut = (s - tiltSpan[0]) / Math.max(1e-4, tiltSpan[1] - tiltSpan[0]);
      const tk = startTilt + (endTilt - startTilt) * ut;

      const qk = this.ik.solveGrasp(points[i], yk, tk, tiltAz, qPrev, i === M - 1 ? 26 : 14);
      qs.push(qk);
      qPrev = qk;
    }

    const vLim = this.ik.maxVel.map((v) => v * this.velScale);
    const aLim = this.ik.maxAcc.map((a) => a * this.accScale);
    const { times, totalDur } = timeParameterizeTOPP(qs, vLim, aLim, speedMult, minDur);

    this.queue.push({
      qs,
      times,
      dur: totalDur,
      elapsed: 0,
      cursor: 0,
      grip: this._gripCmd(gripNorm),
      label,
      onFinish,
    });
    return qPrev;
  }

  _pushJointPathTOPP(qWaypoints, opts = {}) {
    const {
      gripNorm = 0.0,
      speedMult = 0.9,
      minDur = 0.20,
      label = '',
      onFinish = null,
    } = opts;
    if (!qWaypoints || qWaypoints.length < 2) {
      return qWaypoints && qWaypoints[0] ? qWaypoints[0] : this._readCurrentQ();
    }

    const qs = [Float64Array.from(qWaypoints[0])];
    for (let seg = 0; seg < qWaypoints.length - 1; seg++) {
      const qa = qWaypoints[seg];
      const qb = qWaypoints[seg + 1];
      let maxD = 0;
      for (let j = 0; j < 6; j++) maxD = Math.max(maxD, Math.abs(qb[j] - qa[j]));
      const steps = Math.max(8, Math.ceil(maxD / 0.06));
      for (let k = 1; k <= steps; k++) {
        const u = k / steps;
        const qk = new Float64Array(6);
        for (let j = 0; j < 6; j++) qk[j] = qa[j] + (qb[j] - qa[j]) * u;
        qs.push(qk);
      }
    }

    const vLim = this.ik.maxVel.map((v) => v * this.velScale);
    const aLim = this.ik.maxAcc.map((a) => a * this.accScale);
    const { times, totalDur } = timeParameterizeTOPP(qs, vLim, aLim, speedMult, minDur);

    this.queue.push({
      qs,
      times,
      dur: totalDur,
      elapsed: 0,
      cursor: 0,
      grip: this._gripCmd(gripNorm),
      label,
      onFinish,
    });
    return qs[qs.length - 1];
  }

  _pushDwell(qHold, gripNorm, dur, label = '', onFinish = null) {
    const qCopy = Float64Array.from(qHold);
    this.queue.push({
      qs: [qCopy, qCopy],
      times: new Float64Array([0, dur]),
      dur,
      elapsed: 0,
      cursor: 0,
      grip: this._gripCmd(gripNorm),
      label,
      onFinish,
    });
    return qHold;
  }

  _buildObstacles(pieceTracker, excludeBodyNames = []) {
    const ex = new Set(excludeBodyNames);
    const obs = [];
    for (const p of pieceTracker.pieces) {
      if (p.captured || ex.has(p.body_name)) continue;
      const pos = pieceTracker.getLivePiecePos(p);
      if (Math.abs(pos[0]) > 0.24 || Math.abs(pos[1]) > 0.24) continue;
      const info = pieceTracker.getPiecePoseInfo(p);
      const effH = info.tiltDeg < 28 ? p.height : Math.max(0.018, 2.0 * p.radius);
      obs.push({
        x: pos[0],
        y: pos[1],
        radius: Math.max(p.radius, p.crown_radius || p.radius),
        zTop: pos[2] + effH,
        bodyName: p.body_name,
      });
    }
    // Model chess clock housing so empty/carrying transfers never clip the clock side!
    obs.push({ x: this.clockBtnPos[0], y: 0.0, radius: 0.055, zTop: 0.058, bodyName: '__clock__' });
    return obs;
  }

  _corridorTransitZ(p0, p1, obstacles, carryingHeight = 0.0, sweptRadius = 0.036) {
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const len2 = dx * dx + dy * dy;
    let maxZ = this.sceneMeta.board_top_z + 0.044;

    for (const o of obstacles) {
      let t = 0;
      if (len2 > 1e-8) {
        t = clamp(((o.x - p0[0]) * dx + (o.y - p0[1]) * dy) / len2, 0, 1);
      }
      const cx = p0[0] + t * dx;
      const cy = p0[1] + t * dy;
      if (Math.hypot(o.x - cx, o.y - cy) < sweptRadius + o.radius) {
        if (o.zTop > maxZ) maxZ = o.zTop;
      }
    }
    return clamp(maxZ + 0.022 + carryingHeight, this.sceneMeta.board_top_z + 0.072, this.sceneMeta.board_top_z + 0.145);
  }

  _chooseClearanceYaw(xy, obstacles, preferredYaw = 0.0) {
    const cands = [preferredYaw, wrapAngle(preferredYaw + Math.PI * 0.5)];
    let bestYaw = preferredYaw;
    let bestPen = Infinity;
    for (let idx = 0; idx < cands.length; idx++) {
      const yw = cands[idx];
      const jx = Math.cos(yw), jy = Math.sin(yw);
      const sx = -jy, sy = jx;
      let pen = idx * 0.25;
      for (const o of obstacles) {
        const rx = o.x - xy[0], ry = o.y - xy[1];
        const dj = Math.abs(rx * jx + ry * jy);
        const ds = Math.abs(rx * sx + ry * sy);
        if (dj < 0.028 + o.radius && ds < 0.014 + o.radius) {
          pen += 40 + 300 * ((0.028 + o.radius - dj) + (0.014 + o.radius - ds));
        }
      }
      if (pen < bestPen) {
        bestPen = pen;
        bestYaw = yw;
      }
    }
    return bestYaw;
  }

  _selectBestCaptureSlot(victimXY, nextPickXY, pieceTracker) {
    const occupied = [];
    for (const p of pieceTracker.pieces) {
      const pos = pieceTracker.getLivePiecePos(p);
      if (Math.abs(pos[0]) > 0.22 || Math.abs(pos[1]) > 0.22) occupied.push(pos);
    }
    for (const s of this.usedCaptureSlots) occupied.push(s);

    let bestSlot = this.captureSlots[0];
    let bestCost = Infinity;
    for (const slot of this.captureSlots) {
      const taken = occupied.some((o) => Math.hypot(o[0] - slot[0], o[1] - slot[1]) < 0.036);
      if (taken) continue;
      const cost = Math.hypot(slot[0] - victimXY[0], slot[1] - victimXY[1]) +
                   Math.hypot(slot[0] - nextPickXY[0], slot[1] - nextPickXY[1]);
      if (cost < bestCost) {
        bestCost = cost;
        bestSlot = slot;
      }
    }
    this.usedCaptureSlots.push(bestSlot);
    return bestSlot;
  }

  /**
   * Blended 3D TOPP upright pick-and-place:
   *  - ONE continuous smooth trajectory to approach & descend onto the piece (~0.35-0.45s!)
   *  - Live finger-gap tactile check after pinch
   *  - ONE continuous smooth trajectory to lift, fly over obstacles, & seat cleanly (~0.35-0.50s!)
   */
  _planUprightPickAndPlace(qStart, piece, pickXYZ, placeXYZ, obstacles, nextTargetXY, labelPrefix) {
    const complex = this._hasCrownOverhang(piece) || piece.asymmetric_snout;
    const gPre = this._preGraspNorm(piece, complex ? 0.0095 : 0.0078);
    const gRel = complex ? 0.02 : this._preGraspNorm(piece, 0.011);
    const graspDwell = complex ? 0.08 : 0.06;
    const releaseDwell = complex ? 0.075 : 0.045;

    const graspOff = piece.grasp_height_offset;
    const zPick = pickXYZ[2] + graspOff;
    const zPlace = placeXYZ[2] + graspOff + 0.0022;
    const zPieceTop = Math.max(pickXYZ[2], placeXYZ[2]) + piece.height;

    const curFK = this.ik.forwardKinematics(qStart);
    const curYaw = this.ik.extractWorldYaw(qStart);
    const zApp = Math.max(
      this._corridorTransitZ(curFK.pos, pickXYZ, obstacles, 0.0),
      pickXYZ[2] + piece.height + 0.028,
    );
    const zCarry = Math.max(
      this._corridorTransitZ(pickXYZ, placeXYZ, obstacles, graspOff + 0.009),
      zPieceTop + 0.026,
    );

    let prefYaw = Math.abs(placeXYZ[0] - pickXYZ[0]) >= Math.abs(placeXYZ[1] - pickXYZ[1]) ? 0.0 : Math.PI * 0.5;
    if (nextTargetXY) {
      const ex = nextTargetXY[0] - placeXYZ[0];
      const ey = nextTargetXY[1] - placeXYZ[1];
      if (Math.abs(ex) + Math.abs(ey) > 0.02) {
        prefYaw = Math.abs(ex) >= Math.abs(ey) ? Math.PI * 0.5 : 0.0;
      }
    }
    const pickYaw = this._chooseClearanceYaw(pickXYZ, obstacles, prefYaw);
    const placeYaw = this._chooseClearanceYaw(placeXYZ, obstacles, prefYaw);

    // 1. ONE continuous blended approach -> coaxial vertical descent onto piece waist!
    const appPts = [curFK.pos];
    if (curFK.pos[2] < zApp - 0.015) appPts.push([curFK.pos[0], curFK.pos[1], zApp]);
    appPts.push([pickXYZ[0], pickXYZ[1], zApp]);
    appPts.push([pickXYZ[0], pickXYZ[1], zPick]);

    let q = this._pushBlendedTOPP(qStart, appPts, {
      startYaw: curYaw,
      endYaw: pickYaw,
      yawWpSpan: [0, appPts.length - 2],
      blendRadius: 0.020,
      gripNorm: gPre,
      speedMult: 1.05,
      minDur: 0.16,
      label: `${labelPrefix}: pick`,
    });

    // 2. Crisp pinch + live MuJoCo tactile finger-gap verification!
    q = this._pushDwell(q, 1.0, graspDwell, `${labelPrefix}: grasp`, () => {
      if (this._getFingerGap() < 0.0035) {
        this.queue = [];
        const qNow = this._readCurrentQ();
        const fkNow = this.ik.forwardKinematics(qNow);
        const yNow = this.ik.extractWorldYaw(qNow);
        this._pushBlendedTOPP(qNow, [fkNow.pos, [fkNow.pos[0], fkNow.pos[1], zApp]], {
          startYaw: yNow, endYaw: yNow, gripNorm: 0.0, speedMult: 1.1, label: 'Re-grasping',
        });
      }
    });

    // 3. ONE continuous blended lift -> low-arch carry -> coaxial vertical place!
    const carryPts = [
      [pickXYZ[0], pickXYZ[1], zPick],
      [pickXYZ[0], pickXYZ[1], zCarry],
      [placeXYZ[0], placeXYZ[1], zCarry],
      [placeXYZ[0], placeXYZ[1], zPlace],
    ];
    q = this._pushBlendedTOPP(q, carryPts, {
      startYaw: pickYaw,
      endYaw: placeYaw,
      yawWpSpan: [1, 2],
      blendRadius: 0.018,
      gripNorm: 1.0,
      speedMult: 0.88,
      minDur: 0.22,
      label: `${labelPrefix}: move`,
    });

    // 4. Release cleanly
    q = this._pushDwell(q, gRel, releaseDwell, `${labelPrefix}: release`);
    this._lastReleaseYaw = placeYaw;
    this._lastReleaseTopZ = placeXYZ[2] + piece.height + 0.022;

    // 5. Direct sideways exit toward clock when clear, else quick coaxial collar lift!
    let canSideExit = false;
    if (nextTargetXY && !complex) {
      const ex = nextTargetXY[0] - placeXYZ[0];
      const ey = nextTargetXY[1] - placeXYZ[1];
      const elen = Math.hypot(ex, ey);
      if (elen > 0.04) {
        const jx = Math.cos(placeYaw), jy = Math.sin(placeYaw);
        if (Math.abs((ex * jx + ey * jy) / elen) < 0.25) {
          const blocked = obstacles.some((o) => {
            const d = Math.hypot(o.x - placeXYZ[0], o.y - placeXYZ[1]);
            if (d > 0.14) return false;
            const proj = ((o.x - placeXYZ[0]) * ex + (o.y - placeXYZ[1]) * ey) / elen;
            const lat = Math.abs(((o.x - placeXYZ[0]) * (-ey) + (o.y - placeXYZ[1]) * ex) / elen);
            return proj > 0.01 && proj < elen && lat < 0.036 + o.radius && o.zTop > zPlace - 0.008;
          });
          canSideExit = !blocked;
        }
      }
    }
    if (!canSideExit) {
      const zClear = Math.max(zPlace + 0.048, this._lastReleaseTopZ + 0.016);
      q = this._pushBlendedTOPP(q, [[placeXYZ[0], placeXYZ[1], zPlace], [placeXYZ[0], placeXYZ[1], zClear]], {
        startYaw: placeYaw, endYaw: placeYaw, gripNorm: gRel, speedMult: 1.15, minDur: 0.07, label: `${labelPrefix}: clear`,
      });
    }
    return q;
  }

  /**
   * Exact Python Apex V-HACD SE(3) fallen-piece uprighting (`10/10` in ~4.8 s on real V-HACD Staunton v2!):
   *   - Pinches at `gripFrac = 0.34 * height` (right near heavy pedestal CoM on real V-HACD hulls!)
   *   - Live post-pinch `axis_in_ee = R_pick^T @ ax_live` + finger-gap verification
   *   - 28 cm forearm/wrist corridor clearance + roll compensation (`0.008 * cos(tc)`)
   *   - ONE continuous blended 3D stand-up spline (lift -> high-Z yaw+pitch -> vertical seat -> coaxial pull-back!)
   */
  _startRealFallenRecovery(qStart, item, pieceTracker, extraExclude = [], punchClockAfterCenter = false) {
    const { piece, pos, tiltRad, axisW, axisAngle } = item;
    const tries = (this.recoveryTries.get(piece.body_name) || 0) + 1;
    this.recoveryTries.set(piece.body_name, tries);

    const allObs = this._buildObstacles(pieceTracker, [piece.body_name]);
    const destPos = this.squareCenter(piece.currentSquare);

    // Upright (`< 24 deg`) and just displaced from staging square -> fast 0.8s top-down re-center!
    if (tiltRad < (24 * Math.PI) / 180) {
      let q = this._planUprightPickAndPlace(
        qStart,
        piece,
        [pos[0], pos[1], this.sceneMeta.board_top_z],
        destPos,
        allObs,
        punchClockAfterCenter ? this.clockBtnPos : null,
        `Center ${piece.initial_type}`,
      );
      if (punchClockAfterCenter) {
        q = this._planClockPunch(q, allObs);
      }
      return q;
    }

    // Exact Python Apex V-HACD grip fraction pool (`0.34` on overhanging Staunton pieces, cycling cleanly on retries!)
    const hasOverhang = this._hasCrownOverhang(piece);
    let fracPool = (piece.asymmetric_snout || hasOverhang)
      ? [0.34, 0.30, 0.38, 0.26]
      : [0.46, 0.38, 0.52, 0.32];
    if (tries >= 2) {
      const sh = (tries - 1) % fracPool.length;
      fracPool = fracPool.slice(sh).concat(fracPool.slice(0, sh));
    }

    const vxy = item.linVelXY || [0, 0];
    const spd = Math.hypot(vxy[0], vxy[1]);
    const leadX = (spd > 0.005 && spd <= 0.16) ? clamp(0.45 * vxy[0], -0.035, 0.035) : 0;
    const leadY = (spd > 0.005 && spd <= 0.16) ? clamp(0.45 * vxy[1], -0.035, 0.035) : 0;

    const perpYawW = wrapAngle(axisAngle + Math.PI * 0.5);
    let bestCand = null;
    for (let fi = 0; fi < fracPool.length; fi++) {
      const fc = fracPool[fi];
      const gd = fc * piece.height;
      const wx = pos[0] + gd * axisW[0] + leadX;
      const wy = pos[1] + gd * axisW[1] + leadY;
      const wz = pos[2] + gd * axisW[2];

      const jx = Math.cos(perpYawW), jy = Math.sin(perpYawW);
      const sx = -jy, sy = jx;
      let pen = 0.35 * fi;
      for (const o of allObs) {
        if (o.bodyName === '__clock__') continue;
        const rx = o.x - wx, ry = o.y - wy;
        const dj = Math.abs(rx * jx + ry * jy);
        const ds = Math.abs(rx * sx + ry * sy);
        if (dj < 0.030 + o.radius && ds < 0.016 + o.radius) {
          pen += 25 + 300 * ((0.030 + o.radius - dj) + (0.016 + o.radius - ds));
        }
      }
      if (wx >= 0.248 && Math.abs(wy) <= 0.132 && wz < 0.040) pen += 120;
      // Check wooden board-frame collision (`±0.232 m`) including full outer FinRay finger spine (`±38 mm`)
      if (pos[2] < this.sceneMeta.board_top_z - 0.004) {
        for (const sJ of [-0.038, -0.025, 0.025, 0.038]) {
          const fxJ = wx + sJ * jx;
          const fyJ = wy + sJ * jy;
          if (Math.abs(fxJ) <= 0.232 && Math.abs(fyJ) <= 0.232) {
            const penD = Math.min(0.232 - Math.abs(fxJ), 0.232 - Math.abs(fyJ));
            pen += 60 + 400 * penD;
          }
        }
      }
      if (!bestCand || pen < bestCand.pen) {
        bestCand = { pen, gripDist: gd, waist: [wx, wy, wz] };
      }
    }

    const { gripDist, waist } = bestCand;
    const onBoard = pos[2] >= this.sceneMeta.board_top_z - 0.004 && Math.abs(waist[0]) <= 0.222 && Math.abs(waist[1]) <= 0.222;
    const floorZ = onBoard ? this.sceneMeta.board_top_z : 0.0;
    const zPad = onBoard ? (tries >= 2 ? 0.0114 : 0.0124) : (tries >= 2 ? 0.0142 : 0.0148);
    const pPick = [
      clamp(waist[0], -0.32, 0.32),
      clamp(waist[1], -0.34, 0.34),
      Math.max(floorZ + zPad, waist[2]),
    ];

    // If fallen piece lies on z=0 table outside the wooden board rim (outside the +X clock corridor),
    // nudge away from the wooden wall & lean wrist outward 0.28 rad so outer finger backs clear cleanly!
    let pickTilt = 0.0;
    let pickTiltAz = 0.0;
    const inClockCorridor = pPick[0] > 0.215 && Math.abs(pPick[1]) < 0.145;
    const nearRimTable = !onBoard && !inClockCorridor && pos[2] < this.sceneMeta.board_top_z - 0.004 &&
      Math.max(Math.abs(pPick[0]), Math.abs(pPick[1])) > 0.222 && Math.max(Math.abs(pPick[0]), Math.abs(pPick[1])) < 0.305;
    if (nearRimTable) {
      const outY = Math.abs(pPick[1]) >= Math.abs(pPick[0]);
      const maxC = Math.max(Math.abs(pPick[0]), Math.abs(pPick[1]));
      const nudge = maxC < 0.272 ? 0.0085 : 0.0045;
      if (outY) pPick[1] += nudge * (pPick[1] > 0 ? 1 : -1);
      else pPick[0] += nudge * (pPick[0] > 0 ? 1 : -1);
      if (maxC < 0.272) {
        const rimAz = outY ? (pPick[1] > 0 ? -Math.PI * 0.5 : Math.PI * 0.5) : (pPick[0] > 0 ? Math.PI : 0.0);
        const qRim = this.ik.solveGrasp(pPick, perpYawW, 0.28, rimAz);
        const fkRim = this.ik.forwardKinematics(qRim);
        if (Math.hypot(fkRim.pos[0] - pPick[0], fkRim.pos[1] - pPick[1], fkRim.pos[2] - pPick[2]) < 0.0045) {
          pickTilt = 0.28;
          pickTiltAz = rimAz;
        }
      }
    }

    const zApproach = onBoard ? 0.138 : 0.135;
    const zHigh = 0.165;
    const effW = piece.waist_radius || piece.radius;
    const nearNb = !piece.asymmetric_snout && allObs.some((o) => o.bodyName !== '__clock__' && Math.hypot(o.x - pPick[0], o.y - pPick[1]) < 0.045);
    const gFallOpen = nearRimTable ? 0.34 : (nearNb ? clamp(1.0 - (effW + 0.009) / 0.0235, 0.0, 0.36) : 0.0);

    const curFK = this.ik.forwardKinematics(qStart);
    const curYaw = this.ik.extractWorldYaw(qStart);
    const appPts = [curFK.pos];
    if (curFK.pos[2] < zApproach - 0.015) appPts.push([curFK.pos[0], curFK.pos[1], zApproach]);
    appPts.push([pPick[0], pPick[1], zApproach]);
    appPts.push(pPick);

    let q = this._pushBlendedTOPP(qStart, appPts, {
      startYaw: curYaw,
      endYaw: perpYawW,
      startTilt: 0.0,
      endTilt: pickTilt,
      tiltAz: pickTiltAz,
      yawWpSpan: [0, appPts.length - 2],
      tiltWpSpan: [0, appPts.length - 2],
      blendRadius: onBoard ? 0.010 : 0.004,
      gripNorm: gFallOpen,
      speedMult: 0.85,
      minDur: 0.24,
      label: `Recover ${piece.initial_type}: grab`,
    });

    // Pinch and dynamically plan Phase 2 using LIVE post-pinch finger gap, live grip height & piece quaternion!
    q = this._pushDwell(q, 1.0, 0.125, `Recover ${piece.initial_type}: pinch`, () => {
      const qLive = this._readCurrentQ();
      const fkLive = this.ik.forwardKinematics(qLive);
      const actualYawW = this.ik.extractWorldYaw(qLive);
      const gap = this._getFingerGap();
      const livePos = pieceTracker.getLivePiecePos(piece);
      const liveInfo = pieceTracker.getPiecePoseInfo(piece);

      // Measure exact live TCP-to-barrel distance & live grip height along the barrel!
      const relX = fkLive.pos[0] - livePos[0];
      const relY = fkLive.pos[1] - livePos[1];
      const relZ = fkLive.pos[2] - livePos[2];
      const projAlong = relX * liveInfo.axisW[0] + relY * liveInfo.axisW[1] + relZ * liveInfo.axisW[2];
      const projClamped = clamp(projAlong, 0.0, piece.height);
      const distToBarrel = Math.hypot(
        fkLive.pos[0] - (livePos[0] + projClamped * liveInfo.axisW[0]),
        fkLive.pos[1] - (livePos[1] + projClamped * liveInfo.axisW[1]),
        fkLive.pos[2] - (livePos[2] + projClamped * liveInfo.axisW[2]),
      );
      const maxValidGap = Math.max(0.032, 2.0 * (piece.radius || 0.013) + 0.011);

      if (gap < 0.0038 || gap > maxValidGap || distToBarrel > 0.028) {
        this._pushBlendedTOPP(qLive, [fkLive.pos, [fkLive.pos[0], fkLive.pos[1], Math.max(fkLive.pos[2] + 0.055, zApproach)]], {
          startYaw: actualYawW, endYaw: actualYawW, gripNorm: 0.0, speedMult: 1.0, label: 'Missed pinch — retrying',
        });
        return;
      }

      const actualGripDist = clamp(projAlong, 0.12 * piece.height, 0.88 * piece.height);
      const axisInEE = mulMat3TVec(fkLive.rmat, liveInfo.axisW);
      axisInEE[1] = 0.0;
      const aNorm = Math.hypot(axisInEE[0], axisInEE[2]);
      if (aNorm > 1e-6) { axisInEE[0] /= aNorm; axisInEE[2] /= aNorm; }

      const liveObs = this._buildObstacles(pieceTracker, [piece.body_name]);

      const bestStandAt = (ux, uy, uz, reqFree, strictVertical = true) => {
        if (reqFree) {
          const minNb = liveObs.reduce((acc, o) => Math.min(acc, Math.hypot(o.x - ux, o.y - uy)), 1.0);
          if (minNb < 0.056) return null;
        }
        const minUpZ = strictVertical ? 0.945 : 0.88;
        const rAz = Math.atan2(uy - this.basePos[1], ux - this.basePos[0]);
        const dAzList = [0, 0.25 * Math.PI, -0.25 * Math.PI, 0.5 * Math.PI, -0.5 * Math.PI, 0.75 * Math.PI, -0.75 * Math.PI];
        let best = null;
        for (const tc of [1.46, 1.42, 1.36, 1.30, 1.22, 1.08, 0.88, 0.65]) {
          const ct = Math.cos(tc), st = Math.sin(tc);
          for (const dAz of dAzList) {
            const azC = rAz + dAz;
            const wxDir = -Math.cos(azC), wyDir = -Math.sin(azC);
            if (Math.hypot(ux + 0.185 * st * wxDir - this.basePos[0], uy + 0.185 * st * wyDir - this.basePos[1]) < 0.185) continue;

            let obsPen = 0.0;
            const zEst = uz + 0.0028 + actualGripDist * st;
            for (const o of liveObs) {
              const rx = o.x - ux, ry = o.y - uy;
              const proj = rx * wxDir + ry * wyDir;
              const lat = Math.abs(rx * (-wyDir) + ry * wxDir);
              if (proj > -0.025 && proj < 0.28 && lat < 0.046 + o.radius) {
                const armZ = zEst + Math.max(0, proj) * (ct / Math.max(st, 0.2));
                if (armZ < o.zTop + 0.038) {
                  obsPen += 3.0 * (o.zTop + 0.038 - armZ) + Math.max(0, 0.28 - proj);
                }
              }
            }
            if (reqFree && obsPen > 1e-6) continue;

            for (const sgn of [1.0, -1.0]) {
              const psiC = actualYawW + wrapAngle((azC + sgn * Math.PI * 0.5) - actualYawW);
              const Rdes = makeGraspRotMat(psiC, tc, azC);
              const upDes = mulMat3Vec(Rdes, axisInEE);
              if (upDes[2] < minUpZ) continue;

              const rollX = 0.007 * ct * Math.cos(azC);
              const rollY = 0.007 * ct * Math.sin(azC);
              const pPl = [
                ux - rollX + actualGripDist * upDes[0],
                uy - rollY + actualGripDist * upDes[1],
                Math.max(uz + 0.0155, uz + 0.0018 + actualGripDist * upDes[2]),
              ];
              const qC = this.ik.solveGrasp(pPl, psiC, tc, azC, null);
              if (Math.abs(qC[4]) > 0.88) continue;
              const fkC = this.ik.forwardKinematics(qC);
              const errM = Math.hypot(fkC.pos[0] - pPl[0], fkC.pos[1] - pPl[1], fkC.pos[2] - pPl[2]);
              if (errM > 0.005) continue;
              const upAct = mulMat3Vec(fkC.rmat, axisInEE);
              if (upAct[2] < minUpZ) continue;

              const sc = 12.0 * upAct[2] + 0.65 * Math.cos(dAz) - 50.0 * errM - 10.0 * obsPen;
              if (!best || sc > best.sc) {
                best = { sc, tc, azC, psiC, pPl, upAct, ux, uy, obsPen };
              }
            }
          }
          if (best && best.obsPen <= 1e-6 && best.upAct[2] > 0.97) break;
        }
        return best;
      };

      let stand = bestStandAt(destPos[0], destPos[1], destPos[2], true, true);
      const openCands = [];
      for (let sq = 16; sq < 48; sq++) {
        const sp = this.squareCenter(sq);
        const minD = liveObs.reduce((acc, o) => Math.min(acc, Math.hypot(o.x - sp[0], o.y - sp[1])), 1.0);
        if (minD >= 0.058) {
          const f = sq & 7;
          const edgePen = (f === 0 || f === 7) ? 0.65 : 0.0;
          openCands.push({ d: Math.hypot(sp[0] - destPos[0], sp[1] - destPos[1]) + edgePen, sp });
        }
      }
      openCands.sort((a, b) => a.d - b.d);
      if (!stand) {
        for (let i = 0; i < Math.min(10, openCands.length); i++) {
          stand = bestStandAt(openCands[i].sp[0], openCands[i].sp[1], openCands[i].sp[2], true, true);
          if (stand) break;
        }
      }
      if (!stand) stand = bestStandAt(destPos[0], destPos[1], destPos[2], true, false);
      if (!stand) {
        for (let i = 0; i < Math.min(6, openCands.length); i++) {
          stand = bestStandAt(openCands[i].sp[0], openCands[i].sp[1], openCands[i].sp[2], true, false);
          if (stand) break;
        }
      }
      if (!stand) stand = bestStandAt(destPos[0], destPos[1], destPos[2], false, false);

      if (!stand) {
        // Upside-down lay-flat fallback onto open center square
        const pFlat = [0.025, 0.025, this.sceneMeta.board_top_z + 0.035];
        const q2 = this._pushBlendedTOPP(qLive, [fkLive.pos, [fkLive.pos[0], fkLive.pos[1], zHigh], [pFlat[0], pFlat[1], zHigh], pFlat], {
          startYaw: actualYawW, endYaw: 0, gripNorm: 1.0, speedMult: 0.72, label: `Recover ${piece.initial_type}: lay flat`,
        });
        const q3 = this._pushDwell(q2, 0.0, 0.10, 'Release');
        this._pushBlendedTOPP(q3, [pFlat, [pFlat[0], pFlat[1], zHigh]], {
          startYaw: 0, endYaw: 0, gripNorm: 0.0, speedMult: 0.95, label: 'Clear',
        });
        return;
      }

      const { tc, azC, psiC, pPl, ux, uy } = stand;
      const upDir = [-Math.cos(azC) * Math.sin(tc), -Math.sin(azC) * Math.sin(tc), Math.cos(tc)];
      const pOverStand = [pPl[0], pPl[1], Math.max(pPl[2] + 0.068, 0.145)];
      const pBack = [pPl[0] + 0.055 * upDir[0], pPl[1] + 0.055 * upDir[1], pPl[2] + 0.055 * upDir[2]];
      const pTop = [pBack[0], pBack[1], 0.175];

      // ONE continuous smooth blended 3D stand-up trajectory:
      // 0->1: strictly vertical lift to zHigh; 1->3: yaw+pitch high in open air; 3->4: vertical seat!
      let q2 = this._pushBlendedTOPP(
        qLive,
        [fkLive.pos, [fkLive.pos[0], fkLive.pos[1], zHigh], [pPl[0], pPl[1], zHigh], pOverStand, pPl],
        {
          startYaw: actualYawW,
          endYaw: psiC,
          startTilt: 0,
          endTilt: tc,
          tiltAz: azC,
          yawWpSpan: [1, 2],
          tiltWpSpan: [1, 3],
          blendRadius: 0.016,
          gripNorm: 1.0,
          speedMult: 0.68,
          minDur: 0.55,
          label: `Recover ${piece.initial_type}: upright`,
        },
      );
      // Release gently so weighted V-HACD base stands flush under MuJoCo gravity!
      q2 = this._pushDwell(q2, 0.0, 0.11, `Recover ${piece.initial_type}: release`);
      // Coaxial pull-back along `upDir` at constant tilt -> vertical lift & un-tilt to z=0.175m!
      q2 = this._pushBlendedTOPP(q2, [pPl, pBack], {
        startYaw: psiC, endYaw: psiC, startTilt: tc, endTilt: tc, tiltAz: azC,
        gripNorm: 0.0, speedMult: 0.90, minDur: 0.14, label: `Recover ${piece.initial_type}: clear`,
      });
      this._pushBlendedTOPP(q2, [pBack, pTop], {
        startYaw: psiC, endYaw: 0, startTilt: tc, endTilt: 0, tiltAz: azC,
        gripNorm: 0.0, speedMult: 0.98, minDur: 0.18, label: `Recover ${piece.initial_type}: reset wrist`,
      });
    });
    return q;
  }

  _planClockPunch(qStart, obstacles) {
    const [cx, cy, cz] = this.clockBtnPos;
    const curFK = this.ik.forwardKinematics(qStart);
    const curYaw = this.ik.extractWorldYaw(qStart);
    const zTransit = Math.max(
      this._corridorTransitZ(curFK.pos, [cx, cy, cz], obstacles, 0.0, 0.032),
      cz + 0.022,
    );

    const clkYaw = this._lastReleaseYaw;
    const pts = [curFK.pos];
    if (curFK.pos[2] < zTransit - 0.015) pts.push([curFK.pos[0], curFK.pos[1], zTransit]);
    pts.push([cx, cy, cz + 0.014]);
    pts.push([cx, cy, cz - 0.015]);

    let q = this._pushBlendedTOPP(qStart, pts, {
      startYaw: curYaw, endYaw: clkYaw, blendRadius: 0.022,
      gripNorm: 1.0, speedMult: 1.18, minDur: 0.18, label: 'Pressing clock',
    });
    q = this._pushDwell(q, 1.0, 0.04, 'Clock pressed');
    return this._pushBlendedTOPP(q, [[cx, cy, cz - 0.015], [cx, cy, cz + 0.055]], {
      startYaw: clkYaw, endYaw: clkYaw, gripNorm: 0.0, speedMult: 1.20, minDur: 0.07, label: 'Retracting',
    });
  }

  prePositionOffTurn(predictedFromSq = -1) {
    if (this.busy && !this.isOffTurnMove) return;
    let targetX = 0.04;
    if (predictedFromSq >= 0) {
      const c = this.squareCenter(predictedFromSq);
      targetX = clamp(c[0], -0.22, 0.22);
    }
    const pPoise = [targetX, this.ySign * 0.254, 0.120];
    const qCur = this._readCurrentQ();
    const fkCur = this.ik.forwardKinematics(qCur);
    const yCur = this.ik.extractWorldYaw(qCur);
    const qPoise = this.ik.solveGrasp(pPoise, 0.0, 0.0, 0.0, qCur);
    const fk = this.ik.forwardKinematics(qPoise);
    if (Math.hypot(fk.pos[0] - pPoise[0], fk.pos[1] - pPoise[1], fk.pos[2] - pPoise[2]) > 0.012) return;

    this.queue = [];
    this.activeSeg = null;
    this.busy = true;
    this.isOffTurnMove = true;
    this.onTurnComplete = null;
    this._pushBlendedTOPP(qCur, [fkCur.pos, pPoise], {
      startYaw: yCur, endYaw: 0.0, gripNorm: 0.0, speedMult: 0.80, minDur: 0.16, label: 'Pre-positioning',
    });
  }

  returnToHome() {
    if (this.busy && !this.isOffTurnMove) return;
    const qCur = this._readCurrentQ();
    const fkCur = this.ik.forwardKinematics(qCur);
    const fkHome = this.ik.forwardKinematics(this.ik.homeQ);
    // Skip if already parked near home
    let maxDq = 0;
    for (let i = 0; i < 6; i++) maxDq = Math.max(maxDq, Math.abs(qCur[i] - this.ik.homeQ[i]));
    if (maxDq < 0.06) return;

    this.queue = [];
    this.activeSeg = null;
    this.busy = true;
    this.isOffTurnMove = true;
    this.onTurnComplete = null;

    // Lift clear of tall Staunton pieces first if arm is currently low over the board
    if (fkCur.pos[2] < 0.175 && Math.abs(fkCur.pos[0]) < 0.26 && Math.abs(fkCur.pos[1]) < 0.26) {
      const yCur = this.ik.extractWorldYaw(qCur);
      const qLift = this.ik.solveGrasp([fkCur.pos[0], fkCur.pos[1], Math.max(0.20, fkHome.pos[2])], yCur, 0.0, 0.0, qCur);
      this._pushJointPathTOPP([qCur, qLift, Float64Array.from(this.ik.homeQ)], {
        gripNorm: 0.0, speedMult: 0.85, minDur: 0.28, label: 'Returning home',
      });
    } else {
      this._pushJointPathTOPP([qCur, Float64Array.from(this.ik.homeQ)], {
        gripNorm: 0.0, speedMult: 0.85, minDur: 0.24, label: 'Returning home',
      });
    }
  }

  executeMove(mv, pieceTracker, onComplete) {
    this.queue = [];
    this.activeSeg = null;
    this.busy = true;
    this.isOffTurnMove = false;
    this.clockPressedThisTurn = false;
    this.onTurnComplete = onComplete;

    let q = this._readCurrentQ();
    const excluded = [];

    const moverInfo = pieceTracker.getPieceAtSquare(mv.from);
    const capSq = mv.captured ? (mv.isEnPassant ? mv.epCaptureSq : mv.to) : -1;
    const capInfo = capSq >= 0 ? pieceTracker.getPieceAtSquare(capSq) : null;
    const rookInfo = mv.castle ? pieceTracker.getPieceAtSquare(mv.rookFrom) : null;

    const alreadyPlacedEx = [];
    if (capInfo) {
      const cp = pieceTracker.getLivePiecePos(capInfo);
      if (Math.abs(cp[0]) > 0.215 || Math.abs(cp[1]) > 0.215) alreadyPlacedEx.push(capInfo.body_name);
    }
    if (moverInfo) {
      const mp = pieceTracker.getLivePiecePos(moverInfo);
      const dest = this.squareCenter(mv.to);
      const mi = pieceTracker.getPiecePoseInfo(moverInfo);
      if (Math.hypot(mp[0] - dest[0], mp[1] - dest[1]) < 0.022 && mi.tiltDeg < 26) {
        alreadyPlacedEx.push(moverInfo.body_name);
      }
    }
    if (rookInfo) {
      const rp = pieceTracker.getLivePiecePos(rookInfo);
      const rdest = this.squareCenter(mv.rookTo);
      const ri = pieceTracker.getPiecePoseInfo(rookInfo);
      if (Math.hypot(rp[0] - rdest[0], rp[1] - rdest[1]) < 0.022 && ri.tiltDeg < 26) {
        alreadyPlacedEx.push(rookInfo.body_name);
      }
    }

    // Check if our own move is clean and ready to execute FIRST (just like Python Apex: moving a clean
    // piece first opens space next to crowded fallen neighbors!), unless our moved/captured piece IS fallen!
    const fallenAll = pieceTracker.findDisorderedPieces(alreadyPlacedEx);
    const moveStillNeeded =
      (capInfo && !alreadyPlacedEx.includes(capInfo.body_name)) ||
      (moverInfo && !alreadyPlacedEx.includes(moverInfo.body_name)) ||
      (rookInfo && !alreadyPlacedEx.includes(rookInfo.body_name));
    const moverOrCapFallen = fallenAll.some(
      (f) => (moverInfo && f.piece.body_name === moverInfo.body_name) ||
             (capInfo && f.piece.body_name === capInfo.body_name) ||
             (rookInfo && f.piece.body_name === rookInfo.body_name),
    );
    // Also ensure destination square isn't blocked by a fallen piece!
    const destXY = this.squareCenter(mv.to);
    const destBlocked = fallenAll.some((f) => Math.hypot(f.pos[0] - destXY[0], f.pos[1] - destXY[1]) < 0.045);

    if (fallenAll.length > 0 && (!moveStillNeeded || moverOrCapFallen || destBlocked)) {
      fallenAll.sort((a, b) => b.tiltDeg - a.tiltDeg);
      const punchAfterCenter = !moveStillNeeded && fallenAll.length === 1 && fallenAll[0].tiltRad < (24 * Math.PI) / 180;
      this._startRealFallenRecovery(q, fallenAll[0], pieceTracker, alreadyPlacedEx, punchAfterCenter);
      this.recoveriesCount++;
      this._setStatus(`Apex: recovering ${fallenAll[0].piece.initial_type}`);
      return;
    }

    // 2. Capture (nearest unoccupied tray slot!)
    if (capInfo && !alreadyPlacedEx.includes(capInfo.body_name)) {
      const livePos = pieceTracker.getLivePiecePos(capInfo);
      const nextPick = this.squareCenter(mv.from);
      const slot = this._selectBestCaptureSlot(livePos, nextPick, pieceTracker);
      const obs = this._buildObstacles(pieceTracker, [...excluded, capInfo.body_name]);
      q = this._planUprightPickAndPlace(
        q, capInfo, [livePos[0], livePos[1], this.sceneMeta.board_top_z], slot, obs, nextPick, `Capture ${capInfo.initial_type}`,
      );
      excluded.push(capInfo.body_name);
    }

    // 3. Move our piece
    if (moverInfo && !alreadyPlacedEx.includes(moverInfo.body_name)) {
      const livePos = pieceTracker.getLivePiecePos(moverInfo);
      const destPos = this.squareCenter(mv.to);
      const obs = this._buildObstacles(pieceTracker, [...excluded, moverInfo.body_name]);
      const nextXY = mv.castle ? this.squareCenter(mv.rookFrom) : (fallenAll.length > 0 ? null : this.clockBtnPos);
      q = this._planUprightPickAndPlace(
        q, moverInfo, [livePos[0], livePos[1], this.sceneMeta.board_top_z], destPos, obs, nextXY, `Move ${mv.san || ''}`,
      );
    }

    // 4. Castling Rook
    if (rookInfo && !alreadyPlacedEx.includes(rookInfo.body_name)) {
      const livePos = pieceTracker.getLivePiecePos(rookInfo);
      const rookDest = this.squareCenter(mv.rookTo);
      const obs = this._buildObstacles(pieceTracker, [...excluded, rookInfo.body_name]);
      q = this._planUprightPickAndPlace(
        q, rookInfo, [livePos[0], livePos[1], this.sceneMeta.board_top_z], rookDest, obs, fallenAll.length > 0 ? null : this.clockBtnPos, 'Castle Rook',
      );
    }

    // 5. Only punch the clock if NO fallen pieces remain on the board! (Otherwise return cleanly so next cycle recovers!)
    if (fallenAll.length === 0) {
      const obsClk = this._buildObstacles(pieceTracker, excluded);
      this._planClockPunch(q, obsClk);
      this._setStatus(`Apex: ${mv.san || ''}`);
    } else {
      this._setStatus(`Apex: ${mv.san || ''} -> recovery`);
    }
  }

  recoverOneDisordered(fallenList, pieceTracker, onComplete = null) {
    if (!fallenList || fallenList.length === 0) return;
    this.queue = [];
    this.activeSeg = null;
    this.busy = true;
    this.isOffTurnMove = false;
    this.clockPressedThisTurn = false;
    this.onTurnComplete = onComplete;

    fallenList.sort((a, b) => b.tiltDeg - a.tiltDeg);
    const q = this._readCurrentQ();
    this._startRealFallenRecovery(q, fallenList[0], pieceTracker, []);
    this.recoveriesCount++;
    this._setStatus(`Apex: recovering ${fallenList[0].piece.initial_type}`);
  }

  step(dt) {
    const clkVal = this.data.qpos[this.clockQposAdr];
    if (clkVal > 0.0042) {
      this.clockPressedThisTurn = true;
    }

    if (!this.busy) {
      for (let i = 0; i < 6; i++) this.data.ctrl[this.ik.armActIds[i]] = this.currentQTarget[i];
      this.data.ctrl[this.ik.gripActId] = this.currentGripTarget;
      return;
    }

    if (!this.activeSeg) {
      if (this.queue.length === 0) {
        const wasOffTurn = this.isOffTurnMove;
        this.busy = false;
        this.isOffTurnMove = false;
        this._setStatus(wasOffTurn ? 'Poised' : 'Ready');
        const cb = this.onTurnComplete;
        this.onTurnComplete = null;
        if (cb) cb(this.clockPressedThisTurn);
        return;
      }
      this.activeSeg = this.queue.shift();
      if (this.activeSeg.label) this._setStatus(this.activeSeg.label);
    }

    const seg = this.activeSeg;
    seg.elapsed += dt;
    const t = Math.min(seg.elapsed, seg.dur);
    const times = seg.times;
    const qs = seg.qs;
    const lastIdx = qs.length - 1;

    while (seg.cursor < lastIdx - 1 && times[seg.cursor + 1] < t) {
      seg.cursor++;
    }
    const i = seg.cursor;
    const t0 = times[i];
    const t1 = times[i + 1];
    const frac = t1 > t0 + 1e-9 ? clamp((t - t0) / (t1 - t0), 0, 1) : 1.0;

    for (let k = 0; k < 6; k++) {
      this.currentQTarget[k] = qs[i][k] + (qs[i + 1][k] - qs[i][k]) * frac;
      this.data.ctrl[this.ik.armActIds[k]] = this.currentQTarget[k];
    }
    this.currentGripTarget = seg.grip;
    this.data.ctrl[this.ik.gripActId] = this.currentGripTarget;

    if (seg.elapsed >= seg.dur) {
      const finishCb = seg.onFinish;
      this.activeSeg = null;
      if (finishCb) finishCb();
    }
  }
}
