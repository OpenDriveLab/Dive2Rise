"""Goalkeeper controller core: line-by-line port of web_demo/public/js/goalkeeper.js.

Backend-agnostic: it only sees what the real robot has (IMU attitude / gyro / specific force,
joint encoders) plus a ball (pos, vel) source (virtual ball on the robot, physics ball in sim).

Anchor of the IMU dead-reckoning at the shot:
  'truth' = simulator root pose/velocity (exactly the web page; sim only),
  'robot' = home (0, 0, z_stand), zero velocity, IMU attitude with yaw relative to the reference.
"""
from __future__ import annotations

import math

import numpy as np

SHOT_CFG = dict(
  catch_x=0.1, miss_x=-0.25,
  start_x_range=(3.0, 5.0), start_width_range=(-1.3, 1.3), start_height_range=(0.25, 1.05),
  end_x_range=(-0.6, -0.15), flight_time_range=(0.65, 1.5), flight_fast_range=(0.65, 0.85),
  target_y_range=(-1.35, 1.35), target_z_range=(0.25, 1.30),
  gravity_z=-9.81, t_star_cap=1.5,
  ball_noise_pos_start=0.25, ball_noise_pos_end=0.02,
  prediction_noise_ref_time=0.85, prediction_noise_decay=1.0,
  tracker_noise_scale=1.0, tracker_q_pos=1e-6, tracker_q_vel=1e-4,
  tracker_v_prior=(-5.89, 0.0, 3.99), tracker_v_prior_std=(1.82, 3.22, 0.84),
  tracker_sigma_floor=0.02,
  imu_accel_bias_std=0.05, imu_gyro_bias_std_deg=0.2, imu_accel_noise=0.05, imu_gyro_noise_deg=0.2,
  stopped_vx_threshold=0.3, stop_min_x=0.0, block_delta_vx=2.0, block_distance=0.38,
)
EFFECTIVE = [dict(y=(-1.3, 1.3), z=(0.25, 0.9)), dict(y=(-0.7, 0.7), z=(0.9, 1.1))]
# Wider shot distribution of an experimental fine-tune (not part of this release, see docs/arm_lag.md);
# used only by tools/save_dr_eval.py --shots wide. The deploy-side tracker prior / t_star_cap stay as in SHOT_CFG.
WIDE_SHOT_CFG = dict(SHOT_CFG, start_x_range=(2.5, 6.0), start_width_range=(-1.8, 1.8), start_height_range=(0.2, 1.4),
                     end_x_range=(-0.8, -0.1), flight_time_range=(0.55, 1.8), flight_fast_range=(0.55, 0.85),
                     fast_frac=0.4, target_y_range=(-1.5, 1.5), target_z_range=(0.15, 1.45))

HIST = 10
TERMS = [3, 3, 22, 22, 22, 3, 3]  # ang_vel, gravity, joint_pos, joint_vel, actions, kf_sigma, kf_intercept
FRAME = sum(TERMS)  # 78
DEG = math.pi / 180
M32 = 0xFFFFFFFF


# ---------------------------------------------------------------------- math (same as math.js)
class Rng:
  """mulberry32 + Box-Muller, bit-identical to math.js Rng."""

  def __init__(self, seed=1):
    self.s = seed & M32
    self.spare = None

  def uniform(self):
    self.s = (self.s + 0x6D2B79F5) & M32
    t = self.s
    t = ((t ^ (t >> 15)) * (t | 1)) & M32
    t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & M32)) & M32)) & M32
    return ((t ^ (t >> 14)) & M32) / 4294967296

  def range(self, lo, hi):
    return lo + (hi - lo) * self.uniform()

  def normal(self):
    if self.spare is not None:
      s, self.spare = self.spare, None
      return s
    u = 0.0
    while u <= 1e-12:
      u = self.uniform()
    v = self.uniform()
    r = math.sqrt(-2 * math.log(u))
    self.spare = r * math.sin(2 * math.pi * v)
    return r * math.cos(2 * math.pi * v)


def quat_to_mat(q):
  w, x, y, z = q
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
          2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]


def rpy_to_mat(rpy):
  """R = Rz(yaw) Ry(pitch) Rx(roll) (Booster IMU rpy)."""
  r, p, y = rpy
  cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
  return [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
          sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
          -sp, cp * sr, cp * cr]


def mat_to_rpy(R):
  return [math.atan2(R[7], R[8]), math.asin(max(-1.0, min(1.0, -R[6]))), math.atan2(R[3], R[0])]


def mat_vec(R, v):
  return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
          R[6] * v[0] + R[7] * v[1] + R[8] * v[2]]


def mat_t_vec(R, v):
  return [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
          R[2] * v[0] + R[5] * v[1] + R[8] * v[2]]


def mat_mul(A, B):
  return [A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j] for i in range(3) for j in range(3)]


def mat_t(A):
  return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]]


def mat_inv3(m):
  a, b, c, d, e, f, g, h, i = m
  A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
  inv = 1 / (a * A + b * B + c * C)
  return [A * inv, -(b * i - c * h) * inv, (b * f - c * e) * inv,
          B * inv, (a * i - c * g) * inv, -(a * f - c * d) * inv,
          C * inv, -(a * h - b * g) * inv, (a * e - b * d) * inv]


def rotvec_to_mat(r):
  th = max(math.hypot(r[0], r[1], r[2]), 1e-9)
  x, y, z = r[0] / th, r[1] / th, r[2] / th
  s, c = math.sin(th), 1 - math.cos(th)
  K = [0, -z, y, z, 0, -x, -y, x, 0]
  KK = mat_mul(K, K)
  return [(1 if i % 4 == 0 else 0) + s * K[i] + c * KK[i] for i in range(9)]


def orthonormalize(R):
  X = list(R)
  for _ in range(3):
    Xi = mat_inv3(mat_t(X))
    X = [0.5 * (X[i] + Xi[i]) for i in range(9)]
  return X


# ---------------------------------------------------------------------- shots
def solve_shot(shot, cfg=SHOT_CFG):
  sx, sy, sz = shot["start"]
  end_x, flight = shot["end_x"], shot["flight"]
  t_target = max(((cfg["catch_x"] - sx) / (end_x - sx)) * flight, 1e-3)
  vx = (end_x - sx) / flight
  vy = (shot["target_y"] - sy) / t_target
  vz = (shot["target_z"] - sz - 0.5 * cfg["gravity_z"] * t_target * t_target) / t_target
  return dict(start=[sx, sy, sz], vel=[vx, vy, vz], target=[cfg["catch_x"], shot["target_y"], shot["target_z"]],
              tTarget=t_target)


def random_shot(rng, target_y=None, target_z=None, flight=None, cfg=SHOT_CFG):
  fast = rng.uniform() < cfg.get("fast_frac", 0.5)
  start = [rng.range(*cfg["start_x_range"]), rng.range(*cfg["start_width_range"]), rng.range(*cfg["start_height_range"])]
  ty = target_y if target_y is not None else rng.range(*cfg["target_y_range"])
  tz = target_z if target_z is not None else rng.range(*cfg["target_z_range"])
  end_x = rng.range(*cfg["end_x_range"])
  if flight is None:
    flight = rng.range(*cfg["flight_fast_range"]) if fast else rng.range(*cfg["flight_time_range"])
  return dict(start=start, target_y=ty, target_z=tz, end_x=end_x, flight=flight)


def sample_effective(rng):
  area = [(r["y"][1] - r["y"][0]) * (r["z"][1] - r["z"][0]) for r in EFFECTIVE]
  u = rng.uniform() * sum(area)
  r = EFFECTIVE[-1]
  for i, a in enumerate(area):
    if u < a:
      r = EFFECTIVE[i]
      break
    u -= a
  return dict(y=rng.range(*r["y"]), z=rng.range(*r["z"]))


class VirtualBall:
  """Analytic ballistic ball (no drag), t = seconds since the shot. Used on the real robot."""

  def __init__(self, solved, g=-9.81):
    self.p0, self.v0, self.g = solved["start"], solved["vel"], g

  def state(self, t):
    p = [self.p0[i] + self.v0[i] * t for i in range(3)]
    p[2] += 0.5 * self.g * t * t
    v = [self.v0[0], self.v0[1], self.v0[2] + self.g * t]
    return p, v


# ---------------------------------------------------------------------- controller
class GoalkeeperCore:
  """`sensors` per step: dict(R=row-major 3x3 trunk->field, gyro=body rad/s, acc=body specific
  force m/s^2, q=22, dq=22). `truth` (sim only, anchor='truth'): dict(pos, vel)."""

  def __init__(self, default_pos, policy, *, seed=7, noise=True, dt=0.02, cfg=SHOT_CFG,
               anchor="truth", z_stand=0.52):
    self.default_pos = np.asarray(default_pos, dtype=np.float64)
    self.policy = policy
    self.cfg = cfg
    self.noise = noise
    self.rng = Rng(seed)
    self.dt = dt
    self.anchor = anchor
    self.z_stand = z_stand
    self.home_xy = (0.0, 0.0)  # anchor='robot': where the robot stands at the shot (field frame; LiDAR markers)
    self.judge = None  # sim only: callable(core, ball_pos, ball_vel) -> sets block_flag / outcome
    self.hist = [np.zeros(w * HIST, dtype=np.float32) for w in TERMS]
    self.obs = np.zeros(FRAME * HIST, dtype=np.float32)
    self.last_action = np.zeros(22, dtype=np.float32)
    self.reset_episode()

  def reset_episode(self):
    self.hist_init = False
    self.last_action[:] = 0
    self.launched = False
    self.fired_now = False
    self.episode_step = 0
    self.launch_step = 0
    self.kf_ready = False
    self.kf_mu = [0.0] * 6
    self.kf_P = [0.0] * 36
    self.kf_intercept = [0.0, 0.0, 0.0]
    self.kf_sigma = [0.0, 0.0, 0.0]
    self.kf_plane = [0.0, 0.0, 0.0]
    self.block_flag = False
    self.save_done = False
    self.save_step = 0
    self.outcome = None
    self.shot = None
    self.imu_steps = 0
    self.meas_sigma = 0.0
    self.ext = None       # balllink.BallTrack when the ball comes from the LiDAR (goalkeeper.js this.ext)
    self.now = 0.0        # local clock (s) of the current control step, used with self.ext

  @property
  def plane_x(self):
    """Save plane (field x): catch_x in front of where the robot stands (training: robot at x = 0,
    plane at 0.1). Follows home_xy, so the robot may stand anywhere the LiDAR frame reaches."""
    return self.home_xy[0] + self.cfg["catch_x"]

  # ------------------------------------------------------------------ shot
  def fire(self, shot):
    s = solve_shot(shot, self.cfg)
    self.shot = {**shot, **s}
    self.ext = None
    self.initial_vel = list(s["vel"])
    self.launched = True
    self.fired_now = True
    self.launch_step = self.episode_step
    self.block_flag = False
    self.save_done = False
    self.outcome = None
    self._init_tracker(s["start"], shot["flight"])
    return self.shot

  def fire_external(self, track, now):
    """goalkeeper.js fireExternal: `track` (balllink.BallTrack) has just detected the release; the
    KF state comes from the track (fitted on free-flight points only)."""
    mu, P = track.kf.peek(now)
    self.now = now
    self.ext = track
    self.initial_vel = [float(mu[3]), float(mu[4]), float(mu[5])]
    self.launched = True
    self.fired_now = True
    self.launch_step = self.episode_step
    self.block_flag = False
    self.save_done = False
    self.outcome = None
    self.kf_mu = [float(v) for v in mu]
    self.kf_P = [float(v) for v in np.asarray(P).ravel()]
    self.kf_ready = True
    self._init_imu()
    vx = self.kf_mu[3]
    t_plane = min(max((self.plane_x - self.kf_mu[0]) / vx, 0.0), 2.5) if vx < -0.1 else 1.0
    self.shot = dict(live=True, start=self.kf_mu[0:3], vel=list(self.initial_vel), target=[self.plane_x, 0, 0],
                     flight=0, tTarget=t_plane)
    return self.shot

  def _update_external_tracker(self):
    """goalkeeper.js _updateExternalTracker: read the track's KF at this step (same gating as the
    simulated sensor: only while the ball approaches the save plane)."""
    c, tr = self.cfg, self.ext
    self.meas_sigma = tr.cfg["sigma"]
    if tr.phase != "flight" or not tr.kf.ready:
      return
    mu, P = tr.kf.peek(self.now)
    active = mu[3] < -0.5 and mu[0] > self.plane_x - 0.05 and not self.block_flag
    if not active:
      return
    self.kf_mu = [float(v) for v in mu]
    self.kf_P = [float(v) for v in np.asarray(P).ravel()]

  def _n(self):
    return self.rng.normal() if self.noise else 0.0

  def _init_tracker(self, start, flight):
    c = self.cfg
    ratio = min(max(flight / c["prediction_noise_ref_time"], 0), 1) ** c["prediction_noise_decay"]
    sigma0 = c["tracker_noise_scale"] * (c["ball_noise_pos_end"] + (c["ball_noise_pos_start"] - c["ball_noise_pos_end"]) * ratio)
    sigma0 = max(sigma0, c["tracker_sigma_floor"])
    self.kf_mu = [start[0], start[1], start[2], *c["tracker_v_prior"]]
    self.kf_P = [0.0] * 36
    for i in range(3):
      self.kf_P[i * 7] = sigma0 * sigma0
    for i in range(3):
      self.kf_P[(3 + i) * 7] = c["tracker_v_prior_std"][i] ** 2
    self.kf_ready = True
    self._init_imu()

  def _init_imu(self):
    c = self.cfg
    self.imu_P = [0.0, 0.0, 0.0]
    self.imu_V = [0.0, 0.0, 0.0]
    self.imu_R = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    self.imu_Ba = [self._n() * c["imu_accel_bias_std"] for _ in range(3)]
    gb = c["imu_gyro_bias_std_deg"] * DEG
    self.imu_Bg = [self._n() * gb for _ in range(3)]
    self.imu_steps = 0

  # ------------------------------------------------------------------ per control step
  def update_command(self, sensors, ball=None, truth=None):
    """JumpSaveCommand._update_command. ball = (pos, vel) of the ball the sensor sees."""
    self.episode_step += 1
    live = self.launched and not self.fired_now
    if self.launched:
      bp, bv = ball if ball is not None else (None, None)
      if live and not self.save_done and self.judge is not None and bp is not None:
        self.judge(self, bp, bv)
      self._update_imu_anchor(sensors, truth)
      if not self.fired_now:
        if self.ext is not None:
          self._update_external_tracker()
        else:
          self._update_position_tracker(bp, bv)
      self._update_intercept()
    self.fired_now = False

  def _update_imu_anchor(self, s, truth):
    c, dt = self.cfg, self.dt
    R = s["R"]
    g = [0, 0, -9.81]
    if self.imu_steps == 0:
      if self.anchor == "truth":
        self.imu_P = list(truth["pos"])
        self.imu_V = list(truth["vel"])
      else:
        self.imu_P = [self.home_xy[0], self.home_xy[1], self.z_stand]
        self.imu_V = [0.0, 0.0, 0.0]
      self.imu_R = list(R)
      f_body = mat_t_vec(R, [-g[0], -g[1], -g[2]])  # training: zero acceleration on the first step
    else:
      f_body = list(s["acc"])
    w_body = list(s["gyro"])
    n = self._n
    fm = [f_body[i] + self.imu_Ba[i] + n() * c["imu_accel_noise"] for i in range(3)]
    wm = [w_body[i] + self.imu_Bg[i] + n() * c["imu_gyro_noise_deg"] * DEG for i in range(3)]
    self.imu_R = orthonormalize(mat_mul(self.imu_R, rotvec_to_mat([v * dt for v in wm])))
    ae = [v + g[i] for i, v in enumerate(mat_vec(self.imu_R, fm))]
    for i in range(3):
      self.imu_P[i] += self.imu_V[i] * dt + 0.5 * ae[i] * dt * dt
      self.imu_V[i] += ae[i] * dt
    self.imu_steps += 1

  def _update_position_tracker(self, bp, bv):
    c = self.cfg
    approaching = bv[0] < -0.5
    t_pred = (self.plane_x - bp[0]) / max(-bv[0], 1e-6) if approaching else 0
    t_pred = min(max(t_pred, 0), c["t_star_cap"])
    w = min(max(t_pred / c["prediction_noise_ref_time"], 0), 1) ** c["prediction_noise_decay"]
    sigma = c["tracker_noise_scale"] * (c["ball_noise_pos_end"] + (c["ball_noise_pos_start"] - c["ball_noise_pos_end"]) * w)
    sigma = max(sigma, c["tracker_sigma_floor"])
    meas = [v + (self.rng.normal() * sigma if self.noise else 0) for v in bp]
    active = approaching and bp[0] > self.plane_x - 0.05 and not self.block_flag and self.launched
    self.meas_sigma = sigma
    if not active:
      return
    self._kf_predict()
    self._kf_correct(meas, sigma * sigma)

  def _kf_predict(self):
    dt, c = self.dt, self.cfg
    mu, P = self.kf_mu, self.kf_P
    for i in range(3):
      mu[i] += mu[3 + i] * dt
    mu[2] += -0.5 * 9.81 * dt * dt
    mu[5] += -9.81 * dt
    A = [0.0] * 36
    for i in range(6):
      A[i * 7] = 1
    for i in range(3):
      A[i * 6 + 3 + i] = dt
    AP = [sum(A[i * 6 + k] * P[k * 6 + j] for k in range(6)) for i in range(6) for j in range(6)]
    APAt = [sum(AP[i * 6 + k] * A[j * 6 + k] for k in range(6)) for i in range(6) for j in range(6)]
    for i in range(3):
      APAt[i * 7] += c["tracker_q_pos"]
    for i in range(3, 6):
      APAt[i * 7] += c["tracker_q_vel"]
    self.kf_P = APAt

  def _kf_correct(self, meas, r2):
    P, mu = self.kf_P, self.kf_mu
    S = [P[0] + r2, P[1], P[2], P[6], P[7] + r2, P[8], P[12], P[13], P[14] + r2]
    Si = mat_inv3(S)
    K = [sum(P[i * 6 + k] * Si[k * 3 + j] for k in range(3)) for i in range(6) for j in range(3)]
    innov = [meas[i] - mu[i] for i in range(3)]
    for i in range(6):
      mu[i] += K[i * 3] * innov[0] + K[i * 3 + 1] * innov[1] + K[i * 3 + 2] * innov[2]
    self.kf_P = [P[i * 6 + j] - (K[i * 3] * P[j] + K[i * 3 + 1] * P[6 + j] + K[i * 3 + 2] * P[12 + j])
                 for i in range(6) for j in range(6)]

  def _update_intercept(self):
    c = self.cfg
    mu, P = self.kf_mu, self.kf_P
    vx = mu[3]
    if not (self.kf_ready and vx < -0.1):
      return
    p, v = mu[:3], mu[3:]
    px = self.plane_x
    t = (px - p[0]) / vx
    t = min(max(t, 0), 2)
    y = p[1] + v[1] * t
    z = p[2] + v[2] * t - 0.5 * 9.81 * t * t
    J = [0.0] * 18
    J[0] = -1 / vx
    J[3] = (px - p[0]) / (vx * vx)
    J[7] = 1
    J[10] = t
    J[6] = -v[1] / vx
    J[9] = (v[1] * t) / vx
    dzdt = v[2] - 9.81 * t
    J[14] = 1
    J[17] = t
    J[12] = -dzdt / vx
    J[15] = (dzdt * t) / vx
    JP = [sum(J[i * 6 + k] * P[k * 6 + j] for k in range(6)) for i in range(3) for j in range(6)]
    Sd = [sum(JP[i * 6 + k] * J[i * 6 + k] for k in range(6)) for i in range(3)]
    sy = math.sqrt(max(Sd[1], 1e-8))
    sz = math.sqrt(max(Sd[2], 1e-8))
    st = math.sqrt(max(Sd[0], 1e-8))
    plane = [px, y, z]
    self.kf_plane = plane
    pb = mat_t_vec(self.imu_R, [plane[i] - self.imu_P[i] for i in range(3)])
    self.kf_intercept = [pb[1], pb[2], t]
    self.kf_sigma = [sy, sz, st]

  # ------------------------------------------------------------------ observation + action
  def frame(self, s, pinned=None):
    f = np.zeros(FRAME, dtype=np.float32)
    f[0:3] = pinned["gyro"] if pinned else s["gyro"]
    f[3:6] = pinned["grav"] if pinned else mat_t_vec(s["R"], [0, 0, -1])
    f[6:28] = np.asarray(s["q"], dtype=np.float64) - self.default_pos
    f[28:50] = s["dq"]
    f[50:72] = self.last_action
    f[72:75] = [self.kf_sigma[0] / 0.3, self.kf_sigma[1] / 0.3, self.kf_sigma[2] / 0.2]
    f[75:78] = self.kf_intercept
    return f

  def observe(self, s, pinned=None):
    fr = self.frame(s, pinned)
    off = 0
    for t, w in enumerate(TERMS):
      h = self.hist[t]
      if not self.hist_init:
        h[:] = np.tile(fr[off:off + w], HIST)
      else:
        h[:-w] = h[w:].copy()
        h[-w:] = fr[off:off + w]
      off += w
    self.hist_init = True
    self.obs[:] = np.concatenate(self.hist)
    self.last_frame = fr
    return self.obs

  def act(self):
    a = self.policy(self.obs)
    self.last_action[:] = a
    return self.last_action.copy()


class OnnxPolicy:
  def __init__(self, path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    self.inp = self.sess.get_inputs()[0].name
    self.out = self.sess.get_outputs()[0].name  # 'action' (goalkeeper, static get-up) / 'actions' (DAgger student)

  def __call__(self, obs):
    return self.sess.run([self.out], {self.inp: obs.reshape(1, -1).astype(np.float32)})[0][0]
