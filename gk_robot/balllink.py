"""External ball measurements (LiDAR) -> release detection -> Kalman filter.

Line-by-line port of web_demo/public/js/balllink.js (BALL_CFG, fitBallistic, BallKF, interceptOf,
BallTrack without the display-only 'naive' comparison filter). See that file for the method:
  search  newest >= minPts points covering >= minSpan s: known-gravity ballistic LS fit, chi2 test,
          approach speed / distance / time-to-plane tests; extend backwards, drop `guard` oldest
          points, KF initialised from the fit (LS covariance x pInflate). Earlier points = 'hand'.
  flight  timestamped predict / correct; NIS gate, `nisCount` in a row = manoeuvre -> search again.
  done    past the goal.
Field frame (robot home on the ground, +x towards the thrower, +z up), seconds on the local clock.
Parity with the JS: gk_robot/check_balllink_parity.py.
"""
from __future__ import annotations

import math

import numpy as np

BALL_CFG = dict(
  sigma=0.03, g=9.81, minPts=4, minSpan=0.12, maxBack=12, guard=1, pInflate=4.0, chi2K=3.0,
  pointGate=3.0, vMinApproach=1.5, minX=1.0, catchX=0.1, maxTStar=2.5,
  qPos=1e-6, qVel=1e-4, qDt=0.02, nisGate=16.3, nisCount=2, gapReset=0.6, endX=-1.0, keep=240,
)


def fit_ballistic(pts, t_ref, sigma, g=9.81):
  """pts: list of (t, p). Returns dict(mu (6,), P (6, 6), chi2, dof, res) or None."""
  n = len(pts)
  S1 = St = Stt = 0.0
  Sy = [0.0, 0.0, 0.0]
  Sty = [0.0, 0.0, 0.0]
  ys = []
  for t, p in pts:
    tau = t - t_ref
    S1 += 1
    St += tau
    Stt += tau * tau
    y = (p[0], p[1], p[2] + 0.5 * g * tau * tau)
    for k in range(3):
      Sy[k] += y[k]
      Sty[k] += tau * y[k]
    ys.append((tau, y))
  det = S1 * Stt - St * St
  if n < 2 or det < 1e-12:
    return None
  mu = np.zeros(6)
  for k in range(3):
    mu[3 + k] = (S1 * Sty[k] - St * Sy[k]) / det
    mu[k] = (Sy[k] - mu[3 + k] * St) / S1
  chi2 = 0.0
  res = []
  for tau, y in ys:
    m = 0.0
    for k in range(3):
      r = y[k] - (mu[k] + mu[3 + k] * tau)
      chi2 += (r * r) / (sigma * sigma)
      m = max(m, abs(r))
    res.append(m)
  s2 = sigma * sigma
  P = np.zeros((6, 6))
  for k in range(3):
    P[k, k] = (s2 * Stt) / det
    P[k, 3 + k] = P[3 + k, k] = (-s2 * St) / det
    P[3 + k, 3 + k] = (s2 * S1) / det
  return dict(mu=mu, P=P, chi2=chi2, dof=3 * (n - 2), res=res)


class BallKF:
  def __init__(self, cfg=BALL_CFG):
    self.cfg = cfg
    self.ready = False

  def init(self, t, mu, P):
    self.t = t
    self.mu = np.array(mu, dtype=np.float64)
    self.P = np.array(P, dtype=np.float64).reshape(6, 6)
    self.ready = True

  @staticmethod
  def propagate(mu0, P0, dt, cfg):
    g = cfg["g"]
    mu = mu0.copy()
    mu[0:3] += mu[3:6] * dt
    mu[2] += -0.5 * g * dt * dt
    mu[5] += -g * dt
    A = np.eye(6)
    A[0:3, 3:6] = np.eye(3) * dt
    P = A @ P0 @ A.T
    s = max(dt, 0) / cfg["qDt"]
    for i in range(3):
      P[i, i] += cfg["qPos"] * s
      P[3 + i, 3 + i] += cfg["qVel"] * s
    return mu, P

  def predict(self, t):
    if t <= self.t:
      return
    self.mu, self.P = BallKF.propagate(self.mu, self.P, t - self.t, self.cfg)
    self.t = t

  def peek(self, t):
    if not self.ready:
      return None
    return BallKF.propagate(self.mu, self.P, max(t - self.t, 0), self.cfg)

  def nis(self, meas, r2):
    S = self.P[0:3, 0:3] + np.eye(3) * r2
    e = np.asarray(meas) - self.mu[0:3]
    return float(e @ np.linalg.inv(S) @ e)

  def correct(self, meas, r2):
    S = self.P[0:3, 0:3] + np.eye(3) * r2
    K = self.P[:, 0:3] @ np.linalg.inv(S)
    e = np.asarray(meas) - self.mu[0:3]
    self.mu = self.mu + K @ e
    self.P = self.P - K @ self.P[0:3, :]


def intercept_of(mu, P, catch_x=BALL_CFG["catchX"], g=9.81):
  vx = mu[3]
  if not vx < -0.1:
    return None
  t = min(max((catch_x - mu[0]) / vx, 0), 2)
  y = mu[1] + mu[4] * t
  z = mu[2] + mu[5] * t - 0.5 * g * t * t
  dzdt = mu[5] - g * t
  J = np.array([
    [-1 / vx, 0, 0, (catch_x - mu[0]) / (vx * vx), 0, 0],
    [-mu[4] / vx, 1, 0, (mu[4] * t) / vx, t, 0],
    [-dzdt / vx, 0, 1, (dzdt * t) / vx, 0, t],
  ])
  sd = [math.sqrt(max(float(r @ P @ r), 1e-8)) for r in J]
  return dict(plane=[catch_x, y, z], sigma=[sd[1], sd[2], sd[0]], t=t)


def anchor_track(track, home_x):
  """Release / approach gates relative to where the robot stands (field x): the ball must be minX in
  front of the robot, the plane is catchX in front of it (core.plane_x)."""
  track.cfg["catchX"] = BALL_CFG["catchX"] + float(home_x)
  track.cfg["minX"] = BALL_CFG["minX"] + float(home_x)
  track.cfg["endX"] = BALL_CFG["endX"] + float(home_x)


class BallTrack:
  def __init__(self, cfg=BALL_CFG):
    self.cfg = dict(cfg)
    self.kf = BallKF(self.cfg)
    self.events = []
    self.stats = dict(points=0, hand=0, flight=0, outliers=0, releases=0, manoeuvres=0)
    self.track_id = 0
    self.reset()

  def reset(self):
    self.pts = []           # dicts {t, p, tag}
    self.phase = "idle"
    self.seg_start = 0
    self.last_t = None
    self.bad = 0
    self.kf.ready = False
    self.release = None
    self.track_id += 1

  def drain_events(self):
    e, self.events = self.events, []
    return e

  def latest(self):
    return self.pts[-1] if self.pts else None

  def add(self, t, p):
    c = self.cfg
    if self.last_t is not None and t - self.last_t > c["gapReset"]:
      self.reset()
    if self.last_t is not None and t <= self.last_t:
      return
    self.last_t = t
    self.stats["points"] += 1
    pt = dict(t=t, p=[float(p[0]), float(p[1]), float(p[2])], tag="hand")
    self.pts.append(pt)
    if len(self.pts) > c["keep"]:
      self.pts.pop(0)
      self.seg_start = max(0, self.seg_start - 1)
    if self.phase == "idle":
      self.phase = "search"
    if self.phase == "done":
      if p[0] > c["minX"]:
        self.phase = "search"
        self.seg_start = len(self.pts) - 1
        self.release = None
        self.kf.ready = False
      else:
        pt["tag"] = "post"
        return
    if self.phase == "search":
      self._search()
    elif self.phase == "flight":
      self._flight(pt)
    if pt["tag"] == "hand":
      self.stats["hand"] += 1

  def _accept(self, fit):
    if not fit:
      return False
    return fit["chi2"] <= fit["dof"] + self.cfg["chi2K"] * math.sqrt(2 * fit["dof"])

  def _fit(self, a, b, t_now):
    return fit_ballistic([(q["t"], q["p"]) for q in self.pts[a:b]], t_now, self.cfg["sigma"], self.cfg["g"])

  def _search(self):
    c, pts = self.cfg, self.pts
    n = len(pts)
    if n - self.seg_start < c["minPts"]:
      return
    t_now = pts[n - 1]["t"]
    w0 = n - c["minPts"]
    while w0 > self.seg_start and t_now - pts[w0]["t"] < c["minSpan"]:
      w0 -= 1
    if t_now - pts[w0]["t"] < c["minSpan"] - 1e-9:
      return
    fit = self._fit(w0, n, t_now)
    if not self._accept(fit):
      return
    mu = fit["mu"]
    if not (mu[3] < -c["vMinApproach"]) or not (mu[0] > c["minX"]):
      return
    ic = intercept_of(mu, fit["P"], c["catchX"], c["g"])
    if not ic or (c["catchX"] - mu[0]) / mu[3] > c["maxTStar"] or ic["plane"][2] < -0.5:
      return
    first, best = w0, fit
    while first - 1 >= self.seg_start and n - (first - 1) <= c["maxBack"]:
      f = self._fit(first - 1, n, t_now)
      if not self._accept(f) or f["res"][0] > c["pointGate"] * c["sigma"]:
        break
      first -= 1
      best = f
    g = min(c["guard"], max(0, n - first - 3))
    if g > 0:
      first += g
      best = self._fit(first, n, t_now)
    for i in range(first, n):
      pts[i]["tag"] = "flight"
    self.kf.init(t_now, best["mu"], best["P"] * c["pInflate"])
    self.phase = "flight"
    self.bad = 0
    prev = pts[first - 1]["t"] if first > 0 else None
    self.release = dict(t=pts[first]["t"], tLastHand=prev, tDetect=t_now, nPts=n - first, chi2=best["chi2"],
                        dof=best["dof"], p=best["mu"][0:3].tolist(), v=best["mu"][3:6].tolist(),
                        handPts=first - self.seg_start)
    self.stats["releases"] += 1
    self.stats["flight"] += n - first
    self.stats["hand"] -= n - first - 1
    self.events.append(dict(type="release", **self.release))

  def _flight(self, pt):
    c = self.cfg
    r2 = c["sigma"] * c["sigma"]
    self.kf.predict(pt["t"])
    nis = self.kf.nis(pt["p"], r2)
    if nis > c["nisGate"]:
      pt["tag"] = "outlier"
      self.stats["outliers"] += 1
      self.bad += 1
      if self.bad >= c["nisCount"]:
        i0 = len(self.pts) - self.bad
        for i in range(i0, len(self.pts)):
          self.pts[i]["tag"] = "hand"
        self.seg_start = i0
        self.phase = "search"
        self.kf.ready = False
        self.stats["manoeuvres"] += 1
        self.events.append(dict(type="manoeuvre", t=pt["t"], nis=nis))
        self._search()
      return
    self.bad = 0
    self.kf.correct(pt["p"], r2)
    pt["tag"] = "flight"
    self.stats["flight"] += 1
    if self.kf.mu[0] < c["endX"]:
      self.phase = "done"
      self.events.append(dict(type="done", t=pt["t"]))
