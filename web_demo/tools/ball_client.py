"""Send LiDAR ball detections to the K1 web demo (stdlib only).

The demo server (``npm run serve``) listens on UDP :9870 and relays every message to the page.
One datagram per detection:

    {"t": <capture time in seconds, any monotonic clock>, "p": [x, y, z]}

``p`` is the ball centre in the *field frame*: origin = the robot's home spot on the ground,
+x pointing from the goal towards the thrower, +z up, metres. Apply the LiDAR extrinsics before
sending (``T_field_lidar`` below). Send every detection, including while the ball is still in
the hand - the page finds the release itself and only feeds the free-flight part to the Kalman
filter. Use the capture timestamp, not the send time, so processing latency does not distort the
velocity estimate.

    from ball_client import BallSender
    tx = BallSender("127.0.0.1", 9870, T_field_lidar=T)   # 4x4 (nested lists), optional
    tx.send(p_lidar, t=stamp)                              # p in the LiDAR frame if T is given

Quick check without a LiDAR:  python3 ball_client.py --demo   (a ball held, then thrown)
"""
import argparse
import json

import socket
import time


class BallSender:
    def __init__(self, host="127.0.0.1", port=9870, T_field_lidar=None):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.T = T_field_lidar

    def _to_field(self, p):
        if self.T is None:
            return [float(v) for v in p]
        T = self.T
        return [T[r][0] * p[0] + T[r][1] * p[1] + T[r][2] * p[2] + T[r][3] for r in range(3)]

    def send(self, p, t=None):
        """p: ball centre (LiDAR frame if T_field_lidar was given, else field frame); t: capture time [s]."""
        msg = {"t": time.monotonic() if t is None else float(t), "p": [round(v, 4) for v in self._to_field(p)]}
        self.sock.sendto(json.dumps(msg).encode(), self.addr)

    def reset(self):
        """Optional: tell the page a new throw starts (it also resets by itself after a 0.6 s gap)."""
        self.sock.sendto(b'{"type": "reset"}', self.addr)


def _demo(tx, rate=20.0):
    """Hold 0.6 s, accelerate in the hand 0.2 s, release towards (0.1, 0.4, 0.6) in 0.9 s."""
    g, x0, y0, z0, T, push = 9.81, 4.0, 0.0, 1.3, 0.9, 0.2
    v = [(0.1 - x0) / T, (0.4 - y0) / T, (0.6 - z0 + 0.5 * g * T * T) / T]
    t0, dt = time.monotonic(), 1.0 / rate
    k = 0
    while True:
        t = k * dt
        if t < 0.6:
            s = 0.0
            p = [x0 - 0.5 * v[0] * push, y0 - 0.5 * v[1] * push, z0 - 0.5 * v[2] * push]
        elif t < 0.6 + push:  # constant acceleration from rest to v at the release point
            s = t - 0.6
            p = [x0 + v[i] * (s * s / (2 * push) - push / 2) for i in range(3)]
        else:
            s = t - 0.6 - push
            p = [x0 + v[0] * s, y0 + v[1] * s, z0 + v[2] * s - 0.5 * g * s * s]
            if p[0] < -1.2 or p[2] < 0.11:
                break
        while time.monotonic() < t0 + t:
            time.sleep(0.001)
        tx.send(p, t=t0 + t)
        k += 1
    print(f"sent {k} frames at {rate:.0f} Hz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--rate", type=float, default=20.0)
    a = ap.parse_args()
    if a.demo:
        _demo(BallSender(a.host, a.port), a.rate)
    else:
        print(__doc__)

