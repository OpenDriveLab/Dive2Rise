#!/usr/bin/env python3
"""Publish synthetic JT128 point clouds (sensor_msgs/PointCloud2 on /lidar_points, frame hesai_lidar)
containing a bright ball being held, accelerated in the hand and thrown, plus dull ground/clutter.
Used to test jt128_web_ball_node.py end to end without the LiDAR. Truth (ball centre in the field
frame, per published frame) is written to --truth as JSONL.

The ball is placed in the field frame, mapped to Trunk with the same home/height parameters as the
node, then to the LiDAR frame with the perception package's own inverse transform; only the half of
the sphere facing the LiDAR is sampled (that is all a real scan sees).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jt128_web_ball_node import DEFAULT_PERCEPTION, _extractor_argv, load_perception  # noqa: E402


def throw_path(rng, rate):
    """Yield (t, p_f) at `rate` Hz: hold 0.6 s, back-swing 0.3 s, hand acceleration 0.2 s, ballistic
    flight (with drag) until the ball passes the goal line / hits the ground."""
    g, k_drag = 9.81, 0.012
    x0, y0, z0 = rng.uniform(3.5, 5.0), rng.uniform(-0.6, 0.6), rng.uniform(1.1, 1.5)
    ty, tz = rng.uniform(-1.0, 1.0), rng.uniform(0.3, 0.9)  # target on the save plane x_f = 0
    T = rng.uniform(0.7, 1.0)
    v = np.array([(0.0 - x0) / T, (ty - y0) / T, (tz - z0 + 0.5 * g * T * T) / T])
    push, back = 0.2, 0.3
    rel = np.array([x0, y0, z0])
    start = rel - 0.5 * v * push  # constant acceleration from rest reaches v at rel
    dt = 1.0 / rate
    t = 0.0
    p, vel = None, None
    while True:
        if t < 0.6:
            q = start + np.array([0.0, 0.0, 0.0])
        elif t < 0.6 + back:  # pull back 0.25 m and down 0.15 m, then return
            s = math.sin(math.pi * (t - 0.6) / back)
            q = start + np.array([0.25 * s, 0.0, -0.15 * s])
        elif t < 0.6 + back + push:
            s = t - 0.6 - back
            q = start + v * (s * s / (2 * push))
        else:
            if p is None:
                p, vel = rel.copy(), v.copy()
                tf = 0.6 + back + push
            while tf < t - 1e-9:  # integrate flight with 1 ms steps
                h = min(1e-3, t - tf)
                a = np.array([0, 0, -g]) - k_drag * np.linalg.norm(vel) * vel
                vel = vel + a * h
                p = p + vel * h
                tf += h
            q = p.copy()
            if q[0] < -1.0 or q[2] < 0.115:
                return
        yield t, q
        t += dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perception-dir", default=os.environ.get("JT128_PERCEPTION_DIR", DEFAULT_PERCEPTION))
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--throws", type=int, default=3)
    ap.add_argument("--gap", type=float, default=12.0, help="seconds between throws (robot must save, get up, walk back)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.01, help="per-point range noise [m]")
    ap.add_argument("--home-x-b", type=float, default=0.56)
    ap.add_argument("--home-y-b", type=float, default=0.0)
    ap.add_argument("--lidar-height", type=float, default=1.79)
    ap.add_argument("--truth", default="/tmp/fake_jt128_truth.jsonl")
    a = ap.parse_args()

    lbe = load_perception(a.perception_dir)
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2, PointField

    sys.argv = [sys.argv[0], *_extractor_argv()]
    cfg = lbe.parse_args()
    ex = lbe.LidarBallExtractor(cfg)
    R = cfg.ball_radius_m
    rng = np.random.default_rng(a.seed)

    def f_to_b(p):
        return np.array([p[0] + a.home_x_b, p[1] + a.home_y_b, p[2] - a.lidar_height])

    # dull static clutter: ground patch in front of the LiDAR + a "goal frame" (Trunk frame)
    gx, gy = np.meshgrid(np.arange(0.3, 6.0, 0.08), np.arange(-2.0, 2.0, 0.08))
    ground = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, -a.lidar_height)], 1)
    post = np.concatenate([np.stack([np.full(30, -0.04), np.full(30, s * 1.4), np.linspace(-a.lidar_height, -0.39, 30)], 1)
                           for s in (-1, 1)])
    clutter_b = np.concatenate([ground, post]).astype(np.float32)
    clutter_l = ex.points_body_to_lidar(clutter_b)
    clutter_i = rng.uniform(5, 60, len(clutter_l)).astype(np.float32)

    def ball_points(c_b):
        sensor = ex.lidar_origin_b.astype(np.float64)
        d = c_b - sensor
        rng_m = np.linalg.norm(d)
        n = int(np.clip(900.0 / max(rng_m, 0.5) ** 2, 6, 400))  # fewer returns far away
        u = rng.normal(size=(n * 3, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u = u[(u @ (-d / rng_m)) > 0.15][:n]  # visible hemisphere only
        pts = c_b + R * u
        ray = pts - sensor
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        pts = pts + ray * rng.normal(0, a.sigma, (len(pts), 1))
        return pts.astype(np.float32)

    fields = [PointField(name=nm, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, nm in enumerate("xyz")]
    fields.append(PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1))

    rclpy.init()
    node = Node("fake_jt128_cloud")
    pub = node.create_publisher(PointCloud2, "/lidar_points", 5)
    truth = open(a.truth, "w")
    time.sleep(1.0)

    def publish(c_f):
        pts_l, inten = clutter_l, clutter_i
        if c_f is not None:
            bl = ex.points_body_to_lidar(ball_points(f_to_b(c_f)))
            pts_l = np.concatenate([clutter_l, bl])
            inten = np.concatenate([clutter_i, rng.uniform(150, 255, len(bl)).astype(np.float32)])
        cloud = np.concatenate([pts_l, inten[:, None]], 1).astype(np.float32)
        msg = PointCloud2()
        now = node.get_clock().now().to_msg()
        msg.header.stamp = now
        msg.header.frame_id = "hesai_lidar"
        msg.height, msg.width = 1, len(cloud)
        msg.fields, msg.is_bigendian, msg.point_step = fields, False, 16
        msg.row_step, msg.is_dense, msg.data = 16 * len(cloud), True, cloud.tobytes()
        pub.publish(msg)
        if c_f is not None:
            truth.write(json.dumps({"t": now.sec + now.nanosec * 1e-9, "p": [round(float(v), 4) for v in c_f]}) + "\n")
            truth.flush()

    dt = 1.0 / a.rate
    for k in range(a.throws):
        w0 = time.monotonic()
        n = 0
        for t, c in throw_path(rng, a.rate):
            while time.monotonic() < w0 + t:
                time.sleep(0.0005)
            publish(c)
            n += 1
        print(f"throw {k + 1}/{a.throws}: {n} frames", flush=True)
        w1 = time.monotonic()
        while time.monotonic() < w1 + a.gap:  # empty frames between throws
            publish(None)
            time.sleep(dt)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
