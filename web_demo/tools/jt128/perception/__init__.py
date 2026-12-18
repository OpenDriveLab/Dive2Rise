"""Bundled copy of the LiDAR ball extractor (originally package tasks.goalkeeper.onboard_perception).

jt128_web_ball_node.py only uses lidar_ball_extractor_node: LidarBallExtractor (extract,
points_lidar_to_body), parse_args and pointcloud2_to_xyz_intensity. ball_tracker / ball_state are kept
because the module imports them (its own KF and ROS node are not used by the web chain).
"""
