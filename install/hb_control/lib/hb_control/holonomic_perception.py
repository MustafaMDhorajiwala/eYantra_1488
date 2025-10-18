#!/usr/bin/env python3
"""
This Python file runs a ROS 2 node named localization_node which publishes the position of crates and a holonomic drive robot.
This node subscribes to the following topics:
 SUBSCRIPTIONS
 /camera/image_raw
 /camera/camera_info
 /crates_pose
 /bot_pose
"""
import math
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from hb_interfaces.msg import Pose2D, Poses2D

class PoseDetector(Node):
    def __init__(self):
        super().__init__('localization_node')
        
        # Initialize CvBridge for image conversion
        self.bridge = CvBridge()
        
        # ---------- PARAMETERS ----------
        self.crates_marker_length = 0.05  # Set marker size in meters
        self.bots_marker_length = 0.05    # Set bot marker size in meters
        self.aruco_dict_name = 'DICT_4X4_50'  # Choose ArUco dictionary
        
        # ---------- TOPICS ----------
        self.image_sub = self.create_subscription(Image, "/camera/image_raw", self.image_callback, 10)
        self.crate_poses_pub = self.create_publisher(Poses2D, '/crate_pose', 10)
        self.bot_poses_pub = self.create_publisher(Poses2D, '/bot_pose', 10)
        
        # ---------- CAMERA PARAMETERS ----------
        self.camera_matrix = None  # load camera intrinsics (3x3 matrix)
        self.dist_coeffs = None    # load distortion coefficients (1x5 array)
        
        # ---------- IMAGE MATRICES ----------
        self.pixel_matrix = []  # derive pixel points matrix [[x1,y1], [x2,y2], ...]
        self.world_matrix = []  # derive world points matrix [[x1,y1], [x2,y2], ...]
        self.H_matrix = None    # compute homography matrix using cv2.findHomography
        
        # ---------- ARUCO SETUP ----------
        # Initialize ArUco detector
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        try:
            self.aruco_params = cv2.aruco.DetectorParameters()
        except AttributeError:
            self.aruco_params = cv2.aruco.DetectorParameters_create()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        
        # Classification sets
        self.corner_ids = {1, 3, 5, 7}
        # Pass the bot IDs via ROS param; default now includes 9
        self.declare_parameter('bot_ids', [9])
        self.bot_ids = set(self.get_parameter('bot_ids').value)
        self.get_logger().info(f'Bot IDs (param): {sorted(self.bot_ids)}')
        
        self.get_logger().info('PoseDetector initialized')
        self.visualize = True  # set False for headless runs

    def pixel_to_world(self, pixel_x, pixel_y):
        """
        - Calculate the H_matrix using: use cv2.findHomography
        - Convert the pixel coordinates into real world coordinates using: cv2.perspectiveTransform(src_pts, self.H_matrix)
        """
        # Implement pixel to world coordinate conversion
        # Step 1: Ensure H_matrix is computed
        if self.H_matrix is None:
            return None, None
        # Step 2: Create pixel point in correct format for cv2.perspectiveTransform
        src = np.array([[[float(pixel_x), float(pixel_y)]]], dtype=np.float32)
        # Step 3: Apply transformation and return world coordinates
        dst = cv2.perspectiveTransform(src, self.H_matrix)
        x_w, y_w = float(dst[0, 0, 0]), float(dst[0, 0, 1])
        return x_w, y_w

    def image_callback(self, msg):
        """
        Callback function for the image subscriber.
        Main Steps:
        1) Convert ROS Image -> cv image using CvBridge
        2) Undistort the image using camera intrinsics
        3) Detect all the markers in the world (cv2.aruco.drawDetectedMarkers)
        4) Derive the Pixel Matrix and the World Matrix using Corner Markers
        5) Compute the Homography Matrix (cv2.findHomography)
        5) Convert center pixel of crates marker and bot markers to world coordinates
        6) Using OpenCV calculate the w angle of each marker (cv2.aruco.estimatePoseSingleMarkers)
        7) Convert the w angle as per the new coordinate system
        8) Publish the bot pose and crate poses using the given custom message type
        """
        try:
            # Step 1: Convert ROS Image -> cv image using CvBridge
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Step 2: Undistort the image using camera intrinsics (skip if not available)
            undistorted_image = frame  # placeholder (no camera_info in this template)
            gray = cv2.cvtColor(undistorted_image, cv2.COLOR_BGR2GRAY)
            
            # Step 3: Detect all the markers in the world
            corners, ids, _ = self.detector.detectMarkers(gray)
            if ids is None or len(ids) == 0:
                return
            ids = ids.flatten().astype(int)
            cv2.aruco.drawDetectedMarkers(undistorted_image, corners, ids)
            
            # Build convenience map id -> corners (4x2)
            id_to_corners = {int(i): c.reshape(-1, 2) for i, c in zip(ids, corners)}
            
            # Step 4: Derive the Pixel Matrix and the World Matrix using Corner Markers
            corner_ids = list(self.corner_ids)
            found = []
            for cid in corner_ids:
                if cid in id_to_corners:
                    cxy = id_to_corners[cid].mean(axis=0)  # center of marker
                    found.append(cxy)
            if len(found) == 4:
                pts = np.array(found, dtype=np.float32)
                # order: TL, TR, BR, BL by image geometry
                idx = np.argsort(pts[:, 1])  # sort by y (top 2, bottom 2)
                top = pts[idx[:2]]
                bottom = pts[idx[2:]]
                tl = top[np.argmin(top[:, 0])]
                tr = top[np.argmax(top[:, 0])]
                bl = bottom[np.argmin(bottom[:, 0])]
                br = bottom[np.argmax(bottom[:, 0])]
                self.pixel_matrix = np.array([tl, tr, br, bl], dtype=np.float32)
                # world in millimeters (origin top-left; +x right; +y down)
                W = 2438.4
                H = 2438.4
                self.world_matrix = np.array([[0.0, 0.0],
                                              [W,   0.0],
                                              [W,     H],
                                              [0.0,   H]], dtype=np.float32)
                # Step 5: Compute the Homography Matrix
                self.H_matrix, _ = cv2.findHomography(self.pixel_matrix, self.world_matrix, 0)
            
            if self.H_matrix is None:
                return
            
            # Step 6 & 7: Convert detections (except arena corners) and compute w
            bot_poses = []
            crate_poses = []
            for mid in ids:
                if mid in self.corner_ids:
                    continue
                pts_px = id_to_corners[mid]  # (4,2) order TL,TR,BR,BL
                center_px = pts_px.mean(axis=0)
                x_w, y_w = self.pixel_to_world(center_px[0], center_px[1])
                if x_w is None:
                    continue
                # Orientation from TL->TR edge after perspective transform
                p0 = np.array(self.pixel_to_world(pts_px[0, 0], pts_px[0, 1]))
                p1 = np.array(self.pixel_to_world(pts_px[1, 0], pts_px[1, 1]))
                if None in p0 or None in p1:
                    continue
                v = p1 - p0  # dx, dy in world frame (y down)
                w_deg = (math.degrees(math.atan2(v[1], v[0])) + 360.0) % 360.0
                
                pose = {'id': int(mid), 'x': float(x_w), 'y': float(y_w), 'w': float(w_deg)}
                
                # Classify using explicit bot IDs; all other non-corner markers are crates
                if mid in self.bot_ids:
                    bot_poses.append(pose)
                else:
                    crate_poses.append(pose)
            
            # Step 8: Separate and publish poses
            self.publish_crate_poses(crate_poses)
            self.publish_bot_poses(bot_poses)

            # ---- Minimal visualization ----
            if self.visualize:
                # draw world pose text for each detection (non-corner)
                for p in crate_poses + bot_poses:
                    # project world text near the marker center (use original center_px again)
                    pts_px = id_to_corners[p['id']].mean(axis=0).astype(int)
                    txt = f"id:{p['id']} x:{p['x']:.1f} y:{p['y']:.1f} w:{p['w']:.1f}"
                    cv2.putText(undistorted_image, txt, (pts_px[0]-20, pts_px[1]-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,0), 1, cv2.LINE_AA)
                    cv2.circle(undistorted_image, tuple(pts_px), 2, (255,0,0), -1)
                cv2.imshow("HB Pose Estimation", undistorted_image)
                cv2.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f'Error processing image: {str(e)}')

    def publish_crate_poses(self, poses):
        """
        - Convert python pose dictionary -> message (Poses2D)
        - self.crate_poses_pub.publish(msg)
        """
        # Create Poses2D message
        msg = Poses2D()
        for p in poses:
            pose = Pose2D()
            pose.id = int(p['id'])
            pose.x = float(p['x'])     # mm
            pose.y = float(p['y'])     # mm
            pose.w = float(p['w']) # degrees per spec
            msg.poses.append(pose)
        # Publish the message
        self.crate_poses_pub.publish(msg)

    def publish_bot_poses(self, poses):
        """
        - Convert python pose dictionary -> message (Poses2D)
        - self.bot_poses_pub.publish(msg)
        """
        # Create Poses2D message
        msg = Poses2D()
        for p in poses:
            pose = Pose2D()
            pose.id = int(p['id'])
            pose.x = float(p['x'])     # mm
            pose.y = float(p['y'])     # mm
            pose.w = float(p['w']) # degrees per spec
            msg.poses.append(pose)
        # Publish the message
        self.bot_poses_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    pose_detector = PoseDetector()
    try:
        rclpy.spin(pose_detector)
    except KeyboardInterrupt:
        pass
    finally:
        pose_detector.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()