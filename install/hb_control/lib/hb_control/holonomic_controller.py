#!/usr/bin/env python3

'''
This Python file runs a ROS 2 node of name holonomic_pid_controller which holds the position of a holonomic robot
and drives it through a series of predefined goals using PID controllers on [x, y, θ].
'''

# ---------------------- Import Required Libraries ----------------------------
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from hb_interfaces.msg import Poses2D  # Import custom message type
import numpy as np
import math
import time


# ---------------------- PID Controller Class --------------------------------
class PID:
    def __init__(self, kp, ki, kd, max_out=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        self.prev_error = error
        output = np.clip(output, -self.max_out, self.max_out)
        return output
    
    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0


# ---------------------- Main Node Class -------------------------------------
class HolonomicPIDController(Node):
    def __init__(self):
        super().__init__('holonomic_pid_controller')

        self.bot_id = 9
        self.current_pose = None
        self.goal_index = 0
        self.last_time = self.get_clock().now()
        self.position_threshold = 2.0
        self.angle_threshold = 10.0
        self.max_vel = 20.0
        self.max_angular_vel = 0.8
        self.wheel_radius = 0.05
        self.robot_radius = 0.15

        self.goals = [
            (820, 920, 0),
            (820, 1520, 0),
            (1620, 1520, 0),
            (1620, 920, 0),
            (820, 920, 0),
        ]

        self.pid_params = {
            'x': {'kp': 1.0, 'ki': 0.002, 'kd': 0.03, 'max_out': self.max_vel},
            'y': {'kp': 1.0, 'ki': 0.002, 'kd': 0.03, 'max_out': self.max_vel},
            'theta': {'kp': 0.001, 'ki': 0.0005, 'kd': 0.003, 'max_out': self.max_angular_vel*0.7}
        }

        self.pid_x = PID(**self.pid_params['x'])
        self.pid_y = PID(**self.pid_params['y'])
        self.pid_theta = PID(**self.pid_params['theta'])

        self.pose_sub = self.create_subscription(
            Poses2D,
            '/bot_pose',
            self.pose_cb,
            10
        )
        
        self.publisher = self.create_publisher(
            Float64MultiArray, 
            '/forward_velocity_controller/commands', 
            10
        )
        
        self.timer = self.create_timer(0.03, self.control_cb)

        self.get_logger().info(f'Holonomic PID Controller started.')
        self.get_logger().info(f'Bot ID: {self.bot_id}')
        self.get_logger().info(f'Goals: {self.goals}')


    def pose_cb(self, msg):
        for pose in msg.poses:
            if pose.id == self.bot_id:
                if self.current_pose is None:
                    self.get_logger().info('First bot pose received. Starting control loop.')
                self.current_pose = [pose.x, pose.y, pose.w]
                break


    def body_to_wheel_velocities(self, vx_body, vy_body, omega):
        theta0 = math.radians(150) #Left wheel
        theta1 = math.radians(30) #Right wheel
        theta2 = math.radians(270) #rear wheel
        
        v0 = (1/self.wheel_radius) * (
            -math.sin(theta0) * vx_body + 
             math.cos(theta0) * vy_body + 
             self.robot_radius * omega
        )
        v1 = (1/self.wheel_radius) * (
            -math.sin(theta1) * vx_body + 
             math.cos(theta1) * vy_body + 
             self.robot_radius * omega
        )
        v2 = (1/self.wheel_radius) * (
            -math.sin(theta2) * vx_body + 
             math.cos(theta2) * vy_body + 
             self.robot_radius * omega
        )
        return [v0, v1, v2]


    def control_cb(self):
        if self.current_pose is None:
            self.get_logger().warn('Waiting for bot pose...', throttle_duration_sec=2.0)
            return
        
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        if dt <= 0:
            return
        self.last_time = now

        x_current, y_current, theta_current = self.current_pose

        theta_current = theta_current % 360.0
        if abs(theta_current - 360.0) < 1e-6:
            theta_current = 0.0

        theta_current_rad = math.radians(theta_current)


        x_goal, y_goal, theta_goal = self.goals[self.goal_index]
        theta_goal_rad = math.radians(theta_goal)
        
        error_x_world = x_goal - x_current
        error_y_world = y_goal - y_current
     
        error_theta = theta_goal_rad - theta_current_rad
        error_theta = math.atan2(math.sin(error_theta), math.cos(error_theta))
        
        error_x_body = (math.cos(theta_current_rad) * error_x_world +
                math.sin(theta_current_rad) * error_y_world)
        error_y_body = (math.sin(theta_current_rad) * error_x_world -
                math.cos(theta_current_rad) * error_y_world)

        
        error_x_body_m = error_x_body / 1000.0
        error_y_body_m = error_y_body / 1000.0
        
        vx_body = self.pid_x.compute(error_x_body_m, dt)
        vy_body = self.pid_y.compute(error_y_body_m, dt)
        omega = self.pid_theta.compute(error_theta, dt)
        
        wheel_vel = self.body_to_wheel_velocities(vx_body, vy_body, omega)
        max_wheel_vel = 15.0
        wheel_vel = np.clip(wheel_vel, -max_wheel_vel, max_wheel_vel)
        self.publish_wheel_velocities(wheel_vel)


        position_error = math.sqrt(error_x_world**2 + error_y_world**2)
        angle_error_deg = abs(math.degrees(error_theta))
    
        if position_error < self.position_threshold and angle_error_deg < self.angle_threshold:
            if self.goal_index == len(self.goals)+1:
                return("All goals reached.")
            else:
                self.get_logger().info(f'Goal {self.goal_index + 1}/{len(self.goals)} reached: {self.goals[self.goal_index]}')
                time.sleep(5)
                self.goal_index += 1
                self.pid_x.reset()
                self.pid_y.reset()
                self.pid_theta.reset()
                if self.goal_index < len(self.goals):
                    self.get_logger().info(f'Moving to goal {self.goal_index + 1}: {self.goals[self.goal_index]}')


    def publish_wheel_velocities(self, wheel_vel):
        msg = Float64MultiArray()
        msg.data = np.array(wheel_vel).tolist()
        self.publisher.publish(msg)


# ---------------------- Main Function -------------------------------------
def main(args=None):
    rclpy.init(args=args)
    controller = HolonomicPIDController()
    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        controller.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
