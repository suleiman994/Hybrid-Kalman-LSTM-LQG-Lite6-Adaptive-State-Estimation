import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

CTRL_JOINTS = ['joint1','joint2','joint3','joint4','joint5','joint6']

# absolute safe range for table experiment
J2_SAFE_MIN = -0.60
J2_SAFE_MAX =  0.25

class MoveJoint2SlowWide(Node):
    def __init__(self):
        super().__init__('move_joint2_slow_wide')
        self.js = None
        self.started = False

        self.sub = self.create_subscription(JointState, '/joint_states', self.js_cb, 10)
        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            '/lite6_traj_controller/follow_joint_trajectory'
        )
        self.timer = self.create_timer(1.0, self.start)

    def js_cb(self, msg):
        self.js = msg

    def start(self):
        if self.started:
            return

        if self.js is None:
            self.get_logger().info('Waiting for /joint_states...')
            return

        name_to_pos = dict(zip(self.js.name, self.js.position))
        missing = [j for j in CTRL_JOINTS if j not in name_to_pos]
        if missing:
            self.get_logger().error(f'Missing joints: {missing}')
            return

        q0 = [name_to_pos[j] for j in CTRL_JOINTS]
        j2 = CTRL_JOINTS.index('joint2')
        q2_0 = q0[j2]

        # slow wider trajectory, absolute target around current q2
        q2_targets = [
            q2_0,
            -0.20,
            -0.40,
            -0.55,
            -0.40,
            -0.10,
             0.20,
            -0.05
        ]

        times = [0, 6, 12, 18, 24, 30, 36, 42]

        for q2 in q2_targets:
            if not (J2_SAFE_MIN <= q2 <= J2_SAFE_MAX):
                self.get_logger().error(
                    f'Unsafe joint2 target {q2:.4f}; allowed [{J2_SAFE_MIN}, {J2_SAFE_MAX}]'
                )
                rclpy.shutdown()
                return

        self.started = True
        self.timer.cancel()

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = CTRL_JOINTS

        for q2, t in zip(q2_targets, times):
            p = JointTrajectoryPoint()
            q = q0.copy()
            q[j2] = q2
            p.positions = q
            p.velocities = [0.0] * 6
            p.time_from_start = Duration(sec=int(t), nanosec=0)
            goal.trajectory.points.append(p)

        self.get_logger().info(f'Initial joint2 = {q2_0:.4f}')
        self.get_logger().info(f'Joint2 targets = {q2_targets}')
        self.get_logger().info('Waiting for action server...')
        self.client.wait_for_server()

        self.get_logger().info('Sending SLOW WIDE Joint2 trajectory...')
        fut = self.client.send_goal_async(goal)
        fut.add_done_callback(self.goal_cb)

    def goal_cb(self, future):
        gh = future.result()
        if not gh.accepted:
            self.get_logger().error('Goal rejected')
            rclpy.shutdown()
            return
        self.get_logger().info('Goal accepted')
        rf = gh.get_result_async()
        rf.add_done_callback(self.result_cb)

    def result_cb(self, future):
        self.get_logger().info('Trajectory finished')
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = MoveJoint2SlowWide()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
