import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from builtin_interfaces.msg import Duration

CTRL_JOINTS = ['joint1','joint2','joint3','joint4','joint5','joint6']

class MoveJoint2Traj(Node):
    def __init__(self):
        super().__init__('move_joint2_traj')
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

        self.started = True
        self.timer.cancel()

        q0 = [name_to_pos[j] for j in CTRL_JOINTS]
        j2 = CTRL_JOINTS.index('joint2')

        self.get_logger().info(f'Controller joints: {CTRL_JOINTS}')
        self.get_logger().info(f'Initial q ordered: {q0}')

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = CTRL_JOINTS

        offsets = [0.0, -0.20, -0.40, -0.20, 0.0, 0.20, 0.0]
        times   = [0.0,  4.0,   8.0,  12.0, 16.0, 20.0, 24.0]

        for off, t in zip(offsets, times):
            p = JointTrajectoryPoint()
            q = q0.copy()
            q[j2] = q0[j2] + off
            p.positions = q
            p.velocities = [0.0] * 6
            p.time_from_start = Duration(sec=int(t), nanosec=0)
            goal.trajectory.points.append(p)

        self.get_logger().info('Waiting for action server...')
        self.client.wait_for_server()

        self.get_logger().info('Sending trajectory...')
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
    node = MoveJoint2Traj()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
