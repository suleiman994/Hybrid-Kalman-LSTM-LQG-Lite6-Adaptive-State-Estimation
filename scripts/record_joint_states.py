import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import csv, os, time

JOINTS = ['joint1','joint2','joint3','joint4','joint5','joint6']

class JointRecorder(Node):
    def __init__(self):
        super().__init__('record_joint_states')
        self.declare_parameter('topic', '/joint_states')
        self.declare_parameter('duration', 60.0)
        self.declare_parameter('output', os.path.expanduser('~/lite6_joint_data.csv'))

        self.topic = self.get_parameter('topic').value
        self.duration = float(self.get_parameter('duration').value)
        self.output = self.get_parameter('output').value

        self.t0 = None
        self.file = open(self.output, 'w', newline='')
        self.writer = csv.writer(self.file)

        self.writer.writerow(
            ['t'] +
            [f'{j}_pos' for j in JOINTS] +
            [f'{j}_vel' for j in JOINTS]
        )

        self.sub = self.create_subscription(JointState, self.topic, self.cb, 10)
        self.get_logger().info(f'Recording {self.topic} -> {self.output}')

    def cb(self, msg):
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0

        if t > self.duration:
            self.get_logger().info('Done.')
            self.file.close()
            rclpy.shutdown()
            return

        name_to_pos = dict(zip(msg.name, msg.position))
        name_to_vel = dict(zip(msg.name, msg.velocity)) if len(msg.velocity) == len(msg.name) else {}

        pos = [name_to_pos.get(j, float('nan')) for j in JOINTS]
        vel = [name_to_vel.get(j, float('nan')) for j in JOINTS]

        self.writer.writerow([t] + pos + vel)

def main(args=None):
    rclpy.init(args=args)
    node = JointRecorder()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
