"""PC-only native CAN plant/chassis emulator. No ROS drive-command bypass."""
import json
from pathlib import Path
import socket
import struct
import subprocess
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from .isobus_can_mux import CAN_FRAME
from .pc_zqwl import open_configured
from .physical_can_guard import PhysicalTxGuard, temporary_tx_error
from .tracked_work_wire import (CounterLease, body_velocity, decode_drive, decode_work,
                               drive_feedback, mounted_work, plant_feedback, shredder_feedback, work_targets)


def open_physical(interface, serial):
    device = (Path('/sys/class/net')/interface/'device').resolve()
    if (device/'driver').resolve().name != 'gs_usb' or (device.parent/'serial').read_text().strip() != serial:
        raise ValueError('Unexpected PC physical USB-CAN identity')
    deadline = time.monotonic()+8.
    while True:
        link, = json.loads(subprocess.check_output(['ip', '-j', '-d', 'link', 'show', interface]))
        info = link['linkinfo']['info_data']
        if 'UP' not in link['flags'] or link['mtu'] != 16 or info['bittiming']['bitrate'] != 250000:
            raise ValueError('Tracked HIL requires classic CAN, 250 kbps and UP')
        if info['state'] == 'ERROR-ACTIVE': break
        if time.monotonic() >= deadline:
            raise ValueError('Tracked HIL CAN did not become ERROR-ACTIVE: '+info['state'])
        time.sleep(.1)
    bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW | socket.SOCK_NONBLOCK, socket.CAN_RAW)
    bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                   b''.join(struct.pack('=II', ident, 0xc00007ff) for ident in (0x514, 0x580)))
    bus.bind((interface,))
    return bus


class TrackedGazeboCanBridge(Node):
    def __init__(self):
        super().__init__('hil_tracked_gazebo_can_bridge')
        self.motion = self.declare_parameter('motion_authorized', False).value
        self.work = self.declare_parameter('work_authorized', False).value
        self.implement = self.declare_parameter('implement_kind', 'sprayer').value
        mounted_work((0, 0, 0), self.implement)
        interface = self.declare_parameter('can_interface', 'can0').value
        serial = self.declare_parameter('usb_serial', '003000224856511520343739').value
        self.open_bus = lambda: open_physical(interface, serial)
        self.bus = open_configured(250000, (0x514, 0x580), (0x532, 0x533, 0x534, 0x5b0, 0x5b2, 0x5b3, 0x5b4))
        self.tx_guard = None
        if self.bus is None:
            self.bus = self.open_bus()
            self.tx_guard = PhysicalTxGuard(interface, serial, 250000)
        self.drive_lease, self.work_lease = CounterLease(.5), CounterLease(.5)
        self.target = (0., 0., False)
        self.gears = (0, 0, 0)
        self.speed = self.yaw = 0.
        self.rpm = [0.] if self.implement == 'shredder' else [0., 0.]
        self.truth_at = self.motors_at = -float('inf')
        self.counter = 0
        self.rx = self.tx = self.rejected = 0
        self.last_feedback = self.last_work_feedback = self.last_status = 0.
        self.fault = ''
        self.recoverable_fault, self.awaiting_neutral = False, False
        self.fault_since, self.last_feedback_sent, self.errors = 0., 0., 0
        self.drive_pub = self.create_publisher(Twist, '/hil/actuator/cmd_vel', 1)
        self.work_pub = self.create_publisher(Float64MultiArray, '/hil/work/target_rpm', 1)
        self.status = self.create_publisher(String, '/hil/tracked_can/status', 1)
        self.create_subscription(Odometry, '/hil/ground_truth', self.truth, 5)
        self.create_subscription(JointState, '/hil/work/joint_states', self.motors, 5)
        self.add_on_set_parameters_callback(self.configure)
        self.create_timer(.01, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def configure(self, parameters):
        for parameter in parameters:
            if parameter.name in ('can_interface', 'usb_serial', 'implement_kind') and parameter.value != self.get_parameter(parameter.name).value:
                return SetParametersResult(successful=False, reason='Restart required for physical bus changes')
        for parameter in parameters:
            if parameter.name == 'motion_authorized':
                self.motion = bool(parameter.value)
                self.target = (0., 0., False)
                self.drive_lease = CounterLease(.5)
            if parameter.name == 'work_authorized':
                self.work = bool(parameter.value)
                self.gears = (0, 0, 0)
                self.work_lease = CounterLease(.5)
        return SetParametersResult(successful=True)

    def truth(self, msg):
        q, v, w = msg.pose.pose.orientation, msg.twist.twist.linear, msg.twist.twist.angular
        self.speed, self.yaw = body_velocity([q.x, q.y, q.z, q.w], [v.x, v.y, v.z], [w.x, w.y, w.z])
        self.truth_at = time.monotonic()

    def motors(self, msg):
        import math
        mapping = dict(zip(msg.name, msg.velocity))
        names = ('work_shredder_joint',) if self.implement == 'shredder' else ('work_fan_joint', 'work_pump_joint')
        if all(name in mapping and math.isfinite(mapping[name]) for name in names):
            self.rpm = [mapping[name] * 30 / math.pi for name in names]
            self.motors_at = time.monotonic()

    def send(self, identifier, payload):
        self.bus.send(CAN_FRAME.pack(identifier, 8, payload))
        if self.tx_guard is not None:
            self.tx_guard.sent()
        self.tx += 1

    def hold(self):
        self.drive_pub.publish(Twist())
        self.work_pub.publish(Float64MultiArray(data=work_targets((0, 0, 0), self.implement)))

    def tick(self):
        now = time.monotonic()
        transmitting = True
        try:
            if self.tx_guard is not None:
                self.tx_guard.check()
            transmitting = False
            for _ in range(64):
                try:
                    raw = self.bus.recv(CAN_FRAME.size)
                except BlockingIOError:
                    break
                try:
                    identifier, length, data = CAN_FRAME.unpack(raw)
                    if identifier & 0xe0000000 or length != 8:
                        raise ValueError('Only eight-byte standard native frames accepted')
                    if identifier == 0x514:
                        target = decode_drive(data)
                        accepted = self.drive_lease.accept(data, now, target[:2] == (0., 0.))
                        if accepted:
                            self.target = target
                            if target[:2] == (0., 0.):
                                self.awaiting_neutral = False
                    elif identifier == 0x580:
                        gears = decode_work(data)
                        mounted_work(gears, self.implement)
                        accepted = self.work_lease.accept(data, now, not any(gears))
                        if accepted:
                            self.gears = gears
                    else:
                        raise ValueError('Unexpected native command')
                    if not accepted:
                        raise ValueError('Duplicate, stale or unprimed command')
                    self.rx += 1
                except (ValueError, struct.error):
                    self.rejected += 1
            truth_fresh = now - self.truth_at < .5
            motors_fresh = now - self.motors_at < .5
            command = Twist()
            if (self.motion and truth_fresh and self.drive_lease.fresh(now) and not self.fault
                    and now-self.last_feedback_sent < .5):
                command.linear.x, command.angular.z = self.target[:2]
            self.drive_pub.publish(command)
            output_gears = self.gears if self.work and motors_fresh and self.work_lease.fresh(now) and not self.fault else (0, 0, 0)
            # Illustrative motor curves, NOT measured implement calibration.
            self.work_pub.publish(Float64MultiArray(data=work_targets(output_gears, self.implement)))
            completed_feedback = False
            if truth_fresh and not self.awaiting_neutral and now - self.last_feedback >= .1:
                self.last_feedback = now
                transmitting = True
                for identifier, data in drive_feedback(self.speed, self.yaw, self.target[2], self.counter):
                    self.send(identifier, data)
                    time.sleep(.001)
                self.counter = (self.counter + 1) & 15
                self.last_feedback_sent = now
                completed_feedback = True
                transmitting = False
            if motors_fresh and not self.awaiting_neutral and now - self.last_work_feedback >= .5:
                self.last_work_feedback = now
                transmitting = True
                frames = (shredder_feedback(self.rpm[0], self.counter, bool(self.fault))
                          if self.implement == 'shredder' else
                          plant_feedback(*self.rpm, output_gears[:2], self.counter, bool(self.fault)))
                for identifier, data in frames:
                    self.send(identifier, data)
                    time.sleep(.001)
                transmitting = False
            if (completed_feedback and self.recoverable_fault and
                    self.tx_guard.last_progress_at > self.fault_since):
                self.fault, self.recoverable_fault = '', False
                self.target, self.gears = (0., 0., False), (0, 0, 0)
                self.get_logger().info('Physical tracked CAN recovered; old actuator targets discarded')
        except (OSError, ValueError) as error:
            transient = self.tx_guard is not None and transmitting and temporary_tx_error(error)
            if not self.fault:
                self.fault_since = now
            if not self.fault or self.recoverable_fault:
                self.fault, self.recoverable_fault = str(error), transient
            self.errors += 1
            self.hold()
            self.get_logger().error(self.fault, throttle_duration_sec=2.)
            if self.recoverable_fault and now-self.fault_since >= 1.:
                try:
                    self.bus, reopened = self.tx_guard.recover(self.bus, self.open_bus)
                    if reopened:
                        self.target, self.gears = (0., 0., False), (0, 0, 0)
                        self.drive_lease, self.work_lease = CounterLease(.5), CounterLease(.5)
                        self.awaiting_neutral, self.last_feedback_sent = True, 0.
                        self.get_logger().info('Reopened tracked CAN; waiting for fresh neutral command and physical feedback')
                except Exception as recovery_error:
                    self.fault, self.recoverable_fault = 'CAN recovery failed: '+str(recovery_error), False
                    self.get_logger().error(self.fault)
        if now - self.last_status >= 1:
            self.status.publish(String(data=json.dumps(dict(
                motion_authorized=self.motion, work_authorized=self.work,
                rx=self.rx, tx=self.tx, rejected=self.rejected, fault=self.fault,
                errors=self.errors, recoverable_fault=self.recoverable_fault,
                transport_recoveries=self.tx_guard.recoveries if self.tx_guard is not None else 0,
                awaiting_neutral=self.awaiting_neutral,
                feedback_fresh=now-self.last_feedback_sent < .5,
                drive_lease_fresh=self.drive_lease.fresh(now),
                work_lease_fresh=self.work_lease.fresh(now),
                implement_kind=self.implement,
                actual_fan_rpm=self.rpm[0] if self.implement == 'sprayer' else 0.,
                actual_pump_rpm=self.rpm[1] if self.implement == 'sprayer' else 0.,
                actual_shredder_rpm=self.rpm[0] if self.implement == 'shredder' else 0.,
                truth_fresh=now-self.truth_at < .5, motors_fresh=now-self.motors_at < .5))))
            self.last_status = now

    def destroy_node(self):
        if rclpy.ok():
            self.drive_pub.publish(Twist())
            self.work_pub.publish(Float64MultiArray(data=work_targets((0, 0, 0), self.implement)))
        self.bus.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = TrackedGazeboCanBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
