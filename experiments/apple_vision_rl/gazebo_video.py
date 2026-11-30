"""Encode a parked harvest from Gazebo's spectator and wrist cameras."""

from contextlib import contextmanager
import math
import subprocess
import threading
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


WIDTH, HEIGHT, FPS = 1280, 720, 24
SPECTATOR_TOPIC = "/apple_rl/spectator/image_raw"


def camera_pose(park):
    x, y, yaw = park

    def offset(forward, left):
        return (x+math.cos(yaw)*forward-math.sin(yaw)*left,
                y+math.sin(yaw)*forward+math.cos(yaw)*left)

    eye = (*offset(1.08, -1.35), 1.36)
    target = (*offset(.10, .10), .39)
    dx, dy, dz = (b-a for a, b in zip(eye, target, strict=True))
    return (*eye, 0., math.atan2(-dz, math.hypot(dx, dy)), math.atan2(dy, dx))


def mount_spectator(world, park):
    model = ET.fromstring(f"""<model name="apple_video_spectator"><static>true</static>
      <link name="camera_link"><sensor name="apple_video" type="camera">
        <pose/><always_on>true</always_on><update_rate>{FPS}</update_rate><visualize>false</visualize>
        <camera><horizontal_fov>0.92</horizontal_fov><image><width>{WIDTH}</width><height>{HEIGHT}</height>
          <format>R8G8B8</format></image><clip><near>0.035</near><far>45</far></clip></camera>
        <plugin name="apple_video_camera" filename="libgazebo_ros_camera.so">
          <ros><namespace>/apple_rl</namespace></ros><camera_name>spectator</camera_name>
          <frame_name>apple_video_spectator_optical</frame_name></plugin>
      </sensor></link></model>""")
    model.find("link/sensor/pose").text = " ".join(map(str, camera_pose(park)))
    world.append(model)


def pixels(message):
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Unexpected Gazebo video encoding {message.encoding}")
    array = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    array = array[:, :message.width*3].reshape(message.height, message.width, 3)
    return array if message.encoding == "rgb8" else array[:, :, ::-1]


def stamp_ns(message):
    return message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec


class VideoFrames(Node):
    def __init__(self, sink, preview):
        super().__init__("apple_video_recorder")
        self.sink, self.preview = sink, preview
        self.ready = threading.Event()
        self.wrist, self.error = None, None
        self.frames, self.last_stamp = 0, -1
        self.create_subscription(Image, "/apple_rl/wrist/image_raw", self.on_wrist, qos_profile_sensor_data)
        self.create_subscription(Image, SPECTATOR_TOPIC, self.on_spectator, qos_profile_sensor_data)

    def on_wrist(self, message):
        self.wrist = message

    def on_spectator(self, message):
        if self.error or stamp_ns(message) <= self.last_stamp:
            return
        try:
            frame = pixels(message).copy()
            if frame.shape != (HEIGHT, WIDTH, 3):
                raise ValueError("Gazebo spectator camera has the wrong size")
            if self.wrist is not None and abs(stamp_ns(self.wrist)-stamp_ns(message)) < 160_000_000:
                inset = cv2.resize(pixels(self.wrist), (280, 210), interpolation=cv2.INTER_AREA)
                border, top, left = 2, 16, WIDTH-296
                frame[top-border:top+210+border, left-border:left+280+border] = (240, 240, 240)
                frame[top:top+210, left:left+280] = inset
            if not self.frames:
                cv2.imwrite(str(self.preview), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            self.sink.write(frame.tobytes())
            self.frames += 1
            self.last_stamp = stamp_ns(message)
            self.ready.set()
        except (OSError, ValueError) as error:
            self.error = error
            self.ready.set()


@contextmanager
def record_video(output):
    path = output / "gazebo_harvest.mp4"
    with (output / "video_encoder.log").open("w") as log:
        process = subprocess.Popen([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
            "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "4",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        node = VideoFrames(process.stdin, output / "video_preview.jpg")
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        try:
            if not node.ready.wait(20.) or node.error is not None:
                raise RuntimeError("Gazebo could not start recording its spectator camera") from node.error
            yield path
        finally:
            executor.shutdown(timeout_sec=4.)
            thread.join(timeout=4.)
            if thread.is_alive():
                process.terminate()
                thread.join(timeout=3.)
            node.destroy_node()
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                result = process.wait(timeout=12.)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("Gazebo recording encoder did not terminate") from None
        if result or node.error is not None or node.frames < 2:
            raise RuntimeError(f"Gazebo recording failed; see {output / 'video_encoder.log'}") from node.error
