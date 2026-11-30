"""Audit measured repark yaw against the unchanged Gazebo ground mesh."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .catalog import file_hash
from .joint_stations import read, save


WHEELS = ("front_left_wheel_link", "front_right_wheel_link", "rear_left_wheel_link", "rear_right_wheel_link")


@dataclass(frozen=True)
class HeightMesh:
    origins: np.ndarray
    triangles: np.ndarray
    inverses: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray

    @classmethod
    def make(cls, points, indices):
        faces = np.asarray(points, float)[indices]
        flat = faces[:, :, :2]
        edges = np.swapaxes(flat[:, 1:]-flat[:, :1], 1, 2)
        valid = np.abs(np.linalg.det(edges)) > 1e-9
        return cls(flat[valid, 0], faces[valid], np.linalg.inv(edges[valid]), flat[valid].min(axis=1), flat[valid].max(axis=1))

    def height(self, point):
        keep = np.all((self.minimum-1e-8 <= point) & (point <= self.maximum+1e-8), axis=1)
        if not np.any(keep):
            raise ValueError("Wheel location is outside the ground surface")
        uv = np.einsum("ijk,ik->ij", self.inverses[keep], point-self.origins[keep])
        weights = np.column_stack((1-uv.sum(axis=1), uv))
        inside = np.all(weights >= -1e-8, axis=1)
        if not np.any(inside):
            raise ValueError("Wheel location has no ground triangle below it")
        return float((weights[inside]*self.triangles[keep][inside, :, 2]).sum(axis=1).max())


def registered_mesh(world_file, vehicle_file=None):
    world = ET.parse(world_file).getroot()
    model = world.find("world/model[@name='orchard_geometry']")
    link = model.find("link[@name='orchard_world_link']")
    collision = link.find("collision[@name='ground_collision']")
    element = collision.find("geometry/mesh")
    uri = urlsplit(element.findtext("uri"))
    if (uri.scheme != "file" or uri.netloc or element.find("scale") is not None or
            any(node.find("pose") is not None for node in (model, link, collision))):
        raise ValueError("Terrain replay only accepts the untransformed orchard ground")
    path = Path(unquote(uri.path))
    root = ET.parse(path).getroot()
    ns = {"c": root.tag.rsplit("}", 1)[0].lstrip("{")}
    meshes = root.findall("c:library_geometries/c:geometry/c:mesh", ns)
    matrices = root.findall(".//c:library_visual_scenes//c:matrix", ns)
    if (root.findtext("c:asset/c:up_axis", namespaces=ns) != "Z_UP" or len(meshes) != 1 or len(matrices) != 1 or
            float(root.find("c:asset/c:unit", ns).get("meter")) != 1. or
            not np.array_equal(np.fromstring(matrices[0].text, sep=" ").reshape(4, 4), np.eye(4))):
        raise ValueError("Unexpected COLLADA ground coordinates or transform")
    mesh, = meshes
    position = mesh.find("c:vertices/c:input[@semantic='POSITION']", ns).get("source")[1:]
    source = mesh.find(f"c:source[@id='{position}']/c:float_array", ns)
    points = np.fromstring(source.text, sep=" ").reshape(-1, 3)
    groups = []
    for faces in mesh.findall("c:triangles", ns):
        offsets = [int(i.get("offset")) for i in faces.findall("c:input", ns)]
        value = int(faces.find("c:input[@semantic='VERTEX']", ns).get("offset"))
        group = np.fromstring(faces.findtext("c:p", namespaces=ns), dtype=int, sep=" ")
        groups.append(group.reshape(-1, max(offsets)+1)[:, value].reshape(int(faces.get("count")), 3))
    vehicle = (world.find("world/model[@name='hil_ackermann']") if vehicle_file is None else
               ET.parse(vehicle_file).find("model[@name='hil_ackermann']"))
    offsets = []
    for name in ("base_link", *WHEELS):
        pose = vehicle.find(f"link[@name='{name}']/pose")
        if pose is None and name == "base_link":
            offsets.append([0., 0.])
            continue
        if pose is None or pose.get("relative_to") != "__model__":
            raise ValueError("Native wheel poses must share the same model frame")
        values = np.fromstring(pose.text, sep=" ")
        if not np.allclose(values[3:], 0., atol=1e-6):
            raise ValueError("Unexpected chassis model pose rotation")
        offsets.append(values[:2])
    return path, HeightMesh.make(points, np.vstack(groups)), np.array(offsets[1:])-offsets[0]


def support(mesh, offsets, x, y, yaw):
    cs, sn = math.cos(yaw), math.sin(yaw)
    fl, fr, rl, rr = [mesh.height(p) for p in offsets@np.array([[cs, sn], [-sn, cs]])+[x, y]]
    front = math.atan2(fl-fr, offsets[0, 1]-offsets[1, 1])
    rear = math.atan2(rl-rr, offsets[2, 1]-offsets[3, 1])
    pitch = math.atan2((fl+fr-rl-rr)*.5, offsets[:2, 0].mean()-offsets[2:, 0].mean())
    return dict(wheel_ground_m=[fl, fr, rl, rr], front_crossfall_rad=front, rear_crossfall_rad=rear,
                nonplanar_twist_rad=front-rear, rise_rad=pitch)


def analyze(directory):
    path, ground, offsets = registered_mesh(directory / "scene/world.sdf")
    mission = read(directory / "mission.json")
    started = next(e for e in mission["events"] if e["event"] == "repark_short_drive_started")
    heading = started["target"][2]
    run = directory / "nav_truth.jsonl"
    with run.open() as stream:
        segment = [row for line in stream if (row := json.loads(line))["sim_time_sec"] >= started["sim_time"]]
    rows = []
    for row in segment:
        if rows and not row["permitted"]:
            break
        if not row["permitted"]:
            continue
        x, y, z, *q = row["pose"]
        roll, pitch, yaw = map(float, Rotation.from_quat(q).as_euler("xyz"))
        rows.append(dict(sim_time_sec=row["sim_time_sec"], xy=[x, y], z=z, roll=roll, pitch=pitch,
                         yaw_error_rad=math.remainder(yaw-heading, math.tau), command=row["drive_command"],
                         odom_twist=row["measured_twist"], **support(ground, offsets, x, y, yaw)))
    twist = [r["nonplanar_twist_rad"] for r in rows]
    return dict(run=str(directory), rig_ground=str(path), ground_sha256=file_hash(path), nav_sha256=file_hash(run),
                pose_samples=len(rows), status=mission["status"], failure=mission.get("error"),
                max_abs_support_twist_rad=max(map(abs, twist), default=None),
                max_abs_roll_rad=max((abs(r["roll"]) for r in rows), default=None),
                max_abs_yaw_error_rad=max((abs(r["yaw_error_rad"]) for r in rows), default=None), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    traces = [analyze(run.resolve()) for run in args.run]
    save(args.output, dict(scope="Native terrain geometry replay at measured wheel-plan positions. Not a model of wheel force or proof of yaw causality.",
                          wheel_order=WHEELS, traces=traces))
    print(json.dumps([{k: value for k, value in trace.items() if k != "rows"} for trace in traces], ensure_ascii=False))


if __name__ == "__main__":
    main()
