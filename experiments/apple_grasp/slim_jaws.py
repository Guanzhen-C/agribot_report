"""Stage matched slim stem-gripper jaws in this simulated vehicle only."""

from copy import deepcopy
from dataclasses import dataclass
import json
import xml.etree.ElementTree as ET

import yaml


JAW_SECTIONS = (
    ("finger_pad", (.009, .005, .027), .0055, .0045, ".34 .38 .40 1"),
    ("stem_soft_pad_collision", (.010, .007, .012), .0035, .018, ".12 .19 .15 1"),
)
TCP_JOINT = "manipulator_tcp_mount"


@dataclass(frozen=True)
class Piece:
    name: str
    kind: str
    dimensions: tuple
    xyz: tuple
    yaw: float
    color: str


def tapered_pieces(side, extension):
    rigid, soft = JAW_SECTIONS[0][-1], JAW_SECTIONS[1][-1]
    pieces = [
        Piece("finger_pad", "box", (.009, .005, .022), (0., side * .0055, .002), 0., rigid),
        Piece("finger_neck", "box", (.0065, .0045, .015 + extension),
              (0., side * .0053, .014 + extension / 2), 0., rigid),
        Piece("finger_tip", "sphere", (.0032,), (0., side * .0049, .0225 + extension), 0., rigid),
    ]
    for direction, suffix in ((1, ""), (-1, "_alt")):
        pieces.append(Piece("stem_soft_pad_collision" + suffix, "box", (.004, .0058, .011),
                            (direction * .0016, side * .00345, .018 + extension),
                            -side * direction * .29, soft))
    return pieces


def words(values):
    return " ".join(f"{v:.8g}" for v in values)


def install_sdf(vehicle, index):
    name, side = f"manipulator_finger{index}", 3 - 2 * index
    link = vehicle.find(f"link[@name='{name}']")
    old_visuals = (f"{name}_visual", "stem_soft_pad_visual")
    for old_visual, (collision_name, size, lateral, length, color) in zip(old_visuals, JAW_SECTIONS, strict=True):
        pose = words((0., side * lateral, length, 0., 0., 0.))
        collision = link.find(f"collision[@name='{collision_name}']")
        visual = link.find(f"visual[@name='{old_visual}']")
        if collision is None or visual is None:
            raise ValueError("Gazebo finger is missing its original visual or contact body")
        for element in (collision, visual):
            element.remove(element.find("geometry"))
            geometry = ET.SubElement(element, "geometry")
            ET.SubElement(ET.SubElement(geometry, "box"), "size").text = words(size)
            original = element.find("pose")
            if original is None:
                original = ET.SubElement(element, "pose")
            original.text = pose
        material = visual.find("material")
        for field in ("ambient", "diffuse"):
            material.find(field).text = color


def install_urdf(robot, index):
    name, side = f"manipulator_finger{index}", 3 - 2 * index
    link = robot.find(f"link[@name='{name}']")
    if link is None or not link.findall("collision"):
        raise ValueError("URDF finger is missing the expected geometry")
    for old in (*link.findall("collision"), *link.findall("visual")):
        link.remove(old)
    for section, size, lateral, length, color in JAW_SECTIONS:
        for tag in ("collision", "visual"):
            element = ET.SubElement(link, tag, name=section)
            ET.SubElement(element, "origin", xyz=words((0., side * lateral, length)), rpy="0 0 0")
            ET.SubElement(ET.SubElement(element, "geometry"), "box", size=words(size))
            if tag == "visual":
                ET.SubElement(ET.SubElement(element, "material", name=f"slim_{section}"), "color", rgba=color)


def replace_generated(path, content):
    staged = path.with_name(f".{path.name}.slim-jaws")
    with staged.open("x") as stream:
        stream.write(content)
    # Some private paths are symlinks into the baseline. Replace the link, never write through it.
    staged.replace(path)


def tapered_sdf(vehicle, index, pieces):
    name = f"manipulator_finger{index}"
    link = vehicle.find(f"link[@name='{name}']")
    templates = {"finger_pad": f"{name}_visual", "stem_soft_pad_collision": "stem_soft_pad_visual"}
    source = {(tag, key): deepcopy(link.find(f"{tag}[@name='{visual if tag == 'visual' else key}']"))
              for key, visual in templates.items() for tag in ("visual", "collision")}
    for piece in pieces:
        pad = piece.name.startswith("stem_soft_pad_collision")
        family = "stem_soft_pad_collision" if pad else "finger_pad"
        for tag in ("visual", "collision"):
            template = source[tag, family]
            if template is None:
                raise ValueError("Gazebo finger is missing its contact and visual geometry")
            old_name = templates.get(piece.name, piece.name + "_visual") if tag == "visual" else piece.name
            item = link.find(f"{tag}[@name='{old_name}']")
            if item is None:
                item = deepcopy(template)
                item.set("name", old_name)
                link.append(item)
            item.remove(item.find("geometry"))
            shape = ET.SubElement(ET.SubElement(item, "geometry"), piece.kind)
            if piece.kind == "box":
                ET.SubElement(shape, "size").text = words(piece.dimensions)
            else:
                ET.SubElement(shape, "radius").text = words(piece.dimensions)
            frame = item.find("pose")
            if frame is None:
                frame = ET.SubElement(item, "pose")
            frame.text = words((*piece.xyz, 0., 0., piece.yaw))
            if tag == "visual":
                for field in ("ambient", "diffuse"):
                    item.find(f"material/{field}").text = piece.color


def tapered_urdf(robot, index, pieces):
    name = f"manipulator_finger{index}"
    link = robot.find(f"link[@name='{name}']")
    for old in (*link.findall("collision"), *link.findall("visual")):
        link.remove(old)
    for piece in pieces:
        for tag in ("collision", "visual"):
            item = ET.SubElement(link, tag, name=piece.name)
            ET.SubElement(item, "origin", xyz=words(piece.xyz), rpy=words((0., 0., piece.yaw)))
            attribute = "size" if piece.kind == "box" else "radius"
            ET.SubElement(ET.SubElement(item, "geometry"), piece.kind, {attribute: words(piece.dimensions)})
            if tag == "visual":
                ET.SubElement(ET.SubElement(item, "material", name=piece.name), "color", rgba=piece.color)


def stage(scene, *, extension_mm=0):
    mission = scene / "rdk/mission.json"
    flags = json.loads(mission.read_text())
    if mission.is_symlink() or any(flags.get(flag) is not False for flag in ("can_required_for_motion", "hpm6750_enabled")):
        raise ValueError("Slim jaws are available only in the private software simulation")
    world, urdf, moveit = scene / "world.sdf", scene / "vehicle.urdf", scene / "rdk/arm_moveit.yaml"
    gazebo = ET.parse(world).getroot()
    vehicle = gazebo.find("world/model[@name='hil_ackermann']")
    published = ET.parse(urdf).getroot()
    config = yaml.safe_load(moveit.read_text())
    params = config["/**"]["ros__parameters"]
    planned = ET.fromstring(params["robot_description"])
    if extension_mm not in (0, 5, 10):
        raise ValueError("The tested jaw extension options are 0, 5 and 10 mm")
    extension = extension_mm / 1000
    if extension:
        joint = planned.find(f"joint[@name='{TCP_JOINT}']")
        frame = joint.find("origin")
        x, y, z = map(float, frame.get("xyz").split())
        new_tcp = (x, y, z + extension)
        frame.set("xyz", words(new_tcp))
        published_joint = published.find(f"joint[@name='{TCP_JOINT}']")
        if published.find("link[@name='manipulator_tcp']") is None:
            published.append(deepcopy(planned.find("link[@name='manipulator_tcp']")))
        if published_joint is not None:
            published.remove(published_joint)
        published.append(deepcopy(joint))
        for index in (1, 2):
            pieces = tapered_pieces(3 - 2 * index, extension)
            tapered_sdf(vehicle, index, pieces)
            for robot in (published, planned):
                tapered_urdf(robot, index, pieces)
        tool = dict(tool=f"lite6_tapered_stem_jaws_plus_{extension_mm}mm",
                    extension_mm=extension_mm, tcp_in_shell_m=new_tcp)
    else:
        for index in (1, 2):
            install_sdf(vehicle, index)
            for robot in (published, planned):
                install_urdf(robot, index)
        tool = dict(tool="lite6_slim_stem_jaws", pad_dimensions_m=JAW_SECTIONS[1][1],
                    grip_plane_unchanged=True)
    params["robot_description"] = ET.tostring(planned, encoding="unicode")
    replace_generated(world, ET.tostring(gazebo, encoding="unicode"))
    replace_generated(urdf, ET.tostring(published, encoding="unicode"))
    replace_generated(moveit, yaml.safe_dump(config, sort_keys=False))
    return tool
