"""Mount the calibrated spray visual on the ordinary Fuxi simulation only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


VEHICLE_ID = "unity_car3"
# Map-frame work rows; the southern access road and both turn headlands stay dry.
FIELD_BOUNDS = (-17.0, -1.0, 0.5, 56.0)
SENSOR_IDS = {"imu", "lidar", "right_camera", "rtk_master", "rtk_secondary"}


def prepare_scanned_visual(run):
    scene_file = run / "scene.json"
    scene = json.loads(scene_file.read_text())
    source = run / scene["world"]
    world = ET.parse(source)
    model = world.find("./world/model[@name='k2_automation_sensor_scene']")
    model_pose = model.find("pose") if model is not None else None
    link = model.find("link[@name='scanned_environment']") if model is not None else None
    visual = link.find("visual[@name='original_full_gaussians']") if link is not None else None
    asset_path = visual.find("plugin[@name='k2_original_gaussians']/directory") if visual is not None else None
    if model_pose is None or asset_path is None or not asset_path.text:
        raise ValueError("Missing original Gaussian visual or transform in the Fuxi world")
    assets = (source.parent / asset_path.text).resolve()
    run_assets = run / "gaussian_render"
    run_assets.mkdir()
    for name in ("gaussians.bin", "scene_config.json", "shaders"):
        original = assets / name
        if not original.exists():
            raise FileNotFoundError(f"Missing original Fuxi scan asset: {original}")
        (run_assets / name).symlink_to(original)
    asset_path.text = str(run_assets)

    # Publish the scan as a factory entity so gzclient receives its visual plugin.
    # Preserve the exact scan transform and keep every collision in the world.
    sdf = ET.Element("sdf", version="1.6")
    appearance = ET.SubElement(sdf, "model", name="fuxi_scanned_visual")
    ET.SubElement(appearance, "static").text = "true"
    appearance.append(deepcopy(model_pose))
    target = ET.SubElement(appearance, "link", name="scanned_environment")
    if link.find("pose") is not None:
        target.append(deepcopy(link.find("pose")))
    target.append(visual)
    link.remove(visual)
    scene.update(world="physics_world.sdf", scanned_visual_model="scanned_visual.sdf")
    ET.ElementTree(sdf).write(run / scene["scanned_visual_model"], encoding="unicode")
    world.write(run / scene["world"], encoding="unicode")
    scene_file.write_text(json.dumps(scene, ensure_ascii=False, indent=2) + "\n")


def prepare_current_vehicle(export_config, workspace, run):
    from agribot_vehicle_config_tools.generator import generate_bundle
    from agribot_vehicle_config_tools.model import load_and_validate

    export_config = Path(export_config)
    vehicle, _ = load_and_validate(export_config)
    if vehicle["vehicleId"] != VEHICLE_ID or vehicle["vehicleType"] != "tracked":
        raise ValueError("Fuxi spraying requires the Car3 tracked vehicle")
    if not SENSOR_IDS.issubset({item["id"] for item in vehicle["sensors"]}):
        raise ValueError("Fuxi spraying requires IMU, LiDAR, camera and both RTK antennas")
    if vehicle.get("implements"):
        raise ValueError("Fuxi requires the selected sprayer and cannot use additional implements")
    vehicle["manipulators"] = []
    prepare_scanned_visual(run)

    workspace = Path(workspace)
    asset_root = workspace.parent / "resources/hil/scenarios"
    source = ET.parse(asset_root / "tracked_sprayer/vehicle.sdf").find("model")
    plant = deepcopy(source.find("link[@name='work_plant_frame']"))
    joint = deepcopy(source.find("joint[@name='work_mount']"))
    obstacles = deepcopy(source.find("plugin[@name='work_spray_obstacles']"))
    visual = plant.find("visual[@name='spray_nozzles']/plugin")
    visual.set("filename", "libagribot_fuxi_spray_visual.so")
    obstacles.set("filename", "libagribot_fuxi_spray_obstacles.so")
    mesh = plant.find("visual[@name='supplied_plant_cad']/geometry/mesh/uri")
    prefix = "file://@HIL_ROOT@/"
    if not (mesh.text or "").startswith(prefix):
        raise ValueError("The calibrated spray mesh must be in the bundled assets")
    asset = (asset_root / mesh.text[len(prefix):]).resolve()
    if not asset.is_relative_to(asset_root.resolve()) or not asset.is_file():
        raise FileNotFoundError("Missing bundled spray implement mesh: " + str(asset))
    mesh.text = asset.as_uri()

    generated = run / "current_car3"
    generate_bundle(vehicle, export_config, generated, workspace_src=workspace / "src")
    uri_prefix = f"package://agribot_vehicle_description/generated/{VEHICLE_ID}/"

    def private_mesh(uri):
        if uri.startswith(uri_prefix):
            return (generated / uri[len(uri_prefix):]).as_uri()
        return uri

    model_file = generated / "models" / (VEHICLE_ID + ".sdf")
    tree = ET.parse(model_file)
    for uri in tree.iter("uri"):
        uri.text = private_mesh(uri.text or "")
    model = tree.find("model")
    model.extend((plant, joint, obstacles))
    control = ET.SubElement(model, "plugin", name="fuxi_field_spray", filename="libagribot_fuxi_field_spray.so")
    for key, value in zip(("min_x", "max_x", "min_y", "max_y"), FIELD_BOUNDS):
        ET.SubElement(control, key).text = str(value)
    ET.SubElement(control, "event_log").text = str(run / "spray_events.csv")
    tree.write(model_file, encoding="utf-8", xml_declaration=True)

    urdf_file = generated / "urdf" / (VEHICLE_ID + ".urdf.xacro")
    tree = ET.parse(urdf_file)
    for element in tree.iter("mesh"):
        if "filename" in element.attrib:
            element.set("filename", private_mesh(element.get("filename")))
    # Keep the spray implement visible in both Gazebo and RViz.
    link = ET.SubElement(tree.getroot(), "link", name="work_plant_frame")
    geometry = ET.SubElement(ET.SubElement(link, "visual"), "geometry")
    scale = plant.findtext("visual[@name='supplied_plant_cad']/geometry/mesh/scale")
    ET.SubElement(geometry, "mesh", filename=mesh.text, scale=scale)
    mount = ET.SubElement(tree.getroot(), "joint", name="work_mount", type="fixed")
    ET.SubElement(mount, "parent", link="base_link")
    ET.SubElement(mount, "child", link="work_plant_frame")
    pose = plant.findtext("pose").split()
    ET.SubElement(mount, "origin", xyz=" ".join(pose[:3]), rpy=" ".join(pose[3:]))
    tree.write(urdf_file, encoding="utf-8", xml_declaration=True)
    manifest_file = generated / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    modified = {str(path.relative_to(generated)): path.read_bytes() for path in (model_file, urdf_file)}
    for entry in manifest["files"]:
        if entry["path"] in modified:
            data = modified[entry["path"]]
            entry.update(sizeBytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return generated
