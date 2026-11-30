"""Apply a shared red skin to the previously rehung orchard without moving any fruit."""

import argparse
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps

from experiments.apple_vision_rl.paper.catalog import file_hash


COLLADA = "http://www.collada.org/2005/11/COLLADASchema"
PALETTE = ((112, 15, 22), (186, 35, 46), (238, 82, 90))


def asset_path(uri):
    url = urlsplit(uri)
    if url.scheme != "file" or url.netloc or not url.path.startswith("/"):
        raise ValueError(f"Expected an absolute local asset URI, got {uri}")
    return Path(unquote(url.path))


def fruit_surfaces(world):
    background = world.find("model[@name='orchard_background_apples']/link")
    for visual in background.findall("visual"):
        if visual.get("name").endswith("_apple"):
            yield visual.get("name").removesuffix("_apple"), visual
    for model in world.findall("model"):
        if model.get("name").startswith("harvest_apple_"):
            yield model.get("name"), model.find("link/visual[@name='scanned_apple']")


def red_mesh(source, directory):
    mesh = ET.parse(source)
    ns = {"c": COLLADA}
    image, = mesh.findall(".//c:library_images/c:image/c:init_from", ns)
    texture_in = source.parent / image.text
    texture_out = directory / "orbot_red_skin.png"
    if not texture_out.exists():
        with Image.open(texture_in) as texture:
            ImageOps.colorize(ImageOps.grayscale(texture), PALETTE[0], PALETTE[2], mid=PALETTE[1],
                              midpoint=95).save(texture_out)
    image.text = texture_out.name
    for effect in mesh.findall(".//c:profile_COMMON/c:technique", ns):
        shader, = effect
        for name, value in (("emission", "0.20 0.018 0.030 1"), ("ambient", "0.65 0.45 0.45 1")):
            node = shader.find(f"c:{name}", ns)
            if node is None:
                node = ET.Element(f"{{{COLLADA}}}{name}")
                shader.insert(0 if name == "emission" else 1, node)
            color = node.find("c:color", ns)
            if color is None:
                color = ET.SubElement(node, f"{{{COLLADA}}}color")
            color.text = value
    result = directory / source.name
    ET.register_namespace("", COLLADA)
    mesh.write(result, encoding="utf-8", xml_declaration=True)
    return result


def build(layout_path, output):
    layout_path, output = layout_path.resolve(), output.resolve()
    layout = json.loads(layout_path.read_text())
    source = layout_path.parent
    source_world = source / "world.sdf"
    if layout["schema"] != "orbot-same-tree-aisle-layout-v1" or layout["world_sha256"] != file_hash(source_world):
        raise ValueError("Source is not the recorded rehung orchard")
    rows = {row["site"]: row for row in layout["rows"]}
    if not rows or len(rows) != layout["counts"]["apples"] or not all(row["moved"] for row in rows.values()):
        raise ValueError("This variant requires the layout in which every apple was rehung")
    doc = ET.parse(source_world)
    by_site = dict(fruit_surfaces(doc.find("world")))
    if by_site.keys() != rows.keys():
        raise ValueError("Fruit mesh inventory differs from the rehung layout")
    refs = [visual.find("geometry/mesh/uri") for visual in by_site.values()]
    paths = {ref.text: asset_path(ref.text) for ref in refs}
    if len({path.name for path in paths.values()}) != len(paths):
        raise ValueError("Duplicate fruit mesh basename")
    output.mkdir(parents=True, exist_ok=False)
    red_assets = output / "red_apple_assets"
    red_assets.mkdir()
    meshes = {uri: red_mesh(path, red_assets).as_uri() for uri, path in paths.items()}
    for ref in refs:
        ref.text = meshes[ref.text]
    for item in source.iterdir():
        if item.name not in {"world.sdf", "layout.json", red_assets.name}:
            (output / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    world = output / "world.sdf"
    doc.write(world, encoding="utf-8")
    layout["appearance"] = {
        "rehung_world_sha256": layout["world_sha256"],
        "fruit_count": len(by_site),
        "skin_sha256": file_hash(red_assets / "orbot_red_skin.png"),
        "mesh_sha256": {path.name: file_hash(path) for path in sorted(red_assets.glob("*.dae"))},
    }
    layout["world_sha256"] = file_hash(world)
    (output / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    return layout["appearance"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.layout, args.output), indent=2))
