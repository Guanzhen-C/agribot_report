"""Run in Blender to stage the exact orchard trunk collision geometry."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.wm.collada_import(filepath=str(args.source))
    vertices, triangles = [], []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        start = len(vertices)
        vertices.extend([round(float(value), 7) for value in obj.matrix_world @ vertex.co]
                        for vertex in obj.data.vertices)
        obj.data.calc_loop_triangles()
        triangles.extend([start+ix for ix in triangle.vertices] for triangle in obj.data.loop_triangles)
    if not vertices or not triangles:
        raise ValueError("The orchard collision mesh is empty")
    with args.output.open("x") as stream:
        json.dump(dict(source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                       vertices_in_world=vertices, triangles=triangles), stream, separators=(",", ":"))
    print(f"Extracted {len(vertices)} vertices and {len(triangles)} orchard collision triangles")


if __name__ == "__main__":
    main()
