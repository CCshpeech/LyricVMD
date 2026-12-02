"""Render parallel VMD mouth tracks on the same PMX at absolute frames."""

import argparse
import json
from pathlib import Path
import sys

import addon_utils
import bpy
from mathutils import Vector
import numpy as np


def driven_offsets(objects, names):
    from mmd_tools.core.model import Model

    root = next(obj for obj in objects if obj.mmd_type == "ROOT")
    sliders = Model(root).morph_slider
    sliders.bind()
    keys = {name: sliders.get(name) for name in names}
    if any(key is None for key in keys.values()):
        raise ValueError("The PMX does not provide all requested mouth sliders")
    meshes = [mesh for mesh in objects if mesh.type == "MESH"]

    def coordinates():
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        points = []
        for mesh in meshes:
            evaluated = mesh.evaluated_get(graph)
            points.extend(tuple(evaluated.matrix_world @ v.co) for v in evaluated.data.vertices)
        return np.array(points)

    basis = coordinates()
    counts, centers = {}, []
    for name, key in keys.items():
        key.value = 1.
        moved = np.sum((coordinates()-basis)**2, axis=1) > 1e-10
        counts[name] = int(moved.sum())
        centers.extend(basis[moved])
        key.value = 0.
    return [keys], centers, counts


def import_model(pmx, shift, names):
    before = set(bpy.data.objects)
    result = bpy.ops.mmd_tools.import_model(filepath=str(pmx), scale=.08, log_level="ERROR")
    if result != {"FINISHED"}:
        raise RuntimeError(f"PMX import returned {result}")
    objects = set(bpy.data.objects) - before
    bpy.context.view_layer.update()
    shape_keys = []
    centers = []
    morph_counts = dict.fromkeys(names, 0)
    for mesh in sorted(objects, key=lambda obj: obj.name):
        if mesh.type != "MESH" or mesh.data.shape_keys is None:
            continue
        blocks = mesh.data.shape_keys.key_blocks
        relevant = {name: blocks[name] for name in names if name in blocks}
        if not relevant:
            continue
        shape_keys.append(relevant)
        basis = blocks[0]
        for name, key in relevant.items():
            for old, new in zip(basis.data, key.data, strict=True):
                if (old.co - new.co).length_squared > 1e-10:
                    centers.append(tuple(mesh.matrix_world @ old.co))
                    morph_counts[name] += 1
    if any(not n for n in morph_counts.values()):
        shape_keys, centers, morph_counts = driven_offsets(objects, names)
    if any(not n for n in morph_counts.values()):
        raise ValueError(f"Missing real vertex offsets: {morph_counts}")
    for root in objects:
        if root.parent not in objects:
            root.location.x += shift
    return shape_keys, Vector(np.median(np.array(centers), axis=0)), morph_counts


def read_motion(path, names, frames, morph_only):
    from mmd_tools.core.vmd import File

    vmd = File()
    vmd.load(filepath=str(path))
    tracks = vmd.shapeKeyAnimation
    if not set(names).issubset(tracks):
        raise ValueError(f"Missing expected tracks in {path}")
    if morph_only and (set(tracks) != set(names) or len(vmd.boneAnimation)):
        raise ValueError(f"Expected mouth-only VMD: {path}")
    weights = {}
    for name in names:
        keys = sorted((key.frame_number, key.weight) for key in tracks[name])
        weights[name] = np.interp(frames, *np.array(keys).T)
    return weights, {name: len(tracks[name]) for name in names}


def set_keys(meshes, values):
    for mesh in meshes:
        for name, key in mesh.items():
            key.value = values[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pmx", "addons", "old-vmd", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--new-vmd", type=Path, action="append",
                        help="An additional panel. Repeat for each new motion.")
    parser.add_argument("--verify-vmd", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--ortho-width", type=float, default=.38)
    parser.add_argument("--tile-width", type=int, default=480)
    parser.add_argument("--height", type=int, default=400)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    last = args.last if args.last is not None else args.first
    names = tuple("あいうえお")
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(args.addons), str(args.addons / "opencc")]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not addon_utils.enable("mmd_tools", default_set=False, persistent=False):
        raise RuntimeError("Could not enable the project's mmd_tools")
    paths = [args.old_vmd, *(args.new_vmd or [args.old_vmd])]
    spacing = args.ortho_width/2
    panels = [import_model(args.pmx, i*spacing, names) for i in range(len(paths))]
    center = panels[0][1]
    frames = np.arange(args.first, last + 1)
    motions = [read_motion(path,names,frames,bool(i and args.new_vmd)) for i,path in enumerate(paths)]
    verified = None
    if args.verify_vmd is not None:
        _, verified = read_motion(args.verify_vmd, names, frames, True)

    scene = bpy.context.scene
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    center += Vector((spacing*(len(paths)-1)/2, 0, -.012))
    camera.location = center + Vector((0, -2, 0))
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = spacing*len(paths)
    scene.camera = camera
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.render_aa = "FXAA"
    shading = scene.display.shading
    shading.color_type = "TEXTURE"
    shading.light = "STUDIO"
    shading.show_shadows = False
    shading.show_cavity = False
    shading.background_type = "WORLD"
    scene.world = bpy.data.worlds.new("Comparison backdrop")
    scene.world.color = (.24, .24, .24)
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = args.tile_width * len(paths)
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 18
    for index, frame in enumerate(frames):
        scene.frame_set(int(frame))
        for (meshes, _, _), (weights, _) in zip(panels,motions,strict=True):
            set_keys(meshes,{name:weights[name][index] for name in names})
        scene.render.filepath = str(args.output / f"cmp_{index:04d}.png")
        bpy.ops.render.render(write_still=True)
    with (args.output / "render.json").open("x", encoding="utf-8") as file:
        json.dump({"engine": scene.render.engine, "first": args.first, "last": last,
                   "resolution": [scene.render.resolution_x, scene.render.resolution_y],
                   "panel_count":len(paths),
                   "morph_moved_vertices": [counts for _,_,counts in panels],
                   "panel_keys_mmd_tools":[keys for _,keys in motions],
                   "old_keys_mmd_tools":motions[0][1], "pilot_keys_mmd_tools":motions[1][1],
                   "full_keys_mmd_tools": verified}, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
