from __future__ import annotations

import asyncio
import os
import random
from pathlib import Path

import omni.timeline
import omni.usd
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

# ==============================
# Configuration
# ==============================

SPAWN_ROOT = "/World/YokeDrops"
WALL_ROOT = "/World/Walls"

CONFIG_FILE = "/home/minorar/worldsynth/configs/volume_fill.yaml"


def load_settings():
    config_path = Path(os.environ.get("WORLDSYNTH_CONFIG", CONFIG_FILE)).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Volume-fill config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text()) or {}
    fill = config.get("volume_fill", {})
    spawn = fill.get("spawn", {})
    asset = fill.get("asset")
    xform_path = spawn.get("xform_path")
    if not fill.get("enabled"):
        raise ValueError(f"volume_fill.enabled must be true in {config_path}")
    if not asset:
        raise ValueError(f"volume_fill.asset is required in {config_path}")
    if not isinstance(xform_path, str) or not xform_path.startswith("/"):
        raise ValueError("volume_fill.spawn.xform_path must be an absolute USD prim path")
    asset_path = Path(asset).expanduser()
    if not asset_path.is_absolute():
        asset_path = config_path.parent / asset_path
    if not asset_path.is_file():
        raise FileNotFoundError(f"Volume-fill USD asset not found: {asset_path}")
    fill["asset"] = str(asset_path.resolve())
    return fill


def find_spawn_bounds(stage, spawn):
    xform_path = spawn["xform_path"]
    prim = stage.GetPrimAtPath(xform_path)
    if not prim.IsValid() and xform_path.startswith("/"):
        default_prim = stage.GetDefaultPrim()
        default_path = str(default_prim.GetPath()) if default_prim.IsValid() else ""
        if default_path and (xform_path == default_path or xform_path.startswith(default_path + "/")):
            stage_path = "/World/Scene" + xform_path[len(default_path) :]
            prim = stage.GetPrimAtPath(stage_path)
    if not prim.IsValid():
        raise ValueError(f"volume_fill.spawn.xform_path {xform_path!r} was not found in the open stage")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if bounds.IsEmpty():
        raise ValueError(f"volume_fill.spawn.xform_path {xform_path!r} has no world-space bounds")
    lo, hi = Gf.Vec3d(bounds.GetMin()), Gf.Vec3d(bounds.GetMax())
    half_extent = (hi - lo) / 2.0
    for axis, index in (("x", 0), ("y", 1)):
        offsets = spawn[axis]
        if offsets[0] < -half_extent[index] or offsets[1] > half_extent[index]:
            raise ValueError(
                f"volume_fill.spawn.{axis} range {offsets} extends outside the target "
                f"bounding box (valid offsets: [-{half_extent[index]:.3f}, {half_extent[index]:.3f}] m)"
            )
    return lo, hi


# ==============================
# Temporary containment walls
# ==============================

def create_wall(stage, path, position, dimensions):

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)

    prim = cube.GetPrim()
    xform = UsdGeom.Xformable(prim)

    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddScaleOp().Set(Gf.Vec3f(*dimensions))

    # Enable physical collision
    UsdPhysics.CollisionAPI.Apply(prim)

    # Make wall completely invisible
    imageable = UsdGeom.Imageable(prim)

    imageable.CreateVisibilityAttr().Set(
        UsdGeom.Tokens.invisible
    )

    return prim


def create_temporary_walls(stage, wall_config, target_bounds):

    center_x = (target_bounds[0][0] + target_bounds[1][0]) / 2.0
    center_y = (target_bounds[0][1] + target_bounds[1][1]) / 2.0
    size_x, size_y = wall_config["size"]
    thickness = wall_config["thickness"]

    half_x = size_x / 2.0
    half_y = size_y / 2.0
    min_x = center_x - half_x
    max_x = center_x + half_x

    min_y = center_y - half_y
    max_y = center_y + half_y

    min_z = wall_config["min_z"]
    max_z = wall_config["max_z"]

    center_z = (min_z + max_z) / 2.0
    height = max_z - min_z

    stage.DefinePrim(WALL_ROOT, "Xform")

    # Left wall
    create_wall(
        stage,
        WALL_ROOT + "/Left",
        (min_x, center_y, center_z),
        (thickness, size_y, height)
    )

    # Right wall
    create_wall(
        stage,
        WALL_ROOT + "/Right",
        (max_x, center_y, center_z),
        (thickness, size_y, height)
    )

    # Front wall
    create_wall(
        stage,
        WALL_ROOT + "/Front",
        (center_x, min_y, center_z),
        (size_x, thickness, height)
    )

    # Back wall
    create_wall(
        stage,
        WALL_ROOT + "/Back",
        (center_x, max_y, center_z),
        (size_x, thickness, height)
    )

    print(
        f"Invisible containment walls created "
        f"({size_x}m x {size_y}m box)."
    )


# ==============================
# Yoke spawning
# ==============================

def spawn_yoke(stage, index, config, target_bounds):

    yoke_path = f"{SPAWN_ROOT}/Yoke_{index:02d}"

    # Keep the rigid-body pose separate from the scale applied to the referenced geometry.
    yoke = stage.DefinePrim(yoke_path, "Xform")
    geometry = UsdGeom.Xform.Define(stage, f"{yoke_path}/Geometry").GetPrim()
    asset = stage.DefinePrim(f"{yoke_path}/Geometry/Asset", "Xform")
    asset.GetReferences().AddReference(config["asset"])

    spawn = config["spawn"]
    center_x = (target_bounds[0][0] + target_bounds[1][0]) / 2.0
    center_y = (target_bounds[0][1] + target_bounds[1][1]) / 2.0
    position = Gf.Vec3d(
        center_x + random.uniform(*spawn["x"]),
        center_y + random.uniform(*spawn["y"]),
        target_bounds[1][2] + random.uniform(*spawn["z"]),
    )
    rx, ry, rz = spawn["rotation_xyz"]
    rotation = (
        Gf.Rotation(Gf.Vec3d(1, 0, 0), rx)
        * Gf.Rotation(Gf.Vec3d(0, 1, 0), ry)
        * Gf.Rotation(Gf.Vec3d(0, 0, 1), rz)
    )

    # Remove existing root transformation order
    xform = UsdGeom.Xformable(yoke)
    xform.ClearXformOpOrder()

    # Apply translation
    translate_op = xform.AddTranslateOp(
        UsdGeom.XformOp.PrecisionDouble,
        "spawn"
    )

    translate_op.Set(position)

    # Apply the configured world rotation
    orient_op = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "spawn")
    orient_op.Set(rotation.GetQuat())

    yoke_scale = float(spawn["scale"])
    geometry_xform = UsdGeom.Xformable(geometry)
    geometry_xform.ClearXformOpOrder()
    scale_op = geometry_xform.AddScaleOp(
        UsdGeom.XformOp.PrecisionFloat,
        "spawn"
    )

    scale_op.Set(Gf.Vec3f(yoke_scale, yoke_scale, yoke_scale))

    # Find existing rigid body
    body_prim = None

    for prim in Usd.PrimRange(yoke):

        if prim.HasAPI(UsdPhysics.RigidBodyAPI):

            body_prim = prim
            break

    # Create rigid body if none exists
    if body_prim is None:

        body_prim = yoke
        UsdPhysics.RigidBodyAPI.Apply(body_prim)

    # Set mass
    mass_api = UsdPhysics.MassAPI.Apply(body_prim)
    mass_api.CreateMassAttr().Set(config["mass"])

    # Apply mesh collisions
    for prim in Usd.PrimRange(yoke):

        if prim.IsA(UsdGeom.Mesh):

            UsdPhysics.CollisionAPI.Apply(prim)

            mesh_collision = (
                UsdPhysics.MeshCollisionAPI.Apply(prim)
            )

            mesh_collision.CreateApproximationAttr().Set(
                "convexDecomposition"
            )

    # Check actual world-space scale
    world_transform = geometry_xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    world_scale = Gf.Transform(world_transform).GetScale()

    print(
        f"Spawned yoke {index + 1}/{config['count']} "
        f"at ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}) "
        f"with rotation {spawn['rotation_xyz']} "
        f"and world scale {world_scale}"
    )

    return yoke


# ==============================
# Volume filling simulation
# ==============================

async def volume_fill():

    stage = omni.usd.get_context().get_stage()
    config = load_settings()

    total_yokes = config["count"]
    drop_interval = config["drop_interval_seconds"]
    settle_time = config["settle_seconds"]
    target_bounds = find_spawn_bounds(stage, config["spawn"])

    timeline = omni.timeline.get_timeline_interface()

    # Stop simulation before resetting the scene
    timeline.stop()

    await asyncio.sleep(0.5)

    # Remove previously spawned yokes
    if stage.GetPrimAtPath(SPAWN_ROOT).IsValid():

        stage.RemovePrim(SPAWN_ROOT)

    # Remove previous containment walls
    if stage.GetPrimAtPath(WALL_ROOT).IsValid():

        stage.RemovePrim(WALL_ROOT)

    # Create new spawn root
    stage.DefinePrim(SPAWN_ROOT, "Xform")

    # Create invisible containment walls
    create_temporary_walls(stage, config["walls"], target_bounds)

    print(f"Yoke scale: {config['spawn']['scale']}")
    print(f"Yoke rotation: {config['spawn']['rotation_xyz']}")
    print(f"Spawn target: {config['spawn']['xform_path']}")
    print(f"Spawn area bounds: {target_bounds[0]} to {target_bounds[1]}")
    print(f"Total yokes: {total_yokes}")
    print(f"Drop interval: {drop_interval} seconds")

    # Start simulation
    timeline.play()

    await asyncio.sleep(1.0)

    spawned_yokes = []

    # Spawn individual yokes
    for index in range(total_yokes):

        # Ensure containment walls still exist
        if not stage.GetPrimAtPath(WALL_ROOT).IsValid():

            print("WARNING: Walls missing. Recreating walls.")
            create_temporary_walls(stage, config["walls"], target_bounds)

        yoke = spawn_yoke(stage, index, config, target_bounds)

        spawned_yokes.append(yoke.GetPath())

        # Wait before spawning the next yoke
        if index < total_yokes - 1:

            await asyncio.sleep(drop_interval)

    # Verify all yokes have been spawned
    actual_count = sum(
        stage.GetPrimAtPath(path).IsValid()
        for path in spawned_yokes
    )

    if actual_count != total_yokes:

        print(
            f"ERROR: Only {actual_count}/{total_yokes} "
            "yokes exist. Walls will remain."
        )

        return

    print(f"All {total_yokes} yokes spawned.")
    print(f"Waiting {settle_time} seconds for settling.")

    await asyncio.sleep(settle_time)

    # Verify again before removing walls
    actual_count = sum(
        stage.GetPrimAtPath(path).IsValid()
        for path in spawned_yokes
    )

    if actual_count == total_yokes:

        if stage.GetPrimAtPath(WALL_ROOT).IsValid():

            stage.RemovePrim(WALL_ROOT)

        print("Volume filling complete. Invisible walls removed.")

    else:

        print("ERROR: Yokes missing. Walls will remain.")


# ==============================
# Run
# ==============================


def main():
    loop = asyncio.get_running_loop()
    for task in asyncio.all_tasks(loop):
        if getattr(task.get_coro(), "__name__", "") == "volume_fill" and not task.done():
            task.cancel()
            print("Previous volume filling task cancelled.")
    return loop.create_task(volume_fill())


if __name__ == "__main__":
    main()

