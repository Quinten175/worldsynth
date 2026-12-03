"""Configuration for the WorldSynth generation pipeline.

All settings live in one YAML file (see ``configs/default.yaml``). Ranges are ``[min, max]`` pairs that are sampled
uniformly per clip. Lengths are in meters, angles in degrees unless the field name says otherwise.
"""

from __future__ import annotations

import dataclasses
import math
import secrets
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

Range = tuple[float, float]
IntRange = tuple[int, int]


@dataclass
class CadCfg:
    dir: str | None = "cad"
    """Folder that is searched (recursively) for CAD and mesh files. Optional when ``scene.scene_parts`` provides
    the parts."""
    cache_dir: str = "cache/usd"
    """Where converted USD files are stored. Conversions are reused while the source file is unchanged."""
    units: str = "auto"
    """Source length unit: ``auto`` (trust the converted stage metadata), ``m``, ``cm``, ``mm`` or ``inch``."""
    class_from: str = "file"
    """Category name per part: ``file`` (file stem) or ``folder`` (parent folder name, for several files per class)."""
    tessellation_lod: int = 2
    """HOOPS tessellation level for B-rep CAD (STEP, IGES, ...), 0 (coarse) to 4 (fine)."""


@dataclass
class OutputCfg:
    dir: str = "output/run_000"
    seed: int = 0
    random_seed: bool = False
    overwrite: bool = False

    def prepare_seed(self) -> None:
        if self.random_seed:
            self.seed = secrets.randbits(64)


@dataclass
class DatasetCfg:
    num_clips: int = 20
    """Number of randomized scenes. Each clip keeps the scene fixed and moves the camera, which gives Cosmos a
    temporally consistent video to transfer and keeps every output frame aligned with its labels."""
    frames_per_clip: int = 61
    fps: int = 20
    resolution: tuple[int, int] = (1248, 720)
    """Image width and height [px]. Must have the aspect ratio of the Cosmos output, because Cosmos crops to it:
    1248x720 matches 480p (832x480), 1200x720 matches 256 16:9 (320x192)."""
    renderer: str = "realtime"
    """``realtime`` (RTX real-time) or ``pathtracing`` (slower; better reflections on metal parts)."""
    antialiasing: str = "DLAA"
    """Real-time anti-aliasing: DLAA (native resolution), FXAA, TAA, DLSS (renders lower and upscales) or Off."""
    path_tracing_spp: int = 64
    """Samples per pixel when ``renderer`` is ``pathtracing``."""
    rt_subframes: int = 8
    """Render subframes per captured frame; more removes RTX denoiser ghosting after scene changes."""
    warmup_frames: int = 4
    """Frames rendered and discarded after building a clip so materials and textures are loaded."""
    annotations: list[str] = field(default_factory=lambda: ["depth", "segmentation", "edges", "stacking"])
    """Optional outputs besides rgb, instance/semantic masks and the box/pose labels (always written):
    ``depth``, ``segmentation`` (whole scene, needed for the Cosmos seg control), ``normals``, ``edges``
    (geometry edges for the Cosmos edge control: instance outlines, depth steps and surface creases computed from
    the rendered depth and normals, without the materials' reflections; see ``edge_crease_angle``. If not computed,
    segmentation boundaries are written instead) and ``stacking`` (per part: which parts cover it and which it covers,
    its layer in the pile and ``is_top`` when nothing lies on it, plus the amodal mask; see ``stacking_min_px``)."""
    edge_crease_angle: float = 30.0
    """Smallest bend between neighbouring surface normals drawn as an edge [deg]. Lower adds softer creases (and
    eventually facets of curved surfaces), higher keeps only sharp edges."""
    stacking_min_px: int = 50
    """A part counts as covered by another when that one hides at least this many pixels of it ..."""
    stacking_min_fraction: float = 0.01
    """... and at least this share of its silhouette (smaller overlaps are edge pixels, not parts lying on it)."""
    edge_depth_jump: float = 0.02
    """Smallest depth step between neighbouring pixels drawn as an edge, relative to the nearer depth."""
    min_visible_fraction: float = 0.05
    """Objects whose visible fraction (1 - occlusion) is below this are flagged ``ignore`` in the labels."""
    coco_segmentation: str = "rle"
    """COCO mask encoding: ``rle`` (exact, compressed RLE) or ``polygon``."""


@dataclass
class TableCfg:
    size: tuple[float, float, float] = (1.2, 0.8, 0.75)
    """Table top size x, y and height of the top surface [m]."""


@dataclass
class SceneCfg:
    scene_usd: str | None = None
    """Predesigned USD scene used instead of the built-in workcell (table, floor, walls). Its units and up axis are
    converted to meters and z-up. Parts are placed on ``scene_surface``."""
    scene_surface: str | None = None
    """Prim path (as in the scene file) of the surface the parts are placed on; the top of its bounding box, inset by
    ``surface_margin``, becomes the placement area. Required with ``scene_usd``."""
    placement_z: float | None = None
    """Absolute world z of the placement plane [m], overriding the top of ``scene_surface``'s bounding box. Use it
    when the surface prim's bbox top is not the plane the parts should rest on, e.g. a cage/pallet whose bounding
    box includes walls above the deck (set ``placement_z`` to the deck height)."""
    surface_margin: float = 0.03
    """Distance kept between parts and the edge of ``scene_surface`` [m]."""
    scene_camera: str | None = None
    """Camera prim path (as in the scene file) to render from. Its pose, focal length and aperture are used; the
    ``camera.*_sweep`` ranges move it around the point it looks at. Without it, cameras are sampled as usual."""
    scene_parts: str | None = None
    """Prim path (as in the scene file) whose children are labelled parts of the scene. Each child is one part; its
    class is its semantic ``class`` label or its name without a trailing number (``Bolt_01`` -> ``Bolt``)."""
    scene_parts_mode: str = "place"
    """``place``: each clip shows a random subset of the scene parts at random stable poses on ``scene_surface``
    (the others are hidden), like CAD parts. ``keep``: all scene parts stay where (and how) the scene moves them,
    e.g. on an animated conveyor; they still get labels and random materials."""
    placement_in_view: bool = True
    """With a scene camera, place parts (and clutter) only on the part of the surface the camera sees."""
    scene_lights_only: bool = False
    """True: light the scene with its own lights only. False: also add the randomized dome and area lights."""
    table: TableCfg = field(default_factory=TableCfg)
    walls: bool = True
    parts_per_clip: IntRange = (3, 8)
    max_instances_per_class: int = 3
    placement_area: tuple[Range, Range] = ((-0.3, 0.3), (-0.2, 0.2))
    """Placement bounds [m]. For a USD scene, these are offsets from the scene_surface bounding-box center."""
    pose_mode: str = "stable"
    """``stable`` (resting poses from the convex hull), ``flat`` (one of the 6 box faces down), ``horizontal``
    (longest CAD axis horizontal) or ``upright`` (CAD z axis up)."""
    min_spacing: float = 0.01
    """Extra clearance between part footprints [m]."""
    min_distance: float = 0.0
    """Minimum center-to-center distance between parts [m]. If > 0, overrides min_spacing for collision checking."""
    yaw_range: Range = (-180.0, 180.0)
    """Range of yaw rotation (about world z) for placed parts [deg]. Default is full 360°."""
    pitch_range: Range = (0.0, 0.0)
    """Range of pitch rotation (about local x after yaw) for placed parts [deg]. Default is 0 (no pitch)."""
    roll_range: Range = (0.0, 0.0)
    """Range of roll rotation (about local y after yaw and pitch) for placed parts [deg]. Default is 0 (no roll)."""
    line_mode: bool = False
    """True: lay the parts in a row along the center line of the placement area (like parts on a pallet), with a
    small lateral and along-the-line jitter instead of fully random positions. Rows fill left to right until the
    area is full; parts that no longer fit are dropped."""
    line_axis: str = "x"
    """Axis of the line in ``line_mode``: ``x`` (row along x, parts offset in y) or ``y`` (row along y)."""
    line_jitter: float = 0.02
    """Lateral jitter off the center line and along it [m]."""
    pile_mode: bool = False
    """True: stack parts in a randomized, loosely overlapping pile on the placement surface."""
    pile_max_height: float = 0.6
    """Maximum pile height above the placement surface [m]."""
    pile_layers: int | None = None
    """Target maximum number of randomized pile layers; None selects the layer count automatically."""
    physics_settle: bool = False
    """True: drop CAD parts into the placement area and simulate their motion with Isaac Lab/PhysX."""
    physics_drop_height: float = 1.2
    """Height above the placement surface [m] from which parts are released when physics_settle is enabled."""
    physics_steps: int = 120
    """Physics steps per sequentially released part (at 1/120 s per step)."""


@dataclass
class LightingCfg:
    dome_intensity: Range = (200.0, 1200.0)
    dome_color_temperature: Range = (4000.0, 7500.0)
    num_lights: IntRange = (1, 3)
    light_intensity: Range = (3.0e3, 2.5e4)
    light_color_temperature: Range = (3000.0, 6500.0)
    light_height: Range = (1.6, 2.6)
    """Height of the ceiling lights above the floor [m]."""
    light_size: Range = (0.2, 1.2)


@dataclass
class PartMaterialCfg:
    randomize_prob: float = 0.8
    """Probability that a part gets a sampled material instead of the material from the CAD file."""
    metal_prob: float = 0.6
    """Of the randomized parts, fraction rendered as bare metal (the rest as painted/anodized/plastic)."""
    metal_roughness: Range = (0.15, 0.55)
    paint_roughness: Range = (0.3, 0.9)


@dataclass
class ClutterCfg:
    enabled: bool = True
    """False renders the same scenes without clutter (clutter has its own random stream, so the seed still gives
    identical parts, lights and camera paths)."""
    count: IntRange = (0, 8)
    size: Range = (0.02, 0.12)
    """Edge length of distractor primitives [m]."""
    margin: float = 0.1
    """Clutter is placed in ``scene.placement_area`` grown by this margin [m] (kept on the table), so it stays near
    the parts and in the camera's view."""


@dataclass
class RandomizationCfg:
    lighting: LightingCfg = field(default_factory=LightingCfg)
    part_material: PartMaterialCfg = field(default_factory=PartMaterialCfg)
    clutter: ClutterCfg = field(default_factory=ClutterCfg)
    surface_roughness: Range = (0.3, 0.95)
    """Roughness of the table, floor and walls; their colors are sampled from industrial palettes."""


@dataclass
class VolumeFillSpawnCfg:
    xform_path: str | None = None
    """Scene USD prim whose world bounding box defines the spawn area."""
    x: Range = (-0.2, 0.2)
    """World x offset range from the target bounding-box center [m]."""
    y: Range = (-0.2, 0.2)
    """World y offset range from the target bounding-box center [m]."""
    z: Range = (0.5, 1.5)
    """Spawn height above the target prim's world bounding-box top [m]."""
    rotation_xyz: tuple[float, float, float] = (0.0, 0.0, -90.0)
    scale: float = 0.001


@dataclass
class VolumeFillWallsCfg:
    size: tuple[float, float] = (1.2, 0.9)
    thickness: float = 0.01
    min_z: float = 0.0
    max_z: float = 4.0


@dataclass
class VolumeFillCfg:
    enabled: bool = False
    asset: str | None = None
    category: str = "Yoke"
    min_count: int = 5
    max_count: int = 15
    mass: float = 0.5
    spawn: VolumeFillSpawnCfg = field(default_factory=VolumeFillSpawnCfg)
    walls: VolumeFillWallsCfg = field(default_factory=VolumeFillWallsCfg)
    initial_wait_seconds: float = 1.0
    drop_interval_seconds: float = 2.0
    settle_seconds: float = 15.0


@dataclass
class CameraCfg:
    distance: Range = (0.45, 0.9)
    """Distance from the look-at target [m]."""
    elevation: Range = (35.0, 75.0)
    azimuth: Range = (-70.0, 70.0)
    """Start azimuth around the table, 0 = in front of the table looking along +x."""
    azimuth_sweep: Range = (-35.0, 35.0)
    """Azimuth change over one clip; 0 gives a static camera."""
    elevation_sweep: Range = (-10.0, 10.0)
    distance_sweep: Range = (-0.15, 0.15)
    focal_length: Range = (18.0, 35.0)
    """Focal length [mm] with a 20.955 mm horizontal aperture."""
    target_jitter: float = 0.08
    """Random offset of the look-at target around the placement area center [m]."""


@dataclass
class WorldSynthCfg:
    cad: CadCfg = field(default_factory=CadCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    dataset: DatasetCfg = field(default_factory=DatasetCfg)
    scene: SceneCfg = field(default_factory=SceneCfg)
    randomization: RandomizationCfg = field(default_factory=RandomizationCfg)
    volume_fill: VolumeFillCfg = field(default_factory=VolumeFillCfg)
    camera: CameraCfg = field(default_factory=CameraCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data):
    """Build dataclass ``cls`` from a (possibly partial) nested dict, rejecting unknown keys."""
    if data is None:
        return cls()
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"Unknown key(s) {sorted(unknown)} for {cls.__name__}; valid keys: {sorted(names)}")
    kwargs = {}
    for key, value in data.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            kwargs[key] = _build(hint, value)
        elif _is_tuple(hint) and value is not None:
            kwargs[key] = _to_tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _is_tuple(hint) -> bool:
    if typing.get_origin(hint) is tuple:
        return True
    if isinstance(hint, types.UnionType):
        return any(typing.get_origin(a) is tuple for a in typing.get_args(hint))
    return False


def _to_tuple(value):
    if isinstance(value, list | tuple):
        return tuple(_to_tuple(v) for v in value)
    return value


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> WorldSynthCfg:
    """Load a YAML config and apply ``section.key=value`` overrides (values are parsed as YAML).

    Relative paths (``cad.dir``, ``cad.cache_dir``, ``output.dir``, ``scene.scene_usd``, ``volume_fill.asset``) are
    resolved against the current working directory.
    """
    data: dict = {}
    base = Path.cwd()
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = data
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    cfg = _build(WorldSynthCfg, data)
    if not isinstance(cfg.output.random_seed, bool):
        raise ValueError(f"output.random_seed must be a boolean, got {cfg.output.random_seed!r}")
    cfg.cad.dir = _resolve(base, cfg.cad.dir) if cfg.cad.dir else None
    cfg.cad.cache_dir = _resolve(base, cfg.cad.cache_dir)
    cfg.output.dir = _resolve(base, cfg.output.dir)
    if cfg.scene.scene_usd:
        cfg.scene.scene_usd = _resolve(base, cfg.scene.scene_usd)
    if cfg.volume_fill.asset:
        cfg.volume_fill.asset = _resolve(base, cfg.volume_fill.asset)
    _validate_volume_fill(cfg)
    return cfg


def _validate_volume_fill(cfg: WorldSynthCfg) -> None:
    fill = cfg.volume_fill
    if not fill.enabled:
        return
    if not fill.asset:
        raise ValueError("volume_fill.asset is required when volume_fill.enabled is true")
    if not Path(fill.asset).is_file():
        raise FileNotFoundError(f"Volume-fill USD asset not found: {fill.asset}")
    if Path(fill.asset).suffix.lower() not in {".usd", ".usda", ".usdc", ".usdz"}:
        raise ValueError("volume_fill.asset must be a USD file")
    if not isinstance(fill.category, str) or not fill.category.strip():
        raise ValueError("volume_fill.category cannot be empty")
    for name in ("min_count", "max_count"):
        count = getattr(fill, name)
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"volume_fill.{name} must be an integer of at least 1, got {count}")
    if fill.min_count > fill.max_count:
        raise ValueError(
            f"volume_fill.min_count must be no greater than max_count, got "
            f"{fill.min_count} > {fill.max_count}"
        )
    if not isinstance(fill.spawn.xform_path, str) or not fill.spawn.xform_path.startswith("/"):
        raise ValueError("volume_fill.spawn.xform_path must be an absolute USD prim path")
    if not _all_finite((fill.mass, fill.spawn.scale)) or fill.mass <= 0 or fill.spawn.scale <= 0:
        raise ValueError("volume_fill.mass and volume_fill.spawn.scale must be positive")
    times = (fill.initial_wait_seconds, fill.drop_interval_seconds, fill.settle_seconds)
    if (
        not _all_finite(times)
        or fill.initial_wait_seconds < 0
        or fill.drop_interval_seconds <= 0
        or fill.settle_seconds < 0
    ):
        raise ValueError(
            "volume_fill.initial_wait_seconds and settle_seconds cannot be negative; "
            "drop_interval_seconds must be positive"
        )
    for name, bounds in (("x", fill.spawn.x), ("y", fill.spawn.y), ("z", fill.spawn.z)):
        if not isinstance(bounds, tuple) or len(bounds) != 2 or not _all_finite(bounds) or bounds[0] > bounds[1]:
            raise ValueError(f"volume_fill.spawn.{name} must be an ordered [min, max] range")
    if fill.spawn.z[0] < 0:
        raise ValueError("volume_fill.spawn.z must be a nonnegative height above the target")
    if (
        not isinstance(fill.spawn.rotation_xyz, tuple)
        or len(fill.spawn.rotation_xyz) != 3
        or not _all_finite(fill.spawn.rotation_xyz)
    ):
        raise ValueError("volume_fill.spawn.rotation_xyz must have three angles")
    if not isinstance(fill.walls.size, tuple) or len(fill.walls.size) != 2 or not _all_finite(fill.walls.size):
        raise ValueError("volume_fill.walls.size must have two values")
    if (
        not _all_finite((fill.walls.thickness, fill.walls.min_z, fill.walls.max_z))
        or min(fill.walls.size) <= 0
        or fill.walls.thickness <= 0
        or fill.walls.min_z >= fill.walls.max_z
    ):
        raise ValueError("volume-fill wall dimensions and z range must be positive")
    if not cfg.scene.physics_settle:
        raise ValueError("scene.physics_settle must be true when volume_fill.enabled is true")
    if cfg.scene.scene_parts:
        raise ValueError("scene.scene_parts cannot be set when volume_fill.enabled is true")


def _all_finite(values) -> bool:
    try:
        return all(math.isfinite(value) for value in values)
    except TypeError:
        return False


def _resolve(base: Path, p: str) -> str:
    path = Path(p).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())
