import pytest
import yaml

from worldsynth.config import load_config


def _config(tmp_path, volume_fill):
    asset = tmp_path / "part.usd"
    asset.write_text("#usda 1.0\n")
    volume_fill = volume_fill.copy()
    volume_fill["spawn"] = {
        "xform_path": "/World/Target",
        "x": [-0.2, 0.2],
        "y": [-0.2, 0.2],
        **volume_fill.get("spawn", {}),
    }
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "scene": {"physics_settle": True},
                "volume_fill": {"enabled": True, "asset": str(asset), **volume_fill},
            }
        )
    )
    return path


def test_loads_valid_volume_fill_config(tmp_path):
    config = load_config(
        _config(
            tmp_path,
            {
                "min_count": 4,
                "max_count": 8,
                "spawn": {
                    "x": [-0.1, 0.1],
                    "y": [-0.1, 0.1],
                    "z": [2.0, 3.0],
                },
            },
        )
    )

    assert config.volume_fill.enabled
    assert config.volume_fill.min_count == 4
    assert config.volume_fill.max_count == 8
    assert config.volume_fill.asset == str(tmp_path / "part.usd")
    assert config.volume_fill.spawn.xform_path == "/World/Target"
    assert config.volume_fill.spawn.x == (-0.1, 0.1)
    assert config.volume_fill.spawn.z == (2.0, 3.0)


@pytest.mark.parametrize(
    ("volume_fill", "message"),
    [
        ({"min_count": 0}, "volume_fill.min_count"),
        ({"max_count": 1.5}, "volume_fill.max_count"),
        ({"min_count": 5, "max_count": 4}, "volume_fill.min_count"),
        ({"spawn": {"xform_path": "World/Target"}}, "volume_fill.spawn.xform_path"),
        ({"spawn": {"x": [0.2, -0.2]}}, "volume_fill.spawn.x"),
        ({"spawn": {"z": [float("nan"), 2.0]}}, "volume_fill.spawn.z"),
        ({"spawn": {"z": [-0.1, 0.5]}}, "nonnegative height"),
        ({"drop_interval_seconds": 0}, "drop_interval_seconds"),
    ],
)
def test_rejects_invalid_volume_fill_config(tmp_path, volume_fill, message):
    with pytest.raises(ValueError, match=message):
        load_config(_config(tmp_path, volume_fill))


def test_requires_physics_settle_for_volume_fill(tmp_path):
    path = _config(tmp_path, {})
    data = yaml.safe_load(path.read_text())
    data["scene"]["physics_settle"] = False
    path.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="scene.physics_settle"):
        load_config(path)


def test_random_seed_is_an_opt_in_boolean(tmp_path, monkeypatch):
    from worldsynth.config import OutputCfg

    output = OutputCfg(seed=10)
    output.prepare_seed()
    assert output.seed == 10

    monkeypatch.setattr("worldsynth.config.secrets.randbits", lambda bits: 12345)
    output.random_seed = True
    output.prepare_seed()
    assert output.seed == 12345

    path = tmp_path / "bad_random_seed.yaml"
    path.write_text("output:\n  random_seed: enabled\n")
    with pytest.raises(ValueError, match="output.random_seed must be a boolean"):
        load_config(path)


def test_volume_fill_samples_a_random_count_per_clip(tmp_path, monkeypatch):
    import importlib
    import sys
    import types

    import numpy as np

    scene_module = types.ModuleType("worldsynth.scene")
    scene_module.CAMERA_PATH = "/World/Camera"
    scene_module.WorkcellScene = object
    scene_module.clutter_half_height = lambda *args: 0.0
    monkeypatch.setitem(sys.modules, "worldsynth.scene", scene_module)

    try:
        generate = importlib.import_module("worldsynth.generate")
        config = load_config(_config(tmp_path, {"min_count": 2, "max_count": 6}))

        class Scene:
            @staticmethod
            def volume_fill_spawn_bounds():
                return np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])

        counts = [
            len(generate.sample_clip(np.random.default_rng(seed), config, [], Scene(), seed)["parts"])
            for seed in range(20)
        ]

        assert all(2 <= count <= 6 for count in counts)
        assert len(set(counts)) > 1
    finally:
        sys.modules.pop("worldsynth.generate", None)
