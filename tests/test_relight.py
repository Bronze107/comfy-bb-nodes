import importlib.util
import math
from pathlib import Path

import pytest
import torch

_IMPL = Path(__file__).resolve().parent.parent / "relight_nodes.py"
_spec = importlib.util.spec_from_file_location("comfy_bb_relight_nodes", _IMPL)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

BBRelight = _impl.BBRelight
BBRelightLight = _impl.BBRelightLight
srgb_to_linear = _impl.srgb_to_linear
linear_to_srgb = _impl.linear_to_srgb
parse_color = _impl.parse_color
direction_from_angles = _impl.direction_from_angles


def flat_normal(h=4, w=4):
    return torch.tensor([0.5, 0.5, 1.0]).expand(1, h, w, 3).contiguous()


def directional(azimuth=0.0, elevation=90.0, intensity=1.0):
    return {"type": "directional", "color": (1.0, 1.0, 1.0), "intensity": intensity,
            "direction": direction_from_angles(azimuth, elevation)}


def run(albedo, normal, lights, **kwargs):
    if isinstance(lights, dict) and "type" in lights:
        lights = {"light_1": lights}
    return BBRelight.execute(albedo, normal, kwargs.pop("normal_format", "opengl"),
                             lights=lights, **kwargs)[0]


def test_flat_normal_head_on_returns_albedo():
    albedo = torch.full((1, 4, 4, 3), 0.8)
    out = run(albedo, flat_normal(), directional(elevation=90.0))
    assert torch.allclose(out, albedo, atol=1e-4)


def test_n_dot_l_scales_with_elevation():
    albedo = torch.full((1, 4, 4, 3), 0.8)
    out = run(albedo, flat_normal(), directional(elevation=60.0))
    ratio = srgb_to_linear(out) / srgb_to_linear(albedo)
    assert ratio.mean().item() == pytest.approx(math.sin(math.radians(60.0)), abs=1e-4)


def test_point_light_inverse_square_falloff():
    albedo = torch.full((1, 5, 5, 3), 0.8)
    normal = flat_normal(5, 5)
    base = {"type": "point", "color": (1.0, 1.0, 1.0), "intensity": 1.0, "x": 0.5, "y": 0.5}
    near = run(albedo, normal, {**base, "height": 0.5})
    far = run(albedo, normal, {**base, "height": 1.0})
    center = (0, 2, 2)
    ratio = srgb_to_linear(near[center]) / srgb_to_linear(far[center])
    assert ratio.mean().item() == pytest.approx(4.0, abs=1e-3)


def test_spot_cone_cutoff():
    albedo = torch.full((1, 5, 5, 3), 0.8)
    normal = flat_normal(5, 5)
    spot = {"type": "spot", "color": (1.0, 1.0, 1.0), "intensity": 1.0,
            "x": 0.5, "y": 0.5, "height": 0.5, "aim": (0.0, 0.0, -1.0),
            "inner_angle": 10.0, "outer_angle": 20.0}
    out = srgb_to_linear(run(albedo, normal, spot))
    assert out[0, 2, 2].mean().item() > 0.0
    # pixel two columns away from center is ~38.7 degrees off axis, outside the 20 degree cone
    assert out[0, 2, 4].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert out[0, 4, 2].mean().item() == pytest.approx(0.0, abs=1e-6)


def test_ambient_ignores_normals():
    albedo = torch.full((1, 4, 4, 3), 0.8)
    ambient = {"type": "ambient", "color": (1.0, 1.0, 1.0), "intensity": 0.3}
    out_a = run(albedo, flat_normal(), ambient)
    tilted = torch.rand(1, 4, 4, 3)
    out_b = run(albedo, tilted, ambient)
    assert torch.allclose(out_a, out_b, atol=1e-6)
    expected = linear_to_srgb(srgb_to_linear(torch.tensor(0.8)) * 0.3)
    assert out_a.mean().item() == pytest.approx(expected.item(), abs=1e-4)


def test_directx_flips_green_channel():
    albedo = torch.full((1, 4, 4, 3), 0.8)
    normal = torch.tensor([0.5, 0.75, 1.0]).expand(1, 4, 4, 3).contiguous()
    light = directional(azimuth=90.0, elevation=45.0)
    out_gl = run(albedo, normal, light, normal_format="opengl")
    out_dx = run(albedo, normal, light, normal_format="directx")
    assert out_gl.mean().item() > out_dx.mean().item()


def test_specular_adds_highlight_and_f0_zero_disables():
    albedo = torch.full((1, 4, 4, 3), 0.8)
    normal = flat_normal()
    light = directional(elevation=90.0)
    diffuse_only = run(albedo, normal, light)
    with_spec = run(albedo, normal, light, specular=True, roughness=0.2, specular_level=0.04)
    f0_zero = run(albedo, normal, light, specular=True, roughness=0.2, specular_level=0.0)
    assert with_spec.mean().item() > diffuse_only.mean().item()
    assert torch.allclose(f0_zero, diffuse_only, atol=1e-6)


def test_no_lights_returns_black_and_two_lights_add():
    albedo = torch.full((1, 4, 4, 3), 0.8)
    assert run(albedo, flat_normal(), None).abs().max().item() == 0.0
    assert run(albedo, flat_normal(), {}).abs().max().item() == 0.0
    one = srgb_to_linear(run(albedo, flat_normal(), directional(elevation=90.0)))
    two = srgb_to_linear(run(albedo, flat_normal(), {"light_1": directional(elevation=90.0),
                                                    "light_2": directional(elevation=90.0)}))
    assert torch.allclose(two, one * 2.0, atol=1e-5)


def test_depth_spike_casts_shadow():
    h, w = 16, 16
    albedo = torch.full((1, h, w, 3), 0.8)
    normal = flat_normal(h, w)
    depth = torch.zeros(1, h, w, 3)
    depth[:, :, 8, :] = 1.0  # vertical wall one world unit tall at column 8
    light = directional(azimuth=0.0, elevation=45.0)
    out = srgb_to_linear(run(albedo, normal, light, depth=depth, depth_scale=1.0,
                             shadows=True, shadow_steps=64, shadow_thickness=0.001))
    lit = srgb_to_linear(run(albedo, normal, light))
    # pixels left of the spike look through it toward the light and are shadowed
    assert out[0, 8, 0].mean().item() < lit[0, 8, 0].mean().item() * 0.5
    # pixels right of the spike are unobstructed
    assert torch.allclose(out[0, :, 12:], lit[0, :, 12:], atol=1e-5)


def test_shadows_without_depth_raise():
    with pytest.raises(ValueError):
        run(torch.full((1, 4, 4, 3), 0.8), flat_normal(), directional(elevation=45.0), shadows=True)


def test_batch_matches_solo_frames():
    albedo = torch.rand(2, 16, 16, 3)
    normal = flat_normal(16, 16).expand(2, -1, -1, -1).contiguous()
    out = run(albedo, normal, directional(azimuth=30.0, elevation=50.0))
    solo = run(albedo[0:1], normal[0:1], directional(azimuth=30.0, elevation=50.0))
    assert torch.allclose(out[0:1], solo, atol=1e-6)


def test_mismatched_normal_resolution_is_resized():
    albedo = torch.full((1, 8, 8, 3), 0.8)
    out = run(albedo, flat_normal(4, 4), directional(elevation=90.0))
    assert out.shape == albedo.shape
    assert torch.allclose(out, albedo, atol=1e-4)


def test_alpha_channel_passthrough():
    albedo = torch.rand(1, 4, 4, 4)
    out = run(albedo, flat_normal(), directional(elevation=90.0))
    assert out.shape[-1] == 4
    assert torch.equal(out[..., 3], albedo[..., 3])


def test_parse_color():
    assert parse_color("#ff0000") == (1.0, 0.0, 0.0)
    assert parse_color("#000000") == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        parse_color("red")


def test_light_node_builds_dicts():
    out = BBRelightLight.execute({"type": "directional", "color": "#ffffff", "intensity": 2.0,
                                  "azimuth": 0.0, "elevation": 90.0})[0]
    assert out["type"] == "directional"
    assert out["direction"] == pytest.approx((0.0, 0.0, 1.0))
    assert out["color"] == (1.0, 1.0, 1.0)
    assert out["intensity"] == 2.0

    spot = BBRelightLight.execute({"type": "spot", "color": "#ffffff", "intensity": 1.0,
                                   "x": 0.5, "y": 0.5, "height": 0.5,
                                   "azimuth": 0.0, "elevation": 90.0,
                                   "inner_angle": 30.0, "outer_angle": 20.0})[0]
    assert spot["aim"] == pytest.approx((0.0, 0.0, -1.0))
    assert spot["inner_angle"] == 20.0  # swapped so inner <= outer
    assert spot["outer_angle"] == 30.0
