import math

import torch
import torch.nn.functional as F

from comfy_api.latest import io

RelightLightType = io.Custom("RELIGHT_LIGHT")


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(min=0.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1.0 / 2.4) - 0.055)


def _srgb_scalar_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def parse_color(value):
    v = value.lstrip("#")
    if len(v) != 6:
        raise ValueError(f"Expected a #rrggbb color, got {value!r}")
    return tuple(_srgb_scalar_to_linear(int(v[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


def direction_from_angles(azimuth, elevation):
    # azimuth rotates in the image plane (0 = +x/right, 90 = +y/up), elevation tilts out of the plane toward the viewer
    az = math.radians(azimuth)
    el = math.radians(elevation)
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def _resize_to(image, height, width):
    if image.shape[1:3] == (height, width):
        return image
    return F.interpolate(image.movedim(-1, 1).float(), size=(height, width), mode="bilinear", align_corners=False).movedim(1, -1)


def _pixel_positions(height, width, h_world, batch, device, dtype):
    # world units: image height = 1, x right, y up, z toward the viewer (orthographic camera)
    cols = torch.arange(width, device=device, dtype=dtype)
    rows = torch.arange(height, device=device, dtype=dtype)
    aspect = width / height
    x = (((cols + 0.5) / width) - 0.5) * aspect
    y = 0.5 - ((rows + 0.5) / height)
    x = x.view(1, 1, width).expand(batch, height, width)
    y = y.view(1, height, 1).expand(batch, height, width)
    if h_world is None:
        h_world = torch.zeros(batch, height, width, device=device, dtype=dtype)
    return torch.stack((x, y, h_world), dim=-1)


def _schlick_g(n_dot_x, k):
    return n_dot_x / (n_dot_x * (1.0 - k) + k).clamp(min=1e-6)


def ggx_specular(normals, light_vec, n_dot_l, roughness, f0):
    # view direction is +z (orthographic camera facing the image)
    half_vec = F.normalize(light_vec + light_vec.new_tensor([0.0, 0.0, 1.0]), dim=-1)
    n_dot_h = (normals * half_vec).sum(dim=-1, keepdim=True).clamp(min=0.0)
    n_dot_v = normals[..., 2:3].clamp(min=1e-4)
    v_dot_h = half_vec[..., 2:3].clamp(min=0.0, max=1.0)
    a = roughness ** 2
    a2 = a * a
    d_denom = (n_dot_h * n_dot_h * (a2 - 1.0) + 1.0) ** 2
    d_term = a2 / (math.pi * d_denom.clamp(min=1e-8))
    k = (roughness + 1.0) ** 2 / 8.0
    g_term = _schlick_g(n_dot_v, k) * _schlick_g(n_dot_l.clamp(min=1e-4), k)
    f_term = f0 + (1.0 - f0) * (1.0 - v_dot_h) ** 5
    return d_term * g_term * f_term / (4.0 * n_dot_v * n_dot_l.clamp(min=1e-4))


def shadow_march(h_world, direction, steps, thickness):
    # screen-space heightfield march along a directional light; returns a per-pixel visibility factor
    lx, ly, lz = direction
    batch, height, width = h_world.shape
    base = torch.ones(batch, height, width, 1, device=h_world.device, dtype=h_world.dtype)
    if lz <= 1e-4 or steps < 2:
        return base
    cols = torch.arange(width, device=h_world.device, dtype=h_world.dtype)
    rows = torch.arange(height, device=h_world.device, dtype=h_world.dtype)
    base_col, base_row = torch.meshgrid(cols, rows, indexing="xy")
    base_col = base_col.reshape(1, height * width)
    base_row = base_row.reshape(1, height * width)
    h0 = h_world.reshape(batch, height * width)

    t0 = 1.5 / height  # skip the immediate neighbourhood to avoid self-shadowing
    t_exit = ((h_world.amax() - h0) / lz).clamp(min=t0, max=math.hypot(width / height, 1.0))
    fracs = torch.linspace(0.0, 1.0, steps, device=h_world.device, dtype=h_world.dtype)
    t = t0 + (t_exit - t0).unsqueeze(-1) * fracs  # (B, H*W, K)

    dx_pix = lx * height  # world x spans 1/height per column
    dy_pix = -ly * height  # world y is up, rows go down
    px = base_col.unsqueeze(-1) + dx_pix * t
    py = base_row.unsqueeze(-1) + dy_pix * t
    gx = (px + 0.5) / width * 2.0 - 1.0
    gy = (py + 0.5) / height * 2.0 - 1.0
    grid = torch.stack((gx, gy), dim=-1).permute(0, 2, 1, 3)  # (B, K, H*W, 2)
    sampled = F.grid_sample(h_world.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ray_z = h0.unsqueeze(1) + t.permute(0, 2, 1) * lz  # (B, K, H*W)
    vis = ((ray_z - sampled.squeeze(1)) / max(thickness, 1e-6) + 1.0).clamp(0.0, 1.0)
    return vis.amin(dim=1).reshape(batch, height, width, 1)


class BBRelightLight(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BBRelightLight",
            display_name="Relight Light",
            category="image/relight",
            description="Define one light for the Relight (Intrinsic) node. "
            "Colors are converted from sRGB to linear; intensities are in linear units.",
            inputs=[
                io.DynamicCombo.Input("type", options=[
                    io.DynamicCombo.Option("directional", [
                        io.Color.Input("color", default="#ffffff"),
                        io.Float.Input("intensity", default=1.0, min=0.0, max=100.0, step=0.01),
                        io.Float.Input("azimuth", default=45.0, min=-360.0, max=360.0, step=1.0,
                                       tooltip="Direction in the image plane: 0 = from the right, 90 = from the top."),
                        io.Float.Input("elevation", default=45.0, min=0.0, max=90.0, step=1.0,
                                       tooltip="Tilt out of the image plane: 0 = grazing along the surface, 90 = facing it head-on."),
                    ]),
                    io.DynamicCombo.Option("point", [
                        io.Color.Input("color", default="#ffffff"),
                        io.Float.Input("intensity", default=0.25, min=0.0, max=100.0, step=0.01,
                                       tooltip="Radiant intensity; illuminance falls off with the inverse square of distance in world units (image height = 1)."),
                        io.Float.Input("x", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Horizontal position in the image."),
                        io.Float.Input("y", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Vertical position in the image."),
                        io.Float.Input("height", default=0.5, min=0.0, max=10.0, step=0.01,
                                       tooltip="Distance out of the image plane toward the viewer, in world units."),
                    ]),
                    io.DynamicCombo.Option("spot", [
                        io.Color.Input("color", default="#ffffff"),
                        io.Float.Input("intensity", default=0.25, min=0.0, max=100.0, step=0.01,
                                       tooltip="Radiant intensity; illuminance falls off with the inverse square of distance in world units (image height = 1)."),
                        io.Float.Input("x", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Horizontal position in the image."),
                        io.Float.Input("y", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Vertical position in the image."),
                        io.Float.Input("height", default=0.5, min=0.0, max=10.0, step=0.01,
                                       tooltip="Distance out of the image plane toward the viewer, in world units."),
                        io.Float.Input("azimuth", default=0.0, min=-360.0, max=360.0, step=1.0,
                                       tooltip="Beam direction in the image plane, same convention as directional lights."),
                        io.Float.Input("elevation", default=90.0, min=0.0, max=90.0, step=1.0,
                                       tooltip="Beam tilt: 90 = shining straight into the scene."),
                        io.Float.Input("inner_angle", default=20.0, min=0.1, max=89.0, step=1.0,
                                       tooltip="Full cone angle (degrees) at which the falloff starts."),
                        io.Float.Input("outer_angle", default=30.0, min=0.1, max=89.0, step=1.0,
                                       tooltip="Full cone angle (degrees) at which the light reaches zero."),
                    ]),
                    io.DynamicCombo.Option("ambient", [
                        io.Color.Input("color", default="#ffffff"),
                        io.Float.Input("intensity", default=0.1, min=0.0, max=100.0, step=0.01),
                    ]),
                ]),
            ],
            outputs=[RelightLightType.Output(display_name="light")],
        )

    @classmethod
    def execute(cls, type) -> io.NodeOutput:
        kind = type["type"]
        light = {
            "type": kind,
            "color": parse_color(type["color"]),
            "intensity": float(type["intensity"]),
        }
        if kind == "directional":
            light["direction"] = direction_from_angles(type["azimuth"], type["elevation"])
        elif kind in ("point", "spot"):
            light["x"] = float(type["x"])
            light["y"] = float(type["y"])
            light["height"] = float(type["height"])
        if kind == "spot":
            d = direction_from_angles(type["azimuth"], type["elevation"])
            light["aim"] = (-d[0], -d[1], -d[2])
            inner = float(type["inner_angle"])
            outer = float(type["outer_angle"])
            light["inner_angle"] = min(inner, outer)
            light["outer_angle"] = max(inner, outer)
        return io.NodeOutput(light)


class BBRelight(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BBRelight",
            display_name="Relight (Intrinsic)",
            category="image/relight",
            description="Relight an image from its intrinsic maps: albedo (sRGB), normal map, and an optional "
            "depth map (bright = near, Marigold convention). Shading is computed in linear space with a Lambert "
            "diffuse term, optional GGX specular, and optional depth-based shadows for directional lights. "
            "Connect Relight Light nodes to add lights.",
            inputs=[
                io.Image.Input("albedo", tooltip="sRGB base color with shading removed, e.g. from Marigold V2 albedo."),
                io.Image.Input("normal", tooltip="Tangent-space normal map, e.g. from Marigold V2 normals or MoGe."),
                io.Combo.Input("normal_format", options=["opengl", "directx"], default="opengl",
                               tooltip="Green channel convention of the normal map. OpenGL: green = up (Blender, Substance, Marigold). DirectX: green = down (Unreal)."),
                io.Image.Input("depth", optional=True,
                               tooltip="Normalized depth, bright = near. Required for shadows; also gives point/spot lights a surface to hover above."),
                io.Float.Input("depth_scale", default=1.0, min=0.0, max=100.0, step=0.01, advanced=True,
                               tooltip="World-space height range of the depth map (image height = 1 world unit)."),
                io.Boolean.Input("specular", default=False, tooltip="Add a GGX specular term on top of the diffuse shading."),
                io.Float.Input("roughness", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True),
                io.Image.Input("roughness_map", optional=True, advanced=True,
                               tooltip="Multiplied with the roughness scalar; grayscale map."),
                io.Float.Input("specular_level", default=0.04, min=0.0, max=1.0, step=0.005, advanced=True,
                               tooltip="F0 reflectance at normal incidence; 0.04 is typical for dielectrics."),
                io.Boolean.Input("shadows", default=False, advanced=True,
                                 tooltip="Screen-space heightfield shadows for directional lights. Requires the depth input."),
                io.Int.Input("shadow_steps", default=32, min=4, max=256, advanced=True),
                io.Float.Input("shadow_thickness", default=0.02, min=0.001, max=1.0, step=0.005, advanced=True,
                               tooltip="Depth tolerance of the shadow test; larger values soften and shrink shadows."),
                io.Float.Input("exposure", default=0.0, min=-10.0, max=10.0, step=0.1, advanced=True,
                               tooltip="Exposure in stops, applied in linear space before the sRGB encode."),
                io.Autogrow.Input("lights",
                                  template=io.Autogrow.TemplatePrefix(RelightLightType.Input("light"), prefix="light_", min=0, max=8),
                                  tooltip="Relight Light nodes to shade with. Up to 8."),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(cls, albedo, normal, normal_format, depth=None, depth_scale=1.0, specular=False, roughness=0.5,
                roughness_map=None, specular_level=0.04, shadows=False, shadow_steps=32, shadow_thickness=0.02,
                exposure=0.0, lights=None) -> io.NodeOutput:
        batch, height, width = albedo.shape[0], albedo.shape[1], albedo.shape[2]
        albedo_lin = srgb_to_linear(albedo[..., :3].float())
        alpha = albedo[..., 3:4] if albedo.shape[-1] == 4 else None

        normal = _resize_to(normal, height, width)
        normals = F.normalize(normal[..., :3].float() * 2.0 - 1.0, dim=-1)
        if normal_format == "directx":
            normals = normals * normals.new_tensor([1.0, -1.0, 1.0])

        h_world = None
        if depth is not None:
            depth = _resize_to(depth, height, width)
            h_world = depth[..., :3].mean(dim=-1).float() * depth_scale

        light_list = [light for light in (lights or {}).values() if light is not None]
        if shadows and h_world is None and any(light["type"] == "directional" for light in light_list):
            raise ValueError("Relight: shadows are enabled but no depth map was provided.")

        if specular and roughness_map is not None:
            roughness_map = _resize_to(roughness_map, height, width)
            rough = (roughness * roughness_map[..., :3].mean(dim=-1, keepdim=True).float()).clamp(min=0.02, max=1.0)
        else:
            rough = min(max(roughness, 0.02), 1.0)

        device, dtype = albedo_lin.device, albedo_lin.dtype
        positions = None
        out = torch.zeros_like(albedo_lin)
        for light in light_list:
            kind = light["type"]
            color = torch.tensor(light["color"], device=device, dtype=dtype) * light["intensity"]
            if kind == "ambient":
                out = out + albedo_lin * color
                continue
            if kind == "directional":
                light_vec = torch.tensor(light["direction"], device=device, dtype=dtype).view(1, 1, 1, 3)
                attenuation = None
            else:
                if positions is None:
                    positions = _pixel_positions(height, width, h_world, batch, device, dtype)
                aspect = width / height
                light_pos = torch.tensor([(light["x"] - 0.5) * aspect, 0.5 - light["y"], light["height"]], device=device, dtype=dtype)
                light_vec = light_pos - positions
                dist_sq = (light_vec * light_vec).sum(dim=-1, keepdim=True)
                light_vec = light_vec / dist_sq.sqrt().clamp(min=1e-6)
                attenuation = 1.0 / dist_sq.clamp(min=1e-6)
                if kind == "spot":
                    aim = torch.tensor(light["aim"], device=device, dtype=dtype)
                    cos_ang = -(light_vec * aim).sum(dim=-1, keepdim=True)
                    cos_inner = math.cos(math.radians(light["inner_angle"]))
                    cos_outer = math.cos(math.radians(light["outer_angle"]))
                    t = ((cos_ang - cos_outer) / max(cos_inner - cos_outer, 1e-6)).clamp(0.0, 1.0)
                    attenuation = attenuation * (t * t * (3.0 - 2.0 * t))
            n_dot_l = (normals * light_vec).sum(dim=-1, keepdim=True).clamp(min=0.0)
            if kind == "directional" and shadows and h_world is not None:
                n_dot_l = n_dot_l * shadow_march(h_world, light["direction"], shadow_steps, shadow_thickness)
            radiance = color.view(1, 1, 1, 3) if attenuation is None else color.view(1, 1, 1, 3) * attenuation
            out = out + albedo_lin * n_dot_l * radiance
            if specular and specular_level > 0.0:
                out = out + ggx_specular(normals, light_vec, n_dot_l, rough, specular_level) * n_dot_l * radiance

        result = linear_to_srgb(out * (2.0 ** exposure))
        if alpha is not None:
            result = torch.cat((result, alpha), dim=-1)
        return io.NodeOutput(result)
