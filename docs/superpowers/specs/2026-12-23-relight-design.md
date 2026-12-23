# Relight (Intrinsic) — design

## Goal

Local, physically-motivated image relighting from user-supplied intrinsic maps
(albedo, normal map, optional depth). No model loading, no network. Maps come
from the native geometry-estimation models: Marigold V2 (albedo + normals),
MoGe / Depth Anything 3 (depth).

## Nodes

### `BBRelightLight` ("Relight Light", `image/relight`)

Defines one light via a `DynamicCombo` on `type`:

- `directional`: color, intensity, azimuth (in image plane, 0 = +x/right,
  90 = +y/up), elevation (tilt out of plane toward viewer, 90 = head-on).
- `point`: color, intensity, x/y (0..1 image-relative), height above the z=0
  reference plane. Physical inverse-square falloff.
- `spot`: point params + beam azimuth/elevation (aimed into the scene) +
  inner/outer cone angle with smoothstep falloff. inner > outer is swapped.
- `ambient`: color, intensity (flat albedo × color × intensity).

Outputs a `RELIGHT_LIGHT` custom type: a small plain-Python dict
(`type`, linear `color` tuple, `intensity`, type-specific params). No tensors.

### `BBRelight` ("Relight (Intrinsic)", `image/relight`)

Inputs: `albedo`, `normal`, `normal_format` (opengl/directx green-channel
convention), optional `depth` (bright = near, Marigold convention) +
`depth_scale`, GGX block (`specular`, `roughness`, optional `roughness_map`,
`specular_level` = F0), shadow block (`shadows`, `shadow_steps`,
`shadow_thickness`), `exposure` (stops), and an `Autogrow` of 0–8
`RELIGHT_LIGHT` sockets.

## Math

- Coordinate system: x right, y up, z toward viewer, orthographic camera,
  image height = 1 world unit. Pixel position
  `P = (aspect*((col+.5)/W - .5), .5 - (row+.5)/H, depth*depth_scale)`.
  View direction V = (0,0,1).
- All shading in fp32 linear; albedo decoded with the exact piecewise sRGB
  EOTF, output re-encoded. Alpha passes through untouched.
- Diffuse: Lambert `albedo * max(0, N·L) * E` (π folded into intensity units).
- Point/spot: `E = color * intensity / d²`; spot multiplies by
  `smoothstep(cos outer, cos inner, cos angle)`.
- GGX: standard D (Trowbridge-Reitz), Schlick G with k = (r+1)²/8, Schlick
  Fresnel from F0; half-vector from L + V.
- Shadows: screen-space heightfield march along the directional light's
  projected 2D direction, K steps sampled with one `grid_sample` call (steps
  folded into the grid's output height), per-step visibility
  `clamp((ray_z - sample_z)/thickness + 1)`, minimum over steps gives soft
  penumbra. Only for directional lights with depth present.
- Normals/depth/roughness maps at mismatched resolutions are bilinearly
  resized to the albedo grid.

## Performance

≤8 Python-level light iterations over vectorized GPU tensors, fp32, no
CPU↔GPU transfers, no einops, no persistent state. Shadow marching is a single
`grid_sample` per shadowed directional light.

## Limitations

- Orthographic camera (2.5D relight); perspective FOV from MoGe intrinsics is
  not used.
- Shadows are directional-only and approximate (relative depth, screen space).
- Point/spot lights do not cast shadows.
