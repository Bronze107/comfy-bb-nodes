# Plan: MiniMax H3 Timeline node

Design: `docs/superpowers/specs/2026-11-24-minimax-h3-timeline-design.md`

1. `minimax_nodes.py` — new module:
   - Module-scope imports of the stable pure helpers from
     `comfy_extras.nodes_minimax_h3` (`align_frame_count`, `temporal_shape`,
     `_resize`, `_encode_ref_audio`, canvas constants); the ref-encoding loop
     and keyframe resolution logic are written locally against those helpers
     (class `execute` signatures are the churn risk, pure functions are not).
   - Format tables: transition phrases (`cut → the camera cuts to`, ...) and
     the camera vocabulary combo → sentence map from guide §4.3.
   - Slot handling: collect the `kf_*` kwargs of the first `slot_count`
     slots, resolve negative frames against `frame_count`, validate fit
     (Add Guide contract), sort by frame; frame 0, the last frame and
     same-frame slots merge into the current shot instead of opening a
     degenerate one. Slot images are sockets; frame/transition/camera/text
     are widgets (frontend 1.16 dropped serializable forceInput widgets, so
     the timeline JS needs writable widgets), shown/hidden by
     `web/js/minimax_timeline.js` on the `slot_count` widget. The same JS
     draws a custom timeline widget: click to add a keyframe (reuses an
     untouched slot or bumps `slot_count`), drag a marker to move its frame.
   - Prompt assembler: alignment-line mode selection (I2VA / L2VA / FL2VA /
     none), shot assembly with `At MM:SS.mmm` cut times and keyframe
     phrasing, field-marker passthrough detection, `overall_soundscape` /
     `non_diegetic_music` tail with `N/A` default.
   - `MiniMaxH3Timeline` (v3 `io` schema): builds the AV latent via
     `temporal_shape`, emits one unified `minimax_ref_items` list (keyframe
     pictures first, then ref images/videos/audios) for `clip.tokenize`,
     sets `minimax_keyframes` for keyframes only and `minimax_refs` for
     refs only, outputs `positive` + `latent`.
2. `tests/test_minimax_timeline.py` — importlib-loaded tests for duration
   snapping, alignment-line modes, shot/cut/transition/camera assembly,
   unified picture numbering, passthrough, slot validation, latent shape,
   schema round-trip.
3. `__init__.py` — `WEB_DIRECTORY = "./web"`, import `MiniMaxH3Timeline`
   from `minimax_nodes`, add to `BBExtension.get_node_list`.

Manual step before merge (from the spec's Testing section): run one I2VA and
one multi-shot dissolve prompt assembled by the node through a real H3
generation and confirm cut times are honored.

Verification: `"E:\ComfyUI_windows_portable\python_embeded\python.exe" -m
pytest custom_nodes/comfy-bb-nodes/tests -q` from the ComfyUI root, then the
manual generation above.
