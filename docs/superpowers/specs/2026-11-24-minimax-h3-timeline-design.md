# MiniMax H3 Timeline — Design

## Goal

A MiniMax H3 workflow currently chains `MiniMaxH3ReferenceToVideo` → several
`MiniMaxH3AddGuide` nodes and still leaves all shot/cut formatting to the user,
who must hand-write `[Shot N] At 00:SS.mmm` cut times and `<Picture N>` labels
in exactly the grammar MiniMax's prompt guide defines. One new node owns the
timeline: it takes a duration, optional keyframe slots (image + frame +
transition + camera + per-shot text), and optional references, then outputs
the conditioning with an auto-assembled prompt skeleton plus the AV latent.
Cut times and picture labels are computed from the same frame grid as the
latent, so prompt timing can never drift from the video duration.

## Background

Official prompt grammar (MiniMax-AI/MiniMax-H3 `.claude/skills/h3-prompt-writing`):

- `[Shot 1]` has no timestamp; later shots open with `At MM:SS.mmm` cut times.
- Keyframes are referenced as `<Picture N>` inline: `the shot begins from
  <Picture 1>`, `the shot's keyframe corresponds to <Picture 2>`.
- Ordinary cuts: `the camera cuts to` / `the shot transitions to`;
  cross-dissolve / fade / wipe are reserved for explicitly requested
  transitions — a node widget selection is that explicit request.
- Camera vocabulary (Push In, Pan Left, Static Shot, ...) is written as a
  natural English action inside the shot.
- Alignment instruction is the first line and differs by mode (I2VA / FL2VA /
  L2VA); `S.SS` durations use exactly two decimals.

Core tokenizer facts (`comfy/text_encoders/minimax.py`):

- `tokenize_with_weights` is **either/or**: when `minimax_ref_items` is passed
  the `images` branch is skipped entirely. A node cannot present keyframe
  images through `images=` and references through `minimax_ref_items` in one
  call.
- Both paths emit the same presentation (`<Picture i>: ` + vision block), so
  a keyframe image can ride in the ref list as an `image` item and get a
  `<Picture i>` label with identical encoder-visible text to the trained
  FL2VA path.
- Labels are 1-based counters **per type** in list order (images, then
  videos, then audios). `<Video k>` / `<Audio j>` numbering is independent of
  pictures.

Core conditioning facts (`comfy_extras/nodes_minimax_h3.py`):

- The trained keyframe path is dual-channel: picture enters the tokenizer
  presentation AND the frame-anchored latent enters `minimax_keyframes`
  (re-injected every step, never denoised).
- `minimax_refs` (DiT reference blocks) and `minimax_keyframes` are separate
  conditioning keys and do not conflict.
- Frame grid: `align_frame_count` (17k+5), 24 fps, `temporal_shape` derives
  video latent T and audio latent frames.

## Behavior

### Inputs

- `clip` (required), `vae` (optional), `audio_vae` (optional)
- `prompt` (multiline): Shot 1 body — style, scene, first actions, dialogue.
- `duration` (float seconds, default 5.0): frames = `align_frame_count(
  max(5, round(duration * 24)))`, capped at the core max of 3600 frames.
- `width`, `height` (step 32, defaults 1344×768).
- Keyframe slots with a visual timeline: a `slot_count` widget (default 1)
  and a `web/js/minimax_timeline.js` extension toggle `input.hidden` /
  `widget.hidden` for the `kf_*_0..8` groups (the schema still declares all
  of them, so hiding keeps links intact and validation consistent). A custom
  canvas widget right under `slot_count` draws the timeline over the
  duration — second ticks, keyframe markers (filled = carries a batch
  picture, hollow = cut-only), total frames and anchored picture count.
  Clicking empty timeline space adds a keyframe (reusing an untouched slot,
  else bumping `slot_count`); dragging a marker sets its `kf_frame_i` widget;
  clicking a marker selects its slot. The frame/transition/camera/text inputs
  are widgets (the frontend dropped serializable forceInput widgets in 1.16,
  so sockets cannot store values the timeline can write). Each slot:
  - `kf_frame_i` (int widget, default 0, negative counts from the end)
  - `kf_transition_i` (combo widget: `cut` / `cross dissolve` / `fade` /
    `wipe`, default `cut`) — only used when the slot opens a new shot
  - `kf_camera_i` (optional combo widget, vocabulary from guide §4.3:
    Static Shot, Zoom In/Out, Push In/Pull Out, Pan Left/Right,
    Truck Left/Right, Tilt Up/Down, Pedestal Up/Down, Arc Shot,
    Tracking Shot, POV, Shake Slightly/Strongly, Roll
    Clockwise/Counterclockwise)
  - `kf_text_i` (optional multiline widget): this shot's creative description
    (actions, dialogue with `<d>`/speaker IDs — the node never touches these)
  Inputs beyond `slot_count` are hidden and ignored, even if connected.
- Keyframe pictures come from one `kf_images` batch input instead of
  per-slot sockets (this frontend cannot hide raw image sockets —
  `drawSlots` ignores `input.hidden` and only widget-input slots hide when
  unconnected). Pictures anchor the slots in timeline order (earliest frame
  first): image 1 → earliest slot, image 2 → the next, and so on. Slots
  beyond the batch are cut-only anchors; images beyond the slots are
  ignored. An untouched slot (default frame, no text, default
  transition/camera) survives only to carry pictures the explicit slots
  cannot (`batch - configured` of them), so default slots never steal a
  picture from an explicitly placed marker. The backend echoes the anchored
  picture count as `ui.kf_batch`, which the timeline uses to draw filled vs
  hollow markers (optimistically filled before the first run).
- Selection: clicking a timeline dot selects that slot; only the selected
  slot's widget group is shown (the timeline is the slot selector). Hidden
  slots keep their values — frontend sources confirm `widget.hidden` is
  display-only and does not affect workflow serialization or prompt
  submission. Clicking empty timeline space adds a keyframe and selects it.
  The selected dot renders with a white ring. Selection is session state,
  reset to slot 0 on reload.
- References, same Autogrows and semantics as core `MiniMaxH3ReferenceToVideo`
  (`ref_images`, `ref_videos`, `ref_video_audios`, `ref_audios`,
  `ref_image_size` combo `match`/`max`).
- `overall_soundscape`, `non_diegetic_music` (optional strings).

### Outputs

- `positive` (Conditioning), `latent` (MiniMax H3 AV Latent), `prompt`
  (String) — the latent is emitted so no `EmptyMiniMaxH3LatentAV` is needed
  and keyframe indices validate against the node's own frame grid; the
  prompt output shows the final assembled text for inspection.

### Keyframe ↔ picture numbering

All pictures share one numbering namespace. Keyframe pictures come first
(sorted by resolved frame), then reference images; both are emitted as
`image` items in one `minimax_ref_items` list, so the tokenizer's counter
assigns `<Picture 1..K>` to keyframes and `<Picture K+1..>` to ref images.
Ref videos/audios keep their independent `<Video k>` / `<Audio j>` counters.
The DiT payload stays split: keyframes → `minimax_keyframes` only, refs →
`minimax_refs` only (no keyframe picture is duplicated as a ref block).

### Prompt assembly

1. **Alignment line** (first line, when keyframe images exist), derived from
   slot data — no mode input:
   - exactly one keyframe at frame 0 → I2VA sentence:
     `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
   - exactly one keyframe at the last frame → L2VA sentence with `S.SS` =
     `frame_count / 24`.
   - otherwise → FL2VA multi-alignment listing every keyframe picture with
     its containing shot and `T.TT` second mark.
2. **Body**: `[Shot 1] <prompt>`, then slots sorted by resolved frame. A slot
   with frame > 0 opens a new shot: `[Shot k] At MM:SS.mmm, <transition
   phrase> <camera sentence> <kf_text>`, where the transition phrase maps
   `cut → the camera cuts to`, `cross dissolve → the shot cross-dissolves
   to`, `fade → the shot fades to`, `wipe → the shot wipes to`, and a chosen
   camera renders as its guide-vocabulary sentence (e.g. `The camera pushes
   in ...`). Keyframe pictures are woven into their containing shot with
   guide phrasing (`the shot begins from <Picture j>` at frame 0,
   `the shot's keyframe corresponds to <Picture j>` mid-shot,
   `the shot ends on <Picture j>` for a slot at the last frame).
3. **Trailing fields**: `overall_soundscape: <value or N/A>` and
   `non_diegetic_music: <value or N/A>`.
4. **Passthrough**: if `prompt` already contains a field marker
   (`integrated_multimodal_description:`, `detailed_description:`, or
   `subject_definitions:`) it is treated as a complete hand-written body —
   the node only prepends the alignment line when keyframes exist and never
   appends the skeleton fields.

### References

Encoded exactly as in core `MiniMaxH3ReferenceToVideo` (vision sizing
`match`/`max`, 2 fps video sampling with timestamps, audio encoding via
`audio_vae`, `minimax_refs` blocks). Keyframe images do not enter
`minimax_refs`.

## Edge cases

- `kf_frame_i` outside `[0, frame_count)` after negative resolution, or a
  multi-frame clip slot that does not fit → clear ValueError, same contract
  as `MiniMaxH3AddGuide` (the timeline is node-owned, so an out-of-range
  index is a user error, not something to clamp silently).
- Two slots on the same frame: the second does not open a new shot; its text
  and picture (if any) merge into that shot. Cut times stay strictly
  increasing by construction.
- A slot at the last frame does not open a new shot either (a 1-frame shot
  is degenerate); it merges into the final shot as `the shot ends on
  <Picture j>`, matching the L2VA grammar where the last frame belongs to
  the final shot.
- Slot at frame 0: no new shot — the picture anchors Shot 1 and `kf_text` is
  appended to Shot 1's body.
- Keyframe image without `vae`: picture conditions the text encoder only (no
  `minimax_keyframes` entry), matching the ref2va vae-less path.
- No keyframe slots: no alignment line; the node degrades to a t2va
  conditioning + latent generator.
- Reference videos need ≥ 5 frames, cropped to the 17k+5 grid — same
  validation as core.
- Empty `overall_soundscape` → `N/A` (documented default; the guide reserves
  N/A for requested silence, so the tooltip says to write real ambience or
  an explicit `N/A`).

## Node definition

New module `minimax_nodes.py`, registered in `__init__.py`. Category
`model/conditioning/minimax`, matching core MiniMax nodes.

### MiniMaxH3Timeline

- **node_id**: `MiniMaxH3Timeline`
- **display_name**: "MiniMax H3 Timeline"
- **inputs / outputs**: as listed above; outputs `positive` + `latent`.
- No pass-through outputs for refs or keyframe images; the conditioning owns
  them.

## Testing

`tests/test_minimax_timeline.py` loads `minimax_nodes.py` via importlib:

- duration snapping (`align_frame_count`, cap) and latent shape match
  `temporal_shape`
- alignment-line mode selection (I2VA / L2VA / FL2VA / none) and `S.SS`
  formatting
- shot assembly: cut time format, transition phrases, camera sentences,
  keyframe phrasing per position
- unified picture numbering with refs present; keyframes never leak into
  `minimax_refs`
- passthrough when the prompt already carries field markers
- out-of-range / duplicate-frame slot behavior
- schema defines (v3 `define_schema` round-trip)

A prompt-syntax check against real weights is a manual step before merging:
run 2–3 assembled prompts (one I2VA, one multi-shot with dissolve) through
the stock `MiniMaxH3ImageToVideo`-equivalent graph and confirm the sampler
accepts the conditioning and the video honors cut times.

## Non-goals

- No LLM rewrite of the six-section Ref2VA format — refs use plain
  `<Picture i>/<Video k>/<Audio j>` tags; heavy rewrites stay in external
  agents with the official skill.
- No per-slot audio guides (a `kf_audio` would need a third parallel
  Autogrow); audio anchoring stays with `Add Guide for MiniMax H3`.
- No `<scenetrans>` / `<cutoff>` auto-insertion for dialogue crossing cuts
  (v2 candidate once the base grammar is validated on real weights).
- No model patching or sampler changes; the node only builds conditioning
  and the empty AV latent.
