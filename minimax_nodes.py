"""MiniMax H3 Timeline: duration, keyframe slots, references, and prompt assembly in one node.

The prompt skeleton follows MiniMax's official prompt-writing grammar:
[Shot 1] carries no timestamp, later shots open with `At MM:SS.mmm` cut times,
keyframes are referenced inline as <Picture N>. Keyframe pictures ride the
tokenizer's ref list (the `images=` branch is skipped when ref items are
present) while their latents go to `minimax_keyframes`, reproducing the
trained FL2VA dual channel. Keyframe pictures are numbered before reference
images, so <Picture 1..K> are the keyframes and refs continue at K+1.
"""

import math

import nodes
import node_helpers
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_extras.nodes_minimax_h3 import (
    CANVAS_MULTIPLE,
    FPS,
    REF_IMAGE_SHORT_EDGE,
    _empty_av_latent,
    _encode_ref_audio,
    _resize,
    adapt_canvas,
    align_frame_count,
)
from comfy_api.latest import ComfyExtension, io

MAX_SLOTS = 9
# largest 17k+5 frame count within the core latent node's 3600 frame cap
MAX_FRAMES = 3592

TRANSITIONS = ["cut", "cross dissolve", "fade", "wipe"]
TRANSITION_PHRASES = {
    "cut": "the camera cuts to",
    "cross dissolve": "the shot cross-dissolves to",
    "fade": "the shot fades to",
    "wipe": "the shot wipes to",
}

CAMERA_PHRASES = {
    "Static Shot": "The camera holds a static shot.",
    "Zoom In": "The camera zooms in.",
    "Zoom Out": "The camera zooms out.",
    "Push In": "The camera pushes in.",
    "Pull Out": "The camera pulls out.",
    "Pan Left": "The camera pans left.",
    "Pan Right": "The camera pans right.",
    "Truck Left": "The camera trucks left.",
    "Truck Right": "The camera trucks right.",
    "Tilt Up": "The camera tilts up.",
    "Tilt Down": "The camera tilts down.",
    "Pedestal Up": "The camera moves up.",
    "Pedestal Down": "The camera moves down.",
    "Arc Shot": "The camera arcs around the subject.",
    "Tracking Shot": "The camera follows the moving subject.",
    "POV": "The shot shows the subject's point of view.",
    "Shake Slightly": "The camera shakes slightly.",
    "Shake Strongly": "The camera shakes strongly.",
    "Roll Clockwise": "The camera rolls clockwise.",
    "Roll Counterclockwise": "The camera rolls counterclockwise.",
}
CAMERAS = ["none"] + list(CAMERA_PHRASES)

FIELD_MARKERS = ("integrated_multimodal_description:", "detailed_description:", "subject_definitions:")


def _cut_time(frame_index):
    seconds = frame_index / FPS
    return "At %02d:%06.3f" % (seconds // 60, seconds % 60)


def _keyframe_phrase(picture, index, frame_count):
    if index == 0:
        return "the shot begins from <Picture %d>." % picture
    if index == frame_count - 1:
        return "the shot ends on <Picture %d>." % picture
    return "the shot's keyframe corresponds to <Picture %d>." % picture


def _alignment_line(frame_count, slots, shot_opens):
    pics = [s for s in slots if s["picture"] is not None]
    if not pics:
        return None

    def shot_of(index):
        num = 1
        for i, open_frame in enumerate(shot_opens):
            if open_frame <= index:
                num = i + 1
        return num

    if len(pics) == 1:
        s = pics[0]
        if s["index"] == 0:
            return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        if s["index"] == frame_count - 1:
            return ("How the reference pictures align with the target video — <Picture 1> (from [Shot %d]) "
                    "aligns with the %.2f-second mark of the target video."
                    % (shot_of(s["index"]), frame_count / FPS))
    parts = ["Picture %d (from Shot %d) aligns with the %.2f-second mark of the target video"
             % (s["picture"], shot_of(s["index"]), s["index"] / FPS) for s in pics]
    return "How the reference pictures align with the target video — " + "; ".join(parts) + "."


def _append_sentence(body, fragment):
    """Append a full sentence to a shot body, terminating the body first when the
    user's text has no trailing punctuation so the two do not run together."""
    if body and body[-1] not in ".!?":
        body += "."
    return (body + " " + fragment).strip()


def _assemble_prompt(prompt, frame_count, slots, soundscape, music):
    """Build the final prompt text. `slots` must be sorted and frame-resolved;
    each slot gets a `picture` number when it carries an image."""
    n = 0
    for s in slots:
        if s["image"] is not None:
            n += 1
            s["picture"] = n
        else:
            s["picture"] = None

    shot_opens = [0]
    shots = [prompt.strip()]
    for s in slots:
        # frame 0 belongs to Shot 1; the last frame and same-frame slots merge
        # into the current shot instead of opening a degenerate one
        if 0 < s["index"] < frame_count - 1 and s["index"] > shot_opens[-1]:
            shot_opens.append(s["index"])
            shots.append("[Shot %d] %s, %s " % (len(shots) + 1, _cut_time(s["index"]), TRANSITION_PHRASES[s["transition"]])
                         + (s["text"] or "the next scene."))
        elif s["text"]:
            target = 0 if s["index"] == 0 else len(shots) - 1
            shots[target] = _append_sentence(shots[target], s["text"])
        additions = []
        if s["camera"] != "none":
            additions.append(CAMERA_PHRASES[s["camera"]])
        if s["picture"] is not None:
            additions.append(_keyframe_phrase(s["picture"], s["index"], frame_count))
        if additions:
            shots[-1] = _append_sentence(shots[-1], " ".join(additions))
    if shots[0]:
        shots[0] = "[Shot 1] " + shots[0]
    elif any(t.strip() for t in shots[1:]):
        shots[0] = "[Shot 1]"
    body = " ".join(t for t in shots if t.strip())

    alignment = _alignment_line(frame_count, slots, shot_opens)
    if any(marker in prompt for marker in FIELD_MARKERS):
        # a hand-written complete body: only the alignment line may be prepended
        if alignment is None:
            return prompt.strip()
        return alignment + "\n\n" + prompt.strip()

    lines = []
    if alignment is not None:
        lines.append(alignment)
        lines.append("")
    lines.append("integrated_multimodal_description: " + body)
    lines.append("")
    lines.append("overall_soundscape: " + (soundscape.strip() or "N/A"))
    lines.append("")
    lines.append("non_diegetic_music: " + (music.strip() or "N/A"))
    return "\n".join(lines)


def _collect_slots(slots, slot_count, frame_count, n_images=0):
    """Collect the kf_* kwargs of the first slot_count slots, resolve negative
    frames, validate fit, and sort by frame. Untouched slots (default frame and
    empty text) are kept only to carry batch pictures that explicit slots
    cannot: `n_images - configured` of them, the rest are dropped."""
    count = max(0, min(MAX_SLOTS, int(slot_count or 0)))
    items = []
    n_configured = 0
    for i in range(count):
        frame = slots.get("kf_frame_%d" % i) or 0
        text = (slots.get("kf_text_%d" % i) or "").strip()
        transition = slots.get("kf_transition_%d" % i) or "cut"
        camera = slots.get("kf_camera_%d" % i) or "none"
        untouched = not text and frame == 0 and transition == "cut" and camera == "none"
        if not untouched:
            n_configured += 1
        index = frame if frame >= 0 else frame_count + frame
        if index < 0 or index >= frame_count:
            raise ValueError("slot %d frame_idx %s is outside the video's %d frames" % (i, frame, frame_count))
        items.append((untouched, {"index": index, "image": None, "text": text, "transition": transition, "camera": camera}))
    spare = max(0, n_images - n_configured)
    out = []
    for untouched, entry in items:
        if untouched:
            if spare <= 0:
                continue
            spare -= 1
        out.append(entry)
    out.sort(key=lambda s: s["index"])
    return out


def _reference_blocks(width, height, frame_count, vae, audio_vae, ref_image_size,
                      ref_images, ref_videos, ref_video_audios, ref_audios, ref_items):
    """Reference payloads exactly as core MiniMaxH3ReferenceToVideo builds them;
    tokenizer presentation items are appended to ref_items in the same pass."""
    ref_blocks = []

    for img in (ref_images or {}).values():
        if img is None:
            continue
        h, w = img.shape[1], img.shape[2]
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt((width * height) / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        resized = _resize(img[:1], tw, th, "disabled")
        ref_items.append({"type": "image", "data": resized})
        if vae is not None:
            z = vae.encode(resized)
            ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})

    ref_video_audios = ref_video_audios or {}
    for name, video_frames in (ref_videos or {}).items():
        if video_frames is None:
            continue
        soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
        vh, vw = video_frames.shape[1], video_frames.shape[2]
        cw, ch = adapt_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        frames = _resize(video_frames, cw, ch, "disabled")
        if frames.shape[0] > frame_count:
            frames = frames[:frame_count]
        n = frames.shape[0]
        if n < 5:
            raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
        while n % 17 != 5:
            n -= 1
        frames = frames[:n]
        if soundtrack is not None:
            ref_items.append({"type": "audio"})
        sample_idx = list(range(0, frames.shape[0], FPS // 2))
        ref_items.append({"type": "video", "data": frames[sample_idx],
                          "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
        if vae is None:
            continue
        z = vae.encode(frames)
        audio_latent, ref_audio_t = (None, 0)
        if soundtrack is not None and audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
        ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                           "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                           "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})

    for audio in (ref_audios or {}).values():
        if audio is None:
            continue
        ref_items.append({"type": "audio"})
        if audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

    return ref_blocks


class MiniMaxH3Timeline(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        slot_inputs = []
        for i in range(MAX_SLOTS):
            slot_inputs.extend([
                io.Int.Input("kf_frame_%d" % i, optional=True, default=0, min=-9999, max=9999,
                             tooltip="Frame of slot %d. 0 anchors Shot 1; above 0 the slot opens a new shot at this frame; negative counts from the end. Also settable by dragging its marker on the timeline." % i),
                io.Combo.Input("kf_transition_%d" % i, optional=True, options=TRANSITIONS, default="cut",
                               tooltip="Only used when slot %d opens a new shot." % (i + 1)),
                io.Combo.Input("kf_camera_%d" % i, optional=True, options=CAMERAS, default="none",
                               tooltip="Camera motion vocabulary of the MiniMax prompt guide, appended as its own sentence."),
                io.String.Input("kf_text_%d" % i, optional=True, default="", multiline=True,
                                tooltip="This shot's creative description. Dialogue keeps the guide's <d>[Language] ...</d> and (S1) format."),
            ])
        return io.Schema(
            node_id="MiniMaxH3Timeline",
            display_name="MiniMax H3 Timeline",
            category="model/conditioning/minimax",
            description="Duration, keyframe slots and references in one node. Add keyframes on the embedded "
                        "timeline (click to add, drag a marker to move it) and the cut times, <Picture N> labels "
                        "and shot skeleton are assembled from the official prompt grammar; a prompt output shows "
                        "the final text. A prompt that already contains field markers passes through untouched "
                        "(plus the alignment line).",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it keyframe pictures and reference images only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE, needed for reference audio."),
                io.Image.Input("kf_images", optional=True,
                               tooltip="Keyframe pictures, assigned to slots in timeline order: image 1 anchors the earliest frame, image 2 the next, and so on. Connect a batch (e.g. Load Image Batch) for several; slots beyond the batch are cut-only anchors. Each picture is cover-cropped to the canvas and numbered before reference images: keyframes are <Picture 1..K>, refs continue at K+1."),
                io.Float.Input("duration", default=5.0, min=5 / FPS, max=MAX_FRAMES / FPS, step=1 / FPS,
                               tooltip="Video length in seconds, snapped up to the model's 17k+5 frame grid at 24 fps (5.0s = 124 frames; trained range is ~124-362 frames)."),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                    tooltip="Reference image sizing. 'match' scales each ref (down only, keeping aspect) to the generation's pixel area; 'max' uses the reference pipeline's 2048px short edge for best identity fidelity. Reference tokens ride through every sampling step, so 'max' can be several times slower."),
                io.Autogrow.Input("ref_images", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image", tooltip="Reference image (downscaled to 2048 short edge if larger, never upscaled)"),
                        prefix="ref_image_", min=0, max=9)),
                io.Autogrow.Input("ref_videos", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video", tooltip="Reference video frames at 24 fps (2-15s)"),
                        prefix="ref_video_", min=0, max=3)),
                io.Autogrow.Input("ref_video_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_video_audio", tooltip="Soundtrack of the same-numbered reference video"),
                        prefix="ref_video_audio_", min=0, max=3)),
                io.Autogrow.Input("ref_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio"),
                        prefix="ref_audio_", min=0, max=3)),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True,
                                tooltip="Shot 1 body: style, scene, first actions, dialogue. Text that already contains integrated_multimodal_description:, detailed_description: or subject_definitions: is used as-is."),
                io.String.Input("overall_soundscape", optional=True, default="", multiline=True,
                                tooltip="Ambience and physical sounds across the full video; empty becomes N/A."),
                io.String.Input("non_diegetic_music", optional=True, default="", multiline=True,
                                tooltip="Background music only the audience hears; empty becomes N/A."),
                io.Int.Input("slot_count", optional=True, default=1, min=0, max=MAX_SLOTS,
                             tooltip="Number of visible keyframe slots. Inputs beyond this count are hidden and ignored, even if connected."),
                *slot_inputs,
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
                io.String.Output(display_name="prompt"),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, duration, width, height, slot_count=1,
                kf_images=None, vae=None, audio_vae=None, ref_image_size="match",
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None,
                overall_soundscape="", non_diegetic_music="", **slots) -> io.NodeOutput:
        latent, _ = _empty_av_latent(width, height, align_frame_count(max(5, min(MAX_FRAMES, round(duration * FPS)))))
        frame_count = sum(FRAME_PER_TOKEN[k % 5] for k in range(latent["samples"].tensors[0].shape[2]))

        n_images = int(kf_images.shape[0]) if kf_images is not None else 0
        timeline = _collect_slots(slots, slot_count, frame_count, n_images)
        # batch pictures anchor the earliest slots in timeline order; the rest are cut-only
        for k, s in enumerate(timeline[:n_images]):
            s["image"] = kf_images[k:k + 1]
        final_prompt = _assemble_prompt(prompt, frame_count, timeline, overall_soundscape, non_diegetic_music)

        # keyframe pictures first so the tokenizer numbers them <Picture 1..K>
        ref_items = []
        keyframes = []
        for s in timeline:
            if s["image"] is None:
                continue
            img = _resize(s["image"][:1], width, height, "center")
            ref_items.append({"type": "image", "data": img})
            if vae is not None:
                keyframes.append({"resolved_frame_index": s["index"], "latent": vae.encode(img)})

        ref_blocks = _reference_blocks(width, height, frame_count, vae, audio_vae, ref_image_size,
                                       ref_images, ref_videos, ref_video_audios, ref_audios, ref_items)

        tokens = clip.tokenize(final_prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        values = {}
        if keyframes:
            values["minimax_keyframes"] = keyframes
        if ref_blocks:
            values["minimax_refs"] = ref_blocks
        if values:
            cond = node_helpers.conditioning_set_values(cond, values)
        # echo the anchored picture count so the timeline can show which slots carry one
        return io.NodeOutput(cond, latent, final_prompt,
                             ui={"kf_batch": [sum(1 for s in timeline if s["image"] is not None)]})


class MiniMaxH3Extension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3Timeline]


async def comfy_entrypoint() -> MiniMaxH3Extension:
    return MiniMaxH3Extension()
