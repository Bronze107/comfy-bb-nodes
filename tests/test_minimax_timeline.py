import importlib.util
from pathlib import Path

import pytest
import torch

_IMPL = Path(__file__).resolve().parent.parent / "minimax_nodes.py"
_spec = importlib.util.spec_from_file_location("comfy_bb_minimax_nodes", _IMPL)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

_collect_slots = _impl._collect_slots
_assemble_prompt = _impl._assemble_prompt
_cut_time = _impl._cut_time
MiniMaxH3Timeline = _impl.MiniMaxH3Timeline
FPS = _impl.FPS


def slot(index, image=None, text="", transition="cut", camera="none"):
    return {"index": index, "image": image, "text": text, "transition": transition, "camera": camera}


def collect(frames, slot_count, n_images=0, **kw):
    return _collect_slots(kw, slot_count, frames, n_images)


def test_cut_time_format():
    assert _cut_time(0) == "At 00:00.000"
    assert _cut_time(96) == "At 00:04.000"
    assert _cut_time(141) == "At 00:05.875"
    assert _cut_time(252) == "At 00:10.500"


def test_collect_slots_validation_and_sorting():
    slots = collect(124, 3, kf_frame_1=100, kf_frame_0=50)
    assert [s["index"] for s in slots] == [50, 100]

    slots = collect(124, 2, kf_frame_0=-10, kf_text_0="a shot")
    assert [s["index"] for s in slots] == [114]

    with pytest.raises(ValueError):
        collect(124, 1, kf_frame_0=124)
    with pytest.raises(ValueError):
        collect(124, 1, kf_frame_0=-125)


def test_collect_slots_untouched_dropped_and_capped():
    assert collect(124, 9, **{"kf_frame_3": 60, "kf_text_3": "x"})[0]["index"] == 60
    # slot_count caps which kf_* inputs are even looked at
    assert collect(124, 2, kf_text_5="late slot") == []


def test_collect_slots_spares_untouched_for_batch_images():
    # untouched slots survive only to carry pictures the explicit slots cannot
    slots = collect(124, 3, 2, kf_frame_1=96)
    assert [s["index"] for s in slots] == [0, 96]
    slots = collect(124, 3, 1, kf_frame_1=96)
    assert [s["index"] for s in slots] == [96]
    assert collect(124, 3, 0) == []


def test_plain_prompt_skeleton():
    out = _assemble_prompt("A rainy street.", 124, [], "", "")
    assert out == (
        "integrated_multimodal_description: [Shot 1] A rainy street.\n"
        "\n"
        "overall_soundscape: N/A\n"
        "\n"
        "non_diegetic_music: N/A"
    )


def test_passthrough_prompt_with_field_markers():
    hand_written = "subject_definitions:\n<Subject 1> is a cat.\n\nsummary: [reference generation] ..."
    out = _assemble_prompt(hand_written, 124, [], "ignored", "ignored")
    assert out == hand_written


def test_passthrough_keeps_alignment_line():
    hand_written = "integrated_multimodal_description: [Shot 1] A quiet harbor."
    slots = [slot(0, image=object())]
    out = _assemble_prompt(hand_written, 124, slots, "", "")
    assert out.startswith("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n")
    assert out.endswith("[Shot 1] A quiet harbor.")


def test_i2va_alignment_for_first_frame_keyframe():
    slots = [slot(0, image=object())]
    out = _assemble_prompt("A woman by the train window.", 124, slots, "rain", "piano")
    assert out.splitlines()[0] == (
        "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    )
    assert "the shot begins from <Picture 1>." in out
    assert "overall_soundscape: rain" in out


def test_l2va_alignment_for_last_frame_keyframe():
    slots = [slot(123, image=object())]
    out = _assemble_prompt("A glass falls.", 124, slots, "", "")
    assert out.splitlines()[0] == (
        "How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the 5.17-second mark of the target video."
    )
    # the last frame merges into Shot 1 instead of opening a 1-frame shot
    assert "the shot ends on <Picture 1>." in out
    assert "[Shot 2]" not in out


def test_fl2va_multi_alignment_and_shot_numbers():
    slots = [slot(0, image=object()), slot(96, image=object(), text="she opens the umbrella", transition="cross dissolve")]
    out = _assemble_prompt("A cyclist in the rain.", 124, slots, "", "")
    line = out.splitlines()[0]
    assert line == (
        "How the reference pictures align with the target video — "
        "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
        "Picture 2 (from Shot 2) aligns with the 4.00-second mark of the target video."
    )
    assert "[Shot 1] A cyclist in the rain." in out
    assert "[Shot 2] At 00:04.000, the shot cross-dissolves to she opens the umbrella" in out
    assert "the shot's keyframe corresponds to <Picture 2>." in out


def test_transition_fallback_text_and_camera_sentence():
    slots = [slot(48, text="", transition="fade", camera="Push In")]
    out = _assemble_prompt("A bakery opens.", 124, slots, "", "")
    assert "[Shot 2] At 00:02.000, the shot fades to the next scene." in out
    assert "The camera pushes in." in out


def test_unpunctuated_text_gets_a_period_before_the_camera_sentence():
    slots = [slot(48, text="a bakery opens", transition="fade", camera="Push In")]
    out = _assemble_prompt("A cyclist in the rain.", 124, slots, "", "")
    assert "[Shot 2] At 00:02.000, the shot fades to a bakery opens. The camera pushes in." in out


def test_frame_zero_slot_merges_into_shot_1():
    slots = [slot(0, text="she lifts her gaze"), slot(96, image=object())]
    out = _assemble_prompt("A cyclist in the rain.", 124, slots, "", "")
    assert "[Shot 1] A cyclist in the rain. she lifts her gaze" in out
    assert "[Shot 2] At 00:04.000, the camera cuts to the next scene." in out


def test_execute_end_to_end_with_fakes():
    class FakeClip:
        def tokenize(self, text, **kwargs):
            self.call = (text, kwargs.get("minimax_ref_items"))
            return ("tokens",)

        def encode_from_tokens_scheduled(self, tokens):
            return [(torch.zeros(1, 16), {})]

    class FakeVae:
        def encode(self, pixels):
            return torch.zeros(1, 24, 1, pixels.shape[1] // 16, pixels.shape[2] // 16)

    clip = FakeClip()
    image = torch.zeros(1, 64, 64, 3)
    result = MiniMaxH3Timeline.execute(
        clip, "A cyclist in the rain.", 8.0, 512, 512, slot_count=2,
        vae=FakeVae(),
        kf_images=torch.cat([image, image], 0),
        kf_frame_0=0, kf_frame_1=96, kf_transition_1="cross dissolve",
    )
    cond, latent, final = result.args
    text, ref_items = clip.call
    # keyframe pictures are numbered first and are the only image items here
    assert len(ref_items) == 2
    assert "Picture 1 (from Shot 1) aligns with the 0.00-second mark" in final
    assert "Picture 2 (from Shot 2) aligns with the 4.00-second mark" in final
    assert result.ui == {"kf_batch": [2]}
    values = cond[0][1]
    assert sorted(values["minimax_keyframes"], key=lambda k: k["resolved_frame_index"])[0]["resolved_frame_index"] == 0
    assert values["minimax_keyframes"][0]["latent"].shape == (1, 24, 1, 32, 32)
    video, audio = latent["samples"].tensors
    assert video.shape[0] == 1 and video.shape[1] == 24
    assert audio.ndim == 4
    # 8s = 192 frames, already on the 17k+5 grid (17*11+5)
    assert video.shape[2] == 5 * ((192 - 5) // 17) + 2
    assert video.shape[3] == 512 // 16 and video.shape[4] == 512 // 16


def test_pictures_anchor_earliest_frames_first():
    class FakeClip:
        def tokenize(self, text, **kwargs):
            return ("tokens",)

        def encode_from_tokens_scheduled(self, tokens):
            return [(torch.zeros(1, 16), {})]

    # slot 0 is placed late and slot 1 early: pictures follow frame order
    cond, latent, final = MiniMaxH3Timeline.execute(
        FakeClip(), "prompt.", 8.0, 512, 512, slot_count=2,
        kf_images=torch.zeros(2, 64, 64, 3), kf_frame_0=96, kf_frame_1=0,
    ).args
    assert "Picture 1 (from Shot 1) aligns with the 0.00-second mark" in final
    assert "Picture 2 (from Shot 2) aligns with the 4.00-second mark" in final


def test_schema_defines():
    schema = MiniMaxH3Timeline.define_schema()
    assert schema.node_id == "MiniMaxH3Timeline"
    names = [i.id for i in schema.inputs]
    for name in ("clip", "slot_count", "duration", "overall_soundscape", "kf_images", "kf_text_8", "ref_images"):
        assert name in names
    assert len(schema.outputs) == 3
    assert isinstance(schema.outputs[2], _impl.io.String.Output)
