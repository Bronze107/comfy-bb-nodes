import importlib.util
from pathlib import Path

import pytest
from PIL import Image

_IMPL = Path(__file__).resolve().parent.parent / "image_nodes.py"
_spec = importlib.util.spec_from_file_location("comfy_bb_image_nodes", _IMPL)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

ConvertWebpToPng = _impl.ConvertWebpToPng


def run(folder, overwrite=False):
    return ConvertWebpToPng.execute(str(folder), overwrite)


def make_webp(path, mode="RGB", size=(8, 8), color=(255, 0, 0)):
    Image.new(mode, size, color).save(path, lossless=True)


def test_converts_to_same_name_and_keeps_original(tmp_path):
    make_webp(tmp_path / "photo.webp")
    count, report = run(tmp_path)
    assert count == 1
    assert (tmp_path / "photo.png").exists()
    assert (tmp_path / "photo.webp").exists()
    assert "converted 1 file(s)" in report


def test_keeps_alpha(tmp_path):
    make_webp(tmp_path / "logo.webp", mode="RGBA", color=(255, 0, 0, 128))
    run(tmp_path)
    with Image.open(tmp_path / "logo.png") as img:
        assert img.mode == "RGBA"
        assert img.getpixel((0, 0)) == (255, 0, 0, 128)


def test_ignores_non_webp_files(tmp_path):
    make_webp(tmp_path / "photo.webp")
    (tmp_path / "notes.txt").write_text("hi")
    count, report = run(tmp_path)
    assert count == 1
    assert not (tmp_path / "notes.png").exists()


def test_skips_existing_png_unless_overwrite(tmp_path):
    make_webp(tmp_path / "a.webp", color=(255, 0, 0))
    Image.new("RGB", (8, 8), (0, 255, 0)).save(tmp_path / "a.png")

    count, report = run(tmp_path)
    assert count == 0
    assert "a.webp" in report
    with Image.open(tmp_path / "a.png") as img:
        assert img.getpixel((0, 0)) == (0, 255, 0)

    count, report = run(tmp_path, overwrite=True)
    assert count == 1
    with Image.open(tmp_path / "a.png") as img:
        assert img.getpixel((0, 0)) == (255, 0, 0)


def test_skips_animated_webp(tmp_path):
    frames = [Image.new("RGB", (8, 8), c) for c in ((255, 0, 0), (0, 255, 0))]
    frames[0].save(tmp_path / "anim.webp", save_all=True, append_images=frames[1:],
                   duration=100, loop=0, lossless=True)
    make_webp(tmp_path / "still.webp")

    count, report = run(tmp_path)
    assert count == 1
    assert (tmp_path / "still.png").exists()
    assert not (tmp_path / "anim.png").exists()
    assert "anim.webp" in report


def test_missing_folder_raises(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path / "nope")
