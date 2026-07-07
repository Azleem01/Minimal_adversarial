import torch
from PIL import Image

from immunize.io import load_image, save_png


def _make_temp_image(tmp_path, size=(300, 200), exif=True, name="input.jpg"):
    path = tmp_path / name
    img = Image.new("RGB", size, color=(120, 60, 200))
    if exif:
        exif_data = img.getexif()
        exif_data[0x0112] = 1  # Orientation tag
        img.save(path, format="JPEG", exif=exif_data)
    else:
        img.save(path, format="JPEG")
    return path


def test_resize_long_side(tmp_path):
    path = _make_temp_image(tmp_path, size=(1024, 512))
    tensor = load_image(str(path))
    assert tensor.shape[0] == 3
    assert max(tensor.shape[1], tensor.shape[2]) <= 512


def test_tensor_range_and_dtype(tmp_path):
    path = _make_temp_image(tmp_path, size=(100, 80))
    tensor = load_image(str(path))
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0


def test_exif_stripped(tmp_path):
    path = _make_temp_image(tmp_path, size=(64, 64), exif=True)
    tensor = load_image(str(path))
    out_path = tmp_path / "out.png"
    save_png(tensor, str(out_path))

    reopened = Image.open(out_path)
    assert len(reopened.getexif()) == 0
    assert reopened.format == "PNG"


def test_uint8_roundtrip_stable(tmp_path):
    path = _make_temp_image(tmp_path, size=(50, 50), exif=False)
    tensor = load_image(str(path))
    out_path = tmp_path / "roundtrip.png"
    save_png(tensor, str(out_path))

    reloaded = load_image(str(out_path))
    assert torch.allclose(tensor, reloaded, atol=1e-6)
