import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from marker.utils.image import is_blank_bbox, is_blank_gray, is_blank_image


def _make_tight_line_crop(
    text: str, width: int, height: int, paper: int = 235, ink: int = 135
) -> np.ndarray:
    img = Image.new("L", (width * 4, height * 4), paper)
    draw = ImageDraw.Draw(img)
    draw.text((2, 0), text, fill=ink)
    arr = np.asarray(img)
    ys, xs = np.where(arr < paper - 15)
    tight = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.resize(tight, (width, height), interpolation=cv2.INTER_AREA)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "text,width,height",
    [
        ("brethren.", 47, 7),
        ("condition.", 50, 7),
        ("forth.", 27, 7),
    ],
)
def test_small_tight_line_crops_are_not_blank(text, width, height):
    crop = _make_tight_line_crop(text, width, height)
    assert is_blank_gray(crop) is False
    assert is_blank_image(Image.fromarray(crop).convert("RGB")) is False

    page = np.full((100, 200), 235, dtype=np.uint8)
    page[20 : 20 + height, 10 : 10 + width] = crop
    assert is_blank_bbox(page, [10, 20, 10 + width, 20 + height]) is False


@pytest.mark.cpu
def test_blank_and_low_contrast_crops_remain_blank():
    rng = np.random.default_rng(0)
    assert is_blank_gray(np.full((7, 47), 255, dtype=np.uint8)) is True
    assert is_blank_gray(rng.integers(235, 248, size=(7, 47), dtype=np.uint8)) is True
    assert (
        is_blank_gray(rng.integers(235, 248, size=(200, 200), dtype=np.uint8)) is True
    )
    gradient = np.tile(np.linspace(220, 250, 47, dtype=np.uint8), (7, 1))
    assert is_blank_gray(gradient) is True
