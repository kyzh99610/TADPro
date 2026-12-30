"""Images reach paths with non-ASCII characters (cv2.imwrite writes nothing there on Windows), and the analysis
draws <trial>.arena.png from a layout file as well as from an auto-detected dish (both fixed 2024-12-11)."""
import numpy as np

from tadpole_behavior.arena import write_image


def test_write_image_non_ascii(tmp_path):
    d = tmp_path / "tad331_lvd‐trial2"  # a Unicode hyphen
    d.mkdir()
    img = np.zeros((20, 30, 3), np.uint8)
    img[5:10, 5:10] = (0, 0, 255)
    p = d / "x.arena.png"
    write_image(p, img)
    import cv2

    back = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    assert back.shape == img.shape and (back == img).all()
