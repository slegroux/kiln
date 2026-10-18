"""kiln.cutout: figures cut off a scanned plate, on the CPU (no window)."""

import math

import numpy as np
import pytest
from PIL import Image as PILImage
from PIL import ImageDraw

import kiln

PAPER = (236, 224, 196)
W, H = 640, 480


def plate(extra=None, seed=7):
    """Three figures on noisy beige paper with a caption, and their masks as turned upright.

    Returns the plate (RGB uint8) and the three truth masks, each cropped to its own box:
    an ellipse, a bar drawn 30 degrees off the horizontal, and an elliptical ring.
    """
    picture = PILImage.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(picture)
    draw.ellipse((60, 60, 220, 130), fill=(40, 70, 130))  # 160 x 70
    centre, half_w, half_h, a = (460, 100), 90, 14, math.radians(30)
    corners = [
        (
            centre[0] + sx * half_w * math.cos(a) - sy * half_h * math.sin(a),
            centre[1] + sx * half_w * math.sin(a) + sy * half_h * math.cos(a),
        )
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    draw.polygon(corners, fill=(150, 60, 40))
    draw.ellipse((200, 260, 420, 400), fill=(50, 110, 60))  # the ring: 220 x 140
    draw.ellipse((260, 304, 360, 356), fill=PAPER)  # its hole, 100 x 52
    draw.text((30, 440), "PLATE XII.  Fig. 3. Medusa", fill=(30, 30, 30))
    if extra:
        extra(draw)
    pixels = np.asarray(picture).astype(np.float64)
    pixels += np.random.default_rng(seed).normal(0, 5, pixels.shape)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)

    def truth(size, shape, hole=None):
        m = PILImage.new("L", size, 0)
        getattr(ImageDraw.Draw(m), shape)((0, 0, size[0] - 1, size[1] - 1), fill=255)
        if hole:
            ImageDraw.Draw(m).ellipse(hole, fill=0)
        return np.asarray(m) > 0

    return pixels, [
        truth((161, 71), "ellipse"),
        truth((181, 29), "rectangle"),
        truth((221, 141), "ellipse", hole=(60, 44, 160, 96)),  # a ring: its hole is paper
    ]


def long_axis_degrees(image):
    alpha = np.asarray(image.pixels)[..., 3].astype(float)
    ys, xs = np.nonzero(alpha)
    w = alpha[ys, xs]
    d = np.stack([xs, ys], 1) - np.average(np.stack([xs, ys], 1), axis=0, weights=w)
    values, vectors = np.linalg.eigh((d * w[:, None]).T @ d / w.sum())
    degrees = math.degrees(math.atan2(vectors[1, 1], vectors[0, 1]))
    return (degrees + 90) % 180 - 90  # an axis has no direction


def iou_with(image, truth):
    """The overlap of the figure's alpha with the truth mask, centred on each other."""
    alpha = np.asarray(image.pixels)[..., 3] > 127
    frame = np.zeros((truth.shape[0] + alpha.shape[0], truth.shape[1] + alpha.shape[1]), bool)
    cy, cx = (int(round(c.mean())) for c in np.nonzero(alpha))
    ty, tx = (int(round(c.mean())) for c in np.nonzero(truth))
    a = frame.copy()
    t = frame.copy()
    oy, ox = truth.shape[0], truth.shape[1]
    a[oy : oy + alpha.shape[0], ox : ox + alpha.shape[1]] = alpha
    t[
        oy + cy - ty : oy + cy - ty + truth.shape[0], ox + cx - tx : ox + cx - tx + truth.shape[1]
    ] = truth
    return (a & t).sum() / (a | t).sum()


def test_three_figures_come_out_in_reading_order_with_the_caption_dropped():
    pixels, _ = plate()
    figures = kiln.cutout(kiln.Image.from_pixels(pixels))
    assert len(figures) == 3
    sizes = [(f.width, f.height) for f in figures]
    assert sizes[0][0] > sizes[0][1]  # the ellipse, then the bar, then the ring
    assert sizes[1][0] > 4 * sizes[1][1] * 0.8  # the bar is long and thin once turned


def test_each_figure_matches_its_drawn_mask_and_its_long_axis_lies_along_x():
    pixels, truths = plate()
    figures = kiln.cutout(kiln.Image.from_pixels(pixels))
    assert len(figures) == 3
    for figure, truth in zip(figures, truths, strict=True):
        assert iou_with(figure, truth) >= 0.95
        assert abs(long_axis_degrees(figure)) <= 5


def test_the_turn_never_flips_a_figure_over():
    """A bar drawn 30 degrees the other way is turned back by 30, not by 150."""
    pixels, _ = plate()
    figures = kiln.cutout(kiln.Image.from_pixels(pixels[:, ::-1].copy()))  # the plate mirrored
    assert len(figures) == 3
    assert all(abs(long_axis_degrees(f)) <= 5 for f in figures)


def test_a_big_hole_stays_transparent_and_a_gap_open_to_the_page_does_too():
    def notch(draw):  # a C: an ellipse with a wedge cut out of its right side
        draw.ellipse((60, 300, 180, 380), fill=(120, 40, 120))
        draw.polygon([(120, 340), (200, 300), (200, 380)], fill=PAPER)

    pixels, _ = plate(notch)
    figures = kiln.cutout(kiln.Image.from_pixels(pixels))
    assert len(figures) == 4
    ring = next(f for f in figures if f.width > 200)
    alpha = np.asarray(ring.pixels)[..., 3]
    assert alpha[alpha.shape[0] // 2, alpha.shape[1] // 2] < 10  # the ring's hole shows paper
    c_shape = min(figures, key=lambda f: abs(f.width - 140))
    assert (np.asarray(c_shape.pixels)[..., 3] > 127).mean() < 0.85  # the wedge is open


def test_small_holes_are_filled_and_holes_sets_how_small():
    def specks(draw):  # pinholes of paper: three in the solid ellipse, one in the ring's body
        for x, y in ((110, 95), (150, 80), (170, 110), (230, 330)):
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=PAPER)

    pixels, _ = plate(specks)
    image = kiln.Image.from_pixels(pixels)
    default = kiln.cutout(image)
    ring = np.asarray(default[2].pixels)[..., 3]
    assert ring[330 - 260 + 2, 230 - 200 + 2] == 255  # a speck in a big body: 0.7%, filled
    ellipse = np.asarray(default[0].pixels)[..., 3]
    assert ellipse[95 - 60 + 2, 110 - 60 + 2] < 10  # 1.7% of the small ellipse: kept open
    filled = np.asarray(kiln.cutout(image, holes=0.02)[0].pixels)[..., 3]
    assert filled[95 - 60 + 2, 110 - 60 + 2] == 255
    assert (filled > 127).sum() == pytest.approx(8975, rel=0.02)  # the whole ellipse
    open_ring = kiln.cutout(image, holes=0.0)[2]
    assert np.asarray(open_ring.pixels)[330 - 260 + 2, 230 - 200 + 2, 3] < 10
    everything = np.asarray(kiln.cutout(image, holes=0.5)[2].pixels)[..., 3]
    assert everything[everything.shape[0] // 2, everything.shape[1] // 2] == 255  # its hole too


def test_the_edge_is_feathered():
    pixels, _ = plate()
    alpha = np.asarray(kiln.cutout(kiln.Image.from_pixels(pixels))[0].pixels)[..., 3]
    assert ((alpha > 20) & (alpha < 235)).sum() > 200  # an edge with partial alpha
    assert (alpha == 255).sum() > 5000 and (alpha == 0).sum() > 0


def stick_and_blob(angle_degrees):
    """A long stick with a heavy blob at one end, drawn at an angle; returns picture and mask."""
    a = math.radians(angle_degrees)
    ux, uy = math.cos(a), math.sin(a)
    cx, cy = 250, 250
    ends = [(cx - 170 * ux, cy - 170 * uy), (cx + 170 * ux, cy + 170 * uy)]
    bx, by = ends[1]
    images = []
    for mode, ink, paper in (("RGB", (30, 60, 120), PAPER), ("L", 255, 0)):
        picture = PILImage.new(mode, (500, 500), paper)
        draw = ImageDraw.Draw(picture)
        draw.line([*ends[0], *ends[1]], fill=ink, width=8)
        draw.ellipse((bx - 45, by - 45, bx + 45, by + 45), fill=ink)
        images.append(np.asarray(picture))
    return images


def kept_share(angle_degrees):
    """The share of the drawn figure that the cut-out keeps (alpha above half)."""
    picture, mask = stick_and_blob(angle_degrees)
    figures = kiln.cutout(kiln.Image.from_pixels(picture))
    assert len(figures) == 1
    return (np.asarray(figures[0].pixels)[..., 3] > 127).sum() / (mask > 0).sum()


@pytest.mark.parametrize("angle", [40, 55, 70, 85])
def test_a_figure_heavy_at_one_end_keeps_all_of_itself_when_turned(angle):
    # Compared with the same figure lying along x, which is not turned at all.
    assert kept_share(angle) == pytest.approx(kept_share(0), abs=0.01)


def test_figures_that_touch_the_page_edge_are_cut_by_it_not_erased():
    def edge(draw):
        draw.rectangle((0, 150, 59, 230), fill=(120, 40, 60))  # runs off the left edge

    pixels, _ = plate(edge)
    for border in (0.0, 0.02):
        figures = kiln.cutout(kiln.Image.from_pixels(pixels), border=border)
        assert len(figures) == 4
        # the 60 x 81 slab, turned to lie along x, with its 2 pixels of pad: whole, not 3 short
        assert any(abs(f.width - 85) <= 2 and abs(f.height - 64) <= 2 for f in figures)


def test_a_scan_edge_along_the_page_is_dropped():
    def stripe(draw):
        draw.rectangle((0, 0, 7, H), fill=(40, 40, 40))  # a dark scan edge down the left side

    pixels, _ = plate(stripe)
    assert len(kiln.cutout(kiln.Image.from_pixels(pixels))) == 3


def test_a_printed_ground_warns():
    picture = PILImage.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((30, 30, W - 30, H - 30), fill=(20, 100, 60))
    draw.ellipse((200, 150, 300, 250), fill=(30, 30, 30))
    with pytest.warns(RuntimeWarning, match="half of the page"):
        kiln.cutout(kiln.Image.from_pixels(np.asarray(picture)))


def test_figures_come_in_rows_from_the_top_each_left_to_right():
    picture = PILImage.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(picture)
    # A tall figure and a short one in row one, three in row two: the colours name them.
    colours = [(200, 40, 40), (40, 150, 40), (40, 40, 200), (200, 150, 0), (150, 0, 150)]
    boxes = [
        (60, 40, 119, 109),
        (300, 30, 389, 179),
        (40, 260, 159, 329),
        (230, 280, 379, 339),
        (430, 250, 609, 339),
    ]
    for colour, box in zip(colours, boxes, strict=True):
        draw.rectangle(box, fill=colour)
    figures = kiln.cutout(kiln.Image.from_pixels(np.asarray(picture)))
    centres = [np.asarray(f.pixels)[f.height // 2, f.width // 2, :3] for f in figures]
    assert [int(np.abs(np.array(colours) - c).sum(axis=1).argmin()) for c in centres] == [
        0,
        1,
        2,
        3,
        4,
    ]


def test_an_image_with_alpha_is_read_over_white_paper():
    pixels, _ = plate()
    rgba = np.concatenate([pixels, np.full((H, W, 1), 255, np.uint8)], axis=2)
    paper = (np.abs(pixels.astype(int) - PAPER).max(axis=2) < 25) & (np.arange(W)[None, :] > 0)
    rgba[paper, :3] = 0  # the paper is cleared to black, and transparent
    rgba[paper, 3] = 0
    assert len(kiln.cutout(kiln.Image.from_pixels(rgba))) == 3


def test_a_source_that_is_not_a_path_or_an_image_raises_type_error():
    with pytest.raises((TypeError, Exception), match="image file|kiln.Image|Image"):
        kiln.cutout(42)  # pyright: ignore[reportArgumentType]


def test_cutout_is_the_function_not_a_module():
    import importlib.util

    import kiln.graphics

    assert callable(kiln.graphics.cutout) and kiln.cutout is kiln.graphics.cutout
    assert importlib.util.find_spec("kiln.graphics.cutout") is None  # no module of that name


def test_the_caption_is_ink_that_min_area_drops():
    pixels, _ = plate()
    assert len(kiln.cutout(kiln.Image.from_pixels(pixels), min_area=1e-5)) > 3
    assert len(kiln.cutout(kiln.Image.from_pixels(pixels))) == 3


def test_paper_is_transparent_and_the_figure_keeps_its_colour():
    pixels, _ = plate()
    ellipse = kiln.cutout(kiln.Image.from_pixels(pixels))[0]
    px = np.asarray(ellipse.pixels)
    assert px[0, 0, 3] == 0
    centre = px[px.shape[0] // 2, px.shape[1] // 2]
    assert centre[3] == 255 and np.abs(centre[:3].astype(int) - (40, 70, 130)).max() <= 25


def test_an_image_and_its_file_give_the_same_figures(tmp_path):
    pixels, _ = plate()
    path = tmp_path / "plate.png"
    PILImage.fromarray(pixels).save(path)
    from_file = kiln.cutout(path)
    from_image = kiln.cutout(kiln.Image(path))
    from_str = kiln.cutout(str(path))
    assert len(from_file) == len(from_image) == len(from_str) == 3
    for a, b in zip(from_file, from_image, strict=True):
        assert np.array_equal(a.pixels, b.pixels)


def test_a_blank_page_has_no_figures():
    blank = np.full((H, W, 3), PAPER, np.uint8)
    noisy = np.clip(blank + np.random.default_rng(1).normal(0, 5, blank.shape), 0, 255)
    assert kiln.cutout(kiln.Image.from_pixels(noisy.astype(np.uint8))) == []


def test_a_gray_plate_and_a_float_plate_work():
    pixels, _ = plate()
    gray = pixels.mean(axis=2).astype(np.uint8)
    assert len(kiln.cutout(kiln.Image.from_pixels(gray))) == 3
    assert len(kiln.cutout(kiln.Image.from_pixels(pixels.astype(np.float32) / 255))) == 3


def test_bad_arguments_raise():
    pixels, _ = plate()
    image = kiln.Image.from_pixels(pixels)
    with pytest.raises(ValueError, match="threshold"):
        kiln.cutout(image, threshold=0)
    with pytest.raises(ValueError, match="not loaded"):
        kiln.cutout(kiln.Image())
    with pytest.raises(OSError):
        kiln.cutout("no/such/plate.png")


def test_cutout_needs_no_window_and_is_exported():
    import kiln.graphics

    assert "cutout" in kiln.graphics.__all__ and "cutout" in kiln.__all__
