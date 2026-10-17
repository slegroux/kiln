"""Playing a video: a movie, its pixels as numpy, and the playback controls.

The left half plays the movie. The right half reads the same frame back as a numpy array
(``video.pixels``), averages it in 12 x 12 blocks and draws one dot per block, sized by
brightness: work on the pixels runs only when a new picture arrives (``video.new_frame``).
The bar at the bottom is the timeline; click it to seek.

Keys: space plays and pauses, s stops, the left and right arrows seek by a second, the
up and down arrows double and halve the speed, l turns looping on and off.

Without a file it plays a 4-second clip it makes first, into a temporary directory, with
PyAV (a moving colour wheel and a frame counter), so it runs anywhere the "video" extra is
installed: pip install "kiln-gl[video]".

Run: uv run python examples/29_video.py [movie.mp4] [--frames N]
"""

import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import kiln

W, H = 960, 400
MOVIE_W, MOVIE_H = 480, 270  # the movie is drawn in this box, top left
BAR_Y = 320
CELL = 12  # the dots average CELL x CELL blocks of pixels
LUMA = np.array([0.299, 0.587, 0.114])


def make_clip(path: Path, seconds: float = 4.0, fps: int = 30, size=(480, 270)) -> Path:
    """Writes a short H.264 clip: a turning colour wheel, a bouncing disc, a frame counter."""
    import av

    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    angle = np.arctan2(y - h / 2, x - w / 2)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for n in range(int(seconds * fps)):
            t = n / fps
            turn = angle + t * 2.0
            rgb = np.stack([np.sin(turn + k * 2.094) * 0.5 + 0.5 for k in range(3)], axis=-1)
            picture = Image.fromarray((rgb * 220).astype(np.uint8))
            draw = ImageDraw.Draw(picture)
            bx = w / 2 + math.sin(t * 3.1) * (w / 2 - 40)
            by = h / 2 + abs(math.sin(t * 4.3)) * -(h / 2 - 40) + (h / 2 - 40)
            draw.ellipse((bx - 30, by - 30, bx + 30, by + 30), fill=(255, 255, 255))
            draw.text((12, 10), f"frame {n}  {t:.2f} s", fill=(0, 0, 0), font_size=28)
            frame = av.VideoFrame.from_ndarray(np.asarray(picture), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


class VideoExample(kiln.App):
    def __init__(self, path: Path) -> None:
        self.path = path

    def setup(self):
        self.video = kiln.Video(self.path)
        self.video.loop = True
        self.video.play()
        self.dots = (np.zeros((0, 2)), np.zeros(0), np.zeros((0, 3)))

    def update(self):
        if self.video.new_frame:  # the halftone is redone once per picture, not per frame
            self.dots = self.halftone(self.video.pixels)

    def halftone(self, pixels: np.ndarray):
        """One dot per CELL x CELL block: its mean colour, sized by its brightness."""
        rgb = pixels[..., :3].astype(float)
        h, w = rgb.shape[0] // CELL * CELL, rgb.shape[1] // CELL * CELL
        cells = rgb[:h, :w].reshape(h // CELL, CELL, w // CELL, CELL, 3).mean(axis=(1, 3))
        rows, cols = cells.shape[:2]
        gx, gy = np.meshgrid(np.arange(cols), np.arange(rows))
        scale = MOVIE_W / pixels.shape[1]  # drawn at the movie's on-screen size
        centres = (np.column_stack([gx.ravel(), gy.ravel()]) + 0.5) * CELL * scale
        radii = (cells.reshape(-1, 3) @ LUMA / 255) * CELL * scale * 0.6
        return centres, radii, cells.reshape(-1, 3)

    def draw(self):
        video = self.video
        kiln.background(18)
        kiln.tint(255)
        video.draw(0, 0, MOVIE_W, MOVIE_H)

        centres, radii, colours = self.dots
        with kiln.transform():
            kiln.translate(MOVIE_W, 0)
            kiln.circles(centres, radii, colours)

        # The timeline: the part played, and the play head.
        progress = video.time / video.duration if video.duration else 0.0
        kiln.fill(60)
        kiln.rect(20, BAR_Y, W - 40, 12, radius=6)
        kiln.fill(230, 120, 50)
        kiln.rect(20, BAR_Y, (W - 40) * progress, 12, radius=6)
        kiln.fill(240)
        state = "playing" if video.playing else "ended" if video.ended else "paused"
        kiln.text(
            f"{video.time:5.2f} / {video.duration:.2f} s   {state}   speed {video.speed:g}   "
            f"loop {'on' if video.loop else 'off'}   {video.width} x {video.height}\n"
            "space play/pause   s stop   left/right seek 1 s   up/down speed   l loop   "
            "click the bar to seek",
            20,
            BAR_Y + 30,
        )
        kiln.text("video.draw()", 20, MOVIE_H + 16)
        kiln.text("video.pixels, averaged in numpy", MOVIE_W + 20, MOVIE_H + 16)

    def key_pressed(self, key):
        video = self.video
        if key == kiln.Key.SPACE:
            if video.playing:
                video.pause()
            else:
                video.play()
        elif key == ord("s"):
            video.stop()
        elif key == kiln.Key.LEFT:
            video.time -= 1.0
        elif key == kiln.Key.RIGHT:
            video.time += 1.0
        elif key == kiln.Key.UP:
            video.speed = min(video.speed * 2, 8.0)
        elif key == kiln.Key.DOWN:
            video.speed = max(video.speed / 2, 0.125)
        elif key == ord("l"):
            video.loop = not video.loop

    def mouse_pressed(self, x, y, button):
        if BAR_Y - 10 <= y <= BAR_Y + 22:
            self.video.time = kiln.clamp((x - 20) / (W - 40), 0.0, 1.0) * self.video.duration


def main() -> None:
    parser = argparse.ArgumentParser(description="video example")
    parser.add_argument("path", nargs="?", type=Path, help="a video file (default: made here)")
    parser.add_argument("--frames", type=int, help="render this many frames, then exit")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        path = args.path or make_clip(Path(folder) / "clip.mp4")
        kiln.run(VideoExample(path), W, H, title="video example", frames=args.frames)


if __name__ == "__main__":
    main()
