"""The live camera through a shader, mirrored like a selfie.

`kiln.Webcam` is drawn like a picture: `camera.draw()` inside a `with shader:` block runs
every pixel through the material. Two looks: a pop-art posterize that maps four levels of
brightness onto a palette that drifts with time, and a duotone. The corner shows the
camera's name, size and the frame rate it really delivers.

Keys: space shows the plain image, d switches the look.

Without a camera (or without permission, or without the "video" extra) it says so on screen
instead of failing. macOS asks for camera permission for the app running Python.

Run: uv run python examples/32_webcam.py [--device NAME] [--frames N]
     NAME is part of a camera's name; the default is the first camera listed.
"""

import argparse

import kiln

W, H = 960, 540

LOOK = """
uniform float look;   // 0 posterize, 1 duotone
vec3 palette(float t, float k) {
    return 0.55 + 0.4 * cos(6.2831 * (vec3(0.0, 0.33, 0.67) + t * 0.9 + k));
}
vec4 shade(Material m) {
    float luma = smoothstep(0.02, 0.65, dot(m.color.rgb, vec3(0.299, 0.587, 0.114)));
    vec3 c;
    if (look < 0.5) {
        float level = floor(luma * 4.0 + 0.5) / 4.0;
        c = palette(level, m.time * 0.05);
    } else {
        c = mix(vec3(0.05, 0.02, 0.25), vec3(1.0, 0.55, 0.2), smoothstep(0.1, 0.9, luma));
    }
    vec2 d = m.uv - 0.5;
    c *= 1.0 - 0.9 * dot(d, d);   // a soft vignette
    return vec4(c, m.color.a);
}
"""


class WebcamExample(kiln.App):
    def __init__(self, device: str | None) -> None:
        self.device = device

    def setup(self):
        self.plain = False
        self.look = 0
        self.camera: kiln.Webcam | None = None
        self.problem = ""
        self.shader = kiln.Shader(LOOK)
        try:
            names = kiln.Webcam.list_devices()
            if not names:
                self.problem = "No camera found."
            else:
                self.camera = kiln.Webcam(self.device)
        except (ImportError, RuntimeError, ValueError) as error:
            self.problem = str(error)
        self.seen = 0
        self.shown_at = 0.0
        self.fps = 0.0

    def draw(self):
        kiln.background(14)
        if self.camera is not None:
            try:
                self.show(self.camera)
            except (RuntimeError, TimeoutError, ValueError) as error:
                self.problem, self.camera = str(error), None
        if self.camera is None:
            kiln.fill(240)
            kiln.text(self.problem or "No camera.", 40, H / 2 - 20)
            kiln.fill(150)
            kiln.text("kiln.Webcam.list_devices() lists the cameras.", 40, H / 2 + 20)

    def show(self, camera: kiln.Webcam):
        kiln.tint(255)
        self.shader["look"] = float(self.look)
        if self.plain:
            camera.draw(W, 0, -W, H)  # a negative width mirrors: a selfie
        else:
            with self.shader:
                camera.draw(W, 0, -W, H)
        if camera.new_frame:
            self.seen += 1
        now = kiln.clock.time
        if now - self.shown_at >= 1.0:  # the camera's rate, over the last second
            self.fps = self.seen / (now - self.shown_at) if self.shown_at else 0.0
            self.seen, self.shown_at = 0, now
        kiln.fill(255)
        look = "plain" if self.plain else ("posterize", "duotone")[self.look]
        kiln.text(
            f"{camera.device}  {camera.width} x {camera.height}  {self.fps:4.1f} camera fps"
            f"   {look}\nspace plain   d look",
            16,
            16,
        )

    def key_pressed(self, key):
        if key == kiln.Key.SPACE:
            self.plain = not self.plain
        elif key == ord("d"):
            self.look = 1 - self.look


def main() -> None:
    parser = argparse.ArgumentParser(description="webcam example")
    parser.add_argument("--device", help="part of the camera's name (default: the first)")
    parser.add_argument("--frames", type=int, help="render this many frames, then exit")
    args = parser.parse_args()
    kiln.run(WebcamExample(args.device), W, H, title="webcam example", frames=args.frames)


if __name__ == "__main__":
    main()
