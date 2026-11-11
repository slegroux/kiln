"""Kiln's SDF instance batch on wgpu-py, compared pixel by pixel with Kiln's zengl render.

    KILN_BACKGROUND=1 uv run --with wgpu python spikes/wgpu/sdf.py --compare

Kiln's real ``sdf.vert`` / ``sdf.frag`` (and the includes the renderer builds for them)
go through ``glsl_rewrite.translate_program``; the result is drawn instanced from a record
texture on wgpu (offscreen, rgba8unorm, premultiplied blend: what Kiln's target is). The
records are Kiln's own: the zengl run is captured from the renderer's instance array, so
both sides draw the same bytes. Scenes: bench_2d's "10k circle" (the gate) and a mixed one
(every shape kind, fills and strokes, rotated) that exercises the rest of sdf.frag.
Exits 0 only if max_diff <= 2 (of 255) on every scene.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "bench"))

import wgpu  # noqa: E402

import kiln  # noqa: E402
from glsl_rewrite import format_report, translate_program  # noqa: E402
from kiln._window import GlfwWindow  # noqa: E402
from kiln.graphics import bitmap_font  # noqa: E402
from kiln.graphics.renderer import (  # noqa: E402
    _SHADER_DIR,
    BUILTIN_SHADE,
    FLOATS_PER_INSTANCE,
    MATERIAL_PRELUDE,
    RECORDS_PER_ROW,
    SHADER_MACROS,
)

SIZE = (800, 600)
BACKGROUND = (10, 10, 20, 255)
MAX_DIFF = 2

# ---------------------------------------------------------------------------- Kiln side


def kiln_includes(shade=BUILTIN_SHADE):
    """The include table Renderer2D builds (renderer.py, Renderer2D.__init__)."""
    return {
        "kiln_kinds": "\n".join(f"#define {k} {v}" for k, v in SHADER_MACROS.items()),
        "kiln_material": MATERIAL_PRELUDE,
        "kiln_shade": shade,
    }


def kiln_sources():
    return (_SHADER_DIR / "sdf.vert").read_text(), (_SHADER_DIR / "sdf.frag").read_text()


def zengl_frame(scene, ratio):
    """Renders ``scene()`` in a Kiln window; returns (pixels, the frame's SDF records)."""

    class Scene(kiln.App):
        records = None

        def draw(self):
            kiln.background(*BACKGROUND[:3])
            scene()
            # Still in the frame: end_frame uploads this array to the record texture.
            instances = window.renderer.instances
            Scene.records = np.frombuffer(instances, np.float32).copy()

    window = GlfwWindow(*SIZE, title="zengl", visible=False, vsync=False, pixel_ratio=ratio)
    try:
        window.loop(Scene(), frames=1)
        return window.renderer.read_pixels(), Scene.records.reshape(-1, FLOATS_PER_INSTANCE)
    finally:
        window.close()


# ---------------------------------------------------------------------------- wgpu side

PREMULTIPLIED = {
    "color": {"operation": "add", "src_factor": "one", "dst_factor": "one-minus-src-alpha"},
    "alpha": {"operation": "add", "src_factor": "one", "dst_factor": "one-minus-src-alpha"},
}
BOTH = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT


def get_device():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    return adapter.request_device_sync()


def create_texture(device, size, fmt, data):
    texture = device.create_texture(
        size=(size[0], size[1], 1),
        format=fmt,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    bytes_per_texel = {"rgba32float": 16, "r8unorm": 1, "rgba8unorm": 4}[fmt]
    device.queue.write_texture(
        {"texture": texture},
        data,
        {"bytes_per_row": size[0] * bytes_per_texel, "rows_per_image": size[1]},
        (size[0], size[1], 1),
    )
    return texture


def records_texture(device, records):
    """Kiln's layout: RECORDS_PER_ROW records of 5 rgba32f texels per row."""
    rows = -(-len(records) // RECORDS_PER_ROW)
    padded = np.zeros((rows * RECORDS_PER_ROW, FLOATS_PER_INSTANCE), np.float32)
    padded[: len(records)] = records
    return create_texture(device, (RECORDS_PER_ROW * 5, rows), "rgba32float", padded.tobytes())


def render(device, translated, textures, uniforms, instance_count, pixel_size, sampler_filter="nearest"):
    """Draws ``instance_count`` four-vertex strips with the translated program; returns RGBA.

    ``textures`` maps a sampler2D name to its GPUTexture. Uniforms are packed by the layout.
    """
    layout = translated.layout
    entries = [{"binding": 0, "visibility": BOTH, "buffer": {"type": "uniform"}}]
    bind = [
        {
            "binding": 0,
            "resource": {
                "buffer": device.create_buffer_with_data(
                    data=layout.pack(uniforms),
                    usage=wgpu.BufferUsage.UNIFORM,
                ),
                "offset": 0,
                "size": layout.size,
            },
        }
    ]
    for name, binding in layout.textures.items():
        texture = textures[name]
        sample = "unfilterable-float" if texture.format == "rgba32float" else "float"
        entries.append(
            {"binding": binding, "visibility": BOTH, "texture": {"sample_type": sample}}
        )
        bind.append({"binding": binding, "resource": texture.create_view()})
    for name, binding in layout.samplers.items():
        entries.append({"binding": binding, "visibility": BOTH, "sampler": {"type": "filtering"}})
        sampler = device.create_sampler(mag_filter=sampler_filter, min_filter=sampler_filter)
        bind.append({"binding": binding, "resource": sampler})

    bgl = device.create_bind_group_layout(entries=entries)
    pipeline = device.create_render_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
        vertex={
            "module": device.create_shader_module(label="sdf.vert", code=translated.sources["vert"]),
            "entry_point": "main",
        },
        primitive={"topology": "triangle-strip"},
        fragment={
            "module": device.create_shader_module(label="sdf.frag", code=translated.sources["frag"]),
            "entry_point": "main",
            "targets": [{"format": "rgba8unorm", "blend": PREMULTIPLIED}],
        },
    )
    target = device.create_texture(
        size=(*pixel_size, 1),
        format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    encoder = device.create_command_encoder()
    rp = encoder.begin_render_pass(
        color_attachments=[
            {
                "view": target.create_view(),
                "clear_value": tuple(c / 255 for c in BACKGROUND),
                "load_op": "clear",
                "store_op": "store",
            }
        ]
    )
    rp.set_pipeline(pipeline)
    rp.set_bind_group(0, device.create_bind_group(layout=bgl, entries=bind))
    rp.draw(4, instance_count, 0, 0)
    rp.end()
    device.queue.submit([encoder.finish()])
    data = device.queue.read_texture(
        {"texture": target}, {"bytes_per_row": pixel_size[0] * 4}, (*pixel_size, 1)
    )
    return np.frombuffer(data, np.uint8).reshape(pixel_size[1], pixel_size[0], 4)


def kiln_uniforms(ratio, members, extra=None):
    values = {
        "kiln_size": (float(SIZE[0]), float(SIZE[1])),
        "kiln_pixel_ratio": float(ratio),
        "kiln_base": 0,
        "kiln_blend_disabled": 0,
        "kiln_time": 0.0,
        "kiln_mouse": (0.0, 0.0),
    }
    values.update(extra or {})
    return {k: v for k, v in values.items() if k in members}


def draw_sdf(
    device, translated, records, ratio, extra_textures=None, extra_uniforms=None, sampler_filter="nearest"
):
    atlas = create_texture(device, bitmap_font.ATLAS_SIZE, "r8unorm", bitmap_font.atlas_pixels())
    textures = {"kiln_records": records_texture(device, records), "kiln_atlas": atlas}
    textures.update(extra_textures or {})
    pixel_size = (round(SIZE[0] * ratio), round(SIZE[1] * ratio))
    return render(
        device,
        translated,
        textures,
        kiln_uniforms(ratio, translated.layout.members, extra_uniforms),
        len(records),
        pixel_size,
        sampler_filter,
    )


# ---------------------------------------------------------------------------- scenes


def scene_10k_circle():
    import bench_2d

    return bench_2d.circles_loop(10_000)()


def scene_mixed():
    rng = np.random.default_rng(7)
    n = 60
    centers = rng.uniform((40, 40), (SIZE[0] - 40, SIZE[1] - 40), (n, 2))
    angles = rng.uniform(0, math.tau, n)
    sizes = rng.uniform(8, 36, (n, 2))
    colors = rng.integers(40, 255, (n, 3))

    def draw():
        for i in range(n):
            x, y = centers[i]
            w, h = sizes[i]
            kiln.fill(*colors[i], 200)
            kiln.stroke(*colors[(i + 1) % n], width=float(1 + i % 5))
            with kiln.transform():
                kiln.translate(x, y)
                kiln.rotate(angles[i])
                kiln.scale(1.0 + (i % 3) * 0.3, 1.0)
                match i % 6:
                    case 0:
                        kiln.circle(0, 0, w)
                    case 1:
                        kiln.ellipse(0, 0, w, h)
                    case 2:
                        kiln.rect(-w, -h, 2 * w, 2 * h)
                    case 3:
                        kiln.rect(-w, -h, 2 * w, 2 * h, radius=(2, 8, 14, 4))
                    case 4:
                        kiln.line(-w, -h, w, h)
                    case 5:
                        kiln.triangle(-w, h, 0, -h, w, h)

    return draw


SCENES = {"10k circle": scene_10k_circle, "mixed kinds": scene_mixed}


def compare():
    vert, frag = kiln_sources()
    translated = translate_program(vert, frag, kiln_includes())
    device = get_device()
    worst = 0
    for ratio in (1.0, 2.0):
        for name, make in SCENES.items():
            expected, records = zengl_frame(make(), ratio)
            got = draw_sdf(device, translated, records, ratio)
            diff = np.abs(got.astype(int) - expected.astype(int))
            max_diff = int(diff.max())
            worst = max(worst, max_diff)
            drawn = int((expected != np.array(BACKGROUND, np.uint8)).any(axis=2).sum())
            if drawn == 0:
                sys.exit(f"scene {name!r}: the zengl frame is blank, nothing to compare")
            print(
                f"scene={name!r} pixel_ratio={ratio:g} records={len(records)} "
                f"size={got.shape[1]}x{got.shape[0]} drawn_pixels={drawn} max_diff={max_diff} "
                f"pixels_over_{MAX_DIFF}={int((diff.max(axis=2) > MAX_DIFF).sum())}"
            )
    return translated, worst


def main():
    if os.environ.get("KILN_BACKGROUND") != "1":
        sys.exit("run with KILN_BACKGROUND=1: a spike window must never take focus")
    if "--compare" not in sys.argv:
        sys.exit("usage: sdf.py --compare")
    translated, worst = compare()
    print("sdf.frag ran as: translated (GLSL 330 -> GLSL 450 by glsl_rewrite.py; not as is)")
    print("rewrite report (sdf.vert + sdf.frag + includes, lines touched):")
    print(format_report(translated))
    print(f"max_diff {worst} (limit {MAX_DIFF})")
    ok = worst <= MAX_DIFF
    print("sdf: OK" if ok else "sdf: FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
