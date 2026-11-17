"""Kiln on zengl (OpenGL 4.1) against the same work on wgpu-py (Metal): frame time, image upload,
cold startup, install weight.

    KILN_BACKGROUND=1 uv run --with wgpu python spikes/wgpu/compare.py --json numbers.json [--runs 3]

Every measurement runs in a fresh process (``--worker ...``, started by this parent) and is repeated
``--runs`` times, interleaving the backends round by round so a drifting machine hits both alike. The
parent prints ``uptime`` first and waits (up to 15 minutes) for the 1-minute load average to drop under 2;
if it never does, every number in the JSON is marked "not valid for the decision".

What is measured, and how GPU completion is forced (so nothing is timed as merely queued):

* zengl side = Kiln itself: ``bench_2d``'s scenario objects, ``GlfwWindow(800, 600, vsync=False)``, Kiln's
  own renderer. Completion: ``glFinish()`` (OpenGL.framework, called through ctypes) at the START of every
  draw(), before the frame's timestamp, so frame k's time contains the GPU finishing frame k-1's draw,
  upload and swap. The frame is the gap between consecutive draw starts, as ``bench_2d`` measures it.
* wgpu side = the spike's minimal port: the same record bytes (captured from Kiln's own instance array),
  Kiln's real ``sdf.vert``/``sdf.frag`` through ``glsl_rewrite``, one draw, presented to a real GLFW surface.
  Completion: ``queue.on_submitted_work_done_sync()`` after ``present()``, inside the timed frame.
* ``free`` mode on both sides drops those waits (``bench_2d``'s own method: the swap/present throttles).

Frame time is reported two ways. "whole" is what a Kiln sketch would see: build (Python records, the
same on any backend; measured in the zengl run) + upload + draw + present. "backend" is upload + draw +
present only (zengl: whole frame minus ``draw_fn`` time, so it still carries Kiln's renderer glue; wgpu:
the minimal port, which carries none). The wgpu whole frame is composed (zengl's measured build median
added to the wgpu backend frame): the wgpu process does not run the Kiln sketch. It is additive only in
``finish`` mode, where nothing overlaps.

``--offscreen-only`` skips every presented wgpu variant (a covered window makes wgpu-native refuse the
surface texture) and renders wgpu startup's first frame offscreen; the zengl side is unchanged.
``--no-wait`` skips the load wait (smoke runs only; the JSON then says so).

Nothing here tunes either side beyond a straightforward port; obvious missed optimisations are listed
in the report, not applied.
"""

import argparse
import ctypes
import ctypes.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "bench"))

SIZE = (800, 600)
UPLOAD_WINDOW = (1000, 800)  # tests/test_image_stream.py's window
UPLOAD_LOAD = 100  # full-window draws of the image per frame (same test); --load overrides
UPLOAD_SIZE = (300, 100)
FRAMES = 300
WARMUP = 30
LOAD_LIMIT = 2.0
SCENES = ("10k circle", "200k circles (bulk)")
SURFACE_FORMAT = "bgra8unorm"  # Kiln's target is not sRGB (items 2 to 4)
RESULT = "RESULT "


def ms(since):
    return (time.perf_counter() - since) * 1e3


def gl_finish():
    lib = ctypes.CDLL("/System/Library/Frameworks/OpenGL.framework/OpenGL")
    return lib.glFinish


def series(values):
    a = np.asarray(values, float)
    return {
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "mean_ms": float(a.mean()),
        "n": int(a.size),
    }


def emit(result):
    print(RESULT + json.dumps(result), flush=True)


# ---------------------------------------------------------------------------- zengl workers


def worker_capture(args):
    """Saves the SDF records of each scene (from Kiln's own instance array) for the wgpu workers."""
    import bench_2d
    import sdf

    factories = {
        "10k circle": bench_2d.circles_loop(10_000),
        "200k circles (bulk)": bench_2d.circles_bulk(200_000),
    }
    out = {}
    for scene, factory in factories.items():
        _, records = sdf.zengl_frame(factory(), 1.0)
        path = Path(args.records) / (scene.split()[0] + ".npy")
        np.save(path, records)
        out[scene] = {"path": str(path), "records": len(records)}
    emit(out)


def worker_zengl_frames(args):
    import bench_2d

    import kiln
    from kiln._window import GlfwWindow

    finish = gl_finish() if args.mode == "finish" else None
    draw_fn = {
        "10k circle": bench_2d.circles_loop(10_000),
        "200k circles (bulk)": bench_2d.circles_bulk(200_000),
    }[args.scene]()

    class Timed(kiln.App):
        def __init__(self):
            self.starts, self.builds, self.ends = [], [], []

        def draw(self):
            if finish:
                finish()
            self.starts.append(time.perf_counter())
            kiln.background(10, 10, 20)
            t = time.perf_counter()
            draw_fn()
            self.builds.append(time.perf_counter() - t)

    app = Timed()
    window = GlfwWindow(*SIZE, title="compare zengl", vsync=False)
    renderer = window.renderer
    end_frame = renderer.end_frame

    def timed_end():
        t = time.perf_counter()
        end_frame()
        app.ends.append(time.perf_counter() - t)

    renderer.end_frame = timed_end
    try:
        window.loop(app, frames=WARMUP + args.frames + 1)
    finally:
        window.close()
    frame = np.diff(app.starts)[WARMUP:] * 1e3
    build = np.array(app.builds[WARMUP : WARMUP + args.frames]) * 1e3
    ends = np.array(app.ends[WARMUP : WARMUP + args.frames]) * 1e3
    emit(
        {
            "whole": series(frame),
            "build": series(build),
            "backend": series(frame - build),
            "end_frame_cpu": series(ends),
        }
    )


class Stream:
    """tests/test_image_stream.py's workload, on Kiln: a 300x100 image updated every frame under
    ``UPLOAD_LOAD`` full-window draws of it. ``images`` take turns (1 = the same image every time)."""

    def __init__(self, images, finish):
        import kiln

        self.kiln, self.images, self.finish = kiln, images, finish
        self.starts, self.uploads, self.turn = [], [], 0

    def make_app(self):
        kiln, stream = self.kiln, self

        class App(kiln.App):
            def setup(self):
                self.pool = [kiln.Image() for _ in range(stream.images)]
                self.pixels = np.random.default_rng(0).integers(
                    0, 255, (UPLOAD_SIZE[1], UPLOAD_SIZE[0], 4), dtype=np.uint8
                )
                for image in self.pool:
                    image.pixels = self.pixels

            def draw(self):
                if stream.finish:
                    stream.finish()
                stream.starts.append(time.perf_counter())
                kiln.background(0)
                stream.turn += 1
                self.pixels[:, :, 0] = kiln.clock.frame * 7 % 256
                t = time.perf_counter()
                self.pool[stream.turn % stream.images].pixels = self.pixels
                stream.uploads.append(time.perf_counter() - t)
                kiln.tint(255, 255, 255, 40)
                for _ in range(UPLOAD_LOAD):
                    self.pool[stream.turn % stream.images].draw(0, 0, *UPLOAD_WINDOW)

        return App()


def worker_zengl_upload(args):
    from kiln._window import GlfwWindow
    from kiln.graphics import texture as texture_module

    variant = args.variant  # shipped | stall | two
    if variant != "shipped":  # rotation off: Kiln's pre-fix behaviour (gap 11)
        texture_module._DRAWN_FRAMES = -1
    stream = Stream(2 if variant == "two" else 1, gl_finish() if args.mode == "finish" else None)
    window = GlfwWindow(*UPLOAD_WINDOW, title="compare zengl upload", vsync=False)
    try:
        window.loop(stream.make_app(), frames=WARMUP + args.frames + 1)
    finally:
        window.close()
    emit(
        {
            "upload": series(np.array(stream.uploads[WARMUP : WARMUP + args.frames]) * 1e3),
            "frame": series(np.diff(stream.starts)[WARMUP:] * 1e3),
        }
    )


def worker_zengl_startup(args):
    t0 = time.perf_counter()
    import kiln
    from kiln._window import GlfwWindow

    import_ms = ms(t0)
    finish = gl_finish()
    t = time.perf_counter()
    window = GlfwWindow(*SIZE, title="compare zengl startup", vsync=False)
    window_ms = ms(t)

    class One(kiln.App):
        def draw(self):
            kiln.background(10, 10, 20)
            kiln.fill(255, 160, 60)
            kiln.circle(100, 100, 20)

    t = time.perf_counter()
    window.loop(One(), frames=1)
    finish()
    first_frame_ms = ms(t)
    print("FIRST_FRAME", flush=True)
    window.close()
    emit({"import_ms": import_ms, "window_ms": window_ms, "first_frame_ms": first_frame_ms})


# ---------------------------------------------------------------------------- wgpu workers


def accessory_app():
    """Kiln's _set_activation_policy(ACCESSORY): no Dock icon, never activated (as hello.py)."""
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(send)
    setp = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(send)
    app = get(objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication"))
    setp(app, objc.sel_registerName(b"setActivationPolicy:"), 1)


class Surface:
    """A visible (like bench_2d's), never-focused GLFW window with a wgpu surface.

    wgpu refuses a surface texture ("Occluded") until macOS has shown the window, and for good
    if the window is hidden; ``wait_until_shown`` takes the first texture once it is offered."""

    def __init__(self, points, title, present=True, timings=None):
        import glfw
        import wgpu
        from wgpu.utils.glfw_present_info import get_glfw_present_info

        self.glfw, self.wgpu = glfw, wgpu
        t = time.perf_counter()
        glfw.init_hint(glfw.COCOA_MENUBAR, False)
        if not glfw.init():
            sys.exit("glfw.init() failed")
        accessory_app()
        glfw.default_window_hints()
        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        glfw.window_hint(glfw.FOCUSED, False)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
        self.window = glfw.create_window(*points, title, None, None)
        self.size = glfw.get_framebuffer_size(self.window)
        window_ms = ms(t)
        t = time.perf_counter()
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        adapter_ms = ms(t)
        t = time.perf_counter()
        self.device = adapter.request_device_sync()
        device_ms = ms(t)
        self.backend = adapter.info["backend_type"]
        t = time.perf_counter()
        self.ctx = wgpu.gpu.get_canvas_context(get_glfw_present_info(self.window, vsync=False))
        self.ctx.set_physical_size(*self.size)
        self.ctx.configure(
            device=self.device, format=SURFACE_FORMAT, usage=wgpu.TextureUsage.RENDER_ATTACHMENT
        )
        surface_ms = ms(t)
        if timings is not None:
            timings.update(
                window_ms=window_ms, adapter_ms=adapter_ms, device_ms=device_ms, surface_ms=surface_ms
            )
        self.offscreen = None
        if present:
            self.wait_until_shown()
        else:
            self.offscreen = self.device.create_texture(
                size=(*self.size, 1),
                format=SURFACE_FORMAT,
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
            )

    def wait_until_shown(self):
        for _ in range(200):
            self.glfw.poll_events()
            try:
                self.ctx.get_current_texture()
                self.ctx.present()
                return
            except Exception as error:
                if "Occluded" not in str(error):
                    raise
                time.sleep(0.01)
        sys.exit("the wgpu window never became visible")

    occluded = 0  # presented frames that waited for the window to be visible again

    def target_view(self):
        if self.offscreen is not None:
            return self.offscreen.create_view()
        # macOS reports a covered window (or a sleeping display) as occluded mid-run: wait for
        # it, count the frame, and give up after 10 s rather than time a hidden window.
        waited = time.perf_counter()
        while True:
            try:
                return self.ctx.get_current_texture().create_view()
            except Exception as error:
                if "Occluded" not in str(error):
                    raise
            if time.perf_counter() - waited > 10:
                sys.exit("the wgpu window stayed occluded for 10 s")
            self.occluded += 1
            self.glfw.poll_events()
            time.sleep(0.01)

    def present(self):
        if self.offscreen is None:
            self.ctx.present()

    def close(self):
        self.glfw.destroy_window(self.window)
        self.glfw.terminate()


PREMULTIPLIED = {
    "color": {"operation": "add", "src_factor": "one", "dst_factor": "one-minus-src-alpha"},
    "alpha": {"operation": "add", "src_factor": "one", "dst_factor": "one-minus-src-alpha"},
}


def run_pass(device, view, clear, draw):
    encoder = device.create_command_encoder()
    rp = encoder.begin_render_pass(
        color_attachments=[
            {"view": view, "clear_value": clear, "load_op": "clear", "store_op": "store"}
        ]
    )
    draw(rp)
    rp.end()
    device.queue.submit([encoder.finish()])


class SdfDraw:
    """Kiln's SDF batch on wgpu: the records texture re-uploaded per frame (full rows, then the
    partial row: what Kiln's ``_upload_records`` does), one instanced draw. A straightforward port."""

    def __init__(self, surface, records, timings=None):
        import sdf
        from kiln.graphics import bitmap_font
        from kiln.graphics.renderer import FLOATS_PER_INSTANCE, RECORDS_PER_ROW

        t = time.perf_counter()
        vert, frag = sdf.kiln_sources()
        translated = sdf.translate_program(vert, frag, sdf.kiln_includes())
        if timings is not None:
            timings["translate_ms"] = ms(t)
        wgpu, device = surface.wgpu, surface.device
        self.device, self.records, self.n = (
            device,
            np.ascontiguousarray(records, np.float32),
            len(records),
        )
        self.per_row, self.floats = RECORDS_PER_ROW, FLOATS_PER_INSTANCE
        rows = -(-self.n // RECORDS_PER_ROW)
        self.rows_full = self.n // RECORDS_PER_ROW
        self.tail = self.n - self.rows_full * RECORDS_PER_ROW
        self.records_texture = device.create_texture(
            size=(RECORDS_PER_ROW * 5, rows, 1),
            format="rgba32float",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        atlas = sdf.create_texture(
            device, bitmap_font.ATLAS_SIZE, "r8unorm", bitmap_font.atlas_pixels()
        )
        textures = {"kiln_records": self.records_texture, "kiln_atlas": atlas}
        layout = translated.layout
        both = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
        uniforms = sdf.kiln_uniforms(1.0, layout.members)
        entries = [{"binding": 0, "visibility": both, "buffer": {"type": "uniform"}}]
        bind = [
            {
                "binding": 0,
                "resource": {
                    "buffer": device.create_buffer_with_data(
                        data=layout.pack(uniforms), usage=wgpu.BufferUsage.UNIFORM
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
                {"binding": binding, "visibility": both, "texture": {"sample_type": sample}}
            )
            bind.append({"binding": binding, "resource": texture.create_view()})
        for binding in layout.samplers.values():
            entries.append(
                {"binding": binding, "visibility": both, "sampler": {"type": "filtering"}}
            )
            sampler = device.create_sampler(mag_filter="nearest", min_filter="nearest")
            bind.append({"binding": binding, "resource": sampler})
        bgl = device.create_bind_group_layout(entries=entries)
        self.pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
            vertex={
                "module": device.create_shader_module(
                    label="sdf.vert", code=translated.sources["vert"]
                ),
                "entry_point": "main",
            },
            primitive={"topology": "triangle-strip"},
            fragment={
                "module": device.create_shader_module(
                    label="sdf.frag", code=translated.sources["frag"]
                ),
                "entry_point": "main",
                "targets": [{"format": SURFACE_FORMAT, "blend": PREMULTIPLIED}],
            },
        )
        self.group = device.create_bind_group(layout=bgl, entries=bind)

    def upload(self):
        """Writes all records to the records texture."""
        queue, row_floats = self.device.queue, self.per_row * self.floats
        if self.rows_full:
            queue.write_texture(
                {"texture": self.records_texture},
                self.records[: self.rows_full * self.per_row],
                {"bytes_per_row": row_floats * 4, "rows_per_image": self.rows_full},
                (self.per_row * 5, self.rows_full, 1),
            )
        if self.tail:
            queue.write_texture(
                {"texture": self.records_texture, "origin": (0, self.rows_full, 0)},
                self.records[self.rows_full * self.per_row :],
                {"bytes_per_row": self.tail * self.floats * 4},
                (self.tail * 5, 1, 1),
            )

    def draw(self, rp):
        rp.set_pipeline(self.pipeline)
        rp.set_bind_group(0, self.group)
        rp.draw(4, self.n, 0, 0)


def worker_wgpu_frames(args):
    import glfw

    surface = Surface(SIZE, "compare wgpu", present=args.present == "1")
    records = np.load(args.records)
    sdf_draw = SdfDraw(surface, records)
    device, queue = surface.device, surface.device.queue
    clear = tuple(c / 255 for c in (10, 10, 20, 255))
    finish = args.mode == "finish"
    starts, uploads, submits = [], [], []
    for _ in range(WARMUP + args.frames + 1):
        glfw.poll_events()
        t0 = time.perf_counter()
        starts.append(t0)
        sdf_draw.upload()
        t1 = time.perf_counter()
        run_pass(device, surface.target_view(), clear, sdf_draw.draw)
        surface.present()
        t2 = time.perf_counter()
        if finish:
            queue.on_submitted_work_done_sync()
        uploads.append(t1 - t0)
        submits.append(t2 - t1)
    surface.close()
    emit(
        {
            "backend": series(np.diff(starts)[WARMUP:] * 1e3),
            "upload_cpu": series(np.array(uploads[WARMUP : WARMUP + args.frames]) * 1e3),
            "draw_submit_present_cpu": series(np.array(submits[WARMUP : WARMUP + args.frames]) * 1e3),
            "adapter_backend": surface.backend,
            "occluded_waits": surface.occluded,
        }
    )


UPLOAD_WGSL = """
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
    var p = array<vec2f, 4>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(1, 1));
    var o: VOut;
    o.pos = vec4f(p[vi], 0, 1);
    o.uv = vec2f(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5);
    return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4f {
    return textureSample(tex, smp, in.uv) * (40.0 / 255.0);
}
"""


def worker_wgpu_upload(args):
    import glfw

    surface = Surface(UPLOAD_WINDOW, "compare wgpu upload", present=args.present == "1")
    wgpu, device, queue = surface.wgpu, surface.device, surface.device.queue
    textures = [
        device.create_texture(
            size=(*UPLOAD_SIZE, 1),
            format="rgba8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        for _ in range(2 if args.variant == "two" else 1)
    ]
    sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
    bgl = device.create_bind_group_layout(
        entries=[
            {
                "binding": 0,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "texture": {"sample_type": "float"},
            },
            {
                "binding": 1,
                "visibility": wgpu.ShaderStage.FRAGMENT,
                "sampler": {"type": "filtering"},
            },
        ]
    )
    groups = [
        device.create_bind_group(
            layout=bgl,
            entries=[
                {"binding": 0, "resource": texture.create_view()},
                {"binding": 1, "resource": sampler},
            ],
        )
        for texture in textures
    ]
    module = device.create_shader_module(code=UPLOAD_WGSL)
    pipeline = device.create_render_pipeline(
        layout=device.create_pipeline_layout(bind_group_layouts=[bgl]),
        vertex={"module": module, "entry_point": "vs"},
        primitive={"topology": "triangle-strip"},
        fragment={
            "module": module,
            "entry_point": "fs",
            "targets": [{"format": SURFACE_FORMAT, "blend": PREMULTIPLIED}],
        },
    )
    pixels = np.random.default_rng(0).integers(
        0, 255, (UPLOAD_SIZE[1], UPLOAD_SIZE[0], 4), dtype=np.uint8
    )
    finish = args.mode == "finish"
    starts, uploads = [], []
    turn = 0

    for frame in range(WARMUP + args.frames + 1):
        glfw.poll_events()
        starts.append(time.perf_counter())
        turn += 1
        index = turn % len(textures)
        pixels[:, :, 0] = frame * 7 % 256
        t = time.perf_counter()
        queue.write_texture(
            {"texture": textures[index]},
            pixels,
            {"bytes_per_row": UPLOAD_SIZE[0] * 4, "rows_per_image": UPLOAD_SIZE[1]},
            (*UPLOAD_SIZE, 1),
        )
        uploads.append(time.perf_counter() - t)

        def draw(rp, index=index):
            rp.set_pipeline(pipeline)
            rp.set_bind_group(0, groups[index])
            for _ in range(UPLOAD_LOAD):  # 100 full-window draws, as Kiln's 100 Image.draw calls
                rp.draw(4, 1, 0, 0)

        run_pass(device, surface.target_view(), (0, 0, 0, 1), draw)
        surface.present()
        if finish:
            queue.on_submitted_work_done_sync()
    surface.close()
    emit(
        {
            "upload": series(np.array(uploads[WARMUP : WARMUP + args.frames]) * 1e3),
            "frame": series(np.diff(starts)[WARMUP:] * 1e3),
        }
    )


def worker_wgpu_startup(args):
    t0 = time.perf_counter()
    import glfw  # noqa: F401
    import sdf  # noqa: F401
    import wgpu  # noqa: F401

    import kiln  # noqa: F401  # a port still imports Kiln, as the zengl side does

    import_ms = ms(t0)
    timings = {}
    surface = Surface(SIZE, "compare wgpu startup", present=not args.offscreen_only, timings=timings)
    records = np.load(args.records)[:1]
    t = time.perf_counter()
    sdf_draw = SdfDraw(surface, records, timings)
    pipeline_ms = ms(t)
    t = time.perf_counter()
    sdf_draw.upload()
    run_pass(
        surface.device,
        surface.target_view(),
        tuple(c / 255 for c in (10, 10, 20, 255)),
        sdf_draw.draw,
    )
    surface.present()
    surface.device.queue.on_submitted_work_done_sync()
    first_frame_ms = ms(t)
    print("FIRST_FRAME", flush=True)
    surface.close()
    emit(
        {
            "import_ms": import_ms,
            "pipeline_ms": pipeline_ms,
            "first_frame_ms": first_frame_ms,
            **timings,
        }
    )


WORKERS = {
    "capture": worker_capture,
    "zengl-frames": worker_zengl_frames,
    "zengl-upload": worker_zengl_upload,
    "zengl-startup": worker_zengl_startup,
    "wgpu-frames": worker_wgpu_frames,
    "wgpu-upload": worker_wgpu_upload,
    "wgpu-startup": worker_wgpu_startup,
}

# ---------------------------------------------------------------------------- parent


def machine_state():
    """Load average and CPU idle share right now (top's instantaneous second sample)."""
    load = os.getloadavg()
    idle = None
    out = subprocess.run(
        ["top", "-l", "2", "-s", "1", "-n", "0"], capture_output=True, text=True
    ).stdout
    for line in out.splitlines()[::-1]:
        if line.startswith("CPU usage"):
            idle = float(line.split("sys,")[1].split("%")[0])
            break
    return {"load_1m": load[0], "load_5m": load[1], "cpu_idle_pct": idle}


def wait_for_quiet(wait=True):
    print("$ uptime")
    print(subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip(), flush=True)
    deadline = time.time() + (15 * 60 if wait else 0)
    while True:
        load = os.getloadavg()[0]
        if load < LOAD_LIMIT:
            return load, True
        if time.time() >= deadline:
            return load, False
        print(f"load {load:.2f} >= {LOAD_LIMIT}; waiting 30 s", flush=True)
        time.sleep(30)


def run_worker(name, extra=(), first_frame=False):
    """Runs one worker in a fresh process. Returns its RESULT, the wall time from spawn to the
    worker's FIRST_FRAME line (if asked), and the machine state just before it started."""
    env = dict(os.environ, KILN_BACKGROUND="1")
    cmd = [sys.executable, str(Path(__file__)), "--worker", name, *map(str, extra)]
    state = machine_state()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wall = None
    result = None
    for line in proc.stdout:
        if line.startswith("FIRST_FRAME") and wall is None:
            wall = (time.perf_counter() - t0) * 1e3
        elif line.startswith(RESULT):
            result = json.loads(line[len(RESULT) :])
    err = proc.stderr.read()
    if proc.wait() != 0 or result is None:
        sys.exit(f"worker {name} {list(extra)} failed (rc {proc.returncode}):\n{err[-2000:]}")
    result["_state"] = state
    if first_frame:
        result["_wall_to_first_frame_ms"] = wall
    return result


def spread(values):
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "spread": max(values) - min(values),
        "runs": values,
    }


def dig(result, path):
    for part in path:
        result = result[part]
    return result


def collect(runs, keys):
    """Per-run results to {metric: spread over runs}; ``keys`` are paths into each result."""
    return {"/".join(k): spread([dig(r, k) for r in runs]) for k in keys}


def venv_bytes(venv):
    total = 0
    for site in venv.glob("lib/python*/site-packages"):
        for path in site.rglob("*"):
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
    return total


def install_weight(wgpu_version, zengl_version):
    tmp = Path(tempfile.mkdtemp(prefix="kiln-wgpu-venvs-"))
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    kiln_without_zengl = [
        "glfw>=2.10,<3",
        "numpy>=2.0",
        "mapbox-earcut>=2.1,<3",
        "pillow>=11.0,<13",
        "numba>=0.68,<0.69",
    ]

    def make(name, packages):
        venv = tmp / name
        subprocess.run(["uv", "venv", "--quiet", "--python", py, str(venv)], check=True)
        if packages:
            subprocess.run(
                ["uv", "pip", "install", "--quiet", "--python", str(venv / "bin/python"), *packages],
                check=True,
            )
        site = next(venv.glob("lib/python*/site-packages"))
        return venv_bytes(venv), sorted(p.name for p in site.iterdir() if p.is_dir())

    try:
        empty, _ = make("empty", [])
        base, _ = make("base", kiln_without_zengl)
        with_zengl, _ = make("zengl", [*kiln_without_zengl, f"zengl=={zengl_version}"])
        with_wgpu, wgpu_dirs = make("wgpu", [*kiln_without_zengl, f"wgpu=={wgpu_version}"])
        only_zengl, _ = make("only-zengl", [f"zengl=={zengl_version}"])
        only_wgpu, only_dirs = make("only-wgpu", [f"wgpu=={wgpu_version}"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mb = 1e6
    return {
        "method": "sum of file sizes (bytes, apparent) in site-packages of throwaway `uv venv` + "
        "`uv pip install`; delta = venv with the backend minus the same venv without it. The base "
        "is Kiln's own dependencies except zengl (glfw, numpy, mapbox-earcut, pillow, numba), so "
        "numpy and glfw, which wgpu's dependencies also need, are not charged to wgpu.",
        "base_mb": base / mb,
        "empty_venv_mb": empty / mb,
        "added_by_zengl_mb": (with_zengl - base) / mb,
        "added_by_wgpu_mb": (with_wgpu - base) / mb,
        "standalone_zengl_mb": (only_zengl - empty) / mb,
        "standalone_wgpu_mb": (only_wgpu - empty) / mb,
        "top_level_dirs_standalone_wgpu_venv": only_dirs,
        "threshold_mb": 50,
    }


def verdict(value, limit):
    return "met" if value <= limit else "not met"


def present_variants(out):
    return ("offscreen",) if out["meta"].get("offscreen_only") else ("offscreen", "present")


def criteria(out):
    result = {}
    variants = present_variants(out)
    note = "a difference smaller than the run-to-run spread counts as no difference"
    for scene in SCENES:
        for mode in ("finish", "free"):
            for present in variants:
                f = out["frame_time"][scene][mode][f"wgpu_{present}"]
                result[f"frame_time:{scene}:{mode}:wgpu_{present}"] = {
                    "threshold": "wgpu median <= 1.1x zengl median",
                    "whole_frame_ratio": f["ratio_whole_median"],
                    "whole_frame_verdict": verdict(f["ratio_whole_median"], 1.1),
                    "backend_only_ratio": f["ratio_backend_median"],
                    "backend_only_verdict": verdict(f["ratio_backend_median"], 1.1),
                    "note": note,
                }
    up = out["image_upload"]["results"]
    for mode, load in UPLOAD_CASES:
        for z in ("shipped", "stall", "two"):
            for w in ("one", "two"):
                for present in variants:
                    zp = up[f"zengl_{z}_{mode}_L{load}"]["upload/p95_ms"]
                    wp = up[f"wgpu_{w}_{present}_{mode}_L{load}"]["upload/p95_ms"]
                    result[f"upload_p95:{mode}:load{load}:wgpu_{w}_{present}_vs_zengl_{z}"] = {
                        "threshold": "wgpu upload p95 <= zengl upload p95",
                        "wgpu_p95_ms": wp["median"],
                        "zengl_p95_ms": zp["median"],
                        "verdict": verdict(wp["median"], zp["median"]),
                        "spread_wgpu_ms": wp["spread"],
                        "spread_zengl_ms": zp["spread"],
                    }
    s = out["startup"]
    z_wall = s["zengl"]["_wall_to_first_frame_ms"]["median"]
    delta = s["wgpu"]["_wall_to_first_frame_ms"]["median"] - z_wall
    result["startup"] = {
        "threshold": "wgpu within +300 ms of zengl",
        "delta_ms": delta,
        "delta_excluding_python_glsl_rewrite_ms": s["wgpu_excluding_python_glsl_rewrite_ms"] - z_wall,
        "verdict": verdict(delta, 300),
    }
    w = out["install_weight"]
    result["install_weight"] = {
        "threshold": "added < 50 MB",
        "added_mb": w["added_by_wgpu_mb"],
        "standalone_mb": w["standalone_wgpu_mb"],
        "verdict": "met" if w["added_by_wgpu_mb"] < 50 else "not met",
    }
    result["user_glsl"] = {
        "verdict": "not measurable here",
        "see": "items 3 and 4: translated by a Kiln-owned rewrite (user_glsl: translated)",
    }
    result["port_footprint"] = {
        "verdict": "not measurable here",
        "see": "item 1 touch table: 6 files, 36 lines besides renderer.py (7 counting shader.py)",
    }
    return result


def summarise(out):
    for scene, entry in out["frame_time"].items():
        for mode in ("finish", "free"):
            z = entry[mode]["zengl_kiln"]
            print(
                f"{scene} [{mode}] zengl whole {z['whole/median_ms']['median']:.2f}/"
                f"{z['whole/p95_ms']['median']:.2f} ms (build {z['build/median_ms']['median']:.2f}, "
                f"backend {z['backend/median_ms']['median']:.2f})"
            )
            for present in present_variants(out):
                f = entry[mode][f"wgpu_{present}"]
                w, c = f["backend"], f["whole_composed"]
                print(
                    f"    wgpu {present}: backend {w['backend/median_ms']['median']:.2f}/"
                    f"{w['backend/p95_ms']['median']:.2f} ms, composed whole "
                    f"{c['median_ms']['median']:.2f} | ratio whole {f['ratio_whole_median']:.2f} "
                    f"backend {f['ratio_backend_median']:.2f}"
                )
    for name, r in out["image_upload"]["results"].items():
        print(
            f"upload {name}: upload p50 {r['upload/median_ms']['median']:.3f} "
            f"p95 {r['upload/p95_ms']['median']:.3f} ms; frame p50 "
            f"{r['frame/median_ms']['median']:.2f} p95 {r['frame/p95_ms']['median']:.2f} ms"
        )
    s = out["startup"]
    print(
        f"startup zengl {s['zengl']['_wall_to_first_frame_ms']['median']:.0f} ms, "
        f"wgpu {s['wgpu']['_wall_to_first_frame_ms']['median']:.0f} ms"
    )
    w = out["install_weight"]
    print(f"install: zengl +{w['added_by_zengl_mb']:.1f} MB, wgpu +{w['added_by_wgpu_mb']:.1f} MB")


def frame_configs(scene, records, frames, variants):
    configs = {}
    for mode in ("finish", "free"):
        configs[f"zengl_{mode}"] = (
            "zengl-frames",
            ["--scene", scene, "--mode", mode, "--frames", frames],
        )
        for present in variants:
            configs[f"wgpu_{present}_{mode}"] = (
                "wgpu-frames",
                ["--mode", mode, "--present", "1" if present == "present" else "0",
                 "--records", records, "--frames", frames],
            )
    return configs


UPLOAD_CASES = (("finish", 100), ("free", 100), ("free", 400))  # (mode, full-window draws per frame)


def upload_configs(frames, variants):
    configs = {}
    for mode, load in UPLOAD_CASES:
        extra = ["--mode", mode, "--load", load, "--frames", frames]
        for variant in ("shipped", "stall", "two"):
            configs[f"zengl_{variant}_{mode}_L{load}"] = ("zengl-upload", ["--variant", variant, *extra])
        for variant in ("one", "two"):
            for present in variants:
                configs[f"wgpu_{variant}_{present}_{mode}_L{load}"] = (
                    "wgpu-upload",
                    ["--variant", variant, "--present", "1" if present == "present" else "0", *extra],
                )
    return configs


def run_rounds(label, configs, runs):
    collected = {name: [] for name in configs}
    for round_ in range(runs):
        for name, (worker, extra) in configs.items():
            print(f"[{label}] {name} round {round_ + 1}/{runs}", flush=True)
            collected[name].append(run_worker(worker, extra))
    return collected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--startup-runs", type=int, default=7)
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--worker")
    parser.add_argument("--scene")
    parser.add_argument("--mode", default="finish")
    parser.add_argument("--present", default="1")
    parser.add_argument("--variant", default="shipped")
    parser.add_argument("--records", default="")
    parser.add_argument("--load", type=int, default=UPLOAD_LOAD)
    parser.add_argument("--offscreen-only", action="store_true")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    globals()["UPLOAD_LOAD"] = args.load

    if os.environ.get("KILN_BACKGROUND") != "1":
        sys.exit("run with KILN_BACKGROUND=1: a spike window must never take focus")
    if args.worker:
        WORKERS[args.worker](args)
        return
    if not args.json:
        sys.exit("usage: compare.py --json <path>")

    import wgpu
    import zengl

    load, quiet = wait_for_quiet(wait=not args.no_wait)
    validity = "valid" if quiet else f"load {load:.2f}, not valid for the decision"
    print(f"load_average_at_start={load:.2f}  {validity}", flush=True)
    zengl_version = getattr(zengl, "__version__", None) or __import__("importlib.metadata").metadata.version("zengl")
    out = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "uptime": subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip(),
            "load_1m_at_start": load,
            "state_at_start": machine_state(),
            "validity": validity,
            "display": "3440x1440 at 100 Hz (system_profiler); a presented wgpu surface paces at the refresh even in `immediate` mode",
            "wgpu": wgpu.__version__,
            "zengl": zengl_version,
            "runs": args.runs,
            "offscreen_only": args.offscreen_only,
            "startup_first_frame": "offscreen texture (no surface texture taken)" if args.offscreen_only else "presented to the surface",
            "no_wait": args.no_wait,
            "frames": args.frames,
            "warmup": WARMUP,
            "scene_size": SIZE,
            "upload_window": UPLOAD_WINDOW,
            "completion": {
                "zengl": "glFinish() via ctypes at the start of each draw(), before the frame timestamp (finish mode)",
                "wgpu": "queue.on_submitted_work_done_sync() after present(), inside the frame (finish mode)",
                "free": "no wait on either side: bench_2d's own method",
            },
        }
    }
    variants = ("offscreen",) if args.offscreen_only else ("present", "offscreen")
    records_dir = Path(tempfile.mkdtemp(prefix="kiln-wgpu-records-"))
    try:
        cap = run_worker("capture", ["--records", records_dir])
        records = {scene: cap[scene]["path"] for scene in SCENES}
        out["meta"]["records"] = {scene: cap[scene]["records"] for scene in SCENES}

        # ---- frame time
        frame = {}
        states = {}
        for scene in SCENES:
            collected = run_rounds(f"frames {scene}", frame_configs(scene, records[scene], args.frames, variants), args.runs)
            states[scene] = {n: [r["_state"] for r in rs] for n, rs in collected.items()}
            entry = {}
            for mode in ("finish", "free"):
                z = collected[f"zengl_{mode}"]
                build_median = statistics.median(r["build"]["median_ms"] for r in z)
                zw = collect(
                    z,
                    [
                        ("whole", "median_ms"),
                        ("whole", "p95_ms"),
                        ("backend", "median_ms"),
                        ("backend", "p95_ms"),
                        ("build", "median_ms"),
                        ("end_frame_cpu", "median_ms"),
                    ],
                )
                entry[mode] = {"zengl_kiln": zw}
                for present in variants:
                    w = collected[f"wgpu_{present}_{mode}"]
                    ww = collect(
                        w,
                        [
                            ("backend", "median_ms"),
                            ("backend", "p95_ms"),
                            ("upload_cpu", "median_ms"),
                            ("draw_submit_present_cpu", "median_ms"),
                        ],
                    )
                    composed = {
                        "median_ms": spread([r["backend"]["median_ms"] + build_median for r in w]),
                        "p95_ms": spread([r["backend"]["p95_ms"] + build_median for r in w]),
                        "build_median_added_ms": build_median,
                        "note": "wgpu backend frame + zengl build median (record building is backend-independent); additive only in finish mode",
                    }
                    entry[mode][f"wgpu_{present}"] = {
                        "backend": ww,
                        "whole_composed": composed,
                        "ratio_whole_median": composed["median_ms"]["median"] / zw["whole/median_ms"]["median"],
                        "ratio_backend_median": ww["backend/median_ms"]["median"] / zw["backend/median_ms"]["median"],
                    }
            frame[scene] = entry
        out["frame_time"] = frame
        out["frame_time_machine_states"] = states

        # ---- image upload
        collected = run_rounds("upload", upload_configs(args.frames, variants), args.runs)
        out["image_upload"] = {
            "workload": "300x100 uint8 RGBA image rewritten every frame under N full-window alpha draws of it, 1000x800 window (tests/test_image_stream.py uses N=100; L400 makes the GPU run further behind). The zengl stall needs the GPU to be behind, so `finish` mode (which waits every frame) hides it by construction; `free` mode shows it",
            "variants": "zengl_shipped = Kiln as merged (rotating spare images); zengl_stall = rotation off, one image (the gap 11 pattern); zengl_two = rotation off, two images in turn; wgpu_one = one texture, queue.write_texture every frame; wgpu_two = two textures in turn",
            "results": {
                name: collect(
                    rs,
                    [
                        ("upload", "median_ms"),
                        ("upload", "p95_ms"),
                        ("frame", "median_ms"),
                        ("frame", "p95_ms"),
                    ],
                )
                for name, rs in collected.items()
            },
            "machine_states": {n: [r["_state"] for r in rs] for n, rs in collected.items()},
        }

        # ---- cold startup
        startup = {"zengl": [], "wgpu": []}
        startup_extra = ["--records", records["10k circle"]] + (["--offscreen-only"] if args.offscreen_only else [])
        for round_ in range(args.startup_runs):
            print(f"[startup] round {round_ + 1}/{args.startup_runs}", flush=True)
            startup["zengl"].append(run_worker("zengl-startup", first_frame=True))
            startup["wgpu"].append(
                run_worker("wgpu-startup", startup_extra, first_frame=True)
            )
        out["startup"] = {
            "definition": "wall time from spawning the Python process to the worker printing FIRST_FRAME after one finished frame (fresh process each run, page cache warm). Both import kiln; wgpu also imports wgpu and the spike's sdf/glsl_rewrite helpers.",
            "zengl": collect(
                startup["zengl"],
                [("_wall_to_first_frame_ms",), ("import_ms",), ("window_ms",), ("first_frame_ms",)],
            ),
            "wgpu": collect(
                startup["wgpu"],
                [
                    ("_wall_to_first_frame_ms",),
                    ("import_ms",),
                    ("window_ms",),
                    ("adapter_ms",),
                    ("device_ms",),
                    ("surface_ms",),
                    ("translate_ms",),
                    ("pipeline_ms",),
                    ("first_frame_ms",),
                ],
            ),
            "wgpu_excluding_python_glsl_rewrite_ms": statistics.median(
                r["_wall_to_first_frame_ms"] - r["translate_ms"] for r in startup["wgpu"]
            ),
        }

        # ---- install weight
        print("[install] building throwaway venvs", flush=True)
        out["install_weight"] = install_weight(wgpu.__version__, zengl_version)
    finally:
        shutil.rmtree(records_dir, ignore_errors=True)

    out["meta"]["state_at_end"] = machine_state()
    out["criteria"] = criteria(out)
    if not quiet:
        out["meta"]["every_number"] = validity
    Path(args.json).expanduser().write_text(json.dumps(out, indent=2))
    print(f"wrote {args.json}")
    print(f"load_average_at_start={load:.2f}  at_end={os.getloadavg()[0]:.2f}  ({validity})")
    summarise(out)


if __name__ == "__main__":
    main()
