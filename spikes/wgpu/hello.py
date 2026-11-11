"""wgpu-py end to end on a GLFW window: clear, present at the display's pixel ratio, read back.

    KILN_BACKGROUND=1 uv run --with wgpu python spikes/wgpu/hello.py [--pixel-ratio 2]

Opens a GLFW window with no client API (wgpu owns the surface), the way Kiln's own
window opens under KILN_BACKGROUND=1: an accessory app (no Dock icon, no menu bar),
created unfocused and hidden, so it never takes focus. Clears the window's surface to
a colour and presents it at the framebuffer size (window points times the display's
pixel ratio), then clears an offscreen texture to the same colour and reads one pixel
back. Exits 0 only if backend=Metal and the readback pixel equals the clear colour.
Timings are printed with the load average: on a busy machine they are not comparable.
"""

import ctypes
import ctypes.util
import os
import sys
import time

T0 = time.perf_counter()

import glfw  # noqa: E402
import wgpu  # noqa: E402
from wgpu.utils.glfw_present_info import get_glfw_present_info  # noqa: E402

CLEAR = (10, 40, 90, 255)  # 0-255, exactly representable in rgba8unorm
POINTS = (320, 200)


def ms(since):
    return (time.perf_counter() - since) * 1e3


def accessory_app():
    """Kiln's _set_activation_policy(ACCESSORY): no Dock icon, never activated."""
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


def clear_pass(device, view):
    encoder = device.create_command_encoder()
    rp = encoder.begin_render_pass(
        color_attachments=[
            {
                "view": view,
                "clear_value": tuple(c / 255 for c in CLEAR),
                "load_op": "clear",
                "store_op": "store",
            }
        ]
    )
    rp.end()
    return encoder


def main():
    ratio_override = float(sys.argv[sys.argv.index("--pixel-ratio") + 1]) if "--pixel-ratio" in sys.argv else 0
    if os.environ.get("KILN_BACKGROUND") != "1":
        sys.exit("run with KILN_BACKGROUND=1: a spike window must never take focus")
    load = os.getloadavg()
    t = time.perf_counter()
    glfw.init_hint(glfw.COCOA_MENUBAR, False)
    if not glfw.init():
        sys.exit("glfw.init() failed")
    accessory_app()
    glfw.default_window_hints()
    glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)  # wgpu creates the surface, not GL
    glfw.window_hint(glfw.VISIBLE, False)
    glfw.window_hint(glfw.DECORATED, False)
    glfw.window_hint(glfw.FOCUSED, False)
    glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
    window = glfw.create_window(*POINTS, "wgpu hello", None, None)
    window_ms = ms(t)
    fb = glfw.get_framebuffer_size(window)  # points times the display's pixel ratio
    if ratio_override:
        # This display has ratio 1.0; ask for a Retina-sized surface to prove the path.
        fb = (round(POINTS[0] * ratio_override), round(POINTS[1] * ratio_override))
    ratio = fb[0] / POINTS[0]

    t = time.perf_counter()
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    adapter_ms = ms(t)
    t = time.perf_counter()
    device = adapter.request_device_sync()
    device_ms = ms(t)
    backend = adapter.info["backend_type"]

    t = time.perf_counter()
    ctx = wgpu.gpu.get_canvas_context(get_glfw_present_info(window, vsync=False))
    ctx.set_physical_size(*fb)
    # COPY_SRC (0x01) with RENDER_ATTACHMENT (0x10): lets us also read the surface back.
    ctx.configure(device=device, format=ctx.get_preferred_format(adapter), usage=0x11)
    surface_ms = ms(t)
    startup_ms = ms(T0)

    t = time.perf_counter()
    surface_tex = ctx.get_current_texture()
    device.queue.submit([clear_pass(device, surface_tex.create_view()).finish()])
    ctx.present()
    first_frame_ms = ms(t)

    offscreen = device.create_texture(
        size=(fb[0], fb[1], 1),
        format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    device.queue.submit([clear_pass(device, offscreen.create_view()).finish()])
    px = device.queue.read_texture(
        {"texture": offscreen, "origin": (fb[0] // 2, fb[1] // 2, 0)},
        {"bytes_per_row": 4},
        (1, 1, 1),
    )
    pixel = tuple(bytes(px))

    print(f"backend={backend}")
    print(f"device={adapter.info['device']}  wgpu={wgpu.__version__}  glfw={glfw.__version__[0]}")
    print(f"window={POINTS[0]}x{POINTS[1]} points  framebuffer={fb[0]}x{fb[1]}  pixel_ratio={ratio}")
    print(f"surface_format={ctx.get_preferred_format(adapter)}")
    print(
        f"startup_ms={startup_ms:.1f}  (window {window_ms:.1f}, adapter {adapter_ms:.1f}, "
        f"device {device_ms:.1f}, surface {surface_ms:.1f}; includes imports)"
    )
    print(f"first_frame_ms={first_frame_ms:.1f}")
    print(f"load_average={load[0]:.2f} {load[1]:.2f} {load[2]:.2f}  (timings recorded, not conclusions)")
    print(f"clear={CLEAR}  readback_pixel={pixel}")
    glfw.destroy_window(window)
    glfw.terminate()
    ok = backend == "Metal" and pixel == CLEAR
    print("hello: OK" if ok else "hello: FAILED")
    sys.exit(0 if ok else 1)


main()
