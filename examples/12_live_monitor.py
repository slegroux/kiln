"""A live monitor for the Kiln Tap stream: every track of an Ableton Live Set at a glance.

The Kiln Tap devices on the Live tracks send OSC; ``kiln.live.Set`` parses it. This sketch draws
what the Set knows, nothing more, so a rehearsal or a show can be checked at a glance:

- the header: PLAYING or STOPPED, the tempo, the position as bar.beat (4/4, from the beats the
  devices send, carried on between them), the scene last launched (it lights up when it
  changes), the scene on its way with a countdown and a shrinking bar, and the health of the
  stream: meters a second, how many messages were ignored, how long since anything changed,
  with a red STALE when that is more than a second;
- one row for each track, in index order: its colour, a light that is bright while the track
  sends meters, its name and its level on the left; in the middle the last seconds as a
  graph (the level as a filled area, by its square root, hits as vertical ticks, notes as dots
  placed by pitch in the track's own pitch range, bigger and brighter the harder they hit,
  the spectral centroid as a thin line); on the right the 24 bands of the spectrum now;
- under the rows, on the same time axis, a lane with a segment for each scene (its number and
  name where it starts) and the bar numbers. The bar lines run faintly through every row.

The history is a ring of 2048 samples, 60 a second of the stream's own time, so memory stays
the same over a whole show, and a stream played back is drawn the same at any frame rate.

The health numbers come from what ``kiln.live.Set`` shows: it has no message counter, so
"meters/s" counts the tracks whose bands changed in a frame (62.5 a second per track at most),
and "last" is the time since any of them, the beat, the scene or the queue changed. A Set that
sends exact digital silence is shown as SILENT, amber, and not STALE. With ``--forward`` the
relay counts the datagrams, so the header shows an exact "datagrams/s", and "last" is the time
since the last one.

Only one program can listen on a UDP port, so the monitor and the visuals cannot both listen
on the Kiln Tap's port 7400. ``--forward`` lets them share it: the monitor listens on the port,
sends every datagram on, byte for byte, to each forward target, and reads the same datagrams
itself. Start the monitor first, then the visuals on the port it forwards to::

    uv run python examples/12_live_monitor.py --forward 7410
    uv run python visuals.py --port 7410   # your sketch: kiln.live.Set(7410)

``--forward`` takes a port, or HOST:PORT (the host is 127.0.0.1 by default), and can be given
more than once. The relay is a thread of its own: it does not wait for a frame, and it goes on
while the graphs are frozen. A datagram is sent on as it came, before anything reads it: no
parsing, no re-encoding. A target that is not listening is no trouble: a send that fails is
counted, and the header shows "fwd > 7410 · N sent". Without ``--forward`` the monitor listens
itself and nothing is relayed.

Keys    space freeze the graphs (a replay stops too)   + shorter window   - longer window
        esc quit

Run:    uv run python examples/12_live_monitor.py [--port 7400] [--window 8]
        uv run python examples/12_live_monitor.py --replay take.jsonl
        uv run python examples/12_live_monitor.py --replay take.jsonl --still out.png --at 30
"""

import argparse
import colorsys
import errno
import math
import socket
import sys
import threading
from collections import deque

import numpy as np

import kiln

W, H = 1600, 900
RATE = 60  # history samples a second of the stream's time
HIST = 2048  # samples kept, a little over 34 s
WINDOWS = (2, 4, 8, 15, 30)  # seconds the graph can show
DB_RANGE = 60.0  # the spectrum shows -60 dB to 0 dB, from empty to full
MAX_NOTES = 1024  # notes kept for each track (the pitch range is theirs)
STALE_S = 1.0  # no change for this long: STALE
FLASH_S = 1.5  # seconds a scene change stays lit
N_TRACKS = kiln.live.MAX_TRACK + 1

BACKGROUND = (12, 13, 17)
PANEL = (24, 26, 33)
ROW_A, ROW_B = (21, 23, 29), (26, 28, 36)
TEXT = (226, 228, 234)
DIM = (120, 124, 136)
GREEN, AMBER, RED = (90, 225, 130), (255, 190, 70), (235, 70, 70)
MARGIN = 12
HEAD_H = 62
LANE_H = 34
FOOT_H = 20
LABEL_W = 240
SPECTRUM_W = 200
MAX_ROW_H = 56


def unit_db(x):
    """0 to 1 for a linear amplitude: 0 at -60 dB and below, 1 at 0 dB."""
    return np.clip(1.0 + 20.0 * np.log10(np.maximum(x, 1e-6)) / DB_RANGE, 0.0, 1.0)


def unit_root(x):
    """0 to 1 for a linear amplitude, by its square root: a loud track does not fill its row."""
    return np.sqrt(np.clip(x, 0.0, 1.0))


def vivid(rgb) -> np.ndarray:
    """A track colour, 0 to 1, as 0 to 255 and bright enough to read on the dark background."""
    c = np.asarray(rgb, dtype=float) * 255.0
    peak = c.max()
    return np.full(3, 160.0) if peak < 1.0 else np.minimum(c * max(1.0, 170.0 / peak), 255.0)


def mix(a, b, t):
    """The colour ``a`` moved ``t`` of the way to ``b``."""
    return np.asarray(a, dtype=float) * (1.0 - t) + np.asarray(b, dtype=float) * t


def scene_color(index: int) -> tuple[float, float, float]:
    """One colour for a scene, spread round the hues so neighbours differ."""
    r, g, b = colorsys.hsv_to_rgb((index * 0.381966) % 1.0, 0.55, 0.85)
    return r * 255.0, g * 255.0, b * 255.0


class Relay:
    """Listens on a UDP port and sends each datagram, as it came, to every target.

    The targets are ``(ip, port)`` (``parse_target`` resolves a host name once, so nothing is
    looked up per datagram): the programs that share the stream. The monitor's own
    ``kiln.live.Set`` gets the datagrams too, on a private port (``start``). It runs in a
    thread of its own, so it does not depend on the frame rate. The listening socket is bound
    to 127.0.0.1, and a loopback socket cannot send to another computer, so the datagrams go out
    through a second, unbound one. A send that fails is counted in ``failed`` and the relay goes
    on: nothing a target does can stop it.

    Attributes:
        sent: Datagrams sent to the forward targets (one datagram sent to two counts twice).
        failed: Sends that raised.
        received: Datagrams that arrived.
    """

    def __init__(self, port: int, targets: list[tuple[str, int]], host: str = "127.0.0.1"):
        """Binds ``port`` on ``host``; ``start`` begins the relay.

        Raises:
            OSError: The port is in use or cannot be bound.
        """
        self.targets = targets
        self.sent = self.failed = self.received = 0
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            except OSError:  # the system keeps its own size
                pass
            self.socket.bind((host, port))
        except OSError:
            self.socket.close()
            raise
        self.socket.settimeout(0.1)
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # unbound: it can go anywhere
        self.port = self.socket.getsockname()[1]
        self.private: tuple[str, int] | None = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, name="kiln tap relay", daemon=True)

    def start(self, private_port: int) -> None:
        """Starts relaying, and sends each datagram to ``private_port`` here too."""
        self.private = ("127.0.0.1", private_port)
        self.thread.start()

    @property
    def alive(self) -> bool:
        """Whether the relay thread runs."""
        return self.thread.is_alive()

    def run(self) -> None:
        while not self.stopped.is_set():
            try:
                data, _ = self.socket.recvfrom(65535)
            except TimeoutError:
                continue
            except Exception:  # a persistent error must not spin the thread
                if self.stopped.wait(0.05):
                    return
                continue
            self.received += 1
            for target in self.targets:
                try:
                    self.out.sendto(data, target)
                    self.sent += 1
                except Exception:
                    self.failed += 1
            if self.private is not None:
                try:
                    self.out.sendto(data, self.private)
                except Exception:  # the monitor's own Set has closed: nothing to do
                    pass

    def close(self) -> None:
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join(1.0)
        self.socket.close()
        self.out.close()


class LiveMonitor(kiln.App):
    """Draws a ``kiln.live.Set``; ``still`` saves the picture at the last of ``frames``."""

    def __init__(
        self,
        live,
        window: float = 8.0,
        still: str | None = None,
        frames: int | None = None,
        fixed_dt: float | None = None,
        source: str = "",
        relay: Relay | None = None,
    ):
        super().__init__()
        self.relay = relay
        self.listen_port = relay.port if relay else live.port
        self.live, self.still, self.frames, self.fixed_dt = live, still, frames, fixed_dt
        self.source = source
        self.replaying = live.port is None
        self.window = min(WINDOWS, key=lambda s: abs(s - window))
        self.paused = False
        self.count = 0

    def setup(self):
        self.fonts: dict[float, kiln.Font] = {}
        # The history: one row for each track index, one column a sample, in a ring.
        self.level = np.zeros((N_TRACKS, HIST), dtype=np.float32)
        self.hit = np.zeros((N_TRACKS, HIST), dtype=np.float32)
        self.centroid = np.zeros((N_TRACKS, HIST), dtype=np.float32)
        self.scene_ring = np.full(HIST, -1, dtype=np.int32)
        self.bar_ring = np.zeros(HIST, dtype=np.int32)  # the bar number at the sample a bar began
        self.notes: dict[int, deque] = {}  # track -> (time in samples, pitch, velocity)
        self.pending_notes: list[tuple[int, int, float]] = []  # taken, not yet written
        self.names: dict[int, str] = {}  # the name each index had when its history began
        self.scene_names: dict[int, str] = {}
        self.k = 0  # samples written
        self.owed = 0.0  # samples the time given so far has earned and not yet written
        self.pending_hit = np.zeros(N_TRACKS)
        self.pending_bar = 0
        # The song position, from the beats the devices send, carried on between them.
        self.pos = 0.0
        self.sent_beat = None
        self.max_bar = -1
        # The stream's health, from what the Set shows.
        self.previous_bands = np.zeros((N_TRACKS, kiln.live.NBANDS))
        self.previous_state = None
        self.since_change = 0.0
        self.received = 0  # the relay's count at the last frame
        self.rate = 0.0
        self.rate_count = 0
        self.rate_time = 0.0
        self.silent = False
        self.flash = 0.0
        self.queue_total = 0.0
        kiln.clock.target_fps = 0 if self.fixed_dt is not None else 60  # a still is not paced

    def exit(self):
        self.live.close()
        if self.relay:
            self.relay.close()

    def key_pressed(self, key):
        i = WINDOWS.index(self.window)
        if key == ord(" "):
            self.paused = not self.paused
        elif key in (ord("+"), ord("=")):
            self.window = WINDOWS[max(i - 1, 0)]
        elif key in (ord("-"), ord("_")):
            self.window = WINDOWS[min(i + 1, len(WINDOWS) - 1)]

    def font(self, size: float) -> kiln.Font:
        if size not in self.fonts:
            self.fonts[size] = kiln.Font("Inter Medium", size)
        return self.fonts[size]

    # --- the stream -> the history -----------------------------------------------------

    def update(self):
        dt = self.fixed_dt if self.fixed_dt is not None else kiln.clock.dt
        if self.paused and self.replaying:
            return  # a replay stands still too
        live = self.live
        live.update(dt)
        self.watch(dt)
        self.carry_on(dt)
        if live.scene_changed:
            self.flash = 1.0
        else:
            self.flash = max(self.flash - dt / FLASH_S, 0.0)
        if live.queued_changed or (live.queued is not None and self.queue_total == 0.0):
            self.queue_total = live.queued_in
        if live.queued is None:
            self.queue_total = 0.0
        if live.scene is not None:
            self.scene_names[live.scene] = live.scene_name
        if not self.paused:
            self.record(dt)

    def watch(self, dt: float) -> None:
        """Counts what changed this frame: the health of the stream."""
        live = self.live
        changed = 0
        for track in live.tracks:
            bands = self.previous_bands[track.index]
            if not np.array_equal(track.bands, bands):
                changed += 1
                bands[:] = track.bands
            if track.notes:
                changed += 1
        datagrams = 0
        if self.relay:  # an exact count of the datagrams that came
            arrived = self.relay.received
            datagrams = arrived - self.received
            self.received = arrived
            changed += datagrams
        state = (live.beat, live.tempo, live.playing, live.scene, live.queued, live.ignored)
        if state != self.previous_state:
            self.previous_state = state
            changed += 1
        self.since_change = 0.0 if changed else self.since_change + dt
        # The rate is the relay's datagram count when there is one (exact), else the changes seen.
        self.rate_count += datagrams if self.relay else changed
        self.rate_time += dt
        if self.rate_time >= 0.5:
            self.rate = self.rate_count / self.rate_time
            self.rate_count, self.rate_time = 0, 0.0
        present = [t for t in live.tracks if t.present]
        self.silent = bool(present) and not any(t.level > 0.0 or t.bands.any() for t in present)

    def carry_on(self, dt: float) -> None:
        """The song position: each beat message sets it, the tempo carries it on between them."""
        live = self.live
        if live.beat != self.sent_beat:
            self.sent_beat = live.beat
            self.pos = live.beat
        elif live.playing:
            self.pos += dt * live.tempo / 60.0
        bar = math.floor(self.pos / 4.0)
        if bar > self.max_bar:
            self.pending_bar = bar + 1
        if bar > self.max_bar or bar < self.max_bar - 1:  # on, or a jump back of over a bar
            self.max_bar = bar

    def record(self, dt: float) -> None:
        """Writes this frame's samples: 60 a second of stream time, whatever the frame rate."""
        live = self.live
        tracks = live.tracks
        for track in tracks:
            old = self.names.setdefault(track.index, track.name)
            if old != track.name and old != f"track {track.index}":  # the first name is no change
                # Live gave this index to another track: the old one's past is not its.
                self.level[track.index] = self.hit[track.index] = self.centroid[track.index] = 0.0
                self.notes.pop(track.index, None)
                self.pending_notes = [n for n in self.pending_notes if n[0] != track.index]
            self.names[track.index] = track.name
            if track.hits:
                self.pending_hit[track.index] = max(self.pending_hit[track.index], max(track.hits))
            for note in track.notes:
                self.pending_notes.append((track.index, note.pitch, note.velocity))
        self.owed += dt * RATE
        whole = int(self.owed + 1e-6)
        n = min(whole, HIST)  # a long stall fills the ring, no more
        self.owed = max(self.owed - whole, 0.0)
        if n == 0:
            return
        at = (self.k + np.arange(n)) % HIST
        newest = self.k + n - 1  # hits, notes and bars all sit at the newest sample
        if tracks:
            rows = np.array([t.index for t in tracks])
            self.level[np.ix_(rows, at)] = np.array([t.level for t in tracks])[:, None]
            self.centroid[np.ix_(rows, at)] = np.array([t.centroid for t in tracks])[:, None]
            self.hit[np.ix_(rows, at)] = 0.0
            self.hit[rows, at[-1]] = self.pending_hit[rows]
        self.pending_hit[:] = 0.0
        for index, pitch, velocity in self.pending_notes:
            self.notes.setdefault(index, deque(maxlen=MAX_NOTES)).append((newest, pitch, velocity))
        self.pending_notes.clear()
        for queue in self.notes.values():  # nothing older than the ring is ever drawn
            while queue and queue[0][0] < newest - HIST:
                queue.popleft()
        self.scene_ring[at] = -1 if live.scene is None else live.scene
        self.bar_ring[at] = 0
        self.bar_ring[at[-1]] = self.pending_bar
        self.pending_bar = 0
        self.k += n

    # --- drawing ----------------------------------------------------------------------

    def draw(self):
        w, h = kiln.window.size
        kiln.background(*BACKGROUND)
        kiln.stroke(None)
        kiln.stroke(width=1.0)
        tracks = self.live.tracks
        self.header(w)
        if not tracks:
            self.waiting(w, h)
        else:
            self.rows(tracks, w, h)
        self.count += 1
        if self.still and self.count == self.frames:
            kiln.save_screen(self.still)

    def text(self, s, x, y, size, color, right=False, width=None) -> None:
        """Text with its baseline at y; right-aligned to x; cut with an ellipsis to ``width``."""
        font = self.font(size)
        s = str(s)
        if width is not None and font.text_width(s) > width:
            while s and font.text_width(s + "…") > width:
                s = s[:-1]
            s += "…"
        kiln.fill(*color)
        kiln.text(s, x - font.text_width(s) if right else x, y, font=font)

    def waiting(self, w, h) -> None:
        what = (
            f"replay of {self.source}"
            if self.replaying
            else f"the Kiln Tap on port {self.listen_port}"
        )
        self.text(f"waiting for {what} ...", w / 2 - 170, h / 2, 18, DIM)

    def header(self, w) -> None:
        live = self.live
        kiln.fill(*PANEL)
        kiln.rect(MARGIN, 8, w - 2 * MARGIN, HEAD_H - 8, radius=6)
        cap, big = 10.5, 19.0
        x = MARGIN + 16

        def field(caption, value, color, width) -> float:
            self.text(caption, x, 25, cap, DIM)
            self.text(value, x, 50, big, color, width=width - 12)
            return x + width

        # transport
        kiln.fill(*(GREEN if live.playing else DIM))
        if live.playing:
            kiln.triangle(x, 35, x, 47, x + 11, 41)
        else:
            kiln.rect(x, 35, 11, 12, radius=2)
        self.text("TRANSPORT", x, 25, cap, DIM)
        self.text(
            "PLAYING" if live.playing else "STOPPED",
            x + 20,
            50,
            big,
            GREEN if live.playing else DIM,
        )
        x += 150
        x = field("TEMPO", f"{live.tempo:.1f} bpm", TEXT, 130)
        bar, beat = int(self.pos // 4) + 1, int(self.pos % 4) + 1
        x = field("BAR.BEAT", f"{bar}.{beat}", TEXT, 100)

        # the scene; it lights up when it changes
        scene_w = min(440.0, max(w - 1300.0, 260.0))
        if live.scene is not None:
            r, g, b = scene_color(live.scene)
            if self.flash > 0.0:
                kiln.fill(r, g, b, 170 * self.flash)
                kiln.rect(x - 10, 12, scene_w - 6, HEAD_H - 16, radius=5)
            name = f"{live.scene} · {live.scene_name}" if live.scene_name else str(live.scene)
            kiln.fill(r, g, b)
            kiln.rect(x - 10, 14, 3, HEAD_H - 20)
        else:
            name = "none yet"
        x = field("SCENE", name, TEXT if live.scene is not None else DIM, scene_w)

        # the scene on its way
        queued_w = 210
        if live.queued is None:
            x = field("NEXT SCENE", "none", DIM, queued_w)
        else:
            kiln.fill(*AMBER)
            kiln.triangle(x, 38, x, 52, x + 10, 45)
            self.text("NEXT SCENE", x, 25, cap, DIM)
            label = (
                f"{live.queued} in {live.queued_in:.1f} s"
                if self.queue_total > 0
                else f"{live.queued} now"
            )
            self.text(label, x + 16, 50, big, AMBER, width=queued_w - 30)
            share = min(live.queued_in / self.queue_total, 1.0) if self.queue_total > 0 else 0.0
            kiln.fill(60, 52, 36)
            kiln.rect(x, 56, queued_w - 30, 3, radius=1.5)
            kiln.fill(*AMBER)
            kiln.rect(x, 56, (queued_w - 30) * share, 3, radius=1.5)
            x += queued_w

        # the stream's health, on the right
        right = w - MARGIN - 16
        health_w = 310
        left = right - health_w
        stale = self.since_change > STALE_S
        if stale:
            silent = self.silent
            ink = (20, 14, 8) if silent else (255, 255, 255)
            kiln.fill(*(AMBER if silent else RED))
            kiln.rect(left - 10, 12, health_w + 20, HEAD_H - 16, radius=5)
            self.text("SILENT" if silent else "STALE", left, 38, 17, ink)
            ago = f"{'digital silence' if silent else 'no data'} for {self.since_change:.1f} s"
            self.text(ago, left, 55, 12, ink)
            self.text(f"ignored {live.ignored}", right, 55, 12, ink, right=True)
            if self.relay:
                self.text(self.forwarding(), right, 33, 11, ink, right=True)
        else:
            self.text("STREAM", left, 25, cap, DIM)
            if self.relay:
                color = RED if not self.relay.alive else AMBER if self.relay.failed else DIM
                self.text(self.forwarding(), right, 22, 10.5, color, right=True)
            rate = f"{self.rate:.0f} datagrams/s" if self.relay else f"~{self.rate:.0f} meters/s"
            self.text(rate, left, 50, big, TEXT)
            self.text(
                f"ignored {live.ignored}",
                right,
                39 if self.relay else 33,
                12,
                DIM if live.ignored == 0 else AMBER,
                right=True,
            )
            self.text(f"last {self.since_change:.2f} s ago", right, 55, 12, DIM, right=True)

    def forwarding(self) -> str:
        """The relay's line for the header: where it sends, how many, how many failed."""
        relay = self.relay
        if not relay.alive:
            return "relay stopped"
        where = ", ".join(str(port) for _, port in relay.targets)
        failed = f" · {relay.failed} failed" if relay.failed else ""
        return f"fwd > {where} · {relay.sent} sent{failed}"

    def rows(self, tracks, w, h) -> None:
        n = len(tracks)
        top = HEAD_H + 8
        avail = h - top - LANE_H - FOOT_H - 12
        rh = min(avail / n, MAX_ROW_H)
        bottom = top + n * rh
        gx0 = MARGIN + LABEL_W + 8
        gx1 = w - MARGIN - SPECTRUM_W - 10
        sx0 = w - MARGIN - SPECTRUM_W
        gw = gx1 - gx0
        size = 13.0 if rh >= 30 else 11.0 if rh >= 21 else 9.5

        idx = np.array([t.index for t in tracks])
        present = np.array([t.present for t in tracks])
        colors = np.array([vivid(t.color) for t in tracks])  # (n, 3), 0-255
        ys = top + np.arange(n) * rh  # each row's top

        # the view: the last `window` seconds as `cols` columns, each the peak of its samples
        span = int(self.window * RATE)
        cols = max(min(int(gw / 2), span), 1)
        at = (self.k - span + np.arange(span)) % HIST
        edges = (np.arange(cols) * span) // cols
        colw = gw / cols
        xs = gx0 + np.arange(cols) * colw
        pps = gw / span  # points a sample

        # row backgrounds and the graph's "now" edge
        kiln.fill(*ROW_A)
        kiln.rect(MARGIN, top, w - 2 * MARGIN, n * rh)
        kiln.fill(*ROW_B)
        odd = np.arange(1, n, 2)
        if len(odd):
            kiln.rects(
                np.column_stack([np.full(len(odd), MARGIN), ys[odd]]),
                [[w - 2 * MARGIN, rh]],
                np.tile((*ROW_B, 255), (len(odd), 1)),
            )

        # bar lines, faint, through every row and the lane
        lane_y = bottom + 8
        bars = np.flatnonzero(self.bar_ring[at])
        bar_x = gx0 + (bars + 1) * pps
        if len(bars):
            kiln.stroke(width=1.0)
            kiln.lines(
                np.column_stack([bar_x, np.full(len(bars), top)]),
                np.column_stack([bar_x, np.full(len(bars), lane_y + LANE_H)]),
                np.tile((255, 255, 255, 26), (len(bars), 1)),
            )

        # the level: a filled area, opaque so the columns do not show seams
        level = np.maximum.reduceat(self.level[idx][:, at], edges, axis=1)
        heights = unit_root(level) * (rh - 3)
        bg = np.where((np.arange(n) % 2 == 1)[:, None], ROW_B, ROW_A)
        fill = mix(colors, bg, 0.45)
        shown = heights >= 0.5
        r_i, c_i = np.nonzero(shown)
        if len(r_i):
            hh = heights[r_i, c_i]
            kiln.rects(
                np.column_stack([xs[c_i], ys[r_i] + rh - 1.5 - hh]),
                np.column_stack([np.full(len(r_i), colw + 0.6), hh]),
                np.column_stack([fill[r_i], np.full(len(r_i), 255)]),
            )

        # the spectral centroid, a thin line where there is sound
        centroid = self.centroid[idx][:, at][:, (edges + span // cols // 2).clip(0, span - 1)]
        sounds = unit_db(level) > 0.1
        y_c = ys[:, None] + rh - 2 - centroid * (rh - 4)
        pair = sounds[:, :-1] & sounds[:, 1:]
        r_i, c_i = np.nonzero(pair)
        if len(r_i):
            kiln.stroke(width=1.0)
            kiln.lines(
                np.column_stack([xs[c_i] + colw / 2, y_c[r_i, c_i]]),
                np.column_stack([xs[c_i + 1] + colw / 2, y_c[r_i, c_i + 1]]),
                np.tile((255, 255, 255, 200), (len(r_i), 1)),
            )

        # the hits, vertical ticks
        hits = np.maximum.reduceat(self.hit[idx][:, at], edges, axis=1)
        r_i, c_i = np.nonzero(hits > 0.0)
        if len(r_i):
            kiln.stroke(width=1.5)
            strength = hits[r_i, c_i]
            kiln.lines(
                np.column_stack([xs[c_i] + colw / 2, ys[r_i] + 1]),
                np.column_stack([xs[c_i] + colw / 2, ys[r_i] + rh - 1]),
                np.column_stack(
                    [np.full((len(r_i), 3), 255.0), 70 + 185 * np.minimum(strength, 1.0)]
                ),
            )
        kiln.stroke(width=1.0)

        # the notes, dots placed by pitch in the track's own range
        dots, radii, dot_colors = [], [], []
        for r, track in enumerate(tracks):
            queue = self.notes.get(track.index)
            if not queue:
                continue
            notes = np.array(queue, dtype=float)
            x = np.minimum(gx1 + (notes[:, 0] - (self.k - 1)) * pps, gx1)
            low, high = notes[:, 1].min(), notes[:, 1].max()
            band = max(high - low, 4.0)
            low -= (band - (high - low)) / 2
            keep = x >= gx0
            vel = notes[keep, 2]
            y = ys[r] + rh - 3 - (notes[keep, 1] - low) / band * (rh - 6)
            dots.append(np.column_stack([x[keep], y]))
            radii.append(np.minimum(1.2 + 2.2 * vel, rh * 0.18 + 1.0))
            light = mix(colors[r], (255, 255, 255), 0.55)
            dot_colors.append(np.column_stack([np.tile(light, (len(vel), 1)), 110 + 145 * vel]))
        if dots:
            kiln.circles(np.vstack(dots), np.concatenate(radii), np.vstack(dot_colors))

        # the spectrum now: 24 bars a row
        bands = np.array([t.bands for t in tracks])
        bar_h = unit_db(bands) * (rh - 3)
        bw = SPECTRUM_W / kiln.live.NBANDS
        r_i, c_i = np.nonzero(bar_h >= 0.5)
        if len(r_i):
            hh = bar_h[r_i, c_i]
            tint = np.where(present[:, None], colors, mix(colors, (60, 60, 66), 0.7))
            kiln.rects(
                np.column_stack([sx0 + c_i * bw, ys[r_i] + rh - 1.5 - hh]),
                np.column_stack([np.full(len(r_i), bw - 1.2), hh]),
                np.column_stack([tint[r_i], np.full(len(r_i), 255)]),
            )

        # the "now" edge of the graph
        kiln.stroke(width=1.0)
        kiln.line(gx1, top, gx1, bottom)

        # the left of each row: swatch, light, name, level
        dim = np.where(present[:, None], colors, mix(colors, (60, 60, 66), 0.65))
        kiln.rects(
            np.column_stack([np.full(n, MARGIN), ys + 2]),
            [[6, rh - 4]],
            np.column_stack([dim, np.full(n, 255)]),
        )
        kiln.circles(
            np.column_stack([np.full(n, MARGIN + 18), ys + rh / 2]),
            min(4.5, rh * 0.22),
            np.array([(*GREEN, 255) if p else (58, 60, 68, 255) for p in present]),
        )
        for r, track in enumerate(tracks):
            base = ys[r] + rh / 2 + size * 0.36
            on = track.present
            self.text(
                track.name, MARGIN + 32, base, size, TEXT if on else DIM, width=LABEL_W - 32 - 54
            )
            self.text(
                f"{track.level:.2f}" if on else "--",
                MARGIN + LABEL_W - 4,
                base,
                size,
                TEXT if on else DIM,
                right=True,
            )

        self.lane(lane_y, gx0, gw, cols, edges, at, span, pps, bars, bar_x)
        action = "resume" if self.paused else "freeze"
        window = f"window {self.window} s   +/- change   space {action}"
        self.text(window, MARGIN, h - 6, 11, DIM)
        if self.paused:
            self.text("PAUSED", w - MARGIN, h - 6, 12, AMBER, right=True)
        elif self.replaying:
            self.text(
                f"replay {self.source}  ·  {self.k / RATE:.1f} s",
                w - MARGIN,
                h - 6,
                11,
                DIM,
                right=True,
            )
        else:
            self.text(
                f"listening on port {self.listen_port}", w - MARGIN, h - 6, 11, DIM, right=True
            )

    def lane(self, y, gx0, gw, cols, edges, at, span, pps, bars, bar_x) -> None:
        """The scenes and the bar numbers, on the graph's time axis."""
        strip = 20.0
        kiln.fill(*PANEL)
        kiln.rect(MARGIN, y, gx0 - MARGIN - 8, LANE_H, radius=4)
        self.text("SCENES", MARGIN + 8, y + 14, 10.5, DIM)
        self.text("BARS", MARGIN + 8, y + 29, 10.5, DIM)
        kiln.fill(*PANEL)
        kiln.rect(gx0, y, gw, LANE_H, radius=3)
        scenes = self.scene_ring[at][(edges + span // cols // 2).clip(0, span - 1)]
        cuts = np.flatnonzero(np.diff(scenes) != 0) + 1
        starts = np.concatenate([[0], cuts])
        stops = np.concatenate([cuts, [cols]])
        colw = gw / cols
        for a, b in zip(starts, stops, strict=True):
            scene = int(scenes[a])
            if scene < 0:
                continue
            x0, x1 = gx0 + a * colw, gx0 + b * colw
            r, g, bl = scene_color(scene)
            kiln.fill(r, g, bl, 150)
            kiln.rect(x0, y + 1, x1 - x0, strip - 1)
            kiln.fill(r, g, bl)
            kiln.rect(x0, y + 1, 2, strip - 1)
            name = self.scene_names.get(scene, "")
            label = f"{scene} · {name}" if name else str(scene)
            self.text(label, x0 + 5, y + 14, 11, (255, 255, 255), width=x1 - x0 - 8)
        for bx, number in zip(bar_x, self.bar_ring[at][bars], strict=True):
            if bx > gx0 + 4:
                self.text(int(number), bx + 3, y + 31, 10, DIM)


def parse_size(text: str) -> tuple[int, int]:
    w, _, h = text.lower().partition("x")
    try:
        size = int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--size takes WxH, not {text!r}") from None
    if min(size) < 400:
        raise argparse.ArgumentTypeError(f"--size is too small: {text!r}")
    return size


def parse_target(text: str) -> tuple[str, int]:
    """A ``--forward`` argument, PORT or HOST:PORT, as ``(ip, port)``; the host is resolved once."""
    host, _, port = text.rpartition(":")
    try:
        number = int(port)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--forward takes PORT or HOST:PORT, not {text!r}"
        ) from None
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"--forward: {number} is not a port")
    try:
        found = socket.getaddrinfo(host or "127.0.0.1", number, socket.AF_INET, socket.SOCK_DGRAM)
        return found[0][4][0], number
    except Exception:  # a name that does not resolve, or one that cannot even be encoded
        raise argparse.ArgumentTypeError(
            f"--forward: cannot find an IPv4 address for {host!r}"
        ) from None


def main() -> None:
    parser = argparse.ArgumentParser(description="A live monitor for the Kiln Tap stream")
    parser.add_argument("--port", type=int, default=7400, help="the UDP port the devices send to")
    parser.add_argument("--replay", metavar="PATH", help="play a recorded .jsonl stream instead")
    parser.add_argument(
        "--forward",
        type=parse_target,
        action="append",
        default=[],
        metavar="[HOST:]PORT",
        help="send every datagram on, byte for byte, to this target; HOST is an IPv4 address "
        "or a name, found once at start (repeat for several)",
    )
    parser.add_argument("--window", type=float, default=8.0, help="seconds of history shown")
    parser.add_argument("--size", type=parse_size, default=(W, H), help="the window, WxH")
    parser.add_argument("--still", metavar="PNG", help="render, save the picture, exit")
    parser.add_argument("--at", type=float, default=10.0, help="with --still: seconds of stream")
    parser.add_argument("--frames", type=int, help="render this many frames, then exit")
    args = parser.parse_args()
    if args.forward and args.replay:
        parser.error("--forward relays the live stream; it cannot go with --replay")
    if args.still and args.at <= 0:
        parser.error("--at is the seconds of stream a still is taken at, more than 0")
    args.forward = list(
        dict.fromkeys(args.forward)
    )  # a target twice would get every datagram twice
    for ip, port in args.forward:
        if port == args.port and (ip.startswith("127.") or ip == "0.0.0.0"):
            parser.error(
                f"--forward {ip}:{port} is the monitor's own port: the relay would feed itself"
            )

    relay = None
    try:
        if args.replay:
            live = kiln.live.Set.replay(args.replay)
        elif args.forward:
            relay = Relay(args.port, args.forward)  # binds the Kiln Tap's port
            live = kiln.live.Set(0)  # the monitor's own, on a free port the relay feeds
            relay.start(live.port)
        else:
            live = kiln.live.Set(args.port)
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            print(
                f"live monitor: UDP port {args.port} is busy: another program (your "
                "visuals, say) is already listening to the Kiln Tap. One listener per port: "
                "close it, or use --replay PATH.",
                file=sys.stderr,
            )
        else:
            print(f"live monitor: {error}", file=sys.stderr)
        sys.exit(1)

    frames = args.frames
    if args.still:
        frames = max(round(args.at * RATE), 1)  # a still steps the stream at 60 frames a second
    app = LiveMonitor(
        live,
        window=args.window,
        still=args.still,
        frames=frames,
        fixed_dt=1.0 / RATE if args.still else None,
        source=args.replay or "",
        relay=relay,
    )
    kiln.run(
        app,
        *args.size,
        title="Kiln Tap monitor",
        frames=frames,
        vsync=not args.still,
        exit_on_escape=True,
    )


if __name__ == "__main__":
    main()
