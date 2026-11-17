"""kiln.osc: the codec against python-osc, the receiver's mailbox, the sender, and floods.

Everything runs over 127.0.0.1 UDP with ephemeral ports. A running sketch drains the
``call_soon`` queue at the start of its frames; the tests without a window drain it with
``kiln.testing.drain_calls()``. The one ``gpu`` test runs the real frame loop.
"""

import errno
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from conftest import raises_bad_type
from pythonosc.osc_bundle import OscBundle as RefBundle
from pythonosc.osc_bundle_builder import OscBundleBuilder
from pythonosc.osc_message import OscMessage as RefMessage
from pythonosc.osc_message_builder import OscMessageBuilder
from pythonosc.parsing import ntp

import kiln
import kiln.testing
from kiln import _state, osc
from kiln.osc import IMMEDIATELY, OscBundle, OscMessage, OscReceiver, OscSender


@pytest.fixture(autouse=True)
def _clean():
    yield
    osc._close_all()
    _state.inbox.clear()


def wait_until(condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.001)


def raw_socket_to(receiver):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.connect(("127.0.0.1", receiver.port))
    return sock


# --- the codec

LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789_-"
TEXT = LETTERS + " éüñ日本語🙂"


def random_float32(rng):
    return struct.unpack(">f", struct.pack(">f", rng.uniform(-1e6, 1e6)))[0]


def random_args(rng):
    """Random (value, osc type tag) pairs, floats exactly representable in 32 bits."""
    args = []
    for _ in range(rng.randint(0, 8)):
        kind = rng.choice("ifsb")
        if kind == "i":
            args.append((rng.randint(-(2**31), 2**31 - 1), "i"))
        elif kind == "f":
            args.append((random_float32(rng), "f"))
        elif kind == "s":
            args.append(("".join(rng.choice(TEXT) for _ in range(rng.randint(0, 19))), "s"))
        else:
            args.append((bytes(rng.randrange(256) for _ in range(rng.randint(1, 19))), "b"))
    return args


def random_address(rng):
    parts = ["".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 9)))]
    parts += ["".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 9)))] * rng.randint(0, 3)
    return "/" + "/".join(parts)


def random_message(rng):
    address, args = random_address(rng), random_args(rng)
    builder = OscMessageBuilder(address)
    for value, tag in args:
        builder.add_arg(value, tag)
    return OscMessage(address, *(v for v, _ in args)), builder.build()


def random_bundle(rng, depth=0):
    stamp = rng.choice([0, rng.uniform(1.0e9, 2.0e9)])  # python-osc's 0 is "immediately"
    timetag = int.from_bytes(ntp.system_time_to_ntp(stamp) if stamp else ntp.IMMEDIATELY, "big")
    elements, builder = [], OscBundleBuilder(stamp)
    for _ in range(rng.randint(0, 4)):
        if depth < 3 and rng.random() < 0.3:
            nested, ref = random_bundle(rng, depth + 1)
        else:
            nested, ref = random_message(rng)
        elements.append(nested)
        builder.add_content(ref)
    return OscBundle(*elements, timetag=timetag), builder.build()


def test_codec_messages_are_byte_identical_to_python_osc_and_round_trip():
    rng = random.Random(1)
    for _ in range(500):
        message, ref = random_message(rng)
        data = osc.encode(message)
        assert data == ref.dgram
        assert osc.decode(data) == message
        assert osc.decode(ref.dgram) == message
        assert len(data) % 4 == 0


def test_codec_bundles_are_byte_identical_to_python_osc_and_round_trip():
    rng = random.Random(2)
    for _ in range(500):
        bundle, ref = random_bundle(rng)
        data = osc.encode(bundle)
        assert data == ref.dgram
        assert osc.decode(data) == bundle
        assert osc.decode(ref.dgram) == bundle
        assert osc.encode(osc.decode(data)) == data


def test_python_osc_reads_what_we_encode():
    rng = random.Random(3)
    for _ in range(100):
        message, _ = random_message(rng)
        assert tuple(RefMessage(osc.encode(message)).params) == message.args
    bundle, _ = random_bundle(rng)
    assert RefBundle.dgram_is_bundle(osc.encode(bundle))


def test_codec_known_bytes():
    assert osc.encode(OscMessage("/a")) == b"/a\x00\x00,\x00\x00\x00"
    assert osc.encode(OscMessage("/ab", 1, 0.5, "x", b"\x01")) == (
        b"/ab\x00"
        b",ifsb\x00\x00\x00"
        b"\x00\x00\x00\x01"
        b"\x3f\x00\x00\x00"
        b"x\x00\x00\x00"
        b"\x00\x00\x00\x01\x01\x00\x00\x00"
    )
    # An empty blob: python-osc cannot build one, OSC allows it.
    assert osc.encode(OscMessage("/e", b"")) == b"/e\x00\x00,b\x00\x00\x00\x00\x00\x00"
    assert osc.decode(osc.encode(OscMessage("/e", b"", ""))) == OscMessage("/e", b"", "")
    assert osc.encode(OscBundle()) == b"#bundle\x00\x00\x00\x00\x00\x00\x00\x00\x01"
    assert IMMEDIATELY == 1


def test_codec_takes_numpy_numbers_and_byte_like_blobs():
    message = OscMessage("/n", np.int64(7), np.float32(0.25), bytearray(b"ab"), memoryview(b"c"))
    assert osc.decode(osc.encode(message)) == OscMessage("/n", 7, 0.25, b"ab", b"c")


@pytest.mark.parametrize(
    ("packet", "error", "match"),
    [
        (OscMessage("no_slash"), ValueError, "starting with '/'"),
        (OscMessage("/a", 2**31), ValueError, "32 bits"),
        (OscMessage("/a", -(2**31) - 1), ValueError, "32 bits"),
        (OscMessage("/a", 1e39), ValueError, "float"),
        (OscMessage("/a", "x\x00y"), ValueError, "NUL"),
        (OscMessage("/a", True), TypeError, "not True"),
        (OscBundle(timetag=-1), ValueError, "timetag"),
        (OscBundle(timetag=2**64), ValueError, "timetag"),
    ],
)
def test_encode_rejects_what_osc_cannot_say(packet, error, match):
    with pytest.raises(error, match=match):
        osc.encode(packet)


def test_bundles_nest_to_a_depth_and_no_further():
    packet = OscMessage("/a", 1)
    for _ in range(osc.MAX_DEPTH):
        packet = OscBundle(packet)
    assert osc.decode(osc.encode(packet)) == packet
    with pytest.raises(ValueError, match="nest at most"):
        osc.encode(OscBundle(packet))
    deep = b"/a\x00\x00,\x00\x00\x00"
    for _ in range(osc.MAX_DEPTH + 1):
        deep = b"#bundle\x00" + b"\x00" * 7 + b"\x01" + struct.pack(">i", len(deep)) + deep
    with pytest.raises(ValueError, match="nest at most"):
        osc.decode(deep)


def test_encode_rejects_an_argument_or_packet_of_another_type():
    for make in (lambda: OscMessage("/a", None), lambda: OscMessage("/a", [1]), lambda: "/a"):
        with raises_bad_type(TypeError, "an OSC (argument|packet) is"):
            osc.encode(make())


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"/a",  # not whole words
        b"/a\x00\x00",  # no type tags
        b"/a\x00\x00,i\x00\x00",  # the int is missing
        b"/a\x00\x00,i\x00\x00\x00\x00\x00\x01\x00\x00\x00\x02",  # bytes past the last argument
        b"/a\x00\x00,T\x00\x00",  # a type tag Kiln does not read
        b"/a\x00\x00ii\x00\x00",  # type tags without the comma
        b"a\x00\x00\x00,\x00\x00\x00",  # an address without '/'
        b"/a\x00\x00,s\x00\x00abcd",  # a string with no end
        b"/a\x00\x00,s\x00\x00\xff\xfe\x00\x00",  # not UTF-8
        b"/a\x00\x00,b\x00\x00\x00\x00\x00\x09ab\x00\x00",  # a blob longer than the message
        b"/a\x00\x00,b\x00\x00\xff\xff\xff\xff",  # a negative blob size
        b"#bundle\x00",  # no timetag
        b"#bundle\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x08/a",  # element too long
        b"#bundle\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00",  # an empty element
        b"#bundle\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00",  # ends inside a size
        b"hello world!",
    ],
)
def test_decode_rejects_malformed_packets_with_a_value_error(data):
    with pytest.raises(ValueError):
        osc.decode(data)


def test_decode_only_ever_fails_with_a_value_error_on_damaged_packets():
    rng = random.Random(4)
    packets = [osc.encode(random_message(rng)[0]) for _ in range(150)]
    packets += [osc.encode(random_bundle(rng)[0]) for _ in range(150)]
    for _ in range(6000):
        data = bytearray(rng.choice(packets))
        for _ in range(rng.randint(1, 4)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        if rng.random() < 0.3:
            del data[rng.randrange(len(data)) :]
        try:
            osc.decode(bytes(data))
        except ValueError:
            pass


def test_huge_type_tag_strings_leave_memory_bounded():
    """A packet of 65k ``i`` tags and no arguments must not pin memory in a decode cache."""
    import tracemalloc

    tags = "," + "i" * 65_000
    packet = b"/x\x00\x00" + osc._string(tags)
    assert len(packet) <= 65_507
    with pytest.raises(ValueError, match="do not fit"):
        osc.decode(packet)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for n in range(256):  # each a different tag string, as an attacker would send
            tags = "," + "i" * (60_000 + n) + "f"
            with pytest.raises(ValueError):
                osc.decode(b"/x\x00\x00" + osc._string(tags))
        grown = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert grown < 1_000_000, grown  # with a struct cache of 256 of these it was ~500 MB
    assert not hasattr(osc, "_formats")


# --- the receiver and the sender


def test_exports_resolve_through_kiln():
    assert kiln.OscReceiver is OscReceiver and kiln.OscSender is OscSender
    assert kiln.OscMessage is OscMessage and kiln.OscBundle is OscBundle
    assert kiln.osc is osc
    assert {"OscReceiver", "OscSender", "OscMessage", "OscBundle", "osc"} <= set(dir(kiln))


def test_import_kiln_does_not_load_osc_until_a_name_is_used():
    code = (
        "import sys, kiln\n"
        "assert 'kiln.osc' not in sys.modules\n"
        "assert 'OscReceiver' not in kiln.__all__ and 'OscReceiver' in dir(kiln)\n"
        "assert kiln.osc.MAILBOX > 0 and 'kiln.osc' in sys.modules\n"  # kiln.osc resolves alone
        "assert kiln.OscSender is kiln.osc.OscSender\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_a_thousand_messages_arrive_in_order_and_only_at_the_drain():
    rx = OscReceiver(0)
    tx = OscSender("127.0.0.1", rx.port)
    assert rx.port != 0 and rx.host == "127.0.0.1"
    for i in range(1000):
        tx.send_message("/n", i, i / 8)
    wait_until(lambda: rx.received == 1000)
    assert not rx.has_waiting_messages() and rx.get_next_message() is None  # decoded, not landed
    kiln.testing.drain_calls()
    assert rx.has_waiting_messages()
    got = list(rx)
    assert got == [OscMessage("/n", i, i / 8) for i in range(1000)]
    assert not rx.has_waiting_messages() and rx.dropped == 0 and rx.malformed == 0
    for i in range(3):  # a message sent after the drain waits for the next one
        tx.send_message("/late", i)
    wait_until(lambda: rx.received == 1003)
    assert list(rx) == []
    kiln.testing.drain_calls()
    assert [m.args[0] for m in rx] == [0, 1, 2]


def test_get_next_message_takes_the_oldest_and_none_when_empty():
    with OscReceiver(0) as rx, OscSender("127.0.0.1", rx.port) as tx:
        tx.send_message("/a", 1)
        tx.send_message("/b", "two")
        wait_until(lambda: rx.received == 2)
        kiln.testing.drain_calls()
        assert rx.get_next_message() == OscMessage("/a", 1)
        assert rx.get_next_message() == OscMessage("/b", "two")
        assert rx.get_next_message() is None


def test_a_bundle_arrives_as_its_messages_in_order():
    with OscReceiver(0) as rx, OscSender("127.0.0.1", rx.port) as tx:
        inner = OscBundle(OscMessage("/c", 3), OscMessage("/d", b"\x00\x01"))
        bundle = OscBundle(OscMessage("/a", 1), inner, OscMessage("/e", 0.5), timetag=2**40)
        tx.send_bundle(bundle)
        tx.send_message("/f")
        wait_until(lambda: rx.received == 5)
        kiln.testing.drain_calls()
        assert [(m.address, m.args) for m in rx] == [
            ("/a", (1,)),
            ("/c", (3,)),
            ("/d", (b"\x00\x01",)),
            ("/e", (0.5,)),
            ("/f", ()),
        ]


def test_the_sender_checks_what_it_sends():
    with OscSender("127.0.0.1", 9) as tx:
        with pytest.raises(ValueError, match="at most 65507"):
            tx.send_message("/big", b"x" * 70000)
        with raises_bad_type(TypeError, "OscBundle"):
            tx.send_bundle(OscMessage("/a"))
        with raises_bad_type(TypeError, "an OSC argument"):
            tx.send_message("/a", object())
        with pytest.raises(TypeError, match="not True"):
            tx.send_message("/a", True)
    with pytest.raises(RuntimeError, match="closed"):
        tx.send_message("/a")
    tx.close()  # twice is fine


def test_malformed_packets_are_dropped_and_counted_and_the_thread_goes_on():
    bad = [
        b"",
        b"x",
        b"hello world!",
        b"/a\x00\x00,T\x00\x00",
        b"/a\x00\x00,i\x00\x00",
        b"#bundle\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x08/a",
        b"/a\x00\x00,s\x00\x00\xff\xfe\x00\x00",
    ]
    deep = b"/a\x00\x00,\x00\x00\x00"
    for _ in range(300):  # nested far deeper than allowed, within a UDP packet on macOS (9216)
        deep = b"#bundle\x00" + b"\x00" * 7 + b"\x01" + struct.pack(">i", len(deep)) + deep
    bad.append(deep)
    with OscReceiver(0) as rx:
        sock = raw_socket_to(rx)
        for n, data in enumerate(bad):
            sock.send(data)
            sock.send(osc.encode(OscMessage("/ok", n)))
        wait_until(lambda: rx.received == len(bad) and rx.malformed == len(bad))
        kiln.testing.drain_calls()
        assert [m.args[0] for m in rx] == list(range(len(bad)))
        assert rx.malformed == len(bad) and rx._thread.is_alive()
        sock.close()


def test_a_flood_lands_a_bounded_number_per_frame_and_counts_what_it_drops():
    flood = 10_000
    rx = OscReceiver(0)
    tx = OscSender("127.0.0.1", rx.port)
    start = time.perf_counter()
    for batch in range(10):  # 10,000 in half a second, with no frame in between
        for i in range(batch * 1000, (batch + 1) * 1000):
            tx.send_message("/flood", i)
        time.sleep(max(0.0, start + (batch + 1) * 0.05 - time.perf_counter()))
    wait_until(lambda: rx.received == flood)
    assert rx.dropped == flood - osc.MAILBOX  # the thread kept the newest MAILBOX of them
    landed, drains = 0, []
    for _ in range(osc.MAILBOX // osc.DRAIN + 2):
        before = len(rx._mailbox)
        t = time.perf_counter()
        kiln.testing.drain_calls()
        drains.append(time.perf_counter() - t)
        assert len(rx._mailbox) - before <= osc.DRAIN  # the cap holds on every frame
        landed += len(rx._mailbox) - before
    assert landed == osc.MAILBOX and max(drains) < 0.05, drains
    got = [m.args[0] for m in rx]
    assert got == list(range(flood - osc.MAILBOX, flood))  # the newest, in order
    assert rx.dropped == flood - osc.MAILBOX and rx.malformed == 0


def test_a_mailbox_nobody_reads_drops_its_oldest_and_counts_them(monkeypatch):
    monkeypatch.setattr(osc, "MAILBOX", 8)
    monkeypatch.setattr(osc, "DRAIN", 4)
    with OscReceiver(0) as rx, OscSender("127.0.0.1", rx.port) as tx:
        for i in range(20):
            tx.send_message("/n", i)
        wait_until(lambda: rx.received == 20)
        assert rx.dropped == 12  # the thread's queue holds the newest 8
        kiln.testing.drain_calls()
        assert len(rx._mailbox) == 4  # DRAIN a frame
        kiln.testing.drain_calls()
        assert len(rx._mailbox) == 8
        for i in range(20, 26):  # six more, with eight unread: the six oldest go
            tx.send_message("/n", i)
        wait_until(lambda: rx.received == 26)
        kiln.testing.drain_calls()
        kiln.testing.drain_calls()
        assert rx.dropped == 12 + 6
        assert [m.args[0] for m in rx] == [18, 19, 20, 21, 22, 23, 24, 25]


def test_two_receivers_keep_their_messages_apart_and_a_port_can_be_taken_again():
    a, b = OscReceiver(0), OscReceiver(0)
    assert a.port != b.port
    tx_a, tx_b = OscSender("127.0.0.1", a.port), OscSender("127.0.0.1", b.port)
    for i in range(5):
        tx_a.send_message("/a", i)
        tx_b.send_message("/b", i)
    wait_until(lambda: a.received == 5 and b.received == 5)
    kiln.testing.drain_calls()
    assert [m.address for m in a] == ["/a"] * 5 and [m.address for m in b] == ["/b"] * 5

    with pytest.raises(OSError, match=f"cannot listen for OSC on 127.0.0.1:{a.port}"):
        OscReceiver(a.port)
    port = a.port
    a.close()
    a.close()  # twice is fine
    assert a.closed and not a._thread.is_alive()
    again = OscReceiver(port)
    assert again.port == port and repr(again) == f"OscReceiver({port}, '127.0.0.1')"
    tx_a.send_message("/again", 1)
    wait_until(lambda: again.received == 1)
    kiln.testing.drain_calls()
    assert list(again) == [OscMessage("/again", 1)]
    assert list(a) == []  # a closed receiver holds nothing


def test_close_drops_what_waited_and_a_closed_receiver_takes_nothing_more():
    rx = OscReceiver(0)
    tx = OscSender("127.0.0.1", rx.port)
    tx.send_message("/a", 1)
    wait_until(lambda: rx.received == 1)
    kiln.testing.drain_calls()
    assert rx.has_waiting_messages()
    rx.close()
    assert not rx.has_waiting_messages()
    assert rx.dropped == 1  # the message nobody read is counted
    tx.send_message("/b", 2)  # nobody listens: lost without an error
    kiln.testing.drain_calls()
    assert rx.get_next_message() is None and rx.received == 1


def test_closed_host_and_port_are_read_only():
    with OscReceiver(0) as rx, OscSender("127.0.0.1", rx.port) as tx:
        for target, name in (
            (rx, "closed"),
            (rx, "host"),
            (tx, "closed"),
            (tx, "host"),
            (tx, "port"),
        ):
            with pytest.raises(AttributeError):
                setattr(target, name, 1)
        assert not rx.closed and not tx.closed
    assert rx.closed and tx.closed


def test_a_bind_that_raises_anything_frees_its_socket():
    def open_fds():
        return len(os.listdir("/dev/fd"))

    held = []  # the raised errors keep their frames, and so any socket a failed bind left, alive
    for _ in range(2):  # the first lookup of a host can open a descriptor the resolver keeps
        with pytest.raises(OSError):
            OscReceiver(0, host="256.1.1.1")
    before = open_fds()
    for _ in range(20):
        with pytest.raises((OverflowError, OSError)) as over:
            OscReceiver(70_000)  # not a port: bind raises OverflowError, not OSError
        with pytest.raises(OSError, match="cannot listen for OSC on 256.1.1.1") as bad:
            OscReceiver(0, host="256.1.1.1")
        held += [over.value, bad.value]
    assert open_fds() <= before + 2  # a leak would add 40


def test_the_receiver_thread_goes_on_after_a_network_error(monkeypatch):
    real = socket.socket.recv_into
    failures = []

    def flaky(self, *args, **kwargs):
        if len(failures) < 2:
            failures.append(1)
            raise OSError(errno.ENETDOWN, "network is down")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "recv_into", flaky)
    with OscReceiver(0) as rx, OscSender("127.0.0.1", rx.port) as tx:
        wait_until(lambda: len(failures) == 2)
        tx.send_message("/after", 1)
        wait_until(lambda: rx.received == 1)
        assert rx._thread.is_alive()


def test_the_end_of_a_run_closes_many_receivers_without_waiting_for_each():
    receivers = [OscReceiver(0) for _ in range(30)]
    start = time.perf_counter()
    _state.run_reset_hooks()
    elapsed = time.perf_counter() - start
    assert all(r.closed and not r._thread.is_alive() for r in receivers)
    assert elapsed < 0.3, elapsed  # joined one after another it takes 30 x ~20 ms


def test_the_end_of_a_run_closes_receivers_and_senders():
    rx, tx = OscReceiver(0), OscSender("127.0.0.1", 9)
    _state.run_reset_hooks()
    assert rx.closed and tx.closed and not rx._thread.is_alive()


@pytest.mark.gpu
def test_messages_land_at_the_start_of_the_frame_before_update_and_not_during_it():
    log = []
    rx = OscReceiver(0)
    port = rx.port
    stop = threading.Event()

    def send():
        tx = OscSender("127.0.0.1", port)
        i = 0
        while not stop.is_set():
            try:
                tx.send_message("/n", i)
            except RuntimeError:  # the sketch's end closed the sender with the receiver
                return
            i += 1
            time.sleep(0.0005)
        tx.close()

    class Sketch(kiln.App):
        def update(self):
            log.append(("update", [m.args[0] for m in rx]))
            time.sleep(0.004)  # messages keep arriving on the thread while the frame runs

        def draw(self):
            log.append(("draw", len(rx._mailbox)))  # still empty: nothing landed since update

    sender = threading.Thread(target=send)
    sender.start()
    try:
        kiln.testing.render_frames(Sketch(), frames=40, size=(32, 32))
    finally:
        stop.set()
        sender.join()
    assert rx.closed  # closed when the sketch ended
    assert [kind for kind, _ in log] == ["update", "draw"] * 40
    assert all(value == 0 for kind, value in log if kind == "draw")
    received = [i for kind, value in log if kind == "update" for i in value]
    assert received and received == sorted(received) and len(set(received)) == len(received)
    OscReceiver(port).close()  # the port is free again


def test_sustained_ableton_rate_load_costs_the_frame_almost_nothing():
    """16 tracks x 60 Hz of /kiln/meter (int, float, 8 floats), drained every 1/60 s."""
    seconds, tracks = 1, 16
    total = seconds * 60 * tracks
    rx = OscReceiver(0)
    port = rx.port
    values = [0.1 * k for k in range(8)]

    def send():
        tx = OscSender("127.0.0.1", port)
        start = time.perf_counter()
        for tick in range(seconds * 60):
            for track in range(tracks):
                tx.send_message("/kiln/meter", track, tick / 100, *values)
            time.sleep(max(0.0, start + (tick + 1) / 60 - time.perf_counter()))
        tx.close()

    sender = threading.Thread(target=send)
    sender.start()
    drains, seen = [], {t: [] for t in range(tracks)}
    while sender.is_alive():
        time.sleep(1 / 60)
        t = time.perf_counter()
        kiln.testing.drain_calls()
        drains.append(time.perf_counter() - t)
        for message in rx:
            seen[message.args[0]].append(message.args[1])
    sender.join()
    wait_until(lambda: rx.received == total)
    kiln.testing.drain_calls()
    for message in rx:
        seen[message.args[0]].append(message.args[1])
    assert rx.dropped == 0 and rx.malformed == 0
    assert all(len(v) == seconds * 60 and v == sorted(v) for v in seen.values())
    assert max(drains) < 0.02, max(drains)
