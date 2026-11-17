"""OSC over loopback: a sender and a receiver in one sketch, and circles that follow the values.

Each frame the sketch sends one message per circle, ``/circle <index> <x> <y> <radius>``, with
an `OscSender`: the circles orbit a centre that follows the mouse. An `OscReceiver` listening on
the same port reads them in `update`, one frame later, and the circles are drawn where the
messages say, not where the sketch computed them. Messages land before `update` in the order
they were sent, and the circle's `/hue` goes by a bundle, one packet for all eight.

The receiver takes any free port, so the example runs anywhere. To drive it from Ableton Live
(Max for Live), SuperCollider or Max, listen on a port you pick, such as
`kiln.OscReceiver(7400)`, and send `/circle` messages there.

Mouse   move it to move the orbits
Keys    esc quit

Run: uv run python examples/15_osc.py [--frames N]
"""

import math

from _common import run_example

import kiln

W, H = 800, 600
CIRCLES = 8


class OscExample(kiln.App):
    def setup(self):
        self.receiver = kiln.OscReceiver(0)  # a free port; kiln.OscReceiver(7400) for a fixed one
        self.sender = kiln.OscSender("127.0.0.1", self.receiver.port)
        self.circles = [(W / 2, H / 2, 10.0, 0.0)] * CIRCLES  # x, y, radius, hue: as received
        self.received = 0
        kiln.background(14, 14, 22)

    def update(self):
        # Last frame's messages are here already: the mailbox changes only before update.
        for message in self.receiver:
            if message.address == "/circle":
                index, x, y, radius = message.args
                _, _, _, hue = self.circles[index]
                self.circles[index] = (x, y, radius, hue)
            elif message.address == "/hue":
                index, hue = message.args
                x, y, radius, _ = self.circles[index]
                self.circles[index] = (x, y, radius, hue)
            self.received += 1
        # The sender: the values go out over UDP, and come back through the receiver.
        t = kiln.clock.time
        cx = kiln.mouse.x if kiln.mouse.x > 0 else W / 2
        cy = kiln.mouse.y if kiln.mouse.y > 0 else H / 2
        for i in range(CIRCLES):
            angle = t * (0.5 + 0.15 * i) + i * math.tau / CIRCLES
            reach = 60 + 18 * i
            self.sender.send_message(
                "/circle",
                i,
                cx + reach * math.cos(angle),
                cy + reach * math.sin(angle),
                8 + 6 * (1 + math.sin(t * 2 + i)),
            )
        hues = [kiln.OscMessage("/hue", i, (t * 20 + i * 45) % 360) for i in range(CIRCLES)]
        self.sender.send_bundle(kiln.OscBundle(*hues))

    def draw(self):
        kiln.background(14, 14, 22)
        for x, y, radius, hue in self.circles:
            kiln.fill(kiln.Color.from_hsb(hue, 160, 255, 220))
            kiln.circle(x, y, radius)
        kiln.fill(200, 200, 220)
        kiln.text(f"{self.received} messages over 127.0.0.1:{self.receiver.port}", 16, 16)


if __name__ == "__main__":
    run_example(OscExample(), W, H, "OSC loopback")
