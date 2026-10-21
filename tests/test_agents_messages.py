"""``agents.Messages`` and ``Inbox``: discrete, addressed events with a sender id."""

import threading
import warnings

import numpy as np
import pytest
from conftest import raises_bad_type

import kiln
from kiln import _state, agents
from kiln.agents import senses
from kiln.testing import pinned_clock, render_frames

pytestmark = pytest.mark.filterwarnings("ignore:a message radius")  # the World sends past it

TOPICS = ("call", "alarm")
SENSED = 25.0


def make(n=6, **kwargs):
    pop = agents.Population(n, pos=np.arange(n * 2, dtype=float).reshape(n, 2) * 1.5)
    return pop, agents.Messages(pop, topics=TOPICS, **kwargs)


# --- a world to test against a reference


class World:
    """Agents that drift, die and are born, sending to each other every step."""

    def __init__(self, seed=5, n=60):
        self.rng = np.random.default_rng(seed)
        self.pop = agents.Population(n, pos=self.rng.uniform(0, 100, (n, 2)))
        self.msgs = agents.Messages(
            self.pop, topics=TOPICS, payload={"pitch": float, "word": object}
        )
        self.sent = []  # what was queued since the last deliver, for the reference
        self.tick = 0

    def send(self):
        pop, rng = self.pop, self.rng
        for topic in TOPICS:
            who = np.flatnonzero(rng.random(len(pop)) < 0.08)
            if not len(who):
                continue
            pitch = rng.uniform(100, 900, len(who))
            words = [f"w{self.tick}-{pop.id[i]}" for i in who]
            if rng.random() < 0.7:
                radius = float(rng.choice([10.0, SENSED, 40.0]))  # within, at and past the sensed
                self.msgs.send(who, topic, radius=radius, pitch=pitch, word=words)
                to = None
            else:  # to ids, some of which have died
                to = rng.integers(0, pop.id.max() + 1, len(who))
                radius = None
                self.msgs.send(who, topic, to=to, pitch=pitch, word=words)
            for k, i in enumerate(who):
                self.sent.append(
                    (topic, int(pop.id[i]), radius, None if to is None else int(to[k]))
                    + (float(pitch[k]), words[k], pop.pos[i].copy())
                )

    def advance(self):
        """Moves, kills and spawns, then senses and delivers: the start of a step."""
        pop, rng = self.pop, self.rng
        pop.pos += rng.normal(0, 2.0, pop.pos.shape)
        if self.tick % 5 == 4:
            pop.kill(rng.random(len(pop)) < 0.05)
            pop.spawn(int(rng.integers(0, 4)), pos=rng.uniform(0, 100, (1, 2)))
        pop.sense(SENSED)
        self.msgs.deliver()
        self.tick += 1

    def reference(self):
        """The inboxes by brute force, from what was sent and where the agents are now."""
        pop = self.pop
        where = {int(i): pop.pos[k] for k, i in enumerate(pop.id)}
        rows = {t: [] for t in TOPICS}
        for topic, sender, radius, to, pitch, word, stood in self.sent:
            origin = where.get(sender, stood)  # a dead sender is measured from where it stood
            if radius is not None:
                for rid, at in where.items():
                    d = float(np.linalg.norm(origin - at))
                    if rid != sender and d < radius:
                        rows[topic].append((rid, sender, d, pitch, word))
            elif to in where:
                d = float(np.linalg.norm(origin - where[to]))
                rows[topic].append((to, sender, d, pitch, word))
        return {t: sorted(r, key=lambda row: row[:2]) for t, r in rows.items()}

    def found(self):
        out = {}
        for topic in TOPICS:
            box = self.msgs.inbox(topic)
            out[topic] = list(
                zip(
                    self.pop.id[box.recipient].tolist(),
                    box.sender_id.tolist(),
                    box.distance.tolist(),
                    box.pitch.tolist(),
                    box.word.tolist(),
                    strict=True,
                )
            )
        return out


def test_inboxes_match_a_brute_force_reference_on_200_seeded_ticks():
    world = World()
    received = 0
    for _ in range(200):
        world.advance()
        expected, found = world.reference(), world.found()
        for topic in TOPICS:
            assert len(found[topic]) == len(expected[topic]), (world.tick, topic)
            for got, want in zip(found[topic], expected[topic], strict=True):
                assert got[:2] == want[:2] and got[4] == want[4]
                np.testing.assert_allclose(got[2:4], want[2:4], rtol=1e-9)
            counts = np.bincount(
                world.pop.index_of([row[0] for row in expected[topic]]),
                minlength=len(world.pop),
            )
            np.testing.assert_array_equal(world.msgs.count(topic), counts)
            received += len(found[topic])
        world.sent = []
        world.send()
    assert received > 500  # and they did talk
    assert world.pop.id.max() >= len(world.pop)  # agents died and were born on the way


def test_deliver_reuses_the_sensed_pairs_within_the_sensed_radius(monkeypatch):
    pop, msgs = make(30)
    pop.pos[:] = np.random.default_rng(0).uniform(0, 30, pop.pos.shape)
    pop.sense(20.0)
    searches = []
    real = senses.grid.pairs
    monkeypatch.setattr(senses.grid, "pairs", lambda *a: searches.append(a) or real(*a))
    msgs.send(np.arange(5), "call", radius=20.0)
    msgs.send(np.arange(5, 9), "call", radius=12.0)
    msgs.deliver()
    assert searches == []  # both within what pop.sense(20) found
    msgs.send(np.arange(3), "alarm", radius=30.0)
    msgs.deliver()
    assert len(searches) == 1  # past it: one search, for the new radius


# --- the step delay and the ids


def test_a_message_arrives_one_step_later_and_stays_one_step():
    pop, msgs = make()
    msgs.send([0], "call", radius=9.0)  # the agents are 3 sqrt(2) = 4.24 apart in a row
    assert msgs.count("call").sum() == 0 and len(msgs.inbox("call")) == 0  # queued, not here
    msgs.deliver()
    assert msgs.count("call").tolist() == [0, 1, 1, 0, 0, 0]
    inbox = msgs.inbox("call")
    assert inbox.recipient.tolist() == [1, 2] and inbox.sender_id.tolist() == [0, 0]
    np.testing.assert_allclose(inbox.distance, [3 * 2**0.5, 6 * 2**0.5])
    assert msgs.count("call").tolist() == [0, 1, 1, 0, 0, 0]  # reading does not consume
    msgs.deliver()  # the next step brings nothing new
    assert msgs.count("call").sum() == 0 and len(msgs.inbox("call")) == 0


def test_ids_stay_right_when_agents_die_between_send_and_read():
    pop, msgs = make()
    msgs.send([4], "alarm", radius=50.0)
    msgs.send([0], "call", to=3)
    pop.kill([1])  # before deliver: indices shift, ids do not
    msgs.deliver()
    box = msgs.inbox("alarm")
    assert pop.id[box.recipient].tolist() == [0, 2, 3, 5] and box.sender_id.tolist() == [4] * 4
    assert pop.id[msgs.inbox("call").recipient].tolist() == [3]
    pop.kill([0])  # after deliver: its inbox row goes, the others keep their agents
    box = msgs.inbox("alarm")
    assert pop.id[box.recipient].tolist() == [2, 3, 5]
    assert msgs.count("alarm").tolist() == [1, 1, 0, 1]  # agents 2, 3, 4 (the sender) and 5


def test_a_sender_that_dies_before_deliver_still_delivers_and_a_newborn_hears_nothing():
    pop, msgs = make()
    msgs.send([2], "alarm", radius=50.0)
    msgs.send([3], "call", to=1)
    pop.kill([2, 3])  # killed in the same step
    msgs.deliver()
    box = msgs.inbox("alarm")  # the death cry reaches the four who are left
    assert box.recipient.tolist() == [0, 1, 2, 3] and box.sender_id.tolist() == [2] * 4
    assert pop.id[box.recipient].tolist() == [0, 1, 4, 5]
    assert msgs.count("call").tolist() == [0, 1, 0, 0]
    pop.spawn(2)
    assert msgs.count("call").tolist() == [0, 1, 0, 0, 0, 0]  # sized to the population now


def test_a_killed_sender_is_heard_at_the_distance_it_stood_at_send():
    pop = agents.Population(3, pos=np.array([[0.0, 0], [5, 0], [100, 0]]))
    msgs = agents.Messages(pop, topics=("call",), payload={"pitch": float})
    pop.sense(10.0)
    msgs.send([0], "call", radius=10.0, pitch=440.0)
    msgs.send([2], "call", to=1, pitch=1.0)
    pop.pos[0] = (500.0, 0.0)  # moves, then is eaten in the same step
    pop.kill([0, 2])
    pop.sense(10.0)
    msgs.deliver()
    box = msgs.inbox("call")
    assert box.recipient.tolist() == [0, 0] and box.sender_id.tolist() == [0, 2]
    np.testing.assert_allclose(box.distance, [5.0, 95.0])
    assert box.pitch.tolist() == [440.0, 1.0]


def test_the_inbox_is_ordered_by_recipient_then_sender():
    pop, msgs = make()
    msgs.send([5, 0], "call", radius=100.0)
    msgs.deliver()
    box = msgs.inbox("call")
    keys = list(zip(box.recipient.tolist(), box.sender_id.tolist(), strict=True))
    assert keys == sorted(keys) and len(keys) == 10


# --- sending to ids


def test_sending_to_ids_takes_one_id_or_one_per_sender():
    pop, msgs = make()
    msgs.send([0, 1, 2], "call", to=5)
    msgs.send([3, 4], "alarm", to=[0, 1])
    msgs.deliver()
    box = msgs.inbox("call")
    assert box.recipient.tolist() == [5, 5, 5] and box.sender_id.tolist() == [0, 1, 2]
    box = msgs.inbox("alarm")
    assert box.recipient.tolist() == [0, 1] and box.sender_id.tolist() == [3, 4]
    d = np.linalg.norm(pop.pos[3] - pop.pos[0])
    np.testing.assert_allclose(box.distance[0], d)


def test_a_message_to_a_dead_id_is_dropped_and_one_to_oneself_has_distance_zero():
    pop, msgs = make()
    pop.kill([5])
    msgs.send([0], "call", to=5)
    msgs.send([1], "call", to=1)
    msgs.deliver()
    box = msgs.inbox("call")
    assert box.recipient.tolist() == [1] and box.distance.tolist() == [0.0]


# --- payload


def test_payload_columns_may_be_text_and_arrive_with_their_message():
    pop, msgs = make(payload={"pitch": float, "text": str, "n": np.int32})
    msgs.send([0, 3], "call", to=[1, 2], pitch=[1.5, 2.5], text=["hello", {"a": 1}], n=7)
    msgs.send([1], "call", to=0, pitch=3, text="x" * 3, n=np.array([2]))
    msgs.deliver()
    box = msgs.inbox("call")
    assert box.columns == ("pitch", "text", "n")
    assert box.recipient.tolist() == [0, 1, 2]
    assert box.pitch.tolist() == [3.0, 1.5, 2.5] and box.pitch.dtype == np.float64
    assert box.text.dtype == object and box.text.tolist() == ["xxx", "hello", {"a": 1}]
    assert box.n.tolist() == [2, 7, 7] and box.n.dtype == np.int32
    assert msgs.payload == {
        "pitch": np.dtype(float),
        "text": np.dtype(object),
        "n": np.dtype(np.int32),
    }


def test_a_message_with_no_payload_has_just_the_three_columns():
    pop, msgs = make()
    msgs.send([0], "call", radius=10.0)
    msgs.deliver()
    box = msgs.inbox("call")
    assert box.columns == () and len(box) == 2 and "Inbox of 2" in repr(box)


def test_only_a_list_or_a_1d_array_of_length_k_is_per_sender():
    pop, msgs = make(payload={"where": object, "pitch": float})
    point = (3.0, 4.0)
    msgs.send([0, 1], "call", to=5, where=point, pitch=1.0)  # a tuple: one value for both
    msgs.send([2, 3, 4], "alarm", to=5, where=point, pitch=[1.0, 2.0, 3.0])  # also for k = 3
    msgs.send([0, 1], "alarm", to=4, where=[point, "b"], pitch=np.array([4.0, 5.0]))
    msgs.send([2, 3], "alarm", to=4, where=np.array(["x", "y"], object), pitch=0.0)
    msgs.send([0, 1], "alarm", to=3, where=[1, 2, 3], pitch=0.0)  # a list of another length
    msgs.deliver()
    assert msgs.inbox("call").where.tolist() == [point, point]
    box = msgs.inbox("alarm")
    got = {
        (int(sender), int(r)): w
        for sender, r, w in zip(box.sender_id, box.recipient, box.where, strict=True)
    }
    assert got[(0, 3)] == [1, 2, 3] and got[(1, 3)] == [1, 2, 3]
    assert got[(2, 5)] == point and got[(3, 5)] == point and got[(4, 5)] == point
    assert got[(0, 4)] == point and got[(1, 4)] == "b"
    assert got[(2, 4)] == "x" and got[(3, 4)] == "y"
    with pytest.raises(ValueError, match="tuple"):
        msgs.send([0, 1], "call", to=5, where="a", pitch=(1.0, 2.0))


def test_a_message_radius_past_the_sensed_one_warns_once_per_instance():
    pop, msgs = make()
    other = agents.Messages(pop, topics=TOPICS)
    pop.sense(5.0)
    msgs.send([0], "call", radius=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        msgs.deliver()  # within the sensed radius: quiet
    msgs.send([0], "call", radius=9.0)
    with pytest.warns(UserWarning, match="sense at the largest message radius"):
        msgs.deliver()
    msgs.send([0], "call", radius=9.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        msgs.deliver()  # once per instance
    other.send([0], "call", radius=9.0)
    with pytest.warns(UserWarning, match="sense at the largest message radius"):
        other.deliver()  # another instance warns on its own


# --- errors


@pytest.mark.kiln_messages
def test_bad_sends_name_the_problem():
    pop, msgs = make(payload={"pitch": float})
    with pytest.raises(ValueError, match="not a topic"):
        msgs.send([0], "shout", radius=1.0, pitch=1.0)
    with pytest.raises(ValueError, match="exactly one of radius and to"):
        msgs.send([0], "call", pitch=1.0)
    with pytest.raises(ValueError, match="exactly one of radius and to"):
        msgs.send([0], "call", radius=1.0, to=1, pitch=1.0)
    with pytest.raises(ValueError, match="radius must be above 0"):
        msgs.send([0], "call", radius=0.0, pitch=1.0)
    with pytest.raises(ValueError, match="payload column"):
        msgs.send([0], "call", radius=1.0)
    with pytest.raises(ValueError, match="payload column"):
        msgs.send([0], "call", radius=1.0, pitch=1.0, extra=2)
    with pytest.raises(ValueError, match="cannot hold"):
        msgs.send([0], "call", radius=1.0, pitch="loud")
    with pytest.raises(ValueError, match="one per sender"):
        msgs.send([0, 1], "call", radius=1.0, pitch=[1.0, 2.0, 3.0])
    with raises_bad_type(ValueError, match="to takes agent ids", param="to"):
        msgs.send([0], "call", to=1.5, pitch=1.0)
    with pytest.raises(ValueError, match="one id or one per sender"):
        msgs.send([0, 1], "call", to=[1, 2, 3], pitch=1.0)
    with pytest.raises(ValueError, match="boolean mask of shape"):
        msgs.send(np.ones(3, bool), "call", radius=1.0, pitch=1.0)
    with pytest.raises(IndexError):
        msgs.send([99], "call", radius=1.0, pitch=1.0)
    with pytest.raises(ValueError, match="twice"):
        msgs.send([1, 1], "call", radius=1.0, pitch=1.0)
    with pytest.raises(ValueError, match="not a topic"):
        msgs.count("shout")
    with pytest.raises(ValueError, match="not a topic"):
        msgs.inbox("shout")
    msgs.deliver()
    assert msgs.count("call").sum() == 0  # none of them queued anything


def test_bad_messages_name_the_problem():
    pop = agents.Population(2)
    with pytest.raises(ValueError, match="distinct names"):
        agents.Messages(pop, topics=())
    with pytest.raises(ValueError, match="distinct names"):
        agents.Messages(pop, topics=("a", "a"))
    for name in ("recipient", "sender_id", "distance", "columns", "two words", "_x"):
        with pytest.raises(ValueError, match="cannot be a payload column"):
            agents.Messages(pop, topics=("a",), payload={name: float})
    with pytest.raises(ValueError, match="no dtype"):
        agents.Messages(pop, topics=("a",), payload={"x": "not-a-dtype"})


def test_send_deliver_count_and_inbox_run_on_the_main_thread_only():
    pop, msgs = make()
    errors = []
    calls = {
        "send": lambda: msgs.send([0], "call", radius=5.0),
        "deliver": msgs.deliver,
        "count": lambda: msgs.count("call"),
        "inbox": lambda: msgs.inbox("call"),
    }

    def other(name):
        try:
            calls[name]()
        except RuntimeError as error:
            errors.append(str(error))

    for name in calls:
        thread = threading.Thread(target=other, args=(name,))
        thread.start()
        thread.join()
    assert len(errors) == 4 and all("call_soon" in e for e in errors)
    assert [e.split()[0] for e in errors] == list(calls)
    msgs.deliver()
    assert msgs.count("call").sum() == 0  # the send queued nothing


def test_an_empty_send_and_an_empty_population_are_fine():
    pop, msgs = make()
    msgs.send([], "call", radius=5.0)
    msgs.send(np.zeros(6, bool), "call", to=1)
    msgs.deliver()
    assert msgs.count("call").tolist() == [0] * 6
    empty = agents.Population(0)
    nobody = agents.Messages(empty, topics=("a",))
    nobody.send([], "a", radius=1.0)
    nobody.deliver()
    assert nobody.count("a").shape == (0,) and len(nobody.inbox("a")) == 0


# --- the frame rate


def run_steps(frames, fps):
    """Steps a world with ``clock.fixed_steps`` on a pinned clock; returns what each step saw."""
    world = World(seed=9, n=40)
    seen = []
    _state.fixed_clocks.clear()
    with pinned_clock(fps):
        _state.start_time = 0.0
        for frame in range(frames):
            _state.frame_num = frame
            for _ in kiln.clock.fixed_steps(60):
                world.advance()
                seen.append(
                    (world.pop.id.tobytes(), world.msgs.inbox("call").sender_id.tobytes())
                    + (world.msgs.inbox("alarm").recipient.tobytes(),)
                    + (world.msgs.count("call").tobytes(),)
                )
                world.sent = []
                world.send()
    _state.fixed_clocks.clear()
    return seen


def test_the_inboxes_are_identical_at_30_and_144_fps():
    steps = 90
    slow, fast = run_steps(steps // 2 + 1, 30), run_steps(steps * 144 // 60 + 1, 144)
    assert len(slow) >= steps - 2 and len(fast) >= steps - 2
    common = min(len(slow), len(fast))
    assert slow[:common] == fast[:common]
    assert any(len(row[1]) for row in slow)  # and they did hear something


@pytest.mark.gpu
def test_an_app_gets_the_same_inboxes_at_30_and_144_fps():
    class Talkers(kiln.App):
        def setup(self):
            self.world, self.seen = World(seed=3, n=40), []

        def update(self):
            for _ in kiln.clock.fixed_steps(60):
                self.world.advance()
                self.seen.append(self.world.msgs.inbox("alarm").sender_id.tobytes())
                self.world.sent = []
                self.world.send()

        def draw(self):
            kiln.background(0)

    runs = {}
    for fps in (30, 144):
        with pinned_clock(fps):
            app = Talkers()
            render_frames(app, frames=fps + 1, size=(32, 32))
        runs[fps] = app.seen
    common = min(len(runs[30]), len(runs[144]))
    assert common >= 55 and runs[30][:common] == runs[144][:common]


def test_send_refuses_an_integer_out_of_range():
    pop, msgs = make(payload={"n": np.uint8, "m": np.int8})
    for n, m in ((300, 0), (-1, 0), ([3, 256, 0, 0, 0, 0], 0), (0, [127, 128, 0, 0, 0, 0])):
        with pytest.raises(
            ValueError, match=r"payload '[nm]'.*(uint8.*0 to 255|int8.*-128 to 127)"
        ):
            msgs.send(np.ones(6, bool), "call", radius=5.0, n=n, m=m)
    msgs.send(np.ones(6, bool), "call", radius=5.0, n=255, m=[127, -128, 0, 0, 0, 0])  # in range
