// Tests of the pure note scheduling in kiln_tap.js. Run: node devices/kiln_tap/test_notes.js
// Plain node, no dependencies; exits 1 on the first failed assert.
var assert = require("assert");
var tap = require("./kiln_tap.js");

function raw(pitch, start, velocity, mute) {
    return { pitch: pitch, start_time: start, velocity: velocity === undefined ? 100 : velocity, mute: mute ? 1 : 0, duration: 0.25 };
}
function starts(due) { return due.map(function (n) { return n.t; }); }
function pitches(due) { return due.map(function (n) { return n.pitch; }); }
function due(notes, prev, pos, ls, le, sm) {
    return tap.notesDue(notes, ls === undefined ? 0 : ls, le === undefined ? 4 : le, prev, pos, sm);
}

var tests = [];
function test(name, fn) { tests.push([name, fn]); }

// A 4-beat loop: notes at 0, 1, 2, 3.5, and one exactly at the loop end (never played).
var loop = tap.prepareNotes([raw(36, 0), raw(38, 1), raw(40, 2), raw(42, 3.5), raw(44, 4)], null);

test("a note due once: (prev, pos]", function () {
    assert.deepStrictEqual(starts(due(loop, 0.9, 1.0)), [1]);
    assert.deepStrictEqual(starts(due(loop, 1.0, 1.02)), []);
    assert.deepStrictEqual(starts(due(loop, 0.99, 1.01)), [1]);
});
test("a note at 0 on the first poll of a clip", function () {
    var prev = tap.firstPrev(0, 0.012);
    assert.deepStrictEqual(starts(due(loop, prev, 0.012)), [0]);
    assert.deepStrictEqual(starts(due(loop, 0.012, 0.03)), []);
});
test("first poll: not started yet, late, and found already running", function () {
    assert.strictEqual(tap.firstPrev(4, 0), null);
    assert.ok(tap.firstPrev(4, 4.01) < 4);
    assert.strictEqual(tap.firstPrev(0, 2.5), 2.5);  // no burst of the notes before it
});
test("the note at the loop end is never played, the one at the start is, at the wrap", function () {
    assert.deepStrictEqual(starts(due(loop, 3.9, 3.99)), [], "the 4.0 note is past the loop");
    assert.deepStrictEqual(starts(due(loop, 3.99, 4.0)), []);
    assert.deepStrictEqual(starts(due(loop, 3.99, 0.01)), [0], "wrap: 0 is due, 4 is not");
});
test("the wrap sends the end of the pass and the start of the next, in order", function () {
    var tail = tap.prepareNotes([raw(36, 0), raw(38, 3.8), raw(40, 3.95)], null);
    assert.deepStrictEqual(starts(due(tail, 3.7, 0.05)), [3.8, 3.95, 0]);
    assert.deepStrictEqual(starts(due(tail, 3.9, 0.05)), [3.95, 0]);
    assert.deepStrictEqual(starts(due(loop, 3.6, 0.05)), [0]);
});
test("a wrap whose last read is the loop end itself", function () {
    assert.deepStrictEqual(starts(due(loop, 4.0, 0.01)), [0]);
});
test("a position jump backwards is a relaunch: notes just before it, none of the old pass's tail", function () {
    assert.deepStrictEqual(starts(due(loop, 2.5, 0.02)), [0]);
    assert.deepStrictEqual(starts(due(loop, 3.0, 0.8)), [], "mid-clip jump: nothing in the 0.5 before 0.8");
});
test("a step back of rounding size is noise", function () {
    assert.deepStrictEqual(starts(due(loop, 1.0, 0.995)), []);
});
test("a poll that skips several notes sends them all, in order", function () {
    assert.deepStrictEqual(starts(due(loop, 0.5, 3.6)), [1, 2, 3.5]);
});
test("a chord: both notes at one start", function () {
    var chord = tap.prepareNotes([raw(60, 1), raw(64, 1), raw(67, 1), raw(72, 2)], null);
    assert.deepStrictEqual(pitches(due(chord, 0.9, 1.0)), [60, 64, 67]);
    assert.deepStrictEqual(pitches(due(chord, 1.0, 1.5)), []);
});
test("muted notes and velocity 0 are skipped", function () {
    var n = tap.prepareNotes([raw(36, 0, 100, true), raw(38, 1, 0), raw(40, 2, 0.4), raw(42, 3, 90)], null);
    assert.deepStrictEqual(pitches(n), [42]);
});
test("velocity is rounded and clamped to 1..127", function () {
    var n = tap.prepareNotes([raw(36, 0, 99.6), raw(38, 1, 127.4), raw(40, 2, 0.6)], null);
    assert.deepStrictEqual(n.map(function (x) { return x.vel; }), [100, 127, 1]);
});
test("the pad filter keeps only the pad's pitches", function () {
    var kit = [raw(36, 0), raw(38, 0), raw(36, 1), raw(51, 1), raw(38, 2)];
    assert.deepStrictEqual(pitches(tap.prepareNotes(kit, [36])), [36, 36]);
    assert.deepStrictEqual(pitches(tap.prepareNotes(kit, [38, 51])), [38, 51, 38]);
    assert.deepStrictEqual(pitches(tap.prepareNotes(kit, null)), [36, 38, 36, 51, 38]);
    assert.deepStrictEqual(pitches(tap.prepareNotes(kit, [99])), []);
});
test("the first pass starts at a start marker before the loop", function () {
    // loop 4..8, start marker 2: notes at 2 and 3 play once, on the first pass only
    var n = tap.prepareNotes([raw(36, 2), raw(38, 3), raw(40, 4), raw(42, 6)], null);
    assert.deepStrictEqual(starts(due(n, tap.firstPrev(2, 2.01), 2.01, 4, 8, 2)), [2]);
    assert.deepStrictEqual(starts(due(n, 2.9, 4.01, 4, 8, 2)), [3, 4]);
    assert.deepStrictEqual(starts(due(n, 7.99, 4.01, 4, 8, 2)), [4], "wrapped: 2 and 3 are not in the loop");
    assert.deepStrictEqual(starts(due(n, 6.5, 4.02, 4, 8, 2)), [4], "relaunch at loop start: start marker 2, jump to 4.02");
});
test("a relaunch to the start marker does not send the notes before it", function () {
    var n = tap.prepareNotes([raw(36, 3.8), raw(38, 4)], null);
    assert.deepStrictEqual(starts(due(n, 7.0, 4.02, 4, 8, 4)), [4]);
});
test("an unlooped clip: nothing after its end", function () {
    var n = tap.prepareNotes([raw(36, 0), raw(38, 3.99), raw(40, 4)], null);
    assert.deepStrictEqual(starts(due(n, 3.9, 4.2)), [3.99]);
});
test("empty and degenerate input", function () {
    assert.deepStrictEqual(due([], 0, 1), []);
    assert.deepStrictEqual(due(loop, 0, 1, 4, 4), []);
    assert.deepStrictEqual(due(loop, 0, NaN), []);
});
test("a triplet grid: no note twice over a run of polls", function () {
    var n = tap.prepareNotes([raw(36, 0), raw(38, 1 / 3), raw(40, 2 / 3), raw(42, 1)], null);
    var sent = [], prev = tap.firstPrev(0, 0.005);
    for (var pos = 0.005; pos < 8; pos += 0.0123) {
        var p = pos % 4;
        sent = sent.concat(starts(due(n, prev, p, 0, 4)));
        prev = p;
    }
    var counts = {};
    sent.forEach(function (t) { counts[t.toFixed(4)] = (counts[t.toFixed(4)] || 0) + 1; });
    assert.deepStrictEqual(Object.keys(counts).length, 4);
    Object.keys(counts).forEach(function (k) { assert.strictEqual(counts[k], 2, "each note once per pass: " + k); });
});
test("routing: a rack chain is parsed, anything else is not", function () {
    assert.deepStrictEqual(tap.parseRoute("Drum Rack | Bass Drum | Post Mixer"), { device: "Drum Rack", chain: "Bass Drum" });
    assert.deepStrictEqual(tap.parseRoute("Drum Rack | Shaker 2 | Post Mixer"), { device: "Drum Rack", chain: "Shaker 2" });
    assert.strictEqual(tap.parseRoute("Ch. 1"), null);
    assert.strictEqual(tap.parseRoute("Post FX"), null);
    assert.strictEqual(tap.parseRoute("Drum Rack | Post FX"), null);
});
test("routing: display_name out of a dictionary, as JSON or as printed atoms", function () {
    assert.strictEqual(tap.routingName('{"input_routing_type":{"display_name":"SYNTH KIT 8M","identifier":42}}'), "SYNTH KIT 8M");
    assert.strictEqual(tap.routingName(['{"input_routing_channel":', '{"display_name": "Drum Rack | Snare | Post Mixer",', '"identifier": 7}}']), "Drum Rack | Snare | Post Mixer");
    assert.strictEqual(tap.routingName("display_name Ext. In identifier 17"), "Ext. In");
    assert.strictEqual(tap.routingName([]), "");
});

// ---- planDelay: the delay to the next note start, at 120 bpm (500 ms a beat) unless said
function plan(notes, pos, ls, le, tempo) {
    return tap.planDelay(notes, ls === undefined ? 0 : ls, le === undefined ? 4 : le, pos, tempo === undefined ? 120 : tempo);
}
test("plan: the next note of the pass", function () {
    assert.strictEqual(plan(loop, 0.5), 250);   // the note at 1
    assert.strictEqual(plan(loop, 1.5), 250);   // the note at 2
    assert.strictEqual(plan(loop, 0.9, 0, 4, 60), 100);  // 60 bpm: a beat is 1000 ms
});
test("plan: standing on a note start, the next is the one after", function () {
    assert.strictEqual(plan(loop, 1.0), 500);   // 1 -> 2
    assert.strictEqual(plan(loop, 0.0), 500);   // 0 -> 1
});
test("plan: across the wrap, the note at the loop start comes after the last one", function () {
    assert.strictEqual(plan(loop, 3.6), 200);   // 3.6 -> 4 (end) -> 0: 0.4 beat; the 3.5 note is behind
    assert.strictEqual(plan(loop, 3.75), 125);     // 0.25 beat to the end, then the note at 0
    assert.strictEqual(plan(loop, 4.0), 1, "min 1 ms: wrapping now, the note at 0 is due at once");
    var late = tap.prepareNotes([raw(36, 1)], null);
    assert.strictEqual(plan(late, 2), 1000, "3 beats away through the wrap, capped at 2");
    assert.strictEqual(plan(late, 3.5), 750, "0.5 to the end + 1 = 1.5 beats");
});
test("plan: after the wrap goes to the first note at or after the loop start, not one before it", function () {
    var n = tap.prepareNotes([raw(36, 2), raw(38, 3), raw(40, 5), raw(42, 6)], null);
    assert.strictEqual(plan(n, 2.5, 4, 8), 250, "first pass, start marker 2, loop 4..8: 3 is next");
    assert.strictEqual(plan(n, 6.5, 4, 8), 1000, "6 is behind; wrap to 5 is 1.5 + 1 beats, capped at 2: 1000");
    assert.strictEqual(plan(n, 7.875, 4, 8), 563, "0.125 + 1 beats: 562.5, rounded up");
});
test("plan: the longest sleep is two beats, in ms at the tempo", function () {
    var far = tap.prepareNotes([raw(36, 0), raw(38, 16)], null);
    assert.strictEqual(plan(far, 0.1, 0, 32), 1000);              // 120 bpm
    assert.strictEqual(plan(far, 0.1, 0, 32, 124), Math.ceil(2 * 60000 / 124));
    assert.strictEqual(plan(far, 15.9, 0, 32), 50);               // nearer than the cap
});
test("plan: never under 1 ms", function () {
    assert.strictEqual(plan(loop, 0.9999999, 0, 4), 1);
    assert.strictEqual(plan(tap.prepareNotes([raw(36, 1)], null), 0.99999, 0, 4, 300), 1);
});
test("plan: nothing to schedule for an empty clip, notes only at or after the loop end, or a bad tempo", function () {
    assert.strictEqual(plan([], 1), null);
    assert.strictEqual(plan(tap.prepareNotes([raw(36, 4), raw(38, 5)], null), 1), null);
    assert.strictEqual(plan(loop, 1, 0, 4, 0), null);
    assert.strictEqual(plan(loop, 1, 0, 4, NaN), null);
    assert.strictEqual(plan(tap.prepareNotes([raw(36, 0, 0)], null), 1), null, "velocity 0 is no note");
});
test("a Task that fires early sleeps the remainder and sends nothing; one that fires late sends at once", function () {
    assert.deepStrictEqual(starts(due(loop, 0.9, 0.995)), []);        // 5 ms before the note at 1 (at 120 bpm)
    assert.strictEqual(plan(loop, 0.995), 3);                          // ceil(0.005 * 500) = 3 ms
    assert.deepStrictEqual(starts(due(loop, 0.9, 1.06)), [1]);         // 30 ms late: sent as it is read
});
test("fire loop: each fire sends what is due and plans the next; the notes come out once, in time", function () {
    // Simulate: the clock advances by the delay (plus jitter), the position is read, due notes sent.
    var n = tap.prepareNotes([raw(36, 0), raw(38, 0.75), raw(40, 1.5), raw(42, 3.75)], null);
    var tempo = 124, beatMs = 60000 / tempo, sent = [], clockBeats = 0.004;
    var prev = tap.firstPrev(0, clockBeats);
    var fires = 0;
    sent = sent.concat(starts(due(n, prev, clockBeats)));
    prev = clockBeats;
    while (clockBeats < 12 && fires < 1000) {
        var ms = tap.planDelay(n, 0, 4, prev, tempo);
        clockBeats += (ms + 1.5) / beatMs;                                // 1.5 ms of Task jitter
        var pos = clockBeats % 4;
        sent = sent.concat(starts(due(n, prev, pos)));
        prev = pos;
        fires++;
    }
    var per = {};
    sent.forEach(function (t) { per[t] = (per[t] || 0) + 1; });
    assert.ok(per["0"] === 3 || per["0"] === 4, "note 0: " + per["0"]);
    ["0.75", "1.5", "3.75"].forEach(function (k) { assert.strictEqual(per[k], 3, k + " once per pass, three passes"); });
    assert.ok(fires < 40, "about one read per note group, plus the 2-beat cap: " + fires);
});

// ---- the meter path is the patcher's: the script sets the index, the gate and the mute gain
function loadScript() {
    var out = [];
    var vm = require("vm");
    var ctx = vm.createContext({ outlet: function () { out.push([].slice.call(arguments)); } });
    vm.runInContext(require("fs").readFileSync(require("path").join(__dirname, "kiln_tap.js"), "utf8"), ctx);
    return { ctx: ctx, out: out };
}
test("the script has no meter handler: meters are the patcher's", function () {
    var a = loadScript();
    ["meter", "level", "band", "sendPacket"].forEach(function (f) {
        assert.strictEqual(typeof a.ctx[f], "undefined", f);
    });
    assert.strictEqual(a.ctx.outlets, 4);
});
test("a mute change goes to outlet 2 as 0, and unmuting as 1; solo mutes the same way", function () {
    var a = loadScript();
    var seen = [];
    a.ctx.LiveAPI = function (cb) { seen.push(cb); this.cb = cb; };
    a.ctx.watch("mute");
    a.ctx.watch("muted_via_solo");
    seen[0](["mute", 1]);
    seen[1](["muted_via_solo", 1]);
    seen[0](["mute", 0]);      // still muted via solo
    seen[1](["muted_via_solo", 0]);
    seen[0]([new String("mute"), 1]);   // Live may hand the property over as a String object
    var gains = a.out.filter(function (o) { return o[0] === 2; }).map(function (o) { return o[1]; });
    assert.deepStrictEqual(gains, [0, 0, 0, 1, 0]);
    assert.strictEqual(a.ctx.gate, 0);
});

test("refresh sets the meter index (int) then opens the gate, once; again only when the index changes", function () {
    var a = loadScript();
    var path = "live_set tracks 7";
    a.ctx.LiveAPI = function (cb, p) {
        this.path = p === "live_set" ? "live_set" : path;
        this.get = function (k) { return { name: "BASS", color: 255, tempo: 120, current_song_time: 1, is_playing: 1 }[k]; };
    };
    a.ctx.refresh();
    a.ctx.refresh();
    var meterOut = a.out.filter(function (o) { return o[0] === 1 || o[0] === 3; });
    assert.deepStrictEqual(meterOut, [[1, "set", "/kiln/meter", 7], [3, 1]], "index first, then the gate");
    assert.ok(Number.isInteger(meterOut[0][3]));
    assert.strictEqual(a.out.filter(function (o) { return o[1] === "/kiln/track"; }).length, 2, "the track message still every refresh");
    path = "live_set tracks 8";
    a.ctx.refresh();
    meterOut = a.out.filter(function (o) { return o[0] === 1 || o[0] === 3; });
    assert.deepStrictEqual(meterOut.slice(2), [[1, "set", "/kiln/meter", 8], [3, 1]]);
});

// A small Live: one MIDI track with a clip of one bar in slot 0, and what the script asks of it. `tell`
// calls the observers of a property, in the order a test chooses: Live keeps to none.
function fakeLive(a) {
    var live = { is_playing: 0, playing_slot_index: -1, playing_position: 0, tempo: 120, current_song_time: 0 };
    var clip = { loop_start: 0, loop_end: 4, start_marker: 0, muted: 0 };
    var apis = [];
    live.tasks = [];
    a.ctx.Task = function (fn, self) {
        var task = this;
        this.schedule = function (ms) { task.ms = ms; };
        this.cancel = function () { task.ms = null; };
        this.run = function () { task.ms = null; fn.call(self); };
        live.tasks.push(this);
    };
    a.ctx.LiveAPI = function (cb, p) {
        this.path = this.unquotedpath = p;
        this.id = "1";
        this.cb = cb;
        this.get = function (k) { return k in clip ? clip[k] : live[k]; };
        this.call = function () { return JSON.stringify({ notes: [raw(36, 0), raw(38, 1)] }); };
        apis.push(this);
    };
    live.tell = function (property) {
        apis.slice().forEach(function (api) { if (api.cb && api.property === property) api.cb([property, live[property]]); });
    };
    live.follow = function () {
        a.ctx.track = 0;
        a.ctx.watchTransport();
        a.ctx.setSource("live_set tracks 0", null);
    };
    live.sent = function () {
        return a.out.filter(function (o) { return o[1] === "/kiln/note"; }).map(function (o) { return o[3]; });
    };
    return live;
}
["playing_slot_index", "is_playing"].forEach(function (first) {
    test("a scene launched while Live is stopped sends its notes when " + first + " is told first", function () {
        var live = fakeLive(loadScript());
        live.follow();
        live.is_playing = 1;
        live.playing_slot_index = 0;
        live.playing_position = 0.01;
        live.tell(first);
        live.tell(first === "is_playing" ? "playing_slot_index" : "is_playing");
        assert.deepStrictEqual(live.sent(), [36], "the note on the first beat, once");
        var waiting = live.tasks.filter(function (t) { return t.ms > 0; });
        assert.strictEqual(waiting.length, 1, "and the next one is planned");
        live.playing_position = 1.01;
        waiting[0].run();
        assert.deepStrictEqual(live.sent(), [36, 38]);
    });
});

var failed = 0;
tests.forEach(function (t) {
    try { t[1](); console.log("ok   " + t[0]); }
    catch (e) { failed++; console.log("FAIL " + t[0] + "\n     " + String(e.message).split("\n").join("\n     ")); }
});
console.log(failed ? failed + " failed" : tests.length + " passed");
process.exit(failed ? 1 : 0);
