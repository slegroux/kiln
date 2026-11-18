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

var failed = 0;
tests.forEach(function (t) {
    try { t[1](); console.log("ok   " + t[0]); }
    catch (e) { failed++; console.log("FAIL " + t[0] + "\n     " + String(e.message).split("\n").join("\n     ")); }
});
console.log(failed ? failed + " failed" : tests.length + " passed");
process.exit(failed ? 1 : 0);
