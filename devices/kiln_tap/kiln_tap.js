// kiln_tap.js: the brain of the Kiln Tap Max for Live device (one per track).
//
// The patcher splits the track's audio into 24 log-spaced bands, takes each band's peak over
// 16 ms (peakamp~) and the whole signal's peak, and sends them here. This script tells
// Kiln, over the udpsend next to it, what the track is and how loud it is:
//
//   /kiln/meter <track:int> <level:float> <b0..b23:float>   every 16 ms: linear 0..1, peak-held;
//                                                           all zero while the track is muted
//   /kiln/track <track:int> <name:str> <r:float> <g:float> <b:float>   at load, and every second
//   /kiln/scene <index:int> <name:str>                      when a clip of this track starts: the
//                                                           scene (row) it is in; and at load
//
//   /kiln/queued <index:int> <beats:float>                  when a clip of this track is triggered and
//                                                           waiting for the launch quantization: the
//                                                           scene (row) it is in, and the beats until
//                                                           it starts
//   /kiln/note  <track:int> <pitch:int> <velocity:int>     a note-on, when the song position passes a
//                                                           note of the clip that is playing (below)
//   /kiln/beat  <beat:float> <tempo:float> <playing:int>   when Live starts or stops, and every second:
//                                                           the song position in beats, the tempo, 1 or 0
//
// Every device whose track has a clip in a launched scene sends that scene, and every device sends
// the beat, so Kiln hears each several times: the same values again change nothing there.
//
// `kiln.live.Set` reads them. The track number comes from Live: a track is its index, a
// return track is 128 + its index, the master track is 255. Nothing here smooths or
// detects anything: Kiln does that, where it can be tested.
//
// Notes. An audio effect gets no MIDI, so the notes come from Live's object model: the script reads
// the notes of the session clip that is playing, once (`get_all_notes_extended`; again when the clip's
// `notes`, `muted`, `loop_start` or `loop_end` change or another clip starts), and every POLL_MS
// reads the clip's `playing_position` (one property read) and sends the notes the position has just
// passed. A note is therefore at most one poll late (20 ms, plus Max's main-thread jitter); Live
// documents `playing_position` as observable but says nothing of how often it reports, so it is
// polled, and only while a clip is playing. Which clip, and which notes:
//   - a MIDI track (has_midi_input): its own playing clip, every note, as this track's index;
//   - an audio track whose input is a chain of a Drum Rack on a MIDI track (its input routing type
//     is that track's name, its channel "Drum Rack | Snare | Post Mixer"): the playing clip of that
//     source track, only the notes of that chain (its `in_note`; -1, "All Notes", takes every note),
//     as this track's index. When the source or the chain cannot be found it sends no notes and
//     posts one line to the Max console;
//   - any other track (audio clips, returns, master): no notes.
// A muted note, a muted clip and a muted track send nothing; the clip stopping or the transport
// stopping stops the polling. The scheduling (notesDue) is pure and tested in test_notes.js.
// Routing is read every second and changes are followed; a chain remapped to another note, or a
// Drum Rack renamed, is picked up when the routing is selected again or the device is reloaded.
//
// Messages in: `init` (from live.thisdevice), `level <v>`, `band <i> <v>`.

autowatch = 1;
inlets = 1;
outlets = 1;

var NBANDS = 24;
// Measured in Live 12 (2026-11-16) with a sine at each band's centre, 0.5 amplitude: the
// filter bank returns the sine's own amplitude in bands 0-14, about 0.7 in bands 15-21, 0.56 in
// band 22 and 0.09 in band 23 (16 kHz, near Nyquist). This puts them all at unity, so a tone at
// a band's centre reads its amplitude in every band.
var BAND_GAIN = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.38, 1.39, 1.39, 1.4, 1.42, 1.46, 1.53, 1.78, 11.69];
var TRACK_EVERY_MS = 1000;

var bands = [];
for (var i = 0; i < NBANDS; i++) bands.push(0);
var track = -1;
var name = "";
var rgb = [0.5, 0.5, 0.5];
var refreshTask = null;
// The tap sits in the device chain, before the mute button: a muted track would go on sending
// its sound. The script watches the track's mute and "muted via solo" and sends silence then.
var gate = 1;
var muted = 0;
var mutedBySolo = 0;
var watchers = [];

function clamp01(x) {
    if (!(x > 0)) return 0;  // also NaN
    return x > 1 ? 1 : x;
}

// ---- Notes -----------------------------------------------------------------------------------
// The functions down to "Following the clip" are pure (no LiveAPI): test_notes.js loads them in node.

var POLL_MS = 20;
var NOTE_EPS = 1e-6;        // beats
var BACK_TOL = 0.02;        // a position this far (beats) behind the last one is noise, not a jump
var WRAP_MAX = 0.5;         // beats a poll may span across the loop end and still be a wrap
var JUMP_LOOKBACK = 0.5;    // after a jump back (relaunch), notes this far (beats) before it still count
var FIRST_LATE = 0.25;      // a clip first seen this far (beats) after its start was already running

function text(v) {
    return Array.isArray(v) ? v.join(" ") : String(v);
}

// The notes of get_all_notes_extended ([{pitch, start_time, velocity, mute, ...}]) as the list the
// poll walks: sorted by start, then pitch; muted notes and velocity 0 dropped. `pads` is null for
// every pitch, or the list of pitches to keep (the pad filter).
function prepareNotes(raw, pads) {
    var out = [];
    for (var i = 0; i < raw.length; i++) {
        var n = raw[i];
        if (n.mute) continue;
        var vel = Math.round(Number(n.velocity));
        var pitch = Number(n.pitch);
        if (!(vel >= 1) || !(pitch >= 0 && pitch <= 127) || !(Number(n.start_time) >= -1e9)) continue;
        if (pads && pads.indexOf(pitch) < 0) continue;
        out.push({ t: Number(n.start_time), pitch: pitch, vel: vel > 127 ? 127 : vel });
    }
    out.sort(function (a, b) { return a.t - b.t || a.pitch - b.pitch; });
    return out;
}

// Index of the first note that starts after t.
function firstAfter(notes, t) {
    var lo = 0, hi = notes.length;
    while (lo < hi) {
        var mid = (lo + hi) >> 1;
        if (notes[mid].t > t) hi = mid; else lo = mid + 1;
    }
    return lo;
}

// Pushes the notes with after < start <= upTo that start before limit.
function collect(notes, after, upTo, limit, out) {
    for (var i = firstAfter(notes, after); i < notes.length && notes[i].t <= upTo && notes[i].t < limit; i++) {
        out.push(notes[i]);
    }
}

// Where to start from when the position of a clip is read for the first time (null: not started yet).
function firstPrev(startMarker, pos) {
    if (pos < startMarker - NOTE_EPS) return null;
    return pos - startMarker <= FIRST_LATE ? startMarker - NOTE_EPS : pos;
}

// The notes due when the position goes from prev to pos (beats of clip time). `notes` is the sorted
// list of prepareNotes. A note is due once: when prev < start <= pos. At the loop end the position
// wraps to loopStart: the notes after prev and the ones from loopStart to pos are due, and a note at
// loopEnd is never played. A position that goes back by more than a wrap can explain is a relaunch:
// the notes just before it, from startMarker (default loopStart) on, are due. A tiny step back is
// noise. The first pass of a clip may start before loopStart (startMarker), so nothing is cut there.
function notesDue(notes, loopStart, loopEnd, prev, pos, startMarker) {
    var out = [];
    if (!(loopEnd > loopStart) || !(pos >= 0) || !(prev >= 0 || prev < 0)) return out;
    if (pos > prev) {
        collect(notes, prev, pos, loopEnd, out);
    } else if (pos < prev && prev - pos > BACK_TOL) {
        var ahead = Math.max(loopEnd - prev, 0) + (pos - loopStart);
        if (pos >= loopStart - NOTE_EPS && ahead <= WRAP_MAX) {
            collect(notes, prev, loopEnd, loopEnd, out);
            collect(notes, loopStart - NOTE_EPS, pos, loopEnd, out);
        } else {
            var from = startMarker === undefined ? loopStart : startMarker;
            collect(notes, Math.max(pos - JUMP_LOOKBACK, from - NOTE_EPS), pos, loopEnd, out);
        }
    }
    return out;
}

// "Drum Rack | Snare | Post Mixer" -> {device: "Drum Rack", chain: "Snare"}; anything that is not a
// rack's chain ("Ch. 1", "Post FX") -> null.
function parseRoute(display) {
    var parts = String(display).split(" | ");
    if (parts.length < 3) return null;
    return { device: parts[0], chain: parts.slice(1, parts.length - 1).join(" | ") };
}

// The display_name in the dictionary Live gives for a routing, whatever the way Max prints it.
function routingName(v) {
    var s = text(v);
    var m = /"display_name"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(s) || /display_name\s+(.+?)\s+identifier\b/.exec(s);
    return m ? m[1] : "";
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {
        prepareNotes: prepareNotes, notesDue: notesDue, firstPrev: firstPrev,
        parseRoute: parseRoute, routingName: routingName, POLL_MS: POLL_MS
    };
}

// ---- Following the clip ----------------------------------------------------------------------

var srcKey = null;          // what the source was resolved from; the same key resolves again to nothing new
var srcPath = null;         // "live_set tracks 36": the track whose playing clip is followed
var srcName = "";           // its name when resolved (a rename or a moved track resolves it again)
var pads = null;            // the pitches to send; null: all
var srcApi = null;          // observer of the source track's playing_slot_index
var clip = null;
var clipPath = "";
var clipApis = [];          // observers of the clip's notes, muted, loop_start, loop_end
var notes = [];
var loopStart = 0;
var loopEnd = 0;
var startMarker = 0;
var clipMuted = 0;
var prev = null;            // the last position read; null: the clip has not been read yet
var transportPlaying = 0;
var pollTask = null;
var unresolved = 0;
var lastWarning = "";

function warn(msg) {
    if (msg === lastWarning) return;
    lastWarning = msg;
    post("kiln_tap [track " + track + " " + name + "]: " + msg + "\n");
}

function num(v) {
    var a = [].concat(v);
    return a.length ? Number(a[0]) : NaN;
}

function stopPoll() {
    if (pollTask !== null) pollTask.cancel();
}

function closeClip() {
    for (var i = 0; i < clipApis.length; i++) {
        try { clipApis[i].property = ""; } catch (e) { /* the clip is gone */ }
    }
    clipApis = [];
    clip = null;
    notes = [];
    prev = null;
}

function stopFollowing() {
    stopPoll();
    closeClip();
    if (srcApi !== null) {
        try { srcApi.property = ""; } catch (e) { /* the track is gone */ }
        srcApi = null;
    }
}

function loadNotes() {
    var raw = [];
    try {
        var parsed = JSON.parse(text(clip.call("get_all_notes_extended")));
        raw = parsed && parsed.notes ? parsed.notes : [];
    } catch (e) {
        warn("cannot read the notes of " + clipPath);
    }
    notes = prepareNotes(raw, pads);
}

// Observes one property of the clip being followed; a callback that outlives its clip does nothing.
function observeClip(property, fn) {
    var owner = clip;
    var api = new LiveAPI(function (args) {
        if (owner !== clip || String(args[0]) !== property) return;
        fn(args);
    }, clipPath);
    api.property = property;
    clipApis.push(api);
}

// The source track's playing clip changed: follow the new one, or stop.
function follow(slot) {
    closeClip();
    if (!(slot >= 0)) {  // -1 nothing playing, -2 stopped
        stopPoll();
        return;
    }
    var api = new LiveAPI(null, srcPath + " clip_slots " + slot + " clip");
    if (String(api.id) === "0") {
        stopPoll();
        return;
    }
    clip = api;
    clipPath = srcPath + " clip_slots " + slot + " clip";
    loopStart = num(clip.get("loop_start"));
    loopEnd = num(clip.get("loop_end"));
    startMarker = num(clip.get("start_marker"));
    clipMuted = num(clip.get("muted")) ? 1 : 0;
    loadNotes();
    observeClip("notes", loadNotes);
    observeClip("muted", function (args) { clipMuted = Number(args[1]) ? 1 : 0; });
    observeClip("loop_start", function (args) { loopStart = Number(args[1]); });
    observeClip("loop_end", function (args) { loopEnd = Number(args[1]); });
    if (pollTask === null) {
        pollTask = new Task(poll, this);
        pollTask.interval = POLL_MS;
    }
    pollTask.repeat();
}

// One property read, then a walk through the notes the position has passed.
function poll() {
    if (clip === null || !transportPlaying) {
        stopPoll();
        prev = null;
        return;
    }
    var pos = num(clip.get("playing_position"));
    // A stopped clip reports 0; the next poll sees a real position, and a wrap loses nothing.
    if (!(pos >= 0) || (pos === 0 && prev !== null && prev > BACK_TOL)) return;
    if (prev === null) {
        prev = firstPrev(startMarker, pos);
        if (prev === null) return;
    }
    if (pos < prev && prev - pos <= BACK_TOL) return;
    var due = notesDue(notes, loopStart, loopEnd, prev, pos, startMarker);
    prev = pos;
    if (!gate || clipMuted) return;
    for (var i = 0; i < due.length; i++) outlet(0, "/kiln/note", track, due[i].pitch, due[i].vel);
}

function setSource(path, padList, label) {
    stopFollowing();
    srcPath = path;
    pads = padList;
    srcName = label;
    if (path === null) return;
    var api = new LiveAPI(function (args) {
        if (api !== srcApi || String(args[0]) !== "playing_slot_index") return;
        follow(Number(args[1]));
    }, path);
    srcApi = api;
    api.property = "playing_slot_index";
}

// The pitches of the chain `route.chain` of the Drum Rack `route.device` on the track at `path`:
// {pads: [...]} (null: every note), or null when there is no such rack or chain.
function padsOf(path, route) {
    var track0 = new LiveAPI(null, path);
    var racks = [];
    for (var d = 0, nd = track0.getcount("devices"); d < nd; d++) {
        var dev = new LiveAPI(null, path + " devices " + d);
        if (String(dev.get("class_name")) === "DrumGroupDevice") racks.push({ api: dev, path: path + " devices " + d });
    }
    var rack = null;
    for (var r = 0; r < racks.length; r++) {
        if (String(racks[r].api.get("name")) === route.device) rack = racks[r];
    }
    if (rack === null && racks.length === 1) rack = racks[0];
    if (rack === null) return null;
    var list = [];
    var all = false;
    for (var c = 0, nc = rack.api.getcount("chains"); c < nc; c++) {
        var chain = new LiveAPI(null, rack.path + " chains " + c);
        if (String(chain.get("name")) !== route.chain) continue;
        var note = num(chain.get("in_note"));
        if (note === -1) all = true;
        else if (note >= 0 && note <= 127 && list.indexOf(note) < 0) list.push(note);
    }
    if (all) return { pads: null };
    return list.length ? { pads: list } : null;
}

// An audio track takes its notes from the pad it is routed from: the MIDI track named by its input
// routing type, the chain named by its input routing channel.
function resolvePad(typeName, channelName) {
    var route = parseRoute(channelName);
    if (route === null) return null;  // not a chain of a rack: no notes, nothing to say
    var found = [];
    var song = new LiveAPI(null, "live_set");
    for (var i = 0, n = song.getcount("tracks"); i < n; i++) {
        var t = new LiveAPI(null, "live_set tracks " + i);
        if (String(t.get("name")) !== typeName || !num(t.get("has_midi_input"))) continue;
        var p = padsOf("live_set tracks " + i, route);
        if (p !== null) found.push({ path: "live_set tracks " + i, pads: p.pads });
    }
    if (found.length === 1) return found[0];
    warn(found.length ? "several MIDI tracks named " + typeName + " have the chain " + route.chain
        : "no pad: " + typeName + " / " + channelName);
    return null;
}

// Chooses where this track's notes come from; called every second, and does the work only when
// the routing, or the track it names, changed.
function syncSource(parent) {
    if (num(parent.get("has_midi_input"))) {
        if (srcKey !== "self") {
            setSource("live_set tracks " + track, null, "");
            srcKey = "self";
        }
        return;
    }
    var typeName = routingName(parent.get("input_routing_type"));
    var channelName = routingName(parent.get("input_routing_channel"));
    var key = typeName + " | " + channelName;
    if (key === srcKey) {
        if (srcPath === null) {  // unresolved: try again every 5 s
            unresolved++;
            if (unresolved % 5 !== 0) return;
        } else if (String(new LiveAPI(null, srcPath).get("name")) === srcName) {
            return;
        }
    }
    srcKey = key;
    if (typeName === "") {
        warn("cannot read the input routing: " + text(parent.get("input_routing_type")));
        setSource(null, null, "");
        return;
    }
    var found = resolvePad(typeName, channelName);
    if (found === null) setSource(null, null, "");
    else setSource(found.path, found.pads, typeName);
}

// "live_set tracks 3" -> 3, "live_set return_tracks 1" -> 129, "live_set master_track" -> 255
function indexOfPath(path) {
    var m = /tracks (\d+)/.exec(path);
    if (m) return /return_tracks/.test(path) ? 128 + parseInt(m[1], 10) : parseInt(m[1], 10);
    if (/master_track/.test(path)) return 255;
    return -1;
}

function refresh() {
    var parent = new LiveAPI(null, "this_device canonical_parent");
    if (!parent || !parent.path) return;
    var idx = indexOfPath(String(parent.path));
    if (idx < 0) return;
    track = idx;
    name = String(parent.get("name"));
    var c = parseInt(parent.get("color"), 10);
    if (c >= 0) rgb = [((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255];
    outlet(0, "/kiln/track", track, name, rgb[0], rgb[1], rgb[2]);
    beat();
    if (track < 128) syncSource(parent);
}

// Where Live is: the song position, the tempo, and whether it is playing.
function beat() {
    var song = new LiveAPI(null, "live_set");
    if (!song || !song.path) return;
    var at = Number(song.get("current_song_time"));
    var tempo = Number(song.get("tempo"));
    if (!(tempo > 0) || !(at >= 0)) return;
    transportPlaying = Number(song.get("is_playing")) ? 1 : 0;
    outlet(0, "/kiln/beat", at, tempo, transportPlaying);
}

// Play and stop reach Kiln at once, not at the next second.
function watchTransport() {
    var api = new LiveAPI(function (args) {
        if (String(args[0]) !== "is_playing") return;
        beat();
        if (srcApi !== null) follow(transportPlaying ? num(srcApi.get("playing_slot_index")) : -2);
    }, "live_set");
    api.property = "is_playing";
    watchers.push(api);
}

// Live's callback hands over [property, value]; the property may arrive as a String object, which
// !== the primitive string, so it is compared through String() and the value through Number().
function watch(property) {
    try {
        var api = new LiveAPI(function (args) {
            if (String(args[0]) !== property) return;
            var on = Number(args[1]) ? 1 : 0;
            if (property === "mute") muted = on;
            else mutedBySolo = on;
            gate = muted || mutedBySolo ? 0 : 1;
        }, "this_device canonical_parent");
        api.property = property;
        watchers.push(api);  // kept: a LiveAPI that is collected stops observing
    } catch (e) {
        // the master track has neither property
    }
}

// The scene: Live has no "scene launched" to observe, but a track's playing slot changes when its
// clip in the launched row starts, on the launch quantization, with the sound. -1 and -2 (stopped)
// say nothing about a scene.
function watchScene() {
    try {
        var api = new LiveAPI(function (args) {
            if (String(args[0]) !== "playing_slot_index") return;
            var slot = Number(args[1]);
            if (!(slot >= 0)) return;
            var scene = new LiveAPI(null, "live_set scenes " + slot);
            var label = String(scene.get("name"));
            outlet(0, "/kiln/scene", slot, label.length ? label : " ");
        }, "this_device canonical_parent");
        api.property = "playing_slot_index";
        watchers.push(api);
    } catch (e) {
        // return tracks and the master track have no clip slots
    }
}

// Beats in one step of Live's launch quantization (Song.clip_trigger_quantization), in quarter notes:
// none, 8 bars, 4, 2, 1 bar, 1/2, 1/2T, 1/4, 1/4T, 1/8, 1/8T, 1/16, 1/16T, 1/32. A bar is the
// signature's numerator times 4 over its denominator.
function quantumBeats(song) {
    var q = Number(song.get("clip_trigger_quantization"));
    var bar = 4 * Number(song.get("signature_numerator")) / Number(song.get("signature_denominator"));
    var steps = [0, 8 * bar, 4 * bar, 2 * bar, bar, 2, 4 / 3, 1, 2 / 3, 0.5, 1 / 3, 0.25, 1 / 6, 0.125];
    return q >= 0 && q < steps.length ? steps[q] : 0;
}

// A scene on its way: a clip of this track has been triggered and waits for the launch quantization.
// Kiln hears which row, and how many beats until it starts, so the picture can arrive with the sound.
function watchQueued() {
    try {
        var api = new LiveAPI(function (args) {
            if (String(args[0]) !== "fired_slot_index") return;
            var slot = Number(args[1]);
            if (!(slot >= 0)) return;  // -1 nothing fired, -2 a stop
            var song = new LiveAPI(null, "live_set");
            var step = quantumBeats(song);
            var wait = 0;
            if (step > 0 && Number(song.get("is_playing"))) {
                var at = Number(song.get("current_song_time"));
                wait = Math.ceil(at / step - 1e-6) * step - at;
                if (wait < 0) wait = 0;
            }
            outlet(0, "/kiln/queued", slot, wait);
        }, "this_device canonical_parent");
        api.property = "fired_slot_index";
        watchers.push(api);
    } catch (e) {
        // return tracks and the master track have no clip slots
    }
}

function init() {
    refresh();
    if (watchers.length === 0 && track >= 0 && track !== 255) {
        watch("mute");
        watch("muted_via_solo");
        if (track < 128) watchScene();
        if (track < 128) watchQueued();
        watchTransport();
    }
    if (refreshTask === null) {
        refreshTask = new Task(refresh, this);
        refreshTask.interval = TRACK_EVERY_MS;
        refreshTask.repeat();
    }
}

function band(i, v) {
    if (i >= 0 && i < NBANDS) bands[i] = clamp01(v * BAND_GAIN[i]);
}

// The level from the whole signal's peakamp~ is the packet clock: one packet per 16 ms.
function level(v) {
    if (track < 0) {  // not initialised yet, or the script was reloaded: find the track now
        init();
        if (track < 0) return;
    }
    var packet = [0, "/kiln/meter", track, clamp01(v) * gate];
    for (var i = 0; i < NBANDS; i++) packet.push(bands[i] * gate);
    outlet.apply(this, packet);
}
