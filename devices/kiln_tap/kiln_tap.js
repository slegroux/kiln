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
//                                                           A MIDI track with an arpeggiator or a note echo that is on
//                                                           sends none: its clip's notes are not the ones heard.
//
// Every device whose track has a clip in a launched scene sends that scene, and every device sends
// the beat, so Kiln hears each several times: the same values again change nothing there.
//
// `kiln.live.Set` reads them. The track number comes from Live: a track is its index, a
// return track is 128 + its index, the master track is 255. Nothing here smooths or
// detects anything: Kiln does that, where it can be tested.
//
// Notes. An audio effect gets no MIDI, so the notes come from Live's object model: the script reads
// the notes of the session clip that is playing (`get_notes_extended`, only the pitches and the beats
// that can sound; again when the clip's `notes`, `loop_start` or `loop_end` change or another clip
// starts), and sends each note when the clip's `playing_position` reaches it. It does not poll: it reads
// the position once, finds the next note start in the loop (the wrap included), converts the beats to
// milliseconds with the song's tempo, and sets one Task for that moment; when the Task fires it reads
// the position again, sends every note due up to it (never one that is still ahead: it sleeps the
// remainder instead), and sets the next. One LiveAPI read per group of notes, none while no clip plays.
// The longest sleep is MAX_SLEEP_BEATS (2 beats), so a missed event leaves it stale for that long at
// most, and it is planned again when the tempo, the clip's notes, loop, mute or playing status change,
// the playing clip changes, or the transport stops (which cancels it). A note is as late as the Task:
// Max's main-thread jitter, a few ms. Which clip, and which notes:
//   - a MIDI track (has_midi_input): its own playing clip, every note, as this track's index;
//   - an audio track whose input is a chain of a Drum Rack on a MIDI track (its input routing type
//     is that track's name, its channel "Drum Rack | Snare | Post Mixer"): the playing clip of that
//     source track, only the notes of that chain (its `in_note`; -1, "All Notes", takes every note),
//     as this track's index. When the source or the chain cannot be found it sends no notes and
//     posts one line to the Max console;
//   - any other track (audio clips, returns, master): no notes.
// A muted note, a muted clip and a muted track send nothing. The source is resolved once, a little
// after load (50 ms x the track's index, so that 25 devices do not walk the Set in one tick), and
// again when this track's `input_routing_type` or `input_routing_channel` changes. Nothing checks the
// routing on the one-second refresh: a chain remapped to another note, a Drum Rack renamed or a source
// track renamed is picked up when the routing is selected again or the device is reloaded.
// NOTES_FOR: null sends notes from every track that can; a list of track names (this device's own
// track, e.g. ["BASS", "S-Snare"]) sends them only from those, and the other devices do no note work
// at all. A rename is seen at the next load.
// NOTES_DEBUG: true (set it in a trial copy) makes the devices of NOTES_FOR tell what the note path does,
// over the same outlet: `/kiln/debug <track:int> <stage:str> <detail:str>`, detail at most 240 characters,
// printable ASCII. Stages: alive (the script loaded and ran init; every device sends it once, with
// NOTES_FOR as text), init (the NOTES_FOR decision and has_midi_input as read), source (what syncSource
// chose), slot (every playing_slot_index callback and the clip it follows), notes (the call, the parsed
// count, the loop) and notes-raw (what the call returned), plan and fire (each Task scheduled and each
// time it fires: at most 40 per clip), error (an exception in a Task, an observer callback or a note
// function: its name and message). Nothing is sent unless NOTES_DEBUG is true.
//
// Messages in: `init` (from live.thisdevice), `meter <level> <b0..b23>` (once per 16 ms packet: the
// whole signal's peak and the 24 bands' peaks, from one `pack` whose first inlet is the packet clock).
// `level <v>` and `band <i> <v>` (25 messages per packet) are what the first patcher sent; they still
// work, because a device already open in a Set keeps its old patcher until the Set is reopened.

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

var NOTES_FOR = null;       // null: every track; or a list of track names (header)
var NOTES_DEBUG = false;    // true: /kiln/debug messages (header)
var DEBUG_MAX = 40;         // plan and fire messages per clip
var MAX_SLEEP_BEATS = 2;    // the longest the next note is waited for before looking again
var MIN_SLEEP_MS = 1;
var RETRY_MS = 30;          // when the position cannot be read yet (a clip that has just started)
var NOTE_EPS = 1e-6;        // beats
var BACK_TOL = 0.02;        // a position this far (beats) behind the last one is noise, not a jump
var WRAP_MAX = 0.5;         // beats a step may span across the loop end and still be a wrap
var JUMP_LOOKBACK = 0.5;    // after a jump back (relaunch), notes this far (beats) before it still count
var FIRST_LATE = 0.25;      // a clip first seen this far (beats) after its start was already running

function text(v) {
    return Array.isArray(v) ? v.join(" ") : String(v);
}

// What a LiveAPI call or get returned for a dictionary, as JSON text: the text itself, or when Max
// returned "dictionary <name>" (a Dict by name) that dictionary's JSON.
function jsonText(v) {
    var s = text(v);
    var m = /^dictionary\s+(\S+)/.exec(s);
    if (m) {
        try { return new Dict(m[1]).stringify(); } catch (e) { return s; }
    }
    return s;
}

// The notes of get_all_notes_extended ([{pitch, start_time, velocity, mute, ...}]) as the list the
// walk goes through: sorted by start, then pitch; muted notes and velocity 0 dropped. `pads` is null for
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

// Milliseconds until the next note start after `pos` (beats of clip time), at `tempo` bpm: null when
// there is none (no notes, or none that start before loopEnd). After the last note of the loop the next
// is the first at or after loopStart, through the wrap. Never less than MIN_SLEEP_MS, never more than
// MAX_SLEEP_BEATS: a longer wait is split so that a stale plan cannot last.
function planDelay(notes, loopStart, loopEnd, pos, tempo) {
    if (!notes.length || !(tempo > 0) || !(loopEnd > loopStart) || !(pos >= 0)) return null;
    var beats;
    var i = firstAfter(notes, pos);
    if (i < notes.length && notes[i].t < loopEnd) {
        beats = notes[i].t - pos;
    } else {
        var j = firstAfter(notes, loopStart - NOTE_EPS);
        if (j >= notes.length || notes[j].t >= loopEnd) return null;
        beats = Math.max(loopEnd - pos, 0) + (notes[j].t - loopStart);
    }
    return Math.max(Math.ceil(Math.min(beats, MAX_SLEEP_BEATS) * 60000 / tempo), MIN_SLEEP_MS);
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
    var s = jsonText(v);
    var m = /"display_name"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(s) || /display_name\s+(.+?)\s+identifier\b/.exec(s);
    return m ? m[1] : "";
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {
        prepareNotes: prepareNotes, notesDue: notesDue, firstPrev: firstPrev, planDelay: planDelay,
        parseRoute: parseRoute, routingName: routingName
    };
}

// ---- Following the clip ----------------------------------------------------------------------

var srcPath = null;         // "live_set tracks 36": the track whose playing clip is followed
var pads = null;            // the pitches to send; null: all
var srcApi = null;          // observer of the source track's playing_slot_index
var tempoApi = null;        // observer of the song's tempo
var routeApis = [];         // observers of this track's input routing
var clip = null;
var clipPath = "";
var clipApis = [];          // observers of the clip's notes, muted, loop_start, loop_end, playing_status
var followedSlot = -9;      // the slot of the clip being followed
var armed = false;          // the observers of a clip that has just been opened do nothing until it is read
var notes = [];
var loopStart = 0;
var loopEnd = 0;
var startMarker = 0;
var clipMuted = 0;
var prev = null;            // the last position handled; null: the clip has not been read yet
var tries = 0;
var songTempo = 0;
var transportPlaying = 0;
var fireTask = null;
var syncTask = null;
var syncPending = false;
var lastWarning = "";

function warn(msg) {
    if (msg === lastWarning) return;
    lastWarning = msg;
    post("kiln_tap [track " + track + " " + name + "]: " + msg + "\n");
}

// ---- Debug: what the note path does, over OSC (NOTES_DEBUG) ----
var debugSent = 0;
var aliveSent = false;

function listed() {
    return NOTES_FOR !== null && NOTES_FOR.indexOf(name) >= 0;
}

function dbg(stage, detail, always) {
    if (!NOTES_DEBUG || !(always || listed())) return;
    var d = String(detail).replace(/[^\x20-\x7e]/g, "?");
    outlet(0, "/kiln/debug", track, stage, d.length > 240 ? d.substring(0, 240) : d);
}

// plan and fire: at most DEBUG_MAX per clip, and one line to say so
function dbgFire(stage, detail) {
    if (!NOTES_DEBUG || !listed() || debugSent > DEBUG_MAX) return;
    if (++debugSent > DEBUG_MAX) dbg("plan", "capped at " + DEBUG_MAX + " messages for this clip");
    else dbg(stage, detail);
}

function fail(where, e) {
    var msg = where + ": " + (e && e.message !== undefined ? e.message : String(e)) + (e && e.lineNumber ? " (line " + e.lineNumber + ")" : "");
    post("kiln_tap [track " + track + " " + name + "]: error in " + msg + "\n");
    try { dbg("error", msg); } catch (e2) { /* nothing more to do */ }
}

// A Task or observer callback that reports its exception instead of losing it.
function safe(where, fn) {
    return function () {
        try {
            return fn.apply(this, arguments);
        } catch (e) {
            fail(where, e);
        }
    };
}

function num(v) {
    var a = [].concat(v);
    return a.length ? Number(a[0]) : NaN;
}

function notesEnabled() {
    return track >= 0 && track < 128 && (NOTES_FOR === null || NOTES_FOR.indexOf(name) >= 0);
}

function cancelFire() {
    if (fireTask !== null) fireTask.cancel();
}

function closeClip() {
    armed = false;
    followedSlot = -9;
    cancelFire();
    for (var i = 0; i < clipApis.length; i++) {
        try { clipApis[i].property = ""; } catch (e) { /* the clip is gone */ }
    }
    clipApis = [];
    clip = null;
    notes = [];
    prev = null;
}

function stopFollowing() {
    closeClip();
    if (srcApi !== null) {
        try { srcApi.property = ""; } catch (e) { /* the track is gone */ }
        srcApi = null;
    }
    if (tempoApi !== null) {
        try { tempoApi.property = ""; } catch (e) { /* nothing to undo */ }
        tempoApi = null;
    }
}

// The notes that can sound: the pitches of the pads (all when null), the beats from the first pass's
// start to the loop end. Live gives back only those, so a pad's list stays small.
function loadNotes() {
    var raw = [];
    var from = Math.min(startMarker, loopStart);
    var low = pads ? Math.min.apply(null, pads) : 0;
    var high = pads ? Math.max.apply(null, pads) : 127;
    var call = "get_notes_extended(" + [low, high - low + 1, from, loopEnd - from].join(", ") + ")";
    try {
        var got = clip.call("get_notes_extended", low, high - low + 1, from, loopEnd - from);
        dbg("notes-raw", call + " returned " + typeof got + (Array.isArray(got) ? " array" : "") + ": " + text(got).substring(0, 160));
        var parsed = JSON.parse(jsonText(got));
        raw = parsed && parsed.notes ? parsed.notes : [];
    } catch (e) {
        warn("cannot read the notes of " + clipPath);
        dbg("notes", call + " failed: " + (e && e.message !== undefined ? e.message : String(e)));
    }
    notes = prepareNotes(raw, pads);
    dbg("notes", call + " raw=" + raw.length + " kept=" + notes.length + " loop=" + loopStart + ".." + loopEnd + " start=" + startMarker + " pads=" + (pads ? pads.join(",") : "all"));
}

// Observes one property of the clip being followed; a callback that outlives its clip, or comes
// before the clip has been read, does nothing.
function observeClip(property, fn) {
    var owner = clip;
    var run = safe("observer " + property, fn);
    try {
        var api = new LiveAPI(function (args) {
            if (owner !== clip || !armed || String(args[0]) !== property) return;
            run(args);
        }, clipPath);
        api.property = property;
        clipApis.push(api);
    } catch (e) {
        fail("observeClip " + property, e);  // one observer that cannot be made must not stop the others
    }
}

// The clip's notes or loop changed: read them again and carry on from where the clip is, sending
// nothing for the time between (a note edited into the past is not played late).
function reread() {
    loadNotes();
    fire(false);
}

// The source track's playing clip changed: follow the new one, or stop.
function follow(slot) {
    if (slot === followedSlot && clip !== null) return;  // already on it: the same slot twice (initial read and callback)
    closeClip();
    if (!(slot >= 0)) {  // -1 nothing playing, -2 stopped
        dbg("slot", "no clip to follow: slot " + slot);
        return;
    }
    var base = srcApi !== null && srcApi.unquotedpath ? String(srcApi.unquotedpath) : srcPath;
    clipPath = base + " clip_slots " + slot + " clip";
    var api = new LiveAPI(null, clipPath);
    if (String(api.id) === "0") {
        dbg("slot", "no clip at " + clipPath + " (id 0)");
        return;
    }
    dbg("slot", "following " + clipPath + " (src " + srcPath + ", unquotedpath " + (srcApi !== null ? String(srcApi.unquotedpath) : "none") + ")");
    followedSlot = slot;
    debugSent = 0;
    clip = api;
    loopStart = num(clip.get("loop_start"));
    loopEnd = num(clip.get("loop_end"));
    startMarker = num(clip.get("start_marker"));
    clipMuted = num(clip.get("muted")) ? 1 : 0;
    loadNotes();
    observeClip("notes", reread);
    observeClip("loop_start", function (args) { loopStart = Number(args[1]); reread(); });
    observeClip("loop_end", function (args) { loopEnd = Number(args[1]); reread(); });
    observeClip("muted", function (args) { clipMuted = Number(args[1]) ? 1 : 0; fire(false); });
    observeClip("playing_status", function () { fire(true); });  // a relaunch moves the position
    armed = true;
    tries = 0;
    fire(true);
}

function fireDue() {
    fire(true);
}

function retry() {
    dbgFire("plan", "position not usable yet (try " + tries + "): retry in " + RETRY_MS + " ms");
    if (++tries <= 20) fireTask.schedule(RETRY_MS);
}

// Reads the position once; sends the notes due up to it (when sendDue), then sets the Task for the next.
function fire(sendDue) {
    if (fireTask === null) fireTask = new Task(safe("fireDue", fireDue), this);
    fireTask.cancel();
    if (clip === null || !transportPlaying) {
        dbgFire("fire", "not firing: clip " + (clip === null ? "none" : "open") + ", transportPlaying=" + transportPlaying);
        prev = null;
        return;
    }
    var rawPos = clip.get("playing_position");
    var pos = num(rawPos);
    // A stopped clip reports 0: unless the clip has just started, that is not a position.
    if (!(pos >= 0) || (pos === 0 && prev !== null && prev > BACK_TOL)) {
        retry();
        return;
    }
    if (prev === null) {
        prev = firstPrev(startMarker, pos);
        if (prev === null) {
            retry();
            return;
        }
        sendDue = true;
    }
    tries = 0;
    if (sendDue) {
        if (!(pos < prev && prev - pos <= BACK_TOL)) {
            var due = notesDue(notes, loopStart, loopEnd, prev, pos, startMarker);
            dbgFire("fire", "pos=" + text(rawPos) + " prev=" + prev + " due=" + due.length + " of " + notes.length + (gate && !clipMuted ? "" : " (muted: sent none)"));
            prev = pos;
            if (gate && !clipMuted) {
                for (var i = 0; i < due.length; i++) outlet(0, "/kiln/note", track, due[i].pitch, due[i].vel);
            }
        }
    } else {
        prev = pos;
    }
    var ms = planDelay(notes, loopStart, loopEnd, pos, songTempo);
    dbgFire("plan", "pos=" + text(rawPos) + " tempo=" + songTempo + " delay=" + (ms === null ? "none (" + notes.length + " notes)" : ms + " ms"));
    if (ms !== null) fireTask.schedule(ms);
}

function setSource(path, padList) {
    stopFollowing();
    srcPath = path;
    pads = padList;
    if (path === null) return;
    var onSlot = safe("playing_slot_index callback", function (args) {
        dbg("slot", "callback args=" + text(args));
        if (api !== srcApi || String(args[0]) !== "playing_slot_index") return;
        follow(Number(args[1]));
    });
    var api = new LiveAPI(onSlot, path);
    srcApi = api;
    api.property = "playing_slot_index";
    var onTempo = safe("tempo callback", function (args) {
        if (song !== tempoApi || String(args[0]) !== "tempo") return;
        var t = Number(args[1]);
        if (!(t > 0) || Math.abs(t - songTempo) < 0.01) return;
        songTempo = t;
        if (clip !== null) fire(true);
    });
    var song = new LiveAPI(onTempo, "live_set");
    tempoApi = song;
    song.property = "tempo";
    // Live may not report the current value when the observer is set: read it, so that a clip already
    // playing at load is followed (follow ignores the slot it is already on).
    var now = num(api.get("playing_slot_index"));
    dbg("slot", "initial playing_slot_index=" + now);
    follow(now);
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

// An audio track takes its notes from the pad it is routed from: the first MIDI track named by its
// input routing type (the walk stops there), the chain named by its input routing channel.
function resolvePad(typeName, channelName) {
    var route = parseRoute(channelName);
    if (route === null) return null;  // not a chain of a rack: no notes, nothing to say
    var song = new LiveAPI(null, "live_set");
    for (var i = 0, n = song.getcount("tracks"); i < n; i++) {
        var t = new LiveAPI(null, "live_set tracks " + i);
        if (String(t.get("name")) !== typeName || !num(t.get("has_midi_input"))) continue;
        var p = padsOf("live_set tracks " + i, route);
        if (p !== null) return { path: "live_set tracks " + i, pads: p.pads };
        warn("no pad: " + typeName + " / " + channelName);
        return null;
    }
    warn("no MIDI track named " + typeName);
    return null;
}

// Chooses where this track's notes come from. Runs after load and when the routing changes.
// A MIDI effect that makes its own notes from the clip's (an arpeggiator plays many notes for one held chord, a note
// echo repeats them): on such a track the clip's notes are not what is heard, so the track sends no notes. Returns the
// class name of the first such device that is on, or "".
var NOTE_MAKERS = ["MidiArpeggiator", "MidiNoteEcho"];

function noteMaker(path) {
    var t = new LiveAPI(null, path);
    for (var d = 0, nd = t.getcount("devices"); d < nd; d++) {
        var dev = new LiveAPI(null, path + " devices " + d);
        var cls = String(dev.get("class_name"));
        if (NOTE_MAKERS.indexOf(cls) >= 0 && num(dev.get("is_active"))) return cls;
    }
    return "";
}

function syncSource() {
    syncPending = false;
    if (!notesEnabled()) {
        dbg("source", "not enabled: track " + track + " name '" + name + "'");
        return;
    }
    var parent = new LiveAPI(null, "this_device canonical_parent");
    if (num(parent.get("has_midi_input"))) {
        var maker = noteMaker("live_set tracks " + track);
        if (maker !== "") {  // the clip's notes are not the ones that sound: send none, Kiln finds the attacks in the audio
            dbg("source", "none: " + maker + " makes this track's notes");
            setSource(null, null);
            return;
        }
        dbg("source", "self: MIDI track, path live_set tracks " + track + ", every pitch");
        setSource("live_set tracks " + track, null);
        return;
    }
    var typeName = routingName(parent.get("input_routing_type"));
    var channelName = routingName(parent.get("input_routing_channel"));
    if (typeName === "") {
        warn("cannot read the input routing: " + text(parent.get("input_routing_type")));
        dbg("source", "none: cannot read the input routing: " + text(parent.get("input_routing_type")));
        setSource(null, null);
        return;
    }
    var found = resolvePad(typeName, channelName);
    dbg("source", found === null ? "none: type '" + typeName + "' channel '" + channelName + "'" : "pad: " + found.path + " pads " + (found.pads ? found.pads.join(",") : "all"));
    if (found === null) setSource(null, null);
    else setSource(found.path, found.pads);
}

// syncSource, soon, once however many things ask: `delay` ms (the first time, 50 ms per track).
function requestSync(delay) {
    if (syncPending) return;
    syncPending = true;
    if (syncTask === null) syncTask = new Task(safe("syncSource", syncSource), this);
    syncTask.schedule(delay);
}

// An audio track follows a pad, so its input routing is watched; a MIDI track needs no more than
// its own clips.
function watchNotes() {
    var parent = new LiveAPI(null, "this_device canonical_parent");
    var midi = parent.get("has_midi_input");
    dbg("init", "name='" + name + "' NOTES_FOR=" + (NOTES_FOR === null ? "null" : "[" + NOTES_FOR.join(",") + "]") +
        " enabled=" + notesEnabled() + " has_midi_input raw=" + text(midi) + " type=" + typeof midi + (Array.isArray(midi) ? " array" : ""), true);
    if (!notesEnabled()) return;
    requestSync(50 * track + 1);
    if (num(midi)) return;
    ["input_routing_type", "input_routing_channel"].forEach(function (property) {
        try {
            var onRoute = safe("routing callback", function (args) {
                if (String(args[0]) === property) requestSync(100);
            });
            var api = new LiveAPI(onRoute, "this_device canonical_parent");
            api.property = property;
            routeApis.push(api);
        } catch (e) {
            // not a track with an input routing
        }
    });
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
}

// Where Live is: the song position, the tempo, and whether it is playing.
function beat() {
    var song = new LiveAPI(null, "live_set");
    if (!song || !song.path) return;
    var at = Number(song.get("current_song_time"));
    var tempo = Number(song.get("tempo"));
    if (!(tempo > 0) || !(at >= 0)) return;
    songTempo = tempo;
    transportPlaying = Number(song.get("is_playing")) ? 1 : 0;
    outlet(0, "/kiln/beat", at, tempo, transportPlaying);
}

// Play and stop reach Kiln at once, not at the next second.
function watchTransport() {
    var api = new LiveAPI(function (args) {
        if (String(args[0]) !== "is_playing") return;
        beat();
        try {
            if (srcApi !== null) follow(transportPlaying ? num(srcApi.get("playing_slot_index")) : -2);
        } catch (e) {
            fail("transport callback", e);
        }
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
    if (NOTES_DEBUG && !aliveSent && track >= 0) {
        aliveSent = true;
        dbg("alive", "NOTES_FOR=" + (NOTES_FOR === null ? "null" : "[" + NOTES_FOR.join(",") + "]") + " name='" + name + "'", true);
    }
    if (watchers.length === 0 && track >= 0 && track !== 255) {
        watch("mute");
        watch("muted_via_solo");
        if (track < 128) watchScene();
        if (track < 128) watchQueued();
        watchTransport();
        try {
            watchNotes();
        } catch (e) {
            fail("watchNotes", e);
        }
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

// The packet, built once: [outlet 0, address, track, level, b0..b23]
var packet = [0, "/kiln/meter", 0, 0];
for (var k = 0; k < NBANDS; k++) packet.push(0);

// The packet: the level, gated, then the bands, gated; the bands hold what band() last set.
function sendPacket(v) {
    packet[2] = track;
    packet[3] = clamp01(v) * gate;
    for (var i = 0; i < NBANDS; i++) packet[4 + i] = bands[i] * gate;
    outlet.apply(this, packet);
}

// The level from the whole signal's peakamp~ is the packet clock: one packet per 16 ms.
function level(v) {
    if (track < 0) {  // not initialised yet, or the script was reloaded: find the track now
        init();
        if (track < 0) return;
    }
    sendPacket(v);
}

// The whole packet in one message: `meter <level> <b0..b23>`, the bands as the peakamp~ objects gave
// them. Does what band() x24 and level() did, with one call into the script instead of 25.
function meter(v) {
    if (track < 0) {  // as level()
        init();
        if (track < 0) return;
    }
    for (var i = 0; i < NBANDS; i++) bands[i] = clamp01(arguments[1 + i] * BAND_GAIN[i]);
    sendPacket(v);
}
