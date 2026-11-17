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
    outlet(0, "/kiln/beat", at, tempo, Number(song.get("is_playing")) ? 1 : 0);
}

// Play and stop reach Kiln at once, not at the next second.
function watchTransport() {
    var api = new LiveAPI(function (args) {
        if (String(args[0]) === "is_playing") beat();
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
