// kiln_tap.js: the brain of the Kiln Tap Max for Live device (one per track).
//
// The patcher splits the track's audio into 24 log-spaced bands, takes each band's peak over
// 16 ms (peakamp~) and the whole signal's peak, and sends them here. This script tells
// Kiln, over the udpsend next to it, what the track is and how loud it is:
//
//   /kiln/meter <track:int> <level:float> <b0..b23:float>   every 16 ms: linear 0..1, peak-held
//   /kiln/track <track:int> <name:str> <r:float> <g:float> <b:float>   at load, and every second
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
var TRACK_EVERY_MS = 1000;

var bands = [];
for (var i = 0; i < NBANDS; i++) bands.push(0);
var track = -1;
var name = "";
var rgb = [0.5, 0.5, 0.5];
var refreshTask = null;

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
}

function init() {
    refresh();
    if (refreshTask === null) {
        refreshTask = new Task(refresh, this);
        refreshTask.interval = TRACK_EVERY_MS;
        refreshTask.repeat();
    }
}

function band(i, v) {
    if (i >= 0 && i < NBANDS) bands[i] = clamp01(v);
}

// The level from the whole signal's peakamp~ is the packet clock: one packet per 16 ms.
function level(v) {
    if (track < 0) return;
    var packet = [0, "/kiln/meter", track, clamp01(v)];
    for (var i = 0; i < NBANDS; i++) packet.push(bands[i]);
    outlet.apply(this, packet);
}
