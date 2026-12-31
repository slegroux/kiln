# Changelog

All notable changes to Kiln are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Kiln uses
[semantic versioning](https://semver.org/) (before 1.0, a minor version may break the API).

## [Unreleased]

## [0.7.0] - 2026-12-30

A sketch can be edited while it runs.

### Added

- `kiln.run(app, reload=True)`, to edit a sketch while it runs. Save its file, a module of yours it
  imports or a shader file it loaded, and the open window goes on with the new code, with everything
  on `self` kept. An edit that fails is printed and undone. `setup` does not run again: a new
  method, `App.reloaded()`, runs after each edit.

## [0.6.0] - 2026-12-30

For shows: a sketch that goes on after an error, keeps the screen awake, and hears a MIDI device that
comes back.

### Added

- `kiln.run(app, keep_running=True)`, for a show or a piece left alone in a room. An error in
  `update`, `draw` or a callback is printed, once, and the sketch goes on; after an error in `draw`
  the last good picture stays on screen. The display does not go to sleep. It is off by default: a
  mistake then ends the sketch, as before.
- `kiln.window.cursor = False` hides the mouse pointer over the window.

### Fixed

- A MIDI device unplugged while a sketch runs works again once it is back; before, its `MidiInput` or
  `MidiOutput` stayed open and silent. When an input goes, the notes and the pedal it held are let go.
- Kiln Tap sends the notes of a scene launched while Live is stopped. They were often missing until the
  next scene. To get the fix, run `python3 devices/kiln_tap/build.py`, then delete the device on each
  track and add it again.

## [0.5.1] - 2026-12-29

Errors that say what to write, a 1 MB install, and Python 3.14.

### Added

- Python 3.14 is supported: the tests run on it.

### Fixed

- On Python 3.14, an agent's step that took the square root or the logarithm of a negative number
  before failing was reported without saying that compiled code goes on with nan there.

### Changed

- Simple mistakes get an error that says what to write: a name Kiln does not have (`kiln.width`:
  "use kiln.window.width"), `kiln.run(Sketch)` without the `()`, and `note_on("C4")` or `play("C4")` on
  a synth.
- The docs install the release's own file, 1 MB, in place of the whole repository, over 170 MB.
- `kiln.run(app, frames=...)` draws on while its window is minimised, so a scripted run always ends.
  Without `frames` a minimised sketch still pauses.

## [0.5.0] - 2026-12-28

A monitor for an Ableton Live Set, and films that fade out, with mono sound at full loudness.

### Added

- `kiln.film(..., fade=2)` fades the picture and the sound out over the film's last seconds.
- `examples/12_live_monitor.py`: every track of an Ableton Live Set at a glance (level, hits, notes,
  spectrum, scenes and bars) and whether the stream is healthy. With `--forward` it shares the stream
  with the sketch that draws the show.

### Fixed

- `kiln.film`: a mono sound file came out 3 dB too quiet.

## [0.4.1] - 2026-12-28

The guide for coding agents comes with Kiln, and the docs' install lines are right.

### Changed

- The guide for coding agents, `llms.txt`, is installed with Kiln, beside `kiln/__init__.py`, so an agent
  reads the one for the version it runs. It now covers sliders, Ableton Live, MIDI, OSC and the camera.

## [0.4.0] - 2026-12-27

A sketch can be filmed: one call writes an .mp4 with its sound.

### Added

- `kiln.film(app, "show.mp4", seconds=90)` films a sketch: every frame drawn, with the sound Kiln makes
  or a sound file under it (`sound=`, `sound_at=`), whole or from a later moment (`start=`). A recorded
  Ableton Live take films the same way, without Live. It needs the `video` extra.

## [0.3.1] - 2026-12-27

For sketches that follow Ableton Live: a scene launch counts once, and the device that Kiln listens to
is now in the repository.

### Added

- Kiln Tap, the Max for Live device that sends a track's level, bands, notes and scenes to
  `kiln.live.Set`, is in `devices/kiln_tap`. From a clone, `python3 devices/kiln_tap/build.py` puts it in
  Live's User Library.

### Fixed

- `kiln.live.Set.scene_changed` is true once per launch. Every track's device announces the scene, up
  to 0.17 s apart in a Set of 29 devices, and one launch read as several.

## [0.3.0] - 2026-12-27

Kiln goes 3D: a camera, shapes lit by a room, metal, soft shadows and models from files. It listens
to a Live Set, MIDI and OSC, and plays sounds built after classic synths. It draws video, the webcam
and post effects, and grows whole colonies of agents. A minor version may break your sketch: read
Changed and Removed below before you update.

Agents are written as a class: one agent's fields and its `step` in plain Python, which Kiln
runs for every agent, compiled. It is the way to write agent behaviour in Kiln: the Agents
tutorial teaches it, and examples 16, 17 and 30 and the showcase's agents panel use it.

### Added

- `kiln.sound.offline.reset`: back to silence at time 0, so a render does not depend on what played
  before it. `offline.render` and `offline.rendering` are now in the reference too.
- A `Sequencer` plays a `kiln.Sample`: `seq.pattern(clap, "....x...")` starts the file on each hit and
  lets it ring to its end, and `seq.ramp` moves its `volume`, `speed` or `pan`.
- `Sequencer.next_step`: the first step that a change to a pattern can still reach.
- `kiln.testing.run_frames`: runs a sketch without drawing it, to keep its sound or test what its
  `update` does. It takes `render_frames`' scripted input, and is faster by the time drawing takes.
- The tutorial "Realistic light and models": a room to light the scene, metal and roughness, soft
  shadows, models from files, and MuJoCo or Pymunk to move things.
- `agents.wander(..., dt=)`: give the step's `dt` and headings spread as fast per second at any step
  rate. Without it, or at 60 Hz, the push is as before.
- A docs page, How Kiln works: the parts, the steps of a frame, and one note followed from Ableton to
  the screen.
- Example 46, `46_chess.py`: chess pieces from a glTF file fall on a mirrored marble board, moved by
  MuJoCo, which only the example needs.
- Under `kiln.environment`, corners and the places where shapes touch get less of the room's
  light.
- Many turned copies in one draw call: `model.draw(xyz, turn=)` and `kiln.boxes(xyz, size, turn=)`,
  with a quaternion `(w, x, y, z)` for each, as physics engines give them.
- `kiln.Model("king.glb")` loads a 3D model from a glTF file (.glb or .gltf) with its colours,
  pictures, bumps and materials, and `model.draw()` draws it inside `with camera:`.
- Shadows in 3D: `kiln.light(..., shadow=0.3)` makes the shapes, meshes and Vbos of a `with
  camera:` block cast shadows on each other, from sharp at 0 to very soft at 1, softer the
  farther they fall, with or without an environment. Without it there are none, as before.
- Realistic light in 3D: `kiln.environment("studio")`, or a `.hdr` picture of your own, lights the
  shapes of a `with camera:` block by the room around them, and `kiln.material(metal=, rough=)`
  says what they are made of. `kiln.light` adds its light on top. Without an environment nothing
  changes.
- `llms.txt`, one page for coding agents: the shape of a sketch, how to render and look at it,
  the calls that cover most pieces and the mistakes to avoid. A test runs every example on it.
- `kiln.window.fx` and `fbo.fx` take your own `kiln.Shader` beside `Bloom` and `Trails`, in any
  order: its `shade` runs over the whole frame, `m.color` is the frame's pixel, and a `uniform
  sampler2D frame;` reads the frame anywhere else, for a shift, a blur or a bend.
- A `Field` passed to an agent class's `run` is read in its `step` with the same words as
  outside it: `food.sample(self.pos)`, a number (an array of one per channel), and `gx, gy =
  food.gradient(self.pos)`, at the agent's position or any point, compiled, on any number of
  cores, and in a tree's leaves. Example 23's grazers look for moss in their step.
- `agents.sniff(self, trail, angle, reach, turn)`, `agents.blocked(self, walls, dt)` and
  `agents.primordial(self, radius, alpha, beta)` in a class's step give this agent's new velocity,
  `(vx, vy)`, as their array forms give its row: `self.vel = agents.sniff(...)`. `sniff`'s coin
  is the agent's own random number, so a tie may turn the other way from the array form's.
- `trail.deposit(self.pos, amount)` in a class's step, on a `Field` passed to `run`: each agent's
  deposit is recorded, and `run` adds them all after the agents have stepped, in agent order, so
  the field is what `Field.deposit` of the recorded points gives, the same on one core or all, and
  the step stays on all cores. Reads in the step see the field as the run found it. Example 42's
  mould is a class, `Mould`, whose step sniffs, moves and deposits: 10.6 ms a step at 400,000
  agents against 16.2 ms for the array calls. `Field.deposit` runs the same compiled pass, which
  finds each position's cells itself: half the time at 400,000 points, the same field to the bit.
- `got = food.take(self.pos, bite)` in a class's step, on a `Field` passed to `run`: each agent
  gets what `Field.take` would give it if it were called once with every agent's point and ask,
  to the bit, on one core, all cores or `debug=True`. Kiln runs the step in two halves around the
  take, carrying the agent's locals and random numbers across it; the field loses what was taken
  after the whole step, before its deposits. A step takes once from a field, on a line of its own
  at its top level (`got = food.take(...)`, `self.energy += GAIN * food.take(...)`); Kiln's error
  names the line of a take it can't split at.
- A step takes from several fields at once, on consecutive lines: `air = oxygen.take(self.pos,
  BREATH)` then `got = nutrient.take(self.pos, BITE)`, each field shared out as its own
  `Field.take` would. `Field.take` runs the same compiled share: 0.6 ms at 100,000 agents
  where it took 1.2 ms, the same grants and field to the bit. The first `Field.take` or
  `Field.deposit` in a process loads numba, about 0.2 s once.
- The Agents tutorial's section "Fields in a step": a class that reads (`gradient`), eats (`take`)
  and marks (`deposit`) a `Field` passed to `run`, and the rules that make the result the same on
  any number of cores. The Living patterns, Biome and Ecosystems tutorials write their species as
  classes, and "How Kiln models agents" says what is still outside a step.
- The tutorial "Living patterns": `agents.sniff`, `agents.primordial`, `agents.blocked` and `agents.heard`
  one at a time, each with its rule, what each parameter does to the pattern, a small run, the pitfalls
  and the paper.
- The tutorial "How Kiln models agents": one object per agent, one array per field and a class
  over arrays side by side; what goes in a `step` and what is a call on the world; `Field` and
  `FlowField`; direct sensing, fields and messages; and what a step can do with a field and what is still
  outside it.
- Example 45, `45_biome.py`, and the Biome tutorial: a slime mould, three flocks of boids, primordial
  particles and termites share nutrient, oxygen, scent and wall fields and meet only through them.
  The particles make the nutrient, the mould and the boids eat it, the boids breathe the oxygen, the
  termites close the ground, and spike trains nudge. `--bench` prints what each species costs a step.
- `agents.blocked(pop, walls, dt, below=0.5)`: the velocities that keep each agent out of the cells
  of a `Field` of permeability that are walls (under `below`), for `pop.vel[:] = agents.blocked(
  pop, walls, dt)` before `pop.step`. An agent about to enter a wall slides along it, dropping the
  blocked axis's component, and stops only in a corner; one already inside a wall keeps its
  velocity so it can walk out. Example 44 has termites closing the ground under them, and a crowd
  that routes round what they build.
- `agents.heard(times, t, n, hold)`: each agent gets a level, 0 to 1, from an event train: agent
  `i` reads train `i % k` of `times`, and its level is 1 at the train's latest event at or
  before `t` and falls as `exp(-(t - last) / hold)`, 0 before the first. It is `kiln.react.Pulse`
  in its per-agent form, for recorded or generated spike trains, and a rule of time like a
  `Rhythm`: the same `t` gives the same levels at any frame rate.
- `agents.primordial(pop, radius, alpha, beta)`: each agent turns by `alpha`
  plus `beta` for every neighbour within `radius`, toward the side of its heading that holds fewer of them, by
  the motion law of Schmickl, Stefanec and Crailsheim's primordial particle systems (2016). It
  returns the new velocities, speeds kept, so `pop.vel[:] = agents.primordial(...)`. Example 43
  runs the paper's regime: a soup of identical particles that gathers into colonies.
- `agents.sniff(pop, field, angle, reach, turn, rng)`: each agent samples a `Field` at three
  points ahead of it (left, centre, right) and turns toward the strongest, by Jones's rule for
  Physarum (2010), in one compiled pass on all cores. It returns the new velocities, speeds
  kept, so `pop.vel[:] = agents.sniff(...)`. Example 42 grows a transport network with 400,000
  agents, and `--bench` times its step at 100,000 to a million.
- A Live Set in a sketch: `kiln.live.Set(port=7400)` listens for the OSC that a device on each
  Ableton track sends (`/kiln/track` with a name and colour, `/kiln/meter` with a level and 24
  log-spaced frequency bands, each the peak over the packet interval, 62.5 packets a second,
  and `/kiln/beat` with the position, tempo and play state), and `set.update(kiln.clock.dt)` in
  `update` takes what arrived. `set.tracks` lists a `kiln.live.Track` for every track that has
  sent anything, in track order, each with a `name`, a `color`, a smoothed `level` and `bands`,
  the `centroid` of the energy, an `onset` that jumps to the strength of a hit and falls from
  there, and `present`, which is `True` from the track's first meter, turns `False` after 2 s
  without one and `True` again, on the same `Track`, when it returns. A hit is found in the
  log-compressed bands by log-filtered spectral flux, a max filter over neighbouring bands, a
  local-maximum test and an adaptive threshold: a pad's tremolo or vibrato of moderate depth
  gives none, a crescendo that is linear in amplitude gives one (a fast riser that is linear
  in dB can still give a few hits), and the decision holds down to about 20 dB above the
  noise floor (the bands are in units where a full-scale tone at a band's centre reads 1); a
  quiet track near the floor stops finding hits, and there is no automatic gain control yet.
  Messages with an unknown address or arguments that do not fit are ignored and counted in
  `set.ignored`. The packets are the clock: a stream gives the same tracks to the last bit
  however its packets fall into frames, so a recording replays exactly: `set.record("run.jsonl")`
  writes what a running set receives (one `[seconds, address, args]` JSON array per line), and
  `kiln.live.Set.replay("run.jsonl")` is a set that plays the file back from `update(dt)`, with
  no socket and no Ableton, giving the same tracks to the last bit when stepped with the same
  `dt` (frames at least 0.1 ms apart); a replayed set refuses `record`; at the end of the file it goes quiet, as when Live stops.
  Notes and scenes: `/kiln/note <track> <pitch> <velocity>` (a note-on, ints) makes the track's
  `onset` jump to 1 and sets its `pitch` and `velocity`, and from its first note on the track
  finds no onsets in its bands until it is another track (it leaves for 2 s, or `/kiln/track` gives
  its index a new name: then it finds hits in its bands again until a note arrives; a track that never sends a note is unchanged); `track.notes`
  holds every `kiln.live.Note(pitch, velocity)` the last `update` took, so a chord or sixteenths
  at a low frame rate lose none. To react to a hit on any track, loop over `track.hits`: a tuple
  with the strength (0 to 1) of each hit the last `update` took, in order, for a track whose hits
  are found in its bands (the strength `onset` jumps to) and for one that sends notes (one for
  each note-on, its velocity); `onset` is a pulse to draw with, and a threshold on it or a test
  for a jump misses ghost notes and counts fast patterns twice. `/kiln/scene <index> <name>` sets `set.scene` and
  `set.scene_name`, and `set.scene_changed` is true for the `update` that took it.
  `/kiln/queued <index> <beats>`, sent when a scene is clicked and waits for its launch quantization,
  sets `set.queued` (the scene's index, `None` when none is on its way) and `set.queued_in` (seconds to
  its start, `beats * 60 / tempo` at the first message, counting down in `update`; repeats from the
  other devices do not restart it); `set.queued_changed` is true for the `update` that took a new
  index, and `queued` clears in the `update` that takes `/kiln/scene`, or 2 s after its time came.
- Neural cellular automata: `kiln.NCA(width, height, model)` steps a grid of cells by a small learned
  rule as shaders, on a torus (so what it grows tiles and scrolls without a seam), and
  `kiln.NCAModel` is the rule, the micro NCA of arXiv 2111.13545: a 3x3 filter for each channel
  and `4C^2 + C` numbers (68 for 4 channels, 588 for 12). `step(n)`, `reset(seed)`, `draw` (the first
  three channels), `texture` and `textures` to sample in your own shader, and `read` for numpy.
  `NCAModel.load` and `save` an `.npz`, `random` makes a rule for tests, and `reference_step` is the
  same rule in numpy. Kiln ships no trained rule and trains nothing. The GPGPU tutorial has a
  section on it.
- OSC in and out: `kiln.OscReceiver(port)` listens on a UDP port and `kiln.OscSender(host, port)`
  sends, with no dependency (the OSC 1.0 codec is in `kiln.osc`, `encode` and `decode`): ints,
  32-bit floats, strings and blobs, and bundles of messages and bundles. A receiver's thread
  decodes each packet and hands its messages to `kiln.call_soon`, so they land in its mailbox at
  the start of a frame, after the window's mouse and keyboard callbacks and before scripted
  events and `update`, in the order they were sent:
  `for message in receiver:` reads them (`message.address`, `message.args`), or
  `has_waiting_messages()` and `get_next_message()`. A flood cannot stall a frame: at most 1024
  messages land per frame and a receiver holds at most 8192 waiting (4096 decoded, 4096 unread),
  past which the oldest are dropped and counted in `receiver.dropped`; a packet that is not OSC,
  or has a type tag other than `i`, `f`, `s` and `b`, is counted in `receiver.malformed`. A
  receiver listens on `127.0.0.1` unless asked for `"0.0.0.0"`; receivers and senders close
  when the sketch ends. The OSC tutorial and `examples/15_osc.py` teach it.
- 3D: `kiln.Camera` and `with cam:`. Inside the block `kiln.box`, `sphere`, `plane` and
  `cylinder` draw lit, depth-sorted, anti-aliased shapes (4x multisampling), under one
  directional light that is on by default (`kiln.light(x, y, z, color=, ambient=)`, and
  `kiln.light(None)` for flat colour). `translate`, `rotate(angle, axis=(x, y, z))` and `scale`
  work in three dimensions and `with kiln.transform():` saves them; a bound texture
  (`with image.texture:`, or an Fbo's) wraps the shapes; `Mesh.draw` and `Vbo.draw` take the
  transform and the light, and a raw shader gets the camera's model-view-projection matrix.
  `kiln.boxes` and `kiln.spheres` draw thousands from numpy arrays in one call, and `kiln.line`
  (six numbers) and `kiln.lines` (two (n, 3) arrays) draw lines in space, `stroke(width=)` points
  wide on screen at any distance. `Camera(orbit=True)` lets the left-button drag orbit the view
  and the scroll wheel dolly it, and `Camera.world_to_screen(x, y, z)` gives the screen point to
  put a 2D label at. A camera also works inside `with fbo:`. Each `with cam:` block is a layer:
  2D drawn before it is under, 2D drawn after is over, and a later block draws over an earlier
  one, with depth sorting among the shapes of one block. Inside a camera `reset_matrix`,
  `apply_matrix` and `current_matrix` take and return 4x4 matrices, and `Mesh` and `Vbo` draw
  from both sides, as `plane` does. A sketch without a camera makes no 3D images or pipelines and
  draws as before. There is one light, no shadows and no 2D shapes inside a camera; transparent
  shapes blend in draw order. The 3D tutorial and `examples/29_3d.py` teach it.
- Post effects: `kiln.window.fx = [kiln.Bloom()]` runs the finished frame through a list of
  effects, in order, between the sketch's canvas and the window. `kiln.Bloom(threshold, radius,
  strength)` is the first: the part of the frame brighter than `threshold` is blurred by `radius`
  points (a Gaussian, so the look is the same on a Retina display) and added back at `strength`.
  `save_screen`, `render_frames` and the frames given to `on_frame` have the effects applied;
  the Gui panels draw after them and are not processed; `Image.grab_screen` reads the frame
  without them. With `fx` empty, the default, nothing is allocated and nothing is drawn
  differently.
- Motion trails: `kiln.window.fx = [kiln.Trails(0.9)]` keeps what moved as a fading copy, with the
  automatic background left on. Each frame the last output is faded by `decay` towards the
  background colour and the frame is kept where it differs from the background more than the
  faded history does (the brighter on black, the darker on white), so light drawn additively
  every frame does not pile up (on a float Fbo, values above 1 stay above 1). The background
  itself is never trailed: one that changes is the new colour at once, and a static picture keeps every pixel the window stores. `decay` is per frame. A trail reaches the background exactly,
  `fx = []` or taking `Trails` out of the list starts clean, and its place in the list decides
  whether a later `Bloom` glows the trails or the trails fade the glow.
- Effects on an Fbo: `fbo.fx = [kiln.Bloom(), kiln.Trails()]`, the same list as `kiln.window.fx`
  with the same checks. At the end of each `with fbo:` block the effects run over what the Fbo
  holds, and `draw`, `texture` and `read` show the result while the Fbo keeps its own pixels
  underneath, so the next block draws on them and not on the glow. `Trails` steps once per
  block (`fbo.clear()` is not one, and a block that raises is not either), so one block per frame is
  the cheap way to use it. Inside its own block `fbo.read()` returns what was drawn so far, without
  the effects. One effect can sit in the window's list and in Fbos' lists, each with its own history.
  An Fbo with no `fx` makes nothing and draws as before.
  `examples/40_post.py`: four hundred fireflies on black, with keys `b` and `t` to switch the glow and
  the trails; the Post effects reference page and the Offscreen drawing tutorial teach the list.

- `SoundStream.stats`: a frozen `StreamStats` of what the audio thread counted, `underruns`,
  `steals`, `budget_fades`, `queue_dropped` and `buffers`, to tell a dropout from a note that
  never fired. `underruns` and `buffers` start again when the stream opens or starts; the rest
  count since Kiln was imported.
- Notebooks and dialogs: `kiln.show(Sketch, at=[...])` renders stills in a warm worker process and
  returns a strip, `kiln.sweep(Sketch, radius=[20, 40, 80], at=[1])` a labelled contact sheet,
  `kiln.listen(Sketch, seconds=4)` the sketch's sound for the cell to play, and
  `kiln.launch(Sketch)` the sketch in its own window with a handle: `h.params.radius = 90`
  reaches the running sketch's `Parameter`, a change in the Gui panel comes back, and
  `h.snapshot()` reads the frame and every value. Each result carries what made it
  (`.params`, `.seed`, `.t`, `.code`) and a caption under the image; launching a sketch again
  replaces its window and keeps the values. `show` and `sweep` render the sound a sketch
  draws from. It needs the new `notebook` extra (`pip install "kiln-gl[sound,notebook]"`), and
  `import kiln` does not load it. The Design in Dandelion tutorial walks through it.
- Juno-60 sound: four parts built from the Juno-60's circuits and published DSP papers, which
  the `"juno"` and `"sfc60"` panels now use. `filter_type="ir3109"` is the IR3109 four-pole
  filter with the BA662 resonance: the passband stays at unity as resonance rises, and it
  self-oscillates from about 0.89. `osc1_model="dco"` is the Juno's DCO: a reset ramp, a
  comparator pulse (width 0.5 to 0.95) and a flip-flop sub, with no drift. `env_model="juno"`
  gives RC envelope segments, the attack aiming past its peak; on the SFC-60's faders attack
  runs 1 ms to 3 s, decay and release 2 ms to 12 s. `kiln.Chorus(mode="I" | "II" | "I+II")`
  is a bucket-brigade chorus between 5th-order filters near 6.5 and 8.8 kHz; the default,
  `mode="free"`, is the old chorus. Every default keeps the old sound bit-identical.
- SFC-60 faceplate: `kiln.SynthPanel(synth, model="sfc60", scale=...)` draws the SoundForce
  SFC-60 as its front plate, 53 faders, buttons and lamps, bound to a Juno-style `Synth`;
  `panel.faceplate` is the plate. `panel.map(kiln.MidiInput("SFC-60"))` uses its own CC map.
  The LFO SYNC and MAN, POLY and some arpeggiator buttons are greyed out. The Classic synths
  tutorial has a section, and example 38 shows it at the screen's size.
- Synth: `transpose` (semitones), `tune` (+-1 semitone), `bend_range` (0 to 48 semitones, the
  default stays 2), `velocity_sensitivity` (0 to 1, default 1), `lfo_mode` (`"key"` or
  `"free"`: one LFO under all notes) and `lfo_delay` (0 to 5 s fade-in). Every default keeps
  the old sound bit-identical. `Synth.play`'s `bend_range` now defaults to the Synth's own.
  The chorus has an I+II setting. A sound-side `Arpeggiator` (`kiln.sound.arpeggiator`) drives
  the plate's buttons; it is not in the public API yet.
- Synth panel: `kiln.SynthPanel(synth, model="juno")` puts a whole `Synth` on screen as knobs,
  choices and toggles, each bound to the sound, with a preset button per `kiln.sound.PRESETS`
  entry, a keyboard, and a scope and spectrum. `model` picks the layout: `"all"`, `"moog"`,
  `"juno"`, `"prophet"` or `"obx"`; `panel.model = "moog"` rebuilds it in place.
  `panel.map(kiln.MidiInput("SFC-60"))` maps a controller onto the knobs (built in for the
  SFC-60), or learns: touch a knob, then move a controller. Use `panel.map`, not `Synth.map`,
  so the knobs follow the controller. The Classic synths tutorial has a section, and example 39
  plays with it.
- Classic synths: `Synth` can now build the sounds of the Minimoog, Juno-60, Prophet-5 and OB-X
  families, in their style. A third oscillator (`osc3_wave`, `osc3_level`, `osc3_detune`,
  `osc3_track`), `osc1_octave`, `osc2_octave` and `osc3_octave` (-2 to +2), and mixed waves
  (`"saw+pulse"`, plus `"tri_saw"` and `"reverse_saw"`). Hard `sync`, band-limited, and the
  Poly-Mod routes `osc2_to_osc1`, `osc2_to_pwm`, `osc2_to_cutoff`, `filter_env_to_osc1`,
  `filter_env_to_pwm`, `osc3_to_pitch` and `osc3_to_cutoff`. `unison`, `unison_detune` and
  `unison_spread`, and `tolerance` (each voice gets its own small errors). New filters:
  `filter_type` gains `"notch"` and `"lp24"`, and there is a `highpass`. `amp_source` (`"amp"`,
  `"filter"` or `"gate"`) picks what shapes the loudness. `kiln.Synth(preset="mono_bass")` and
  `kiln.sound.PRESETS` give eight patches in the classics' style. A patch that costs more per
  voice (unison, sync, the routes, `lp24`) holds fewer notes, within the same 16-voice budget.
  The Classic synths tutorial builds each sound step by step.
- MIDI: `kiln.MidiInput`, `MidiMessage`, `MidiOutput` and `MidiClock`, with `kiln.midi.inputs()` and
  `outputs()`, over python-rtmidi (the `midi` extra: `pip install "kiln-gl[midi]"`; nothing loads
  until a port is listed or opened). `App.midi_received(message)` gets every message on the main
  thread, in order; an input keeps `cc`, `notes` and `bend`. `Synth.play(input)` plays a synth from
  a keyboard from the MIDI thread, without waiting for a frame, with pitch bend; `Synth.map(input,
  {cc: setting})` turns knobs into settings, with MIDI learn (`map(input, "cutoff")`, `map(input)`)
  and a taper on times and detune. `MidiOutput` sends notes, controllers, bend and program changes,
  to a port or a virtual one (Ableton over the IAC Driver); `MidiClock(output)` leads at a steady
  tempo from a thread of its own, `MidiClock(input)` follows. The MIDI tutorial, examples 35 and 36,
  and `KILN_MIDI_BACKEND=fake` (a backend with no hardware) go with it.
- `kiln.window.pixel_size`: the window's size in pixels, twice `size` on Retina, to allocate an
  `Fbo` that covers the window without blurring.
- `agents.Agent`: a subclass declares its fields with types (`energy: float = 1.5`) and a
  `step(self, ...)` for one agent. `Cls.population(n, ...)` makes a `Population` with those
  fields, and `Cls.run(pop, ...)` runs every agent's step, compiled with numba and kept on
  disk, on all cores once a run costs about 0.25 ms on one (uncached where numba has nowhere to
  keep it, as for a marimo cell; a cache set up wrong, such as a bad `NUMBA_CACHE_LOCATOR_CLASSES`, is
  raised). Mistakes are reported on the step's own line where Kiln is sure which line the
  run met; after the agent has written its fields, or in a step that draws from Python's or
  numpy's generators, the error comes without a line and points to `debug=True`, which runs
  the step as plain Python. A local that is set under an `if`, `while` or `for` that depends
  on the agent, or left unset by a constant test, and read after it, is
  refused on that line, compiled or not, since an agent's step there would read the agent
  before's value. `for other in self.neighbours` loops over the neighbours `pop.sense` found.
  The step, a tree's leaves and their halt hooks are written in the class's body.
- Steering in a step: the steering functions called with `self`,
  `fx, fy = agents.seek(self, target, max_speed)`, give this agent's force. Called with a
  population, they still give every agent's.
- Random numbers per agent: `self.random()`, `self.normal(mu, sigma)` and
  `agents.wander(self, strength)` draw from the generator passed to
  `run(pop, ..., rng=rng)`, so the same seed gives the same agents on one core or all.
- Class trees: a class's `tree` of `agents.Sequence` and `agents.Selector` over its own
  methods marked `@agents.leaf` and `@agents.condition` (`agents.SUCCESS`, `FAILURE`,
  `RUNNING`), with memory, `halt` hooks, `kinds` and `agents.is_kind`. `run` ticks each
  agent's tree, then runs its step: the tree decides, the step moves.
  `Cls.tree_view(pop)` gives an `agents.TreeView`: the tree's `nodes`, `counts` and
  `draw(x, y)` panel.
- `intent = ("goal_x", ...)` in a class names its intent fields, and
  `self.intent_age("goal_x")` reads an agent's age of the last write.
- `Sequencer.heard()`: the hits heard since the last call, each a `sound.Hit(instrument, step,
  accent, note, time)`, on the swung grid and in the frame the sound reaches the speakers, so
  a sketch draws what the sequencer played without a copy of its patterns. Call it in
  `draw()`; hits not yet read are dropped when a run ends or the offline renderer resets.
  Examples 18 and 19 use it.
- Wakes in a `FlowField`: `flow.stir(pos, dv)` adds velocity at points and
  `flow.drag(pos, vel, dt, rate=1.6)` pulls the flow round swimmers toward their velocity
  (each cell is pulled by its own difference from the swimmers' velocity, so a crowd never
  overshoots);
  `flow.step(dt)` spreads the wakes (`wake_diffusion`) and fades them (`wake_decay`).
  `sample`, `follow` and a class step's `follow` read `vectors` plus the wakes.
- Currents: `flow.current(scale=480, speed=4.5, cap=16, wall=320, drift=5,
  drift_period=240)` makes a `FlowField` a slow current, the curl of two octaves of
  `signed_noise` with a sideways drift, softly capped; with closed edges it turns along
  them, and wrapped it tiles seamlessly. `flow.step(dt, t=None)` writes it at the flow's
  own clock, or at `t`; `flow.current(None)` stops it.
- `agents.drift(pop, flow)`: the flow where each agent is, a velocity to add to its own so
  water or wind carries it; `dx, dy = agents.drift(self, flow)` in a class step, compiled.
- `examples/31_currents.py` and the Agents tutorial's "Currents and trails" section: motes
  and a school drifting in a current, dragging it, their glaze carried on it.
- `agents.Fluid(shape, extent, edge="wrap", viscosity=None, vorticity=0.28, wake_decay=0.08)`:
  a `FlowField` that is solved as an incompressible fluid, with wrapping or closed (free-slip)
  edges, so wakes curl into eddies that persist. Everything that takes a flow takes it;
  `fluid.curl(pos)` gives the swirl at positions. `examples/34_fluid.py`: a school's wakes
  carry paint, and each fish's tail beat is seen and heard.
- Fields carried by a flow: `field.step(dt, flow=flow)` advects the field on a `FlowField`
  (its vectors plus its wakes) before diffusion, decay and regrowth: semi-Lagrangian,
  compiled with numba at the first step with a flow, about 0.2 ms a step at 160 x 100 cells.
  A closed wall lets nothing in. `dt` must be finite: `Field.step`, `FlowField.step`,
  `FlowField.drag` and `Fluid.step` raise `ValueError` for inf or nan, and change nothing.
- Fields with channels: `agents.Field(..., channels=3)` holds three amounts per cell
  (`values` is `(nx, ny, 3)`); `deposit` and `take` take an amount per channel (a 1-D
  amount is one per channel; an `(n,)` amount for `n` agents needs `(n, 1)`), `sample`
  and `gradient` give one, and each channel steps as a field of its own. `draw` shows three
  channels as colour light, tone-mapped (`1 - exp(-amount / scale)`) and added to the scene
  (`Blend.ADD`). A field's `draw` now uploads 8-bit pixels to one of two textures in turn,
  so drawing it once a frame doesn't wait for the GPU to finish the last frame's draw.
- `kiln.Video` plays a movie file (MP4, MOV, MKV, WebM; H.264, HEVC, ProRes, VP9, AV1) on
  Kiln's clock and draws like an `Image`: `draw`, `texture`, and `pixels` as a read-only
  RGBA numpy array. `play`, `pause`, `stop`, `time` (set it to seek; inf or nan is a
  `ValueError`), `speed`, `loop`,
  `duration`, `playing`, `ended` and `new_frame` control it; a phone's rotation flag is
  honoured, and a slow `draw` skips video frames instead of slowing the video. It decodes on
  a worker thread, on VideoToolbox where it can. The sound track isn't played. A raw stream
  such as `.h264` loops, seeks and replays after `stop()` by decoding from the start; a pipe
  or URL that can't seek plays once, and looping, seeking or replaying it raises.
- `kiln.Webcam` draws the live camera the same way (macOS, by name: `Webcam.list_devices()`).
  It opens on a worker thread with a timeout, and `list_devices()` doesn't wait for a hung
  open. It shows the newest frame, and warns, saying where
  to allow it, when a camera sends only black frames.
- The `video` extra, `pip install "kiln-gl[video]"`, brings PyAV; its wheels need macOS 14 or
  later on Apple Silicon. `import kiln` stays free of it. Examples `29_video.py` and
  `32_webcam.py`, and a Video and webcam tutorial.
- `kiln.Motion(source)` turns a `Webcam`'s (or a `Video`'s) pictures into a mask of where things
  moved: `mask`, a small float numpy array (144 x 90 by default, 0 to 1), and `texture`, the
  same in a float texture for a shader. The picture is mirrored like a selfie and cropped to the
  mask's shape; the brightness change is smoothed over time (`smoothing`, 0.1 s), thresholded and
  blurred; a lamp switching on is ignored. It takes under a millisecond from a 1280 x 720
  camera. Example 33, the ripple pool, is made with it.
- `Webcam.blind` is True when the camera's first 60 frames were all black (a denied permission,
  a closed shutter): the check behind the warning, for a sketch to fall back on.
- Controller memory: `panel.map(..., remember=True)` keeps the last value each mapped controller
  sent in `kiln/controllers/<input>.json` in the user's config folder (`KILN_CONTROLLERS_DIR`
  moves it), and mapping that input again sets the controls to it, so the screen and the sound
  start where the hardware was. It is on by default for the SFC-60's built-in map, off for
  other maps and for learning. Double-press SHIFT on the SFC-60 to make it send every control
  again after faders moved while Kiln was closed.
### Changed

- Breaking: `rotate`'s first parameter is now called `angle`, not `radians`, because it also takes
  an `axis=` inside a camera. Positional calls such as `kiln.rotate(0.5)` are unaffected; only a
  keyword call, `kiln.rotate(radians=0.5)`, must change to `kiln.rotate(angle=0.5)`.

- Short custom shapes (`with shape():` of up to 12 points, filled, with no stroke) are filled
  about three times faster: 1,000 five-vertex polygons take 4.4 ms to build where they took
  12.7 ms. The polygon is cut in compiled loops, with the same triangles and the same edges
  as before. A filled shape that crosses itself into slivers is about twice as fast when it is
  large (an 80-point scribble takes 14.5 ms where it took 34 ms), since the check for slivers
  thinner than a pixel and the edge-splitting steps are compiled too. The loops load after a
  sketch has made 200 calls that could use them, so a sketch with only a few never imports
  Numba. Past that point a background thread imports and compiles them (0.2 s from Numba's
  cache, about 4 s the first time on a machine) while the plain path keeps drawing, and the
  sketch switches over when they are ready. A frame can be late by a few milliseconds
  meanwhile, and on a cold cache once by 30 to 130 ms. If they fail to load, a warning says so
  and the plain path stays.
- `agents.Agent.run` moves a step to all cores by what it costs, not at 5,000 agents. A step
  starts on one core; after three timed runs of 2,000 agents or more, it moves for good once a
  run on one core would take about 0.25 ms (about three launches of the threads), and from then on
  runs a population on all cores only if its run on one core would take that long. A single
  scalar update stays on one core past 100,000 agents, two lines of arithmetic move at about
  8,000, a flock at a few thousand, and a heavy step at 2,000. The results are bit-identical on one core and on all;
  `random.random()` and `np.random` draws in a step, already dependent on the threads, now
  also depend on the machine's speed. The one-core and all-cores kernels both compile now: when
  a step first moves, a cold cache costs a stall of 160 to 400 ms once (7 to 11 ms warm).
- A note pushed to a full queue while a stream is running (a device being reopened, an audio
  thread behind) is dropped, counted in `SoundStream.stats.queue_dropped` and warned about once
  per outage, at the sketch's line. It used to block the frame loop for a second and then raise,
  which ended the sketch. With no stream running it still raises.
- `numba` is pinned to `>=0.68,<0.69`: Kiln names an error on the user's line by reading numba's
  messages, which 0.59 and 0.62 reworded. The phrases are in one table (`agents/_checks.py`)
  that a test checks against numba.
- `zengl` is pinned to `>=2.7.3,<2.8`: Kiln reads three of zengl's error messages to drop the
  uniforms, textures and vertex inputs a shader leaves unused. Tests keep a material and a raw
  program that use none of theirs loading, so a reworded message fails a test, not a shader.
- A `gui.Parameter` listener that raises no longer stops the others: each `on_change` listener
  runs on its own, a failure gives one `RuntimeWarning` naming the listener and its error, and
  the value stays set. It used to propagate out of the setter with the value already changed and
  the later listeners (the notebook's change feed, `Synth.bind`) skipped, and a slider drag ended
  `kiln.run`.
- Assigning an array to a population field (`pop.home = pop.pos`) stores a copy, whatever its
  dtype. It used to share memory when the dtypes matched, until the next `spawn` or `kill`.
- An agent step that reads a local set only inside a loop some agents may skip is refused with a
  `TypeError` naming the loop's line, as plain Python would stop with `UnboundLocalError`.
  Compiled, it used to read the value the previous agent left.
- A uniform array set with fewer values than its length zero-fills the rest on the GPU, as a new
  pipeline always did; the old tail used to stay.
- After a stop that had to be given up (a stuck device), a new instrument no longer opens a fresh
  default stream; `start()` reopens it. After `close()`, the next instrument still opens the
  defaults.
- `kiln.show`, `sweep` and `listen` render with fake MIDI and their own controller memory, so
  they never take live CCs or read or write a SynthPanel's saved state. `kiln.launch` keeps real
  MIDI. Each call runs the sketch from its current text, and a helper module it imports (from
  its folder, or a project package outside site-packages and the standard library, also when the
  script that starts the worker imports it too) comes back as the call imports it: kept if its
  text, the files its top level read (`open`, `Path.read_text`, `np.load`, `np.loadtxt`, PIL) and
  the modules it imports are unchanged, imported again if not; `importlib.reload` of one runs it
  again. An edited helper or data file, or a swept value a helper reads (an `@njit` helper's
  module global too), reaches the render; an unchanged helper is not imported again, nor its
  `@njit` kernels compiled again, and an Agent step on a class from it freezes again for each
  render. The trace's `.code` covers these modules whatever the worker rendered before. A
  helper's module-level values carry over from one render to the next until its file changes,
  so a helper that keeps state (a generator, a list) can render differently on a second call.

- `gui.Parameter` (sliders, toggles, colours, choices) is unhashable. It compares by value
  (`slider == 0.5`), so two equal parameters used to coexist as different set members or dict
  keys, against Python's rule. `hash(p)`, a set member or a dict key now raises `TypeError`: key
  on `p.value`, or on `id(p)` for the parameter itself.
- Agents refuse integers that don't fit a field's or a payload's type, instead of wrapping:
  `Population.write`, `spawn`, setting a field and `Messages.send` raise a `ValueError` naming the
  field and its range (a `uint8` given 300 used to store 44, and −1 stored 255). In-place numpy
  writes (`pop.x[:] = ...`) are numpy's and are not checked. `Population.step` and
  `agents.metabolize` refuse a `dt` that isn't finite, and the steering functions refuse a NaN
  `max_speed` (`math.inf` still means no cap).
- The juno layout's and the SFC-60's high-pass positions are off, 225, 339 and 720 Hz (they
  were 0, 110, 240 and 720), so on those panels the `chorus_pad` preset's high-pass snaps to off
  and `pwm_strings`' to 225 Hz. The juno layout's attack, decay and release knobs run 0 to 1
  on the SFC-60's time curve. Binding a Chorus's `mode` to a parameter is refused with a
  message.
- numba is a core dependency, no longer only in the `sound` extra. It is imported at a
  class's first run: `import kiln` and `from kiln import agents` stay numba-free.

### Fixed

- A `with camera:` block drawn into an `rgba16f` or `rgba32f` `Fbo` keeps values above 1, below 0
  and between 8-bit steps, at 16 bits a channel. It was cut to 0-1 and 8 bits on the way.
- Once Kiln first compiles in a process, it corrects numba 0.68's alias search for every
  function numba compiles after that, Kiln's or not: the search could miss that an array is
  one of the function's arguments, and numba then deleted stores into it as dead, so a
  compiled step drew the same random number twice or lost what it had written.
- A capture of a window with a transparent background no longer has dark edges: `read_pixels`,
  `save_screen` and `Image.grab_screen` returned the anti-aliased edge of a white circle as grey
  (the window stores blended colour times its coverage, as an Fbo does, but only the Fbo's
  reads turned it back into straight alpha). They now do the same for the window, as long as
  every draw since the last clear was alpha blended. Opaque backgrounds, `Blend.REPLACE` pixels
  and `clear(gray)` followed by `clear_alpha()` read back exactly as before; to capture a
  transparent frame that uses `Blend.REPLACE`, draw it into an Fbo.
- A draw that fails while the frame renders no longer leaves the frame half flushed: the draws not
  yet rendered are dropped, so the next frame starts clean. A material's `Vbo` variant is compiled
  at the `Vbo.draw` call, so a `ShaderError` there is raised from your `draw`, not from the frame's
  end.
- An Fbo left open in `update` (a `with fbo:` scope kept open with `contextlib.ExitStack`) is
  ended when the frame starts, with the warning the frame's end gives, and the style it changed
  (fill, stroke, blend) no longer carries into `draw`.
- Codebase review (round 4):
  - A Kiln window opened off the main thread (`kiln.run` or `kiln.testing.render_frames` from a
    thread, as a Dandelion cell does) raises a `RuntimeError` that points to `kiln.show` and
    `kiln.launch`. It used to kill the process with no Python error.
  - Neighbour search stays small when one agent is far from the rest: 5,000 agents plus one
    outlier peaked at 501 MB and now at under 4 MB, with the same pairs.
  - A stuck audio device no longer freezes the sketch: the watchdog stops the lost stream outside
    the engine lock, so `stop`, `close`, `start` and new instruments return. An instrument made
    while the stream reopens keeps the device and sample rate the sketch asked for, and the
    shared sound memory outlives a stream still running at exit.
  - One-core and all-cores runs of an agent class agree: module arrays and attributes a step
    reads are copied at its first run, so the all-cores kernel and the disk cache bake the same
    values (an in-place change to a module array or attribute after a step's first run no longer
    reaches a kernel compiled later); an argument that shares memory with one of the population's
    columns is copied first, unless the step writes into an argument and runs on one core.
  - An Fbo's filter or wrap changed after the first draw reaches a material that samples it.
  - `kiln.sweep` loads the sketch afresh for each row and arms every Agent step again, so a step
    that reads a swept value through a module global (or through an `@njit` helper that reads
    one) gets each row's value, in a helper from outside the sketch's folder too.
    A trace's `.params` are the values right after setup;
    a SynthPanel's knobs appear in `.params` and can be swept; repeated Gui titles get numbered
    labels (`Controls (2)`) that replay.
  - A launched window closes through `App.exit` when the notebook's kernel exits or terminates
    it, so saves in `exit` and the SynthPanel's controller state are kept.
  - `kiln.midi` closes every port at the end of a run even when one fails to close.
- External review (round 3):
  - MIDI: a `MidiInput` keeps held notes per channel, so a note-off or all-notes-off on one channel
    no longer ends the same pitch held on another. `notes` holds a pitch while any channel holds
    it, at the loudest of their velocities. `Synth.play`'s all-notes-off releases only that
    channel's notes, never notes the sketch started. A SysEx message longer than 1 MiB is dropped
    and counted in `kiln.midi.sysex_dropped`, and parsing resumes at the next status byte.
  - A colour parameter's `value` and `default` are copies: change a channel and assign the value
    back to set it. Listeners fire, and `reset()` returns to the default.
  - `Gui.save` and the SynthPanel's controller state write through a unique temporary file, so
    concurrent saves can't interleave, and the saved file keeps its mode. A controller's state
    file is named by its port and a short digest (`<name>-<digest>.json`), so ports whose names
    look alike (`A/B`, `A_B`) no longer share one. An older file is still read until the new one
    exists.
  - `Arpeggiator.gate` is checked like the Sequencer's, in (0, 1], when set as well as at
    construction.
  - Opening the audio device is all or nothing: a stream that fails to start is closed and leaves
    no state behind. Clearing an effect chain publishes through the same fence as every other
    change.
  - `Webcam`: after `release()` with a read or an open stuck in the driver, a read can't open a
    second capture of the camera. It waits once for the old worker, then raises a `RuntimeError`
    until the camera is free.
- Sound: a device that can't open in stereo (AirPods in hands-free mode) now plays in mono with
  a one-line notice, instead of failing with `Invalid number of channels` (#84). `highpass`
  glides over 5 ms and crossfades on and off, so toggling or sweeping it on a low note no
  longer clicks. A stopping voice whose output hasn't decayed ramps to 0 over 2 ms before it is
  freed, which removes the jump at the end of a low note. The goldens are bit-identical.
- SFC-60 review fixes: a key released while the arpeggiator is on also releases the note it
  started before the arpeggiator, and a release by frequency alone (`note_off(freq)`, the
  Sequencer) ends the note at the pitch it sounds at, even if `transpose` changed since. The
  arpeggiator forgets its keys when it turns off. A momentary button acts once per press (126
  then 127 steps once). The faceplate restores `velocity_sensitivity`, `transpose`, `tune` and
  `bend_range` when it is removed or the model switches, and the bender puts the Synth's values
  back when it lets go.

### Removed

- The array `agents.Tree` and leaves written as `fn(pop, idx)`. Write the leaves as methods
  of an `agents.Agent` class (`@agents.leaf def flee(self): ...`), set `tree = ...` in it,
  and call `Cls.run(pop, ...)` and `Cls.tree_view(pop)`; `agents.Tree` says so, and
  `from kiln.agents import Tree` fails with Python's plain `ImportError`.

### Licence

- Kiln moves from the Apache License 2.0 to the
  [PolyForm Noncommercial License 1.0.0](LICENSE): free for noncommercial use, and
  commercial use needs a commercial licence from [Sisyphe](https://slegroux.github.io/sisyphe/).
  Kiln 0.2.0 and earlier stay under Apache-2.0.

## [0.2.0] - 2026-10-12

Kiln gets its own vocabulary. The names inherited from openFrameworks (`get_`/`set_` pairs,
`push_`/`pop_` calls, `draw_` prefixes, on/off pairs) are replaced by names a Python
programmer would type first: live state on small objects, scopes as `with` blocks, modes as
enums that also take strings, and one name per setting. The rules are on the
[Naming page](docs/naming.qmd), and every renamed or removed name is in the
[table below](#old--new). There are no compatibility aliases: old names raise
`AttributeError` (or `TypeError`, where noted).

### Breaking changes

#### Live state on objects

- Live state moves onto `kiln.mouse`, `kiln.keys`, `kiln.clock` and `kiln.window`, and the
  sound's `kiln.master` and `kiln.mic`. They stay live after `from kiln import mouse`.
  - `get_mouse_x()` → `mouse.x`, `get_previous_mouse_x()` → `mouse.previous_x`,
    `get_mouse_pressed(b)` → `b in mouse.buttons` (`mouse.pressed` with no button);
    `mouse.pos` is new.
  - `get_key_pressed(k)` → `k in keys` (`keys.pressed` with no key).
  - `get_elapsed_time()` → `clock.time`, `get_frame_num()` → `clock.frame`,
    `get_frame_rate()` → `clock.fps`, `set_frame_rate(f)` → `clock.target_fps = f`,
    `get_last_frame_time()` → `clock.dt`, `fixed_steps` → `clock.fixed_steps`.
  - `get_width()` → `window.width`, `set_window_title(t)` → `window.title = t`,
    `set_fullscreen`, `set_vertical_sync`, `set_escape_quits_app`, `set_background_color`
    and `set_background_auto` → `window.fullscreen`, `.vsync`, `.exit_on_escape`,
    `.background`, `.auto_clear`.
  - `get_level()`, `get_spectrum()`, `get_waveform()` → `master.level()`,
    `master.spectrum(bands=)`, `master.waveform(n=)`; the input's analysis is `mic.level()`
    and so on; `get_sound_volume`/`set_sound_volume` → `master.volume`.
- `Key.ESC` → `Key.ESCAPE`, `Key.DEL` → `Key.DELETE`.

#### Scopes are `with` blocks

- `push_matrix()`/`pop_matrix()` → `with transform():`.
- `push_style()`/`pop_style()` → `with style():`. `style()` also takes settings,
  `with style(fill=None, stroke="red"):`, and called without `with` it applies a `Style`.
  `get_style()` → `current_style()`.
- `begin_shape()`/`end_shape()` → `with shape(close=False):`.
- `Fbo.begin()`/`end()`, `Shader.begin()`/`end()`, `Texture.bind()`/`unbind()` and
  `Image.bind()`/`unbind()` are removed: use `with fbo:`, `with shader:`, `with texture:`,
  `with image:`.
- A bare `kiln.transform()`, `shape(...)` or argument-less `style()` statement does nothing;
  the codemod's `--check` flags one.

#### The colour model

- Fill, stroke and tint are three separate colours:
  - **fill** colours shapes (`circle`, `rect`, `with shape()` and the rest) and text, and lines
    when the stroke is `None`;
  - **stroke** outlines shapes and colours lines, `width` points wide (1 by default), centred
    on the edge; text is never outlined;
  - **tint** multiplies every `.draw()` of an `Image`, `Texture`, `Fbo`, `Mesh` (its vertex
    colours too), `Vbo` and agents `Field`; white, the default, leaves them as they are.
  - `None` means off: `fill(None)` and `stroke(None)` (the default). With neither, shapes and
    text draw nothing. `tint(None)` is a `TypeError`: white is no tint.
- `set_color(c)` → `fill(c)` for shapes and text, but `tint(c)` before an image, Fbo or mesh
  is drawn: the codemod rewrites to `fill` and prints a note at each `.draw()` that may need
  `tint`. `no_fill()` → `fill(None)`, `set_stroke_color(c)`/`no_stroke()` →
  `stroke(c)`/`stroke(None)`, `set_line_width(w)` → `stroke(width=w)`, `set_hex_color` →
  `fill("#rrggbb")`.
- Every colour argument takes the same forms: `(gray)`, `(gray, alpha)`, `(r, g, b[, a])`, or
  `(color[, alpha])`, where `color` is a `Color`, an iterable, a hex string `"#rrggbb"` or
  `"#rrggbbaa"`, or the lower-case name of a `Color` constant (`"tomato"`, `"sky_blue"`). An
  unknown string raises `ValueError`.
- `Style` fields follow: `color` → `fill`, `stroke_color` → `stroke`, `line_width` →
  `stroke_width`, `blend_mode` → `blend`, `poly_mode` → `winding`; `Style.tint` is new.
- `Color`'s getters and setters are properties (`hex`, `hue`, `saturation`, `brightness`);
  `get_lerped`/`get_inverted`/`get_clamped` → `lerp`/`invert`/`clamp`;
  `set_hsb` → the classmethod `Color.from_hsb`; `Color.limit` is removed (always 255).
- `draw_bitmap_string(s, x, y)` → `text(s, x, y)` (`scale=`, `background=` for the highlight
  form); `TrueTypeFont` → `Font`, and `font.draw_string(s, x, y)` → `text(s, x, y, font=font)`.
  Text takes the fill colour.

#### Modes are enums that take strings

- Each mode is a `StrEnum` named after its setting, and every setter takes the member or its
  lower-case string: `Blend`, `RectMode`, `Winding`, `TextureFilter`, `TextureWrap`,
  `TextureFormat`, `PrimitiveMode`, `BufferUsage`, and in `kiln.agents` `Selection`,
  `Activation`, `Crossover`, `FieldEdge`. An unknown string raises a `ValueError` listing the
  valid ones. Comparing a mode with an int no longer works.
- `BlendMode` → `Blend`, `BlendMode.DISABLED` → `Blend.REPLACE`; `PolyWindingMode` → `Winding`.
- `enable_blend_mode(m)`, `enable_alpha_blending()`, `disable_alpha_blending()` and
  `disable_blend_mode()` → `blend(m)`, `blend(Blend.ALPHA)`, `blend(Blend.REPLACE)`.
  `set_rect_mode` → `rect_mode`, `set_poly_mode` → `winding`, `set_curve_resolution` →
  `curve_resolution`.
- `run()` takes the starting values of the runtime properties as keywords:
  `run(app, width, height, *, title, fullscreen, vsync, fps, frames, background, auto_clear,
  exit_on_escape)`. `fps` starts `clock.target_fps`; the rest start the `window` property of
  the same name.

#### Call shapes

- **Round things take a radius.** `ellipse(x, y, rx, ry)` takes two radii where
  `draw_ellipse` took a width and height, and `ellipses(xy, radii)` likewise: halve the old
  sizes. `circle(x, y, r)` was already a radius.
- `draw_rect_rounded(x, y, w, h, r)` and `draw_rect_rounded_corners` → `rect(x, y, w, h,
  radius=r)` (or `radius=(tl, tr, br, bl)`).
- Shapes are nouns: `draw_circle`, `draw_rectangle`, `draw_line`, ... → `circle`, `rect`,
  `line`, ...; the bulk forms `draw_circles`, `draw_rectangles`, ... → `circles`, `rects`, ....
- **Variants are keywords on `.draw()`:** `img.draw_subsection(...)` →
  `img.draw(x, y, w, h, source=(sx, sy, sw, sh))` (and on `Texture`),
  `mesh.draw_wireframe()` → `mesh.draw(wireframe=True)`, `vbo.draw_instanced(...)` →
  `vbo.draw(..., instances=n)`, `draw_elements_instanced` → `draw_elements(..., instances=n)`.
- **State is a property:** `Image.pixels` (read and write), `.texture`, `.allocated`;
  `Image`/`Texture` `.anchor = (fx, fy)`, `.anchor_point = (x, y)`, `.anchor = None` to reset;
  `Texture.filter`, `.wrap`, `.mipmaps`; `Mesh.vertices`, `.colors`, `.indices`, `.normals`,
  `.tex_coords` (read and write; an in-place edit is drawn on the next frame),
  `.vertex_count`, `.index_count`; `Vbo.attribute_names`, `.vertex_count`, ...;
  `Shader.loaded`, `Fbo.texture`.
- **Keyed state is subscription:**
  - `shader.set_uniform(name, v)` and `set_uniform_texture(name, tex)` →
    `shader[name] = v`; `shader[name]` reads it back (`KeyError` if nothing was set).
  - `mesh.get_attribute(name)`, `set_attribute`, `has_attribute`, `get_attribute_names` →
    the mapping `mesh.attributes` (`mesh.attributes[name]`, `name in mesh.attributes`).
  - `grid.pattern(track)`/`set_pattern(track, s)` → the mapping `grid.patterns[track]`; an
    unknown track raises `KeyError`.
- Work is a method with a specific verb: `Vbo.set_*_data` → `upload_*`, `Vbo.update_*_data`
  → `write_*`, `Texture.load_data` → `upload`, `read_to_pixels` → `read()`,
  `Shader.load_material_file(path)` → `load_material(path)` (which takes GLSL or a file).
- `load_identity_matrix()` → `reset_matrix()`, `mult_matrix` → `apply_matrix`,
  `get_current_matrix` → `current_matrix`; `rotate_rad`/`rotate_z_rad` → `rotate`, and
  `rotate_deg(d)` → `rotate(math.radians(d))`.

#### Removed

- `deg_to_rad`, `rad_to_deg` → `math.radians`, `math.degrees` (`np.radians` for arrays).
- `random_uniform(low, high)` → `random(low, high)`.
- `set_circle_resolution` (a no-op: circles are signed distance fields).
- `toggle_fullscreen()` → `window.fullscreen = not window.fullscreen`;
  `get_elapsed_time_millis()` → `int(clock.time * 1000)`.
- `kiln.testing`'s older `(frame, "mouse_move", x, y)` event tuples.
- Other renames: `next_pow2` → `next_power_of_two`, `seed_random` → `random_seed`,
  `Rectangle` → `Rect`, `DragInfo` → `DropInfo`, `testing.Scroll` → `testing.MouseScroll`,
  `SoundStream.setup` → `open`, `Field.diffuse`/`regrow` → `diffusion`/`regrowth`.

#### App hooks

- `App.drag_event` → `App.files_dropped(info: DropInfo)`: it is a file drop, not a mouse
  drag. A subclass that still defines `drag_event` raises `TypeError` when the class is
  created, so the hook can't silently stop being called.
- `App.mouse_x`/`mouse_y` are removed: read `kiln.mouse.x`/`y`. Reading `self.mouse_x` on an
  App raises an `AttributeError` that names the replacement (a sketch's own `self.mouse_x`
  attribute still works).

#### Modules

- `kiln.window` is the live window object; the module is now the internal `kiln._window`.
- `kiln.graphics.style` and `kiln.graphics.shape` are the scope functions; their modules are
  the internal `kiln.graphics._style` and `kiln.graphics._shape`. `Style` is
  `kiln.Style`.

### Added

- `kiln.typing`: `ColorLike` and a `*Value` alias per mode (`BlendValue`, `WindingValue`,
  ...), the `Literal` of its strings, for annotating code that calls Kiln. Import it as
  `from kiln.typing import ...`, not `from kiln import typing`.
- `py.typed`: type checkers read Kiln's annotations. `pyright` (basic mode) runs over `src`
  in CI.
- `KILN_TYPECHECK=1` (or `true`, `yes`, `on`) checks every call into Kiln against its
  annotations with [beartype](https://github.com/beartype/beartype) (install it separately).
  The tests run this way; it costs time on every call, so it is off by default.
- `tint`, `style()` with settings, `Style.tint`, `mouse.pos`, `Color.from_hsb`, and the
  `run()` keywords above.

### Migration

The codemod that rewrites code from the 0.1 names to the 0.2 names lived in the repo up to the
0.2.0 release and has since been retired. It is an internal tool, written to migrate this repo and
its sibling `swarm`, and is **best effort** on other code: read its "Known limits" in the module
docstring first. Fetch it from the `v0.2.0` tag together with `docs/naming.yml`, the rename
table it reads, and run it with `libcst` installed:

```bash
d=$(mktemp -d); git archive v0.2.0 scripts/rename_api.py docs/naming.yml | tar -x -C "$d"
uv run --with libcst python "$d/scripts/rename_api.py" --check path/to/your/code   # what would change
uv run --with libcst python "$d/scripts/rename_api.py" path/to/your/code   # rewrite in place, then ruff
uv run --with libcst python "$d/scripts/rename_api.py" --check path/to/your/code   # 0 old names left?
```

Commit or back up first. Then go through the notes it prints: each is a site it could not
decide alone, most often a `.draw()` of an image, Fbo or mesh after a `fill(c)` that should
become `tint(c)`. Run your sketches and look at them: colours and ellipse sizes are where a
mechanical rewrite can be wrong.

#### Old → new

Every renamed or removed public name, generated from [`docs/naming.yml`](docs/naming.yml)
(names that did not change are left out). To regenerate after editing the spec:
`uv run python scripts/changelog_table.py` (`--check` tells you whether it is stale; a test
runs it).

<!-- naming-table:start (generated by scripts/changelog_table.py; do not edit) -->
##### window/app

| 0.1 | 0.2 |
|---|---|
| `set_window_title` | `window.title = t` |
| `set_fullscreen` | `window.fullscreen = b` |
| `toggle_fullscreen` | `window.fullscreen = not window.fullscreen` |
| `set_vertical_sync` | `window.vsync = b` |
| `get_width` | `window.width` |
| `get_height` | `window.height` |
| `get_window_size` | `window.size` |
| `set_escape_quits_app` | `window.exit_on_escape = b` |
| `set_background_color` | `window.background = c` |
| `get_background_color` | `window.background` |
| `set_background_auto` | `window.auto_clear = b` |
| `get_background_auto` | `window.auto_clear` |
| `App.drag_event` | `App.files_dropped` |
| `App.mouse_x` | `mouse.x` |
| `App.mouse_y` | `mouse.y` |

##### input

| 0.1 | 0.2 |
|---|---|
| `get_mouse_x` | `mouse.x` |
| `get_mouse_y` | `mouse.y` |
| `get_previous_mouse_x` | `mouse.previous_x` |
| `get_previous_mouse_y` | `mouse.previous_y` |
| `get_mouse_pressed` | `mouse.pressed` |
| `get_key_pressed` | `keys.pressed` |
| `Key.ESC` | `Key.ESCAPE` |
| `Key.DEL` | `Key.DELETE` |
| `DragInfo` | `DropInfo` |
| `DragInfo.files` | `DropInfo.files` |
| `DragInfo.position` | `DropInfo.position` |

##### time

| 0.1 | 0.2 |
|---|---|
| `get_elapsed_time` | `clock.time` |
| `get_elapsed_time_millis` | `int(clock.time * 1000)` |
| `reset_elapsed_time_counter` | `clock.reset()` |
| `get_frame_num` | `clock.frame` |
| `get_frame_rate` | `clock.fps` |
| `set_frame_rate` | `clock.target_fps = f` |
| `get_last_frame_time` | `clock.dt` |
| `fixed_steps` | `clock.fixed_steps` |

##### colour/style

| 0.1 | 0.2 |
|---|---|
| `Color.get_hex` | `Color.hex` |
| `Color.get_hue` | `Color.hue` |
| `Color.set_hue` | `Color.hue = h` |
| `Color.get_saturation` | `Color.saturation` |
| `Color.set_saturation` | `Color.saturation = s` |
| `Color.get_brightness` | `Color.brightness` |
| `Color.set_brightness` | `Color.brightness = b` |
| `Color.set_hsb` | `Color.from_hsb(h, s, b, a)` |
| `Color.get_lerped` | `Color.lerp` |
| `Color.get_inverted` | `Color.invert` |
| `Color.get_clamped` | `Color.clamp` |
| `Color.limit` | `255` |
| `set_color` | `fill(c)` |
| `set_hex_color` | `fill("#RRGGBB")` |
| `fill` | `fill(c) / fill(None)` |
| `no_fill` | `fill(None)` |
| `set_stroke_color` | `stroke(c)` |
| `no_stroke` | `stroke(None)` |
| `set_line_width` | `stroke(width=w)` |
| `enable_alpha_blending` | `blend(Blend.ALPHA)` |
| `disable_alpha_blending` | `blend(Blend.REPLACE)` |
| `enable_blend_mode` | `blend(mode)` |
| `disable_blend_mode` | `blend(Blend.REPLACE)` |
| `BlendMode` | `Blend` |
| `BlendMode.DISABLED` | `Blend.REPLACE` |
| `BlendMode.ALPHA` | `Blend.ALPHA` |
| `BlendMode.ADD` | `Blend.ADD` |
| `BlendMode.SUBTRACT` | `Blend.SUBTRACT` |
| `BlendMode.MULTIPLY` | `Blend.MULTIPLY` |
| `BlendMode.SCREEN` | `Blend.SCREEN` |
| `set_rect_mode` | `rect_mode(mode)` |
| `get_rect_mode` | `current_style().rect_mode` |
| `set_poly_mode` | `winding(mode)` |
| `PolyWindingMode` | `Winding` |
| `set_curve_resolution` | `curve_resolution(n)` |
| `set_circle_resolution` | removed |
| `push_style` | `with style():` |
| `pop_style` | (end of the with block) |
| `get_style` | `current_style()` |
| `set_style` | `style(s)` |
| `Style.color` | `Style.fill` |
| `Style.stroke_color` | `Style.stroke` |
| `Style.line_width` | `Style.stroke_width` |
| `Style.blend_mode` | `Style.blend` |
| `Style.poly_mode` | `Style.winding` |

##### shapes

| 0.1 | 0.2 |
|---|---|
| `draw_circle` | `circle(x, y, radius)` |
| `draw_ellipse` | `ellipse(x, y, rx, ry)` |
| `draw_rectangle` | `rect(x, y, w, h)` |
| `draw_rect_rounded` | `rect(x, y, w, h, radius=r)` |
| `draw_rect_rounded_corners` | `rect(x, y, w, h, radius=(tl, tr, br, bl))` |
| `draw_line` | `line` |
| `draw_triangle` | `triangle` |
| `draw_bezier` | `bezier` |
| `draw_curve` | `curve` |
| `begin_shape` | `with shape(close=False):` |
| `end_shape` | (end of the with block) |

##### bulk

| 0.1 | 0.2 |
|---|---|
| `draw_circles` | `circles(xy, radius, color=None)` |
| `draw_ellipses` | `ellipses(xy, radii, color=None)` |
| `draw_rectangles` | `rects(xy, size, color=None)` |
| `draw_lines` | `lines(p1, p2, color=None)` |

##### transforms

| 0.1 | 0.2 |
|---|---|
| `push_matrix` | `with transform():` |
| `pop_matrix` | (end of the with block) |
| `rotate_rad` | `rotate(angle)` |
| `rotate_deg` | `rotate(math.radians(d))` |
| `rotate_z_rad` | `rotate(angle)` |
| `rotate_z_deg` | `rotate(math.radians(d))` |
| `load_identity_matrix` | `reset_matrix()` |
| `load_matrix` | `reset_matrix(m)` |
| `mult_matrix` | `apply_matrix(m)` |
| `get_current_matrix` | `current_matrix()` |

##### text

| 0.1 | 0.2 |
|---|---|
| `draw_bitmap_string` | `text(s, x, y, scale=1)` |
| `draw_bitmap_string_highlight` | `text(s, x, y, background=bg)` |
| `TrueTypeFont` | `Font` |
| `TrueTypeFont.draw_string` | `text(s, x, y, font=f)` |
| `TrueTypeFont.string_width` | `Font.text_width` |
| `TrueTypeFont.string_bounding_box` | `Font.text_bounds` |
| `TrueTypeFont.ascender_height` | `Font.ascent` |
| `TrueTypeFont.descender_height` | `Font.descent` |
| `TrueTypeFont.line_height` | `Font.line_height` |
| `TrueTypeFont.size` | `Font.size` |
| `Rectangle` | `Rect` |
| `Rectangle.x` | `Rect.x` |
| `Rectangle.y` | `Rect.y` |
| `Rectangle.width` | `Rect.width` |
| `Rectangle.height` | `Rect.height` |

##### images/textures

| 0.1 | 0.2 |
|---|---|
| `Image.draw_subsection` | `Image.draw(x, y, w, h, source=(sx, sy, sw, sh))` |
| `Image.get_pixels` | `Image.pixels` |
| `Image.set_from_pixels` | `Image.pixels = px` |
| `Image.get_texture` | `Image.texture` |
| `Image.is_allocated` | `Image.allocated` |
| `Image.bind` | `with image:` |
| `Image.unbind` | (end of the with block) |
| `Image.set_anchor_percent` | `Image.anchor = (fx, fy)` |
| `Image.set_anchor_point` | `Image.anchor_point = (x, y)` |
| `Image.reset_anchor` | `Image.anchor = None` |
| `Texture.load_data` | `Texture.upload(pixels)` |
| `Texture.read_to_pixels` | `Texture.read()` |
| `Texture.set_texture_min_mag_filter` | `Texture.filter = f` |
| `Texture.set_texture_wrap` | `Texture.wrap = w` |
| `Texture.enable_mipmaps` | `Texture.mipmaps = True` |
| `Texture.disable_mipmaps` | `Texture.mipmaps = False` |
| `Texture.is_allocated` | `Texture.allocated` |
| `Texture.draw_subsection` | `Texture.draw(x, y, w, h, source=(sx, sy, sw, sh))` |
| `Texture.bind` | `with texture:` |
| `Texture.unbind` | (end of the with block) |
| `Texture.set_anchor_percent` | `Texture.anchor = (fx, fy)` |
| `Texture.set_anchor_point` | `Texture.anchor_point = (x, y)` |
| `Texture.reset_anchor` | `Texture.anchor = None` |

##### fbo/shader/mesh/vbo

| 0.1 | 0.2 |
|---|---|
| `Fbo.begin` | `with fbo:` |
| `Fbo.end` | (end of the with block) |
| `Fbo.get_texture` | `Fbo.texture` |
| `Fbo.is_allocated` | `Fbo.allocated` |
| `Fbo.read_to_pixels` | `Fbo.read()` |
| `Shader.begin` | `with shader:` |
| `Shader.end` | (end of the with block) |
| `Shader.is_loaded` | `Shader.loaded` |
| `Shader.load_material_file` | `Shader.load_material(path)` |
| `Shader.set_uniform` | `shader[name] = value` |
| `Shader.set_uniform_texture` | `shader[name] = texture` |
| `Mesh.draw_wireframe` | `Mesh.draw(wireframe=True)` |
| `Mesh.get_vertices` | `Mesh.vertices` |
| `Mesh.set_vertices` | `Mesh.vertices = xy` |
| `Mesh.get_colors` | `Mesh.colors` |
| `Mesh.set_colors` | `Mesh.colors = c` |
| `Mesh.get_indices` | `Mesh.indices` |
| `Mesh.set_indices` | `Mesh.indices = i` |
| `Mesh.get_normals` | `Mesh.normals` |
| `Mesh.set_normals` | `Mesh.normals = n` |
| `Mesh.get_tex_coords` | `Mesh.tex_coords` |
| `Mesh.set_tex_coords` | `Mesh.tex_coords = uv` |
| `Mesh.get_num_vertices` | `Mesh.vertex_count` |
| `Mesh.get_num_indices` | `Mesh.index_count` |
| `Mesh.get_attribute` | `Mesh.attributes[name]` |
| `Mesh.set_attribute` | `Mesh.attributes[name] = data` |
| `Mesh.has_attribute` | `name in Mesh.attributes` |
| `Mesh.get_attribute_names` | `list(Mesh.attributes)` |
| `Vbo.draw_instanced` | `Vbo.draw(mode, first, count, instances=n)` |
| `Vbo.draw_elements_instanced` | `Vbo.draw_elements(mode, count, instances=n)` |
| `Vbo.get_attribute_names` | `Vbo.attribute_names` |
| `Vbo.has_attribute` | `name in Vbo.attribute_names` |
| `Vbo.get_num_vertices` | `Vbo.vertex_count` |
| `Vbo.get_num_indices` | `Vbo.index_count` |
| `Vbo.get_num_instances` | `Vbo.instance_count` |
| `Vbo.set_vertex_data` | `Vbo.upload_vertices(v, usage=None)` |
| `Vbo.set_color_data` | `Vbo.upload_colors` |
| `Vbo.set_tex_coord_data` | `Vbo.upload_tex_coords` |
| `Vbo.set_normal_data` | `Vbo.upload_normals` |
| `Vbo.set_index_data` | `Vbo.upload_indices` |
| `Vbo.set_attribute` | `Vbo.upload_attribute(name, data, divisor=0, usage=None)` |
| `Vbo.set_attribute_data` | `Vbo.upload_attribute` |
| `Vbo.set_mesh` | `Vbo.upload_mesh` |
| `Vbo.update_vertex_data` | `Vbo.write_vertices(v, offset=0)` |
| `Vbo.update_color_data` | `Vbo.write_colors` |
| `Vbo.update_tex_coord_data` | `Vbo.write_tex_coords` |
| `Vbo.update_normal_data` | `Vbo.write_normals` |
| `Vbo.update_index_data` | `Vbo.write_indices` |
| `Vbo.update_attribute_data` | `Vbo.write_attribute` |

##### gui

| 0.1 | 0.2 |
|---|---|
| `GridParameter.pattern` | `GridParameter.patterns[track]` |
| `GridParameter.set_pattern` | `GridParameter.patterns[track] = s` |

##### math/random

| 0.1 | 0.2 |
|---|---|
| `deg_to_rad` | `math.radians` |
| `rad_to_deg` | `math.degrees` |
| `next_pow2` | `next_power_of_two` |
| `random_uniform` | `random(low, high)` |
| `seed_random` | `random_seed` |

##### sound

| 0.1 | 0.2 |
|---|---|
| `get_level` | `master.level()` |
| `get_spectrum` | `master.spectrum(bands=128)` |
| `get_waveform` | `master.waveform(n=512)` |
| `get_sound_volume` | `master.volume` |
| `set_sound_volume` | `master.volume = v` |
| `SoundStream.setup` | `SoundStream.open` |

##### agents

| 0.1 | 0.2 |
|---|---|
| `Field.diffuse` | `Field.diffusion` |
| `Field.regrow` | `Field.regrowth` |

##### testing

| 0.1 | 0.2 |
|---|---|
| `Scroll` | `MouseScroll` |
| `(frame, "mouse_move", x, y) tuples` | removed |
| `Scroll.scroll_x` | `MouseScroll.scroll_x` |
| `Scroll.scroll_y` | `MouseScroll.scroll_y` |
<!-- naming-table:end -->

## [0.1.0]

The first version: a 2D creative-coding framework on zengl and glfw, with images, Fbos,
shaders, meshes and Vbos, TrueType and bitmap text, GUI panels, sound, and agents.
