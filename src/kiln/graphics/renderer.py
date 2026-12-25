# pyright: reportOptionalMemberAccess=false, reportOptionalSubscript=false
# Typing debt: the GPU target, sizes and overlay image are None until the first resize;
# the code reads them only once they are set.
"""Renderer2D: the offscreen target and the per-frame draw batches.

All GL work in Kiln lives in this module, so a different backend is a one-file
swap. Drawing functions never call GL; they append to CPU batches that
``end_frame`` flushes in a handful of draws.

SDF instance records
--------------------

The SDF instance batch is an ``array('f')`` of 20-float records, one per shape:

    [m00 m01 m10 m11 tx ty | g0 g1 g2 g3 g4 g5 g6 g7 | r g b a | kind stroke_w]

- ``m00 m01 m10 m11 tx ty``: the 2x3 matrix that maps shape-local coordinates
  to window points, ``world = (m00 x + m01 y + tx, m10 x + m11 y + ty)``.
- ``g0..g7``: the shape's geometry in local coordinates, per kind (table below).
- ``r g b a``: the colour, straight (not premultiplied) alpha, in [0, 1]
  (the style's private ``_fill_rgba``; the public ``Style.fill`` is 0-255).
- ``kind``: one of the ``KIND_*`` values; it selects the bounding quad in
  ``sdf.vert`` and the signed distance function in ``sdf.frag``.
- ``stroke_w``: ``-1`` fills the shape (``STROKE_FILL``); a value ``>= 0``
  strokes its outline that many points wide, centred on the outline, whatever
  the matrix's scale. Width 0 draws nothing.

Geometry slots per kind (the single source of truth; unused slots are 0):

    | Kind         | g0 | g1 | g2   | g3    | g4   | g5   | g6   | g7   |
    |--------------|----|----|------|-------|------|------|------|------|
    | circle       | cx | cy | r    |       |      |      |      |      |
    | ellipse      | cx | cy | rx   | ry    |      |      |      |      |
    | rect         | cx | cy | hw   | hh    |      |      |      |      |
    | rounded rect | cx | cy | hw   | hh    | r_tl | r_tr | r_br | r_bl |
    | line         | x1 | y1 | x2   | y2    |      |      |      |      |
    | triangle     | x1 | y1 | x2   | y2    | x3   | y3   |      |      |
    | glyph        | x  | y  | code | scale |      |      |      |      |

``(cx, cy)`` is a centre and ``hw``/``hh`` are half extents, so ``RectMode`` is
resolved in Python. A rounded rect with one radius repeats it in all four
corner slots (top-left, top-right, bottom-right, bottom-left, in window
orientation before any transform). A triangle keeps its three vertices in
local space: the matrix stays in the record, so transforms, stroke width and
AA match every other kind. A line is always stroked (its SDF is unsigned), so
its record carries the line width in ``stroke_w`` even under ``fill()``.

Every kind's ``KIND_*`` value is pre-assigned in ``_KINDS`` below (circle 0,
ellipse 1, rect 2, rounded rect 3, line 4, triangle 5, glyph 6), so kinds added
independently never collide. Implementing a kind means a ``case`` in
``sdf.vert`` (its oriented bounding quad) and a ``case`` in ``sdf.frag`` (its
signed distance). ``KIND_*`` are floats in the record and ints in the shaders'
``#define``.

The distance must be a true Euclidean distance near the outline
(``|grad d|`` close to 1), not just correct at its zero set: the stroke band
and the AA ramp are measured in ``d`` units, so a scaled approximation such as
``(length(p / r) - 1) * min(rx, ry)`` for an ellipse makes the stroke width
vary along the outline. Use an exact SDF (e.g. iq's ellipse, box, rounded box,
segment and triangle) or normalise ``d`` by its gradient.

Strokes stay ``stroke_w`` points wide on screen under any matrix (rotation,
non-uniform scale, shear): ``sdf.frag`` divides ``d`` by its screen-space
gradient to measure it in pixels, and ``sdf.vert`` grows each quad side by
half the stroke on screen. A line is the exception that proves the rule: its
ends go through the matrix in ``sdf.vert`` and it is built in window points.

Records reach the GPU through a texture, not a vertex buffer: ``end_frame``
uploads the whole frame's records once into an ``rgba32float`` image, 5 texels
(20 floats) per record and ``RECORDS_PER_ROW`` records per row, and
``sdf.vert`` reads record ``gl_InstanceID + kiln_base`` with ``texelFetch``. Each
segment sets ``kiln_base`` to its first record, so no buffer is rewritten between
draws (GL 4.1 has no base instance, and rewriting a buffer that an earlier draw
in the same frame still reads stalls the GPU on macOS). A mid-frame flush
(``upload`` or ``release`` of a drawn texture, ``clear_alpha``) uploads only
the records added since the last upload, at their own rows: the frame keeps
an upload watermark, reset by ``begin_frame``, so records and mesh vertices
already drawn are never overwritten within a frame.

Mesh batch
----------

Custom shapes (``with shape()``, ``bezier``, ``curve``) are tessellated
on the CPU into triangles already in window points, 8 floats per vertex:
``[x y coverage stroke_px r g b a]``, colour straight alpha. ``coverage`` is 1
inside and ramps to 0 across the one-pixel anti-aliasing fringe.
``stroke_px`` is the stroke width in pixels, or -1 for fills: with
``Blend.REPLACE``, mesh.frag thresholds a stroke thinner than a pixel at
half its width, as sdf.frag does, so it doesn't vanish. ``end_frame``
uploads the frame's vertices once into one vertex buffer (a mid-frame flush
appends at the watermark, as for records), and each MESH segment is one draw
of its range with ``first_vertex`` and ``vertex_count``.

Textured quads (TEX)
--------------------

``Texture.draw`` (and ``Image.draw``) appends one 20-float record per quad to
the same instance array as the SDF shapes, so it is uploaded with them, once
per frame:

    [m00 m01 m10 m11 tx ty | x0 y0 x1 y1 u0 v0 u1 v1 | r g b a | u_max v_max]

- ``x0 y0 x1 y1``: the quad's top-left and bottom-right corners in local
  coordinates (``RectMode`` and the texture's anchor are resolved in Python).
- ``u0 v0 u1 v1``: the texture coordinates at those corners. Pixel rows are
  uploaded top row first, so ``v = 0`` is the image's top row.
- ``r g b a``: the tint (``kiln.tint``), straight alpha in [0, 1].
- ``u_max v_max``: the last texel centre of the texture's pixels, in texture
  coordinates. A texture's pixels sit in the top-left corner of a pooled
  image that may be larger (see ``TexturePool``), so ``tex.frag`` clamps
  sampling to ``[half a texel, (u_max, v_max)]``: that is exactly
  ``clamp_to_edge`` for the pixels, whatever the pooled image's size.

``tex.vert`` builds the quad from the record (``kiln_base`` + ``gl_InstanceID``,
as ``sdf.vert`` does), grown by one pixel on screen, and ``tex.frag`` outputs
``texel * tint`` times the quad's analytic edge coverage, premultiplied: a
quad drawn on whole pixels covers its pixels exactly (coverage 1 inside, 0
in the grown fringe), and a rotated or fractional edge is anti-aliased like
every other shape. ``Blend.REPLACE`` writes the tinted texel as is
wherever coverage is at least one half. TEX segments count records, like SDF
ones, and are keyed by the texture's ``TextureSlot``.

An Fbo's pixels are premultiplied (blending stores colour times alpha), where
an image's are straight, so a ``TextureSlot`` carries a ``premultiplied``
flag: ``Fbo.allocate`` sets it, ``TexturePool.acquire`` clears it. The records
are full, so TEX pipelines take it as the ``kiln_premultiplied`` uniform, which
``end_frame`` sets from the segment's slot before each draw (as ``kiln_base``),
and ``tex.frag`` turns such a texel back to straight alpha before tinting.
The slot's ``bottom_up`` flag (an Fbo's rows) reaches materials the same way,
as ``kiln_bottom_up``, so Material.uv runs top-down on every texture.
Under ``Blend.REPLACE`` texels are copied as they are, premultiplied or
not, so a pass that writes data with REPLACE reads it back unchanged.

Bent images (BEND)
------------------

``kiln.images(..., bend=)`` draws each sprite as two consecutive records of the same
instance array, the 20-float TEX record above and a parameter record

    [phase amp kind 0 | 0 ... 0]

(kind 1 wave, 2 pulse, 3 flap). A BEND segment counts records, like TEX, so its
``kiln_base`` is the first record and it draws ``count // 2`` instances. Each
instance is a ``BEND_NX`` x ``BEND_NY`` grid of quads (``bend.vert``), drawn with
``tex.frag``: the grid's vertices sit where the TEX quad would be, are moved by the
bend, and carry the undisplaced quad's varyings, so the edge coverage, tint, texture
clamping and pixel ratio are exactly the TEX path's. A BEND segment is keyed by the
texture's ``TextureSlot`` like a TEX one, and its pipelines come from ``_build_tex``
with ``bent=True``. It does not run materials. It was added as a batch of its own
rather than through ``Vbo.set_attribute_data`` and instanced draws because those
bind a user's raw program and its buffers, per draw, outside the segment and records
machinery that keeps a sprite's tint, transform, blend and draw order exactly those
of ``Image.draw``; and a sprite needs no vertex data of its own.

Textured mesh batch (TMESH)
---------------------------

``Mesh.draw`` (triangle modes) appends 8-float vertices, already in window
points, to the same vertex buffer as the MESH batch (a segment counts
vertices, ``first_vertex`` picks its range), but with a different layout:

    [x y u v rgba8 u_max v_max flags]

- ``u v``: texture coordinates in the *pooled image's* space (the mesh's
  normalised 0-1 uv already scaled by ``texture._uv``); 0 when untextured.
- ``rgba8``: the vertex colour as four unsigned bytes packed in one float's
  bits (read as ``4nu1``, never as a float, so no NaN pattern is a hazard),
  straight alpha, already multiplied by the current tint.
- ``u_max v_max``: the last texel centre of the texture's pixels, which
  ``tmesh.frag`` clamps to (``clamp_to_edge`` for the pixels, as ``tex.frag``).
  1 when untextured.
- ``flags``: 1 when the texture's pixels are premultiplied, plus 2 when its
  rows are stored bottom first (both for an Fbo's, from its ``TextureSlot``);
  ``tmesh.frag`` then treats them as ``tex.frag`` does.

Untextured TMESH segments sample a 1x1 white image. The colour interpolates
across the triangle (the MESH batch's is flat). Edges are not anti-aliased.
TMESH segments are keyed by the bound texture's ``TextureSlot``.

Vbo batch
---------

``Vbo.draw`` appends one *draw record*, not vertices: the vertices already live
in the Vbo's GPU buffers (a ``VboStorage``, below), uploaded when the Vbo was
filled. A VBO segment counts draw records in ``Renderer2D.vbo_draws``, and each
record holds that draw's uniforms: the matrix, the current colour, the bound
texture's mapping, the point size and the range (``first`` and ``count``, in
vertices, or indices for an indexed draw). ``end_frame`` writes a record's
uniforms into the segment's pipeline and renders its range, so one draw call
per ``Vbo.draw``, with no vertex data touched. ``vbo.vert`` places the
vertices (local positions, times the matrix) and hands them to ``tmesh.frag``,
so a Vbo is shaded like a textured Mesh: colour times the current colour,
the bound texture, materials, any target. The pipeline bakes in the Vbo's
buffers, the primitive mode, indexed or not, and the texture, so a segment is
keyed by a ``VboBinding`` of those (a pipeline-cache owner key tuple).
Consecutive draws with an equal binding share a segment.

Buffers are pooled like textures: a released or collected Vbo gives its
``VboStorage`` back to the ``VboPool``, which hands it, with the pipelines
built for it, to the next Vbo of the same size class and attributes (named
attributes included, by name and format). A storage
holds buffers sized to a class (about 25% over the data), so a Vbo smaller than
its storage draws a range of it.

Rewrites without stalls (the watermark rule): a buffer an earlier draw of the
same frame reads is never written again in that frame, because on macOS that
write waits for the GPU (about 0.1 ms each). A whole rewrite of a buffer
(``upload_*``, or a ``write_*`` of all of it) goes instead to another
*generation* of that buffer: ``VboPool.rewrite_target`` picks the lowest
generation no draw of this frame has read, making one the first time it is
needed, and the storage's ``current`` generations join the ``VboBinding``, so
earlier draws keep theirs and later ones read the new data, with no mid-frame
render. Each frame starts again from generation 0, so a sketch that rewrites
a buffer k times a frame uses k + 1 of them, and their pipelines, frame after
frame, building nothing new. A frame here runs from the end of the last real
``end_frame`` (``frame_serial`` advances there, not during a ``flush``), so
draws made in ``update`` and in ``draw`` count as one frame: a rewrite in
``draw`` never writes the generation ``update``'s draws, rendered at the frame
start, are reading. A partial update of a buffer read this frame still
renders the frame so far first (``flush_if_used``).

Meshes, Vbos and raw programs in a scene
----------------------------------------

Inside ``with camera:`` a Vbo draw (a Mesh's goes through a Vbo made at the draw) adds a
``_SceneVbo`` run to the block, in ``_scene_vbo_draw``: one record (the 3D matrix and the tint)
and one draw call that reads the Vbo's own buffers through ``scene.vert`` / ``scene.frag``
(``_SCENE_VBO``, the scene program compiled with ``KILN_VBO`` for its vertex colour input).
A Vbo without normals is shaded flat (the fragment shader derives the triangle's normal, facing
the viewer), one without uvs samples texel (0, 0) of the bound texture, as in 2D, a mesh's v runs
down (``kiln_v_up`` 0).
Both sides of a triangle draw (no culling), a back face lit by the flipped normal. A raw program
draws into the scene's own images, depth-tested (``_SCENE_RAW``, ``_SceneRaw``), with the camera's
real ``modelViewProjectionMatrix``, ``modelViewMatrix`` and ``projectionMatrix``.

Materials (user shaders)
------------------------

Every built-in fragment shader (``sdf.frag``, ``mesh.frag``, ``tex.frag``,
``tmesh.frag``) includes ``shaders/material.glsl`` as ``"kiln_material"`` and passes the
colour it computed (straight alpha) through ``kiln_shade(color, uv)``, which
fills a ``Material`` and calls ``vec4 shade(Material m)``. Coverage is applied
to shade()'s result afterwards, premultiplied, with the REPLACE rule, so a
material keeps every shape's anti-aliased edge. ``shade()`` itself is the
``"kiln_shade"`` include, at the very end of each frag, after ``main()`` (the
prelude forward-declares it). The built-in shade() returns ``m.color``, which
the compiler folds away. A ``Shader`` (shader.py) puts its user code there
instead, so nothing the user defines (a ``#define`` above all) reaches Kiln's
code. ``MATERIAL_KINDS`` lists the batches that run materials; every one of
them must include both. A Shader's segments carry a
``ShaderState``, an immutable snapshot of its uniform values and bound
textures: changing a uniform between draws starts a new segment, as an
immediate-mode uniform set would. A state's cache key is the shader's
``_key``, or ``(shader key, bound TextureSlot keys...)`` when its uniforms
bind textures, since samplers are baked into pipelines; the program, and so
the template, is the shader's. Material uv per batch: the shape's local
bounding box (SDF; lines run along and across), the texture's pixels (TEX),
the mesh's texture coordinates over the bound texture's pixels (TMESH; 0
untextured), 0 (MESH, which has no texture coordinates). Inside an Fbo a
material's ``kiln_size`` and ``kiln_pixel_ratio`` are the Fbo's (its size in
pixels, 1), so Material.position and resolution are in its pixels. A
material's samplers honour an Fbo texture's premultiplied colour and
orientation as the built-in shaders do (``kiln_premultiplied_*`` and the
rect, ``material.glsl``), and sampling the Fbo being drawn into raises.

Raw programs
------------

A ``Shader`` loaded with ``load(vertex, fragment)`` is a whole program of the
user's, not a material: Kiln draws Vbos with it (and Meshes, through a Vbo
made at each draw) and nothing else, so ``open_segment`` refuses any other
batch while one is active. Its draws go to the ``RAW`` batch, which shares
``vbo_draws`` with ``VBO``: one record per draw holding the
``_RAW_DRAW_UNIFORMS`` (the model-view-projection and model-view matrices,
column-major, and the current colour) and the range. Per segment,
``end_frame`` writes ``projectionMatrix``, ``resolution`` (the target's
pixels) and ``pixelRatio``, each unless the user set it or declared another type
(``_RawProgram.filled``), and an identity ``textureMatrix``. The pipeline binds
the ``RAW_ATTRIBUTES`` the compiled program uses at their fixed locations, from the
Vbo's buffers or, for one it lacks, a constant read per instance from ``_raw_defaults``,
and its other inputs, the *named attributes*, at locations from 4 up in declaration
order, each from the Vbo buffer ``"@" + name`` (a draw without it raises), per vertex
or, for a per-instance attribute (format ending ``" /i"``), per instance. A raw record
ends with the draw's instance count, which ``end_frame`` sets as the pipeline's
``instance_count``, so an instanced draw is one draw call. The constants are a
grow-only buffer of one element per instance (``_raw_defaults_for``): zengl can step
an attribute only per vertex or per instance, so instance i of an instanced draw
reads element i. Kiln's
``main`` wraps the user's fragment shader (``kiln_main``) to premultiply its
straight-alpha output unless ``kiln_blend_disabled``, so every blend mode
composes as for the built-in drawing and REPLACE writes data unchanged.
Lookups on the program's samplers are rewritten as for a material, top-left
first over the texture's own pixels, but read texels as stored
(``RAW_PRELUDE``). A RAW segment's key is ``(RAW, blend, target,
VboBinding, ShaderState)``, so pipelines are cached and released like a
Vbo's.

Segments and blending
---------------------

Draw order across batches and blend modes is kept by the segment list: each
segment is ``[batch, blend_mode, first, count, target, texture, shader]``,
where ``first`` and ``count`` are measured in that batch's own units (records
for SDF and TEX, vertices for MESH). ``target`` (None: the window's target),
``texture`` (TEX only) and ``shader`` (None: built in) complete the key that
picks the segment's pipeline from the ``PipelineCache``. A new segment starts
whenever any part of the key changes, so consecutive draws of one texture
share one segment and one draw call, and draws of alternating textures take
one each. ``set_blend_mode`` and ``restore_style`` are the only ways to change
the blend mode, and both close the open segment when the mode changes.

Shaders output premultiplied colour, ``(rgb * a * coverage, a * coverage)``, so
anti-aliasing coverage weights every blend mode (see ``_BLEND``).
``Blend.REPLACE`` writes the colour unchanged, as glDisable(GL_BLEND)
does, and thresholds coverage at 0.5 instead of writing partial alpha.

Offscreen targets (Fbo)
-----------------------

``with fbo:`` pushes the Fbo on the renderer's target stack
(``begin_target``): ``current_target`` becomes the Fbo, the matrix is reset
to identity and the style saved, and ``end_target`` restores all three. A
segment's ``target`` is the Fbo's ``TextureSlot``, an exact-size pooled image,
so the builders draw into that image with its own viewport and a projection
of its size in pixels (``kiln_size`` = the Fbo's size, ``kiln_pixel_ratio`` = 1).
Fbo pixels are stored bottom row first, as GL renders them, so an Fbo's
texture is drawn with flipped texture coordinates and read back flipped.

A clear inside an Fbo (``clear``, ``background``) is a ``CLEAR`` segment, an
ordered pseudo-segment ``[CLEAR, colour, 0, 1, target, None, None]`` that
``end_frame`` runs as an image clear between draws. A window clear stays the
frame-start clear (dropping the frame's earlier draws, which it would erase),
unless draws into an Fbo are pending: then it is ordered too, so they survive.
Since every segment renders in order after one upload, drawing into an Fbo
and then drawing its texture to the screen in the same frame just works.

Overlay (kiln.Gui)
------------------

The sketch's ``target`` is its canvas: with the automatic background off it
keeps every frame, so nothing else may draw into it. The Gui panels draw on a
second image of the same size, the presentation image (``_ScreenSlot``):
``begin_overlay``, after ``end_frame``, copies the frame's ``pixel_size``
corner into it (one blit), and the overlay's segments target it, in window
points at the window's viewport, like the window. ``end_overlay`` renders
them, and ``present`` then shows the presentation image for that frame. The
image is made on the first overlay and kept across frames (dropped with the
target on a resize, or by ``release_overlay`` when the last panel goes), so a
sketch with no panel never makes it and never pays the copy. Reads
(``read_pixels``, ``read_region``, so ``save_screen`` and ``grab_screen``)
see the sketch's canvas, without panels; ``read_pixels(overlay=True)`` reads
what was shown.

Post effects (kiln.window.fx)
-----------------------------

``fx`` is the list of effects (``post.Bloom``) that process the window's finished frame.
With it empty, the default, nothing below exists: no ``PostChain``, no images, no pipelines,
no pass, and every path reads ``target`` as before. With effects, ``PostChain.run`` renders
them in order over the target's ``pixel_size`` corner into images of its own, and the last
one is the frame: ``_frame_image`` returns it (or ``target``) to ``present``, to
``begin_overlay``, which copies it into the presentation image so the Gui's panels draw
over the processed frame and are not themselves processed, and to ``read_pixels``, so
``save_screen`` and a recorder get the frame as shown. The target is never written by the
chain: with the automatic background off it keeps the sketch's own pixels, and the next
frame draws on them, not on the glow. ``read_region`` (so ``grab_screen``) also reads the
target, unprocessed, so a sketch that grabs the screen and draws it back does not apply
the effects twice.

The result is rendered when first needed after the target changed (``_post_valid``): once
for a frame that is read, presented and given a Gui copy. Setting ``fx`` to an empty list,
or replacing the target (it only grows, in steps), releases the chain; the next non-empty
run builds it again.

A stateful effect (``Trails``) also reads what it made on earlier frames, so the result is
stale at every frame even if nothing was drawn (``begin_frame`` makes it so when
``_post_stateful``; ``present`` counts the frame in ``_post_step`` but leaves the result, so a
read after the frame and before the next one is the frame as presented, not a second step. A
read after a draw made in between, in ``update``, is the next step, and the next frame
runs that step again from the same history). ``PostChain.run`` moves its history on
only when the step it is given differs from the last, so a second run in the same frame (a
mid-frame read, a changed setting) starts from the same history. The chain fades towards the
colour the window was last cleared to (``_window_clear``). A change of the window's pixel
size, or taking the effect out of ``fx``, drops the history.

A ``Shader`` in ``fx`` runs its material over the whole frame (``shade_frame``,
``shaders/post_shade.frag``): ``Material.color`` is the frame's pixel, and a sampler2D named
``frame`` reads the rest of it. Its pipelines are of the kind ``POST`` in the pipeline cache,
from the shader's ``FrameSlot`` to the output's, compiled when the list is set. Its result is
stale at every frame, as a stateful effect's is. ``states`` holds the uniforms as they were when
the block ended, so a shader set again before the next block leaves this one as it was.

An Fbo has the same list (``fbo.fx``), with nothing made while it is empty: the Fbo draws into
its own image as ever. With effects it has a second image of the same size and format, the
canvas, which its segments target (``Fbo._draw``; ``Fbo._slot`` stays the image that is shown
and sampled, and the feedback checks compare it). The end of every ``with fbo:`` block queues a
``POST`` pseudo-segment ``[POST, (fbo, step, states), 0, 1, canvas, None, None]``, so the
effects run in order with the draws around it: ``PostChain.run`` reads the canvas and its
result is copied into ``_slot``. The canvas keeps the Fbo's own pixels, ``draw``, ``texture``
and ``read`` show the result, and a stateful effect steps once per block, not per frame
(``Fbo.clear`` is not a block). Emptying the list copies the canvas back into ``_slot`` and
releases the canvas and the chain.

Scenes (3D)
-----------

``with camera:`` (``begin_scene`` / ``end_scene``) collects 3D draws, ``scene_draw`` one
20-float record each (16 floats of model matrix, then the straight RGBA colour, the SDF
record's size), by kind and texture. ``end_scene`` appends them to the records array, one run
per (kind, texture), and adds a ``SCENE`` segment ``[SCENE, blend, 0, 1, target, None, blocks]``
whose ``blocks`` are ``(view-projection matrix, eye, light, runs, continues)``, ``continues`` true
for the parts of a block after its first and for the rest of a block a flush cut; a draw made
under another light than the one before it (``style.light``) starts a new part of the block. A
``SCENE`` segment directly after
one with the same target and blend mode joins it (one pass, resolve and composite for both).
``end_frame`` renders a ``SCENE`` segment in four steps: clear the pooled 4x multisampled
colour and depth images of the target (grown in steps like the window's target, drawn
into through the viewport), draw each block's runs with the depth test
on (one instanced draw per kind, clearing depth at the start of every block: a block is a
layer over the ones before it, the same camera or not), resolve the colour by a blit, and
composite the result onto the target as one premultiplied quad in the segment's blend mode. The
draw pipelines are in the pipeline
cache, keyed by the scene images, the primitive and the texture's pooled image (a primitive
under a ``with texture:`` samples it by its uvs). 3D lines (``scene_line_block``) are runs of
the same kind of record, drawn by their own pipeline: one instanced draw of six vertices per
segment, which ``scene_line.vert`` expands into a screen-space quad of constant pixel width,
clipped to the near plane. The images and pipelines are made
on the first 3D draw, so a sketch without a camera never pays for them. Inside the block
the 2D matrix is saved (and restored by ``end_scene``), and any 2D draw raises.

Reading the window
------------------

An alpha-blended draw stores colour times coverage on top of what was there, in the window
as in an Fbo; ``Blend.REPLACE`` and the clear store colour as it is. Over a clear ``c`` a
pixel therefore holds ``P + c * (1 - a)``, ``P`` the premultiplied composite of the draws
and ``a`` its alpha, and ``(stored - c * (1 - a)) / a`` is its straight colour whatever the
number of overlapping draws. ``_composited_over`` holds ``c`` while that is true of every
pixel of the window, and ``read_pixels`` and ``read_region`` (so ``save_screen`` and
``grab_screen``) apply it, as ``Fbo.read`` does for an Fbo. It is None, and the stored
bytes are returned, when the clear is opaque (every alpha stays 255 over it), after a
``Blend.REPLACE`` draw (straight pixels, indistinguishable from blended ones), after
``clear_alpha``, and after a draw in another blend mode unless ``c`` is (0, 0, 0, 0),
where every mode stores a premultiplied value as an Fbo does. A pixel with alpha 0 is
never changed. The presentation image has its own note, ``_overlay_composited_over``,
copied from the window's when the overlay begins and dropped by an overlay draw on the
same terms, so ``read_pixels(overlay=True)`` stays right and the canvas keeps its own.
With effects on (``fx``, see "Post effects") the glow is added to the stored premultiplied
pixel as a premultiplied layer, colour and alpha both (alpha ``min(1, a + glow)``, the glow's
coverage taken as its brightest channel), so every stored pixel stays valid, colour not above
alpha. A window cleared to transparent black therefore still reads back as straight alpha: a
halo pixel comes back as the glow's colour (its hue and saturation, the brightest channel
full) at alpha equal to that channel, not as clamped white. Over any other non-opaque clear
the stored value is that clear plus the draws plus the glow, and no correction fits the sum,
so the frame reads back as stored (the clear's colour included), where the same frame
without effects reads back corrected; an opaque clear reads as stored either way.
The correction is a numpy pass over the frame, about 70 ms at 1920 by 1080, paid per
read over a background that is not opaque.
"""

import re
import struct
import warnings
import weakref
from array import array
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import zengl

from kiln import _state
from kiln.graphics import bitmap_font, primitives3d
from kiln.graphics._style import Blend, Style
from kiln.graphics.matrix import IDENTITY
from kiln.graphics.matrix3d import IDENTITY4, Matrix4, multiply
from kiln.graphics.pipeline_cache import PipelineCache, next_owner_key
from kiln.graphics.post import Bloom, PostChain, Trails
from kiln.graphics.realistic import (
    DEPTH,
    DEPTH_LOOK,
    HIDE,
    HIDE_LOOK,
    PLAIN,
    REALISTIC,
    SHADOW_PIXELS,
    DepthImage,
    Look,
    Room,
    shadow_view,
    view_corners,
)

if TYPE_CHECKING:
    from kiln.graphics.shader import Shader
    from kiln.graphics.texture import Texture

_INV255 = 1.0 / 255.0

# The default background, a dark gray (60).
DEFAULT_BACKGROUND = (60 * _INV255, 60 * _INV255, 60 * _INV255, 1.0)


# Batches a segment can belong to; register each one's length in Renderer2D._batch_len.
SDF = 1
MESH = 2  # custom-shape triangles, counted in vertices
TEX = 3  # textured quads, records in the SDF instance array
_OPAQUE = 4  # the clear_alpha pass (not a batch: never in a segment)
TMESH = 5  # Mesh triangles with uv and smooth colour, counted in vertices (MESH's buffer)
CLEAR = 6  # an ordered clear of a segment's target; its blend slot holds the colour
VBO = 7  # Vbo draws, counted in draw records (Renderer2D.vbo_draws)
RAW = 8  # Vbo draws under a raw program (Shader.load), also records in Renderer2D.vbo_draws
BEND = 9  # bent images: a TEX record plus a parameter record each, in the SDF instance array
SCENE = 10  # a `with camera:` pass (see "Scenes (3D)"); the segment holds its blocks
_SCENE_COMPOSITE = 11  # the pipeline that composites the resolved scene (never a segment's batch)
_SCENE_DRAW = 12  # a scene's primitive draw pipeline (never a segment's batch)
_SCENE_LINES = 13  # a scene's line draw pipeline (never a segment's batch)
_SCENE_RAW = 14  # a raw program's pipeline into a scene's images (never a segment's batch)
_SCENE_VBO = 15  # a Vbo's draw pipeline into a scene's images (never a segment's batch)
# An Fbo's effects step; its blend slot holds (fbo, step, states), see "Post effects". Also the
# kind of the pipelines a Shader in an fx list runs with.
POST = 16
# The batches that run materials (see "Materials"), and how ShaderError names
# them. Each one's fragment shader includes "kiln_material" and "kiln_shade",
# and Shader compiles a material for every kind listed here: all but VBO
# when it loads, VBO at the first Vbo draw.
MATERIAL_KINDS = {
    SDF: "shapes",
    MESH: "custom shapes",
    TEX: "images and textures",
    TMESH: "textured meshes",
    VBO: "Vbos",
}

# The stroke_w value that marks a filled shape.
STROKE_FILL = -1.0

# SDF shape kinds; the shaders get the same values through the "kiln_kinds" include.
KIND_CIRCLE = 0.0
KIND_ELLIPSE = 1.0
KIND_RECT = 2.0
KIND_RECT_ROUNDED = 3.0
KIND_LINE = 4.0
KIND_TRIANGLE = 5.0
KIND_GLYPH = 6.0
_KINDS = {
    "KIND_CIRCLE": KIND_CIRCLE,
    "KIND_ELLIPSE": KIND_ELLIPSE,
    "KIND_RECT": KIND_RECT,
    "KIND_RECT_ROUNDED": KIND_RECT_ROUNDED,
    "KIND_LINE": KIND_LINE,
    "KIND_TRIANGLE": KIND_TRIANGLE,
    "KIND_GLYPH": KIND_GLYPH,
}

FLOATS_PER_INSTANCE = 20
# Packs one record (or its 14-float matrix + geometry head and 6-float colour tail) for
# ``array.frombytes``: one C loop, about twice as fast as ``array.extend`` of a tuple.
_PACK = struct.Struct(f"{FLOATS_PER_INSTANCE}f").pack
_PACK_HEAD = struct.Struct("14f").pack
_PACK_TAIL = struct.Struct("6f").pack
FLOATS_PER_MESH_VERTEX = 8
_PACK_SCENE = struct.Struct("20f").pack  # a scene record: the 4x4 model matrix, then the RGBA
# Every uniform of the scene draw program, with its starting value (see scene.vert/scene.frag).
_SCENE_UNIFORMS = {
    "kiln_view_projection": IDENTITY4,
    "kiln_base": 0,
    "kiln_eye": (0.0, 0.0, 0.0),
    "kiln_lit": 0,
    "kiln_light_dir": (0.0, 0.0, -1.0),
    "kiln_light_color": (1.0, 1.0, 1.0),
    "kiln_ambient": 0.0,
    "kiln_two_sided": 0,
    "kiln_mirrored": 0,
    "kiln_textured": 0,
    "kiln_premultiplied": 0,
    "kiln_uv": (0.0, 0.0, 1.0, 1.0),
    "kiln_uv_max": (-1.0, -1.0),
    "kiln_v_up": 1,
    "kiln_flat_normals": 0,
    "kiln_vertex_colors": 0,
    "kiln_point_size": 1.0,
}
_SHADOW_UNIFORMS = {
    "kiln_shadows": 0,
    "kiln_shadow_view": IDENTITY4,
    "kiln_shadow_size": (1.0, 1.0, 0.0),
}
_SHADING = ("kiln_eye", "kiln_lit", "kiln_light_dir", "kiln_light_color", "kiln_ambient")
_NORMALS = ("kiln_two_sided", "kiln_mirrored", "kiln_flat_normals")
# The uniforms of the other programs that draw a scene's shapes (see realistic.Look).
_LOOK_UNIFORMS = {
    PLAIN: {**_SCENE_UNIFORMS, **_SHADOW_UNIFORMS},
    REALISTIC: {
        **{k: v for k, v in _SCENE_UNIFORMS.items() if k != "kiln_ambient"},
        **_SHADOW_UNIFORMS,
        "kiln_metal": 0.0,
        "kiln_rough": 0.5,
        "kiln_rough_mapped": 0,
        "kiln_bump": 0.0,
        "kiln_ahead_scale": (1.0, 1.0),
    },
    DEPTH: {
        **{k: v for k, v in _SCENE_UNIFORMS.items() if k not in _SHADING + _NORMALS},
        "kiln_ahead": 0,
        "kiln_solid": 0.5,
    },
}
_LOOK_UNIFORMS[HIDE] = _LOOK_UNIFORMS[DEPTH]
_UNIT_BOX = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))  # what every primitive fits in before its model
# The uniforms of the scene line program (see scene_line.vert).
_SCENE_LINE_UNIFORMS = {
    "kiln_view_projection": IDENTITY4,
    "kiln_base": 0,
    "kiln_viewport": (1.0, 1.0),
    "kiln_pixel_scale": 1.0,
}
_TEXELS_PER_RECORD = FLOATS_PER_INSTANCE // 4
# GL 4.1 guarantees textures at least 16384 texels wide; 2048 records use 10240.
RECORDS_PER_ROW = 2048
_TEXELS_PER_ROW = RECORDS_PER_ROW * _TEXELS_PER_RECORD
_FLOATS_PER_ROW = RECORDS_PER_ROW * FLOATS_PER_INSTANCE

_SHADER_DIR = Path(__file__).parent / "shaders"

# The material hook (see "Materials"): the prelude every fragment shader
# includes, the built-in shade(), and the first binding of a material's textures.
# The texture lookups on a Shader's own samplers, shared by materials and raw programs.
SAMPLING = (_SHADER_DIR / "sampling.glsl").read_text()
MATERIAL_PRELUDE = (_SHADER_DIR / "material.glsl").read_text() + "\n" + SAMPLING
BUILTIN_SHADE = "\nvec4 shade(Material m) {\n    return m.color;\n}\n"
MATERIAL_SAMPLER_BINDING = 2
# Raw programs (see "Raw programs"): the vertex inputs Kiln binds from a Vbo, by
# GLSL name: (location, GLSL types accepted, the Vbo buffer, its zengl format).
# Any other input is a named attribute, at a location from 4 up.
RAW_ATTRIBUTES = {
    "position": (0, ("vec2", "vec3", "vec4"), "vertices", "3f"),
    "color": (1, ("vec3", "vec4"), "colors", "4nu1"),
    "normal": (2, ("vec3",), "normals", "3f"),
    "texcoord": (3, ("vec2",), "tex_coords", "2f"),
}
# Named attributes: the GLSL input types they may have -> (zengl format letter,
# components), and their locations (macOS has 16 vertex attribute locations).
RAW_INPUT_TYPES = {
    **{t: ("f", n) for t, n in (("float", 1), ("vec2", 2), ("vec3", 3), ("vec4", 4))},
    **{t: ("i", n) for t, n in (("int", 1), ("ivec2", 2), ("ivec3", 3), ("ivec4", 4))},
    **{t: ("u", n) for t, n in (("uint", 1), ("uvec2", 2), ("uvec3", 3), ("uvec4", 4))},
}
RAW_FIRST_NAMED_LOCATION = 4
RAW_LOCATIONS = 16
# What a built-in input the Vbo lacks reads, per instance, from Renderer2D._raw_defaults:
# one array each of white colours, (0, 0, 1) normals and (0, 0) texcoords, one element
# per instance (grow-only, see Renderer2D._raw_defaults_for). Bytes per element:
_RAW_DEFAULT_SIZE = {"color": 4, "normal": 12, "texcoord": 8}
# The uniforms Kiln sets in a raw program that declares them, and their GLSL types.
RAW_UNIFORMS = {
    "modelViewProjectionMatrix": "mat4",
    "modelViewMatrix": "mat4",
    "projectionMatrix": "mat4",
    "textureMatrix": "mat4",
    "globalColor": "vec4",
    "resolution": "vec2",
    "pixelRatio": "float",
    "time": "float",
    "mouse": "vec2",
}
# The Kiln-only ones: a user-set value, or another declared type, wins.
RAW_USER_UNIFORMS = frozenset(("resolution", "pixelRatio", "time", "mouse"))
_IDENTITY_4 = array("f", (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1))
# The ones a raw draw record carries (Renderer2D.push_vbo), in record order.
_RAW_DRAW_UNIFORMS = ("modelViewProjectionMatrix", "modelViewMatrix", "globalColor")
# Before a raw stage that declares sampler2Ds: the lookups, reading texels as stored.
# A vertex shader has no texture(s, uv, bias), so its prelude leaves that one out.
RAW_PRELUDE = (
    "vec4 kiln_texel(vec4 t, int premultiplied) {\n"
    "    return t;  // a raw program reads texels as stored\n"
    "}\n"
    "vec4 kiln_unpremultiply(vec4 t) {  // straight alpha, from an Fbo's premultiplied texel\n"
    "    return t.a > 0.0 ? vec4(t.rgb / t.a, t.a) : vec4(0.0);\n"
    "}\n" + SAMPLING
)
RAW_VERTEX_PRELUDE = re.sub(r"vec4 kiln_sample\([^)]*float bias\) \{[^}]*\}\n", "", RAW_PRELUDE)
if RAW_VERTEX_PRELUDE == RAW_PRELUDE or any(
    name not in RAW_VERTEX_PRELUDE for name in ("kiln_texel", "kiln_unpremultiply", "kiln_fetch")
):
    raise ImportError("RAW_VERTEX_PRELUDE: sampling.glsl changed; update the biased-lookup regex")
# The macros Kiln's shaders define ("kiln_kinds"); a material's code #undefs them.
# A bent image is a grid of BEND_NX x BEND_NY quads (see "Bent images").
BEND_NX, BEND_NY = 24, 12
SHADER_MACROS = {
    **{k: int(v) for k, v in _KINDS.items()},
    "RECORDS_PER_ROW": RECORDS_PER_ROW,
    "BEND_NX": BEND_NX,
    "BEND_NY": BEND_NY,
}

# The render target grows in steps of this many pixels per side, and shrinks
# after this many frames at under half its area (see Renderer2D.resize).
_TARGET_STEP = 256
# The samples per pixel of a scene's colour and depth images, clamped to the context's
# max_samples (4 on Apple GPUs); 2 halves the cost of a pass at a visible price in edge quality.
SCENE_SAMPLES = 4
_SHRINK_AFTER_FRAMES = 120
_MAX_TEXTURE_SIDE = 16384


def _round_up(n: int) -> int:
    return min(-(-n // _TARGET_STEP) * _TARGET_STEP, _MAX_TEXTURE_SIDE)


# Texture pool: free images kept for reuse, up to this many bytes (the most
# recently freed image is always kept), and a one-time warning after this many
# images have been dropped to stay under it.
_POOL_BYTES = 64 << 20
_POOL_CHURN_WARNING = 256
# Free images of an exact size (Fbos, and wrapping or mipmapped Textures) only
# serve that same size again: at most this many are kept, oldest dropped first,
# and a one-time warning follows this many dropped of different sizes within
# _EXACT_CHURN_FRAMES frames.
_POOL_EXACT_FREE = 32
_EXACT_CHURN_SIZES = 32
_EXACT_CHURN_FRAMES = 300
_BYTES_PER_PIXEL = {"rgba8unorm": 4, "rgba32float": 16}


def _one() -> int:
    return 1


def _size_class(n: int) -> int:
    """Rounds a texture side up to its pool size class: 16, or 4 steps per octave above.

    17-20 -> 20, 390 -> 448, 560 -> 640, 1920 -> 2048: at most 25% more per side.
    """
    size = _count_class(n)
    return size if size <= _MAX_TEXTURE_SIDE else n


def _count_class(n: int) -> int:
    """Rounds an element count up to its buffer size class: 16, or 4 steps per octave above."""
    if n <= 16:
        return 16
    step = (1 << ((n - 1).bit_length() - 1)) // 4
    return -(-n // step) * step


def unpremultiply_rgba8(pixels: np.ndarray) -> np.ndarray:
    """Returns (h, w, 4) uint8 premultiplied pixels (an Fbo's) as straight alpha, rounded.

    A pixel with alpha 0 comes back transparent black.
    """
    a = pixels[..., 3:].astype(np.uint32)
    rgb = (pixels[..., :3].astype(np.uint32) * 255 + a // 2) // np.maximum(a, 1)
    out = pixels.copy()
    out[..., :3] = np.where(a > 0, np.minimum(rgb, 255), 0)
    return out


def composited_to_straight_rgba8(
    pixels: np.ndarray, clear: tuple[int, int, int, int]
) -> np.ndarray:
    """Returns (h, w, 4) uint8 window pixels, alpha-composited over ``clear``, as straight alpha.

    Blending stores colour times coverage on top of the clear colour, so
    a pixel holds ``P + clear * (1 - a)``, where ``P`` is the premultiplied
    composite of the draws and ``a`` is the pixel's alpha. This returns
    ``(stored - clear * (1 - a)) / a``, rounded; a pixel with alpha 0 comes back as stored.
    Over a clear of (0, 0, 0, 0) it is ``unpremultiply_rgba8``.
    """
    a = pixels[..., 3:].astype(np.int32)
    rgb = pixels[..., :3].astype(np.int32) * 255 - np.array(clear[:3], np.int32) * (255 - a)
    rgb = (rgb + a // 2) // np.maximum(a, 1)
    out = pixels.copy()
    out[..., :3] = np.where(a > 0, np.clip(rgb, 0, 255), pixels[..., :3])
    return out


def premultiply_rgba8(pixels: np.ndarray) -> np.ndarray:
    """Returns (h, w, 4) uint8 straight-alpha pixels premultiplied (for an Fbo), rounded."""
    a = pixels[..., 3:].astype(np.uint32)
    out = pixels.copy()
    out[..., :3] = (pixels[..., :3].astype(np.uint32) * a + 127) // 255
    return out


class TextureSlot:
    """A pooled zengl image that Textures store their pixels in.

    A slot belongs to one Texture at a time, which uses its top-left corner.
    It owns the TEX pipelines that sample it (it has a pipeline-cache
    ``_key``), so those pipelines outlive the Texture and serve the next one.

    Attributes:
        image: The zengl image.
        size: The image's (width, height), a size class per side.
        format: The zengl format, ``"rgba8unorm"`` or ``"rgba32float"``.
        sampler: The zengl sampler settings, a dict.
        levels: Mipmap levels (1 without mipmaps).
        key: The pool key, ``(size, format, sampler items, levels)``.
        premultiplied: The pixels are premultiplied colour (an Fbo's), not
            straight alpha (an image's).
        bottom_up: The rows are stored bottom first (an Fbo's), which
            Material.uv corrects for.
        exact: The image was made for an exact size (an Fbo's, or a wrapping
            or mipmapped Texture's), not a size class.
    """

    __slots__ = (
        "_key",
        "exact",
        "image",
        "size",
        "format",
        "sampler",
        "levels",
        "key",
        "premultiplied",
        "bottom_up",
    )

    def __init__(self, image, key, exact: bool = False) -> None:
        self._key = next_owner_key()
        self.exact = exact
        self.image = image
        self.key = key
        self.size, self.format, sampler, self.levels = key
        self.sampler = dict(sampler)
        # The pixels hold premultiplied colour, stored bottom row first (an
        # Fbo's); see "Textured quads".
        self.premultiplied = False
        self.bottom_up = False


class TexturePool:
    """Reuses the zengl images of released Textures.

    zengl keeps about 2 KB of memory per pipeline it builds, even after
    release, so a texture created and released every frame must not build a
    pipeline every frame. Instead, released (and garbage-collected) textures
    give their ``TextureSlot`` back here, keyed by size class, format and
    sampler settings, and the next texture of a compatible size takes it, with
    the pipelines already built for it. Free slots are kept up to
    ``_POOL_BYTES``, oldest dropped first. The cap is soft: the most recently
    released image is always kept, however big. Evicting it instead would make
    a big texture created and released every frame build a new image and
    pipeline each frame, which leaks (about 2 KB of pipeline memory, plus the
    image's churn) and costs far more than holding one image until the next
    release.

    A free image of an exact size (an Fbo's, or a wrapping or mipmapped
    Texture's) serves only that size again, so at most ``_POOL_EXACT_FREE`` of
    them are kept, oldest dropped first: Fbos of a new size every frame keep a
    bounded number of images and pipelines, though each new size still builds
    its own. Dropping ``_EXACT_CHURN_SIZES`` of different sizes within
    ``_EXACT_CHURN_FRAMES`` frames warns once.

    Args:
        ctx: The zengl context.
        pipelines: The renderer's PipelineCache, to drop a slot's pipelines.

    Attributes:
        created: How many images the pool has created, for tests.
        dropped: How many free images it has released to stay in budget.
    """

    def __init__(self, ctx, pipelines) -> None:
        self.ctx = ctx
        self.pipelines = pipelines
        self.created = 0
        self.dropped = 0
        self._free = {}  # key -> [slot, ...], most recent last
        self._lru = {}  # slot -> None, oldest first (dicts keep insertion order)
        self._exact = {}  # the free slots with slot.exact, the same way
        self._bytes = 0
        self._bytes_dropped = 0  # to stay under _POOL_BYTES, for its warning
        self._exact_drops = {}  # exact size -> frame it was last dropped
        self._exact_warned = False
        # Slots of textures collected by the GC, freed at the next safe point
        # (finalisers make no GL calls and touch no dict).
        self._collected = []

    @staticmethod
    def key_for(
        width: int, height: int, format: str, sampler: dict, levels: int = 1, exact: bool = False
    ) -> tuple:
        """Returns the pool key of a ``width`` x ``height`` texture.

        ``exact`` asks for an image of exactly that size (for wrapping and
        mipmaps), not a size class.
        """
        size = (width, height) if exact else (_size_class(width), _size_class(height))
        return size, format, tuple(sorted(sampler.items())), levels

    def acquire(
        self,
        width: int,
        height: int,
        format: str,
        sampler: dict,
        levels: int = 1,
        exact: bool = False,
    ):
        """Returns ``(slot, reused)``: a free slot that fits, or a new one.

        Args:
            width: The texture's width in pixels.
            height: The texture's height in pixels.
            format: The zengl format.
            sampler: The zengl sampler settings.
            levels: Mipmap levels.
            exact: Make the image exactly ``width`` x ``height`` rather than a
                size class (an Fbo renders into its whole image; wrapping and
                mipmaps need it too).
        """
        self.drain()
        key = self.key_for(width, height, format, sampler, levels, exact)
        free = self._free.get(key)
        if free:
            slot = free.pop()
            del self._lru[slot]
            self._exact.pop(slot, None)
            self._bytes -= self._nbytes(slot)
            slot.premultiplied = slot.bottom_up = False  # an Fbo sets them again
            return slot, True
        self.created += 1
        return TextureSlot(self.ctx.image(key[0], format, levels=levels), key, exact), False

    def release(self, slot: TextureSlot) -> None:
        """Takes back a slot no Texture uses any more."""
        self._free.setdefault(slot.key, []).append(slot)
        self._lru[slot] = None
        if slot.exact:
            self._exact[slot] = None
            if len(self._exact) > _POOL_EXACT_FREE:
                self._drop(next(iter(self._exact)))
        self._bytes += self._nbytes(slot)
        while self._bytes > _POOL_BYTES and len(self._lru) > 1:
            self._drop(next(iter(self._lru)))
            self._bytes_dropped += 1
            if self._bytes_dropped == _POOL_CHURN_WARNING:
                warnings.warn(
                    f"Kiln has freed {self._bytes_dropped} pooled textures to stay under "
                    f"{_POOL_BYTES >> 20} MB: textures are being created faster than they can "
                    "be reused, and each new one costs a pipeline build. Keep a Texture and "
                    "upload() into it instead. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=4,
                )

    def _drop(self, slot: TextureSlot) -> None:
        """Releases a free slot's image and pipelines; warns once on exact-size churn."""
        del self._lru[slot]
        free = self._free[slot.key]
        free.remove(slot)
        if not free:
            del self._free[slot.key]
        self._bytes -= self._nbytes(slot)
        self.pipelines.release_owner(slot)
        self.ctx.release(slot.image)
        self.dropped += 1
        if self._exact.pop(slot, False) is None and not self._exact_warned:
            now = _state.frame_num
            drops = self._exact_drops
            drops[slot.size] = now
            if len(drops) >= _EXACT_CHURN_SIZES:
                for size, frame in list(drops.items()):
                    if frame < now - _EXACT_CHURN_FRAMES:
                        del drops[size]
            if len(drops) >= _EXACT_CHURN_SIZES:
                self._exact_warned = True
                warnings.warn(
                    f"Kiln has freed pooled images of {len(drops)} different exact sizes in "
                    f"{_EXACT_CHURN_FRAMES} frames. An Fbo (or a Texture that repeats, mirrors "
                    "or has mipmaps) gets an image of exactly its size, and every new size "
                    "costs a new image and pipelines: give it a fixed size and keep it, rather "
                    "than one sized to each frame's content. (Warned once.)",
                    RuntimeWarning,
                    stacklevel=5,
                )

    def release_later(self, slot: TextureSlot) -> None:
        """Takes back the slot of a garbage-collected Texture, at the next ``drain``."""
        self._collected.append(slot)

    def drain(self) -> None:
        """Takes back the slots of collected textures (from ``begin_frame`` and ``acquire``)."""
        collected = self._collected
        while collected:
            self.release(collected.pop())

    @staticmethod
    def _nbytes(slot: TextureSlot) -> int:
        n = slot.size[0] * slot.size[1] * _BYTES_PER_PIXEL[slot.format]
        return n * 4 // 3 if slot.levels > 1 else n


class VboStorage:
    """The pooled GPU buffers of a Vbo.

    Like a ``TextureSlot`` it belongs to one Vbo at a time and owns the
    pipelines that draw it (it has a pipeline-cache ``_key``), so they
    outlive the Vbo and serve the next one.

    Attributes:
        key: The pool key, ``(vertex capacity, index capacity, attributes,
            access)``; ``attributes`` is a sorted tuple of ``(buffer, zengl
            format)`` for the buffers besides vertices and indices.
        buffers: The zengl buffers by name: ``"vertices"`` (float32x3),
            ``"colors"`` (unorm8x4, straight alpha), ``"tex_coords"``
            (float32x2), ``"normals"`` (float32x3), ``"@" + name`` for a named
            attribute, and ``"indices"`` (uint32); all but the vertices only if
            the key has them. Each holds its capacity's elements.
        formats: The zengl format of each buffer but the indices; a per-instance
            one ends ``" /i"``.
        generations: Per buffer rewritten mid-frame, every generation of it
            (see "Vbo batch"); ``buffers`` holds the current one.
        current: The buffers whose current generation isn't 0, name -> index.
        read_serial: The frame serial of the last draw of this storage.
        read_gens: The ``VboBinding.gens`` that frame's draws read.
    """

    __slots__ = (
        "_key",
        "key",
        "buffers",
        "formats",
        "generations",
        "current",
        "read_serial",
        "read_gens",
    )

    def __init__(self, key, buffers) -> None:
        self._key = next_owner_key()
        self.key = key
        self.buffers = buffers
        self.formats = {"vertices": "3f", **dict(key[3])}
        self.generations = {}
        self.current = {}
        self.read_serial = -1
        self.read_gens = set()


class VboBinding:
    """What a Vbo segment's pipeline bakes in.

    Its ``_key`` is the pipeline-cache key part ``(storage key, texture slot
    key or 0, mode, indexed, gens)``; the first two are owners, so releasing
    either releases the pipelines.

    Attributes:
        storage: The VboStorage drawn.
        slot: The TextureSlot sampled, or None.
        mode: The PrimitiveMode value, zengl's name of the topology.
        indexed: Drawn with the storage's index buffer.
        gens: The storage's ``current`` generations when drawn, as sorted
            ``(buffer, generation)`` pairs; ``()`` when all are 0.
    """

    __slots__ = ("storage", "slot", "mode", "indexed", "gens", "_key")

    def __init__(self, storage, slot, mode: str, indexed: bool) -> None:
        self.storage = storage
        self.slot = slot
        self.mode = mode
        self.indexed = indexed
        self.gens = tuple(sorted(storage.current.items())) if storage.current else ()
        self._key = (storage._key, 0 if slot is None else slot._key, mode, indexed, self.gens)

    def buffer(self, name: str):
        """The zengl buffer ``name`` of the generation this draw reads."""
        generations = self.storage.generations.get(name)
        if generations is None:
            return self.storage.buffers[name]
        return generations[dict(self.gens).get(name, 0)]

    def __eq__(self, other) -> bool:
        return type(other) is VboBinding and other._key == self._key

    def __hash__(self) -> int:
        return hash(self._key)


# The bytes per element of each built-in Vbo buffer, and their zengl formats.
_VBO_STRIDE = {"vertices": 12, "colors": 4, "tex_coords": 8, "normals": 12, "indices": 4}
_VBO_FORMAT = {"vertices": "3f", "colors": "4nu1", "tex_coords": "2f", "normals": "3f"}
# The uniforms vbo.vert reads; a Vbo draw record carries their values (Renderer2D.push_vbo).
_VBO_UNIFORMS = ("kiln_matrix", "kiln_xf", "kiln_color", "kiln_uv", "kiln_tex")
# Free Vbo storages kept for reuse, up to this many bytes (the most recently freed is always kept).
_VBO_POOL_BYTES = 128 << 20
# At most this many generations of one buffer per frame (see "Vbo batch"); a rewrite
# beyond them renders the frame so far first instead.
_MAX_GENERATIONS = 16


class VboPool:
    """Reuses the GPU buffers of released Vbos.

    The same idea as ``TexturePool``: zengl keeps memory for every pipeline it
    builds, and a pipeline bakes in its buffers, so a Vbo created and dropped
    every frame must not build pipelines every frame. A released or
    garbage-collected Vbo gives its ``VboStorage`` back here, keyed by size
    class and attributes, and the next compatible Vbo takes it with the
    pipelines already built.

    Args:
        ctx: The zengl context.
        pipelines: The renderer's PipelineCache, to drop an evicted storage's pipelines.

    Attributes:
        created: How many storages the pool has created, for tests.
        dropped: How many free storages it has released to stay in budget.
    """

    def __init__(self, ctx, pipelines) -> None:
        self.ctx = ctx
        self.pipelines = pipelines
        self.created = 0
        self.dropped = 0
        self._free = {}  # key -> [storage, ...], most recent last
        self._lru = {}  # storage -> None, oldest first
        self._bytes = 0
        self._collected = []  # storages of collected Vbos, freed at the next safe point

    @staticmethod
    def key_for(
        vertices: int, indices: int, instances: int, attributes: dict, access: str
    ) -> tuple:
        """Returns the pool key for a Vbo of these element counts and buffers.

        Args:
            vertices: The vertex count.
            indices: The index count.
            instances: The largest per-instance attribute's count (0: none).
            attributes: Buffer name -> zengl format, for the buffers besides
                the vertices and indices (per-instance formats end ``" /i"``).
            access: The zengl buffer access hint.
        """
        return (
            _count_class(vertices),
            _count_class(indices) if indices else 0,
            _count_class(instances) if instances else 0,
            tuple(sorted(attributes.items())),
            access,
        )

    def acquire(self, key: tuple) -> VboStorage:
        """Returns a free storage with this key, or a new one (``created`` counts those)."""
        self.drain()
        free = self._free.get(key)
        if free:
            storage = free.pop()
            del self._lru[storage]
            self._bytes -= self._nbytes(storage)
            return storage
        self.created += 1
        cap, index_cap, instance_cap, attributes, access = key
        make = self.ctx.buffer
        buffers = {"vertices": make(size=cap * 12, access=access)}
        for name, layout in attributes:
            n = instance_cap if layout.endswith("/i") else cap
            buffers[name] = make(size=n * zengl.calcsize(layout), access=access)
        if index_cap:
            buffers["indices"] = make(size=index_cap * 4, access=access, index=True)
        return VboStorage(key, buffers)

    def release(self, storage: VboStorage) -> None:
        """Takes back a storage no Vbo uses any more, at generation 0."""
        for name in storage.current:
            storage.buffers[name] = storage.generations[name][0]
        storage.current.clear()
        storage.read_serial = -1
        storage.read_gens = set()
        self._free.setdefault(storage.key, []).append(storage)
        self._lru[storage] = None
        self._bytes += self._nbytes(storage)
        while self._bytes > _VBO_POOL_BYTES and len(self._lru) > 1:
            oldest = next(iter(self._lru))
            del self._lru[oldest]
            free = self._free[oldest.key]
            free.remove(oldest)
            if not free:
                del self._free[oldest.key]
            self._bytes -= self._nbytes(oldest)
            self.pipelines.release_owner(oldest)
            for name, buffer in oldest.buffers.items():
                for generation in oldest.generations.get(name, (buffer,)):
                    self.ctx.release(generation)
            self.dropped += 1

    def rewrite_target(self, storage: VboStorage, name: str, serial: int):
        """Returns the buffer a whole rewrite of ``name`` writes into (see "Vbo batch").

        It is the lowest generation of the buffer that no draw of frame
        ``serial`` has read, made on first use, and becomes the current one.
        Returns None when ``_MAX_GENERATIONS`` are all read this frame.
        """
        read = set()
        if storage.read_serial == serial:
            read = {dict(gens).get(name, 0) for gens in storage.read_gens}
        generation = 0
        while generation in read:
            generation += 1
        if generation >= _MAX_GENERATIONS:
            return None
        generations = storage.generations.get(name)
        if generations is None:
            if generation == 0:
                return storage.buffers[name]  # the usual case: no draw read it this frame
            # buffers[name] is generation 0 until a first switch.
            generations = storage.generations[name] = [storage.buffers[name]]
        while len(generations) <= generation:
            size = generations[0].size
            index = name == "indices"
            generations.append(self.ctx.buffer(size=size, access=storage.key[-1], index=index))
        storage.buffers[name] = generations[generation]
        if generation:
            storage.current[name] = generation
        else:
            storage.current.pop(name, None)
        return generations[generation]

    def release_later(self, storage: VboStorage) -> None:
        """Takes back the storage of a garbage-collected Vbo, at the next ``drain``."""
        self._collected.append(storage)

    def drain(self) -> None:
        """Takes back the storages of collected Vbos (from ``begin_frame`` and ``acquire``)."""
        collected = self._collected
        while collected:
            self.release(collected.pop())

    @staticmethod
    def _nbytes(storage: VboStorage) -> int:
        buffers = storage.buffers
        extra = sum(b.size for gens in storage.generations.values() for b in gens[1:])
        return sum(b.size for b in buffers.values()) + extra


# Blend state per mode, for premultiplied shader output (k = a * coverage).
# The alpha channel always composes "over", so the target stays opaque over an
# opaque background. At k = 1 every mode is the standard GL blend equation.
_ALPHA_OVER = {"src_alpha": "one", "dst_alpha": "one_minus_src_alpha", "op_alpha": "add"}
# Leaves the colour as it is: for a pass that only draws depths.
_KEEP = {
    "enable": True,
    "src_color": "zero",
    "dst_color": "one",
    "src_alpha": "zero",
    "dst_alpha": "one",
}
_BLEND = {
    Blend.REPLACE: None,
    # src * k + dst * (1 - k)
    Blend.ALPHA: {
        "enable": True,
        "src_color": "one",
        "dst_color": "one_minus_src_alpha",
        "op_color": "add",
        **_ALPHA_OVER,
    },
    # dst + src * k
    Blend.ADD: {
        "enable": True,
        "src_color": "one",
        "dst_color": "one",
        "op_color": "add",
        **_ALPHA_OVER,
    },
    # dst - src * k
    Blend.SUBTRACT: {
        "enable": True,
        "src_color": "one",
        "dst_color": "one",
        "op_color": "reverse_subtract",
        **_ALPHA_OVER,
    },
    # dst * (1 - k + k * src): no bright halo at AA edges
    Blend.MULTIPLY: {
        "enable": True,
        "src_color": "dst_color",
        "dst_color": "one_minus_src_alpha",
        "op_color": "add",
        **_ALPHA_OVER,
    },
    # dst + src * k * (1 - dst)
    Blend.SCREEN: {
        "enable": True,
        "src_color": "one_minus_dst_color",
        "dst_color": "one",
        "op_color": "add",
        **_ALPHA_OVER,
    },
}


class _ScreenSlot:
    """The presentation image the overlay draws on (see "Overlay"); a pipeline owner.

    Pipelines into it are keyed by its ``_key`` like an Fbo's, but draw in
    window points at the window's viewport, as into the window's target.
    """

    __slots__ = ("_key", "image")

    def __init__(self, image) -> None:
        self._key = next_owner_key()
        self.image = image


_FULLSCREEN_VERT = """#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""
_OPAQUE_ALPHA_FRAG = """#version 330 core
layout (location = 0) out vec4 out_color;
void main() {
    out_color = vec4(0.0, 0.0, 0.0, 1.0);
}
"""


_SCENE_COMPOSITE_FRAG = """#version 330 core
uniform int kiln_blend_disabled;  // 1 for Blend.REPLACE
uniform sampler2D kiln_scene;     // the resolved scene, premultiplied
layout (location = 0) out vec4 out_color;
void main() {
    vec4 c = texelFetch(kiln_scene, ivec2(gl_FragCoord.xy), 0);
    if (kiln_blend_disabled != 0) {
        if (c.a == 0.0) discard;  // no 3D here: REPLACE leaves the target as it is
        c = vec4(c.rgb / c.a, c.a);
    }
    out_color = c;
}
"""


class _SceneImages:
    """The images a scene renders through, for one target; a pipeline owner.

    The images are at least the target's size, grown in ``_TARGET_STEP`` steps like the
    window's target; a scene draws into their bottom-left corner through the viewport.

    Attributes:
        size: The images' size in pixels.
        colour: The multisampled colour image the scene draws into: ``rgba16float`` for a float
            target, which keeps values outside 0-1, and ``rgba8unorm`` for any other.
        depth: The multisampled depth image.
        resolved: The single-sample image ``colour`` is resolved into.
        shadow: The DepthImage of the shadow map, or None until a light first casts shadows.
        ahead: The DepthImage of what is ahead of the camera, or None until an environment is
            first used.
        last_used: The frame number this was last rendered in.
        oversized_frames: Consecutive frames the images were over twice the area needed.
        rendered: True once a scene has drawn into them (the depth holds its depths).
    """

    __slots__ = (
        "_key",
        "colour",
        "depth",
        "last_used",
        "oversized_frames",
        "rendered",
        "resolved",
        "ahead",
        "shadow",
        "size",
    )

    def __init__(self, ctx, size: tuple[int, int], samples: int, floats: bool) -> None:
        self._key = next_owner_key()
        self.rendered = False
        self.size = size
        # 16 bits even for an RGBA32F target: 32 take a fifth longer to draw a heavy scene.
        pixels = "rgba16float" if floats else "rgba8unorm"
        self.colour = ctx.image(size, pixels, samples=samples)
        self.depth = ctx.image(size, "depth24plus", samples=samples)
        self.resolved = ctx.image(size, pixels)
        self.ahead: DepthImage | None = None
        self.shadow: DepthImage | None = None
        self.last_used = _state.frame_num
        self.oversized_frames = 0


# Added to a scene kind whose model matrix mirrors (negative determinant): its own draw, culling
# the other side. A kind is a shape and a detail of at most 256 in the low bits: this bit is free.
_MIRRORED = 1 << 24
# The run kind of the 3D line records (never a primitive's): see ``scene_line_block``.
_SCENE_LINE_RUN = 1 << 25


def _mirrors(model: Matrix4) -> bool:
    """Whether the 4x4 ``model`` mirrors: its upper 3x3 has a negative determinant."""
    size = (
        (model[0] * model[5] - model[1] * model[4]) * model[10]
        + (model[2] * model[4] - model[0] * model[6]) * model[9]
        + (model[1] * model[6] - model[2] * model[5]) * model[8]
    )
    return bool(size < 0.0)  # numpy's own bool where the sketch gave numpy numbers


class _SceneDraw:
    """The pipeline-cache texture part of a scene primitive draw (``Renderer2D._build_scene_draw``).

    Its ``_key`` is ``(-1 - kind, texture slot key or 0)``: the slot is an owner, so releasing
    it releases the pipelines that sample it, and no kind is mistaken for one.

    Attributes:
        kind: The ``primitives3d`` kind drawn.
        slot: The TextureSlot sampled, or None.
    """

    __slots__ = ("_key", "kind", "slot")

    def __init__(self, kind: int, slot) -> None:
        self.kind = kind
        self.slot = slot
        self._key = (-1 - kind, 0 if slot is None else slot._key)


class _SceneVbo:
    """A Vbo or Mesh draw in a scene block: the part of a run that is not a unit primitive.

    A run's key is ``(_SceneVbo, texture)``, one per draw, so each is one draw call with one
    record (the model matrix and the tint). Its ``_key`` is the pipeline-cache texture part:
    the ``VboBinding``'s key and whether the model mirrors.

    Attributes:
        binding: The VboBinding drawn (buffers, texture slot, mode, indexing).
        first: The first vertex (or index).
        count: How many.
        mirrored: The model matrix mirrors, so its triangles are wound the other way.
        lit: The light applies: the Vbo has normals, or draws triangles (flat normals).
        flat: The Vbo has no normals: the fragment shader derives them.
        bounds: Its vertices' ``(centre, half size)``, or None when it draws no surface.
        colors: The Vbo has vertex colours.
        point: The size in pixels of POINTS.
    """

    __slots__ = (
        "_key",
        "binding",
        "bounds",
        "colors",
        "count",
        "first",
        "flat",
        "lit",
        "mirrored",
        "point",
    )

    def __init__(self, binding, first, count, mirrored, vbo, point) -> None:
        self.binding = binding
        self.first = first
        self.count = count
        self.mirrored = mirrored
        self.flat = not vbo.has_normals()
        surface = binding.mode in _TRIANGLE_TOPOLOGIES
        self.lit = not self.flat or surface
        self.bounds = vbo._bounds if surface else None
        self.colors = vbo.has_colors()
        self.point = point
        self._key = (*binding._key, mirrored)


class _SceneRaw:
    """A raw program's draw in a scene block: its matrices come from the block's camera.

    Attributes:
        binding: The VboBinding drawn.
        state: The ShaderState (the program and its uniform values).
        first: The first vertex (or index).
        count: How many.
        instances: How many instances.
        matrices: ``(modelViewProjectionMatrix, modelViewMatrix, projectionMatrix)``.
        color: The tint, straight RGBA.
    """

    __slots__ = ("binding", "color", "count", "first", "instances", "matrices", "state")

    def __init__(self, binding, state, first, count, instances, matrices, color) -> None:
        self.binding = binding
        self.state = state
        self.first = first
        self.count = count
        self.instances = instances
        self.matrices = matrices
        self.color = color


# The PrimitiveMode values whose draws are surfaces, which a light can shade without normals.
_TRIANGLE_TOPOLOGIES = ("triangles", "triangle_strip", "triangle_fan")


class _SceneBlock:
    """The draws of one ``with camera:`` block, while it is open.

    Attributes:
        view: The camera's world to eye matrix; ``projection``: its eye to clip matrix.
        view_projection: The camera's world to clip matrix.
        eye: The camera's position, for the highlight.
        matrix: The 2D matrix to restore at the block's end.
        light: The ``Light`` (or None) of the draws in ``kinds``.
        environment: The name of the room that lights them, or None.
        kinds: The 20-float records so far under both, by ``(kind, texture, surface)``, where
            ``texture`` is ``(slot, uv, uv_max)`` or None, and ``surface`` the ``Surface``
            under an environment, else None.
        parts: ``(light, environment, kinds)`` of the draws before the last change of either.
        resumed: True once a flush rendered some of the block's draws: the rest draw over
            their depths.
    """

    __slots__ = (
        "environment",
        "eye",
        "kinds",
        "light",
        "matrix",
        "parts",
        "projection",
        "resumed",
        "view",
        "view_projection",
    )

    def __init__(self, view_projection: Matrix4, eye, matrix: tuple, style: Style) -> None:
        self.view_projection = view_projection
        self.eye = eye
        self.matrix = matrix
        self.light = style.light
        self.environment = style.environment
        self.kinds = {}
        self.parts = []
        self.resumed = False
        self.view = self.projection = IDENTITY4


class Renderer2D:
    """Batches 2D drawing and renders it into a persistent offscreen image.

    The target is an ``rgba8unorm``
    image at least as large as the framebuffer; each frame draws into its
    ``pixel_size`` corner, which is blitted to the screen. Nothing clears it
    except the background, so turning the automatic background off keeps
    previous frames.

    Args:
        ctx: The zengl context.
        size: Logical size (window points), used for the projection.
        pixel_size: Target size in pixels.

    Attributes:
        bg_color: Background colour as four floats in [0, 1].
        size: The frame's size in points (the projection).
        pixel_size: The frame's size in pixels, the drawn corner of ``target``.
        target: The render target image, possibly larger than ``pixel_size``.
        background_auto: Clear to ``bg_color`` at the start of every frame.
        style: The current style. Change its blend mode only through
            ``set_blend_mode`` or ``restore_style``, and its colour only
            together with its ``_fill_rgba`` (``fill`` does both).
        matrix: The current 2x3 transform as six floats (m00, m01, m10, m11, tx, ty).
        matrix3d: The current 4x4 transform inside a ``with camera:`` block (column-major).
        instances: This frame's SDF and TEX instance records.
        mesh_blocks: This frame's mesh vertex blocks not uploaded yet, (m, 8)
            float32 arrays.
        segments: This frame's draw segments, in order.
        open_batch: The batch of the last segment, or None when the next draw
            must start a new segment.
        open_texture: The Texture of the last segment (TEX, TMESH), else None.
        bound_texture: The Texture that ``Mesh.draw`` samples (``with texture:``), or None.
        current_target: The Fbo draws go to; None is the window's target.
        target_stack: The Fbos being drawn into (``with fbo:``), outermost first, as
            ``(fbo, previous target, matrix, style)``.
        current_shader: The user shader draws run; None is the built-in one.
        pipelines: The PipelineCache every segment's pipeline comes from.
        textures: The TexturePool that Textures store their pixels in.
        vbos: The VboPool that Vbos keep their buffers in.
        font_atlases: The glyph atlases every Font shares, by pixel
            ratio (see ``truetype.py``).
        vbo_draws: This frame's Vbo draw records not rendered yet.
        draw_calls: Draws issued so far this frame (after the frame: in it).
        overlay_shown: This frame's overlay was drawn, so ``present`` shows the
            presentation image rather than ``target`` (see "Overlay").
    """

    # Set by Shader and Texture scopes (``with shader:``, ``with texture:``); None outside them.
    current_shader: "Shader | None"
    bound_texture: "Texture | None"

    def __init__(self, ctx, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.bg_color = DEFAULT_BACKGROUND
        self.background_auto = True
        self.style = Style()
        self.matrix = IDENTITY
        self.matrix3d = IDENTITY4
        # The open ``with camera:`` block, or None; and the scene images made on the first
        # 3D draw (one set per target), with each kind's vertex buffer (see "Scenes (3D)").
        self._scene = None
        self._scene_images = {}
        self._scene_samples = min(SCENE_SAMPLES, ctx.info["max_samples"])
        self._scene_buffers = {}
        self._rooms = {}  # an environment's name -> its Room
        self._warned_unended_fbo = False
        self._warned_unended_shader = False
        # True while flush() renders mid-frame (end_frame then keeps the target stack).
        self._flushing = False
        self.instances = array("f")
        self.segments = []
        self.open_batch = None
        self.open_texture = None
        # The owners (Textures, Fbos, Vbos and Shaders) the pending segments use;
        # it also keeps a drawn Texture alive until its draws are rendered.
        self._used = set()
        # The Textures holding spare images because they are uploaded while drawn (see
        # Texture.upload), swept at each frame start to give the spares back once idle.
        self.streaming = weakref.WeakSet()
        # Records and mesh vertices already uploaded this frame (the watermark).
        self._records_uploaded = 0
        self._mesh_uploaded = 0
        self.current_target = None
        # Fbo targets: (fbo, previous target, matrix, matrix stack, style).
        self.target_stack = []
        self.current_shader = None
        # Textured mesh batch: the Texture that Mesh.draw samples, set by ``with texture:``.
        self.bound_texture = None
        self.draw_calls = 0
        self.target = None
        # Overlay (kiln.Gui): the presentation image, made on the first overlay.
        self._screen = None
        # The image ``read_pixels`` flips the frame into on the GPU, sized to the last read.
        self._flipped = None
        # The window segments' target key: None, or the presentation image in the overlay.
        self._window_slot = None
        self.overlay_shown = False
        # Post effects (see "Post effects"): the window's fx list; the chain that runs it,
        # made on the first run of a non-empty list; whether its result is current.
        self._fx: list = []  # of Bloom, Trails and Shader
        self._post: PostChain | None = None
        # Whether the result is stale at every frame: some effect in fx is a Trails or a Shader.
        self._post_stateful = False
        self._post_step = 0  # the frame number a stateful effect steps by; see present
        self._window_clear = DEFAULT_BACKGROUND  # the colour the window was last cleared to
        self.post_collected: list[PostChain] = []  # chains of collected Fbos, freed at begin_frame
        self._post_image = None
        self._post_valid = False
        self._post_key: tuple = ()  # the effects' values the result was made with
        # Window size in points and framebuffer size in pixels: set by resize, below.
        self.size: tuple[int, int] = (0, 0)
        self.pixel_size: tuple[int, int] = (0, 0)
        self._oversized_frames = 0
        self._clear_pending = True
        # The pending clear's colour. None (the start-up and resize clears) means
        # bg_color as it is at end_frame, so with the automatic background off a
        # window.background in setup still colours the first frame.
        self._clear_color = None
        # While every draw into the window since its last clear was alpha blended (see
        # "Reading the window"), that clear as 8-bit RGBA; None when the window holds
        # opaque colour or any straight-written pixel, which read back as stored.
        self._composited_over = None
        # The same for the presentation image: the window's note when the overlay began, until
        # an overlay draw other than ALPHA drops it.
        self._overlay_composited_over = None
        # Each batch's current length in its own units, for segment first/count.
        self._batch_len = {
            SDF: self._sdf_len,
            MESH: self._mesh_len,
            TEX: self._sdf_len,
            BEND: self._sdf_len,
            TMESH: self._mesh_len,
            VBO: self._vbo_len,
            RAW: self._vbo_len,
            CLEAR: _one,  # a CLEAR segment always counts 1 (first is 0)
            POST: _one,
            SCENE: _one,  # so does a SCENE segment
        }
        self._includes = {
            "kiln_kinds": "\n".join(f"#define {k} {v}" for k, v in SHADER_MACROS.items()),
            "kiln_material": MATERIAL_PRELUDE,
            # The built-in material (see "Materials"); a Shader replaces it.
            "kiln_shade": BUILTIN_SHADE,
            "kiln_scene_surface": (_SHADER_DIR / "scene_surface.glsl").read_text(),
            "kiln_shadow": (_SHADER_DIR / "shadow.glsl").read_text(),
        }
        self._scene_vert = (_SHADER_DIR / "scene.vert").read_text()
        self._scene_frag = (_SHADER_DIR / "scene.frag").read_text()
        self._depth_frag = (_SHADER_DIR / "depth.frag").read_text()
        self._realistic_frag = (_SHADER_DIR / "realistic.frag").read_text()
        self._scene_line_vert = (_SHADER_DIR / "scene_line.vert").read_text()
        self._scene_line_frag = (_SHADER_DIR / "scene_line.frag").read_text()
        self._sdf_vert = (_SHADER_DIR / "sdf.vert").read_text()
        self._sdf_frag = (_SHADER_DIR / "sdf.frag").read_text()
        self._records = ctx.image((_TEXELS_PER_ROW, 1), "rgba32float")
        # Glyph kind: the bitmap font atlas, created once.
        self._glyph_atlas = ctx.image(bitmap_font.ATLAS_SIZE, "r8unorm", bitmap_font.atlas_pixels())
        # Mesh batch state.
        self.mesh_blocks = []
        self._mesh_count = 0
        self._mesh_vert = (_SHADER_DIR / "mesh.vert").read_text()
        self._mesh_frag = (_SHADER_DIR / "mesh.frag").read_text()
        self._mesh_buffer = ctx.buffer(size=4096 * FLOATS_PER_MESH_VERTEX * 4)
        self._tmesh_vert = (_SHADER_DIR / "tmesh.vert").read_text()
        self._tmesh_frag = (_SHADER_DIR / "tmesh.frag").read_text()
        self._white = ctx.image((1, 1), "rgba8unorm", b"\xff\xff\xff\xff")
        # Vbo draws: one record per Vbo.draw, rendered in order (see "Vbo batch").
        self.vbo_draws = []
        self._vbo_vert = (_SHADER_DIR / "vbo.vert").read_text()
        self._tex_vert = (_SHADER_DIR / "tex.vert").read_text()
        self._tex_frag = (_SHADER_DIR / "tex.frag").read_text()
        self._bend_vert = (_SHADER_DIR / "bend.vert").read_text()
        self._shade_frag = (_SHADER_DIR / "post_shade.frag").read_text()
        # Permanent stand-ins that the pipeline templates are built against.
        self._placeholder = ctx.image((1, 1), "rgba8unorm")
        # What a material's unbound sampler2D reads: transparent black.
        self._blank = ctx.image((1, 1), "rgba8unorm", bytes(4))
        self._placeholder_buffer = ctx.buffer(size=FLOATS_PER_MESH_VERTEX * 4)
        # What a raw program's built-in input reads when the Vbo has none, per instance.
        self._raw_defaults_capacity = 1
        self._raw_defaults = ctx.buffer(self._raw_defaults_data(1))
        # Counts frames, for the Vbo generations' "read this frame". It advances at the
        # real end of a frame (end_frame), so the next frame's update and draw share one.
        self.frame_serial = 0
        self._warned_raw_bind = False
        # Every pipeline is built on its first use and kept across frames.
        self.pipelines = PipelineCache(ctx)
        self.textures = TexturePool(ctx, self.pipelines)
        self.vbos = VboPool(ctx, self.pipelines)
        self.font_atlases = {}
        self.pipelines.register(SDF, self._build_sdf)
        self.pipelines.register(MESH, self._build_mesh)
        self.pipelines.register(TEX, self._build_tex)
        self.pipelines.register(BEND, partial(self._build_tex, bent=True))
        self.pipelines.register(TMESH, self._build_tmesh)
        self.pipelines.register(VBO, self._build_vbo)
        self.pipelines.register(RAW, self._build_raw)
        self.pipelines.register(POST, self._build_shade)
        self.pipelines.register(_OPAQUE, self._build_opaque)
        self.pipelines.register(_SCENE_COMPOSITE, self._build_scene_composite)
        self.pipelines.register(_SCENE_DRAW, self._build_scene_draw)
        self.pipelines.register(_SCENE_LINES, self._build_scene_lines)
        self.pipelines.register(_SCENE_RAW, self._build_scene_raw)
        self.pipelines.register(_SCENE_VBO, self._build_scene_vbo)
        self.resize(size, pixel_size)
        if self.target is None:
            raise ValueError(f"Renderer2D needs a non-empty size, got {size} / {pixel_size}")

    def resize(self, size: tuple[int, int], pixel_size: tuple[int, int]) -> None:
        """Matches the target and projection to a new window and framebuffer size.

        A zero width or height (a minimised window) is ignored, so the target
        and its contents survive until the window is restored. A new pixel
        size clears the target, as a new framebuffer would.

        The target image only grows: a frame draws into its bottom-left
        ``pixel_size`` corner through each pipeline's viewport, and
        ``present`` and ``read_pixels`` crop to it. So resizing within the
        image's size just updates uniforms and viewports. The image is
        replaced, and the cached pipelines that draw into it dropped (each
        rebuilds on its next use), only when the frame outgrows it, growing each
        side to a multiple of ``_TARGET_STEP`` pixels so a window dragged
        larger rebuilds every few hundred pixels rather than on every event.
        An image left more than twice the size it needs (after leaving
        fullscreen, say) shrinks at the start of a frame once it has stayed
        that way for ``_SHRINK_AFTER_FRAMES`` frames, so sizes that jump
        back and forth don't rebuild either. zengl keeps about 36 KB of
        memory per rebuild of the pipelines, which rebuilding on every resize
        event turned into a leak.

        Args:
            size: Window size in points.
            pixel_size: Framebuffer size in pixels.
        """
        size = (int(size[0]), int(size[1]))
        pixel_size = (int(pixel_size[0]), int(pixel_size[1]))
        if min(*size, *pixel_size) <= 0:
            return
        if self.target is not None and self.pixel_size == pixel_size and self.size == size:
            return
        self.size = size
        self._post_valid = False
        if self.pixel_size != pixel_size:
            if self._post is not None and self._post_stateful:
                self._post.forget([])  # a history of another size is not a trail
            self.pixel_size = pixel_size
            self._clear_pending = True
            self._clear_color = None
        w, h = pixel_size
        if self.target is None:
            self._new_target(pixel_size)
            return
        cw, ch = self.target.size
        if w <= cw and h <= ch:
            self._update_viewports()
        else:
            # Grow each side to a whole step, never narrowing a side.
            self._new_target((max(_round_up(w), cw), max(_round_up(h), ch)))

    def _new_target(self, size: tuple[int, int]) -> None:
        """Replaces the target with a ``size`` image, keeping the frame drawn so far."""
        old = self.target
        self.release_overlay()  # the next overlay makes its image at the new size
        self._release_post()  # its images are this target's size, and it reads this target
        self.target = self.ctx.image(size, "rgba8unorm")
        if old is not None and not self._clear_pending:
            w, h = self.pixel_size
            old.blit(self.target, offset=(0, 0), size=(w, h), crop=(0, 0, w, h))
        self._oversized_frames = 0
        self._release_target_pipelines()
        if old is not None:
            self.ctx.release(old)

    def _release_target_pipelines(self) -> None:
        """Drops the cached pipelines that draw into the window's target, for a new target."""
        self.pipelines.release_where(lambda key: key[2] is None)

    def _shrink_if_oversized(self) -> None:
        """Shrinks the target once it has been over twice the needed size for a while."""
        w, h = _round_up(self.pixel_size[0]), _round_up(self.pixel_size[1])
        cw, ch = self.target.size
        if cw * ch <= 2 * w * h:
            self._oversized_frames = 0
            return
        self._oversized_frames += 1
        if self._oversized_frames >= _SHRINK_AFTER_FRAMES:
            self._new_target((w, h))

    def _update_viewports(self) -> None:
        """Points every pipeline at the current size, without rebuilding any."""
        viewport = (0, 0, *self.pixel_size)
        ratio = self.pixel_size[0] / self.size[0]
        screen = None if self._screen is None else self._screen._key
        for key, pipeline in self.pipelines.items():
            if key[2] is not None and key[2] != screen:
                continue  # an offscreen target keeps its own size
            pipeline.viewport = viewport
            uniforms = pipeline.uniforms or {}
            if "kiln_size" in uniforms:
                uniforms["kiln_size"].cast("f")[:] = array("f", self.size)
            if "kiln_pixel_ratio" in uniforms:
                uniforms["kiln_pixel_ratio"].cast("f")[0] = ratio

    # --- Pipeline builders (see PipelineCache) -----------------------------------

    def _target_settings(self, blend, target=None) -> dict:
        """The settings every built-in pipeline into ``target`` shares.

        Args:
            blend: The Blend.
            target: None for the window's target, the presentation image's
                ``_ScreenSlot``, or an Fbo's TextureSlot.
        """
        if target is None:
            image, viewport = self.target, (0, 0, *self.pixel_size)
        elif target is self._screen:
            image, viewport = target.image, (0, 0, *self.pixel_size)
        else:
            image, viewport = target.image, (0, 0, *target.size)
        return {"blend": _BLEND[blend], "framebuffer": [image], "viewport": viewport}

    def _projection(self, target=None) -> tuple:
        """Returns ``(kiln_size, kiln_pixel_ratio)`` for ``target``.

        The window projects its size in points (pixels per point: the pixel
        ratio); an Fbo projects its own size in pixels, one pixel per unit.
        """
        if target is None or target is self._screen:
            return self.size, self.pixel_size[0] / self.size[0]
        return target.size, 1.0

    def fringe(self) -> float:
        """Half a pixel of the current target, in drawing units: the AA fringe's half width.

        The window's pixels are ``1 / pixel ratio`` points; an Fbo's are one unit
        whatever the window's ratio.
        """
        if self.current_target is not None:
            return 0.5
        return 0.5 * self.size[0] / self.pixel_size[0]

    def _template_settings(self) -> dict:
        """The placeholder settings a template is built with (it is never rendered)."""
        return {"framebuffer": [self._placeholder], "viewport": (0, 0, 1, 1)}

    def _records_sampler(self, image=None) -> dict:
        return {
            "type": "sampler",
            "binding": 0,
            "image": self._records if image is None else image,
            "min_filter": "nearest",
            "mag_filter": "nearest",
        }

    def _build_sdf(self, blend, target, texture, shader, template):
        if template is None:
            return self._compile(
                SDF,
                shader,
                vertex_shader=self._sdf_vert,
                fragment_shader=self._sdf_frag,
                includes=self._includes,
                layout=[
                    {"name": "kiln_records", "binding": 0},
                    {"name": "kiln_atlas", "binding": 1},  # glyph kind
                ],
                resources=[
                    self._records_sampler(self._placeholder),
                    {"type": "sampler", "binding": 1, "image": self._glyph_atlas},
                ],
                topology="triangle_strip",
                vertex_count=4,
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend, target)
        kwargs["resources"] = [
            self._records_sampler(),
            # glyph kind: the bitmap font atlas, sampled with texelFetch
            {"type": "sampler", "binding": 1, "image": self._glyph_atlas},
        ]
        size, ratio = self._projection(target)
        kwargs["uniforms"] = {
            "kiln_size": size,
            # Strokes are measured in pixels in sdf.frag: points times this ratio.
            "kiln_pixel_ratio": ratio,
            "kiln_base": 0,
            "kiln_blend_disabled": int(blend == Blend.REPLACE),
        }
        self._material_settings(SDF, shader, kwargs, target)
        # The template's compiled program is reused (~55 us vs ~370 us per pipeline).
        return self.ctx.pipeline(template=template, **kwargs)

    def _build_mesh(self, blend, target, texture, shader, template):
        layout = "2f 1f 1f 4f"
        if template is None:
            return self._compile(
                MESH,
                shader,
                vertex_shader=self._mesh_vert,
                fragment_shader=self._mesh_frag,
                includes=self._includes,
                topology="triangles",
                vertex_buffers=zengl.bind(self._placeholder_buffer, layout, 0, 1, 2, 3),
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend, target)
        kwargs["uniforms"] = {
            "kiln_size": self._projection(target)[0],
            "kiln_blend_disabled": int(blend == Blend.REPLACE),
        }
        kwargs["vertex_buffers"] = zengl.bind(self._mesh_buffer, layout, 0, 1, 2, 3)
        self._material_settings(MESH, shader, kwargs, target)
        return self.ctx.pipeline(template=template, **kwargs)

    def _build_tex(self, blend, target, slot, shader, template, bent=False):
        if template is None:
            return self._compile(
                BEND if bent else TEX,
                shader,
                vertex_shader=self._bend_vert if bent else self._tex_vert,
                fragment_shader=self._tex_frag,
                includes=self._includes,
                layout=[
                    {"name": "kiln_records", "binding": 0},
                    {"name": "kiln_texture", "binding": 1},
                ],
                resources=[
                    self._records_sampler(self._placeholder),
                    {"type": "sampler", "binding": 1, "image": self._placeholder},
                ],
                topology="triangles" if bent else "triangle_strip",
                vertex_count=BEND_NX * BEND_NY * 6 if bent else 4,
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend, target)
        kwargs["resources"] = [
            self._records_sampler(),
            {"type": "sampler", "binding": 1, "image": slot.image, **slot.sampler},
        ]
        size, ratio = self._projection(target)
        kwargs["uniforms"] = {
            "kiln_size": size,
            # The anti-aliased edge is measured in pixels: points times this ratio.
            "kiln_pixel_ratio": ratio,
            "kiln_base": 0,
            "kiln_blend_disabled": int(blend == Blend.REPLACE),
            # Set again before every draw (end_frame): the slot may change hands.
            "kiln_premultiplied": int(slot.premultiplied),
        }
        if shader is not None:  # Material.uv only: the built-in program drops it
            kwargs["uniforms"]["kiln_bottom_up"] = int(slot.bottom_up)
        self._material_settings(TEX, shader, kwargs, target)
        return self.ctx.pipeline(template=template, **kwargs)

    # --- Textured mesh batch ---------------------------------------------------

    def _build_tmesh(self, blend, target, slot, shader, template):
        layout = "2f 2f 4nu1 2f 1f"
        if template is None:
            return self._compile(
                TMESH,
                shader,
                vertex_shader=self._tmesh_vert,
                fragment_shader=self._tmesh_frag,
                includes=self._includes,
                layout=[{"name": "kiln_texture", "binding": 0}],
                resources=[{"type": "sampler", "binding": 0, "image": self._placeholder}],
                topology="triangles",
                vertex_buffers=zengl.bind(self._placeholder_buffer, layout, 0, 1, 2, 3, 4),
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend, target)
        sampler = {"image": self._white} if slot is None else {"image": slot.image, **slot.sampler}
        kwargs["resources"] = [{"type": "sampler", "binding": 0, **sampler}]
        kwargs["uniforms"] = {
            "kiln_size": self._projection(target)[0],
            "kiln_blend_disabled": int(blend == Blend.REPLACE),
        }
        kwargs["vertex_buffers"] = zengl.bind(self._mesh_buffer, layout, 0, 1, 2, 3, 4)
        self._material_settings(TMESH, shader, kwargs, target)
        return self.ctx.pipeline(template=template, **kwargs)

    # --- Vbo batch ---------------------------------------------------------------

    def _build_vbo(self, blend, target, binding, shader, template):
        if template is None:
            return self._compile(
                VBO,
                shader,
                vertex_shader=self._vbo_vert,
                fragment_shader=self._tmesh_frag,
                includes=self._includes,
                layout=[{"name": "kiln_texture", "binding": 0}],
                resources=[{"type": "sampler", "binding": 0, "image": self._placeholder}],
                topology="triangles",
                vertex_buffers=[
                    *zengl.bind(self._placeholder_buffer, "3f", 0),
                    *zengl.bind(self._placeholder_buffer, "4nu1", 1),
                    *zengl.bind(self._placeholder_buffer, "2f", 2),
                ],
                **self._template_settings(),
            )
        storage, slot = binding.storage, binding.slot
        buffers, buffer = storage.buffers, binding.buffer
        kwargs = self._target_settings(blend, target)
        sampler = {"image": self._white} if slot is None else {"image": slot.image, **slot.sampler}
        kwargs["resources"] = [{"type": "sampler", "binding": 0, **sampler}]
        kwargs["uniforms"] = {
            "kiln_size": self._projection(target)[0],
            "kiln_blend_disabled": int(blend == Blend.REPLACE),
            "kiln_matrix": (1.0, 0.0, 0.0, 1.0),
            "kiln_xf": (0.0, 0.0, 0.0, 0.0),
            "kiln_color": (1.0, 1.0, 1.0, 1.0),
            "kiln_uv": (1.0, 1.0, 0.0, 0.0),
            "kiln_tex": (1.0, 1.0, 0.0, 1.0),
        }
        vertex_buffers = zengl.bind(buffer("vertices"), "3f", 0)
        # An attribute the Vbo lacks reads one default value, through a buffer stepped per
        # instance (vbo.vert ignores it, but every attribute the program uses must be bound;
        # Kiln's own Vbo drawing is never instanced).
        if "colors" in buffers:
            vertex_buffers += zengl.bind(buffer("colors"), "4nu1", 1)
        else:
            vertex_buffers += zengl.bind(self._placeholder_buffer, "4nu1", 1, instance=True)
        if "tex_coords" in buffers:
            vertex_buffers += zengl.bind(buffer("tex_coords"), "2f", 2)
        else:
            vertex_buffers += zengl.bind(self._placeholder_buffer, "2f", 2, instance=True)
        kwargs["vertex_buffers"] = vertex_buffers
        kwargs["topology"] = binding.mode  # a PrimitiveMode value is zengl's name
        if binding.indexed:
            kwargs["index_buffer"] = buffer("indices")
        self._material_settings(VBO, shader, kwargs, target)
        return self.ctx.pipeline(template=template, **kwargs)

    # --- Raw programs (Shader.load) ------------------------------------------------

    def _build_raw(self, blend, target, binding, state, template):
        if template is None:
            return self._compile(RAW, state, topology="triangles", **self._template_settings())
        kwargs = self._target_settings(blend, target)
        kwargs["uniforms"] = {"kiln_blend_disabled": int(blend == Blend.REPLACE)}
        self._raw_buffers(binding, state, kwargs)
        self._material_settings(RAW, state, kwargs, target)
        return self.ctx.pipeline(template=template, **kwargs)

    def _build_scene_raw(self, blend, images, binding, state, template):
        """Builds the raw pipeline drawing ``binding`` into the scene ``images``, depth-tested."""
        if template is None:
            return self._build_raw(None, None, None, state, None)
        kwargs = {
            "blend": _BLEND[Blend.ALPHA],  # premultiplied over, in draw order
            "framebuffer": [images.colour, images.depth],
            "viewport": (0, 0, *images.size),
            "depth": {"func": "less", "write": True},
            "uniforms": {"kiln_blend_disabled": 0},
        }
        self._raw_buffers(binding, state, kwargs)
        self._material_settings(RAW, state, kwargs)
        return self.ctx.pipeline(template=template, **kwargs)

    def _raw_buffers(self, binding, state, kwargs: dict) -> None:
        """Sets ``kwargs``' vertex buffers, topology and index buffer for a raw draw."""
        buffers, buffer = binding.storage.buffers, binding.buffer
        vertex_buffers = []
        formats = binding.storage.formats
        for name, location in state.program.active_attributes.items():
            if location >= RAW_FIRST_NAMED_LOCATION:  # a named attribute (Vbo._check_raw)
                source = "@" + name
                vertex_buffers += zengl.bind(buffer(source), formats[source], location)
                continue
            _, _, source, layout = RAW_ATTRIBUTES[name]
            if source in buffers:
                vertex_buffers += zengl.bind(buffer(source), layout, location)
            else:  # a constant, one element per instance
                offset = self._raw_default_offset(name)
                vertex_buffers += zengl.bind(
                    self._raw_defaults, layout, location, offset=offset, instance=True
                )
        kwargs["vertex_buffers"] = vertex_buffers
        kwargs["topology"] = binding.mode  # a PrimitiveMode value is zengl's name
        if binding.indexed:
            kwargs["index_buffer"] = buffer("indices")

    @staticmethod
    def _raw_defaults_data(capacity: int) -> bytes:
        """``capacity`` white colours, then as many (0, 0, 1) normals and (0, 0) texcoords."""
        normals = np.tile(np.array([0.0, 0.0, 1.0], np.float32), capacity).tobytes()
        return b"\xff" * (4 * capacity) + normals + bytes(8 * capacity)

    def _raw_default_offset(self, name: str) -> int:
        """Where the constants of the built-in input ``name`` start in ``_raw_defaults``."""
        capacity = self._raw_defaults_capacity
        return {"color": 0, "normal": 4 * capacity, "texcoord": 16 * capacity}[name]

    def _raw_defaults_for(self, instances: int, storage, program) -> None:
        """Grows ``_raw_defaults`` to ``instances`` elements if this draw reads them.

        The constants are one element per instance (zengl steps an attribute
        per vertex or per instance, never not at all), so an instanced draw
        of a Vbo lacking a built-in input its program uses needs ``instances``
        copies. The buffer only grows, by size class; the RAW pipelines,
        which bake in its offsets, are released to be built again.
        """
        if instances <= self._raw_defaults_capacity:
            return
        if all(
            location >= RAW_FIRST_NAMED_LOCATION or RAW_ATTRIBUTES[name][2] in storage.buffers
            for name, location in program.active_attributes.items()
        ):
            return
        self.pipelines.release_where(lambda key: key[0] in (RAW, _SCENE_RAW))
        self.ctx.release(self._raw_defaults)
        self._raw_defaults_capacity = capacity = _count_class(instances)
        self._raw_defaults = self.ctx.buffer(self._raw_defaults_data(capacity))

    def _raw_target_values(self, target) -> tuple:
        """Returns ``(projectionMatrix, resolution, pixelRatio)`` for a raw program in ``target``.

        The projection maps drawing units (window points, or an Fbo's pixels)
        to clip space with y down, and z to 0 (Kiln draws in 2D).
        """
        (w, h), ratio = self._projection(target)
        pixels = self.pixel_size if target is None or target is self._screen else target.size
        projection = (2.0 / w, 0.0, 0.0, 0.0, 0.0, -2.0 / h, 0.0, 0.0)
        projection += (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 1.0)
        return array("f", projection), array("f", pixels), array("f", (ratio,))

    # --- Materials: a Shader's code in the built-in pipelines -------------

    def _compile(self, kind: int, state, **kwargs):
        """Builds ``kind``'s template from source: built in, or with ``state``'s material.

        For a material, the user's ``shade()`` replaces the built-in one, its
        sampler2D uniforms get the bindings after the built-in ones (stand-ins
        until a texture is bound), and the uniforms the compiled program
        actually uses are found once and kept on the program for the
        pipelines built from this template. A compile error raises
        ShaderError, with the user's line numbers.
        """
        if state is None:
            return self.ctx.pipeline(**kwargs)
        program = state.program
        attributes = None
        if program.raw:
            # The user's whole program; its vertex inputs bound to placeholders.
            kwargs["vertex_shader"] = program.vertex_source
            kwargs["fragment_shader"] = program.fragment_source
            candidates = dict.fromkeys(program.uniform_names)
            attributes = dict(program.attributes)
        else:
            kwargs["includes"] = {**self._includes, "kiln_shade": program.include}
            # Every uniform the pipelines may set, and every texture.
            candidates = dict.fromkeys(
                (
                    "kiln_size",
                    "kiln_pixel_ratio",
                    "kiln_base",
                    "kiln_blend_disabled",
                    "kiln_premultiplied",
                    "kiln_bottom_up",
                    *(_VBO_UNIFORMS if kind == VBO else ()),
                    *program.uniform_names,
                )
            )
        layout, resources = kwargs.get("layout", []), kwargs.get("resources", [])
        samplers = {name: MATERIAL_SAMPLER_BINDING + i for i, name in enumerate(program.samplers)}
        # Uniforms, textures and vertex inputs the compiler removed (unused) raise
        # KeyError or ValueError: drop them and retry.
        while True:
            kwargs["layout"] = layout + [{"name": n, "binding": b} for n, b in samplers.items()]
            kwargs["resources"] = resources + [
                {"type": "sampler", "binding": b, "image": self._placeholder}
                for b in samplers.values()
            ]
            if attributes is not None:
                kwargs["vertex_buffers"] = [
                    bound
                    for name, location in attributes.items()
                    for bound in zengl.bind(
                        self._placeholder_buffer, program.attribute_formats[name], location
                    )
                ]
            try:
                pipeline = self.ctx.pipeline(uniforms=candidates, **kwargs)
                break
            except KeyError as error:
                name = re.search(r'Uniform "([^"]+)" does not exist', str(error))
                if name is None or name.group(1) not in candidates:
                    raise
                del candidates[name.group(1)]
            except ValueError as error:
                name = re.search(r'Cannot set layout binding for "([^"]+)"', str(error))
                if name is not None and name.group(1) in samplers:
                    del samplers[name.group(1)]
                    continue
                unused = re.search(r"Invalid vertex attribute location (\d+)", str(error))
                if attributes and unused and int(unused.group(1)) in attributes.values():
                    location = int(unused.group(1))
                    attributes = {n: loc for n, loc in attributes.items() if loc != location}
                    continue
                raise program.error(str(error), MATERIAL_KINDS.get(kind, "an fx list")) from None
        program.active[kind] = (frozenset(candidates), frozenset(samplers))
        if attributes is not None:
            program.active_attributes = attributes
        return pipeline

    def _material_settings(self, kind: int, state, kwargs: dict, target=None) -> None:
        """Gives a pipeline built from a material's template its textures and uniforms.

        A no-op for the built-in material (``state`` None). The uniforms are
        the ones the program uses (see ``_compile``); ShaderState.apply
        writes their values before each of the pipeline's draws.
        ``kiln_pixel_ratio`` (Material.position) is ``target``'s: 1 in an Fbo.
        """
        if state is None:
            return
        active, active_samplers = state.program.active[kind]
        given = kwargs["uniforms"]
        given.setdefault("kiln_pixel_ratio", self._projection(target)[1])
        kwargs["uniforms"] = {name: given.get(name) for name in active}
        samplers = []
        for i, (name, slot) in enumerate(zip(state.program.samplers, state.slots, strict=True)):
            if name not in active_samplers:
                continue  # unused by this kind's compiled program
            sampler = {"type": "sampler", "binding": MATERIAL_SAMPLER_BINDING + i}
            if slot is None:
                sampler["image"] = self._blank
            else:
                sampler.update(image=slot.image, **slot.sampler)
            samplers.append(sampler)
        kwargs["resources"] = kwargs.get("resources", []) + samplers

    def _build_shade(self, blend, target, texture, shader, template):
        """A Shader's pass in an fx list, from the FrameSlot ``texture`` to the one ``target``."""
        if template is None:
            return self._compile(
                POST,
                shader,
                vertex_shader=_FULLSCREEN_VERT,
                fragment_shader=self._shade_frag,
                includes=self._includes,
                layout=[{"name": "kiln_frame", "binding": 0}],
                resources=[{"type": "sampler", "binding": 0, "image": self._placeholder}],
                topology="triangles",
                vertex_count=3,
                **self._template_settings(),
            )
        source = {
            "type": "sampler",
            "image": texture.image,
            "min_filter": "linear",
            "mag_filter": "linear",
            "wrap_x": "clamp_to_edge",
            "wrap_y": "clamp_to_edge",
        }
        kwargs = {
            "framebuffer": [target.image],
            "resources": [{**source, "binding": 0}],
            "uniforms": {"kiln_blend_disabled": 0},
        }
        self._material_settings(POST, shader, kwargs)
        if "frame" in shader.program.samplers:  # the frame, whatever the user bound to it
            binding = MATERIAL_SAMPLER_BINDING + shader.program.samplers.index("frame")
            kwargs["resources"] = [
                {**source, "binding": binding} if r["binding"] == binding else r
                for r in kwargs["resources"]
            ]
        return self.ctx.pipeline(template=template, viewport=(0, 0, 1, 1), **kwargs)

    def _build_opaque(self, blend, target, texture, shader, template):
        if template is None:
            return self.ctx.pipeline(
                vertex_shader=_FULLSCREEN_VERT,
                fragment_shader=_OPAQUE_ALPHA_FRAG,
                # rgb = dst, alpha = 1: the fragment's alpha replaces the target's.
                blend={
                    "enable": True,
                    "src_color": "zero",
                    "dst_color": "one",
                    "op_color": "add",
                    "src_alpha": "one",
                    "dst_alpha": "zero",
                    "op_alpha": "add",
                },
                topology="triangles",
                vertex_count=3,
                **self._template_settings(),
            )
        settings = self._target_settings(Blend.REPLACE, target)
        return self.ctx.pipeline(
            template=template, framebuffer=settings["framebuffer"], viewport=settings["viewport"]
        )

    def _build_scene_composite(self, blend, target, images, shader, template):
        if template is None:
            return self.ctx.pipeline(
                vertex_shader=_FULLSCREEN_VERT,
                fragment_shader=_SCENE_COMPOSITE_FRAG,
                layout=[{"name": "kiln_scene", "binding": 0}],
                resources=[self._scene_sampler(self._placeholder)],
                uniforms={"kiln_blend_disabled": 0},
                topology="triangles",
                vertex_count=3,
                **self._template_settings(),
            )
        kwargs = self._target_settings(blend, target)
        kwargs["resources"] = [self._scene_sampler(images.resolved)]
        kwargs["uniforms"] = {"kiln_blend_disabled": int(blend == Blend.REPLACE)}
        return self.ctx.pipeline(template=template, **kwargs)

    @staticmethod
    def _scene_sampler(image) -> dict:
        return {
            "type": "sampler",
            "binding": 0,
            "image": image,
            "min_filter": "nearest",
            "mag_filter": "nearest",
        }

    def _sdf_len(self) -> int:
        return len(self.instances) // FLOATS_PER_INSTANCE

    def append_records(self, block: np.ndarray) -> None:
        """Appends a block of SDF records to the current segment, in order.

        Args:
            block: A C-contiguous float32 array of shape (n, 20) laid out as in
                the module docstring.
        """
        if len(block) == 0:
            return
        if self.open_batch != SDF:
            self.open_segment(SDF)
        # block.data is a memoryview sharing the block's memory, so this is the only copy.
        self.instances.frombytes(block.data.cast("B"))

    def _discard_batches(self) -> None:
        """Empties the frame's batches and resets the upload watermark (a new frame)."""
        del self.instances[:]
        self._records_uploaded = 0
        self._mesh_count = self._mesh_uploaded = 0
        self._discard_pending()

    def _discard_pending(self) -> None:
        """Drops the draws not rendered yet, keeping the records already uploaded."""
        del self.instances[self._records_uploaded * FLOATS_PER_INSTANCE :]
        self.mesh_blocks.clear()
        self._mesh_count = self._mesh_uploaded
        self._segments_done()

    def _segments_done(self) -> None:
        self.segments.clear()
        self.vbo_draws.clear()
        self._used.clear()
        self.open_batch = None
        self.open_texture = None

    def open_segment(
        self, batch: int, texture=None, vbo=None, mode: str = "", indexed: bool = False
    ) -> None:
        """Starts a draw segment for ``batch`` with the current blend mode, target and shader.

        A segment that received no draws is dropped, and when the segment
        before it has the same key it is reopened instead, so toggling a mode
        back and forth without drawing costs no extra draw.

        Args:
            batch: The batch the next draws append to (``SDF``, ``MESH`` or ``TEX``).
            texture: The Texture the next TEX, TMESH or VBO draws sample, or
                None. The segment keeps its ``TextureSlot``.
            vbo: The Vbo the next VBO draws read (with ``mode``, a PrimitiveMode
                value, and ``indexed``); None for other batches.

        Raises:
            ValueError: ``texture``, or a texture the current shader samples,
                is the texture of the Fbo being drawn into (a feedback loop).
        """
        if self._scene is not None:
            raise RuntimeError("2D shapes draw after `with camera:`, not inside it")
        target = self.current_target
        if target is not None and texture is not None and texture._slot is target._slot:
            raise ValueError(
                "Can't draw an Fbo's texture into the same Fbo (a feedback loop): draw into a "
                "second Fbo and swap them each step (ping-pong)"
            )
        shader = self.current_shader
        if shader is not None and shader._raw != (batch == RAW):
            raise RuntimeError(
                "A raw shader (Shader.load) draws Vbos and Meshes only: draw shapes, text and "
                "images with a material (load_material), or after the raw shader's end()"
            )
        if target is not None and shader is not None and shader._samples(target._slot):
            raise ValueError(
                "Can't sample an Fbo's texture in a shader while drawing into that Fbo "
                "(a feedback loop): draw into a second Fbo and swap them each step (ping-pong)"
            )
        segments = self.segments
        if segments:
            self._close_segment()
            if segments[-1][3] == 0:
                segments.pop()
        self.open_texture = texture
        blend = self.style.blend
        used = self._used
        if texture is not None:
            used.add(texture)
            texture._drawn = _state.frame_num  # the GPU may read it for a few frames
            texture = texture._slot
        if vbo is not None:
            used.add(vbo)
            storage = vbo._storage
            texture = VboBinding(storage, texture, mode, indexed)
            # What this frame's draws read (the generations, see "Vbo batch").
            if storage.read_serial != self.frame_serial:
                storage.read_serial = self.frame_serial
                storage.read_gens = {texture.gens}
            else:
                storage.read_gens.add(texture.gens)
        if target is not None:
            used.add(target)
            target = target._draw  # the Fbo's image owns the pipelines that draw into it
        else:
            target = self._window_slot  # None, or the presentation image in the overlay
        if shader is not None:
            used.add(shader)
            # The snapshot of its uniforms and textures.
            shader = shader._segment_state(used)
        last = segments[-1] if segments else None
        if not (
            last
            and last[0] == batch
            and last[1] == blend
            and last[4] is target
            and last[5] == texture
            and last[6] is shader
        ):
            segments.append([batch, blend, self._batch_len[batch](), 0, target, texture, shader])
        self.open_batch = batch

    def _close_segment(self) -> None:
        if self.segments:
            seg = self.segments[-1]
            seg[3] = self._batch_len[seg[0]]() - seg[2]

    def set_blend_mode(self, mode: Blend) -> None:
        """Sets the blend mode for subsequent draws, starting a new segment if it changes.

        Args:
            mode: The new blend mode.
        """
        if mode != self.style.blend:
            self.style.blend = mode
            self.open_batch = None

    def restore_style(self, style: Style) -> None:
        """Makes ``style`` current, starting a new segment if the blend mode changes.

        Args:
            style: The style to restore, typically one saved by ``style()``. Its
                ``_fill_rgba`` must match its ``fill``, ``_stroke_rgba`` its
                ``stroke`` and ``_tint_rgba`` its ``tint`` (``style()`` makes sure).
        """
        if style.blend != self.style.blend:
            self.open_batch = None
        self.style = style

    def set_background(self, color: tuple[float, float, float, float]) -> None:
        """Sets the background colour and clears the target to it.

        This erases everything drawn so far this frame.
        Inside an Fbo it clears the Fbo, and the window's background colour
        is left alone.

        Args:
            color: The colour as four floats in [0, 1].
        """
        self._reject_clear_in_scene()
        if self.current_target is None:
            self.bg_color = color
        self.clear(color)

    def _reject_clear_in_scene(self) -> None:
        """Raises inside ``with camera:``: a clear would run before the whole block."""
        if self._scene is not None:
            raise RuntimeError(
                "background() and clear() draw before or after `with camera:`, not inside it"
            )

    def set_background_color(self, color: tuple[float, float, float, float]) -> None:
        """Sets the colour the automatic clear uses, without clearing now.

        Args:
            color: The colour as four floats in [0, 1].
        """
        self.bg_color = color

    def clear(self, color: tuple[float, float, float, float]) -> None:
        """Clears the target to ``color``, alpha included, erasing this frame's draws so far.

        Like ``set_background`` but leaves the background colour alone.
        Inside an Fbo it clears the Fbo, in order with the draws around it,
        to the colour premultiplied by its alpha, as the Fbo stores colour.

        Args:
            color: The colour as four floats in [0, 1].
        """
        self._reject_clear_in_scene()
        target = self.current_target
        if target is None and not any(seg[4] is not None for seg in self.segments):
            self._clear_color = color
            self._clear_pending = True
            self._discard_pending()
            return
        # An ordered clear: draws into Fbos made before it must still render.
        segments = self.segments
        if segments:
            self._close_segment()
            if segments[-1][3] == 0:
                segments.pop()
        if target is not None:
            self._used.add(target)
            target = target._draw
            # An Fbo holds premultiplied colour, as blending stores it.
            r, g, b, a = color
            color = (r * a, g * a, b * a, a)
        segments.append([CLEAR, tuple(color), 0, 1, target, None, None])
        self.open_batch = None
        self.open_texture = None

    def clear_alpha(self) -> None:
        """Makes every pixel of the target (or the current Fbo) opaque, keeping its colour.

        Draws made so far this frame are flushed first, so they are kept.
        """
        self.flush()
        target = self.current_target
        if target is None:
            self._composited_over = None  # every alpha is 255 now: nothing to undo
        self.pipelines.get(_OPAQUE, None, None if target is None else target._draw)[0].render()
        self.draw_calls += 1

    def flush(self) -> None:
        """Renders this frame's draws so far into the target, mid-frame."""
        if self._scene is not None:  # the open block's draws so far render too; it stays open
            self._queue_scene_block(self._scene)
        # Fbos being drawn into are normal mid-frame: don't end them.
        self._flushing = True
        try:
            self.end_frame()
        finally:
            self._flushing = False

    def flush_if_used(self, owner) -> None:
        """Renders this frame's draws so far if any of them uses ``owner``.

        Call it before changing or freeing a Texture, Fbo, Vbo or Shader,
        so draws already made keep what they drew.
        It is a set lookup, so calling it often is cheap.

        Args:
            owner: A Texture, Fbo, Vbo or Shader.
        """
        if owner in self._used:
            self.flush()

    def release_owner(self, owner) -> None:
        """Releases the cached pipelines of a Texture, Fbo, Vbo or Shader being released.

        Draws of ``owner`` already made this frame are rendered first, so
        releasing it right after drawing it keeps the drawing.

        Args:
            owner: The object being released, with a ``_key``.
        """
        self.flush_if_used(owner)
        self.pipelines.release_owner(owner)

    # --- Fbo targets -------------------------------------------------------

    def begin_target(self, fbo) -> None:
        """Redirects drawing into ``fbo`` until ``end_target(fbo)``; calls nest.

        The matrix is reset to identity and the style is saved, so
        ``end_target`` brings back the state from before.

        Args:
            fbo: An allocated Fbo of this renderer.
        """
        if self._scene is not None:
            raise RuntimeError("`with fbo:` can't start inside `with camera:`: enter the Fbo first")
        self.target_stack.append((fbo, self.current_target, self.matrix, self.style.copy()))
        self.current_target = fbo
        self.matrix = IDENTITY
        self.open_batch = None

    def end_target(self, fbo, post: bool = True) -> None:
        """Ends ``begin_target(fbo)``: restores the previous target, matrix and style.

        Args:
            fbo: The Fbo being drawn into.
            post: Whether the end of the block runs the Fbo's effects (``Fbo.clear`` ends its
                own short block without).

        Raises:
            RuntimeError: ``fbo`` is not the Fbo being drawn into.
        """
        stack = self.target_stack
        if not stack or stack[-1][0] is not fbo:
            raise RuntimeError(
                "with fbo: the Fbos must end in the reverse order they began; this Fbo is "
                "not the one entered last (check the order of an ExitStack's scopes)"
                if stack
                else "with fbo: the Fbo is not being drawn into (the frame's end ended it?)"
            )
        self._pop_targets(1, post)

    def unwind_target(self, fbo) -> None:
        """Ends ``fbo`` and every Fbo entered in it, quietly (``with fbo:`` exiting on an error).

        Does nothing if ``fbo`` is not being drawn into.

        Args:
            fbo: An Fbo on the target stack.
        """
        stack = self.target_stack
        for i in range(len(stack) - 1, -1, -1):
            if stack[i][0] is fbo:
                self._pop_targets(len(stack) - i, post=False)  # the block did not complete
                return

    def _pop_targets(self, n: int, post: bool = True) -> None:
        """Ends the ``n`` Fbos entered last, restoring the target, matrix and style from before.

        With ``post`` each one with effects queues them to run (see "Post effects").
        """
        stack = self.target_stack
        entry = stack[-n]
        try:
            for i in range(len(stack) - 1, len(stack) - n - 1, -1):  # innermost first
                if post and stack[i][0]._fx:
                    self.queue_fbo_post(stack[i][0])  # raises for a Shader released since listed
        finally:  # the Fbos have ended all the same: later draws go where they did before
            del stack[-n:]
            _, self.current_target, self.matrix, style = entry
            self.open_batch = None
            self.restore_style(style)

    def _end_unended_targets(self) -> None:
        """Ends the Fbos still open at the frame's end, so events and update draw to the window."""
        if not self._warned_unended_fbo:
            self._warned_unended_fbo = True
            self._warn_at_draw(
                f"Frame {_state.frame_num} ended inside {len(self.target_stack)} "
                "`with fbo:` scopes; Kiln ended them. A scope kept open across methods "
                "(contextlib.ExitStack) must close in the same frame. (Warned once.)"
            )
        self._pop_targets(len(self.target_stack))

    def _flush_target_draws(self) -> None:
        """Renders the draws made before the frame (in setup or update), so they are kept.

        Window draws included: with the automatic background off they stay on screen, whether or
        not Fbo draws are pending too; with it on, the frame's clear covers them.
        """
        if self.segments:
            self.flush()

    # --- Post effects (kiln.window.fx) -----------------------------------------------

    @property
    def fx(self) -> list:
        """The window's effects, in order (a copy); see "Post effects"."""
        return list(self._fx)

    def set_fx(self, effects: list) -> None:
        """Sets the window's effects. An empty list releases the chain's images and pipelines.

        Args:
            effects: A checked list (``post.check_effects``).

        Raises:
            ShaderError: A Shader in it doesn't compile; the list stays as it was.
            RuntimeError: A Shader in it has no material loaded.
        """
        self._fx_states(effects, set())
        self._fx = effects
        self._post_valid = False
        self._post_stateful = any(not isinstance(e, Bloom) for e in effects)
        if not effects:
            self._release_post()
        elif self._post is not None:
            self._post.forget(effects)  # an effect taken out leaves nothing behind

    def _fx_states(self, effects: list, used: set) -> dict:
        """Returns the state each Shader in ``effects`` runs with now, compiling a new one.

        Args:
            effects: A checked list (``post.check_effects``).
            used: Gets the shaders and the textures they sample, as ``open_segment``'s does.

        Raises:
            ShaderError: A Shader doesn't compile.
            RuntimeError: A Shader has no material loaded (or a raw program).
        """
        states = {}
        for shader in effects:
            if isinstance(shader, (Bloom, Trails)):
                continue
            if shader._program is None or shader._raw:
                raise RuntimeError(
                    "fx: a Shader in the list needs a material, vec4 shade(Material m) "
                    f"({'it holds a raw program' if shader._raw else 'nothing is loaded'}); "
                    "call load_material()"
                )
            if shader._renderer is not self:
                shader._compile(self)
            used.add(shader)
            states[shader] = state = shader._segment_state(used)
            self.pipelines.template(POST, state)
        return states

    def shade_frame(self, state, source, target, pixel_size: tuple[int, int], ratio: float) -> None:
        """Runs a Shader's material over a frame: the pass of a Shader in an fx list.

        Args:
            state: The ShaderState it runs with.
            source: The FrameSlot of the image read.
            target: The FrameSlot of the image written.
            pixel_size: The frame's size; it is in the bottom left corner of both images.
            ratio: Pixels per point.
        """
        pipeline, _ = self.pipelines.get(POST, None, target, source, state)
        state.apply(pipeline)
        w, h = pixel_size
        image_w, image_h = source.image.size
        values = {
            "kiln_size": ("f", (w / ratio, h / ratio)),
            "kiln_pixel_ratio": ("f", (ratio,)),
            "kiln_rect_frame": ("f", (0.0, h / image_h, w / image_w, 0.0)),  # top row last
            "kiln_premultiplied_frame": ("i", (1,)),
        }
        for name, (code, value) in values.items():
            view = pipeline.uniforms.get(name)
            if view is not None:  # a material may not use it
                view.cast(code)[:] = array(code, value)
        pipeline.viewport = (0, 0, w, h)
        pipeline.render()

    def _release_post(self) -> None:
        post = self._post
        if post is not None:
            self._post = None
            post.release()
        self._post_image = None
        self._post_valid = False

    def _new_chain(self, target) -> PostChain:
        return PostChain(self.ctx, _FULLSCREEN_VERT, target, self.shade_frame, self.pipelines)

    def _frame_image(self):
        """The window's finished frame so far: the target, or the effects' result over it.

        The effects run when they are first needed after the target changed or an effect's
        values did, and once for the reads and the presentation that follow.
        """
        if not self._fx:
            return self.target
        post = self._post
        if post is None:
            post = self._post = self._new_chain(self.target)
        states = self._fx_states(self._fx, set())
        key = tuple(
            e.settings
            if isinstance(e, (Bloom, Trails))
            else (states[e]._key, *states[e].values.items())
            for e in self._fx
        )
        if not self._post_valid or key != self._post_key:
            ratio = self.pixel_size[0] / self.size[0]
            self._post_image = post.run(
                self._fx, states, self.pixel_size, ratio, self._post_step, self._window_clear
            )
            self._post_key = key
            self._post_valid = True
        return self._post_image

    # --- Post effects on an Fbo (fbo.fx) -----------------------------------------------

    def attach_fbo_post(self, fbo) -> None:
        """Gives an allocated Fbo with effects its drawing image and its chain.

        The Fbo's own image keeps what is shown (``fbo.draw``, ``texture``, ``read``); draws go
        to a second image of the same size and format, the canvas, which starts as a copy of
        what the Fbo holds. The chain reads the canvas.

        Args:
            fbo: An allocated Fbo of this renderer whose ``_fx`` is not empty and that has no
                canvas yet.
        """
        self.flush_if_used(fbo)  # the draws already made go to the image they were made for
        slot = fbo._slot
        canvas, _ = self.textures.acquire(
            fbo.width, fbo.height, slot.format, slot.sampler, exact=True
        )
        slot.image.blit(canvas.image)
        fbo._canvas = fbo._draw = canvas
        fbo._post = self._new_chain(canvas.image)
        fbo._post_step = 0
        self.open_batch = None

    def detach_fbo_post(self, fbo) -> None:
        """Ends an Fbo's effects: its own pixels (the canvas) become what the Fbo holds.

        Args:
            fbo: An allocated Fbo of this renderer with a canvas, whose ``_fx`` is now empty.
        """
        self.flush_if_used(fbo)
        fbo._canvas.image.blit(fbo._slot.image)
        self.release_fbo_post(fbo)

    def release_fbo_post(self, fbo) -> None:
        """Releases an Fbo's canvas and chain, if it has them; the Fbo draws into its own image.

        Args:
            fbo: An Fbo of this renderer.
        """
        canvas, post = fbo._canvas, fbo._post
        fbo._canvas = fbo._post = None
        fbo._draw = fbo._slot
        self.open_batch = None
        if post is not None:
            post.release()
        if canvas is not None:
            self.textures.release(canvas)

    def set_fbo_fx(self, fbo, effects: list) -> None:
        """Sets an allocated Fbo's effects; the result is made with the next render.

        Args:
            fbo: An allocated Fbo of this renderer, not being drawn into.
            effects: A checked list (``post.check_effects``).
        """
        self._fx_states(effects, set())  # one that doesn't compile leaves the list as it was
        had = bool(fbo._fx)
        self.flush_if_used(fbo)
        fbo._fx = effects
        if not effects:
            if had:
                self.detach_fbo_post(fbo)
            return
        if had:
            fbo._post.forget(effects)
        else:
            self.attach_fbo_post(fbo)
        self.queue_fbo_post(fbo, step=False)

    def queue_fbo_post(self, fbo, step: bool = True) -> None:
        """Queues the Fbo's effects to run on its canvas, in order with the draws around it.

        Args:
            fbo: An Fbo with effects.
            step: Whether this moves a stateful effect on a frame: True for a block of drawing
                (or an upload) that ended, False when only the effects changed.
        """
        if step:
            fbo._post_step += 1
        segments = self.segments
        if segments:
            self._close_segment()
            if segments[-1][3] == 0:
                segments.pop()
        self._used.add(fbo)
        states = self._fx_states(fbo._fx, self._used)
        segments.append([POST, (fbo, fbo._post_step, states), 0, 1, fbo._draw, None, None])
        self.open_batch = None
        self.open_texture = None

    def _run_fbo_post(self, fbo, step: int, states: dict) -> None:
        """Runs an Fbo's effects over its canvas and copies the result into the image it shows."""
        post = fbo._post
        if post is None or not fbo._fx:  # released or emptied since it was queued
            return
        result = post.run(fbo._fx, states, (fbo.width, fbo.height), 1.0, step, (0.0, 0.0, 0.0, 0.0))
        result.blit(fbo._slot.image)

    def _frame_composited_over(self, image) -> tuple[int, int, int, int] | None:
        """The ``_composited_over`` note that holds for ``image``, the target or its result.

        Effects keep premultiplied colour valid, so a clear of transparent black still
        reads back as straight alpha; for any other clear the result is the clear, the
        draws and the glow added, and reads back as stored.
        """
        over = self._composited_over
        if image is self.target or over == (0, 0, 0, 0):
            return over
        return None

    # --- Overlay (kiln.Gui) ---------------------------------------------------------

    def begin_overlay(self) -> None:
        """Starts drawing the overlay: on a copy of the frame, in window points, with a fresh style.

        Call it after ``end_frame``. The frame drawn so far is rendered, and its
        pixels copied into the presentation image (made on first use, then
        kept), which the overlay's draws go to: the sketch's canvas, ``target``,
        never holds a panel, so it keeps its art with the automatic background
        off (see "Overlay"). Whatever the sketch left set (an Fbo open, a
        shader active, a transform, a stroke colour, a blend mode) is put aside
        until ``end_overlay``, so the overlay always draws in window points,
        alpha blended, with the default style.
        """
        self.flush()  # the sketch's draws land in its canvas before the copy
        screen = self._screen
        if screen is None:
            screen = self._screen = _ScreenSlot(self.ctx.image(self.target.size, "rgba8unorm"))
        w, h = self.pixel_size
        frame = self._frame_image()  # the canvas, or the effects' result: panels draw over it
        frame.blit(screen.image, offset=(0, 0), size=(w, h), crop=(0, 0, w, h))
        self._overlay_composited_over = self._frame_composited_over(frame)
        self._overlay_saved = (
            self.current_target,
            self.current_shader,
            self.matrix,
            self.style,
        )
        self.current_target = None
        self._window_slot = screen
        self.current_shader = None
        self.matrix = IDENTITY
        self.restore_style(Style())
        self.open_batch = None

    def end_overlay(self) -> None:
        """Ends ``begin_overlay``: renders the overlay, then brings back the sketch's state.

        Until the next ``begin_frame``, ``present`` shows the presentation image.
        """
        try:
            self._render_segments()
        finally:
            self._window_slot = None
            target, shader, self.matrix, style = self._overlay_saved
            self.current_target = target
            self.current_shader = shader
            self.restore_style(style)
            self.open_batch = None
        self.overlay_shown = True

    def release_overlay(self) -> None:
        """Releases the presentation image and its pipelines (the last panel went, or a resize).

        The next ``begin_overlay`` makes a new one.
        """
        screen = self._screen
        if screen is None:
            return
        self._screen = None
        self._overlay_composited_over = None
        self.overlay_shown = False
        self.pipelines.release_owner(screen)
        self.ctx.release(screen.image)

    def begin_frame(self) -> None:
        """Starts a frame: resets the transform and batches, schedules the automatic clear.

        Draws made before the frame (in ``setup`` or ``update``), into Fbos or
        the window, are rendered first, so they are kept (see
        ``_flush_target_draws``).
        """
        if self._scene is not None:  # a `with camera:` kept open across frames: end it
            self.end_scene()
        self._flush_target_draws()
        if self.target_stack:  # an Fbo entered in update and left open: end it as end_frame does
            self._end_unended_targets()
        self.overlay_shown = False
        self.textures.drain()
        self.vbos.drain()
        self.pipelines.drain()
        if self.post_collected:
            while self.post_collected:
                self.post_collected.pop().release()
        if self.streaming:
            now = _state.frame_num
            for texture in list(self.streaming):
                texture._end_stream_if_idle(now)
        if self.current_shader is not None:
            if not self._warned_unended_shader:
                self._warned_unended_shader = True
                self._warn_at_draw(
                    "A frame ended inside a `with shader:` scope (kept open across methods "
                    "through contextlib.ExitStack?); the shader was ended for you."
                )
            self.current_shader = None
        self._shrink_if_oversized()
        if self._post_stateful:  # a frame is stale for a stateful effect even if nothing is drawn
            self._post_valid = False
        if self._scene_images:
            self._sweep_scene_images()
        self.draw_calls = 0
        self.matrix = IDENTITY
        # A texture binding lasts to the end of the frame, like the transform.
        self.bound_texture = None
        self._discard_batches()
        if self.background_auto:
            # The frame's colour is fixed now: a later window.background applies next frame.
            self._clear_color = self.bg_color
            self._clear_pending = True

    def end_frame(self) -> None:
        """Flushes the frame into the target: the clear, then each segment in order.

        Each batch is uploaded once (from the watermark, after a mid-frame
        flush); each segment is then one draw over its range of the batch
        (``kiln_base`` and ``instance_count`` for SDF and TEX records,
        ``first_vertex`` and ``vertex_count`` for mesh vertices), with the
        pipeline the cache keeps for the segment's key.
        At the real end of a frame (not a ``flush``), an Fbo left open is ended,
        after the draws, with a warning once, so the next frame's events and
        ``update`` draw to the window.
        """
        self._render_segments()
        if not self._flushing:
            # The next frame's draws, from its update on, read generations afresh.
            self.frame_serial += 1
            if self.target_stack:
                self._end_unended_targets()

    def _render_segments(self) -> None:
        """The frame's pending clear, then each segment in order (see ``end_frame``)."""
        if self._fx and self._window_slot is None and (self._clear_pending or self.segments):
            self._post_valid = False  # the window's target is about to change
        if self._clear_pending:
            color = self.bg_color if self._clear_color is None else self._clear_color
            self.target.clear_value = color
            self.target.clear()
            self._note_window_clear(color)
            self._clear_pending = False
            self._clear_color = None
        if not self.segments:
            return
        try:
            self._draw_segments()
        except BaseException:
            # What was uploaded stays, the draws not rendered go: the next frame starts clean.
            self._discard_pending()
            raise

    def _note_window_clear(self, color: tuple[float, float, float, float]) -> None:
        """Records the window's clear for ``read_pixels`` (see "Reading the window")."""
        r, g, b, a = (round(min(max(c, 0.0), 1.0) * 255) for c in color)
        # As the 8-bit target holds it, so the effects see the untouched pixels equal to it.
        self._window_clear = (r * _INV255, g * _INV255, b * _INV255, a * _INV255)
        self._composited_over = None if a == 255 else (r, g, b, a)

    def _draw_segments(self) -> None:
        self._close_segment()
        self._upload_records()
        self._upload_mesh()
        get = self.pipelines.get
        draws = 0
        for batch, blend, first, count, target, texture, shader in self.segments:
            if batch == CLEAR:  # an ordered clear; blend holds the colour
                image = self.target if target is None else target.image
                image.clear_value = blend
                image.clear()
                if target is None:
                    self._note_window_clear(blend)
                continue
            if count == 0:
                continue
            if batch == POST:  # an Fbo's effects step; blend holds (fbo, step, states)
                self._run_fbo_post(*blend)
                continue
            if blend != Blend.ALPHA:
                # REPLACE writes straight colour; the other modes undo only over (0, 0, 0, 0).
                if target is None:
                    if self._composited_over is not None and (
                        blend == Blend.REPLACE or any(self._composited_over)
                    ):
                        self._composited_over = None
                elif target is self._screen and self._overlay_composited_over is not None:
                    if blend == Blend.REPLACE or any(self._overlay_composited_over):
                        self._overlay_composited_over = None
            if batch == SCENE:  # the segment's shader slot holds its blocks
                draws += self._render_scene(blend, target, shader)
                continue
            pipeline, base = get(batch, blend, target, texture, shader)
            if shader is not None:
                shader.apply(pipeline)  # the segment's uniform values
            if batch == VBO or batch == RAW:
                uniforms = pipeline.uniforms
                names = _VBO_UNIFORMS if batch == VBO else _RAW_DRAW_UNIFORMS
                views = [(i, uniforms[n].cast("f")) for i, n in enumerate(names) if n in uniforms]
                if batch == RAW:
                    values = self._raw_target_values(target)
                    for name, value in zip(
                        ("projectionMatrix", "resolution", "pixelRatio"), values, strict=True
                    ):
                        if name in shader.program.filled and name not in shader.values:
                            uniforms[name].cast("f")[:] = value
                    if "textureMatrix" in uniforms:
                        uniforms["textureMatrix"].cast("f")[:] = _IDENTITY_4
                k = len(names)
                for draw in self.vbo_draws[first : first + count]:
                    for i, view in views:
                        view[:] = draw[i]
                    pipeline.first_vertex = draw[k]
                    pipeline.vertex_count = draw[k + 1]
                    if batch == RAW:
                        pipeline.instance_count = draw[k + 2]
                    pipeline.render()
                draws += count
                continue
            if batch == MESH or batch == TMESH:
                pipeline.first_vertex = first
                pipeline.vertex_count = count
            else:
                base[0] = first
                pipeline.instance_count = count // 2 if batch == BEND else count
                if batch == TEX or batch == BEND:  # the slot's current pixels ("Textured quads")
                    uniforms = pipeline.uniforms
                    view = uniforms.get("kiln_premultiplied")  # a material may not use it
                    if view is not None:
                        view.cast("i")[0] = texture.premultiplied
                    view = uniforms.get("kiln_bottom_up")
                    if view is not None:
                        view.cast("i")[0] = texture.bottom_up
            pipeline.render()
            draws += 1
        self.draw_calls += draws
        self._segments_done()

    @staticmethod
    def _warn_at_draw(message: str) -> None:
        """Warns with the running sketch's ``draw`` as the location, not Kiln's frame loop."""
        code = getattr(getattr(type(_state.app), "draw", None), "__code__", None)
        if code is None:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        else:
            warnings.warn_explicit(
                message, RuntimeWarning, code.co_filename, code.co_firstlineno, module="kiln"
            )

    def _upload_records(self) -> None:
        """Uploads the records added since the watermark, at their own rows."""
        start, end = self._records_uploaded, self._sdf_len()
        if end <= start:
            return
        self._reserve_rows(-(-end // RECORDS_PER_ROW))
        write = self._records.write
        with memoryview(self.instances) as view:
            i = start
            while i < end:
                row, col = divmod(i, RECORDS_PER_ROW)
                if col == 0 and end - i >= RECORDS_PER_ROW:  # whole rows in one write
                    rows = (end - i) // RECORDS_PER_ROW
                    n, size = rows * RECORDS_PER_ROW, (_TEXELS_PER_ROW, rows)
                else:  # the rest of one row
                    n = min(end - i, RECORDS_PER_ROW - col)
                    size = (n * _TEXELS_PER_RECORD, 1)
                with view[i * FLOATS_PER_INSTANCE : (i + n) * FLOATS_PER_INSTANCE] as chunk:
                    write(chunk, size=size, offset=(col * _TEXELS_PER_RECORD, row))
                i += n
        self._records_uploaded = end

    def _reserve_rows(self, rows: int) -> None:
        height = self._records.size[1]
        if rows <= height:
            return
        while height < rows:
            height *= 2
        # The SDF and TEX pipelines sample the records image. Records already
        # uploaded this frame have been drawn, so the new image needs none of them.
        # (the scene draws read the records too)
        self.pipelines.release_where(
            lambda key: key[0] in (SDF, TEX, BEND, _SCENE_DRAW, _SCENE_LINES, _SCENE_VBO)
        )
        self.ctx.release(self._records)
        self._records = self.ctx.image((_TEXELS_PER_ROW, height), "rgba32float")

    # --- Scenes (3D) -----------------------------------------------------------

    def begin_scene(self, camera) -> None:
        """Starts a ``with camera:`` block: 3D draws until ``end_scene``, 2D draws raise.

        The open 2D segment is closed, the 2D matrix saved (``end_scene`` restores it) and
        the 3D matrix reset to identity.

        Args:
            camera: The Camera whose view and projection the block's draws use.

        Raises:
            RuntimeError: A camera block is already open.
            ValueError: The camera's position and target coincide, or its up is parallel
                to the line of sight.
        """
        if self._scene is not None:
            raise RuntimeError("`with camera:` blocks can't nest: end the first before the next")
        target = self.current_target
        width, height = self.size if target is None else target._slot.size
        view_projection = camera.view_projection(width / height)
        segments = self.segments
        if segments:
            self._close_segment()
            if segments[-1][3] == 0:
                segments.pop()
        self._scene = _SceneBlock(view_projection, camera.position, self.matrix, self.style)
        self._scene.view, self._scene.projection = camera.matrices(width / height)
        self.matrix3d = IDENTITY4
        # Nothing equals this, so every 2D draw goes through open_segment, which raises.
        self.open_batch = SCENE
        self.open_texture = None

    def end_scene(self) -> None:
        """Ends ``begin_scene``: queues the block as a scene segment and restores the 2D matrix.

        A block with no draws leaves nothing behind, and makes no images.
        """
        block = self._scene
        if block is None:
            return
        self._scene = None
        self.matrix = block.matrix
        self.open_batch = None
        self._queue_scene_block(block)

    def _queue_scene_block(self, block: _SceneBlock) -> None:
        """Queues the block's draws so far as a scene segment and empties them.

        ``end_scene`` calls it for the block's end, ``flush`` for a block that stays open: the
        block's later draws then draw over the depths of these (see ``_SceneBlock.resumed``).
        """
        parts = [*block.parts, (block.light, block.environment, block.kinds)]
        block.parts = []
        block.kinds = {}
        entries = []
        instances = self.instances
        continues = block.resumed  # only the rest of a block cut by a flush keeps its depths
        for light, environment, kinds in parts:
            if not kinds:
                continue
            runs = []
            for (kind, texture, surface), records in kinds.items():
                runs.append((kind, texture, surface, self._sdf_len(), len(records) // 20))
                instances.extend(records)
            entries.append((block.view_projection, block.eye, light, environment, runs, continues))
            continues = True  # a change of light splits one block: its parts share the depths
        if not entries:
            return
        target = self.current_target
        if target is not None:
            self._used.add(target)
            target = target._draw  # its canvas when it has effects (see "Post effects")
        else:
            target = self._window_slot
        blend = self.style.blend
        segments = self.segments
        last = segments[-1] if segments else None
        # Blocks merge into one pass only under ALPHA, where compositing the merged pass once
        # equals compositing each block over the one before. Any other blend would blend the
        # blocks "over" each other first: each block is a layer in the segment's blend mode.
        if (
            last is not None
            and last[0] == SCENE
            and last[1] == blend == Blend.ALPHA
            and last[4] is target
        ):
            last[6].extend(entries)
        else:
            segments.append([SCENE, blend, 0, 1, target, None, entries])
        block.resumed = True

    def scene_draw(
        self,
        kind: int,
        model: Matrix4,
        rgba: tuple[float, float, float, float],
        texture=None,
    ) -> None:
        """Adds one instance of the primitive ``kind`` to the open ``with camera:`` block.

        It is lit by the current style's light (``style.light``): a draw made under another
        light than the one before it starts a new part of the block.

        Args:
            kind: A ``primitives3d`` kind, such as ``primitives3d.BOX``.
            model: The 4x4 matrix from the unit shape to world space. A mirroring one
                (negative determinant) still shows the shape's outside.
            rgba: The straight RGBA colour, four floats in [0, 1]; a texture's texels
                are multiplied by it.
            texture: The Texture sampled by the shape's uvs, or None for the plain colour.

        Raises:
            RuntimeError: No ``with camera:`` block is open, or a material is active.
            ValueError: ``texture`` is the texture of the Fbo being drawn into.
        """
        block = self._scene
        if block is None:
            raise RuntimeError("3D shapes draw inside `with camera:`; draw them in its block")
        self._reject_material_in_scene()
        if (
            (model[0] * model[5] - model[1] * model[4]) * model[10]
            + (model[2] * model[4] - model[0] * model[6]) * model[9]
            + (model[1] * model[6] - model[2] * model[5]) * model[8]
        ) < 0.0:  # a mirrored model turns triangles inside out: cull the other side
            kind |= _MIRRORED
        if texture is not None:
            texture = self._scene_texture(texture)
        kinds, surface = self._scene_kinds()
        key = (kind, texture, surface)
        records = kinds.get(key)
        if records is None:
            records = kinds[key] = array("f")
        records.frombytes(_PACK_SCENE(*model, *rgba))

    def _scene_texture(self, texture) -> tuple:
        """Notes that a scene draw samples ``texture`` and returns its part of a run's key.

        Raises:
            ValueError: It is the texture of the Fbo being drawn into.
        """
        target = self.current_target
        if target is not None and texture._slot is target._slot:
            raise ValueError(
                "Can't draw an Fbo's texture into the same Fbo (a feedback loop): draw into "
                "a second Fbo and swap them each step (ping-pong)"
            )
        self._used.add(texture)
        texture._drawn = _state.frame_num  # the GPU may read it for a few frames
        return (texture._slot, texture._uv, texture._uv_max)

    def _scene_kinds(self) -> tuple:
        """The open block's records for the current light, and the surface to key them by.

        A change of the light or the environment starts a new part of the block. The surface
        is None without an environment: it changes nothing then, so it splits no run.
        """
        block = self._scene
        style = self.style
        light, environment = style.light, style.environment
        if light != block.light or environment != block.environment:
            if block.kinds:
                block.parts.append((block.light, block.environment, block.kinds))
                block.kinds = {}
            block.light = light
            block.environment = environment
        return block.kinds, None if environment is None else style.surface

    def _note_vbo_read(self, vbo, texture, mode: str, indexed: bool) -> VboBinding:
        """Returns the VboBinding of a draw of ``vbo`` and notes what this frame reads of it."""
        self._used.add(vbo)
        if texture is not None:
            self._used.add(texture)
            texture._drawn = _state.frame_num  # the GPU may read it for a few frames
            texture = texture._slot
        storage = vbo._storage
        binding = VboBinding(storage, texture, mode, indexed)
        if storage.read_serial != self.frame_serial:  # the generations, see "Vbo batch"
            storage.read_serial = self.frame_serial
            storage.read_gens = {binding.gens}
        else:
            storage.read_gens.add(binding.gens)
        return binding

    def _reject_material_in_scene(self) -> None:
        """Raises when a material (``with shader:``, not a raw program) is active in a block."""
        shader = self.current_shader
        if shader is not None and not shader._raw:
            raise RuntimeError(
                "Materials (`with shader:`) don't apply inside `with camera:`: 3D shapes draw "
                "with Kiln's own shading; only raw programs (Shader.load) draw in a camera"
            )

    def _scene_vbo_draw(
        self, vbo, texture, mode: str, indexed: bool, first: int, count: int
    ) -> None:
        """Adds a draw of ``vbo``'s buffers to the open block, at the current 3D matrix.

        Lit by the style's light with the Vbo's normals (flat normals without them), tinted by
        ``tint``, and textured by ``texture`` through the uvs (texel (0, 0) without them, as
        in 2D). Both sides of a triangle draw, as a plane's do (see ``_build_scene_vbo``).

        Raises:
            RuntimeError: A material (``with shader:``) is active.
            ValueError: ``texture`` is the texture of the Fbo being drawn into.
        """
        self._reject_material_in_scene()
        key = None if texture is None else self._scene_texture(texture)
        model = self.matrix3d
        binding = self._note_vbo_read(vbo, texture, mode, indexed)
        target = self.current_target
        point = (
            self.style.stroke_width * self._projection(None if target is None else target._slot)[1]
        )
        draw = _SceneVbo(binding, first, count, _mirrors(model), vbo, point)
        records = array("f")
        records.frombytes(_PACK_SCENE(*model, *self.style._tint_rgba))
        kinds, surface = self._scene_kinds()
        kinds[(draw, key, surface)] = records

    def scene_model_draw(self, vbo, texture, surface, records: np.ndarray) -> None:
        """Adds copies of one part of a ``kiln.Model`` to the open ``with camera:`` block.

        Args:
            vbo: The part's Vbo, triangles with indices and every attribute.
            texture: Its colour's Texture, or None.
            surface: Its Surface, which counts under an environment.
            records: ``(n, 20)`` float32 scene records, one a copy.

        Raises:
            RuntimeError: A material (``with shader:``) is active.
        """
        self._reject_material_in_scene()
        key = None if texture is None else self._scene_texture(texture)
        if surface.maps is not None:
            for picture in surface.maps[:2]:
                if picture is not None:
                    self._scene_texture(picture)
        binding = self._note_vbo_read(vbo, texture, "triangles", True)
        mirrored = _mirrors(self.matrix3d)
        draw = _SceneVbo(binding, 0, vbo.index_count, mirrored, vbo, 1.0)
        kinds, style_surface = self._scene_kinds()
        kinds[(draw, key, None if style_surface is None else surface)] = array(
            "f", records.tobytes()
        )

    def _scene_raw_draw(
        self, vbo, mode: str, indexed: bool, first: int, count: int, instances: int
    ) -> None:
        """Adds a raw program's draw of ``vbo`` to the open block.

        The program gets the block's real matrices: ``modelViewProjectionMatrix`` and
        ``modelViewMatrix`` from the camera and the current 3D matrix, and the camera's
        ``projectionMatrix``. It draws into the scene's multisampled images with depth testing.
        """
        block = self._scene
        shader = self.current_shader
        self._used.add(shader)
        state = shader._segment_state(self._used)
        binding = self._note_vbo_read(vbo, None, mode, indexed)
        model_view = multiply(block.view, self.matrix3d)
        matrices = (
            multiply(block.projection, model_view),
            model_view,
            block.projection,
        )
        draw = _SceneRaw(binding, state, first, count, instances, matrices, self.style._tint_rgba)
        kinds, _ = self._scene_kinds()
        kinds[(draw, None, None)] = array("f")

    def _scene_program(self, look, vbo: bool) -> dict:
        """The settings of a scene shape's template, for the program of ``look``.

        Args:
            look: A Look, or None for the plain light without shadows.
            vbo: The program of a Vbo's draws, which has the vertex colour input.
        """
        vertex = self._scene_vert
        if vbo:
            vertex = vertex.replace("#version 330 core", "#version 330 core\n#define KILN_VBO", 1)
        names = {"kiln_records": 0, "kiln_texture": 1}
        fragment, uniforms = self._scene_frag, _SCENE_UNIFORMS
        if look is not None:
            uniforms = _LOOK_UNIFORMS[look.program]
            if look.program in (DEPTH, HIDE):
                fragment = self._depth_frag
            else:
                names["kiln_shadow_map"] = 4
                if look.program == REALISTIC:
                    fragment = self._realistic_frag
                    names.update(
                        kiln_room=2,
                        kiln_soft_room=3,
                        kiln_rough_map=5,
                        kiln_bump_map=6,
                        kiln_ahead_map=7,
                    )
                else:
                    fragment = fragment.replace(
                        "#version 330 core", "#version 330 core\n#define KILN_SHADOWS", 1
                    )
        return {
            "vertex_shader": vertex,
            "fragment_shader": fragment,
            "includes": self._includes,
            "layout": [{"name": name, "binding": i} for name, i in names.items()],
            "resources": [
                {"type": "sampler", "binding": i, "image": self._placeholder}
                for i in names.values()
            ],
            "uniforms": uniforms,
            "topology": "triangles",
            "vertex_count": 3,
            **self._template_settings(),
        }

    def _scene_settings(self, look, sampler: dict, uniforms: dict) -> dict:
        """What a scene shape's pipeline takes from ``look``, beside the shape's own settings."""
        resources = [self._records_sampler(), sampler]
        if look is None:
            values = _SCENE_UNIFORMS
        else:
            values = _LOOK_UNIFORMS[look.program]
            if look.room is not None:
                resources += look.room.samplers()
            if look.shadow is not None:
                resources.append(look.shadow.sampler(4))
            elif look.program == REALISTIC:
                resources.append({"type": "sampler", "binding": 4, "image": self._placeholder})
            if look.program == REALISTIC:
                for binding, slot in zip((5, 6), look.slots or (None, None), strict=True):
                    image = {"image": self._placeholder}
                    if slot is not None:
                        image = {"image": slot.image, **slot.sampler}
                    resources.append({"type": "sampler", "binding": binding, **image})
                resources.append(look.ahead.sampler(7))
        return {
            "resources": resources,
            "uniforms": {**values, **{k: v for k, v in uniforms.items() if k in values}},
            # premultiplied over, in draw order; a depth is not blended, and one drawn into the
            # scene leaves its colours alone
            "blend": None
            if look is DEPTH_LOOK
            else _KEEP
            if look is HIDE_LOOK
            else _BLEND[Blend.ALPHA],
            "depth": {
                "func": "lequal" if look is not None and look.program == REALISTIC else "less",
                "write": True,
            },
        }

    def _look(
        self, environment: str | None, shadow: DepthImage | None, ahead=None, maps=None
    ) -> Look | None:
        """The Look of an environment, a shadow map, the corners' depths and a material's ``Maps``.

        None is the plain light alone, which knows no materials.
        """
        if environment is None:
            return None if shadow is None else Look(PLAIN, None, shadow)
        room = self._rooms.get(environment)
        if room is None:  # its images are made on first use, and kept
            room = self._rooms[environment] = Room(self.ctx, environment)
        return Look(REALISTIC, room, shadow, ahead, maps)

    def _build_scene_vbo(self, blend, images, draw, shader, template):
        """Builds the pipeline drawing a Vbo's buffers into ``images`` (see ``_SceneVbo``)."""
        if template is None:
            return self.ctx.pipeline(
                vertex_buffers=[
                    *zengl.bind(self._placeholder_buffer, "3f 3f 2f", 0, 1, 2),
                    *zengl.bind(self._placeholder_buffer, "4nu1", 3, instance=True),
                ],
                **self._scene_program(shader, vbo=True),
            )
        binding = draw.binding
        buffers, buffer = binding.storage.buffers, binding.buffer
        slot = binding.slot
        sampler = {"type": "sampler", "binding": 1}
        if slot is None:
            sampler["image"] = self._placeholder
        else:
            sampler.update(image=slot.image, **slot.sampler)
        vertex_buffers = zengl.bind(buffer("vertices"), "3f", 0)
        # An attribute the Vbo lacks reads one default value, through a buffer stepped per
        # instance (every attribute the program uses must be bound; a Vbo draw is one instance).
        for name, layout, location in (
            ("normals", "3f", 1),
            ("tex_coords", "2f", 2),
            ("colors", "4nu1", 3),
        ):
            if name in buffers:
                vertex_buffers += zengl.bind(buffer(name), layout, location)
            else:
                vertex_buffers += zengl.bind(
                    self._placeholder_buffer, layout, location, instance=True
                )
        kwargs = {}
        if binding.indexed:
            kwargs["index_buffer"] = buffer("indices")
        return self.ctx.pipeline(
            template=template,
            **self._scene_settings(
                shader,
                sampler,
                {
                    "kiln_v_up": 0,  # a mesh's v = 0 is the top row
                    # a back face is lit by the flipped normal, as a plane's is (a mirroring
                    # model winds its front side the other way); flat normals face the viewer
                    "kiln_two_sided": 1,
                    "kiln_mirrored": int(draw.mirrored),
                    "kiln_textured": int(slot is not None),
                    "kiln_premultiplied": int(slot is not None and slot.premultiplied),
                },
            ),
            framebuffer=[images.colour, images.depth],
            viewport=(0, 0, *images.size),
            topology=binding.mode,  # a PrimitiveMode value is zengl's name
            cull_face="none",  # both sides draw: the winding of a mesh is the user's business
            vertex_buffers=vertex_buffers,
            **kwargs,
        )

    def _render_scene_raw(self, draw, images, target, size) -> None:
        """Renders a ``_SceneRaw`` into the scene images, with the block's matrices."""
        state = draw.state
        pipeline, _ = self.pipelines.get(_SCENE_RAW, Blend.ALPHA, images, draw.binding, state)
        state.apply(pipeline)
        uniforms = pipeline.uniforms
        mvp, model_view, projection = draw.matrices
        for name, value in zip(_RAW_DRAW_UNIFORMS, (mvp, model_view, draw.color), strict=True):
            view = uniforms.get(name)
            if view is not None:
                view.cast("f")[:] = array("f", value)
        program = state.program
        _, resolution, ratio = self._raw_target_values(target)
        values = {
            "projectionMatrix": array("f", projection),
            "resolution": resolution,
            "pixelRatio": ratio,
        }
        for name, value in values.items():
            if name in program.filled and name not in state.values:
                uniforms[name].cast("f")[:] = value
        if "textureMatrix" in uniforms:
            uniforms["textureMatrix"].cast("f")[:] = _IDENTITY_4
        pipeline.first_vertex = draw.first
        pipeline.vertex_count = draw.count
        pipeline.instance_count = draw.instances
        pipeline.viewport = (0, 0, *size)
        pipeline.render()

    def _build_scene_draw(self, blend, images, draw, shader, template):
        """Builds the pipeline drawing ``draw.kind`` into ``images``, sampling ``draw.slot``."""
        if template is None:
            return self.ctx.pipeline(
                vertex_buffers=zengl.bind(self._placeholder_buffer, "3f 3f 2f", 0, 1, 2),
                **self._scene_program(shader, vbo=False),
            )
        slot = draw.slot
        shape = draw.kind & ~_MIRRORED
        buffer = self._scene_buffers.get(shape)
        if buffer is None:
            vertices = primitives3d.vertices(shape)
            buffer = (self.ctx.buffer(vertices.tobytes()), len(vertices))
            self._scene_buffers[shape] = buffer
        sampler = {"type": "sampler", "binding": 1}
        if slot is None:
            sampler["image"] = self._placeholder
        else:
            sampler.update(image=slot.image, **slot.sampler)
        return self.ctx.pipeline(
            template=template,
            **self._scene_settings(
                shader,
                sampler,
                {
                    "kiln_two_sided": int(shape == primitives3d.PLANE),
                    "kiln_mirrored": int(draw.kind & _MIRRORED != 0),
                    "kiln_textured": int(slot is not None),
                    "kiln_premultiplied": int(slot is not None and slot.premultiplied),
                },
            ),
            framebuffer=[images.colour, images.depth],
            viewport=(0, 0, *images.size),
            topology="triangles",
            cull_face="none"
            if shape == primitives3d.PLANE
            else ("front" if draw.kind & _MIRRORED else "back"),
            vertex_buffers=zengl.bind(buffer[0], "3f 3f 2f", 0, 1, 2),
            vertex_count=buffer[1],
        )

    def scene_draw_block(self, kind: int, records: np.ndarray, texture=None) -> None:
        """Adds many instances of the primitive ``kind`` to the open ``with camera:`` block.

        The same as ``scene_draw`` for each row, in one call: no Python loop.

        Args:
            kind: A ``primitives3d`` kind.
            records: ``(n, 20)`` float32 scene records: a 4x4 model matrix in column-major
                order (16 floats), then the straight RGBA colour. Rows whose matrix mirrors
                are drawn with the other side culled, as ``scene_draw`` does.
            texture: The Texture sampled by the shapes' uvs, or None for the plain colour.

        Raises:
            RuntimeError: No ``with camera:`` block is open, or a material is active.
            ValueError: ``texture`` is the texture of the Fbo being drawn into.
        """
        if self._scene is None:
            raise RuntimeError("3D shapes draw inside `with camera:`; draw them in its block")
        self._reject_material_in_scene()
        texture_key = None if texture is None else self._scene_texture(texture)
        kinds, surface = self._scene_kinds()
        m0, m1, m2 = records[:, 0:3], records[:, 4:7], records[:, 8:11]
        mirrored = np.einsum("ij,ij->i", m0, np.cross(m1, m2)) < 0.0
        for flag, rows in ((False, records[~mirrored]), (True, records[mirrored])):
            if len(rows):
                key = (kind | _MIRRORED if flag else kind, texture_key, surface)
                target_records = kinds.get(key)
                if target_records is None:
                    target_records = kinds[key] = array("f")
                target_records.frombytes(np.ascontiguousarray(rows, dtype=np.float32).tobytes())

    def scene_line_block(self, records: np.ndarray) -> None:
        """Adds 3D line segments to the open ``with camera:`` block, unlit.

        Args:
            records: ``(n, 20)`` float32 line records: p1 (3 floats, world space) and the
                width in points, p2 (3) and a spare float, eight unused floats, then the
                straight RGBA colour.

        Raises:
            RuntimeError: No ``with camera:`` block is open, or a material is active.
        """
        block = self._scene
        if block is None:
            raise RuntimeError("3D lines draw inside `with camera:`; draw them in its block")
        self._reject_material_in_scene()
        key = (_SCENE_LINE_RUN, None, None)
        target_records = block.kinds.get(key)
        if target_records is None:
            target_records = block.kinds[key] = array("f")
        target_records.frombytes(np.ascontiguousarray(records, dtype=np.float32).tobytes())

    def _build_scene_lines(self, blend, images, texture, shader, template):
        """Builds the pipeline drawing the scene's line segments into ``images``."""
        if template is None:
            return self.ctx.pipeline(
                vertex_shader=self._scene_line_vert,
                fragment_shader=self._scene_line_frag,
                includes=self._includes,
                layout=[{"name": "kiln_records", "binding": 0}],
                resources=[self._records_sampler(self._placeholder)],
                uniforms=_SCENE_LINE_UNIFORMS,
                topology="triangles",
                vertex_count=6,
                **self._template_settings(),
            )
        return self.ctx.pipeline(
            template=template,
            resources=[self._records_sampler()],
            uniforms=_SCENE_LINE_UNIFORMS,
            framebuffer=[images.colour, images.depth],
            viewport=(0, 0, *images.size),
            blend=_BLEND[Blend.ALPHA],  # premultiplied over, in draw order
            topology="triangles",
            depth={"func": "less", "write": True},
            vertex_count=6,
        )

    def _render_scene_lines(self, images, view_projection, first, count, size, window) -> None:
        """Draws ``count`` line records from ``first`` into ``images`` (one instanced draw)."""
        pipeline, base = self.pipelines.get(_SCENE_LINES, Blend.ALPHA, images)
        uniforms = pipeline.uniforms
        uniforms["kiln_view_projection"].cast("f")[:] = array("f", view_projection)
        uniforms["kiln_viewport"].cast("f")[:] = array("f", size)
        # a width is in points: pixels per point is the window's density, 1 in an Fbo
        uniforms["kiln_pixel_scale"].cast("f")[0] = size[0] / self.size[0] if window else 1.0
        base[0] = first
        pipeline.instance_count = count
        pipeline.viewport = (0, 0, *size)
        pipeline.render()

    def _render_scene(self, blend, target, blocks) -> int:
        """Renders a SCENE segment's blocks and composites them onto ``target``.

        Returns:
            The draw calls issued.
        """
        window = target is None or target is self._screen
        size = self.pixel_size if window else target.size
        images = self._scene_images_for(None if window else target, size)
        images.colour.clear_value = (0.0, 0.0, 0.0, 0.0)
        images.colour.clear()
        if not (blocks[0][-1] and images.rendered):  # not the rest of a block a flush cut short
            images.depth.clear_value = 1.0
            images.depth.clear()
        images.rendered = True
        draws = 0
        mapped = None  # the light the shadow map was drawn for
        looked = False  # whether what is ahead was drawn for this block, for its corners
        seen = [n / whole for n, whole in zip(size, images.size, strict=True)]
        for index, (view_projection, eye, light, environment, runs, continues) in enumerate(blocks):
            if not continues:
                mapped, looked = None, False
                if index:
                    images.depth.clear()  # a new block draws over the ones before it
            shadow = view = None
            if light is not None and light.shadow is not None:
                if mapped is None or mapped[0] != light:
                    view, passes = self._render_shadows(images, light, blocks, index)
                    draws += passes
                    mapped = (light, view)
                view = mapped[1]
                shadow = images.shadow if view is not None else None
            if environment is not None and not looked:
                if images.ahead is None:
                    images.ahead = DepthImage(self.ctx, images.size, empty=1e30)
                solid = self._solid_runs(blocks, index)
                draws += self._render_depths(images.ahead, solid, view_projection, size, True)
                looked = True
            if environment is not None:
                draws += self._hide(images, runs, view_projection, size)
            look = plain = self._look(environment, shadow, images.ahead)
            for kind, texture, surface, first, count in runs:
                if type(kind) is _SceneRaw:
                    self._render_scene_raw(kind, images, target, size)
                    draws += 1
                    continue
                if kind == _SCENE_LINE_RUN:
                    self._render_scene_lines(images, view_projection, first, count, size, window)
                    draws += 1
                    continue
                vbo = type(kind) is _SceneVbo
                maps = None if surface is None else surface.maps
                if maps is not None:
                    look = self._look(environment, shadow, images.ahead, maps)
                pipeline = self._scene_pipeline(images, kind, texture, look, view_projection)
                uniforms = pipeline.uniforms
                uniforms["kiln_eye"].cast("f")[:] = array("f", eye)
                uniforms["kiln_lit"].cast("i")[0] = light is not None and (not vbo or kind.lit)
                if vbo:
                    uniforms["kiln_flat_normals"].cast("i")[0] = kind.flat
                if light is not None:
                    uniforms["kiln_light_dir"].cast("f")[:] = array("f", light.direction)
                    uniforms["kiln_light_color"].cast("f")[:] = array("f", light.color)
                    if environment is None:
                        uniforms["kiln_ambient"].cast("f")[0] = light.ambient
                if look is not None:
                    uniforms["kiln_shadows"].cast("i")[0] = view is not None
                    if view is not None:
                        uniforms["kiln_shadow_view"].cast("f")[:] = array("f", view.matrix)
                        uniforms["kiln_shadow_size"].cast("f")[:] = array("f", view.size)
                if environment is not None:
                    uniforms["kiln_ahead_scale"].cast("f")[:] = array("f", seen)
                    uniforms["kiln_metal"].cast("f")[0] = surface.metal
                    uniforms["kiln_rough"].cast("f")[0] = surface.rough
                    if maps is not None:
                        uniforms["kiln_rough_mapped"].cast("i")[0] = maps.rough is not None
                        uniforms["kiln_bump"].cast("f")[0] = maps.strength if maps.bump else 0.0
                        look = plain
                uniforms["kiln_base"].cast("i")[0] = first
                pipeline.instance_count = count
                pipeline.viewport = (0, 0, *size)
                pipeline.render()
                draws += 1
        images.colour.blit(images.resolved, size=size, crop=(0, 0, *size))
        self.pipelines.get(_SCENE_COMPOSITE, blend, target, images)[0].render()
        return draws + 1

    def _scene_pipeline(self, images, kind, texture, look, view_projection):
        """The pipeline of a run of shapes into ``images``, with what every program reads set."""
        vbo = type(kind) is _SceneVbo
        draw = kind if vbo else _SceneDraw(kind, None if texture is None else texture[0])
        pipeline, _ = self.pipelines.get(
            _SCENE_VBO if vbo else _SCENE_DRAW, Blend.ALPHA, images, draw, look
        )
        uniforms = pipeline.uniforms
        uniforms["kiln_view_projection"].cast("f")[:] = array("f", view_projection)
        if vbo:
            uniforms["kiln_vertex_colors"].cast("i")[0] = kind.colors
            uniforms["kiln_point_size"].cast("f")[0] = kind.point
            pipeline.first_vertex = kind.first
            pipeline.vertex_count = kind.count
        if texture is not None:
            uniforms["kiln_uv"].cast("f")[:] = array("f", texture[1])
            uniforms["kiln_uv_max"].cast("f")[:] = array("f", texture[2])
        return pipeline

    @staticmethod
    def _solid_runs(blocks, index: int) -> list:
        """The runs of surfaces in the camera block that has the part ``blocks[index]``.

        They are what hides light, whatever light they were drawn under: not points, lines and
        raw programs.
        """
        start = index
        while blocks[start][-1] and start:  # the parts of the block before this one
            start -= 1
        runs = []
        for part in range(start, len(blocks)):
            if part > start and not blocks[part][-1]:
                break
            runs += [
                run
                for run in blocks[part][-2]
                if type(run[0]) is not _SceneRaw
                and run[0] != _SCENE_LINE_RUN
                and (type(run[0]) is not _SceneVbo or run[0].bounds is not None)
            ]
        return runs

    def _render_depths(self, image, runs, view_projection, size, ahead: bool) -> int:
        """Draws the depths of ``runs`` into ``image``, a DepthImage, and returns the draw calls.

        Args:
            image: The DepthImage, cleared first.
            runs: From ``_solid_runs``.
            view_projection: The matrix they are seen through.
            size: The part of the image to draw into, from its corner.
            ahead: World units ahead of a camera, rather than the depth buffer's numbers.
        """
        image.clear()
        for kind, texture, _, first, count in runs:
            pipeline = self._scene_pipeline(image, kind, texture, DEPTH_LOOK, view_projection)
            pipeline.uniforms["kiln_base"].cast("i")[0] = first
            pipeline.uniforms["kiln_ahead"].cast("i")[0] = ahead
            pipeline.uniforms["kiln_solid"].cast("f")[0] = 0.5
            pipeline.instance_count = count
            pipeline.viewport = (0, 0, *size)
            pipeline.render()
        return len(runs)

    def _hide(self, images, runs, view_projection, size) -> int:
        """Draws the depths of the solid shapes of ``runs`` into the scene's own depth buffer.

        Then only the nearest is lit at each pixel, however many are behind it.
        """
        draws = 0
        for kind, texture, _, first, count in runs:
            if type(kind) is _SceneRaw or kind == _SCENE_LINE_RUN:
                continue
            if type(kind) is _SceneVbo and kind.bounds is None:
                continue
            pipeline = self._scene_pipeline(images, kind, texture, HIDE_LOOK, view_projection)
            pipeline.uniforms["kiln_base"].cast("i")[0] = first
            pipeline.uniforms["kiln_solid"].cast("f")[0] = 1.0
            pipeline.instance_count = count
            pipeline.viewport = (0, 0, *size)
            pipeline.render()
            draws += 1
        return draws

    def _render_shadows(self, images, light, blocks, index: int) -> tuple:
        """Draws the shadow map of ``light`` for the camera block with the part ``blocks[index]``.

        Returns:
            ``(view, draws)``: the ShadowView the map was drawn from, None when there is
            nothing to see, and the draw calls issued.
        """
        runs = self._solid_runs(blocks, index)
        boxes = []
        records = np.frombuffer(self.instances, np.float32).reshape(-1, FLOATS_PER_INSTANCE)
        for kind, _, _, first, count in runs:
            bounds = getattr(kind, "bounds", None) or _UNIT_BOX  # a primitive's kind is a number
            boxes.append((records[first : first + count, :16], *bounds))
        view = shadow_view(light, view_corners(blocks[index][0]), boxes)
        del records, boxes  # they hold the records' memory, which grows with the next draw
        if view is None:
            return None, 0
        if images.shadow is None:
            images.shadow = DepthImage(self.ctx, (SHADOW_PIXELS, SHADOW_PIXELS))
        shadow = images.shadow
        return view, self._render_depths(shadow, runs, view.matrix, shadow.size, False)

    def _scene_images_for(self, key, size: tuple[int, int]) -> _SceneImages:
        """Returns the scene images of the target ``key`` (None: the window) fit for ``size``.

        One set per target, grown in ``_TARGET_STEP`` steps like the window's target, and
        shrunk after ``_SHRINK_AFTER_FRAMES`` frames over twice the area needed; a replaced
        set is released with its pipelines.
        """
        w, h = _round_up(size[0]), _round_up(size[1])
        images = self._scene_images.get(key)
        if images is not None:
            cw, ch = images.size
            if size[0] <= cw and size[1] <= ch:
                over = cw * ch > 2 * w * h
                images.oversized_frames = images.oversized_frames + 1 if over else 0
                if images.oversized_frames < _SHRINK_AFTER_FRAMES:
                    images.last_used = _state.frame_num
                    return images
            else:
                w, h = max(w, cw), max(h, ch)  # never narrow a side
            self._release_scene_images(images)
        images = self._scene_images[key] = _SceneImages(
            self.ctx, (w, h), self._scene_samples, key is not None and "float" in key.format
        )
        return images

    def _release_scene_images(self, images: _SceneImages) -> None:
        """Releases ``images``, their pipelines and the composite pipelines that read them."""
        self.pipelines.release_owner(images)
        for image in (images.colour, images.depth, images.resolved):
            self.ctx.release(image)
        for depths in (images.shadow, images.ahead):
            if depths is not None:
                self.pipelines.release_owner(depths)
                self.ctx.release(depths.colour)
                self.ctx.release(depths.depth)

    def _sweep_scene_images(self) -> None:
        """Releases the scene images no scene has used for ``_SHRINK_AFTER_FRAMES`` frames."""
        stale = _state.frame_num - _SHRINK_AFTER_FRAMES
        for key, images in list(self._scene_images.items()):
            if images.last_used < stale:
                del self._scene_images[key]
                self._release_scene_images(images)

    # --- Mesh batch ------------------------------------------------------------

    def push_mesh(self, block: np.ndarray) -> None:
        """Appends triangle vertices to the mesh batch.

        Call ``open_segment(MESH)`` first when ``open_batch`` is not MESH.

        Args:
            block: An (m, 8) array of ``[x y coverage stroke_px r g b a]``
                vertices in window points, m a multiple of 3 (see "Mesh
                batch" above). Other dtypes and layouts are converted to
                contiguous float32.

        Raises:
            ValueError: If block is not (m, 8) with m a multiple of 3.
        """
        block = np.ascontiguousarray(block, np.float32)
        if block.ndim != 2 or block.shape[1] != FLOATS_PER_MESH_VERTEX or len(block) % 3:
            raise ValueError(
                f"push_mesh() needs an (m, {FLOATS_PER_MESH_VERTEX}) block of triangle vertices "
                f"with m a multiple of 3, got {block.shape}"
            )
        self.mesh_blocks.append(block)
        self._mesh_count += len(block)

    def _mesh_len(self) -> int:
        return self._mesh_count

    def _vbo_len(self) -> int:
        return len(self.vbo_draws)

    def push_vbo(
        self,
        vbo,
        texture,
        mode: str,
        indexed: bool,
        first: int,
        count: int,
        instances: int = 1,
    ) -> None:
        """Appends one draw of ``vbo``'s buffers, with the current matrix, colour and texture.

        Args:
            vbo: The Vbo, with its buffers filled.
            texture: The Texture to sample (already checked usable), or None.
            mode: The PrimitiveMode value.
            indexed: Draw ``count`` indices from ``first`` rather than vertices.
            first: The first vertex (or index).
            count: How many vertices (or indices).
            instances: How many instances, under a raw program (Kiln's own
                Vbo drawing draws one).
        """
        shader = self.current_shader
        if shader is not None and shader._raw:
            self._push_raw(vbo, texture, mode, indexed, first, count, instances)
            return
        if self._scene is not None:
            self._scene_vbo_draw(vbo, texture, mode, indexed, first, count)
            return
        if shader is not None:
            # A material's Vbo variant compiles here, so its ShaderError comes from the draw call.
            self.pipelines.template(VBO, shader._state)
        self.open_segment(VBO, texture, vbo, mode, indexed)
        m00, m01, m10, m11, tx, ty = self.matrix
        if texture is None:
            uv = (0.0, 0.0, 0.0, 0.0)
            tex = (1.0, 1.0, 0.0)
        else:
            u0, v0, u1, v1 = texture._uv
            slot = texture._slot
            uv = (u1 - u0, v1 - v0, u0, v0)
            tex = (*texture._uv_max, slot.premultiplied + 2.0 * slot.bottom_up)
        target = self.current_target
        point = (
            self.style.stroke_width * self._projection(None if target is None else target._slot)[1]
        )
        self.vbo_draws.append(
            (
                array("f", (m00, m01, m10, m11)),
                array(
                    "f",
                    (
                        tx,
                        ty,
                        float(vbo.has_colors()),
                        float(texture is not None and vbo.has_tex_coords()),
                    ),
                ),
                array("f", self.style._tint_rgba),
                array("f", uv),
                array("f", (*tex, point)),
                first,
                count,
            )
        )

    def _push_raw(
        self, vbo, texture, mode: str, indexed: bool, first: int, count: int, instances: int
    ) -> None:
        """Appends one draw of ``vbo`` under the current raw program (see "Raw programs")."""
        if texture is not None and not self._warned_raw_bind:
            self._warned_raw_bind = True
            self._warn_at_draw(
                "A texture bound with `with texture:` doesn't reach a raw shader (Shader.load); "
                "give it to the shader with shader['name'] = texture. (Warned once.)"
            )
        self._raw_defaults_for(instances, vbo._storage, self.current_shader._program)
        if self._scene is not None:
            self._scene_raw_draw(vbo, mode, indexed, first, count, instances)
            return
        self.open_segment(RAW, None, vbo, mode, indexed)
        m00, m01, m10, m11, tx, ty = self.matrix
        target = self.current_target
        w, h = self._projection(None if target is None else target._slot)[0]
        sx, sy = 2.0 / w, -2.0 / h
        self.vbo_draws.append(
            (
                # Column-major: the projection (y down, z -> 0) times the 2D transform.
                array(
                    "f",
                    (sx * m00, sy * m10, 0.0, 0.0, sx * m01, sy * m11, 0.0, 0.0)
                    + (0.0, 0.0, 0.0, 0.0, sx * tx - 1.0, sy * ty + 1.0, 0.0, 1.0),
                ),
                array(
                    "f",
                    (m00, m10, 0.0, 0.0, m01, m11, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx, ty, 0.0, 1.0),
                ),
                array("f", self.style._tint_rgba),
                first,
                count,
                instances,
            )
        )

    def _upload_mesh(self) -> None:
        """Uploads the vertices added since the watermark, at their own offset."""
        blocks = self.mesh_blocks
        if not blocks:
            return
        data = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        vertex_bytes = FLOATS_PER_MESH_VERTEX * 4
        end = self._mesh_count * vertex_bytes
        if end > self._mesh_buffer.size:
            size = self._mesh_buffer.size
            while size < end:
                size *= 2
            # Vertices already uploaded this frame have been drawn: none to copy.
            self.pipelines.release_where(lambda key: key[0] in (MESH, TMESH))
            self.ctx.release(self._mesh_buffer)
            self._mesh_buffer = self.ctx.buffer(size=size)
        self._mesh_buffer.write(data, offset=self._mesh_uploaded * vertex_bytes)
        self._mesh_uploaded = self._mesh_count
        blocks.clear()

    def present(self, framebuffer_size: tuple[int, int]) -> None:
        """Blits the frame (the ``pixel_size`` corner) to the window's framebuffer.

        The frame is the target (or the effects' result, see "Post effects"), or the
        presentation image when this frame drew an overlay (see "Overlay").

        Args:
            framebuffer_size: The window's framebuffer size in pixels.
        """
        fb_size = tuple(framebuffer_size)
        image = self._screen.image if self.overlay_shown else self._frame_image()
        if fb_size == self.pixel_size == image.size:
            image.blit()
        else:
            image.blit(
                size=fb_size,
                crop=(0, 0, *self.pixel_size),
                filter=fb_size != self.pixel_size,
            )
        if self._post_stateful:  # the frame is over; the result stays for reads until the next
            self._post_step += 1

    def read_region(self, x: float, y: float, w: float, h: float) -> np.ndarray:
        """Returns a rectangle of the current target drawn so far: the window, or the open Fbo.

        From the window it reads the sketch's canvas, without the Gui panels and without
        the effects of ``window.fx`` (``read_pixels`` and ``save_screen`` have them). From an
        open Fbo it reads what has been drawn so far, without that Fbo's ``fx``, which run
        when its block ends.

        Draws made so far are rendered first. The rectangle is in drawing
        units: window points, or the Fbo's pixels inside ``with fbo:``. It is
        clipped to the target and rounded to whole pixels, so from the window
        the result has about ``w * pixel_ratio`` by ``h * pixel_ratio`` pixels.

        Args:
            x: Left edge.
            y: Top edge.
            w: Width.
            h: Height.

        Returns:
            An (h, w, 4) RGBA array in pixels, top row first: uint8, or float32
            from a float Fbo. From an 8-bit Fbo the colour is straight alpha,
            as ``Fbo.read`` returns it; from a float Fbo it is the
            stored, premultiplied value. From the window it is the stored
            value, except over a background that is not opaque, where
            anti-aliased edges are returned as straight alpha too (see
            ``read_pixels``).

        Over a background that is not opaque the straight-alpha pass runs on
        the rectangle only: about 70 ms for a full 1920 by 1080 frame, in
        proportion to the area.

        Raises:
            ValueError: The rectangle is empty or outside the target.
        """
        self.flush()
        fbo = self.current_target
        if fbo is None:
            image, (pw, ph), where = self.target, self.pixel_size, "window"
            kx, ky = pw / self.size[0], ph / self.size[1]
        else:
            # An Fbo: one unit is one pixel, and the rows are stored bottom first too.
            image, pw, ph, where = fbo._draw.image, fbo.width, fbo.height, "Fbo"
            kx = ky = 1.0
        x0, y0 = max(round(x * kx), 0), max(round(y * ky), 0)
        x1, y1 = min(round((x + w) * kx), pw), min(round((y + h) * ky), ph)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"the region ({x}, {y}, {w}, {h}) is empty or outside the {where}")
        data = image.read(size=(x1 - x0, y1 - y0), offset=(x0, ph - y1))
        dtype = np.float32 if image.format.endswith("float") else np.uint8
        pixels = np.frombuffer(data, dtype=dtype).reshape(y1 - y0, x1 - x0, 4)[::-1]
        if fbo is not None and dtype is np.uint8:
            return unpremultiply_rgba8(pixels)  # as Fbo.read: straight alpha
        if fbo is None and self._composited_over is not None:
            return composited_to_straight_rgba8(pixels, self._composited_over)
        return pixels.copy()

    def read_pixels(self, overlay: bool = False) -> np.ndarray:
        """Returns the frame's pixels.

        Args:
            overlay: Read the frame as shown, Gui panels included, when this
                frame drew them. False reads the sketch's canvas, without them
                but with the effects of ``window.fx`` applied. Read after a frame was
                shown and before the next begins, it is that frame as shown.

        Over a window background that is not opaque (``clear(0)``, a transparent
        ``background``), blending stores each edge pixel's colour times its
        coverage, so a white anti-aliased circle is stored as dark grey at
        its edge and would read back with a dark fringe. When every draw
        since the window's last clear was alpha blended, the pixels come back
        as straight alpha, as ``Fbo.read`` returns them: white at every
        coverage. Pixels the draws did not touch, and any frame over an opaque
        background, read back exactly as stored. A frame that wrote
        ``Blend.REPLACE`` pixels, or drew a blend mode other than ``Blend.ALPHA``
        over a background other than transparent black, holds straight and
        premultiplied pixels side by side that cannot be told apart, so it
        reads back as stored. To capture a transparent image of such a frame,
        draw it into an Fbo. With ``overlay=True`` the same holds for the Gui's draws.

        With ``window.fx`` set, the glow is added as premultiplied colour and alpha, so
        over a transparent black background the halo reads back as the glow's colour (its
        hue, brightest channel full) at partial alpha, not clamped white. Over any other
        background that is not opaque the frame reads back as stored, glow included, with
        no straight-alpha correction (the same frame without ``fx`` has one).

        Over a background that is not opaque this costs a pass over the whole
        frame on the CPU: about 70 ms at 1920 by 1080 (measured with
        ``timeit``, on a Mac). A sketch that reads every frame (``on_frame``,
        the notebook, a recorder) should use an opaque background, or draw
        into an Fbo and read that.

        Returns:
            An (h, w, 4) uint8 RGBA array of ``pixel_size``, top row first.
        """
        w, h = self.pixel_size
        shown = overlay and self.overlay_shown
        image = self._screen.image if shown else self._frame_image()
        flipped = self._flipped
        if flipped is None or flipped.size != (w, h):
            if flipped is not None:
                self.ctx.release(flipped)
            flipped = self._flipped = self.ctx.image((w, h), "rgba8unorm", texture=False)
        # The rows are stored bottom first: the GPU flips them while copying, so the readback
        # lands top first in the returned array, with no second copy on the CPU.
        image.blit(flipped, offset=(0, 0), size=(w, -h), crop=(0, 0, w, h))
        pixels = np.empty((h, w, 4), np.uint8)
        flipped.read(size=(w, h), offset=(0, 0), into=pixels)
        over = self._overlay_composited_over if shown else self._frame_composited_over(image)
        if over is not None:
            return composited_to_straight_rgba8(pixels, over)
        return pixels
