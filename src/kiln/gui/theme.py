"""The one look of kiln.Gui: colours, sizes, type and motion.

Kiln-specific, no oF equivalent. One theme, dark and translucent, with one
accent colour that each panel can change (``Gui.accent``). Sizes are in points,
so a panel is the same size at 1x and 2x and its text is rasterized at the
window's pixel ratio. Colours are 0-255 (r, g, b, a) tuples.
"""

# Accent: ember orange, #FF7A45.
ACCENT = (255, 122, 69)

# --- sizes (points) -----------------------------------------------------------------------
HEADER = 38  # header height: grip, title, chevron
ROW = 24  # a slider row
GAP = 4  # between rows
PAD = 10  # panel edge to rows, and below the last row
PANEL_RADIUS = 10
ROW_RADIUS = 6
TEXT_INSET = 10  # row edge to label (left) and value (right)
TITLE_X = 28  # panel edge to the title, after the grip
CHEVRON_ZONE = 34  # the header's right end that collapses the panel
CHEVRON_INSET = 20  # panel's right edge to the chevron's centre
GRIP_X, GRIP_Y = 14, 15  # the grip dots' first dot, from the panel corner
MARKER_WIDTH = 3  # the slider's edge marker at rest
MARKER_WIDTH_DRAG = 2  # ... and while dragged
MARKER_INSET = 5  # row top and bottom to the marker
FILL_MIN = 6  # the slider fill's width at its minimum: the marker shows, 4 pt clear of the label
MARKER_CLEARANCE = 4  # the resting marker fades out over this distance from the row's text

# --- colours --------------------------------------------------------------------------------
PANEL_FILL = (20, 20, 25, 226)
HAIRLINE = (255, 255, 255, 20)
# The drop shadow: three layers of (grow, drop, alpha), outermost first.
SHADOW = ((10, 8, 10), (6, 5, 22), (2, 2, 40))
DIVIDER = (255, 255, 255, 16)
GRIP = (255, 255, 255, 60)
CHEVRON_ALPHA = (120, 200)  # at rest, hovered
ROW_ALPHA = (12, 22)  # a slider row's background, at rest and hovered
TRACK_ALPHA = (22, 34)  # the neutral fill, at rest and hovered
DRAG_MARKER = (255, 255, 255, 240)
TITLE_INK = (255, 255, 255, 240)
LABEL_INK = (255, 255, 255, 235)
VALUE_INK = (255, 255, 255, 190)

# --- type: (bundled font, size in points) ----------------------------------------------------
TITLE_FONT = ("Inter SemiBold", 13)
LABEL_FONT = ("Inter Medium", 12)
VALUE_FONT = ("Inter", 12)

# --- motion and input --------------------------------------------------------------------------
FADE = 0.08  # seconds for hover and press feedback to fade in or out (frame clock)
DOUBLE_CLICK = 0.3  # seconds between the clicks of a double-click
DOUBLE_CLICK_SLOP = 4  # points the second click may land from the first
FINE = 0.1  # how far a Shift drag moves, against a plain drag

# --- draw-call budget ------------------------------------------------------------------------
# Extra segments (draw calls) a panel may add to the frame, measured with every popup closed
# (items 2, 7). An open popup, which is transient, may add up to POPUP_SEGMENTS more (item 10).
SEGMENT_BUDGET = 4
POPUP_SEGMENTS = 2
