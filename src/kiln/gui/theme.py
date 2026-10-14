"""The one look of kiln.Gui: colours, sizes, type and motion.

One theme, dark and translucent, with one accent colour that each panel can
change (``Gui.accent``). Sizes are in points, so a panel is the same size at 1x
and 2x and its text is rasterized at the window's pixel ratio. Colours are
0-255 (r, g, b, a) tuples.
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
BUTTON = 26  # a button row
FOLDER = 24  # a folder's caption row
LABEL_ROW = 22  # a label (read-only readout) row
BUTTON_RADIUS = 7
PILL = (30, 16)  # a toggle's pill: width, height
PILL_INSET = 6  # the pill's right edge to the row's
KNOB_RADIUS = 6
FOLDER_TEXT_X = 20  # row edge to a folder's caption, after its chevron
FOLDER_CHEVRON_X = 8  # row edge to a folder's chevron
GRAPH_ROW = 54  # a graph monitor's row
GRAPH_INSET = 4  # a monitor's well to the row's top, bottom and right edge
GRAPH_PAD = 2  # the line's room inside the graph well
GRAPH_LINE = 1.5  # the graph line's width
GRAPH_HISTORY = 120  # values a graph keeps: about two seconds at 60 fps
MONITOR_X = 74  # row edge to a monitor's well (graph, meter), after its name
DISPLAY_ROW = 64  # a spectrum or scope row
SPECTRUM_GAP = 1  # space between two spectrum bars
SPECTRUM_PEAK = 2  # a peak cap's thickness
SPECTRUM_HOLD = 0.6  # seconds a peak cap stays before it falls
SPECTRUM_FALL = 0.8  # how far (of the full scale) a cap falls per second after the hold
SCOPE_LINE = 1.25  # the waveform's width
METER_SEGMENTS = 24
METER_INSET = 7  # a meter row's top and bottom to its segments
METER_HOLD = 0.8  # seconds a meter's peak marker stays before it falls
METER_FALL = 0.5  # how far (of the full scale) the peak falls per second after the hold
KEYBOARD_ROW = 64  # a piano strip's row
KEY_BLACK = (0.6, 0.62)  # a black key's width (in white keys) and height (of the strip)
KEY_GAP = 1  # between white keys
PAD_GAP = 4  # between pads
PAD_RADIUS = 6
TIP_HEIGHT = 26
TIP_PAD = 10  # a tooltip's text inset
TIP_RADIUS = 7
TIP_OFFSET = (14, 20)  # pointer to the tooltip's top left
TIP_MARGIN = 8  # the closest a tooltip gets to the window's edge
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
BUTTON_ALPHA = (22, 34)  # a button's fill, at rest and hovered
BUTTON_PRESSED = 245  # the accent fill's alpha while pressed
BUTTON_INK = (255, 255, 255, 245)
PILL_OFF_ALPHA = 34
PILL_ON_ALPHA = 240
KNOB_ALPHA = (215, 255)  # a toggle's knob, off and on
READOUT_NAME_INK = (255, 255, 255, 120)  # a label's name and value
READOUT_VALUE_INK = (255, 255, 255, 160)
CAPTION_ALPHA = (120, 180)  # a folder's caption, at rest and hovered
FOLDER_CHEVRON_ALPHA = (110, 170)
MONITOR_WELL_ALPHA = 10  # a graph's well
METER_COLORS = ((90, 210, 140), (255, 200, 90), (255, 80, 80))  # below 60%, to 85%, above
METER_LIT = 235
METER_UNLIT = 30
METER_PEAK = (255, 255, 255, 220)
TIP_FILL = (36, 36, 44, 245)
TIP_SHADOW = (0, 0, 0, 80)
TIP_INK = (255, 255, 255, 230)

# --- type: (bundled font, size in points) ----------------------------------------------------
TITLE_FONT = ("Inter SemiBold", 13)
LABEL_FONT = ("Inter Medium", 12)
VALUE_FONT = ("Inter", 12)
CAPTION_FONT = ("Inter SemiBold", 10)  # a folder's caption, in capitals

# --- motion and input --------------------------------------------------------------------------
FADE = 0.08  # seconds for hover and press feedback to fade in or out (frame clock)
TOGGLE_FADE = 0.12  # seconds for a toggle's knob to travel (frame clock)
TIP_DELAY = 0.6  # seconds of hover before a tooltip shows (frame clock)
DOUBLE_CLICK = 0.3  # seconds between the clicks of a double-click
DOUBLE_CLICK_SLOP = 4  # points the second click may land from the first
FINE = 0.1  # how far a Shift drag moves, against a plain drag

# --- choices and text fields --------------------------------------------------------------------
FIELD_X = 74  # row edge to a choice's or text field's box (further right after a long name)
FIELD_GAP = 12  # the least room between the name and the box
FIELD_ALPHA = (14, 22)  # the box's fill, at rest and hovered
FIELD_TEXT_X = 8  # the box's left edge to its text
SEGMENTS_MAX = 4  # a choice with more options is always a dropdown
SEGMENT_TEXT_PAD = 6  # the least room each side of a segment's text
SEGMENT_INSET = 2  # the box to the sliding highlight
SEGMENT_FILL = 235  # the highlight's accent alpha
SEGMENT_INK = (150, 200, 250)  # option text alpha: at rest, hovered, chosen
SEGMENT_SLIDE = 0.15  # seconds for the highlight to slide to a new option (frame clock)
LIST_ITEM = 24  # a dropdown list's option row
LIST_PAD = 4  # the list's edge to its options
LIST_GAP = 4  # the box to the list
LIST_RADIUS = 8
LIST_FILL = (30, 30, 36, 255)  # opaque: nothing beneath shows through
LIST_SHADOW = ((6, 5, 30), (2, 2, 50))  # (grow, drop, alpha), outermost first
LIST_HOVER = 200  # the hovered option's accent alpha
LIST_CHOSEN = (255, 255, 255, 14)  # the chosen option's fill, when not hovered
LIST_INK = (200, 250)  # option text alpha: the others, the chosen one
FIELD_FOCUS_ALPHA = 30  # a text field's fill while it is being edited
FIELD_OUTLINE = 1.5  # ... and its accent outline
CARET = (1.5, 5)  # the caret's width, and its inset from the row's top and bottom
KEY_WHITE = (238, 238, 242, 215)
KEY_BLACK_FILL = (14, 14, 18, 255)
KEY_RING = 1.5  # a focused keyboard's accent outline
PAD_FILL = 26  # a pad's white alpha at rest
PAD_LIT = 245  # ... and its accent alpha while held
VELOCITY = (0.1, 0.9)  # a press at the top of a pad or key, and the extra down to its bottom
TYPED_VELOCITY = 0.8  # a note played from the computer keyboard
CARET_INK = (255, 255, 255, 230)
CARET_BLINK = 0.5  # seconds the caret shows, then hides (frame clock)

# --- step grid ---------------------------------------------------------------------------------
STEPS_PITCH = 14  # a track's row height
STEPS_PAD = 4  # the well's edge to the first and last track
STEPS_LABEL_W = 60  # row edge to the cells; the track names sit in it
STEPS_CELL_RADIUS = 2.5
STEPS_OFF = 24  # a rest's white alpha
STEPS_HIT = 190  # a hit's accent alpha
STEPS_BAR = 30  # the bar line's white alpha, every four steps
STEPS_PLAYHEAD = 46  # the playhead column's white alpha

# --- draw-call budget ------------------------------------------------------------------------
# Both numbers are PER PANEL, not per frame: each panel with an open colour picker adds its
# own segments, so two panels with an open picker cost more than one.
# Extra segments (draw calls) a panel may add to the frame, measured with every popup closed.
# An open popup or a showing tooltip, which are transient (a tooltip never shows
# with a popup open), may add up to POPUP_SEGMENTS more.
SEGMENT_BUDGET = 4
POPUP_SEGMENTS = 2
