#version 330 core

// Custom-shape triangles, tessellated on the CPU in window points (renderer.py,
// "Mesh batch"). Coverage is 1 inside and ramps to 0 across the AA fringe.

uniform vec2 kiln_size;  // logical viewport size in points; origin top-left, y down

layout (location = 0) in vec2 in_pos;
layout (location = 1) in float in_coverage;
layout (location = 2) in float in_stroke_px;  // stroke width in pixels, -1 for fills
layout (location = 3) in vec4 in_color;  // straight alpha

out float v_coverage;
flat out float v_stroke_px;
flat out vec4 v_color;

void main() {
    gl_Position = vec4(in_pos.x / kiln_size.x * 2.0 - 1.0, 1.0 - in_pos.y / kiln_size.y * 2.0, 0.0, 1.0);
    v_coverage = in_coverage;
    v_stroke_px = in_stroke_px;
    v_color = in_color;
}
