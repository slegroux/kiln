#version 330 core

// Mesh triangles (renderer.py, "Textured mesh batch"): positions in the target's
// units (window points, or Fbo pixels), uv in the pooled image's space, a smooth per-vertex colour.

uniform vec2 kiln_size;  // logical viewport size in points; origin top-left, y down

layout (location = 0) in vec2 in_pos;
layout (location = 1) in vec2 in_uv;
layout (location = 2) in vec4 in_color;   // unorm8x4, straight alpha
layout (location = 3) in vec2 in_uv_max;  // last texel centre of the texture's pixels
layout (location = 4) in float in_flags;  // 1: premultiplied, + 2: bottom-up rows (an Fbo's)

out vec2 v_uv;
out vec4 v_color;
flat out vec2 v_uv_max;
flat out float v_flags;

void main() {
    gl_Position = vec4(in_pos.x / kiln_size.x * 2.0 - 1.0, 1.0 - in_pos.y / kiln_size.y * 2.0, 0.0, 1.0);
    v_uv = in_uv;
    v_color = in_color;
    v_uv_max = in_uv_max;
    v_flags = in_flags;
}
