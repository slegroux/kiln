#version 330 core

// Vbo geometry (renderer.py, "Vbo batch"): local positions in the buffer, the
// draw's matrix, colour and texture mapping in uniforms. It feeds tmesh.frag,
// so a Vbo is shaded exactly like a textured Mesh. Like every uniform of Kiln's
// shaders, these have kiln_ names, which a material (sharing the program) can't declare.

uniform vec2 kiln_size;   // target size in units (window points, or an Fbo's pixels); origin top-left
uniform vec4 kiln_matrix; // m00 m01 m10 m11
uniform vec4 kiln_xf;     // tx ty, 1 if the Vbo has colours, 1 if it has texture coordinates
uniform vec4 kiln_color;  // the current colour, straight alpha, 0-1
uniform vec4 kiln_uv;     // uv scale (xy) and offset (zw) into the pooled image
uniform vec4 kiln_tex;    // u_max v_max (the last texel centre), flags, point size in pixels

layout (location = 0) in vec3 in_pos;
layout (location = 1) in vec4 in_color;  // unorm8x4, straight alpha (unbound without colours)
layout (location = 2) in vec2 in_uv;     // unbound without texture coordinates

out vec2 v_uv;
out vec4 v_color;
flat out vec2 v_uv_max;
flat out float v_flags;

void main() {
    vec2 p = vec2(dot(kiln_matrix.xy, in_pos.xy), dot(kiln_matrix.zw, in_pos.xy)) + kiln_xf.xy;
    gl_Position = vec4(p.x / kiln_size.x * 2.0 - 1.0, 1.0 - p.y / kiln_size.y * 2.0, 0.0, 1.0);
    gl_PointSize = kiln_tex.w;
    v_uv = kiln_xf.w > 0.5 ? in_uv * kiln_uv.xy + kiln_uv.zw : vec2(0.0);
    v_color = (kiln_xf.z > 0.5 ? in_color : vec4(1.0)) * kiln_color;
    v_uv_max = kiln_tex.xy;
    v_flags = kiln_tex.z;
}
