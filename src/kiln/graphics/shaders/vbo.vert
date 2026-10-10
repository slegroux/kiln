#version 330 core

// Vbo geometry (renderer.py, "Vbo batch"): local positions in the buffer, the
// draw's matrix, colour and texture mapping in uniforms. It feeds tmesh.frag,
// so a Vbo is shaded exactly like a textured Mesh.

uniform vec2 u_size;   // target size in units (window points, or an Fbo's pixels); origin top-left
uniform vec4 u_matrix; // m00 m01 m10 m11
uniform vec4 u_xf;     // tx ty, 1 if the Vbo has colours, 1 if it has texture coordinates
uniform vec4 u_color;  // the current colour, straight alpha, 0-1
uniform vec4 u_uv;     // uv scale (xy) and offset (zw) into the pooled image
uniform vec4 u_tex;    // u_max v_max (the last texel centre), flags, point size in pixels

layout (location = 0) in vec3 in_pos;
layout (location = 1) in vec4 in_color;  // unorm8x4, straight alpha (unbound without colours)
layout (location = 2) in vec2 in_uv;     // unbound without texture coordinates

out vec2 v_uv;
out vec4 v_color;
flat out vec2 v_uv_max;
flat out float v_flags;

void main() {
    vec2 p = vec2(dot(u_matrix.xy, in_pos.xy), dot(u_matrix.zw, in_pos.xy)) + u_xf.xy;
    gl_Position = vec4(p.x / u_size.x * 2.0 - 1.0, 1.0 - p.y / u_size.y * 2.0, 0.0, 1.0);
    gl_PointSize = u_tex.w;
    v_uv = u_xf.w > 0.5 ? in_uv * u_uv.xy + u_uv.zw : vec2(0.0);
    v_color = (u_xf.z > 0.5 ? in_color : vec4(1.0)) * u_color;
    v_uv_max = u_tex.xy;
    v_flags = u_tex.z;
}
