#version 330 core

// A Shader in an fx list: shade() over the whole frame, one pixel at a time. Material.color
// is the frame's pixel (straight alpha), Material.uv runs 0-1 over the frame from its
// top left, and the result is written premultiplied, as the frame is stored.

uniform int kiln_blend_disabled;  // 0: an Fbo's texels read as straight alpha (material.glsl)
uniform float kiln_pixel_ratio;   // frame pixels per point (Material.position)
uniform vec2 kiln_size;           // the frame's size in points, or an Fbo's in pixels
uniform sampler2D kiln_frame;     // premultiplied, its bottom row first

layout (location = 0) out vec4 out_color;

#include "kiln_material"

void main() {
    vec4 pixel = kiln_texel(texelFetch(kiln_frame, ivec2(gl_FragCoord.xy), 0), 1);
    vec2 uv = gl_FragCoord.xy / (kiln_size * kiln_pixel_ratio);
    vec4 c = kiln_shade(pixel, vec2(uv.x, 1.0 - uv.y));
    out_color = vec4(c.rgb * c.a, c.a);
}

// shade() comes after main(), so nothing in the material can change Kiln's code above.
#include "kiln_shade"
