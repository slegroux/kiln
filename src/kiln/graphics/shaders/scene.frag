#version 330 core

// Flat colour for now, premultiplied like every built-in fragment shader.

in vec3 v_normal;
in vec2 v_uv;
flat in vec4 v_color;

layout(location = 0) out vec4 out_color;

void main() {
    out_color = vec4(v_color.rgb * v_color.a, v_color.a);
}
