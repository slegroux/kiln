#version 330 core

// A 3D line's flat colour, premultiplied like every built-in fragment shader.

flat in vec4 v_color;

layout(location = 0) out vec4 out_color;

void main() {
    if (v_color.a <= 0.0) {
        discard;  // nothing to show, so nothing to hide what is drawn behind it later
    }
    out_color = vec4(v_color.rgb * v_color.a, v_color.a);
}
