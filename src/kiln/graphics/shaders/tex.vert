#version 330 core

// One instance of a 4-vertex quad per textured draw. The 20-float record
// (layout in renderer.py, "Textured quads") is read from kiln_records, 5 rgba32f
// texels per record, like sdf.vert:
//   texel 0: m00 m01 m10 m11      texel 1: tx ty x0 y0
//   texel 2: x1 y1 u0 v0          texel 3: u1 v1 r g
//   texel 4: b a u_max v_max

#include "kiln_kinds"

uniform vec2 kiln_size;          // logical viewport size in points; origin top-left, y down
uniform float kiln_pixel_ratio;  // target pixels per point
uniform int kiln_base;           // record index of this draw's first instance
uniform sampler2D kiln_records;  // RECORDS_PER_ROW records per row

out vec2 v_uv;
out vec2 v_offset;        // local position relative to the quad's centre
flat out vec2 v_half_px;  // the quad's half extents, in screen pixels across its sides
flat out vec2 v_px;       // screen pixels per local unit, across each pair of sides
flat out vec2 v_uv_max;   // the last texel centre of the texture's pixels
flat out vec4 v_color;    // the tint, straight alpha

vec4 record_texel(ivec2 first, int i) {
    return texelFetch(kiln_records, first + ivec2(i, 0), 0);
}

void main() {
    int index = gl_InstanceID + kiln_base;
    ivec2 first = ivec2((index % RECORDS_PER_ROW) * 5, index / RECORDS_PER_ROW);
    vec4 t0 = record_texel(first, 0);
    vec4 t1 = record_texel(first, 1);
    vec4 t2 = record_texel(first, 2);
    vec4 t3 = record_texel(first, 3);
    vec4 t4 = record_texel(first, 4);

    mat2 m = mat2(t0.x, t0.z, t0.y, t0.w);  // columns (m00, m10), (m01, m11)
    vec2 p0 = t1.zw;
    vec2 p1 = t2.xy;
    vec2 extent = abs(p1 - p0);

    // A local step along x moves a point |det m| / |m (0, 1)| points away from
    // the quad's left and right sides (see sdf.vert), and likewise along y.
    float det = abs(determinant(m));
    v_px = kiln_pixel_ratio * det / max(vec2(length(m[1]), length(m[0])), vec2(1e-12));
    v_half_px = 0.5 * extent * v_px;

    // Grow the quad by one pixel on screen for the anti-aliased edge; the
    // texture coordinates extrapolate with it (tex.frag clamps them). An empty
    // quad stays empty.
    vec2 grow = det > 0.0 && extent.x > 0.0 && extent.y > 0.0 ? 1.0 / (v_px * extent) : vec2(0.0);
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);  // 0 or 1 on each axis
    vec2 t = corner + (corner * 2.0 - 1.0) * grow;
    vec2 local = mix(p0, p1, t);
    v_offset = local - 0.5 * (p0 + p1);
    v_uv = mix(t2.zw, t3.xy, t);
    vec2 world = m * local + t1.xy;
    gl_Position = vec4(world.x / kiln_size.x * 2.0 - 1.0, 1.0 - world.y / kiln_size.y * 2.0, 0.0, 1.0);
    v_uv_max = t4.zw;
    v_color = vec4(t3.zw, t4.xy);
}
