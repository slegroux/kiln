import wgpu
dev = wgpu.gpu.request_adapter_sync().request_device_sync()
def t(name, code, label):
    try:
        dev.create_shader_module(label=label, code=code); print(f"[{name}] OK")
    except Exception as e:
        msg = [l.strip() for l in str(e).strip().splitlines() if l.strip()]
        print(f"[{name}] FAIL " + " | ".join(msg[2:5])[:300])
H = "#version 450\n"
t("varying without location (frag)", H+"layout(location=0) in vec2 v;\nlayout(location=0) out vec4 c;\nvoid main(){c=vec4(v,0,1);}", "a.frag")
t("in without location (frag)", H+"in vec2 v;\nlayout(location=0) out vec4 c;\nvoid main(){c=vec4(v,0,1);}", "a.frag")
t("flat varying with location", H+"layout(location=1) flat in vec4 v;\nlayout(location=0) out vec4 c;\nvoid main(){c=v;}", "a.frag")
t("out without location (frag)", H+"out vec4 c;\nvoid main(){c=vec4(1);}", "a.frag")
t("vert out without location", H+"layout(location=0) in vec2 p;\nout vec2 v;\nvoid main(){v=p;gl_Position=vec4(p,0,1);}", "a.vert")
t("fwidth/dFdx + struct + user shade()", H+"""
struct Material { vec2 position; float time; };
vec4 shade(Material m){ return vec4(m.position/100.0, fract(m.time), 1.0); }
layout(location=0) in vec2 v;
layout(location=0) out vec4 c;
void main(){ Material m = Material(v, 1.0); float w = fwidth(v.x); c = shade(m) * (w+1.0); vec2 d = dFdx(v); c.xy += d; }""", "m.frag")
t("#include (zengl feature) left in source", H+'#include "x"\nvoid main(){}', "a.frag")
t("const array, mat3, mix/step/smoothstep/atan", H+"""
layout(location=0) out vec4 c;
const vec2 K[3] = vec2[3](vec2(0),vec2(1),vec2(2));
void main(){ mat3 m = mat3(1.0); c = vec4(mix(vec3(0),vec3(1),step(0.5,m[0])), atan(1.0, 2.0)) + vec4(K[1], smoothstep(0.,1.,.5), 1); }""", "k.frag")
t("broken: undefined var on line 5", H+"layout(location=0) out vec4 c;\n\nvoid main(){\n  c = vec4(1.0);\n  c.x = nope;\n}\n", "bad.frag")
t("broken: syntax", H+"layout(location=0) out vec4 c;\nvoid main(){\n  c = vec4(1.0\n}\n", "bad2.frag")
