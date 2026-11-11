import wgpu
dev = wgpu.gpu.request_adapter_sync().request_device_sync()

def try_module(name, code, label):
    try:
        m = dev.create_shader_module(label=label, code=code)
        print(f"[{name}] OK")
        return m
    except Exception as e:
        msg = str(e).strip().splitlines()
        print(f"[{name}] FAIL {type(e).__name__}: " + " | ".join(l.strip() for l in msg[:6])[:400])

V330 = "#version 330 core\nlayout(location=0) in vec2 pos;\nvoid main(){ gl_Position = vec4(pos,0.0,1.0); }\n"
F330 = "#version 330 core\nout vec4 color;\nvoid main(){ color = vec4(1.0,0.0,0.0,1.0); }\n"
try_module("330 vert, label vert", V330, "tiny.vert")
try_module("330 frag, label frag", F330, "tiny.frag")
V450 = "#version 450\nlayout(location=0) in vec2 pos;\nvoid main(){ gl_Position = vec4(pos,0.0,1.0); }\n"
F450 = "#version 450\nlayout(location=0) out vec4 color;\nvoid main(){ color = vec4(1.0,0.0,0.0,1.0); }\n"
try_module("450 vert", V450, "tiny.vert")
try_module("450 frag", F450, "tiny.frag")
try_module("450 no label", V450, "")
# Kiln-style features
FU = "#version 450\nuniform vec4 tint;\nlayout(location=0) out vec4 color;\nvoid main(){ color = tint; }\n"
try_module("450 frag, loose uniform", FU, "u.frag")
FB = "#version 450\nlayout(std140, set=0, binding=0) uniform U { vec4 tint; };\nlayout(location=0) out vec4 color;\nvoid main(){ color = tint; }\n"
try_module("450 frag, uniform block", FB, "ub.frag")
FT = """#version 450
layout(set=0,binding=0) uniform texture2D tex;
layout(set=0,binding=1) uniform sampler smp;
layout(location=0) out vec4 color;
void main(){ color = texture(sampler2D(tex,smp), vec2(0.5)); }
"""
try_module("450 frag, separate tex+sampler", FT, "t.frag")
FC = "#version 450\nlayout(set=0,binding=0) uniform sampler2D tex;\nlayout(location=0) out vec4 color;\nvoid main(){ color = texture(tex, vec2(0.5)); }\n"
try_module("450 frag, combined sampler2D", FC, "c.frag")
FF = """#version 450
layout(set=0,binding=0) uniform texture2D recs;
layout(location=0) out vec4 color;
void main(){ color = texelFetch(recs, ivec2(gl_FragCoord.xy), 0); }
"""
try_module("450 frag, texelFetch", FF, "f.frag")
VI = "#version 450\nvoid main(){ gl_Position = vec4(float(gl_InstanceIndex), float(gl_VertexIndex),0.0,1.0); }\n"
try_module("450 vert, gl_InstanceIndex", VI, "i.vert")
VI2 = "#version 330 core\nvoid main(){ gl_Position = vec4(float(gl_InstanceID), float(gl_VertexID),0.0,1.0); }\n"
try_module("330 vert, gl_InstanceID", VI2, "i2.vert")
