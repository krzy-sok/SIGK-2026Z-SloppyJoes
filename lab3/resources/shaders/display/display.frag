#version 330 core

uniform sampler2D tex_ref;
uniform sampler2D tex_neural;

in vec2 v_uv;
out vec4 f_color;

void main() {
    if (v_uv.x < 0.5) {
        vec2 uv = vec2(v_uv.x * 2.0, v_uv.y);
        f_color = texture(tex_ref, uv);
    } else {
        vec2 uv = vec2((v_uv.x - 0.5) * 2.0, v_uv.y);
        f_color = texture(tex_neural, uv);
    }
}
