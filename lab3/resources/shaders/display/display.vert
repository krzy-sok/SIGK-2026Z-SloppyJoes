#version 330 core

in vec3 in_position;
in vec2 in_texcoord_0;

out vec2 v_uv;

void main() {
    v_uv = in_texcoord_0;
    gl_Position = vec4(in_position.xy, 0.0, 1.0);
}
