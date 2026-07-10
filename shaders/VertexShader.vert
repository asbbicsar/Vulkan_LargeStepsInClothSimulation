#version 450

layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
} ubo;

layout(location = 0) in vec4 inPosition;
layout(location = 1) in vec4 inColor;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec3 fragPos;

void main() {
    vec4 worldPos = ubo.model * vec4(inPosition.xyz, 1.0);
    gl_Position = ubo.proj * ubo.view * worldPos;
    
    fragColor = inColor.xyz;
    fragPos = worldPos.xyz;
}
