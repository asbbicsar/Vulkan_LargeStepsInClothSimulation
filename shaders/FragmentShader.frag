#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec3 fragPos;

layout(location = 0) out vec4 outColor;

void main() {
    // ====================================================
    // [하드코딩된 조명 및 카메라 정보]
    // ====================================================
    vec3 lightPos   = vec3(-2.0, 5.0, 2.0);    // 광원 위치
    vec3 viewPos    = vec3(1.0, 0.5, 2.5);    // 카메라 위치 (C++의 lookAt 좌표와 동기화)
    vec3 lightColor = vec3(1.0, 1.0, 1.0);    // 조명 색상 (흰색)
    
    float ambientStrength = 2.0;             // 환경광 세기
    float specularStrength = 0.4;             // 정반사광(광택) 세기
    float shininess = 16.0;                   // 하이라이트 집중도
    // ====================================================

    // 1. 화면 공간 편미분을 사용해 이 프래그먼트가 속한 삼각형의 법선(Normal)을 즉석 계산
    vec3 dX = dFdx(fragPos);
    vec3 dY = dFdy(fragPos);
    vec3 norm = normalize(cross(dX, dY));

    // 옷감은 뒷면이 보일 수 있으므로 카메라를 바라보도록 법선 반전 (양면 렌더링 지원)
    if (!gl_FrontFacing) {
        norm = -norm;
    }

    // 2. Ambient (환경광)
    vec3 ambient = ambientStrength * lightColor;

    // 3. Diffuse (난반사광)
    vec3 lightDir = normalize(lightPos - fragPos);
    float diff = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = diff * lightColor;

    // 4. Specular (정반사광)
    vec3 viewDir = normalize(viewPos - fragPos);
    vec3 reflectDir = reflect(-lightDir, norm);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), shininess);
    vec3 specular = specularStrength * spec * lightColor;

    // 5. 최종 퐁 셰이딩 색상 결합
    vec3 lightingResult = (ambient + diffuse + specular) * fragColor;
    outColor = vec4(lightingResult, 1.0);
}
