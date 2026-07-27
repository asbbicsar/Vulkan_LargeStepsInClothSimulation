#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#define GLM_FORCE_RADIANS
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>
#include <map>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <array>
#include <optional>
#include <set>

const uint32_t WIDTH = 800;
const uint32_t HEIGHT = 600;

const int MAX_FRAMES_IN_FLIGHT = 2;

const std::vector<const char*> validationLayers = {
    "VK_LAYER_KHRONOS_validation"
};

const std::vector<const char*> deviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME
};

#ifdef NDEBUG
const bool enableValidationLayers = false;
#else
const bool enableValidationLayers = true;
#endif

VkResult CreateDebugUtilsMessengerEXT(VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkDebugUtilsMessengerEXT* pDebugMessenger) {
    auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
    if (func != nullptr) {
        return func(instance, pCreateInfo, pAllocator, pDebugMessenger);
    }
    else {
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
}

void DestroyDebugUtilsMessengerEXT(VkInstance instance, VkDebugUtilsMessengerEXT debugMessenger, const VkAllocationCallbacks* pAllocator) {
    auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
    if (func != nullptr) {
        func(instance, debugMessenger, pAllocator);
    }
}

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool isComplete() {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

struct SwapChainSupportDetails {
    VkSurfaceCapabilitiesKHR capabilities;
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> presentModes;
};

struct ClothNode {
    glm::vec4 pos;
    glm::vec4 color;
    glm::vec4 vel;

    glm::vec4 normal;
    float isFixed;
    float u;
    float v;
    float _padding;

    static VkVertexInputBindingDescription getBindingDescription() {
        VkVertexInputBindingDescription bindingDescription{};
        bindingDescription.binding = 0;
        bindingDescription.stride = sizeof(ClothNode);
        bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        return bindingDescription;
    }

    static std::array<VkVertexInputAttributeDescription, 2> getAttributeDescriptions() {
        std::array<VkVertexInputAttributeDescription, 2> attributeDescriptions{};

        attributeDescriptions[0].binding = 0;
        attributeDescriptions[0].location = 0;
        attributeDescriptions[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attributeDescriptions[0].offset = offsetof(ClothNode, pos);

        attributeDescriptions[1].binding = 0;
        attributeDescriptions[1].location = 1;
        attributeDescriptions[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attributeDescriptions[1].offset = offsetof(ClothNode, color);

        return attributeDescriptions;
    }
};

struct TriangleElement {
    uint32_t p1, p2, p3;
    float restArea;
    float inv_du1, inv_dv1, inv_du2, inv_dv2;
};
struct DihedralBendElement {
    uint32_t p1, p2; // 공유하는 엣지의 두 꼭짓점
    uint32_t p3, p4; // 인접한 두 삼각형의 나머지 꼭짓점들

    float restAngle; // 초기 구부러짐 각도 (보통 평면이면 0)
	float _padding[3]; // 16바이트 정렬을 위해 패딩
};
struct BCRSMetadata {
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
};
struct BCRSBlock {
    float m[9];
    float padding[3];
};
struct ColorGroup {
    uint32_t offset;
    uint32_t count;
};
template<typename T>
struct ColoredElements {
    std::vector<T> reorderedElements;
    std::vector<ColorGroup> groups;
};

ColoredElements<TriangleElement> triColoring;
ColoredElements<DihedralBendElement> bendColoring;
BCRSMetadata bcrs;


BCRSMetadata generateBCRS(uint32_t numNodes,
    const std::vector<uint32_t>& indices,
    const std::vector<DihedralBendElement>& bends) {
    // 1. 인접 리스트 생성 (각 노드별 연결된 노드 집합)
    std::vector<std::set<uint32_t>> adj(numNodes);

    // 모든 노드는 자기 자신과 연결됨 (대각 성분 A_ii)
    for (uint32_t i = 0; i < numNodes; ++i) adj[i].insert(i);

    // 삼각형 기반 연결 (p1-p2, p2-p3, p3-p1)
    for (size_t i = 0; i < indices.size(); i += 3) {
        uint32_t p[3] = { indices[i], indices[i + 1], indices[i + 2] };
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                adj[p[a]].insert(p[b]);
                adj[p[b]].insert(p[a]);
            }
        }
    }

    // Bend 요소 기반 연결 (p1-p2, p1-p3, p1-p4, p2-p3, p2-p4, p3-p4)
    for (const auto& b : bends) {
        uint32_t p[4] = { b.p1, b.p2, b.p3, b.p4 };
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                adj[p[a]].insert(p[b]);
                adj[p[b]].insert(p[a]);
            }
        }
    }

    // 2. BCRS 구조 변환
    BCRSMetadata bcrs;
    bcrs.row_ptr.push_back(0);
    for (uint32_t i = 0; i < numNodes; ++i) {
        for (uint32_t neighbor : adj[i]) {
            bcrs.col_idx.push_back(neighbor);
        }
        bcrs.row_ptr.push_back(static_cast<uint32_t>(bcrs.col_idx.size()));
    }

    return bcrs;
}

ColoredElements<TriangleElement> colorTriangleElements(
    const std::vector<TriangleElement>& elements, 
    uint32_t numParticles
) {
    std::vector<std::vector<TriangleElement>> colorGroups;

    // 핵심 최적화: 각 파티클이 어떤 색상에 속해있는지를 32비트 정수의 '비트'로 저장합니다.
    // (예: 0번 비트가 1이면 Color 0에 속함, 2번 비트가 1이면 Color 2에 속함)
    std::vector<uint32_t> particleUsedColors(numParticles, 0U);

    for (const auto& c : elements) {
        // 세 파티클이 이미 사용 중인 색상들의 합집합을 비트 단위 OR 연산으로 한 번에 구합니다.
        uint32_t usedMask = particleUsedColors[c.p1] | particleUsedColors[c.p2] | particleUsedColors[c.p3];

        int color = 0;
        // lowest valid bit (0인 가장 낮은 비트 자리수)를 찾습니다.
        while ((usedMask & (1U << color)) != 0) {
            color++;
            if (color >= 32) {
                throw std::runtime_error("The number of colors exceeds 32. The mesh is too complex.");
            }
        }

        // 새로운 색상 그룹이 필요하면 할당
        if (color == colorGroups.size()) {
            colorGroups.push_back(std::vector<TriangleElement>());
        }

        // 해당 색상 그룹에 삼각형 추가
        colorGroups[color].push_back(c);

        // 해당 파티클들에 현재 색상(비트)이 사용되었음을 표시
        uint32_t colorBit = (1U << color);
        particleUsedColors[c.p1] |= colorBit;
        particleUsedColors[c.p2] |= colorBit;
        particleUsedColors[c.p3] |= colorBit;
    }

    // Vulkan 버퍼에 올리기 위해 1차원 배열로 Flattening
    ColoredElements<TriangleElement> result;
    uint32_t currentOffset = 0;

    for (const auto& group : colorGroups) {
        ColorGroup cg;
        cg.offset = currentOffset;
        cg.count = static_cast<uint32_t>(group.size());
        result.groups.push_back(cg);

        result.reorderedElements.insert(result.reorderedElements.end(), group.begin(), group.end());
        currentOffset += cg.count;
    }

    return result;
}

ColoredElements<DihedralBendElement> colorBendElements(
    const std::vector<DihedralBendElement>& elements,
    uint32_t numParticles
) {
    std::vector<std::vector<DihedralBendElement>> colorGroups;
    std::vector<uint64_t> particleUsedColors(numParticles, 0ULL);

    for (const auto& c : elements) {
        // 네 파티클이 이미 사용 중인 색상들의 합집합을 비트 단위 OR 연산으로 한 번에 구합니다.
        uint64_t usedMask = particleUsedColors[c.p1] | particleUsedColors[c.p2] 
            | particleUsedColors[c.p3] | particleUsedColors[c.p4];

        int color = 0;
        // lowest valid bit (0인 가장 낮은 비트 자리수)를 찾음
        while ((usedMask & (1ULL << color)) != 0) {
            color++;
            if (color >= 64) {
                throw std::runtime_error("The number of colors exceeds 64. The mesh is too complex.");
            }
        }

        // 새로운 색상 그룹이 필요하면 할당
        if (color == colorGroups.size()) {
            colorGroups.push_back(std::vector<DihedralBendElement>());
        }

        // 해당 색상 그룹에 BendElement 추가
        colorGroups[color].push_back(c);

        // 해당 파티클들에 현재 색상(비트)이 사용되었음을 표시
        uint64_t colorBit = (1ULL << color);
        particleUsedColors[c.p1] |= colorBit;
        particleUsedColors[c.p2] |= colorBit;
        particleUsedColors[c.p3] |= colorBit;
        particleUsedColors[c.p4] |= colorBit;
    }

    // Vulkan 버퍼에 올리기 위해 1차원 배열로 Flattening
    ColoredElements<DihedralBendElement> result;
    uint32_t currentOffset = 0;

    for (const auto& group : colorGroups) {
        ColorGroup cg;
        cg.offset = currentOffset;
        cg.count = static_cast<uint32_t>(group.size());
        result.groups.push_back(cg);

        result.reorderedElements.insert(result.reorderedElements.end(), group.begin(), group.end());
        currentOffset += cg.count;
    }

    return result;
}

void generateElementsAndColors(
    const std::vector<ClothNode>& nodes,
    const std::vector<uint32_t>& indices,
    ColoredElements<TriangleElement>& outTriColoring,
    ColoredElements<DihedralBendElement>& outBendColoring
) {
    std::vector<TriangleElement> triElements;
    // 엣지 공유를 찾기 위한 맵 (Key: 정렬된 엣지 양끝점, Value: 날개점 p3)
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeToWings;

    // 1. 삼각형 요소 생성
    for (size_t i = 0; i < indices.size(); i += 3) {
        uint32_t p1 = indices[i];
        uint32_t p2 = indices[i + 1];
        uint32_t p3 = indices[i + 2];

        // 초기 (u, v) 차이 및 면적 계산
        float du1 = nodes[p2].u - nodes[p1].u;
        float dv1 = nodes[p2].v - nodes[p1].v;
        float du2 = nodes[p3].u - nodes[p1].u;
        float dv2 = nodes[p3].v - nodes[p1].v;

        float det = du1 * dv2 - du2 * dv1;
        float restArea = 0.5f * std::abs(det);
        float invDet = 1.0f / det;

        TriangleElement tri{};
        tri.p1 = p1; tri.p2 = p2; tri.p3 = p3;
        tri.restArea = restArea;
        tri.inv_du1 = dv2 * invDet;
        tri.inv_dv1 = -du2 * invDet;
        tri.inv_du2 = -dv1 * invDet;
        tri.inv_dv2 = du1 * invDet;
        triElements.push_back(tri);

        // 엣지 맵에 등록 (Bend 요소 생성을 위함)
        auto addEdge = [&](uint32_t a, uint32_t b, uint32_t wing) {
            uint32_t min_p = std::min(a, b);
            uint32_t max_p = std::max(a, b);
            edgeToWings[{min_p, max_p}].push_back(wing);
            };
        addEdge(p1, p2, p3);
        addEdge(p2, p3, p1);
        addEdge(p3, p1, p2);
    }

    // 2. 이면각(Bend) 요소 생성
    std::vector<DihedralBendElement> bendElements;
    for (const auto& pair : edgeToWings) {
        // 내부 엣지인 경우에만 (두 개의 삼각형이 공유)
        if (pair.second.size() == 2) {
            DihedralBendElement bend{};
            bend.p1 = pair.first.first;
            bend.p2 = pair.first.second;
            bend.p3 = pair.second[0]; // 날개 1
            bend.p4 = pair.second[1]; // 날개 2
            bend.restAngle = 0.0f;    // 평면 옷감 가정
            bendElements.push_back(bend);
        }
    }

    // 3. 32비트 / 64비트 컬러링 수행 (이전 답변의 함수 사용)
    outTriColoring = colorTriangleElements(triElements, nodes.size());
    outBendColoring = colorBendElements(bendElements, nodes.size());
	bcrs =generateBCRS(nodes.size(), indices, bendElements); // BCRS 생성
}


struct CGResult {
    float r_dot_r_old;
    float c_dot_q;
    float r_dot_r_new;
    float alpha;
    float beta;
    float padding[3];
};

struct UniformBufferObject {
    alignas(16) glm::mat4 model;
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
};

struct MeshPushConstants {
    float dt;
    float u_Time;
    uint32_t totalElements;
	uint32_t targetIndex; //(0: r_dot_r_old, 1 : c_dot_q, 2 : r_dot_r_new)
    uint32_t groupOffset;
    uint32_t groupCount;
};

static std::vector<ClothNode> generateClothNodes(uint32_t width, uint32_t height, float spacing) {
    std::vector<ClothNode> nodes;
    nodes.reserve(width * height);
        
    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            ClothNode node{};

            float posX = x * spacing - (width * spacing) / 2.0f;
            float posY = 0.6f;
            //float posZ = -(y * spacing - (height * spacing) / 2.0f) + 0.5f;
            float posZ = -(y * spacing - (height * spacing) / 2.0f) + 0.0f;
            node.pos = glm::vec4(posX, posY, posZ, 0.0f);

            node.vel = glm::vec4(0.0f);

            //node.color = glm::vec4(0.0f, x / (float)width, y / (float)height, 0.0f);
			node.color = glm::vec4(0.1f, 0.1f, 0.5f, 0.0f);

            node.normal = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);

            //node.isFixed = (y == height - 1) && (x == 0 || x == width - 1) ? 1.0f : 0.0f;
            node.isFixed = 0.0f;

            node.u = static_cast<float>(x) / static_cast<float>(width > 1 ? width - 1 : 1);
            node.v = static_cast<float>(y) / static_cast<float>(height > 1 ? height - 1 : 1);

            nodes.push_back(node);
        }
    }
    return nodes;
}

static std::vector<uint32_t> generateClothIndices(uint32_t width, uint32_t height) {
    std::vector<uint32_t> indices;
    for (uint32_t y = 0; y < height - 1; y++) {
        for (uint32_t x = 0; x < width - 1; x++) {
            uint32_t topLeft = y * width + x;
            uint32_t topRight = topLeft + 1;
            uint32_t bottomLeft = (y + 1) * width + x;
            uint32_t bottomRight = bottomLeft + 1;

            indices.push_back(topLeft);
            indices.push_back(bottomLeft);
            indices.push_back(topRight);

            indices.push_back(topRight);
            indices.push_back(bottomLeft);
            indices.push_back(bottomRight);
        }
    }
    return indices;
}

const std::vector<ClothNode> nodes = generateClothNodes(50, 50, 0.02f);
const std::vector<uint32_t> indices = generateClothIndices(50, 50);

// 최적화된 고체 다면체의 삼각형 면 정보 (GPU 구조체)
struct SolidTriangle {
    alignas(16) glm::vec4 v0;     // 첫 번째 꼭짓점 좌표
    alignas(16) glm::vec4 v1;     // 두 번째 꼭짓점 좌표
    alignas(16) glm::vec4 v2;     // 세 번째 꼭짓점 좌표
    alignas(16) glm::vec4 normal; // 삼각형 면의 법선 벡터 (두께 및 안팎 판정용)
    
	// 정점별 Angle-Weighted Pseudonormals
    alignas(16) glm::vec4 n0;
	alignas(16) glm::vec4 n1;
    alignas(16) glm::vec4 n2;
};

// BVH 트리 노드 (GPU 구조체)
struct BVHNode {
    alignas(16) glm::vec4 aabbMin; // xyz = Bounding Box Min
    alignas(16) glm::vec4 aabbMax; // xyz = Bounding Box Max
    alignas(4) int leftChild;      // -1이면 리프(Leaf) 노드
    alignas(4) int rightChild;     // -1이면 리프(Leaf) 노드
    alignas(4) int triangleIndex;  // 리프 노드일 경우 삼각형 인덱스, 아니면 -1
    alignas(4) int padding;
};

// 고체 객체 및 BVH 관리 클래스
class SolidObject {
public:
    std::vector<SolidTriangle> triangles;
    std::vector<BVHNode> bvhNodes;

    struct Vec3Comparator {
        bool operator()(const glm::vec3& a, const glm::vec3& b) const {
            const float EPSILON = 1e-5f;
            if (std::abs(a.x - b.x) > EPSILON) return a.x < b.x;
            if (std::abs(a.y - b.y) > EPSILON) return a.y < b.y;
            return a.z < b.z - EPSILON;
        }
    };

    // 원기둥(Cylinder) 메쉬 생성 (y축 정렬)
    void generateCylinder_Legacy(float radius, float height, int sectors, glm::vec3 centerOffset = glm::vec3(0.0f)) {
        triangles.clear();
        float halfHeight = height * 0.5f;

        // 세 점으로 표면의 법선 벡터(바깥쪽)를 계산하는 람다 함수
        auto computeNormal = [](const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2) {
            return glm::normalize(glm::cross(p2 - p0, p1 - p0));
            };

        // 1. 측면(Side wall) 생성
        for (int i = 0; i < sectors; ++i) {
            float theta1 = ((float)i / sectors) * glm::two_pi<float>();
            float theta2 = ((float)(i + 1) / sectors) * glm::two_pi<float>();

            float x1 = std::cos(theta1) * radius;
            float z1 = std::sin(theta1) * radius;
            float x2 = std::cos(theta2) * radius;
            float z2 = std::sin(theta2) * radius;

            glm::vec3 p0(x1, -halfHeight, z1);
            glm::vec3 p1(x2, -halfHeight, z2);
            glm::vec3 p2(x2, halfHeight, z2);
            glm::vec3 p3(x1, halfHeight, z1);

            p0 += centerOffset; p1 += centerOffset; p2 += centerOffset; p3 += centerOffset;

            // 사각형을 두 개의 삼각형으로 분할
            glm::vec3 n1 = computeNormal(p0, p1, p2);
            triangles.push_back({
                glm::vec4(p0, 1.0f), glm::vec4(p1, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(n1, 0.0f)
                });

            glm::vec3 n2 = computeNormal(p0, p2, p3);
            triangles.push_back({
                glm::vec4(p0, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(p3, 1.0f), glm::vec4(n2, 0.0f)
                });
        }

        // 2. 위쪽 면(Top Cap) 생성
        glm::vec3 topCenter(0.0f, halfHeight, 0.0f);
        topCenter += centerOffset;
        for (int i = 0; i < sectors; ++i) {
            float theta1 = ((float)i / sectors) * glm::two_pi<float>();
            float theta2 = ((float)(i + 1) / sectors) * glm::two_pi<float>();

            glm::vec3 p1(std::cos(theta1) * radius, halfHeight, std::sin(theta1) * radius);
            glm::vec3 p2(std::cos(theta2) * radius, halfHeight, std::sin(theta2) * radius);
            p1 += centerOffset; p2 += centerOffset;

            glm::vec3 n = computeNormal(topCenter, p1, p2);
            triangles.push_back({
                glm::vec4(topCenter, 1.0f), glm::vec4(p1, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(n, 0.0f)
                });
        }


        // 3. 아래쪽 면(Bottom Cap) 생성
        glm::vec3 bottomCenter(0.0f, -halfHeight, 0.0f);
        bottomCenter += centerOffset;
        for (int i = 0; i < sectors; ++i) {
            float theta1 = ((float)i / sectors) * glm::two_pi<float>();
            float theta2 = ((float)(i + 1) / sectors) * glm::two_pi<float>();

            glm::vec3 p1(std::cos(theta1) * radius, -halfHeight, std::sin(theta1) * radius);
            glm::vec3 p2(std::cos(theta2) * radius, -halfHeight, std::sin(theta2) * radius);
            p1 += centerOffset; p2 += centerOffset;

            glm::vec3 n = computeNormal(bottomCenter, p2, p1);
            triangles.push_back({
                glm::vec4(bottomCenter, 1.0f), glm::vec4(p1, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(n, 0.0f)
                });
        }
    }

    // 베벨(모따기) 처리된 원기둥 메쉬 생성 (y축 정렬)
    // 윗면과 아랫면의 평면을 유지하면서 90도 모서리만 둥글게 깎아 Jumpy 현상을 방지합니다.
    void generateBeveledCylinder(float radius, float height, float bevelRadius, int sectors, int bevelSegments, glm::vec3 centerOffset = glm::vec3(0.0f)) {
        triangles.clear();
        float halfHeight = height * 0.5f;

        // 베벨 반경이 전체 크기를 초과하지 않도록 안전장치 적용
        bevelRadius = std::min(bevelRadius, std::min(radius, halfHeight));
        float innerRadius = radius - bevelRadius;

        // 프로파일(2D 단면) 좌표 생성 (Y축을 따라 위에서 아래로)
        std::vector<glm::vec2> profile;

        // 1. 윗면 중심점
        profile.push_back({ 0.0f, halfHeight });

        // 2. 상단 모서리 베벨 (90도 곡선)
        for (int i = 0; i <= bevelSegments; ++i) {
            float angle = (float)i / bevelSegments * (glm::pi<float>() / 2.0f);
            float px = innerRadius + bevelRadius * std::sin(angle);
            float py = halfHeight - bevelRadius + bevelRadius * std::cos(angle);
            profile.push_back({ px, py });
        }

        // 3. 하단 모서리 베벨 (90도 곡선)
        for (int i = 0; i <= bevelSegments; ++i) {
            float angle = (glm::pi<float>() / 2.0f) + (float)i / bevelSegments * (glm::pi<float>() / 2.0f);
            float px = innerRadius + bevelRadius * std::sin(angle);
            float py = -halfHeight + bevelRadius + bevelRadius * std::cos(angle);
            profile.push_back({ px, py });
        }

        // 4. 아랫면 중심점
        profile.push_back({ 0.0f, -halfHeight });

        // 세 점으로 표면의 법선 벡터(바깥쪽)를 계산하는 람다 함수
        auto computeNormal = [](const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2) {
            return glm::normalize(glm::cross(p2 - p0, p1 - p0));
            };

        // 행(Row)과 열(Col) 인덱스를 기반으로 3D 좌표를 계산하는 람다 함수
        auto getPos = [&](int r, int c) -> glm::vec3 {
            float theta = (float)c / sectors * glm::two_pi<float>();
            float px = profile[r].x;
            float py = profile[r].y;
            return glm::vec3(px * std::cos(theta), py, px * std::sin(theta));
            };

        int totalRows = profile.size();

        // 격자(Grid)를 순회하며 삼각형 메쉬 생성
        for (int r = 0; r < totalRows - 1; ++r) {
            for (int c = 0; c < sectors; ++c) {
                // CCW 방향으로 정점 구성 (바깥쪽을 바라보도록)
                glm::vec3 p0 = getPos(r + 1, c) + centerOffset;     // Bottom-Left
                glm::vec3 p1 = getPos(r + 1, c + 1) + centerOffset; // Bottom-Right
                glm::vec3 p2 = getPos(r, c + 1) + centerOffset;     // Top-Right
                glm::vec3 p3 = getPos(r, c) + centerOffset;         // Top-Left

                // 삼각형 1 (아랫면 중심인 경우 p0 == p1 이므로 생성 스킵)
                if (r < totalRows - 2) {
                    glm::vec3 n1 = computeNormal(p0, p1, p2);
                    triangles.push_back({
                        glm::vec4(p0, 1.0f), glm::vec4(p1, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(n1, 0.0f)
                        });
                }

                // 삼각형 2 (윗면 중심인 경우 p2 == p3 이므로 생성 스킵)
                if (r > 0) {
                    glm::vec3 n2 = computeNormal(p0, p2, p3);
                    triangles.push_back({
                        glm::vec4(p0, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(p3, 1.0f), glm::vec4(n2, 0.0f)
                        });
                }
            }
        }
    }

    // 원뿔(Cone) 메쉬 생성 (y축 정렬)
    void generateCone(float radius, float height, int sectors, glm::vec3 centerOffset = glm::vec3(0.0f)) {
        triangles.clear();
        float halfHeight = height * 0.5f;

        // 세 점으로 표면의 법선 벡터(바깥쪽)를 계산하는 람다 함수
        auto computeNormal = [](const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2) {
            return glm::normalize(glm::cross(p2 - p0, p1 - p0));
            };

        glm::vec3 tip(0.0f, halfHeight, 0.0f);
        tip += centerOffset;

        glm::vec3 bottomCenter(0.0f, -halfHeight, 0.0f);
        bottomCenter += centerOffset;

        for (int i = 0; i < sectors; ++i) {
            float theta1 = ((float)i / sectors) * glm::two_pi<float>();
            float theta2 = ((float)(i + 1) / sectors) * glm::two_pi<float>();

            glm::vec3 p1(std::cos(theta1) * radius, -halfHeight, std::sin(theta1) * radius);
            glm::vec3 p2(std::cos(theta2) * radius, -halfHeight, std::sin(theta2) * radius);

            p1 += centerOffset;
            p2 += centerOffset;

            // 1. 측면 삼각형 생성 (tip, p1, p2 순서로 배치하여 법선이 바깥을 향하게 함)
            glm::vec3 nSide = computeNormal(tip, p1, p2);
            triangles.push_back({
                glm::vec4(tip, 1.0f), glm::vec4(p1, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(nSide, 0.0f)
                });

            // 2. 밑면 삼각형 생성 (bottomCenter, p2, p1 순서로 배치하여 법선이 아래를 향하게 함)
            glm::vec3 nBottom = computeNormal(bottomCenter, p2, p1);
            triangles.push_back({
                glm::vec4(bottomCenter, 1.0f), glm::vec4(p2, 1.0f), glm::vec4(p1, 1.0f), glm::vec4(nBottom, 0.0f)
                });
        }
    }


    void computeAngleWeightedPseudonormals() {
        std::map<glm::vec3, glm::vec3, Vec3Comparator> vertexNormals;

        // 1단계: 모든 정점에 대해 각도 가중치 법선 누적
        for (const auto& tri : triangles) {
            glm::vec3 p0 = glm::vec3(tri.v0);
            glm::vec3 p1 = glm::vec3(tri.v1);
            glm::vec3 p2 = glm::vec3(tri.v2);
            glm::vec3 n = glm::vec3(tri.normal); // 면 법선

            // 각 정점에서의 엣지 벡터 계산
            glm::vec3 e01 = glm::normalize(p1 - p0);
            glm::vec3 e02 = glm::normalize(p2 - p0);
            glm::vec3 e10 = glm::normalize(p0 - p1);
            glm::vec3 e12 = glm::normalize(p2 - p1);
            glm::vec3 e20 = glm::normalize(p0 - p2);
            glm::vec3 e21 = glm::normalize(p1 - p2);

            // 각도(내각) 계산 (라디안)
            float angle0 = std::acos(std::clamp(glm::dot(e01, e02), -1.0f, 1.0f));
            float angle1 = std::acos(std::clamp(glm::dot(e10, e12), -1.0f, 1.0f));
            float angle2 = std::acos(std::clamp(glm::dot(e20, e21), -1.0f, 1.0f));

            // 맵에 누적 (면 법선 * 각도 가중치)
            vertexNormals[p0] += n * angle0;
            vertexNormals[p1] += n * angle1;
            vertexNormals[p2] += n * angle2;
        }

        // 2단계: 누적된 법선 정규화 및 삼각형 구조체에 할당
        for (auto& tri : triangles) {
            glm::vec3 p0 = glm::vec3(tri.v0);
            glm::vec3 p1 = glm::vec3(tri.v1);
            glm::vec3 p2 = glm::vec3(tri.v2);

            tri.n0 = glm::vec4(glm::normalize(vertexNormals[p0]), 0.0f);
            tri.n1 = glm::vec4(glm::normalize(vertexNormals[p1]), 0.0f);
            tri.n2 = glm::vec4(glm::normalize(vertexNormals[p2]), 0.0f);
        }
    }

    // BVH 구축 시작
    void buildBVH() {
        computeAngleWeightedPseudonormals();
        bvhNodes.clear();
        std::vector<int> triIndices(triangles.size());
        for (int i = 0; i < triangles.size(); ++i) {
            triIndices[i] = i;
        }
        buildRecursive(triIndices, 0, triIndices.size());
    }

    std::vector<ClothNode> getRenderVertices() const {
        std::vector<ClothNode> renderVerts;
        renderVerts.reserve(triangles.size() * 3);

        // 원기둥의 색상을 눈에 띄는 붉은색으로 지정
        glm::vec4 color = glm::vec4(0.2f, 0.1f, 0.1f, 1.0f);

        for (const auto& tri : triangles) {
            ClothNode n0{}, n1{}, n2{};

            n0.pos = tri.v0; n0.color = color;
            n1.pos = tri.v1; n1.color = color;
            n2.pos = tri.v2; n2.color = color;

            renderVerts.push_back(n0);
            renderVerts.push_back(n1);
            renderVerts.push_back(n2);
        }
        return renderVerts;
    }

private:
    // 삼각형의 중심(Centroid) 계산
    glm::vec3 getCentroid(const SolidTriangle& tri) {
        return glm::vec3(tri.v0 + tri.v1 + tri.v2) / 3.0f;
    }

    // 재귀적 BVH 분할
    int buildRecursive(std::vector<int>& triIndices, int start, int end) {
        int nodeIndex = bvhNodes.size();
        bvhNodes.push_back(BVHNode());

        glm::vec3 minPos = glm::vec3(std::numeric_limits<float>::max());
        glm::vec3 maxPos = glm::vec3(-std::numeric_limits<float>::max());

        // AABB 계산 (flattened 구조에 맞게 수정)
        for (int i = start; i < end; ++i) {
            const SolidTriangle& tri = triangles[triIndices[i]];
            glm::vec3 p0 = glm::vec3(tri.v0);
            glm::vec3 p1 = glm::vec3(tri.v1);
            glm::vec3 p2 = glm::vec3(tri.v2);

            minPos = glm::min(minPos, glm::min(p0, glm::min(p1, p2)));
            maxPos = glm::max(maxPos, glm::max(p0, glm::max(p1, p2)));
        }

        bvhNodes[nodeIndex].aabbMin = glm::vec4(minPos, 0.0f);
        bvhNodes[nodeIndex].aabbMax = glm::vec4(maxPos, 0.0f);

        // 리프 노드
        if (end - start == 1) {
            bvhNodes[nodeIndex].leftChild = -1;
            bvhNodes[nodeIndex].rightChild = -1;
            bvhNodes[nodeIndex].triangleIndex = triIndices[start];
        }
        // 내부 노드
        else {
            glm::vec3 extent = maxPos - minPos;
            int axis = 0;
            if (extent.y > extent.x) axis = 1;
            if (extent.z > extent[axis]) axis = 2;

            std::sort(triIndices.begin() + start, triIndices.begin() + end,
                [&](int a, int b) {
                    return getCentroid(triangles[a])[axis] < getCentroid(triangles[b])[axis];
                });

            int mid = start + (end - start) / 2;
            int leftChild = buildRecursive(triIndices, start, mid);
            int rightChild = buildRecursive(triIndices, mid, end);

            bvhNodes[nodeIndex].leftChild = leftChild;
            bvhNodes[nodeIndex].rightChild = rightChild;
            bvhNodes[nodeIndex].triangleIndex = -1;
        }

        return nodeIndex;
    }
};



static SolidObject createCollisionCylinder() {
    SolidObject obj;
    //obj.generateCylinder_Legacy(0.4f, 0.4f, 128, glm::vec3(0.0f, -2.5f, 0.0f));
	//obj.generateBeveledCylinder(0.4f, 0.4f, 0.05f, 128, 16, glm::vec3(0.0f, -0.5f, 0.0f));
    obj.generateCone(0.2f, 0.4f, 128, glm::vec3(0.0f, -0.5f, 0.0f));
    //obj.generateCapsule(0.4f, 0.4f, 128, 32, glm::vec3(0.0f, -0.5f, 0.0f));
    obj.buildBVH();
    return obj;
}

const SolidObject collisionObject = createCollisionCylinder();

struct ConstraintData {
    int ndof;
    int _padding[3];
    glm::vec4 p;  // 제약 방향 1
    glm::vec4 q;  // 제약 방향 2
    glm::vec4 z;  // 제약된 방향으로 강제할 속도 변화량
    glm::vec4 y;  // 위치 보정 벡터 (충돌 시 표면 밖으로 밀어낼 벡터)
};


class HelloTriangleApplication {
public:
    void run() {
        initWindow();
        initVulkan();
        mainLoop();
        cleanup();
    }

private:
    GLFWwindow* window;

    VkInstance instance;
    VkDebugUtilsMessengerEXT debugMessenger;
    VkSurfaceKHR surface;

    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device;

    VkQueue graphicsQueue;
    VkQueue presentQueue;

    VkSwapchainKHR swapChain;
    std::vector<VkImage> swapChainImages;
    VkFormat swapChainImageFormat;
    VkExtent2D swapChainExtent;
    std::vector<VkImageView> swapChainImageViews;
    std::vector<VkFramebuffer> swapChainFramebuffers;

    VkImage depthImage;
    VkDeviceMemory depthImageMemory;
    VkImageView depthImageView;

    VkRenderPass renderPass;
    VkDescriptorSetLayout computeDescriptorSetLayout;
    VkPipelineLayout computePipelineLayout;

    VkPipeline computeStretchShearForcePipeline;
    VkPipeline computeBendForcePipeline;
    VkPipeline computeCollisionPipeline;
    VkPipeline computeVectorB_StretchShearPipeline;
    VkPipeline computeVectorB_BendPipeline;
    VkPipeline computeVectorB_NodesPipeline;
    VkPipeline computeInitCGPipeline;
    VkPipeline computeMatrixAssembly_StretchShearPipeline; // 매 프레임 초반 BCRS 행렬 Value를 조립하는 파이프라인
    VkPipeline computeMatrixAssembly_BendPipeline;
    VkPipeline computeDiagInvPipeline;
    VkPipeline computeMatrixVectorBCRSPipeline; // CG 루프 내에서 q = Ac를 단번에 수행하는 파이프라인
    //VkPipeline computeDotProductRRPipeline;
    VkPipeline computeDotProductRSPipeline;
    VkPipeline computeVectorSPipeline;
    VkPipeline computeDotProductCQPipeline;
    VkPipeline computeFinalReductPipeline;
    VkPipeline updateXandRPipeline;
    VkPipeline updateCPipeline;
    VkPipeline computeAlphaPipeline;
    VkPipeline computeBetaPipeline;
    VkPipeline computeConstraintForcePipeline;
    VkPipeline computeConstraintUpdatePipeline;
    VkPipeline integratePipeline;

    VkDescriptorSetLayout descriptorSetLayout;
    VkPipelineLayout pipelineLayout;
    VkPipeline graphicsPipeline;

    VkCommandPool commandPool;

    std::vector<VkBuffer> shaderStorageBuffers;
    std::vector<VkDeviceMemory> shaderStorageBuffersMemory;
    VkBuffer forceBuffer;
    VkDeviceMemory forceBufferMemory;
    VkBuffer vectorBBuffer;
    VkDeviceMemory vectorBBufferMemory;
    VkBuffer deltaVBuffer;
    VkDeviceMemory deltaVBufferMemory;
    VkBuffer residualBuffer;
    VkDeviceMemory residualBufferMemory;
    VkBuffer searchDirBuffer;
    VkDeviceMemory searchDirBufferMemory;
    VkBuffer vectorQBuffer;
    VkDeviceMemory vectorQBufferMemory;
    VkBuffer partialSumsBuffer;
    VkDeviceMemory partialSumsBufferMemory;
    VkBuffer CGResultBuffer;
    VkDeviceMemory CGResultBufferMemory;
    VkBuffer indexBuffer;
    VkDeviceMemory indexBufferMemory;
    VkBuffer triangleElementBuffer;
    VkDeviceMemory triangleElementBufferMemory;
    VkBuffer bendElementBuffer;
    VkDeviceMemory bendElementBufferMemory;
    VkBuffer dfv_dfcBuffer;
    VkDeviceMemory dfv_dfcBufferMemory;
    VkBuffer bcrsRowPtrBuffer;
    VkDeviceMemory bcrsRowPtrBufferMemory;
    VkBuffer bcrsColIdxBuffer;
    VkDeviceMemory bcrsColIdxBufferMemory;
    VkBuffer bcrsValBuffer;
    VkDeviceMemory bcrsValBufferMemory;
    VkBuffer solidVertexBuffer;
    VkDeviceMemory solidVertexBufferMemory;
    uint32_t solidVertexCount;
    VkBuffer constraintBuffer;
    VkDeviceMemory constraintBufferMemory;
    VkBuffer BVHBuffer;
    VkDeviceMemory BVHBufferMemory;
    VkBuffer solidTriangleBuffer;
	VkDeviceMemory solidTriangleBufferMemory;
    VkBuffer constraintForceBuffer;
    VkDeviceMemory constraintForceBufferMemory;
    VkBuffer frictionDampingBuffer;
    VkDeviceMemory frictionDampingBufferMemory;
    VkBuffer diagInvBuffer;
    VkDeviceMemory diagInvBufferMemory;
    VkBuffer vectorSBuffer;
    VkDeviceMemory vectorSBufferMemory;


    std::vector<VkBuffer> uniformBuffers;
    std::vector<VkDeviceMemory> uniformBuffersMemory;
    std::vector<void*> uniformBuffersMapped;


    VkDescriptorPool descriptorPool;
    std::vector<VkDescriptorSet> computeDescriptorSets;
    std::vector<VkDescriptorSet> descriptorSets;

    std::vector<VkCommandBuffer> commandBuffers;

    std::vector<VkSemaphore> imageAvailableSemaphores;
    std::vector<VkSemaphore> renderFinishedSemaphores;
    std::vector<VkFence> inFlightFences;
    uint32_t currentFrame = 0;

    bool framebufferResized = false;

    void initWindow() {
        glfwInit();

        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

        window = glfwCreateWindow(WIDTH, HEIGHT, "Vulkan", nullptr, nullptr);
        glfwSetWindowUserPointer(window, this);
        glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
    }

    static void framebufferResizeCallback(GLFWwindow* window, int width, int height) {
        auto app = reinterpret_cast<HelloTriangleApplication*>(glfwGetWindowUserPointer(window));
        app->framebufferResized = true;
    }

    void initVulkan() {
        generateElementsAndColors(nodes, indices, triColoring, bendColoring);
        createInstance();
        setupDebugMessenger();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        createSwapChain();
        createImageViews();
        createRenderPass();
        createComputeDescriptorSetLayout();
        createDescriptorSetLayout();
        createComputePipeline();
        createGraphicsPipeline();
        createDepthResources();
        createFramebuffers();
        createCommandPool();
        createShaderStorageBuffer();
        createSolidBuffer();
        createIndexBuffer();
        createUniformBuffers();
        createDescriptorPool();
        createComputeDescriptorSets();
        createDescriptorSets();
        createCommandBuffers();
        createSyncObjects();
    }

    //void mainLoop() {
    //    const double targetFrameTime = 1.0 / 1000.0;
    //    double previousTime = glfwGetTime();
    //    int frameCount = 0;
    //
    //    while (!glfwWindowShouldClose(window)) {
    //        auto frameStart = std::chrono::high_resolution_clock::now();
    //
    //        glfwPollEvents();
    //
    //        double currentTime = glfwGetTime();
    //        frameCount++;
    //
    //        // 1초마다 FPS 갱신
    //        if (currentTime - previousTime >= 1.0) {
    //            // 창 제목 문자열 생성
    //            std::string title = "FPS: " + std::to_string(frameCount);
    //
    //            // GLFW 창 제목 업데이트
    //            glfwSetWindowTitle(window, title.c_str());
    //
    //            // 변수 초기화
    //            frameCount = 0;
    //            previousTime = currentTime;
    //        }
    //
    //
    //        drawFrame();
    //
    //        //프레임 종료 시간 기록 및 경과 시간 계산
    //        auto frameEnd = std::chrono::high_resolution_clock::now();
    //        std::chrono::duration<double> elapsedTime = frameEnd - frameStart;
    //        
    //        // 목표 시간보다 빠르게 끝났다면, 남은 시간만큼 대기 (Sleep)
    //        if (elapsedTime.count() < targetFrameTime) {
    //            std::chrono::duration<double> sleepTime(targetFrameTime - elapsedTime.count());
    //            std::this_thread::sleep_for(sleepTime);
    //        }
    //    }
    //
    //    vkDeviceWaitIdle(device);
    //}

    void mainLoop() {
        int frameCount = 0;
        double previousTime = glfwGetTime();
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            drawFrame();
            double currentTime = glfwGetTime();
            frameCount++;
            // 1초마다 FPS 갱신
            if (currentTime - previousTime >= 1.0) {
                // 창 제목 문자열 생성
                std::string title = "FPS: " + std::to_string(frameCount);
    
                // GLFW 창 제목 업데이트
                glfwSetWindowTitle(window, title.c_str());
    
                // 변수 초기화
                frameCount = 0;
                previousTime = currentTime;
            }
        }
        vkDeviceWaitIdle(device);
    }

    void cleanupSwapChain() {
        for (auto framebuffer : swapChainFramebuffers) {
            vkDestroyFramebuffer(device, framebuffer, nullptr);
        }

        for (auto imageView : swapChainImageViews) {
            vkDestroyImageView(device, imageView, nullptr);
        }

        vkDestroySwapchainKHR(device, swapChain, nullptr);
        vkDestroyImageView(device, depthImageView, nullptr);
        vkDestroyImage(device, depthImage, nullptr);
        vkFreeMemory(device, depthImageMemory, nullptr);
    }

    void cleanup() {
        cleanupSwapChain();

        vkDestroyPipeline(device, graphicsPipeline, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        //vkDestroyPipeline(device, computeForcePipeline, nullptr);
        vkDestroyPipeline(device, computeStretchShearForcePipeline, nullptr);
        vkDestroyPipeline(device, computeBendForcePipeline, nullptr);
        //vkDestroyPipeline(device, computeVectorBPipeline, nullptr);
		vkDestroyPipeline(device, computeCollisionPipeline, nullptr);
		vkDestroyPipeline(device, computeVectorB_StretchShearPipeline, nullptr);
        vkDestroyPipeline(device, computeVectorB_BendPipeline, nullptr);
        vkDestroyPipeline(device, computeVectorB_NodesPipeline, nullptr);
        vkDestroyPipeline(device, computeInitCGPipeline, nullptr);
        //vkDestroyPipeline(device, computeMatrixVectorMultiplyPipeline, nullptr);
        //vkDestroyPipeline(device, computeMatrixVector_StretchShearPipeline, nullptr);
        //vkDestroyPipeline(device, computeMatrixVector_BendPipeline, nullptr);
        //vkDestroyPipeline(device, computeMatrixVector_NodesPipeline, nullptr);
        vkDestroyPipeline(device, computeMatrixAssembly_StretchShearPipeline, nullptr);
        vkDestroyPipeline(device, computeMatrixAssembly_BendPipeline, nullptr);
		vkDestroyPipeline(device, computeDiagInvPipeline, nullptr);
		vkDestroyPipeline(device, computeVectorSPipeline, nullptr);
        vkDestroyPipeline(device, computeMatrixVectorBCRSPipeline, nullptr);
        //vkDestroyPipeline(device, computeDotProductRRPipeline, nullptr);
        vkDestroyPipeline(device, computeDotProductRSPipeline, nullptr);
        vkDestroyPipeline(device, computeDotProductCQPipeline, nullptr);
        vkDestroyPipeline(device, computeFinalReductPipeline, nullptr);
        vkDestroyPipeline(device, updateXandRPipeline, nullptr);
        vkDestroyPipeline(device, updateCPipeline, nullptr);
        vkDestroyPipeline(device, computeAlphaPipeline, nullptr);
        vkDestroyPipeline(device, computeBetaPipeline, nullptr);
        vkDestroyPipeline(device, computeConstraintForcePipeline, nullptr);
		vkDestroyPipeline(device, computeConstraintUpdatePipeline, nullptr);
        vkDestroyPipeline(device, integratePipeline, nullptr);
		vkDestroyPipelineLayout(device, computePipelineLayout, nullptr);
        vkDestroyRenderPass(device, renderPass, nullptr);

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            vkDestroyBuffer(device, uniformBuffers[i], nullptr);
            vkFreeMemory(device, uniformBuffersMemory[i], nullptr);
            vkDestroyBuffer(device, shaderStorageBuffers[i], nullptr);
            vkFreeMemory(device, shaderStorageBuffersMemory[i], nullptr);
        }

        vkDestroyBuffer(device, forceBuffer, nullptr);
        vkFreeMemory(device, forceBufferMemory, nullptr);
        vkDestroyBuffer(device, vectorBBuffer, nullptr);
        vkFreeMemory(device, vectorBBufferMemory, nullptr);
        vkDestroyBuffer(device, deltaVBuffer, nullptr);
        vkFreeMemory(device, deltaVBufferMemory, nullptr);
        vkDestroyBuffer(device, residualBuffer, nullptr);
        vkFreeMemory(device, residualBufferMemory, nullptr);
        vkDestroyBuffer(device, searchDirBuffer, nullptr);
        vkFreeMemory(device, searchDirBufferMemory, nullptr);
        vkDestroyBuffer(device, vectorQBuffer, nullptr);
        vkFreeMemory(device, vectorQBufferMemory, nullptr);
        vkDestroyBuffer(device, partialSumsBuffer, nullptr);
        vkFreeMemory(device, partialSumsBufferMemory, nullptr);
        vkDestroyBuffer(device, CGResultBuffer, nullptr);
        vkFreeMemory(device, CGResultBufferMemory, nullptr);
        vkDestroyBuffer(device, triangleElementBuffer, nullptr);
        vkFreeMemory(device, triangleElementBufferMemory, nullptr);
        vkDestroyBuffer(device, bendElementBuffer, nullptr);
        vkFreeMemory(device, bendElementBufferMemory, nullptr);
        vkDestroyBuffer(device, dfv_dfcBuffer, nullptr);
        vkFreeMemory(device, dfv_dfcBufferMemory, nullptr);
        vkDestroyBuffer(device, bcrsRowPtrBuffer, nullptr);
        vkFreeMemory(device, bcrsRowPtrBufferMemory, nullptr);
        vkDestroyBuffer(device, bcrsColIdxBuffer, nullptr);
        vkFreeMemory(device, bcrsColIdxBufferMemory, nullptr);
        vkDestroyBuffer(device, bcrsValBuffer, nullptr);
        vkFreeMemory(device, bcrsValBufferMemory, nullptr);
        vkDestroyBuffer(device, solidVertexBuffer, nullptr);
        vkFreeMemory(device, solidVertexBufferMemory, nullptr);
		vkDestroyBuffer(device, constraintBuffer, nullptr);
        vkFreeMemory(device, constraintBufferMemory, nullptr);
		vkDestroyBuffer(device, BVHBuffer, nullptr);
		vkFreeMemory(device, BVHBufferMemory, nullptr);
		vkDestroyBuffer(device, solidTriangleBuffer, nullptr);
		vkFreeMemory(device, solidTriangleBufferMemory, nullptr);
		vkDestroyBuffer(device, constraintForceBuffer, nullptr);
		vkFreeMemory(device, constraintForceBufferMemory, nullptr);
		vkDestroyBuffer(device, frictionDampingBuffer, nullptr);
		vkFreeMemory(device, frictionDampingBufferMemory, nullptr);
		vkDestroyBuffer(device, diagInvBuffer, nullptr);
		vkFreeMemory(device, diagInvBufferMemory, nullptr);
		vkDestroyBuffer(device, vectorSBuffer, nullptr);
        vkFreeMemory(device, vectorSBufferMemory, nullptr);

        vkDestroyBuffer(device, indexBuffer, nullptr);
        vkFreeMemory(device, indexBufferMemory, nullptr);

        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        vkDestroyDescriptorSetLayout(device, computeDescriptorSetLayout, nullptr);

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            vkDestroySemaphore(device, imageAvailableSemaphores[i], nullptr);
            vkDestroyFence(device, inFlightFences[i], nullptr);
        }

        for (auto semaphore : renderFinishedSemaphores) {
            vkDestroySemaphore(device, semaphore, nullptr);
        }
        vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyDevice(device, nullptr);

        if (enableValidationLayers) {
            DestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
        }

        vkDestroySurfaceKHR(instance, surface, nullptr);
        vkDestroyInstance(instance, nullptr);

        glfwDestroyWindow(window);

        glfwTerminate();
    }

    void recreateSwapChain() {
        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        while (width == 0 || height == 0) {
            glfwGetFramebufferSize(window, &width, &height);
            glfwWaitEvents();
        }

        vkDeviceWaitIdle(device);

        cleanupSwapChain();

        createSwapChain();
        createImageViews();
        // 렌더패스나 파이프라인 재생성 전에 호출
        createDepthResources();
        createFramebuffers();
    }

    void createInstance() {
        if (enableValidationLayers && !checkValidationLayerSupport()) {
            throw std::runtime_error("validation layers requested, but not available!");
        }

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Hello Triangle";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "No Engine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_0;

        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;

        auto extensions = getRequiredExtensions();
        createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        createInfo.ppEnabledExtensionNames = extensions.data();

        VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
        if (enableValidationLayers) {
            createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
            createInfo.ppEnabledLayerNames = validationLayers.data();

            populateDebugMessengerCreateInfo(debugCreateInfo);
            createInfo.pNext = (VkDebugUtilsMessengerCreateInfoEXT*)&debugCreateInfo;
        }
        else {
            createInfo.enabledLayerCount = 0;

            createInfo.pNext = nullptr;
        }

        if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
            throw std::runtime_error("failed to create instance!");
        }
    }

    void populateDebugMessengerCreateInfo(VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
        createInfo = {};
        createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        createInfo.pfnUserCallback = debugCallback;
    }

    void setupDebugMessenger() {
        if (!enableValidationLayers) return;

        VkDebugUtilsMessengerCreateInfoEXT createInfo;
        populateDebugMessengerCreateInfo(createInfo);

        if (CreateDebugUtilsMessengerEXT(instance, &createInfo, nullptr, &debugMessenger) != VK_SUCCESS) {
            throw std::runtime_error("failed to set up debug messenger!");
        }
    }

    void createSurface() {
        if (glfwCreateWindowSurface(instance, window, nullptr, &surface) != VK_SUCCESS) {
            throw std::runtime_error("failed to create window surface!");
        }
    }

    void pickPhysicalDevice() {
        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);

        if (deviceCount == 0) {
            throw std::runtime_error("failed to find GPUs with Vulkan support!");
        }

        std::vector<VkPhysicalDevice> devices(deviceCount);
        vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());

        for (const auto& device : devices) {
            if (isDeviceSuitable(device)) {
                physicalDevice = device;
                break;
            }
        }

        if (physicalDevice == VK_NULL_HANDLE) {
            throw std::runtime_error("failed to find a suitable GPU!");
        }
    }

    void createLogicalDevice() {
        QueueFamilyIndices indices = findQueueFamilies(physicalDevice);

        std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
        std::set<uint32_t> uniqueQueueFamilies = { indices.graphicsFamily.value(), indices.presentFamily.value() };

        float queuePriority = 1.0f;
        for (uint32_t queueFamily : uniqueQueueFamilies) {
            VkDeviceQueueCreateInfo queueCreateInfo{};
            queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queueCreateInfo.queueFamilyIndex = queueFamily;
            queueCreateInfo.queueCount = 1;
            queueCreateInfo.pQueuePriorities = &queuePriority;
            queueCreateInfos.push_back(queueCreateInfo);
        }

        VkPhysicalDeviceFeatures deviceFeatures{};

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;

        createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size());
        createInfo.pQueueCreateInfos = queueCreateInfos.data();

        createInfo.pEnabledFeatures = &deviceFeatures;

        createInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        createInfo.ppEnabledExtensionNames = deviceExtensions.data();

        if (enableValidationLayers) {
            createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
            createInfo.ppEnabledLayerNames = validationLayers.data();
        }
        else {
            createInfo.enabledLayerCount = 0;
        }

        if (vkCreateDevice(physicalDevice, &createInfo, nullptr, &device) != VK_SUCCESS) {
            throw std::runtime_error("failed to create logical device!");
        }

        vkGetDeviceQueue(device, indices.graphicsFamily.value(), 0, &graphicsQueue);
        vkGetDeviceQueue(device, indices.presentFamily.value(), 0, &presentQueue);
    }

    void createSwapChain() {
        SwapChainSupportDetails swapChainSupport = querySwapChainSupport(physicalDevice);

        VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(swapChainSupport.formats);
        VkPresentModeKHR presentMode = chooseSwapPresentMode(swapChainSupport.presentModes);
        VkExtent2D extent = chooseSwapExtent(swapChainSupport.capabilities);

        uint32_t imageCount = swapChainSupport.capabilities.minImageCount + 1;
        if (swapChainSupport.capabilities.maxImageCount > 0 && imageCount > swapChainSupport.capabilities.maxImageCount) {
            imageCount = swapChainSupport.capabilities.maxImageCount;
        }

        VkSwapchainCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        createInfo.surface = surface;

        createInfo.minImageCount = imageCount;
        createInfo.imageFormat = surfaceFormat.format;
        createInfo.imageColorSpace = surfaceFormat.colorSpace;
        createInfo.imageExtent = extent;
        createInfo.imageArrayLayers = 1;
        createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

        QueueFamilyIndices indices = findQueueFamilies(physicalDevice);
        uint32_t queueFamilyIndices[] = { indices.graphicsFamily.value(), indices.presentFamily.value() };

        if (indices.graphicsFamily != indices.presentFamily) {
            createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            createInfo.queueFamilyIndexCount = 2;
            createInfo.pQueueFamilyIndices = queueFamilyIndices;
        }
        else {
            createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }

        createInfo.preTransform = swapChainSupport.capabilities.currentTransform;
        createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        createInfo.presentMode = presentMode;
        createInfo.clipped = VK_TRUE;

        if (vkCreateSwapchainKHR(device, &createInfo, nullptr, &swapChain) != VK_SUCCESS) {
            throw std::runtime_error("failed to create swap chain!");
        }

        vkGetSwapchainImagesKHR(device, swapChain, &imageCount, nullptr);
        swapChainImages.resize(imageCount);
        vkGetSwapchainImagesKHR(device, swapChain, &imageCount, swapChainImages.data());

        swapChainImageFormat = surfaceFormat.format;
        swapChainExtent = extent;
    }

    void createImageViews() {
        swapChainImageViews.resize(swapChainImages.size());

        for (size_t i = 0; i < swapChainImages.size(); i++) {
            VkImageViewCreateInfo createInfo{};
            createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            createInfo.image = swapChainImages[i];
            createInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            createInfo.format = swapChainImageFormat;
            createInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            createInfo.subresourceRange.baseMipLevel = 0;
            createInfo.subresourceRange.levelCount = 1;
            createInfo.subresourceRange.baseArrayLayer = 0;
            createInfo.subresourceRange.layerCount = 1;

            if (vkCreateImageView(device, &createInfo, nullptr, &swapChainImageViews[i]) != VK_SUCCESS) {
                throw std::runtime_error("failed to create image views!");
            }
        }
    }

    void createRenderPass() {
        VkAttachmentDescription colorAttachment{};
        colorAttachment.format = swapChainImageFormat;
        colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentReference colorAttachmentRef{};
        colorAttachmentRef.attachment = 0;
        colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkAttachmentDescription depthAttachment{};
        depthAttachment.format = VK_FORMAT_D32_SFLOAT; // 깊이 버퍼 포맷 (지원 여부 체크 함수 구현 필요)
        depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depthAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference depthAttachmentRef{};
        depthAttachmentRef.attachment = 1; // Color가 0번이므로 Depth는 1번
        depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorAttachmentRef;
        subpass.pDepthStencilAttachment = &depthAttachmentRef;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.srcAccessMask = 0;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        std::array<VkAttachmentDescription, 2> attachments = { colorAttachment, depthAttachment };
        VkRenderPassCreateInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        renderPassInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
        renderPassInfo.pAttachments = attachments.data();
        renderPassInfo.subpassCount = 1;
        renderPassInfo.pSubpasses = &subpass;
        renderPassInfo.dependencyCount = 1;
        renderPassInfo.pDependencies = &dependency;

        if (vkCreateRenderPass(device, &renderPassInfo, nullptr, &renderPass) != VK_SUCCESS) {
            throw std::runtime_error("failed to create render pass!");
        }
    }

    void createDescriptorSetLayout() {
        VkDescriptorSetLayoutBinding uboLayoutBinding{};
        uboLayoutBinding.binding = 0;
        uboLayoutBinding.descriptorCount = 1;
        uboLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        uboLayoutBinding.pImmutableSamplers = nullptr;
        uboLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 1;
        layoutInfo.pBindings = &uboLayoutBinding;

        if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
            throw std::runtime_error("failed to create descriptor set layout!");
        }
    }
    void createComputePipeline() {
        // Push Constant 설정 (dt 전달용)
        VkPushConstantRange pushConstantRange{};
        pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = sizeof(MeshPushConstants);

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &computeDescriptorSetLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

        if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &computePipelineLayout) != VK_SUCCESS) {
            throw std::runtime_error("failed to create compute pipeline layout!");
        }

        auto createPipeline = [&](const std::string& shaderPath, VkPipeline& pipeline) {
            auto shaderCode = readFile(shaderPath);
            VkShaderModule shaderModule = createShaderModule(shaderCode);

            VkPipelineShaderStageCreateInfo stageInfo{};
            stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stageInfo.module = shaderModule;
            stageInfo.pName = "main";

            VkComputePipelineCreateInfo pipelineInfo{};
            pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipelineInfo.layout = computePipelineLayout;
            pipelineInfo.stage = stageInfo;

            if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
                throw std::runtime_error("failed to create compute pipeline: " + shaderPath);
            }
            vkDestroyShaderModule(device, shaderModule, nullptr);
            };

        createPipeline("shaders/ComputeStretchShearForce.comp.spv", computeStretchShearForcePipeline);
        createPipeline("shaders/ComputeBendForce.comp.spv", computeBendForcePipeline);
		createPipeline("shaders/ComputeCollision.comp.spv", computeCollisionPipeline);
        createPipeline("shaders/ComputeVectorB_StretchShear.comp.spv", computeVectorB_StretchShearPipeline);
        createPipeline("shaders/ComputeVectorB_Bend.comp.spv", computeVectorB_BendPipeline);
        createPipeline("shaders/ComputeVectorB_Nodes.comp.spv", computeVectorB_NodesPipeline);
        createPipeline("shaders/ComputeInitCG.comp.spv", computeInitCGPipeline);
        createPipeline("shaders/ComputeMatrixAssembly_StretchShear.comp.spv", computeMatrixAssembly_StretchShearPipeline);
        createPipeline("shaders/ComputeMatrixAssembly_Bend.comp.spv", computeMatrixAssembly_BendPipeline);
		createPipeline("shaders/ComputeDiagInv.comp.spv", computeDiagInvPipeline);
		createPipeline("shaders/ComputeVectorS.comp.spv", computeVectorSPipeline);
        createPipeline("shaders/ComputeMatrixVector_BCRS.comp.spv", computeMatrixVectorBCRSPipeline);
        //createPipeline("shaders/ComputeDotProduct_RR.comp.spv", computeDotProductRRPipeline);
		createPipeline("shaders/ComputeDotProduct_RS.comp.spv", computeDotProductRSPipeline);
        createPipeline("shaders/ComputeDotProduct_CQ.comp.spv", computeDotProductCQPipeline);
        createPipeline("shaders/ComputeFinalReduct.comp.spv", computeFinalReductPipeline);
        createPipeline("shaders/UpdateXandR.comp.spv", updateXandRPipeline);
        createPipeline("shaders/UpdateC.comp.spv", updateCPipeline); // (알고리즘의 c를 업데이트하는 역할)
        createPipeline("shaders/ComputeAlpha.comp.spv", computeAlphaPipeline);
        createPipeline("shaders/ComputeBeta.comp.spv", computeBetaPipeline);
		createPipeline("shaders/ComputeConstraintForce.comp.spv", computeConstraintForcePipeline);
		createPipeline("shaders/ComputeConstraintUpdate.comp.spv", computeConstraintUpdatePipeline);
        createPipeline("shaders/Integrate.comp.spv", integratePipeline);
    }
    void createGraphicsPipeline() {
        auto vertShaderCode = readFile("shaders/VertexShader.vert.spv");
        auto fragShaderCode = readFile("shaders/FragmentShader.frag.spv");

        VkShaderModule vertShaderModule = createShaderModule(vertShaderCode);
        VkShaderModule fragShaderModule = createShaderModule(fragShaderCode);

        VkPipelineShaderStageCreateInfo vertShaderStageInfo{};
        vertShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        vertShaderStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
        vertShaderStageInfo.module = vertShaderModule;
        vertShaderStageInfo.pName = "main";

        VkPipelineShaderStageCreateInfo fragShaderStageInfo{};
        fragShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        fragShaderStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragShaderStageInfo.module = fragShaderModule;
        fragShaderStageInfo.pName = "main";

        VkPipelineShaderStageCreateInfo shaderStages[] = { vertShaderStageInfo, fragShaderStageInfo };

        VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
        vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        auto bindingDescription = ClothNode::getBindingDescription();
        auto attributeDescriptions = ClothNode::getAttributeDescriptions();

        vertexInputInfo.vertexBindingDescriptionCount = 1;
        vertexInputInfo.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributeDescriptions.size());
        vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
        vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions.data();

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        inputAssembly.primitiveRestartEnable = VK_FALSE;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.sampleShadingEnable = VK_FALSE;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        colorBlendAttachment.blendEnable = VK_FALSE;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.logicOpEnable = VK_FALSE;
        colorBlending.logicOp = VK_LOGIC_OP_COPY;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorBlendAttachment;
        colorBlending.blendConstants[0] = 0.0f;
        colorBlending.blendConstants[1] = 0.0f;
        colorBlending.blendConstants[2] = 0.0f;
        colorBlending.blendConstants[3] = 0.0f;

        // VkGraphicsPipelineCreateInfo 생성 전에 다음 구조체를 추가합니다.
        VkPipelineDepthStencilStateCreateInfo depthStencil{};
        depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depthStencil.depthTestEnable = VK_TRUE;       // 깊이 테스트 활성화
        depthStencil.depthWriteEnable = VK_TRUE;      // 깊이 버퍼 쓰기 활성화
        depthStencil.depthCompareOp = VK_COMPARE_OP_LESS; // 더 작은 Z값(더 가까운 값)일 때 통과
        depthStencil.depthBoundsTestEnable = VK_FALSE;
        depthStencil.stencilTestEnable = VK_FALSE;

        std::vector<VkDynamicState> dynamicStates = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR
        };
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
        dynamicState.pDynamicStates = dynamicStates.data();

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;

        if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
            throw std::runtime_error("failed to create pipeline layout!");
        }

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = 2;
        pipelineInfo.pStages = shaderStages;
        pipelineInfo.pVertexInputState = &vertexInputInfo;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDepthStencilState = &depthStencil;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = pipelineLayout;
        pipelineInfo.renderPass = renderPass;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &graphicsPipeline) != VK_SUCCESS) {
            throw std::runtime_error("failed to create graphics pipeline!");
        }

        vkDestroyShaderModule(device, fragShaderModule, nullptr);
        vkDestroyShaderModule(device, vertShaderModule, nullptr);
    }

    void createFramebuffers() {
        swapChainFramebuffers.resize(swapChainImageViews.size());

        for (size_t i = 0; i < swapChainImageViews.size(); i++) {
            std::array<VkImageView, 2> attachments = {
                swapChainImageViews[i],
                depthImageView // 새로 생성한 깊이 이미지 뷰
            };

            VkFramebufferCreateInfo framebufferInfo{};
            framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            framebufferInfo.renderPass = renderPass;
            framebufferInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
            framebufferInfo.pAttachments = attachments.data();
            framebufferInfo.width = swapChainExtent.width;
            framebufferInfo.height = swapChainExtent.height;
            framebufferInfo.layers = 1;

            if (vkCreateFramebuffer(device, &framebufferInfo, nullptr, &swapChainFramebuffers[i]) != VK_SUCCESS) {
                throw std::runtime_error("failed to create framebuffer!");
            }
        }
    }

    void createCommandPool() {
        QueueFamilyIndices queueFamilyIndices = findQueueFamilies(physicalDevice);

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamilyIndices.graphicsFamily.value();

        if (vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool) != VK_SUCCESS) {
            throw std::runtime_error("failed to create graphics command pool!");
        }
    }

    void createDepthResources() {
        VkFormat depthFormat = findDepthFormat();

        // 1. 깊이 이미지 생성 (크기는 스왑체인 해상도와 동일하게)
        createImage(swapChainExtent.width, swapChainExtent.height, depthFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            depthImage, depthImageMemory);

        // 2. 깊이 이미지 뷰 생성
        depthImageView = createImageView(depthImage, depthFormat, VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    void createImage(uint32_t width, uint32_t height, VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage, VkMemoryPropertyFlags properties, VkImage& image, VkDeviceMemory& imageMemory) {
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent.width = width;
        imageInfo.extent.height = height;
        imageInfo.extent.depth = 1;
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.format = format;
        imageInfo.tiling = tiling;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imageInfo.usage = usage;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (vkCreateImage(device, &imageInfo, nullptr, &image) != VK_SUCCESS) {
            throw std::runtime_error("failed to create image!");
        }

        VkMemoryRequirements memRequirements;
        vkGetImageMemoryRequirements(device, image, &memRequirements);

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties); // 기존 버퍼 생성 시 만든 함수 재사용

        if (vkAllocateMemory(device, &allocInfo, nullptr, &imageMemory) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate image memory!");
        }

        vkBindImageMemory(device, image, imageMemory, 0);
    }

    VkImageView createImageView(VkImage image, VkFormat format, VkImageAspectFlags aspectFlags) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange.aspectMask = aspectFlags;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;

        VkImageView imageView;
        if (vkCreateImageView(device, &viewInfo, nullptr, &imageView) != VK_SUCCESS) {
            throw std::runtime_error("failed to create texture image view!");
        }

        return imageView;
    }

    void createShaderStorageBuffer() {
		VkDeviceSize PARTICLE_COUNT = nodes.size();
        std::vector<ClothNode> clothNodes(PARTICLE_COUNT);

        VkDeviceSize bufferSize = sizeof(ClothNode) * clothNodes.size();

        // 1. 파티클(Nodes) 초기 데이터 업로드
        VkBuffer stagingBuffer;
        VkDeviceMemory stagingBufferMemory;
        createBuffer(
            bufferSize,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            stagingBuffer,
            stagingBufferMemory
        );

        void* data;
        vkMapMemory(device, stagingBufferMemory, 0, bufferSize, 0, &data);
        memcpy(data, nodes.data(), (size_t)bufferSize);
        vkUnmapMemory(device, stagingBufferMemory);

        shaderStorageBuffers.resize(MAX_FRAMES_IN_FLIGHT);
        shaderStorageBuffersMemory.resize(MAX_FRAMES_IN_FLIGHT);

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            createBuffer(
                bufferSize,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                shaderStorageBuffers[i],
                shaderStorageBuffersMemory[i]
            );
            copyBuffer(stagingBuffer, shaderStorageBuffers[i], bufferSize);
        }
        vkDestroyBuffer(device, stagingBuffer, nullptr);
        vkFreeMemory(device, stagingBufferMemory, nullptr);

        // 2. CG 연산용 중간 버퍼들 (GPU 전용)
        uint32_t particleCount = static_cast<uint32_t>(nodes.size());
        VkDeviceSize vectorBufferSize = sizeof(glm::vec4) * particleCount;

        const uint32_t WORKGROUP_SIZE = 64;
        uint32_t groupCountX = (particleCount + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        VkDeviceSize partialSumsBufferSize = sizeof(float) * groupCountX;

        VkDeviceSize scalarBufferSize = sizeof(CGResult);

        createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, forceBuffer, forceBufferMemory);
        createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vectorBBuffer, vectorBBufferMemory);
        createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, deltaVBuffer, deltaVBufferMemory);
        createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, residualBuffer, residualBufferMemory);
        createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, searchDirBuffer, searchDirBufferMemory);
        createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vectorQBuffer, vectorQBufferMemory);
        createBuffer(partialSumsBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, partialSumsBuffer, partialSumsBufferMemory);
        createBuffer(scalarBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, CGResultBuffer, CGResultBufferMemory);
		createBuffer(vectorBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, dfv_dfcBuffer, dfv_dfcBufferMemory);

        // 3. Triangle Element 업로드
        VkDeviceSize triBufferSize = sizeof(TriangleElement) * triColoring.reorderedElements.size();
        VkBuffer triStagingBuffer;
        VkDeviceMemory triStagingBufferMemory;
        createBuffer(triBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, triStagingBuffer, triStagingBufferMemory);

        void* triData;
        vkMapMemory(device, triStagingBufferMemory, 0, triBufferSize, 0, &triData);
        memcpy(triData, triColoring.reorderedElements.data(), (size_t)triBufferSize);
        vkUnmapMemory(device, triStagingBufferMemory);

        createBuffer(triBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, triangleElementBuffer, triangleElementBufferMemory);
        copyBuffer(triStagingBuffer, triangleElementBuffer, triBufferSize);

        vkDestroyBuffer(device, triStagingBuffer, nullptr);
        vkFreeMemory(device, triStagingBufferMemory, nullptr);

        // 4. Bend Element 업로드
        VkDeviceSize bendBufferSize = sizeof(DihedralBendElement) * bendColoring.reorderedElements.size();
        VkBuffer bendStagingBuffer;
        VkDeviceMemory bendStagingBufferMemory;
        createBuffer(bendBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, bendStagingBuffer, bendStagingBufferMemory);

        void* bendData;
        vkMapMemory(device, bendStagingBufferMemory, 0, bendBufferSize, 0, &bendData);
        memcpy(bendData, bendColoring.reorderedElements.data(), (size_t)bendBufferSize);
        vkUnmapMemory(device, bendStagingBufferMemory);

        createBuffer(bendBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bendElementBuffer, bendElementBufferMemory);
        copyBuffer(bendStagingBuffer, bendElementBuffer, bendBufferSize);

        vkDestroyBuffer(device, bendStagingBuffer, nullptr);
        vkFreeMemory(device, bendStagingBufferMemory, nullptr);

        // 5. BCRS 메타데이터 및 값 버퍼 업로드/생성
        // 5-1. BCRS Row Pointer Buffer (Staging -> Device Local)
        VkDeviceSize rowPtrBufferSize = sizeof(uint32_t) * bcrs.row_ptr.size();
        VkBuffer rowPtrStagingBuffer;
        VkDeviceMemory rowPtrStagingBufferMemory;
        createBuffer(rowPtrBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, rowPtrStagingBuffer, rowPtrStagingBufferMemory);

        void* rowPtrData;
        vkMapMemory(device, rowPtrStagingBufferMemory, 0, rowPtrBufferSize, 0, &rowPtrData);
        memcpy(rowPtrData, bcrs.row_ptr.data(), (size_t)rowPtrBufferSize);
        vkUnmapMemory(device, rowPtrStagingBufferMemory);

        createBuffer(rowPtrBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bcrsRowPtrBuffer, bcrsRowPtrBufferMemory);
        copyBuffer(rowPtrStagingBuffer, bcrsRowPtrBuffer, rowPtrBufferSize);

        vkDestroyBuffer(device, rowPtrStagingBuffer, nullptr);
        vkFreeMemory(device, rowPtrStagingBufferMemory, nullptr);

        // 5-2. BCRS Column Index Buffer (Staging -> Device Local)
        VkDeviceSize colIdxBufferSize = sizeof(uint32_t) * bcrs.col_idx.size();
        VkBuffer colIdxStagingBuffer;
        VkDeviceMemory colIdxStagingBufferMemory;
        createBuffer(colIdxBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, colIdxStagingBuffer, colIdxStagingBufferMemory);

        void* colIdxData;
        vkMapMemory(device, colIdxStagingBufferMemory, 0, colIdxBufferSize, 0, &colIdxData);
        memcpy(colIdxData, bcrs.col_idx.data(), (size_t)colIdxBufferSize);
        vkUnmapMemory(device, colIdxStagingBufferMemory);

        createBuffer(colIdxBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bcrsColIdxBuffer, bcrsColIdxBufferMemory);
        copyBuffer(colIdxStagingBuffer, bcrsColIdxBuffer, colIdxBufferSize);

        vkDestroyBuffer(device, colIdxStagingBuffer, nullptr);
        vkFreeMemory(device, colIdxStagingBufferMemory, nullptr);

        // 5-3. BCRS Value Buffer (GPU Only)
        // Compute Shader에서 매 프레임 값을 Assembly 하므로 Staging 불필요
        VkDeviceSize valBufferSize = sizeof(BCRSBlock) * bcrs.col_idx.size();
        createBuffer(valBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bcrsValBuffer, bcrsValBufferMemory);

		// 6. Constraint Buffer 생성
		// 6-1. Constraint Data Buffer 생성
        std::vector<ConstraintData> initialConstraints(particleCount);
        for (auto& c : initialConstraints) {
            c.ndof = 3;             // 완전 자유 상태로 초기화
            c.p = glm::vec4(0.0f);
            c.q = glm::vec4(0.0f);
            c.z = glm::vec4(0.0f);
            c.y = glm::vec4(0.0f);
        }
        VkDeviceSize constraintBufferSize = sizeof(ConstraintData) * particleCount;

        // Staging Buffer를 통한 안전한 초기화
        VkBuffer constraintStagingBuffer;
        VkDeviceMemory constraintStagingMemory;
        createBuffer(constraintBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, constraintStagingBuffer, constraintStagingMemory);

        void* cData;
        vkMapMemory(device, constraintStagingMemory, 0, constraintBufferSize, 0, &cData);
        memcpy(cData, initialConstraints.data(), (size_t)constraintBufferSize);
        vkUnmapMemory(device, constraintStagingMemory);

        createBuffer(constraintBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, constraintBuffer, constraintBufferMemory);
        copyBuffer(constraintStagingBuffer, constraintBuffer, constraintBufferSize);

        vkDestroyBuffer(device, constraintStagingBuffer, nullptr);
        vkFreeMemory(device, constraintStagingMemory, nullptr);

        // 6-2. BVH Node Buffer (Staging -> Device Local)
        VkDeviceSize bvhBufferSize = sizeof(BVHNode) * collisionObject.bvhNodes.size();
        VkBuffer bvhStagingBuffer;
        VkDeviceMemory bvhStagingBufferMemory;
        createBuffer(bvhBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, bvhStagingBuffer, bvhStagingBufferMemory);

        void* bvhData;
        vkMapMemory(device, bvhStagingBufferMemory, 0, bvhBufferSize, 0, &bvhData);
        memcpy(bvhData, collisionObject.bvhNodes.data(), (size_t)bvhBufferSize);
        vkUnmapMemory(device, bvhStagingBufferMemory);

        createBuffer(bvhBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, BVHBuffer, BVHBufferMemory);
        copyBuffer(bvhStagingBuffer, BVHBuffer, bvhBufferSize);

        vkDestroyBuffer(device, bvhStagingBuffer, nullptr);
        vkFreeMemory(device, bvhStagingBufferMemory, nullptr);

        // 6-3. Solid Triangle Buffer (Staging -> Device Local, 컴퓨트 셰이더 전용)
        VkDeviceSize solidTriBufferSize = sizeof(SolidTriangle) * collisionObject.triangles.size();
        VkBuffer solidTriStagingBuffer;
        VkDeviceMemory solidTriStagingBufferMemory;
        createBuffer(solidTriBufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, solidTriStagingBuffer, solidTriStagingBufferMemory);

        void* solidTriData;
        vkMapMemory(device, solidTriStagingBufferMemory, 0, solidTriBufferSize, 0, &solidTriData);
        memcpy(solidTriData, collisionObject.triangles.data(), (size_t)solidTriBufferSize);
        vkUnmapMemory(device, solidTriStagingBufferMemory);

        createBuffer(solidTriBufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, solidTriangleBuffer, solidTriangleBufferMemory);
        copyBuffer(solidTriStagingBuffer, solidTriangleBuffer, solidTriBufferSize);

        vkDestroyBuffer(device, solidTriStagingBuffer, nullptr);
        vkFreeMemory(device, solidTriStagingBufferMemory, nullptr);

		// 6-4. Constraint Force Buffer 생성
        VkDeviceSize forceBufferSize = sizeof(glm::vec4) * particleCount;
        createBuffer(forceBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, constraintForceBuffer, constraintForceBufferMemory);

        // 6-5. Friction Damping Buffer 생성
        VkDeviceSize frictionBufferSize = sizeof(float) * particleCount;
        createBuffer(frictionBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, frictionDampingBuffer, frictionDampingBufferMemory);

        // 7. Preconditioner Buffer 생성
        VkDeviceSize preconditionerBufferSize = sizeof(BCRSBlock) * particleCount;
        createBuffer(preconditionerBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, diagInvBuffer, diagInvBufferMemory);

		// 8. Vector S Buffer 생성
		VkDeviceSize vectorSBufferSize = sizeof(glm::vec4) * particleCount;
		createBuffer(vectorSBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vectorSBuffer, vectorSBufferMemory);
    }

    void createSolidBuffer() {
        std::vector<ClothNode> solidVerts = collisionObject.getRenderVertices();
        solidVertexCount = static_cast<uint32_t>(solidVerts.size());
        VkDeviceSize bufferSize = sizeof(ClothNode) * solidVerts.size();

        // CPU에서 접근 가능한 임시(Staging) 버퍼 생성
        VkBuffer stagingBuffer;
        VkDeviceMemory stagingBufferMemory;
        createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stagingBuffer, stagingBufferMemory);

        void* data;
        vkMapMemory(device, stagingBufferMemory, 0, bufferSize, 0, &data);
        memcpy(data, solidVerts.data(), (size_t)bufferSize);
        vkUnmapMemory(device, stagingBufferMemory);

        // GPU 전용 버퍼 생성 및 데이터 복사
        createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, solidVertexBuffer, solidVertexBufferMemory);
        copyBuffer(stagingBuffer, solidVertexBuffer, bufferSize);

        vkDestroyBuffer(device, stagingBuffer, nullptr);
        vkFreeMemory(device, stagingBufferMemory, nullptr);
    }

    void createIndexBuffer() {
        VkDeviceSize bufferSize = sizeof(indices[0]) * indices.size();

        VkBuffer stagingBuffer;
        VkDeviceMemory stagingBufferMemory;
        createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, stagingBuffer, stagingBufferMemory);
        
        void* data;
        vkMapMemory(device, stagingBufferMemory, 0, bufferSize, 0, &data);
        memcpy(data, indices.data(), (size_t)bufferSize);
        vkUnmapMemory(device, stagingBufferMemory);
        
        createBuffer(bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, indexBuffer, indexBufferMemory);
        
        copyBuffer(stagingBuffer, indexBuffer, bufferSize);
        
        vkDestroyBuffer(device, stagingBuffer, nullptr);
        vkFreeMemory(device, stagingBufferMemory, nullptr);
	}

    void createUniformBuffers() {
        VkDeviceSize bufferSize = sizeof(UniformBufferObject);

        uniformBuffers.resize(MAX_FRAMES_IN_FLIGHT);
        uniformBuffersMemory.resize(MAX_FRAMES_IN_FLIGHT);
        uniformBuffersMapped.resize(MAX_FRAMES_IN_FLIGHT);

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            createBuffer(bufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, uniformBuffers[i], uniformBuffersMemory[i]);

            vkMapMemory(device, uniformBuffersMemory[i], 0, bufferSize, 0, &uniformBuffersMapped[i]);
        }
    }

    void createDescriptorPool() {
        std::array<VkDescriptorPoolSize, 2> poolSizes{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSizes[0].descriptorCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT);

        poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSizes[1].descriptorCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT) * 25;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        poolInfo.pPoolSizes = poolSizes.data();

        poolInfo.maxSets = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT) * 2;

        if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
            throw std::runtime_error("failed to create descriptor pool!");
        }
    }

    void createDescriptorSets() {
        std::vector<VkDescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, descriptorSetLayout);
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPool;
        allocInfo.descriptorSetCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT);
        allocInfo.pSetLayouts = layouts.data();

        descriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
        if (vkAllocateDescriptorSets(device, &allocInfo, descriptorSets.data()) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate descriptor sets!");
        }

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            VkDescriptorBufferInfo bufferInfo{};
            bufferInfo.buffer = uniformBuffers[i];
            bufferInfo.offset = 0;
            bufferInfo.range = sizeof(UniformBufferObject);

            VkWriteDescriptorSet descriptorWrite{};
            descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptorWrite.dstSet = descriptorSets[i];
            descriptorWrite.dstBinding = 0;
            descriptorWrite.dstArrayElement = 0;
            descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            descriptorWrite.descriptorCount = 1;
            descriptorWrite.pBufferInfo = &bufferInfo;

            vkUpdateDescriptorSets(device, 1, &descriptorWrite, 0, nullptr);
        }
    }
    void createComputeDescriptorSetLayout() {
        // 0: In State, 1: Out State, 2: Force, 3: VectorB, 4: DeltaV, 
        // 5: Residual, 6: SearchDir, 7: VectorQ, 8: PartialSums, 9: FinalDelta
        // 10: IndexBuffer (Topology)
		// 11: TriangleElementBuffer, 12: DihedralBendElementBuffer, 13: DFVBuffer
		// 14: BCRS Row Pointer, 15: BCRS Column Index, 16: BCRS Value Buffer
		// 17: Constraint Data, 18: BVH Node, 19: Solid Triangle, 20: Constraint Force
		// 21: Friction Damping Buffer
		// 22: Preconditioner Buffer, 23: Vector S Buffer
        std::array<VkDescriptorSetLayoutBinding, 24> layoutBindings{};
        for (int i = 0; i < 24; i++) {
            layoutBindings[i].binding = i;
            layoutBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            layoutBindings[i].descriptorCount = 1;
            layoutBindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            layoutBindings[i].pImmutableSamplers = nullptr;
        }

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = static_cast<uint32_t>(layoutBindings.size());
        layoutInfo.pBindings = layoutBindings.data();

        if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &computeDescriptorSetLayout) != VK_SUCCESS) {
            throw std::runtime_error("failed to create compute descriptor set layout!");
        }
    }

    void createComputeDescriptorSets() {
        std::vector<VkDescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, computeDescriptorSetLayout);
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPool;
        allocInfo.descriptorSetCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT);
        allocInfo.pSetLayouts = layouts.data();

        computeDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
        if (vkAllocateDescriptorSets(device, &allocInfo, computeDescriptorSets.data()) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate compute descriptor sets!");
        }

        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            // --- 1. Ping-Pong Buffer ---
            VkDescriptorBufferInfo inStateInfo{};
            //inStateInfo.buffer = shaderStorageBuffers[(i + 1) % MAX_FRAMES_IN_FLIGHT]; // Previous frame buffer (Read)
            inStateInfo.buffer = shaderStorageBuffers[i]; // i + 1 이 아닌 i 로 변경
            inStateInfo.offset = 0;
            inStateInfo.range = VK_WHOLE_SIZE;

            VkDescriptorBufferInfo outStateInfo{};
            outStateInfo.buffer = shaderStorageBuffers[i];                             // Current frame buffer (Write)
            outStateInfo.offset = 0;
            outStateInfo.range = VK_WHOLE_SIZE;

            // --- 2. Single Buffer ---
            VkDescriptorBufferInfo forceInfo{ forceBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo vectorBInfo{ vectorBBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo deltaVInfo{ deltaVBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo residualInfo{ residualBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo searchDirInfo{ searchDirBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo vectorQInfo{ vectorQBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo partialSumsInfo{ partialSumsBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo CGResultInfo{ CGResultBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo indexInfo{ indexBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo triangleElementInfo{ triangleElementBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo bendElementInfo{ bendElementBuffer,0,VK_WHOLE_SIZE };
			VkDescriptorBufferInfo dfvInfo{ dfv_dfcBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo bcrsRowPtrInfo{ bcrsRowPtrBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo bcrsColIdxInfo{ bcrsColIdxBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo bcrsValInfo{ bcrsValBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo constraintInfo{ constraintBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo bvhInfo{ BVHBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo solidTriangleInfo{ solidTriangleBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo constraintForceInfo{ constraintForceBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo frictionDampingInfo{ frictionDampingBuffer, 0, VK_WHOLE_SIZE };
            VkDescriptorBufferInfo diagInvInfo{ diagInvBuffer, 0, VK_WHOLE_SIZE };
			VkDescriptorBufferInfo vectorSInfo{ vectorSBuffer, 0, VK_WHOLE_SIZE };

            // --- 3. WriteDescriptorSet ---
            std::array<VkWriteDescriptorSet, 24> descriptorWrites{};

            auto addWrite = [&](uint32_t binding, VkDescriptorBufferInfo* bufferInfo) {
                descriptorWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                descriptorWrites[binding].dstSet = computeDescriptorSets[i];
                descriptorWrites[binding].dstBinding = binding;
                descriptorWrites[binding].dstArrayElement = 0;
                descriptorWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                descriptorWrites[binding].descriptorCount = 1;
                descriptorWrites[binding].pBufferInfo = bufferInfo;
                };

            addWrite(0, &inStateInfo);
            addWrite(1, &outStateInfo);
            addWrite(2, &forceInfo);
            addWrite(3, &vectorBInfo);
            addWrite(4, &deltaVInfo);
            addWrite(5, &residualInfo);
            addWrite(6, &searchDirInfo);
            addWrite(7, &vectorQInfo);
            addWrite(8, &partialSumsInfo);
            addWrite(9, &CGResultInfo);
			addWrite(10, &indexInfo);
			addWrite(11, &triangleElementInfo);
			addWrite(12, &bendElementInfo);
            addWrite(13, &dfvInfo);
            addWrite(14, &bcrsRowPtrInfo);
            addWrite(15, &bcrsColIdxInfo);
            addWrite(16, &bcrsValInfo);
            addWrite(17, &constraintInfo);
            addWrite(18, &bvhInfo);
            addWrite(19, &solidTriangleInfo);
            addWrite(20, &constraintForceInfo);
			addWrite(21, &frictionDampingInfo);
			addWrite(22, &diagInvInfo);
			addWrite(23, &vectorSInfo);
            vkUpdateDescriptorSets(device, static_cast<uint32_t>(descriptorWrites.size()), descriptorWrites.data(), 0, nullptr);
        }
    }
    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& bufferMemory) {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
            throw std::runtime_error("failed to create buffer!");
        }

        VkMemoryRequirements memRequirements;
        vkGetBufferMemoryRequirements(device, buffer, &memRequirements);

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);

        if (vkAllocateMemory(device, &allocInfo, nullptr, &bufferMemory) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate buffer memory!");
        }

        vkBindBufferMemory(device, buffer, bufferMemory, 0);
    }

    void copyBuffer(VkBuffer srcBuffer, VkBuffer dstBuffer, VkDeviceSize size) {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandPool = commandPool;
        allocInfo.commandBufferCount = 1;

        VkCommandBuffer commandBuffer;
        vkAllocateCommandBuffers(device, &allocInfo, &commandBuffer);

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        vkBeginCommandBuffer(commandBuffer, &beginInfo);

        VkBufferCopy copyRegion{};
        copyRegion.size = size;
        vkCmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, 1, &copyRegion);

        vkEndCommandBuffer(commandBuffer);

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;

        vkQueueSubmit(graphicsQueue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(graphicsQueue);

        vkFreeCommandBuffers(device, commandPool, 1, &commandBuffer);
    }

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);

        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }

        throw std::runtime_error("failed to find suitable memory type!");
    }

    void createCommandBuffers() {
        commandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = (uint32_t)commandBuffers.size();

        if (vkAllocateCommandBuffers(device, &allocInfo, commandBuffers.data()) != VK_SUCCESS) {
            throw std::runtime_error("failed to allocate command buffers!");
        }
    }

    void recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex) {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

        if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
            throw std::runtime_error("failed to begin recording command buffer!");
        }

        auto addComputeBarrier = [&]() {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            };
        auto addTransferToComputeBarrier = [&](VkBuffer buffer) {
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = buffer;
            barrier.offset = 0;
            barrier.size = VK_WHOLE_SIZE;

            vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,        // 출발: Transfer 단계
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,  // 도착: Compute 단계
                0, 0, nullptr, 1, &barrier, 0, nullptr
            );
            };

        // ---------------------------------------------------------
        // [추가됨] 0. 서브 스텝 시작 전, 이전 프레임의 물리 상태를 현재 프레임 버퍼로 복사
        // ---------------------------------------------------------
        VkBufferCopy stateCopyRegion{};
        stateCopyRegion.size = sizeof(ClothNode) * nodes.size();
        vkCmdCopyBuffer(
            commandBuffer,
            shaderStorageBuffers[(currentFrame + 1) % MAX_FRAMES_IN_FLIGHT],
            shaderStorageBuffers[currentFrame],
            1, &stateCopyRegion
        );


        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipelineLayout,
            0, 1, &computeDescriptorSets[currentFrame], 0, nullptr);
		
        const int SUB_STEPS = 4;        // 1프레임을 4번으로 쪼개어 연산
        const float FRAME_DT = 0.02f;   // 기존의 프레임당 시간
        static float time = 0.0f;       // 누적 시간 관리
        
        MeshPushConstants pc{};
        pc.dt = FRAME_DT / (float)SUB_STEPS;
        const uint32_t WORKGROUP_SIZE = 64;
        uint32_t particleCount = static_cast<uint32_t>(nodes.size());
        uint32_t groupCountX = (particleCount + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        uint32_t triangleCount = static_cast<uint32_t>(indices.size() / 3);
        uint32_t triangleGroupCountX = (triangleCount + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;

        for (int step = 0; step < SUB_STEPS; ++step) {
            pc.u_Time = time + pc.dt * (step + 1);
            pc.totalElements = particleCount;
            vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);

            auto dispatchColorGroups = [&](const std::vector<ColorGroup>& groups, VkPipeline pipeline) {
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                for (const auto& group : groups) {
                    pc.groupOffset = group.offset;
                    pc.groupCount = group.count;
                    vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);

                    uint32_t groupDispatchX = (group.count + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
                    vkCmdDispatch(commandBuffer, groupDispatchX, 1, 1);
                    addComputeBarrier();
                }
                };

            // ==========================================
            // 1. 초기 힘 계산 (Calculate f0)
            // ==========================================
            vkCmdFillBuffer(commandBuffer, forceBuffer, 0, VK_WHOLE_SIZE, 0);

            addTransferToComputeBarrier(forceBuffer);

            dispatchColorGroups(triColoring.groups, computeStretchShearForcePipeline);
            dispatchColorGroups(bendColoring.groups, computeBendForcePipeline);


            // ==========================================
            // ComputeCollision.comp
            // ==========================================
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeCollisionPipeline);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            // ==========================================
            // 2. Vector B 계산 (Calculate b)
            // ==========================================
            vkCmdFillBuffer(commandBuffer, dfv_dfcBuffer, 0, VK_WHOLE_SIZE, 0);
            addTransferToComputeBarrier(dfv_dfcBuffer);

            // Jacobian * v0 누적
            dispatchColorGroups(triColoring.groups, computeVectorB_StretchShearPipeline);
            dispatchColorGroups(bendColoring.groups, computeVectorB_BendPipeline);

            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeVectorB_NodesPipeline);
            pc.totalElements = particleCount;
            vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            // ==========================================
            // 3. BCRS 행렬 어셈블리 (Assemble BCRS Matrix)
            // ==========================================
            vkCmdFillBuffer(commandBuffer, bcrsValBuffer, 0, VK_WHOLE_SIZE, 0);
            addTransferToComputeBarrier(bcrsValBuffer);

            dispatchColorGroups(triColoring.groups, computeMatrixAssembly_StretchShearPipeline);
            dispatchColorGroups(bendColoring.groups, computeMatrixAssembly_BendPipeline);


            // ==========================================
			// 신규. Preconditioner 계산 (Compute Preconditioner)
            // ==========================================
			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeDiagInvPipeline);
			vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
			vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            // ==========================================
            // 4. CG 초기화 (Init CG)
            // ==========================================
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeInitCGPipeline);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            // [신규] 초기 s_0 계산
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeVectorSPipeline);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeDotProductRSPipeline);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            // 부분합 Reduction을 위해 totalElements를 groupCountX로 일시 변경
            pc.totalElements = groupCountX;
            pc.targetIndex = 0; // r_dot_r_ild
            vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeFinalReductPipeline);
            vkCmdDispatch(commandBuffer, 1, 1, 1);
            addComputeBarrier();

            // ==========================================
            // 5. CG Solver 루프
            // ==========================================
            int cgIterations = 64;
            for (int i = 0; i < cgIterations; i++) {
                // 5.1. q = A * c
                pc.totalElements = particleCount;
                vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeMatrixVectorBCRSPipeline);

                // 파티클 개수만큼 단일 Dispatch
                vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
                addComputeBarrier();

                // 5.2. c_dot_q 계산 -> cg.c_dot_q 에 저장
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeDotProductCQPipeline);
                vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
                addComputeBarrier();

                pc.totalElements = groupCountX;
                pc.targetIndex = 1; // c_dot_q
                vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeFinalReductPipeline);
                vkCmdDispatch(commandBuffer, 1, 1, 1);
                addComputeBarrier();

                // 5.3. Alpha 계산 (단일 쓰레드: cg.alpha = r_dot_r_old / c_dot_q)
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeAlphaPipeline);
                vkCmdDispatch(commandBuffer, 1, 1, 1);
                addComputeBarrier();

                // 5.4. dv 와 r 업데이트
                pc.totalElements = particleCount;
                vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, updateXandRPipeline);
                vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
                addComputeBarrier();

                // 신규. Vector S 계산
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeVectorSPipeline);
                vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
                addComputeBarrier();

                // 5.5. r_dot_r_new 계산
                //vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeDotProductRRPipeline);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeDotProductRSPipeline);
                vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
                addComputeBarrier();

                pc.totalElements = groupCountX;
                pc.targetIndex = 2; // r_dot_r_new
                vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeFinalReductPipeline);
                vkCmdDispatch(commandBuffer, 1, 1, 1);
                addComputeBarrier();

                // 5.6. Beta 계산 (단일 쓰레드: cg.beta = r_dot_r_new / r_dot_r_old; r_dot_r_old = r_dot_r_new)
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeBetaPipeline);
                vkCmdDispatch(commandBuffer, 1, 1, 1);
                addComputeBarrier();

                // 5.7. Update c
                pc.totalElements = particleCount;
                vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, updateCPipeline);
                vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
                addComputeBarrier();
            }


            // ==========================================
            // 5.8. Constraint Force 계산
            // ==========================================
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeConstraintForcePipeline);
            pc.totalElements = particleCount;
            vkCmdPushConstants(commandBuffer, computePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MeshPushConstants), &pc);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();

            // ==========================================
            // Constraint State Update (제약 유지/해제/마찰 결정)
            // ==========================================
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computeConstraintUpdatePipeline);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);
            addComputeBarrier();


            // ==========================================
            // 6. Integration (최종 위치 업데이트)
            // ==========================================
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, integratePipeline);
            vkCmdDispatch(commandBuffer, groupCountX, 1, 1);

            // ---------------------------------------------------------
            // [추가됨] 다음 서브 스텝을 위한 동기화 베리어
            // ---------------------------------------------------------
            if (step < SUB_STEPS - 1) {
                VkBufferMemoryBarrier subStepBarrier{};
                subStepBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                subStepBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                subStepBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                subStepBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                subStepBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                subStepBarrier.buffer = shaderStorageBuffers[currentFrame];
                subStepBarrier.offset = 0;
                subStepBarrier.size = VK_WHOLE_SIZE;

                vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 1, &subStepBarrier, 0, nullptr
                );
            }
        }
		time += FRAME_DT;

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;       // Compute에서 씀
        barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT; // Vertex에서 읽음
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = shaderStorageBuffers[currentFrame];      // 우리가 만든 SSBO
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,  // 출발지: Compute 단계
            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,    // 목적지: Vertex 입력 단계
            0, 0, nullptr, 1, &barrier, 0, nullptr
        );

        VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass;
        renderPassInfo.framebuffer = swapChainFramebuffers[imageIndex];
        renderPassInfo.renderArea.offset = { 0, 0 };
        renderPassInfo.renderArea.extent = swapChainExtent;

        std::array<VkClearValue, 2> clearValues{};
        clearValues[0].color = { {0.0f, 0.0f, 0.0f, 1.0f} };
        clearValues[1].depthStencil = { 1.0f, 0 }; // 깊이를 1.0(가장 먼 값)으로 초기화
        renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
        renderPassInfo.pClearValues = clearValues.data();

        vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);


        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = (float)swapChainExtent.width;
        viewport.height = (float)swapChainExtent.height;
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = { 0, 0 };
        scissor.extent = swapChainExtent;
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        VkBuffer SSBuffers[] = { shaderStorageBuffers[currentFrame] };
        VkDeviceSize offsets[] = { 0 };
        vkCmdBindVertexBuffers(commandBuffer, 0, 1, SSBuffers, offsets);
        //VkBuffer vertexBuffers[] = { vertexBuffer };
        //VkDeviceSize offsets[] = { 0 };
        vkCmdBindIndexBuffer(commandBuffer, indexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, 1, &descriptorSets[currentFrame], 0, nullptr);
        vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
        
        // ==========================================
        // 새로 추가: 원기둥(Solid) 렌더링
        // ==========================================
        VkBuffer solidBuffers[] = { solidVertexBuffer };
        vkCmdBindVertexBuffers(commandBuffer, 0, 1, solidBuffers, offsets);
        // 다면체는 Flattened 구조이므로 인덱스 버퍼 없이 vkCmdDraw를 직접 호출합니다.
        vkCmdDraw(commandBuffer, solidVertexCount, 1, 0, 0);
        
        
        vkCmdEndRenderPass(commandBuffer);
        if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
            throw std::runtime_error("failed to record command buffer!");
        }
    }

    void createSyncObjects() {
		uint32_t imageCount = static_cast<uint32_t>(swapChainImages.size());

        imageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
        renderFinishedSemaphores.resize(imageCount);
        inFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        // Acquire용 세마포어와 Fence 생성
        for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            vkCreateSemaphore(device, &semaphoreInfo, nullptr, &imageAvailableSemaphores[i]);
            vkCreateFence(device, &fenceInfo, nullptr, &inFlightFences[i]);
        }

        // RenderFinished용 세마포어 생성 (이미지당 1개)
        for (size_t i = 0; i < imageCount; i++) {
            vkCreateSemaphore(device, &semaphoreInfo, nullptr, &renderFinishedSemaphores[i]);
        }
    }

    void updateUniformBuffer(uint32_t currentImage) {
        static auto startTime = std::chrono::high_resolution_clock::now();

        auto currentTime = std::chrono::high_resolution_clock::now();
        float time = std::chrono::duration<float, std::chrono::seconds::period>(currentTime - startTime).count();

        UniformBufferObject ubo{};
		ubo.model = glm::mat4(1.0f);
        ubo.view = glm::lookAt(glm::vec3(1.0f, 0.5f, 2.5f), glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        ubo.proj = glm::perspective(glm::radians(45.0f), swapChainExtent.width / (float)swapChainExtent.height, 0.1f, 10.0f);
        ubo.proj[1][1] *= -1;

        memcpy(uniformBuffersMapped[currentImage], &ubo, sizeof(ubo));
    }

    void drawFrame() {
        vkWaitForFences(device, 1, &inFlightFences[currentFrame], VK_TRUE, UINT64_MAX);

        uint32_t imageIndex;
        VkResult result = vkAcquireNextImageKHR(device, swapChain, UINT64_MAX, imageAvailableSemaphores[currentFrame], VK_NULL_HANDLE, &imageIndex);

        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            recreateSwapChain();
            return;
        }
        else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            throw std::runtime_error("failed to acquire swap chain image!");
        }

        updateUniformBuffer(currentFrame);

        vkResetFences(device, 1, &inFlightFences[currentFrame]);

        vkResetCommandBuffer(commandBuffers[currentFrame], /*VkCommandBufferResetFlagBits*/ 0);
        recordCommandBuffer(commandBuffers[currentFrame], imageIndex);

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;

        VkSemaphore waitSemaphores[] = { imageAvailableSemaphores[currentFrame] };
        VkPipelineStageFlags waitStages[] = { VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT };
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = waitSemaphores;
        submitInfo.pWaitDstStageMask = waitStages;

        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffers[currentFrame];

        VkSemaphore signalSemaphores[] = { renderFinishedSemaphores[imageIndex] };
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = signalSemaphores;

        if (vkQueueSubmit(graphicsQueue, 1, &submitInfo, inFlightFences[currentFrame]) != VK_SUCCESS) {
            throw std::runtime_error("failed to submit draw command buffer!");
        }

        VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;

        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = signalSemaphores;

        VkSwapchainKHR swapChains[] = { swapChain };
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = swapChains;

        presentInfo.pImageIndices = &imageIndex;

        result = vkQueuePresentKHR(presentQueue, &presentInfo);

        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || framebufferResized) {
            framebufferResized = false;
            recreateSwapChain();
        }
        else if (result != VK_SUCCESS) {
            throw std::runtime_error("failed to present swap chain image!");
        }

        currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    VkShaderModule createShaderModule(const std::vector<char>& code) {
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = code.size();
        createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkShaderModule shaderModule;
        if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
            throw std::runtime_error("failed to create shader module!");
        }

        return shaderModule;
    }

    VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& availableFormats) {
        for (const auto& availableFormat : availableFormats) {
            if (availableFormat.format == VK_FORMAT_B8G8R8A8_SRGB && availableFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                return availableFormat;
            }
        }

        return availableFormats[0];
    }

    VkPresentModeKHR chooseSwapPresentMode(const std::vector<VkPresentModeKHR>& availablePresentModes) {
        for (const auto& availablePresentMode : availablePresentModes) {
            if (availablePresentMode == VK_PRESENT_MODE_MAILBOX_KHR) {
                return availablePresentMode;
            }
        }

        return VK_PRESENT_MODE_FIFO_KHR;
    }

    VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }
        else {
            int width, height;
            glfwGetFramebufferSize(window, &width, &height);

            VkExtent2D actualExtent = {
                static_cast<uint32_t>(width),
                static_cast<uint32_t>(height)
            };

            actualExtent.width = std::clamp(actualExtent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
            actualExtent.height = std::clamp(actualExtent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);

            return actualExtent;
        }
    }

    SwapChainSupportDetails querySwapChainSupport(VkPhysicalDevice device) {
        SwapChainSupportDetails details;

        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &details.capabilities);

        uint32_t formatCount;
        vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, nullptr);

        if (formatCount != 0) {
            details.formats.resize(formatCount);
            vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &formatCount, details.formats.data());
        }

        uint32_t presentModeCount;
        vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, nullptr);

        if (presentModeCount != 0) {
            details.presentModes.resize(presentModeCount);
            vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &presentModeCount, details.presentModes.data());
        }

        return details;
    }

    bool isDeviceSuitable(VkPhysicalDevice device) {
        QueueFamilyIndices indices = findQueueFamilies(device);

        bool extensionsSupported = checkDeviceExtensionSupport(device);

        bool swapChainAdequate = false;
        if (extensionsSupported) {
            SwapChainSupportDetails swapChainSupport = querySwapChainSupport(device);
            swapChainAdequate = !swapChainSupport.formats.empty() && !swapChainSupport.presentModes.empty();
        }

        return indices.isComplete() && extensionsSupported && swapChainAdequate;
    }

    bool checkDeviceExtensionSupport(VkPhysicalDevice device) {
        uint32_t extensionCount;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);

        std::vector<VkExtensionProperties> availableExtensions(extensionCount);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, availableExtensions.data());

        std::set<std::string> requiredExtensions(deviceExtensions.begin(), deviceExtensions.end());

        for (const auto& extension : availableExtensions) {
            requiredExtensions.erase(extension.extensionName);
        }

        return requiredExtensions.empty();
    }

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device) {
        QueueFamilyIndices indices;

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);

        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

        int i = 0;
        for (const auto& queueFamily : queueFamilies) {
            if (queueFamily.queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                indices.graphicsFamily = i;
            }

            VkBool32 presentSupport = false;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface, &presentSupport);

            if (presentSupport) {
                indices.presentFamily = i;
            }

            if (indices.isComplete()) {
                break;
            }

            i++;
        }

        return indices;
    }

    std::vector<const char*> getRequiredExtensions() {
        uint32_t glfwExtensionCount = 0;
        const char** glfwExtensions;
        glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);

        std::vector<const char*> extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);

        if (enableValidationLayers) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }

        return extensions;
    }

    bool checkValidationLayerSupport() {
        uint32_t layerCount;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

        std::vector<VkLayerProperties> availableLayers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

        for (const char* layerName : validationLayers) {
            bool layerFound = false;

            for (const auto& layerProperties : availableLayers) {
                if (strcmp(layerName, layerProperties.layerName) == 0) {
                    layerFound = true;
                    break;
                }
            }

            if (!layerFound) {
                return false;
            }
        }

        return true;
    }

    static std::vector<char> readFile(const std::string& filename) {
        std::ifstream file(filename, std::ios::ate | std::ios::binary);

        if (!file.is_open()) {
            throw std::runtime_error("failed to open file!");
        }

        size_t fileSize = (size_t)file.tellg();
        std::vector<char> buffer(fileSize);

        file.seekg(0);
        file.read(buffer.data(), fileSize);

        file.close();

        return buffer;
    }

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity, VkDebugUtilsMessageTypeFlagsEXT messageType, const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData, void* pUserData) {
        std::cerr << "validation layer: " << pCallbackData->pMessage << std::endl;

        return VK_FALSE;
    }

    VkFormat findSupportedFormat(const std::vector<VkFormat>& candidates, VkImageTiling tiling, VkFormatFeatureFlags features) {
        for (VkFormat format : candidates) {
            VkFormatProperties props;
            vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &props);

            if (tiling == VK_IMAGE_TILING_LINEAR && (props.linearTilingFeatures & features) == features) {
                return format;
            }
            else if (tiling == VK_IMAGE_TILING_OPTIMAL && (props.optimalTilingFeatures & features) == features) {
                return format;
            }
        }
        throw std::runtime_error("failed to find supported format!");
    }

    VkFormat findDepthFormat() {
        return findSupportedFormat(
            { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT },
            VK_IMAGE_TILING_OPTIMAL,
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
        );
    }
};

int main() {
    HelloTriangleApplication app;

    try {
        app.run();
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
