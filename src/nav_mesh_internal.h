#pragma once
// Internal shared Recast/Detour declarations for nav_mesh.cpp and nav_mesh_tiled.cpp.

#include <brogameagent/nav_mesh.h>

#include <Recast.h>
#include <DetourAlloc.h>
#include <DetourCommon.h>
#include <DetourNavMesh.h>
#include <DetourNavMeshBuilder.h>
#include <DetourNavMeshQuery.h>
#include <DetourStatus.h>
#include <DetourTileCache.h>
#include <DetourTileCacheBuilder.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace brogameagent {

namespace nav_detail {

// Recast build context that collects log messages so a failed bake can be
// diagnosed from NavMesh::lastError() instead of vanishing into the void.
class LogContext : public rcContext {
public:
    LogContext() : rcContext(/*state=*/true) {}
    std::string messages;

protected:
    void doLog(rcLogCategory category, const char* msg, int len) override {
        (void)len;
        if (!messages.empty()) messages += "; ";
        switch (category) {
            case RC_LOG_WARNING: messages += "warning: "; break;
            case RC_LOG_ERROR:   messages += "error: ";   break;
            default: break;
        }
        messages += msg;
    }
};

inline constexpr unsigned short kPolyFlagWalk = 0x01;
inline constexpr int kMaxPathPolys = 256;
inline constexpr int kMaxStraightPoints = 256;
inline constexpr int kQueryNodePoolSize = 2048;
inline constexpr int kExpectedLayersPerTile = 4;

struct StoreCompressor final : public dtTileCacheCompressor {
    int maxCompressedSize(const int bufferSize) override { return bufferSize; }
    dtStatus compress(const unsigned char* buffer, const int bufferSize,
                      unsigned char* compressed, const int maxSize,
                      int* compressedSize) override {
        if (maxSize < bufferSize) return DT_FAILURE | DT_BUFFER_TOO_SMALL;
        std::memcpy(compressed, buffer, static_cast<size_t>(bufferSize));
        *compressedSize = bufferSize;
        return DT_SUCCESS;
    }
    dtStatus decompress(const unsigned char* compressed, const int compressedSize,
                        unsigned char* buffer, const int maxBufferSize,
                        int* bufferSize) override {
        if (maxBufferSize < compressedSize) return DT_FAILURE | DT_BUFFER_TOO_SMALL;
        std::memcpy(buffer, compressed, static_cast<size_t>(compressedSize));
        *bufferSize = compressedSize;
        return DT_SUCCESS;
    }
};

struct WalkableMeshProcess final : public dtTileCacheMeshProcess {
    void process(struct dtNavMeshCreateParams* params,
                 unsigned char* polyAreas, unsigned short* polyFlags) override {
        for (int i = 0; i < params->polyCount; i++) {
            polyFlags[i] =
                (polyAreas[i] == DT_TILECACHE_NULL_AREA) ? 0 : kPolyFlagWalk;
        }
    }
};

struct TileLayerData {
    unsigned char* data = nullptr;
    int size = 0;
};

rcConfig makeRcConfig(const NavMeshBakeConfig& config);

bool rasterizeTileLayers(rcContext* ctx,
                         const float* verts, int nverts,
                         const std::vector<int>& tris,
                         const std::vector<float>& triBounds,
                         const rcConfig& baseCfg,
                         dtTileCacheCompressor* comp,
                         int tx, int ty,
                         std::vector<TileLayerData>& out);

} // namespace nav_detail

struct NavMesh::Impl {
    dtNavMesh* mesh = nullptr;
    dtNavMeshQuery* query = nullptr;
    std::vector<uint8_t> blob;
    std::string error;
    mutable std::mutex queryMutex;

    // Dynamic-obstacle / tiled state (dynamicObstacles bakes only).
    dtTileCache* tileCache = nullptr;
    nav_detail::StoreCompressor compressor;
    dtTileCacheAlloc tcAlloc;
    nav_detail::WalkableMeshProcess meshProcess;
    rcConfig tiledCfg{};
    int tiledTw = 0;
    int tiledTh = 0;
    std::vector<uint32_t> liveObstacles;
    std::atomic<bool> obstaclesDirty{false};
    std::atomic<uint32_t> generation{0};

    ~Impl() { reset(); }

    void reset() {
        if (query) { dtFreeNavMeshQuery(query); query = nullptr; }
        if (mesh) { dtFreeNavMesh(mesh); mesh = nullptr; }
        if (tileCache) { dtFreeTileCache(tileCache); tileCache = nullptr; }
        std::memset(&tiledCfg, 0, sizeof(tiledCfg));
        tiledTw = 0;
        tiledTh = 0;
        liveObstacles.clear();
        obstaclesDirty.store(false, std::memory_order_relaxed);
        blob.clear();
    }

    bool initFromData(const uint8_t* data, size_t size);
    bool initQuery();
    bool bakeTiled(const float* vertices, int nverts,
                   const std::vector<int>& tris,
                   const NavMeshBakeConfig& config);
};

} // namespace brogameagent
