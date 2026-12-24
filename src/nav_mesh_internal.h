#pragma once
// NavMesh's state, shared by nav_mesh.cpp and nav_mesh_tiled.cpp.

#include <brogameagent/nav_mesh.h>

#include "navmesh/obstacle.h"
#include "navmesh/query.h"
#include "navmesh/tile_builder.h"

#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace brogameagent {

namespace nav_detail {

/// Voxel units for a bake config; `origin` is left at zero.
navmesh::BuildParams makeBuildParams(const NavMeshBakeConfig& config);

/// Bounds of the vertices. False when a coordinate is not finite.
bool vertexBounds(const float* vertices, size_t vertexCount,
                  bromath::Vec3& bmin, bromath::Vec3& bmax);

/// Cells needed to cover a length, at least 1. Beyond 2^30 for absurd ones.
int64_t cellsAcross(float lo, float hi, float cellSize);

inline constexpr int64_t kMaxGridCells = int64_t{1} << 28;

} // namespace nav_detail

struct NavMesh::Impl {
    struct Obstacle {
        navmesh::ObstacleShape shape;
        uint16_t salt = 1;    // changes when the slot is freed, so old handles go stale
        bool active = false;
    };

    std::unique_ptr<navmesh::NavData> data;
    mutable navmesh::NavQuery query;
    std::string error;
    mutable std::mutex queryMutex;
    std::atomic<uint32_t> generation{0};

    // Meshes baked with dynamicObstacles only.
    bool tiled = false;
    std::vector<navmesh::SpanGrid> tileSpans;  // ground without obstacles, per tile
    std::vector<Obstacle> obstacles;           // slots; an id is salt << 16 | slot + 1
    size_t maxObstacles = 0;
    int activeObstacles = 0;
    std::deque<uint32_t> dirtyTiles;           // waiting for update()
    std::vector<uint8_t> tileDirty;            // is it in dirtyTiles?
    std::atomic<bool> obstaclesDirty{false};

    /// Replace the mesh, dropping all obstacle state.
    void install(std::unique_ptr<navmesh::NavData> mesh);
    void clear();

    bool bakeStatic(const float* vertices, size_t vertexCount, const uint32_t* indices,
                    size_t indexCount, const NavMeshBakeConfig& config);
    bool bakeTiled(const float* vertices, size_t vertexCount, const uint32_t* indices,
                   size_t indexCount, const NavMeshBakeConfig& config);

    ObstacleId addObstacle(const navmesh::ObstacleShape& shape);
    /// Queue the tiles under an obstacle for update().
    void markTiles(const navmesh::ObstacleShape& shape);
    /// Rebuild a tile's polygons from its ground and the obstacles on it.
    void rebuildTile(uint32_t tile);
};

} // namespace brogameagent
