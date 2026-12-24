// NavMesh: tiled bakes, rebuilding tiles from new geometry, and dynamic
// obstacles. Every tile keeps its voxelized ground, so an obstacle change only
// repeats the steps from there to polygons.

#include "nav_mesh_internal.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace brogameagent {

using namespace nav_detail;

namespace {

int floorDivide(int a, int b) {
    const int q = a / b;
    return a % b < 0 ? q - 1 : q;
}

struct TileRange {
    int x0 = 0, z0 = 0, x1 = -1, z1 = -1;  // inclusive
    bool empty() const { return x0 > x1 || z0 > z1; }
};

/// Tiles holding any of the cells, clipped to the mesh.
TileRange tilesOfCells(const navmesh::NavData& data, int minX, int minZ, int maxX, int maxZ) {
    TileRange r;
    r.x0 = std::max(floorDivide(minX, data.tileCells), 0);
    r.z0 = std::max(floorDivide(minZ, data.tileCells), 0);
    r.x1 = std::min(floorDivide(maxX, data.tileCells), data.tilesX - 1);
    r.z1 = std::min(floorDivide(maxZ, data.tileCells), data.tilesZ - 1);
    return r;
}

TileRange tilesOfObstacle(const navmesh::NavData& data, const navmesh::ObstacleShape& s) {
    return tilesOfCells(data, s.cellMinX, s.cellMinZ, s.cellMaxX, s.cellMaxZ);
}

/// Cells looked at around a tile: enough for erosion, and for the ground just
/// across the tile's edge to be complete.
int borderCells(const navmesh::BuildParams& params) { return params.walkableRadius + 3; }

navmesh::TileWindow windowOf(const navmesh::NavData& data, int tx, int tz) {
    navmesh::TileWindow w;
    w.border = borderCells(data.params);
    w.x0 = tx * data.tileCells - w.border;
    w.z0 = tz * data.tileCells - w.border;
    w.width = w.depth = data.tileCells + 2 * w.border;
    return w;
}

int toCell(double v) {
    return static_cast<int>(std::floor(std::min(std::max(-1.0e9, v), 1.0e9)));
}

/// For each tile of the range, row by row, the triangles over its window.
std::vector<std::vector<uint32_t>> trianglesByTile(
    const navmesh::NavData& data, const std::vector<navmesh::CellTriangle>& triangles,
    const TileRange& range) {
    const int columns = range.x1 - range.x0 + 1;
    const int border = borderCells(data.params) + 1;
    std::vector<std::vector<uint32_t>> lists(
        static_cast<size_t>(columns) * static_cast<size_t>(range.z1 - range.z0 + 1));
    for (uint32_t t = 0; t < triangles.size(); ++t) {
        const navmesh::CellTriangle& tri = triangles[t];
        const TileRange r = tilesOfCells(data, toCell(tri.minX) - border, toCell(tri.minZ) - border,
                                         toCell(tri.maxX) + border, toCell(tri.maxZ) + border);
        for (int z = std::max(r.z0, range.z0); z <= std::min(r.z1, range.z1); ++z)
            for (int x = std::max(r.x0, range.x0); x <= std::min(r.x1, range.x1); ++x)
                lists[static_cast<size_t>(z - range.z0) * static_cast<size_t>(columns) +
                      static_cast<size_t>(x - range.x0)].push_back(t);
    }
    return lists;
}

const char* const kUnsupported = "addObstacle: mesh was not baked with dynamicObstacles";

bool finite(bromath::Vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

// ─── Bake ───────────────────────────────────────────────────────────────────

bool NavMesh::Impl::bakeTiled(const float* vertices, size_t vertexCount,
                              const uint32_t* indices, size_t indexCount,
                              const NavMeshBakeConfig& config) {
    if (!(config.tileSize > 0)) {
        error = "bake: tileSize must be positive";
        return false;
    }
    auto mesh = std::make_unique<navmesh::NavData>();
    mesh->params = makeBuildParams(config);
    // Small islands (crate tops) stay: a tile cannot tell how far one goes on.
    mesh->params.minRegionCells = 0;
    if (!vertexBounds(vertices, vertexCount, mesh->bmin, mesh->bmax)) {
        error = "bake: vertex coordinates must be finite";
        return false;
    }
    mesh->params.origin = mesh->bmin;

    const double tileCells = std::floor(static_cast<double>(config.tileSize) / config.cellSize + 0.5);
    mesh->tileCells = static_cast<int>(std::min(std::max(tileCells, 16.0), 255.0));
    const int64_t width = cellsAcross(mesh->bmin.x, mesh->bmax.x, config.cellSize);
    const int64_t depth = cellsAcross(mesh->bmin.z, mesh->bmax.z, config.cellSize);
    if (width * depth > kMaxGridCells) {
        error = "bake: the geometry spans " + std::to_string(width) + " x " +
                std::to_string(depth) + " cells, too many for one bake (raise cellSize)";
        return false;
    }
    mesh->tilesX = static_cast<int>((width + mesh->tileCells - 1) / mesh->tileCells);
    mesh->tilesZ = static_cast<int>((depth + mesh->tileCells - 1) / mesh->tileCells);

    const std::vector<navmesh::CellTriangle> triangles =
        navmesh::prepareTriangles(vertices, indices, indexCount, mesh->params);
    TileRange all;
    all.x1 = mesh->tilesX - 1;
    all.z1 = mesh->tilesZ - 1;
    const std::vector<std::vector<uint32_t>> lists = trianglesByTile(*mesh, triangles, all);

    std::vector<navmesh::SpanGrid> spans;
    spans.reserve(lists.size());
    mesh->tiles.reserve(lists.size());
    size_t polys = 0;
    for (int tz = 0; tz < mesh->tilesZ; ++tz) {
        for (int tx = 0; tx < mesh->tilesX; ++tx) {
            const navmesh::TileWindow window = windowOf(*mesh, tx, tz);
            spans.push_back(
                navmesh::buildSpanGrid(triangles, lists[spans.size()], window, mesh->params));
            mesh->tiles.push_back(navmesh::buildTile(spans.back(), window, mesh->params));
            polys += mesh->tiles.back().polys.size();
        }
    }
    if (polys == 0) {
        error = "bake: no walkable polygons (soup too small for the agent, or all "
                "triangles steeper than agentMaxSlopeDeg / wound clockwise)";
        return false;
    }
    for (uint32_t t = 0; t < mesh->tiles.size(); ++t) navmesh::linkTile(*mesh, t);
    navmesh::renumber(*mesh);

    install(std::move(mesh));
    tiled = true;
    tileSpans = std::move(spans);
    tileDirty.assign(tileSpans.size(), 0);
    maxObstacles = static_cast<size_t>(std::min(std::max(config.maxObstacles, 1), 0xffff));
    return true;
}

float NavMesh::tileWorldSize() const {
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tiled) return 0.0f;
    return static_cast<float>(im.data->tileCells) * im.data->params.cellSize;
}

void NavMesh::Impl::rebuildTile(uint32_t tile) {
    const int tx = static_cast<int>(tile % static_cast<uint32_t>(data->tilesX));
    const int tz = static_cast<int>(tile / static_cast<uint32_t>(data->tilesX));
    const navmesh::TileWindow window = windowOf(*data, tx, tz);
    navmesh::SpanGrid ground = tileSpans[tile];
    for (const Obstacle& o : obstacles) {
        if (!o.active) continue;
        const TileRange r = tilesOfObstacle(*data, o.shape);
        if (tx >= r.x0 && tx <= r.x1 && tz >= r.z0 && tz <= r.z1)
            navmesh::carveObstacle(ground, window, o.shape);
    }
    data->tiles[tile] = navmesh::buildTile(std::move(ground), window, data->params);
    navmesh::relinkAround(*data, tile);
    navmesh::renumber(*data);
}

int NavMesh::rebuildTilesInBounds(const float bmin[3], const float bmax[3],
                                  const float* vertices, size_t vertexCount,
                                  const uint32_t* indices, size_t indexCount) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tiled) {
        im.error = "rebuildBounds: mesh was not baked with dynamicObstacles: true";
        return -1;
    }
    if (!bmin || !bmax) {
        im.error = "rebuildBounds: bmin and bmax are required";
        return -1;
    }
    if (indexCount % 3 != 0) {
        im.error = "rebuildBounds: indexCount must be a multiple of 3";
        return -1;
    }

    navmesh::NavData& data = *im.data;
    std::vector<navmesh::CellTriangle> triangles;
    if (vertices && vertexCount > 0 && indices && indexCount > 0) {
        for (size_t i = 0; i < indexCount; ++i) {
            if (indices[i] >= vertexCount) {
                im.error = "rebuildBounds: index out of range";
                return -1;
            }
        }
        bromath::Vec3 lo, hi;
        if (!vertexBounds(vertices, vertexCount, lo, hi)) {
            im.error = "rebuildBounds: vertex coordinates must be finite";
            return -1;
        }
        triangles = navmesh::prepareTriangles(vertices, indices, indexCount, data.params);
    }

    const double cs = data.params.cellSize;
    const int border = borderCells(data.params);
    const bromath::Vec3 origin = data.params.origin;
    const TileRange range = tilesOfCells(
        data, toCell((static_cast<double>(std::min(bmin[0], bmax[0])) - origin.x) / cs - border),
        toCell((static_cast<double>(std::min(bmin[2], bmax[2])) - origin.z) / cs - border),
        toCell((static_cast<double>(std::max(bmin[0], bmax[0])) - origin.x) / cs + border),
        toCell((static_cast<double>(std::max(bmin[2], bmax[2])) - origin.z) / cs + border));
    if (range.empty()) return 0;

    const std::vector<std::vector<uint32_t>> lists = trianglesByTile(data, triangles, range);
    int rebuilt = 0;
    for (int tz = range.z0; tz <= range.z1; ++tz) {
        for (int tx = range.x0; tx <= range.x1; ++tx) {
            const uint32_t tile = static_cast<uint32_t>(tz) * static_cast<uint32_t>(data.tilesX) +
                                  static_cast<uint32_t>(tx);
            im.tileSpans[tile] =
                navmesh::buildSpanGrid(triangles, lists[static_cast<size_t>(rebuilt)],
                                       windowOf(data, tx, tz), data.params);
            im.rebuildTile(tile);
            ++rebuilt;
        }
    }

    im.error.clear();
    im.generation.fetch_add(1, std::memory_order_relaxed);
    return rebuilt;
}

// ─── Dynamic obstacles ──────────────────────────────────────────────────────

void NavMesh::Impl::markTiles(const navmesh::ObstacleShape& shape) {
    const TileRange r = tilesOfObstacle(*data, shape);
    for (int tz = r.z0; tz <= r.z1; ++tz) {
        for (int tx = r.x0; tx <= r.x1; ++tx) {
            const uint32_t tile = static_cast<uint32_t>(tz) * static_cast<uint32_t>(data->tilesX) +
                                  static_cast<uint32_t>(tx);
            if (tileDirty[tile]) continue;
            tileDirty[tile] = 1;
            dirtyTiles.push_back(tile);
        }
    }
    obstaclesDirty.store(true, std::memory_order_relaxed);
}

NavMesh::ObstacleId NavMesh::Impl::addObstacle(const navmesh::ObstacleShape& shape) {
    size_t slot = 0;
    while (slot < obstacles.size() && obstacles[slot].active) ++slot;
    if (slot >= maxObstacles) {
        error = "addObstacle: out of obstacle slots (raise NavMeshBakeConfig::maxObstacles)";
        return 0;
    }
    if (slot == obstacles.size()) obstacles.emplace_back();
    Obstacle& o = obstacles[slot];
    o.shape = shape;
    o.active = true;
    ++activeObstacles;
    markTiles(shape);
    return (static_cast<uint32_t>(o.salt) << 16) | static_cast<uint32_t>(slot + 1);
}

bool NavMesh::supportsObstacles() const { return impl_->tiled; }

NavMesh::ObstacleId NavMesh::addObstacle(bromath::Vec3 pos, float radius, float height) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tiled) { im.error = kUnsupported; return 0; }
    if (!finite(pos) || !std::isfinite(radius) || !std::isfinite(height)) {
        im.error = "addObstacle: position and size must be finite";
        return 0;
    }
    return im.addObstacle(navmesh::makeCylinder(im.data->params, pos, radius, height));
}

NavMesh::ObstacleId NavMesh::addBoxObstacle(bromath::Vec3 bmin, bromath::Vec3 bmax) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tiled) { im.error = kUnsupported; return 0; }
    if (!finite(bmin) || !finite(bmax)) {
        im.error = "addObstacle: position and size must be finite";
        return 0;
    }
    return im.addObstacle(navmesh::makeBox(im.data->params, bmin, bmax));
}

NavMesh::ObstacleId NavMesh::addBoxObstacle(bromath::Vec3 center, bromath::Vec3 halfExtents,
                                            float yawRadians) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tiled) { im.error = kUnsupported; return 0; }
    if (!finite(center) || !finite(halfExtents) || !std::isfinite(yawRadians)) {
        im.error = "addObstacle: position and size must be finite";
        return 0;
    }
    return im.addObstacle(
        navmesh::makeOrientedBox(im.data->params, center, halfExtents, yawRadians));
}

bool NavMesh::removeObstacle(ObstacleId id) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    const size_t slot = static_cast<size_t>(id & 0xffffu);
    if (!im.tiled || slot == 0 || slot > im.obstacles.size()) return false;
    Impl::Obstacle& o = im.obstacles[slot - 1];
    if (!o.active || o.salt != static_cast<uint16_t>(id >> 16)) return false;
    o.active = false;
    ++o.salt;
    --im.activeObstacles;
    im.markTiles(o.shape);
    return true;
}

bool NavMesh::update(float /*dt*/) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tiled) return true;
    if (!im.dirtyTiles.empty()) {
        const uint32_t tile = im.dirtyTiles.front();
        im.dirtyTiles.pop_front();
        im.tileDirty[tile] = 0;
        im.rebuildTile(tile);
    }
    if (!im.dirtyTiles.empty()) return false;
    if (im.obstaclesDirty.exchange(false, std::memory_order_relaxed))
        im.generation.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool NavMesh::obstaclesPending() const {
    return impl_->obstaclesDirty.load(std::memory_order_relaxed);
}

int NavMesh::obstacleCount() const {
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    return im.activeObstacles;
}

} // namespace brogameagent
