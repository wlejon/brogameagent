// NavMesh: static bakes, queries and serialization. Tiled bakes and obstacles
// are in nav_mesh_tiled.cpp, the mesh itself in navmesh/.

#include "nav_mesh_internal.h"

#include "navmesh/serialize.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace brogameagent {

using namespace nav_detail;

namespace nav_detail {

namespace {

/// A length in cells or voxels, rounded with a little tolerance so that 0.6 of
/// 0.2 is 3 and not 4.
int unitsUp(float length, float unit) {
    const double n = std::ceil(static_cast<double>(length) / unit - 1e-4);
    return static_cast<int>(std::min(std::max(0.0, n), 1.0e6));  // 0 for NaN
}

int unitsDown(float length, float unit) {
    const double n = std::floor(static_cast<double>(length) / unit + 1e-4);
    return static_cast<int>(std::min(std::max(0.0, n), 1.0e6));
}

int squaredCells(float side) {
    const double s = std::max(0.0, static_cast<double>(side));
    return static_cast<int>(std::min(s * s, 1.0e9));
}

} // namespace

navmesh::BuildParams makeBuildParams(const NavMeshBakeConfig& config) {
    navmesh::BuildParams p;
    p.cellSize = config.cellSize;
    p.cellHeight = config.cellHeight;
    p.walkableHeight = std::max(1, unitsUp(config.agentHeight, config.cellHeight));
    p.walkableClimb = unitsDown(config.agentMaxClimb, config.cellHeight);
    p.walkableRadius = unitsUp(config.agentRadius, config.cellSize);
    p.maxSlopeDeg = config.agentMaxSlopeDeg;
    p.minRegionCells = squaredCells(config.regionMinSize);
    p.mergeRegionCells = squaredCells(config.regionMergeSize);
    p.maxEdgeCells = unitsDown(config.edgeMaxLen, config.cellSize);
    p.maxEdgeError = config.edgeMaxError;
    p.detailStep = config.detailSampleDist < 0.9f
                       ? 0
                       : std::max(1, static_cast<int>(std::min(config.detailSampleDist, 1.0e6f) + 0.5f));
    p.detailMaxError = config.detailSampleMaxError;
    return p;
}

bool vertexBounds(const float* vertices, size_t vertexCount,
                  bromath::Vec3& bmin, bromath::Vec3& bmax) {
    float lo[3] = {vertices[0], vertices[1], vertices[2]};
    float hi[3] = {vertices[0], vertices[1], vertices[2]};
    for (size_t i = 0; i < vertexCount; ++i) {
        for (size_t k = 0; k < 3; ++k) {
            const float v = vertices[i * 3 + k];
            if (!std::isfinite(v)) return false;
            lo[k] = std::min(lo[k], v);
            hi[k] = std::max(hi[k], v);
        }
    }
    bmin = {lo[0], lo[1], lo[2]};
    bmax = {hi[0], hi[1], hi[2]};
    return true;
}

int64_t cellsAcross(float lo, float hi, float cellSize) {
    const double n = (static_cast<double>(hi) - lo) / cellSize + 0.5;
    if (n >= 1073741824.0) return int64_t{1} << 31;
    return std::max<int64_t>(1, static_cast<int64_t>(n));
}

} // namespace nav_detail

// ─── State ──────────────────────────────────────────────────────────────────

void NavMesh::Impl::clear() {
    data.reset();
    tiled = false;
    tileSpans.clear();
    obstacles.clear();
    maxObstacles = 0;
    activeObstacles = 0;
    dirtyTiles.clear();
    tileDirty.clear();
    obstaclesDirty.store(false, std::memory_order_relaxed);
}

void NavMesh::Impl::install(std::unique_ptr<navmesh::NavData> mesh) {
    clear();
    data = std::move(mesh);
    error.clear();
    generation.fetch_add(1, std::memory_order_relaxed);
}

NavMesh::NavMesh() : impl_(std::make_unique<Impl>()) {}
NavMesh::~NavMesh() = default;
NavMesh::NavMesh(NavMesh&&) noexcept = default;
NavMesh& NavMesh::operator=(NavMesh&&) noexcept = default;

bool NavMesh::valid() const { return impl_->data != nullptr; }
const std::string& NavMesh::lastError() const { return impl_->error; }

// ─── Bake ───────────────────────────────────────────────────────────────────

bool NavMesh::bake(const float* vertices, size_t vertexCount,
                   const uint32_t* indices, size_t indexCount,
                   const NavMeshBakeConfig& config) {
    Impl& im = *impl_;
    im.error.clear();

    if (!vertices || vertexCount < 3) { im.error = "bake: need at least 3 vertices"; return false; }
    if (!indices || indexCount < 3 || indexCount % 3 != 0) {
        im.error = "bake: indexCount must be a positive multiple of 3";
        return false;
    }
    if (!(config.cellSize > 0) || !(config.cellHeight > 0)) {
        im.error = "bake: cellSize and cellHeight must be positive";
        return false;
    }
    for (size_t i = 0; i < indexCount; i++) {
        if (indices[i] >= vertexCount) { im.error = "bake: index out of range"; return false; }
    }

    if (config.dynamicObstacles) {
        if (!config.offMeshLinks.empty()) {
            im.error = "bake: offMeshLinks are not supported together with "
                       "dynamicObstacles (a tile rebuild can take away the ground "
                       "under a link) — bake links into a static mesh instead";
            return false;
        }
        return im.bakeTiled(vertices, vertexCount, indices, indexCount, config);
    }
    return im.bakeStatic(vertices, vertexCount, indices, indexCount, config);
}

bool NavMesh::Impl::bakeStatic(const float* vertices, size_t vertexCount,
                               const uint32_t* indices, size_t indexCount,
                               const NavMeshBakeConfig& config) {
    auto mesh = std::make_unique<navmesh::NavData>();
    mesh->params = makeBuildParams(config);
    if (!vertexBounds(vertices, vertexCount, mesh->bmin, mesh->bmax)) {
        error = "bake: vertex coordinates must be finite";
        return false;
    }
    mesh->params.origin = mesh->bmin;

    const int64_t width = cellsAcross(mesh->bmin.x, mesh->bmax.x, config.cellSize);
    const int64_t depth = cellsAcross(mesh->bmin.z, mesh->bmax.z, config.cellSize);
    if (width * depth > kMaxGridCells) {
        error = "bake: the geometry spans " + std::to_string(width) + " x " +
                std::to_string(depth) + " cells, too many for one bake (raise cellSize)";
        return false;
    }
    navmesh::TileWindow window;
    window.width = static_cast<int>(width);
    window.depth = static_cast<int>(depth);

    {
        const std::vector<navmesh::CellTriangle> triangles =
            navmesh::prepareTriangles(vertices, indices, indexCount, mesh->params);
        std::vector<uint32_t> all(triangles.size());
        for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<uint32_t>(i);
        mesh->tiles.push_back(navmesh::buildTile(
            navmesh::buildSpanGrid(triangles, all, window, mesh->params), window, mesh->params));
    }
    if (mesh->tiles[0].polys.empty()) {
        error = "bake: no walkable polygons (soup too small for the agent, or all "
                "triangles steeper than agentMaxSlopeDeg / wound clockwise)";
        return false;
    }
    navmesh::renumber(*mesh);

    for (const NavMeshOffMeshLink& l : config.offMeshLinks) {
        navmesh::OffMeshLink link;
        link.start = l.start;
        link.end = l.end;
        link.radius = l.radius;
        link.area = l.areaId;
        link.bidirectional = l.bidirectional;
        link.userId = l.userId;
        mesh->links.push_back(link);
    }
    navmesh::attachLinks(*mesh);
    install(std::move(mesh));
    return true;
}

// ─── Queries ────────────────────────────────────────────────────────────────

std::vector<bromath::Vec3> NavMesh::findPath(bromath::Vec3 start, bromath::Vec3 end,
                                             bromath::Vec3 searchExtents) const {
    return findPathEx(start, end, searchExtents).points;
}

NavMeshPath NavMesh::findPathEx(bromath::Vec3 start, bromath::Vec3 end,
                                bromath::Vec3 searchExtents,
                                bool requireFullPath) const {
    NavMeshPath out;
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.data) return out;

    bromath::Vec3 from, to;
    const navmesh::PolyRef startPoly = navmesh::nearestPoly(*im.data, start, searchExtents, from);
    const navmesh::PolyRef endPoly = navmesh::nearestPoly(*im.data, end, searchExtents, to);
    if (!startPoly.valid() || !endPoly.valid()) return out;  // snap failure: empty, !partial

    const navmesh::PathResult path =
        im.query.findPath(*im.data, startPoly, from, endPoly, to, navmesh::AreaCosts{});
    out.partial = path.partial;
    if (out.partial && requireFullPath) return out;  // empty points, partial = true

    out.points.reserve(path.points.size());
    out.flags.reserve(path.points.size());
    for (const navmesh::PathPoint& p : path.points) {
        out.points.push_back(p.pos);
        out.flags.push_back(p.linkStart ? NavMeshPath::kLinkStart : uint8_t{0});
    }
    return out;
}

bool NavMesh::nearestPoint(bromath::Vec3 p, bromath::Vec3& out,
                           bromath::Vec3 searchExtents) const {
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.data) return false;
    bromath::Vec3 nearest;
    if (!navmesh::nearestPoly(*im.data, p, searchExtents, nearest).valid()) return false;
    out = nearest;
    return true;
}

NavMeshRaycastHit NavMesh::raycast(bromath::Vec3 start, bromath::Vec3 end,
                                   bromath::Vec3 searchExtents) const {
    NavMeshRaycastHit result;
    result.t = 0;
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.data) return result;

    bromath::Vec3 from;
    const navmesh::PolyRef poly = navmesh::nearestPoly(*im.data, start, searchExtents, from);
    if (!poly.valid()) return result;

    const navmesh::RayResult ray =
        navmesh::NavQuery::raycast(*im.data, poly, from, end, navmesh::AreaCosts{});
    result.hit = ray.hit;
    result.t = ray.t;
    result.normal = ray.normal;
    result.point = ray.hit ? navmesh::mix(from, end, ray.t) : end;
    return result;
}

bool NavMesh::randomPoint(uint32_t seed, bromath::Vec3& out) const {
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    return im.data && navmesh::NavQuery::randomPoint(*im.data, seed, out);
}

bool NavMesh::worldBounds(float outMin[3], float outMax[3]) const {
    if (!outMin || !outMax) return false;
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.data) return false;
    const bromath::Vec3 &lo = im.data->bmin, &hi = im.data->bmax;
    outMin[0] = lo.x; outMin[1] = lo.y; outMin[2] = lo.z;
    outMax[0] = hi.x; outMax[1] = hi.y; outMax[2] = hi.z;
    return true;
}

uint32_t NavMesh::generation() const {
    return impl_->generation.load(std::memory_order_relaxed);
}

// ─── Serialization ──────────────────────────────────────────────────────────

bool NavMesh::saveTo(std::vector<uint8_t>& out) const {
    if (!valid() || impl_->tiled) return false;
    out = navmesh::serialize(*impl_->data);
    return true;
}

bool NavMesh::loadFrom(const uint8_t* data, size_t size) {
    auto mesh = std::make_unique<navmesh::NavData>();
    if (!navmesh::deserialize(data, size, *mesh, impl_->error)) {
        impl_->clear();
        return false;
    }
    impl_->install(std::move(mesh));
    return true;
}

} // namespace brogameagent
