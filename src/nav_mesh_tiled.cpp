// Tiled dtTileCache baking, incremental bounds rebuild, dynamic obstacles,
// and serialization for NavMesh.

#include "nav_mesh_internal.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace brogameagent {

namespace nav_detail {

rcConfig makeRcConfig(const NavMeshBakeConfig& config) {
    rcConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.cs = config.cellSize;
    cfg.ch = config.cellHeight;
    cfg.walkableSlopeAngle = config.agentMaxSlopeDeg;
    cfg.walkableHeight = static_cast<int>(std::ceil(config.agentHeight / cfg.ch));
    cfg.walkableClimb = static_cast<int>(std::floor(config.agentMaxClimb / cfg.ch));
    cfg.walkableRadius = static_cast<int>(std::ceil(config.agentRadius / cfg.cs));
    cfg.maxEdgeLen = static_cast<int>(config.edgeMaxLen / cfg.cs);
    cfg.maxSimplificationError = config.edgeMaxError;
    cfg.minRegionArea = static_cast<int>(config.regionMinSize * config.regionMinSize);
    cfg.mergeRegionArea = static_cast<int>(config.regionMergeSize * config.regionMergeSize);
    cfg.maxVertsPerPoly = 6;
    cfg.detailSampleDist = config.detailSampleDist < 0.9f ? 0 : cfg.cs * config.detailSampleDist;
    cfg.detailSampleMaxError = cfg.ch * config.detailSampleMaxError;
    return cfg;
}

bool rasterizeTileLayers(rcContext* ctx,
                         const float* verts, int nverts,
                         const std::vector<int>& tris,
                         const std::vector<float>& triBounds,
                         const rcConfig& baseCfg,
                         dtTileCacheCompressor* comp,
                         int tx, int ty,
                         std::vector<TileLayerData>& out) {
    rcConfig cfg = baseCfg;
    const float tcs = static_cast<float>(baseCfg.tileSize) * baseCfg.cs;
    const float border = static_cast<float>(baseCfg.borderSize) * baseCfg.cs;
    cfg.bmin[0] = baseCfg.bmin[0] + static_cast<float>(tx) * tcs - border;
    cfg.bmin[1] = baseCfg.bmin[1];
    cfg.bmin[2] = baseCfg.bmin[2] + static_cast<float>(ty) * tcs - border;
    cfg.bmax[0] = baseCfg.bmin[0] + static_cast<float>(tx + 1) * tcs + border;
    cfg.bmax[1] = baseCfg.bmax[1];
    cfg.bmax[2] = baseCfg.bmin[2] + static_cast<float>(ty + 1) * tcs + border;

    rcHeightfield* hf = rcAllocHeightfield();
    rcCompactHeightfield* chf = nullptr;
    rcHeightfieldLayerSet* lset = nullptr;
    auto cleanup = [&]() {
        rcFreeHeightfieldLayerSet(lset);
        rcFreeCompactHeightfield(chf);
        rcFreeHeightField(hf);
    };

    if (!hf || !rcCreateHeightfield(ctx, *hf, cfg.width, cfg.height,
                                    cfg.bmin, cfg.bmax, cfg.cs, cfg.ch)) {
        cleanup();
        return false;
    }

    std::vector<int> tileTris;
    const int ntris = static_cast<int>(tris.size() / 3);
    for (int t = 0; t < ntris; t++) {
        const float* b = &triBounds[static_cast<size_t>(t) * 4];
        if (b[2] < cfg.bmin[0] || b[0] > cfg.bmax[0] ||
            b[3] < cfg.bmin[2] || b[1] > cfg.bmax[2]) continue;
        tileTris.push_back(tris[static_cast<size_t>(t) * 3]);
        tileTris.push_back(tris[static_cast<size_t>(t) * 3 + 1]);
        tileTris.push_back(tris[static_cast<size_t>(t) * 3 + 2]);
    }
    if (!tileTris.empty()) {
        const int n = static_cast<int>(tileTris.size() / 3);
        std::vector<unsigned char> areas(static_cast<size_t>(n), 0);
        rcMarkWalkableTriangles(ctx, cfg.walkableSlopeAngle, verts, nverts,
                                tileTris.data(), n, areas.data());
        if (!rcRasterizeTriangles(ctx, verts, nverts, tileTris.data(),
                                  areas.data(), n, *hf, cfg.walkableClimb)) {
            cleanup();
            return false;
        }
    }

    rcFilterLowHangingWalkableObstacles(ctx, cfg.walkableClimb, *hf);
    rcFilterLedgeSpans(ctx, cfg.walkableHeight, cfg.walkableClimb, *hf);
    rcFilterWalkableLowHeightSpans(ctx, cfg.walkableHeight, *hf);

    chf = rcAllocCompactHeightfield();
    if (!chf || !rcBuildCompactHeightfield(ctx, cfg.walkableHeight,
                                           cfg.walkableClimb, *hf, *chf)) {
        cleanup();
        return false;
    }
    if (!rcErodeWalkableArea(ctx, cfg.walkableRadius, *chf)) {
        cleanup();
        return false;
    }

    lset = rcAllocHeightfieldLayerSet();
    if (!lset || !rcBuildHeightfieldLayers(ctx, *chf, cfg.borderSize,
                                           cfg.walkableHeight, *lset)) {
        cleanup();
        return false;
    }

    for (int i = 0; i < lset->nlayers; i++) {
        const rcHeightfieldLayer* layer = &lset->layers[i];
        dtTileCacheLayerHeader header;
        std::memset(&header, 0, sizeof(header));
        header.magic = DT_TILECACHE_MAGIC;
        header.version = DT_TILECACHE_VERSION;
        header.tx = tx;
        header.ty = ty;
        header.tlayer = i;
        dtVcopy(header.bmin, layer->bmin);
        dtVcopy(header.bmax, layer->bmax);
        header.width = static_cast<unsigned char>(layer->width);
        header.height = static_cast<unsigned char>(layer->height);
        header.minx = static_cast<unsigned char>(layer->minx);
        header.maxx = static_cast<unsigned char>(layer->maxx);
        header.miny = static_cast<unsigned char>(layer->miny);
        header.maxy = static_cast<unsigned char>(layer->maxy);
        header.hmin = static_cast<unsigned short>(layer->hmin);
        header.hmax = static_cast<unsigned short>(layer->hmax);

        TileLayerData tile;
        if (dtStatusFailed(dtBuildTileCacheLayer(comp, &header, layer->heights,
                                                 layer->areas, layer->cons,
                                                 &tile.data, &tile.size))) {
            cleanup();
            return false;
        }
        out.push_back(tile);
    }
    cleanup();
    return true;
}

} // namespace nav_detail

namespace {

const char* obstacleAddError(dtStatus st) {
    if (st & DT_BUFFER_TOO_SMALL)
        return "addObstacle: request queue full — pump update() and retry";
    if (st & DT_OUT_OF_MEMORY)
        return "addObstacle: out of obstacle slots (raise NavMeshBakeConfig::maxObstacles)";
    return "addObstacle failed";
}

void buildTriXzBounds(const float* vertices, const std::vector<int>& tris, std::vector<float>& triBounds) {
    const int ntris = static_cast<int>(tris.size() / 3);
    triBounds.resize(static_cast<size_t>(ntris) * 4);
    for (int t = 0; t < ntris; t++) {
        float minX = FLT_MAX, minZ = FLT_MAX, maxX = -FLT_MAX, maxZ = -FLT_MAX;
        for (int k = 0; k < 3; k++) {
            const float* v = &vertices[static_cast<size_t>(tris[static_cast<size_t>(t) * 3 + k]) * 3];
            minX = std::min(minX, v[0]); maxX = std::max(maxX, v[0]);
            minZ = std::min(minZ, v[2]); maxZ = std::max(maxZ, v[2]);
        }
        float* b = &triBounds[static_cast<size_t>(t) * 4];
        b[0] = minX; b[1] = minZ; b[2] = maxX; b[3] = maxZ;
    }
}

} // namespace

bool NavMesh::Impl::bakeTiled(const float* vertices, int nverts,
                              const std::vector<int>& tris,
                              const NavMeshBakeConfig& config) {
    using namespace nav_detail;
    reset();

    if (!(config.tileSize > 0)) {
        error = "bake: tileSize must be positive";
        return false;
    }

    rcConfig cfg = makeRcConfig(config);
    rcCalcBounds(vertices, nverts, cfg.bmin, cfg.bmax);
    int gw = 0, gh = 0;
    rcCalcGridSize(cfg.bmin, cfg.bmax, cfg.cs, &gw, &gh);

    int ts = static_cast<int>(std::lround(config.tileSize / cfg.cs));
    cfg.borderSize = cfg.walkableRadius + 3;
    if (ts < 16) ts = 16;
    if (ts > 255 - 2 * cfg.borderSize) ts = 255 - 2 * cfg.borderSize;
    cfg.tileSize = ts;
    cfg.width = ts + cfg.borderSize * 2;
    cfg.height = ts + cfg.borderSize * 2;

    const int tw = (gw + ts - 1) / ts;
    const int th = (gh + ts - 1) / ts;

    dtTileCacheParams tcp;
    std::memset(&tcp, 0, sizeof(tcp));
    rcVcopy(tcp.orig, cfg.bmin);
    tcp.cs = cfg.cs;
    tcp.ch = cfg.ch;
    tcp.width = ts;
    tcp.height = ts;
    tcp.walkableHeight = config.agentHeight;
    tcp.walkableRadius = config.agentRadius;
    tcp.walkableClimb = config.agentMaxClimb;
    tcp.maxSimplificationError = cfg.maxSimplificationError;
    tcp.maxTiles = tw * th * kExpectedLayersPerTile;
    tcp.maxObstacles = config.maxObstacles < 1 ? 1
                     : config.maxObstacles > 0xffff ? 0xffff
                     : config.maxObstacles;

    tileCache = dtAllocTileCache();
    if (!tileCache ||
        dtStatusFailed(tileCache->init(&tcp, &tcAlloc, &compressor, &meshProcess))) {
        reset();
        error = "bake: tile cache init failed";
        return false;
    }

    dtNavMeshParams nmp;
    std::memset(&nmp, 0, sizeof(nmp));
    rcVcopy(nmp.orig, cfg.bmin);
    nmp.tileWidth = static_cast<float>(ts) * cfg.cs;
    nmp.tileHeight = static_cast<float>(ts) * cfg.cs;
    int tileBits = static_cast<int>(dtIlog2(dtNextPow2(
        static_cast<unsigned int>(tw * th * kExpectedLayersPerTile))));
    if (tileBits > 14) tileBits = 14;
    nmp.maxTiles = 1 << tileBits;
    nmp.maxPolys = 1 << (22 - tileBits);

    mesh = dtAllocNavMesh();
    if (!mesh || dtStatusFailed(mesh->init(&nmp))) {
        reset();
        error = "bake: tiled navmesh init failed";
        return false;
    }

    std::vector<float> triBounds;
    buildTriXzBounds(vertices, tris, triBounds);

    LogContext ctx;
    auto fail = [&](const char* stage) {
        error = std::string("bake: ") + stage;
        if (!ctx.messages.empty()) error += " [" + ctx.messages + "]";
        reset();
        return false;
    };

    for (int ty = 0; ty < th; ty++) {
        for (int tx = 0; tx < tw; tx++) {
            std::vector<TileLayerData> layers;
            if (!rasterizeTileLayers(&ctx, vertices, nverts, tris, triBounds,
                                     cfg, &compressor, tx, ty, layers)) {
                for (const TileLayerData& l : layers) dtFree(l.data);
                return fail("tile layer rasterization failed");
            }
            for (const TileLayerData& l : layers) {
                dtStatus st = tileCache->addTile(l.data, l.size,
                                                 DT_COMPRESSEDTILE_FREE_DATA, nullptr);
                if (dtStatusFailed(st)) {
                    dtFree(l.data);
                    return fail("tile cache addTile failed");
                }
            }
            if (dtStatusFailed(tileCache->buildNavMeshTilesAt(tx, ty, mesh)))
                return fail("tile navmesh build failed");
        }
    }

    int npolys = 0;
    const dtNavMesh* cmesh = mesh;
    for (int i = 0; i < cmesh->getMaxTiles(); i++) {
        const dtMeshTile* t = cmesh->getTile(i);
        if (t && t->header) npolys += t->header->polyCount;
    }
    if (npolys == 0)
        return fail("no walkable polygons (soup too small for the agent, or all "
                    "triangles steeper than agentMaxSlopeDeg / wound clockwise)");

    if (!initQuery()) return false;
    tiledCfg = cfg;
    tiledTw = tw;
    tiledTh = th;
    error.clear();
    generation.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool NavMesh::worldBounds(float outMin[3], float outMax[3]) const {
    if (!outMin || !outMax) return false;
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.mesh) return false;
    if (im.tileCache && im.tiledTw > 0 && im.tiledTh > 0) {
        for (int k = 0; k < 3; ++k) {
            outMin[k] = im.tiledCfg.bmin[k];
            outMax[k] = im.tiledCfg.bmax[k];
        }
        return true;
    }
    const dtNavMesh* cmesh = im.mesh;
    bool any = false;
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (int i = 0; i < cmesh->getMaxTiles(); ++i) {
        const dtMeshTile* t = cmesh->getTile(i);
        if (!t || !t->header) continue;
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], t->header->bmin[k]);
            hi[k] = std::max(hi[k], t->header->bmax[k]);
        }
        any = true;
    }
    if (!any) return false;
    for (int k = 0; k < 3; ++k) { outMin[k] = lo[k]; outMax[k] = hi[k]; }
    return true;
}

float NavMesh::tileWorldSize() const {
    const Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache || im.tiledCfg.tileSize <= 0 || im.tiledCfg.cs <= 0.0f) return 0.0f;
    return static_cast<float>(im.tiledCfg.tileSize) * im.tiledCfg.cs;
}

int NavMesh::rebuildTilesInBounds(const float bmin[3], const float bmax[3],
                                  const float* vertices, size_t vertexCount,
                                  const uint32_t* indices, size_t indexCount) {
    using namespace nav_detail;
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache || !im.mesh || im.tiledTw <= 0 || im.tiledTh <= 0) {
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

    std::vector<int> tris;
    const int nverts = static_cast<int>(vertexCount);
    if (vertices && vertexCount > 0 && indices && indexCount > 0) {
        tris.resize(indexCount);
        for (size_t i = 0; i < indexCount; ++i) {
            if (indices[i] >= vertexCount) {
                im.error = "rebuildBounds: index out of range";
                return -1;
            }
            tris[i] = static_cast<int>(indices[i]);
        }
    }

    const float tcs = static_cast<float>(im.tiledCfg.tileSize) * im.tiledCfg.cs;
    const float border = static_cast<float>(im.tiledCfg.borderSize) * im.tiledCfg.cs;
    const float loX = std::min(bmin[0], bmax[0]) - border;
    const float hiX = std::max(bmin[0], bmax[0]) + border;
    const float loZ = std::min(bmin[2], bmax[2]) - border;
    const float hiZ = std::max(bmin[2], bmax[2]) + border;

    int tx0 = static_cast<int>(std::floor((loX - im.tiledCfg.bmin[0]) / tcs));
    int tx1 = static_cast<int>(std::floor((hiX - im.tiledCfg.bmin[0]) / tcs));
    int ty0 = static_cast<int>(std::floor((loZ - im.tiledCfg.bmin[2]) / tcs));
    int ty1 = static_cast<int>(std::floor((hiZ - im.tiledCfg.bmin[2]) / tcs));
    tx0 = std::max(tx0, 0);
    ty0 = std::max(ty0, 0);
    tx1 = std::min(tx1, im.tiledTw - 1);
    ty1 = std::min(ty1, im.tiledTh - 1);
    if (tx0 > tx1 || ty0 > ty1) {
        return 0;
    }

    std::vector<float> triBounds;
    if (!tris.empty()) buildTriXzBounds(vertices, tris, triBounds);

    LogContext ctx;
    int rebuilt = 0;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            dtCompressedTileRef existing[32];
            const int nExisting = im.tileCache->getTilesAt(tx, ty, existing, 32);
            for (int k = 0; k < nExisting; ++k) {
                unsigned char* oldData = nullptr;
                if (dtStatusSucceed(im.tileCache->removeTile(existing[k], &oldData, nullptr)) && oldData) {
                    dtFree(oldData);
                }
            }
            const dtMeshTile* mtiles[32];
            const int nm = static_cast<const dtNavMesh*>(im.mesh)->getTilesAt(tx, ty, mtiles, 32);
            dtTileRef mrefs[32];
            for (int k = 0; k < nm; ++k) mrefs[k] = im.mesh->getTileRef(mtiles[k]);
            for (int k = 0; k < nm; ++k) {
                im.mesh->removeTile(mrefs[k], nullptr, nullptr);
            }

            if (!tris.empty()) {
                std::vector<TileLayerData> layers;
                if (!rasterizeTileLayers(&ctx, vertices, nverts, tris, triBounds,
                                         im.tiledCfg, &im.compressor, tx, ty, layers)) {
                    for (const TileLayerData& l : layers) dtFree(l.data);
                    im.error = "rebuildBounds: tile layer rasterization failed";
                    if (!ctx.messages.empty()) im.error += " [" + ctx.messages + "]";
                    return -1;
                }
                for (const TileLayerData& l : layers) {
                    dtStatus st = im.tileCache->addTile(l.data, l.size,
                                                        DT_COMPRESSEDTILE_FREE_DATA, nullptr);
                    if (dtStatusFailed(st)) {
                        dtFree(l.data);
                        im.error = "rebuildBounds: tile cache addTile failed";
                        return -1;
                    }
                }
                if (dtStatusFailed(im.tileCache->buildNavMeshTilesAt(tx, ty, im.mesh))) {
                    im.error = "rebuildBounds: tile navmesh build failed";
                    return -1;
                }
            }
            ++rebuilt;
        }
    }

    im.error.clear();
    im.generation.fetch_add(1, std::memory_order_relaxed);
    return rebuilt;
}

// ─── Dynamic obstacles ───────────────────────────────────────────────────────

bool NavMesh::supportsObstacles() const {
    return impl_->tileCache != nullptr;
}

NavMesh::ObstacleId NavMesh::addObstacle(bromath::Vec3 pos, float radius, float height) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache) {
        im.error = "addObstacle: mesh was not baked with dynamicObstacles";
        return 0;
    }
    const float p[3] = {pos.x, pos.y, pos.z};
    dtObstacleRef ref = 0;
    dtStatus st = im.tileCache->addObstacle(p, radius, height, &ref);
    if (dtStatusFailed(st)) { im.error = obstacleAddError(st); return 0; }
    im.liveObstacles.push_back(ref);
    im.obstaclesDirty.store(true, std::memory_order_relaxed);
    return ref;
}

NavMesh::ObstacleId NavMesh::addBoxObstacle(bromath::Vec3 bmin, bromath::Vec3 bmax) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache) {
        im.error = "addObstacle: mesh was not baked with dynamicObstacles";
        return 0;
    }
    const float lo[3] = {bmin.x, bmin.y, bmin.z};
    const float hi[3] = {bmax.x, bmax.y, bmax.z};
    dtObstacleRef ref = 0;
    dtStatus st = im.tileCache->addBoxObstacle(lo, hi, &ref);
    if (dtStatusFailed(st)) { im.error = obstacleAddError(st); return 0; }
    im.liveObstacles.push_back(ref);
    im.obstaclesDirty.store(true, std::memory_order_relaxed);
    return ref;
}

NavMesh::ObstacleId NavMesh::addBoxObstacle(bromath::Vec3 center, bromath::Vec3 halfExtents,
                                            float yawRadians) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache) {
        im.error = "addObstacle: mesh was not baked with dynamicObstacles";
        return 0;
    }
    const float c[3] = {center.x, center.y, center.z};
    const float he[3] = {halfExtents.x, halfExtents.y, halfExtents.z};
    dtObstacleRef ref = 0;
    dtStatus st = im.tileCache->addBoxObstacle(c, he, yawRadians, &ref);
    if (dtStatusFailed(st)) { im.error = obstacleAddError(st); return 0; }
    im.liveObstacles.push_back(ref);
    im.obstaclesDirty.store(true, std::memory_order_relaxed);
    return ref;
}

bool NavMesh::removeObstacle(ObstacleId id) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache || id == 0) return false;
    auto it = std::find(im.liveObstacles.begin(), im.liveObstacles.end(), id);
    if (it == im.liveObstacles.end()) return false;
    dtStatus st = im.tileCache->removeObstacle(id);
    if (dtStatusFailed(st)) {
        im.error = "removeObstacle: request queue full — pump update() and retry";
        return false;
    }
    im.liveObstacles.erase(it);
    im.obstaclesDirty.store(true, std::memory_order_relaxed);
    return true;
}

bool NavMesh::update(float dt) {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    if (!im.tileCache || !im.mesh) return true;
    bool upToDate = false;
    dtStatus st = im.tileCache->update(dt, im.mesh, &upToDate);
    if (dtStatusFailed(st)) {
        im.error = "obstacle update failed";
        return false;
    }
    if (upToDate && im.obstaclesDirty.load(std::memory_order_relaxed)) {
        im.obstaclesDirty.store(false, std::memory_order_relaxed);
        im.generation.fetch_add(1, std::memory_order_relaxed);
    }
    return upToDate;
}

bool NavMesh::obstaclesPending() const {
    return impl_->obstaclesDirty.load(std::memory_order_relaxed);
}

int NavMesh::obstacleCount() const {
    Impl& im = *impl_;
    std::lock_guard<std::mutex> lock(im.queryMutex);
    return static_cast<int>(im.liveObstacles.size());
}

uint32_t NavMesh::generation() const {
    return impl_->generation.load(std::memory_order_relaxed);
}

// ─── Serialization ───────────────────────────────────────────────────────────

bool NavMesh::saveTo(std::vector<uint8_t>& out) const {
    if (!valid() || impl_->tileCache) return false;
    out = impl_->blob;
    return true;
}

bool NavMesh::loadFrom(const uint8_t* data, size_t size) {
    return impl_->initFromData(data, size);
}

} // namespace brogameagent
