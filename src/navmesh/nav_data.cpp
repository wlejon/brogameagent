#include "nav_data.h"

#include <algorithm>
#include <limits>

namespace brogameagent::navmesh {

namespace {

const Vec3& detailVertex(const NavTile& tile, const NavPoly& poly, uint8_t i) {
    return i < poly.vertCount ? tile.verts[poly.vert[i]]
                              : tile.detailVerts[poly.detailVertFirst + i - poly.vertCount];
}

void grow(Vec3& lo, Vec3& hi, const Vec3& p) {
    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
}

constexpr float kFar = std::numeric_limits<float>::max();

struct PolyBounds {
    Vec3 bmin{kFar, kFar, kFar}, bmax{-kFar, -kFar, -kFar};
    int32_t poly = 0;
};

void buildBounds(std::vector<PolyBounds>& items, size_t begin, size_t end,
                 std::vector<BoundsNode>& nodes) {
    const size_t self = nodes.size();
    nodes.emplace_back();
    Vec3 lo{kFar, kFar, kFar}, hi{-kFar, -kFar, -kFar};
    for (size_t i = begin; i < end; ++i) {
        grow(lo, hi, items[i].bmin);
        grow(lo, hi, items[i].bmax);
    }
    nodes[self].bmin = lo;
    nodes[self].bmax = hi;
    if (end - begin == 1) {
        nodes[self].poly = items[begin].poly;
    } else {
        const float sx = hi.x - lo.x, sy = hi.y - lo.y, sz = hi.z - lo.z;
        const int axis = sx >= sz ? (sx >= sy ? 0 : 1) : (sz >= sy ? 2 : 1);
        auto center = [axis](const PolyBounds& b) {
            return axis == 0 ? b.bmin.x + b.bmax.x
                 : axis == 1 ? b.bmin.y + b.bmax.y
                             : b.bmin.z + b.bmax.z;
        };
        std::sort(items.begin() + static_cast<std::ptrdiff_t>(begin),
                  items.begin() + static_cast<std::ptrdiff_t>(end),
                  [&](const PolyBounds& a, const PolyBounds& b) {
                      const float ca = center(a), cb = center(b);
                      return ca != cb ? ca < cb : a.poly < b.poly;
                  });
        const size_t middle = begin + (end - begin) / 2;
        buildBounds(items, begin, middle, nodes);
        buildBounds(items, middle, end, nodes);
    }
    nodes[self].skip = static_cast<uint32_t>(nodes.size());
}

bool overlaps(const BoundsNode& n, const Vec3& lo, const Vec3& hi) {
    return n.bmin.x <= hi.x && n.bmax.x >= lo.x && n.bmin.y <= hi.y && n.bmax.y >= lo.y &&
           n.bmin.z <= hi.z && n.bmax.z >= lo.z;
}

/// Index of the tile next to (tx, tz) on a side, or -1.
int64_t tileBeside(const NavData& data, uint32_t tile, int side) {
    const int tx = static_cast<int>(tile % static_cast<uint32_t>(data.tilesX)) + kDirX[side];
    const int tz = static_cast<int>(tile / static_cast<uint32_t>(data.tilesX)) + kDirZ[side];
    if (tx < 0 || tz < 0 || tx >= data.tilesX || tz >= data.tilesZ) return -1;
    return static_cast<int64_t>(tz) * data.tilesX + tx;
}

/// Coordinate along a tile side.
float along(const Vec3& p, int side) { return (side & 1) ? p.x : p.z; }

int tileCoordinate(double world, double origin, double tileSize, int count) {
    const double t = std::floor((world - origin) / tileSize);
    if (!(t > 0)) return 0;
    return t >= count ? count - 1 : static_cast<int>(t);
}

} // namespace

// ─── Assembly ───────────────────────────────────────────────────────────────

void finishTile(NavTile& tile) {
    std::vector<PolyBounds> items(tile.polys.size());
    for (size_t i = 0; i < tile.polys.size(); ++i) {
        NavPoly& poly = tile.polys[i];
        PolyBounds& b = items[i];
        b.poly = static_cast<int32_t>(i);
        double area2 = 0;
        const Vec3& first = cornerOf(tile, poly, 0);
        for (int k = 0; k < poly.vertCount; ++k) {
            const Vec3& v = cornerOf(tile, poly, k);
            grow(b.bmin, b.bmax, v);
            if (k >= 2) area2 += turnXZ(first, cornerOf(tile, poly, k - 1), v.x, v.z);
        }
        for (uint32_t k = 0; k < poly.detailVertCount; ++k)
            grow(b.bmin, b.bmax, tile.detailVerts[poly.detailVertFirst + k]);
        poly.areaXZ = static_cast<float>(area2 * 0.5);
    }
    tile.bounds.clear();
    if (!items.empty()) {
        tile.bounds.reserve(items.size() * 2);
        buildBounds(items, 0, items.size(), tile.bounds);
    }
}

void linkTile(NavData& data, uint32_t index) {
    NavTile& tile = data.tiles[index];
    tile.links.clear();

    // The neighbours' edges on the shared sides.
    struct Opposite { uint32_t poly; Vec3 lo, hi; };
    std::vector<Opposite> opposite[4];
    int64_t beside[4];
    for (int side = 0; side < 4; ++side) {
        beside[side] = data.tileCells > 0 ? tileBeside(data, index, side) : -1;
        if (beside[side] < 0) continue;
        const NavTile& other = data.tiles[static_cast<size_t>(beside[side])];
        const uint32_t facing = kTileSide | static_cast<uint32_t>((side + 2) & 3);
        for (uint32_t p = 0; p < other.polys.size(); ++p) {
            const NavPoly& poly = other.polys[p];
            for (int e = 0; e < poly.vertCount; ++e) {
                if (poly.neighbor[e] != facing) continue;
                Vec3 a = cornerOf(other, poly, e), b = cornerOf(other, poly, e + 1);
                if (along(a, side) > along(b, side)) std::swap(a, b);
                opposite[side].push_back({p, a, b});
            }
        }
    }

    const float climb = static_cast<float>(data.params.walkableClimb + 1) * data.params.cellHeight;
    const float minOverlap = 0.01f * data.params.cellSize;
    for (NavPoly& poly : tile.polys) {
        poly.linkFirst = static_cast<uint32_t>(tile.links.size());
        for (int e = 0; e < poly.vertCount; ++e) {
            if (!isTileSide(poly.neighbor[e])) continue;
            const int side = static_cast<int>(poly.neighbor[e] & 3u);
            const Vec3 &a = cornerOf(tile, poly, e), &b = cornerOf(tile, poly, e + 1);
            const float ca = along(a, side), cb = along(b, side);
            if (ca == cb) continue;
            for (const Opposite& o : opposite[side]) {
                const float oa = along(o.lo, side), ob = along(o.hi, side);
                const float lo = std::max(std::min(ca, cb), oa);
                const float hi = std::min(std::max(ca, cb), ob);
                if (hi - lo <= minOverlap) continue;
                const float middle = (lo + hi) * 0.5f;
                const float y = mix(a, b, (middle - ca) / (cb - ca)).y;
                const float oy = mix(o.lo, o.hi, (middle - oa) / (ob - oa)).y;
                if (std::fabs(y - oy) > climb) continue;
                TileLink link;
                link.edge = static_cast<uint32_t>(e);
                link.target = {static_cast<uint32_t>(beside[side]), o.poly};
                const float tLo = (lo - ca) / (cb - ca), tHi = (hi - ca) / (cb - ca);
                link.t0 = std::min(tLo, tHi);
                link.t1 = std::max(tLo, tHi);
                tile.links.push_back(link);
            }
        }
        poly.linkCount = static_cast<uint32_t>(tile.links.size()) - poly.linkFirst;
    }
}

void relinkAround(NavData& data, uint32_t tile) {
    linkTile(data, tile);
    for (int side = 0; side < 4; ++side) {
        const int64_t other = tileBeside(data, tile, side);
        if (other >= 0) linkTile(data, static_cast<uint32_t>(other));
    }
}

void renumber(NavData& data) {
    uint32_t next = 0;
    for (NavTile& tile : data.tiles) {
        tile.firstId = next;
        next += static_cast<uint32_t>(tile.polys.size());
    }
    data.polyTotal = next;
}

void attachLinks(NavData& data) {
    const float reachY =
        static_cast<float>(data.params.walkableClimb + 1) * data.params.cellHeight;
    auto attach = [&](Vec3& p, float radius, PolyRef& ref) {
        Vec3 snapped;
        ref = nearestPoly(data, p, {radius, reachY, radius}, snapped);
        if (!ref.valid()) return false;
        const float x = snapped.x - p.x, z = snapped.z - p.z;
        if (x * x + z * z > radius * radius) return false;
        p = snapped;
        return true;
    };
    std::vector<OffMeshLink> kept;
    for (OffMeshLink link : data.links)
        if (attach(link.start, link.radius, link.startPoly) &&
            attach(link.end, link.radius, link.endPoly))
            kept.push_back(link);
    data.links.swap(kept);
    indexLinks(data);
}

void indexLinks(NavData& data) {
    data.linkEntries.clear();
    for (uint32_t i = 0; i < data.links.size(); ++i) {
        const OffMeshLink& link = data.links[i];
        data.linkEntries.push_back({data.idOf(link.startPoly), i * 2});
        if (link.bidirectional) data.linkEntries.push_back({data.idOf(link.endPoly), i * 2 + 1});
    }
    std::sort(data.linkEntries.begin(), data.linkEntries.end(),
              [](const LinkEntry& a, const LinkEntry& b) {
                  return a.polyId != b.polyId ? a.polyId < b.polyId : a.entry < b.entry;
              });
}

// ─── Lookups ────────────────────────────────────────────────────────────────

float heightAt(const NavTile& tile, const NavPoly& poly, double x, double z) {
    double bestInside = -std::numeric_limits<double>::max();
    float best = cornerOf(tile, poly, 0).y;
    for (uint32_t t = 0; t < poly.detailTriCount; ++t) {
        const DetailTri& tri = tile.detailTris[poly.detailTriFirst + t];
        const Vec3& a = detailVertex(tile, poly, tri.v[0]);
        const Vec3& b = detailVertex(tile, poly, tri.v[1]);
        const Vec3& c = detailVertex(tile, poly, tri.v[2]);
        double wa = turnXZ(b, c, x, z), wb = turnXZ(c, a, x, z), wc = turnXZ(a, b, x, z);
        const double sum = wa + wb + wc;
        if (!(sum > 0)) continue;
        const double inside = std::min({wa, wb, wc}) / sum;
        if (inside <= bestInside) continue;
        bestInside = inside;
        // Outside a triangle, stay within the heights of its corners.
        wa = std::max(wa, 0.0);
        wb = std::max(wb, 0.0);
        wc = std::max(wc, 0.0);
        best = static_cast<float>((wa * a.y + wb * b.y + wc * c.y) / (wa + wb + wc));
        if (inside >= 0) break;
    }
    return best;
}

bool closestPoint(const NavTile& tile, const NavPoly& poly, const Vec3& p, Vec3& out) {
    bool inside = true;
    double best = std::numeric_limits<double>::max();
    double bx = p.x, bz = p.z;
    for (int e = 0; e < poly.vertCount; ++e) {
        const Vec3 &a = cornerOf(tile, poly, e), &b = cornerOf(tile, poly, e + 1);
        if (turnXZ(a, b, p.x, p.z) < 0) inside = false;
        const double dx = static_cast<double>(b.x) - a.x, dz = static_cast<double>(b.z) - a.z;
        const double len2 = dx * dx + dz * dz;
        double t = len2 > 0 ? ((p.x - static_cast<double>(a.x)) * dx +
                               (p.z - static_cast<double>(a.z)) * dz) / len2
                            : 0.0;
        t = std::min(std::max(t, 0.0), 1.0);
        const double x = a.x + dx * t, z = a.z + dz * t;
        const double d2 = (x - p.x) * (x - p.x) + (z - p.z) * (z - p.z);
        if (d2 < best) {
            best = d2;
            bx = x;
            bz = z;
        }
    }
    if (inside) {
        bx = p.x;
        bz = p.z;
    }
    out = {static_cast<float>(bx), heightAt(tile, poly, bx, bz), static_cast<float>(bz)};
    return inside;
}

namespace {

/// The point of triangle abc nearest to p.
Vec3 nearestOnTriangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = bromath::vdot(ab, ap), d2 = bromath::vdot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;
    const Vec3 bp = p - b;
    const float d3 = bromath::vdot(ab, bp), d4 = bromath::vdot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
    const Vec3 cp = p - c;
    const float d5 = bromath::vdot(ab, cp), d6 = bromath::vdot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const float sum = va + vb + vc;
    if (!(sum > 0)) return a;
    return a + ab * (vb / sum) + ac * (vc / sum);
}

/// The point of the polygon's surface nearest to p, which is not over it.
Vec3 nearestOnSurface(const NavTile& tile, const NavPoly& poly, const Vec3& p, const Vec3& across) {
    Vec3 best = across;
    float bestDistance = distance3(p, across);
    for (uint32_t t = 0; t < poly.detailTriCount; ++t) {
        const DetailTri& tri = tile.detailTris[poly.detailTriFirst + t];
        const Vec3 q = nearestOnTriangle(p, detailVertex(tile, poly, tri.v[0]),
                                         detailVertex(tile, poly, tri.v[1]),
                                         detailVertex(tile, poly, tri.v[2]));
        const float d = distance3(p, q);
        if (d < bestDistance) {
            bestDistance = d;
            best = q;
        }
    }
    return best;
}

} // namespace

PolyRef nearestPoly(const NavData& data, const Vec3& p, const Vec3& extents, Vec3& out) {
    PolyRef best;
    const Vec3 lo{p.x - extents.x, p.y - extents.y, p.z - extents.z};
    const Vec3 hi{p.x + extents.x, p.y + extents.y, p.z + extents.z};
    if (!(lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z)) return best;

    int x0 = 0, x1 = data.tilesX - 1, z0 = 0, z1 = data.tilesZ - 1;
    if (data.tileCells > 0) {
        const double size = static_cast<double>(data.tileCells) * data.params.cellSize;
        x0 = tileCoordinate(lo.x, data.params.origin.x, size, data.tilesX);
        x1 = tileCoordinate(hi.x, data.params.origin.x, size, data.tilesX);
        z0 = tileCoordinate(lo.z, data.params.origin.z, size, data.tilesZ);
        z1 = tileCoordinate(hi.z, data.params.origin.z, size, data.tilesZ);
    }

    const float climb = static_cast<float>(data.params.walkableClimb) * data.params.cellHeight;
    float bestCost = kFar, bestRise = kFar;
    for (int tz = z0; tz <= z1; ++tz) {
        for (int tx = x0; tx <= x1; ++tx) {
            const uint32_t t = static_cast<uint32_t>(tz) * static_cast<uint32_t>(data.tilesX) +
                               static_cast<uint32_t>(tx);
            const NavTile& tile = data.tiles[t];
            for (uint32_t n = 0; n < tile.bounds.size();) {
                const BoundsNode& node = tile.bounds[n];
                if (!overlaps(node, lo, hi)) {
                    n = node.skip;
                    continue;
                }
                ++n;
                if (node.poly < 0) continue;
                Vec3 q;
                const NavPoly& poly = tile.polys[static_cast<size_t>(node.poly)];
                const bool over = closestPoint(tile, poly, p, q);
                if (!over) q = nearestOnSurface(tile, poly, p, q);
                const float rise = std::fabs(q.y - p.y);
                float cost;
                if (over) {
                    const float beyond = std::max(rise - climb, 0.0f);
                    cost = beyond * beyond;
                } else {
                    const float d = distance3(p, q);
                    cost = d * d;
                }
                if (cost < bestCost || (cost == bestCost && rise < bestRise)) {
                    bestCost = cost;
                    bestRise = rise;
                    best = {t, static_cast<uint32_t>(node.poly)};
                    out = q;
                }
            }
        }
    }
    return best;
}

} // namespace brogameagent::navmesh
