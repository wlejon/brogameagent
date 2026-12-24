// Voxelization of a triangle soup and the filters that leave only the surfaces
// an agent can stand on.

#include "span_grid.h"

#include <algorithm>
#include <cstdlib>

namespace brogameagent::navmesh {

namespace {

constexpr float kHeightSlop = 1e-3f;       // voxels; absorbs rounding on flat ground
constexpr int32_t kHeightLimit = 1 << 28;

int32_t clampVoxel(double v) {
    if (v < -kHeightLimit) return -kHeightLimit;
    if (v > kHeightLimit) return kHeightLimit;
    return static_cast<int32_t>(v);
}

int clampCell(double v) {
    return static_cast<int>(std::min(std::max(v, -1.0e9), 1.0e9));
}

// ─── Solid columns ──────────────────────────────────────────────────────────

struct SolidSpan {
    int32_t lo, hi;    // solid voxels [lo, hi)
    float surface;
    int32_t next;
    uint8_t area;
};

class SolidColumns {
public:
    explicit SolidColumns(size_t cells) : head_(cells, -1) {}

    /// Add solid matter to a column, joining the spans it overlaps or touches.
    /// The top surface keeps the walkable area of either part when the two tops
    /// are within a climb of each other.
    void add(size_t cell, int32_t lo, int32_t hi, float surface, uint8_t area, int climb) {
        int32_t prev = -1;
        int32_t cur = head_[cell];
        while (cur >= 0) {
            const SolidSpan s = pool_[static_cast<size_t>(cur)];
            if (s.lo > hi) break;
            if (s.hi < lo) {
                prev = cur;
                cur = s.next;
                continue;
            }
            if (std::abs(s.hi - hi) <= climb) area = std::max(area, s.area);
            else if (s.hi > hi) area = s.area;
            if (s.hi > hi) surface = s.surface;
            else if (s.hi == hi) surface = std::max(surface, s.surface);
            lo = std::min(lo, s.lo);
            hi = std::max(hi, s.hi);

            setNext(cell, prev, s.next);
            pool_[static_cast<size_t>(cur)].next = free_;
            free_ = cur;
            cur = s.next;
        }
        int32_t id;
        if (free_ >= 0) {
            id = free_;
            free_ = pool_[static_cast<size_t>(id)].next;
            pool_[static_cast<size_t>(id)] = {lo, hi, surface, cur, area};
        } else {
            id = static_cast<int32_t>(pool_.size());
            pool_.push_back({lo, hi, surface, cur, area});
        }
        setNext(cell, prev, id);
    }

    int32_t head(size_t cell) const { return head_[cell]; }
    const SolidSpan& span(int32_t id) const { return pool_[static_cast<size_t>(id)]; }

private:
    void setNext(size_t cell, int32_t prev, int32_t id) {
        if (prev < 0) head_[cell] = id;
        else pool_[static_cast<size_t>(prev)].next = id;
    }

    std::vector<int32_t> head_;
    std::vector<SolidSpan> pool_;
    int32_t free_ = -1;
};

// ─── Rasterization ──────────────────────────────────────────────────────────

struct ClipPoly {
    float v[10][3];
    int count = 0;
};

/// The part of `in` where sign * (coordinate - value) >= 0.
void clipHalf(const ClipPoly& in, ClipPoly& out, int axis, float value, float sign) {
    out.count = 0;
    if (in.count == 0) return;
    int j = in.count - 1;
    float dj = (in.v[j][axis] - value) * sign;
    for (int i = 0; i < in.count; ++i) {
        const float di = (in.v[i][axis] - value) * sign;
        if ((dj >= 0) != (di >= 0)) {
            const float t = dj / (dj - di);
            float* o = out.v[out.count++];
            for (int k = 0; k < 3; ++k) o[k] = in.v[j][k] + (in.v[i][k] - in.v[j][k]) * t;
            o[axis] = value;
        }
        if (di >= 0) {
            float* o = out.v[out.count++];
            for (int k = 0; k < 3; ++k) o[k] = in.v[i][k];
        }
        j = i;
        dj = di;
    }
}

struct CellRange { int lo, hi; };

/// Cells whose interior the extent [lo, hi] reaches. A flat extent on a cell
/// line belongs to the cell behind the face (`towardsPositive` = the face looks
/// along the positive axis), and is kept inside [begin, end).
CellRange cellRange(float lo, float hi, bool towardsPositive, int begin, int end) {
    int a = clampCell(std::floor(static_cast<double>(lo)));
    if (hi > lo) {
        const int b = clampCell(std::ceil(static_cast<double>(hi))) - 1;
        return {std::max(a, begin), std::min(b, end - 1)};
    }
    if (towardsPositive && static_cast<float>(a) == lo) --a;
    if (a == end) a = end - 1;
    if (a == begin - 1) a = begin;
    if (a < begin || a >= end) return {0, -1};
    return {a, a};
}

void rasterize(const CellTriangle& tri, const TileWindow& w, int climb, SolidColumns& columns) {
    ClipPoly whole;
    whole.count = 3;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) whole.v[i][k] = tri.p[i][k];

    const bool flatZ = tri.minZ == tri.maxZ;
    const bool flatX = tri.minX == tri.maxX;
    const CellRange rows =
        cellRange(tri.minZ, tri.maxZ, tri.normalZ > 0, w.z0, w.z0 + w.depth);
    ClipPoly tmp, row, cell;
    for (int z = rows.lo; z <= rows.hi; ++z) {
        const float fz = static_cast<float>(z);
        if (flatZ) {
            row = whole;
        } else {
            clipHalf(whole, tmp, 2, fz, 1.0f);
            clipHalf(tmp, row, 2, fz + 1.0f, -1.0f);
        }
        if (row.count == 0) continue;
        float minX = row.v[0][0], maxX = row.v[0][0];
        for (int i = 1; i < row.count; ++i) {
            minX = std::min(minX, row.v[i][0]);
            maxX = std::max(maxX, row.v[i][0]);
        }
        const CellRange cols =
            cellRange(minX, maxX, flatX && tri.normalX > 0, w.x0, w.x0 + w.width);
        for (int x = cols.lo; x <= cols.hi; ++x) {
            const float fx = static_cast<float>(x);
            if (maxX == minX) {
                cell = row;
            } else {
                clipHalf(row, tmp, 0, fx, 1.0f);
                clipHalf(tmp, cell, 0, fx + 1.0f, -1.0f);
            }
            if (cell.count == 0) continue;
            float minY = cell.v[0][1], maxY = cell.v[0][1];
            for (int i = 1; i < cell.count; ++i) {
                minY = std::min(minY, cell.v[i][1]);
                maxY = std::max(maxY, cell.v[i][1]);
            }
            const int32_t lo = clampVoxel(std::floor(static_cast<double>(minY) + kHeightSlop));
            const int32_t hi = std::max(
                lo + 1, clampVoxel(std::ceil(static_cast<double>(maxY) - kHeightSlop)));
            float surface = maxY;
            if (!tri.vertical) {
                const float y = tri.p[0][1] + tri.slopeX * (fx + 0.5f - tri.p[0][0]) +
                                tri.slopeZ * (fz + 0.5f - tri.p[0][2]);
                surface = std::min(std::max(y, minY), maxY);
            }
            const size_t c = static_cast<size_t>(z - w.z0) * static_cast<size_t>(w.width) +
                             static_cast<size_t>(x - w.x0);
            columns.add(c, lo, hi, surface, tri.area, climb);
        }
    }
}

// ─── Standing filters ───────────────────────────────────────────────────────

/// All solid spans in one array per field, columns bottom up.
struct SolidGrid {
    int width = 0, depth = 0;
    std::vector<uint32_t> first;
    std::vector<SolidSpan> spans;

    int32_t ceilingOf(uint32_t s, uint32_t end) const {
        return s + 1 < end ? spans[s + 1].lo : kOpenCeiling;
    }
};

SolidGrid flatten(const SolidColumns& columns, int width, int depth) {
    SolidGrid g;
    g.width = width;
    g.depth = depth;
    const size_t cells = static_cast<size_t>(width) * static_cast<size_t>(depth);
    g.first.resize(cells + 1);
    for (size_t c = 0; c < cells; ++c) {
        g.first[c] = static_cast<uint32_t>(g.spans.size());
        for (int32_t s = columns.head(c); s >= 0; s = columns.span(s).next)
            g.spans.push_back(columns.span(s));
    }
    g.first[cells] = static_cast<uint32_t>(g.spans.size());
    return g;
}

/// A low obstruction (curb, stair edge) just above walkable ground can be
/// stepped onto.
void filterLowObstructions(SolidGrid& g, int climb) {
    const size_t cells = g.first.size() - 1;
    for (size_t c = 0; c < cells; ++c) {
        uint8_t below = kAreaNone;
        int32_t belowTop = 0;
        for (uint32_t s = g.first[c]; s < g.first[c + 1]; ++s) {
            SolidSpan& span = g.spans[s];
            const uint8_t own = span.area;
            if (own == kAreaNone && below != kAreaNone && span.hi - belowTop <= climb)
                span.area = below;
            below = own;
            belowTop = span.hi;
        }
    }
}

/// True when the surface ends in a drop deeper than the climb, or when the
/// ground around it rises and falls by more than the climb.
bool isLedge(const SolidGrid& g, int x, int z, uint32_t s, uint32_t columnEnd,
             int walkHeight, int climb) {
    const int32_t bottom = g.spans[s].hi;
    const int32_t top = g.ceilingOf(s, columnEnd);
    int32_t lowest = bottom, highest = bottom;
    for (int d = 0; d < 4; ++d) {
        const int nx = x + kDirX[d], nz = z + kDirZ[d];
        if (nx < 0 || nz < 0 || nx >= g.width || nz >= g.depth) return true;
        const size_t c = static_cast<size_t>(nz) * static_cast<size_t>(g.width) +
                         static_cast<size_t>(nx);
        const uint32_t begin = g.first[c], end = g.first[c + 1];
        const int32_t firstLo = begin < end ? g.spans[begin].lo : kOpenCeiling;
        if (std::min(top, firstLo) - bottom >= walkHeight) return true;
        for (uint32_t n = begin; n < end; ++n) {
            const int32_t nBottom = g.spans[n].hi;
            const int32_t nTop = g.ceilingOf(n, end);
            if (std::min(top, nTop) - std::max(bottom, nBottom) < walkHeight) continue;
            const int32_t diff = nBottom - bottom;
            if (diff < -climb) return true;
            if (diff <= climb) {
                lowest = std::min(lowest, nBottom);
                highest = std::max(highest, nBottom);
            }
        }
    }
    return highest - lowest > climb;
}

/// Take away the surfaces within `radius` cells of the edge of the walkable
/// ground.
void erode(SpanGrid& grid, int radius) {
    std::vector<uint16_t> dist;
    edgeDistance(grid, false, dist);
    for (size_t s = 0; s < dist.size(); ++s)
        if (dist[s] < 2 * radius) grid.area[s] = kAreaNone;
}

} // namespace

// ─── Public functions ───────────────────────────────────────────────────────

std::vector<CellTriangle> prepareTriangles(const float* vertices, const uint32_t* indices,
                                           size_t indexCount, const BuildParams& params,
                                           const uint8_t* triAreas) {
    std::vector<CellTriangle> out;
    out.reserve(indexCount / 3);
    double sinSlope = 0, cosSlope = 1;
    sinCos(params.maxSlopeDeg * (3.14159265358979323846 / 180.0), sinSlope, cosSlope);
    const double invCell = 1.0 / static_cast<double>(params.cellSize);
    const double invHeight = 1.0 / static_cast<double>(params.cellHeight);

    for (size_t t = 0; t + 2 < indexCount; t += 3) {
        double v[3][3];
        for (int i = 0; i < 3; ++i) {
            const float* src = &vertices[static_cast<size_t>(indices[t + i]) * 3];
            for (int k = 0; k < 3; ++k) v[i][k] = src[k];
        }
        const double ax = v[1][0] - v[0][0], ay = v[1][1] - v[0][1], az = v[1][2] - v[0][2];
        const double bx = v[2][0] - v[0][0], by = v[2][1] - v[0][1], bz = v[2][2] - v[0][2];
        const double nx = ay * bz - az * by;
        const double ny = az * bx - ax * bz;
        const double nz = ax * by - ay * bx;
        const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (!(len > 0)) continue;

        CellTriangle tri;
        for (int i = 0; i < 3; ++i) {
            tri.p[i][0] = static_cast<float>((v[i][0] - params.origin.x) * invCell);
            tri.p[i][1] = static_cast<float>((v[i][1] - params.origin.y) * invHeight);
            tri.p[i][2] = static_cast<float>((v[i][2] - params.origin.z) * invCell);
        }
        tri.minX = std::min({tri.p[0][0], tri.p[1][0], tri.p[2][0]});
        tri.maxX = std::max({tri.p[0][0], tri.p[1][0], tri.p[2][0]});
        tri.minZ = std::min({tri.p[0][2], tri.p[1][2], tri.p[2][2]});
        tri.maxZ = std::max({tri.p[0][2], tri.p[1][2], tri.p[2][2]});
        tri.normalX = static_cast<float>(nx / len);
        tri.normalZ = static_cast<float>(nz / len);
        tri.vertical = std::fabs(ny) < 1e-4 * len;
        if (!tri.vertical) {
            const double toVoxels = static_cast<double>(params.cellSize) * invHeight;
            tri.slopeX = static_cast<float>(-nx / ny * toVoxels);
            tri.slopeZ = static_cast<float>(-nz / ny * toVoxels);
        }
        if (ny > 0 && ny >= (cosSlope - 1e-6) * len)
            tri.area = triAreas ? static_cast<uint8_t>(triAreas[t / 3] & (kAreaCount - 1))
                                : kAreaWalkable;
        out.push_back(tri);
    }
    return out;
}

SpanGrid buildSpanGrid(const std::vector<CellTriangle>& triangles,
                       const std::vector<uint32_t>& list,
                       const TileWindow& window, const BuildParams& params) {
    const size_t cells = static_cast<size_t>(window.width) * static_cast<size_t>(window.depth);
    SolidGrid solid;
    {
        SolidColumns columns(cells);
        for (uint32_t t : list)
            rasterize(triangles[t], window, params.walkableClimb, columns);
        solid = flatten(columns, window.width, window.depth);
    }

    filterLowObstructions(solid, params.walkableClimb);

    SpanGrid grid;
    grid.width = window.width;
    grid.depth = window.depth;
    grid.first.resize(cells + 1);
    size_t c = 0;
    for (int z = 0; z < window.depth; ++z) {
        for (int x = 0; x < window.width; ++x, ++c) {
            grid.first[c] = static_cast<uint32_t>(grid.floor.size());
            const uint32_t end = solid.first[c + 1];
            for (uint32_t s = solid.first[c]; s < end; ++s) {
                const SolidSpan& span = solid.spans[s];
                if (span.area == kAreaNone) continue;
                const int32_t top = solid.ceilingOf(s, end);
                if (top - span.hi < params.walkableHeight) continue;
                if (isLedge(solid, x, z, s, end, params.walkableHeight, params.walkableClimb))
                    continue;
                grid.floor.push_back(span.hi);
                grid.ceiling.push_back(top);
                grid.surface.push_back(span.surface);
                grid.area.push_back(span.area);
            }
        }
    }
    grid.first[cells] = static_cast<uint32_t>(grid.floor.size());

    if (params.walkableRadius > 0) {
        linkNeighbors(grid, params);
        erode(grid, params.walkableRadius);
        dropUnwalkable(grid);
    }
    grid.neighbor.clear();
    grid.neighbor.shrink_to_fit();
    return grid;
}

void linkNeighbors(SpanGrid& grid, const BuildParams& params) {
    grid.neighbor.assign(grid.spanCount() * 4, -1);
    size_t c = 0;
    for (int z = 0; z < grid.depth; ++z) {
        for (int x = 0; x < grid.width; ++x, ++c) {
            for (uint32_t s = grid.first[c]; s < grid.first[c + 1]; ++s) {
                for (int d = 0; d < 4; ++d) {
                    const int nx = x + kDirX[d], nz = z + kDirZ[d];
                    if (nx < 0 || nz < 0 || nx >= grid.width || nz >= grid.depth) continue;
                    const size_t nc = static_cast<size_t>(nz) * static_cast<size_t>(grid.width) +
                                      static_cast<size_t>(nx);
                    for (uint32_t n = grid.first[nc]; n < grid.first[nc + 1]; ++n) {
                        const int32_t bottom = std::max(grid.floor[s], grid.floor[n]);
                        const int32_t top = std::min(grid.ceiling[s], grid.ceiling[n]);
                        if (top - bottom >= params.walkableHeight &&
                            std::abs(grid.floor[s] - grid.floor[n]) <= params.walkableClimb) {
                            grid.neighbor[static_cast<size_t>(s) * 4 + d] =
                                static_cast<int32_t>(n);
                            break;
                        }
                    }
                }
            }
        }
    }
    // With a climb above half the agent's height two surfaces of one column can
    // both reach the same neighbour; only the pair that chose each other stays.
    for (size_t s = 0; s < grid.spanCount(); ++s) {
        for (int d = 0; d < 4; ++d) {
            int32_t& n = grid.neighbor[s * 4 + d];
            if (n >= 0 && grid.neighbor[static_cast<size_t>(n) * 4 + ((d + 2) & 3)] !=
                              static_cast<int32_t>(s))
                n = -1;
        }
    }
}

void dropUnwalkable(SpanGrid& grid) {
    const size_t cells = grid.first.size() - 1;
    uint32_t kept = 0;
    uint32_t begin = grid.first[0];
    for (size_t c = 0; c < cells; ++c) {
        const uint32_t end = grid.first[c + 1];
        grid.first[c] = kept;
        for (uint32_t s = begin; s < end; ++s) {
            if (grid.area[s] == kAreaNone) continue;
            grid.floor[kept] = grid.floor[s];
            grid.ceiling[kept] = grid.ceiling[s];
            grid.surface[kept] = grid.surface[s];
            grid.area[kept] = grid.area[s];
            ++kept;
        }
        begin = end;
    }
    grid.first[cells] = kept;
    grid.floor.resize(kept);
    grid.ceiling.resize(kept);
    grid.surface.resize(kept);
    grid.area.resize(kept);
    grid.neighbor.clear();
}

void edgeDistance(const SpanGrid& grid, bool splitAreas, std::vector<uint16_t>& dist) {
    const size_t n = grid.spanCount();
    dist.assign(n, 0xffff);
    auto link = [&](size_t s, int d) -> int32_t {
        const int32_t t = grid.neighbor[s * 4 + static_cast<size_t>(d)];
        if (t < 0 || (splitAreas && grid.area[static_cast<size_t>(t)] != grid.area[s])) return -1;
        return t;
    };
    for (size_t s = 0; s < n; ++s) {
        for (int d = 0; d < 4; ++d) {
            if (link(s, d) < 0) {
                dist[s] = 0;
                break;
            }
        }
    }
    // Towards the neighbour on side `a`, and the diagonal one past it on side `b`.
    auto relax = [&](size_t s, int a, int b) {
        const int32_t t = link(s, a);
        if (t < 0) return;
        int best = std::min<int>(dist[s], dist[static_cast<size_t>(t)] + 2);
        const int32_t u = link(static_cast<size_t>(t), b);
        if (u >= 0) best = std::min<int>(best, dist[static_cast<size_t>(u)] + 3);
        dist[s] = static_cast<uint16_t>(best);
    };
    for (size_t s = 0; s < n; ++s) {
        relax(s, 0, 3);
        relax(s, 3, 2);
    }
    for (size_t s = n; s-- > 0;) {
        relax(s, 2, 1);
        relax(s, 1, 0);
    }
}

} // namespace brogameagent::navmesh
