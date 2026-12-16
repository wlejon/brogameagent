#include "brogameagent/nav_grid.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace brogameagent {

NavGrid::NavGrid(float minX, float minZ, float maxX, float maxZ, float cellSize)
    : minX_(std::isfinite(minX) ? minX : 0.0f),
      minZ_(std::isfinite(minZ) ? minZ : 0.0f),
      maxX_(std::isfinite(maxX) ? maxX : 0.0f),
      maxZ_(std::isfinite(maxZ) ? maxZ : 0.0f),
      cellSize_((std::isfinite(cellSize) && cellSize > 0.0f) ? cellSize : 1.0f)
{
    constexpr int kMaxDim = 4096;
    constexpr size_t kMaxCells = 4u * 1024u * 1024u;
    const double spanX = static_cast<double>(maxX_) - static_cast<double>(minX_);
    const double spanZ = static_cast<double>(maxZ_) - static_cast<double>(minZ_);
    const double rawW = (spanX > 0.0) ? std::ceil(spanX / static_cast<double>(cellSize_)) : 1.0;
    const double rawH = (spanZ > 0.0) ? std::ceil(spanZ / static_cast<double>(cellSize_)) : 1.0;
    width_ = (std::isfinite(rawW) && rawW >= 1.0)
        ? static_cast<int>(std::min<double>(rawW, static_cast<double>(kMaxDim)))
        : 1;
    height_ = (std::isfinite(rawH) && rawH >= 1.0)
        ? static_cast<int>(std::min<double>(rawH, static_cast<double>(kMaxDim)))
        : 1;
    if (static_cast<size_t>(width_) * static_cast<size_t>(height_) > kMaxCells) {
        height_ = static_cast<int>(std::max<size_t>(1, kMaxCells / static_cast<size_t>(width_)));
    }
    const size_t total = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    grid_.assign(total, 0); // all walkable
    cost_.assign(total, 1.0f);
}

void NavGrid::addObstacle(const AABB& box, float padding) {
    obstacleBoxes_.push_back(box);

    float x0 = box.cx - box.hw - padding;
    float x1 = box.cx + box.hw + padding;
    float z0 = box.cz - box.hd - padding;
    float z1 = box.cz + box.hd + padding;

    int gx0 = std::max(0, toGridX(x0));
    int gx1 = std::min(width_ - 1, toGridX(x1));
    int gz0 = std::max(0, toGridZ(z0));
    int gz1 = std::min(height_ - 1, toGridZ(z1));

    for (int gz = gz0; gz <= gz1; gz++) {
        for (int gx = gx0; gx <= gx1; gx++) {
            grid_[gz * width_ + gx] = 1;
        }
    }
}

void NavGrid::removeObstacle(const AABB& box, float padding) {
    auto same = [&](const AABB& b) {
        return b.cx == box.cx && b.cz == box.cz && b.hw == box.hw && b.hd == box.hd;
    };
    auto it = std::find_if(obstacleBoxes_.begin(), obstacleBoxes_.end(), same);
    if (it != obstacleBoxes_.end()) obstacleBoxes_.erase(it);

    int gx0 = std::max(0, toGridX(box.cx - box.hw - padding));
    int gx1 = std::min(width_ - 1, toGridX(box.cx + box.hw + padding));
    int gz0 = std::max(0, toGridZ(box.cz - box.hd - padding));
    int gz1 = std::min(height_ - 1, toGridZ(box.cz + box.hd + padding));

    for (int gz = gz0; gz <= gz1; gz++) {
        for (int gx = gx0; gx <= gx1; gx++) {
            grid_[gz * width_ + gx] = 0;
        }
    }
}

bool NavGrid::isWalkable(float x, float z) const {
    int gx = toGridX(x);
    int gz = toGridZ(z);
    if (!inBounds(gx, gz)) return false;
    return grid_[gz * width_ + gx] == 0;
}

void NavGrid::setWalkable(float x, float z, bool walkable) {
    int gx = toGridX(x);
    int gz = toGridZ(z);
    if (inBounds(gx, gz)) {
        grid_[gz * width_ + gx] = walkable ? 0 : 1;
    }
}

void NavGrid::setCellCost(float x, float z, float cost) {
    int gx = toGridX(x);
    int gz = toGridZ(z);
    if (inBounds(gx, gz)) {
        const bool blocked = !(cost > 0.0f && cost < 1e6f);   // NaN too
        grid_[gz * width_ + gx] = blocked ? 1 : 0;
        if (!blocked) cost_[gz * width_ + gx] = cost;
    }
}

float NavGrid::cellCost(float x, float z) const {
    int gx = toGridX(x);
    int gz = toGridZ(z);
    if (!inBounds(gx, gz) || grid_[gz * width_ + gx] != 0)
        return std::numeric_limits<float>::infinity();
    return cost_[gz * width_ + gx];
}

bool NavGrid::hasGridLOS(bromath::Vec2 from, bromath::Vec2 to) const {
    int x0 = toGridX(from.x), z0 = toGridZ(from.y);
    int x1 = toGridX(to.x),   z1 = toGridZ(to.y);
    if (!inBounds(x0, z0) || !inBounds(x1, z1)) return false;

    int dx = std::abs(x1 - x0), dz = std::abs(z1 - z0);
    int sx = (x0 < x1) ? 1 : -1;
    int sz = (z0 < z1) ? 1 : -1;
    int err = dx - dz;

    while (true) {
        if (!inBounds(x0, z0) || grid_[z0 * width_ + x0] != 0) return false;
        if (x0 == x1 && z0 == z1) break;
        int e2 = 2 * err;
        if (e2 > -dz) { err -= dz; x0 += sx; }
        if (e2 <  dx) { err += dx; z0 += sz; }
    }
    return true;
}

// A* with 8-directional movement
std::vector<bromath::Vec2> NavGrid::findPath(bromath::Vec2 from, bromath::Vec2 to) const {
    return findPathEx(from, to).points;
}

NavGridPath NavGrid::findPathEx(bromath::Vec2 from, bromath::Vec2 to,
                                bool requireFullPath) const {
    NavGridPath result;

    int sx = toGridX(from.x), sz = toGridZ(from.y);
    if (!inBounds(sx, sz) || grid_[sz * width_ + sx] != 0)
        return result;  // invalid start: empty, !partial

    // Clamp an out-of-bounds goal onto the grid; the search then aims for
    // the nearest representable cell and the result is marked partial.
    const int rawGx = toGridX(to.x), rawGz = toGridZ(to.y);
    const int gx = std::clamp(rawGx, 0, width_ - 1);
    const int gz = std::clamp(rawGz, 0, height_ - 1);
    const bool goalClamped = gx != rawGx || gz != rawGz;
    const bool goalBlocked = grid_[gz * width_ + gx] != 0;

    if (sx == gx && sz == gz && !goalClamped && !goalBlocked) {
        result.points = {to};
        return result;
    }

    const int N = width_ * height_;
    // thread_local so concurrent findPath() across threads is safe; each
    // thread reuses (and grows) its own scratch buffers.
    thread_local std::vector<float> gScoreScratch;
    thread_local std::vector<int>   cameFromScratch;
    gScoreScratch.assign(N, 1e18f);
    cameFromScratch.assign(N, -1);
    auto& gScore   = gScoreScratch;
    auto& cameFrom = cameFromScratch;

    auto idx = [&](int x, int z) { return z * width_ + x; };
    auto heuristic = [&](int x, int z) {
        float dx = static_cast<float>(std::abs(x - gx));
        float dz = static_cast<float>(std::abs(z - gz));
        // Octile distance
        float mn = std::min(dx, dz);
        return (dx + dz) + (1.41421356f - 2.0f) * mn;
    };

    struct Node {
        float f;
        int x, z;
        bool operator>(const Node& o) const { return f > o.f; }
    };

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open;
    gScore[idx(sx, sz)] = 0;
    open.push({heuristic(sx, sz), sx, sz});

    // Closest-reachable fallback: the expanded node nearest the goal (by
    // heuristic; ties break by lower g then lower cell index — fully
    // deterministic). Used when the goal is blocked/clamped/walled off.
    int bestIdx = idx(sx, sz);
    float bestH = heuristic(sx, sz);
    float bestG = 0.0f;
    bool goalReached = false;

    // 8 directions: dx, dz, cost
    static constexpr int DX[] = {1, -1, 0, 0, 1, -1, 1, -1};
    static constexpr int DZ[] = {0, 0, 1, -1, 1, 1, -1, -1};
    static constexpr float COST[] = {1, 1, 1, 1, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};

    while (!open.empty()) {
        auto [f, cx, cz] = open.top();
        open.pop();

        if (cx == gx && cz == gz) { goalReached = true; break; }

        int ci = idx(cx, cz);
        const float h = heuristic(cx, cz);
        if (f > gScore[ci] + h + 0.01f) continue; // stale entry

        if (h < bestH ||
            (h == bestH && (gScore[ci] < bestG ||
                            (gScore[ci] == bestG && ci < bestIdx)))) {
            bestIdx = ci;
            bestH = h;
            bestG = gScore[ci];
        }

        for (int d = 0; d < 8; d++) {
            int nx = cx + DX[d], nz = cz + DZ[d];
            if (!inBounds(nx, nz)) continue;
            int ni = idx(nx, nz);
            if (grid_[ni] != 0) continue;

            // For diagonal moves, check that both cardinal neighbors are clear
            if (d >= 4) {
                if (grid_[idx(cx + DX[d], cz)] != 0) continue;
                if (grid_[idx(cx, cz + DZ[d])] != 0) continue;
            }

            // Stepping into a cell costs the step length times its cost.
            float ng = gScore[ci] + COST[d] * cost_[ni];
            if (ng < gScore[ni]) {
                gScore[ni] = ng;
                cameFrom[ni] = ci;
                open.push({ng + heuristic(nx, nz), nx, nz});
            }
        }
    }

    // Reconstruct — to the goal when reached, else to the closest reachable
    // cell (partial path, Godot-style clamping).
    result.partial = !goalReached || goalClamped;
    if (result.partial && requireFullPath) return result;  // empty, partial=true
    const int gi = goalReached ? idx(gx, gz) : bestIdx;

    std::vector<bromath::Vec2> raw;
    for (int i = gi; i != -1; i = cameFrom[i]) {
        int pz = i / width_, px = i % width_;
        raw.push_back({toWorldX(px), toWorldZ(pz)});
    }
    std::reverse(raw.begin(), raw.end());

    // Replace last point with the exact target position — only when it was
    // actually reached; a clamped path ends at the closest cell's center.
    if (!raw.empty() && goalReached && !goalClamped) raw.back() = to;

    result.points = smoothPath(raw);
    return result;
}

std::vector<bromath::Vec2> NavGrid::smoothPath(const std::vector<bromath::Vec2>& raw) const {
    if (raw.size() <= 2) return raw;

    std::vector<bromath::Vec2> smooth;
    smooth.push_back(raw.front());

    // The dearest cell a straight line crosses (Bresenham), +inf when it is
    // blocked. A shortcut may not cross ground dearer than the stretch of
    // the A* path it replaces, or string-pulling would drag a route that
    // went round the mud straight back through it.
    auto lineMaxCost = [&](bromath::Vec2 from, bromath::Vec2 to) {
        int x0 = toGridX(from.x), z0 = toGridZ(from.y);
        const int x1 = toGridX(to.x), z1 = toGridZ(to.y);
        if (!inBounds(x0, z0) || !inBounds(x1, z1))
            return std::numeric_limits<float>::infinity();
        const int dx = std::abs(x1 - x0), dz = std::abs(z1 - z0);
        const int sx = (x0 < x1) ? 1 : -1, sz = (z0 < z1) ? 1 : -1;
        int err = dx - dz;
        float mx = 0.0f;
        while (true) {
            if (!inBounds(x0, z0) || grid_[z0 * width_ + x0] != 0)
                return std::numeric_limits<float>::infinity();
            mx = std::max(mx, cost_[z0 * width_ + x0]);
            if (x0 == x1 && z0 == z1) break;
            const int e2 = 2 * err;
            if (e2 > -dz) { err -= dz; x0 += sx; }
            if (e2 <  dx) { err += dx; z0 += sz; }
        }
        return mx;
    };
    auto rawCost = [&](const bromath::Vec2& p) {
        const int gx = toGridX(p.x), gz = toGridZ(p.y);
        return inBounds(gx, gz) ? cost_[gz * width_ + gx] : 1.0f;
    };

    size_t current = 0;
    while (current < raw.size() - 1) {
        // Look as far ahead as possible with clear LOS over ground no dearer
        // than the raw path's own.
        size_t farthest = current + 1;
        float segMax = std::max(rawCost(raw[current]), rawCost(raw[current + 1]));
        for (size_t i = current + 2; i < raw.size(); i++) {
            segMax = std::max(segMax, rawCost(raw[i]));
            if (lineMaxCost(raw[current], raw[i]) <= segMax) {
                farthest = i;
            }
        }
        smooth.push_back(raw[farthest]);
        current = farthest;
    }

    return smooth;
}

// A cell index saturates: an infinite or 1e308 coordinate is past the edge,
// and NaN is off the grid, rather than a float-to-int conversion out of range.
static int cellIndex(double g) {
    if (!(g > -1.0)) return -1;
    if (g >= static_cast<double>(std::numeric_limits<int>::max())) return std::numeric_limits<int>::max();
    return static_cast<int>(g);
}

int NavGrid::toGridX(float worldX) const {
    return cellIndex((static_cast<double>(worldX) - minX_) / cellSize_);
}

int NavGrid::toGridZ(float worldZ) const {
    return cellIndex((static_cast<double>(worldZ) - minZ_) / cellSize_);
}

float NavGrid::toWorldX(int gx) const {
    return minX_ + (static_cast<float>(gx) + 0.5f) * cellSize_;
}

float NavGrid::toWorldZ(int gz) const {
    return minZ_ + (static_cast<float>(gz) + 0.5f) * cellSize_;
}

bool NavGrid::inBounds(int gx, int gz) const {
    return gx >= 0 && gx < width_ && gz >= 0 && gz < height_;
}

} // namespace brogameagent
