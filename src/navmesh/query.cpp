#include "query.h"

#include <algorithm>
#include <limits>

namespace brogameagent::navmesh {

namespace {

bool heapAfter(float fa, uint32_t a, float fb, uint32_t b) {
    return fa != fb ? fa > fb : a > b;
}

/// Where a path from `from` to `goal` passes the opening right -> left: at the
/// crossing with the straight line, or as near to it as the opening allows.
Vec3 crossing(const Vec3& from, const Vec3& goal, const Vec3& right, const Vec3& left) {
    const double ex = static_cast<double>(left.x) - right.x, ez = static_cast<double>(left.z) - right.z;
    const double gx = static_cast<double>(goal.x) - from.x, gz = static_cast<double>(goal.z) - from.z;
    const double rx = static_cast<double>(from.x) - right.x, rz = static_cast<double>(from.z) - right.z;
    const double len2 = ex * ex + ez * ez;
    if (!(len2 > 0)) return right;
    const double den = ex * gz - ez * gx;
    // from + s * (goal - from) = right + t * (left - right)
    const double s = std::fabs(den) > 1e-12 ? (rx * ez - rz * ex) / den : -1.0;
    double t;
    if (s >= 0) t = (rx * gz - rz * gx) / den;
    else t = (rx * ex + rz * ez) / len2;  // the opening is not on the way
    t = std::min(std::max(t, 0.0), 1.0);
    return mix(right, left, static_cast<float>(t));
}

bool samePoint(const Vec3& a, const Vec3& b) {
    const float d = distance3(a, b);
    return d < 1e-4f;
}

/// Calls visit(target, right, left) for every polygon across an edge.
template <typename Visit>
void forEachNeighbor(const NavData& data, PolyRef ref, const Visit& visit) {
    const NavTile& tile = data.tileOf(ref);
    const NavPoly& poly = data.polyOf(ref);
    for (int e = 0; e < poly.vertCount; ++e)
        if (isInnerNeighbor(poly.neighbor[e]))
            visit(PolyRef{ref.tile, poly.neighbor[e]}, cornerOf(tile, poly, e),
                  cornerOf(tile, poly, e + 1));
    for (uint32_t l = 0; l < poly.linkCount; ++l) {
        const TileLink& link = tile.links[poly.linkFirst + l];
        const Vec3& a = cornerOf(tile, poly, static_cast<int>(link.edge));
        const Vec3& b = cornerOf(tile, poly, static_cast<int>(link.edge) + 1);
        visit(link.target, link.t0 <= 0 ? a : mix(a, b, link.t0),
              link.t1 >= 1 ? b : mix(a, b, link.t1));
    }
}

/// Even distribution over [0, 1).
class Random {
public:
    explicit Random(uint32_t seed) : state_(seed * 2654435761u + 1u) {}
    double next() {
        // splitmix-style: a Weyl step, then two rounds of mixing.
        state_ += 0x9e3779b9u;
        uint32_t z = state_;
        z = (z ^ (z >> 16)) * 0x85ebca6bu;
        z = (z ^ (z >> 13)) * 0xc2b2ae35u;
        z ^= z >> 16;
        return static_cast<double>(z) / 4294967296.0;
    }

private:
    uint32_t state_;
};

} // namespace

// ─── Path search ────────────────────────────────────────────────────────────

void NavQuery::relax(uint32_t id, uint32_t parent, PolyRef ref, const Vec3& pos,
                     const Vec3& left, const Vec3& right, float g, float h) {
    Node& node = nodes_[id];
    if (node.stamp == stamp_) {
        // Reopening for a hair less would only churn.
        if (g >= node.g - 1e-5f * node.g) return;
    } else {
        visited_.push_back(id);
    }
    node.pos = pos;
    node.left = left;
    node.right = right;
    node.g = g;
    node.parent = parent;
    node.stamp = stamp_;
    node.ref = ref;
    node.closed = false;
    heap_.push_back({g + h, g, id});
    std::push_heap(heap_.begin(), heap_.end(), [](const HeapEntry& a, const HeapEntry& b) {
        return heapAfter(a.f, a.node, b.f, b.node);
    });
}

PathResult NavQuery::findPath(const NavData& data, PolyRef startPoly, const Vec3& start,
                              PolyRef endPoly, const Vec3& end, const AreaCosts& costs) {
    PathResult result;
    const size_t nodeCount = static_cast<size_t>(data.polyTotal) + data.links.size() * 2;
    if (nodes_.size() < nodeCount) nodes_.resize(nodeCount);
    if (++stamp_ == 0) {
        for (Node& n : nodes_) n.stamp = 0;
        stamp_ = 1;
    }
    heap_.clear();
    visited_.clear();

    float cheapest = std::numeric_limits<float>::max();
    for (float c : costs.cost)
        if (c > 0) cheapest = std::min(cheapest, c);
    const uint32_t startId = data.idOf(startPoly), endId = data.idOf(endPoly);
    auto remaining = [&](uint32_t id, const Vec3& pos) {
        const float rate = id == endId ? costs.of(data.polyOf(endPoly).area) : cheapest;
        return distance3(pos, end) * rate;
    };

    relax(startId, kNoNode, startPoly, start, start, start, 0.0f, remaining(startId, start));
    uint32_t last = kNoNode;
    while (!heap_.empty()) {
        std::pop_heap(heap_.begin(), heap_.end(), [](const HeapEntry& a, const HeapEntry& b) {
            return heapAfter(a.f, a.node, b.f, b.node);
        });
        const HeapEntry top = heap_.back();
        heap_.pop_back();
        Node& node = nodes_[top.node];
        if (node.closed || top.g != node.g) continue;
        node.closed = true;
        if (top.node == endId) {
            last = endId;
            break;
        }

        const uint32_t from = top.node;
        const Vec3 pos = node.pos;
        const float g = node.g;
        const PolyRef ref = node.ref;
        if (from >= data.polyTotal) {
            // On an off-mesh link: across it and onto the polygon at its end.
            const uint32_t entry = from - data.polyTotal;
            const OffMeshLink& link = data.links[entry / 2];
            const Vec3& exit = (entry & 1) ? link.start : link.end;
            const uint8_t area = data.polyOf(ref).area;
            if (!costs.passable(area)) continue;
            const uint32_t to = data.idOf(ref);
            relax(to, from, ref, exit, exit, exit,
                  g + distance3(pos, exit) * costs.of(link.area), remaining(to, exit));
            continue;
        }

        const uint32_t parent = node.parent;
        const float rate = costs.of(data.polyOf(ref).area);
        forEachNeighbor(data, ref, [&](PolyRef target, const Vec3& right, const Vec3& left) {
            const uint32_t to = data.idOf(target);
            if (to == parent || !costs.passable(data.polyOf(target).area)) return;
            const Vec3 p = crossing(pos, end, right, left);
            relax(to, from, target, p, left, right, g + distance3(pos, p) * rate,
                  remaining(to, p));
        });
        auto entry = std::lower_bound(
            data.linkEntries.begin(), data.linkEntries.end(), from,
            [](const LinkEntry& e, uint32_t id) { return e.polyId < id; });
        for (; entry != data.linkEntries.end() && entry->polyId == from; ++entry) {
            const OffMeshLink& link = data.links[entry->entry / 2];
            if (!costs.passable(link.area)) continue;
            const bool reversed = (entry->entry & 1) != 0;
            const Vec3& p = reversed ? link.end : link.start;
            const uint32_t to = data.polyTotal + entry->entry;
            if (to == parent) continue;
            relax(to, from, reversed ? link.startPoly : link.endPoly, p, p, p,
                  g + distance3(pos, p) * rate, distance3(p, end) * cheapest);
        }
    }

    Vec3 target = end;
    if (last == kNoNode) {
        // Every polygon that can be reached has been visited: take the closest.
        result.partial = true;
        float best = std::numeric_limits<float>::max();
        for (uint32_t id : visited_) {
            if (id >= data.polyTotal) continue;
            const Node& node = nodes_[id];
            Vec3 q;
            closestPoint(data.tileOf(node.ref), data.polyOf(node.ref), end, q);
            const float d = distance3(q, end);
            if (d < best || (d == best && (node.g < nodes_[last].g ||
                                           (node.g == nodes_[last].g && id < last)))) {
                best = d;
                last = id;
                target = q;
            }
        }
    }
    if (last == kNoNode) return result;
    pullString(data, last, start, target, result.points);
    return result;
}

// ─── String pulling ─────────────────────────────────────────────────────────

namespace {

struct Opening { Vec3 left, right; };

/// Is b on the straight way from a to c, seen from above?
bool isBetween(const Vec3& a, const Vec3& b, const Vec3& c) {
    const double abx = static_cast<double>(b.x) - a.x, abz = static_cast<double>(b.z) - a.z;
    const double bcx = static_cast<double>(c.x) - b.x, bcz = static_cast<double>(c.z) - b.z;
    const double acx = abx + bcx, acz = abz + bcz;
    return abx * bcx + abz * bcz > 0 &&
           std::fabs(turnXZ(a, b, c.x, c.z)) <= 1e-4 * std::sqrt(acx * acx + acz * acz);
}

/// Append a point, leaving out repeats and points that are no turn. The ends of
/// off-mesh links always stay.
void addPoint(std::vector<PathPoint>& out, const Vec3& p) {
    if (!out.empty() && !out.back().linkStart) {
        if (samePoint(out.back().pos, p)) return;
        const size_t n = out.size();
        if (n >= 2 && !out[n - 2].linkStart && isBetween(out[n - 2].pos, out[n - 1].pos, p))
            out.pop_back();
    }
    PathPoint point;
    point.pos = p;
    out.push_back(point);
}

/// The shortest way from start through the openings to end: a funnel is
/// narrowed opening by opening, and each time one side crosses the other the
/// path turns at the corner that stopped it.
void pull(const Vec3& start, const std::vector<Opening>& openings, const Vec3& end,
          std::vector<PathPoint>& out) {
    addPoint(out, start);
    Vec3 apex = start, left = start, right = start;
    size_t leftAt = 0, rightAt = 0;  // the opening after the one each side is from
    auto same = [](const Vec3& a, const Vec3& b) { return a.x == b.x && a.z == b.z; };

    for (size_t i = 0; i <= openings.size();) {
        const Vec3& l = i < openings.size() ? openings[i].left : end;
        const Vec3& r = i < openings.size() ? openings[i].right : end;
        ++i;

        if (turnXZ(apex, right, r.x, r.z) >= 0) {
            if (same(apex, right) || turnXZ(apex, left, r.x, r.z) < 0) {
                right = r;
                rightAt = i;
            } else {
                apex = right = left;
                i = rightAt = leftAt;
                addPoint(out, apex);
                continue;
            }
        }
        if (turnXZ(apex, left, l.x, l.z) <= 0) {
            if (same(apex, left) || turnXZ(apex, right, l.x, l.z) > 0) {
                left = l;
                leftAt = i;
            } else {
                apex = left = right;
                i = leftAt = rightAt;
                addPoint(out, apex);
                continue;
            }
        }
    }
    addPoint(out, end);
}

} // namespace

void NavQuery::pullString(const NavData& data, uint32_t last, const Vec3& start,
                          const Vec3& target, std::vector<PathPoint>& out) {
    corridor_.clear();
    for (uint32_t id = last; id != kNoNode; id = nodes_[id].parent) corridor_.push_back(id);
    std::reverse(corridor_.begin(), corridor_.end());

    std::vector<Opening> openings;
    Vec3 from = start;
    for (size_t i = 1; i < corridor_.size(); ++i) {
        const Node& node = nodes_[corridor_[i]];
        if (corridor_[i] < data.polyTotal) {
            openings.push_back({node.left, node.right});
            continue;
        }
        // An off-mesh link: finish this stretch at its near end and start the
        // next at its far end. The polygon after it has no opening of its own.
        const uint32_t entry = corridor_[i] - data.polyTotal;
        const OffMeshLink& link = data.links[entry / 2];
        pull(from, openings, node.pos, out);
        out.back().linkStart = true;
        openings.clear();
        from = (entry & 1) ? link.start : link.end;
        ++i;
    }
    pull(from, openings, target, out);
}

// ─── Raycast ────────────────────────────────────────────────────────────────

RayResult NavQuery::raycast(const NavData& data, PolyRef startPoly, const Vec3& start,
                            const Vec3& end, const AreaCosts& costs) {
    RayResult result;
    const double dx = static_cast<double>(end.x) - start.x;
    const double dz = static_cast<double>(end.z) - start.z;
    const double length = std::sqrt(dx * dx + dz * dz);
    if (!(length > 0)) return result;
    const double slop = 1e-4 / length;  // a tenth of a millimetre along the ray

    PolyRef ref = startPoly;
    double t = 0;
    for (uint32_t step = 0; step <= data.polyTotal; ++step) {
        const NavTile& tile = data.tileOf(ref);
        const NavPoly& poly = data.polyOf(ref);

        // Leaves through the first edge line it crosses outwards.
        double exitAt[kMaxPolyVerts];
        double exit = std::numeric_limits<double>::max();
        for (int e = 0; e < poly.vertCount; ++e) {
            const Vec3 &a = cornerOf(tile, poly, e), &b = cornerOf(tile, poly, e + 1);
            const double ex = static_cast<double>(b.x) - a.x, ez = static_cast<double>(b.z) - a.z;
            const double approach = ex * dz - ez * dx;  // speed towards the edge line
            exitAt[e] = std::numeric_limits<double>::max();
            if (approach <= 1e-9 * length * std::sqrt(ex * ex + ez * ez)) continue;
            exitAt[e] = std::max(turnXZ(a, b, start.x, start.z) / approach, t);
            exit = std::min(exit, exitAt[e]);
        }
        if (exit >= 1.0) return result;
        t = exit;

        // Of the edges it reaches there (two at a corner), take one that leads on.
        const double hx = start.x + dx * t, hz = start.z + dz * t;
        PolyRef next;
        int wall = -1;
        for (int e = 0; e < poly.vertCount && !next.valid(); ++e) {
            if (exitAt[e] > exit + slop) continue;
            const Vec3 &a = cornerOf(tile, poly, e), &b = cornerOf(tile, poly, e + 1);
            const double ex = static_cast<double>(b.x) - a.x, ez = static_cast<double>(b.z) - a.z;
            const double len2 = ex * ex + ez * ez;
            const double u = ((hx - a.x) * ex + (hz - a.z) * ez) / len2;
            const double uSlop = 1e-3 / std::sqrt(len2);
            if (wall < 0 || (u >= -uSlop && u <= 1 + uSlop)) wall = e;
            if (u < -uSlop || u > 1 + uSlop) continue;
            if (isInnerNeighbor(poly.neighbor[e])) {
                const PolyRef other{ref.tile, poly.neighbor[e]};
                if (costs.passable(data.polyOf(other).area)) next = other;
                continue;
            }
            for (uint32_t l = 0; l < poly.linkCount; ++l) {
                const TileLink& link = tile.links[poly.linkFirst + l];
                if (link.edge != static_cast<uint32_t>(e) || u < link.t0 - uSlop ||
                    u > link.t1 + uSlop || !costs.passable(data.polyOf(link.target).area))
                    continue;
                next = link.target;
                break;
            }
        }
        if (next.valid()) {
            ref = next;
            continue;
        }

        result.hit = true;
        result.t = static_cast<float>(t);
        if (wall >= 0) {
            const Vec3 &a = cornerOf(tile, poly, wall), &b = cornerOf(tile, poly, wall + 1);
            const double ex = static_cast<double>(b.x) - a.x, ez = static_cast<double>(b.z) - a.z;
            const double len = std::sqrt(ex * ex + ez * ez);
            result.normal = {static_cast<float>(ez / len), 0.0f, static_cast<float>(-ex / len)};
        }
        return result;
    }
    // More crossings than polygons: rounding is sending the ray round a corner.
    result.hit = true;
    result.t = static_cast<float>(t);
    return result;
}

// ─── Random point ───────────────────────────────────────────────────────────

bool NavQuery::randomPoint(const NavData& data, uint32_t seed, Vec3& out) {
    double total = 0;
    for (const NavTile& tile : data.tiles)
        for (const NavPoly& poly : tile.polys) total += poly.areaXZ;
    if (!(total > 0)) return false;

    Random random(seed);
    double pick = random.next() * total;
    const NavTile* tile = nullptr;
    const NavPoly* poly = nullptr;
    for (const NavTile& t : data.tiles) {
        for (const NavPoly& p : t.polys) {
            if (!(p.areaXZ > 0)) continue;
            tile = &t;
            poly = &p;
            pick -= p.areaXZ;
            if (pick < 0) break;
        }
        if (pick < 0) break;
    }

    // A triangle of the fan by area, then a point of the triangle.
    const Vec3& a = cornerOf(*tile, *poly, 0);
    double inPoly = random.next() * 2.0 * poly->areaXZ;
    int k = 2;
    for (; k + 1 < poly->vertCount; ++k) {
        const Vec3& c = cornerOf(*tile, *poly, k);
        inPoly -= turnXZ(a, cornerOf(*tile, *poly, k - 1), c.x, c.z);
        if (inPoly < 0) break;
    }
    const Vec3 &b = cornerOf(*tile, *poly, k - 1), &c = cornerOf(*tile, *poly, k);
    const double r = std::sqrt(random.next()), s = random.next();
    const double wa = 1.0 - r, wb = r * (1.0 - s), wc = r * s;
    const double x = wa * a.x + wb * b.x + wc * c.x;
    const double z = wa * a.z + wb * b.z + wc * c.z;
    out = {static_cast<float>(x), heightAt(*tile, *poly, x, z), static_cast<float>(z)};
    return true;
}

} // namespace brogameagent::navmesh
