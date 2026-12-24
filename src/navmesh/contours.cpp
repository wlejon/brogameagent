#include "contours.h"

#include <algorithm>
#include <utility>

namespace brogameagent::navmesh {

namespace {

// What lies across an outline edge: a region id, nothing to walk on, or the
// window's border on one of its four sides.
constexpr uint32_t kWall = 0;
constexpr uint32_t kBorderSide = 0xfffffff0u;

struct RawVertex {
    OutlineVertex v;
    uint32_t across = kWall;  // over the edge that starts here
};

struct RawLoop {
    uint32_t region = 0;
    std::vector<RawVertex> points;
};

// ─── Corners ────────────────────────────────────────────────────────────────

/// Gives every corner of every span an identity shared by exactly the spans
/// that meet there on foot, and a height averaged over them.
class Corners {
public:
    Corners(const SpanGrid& grid, const RegionMap& regions, std::vector<float>& height) {
        const size_t n = grid.spanCount();
        parent_.resize(n * 4);
        for (size_t i = 0; i < parent_.size(); ++i) parent_[i] = static_cast<uint32_t>(i);
        for (size_t s = 0; s < n; ++s) {
            if (regions.region[s] == kNoRegion) continue;
            const int32_t left = grid.neighbor[s * 4 + 0];
            if (left >= 0 && regions.region[static_cast<size_t>(left)] != kNoRegion) {
                const size_t t = static_cast<size_t>(left);
                join(s * 4 + 0, t * 4 + 3);
                join(s * 4 + 1, t * 4 + 2);
            }
            const int32_t next = grid.neighbor[s * 4 + 1];
            if (next >= 0 && regions.region[static_cast<size_t>(next)] != kNoRegion) {
                const size_t t = static_cast<size_t>(next);
                join(s * 4 + 1, t * 4 + 0);
                join(s * 4 + 2, t * 4 + 3);
            }
        }
        // Roots are the smallest member, so they come up first.
        height.clear();
        std::vector<uint32_t> members;
        id_.resize(n * 4);
        for (size_t i = 0; i < parent_.size(); ++i) {
            if (regions.region[i / 4] == kNoRegion) continue;
            const size_t root = find(i);
            if (root == i) {
                id_[i] = static_cast<uint32_t>(height.size());
                height.push_back(0.0f);
                members.push_back(0);
            } else {
                id_[i] = id_[root];
            }
            height[id_[i]] += grid.surface[i / 4];
            ++members[id_[i]];
        }
        for (size_t i = 0; i < height.size(); ++i) height[i] /= static_cast<float>(members[i]);
    }

    uint32_t id(size_t span, int corner) const {
        return id_[span * 4 + static_cast<size_t>(corner)];
    }

private:
    size_t find(size_t i) {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }
    void join(size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent_[std::max(a, b)] = static_cast<uint32_t>(std::min(a, b));
    }

    std::vector<uint32_t> parent_;
    std::vector<uint32_t> id_;
};

// ─── Tracing ────────────────────────────────────────────────────────────────

std::vector<RawLoop> traceLoops(const SpanGrid& grid, const RegionMap& regions,
                                const Corners& corners) {
    auto across = [&](size_t s, int d) -> uint32_t {
        const int32_t t = grid.neighbor[s * 4 + static_cast<size_t>(d)];
        if (t < 0) return kWall;
        const uint32_t r = regions.region[static_cast<size_t>(t)];
        return r == kBorderRegion ? kBorderSide + static_cast<uint32_t>(d) : r;
    };

    std::vector<RawLoop> loops;
    std::vector<uint8_t> visited(grid.spanCount(), 0);  // a bit per side
    size_t c = 0;
    for (int z0 = 0; z0 < grid.depth; ++z0) {
        for (int x0 = 0; x0 < grid.width; ++x0, ++c) {
            for (uint32_t s0 = grid.first[c]; s0 < grid.first[c + 1]; ++s0) {
                const uint32_t region = regions.region[s0];
                if (region == kNoRegion || region == kBorderRegion) continue;
                for (int d0 = 0; d0 < 4; ++d0) {
                    if ((visited[s0] >> d0) & 1) continue;
                    if (across(s0, d0) == region) continue;
                    RawLoop loop;
                    loop.region = region;
                    size_t s = s0;
                    int d = d0, x = x0, z = z0;
                    while (!((visited[s] >> d) & 1)) {
                        visited[s] = static_cast<uint8_t>(visited[s] | (1 << d));
                        RawVertex p;
                        p.v.x = x + (d >= 2 ? 1 : 0);
                        p.v.z = z + (d == 1 || d == 2 ? 1 : 0);
                        p.v.corner = corners.id(s, d);
                        p.across = across(s, d);
                        loop.points.push_back(p);
                        // On to the next side with the region on the left.
                        d = (d + 1) & 3;
                        while (across(s, d) == region) {
                            x += kDirX[d];
                            z += kDirZ[d];
                            s = static_cast<size_t>(
                                grid.neighbor[s * 4 + static_cast<size_t>(d)]);
                            d = (d + 3) & 3;
                        }
                    }
                    loops.push_back(std::move(loop));
                }
            }
        }
    }
    return loops;
}

// ─── Simplification ─────────────────────────────────────────────────────────

bool before(const OutlineVertex& a, const OutlineVertex& b) {
    if (a.x != b.x) return a.x < b.x;
    if (a.z != b.z) return a.z < b.z;
    return a.corner < b.corner;
}

double squared(double v) { return v * v; }

double distanceToSegment2(const OutlineVertex& p, const OutlineVertex& a, const OutlineVertex& b) {
    const double dx = b.x - a.x, dz = b.z - a.z;
    const double px = p.x - a.x, pz = p.z - a.z;
    const double len2 = dx * dx + dz * dz;
    double t = len2 > 0 ? (px * dx + pz * dz) / len2 : 0.0;
    t = std::min(std::max(t, 0.0), 1.0);
    return squared(px - t * dx) + squared(pz - t * dz);
}

/// Picks the vertices of a raw loop that stay. Every decision depends only on
/// the chain between two fixed vertices, not on the direction it is walked in,
/// so both regions along it decide alike.
class Simplifier {
public:
    Simplifier(const RawLoop& loop, const std::vector<uint8_t>& fixed, const BuildParams& params)
        : raw_(loop.points), fixed_(fixed), params_(params), n_(static_cast<int>(raw_.size())) {}

    OutlineLoop run() {
        std::vector<int> anchors;
        for (int i = 0; i < n_; ++i)
            if (fixed_[at(i).corner]) anchors.push_back(i);
        if (anchors.empty()) {
            int lo = 0, hi = 0;
            for (int i = 1; i < n_; ++i) {
                if (before(at(i), at(lo))) lo = i;
                if (before(at(hi), at(i))) hi = i;
            }
            anchors = {std::min(lo, hi), std::max(lo, hi)};
        }
        keep_.clear();
        for (size_t k = 0; k < anchors.size(); ++k) {
            const int a = anchors[k];
            const int b = k + 1 < anchors.size() ? anchors[k + 1] : anchors[0] + n_;
            keep_.push_back(a);
            refine(a, b);
        }
        std::sort(keep_.begin(), keep_.end());
        OutlineLoop out;
        out.reserve(keep_.size());
        for (int i : keep_) out.push_back(at(i));
        // A chain that wrapped past the end sorts after everything else, which
        // is where it belongs in the cycle.
        return out;
    }

private:
    const OutlineVertex& at(int i) const { return raw_[static_cast<size_t>(i % n_)].v; }

    /// Keep what is needed between the kept vertices a < b.
    void refine(int a, int b) {
        const bool wall = raw_[static_cast<size_t>(a % n_)].across == kWall;
        const double maxError2 = squared(std::max(params_.maxEdgeError, 0.0f));
        stack_.assign(1, std::make_pair(a, b));
        while (!stack_.empty()) {
            const auto [i, j] = stack_.back();
            stack_.pop_back();
            if (j - i < 2) continue;
            const OutlineVertex &p = at(i), &q = at(j);
            int split = -1;
            if (samePlace(p, q)) {
                double best = -1;
                for (int k = i + 1; k < j; ++k) {
                    const double d2 = squared(at(k).x - p.x) + squared(at(k).z - p.z);
                    if (d2 > best || (d2 == best && before(at(k), at(split)))) {
                        best = d2;
                        split = k;
                    }
                }
            } else {
                const bool forward = before(p, q);
                const OutlineVertex &lo = forward ? p : q, &hi = forward ? q : p;
                double best = maxError2;
                for (int m = 1; m < j - i; ++m) {
                    const int k = forward ? i + m : j - m;
                    const double d2 = distanceToSegment2(at(k), lo, hi);
                    if (d2 > best) {
                        best = d2;
                        split = k;
                    }
                }
                // Long walls are cut so that polygons stay compact.
                if (split < 0 && wall && params_.maxEdgeCells > 0 &&
                    squared(q.x - p.x) + squared(q.z - p.z) >
                        squared(params_.maxEdgeCells))
                    split = i + (j - i) / 2;
            }
            if (split < 0) continue;
            keep_.push_back(split);
            stack_.push_back({i, split});
            stack_.push_back({split, j});
        }
    }

    const std::vector<RawVertex>& raw_;
    const std::vector<uint8_t>& fixed_;
    const BuildParams& params_;
    int n_;
    std::vector<int> keep_;
    std::vector<std::pair<int, int>> stack_;
};

// ─── Validation ─────────────────────────────────────────────────────────────

int64_t signedArea2(const OutlineLoop& loop) {
    int64_t sum = 0;
    for (size_t i = 0; i < loop.size(); ++i) {
        const OutlineVertex &a = loop[i], &b = loop[(i + 1) % loop.size()];
        sum += static_cast<int64_t>(a.z) * b.x - static_cast<int64_t>(a.x) * b.z;
    }
    return sum;
}

int sign(int64_t v) { return v > 0 ? 1 : v < 0 ? -1 : 0; }

bool inBox(const OutlineVertex& a, const OutlineVertex& b, const OutlineVertex& p) {
    return std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
           std::min(a.z, b.z) <= p.z && p.z <= std::max(a.z, b.z);
}

/// Do the closed segments a-b and c-d have a point in common?
bool touch(const OutlineVertex& a, const OutlineVertex& b, const OutlineVertex& c,
           const OutlineVertex& d) {
    if (std::max(a.x, b.x) < std::min(c.x, d.x) || std::max(c.x, d.x) < std::min(a.x, b.x) ||
        std::max(a.z, b.z) < std::min(c.z, d.z) || std::max(c.z, d.z) < std::min(a.z, b.z))
        return false;
    const int s1 = sign(turn(c, d, a)), s2 = sign(turn(c, d, b));
    const int s3 = sign(turn(a, b, c)), s4 = sign(turn(a, b, d));
    if (s1 != s2 && s3 != s4) return true;
    return (s1 == 0 && inBox(c, d, a)) || (s2 == 0 && inBox(c, d, b)) ||
           (s3 == 0 && inBox(a, b, c)) || (s4 == 0 && inBox(a, b, d));
}

/// A simple outer loop with simple, separate holes.
bool isSimple(const std::vector<OutlineLoop>& loops) {
    struct Edge { const OutlineVertex *a, *b; size_t loop, index; };
    std::vector<Edge> edges;
    for (size_t l = 0; l < loops.size(); ++l) {
        const OutlineLoop& loop = loops[l];
        if (loop.size() < 3) return false;
        for (size_t i = 0; i < loop.size(); ++i) {
            const OutlineVertex &a = loop[i], &b = loop[(i + 1) % loop.size()];
            if (samePlace(a, b)) return false;
            edges.push_back({&a, &b, l, i});
        }
    }
    for (size_t i = 0; i < edges.size(); ++i) {
        const Edge& e = edges[i];
        for (size_t j = i + 1; j < edges.size(); ++j) {
            const Edge& f = edges[j];
            if (e.loop == f.loop) {
                const size_t n = loops[e.loop].size();
                const bool eThenF = (e.index + 1) % n == f.index;
                const bool fThenE = (f.index + 1) % n == e.index;
                if (eThenF || fThenE) {
                    // Neighbours share one vertex; they must not fold back.
                    const OutlineVertex& p = eThenF ? *e.a : *f.a;
                    const OutlineVertex& q = eThenF ? *e.b : *f.b;
                    const OutlineVertex& r = eThenF ? *f.b : *e.b;
                    if (turn(p, q, r) == 0 &&
                        static_cast<int64_t>(p.x - q.x) * (r.x - q.x) +
                                static_cast<int64_t>(p.z - q.z) * (r.z - q.z) > 0)
                        return false;
                    continue;
                }
            }
            if (touch(*e.a, *e.b, *f.a, *f.b)) return false;
        }
    }
    return true;
}

} // namespace

void buildContours(const SpanGrid& grid, const RegionMap& regions, const BuildParams& params,
                   ContourSet& out) {
    out.outlines.clear();
    const Corners corners(grid, regions, out.cornerHeight);
    const std::vector<RawLoop> raw = traceLoops(grid, regions, corners);

    std::vector<std::vector<uint32_t>> loopsOf(static_cast<size_t>(regions.count) + 1);
    for (size_t l = 0; l < raw.size(); ++l)
        loopsOf[raw[l].region].push_back(static_cast<uint32_t>(l));

    // Vertices no outline may drop: where three sides meet, and where a region
    // touches itself.
    std::vector<uint8_t> fixed(out.cornerHeight.size(), 0);
    std::vector<uint32_t> seenBy(out.cornerHeight.size(), kNoRegion);
    for (uint32_t r = 1; r <= regions.count; ++r) {
        for (uint32_t l : loopsOf[r]) {
            const std::vector<RawVertex>& p = raw[l].points;
            for (size_t i = 0; i < p.size(); ++i) {
                const uint32_t corner = p[i].v.corner;
                if (seenBy[corner] == r || p[i].across != p[(i + p.size() - 1) % p.size()].across)
                    fixed[corner] = 1;
                seenBy[corner] = r;
            }
        }
    }
    auto keepExact = [&](uint32_t r) {
        for (uint32_t l : loopsOf[r]) {
            const std::vector<RawVertex>& p = raw[l].points;
            for (size_t i = 0; i < p.size(); ++i) {
                const RawVertex& prev = p[(i + p.size() - 1) % p.size()];
                const RawVertex& next = p[(i + 1) % p.size()];
                if (turn(prev.v, p[i].v, next.v) != 0 || samePlace(prev.v, next.v))
                    fixed[p[i].v.corner] = 1;
            }
        }
    };

    // Fixing the outline of one region adds vertices to its neighbours, so go
    // round until nothing changes; after a few rounds take everything exactly.
    std::vector<std::vector<OutlineLoop>> simplified(static_cast<size_t>(regions.count) + 1);
    std::vector<uint8_t> exact(static_cast<size_t>(regions.count) + 1, 0);
    for (int round = 0;; ++round) {
        bool changed = false;
        for (uint32_t r = 1; r <= regions.count; ++r) {
            std::vector<OutlineLoop>& loops = simplified[r];
            loops.clear();
            bool good = true;
            int outer = 0;
            for (uint32_t l : loopsOf[r]) {
                loops.push_back(Simplifier(raw[l], fixed, params).run());
                const int64_t area = signedArea2(loops.back());
                if (area == 0) good = false;
                if (area > 0) ++outer;
            }
            if (exact[r]) continue;
            if (outer != 1 || !good || !isSimple(loops)) {
                exact[r] = 1;
                keepExact(r);
                changed = true;
            }
        }
        if (!changed) break;
        if (round == 8) {
            for (uint32_t r = 1; r <= regions.count; ++r) {
                if (exact[r]) continue;
                exact[r] = 1;
                keepExact(r);
            }
        }
    }

    std::vector<uint8_t> areaOf(static_cast<size_t>(regions.count) + 1, kAreaNone);
    for (size_t s = 0; s < regions.region.size(); ++s)
        if (regions.region[s] != kNoRegion && regions.region[s] != kBorderRegion)
            areaOf[regions.region[s]] = grid.area[s];

    for (uint32_t r = 1; r <= regions.count; ++r) {
        RegionOutline outline;
        outline.region = r;
        outline.area = areaOf[r];
        for (OutlineLoop& loop : simplified[r]) {
            if (signedArea2(loop) > 0) outline.outer = std::move(loop);
            else outline.holes.push_back(std::move(loop));
        }
        if (outline.outer.size() >= 3) out.outlines.push_back(std::move(outline));
    }
}

} // namespace brogameagent::navmesh
