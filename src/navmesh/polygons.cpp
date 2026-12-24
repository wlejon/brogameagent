#include "polygons.h"

#include <algorithm>
#include <utility>

namespace brogameagent::navmesh {

namespace {

using Triangle = std::array<uint32_t, 3>;

int64_t length2(const OutlineVertex& a, const OutlineVertex& b) {
    const int64_t x = b.x - a.x, z = b.z - a.z;
    return x * x + z * z;
}

// ─── Holes ──────────────────────────────────────────────────────────────────

/// Does the direction v -> q leave v into the interior, between the ring's
/// edges prev -> v and v -> next?
bool pointsInside(const OutlineVertex& prev, const OutlineVertex& v, const OutlineVertex& next,
                  const OutlineVertex& q) {
    if (turn(v, next, prev) >= 0) return turn(v, q, prev) > 0 && turn(q, v, next) > 0;
    return !(turn(v, q, next) >= 0 && turn(q, v, prev) >= 0);
}

bool onSegment(const OutlineVertex& a, const OutlineVertex& b, const OutlineVertex& p) {
    return turn(a, b, p) == 0 && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
           std::min(a.z, b.z) <= p.z && p.z <= std::max(a.z, b.z);
}

/// Does any edge of the loop get in the way of the cut a -> b? Edges that end
/// at a or b only do when they run along the cut.
template <typename VertexAt>
bool blocksCut(size_t count, const VertexAt& at, const OutlineVertex& a, const OutlineVertex& b) {
    for (size_t i = 0; i < count; ++i) {
        const OutlineVertex &p = at(i), &q = at((i + 1) % count);
        if (!samePlace(p, a) && !samePlace(p, b) && onSegment(a, b, p)) return true;
        if (samePlace(p, a) || samePlace(p, b) || samePlace(q, a) || samePlace(q, b)) {
            if (onSegment(p, q, a) && onSegment(p, q, b)) return true;
            continue;
        }
        const int64_t s1 = turn(a, b, p), s2 = turn(a, b, q);
        const int64_t s3 = turn(p, q, a), s4 = turn(p, q, b);
        if (((s1 > 0) != (s2 > 0) || s1 == 0 || s2 == 0) &&
            ((s3 > 0) != (s4 > 0) || s3 == 0 || s4 == 0)) {
            // Collinear edges apart from the cut do not block it.
            if (s1 == 0 && s2 == 0) {
                if (onSegment(p, q, a) || onSegment(p, q, b)) return true;
                continue;
            }
            return true;
        }
    }
    return false;
}

size_t leftmost(const OutlineLoop& loop) {
    size_t best = 0;
    for (size_t i = 1; i < loop.size(); ++i)
        if (loop[i].x < loop[best].x || (loop[i].x == loop[best].x && loop[i].z < loop[best].z))
            best = i;
    return best;
}

/// Join the holes to the outer loop by cuts, leaving one ring over `points`.
bool joinHoles(const RegionOutline& outline, std::vector<OutlineVertex>& points,
               std::vector<uint32_t>& ring) {
    points = outline.outer;
    ring.resize(points.size());
    for (size_t i = 0; i < ring.size(); ++i) ring[i] = static_cast<uint32_t>(i);

    std::vector<const OutlineLoop*> holes;
    for (const OutlineLoop& h : outline.holes)
        if (h.size() >= 3) holes.push_back(&h);
    std::sort(holes.begin(), holes.end(), [](const OutlineLoop* a, const OutlineLoop* b) {
        const OutlineVertex &p = (*a)[leftmost(*a)], &q = (*b)[leftmost(*b)];
        if (p.x != q.x) return p.x < q.x;
        if (p.z != q.z) return p.z < q.z;
        return p.corner < q.corner;
    });

    for (size_t h = 0; h < holes.size(); ++h) {
        const OutlineLoop& hole = *holes[h];
        const size_t first = leftmost(hole);
        size_t bestRing = 0, bestHole = 0;
        int64_t best = -1;
        // The leftmost vertex always sees the ring; the others are for outlines
        // that touch themselves.
        for (size_t k = 0; k < hole.size() && best < 0; ++k) {
            const size_t hi = (first + k) % hole.size();
            const OutlineVertex& from = hole[hi];
            const OutlineVertex& holePrev = hole[(hi + hole.size() - 1) % hole.size()];
            const OutlineVertex& holeNext = hole[(hi + 1) % hole.size()];
            for (size_t i = 0; i < ring.size(); ++i) {
                const OutlineVertex& to = points[ring[i]];
                const int64_t d = length2(from, to);
                if (best >= 0 && d >= best) continue;
                const OutlineVertex& prev = points[ring[(i + ring.size() - 1) % ring.size()]];
                const OutlineVertex& next = points[ring[(i + 1) % ring.size()]];
                if (!pointsInside(prev, to, next, from)) continue;
                if (!pointsInside(holePrev, from, holeNext, to)) continue;
                if (blocksCut(ring.size(), [&](size_t j) -> const OutlineVertex& {
                        return points[ring[j]];
                    }, from, to))
                    continue;
                bool blocked = false;
                for (size_t o = h; o < holes.size() && !blocked; ++o)
                    blocked = blocksCut(holes[o]->size(), [&](size_t j) -> const OutlineVertex& {
                        return (*holes[o])[j];
                    }, from, to);
                if (blocked) continue;
                best = d;
                bestRing = i;
                bestHole = hi;
            }
        }
        if (best < 0) return false;
        const uint32_t base = static_cast<uint32_t>(points.size());
        points.insert(points.end(), hole.begin(), hole.end());
        std::vector<uint32_t> joined(ring.begin(),
                                     ring.begin() + static_cast<std::ptrdiff_t>(bestRing) + 1);
        joined.reserve(ring.size() + hole.size() + 2);
        for (size_t k = 0; k <= hole.size(); ++k)
            joined.push_back(base + static_cast<uint32_t>((bestHole + k) % hole.size()));
        joined.insert(joined.end(), ring.begin() + static_cast<std::ptrdiff_t>(bestRing),
                      ring.end());
        ring.swap(joined);
    }
    return true;
}

// ─── Merging triangles into convex polygons ─────────────────────────────────

struct Convex {
    uint32_t vert[kMaxPolyVerts];
    int count = 0;
};

struct Diagonal {
    int64_t length;
    uint32_t a, b;          // vertices, in the direction of polyA
    uint32_t polyA, polyB;
};

int edgeIndex(const Convex& p, uint32_t a, uint32_t b) {
    for (int i = 0; i < p.count; ++i)
        if (p.vert[i] == a && p.vert[(i + 1) % p.count] == b) return i;
    return -1;
}

/// Join q to p over p's edge a -> b if the result is convex and small enough.
bool joinConvex(const std::vector<OutlineVertex>& verts, Convex& p, const Convex& q,
                uint32_t a, uint32_t b) {
    if (p.count + q.count - 2 > kMaxPolyVerts) return false;
    const int i = edgeIndex(p, a, b), j = edgeIndex(q, b, a);
    if (i < 0 || j < 0) return false;
    Convex out;
    for (int k = 1; k < p.count; ++k) out.vert[out.count++] = p.vert[(i + k) % p.count];
    const int atA = out.count;
    for (int k = 1; k < q.count; ++k) out.vert[out.count++] = q.vert[(j + k) % q.count];
    auto convexAt = [&](int k) {
        return turn(verts[out.vert[(k + out.count - 1) % out.count]], verts[out.vert[k]],
                    verts[out.vert[(k + 1) % out.count]]) >= 0;
    };
    if (!convexAt(0) || !convexAt(atA)) return false;
    p = out;
    return true;
}

void mergeTriangles(const std::vector<OutlineVertex>& verts, std::vector<Convex>& polys) {
    struct Side { uint64_t key; uint32_t a, b, poly; };
    std::vector<Side> sides;
    for (uint32_t t = 0; t < polys.size(); ++t) {
        for (int i = 0; i < polys[t].count; ++i) {
            const uint32_t a = polys[t].vert[i], b = polys[t].vert[(i + 1) % polys[t].count];
            sides.push_back({(static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b),
                             a, b, t});
        }
    }
    std::sort(sides.begin(), sides.end(), [](const Side& x, const Side& y) {
        if (x.key != y.key) return x.key < y.key;
        if (x.a != y.a) return x.a < y.a;
        return x.poly < y.poly;
    });
    std::vector<Diagonal> diagonals;
    for (size_t i = 0; i + 1 < sides.size(); ++i) {
        const Side &s = sides[i], &t = sides[i + 1];
        if (s.key != t.key || s.a == t.a) continue;
        diagonals.push_back({length2(verts[s.a], verts[s.b]), s.a, s.b, s.poly, t.poly});
        ++i;
    }
    std::sort(diagonals.begin(), diagonals.end(), [](const Diagonal& x, const Diagonal& y) {
        if (x.length != y.length) return x.length > y.length;
        if (x.a != y.a) return x.a < y.a;
        return x.b < y.b;
    });

    std::vector<uint32_t> owner(polys.size());
    for (uint32_t i = 0; i < owner.size(); ++i) owner[i] = i;
    auto find = [&](uint32_t i) {
        while (owner[i] != i) i = owner[i];
        return i;
    };
    for (bool merged = true; merged;) {
        merged = false;
        for (const Diagonal& d : diagonals) {
            const uint32_t p = find(d.polyA), q = find(d.polyB);
            if (p == q || !joinConvex(verts, polys[p], polys[q], d.a, d.b)) continue;
            polys[q].count = 0;
            owner[q] = p;
            merged = true;
        }
    }
    polys.erase(std::remove_if(polys.begin(), polys.end(),
                               [](const Convex& c) { return c.count == 0; }),
                polys.end());
}

// ─── Neighbours ─────────────────────────────────────────────────────────────

void findNeighbors(const TileWindow& window, PolyMesh& mesh) {
    struct Side { uint64_t key; uint32_t from, poly, edge; };
    std::vector<Side> sides;
    const int x0 = window.border, x1 = window.width - window.border;
    const int z0 = window.border, z1 = window.depth - window.border;
    for (uint32_t p = 0; p < mesh.polys.size(); ++p) {
        PolyMesh::Poly& poly = mesh.polys[p];
        for (uint32_t e = 0; e < poly.count; ++e) {
            const uint32_t a = poly.vert[e], b = poly.vert[(e + 1u) % poly.count];
            poly.neighbor[e] = kNoNeighbor;
            if (window.border > 0) {
                const OutlineVertex &v = mesh.verts[a], &w = mesh.verts[b];
                if (v.x == x0 && w.x == x0) poly.neighbor[e] = kTileSide | 0u;
                else if (v.z == z1 && w.z == z1) poly.neighbor[e] = kTileSide | 1u;
                else if (v.x == x1 && w.x == x1) poly.neighbor[e] = kTileSide | 2u;
                else if (v.z == z0 && w.z == z0) poly.neighbor[e] = kTileSide | 3u;
                if (poly.neighbor[e] != kNoNeighbor) continue;
            }
            sides.push_back({(static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b),
                             a, p, e});
        }
    }
    std::sort(sides.begin(), sides.end(), [](const Side& x, const Side& y) {
        if (x.key != y.key) return x.key < y.key;
        if (x.from != y.from) return x.from < y.from;
        return x.poly < y.poly;
    });
    for (size_t i = 0; i + 1 < sides.size(); ++i) {
        const Side &s = sides[i], &t = sides[i + 1];
        if (s.key != t.key || s.from == t.from) continue;
        mesh.polys[s.poly].neighbor[s.edge] = t.poly;
        mesh.polys[t.poly].neighbor[t.edge] = s.poly;
        ++i;
    }
}

} // namespace

bool cutEars(const std::vector<OutlineVertex>& points, std::vector<uint32_t> ring,
             std::vector<Triangle>& triangles) {
    std::vector<uint8_t> ear;
    auto at = [&](size_t i) -> const OutlineVertex& { return points[ring[i]]; };
    auto isEar = [&](size_t i) {
        const size_t n = ring.size();
        const OutlineVertex &p = at((i + n - 1) % n), &c = at(i), &q = at((i + 1) % n);
        if (turn(p, c, q) <= 0) return false;
        for (size_t k = 0; k < n; ++k) {
            const OutlineVertex& v = at(k);
            if (samePlace(v, p) || samePlace(v, c) || samePlace(v, q)) continue;
            if (turn(p, c, v) >= 0 && turn(c, q, v) >= 0 && turn(q, p, v) >= 0) return false;
        }
        return true;
    };
    auto testAll = [&] {
        ear.resize(ring.size());
        for (size_t i = 0; i < ring.size(); ++i) ear[i] = isEar(i) ? 1 : 0;
    };
    // A vertex whose two neighbours are in one place encloses nothing.
    auto dropSpikes = [&] {
        bool dropped = false;
        for (size_t i = 0; ring.size() >= 3 && i < ring.size();) {
            const size_t n = ring.size();
            if (!samePlace(at((i + n - 1) % n), at((i + 1) % n))) {
                ++i;
                continue;
            }
            const size_t next = (i + 1) % n;
            ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(std::max(i, next)));
            ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(std::min(i, next)));
            dropped = true;
            i = 0;
        }
        return dropped;
    };

    testAll();
    while (ring.size() > 3) {
        const size_t n = ring.size();
        size_t best = n;
        for (int attempt = 0; attempt < 2 && best == n; ++attempt) {
            if (attempt == 1) testAll();  // cuts since the last test may have cleared some
            int64_t bestLength = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!ear[i]) continue;
                const int64_t d = length2(at((i + n - 1) % n), at((i + 1) % n));
                if (best == n || d < bestLength) {
                    best = i;
                    bestLength = d;
                }
            }
        }
        if (best == n) return false;
        triangles.push_back({ring[(best + n - 1) % n], ring[best], ring[(best + 1) % n]});
        ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(best));
        ear.erase(ear.begin() + static_cast<std::ptrdiff_t>(best));
        if (dropSpikes()) {
            testAll();
        } else {
            const size_t m = ring.size();
            const size_t before = (best + m - 1) % m, after = best % m;
            ear[before] = isEar(before) ? 1 : 0;
            ear[after] = isEar(after) ? 1 : 0;
        }
    }
    if (ring.size() == 3 && turn(at(0), at(1), at(2)) > 0)
        triangles.push_back({ring[0], ring[1], ring[2]});
    return true;
}

void buildPolygons(const ContourSet& contours, const TileWindow& window, PolyMesh& out) {
    out.verts.clear();
    out.height.clear();
    out.polys.clear();

    std::vector<uint32_t> vertexOf(contours.cornerHeight.size(), kNoNeighbor);
    std::vector<OutlineVertex> points;
    std::vector<uint32_t> ring;
    std::vector<Triangle> triangles;
    std::vector<Convex> polys;
    for (const RegionOutline& outline : contours.outlines) {
        // Better no ground than ground across a hole.
        if (!joinHoles(outline, points, ring)) continue;
        triangles.clear();
        cutEars(points, ring, triangles);

        polys.clear();
        for (const Triangle& t : triangles) {
            Convex c;
            for (uint32_t index : t) {
                const OutlineVertex& v = points[index];
                uint32_t& id = vertexOf[v.corner];
                if (id == kNoNeighbor) {
                    id = static_cast<uint32_t>(out.verts.size());
                    out.verts.push_back(v);
                    out.height.push_back(contours.cornerHeight[v.corner]);
                }
                c.vert[c.count++] = id;
            }
            polys.push_back(c);
        }
        mergeTriangles(out.verts, polys);

        for (const Convex& c : polys) {
            PolyMesh::Poly poly;
            for (int i = 0; i < c.count; ++i) poly.vert[i] = c.vert[i];
            poly.count = static_cast<uint8_t>(c.count);
            poly.area = outline.area;
            poly.region = outline.region;
            out.polys.push_back(poly);
        }
    }
    findNeighbors(window, out);
}

} // namespace brogameagent::navmesh
