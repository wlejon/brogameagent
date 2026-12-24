// Detail surfaces: each polygon gets a Delaunay triangulation of its corners
// plus the fewest height samples that keep it within detailMaxError of the
// voxelized ground.

#include "tile_builder.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace brogameagent::navmesh {

namespace {

constexpr int kMaxDetailVerts = 250;       // per polygon, corners included; fits uint8_t
constexpr int kMaxEdgeSamples = 16;
constexpr double kMinArea = 1e-6;          // cells squared, doubled

struct Sample {
    double x = 0, z = 0;
    float y = 0;
};

double cross(const Sample& a, const Sample& b, double x, double z) {
    return (b.z - a.z) * (x - a.x) - (b.x - a.x) * (z - a.z);
}
double cross(const Sample& a, const Sample& b, const Sample& c) { return cross(a, b, c.x, c.z); }

/// > 0 when d is inside the circle through the counter-clockwise a, b, c.
double inCircle(const Sample& a, const Sample& b, const Sample& c, const Sample& d) {
    const double ax = a.z - d.z, ay = a.x - d.x;
    const double bx = b.z - d.z, by = b.x - d.x;
    const double cx = c.z - d.z, cy = c.x - d.x;
    return (ax * ax + ay * ay) * (bx * cy - cx * by) -
           (bx * bx + by * by) * (ax * cy - cx * ay) +
           (cx * cx + cy * cy) * (ax * by - bx * ay);
}

// ─── Ground heights ─────────────────────────────────────────────────────────

class Ground {
public:
    Ground(const SpanGrid& grid, const RegionMap& regions, const BuildParams& params)
        : grid_(grid), regions_(regions), reach_(static_cast<float>(params.walkableHeight)) {}

    /// Height at the centre of a cell: the surface of the given region, or else
    /// the one nearest to `expected`. False when there is none near it.
    bool cell(int x, int z, uint32_t region, float expected, float& out) const {
        if (x < 0 || z < 0 || x >= grid_.width || z >= grid_.depth) return false;
        const size_t c = static_cast<size_t>(z) * static_cast<size_t>(grid_.width) +
                         static_cast<size_t>(x);
        float best = reach_;
        bool found = false;
        for (uint32_t s = grid_.first[c]; s < grid_.first[c + 1]; ++s) {
            if (region != kNoRegion && regions_.region[s] == region) {
                out = grid_.surface[s];
                return true;
            }
            const float d = std::fabs(grid_.surface[s] - expected);
            if (d < best) {
                best = d;
                out = grid_.surface[s];
                found = true;
            }
        }
        return found;
    }

    /// Height anywhere, interpolated between the cells around the point.
    float at(double x, double z, float expected) const {
        const double fx = std::floor(x - 0.5), fz = std::floor(z - 0.5);
        const double tx = x - 0.5 - fx, tz = z - 0.5 - fz;
        double sum = 0, weight = 0;
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                const double w = (i ? tx : 1.0 - tx) * (j ? tz : 1.0 - tz);
                float y = 0;
                if (w <= 0 || !cell(static_cast<int>(fx) + i, static_cast<int>(fz) + j,
                                    kNoRegion, expected, y))
                    continue;
                sum += w * y;
                weight += w;
            }
        }
        return weight > 1e-3 ? static_cast<float>(sum / weight) : expected;
    }

private:
    const SpanGrid& grid_;
    const RegionMap& regions_;
    float reach_;
};

// ─── One polygon's triangulation ────────────────────────────────────────────

class Surface {
public:
    std::vector<Sample> verts;
    std::vector<std::array<int, 3>> tris;
    std::vector<uint8_t> touched;  // per triangle: changed since clearTouched()

    void clear() {
        verts.clear();
        tris.clear();
        touched.clear();
    }

    void addTriangle(int a, int b, int c) {
        tris.push_back({a, b, c});
        touched.push_back(1);
    }

    /// Put vertex p on the outer edge a -> b.
    void splitEdge(int a, int b, int p) {
        int k = 0;
        const int t = findEdge(a, b, k);
        if (t < 0) return;
        const int c = tris[static_cast<size_t>(t)][static_cast<size_t>((k + 2) % 3)];
        set(t, a, p, c);
        addTriangle(p, b, c);
        legalize(c, a, p);
        legalize(b, c, p);
    }

    /// Put vertex p inside triangle t.
    void splitTriangle(int t, int p) {
        const std::array<int, 3> v = tris[static_cast<size_t>(t)];
        set(t, v[0], v[1], p);
        addTriangle(v[1], v[2], p);
        addTriangle(v[2], v[0], p);
        legalize(v[0], v[1], p);
        legalize(v[1], v[2], p);
        legalize(v[2], v[0], p);
    }

    /// The triangle (x, z) is in, or nearest to being in, and the height there.
    int locate(double x, double z, float& y) const {
        int best = -1;
        double bestInside = -std::numeric_limits<double>::max();
        for (size_t t = 0; t < tris.size(); ++t) {
            const Sample &a = verts[static_cast<size_t>(tris[t][0])],
                         &b = verts[static_cast<size_t>(tris[t][1])],
                         &c = verts[static_cast<size_t>(tris[t][2])];
            const double wa = cross(b, c, x, z), wb = cross(c, a, x, z), wc = cross(a, b, x, z);
            const double sum = wa + wb + wc;
            if (sum <= kMinArea) continue;
            const double inside = std::min({wa, wb, wc}) / sum;
            if (inside <= bestInside) continue;
            bestInside = inside;
            best = static_cast<int>(t);
            y = static_cast<float>((wa * a.y + wb * b.y + wc * c.y) / sum);
            if (inside >= 0) break;
        }
        return best;
    }

private:
    int findEdge(int a, int b, int& k) const {
        for (size_t t = 0; t < tris.size(); ++t)
            for (int i = 0; i < 3; ++i)
                if (tris[t][static_cast<size_t>(i)] == a &&
                    tris[t][static_cast<size_t>((i + 1) % 3)] == b) {
                    k = i;
                    return static_cast<int>(t);
                }
        return -1;
    }

    void set(int t, int a, int b, int c) {
        tris[static_cast<size_t>(t)] = {a, b, c};
        touched[static_cast<size_t>(t)] = 1;
    }

    /// Restore the Delaunay property across the edge a -> b of the triangle
    /// (a, b, p), and across the edges that changes in turn.
    void legalize(int a0, int b0, int p) {
        stack_.assign(1, std::make_pair(a0, b0));
        for (int flips = 0; !stack_.empty() && flips < 4096; ++flips) {
            const int a = stack_.back().first, b = stack_.back().second;
            stack_.pop_back();
            int k = 0, m = 0;
            const int t = findEdge(a, b, k);
            const int u = findEdge(b, a, m);
            if (t < 0 || u < 0) continue;
            if (tris[static_cast<size_t>(t)][static_cast<size_t>((k + 2) % 3)] != p) continue;
            const int d = tris[static_cast<size_t>(u)][static_cast<size_t>((m + 2) % 3)];
            const Sample &va = verts[static_cast<size_t>(a)], &vb = verts[static_cast<size_t>(b)],
                         &vp = verts[static_cast<size_t>(p)], &vd = verts[static_cast<size_t>(d)];
            if (cross(va, vb, vp) > kMinArea && inCircle(va, vb, vp, vd) <= 1e-7) continue;
            if (cross(va, vd, vp) <= kMinArea || cross(vd, vb, vp) <= kMinArea) continue;
            set(t, a, d, p);
            set(u, d, b, p);
            stack_.push_back(std::make_pair(a, d));
            stack_.push_back(std::make_pair(d, b));
        }
    }

    std::vector<std::pair<int, int>> stack_;
};

// ─── Sampling ───────────────────────────────────────────────────────────────

class DetailBuilder {
public:
    DetailBuilder(const PolyMesh& mesh, const Ground& ground, const TileWindow& window,
                  const BuildParams& params)
        : mesh_(mesh), ground_(ground), window_(window), params_(params) {}

    const Surface& build(const PolyMesh::Poly& poly) {
        surface_.clear();
        const int n = poly.count;
        points_.clear();
        ring_.clear();
        for (int i = 0; i < n; ++i) {
            const OutlineVertex& v = mesh_.verts[poly.vert[i]];
            surface_.verts.push_back({static_cast<double>(v.x), static_cast<double>(v.z),
                                      mesh_.height[poly.vert[i]]});
            points_.push_back(v);
            ring_.push_back(static_cast<uint32_t>(i));
        }
        cuts_.clear();
        cutEars(points_, ring_, cuts_);
        for (const auto& t : cuts_)
            surface_.addTriangle(static_cast<int>(t[0]), static_cast<int>(t[1]),
                                 static_cast<int>(t[2]));
        if (params_.detailStep > 0) {
            for (int i = 0; i < n; ++i) sampleEdge(poly, i);
            sampleInside(poly);
        }
        return surface_;
    }

private:
    /// Both polygons on an edge sample it from the same end and with the same
    /// expectations, so their surfaces meet.
    void sampleEdge(const PolyMesh::Poly& poly, int edge) {
        const int n = poly.count;
        const bool flip = poly.vert[edge] > poly.vert[(edge + 1) % n];
        const int from = flip ? (edge + 1) % n : edge, to = flip ? edge : (edge + 1) % n;
        const Sample a = surface_.verts[static_cast<size_t>(from)];
        const Sample b = surface_.verts[static_cast<size_t>(to)];
        const double dx = b.x - a.x, dz = b.z - a.z;
        const double length = std::sqrt(dx * dx + dz * dz);
        const int parts = std::min(static_cast<int>(std::ceil(length / params_.detailStep)),
                                   kMaxEdgeSamples);
        if (parts < 2) return;

        edge_.assign(1, a);
        for (int i = 1; i < parts; ++i) {
            const double t = static_cast<double>(i) / parts;
            Sample s;
            s.x = a.x + dx * t;
            s.z = a.z + dz * t;
            s.y = ground_.at(s.x, s.z, static_cast<float>(a.y + (b.y - a.y) * t));
            edge_.push_back(s);
        }
        edge_.push_back(b);

        kept_.clear();
        keepEdge(0, parts);
        std::sort(kept_.begin(), kept_.end());
        if (flip) std::reverse(kept_.begin(), kept_.end());
        int previous = edge;
        for (int i : kept_) {
            const int p = static_cast<int>(surface_.verts.size());
            surface_.verts.push_back(edge_[static_cast<size_t>(i)]);
            surface_.splitEdge(previous, (edge + 1) % n, p);
            previous = p;
        }
    }

    void keepEdge(int i, int j) {
        const float yi = edge_[static_cast<size_t>(i)].y, yj = edge_[static_cast<size_t>(j)].y;
        float worst = params_.detailMaxError;
        int split = -1;
        for (int k = i + 1; k < j; ++k) {
            const float line = yi + (yj - yi) * static_cast<float>(k - i) / static_cast<float>(j - i);
            const float error = std::fabs(edge_[static_cast<size_t>(k)].y - line);
            if (error > worst) {
                worst = error;
                split = k;
            }
        }
        if (split < 0) return;
        kept_.push_back(split);
        keepEdge(i, split);
        keepEdge(split, j);
    }

    void sampleInside(const PolyMesh::Poly& poly) {
        const int n = poly.count, step = params_.detailStep;
        int x0 = points_[0].x, x1 = x0, z0 = points_[0].z, z1 = z0;
        for (const OutlineVertex& v : points_) {
            x0 = std::min(x0, v.x);
            x1 = std::max(x1, v.x);
            z0 = std::min(z0, v.z);
            z1 = std::max(z1, v.z);
        }

        struct Candidate { Sample s; float error; int triangle; bool used; };
        std::vector<Candidate> candidates;
        for (int z = firstSample(z0, window_.z0, step); z < z1; z += step) {
            for (int x = firstSample(x0, window_.x0, step); x < x1; x += step) {
                Candidate c{};
                c.s.x = x + 0.5;
                c.s.z = z + 0.5;
                bool inside = true;
                for (int e = 0; e < n && inside; ++e) {
                    const Sample& a = surface_.verts[static_cast<size_t>(e)];
                    const Sample& b = surface_.verts[static_cast<size_t>((e + 1) % n)];
                    const double ex = b.x - a.x, ez = b.z - a.z;
                    inside = cross(a, b, c.s) > 0.5 * std::sqrt(ex * ex + ez * ez);
                }
                if (!inside) continue;
                float expected = 0;
                c.triangle = surface_.locate(c.s.x, c.s.z, expected);
                if (c.triangle < 0 || !ground_.cell(x, z, poly.region, expected, c.s.y)) continue;
                c.error = std::fabs(c.s.y - expected);
                candidates.push_back(c);
            }
        }

        while (static_cast<int>(surface_.verts.size()) < kMaxDetailVerts) {
            Candidate* worst = nullptr;
            for (Candidate& c : candidates)
                if (!c.used && c.error > params_.detailMaxError && (!worst || c.error > worst->error))
                    worst = &c;
            if (!worst) break;
            worst->used = true;
            std::fill(surface_.touched.begin(), surface_.touched.end(), static_cast<uint8_t>(0));
            const int p = static_cast<int>(surface_.verts.size());
            surface_.verts.push_back(worst->s);
            surface_.splitTriangle(worst->triangle, p);
            for (Candidate& c : candidates) {
                if (c.used || !surface_.touched[static_cast<size_t>(c.triangle)]) continue;
                float y = c.s.y;
                const int t = surface_.locate(c.s.x, c.s.z, y);
                if (t >= 0) c.triangle = t;
                c.error = std::fabs(c.s.y - y);
            }
        }
    }

    /// First local cell >= from on the global sampling lattice.
    static int firstSample(int from, int windowOrigin, int step) {
        const int phase = ((from + windowOrigin - step / 2) % step + step) % step;
        return phase == 0 ? from : from + step - phase;
    }

    const PolyMesh& mesh_;
    const Ground& ground_;
    const TileWindow& window_;
    const BuildParams& params_;
    Surface surface_;
    std::vector<OutlineVertex> points_;
    std::vector<uint32_t> ring_;
    std::vector<std::array<uint32_t, 3>> cuts_;
    std::vector<Sample> edge_;
    std::vector<int> kept_;
};

} // namespace

void buildDetail(const PolyMesh& mesh, const SpanGrid& grid, const RegionMap& regions,
                 const TileWindow& window, const BuildParams& params, NavTile& out) {
    out.verts.clear();
    out.polys.clear();
    out.detailVerts.clear();
    out.detailTris.clear();
    out.verts.reserve(mesh.verts.size());
    for (size_t i = 0; i < mesh.verts.size(); ++i)
        out.verts.push_back(
            toWorld(params, window, mesh.verts[i].x, mesh.height[i], mesh.verts[i].z));

    const Ground ground(grid, regions, params);
    DetailBuilder builder(mesh, ground, window, params);
    out.polys.reserve(mesh.polys.size());
    for (const PolyMesh::Poly& source : mesh.polys) {
        const Surface& surface = builder.build(source);
        NavPoly poly;
        poly.vertCount = source.count;
        poly.area = source.area;
        for (int i = 0; i < kMaxPolyVerts; ++i) {
            poly.vert[i] = source.vert[i];
            poly.neighbor[i] = i < source.count ? source.neighbor[i] : kNoNeighbor;
        }
        poly.detailVertFirst = static_cast<uint32_t>(out.detailVerts.size());
        poly.detailVertCount = static_cast<uint16_t>(surface.verts.size() - source.count);
        for (size_t i = source.count; i < surface.verts.size(); ++i)
            out.detailVerts.push_back(toWorld(params, window, surface.verts[i].x,
                                              surface.verts[i].y, surface.verts[i].z));
        poly.detailTriFirst = static_cast<uint32_t>(out.detailTris.size());
        poly.detailTriCount = static_cast<uint16_t>(surface.tris.size());
        for (const auto& t : surface.tris) {
            DetailTri tri;
            for (size_t k = 0; k < 3; ++k) tri.v[k] = static_cast<uint8_t>(t[k]);
            out.detailTris.push_back(tri);
        }
        out.polys.push_back(poly);
    }
}

} // namespace brogameagent::navmesh
