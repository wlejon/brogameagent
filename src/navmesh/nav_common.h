#pragma once
// Shared constants, build parameters and planar geometry for the navmesh.
//
// Coordinates: world space is y-up. The bake works in "cell space": x and z in
// cells and y in height voxels, all measured from BuildParams::origin. Cell
// space is global (a tile only looks at a window of it), so neighbouring tiles
// compute bit-identical values along their common edge.
//
// Orientation: outlines and polygons run counter-clockwise seen from above, so
// the interior is on the LEFT of every edge and turn(a, b, inside) > 0.
//
// Determinism: only +, -, *, /, sqrt, floor and ceil are used on floats, and the
// navmesh sources are compiled without floating-point contraction. The float
// helpers here have internal linkage so that a copy compiled with other flags
// elsewhere is never linked in their place.

#include <bromath/bromath.h>

#include <cmath>
#include <cstdint>

namespace brogameagent::navmesh {

using bromath::Vec3;

inline constexpr uint8_t kAreaNone = 0;       // not walkable
inline constexpr uint8_t kAreaWalkable = 63;  // the area of ordinary ground
inline constexpr int kAreaCount = 64;
inline constexpr int kMaxPolyVerts = 6;

// The four sides of a cell. Side d runs from corner d to corner d + 1, where
// the corners are (x, z), (x, z+1), (x+1, z+1), (x+1, z).
inline constexpr int kDirX[4] = {-1, 0, 1, 0};
inline constexpr int kDirZ[4] = {0, 1, 0, -1};

struct BuildParams {
    Vec3 origin;
    float cellSize = 0.25f;
    float cellHeight = 0.2f;
    int walkableHeight = 10;      // voxels of clearance
    int walkableClimb = 2;        // voxels
    int walkableRadius = 2;       // cells
    float maxSlopeDeg = 45.0f;
    int minRegionCells = 64;      // smaller disconnected islands are dropped
    int mergeRegionCells = 400;   // smaller regions join a neighbour
    int maxEdgeCells = 48;        // wall edges are split beyond this; 0 = never
    float maxEdgeError = 1.3f;    // outline simplification, cells
    int detailStep = 6;           // height sample spacing in cells; 0 = off
    float detailMaxError = 1.0f;  // height deviation, voxels
};

/// The cells a tile is built from: its own cells plus `border` more on each
/// side, which are looked at but not turned into polygons.
struct TileWindow {
    int x0 = 0, z0 = 0;  // global cell of local (0, 0)
    int width = 0, depth = 0;
    int border = 0;
};

/// World position of a point given in a window's local cell space.
[[maybe_unused]] static inline Vec3 toWorld(const BuildParams& p, const TileWindow& w,
                                            double x, double yVoxels, double z) {
    return {static_cast<float>(p.origin.x + (w.x0 + x) * static_cast<double>(p.cellSize)),
            static_cast<float>(p.origin.y + yVoxels * static_cast<double>(p.cellHeight)),
            static_cast<float>(p.origin.z + (w.z0 + z) * static_cast<double>(p.cellSize))};
}

/// Twice the signed area of (a, b, c) in the XZ plane; > 0 when c is left of
/// a -> b.
[[maybe_unused]] static inline double turnXZ(const Vec3& a, const Vec3& b, double cx, double cz) {
    return (static_cast<double>(b.z) - a.z) * (cx - a.x) -
           (static_cast<double>(b.x) - a.x) * (cz - a.z);
}

[[maybe_unused]] static inline float distance3(const Vec3& a, const Vec3& b) {
    const float x = b.x - a.x, y = b.y - a.y, z = b.z - a.z;
    return std::sqrt(x * x + y * y + z * z);
}

[[maybe_unused]] static inline Vec3 mix(const Vec3& a, const Vec3& b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

/// Sine and cosine from arithmetic alone, the same on every C library.
[[maybe_unused]] static inline void sinCos(double angle, double& s, double& c) {
    constexpr double kTwoPi = 6.283185307179586;
    const double a = angle - kTwoPi * std::floor(angle / kTwoPi + 0.5);
    const double a2 = a * a;
    double sinTerm = a, cosTerm = 1.0;
    s = a;
    c = 1.0;
    for (int k = 1; k <= 13; ++k) {
        cosTerm = -cosTerm * a2 / ((2.0 * k - 1.0) * (2.0 * k));
        sinTerm = -sinTerm * a2 / ((2.0 * k) * (2.0 * k + 1.0));
        c += cosTerm;
        s += sinTerm;
    }
}

} // namespace brogameagent::navmesh
