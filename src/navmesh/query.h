#pragma once
// Searches over a NavData.

#include "nav_data.h"

#include <array>

namespace brogameagent::navmesh {

/// What a unit of distance costs in each area. An area that costs nothing or
/// less cannot be entered.
struct AreaCosts {
    std::array<float, kAreaCount> cost;

    AreaCosts() { cost.fill(1.0f); }
    float of(uint8_t area) const { return cost[area & (kAreaCount - 1)]; }
    bool passable(uint8_t area) const { return of(area) > 0.0f; }
};

struct PathPoint {
    Vec3 pos;
    bool linkStart = false;  // the way to the next point is an off-mesh link
};

struct PathResult {
    std::vector<PathPoint> points;
    bool partial = false;  // ends at the reachable point closest to the goal
};

struct RayResult {
    bool hit = false;
    float t = 1.0f;
    Vec3 normal;  // of the wall, towards the ray's origin
};

/// Holds the scratch memory of a search, so that repeated queries allocate
/// nothing. One query at a time.
class NavQuery {
public:
    /// A* over the polygons, then string pulling. Start and end are points on
    /// their polygons.
    PathResult findPath(const NavData& data, PolyRef startPoly, const Vec3& start,
                        PolyRef endPoly, const Vec3& end, const AreaCosts& costs);

    /// Walk from start towards end in a straight line; ends at the first edge
    /// with no polygon behind it.
    static RayResult raycast(const NavData& data, PolyRef startPoly, const Vec3& start,
                             const Vec3& end, const AreaCosts& costs);

    /// A point of the mesh, evenly distributed over its area.
    static bool randomPoint(const NavData& data, uint32_t seed, Vec3& out);

private:
    static constexpr uint32_t kNoNode = 0xffffffffu;

    // A polygon, or an off-mesh link in one direction.
    struct Node {
        Vec3 pos;               // where the path enters
        Vec3 left, right;       // the opening it enters through
        float g = 0;            // cost so far
        uint32_t parent = kNoNode;
        uint32_t stamp = 0;     // search that last touched it
        PolyRef ref;            // for a link: the polygon it leads to
        bool closed = false;
    };
    struct HeapEntry {
        float f;
        float g;                // stale unless equal to the node's
        uint32_t node;
    };

    void relax(uint32_t id, uint32_t parent, PolyRef ref, const Vec3& pos, const Vec3& left,
               const Vec3& right, float g, float h);
    void pullString(const NavData& data, uint32_t last, const Vec3& start, const Vec3& target,
                    std::vector<PathPoint>& out);

    std::vector<Node> nodes_;
    std::vector<HeapEntry> heap_;
    std::vector<uint32_t> visited_;
    std::vector<uint32_t> corridor_;
    uint32_t stamp_ = 0;
};

} // namespace brogameagent::navmesh
