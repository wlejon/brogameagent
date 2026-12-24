#pragma once
// Region outlines, traced along cell sides and simplified.

#include "regions.h"

namespace brogameagent::navmesh {

struct OutlineVertex {
    int x = 0, z = 0;     // window cell corner
    uint32_t corner = 0;  // identity: equal exactly where surfaces really meet
};

/// Twice the signed area; > 0 when c is left of a -> b.
[[maybe_unused]] static inline int64_t turn(const OutlineVertex& a, const OutlineVertex& b,
                                            const OutlineVertex& c) {
    return static_cast<int64_t>(b.z - a.z) * (c.x - a.x) -
           static_cast<int64_t>(b.x - a.x) * (c.z - a.z);
}

[[maybe_unused]] static inline bool samePlace(const OutlineVertex& a, const OutlineVertex& b) {
    return a.x == b.x && a.z == b.z;
}

using OutlineLoop = std::vector<OutlineVertex>;

struct RegionOutline {
    uint32_t region = 0;
    uint8_t area = kAreaNone;
    OutlineLoop outer;
    std::vector<OutlineLoop> holes;  // run clockwise, the region still on the left
};

struct ContourSet {
    std::vector<RegionOutline> outlines;
    std::vector<float> cornerHeight;  // voxels, by OutlineVertex::corner
};

/// Two regions that share a side get the same vertices along it. Outlines are
/// simplified by at most params.maxEdgeError, except where that would make one
/// cross itself; such a region keeps its exact outline.
void buildContours(const SpanGrid& grid, const RegionMap& regions, const BuildParams& params,
                   ContourSet& out);

} // namespace brogameagent::navmesh
