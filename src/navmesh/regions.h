#pragma once
// Partition of the walkable spans into regions whose outlines are planar.

#include "span_grid.h"

namespace brogameagent::navmesh {

inline constexpr uint32_t kNoRegion = 0;
inline constexpr uint32_t kBorderRegion = 0xffffffffu;  // the window's border cells

struct RegionMap {
    std::vector<uint32_t> region;  // per span: 1..count, kNoRegion or kBorderRegion
    uint32_t count = 0;
};

/// Watershed over the distance to the edge: regions grow from the middle of
/// open ground and meet where it is narrow. A region has one area, is connected
/// through cell sides, and never lies above or beside itself on another level.
/// `grid.neighbor` must be filled.
void buildRegions(const SpanGrid& grid, const TileWindow& window, const BuildParams& params,
                  RegionMap& out);

} // namespace brogameagent::navmesh
