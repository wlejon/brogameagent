#pragma once
// Spans of one window -> a navmesh tile.

#include "nav_data.h"

namespace brogameagent::navmesh {

/// Fill the tile's vertices, polygons and detail surfaces from a polygon mesh,
/// taking heights from the spans it came from.
void buildDetail(const PolyMesh& mesh, const SpanGrid& grid, const RegionMap& regions,
                 const TileWindow& window, const BuildParams& params, NavTile& out);

/// Regions, outlines, polygons and detail heights for the spans of a window.
/// Spans with area kAreaNone are left out. The tile is finished but not linked.
NavTile buildTile(SpanGrid grid, const TileWindow& window, const BuildParams& params);

} // namespace brogameagent::navmesh
