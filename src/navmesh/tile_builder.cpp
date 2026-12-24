#include "tile_builder.h"

namespace brogameagent::navmesh {

NavTile buildTile(SpanGrid grid, const TileWindow& window, const BuildParams& params) {
    NavTile tile;
    dropUnwalkable(grid);
    if (grid.spanCount() == 0) return tile;
    linkNeighbors(grid, params);

    RegionMap regions;
    buildRegions(grid, window, params, regions);
    ContourSet contours;
    buildContours(grid, regions, params, contours);
    PolyMesh mesh;
    buildPolygons(contours, window, mesh);
    buildDetail(mesh, grid, regions, window, params, tile);
    finishTile(tile);
    return tile;
}

} // namespace brogameagent::navmesh
