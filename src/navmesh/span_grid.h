#pragma once
// Triangle soup -> grid of standable surfaces ("spans").

#include "nav_common.h"

#include <cstddef>
#include <vector>

namespace brogameagent::navmesh {

inline constexpr int32_t kOpenCeiling = 0x3fffffff;

/// A triangle in global cell space.
struct CellTriangle {
    float p[3][3];                  // x (cells), y (voxels), z (cells)
    float slopeX = 0, slopeZ = 0;   // surface rise per cell along x and z
    bool vertical = false;          // too steep for the slopes to mean anything
    float normalX = 0, normalZ = 0; // unnormalized
    float minX = 0, maxX = 0, minZ = 0, maxZ = 0;
    uint8_t area = kAreaNone;
};

/// The surfaces an agent can stand on, in columns over a grid of cells.
/// Column c = z * width + x holds spans first[c] .. first[c + 1], bottom up.
struct SpanGrid {
    int width = 0, depth = 0;
    std::vector<uint32_t> first;     // width * depth + 1
    std::vector<int32_t> floor;      // voxel height of the surface
    std::vector<int32_t> ceiling;    // underside of what is above, or kOpenCeiling
    std::vector<float> surface;      // unquantized surface height, in voxels
    std::vector<uint8_t> area;
    std::vector<int32_t> neighbor;   // 4 per span: the span walked to, or -1

    size_t spanCount() const { return floor.size(); }
};

/// Triangles in cell space, with their area: triAreas[i] (or kAreaWalkable when
/// triAreas is null) if the slope can be walked, else kAreaNone. Triangles
/// without area in 3D are left out.
std::vector<CellTriangle> prepareTriangles(const float* vertices, const uint32_t* indices,
                                           size_t indexCount, const BuildParams& params,
                                           const uint8_t* triAreas = nullptr);

/// Voxelize the listed triangles over the window and keep the surfaces an agent
/// of the given height, climb and radius can stand on. `neighbor` is left empty.
SpanGrid buildSpanGrid(const std::vector<CellTriangle>& triangles,
                       const std::vector<uint32_t>& list,
                       const TileWindow& window, const BuildParams& params);

/// Fill SpanGrid::neighbor. Links are mutual.
void linkNeighbors(SpanGrid& grid, const BuildParams& params);

/// Remove the spans whose area is kAreaNone. Drops `neighbor`.
void dropUnwalkable(SpanGrid& grid);

/// Distance of every span from the edge of the surface in half cells (2 per
/// straight step, 3 per diagonal). With splitAreas a change of area is an edge.
void edgeDistance(const SpanGrid& grid, bool splitAreas, std::vector<uint16_t>& dist);

} // namespace brogameagent::navmesh
