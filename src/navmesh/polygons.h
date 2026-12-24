#pragma once
// Region outlines -> convex polygons with neighbours.

#include "contours.h"

#include <array>

namespace brogameagent::navmesh {

// NavPoly/PolyMesh neighbour values: a polygon index of the same tile, or one
// of these.
inline constexpr uint32_t kNoNeighbor = 0xffffffffu;
inline constexpr uint32_t kTileSide = 0x80000000u;  // | side 0..3: the tile's edge

[[maybe_unused]] static inline bool isInnerNeighbor(uint32_t n) { return n < kTileSide; }
[[maybe_unused]] static inline bool isTileSide(uint32_t n) {
    return n >= kTileSide && n != kNoNeighbor;
}

struct PolyMesh {
    struct Poly {
        uint32_t vert[kMaxPolyVerts] = {};
        uint32_t neighbor[kMaxPolyVerts] = {};  // across the edge vert[i] -> vert[i + 1]
        uint8_t count = 0;
        uint8_t area = kAreaNone;
        uint32_t region = 0;
    };
    std::vector<OutlineVertex> verts;  // window cell corners
    std::vector<float> height;         // voxels, per vertex
    std::vector<Poly> polys;
};

/// Cut a closed ring of vertices (interior on the left; it may touch itself but
/// not cross) into triangles, shortest cuts first. False if part of the ring
/// could not be cut; `triangles` then holds the rest.
bool cutEars(const std::vector<OutlineVertex>& points, std::vector<uint32_t> ring,
             std::vector<std::array<uint32_t, 3>>& triangles);

void buildPolygons(const ContourSet& contours, const TileWindow& window, PolyMesh& out);

} // namespace brogameagent::navmesh
