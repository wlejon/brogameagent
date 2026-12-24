#pragma once
// Runtime obstacles: shapes that take away the surfaces they stand on.

#include "span_grid.h"

namespace brogameagent::navmesh {

/// An obstacle in global cell space. It removes every cell its footprint
/// touches, for surfaces between yMin and yMax.
struct ObstacleShape {
    enum class Kind : uint8_t { Cylinder, Box, OrientedBox };

    Kind kind = Kind::Box;
    int cellMinX = 0, cellMinZ = 0, cellMaxX = -1, cellMaxZ = -1;  // inclusive
    double centerX = 0, centerZ = 0;
    double radius = 0;
    double halfX = 0, halfZ = 0;
    double cosYaw = 1, sinYaw = 0;
    double yMin = 0, yMax = 0;  // voxels
};

ObstacleShape makeCylinder(const BuildParams& params, Vec3 base, float radius, float height);
ObstacleShape makeBox(const BuildParams& params, Vec3 bmin, Vec3 bmax);
ObstacleShape makeOrientedBox(const BuildParams& params, Vec3 center, Vec3 halfExtents,
                              float yawRadians);

/// Set the area of the surfaces the obstacle covers to kAreaNone.
void carveObstacle(SpanGrid& grid, const TileWindow& window, const ObstacleShape& shape);

} // namespace brogameagent::navmesh
