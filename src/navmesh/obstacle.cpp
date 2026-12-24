#include "obstacle.h"

#include <algorithm>

namespace brogameagent::navmesh {

namespace {

int toCell(double v) {
    return static_cast<int>(std::min(std::max(v, -1.0e9), 1.0e9));
}

void setCells(ObstacleShape& s, double minX, double minZ, double maxX, double maxZ) {
    s.cellMinX = toCell(std::floor(minX));
    s.cellMinZ = toCell(std::floor(minZ));
    s.cellMaxX = std::max(s.cellMinX, toCell(std::ceil(maxX)) - 1);
    s.cellMaxZ = std::max(s.cellMinZ, toCell(std::ceil(maxZ)) - 1);
}

/// Surfaces a little below the base count too, so that an obstacle placed on
/// the ground still catches it when the ground undulates.
void setHeights(ObstacleShape& s, const BuildParams& p, double y0, double y1) {
    const double slop = std::max(p.walkableClimb, 1);
    s.yMin = (y0 - p.origin.y) / p.cellHeight - slop;
    s.yMax = (y1 - p.origin.y) / p.cellHeight;
}

} // namespace

ObstacleShape makeCylinder(const BuildParams& p, Vec3 base, float radius, float height) {
    ObstacleShape s;
    s.kind = ObstacleShape::Kind::Cylinder;
    s.centerX = (static_cast<double>(base.x) - p.origin.x) / p.cellSize;
    s.centerZ = (static_cast<double>(base.z) - p.origin.z) / p.cellSize;
    s.radius = std::max(0.0, static_cast<double>(radius)) / p.cellSize;
    setCells(s, s.centerX - s.radius, s.centerZ - s.radius,
             s.centerX + s.radius, s.centerZ + s.radius);
    setHeights(s, p, base.y, static_cast<double>(base.y) + height);
    return s;
}

ObstacleShape makeBox(const BuildParams& p, Vec3 bmin, Vec3 bmax) {
    ObstacleShape s;
    s.kind = ObstacleShape::Kind::Box;
    setCells(s, (static_cast<double>(std::min(bmin.x, bmax.x)) - p.origin.x) / p.cellSize,
             (static_cast<double>(std::min(bmin.z, bmax.z)) - p.origin.z) / p.cellSize,
             (static_cast<double>(std::max(bmin.x, bmax.x)) - p.origin.x) / p.cellSize,
             (static_cast<double>(std::max(bmin.z, bmax.z)) - p.origin.z) / p.cellSize);
    setHeights(s, p, std::min(bmin.y, bmax.y), std::max(bmin.y, bmax.y));
    return s;
}

ObstacleShape makeOrientedBox(const BuildParams& p, Vec3 center, Vec3 halfExtents,
                              float yawRadians) {
    ObstacleShape s;
    s.kind = ObstacleShape::Kind::OrientedBox;
    sinCos(yawRadians, s.sinYaw, s.cosYaw);
    s.centerX = (static_cast<double>(center.x) - p.origin.x) / p.cellSize;
    s.centerZ = (static_cast<double>(center.z) - p.origin.z) / p.cellSize;
    s.halfX = std::fabs(static_cast<double>(halfExtents.x)) / p.cellSize;
    s.halfZ = std::fabs(static_cast<double>(halfExtents.z)) / p.cellSize;
    const double c = std::fabs(s.cosYaw), n = std::fabs(s.sinYaw);
    const double ex = c * s.halfX + n * s.halfZ;
    const double ez = n * s.halfX + c * s.halfZ;
    setCells(s, s.centerX - ex, s.centerZ - ez, s.centerX + ex, s.centerZ + ez);
    const double hy = std::fabs(static_cast<double>(halfExtents.y));
    setHeights(s, p, center.y - hy, center.y + hy);
    return s;
}

void carveObstacle(SpanGrid& grid, const TileWindow& window, const ObstacleShape& shape) {
    const int x0 = std::max(shape.cellMinX - window.x0, 0);
    const int z0 = std::max(shape.cellMinZ - window.z0, 0);
    const int x1 = std::min(shape.cellMaxX - window.x0, window.width - 1);
    const int z1 = std::min(shape.cellMaxZ - window.z0, window.depth - 1);
    // Half the extent of a unit cell along the box's own axes.
    const double cellReach = 0.5 * (std::fabs(shape.cosYaw) + std::fabs(shape.sinYaw));

    for (int z = z0; z <= z1; ++z) {
        for (int x = x0; x <= x1; ++x) {
            const double dx = window.x0 + x + 0.5 - shape.centerX;
            const double dz = window.z0 + z + 0.5 - shape.centerZ;
            if (shape.kind == ObstacleShape::Kind::Cylinder) {
                const double nx = std::max(std::fabs(dx) - 0.5, 0.0);
                const double nz = std::max(std::fabs(dz) - 0.5, 0.0);
                if (nx * nx + nz * nz >= shape.radius * shape.radius) continue;
            } else if (shape.kind == ObstacleShape::Kind::OrientedBox) {
                const double lx = shape.cosYaw * dx - shape.sinYaw * dz;
                const double lz = shape.sinYaw * dx + shape.cosYaw * dz;
                if (std::fabs(lx) >= shape.halfX + cellReach ||
                    std::fabs(lz) >= shape.halfZ + cellReach) continue;
            }
            const size_t c = static_cast<size_t>(z) * static_cast<size_t>(grid.width) +
                             static_cast<size_t>(x);
            for (uint32_t s = grid.first[c]; s < grid.first[c + 1]; ++s)
                if (grid.surface[s] >= shape.yMin && grid.surface[s] <= shape.yMax)
                    grid.area[s] = kAreaNone;
        }
    }
}

} // namespace brogameagent::navmesh
