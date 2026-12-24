#pragma once
// The baked navmesh: tiles of convex polygons with detail heights, the links
// between them, and the geometric lookups queries are made of.

#include "polygons.h"

namespace brogameagent::navmesh {

struct PolyRef {
    uint32_t tile = kNoNeighbor;
    uint32_t poly = 0;

    bool valid() const { return tile != kNoNeighbor; }
    bool operator==(const PolyRef& o) const { return tile == o.tile && poly == o.poly; }
};

struct NavPoly {
    uint32_t vert[kMaxPolyVerts] = {};      // into NavTile::verts
    uint32_t neighbor[kMaxPolyVerts] = {};  // see kNoNeighbor and kTileSide
    uint32_t detailVertFirst = 0;           // into NavTile::detailVerts
    uint32_t detailTriFirst = 0;            // into NavTile::detailTris
    uint16_t detailVertCount = 0;
    uint16_t detailTriCount = 0;
    uint8_t vertCount = 0;
    uint8_t area = kAreaNone;
    // Derived by finishTile() and linkTile().
    uint32_t linkFirst = 0, linkCount = 0;  // into NavTile::links
    float areaXZ = 0;
};

/// A triangle of a polygon's detail surface: indices below vertCount are the
/// polygon's own vertices, the others its detail vertices.
struct DetailTri {
    uint8_t v[3] = {};
};

/// A stretch of a polygon edge on the tile's side that a polygon of the next
/// tile lies across from, as parameters along the edge.
struct TileLink {
    uint32_t edge = 0;
    PolyRef target;
    float t0 = 0, t1 = 1;
};

/// Bounding volumes in depth-first order. `skip` is the node after the subtree.
struct BoundsNode {
    Vec3 bmin, bmax;
    uint32_t skip = 0;
    int32_t poly = -1;  // >= 0 on leaves
};

struct NavTile {
    std::vector<Vec3> verts;
    std::vector<NavPoly> polys;
    std::vector<Vec3> detailVerts;
    std::vector<DetailTri> detailTris;
    // Derived.
    std::vector<BoundsNode> bounds;
    std::vector<TileLink> links;  // grouped by polygon
    uint32_t firstId = 0;         // id of polygon 0 among all polygons
};

/// A point-to-point shortcut between two polygons.
struct OffMeshLink {
    Vec3 start, end;
    float radius = 0.5f;
    uint8_t area = kAreaWalkable;
    bool bidirectional = true;
    uint32_t userId = 0;
    PolyRef startPoly, endPoly;
};

struct LinkEntry {
    uint32_t polyId;
    uint32_t entry;  // link index * 2, + 1 when entered at its end
};

struct NavData {
    BuildParams params;
    Vec3 bmin, bmax;                // bounds of the baked geometry
    int tilesX = 1, tilesZ = 1;
    int tileCells = 0;              // cells along a tile's side; 0 = one tile holds it all
    std::vector<NavTile> tiles;     // row by row, tilesX to a row
    std::vector<OffMeshLink> links;
    // Derived by renumber() and indexLinks().
    uint32_t polyTotal = 0;
    std::vector<LinkEntry> linkEntries;  // sorted by polyId

    const NavTile& tileOf(PolyRef r) const { return tiles[r.tile]; }
    const NavPoly& polyOf(PolyRef r) const { return tiles[r.tile].polys[r.poly]; }
    uint32_t idOf(PolyRef r) const { return tiles[r.tile].firstId + r.poly; }
};

// ─── Assembly ───────────────────────────────────────────────────────────────

/// Compute a tile's derived fields other than links and firstId.
void finishTile(NavTile& tile);
/// Recompute the links from one tile into its neighbours.
void linkTile(NavData& data, uint32_t tile);
/// linkTile for a rebuilt tile and the four around it.
void relinkAround(NavData& data, uint32_t tile);
/// Give every polygon its id. Call whenever a tile's polygon count changes.
void renumber(NavData& data);
/// Snap the off-mesh links' ends to the mesh, dropping links with an end that
/// is not within its radius of it, and index them.
void attachLinks(NavData& data);
void indexLinks(NavData& data);

// ─── Lookups ────────────────────────────────────────────────────────────────

inline const Vec3& cornerOf(const NavTile& tile, const NavPoly& poly, int i) {
    return tile.verts[poly.vert[i % poly.vertCount]];
}

/// Height of the polygon's detail surface at (x, z), which should be inside it.
float heightAt(const NavTile& tile, const NavPoly& poly, double x, double z);

/// The point of the polygon nearest to p across the ground, on its surface.
/// True when p is over (or under) the polygon.
bool closestPoint(const NavTile& tile, const NavPoly& poly, const Vec3& p, Vec3& out);

/// The polygon nearest to p among those whose bounds reach into the box
/// p +- extents, and the point on it. Polygons p is over, at most a climb
/// away vertically, come first. Invalid when there is none.
PolyRef nearestPoly(const NavData& data, const Vec3& p, const Vec3& extents, Vec3& out);

} // namespace brogameagent::navmesh
