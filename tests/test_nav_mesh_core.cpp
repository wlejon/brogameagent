// NavMesh tests beyond the public basics in test_nav_mesh.cpp: area costs,
// links between tiles, tile rebuilds, holes, detail heights, stacked levels
// with obstacles, long paths, and damaged blobs.
// Core-only: builds with BROGAMEAGENT_WITH_NN=OFF.

#include <brogameagent/brogameagent.h>

#include "navmesh/query.h"
#include "navmesh/tile_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace brogameagent;
using bromath::Vec3;

struct TestEntry {
    const char* name;
    void (*fn)();
};

static std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> r;
    return r;
}

#define TEST(name) \
    static void test_##name(); \
    struct Register_##name { Register_##name() { registry().push_back({#name, test_##name}); } } reg_##name; \
    static void test_##name()

static void check(bool cond, const char* msg, int line) {
    if (!cond) {
        printf("    assertion failed at line %d: %s\n", line, msg);
        throw 0;
    }
}

#define CHECK(cond) check(cond, #cond, __LINE__)

struct Soup {
    std::vector<float> verts;
    std::vector<uint32_t> idx;

    void addTri(Vec3 a, Vec3 b, Vec3 c) {
        for (const Vec3& p : {a, b, c}) {
            idx.push_back(static_cast<uint32_t>(verts.size() / 3));
            verts.insert(verts.end(), {p.x, p.y, p.z});
        }
    }
    void addQuad(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
        addTri(a, b, c);
        addTri(a, c, d);
    }
    void addFloor(float x0, float z0, float x1, float z1, float y) {
        addQuad({x0, y, z0}, {x0, y, z1}, {x1, y, z1}, {x1, y, z0});
    }
    void addBox(float x0, float z0, float x1, float z1, float y0, float y1) {
        addFloor(x0, z0, x1, z1, y1);
        addQuad({x0, y0, z0}, {x0, y1, z0}, {x0, y1, z1}, {x0, y0, z1});
        addQuad({x1, y0, z1}, {x1, y1, z1}, {x1, y1, z0}, {x1, y0, z0});
        addQuad({x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0}, {x0, y0, z0});
        addQuad({x0, y0, z1}, {x0, y1, z1}, {x1, y1, z1}, {x1, y0, z1});
    }
};

static bool bakeSoup(NavMesh& nm, const Soup& s, const NavMeshBakeConfig& cfg = {}) {
    const bool ok = nm.bake(s.verts.data(), s.verts.size() / 3, s.idx.data(), s.idx.size(), cfg);
    if (!ok) printf("    bake failed: %s\n", nm.lastError().c_str());
    return ok;
}

static NavMeshBakeConfig tiledConfig() {
    NavMeshBakeConfig cfg;
    cfg.dynamicObstacles = true;
    cfg.tileSize = 8.0f;
    return cfg;
}

static float pathLength(const std::vector<Vec3>& path) {
    float len = 0;
    for (size_t i = 1; i < path.size(); ++i) len += bromath::vdist(path[i - 1], path[i]);
    return len;
}

static bool pathsEqual(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](const Vec3& p, const Vec3& q) {
               return p.x == q.x && p.y == q.y && p.z == q.z;
           });
}

static bool settle(NavMesh& nm) {
    for (int i = 0; i < 1000; ++i)
        if (nm.update()) return true;
    return false;
}

// ─── Areas ──────────────────────────────────────────────────────────────────

TEST(area_costs_steer_the_path) {
    // Mud across the middle, with a dry way round at z > 6.
    constexpr uint8_t kMud = 5, kGround = navmesh::kAreaWalkable;
    Soup s;
    s.addFloor(-10, -10, -2, 10, 0);
    s.addFloor(2, -10, 10, 10, 0);
    s.addFloor(-2, 6, 2, 10, 0);
    s.addFloor(-2, -10, 2, 6, 0);
    const std::vector<uint8_t> areas = {kGround, kGround, kGround, kGround,
                                        kGround, kGround, kMud,    kMud};

    navmesh::NavData data;
    data.params.origin = {-10, 0, -10};
    navmesh::TileWindow window;
    window.width = window.depth = 80;
    const auto triangles = navmesh::prepareTriangles(s.verts.data(), s.idx.data(), s.idx.size(),
                                                     data.params, areas.data());
    std::vector<uint32_t> all;
    for (uint32_t i = 0; i < triangles.size(); ++i) all.push_back(i);
    data.tiles.push_back(navmesh::buildTile(
        navmesh::buildSpanGrid(triangles, all, window, data.params), window, data.params));
    navmesh::renumber(data);

    Vec3 start, end;
    const auto a = navmesh::nearestPoly(data, {-8, 0, 0}, {1, 1, 1}, start);
    const auto b = navmesh::nearestPoly(data, {8, 0, 0}, {1, 1, 1}, end);
    CHECK(a.valid() && b.valid());

    navmesh::NavQuery query;
    navmesh::AreaCosts costs;
    auto highest = [](const navmesh::PathResult& r) {
        float z = -100;
        for (const auto& p : r.points) z = std::max(z, p.pos.z);
        return z;
    };
    auto direct = query.findPath(data, a, start, b, end, costs);
    CHECK(!direct.partial);
    CHECK(highest(direct) < 1.0f);

    costs.cost[kMud] = 20.0f;
    auto around = query.findPath(data, a, start, b, end, costs);
    CHECK(!around.partial);
    CHECK(highest(around) > 5.5f);

    costs.cost[kMud] = 0.0f;  // cannot be entered
    auto forced = query.findPath(data, a, start, b, end, costs);
    CHECK(!forced.partial);
    CHECK(highest(forced) > 5.5f);
    const auto ray = navmesh::NavQuery::raycast(data, a, start, end, costs);
    CHECK(ray.hit);
    CHECK(std::abs(start.x + (end.x - start.x) * ray.t + 2.0f) < 0.5f);
}

// ─── Tiles ──────────────────────────────────────────────────────────────────

TEST(tiles_join_seamlessly) {
    Soup s;
    s.addFloor(-20, -20, 20, 20, 0);
    NavMesh nm;
    CHECK(bakeSoup(nm, s, tiledConfig()));
    CHECK(nm.tileWorldSize() == 8.0f);

    auto path = nm.findPathEx({-18, 0, -17}, {18, 0, 16});
    CHECK(!path.partial);
    CHECK(pathLength(path.points) <
          1.05f * bromath::vdist(path.points.front(), path.points.back()));
    CHECK(!nm.raycast({-18, 0, -17}, {18, 0, 16}).hit);
    CHECK(!nm.raycast({-18, 0, -18}, {18, 0, 18}).hit);  // through the tiles' corners
    CHECK(!nm.raycast({4, 0, -18}, {4, 0, 18}).hit);     // along the tiles' edges
    CHECK(nm.raycast({-18, 0, -17}, {30, 0, 16}).hit);
}

TEST(rebuild_in_bounds_changes_only_the_ground_given) {
    Soup open;
    open.addFloor(-20, -4, 20, 4, 0);
    NavMesh nm;
    CHECK(bakeSoup(nm, open, tiledConfig()));
    const uint32_t gen = nm.generation();
    const auto before = nm.findPath({-18, 0, 0}, {18, 0, 0});
    CHECK(!before.empty());

    Soup walled = open;
    walled.addBox(1, -4, 2, 2, 0, 3);
    const float lo[3] = {1, 0, -4}, hi[3] = {2, 3, 2};
    CHECK(nm.rebuildTilesInBounds(lo, hi, walled.verts.data(), walled.verts.size() / 3,
                                  walled.idx.data(), walled.idx.size()) > 0);
    CHECK(nm.generation() == gen + 1);
    const auto around = nm.findPathEx({-18, 0, 0}, {18, 0, 0});
    CHECK(!around.partial);
    CHECK(pathLength(around.points) > pathLength(before) + 0.2f);

    // The original ground again: exactly the original mesh.
    CHECK(nm.rebuildTilesInBounds(lo, hi, open.verts.data(), open.verts.size() / 3,
                                  open.idx.data(), open.idx.size()) > 0);
    CHECK(pathsEqual(before, nm.findPath({-18, 0, 0}, {18, 0, 0})));

    // No ground at all there.
    CHECK(nm.rebuildTilesInBounds(lo, hi, nullptr, 0, nullptr, 0) > 0);
    CHECK(nm.findPathEx({-18, 0, 0}, {18, 0, 0}).partial);

    const float farLo[3] = {500, 0, 500}, farHi[3] = {501, 1, 501};
    CHECK(nm.rebuildTilesInBounds(farLo, farHi, nullptr, 0, nullptr, 0) == 0);
    NavMesh flat;
    CHECK(bakeSoup(flat, open));
    CHECK(flat.rebuildTilesInBounds(lo, hi, nullptr, 0, nullptr, 0) == -1);
}

TEST(obstacle_on_a_deck_leaves_the_floor_below) {
    Soup s;
    s.addFloor(-10, -10, 10, 10, 0);
    s.addFloor(-10, -2, 10, 2, 4);
    NavMesh nm;
    CHECK(bakeSoup(nm, s, tiledConfig()));
    const auto deck = nm.findPath({-8, 4, 0}, {8, 4, 0});
    const auto floor = nm.findPath({-8, 0, 0}, {8, 0, 0});
    CHECK(!deck.empty() && !floor.empty());

    const auto id = nm.addBoxObstacle({-1, 3.5f, -3}, {1, 6, 3});
    CHECK(id != 0);
    CHECK(settle(nm));
    CHECK(nm.findPathEx({-8, 4, 0}, {8, 4, 0}).partial);
    CHECK(!nm.findPathEx({-8, 0, 0}, {8, 0, 0}).partial);

    CHECK(nm.removeObstacle(id));
    CHECK(settle(nm));
    CHECK(pathsEqual(deck, nm.findPath({-8, 4, 0}, {8, 4, 0})));
    CHECK(pathsEqual(floor, nm.findPath({-8, 0, 0}, {8, 0, 0})));
}

TEST(obstacle_slots_run_out_and_are_reused) {
    Soup s;
    s.addFloor(-10, -10, 10, 10, 0);
    NavMeshBakeConfig cfg = tiledConfig();
    cfg.maxObstacles = 2;
    NavMesh nm;
    CHECK(bakeSoup(nm, s, cfg));
    const auto a = nm.addObstacle({-5, 0, 0}, 1, 2);
    const auto b = nm.addObstacle({5, 0, 0}, 1, 2);
    CHECK(a != 0 && b != 0 && a != b);
    CHECK(nm.addObstacle({0, 0, 0}, 1, 2) == 0);
    CHECK(!nm.lastError().empty());
    CHECK(nm.removeObstacle(a));
    const auto c = nm.addObstacle({0, 0, 0}, 1, 2);
    CHECK(c != 0 && c != a);
    CHECK(!nm.removeObstacle(a));  // the old handle stays dead
    CHECK(nm.obstacleCount() == 2);
}

// ─── Shape of the mesh ──────────────────────────────────────────────────────

TEST(holes_stay_open) {
    Soup s;
    s.addFloor(-12, -12, 12, 12, 0);
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j) {
            const float x = 6.0f * static_cast<float>(i), z = 6.0f * static_cast<float>(j);
            s.addBox(x - 1, z - 1, x + 1, z + 1, 0, 1.5f);  // too low to stand in
        }
    for (const NavMeshBakeConfig& cfg : {NavMeshBakeConfig{}, tiledConfig()}) {
        NavMesh nm;
        CHECK(bakeSoup(nm, s, cfg));
        for (uint32_t seed = 0; seed < 300; ++seed) {
            Vec3 p;
            CHECK(nm.randomPoint(seed, p));
            if (p.y > 1.0f) continue;  // on top of a box
            const float dx = std::abs(p.x - 6.0f * std::round(p.x / 6.0f));
            const float dz = std::abs(p.z - 6.0f * std::round(p.z / 6.0f));
            const bool nearBox = std::abs(p.x) < 9 && std::abs(p.z) < 9;
            CHECK(!nearBox || dx > 1.0f || dz > 1.0f);
        }
        Vec3 q;
        CHECK(nm.nearestPoint({3, 0, 3}, q));
        CHECK(bromath::vdist(q, {3, 0, 3}) < 0.1f);
        CHECK(!nm.findPathEx({3, 0, -10}, {3, 0, 10}).partial);
    }
}

TEST(heights_follow_curved_ground) {
    auto height = [](float x) { return 1.5f - 0.015f * x * x; };
    Soup s;
    for (int i = -10; i < 10; ++i) {
        const float x0 = static_cast<float>(i), x1 = x0 + 1;
        s.addQuad({x0, height(x0), -5}, {x0, height(x0), 5}, {x1, height(x1), 5},
                  {x1, height(x1), -5});
    }
    for (const NavMeshBakeConfig& cfg : {NavMeshBakeConfig{}, tiledConfig()}) {
        NavMesh nm;
        CHECK(bakeSoup(nm, s, cfg));
        for (int i = -8; i <= 8; ++i) {
            const float x = static_cast<float>(i);
            Vec3 q;
            CHECK(nm.nearestPoint({x, height(x), 0.3f}, q));
            CHECK(std::abs(q.x - x) < 0.01f);
            CHECK(std::abs(q.y - height(x)) < 0.4f);
        }
    }
}

// ─── Queries ────────────────────────────────────────────────────────────────

TEST(partial_path_ends_nearest_the_goal) {
    Soup s;
    s.addFloor(-10, -4, -1, 4, 0);
    s.addFloor(1, -4, 10, 4, 0);
    NavMesh nm;
    CHECK(bakeSoup(nm, s));
    const auto path = nm.findPathEx({-8, 0, -2}, {4, 0, 2.5f});
    CHECK(path.partial);
    CHECK(path.points.back().x > -2.5f && path.points.back().x < -1.0f);
    CHECK(std::abs(path.points.back().z - 2.5f) < 0.3f);
}

TEST(raycast_reports_the_wall_normal) {
    Soup s;
    s.addFloor(-10, -10, 10, 10, 0);
    s.addBox(-1, -3, 1, 3, 0, 3);
    NavMesh nm;
    CHECK(bakeSoup(nm, s));
    const auto hit = nm.raycast({-6, 0, 0}, {6, 0, 0.5f});
    CHECK(hit.hit);
    CHECK(hit.normal.x < -0.9f);
    CHECK(hit.normal.y == 0.0f);
}

TEST(long_maze_is_solved_to_the_end) {
    constexpr int kWalls = 40;
    Soup s;
    s.addFloor(0, -10, 3.0f * (kWalls + 1), 10, 0);
    for (int i = 1; i <= kWalls; ++i) {
        const float x = 3.0f * static_cast<float>(i);
        if (i & 1) s.addBox(x - 0.1f, -10, x + 0.1f, 7, 0, 3);
        else s.addBox(x - 0.1f, -7, x + 0.1f, 10, 0, 3);
    }
    const float endX = 3.0f * kWalls + 1.5f;
    for (const NavMeshBakeConfig& cfg : {NavMeshBakeConfig{}, tiledConfig()}) {
        NavMesh nm;
        CHECK(bakeSoup(nm, s, cfg));
        const auto path = nm.findPathEx({1.5f, 0, 0}, {endX, 0, 0});
        CHECK(!path.partial);
        CHECK(std::abs(path.points.back().x - endX) < 0.1f);
        CHECK(path.points.size() > kWalls);
        CHECK(pathLength(path.points) > 10.0f * kWalls);
    }
}

TEST(damaged_blobs_are_rejected) {
    Soup s;
    s.addFloor(-10, -10, 10, 10, 0);
    s.addBox(-1, -1, 1, 1, 0, 3);
    NavMesh nm;
    CHECK(bakeSoup(nm, s));
    std::vector<uint8_t> blob;
    CHECK(nm.saveTo(blob));
    CHECK(blob.size() > 100);

    NavMesh other;
    for (size_t at = 0; at < blob.size(); at += 7) {
        std::vector<uint8_t> bad = blob;
        bad[at] = static_cast<uint8_t>(bad[at] ^ 0x10);
        CHECK(!other.loadFrom(bad.data(), bad.size()));
        CHECK(!other.lastError().empty());
        CHECK(!other.valid());
    }
    CHECK(!other.loadFrom(blob.data(), blob.size() - 1));
    CHECK(!other.loadFrom(blob.data(), 10));
    CHECK(!other.loadFrom(nullptr, 0));

    CHECK(other.loadFrom(blob.data(), blob.size()));
    std::vector<uint8_t> again;
    CHECK(other.saveTo(again));
    CHECK(blob == again);
}

int main() {
    printf("brogameagent navmesh core tests\n");
    int passed = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            ++passed;
            printf("  PASS  %s\n", t.name);
        } catch (...) {
            printf("  FAIL  %s\n", t.name);
        }
    }
    const int total = static_cast<int>(registry().size());
    printf("\n%d/%d tests passed\n", passed, total);
    return passed == total ? 0 : 1;
}
