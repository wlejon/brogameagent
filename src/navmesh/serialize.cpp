#include "serialize.h"

#include <cstring>
#include <utility>

namespace brogameagent::navmesh {

namespace {

constexpr uint32_t kMagic = 0x4d564e42u;  // "BNVM"
constexpr uint32_t kVersion = 1;
constexpr size_t kHeaderSize = 16;        // magic, version, payload size, checksum

uint32_t checksum(const uint8_t* bytes, size_t size) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < size; ++i) h = (h ^ bytes[i]) * 16777619u;
    return h;
}

class Writer {
public:
    std::vector<uint8_t> bytes;

    void u8(uint8_t v) { bytes.push_back(v); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void i32(int v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        u32(bits);
    }
    void vec(const Vec3& v) {
        f32(v.x);
        f32(v.y);
        f32(v.z);
    }
    void count(size_t n) { u32(static_cast<uint32_t>(n)); }
};

/// Reads past the end give zeros and clear `ok`.
class Reader {
public:
    Reader(const uint8_t* bytes, size_t size) : at_(bytes), left_(size) {}
    bool ok = true;

    uint8_t u8() {
        if (!take(1)) return 0;
        return at_[-1];
    }
    uint32_t u32() {
        if (!take(4)) return 0;
        const uint8_t* p = at_ - 4;
        return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
               static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
    }
    int i32() { return static_cast<int>(u32()); }
    float f32() {
        const uint32_t bits = u32();
        float v;
        std::memcpy(&v, &bits, 4);
        if (!std::isfinite(v)) {
            ok = false;
            return 0;
        }
        return v;
    }
    Vec3 vec() {
        const float x = f32(), y = f32(), z = f32();
        return {x, y, z};
    }
    /// A number of records of at least `recordSize` bytes that are still to come.
    size_t count(size_t recordSize) {
        const size_t n = u32();
        if (n > left_ / recordSize) {
            ok = false;
            return 0;
        }
        return n;
    }
    bool atEnd() const { return left_ == 0; }

private:
    bool take(size_t n) {
        if (left_ < n) {
            ok = false;
            left_ = 0;
            return false;
        }
        at_ += n;
        left_ -= n;
        return true;
    }

    const uint8_t* at_;
    size_t left_;
};

/// Every index in range, every polygon with enough corners.
bool consistent(const NavData& data) {
    const NavTile& tile = data.tiles[0];
    const size_t polys = tile.polys.size();
    if (polys == 0 || polys >= kTileSide) return false;
    for (const NavPoly& p : tile.polys) {
        if (p.vertCount < 3 || p.vertCount > kMaxPolyVerts || p.area >= kAreaCount) return false;
        for (int i = 0; i < p.vertCount; ++i) {
            if (p.vert[i] >= tile.verts.size()) return false;
            if (p.neighbor[i] != kNoNeighbor && p.neighbor[i] >= polys) return false;
        }
        const size_t verts = static_cast<size_t>(p.vertCount) + p.detailVertCount;
        if (static_cast<size_t>(p.detailVertFirst) + p.detailVertCount > tile.detailVerts.size() ||
            static_cast<size_t>(p.detailTriFirst) + p.detailTriCount > tile.detailTris.size())
            return false;
        for (size_t t = 0; t < p.detailTriCount; ++t)
            for (uint8_t v : tile.detailTris[p.detailTriFirst + t].v)
                if (v >= verts) return false;
    }
    for (const OffMeshLink& l : data.links)
        if (l.startPoly.poly >= polys || l.endPoly.poly >= polys) return false;
    return data.params.cellSize > 0 && data.params.cellHeight > 0 &&
           data.params.walkableClimb >= 0;
}

} // namespace

std::vector<uint8_t> serialize(const NavData& data) {
    Writer w;
    const BuildParams& p = data.params;
    w.vec(p.origin);
    w.f32(p.cellSize);
    w.f32(p.cellHeight);
    w.i32(p.walkableHeight);
    w.i32(p.walkableClimb);
    w.i32(p.walkableRadius);
    w.vec(data.bmin);
    w.vec(data.bmax);

    const NavTile& tile = data.tiles[0];
    w.count(tile.verts.size());
    for (const Vec3& v : tile.verts) w.vec(v);
    w.count(tile.detailVerts.size());
    for (const Vec3& v : tile.detailVerts) w.vec(v);
    w.count(tile.detailTris.size());
    for (const DetailTri& t : tile.detailTris)
        for (uint8_t v : t.v) w.u8(v);
    w.count(tile.polys.size());
    for (const NavPoly& poly : tile.polys) {
        w.u8(poly.vertCount);
        w.u8(poly.area);
        for (int i = 0; i < poly.vertCount; ++i) {
            w.u32(poly.vert[i]);
            w.u32(poly.neighbor[i]);
        }
        w.u32(poly.detailVertFirst);
        w.u32(poly.detailVertCount);
        w.u32(poly.detailTriFirst);
        w.u32(poly.detailTriCount);
    }
    w.count(data.links.size());
    for (const OffMeshLink& l : data.links) {
        w.vec(l.start);
        w.vec(l.end);
        w.f32(l.radius);
        w.u8(l.area);
        w.u8(l.bidirectional ? 1 : 0);
        w.u32(l.userId);
        w.u32(l.startPoly.poly);
        w.u32(l.endPoly.poly);
    }

    Writer out;
    out.bytes.reserve(kHeaderSize + w.bytes.size());
    out.u32(kMagic);
    out.u32(kVersion);
    out.count(w.bytes.size());
    out.u32(checksum(w.bytes.data(), w.bytes.size()));
    out.bytes.insert(out.bytes.end(), w.bytes.begin(), w.bytes.end());
    return std::move(out.bytes);
}

bool deserialize(const uint8_t* bytes, size_t size, NavData& out, std::string& error) {
    if (!bytes || size == 0) {
        error = "empty navmesh data";
        return false;
    }
    Reader header(bytes, size);
    if (header.u32() != kMagic) {
        error = "navmesh data: wrong magic (not a navmesh blob)";
        return false;
    }
    if (header.u32() != kVersion) {
        error = "navmesh data: unsupported version";
        return false;
    }
    const uint32_t payload = header.u32(), sum = header.u32();
    if (!header.ok || payload != size - kHeaderSize ||
        checksum(bytes + kHeaderSize, payload) != sum) {
        error = "navmesh data: truncated or damaged";
        return false;
    }

    Reader r(bytes + kHeaderSize, payload);
    out = NavData{};
    BuildParams& p = out.params;
    p.origin = r.vec();
    p.cellSize = r.f32();
    p.cellHeight = r.f32();
    p.walkableHeight = r.i32();
    p.walkableClimb = r.i32();
    p.walkableRadius = r.i32();
    out.bmin = r.vec();
    out.bmax = r.vec();

    out.tiles.resize(1);
    NavTile& tile = out.tiles[0];
    tile.verts.resize(r.count(12));
    for (Vec3& v : tile.verts) v = r.vec();
    tile.detailVerts.resize(r.count(12));
    for (Vec3& v : tile.detailVerts) v = r.vec();
    tile.detailTris.resize(r.count(3));
    for (DetailTri& t : tile.detailTris)
        for (uint8_t& v : t.v) v = r.u8();
    tile.polys.resize(r.count(18));
    for (NavPoly& poly : tile.polys) {
        poly.vertCount = r.u8();
        poly.area = r.u8();
        if (poly.vertCount > kMaxPolyVerts) {
            r.ok = false;
            break;
        }
        for (int i = 0; i < kMaxPolyVerts; ++i) poly.neighbor[i] = kNoNeighbor;
        for (int i = 0; i < poly.vertCount; ++i) {
            poly.vert[i] = r.u32();
            poly.neighbor[i] = r.u32();
        }
        poly.detailVertFirst = r.u32();
        poly.detailVertCount = static_cast<uint16_t>(r.u32());
        poly.detailTriFirst = r.u32();
        poly.detailTriCount = static_cast<uint16_t>(r.u32());
    }
    out.links.resize(r.count(42));
    for (OffMeshLink& l : out.links) {
        l.start = r.vec();
        l.end = r.vec();
        l.radius = r.f32();
        l.area = r.u8();
        l.bidirectional = r.u8() != 0;
        l.userId = r.u32();
        l.startPoly = {0, r.u32()};
        l.endPoly = {0, r.u32()};
    }
    if (!r.ok || !r.atEnd() || !consistent(out)) {
        error = "navmesh data: malformed contents";
        return false;
    }

    finishTile(tile);
    renumber(out);
    indexLinks(out);
    return true;
}

} // namespace brogameagent::navmesh
