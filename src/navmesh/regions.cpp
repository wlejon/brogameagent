#include "regions.h"

#include <algorithm>
#include <set>
#include <utility>

namespace brogameagent::navmesh {

namespace {

/// Average the distances over each span's 3x3 neighbourhood, which merges the
/// many tiny summits of a ragged distance field into few.
void smoothDistance(const SpanGrid& grid, std::vector<uint16_t>& dist) {
    std::vector<uint16_t> out(dist.size());
    for (size_t s = 0; s < dist.size(); ++s) {
        const int own = dist[s];
        if (own <= 2) {
            out[s] = static_cast<uint16_t>(own);
            continue;
        }
        int sum = own;
        for (int d = 0; d < 4; ++d) {
            const int32_t t = grid.neighbor[s * 4 + static_cast<size_t>(d)];
            if (t < 0) {
                sum += own * 2;
                continue;
            }
            sum += dist[static_cast<size_t>(t)];
            const int32_t u =
                grid.neighbor[static_cast<size_t>(t) * 4 + static_cast<size_t>((d + 1) & 3)];
            sum += u < 0 ? own : dist[static_cast<size_t>(u)];
        }
        out[s] = static_cast<uint16_t>((sum + 5) / 9);
    }
    dist.swap(out);
}

class Partition {
public:
    Partition(const SpanGrid& grid, const TileWindow& window, RegionMap& map)
        : grid_(grid), map_(map), region_(map.region) {
        const size_t n = grid.spanCount();
        region_.assign(n, kNoRegion);
        map_.count = 0;
        cell_.resize(n);
        const int b = window.border;
        size_t c = 0;
        for (int z = 0; z < grid.depth; ++z) {
            for (int x = 0; x < grid.width; ++x, ++c) {
                const bool border = x < b || z < b || x >= grid.width - b || z >= grid.depth - b;
                for (uint32_t s = grid.first[c]; s < grid.first[c + 1]; ++s) {
                    cell_[s] = static_cast<uint32_t>(c);
                    if (border) region_[s] = kBorderRegion;
                }
            }
        }
    }

    /// Flood from the greatest distance down, one level at a time: regions
    /// already there spread first, what they do not reach starts new ones.
    void flood(const std::vector<uint16_t>& dist) {
        int maxLevel = 0;
        for (uint16_t d : dist) maxLevel = std::max(maxLevel, d / 2);
        std::vector<uint32_t> start(static_cast<size_t>(maxLevel) + 2, 0);
        for (size_t s = 0; s < dist.size(); ++s)
            if (region_[s] == kNoRegion) ++start[static_cast<size_t>(dist[s] / 2) + 1];
        for (size_t l = 1; l < start.size(); ++l) start[l] += start[l - 1];
        std::vector<uint32_t> order(start.back());
        {
            std::vector<uint32_t> at(start.begin(), start.end() - 1);
            for (size_t s = 0; s < dist.size(); ++s)
                if (region_[s] == kNoRegion)
                    order[at[static_cast<size_t>(dist[s] / 2)]++] = static_cast<uint32_t>(s);
        }

        std::vector<uint32_t> queue;
        for (int level = maxLevel; level >= 0; --level) {
            const uint32_t begin = start[static_cast<size_t>(level)];
            const uint32_t end = start[static_cast<size_t>(level) + 1];
            auto open = [&](int32_t t) {
                return t >= 0 && region_[static_cast<size_t>(t)] == kNoRegion &&
                       dist[static_cast<size_t>(t)] / 2 >= level;
            };

            queue.clear();
            for (uint32_t i = begin; i < end; ++i)
                if (adoptable(order[i]) != kNoRegion) queue.push_back(order[i]);
            for (size_t q = 0; q < queue.size(); ++q) {
                const uint32_t s = queue[q];
                if (region_[s] != kNoRegion) continue;
                const uint32_t r = adoptable(s);
                if (r == kNoRegion) continue;
                region_[s] = r;
                for (int d = 0; d < 4; ++d) {
                    const int32_t t = link(s, d);
                    if (open(t)) queue.push_back(static_cast<uint32_t>(t));
                }
            }

            for (uint32_t i = begin; i < end; ++i) {
                if (region_[order[i]] != kNoRegion) continue;
                const uint32_t id = ++map_.count;
                region_[order[i]] = id;
                queue.assign(1, order[i]);
                for (size_t q = 0; q < queue.size(); ++q) {
                    for (int d = 0; d < 4; ++d) {
                        const int32_t t = link(queue[q], d);
                        if (!open(t) || conflicts(static_cast<uint32_t>(t), id)) continue;
                        region_[static_cast<size_t>(t)] = id;
                        queue.push_back(static_cast<uint32_t>(t));
                    }
                }
            }
        }
    }

    void merge(int minCells, int mergeCells);

private:
    struct Info {
        uint32_t cells = 0;
        uint8_t area = kAreaNone;
        bool border = false;  // reaches the window's border, so goes on in the next tile
        std::vector<std::pair<uint32_t, uint32_t>> adjacent;  // region, shared cell sides
        std::vector<uint32_t> stacked;  // regions it cannot join: over, under or beside it
    };

    /// Neighbour of the same area.
    int32_t link(uint32_t s, int d) const {
        const int32_t t = grid_.neighbor[static_cast<size_t>(s) * 4 + static_cast<size_t>(d)];
        return t >= 0 && grid_.area[static_cast<size_t>(t)] == grid_.area[s] ? t : -1;
    }

    /// Would span s in region r put r over itself, or next to itself without a
    /// way across?
    bool conflicts(uint32_t s, uint32_t r) const {
        const uint32_t c = cell_[s];
        for (uint32_t t = grid_.first[c]; t < grid_.first[c + 1]; ++t)
            if (t != s && region_[t] == r) return true;
        const int x = static_cast<int>(c % static_cast<uint32_t>(grid_.width));
        const int z = static_cast<int>(c / static_cast<uint32_t>(grid_.width));
        for (int d = 0; d < 4; ++d) {
            const int nx = x + kDirX[d], nz = z + kDirZ[d];
            if (nx < 0 || nz < 0 || nx >= grid_.width || nz >= grid_.depth) continue;
            const size_t nc = static_cast<size_t>(nz) * static_cast<size_t>(grid_.width) +
                              static_cast<size_t>(nx);
            const int32_t across = grid_.neighbor[static_cast<size_t>(s) * 4 + static_cast<size_t>(d)];
            for (uint32_t t = grid_.first[nc]; t < grid_.first[nc + 1]; ++t)
                if (region_[t] == r && static_cast<int32_t>(t) != across) return true;
        }
        return false;
    }

    /// A region next to s that s can become part of.
    uint32_t adoptable(uint32_t s) const {
        for (int d = 0; d < 4; ++d) {
            const int32_t t = link(s, d);
            if (t < 0) continue;
            const uint32_t r = region_[static_cast<size_t>(t)];
            if (r != kNoRegion && r != kBorderRegion && !conflicts(s, r)) return r;
        }
        return kNoRegion;
    }

    std::vector<Info> describe() const;

    const SpanGrid& grid_;
    RegionMap& map_;
    std::vector<uint32_t>& region_;
    std::vector<uint32_t> cell_;
};

std::vector<Partition::Info> Partition::describe() const {
    std::vector<Info> info(static_cast<size_t>(map_.count) + 1);
    std::vector<uint64_t> sides, stacks;
    auto key = [](uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 32) | b; };
    auto isRegion = [](uint32_t r) { return r != kNoRegion && r != kBorderRegion; };

    for (uint32_t s = 0; s < region_.size(); ++s) {
        const uint32_t r = region_[s];
        if (!isRegion(r)) continue;
        ++info[r].cells;
        info[r].area = grid_.area[s];
        const uint32_t c = cell_[s];
        auto stack = [&](uint32_t other) {
            if (!isRegion(other) || other == r) return;
            const uint64_t k = key(r, other);
            if (stacks.empty() || stacks.back() != k) stacks.push_back(k);
        };
        for (uint32_t t = grid_.first[c]; t < grid_.first[c + 1]; ++t)
            if (t != s) stack(region_[t]);
        const int x = static_cast<int>(c % static_cast<uint32_t>(grid_.width));
        const int z = static_cast<int>(c / static_cast<uint32_t>(grid_.width));
        for (int d = 0; d < 4; ++d) {
            const int nx = x + kDirX[d], nz = z + kDirZ[d];
            if (nx < 0 || nz < 0 || nx >= grid_.width || nz >= grid_.depth) continue;
            const size_t nc = static_cast<size_t>(nz) * static_cast<size_t>(grid_.width) +
                              static_cast<size_t>(nx);
            const int32_t across = grid_.neighbor[static_cast<size_t>(s) * 4 + static_cast<size_t>(d)];
            for (uint32_t t = grid_.first[nc]; t < grid_.first[nc + 1]; ++t) {
                if (static_cast<int32_t>(t) != across) stack(region_[t]);
                else if (region_[t] == kBorderRegion) info[r].border = true;
                else if (isRegion(region_[t]) && region_[t] != r) sides.push_back(key(r, region_[t]));
            }
        }
    }

    std::sort(sides.begin(), sides.end());
    for (size_t i = 0; i < sides.size();) {
        size_t j = i;
        while (j < sides.size() && sides[j] == sides[i]) ++j;
        info[static_cast<size_t>(sides[i] >> 32)].adjacent.emplace_back(
            static_cast<uint32_t>(sides[i]), static_cast<uint32_t>(j - i));
        i = j;
    }
    // "Beside" is seen from both sides, so the relation is already symmetric.
    std::sort(stacks.begin(), stacks.end());
    stacks.erase(std::unique(stacks.begin(), stacks.end()), stacks.end());
    for (uint64_t k : stacks)
        info[static_cast<size_t>(k >> 32)].stacked.push_back(static_cast<uint32_t>(k));
    return info;
}

/// Drop islands of fewer than minCells cells, join regions of fewer than
/// mergeCells to the neighbour they share the longest side with, and renumber.
void Partition::merge(int minCells, int mergeCells) {
    std::vector<Info> info = describe();
    const uint32_t n = map_.count;
    std::vector<uint32_t> into(static_cast<size_t>(n) + 1);
    for (uint32_t r = 0; r <= n; ++r) into[r] = r;
    auto find = [&](uint32_t r) {
        while (into[r] != r) {
            into[r] = into[into[r]];
            r = into[r];
        }
        return r;
    };

    // Islands: groups of regions connected in any way.
    {
        for (uint32_t r = 1; r <= n; ++r)
            for (const auto& a : info[r].adjacent) {
                const uint32_t x = find(r), y = find(a.first);
                if (x != y) into[std::max(x, y)] = std::min(x, y);
            }
        std::vector<uint64_t> cells(static_cast<size_t>(n) + 1, 0);
        std::vector<uint8_t> border(static_cast<size_t>(n) + 1, 0);
        for (uint32_t r = 1; r <= n; ++r) {
            const uint32_t g = find(r);
            cells[g] += info[r].cells;
            if (info[r].border) border[g] = 1;
        }
        std::vector<uint32_t> target(static_cast<size_t>(n) + 1, kNoRegion);
        for (uint32_t r = 1; r <= n; ++r) {
            const uint32_t g = find(r);
            const bool keep = border[g] || cells[g] >= static_cast<uint64_t>(std::max(minCells, 0));
            target[r] = keep ? r : kNoRegion;
        }
        into.swap(target);
    }

    auto addSides = [](Info& i, uint32_t region, uint32_t count) {
        for (auto& a : i.adjacent) {
            if (a.first != region) continue;
            a.second += count;
            return;
        }
        i.adjacent.emplace_back(region, count);
    };
    auto dropAdjacent = [](Info& i, uint32_t region) {
        for (size_t k = 0; k < i.adjacent.size(); ++k) {
            if (i.adjacent[k].first != region) continue;
            i.adjacent.erase(i.adjacent.begin() + static_cast<std::ptrdiff_t>(k));
            return;
        }
    };
    auto isStacked = [](const Info& i, uint32_t region) {
        return std::find(i.stacked.begin(), i.stacked.end(), region) != i.stacked.end();
    };

    std::set<std::pair<uint32_t, uint32_t>> small;  // cells, region
    const uint32_t limit = static_cast<uint32_t>(std::max(mergeCells, 0));
    for (uint32_t r = 1; r <= n; ++r)
        if (into[r] == r && info[r].cells < limit) small.emplace(info[r].cells, r);

    while (!small.empty()) {
        const uint32_t r = small.begin()->second;
        small.erase(small.begin());
        uint32_t best = kNoRegion, bestSides = 0;
        for (const auto& a : info[r].adjacent) {
            if (info[a.first].area != info[r].area || isStacked(info[r], a.first)) continue;
            if (a.second > bestSides || (a.second == bestSides && a.first < best)) {
                best = a.first;
                bestSides = a.second;
            }
        }
        if (best == kNoRegion) continue;

        Info& from = info[r];
        Info& to = info[best];
        if (to.cells < limit) small.erase(std::make_pair(to.cells, best));
        to.cells += from.cells;
        if (to.cells < limit) small.emplace(to.cells, best);
        dropAdjacent(to, r);
        for (const auto& a : from.adjacent) {
            if (a.first == best) continue;
            addSides(to, a.first, a.second);
            dropAdjacent(info[a.first], r);
            addSides(info[a.first], best, a.second);
        }
        for (uint32_t other : from.stacked) {
            if (!isStacked(to, other)) to.stacked.push_back(other);
            if (!isStacked(info[other], best)) info[other].stacked.push_back(best);
        }
        into[r] = best;
        from.adjacent.clear();
        from.stacked.clear();
    }

    std::vector<uint32_t> renumbered(static_cast<size_t>(n) + 1, kNoRegion);
    uint32_t count = 0;
    for (uint32_t& r : region_) {
        if (r == kNoRegion || r == kBorderRegion) continue;
        r = into[r] == kNoRegion ? kNoRegion : find(r);
        if (r == kNoRegion) continue;
        if (renumbered[r] == kNoRegion) renumbered[r] = ++count;
        r = renumbered[r];
    }
    map_.count = count;
}

} // namespace

void buildRegions(const SpanGrid& grid, const TileWindow& window, const BuildParams& params,
                  RegionMap& out) {
    Partition partition(grid, window, out);
    if (grid.spanCount() == 0) return;
    std::vector<uint16_t> dist;
    edgeDistance(grid, true, dist);
    smoothDistance(grid, dist);
    partition.flood(dist);
    partition.merge(params.minRegionCells, params.mergeRegionCells);
}

} // namespace brogameagent::navmesh
