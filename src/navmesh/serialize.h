#pragma once
// A NavData of one tile as bytes: little-endian, with a magic number, a format
// version and a checksum in front.

#include "nav_data.h"

#include <cstddef>
#include <string>

namespace brogameagent::navmesh {

std::vector<uint8_t> serialize(const NavData& data);

/// Rebuilds the derived fields too. On false `error` says what is wrong and
/// `out` is unspecified.
bool deserialize(const uint8_t* bytes, size_t size, NavData& out, std::string& error);

} // namespace brogameagent::navmesh
