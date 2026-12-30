/*
* Morton.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Places along a Z curve: near in space is near in the code.
// Library-internal header.
#pragma once

#include <cstdint>

namespace halfmesh {
namespace detail {

// bits of one axis in a Morton code
inline constexpr unsigned kMortonBits = 21;

// The low kMortonBits bits of x, two zero bits after each; the code of a cell is
// that of its three coordinates, each shifted by its axis.
inline uint64_t SpreadBits(uint64_t x)
{
	x &= 0x1fffffull;
	x = (x | x << 32) & 0x1f00000000ffffull;
	x = (x | x << 16) & 0x1f0000ff0000ffull;
	x = (x | x << 8) & 0x100f00f00f00f00full;
	x = (x | x << 4) & 0x10c30c30c30c30c3ull;
	x = (x | x << 2) & 0x1249249249249249ull;
	return x;
}

} // namespace detail
} // namespace halfmesh
