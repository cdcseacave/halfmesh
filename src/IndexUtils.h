/*
* IndexUtils.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Index bookkeeping of the bounded decimation: rows taken by a list of ids, the
// faces at each vertex, sides of faces by their two vertices, and the two
// containers that number what a chunk takes from a larger mesh.
// Library-internal header.
#pragma once

#include <halfmesh/HalfMesh.h>
#include <halfmesh/Util/Assert.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace halfmesh {
namespace detail {

// rows[id] for each of the ids; empty rows stay empty
template <class Rows>
auto Gather(const std::vector<uint32_t>& ids, const Rows& rows)
{
	std::vector<typename Rows::value_type> taken(rows.empty() ? 0 : ids.size());
	for (size_t i = 0; i < taken.size(); ++i)
		taken[i] = rows[ids[i]];
	return taken;
}

// The faces at each vertex, in their order.
class FacesAtVertices
{
	public:
	FacesAtVertices() = default;
	FacesAtVertices(size_t numVertices, std::span<const HalfMesh::Face> faces) :
	    start(numVertices + 1, 0)
	{
		for (const HalfMesh::Face& face : faces)
			for (int c = 0; c < 3; ++c)
				++start[face[c] + 1];
		for (size_t v = 0; v < numVertices; ++v)
			start[v + 1] += start[v];
		at.resize(start[numVertices]);
		std::vector<uint32_t> next(start.begin(), start.end() - 1);
		for (size_t f = 0; f < faces.size(); ++f)
			for (int c = 0; c < 3; ++c)
				at[next[faces[f][c]]++] = static_cast<uint32_t>(f);
	}
	std::span<const uint32_t> operator[](uint32_t v) const { return {at.data() + start[v], at.data() + start[v + 1]}; }

	private:
	std::vector<uint32_t> start, at; // those of vertex v from at[start[v]] to at[start[v + 1] - 1]
};

// an edge by its two vertices, whichever way it runs
inline uint64_t EdgeKey(uint32_t a, uint32_t b)
{
	return (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
}

// a side of a face, from its corner to the next; sorted, the sides of one edge
// are neighbors
struct Side
{
	uint64_t key; // EdgeKey()
	uint32_t face;
	uint32_t corner;

	bool operator<(const Side& other) const { return key != other.key ? key < other.key : face < other.face; }
};

// The index a chunk gives each vertex it takes: open addressing.
class IndexMap
{
	public:
	explicit IndexMap(size_t expected)
	{
		size_t size = 64;
		while (size < 2 * expected)
			size *= 2;
		keys.assign(size, math::NO_ID);
		values.resize(size);
	}
	// the index of `key`, and whether the key is new and got `fresh`
	std::pair<uint32_t, bool> Emplace(uint32_t key, uint32_t fresh)
	{
		if (2 * (count + 1) > keys.size())
			Grow();
		const size_t place = Place(key);
		const bool added = keys[place] == math::NO_ID;
		if (added) {
			keys[place] = key;
			values[place] = fresh;
			++count;
		}
		return {values[place], added};
	}

	private:
	size_t Place(uint32_t key) const
	{
		const size_t mask = keys.size() - 1;
		size_t place = (key * 0x9E3779B1u) & mask;
		while (keys[place] != math::NO_ID && keys[place] != key)
			place = (place + 1) & mask;
		return place;
	}
	void Grow()
	{
		IndexMap larger(keys.size());
		for (size_t i = 0; i < keys.size(); ++i)
			if (keys[i] != math::NO_ID)
				larger.Emplace(keys[i], values[i]);
		*this = std::move(larger);
	}
	std::vector<uint32_t> keys, values;
	size_t count{0};
};

// The vertices or the faces of a reference that a chunk needs, a
// bit each: a face on a flat place stands for so much of it that a map
// with an entry each leaves the cache. The bits are in blocks that are there
// once something in them is: a chunk is not to pay for the rest of it.
class IndexSet
{
	public:
	explicit IndexSet(size_t universe) :
	    blockOf((universe + kBlockIds - 1) / kBlockIds, math::NO_ID) {}
	// whether it is new
	bool Add(uint32_t id)
	{
		uint32_t& block = blockOf[id / kBlockIds];
		if (block == math::NO_ID) {
			block = static_cast<uint32_t>(blocks.size());
			blocks.emplace_back();
		}
		uint64_t& word = blocks[block].words[id % kBlockIds / 64];
		const uint64_t bit = uint64_t(1) << (id % 64);
		const bool added = !(word & bit);
		word |= bit;
		count += added;
		return added;
	}
	size_t Size() const { return count; }
	bool Has(uint32_t id) const
	{
		const uint32_t block = blockOf[id / kBlockIds];
		return block != math::NO_ID && (blocks[block].words[id % kBlockIds / 64] >> (id % 64) & 1);
	}
	// in ascending order
	template <class Fn>
	void ForEach(Fn&& fn) const
	{
		for (size_t b = 0; b < blockOf.size(); ++b) {
			if (blockOf[b] == math::NO_ID)
				continue;
			const Block& block = blocks[blockOf[b]];
			for (uint32_t w = 0; w < kBlockWords; ++w)
				for (uint64_t word = block.words[w]; word != 0; word &= word - 1)
					fn(static_cast<uint32_t>(b * kBlockIds + w * 64 + std::countr_zero(word)));
		}
	}
	// Once all are in, a place below Size() for each: Rank(), which follows the
	// blocks as they came and not the ids.
	void SetRanks()
	{
		uint32_t before = 0;
		for (Block& block : blocks)
			for (uint32_t w = 0; w < kBlockWords; ++w) {
				block.before[w] = before;
				before += std::popcount(block.words[w]);
			}
	}
	uint32_t Rank(uint32_t id) const
	{
		ASSERT(blockOf[id / kBlockIds] != math::NO_ID);
		const Block& block = blocks[blockOf[id / kBlockIds]];
		const uint32_t w = id % kBlockIds / 64;
		const uint64_t bit = uint64_t(1) << (id % 64);
		ASSERT(block.words[w] & bit);
		return block.before[w] + std::popcount(block.words[w] & (bit - 1));
	}

	private:
	static constexpr uint32_t kBlockIds = 4096, kBlockWords = kBlockIds / 64;
	struct Block
	{
		std::array<uint64_t, kBlockWords> words{};
		std::array<uint32_t, kBlockWords> before{};
	};
	std::vector<uint32_t> blockOf;
	std::vector<Block> blocks;
	size_t count{0};
};

} // namespace detail
} // namespace halfmesh
