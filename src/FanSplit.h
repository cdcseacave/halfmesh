/*
* FanSplit.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Groups the face corners around one vertex into fans, the test behind every
// non-manifold vertex split. Library-internal header.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace halfmesh {
namespace detail {

// One face corner at a vertex v, whose face runs in -> v -> out.
struct FanCorner
{
	uint32_t out;
	uint32_t in;
};

// Two corners are linked when one leaves v toward a vertex w, the other arrives
// from w, and no third corner touches w: the edge (v, w) is then shared by exactly
// these two faces, in opposite directions. A corner has one outgoing and one
// incoming edge, so the linked groups are paths or cycles: each is a fan a
// manifold vertex can carry.
//
// An edge is irregular when more than two corners touch w, or two that run the
// same way. Its faces are not linked across it, so they end up in different fans
// or at the two ends of one. Splitting v then leaves at most two of them on each
// copy, in opposite directions, and those two are linked when w is examined after
// the split. So the outcome at w depends on v having been split first: vertices
// with an irregular edge must be split one after the other, each on the faces as
// the previous splits left them. A vertex without one gets the same fans whatever
// its neighbors do, since two linked faces always follow the same copy.
class FanSplitter
{
	public:
	// fan[i] receives the fan of corner i; fans are numbered in order of their
	// first corner. No corner may have out == in. `irregular`, if given, is set
	// when the vertex has an irregular edge. Returns the number of fans.
	unsigned Label(std::span<const FanCorner> corners, uint32_t* fan, bool* irregular = nullptr)
	{
		const uint32_t count = static_cast<uint32_t>(corners.size());
		if (irregular)
			*irregular = false;
		if (count == 0)
			return 0;
		if (count == 1) {
			fan[0] = 0;
			return 1;
		}
		entries.clear();
		for (uint32_t i = 0; i < count; ++i) {
			entries.push_back({corners[i].out, i * 2});
			entries.push_back({corners[i].in, i * 2 + 1});
		}
		std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
			return a.vertex != b.vertex ? a.vertex < b.vertex : a.code < b.code;
		});
		parent.resize(count);
		for (uint32_t i = 0; i < count; ++i)
			parent[i] = i;
		for (size_t begin = 0; begin < entries.size();) {
			size_t end = begin + 1;
			while (end < entries.size() && entries[end].vertex == entries[begin].vertex)
				++end;
			if (end - begin == 2 && ((entries[begin].code ^ entries[begin + 1].code) & 1) != 0) {
				const uint32_t a = Find(entries[begin].code >> 1), b = Find(entries[begin + 1].code >> 1);
				// the smaller root wins, so a fan's root is its first corner
				if (a < b)
					parent[b] = a;
				else
					parent[a] = b;
			} else if (end - begin >= 2 && irregular)
				*irregular = true;
			begin = end;
		}
		unsigned numFans = 0;
		for (uint32_t i = 0; i < count; ++i) {
			const uint32_t root = Find(i);
			// root <= i and roots are visited first, so fan[root] is final here
			fan[i] = root == i ? numFans++ : fan[root];
		}
		return numFans;
	}

	private:
	struct Entry
	{
		uint32_t vertex;
		uint32_t code; // corner * 2 + (0 leaving toward `vertex`, 1 arriving from it)
	};
	uint32_t Find(uint32_t i)
	{
		while (parent[i] != i)
			i = parent[i] = parent[parent[i]];
		return i;
	}
	std::vector<Entry> entries;
	std::vector<uint32_t> parent;
};

} // namespace detail
} // namespace halfmesh
