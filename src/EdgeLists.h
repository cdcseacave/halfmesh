/*
* EdgeLists.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Lists of edges, one per face, linked through one pool.
// Library-internal header.
#pragma once

#include <halfmesh/Util/Maths.h>

#include <cstdint>
#include <vector>

namespace halfmesh {
namespace detail {

// A list is named by its head, the place of its first edge in the pool, NO_ID
// when it is empty. The last edge put in comes first. Most faces have no edge,
// and a head is one number, which goes with the rows of its face.
class EdgeLists
{
	public:
	struct Edge
	{
		uint32_t ra, rb; // its two vertices
		uint32_t next;
	};
	// the edges of one list, for a range-based loop that does not change it
	class List
	{
		public:
		class Iterator
		{
			public:
			Iterator(const std::vector<Edge>& pool, uint32_t at) :
			    pool(&pool), at(at) {}
			const Edge& operator*() const { return (*pool)[at]; }
			Iterator& operator++()
			{
				at = (*pool)[at].next;
				return *this;
			}
			bool operator!=(const Iterator& other) const { return at != other.at; }

			private:
			const std::vector<Edge>* pool;
			uint32_t at;
		};
		List(const std::vector<Edge>& pool, uint32_t head) :
		    pool(pool), head(head) {}
		Iterator begin() const { return Iterator(pool, head); }
		Iterator end() const { return Iterator(pool, math::NO_ID); }
		// the edge between two vertices, in either order
		bool Has(uint32_t a, uint32_t b) const
		{
			for (const Edge& edge : *this)
				if ((edge.ra == a && edge.rb == b) || (edge.ra == b && edge.rb == a))
					return true;
			return false;
		}

		private:
		const std::vector<Edge>& pool;
		uint32_t head;
	};

	std::vector<uint32_t> heads; // per face; empty: no lists

	// empty lists, that many of them
	void Reset(size_t numLists)
	{
		heads.assign(numLists, math::NO_ID);
		pool.clear();
		unused = math::NO_ID;
	}
	List operator[](size_t f) const { return List(pool, heads[f]); }
	void Add(uint32_t& head, uint32_t ra, uint32_t rb)
	{
		uint32_t at = unused;
		if (at != math::NO_ID) {
			unused = pool[at].next;
		} else {
			at = static_cast<uint32_t>(pool.size());
			pool.emplace_back();
		}
		pool[at] = {ra, rb, head};
		head = at;
	}
	// empties a list; its places are used again
	void Drop(uint32_t& head)
	{
		while (head != math::NO_ID) {
			const uint32_t next = pool[head].next;
			pool[head].next = unused;
			unused = head;
			head = next;
		}
	}

	private:
	std::vector<Edge> pool;
	uint32_t unused{math::NO_ID}; // the places that are free, a list
};

} // namespace detail
} // namespace halfmesh
