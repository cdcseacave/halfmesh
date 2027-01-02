/*
* GpuArray.cuh
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Arrays in device memory and the few parallel steps the GPU decimation is made
// of. Library-internal header, for CUDA sources only.
#pragma once

#include <cuda_runtime.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace halfmesh {
namespace gpu {

inline void Ensure(cudaError_t status, const char* what)
{
	if (status != cudaSuccess)
		throw std::runtime_error(std::string("GPU decimation: ") + what + ": " + cudaGetErrorString(status));
}

// Where the arrays of a run come from. Memory that is freed serves the next array at
// once, without a wait for the device, and goes back to it at the end of the run.
class Pool
{
	public:
	Pool()
	{
		cudaMemPoolProps props{};
		props.allocType = cudaMemAllocationTypePinned;
		props.location.type = cudaMemLocationTypeDevice;
		Ensure(cudaGetDevice(&props.location.id), "no device");
		Ensure(cudaMemPoolCreate(&pool, &props), "memory pool");
		unsigned long long keep = ~0ull;
		Ensure(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep), "memory pool");
		outer = current;
		current = this;
	}
	~Pool()
	{
		current = outer;
		cudaDeviceSynchronize();
		cudaMemPoolDestroy(pool);
	}
	Pool(const Pool&) = delete;
	Pool& operator=(const Pool&) = delete;

	static void* Allocate(size_t bytes)
	{
		void* memory = nullptr;
		Ensure(cudaMallocFromPoolAsync(&memory, bytes, current->pool, nullptr), "out of memory");
		return memory;
	}
	static void Free(void* memory)
	{
		if (memory)
			cudaFreeAsync(memory, nullptr);
	}
	// gives back what is free, in parts that what comes next may not fit
	static void Trim()
	{
		cudaDeviceSynchronize();
		cudaMemPoolTrimTo(current->pool, 0);
	}

	private:
	static thread_local inline Pool* current = nullptr;
	cudaMemPool_t pool{nullptr};
	Pool* outer{nullptr};
};

// Device memory that grows and never shrinks; what it held is lost when it grows,
// unless asked to be kept.
template <typename T>
class Array
{
	public:
	Array() = default;
	explicit Array(size_t count) { Resize(count); }
	Array(const Array&) = delete;
	Array& operator=(const Array&) = delete;
	~Array() { Pool::Free(data); }
	void Free()
	{
		Pool::Free(data);
		data = nullptr;
		size = capacity = 0;
	}

	void Resize(size_t newSize, bool keep = false)
	{
		if (newSize > capacity) {
			const size_t grown = keep || capacity ? newSize + newSize / 4 : newSize;
			T* larger = static_cast<T*>(Pool::Allocate(grown * sizeof(T)));
			if (keep && size)
				Ensure(cudaMemcpy(larger, data, size * sizeof(T), cudaMemcpyDeviceToDevice), "copy");
			Pool::Free(data);
			data = larger;
			capacity = grown;
		}
		size = newSize;
	}
	// room for so many and no more, with what it holds
	void Extend(size_t newSize)
	{
		Array larger(newSize);
		Ensure(cudaMemcpy(larger.data, data, size * sizeof(T), cudaMemcpyDeviceToDevice), "copy");
		Swap(larger);
	}
	// from the host or from the device
	void Upload(const T* from, size_t count)
	{
		Resize(count);
		Ensure(cudaMemcpy(data, from, count * sizeof(T), cudaMemcpyDefault), "upload");
	}
	void Download(T* to, size_t count) const { Ensure(cudaMemcpy(to, data, count * sizeof(T), cudaMemcpyDeviceToHost), "download"); }
	void Download(std::vector<T>& to) const
	{
		to.resize(size);
		Download(to.data(), size);
	}
	void Swap(Array& other)
	{
		std::swap(data, other.data);
		std::swap(size, other.size);
		std::swap(capacity, other.capacity);
	}
	T At(size_t index) const
	{
		T value;
		Ensure(cudaMemcpy(&value, data + index, sizeof(T), cudaMemcpyDeviceToHost), "download");
		return value;
	}
	T* Data() const { return data; }
	size_t Size() const { return size; }
	size_t Capacity() const { return capacity; }

	private:
	T* data{nullptr};
	size_t size{0}, capacity{0};
};

// A row of the caller's, if given: read where it is on the device, else brought there.
template <typename T>
class Given
{
	public:
	Given(const T* from, size_t count, bool onDevice) :
	    data(from)
	{
		if (from && !onDevice) {
			brought.Upload(from, count);
			data = brought.Data();
		}
	}
	const T* Data() const { return data; }

	private:
	Array<T> brought;
	const T* data;
};

template <typename Fn>
__global__ void ForEachKernel(uint32_t count, Fn fn)
{
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count)
		fn(i);
}

// fn(i) for each i below `count`, in no order
template <typename Fn>
void ForEach(size_t count, Fn fn)
{
	constexpr unsigned kBlock = 256;
	if (count == 0)
		return;
	ForEachKernel<Fn><<<static_cast<unsigned>((count + kBlock - 1) / kBlock), kBlock>>>(static_cast<uint32_t>(count), fn);
	Ensure(cudaGetLastError(), "launch");
}

// what the library primitives need besides their input
struct Scratch
{
	Array<uint8_t> memory;
	Array<uint32_t> counts;
};

// Puts the sum of the counts before each in its place, for `size` of them and one more
// entry, which takes the whole sum; returns that.
inline uint32_t Offsets(Scratch& scratch, uint32_t* counts, size_t size)
{
	ForEach(1, [=] __device__(uint32_t) { counts[size] = 0; });
	size_t bytes = 0;
	cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, counts, static_cast<int>(size + 1));
	scratch.memory.Resize(bytes);
	Ensure(cub::DeviceScan::ExclusiveSum(scratch.memory.Data(), bytes, counts, counts, static_cast<int>(size + 1)), "scan");
	uint32_t total = 0;
	Ensure(cudaMemcpy(&total, counts + size, sizeof(total), cudaMemcpyDeviceToHost), "download");
	return total;
}

// the indices below `size` that `keep` is true for, in their order
template <typename Keep>
uint32_t Select(Scratch& scratch, size_t size, Array<uint32_t>& selected, Keep keep)
{
	// (asked twice, by chunks, which takes less memory than an entry for each)
	constexpr uint32_t kChunk = 32;
	const size_t numChunks = (size + kChunk - 1) / kChunk;
	scratch.counts.Resize(numChunks + 1);
	uint32_t* counts = scratch.counts.Data();
	const uint32_t end = static_cast<uint32_t>(size);
	ForEach(numChunks, [=] __device__(uint32_t chunk) {
		uint32_t count = 0;
		for (uint32_t i = chunk * kChunk; i < end && i < (chunk + 1) * kChunk; ++i)
			count += keep(i) ? 1 : 0;
		counts[chunk] = count;
	});
	const uint32_t count = Offsets(scratch, counts, numChunks);
	selected.Resize(count);
	uint32_t* out = selected.Data();
	ForEach(numChunks, [=] __device__(uint32_t chunk) {
		uint32_t at = counts[chunk];
		if (at == counts[chunk + 1])
			return;
		for (uint32_t i = chunk * kChunk; i < end && i < (chunk + 1) * kChunk; ++i)
			if (keep(i))
				out[at++] = i;
	});
	return count;
}

// What is joined, by pairs, in any order and at the same time. `parent` starts with each
// as its own.
struct Groups
{
	uint32_t* parent; // in the same group and no higher

	// The lowest of a group, when all joins are done. Writes nothing, so that each may
	// put its own in `parent` at the same time.
	__device__ uint32_t First(uint32_t i) const
	{
		for (uint32_t above = Load(i); above != i; above = Load(i))
			i = above;
		return i;
	}
	__device__ void Join(uint32_t a, uint32_t b) const
	{
		for (a = Climb(a), b = Climb(b); a != b; a = Climb(a), b = Climb(b)) {
			const uint32_t lower = a < b ? a : b, higher = a < b ? b : a;
			// (another may have joined the higher one in between: on from there, and so
			// further down each time, however old what Load() sees is)
			a = atomicCAS(&parent[higher], higher, lower);
			if (a == higher)
				return;
			b = lower;
		}
	}

	private:
	// What others write at the same time, each time from memory. An old value is one of
	// the group still: all that is ever written is further down.
	__device__ uint32_t Load(uint32_t i) const { return static_cast<const volatile uint32_t*>(parent)[i]; }
	// First() as of now, with the way there left half as long for who comes next
	__device__ uint32_t Climb(uint32_t i) const
	{
		uint32_t at = Load(i);
		for (uint32_t above = Load(at); above != at; above = Load(at)) {
			static_cast<volatile uint32_t*>(parent)[i] = above;
			i = at;
			at = above;
		}
		return at;
	}
};

struct AsIs
{
	template <typename T>
	__device__ T operator()(T value) const { return value; }
};

// Leaves of a row what is at these places, in this order, each changed by `change`, and
// room for `room` in all.
template <typename T, typename Change = AsIs>
void Keep(Array<T>& row, const Array<uint32_t>& places, size_t room = 0, Change change = {})
{
	Array<T> kept(std::max(room, places.Size()));
	kept.Resize(places.Size());
	const uint32_t* place = places.Data();
	const T* from = row.Data();
	T* to = kept.Data();
	ForEach(places.Size(), [=] __device__(uint32_t i) { to[i] = change(from[place[i]]); });
	row.Swap(kept);
}

// sorts the pairs by key; stable
template <typename Key>
void SortPairs(Scratch& scratch, Array<Key>& keys, Array<uint32_t>& values, int bits)
{
	const size_t size = keys.Size();
	Array<Key> otherKeys(size);
	Array<uint32_t> otherValues(size);
	cub::DoubleBuffer<Key> k(keys.Data(), otherKeys.Data());
	cub::DoubleBuffer<uint32_t> v(values.Data(), otherValues.Data());
	size_t bytes = 0;
	cub::DeviceRadixSort::SortPairs(nullptr, bytes, k, v, size, 0, bits);
	scratch.memory.Resize(bytes);
	Ensure(cub::DeviceRadixSort::SortPairs(scratch.memory.Data(), bytes, k, v, size, 0, bits), "sort");
	if (k.Current() != keys.Data())
		keys.Swap(otherKeys);
	if (v.Current() != values.Data())
		values.Swap(otherValues);
}

} // namespace gpu
} // namespace halfmesh
