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

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace halfmesh {
namespace gpu {

inline void Ensure(cudaError_t status, const char* what)
{
	if (status != cudaSuccess)
		throw std::runtime_error(std::string("GPU decimation: ") + what + ": " + cudaGetErrorString(status));
}

// Device memory that grows and never shrinks; what it held is lost when it grows,
// unless asked to be kept.
template <typename T>
class Array
{
	public:
	Array() = default;
	explicit Array(size_t size) { Resize(size); }
	Array(const Array&) = delete;
	Array& operator=(const Array&) = delete;
	~Array() { cudaFree(data); }

	void Resize(size_t newSize, bool keep = false)
	{
		if (newSize > capacity) {
			const size_t grown = keep || capacity ? newSize + newSize / 4 : newSize;
			T* larger = nullptr;
			Ensure(cudaMalloc(&larger, grown * sizeof(T)), "out of memory");
			if (keep && size)
				Ensure(cudaMemcpy(larger, data, size * sizeof(T), cudaMemcpyDeviceToDevice), "copy");
			cudaFree(data);
			data = larger;
			capacity = grown;
		}
		size = newSize;
	}
	void Upload(const T* from, size_t count)
	{
		Resize(count);
		Ensure(cudaMemcpy(data, from, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
	}
	void Download(T* to, size_t count) const { Ensure(cudaMemcpy(to, data, count * sizeof(T), cudaMemcpyDeviceToHost), "download"); }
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
	Array<uint32_t> flags, offsets;
};

// offsets[i] = the sum of the counts before i, for i up to and with `size`, which
// needs one more entry in both; returns the whole sum
inline uint32_t Offsets(Scratch& scratch, uint32_t* counts, uint32_t* offsets, size_t size)
{
	ForEach(1, [=] __device__(uint32_t) { counts[size] = 0; });
	size_t bytes = 0;
	cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, offsets, static_cast<int>(size + 1));
	scratch.memory.Resize(bytes);
	Ensure(cub::DeviceScan::ExclusiveSum(scratch.memory.Data(), bytes, counts, offsets, static_cast<int>(size + 1)), "scan");
	uint32_t total = 0;
	Ensure(cudaMemcpy(&total, offsets + size, sizeof(total), cudaMemcpyDeviceToHost), "download");
	return total;
}

// the indices below `size` that `keep` is true for, in their order
template <typename Keep>
uint32_t Select(Scratch& scratch, size_t size, Array<uint32_t>& selected, Keep keep)
{
	scratch.flags.Resize(size + 1);
	scratch.offsets.Resize(size + 1);
	uint32_t *flags = scratch.flags.Data(), *offsets = scratch.offsets.Data();
	ForEach(size, [=] __device__(uint32_t i) { flags[i] = keep(i) ? 1u : 0u; });
	const uint32_t count = Offsets(scratch, flags, offsets, size);
	selected.Resize(count);
	uint32_t* out = selected.Data();
	ForEach(size, [=] __device__(uint32_t i) {
		if (flags[i])
			out[offsets[i]] = i;
	});
	return count;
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
