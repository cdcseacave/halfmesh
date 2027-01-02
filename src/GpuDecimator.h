/*
* GpuDecimator.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The distance bound on the GPU: a piece repaired, its holes closed, its small
// components dropped and the whole collapse loop, from the input to the faces that are
// left. Plain arrays in and out, so that neither side sees the other's compiler.
// Library-internal header.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace halfmesh {
namespace gpu {

// The surface around the holes to close, for the host to close them: each vertex on
// the rim of one has all its faces here.
struct HoleStrip
{
	std::vector<float> positions; // three per vertex
	std::vector<float> maxError; // the caller's, squared
	std::vector<uint8_t> rim; // whether the vertex is on the rim of a hole to close
	std::vector<double> area; // of the component, for a vertex on a rim
	// The host changes the faces where it welds a rim, and puts those of the fills
	// behind them. A vertex past the ones above is the next of the new ones.
	std::vector<uint32_t> faces;
	std::vector<float> newPositions, newMaxError;
	unsigned numClosed{0};
};

// Positions and faces are three values each. The rest as in SimplifyParams, per
// vertex; null: not given.
struct DecimateInput
{
	bool onDevice{false}; // all of it is in device memory, and so is then the output
	const float* positions{nullptr};
	const uint32_t* faces{nullptr};
	const float* maxError{nullptr};
	const uint8_t* locked{nullptr};
	const uint8_t* lockBoundaryMask{nullptr};
	size_t numVertices{0}, numFaces{0};
	// SimplifyParams::reference; without one the input is its own
	const float* refPositions{nullptr};
	const uint32_t* refFaces{nullptr};
	const float* refMaxError{nullptr};
	size_t numRefVertices{0}, numRefFaces{0};
	bool lockBoundary{false};
	float maxNormalChange{0}, minAngle{0};
	float regularize{0};
	bool repair{true}; // false: an input that needs any is refused
	// Mesh::CloseHolesParams; null: no hole is closed
	std::function<void(HoleStrip&)> closeHoles;
	unsigned maxHoleEdges{0};
	const uint8_t* exclude{nullptr};
	const uint8_t* only{nullptr};
	// Mesh::ComponentParams
	unsigned minFaces{0};
	double minArea{0};
	const uint8_t* keep{nullptr};

	// all of the caller's arrays
	std::array<const void*, 11> Rows() const { return {positions, faces, maxError, locked, lockBoundaryMask, refPositions, refFaces, refMaxError, exclude, only, keep}; }
#ifdef HALFMESH_TEST_HOOKS
	bool countFaults{false}; // checks the connectivity after each round
#endif
};

// One of the two, as DecimateInput::onDevice says.
template <typename T>
struct OutputRow
{
	std::vector<T> host;
	std::shared_ptr<T> device;
};

// As in SimplifyArraysResult. A vertex that came with no positive bound has 0 in
// `maxError` when it is on the host.
struct DecimateOutput
{
	size_t numVertices{0}, numFaces{0};
	OutputRow<float> positions, maxError, error;
	OutputRow<uint32_t> faces, origin, faceOrigin;
	float maxRatio{0}; // largest squared ratio of a distance to its tolerance
	size_t numSplit{0}, numDropped{0}, numDroppedFaces{0}; // of the input, as RepairStats
	unsigned holesClosed{0}, componentsRemoved{0};
#ifdef HALFMESH_TEST_HOOKS
	unsigned numRounds{0};
	size_t numFaults{0};
#endif
};

bool Available();

// Whether all of these, null ones aside, are memory of one device; it is then the one
// the calling thread uses. Returns the device it used before, or -1.
int UseDeviceOf(std::span<const void* const> rows);
void UseDevice(int device);

// False when the input is refused. Throws std::runtime_error when the device fails or
// has no memory left, and std::invalid_argument for values in device memory that the
// host would have refused.
bool Decimate(const DecimateInput& input, DecimateOutput& output);

} // namespace gpu
} // namespace halfmesh
