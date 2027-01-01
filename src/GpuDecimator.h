/*
* GpuDecimator.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// The distance bound on the GPU: the whole collapse loop, from the connectivity of
// the input to the faces that are left. Plain arrays in and out, so that neither
// side sees the other's compiler. Library-internal header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace halfmesh {
namespace gpu {

// Positions and faces are three values each. The rest as in SimplifyParams, per
// vertex; null: not given.
struct DecimateInput
{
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
#ifdef HALFMESH_TEST_HOOKS
	bool countFaults{false}; // checks the connectivity after each round
#endif
};

// As in SimplifyArraysResult, the distances not squared.
struct DecimateOutput
{
	std::vector<float> positions;
	std::vector<uint32_t> faces;
	std::vector<float> maxError;
	std::vector<float> error;
	std::vector<uint32_t> origin;
	std::vector<uint32_t> faceOrigin;
	float maxRatio{0}; // largest squared ratio of a distance to its tolerance
	size_t numSplit{0}, numDropped{0}; // vertices of the input, as RepairStats
#ifdef HALFMESH_TEST_HOOKS
	unsigned numRounds{0};
	size_t numFaults{0};
#endif
};

bool Available();

// False when the input is refused, or a face of it repeats a vertex or another face,
// which is for RepairArrays(): nothing is done then. Throws std::runtime_error when
// the device fails or has no memory left.
bool Decimate(const DecimateInput& input, DecimateOutput& output);

} // namespace gpu
} // namespace halfmesh
