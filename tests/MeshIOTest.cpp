/*
* MeshIOTest.cpp
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Mesh I/O tests: PLY round-trip (Mesh::Load / Mesh::SavePLY), glTF
// save + load round-trip (Mesh::SaveGLTF / Mesh::LoadGLTF), OBJ (Mesh::LoadOBJ /
// Mesh::SaveOBJ), and mesh.ply-based TriangleKdTree tests.

#include <gtest/gtest.h>

#include <halfmesh/Mesh.h>
#include <halfmesh/TriangleKDTree.h>
#include <halfmesh/Util/Geometry.h>
#include <halfmesh/Util/Assert.h>

#include <opencv2/imgcodecs.hpp>
#include <tiny_gltf.h>

// tinygltf is built with TINYGLTF_NO_STB_IMAGE[_WRITE] (see the top-level
// CMakeLists), so a bare tinygltf::TinyGLTF has no image codec: the tests that
// drive one directly install halfmesh's OpenCV-backed callbacks, exactly as
// Mesh::LoadGLTF / Mesh::SaveGLTF do. src/ is on this target's include path.
#include "GltfImageCodec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Helpers shared by KdTree tests
// ---------------------------------------------------------------------------

inline unsigned RandomRange(unsigned start, unsigned end)
{
	return start + static_cast<unsigned>(std::round((end - start - 1) * (static_cast<double>(std::rand()) / RAND_MAX)));
}

inline Eigen::Vector3f RandomBarycenter()
{
	Eigen::Vector3f bary = Eigen::Vector3f::Random();
	if (bary.x() < 0)
		bary.x() *= -1;
	if (bary.y() < 0)
		bary.y() *= -1;
	while (bary.x() + bary.y() > 1) {
		bary.x() *= 0.5f;
		bary.y() *= 0.5f;
	}
	bary.z() = 1.f - (bary.x() + bary.y());
	return bary;
}

// Path to the test mesh (committed to data/ in the repo root).
std::string TestMeshPath()
{
	// __FILE__ is tests/MeshIOTest.cpp → go one level up.
	return (std::filesystem::path(__FILE__).parent_path()
	        / "data" / "mesh.ply")
	    .string();
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// PLY round-trip
// ---------------------------------------------------------------------------
TEST(MeshIoTest, PLYRoundTrip)
{
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()))
	    << "Load failed for: " << TestMeshPath();
	ASSERT_FALSE(mesh.Empty());

	const std::size_t originalVertices = mesh.vertices.size();
	const std::size_t originalFaces = mesh.faces.size();

	// Save to a temp file
	const std::string tmp = (std::filesystem::temp_directory_path() / "halfmesh_roundtrip.ply").string();
	ASSERT_TRUE(mesh.SavePLY(tmp, /*binary=*/true));

	// Reload
	halfmesh::Mesh mesh2;
	ASSERT_TRUE(mesh2.Load(tmp));
	ASSERT_FALSE(mesh2.Empty());

	// Topology must be identical after round-trip
	EXPECT_EQ(mesh2.vertices.size(), originalVertices);
	EXPECT_EQ(mesh2.faces.size(), originalFaces);

	// Vertex positions must match within float precision
	for (std::size_t i = 0; i < originalVertices; ++i) {
		EXPECT_NEAR((mesh2.vertices[i] - mesh.vertices[i]).norm(), 0.f, 1e-5f)
		    << "vertex " << i << " mismatch";
	}
}

// ---------------------------------------------------------------------------
// glTF save smoke-test (no texture)
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLTFSaveSmoke)
{
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	ASSERT_FALSE(mesh.Empty());

	const std::string tmpGlb = (std::filesystem::temp_directory_path() / "halfmesh_smoke.glb").string();
	EXPECT_TRUE(mesh.Save(tmpGlb, /*binary=*/true));
	EXPECT_TRUE(std::filesystem::exists(tmpGlb));
	EXPECT_GT(std::filesystem::file_size(tmpGlb), 0u);
}

// ---------------------------------------------------------------------------
// Save dispatch — unknown extension returns false
// ---------------------------------------------------------------------------
TEST(MeshIoTest, SaveUnknownExtension)
{
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	EXPECT_FALSE(mesh.Save("/tmp/halfmesh_test.xyz"));
}

// ---------------------------------------------------------------------------
// mesh.ply-based TriangleKdTree test — NearestPoint on surface
// TriangleKdTree surface iteration tests
// ---------------------------------------------------------------------------
TEST(MeshKdTreeOnRealMesh, NearestPointOnSurface)
{
	std::srand(42);
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	ASSERT_FALSE(mesh.Empty());

	halfmesh::TriangleKdTree tree(mesh);

	const unsigned itersSurface = 100;
	for (unsigned iter = 0; iter < itersSurface; ++iter) {
		const unsigned idxFace = RandomRange(0, static_cast<unsigned>(mesh.faces.size()));
		const halfmesh::Mesh::Face& face = mesh.faces[idxFace];
		const Eigen::Vector3f bary = RandomBarycenter();
		const Eigen::Vector3f X =
		    mesh.vertices[face.x()] * bary.x() + mesh.vertices[face.y()] * bary.y() + mesh.vertices[face.z()] * bary.z();
		const halfmesh::TriangleKdTree::NearestNeighbor nn = tree.NearestPoint(X);
		// A point sampled on a face should map back to that face with zero dist
		EXPECT_EQ(nn.idxFace, idxFace)
		    << "iter=" << iter << " expected face " << idxFace
		    << " got " << nn.idxFace;
		EXPECT_NEAR(nn.dist, 0.f, 1e-4f) << "iter=" << iter;
	}
}

// ---------------------------------------------------------------------------
// mesh.ply-based TriangleKdTree test — NearestPoint brute-force comparison
// TriangleKdTree volume iteration tests
// ---------------------------------------------------------------------------
TEST(MeshKdTreeOnRealMesh, NearestPointVsBruteForce)
{
	std::srand(42);
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	ASSERT_FALSE(mesh.Empty());

	halfmesh::TriangleKdTree tree(mesh);

	const Eigen::Vector3f hsize = tree.GetAABBox().sizes() / 2;
	const Eigen::Vector3f center = tree.GetAABBox().center();

	const unsigned itersVolume = 50;
	for (unsigned iter = 0; iter < itersVolume; ++iter) {
		const Eigen::Vector3f X = center + hsize.cwiseProduct(Eigen::Vector3f::Random());
		const halfmesh::TriangleKdTree::NearestNeighbor nn = tree.NearestPoint(X);

		// Brute-force
		halfmesh::Mesh::FIndex bestIdx = math::NO_ID;
		Eigen::Vector3f bestNearest;
		halfmesh::Mesh::Type bestDist = std::numeric_limits<halfmesh::Mesh::Type>::max();
		FOREACHIDX (halfmesh::Mesh::FIndex, iF, mesh.faces) {
			const halfmesh::Mesh::Face& face = mesh.faces[iF];
			Eigen::Vector3f nearest;
			const halfmesh::Mesh::Type d = math::DistanceBetweenTriangleAndPoint(
			    mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]],
			    X, &nearest);
			if (bestDist > d) {
				bestDist = d;
				bestNearest = nearest;
				bestIdx = iF;
			}
		}
		EXPECT_NEAR(nn.dist, bestDist, 1e-4f) << "iter=" << iter;
		EXPECT_NEAR((nn.nearest - bestNearest).norm(), 0.f, 1e-4f) << "iter=" << iter;
	}
}

// ---------------------------------------------------------------------------
// GLB TEXCOORD_0 regression: UV-only mesh (no texture image) must still
// emit TEXCOORD_0 in the saved GLB.
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLBUVOnlyHasTexcoord0)
{
	// Build a minimal two-triangle mesh with per-face-corner UV coordinates.
	// This simulates what GenerateAtlas produces: faceTexcoords filled with
	// normalized [0,1] UVs but no texturesDiffuse image.
	halfmesh::Mesh mesh;
	// Four vertices forming a unit square
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 1.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	// Two triangles
	mesh.faces = {
	    halfmesh::Mesh::Face(0, 1, 2),
	    halfmesh::Mesh::Face(0, 2, 3),
	};
	// Per-face-corner UV coords (atlas-style, already normalized [0,1])
	// 2 faces × 3 corners = 6 UVs
	mesh.faceTexcoords = {
	    {0.f, 0.f},
	    {1.f, 0.f},
	    {1.f, 1.f}, // face 0
	    {0.f, 0.f},
	    {1.f, 1.f},
	    {0.f, 1.f}, // face 1
	};
	// No texturesDiffuse — UV-only path
	ASSERT_TRUE(mesh.HasTextureCoordinates());
	ASSERT_FALSE(mesh.HasTexture());

	const std::string tmpGlb = (std::filesystem::temp_directory_path() / "halfmesh_uv_only.glb").string();
	ASSERT_TRUE(mesh.Save(tmpGlb, /*binary=*/true));
	ASSERT_TRUE(std::filesystem::exists(tmpGlb));

	// Parse back with tinygltf and verify TEXCOORD_0 is present
	tinygltf::TinyGLTF loader;
	halfmesh::detail::SetGltfImageCodec(loader);
	tinygltf::Model model;
	std::string err, warn;
	ASSERT_TRUE(loader.LoadBinaryFromFile(&model, &err, &warn, tmpGlb))
	    << "tinygltf load error: " << err;

	ASSERT_FALSE(model.meshes.empty());
	ASSERT_FALSE(model.meshes[0].primitives.empty());
	const tinygltf::Primitive& prim = model.meshes[0].primitives[0];
	EXPECT_TRUE(prim.attributes.count("TEXCOORD_0") > 0)
	    << "UV-only GLB must have TEXCOORD_0 attribute";

	// Verify accessor count matches vertex count (per-vertex layout)
	if (prim.attributes.count("TEXCOORD_0")) {
		const int accIdx = prim.attributes.at("TEXCOORD_0");
		ASSERT_GE(accIdx, 0);
		ASSERT_LT(accIdx, static_cast<int>(model.accessors.size()));
		const size_t uvCount = model.accessors[accIdx].count;
		const size_t posCount = model.accessors[prim.attributes.at("POSITION")].count;
		EXPECT_EQ(uvCount, posCount)
		    << "TEXCOORD_0 accessor count must match POSITION accessor count";
		EXPECT_GT(uvCount, 0u);
	}
}

// ---------------------------------------------------------------------------
// Confirm textured path still emits texture + UVs (regression guard).
// Uses a minimal mesh with a 2×2 texture image.
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLBTexturedPathPreserved)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	// Pixel-space UVs (absolute, matching a 2×2 texture)
	mesh.faceTexcoords = {
	    {0.f, 0.f},
	    {2.f, 0.f},
	    {0.f, 2.f},
	};
	// Add a minimal 2×2 diffuse texture image (BGR, 8-bit)
	cv::Mat tex(2, 2, CV_8UC3, cv::Scalar(200, 100, 50));
	mesh.texturesDiffuse.emplace_back(tex);
	ASSERT_TRUE(mesh.HasTexture());

	const std::string tmpGlb = (std::filesystem::temp_directory_path() / "halfmesh_textured.glb").string();
	ASSERT_TRUE(mesh.Save(tmpGlb, /*binary=*/true));
	ASSERT_TRUE(std::filesystem::exists(tmpGlb));

	tinygltf::TinyGLTF loader;
	halfmesh::detail::SetGltfImageCodec(loader);
	tinygltf::Model model;
	std::string err, warn;
	ASSERT_TRUE(loader.LoadBinaryFromFile(&model, &err, &warn, tmpGlb))
	    << "tinygltf load error: " << err;

	ASSERT_FALSE(model.meshes.empty());
	ASSERT_FALSE(model.meshes[0].primitives.empty());
	const tinygltf::Primitive& prim = model.meshes[0].primitives[0];
	EXPECT_TRUE(prim.attributes.count("TEXCOORD_0") > 0)
	    << "Textured GLB must have TEXCOORD_0 attribute";
	EXPECT_FALSE(model.images.empty())
	    << "Textured GLB must have an embedded texture image";
	EXPECT_FALSE(model.materials.empty());
	if (!model.materials.empty()) {
		EXPECT_GE(model.materials[0].pbrMetallicRoughness.baseColorTexture.index, 0)
		    << "Textured GLB material must reference a texture";
	}
}

// ---------------------------------------------------------------------------
// SaveGLTF's imageFormat / embedImages parameters.
//
// tinygltf chooses its encoder from the image filename extension, which it
// derives from the glTF mimeType -- so asserting on the emitted URI is what
// actually proves the format reached the encoder.  Saved as .gltf (not .glb)
// so the JSON, and with it the URI, is readable straight out of the file.
// ---------------------------------------------------------------------------
namespace {
// Two disjoint triangles, one per texture blob.
halfmesh::Mesh TwoBlobTexturedMesh()
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	    halfmesh::Mesh::Vertex(2.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(3.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(2.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2), halfmesh::Mesh::Face(3, 4, 5)};
	mesh.faceTexcoords = {
	    {0.f, 0.f},
	    {2.f, 0.f},
	    {0.f, 2.f},
	    {0.f, 0.f},
	    {2.f, 0.f},
	    {0.f, 2.f},
	};
	mesh.faceTexblobs = {0, 1}; // face-indexed on input
	mesh.texturesDiffuse.emplace_back(cv::Mat(2, 2, CV_8UC3, cv::Scalar(200, 100, 50)));
	mesh.texturesDiffuse.emplace_back(cv::Mat(2, 2, CV_8UC3, cv::Scalar(10, 220, 30)));
	return mesh;
}

std::string ReadWholeFile(const std::string& path)
{
	std::ifstream f(path, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
} // anonymous namespace

TEST(MeshIoTest, SaveGLTFEmbeddedImageFormat)
{
	halfmesh::Mesh mesh = TwoBlobTexturedMesh();
	ASSERT_TRUE(mesh.HasTexture());

	const std::string jpgPath =
	    (std::filesystem::temp_directory_path() / "halfmesh_fmt_jpg.gltf").string();
	ASSERT_TRUE(mesh.SaveGLTF(jpgPath, /*binary=*/false, halfmesh::Mesh::ImageFormat::JPG,
	                          /*embedImages=*/true));
	const std::string jpgJson = ReadWholeFile(jpgPath);
	EXPECT_NE(jpgJson.find("data:image/jpeg;base64,"), std::string::npos)
	    << "JPG + embedImages must inline a JPEG data URI";
	EXPECT_EQ(jpgJson.find("data:image/png;base64,"), std::string::npos);

	const std::string pngPath =
	    (std::filesystem::temp_directory_path() / "halfmesh_fmt_png.gltf").string();
	ASSERT_TRUE(mesh.SaveGLTF(pngPath, /*binary=*/false, halfmesh::Mesh::ImageFormat::PNG,
	                          /*embedImages=*/true));
	const std::string pngJson = ReadWholeFile(pngPath);
	EXPECT_NE(pngJson.find("data:image/png;base64,"), std::string::npos)
	    << "PNG + embedImages must inline a PNG data URI";
	EXPECT_EQ(pngJson.find("data:image/jpeg;base64,"), std::string::npos);

	// The default still embeds JPEG, so existing callers are unaffected.
	const std::string defPath =
	    (std::filesystem::temp_directory_path() / "halfmesh_fmt_default.gltf").string();
	ASSERT_TRUE(mesh.SaveGLTF(defPath, /*binary=*/false));
	EXPECT_NE(ReadWholeFile(defPath).find("data:image/jpeg;base64,"), std::string::npos);
}

// Each blob must land in its OWN sidecar: the images are named per blob, and a
// shared name would have every blob overwrite, and then reference, one file.
TEST(MeshIoTest, SaveGLTFExternalImagesArePerBlob)
{
	halfmesh::Mesh mesh = TwoBlobTexturedMesh();
	ASSERT_TRUE(mesh.HasTexture());

	const std::filesystem::path dir =
	    std::filesystem::temp_directory_path() / "halfmesh_gltf_external";
	std::filesystem::remove_all(dir);
	std::filesystem::create_directories(dir);
	const std::string outPath = (dir / "scene.gltf").string();

	ASSERT_TRUE(mesh.SaveGLTF(outPath, /*binary=*/false, halfmesh::Mesh::ImageFormat::PNG,
	                          /*embedImages=*/false));

	const std::filesystem::path tex0 = dir / "scene_diffuse00.png";
	const std::filesystem::path tex1 = dir / "scene_diffuse01.png";
	EXPECT_TRUE(std::filesystem::exists(tex0)) << "missing sidecar: " << tex0;
	EXPECT_TRUE(std::filesystem::exists(tex1)) << "missing sidecar: " << tex1;
	EXPECT_GT(std::filesystem::file_size(tex0), 0u);

	// Nothing inlined, and both sidecars referenced.
	const std::string json = ReadWholeFile(outPath);
	EXPECT_EQ(json.find("data:image/"), std::string::npos)
	    << "embedImages=false must not inline any image";
	EXPECT_NE(json.find("scene_diffuse00.png"), std::string::npos);
	EXPECT_NE(json.find("scene_diffuse01.png"), std::string::npos);

	std::filesystem::remove_all(dir);
}

// An empty texture (what a missing sidecar loads as) keeps its blob's UVs and is
// saved without an image, like SavePLY; its sibling is written as usual.
TEST(MeshIoTest, SaveGLTFEmptyTextureDegradesGracefully)
{
	halfmesh::Mesh mesh = TwoBlobTexturedMesh();
	mesh.texturesDiffuse[1] = cv::Mat();
	ASSERT_TRUE(mesh.HasTexture());
	const size_t numFaces = mesh.faces.size();

	const std::string path =
	    (std::filesystem::temp_directory_path() / "halfmesh_empty_tex.gltf").string();
	ASSERT_TRUE(mesh.SaveGLTF(path, /*binary=*/false));

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadGLTF(path));
	EXPECT_EQ(reloaded.faces.size(), numFaces);
	EXPECT_EQ(reloaded.faceTexcoords.size(), numFaces * 3) << "every blob keeps its UVs";
	EXPECT_EQ(reloaded.texturesDiffuse.size(), 1u) << "only the non-empty texture is written";
	std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
// glTF coordinate-frame contract.
//
// halfmesh is z-up in memory; glTF is y-up by specification.  SaveGLTF writes
// the vertex buffer untouched and declares the z-up -> y-up rotation as a
// matrix on the root node; LoadGLTF flattens the hierarchy and undoes exactly
// that.  Both matrices are signed permutations, so their product is the
// identity in exact arithmetic -- the round-trip is asserted bit-for-bit here,
// not by rotation invariants.  The tests below pin the three halves of the
// contract that can drift apart independently: the round-trip, the rotation
// still being present in the file, and a foreign y-up file landing in
// halfmesh's frame.
// ---------------------------------------------------------------------------
namespace {

bool SameVertex(const halfmesh::Mesh::Vertex& a, const halfmesh::Mesh::Vertex& b)
{
	return a.x() == b.x() && a.y() == b.y() && a.z() == b.z();
}

// The z-up -> y-up rotation SaveGLTF is required to put on the root node,
// column-major as glTF stores it.
const std::vector<double>& ExpectedYUpMatrix()
{
	static const std::vector<double> m{1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1};
	return m;
}

// Minimal single-primitive glTF with an explicit root-node matrix, standing in
// for a file from some other exporter.  Positions are written verbatim, so the
// caller controls exactly what frame the file claims to be in.
bool WriteMinimalGLTF(const std::string& path, const std::vector<float>& positions,
                      const std::vector<uint32_t>& indices, const std::vector<double>& nodeMatrix,
                      size_t idxStride = sizeof(uint32_t))
{
	tinygltf::Model model;

	tinygltf::Buffer buffer;
	const size_t posBytes = positions.size() * sizeof(float);
	const size_t idxBytes = (indices.size() - 1) * idxStride + sizeof(uint32_t);
	buffer.data.assign(posBytes + idxBytes, 0);
	std::memcpy(buffer.data.data(), positions.data(), posBytes);
	for (size_t i = 0; i < indices.size(); ++i)
		std::memcpy(buffer.data.data() + posBytes + i * idxStride, &indices[i], sizeof(uint32_t));
	model.buffers.push_back(std::move(buffer));

	tinygltf::BufferView posView;
	posView.buffer = 0;
	posView.byteOffset = 0;
	posView.byteLength = posBytes;
	tinygltf::BufferView idxView;
	idxView.buffer = 0;
	idxView.byteOffset = posBytes;
	idxView.byteLength = idxBytes;
	if (idxStride != sizeof(uint32_t))
		idxView.byteStride = idxStride;
	model.bufferViews = {std::move(posView), std::move(idxView)};

	// POSITION accessors are required to carry min/max, and tinygltf's writer
	// emits what it is given -- a validating reader would reject the file.
	std::vector<double> lo{positions[0], positions[1], positions[2]}, hi = lo;
	for (size_t v = 3; v < positions.size(); v += 3)
		for (int c = 0; c < 3; ++c) {
			lo[c] = std::min(lo[c], static_cast<double>(positions[v + c]));
			hi[c] = std::max(hi[c], static_cast<double>(positions[v + c]));
		}
	tinygltf::Accessor posAcc;
	posAcc.bufferView = 0;
	posAcc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
	posAcc.count = positions.size() / 3;
	posAcc.type = TINYGLTF_TYPE_VEC3;
	posAcc.minValues = std::move(lo);
	posAcc.maxValues = std::move(hi);
	tinygltf::Accessor idxAcc;
	idxAcc.bufferView = 1;
	idxAcc.componentType = TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT;
	idxAcc.count = indices.size();
	idxAcc.type = TINYGLTF_TYPE_SCALAR;
	model.accessors = {std::move(posAcc), std::move(idxAcc)};

	tinygltf::Primitive prim;
	prim.attributes["POSITION"] = 0;
	prim.indices = 1;
	prim.mode = TINYGLTF_MODE_TRIANGLES;
	tinygltf::Mesh gltfMesh;
	gltfMesh.primitives.push_back(std::move(prim));
	model.meshes.push_back(std::move(gltfMesh));

	tinygltf::Node node;
	node.mesh = 0;
	node.matrix = nodeMatrix;
	model.nodes.push_back(std::move(node));

	tinygltf::Scene scene;
	scene.nodes.push_back(0);
	model.scenes.push_back(std::move(scene));
	model.defaultScene = 0;
	model.asset.version = "2.0";
	model.asset.generator = "halfmesh-test";

	tinygltf::TinyGLTF writer;
	halfmesh::detail::SetGltfImageCodec(writer);
	return writer.WriteGltfSceneToFile(&model, path, /*embedImages=*/true,
	                                   /*embedBuffers=*/true, /*prettyPrint=*/true,
	                                   /*writeBinary=*/false);
}

} // anonymous namespace

// An index accessor whose bufferView byteStride exceeds the element size must
// still decode every index in full (values above 255 catch a one-byte read).
TEST(MeshIoTest, GLTFStridedUint32Indices)
{
	std::vector<float> positions;
	for (int v = 0; v < 300; ++v)
		positions.insert(positions.end(), {static_cast<float>(v), static_cast<float>(v % 7), 0.f});
	const std::vector<uint32_t> indices = {0, 257, 299};
	const std::vector<double> identity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
	for (size_t stride : {size_t(8), size_t(12)}) {
		SCOPED_TRACE("byteStride " + std::to_string(stride));
		const std::string path = (std::filesystem::temp_directory_path() / "halfmesh_strided_idx.gltf").string();
		ASSERT_TRUE(WriteMinimalGLTF(path, positions, indices, identity, stride));
		halfmesh::Mesh mesh;
		ASSERT_TRUE(mesh.Load(path));
		ASSERT_EQ(mesh.faces.size(), 1u);
		std::vector<uint32_t> got;
		for (int c = 0; c < 3; ++c)
			got.push_back(mesh.faces[0][c]);
		std::sort(got.begin(), got.end());
		EXPECT_EQ(got, indices);
	}
}

// Save -> Load must be an identity.  mesh.ply carries no UVs, so SaveGLTF takes
// its no-split path and vertex *indices* survive too, which lets this compare
// the arrays element-wise rather than only the corner positions.
TEST(MeshIoTest, GLTFGeometryRoundTrip)
{
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	ASSERT_FALSE(mesh.Empty());
	ASSERT_TRUE(mesh.faceTexcoords.empty())
	    << "fixture gained UVs: SaveGLTF would split seams and the index-wise "
	       "comparison below would no longer be the right assertion";

	const std::string tmpGlb = (std::filesystem::temp_directory_path() / "halfmesh_roundtrip.glb").string();
	ASSERT_TRUE(mesh.Save(tmpGlb, /*binary=*/true));

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.Load(tmpGlb)) << "LoadGLTF failed for: " << tmpGlb;

	ASSERT_EQ(reloaded.vertices.size(), mesh.vertices.size());
	ASSERT_EQ(reloaded.faces.size(), mesh.faces.size());

	size_t moved = 0;
	size_t firstMoved = 0;
	for (size_t i = 0; i < mesh.vertices.size(); ++i)
		if (!SameVertex(reloaded.vertices[i], mesh.vertices[i]))
			if (moved++ == 0)
				firstMoved = i;
	EXPECT_EQ(moved, 0u) << "glTF round-trip is not an identity; first at vertex "
	                     << firstMoved << ": " << mesh.vertices[firstMoved].transpose()
	                     << " -> " << reloaded.vertices[firstMoved].transpose();

	size_t changed = 0;
	for (size_t i = 0; i < mesh.faces.size(); ++i)
		if (reloaded.faces[i] != mesh.faces[i])
			++changed;
	EXPECT_EQ(changed, 0u) << "face indices changed across the glTF round-trip";
}

// .gltf and .glb are the same codec in a different container, so they must
// agree exactly -- the ASCII path base64-encodes the buffer and is the one that
// could plausibly drift.
TEST(MeshIoTest, GLTFAsciiAndBinaryRoundTripAgree)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.5f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 2.25f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 0.f, -3.75f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2), halfmesh::Mesh::Face(0, 2, 3)};

	const auto tmp = std::filesystem::temp_directory_path();
	const std::string asciiPath = (tmp / "halfmesh_frame_ascii.gltf").string();
	const std::string binaryPath = (tmp / "halfmesh_frame_binary.glb").string();
	ASSERT_TRUE(mesh.SaveGLTF(asciiPath, /*binary=*/false));
	ASSERT_TRUE(mesh.SaveGLTF(binaryPath, /*binary=*/true));

	halfmesh::Mesh fromAscii, fromBinary;
	ASSERT_TRUE(fromAscii.Load(asciiPath));
	ASSERT_TRUE(fromBinary.Load(binaryPath));

	ASSERT_EQ(fromAscii.vertices.size(), mesh.vertices.size());
	ASSERT_EQ(fromBinary.vertices.size(), mesh.vertices.size());
	for (size_t i = 0; i < mesh.vertices.size(); ++i) {
		EXPECT_TRUE(SameVertex(fromAscii.vertices[i], mesh.vertices[i]))
		    << ".gltf round-trip moved vertex " << i;
		EXPECT_TRUE(SameVertex(fromBinary.vertices[i], mesh.vertices[i]))
		    << ".glb round-trip moved vertex " << i;
	}
}

// The rotation must stay in the *file*.  Without this, a future change could
// make the round-trip pass by dropping the node matrix from the export, which
// would silently start shipping y-down models to every glTF viewer.
TEST(MeshIoTest, GLTFExportDeclaresYUpOnTheRootNode)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};

	const std::string out = (std::filesystem::temp_directory_path() / "halfmesh_yup_contract.gltf").string();
	ASSERT_TRUE(mesh.SaveGLTF(out, /*binary=*/false));

	tinygltf::Model model;
	tinygltf::TinyGLTF loader;
	halfmesh::detail::SetGltfImageCodec(loader);
	std::string err, warn;
	ASSERT_TRUE(loader.LoadASCIIFromFile(&model, &err, &warn, out)) << err;
	ASSERT_FALSE(model.nodes.empty());
	ASSERT_EQ(model.nodes[0].matrix.size(), 16u)
	    << "root node lost its z-up -> y-up matrix; exported models are no "
	       "longer upright in glTF viewers";
	for (size_t i = 0; i < 16; ++i)
		EXPECT_DOUBLE_EQ(model.nodes[0].matrix[i], ExpectedYUpMatrix()[i])
		    << "node matrix component " << i;
}

// A foreign y-up file -- data already in glTF's frame, node carrying an
// ordinary scale/translate rather than an axis conversion -- must arrive z-up.
// Node matrix is scale 2 then translate (1,2,3), all in y-up, so the loader
// owes us world_yup = 2*p + (1,2,3) mapped through (x,y,z) -> (x,-z,y).
TEST(MeshIoTest, GLTFForeignYUpFileLoadsIntoZUpFrame)
{
	const std::vector<float> positions{
	    0.f,
	    0.f,
	    0.f, // -> yup (1,2,3) -> zup (1,-3,2)
	    1.f,
	    0.f,
	    0.f, // -> yup (3,2,3) -> zup (3,-3,2)
	    0.f,
	    1.f,
	    0.f, // -> yup (1,4,3) -> zup (1,-3,4)
	};
	const std::vector<uint32_t> indices{0, 1, 2};
	const std::vector<double> nodeMatrix{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 1, 2, 3, 1};

	const std::string path = (std::filesystem::temp_directory_path() / "halfmesh_foreign_yup.gltf").string();
	ASSERT_TRUE(WriteMinimalGLTF(path, positions, indices, nodeMatrix));

	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(path)) << "LoadGLTF failed for: " << path;
	ASSERT_EQ(mesh.vertices.size(), 3u);
	ASSERT_EQ(mesh.faces.size(), 1u);

	const std::vector<halfmesh::Mesh::Vertex> expected{
	    halfmesh::Mesh::Vertex(1.f, -3.f, 2.f),
	    halfmesh::Mesh::Vertex(3.f, -3.f, 2.f),
	    halfmesh::Mesh::Vertex(1.f, -3.f, 4.f),
	};
	for (size_t i = 0; i < expected.size(); ++i)
		EXPECT_TRUE(SameVertex(mesh.vertices[i], expected[i]))
		    << "vertex " << i << " expected " << expected[i].transpose() << " got "
		    << mesh.vertices[i].transpose();

	// The file's up axis (+Y) must have become halfmesh's (+Z): vertex 2 sits
	// one file-unit "up" from vertex 0, scaled by 2.
	EXPECT_FLOAT_EQ(mesh.vertices[2].z() - mesh.vertices[0].z(), 2.f);
}

// ---------------------------------------------------------------------------
// glTF UV-only round-trip: a mesh with normalized [0,1] UVs but no texture
// image (atlas/unwrap output) must reload with its UVs intact.
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLTFUVOnlyRoundTrip)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 1.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2), halfmesh::Mesh::Face(0, 2, 3)};
	mesh.faceTexcoords = {
	    {0.f, 0.f},
	    {1.f, 0.f},
	    {1.f, 1.f}, // face 0
	    {0.f, 0.f},
	    {1.f, 1.f},
	    {0.f, 1.f}, // face 1
	};
	ASSERT_TRUE(mesh.HasTextureCoordinates());
	ASSERT_FALSE(mesh.HasTexture());

	// Exercise the ASCII (.gltf) path too.
	const std::string tmp = (std::filesystem::temp_directory_path() / "halfmesh_uv_only_rt.gltf").string();
	ASSERT_TRUE(mesh.Save(tmp, /*binary=*/false));

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.Load(tmp));
	EXPECT_EQ(reloaded.faces.size(), mesh.faces.size());
	ASSERT_TRUE(reloaded.HasTextureCoordinates());
	EXPECT_TRUE(reloaded.texturesDiffuse.empty());
	ASSERT_EQ(reloaded.faceTexcoords.size(), mesh.faceTexcoords.size());
	// UV-only coords stay normalized [0,1]; every corner UV must reappear.
	for (const halfmesh::Mesh::TexCoord& uv : reloaded.faceTexcoords) {
		EXPECT_GE(uv.x(), -1e-4f);
		EXPECT_LE(uv.x(), 1.f + 1e-4f);
		EXPECT_GE(uv.y(), -1e-4f);
		EXPECT_LE(uv.y(), 1.f + 1e-4f);
	}
}

// ---------------------------------------------------------------------------
// glTF textured round-trip: image + absolute-pixel UVs must survive
// Save(.glb) -> Load(.glb) (UVs converted back from glTF-normalized).
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLTFTexturedRoundTrip)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	// Absolute pixel-space UVs matching a 4x4 texture.
	mesh.faceTexcoords = {{0.f, 0.f}, {3.f, 0.f}, {0.f, 3.f}};
	cv::Mat tex(4, 4, CV_8UC3, cv::Scalar(200, 100, 50));
	mesh.texturesDiffuse.emplace_back(tex);
	ASSERT_TRUE(mesh.HasTexture());
	const std::vector<halfmesh::Mesh::TexCoord> expectedUv = mesh.faceTexcoords;

	const std::string tmpGlb = (std::filesystem::temp_directory_path() / "halfmesh_textured_rt.glb").string();
	ASSERT_TRUE(mesh.Save(tmpGlb, /*binary=*/true));

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.Load(tmpGlb));
	EXPECT_EQ(reloaded.faces.size(), 1u);
	ASSERT_TRUE(reloaded.HasTexture());
	ASSERT_FALSE(reloaded.texturesDiffuse.empty());
	EXPECT_EQ(reloaded.texturesDiffuse[0].cols, 4);
	EXPECT_EQ(reloaded.texturesDiffuse[0].rows, 4);

	// Absolute-pixel UVs reconstructed from the glTF-normalized coords.
	ASSERT_EQ(reloaded.faceTexcoords.size(), expectedUv.size());
	for (std::size_t i = 0; i < expectedUv.size(); ++i)
		EXPECT_NEAR((reloaded.faceTexcoords[i] - expectedUv[i]).norm(), 0.f, 1e-3f)
		    << "UV corner " << i << " mismatch";
}

// ---------------------------------------------------------------------------
// glTF textures go through OpenCV (tinygltf is built with TINYGLTF_NO_STB_IMAGE
// / _WRITE), so the channel order is flipped on the way out (BGR -> RGB) and
// back on the way in.  PNG is lossless, so a correct pair of flips round-trips
// the texels exactly -- while a missing or doubled one swaps red and blue,
// which the dimension-only checks above cannot see.
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLTFTexturePixelsSurvivePNGRoundTrip)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	mesh.faceTexcoords = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}};
	// Every texel differs from every other, and every channel of a texel differs
	// from its siblings: a channel swap or a row/column flip changes at least one.
	cv::Mat tex(2, 2, CV_8UC3);
	tex.at<cv::Vec3b>(0, 0) = cv::Vec3b(10, 128, 240);
	tex.at<cv::Vec3b>(0, 1) = cv::Vec3b(240, 10, 128);
	tex.at<cv::Vec3b>(1, 0) = cv::Vec3b(128, 240, 10);
	tex.at<cv::Vec3b>(1, 1) = cv::Vec3b(30, 60, 90);
	mesh.texturesDiffuse.emplace_back(tex);

	const std::string tmp =
	    (std::filesystem::temp_directory_path() / "halfmesh_tex_pixels.glb").string();
	ASSERT_TRUE(mesh.SaveGLTF(tmp, /*binary=*/true, halfmesh::Mesh::ImageFormat::PNG));

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.Load(tmp));
	ASSERT_FALSE(reloaded.texturesDiffuse.empty());
	const cv::Mat& out = reloaded.texturesDiffuse[0];
	ASSERT_EQ(out.type(), CV_8UC3);
	ASSERT_EQ(out.size(), tex.size());
	cv::Mat diff;
	cv::compare(out, tex, diff, cv::CMP_NE);
	EXPECT_EQ(cv::countNonZero(diff.reshape(1)), 0)
	    << "PNG texture round-trip must be pixel-exact (BGR channel order preserved)";
}

// ---------------------------------------------------------------------------
// glTF load of a corrupt/non-glTF file must fail gracefully (no crash).
// ---------------------------------------------------------------------------
TEST(MeshIoTest, GLTFLoadGarbageFails)
{
	const std::string tmp = (std::filesystem::temp_directory_path() / "halfmesh_not_a.glb").string();
	{
		std::ofstream f(tmp, std::ios::binary);
		f << "this is definitely not a glTF binary";
	}
	halfmesh::Mesh mesh;
	EXPECT_FALSE(mesh.Load(tmp));
	EXPECT_TRUE(mesh.Empty());
}

// ---------------------------------------------------------------------------
// mesh.ply-based TriangleKdTree test — IntersectedPoint
// TriangleKdTree ray intersection tests
// ---------------------------------------------------------------------------
TEST(MeshKdTreeOnRealMesh, IntersectedPoint)
{
	std::srand(42);
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.Load(TestMeshPath()));
	ASSERT_FALSE(mesh.Empty());

	halfmesh::TriangleKdTree tree(mesh);

	const float minArea = 2 * 0.1f * static_cast<float>(mesh.ComputeArea()) / static_cast<float>(mesh.faces.size());
	const float hdiagonal = tree.GetAABBox().sizes().norm() / 2;

	const unsigned itersRay = 50;
	for (unsigned iter = 0; iter < itersRay; ++iter) {
		const unsigned idxFace = RandomRange(0, static_cast<unsigned>(mesh.faces.size()));
		const halfmesh::Mesh::Face& face = mesh.faces[idxFace];
		if (mesh.ComputeFaceDoubleArea(face) < minArea)
			continue;
		const Eigen::Vector3f bary = RandomBarycenter();
		const Eigen::Vector3f X =
		    mesh.vertices[face.x()] * bary.x() + mesh.vertices[face.y()] * bary.y() + mesh.vertices[face.z()] * bary.z();
		const Eigen::Vector3f normal = mesh.ComputeFaceNormal(face).normalized();
		const Eigen::Vector3f origin = X + normal * hdiagonal;
		const Eigen::ParametrizedLine<float, 3> ray(origin, -normal);
		const halfmesh::TriangleKdTree::NearestNeighbor nn = tree.IntersectedPoint(ray);
		halfmesh::Mesh::Type bestDist = std::numeric_limits<halfmesh::Mesh::Type>::max();
		FOREACHIDX (halfmesh::Mesh::FIndex, candidate, mesh.faces) {
			const halfmesh::Mesh::Face& candidateFace = mesh.faces[candidate];
			halfmesh::Mesh::Type dist;
			if (math::RayTriangleIntersect(ray, mesh.vertices[candidateFace[0]],
			                               mesh.vertices[candidateFace[1]], mesh.vertices[candidateFace[2]],
			                               0.f, bestDist, &dist))
				bestDist = dist;
		}
		EXPECT_TRUE(nn.IsValid()) << "iter=" << iter;
		EXPECT_GT(nn.dist, 0.f) << "iter=" << iter;
		EXPECT_NEAR(nn.dist, bestDist, 1e-5f) << "iter=" << iter;
	}
}

// ===========================================================================
// Accuracy regressions
// ===========================================================================
namespace {

// Write text/bytes to a temp file and return its absolute path.
std::string WriteTempText(const std::string& name, const std::string& contents)
{
	const std::string path = (std::filesystem::temp_directory_path() / name).string();
	std::ofstream f(path, std::ios::binary);
	f << contents;
	f.close();
	return path;
}

// Append the raw bytes of a POD vector to a glTF buffer; return the byte offset.
template <typename T>
size_t AppendToBuffer(tinygltf::Buffer& buffer, const std::vector<T>& v)
{
	const size_t off = buffer.data.size();
	const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
	buffer.data.insert(buffer.data.end(), p, p + v.size() * sizeof(T));
	return off;
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// LoadPLY must narrow FLOAT64 positions to float instead of memcpy'ing 24-byte
// doubles into 12-byte float slots (garbage geometry + heap overflow in
// NDEBUG/Release builds where the ASSERT type guard compiles out).
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, PLYDoublePrecisionPositions)
{
	const std::string ply =
	    "ply\n"
	    "format ascii 1.0\n"
	    "element vertex 3\n"
	    "property double x\n"
	    "property double y\n"
	    "property double z\n"
	    "element face 1\n"
	    "property list uchar uint vertex_indices\n"
	    "end_header\n"
	    "1.5 2.5 3.5\n"
	    "4.5 5.5 6.5\n"
	    "7.5 8.5 9.5\n"
	    "3 0 1 2\n";
	const std::string path = WriteTempText("halfmesh_double.ply", ply);
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.LoadPLY(path));
	ASSERT_EQ(mesh.vertices.size(), 3u);
	ASSERT_EQ(mesh.faces.size(), 1u);
	EXPECT_NEAR(mesh.vertices[0].x(), 1.5f, 1e-6f);
	EXPECT_NEAR(mesh.vertices[0].y(), 2.5f, 1e-6f);
	EXPECT_NEAR(mesh.vertices[0].z(), 3.5f, 1e-6f);
	EXPECT_NEAR(mesh.vertices[2].x(), 7.5f, 1e-6f);
	EXPECT_NEAR(mesh.vertices[2].y(), 8.5f, 1e-6f);
	EXPECT_NEAR(mesh.vertices[2].z(), 9.5f, 1e-6f);
}

// ---------------------------------------------------------------------------
// PLY colors must respect the file's declared property order (tinyply fills
// buffers in FILE order, not request order).  A standard red,green,blue file
// with red=255 must load as BGR Pixel(0,0,255), not the swapped Pixel(255,0,0).
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, PLYColorChannelOrder)
{
	const std::string ply =
	    "ply\n"
	    "format ascii 1.0\n"
	    "element vertex 3\n"
	    "property float x\n"
	    "property float y\n"
	    "property float z\n"
	    "property uchar red\n"
	    "property uchar green\n"
	    "property uchar blue\n"
	    "element face 1\n"
	    "property list uchar uint vertex_indices\n"
	    "end_header\n"
	    "0 0 0 255 0 0\n"
	    "1 0 0 0 255 0\n"
	    "0 1 0 0 0 255\n"
	    "3 0 1 2\n";
	const std::string path = WriteTempText("halfmesh_color.ply", ply);
	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.LoadPLY(path));
	ASSERT_EQ(mesh.vertexColors.size(), 3u);
	// Pixel is BGR: .x()=blue, .y()=green, .z()=red.
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[0].x()), 0); // vertex 0 red=255
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[0].y()), 0);
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[0].z()), 255);
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[1].x()), 0); // vertex 1 green=255
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[1].y()), 255);
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[1].z()), 0);
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[2].x()), 255); // vertex 2 blue=255
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[2].y()), 0);
	EXPECT_EQ(static_cast<int>(mesh.vertexColors[2].z()), 0);
}

// ---------------------------------------------------------------------------
// A missing/unreadable sidecar texture must NOT collapse every UV to
// (-0.5,-0.5) via a 0x0 texture size; the converters fall back to a 1x1 size.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, PLYMissingTextureUVFallback)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	mesh.faceTexcoords = {{0.f, 0.f}, {3.f, 0.f}, {0.f, 3.f}};
	cv::Mat tex(4, 4, CV_8UC3, cv::Scalar(10, 20, 30));
	mesh.texturesDiffuse.emplace_back(tex);
	ASSERT_TRUE(mesh.HasTexture());

	const std::string ply = (std::filesystem::temp_directory_path() / "halfmesh_missing_tex.ply").string();
	ASSERT_TRUE(mesh.SavePLY(ply, /*binary=*/true));
	const std::string sidecar =
	    (std::filesystem::temp_directory_path() / "halfmesh_missing_tex_diffuse00.jpg").string();
	ASSERT_TRUE(std::filesystem::exists(sidecar));
	std::filesystem::remove(sidecar);

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadPLY(ply));
	ASSERT_EQ(reloaded.faceTexcoords.size(), 3u);
	const halfmesh::Mesh::TexCoord collapsed(-0.5f, -0.5f);
	int numCollapsed = 0;
	for (const auto& uv : reloaded.faceTexcoords)
		if ((uv - collapsed).norm() < 1e-4f)
			++numCollapsed;
	EXPECT_LT(numCollapsed, 3)
	    << "all UVs collapsed to (-0.5,-0.5): missing texture => divide-by-zero size";
	EXPECT_GT((reloaded.faceTexcoords[0] - reloaded.faceTexcoords[1]).norm(), 1e-4f);
}

// ---------------------------------------------------------------------------
// A sidecar texture whose file EXISTS but whose bytes fail to DECODE (garbage
// content) must degrade exactly like the missing-file case: the load succeeds,
// the blob stays an empty Mat (warned), and UVs survive via the 1x1 fallback
// size. This pins the decode-side half of the missing/unreadable contract
// (cv::imread returning empty -- or throwing -- inside the parallel decode
// loop), complementing PLYMissingTextureUVFallback's open-failure half.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, PLYCorruptTextureDecodeDegradesGracefully)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	mesh.faceTexcoords = {{0.f, 0.f}, {3.f, 0.f}, {0.f, 3.f}};
	cv::Mat tex(4, 4, CV_8UC3, cv::Scalar(10, 20, 30));
	mesh.texturesDiffuse.emplace_back(tex);
	ASSERT_TRUE(mesh.HasTexture());

	const std::string ply = (std::filesystem::temp_directory_path() / "halfmesh_corrupt_tex.ply").string();
	ASSERT_TRUE(mesh.SavePLY(ply, /*binary=*/true));
	const std::string sidecar =
	    (std::filesystem::temp_directory_path() / "halfmesh_corrupt_tex_diffuse00.jpg").string();
	ASSERT_TRUE(std::filesystem::exists(sidecar));
	// overwrite the valid JPEG with bytes no image decoder accepts
	WriteTempText("halfmesh_corrupt_tex_diffuse00.jpg", "definitely not a JPEG payload");

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadPLY(ply));
	ASSERT_EQ(reloaded.texturesDiffuse.size(), 1u);
	EXPECT_TRUE(reloaded.texturesDiffuse[0].empty())
	    << "undecodable sidecar must leave the blob empty, not partially filled";
	ASSERT_EQ(reloaded.faceTexcoords.size(), 3u);
	const halfmesh::Mesh::TexCoord collapsed(-0.5f, -0.5f);
	int numCollapsed = 0;
	for (const auto& uv : reloaded.faceTexcoords)
		if ((uv - collapsed).norm() < 1e-4f)
			++numCollapsed;
	EXPECT_LT(numCollapsed, 3)
	    << "all UVs collapsed to (-0.5,-0.5): decode failure fell into the 0x0-size path";
	EXPECT_GT((reloaded.faceTexcoords[0] - reloaded.faceTexcoords[1]).norm(), 1e-4f);
}

// ---------------------------------------------------------------------------
// An untextured mesh carrying normalized [0,1] atlas UVs (exactly what
// GenerateAtlas produces: faceTexcoords in [0,1], no texture image) must
// stay inside the unit square when written to PLY.  With no texture the
// pixel-space transform used the 1x1 fallback size, writing (u+0.5, 0.5-v)
// — the atlas shifted half a tile and flipped for any external reader — even
// though halfmesh round-tripped it losslessly.  Save must instead pass the
// UVs through (image-space Y-flip only), and Load must invert only that flip.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, PLYUntexturedNormalizedUVsStayInUnitSquare)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	// Normalized [0,1] UVs, deliberately near the corners so the buggy
	// +0.5 / 0.5-v transform pushes them outside [0,1].
	mesh.faceTexcoords = {{0.25f, 0.10f}, {0.80f, 0.30f}, {0.40f, 0.95f}};
	ASSERT_TRUE(mesh.HasTextureCoordinates());
	ASSERT_TRUE(mesh.texturesDiffuse.empty());

	// The on-disk (normalized-for-file) UVs must lie in the unit square: an
	// external PLY reader consumes them verbatim.
	const std::vector<halfmesh::Mesh::TexCoord> onDisk = mesh.FTexcoordsNormalizeFlipY();
	for (const halfmesh::Mesh::TexCoord& uv : onDisk) {
		EXPECT_GE(uv.x(), 0.f) << "on-disk U left the unit square";
		EXPECT_LE(uv.x(), 1.f) << "on-disk U left the unit square";
		EXPECT_GE(uv.y(), 0.f) << "on-disk V left the unit square";
		EXPECT_LE(uv.y(), 1.f) << "on-disk V left the unit square";
	}

	// Full save/load round-trip must reproduce the original UVs exactly (the
	// load path stays the exact inverse of save).
	const std::string ply =
	    (std::filesystem::temp_directory_path() / "halfmesh_untex_atlas.ply").string();
	ASSERT_TRUE(mesh.SavePLY(ply, /*binary=*/true));
	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadPLY(ply));
	ASSERT_EQ(reloaded.faceTexcoords.size(), mesh.faceTexcoords.size());
	for (size_t i = 0; i < mesh.faceTexcoords.size(); ++i) {
		EXPECT_LT((reloaded.faceTexcoords[i] - mesh.faceTexcoords[i]).norm(), 1e-4f)
		    << "untextured atlas UV " << i << " did not round-trip";
		EXPECT_GE(reloaded.faceTexcoords[i].x(), 0.f);
		EXPECT_LE(reloaded.faceTexcoords[i].x(), 1.f);
		EXPECT_GE(reloaded.faceTexcoords[i].y(), 0.f);
		EXPECT_LE(reloaded.faceTexcoords[i].y(), 1.f);
	}
}

// ---------------------------------------------------------------------------
// The texture pages of a PLY may differ in size (openMVS shrinks the last one):
// each face's UVs must be converted with its own page's size, so LoadPLY has to
// read the texture ids before it un-normalizes the UVs.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, PLYMultiPageUVsUseEachPageSize)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2), halfmesh::Mesh::Face(1, 3, 2)};
	mesh.faceTexcoords = {{1.f, 1.f}, {6.f, 1.f}, {1.f, 6.f}, // page 0: 8x8
	                      {0.5f, 0.5f},
	                      {3.f, 0.5f},
	                      {0.5f, 3.f}}; // page 1: 4x4
	mesh.faceTexblobs = {0, 1};
	mesh.texturesDiffuse.emplace_back(cv::Mat(8, 8, CV_8UC3, cv::Scalar(10, 20, 30)));
	mesh.texturesDiffuse.emplace_back(cv::Mat(4, 4, CV_8UC3, cv::Scalar(30, 20, 10)));
	ASSERT_TRUE(mesh.HasTexture());

	const std::filesystem::path dir = std::filesystem::temp_directory_path() / "halfmesh_multipage";
	std::filesystem::create_directories(dir);
	const std::string ply = (dir / "multipage.ply").string();
	ASSERT_TRUE(mesh.SavePLY(ply, /*binary=*/true));
	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadPLY(ply));
	ASSERT_EQ(reloaded.texturesDiffuse.size(), 2u);
	ASSERT_EQ(reloaded.faceTexblobs, mesh.faceTexblobs);
	ASSERT_EQ(reloaded.faceTexcoords.size(), mesh.faceTexcoords.size());
	for (size_t i = 0; i < mesh.faceTexcoords.size(); ++i)
		EXPECT_LT((reloaded.faceTexcoords[i] - mesh.faceTexcoords[i]).norm(), 1e-4f)
		    << "UV " << i << " (page " << int(mesh.faceTexblobs[i / 3]) << ") did not round-trip";
	std::filesystem::remove_all(dir);
}

// With per-vertex UVs, per-vertex blobs stay per vertex even when V == F (two
// tetrahedra, faces interleaved so a per-face reading of the blobs is wrong).
TEST(MeshIoAccuracy, PLYPerVertexBlobsOnVertexFaceTie)
{
	halfmesh::Mesh mesh;
	for (int t = 0; t < 2; ++t) {
		const float x = 3.f * static_cast<float>(t);
		mesh.vertices.insert(mesh.vertices.end(), {{x, 0, 0}, {x + 1, 0, 0}, {x, 1, 0}, {x, 0, 1}});
	}
	const halfmesh::Mesh::Face tetra[4] = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {0, 3, 2}};
	for (const halfmesh::Mesh::Face& f : tetra)
		for (const halfmesh::Mesh::VIndex base : {0u, 4u})
			mesh.faces.emplace_back(f[0] + base, f[1] + base, f[2] + base);
	ASSERT_EQ(mesh.vertices.size(), mesh.faces.size());
	for (int v = 0; v < 8; ++v)
		mesh.faceTexcoords.emplace_back(static_cast<float>(v % 4), static_cast<float>(v / 4));
	mesh.faceTexblobs = {0, 0, 0, 0, 1, 1, 1, 1};
	mesh.texturesDiffuse.emplace_back(cv::Mat(8, 8, CV_8UC3, cv::Scalar(10, 20, 30)));
	mesh.texturesDiffuse.emplace_back(cv::Mat(4, 4, CV_8UC3, cv::Scalar(30, 20, 10)));

	const std::filesystem::path dir = std::filesystem::temp_directory_path() / "halfmesh_blob_tie";
	std::filesystem::create_directories(dir);
	const std::string ply = (dir / "tie.ply").string();
	ASSERT_TRUE(mesh.SavePLY(ply, /*binary=*/true));
	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadPLY(ply));
	EXPECT_EQ(reloaded.faceTexblobs, (std::vector<halfmesh::Mesh::TexIndex>{0, 1, 0, 1, 0, 1, 0, 1}));
	std::filesystem::remove_all(dir);
}

// ---------------------------------------------------------------------------
// LoadGLTF must keep texture coordinates aligned when an untextured primitive
// precedes a UV-bearing one (backfill earlier faces with (0,0)) rather than
// discarding the whole faceTexcoords array.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, GLTFUntexturedPrimitiveBeforeUVKeepsTexcoords)
{
	tinygltf::Model model;
	model.asset.version = "2.0";
	tinygltf::Buffer buffer;

	const std::vector<float> aPos{0, 0, 0, 1, 0, 0, 0, 1, 0};
	const std::vector<uint32_t> aIdx{0, 1, 2};
	const std::vector<float> bPos{0, 0, 1, 1, 0, 1, 0, 1, 1};
	const std::vector<float> bUv{0, 0, 1, 0, 0, 1};
	const std::vector<uint32_t> bIdx{0, 1, 2};

	auto addView = [&](size_t off, size_t len) {
		tinygltf::BufferView bv;
		bv.buffer = 0;
		bv.byteOffset = off;
		bv.byteLength = len;
		model.bufferViews.push_back(bv);
		return static_cast<int>(model.bufferViews.size() - 1);
	};
	const int bvAPos = addView(AppendToBuffer(buffer, aPos), aPos.size() * 4);
	const int bvAIdx = addView(AppendToBuffer(buffer, aIdx), aIdx.size() * 4);
	const int bvBPos = addView(AppendToBuffer(buffer, bPos), bPos.size() * 4);
	const int bvBUv = addView(AppendToBuffer(buffer, bUv), bUv.size() * 4);
	const int bvBIdx = addView(AppendToBuffer(buffer, bIdx), bIdx.size() * 4);
	model.buffers.push_back(buffer);

	auto addAcc = [&](int bv, int comp, int type, size_t count) {
		tinygltf::Accessor a;
		a.bufferView = bv;
		a.componentType = comp;
		a.type = type;
		a.count = count;
		model.accessors.push_back(a);
		return static_cast<int>(model.accessors.size() - 1);
	};
	const int accAPos = addAcc(bvAPos, TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_TYPE_VEC3, 3);
	const int accAIdx = addAcc(bvAIdx, TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT, TINYGLTF_TYPE_SCALAR, 3);
	const int accBPos = addAcc(bvBPos, TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_TYPE_VEC3, 3);
	const int accBUv = addAcc(bvBUv, TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_TYPE_VEC2, 3);
	const int accBIdx = addAcc(bvBIdx, TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT, TINYGLTF_TYPE_SCALAR, 3);

	tinygltf::Mesh gmesh;
	tinygltf::Primitive primA;
	primA.mode = TINYGLTF_MODE_TRIANGLES;
	primA.attributes["POSITION"] = accAPos;
	primA.indices = accAIdx;
	gmesh.primitives.push_back(primA); // untextured first
	tinygltf::Primitive primB;
	primB.mode = TINYGLTF_MODE_TRIANGLES;
	primB.attributes["POSITION"] = accBPos;
	primB.attributes["TEXCOORD_0"] = accBUv;
	primB.indices = accBIdx;
	gmesh.primitives.push_back(primB); // UV-bearing second
	model.meshes.push_back(gmesh);

	tinygltf::Node node;
	node.mesh = 0;
	model.nodes.push_back(node);
	tinygltf::Scene scene;
	scene.nodes.push_back(0);
	model.scenes.push_back(scene);
	model.defaultScene = 0;

	const std::string tmp = (std::filesystem::temp_directory_path() / "halfmesh_untex_then_uv.glb").string();
	tinygltf::TinyGLTF writer;
	halfmesh::detail::SetGltfImageCodec(writer);
	ASSERT_TRUE(writer.WriteGltfSceneToFile(&model, tmp, true, true, false, true));

	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.LoadGLTF(tmp));
	EXPECT_EQ(mesh.faces.size(), 2u);
	EXPECT_TRUE(mesh.HasTextureCoordinates())
	    << "UVs from the second primitive were dropped due to untextured-first alignment";
	ASSERT_EQ(mesh.faceTexcoords.size(), mesh.faces.size() * 3);
	// The second primitive contributed non-trivial UVs (>0 somewhere).
	float maxUv = 0.f;
	for (const auto& uv : mesh.faceTexcoords)
		maxUv = std::max(maxUv, std::max(std::abs(uv.x()), std::abs(uv.y())));
	EXPECT_GT(maxUv, 0.5f) << "second primitive's UVs did not survive";
}

// ---------------------------------------------------------------------------
// COLOR_0 is per primitive: vertex colors survive only when every primitive
// carries them. An uncolored primitive BEFORE a colored one used to leave its
// vertices with uninitialized colors in an array of the full length.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, GLTFVertexColorsOnlyWhenEveryPrimitiveHasThem)
{
	const auto load = [](bool firstColored) {
		tinygltf::Model model;
		model.asset.version = "2.0";
		tinygltf::Buffer buffer;
		const std::vector<float> aPos{0, 0, 0, 1, 0, 0, 0, 1, 0};
		const std::vector<float> bPos{0, 0, 1, 1, 0, 1, 0, 1, 1};
		const std::vector<float> color{1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1};
		const std::vector<uint32_t> idx{0, 1, 2};
		auto addAcc = [&](const auto& data, int comp, int type) {
			tinygltf::BufferView bv;
			bv.buffer = 0;
			bv.byteOffset = AppendToBuffer(buffer, data);
			bv.byteLength = data.size() * 4;
			model.bufferViews.push_back(bv);
			tinygltf::Accessor a;
			a.bufferView = static_cast<int>(model.bufferViews.size() - 1);
			a.componentType = comp;
			a.type = type;
			a.count = 3;
			model.accessors.push_back(a);
			return static_cast<int>(model.accessors.size() - 1);
		};
		tinygltf::Mesh gmesh;
		for (const std::vector<float>* pos : {&aPos, &bPos}) {
			tinygltf::Primitive prim;
			prim.mode = TINYGLTF_MODE_TRIANGLES;
			prim.attributes["POSITION"] = addAcc(*pos, TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_TYPE_VEC3);
			if (pos == &bPos || firstColored)
				prim.attributes["COLOR_0"] = addAcc(color, TINYGLTF_COMPONENT_TYPE_FLOAT, TINYGLTF_TYPE_VEC4);
			prim.indices = addAcc(idx, TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT, TINYGLTF_TYPE_SCALAR);
			gmesh.primitives.push_back(prim);
		}
		model.buffers.push_back(buffer);
		model.meshes.push_back(gmesh);
		tinygltf::Node node;
		node.mesh = 0;
		model.nodes.push_back(node);
		tinygltf::Scene scene;
		scene.nodes.push_back(0);
		model.scenes.push_back(scene);
		model.defaultScene = 0;

		const std::string tmp = (std::filesystem::temp_directory_path() / "halfmesh_mixed_colors.glb").string();
		tinygltf::TinyGLTF writer;
		halfmesh::detail::SetGltfImageCodec(writer);
		EXPECT_TRUE(writer.WriteGltfSceneToFile(&model, tmp, true, true, false, true));
		halfmesh::Mesh mesh;
		EXPECT_TRUE(mesh.LoadGLTF(tmp));
		std::filesystem::remove(tmp);
		return mesh;
	};
	const halfmesh::Mesh mixed = load(false);
	EXPECT_EQ(mixed.vertices.size(), 6u);
	EXPECT_TRUE(mixed.vertexColors.empty()) << "the uncolored primitive's vertices have no color";
	const halfmesh::Mesh colored = load(true);
	ASSERT_EQ(colored.vertexColors.size(), colored.vertices.size());
	EXPECT_EQ(colored.vertexColors[0], halfmesh::Mesh::Pixel(uint8_t(0), uint8_t(0), uint8_t(255))); // red, stored BGR
}

// ---------------------------------------------------------------------------
// AccessorData must accept a spec-valid interleaved accessor whose buffer ends
// exactly at the last element (no trailing full stride).  The old check
// required stride*count bytes and dropped such primitives entirely.
// ---------------------------------------------------------------------------
TEST(MeshIoAccuracy, GLTFTailTightStridedAccessorImports)
{
	tinygltf::Model model;
	model.asset.version = "2.0";
	tinygltf::Buffer buffer;
	// 3 vertices, stride 20 (12-byte VEC3 pos + 8 padding), tail-tight: the last
	// vertex has NO trailing padding, so byteLength = 20*2 + 12 = 52.
	const float positions[3][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
	buffer.data.resize(52, 0);
	for (int i = 0; i < 3; ++i)
		std::memcpy(buffer.data.data() + i * 20, positions[i], 12);
	model.buffers.push_back(buffer);

	tinygltf::BufferView bv;
	bv.buffer = 0;
	bv.byteOffset = 0;
	bv.byteLength = 52;
	bv.byteStride = 20;
	model.bufferViews.push_back(bv);

	tinygltf::Accessor acc;
	acc.bufferView = 0;
	acc.byteOffset = 0;
	acc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
	acc.type = TINYGLTF_TYPE_VEC3;
	acc.count = 3;
	acc.minValues = {0, 0, 0};
	acc.maxValues = {1, 1, 0};
	model.accessors.push_back(acc);

	tinygltf::Mesh gmesh;
	tinygltf::Primitive prim;
	prim.mode = TINYGLTF_MODE_TRIANGLES;
	prim.attributes["POSITION"] = 0;
	prim.indices = -1; // implicit 0,1,2
	gmesh.primitives.push_back(prim);
	model.meshes.push_back(gmesh);

	tinygltf::Node node;
	node.mesh = 0;
	model.nodes.push_back(node);
	tinygltf::Scene scene;
	scene.nodes.push_back(0);
	model.scenes.push_back(scene);
	model.defaultScene = 0;

	const std::string tmp = (std::filesystem::temp_directory_path() / "halfmesh_tailtight.glb").string();
	tinygltf::TinyGLTF writer;
	halfmesh::detail::SetGltfImageCodec(writer);
	ASSERT_TRUE(writer.WriteGltfSceneToFile(&model, tmp, true, true, false, true));

	halfmesh::Mesh mesh;
	ASSERT_TRUE(mesh.LoadGLTF(tmp))
	    << "spec-valid tail-tight interleaved accessor was rejected";
	EXPECT_EQ(mesh.vertices.size(), 3u);
	EXPECT_EQ(mesh.faces.size(), 1u);
}

// The loaders parse untrusted files; failures must come back as `false`
// through the bool API, never as exceptions or out-of-bounds reads

// tinyply throws on a face list that differs from the triangle size hint —
// a quad PLY (Blender's default export) must fail gracefully, not crash.
TEST(MeshIoTest, QuadPlyFailsGracefully)
{
	const std::string path =
	    (std::filesystem::temp_directory_path() / "halfmesh_quad.ply").string();
	{
		std::ofstream f(path);
		f << "ply\nformat ascii 1.0\n"
		     "element vertex 4\n"
		     "property float x\nproperty float y\nproperty float z\n"
		     "element face 1\n"
		     "property list uchar int vertex_indices\n"
		     "end_header\n"
		     "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
		     "4 0 1 2 3\n";
	}
	halfmesh::Mesh mesh;
	EXPECT_FALSE(mesh.Load(path));
	std::filesystem::remove(path);
}

// A truncated binary PLY (partial download / interrupted write) must also
// come back as false, not as an escaping std::runtime_error.
TEST(MeshIoTest, TruncatedPlyFailsGracefully)
{
	const std::string path =
	    (std::filesystem::temp_directory_path() / "halfmesh_trunc.ply").string();
	{
		halfmesh::Mesh mesh;
		mesh.vertices = {halfmesh::Mesh::Vertex(0, 0, 0), halfmesh::Mesh::Vertex(1, 0, 0),
		                 halfmesh::Mesh::Vertex(0, 1, 0), halfmesh::Mesh::Vertex(0, 0, 1)};
		mesh.faces = {halfmesh::Mesh::Face(0, 1, 2), halfmesh::Mesh::Face(1, 0, 3),
		              halfmesh::Mesh::Face(2, 1, 3), halfmesh::Mesh::Face(0, 2, 3)};
		ASSERT_TRUE(mesh.SavePLY(path, /*binary=*/true));
	}
	// Find the header/body boundary to truncate inside binary data (not the header).
	std::ifstream f(path, std::ios::binary);
	std::string headerLine;
	size_t headerEnd = 0;
	while (std::getline(f, headerLine)) {
		headerEnd += headerLine.size() + 1; // +1 for the newline that getline consumes
		if (headerLine == "end_header") {
			break;
		}
	}
	f.close();
	const auto full = std::filesystem::file_size(path);
	// Truncate to halfway through the binary body (after headerEnd).
	const size_t truncateAt = headerEnd + (full - headerEnd) / 2;
	std::filesystem::resize_file(path, truncateAt);
	halfmesh::Mesh mesh;
	EXPECT_FALSE(mesh.Load(path));
	std::filesystem::remove(path);
}

// glTF index values are file-supplied: an out-of-range entry must not be
// subscripted into the UV array unchecked (OOB read) or plant a wild vertex
// index in faces — the primitive must be skipped instead.
TEST(MeshIoTest, GltfOutOfRangeIndicesRejected)
{
	namespace fs = std::filesystem;
	const fs::path dir = fs::temp_directory_path();
	const std::string binName = "halfmesh_oob.bin";
	const std::string gltfPath = (dir / "halfmesh_oob.gltf").string();
	{
		// buffer: 3 vec3f positions (36 B) + 3 vec2f UVs (24 B) + 3 uint32 indices (12 B)
		std::ofstream b(dir / binName, std::ios::binary);
		const float pos[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
		const float uv[6] = {0, 0, 1, 0, 0, 1};
		const uint32_t idx[3] = {0, 1, 7}; // 7 >= vertex count 3: out of range
		b.write(reinterpret_cast<const char*>(pos), sizeof(pos));
		b.write(reinterpret_cast<const char*>(uv), sizeof(uv));
		b.write(reinterpret_cast<const char*>(idx), sizeof(idx));
	}
	{
		std::ofstream g(gltfPath);
		g << "{\"asset\":{\"version\":\"2.0\"},"
		     "\"scenes\":[{\"nodes\":[0]}],\"scene\":0,"
		     "\"nodes\":[{\"mesh\":0}],"
		     "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":1},\"indices\":2}]}],"
		     "\"accessors\":["
		     "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,0]},"
		     "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},"
		     "{\"bufferView\":2,\"componentType\":5125,\"count\":3,\"type\":\"SCALAR\"}],"
		     "\"bufferViews\":["
		     "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
		     "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":24},"
		     "{\"buffer\":0,\"byteOffset\":60,\"byteLength\":12}],"
		     "\"buffers\":[{\"uri\":\""
		  << binName << "\",\"byteLength\":72}]}";
	}
	halfmesh::Mesh mesh;
	// the only primitive is skipped -> no triangle geometry -> Load fails
	EXPECT_FALSE(mesh.Load(gltfPath));
	fs::remove(gltfPath);
	fs::remove(dir / binName);
}

// PLY face indices are file-supplied too: one past the vertex count must fail
// the load, not reach the half-edge build (or any per-vertex array) unchecked.
TEST(MeshIoTest, PlyOutOfRangeIndicesRejected)
{
	const std::string path =
	    (std::filesystem::temp_directory_path() / "halfmesh_oob.ply").string();
	{
		std::ofstream f(path);
		f << "ply\nformat ascii 1.0\n"
		     "element vertex 3\n"
		     "property float x\nproperty float y\nproperty float z\n"
		     "element face 1\n"
		     "property list uchar int vertex_indices\n"
		     "end_header\n"
		     "0 0 0\n1 0 0\n0 1 0\n"
		     "3 0 1 7\n"; // 7 >= vertex count 3: out of range
	}
	halfmesh::Mesh mesh;
	EXPECT_FALSE(mesh.Load(path));
	std::filesystem::remove(path);
}

// SavePLY must survive an empty texturesDiffuse entry — exactly what LoadPLY
// leaves in place for a missing sidecar texture: cv::imwrite throws on an
// empty Mat, and under ParallelForPool's rethrow-after-wait() contract that
// escaped SavePLY's bool API until the per-item catch (2026-07-17 final batch
// review). One bad texture must not abort its siblings or the geometry write.
TEST(MeshIoTest, SavePLYEmptyTextureDegradesGracefully)
{
	halfmesh::Mesh mesh;
	mesh.vertices = {
	    halfmesh::Mesh::Vertex(0.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(1.f, 0.f, 0.f),
	    halfmesh::Mesh::Vertex(0.f, 1.f, 0.f),
	};
	mesh.faces = {halfmesh::Mesh::Face(0, 1, 2)};
	mesh.faceTexcoords = {{0.f, 0.f}, {3.f, 0.f}, {0.f, 3.f}};
	cv::Mat validTex(4, 4, CV_8UC3, cv::Scalar(10, 20, 30));
	mesh.texturesDiffuse.emplace_back(validTex);
	mesh.texturesDiffuse.emplace_back(); // empty Mat: the missing-texture case
	ASSERT_TRUE(mesh.HasTexture());

	const std::filesystem::path dir = std::filesystem::temp_directory_path();
	const std::string ply = (dir / "halfmesh_empty_tex.ply").string();
	const std::string sidecar0 = (dir / "halfmesh_empty_tex_diffuse00.jpg").string();
	const std::string sidecar1 = (dir / "halfmesh_empty_tex_diffuse01.jpg").string();
	std::filesystem::remove(sidecar0); // stale files from prior runs
	std::filesystem::remove(sidecar1);

	ASSERT_TRUE(mesh.SavePLY(ply, /*binary=*/true))
	    << "an empty texture must degrade (skip + warn), not fail the save";
	EXPECT_TRUE(std::filesystem::exists(sidecar0))
	    << "the valid sibling texture must still be written";
	EXPECT_FALSE(std::filesystem::exists(sidecar1))
	    << "the empty texture must be skipped, not written";

	halfmesh::Mesh reloaded;
	ASSERT_TRUE(reloaded.LoadPLY(ply)) << "geometry must round-trip";
	EXPECT_EQ(reloaded.faces.size(), 1u);
	EXPECT_EQ(reloaded.faceTexcoords.size(), 3u);
}

// ---------------------------------------------------------------------------
// OBJ
// ---------------------------------------------------------------------------

namespace {

std::filesystem::path ObjTestDir(const char* name)
{
	const std::filesystem::path dir = std::filesystem::temp_directory_path() / name;
	std::filesystem::remove_all(dir);
	std::filesystem::create_directories(dir);
	return dir;
}
void WriteText(const std::filesystem::path& path, const std::string& text)
{
	std::ofstream(path, std::ios::binary) << text;
}

} // namespace

TEST(MeshIoObj, RoundTripIsBitExact)
{
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_roundtrip");
	halfmesh::Mesh m;
	for (int i = 0; i < 6; ++i)
		m.vertices.emplace_back(0.1f * static_cast<float>(i) + 1.f / 3.f, std::sqrt(static_cast<float>(i) + 2.f), -1e5f / 7.f + static_cast<float>(i));
	// faces grouped by blob, as SaveOBJ writes them
	m.faces = {{0, 1, 2}, {0, 2, 3}, {1, 4, 5}, {1, 5, 2}};
	for (int i = 0; i < 6; ++i) {
		m.vertexColors.emplace_back(static_cast<uint8_t>(40 * i), static_cast<uint8_t>(255 - 7 * i), static_cast<uint8_t>(13 * i));
		m.vertexNormals.push_back(halfmesh::Mesh::Normal(1.f, 2.f * static_cast<float>(i), 3.f).normalized());
	}
	for (const int size : {16, 8}) {
		halfmesh::Image3u texture(size, size * 2);
		for (int r = 0; r < texture.rows; ++r)
			for (int c = 0; c < texture.cols; ++c)
				texture(r, c) = halfmesh::Pixel(static_cast<uint8_t>(r * 7), static_cast<uint8_t>(c * 5), static_cast<uint8_t>(size));
		m.texturesDiffuse.push_back(texture);
	}
	m.faceTexblobs = {0, 0, 1, 1};
	for (size_t c = 0; c < m.faces.size() * 3; ++c)
		m.faceTexcoords.emplace_back(0.37f * static_cast<float>(c), 0.71f * static_cast<float>(c % 5));
	const std::string path = (dir / "mesh.obj").string();
	ASSERT_TRUE(m.SaveOBJ(path, halfmesh::Mesh::ImageFormat::PNG));
	ASSERT_TRUE(std::filesystem::exists(dir / "mesh.mtl"));
	ASSERT_TRUE(std::filesystem::exists(dir / "mesh_material_01_map_Kd.png"));
	halfmesh::Mesh loaded;
	ASSERT_TRUE(loaded.Load(path));
	EXPECT_EQ(loaded.vertices, m.vertices);
	EXPECT_EQ(loaded.faces, m.faces);
	EXPECT_EQ(loaded.vertexColors, m.vertexColors);
	EXPECT_EQ(loaded.vertexNormals, m.vertexNormals);
	EXPECT_EQ(loaded.faceTexblobs, m.faceTexblobs);
	ASSERT_EQ(loaded.texturesDiffuse.size(), 2u);
	for (size_t i = 0; i < 2; ++i)
		EXPECT_EQ(cv::norm(loaded.texturesDiffuse[i], m.texturesDiffuse[i], cv::NORM_INF), 0.0);
	ASSERT_EQ(loaded.faceTexcoords.size(), m.faceTexcoords.size());
	for (size_t c = 0; c < m.faceTexcoords.size(); ++c)
		EXPECT_LT((loaded.faceTexcoords[c] - m.faceTexcoords[c]).norm(), 1e-4f);
	// the normalized UVs, the file's own values, survive bit-exact
	EXPECT_EQ(loaded.FTexcoordsNormalizeFlipY(), m.FTexcoordsNormalizeFlipY());
	// one vt per distinct UV of a vertex: a shared UV is written once
	halfmesh::Mesh shared = m;
	shared.faceTexcoords.assign(shared.faces.size() * 3, halfmesh::Mesh::TexCoord(3, 3));
	shared.faceTexblobs.clear();
	shared.texturesDiffuse.resize(1);
	ASSERT_TRUE(shared.SaveOBJ(path));
	std::ifstream file(path);
	size_t numVT = 0;
	for (std::string line; std::getline(file, line);)
		numVT += line.rfind("vt ", 0) == 0;
	EXPECT_EQ(numVT, shared.vertices.size());
}

TEST(MeshIoObj, IndexFormsMaterialsAndContinuations)
{
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_forms");
	halfmesh::Image3u texture(4, 8);
	texture.setTo(cv::Scalar(10, 20, 30));
	ASSERT_TRUE(cv::imwrite((dir / "my texture.png").string(), texture));
	WriteText(dir / "scene.mtl",
	          "newmtl red\nKd 1 0 0\n"
	          "newmtl tex\nKd 0 1 0\nmap_Kd -s 1 1 1 -o 0 0 0 -clamp on my texture.png\n");
	WriteText(dir / "scene.obj",
	          "# comment\r\n"
	          "mtllib scene.mtl\r\n"
	          "v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nv 1 1 +1e0 # trailing comment\n"
	          "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
	          "vn 0 0 1\n"
	          "o object\ng group\ns 1\nl 1 2\n"
	          "usemtl red\n"
	          "f 1 2 3\n"
	          "usemtl tex\n"
	          "f 1/1/1 3/3/1 4/4/1\n"
	          "f -5//-1 -4//-1 -1//-1\n"
	          "f 2/2 3/3 \\\n   5/1"); // continued, and no final newline
	halfmesh::Mesh m;
	ASSERT_TRUE(m.Load((dir / "scene.obj").string()));
	ASSERT_EQ(m.vertices.size(), 5u);
	EXPECT_EQ(m.vertices[4], halfmesh::Mesh::Vertex(1, 1, 1));
	ASSERT_EQ(m.faces.size(), 4u);
	EXPECT_EQ(m.faces[2], halfmesh::Mesh::Face(0, 1, 4));
	EXPECT_EQ(m.faces[3], halfmesh::Mesh::Face(1, 2, 4));
	// not every corner has a normal
	EXPECT_TRUE(m.vertexNormals.empty());
	// the materials in order of use: red without a map becomes its one-texel color
	ASSERT_EQ(m.texturesDiffuse.size(), 2u);
	ASSERT_EQ(m.texturesDiffuse[0].size(), cv::Size(1, 1));
	EXPECT_EQ(m.texturesDiffuse[0](0, 0), halfmesh::Pixel(0, 0, 255));
	EXPECT_EQ(m.texturesDiffuse[1].size(), texture.size());
	EXPECT_EQ(m.faceTexblobs, (std::vector<halfmesh::Mesh::TexIndex>{0, 1, 1, 1}));
	// a face without vt samples the middle of its texture
	const std::vector<halfmesh::Mesh::TexCoord> uv = m.FTexcoordsNormalizeFlipY();
	EXPECT_EQ(uv[0], halfmesh::Mesh::TexCoord(0.5f, 0.5f));
	EXPECT_EQ(uv[4], halfmesh::Mesh::TexCoord(1, 1));
	EXPECT_EQ(uv[9], halfmesh::Mesh::TexCoord(1, 0));
	EXPECT_EQ(uv[11], halfmesh::Mesh::TexCoord(0, 0));
	EXPECT_EQ(uv[6], halfmesh::Mesh::TexCoord(0.5f, 0.5f)); // f -5//-1: no vt

	// a texture that does not load keeps its material's color
	WriteText(dir / "scene.mtl", "newmtl red\nKd 1 0 0\nnewmtl tex\nKd 0 1 0\nmap_Kd missing.png\n");
	ASSERT_TRUE(m.Load((dir / "scene.obj").string()));
	ASSERT_EQ(m.texturesDiffuse.size(), 2u);
	EXPECT_EQ(m.texturesDiffuse[1](0, 0), halfmesh::Pixel(0, 255, 0));

	// colors in 0..255, a w coordinate, every corner with a normal
	WriteText(dir / "colors.obj",
	          "v 0 0 0 255 0 0\nv 1 0 0 1 0 128 0\nv 0 1 0 0 0 255\n"
	          "vn 0 0 1\nvn 0 0 2\n"
	          "f 1//1 2//1 3//2\n");
	ASSERT_TRUE(m.Load((dir / "colors.obj").string()));
	EXPECT_EQ(m.vertexColors, (std::vector<halfmesh::Pixel>{{0, 0, 255}, {0, 128, 0}, {255, 0, 0}}));
	ASSERT_EQ(m.vertexNormals.size(), 3u);
	EXPECT_EQ(m.vertexNormals[2], halfmesh::Mesh::Normal(0, 0, 2));
	EXPECT_TRUE(m.texturesDiffuse.empty() && m.faceTexcoords.empty());
}

TEST(MeshIoObj, PolygonsAreSplitFacingTheirNormal)
{
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_polygons");
	// a quad whose shorter diagonal is 1-3; a dart whose only inner diagonal, 1-3,
	// is the longer one; a U whose ear clipping must stay inside the outline
	WriteText(dir / "polygons.obj",
	          "v 0 0 0\nv 4 0 0\nv 5 1 0\nv 0 1 0\n"
	          "v 0 0 1\nv 2 0.5 1\nv 4 0 1\nv 2 5 1\n"
	          "v 0 0 2\nv 3 0 2\nv 3 3 2\nv 2 3 2\nv 2 1 2\nv 1 1 2\nv 1 3 2\nv 0 3 2\n"
	          "f 1 2 3 4\nf 5 6 7 8\nf 9 10 11 12 13 14 15 16\n");
	halfmesh::Mesh m;
	ASSERT_TRUE(m.Load((dir / "polygons.obj").string()));
	ASSERT_EQ(m.faces.size(), 2u + 2u + 6u);
	EXPECT_EQ(m.faces[0], halfmesh::Mesh::Face(1, 2, 3));
	EXPECT_EQ(m.faces[1], halfmesh::Mesh::Face(1, 3, 0));
	EXPECT_EQ(m.faces[2], halfmesh::Mesh::Face(5, 6, 7));
	EXPECT_EQ(m.faces[3], halfmesh::Mesh::Face(5, 7, 4));
	double areaU = 0;
	for (size_t f = 4; f < m.faces.size(); ++f) {
		const halfmesh::Mesh::Normal n = m.ComputeFaceNormal(m.faces[f]);
		EXPECT_GT(n.z(), 0.f);
		areaU += 0.5 * n.z();
	}
	EXPECT_NEAR(areaU, 7.0, 1e-6);
}

TEST(MeshIoObj, NamesMayHoldAHash)
{
	// a '#' inside a file or material name is part of it, after a blank it starts a comment
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_hash");
	halfmesh::Mesh m;
	m.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
	m.faces = {{0, 1, 2}};
	m.faceTexcoords = {{0, 0}, {1, 0}, {0, 1}};
	m.texturesDiffuse.emplace_back(4, 4);
	m.texturesDiffuse.front().setTo(cv::Scalar(10, 20, 30));
	const std::string path = (dir / "race#1.obj").string();
	ASSERT_TRUE(m.SaveOBJ(path, halfmesh::Mesh::ImageFormat::PNG));
	halfmesh::Mesh loaded;
	ASSERT_TRUE(loaded.Load(path));
	ASSERT_EQ(loaded.texturesDiffuse.size(), 1u);
	EXPECT_EQ(cv::norm(loaded.texturesDiffuse.front(), m.texturesDiffuse.front(), cv::NORM_INF), 0.0);
	halfmesh::Image3u texture(2, 2);
	texture.setTo(cv::Scalar(1, 2, 3));
	ASSERT_TRUE(cv::imwrite((dir / "map#2.png").string(), texture));
	WriteText(dir / "lib#3.mtl", "newmtl mat#4 # comment\nmap_Kd map#2.png # comment\n");
	WriteText(dir / "scene.obj",
	          "mtllib lib#3.mtl # comment\n"
	          "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\n"
	          "usemtl mat#4\t# comment\n"
	          "f 1/1 2/1 3/1\n");
	ASSERT_TRUE(loaded.Load((dir / "scene.obj").string()));
	ASSERT_EQ(loaded.texturesDiffuse.size(), 1u);
	EXPECT_EQ(loaded.texturesDiffuse.front().size(), texture.size());
}

TEST(MeshIoObj, MixedVertexNormalsStayFinite)
{
	// the corners of a vertex disagree: their mean, and zero where they are zero
	// or cancel, never NaN
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_normals");
	WriteText(dir / "normals.obj",
	          "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
	          "vn 0 0 0\nvn 0 0 1\nvn 0 0 -1\nvn 0 0 3\n"
	          "f 1//1 2//2 3//2\n"
	          "f 2//3 4//4 3//3\n"
	          "f 1//1 3//1 4//1\n");
	halfmesh::Mesh m;
	ASSERT_TRUE(m.Load((dir / "normals.obj").string()));
	ASSERT_EQ(m.vertexNormals.size(), 4u);
	EXPECT_EQ(m.vertexNormals[0], halfmesh::Mesh::Normal::Zero()); // one vn, zero
	EXPECT_EQ(m.vertexNormals[1], halfmesh::Mesh::Normal::Zero()); // +z and -z cancel
	EXPECT_EQ(m.vertexNormals[2], halfmesh::Mesh::Normal::Zero()); // +z, -z, zero
	EXPECT_EQ(m.vertexNormals[3], halfmesh::Mesh::Normal::UnitZ()); // 3z and zero
}

TEST(MeshIoObj, MalformedFilesFail)
{
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_malformed");
	const std::pair<const char*, const char*> cases[] = {
	    {"short_vertex.obj", "v 1 2\nv 0 0 0\nv 1 0 0\nf 1 2 3\n"},
	    {"bad_float.obj", "v 0 abc 0\nv 0 0 0\nv 1 0 0\nf 1 2 3\n"},
	    {"out_of_range.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n"},
	    {"relative_too_far.obj", "v 0 0 0\nv 1 0 0\nf 1 2 -3\n"},
	    {"zero_index.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n"},
	    {"no_faces.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\n"},
	};
	for (const auto& [name, text] : cases) {
		WriteText(dir / name, text);
		halfmesh::Mesh m;
		EXPECT_FALSE(m.Load((dir / name).string())) << name;
		EXPECT_TRUE(m.vertices.empty()) << name;
	}
	halfmesh::Mesh m;
	EXPECT_FALSE(m.LoadOBJ((dir / "does_not_exist.obj").string()));
}

TEST(MeshIoObj, BlocksAndChunksJoinSeamlessly)
{
	// ~38 MB of relative indices: more than one streamed block, dozens of
	// parallel chunks, every face pointing back across their seams
	const std::filesystem::path dir = ObjTestDir("halfmesh_obj_blocks");
	const std::filesystem::path path = dir / "large.obj";
	constexpr unsigned numTriangles = 800000;
	{
		std::string text;
		text.reserve(size_t(numTriangles) * 56);
		for (unsigned t = 0; t < numTriangles; ++t) {
			for (unsigned k = 0; k < 3; ++k) {
				const unsigned v = t * 3 + k;
				text += "v " + std::to_string(v % 1000) + ' ' + std::to_string(v / 1000) + ' ' + std::to_string(k) + '\n';
			}
			text += "f -3 -2 -1\n";
		}
		WriteText(path, text);
		ASSERT_GT(text.size(), size_t(32) << 20); // OBJ_BLOCK_BYTES
	}
	halfmesh::Mesh m;
	ASSERT_TRUE(m.Load(path.string()));
	ASSERT_EQ(m.vertices.size(), size_t(numTriangles) * 3);
	ASSERT_EQ(m.faces.size(), size_t(numTriangles));
	bool exact = true;
	for (unsigned t = 0; t < numTriangles && exact; ++t) {
		exact = m.faces[t] == halfmesh::Mesh::Face(t * 3, t * 3 + 1, t * 3 + 2);
		for (unsigned k = 0; k < 3 && exact; ++k) {
			const unsigned v = t * 3 + k;
			exact = m.vertices[v] == halfmesh::Mesh::Vertex(static_cast<float>(v % 1000), static_cast<float>(v / 1000), static_cast<float>(k));
		}
	}
	EXPECT_TRUE(exact);
	std::filesystem::remove_all(dir);
}

TEST(MeshIoEdgeCases, ObjMinInt64PlyTruncatedPerVertexUVAndGltfEdgeCases)
{
	const std::filesystem::path dir = ObjTestDir("halfmesh_io_edgecases");

	// OBJ INT64_MIN index must fail cleanly without signed-negation UB.
	WriteText(dir / "min_int64.obj",
	          "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -9223372036854775808 2 3\n");
	{
		halfmesh::Mesh m;
		EXPECT_FALSE(m.LoadOBJ((dir / "min_int64.obj").string()));
	}

	// Truncated binary PLY must fail and leave the mesh cleared.
	{
		std::ofstream ply(dir / "truncated.ply", std::ios::binary);
		const char hdr[] =
		    "ply\nformat binary_little_endian 1.0\n"
		    "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
		    "element face 1\nproperty list uchar int vertex_indices\nend_header\n";
		ply.write(hdr, sizeof(hdr) - 1);
		const float partial[3] = {0.f, 0.f, 0.f};
		ply.write(reinterpret_cast<const char*>(partial), sizeof(partial));
		ply.close();
		halfmesh::Mesh m;
		EXPECT_FALSE(m.LoadPLY((dir / "truncated.ply").string()));
		EXPECT_TRUE(m.vertices.empty());
	}

	// SavePLY and SaveGLTF must support per-vertex UVs (size == vertices.size()).
	{
		halfmesh::Mesh m;
		m.vertices = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
		m.faces = {{0, 1, 2}, {0, 2, 3}};
		m.faceTexcoords = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}};
		EXPECT_TRUE(m.SavePLY((dir / "per_vert_uv.ply").string()));
		EXPECT_TRUE(m.SaveGLTF((dir / "per_vert_uv.gltf").string(), /*binary=*/false));
		halfmesh::Mesh loadedGltf;
		ASSERT_TRUE(loadedGltf.LoadGLTF((dir / "per_vert_uv.gltf").string()));
		EXPECT_EQ(loadedGltf.faces.size(), 2u);
	}

	// glTF: cyclic node hierarchy fails cleanly; OOB accessor fails; det < 0 flips winding.
	WriteText(dir / "cycle.gltf",
	          R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[0]}]})");
	{
		halfmesh::Mesh m;
		EXPECT_FALSE(m.LoadGLTF((dir / "cycle.gltf").string()));
	}

	WriteText(dir / "oob.gltf",
	          R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":12,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAA"}],)"
	          R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":12}],"accessors":[{"bufferView":0,"byteOffset":100,"componentType":5126,"count":3,"type":"VEC3"}],)"
	          R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0}],"scene":0,"scenes":[{"nodes":[0]}]})");
	{
		halfmesh::Mesh m;
		EXPECT_FALSE(m.LoadGLTF((dir / "oob.gltf").string()));
	}

	// one triangle under a node mirrored in x (negative determinant)
	{
		tinygltf::Model gm;
		gm.asset.version = "2.0";
		tinygltf::Buffer buf;
		const float pos[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f};
		const uint16_t idx[3] = {0, 1, 2};
		buf.data.resize(sizeof(pos) + sizeof(idx));
		std::memcpy(buf.data.data(), pos, sizeof(pos));
		std::memcpy(buf.data.data() + sizeof(pos), idx, sizeof(idx));
		gm.buffers.push_back(std::move(buf));

		tinygltf::BufferView bvPos, bvIdx;
		bvPos.buffer = 0;
		bvPos.byteOffset = 0;
		bvPos.byteLength = sizeof(pos);
		bvIdx.buffer = 0;
		bvIdx.byteOffset = sizeof(pos);
		bvIdx.byteLength = sizeof(idx);
		gm.bufferViews = {bvPos, bvIdx};

		tinygltf::Accessor acPos, acIdx;
		acPos.bufferView = 0;
		acPos.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
		acPos.count = 3;
		acPos.type = TINYGLTF_TYPE_VEC3;
		acIdx.bufferView = 1;
		acIdx.componentType = TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT;
		acIdx.count = 3;
		acIdx.type = TINYGLTF_TYPE_SCALAR;
		gm.accessors = {acPos, acIdx};

		tinygltf::Primitive prim;
		prim.attributes["POSITION"] = 0;
		prim.indices = 1;
		tinygltf::Mesh mesh;
		mesh.primitives.push_back(prim);
		gm.meshes.push_back(mesh);

		tinygltf::Node node;
		node.mesh = 0;
		node.scale = {-1.0, 1.0, 1.0};
		gm.nodes.push_back(node);
		tinygltf::Scene scene;
		scene.nodes = {0};
		gm.scenes.push_back(scene);
		gm.defaultScene = 0;

		tinygltf::TinyGLTF writer;
		ASSERT_TRUE(writer.WriteGltfSceneToFile(&gm, (dir / "mirrored.gltf").string(), true, true, true, false));

		halfmesh::Mesh loaded;
		ASSERT_TRUE(loaded.LoadGLTF((dir / "mirrored.gltf").string()));
		ASSERT_EQ(loaded.faces.size(), 1u);
		// Winding must flip so the mirrored triangle normal keeps positive Z (0,0,1).
		const halfmesh::Mesh::Normal n = loaded.ComputeFaceNormal(loaded.faces[0]);
		EXPECT_GT(n.z(), 0.f);
	}

	std::filesystem::remove_all(dir);
}
