/*
* GpuArrays.h
*
* Copyright (c) 2026 cDc <cdc.seacave@gmail.com>
*
* This file is part of the halfmesh library, distributed under the MIT License.
* See the LICENSE file in the project root for the full license text.
*/

// Arrays in the memory of an NVIDIA GPU, in and out, over DLPack: what PyTorch, CuPy
// and JAX pass arrays to each other with. No library of theirs is needed here.
#pragma once

#include <pybind11/pybind11.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

// The part of dlpack.h (https://github.com/dmlc/dlpack) that this needs.
namespace dlpack {
enum : int32_t { kCuda = 2 };
enum : uint8_t { kInt = 0,
	             kUInt = 1,
	             kFloat = 2,
	             kBool = 6 };
struct Device
{
	int32_t type, id;
};
struct Type
{
	uint8_t code, bits;
	uint16_t lanes;
};
struct Tensor
{
	void* data;
	Device device;
	int32_t ndim;
	Type type;
	int64_t* shape;
	int64_t* strides; // null: in C order without gaps
	uint64_t byteOffset;
};
struct ManagedTensor
{
	Tensor tensor;
	void* context;
	void (*deleter)(ManagedTensor*);
};
} // namespace dlpack

// An array of the caller's, held for the duration of a call.
class GpuInput
{
	public:
	// whether a Python object is an array on a CUDA device
	static bool Is(py::handle array)
	{
		if (!py::hasattr(array, "__dlpack_device__") || !py::hasattr(array, "__dlpack__"))
			return false;
		return py::cast<std::pair<int, int>>(py::tuple(array.attr("__dlpack_device__")())).first == dlpack::kCuda;
	}

	GpuInput() = default;
	// `columns`: 0 for an array of one dimension
	GpuInput(const py::object& array, const char* name, int64_t columns) :
	    name(name)
	{
		if (array.is_none())
			return;
		if (!Is(array))
			throw py::value_error(this->name + " must be on the GPU as well: the arrays of a call are all there or all numpy");
		// (1: ready for what comes next on the default stream)
		const py::capsule capsule = array.attr("__dlpack__")(py::arg("stream") = 1);
		auto* taken = static_cast<dlpack::ManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"));
		if (!taken)
			throw py::error_already_set();
		PyCapsule_SetName(capsule.ptr(), "used_dltensor");
		held = std::shared_ptr<dlpack::ManagedTensor>(taken, [](dlpack::ManagedTensor* tensor) {
			if (tensor->deleter)
				tensor->deleter(tensor);
		});
		const dlpack::Tensor& tensor = held->tensor;
		if (tensor.ndim != (columns ? 2 : 1) || (columns && tensor.shape[1] != columns))
			throw py::value_error(this->name + " must have shape [N" + (columns ? "," + std::to_string(columns) : std::string()) + "]");
		const bool empty = tensor.shape[0] == 0;
		int64_t step = 1;
		for (int axis = tensor.ndim - 1; axis >= 0; --axis) {
			if (!empty && tensor.strides && tensor.shape[axis] > 1 && tensor.strides[axis] != step)
				throw py::value_error(this->name + " must be C-contiguous");
			step *= tensor.shape[axis];
		}
	}

	bool Given() const { return held != nullptr; }
	size_t Rows() const { return static_cast<size_t>(held->tensor.shape[0]); }
	int DeviceId() const { return held->tensor.device.id; }
	dlpack::Type Type() const { return held->tensor.type; }
	// The rows as the library reads them; empty when not given.
	template <typename Row>
	std::span<const Row> As(std::initializer_list<dlpack::Type> types, const char* typeNames) const
	{
		if (!Given())
			return {};
		bool fits = false;
		for (const dlpack::Type type : types)
			fits = fits || (type.code == Type().code && type.bits == Type().bits && Type().lanes == 1);
		if (!fits)
			throw py::value_error(name + " must be " + typeNames);
		return {reinterpret_cast<const Row*>(static_cast<const char*>(held->tensor.data) + held->tensor.byteOffset), Rows()};
	}
	template <typename Row>
	std::span<const Row> Floats() const { return As<Row>({{dlpack::kFloat, 32, 1}}, "float32"); }
	template <typename Row>
	std::span<const Row> Indices() const { return As<Row>({{dlpack::kInt, 32, 1}, {dlpack::kUInt, 32, 1}}, "int32 or uint32"); }
	std::span<const uint8_t> Mask(size_t rows) const
	{
		if (Given() && Rows() != rows)
			throw py::value_error(name + " must have one entry for each of the " + std::to_string(rows) + " vertices");
		return As<uint8_t>({{dlpack::kBool, 8, 1}}, "boolean");
	}

	private:
	std::string name;
	std::shared_ptr<dlpack::ManagedTensor> held;
};

// An array of the result, for the caller's library to take: torch.from_dlpack(array).
class GpuOutput
{
	public:
	GpuOutput(std::shared_ptr<void> memory, std::vector<int64_t> shape, dlpack::Type type, int device) :
	    memory(std::move(memory)), shape(std::move(shape)), type(type), device{dlpack::kCuda, device} {}

	static void Bind(py::module_& m)
	{
		py::class_<GpuOutput>(m, "GpuArray", "An array in the memory of a GPU, as a call with arrays there returns it. It is taken without a copy by what reads DLPack: torch.from_dlpack(array), cupy.from_dlpack(array).")
		    .def_property_readonly("shape", [](const GpuOutput& self) { return py::tuple(py::cast(self.shape)); })
		    .def_property_readonly("dtype", &GpuOutput::TypeName)
		    .def("__len__", [](const GpuOutput& self) { return self.shape.front(); })
		    .def("__repr__", [](const GpuOutput& self) { return "halfmesh.GpuArray(shape=" + std::string(py::str(py::tuple(py::cast(self.shape)))) + ", dtype=" + self.TypeName() + ", device=" + std::to_string(self.device.id) + ")"; })
		    .def("__dlpack_device__", [](const GpuOutput& self) { return std::pair(self.device.type, self.device.id); })
		    // the run is done: nothing is left to wait for on any stream
		    .def("__dlpack__", [](const GpuOutput& self, const py::object&, const py::object&, const py::object& device, const py::object& copy) {
			    if (!copy.is_none() && py::cast<bool>(copy))
				    throw py::buffer_error("a GpuArray is not copied: copy what from_dlpack returns");
			    if (!device.is_none() && py::cast<std::pair<int, int>>(py::tuple(device)) != std::pair<int, int>(self.device.type, self.device.id))
				    throw py::buffer_error("a GpuArray stays on its GPU: move what from_dlpack returns");
			    return self.Export(); }, py::kw_only(), py::arg("stream") = py::none(), py::arg("max_version") = py::none(), py::arg("dl_device") = py::none(), py::arg("copy") = py::none());
	}

	private:
	std::string TypeName() const { return (type.code == dlpack::kFloat ? "float" : type.code == dlpack::kInt ? "int"
		                                                                                                     : "uint")
		                                  + std::to_string(type.bits); }
	py::capsule Export() const
	{
		struct Exported
		{
			dlpack::ManagedTensor tensor;
			GpuOutput array;
		};
		auto* exported = new Exported{{}, *this};
		exported->tensor.tensor = {exported->array.memory.get(), device, static_cast<int32_t>(shape.size()), type, exported->array.shape.data(), nullptr, 0};
		exported->tensor.context = exported;
		exported->tensor.deleter = [](dlpack::ManagedTensor* tensor) { delete static_cast<Exported*>(tensor->context); };
		return py::capsule(&exported->tensor, "dltensor", [](PyObject* capsule) {
			// (under another name it was taken, and is the taker's to free)
			if (PyCapsule_IsValid(capsule, "dltensor")) {
				auto* tensor = static_cast<dlpack::ManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
				tensor->deleter(tensor);
			}
		});
	}

	std::shared_ptr<void> memory;
	std::vector<int64_t> shape;
	dlpack::Type type;
	dlpack::Device device;
};

// The first argument of an overload for arrays on a GPU: any other object leaves the
// call to the overload for numpy.
struct OnGpu
{
	py::object array;
};

namespace pybind11::detail {
template <>
struct type_caster<OnGpu>
{
	PYBIND11_TYPE_CASTER(OnGpu, const_name("GpuArray"));
	bool load(handle source, bool)
	{
		if (!GpuInput::Is(source))
			return false;
		value.array = reinterpret_borrow<object>(source);
		return true;
	}
};
} // namespace pybind11::detail
