// Python bindings for the lossless feature compression kernels; see lossless_codec.h.
// gigl.common.utils.feature_quantization.lossless calls them and keeps the torch implementation for every other case.

#include <pybind11/stl.h>
#include <torch/extension.h>

#include "lossless_codec.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Single-pass CPU scan, encode and decode for lossless feature compression.";
    m.def("column_stats", &gigl::losslessColumnStats, py::arg("features"), py::call_guard<py::gil_scoped_release>());
    m.def("encode",
          &gigl::losslessEncode,
          py::arg("features"),
          py::arg("out"),
          py::arg("out_byte_offset"),
          py::arg("groups"),
          py::arg("remaining_out") = py::none(),
          py::arg("remaining_runs") = py::none(),
          py::call_guard<py::gil_scoped_release>());
    m.def("decode",
          &gigl::losslessDecode,
          py::arg("rows"),
          py::arg("out"),
          py::arg("groups"),
          py::call_guard<py::gil_scoped_release>());
}
