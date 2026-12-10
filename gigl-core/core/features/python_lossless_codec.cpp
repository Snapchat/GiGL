// Python bindings for the lossless feature compression kernels; see lossless_codec.h.
// gigl.common.utils.feature_quantization.lossless and lossless_compression call them.

#include <pybind11/stl.h>
#include <torch/extension.h>

#include "lossless_codec.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Single-pass CPU scan and encode for lossless feature compression.";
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
}
