// Python bindings for the lossless feature compression kernels; see lossless_codec.h.
// gigl.common.utils.feature_quantization.lossless and lossless_compression call them.

#include <pybind11/stl.h>
#include <torch/extension.h>

#include "lossless_codec.h"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Single-pass CPU scan and encode for lossless feature compression.";
    // The member names are the FeatureCodec encoding names, so Python maps an encoding to its member by name.
    py::enum_<gigl::LosslessEncoding>(m, "Encoding")
        .value("float32", gigl::LosslessEncoding::Float32)
        .value("int32", gigl::LosslessEncoding::Int32)
        .value("int16", gigl::LosslessEncoding::Int16)
        .value("int8", gigl::LosslessEncoding::Int8)
        .value("uint8", gigl::LosslessEncoding::Uint8)
        .value("uint8_bias1", gigl::LosslessEncoding::Uint8Bias1)
        .value("bit", gigl::LosslessEncoding::Bit);
    m.def("column_stats", &gigl::losslessColumnStats, py::arg("features"), py::call_guard<py::gil_scoped_release>());
    m.def("encode",
          &gigl::losslessEncode,
          py::arg("features"),
          py::arg("out"),
          py::arg("out_byte_offset"),
          py::arg("encoding_groups"),
          py::arg("remaining_out") = py::none(),
          py::arg("remaining_column_runs") = std::vector<gigl::LosslessColumnRun>{},
          py::call_guard<py::gil_scoped_release>());
}
