// Python bindings and the TorchScript operator for the native feature row lookup.
//
// Importing this module registers torch.ops.gigl_core.lookup_features, which a TorchScript function calls so torch
// RPC serves remote feature requests without the interpreter lock. The pybind functions register and unregister a
// fused feature lookup's stores.

#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <string>

#include "feature_lookup.h"

namespace py = pybind11;

// FRAGMENT so that other gigl-core extension modules can add operators to the `gigl_core` namespace (only one
// TORCH_LIBRARY per namespace may exist in a process).
TORCH_LIBRARY_FRAGMENT(gigl_core, m) {
    m.def("lookup_features(int lookup_id, str type_key, Tensor ids) -> Tensor",
          [](int64_t lookupId, const std::string& typeKey, const torch::Tensor& ids) {
              return gigl::lookupFeatureRows(lookupId, typeKey, ids);
          });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Feature row lookup over registered feature stores, for remote requests, without the interpreter lock.";

    m.def("register_feature_rows",
          &gigl::registerFeatureRows,
          py::arg("lookup_id"),
          py::arg("type_key"),
          py::arg("values"),
          py::arg("id_to_rows"),
          py::arg("id_offsets"),
          py::arg("byte_offsets"),
          py::arg("served_row_bytes"));
    m.def("unregister_feature_rows", &gigl::unregisterFeatureRows, py::arg("lookup_id"));
}
