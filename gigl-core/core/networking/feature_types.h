// The feature stores a server serves, checked once at construction, and the schema they give the wire protocol.

#pragma once

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "features/feature_lookup.h"
#include "sampling/transport/wire_format.h"

namespace gigl::transport {

// One store of a node or edge type: its 2-D values and how an id maps to a row of them (exactly one of idToRow and
// idOffset, as makeFeatureColumns checks). The tensors are referenced, not copied.
struct FeatureStoreColumns {
    torch::Tensor values;
    std::optional<torch::Tensor> idToRow;
    std::optional<int64_t> idOffset;
};

// One node or edge type's stores. key = "node/<entity key>" or "edge/<entity key>", as built by feature_type_key in
// native_feature_fetch.py. At least one store is set. nodeLabels must be int64, packed uint8; raw may have any dtype.
struct ServedFeatureType {
    std::string key;
    std::optional<FeatureStoreColumns> nodeLabels;
    std::optional<FeatureStoreColumns> raw;
    std::optional<FeatureStoreColumns> packed;
};

// Store indexes: 0 node labels, 1 raw, 2 packed. The bit of a store in a wire storeMask is 1 << index.
inline constexpr int32_t kFeatureStoreCount = 3;

struct ValidatedFeatureType {
    std::string key;
    std::array<std::optional<gigl::RegisteredFeatureColumns>, kFeatureStoreCount> stores;
    std::array<int64_t, kFeatureStoreCount> columns;             // values.size(1), 0 when absent
    std::array<c10::ScalarType, kFeatureStoreCount> scalarTypes; // values dtype, kByte when absent
};

// Strictly sorted keys, at least one store each, node labels int64, packed uint8, each store as makeFeatureColumns.
// std::invalid_argument for the first four, c10::Error for the last.
std::vector<ValidatedFeatureType> validateFeatureTypes(const std::vector<ServedFeatureType>& types);

// Sum of the rowBytes of the stores in storeMask, in store order. std::invalid_argument for an empty or unknown mask,
// or a bit whose store is absent. std::overflow_error if the sum does not fit in int64.
int64_t wireRowBytes(const ValidatedFeatureType& type, uint32_t storeMask);

std::vector<FeatureTypeSchema> schemasOf(const std::vector<ValidatedFeatureType>& types);

} // namespace gigl::transport
