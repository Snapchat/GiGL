// The feature stores a server serves, checked once at construction, and the schema they give the wire protocol.

#pragma once

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "distributed/feature_messages.h"
#include "features/feature_lookup.h"

namespace gigl::distributed {

// The feature stores of a feature type. The value is the position of the store in a served row and in the per-store
// arrays of ValidatedFeatureType.
enum class FeatureStore : uint8_t {
    NodeLabels = 0,
    Raw = 1,
    Packed = 2,
};

// Every store, in wire order.
inline constexpr std::array<FeatureStore, kFeatureStoreCount> kFeatureStores{
    FeatureStore::NodeLabels, FeatureStore::Raw, FeatureStore::Packed};

// The position of `store` in the per-store arrays.
constexpr size_t storeIndex(FeatureStore store) {
    return static_cast<size_t>(store);
}

// The mask that holds `store` alone. Throws std::invalid_argument for a value that is not a FeatureStore.
FeatureStoreMask storeMaskOf(FeatureStore store);

// The name of `store`, for messages. Throws std::invalid_argument for a value that is not a FeatureStore.
std::string_view storeName(FeatureStore store);

// One store of a node or edge type. The partition owns the contiguous ids from idOffset on, so the row of an id is
// id - idOffset. The tensor is referenced, not copied.
struct FeatureStoreColumns {
    torch::Tensor values; // 2-D
    int64_t idOffset;     // the id of row 0
};

// One node or edge type's stores. key = "node/<entity key>" or "edge/<entity key>". At least one store is set.
// nodeLabels must be int64, packed uint8; raw may have any dtype.
struct ServedFeatureType {
    std::string key;
    std::optional<FeatureStoreColumns> nodeLabels;
    std::optional<FeatureStoreColumns> raw;
    std::optional<FeatureStoreColumns> packed;
};

struct ValidatedFeatureType {
    std::string key;
    // The three arrays are indexed by storeIndex().
    std::array<std::optional<gigl::RegisteredFeatureColumns>, kFeatureStoreCount> stores;
    std::array<int64_t, kFeatureStoreCount> columns;             // values.size(1), 0 when absent
    std::array<c10::ScalarType, kFeatureStoreCount> scalarTypes; // values dtype, kByte when absent
};

// Strictly sorted keys, at least one store each, node labels int64, packed uint8, each store as makeFeatureColumns.
// std::invalid_argument for the first four, c10::Error for the last.
std::vector<ValidatedFeatureType> validateFeatureTypes(const std::vector<ServedFeatureType>& types);

// The columns of a store that the type has. std::logic_error if it does not have it.
const gigl::RegisteredFeatureColumns& columnsOf(const ValidatedFeatureType& type, FeatureStore store);

// Sum of the rowBytes of the stores in storeMask, in store order. std::invalid_argument for an empty mask, a mask with
// a bit outside FeatureStoreMask::All, or a bit whose store is absent. std::overflow_error if the sum does not fit in
// int64.
int64_t wireRowBytes(const ValidatedFeatureType& type, FeatureStoreMask storeMask);

std::vector<FeatureTypeSchema> schemasOf(const std::vector<ValidatedFeatureType>& types);

} // namespace gigl::distributed
