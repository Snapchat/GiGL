#include "distributed/served_feature_types.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gigl::distributed {
namespace {

const std::optional<FeatureStoreColumns>& storeAt(const ServedFeatureType& type, FeatureStore store) {
    switch (store) {
        case FeatureStore::NodeLabels:
            return type.nodeLabels;
        case FeatureStore::Raw:
            return type.raw;
        case FeatureStore::Packed:
            return type.packed;
    }
    throw std::invalid_argument("unknown feature store");
}

FeatureStoreSchema schemaOfStore(const ValidatedFeatureType& type, FeatureStore featureStore) {
    const size_t slot = storeIndex(featureStore);
    const std::optional<gigl::RegisteredFeatureColumns>& store = type.stores[slot];
    if (!store.has_value()) {
        return FeatureStoreSchema{/*present=*/false,
                                  /*scalarType=*/static_cast<int32_t>(c10::ScalarType::Byte),
                                  /*columns=*/0,
                                  /*rowBytes=*/0};
    }
    return FeatureStoreSchema{/*present=*/true,
                              /*scalarType=*/static_cast<int32_t>(type.scalarTypes[slot]),
                              /*columns=*/type.columns[slot],
                              /*rowBytes=*/store->rowBytes};
}

} // namespace

FeatureStoreMask storeMaskOf(FeatureStore store) {
    switch (store) {
        case FeatureStore::NodeLabels:
            return FeatureStoreMask::NodeLabels;
        case FeatureStore::Raw:
            return FeatureStoreMask::Raw;
        case FeatureStore::Packed:
            return FeatureStoreMask::Packed;
    }
    throw std::invalid_argument("unknown feature store");
}

std::string_view storeName(FeatureStore store) {
    switch (store) {
        case FeatureStore::NodeLabels:
            return "node labels";
        case FeatureStore::Raw:
            return "raw";
        case FeatureStore::Packed:
            return "packed";
    }
    throw std::invalid_argument("unknown feature store");
}

std::vector<ValidatedFeatureType> validateFeatureTypes(const std::vector<ServedFeatureType>& types) {
    std::vector<ValidatedFeatureType> validated;
    validated.reserve(types.size());
    for (size_t typeIndex = 0; typeIndex < types.size(); ++typeIndex) {
        const ServedFeatureType& type = types[typeIndex];
        if (typeIndex > 0 && !(types[typeIndex - 1].key < type.key)) {
            throw std::invalid_argument("feature type keys must be strictly sorted and unique: '" + type.key + "'");
        }
        ValidatedFeatureType entry;
        entry.key = type.key;
        entry.columns.fill(0);
        entry.scalarTypes.fill(c10::ScalarType::Byte);
        bool hasStore = false;
        for (const FeatureStore featureStore : kFeatureStores) {
            const std::optional<FeatureStoreColumns>& store = storeAt(type, featureStore);
            if (!store.has_value()) {
                continue;
            }
            hasStore = true;
            const size_t slot = storeIndex(featureStore);
            const torch::Tensor& values = store->values;
            if (featureStore == FeatureStore::NodeLabels && values.scalar_type() != torch::kInt64) {
                throw std::invalid_argument("feature type '" + type.key + "': node labels must be int64");
            }
            if (featureStore == FeatureStore::Packed && values.scalar_type() != torch::kUInt8) {
                throw std::invalid_argument("feature type '" + type.key + "': packed features must be uint8");
            }
            entry.stores[slot] = gigl::makeFeatureColumns(values, /*idToRow=*/std::nullopt, store->idOffset);
            // makeFeatureColumns multiplies without a check; a store of no rows could name an absurd width.
            const bool rowBytesFit =
                values.size(1) <=
                std::numeric_limits<int64_t>::max() / std::max<int64_t>(1, static_cast<int64_t>(values.element_size()));
            TORCH_CHECK(rowBytesFit,
                        "feature type '",
                        type.key,
                        "': a row of the ",
                        storeName(featureStore),
                        " store is too wide");
            entry.columns[slot] = values.size(1);
            entry.scalarTypes[slot] = values.scalar_type();
        }
        if (!hasStore) {
            throw std::invalid_argument("feature type '" + type.key + "' has no store");
        }
        validated.push_back(std::move(entry));
    }
    return validated;
}

const gigl::RegisteredFeatureColumns& columnsOf(const ValidatedFeatureType& type, FeatureStore store) {
    const std::optional<gigl::RegisteredFeatureColumns>& columns = type.stores[storeIndex(store)];
    if (!columns) {
        throw std::logic_error("feature type '" + type.key + "' does not have the store");
    }
    return *columns;
}

int64_t wireRowBytes(const ValidatedFeatureType& type, FeatureStoreMask storeMask) {
    if (storeMask == FeatureStoreMask::None || (storeMask & FeatureStoreMask::All) != storeMask) {
        throw std::invalid_argument("feature store mask must be a non-empty set of the three store bits");
    }
    int64_t total = 0;
    for (const FeatureStore featureStore : kFeatureStores) {
        if (!hasStore(storeMask, storeMaskOf(featureStore))) {
            continue;
        }
        const std::optional<gigl::RegisteredFeatureColumns>& store = type.stores[storeIndex(featureStore)];
        if (!store.has_value()) {
            throw std::invalid_argument("feature type '" + type.key + "' has no " +
                                        std::string(storeName(featureStore)) + " store");
        }
        if (__builtin_add_overflow(total, store->rowBytes, &total)) {
            throw std::overflow_error("feature row bytes overflow");
        }
    }
    return total;
}

std::vector<FeatureTypeSchema> schemasOf(const std::vector<ValidatedFeatureType>& types) {
    std::vector<FeatureTypeSchema> schemas;
    schemas.reserve(types.size());
    for (const ValidatedFeatureType& type : types) {
        schemas.push_back(FeatureTypeSchema{type.key,
                                            schemaOfStore(type, FeatureStore::NodeLabels),
                                            schemaOfStore(type, FeatureStore::Raw),
                                            schemaOfStore(type, FeatureStore::Packed)});
    }
    return schemas;
}

} // namespace gigl::distributed
