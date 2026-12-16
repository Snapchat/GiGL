#include "networking/feature_types.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gigl::networking {
namespace {

const std::array<const char*, kFeatureStoreCount> kStoreNames{"node labels", "raw", "packed"};

const std::optional<FeatureStoreColumns>& storeAt(const ServedFeatureType& type, int32_t storeIndex) {
    switch (storeIndex) {
        case 0:
            return type.nodeLabels;
        case 1:
            return type.raw;
        default:
            return type.packed;
    }
}

FeatureStoreSchema schemaOfStore(const ValidatedFeatureType& type, int32_t storeIndex) {
    const std::optional<gigl::RegisteredFeatureColumns>& store = type.stores[storeIndex];
    if (!store.has_value()) {
        return FeatureStoreSchema{/*present=*/false,
                                  /*scalarType=*/static_cast<int32_t>(c10::ScalarType::Byte),
                                  /*columns=*/0,
                                  /*rowBytes=*/0};
    }
    return FeatureStoreSchema{/*present=*/true,
                              /*scalarType=*/static_cast<int32_t>(type.scalarTypes[storeIndex]),
                              /*columns=*/type.columns[storeIndex],
                              /*rowBytes=*/store->rowBytes};
}

} // namespace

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
        for (int32_t storeIndex = 0; storeIndex < kFeatureStoreCount; ++storeIndex) {
            const std::optional<FeatureStoreColumns>& store = storeAt(type, storeIndex);
            if (!store.has_value()) {
                continue;
            }
            hasStore = true;
            const torch::Tensor& values = store->values;
            if (storeIndex == 0 && values.scalar_type() != torch::kInt64) {
                throw std::invalid_argument("feature type '" + type.key + "': node labels must be int64");
            }
            if (storeIndex == 2 && values.scalar_type() != torch::kUInt8) {
                throw std::invalid_argument("feature type '" + type.key + "': packed features must be uint8");
            }
            entry.stores[storeIndex] = gigl::makeFeatureColumns(values, store->idToRow, store->idOffset);
            // makeFeatureColumns multiplies without a check; a store of no rows could name an absurd width.
            const bool rowBytesFit =
                values.size(1) <=
                std::numeric_limits<int64_t>::max() / std::max<int64_t>(1, static_cast<int64_t>(values.element_size()));
            TORCH_CHECK(rowBytesFit,
                        "feature type '",
                        type.key,
                        "': a row of the ",
                        kStoreNames[storeIndex],
                        " store is too wide");
            entry.columns[storeIndex] = values.size(1);
            entry.scalarTypes[storeIndex] = values.scalar_type();
        }
        if (!hasStore) {
            throw std::invalid_argument("feature type '" + type.key + "' has no store");
        }
        validated.push_back(std::move(entry));
    }
    return validated;
}

int64_t wireRowBytes(const ValidatedFeatureType& type, uint32_t storeMask) {
    if (storeMask == 0 || storeMask > kFeatureStoreMaskAll) {
        throw std::invalid_argument("feature store mask must be a non-empty set of the three store bits");
    }
    int64_t total = 0;
    for (int32_t storeIndex = 0; storeIndex < kFeatureStoreCount; ++storeIndex) {
        if ((storeMask & featureStoreBit(static_cast<size_t>(storeIndex))) == 0) {
            continue;
        }
        const std::optional<gigl::RegisteredFeatureColumns>& store = type.stores[storeIndex];
        if (!store.has_value()) {
            throw std::invalid_argument(std::string("feature type '") + type.key + "' has no " +
                                        kStoreNames[storeIndex] + " store");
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
        schemas.push_back(
            FeatureTypeSchema{type.key, schemaOfStore(type, 0), schemaOfStore(type, 1), schemaOfStore(type, 2)});
    }
    return schemas;
}

} // namespace gigl::networking
