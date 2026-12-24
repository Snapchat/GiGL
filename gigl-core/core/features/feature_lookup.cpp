// Serves feature row lookups for remote feature requests. This is a copy of FusedFeatureStore.cpu_get
// (gigl/distributed/utils/fused_feature.py), which GLT's RpcFeatureLookupCallee.call runs for the same request
// through DistFeature.local_get:
//   https://github.com/alibaba/graphlearn-for-pytorch/blob/88ff111ac0d9e45c6c9d2d18cfc5883dca07e9f9/graphlearn_torch/python/distributed/dist_feature.py#L57-L66
//
// The layout of a served row (the byte offset of each store and the padded width) comes from the caller, which reads
// served rows with the same layout; registerFeatureRows only checks that the stores are adjacent and fit in the row.
//
// The GLT link is pinned to the commit in GLT_COMMIT (gigl/scripts/glt_wheel_cache.py); update it when the pin moves.

#include "feature_lookup.h"

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>

namespace gigl {

namespace {

// A registry key: (lookup id, type key). The lookup id is the fused feature lookup's RPC callee id and the type key
// names one entity type of that lookup.
using FeatureKey = std::pair<int64_t, std::string>;

// The registry is read once per request and written when a sampler is built, which in graph-store mode happens inside
// a worker that is already serving other samplers' requests. Lookups take the mutex in shared mode and hold it only to
// copy the shared_ptr, as the neighbor registry in neighbor_lookup.cpp does.
std::shared_mutex& registryMutex() {
    static std::shared_mutex mutex;
    return mutex;
}

std::map<FeatureKey, std::shared_ptr<const RegisteredFeatureRows>>& registry() {
    static std::map<FeatureKey, std::shared_ptr<const RegisteredFeatureRows>> rowsByKey;
    return rowsByKey;
}

std::shared_ptr<const RegisteredFeatureRows> findRows(int64_t lookupId, const std::string& typeKey) {
    std::shared_lock<std::shared_mutex> lock(registryMutex());
    auto it = registry().find({lookupId, typeKey});
    if (it == registry().end()) {
        return nullptr;
    }
    return it->second;
}

// The gather reads raw bytes at offsets computed from the tensor's shape, so it needs a dense CPU tensor of this rank.
void checkDenseCpuTensor(const torch::Tensor& tensor, int64_t dim, const char* name) {
    TORCH_CHECK(tensor.device().is_cpu(), "registerFeatureRows: ", name, " must be on the CPU");
    TORCH_CHECK(tensor.dim() == dim, "registerFeatureRows: ", name, " must be ", dim, "-D");
    TORCH_CHECK(tensor.is_contiguous(), "registerFeatureRows: ", name, " must be contiguous");
}

} // namespace

RegisteredFeatureColumns makeFeatureColumns(const torch::Tensor& values,
                                            const std::optional<torch::Tensor>& idToRow,
                                            const std::optional<int64_t>& idOffset) {
    checkDenseCpuTensor(values, /*dim=*/2, "values");
    // The gather copies stored bytes, so a lazily negated or conjugated view would be served unresolved.
    const bool hasLazyFlag = values.is_neg() || values.is_conj();
    TORCH_CHECK(!hasLazyFlag, "registerFeatureRows: values must not be a negated or conjugated view");
    RegisteredFeatureColumns columns;
    columns.values = values;
    columns.byteOffset = 0;
    columns.rowBytes = values.size(1) * static_cast<int64_t>(values.element_size());
    TORCH_CHECK(idToRow.has_value() != idOffset.has_value(),
                "registerFeatureRows: a store must have exactly one of an id-to-row mapping and an id offset");
    if (idToRow.has_value()) {
        checkDenseCpuTensor(*idToRow, /*dim=*/1, "id_to_rows");
        TORCH_CHECK(idToRow->scalar_type() == torch::kInt64, "registerFeatureRows: id_to_rows must be int64");
        columns.idToRow = *idToRow;
    }
    // A non-negative offset keeps id - offset from overflowing once id >= offset is checked.
    TORCH_CHECK(idOffset.value_or(0) >= 0, "registerFeatureRows: id offsets must be >= 0");
    columns.idOffset = idOffset;
    return columns;
}

RegisteredFeatureRows makeFeatureRows(const std::vector<torch::Tensor>& values,
                                      const std::vector<std::optional<torch::Tensor>>& idToRows,
                                      const std::vector<std::optional<int64_t>>& idOffsets,
                                      const std::vector<int64_t>& byteOffsets,
                                      int64_t servedRowBytes) {
    const bool sameLength =
        values.size() == idToRows.size() && values.size() == idOffsets.size() && values.size() == byteOffsets.size();
    TORCH_CHECK(sameLength, "registerFeatureRows: values, id_to_rows, id_offsets and byte_offsets differ in length");
    TORCH_CHECK(servedRowBytes > 0, "registerFeatureRows: served_row_bytes must be positive");
    RegisteredFeatureRows rows;
    rows.servedRowBytes = servedRowBytes;
    rows.paddingOffset = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        RegisteredFeatureColumns columns = makeFeatureColumns(values[i], idToRows[i], idOffsets[i]);
        columns.byteOffset = byteOffsets[i];
        // Adjacent stores leave no byte of a served row unwritten except the padding, which the lookup zeroes.
        TORCH_CHECK(columns.byteOffset == rows.paddingOffset,
                    "registerFeatureRows: each store must start where the previous one ends, the first at byte 0");
        TORCH_CHECK(columns.byteOffset + columns.rowBytes <= servedRowBytes,
                    "registerFeatureRows: a store's columns end past served_row_bytes");
        rows.paddingOffset = columns.byteOffset + columns.rowBytes;
        rows.columns.push_back(std::move(columns));
    }
    return rows;
}

void registerFeatureRows(int64_t lookupId,
                         const std::string& typeKey,
                         const std::vector<torch::Tensor>& values,
                         const std::vector<std::optional<torch::Tensor>>& idToRows,
                         const std::vector<std::optional<int64_t>>& idOffsets,
                         const std::vector<int64_t>& byteOffsets,
                         int64_t servedRowBytes) {
    auto rows = std::make_shared<const RegisteredFeatureRows>(
        makeFeatureRows(values, idToRows, idOffsets, byteOffsets, servedRowBytes));
    std::unique_lock<std::shared_mutex> lock(registryMutex());
    registry()[{lookupId, typeKey}] = std::move(rows);
}

void unregisterFeatureRows(int64_t lookupId) {
    std::unique_lock<std::shared_mutex> lock(registryMutex());
    auto& rowsByKey = registry();
    for (auto it = rowsByKey.begin(); it != rowsByKey.end();) {
        if (it->first.first == lookupId) {
            it = rowsByKey.erase(it);
        } else {
            ++it;
        }
    }
}

void gatherFeatureColumns(const RegisteredFeatureColumns& columns,
                          const int64_t* ids,
                          int64_t idCount,
                          std::optional<const int64_t*> destinationRows,
                          uint8_t* destination,
                          int64_t destinationRowStrideBytes) {
    // Single-threaded, as lookupNeighbors is: requests are served concurrently on a thread pool (the RPC pool or
    // the TCP fetch server's feature pool), and one request is one partition's share of a batch, so a per-request
    // thread fan-out would compete with the other pool threads for the same cores.
    const auto* valuePtr = static_cast<const uint8_t*>(columns.values.data_ptr());
    const int64_t valueRowCount = columns.values.size(0);
    const int64_t* rowByGlobalId = nullptr;
    int64_t rowByGlobalIdCount = 0;
    int64_t idOffset = 0;
    const bool hasIdToRow = columns.idToRow.has_value();
    if (hasIdToRow) {
        rowByGlobalId = columns.idToRow->data_ptr<int64_t>();
        rowByGlobalIdCount = columns.idToRow->size(0);
    } else {
        TORCH_CHECK(columns.idOffset.has_value(),
                    "lookupFeatureRows: a store has neither an id-to-row mapping nor an id offset");
        idOffset = *columns.idOffset;
    }
    // The per-id checks are predictable branches, whose cost does not show next to the row copy.
    for (int64_t i = 0; i < idCount; ++i) {
        int64_t row = ids[i];
        if (hasIdToRow) { // not rowByGlobalId != nullptr: an empty mapping has a null data pointer
            const bool idInRange = row >= 0 && row < rowByGlobalIdCount;
            TORCH_CHECK(idInRange,
                        "lookupFeatureRows: id ",
                        row,
                        " is out of range for an id-to-row mapping of ",
                        rowByGlobalIdCount,
                        " ids");
            row = rowByGlobalId[row];
        } else {
            const bool idAtOrPastOffset = row >= idOffset;
            TORCH_CHECK(idAtOrPastOffset, "lookupFeatureRows: id ", row, " is below the store's id offset ", idOffset);
            row -= idOffset;
        }
        const bool rowInRange = row >= 0 && row < valueRowCount;
        TORCH_CHECK(
            rowInRange, "lookupFeatureRows: row ", row, " is out of range for a store of ", valueRowCount, " rows");
        // A zero-width store still checks the id, as cpu_get does; it has no bytes to copy.
        if (columns.rowBytes > 0) {
            const int64_t destinationRow = destinationRows.has_value() ? (*destinationRows)[i] : i;
            std::memcpy(destination + destinationRow * destinationRowStrideBytes,
                        valuePtr + row * columns.rowBytes,
                        static_cast<size_t>(columns.rowBytes));
        }
    }
}

torch::Tensor lookupFeatureRows(int64_t lookupId, const std::string& typeKey, const torch::Tensor& ids) {
    // The registry lock is held only to copy the shared_ptr, so a replaced registration cannot free tensors under an
    // in-flight lookup.
    const std::shared_ptr<const RegisteredFeatureRows> rows = findRows(lookupId, typeKey);
    TORCH_CHECK(rows != nullptr,
                "lookupFeatureRows: no feature rows registered for lookup ",
                lookupId,
                " and type key '",
                typeKey,
                "'");
    return lookupFeatureRows(*rows, ids);
}

torch::Tensor lookupFeatureRows(const RegisteredFeatureRows& rows, const torch::Tensor& ids) {
    TORCH_CHECK(ids.device().is_cpu(), "lookupFeatureRows: ids must be on the CPU");
    TORCH_CHECK(ids.dim() == 1, "lookupFeatureRows: ids must be 1-D");
    TORCH_CHECK(ids.scalar_type() == torch::kInt64, "lookupFeatureRows: ids must be int64, got ", ids.scalar_type());
    const torch::Tensor contiguousIds = ids.contiguous();
    const int64_t* idPtr = contiguousIds.data_ptr<int64_t>();
    const int64_t idCount = contiguousIds.size(0);
    const int64_t servedRowBytes = rows.servedRowBytes;
    torch::Tensor output = torch::empty({idCount, servedRowBytes}, torch::kUInt8);
    auto* outputPtr = output.data_ptr<uint8_t>();

    for (const RegisteredFeatureColumns& columns : rows.columns) {
        gatherFeatureColumns(columns,
                             idPtr,
                             idCount,
                             /*destinationRows=*/std::nullopt,
                             outputPtr + columns.byteOffset,
                             /*destinationRowStrideBytes=*/servedRowBytes);
    }
    const int64_t paddingBytes = servedRowBytes - rows.paddingOffset;
    if (paddingBytes > 0) {
        for (int64_t i = 0; i < idCount; ++i) {
            std::memset(outputPtr + i * servedRowBytes + rows.paddingOffset, 0, static_cast<size_t>(paddingBytes));
        }
    }
    return output;
}

} // namespace gigl
