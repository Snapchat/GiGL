// Feature row lookup over registered feature stores, for remote feature requests, without Python.
//
// GiGL answers another rank's feature request with GLT's Python RPC callee, which runs FusedFeatureStore.cpu_get
// (gigl/distributed/utils/fused_feature.py), so torch RPC takes the interpreter lock to unpickle the request, gather
// the rows and pickle the reply. A TorchScript function that calls lookupFeatureRows runs on the RPC thread with no
// interpreter lock.
//
// Each fused feature lookup registers, once per entity type, where every store's bytes go in a served row: the
// store's 2-D values, how an id maps to a row of them, and the byte offset of its columns. The registry key is the
// lookup's RPC callee id (identical on every rank) and the entity type's key. A lookup builds the same uint8 rows as
// FusedFeatureStore.cpu_get.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gigl {

// One store of a served row. Row `row` of `values` is copied, as bytes, to bytes [byteOffset, byteOffset + rowBytes)
// of the served row, where rowBytes is values.size(1) * values.element_size(). The tensors are references to the
// dataset's storage, not copies.
//
// Exactly one of idToRow and idOffset is set, by how the store's partition maps an id to a row:
//   - idToRow, for a tensor partition book: the partition's ids are arbitrary, so a tensor maps each id to a row.
//   - idOffset, for a range partition book: the partition holds the contiguous ids starting at idOffset.
struct RegisteredFeatureColumns {
    torch::Tensor values;                 // 2-D, contiguous, CPU, any dtype
    std::optional<torch::Tensor> idToRow; // 1-D int64, contiguous, CPU: row = idToRow[id]
    std::optional<int64_t> idOffset;      // row = id - idOffset
    int64_t byteOffset;                   // where the store's bytes start in a served row
    int64_t rowBytes;                     // values.size(1) * values.element_size()
};

// Every store of one entity type, and the width of a served row.
struct RegisteredFeatureRows {
    std::vector<RegisteredFeatureColumns> columns;
    int64_t servedRowBytes; // width of a served row, padding included
    int64_t paddingOffset;  // bytes from here to servedRowBytes are zero
};

// The checks makeFeatureRows runs on one store: values 2-D, CPU, contiguous, not a negated or conjugated view;
// exactly one of idToRow (1-D int64 CPU contiguous) and idOffset (>= 0). byteOffset is 0 and rowBytes is
// values.size(1) * values.element_size(). Throws c10::Error with the "registerFeatureRows:" messages.
RegisteredFeatureColumns makeFeatureColumns(const torch::Tensor& values,
                                            const std::optional<torch::Tensor>& idToRow,
                                            const std::optional<int64_t>& idOffset);

// For i in [0, idCount): copies the rowBytes bytes of the row of ids[i] to
// destination + row(i) * destinationRowStrideBytes, where row(i) = (*destinationRows)[i], or i without destinationRows.
// columns.byteOffset is ignored: the caller adds it to destination. Same id checks, order and c10::Error messages as
// lookupFeatureRows; a zero-width store checks ids and copies nothing. Does not check destination bounds.
// Single-threaded. Never allocates.
void gatherFeatureColumns(const RegisteredFeatureColumns& columns,
                          const int64_t* ids,
                          int64_t idCount,
                          std::optional<const int64_t*> destinationRows,
                          uint8_t* destination,
                          int64_t destinationRowStrideBytes);

// Validates the stores of one entity type and returns them as a RegisteredFeatureRows. The i-th store is values[i],
// mapped by idToRows[i] or idOffsets[i] (exactly one of the two), at byte byteOffsets[i] of a servedRowBytes-wide row.
// Stores must be 2-D, on the CPU, contiguous and not lazily negated or conjugated views, and id offsets must be
// non-negative. Their columns must be adjacent and in order, the first store at byte
// 0, and end within the row; the bytes after the last store are padding.
RegisteredFeatureRows makeFeatureRows(const std::vector<torch::Tensor>& values,
                                      const std::vector<std::optional<torch::Tensor>>& idToRows,
                                      const std::vector<std::optional<int64_t>>& idOffsets,
                                      const std::vector<int64_t>& byteOffsets,
                                      int64_t servedRowBytes);

// Registers (or replaces) the stores of (lookupId, typeKey), validated as makeFeatureRows does.
//
// lookupId is the fused feature lookup's RPC callee id. GLT's rpc_register numbers callees in registration order and
// checks that every rank got the same id, so a request names the server's stores by the id the caller holds. typeKey
// names one entity type of the lookup; gigl/distributed/utils/native_feature_lookup.py builds it and documents how
// registration and requests fit together.
void registerFeatureRows(int64_t lookupId,
                         const std::string& typeKey,
                         const std::vector<torch::Tensor>& values,
                         const std::vector<std::optional<torch::Tensor>>& idToRows,
                         const std::vector<std::optional<int64_t>>& idOffsets,
                         const std::vector<int64_t>& byteOffsets,
                         int64_t servedRowBytes);

// Removes every entity type registered under lookupId. In-flight lookups keep their tensors.
void unregisterFeatureRows(int64_t lookupId);

// The served uint8 rows [ids.size(0), servedRowBytes] of `ids` (int64, CPU, 1-D) from the stores registered under
// (lookupId, typeKey). Raises when nothing is registered there. Delegates to the overload below.
torch::Tensor lookupFeatureRows(int64_t lookupId, const std::string& typeKey, const torch::Tensor& ids);

// The same lookup over stores the caller already holds, with no registry involved: for a C++ caller that has the
// stores, or a C++ unit test. The caller keeps `rows` alive for the call.
//
// For every store, the bytes of its row for each id go at the store's byte offset; the rest of the row is zero.
// Raises if an id is outside an id-to-row mapping or below an id offset, or if a row is outside the store's values,
// including for a zero-width store. FusedFeatureStore.cpu_get differs on two inputs a sampler never sends: it reads a
// negative id from the end of an id-to-row mapping, where this lookup raises, and it accepts int32 ids, where this
// lookup requires int64.
torch::Tensor lookupFeatureRows(const RegisteredFeatureRows& rows, const torch::Tensor& ids);

} // namespace gigl
