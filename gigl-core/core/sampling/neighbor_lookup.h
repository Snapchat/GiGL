// One-hop neighbor lookup over a registered CSR, for local and remote sampling requests, without Python.
//
// GLT answers another rank's neighbor request with a Python RPC callee, so torch RPC takes the
// interpreter lock to unpickle the request, run the lookup and pickle the reply. A TorchScript
// function that calls lookupNeighbors runs on the RPC thread with no interpreter lock. The same
// operator, called from Python for the local partition, releases the lock for the lookup.
//
// Each sampler registers the CSR topology of its partition once, keyed by the sampler's RPC
// callee id (identical on every rank) and the edge type. Lookups take global ids and return
// what GLT's CPURandomSampler::Sample / SampleWithEdge return for the same rows.
//
// How registration, local reads and remote reads fit together: gigl/distributed/utils/native_neighbor_lookup.py.

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

namespace gigl {

// The CSR of one edge type of one partition. indptr, indices and edgeIds are references to the dataset's
// storage, not copies. cumulativeWeights is built from the edge weights at registration and owned here.
struct RegisteredCsr {
    torch::Tensor indptr;                           // int32 or int64 [rowCount + 1]
    torch::Tensor indices;                          // int32 or int64 [edgeCount]
    std::optional<torch::Tensor> edgeIds;           // int64 [edgeCount]; none when the graph has no edge ids
    std::optional<torch::Tensor> cumulativeWeights; // float32 [edgeCount], from cumulativeRowWeights; none means
                                                    // rows are sampled uniformly
    int64_t compressedIdOffset;                     // global id of row 0
    bool withEdge;                                  // whether replies carry edge ids
};

// Checks the edge weights of a CSR and returns their inclusive prefix sums within each row (float32, the length
// of edgeWeights). Edges past indptr's last entry get zero. This costs one float32 per edge, built once.
//
// Raises when edgeWeights:
//   - is not a contiguous 1-D float32 CPU tensor.
//   - is shorter than indptr's last entry.
//   - has a negative, NaN or infinite weight.
//   - has a row of two or more edges whose weights sum to zero, or past the float32 range. There is nothing to draw
//     by weight from such a row.
// A row of one edge is always copied, never drawn from, so its weight may be zero.
torch::Tensor cumulativeRowWeights(const torch::Tensor& indptr, const torch::Tensor& edgeWeights);

// The validation registerCsr does, without the registry. Error messages are unchanged and keep the "registerCsr:"
// prefix. registerCsr becomes makeRegisteredCsr plus the registry insert.
RegisteredCsr makeRegisteredCsr(torch::Tensor indptr,
                                torch::Tensor indices,
                                std::optional<torch::Tensor> edgeIds,
                                std::optional<torch::Tensor> edgeWeights,
                                int64_t compressedIdOffset,
                                bool withEdge);

// Registers (or replaces) the CSR of (samplerId, edgeType). Validates dtypes, devices and shapes, and checks the
// edge weights as cumulativeRowWeights does. With edgeWeights, a row longer than reqNum is sampled by weight;
// without, uniformly.
void registerCsr(int64_t samplerId,
                 const std::string& edgeType,
                 torch::Tensor indptr,
                 torch::Tensor indices,
                 std::optional<torch::Tensor> edgeIds,
                 std::optional<torch::Tensor> edgeWeights,
                 int64_t compressedIdOffset,
                 bool withEdge);

// Removes every edge type registered under samplerId. In-flight lookups keep their tensors.
void unregisterCsr(int64_t samplerId);

// Seeds the generator that sub-samples long rows, as GLT's RandomSeedManager::setSeed does for
// its sampler: each RPC thread seeds its own generator with this value the first time it
// sub-samples. Threads that sub-sampled before the call keep their generator.
void setRandomSeed(uint32_t seed);

// Samples up to reqNum neighbors of each global id in `ids` (int64, CPU, 1-D) from the CSR registered under
// (samplerId, edgeType). Raises when nothing is registered there. Delegates to the overload below.
//
// Returns (neighbors, counts, edgeIds): int64 flat neighbor ids, int64 per-id counts and int64
// edge ids (std::nullopt, which TorchScript returns as None, when the registration has withEdge
// false; an empty tensor when it has withEdge true and the sample is empty). An id outside the partition's rows
// has no neighbors. A row with at most reqNum neighbors is copied in stored order, exactly as
// GLT does. A row with more is sampled with replacement, as GLT does: by edge weight
// (CPUWeightedSampler) when the registration has weights, otherwise uniformly (CPURandomSampler). The draws come
// from this thread's own generator, so they differ from GLT's.
std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>> lookupNeighbors(int64_t samplerId,
                                                                                       const std::string& edgeType,
                                                                                       const torch::Tensor& ids,
                                                                                       int64_t reqNum);

// The same lookup over a CSR the caller already holds, with no registry involved: for a C++ caller
// that has the CSR, or a C++ unit test. Checks `ids` as the overload above does. The caller keeps `csr`
// alive for the call.
std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>> lookupNeighbors(const RegisteredCsr& csr,
                                                                                       const torch::Tensor& ids,
                                                                                       int64_t reqNum);

} // namespace gigl
