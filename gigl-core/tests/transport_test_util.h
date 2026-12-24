// Helpers shared by the neighbor and feature fetch server and client tests: a blocking raw test socket, servers that
// misbehave on purpose, a small partitioned test graph and small partitioned feature stores. Header-only; include it
// from one translation unit per test binary.

#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <torch/torch.h>

#include <asio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "networking/neighbor_fetch_server.h"
#include "networking/partition_routing.h"
#include "networking/served_feature_types.h"
#include "networking/wire_format.h"
#include "sampling/neighbor_lookup.h"

namespace gigl::networking::test {

// A blocking client socket. Every read has a timeout; a timeout throws, which fails the test.
class TestSocket {
public:
    // receiveBufferBytes > 0 sets SO_RCVBUF before connecting, so a test that never reads can rely on the kernel
    // holding only a few hundred KiB of what the peer writes.
    TestSocket(const std::string& host, uint16_t port, int receiveBufferBytes = 0) {
        _fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (_fd < 0) {
            throw std::runtime_error("TestSocket: socket() failed");
        }
        if (receiveBufferBytes > 0) {
            ::setsockopt(_fd, SOL_SOCKET, SO_RCVBUF, &receiveBufferBytes, sizeof(receiveBufferBytes));
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
            ::close(_fd);
            throw std::runtime_error("TestSocket: bad host " + host);
        }
        if (::connect(_fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
            const int connectError = errno;
            ::close(_fd);
            throw std::runtime_error(std::string("TestSocket: connect failed: ") + std::strerror(connectError));
        }
        const int enable = 1;
        ::setsockopt(_fd, IPPROTO_TCP, TCP_NODELAY, &enable, sizeof(enable));
    }

    ~TestSocket() {
        if (_fd >= 0) {
            ::close(_fd);
        }
    }

    TestSocket(const TestSocket&) = delete;
    TestSocket& operator=(const TestSocket&) = delete;

    void sendBytes(const std::vector<uint8_t>& bytes) {
        size_t sent = 0;
        while (sent < bytes.size()) {
            const ssize_t written = ::send(_fd, bytes.data() + sent, bytes.size() - sent, MSG_NOSIGNAL);
            if (written < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(std::string("TestSocket: send failed: ") + std::strerror(errno));
            }
            sent += static_cast<size_t>(written);
        }
    }

    // Returns {header, payload}; std::nullopt on EOF. Throws on a timeout or on bytes that are not a frame.
    std::optional<std::pair<FrameHeader, std::vector<uint8_t>>> readFrame(std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::vector<uint8_t> headerBytes(kFrameHeaderBytes);
        if (!readExactly(deadline, headerBytes.data(), headerBytes.size())) {
            return std::nullopt;
        }
        FrameHeader header{};
        const DecodeResult headerResult =
            decodeFrameHeader(headerBytes.data(), headerBytes.size(), /*maxFrameBytes=*/1ULL << 30, header);
        if (headerResult.status != DecodeStatus::Ok) {
            throw std::runtime_error("TestSocket: the server sent a bad frame header: " + headerResult.errorMessage);
        }
        std::vector<uint8_t> payload(header.payloadBytes);
        if (!readExactly(deadline, payload.data(), payload.size())) {
            return std::nullopt;
        }
        return std::make_pair(header, std::move(payload));
    }

    // Reads between 1 and `capacity` bytes. nullopt on timeout, 0 on EOF.
    std::optional<ssize_t> readSome(std::chrono::milliseconds timeout, uint8_t* buffer, size_t capacity) {
        return receiveSome(std::chrono::steady_clock::now() + timeout, buffer, capacity);
    }

    // The bytes the kernel has received and the test has not read yet.
    int availableBytes() const {
        int available = 0;
        ::ioctl(_fd, FIONREAD, &available);
        return available;
    }

    // True when EOF arrives within the timeout. Bytes that arrive first are discarded.
    bool isClosedByPeer(std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::vector<uint8_t> discard(4096);
        while (true) {
            const std::optional<ssize_t> received = receiveSome(deadline, discard.data(), discard.size());
            if (!received.has_value()) {
                return false;
            }
            if (*received == 0) {
                return true;
            }
        }
    }

private:
    // nullopt on timeout, 0 on EOF (including a connection reset), else the byte count.
    std::optional<ssize_t> receiveSome(std::chrono::steady_clock::time_point deadline,
                                       uint8_t* buffer,
                                       size_t capacity) {
        while (true) {
            const auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            if (remaining.count() <= 0) {
                return std::nullopt;
            }
            pollfd pollDescriptor{/*fd=*/_fd, /*events=*/POLLIN, /*revents=*/0};
            const int ready = ::poll(&pollDescriptor, /*nfds=*/1, static_cast<int>(remaining.count()));
            if (ready < 0 && errno == EINTR) {
                continue;
            }
            if (ready == 0) {
                return std::nullopt;
            }
            const ssize_t received = ::recv(_fd, buffer, capacity, 0);
            if (received < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == ECONNRESET) {
                    return 0;
                }
                throw std::runtime_error(std::string("TestSocket: recv failed: ") + std::strerror(errno));
            }
            return received;
        }
    }

    // false on EOF before byteCount bytes arrived; throws on a timeout.
    bool readExactly(std::chrono::steady_clock::time_point deadline, uint8_t* buffer, size_t byteCount) {
        size_t received = 0;
        while (received < byteCount) {
            const std::optional<ssize_t> chunk = receiveSome(deadline, buffer + received, byteCount - received);
            if (!chunk.has_value()) {
                throw std::runtime_error("TestSocket: timed out waiting for bytes");
            }
            if (*chunk == 0) {
                return false;
            }
            received += static_cast<size_t>(*chunk);
        }
        return true;
    }

    int _fd = -1;
};

struct TestCsr {
    std::string key;
    torch::Tensor indptr;
    torch::Tensor indices;
    torch::Tensor edgeIds;
    int64_t compressedIdOffset;
};

inline constexpr int64_t kTestNodeCount = 12;

// The contiguous ids [begin, end).
struct TestIdRange {
    int64_t begin;
    int64_t end;
};

// The ids that partition p of an n-partition fixture of idCount ids owns: [p * ceil(idCount / n),
// min(idCount, (p + 1) * ceil(idCount / n))).
inline TestIdRange testIdRange(int64_t idCount, int32_t partitionIndex, int32_t numPartitions) {
    const int64_t idsPerPartition = (idCount + numPartitions - 1) / numPartitions;
    return TestIdRange{std::min(idCount, partitionIndex * idsPerPartition),
                       std::min(idCount, (partitionIndex + 1) * idsPerPartition)};
}

// Partition p of an n-partition graph. Edge type "a": node i -> (i+1)%N, (i+3)%N, edge ids 2i and 2i+1. Edge type "b":
// node i -> (i+2)%N, edge id i. N = 12 nodes, partition p owns testIdRange(N, p, n) and holds the rows of its own nodes
// only, indexed by global id (compressedIdOffset 0; rows of other nodes are empty). The edge id of an edge is its
// position in the global COO (sorted by source node).
inline std::vector<TestCsr> makeTestPartition(int32_t partitionIndex, int32_t numPartitions) {
    struct EdgeTypeShape {
        const char* key;
        std::vector<int64_t> offsets;
    };
    const std::vector<EdgeTypeShape> shapes{{/*key=*/"a", /*offsets=*/{1, 3}}, {/*key=*/"b", /*offsets=*/{2}}};
    const TestIdRange owned = testIdRange(kTestNodeCount, partitionIndex, numPartitions);
    std::vector<TestCsr> csrs;
    for (const EdgeTypeShape& shape : shapes) {
        const int64_t degree = static_cast<int64_t>(shape.offsets.size());
        std::vector<int64_t> indptr{0};
        std::vector<int64_t> indices;
        std::vector<int64_t> edgeIds;
        for (int64_t node = 0; node < kTestNodeCount; ++node) {
            if (node >= owned.begin && node < owned.end) {
                for (int64_t position = 0; position < degree; ++position) {
                    indices.push_back((node + shape.offsets[position]) % kTestNodeCount);
                    edgeIds.push_back(node * degree + position);
                }
            }
            indptr.push_back(static_cast<int64_t>(indices.size()));
        }
        csrs.push_back(TestCsr{shape.key,
                               torch::tensor(indptr, torch::kLong),
                               torch::tensor(indices, torch::kLong),
                               torch::tensor(edgeIds, torch::kLong),
                               /*compressedIdOffset=*/0});
    }
    return csrs;
}

// The whole 12-node graph as one partition: the reference for lookupNeighbors comparisons.
inline std::vector<TestCsr> makeWholeTestGraph() {
    return makeTestPartition(/*partitionIndex=*/0, /*numPartitions=*/1);
}

// The same partition with rank-local rows: row r is the node partitionIndex's range begin + r (compressedIdOffset),
// and only the owned nodes have rows.
inline std::vector<TestCsr> makeRankLocalTestPartition(int32_t partitionIndex, int32_t numPartitions) {
    const TestIdRange owned = testIdRange(kTestNodeCount, partitionIndex, numPartitions);
    std::vector<TestCsr> csrs = makeTestPartition(partitionIndex, numPartitions);
    for (TestCsr& csr : csrs) {
        // The rows before the range are empty, so the slice starts at 0.
        csr.indptr = csr.indptr.slice(/*dim=*/0, owned.begin, owned.end + 1).clone();
        csr.compressedIdOffset = owned.begin;
    }
    return csrs;
}

inline std::vector<ServedEdgeType> toServedEdgeTypes(const std::vector<TestCsr>& csrs) {
    std::vector<ServedEdgeType> served;
    for (const TestCsr& csr : csrs) {
        served.push_back(ServedEdgeType{csr.key, csr.indptr, csr.indices, csr.edgeIds, csr.compressedIdOffset});
    }
    return served;
}

inline constexpr int64_t kTestFeatureNodeCount = kTestNodeCount;
inline constexpr int64_t kTestFeatureEdgeCount = 20;

namespace test_feature_detail {

// A [ids.end - ids.begin, columns] tensor whose element (row, column) is valueOf(ids.begin + row, column).
template<typename ValueOf>
torch::Tensor fillRows(TestIdRange ids, int64_t columns, torch::ScalarType dtype, ValueOf valueOf) {
    std::vector<double> values;
    for (int64_t id = ids.begin; id < ids.end; ++id) {
        for (int64_t column = 0; column < columns; ++column) {
            values.push_back(valueOf(id, column));
        }
    }
    return torch::tensor(values, torch::kDouble).reshape({ids.end - ids.begin, columns}).to(dtype).contiguous();
}

} // namespace test_feature_detail

// Partition p of an n-partition feature fixture. Node ids 0..11 and edge ids 0..19, each owned by range: partition p
// owns testIdRange(count, p, n), and every store's idOffset is the range's begin.
//   "edge/e":            raw float16 [owned, 2] = {e, -e}.
//   "node/n":            labels int64 [owned, 2] = {i, i + 100}; raw float32 [owned, 3] = {i + 0.5, i + 0.25, -i};
//                        packed uint8 [owned, 5] = {(7i + c) % 256}.
//   "node/packed_only":  packed uint8 [owned, 3] = {(3i + c) % 256}.
// Keys sorted: "edge/e", "node/n", "node/packed_only".
inline std::vector<ServedFeatureType> makeTestFeaturePartition(int32_t partitionIndex, int32_t numPartitions) {
    using test_feature_detail::fillRows;
    const TestIdRange ownedNodes = testIdRange(kTestFeatureNodeCount, partitionIndex, numPartitions);
    const TestIdRange ownedEdges = testIdRange(kTestFeatureEdgeCount, partitionIndex, numPartitions);

    ServedFeatureType edgeType;
    edgeType.key = "edge/e";
    edgeType.raw = FeatureStoreColumns{fillRows(ownedEdges,
                                                /*columns=*/2,
                                                torch::kFloat16,
                                                [](int64_t id, int64_t column) { return column == 0 ? id : -id; }),
                                       ownedEdges.begin};

    ServedFeatureType nodeType;
    nodeType.key = "node/n";
    nodeType.nodeLabels = FeatureStoreColumns{
        fillRows(
            ownedNodes, /*columns=*/2, torch::kInt64, [](int64_t id, int64_t column) { return id + 100 * column; }),
        ownedNodes.begin};
    nodeType.raw =
        FeatureStoreColumns{fillRows(ownedNodes,
                                     /*columns=*/3,
                                     torch::kFloat32,
                                     [](int64_t id, int64_t column) {
                                         const double offsets[] = {0.5, 0.25, 0.0};
                                         return column == 2 ? -static_cast<double>(id) : id + offsets[column];
                                     }),
                            ownedNodes.begin};
    nodeType.packed = FeatureStoreColumns{fillRows(ownedNodes,
                                                   /*columns=*/5,
                                                   torch::kUInt8,
                                                   [](int64_t id, int64_t column) { return (7 * id + column) % 256; }),
                                          ownedNodes.begin};

    ServedFeatureType packedOnlyType;
    packedOnlyType.key = "node/packed_only";
    packedOnlyType.packed =
        FeatureStoreColumns{fillRows(ownedNodes,
                                     /*columns=*/3,
                                     torch::kUInt8,
                                     [](int64_t id, int64_t column) { return (3 * id + column) % 256; }),
                            ownedNodes.begin};

    return {std::move(edgeType), std::move(nodeType), std::move(packedOnlyType)};
}

// The whole feature fixture as one partition: the reference for gathered rows.
inline std::vector<ServedFeatureType> makeWholeTestFeatureTypes() {
    return makeTestFeaturePartition(/*partitionIndex=*/0, /*numPartitions=*/1);
}

// One type "node/big" of rowsPerPartition x rawColumns float32 per partition. Partition p owns the ids
// [p * rowsPerPartition, (p + 1) * rowsPerPartition), and the values of id i are i + 0.001 * column.
inline std::vector<ServedFeatureType> makeLargeTestFeaturePartition(int32_t partitionIndex,
                                                                    int32_t numPartitions,
                                                                    int64_t rowsPerPartition,
                                                                    int64_t rawColumns) {
    const TestIdRange owned = testIdRange(rowsPerPartition * numPartitions, partitionIndex, numPartitions);
    ServedFeatureType type;
    type.key = "node/big";
    type.raw = FeatureStoreColumns{test_feature_detail::fillRows(owned,
                                                                 rawColumns,
                                                                 torch::kFloat32,
                                                                 [](int64_t id, int64_t column) {
                                                                     return id + 0.001 * static_cast<double>(column);
                                                                 }),
                                   owned.begin};
    return {std::move(type)};
}

inline uint64_t testFeatureFingerprint(const std::vector<ServedFeatureType>& types, int32_t numPartitions) {
    return featureSchemaFingerprint(schemasOf(validateFeatureTypes(types)), numPartitions);
}

} // namespace gigl::networking::test
