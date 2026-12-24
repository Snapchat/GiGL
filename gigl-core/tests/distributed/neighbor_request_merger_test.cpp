#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "distributed/fetch_server.h"
#include "distributed/neighbor_request_merger.h"
#include "sampling/neighbor_lookup.h"
#include "transport_test_util.h"

namespace gigl::distributed {
namespace {

using networking::PeerError;
using networking::ServiceClient;
using Rows = std::vector<NeighborSubResponse>;

// The server holds partition 1 of 2: nodes 6..11 have neighbors there, nodes 0..5 have none.
constexpr int32_t kServerPartition = 1;
constexpr int64_t kRequestedNeighbors = 5;
constexpr int32_t kNoTimer = 2'000'000'000; // a window that no test waits for

// A request and a response of one sub-request of `idCount` ids without neighbors fit in unitBytes(idCount).
uint64_t unitBytes(size_t idCount) {
    return 24 + 8 * idCount;
}

struct MergerOptions {
    std::optional<int32_t> windowMicroseconds;
    uint64_t maxFrameBytes = networking::kDefaultMaxFrameBytes;
    double timeoutSeconds = 30;
};

class Harness {
public:
    explicit Harness(const MergerOptions& options)
        : server(test::makeTestServerConfig(kServerPartition, /*numPartitions=*/2)),
          client(clientConfig(server.port(), options)),
          merger(client,
                 {/*numPartitions=*/2,
                  /*withEdgeIds=*/true,
                  options.windowMicroseconds,
                  /*mergeFlushBytes=*/256ULL << 10,
                  options.maxFrameBytes}) {}

    ~Harness() {
        client.post([this] { merger.close(); });
        client.shutdown();
    }

    // Runs `asks` on the IO thread, then `check` there once the calls that `asks` spawned have queued their units, and
    // waits for it. A check in `asks` itself would come first where co_spawn defers its coroutine (Asio 1.18).
    template<typename Asks, typename Check>
    void onIoThread(Asks asks, Check check) {
        std::promise<void> done;
        client.post([&] {
            asks();
            client.post([&] {
                check();
                done.set_value();
            });
        });
        done.get_future().get();
    }

    // IO thread only.
    int64_t subRequestsSent() {
        return merger.takeCounters().subRequestsSent;
    }

    // IO thread only. One call of `ids` along edge type "a".
    std::future<Rows> ask(std::vector<int64_t> ids) {
        auto promise = std::make_shared<std::promise<Rows>>();
        std::vector<NeighborSubRequest> subRequests{{/*edgeTypeId=*/0, kRequestedNeighbors, std::move(ids)}};
        client.spawn(run(std::move(subRequests), promise));
        return promise->get_future();
    }

    FetchServer server;
    ServiceClient client;
    NeighborRequestMerger merger;

private:
    static networking::ServiceClientConfig clientConfig(uint16_t port, const MergerOptions& options) {
        networking::ServiceClientConfig config;
        config.name = "neighbor fetch";
        config.requestType = NeighborRequest::kMessageType;
        config.schemaFingerprint = schemaFingerprint({"a", "b"}, "out", /*numPartitions=*/2);
        config.numPartitions = 2;
        config.peers = {{"127.0.0.1", port, kServerPartition}};
        config.requestTimeoutSeconds = options.timeoutSeconds;
        config.maxFrameBytes = options.maxFrameBytes;
        return config;
    }

    asio::awaitable<void> run(std::vector<NeighborSubRequest> subRequests,
                              std::shared_ptr<std::promise<Rows>> promise) {
        try {
            NeighborRequestMerger::Result result;
            merger.ask(kServerPartition, std::move(subRequests), result);
            promise->set_value(co_await result.wait());
        } catch (...) {
            promise->set_exception(std::current_exception());
        }
    }
};

Rows get(std::future<Rows>& future) {
    if (future.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
        throw std::runtime_error("the call never ended");
    }
    return future.get();
}

// The rows of `ids` are those of a lookup on the server's own tensors.
void expectRows(std::future<Rows>& future, const std::vector<int64_t>& ids) {
    const Rows rows = get(future);
    ASSERT_EQ(rows.size(), 1U);
    const std::vector<ServedEdgeType> edgeTypes = test::makeTestPartition(kServerPartition, /*numPartitions=*/2);
    const auto csr = gigl::makeRegisteredCsr(edgeTypes[0].indptr,
                                             edgeTypes[0].indices,
                                             edgeTypes[0].edgeIds,
                                             /*edgeWeights=*/std::nullopt,
                                             /*compressedIdOffset=*/0,
                                             /*withEdge=*/true);
    const auto [neighbors, counts, edgeIds] =
        gigl::lookupNeighbors(csr, torch::tensor(ids, torch::kLong), kRequestedNeighbors);
    const auto toVector = [](const torch::Tensor& tensor) {
        return std::vector<int64_t>(tensor.data_ptr<int64_t>(), tensor.data_ptr<int64_t>() + tensor.numel());
    };
    EXPECT_EQ(rows[0].neighbors, toVector(neighbors));
    EXPECT_EQ(rows[0].counts, toVector(counts));
    EXPECT_EQ(rows[0].edgeIds, toVector(*edgeIds));
}

TEST(NeighborRequestMerger, UnitsShareOneFrameAndEachCallerGetsItsOwnRows) {
    Harness harness({/*windowMicroseconds=*/kNoTimer});
    const std::vector<std::vector<int64_t>> ids{{6, 7}, {1, 8, 8}, {11}};
    std::vector<std::future<Rows>> futures;
    harness.onIoThread(
        [&] {
            for (const std::vector<int64_t>& unit : ids) {
                futures.push_back(harness.ask(unit));
            }
        },
        [&] {
            EXPECT_EQ(harness.subRequestsSent(), 0);
            harness.merger.flushAll();
            const NeighborRequestMergerCounters counters = harness.merger.takeCounters();
            EXPECT_EQ(counters.subRequestsSent, 3);
            EXPECT_EQ(counters.idsSent, 6);
        });
    for (size_t index = 0; index < ids.size(); ++index) {
        expectRows(futures[index], ids[index]);
    }
    EXPECT_EQ(harness.client.takeCounters().framesSent, 1);
}

TEST(NeighborRequestMerger, AZeroWindowAndALoneFetchSendAtOnce) {
    for (const std::optional<int32_t> window : {std::optional<int32_t>(0), std::optional<int32_t>()}) {
        Harness harness({window});
        std::future<Rows> first;
        std::future<Rows> second;
        harness.onIoThread(
            [&] {
                harness.merger.fetchStarted();
                first = harness.ask({6});
            },
            [&] { EXPECT_EQ(harness.subRequestsSent(), 1); });
        harness.onIoThread([&] { second = harness.ask({7}); }, [&] { EXPECT_EQ(harness.subRequestsSent(), 1); });
        expectRows(first, {6});
        expectRows(second, {7});
        EXPECT_EQ(harness.client.takeCounters().framesSent, 2);
    }
}

TEST(NeighborRequestMerger, TheWindowSendsWhatIsHeld) {
    for (const std::optional<int32_t> window : {std::optional<int32_t>(20'000), std::optional<int32_t>()}) {
        Harness harness({window});
        std::future<Rows> first;
        std::future<Rows> second;
        harness.onIoThread(
            [&] {
                harness.merger.fetchStarted();
                harness.merger.fetchStarted();
                first = harness.ask({6});
                second = harness.ask({9});
            },
            [&] { EXPECT_EQ(harness.subRequestsSent(), 0); });
        expectRows(first, {6});
        expectRows(second, {9});
        EXPECT_EQ(harness.client.takeCounters().framesSent, 1);
        EXPECT_GT(harness.merger.takeCounters().mergeDelayMicroseconds, 0);
    }
}

TEST(NeighborRequestMerger, QueuedIdsOf256KibibytesGoOutWithoutTheWindow) {
    Harness harness({/*windowMicroseconds=*/kNoTimer});
    const std::vector<int64_t> almost((256 << 10) / 8 - 1, 6);
    std::future<Rows> first;
    std::future<Rows> second;
    harness.onIoThread([&] { first = harness.ask(almost); }, [&] { EXPECT_EQ(harness.subRequestsSent(), 0); });
    harness.onIoThread([&] { second = harness.ask({7}); }, [&] { EXPECT_EQ(harness.subRequestsSent(), 2); });
    expectRows(first, almost);
    expectRows(second, {7});
}

TEST(NeighborRequestMerger, AUnitThatWouldExceedTheFrameLimitSendsTheHeldFrameFirst) {
    // Two units of two ids do not fit in one frame. Ids without neighbors keep the replies under the limit.
    Harness harness({/*windowMicroseconds=*/kNoTimer, /*maxFrameBytes=*/unitBytes(2) + 8});
    std::future<Rows> first;
    std::future<Rows> second;
    harness.onIoThread(
        [&] {
            first = harness.ask({0, 1});
            second = harness.ask({2, 3});
        },
        [&] {
            EXPECT_EQ(harness.subRequestsSent(), 1);
            harness.merger.flushAll();
        });
    expectRows(first, {0, 1});
    expectRows(second, {2, 3});
    EXPECT_EQ(harness.client.takeCounters().framesSent, 2);
}

TEST(NeighborRequestMerger, AUnitOverTheFrameLimitFailsAloneAndThePeerStaysUsable) {
    Harness harness({/*windowMicroseconds=*/kNoTimer, /*maxFrameBytes=*/unitBytes(4)});
    std::future<Rows> small;
    std::future<Rows> large;
    harness.onIoThread(
        [&] {
            small = harness.ask({0});
            large = harness.ask(std::vector<int64_t>(100, 0));
        },
        [&] { harness.merger.flushAll(); });
    try {
        get(large);
        FAIL() << "the unit over the limit did not fail";
    } catch (const PeerError& error) {
        EXPECT_NE(std::string(error.what()).find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos)
            << error.what();
    }
    expectRows(small, {0});
}

TEST(NeighborRequestMerger, AFailedFrameFailsEveryCallerInIt) {
    Harness harness({/*windowMicroseconds=*/kNoTimer});
    harness.server.stop();
    std::future<Rows> first;
    std::future<Rows> second;
    harness.onIoThread(
        [&] {
            first = harness.ask({6});
            second = harness.ask({7});
        },
        [&] { harness.merger.flushAll(); });
    EXPECT_THROW(get(first), PeerError);
    EXPECT_THROW(get(second), PeerError);
}

TEST(NeighborRequestMerger, CloseSendsWhatIsHeldAndHoldsNothingAfter) {
    Harness harness({/*windowMicroseconds=*/kNoTimer});
    std::future<Rows> held;
    std::future<Rows> later;
    harness.onIoThread([&] { held = harness.ask({6}); },
                       [&] {
                           harness.merger.close();
                           EXPECT_EQ(harness.subRequestsSent(), 1);
                       });
    harness.onIoThread([&] { later = harness.ask({7}); }, [&] { EXPECT_EQ(harness.subRequestsSent(), 1); });
    expectRows(held, {6});
    expectRows(later, {7});
}

} // namespace
} // namespace gigl::distributed
