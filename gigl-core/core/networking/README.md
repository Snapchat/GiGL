# networking: the generic TCP transport

This folder moves request and reply messages between machines over TCP. A *client* asks, a *server* answers. It knows
nothing about graphs: what is asked and how it is answered belongs to a *service*, such as the two in
[../distributed](../distributed/README.md). It is written with C++20 and [Asio](https://think-async.com/Asio/), a
library for asynchronous sockets and timers. *Asynchronous* means that a read or write is started and returns at once,
and a function given to it runs when it has finished.

**Layering rule.** `networking/` includes neither torch nor any task code. `distributed/` may use `networking/`,
`sampling/` and `features/`, and those three include neither `distributed/` nor each other.
[tests/networking/layering_test.cpp](../../tests/networking/layering_test.cpp) reads every `#include` line under `core/`
and fails on a breach.

## Parts

```mermaid
flowchart TB
    task["Task code (distributed/)<br/>messages, services, fetch clients"]
    client["ServiceClient<br/>typed calls to other machines"]
    server["ServiceServer<br/>hosts services"]
    service["Service (interface)<br/>decodes a request, builds the reply"]
    connection["Connection<br/>one TCP connection: reads frames, queues writes"]
    budget["ReplyBudget<br/>bounds reply memory"]
    result["AsyncResult<br/>a value one coroutine waits for"]
    threads["IoThreads<br/>threads that run Asio"]
    format["wire_format, payload_codec, SendBuffer<br/>frame layout, encoding, outgoing bytes"]

    task --> client
    task --> server
    task -- implements --> service
    server --> service
    server --> budget
    server --> connection
    client --> connection
    client --> result
    server --> threads
    client --> threads
    connection --> format
    task --> format
```

`transport_util` holds small helpers: error texts, socket options, and destruction that is safe after a fork.
`wire_format.h` and `payload_codec.h` include only the standard library.

## Frames

A *frame* is one message on the wire: a 32-byte header, then a *payload* whose layout is fixed by the header's message
type. All integers are little-endian.

| Offset | Type     | Field             | Meaning                                                                          |
| ------ | -------- | ----------------- | -------------------------------------------------------------------------------- |
| 0      | `uint32` | `magic`           | `kFrameMagic` ("GGS1"): rejects a peer that speaks another protocol or lost sync |
| 4      | `uint16` | `protocolVersion` | `kProtocolVersion` (1)                                                           |
| 6      | `uint16` | `messageType`     | 1 to 4 are control messages; services use values from `kFirstServiceMessageType` |
| 8      | `uint32` | `flags`           | meaning fixed by the message type                                                |
| 12     | `uint32` | `entryCount`      | meaning fixed by the message type                                                |
| 16     | `uint64` | `requestId`       | chosen by the sender; pairs a reply or `Error` with its request                  |
| 24     | `uint64` | `payloadBytes`    | bytes after the header; a multiple of 8, at most `maxFrameBytes` (default 2 GiB) |

| Control message (value) | Payload                                                                                  |
| ----------------------- | ---------------------------------------------------------------------------------------- |
| `Handshake` (1)         | schema fingerprint, request type, the client's partition index and process id (24 bytes) |
| `HandshakeAck` (2)      | the server's partition index and `maxFrameBytes` (16 bytes)                              |
| `Error` (3)             | error code, text length, text, zero padding                                              |
| `Goodbye` (4)           | nothing                                                                                  |

A *schema fingerprint* is a 64-bit hash of everything both sides must agree on, such as edge type names. A *partition*
is one machine's share of the data.

Received bytes are untrusted. A decoder checks every length with overflow-checked arithmetic before it reads or
allocates, rejects non-zero reserved fields and padding, and throws `ProtocolError`.

## Life of a connection

A connection carries requests of one service. The client opens it at the first call to that server.

```mermaid
sequenceDiagram
    participant Client as ServiceClient
    participant Server as ServiceServer
    Client->>Server: TCP connect
    Client->>Server: Handshake (request type, schema fingerprint)
    alt the server hosts the type and the fingerprints match
        Server->>Client: HandshakeAck (partition index, maxFrameBytes)
        Note over Client: checks the partition it dialed and that the server's limit is not below its own
    else refused
        Server->>Client: Error (Protocol or SchemaMismatch), then close
    end
    loop requests, several may be open at once
        Client->>Server: request (requestId)
        alt answered
            Server->>Client: reply (same requestId)
        else the server cannot answer this one
            Server->>Client: Error (LookupFailed, same requestId)
        end
    end
    alt client shuts down
        Client->>Server: Goodbye
    else server stops
        Server->>Client: queued replies, then Goodbye, then close
    end
```

Replies may come back in any order. The first frame of a connection must be a `Handshake` of at most
`kMaxFirstFramePayloadBytes` (4096) bytes, so an unknown peer cannot make the server allocate. A frame that breaks the
protocol is answered with `Error` (`Protocol`) and the connection is closed.

## Threads

A *strand* is an Asio queue that runs its handlers one at a time, whichever thread picks them up. State touched only
from one strand needs no lock.

**Server.**

- `ioThreads` threads (default 4) accept connections, read and write frames, and call `Service::prepare`, which decodes
  and checks a request.
- Each connection has its own strand.
- Each service has its own thread pool, which builds replies. A slow service does not delay another one. The finished
  frame is posted back to the connection's strand.

**Client.**

- One IO thread per `ServiceClient` does all socket work, timers and coroutines.
- Any thread may construct it, `post()` work to it and shut it down. `spawn()` and `call()` belong to the IO thread.

An exception that escapes an IO thread is a bug: it is printed and the process aborts.

## Backpressure and the reply budget

*Backpressure* means that a busy receiver stops reading, so TCP slows the sender. The server stops reading a connection
while it has `kMaxFramesInService` (64) requests in service or `kMaxQueuedReplyBytes` (256 MiB) of unwritten replies.

A *budget* is a limit on the total reply bytes a service has at once, across all connections. `ReplyBudget` holds it. A
service states the size of each reply in `PreparedReply::budgetBytes`. The reply is built only when that much is free,
and the bytes are returned when the frame has been written or dropped. Requests are granted in arrival order. A reply
larger than the whole budget runs alone. Waiting blocks no thread. A service without a budget (`maxReplyBytesInFlight`
empty) has only the per-connection limits.

A connection whose write makes no progress for `writeStallTimeout` (default 60 s) is closed, which also returns the
budget its queued replies hold. A slow reader that keeps reading is not affected.

`stop()` waits `kGracefulStopWait` (1.5 s) for queued replies to be written, then closes what is left. Replies being
built finish first.

## The failure rule

**A protocol error, a lost connection, a refused handshake or a passed deadline fails that peer for good.** A *peer* is
one other server. All its connections close, every open call to it throws `PeerError`, and every later call to it throws
at once with the first cause.

For a job this means: the fetch fails, the sampler reports the error to the loader, and the job stops. There is no
reconnect and no self-healing. A restarted server is not picked up by clients that have already failed it. In return, no
late or duplicate reply can ever arrive, so nothing has to detect one.

Two failures are limited to their own call:

- an `Error` with `LookupFailed`: the server understood the request and could not answer it;
- a request frame larger than `maxFrameBytes`, which is never sent.

The deadline (`requestTimeoutSeconds`) starts with the call, includes connecting, and is checked every 10 ms. It ends
the call, but it cannot cancel a DNS lookup that is in progress: `shutdown()` waits until the resolver returns.

## Coroutines

A *coroutine* is a function that can pause at `co_await` and continue later, without holding a thread. The connection
and the server take one step per frame and use plain callbacks. Coroutines are used where one operation waits several
times in a row and should read as straight code: a client call (send, wait for the reply header, read the payload) and a
*staged read*, which reads one large payload in pieces (`Connection`'s `receive()`).

Three rules:

1. Parameters are taken by value. A reference or pointer (including `this`) may only point at something that outlives
   the coroutine, such as the client: `shutdown()` waits for all of its coroutines.
2. No coroutine is detached. `ServiceClient::spawn` runs it and aborts the process if an exception escapes, so a task
   catches its own errors.
3. Every wait ends. A closed connection or a failed peer ends it with an error. The one wait that cannot be cut short is
   a DNS lookup in progress, which `shutdown()` sits out.

Also, do not `co_await` in a `catch` block (C++ forbids it), and keep lambdas out of `co_await` expressions (a GCC 11
bug destroys their captures twice).

## Fork

A forked child process has a copy of the memory but none of the threads.

- Destroying a client or server in the child leaks the object instead of joining threads that do not exist.
- `ServiceClient::post`, `shutdown`, `takeCounters` and `ServiceServer::takeCounters` throw in the child. They check the
  process (`requireCreatorProcess`) before they lock a mutex that the child may have inherited locked.
  `ServiceServer::stop` does nothing there.
- Sockets are close-on-exec. A close first calls `shutdown(2)`, so a child's copy of a descriptor does not keep the
  connection open.

## Adding a service

Write the messages, one `Service` and a fetch function. A request type has `kMessageType`, `encode(requestId)` and
`check(response)`; a response type has `kMessageType` and `decode(header, payload)`. The server needs the reverse pair.
Message type numbers are shared by all services of a server. This service adds up numbers:

```cpp
#include <asio.hpp>

#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "networking/payload_codec.h"
#include "networking/service_client.h"
#include "networking/service_server.h"

namespace net = gigl::networking;

constexpr net::MessageType kSumRequestType{20};
constexpr net::MessageType kSumResponseType{21};
constexpr uint64_t kSumFingerprint = 1; // real services hash their schema with net::Fnv1a64Hasher

struct SumResponse {
    static constexpr net::MessageType kMessageType = kSumResponseType;
    int64_t sum;

    std::vector<uint8_t> encode(uint64_t requestId) const {
        net::FrameWriter writer(kMessageType, /*flags=*/0, /*entryCount=*/0, requestId, sizeof(sum));
        writer.put(sum);
        return writer.release();
    }
    static SumResponse decode(const net::FrameHeader& header, net::PayloadView payload) {
        net::requireHeader(header, kMessageType, /*allowedFlags=*/0, /*hasEntries=*/false, payload.size());
        net::PayloadReader reader(payload);
        const SumResponse response{reader.takeStruct<int64_t>()};
        reader.requireEnd();
        return response;
    }
};

struct SumRequest {
    static constexpr net::MessageType kMessageType = kSumRequestType;
    std::vector<int64_t> values;

    std::vector<uint8_t> encode(uint64_t requestId) const {
        net::FrameWriter writer(
            kMessageType, /*flags=*/0, values.size(), requestId, values.size() * sizeof(int64_t));
        writer.putInt64s(values);
        return writer.release();
    }
    static SumRequest decode(const net::FrameHeader& header, net::PayloadView payload) {
        net::requireHeader(header, kMessageType, /*allowedFlags=*/0, /*hasEntries=*/true, payload.size());
        net::PayloadReader reader(payload);
        SumRequest request{reader.takeInt64s(header.entryCount)};
        reader.requireEnd();
        return request;
    }
    void check(const SumResponse& /*response*/) const {} // throw net::ProtocolError if it does not answer this
};

class SumService : public net::Service {
public:
    std::string_view name() const override {
        return "sum";
    }
    net::MessageType requestType() const override {
        return kSumRequestType;
    }
    uint64_t schemaFingerprint() const override {
        return kSumFingerprint;
    }
    // On an IO thread: decode only. `build` runs on the service's pool.
    net::PreparedReply prepare(const net::FrameHeader& header, net::PayloadView payload) override {
        SumRequest request = SumRequest::decode(header, payload);
        return {/*budgetBytes=*/0, [request = std::move(request), requestId = header.requestId] {
                    const int64_t sum = std::accumulate(request.values.begin(), request.values.end(), int64_t{0});
                    return net::SendBuffer(SumResponse{sum}.encode(requestId));
                }};
    }
    std::map<std::string, int64_t> takeCounters() override {
        return {};
    }
};

std::unique_ptr<net::ServiceServer> startSumServer() {
    std::vector<net::HostedService> services;
    services.push_back({std::make_unique<SumService>(), /*threads=*/2, /*maxReplyBytesInFlight=*/std::nullopt});
    net::ServiceServerConfig config;
    config.name = "SumServer";
    return std::make_unique<net::ServiceServer>(config, std::move(services));
}

// The client's config names kSumRequestType, kSumFingerprint and one peer per other partition.
asio::awaitable<void> askSum(net::ServiceClient& client,
                             int32_t partitionIndex,
                             SumRequest request,
                             std::shared_ptr<std::promise<int64_t>> result) {
    try {
        const SumResponse response =
            co_await client.call<SumRequest, SumResponse>(partitionIndex, std::move(request));
        result->set_value(response.sum);
    } catch (const std::exception&) {
        result->set_exception(std::current_exception());
    }
}

// The fetch function. Any thread.
std::future<int64_t> fetchSum(net::ServiceClient& client, int32_t partitionIndex, std::vector<int64_t> values) {
    auto result = std::make_shared<std::promise<int64_t>>();
    client.post([&client, partitionIndex, request = SumRequest{std::move(values)}, result]() mutable {
        client.spawn(askSum(client, partitionIndex, std::move(request), result));
    });
    return result->get_future();
}
```
