# distributed: neighbor and feature fetches between machines

A sampling process needs the neighbors and feature rows of nodes that other machines hold. This folder fetches them over
the generic transport in [../networking](../networking/README.md), which explains frames, connections, threads, the
reply budget and the failure rule.

A *partition* is one machine's share of the graph and features. Each machine runs one `FetchServer`. Each sampling
process has its own `NeighborFetchClient` and `FeatureFetchClient`. A *fetch* is one `submit()` call on a client. A
*sub-request* is the ids of one edge type or feature type within a request frame.

## Files

| File                               | Contents                                                                            |
| ---------------------------------- | ----------------------------------------------------------------------------------- |
| `message_types.h`                  | Message type numbers 16 to 19                                                       |
| `neighbor_messages.{h,cpp}`        | `NeighborRequest`, `NeighborResponse`, neighbor schema fingerprint                  |
| `feature_messages.{h,cpp}`         | `FeatureRequest`, the feature reply (written and read in place), schema fingerprint |
| `neighbor_service.{h,cpp}`         | Server side of a neighbor fetch                                                     |
| `feature_service.{h,cpp}`          | Server side of a feature fetch                                                      |
| `served_feature_types.{h,cpp}`     | The feature stores of a partition, checked once                                     |
| `fetch_server.{h,cpp}`             | `FetchServer`: a `ServiceServer` hosting both services                              |
| `neighbor_fetch_client.{h,cpp}`    | Neighbor fetch: route, read local rows, ask peers, stitch                           |
| `neighbor_request_merger.{h,cpp}`  | Merges requests of several fetches to one peer into one frame                       |
| `neighbor_rows.{h,cpp}`            | Puts the rows from all partitions back in input order                               |
| `feature_fetch_client.{h,cpp}`     | Feature fetch: route, allocate outputs, gather local rows, ask peers                |
| `feature_request_splitter.{h,cpp}` | Cuts the ids for one peer into frames that fit the limit                            |
| `partition_routing.{h,cpp}`        | Which partition owns an id                                                          |
| `fetch_tracker.h`                  | Open fetches, finished fetches and the eventfd                                      |
| `submit_gate.h`                    | Tests only: holds `submit()` inside C++                                             |
| `python_neighbor_fetch.cpp`        | Python bindings (`gigl_core.neighbor_fetch`)                                        |

## Neighbor fetch

`submit()` runs on the caller's thread: it routes the ids of each edge type by owner and reads the rows of its own
partition. The IO thread asks the other owners. The *merge window* is how long a request may wait so that requests of
other fetches to the same peer can share its frame.

```mermaid
sequenceDiagram
    participant Caller as submit (calling thread)
    participant IO as client IO thread
    participant Server as peer FetchServer
    participant Pool as server lookup pool
    Caller->>Caller: route ids, read local rows
    Caller->>IO: post fetch A
    Note over IO: queue A's sub-requests for the peer, start the window
    Caller->>Caller: route ids, read local rows
    Caller->>IO: post fetch B
    Note over IO: add B's sub-requests to the same frame
    IO->>Server: NeighborRequest (A and B)
    Server->>Pool: build reply
    Pool->>Pool: lookupNeighbors per sub-request
    Pool->>Server: reply frame
    Server->>IO: NeighborResponse
    Note over IO: split by fetch, stitch rows into input order
    IO->>Caller: completion queued, eventfd signalled
```

A fetch with no remote ids completes inside `submit()`.

### Merge window rules

The window is `mergeWindowMicroseconds`.

- Unset (adaptive): 3.125 us times the number of fetches in flight, kept within 50 to 200 us. A request of the only
  fetch in flight is sent at once. A fetch is *in flight* while it waits for peers.
- 0: every request is sent at once, in its own frame.
- Above 0: that many microseconds.

A frame is sent before its window ends when its queued id bytes reach `mergeFlushBytes` (256 KiB). The sub-requests of
one fetch for one peer are never split: if they would push the queued frame over `maxFrameBytes`, the queued frame is
sent first. If they exceed the limit on their own, that call fails. `shutdown()` sends what is queued.

A merged frame succeeds or fails as a whole, so one `LookupFailed` fails every fetch in it.

Only the request bytes of a merged frame are bounded. Replies that would each fit can exceed `maxFrameBytes` together,
which fails every fetch of the frame. The default limit of 2 GiB leaves ample room.

## Feature fetch

A row is large, so the client does not decode a reply into an object. It allocates the output tensors in `submit()`,
then copies each row from the connection's read buffer to its place in them.

The ids for one peer are split into as many request frames as needed: every request and its reply fit in
`maxFrameBytes`, and a request has at most `kMaxFeatureSubRequestsPerFrame` (65536) sub-requests. A single row too wide
for a frame fails the fetch.

```mermaid
sequenceDiagram
    participant Caller as submit (calling thread)
    participant IO as client IO thread
    participant Server as peer FetchServer
    participant Pool as server feature pool
    Caller->>Caller: route ids, allocate outputs, gather local rows
    Caller->>Caller: split remote ids into frames
    Caller->>IO: post the frames of the fetch
    par frame 1
        IO->>Server: FeatureRequest 1
    and frame 2
        IO->>Server: FeatureRequest 2
    end
    Server->>Pool: build reply once the budget allows it
    Pool->>Pool: gather rows straight into the reply frame
    Pool->>Server: reply frame
    Server->>IO: FeatureResponse header and entry table
    Note over IO: check every entry against the request before placing any row
    loop chunks of at most 1 MiB
        Server->>IO: rows
        IO->>IO: copy rows into the output tensors
    end
    Note over IO: after the last frame of the fetch
    IO->>Caller: completion queued, eventfd signalled
```

A chunk is larger than 1 MiB (`receiveChunkBytes`) only when one row is. A row holds the requested stores in the order
node labels, raw, packed, with no padding between them.

## Routing

Each node or edge type has a *range partition book*: one upper bound per partition. The owner of an id is the first
bound greater than the id (`std::upper_bound`). The groups of a fetch are ordered own partition first, then
`(own + i) % numPartitions`, and ids keep their input order inside a group.

The lookup is a plain serial loop on purpose. `torch::searchsorted` starts torch's intra-op threads even for a few
hundred ids. A machine runs many sampling processes, and processes times torch threads oversubscribes its cores.

## Memory

| Memory                    | Owner and lifetime                                                                                             |
| ------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Ids passed to `submit()`  | Copied. The caller may reuse its tensor when `submit()` returns                                                |
| Neighbor output tensors   | Created when the last reply arrives, then owned by the completion                                              |
| Feature output tensors    | Created in `submit()`. The fetch keeps them alive until every frame's read has ended, even after it has failed |
| A failed completion       | Holds no rows                                                                                                  |
| Server graph and features | Referenced, not copied. They must not change while the server runs                                             |
| Server reply frames       | Held until written or dropped, then their budget is returned                                                   |

Every fetch that `submit()` accepts ends in exactly one completion, with rows or with an error message.

An *eventfd* is a Linux counter behind a file descriptor. The client writes it when it queues a completion, and it stays
readable until `takeCompletions()` takes the queue.

## Server

`FetchServer` has `ioThreads` (4) socket threads, `lookupThreads` (16) for neighbors and `featureThreads` (8) for
features. Separate pools keep a feature gather from delaying a neighbor lookup.

Only feature replies have a budget: `maxInFlightFeatureResponseBytes` (2 GiB). Neighbor replies are bounded by the
per-connection limits only. `writeStallTimeoutSeconds` (60) closes any connection that stops reading.

A lookup that throws, or a neighbor reply above `maxFrameBytes`, becomes an `Error` (`LookupFailed`) for that request. A
feature request whose reply would be above the limit is refused as a protocol error.

## Counters

Each `takeCounters()` returns the change since the previous call, except where marked as current.

| Where           | Counters                                                                                                                                   |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| Server          | `bytes_sent`, `bytes_received`, `protocol_errors`, `accept_errors`, `write_stall_closes`                                                   |
| Server, current | `open_connections`, `feature_budget_bytes_in_use`                                                                                          |
| Server budget   | `feature_budget_waits`                                                                                                                     |
| Neighbor lookup | `frames`, `sub_requests`, `ids`, `lookup_us`                                                                                               |
| Feature gather  | `feature_frames`, `feature_sub_requests`, `feature_rows`, `feature_gather_us`                                                              |
| Neighbor client | `tcp_frames_sent`, `tcp_sub_requests_sent`, `tcp_ids_sent`, `tcp_bytes_sent`, `tcp_bytes_received`, `tcp_merge_delay_us`                   |
| Feature client  | `tcp_feature_frames_sent`, `tcp_feature_sub_requests_sent`, `tcp_feature_ids_sent`, `tcp_feature_bytes_sent`, `tcp_feature_bytes_received` |

A completion also carries per-fetch times and sizes (`nbr_*` and `feat_*`).

## Environment variables

They are read by the Python side and defined, with their full rules, in
[gigl/distributed/constants.py](../../../gigl/distributed/constants.py). "Every node" means the value must be the same
in every process of the job.

| Variable                                         | Default  | Meaning                                                 | Every node |
| ------------------------------------------------ | -------- | ------------------------------------------------------- | ---------- |
| `GIGL_PPR_NEIGHBOR_TRANSPORT`                    | `rpc`    | `tcp` makes PPR samplers fetch neighbors with this code | yes        |
| `GIGL_FEATURE_TRANSPORT`                         | `rpc`    | `tcp` makes samplers fetch features with this code      | yes        |
| `GIGL_NATIVE_NEIGHBOR_LOOKUP`                    | `on`     | must be on for the `tcp` feature transport              | yes        |
| `GIGL_NATIVE_FETCH_MAX_FRAME_BYTES`              | 2 GiB    | payload limit of a frame                                | yes        |
| `GIGL_NATIVE_FETCH_REQUEST_TIMEOUT_SECONDS`      | 600      | deadline of a request to a peer                         | no         |
| `GIGL_NATIVE_FETCH_MERGE_WINDOW_US`              | adaptive | neighbor merge window                                   | no         |
| `GIGL_NATIVE_FEATURE_CONNECTIONS_PER_PEER`       | 1        | feature connections per peer per process, 1 to 8        | no         |
| `GIGL_NATIVE_SERVER_IO_THREADS`                  | 4        | server socket threads                                   | no         |
| `GIGL_NATIVE_SERVER_LOOKUP_THREADS`              | 16       | server neighbor threads                                 | no         |
| `GIGL_NATIVE_SERVER_FEATURE_THREADS`             | 8        | server feature threads                                  | no         |
| `GIGL_NATIVE_SERVER_FEATURE_BUDGET_BYTES`        | 2 GiB    | server feature reply budget                             | no         |
| `GIGL_NATIVE_SERVER_WRITE_STALL_TIMEOUT_SECONDS` | 60       | server write stall timeout                              | no         |

## How Python drives it

- In colocated mode (data and compute on the same machines), `build_dataset` starts one server per machine when either
  transport is `tcp` ([native_neighbor_server.py](../../../gigl/distributed/native_neighbor_server.py)). Its address
  travels with the dataset, and samplers gather the addresses of all partitions.
- Each sampling process builds its clients: the neighbor client in
  [native_fetch_ppr_sampler.py](../../../gigl/distributed/native_fetch_ppr_sampler.py), the feature client in
  [base_sampler.py](../../../gigl/distributed/base_sampler.py).
- The client's `completion_file_descriptor()` is registered in the sampler's asyncio loop with `loop.add_reader`. When
  it becomes readable, the loop calls `take_completions()` and resolves the future of each fetch
  ([native_neighbor_fetch.py](../../../gigl/distributed/utils/native_neighbor_fetch.py)).
- The C++ transport threads never take the GIL (Python's global interpreter lock) and never call Python. A failed fetch
  becomes a `RuntimeError` in the sampler, which reaches the loader and stops the job.
