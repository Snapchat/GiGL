# Transport wire format

The binary format of the TCP protocol that fetches neighbors and features. [wire_format.h](wire_format.h) declares it
and `wire_format.cpp` encodes and decodes it. A *client* asks; a *server* answers.

Both use only the standard library, so a program that does not link torch or Asio can use them.

## Terms

| Term         | Meaning                                                                                                                   |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- |
| frame        | One message on the wire: a 32-byte header, then a payload whose layout the header's message type fixes.                   |
| payload      | The bytes after the header. `payloadBytes` in the header counts them. It is a multiple of 8.                              |
| fetch        | One client `submit()` call: the ids of one batch.                                                                         |
| sub-request  | The part of a fetch that one server answers for one edge type or feature type, as an id list.                             |
| sub-response | The answer to one sub-request, matched to it by `subRequestId`.                                                           |
| entry        | The fixed-size record that describes one sub-request or sub-response: its id, type, status and the lengths of its arrays. |
| entry table  | The entries of a frame, at the start of the payload. `entryCount` in the header counts them.                              |

A request frame holds many sub-requests, often from several fetches. A response frame holds one sub-response per
sub-request of the request it answers, and is matched to that request by `requestId`. A request is the header fields
(`requestId`, the flags) plus its list of sub-requests; there is no struct for a whole request.

All integers are little-endian.

## Frame layout

```mermaid
flowchart LR
    header["Header<br/>32 bytes"] --> table["Entry table<br/>entryCount entries"] --> arrays["Arrays<br/>one block per array kind"] --> padding["Zero padding<br/>to 8 bytes"]
```

### Header

| Offset | Type     | Field             | Meaning                                                  |
| ------ | -------- | ----------------- | -------------------------------------------------------- |
| 0      | `uint32` | `magic`           | `kFrameMagic` ("GGS1")                                   |
| 4      | `uint16` | `protocolVersion` | `kProtocolVersion`                                       |
| 6      | `uint16` | `messageType`     | a `MessageType`                                          |
| 8      | `uint32` | `flags`           | `FrameFlags`: `WithEdgeIds` on neighbor messages, else 0 |
| 12     | `uint32` | `entryCount`      | number of entries; 0 for messages without entries        |
| 16     | `uint64` | `requestId`       | pairs a response or `Error` with its request             |
| 24     | `uint64` | `payloadBytes`    | bytes after the header                                   |

The sender chooses `requestId`. The decoders of `Handshake`, `HandshakeAck` and `Goodbye` do not check it.

### Payloads

| Message type (value)   | Payload                                                                                                              |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `Handshake` (1)        | 24-byte struct                                                                                                       |
| `HandshakeAck` (2)     | 16-byte struct                                                                                                       |
| `NeighborRequest` (3)  | `entryCount` x 32-byte entry, then every id (`int64`)                                                                |
| `NeighborResponse` (4) | `entryCount` x 32-byte entry, then every count, every neighbor and, with `WithEdgeIds`, every edge id (`int64` each) |
| `FeatureRequest` (5)   | `entryCount` x 24-byte entry, then every id (`int64`)                                                                |
| `FeatureResponse` (6)  | `entryCount` x 32-byte entry, then every row, then zero padding to 8 bytes                                           |
| `Error` (7)            | 16-byte struct, then the text, then zero padding to 8 bytes                                                          |
| `Goodbye` (8)          | nothing                                                                                                              |

The lengths of the arrays are the sums of the lengths in the entries, so nothing else describes a payload.

### Structs and entries

Every `reserved` field must be zero.

| Struct or entry       | Fields, in order                                                                                                 |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `Handshake`           | `u64 schemaFingerprint`, `u32 connectionKind`, `u32 clientPartitionIndex`, `u32 clientProcessId`, `u32 reserved` |
| `HandshakeAck`        | `u32 serverPartitionIndex`, `u32 reserved`, `u64 maxFrameBytes`                                                  |
| neighbor sub-request  | `u64 subRequestId`, `u32 edgeTypeId`, `u32 reserved`, `u64 idCount`, `i64 requestedNeighborsPerId`               |
| neighbor sub-response | `u64 subRequestId`, `u32 status`, `u32 reserved`, `u64 idCount`, `u64 neighborCount`                             |
| feature sub-request   | `u64 subRequestId`, `u32 featureTypeId`, `u32 storeMask`, `u64 idCount`                                          |
| feature sub-response  | `u64 subRequestId`, `u32 status`, `u32 storeMask`, `u64 rowCount`, `u64 rowBytes`                                |
| `Error`               | `u64 requestId`, `u32 errorCode`, `u32 textBytes`                                                                |

`Error` carries its `requestId` in both the header and the struct.

A `status` of 0 means success. A failed neighbor sub-response has `idCount` and `neighborCount` 0. A failed feature
sub-response has `rowCount` and `rowBytes` 0.

`storeMask` is a `FeatureStoreMask`: `NodeLabels` (1), `Raw` (2) and `Packed` (4). It is non-zero and has no other bit.
A row holds the requested stores in the order node labels, raw, packed, with no padding between rows. Only the end of
all rows is padded.

A `FeatureRequest` holds at most `kMaxFeatureSubRequestsPerFrame` (65536) sub-requests.

## Handshake

The first message of a connection is a `Handshake`. Its `connectionKind` is `Neighbor` (1) or `Feature` (2) and says
which schema fingerprint it carries:

- `Neighbor`: `schemaFingerprint()` of the edge type keys, the edge direction and the number of partitions.
- `Feature`: `featureSchemaFingerprint()` of the feature types and the number of partitions.

```mermaid
sequenceDiagram
    participant Client
    participant Server
    Client->>Server: Handshake (connectionKind, schemaFingerprint)
    alt the fingerprint equals the server's
        Server->>Client: HandshakeAck (serverPartitionIndex, maxFrameBytes)
    else schema mismatch
        Server->>Client: Error (errorCode SchemaMismatch)
    end
```

The client checks `serverPartitionIndex` against the partition it dialed, and checks that its request frames fit in
`maxFrameBytes`. Both ends of a connection are the same build; the schema fingerprint and the protocol version check it.

The server answers any other first frame with an `Error` (errorCode `Protocol`), and closes the connection after the
`Error` of a refused handshake.

## Neighbor request and response

```mermaid
sequenceDiagram
    participant Client
    participant Server
    Client->>Server: NeighborRequest (requestId 7, sub-requests 1 and 2)
    Server->>Client: NeighborResponse (requestId 7, sub-responses 1 and 2)
```

A client asks for the neighbors of ids 10 and 11 (edge type 0, at most 2 each) and of id 12 (edge type 1, at most 5) in
one frame with `requestId` 7. The request is 120 bytes, with `entryCount` 2 and `payloadBytes` 88:

| Bytes     | Content                                                                                           |
| --------- | ------------------------------------------------------------------------------------------------- |
| [0, 32)   | header                                                                                            |
| [32, 64)  | entry 0: `subRequestId` 1, `edgeTypeId` 0, `reserved` 0, `idCount` 2, `requestedNeighborsPerId` 2 |
| [64, 96)  | entry 1: `subRequestId` 2, `edgeTypeId` 1, `reserved` 0, `idCount` 1, `requestedNeighborsPerId` 5 |
| [96, 120) | ids: 10 11, then 12                                                                               |

Ids 10 and 11 have neighbors 20, 21 and 22; id 12 has neighbor 30. The response is 152 bytes, with `entryCount` 2,
`payloadBytes` 120 and no edge ids:

| Bytes      | Content                                                                             |
| ---------- | ----------------------------------------------------------------------------------- |
| [0, 32)    | header, `requestId` 7                                                               |
| [32, 64)   | entry 0: `subRequestId` 1, `status` 0, `reserved` 0, `idCount` 2, `neighborCount` 3 |
| [64, 96)   | entry 1: `subRequestId` 2, `status` 0, `reserved` 0, `idCount` 1, `neighborCount` 1 |
| [96, 120)  | counts (one per requested id): 2 1, then 1                                          |
| [120, 152) | neighbors: 20 21 22, then 30                                                        |

With `WithEdgeIds`, the edge ids follow the neighbors, one per neighbor, in the same order.

## Feature request and response

```mermaid
sequenceDiagram
    participant Client
    participant Server
    Client->>Server: FeatureRequest (requestId 7, sub-request 3)
    Server->>Client: FeatureResponse (requestId 7, sub-response 3)
```

A client asks for the raw and packed rows of ids 5 and 6 of feature type 0, which has 3 `float32` raw columns and 1
packed byte. The request is 72 bytes, with `entryCount` 1 and `payloadBytes` 40:

| Bytes    | Content                                                                                |
| -------- | -------------------------------------------------------------------------------------- |
| [0, 32)  | header                                                                                 |
| [32, 56) | entry 0: `subRequestId` 3, `featureTypeId` 0, `storeMask` `Raw \| Packed`, `idCount` 2 |
| [56, 72) | ids: 5 6                                                                               |

The response is 96 bytes, with `entryCount` 1 and `payloadBytes` 64:

| Bytes    | Content                                                                                      |
| -------- | -------------------------------------------------------------------------------------------- |
| [0, 32)  | header                                                                                       |
| [32, 64) | entry 0: `subRequestId` 3, `status` 0, `storeMask` as requested, `rowCount` 2, `rowBytes` 13 |
| [64, 90) | rows: id 5 (12 raw bytes, 1 packed byte), then id 6 (the same)                               |
| [90, 96) | zero padding                                                                                 |

## Why each array is one block

A response holds all counts, then all neighbors, then all edge ids, rather than the three arrays of each sub-response
together.

- The entry table at the front gives every length, so a decoder checks the whole layout (overflow-checked sums, exact
  payload use) before it reads any array.
- Every array starts at an 8-byte offset and can be read in one piece.
- The optional edge id array is one more block at the end, so the flag does not change the entries.

Both layouts would be the same size.

## Alignment

Every array starts at an offset from the start of the frame that is a multiple of 8. The header and every entry size are
multiples of 8, and a payload ends with zero padding to the next multiple of 8.

## Untrusted bytes

Decoders treat what a peer sends as untrusted:

- `decodeFrameHeader` rejects a wrong magic or version, an unknown message type, a flag the message type does not allow,
  `payloadBytes` above the caller's limit, and entries or a payload on a message type that has none.
- Each payload decoder rejects a size other than `payloadBytes`.
- Every array is sliced from the payload with overflow-checked arithmetic before it is read, and the slices must use the
  payload exactly. Nothing outside the payload is read.
- Reserved fields and padding must be zero.
- Unknown `connectionKind` values and `storeMask` bits are rejected.
- Counts must be non-negative and sum to their sub-response's `neighborCount`. A failed sub-response carries no data.

A decoder returns `Ok`, `NeedMoreBytes` (only for a short header) or `ProtocolError` with a message.

## API

A neighbor request (the server answers with `encodeNeighborResponse`):

```cpp
const std::vector<uint8_t> frame = encodeNeighborRequest(/*requestId=*/7,
                                                         /*withEdgeIds=*/false,
                                                         {{/*subRequestId=*/1, /*edgeTypeId=*/0,
                                                           /*requestedNeighborsPerId=*/2, /*ids=*/{10, 11}},
                                                          {2, 1, 5, {12}}});
FrameHeader header{};
DecodeResult result = decodeFrameHeader(frame.data(), frame.size(), kDefaultMaxFrameBytes, header);
// Ok once 32 bytes have arrived. Then read header.payloadBytes more bytes into `payload`.
std::vector<NeighborSubRequest> subRequests;
result = decodeNeighborRequest(header, payload.data(), payload.size(), subRequests);
```

A feature response is written in place, so the server can gather rows straight into the frame:

```cpp
const std::vector<FeatureSubResponse> entries{{/*subRequestId=*/3, /*status=*/0,
                                               FeatureStoreMask::Raw | FeatureStoreMask::Packed, /*rowCount=*/2,
                                               /*rowBytes=*/13}};
const uint64_t frameBytes = featureResponseFrameBytes(entries.size(), /*rowsBytes=*/26);
writeFeatureResponseHead(/*requestId=*/7, entries, frameBytes, frame);  // frame holds frameBytes bytes
// Then write the 26 row bytes at frame + featureResponseHeadBytes(entries.size()).
```

The client reads it in stages, so it can stream the rows into their destination:

1. `decodeFrameHeader`.
2. Read `kFeatureSubResponseEntryBytes` x `entryCount` bytes and call `decodeFeatureSubResponseTable`.
3. Read the `rowsBytes` it returns.
4. Skip the padding: `payloadBytes` - table bytes - `rowsBytes`.
