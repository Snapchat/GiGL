#include "distributed/feature_service.h"

#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "features/feature_lookup.h"

namespace gigl::distributed {

FeatureService::FeatureService(const std::vector<ServedFeatureType>& featureTypes,
                               int32_t numPartitions,
                               uint64_t maxFrameBytes)
    : _featureTypes(validateFeatureTypes(featureTypes)),
      _schemaFingerprint(featureSchemaFingerprint(schemasOf(_featureTypes), numPartitions)),
      _maxFrameBytes(maxFrameBytes) {}

networking::PreparedReply FeatureService::prepare(const networking::FrameHeader& header,
                                                  networking::PayloadView payload) {
    // Shared, because the closure of a std::function must be copyable.
    const auto work =
        std::make_shared<Gather>(Gather{header.requestId, FeatureRequest::decode(header, payload), /*entries=*/{}});
    if (work->request.subRequests.empty()) {
        throw networking::ProtocolError("a feature request has no sub-requests");
    }
    int64_t rowCount = 0;
    uint64_t frameBytes = 0;
    work->entries.reserve(work->request.subRequests.size());
    try {
        for (const FeatureSubRequest& subRequest : work->request.subRequests) {
            if (subRequest.featureTypeId >= _featureTypes.size()) {
                throw networking::ProtocolError("feature type id out of range");
            }
            const int64_t rowBytes = wireRowBytes(_featureTypes[subRequest.featureTypeId], subRequest.storeMask);
            work->entries.push_back(
                FeatureSubResponse{subRequest.storeMask, subRequest.ids.size(), static_cast<uint64_t>(rowBytes)});
            rowCount += static_cast<int64_t>(subRequest.ids.size());
        }
        frameBytes = featureResponseFrameBytes(work->entries);
    } catch (const std::invalid_argument&) {
        throw networking::ProtocolError("a feature request names a store the type does not have");
    } catch (const std::overflow_error&) {
        throw networking::ProtocolError("the feature response size overflows");
    }
    // The limit counts payload bytes, not the header.
    const uint64_t payloadBytes = frameBytes - networking::kFrameHeaderBytes;
    if (payloadBytes > _maxFrameBytes) {
        throw networking::ProtocolError(
            "a feature reply of " + std::to_string(payloadBytes) + " payload bytes would exceed the frame limit of " +
            std::to_string(_maxFrameBytes) + " (GIGL_NATIVE_FETCH_MAX_FRAME_BYTES, the same on every node)");
    }
    _frames.fetch_add(1);
    _subRequests.fetch_add(static_cast<int64_t>(work->entries.size()));
    _rows.fetch_add(rowCount);
    return {frameBytes, [this, work] {
                const auto start = std::chrono::steady_clock::now();
                networking::SendBuffer frame = gather(*work);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                _gatherMicroseconds.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
                return frame;
            }};
}

networking::SendBuffer FeatureService::gather(const Gather& work) const {
    // Not zero-filled: the head writes everything but the rows, and every byte of every row is gathered below, because
    // a row is exactly as wide as the stores of its mask together.
    FeatureResponseFrame response = writeFeatureResponseHead(work.requestId, work.entries);
    for (size_t index = 0; index < work.entries.size(); ++index) {
        const FeatureSubRequest& subRequest = work.request.subRequests[index];
        const ValidatedFeatureType& type = _featureTypes[subRequest.featureTypeId];
        const auto rowStride = static_cast<int64_t>(work.entries[index].rowBytes);
        uint8_t* destination = response.rowBlocks[index];
        for (const FeatureStore featureStore : kFeatureStores) {
            if (!hasStore(subRequest.storeMask, storeMaskOf(featureStore))) {
                continue;
            }
            // prepare() checked that the type has every store of the mask.
            const gigl::RegisteredFeatureColumns& columns = columnsOf(type, featureStore);
            gigl::gatherFeatureColumns(columns,
                                       subRequest.ids.data(),
                                       static_cast<int64_t>(subRequest.ids.size()),
                                       /*destinationRows=*/std::nullopt,
                                       destination,
                                       rowStride);
            destination += columns.rowBytes;
        }
    }
    return std::move(response.frame);
}

std::map<std::string, int64_t> FeatureService::takeCounters() {
    return {{"feature_frames", _frames.exchange(0)},
            {"feature_sub_requests", _subRequests.exchange(0)},
            {"feature_rows", _rows.exchange(0)},
            {"feature_gather_us", _gatherMicroseconds.exchange(0)}};
}

} // namespace gigl::distributed
