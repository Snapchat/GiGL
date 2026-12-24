#include "distributed/feature_request_splitter.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "distributed/feature_messages.h"
#include "networking/payload_codec.h"

namespace gigl::distributed {
namespace {

// How many ids one more sub-request can take in a frame that holds `subRequestCount` sub-requests, `idCount` ids and
// `rowsBytes` bytes of padded response rows. 0 when not even one fits.
uint64_t idsThatFit(
    uint64_t subRequestCount, uint64_t idCount, uint64_t rowsBytes, uint64_t rowBytes, uint64_t maxFrameBytes) {
    if (subRequestCount == kMaxFeatureSubRequestsPerFrame) {
        return 0;
    }
    const uint64_t requestUsed = kFeatureSubRequestEntryBytes * (subRequestCount + 1) + sizeof(int64_t) * idCount;
    const uint64_t responseFixed = kFeatureSubResponseEntryBytes * (subRequestCount + 1);
    if (requestUsed > maxFrameBytes || responseFixed > maxFrameBytes) {
        return 0;
    }
    const uint64_t byRequest = (maxFrameBytes - requestUsed) / sizeof(int64_t);
    // A row block is padded to a multiple of 8, so the rows may take the rest rounded down to one.
    const uint64_t rowsBudget = (maxFrameBytes - responseFixed) & ~uint64_t{7};
    if (rowsBytes > rowsBudget) {
        return 0;
    }
    if (rowBytes == 0) {
        return byRequest;
    }
    return std::min(byRequest, (rowsBudget - rowsBytes) / rowBytes);
}

} // namespace

std::vector<std::vector<FeatureGroupSlice>> splitFeatureRequest(std::span<const FeatureIdGroup> groups,
                                                                uint64_t maxFrameBytes) {
    std::vector<std::vector<FeatureGroupSlice>> frames;
    std::vector<FeatureGroupSlice> frame;
    uint64_t idCount = 0;
    uint64_t rowsBytes = 0;
    for (size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        const FeatureIdGroup& group = groups[groupIndex];
        uint64_t offset = 0;
        while (offset < group.idCount) {
            const uint64_t fit = idsThatFit(frame.size(), idCount, rowsBytes, group.rowBytes, maxFrameBytes);
            if (fit == 0) {
                if (frame.empty()) {
                    throw std::runtime_error(
                        "a single feature row of " + std::to_string(group.rowBytes) +
                        " bytes does not fit in a frame of at most " + std::to_string(maxFrameBytes) +
                        " payload bytes; raise GIGL_NATIVE_FETCH_MAX_FRAME_BYTES (it must be the same on every node)");
                }
                frames.push_back(std::move(frame));
                frame.clear();
                idCount = 0;
                rowsBytes = 0;
                continue;
            }
            const uint64_t count = std::min(fit, group.idCount - offset);
            frame.push_back(FeatureGroupSlice{groupIndex, offset, count});
            idCount += count;
            rowsBytes += networking::alignEight(count * group.rowBytes);
            offset += count;
        }
    }
    if (!frame.empty()) {
        frames.push_back(std::move(frame));
    }
    return frames;
}

} // namespace gigl::distributed
