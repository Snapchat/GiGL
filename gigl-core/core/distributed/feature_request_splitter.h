// Cuts the id groups of one peer into feature request frames, so that each request and its response fit the payload
// size limit.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gigl::distributed {

// The ids of one sub-request before any split.
struct FeatureIdGroup {
    uint64_t idCount;
    uint64_t rowBytes; // bytes of one response row
};

// The ids [offset, offset + count) of one group; it becomes one sub-request.
struct FeatureGroupSlice {
    size_t groupIndex;
    uint64_t offset;
    uint64_t count;
};

// The slices of each frame. Every id is in exactly one slice, in group and id order, and each frame is filled before
// the next one starts. Small groups share a frame. A group with no ids has no slice.
// std::runtime_error if one row does not fit in a frame.
std::vector<std::vector<FeatureGroupSlice>> splitFeatureRequest(std::span<const FeatureIdGroup> groups,
                                                                uint64_t maxFrameBytes);

} // namespace gigl::distributed
