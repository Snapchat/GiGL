#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "distributed/feature_messages.h"
#include "distributed/feature_request_splitter.h"

namespace gigl::distributed {
namespace {

struct FrameBytes {
    uint64_t request = 0; // payload bytes
    uint64_t response = 0;
};

FrameBytes bytesOf(const std::vector<FeatureIdGroup>& groups, const std::vector<FeatureGroupSlice>& frame) {
    FrameBytes bytes;
    for (const FeatureGroupSlice& slice : frame) {
        const uint64_t rowsBytes = slice.count * groups[slice.groupIndex].rowBytes;
        bytes.request += kFeatureSubRequestEntryBytes + slice.count * sizeof(int64_t);
        bytes.response += kFeatureSubResponseEntryBytes + (rowsBytes + 7) / 8 * 8;
    }
    return bytes;
}

bool fits(const std::vector<FeatureIdGroup>& groups,
          const std::vector<FeatureGroupSlice>& frame,
          uint64_t maxFrameBytes) {
    const FrameBytes bytes = bytesOf(groups, frame);
    return bytes.request <= maxFrameBytes && bytes.response <= maxFrameBytes &&
           frame.size() <= kMaxFeatureSubRequestsPerFrame;
}

// Every id is in one slice, in order; no frame is over the limit; no frame could have taken the next id.
void expectValidSplit(const std::vector<FeatureIdGroup>& groups, uint64_t maxFrameBytes) {
    const auto frames = splitFeatureRequest(groups, maxFrameBytes);
    std::vector<uint64_t> taken(groups.size(), 0);
    size_t lastGroup = 0;
    for (size_t frameIndex = 0; frameIndex < frames.size(); ++frameIndex) {
        const std::vector<FeatureGroupSlice>& frame = frames[frameIndex];
        ASSERT_FALSE(frame.empty());
        ASSERT_TRUE(fits(groups, frame, maxFrameBytes)) << "limit " << maxFrameBytes;
        for (const FeatureGroupSlice& slice : frame) {
            ASSERT_GE(slice.groupIndex, lastGroup);
            ASSERT_EQ(slice.offset, taken[slice.groupIndex]);
            ASSERT_GT(slice.count, 0U);
            taken[slice.groupIndex] += slice.count;
            lastGroup = slice.groupIndex;
        }
        if (frameIndex + 1 == frames.size()) {
            continue;
        }
        const FeatureGroupSlice next = frames[frameIndex + 1].front();
        std::vector<FeatureGroupSlice> larger = frame;
        if (larger.back().groupIndex == next.groupIndex) {
            ++larger.back().count;
        } else {
            larger.push_back({next.groupIndex, next.offset, /*count=*/1});
        }
        ASSERT_FALSE(fits(groups, larger, maxFrameBytes)) << "limit " << maxFrameBytes << ", frame " << frameIndex;
    }
    for (size_t index = 0; index < groups.size(); ++index) {
        ASSERT_EQ(taken[index], groups[index].idCount);
    }
}

TEST(FeatureRequestSplitterTest, FillsFramesWithEveryIdInOrder) {
    // Wide rows bound by the response, empty rows bound by the request, rows that need padding, and an empty group.
    const std::vector<FeatureIdGroup> groups = {{/*idCount=*/13, /*rowBytes=*/20},
                                                {/*idCount=*/0, /*rowBytes=*/8},
                                                {/*idCount=*/30, /*rowBytes=*/0},
                                                {/*idCount=*/1, /*rowBytes=*/3},
                                                {/*idCount=*/25, /*rowBytes=*/1},
                                                {/*idCount=*/4, /*rowBytes=*/64}};
    for (uint64_t maxFrameBytes = 88; maxFrameBytes <= 1200; ++maxFrameBytes) {
        expectValidSplit(groups, maxFrameBytes);
    }
    EXPECT_EQ(splitFeatureRequest(groups, /*maxFrameBytes=*/1ULL << 30).size(), 1U);
    EXPECT_TRUE(splitFeatureRequest({}, /*maxFrameBytes=*/1024).empty());
}

TEST(FeatureRequestSplitterTest, CapsTheSubRequestsOfOneFrame) {
    const std::vector<FeatureIdGroup> groups(kMaxFeatureSubRequestsPerFrame + 1, {/*idCount=*/1, /*rowBytes=*/1});
    const auto frames = splitFeatureRequest(groups, /*maxFrameBytes=*/1ULL << 30);
    ASSERT_EQ(frames.size(), 2U);
    EXPECT_EQ(frames[0].size(), kMaxFeatureSubRequestsPerFrame);
    EXPECT_EQ(frames[1].size(), 1U);
}

TEST(FeatureRequestSplitterTest, RejectsARowOverTheLimit) {
    const std::vector<FeatureIdGroup> groups = {{/*idCount=*/1, /*rowBytes=*/8}, {/*idCount=*/1, /*rowBytes=*/100}};
    try {
        static_cast<void>(splitFeatureRequest(groups, /*maxFrameBytes=*/100));
        FAIL() << "expected an error";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("GIGL_NATIVE_FETCH_MAX_FRAME_BYTES"), std::string::npos);
    }
}

} // namespace
} // namespace gigl::distributed
