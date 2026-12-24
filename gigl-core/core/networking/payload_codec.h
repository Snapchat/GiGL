// What every message is encoded and decoded with: a writer for a whole frame, a bounds-checked reader of a payload,
// overflow-checked arithmetic and the hash of the schema fingerprints.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "networking/wire_format.h"

namespace gigl::networking {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the wire format is little-endian and copies fields as is");

// Rounds up to a multiple of 8, the alignment of every payload array.
inline uint64_t alignEight(uint64_t value) {
    return (value + 7) & ~uint64_t{7};
}

// False on overflow.
inline bool addWithoutOverflow(uint64_t left, uint64_t right, uint64_t& sum) {
    return !__builtin_add_overflow(left, right, &sum);
}

// False on overflow.
inline bool multiplyWithoutOverflow(uint64_t left, uint64_t right, uint64_t& product) {
    return !__builtin_mul_overflow(left, right, &product);
}

// Builds a frame whose payload size is known up front. The buffer starts zeroed, so padding is zero.
class FrameWriter {
public:
    // payloadBytes is the unpadded size. Throws std::invalid_argument for more than 2^32 - 1 entries.
    FrameWriter(MessageType type, uint32_t flags, size_t entryCount, uint64_t requestId, uint64_t payloadBytes);

    // Copies a wire struct as is, so it must have no padding of its own.
    template<typename Struct>
    void put(const Struct& value) {
        static_assert(std::is_trivially_copyable_v<Struct>);
        putBytes({reinterpret_cast<const uint8_t*>(&value), sizeof(value)});
    }

    void putInt64s(std::span<const int64_t> values) {
        putBytes({reinterpret_cast<const uint8_t*>(values.data()), values.size_bytes()});
    }

    // Throws std::logic_error past the declared payload.
    void putBytes(PayloadView bytes);

    // The frame. The writer is empty afterwards.
    std::vector<uint8_t> release();

private:
    std::vector<uint8_t> _bytes;
    size_t _offset = 0;
};

// The one place that slices an untrusted payload. Each take checks its length against what is left, with
// overflow-checked arithmetic, before it reads or allocates anything, and throws ProtocolError if it does not fit.
class PayloadReader {
public:
    explicit PayloadReader(PayloadView payload) : _payload(payload) {}

    // The start of the next `count` elements of `elementBytes` bytes.
    const uint8_t* take(uint64_t count, uint64_t elementBytes);

    // The next struct, copied out.
    template<typename Struct>
    Struct takeStruct() {
        static_assert(std::is_trivially_copyable_v<Struct>);
        Struct value{};
        std::memcpy(&value, take(/*count=*/1, sizeof(Struct)), sizeof(Struct));
        return value;
    }

    // The next `count` structs, copied out.
    template<typename Struct>
    std::vector<Struct> takeStructs(uint64_t count) {
        static_assert(std::is_trivially_copyable_v<Struct>);
        const uint8_t* source = take(count, sizeof(Struct));
        std::vector<Struct> values(count);
        if (count != 0) {
            std::memcpy(values.data(), source, count * sizeof(Struct));
        }
        return values;
    }

    std::vector<int64_t> takeInt64s(uint64_t count) {
        return takeStructs<int64_t>(count);
    }

    // Throws ProtocolError unless everything was taken except zero padding up to the next multiple of 8.
    void requireEnd() const;

private:
    PayloadView _payload;
    size_t _offset = 0;
};

// FNV-1a, 64-bit (Fowler-Noll-Vo): a fixed, published hash, so a fingerprint is the same on every machine, compiler and
// standard library, and in Python. std::hash is implementation-defined and is not. Used to build the schema
// fingerprints that a handshake compares. Not a security check.
class Fnv1a64Hasher {
public:
    void mix(PayloadView bytes) {
        for (const uint8_t byte : bytes) {
            _hash = (_hash ^ byte) * kPrime;
        }
    }

    template<typename Integer>
    void mixInteger(Integer value) {
        static_assert(std::is_integral_v<Integer>);
        mix({reinterpret_cast<const uint8_t*>(&value), sizeof(value)});
    }

    // The text and a trailing 0, so that adjacent strings cannot run together.
    void mixString(std::string_view text) {
        mix({reinterpret_cast<const uint8_t*>(text.data()), text.size()});
        mixInteger<uint8_t>(/*value=*/0);
    }

    [[nodiscard]] uint64_t hash() const {
        return _hash;
    }

private:
    // FNV-1a 64-bit parameters, as published by Fowler, Noll and Vo.
    static constexpr uint64_t kOffsetBasis = 14695981039346656037ULL;
    static constexpr uint64_t kPrime = 1099511628211ULL;

    uint64_t _hash = kOffsetBasis;
};

} // namespace gigl::networking
