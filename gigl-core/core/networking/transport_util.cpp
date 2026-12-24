#include "networking/transport_util.h"

#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "networking/wire_format.h"

namespace gigl::networking {

std::string errorCodeName(uint32_t errorCode) {
    switch (static_cast<ErrorCode>(errorCode)) {
        case ErrorCode::Protocol:
            return "protocol error";
        case ErrorCode::SchemaMismatch:
            return "schema mismatch";
        case ErrorCode::LookupFailed:
            return "lookup failed";
    }
    // The value comes off the wire, so it need not be an ErrorCode.
    return "error code " + std::to_string(errorCode);
}

std::string describeNetworkError(const asio::error_code& error) {
    if (error == asio::error::eof) {
        return "connection closed by the peer";
    }
    if (error == asio::error::connection_reset) {
        // The server sends ERROR before it closes on a protocol error, but a reset can discard that frame.
        return "connection reset by the peer (it may have rejected a frame with an ERROR that was lost)";
    }
    return error.message();
}

std::string formatSeconds(double seconds) {
    std::ostringstream stream;
    stream << std::setprecision(10) << seconds;
    return stream.str();
}

void requireCreatorProcess(pid_t creatorProcessId, std::string_view operation) {
    if (::getpid() != creatorProcessId) {
        std::string message(operation);
        message += " was called in a process other than the one that created the object";
        throw std::runtime_error(message);
    }
}

} // namespace gigl::networking
