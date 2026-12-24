// The message type numbers of every task. They share one number space, because a server tells the tasks apart by the
// type of a request.

#pragma once

#include "networking/wire_format.h"

namespace gigl::distributed {

inline constexpr networking::MessageType kNeighborRequestType{networking::kFirstServiceMessageType};
inline constexpr networking::MessageType kNeighborResponseType{17};
inline constexpr networking::MessageType kFeatureRequestType{18};
inline constexpr networking::MessageType kFeatureResponseType{19};

} // namespace gigl::distributed
