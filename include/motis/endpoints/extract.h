#pragma once

#include <filesystem>

#include "net/web_server/query_router.h"

#include "motis/fwd.h"

namespace motis::ep {

struct extract {
  net::reply operator()(net::route_request const&, bool) const;

  nigiri::timetable const& tt_;
  std::filesystem::path data_path_;
};

}  // namespace motis::ep
