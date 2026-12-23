#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "net/web_server/query_router.h"

#include "motis/fwd.h"

namespace motis::ep {

struct extract {
  net::reply operator()(net::route_request const&, bool) const;

  nigiri::timetable const& tt_;
  tag_lookup const& tags_;
  std::filesystem::path data_path_;
  unsigned max_boxes_;
  unsigned max_concurrent_;
  std::uint64_t max_retained_stop_times_;
  std::shared_ptr<std::atomic<unsigned>> active_extracts_{
      std::make_shared<std::atomic<unsigned>>(0U)};
};

}  // namespace motis::ep
