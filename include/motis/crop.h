#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "nigiri/common/interval.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
}

namespace motis {

struct crop_box {
  double min_lat_, min_lon_, max_lat_, max_lon_;
};

struct crop_options {
  std::vector<crop_box> boxes_;
  double buffer_m_{0.0};
  std::optional<nigiri::interval<nigiri::unixtime_t>> window_{};

  // Rejects the crop before building the output timetable if the selected
  // transports would retain more stop times (transports x stops) than this.
  std::optional<std::uint64_t> max_stop_times_{};
};

struct crop_budget_exceeded : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct crop_stats {
  std::uint64_t stop_times_{};
  unsigned transfer_rules_dropped_{};
  unsigned flex_areas_dropped_{};
  unsigned fare_join_rules_dropped_{};
};

crop_box parse_crop_box(std::string_view);
crop_box parse_crop_box(std::string_view min, std::string_view max);

std::optional<nigiri::interval<nigiri::unixtime_t>> parse_crop_window(
    std::optional<std::string_view> start, std::optional<std::string_view> end);

nigiri::timetable crop(nigiri::timetable const&,
                       crop_options const&,
                       crop_stats* = nullptr);

}  // namespace motis
