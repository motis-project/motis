#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include "fuzzer/FuzzedDataProvider.h"

#include "fmt/format.h"

#include "cista/reflection/for_each_field.h"

#include "nigiri/rt/frun.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#include "motis-api/motis-api.h"
#include "motis/config.h"
#include "motis/data.h"
#include "motis/motis_instance.h"
#include "motis/tag_lookup.h"

namespace http = boost::beast::http;
namespace api = motis::api;
namespace n = nigiri;

using instance_t = motis::motis_instance<net::default_exec>;

struct program {
  template <typename T>
  T below(T const size) {
    return in_.ConsumeIntegralInRange<T>(T{0}, static_cast<T>(size - T{1}));
  }

  n::location_idx_t stop() {
    return n::location_idx_t{in_.ConsumeIntegralInRange(
        n::kNSpecialStations, tt_.n_locations() - 1U)};
  }

  std::string coordinate(char const separator = ',') {
    auto const x = tt_.locations_.coordinates_[stop()];
    return fmt::format("{}{}{}", x.lat(), separator, x.lng());
  }

  std::string place() {
    return in_.ConsumeBool() ? tags_.id(tt_, stop()) : coordinate();
  }

  std::string trip() {
    auto const t = n::transport_idx_t{below(tt_.transport_route_.size())};
    auto const& days = tt_.bitfields_[tt_.transport_traffic_days_[t]];
    auto day = below(days.size());
    while (days.any() && !days.test(day)) {
      day = (day + 1U) % days.size();
    }
    auto const fr = n::rt::frun::from_t(tt_, nullptr, {t, n::day_idx_t{day}});
    return tags_.id(tt_, fr[0U], n::event_type::kDep);
  }

  std::string from_response(std::string_view const key) const {
    auto const prefix = fmt::format(R"("{}":")", key);
    auto const pos = response_.find(prefix);
    if (pos == std::string::npos) {
      return "";
    }
    auto const start = pos + prefix.size();
    return response_.substr(start, response_.find('"', start) - start);
  }

  void fill(std::string& x) { x = tags_.id(tt_, stop()); }
  void fill(bool& x) { x = in_.ConsumeBool(); }
  void fill(std::int64_t& x) { x = below(in_.ConsumeBool() ? 16 : 7200); }
  void fill(double& x) { x = below(in_.ConsumeBool() ? 64 : 28800) / 4.; }
  void fill(openapi::date_time_t& x) {
    auto const i = tt_.external_interval();
    x = i.from_ + n::i32_minutes{below(i.size().count())};
  }

  template <typename T>
    requires std::is_enum_v<T>
  void fill(T& x) {
    static auto const size = [] {
      auto i = 0;
      try {
        for (; true; ++i) {
          to_str(static_cast<T>(i));
        }
      } catch (std::exception const&) {
        return i;
      }
    }();
    x = static_cast<T>(below(size));
  }

  template <typename T>
  void fill(std::optional<T>& x) {
    fill(x.emplace());
  }

  template <typename T>
  void fill(std::vector<T>& x) {
    x.resize(below(3U));
    for (auto& y : x) {
      fill(y);
    }
  }

  template <typename T>
    requires std::is_class_v<T>
  void fill(T& x) {
    cista::for_each_field(x, [&]<typename Field>(Field& field) {
      if (std::is_same_v<Field, std::string> ||
          std::is_same_v<Field, openapi::date_time_t> || in_.ConsumeBool()) {
        fill(field);
      }
    });

    if constexpr (requires { x.fromPlace_; }) {
      x.fromPlace_ = place();
      x.toPlace_ = place();
    }
    if constexpr (requires { x.many_; }) {
      x.one_ = coordinate(';');
      x.many_ = {coordinate(';'), coordinate(';')};
    } else if constexpr (requires { x.one_; }) {
      x.one_ = place();
    }
    if constexpr (requires { x.min_; }) {
      auto const center = tt_.locations_.coordinates_[stop()];
      auto const size = in_.PickValueInArray({0.002, 0.02, 0.2});
      x.min_ = fmt::format("{},{}", center.lat() - size, center.lng() + size);
      x.max_ = fmt::format("{},{}", center.lat() + size, center.lng() - size);
    }
    if constexpr (requires { x.endTime_; }) {
      x.endTime_ = x.startTime_.time_ + n::i32_minutes{below(120)};
    }
    if constexpr (requires { x.center_; }) {
      x.center_ = coordinate();
    }
    if constexpr (requires { x.point_; }) {
      x.point_ = place();
    }
    if constexpr (requires { x.place_; }) {
      x.place_ = coordinate();
    }
    if constexpr (requires { x.text_; }) {
      x.text_ = tt_.get_default_name(stop());
    }
    if constexpr (requires { x.tripId_; }) {
      x.tripId_ = trip();
    }
    if constexpr (requires { x.itineraryId_; }) {
      x.itineraryId_ = from_response("id");
    }
    if constexpr (requires { x.pageCursor_; }) {
      if (x.pageCursor_.has_value()) {
        x.pageCursor_ = from_response(in_.ConsumeBool() ? "nextPageCursor"
                                                        : "previousPageCursor");
      }
    }
  }

  void send(net::web_server::http_req_t req) {
    instance_.qr_(
        std::move(req),
        [&](net::web_server::http_res_t const& res) {
          if (auto const* r =
                  std::get_if<net::web_server::string_res_t>(&res)) {
            response_ = r->body();
          }
        },
        false);
  }

  template <typename Params>
  std::string url(std::string_view const path) {
    auto params = Params{};
    fill(params);
    return std::string{params.to_url(path).buffer()};
  }

  template <typename Params>
  void get(std::string_view const path) {
    send({http::verb::get, url<Params>(path), 11});
  }

  template <typename Body>
  void post(std::string const& target) {
    auto body = Body{};
    fill(body);
    auto req = net::web_server::http_req_t{http::verb::post, target, 11};
    req.set(http::field::content_type, "application/json");
    req.body() = to_json(body);
    req.prepare_payload();
    send(std::move(req));
  }

  void step() {
    switch (below(23)) {
      case 0: return get<api::plan_params>("/api/v6/plan");
      case 1:
        return post<api::PlanPostBody>(url<api::plan_params>("/api/v6/plan"));
      case 2: return get<api::oneToMany_params>("/api/v1/one-to-many");
      case 3: return post<api::OneToManyParams>("/api/v1/one-to-many");
      case 4:
        return get<api::oneToManyIntermodal_params>(
            "/api/experimental/one-to-many-intermodal");
      case 5:
        return post<api::OneToManyIntermodalParams>(
            "/api/experimental/one-to-many-intermodal");
      case 6: return get<api::oneToAll_params>("/api/v6/one-to-all");
      case 7: return get<api::reverseGeocode_params>("/api/v1/reverse-geocode");
      case 8: return get<api::geocode_params>("/api/v1/geocode");
      case 9: return get<api::trip_params>("/api/v6/trip");
      case 10:
        return get<api::refreshItinerary_params>("/api/v6/refresh-itinerary");
      case 11:
        return post<api::RefreshItineraryPostBody>(
            url<api::refreshItinerary_params>("/api/v6/refresh-itinerary"));
      case 12: return get<api::stoptimes_params>("/api/v6/stoptimes");
      case 13: return get<api::trips_params>("/api/v6/map/trips");
      case 14: return get<api::initial_params>("/api/v1/map/initial");
      case 15: return get<api::stops_params>("/api/v6/map/stops");
      case 16: return get<api::stopInfo_params>("/api/v6/stop");
      case 17: return get<api::levels_params>("/api/v1/map/levels");
      case 18: return get<api::routes_params>("/api/experimental/map/routes");
      case 19:
        return get<api::routeDetails_params>(
            "/api/experimental/map/route-details");
      case 20: return get<api::rentals_params>("/api/v1/rentals");
      case 21: return get<api::health_params>("/api/v1/health");
      case 22: return get<api::transfers_params>("/api/debug/transfers");
    }
  }

  instance_t& instance_;
  n::timetable const& tt_;
  motis::tag_lookup const& tags_;
  FuzzedDataProvider in_;
  std::string response_{};
};

extern "C" int LLVMFuzzerTestOneInput(std::uint8_t const* bytes,
                                      std::size_t const size) {
  static auto const config =
      motis::config::read(std::filesystem::path{"data/config.yml"});
  static auto data = motis::data{"data", config};
  static auto instance = instance_t{net::default_exec{}, data, config, "fuzz"};

  auto p = program{instance, *data.tt_, *data.tags_, {bytes, size}};
  while (p.in_.remaining_bytes() != 0U) {
    p.step();
  }
  return 0;
}
