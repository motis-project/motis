#include "motis/osm_rt/osm_rt.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "boost/asio/co_spawn.hpp"
#include "boost/asio/detached.hpp"

#include "utl/read_file.h"
#include "utl/verify.h"

#include "nigiri/logging.h"

#include "osr/lookup.h"
#include "osr/osm_rt.h"
#include "osr/routing/blocked.h"
#include "osr/ways.h"

#include "motis/config.h"
#include "motis/data.h"
#include "motis/http_cache.h"
#include "motis/repeat.h"

namespace n = nigiri;
namespace asio = boost::asio;
using asio::awaitable;

namespace motis {

void run_osm_rt_update(asio::io_context& ioc, config const& c, data& d) {
  asio::co_spawn(
      ioc,
      [&c, &d]() -> awaitable<void> {
        auto const sr = *c.get_street_routing();
        auto cache = http_cache{};
        auto feeds = std::map<std::string, osr::osm_rt_feed>{};
        co_await repeat(
            std::chrono::seconds{sr.osm_rt_update_interval_}, "osm-rt update",
            [&]() -> awaitable<void> {
              auto roads = std::make_shared<osr::blocked_roads>(*d.w_);
              for (auto const& [tag, ep] : sr.osm_rt_) {
                try {
                  auto body = std::optional<std::string>{};
                  if (ep.url_.starts_with("http://") ||
                      ep.url_.starts_with("https://")) {
                    auto res = co_await cached_http_GET(
                        &cache, tag, boost::urls::url{ep.url_},
                        ep.headers_.value_or(headers_t{}),
                        std::chrono::seconds{sr.osm_rt_http_timeout_},
                        std::chrono::seconds{0});
                    body = std::move(res.decoded_body_);
                  } else {
                    body = utl::read_file(ep.url_.c_str());
                  }
                  utl::verify(body.has_value(), "could not read file");
                  feeds[tag] = osr::read_osm_rt_feed(*body);
                } catch (std::exception const& e) {
                  n::log(n::log_lvl::error, "motis.osmrt",
                         "OSM-RT FETCH ERROR: tag={}, url={}, error={}", tag,
                         ep.url_, e.what());
                }

                auto const stats =
                    osr::block_roads(*d.w_, *d.l_, feeds[tag], *roads);
                n::log(n::log_lvl::info, "motis.osmrt",
                       "OSM-RT update: tag={}, {} entities, {} road closures, "
                       "{} unmatched, {} with invalid conditions, {} without "
                       "time zone",
                       tag, stats.n_entities_, stats.n_closures_,
                       stats.n_unmatched_, stats.n_invalid_conditions_,
                       stats.n_without_timezone_);
              }
              roads->finish(*d.w_);
              std::atomic_store(&d.osm_rt_, std::move(roads));
            });
      },
      asio::detached);
}

}  // namespace motis
