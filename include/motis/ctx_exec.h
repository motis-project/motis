#pragma once

#include <chrono>
#include <iostream>

#include "boost/asio/io_context.hpp"
#include "boost/asio/post.hpp"

#if defined(MOTIS_USE_MIMALLOC)
#include "mimalloc.h"
#endif

#include "ctx/cancel.h"
#include "ctx/scheduler.h"

#include "motis/ctx_data.h"

namespace motis {

#if defined(MOTIS_USE_MIMALLOC)
constexpr auto const kCollectMemoryThreshold = std::size_t{256U} << 20U;
constexpr auto const kCollectDurationThreshold = std::chrono::seconds{1};

inline std::size_t current_commit() {
  auto commit = std::size_t{0U};
  mi_process_info(nullptr, nullptr, nullptr, nullptr, nullptr, &commit, nullptr,
                  nullptr);
  return commit;
}
#endif

struct ctx_exec {
  ctx_exec(boost::asio::io_context& io,
           ctx::scheduler<ctx_data>& sched,
           std::chrono::steady_clock::duration const request_timeout)
      : io_{io}, sched_{sched}, request_timeout_{request_timeout} {}

  void exec(auto&& f, net::web_server::http_res_cb_t cb) {
    sched_.post_void_io(
        ctx_data{},
        [&, f = std::move(f), cb = std::move(cb)]() mutable {
          ctx::cancel_when(cb.is_connection_closed_);
          ctx::set_timeout(request_timeout_);
#if defined(MOTIS_USE_MIMALLOC)
          auto const commit_before = current_commit();
          auto const start = std::chrono::steady_clock::now();
#endif
          try {
            auto res = std::make_shared<net::web_server::http_res_t>(f());
            boost::asio::post(
                io_, [cb = std::move(cb), res = std::move(res)]() mutable {
                  cb(std::move(*res));
                });
          } catch (...) {
            std::cerr << "UNEXPECTED EXCEPTION\n";

            auto str = net::web_server::string_res_t{
                boost::beast::http::status::internal_server_error, 11};
            str.body() = "error";
            str.prepare_payload();

            auto res = std::make_shared<net::web_server::http_res_t>(str);
            boost::asio::post(
                io_, [cb = std::move(cb), res = std::move(res)]() mutable {
                  cb(std::move(*res));
                });
          }
#if defined(MOTIS_USE_MIMALLOC)
          if (current_commit() > commit_before + kCollectMemoryThreshold ||
              std::chrono::steady_clock::now() - start >
                  kCollectDurationThreshold) {
            mi_collect(true);
          }
#endif
        },
        CTX_LOCATION);
  }

  boost::asio::io_context& io_;
  ctx::scheduler<ctx_data>& sched_;
  std::chrono::steady_clock::duration request_timeout_;
};

}  // namespace motis