#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "boost/asio/ip/tcp.hpp"
#include "boost/asio/write.hpp"

#include "ctx/call.h"
#include "ctx/cancel.h"
#include "ctx/ctx.h"

#include "net/web_server/query_router.h"
#include "net/web_server/web_server.h"

#include "motis/ctx_data.h"
#include "motis/ctx_exec.h"

using namespace motis;
using namespace std::chrono_literals;
namespace http = boost::beast::http;

std::string cancel_reason() {
  try {
    ctx::throw_if_cancelled();
    return "";
  } catch (ctx::cancelled_exception const& e) {
    return e.what();
  }
}

template <typename Fn>
void run_in_operation(Fn&& fn) {
  auto sched = ctx::scheduler<ctx_data>{};
  sched.post_void_io(ctx_data{}, std::forward<Fn>(fn), CTX_LOCATION);
  sched.run(1);
}

TEST(cancel, no_op_outside_of_operations) {
  EXPECT_EQ(nullptr, ctx::this_cancel_token);
  ctx::set_timeout(0s);
  ctx::set_cancel_flag(std::make_shared<std::atomic_bool>(true));
  EXPECT_EQ("", cancel_reason());
}

TEST(cancel, timeout_is_never_extended) {
  auto reasons = std::vector<std::string>{};
  run_in_operation([&]() {
    reasons.push_back(cancel_reason());
    ctx::set_timeout(1h);
    reasons.push_back(cancel_reason());
    ctx::set_timeout(0s);
    reasons.push_back(cancel_reason());
    ctx::set_timeout(1h);
    reasons.push_back(cancel_reason());
  });
  EXPECT_EQ((std::vector<std::string>{"", "", "timeout", "timeout"}), reasons);
}

TEST(cancel, cancel_flag) {
  auto const flag = std::make_shared<std::atomic_bool>(false);
  auto reasons = std::vector<std::string>{};
  run_in_operation([&]() {
    ctx::set_cancel_flag(flag);
    reasons.push_back(cancel_reason());
    *flag = true;
    reasons.push_back(cancel_reason());
  });
  EXPECT_EQ((std::vector<std::string>{"", "cancelled"}), reasons);
}

TEST(cancel, child_operations_inherit_token) {
  auto child_reason = std::string{};
  run_in_operation([&]() {
    ctx::set_timeout(0s);
    child_reason =
        ctx_call(ctx_data{}, []() { return cancel_reason(); })->val();
  });
  EXPECT_EQ("timeout", child_reason);
}

TEST(cancel, every_operation_starts_with_fresh_token) {
  auto sched = ctx::scheduler<ctx_data>{};
  auto first = std::string{};
  auto second = std::string{};
  auto token_set_between_operations = true;
  sched.post_void_io(
      ctx_data{},
      [&]() {
        ctx::set_timeout(0s);
        ctx::set_cancel_flag(std::make_shared<std::atomic_bool>(true));
        first = cancel_reason();
        // the next request arrives through the io context, as with net
        boost::asio::post(sched.runner_.ios(), [&]() {
          sched.runner_.post_high_prio([&]() {
            token_set_between_operations = ctx::this_cancel_token != nullptr;
          });
          sched.post_void_io(
              ctx_data{}, [&]() { second = cancel_reason(); }, CTX_LOCATION);
        });
      },
      CTX_LOCATION);
  sched.run(1);
  EXPECT_EQ("cancelled", first);
  EXPECT_EQ("", second);
  EXPECT_FALSE(token_set_between_operations);
}

TEST(cancel, token_follows_operation_across_threads) {
  auto sched = ctx::scheduler<ctx_data>{};
  auto const cancelled = std::make_shared<std::atomic_bool>(true);
  auto mutex = std::mutex{};
  auto threads = std::set<std::thread::id>{};
  auto mismatches = std::atomic_int{0};

  auto const make_op = [&](bool const is_cancelled) {
    return [&, is_cancelled]() {
      ctx::set_cancel_flag(
          is_cancelled ? cancelled : std::make_shared<std::atomic_bool>(false));
      auto const* const own_token = ctx::this_cancel_token;
      for (auto i = 0; i != 200; ++i) {
        ctx_call(ctx_data{}, []() { return 0; })->val();  // suspends
        {
          auto const lock = std::scoped_lock{mutex};
          threads.insert(std::this_thread::get_id());
        }
        if (ctx::this_cancel_token != own_token ||
            (cancel_reason() == "cancelled") != is_cancelled) {
          ++mismatches;
        }
      }
    };
  };
  sched.post_void_io(ctx_data{}, make_op(true), CTX_LOCATION);
  sched.post_void_io(ctx_data{}, make_op(false), CTX_LOCATION);
  sched.run(4);

  EXPECT_EQ(0, mismatches);
  EXPECT_GT(threads.size(), 1U);
}

TEST(cancel, query_router_reports_timeout_and_cancellation) {
  auto sched = ctx::scheduler<ctx_data>{};
  auto qr = net::query_router<ctx_exec>{ctx_exec{sched.runner_.ios(), sched}};
  qr.route("GET", "/wait", [](net::route_request const& req, bool) {
    if (req.target().contains("timeout")) {
      ctx::set_timeout(10ms);
    }
    for (auto i = 0; i != 1000; ++i) {
      ctx::throw_if_cancelled();
      std::this_thread::sleep_for(1ms);
    }
    auto res = net::web_server::string_res_t{http::status::ok, 11};
    res.body() = "done";
    return net::reply{std::move(res)};
  });
  qr.route("GET", "/fast", [](net::route_request const&, bool) {
    ctx::throw_if_cancelled();
    auto res = net::web_server::string_res_t{http::status::ok, 11};
    res.body() = "done";
    return net::reply{std::move(res)};
  });

  auto responses = std::map<std::string, std::pair<unsigned, std::string>>{};
  auto const request = [&](std::string const& target,
                           std::shared_ptr<std::atomic_bool const> closed) {
    auto cb = net::web_server::http_res_cb_t{
        [&, target](net::web_server::http_res_t&& res) {
          auto const& str = std::get<net::web_server::string_res_t>(res);
          responses[target] = {str.result_int(), str.body()};
        }};
    cb.connection_closed_ = std::move(closed);
    qr(net::web_server::http_req_t{http::verb::get, target, 11}, std::move(cb),
       false);
  };
  request("/wait?timeout", nullptr);
  request("/wait?closed", std::make_shared<std::atomic_bool>(true));
  request("/fast", nullptr);
  sched.run(2);

  using result_t = std::pair<unsigned, std::string>;
  EXPECT_EQ((result_t{500U, R"({"error":"timeout"})"}),
            responses.at("/wait?timeout"));
  EXPECT_EQ((result_t{500U, R"({"error":"cancelled"})"}),
            responses.at("/wait?closed"));
  EXPECT_EQ((result_t{200U, "done"}), responses.at("/fast"));
}

TEST(cancel, web_server_flags_closed_connection) {
  auto ioc = boost::asio::io_context{};
  auto const port = [&]() {
    auto a = boost::asio::ip::tcp::acceptor{
        ioc, {boost::asio::ip::make_address("127.0.0.1"), 0}};
    return a.local_endpoint().port();
  }();

  auto s = net::web_server{ioc};
  auto pending = std::optional<net::web_server::http_res_cb_t>{};
  s.on_http_request([&](net::web_server::http_req_t,
                        net::web_server::http_res_cb_t cb,
                        bool) { pending = std::move(cb); });
  auto ec = boost::system::error_code{};
  s.init("127.0.0.1", std::to_string(port), ec);
  ASSERT_FALSE(ec) << ec.message();
  s.run();

  auto const run_until = [&](auto&& done) {
    auto const deadline = std::chrono::steady_clock::now() + 5s;
    while (!done() && std::chrono::steady_clock::now() < deadline) {
      ioc.run_for(10ms);
      ioc.restart();
    }
    return done();
  };

  auto client = boost::asio::ip::tcp::socket{ioc};
  client.connect({boost::asio::ip::make_address("127.0.0.1"), port});
  boost::asio::write(client, boost::asio::buffer(std::string_view{
                                 "GET /x HTTP/1.1\r\nHost: x\r\n\r\n"}));

  ASSERT_TRUE(run_until([&]() { return pending.has_value(); }));
  ASSERT_NE(nullptr, pending->connection_closed_);
  EXPECT_FALSE(pending->connection_closed_->load());

  client.close();
  EXPECT_TRUE(run_until([&]() { return pending->connection_closed_->load(); }));

  s.stop();
}
