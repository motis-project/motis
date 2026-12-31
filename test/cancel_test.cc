#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "boost/asio/ip/tcp.hpp"
#include "boost/asio/write.hpp"

#include "boost/beast/core/flat_buffer.hpp"
#include "boost/beast/http.hpp"

#include "fmt/format.h"

#include "utl/raii.h"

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
  EXPECT_EQ(nullptr, ctx::get_cancel_conditions());
  ctx::set_timeout(0s);
  ctx::cancel_when([]() { return true; });
  auto const timeout = ctx::timeout{0s};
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

TEST(cancel, scoped_timeout_restores_previous) {
  auto reasons = std::vector<std::string>{};
  run_in_operation([&]() {
    try {
      auto const timeout = ctx::timeout{0s};
      reasons.push_back(cancel_reason());
      ctx::throw_if_cancelled();
    } catch (ctx::cancelled_exception const&) {
      reasons.push_back(cancel_reason());
    }
    ctx::set_timeout(0s);
    {
      auto const timeout = ctx::timeout{1h};
      reasons.push_back(cancel_reason());
    }
    reasons.push_back(cancel_reason());
  });
  EXPECT_EQ((std::vector<std::string>{"timeout", "", "timeout", "timeout"}),
            reasons);
}

TEST(cancel, cancel_when) {
  auto is_cancelled = false;
  auto reasons = std::vector<std::string>{};
  run_in_operation([&]() {
    ctx::cancel_when([&]() { return is_cancelled; });
    reasons.push_back(cancel_reason());
    is_cancelled = true;
    reasons.push_back(cancel_reason());
  });
  EXPECT_EQ((std::vector<std::string>{"", "cancelled"}), reasons);
}

TEST(cancel, child_operations_inherit_conditions) {
  auto child_reason = std::string{};
  run_in_operation([&]() {
    ctx::set_timeout(0s);
    child_reason =
        ctx_call(ctx_data{}, []() { return cancel_reason(); })->val();
  });
  EXPECT_EQ("timeout", child_reason);
}

TEST(cancel, every_operation_starts_without_conditions) {
  auto sched = ctx::scheduler<ctx_data>{};
  auto first = std::string{};
  auto second = std::string{};
  auto conditions_set_between_operations = true;
  sched.post_void_io(
      ctx_data{},
      [&]() {
        ctx::set_timeout(0s);
        ctx::cancel_when([]() { return true; });
        first = cancel_reason();
        // the next request arrives through the io context, as with net
        boost::asio::post(sched.runner_.ios(), [&]() {
          sched.runner_.post_high_prio([&]() {
            conditions_set_between_operations =
                ctx::get_cancel_conditions() != nullptr;
          });
          sched.post_void_io(
              ctx_data{}, [&]() { second = cancel_reason(); }, CTX_LOCATION);
        });
      },
      CTX_LOCATION);
  sched.run(1);
  EXPECT_EQ("cancelled", first);
  EXPECT_EQ("", second);
  EXPECT_FALSE(conditions_set_between_operations);
}

TEST(cancel, conditions_follow_operation_across_threads) {
  auto sched = ctx::scheduler<ctx_data>{};
  auto mutex = std::mutex{};
  auto threads = std::set<std::thread::id>{};
  auto mismatches = std::atomic_int{0};

  auto const make_op = [&](bool const is_cancelled) {
    return [&, is_cancelled]() {
      ctx::cancel_when([is_cancelled]() { return is_cancelled; });
      for (auto i = 0; i != 200; ++i) {
        ctx_call(ctx_data{}, []() {
          std::this_thread::sleep_for(50us);  // lets other threads resume us
          return 0;
        })->val();
        {
          auto const lock = std::scoped_lock{mutex};
          threads.insert(std::this_thread::get_id());
        }
        if ((cancel_reason() == "cancelled") != is_cancelled) {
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
  auto qr =
      net::query_router<ctx_exec>{ctx_exec{sched.runner_.ios(), sched, 1h}};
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
                           std::function<bool()> is_closed) {
    auto cb = net::web_server::http_res_cb_t{
        [&, target](net::web_server::http_res_t&& res) {
          auto const& str = std::get<net::web_server::string_res_t>(res);
          responses[target] = {str.result_int(), str.body()};
        }};
    cb.is_connection_closed_ = std::move(is_closed);
    qr(net::web_server::http_req_t{http::verb::get, target, 11}, std::move(cb),
       false);
  };
  request("/wait?timeout", nullptr);
  request("/wait?closed", []() { return true; });
  request("/fast", nullptr);
  sched.run(2);

  using result_t = std::pair<unsigned, std::string>;
  EXPECT_EQ((result_t{500U, R"({"error":"timeout"})"}),
            responses.at("/wait?timeout"));
  EXPECT_EQ((result_t{500U, R"({"error":"cancelled"})"}),
            responses.at("/wait?closed"));
  EXPECT_EQ((result_t{200U, "done"}), responses.at("/fast"));
}

TEST(cancel, request_timeout_applies_to_every_request_and_is_never_extended) {
  auto sched = ctx::scheduler<ctx_data>{};
  auto qr =
      net::query_router<ctx_exec>{ctx_exec{sched.runner_.ios(), sched, 10ms}};
  qr.route("GET", "/wait", [](net::route_request const&, bool) {
    ctx::set_timeout(1h);
    for (auto i = 0; i != 1000; ++i) {
      ctx::throw_if_cancelled();
      std::this_thread::sleep_for(1ms);
    }
    auto res = net::web_server::string_res_t{http::status::ok, 11};
    res.body() = "done";
    return net::reply{std::move(res)};
  });

  auto mutex = std::mutex{};
  auto responses = std::vector<std::pair<unsigned, std::string>>{};
  for (auto i = 0; i != 2; ++i) {
    qr(
        net::web_server::http_req_t{http::verb::get, "/wait", 11},
        [&](net::web_server::http_res_t&& res) {
          auto const& str = std::get<net::web_server::string_res_t>(res);
          auto const lock = std::scoped_lock{mutex};
          responses.emplace_back(str.result_int(), str.body());
        },
        false);
  }
  sched.run(2);

  using result_t = std::pair<unsigned, std::string>;
  EXPECT_EQ((std::vector<result_t>(2U, {500U, R"({"error":"timeout"})"})),
            responses);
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
  ASSERT_TRUE(pending->is_connection_closed_);
  EXPECT_FALSE(pending->is_connection_closed_());

  client.close();
  EXPECT_TRUE(run_until([&]() { return pending->is_connection_closed_(); }));

  s.stop();
}

TEST(cancel, many_requests_with_disconnecting_clients) {
  using boost::asio::ip::tcp;
  constexpr auto const kClients = 16U;
  constexpr auto const kRequestsPerClient = 50U;
  constexpr auto const kPipelined = 20U;  // more than net queues

  auto sched = ctx::scheduler<ctx_data>{};
  auto& ioc = sched.runner_.ios();
  auto const address = boost::asio::ip::make_address("127.0.0.1");
  auto const port = tcp::acceptor{ioc, {address, 0}}.local_endpoint().port();

  auto n_cancelled = std::atomic_uint{0U};
  auto n_running = std::atomic_int{0};
  auto qr = net::query_router<ctx_exec>{ctx_exec{ioc, sched, 1h}};
  qr.route("GET", "/", [&](net::route_request const& req, bool) {
    ++n_running;
    auto const on_exit = utl::make_finally([&]() { --n_running; });
    try {
      if (req.target().contains("timeout")) {
        ctx::set_timeout(1ms);
      }
      auto const n_steps = req.target().contains("fast") ? 1 : 2000;
      for (auto i = 0; i != n_steps; ++i) {
        ctx_call(ctx_data{}, []() {
          ctx::throw_if_cancelled();
          std::this_thread::sleep_for(50us);
          return 0;
        })->val();
      }
    } catch (ctx::cancelled_exception const& e) {
      n_cancelled += std::string_view{e.what()} == "cancelled" ? 1U : 0U;
      throw;
    }
    auto res = net::web_server::string_res_t{http::status::ok, req.version()};
    res.body() = req.target();
    res.keep_alive(req.keep_alive());
    res.prepare_payload();
    return net::reply{std::move(res)};
  });

  auto s = net::web_server{ioc};
  s.on_http_request(std::ref(qr));
  auto ec = boost::system::error_code{};
  s.init("127.0.0.1", std::to_string(port), ec);
  ASSERT_FALSE(ec) << ec.message();
  s.run();
  auto server = std::thread{[&]() { sched.run(4U); }};

  auto n_wrong = std::atomic_uint{0U};
  auto const run_client = [&](unsigned const client) {
    auto client_ioc = boost::asio::io_context{};
    for (auto i = 0U; i != kRequestsPerClient; ++i) {
      auto socket = tcp::socket{client_ioc};
      socket.connect({address, port});
      auto buffer = boost::beast::flat_buffer{};

      auto const send = [&](std::string const& target) {
        http::write(socket, http::request<http::empty_body>{http::verb::get,
                                                            target, 11});
      };
      auto const expect = [&](http::status const status,
                              std::string_view const body) {
        auto res = http::response<http::string_body>{};
        http::read(socket, buffer, res);
        n_wrong += res.result() != status || res.body() != body ? 1U : 0U;
      };

      switch ((client + i) % 6U) {
        case 0U:
          for (auto j = 0U; j != 3U; ++j) {
            auto const target = fmt::format("/fast/{}/{}/{}", client, i, j);
            send(target);
            expect(http::status::ok, target);
          }
          break;
        case 1U:
          for (auto j = 0U; j != kPipelined; ++j) {
            send(fmt::format("/fast/{}", j));
          }
          for (auto j = 0U; i % 2U == 0U && j != kPipelined; ++j) {
            expect(http::status::ok, fmt::format("/fast/{}", j));
          }
          break;
        case 2U:
          send("/timeout");
          expect(http::status::internal_server_error, R"({"error":"timeout"})");
          break;
        case 3U:
          send("/slow");
          std::this_thread::sleep_for(std::chrono::microseconds{i * 100U});
          break;
        case 4U:
          send("/slow");
          send("/fast");
          socket.set_option(boost::asio::socket_base::linger{true, 0});
          break;
        case 5U:
          boost::asio::write(socket, boost::asio::buffer(std::string_view{
                                         "GET /fast HTTP/1.1\r\nHo"}));
          break;
      }
    }
  };
  auto clients = std::vector<std::thread>{};
  for (auto client = 0U; client != kClients; ++client) {
    clients.emplace_back(run_client, client);
  }
  for (auto& client : clients) {
    client.join();
  }
  auto const deadline = std::chrono::steady_clock::now() + 10s;
  while (n_running != 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }

  boost::asio::post(ioc, [&]() {
    s.stop();
    sched.runner_.stop();
  });
  server.join();

  EXPECT_EQ(0, n_running);
  EXPECT_EQ(0U, n_wrong);
  EXPECT_GT(n_cancelled, 0U);
}
