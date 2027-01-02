#include "./http_test_server.h"

#include "boost/asio/co_spawn.hpp"
#include "boost/asio/detached.hpp"
#include "boost/asio/use_awaitable.hpp"
#include "boost/beast/core/flat_buffer.hpp"
#include "boost/beast/http/read.hpp"
#include "boost/beast/http/write.hpp"

#include "fmt/format.h"

namespace http = boost::beast::http;

namespace motis::test {

http_test_server::http_test_server(boost::asio::io_context& ioc,
                                   handler_t handler)
    : acceptor_{ioc, {boost::asio::ip::make_address("127.0.0.1"), 0U}},
      handler_{std::move(handler)},
      alive_{std::make_shared<bool>(true)},
      port_{acceptor_.local_endpoint().port()} {
  boost::asio::co_spawn(
      ioc, [this]() { return accept_loop(); }, boost::asio::detached);
}

http_test_server::~http_test_server() { *alive_ = false; }

std::string http_test_server::url(std::string_view const path) const {
  return fmt::format("http://127.0.0.1:{}/{}", port_, path);
}

void http_test_server::stop() {
  auto ec = boost::system::error_code{};
  acceptor_.close(ec);
}

http_test_server::response_t http_test_server::make_response(
    request_t const& req,
    http::status const status,
    std::string body,
    std::vector<std::pair<http::field, std::string>> const& headers) {
  auto res = response_t{status, req.version()};
  res.keep_alive(false);
  for (auto const& [k, v] : headers) {
    res.set(k, v);
  }
  res.body() = std::move(body);
  res.prepare_payload();
  return res;
}

boost::asio::awaitable<void> http_test_server::accept_loop() {
  auto const alive = alive_;
  while (*alive && acceptor_.is_open()) {
    try {
      auto socket = co_await acceptor_.async_accept(boost::asio::use_awaitable);
      if (!*alive) {
        co_return;
      }
      co_await serve(std::move(socket));
    } catch (std::exception const&) {
      co_return;  // acceptor closed
    }
  }
}

boost::asio::awaitable<void> http_test_server::serve(
    boost::asio::ip::tcp::socket socket) {
  try {
    auto buf = boost::beast::flat_buffer{};
    auto req = request_t{};
    co_await http::async_read(socket, buf, req, boost::asio::use_awaitable);
    requests_.push_back(req);
    auto res = handler_(req);
    co_await http::async_write(socket, res, boost::asio::use_awaitable);
    auto ec = boost::system::error_code{};
    socket.shutdown(boost::asio::ip::tcp::socket::shutdown_send, ec);
  } catch (std::exception const&) {
  }
}

}  // namespace motis::test
