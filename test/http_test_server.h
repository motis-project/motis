#pragma once

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "boost/asio/awaitable.hpp"
#include "boost/asio/io_context.hpp"
#include "boost/asio/ip/tcp.hpp"
#include "boost/beast/http/message.hpp"
#include "boost/beast/http/string_body.hpp"

namespace motis::test {

// One request per connection.
// Coroutines are defined in the .cc: GCC 13 fails to link inline coroutines
// instantiated in several translation units (-O3, "discarded section").
struct http_test_server {
  using request_t =
      boost::beast::http::request<boost::beast::http::string_body>;
  using response_t =
      boost::beast::http::response<boost::beast::http::string_body>;
  using handler_t = std::function<response_t(request_t const&)>;

  http_test_server(boost::asio::io_context&, handler_t);
  ~http_test_server();

  http_test_server(http_test_server const&) = delete;
  http_test_server& operator=(http_test_server const&) = delete;

  std::string url(std::string_view path = "") const;
  void stop();

  static response_t make_response(
      request_t const&,
      boost::beast::http::status,
      std::string body = "",
      std::vector<std::pair<boost::beast::http::field, std::string>> const&
          headers = {});

  std::vector<request_t> requests_;

private:
  boost::asio::awaitable<void> accept_loop();
  boost::asio::awaitable<void> serve(boost::asio::ip::tcp::socket);

  boost::asio::ip::tcp::acceptor acceptor_;
  handler_t handler_;
  std::shared_ptr<bool> alive_;
  unsigned short port_;
};

}  // namespace motis::test
