#include "motis/http_req.h"

#include "boost/asio/awaitable.hpp"
#include "boost/asio/cancel_after.hpp"
#include "boost/asio/co_spawn.hpp"
#include "boost/asio/io_context.hpp"
#include "boost/asio/redirect_error.hpp"
#include "boost/asio/ssl.hpp"
#include "boost/asio/use_awaitable.hpp"
#include "boost/beast/core.hpp"
#include "boost/beast/http.hpp"
#include "boost/beast/http/dynamic_body.hpp"
#include "boost/beast/ssl/ssl_stream.hpp"
#include "boost/beast/version.hpp"
#include "boost/iostreams/copy.hpp"
#include "boost/iostreams/filter/gzip.hpp"
#include "boost/iostreams/filtering_stream.hpp"
#include "boost/iostreams/filtering_streambuf.hpp"
#include "boost/url/url.hpp"

#include "utl/verify.h"

namespace motis {

namespace beast = boost::beast;
namespace http = beast::http;
namespace asio = boost::asio;
namespace ssl = asio::ssl;

constexpr auto const kConnectFallbackTimeout = std::chrono::seconds{1};

asio::awaitable<void> tcp_connect(
    beast::tcp_stream& stream,
    asio::ip::tcp::resolver::results_type const& results,
    std::chrono::seconds const timeout) {
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  auto ec = boost::system::error_code{asio::error::not_found};
  for (auto it = results.begin(); it != results.end(); ++it) {
    stream.close();
    if (std::next(it) == results.end()) {
      stream.expires_at(deadline);
    } else {
      stream.expires_after(kConnectFallbackTimeout);
    }
    co_await stream.async_connect(
        it->endpoint(), asio::redirect_error(asio::use_awaitable, ec));
    if (!ec) {
      stream.expires_at(deadline);
      co_return;
    }
  }
  throw boost::system::system_error{ec};
}

template <typename Stream>
asio::awaitable<http_response> req(
    Stream&&,
    boost::urls::url const&,
    std::map<std::string, std::string> const&,
    std::optional<std::string> const& body = std::nullopt);

asio::awaitable<http_response> req_no_tls(
    boost::urls::url const& url,
    std::map<std::string, std::string> const& headers,
    std::optional<std::string> const& body,
    std::chrono::seconds const timeout,
    std::optional<proxy> const& proxy) {
  auto executor = co_await asio::this_coro::executor;
  auto resolver = asio::ip::tcp::resolver{executor};
  auto stream = beast::tcp_stream{executor};

  auto const host = proxy ? proxy->host_ : url.host();
  auto const port =
      proxy ? proxy->port_ : std::string{url.has_port() ? url.port() : "80"};
  auto const results = co_await resolver.async_resolve(
      host, port, asio::cancel_after(timeout, asio::use_awaitable));

  co_await tcp_connect(stream, results, timeout);
  co_return co_await req(std::move(stream), url, headers, body);
}

asio::awaitable<http_response> req_tls(
    boost::urls::url const& url,
    std::map<std::string, std::string> const& headers,
    std::optional<std::string> const& body,
    std::chrono::seconds const timeout,
    std::optional<proxy> const& proxy) {
  auto ssl_ctx = ssl::context{ssl::context::tls_client};
  ssl_ctx.set_default_verify_paths();
  ssl_ctx.set_verify_mode(ssl::verify_none);
  ssl_ctx.set_options(ssl::context::default_workarounds |
                      ssl::context::single_dh_use);

  auto executor = co_await asio::this_coro::executor;
  auto resolver = asio::ip::tcp::resolver{executor};
  auto stream = ssl::stream<beast::tcp_stream>{executor, ssl_ctx};

  auto const target_port = std::string{url.has_port() ? url.port() : "443"};
  auto const target_host = url.host();

  auto const results = co_await resolver.async_resolve(
      proxy ? proxy->host_ : target_host, proxy ? proxy->port_ : target_port,
      asio::cancel_after(timeout, asio::use_awaitable));

  co_await tcp_connect(stream.next_layer(), results, timeout);

  if (proxy && proxy->use_connect_) {
    co_await http_CONNECT(stream, url, proxy);
  }

  if (!SSL_set_tlsext_host_name(stream.native_handle(),
                                const_cast<char*>(target_host.c_str()))) {
    throw boost::system::system_error{
        {static_cast<int>(::ERR_get_error()), asio::error::get_ssl_category()}};
  }

  co_await stream.async_handshake(ssl::stream_base::client);
  co_return co_await req(std::move(stream), url, headers, body);
}

template <typename Stream>
asio::awaitable<http_response> req(
    Stream&& stream,
    boost::urls::url const& url,
    std::map<std::string, std::string> const& headers,
    std::optional<std::string> const& body) {
  auto req = http::request<http::string_body>{
      body ? http::verb::post : http::verb::get, url.encoded_target(), 11};
  req.set(http::field::host, url.host());
  req.set(http::field::user_agent, BOOST_BEAST_VERSION_STRING);
  req.set(http::field::accept_encoding, "gzip");
  for (auto const& [k, v] : headers) {
    req.set(k, v);
  }

  if (body) {
    req.body() = *body;
    req.prepare_payload();
  }

  co_await http::async_write(stream, req);

  auto p = http::response_parser<http::dynamic_body>{};
  p.eager(true);
  p.body_limit(kBodySizeLimit);

  auto buffer = beast::flat_buffer{};
  co_await http::async_read(stream, buffer, p);

  auto ec = beast::error_code{};
  beast::get_lowest_layer(stream).socket().shutdown(
      asio::ip::tcp::socket::shutdown_both, ec);
  co_return p.release();
}

asio::awaitable<http::response<http::dynamic_body>> http_GET(
    boost::urls::url url,
    std::map<std::string, std::string> const& headers,
    std::chrono::seconds const timeout,
    std::optional<proxy> const& proxy) {
  auto n_redirects = 0U;
  auto next_url = url;
  while (n_redirects < 3U) {
    auto const use_tls = next_url.scheme_id() == boost::urls::scheme::https;
    auto const res = co_await (
        use_tls ? req_tls(next_url, headers, std::nullopt, timeout, proxy)
                : req_no_tls(next_url, headers, std::nullopt, timeout, proxy));
    if (is_followable_redirect(res.base().result_int()) &&
        !res.base()[http::field::location].empty()) {
      next_url = boost::urls::url{res.base()[http::field::location]};
      ++n_redirects;
      continue;
    } else {
      co_return res;
    }
  }
  throw utl::fail(R"(too many redirects: "{}", latest="{}")",
                  fmt::streamed(url), fmt::streamed(next_url));
}

asio::awaitable<http::response<http::dynamic_body>> http_POST(
    boost::urls::url url,
    std::map<std::string, std::string> const& headers,
    std::string const& body,
    std::chrono::seconds timeout,
    std::optional<proxy> const& proxy) {
  auto n_redirects = 0U;
  auto next_url = url;
  while (n_redirects < 3U) {
    auto const use_tls = next_url.scheme_id() == boost::urls::scheme::https;
    auto const res = co_await (
        use_tls ? req_tls(next_url, headers, body, timeout, proxy)
                : req_no_tls(next_url, headers, body, timeout, proxy));
    if (is_followable_redirect(res.base().result_int()) &&
        !res.base()[http::field::location].empty()) {
      next_url = boost::urls::url{res.base()[http::field::location]};
      ++n_redirects;
      continue;
    } else {
      co_return res;
    }
  }
  throw utl::fail(R"(too many redirects: "{}", latest="{}")",
                  fmt::streamed(url), fmt::streamed(next_url));
}

bool is_followable_redirect(unsigned const status_code) {
  switch (status_code) {
    case 301:
    case 302:
    case 303:
    case 307:
    case 308: return true;
    default: return false;
  }
}

std::string decode_http_body(std::string body,
                             std::string_view const content_encoding) {
  if (content_encoding == "gzip") {
    auto const src = boost::iostreams::array_source{body.data(), body.size()};
    auto is = boost::iostreams::filtering_istream{};
    auto os = std::stringstream{};
    is.push(boost::iostreams::gzip_decompressor{});
    is.push(src);
    boost::iostreams::copy(is, os);
    return os.str();
  }
  return body;
}

std::string get_http_body(http_response const& res) {
  return decode_http_body(beast::buffers_to_string(res.body().data()),
                          res[http::field::content_encoding]);
}

}  // namespace motis
