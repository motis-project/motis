#include "motis/endpoints/extract.h"

#include <memory>

#include "boost/beast/http/field.hpp"
#include "boost/url/url_view.hpp"

#include "miniz.h"

#include "net/too_many_exception.h"
#include "net/web_server/responses.h"

#include "utl/raii.h"
#include "utl/verify.h"

#include "nigiri/timetable.h"

#include "motis/crop.h"
#include "motis/crop_files.h"
#include "motis/serialize_extract.h"
#include "motis/tag_lookup.h"

namespace motis::ep {
namespace {

enum class extract_format { kAuto, kTimetable, kZip };

std::pair<crop_options, extract_format> parse_extract_request(
    boost::urls::url_view const& url, unsigned const max_boxes) {
  auto mins = std::vector<std::string>{};
  auto maxes = std::vector<std::string>{};
  auto start = std::optional<std::string>{};
  auto end = std::optional<std::string>{};
  auto format_param = std::optional<std::string>{};
  auto const set_once = [](auto& target, auto const& value) {
    if (target) {
      throw net::bad_request_exception{"duplicate extract parameter"};
    }
    target = value;
  };
  for (auto const param : url.params()) {
    if (param.key == "min") {
      mins.push_back(param.value);
    } else if (param.key == "max") {
      maxes.push_back(param.value);
    } else if (param.key == "startTime") {
      set_once(start, param.value);
    } else if (param.key == "endTime") {
      set_once(end, param.value);
    } else if (param.key == "format") {
      set_once(format_param, param.value);
    } else {
      throw net::bad_request_exception{"unknown extract parameter: " +
                                       param.key};
    }
  }
  if (mins.empty() || mins.size() != maxes.size()) {
    throw net::bad_request_exception{
        "expected one or more matching min/max pairs"};
  }
  utl::verify<net::too_many_exception>(
      mins.size() <= max_boxes,
      "too many extract boxes: {} > {}. Merge boxes or raise "
      "'extract_max_boxes' in config.yml",
      mins.size(), max_boxes);
  auto const format = !format_param           ? extract_format::kAuto
                      : *format_param == "tt" ? extract_format::kTimetable
                      : *format_param == "zip"
                          ? extract_format::kZip
                          : throw net::bad_request_exception{
                                "expected format=tt or format=zip"};
  auto opts = crop_options{};
  try {
    for (auto i = std::size_t{0}; i != mins.size(); ++i) {
      opts.boxes_.push_back(parse_crop_box(mins[i], maxes[i]));
    }
    opts.window_ = parse_crop_window(start, end);
  } catch (std::invalid_argument const& e) {
    throw net::bad_request_exception{e.what()};
  }
  return {std::move(opts), format};
}

std::string make_zip(nigiri::timetable const& tt,
                     tag_lookup const& tags,
                     std::string_view tt_bytes) {
  auto zip = mz_zip_archive{};
  utl::verify(mz_zip_writer_init_heap(&zip, 0, 0),
              "cannot initialize extract ZIP");
  auto const close = utl::finally{[&] { mz_zip_writer_end(&zip); }};
  auto const add = [&](char const* name, std::string_view bytes) {
    utl::verify(mz_zip_writer_add_mem(&zip, name, bytes.data(), bytes.size(),
                                      MZ_NO_COMPRESSION),
                "cannot add {} to extract ZIP", name);
  };
  add("tt.bin", tt_bytes);
  auto const tag_bytes = serialize_extract(crop_tags(tags, tt));
  add("tags.bin",
      {reinterpret_cast<char const*>(tag_bytes.data()), tag_bytes.size()});
  emit_crop_metadata_and_geocoding(tt, std::nullopt, add);
  auto* raw = static_cast<void*>(nullptr);
  auto size = std::size_t{0};
  utl::verify(mz_zip_writer_finalize_heap_archive(&zip, &raw, &size),
              "cannot finalize extract ZIP");
  auto const contents =
      std::unique_ptr<void, decltype(&mz_free)>{raw, &mz_free};
  return {static_cast<char const*>(contents.get()), size};
}

}  // namespace

net::reply extract::operator()(net::route_request const& req, bool) const {
  namespace http = boost::beast::http;
  auto [opts, format] =
      parse_extract_request(boost::urls::url_view{req.target()}, max_boxes_);
  opts.max_retained_stop_times_ = max_retained_stop_times_;

  // Fail fast instead of queueing: each extract holds a rebuilt timetable and
  // its serialized copies in memory.
  if (active_extracts_->fetch_add(1U) >= max_concurrent_) {
    active_extracts_->fetch_sub(1U);
    auto res = net::string_response(
        req, R"({"error":"too many concurrent extract requests, retry later"})",
        http::status::too_many_requests);
    res.set(http::field::retry_after, "5");
    res.keep_alive(req.keep_alive());
    return res;
  }
  auto const release = utl::finally{[&] { active_extracts_->fetch_sub(1U); }};

  auto const zipped =
      format == extract_format::kZip ||
      (format == extract_format::kAuto && has_crop_geocoding(data_path_));
  auto const cropped_tt = [&] {
    try {
      return crop(tt_, opts);
    } catch (crop_budget_exceeded const& e) {
      throw net::too_many_exception{e.what()};
    }
  }();
  auto const serialized_tt = serialize_extract(cropped_tt);
  auto const tt_bytes =
      std::string_view{reinterpret_cast<char const*>(serialized_tt.data()),
                       serialized_tt.size()};
  auto res = net::web_server::string_res_t{http::status::ok, req.version()};
  res.set(http::field::content_type,
          zipped ? "application/zip" : "application/octet-stream");
  res.set(http::field::content_disposition,
          zipped ? "attachment; filename=\"motis-extract.zip\""
                 : "attachment; filename=\"tt.bin\"");
  res.keep_alive(req.keep_alive());
  res.body() =
      zipped ? make_zip(cropped_tt, tags_, tt_bytes) : std::string{tt_bytes};
  res.prepare_payload();
  return res;
}

}  // namespace motis::ep
