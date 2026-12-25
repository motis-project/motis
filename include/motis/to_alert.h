#pragma once

#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"

#include "nigiri/rt/service_alert.h"
#include "nigiri/types.h"

#include "motis-api/motis-api.h"

namespace motis {

inline api::Alert to_alert(
    nigiri::alerts const& al,
    nigiri::alert_idx_t const x,
    std::optional<std::vector<std::string>> const& lang) {
  auto const get_str = [&](nigiri::alert_str_idx_t const s) {
    return al.strings_.try_get(s).transform(
        [](std::string_view v) { return std::string{v}; });
  };
  // the entry in the first requested language, else the first (untagged) one
  auto const pick = [&](auto const& entries) {
    using entry_t = std::decay_t<decltype(entries.front())>;
    if (entries.empty()) {
      return std::optional<entry_t>{};
    }
    if (lang.has_value()) {
      for (auto const& req_lang : *lang) {
        auto const it = utl::find_if(entries, [&](entry_t const& e) {
          auto const entry_lang = al.strings_.try_get(e.language_);
          return entry_lang.has_value() && entry_lang->starts_with(req_lang);
        });
        if (it != end(entries)) {
          return std::optional{*it};
        }
      }
    }
    return std::optional{entries.front()};
  };
  auto const get_translation = [&](auto const& translations) {
    return pick(translations).and_then([&](nigiri::alert_translation const& t) {
      return get_str(t.text_);
    });
  };
  auto const image = pick(al.image_[x]);
  auto const to_time_range =
      [](nigiri::interval<nigiri::unixtime_t> const x) -> api::TimeRange {
    return {x.from_, x.to_};
  };
  return {
      .communicationPeriod_ =
          al.communication_period_[x].empty()
              ? std::nullopt
              : std::optional{utl::to_vec(al.communication_period_[x],
                                          to_time_range)},
      .impactPeriod_ =
          al.impact_period_[x].empty()
              ? std::nullopt
              : std::optional{utl::to_vec(al.impact_period_[x], to_time_range)},
      .cause_ = api::AlertCauseEnum{static_cast<int>(al.cause_[x])},
      .causeDetail_ = get_translation(al.cause_detail_[x]),
      .effect_ = api::AlertEffectEnum{static_cast<int>(al.effect_[x])},
      .effectDetail_ = get_translation(al.effect_detail_[x]),
      .url_ = get_translation(al.url_[x]),
      .headerText_ = get_translation(al.header_text_[x]).value_or(""),
      .descriptionText_ = get_translation(al.description_text_[x]).value_or(""),
      .ttsHeaderText_ = get_translation(al.tts_header_text_[x]),
      .ttsDescriptionText_ = get_translation(al.tts_description_text_[x]),
      .severityLevel_ =
          api::AlertSeverityLevelEnum{static_cast<int>(al.severity_level_[x])},
      .imageUrl_ = image.and_then(
          [&](nigiri::localized_image const& i) { return get_str(i.url_); }),
      .imageMediaType_ = image.and_then([&](nigiri::localized_image const& i) {
        return get_str(i.media_type_);
      }),
      .imageAlternativeText_ = get_translation(al.image_alternative_text_[x])};
}

}  // namespace motis
