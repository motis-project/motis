#include "motis/crop_output.h"

#include "adr/adr.h"
#include "adr/area_database.h"
#include "adr/typeahead.h"

#include "cista/free_self_allocated.h"
#include "utl/raii.h"

#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#include "motis/adr_extend_tt.h"
#include "motis/hashes.h"
#include "motis/serialize_extract.h"

namespace motis {
namespace fs = std::filesystem;

bool has_crop_geocoding(fs::path const& data_path) {
  auto const dir = data_path / "adr";
  return fs::exists(dir / "t.bin") || fs::exists(dir / "t_ext.bin");
}

tag_lookup crop_tags(tag_lookup const& tags, nigiri::timetable const& tt) {
  auto used = std::vector<bool>(tags.src_to_tag_.size());
  auto const mark_used = [&](nigiri::source_idx_t const src) {
    if (src != nigiri::source_idx_t::invalid() && to_idx(src) < used.size()) {
      used[to_idx(src)] = true;
    }
  };
  for (auto const src : tt.locations_.src_) {
    mark_used(src);
  }
  for (auto const src : tt.trip_id_src_) {
    mark_used(src);
  }
  // Source indices must stay stable, so dropped feeds keep an empty tag.
  auto cropped_tags = tag_lookup{};
  for (auto src = nigiri::source_idx_t{0U}; src != tags.src_to_tag_.size();
       ++src) {
    auto const tag = used[to_idx(src)] ? tags.get_tag(src) : "";
    cropped_tags.src_to_tag_.emplace_back(tag);
    if (!tag.empty()) {
      cropped_tags.tag_to_src_.emplace(std::string{tag}, src);
    }
  }
  return cropped_tags;
}

void emit_crop_output(
    nigiri::timetable const& tt,
    tag_lookup const& tags,
    std::optional<fs::path> const& base_geocoding_dir,
    std::function<void(char const*, std::string_view)> const& emit) {
  auto const emit_serialized = [&](char const* name, auto const& value) {
    auto const bytes = serialize_extract(value);
    emit(name, std::string_view{reinterpret_cast<char const*>(bytes.data()),
                                bytes.size()});
  };
  emit_serialized("tt.bin", tt);
  emit_serialized("tags.bin", crop_tags(tags, tt));

  auto const has_base =
      base_geocoding_dir && fs::exists(*base_geocoding_dir / "t.bin");
  auto areas =
      has_base
          ? std::optional<adr::area_database>{std::in_place,
                                              *base_geocoding_dir,
                                              cista::mmap::protection::READ}
          : std::nullopt;
  auto index = has_base ? adr::read(*base_geocoding_dir / "t.bin")
                        : cista::wrapped<adr::typeahead>{
                              cista::raw::make_unique<adr::typeahead>()};
  auto const free_base_index = utl::finally{[&] {
    if (has_base) {
      cista::free_self_allocated(index.get());
    }
  }};
  auto mapping = adr_ext{};
  if (tt.n_locations() > nigiri::kNSpecialStations) {
    mapping = adr_extend_tt(tt, areas ? &*areas : nullptr, *index);
  } else {
    mapping.location_place_.resize(tt.n_locations(),
                                   adr_extra_place_idx_t::invalid());
    if (!has_base) {
      index->build_ngram_index();
    }
  }
  emit("meta/tt.json", to_str(meta_t{n_version()}));
  emit_serialized("adr/t_ext.bin", *index);
  emit_serialized("adr/location_extra_place.bin", mapping);
  emit("meta/adr.json", to_str(meta_t{adr_version()}));
  emit("meta/adr_extend.json",
       to_str(meta_t{adr_version(), adr_ext_version()}));
}

}  // namespace motis
