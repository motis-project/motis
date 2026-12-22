#include "motis/crop_files.h"

#include <optional>

#include "adr/adr.h"
#include "adr/area_database.h"
#include "adr/typeahead.h"

#include "cista/free_self_allocated.h"
#include "cista/io.h"
#include "cista/serialization.h"
#include "utl/raii.h"

#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

#include "motis/adr_extend_tt.h"
#include "motis/hashes.h"

namespace motis {
namespace fs = std::filesystem;

bool has_crop_geocoding(fs::path const& data_path) {
  auto const dir = data_path / "adr";
  return fs::exists(dir / "t.bin") || fs::exists(dir / "t_ext.bin");
}

void emit_crop_metadata_and_geocoding(
    nigiri::timetable const& tt,
    fs::path const& data_path,
    std::function<void(char const*, std::string_view)> const& emit) {
  auto const dir = data_path / "adr";
  auto const has_base = fs::exists(dir / "t.bin");
  auto areas =
      has_base
          ? std::optional<adr::area_database>{std::in_place, dir,
                                              cista::mmap::protection::READ}
          : std::nullopt;
  auto index = has_base ? adr::read(dir / "t.bin")
                        : cista::wrapped<adr::typeahead>{
                              cista::raw::make_unique<adr::typeahead>()};
  auto const cleanup = utl::finally{[&] {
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
  auto const serialize = [&](char const* name, auto& value) {
    auto const bytes = cista::serialize<cista::kDefaultMode>(value);
    emit(name, {reinterpret_cast<char const*>(bytes.data()), bytes.size()});
  };
  emit("meta/tt.json", to_str(meta_t{n_version()}));
  serialize("adr/t_ext.bin", *index);
  serialize("adr/location_extra_place.bin", mapping);
  emit("meta/adr.json", to_str(meta_t{adr_version()}));
  emit("meta/adr_extend.json",
       to_str(meta_t{adr_version(), adr_ext_version()}));
}

}  // namespace motis
