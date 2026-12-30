#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "fmt/format.h"
#include "utl/lookup.h"
#include "utl/to_vec.h"
#include "utl/verify.h"

#include "nigiri/timetable.h"

#include "motis/crop.h"
#include "motis/crop_files.h"
#include "motis/hashes.h"
#include "motis/serialize_extract.h"

#include "./flags.h"

namespace motis {
namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

void write_crop_files(fs::path const& data_path,
                      fs::path const& output_dir,
                      nigiri::timetable const& cropped_tt) {
  fs::create_directories(output_dir / "adr");
  fs::create_directories(output_dir / "meta");

  auto const write_file = [&](char const* name, std::string_view bytes) {
    auto file = std::ofstream{};
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(output_dir / name, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
  };

  emit_serialized("tt.bin", cropped_tt, write_file);
  auto const tags = tag_lookup::read(data_path / "tags.bin");
  emit_serialized("tags.bin", crop_tags(*tags, cropped_tt), write_file);
  emit_crop_metadata_and_geocoding(cropped_tt, data_path / "adr", write_file);
}

void print_crop_stats(nigiri::timetable const& source,
                      nigiri::timetable const& cropped,
                      crop_stats const& stats,
                      fs::path const& data_path,
                      fs::path const& output_dir) {
  fmt::println(
      "Locations: {} -> {}; routes: {} -> {}; transports: {} -> {}; "
      "trips: {} -> {}; stop times: {}; tt.bin: {} -> {} bytes",
      source.n_locations(), cropped.n_locations(), source.n_routes(),
      cropped.n_routes(), source.transport_route_.size(),
      cropped.transport_route_.size(), source.n_trips(), cropped.n_trips(),
      stats.stop_times_, fs::file_size(data_path / "tt.bin"),
      fs::file_size(output_dir / "tt.bin"));
  fmt::println("Forward geocoder: {} + {} bytes",
               fs::file_size(output_dir / "adr" / "t_ext.bin"),
               fs::file_size(output_dir / "adr" / "location_extra_place.bin"));

  if (stats.transfer_rules_dropped_ || stats.flex_areas_dropped_ ||
      stats.fare_join_rules_dropped_) {
    fmt::println(stderr,
                 "Warning: dropped {} transfer rules, {} flex areas, and {} "
                 "fare join rules",
                 stats.transfer_rules_dropped_, stats.flex_areas_dropped_,
                 stats.fare_join_rules_dropped_);
  }
}

}  // namespace

int crop(int ac, char** av) {
  try {
    auto data_path = fs::path{"data"};
    auto output_dir = fs::path{};
    auto box_args = std::vector<std::string>{};

    auto desc = po::options_description{"Crop Options"};
    add_data_path_opt(desc, data_path);
    add_help_opt(desc);
    desc.add_options()  //
        ("out,o", po::value(&output_dir), "New or empty output directory")  //
        ("box,b", po::value(&box_args)->composing(),
         "minLat,minLon,maxLat,maxLon (repeatable)")  //
        ("start", po::value<std::string>(),
         "Start of service-day filter (ISO time)")  //
        ("end", po::value<std::string>(),
         "End of service-day filter (ISO time)");

    auto const vm = parse_opt(ac, av, desc);
    if (vm.count("help") != 0U) {
      std::cout << desc << '\n';
      return 0;
    }

    utl::verify(!output_dir.empty() && !box_args.empty(),
                "specify an output directory and at least one box");
    utl::verify(!fs::exists(output_dir) ||
                    (fs::is_directory(output_dir) && fs::is_empty(output_dir)),
                "output must be a new or empty directory: {}",
                output_dir.string());

    auto const get_time =
        [&](char const* key) -> std::optional<std::string_view> {
      if (auto const it = vm.find(key); it != vm.end()) {
        return it->second.as<std::string>();
      }
      return std::nullopt;
    };
    auto const opts = crop_options{
        .boxes_ = utl::to_vec(
            box_args, [](auto const& box) { return parse_crop_box(box); }),
        .window_ = parse_crop_window(get_time("start"), get_time("end"))};

    auto const [key, version] = n_version();
    utl::verify(
        utl::lookup(read_hashes(data_path, "tt"), key) == version,
        "input timetable metadata is missing or incompatible; re-run import");

    auto const source_tt = nigiri::timetable::read(data_path / "tt.bin");
    auto stats = crop_stats{};
    auto const cropped_tt = crop(*source_tt, opts, &stats);
    write_crop_files(data_path, output_dir, cropped_tt);
    print_crop_stats(*source_tt, cropped_tt, stats, data_path, output_dir);
    return 0;
  } catch (std::exception const& e) {
    fmt::println(stderr, "unable to crop: {}", e.what());
    return 1;
  }
}

}  // namespace motis
