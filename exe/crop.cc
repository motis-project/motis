#include <filesystem>
#include <fstream>
#include <iostream>

#include "fmt/format.h"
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

void write_crop_output(fs::path const& data_path,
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
  auto const write_extract = [&](char const* name, auto const& value) {
    auto const bytes = serialize_extract(value);
    write_file(name,
               {reinterpret_cast<char const*>(bytes.data()), bytes.size()});
  };
  write_extract("tt.bin", cropped_tt);
  write_extract("tags.bin", crop_tags(*tag_lookup::read(data_path / "tags.bin"),
                                      cropped_tt));
  emit_crop_metadata_and_geocoding(cropped_tt, data_path / "adr", write_file);
}

}  // namespace

int crop(int ac, char** av) {
  try {
    auto data_path = fs::path{"data"};
    auto output_dir = fs::path{};
    auto boxes = std::vector<std::string>{};
    auto start = std::string{};
    auto end = std::string{};
    auto opts = crop_options{};
    auto desc = po::options_description{"Crop Options"};
    add_data_path_opt(desc, data_path);
    add_help_opt(desc);
    desc.add_options()  //
        ("out,o", po::value(&output_dir), "New or empty output directory")  //
        ("box,b", po::value(&boxes)->composing(),
         "minLat,minLon,maxLat,maxLon (repeatable)")  //
        ("start", po::value(&start),
         "Start of service-day filter (ISO time)")  //
        ("end", po::value(&end), "End of service-day filter (ISO time)");
    auto const vm = parse_opt(ac, av, desc);
    if (vm.count("help") != 0U) {
      std::cout << desc << '\n';
      return 0;
    }
    utl::verify(!output_dir.empty() && !boxes.empty(),
                "specify an output directory and at least one box");
    utl::verify(!fs::exists(output_dir) ||
                    (fs::is_directory(output_dir) && fs::is_empty(output_dir)),
                "output must be a new or empty directory: {}",
                output_dir.string());
    for (auto const& box : boxes) {
      opts.boxes_.push_back(parse_crop_box(box));
    }
    opts.window_ = parse_crop_window(
        vm.count("start") ? std::optional<std::string_view>{start}
                          : std::nullopt,
        vm.count("end") ? std::optional<std::string_view>{end} : std::nullopt);
    auto const [key, version] = n_version();
    auto const tt_hashes = read_hashes(data_path, "tt");
    utl::verify(
        tt_hashes.contains(key) && tt_hashes.at(key) == version,
        "input timetable metadata is missing or incompatible; re-run import");
    auto const source_tt = nigiri::timetable::read(data_path / "tt.bin");
    auto stats = crop_stats{};
    auto const cropped_tt = crop(*source_tt, opts, &stats);
    write_crop_output(data_path, output_dir, cropped_tt);
    fmt::println(
        "Locations: {} -> {}; routes: {} -> {}; transports: {} -> {}; "
        "trips: {} -> {}; stop times: {}; tt.bin: {} -> {} bytes",
        source_tt->n_locations(), cropped_tt.n_locations(),
        source_tt->n_routes(), cropped_tt.n_routes(),
        source_tt->transport_route_.size(), cropped_tt.transport_route_.size(),
        source_tt->n_trips(), cropped_tt.n_trips(), stats.stop_times_,
        fs::file_size(data_path / "tt.bin"),
        fs::file_size(output_dir / "tt.bin"));
    fmt::println(
        "Forward geocoder: {} + {} bytes",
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
    return 0;
  } catch (std::exception const& e) {
    fmt::println(stderr, "unable to crop: {}", e.what());
    return 1;
  }
}

}  // namespace motis
