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

int crop(int ac, char** av) {
  try {
    auto input = fs::path{"data"};
    auto output = fs::path{};
    auto boxes = std::vector<std::string>{};
    auto start = std::string{};
    auto end = std::string{};
    auto opts = crop_options{};
    auto desc = po::options_description{"Crop Options"};
    add_data_path_opt(desc, input);
    add_help_opt(desc);
    desc.add_options()  //
        ("out,o", po::value(&output), "New or empty output directory")  //
        ("box,b", po::value(&boxes)->composing(),
         "minLat,minLon,maxLat,maxLon (repeatable)")  //
        ("buffer", po::value(&opts.buffer_m_), "Box expansion in metres")  //
        ("start", po::value(&start),
         "Start of service-day filter (ISO time)")  //
        ("end", po::value(&end), "End of service-day filter (ISO time)");
    auto const vm = parse_opt(ac, av, desc);
    if (vm.count("help") != 0U) {
      std::cout << desc << '\n';
      return 0;
    }
    utl::verify(!output.empty() && !boxes.empty(),
                "specify an output directory and at least one box");
    utl::verify(!fs::exists(output) ||
                    (fs::is_directory(output) && fs::is_empty(output)),
                "output must be a new or empty directory: {}", output.string());
    for (auto const& box : boxes) {
      opts.boxes_.push_back(parse_crop_box(box));
    }
    opts.window_ = parse_crop_window(
        vm.count("start") ? std::optional<std::string_view>{start}
                          : std::nullopt,
        vm.count("end") ? std::optional<std::string_view>{end} : std::nullopt);
    auto const [key, version] = n_version();
    auto const meta = read_hashes(input, "tt");
    utl::verify(
        meta.contains(key) && meta.at(key) == version,
        "input timetable metadata is missing or incompatible; re-run import");
    auto const full = nigiri::timetable::read(input / "tt.bin");
    auto stats = crop_stats{};
    auto const tt = crop(*full, opts, &stats);
    fs::create_directories(output / "adr");
    fs::create_directories(output / "meta");
    auto const write = [&](char const* name, std::string_view bytes) {
      auto file = std::ofstream{};
      file.exceptions(std::ios::badbit | std::ios::failbit);
      file.open(output / name, std::ios::binary);
      file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      file.close();
    };
    auto const write_extract = [&](char const* name, auto const& value) {
      auto const bytes = serialize_extract(value);
      write(name, {reinterpret_cast<char const*>(bytes.data()), bytes.size()});
    };
    write_extract("tt.bin", tt);
    write_extract("tags.bin",
                  crop_tags(*tag_lookup::read(input / "tags.bin"), tt));
    emit_crop_metadata_and_geocoding(tt, input / "adr", write);
    fmt::println(
        "Locations: {} -> {}; routes: {} -> {}; transports: {} -> {}; "
        "trips: {} -> {}; stop times: {}; tt.bin: {} -> {} bytes",
        full->n_locations(), tt.n_locations(), full->n_routes(), tt.n_routes(),
        full->transport_route_.size(), tt.transport_route_.size(),
        full->n_trips(), tt.n_trips(), stats.stop_times_,
        fs::file_size(input / "tt.bin"), fs::file_size(output / "tt.bin"));
    fmt::println("Forward geocoder: {} + {} bytes",
                 fs::file_size(output / "adr" / "t_ext.bin"),
                 fs::file_size(output / "adr" / "location_extra_place.bin"));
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
