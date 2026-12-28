#include "gtest/gtest.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fmt/format.h"

#include "adr/area_database.h"
#include "adr/typeahead.h"

#include "osm/assembler/assembler_types.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/import_context.h"
#include "nigiri/loader/init_finish.h"
#include "nigiri/timetable.h"

#include "motis/adr_extend_tt.h"

namespace n = nigiri;
using namespace motis;
using namespace date;

struct test_stop {
  unsigned feed_;
  std::string_view name_;
  double pos_;  // in meters
  bool has_trains_{false};
};

// Admin area `name` around all test stops of get_places().
void add_test_area(adr::typeahead& t,
                   adr::area_database& area_db,
                   std::string_view name) {
  auto const area_idx = adr::area_idx_t{t.area_admin_level_.size()};
  auto const str_idx = adr::string_idx_t{t.strings_.size()};
  t.strings_.emplace_back(name);
  t.area_names_.emplace_back(std::initializer_list<adr::string_idx_t>{str_idx});
  t.area_name_lang_.emplace_back(
      std::initializer_list<adr::language_idx_t>{adr::kDefaultLang});
  t.area_population_.emplace_back(adr::population{0U});
  t.area_timezone_.emplace_back(adr::timezone_idx_t::invalid());
  t.area_country_code_.emplace_back(adr::kNoCountryCode);
  t.area_admin_level_.emplace_back(adr::admin_level_t{8U});

  auto area = osm::polygon_area{0};
  auto& part = area.area_.emplace_back();
  auto id = osm::object_id_type{0};
  for (auto const& [lat, lng] :
       {std::pair{49.9, 8.9}, std::pair{49.9, 9.1}, std::pair{50.1, 9.1},
        std::pair{50.1, 8.9}, std::pair{49.9, 8.9}}) {
    part.area_part_.push_back(osm::node_ref{
        ++id, geo::fixed_latlng::from_latlng(geo::latlng{lat, lng})});
  }
  part.offsets_ = {0};
  area.valid_ = true;
  area_db.add_area(area_idx, area);
}

std::vector<adr_extra_place_idx_t> get_places(
    std::vector<test_stop> const& stops,
    std::optional<std::string_view> const area_name = std::nullopt) {
  constexpr auto const kMetersPerDegree = 111'194.9;

  auto n_feeds = 0U;
  for (auto const& s : stops) {
    n_feeds = std::max(n_feeds, s.feed_ + 1U);
  }

  auto tt = n::timetable{};
  tt.date_range_ = {sys_days{2026_y / January / 1},
                    sys_days{2026_y / January / 2}};
  auto ctx = n::loader::import_context{tt};
  n::loader::register_special_stations(tt, ctx);

  for (auto feed = 0U; feed != n_feeds; ++feed) {
    auto stops_txt = fmt::format(
        "stop_id,stop_name,stop_lat,stop_lon\nEND,End,{},9.0\n", 10 + feed);
    auto stop_times_txt = std::string{
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "TRAIN,12:00:00,12:00:00,END,100\n"
        "BUS,12:00:00,12:00:00,END,100\n"};
    for (auto i = 0U; i != stops.size(); ++i) {
      auto const& s = stops[i];
      if (s.feed_ != feed) {
        continue;
      }
      stops_txt += fmt::format("{},\"{}\",{:.7f},9.0\n", i, s.name_,
                               50.0 + s.pos_ / kMetersPerDegree);
      stop_times_txt += fmt::format("{0},10:{1:02}:00,10:{1:02}:00,{2},{1}\n",
                                    s.has_trains_ ? "TRAIN" : "BUS", i, i);
    }

    n::loader::gtfs::load_timetable(
        {.link_stop_distance_ = 100U, .default_tz_ = "Europe/Berlin"},
        n::source_idx_t{feed},
        n::loader::mem_dir::read(fmt::format(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
A,A,https://example.com,Europe/Berlin

# stops.txt
{}
# routes.txt
route_id,agency_id,route_short_name,route_type
TRAIN,A,T,2
BUS,A,B,3

# trips.txt
route_id,service_id,trip_id
TRAIN,S,TRAIN
BUS,S,BUS

# calendar_dates.txt
service_id,date,exception_type
S,20260101,1

# stop_times.txt
{})",
                                             stops_txt, stop_times_txt)),
        tt, ctx);
  }
  n::loader::finalize(tt, ctx);

  auto t = adr::typeahead{};
  auto area_db = std::optional<adr::area_database>{};
  if (area_name.has_value()) {
    auto const dir =
        std::filesystem::temp_directory_path() / "motis_adr_extend_tt_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    area_db.emplace(dir, cista::mmap::protection::WRITE);
    add_test_area(t, *area_db, *area_name);
    area_db->build_rtree();
  }
  auto const ext =
      adr_extend_tt(tt, area_db.has_value() ? &*area_db : nullptr, t);
  auto places = std::vector<adr_extra_place_idx_t>{};
  for (auto i = 0U; i != stops.size(); ++i) {
    places.push_back(
        ext.location_place_[tt.find({std::to_string(i),
                                     n::source_idx_t{stops[i].feed_}})
                                .value()]);
  }
  return places;
}

void expect_same_place(
    bool const expected,
    std::vector<std::pair<test_stop, test_stop>> const& pairs) {
  for (auto const& [a, b] : pairs) {
    auto const places = get_places({a, b});
    EXPECT_EQ(expected, places[0] == places[1])
        << a.name_ << " / " << b.name_ << ", " << b.pos_ << "m";
  }
}

TEST(motis, adr_extend_tt_merge_train_stations) {
  expect_same_place(
      true,
      {{{0, "Mosbach, Bahnhof", 0, true}, {1, "Mosbach (Baden)", 0, true}},
       {{0, "Paris Est", 0, true}, {1, "Gare de l'Est", 42, true}},
       {{0, "Durlach Bahnhof", 0, true}, {1, "Karlsruhe-Durlach", 33, true}},
       {{0, "Basel Bad Bf", 0, true}, {1, "Basel Bad Bf (FlixTrain)", 0, true}},
       {{0, "Athens", 0, true}, {0, "Αθήνα", 0, true}},
       {{0, "Louvain", 0, true}, {1, "Leuven", 91, true}},
       {{0, "Szamotuły", 0, true}, {1, "Szamotuly", 117, true}},
       {{0, "Varberg station", 0, true}, {1, "Varberg station", 124, true}},
       {{0, "Genova Piazza Principe", 0, true},
        {1, "Genova P.Principe", 190, true}}});
}

TEST(motis, adr_extend_tt_merge_train_station_and_bus_stop) {
  expect_same_place(
      true,
      {{{0, "Limburg (Lahn) Süd (ICE)", 0, true},
        {1, "Limburg a. d. Lahn (ICE Station)", 98}},
       {{0, "Limburg (Lahn) Bahnhof", 0, true},
        {0, "Limburg (Lahn) ZOB Nord", 151}},
       {{0, "Hauptbahnhof (tief)", 0, true},
        {0, "Hauptbf (Arnulf-Klett-Platz)", 50}},
       {{0, "Schneverdingen", 0, true}, {0, "Schneverdingen Bahnhof", 123}},
       {{0, "Oberrüti", 0, true}, {0, "Oberrüti, Bahnhof", 104}},
       {{0, "Fulda", 0, true}, {1, "Fulda Bahnhof/ZOB", 46}},
       {{0, "Feuerbach", 0, true}, {1, "Stuttgart, Feuerbach", 0}},
       {{0, "Flughafen Wien Bahnhof", 0, true},
        {1, "Vienna International Airport", 76}},
       {{0, "Kings Norton", 0, true}, {0, "Kings Norton Rail Station", 123}},
       {{0, "Montfavet", 0, true}, {1, "Gare de Montfavet", 124}},
       {{0, "Glons", 0, true}, {1, "GLONS Gare", 148}},
       {{0, "Neufvilles", 0, true}, {1, "NEUFVILLES SNCB", 45}},
       {{0, "Malines", 0, true}, {1, "Mechelen Station perron 1", 23}},
       {{0, "Halinów", 0, true}, {1, "PKP Halinów", 112}},
       {{0, "Zohor", 0, true}, {1, "Zohor, Žel. stanica", 133}},
       {{0, "Hliník n.Hronom", 0, true},
        {1, "Hliník nad Hronom, žel.st.", 145}}});
}

TEST(motis, adr_extend_tt_merge_bus_stops) {
  expect_same_place(
      true,
      {
          // Town name in only one of the names.
          {{0, "Kursaal", 0}, {1, "Stuttgart, Kursaal", 0}},
          {{0, "Ordovická", 0}, {1, "Praha,Ordovická", 0}},
          {{0, "Büchenbronn Apotheke", 0},
           {1, "Pforzheim, Büchenbronn Apotheke", 5}},
          {{0, "Ruit", 0}, {1, "Ostfildern, Ruit", 29}},
          // Empty town prefix: nothing to drop, "kursaal" vs. "kursaal".
          {{0, ", Kursaal", 0}, {1, "Kursaal", 0}},
          // Budapest: BKK marks metro stops with "M" and adds details in
          // parentheses, Volán prefixes the town ("Budapest, ") or BKK the
          // district ("Pestszentlőrinc, "). Without the town prefix, the rest
          // of the names is (almost) the same -> same stop.
          {{0, "Astoria M", 0}, {1, "Budapest, Astoria", 0}},
          {{0, "Lehel tér M", 0}, {1, "Budapest, Lehel tér", 3}},
          {{0, "Bojtár utca (Bécsi út)", 0}, {1, "Budapest, Bojtár utca", 7}},
          {{0, "Petőfi Sándor utca (Kastélymúzeum)", 0},
           {1, "Budapest, Petőfi Sándor utca", 4}},
          {{0, "Pestszentlőrinc, Béke tér", 0}, {1, "Budapest, Béke tér", 1}},
          // Different spelling.
          {{0, "Geislingen (St) Rathaus", 0},
           {1, "Geislingen an der Steige, Rathaus", 23}},
          {{0, "Lausanne, Parc Vélodrome", 0},
           {1, "Lausanne (P+R Vélodrome)", 54}},
          {{0, "Brilon, Mühlenweg", 0}, {0, "Brilon, ALDI Mühlenweg", 11}},
          {{0, "Duisburg", 0}, {1, "Duisburg central train station", 39}},
          {{0, "Bensersiel Fähre", 0}, {0, "Bensersiel Anleger", 58}},
      });
}

TEST(motis, adr_extend_tt_no_merge) {
  expect_same_place(
      false,
      {
          {{0, "Inneringen Kirche", 0}, {0, "Inneringen Volksbank", 1}},
          {{0, "Dürrn Kirche", 0}, {0, "Dürrn Rathaus", 63}},
          {{0, "Untergruppenbach Kirche", 0},
           {0, "Untergruppenbach Rathaus", 67}},
          {{0, "Zöblitz, Schule", 0}, {0, "Zöblitz, Markt", 93}},
          {{0, "Strada Fontaneto", 0}, {1, "Via Giuseppe Bajs, 1", 9}},
          {{0, "Ellzee", 0, true}, {0, "Ellzee, Bahnhofswirtschaft", 53}},
          {{0, "Husby", 0, true}, {0, "Husby West", 95}},
          {{0, "Silberstraße, Bahnhof", 0, true},
           {0, "Silberstraße, Heuweg", 128}},
          {{0, "Elmshorn", 0, true}, {0, "Elmshorn, Probstendamm", 129}},
          {{0, "Rostock Hauptbahnhof", 0, true},
           {0, "Rostock, Stadthalle", 197}},
          {{0, "Haussmann Saint-Lazare", 0, true},
           {0, "Gare Saint-Lazare", 267, true}},
          // TODO These should not be merged, but currently are:
          // {{0, "Novara", 0, true}, {0, "Novara Nord", 148, true}},
          // {{0, "Érd alsó", 0, true}, {0, "Érd felső", 170, true}},
          // {{0, "Arcades", 0, true}, {0, "Watermael", 122, true}},
          // {{0, "Jeneč", 0, true}, {1, "Jeneč zastávka", 109, true}},
          // {{0, "Bretten Rechberg", 0, true},
          //  {0, "Bretten Stadtmitte", 119, true}},
          // {{0, "Llandudno", 0, true}, {0, "Police Station", 161}},
          // {{0, "Le Bourget", 0, true}, {0, "Rue de la Station", 111}},
          // {{0, "Wittlensweiler Kirche", 0}, {0, "Wittlensweiler Krone", 24}},
          // {{0, "Mühlhausen i.T. Kirche", 0},
          //  {0, "Mühlhausen i.T. Rathaus", 43}},
          // {{0, "Olszyna III", 0}, {0, "Olszyna IV", 41}},
          // {{0, "BASF, V19", 0}, {0, "BASF, V1", 1}},
          // {{0, "Bedford Street", 0}, {0, "Hertford Street", 36}},
          // {{0, "Westway", 0}, {0, "Eastway", 81}},
      });
}

TEST(motis, adr_extend_tt_train_stations_first) {
  // The bus stop should not take one of the two train stations.
  auto const places = get_places({{0, "Mosbach, Bahnhof Bleichstraße", 46},
                                  {0, "Mosbach, Bahnhof", 0, true},
                                  {1, "Mosbach (Baden)", 0, true}});
  EXPECT_EQ(places[1], places[2]);
}

TEST(motis, adr_extend_tt_paris_nord) {
  auto const places = get_places({{0, "Gare du Nord", 0, true},
                                  {1, "Paris Gare du Nord", 135, true},
                                  {2, "Paris-Nord", -35, true},
                                  {3, "Paris Gare du Nord", -104, true},
                                  {4, "Paris Nord (FR)", -129, true}});
  for (auto const p : places) {
    EXPECT_EQ(places.front(), p);
  }
}

TEST(motis, adr_extend_tt_opposite_bus_stop) {
  // Second bus stop is too far away from the station but has the same name.
  auto const places = get_places({{0, "Esher", 0, true},
                                  {1, "Esher Railway Station", 146},
                                  {1, "Esher Railway Station", 230}});
  EXPECT_EQ(places[0], places[1]);
  EXPECT_EQ(places[0], places[2]);
}

TEST(motis, adr_extend_tt_area_names) {
  // Both stops lie in the admin area "Stuttgart", the town name has no comma.
  // With the area database, "Stuttgart" is dropped: "Kursaal" vs. "Kursaal"
  // -> cutoff 150 m -> merged at 90 m. Without it, "stuttgart kursaal" vs.
  // "kursaal" only allows 37.5 m -> separate places.
  auto const with_area = get_places(
      {{0, "Stuttgart Kursaal", 0}, {1, "Kursaal", 90}}, "Stuttgart");
  EXPECT_EQ(with_area[0], with_area[1]);
  auto const without_area =
      get_places({{0, "Stuttgart Kursaal", 0}, {1, "Kursaal", 90}});
  EXPECT_NE(without_area[0], without_area[1]);

  // Area names that both names contain are kept: "altstadt" vs. "altstadt
  // nord" allows 86 m -> merged at 50 m ("" vs. "nord" would not be merged).
  auto const only_area =
      get_places({{0, "Altstadt", 0}, {1, "Altstadt Nord", 50}}, "Altstadt");
  EXPECT_EQ(only_area[0], only_area[1]);

  // Both names start with the town: "zalaegerszeg vasútállomás abc" vs.
  // "zalaegerszeg vasútállomás" allows 118 m -> merged at 95 m. Without the
  // shared town on both sides, "abc" would weigh more (66 m, not merged).
  auto const both_with_area =
      get_places({{0, "Zalaegerszeg, vasútállomás (ABC)", 0},
                  {1, "Zalaegerszeg, vasútállomás", 95}},
                 "Zalaegerszeg");
  EXPECT_EQ(both_with_area[0], both_with_area[1]);
}
