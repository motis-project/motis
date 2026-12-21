#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

#include "prometheus/counter.h"
#include "prometheus/family.h"
#include "prometheus/gauge.h"
#include "prometheus/histogram.h"
#include "prometheus/registry.h"

namespace motis {

struct running_trips_metrics {
  prometheus::Labels labels_;
  prometheus::Gauge& scheduled_;
  prometheus::Gauge& realtime_;
  prometheus::Gauge& cancelled_;
  prometheus::Gauge& added_;
  std::vector<prometheus::Gauge*> rt_events_;
  prometheus::Gauge& headway_multiple_;
  prometheus::Gauge& headway_other_;
  prometheus::Histogram* delay_{nullptr};
};

struct metrics_registry {
  metrics_registry();
  ~metrics_registry();
  prometheus::Registry registry_;
  prometheus::Counter& routing_requests_;
  prometheus::Counter& one_to_many_requests_;
  prometheus::Counter& routing_journeys_found_;
  prometheus::Counter& routing_fallbacks_;
  prometheus::Family<prometheus::Histogram>& routing_odm_journeys_found_;
  prometheus::Histogram& routing_odm_journeys_found_blacklist_;
  prometheus::Histogram& routing_odm_journeys_found_whitelist_;
  prometheus::Histogram& routing_odm_journeys_found_non_dominated_pareto_;
  prometheus::Histogram& routing_odm_journeys_found_non_dominated_cost_;
  prometheus::Histogram& routing_odm_journeys_found_non_dominated_prod_;
  prometheus::Histogram& routing_odm_journeys_found_non_dominated_;
  prometheus::Histogram& routing_journey_duration_seconds_;
  prometheus::Family<prometheus::Histogram>&
      routing_execution_duration_seconds_;
  prometheus::Histogram& routing_execution_duration_seconds_init_;
  prometheus::Histogram& routing_execution_duration_seconds_blacklisting_;
  prometheus::Histogram& routing_execution_duration_seconds_preparing_;
  prometheus::Histogram& routing_execution_duration_seconds_routing_;
  prometheus::Histogram& routing_execution_duration_seconds_whitelisting_;
  prometheus::Histogram& routing_execution_duration_seconds_mixing_;
  prometheus::Histogram& routing_execution_duration_seconds_total_;
  prometheus::Family<prometheus::Gauge>& current_trips_running_scheduled_count_;
  prometheus::Family<prometheus::Gauge>&
      current_trips_running_scheduled_with_realtime_count_;
  prometheus::Family<prometheus::Gauge>& current_trips_running_added_count_;
  prometheus::Family<prometheus::Histogram>&
      current_trips_running_delay_minutes_;
  prometheus::Family<prometheus::Gauge>& total_rt_events_delay_headway_count_;
  prometheus::Gauge& total_trips_with_realtime_count_;
  prometheus::Family<prometheus::Gauge>& total_rt_events_count_;
  prometheus::Family<prometheus::Gauge>& timetable_first_day_timestamp_;
  prometheus::Family<prometheus::Gauge>& timetable_last_day_timestamp_;
  prometheus::Family<prometheus::Gauge>& timetable_locations_count_;
  prometheus::Family<prometheus::Gauge>& timetable_trips_count_;
  prometheus::Family<prometheus::Gauge>& timetable_transports_x_days_count_;
  prometheus::Family<prometheus::Gauge>& last_update_;
  prometheus::Gauge& last_update_rt_;
  prometheus::Gauge& last_update_gbfs_;
  prometheus::Family<prometheus::Gauge>& gbfs_last_update_timestamp_seconds_;
  prometheus::Family<prometheus::Gauge>&
      gbfs_last_attempted_update_timestamp_seconds_;
  prometheus::Family<prometheus::Gauge>&
      gbfs_last_successful_update_timestamp_seconds_;
  prometheus::Family<prometheus::Gauge>& gbfs_feed_timestamp_seconds_;
  prometheus::Family<prometheus::Gauge>& gbfs_vehicle_count_;
  prometheus::Family<prometheus::Counter>& gbfs_fetches_total_;
  prometheus::Family<prometheus::Counter>& gbfs_fetches_not_modified_total_;
  prometheus::Family<prometheus::Counter>& gbfs_fetches_stale_total_;
  prometheus::Family<prometheus::Counter>& gbfs_fetch_errors_total_;
  prometheus::Family<prometheus::Counter>& gbfs_skipped_entries_total_;
  prometheus::Gauge& gpu_rt_timetable_;

  std::mutex running_trips_mutex_;
  std::map<std::pair<std::uint32_t, std::uint8_t>, running_trips_metrics>
      running_trips_by_provider_clasz_;

private:
  metrics_registry(prometheus::Histogram::BucketBoundaries event_boundaries,
                   prometheus::Histogram::BucketBoundaries time_boundaries);
};

}  // namespace motis
