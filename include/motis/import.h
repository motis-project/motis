#pragma once

#include <filesystem>

#include "motis/config.h"

namespace motis {

// plain_progress: print progress as plain text lines (e.g. for log files)
// instead of relying on (interactive) progress bars
void import(config const&,
            std::filesystem::path const& data_path,
            std::optional<std::vector<std::string>> const& task_filter = {},
            bool plain_progress = false);

}  // namespace motis
