#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

#include "cista/io.h"
#include "cista/serialization.h"
#include "utl/verify.h"

#include "nigiri/timetable.h"

#include "motis/adr_extend_tt.h"

namespace motis {
namespace extract_serialization {

// Keep Cista's layout and pointer fixups, but build object storage from zero
// and only write live fields instead of copying object representations.
struct writer
    : cista::serialization_context<cista::buf<>, cista::kDefaultMode> {
  using serialization_context::serialization_context;

  template <typename T>
  void write(cista::offset_t pos, T const& value) {
    static_assert(std::has_unique_object_representations_v<T> ||
                  (std::numeric_limits<T>::is_iec559 &&
                   (sizeof(T) == 4U || sizeof(T) == 8U)));
    serialization_context::write(pos, value);
  }

  cista::offset_t reserve(std::size_t size, std::size_t alignment = 1U) {
    utl::verify(alignment <= alignof(std::max_align_t),
                "unsupported extract serialization alignment");
    auto& bytes = t_.buf_;
    auto const pad = (alignment - bytes.size() % alignment) % alignment;
    utl::verify(pad <= bytes.max_size() - bytes.size() &&
                    size <= bytes.max_size() - bytes.size() - pad,
                "extract serialization size overflow");
    auto const start = bytes.size() + pad;
    bytes.resize(start + size);
    return static_cast<cista::offset_t>(start);
  }

  template <typename T>
  cista::offset_t write(T const* src,
                        std::size_t size,
                        std::size_t alignment = 1U) {
    auto const start = reserve(size, alignment == 0U ? 1U : alignment);
    if constexpr ((std::is_integral_v<T> && !std::is_same_v<T, bool>) ||
                  std::is_enum_v<T>) {
      static_assert(std::has_unique_object_representations_v<T>);
      copy_bytes(start, src, size);
    }
    return start;
  }

  void copy_bytes(cista::offset_t pos, void const* data, std::size_t size) {
    if (size != 0U) {
      std::memcpy(t_.addr(pos), data, size);
    }
  }
};

template <typename T>
  requires((std::is_arithmetic_v<T> && !std::is_integral_v<T>) ||
           std::is_enum_v<T>)
void serialize(writer& out, T const* value, cista::offset_t pos) {
  out.write(pos, *value);
}

template <typename T>
  requires std::is_union_v<T>
void serialize(writer&, T const*, cista::offset_t) = delete;

inline void serialize(writer& out,
                      nigiri::footpath const* value,
                      cista::offset_t pos) {
  out.write(pos, *value);
}

inline void serialize(writer& out,
                      nigiri::delta const* value,
                      cista::offset_t pos) {
  out.write(pos, *value);
}

template <typename Ptr>
void serialize(writer& out,
               cista::generic_string<Ptr> const* value,
               cista::offset_t pos) {
  using type = cista::generic_string<Ptr>;
  if (value->is_short()) {
    out.write(pos + cista::offset_between(value, &value->s_.is_short_), true);
    out.copy_bytes(pos + cista::offset_between(value, value->s_.s_),
                   value->data(), value->size() * sizeof(typename type::CharT));
  } else {
    cista::serialize(out, value, pos);
  }
}

template <typename Ptr>
void serialize(writer& out,
               cista::generic_cstring<Ptr> const* value,
               cista::offset_t pos) {
  if (value->is_short()) {
    out.write(pos + cista::offset_between(value, &value->s_.remaining_),
              value->s_.remaining_);
    out.copy_bytes(pos + cista::offset_between(value, value->s_.s_),
                   value->data(), value->size());
  } else {
    cista::serialize(out, value, pos);
  }
}

template <typename T>
void serialize(writer& out,
               cista::optional<T> const* value,
               cista::offset_t pos) {
  out.write(pos + cista::offset_between(value, &value->valid_),
            value->has_value());
  cista::serialize(out, value, pos);
}

template <typename Vec, typename Key>
void serialize(writer& out,
               cista::basic_bitvec<Vec, Key> const* value,
               cista::offset_t pos) {
  out.write(pos + cista::offset_between(value, &value->size_), value->size());
  cista::serialize(out, value, pos);
}

template <typename T,
          template <typename> typename Ptr,
          typename Key,
          typename Value,
          typename Hash,
          typename Eq>
void serialize(writer& out,
               cista::hash_storage<T, Ptr, Key, Value, Hash, Eq> const* map,
               cista::offset_t pos) {
  using type = cista::hash_storage<T, Ptr, Key, Value, Hash, Eq>;
  static_assert(sizeof(typename type::ctrl_t) == 1U);
  auto const capacity = static_cast<std::size_t>(map->capacity_);
  auto const entries_size = capacity * sizeof(T);
  auto const ctrl_size = capacity + 1U + type::WIDTH;
  auto const entries = map->entries_ == nullptr
                           ? cista::NULLPTR_OFFSET
                           : out.reserve(entries_size + ctrl_size, alignof(T));
  auto const ctrl = entries == cista::NULLPTR_OFFSET
                        ? out.write(type::empty_group(), 16U)
                        : entries + static_cast<cista::offset_t>(entries_size);
  if (entries != cista::NULLPTR_OFFSET) {
    out.copy_bytes(ctrl, cista::ptr_cast(map->ctrl_), ctrl_size);
  }
  auto const at = [&](auto const* member) {
    return pos + cista::offset_between(map, member);
  };
  auto const entries_pos = at(&map->entries_);
  auto const ctrl_pos = at(&map->ctrl_);
  out.write(entries_pos, entries == cista::NULLPTR_OFFSET
                             ? cista::NULLPTR_OFFSET
                             : entries - entries_pos);
  out.write(ctrl_pos, ctrl - ctrl_pos);
  out.write(at(&map->size_), map->size_);
  out.write(at(&map->capacity_), map->capacity_);
  out.write(at(&map->growth_left_), map->growth_left_);
  for (auto i = std::size_t{0U}; i != capacity; ++i) {
    if (type::is_full(map->ctrl_[i])) {
      serialize(out, &map->entries_[i],
                entries + static_cast<cista::offset_t>(i * sizeof(T)));
    }
  }
}

template <typename Node>
void write_tree_node(writer& out, Node const* node, cista::offset_t pos) {
  using kind = decltype(node->kind_);
  utl::verify(node->count_ <= node->rects_.size() &&
                  (node->kind_ == kind::kLeaf || node->kind_ == kind::kBranch),
              "invalid R-tree node in extract");
  auto const write = [&](auto const& member) {
    serialize(out, &member, pos + cista::offset_between(node, &member));
  };
  write(node->count_);
  write(node->kind_);
  for (auto i = 0U; i != node->count_; ++i) {
    write(node->rects_[i]);
    if (node->kind_ == kind::kLeaf) {
      write(node->data_[i]);
    } else {
      write(node->children_[i]);
    }
  }
}

inline void serialize(
    writer& out,
    decltype(nigiri::timetable::locations::rtree_)::node const* node,
    cista::offset_t pos) {
  write_tree_node(out, node, pos);
}

inline void serialize(
    writer& out,
    decltype(nigiri::timetable::flex_area_rtree_)::node const* node,
    cista::offset_t pos) {
  write_tree_node(out, node, pos);
}

inline void serialize(writer& out,
                      decltype(adr_ext::place_rtree_)::node const* node,
                      cista::offset_t pos) {
  write_tree_node(out, node, pos);
}

template <typename T,
          template <typename, typename...> typename Vec,
          std::uint32_t Dims,
          typename Number,
          std::uint32_t Items,
          typename Size>
void serialize(
    writer& out,
    cista::basic_rtree<T, Vec, Dims, Number, Items, Size> const* tree,
    cista::offset_t pos) {
  using node_idx = typename std::decay_t<decltype(*tree)>::node_idx_t;
  utl::verify(tree->m_.free_list_ == node_idx::invalid(),
              "extract R-tree must be freshly built");
  cista::serialize(out, tree, pos);
}

}  // namespace extract_serialization

template <typename T>
cista::byte_buf serialize_extract(T const& value) {
  using namespace extract_serialization;
  static_assert(cista::kDefaultMode ==
                (cista::mode::WITH_STATIC_VERSION |
                 cista::mode::WITH_INTEGRITY | cista::mode::UNCHECKED));
  auto buffer = cista::buf{};
  auto out = writer{buffer};
  constexpr auto const version = cista::static_type_hash<T>();
  out.write(&version, sizeof(version));
  auto const checksum = out.reserve(sizeof(cista::hash_t));
  serialize(out, &value, out.reserve(sizeof(T), alignof(T)));
  for (auto const& p : out.pending_) {
    utl::verify(out.resolve_pointer(p.origin_ptr_, p.pos_, false),
                "unresolved pointer in extract");
  }
  out.write(checksum, out.checksum(cista::data_start(writer::MODE)));
  return std::move(buffer.buf_);
}

}  // namespace motis
