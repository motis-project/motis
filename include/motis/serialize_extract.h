#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

#include "cista/io.h"
#include "cista/serialization.h"
#include "utl/verify.h"

#include "nigiri/timetable.h"

#include "motis/adr_extend_tt.h"

namespace motis {
namespace extract_serialization {

// Keep Cista's layout and pointer fixups so cista::deserialize can load
// extracts, but build object storage from zero and write only live fields.
// This leaves padding and unused slots zeroed instead of copying uninitialized
// bytes.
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

  // Other element types stay zeroed and are written field by field by their
  // serialize overloads.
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

// Cista cannot serialize bitfields individually, so write the whole object.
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
  // Cista's empty control group is 16 bytes; this is not type::WIDTH.
  constexpr auto const kEmptyGroupBytes = std::size_t{16U};

  auto const capacity = static_cast<std::size_t>(map->capacity_);
  auto entries_offset = cista::NULLPTR_OFFSET;
  auto ctrl_offset = cista::offset_t{0};
  if (map->entries_ == nullptr) {
    ctrl_offset = out.write(type::empty_group(), kEmptyGroupBytes);
  } else {
    auto const entries_size = capacity * sizeof(T);
    auto const ctrl_size = capacity + 1U + type::WIDTH;
    entries_offset = out.reserve(entries_size + ctrl_size, alignof(T));
    ctrl_offset = entries_offset + static_cast<cista::offset_t>(entries_size);
    out.copy_bytes(ctrl_offset, cista::ptr_cast(map->ctrl_), ctrl_size);
  }

  auto const member_pos = [&](auto const* member) {
    return pos + cista::offset_between(map, member);
  };
  auto const entries_pos = member_pos(&map->entries_);
  auto const ctrl_pos = member_pos(&map->ctrl_);
  out.write(entries_pos, entries_offset == cista::NULLPTR_OFFSET
                             ? cista::NULLPTR_OFFSET
                             : entries_offset - entries_pos);
  out.write(ctrl_pos, ctrl_offset - ctrl_pos);
  out.write(member_pos(&map->size_), map->size_);
  out.write(member_pos(&map->capacity_), map->capacity_);
  out.write(member_pos(&map->growth_left_), map->growth_left_);
  for (auto i = std::size_t{0U}; i != capacity; ++i) {
    if (type::is_full(map->ctrl_[i])) {
      serialize(out, &map->entries_[i],
                entries_offset + static_cast<cista::offset_t>(i * sizeof(T)));
    }
  }
}

template <typename Node>
void serialize_rtree_node(writer& out, Node const* node, cista::offset_t pos) {
  using kind = decltype(node->kind_);
  utl::verify(node->count_ <= node->rects_.size() &&
                  (node->kind_ == kind::kLeaf || node->kind_ == kind::kBranch),
              "invalid R-tree node in extract");
  auto const serialize_member = [&](auto const& member) {
    serialize(out, &member, pos + cista::offset_between(node, &member));
  };
  serialize_member(node->count_);
  serialize_member(node->kind_);
  for (auto i = 0U; i != node->count_; ++i) {
    serialize_member(node->rects_[i]);
    if (node->kind_ == kind::kLeaf) {
      serialize_member(node->data_[i]);
    } else {
      serialize_member(node->children_[i]);
    }
  }
}

// Use non-template overloads for each R-tree type because a generic overload is
// ambiguous with cista's friend serialize.
inline void serialize(
    writer& out,
    decltype(nigiri::timetable::locations::rtree_)::node const* node,
    cista::offset_t pos) {
  serialize_rtree_node(out, node, pos);
}

inline void serialize(
    writer& out,
    decltype(nigiri::timetable::flex_area_rtree_)::node const* node,
    cista::offset_t pos) {
  serialize_rtree_node(out, node, pos);
}

inline void serialize(writer& out,
                      decltype(adr_ext::place_rtree_)::node const* node,
                      cista::offset_t pos) {
  serialize_rtree_node(out, node, pos);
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
  auto const checksum_pos = out.reserve(sizeof(cista::hash_t));
  serialize(out, &value, out.reserve(sizeof(T), alignof(T)));
  for (auto const& pending : out.pending_) {
    utl::verify(out.resolve_pointer(pending.origin_ptr_, pending.pos_, false),
                "unresolved pointer in extract");
  }
  out.write(checksum_pos, out.checksum(cista::data_start(writer::MODE)));
  return std::move(buffer.buf_);
}

template <typename T, typename Emit>
void emit_serialized(char const* name, T const& value, Emit const& emit) {
  auto const bytes = serialize_extract(value);
  emit(name, std::string_view{reinterpret_cast<char const*>(bytes.data()),
                              bytes.size()});
}

}  // namespace motis
