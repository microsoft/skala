#pragma once

#include <cstddef>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SkalaXC::detail {

/** Bound a candidate tile before GauXC applies its independent memory limit. */
template <std::forward_iterator Iterator>
Iterator task_batch_end(Iterator begin, Iterator end, std::size_t task_limit) {
  if (task_limit == 0)
    throw std::invalid_argument("CUDA task tile limit must be positive");
  using difference_type = std::iter_difference_t<Iterator>;
  const auto count = std::in_range<difference_type>(task_limit)
                         ? static_cast<difference_type>(task_limit)
                         : std::numeric_limits<difference_type>::max();
  return std::ranges::next(begin, count, end);
}

}  // namespace SkalaXC::detail
