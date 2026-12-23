#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "slinky/base/test/seeded_test.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/print.h"

namespace slinky {

template <typename Rng>
int random(Rng& rng, int min, int max) {
  return rng() % (max - min + 1) + min;
}

template <typename T, std::size_t N, typename Rng>
void init_random(Rng& rng, buffer<T, N>& buf) {
  buf.allocate();
  std::size_t flat_size = buf.size_bytes();
  std::size_t i = 0;
  for (; i + 3 < flat_size; i += 4) {
    reinterpret_cast<int*>(buf.base())[i >> 2] = rng();
  }
  for (; i < flat_size; ++i) {
    reinterpret_cast<char*>(buf.base())[i] = rng();
  }
}

template <typename F>
void for_each_index(span<dim> dims, int d, index_t* is, const F& f) {
  if (d == 0) {
    for (index_t i = dims[0].begin(); i < dims[0].end(); ++i) {
      is[0] = i;
      f(span<index_t>(is, is + dims.size()));
    }
  } else {
    for (index_t i = dims[d].begin(); i < dims[d].end(); ++i) {
      is[d] = i;
      for_each_index(dims, d - 1, is, f);
    }
  }
}

template <typename F>
SLINKY_NO_STACK_PROTECTOR void for_each_index(span<dim> dims, const F& f) {
  if (dims.empty()) {
    f(span<index_t>{});
  } else {
    index_t* i = SLINKY_ALLOCA(index_t, dims.size());
    for_each_index(dims, dims.size() - 1, i, f);
  }
}
template <typename F>
void for_each_index(const raw_buffer& buf, const F& f) {
  for_each_index(span<dim>{buf.dims, buf.rank}, f);
}

template <typename T, std::size_t N, typename Value>
bool is_filled_buffer(const buffer<T, N>& buf, Value value) {
  int errors = 0;
  for_each_element([value, &errors](const T* x) { errors += *x != value; }, buf);
  return errors == 0;
}

struct randomize_options {
  int padding_min = 0;
  int padding_max = 3;
  bool allow_fold = false;
  bool randomize_rank = false;
};

template <typename T, std::size_t N, typename Rng>
void randomize_strides_and_padding(Rng& rng, buffer<T, N>& buf, const randomize_options& options) {
  std::vector<int> permutation(buf.rank);
  std::iota(permutation.begin(), permutation.end(), 0);
  if (random(rng, 0, 3) == 0) {
    // Randomize the strides ordering.
    std::shuffle(permutation.begin(), permutation.end(), rng);
  }

  index_t stride = buf.elem_size;
  for (std::size_t d : permutation) {
    slinky::dim& dim = buf.mutable_dim(d);
    // Expand the bounds randomly.
    dim.set_bounds(dim.min() - random(rng, options.padding_min, options.padding_max),
        dim.max() + random(rng, options.padding_min, options.padding_max));
    if (dim.extent() <= 0) {
      dim.set_extent(1);
    }
    if (random(rng, 0, 9) == 0) {
      dim = slinky::dim::broadcast();
    } else if (options.allow_fold && random(rng, 0, 9) == 0) {
      dim.set_fold_factor(random(rng, 1, 7));
    } else {
      dim.set_stride(stride);
      // Add some extra random padding.
      stride *= dim.extent() + random(rng, 0, 3) * buf.elem_size;
    }
  }

  if (options.randomize_rank) {
    buf.rank = random(rng, 0, buf.rank);
  }
}

TEST(raw_buffer, make_alignment) {
  std::vector<raw_buffer_ptr> bufs;
  for (int i = 0; i < 64; ++i) {
    for (std::size_t rank = 0; rank <= 4; ++rank) {
      auto buf = raw_buffer::make(rank, /*elem_size=*/sizeof(int));
      ASSERT_NE(buf, nullptr);
      ASSERT_EQ(align_up(buf.get(), alignof(raw_buffer)), buf.get());
      ASSERT_EQ(align_up(buf->dims, alignof(slinky::dim)), buf->dims);
      bufs.push_back(std::move(buf));
    }
  }
}

TEST(raw_buffer, make_copy) {
  gtest_seeded_mt19937 rng;

  buffer<int, 2> src({10, 20});
  init_random(rng, src);

  auto dst = raw_buffer::make_copy(src, /*alignment=*/4096);
  ASSERT_EQ(src.rank, dst->rank);
  ASSERT_EQ(src.dim(0).min(), dst->dim(0).min());
  ASSERT_EQ(src.dim(0).extent(), dst->dim(0).extent());
  ASSERT_EQ(src.dim(1).min(), dst->dim(1).min());
  ASSERT_EQ(src.dim(1).extent(), dst->dim(1).extent());
  ASSERT_EQ(src.size_bytes(), dst->size_bytes());
  ASSERT_NE(src.base(), dst->base);
  ASSERT_EQ(align_up(dst->base, 4096), dst->base);

  for (int i = 0; i < dst->dim(1).extent(); ++i) {
    for (int j = 0; j < dst->dim(0).extent(); ++j) {
      ASSERT_EQ(src(j, i), dst->at<int>(j, i));
    }
  }
}

TEST(buffer, copy_small_n_backward) {
  for (std::size_t n = 0; n <= 6; ++n) {
    // Shift right in-place (overlapping dst > src, as in shadowed slice_dim restore).
    std::vector<int> buf(n + 2, -1);
    for (std::size_t i = 0; i < n; ++i) {
      buf[i] = static_cast<int>(i + 10);
    }
    internal::copy_small_n_backward(buf.data(), n, buf.data() + 1);
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_EQ(buf[i + 1], static_cast<int>(i + 10)) << "n=" << n << " i=" << i;
    }
    ASSERT_EQ(buf[n + 1], -1);
  }
}

TEST(buffer, buffer) {
  buffer<int, 2> buf({10, 20});

  ASSERT_EQ(buf.rank, 2);

  ASSERT_EQ(buf.dim(0).min(), 0);
  ASSERT_EQ(buf.dim(0).extent(), 10);
  ASSERT_EQ(buf.dim(0).stride(), sizeof(int));
  ASSERT_EQ(buf.dim(0).fold_factor(), dim::unfolded);

  ASSERT_EQ(buf.dim(1).min(), 0);
  ASSERT_EQ(buf.dim(1).extent(), 20);
  ASSERT_EQ(buf.dim(1).stride(), buf.dim(0).stride() * buf.dim(0).extent());
  ASSERT_EQ(buf.dim(1).fold_factor(), dim::unfolded);

  // buf should not have memory yet.
  ASSERT_EQ(buf.base(), nullptr);

  buf.allocate();

  for (int i = 0; i < buf.dim(1).extent(); ++i) {
    for (int j = 0; j < buf.dim(0).extent(); ++j) {
      buf(j, i) = i * 10 + j;
    }
  }

  for (int i = 0; i < 10 * 20; ++i) {
    ASSERT_EQ(i, buf.base()[i]);
  }
}

TEST(buffer, unslice) {
  buffer<int, 3> buf({10, 20});
  buf.unslice(2, slinky::dim(0, 29, 1));
  ASSERT_EQ(buf.dim(0).min(), 0);
  ASSERT_EQ(buf.dim(1).min(), 0);
  ASSERT_EQ(buf.dim(2).min(), 0);
  ASSERT_EQ(buf.dim(0).extent(), 10);
  ASSERT_EQ(buf.dim(1).extent(), 20);
  ASSERT_EQ(buf.dim(2).extent(), 30);
}

TEST(buffer, unslice_broadcasts) {
  buffer<int, 3> buf({});
  buf.unslice(2, slinky::dim(0, 9, 1));
  ASSERT_EQ(buf.dim(0), slinky::dim::broadcast());
  ASSERT_EQ(buf.dim(1), slinky::dim::broadcast());
  ASSERT_EQ(buf.dim(2).min(), 0);
  ASSERT_EQ(buf.dim(2).extent(), 10);
  ASSERT_EQ(buf.dim(2).stride(), 1);
}

TEST(buffer, broadcast) {
  buffer<int, 2> rank1({10});
  buffer<int, 2> rank2({10, 1});
  buffer<int, 2> rank2_broadcast({10, 1});
  rank2_broadcast.mutable_dim(1) = dim::broadcast();
  rank1.allocate();
  rank2.allocate();
  rank2_broadcast.allocate();
  auto count_fill = [](const buffer<int, 2>& buf) {
    int count = 0;
    for_each_element(
        [&count](int* i) {
          ++count;
          *i = 7;
        },
        buf);
    return count;
  };

  // rank1 and rank2 should all act like 10x1 buffers.
  ASSERT_EQ(count_fill(rank1), 10);
  ASSERT_EQ(count_fill(rank2), 10);
  ASSERT_EQ(count_fill(rank2_broadcast), 10);

  buffer<int, 2> dst({10, 20});
  dst.allocate();

  // When we copy the buffer with a missing dimension, it should broadcast.
  copy(rank1, dst, scalar<int>(3));
  ASSERT_TRUE(is_filled_buffer(dst, 7));

  // When we copy the buffer with an extent 1 dimension, it should *not* broadcast.
  copy(rank2, dst, scalar<int>(3));
  ASSERT_FALSE(is_filled_buffer(dst, 7));

  // When we copy the buffer with a broadcast dimension, it should broadcast.
  copy(rank2_broadcast, dst, scalar<int>(3));
  ASSERT_TRUE(is_filled_buffer(dst, 7));
}

TEST(buffer, broadcast_rank) {
  // A rank-1 buffer has infinite broadcast dimensions beyond dim 0.
  buffer<int, 2> buf({10});
  buf.allocate();
  for (int j = 0; j < 10; ++j) {
    buf(j) = j;
  }

  // Accessing with more indices than rank should broadcast (extra indices ignored).
  ASSERT_EQ(&buf(0, 0), &buf(0, 99));
  ASSERT_EQ(&buf(5, 0), &buf(5, 42));
  ASSERT_EQ(buf.flat_offset_bytes(3, 7), buf.flat_offset_bytes(3, 0));
  ASSERT_EQ(buf.flat_offset_bytes(3, 7), buf.flat_offset_bytes(3));

  // contains() should return true for any index in a broadcast dimension.
  ASSERT_TRUE(buf.contains(0, 0));
  ASSERT_TRUE(buf.contains(0, 999));
  ASSERT_FALSE(buf.contains(10, 0));  // out of bounds in dim 0
}

TEST(buffer, broadcast_slice_crop) {
  buffer<int, 2> buf({10, 20});
  buf.allocate();

  // Slicing a dimension >= rank is a no-op.
  raw_buffer sliced = buf;
  sliced.slice(2);
  ASSERT_EQ(sliced.rank, 2);
  ASSERT_EQ(sliced.dims, buf.dims);

  sliced.slice(2, 5);
  ASSERT_EQ(sliced.rank, 2);

  sliced.slice(2, in_bounds{5});
  ASSERT_EQ(sliced.rank, 2);

  // Cropping a dimension >= rank is a no-op.
  raw_buffer cropped = buf;
  cropped.crop(2, 0, 5);
  ASSERT_EQ(cropped.rank, 2);
  ASSERT_EQ(cropped.dims, buf.dims);
}

TEST(buffer, address_at_slice) {
  buffer<int, 2> buf;

  ASSERT_EQ(buf.rank, 2);

  buf.mutable_dim(0) = {4, 14};
  buf.mutable_dim(1) = {5, 20};
  buf.allocate();

  ASSERT_EQ(&buf(), buf.base());
  ASSERT_EQ(&buf(4), buf.base());
  ASSERT_EQ(&buf(4, 5), buf.base());
  ASSERT_EQ(&buf(slice, 5), buf.base());
}

TEST(buffer, folded_address_at_slice) {
  buffer<char, 2> buf;

  ASSERT_EQ(buf.rank, 2);

  buf.mutable_dim(0) = {4, 14, dim::auto_stride, 3};
  buf.mutable_dim(1) = {5, 20, dim::auto_stride, 6};
  buf.allocate();

  ASSERT_EQ(&buf(), buf.base());
  ASSERT_EQ(&buf(4), buf.base() + buf.dim(0).flat_offset_bytes(4));
  ASSERT_EQ(&buf(slice, 5), buf.base() + buf.dim(1).flat_offset_bytes(5));
}

TEST(buffer, empty_buffer) {
  buffer<int, 3> buf({1, 0, 2});

  ASSERT_EQ(buf.rank, 3);

  buf.allocate();
}

bool test_copy_broadcast(int elem_size, int size) {
  buffer<void, 1> buf({size}, elem_size);
  buf.allocate();
  std::vector<uint8_t> value(elem_size);
  std::iota(value.begin(), value.end(), 0);
  copy(*raw_buffer::make_scalar(value.size(), value.data()), buf);
  const uint8_t* data = reinterpret_cast<const uint8_t*>(buf.base());
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < elem_size; ++j) {
      if (*data++ != j) {
        return false;
      }
    }
  }
  return true;
}

TEST(buffer, copy_broadcast) {
  for (int elem_size : {1, 2, 3, 4, 8, 12, 16, 63, 64, 65}) {
    for (int size : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100, 1024 / elem_size, 1024 * 1024 / elem_size}) {
      ASSERT_TRUE(test_copy_broadcast(elem_size, size)) << elem_size << " " << size;
    }
  }
}

TEST(buffer, copy_to_broadcast) {
  buffer<int, 1> src;
  src.mutable_dim(0) = dim(-2, 2, sizeof(int));
  int data[] = {0, 1, 2, 3, 4};
  src.raw_buffer::base = data;

  scalar<int> dst;
  copy(src, dst);
  ASSERT_EQ(dst(), 2);
}

TEST(buffer, pad_scalar) {
  scalar<int> dst(1);
  scalar<int> padding(2);
  pad(nullptr, dst, padding);
  ASSERT_EQ(dst.value, 1);
}

TEST(buffer, pad_1d) {
  buffer<int, 1> dst({10});
  dst.allocate();
  std::iota(dst.base(), dst.base() + dst.elem_count(), 0);
  scalar<int> padding(0);
  dim src(3, 6);
  pad(&src, dst, padding);
  ASSERT_THAT(span<int>(dst.base(), dst.elem_count()), testing::ElementsAre(0, 0, 0, 3, 4, 5, 6, 0, 0, 0));
}

TEST(buffer, pad_2d) {
  buffer<int, 2> dst({4, 4});
  dst.allocate();
  std::iota(dst.base(), dst.base() + dst.elem_count(), 0);
  scalar<int> padding(0);
  dim src[] = {{1, 2}, {1, 2}};
  pad(src, dst, padding);
  ASSERT_THAT(
      span<int>(dst.base(), dst.elem_count()), testing::ElementsAre(0, 0, 0, 0, 0, 5, 6, 0, 0, 9, 10, 0, 0, 0, 0, 0));
}

TEST(buffer, shallow_copy) {
  gtest_seeded_mt19937 rng;

  buffer<int, 2> buf({10, 20});
  init_random(rng, buf);
  buffer<int, 2> buf2 = buf;
  ASSERT_EQ(buf.base(), buf2.base());
  ASSERT_EQ(buf.elem_size, buf2.elem_size);
  ASSERT_EQ(buf.rank, buf2.rank);
  ASSERT_EQ(buf.dim(0), buf2.dim(0));
  ASSERT_EQ(buf.dim(1), buf2.dim(1));

  ASSERT_NE(buf.dims, buf2.dims);
}

TEST(buffer, shallow_copy_different_capacity) {
  gtest_seeded_mt19937 rng;

  buffer<int, 2> buf({10, 20});
  init_random(rng, buf);
  buffer<int, 3> buf2 = buf;
  ASSERT_EQ(buf.base(), buf2.base());
  ASSERT_EQ(buf.elem_size, buf2.elem_size);
  ASSERT_EQ(buf.rank, buf2.rank);
  ASSERT_EQ(buf.dim(0), buf2.dim(0));
  ASSERT_EQ(buf.dim(1), buf2.dim(1));

  ASSERT_NE(buf.dims, buf2.dims);
}

TEST(buffer, folded) {
  buffer<char, 2> buf({10, 20});
  ASSERT_EQ(buf.size_bytes(), 10 * 20);
  buf.mutable_dim(1).set_fold_factor(2);
  ASSERT_EQ(buf.size_bytes(), 10 * 2);
  buf.allocate();

  ASSERT_EQ(&buf(0, 0), &buf(0, 2));
}

TEST(buffer, rank0) {
  buffer<int> buf;
  ASSERT_EQ(buf.rank, 0);
  ASSERT_EQ(buf.size_bytes(), 4);

  // buf should not have memory yet.
  ASSERT_EQ(buf.base(), nullptr);

  buf.allocate();

  buf() = 3;
  ASSERT_EQ(buf(), 3);
}

TEST(buffer, slice_leading) {
  buffer<int, 5> buf({1, 2, 3, 4, 5});
  raw_buffer sliced = buf;

  sliced.slice(0);
  ASSERT_EQ(sliced.rank, 4);
  ASSERT_EQ(sliced.dims, buf.dims + 1);
  ASSERT_EQ(sliced.dim(0), buf.dim(1));
  ASSERT_EQ(sliced.dim(1), buf.dim(2));
  ASSERT_EQ(sliced.dim(2), buf.dim(3));
  ASSERT_EQ(sliced.dim(3), buf.dim(4));

  sliced.slice({0, 1});
  ASSERT_EQ(sliced.rank, 2);
  ASSERT_EQ(sliced.dims, buf.dims + 3);
  ASSERT_EQ(sliced.dim(0), buf.dim(3));
  ASSERT_EQ(sliced.dim(1), buf.dim(4));
}

TEST(buffer, slice_non_leading) {
  buffer<int, 3> buf({1, 2, 3});
  raw_buffer sliced = buf;

  sliced.slice(1);
  ASSERT_EQ(sliced.rank, 2);
  ASSERT_EQ(sliced.dims, buf.dims);
  ASSERT_EQ(sliced.dim(0), buf.dim(0));
  ASSERT_EQ(sliced.dim(1), buf.dim(2));
}

TEST(buffer, slice_leading_and_trailing) {
  buffer<int, 3> buf({1, 2, 3});
  raw_buffer sliced = buf;

  sliced.slice({0, 2});
  ASSERT_EQ(sliced.rank, 1);
  ASSERT_EQ(sliced.dims, buf.dims + 1);
  ASSERT_EQ(sliced.dim(0), buf.dim(1));
}

TEST(buffer, slice_0_2) {
  buffer<int, 5> buf({1, 2, 3, 4, 5});
  buffer<int, 5> sliced = buf;

  sliced.slice({0, 2});
  ASSERT_EQ(sliced.rank, 3);
  ASSERT_EQ(sliced.dim(0), buf.dim(1));
  ASSERT_EQ(sliced.dim(1), buf.dim(3));
  ASSERT_EQ(sliced.dim(2), buf.dim(4));
}

TEST(buffer, slice_0_2_4) {
  buffer<int, 6> buf({1, 2, 3, 4, 5, 6});
  buffer<int, 6> sliced = buf;

  sliced.slice({0, 2, 4});
  ASSERT_EQ(sliced.rank, 3);
  ASSERT_EQ(sliced.dim(0), buf.dim(1));
  ASSERT_EQ(sliced.dim(1), buf.dim(3));
  ASSERT_EQ(sliced.dim(2), buf.dim(5));
}

TEST(buffer, slice_1_3_5) {
  buffer<int, 6> buf({1, 2, 3, 4, 5, 6});
  buffer<int, 6> sliced = buf;

  sliced.slice({1, 3, 5});
  ASSERT_EQ(sliced.rank, 3);
  ASSERT_EQ(sliced.dim(0), buf.dim(0));
  ASSERT_EQ(sliced.dim(1), buf.dim(2));
  ASSERT_EQ(sliced.dim(2), buf.dim(4));
}

TEST(buffer, slice_at) {
  buffer<int, 3> buf({2, 3, 4});
  buf.allocate();
  buffer<int, 3> sliced = buf;

  sliced.slice(/*dim=*/1, /*at=*/2);
  ASSERT_EQ(sliced.rank, 2);
  ASSERT_EQ(sliced.dim(0), buf.dim(0));
  ASSERT_EQ(sliced.dim(1), buf.dim(2));
  ASSERT_EQ(&sliced(0, 0), &buf(0, 2, 0));

  sliced.slice(/*dim=*/0, /*at=*/in_bounds{1});
  ASSERT_EQ(sliced.rank, 1);
  ASSERT_EQ(sliced.dim(0), buf.dim(2));
  ASSERT_EQ(&sliced(0), &buf(1, 2, 0));
}

TEST(buffer, slice_at_out_of_bounds) {
  buffer<int, 3> buf({2, 3});
  buf.allocate();
  buffer<int, 3> sliced = buf;

  sliced.slice(/*dim=*/1, /*at=*/3);
  ASSERT_EQ(sliced.rank, 1);
  ASSERT_EQ(sliced.dim(0), buf.dim(0));
  ASSERT_EQ(sliced.base(), nullptr);
}

TEST(buffer, for_each_element_folded) {
  buffer<char, 1> buf({10});
  buf.mutable_dim(0).set_fold_factor(4);
  buf.allocate();
  int count = 0;
  for_each_element(
      [&](char* i) {
        *i = 7;
        count++;
      },
      buf);
  ASSERT_EQ(count, 10);
  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_element_cropped) {
  buffer<char, 1> src({10});
  buffer<char, 1> dst({10});
  src.crop(0, 2, 6);
  dst.allocate();
  src.allocate();
  copy(scalar<char>(7), src);
  int total = 0;
  int in_bounds = 0;
  for_each_element(
      [&](char* o, const char* i) {
        *o = i ? *i : 0;
        in_bounds += i ? 1 : 0;
        ++total;
      },
      dst, src);
  ASSERT_EQ(total, 10);
  ASSERT_EQ(in_bounds, src.mutable_dim(0).extent());
}

TEST(buffer, for_each_contiguous_slice) {
  buffer<char, 3> buf({10, 20, 30});
  buf.allocate();
  int slices = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) {
    std::fill_n(slice, slice_extent, 7);
    slices++;
  });
  ASSERT_EQ(slices, 1);
  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_contiguous_slice_non_zero_min) {
  buffer<char, 3> buf({10, 20, 30});
  buf.allocate();
  buf.translate(1, 2, 3);
  int slices = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) {
    std::fill_n(slice, slice_extent, 7);
    slices++;
  });
  ASSERT_EQ(slices, 1);
  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_contiguous_folded) {
  buffer<char, 3> buf({10, 20, 30});
  buf.mutable_dim(1).set_fold_factor(4);
  buf.allocate();
  for (int crop_extent : {1, 2, 3, 4}) {
    buf.mutable_dim(1).set_min_extent(8, crop_extent);
    int slices = 0;
    for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) {
      std::fill_n(slice, slice_extent, 7);
      slices++;
    });
    ASSERT_EQ(slices, 30);
    ASSERT_TRUE(is_filled_buffer(buf, 7));
  }
  // Also check an unaligned crop with the fold.
  buf.mutable_dim(1).set_min_extent(6, 4);
  int slices = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) {
    std::fill_n(slice, slice_extent, 7);
    slices++;
  });
  ASSERT_EQ(slices, 120);
  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_contiguous_folded_innermost) {
  buffer<char, 3> buf({10});
  buf.mutable_dim(0).set_fold_factor(4);
  buf.allocate();
  int slices = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) {
    std::fill_n(slice, slice_extent, 7);
    slices++;
  });
  ASSERT_EQ(slices, 3);
  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_contiguous_folded_innermost_dim_1) {
  buffer<char, 3> buf({10, 20});
  buf.mutable_dim(0).set_fold_factor(4);
  buf.init_strides();
  std::swap(buf.mutable_dim(0), buf.mutable_dim(1));
  buf.allocate();
  int slices = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) {
    std::fill_n(slice, slice_extent, 7);
    slices++;
  });
  ASSERT_EQ(slices, 60);
  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_contiguous_cropped) {
  buffer<char, 1> src({10});
  buffer<char, 1> dst({10});
  src.crop(0, 2, 6);
  dst.allocate();
  src.allocate();
  copy(scalar<char>(7), src);
  int slices = 0;
  int total = 0;
  int in_bounds = 0;
  for_each_contiguous_slice(
      dst,
      [&](index_t slice_extent, char* o, const char* i) {
        if (i) {
          std::copy_n(i, slice_extent, o);
        } else {
          std::fill_n(o, slice_extent, 0);
        }
        ++slices;
        in_bounds += i ? slice_extent : 0;
        total += slice_extent;
      },
      src);
  ASSERT_EQ(total, 10);
  ASSERT_EQ(in_bounds, src.dim(0).extent());
  ASSERT_EQ(slices, 3);
}

TEST(buffer, for_each_contiguous_slice_padded) {
  for (int padded_dim = 0; padded_dim < 2; ++padded_dim) {
    buffer<char, 3> buf({10, 20, 30});
    buf.allocate();
    buf.mutable_dim(padded_dim).set_bounds(0, 8);
    for_each_contiguous_slice(buf, [&](index_t slice_extent, char* slice) { std::fill_n(slice, slice_extent, 7); });
    ASSERT_TRUE(is_filled_buffer(buf, 7));
  }
}

TEST(buffer, for_each_contiguous_slice_non_innermost) {
  buffer<int, 3> buf({10, 20, 30});
  buf.allocate();
  std::swap(buf.mutable_dim(0), buf.mutable_dim(1));
  int slices = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, int* slice) {
    ASSERT_EQ(slice_extent, 10);
    slices++;
  });
  ASSERT_EQ(slices, buf.dim(0).extent() * buf.dim(2).extent());
}

template <typename T, typename Rng>
void test_for_each_contiguous_slice_fill(Rng& rng) {
  buffer<T, 4> dst;
  for (std::size_t d = 0; d < dst.rank; ++d) {
    dst.mutable_dim(d).set_min_extent(0, 5);
  }
  randomize_strides_and_padding(rng, dst, {-1, 1, true});
  dst.allocate();

  for_each_contiguous_slice(dst, [&](index_t slice_extent, T* dst) { std::fill_n(dst, slice_extent, 7); });

  ASSERT_TRUE(is_filled_buffer(dst, 7));
}

TEST(buffer, for_each_contiguous_slice_fill) {
  gtest_seeded_mt19937 rng;
  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    test_for_each_contiguous_slice_fill<char>(rng);
    test_for_each_contiguous_slice_fill<int>(rng);
  }
}

template <typename Src, typename Dst, typename Rng>
void test_for_each_contiguous_slice_copy(Rng& rng) {
  buffer<Src, 4> src;
  buffer<Dst, 4> dst;
  for (std::size_t d = 0; d < src.rank; ++d) {
    src.mutable_dim(d).set_min_extent(0, 3);
    dst.mutable_dim(d).set_min_extent(0, 3);
  }
  randomize_strides_and_padding(rng, src, {-1, 1, true, true});
  randomize_strides_and_padding(rng, dst, {-1, 1, false});
  init_random(rng, src);
  dst.allocate();

  for_each_contiguous_slice(
      dst,
      [&](index_t slice_extent, Dst* dst, const Src* src) {
        if (src) {
          std::copy_n(src, slice_extent, dst);
        } else {
          std::fill_n(dst, slice_extent, 0);
        }
      },
      src);

  for_each_index(dst, [&](const auto i) {
    auto src_i = i.subspan(0, src.rank);
    if (src.contains(src_i)) {
      ASSERT_EQ(dst(i), src(src_i));
    } else {
      ASSERT_EQ(dst(i), 0);
    }
  });
}

TEST(buffer, for_each_contiguous_slice_copy) {
  gtest_seeded_mt19937 rng;
  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    test_for_each_contiguous_slice_copy<char, char>(rng);
    test_for_each_contiguous_slice_copy<short, int>(rng);
    test_for_each_contiguous_slice_copy<int, int>(rng);
  }
}

template <typename Src, typename Dst, typename Rng>
void test_for_each_element_copy(Rng& rng) {
  buffer<Src, 4> src;
  buffer<Dst, 4> dst;
  for (std::size_t d = 0; d < src.rank; ++d) {
    src.mutable_dim(d).set_min_extent(0, 3);
    dst.mutable_dim(d).set_min_extent(0, 3);
  }
  randomize_strides_and_padding(rng, src, {-1, 1, true, true});
  randomize_strides_and_padding(rng, dst, {-1, 1, false});
  init_random(rng, src);
  dst.allocate();

  for_each_element([&](Dst* dst, const Src* src) { *dst = src ? *src : 0; }, dst, src);

  for_each_index(dst, [&](const auto i) {
    auto src_i = i.subspan(0, src.rank);
    if (src.contains(src_i)) {
      ASSERT_EQ(dst(i), src(src_i));
    } else {
      ASSERT_EQ(dst(i), 0);
    }
  });
}

TEST(buffer, for_each_element_copy) {
  gtest_seeded_mt19937 rng;
  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    test_for_each_element_copy<char, char>(rng);
    test_for_each_element_copy<short, int>(rng);
    test_for_each_element_copy<int, int>(rng);
  }
}

template <typename A, typename B, typename Dst, typename Rng>
void test_for_each_contiguous_slice_add(Rng& rng) {
  buffer<A, 4> a;
  buffer<B, 4> b;
  for (std::size_t d = 0; d < a.rank; ++d) {
    a.mutable_dim(d).set_min_extent(0, 5);
    b.mutable_dim(d).set_min_extent(0, 5);
  }

  buffer<Dst, 4> dst;
  for (std::size_t d = 0; d < a.rank; ++d) {
    dst.mutable_dim(d) = a.dim(d);
  }

  randomize_strides_and_padding(rng, a, {0, 1, true, true});
  randomize_strides_and_padding(rng, b, {0, 1, true, true});
  init_random(rng, a);
  init_random(rng, b);

  randomize_strides_and_padding(rng, dst, {-1, 0, false});
  dst.allocate();

  for_each_contiguous_slice(
      dst,
      [&](index_t slice_extent, Dst* dst, const A* a, const B* b) {
        for (index_t i = 0; i < slice_extent; ++i) {
          dst[i] = add_sat<Dst>(a[i], b[i]);
        }
      },
      a, b);
  for_each_index(
      dst, [&](const auto i) { ASSERT_EQ(dst(i), add_sat<Dst>(a(i.subspan(0, a.rank)), b(i.subspan(0, b.rank)))); });
}

TEST(buffer, for_each_contiguous_slice_add) {
  gtest_seeded_mt19937 rng;
  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    test_for_each_contiguous_slice_add<int, int, int>(rng);
    test_for_each_contiguous_slice_add<short, int, int>(rng);
    test_for_each_contiguous_slice_add<short, short, int>(rng);
  }
}

TEST(buffer, for_each_contiguous_slice_multi_fuse_lots) {
  // TODO: if/when buffer<> gets a move ctor, do this in a vector<>
  buffer<char, 3> buf1({10, 20, 30});
  buffer<char, 3> buf2({10, 20, 30});
  buffer<char, 3> buf3({10, 20, 30});
  buffer<char, 3> buf4({10, 20, 30});
  buffer<char, 3> buf5({10, 20, 30});
  buffer<char, 3> buf6({10, 20, 30});
  buffer<char, 3> buf7({10, 20, 30});
  buffer<char, 3> buf8({10, 20, 30});
  buffer<char, 3> buf9({10, 20, 30});
  buf1.allocate();
  buf2.allocate();
  buf3.allocate();
  buf4.allocate();
  buf5.allocate();
  buf6.allocate();
  buf7.allocate();
  buf8.allocate();
  buf9.allocate();
  int slices = 0;
  for_each_contiguous_slice(
      buf1,
      [&](index_t slice_extent, char* slice1, char* slice2, char* slice3, char* slice4, char* slice5, char* slice6,
          char* slice7, char* slice8, char* slice9) {
        std::fill_n(slice1, slice_extent, 1);
        std::fill_n(slice2, slice_extent, 2);
        std::fill_n(slice3, slice_extent, 3);
        std::fill_n(slice4, slice_extent, 4);
        std::fill_n(slice5, slice_extent, 5);
        std::fill_n(slice6, slice_extent, 6);
        std::fill_n(slice7, slice_extent, 7);
        std::fill_n(slice8, slice_extent, 8);
        std::fill_n(slice9, slice_extent, 9);
        slices++;
      },
      buf2, buf3, buf4, buf5, buf6, buf7, buf8, buf9);
  // These should fuse into a single slice
  ASSERT_EQ(slices, 1);
  ASSERT_TRUE(is_filled_buffer(buf1, 1));
  ASSERT_TRUE(is_filled_buffer(buf2, 2));
  ASSERT_TRUE(is_filled_buffer(buf3, 3));
  ASSERT_TRUE(is_filled_buffer(buf4, 4));
  ASSERT_TRUE(is_filled_buffer(buf5, 5));
  ASSERT_TRUE(is_filled_buffer(buf6, 6));
  ASSERT_TRUE(is_filled_buffer(buf7, 7));
  ASSERT_TRUE(is_filled_buffer(buf8, 8));
  ASSERT_TRUE(is_filled_buffer(buf9, 9));
}

TEST(buffer, for_each_element) {
  buffer<int, 2> buf({10, 20});
  buf.allocate();
  int elements = 0;
  for_each_element(
      [&](int* elt) {
        *elt = 7;
        elements++;
      },
      buf);
  int expected_elements = 1;
  for (std::size_t d = 0; d < buf.rank; ++d) {
    expected_elements *= buf.dim(d).extent();
  }
  ASSERT_EQ(elements, expected_elements);

  ASSERT_TRUE(is_filled_buffer(buf, 7));
}

TEST(buffer, for_each_element_rank_zero) {
  // Verify that zero-dimensional buffers work
  buffer<int, 0> buf({});
  buf.allocate();
  int elements = 0;
  for_each_element(
      [&](int* elt) {
        *elt = 1111;
        elements++;
      },
      buf);
  int expected_elements = 1;
  ASSERT_EQ(elements, expected_elements);
  ASSERT_EQ(buf(), 1111);
}

TEST(buffer, for_each_element_empty) {
  buffer<int, 2> buf({0, 20});
  buf.allocate();
  int elements = 0;
  for_each_element([&](int*) { elements++; }, buf);
  ASSERT_EQ(elements, 0);
}

template <typename T, std::size_t N>
void set_strides(buffer<T, N>& buf, int* permutation = nullptr, index_t* padding = nullptr, bool broadcast = false) {
  index_t stride = broadcast ? 0 : buf.elem_size;
  for (std::size_t i = 0; i < N; ++i) {
    dim& d = buf.mutable_dim(permutation ? permutation[i] : i);
    d.set_stride(stride);
    stride *= d.extent() + (padding ? padding[i] : 0);
    if (stride == 0) {
      stride = buf.elem_size;
    }
  }
}

TEST(buffer, for_each_element_fuzz) {
  gtest_seeded_mt19937 rng;

  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    constexpr int max_rank = 4;
    buffer<int, max_rank> bufs[3];
    for (buffer<int, max_rank>& buf : bufs) {
      buf.rank = random(rng, 0, max_rank);
      for (std::size_t d = 0; d < buf.rank; ++d) {
        buf.mutable_dim(d).set_bounds(random(rng, -4, 2), random(rng, -2, 4));
        buf.mutable_dim(d).set_stride(random(rng, 0, 4));
        buf.mutable_dim(d).set_fold_factor((rng() & 3) == 0 ? random(rng, 1, 4) : dim::unfolded);
      }
      buf.allocate();
    }
    for_each_element([](const void*, const void*, const void*) {}, bufs[0], bufs[1], bufs[2]);
    for_each_contiguous_slice(bufs[0], [](index_t, const void*, const void*, const void*) {}, bufs[1], bufs[2]);
  }
}

TEST(buffer, copy) {
  gtest_seeded_mt19937 rng;

  constexpr int max_rank = 4;
  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    int rank = random(rng, 0, max_rank);
    int elem_size = random(rng, 1, 12);

    buffer<void, max_rank> dst(rank, elem_size);
    for (int d = 0; d < rank; ++d) {
      dst.mutable_dim(d).set_min_extent(0, 5);
    }
    buffer<void, max_rank> src = dst;
    randomize_strides_and_padding(rng, src, {-1, 1, true});
    init_random(rng, src);

    // The padding can't be out of bounds, add one extra padding.
    buffer<void, max_rank> padding1 = dst;
    buffer<void, max_rank> padding2 = dst;
    randomize_strides_and_padding(rng, padding1, {1, 3, true});
    randomize_strides_and_padding(rng, padding2, {1, 3, true});
    init_random(rng, padding1);
    init_random(rng, padding2);

    randomize_strides_and_padding(rng, dst, {-1, 1, false});
    dst.allocate();

    slinky::copy(src, dst, padding1);
    for_each_index(dst, [&](auto i) {
      if (src.contains(i)) {
        ASSERT_EQ(memcmp(dst.address_at(i), src.address_at(i), elem_size), 0);
      } else {
        ASSERT_EQ(memcmp(dst.address_at(i), padding1.address_at(i), elem_size), 0);
      }
    });

    pad(src.dims, dst, padding2);
    for_each_index(dst, [&](auto i) {
      if (src.contains(i)) {
        // The src should not have been modified.
        ASSERT_EQ(memcmp(dst.address_at(i), src.address_at(i), elem_size), 0);
      } else {
        // But we should have new padding.
        ASSERT_EQ(memcmp(dst.address_at(i), padding2.address_at(i), elem_size), 0);
      }
    });
  }
}

TEST(buffer, copy_empty_src) {
  gtest_seeded_mt19937 rng;

  constexpr int rank = 4;
  constexpr int D = 5;

  for (int empty_dim = 0; empty_dim < rank; empty_dim++) {
    buffer<int, rank> src;
    for (int d = 0; d < rank; d++) {
      src.mutable_dim(0).set_min_extent(0, D);
    }
    src.mutable_dim(empty_dim).set_min_extent(std::numeric_limits<index_t>::max(), std::numeric_limits<index_t>::min());
    init_random(rng, src);

    buffer<int, rank> dst;
    for (int d = 0; d < rank; d++) {
      dst.mutable_dim(0).set_min_extent(0, D);
    }
    dst.allocate();
    copy(scalar<int>(7), dst);
    // The result of copying an empty buffer should be entirely padding.
    slinky::copy(src, dst, scalar<int>(3));
    ASSERT_TRUE(is_filled_buffer(dst, 3));
  }
}

TEST(buffer, copy_src_rank_greater) {
  gtest_seeded_mt19937 rng;

  // The dst is a broadcast in dimension 1, so dst has only index 0 in that dimension. That index may or may not be in
  // bounds of the src. When D = 1, dimension 0 gets sliced, leaving a rank 0 dst.
  for (index_t D : {5, 1}) {
    for (auto [y_min, y_max] : {std::pair<index_t, index_t>{-15, -1}, {1, 3}, {-2, 2}, {0, 0}, {-3, 0}}) {
      buffer<int, 2> src({D, y_max - y_min + 1});
      src.translate(0, y_min);
      init_random(rng, src);

      buffer<int, 1> dst({D});
      dst.allocate();
      copy(scalar<int>(7), dst);
      slinky::copy(src, dst, scalar<int>(3));
      for (index_t x = 0; x < D; ++x) {
        if (y_min <= 0 && 0 <= y_max) {
          ASSERT_EQ(dst(x), src(x, 0));
        } else {
          ASSERT_EQ(dst(x), 3);
        }
      }
    }
  }
}

TEST(can_fuse, empty) {
  // We only care that if we do fuse an empty dimension, that the result is empty.
  std::pair<dim, dim> empty_cases[] = {
      {dim{0, -1, 0}, dim::broadcast()},
      {dim::broadcast(), dim{0, -1, 0}},
      {dim{0, -1, 0}, dim{0, -1, 0}},
      {dim{0, -1, 1}, dim{0, 3, 1}},
      {dim{0, 3, 1}, dim{0, -1, 4}},
  };
  for (const auto& [d0, d1] : empty_cases) {
    if (can_fuse(d0, d1)) {
      EXPECT_TRUE(fuse(d0, d1).empty());
    }
  }
}

TEST(can_fuse, contiguous_dense) {
  // 1D to 2D contiguous dense dimensions.
  EXPECT_TRUE(can_fuse(dim{0, 9, 1}, dim{0, 4, 10}));
  EXPECT_TRUE(can_fuse(dim{0, 9, 2}, dim{0, 4, 20}));

  // Non-contiguous stride mismatch.
  EXPECT_FALSE(can_fuse(dim{0, 9, 1}, dim{0, 4, 11}));
  EXPECT_FALSE(can_fuse(dim{0, 9, 1}, dim{0, 4, 9}));
  EXPECT_FALSE(can_fuse(dim{0, 9, 2}, dim{0, 4, 10}));
}

TEST(can_fuse, extent_1) {
  // Outer dimension extent 1: any stride matches since outer takes only 1 index.
  EXPECT_TRUE(can_fuse(dim{0, 9, 1}, dim{0, 0, 100}));
  EXPECT_TRUE(can_fuse(dim{0, 9, 1}, dim{0, 0, 0}));
  EXPECT_TRUE(can_fuse(dim{0, 9, 2}, dim{0, 0, 5}));

  // Inner dimension extent 1: outer stride must match inner.stride * 1.
  EXPECT_TRUE(can_fuse(dim{0, 0, 10}, dim{0, 4, 10}));
  EXPECT_FALSE(can_fuse(dim{0, 0, 10}, dim{0, 4, 20}));

  // Both extent 1.
  EXPECT_TRUE(can_fuse(dim{0, 0, 5}, dim{0, 0, 100}));
}

TEST(can_fuse, broadcast) {
  // Both broadcast.
  EXPECT_TRUE(can_fuse(dim{0, 9, 0}, dim{0, 4, 0}));

  // Inner broadcast, outer non-broadcast.
  EXPECT_FALSE(can_fuse(dim{0, 9, 0}, dim{0, 4, 5}));

  // Outer broadcast (extent > 1), inner non-broadcast.
  EXPECT_FALSE(can_fuse(dim{0, 9, 1}, dim{0, 4, 0}));

  // dim::broadcast() helper (extent 1, stride 0).
  EXPECT_TRUE(can_fuse(dim{0, 9, 1}, dim::broadcast()));
  EXPECT_FALSE(can_fuse(dim::broadcast(), dim{0, 9, 1}));
  EXPECT_TRUE(can_fuse(dim::broadcast(), dim::broadcast()));
}

TEST(can_fuse, folded) {
  // Folded outer dimension contiguous.
  EXPECT_TRUE(can_fuse(dim{0, 9, 1}, dim{0, 9, 10, /*fold_factor=*/5}));
  EXPECT_FALSE(can_fuse(dim{0, 9, 1}, dim{0, 9, 15, /*fold_factor=*/5}));

  // Folded outer dimension with non-zero offset alignment.
  EXPECT_FALSE(can_fuse(dim{0, 9, 1}, dim{2, 2, 5, /*fold_factor=*/3}));
  EXPECT_TRUE(can_fuse(dim{0, 9, 1}, dim{2, 2, 10, /*fold_factor=*/3}));

  // Folded inner dimension is not supported.
  EXPECT_FALSE(can_fuse(dim{0, 9, 1, /*fold_factor=*/5}, dim{0, 4, 10}));
  EXPECT_FALSE(can_fuse(dim{0, 2, 1, /*fold_factor=*/5}, dim{0, 4, 3}));
}

TEST(can_fuse, non_zero_bounds) {
  // Positive non-zero bounds.
  EXPECT_TRUE(can_fuse(dim{10, 19, 3}, dim{5, 8, 30}));
  EXPECT_FALSE(can_fuse(dim{10, 19, 3}, dim{5, 8, 25}));

  // Negative bounds.
  EXPECT_TRUE(can_fuse(dim{-5, 4, 2}, dim{-3, 3, 20}));
  EXPECT_FALSE(can_fuse(dim{-5, 4, 2}, dim{-3, 3, 15}));
}

TEST(can_fuse, negative_strides) {
  EXPECT_TRUE(can_fuse(dim{0, 9, -2}, dim{0, 4, -20}));
  EXPECT_FALSE(can_fuse(dim{0, 9, -2}, dim{0, 4, 20}));
  EXPECT_FALSE(can_fuse(dim{0, 9, 2}, dim{0, 4, -20}));
}

bool can_fuse_oracle(const dim& d0, const dim& d1) {
  dim fused;
  fused.set_range(d1.begin() * d0.extent(), d1.end() * d0.extent());
  fused.set_stride(d0.stride());
  if (d1.fold_factor() != dim::unfolded) {
    fused.set_fold_factor(d1.fold_factor() * d0.extent());
  }

  for (int i = d0.min(); i <= d0.max(); ++i) {
    for (int j = d1.min(); j <= d1.max(); ++j) {
      int fused_i = (j - d1.min()) * d0.extent() + i - d0.min() + fused.min();
      if (fused.flat_offset_bytes(fused_i) != d0.flat_offset_bytes(i) + d1.flat_offset_bytes(j)) return false;
    }
  }
  return true;
}

TEST(can_fuse, all) {
  const int all_bounds[] = {0, 1, 2, 3, 4};
  const int all_strides[] = {0, 1, 2, 3, 4};
  for (int min0 : all_bounds) {
    for (int max0 : all_bounds) {
      if (max0 < min0) continue;
      for (int stride0 : all_strides) {
        for (int min1 : all_bounds) {
          for (int max1 : all_bounds) {
            if (max1 < min1) continue;
            for (int stride1 : all_strides) {
              dim d0(min0, max0, stride0);
              dim d1(min1, max1, stride1);
              if (can_fuse_oracle(d0, d1)) {
                ASSERT_TRUE(can_fuse(d0, d1)) << "d0=" << d0 << ", d1=" << d1;
              } else {
                ASSERT_FALSE(can_fuse(d0, d1)) << "d0=" << d0 << ", d1=" << d1;
              }
            }
          }
        }
      }
    }
  }
}

TEST(fuse_contiguous_dims, fuse0) {
  buffer<int, 1> a({}), b({});
  ASSERT_EQ(fuse_contiguous_dims(a, b), 0);
  ASSERT_EQ(a.rank, 0);
  ASSERT_EQ(b.rank, 0);
}

TEST(fuse_contiguous_dims, fuse1) {
  buffer<int, 1> a({3}), b({3});
  ASSERT_EQ(fuse_contiguous_dims(a, b), 0);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 3);
  ASSERT_EQ(b.dim(0).extent(), 3);
}

TEST(fuse_contiguous_dims, fuse2) {
  buffer<int, 2> a({4, 5}), b({4, 5});
  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 4 * 5);
  ASSERT_EQ(b.dim(0).extent(), 4 * 5);
}

TEST(fuse_contiguous_dims, fuse2_with_broadcast) {
  buffer<int, 2> a({4, 5});
  buffer<int, 0> b;
  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 0);
  ASSERT_EQ(a.dim(0).extent(), 4 * 5);
}

TEST(fuse_contiguous_dims, fuse3_with_broadcast) {
  buffer<int, 3> a({4, 5, 6});
  buffer<int, 1> b({4});
  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 4);
  ASSERT_EQ(a.dim(1).extent(), 5 * 6);
  ASSERT_EQ(b.dim(0).extent(), 4);
}

TEST(fuse_contiguous_dims, cant_fuse2_with_broadcast) {
  buffer<int, 2> a({4, 5});
  buffer<int, 1> b({4});
  ASSERT_EQ(fuse_contiguous_dims(a, b), 0);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 4);
  ASSERT_EQ(a.dim(1).extent(), 5);
  ASSERT_EQ(b.dim(0).extent(), 4);
}

TEST(fuse_contiguous_dims, fuse3) {
  buffer<int, 3> a({6, 7, 8}), b({6, 7, 8});
  ASSERT_EQ(fuse_contiguous_dims(a, b), 2);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 6 * 7 * 8);
  ASSERT_EQ(b.dim(0).extent(), 6 * 7 * 8);
}

TEST(fuse_contiguous_dims, fuse_folded) {
  buffer<int, 3> a({6, 7, 8}), b({6, 7, 8});
  a.mutable_dim(2).set_fold_factor(3);
  ASSERT_EQ(fuse_contiguous_dims(a, b), 2);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 6 * 7 * 8);
  ASSERT_EQ(a.dim(0).fold_factor(), 6 * 7 * 3);
  ASSERT_EQ(b.dim(0).extent(), 6 * 7 * 8);
  ASSERT_EQ(b.dim(0).fold_factor(), dim::unfolded);
}

TEST(fuse_contiguous_dims, fuse_broadcasted) {
  buffer<int, 3> a({6, 1, 1}), b({6, 1, 1});
  a.mutable_dim(1) = dim::broadcast();
  a.mutable_dim(2) = dim::broadcast();
  b.mutable_dim(1) = dim::broadcast();
  b.mutable_dim(2) = dim::broadcast();

  ASSERT_EQ(fuse_contiguous_dims(a, b), 2);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 6);
  ASSERT_EQ(a.dim(0).stride(), 4);
  ASSERT_EQ(b.dim(0).extent(), 6);
  ASSERT_EQ(b.dim(0).stride(), 4);
}

TEST(fuse_contiguous_dims, fuse_bounded_and_unbounded_broadcasts) {
  buffer<int, 2> a, b;
  // Bounded broadcasts
  a.mutable_dim(0) = dim(0, 5, 0);
  b.mutable_dim(0) = dim(0, 5, 0);
  // Unbounded broadcasts
  a.mutable_dim(1) = dim::broadcast();
  b.mutable_dim(1) = dim::broadcast();

  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0), dim(0, 5, 0));
  ASSERT_EQ(b.dim(0), dim(0, 5, 0));
}

TEST(fuse_contiguous_dims, fuse_implicit_broadcasted) {
  buffer<int, 3> a({6, 1, 1}), b({6});
  a.mutable_dim(1) = dim::broadcast();
  a.mutable_dim(2) = dim::broadcast();

  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 6);
  ASSERT_EQ(a.dim(0).stride(), 4);
  ASSERT_EQ(a.dim(1).stride(), 0);
  ASSERT_EQ(b.dim(0).extent(), 6);
  ASSERT_EQ(b.dim(0).stride(), 4);
}

TEST(fuse_contiguous_dims, fuse_extent1) {
  buffer<char, 3> a({1, 4, 3}), b({1, 3, 4});

  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
  ASSERT_EQ(a.dim(0).extent(), 4);
  ASSERT_EQ(a.dim(0).stride(), 1);
  ASSERT_EQ(a.dim(1).extent(), 3);
  ASSERT_EQ(a.dim(1).stride(), 4);
  ASSERT_EQ(b.dim(0).extent(), 3);
  ASSERT_EQ(b.dim(0).stride(), 1);
  ASSERT_EQ(b.dim(1).extent(), 4);
  ASSERT_EQ(b.dim(1).stride(), 3);
}

TEST(fuse_contiguous_dims, cant_fuse_extent1) {
  buffer<char, 3> a({1, 4, 3}), b({1, 3, 4});
  a.mutable_dim(1).set_stride(0);

  ASSERT_EQ(fuse_contiguous_dims(a, b), 0);
  ASSERT_EQ(a.rank, 3);
  ASSERT_EQ(b.rank, 3);
}

TEST(fuse_contiguous_dims, cant_fuse) {
  buffer<int, 4> a({2, 3, 4, 5}), b({2, 3, 4, 5});
  ASSERT_NE(a.dim(0).stride(), 0);
  ASSERT_NE(a.dim(0).stride(), a.dim(1).stride());
  std::swap(a.mutable_dim(2), a.mutable_dim(3));
  std::swap(b.mutable_dim(2), b.mutable_dim(3));
  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 3);
  ASSERT_EQ(b.rank, 3);
  ASSERT_EQ(a.dim(0).extent(), 6);
  ASSERT_EQ(a.dim(1).extent(), 5);
  ASSERT_EQ(a.dim(2).extent(), 4);
  ASSERT_EQ(b.dim(0).extent(), 6);
  ASSERT_EQ(b.dim(1).extent(), 5);
  ASSERT_EQ(b.dim(2).extent(), 4);
}

TEST(fuse_contiguous_dims, cant_fuse_broadcasted_inner) {
  buffer<int, 3> a({1, 7, 8}), b({6, 7, 8});
  a.mutable_dim(0) = dim::broadcast();
  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
  ASSERT_EQ(a.dim(0).stride(), 0);
  ASSERT_EQ(a.dim(1).extent(), 7 * 8);
  ASSERT_EQ(a.dim(1).stride(), 4);
  ASSERT_EQ(b.dim(0).extent(), 6);
  ASSERT_EQ(b.dim(0).stride(), 4);
  ASSERT_EQ(b.dim(1).extent(), 7 * 8);
  ASSERT_EQ(b.dim(1).stride(), 24);
}

TEST(fuse_contiguous_dims, cant_fuse_broadcasted_outer) {
  buffer<int, 3> a({6, 7, 1}), b({6, 7, 8});
  a.mutable_dim(2) = dim::broadcast();
  ASSERT_EQ(fuse_contiguous_dims(a, b), 1);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
  ASSERT_EQ(a.dim(0).extent(), 6 * 7);
  ASSERT_EQ(a.dim(0).stride(), 4);
  ASSERT_EQ(a.dim(1).stride(), 0);
  ASSERT_EQ(b.dim(0).extent(), 6 * 7);
  ASSERT_EQ(b.dim(0).stride(), 4);
  ASSERT_EQ(b.dim(1).extent(), 8);
  ASSERT_EQ(b.dim(1).stride(), 6 * 7 * 4);
}

TEST(fuse_contiguous_dims, fuse_sets) {
  buffer<int, 4> a({2, 3, 4, 5}), b({2, 3, 4, 5});
  ASSERT_NE(a.dim(0).stride(), 0);
  ASSERT_NE(a.dim(0).stride(), a.dim(1).stride());
  const int dims_sets[] = {0, 0, 0, 1};
  ASSERT_EQ(fuse_contiguous_dims(dims_sets, a, b), 2);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
  ASSERT_EQ(a.dim(0).extent(), 24);
  ASSERT_EQ(a.dim(1).extent(), 5);
  ASSERT_EQ(b.dim(0).extent(), 24);
  ASSERT_EQ(b.dim(1).extent(), 5);
}

TEST(fuse_contiguous_dims, cant_fuse_sets) {
  buffer<int, 4> a({2, 3, 4, 5}), b({2, 3, 4, 5});
  ASSERT_NE(a.dim(0).stride(), 0);
  ASSERT_NE(a.dim(0).stride(), a.dim(1).stride());
  const int dims_sets[] = {0, 1, 0, 1};
  ASSERT_EQ(fuse_contiguous_dims(dims_sets, a, b), 0);
  ASSERT_EQ(a.rank, 4);
  ASSERT_EQ(b.rank, 4);
}

TEST(fuse_contiguous_dims, cant_fuse_mismatched_bounds) {
  buffer<int, 2> a({2, 3}), b({2, 3});
  buffer<int> c, d;
  a.crop(0, 1, 1);
  ASSERT_EQ(fuse_contiguous_dims(a, b), 0);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
  // In this case, we have buffers with smaller rank in between the buffers with
  // mismatched dimensions.
  ASSERT_EQ(fuse_contiguous_dims(a, c, b, d), 0);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
}

TEST(optimize_dims, trailing_extent_1) {
  buffer<int, 3> a({6, 1, 1}), b({3});

  ASSERT_EQ(optimize_dims(a, b), 2);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 6);
  ASSERT_EQ(a.dim(0).stride(), 4);
  ASSERT_EQ(b.dim(0).extent(), 3);
  ASSERT_EQ(b.dim(0).stride(), 4);
}

TEST(optimize_dims, leading_extent_1) {
  buffer<int, 3> a({1, 1, 6}), b({1, 1, 3});

  ASSERT_EQ(optimize_dims(a, b), 2);
  ASSERT_EQ(a.rank, 1);
  ASSERT_EQ(b.rank, 1);
  ASSERT_EQ(a.dim(0).extent(), 6);
  ASSERT_EQ(a.dim(0).stride(), 4);
  ASSERT_EQ(b.dim(0).extent(), 3);
  ASSERT_EQ(b.dim(0).stride(), 4);
}

TEST(optimize_dims, extent_1) {
  buffer<int, 3> a({2, 1, 6}), b({3, 1, 3});

  ASSERT_EQ(optimize_dims(a, b), 1);
  ASSERT_EQ(a.rank, 2);
  ASSERT_EQ(b.rank, 2);
  ASSERT_EQ(a.dim(0).extent(), 2);
  ASSERT_EQ(a.dim(0).stride(), 4);
  ASSERT_EQ(b.dim(0).extent(), 3);
  ASSERT_EQ(b.dim(0).stride(), 4);
  ASSERT_EQ(a.dim(1).extent(), 6);
  ASSERT_EQ(a.dim(1).stride(), 8);
  ASSERT_EQ(b.dim(1).extent(), 3);
  ASSERT_EQ(b.dim(1).stride(), 12);
}

TEST(buffer, init_strides_overflow_multiplication) {
  buffer<int, 2> buf;
  buf.elem_size = sizeof(int);

  buf.mutable_dim(0).set_min_extent(0, 10);
  buf.mutable_dim(0).set_stride(sizeof(int));

  index_t max_val = std::numeric_limits<index_t>::max();
  buf.mutable_dim(1).set_min_extent(0, 2);
  buf.mutable_dim(1).set_stride(max_val - 5);

  std::optional<std::size_t> size = buf.init_strides();
  ASSERT_EQ(size, std::nullopt);
}

TEST(buffer, init_strides_overflow_accumulation) {
  buffer<int, 2> buf;
  buf.elem_size = sizeof(int);

  index_t max_val = std::numeric_limits<index_t>::max();
  index_t safe_large_stride = max_val / 3 * 2;

  buf.mutable_dim(0).set_min_extent(0, 2);
  buf.mutable_dim(0).set_stride(safe_large_stride);

  buf.mutable_dim(1).set_min_extent(0, 2);
  buf.mutable_dim(1).set_stride(safe_large_stride);

  std::optional<std::size_t> size = buf.init_strides();
  ASSERT_EQ(size, std::nullopt);
}

TEST(buffer, init_strides_overflow_rank0_alignment) {
  buffer<int, 0> buf;
  buf.elem_size = std::numeric_limits<std::size_t>::max() - 10;

  std::optional<std::size_t> size = buf.init_strides(16);
  ASSERT_EQ(size, std::nullopt);
}

TEST(buffer, empty_dimension_bounds) {
  buffer<int, 2> buf;
  buf.elem_size = sizeof(int);

  // Dimension 0 is safe
  buf.mutable_dim(0).set_min_extent(0, 10);
  buf.mutable_dim(0).set_stride(sizeof(int));

  // Dimension 1 is empty (extent 0) but has a huge/overflowing stride!
  index_t max_val = std::numeric_limits<index_t>::max();
  buf.mutable_dim(1).set_min_extent(0, 0);
  buf.mutable_dim(1).set_stride(max_val - 1);

  // Validate the buffer (base is null, so it only checks bounds)
  // Since it has an empty dimension, it should reset bounds to [0, 0] and
  // return true (success)!
  ASSERT_TRUE(validate_buffer(buf));

  // Let's verify the size is indeed 0
  ASSERT_EQ(buf.size_bytes(), 0);
}

TEST(buffer, validation_rank0) {
  buffer<int, 0> buf;
  buf.allocate();
  ASSERT_TRUE(validate_buffer(buf));
}

TEST(buffer, validation_negative_strides_safe) {
  buffer<int, 1> buf;
  buf.elem_size = sizeof(int);
  buf.mutable_dim(0).set_min_extent(0, 10);
  buf.mutable_dim(0).set_stride(-static_cast<index_t>(sizeof(int)));

  // Set a safe base pointer that can accommodate -36 bytes offset
  buf.raw_buffer::base = reinterpret_cast<void*>(100);

  ASSERT_TRUE(validate_buffer(buf));
}

TEST(buffer, validation_negative_strides_underflow) {
  buffer<int, 1> buf;
  buf.elem_size = sizeof(int);
  buf.mutable_dim(0).set_min_extent(0, 10);
  buf.mutable_dim(0).set_stride(-static_cast<index_t>(sizeof(int)));

  // Set an unsafe base pointer (only 20 bytes, but we need 36 bytes for
  // negative offsets!)
  buf.raw_buffer::base = reinterpret_cast<void*>(20);

  ASSERT_FALSE(validate_buffer(buf));
}

TEST(buffer, max_rank_traits) {
  static_assert(raw_buffer::max_rank == dynamic_extent);
  static_assert(scalar<int>::max_rank == 0);
  static_assert(buffer<int>::max_rank == dynamic_extent);
  static_assert(buffer<const float>::max_rank == dynamic_extent);
  static_assert(buffer<int, 0>::max_rank == 0);
  static_assert(buffer<int, 1>::max_rank == 1);
  static_assert(buffer<int, 4>::max_rank == 4);
  static_assert(buffer<void, 8>::max_rank == 8);

  // Verify raw_buffer::cast preserves dynamic_extent max_rank.
  buffer<int, 2> buf({3, 4});
  buf.allocate();
  const raw_buffer& raw = buf;
  const auto& typed = raw.cast<int>();
  static_assert(std::decay_t<decltype(typed)>::max_rank == dynamic_extent);
  ASSERT_EQ(typed.rank, 2);
}

TEST(buffer, for_each_element_rank0_with_higher_rank_extra) {
  buffer<int, 0> dst({});
  dst.allocate();
  dst() = 0;

  // Extra buffer contains index 0 in dim 0.
  buffer<int, 1> in_bounds({5});
  in_bounds.translate(-2);
  in_bounds.allocate();
  for (index_t i = -2; i <= 2; ++i)
    in_bounds(i) = static_cast<int>(i + 100);

  for_each_element([](int* d, const int* s) { *d = s ? *s : -1; }, dst, in_bounds);
  ASSERT_EQ(dst(), 100);

  // Same via explicit MaxRank on raw_buffer.
  const raw_buffer& dst_raw = dst;
  const raw_buffer& in_raw = in_bounds;
  dst() = 0;
  for_each_element<1>(
      [](void* d, const void* s) { *static_cast<int*>(d) = s ? *static_cast<const int*>(s) : -1; }, dst_raw, in_raw);
  ASSERT_EQ(dst(), 100);

  // Extra buffer does NOT contain index 0 in dim 0.
  buffer<int, 1> oob({5});
  oob.translate(3);
  oob.allocate();
  dst() = 999;
  for_each_element([](int* d, const int* s) { *d = s ? *s : -1; }, dst, oob);
  ASSERT_EQ(dst(), -1);
}

TEST(buffer, for_each_element_extent1_between_contiguous) {
  // dim 0: [0, 3], stride 4; dim 1: [0, 0] (extent 1), stride 999; dim 2: [0, 2], stride 16.
  buffer<int, 3> buf({4, 1, 3});
  buf.mutable_dim(0).set_stride(sizeof(int));
  buf.mutable_dim(1).set_stride(999 * sizeof(int));
  buf.mutable_dim(2).set_stride(4 * sizeof(int));
  buf.allocate();

  int slices = 0;
  index_t total_extent = 0;
  for_each_contiguous_slice(buf, [&](index_t slice_extent, int* p) {
    for (index_t i = 0; i < slice_extent; ++i) {
      p[i] = static_cast<int>(total_extent + i);
    }
    total_extent += slice_extent;
    ++slices;
  });
  ASSERT_EQ(slices, 1);
  ASSERT_EQ(total_extent, 12);
  for (int z = 0; z < 3; ++z) {
    for (int x = 0; x < 4; ++x) {
      ASSERT_EQ(buf(x, 0, z), z * 4 + x);
    }
  }
}

TEST(buffer, for_each_element_multi_bufs_bounded_and_dynamic) {
  // Test 5 and 7 buffers (exceeding max_bufs_size = 4) with non-contiguous 3D layout.
  constexpr std::size_t kRank = 3;
  auto make_padded = [](int seed) {
    buffer<int, kRank> b({3, 2, 4});
    b.mutable_dim(0).set_stride(sizeof(int) * 2);
    b.mutable_dim(1).set_stride(sizeof(int) * 7);
    b.mutable_dim(2).set_stride(sizeof(int) * 19);
    b.allocate();
    int v = seed;
    for (int z = 0; z < 4; ++z) {
      for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 3; ++x) {
          b(x, y, z) = v++;
        }
      }
    }
    return b;
  };

  auto out_bounded = make_padded(0);
  auto out_dynamic = make_padded(0);
  auto a = make_padded(10);
  auto b = make_padded(20);
  auto c = make_padded(30);
  auto d = make_padded(40);
  auto e = make_padded(50);
  auto f = make_padded(60);

  auto fn = [](void* o, const void* p1, const void* p2, const void* p3, const void* p4, const void* p5,
                const void* p6) {
    *static_cast<int*>(o) = *static_cast<const int*>(p1) + *static_cast<const int*>(p2) + *static_cast<const int*>(p3) +
                            *static_cast<const int*>(p4) + *static_cast<const int*>(p5) + *static_cast<const int*>(p6);
  };

  for_each_element<kRank>(fn, static_cast<const raw_buffer&>(out_bounded), static_cast<const raw_buffer&>(a),
      static_cast<const raw_buffer&>(b), static_cast<const raw_buffer&>(c), static_cast<const raw_buffer&>(d),
      static_cast<const raw_buffer&>(e), static_cast<const raw_buffer&>(f));

  for_each_element(fn, static_cast<const raw_buffer&>(out_dynamic), static_cast<const raw_buffer&>(a),
      static_cast<const raw_buffer&>(b), static_cast<const raw_buffer&>(c), static_cast<const raw_buffer&>(d),
      static_cast<const raw_buffer&>(e), static_cast<const raw_buffer&>(f));

  for (int z = 0; z < 4; ++z) {
    for (int y = 0; y < 2; ++y) {
      for (int x = 0; x < 3; ++x) {
        ASSERT_EQ(out_bounded(x, y, z), out_dynamic(x, y, z));
        ASSERT_EQ(out_bounded(x, y, z), a(x, y, z) + b(x, y, z) + c(x, y, z) + d(x, y, z) + e(x, y, z) + f(x, y, z));
      }
    }
  }
}

template <std::size_t MaxRank>
void test_bounded_vs_dynamic_equivalence(gtest_seeded_mt19937& rng, int iters) {
  for (int iter = 0; iter < iters; ++iter) {
    const std::size_t rank = random(rng, 0, static_cast<int>(MaxRank));
    buffer<int, MaxRank> dst_bounded(rank);
    buffer<int, MaxRank> dst_dynamic(rank);
    buffer<int, MaxRank> src1(random(rng, 0, static_cast<int>(MaxRank)));
    buffer<int, MaxRank> src2(random(rng, 0, static_cast<int>(MaxRank)));

    for (std::size_t d = 0; d < dst_bounded.rank; ++d) {
      dst_bounded.mutable_dim(d).set_min_extent(random(rng, -2, 2), random(rng, 0, 3));
      dst_dynamic.mutable_dim(d) = dst_bounded.dim(d);
    }
    for (std::size_t d = 0; d < src1.rank; ++d) {
      src1.mutable_dim(d).set_min_extent(random(rng, -3, 3), random(rng, 0, 4));
    }
    for (std::size_t d = 0; d < src2.rank; ++d) {
      src2.mutable_dim(d).set_min_extent(random(rng, -3, 3), random(rng, 0, 4));
    }

    randomize_strides_and_padding(rng, src1, {-1, 1, true, true});
    randomize_strides_and_padding(rng, src2, {-1, 1, true, true});
    init_random(rng, src1);
    init_random(rng, src2);

    randomize_strides_and_padding(rng, dst_bounded, {-1, 1, false});
    for (std::size_t d = 0; d < dst_bounded.rank; ++d) {
      dst_dynamic.mutable_dim(d) = dst_bounded.dim(d);
    }
    dst_bounded.allocate();
    dst_dynamic.allocate();
    copy(scalar<int>(0), dst_bounded);
    copy(scalar<int>(0), dst_dynamic);

    auto elem_fn = [](void* d, const void* s1, const void* s2) {
      uint32_t v1 = s1 ? static_cast<uint32_t>(*static_cast<const int*>(s1)) : 13u;
      uint32_t v2 = s2 ? static_cast<uint32_t>(*static_cast<const int*>(s2)) : 29u;
      *static_cast<int*>(d) = static_cast<int>(v1 * 3u + v2);
    };

    for_each_element<MaxRank>(elem_fn, dst_bounded, src1, src2);
    for_each_element(elem_fn, static_cast<const raw_buffer&>(dst_dynamic), static_cast<const raw_buffer&>(src1),
        static_cast<const raw_buffer&>(src2));

    for_each_index(dst_bounded, [&](auto i) { ASSERT_EQ(dst_bounded(i), dst_dynamic(i)); });

    // Also test for_each_contiguous_slice equivalence.
    copy(scalar<int>(0), dst_bounded);
    copy(scalar<int>(0), dst_dynamic);
    auto slice_fn = [](index_t extent, void* d, const void* s1, const void* s2) {
      int* dp = static_cast<int*>(d);
      const int* p1 = static_cast<const int*>(s1);
      const int* p2 = static_cast<const int*>(s2);
      for (index_t k = 0; k < extent; ++k) {
        uint32_t v1 = p1 ? static_cast<uint32_t>(p1[k]) : 13u;
        uint32_t v2 = p2 ? static_cast<uint32_t>(p2[k]) : 29u;
        dp[k] = static_cast<int>(v1 * 5u + v2);
      }
    };
    for_each_contiguous_slice<MaxRank>(dst_bounded, slice_fn, src1, src2);
    for_each_contiguous_slice(static_cast<const raw_buffer&>(dst_dynamic), slice_fn,
        static_cast<const raw_buffer&>(src1), static_cast<const raw_buffer&>(src2));

    for_each_index(dst_bounded, [&](auto i) { ASSERT_EQ(dst_bounded(i), dst_dynamic(i)); });
  }
}

TEST(buffer, for_each_bounded_vs_dynamic_equivalence) {
  gtest_seeded_mt19937 rng;
  test_bounded_vs_dynamic_equivalence<0>(rng, 50);
  test_bounded_vs_dynamic_equivalence<1>(rng, 100);
  test_bounded_vs_dynamic_equivalence<2>(rng, 100);
  test_bounded_vs_dynamic_equivalence<3>(rng, 100);
  test_bounded_vs_dynamic_equivalence<4>(rng, 100);
  test_bounded_vs_dynamic_equivalence<8>(rng, 50);
}

TEST(buffer, for_each_element_negative_strides_and_completely_oob) {
  buffer<int, 2> dst({4, 3});
  dst.mutable_dim(0).set_stride(-static_cast<index_t>(sizeof(int)));
  dst.mutable_dim(1).set_stride(-static_cast<index_t>(4 * sizeof(int)));
  std::vector<int> dst_mem(12, 0);
  dst.raw_buffer::base = &dst_mem[11];

  buffer<int, 2> src_oob({4, 3});
  src_oob.translate(10, 0);  // Completely out of bounds in dim 0.
  src_oob.allocate();

  int count = 0;
  for_each_element(
      [&](int* d, const int* s) {
        ASSERT_EQ(s, nullptr);
        *d = ++count;
      },
      dst, src_oob);
  ASSERT_EQ(count, 12);
  for (int i = 0; i < 12; ++i) {
    ASSERT_EQ(dst_mem[11 - i], i + 1);
  }
}

}  // namespace slinky
