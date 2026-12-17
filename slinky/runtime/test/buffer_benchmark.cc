#include <benchmark/benchmark.h>

#include <cassert>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include "slinky/base/span.h"
#include "slinky/base/util.h"
#include "slinky/runtime/buffer.h"

namespace slinky {

constexpr int padding_size = 64;  // one cache line, barely matters

std::vector<index_t> state_to_vector(std::size_t max_size, const benchmark::State& state) {
  std::vector<index_t> vec(max_size);
  for (std::size_t i = 0; i < max_size; ++i) {
    vec[i] = state.range(i);
  }
  while (vec.back() == -1) {
    vec.pop_back();
  }
  return vec;
}

template <typename T, std::size_t N>
void allocate_buffer(buffer<T, N>& buf, const std::vector<index_t>& extents, index_t dim_0_padding = 0) {
  assert(extents.size() <= N);
  index_t stride = buf.elem_size;
  buf.rank = extents.size();
  for (std::size_t d = 0; d < extents.size(); ++d) {
    buf.mutable_dim(d).set_min_extent(0, extents[d]);
    buf.mutable_dim(d).set_stride(stride);
    stride *= buf.dim(d).extent() + (d == 0 ? dim_0_padding : 0);
  }
  buf.allocate();
}

template <typename Fn>
SLINKY_NO_INLINE void no_inline(Fn&& fn) {
  fn();
}

void BM_memset(benchmark::State& state) {
  std::size_t size = state.range(0);
  char* dst = new char[size];

  for (auto _ : state) {
    no_inline([=]() { memset(dst, 0, size); });
  }

  benchmark::DoNotOptimize(dst);

  delete[] dst;
}

BENCHMARK(BM_memset)->Arg(1024);

void BM_fill(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(4, state);

  scalar<int> five(5);
  five.elem_size = extents[0];

  buffer<void, 3> dst(3, extents[0]);
  extents.erase(extents.begin());
  allocate_buffer(dst, extents);

  for (auto _ : state) {
    copy(five, dst);
  }
}

BENCHMARK(BM_fill)->Args({1, 256, 4, -1});
BENCHMARK(BM_fill)->Args({2, 128, 4, -1});
BENCHMARK(BM_fill)->Args({4, 64, 4, -1});
BENCHMARK(BM_fill)->Args({1, 64, 4, 4});
BENCHMARK(BM_fill)->Args({2, 32, 4, 4});
BENCHMARK(BM_fill)->Args({4, 16, 4, 4});

void BM_fill_padded(benchmark::State& state) {
  buffer<char, 3> dst;
  allocate_buffer(dst, state_to_vector(3, state), padding_size);

  scalar<char> five(5);

  for (auto _ : state) {
    copy(five, dst);
  }
}

BENCHMARK(BM_fill_padded)->Args({256, 4, -1});
BENCHMARK(BM_fill_padded)->Args({64, 4, 4});

void BM_pad(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> dst;
  allocate_buffer(dst, extents);

  buffer<char, 3> src(extents);
  for (std::size_t d = 0; d < src.rank; ++d) {
    src.mutable_dim(d).set_bounds(1, extents[d] - 2);
  }

  scalar<char> five(5);

  for (auto _ : state) {
    pad(src.dims, dst, five);
  }
}

BENCHMARK(BM_pad)->Args({256, 4, -1});
BENCHMARK(BM_pad)->Args({64, 4, 4});

void BM_memcpy(benchmark::State& state) {
  std::size_t size = state.range(0);
  char* src = new char[size];
  char* dst = new char[size];

  memset(src, 0, size);
  memset(dst, 0, size);

  for (auto _ : state) {
    no_inline([=]() { memcpy(dst, src, size); });
  }

  benchmark::DoNotOptimize(src);
  benchmark::DoNotOptimize(dst);

  delete[] src;
  delete[] dst;
}

BENCHMARK(BM_memcpy)->Arg(1024);

void BM_copy(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> src;
  buffer<char, 3> dst;
  allocate_buffer(src, extents);
  allocate_buffer(dst, extents);

  for (auto _ : state) {
    copy(src, dst);
  }
}

BENCHMARK(BM_copy)->Args({256, 4, -1});
BENCHMARK(BM_copy)->Args({64, 4, 4});

void BM_copy_padded(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> src;
  buffer<char, 3> dst;
  allocate_buffer(src, extents);
  allocate_buffer(dst, extents, padding_size);

  for (auto _ : state) {
    copy(src, dst);
  }
}

BENCHMARK(BM_copy_padded)->Args({256, 4, -1});
BENCHMARK(BM_copy_padded)->Args({64, 4, 4});

void BM_for_each_element_1x(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> buf;
  allocate_buffer(buf, extents, padding_size);

  buf.slice(0);
  for (auto _ : state) {
    for_each_element([&](const void*) {}, buf);
  }
}

void BM_for_each_contiguous_slice_1x(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> buf;
  allocate_buffer(buf, extents, padding_size);

  for (auto _ : state) {
    for_each_contiguous_slice(buf, [&](index_t, const void*) {});
  }
}

// The difference between these two benchmarks on the same size buffer gives an indication of how much time is spent in
// overhead inside for_each_contiguous_slice.
void BM_fill_for_each_element(benchmark::State& state) { BM_for_each_element_1x(state); }
void BM_fill_for_each_contiguous_slice(benchmark::State& state) { BM_for_each_contiguous_slice_1x(state); }

BENCHMARK(BM_fill_for_each_element)->Args({64, 16, 1});
BENCHMARK(BM_fill_for_each_contiguous_slice)->Args({64, 16, 1});
BENCHMARK(BM_fill_for_each_element)->Args({64, 4, 4});
BENCHMARK(BM_fill_for_each_contiguous_slice)->Args({64, 4, 4});

void memcpy_slice(index_t extent, void* dst, const void* src) { memcpy(dst, src, extent); }

void BM_for_each_element_2x(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> dst;
  allocate_buffer(dst, extents, padding_size);

  buffer<char, 3> src;
  allocate_buffer(src, extents);

  copy(scalar<char>(42), src);

  dst.slice(0);
  src.slice(0);
  for (auto _ : state) {
    for_each_element([&](const void*, const void*) {}, dst, src);
  }
}

void BM_for_each_contiguous_slice_2x(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> dst;
  allocate_buffer(dst, extents, padding_size);

  buffer<char, 3> src;
  allocate_buffer(src, extents);

  copy(scalar<char>(42), src);

  for (auto _ : state) {
    for_each_contiguous_slice(dst, [&](index_t, const void*, const void*) {}, src);
  }
}

void BM_copy_for_each_element(benchmark::State& state) { BM_for_each_element_2x(state); }
void BM_copy_for_each_contiguous_slice(benchmark::State& state) { BM_for_each_contiguous_slice_2x(state); }

BENCHMARK(BM_copy_for_each_element)->Args({64, 16, 1});
BENCHMARK(BM_copy_for_each_contiguous_slice)->Args({64, 16, 1});
BENCHMARK(BM_copy_for_each_element)->Args({64, 4, 4});
BENCHMARK(BM_copy_for_each_contiguous_slice)->Args({64, 4, 4});

void BM_fill_batch_dims(benchmark::State& state) {
  buffer<char, 8> dst;
  allocate_buffer(dst, {64, 1, 1, 1, 1, 1, 1, 1});

  scalar<char> five(5);

  for (auto _ : state) {
    copy(five, dst);
  }
}

BENCHMARK(BM_fill_batch_dims);

void BM_for_each_element_batch_dims(benchmark::State& state) {
  buffer<char, 8> dst;
  allocate_buffer(dst, {64, 1, 1, 1, 1, 1, 1, 1});

  for (auto _ : state) {
    raw_buffer dst_sliced = dst;
    dst_sliced.slice(0);
    for_each_element([&](const void* x) {}, dst_sliced);
  }
}

BENCHMARK(BM_for_each_element_batch_dims);

void BM_for_each_element_folded(benchmark::State& state) {
  buffer<char, 1> src({256});
  src.mutable_dim(0).set_fold_factor(state.range(0));
  src.allocate();
  buffer<char, 1> dst({256});
  dst.allocate();

  for (auto _ : state) {
    for_each_element([&](const void* x, const void*) {}, dst, src);
  }
}

BENCHMARK(BM_for_each_element_folded)->Range(1, 256);

void BM_init_strides(benchmark::State& state) {
  int extent0 = state.range(0);
  int extent1 = state.range(1);
  int extent2 = state.range(2);
  int extent3 = state.range(3);

  for (auto _ : state) {
    buffer<int, 4> buf;
    buf.mutable_dim(0).set_min_extent(0, extent0);
    buf.mutable_dim(1).set_min_extent(0, extent1);
    buf.mutable_dim(2).set_min_extent(0, extent2);
    buf.mutable_dim(3).set_min_extent(0, extent3);

    buf.init_strides();
  }
}

BENCHMARK(BM_init_strides)->Args({5, 4, 3, 2});
BENCHMARK(BM_init_strides)->Args({4, 3, 2, 1});
BENCHMARK(BM_init_strides)->Args({3, 2, 1, 1});
BENCHMARK(BM_init_strides)->Args({2, 1, 1, 1});
BENCHMARK(BM_init_strides)->Args({1, 1, 1, 1});

void BM_optimize_dims_1x(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> buf;
  allocate_buffer(buf, extents, padding_size);

  for (auto _ : state) {
    buffer<char, 3> buf_fused(buf);
    optimize_dims(buf_fused);
  }
}

void BM_optimize_dims_2x(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(3, state);
  buffer<char, 3> dst;
  allocate_buffer(dst, extents, padding_size);

  buffer<char, 3> src;
  allocate_buffer(src, extents);

  for (auto _ : state) {
    buffer<char, 3> src_fused(src);
    buffer<char, 3> dst_fused(dst);
    optimize_dims(dst_fused, src_fused);
  }
}

BENCHMARK(BM_optimize_dims_1x)->Args({64, 16, 1});
BENCHMARK(BM_optimize_dims_1x)->Args({64, 4, 4});
BENCHMARK(BM_optimize_dims_2x)->Args({64, 16, 1});
BENCHMARK(BM_optimize_dims_2x)->Args({64, 4, 4});

template <typename T, std::size_t N>
void allocate_strided_buffer(buffer<T, N>& buf, const std::vector<index_t>& extents) {
  assert(extents.size() <= N);
  index_t stride = buf.elem_size;
  buf.rank = extents.size();
  for (std::size_t d = 0; d < extents.size(); ++d) {
    buf.mutable_dim(d).set_min_extent(0, extents[d]);
    buf.mutable_dim(d).set_stride(stride);
    // Add padding on every dimension so no two dimensions are contiguous/fusable.
    stride *= buf.dim(d).extent() + 1;
  }
  buf.allocate();
}

template <std::size_t MaxRank, int NumBufs>
void BM_for_each_element_rank0_impl(benchmark::State& state) {
  buffer<char, MaxRank> bufs[NumBufs];
  for (int i = 0; i < NumBufs; ++i) {
    bufs[i].rank = 0;
    bufs[i].allocate();
  }
  auto run = [&](auto&... b) {
    for (auto _ : state) {
      benchmark::DoNotOptimize(bufs);
      for_each_element([](const auto*... ptrs) { ((benchmark::DoNotOptimize(ptrs)), ...); }, b...);
    }
  };
  if constexpr (NumBufs == 1) {
    run(bufs[0]);
  } else if constexpr (NumBufs == 2) {
    run(bufs[0], bufs[1]);
  } else if constexpr (NumBufs == 4) {
    run(bufs[0], bufs[1], bufs[2], bufs[3]);
  }
}

template <int NumBufs>
void BM_for_each_element_rank0_raw_impl(benchmark::State& state) {
  buffer<char, 4> storage[NumBufs];
  raw_buffer bufs[NumBufs];
  for (int i = 0; i < NumBufs; ++i) {
    storage[i].rank = 0;
    storage[i].allocate();
    bufs[i] = storage[i];
  }
  auto run = [&](auto&... b) {
    for (auto _ : state) {
      benchmark::DoNotOptimize(bufs);
      for_each_element([](const auto*... ptrs) { ((benchmark::DoNotOptimize(ptrs)), ...); }, b...);
    }
  };
  if constexpr (NumBufs == 1) {
    run(bufs[0]);
  } else if constexpr (NumBufs == 2) {
    run(bufs[0], bufs[1]);
  } else if constexpr (NumBufs == 4) {
    run(bufs[0], bufs[1], bufs[2], bufs[3]);
  }
}

BENCHMARK(BM_for_each_element_rank0_impl<0, 1>);
BENCHMARK(BM_for_each_element_rank0_impl<3, 1>);
BENCHMARK(BM_for_each_element_rank0_raw_impl<1>);
BENCHMARK(BM_for_each_element_rank0_impl<0, 2>);
BENCHMARK(BM_for_each_element_rank0_impl<3, 2>);
BENCHMARK(BM_for_each_element_rank0_raw_impl<2>);
BENCHMARK(BM_for_each_element_rank0_impl<0, 4>);
BENCHMARK(BM_for_each_element_rank0_impl<3, 4>);
BENCHMARK(BM_for_each_element_rank0_raw_impl<4>);

template <bool Bounded, int NumBufs>
void BM_for_each_element_non_contiguous_impl(benchmark::State& state) {
  std::vector<index_t> extents = state_to_vector(4, state);
  buffer<char, 4> storage[NumBufs];
  raw_buffer raw[NumBufs];
  for (int i = 0; i < NumBufs; ++i) {
    allocate_strided_buffer(storage[i], extents);
    raw[i] = storage[i];
  }
  auto run = [&](auto&... b) {
    for (auto _ : state) {
      for_each_element([](const auto*... ptrs) { ((benchmark::DoNotOptimize(ptrs)), ...); }, b...);
    }
  };
  if constexpr (Bounded) {
    if constexpr (NumBufs == 1) {
      run(storage[0]);
    } else if constexpr (NumBufs == 2) {
      run(storage[0], storage[1]);
    } else if constexpr (NumBufs == 3) {
      run(storage[0], storage[1], storage[2]);
    } else if constexpr (NumBufs == 4) {
      run(storage[0], storage[1], storage[2], storage[3]);
    } else if constexpr (NumBufs == 5) {
      run(storage[0], storage[1], storage[2], storage[3], storage[4]);
    }
  } else {
    if constexpr (NumBufs == 1) {
      run(raw[0]);
    } else if constexpr (NumBufs == 2) {
      run(raw[0], raw[1]);
    } else if constexpr (NumBufs == 3) {
      run(raw[0], raw[1], raw[2]);
    } else if constexpr (NumBufs == 4) {
      run(raw[0], raw[1], raw[2], raw[3]);
    } else if constexpr (NumBufs == 5) {
      run(raw[0], raw[1], raw[2], raw[3], raw[4]);
    }
  }
}

BENCHMARK(BM_for_each_element_non_contiguous_impl<true, 1>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4});
BENCHMARK(BM_for_each_element_non_contiguous_impl<false, 1>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4});
BENCHMARK(BM_for_each_element_non_contiguous_impl<true, 2>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4})
    ->Args({2, 2, 2, 2});
BENCHMARK(BM_for_each_element_non_contiguous_impl<false, 2>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4})
    ->Args({2, 2, 2, 2});
BENCHMARK(BM_for_each_element_non_contiguous_impl<true, 3>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4});
BENCHMARK(BM_for_each_element_non_contiguous_impl<false, 3>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4});
BENCHMARK(BM_for_each_element_non_contiguous_impl<true, 4>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4})
    ->Args({2, 2, 2, 2});
BENCHMARK(BM_for_each_element_non_contiguous_impl<false, 4>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4})
    ->Args({2, 2, 2, 2});
BENCHMARK(BM_for_each_element_non_contiguous_impl<true, 5>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4});
BENCHMARK(BM_for_each_element_non_contiguous_impl<false, 5>)
    ->Args({8, 8, -1, -1})
    ->Args({4, 4, 4, -1})
    ->Args({2, 2, 4, 4});

}  // namespace slinky
