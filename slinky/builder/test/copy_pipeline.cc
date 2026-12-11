#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cassert>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "slinky/base/arithmetic.h"
#include "slinky/base/span.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/test/context.h"
#include "slinky/builder/test/funcs.h"
#include "slinky/builder/test/util.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/pipeline.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

TEST(contiguous_copy, pipeline) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 0, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 1, sizeof(int));
  intm->dim(0).stride = sizeof(int);

  var x(ctx, "x");
  func add_one = func::make(add_1<int>, {{in, {point(x)}}}, {{intm, {x}}});

  slinky::call_stmt::attributes attrs;
  attrs.name = "memcpy";
  func copy = func::make(
      [](const buffer<const void>& in, const buffer<void>& out) -> index_t {
        assert(in.size_bytes() == out.size_bytes());
        memcpy(out.base(), in.base(), out.size_bytes());
        return 0;
      },
      {{intm, {{0, 0}}}}, {{out, {}}}, attrs);

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 1> in_buf({1});
  init_random(in_buf);
  buffer<int> out_buf;
  out_buf.allocate();
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  ASSERT_EQ(out_buf(), in_buf(0) + 1);
}

class affine_1d : public testing::TestWithParam<std::tuple<int, int>> {};

INSTANTIATE_TEST_SUITE_P(stride_offset, affine_1d, testing::Combine(testing::Values(1, 2, 3, 8), testing::Values(0, 5)),
    test_params_to_string<affine_1d::ParamType>);

TEST_P(affine_1d, pipeline) {
  node_context ctx;

  const int S = std::get<0>(GetParam());
  const int DX = std::get<1>(GetParam());

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(int));
  auto flat = buffer_expr::make(ctx, "flat", 1, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  var x(ctx, "x");
  var y(ctx, "y");

  func producer = func::make(add_1<int>, {{in, {point(x)}}}, {{flat, {x}}});
  func unflatten = func::make_copy({flat, {point(x + y * S + DX)}}, {intm, {x, y}});
  func consumer = func::make(add_1<int>, {{intm, {point(x), point(y)}}}, {{out, {x, y}}});

  consumer.loops({{y, 2}});
  unflatten.compute_at({&consumer, y});
  intm->store_at({&consumer, y});

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 8;
  const int H = 6;
  buffer<int, 1> in_buf({(W - 1) + (H - 1) * S + DX + 1});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  test_context eval_ctx;
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int yi = 0; yi < H; ++yi) {
    for (int xi = 0; xi < W; ++xi) {
      ASSERT_EQ(out_buf(xi, yi), in_buf(xi + yi * S + DX) + 2);
    }
  }
}

TEST(flip_y, pipeline) {
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(char));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(char));
  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(char));

  var x(ctx, "x");
  var y(ctx, "y");

  func copy = func::make(opaque_copy<char>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}});
  func flip = func::make(flip_y<char>, {{intm, {point(x), point(-y)}}}, {{out, {x, y}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int H = 20;
  const int W = 10;
  buffer<char, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<char, 2> out_buf({W, H});
  out_buf.mutable_dim(1).translate(-H + 1);
  out_buf.allocate();
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, -y), in_buf(x, y));
    }
  }

  ASSERT_THAT(eval_ctx.heap.allocs, testing::UnorderedElementsAre(W * H * sizeof(char)));
}

class padded_copy : public testing::TestWithParam<std::tuple<int, int, bool, int, bool>> {};

auto offsets = testing::Values(0, 1, -1, 10, -10);
auto no_offset = testing::Values(0);

INSTANTIATE_TEST_SUITE_P(offsets_x, padded_copy,
    testing::Combine(offsets, no_offset, testing::Bool(), testing::Values(0, 1, 2), testing::Values(false)),
    test_params_to_string<padded_copy::ParamType>);
INSTANTIATE_TEST_SUITE_P(offsets_y, padded_copy,
    testing::Combine(no_offset, offsets, testing::Bool(), testing::Values(0, 1, 2), testing::Values(false)),
    test_params_to_string<padded_copy::ParamType>);

INSTANTIATE_TEST_SUITE_P(computed_padding, padded_copy,
    testing::Combine(
        testing::Values(-3, 3), testing::Values(-2, 2), testing::Bool(), testing::Values(0, 2), testing::Values(true)),
    test_params_to_string<padded_copy::ParamType>);

TEST_P(padded_copy, pipeline) {
  int offset_x = std::get<0>(GetParam());
  int offset_y = std::get<1>(GetParam());
  bool in_bounds = std::get<2>(GetParam());
  int split_y = std::get<3>(GetParam());
  bool compute_padding = std::get<4>(GetParam());

  auto padding_value = [=](index_t x, index_t y) -> char {
    if (compute_padding) {
      return static_cast<char>(y * 2 + x);
    } else {
      return 3;
    }
  };

  std::vector<int> permutation = {0, 1};
  if (std::get<3>(GetParam())) {
    std::swap(permutation[0], permutation[1]);
  }

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(char));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(char));
  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(char));
  auto padded_intm = buffer_expr::make(ctx, "padded_intm", 2, sizeof(char));
  buffer_expr_ptr padding;
  if (compute_padding) {
    padding = buffer_expr::make(ctx, "padding", 2, sizeof(char));
  } else {
    padding = buffer_expr::make_scalar<char>(ctx, "padding", 3);
  }

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func copy_in = func::make(opaque_copy<char>, {{in, {point(x), point(y)}}}, {{intm, {x, y}}});
  func padding_func;
  if (compute_padding) {
    auto iota2 = [=](const buffer<char>& out) -> slinky::index_t {
      assert(out.rank == 2);
      for (index_t y = out.dim(1).begin(); y != out.dim(1).end(); ++y) {
        for (index_t x = out.dim(0).begin(); x != out.dim(0).end(); ++x) {
          out(x, y) = padding_value(x, y);
        }
      }
      return 0;
    };
    padding_func = func::make(std::move(iota2), {}, {{padding, {x, y}}});
  }
  func crop = func::make_copy(
      {intm, permute<interval_expr>(permutation, {point(x + offset_x), point(y + offset_y)}), in->bounds()},
      {padded_intm, {x, y}}, {padding, {point(x), point(y)}}, eval_ctx.copy);
  func copy_out = func::make(opaque_copy<char>, {{padded_intm, {point(x), point(y)}}}, {{out, {x, y}}});

  if (split_y > 0) {
    copy_in.compute_root();
    copy_out.loops({{y, split_y}});
    padded_intm->store_at({&copy_out, y});
  }

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 8;
  const int H = 5;

  // Run the pipeline.
  buffer<char, 2> in_buf(permute<index_t>(permutation, {W, H}));
  if (in_bounds) {
    in_buf.translate(permute<index_t>(permutation, {offset_x, offset_y}));
  }
  init_random(in_buf);

  buffer<char, 2> out_buf({W, H});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      if (in_buf.contains(permute<index_t>(permutation, {x + offset_x, y + offset_y}))) {
        ASSERT_EQ(out_buf(x, y), in_buf(permute<index_t>(permutation, {x + offset_x, y + offset_y})));
      } else {
        ASSERT_EQ(out_buf(x, y), padding_value(x, y));
      }
    }
  }

  if (compute_padding) {
    const index_t padding_size = W * (split_y > 0 ? split_y : H) * sizeof(char);
    ASSERT_THAT(eval_ctx.heap.allocs, testing::UnorderedElementsAre(W * H * sizeof(char), padding_size));
  } else {
    ASSERT_THAT(eval_ctx.heap.allocs, testing::UnorderedElementsAre(W * H * sizeof(char)));
  }
  ASSERT_EQ(eval_ctx.copy_calls, split_y == 0 ? 1 : ceil_div(H, split_y));
}

class copy_sequence : public testing::TestWithParam<std::tuple<int, int>> {};

INSTANTIATE_TEST_SUITE_P(one_intermediate, copy_sequence,
    testing::Combine(testing::Values(1), testing::Range(0, 1 << 2)), test_params_to_string<copy_sequence::ParamType>);
INSTANTIATE_TEST_SUITE_P(two_intermediate, copy_sequence,
    testing::Combine(testing::Values(2), testing::Range(0, 1 << 3)), test_params_to_string<copy_sequence::ParamType>);
INSTANTIATE_TEST_SUITE_P(three_intermediate, copy_sequence,
    testing::Combine(testing::Values(3), testing::Range(0, 1 << 4)), test_params_to_string<copy_sequence::ParamType>);
INSTANTIATE_TEST_SUITE_P(four_intermediate, copy_sequence,
    testing::Combine(testing::Values(4), testing::Range(0, 1 << 5)), test_params_to_string<copy_sequence::ParamType>);

TEST_P(copy_sequence, pipeline) {
  int intermediate_count = std::get<0>(GetParam());
  int pad_mask = std::get<1>(GetParam());

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(char));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(char));
  std::vector<buffer_expr_ptr> intms;
  for (int i = 0; i < intermediate_count; ++i) {
    intms.push_back(buffer_expr::make(ctx, "intm" + std::to_string(i), 1, sizeof(char)));
  }

  in->dim(0).fold_factor = dim::unfolded;
  out->dim(0).fold_factor = dim::unfolded;

  var x(ctx, "x");
  test_context eval_ctx;

  const int N = 32;

  // The padding bounds depend on the stage, so we can look for the different paddings in the output.
  auto pad_min = [=](int stage) { return N / 2 + 4 - (stage * 2 + N / 4); };
  auto pad_max = [=](int stage) { return N / 2 + 4 + N / 4; };

  // Make a sequence of copies, where each copy copies from the next value in the previous buffer in the chain.
  // If the pad mask is one for that stage, we add padding outside the region [1, 4].
  auto make_copy = [&](int stage, buffer_expr_ptr src, buffer_expr_ptr dst) {
    if (((1 << stage) & pad_mask) != 0) {
      return func::make_copy({src, {point(x + 1)}, {bounds(pad_min(stage), pad_max(stage))}}, {dst, {x}},
          {buffer_expr::make_scalar<char>(ctx, "padding", stage)}, eval_ctx.copy);
    } else {
      return func::make_copy({src, {point(x + 1)}}, {dst, {x}}, eval_ctx.copy);
    }
  };

  std::vector<func> copies;
  copies.push_back(make_copy(0, in, intms.front()));
  for (int i = 0; i + 1 < intermediate_count; ++i) {
    copies.push_back(make_copy(1 + i, intms[i], intms[i + 1]));
  }
  copies.push_back(make_copy(intermediate_count, intms.back(), out));

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int offset = intermediate_count + 1;
  buffer<char, 1> in_buf({N});
  in_buf.translate(offset);
  init_random(in_buf);

  buffer<char, 1> out_buf({N});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int n = 0; n < N; ++n) {
    int correct = in_buf(n + offset);
    for (int i = 0; (1 << i) <= pad_mask; ++i) {
      if ((pad_mask & (1 << i)) == 0) continue;

      int index = n + offset - i;
      if (index < pad_min(i) || index > pad_max(i)) correct = i;
    }
    ASSERT_EQ(out_buf(n), correct);
  }

  if (pad_mask == 0) {
    ASSERT_EQ(eval_ctx.copy_calls, 1);
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  } else {
    // NOTE: for this specific padding mask pattern, we can alias fewer buffers.
    if (intermediate_count == 4 && pad_mask % 8 == 5) {
      ASSERT_LE(eval_ctx.heap.allocs.size(), 2);
    } else {
      ASSERT_LE(eval_ctx.heap.allocs.size(), 1);
    }
    // TODO: Try to eliminate more copies when the padding appears between other copies.
  }
}

class copied_output : public testing::TestWithParam<std::tuple<int, int, int>> {};

INSTANTIATE_TEST_SUITE_P(offset_x, copied_output, testing::Combine(testing::Range(0, 3), offsets, no_offset),
    test_params_to_string<copied_output::ParamType>);
INSTANTIATE_TEST_SUITE_P(offset_y, copied_output, testing::Combine(testing::Range(0, 3), no_offset, offsets),
    test_params_to_string<copied_output::ParamType>);

TEST_P(copied_output, pipeline) {
  int schedule = std::get<0>(GetParam());
  int offset_x = std::get<1>(GetParam());
  int offset_y = std::get<2>(GetParam());

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));

  // Tell slinky the output is unfolded to allow aliasing it.
  out->dim(0).fold_factor = dim::unfolded;
  out->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func stencil = func::make(sum3x3<short>, {{in, {bounds(-1, 1) + x, bounds(-1, 1) + y}}}, {{intm, {x, y}}});
  func copied = func::make_copy({intm, {point(x + offset_x), point(y + offset_y)}}, {out, {x, y}}, eval_ctx.copy);

  switch (schedule) {
  case 0: break;
  case 1:
    copied.loops({y});
    stencil.compute_root();
    break;
  case 2: copied.loops({y}); break;
  }

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W + 2, H + 2});
  in_buf.translate(-1 + offset_x, -1 + offset_y);
  buffer<short, 2> out_buf({W, H});

  init_random(in_buf);
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int correct = 0;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          correct += in_buf(x + dx + offset_x, y + dy + offset_y);
        }
      }
      ASSERT_EQ(correct, out_buf(x, y)) << x << " " << y;
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  ASSERT_EQ(eval_ctx.copy_calls, 0);
}

class copied_input : public testing::TestWithParam<std::tuple<int, int, int>> {};

INSTANTIATE_TEST_SUITE_P(offset_x, copied_input, testing::Combine(testing::Range(0, 3), offsets, no_offset),
    test_params_to_string<copied_input::ParamType>);
INSTANTIATE_TEST_SUITE_P(offset_y, copied_input, testing::Combine(testing::Range(0, 3), no_offset, offsets),
    test_params_to_string<copied_input::ParamType>);

TEST_P(copied_input, pipeline) {
  int schedule = std::get<0>(GetParam());
  int offset_x = std::get<1>(GetParam());
  int offset_y = std::get<2>(GetParam());

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));

  // If we want to alias intermediate buffer to the input buffer,
  // we need to tell aliaser that input is unfolded and it's safe to alias.
  in->dim(0).fold_factor = dim::unfolded;
  in->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func copied = func::make_copy({in, {point(x + offset_x), point(y + offset_y)}}, {intm, {x, y}}, eval_ctx.copy);
  func stencil = func::make(sum3x3<short>, {{intm, {bounds(-1, 1) + x, bounds(-1, 1) + y}}}, {{out, {x, y}}});

  switch (schedule) {
  case 0: break;
  case 1:
    copied.loops({y});
    stencil.compute_root();
    break;
  case 2: copied.loops({y}); break;
  }

  pipeline p = build_pipeline(ctx, {in}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 10;
  buffer<short, 2> in_buf({W + 2, H + 2});
  in_buf.translate(-1 + offset_x, -1 + offset_y);
  buffer<short, 2> out_buf({W, H});

  init_random(in_buf);
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int correct = 0;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          correct += in_buf(x + dx + offset_x, y + dy + offset_y);
        }
      }
      ASSERT_EQ(correct, out_buf(x, y)) << x << " " << y;
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  ASSERT_EQ(eval_ctx.copy_calls, 0);
}

class concatenate : public testing::TestWithParam<std::tuple<bool, int, bool>> {};

INSTANTIATE_TEST_SUITE_P(schedule, concatenate,
    testing::Combine(testing::Bool(), testing::Values(0, 1), testing::Bool()),
    test_params_to_string<concatenate::ParamType>);

TEST_P(concatenate, output) {
  bool no_alias_buffers = std::get<0>(GetParam());
  int concat_dim = std::get<1>(GetParam());
  bool with_loops = std::get<2>(GetParam());
  // Make the pipeline
  node_context ctx;

  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(short));
  auto in2 = buffer_expr::make(ctx, "in2", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm1 = buffer_expr::make(ctx, "intm1", 2, sizeof(short));
  auto intm2 = buffer_expr::make(ctx, "intm2", 2, sizeof(short));

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  // Skip this when adding loops: a potentially folded output combined with a
  // loop is what used to expose a slide_and_fold bug for concats writing to
  // the pipeline output.
  if (!with_loops) {
    out->dim(0).fold_factor = dim::unfolded;
    out->dim(1).fold_factor = dim::unfolded;
  }

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func add1 = func::make(add_1<short>, {{{in1, {point(x), point(y)}}}}, {{{intm1, {x, y}}}});
  func add2 = func::make(add_1<short>, {{{in2, {point(x), point(y)}}}}, {{{intm2, {x, y}}}});
  func concatenated = func::make_concat({intm1, intm2}, {out, {x, y}}, concat_dim,
      {0, in1->dim(concat_dim).extent(), out->dim(concat_dim).extent()}, eval_ctx.copy);

  if (with_loops) {
    // Loop over the non-concat dim.
    concatenated.loops({{concat_dim == 0 ? y : x, 1}});
  }

  pipeline p = build_pipeline(ctx, {in1, in2}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline. C1/C2 are the input extents along the concat dim, N is the
  // extent of the other dim.
  const int N = 20;
  const int C1 = 4;
  const int C2 = 7;
  auto make_dims = [&](index_t c) { return concat_dim == 0 ? std::vector<index_t>{c, N} : std::vector<index_t>{N, c}; };
  buffer<short, 2> in1_buf(make_dims(C1));
  buffer<short, 2> in2_buf(make_dims(C2));
  init_random(in1_buf);
  init_random(in2_buf);

  buffer<short, 2> out_buf(make_dims(C1 + C2));
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in1_buf, &in2_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  // c iterates the concat dim, n the other dim.
  auto at = [&](const buffer<short, 2>& buf, int c, int n) { return concat_dim == 0 ? buf(c, n) : buf(n, c); };
  for (int c = 0; c < C1 + C2; ++c) {
    for (int n = 0; n < N; ++n) {
      ASSERT_EQ(at(out_buf, c, n), (c < C1 ? at(in1_buf, c, n) : at(in2_buf, c - C1, n)) + 1)
          << "c=" << c << " n=" << n;
    }
  }

  if (!no_alias_buffers && !with_loops) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
    ASSERT_EQ(eval_ctx.copy_calls, 0);
  }
}

TEST_P(concatenate, internal) {
  bool no_alias_buffers = std::get<0>(GetParam());
  int concat_dim = std::get<1>(GetParam());
  bool with_loops = std::get<2>(GetParam());
  node_context ctx;

  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(short));
  auto in2 = buffer_expr::make(ctx, "in2", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm1 = buffer_expr::make(ctx, "intm1", 2, sizeof(short));
  auto intm2 = buffer_expr::make(ctx, "intm2", 2, sizeof(short));
  auto intm_concat = buffer_expr::make(ctx, "intm_concat", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func add1 = func::make(add_1<short>, {{{in1, {point(x), point(y)}}}}, {{{intm1, {x, y}}}});
  func add2 = func::make(add_1<short>, {{{in2, {point(x), point(y)}}}}, {{{intm2, {x, y}}}});
  func concatenated = func::make_concat({intm1, intm2}, {intm_concat, {x, y}}, concat_dim,
      {0, in1->dim(concat_dim).extent(), out->dim(concat_dim).extent()}, eval_ctx.copy);
  func add3 = func::make(add_1<short>, {{{intm_concat, {point(x), point(y)}}}}, {{{out, {x, y}}}});

  if (with_loops) {
    var loop_var = concat_dim == 0 ? y : x;
    concatenated.loops({{loop_var, 1}});
    add1.compute_at({&concatenated, loop_var});
    add2.compute_at({&concatenated, loop_var});
    intm1->store_at({&concatenated, loop_var});
    intm2->store_at({&concatenated, loop_var});
  }

  pipeline p = build_pipeline(ctx, {in1, in2}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  const int N = 20;
  const int C1 = 4;
  const int C2 = 7;
  auto make_dims = [&](index_t c) { return concat_dim == 0 ? std::vector<index_t>{c, N} : std::vector<index_t>{N, c}; };
  buffer<short, 2> in1_buf(make_dims(C1));
  buffer<short, 2> in2_buf(make_dims(C2));
  init_random(in1_buf);
  init_random(in2_buf);

  buffer<short, 2> out_buf(make_dims(C1 + C2));
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in1_buf, &in2_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  auto at = [&](const buffer<short, 2>& buf, int c, int n) { return concat_dim == 0 ? buf(c, n) : buf(n, c); };
  for (int c = 0; c < C1 + C2; ++c) {
    for (int n = 0; n < N; ++n) {
      ASSERT_EQ(at(out_buf, c, n), (c < C1 ? at(in1_buf, c, n) : at(in2_buf, c - C1, n)) + 2)
          << "c=" << c << " n=" << n;
    }
  }

  if (!no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
    ASSERT_EQ(eval_ctx.copy_calls, 0);
  }
}

TEST_P(concatenate, duplicate_input) {
  bool no_alias_buffers = std::get<0>(GetParam());
  int concat_dim = std::get<1>(GetParam());
  bool with_loops = std::get<2>(GetParam());
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(short));
  auto intm_concat = buffer_expr::make(ctx, "intm_concat", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func add1 = func::make(add_1<short>, {{{in, {point(x), point(y)}}}}, {{{intm, {x, y}}}});
  func concatenated = func::make_concat({intm, intm}, {intm_concat, {x, y}}, concat_dim,
      {0, in->dim(concat_dim).extent(), out->dim(concat_dim).extent()}, eval_ctx.copy);
  func add2 = func::make(add_1<short>, {{{intm_concat, {point(x), point(y)}}}}, {{{out, {x, y}}}});

  if (with_loops) {
    var loop_var = concat_dim == 0 ? y : x;
    concatenated.loops({{loop_var, 1}});
    add1.compute_at({&concatenated, loop_var});
    intm->store_at({&concatenated, loop_var});
  }

  pipeline p = build_pipeline(ctx, {in}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  const int N = 20;
  const int C = 4;
  auto make_dims = [&](index_t c) { return concat_dim == 0 ? std::vector<index_t>{c, N} : std::vector<index_t>{N, c}; };
  buffer<short, 2> in_buf(make_dims(C));
  init_random(in_buf);

  buffer<short, 2> out_buf(make_dims(2 * C));
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  auto at = [&](const buffer<short, 2>& buf, int c, int n) { return concat_dim == 0 ? buf(c, n) : buf(n, c); };
  for (int c = 0; c < 2 * C; ++c) {
    for (int n = 0; n < N; ++n) {
      ASSERT_EQ(at(out_buf, c, n), at(in_buf, c % C, n) + 2) << "c=" << c << " n=" << n;
    }
  }

  if (!no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
    ASSERT_EQ(eval_ctx.copy_calls, with_loops ? N : 1);
  }
}

class transposed_output : public testing::TestWithParam<std::tuple<bool, int, int, int>> {};

auto iota3 = testing::Values(0, 1, 2);

INSTANTIATE_TEST_SUITE_P(schedule, transposed_output, testing::Combine(testing::Bool(), iota3, iota3, iota3),
    test_params_to_string<transposed_output::ParamType>);

TEST_P(transposed_output, pipeline) {
  bool no_alias_buffers = std::get<0>(GetParam());
  std::vector<int> permutation = {std::get<1>(GetParam()), std::get<2>(GetParam()), std::get<3>(GetParam())};

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 3, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 3, sizeof(short));

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out->dim(0).fold_factor = dim::unfolded;
  out->dim(1).fold_factor = dim::unfolded;
  out->dim(2).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func add = func::make(add_1<short>, {{{in, {point(x), point(y), point(z)}}}}, {{{intm, {x, y, z}}}});
  func transposed = func::make_copy(
      {intm, permute<interval_expr>(permutation, {point(x), point(y), point(z)})}, {out, {x, y, z}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  const int W = 20;
  const int H = 4;
  const int D = 7;
  buffer<short, 3> in_buf(permute<index_t>(permutation, {W, H, D}));
  init_random(in_buf);

  buffer<short, 3> out_buf({W, H, D});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        ASSERT_EQ(out_buf(x, y, z), in_buf(permute<index_t>(permutation, {x, y, z})) + 1);
      }
    }
  }

  if (is_permutation(permutation) && !no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
    ASSERT_EQ(eval_ctx.copy_calls, 0);
  } else {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  }
}

class squeezed_output : public testing::TestWithParam<std::tuple<bool, int>> {};

INSTANTIATE_TEST_SUITE_P(schedule, squeezed_output, testing::Combine(testing::Bool(), iota3),
    test_params_to_string<squeezed_output::ParamType>);

TEST_P(squeezed_output, pipeline) {
  bool no_alias_buffers = std::get<0>(GetParam());
  const int squeezed_dim = std::get<1>(GetParam());

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 3, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto intm = buffer_expr::make(ctx, "intm", 3, sizeof(short));

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out->dim(0).fold_factor = dim::unfolded;
  out->dim(1).fold_factor = dim::unfolded;

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output, removing a dimension of extent 1. We should just compute the
  // result directly in the output.
  func add = func::make(add_1<short>, {{{in, {point(x), point(y), point(z)}}}}, {{{intm, {x, y, z}}}});
  std::vector<interval_expr> intm_bounds = {point(x), point(y)};
  intm_bounds.insert(intm_bounds.begin() + squeezed_dim, point(0));
  func squeezed = func::make_copy({intm, intm_bounds}, {out, {x, y}}, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  const int W = 20;
  const int H = 4;
  std::vector<index_t> in_extents = {W, H};
  in_extents.insert(in_extents.begin() + squeezed_dim, 1);
  buffer<short, 3> in_buf(in_extents);
  init_random(in_buf);

  buffer<short, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      std::vector<index_t> in_coords = {x, y};
      in_coords.insert(in_coords.begin() + squeezed_dim, 0);
      ASSERT_EQ(out_buf(x, y), in_buf(in_coords) + 1);
    }
  }

  if (!no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
    ASSERT_EQ(eval_ctx.copy_calls, 0);
  } else {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  }
}

TEST(stacked_output, pipeline) {
  // Make the pipeline
  node_context ctx;

  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(short));
  auto in2 = buffer_expr::make(ctx, "in2", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(short));

  auto intm1 = buffer_expr::make(ctx, "intm1", 2, sizeof(short));
  auto intm2 = buffer_expr::make(ctx, "intm2", 2, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  // If we want to alias intermediate buffer to the output buffer,
  // we need to tell aliaser that output is unfolded and it's safe to alias.
  out->dim(0).fold_factor = dim::unfolded;
  out->dim(1).fold_factor = dim::unfolded;
  out->dim(2).fold_factor = dim::unfolded;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func add1 = func::make(add_1<short>, {{{in1, {point(x), point(y)}}}}, {{{intm1, {x, y}}}});
  func add2 = func::make(add_1<short>, {{{in2, {point(x), point(y)}}}}, {{{intm2, {x, y}}}});
  func stacked = func::make_stack({intm1, intm2}, {out, {x, y, z}}, 2, eval_ctx.copy);

  pipeline p = build_pipeline(ctx, {in1, in2}, {out});

  // Run the pipeline.
  const int W = 20;
  const int H = 8;
  buffer<short, 2> in1_buf({W, H});
  buffer<short, 2> in2_buf({W, H});
  init_random(in1_buf);
  init_random(in2_buf);

  buffer<short, 3> out_buf({W, H, 2});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in1_buf, &in2_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y, 0), in1_buf(x, y) + 1);
      ASSERT_EQ(out_buf(x, y, 1), in2_buf(x, y) + 1);
    }
  }

  ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  ASSERT_EQ(eval_ctx.copy_calls, 0);
}

class broadcasted_elementwise : public testing::TestWithParam<std::tuple<bool, int, int>> {};

INSTANTIATE_TEST_SUITE_P(dim, broadcasted_elementwise,
    testing::Combine(testing::Bool(), testing::Range(0, 2), testing::Values(0, 1)),
    test_params_to_string<broadcasted_elementwise::ParamType>);

TEST_P(broadcasted_elementwise, input) {
  bool no_alias_buffers = std::get<0>(GetParam());
  const int broadcast_dim = std::get<1>(GetParam());
  const int split_y = std::get<2>(GetParam());

  // Make the pipeline
  node_context ctx;

  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(int));
  auto in2 = buffer_expr::make(ctx, "in2", 2, sizeof(int));
  auto in2_broadcasted = buffer_expr::make(ctx, "in2_broadcasted", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  var x(ctx, "x");
  var y(ctx, "y");

  box_expr bounds = {
      select(in2->dim(0).extent() == 1, point(in2->dim(0).min()), point(x)),
      select(in2->dim(1).extent() == 1, point(in2->dim(1).min()), point(y)),
  };
  func broadcast = func::make_copy({in2, bounds}, {in2_broadcasted, {x, y}});
  func f = func::make(
      subtract<int>, {{in1, {point(x), point(y)}}, {in2_broadcasted, {point(x), point(y)}}}, {{out, {x, y}}});

  if (split_y > 0) {
    f.loops({{y, split_y}});
  }

  pipeline p = build_pipeline(ctx, {in1, in2}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  const int W = 20;
  const int H = 4;
  buffer<int, 2> in1_buf({W, H});
  buffer<int, 2> in2_buf({W, H});
  in2_buf.mutable_dim(broadcast_dim).set_extent(1);
  init_random(in1_buf);
  init_random(in2_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in1_buf, &in2_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      index_t i[] = {x, y};
      i[broadcast_dim] = 0;
      ASSERT_EQ(out_buf(x, y), in1_buf(x, y) - in2_buf(i));
    }
  }
  // TODO(vksnk): doesn't fold because mins of the folded buffers are not aligned.
  // if (!no_alias_buffers ) {
  //   ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  // }
}

TEST_P(broadcasted_elementwise, internal) {
  bool no_alias_buffers = std::get<0>(GetParam());
  const int broadcast_dim = std::get<1>(GetParam());
  const int split_y = std::get<2>(GetParam());

  // Make the pipeline
  node_context ctx;

  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(int));
  auto in2 = buffer_expr::make(ctx, "in2", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  auto intm = buffer_expr::make(ctx, "intm", 2, sizeof(int));
  auto intm_broadcasted = buffer_expr::make(ctx, "intm_broadcasted", 2, sizeof(int));

  intm->dim(broadcast_dim) = dim::broadcast();

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func f = func::make(add_1<int>, {{in2, {point(x), point(y)}}}, {{intm, {x, y}}}, call_stmt::attributes{.name = "f"});

  // Use the bounds of in2 to decide how to broadcast. We can't use the bounds of an internally allocated buffer.
  box_expr bounds = {
      broadcast_dim == 0 ? point(0) : point(x),
      broadcast_dim == 1 ? point(0) : point(y),
  };
  func broadcast = func::make_copy({intm, bounds}, {intm_broadcasted, {x, y}}, eval_ctx.copy);
  func g = func::make(subtract<int>, {{in1, {point(x), point(y)}}, {intm_broadcasted, {point(x), point(y)}}},
      {{out, {x, y}}}, call_stmt::attributes{.name = "g"});

  if (split_y > 0) {
    g.loops({{y, split_y}});
  }
  pipeline p = build_pipeline(ctx, {in1, in2}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  const int W = 20;
  const int H = 4;
  buffer<int, 2> in1_buf({W, H});
  buffer<int, 2> in2_buf({W, H});
  in2_buf.mutable_dim(broadcast_dim).set_extent(1);
  init_random(in1_buf);
  init_random(in2_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in1_buf, &in2_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      index_t i[] = {x, y};
      i[broadcast_dim] = 0;
      ASSERT_EQ(out_buf(x, y), in1_buf(x, y) - (in2_buf(i) + 1));
    }
  }

  if (!no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
    ASSERT_EQ(eval_ctx.copy_calls, 0);
  }
}

TEST_P(broadcasted_elementwise, constant) {
  bool no_alias_buffers = std::get<0>(GetParam());
  const int broadcast_dim = std::get<1>(GetParam());
  const int split_y = std::get<2>(GetParam());

  // Make the pipeline
  node_context ctx;

  const int W = 20;
  const int H = 4;

  buffer<int, 2> in2_buf({W, H});
  if (broadcast_dim == 0) {
    in2_buf.mutable_dim(0) = dim::broadcast();
  } else {
    in2_buf.slice(1);
  }
  init_random(in2_buf);

  auto in1 = buffer_expr::make(ctx, "in1", 2, sizeof(int));
  auto in2 = buffer_expr::make_constant(ctx, "in2", raw_buffer::make_copy(in2_buf));
  auto in2_broadcasted = buffer_expr::make(ctx, "in2_broadcasted", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  in2_broadcasted->dim(broadcast_dim) = dim::broadcast();

  var x(ctx, "x");
  var y(ctx, "y");

  box_expr bounds = {
      broadcast_dim == 0 ? point(0) : point(x),
      broadcast_dim == 1 ? point(0) : point(y),
  };
  func broadcast = func::make_copy({in2, bounds}, {in2_broadcasted, {x, y}});
  func f = func::make(
      subtract<int>, {{in1, {point(x), point(y)}}, {in2_broadcasted, {point(x), point(y)}}}, {{out, {x, y}}});

  if (split_y > 0) {
    f.loops({{y, split_y}});
  }

  pipeline p = build_pipeline(ctx, {in1}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  buffer<int, 2> in1_buf({W, H});
  init_random(in1_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in1_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      index_t i[] = {x, y};
      i[broadcast_dim] = 0;
      ASSERT_EQ(out_buf(x, y), in1_buf(x, y) - in2_buf(i));
    }
  }
  // TODO(vksnk): doesn't fold because mins of the folded buffers are not aligned.
  // if (!no_alias_buffers ) {
  //   ASSERT_EQ(eval_ctx.heap.allocs.size(), 0);
  // }
}

class constrained_transpose : public testing::TestWithParam<std::tuple<bool, int, int, bool>> {};

INSTANTIATE_TEST_SUITE_P(fixed, constrained_transpose,
    testing::Combine(testing::Bool(), testing::Values(0, 1, 3), testing::Values(0, 1, 3), testing::Values(false)),
    test_params_to_string<constrained_transpose::ParamType>);

INSTANTIATE_TEST_SUITE_P(with_loops, constrained_transpose,
    testing::Combine(testing::Values(false), testing::Values(0), testing::Values(0), testing::Values(true)),
    test_params_to_string<constrained_transpose::ParamType>);

TEST_P(constrained_transpose, pipeline) {
  const bool no_alias_buffers = std::get<0>(GetParam());
  const int intm1_fixed_rank = std::get<1>(GetParam());
  const int intm2_fixed_rank = std::get<2>(GetParam());
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 3, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(short));

  auto intm1 = buffer_expr::make(ctx, "intm1", 3, sizeof(short));
  auto intm2 = buffer_expr::make(ctx, "intm2", 3, sizeof(short));

  if (0 < intm1_fixed_rank) intm1->dim(0).stride = sizeof(short);
  if (1 < intm1_fixed_rank) intm1->dim(1).stride = sizeof(short) * in->dim(0).extent();
  if (2 < intm1_fixed_rank) intm1->dim(2).stride = sizeof(short) * in->dim(0).extent() * in->dim(1).extent();
  if (0 < intm2_fixed_rank) intm2->dim(0).stride = sizeof(short);
  if (1 < intm2_fixed_rank) intm2->dim(1).stride = sizeof(short) * out->dim(0).extent();
  if (2 < intm2_fixed_rank) intm2->dim(2).stride = sizeof(short) * out->dim(0).extent() * out->dim(1).extent();

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func add_in = func::make(add_1<short>, {{{in, {point(x), point(y), point(z)}}}}, {{{intm1, {x, y, z}}}});
  func transposed = func::make_copy({intm1, {point(x), point(z), point(y)}}, {intm2, {x, y, z}}, eval_ctx.copy);
  func add_out = func::make(add_1<short>, {{intm2, {point(x), point(y), point(z)}}}, {{{out, {x, y, z}}}});

  if (std::get<3>(GetParam())) {
    transposed.loops({{y, 1}});
    intm1->store_at({&transposed, y});
  }

  pipeline p = build_pipeline(ctx, {in}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  const int W = 20;
  const int H = 4;
  const int D = 7;
  buffer<short, 3> in_buf({W, D, H});
  init_random(in_buf);

  buffer<short, 3> out_buf({W, H, D});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        ASSERT_EQ(out_buf(x, y, z), in_buf(x, z, y) + 2);
      }
    }
  }

  if (!no_alias_buffers) {
    if (intm2_fixed_rank == 3 && intm1_fixed_rank > 1) {
      // Both intm1 and intm2 constrain transposed dimensions (dims 1 and 2),
      // so we cannot alias due to conflicting transposed strides.
      ASSERT_EQ(eval_ctx.heap.allocs.size(), 2);
    } else {
      ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
      ASSERT_EQ(eval_ctx.copy_calls, 0);
    }
  } else {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 2);
  }
}

class constrained_transpose_broadcast : public testing::TestWithParam<std::tuple<bool, int>> {};

INSTANTIATE_TEST_SUITE_P(broadcast_dim, constrained_transpose_broadcast,
    testing::Combine(testing::Bool(), testing::Range(0, 3)),
    test_params_to_string<constrained_transpose_broadcast::ParamType>);

TEST_P(constrained_transpose_broadcast, pipeline) {
  const bool no_alias_buffers = std::get<0>(GetParam());
  const int broadcast_dim = std::get<1>(GetParam());
  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 3, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(short));

  auto intm1 = buffer_expr::make(ctx, "intm1", 3, sizeof(short));
  auto intm2 = buffer_expr::make(ctx, "intm2", 3, sizeof(short));

  intm2->dim(0).stride = sizeof(short);
  intm2->dim(1).stride = sizeof(short) * out->dim(0).extent();
  intm2->dim(2).stride = sizeof(short) * out->dim(0).extent() * out->dim(1).extent();

  const int permutation[] = {0, 2, 1};

  intm1->dim(broadcast_dim) = dim::broadcast();
  intm2->dim(permutation[broadcast_dim]) = dim::broadcast();

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  // In this pipeline, the result is copied to the output. We should just compute the result directly in the output.
  func add_in = func::make(add_1<short>, {{{in, {point(x), point(y), point(z)}}}}, {{{intm1, {x, y, z}}}});
  func transposed = func::make_copy({intm1, {point(x), point(z), point(y)}}, {intm2, {x, y, z}}, eval_ctx.copy);
  func add_out = func::make(add_1<short>, {{intm2, {point(x), point(y), point(z)}}}, {{{out, {x, y, z}}}});

  pipeline p = build_pipeline(ctx, {in}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  // Run the pipeline.
  const int W = broadcast_dim == 0 ? 1 : 20;
  const int H = broadcast_dim == 2 ? 1 : 5;
  const int D = broadcast_dim == 1 ? 1 : 4;
  buffer<short, 3> in_buf({W, D, H});
  init_random(in_buf);

  buffer<short, 3> out_buf({W, H, D});
  out_buf.allocate();

  // Not having span(std::initializer_list<T>) is unfortunate.
  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        ASSERT_EQ(out_buf(x, y, z), in_buf(x, z, y) + 2);
      }
    }
  }

  if (!no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
    ASSERT_EQ(eval_ctx.copy_calls, 0);
  } else {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 2);
  }
}

class tile_untile : public testing::TestWithParam<int> {};

INSTANTIATE_TEST_SUITE_P(split_factor, tile_untile, testing::Values(0, 4));

TEST_P(tile_untile, copy) {
  const int split = GetParam();

  // Make the pipeline
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto tiled = buffer_expr::make(ctx, "in", 4, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));

  var xi(ctx, "xi");
  var yi(ctx, "yi");
  var xo(ctx, "xo");
  var yo(ctx, "yo");
  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  const int N = 4;

  func copy1 =
      func::make_copy({in, {point(xo * N + xi), point(yo * N + yi)}}, {tiled, {xi, yi, xo, yo}}, eval_ctx.copy);
  // TODO: Try to optimize this copy.
  func copy2 =
      func::make_copy({tiled, {point(x % N), point(y % N), point(x / N), point(y / N)}}, {out, {x, y}}, eval_ctx.copy);

  if (split > 0) {
    copy2.loops({{y, split * N}});
  }

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 3;
  const int H = 2;

  // Run the pipeline.
  buffer<int, 4> in_buf({W * N, H * N});
  init_random(in_buf);

  // The output should be the same size as the input, but with permuted dimensions.
  buffer<int, 4> out_buf({W * N, H * N});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H * N; ++y) {
    for (int x = 0; x < W * N; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(x, y));
    }
  }
}

index_t sum_reduce_k(const buffer<const short>& in, const buffer<short>& out) {
  return sum<short>(in, out, {{2, 0, 2}});
}

TEST(copy_pipeline, padded_stencil) {
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));

  auto added = buffer_expr::make(ctx, "added", 2, sizeof(short));
  auto padded = buffer_expr::make(ctx, "padded", 2, sizeof(short));
  auto stencil = buffer_expr::make(ctx, "stencil", 3, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  var k(ctx, "k");

  func add = func::make(add_1<short>, {{in, {point(x), point(y)}}}, {{added, {x, y}}});

  func pad = func::make_copy({added, {point(x), point(y)}, in->bounds()}, {padded, {x, y}},
      {buffer_expr::make_scalar<short>(ctx, "padding", 0)});

  func stencil_copy = func::make_copy({padded, {point(x), point(y + k - 1)}}, {stencil, {x, y, k}});

  func reduce = func::make(sum_reduce_k, {{stencil, {point(x), point(y), bounds(0, 2)}}}, {{out, {x, y}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 20;
  const int H = 30;
  buffer<short, 2> in_buf({W, H});
  buffer<short, 2> out_buf({W, H});

  init_random(in_buf);
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      short correct = 0;
      for (int dk = 0; dk <= 2; ++dk) {
        int sy = y + dk - 1;
        if (0 <= sy && sy < H) {
          correct += in_buf(x, sy) + 1;
        }
      }
      ASSERT_EQ(correct, out_buf(x, y)) << x << " " << y;
    }
  }
}

// Test aliasing a transposed copy with padding. When padding is present, alias_copy_src
// sets assume_in_bounds=false, which exercises the growing-target-bounds path.
class padded_transposed_copy : public testing::TestWithParam<std::tuple<int, int, int>> {};

INSTANTIATE_TEST_SUITE_P(permutations, padded_transposed_copy, testing::Combine(iota3, iota3, iota3),
    test_params_to_string<padded_transposed_copy::ParamType>);

TEST_P(padded_transposed_copy, pipeline) {
  std::vector<int> permutation = {std::get<0>(GetParam()), std::get<1>(GetParam()), std::get<2>(GetParam())};

  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 3, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 3, sizeof(short));
  auto intm = buffer_expr::make(ctx, "intm", 3, sizeof(short));
  auto padded = buffer_expr::make(ctx, "padded", 3, sizeof(short));

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  func add = func::make(add_1<short>, {{{in, {point(x), point(y), point(z)}}}}, {{{intm, {x, y, z}}}});
  func pad_copy =
      func::make_copy({intm, permute<interval_expr>(permutation, {point(x), point(y), point(z)}), in->bounds()},
          {padded, {x, y, z}}, {buffer_expr::make_scalar<short>(ctx, "padding", 0)}, eval_ctx.copy);
  func copy_out = func::make(opaque_copy<short>, {{padded, {point(x), point(y), point(z)}}}, {{out, {x, y, z}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 8;
  const int H = 5;
  const int D = 3;
  buffer<short, 3> in_buf(permute<index_t>(permutation, {W, H, D}));
  init_random(in_buf);

  buffer<short, 3> out_buf({W, H, D});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        if (in_buf.contains(permute<index_t>(permutation, {x, y, z}))) {
          ASSERT_EQ(out_buf(x, y, z), in_buf(permute<index_t>(permutation, {x, y, z})) + 1);
        } else {
          ASSERT_EQ(out_buf(x, y, z), 0);
        }
      }
    }
  }

  if (is_permutation(permutation)) {
    // intm is aliased to padded, but padded still needs an allocation.
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 1);
  } else {
    // Not a valid permutation, so the copy can't be aliased. Both intm and padded are allocated.
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 2);
  }
}

class padded_self_add : public testing::TestWithParam<bool> {};

INSTANTIATE_TEST_SUITE_P(alias, padded_self_add, testing::Bool());

TEST_P(padded_self_add, pipeline) {
  bool no_alias_buffers = GetParam();
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int));
  auto added = buffer_expr::make(ctx, "added", 2, sizeof(int));
  auto padded = buffer_expr::make(ctx, "padded", 2, sizeof(int));
  auto padding = buffer_expr::make_scalar<int>(ctx, "padding", 3);

  var x(ctx, "x");
  var y(ctx, "y");
  test_context eval_ctx;

  func produce = func::make(add_1<int>, {{in, {point(x), point(y)}}}, {{added, {x, y}}});
  func crop = func::make_copy(
      {added, {point(x + 1), point(y)}}, {padded, {x, y}}, {padding, {point(x), point(y)}}, eval_ctx.copy);
  func consume =
      func::make(subtract<int>, {{added, {point(x), point(y)}}, {padded, {point(x), point(y)}}}, {{out, {x, y}}});

  consume.loops({{y, 2, loop::parallel}});
  produce.compute_at({&consume, y});
  added->store_at({&consume, y});
  padded->store_at({&consume, y});

  pipeline p = build_pipeline(ctx, {in}, {out}, build_options{.no_alias_buffers = no_alias_buffers});

  const int W = 8;
  const int H = 5;

  buffer<int, 2> in_buf({W + 1, H});
  init_random(in_buf);

  buffer<int, 2> out_buf({W, H});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), (in_buf(x, y) + 1) - (in_buf(x + 1, y) + 1));
    }
  }

  if (no_alias_buffers) {
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 6);
  } else {
    // When aliasing, one of the two intermediates is not allocated in each loop iteration.
    ASSERT_EQ(eval_ctx.heap.allocs.size(), 3);
  }
}

TEST(broadcast_new_dim, pipeline) {
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(short));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(short));
  auto intm = buffer_expr::make(ctx, "intm", 3, sizeof(short));
  auto sliced = buffer_expr::make(ctx, "sliced", 2, sizeof(short));

  intm->dim(2) = dim::broadcast();

  var x(ctx, "x");
  var y(ctx, "y");
  var z(ctx, "z");
  test_context eval_ctx;

  func add = func::make(add_1<short>, {{{in, {point(x), point(y)}}}}, {{{intm, {x, y, z}}}});
  func slice = func::make_copy({intm, {point(x), point(y)}}, {sliced, {x, y}}, eval_ctx.copy);
  func copy_out = func::make(opaque_copy<short>, {{sliced, {point(x), point(y)}}}, {{out, {x, y}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  const int W = 8;
  const int H = 5;
  buffer<short, 2> in_buf({W, H});
  init_random(in_buf);

  buffer<short, 2> out_buf({W, H});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      ASSERT_EQ(out_buf(x, y), in_buf(x, y) + 1);
    }
  }
}

TEST(multiple_shared_aliases, pipeline) {
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(int));
  auto intm = buffer_expr::make(ctx, "intm", 1, sizeof(int));
  auto intm1 = buffer_expr::make(ctx, "intm1", 1, sizeof(int));
  auto intm2 = buffer_expr::make(ctx, "intm2", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(int));

  var x(ctx, "x");
  test_context eval_ctx;

  func producer = func::make(add_1<int>, {{in, {point(x)}}}, {{intm, {x}}});
  producer.loops({{x, 1}});

  // We need padding to force bounds expansion and alias sharing.
  auto pad_val = buffer_expr::make_scalar<int>(ctx, "pad", 0);

  // intm1 = copy(intm) with shift -6, pad outside [0, 1] of intm
  func copy1 = func::make_copy({intm, {point(x - 6)}, {bounds(0, 1)}}, {intm1, {x}}, {pad_val}, eval_ctx.copy);

  // intm2 = copy(intm) with shift -4, pad outside [0, 1] of intm
  func copy2 = func::make_copy({intm, {point(x - 4)}, {bounds(0, 1)}}, {intm2, {x}}, {pad_val}, eval_ctx.copy);

  func consumer = func::make(subtract<int>, {{intm1, {point(x)}}, {intm2, {point(x)}}}, {{out, {x}}});
  consumer.loops({{x, 1}});

  copy1.compute_at({&consumer, x});
  copy2.compute_at({&consumer, x});
  intm1->store_at({&consumer, x});
  intm2->store_at({&consumer, x});

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 1> in_buf({2});
  init_random(in_buf);
  buffer<int, 1> out_buf({12});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int i = 0; i < 12; ++i) {
    int val1 = (i - 6 >= 0 && i - 6 <= 1) ? in_buf(i - 6) + 1 : 0;
    int val2 = (i - 4 >= 0 && i - 4 <= 1) ? in_buf(i - 4) + 1 : 0;
    ASSERT_EQ(out_buf(i), val1 - val2);
  }
}

TEST(contiguous_copy_no_checks, pipeline) {
  // Aliased memcpy emits a size check that `options.no_checks` strips; ensure any
  // `make_buffer` wrapper whose body becomes empty is pruned instead of crashing at runtime.
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 2, sizeof(int));
  auto reshaped = buffer_expr::make(ctx, "reshaped", 1, sizeof(int));
  auto side = buffer_expr::make(ctx, "side", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(int));

  in->dim(0).stride = sizeof(int);
  in->dim(1).stride = in->dim(0).extent() * sizeof(int);
  reshaped->dim(0).stride = sizeof(int);

  var x(ctx, "x");
  slinky::call_stmt::attributes attrs;
  attrs.name = "memcpy";
  func reshape = func::make(
      [](const buffer<const void>& src, const buffer<void>& dst) -> index_t {
        assert(src.size_bytes() == dst.size_bytes());
        memcpy(dst.base(), src.base(), dst.size_bytes());
        return 0;
      },
      {{in, {{0, 3}, {0, 1}}}}, {{reshaped, {x}}}, attrs);

  // An independent producer between `reshape` and its consumer causes `lift_decl_invariants`
  // to split `reshaped`'s `make_buffer` around the `buffer_size_bytes` check.
  auto c1 = buffer_expr::make_scalar<int>(ctx, "c1", 1);
  func side_fn = func::make(add_1<int>, {{c1, {}}}, {{side, {x}}});
  func consumer = func::make(subtract<int>, {{reshaped, {point(x)}}, {side, {point(x)}}}, {{out, {x}}});

  build_options opts;
  opts.no_checks = true;
  pipeline p = build_pipeline(ctx, {in}, {out}, opts);

  buffer<int, 2> in_buf({4, 2});
  init_random(in_buf);
  buffer<int, 1> out_buf({8});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  test_context eval_ctx;
  p.evaluate(inputs, outputs, eval_ctx);

  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(out_buf(i), in_buf(i % 4, i / 4) - 2);
  }
}

TEST(padded_copy_of_broadcast_constant, pipeline) {
  // Padded copy of a broadcast constant must not alias the constant buffer or overwrite it with padding.
  node_context ctx;

  auto ones = buffer_expr::make_scalar<int>(ctx, "ones", 1);
  auto pad_zero = buffer_expr::make_scalar<int>(ctx, "zero", 0);
  auto bcast = buffer_expr::make(ctx, "bcast", 1, sizeof(int));
  auto padded = buffer_expr::make(ctx, "padded", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(int));

  var x(ctx, "x");
  test_context eval_ctx;

  func do_bcast = func::make_copy({ones, {}}, {bcast, {x}}, eval_ctx.copy);
  func do_pad = func::make_copy({bcast, {point(x - 1)}, {bounds(0, 3)}}, {padded, {x}}, {pad_zero}, eval_ctx.copy);
  func copy_out = func::make(opaque_copy<int>, {{padded, {point(x)}}}, {{out, {x}}});

  pipeline p = build_pipeline(ctx, {}, {out});

  buffer<int, 1> out_buf({6});
  out_buf.allocate();
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate({}, outputs, eval_ctx);

  for (int i = 0; i < 6; ++i) {
    int expected = (i >= 1 && i <= 4) ? 1 : 0;
    ASSERT_EQ(out_buf(i), expected) << "at index " << i;
  }
}

TEST(padded_copy_of_sibling_slice, pipeline) {
  // Padded copy of a slice of an internal buffer must not grow/alias into sibling slices of that buffer.
  node_context ctx;

  auto in = buffer_expr::make(ctx, "in", 1, sizeof(int));
  auto big = buffer_expr::make(ctx, "big", 1, sizeof(int));
  auto left = buffer_expr::make(ctx, "left", 1, sizeof(int));
  auto right = buffer_expr::make(ctx, "right", 1, sizeof(int));
  auto padded_left = buffer_expr::make(ctx, "padded_left", 1, sizeof(int));
  auto out = buffer_expr::make(ctx, "out", 1, sizeof(int));
  auto pad_zero = buffer_expr::make_scalar<int>(ctx, "zero", 0);

  var x(ctx, "x");
  test_context eval_ctx;

  func prod = func::make(add_1<int>, {{in, {point(x)}}}, {{big, {x}}});
  func slice_left = func::make_copy({big, {point(x)}}, {left, {x}}, eval_ctx.copy);
  func slice_right = func::make_copy({big, {point(x + 4)}}, {right, {x}}, eval_ctx.copy);
  func pad_left =
      func::make_copy({left, {point(x)}, {bounds(0, 3)}}, {padded_left, {x}}, {pad_zero}, eval_ctx.copy);
  // Consume both `padded_left` ([0, 7]) and `right` ([0, 3] aliasing `big[4..7]`).
  func consumer = func::make(
      [](const buffer<const int>& pl, const buffer<const int>& r, const buffer<int>& o) -> index_t {
        for (index_t i = o.dim(0).begin(); i != o.dim(0).end(); ++i) {
          o(i) = pl(i) - r(i % 4);
        }
        return 0;
      },
      {{padded_left, {point(x)}}, {right, {point(x % 4)}}}, {{out, {x}}});

  pipeline p = build_pipeline(ctx, {in}, {out});

  buffer<int, 1> in_buf({8});
  in_buf.allocate();
  for (int i = 0; i < 8; ++i) in_buf(i) = (i + 1) * 10;
  buffer<int, 1> out_buf({8});
  out_buf.allocate();

  const raw_buffer* inputs[] = {&in_buf};
  const raw_buffer* outputs[] = {&out_buf};
  p.evaluate(inputs, outputs, eval_ctx);

  for (int i = 0; i < 8; ++i) {
    int expected_left = (i < 4) ? (in_buf(i) + 1) : 0;
    int expected_right = in_buf(4 + (i % 4)) + 1;
    ASSERT_EQ(out_buf(i), expected_left - expected_right) << "at index " << i;
  }
}

}  // namespace slinky
