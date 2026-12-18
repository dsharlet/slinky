# C++ ↔ Lean Differential Testing Harness (`proofs/diff_test/`)

This directory contains a self-contained C++ JSON serializer, deserializer, and
differential test runner (`run_diff_tests`) that cross-checks C++ Slinky
(`build_pipeline` + `pipeline::evaluate`) against the Lean 4 formalization
(`slinky_oracle`).

## What It Checks

1. **`--mode=oracle`**: Compiles each `PipelineSpec` with Lean `buildPipeline`
   (or `buildPipelineNoChecks` when `options.no_checks = true`), evaluates both
   Lean's `execPipeline` (plus unbounded adversarial concurrent `reverse` and
   `roundRobin` schedules on parallel cases) and Lean's Input IR functional
   semantics (`evalFuncGraphOrdered`), and checks cell-by-cell agreement with
   C++ `evaluate(build_pipeline(spec))`.
2. **`--mode=exec-cpp-stmt`**: Serializes **C++'s actual lowered `Stmt` AST**
   into Lean's `Output.IR.Pipeline`, executes Lean's `execPipeline` (and
   `max_workers`-bounded adversarial concurrent schedules for parallel cases)
   directly on C++'s emitted AST, and checks cell-by-cell agreement with both
   Lean's functional semantics and C++'s native execution.
3. **`--mode=fuzz`**: Generates deterministic randomized DAGs and `LoopNest`
   schedules across 10 topology families (1D/2D elementwise, scale-bias,
   diamonds, 1D/2D sliding/folded stencils, symbolic steps, multi-output
   `split2`, padded copies, `make_concat`, `make_stack`, transpose/shift/resample)
   and validates every case in both `--mode=oracle` and `--mode=exec-cpp-stmt`.

## Building and Running Locally

```bash
# 1. Build the Lean differential oracle
cd proofs && lake build --wfail slinky_oracle && cd ..

# 2. Configure and build the opt-in C++ differential runner
cmake -G Ninja -S . -B /tmp/slinky-diff-build \
  -DSLINKY_ENABLE_TESTS=OFF \
  -DSLINKY_ENABLE_LEAN_DIFF_TESTS=ON
cmake --build /tmp/slinky-diff-build --target run_diff_tests

# 3. Execute the 13 canonical C++ pipelines + 200 fuzzed cases
/tmp/slinky-diff-build/proofs/diff_test/run_diff_tests \
  --oracle proofs/.lake/build/bin/slinky_oracle \
  --fuzz-cases 200 \
  --seed 1337
```
