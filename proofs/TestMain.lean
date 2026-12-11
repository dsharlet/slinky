/-
Executable smoke-test suite exercising the Slinky Input IR functional evaluator
and Output IR executable interpreter across all worked examples.
-/

module

public import Slinky

public def main : IO UInt32 := do
  let checks : List (String × Bool) := [
    ("Elementwise (1D tiled mul2 -> add1 vs functional spec)",
      Slinky.Examples.Elementwise.runElementwiseTest),
    ("StencilFold (2D add1 -> 3x3 stencil, sliding window + foldFactor=3 vs functional spec)",
      Slinky.Examples.StencilFold.runStencilFoldTest),
    ("CopyOps.PaddedCopy (copy_stmt with out-of-bounds pad buffer)",
      Slinky.Examples.CopyOps.runPaddedCopyTest),
    ("CopyOps.Concat (make_concat via crop_dim + copy_stmt)",
      Slinky.Examples.CopyOps.runConcatTest),
    ("CopyOps.Stack (make_stack via slice_dim + copy_stmt)",
      Slinky.Examples.CopyOps.runStackTest),
    ("CopyOps.Transpose (transpose view + copy_stmt)",
      Slinky.Examples.CopyOps.runTransposeTest)
  ]
  let mut failed : Nat := 0
  for (name, ok) in checks do
    if ok then
      IO.println s!"[PASS] {name}"
    else
      IO.eprintln s!"[FAIL] {name}"
      failed := failed + 1
  if failed == 0 then
    IO.println s!"All {checks.length} Slinky semantics tests passed."
    return 0
  else
    IO.eprintln s!"{failed} / {checks.length} tests failed."
    return 1
