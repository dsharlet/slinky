/-
Worked Example 3: Copy Operations (`makePaddedCopy`, `makeConcat`, `makeStack`) and `transpose`.

Exercises:
1. Padded 1D copy (`Func.makePaddedCopy` vs `Stmt.copyStmt` with `pad := some vPad`).
2. 1D Concatenation (`Func.makeConcat` vs `cropBuffer` + `copyStmt` block).
3. 2D Stack (`Func.makeStack` vs `sliceBuffer` + `copyStmt` block).
4. 2D Transpose (`Stmt.transpose` swapping dims `(0, 1) ↦ (1, 0)` and inserting a broadcast dim).
-/

module

public import Slinky.Correctness

@[expose] public section

namespace Slinky.Examples.CopyOps

def vA   : Var := ⟨0⟩
def vB   : Var := ⟨1⟩
def vPad : Var := ⟨2⟩
def vOut : Var := ⟨3⟩
def vT   : Var := ⟨4⟩
def vX   : Var := ⟨5⟩
def vY   : Var := ⟨6⟩

/-! ### 1. Padded Copy -/

def paddedCopySpec : PipelineSpec :=
  let bA   := BufferExpr.make vA 1 (.const 4)
  let bPad := BufferExpr.makeScalar vPad 4 99
  let bOut := BufferExpr.make vOut 1 (.const 4)
  let fCopy := Func.makePaddedCopy ⟨0⟩
    { buffer := vA, bounds := [IntervalExpr.point (.var vX)] }
    { buffer := vOut, dims := [vX] }
    { buffer := vPad, bounds := [] }
  { inputs := [vA], outputs := [vOut], buffers := [bA, bPad, bOut], funcs := [fCopy] }

def paddedCopyPipeline : Pipeline :=
  let padCB := ConstBuffer.scalar 4 99
  { inputs := [vA], outputs := [vOut]
    body := .letStmt [(vPad, .constBuf padCB)]
      (.copyStmt none vA [.var vX] vOut [vX] (some vPad)) }

def runPaddedCopyTest : Bool :=
  let (_, aBuf, h1) := Heap.empty.allocInit [⟨2, 4, 4, DimVal.unfolded⟩] 4
    (fun c => some (c.getD 0 0 * 10))
  let (_, outBuf, h2) := h1.alloc [⟨0, 6, 4, DimVal.unfolded⟩] 4
  match evalFuncGraphOrdered OpEnv.empty paddedCopySpec [] [aBuf] [readMathBuf h2 aBuf] [outBuf],
        execPipeline RuntimeOpEnv.empty 50 paddedCopyPipeline [] [aBuf] [outBuf]
          (RuntimeState.ofHeap h2) with
  | .ok [expected], .ok (.ok stFinal) =>
    (Interval.elements ⟨0, 6⟩).all fun x =>
      let got := stFinal.heap.readBuf outBuf [x]
      let want := if 2 ≤ x && x ≤ 4 then some (x * 10) else some 99
      got == expected.data [x] && got == want
  | _, _ => false

/-! ### 2. 1D Concatenation (`[0, 3)` from `A`, `[3, 6)` from `B`) -/

def concatSpec : PipelineSpec :=
  let bA := BufferExpr.make vA 1 (.const 4)
  let bB := BufferExpr.make vB 1 (.const 4)
  let bOut := BufferExpr.make vOut 1 (.const 4)
  let fConcat := Func.makeConcat ⟨0⟩ [vA, vB] { buffer := vOut, dims := [vX] }
    0 [.const 0, .const 3, .const 6]
  { inputs := [vA, vB], outputs := [vOut], buffers := [bA, bB, bOut], funcs := [fConcat] }

def concatPipeline : Pipeline :=
  { inputs := [vA, vB], outputs := [vOut]
    body := .block [
      .cropBuffer vOut vOut [IntervalExpr.range (.const 0) (.const 3)]
        (.cropBuffer vA vA [IntervalExpr.range (.const 0) (.const 3)]
          (.copyStmt none vA [.sub (.var vX) (.const 0)] vOut [vX] none)),
      .cropBuffer vOut vOut [IntervalExpr.range (.const 3) (.const 6)]
        (.cropBuffer vB vB [IntervalExpr.range (.const 0) (.const 3)]
          (.copyStmt none vB [.sub (.var vX) (.const 3)] vOut [vX] none))
    ] }

def runConcatTest : Bool :=
  let (_, aBuf, h1) := Heap.empty.allocInit [⟨0, 2, 4, DimVal.unfolded⟩] 4
    (fun c => some (100 + c.getD 0 0))
  let (_, bBuf, h2) := h1.allocInit [⟨0, 2, 4, DimVal.unfolded⟩] 4
    (fun c => some (200 + c.getD 0 0))
  let (_, outBuf, h3) := h2.alloc [⟨0, 5, 4, DimVal.unfolded⟩] 4
  match evalFuncGraphOrdered OpEnv.empty concatSpec [] [aBuf, bBuf]
          [readMathBuf h3 aBuf, readMathBuf h3 bBuf] [outBuf],
        execPipeline RuntimeOpEnv.empty 50 concatPipeline [] [aBuf, bBuf] [outBuf]
          (RuntimeState.ofHeap h3) with
  | .ok [expected], .ok (.ok stFinal) =>
    (Interval.elements ⟨0, 5⟩).all fun x =>
      let got := stFinal.heap.readBuf outBuf [x]
      let want := if x < 3 then some (100 + x) else some (200 + (x - 3))
      got == expected.data [x] && got == want
  | _, _ => false

/-! ### 3. 2D Stack (`[A, B]` stacked along dim 1) -/

def stackSpec : PipelineSpec :=
  let bA := BufferExpr.make vA 1 (.const 4)
  let bB := BufferExpr.make vB 1 (.const 4)
  let bOut := BufferExpr.make vOut 2 (.const 4)
  let fStack := Func.makeStack ⟨0⟩ [(vA, 1), (vB, 1)] { buffer := vOut, dims := [vX, vY] } 1
  { inputs := [vA, vB], outputs := [vOut], buffers := [bA, bB, bOut], funcs := [fStack] }

def stackPipeline : Pipeline :=
  { inputs := [vA, vB], outputs := [vOut]
    body := .block [
      .sliceBuffer vOut vOut [none, some (.const 0)]
        (.copyStmt none vA [.var vX] vOut [vX] none),
      .sliceBuffer vOut vOut [none, some (.const 1)]
        (.copyStmt none vB [.var vX] vOut [vX] none)
    ] }

def runStackTest : Bool :=
  let (_, aBuf, h1) := Heap.empty.allocInit [⟨0, 3, 4, DimVal.unfolded⟩] 4
    (fun c => some (10 + c.getD 0 0))
  let (_, bBuf, h2) := h1.allocInit [⟨0, 3, 4, DimVal.unfolded⟩] 4
    (fun c => some (20 + c.getD 0 0))
  let (_, outBuf, h3) := h2.alloc [⟨0, 3, 4, DimVal.unfolded⟩, ⟨0, 1, 16, DimVal.unfolded⟩] 4
  match evalFuncGraphOrdered OpEnv.empty stackSpec [] [aBuf, bBuf]
          [readMathBuf h3 aBuf, readMathBuf h3 bBuf] [outBuf],
        execPipeline RuntimeOpEnv.empty 50 stackPipeline [] [aBuf, bBuf] [outBuf]
          (RuntimeState.ofHeap h3) with
  | .ok [expected], .ok (.ok stFinal) =>
    (Box.allCoords outBuf.domain).all fun c =>
      let x := c.getD 0 0
      let y := c.getD 1 0
      let got := stFinal.heap.readBuf outBuf [x, y]
      let want := if y == 0 then some (10 + x) else some (20 + x)
      got == expected.data [x, y] && got == want
  | _, _ => false

/-! ### 4. 2D Transpose (`(x, y) ↦ (y, x)`) -/

def transposePipeline : Pipeline :=
  { inputs := [vA], outputs := [vOut]
    body := .transpose vT vA [some 1, some 0]
      (.copyStmt none vT [.var vX, .var vY] vOut [vX, vY] none) }

def runTransposeTest : Bool :=
  -- `A` has dims `[0..1] × [0..2]`, so transposed `T` and `Out` have dims `[0..2] × [0..1]`.
  let (_, aBuf, h1) := Heap.empty.allocInit
    [⟨0, 1, 4, DimVal.unfolded⟩, ⟨0, 2, 8, DimVal.unfolded⟩] 4
    (fun c => some (c.getD 0 0 * 10 + c.getD 1 0))
  let (_, outBuf, h2) := h1.alloc
    [⟨0, 2, 4, DimVal.unfolded⟩, ⟨0, 1, 12, DimVal.unfolded⟩] 4
  match execPipeline RuntimeOpEnv.empty 50 transposePipeline [] [aBuf] [outBuf]
          (RuntimeState.ofHeap h2) with
  | .ok (.ok stFinal) =>
    (Box.allCoords outBuf.domain).all fun c =>
      let x := c.getD 0 0
      let y := c.getD 1 0
      stFinal.heap.readBuf outBuf [x, y] == some (y * 10 + x)
  | _ => false

def runAllCopyOpsTests : Bool :=
  runPaddedCopyTest && runConcatTest && runStackTest && runTransposeTest

end Slinky.Examples.CopyOps
