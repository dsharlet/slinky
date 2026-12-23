/-
Worked Example 2: 2D Stencil with Sliding Window & Folded Ring-Buffer Storage
(`add1 → sum3x3`, from Slinky `README.md` lines 122–200).

Demonstrates:
1. 2D Input IR (`PipelineSpec`) with stencil bounds `[x - 1, x + 1] × [y - 1, y + 1]`
   and a detached `LoopNest` schedule (tiling `(out, y)` by `1` with `store(intm, root)`
   and `place(intm, ly)`).
2. Lowered sliding-window Output IR (`Pipeline`) allocating `intm` with `foldFactor = 3`
   on dim 1 and running 2 warmup iterations starting at `bufMin out 1 - 2` (where `out`'s
   crop is empty and `sum3x3` is a no-op).
3. Mechanized lemma `stencil_fold3_distinct_slots` proving that any 3 consecutive rows
   `y - 1, y, y + 1` map to pairwise distinct ring-buffer slots under `foldCoord`.
4. Executable test `runStencilFoldTest` verifying functional and folded imperative
   semantics agree on every pixel of a 2D image.
-/

module

public import Slinky.Correctness

@[expose] public section

namespace Slinky.Examples.StencilFold

def vIn   : Var := ⟨0⟩
def vIntm : Var := ⟨1⟩
def vOut  : Var := ⟨2⟩
def vX    : Var := ⟨3⟩
def vY    : Var := ⟨4⟩
def vOutY : Var := ⟨5⟩

def opAdd1   : OpId := ⟨10⟩
def opSum3x3 : OpId := ⟨11⟩

/-- 2D Stencil Input IR (`add1 → sum3x3`) with a `LoopNest` schedule mirroring
    `TEST(loop_nest, sliding_window_explicit_store_root)` in `slinky/builder/test/loop_nest.cc`. -/
def stencilSpec : PipelineSpec :=
  let bIn   := BufferExpr.make vIn   2 (.const 2)
  let bIntm := BufferExpr.make vIntm 2 (.const 2)
  let bOut  := BufferExpr.make vOut  2 (.const 2)
  let fAdd : Func :=
    { id := ⟨0⟩
      kind := .call opAdd1 [] { name := "add1" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
      outputs := [{ buffer := vIntm, dims := [vX, vY] }] }
  let fStencil : Func :=
    { id := ⟨1⟩
      kind := .call opSum3x3 [] { name := "sum3x3" }
      inputs := [{ buffer := vIntm
                   bounds := [ IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1)),
                               IntervalExpr.bounds (.sub (.var vY) (.const 1)) (.add (.var vY) (.const 1)) ] }]
      outputs := [{ buffer := vOut, dims := [vX, vY] }] }
  let (ly, nest0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] (.const 1) Stmt.loopSerial
  let nest := (nest0.place vIntm ly).store vIntm LoopNest.root
  { args := []
    inputs := [vIn]
    outputs := [vOut]
    buffers := [bIn, bIntm, bOut]
    funcs := [fAdd, fStencil]
    loops := nest }

/-- Lowered sliding-window + `foldFactor = 3` Output IR `Pipeline` matching `README.md` lines 177–189. -/
def stencilFoldedPipeline : Pipeline :=
  let intmDim0 : DimExpr :=
    { bounds := IntervalExpr.bounds (.sub (.bufMin vOut 0) (.const 1)) (.add (.bufMax vOut 0) (.const 1)) }
  let intmDim1 : DimExpr :=
    { bounds := IntervalExpr.bounds (.sub (.bufMin vOut 1) (.const 1)) (.add (.bufMax vOut 1) (.const 1))
      foldFactor := some (.const 3) }
  let loopBounds : IntervalExpr :=
    IntervalExpr.bounds (.sub (.bufMin vOut 1) (.const 2)) (.bufMax vOut 1)
  let loopBody : Stmt :=
    .block [
      .cropDim vIntm vIntm 1 (IntervalExpr.point (.add (.var vOutY) (.const 1)))
        (.callStmt opAdd1 [vIn] [vIntm]),
      .cropDim vOut vOut 1 (IntervalExpr.point (.var vOutY))
        (.callStmt opSum3x3 [vIntm] [vOut])
    ]
  let body : Stmt :=
    .allocate vIntm .automatic (.const 2) [intmDim0, intmDim1]
      (.loop vOutY Stmt.loopSerial loopBounds (some (.const 1)) loopBody)
  { args := [], inputs := [vIn], outputs := [vOut], body := body }

/-- Pure 2D elementwise `+1` spec. -/
def add1Spec2D : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [src] => (src.data [c.getD 0 0, c.getD 1 0]).map (· + 1)
    | _ => none

/-- Pure 2D 3×3 stencil sum spec. -/
def sum3x3Spec2D : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [src] =>
      let x := c.getD 0 0
      let y := c.getD 1 0
      let offsets : List (Int × Int) :=
        [(-1, -1), (0, -1), (1, -1),
         (-1,  0), (0,  0), (1,  0),
         (-1,  1), (0,  1), (1,  1)]
      offsets.foldlM (fun acc (dx, dy) =>
        (src.data [x + dx, y + dy]).map (acc + ·)) 0
    | _ => none

def add1Cb2D : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf src [c.getD 0 0, c.getD 1 0] with
          | some v =>
            match curH.writeBuf dst c (v + 1) with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

def sum3x3Cb2D : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        let offsets : List (Int × Int) :=
          [(-1, -1), (0, -1), (1, -1),
           (-1,  0), (0,  0), (1,  0),
           (-1,  1), (0,  1), (1,  1)]
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let x := c.getD 0 0
          let y := c.getD 1 0
          match offsets.foldlM (fun (acc : Val) (dx, dy) =>
            (h.readBuf src [x + dx, y + dy]).map (acc + ·)) (0 : Val) with
          | some total =>
            match curH.writeBuf dst c total with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

def stencilOpEnv : OpEnv :=
  { ops := fun id =>
      if id == opAdd1 then some add1Spec2D
      else if id == opSum3x3 then some sum3x3Spec2D
      else none }

def stencilRtEnv : RuntimeOpEnv :=
  { ops := fun id =>
      if id == opAdd1 then some add1Cb2D
      else if id == opSum3x3 then some sum3x3Cb2D
      else none }

/-- Ring-buffer non-interference lemma: for any 2D allocation folded by `foldFactor = 3`
    on dimension 1, any two distinct rows within the 3-row stencil window `[y - 1, y + 1]`
    map to distinct folded storage keys under `foldCoord`. -/
theorem stencil_fold3_distinct_slots (x y y₁ y₂ loX hiX loY hiY : Int)
    (h1 : y - 1 ≤ y₁ ∧ y₁ ≤ y + 1) (h2 : y - 1 ≤ y₂ ∧ y₂ ≤ y + 1) (hne : y₁ ≠ y₂) :
    foldCoord [⟨loX, hiX, 1, DimVal.unfolded⟩, ⟨loY, hiY, 1, 3⟩] [x, y₁] ≠
    foldCoord [⟨loX, hiX, 1, DimVal.unfolded⟩, ⟨loY, hiY, 1, 3⟩] [x, y₂] := by
  intro heq
  simp only [foldCoord, List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil,
    List.getD_eq_getElem?_getD, List.getElem?_cons_zero, List.getElem?_cons_succ,
    Option.getD_some, DimVal.slotCoord, DimVal.unfolded,
    List.cons.injEq, and_true] at heq
  have hmod : slinkyMod y₁ 3 = slinkyMod y₂ 3 := by
    simpa using heq.2
  have hEqY : y₁ = y₂ :=
    eq_of_slinkyMod_eq_of_dist_lt (by omega : (0 : Int) < 3) (by omega) (by omega) hmod
  exact hne hEqY

/-- Executable end-to-end test comparing functional `evalFuncGraphOrdered` vs.
    sliding-window + `foldFactor = 3` `execPipeline` on a 4×5 output (6×7 input). -/
def runStencilFoldTest : Bool :=
  let inDims : List DimVal := [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 5, 12, DimVal.unfolded⟩]
  let outDims : List DimVal := [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 4, 8, DimVal.unfolded⟩]
  let initFn : Coord → Option Val := fun c => some (c.getD 0 0 * 7 + c.getD 1 0 * 3 + 5)
  let (_, inBuf, h1) := Heap.empty.allocInit inDims 2 initFn
  let (_, outBuf, h2) := h1.alloc outDims 2
  match evalFuncGraphOrdered stencilOpEnv stencilSpec [] [inBuf] [readMathBuf h2 inBuf] [outBuf],
        execPipeline stencilRtEnv 200 stencilFoldedPipeline [] [inBuf] [outBuf]
          (RuntimeState.ofHeap h2) with
  | .ok [expectedOut], .ok (.ok stFinal) =>
    (Box.allCoords outBuf.domain).all fun c =>
      stFinal.heap.readBuf outBuf c == expectedOut.data c &&
      (stFinal.heap.readBuf outBuf c).isSome
  | _, _ => false

end Slinky.Examples.StencilFold
