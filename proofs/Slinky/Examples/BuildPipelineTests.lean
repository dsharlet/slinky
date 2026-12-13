/-
End-to-end executable tests for the verified DAG-based `buildPipeline`.

Compiles diverse `PipelineSpec` graphs with `buildPipeline`, executes the generated
`Pipeline` via `execPipeline`, and verifies cell-by-cell agreement against the
schedule-independent functional evaluator `evalFuncGraphOrdered`, plus negative tests
confirming rejection of cyclic graphs and invalid schedules.
-/

module

public import Slinky.Builder.Emit
public import Slinky.Examples.Elementwise
public import Slinky.Examples.StencilFold
public import Slinky.Examples.CopyOps

@[expose] public section

namespace Slinky.Examples.BuildPipelineTests

open Slinky.Builder

/-- Helper: compile `spec` with `buildPipeline`, run both `evalFuncGraphOrdered` and
    `execPipeline`, and verify every output buffer matches cell-by-cell on its domain. -/
def checkCompiledMatchesFunctional (opEnv : OpEnv) (rtEnv : RuntimeOpEnv)
    (spec : PipelineSpec) (argVals : List Int)
    (inBufs outBufs : List BufferVal) (h₀ : Heap) (fuel : Nat := 500) : Bool :=
  match buildPipeline spec with
  | .error _ => false
  | .ok pipe =>
    match evalFuncGraphOrdered opEnv spec argVals inBufs (inBufs.map (readMathBuf h₀)) outBufs,
          execPipeline rtEnv fuel pipe argVals inBufs outBufs (RuntimeState.ofHeap h₀) with
    | .ok expectedOuts, .ok (.ok stFinal) =>
      expectedOuts.length == outBufs.length &&
      (outBufs.zip expectedOuts).all fun (ob, expMB) =>
        (Box.allCoords ob.domain).all fun c =>
          let got := stFinal.heap.readBuf ob c
          got.isSome && got == expMB.data c
    | _, _ => false

/-! ### 1. 1D Tiled Elementwise (`Elementwise.elementwiseSpec 3`) -/

def runElementwiseBuildTest : Bool :=
  let dim10 : DimVal := ⟨0, 9, 4, DimVal.unfolded⟩
  let (_, inBuf, h1) := Heap.empty.allocInit [dim10] 4 (fun c => some (c.getD 0 0 + 10))
  let (_, outBuf, h2) := h1.alloc [dim10] 4
  checkCompiledMatchesFunctional Elementwise.testOpEnv Elementwise.testRtEnv
    (Elementwise.elementwiseSpec 3) [] [inBuf] [outBuf] h2

/-! ### 2. 2D Stencil (`StencilFold.stencilSpec`) -/

def runStencilBuildTest : Bool :=
  let (_, inBuf, h1) := Heap.empty.allocInit
    [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 4, 12, DimVal.unfolded⟩] 2
    (fun c => some (c.getD 0 0 + 10 * c.getD 1 0 + 5))
  let (_, outBuf, h2) := h1.alloc
    [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 3, 8, DimVal.unfolded⟩] 2
  checkCompiledMatchesFunctional StencilFold.stencilOpEnv StencilFold.stencilRtEnv
    StencilFold.stencilSpec [] [inBuf] [outBuf] h2

/-! ### 3. Diamond DAG (`in → a, b → out`) -/

def opBinAdd : OpId := ⟨20⟩

def binAddSpec : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [a, b] =>
      match a.data [c.getD 0 0], b.data [c.getD 0 0] with
      | some va, some vb => some (va + vb)
      | _, _ => none
    | _ => none

def binAddCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [a, b], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf a [c.getD 0 0], h.readBuf b [c.getD 0 0] with
          | some va, some vb =>
            match curH.writeBuf dst c (va + vb) with
            | some h' => .ok h'
            | none => .error 1
          | _, _ => .error 1) h
    | _, _ => .error 1

def diamondSpec : PipelineSpec :=
  let vIn  : Var := ⟨0⟩
  let vA   : Var := ⟨1⟩
  let vB   : Var := ⟨2⟩
  let vOut : Var := ⟨3⟩
  let vX   : Var := ⟨4⟩
  let fA : Func :=
    { id := ⟨0⟩
      kind := .call Elementwise.opAdd1 [] { name := "add1" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vA, dims := [vX] }] }
  let fB : Func :=
    { id := ⟨1⟩
      kind := .call Elementwise.opMul2 [] { name := "mul2" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vB, dims := [vX] }] }
  let fOut : Func :=
    { id := ⟨2⟩
      kind := .call opBinAdd [] { name := "add" }
      inputs := [ { buffer := vA, bounds := [IntervalExpr.point (.var vX)] },
                  { buffer := vB, bounds := [IntervalExpr.point (.var vX)] } ]
      outputs := [{ buffer := vOut, dims := [vX] }] }
  let (_, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const 3)
  { inputs := [vIn]
    outputs := [vOut]
    buffers := [ BufferExpr.make vIn 1 (.const 4), BufferExpr.make vA 1 (.const 4),
                 BufferExpr.make vB 1 (.const 4), BufferExpr.make vOut 1 (.const 4) ]
    funcs := [fA, fB, fOut]
    loops := nest }

def runDiamondBuildTest : Bool :=
  let opEnv : OpEnv :=
    { ops := fun id =>
        if id == Elementwise.opAdd1 then some (Elementwise.unaryOpSpec (· + 1))
        else if id == Elementwise.opMul2 then some (Elementwise.unaryOpSpec (· * 2))
        else if id == opBinAdd then some binAddSpec
        else none }
  let rtEnv : RuntimeOpEnv :=
    { ops := fun id =>
        if id == Elementwise.opAdd1 then some (Elementwise.unaryRuntimeCb (· + 1))
        else if id == Elementwise.opMul2 then some (Elementwise.unaryRuntimeCb (· * 2))
        else if id == opBinAdd then some binAddCb
        else none }
  let dim8 : DimVal := ⟨0, 7, 4, DimVal.unfolded⟩
  let (_, inBuf, h1) := Heap.empty.allocInit [dim8] 4 (fun c => some (c.getD 0 0 + 3))
  let (_, outBuf, h2) := h1.alloc [dim8] 4
  checkCompiledMatchesFunctional opEnv rtEnv diamondSpec [] [inBuf] [outBuf] h2

/-! ### 4. Padded Copy (External Input & Internal Buffer with `inputCrop`) -/

def internalPaddedCopySpec : PipelineSpec :=
  let vIn  : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let vPad : Var := ⟨2⟩
  let vOut : Var := ⟨3⟩
  let vX   : Var := ⟨4⟩
  let fMul : Func :=
    { id := ⟨0⟩
      kind := .call Elementwise.opMul2 [] { name := "mul2" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vTmp, dims := [vX] }] }
  let fPadCopy : Func :=
    Func.makePaddedCopy ⟨1⟩
      { buffer := vTmp
        bounds := [IntervalExpr.point (.var vX)]
        inputCrop := [IntervalExpr.bounds (.const 2) (.const 5)] }
      { buffer := vOut, dims := [vX] }
      { buffer := vPad, bounds := [] }
  { inputs := [vIn]
    outputs := [vOut]
    buffers := [ BufferExpr.make vIn 1 (.const 4), BufferExpr.make vTmp 1 (.const 4),
                 BufferExpr.makeScalar vPad 4 77, BufferExpr.make vOut 1 (.const 4) ]
    funcs := [fMul, fPadCopy] }

def runPaddedCopyBuildTest : Bool :=
  -- 4a. External input padded copy with `noChecks := true` (smaller input `[2..4]` falls back to pad `99`).
  let (_, aBufSmall, h1) := Heap.empty.allocInit [⟨2, 4, 4, DimVal.unfolded⟩] 4
    (fun c => some (c.getD 0 0 * 10))
  let (_, outExt1, h2) := h1.alloc [⟨0, 6, 4, DimVal.unfolded⟩] 4
  let okExtSmall := checkCompiledMatchesFunctional OpEnv.empty RuntimeOpEnv.empty
    { CopyOps.paddedCopySpec with options := { noChecks := true } } [] [aBufSmall] [outExt1] h2
  -- 4b. External input padded copy with full checks (`noChecks := false`) when input covers output.
  let (_, aBufFull, h2b) := Heap.empty.allocInit [⟨0, 6, 4, DimVal.unfolded⟩] 4
    (fun c => some (c.getD 0 0 * 10))
  let (_, outExt2, h2c) := h2b.alloc [⟨0, 6, 4, DimVal.unfolded⟩] 4
  let okExtFull := checkCompiledMatchesFunctional OpEnv.empty RuntimeOpEnv.empty
    CopyOps.paddedCopySpec [] [aBufFull] [outExt2] h2c
  -- 4c. Internal buffer padded copy with `inputCrop := [2..5]` and pad `77` (with full checks).
  let (_, inBuf, h3) := Heap.empty.allocInit [⟨0, 7, 4, DimVal.unfolded⟩] 4
    (fun c => some (c.getD 0 0 + 5))
  let (_, outInt, h4) := h3.alloc [⟨0, 7, 4, DimVal.unfolded⟩] 4
  let okInt := checkCompiledMatchesFunctional Elementwise.testOpEnv Elementwise.testRtEnv
    internalPaddedCopySpec [] [inBuf] [outInt] h4
  okExtSmall && okExtFull && okInt

/-! ### 5. `makeConcat` and `makeStack` -/

def runConcatBuildTest : Bool :=
  let (_, aBuf, h1) := Heap.empty.allocInit [⟨0, 2, 4, DimVal.unfolded⟩] 4
    (fun c => some (100 + c.getD 0 0))
  let (_, bBuf, h2) := h1.allocInit [⟨0, 2, 4, DimVal.unfolded⟩] 4
    (fun c => some (200 + c.getD 0 0))
  let (_, outBuf, h3) := h2.alloc [⟨0, 5, 4, DimVal.unfolded⟩] 4
  checkCompiledMatchesFunctional OpEnv.empty RuntimeOpEnv.empty
    CopyOps.concatSpec [] [aBuf, bBuf] [outBuf] h3

def runStackBuildTest : Bool :=
  let (_, aBuf, h1) := Heap.empty.allocInit [⟨0, 3, 4, DimVal.unfolded⟩] 4
    (fun c => some (10 + c.getD 0 0))
  let (_, bBuf, h2) := h1.allocInit [⟨0, 3, 4, DimVal.unfolded⟩] 4
    (fun c => some (20 + c.getD 0 0))
  let (_, outBuf, h3) := h2.alloc [⟨0, 3, 4, DimVal.unfolded⟩, ⟨0, 1, 16, DimVal.unfolded⟩] 4
  checkCompiledMatchesFunctional OpEnv.empty RuntimeOpEnv.empty
    CopyOps.stackSpec [] [aBuf, bBuf] [outBuf] h3

/-! ### 6. Constant Buffer + User `lets` + External Metadata + Call Scalars -/

def opBiasShift : OpId := ⟨21⟩

def biasShiftSpec : OpSpec :=
  fun scalars inBufs _ c =>
    match scalars, inBufs with
    | [off, span], [src, bias] =>
      match src.data [c.getD 0 0], bias.data [c.getD 0 0] with
      | some v, some b => some (v + b + off + span)
      | _, _ => none
    | _, _ => none

def biasShiftCb : RuntimeCallback :=
  fun inBufs outBufs scalars h =>
    match scalars, inBufs, outBufs with
    | [off, span], [src, bias], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf src [c.getD 0 0], h.readBuf bias [c.getD 0 0] with
          | some v, some b =>
            match curH.writeBuf dst c (v + b + off + span) with
            | some h' => .ok h'
            | none => .error 1
          | _, _ => .error 1) h
    | _, _, _ => .error 1

def constLetsMetaSpec : PipelineSpec :=
  let vArg  : Var := ⟨0⟩
  let vIn   : Var := ⟨1⟩
  let vBias : Var := ⟨2⟩
  let vOut  : Var := ⟨3⟩
  let vOff  : Var := ⟨4⟩
  let vSpan : Var := ⟨5⟩
  let vX    : Var := ⟨6⟩
  let biasCB : ConstBuffer :=
    { elemSize := 4
      dims := [⟨0, 7, 4, DimVal.unfolded⟩]
      entries := (List.range 8).map fun (k : Nat) => ([(k : Int)], 100 + (k : Int)) }
  let bBias : BufferExpr :=
    { sym := vBias
      elemSize := .const 4
      dims := [⟨IntervalExpr.bounds (.const 0) (.const 7), some (.const 4), none⟩]
      constant := some biasCB }
  let fMain : Func :=
    { id := ⟨0⟩
      kind := .call opBiasShift [.var vOff, .var vSpan] { name := "biasShift" }
      inputs := [ { buffer := vIn, bounds := [IntervalExpr.point (.var vX)] },
                  { buffer := vBias, bounds := [IntervalExpr.point (.var vX)] } ]
      outputs := [{ buffer := vOut, dims := [vX] }] }
  let (_, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const 3)
  { args := [vArg]
    inputs := [vIn]
    outputs := [vOut]
    buffers := [BufferExpr.make vIn 1 (.const 4), bBias, BufferExpr.make vOut 1 (.const 4)]
    funcs := [fMain]
    lets := [ (vOff, .add (.var vArg) (.const 1)),
              (vSpan, .sub (.bufMax vOut 0) (.bufMin vOut 0)) ]
    loops := nest }

def runConstLetsMetaBuildTest : Bool :=
  let opEnv : OpEnv := { ops := fun id => if id == opBiasShift then some biasShiftSpec else none }
  let rtEnv : RuntimeOpEnv := { ops := fun id => if id == opBiasShift then some biasShiftCb else none }
  let dim6 : DimVal := ⟨1, 6, 4, DimVal.unfolded⟩
  let (_, inBuf, h1) := Heap.empty.allocInit [dim6] 4 (fun c => some (c.getD 0 0 * 3))
  let (_, outBuf, h2) := h1.alloc [dim6] 4
  checkCompiledMatchesFunctional opEnv rtEnv constLetsMetaSpec [5] [inBuf] [outBuf] h2

/-! ### 7. 2D Nested Tiled `LoopNest` (`ly` outer, `lx` inner, with `place` & `store`) -/

def opMul2_2D : OpId := ⟨22⟩

def mul2Spec2D : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [src] => (src.data [c.getD 0 0, c.getD 1 0]).map (· * 2)
    | _ => none

def mul2Cb2D : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          match h.readBuf src [c.getD 0 0, c.getD 1 0] with
          | some v =>
            match curH.writeBuf dst c (v * 2) with
            | some h' => .ok h'
            | none => .error 1
          | none => .error 1) h
    | _, _ => .error 1

def nested2DTiledSpec : PipelineSpec :=
  let vIn  : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let vOut : Var := ⟨2⟩
  let vX   : Var := ⟨3⟩
  let vY   : Var := ⟨4⟩
  let fMul : Func :=
    { id := ⟨0⟩
      kind := .call opMul2_2D [] { name := "mul2_2d" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
      outputs := [{ buffer := vTmp, dims := [vX, vY] }] }
  let fAdd : Func :=
    { id := ⟨1⟩
      kind := .call StencilFold.opAdd1 [] { name := "add1_2d" }
      inputs := [{ buffer := vTmp, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
      outputs := [{ buffer := vOut, dims := [vX, vY] }] }
  let (ly, nest0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] (.const 2)
  let (lx, nest1) := nest0.addLoop ly [⟨vOut, vX⟩] (.const 3)
  let nest := (nest1.place vTmp lx).store vTmp ly
  { inputs := [vIn]
    outputs := [vOut]
    buffers := [ BufferExpr.make vIn 2 (.const 4), BufferExpr.make vTmp 2 (.const 4),
                 BufferExpr.make vOut 2 (.const 4) ]
    funcs := [fMul, fAdd]
    loops := nest }

def runNested2DTiledBuildTest : Bool :=
  let opEnv : OpEnv :=
    { ops := fun id =>
        if id == opMul2_2D then some mul2Spec2D
        else if id == StencilFold.opAdd1 then some StencilFold.add1Spec2D
        else none }
  let rtEnv : RuntimeOpEnv :=
    { ops := fun id =>
        if id == opMul2_2D then some mul2Cb2D
        else if id == StencilFold.opAdd1 then some StencilFold.add1Cb2D
        else none }
  let dims : List DimVal := [⟨-1, 3, 4, DimVal.unfolded⟩, ⟨0, 4, 20, DimVal.unfolded⟩]
  let (_, inBuf, h1) := Heap.empty.allocInit dims 4
    (fun c => some (c.getD 0 0 * 7 + c.getD 1 0))
  let (_, outBuf, h2) := h1.alloc dims 4
  checkCompiledMatchesFunctional opEnv rtEnv nested2DTiledSpec [] [inBuf] [outBuf] h2 1000

/-! ### 8. Negative Rejection Tests (Cycles & Invalid Schedules) -/

def runNegativeRejectionTests : Bool :=
  let vA   : Var := ⟨0⟩
  let vB   : Var := ⟨1⟩
  let vOut : Var := ⟨2⟩
  let vX   : Var := ⟨3⟩
  -- 8a. Cyclic dependency: `a → b → a`
  let cyclicSpec : PipelineSpec :=
    { inputs := []
      outputs := [vOut]
      buffers := [ BufferExpr.make vA 1 (.const 4), BufferExpr.make vB 1 (.const 4),
                   BufferExpr.make vOut 1 (.const 4) ]
      funcs := [
        { id := ⟨0⟩, kind := .call Elementwise.opAdd1 [] {},
          inputs := [{ buffer := vB, bounds := [IntervalExpr.point (.var vX)] }],
          outputs := [{ buffer := vA, dims := [vX] }] },
        { id := ⟨1⟩, kind := .call Elementwise.opMul2 [] {},
          inputs := [{ buffer := vA, bounds := [IntervalExpr.point (.var vX)] }],
          outputs := [{ buffer := vB, dims := [vX] }] },
        { id := ⟨2⟩, kind := .call Elementwise.opAdd1 [] {},
          inputs := [{ buffer := vB, bounds := [IntervalExpr.point (.var vX)] }],
          outputs := [{ buffer := vOut, dims := [vX] }] }
      ] }
  -- 8b. Invalid schedule: `store` deeper than `compute` (`store(tmp, l1)` while `place(tmp, root)`)
  let vIn : Var := ⟨4⟩
  let (l1, nestBadStore0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const 2)
  let nestBadStore := (nestBadStore0.place vA LoopNest.root).store vA l1
  let badStoreSpec : PipelineSpec :=
    { inputs := [vIn]
      outputs := [vOut]
      buffers := [ BufferExpr.make vIn 1 (.const 4), BufferExpr.make vA 1 (.const 4),
                   BufferExpr.make vOut 1 (.const 4) ]
      funcs := [
        { id := ⟨0⟩, kind := .call Elementwise.opMul2 [] {},
          inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }],
          outputs := [{ buffer := vA, dims := [vX] }] },
        { id := ⟨1⟩, kind := .call Elementwise.opAdd1 [] {},
          inputs := [{ buffer := vA, bounds := [IntervalExpr.point (.var vX)] }],
          outputs := [{ buffer := vOut, dims := [vX] }] }
      ]
      loops := nestBadStore }
  -- 8c. Invalid LoopNest tree: self-parent loop (`parent := 1` for loop 1)
  let badTreeSpec : PipelineSpec :=
    { badStoreSpec with
      loops := { loops := [{ parent := 1, dims := [⟨vOut, vX⟩], step := .const 2 }] } }
  let rej1 := match buildPipeline cyclicSpec with | .error _ => true | .ok _ => false
  let rej2 := match buildPipeline badStoreSpec with | .error _ => true | .ok _ => false
  let rej3 := match buildPipeline badTreeSpec with | .error _ => true | .ok _ => false
  rej1 && rej2 && rej3

end Slinky.Examples.BuildPipelineTests
