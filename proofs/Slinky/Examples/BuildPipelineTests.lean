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

/-! ### 9. Stage 3a AST Inspection Helpers -/

mutual
def findAllocateDims? (target : Var) : Stmt → Option (List DimExpr)
  | .allocate sym _ _ dims body =>
    if sym == target then some dims else findAllocateDims? target body
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .makeBuffer _ _ _ _ body
  | .cloneBuffer _ _ body | .cropBuffer _ _ _ body | .cropDim _ _ _ _ body
  | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body | .transpose _ _ _ body =>
    findAllocateDims? target body
  | .block stmts => findAllocateDimsList? target stmts
  | .async _ task body =>
    match findAllocateDims? target task with
    | some d => some d
    | none => findAllocateDims? target body
  | .nop | .callStmt .. | .copyStmt .. | .check _ => none

def findAllocateDimsList? (target : Var) : List Stmt → Option (List DimExpr)
  | [] => none
  | s :: rest =>
    match findAllocateDims? target s with
    | some d => some d
    | none => findAllocateDimsList? target rest
end

mutual
def findFirstLoopBounds? : Stmt → Option IntervalExpr
  | .loop _ _ bounds _ _ => some bounds
  | .letStmt _ body _ _ _ | .allocate _ _ _ _ body | .makeBuffer _ _ _ _ body
  | .cloneBuffer _ _ body | .cropBuffer _ _ _ body | .cropDim _ _ _ _ body
  | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body | .transpose _ _ _ body =>
    findFirstLoopBounds? body
  | .block stmts => findFirstLoopBoundsList? stmts
  | .async _ task body =>
    match findFirstLoopBounds? task with
    | some b => some b
    | none => findFirstLoopBounds? body
  | .nop | .callStmt .. | .copyStmt .. | .check _ => none

def findFirstLoopBoundsList? : List Stmt → Option IntervalExpr
  | [] => none
  | s :: rest =>
    match findFirstLoopBounds? s with
    | some b => some b
    | none => findFirstLoopBoundsList? rest
end

mutual
def hasOrigMinLetBeforeLoop : Stmt → Bool
  | .letStmt [(_, _)] (.loop ..) false false none => true
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body | .makeBuffer _ _ _ _ body
  | .cloneBuffer _ _ body | .cropBuffer _ _ _ body | .cropDim _ _ _ _ body
  | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body | .transpose _ _ _ body =>
    hasOrigMinLetBeforeLoop body
  | .block stmts => hasOrigMinLetBeforeLoopList stmts
  | .async _ task body => hasOrigMinLetBeforeLoop task || hasOrigMinLetBeforeLoop body
  | .nop | .callStmt .. | .copyStmt .. | .check _ => false

def hasOrigMinLetBeforeLoopList : List Stmt → Bool
  | [] => false
  | s :: rest => hasOrigMinLetBeforeLoop s || hasOrigMinLetBeforeLoopList rest
end

def exprIsSelect : Expr → Bool
  | .select .. => true
  | _ => false

def exprIsSubConst (k : Int) : Expr → Bool
  | .binOp .sub _ (.const n) => n == k
  | _ => false

def optExprIsConst (k : Int) : Option Expr → Bool
  | some (.const n) => n == k
  | _ => false

mutual
def hasSelectInCropBuffer (target : Var) : Stmt → Bool
  | .cropBuffer sym _ bounds body =>
    (sym == target && bounds.any (fun iv => (iv.min.map exprIsSelect).getD false)) ||
    hasSelectInCropBuffer target body
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body | .makeBuffer _ _ _ _ body
  | .cloneBuffer _ _ body | .cropDim _ _ _ _ body
  | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body | .transpose _ _ _ body =>
    hasSelectInCropBuffer target body
  | .block stmts => hasSelectInCropBufferList target stmts
  | .async _ task body => hasSelectInCropBuffer target task || hasSelectInCropBuffer target body
  | .nop | .callStmt .. | .copyStmt .. | .check _ => false

def hasSelectInCropBufferList (target : Var) : List Stmt → Bool
  | [] => false
  | s :: rest => hasSelectInCropBuffer target s || hasSelectInCropBufferList target rest
end

/-! ### 10. Stage 3a: Stencil Sliding-Window + `foldFactor = 3` + Warmup Shift -/

def runStencilSlideFoldBuildTest : Bool :=
  match buildPipeline StencilFold.stencilSpec with
  | .error _ => false
  | .ok pipe =>
    let foldOk :=
      match findAllocateDims? StencilFold.vIntm pipe.body with
      | some [d0, d1] => d0.foldFactor.isNone && optExprIsConst 3 d1.foldFactor
      | _ => false
    let warmupOk :=
      match findFirstLoopBounds? pipe.body with
      | some lb => (lb.min.map (exprIsSubConst 2)).getD false
      | none => false
    let (_, inBuf, h1) := Heap.empty.allocInit
      [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 5, 12, DimVal.unfolded⟩] 2
      (fun c => some (c.getD 0 0 * 5 + c.getD 1 0 * 3 + 7))
    let (_, outBuf, h2) := h1.alloc
      [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 4, 8, DimVal.unfolded⟩] 2
    foldOk && warmupOk &&
      checkCompiledMatchesFunctional StencilFold.stencilOpEnv StencilFold.stencilRtEnv
        StencilFold.stencilSpec [] [inBuf] [outBuf] h2 1000

/-! ### 11. Stage 3a: Disjoint-Tile Storage Folding (`store(tmp, root)`) -/

def runDisjointTileFoldBuildTest : Bool :=
  let base := Elementwise.elementwiseSpec 3
  let spec : PipelineSpec := { base with loops := base.loops.store Elementwise.vTmp LoopNest.root }
  match buildPipeline spec with
  | .error _ => false
  | .ok pipe =>
    let foldOk :=
      match findAllocateDims? Elementwise.vTmp pipe.body with
      | some [d0] => optExprIsConst 3 d0.foldFactor
      | _ => false
    let dim12 : DimVal := ⟨0, 11, 4, DimVal.unfolded⟩
    let (_, inBuf, h1) := Heap.empty.allocInit [dim12] 4 (fun c => some (c.getD 0 0 * 3 + 1))
    let (_, outBuf, h2) := h1.alloc [dim12] 4
    foldOk &&
      checkCompiledMatchesFunctional Elementwise.testOpEnv Elementwise.testRtEnv
        spec [] [inBuf] [outBuf] h2

/-! ### 12. Stage 3a: Multi-Output & Coupled-Dim Sliding Guards -/

def opSplit2D : OpId := ⟨40⟩
def opCombine2D : OpId := ⟨41⟩
def opCoupled3Row : OpId := ⟨42⟩

def split2DSpec : OpSpec :=
  fun _ inBufs j c =>
    match inBufs with
    | [src] =>
      (src.data [c.getD 0 0, c.getD 1 0]).map fun v =>
        if j == 0 then v + 1 else v * 2
    | _ => none

def split2DCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst0, dst1] =>
      let step0 : Except Int Heap :=
        if dst0.isEmpty || dst0.isNull then .ok h
        else
          (Box.allCoords dst0.domain).foldlM (fun curH c =>
            match h.readBuf src [c.getD 0 0, c.getD 1 0] with
            | some v =>
              match curH.writeBuf dst0 c (v + 1) with
              | some h' => .ok h'
              | none => .error 1
            | none => .error 1) h
      match step0 with
      | .error e => .error e
      | .ok h1 =>
        if dst1.isEmpty || dst1.isNull then .ok h1
        else
          (Box.allCoords dst1.domain).foldlM (fun curH c =>
            match h1.readBuf src [c.getD 0 0, c.getD 1 0] with
            | some v =>
              match curH.writeBuf dst1 c (v * 2) with
              | some h' => .ok h'
              | none => .error 1
            | none => .error 1) h1
    | _, _ => .error 1

def combine2DSpec : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [a, b] =>
      match StencilFold.sum3x3Spec2D [] [a] 0 c, b.data [c.getD 0 0, c.getD 1 0] with
      | some sa, some vb => some (sa + vb)
      | _, _ => none
    | _ => none

def combine2DCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [a, b], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        let offsets : List (Int × Int) :=
          [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let x := c.getD 0 0
          let y := c.getD 1 0
          match offsets.foldlM (fun (acc : Val) (dx, dy) =>
            (h.readBuf a [x + dx, y + dy]).map (acc + ·)) (0 : Val),
            h.readBuf b [x, y] with
          | some sa, some vb =>
            match curH.writeBuf dst c (sa + vb) with
            | some h' => .ok h'
            | none => .error 1
          | _, _ => .error 1) h
    | _, _ => .error 1

def coupled3RowSpec : OpSpec :=
  fun _ inBufs _ c =>
    match inBufs with
    | [src] =>
      let x := c.getD 0 0
      let y := c.getD 1 0
      match src.data [x + y, y - 1], src.data [x + y, y], src.data [x + y, y + 1] with
      | some v0, some v1, some v2 => some (v0 + v1 + v2)
      | _, _, _ => none
    | _ => none

def coupled3RowCb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      if dst.isEmpty || dst.isNull then .ok h
      else
        (Box.allCoords dst.domain).foldlM (fun curH c =>
          let x := c.getD 0 0
          let y := c.getD 1 0
          match h.readBuf src [x + y, y - 1], h.readBuf src [x + y, y], h.readBuf src [x + y, y + 1] with
          | some v0, some v1, some v2 =>
            match curH.writeBuf dst c (v0 + v1 + v2) with
            | some h' => .ok h'
            | none => .error 1
          | _, _, _ => .error 1) h
    | _, _ => .error 1

def runCoupledDimGuardBuildTest : Bool :=
  let vIn  : Var := ⟨0⟩
  let vA   : Var := ⟨1⟩
  let vB   : Var := ⟨2⟩
  let vOut : Var := ⟨3⟩
  let vX   : Var := ⟨4⟩
  let vY   : Var := ⟨5⟩
  -- 12a. Multi-output producer: sibling output `vB` also depends on loop var, so `vA` must NOT slide.
  let (ly1, nest1a) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] (.const 1) Stmt.loopSerial
  let nest1 := ((nest1a.place vA ly1).store vA LoopNest.root).store vB LoopNest.root
  let multiOutSpec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [ BufferExpr.make vIn 2 (.const 2), BufferExpr.make vA 2 (.const 2),
                   BufferExpr.make vB 2 (.const 2), BufferExpr.make vOut 2 (.const 2) ]
      funcs := [
        { id := ⟨0⟩, kind := .call opSplit2D [] { name := "split2d" }
          inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
          outputs := [{ buffer := vA, dims := [vX, vY] }, { buffer := vB, dims := [vX, vY] }] },
        { id := ⟨1⟩, kind := .call opCombine2D [] { name := "combine2d" }
          inputs := [
            { buffer := vA, bounds := [ IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1)),
                                        IntervalExpr.bounds (.sub (.var vY) (.const 1)) (.add (.var vY) (.const 1)) ] },
            { buffer := vB, bounds := [ IntervalExpr.point (.var vX), IntervalExpr.point (.var vY) ] } ]
          outputs := [{ buffer := vOut, dims := [vX, vY] }] } ]
      loops := nest1 }
  let opEnv1 : OpEnv :=
    { ops := fun id =>
        if id == opSplit2D then some split2DSpec
        else if id == opCombine2D then some combine2DSpec
        else none }
  let rtEnv1 : RuntimeOpEnv :=
    { ops := fun id =>
        if id == opSplit2D then some split2DCb
        else if id == opCombine2D then some combine2DCb
        else none }
  let ok1 :=
    match buildPipeline multiOutSpec with
    | .error _ => false
    | .ok pipe =>
      let noSlide :=
        !(hasOrigMinLetBeforeLoop pipe.body) &&
        match findFirstLoopBounds? pipe.body with
        | some lb => !(lb.min.map (exprIsSubConst 2)).getD false
        | none => false
      let (_, inBuf, h1) := Heap.empty.allocInit
        [⟨-1, 3, 2, DimVal.unfolded⟩, ⟨-1, 4, 10, DimVal.unfolded⟩] 2
        (fun c => some (c.getD 0 0 * 3 + c.getD 1 0 + 4))
      let (_, outBuf, h2) := h1.alloc
        [⟨0, 2, 2, DimVal.unfolded⟩, ⟨0, 3, 6, DimVal.unfolded⟩] 2
      noSlide && checkCompiledMatchesFunctional opEnv1 rtEnv1 multiOutSpec [] [inBuf] [outBuf] h2 1000
  -- 12b. Coupled-dim consumer: dim 0 (`x + y`) also mentions `vY`, so `vA` must NOT slide on dim 1.
  let (ly2, nest2a) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] (.const 1) Stmt.loopSerial
  let nest2 := (nest2a.place vA ly2).store vA LoopNest.root
  let coupledSpec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [ BufferExpr.make vIn 2 (.const 2), BufferExpr.make vA 2 (.const 2),
                   BufferExpr.make vOut 2 (.const 2) ]
      funcs := [
        { id := ⟨0⟩, kind := .call StencilFold.opAdd1 [] { name := "add1" }
          inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
          outputs := [{ buffer := vA, dims := [vX, vY] }] },
        { id := ⟨1⟩, kind := .call opCoupled3Row [] { name := "coupled3row" }
          inputs := [{ buffer := vA
                       bounds := [ IntervalExpr.point (.add (.var vX) (.var vY)),
                                   IntervalExpr.bounds (.sub (.var vY) (.const 1)) (.add (.var vY) (.const 1)) ] }]
          outputs := [{ buffer := vOut, dims := [vX, vY] }] } ]
      loops := nest2 }
  let opEnv2 : OpEnv :=
    { ops := fun id =>
        if id == StencilFold.opAdd1 then some StencilFold.add1Spec2D
        else if id == opCoupled3Row then some coupled3RowSpec
        else none }
  let rtEnv2 : RuntimeOpEnv :=
    { ops := fun id =>
        if id == StencilFold.opAdd1 then some StencilFold.add1Cb2D
        else if id == opCoupled3Row then some coupled3RowCb
        else none }
  let ok2 :=
    match buildPipeline coupledSpec with
    | .error _ => false
    | .ok pipe =>
      let noSlide :=
        !(hasOrigMinLetBeforeLoop pipe.body) &&
        match findFirstLoopBounds? pipe.body with
        | some lb => !(lb.min.map (exprIsSubConst 2)).getD false
        | none => false
      let (_, inBuf, h1) := Heap.empty.allocInit
        [⟨0, 6, 2, DimVal.unfolded⟩, ⟨-1, 4, 14, DimVal.unfolded⟩] 2
        (fun c => some (c.getD 0 0 * 2 + c.getD 1 0 * 5 + 1))
      let (_, outBuf, h2) := h1.alloc
        [⟨0, 2, 2, DimVal.unfolded⟩, ⟨0, 3, 6, DimVal.unfolded⟩] 2
      noSlide && checkCompiledMatchesFunctional opEnv2 rtEnv2 coupledSpec [] [inBuf] [outBuf] h2 1000
  ok1 && ok2

/-! ### 13. Stage 3a: Zero `elemSize` Buffer Not Folded -/

def runZeroElemSizeNoFoldBuildTest : Bool :=
  let base := StencilFold.stencilSpec
  let bufs := base.buffers.map fun b =>
    if b.sym == StencilFold.vIntm then { b with elemSize := .const 0 } else b
  let spec : PipelineSpec := { base with buffers := bufs }
  match buildPipeline spec with
  | .error _ => false
  | .ok pipe =>
    let notFolded :=
      match findAllocateDims? StencilFold.vIntm pipe.body with
      | some [d0, d1] => d0.foldFactor.isNone && d1.foldFactor.isNone
      | _ => false
    let (_, inBuf, h1) := Heap.empty.allocInit
      [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 4, 12, DimVal.unfolded⟩] 2
      (fun c => some (c.getD 0 0 + 7 * c.getD 1 0 + 3))
    let (_, outBuf, h2) := h1.alloc
      [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 3, 8, DimVal.unfolded⟩] 2
    notFolded &&
      checkCompiledMatchesFunctional StencilFold.stencilOpEnv StencilFold.stencilRtEnv
        spec [] [inBuf] [outBuf] h2 1000

/-! ### 14. Stage 3a: Symbolic-Step Sliding (`origMinVar` `letStmt` + `select` Fallback) -/

def runSymbolicStepSlideBuildTest : Bool :=
  let vStep : Var := ⟨6⟩
  let base := StencilFold.stencilSpec
  let (ly, nest0) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨StencilFold.vOut, StencilFold.vY⟩]
    (.var vStep) Stmt.loopSerial
  let nest := (nest0.place StencilFold.vIntm ly).store StencilFold.vIntm LoopNest.root
  let spec : PipelineSpec := { base with args := [vStep], loops := nest }
  match buildPipeline spec with
  | .error _ => false
  | .ok pipe =>
    let astOk :=
      hasOrigMinLetBeforeLoop pipe.body &&
      hasSelectInCropBuffer StencilFold.vIntm pipe.body
    let (_, inBuf, h1) := Heap.empty.allocInit
      [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 6, 12, DimVal.unfolded⟩] 2
      (fun c => some (c.getD 0 0 * 3 + c.getD 1 0 * 11 + 2))
    let (_, outBuf, h2) := h1.alloc
      [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 5, 8, DimVal.unfolded⟩] 2
    let execOk := ([1, 2, 3] : List Int).all fun stp =>
      checkCompiledMatchesFunctional StencilFold.stencilOpEnv StencilFold.stencilRtEnv
        spec [stp] [inBuf] [outBuf] h2 1500
    astOk && execOk

/-! ### 15. Stage 3a: Explicit User `foldFactor` Validation (Accept Widening / Reject Too Small) -/

def runUserFoldFactorBuildTest : Bool :=
  let base := StencilFold.stencilSpec
  let withUserFold (k : Int) : PipelineSpec :=
    let bufs := base.buffers.map fun b =>
      if b.sym == StencilFold.vIntm then
        { b with dims := (b.dims.zipIdx).map fun (de, d) =>
            if d == 1 then { de with foldFactor := some (.const k) } else de }
      else b
    { base with buffers := bufs }
  let okAccept :=
    let spec4 := withUserFold 4
    match buildPipeline spec4 with
    | .error _ => false
    | .ok pipe =>
      let fold4Ok :=
        match findAllocateDims? StencilFold.vIntm pipe.body with
        | some [d0, d1] => d0.foldFactor.isNone && optExprIsConst 4 d1.foldFactor
        | _ => false
      let (_, inBuf, h1) := Heap.empty.allocInit
        [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 5, 12, DimVal.unfolded⟩] 2
        (fun c => some (c.getD 0 0 * 5 + c.getD 1 0 * 2 + 1))
      let (_, outBuf, h2) := h1.alloc
        [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 4, 8, DimVal.unfolded⟩] 2
      fold4Ok &&
        checkCompiledMatchesFunctional StencilFold.stencilOpEnv StencilFold.stencilRtEnv
          spec4 [] [inBuf] [outBuf] h2 1000
  let okReject :=
    match buildPipeline (withUserFold 2) with
    | .error (.unsupportedFeature _) => true
    | _ => false
  okAccept && okReject

end Slinky.Examples.BuildPipelineTests
