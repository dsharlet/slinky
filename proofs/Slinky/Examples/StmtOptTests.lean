/-
End-to-end executable & type-level test suite for Layer 6:
1. Relational `undef` constructors (`mkBinOpU`, `mkSelectU`, `mkAndThenU`, `mkOrElseU`) and
   algebraic expression simplifier (`simplifyExpr`).
2. Statement simplifier (`simplifyStmt`: constant checks, empty loops, block flattening, empty lets).
3. `deshadow` & `liftConstants` (binder uniqueness + root constant hoisting).
4. `fuseSiblings` (adjacent identical buffer views fused with variable substitution).
5. `removePureDims` (unit output dim slicing at `callStmt` respecting `minRank` and input/output aliasing).
6. `insertEarlyFree` (eager `free(sym)` insertion immediately after last use before trailing work).
7. `removeChecks` & `buildPipelineNoChecks` (pure check stripping, semaphore/early-free preservation,
   and bit-for-bit functional agreement on compiled pipelines).
8. Compile-time witnesses verifying all top-level soundness, completeness, and concurrent soundness
   theorems against Layer 1 contracts.
-/

module

public import Slinky.Builder.Concurrency
public import Slinky.Examples.BuildPipelineTests

@[expose] public section

namespace Slinky.Examples.StmtOptTests

open Slinky.Builder

/-! ### 0. Compile-Time Contract Witnesses -/

theorem buildPipeline_sound_witness : Slinky.BuildPipelineSound Slinky.Builder.buildPipeline :=
  Slinky.Builder.buildPipeline_sound

theorem buildPipeline_complete_witness : Slinky.BuildPipelineComplete Slinky.Builder.buildPipeline :=
  Slinky.Builder.buildPipeline_complete

theorem buildPipeline_concSound_witness : Slinky.BuildPipelineConcSound Slinky.Builder.buildPipeline :=
  Slinky.Builder.buildPipeline_concSound

theorem buildPipelineNoChecks_complete_witness :
    Slinky.BuildPipelineComplete Slinky.Builder.buildPipelineNoChecks :=
  Slinky.Builder.buildPipelineNoChecks_complete

/-! ### 1. `undef` Constructors & Algebraic `simplifyExpr` -/

def evalEqOn (env : Env) (e₁ e₂ : Expr) : Bool :=
  let st := RuntimeState.ofHeap Heap.empty
  match evalExpr PureExprEnv.empty (fun _ => true) env st e₁,
        evalExpr PureExprEnv.empty (fun _ => true) env st e₂ with
  | .ok (v₁, _), .ok (v₂, _) => v₁ == v₂
  | _, _ => false

def runUndefAndSimplifyExprTest : Bool :=
  let vx : Var := ⟨0⟩
  let vy : Var := ⟨1⟩
  let vc : Var := ⟨2⟩
  let te : TypeEnv := { intVars := [vx, vy, vc] }
  let env : Env := ((Env.empty.set vx (.int 7)).set vy (.int (-3))).set vc (.int 1)
  -- Undef constructor folding & propagation
  let undefOk :=
    optExprEq (mkBinOpU .mul (some (.const 0)) none) (some (.const 0)) &&
    optExprEq (mkBinOpU .add (some (.const 3)) none) none &&
    optExprEq (mkSelectU (some (.const 1)) (some (.var vx)) none) (some (.var vx)) &&
    optExprEq (mkSelectU (some (.const 0)) none (some (.var vy))) (some (.var vy)) &&
    optExprEq (mkAndThenU (some (.const 0)) none) (some (.const 0)) &&
    optExprEq (mkOrElseU (some (.const 1)) none) (some (.const 1))
  -- Algebraic simplification rewrites + semantic agreement
  let cases : List (Expr × Expr) := [
    (.binOp .add (.var vx) (.const 0), .var vx),
    (.binOp .sub (.var vx) (.var vx), .const 0),
    (.binOp .mul (.var vx) (.const 1), .var vx),
    (.binOp .mul (.var vx) (.const 0), .const 0),
    (.binOp .min (.var vx) (.var vx), .var vx),
    (.binOp .max (.var vx) (.var vx), .var vx),
    (.select (.var vc) (.var vx) (.var vx), .var vx),
    (.binOp .mul (.binOp .add (.const 3) (.const 4)) (.const 2), .const 14),
    (.binOp .div (.const 17) (.const 5), .const 3),
    (.binOp .mod (.const 17) (.const 5), .const 2),
    (.intrinsic .abs [some (.const (-9))], .const 9),
    (.not (.const 0), .const 1)
  ]
  let simpOk := cases.all fun (lhs, expected) =>
    let res := simplifyExpr te lhs
    exprEq res expected && evalEqOn env lhs res
  undefOk && simpOk

/-! ### 2. Statement Simplifier (`simplifyStmt`) -/

def runSimplifyStmtTest : Bool :=
  let vLoop : Var := ⟨0⟩
  let vX : Var := ⟨1⟩
  let te : TypeEnv := { intVars := [vX] }
  let emptyLoop := Stmt.loop vLoop (.const 1)
    { min := some (.const 5), max := some (.const 2) } (some (.const 1))
    (.check (.const 0))
  let trueCheck := Stmt.check (.binOp .eq (.const 3) (.const 3))
  let falseCheck := Stmt.check (.const 0)
  let nested := Stmt.block [
    .nop,
    trueCheck,
    emptyLoop,
    .letStmt [] (.block [.nop, .check (.binOp .lt (.const 0) (.var vX))]) false false none
  ]
  let simpNested := simplifyStmt te nested
  let simpFalse := simplifyStmt te falseCheck
  let nestedOk :=
    match simpNested with
    | .check (.binOp .lt (.const 0) (.var v)) => v == vX
    | _ => false
  let falsePreserved :=
    match simpFalse with
    | .check (.const 0) => true
    | _ => false
  nestedOk && falsePreserved

/-! ### 3. `deshadow` & `liftConstants` -/

def hasDuplicates : List Var → Bool
  | [] => false
  | x :: xs => xs.contains x || hasDuplicates xs

def runDeshadowAndLiftConstantsTest : Bool :=
  let vExt : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let cb : ConstBuffer := { elemSize := 4, dims := [⟨0, 0, 4, DimVal.unfolded⟩], entries := [([0], 99)] }
  -- Shadowed binder `vTmp` used twice in nested `letStmt`s, plus nested constant `letStmt`
  let orig : Stmt :=
    .letStmt [(vTmp, .binOp .add (.var vExt) (.const 1))]
      (.letStmt [(vTmp, .binOp .add (.var vTmp) (.const 2))]
        (.letStmt [(⟨2⟩, .constBuf cb)]
          (.check (.binOp .eq (.var vTmp) (.const 13)))
          false true none)
        false false none)
      false false none
  let ds := deshadow orig [vExt]
  let bindersUnique := !(hasDuplicates (stmtBinders ds))
  let lifted := liftConstants ds
  let liftedAtRoot :=
    match lifted with
    | .letStmt [(_, .constBuf _)] _ false true none => true
    | _ => false
  let env0 := Env.empty.set vExt (.int 10)
  let st0 := RuntimeState.ofHeap Heap.empty
  let execOk :=
    match execStmt RuntimeOpEnv.empty 100 env0 st0 orig,
          execStmt RuntimeOpEnv.empty 100 env0 st0 lifted with
    | .ok (.ok _), .ok (.ok _) => true
    | _, _ => false
  bindersUnique && liftedAtRoot && execOk

/-! ### 4. `fuseSiblings` -/

def runFuseSiblingsTest : Bool :=
  let vSrc : Var := ⟨0⟩
  let vA : Var := ⟨1⟩
  let vB : Var := ⟨2⟩
  let op1 : OpId := ⟨10⟩
  let op2 : OpId := ⟨11⟩
  let bounds : IntervalExpr := { min := some (.const 0), max := some (.const 3) }
  let body1 := Stmt.callStmt op1 [] [vA] [] { name := "op1" }
  let body2 := Stmt.callStmt op2 [] [vB] [] { name := "op2" }
  let orig := Stmt.block [
    .cropDim vA vSrc 0 bounds body1,
    .cropDim vB vSrc 0 bounds body2
  ]
  let fused := fuseSiblings orig
  match fused with
  | .block [.cropDim sym src 0 _ (.block [.callStmt o1 [] [out1] [] _, .callStmt o2 [] [out2] [] _])] =>
    sym == vA && src == vSrc && o1 == op1 && o2 == op2 && out1 == vA && out2 == vA
  | _ => false

/-! ### 5. `removePureDims` -/

def countSliceDims : Stmt → Nat
  | .sliceDim _ _ _ _ body => 1 + countSliceDims body
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .transpose _ _ _ body =>
    countSliceDims body
  | .block ss => ss.foldl (fun acc s => acc + countSliceDims s) 0
  | .async _ t b => countSliceDims t + countSliceDims b
  | .nop | .callStmt .. | .copyStmt .. | .check _ => 0

def runRemovePureDimsTest : Bool :=
  let vOut : Var := ⟨0⟩
  let vView : Var := ⟨1⟩
  let opWrite : OpId := ⟨20⟩
  -- Crop dim 1 of `vOut` to a unit point [2, 2], then call with `minRank := some 1`
  let orig : Stmt :=
    .cropDim vView vOut 1 { min := some (.const 2), max := some (.const 2) }
      (.callStmt opWrite [] [vView] [] { minRank := some 1, name := "write1d" })
  let opt := removePureDims [vOut] orig
  -- Also verify minRank := some 2 prevents slicing dim 1
  let origNoSlice : Stmt :=
    .cropDim vView vOut 1 { min := some (.const 2), max := some (.const 2) }
      (.callStmt opWrite [] [vView] [] { minRank := some 2, name := "write2d" })
  let optNoSlice := removePureDims [vOut] origNoSlice
  let writeCb : RuntimeCallback := fun _ outs _ h =>
    match outs with
    | [dst] =>
      (Box.allCoords dst.domain).foldlM (fun curH c =>
        match curH.writeBuf dst c 77 with
        | some h' => .ok h'
        | none => .error 1) h
    | _ => .error 1
  let rtEnv : RuntimeOpEnv := { ops := fun id => if id == opWrite then some writeCb else none }
  let (_, outBuf, h1) := Heap.empty.alloc [⟨0, 3, 4, DimVal.unfolded⟩, ⟨0, 3, 16, DimVal.unfolded⟩] 4
  let env0 := Env.empty.set vOut (.buf outBuf)
  let st0 := RuntimeState.ofHeap h1
  let execMatch :=
    match execStmt rtEnv 100 env0 st0 orig, execStmt rtEnv 100 env0 st0 opt with
    | .ok (.ok stA), .ok (.ok stB) =>
      (Box.allCoords outBuf.domain).all fun c =>
        stA.heap.readBuf outBuf c == stB.heap.readBuf outBuf c &&
        if c.getD 1 0 == 2 then stB.heap.readBuf outBuf c == some 77 else true
    | _, _ => false
  countSliceDims opt == 1 && countSliceDims optNoSlice == 0 && execMatch

/-! ### 6. `insertEarlyFree` -/

def hasFreeCheckFor (target : Var) : Stmt → Bool
  | .check (.intrinsic .free [some (.var v)]) => v == target
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body
  | .transpose _ _ _ body => hasFreeCheckFor target body
  | .block ss => ss.any (hasFreeCheckFor target)
  | .async _ t b => hasFreeCheckFor target t || hasFreeCheckFor target b
  | .nop | .callStmt .. | .copyStmt .. | .check _ => false

def runInsertEarlyFreeTest : Bool :=
  let vBuf : Var := ⟨0⟩
  let vOut : Var := ⟨1⟩
  let opUse : OpId := ⟨30⟩
  let opTrail : OpId := ⟨31⟩
  let dims : List DimExpr := [{ bounds := { min := some (.const 0), max := some (.const 3) } }]
  let orig : Stmt :=
    .allocate vBuf .heap (.const 4) dims
      (.block [
        .callStmt opUse [vBuf] [vOut] [] { name := "use_buf" },
        .callStmt opTrail [] [vOut] [] { name := "trailing_work" }
      ])
  let opt := insertEarlyFree orig
  -- Verify `free(vBuf)` is inserted between `opUse` and `opTrail`
  let structureOk :=
    match opt with
    | .allocate v .heap _ _ (.block [
        .block [
          .callStmt o1 _ _ _ _,
          .check (.intrinsic .free [some (.var vf)])],
        .callStmt o2 _ _ _ _]) =>
      v == vBuf && o1 == opUse && vf == vBuf && o2 == opTrail
    | _ => false
  -- Verify execution succeeds and `vBuf` is actually freed before `opTrail` runs
  let useCb : RuntimeCallback := fun _ _ _ h => .ok h
  let trailCb : RuntimeCallback := fun _ _ _ h =>
    -- Allocation 0 is `vOut`, allocation 1 is `vBuf` (must already be freed!)
    if !h.isLive ⟨1⟩ then .ok h else .error 99
  let rtEnv : RuntimeOpEnv :=
    { ops := fun id => if id == opUse then some useCb else if id == opTrail then some trailCb else none }
  let (_, outBuf, h1) := Heap.empty.alloc [⟨0, 3, 4, DimVal.unfolded⟩] 4
  let env0 := Env.empty.set vOut (.buf outBuf)
  let execOk :=
    match execStmt rtEnv 100 env0 (RuntimeState.ofHeap h1) opt with
    | .ok (.ok _) => true
    | _ => false
  structureOk && execOk

/-! ### 7. `removeChecks` & `buildPipelineNoChecks` -/

def countPureChecks : Stmt → Nat
  | .check e => if isPureExpr e then 1 else 0
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body
  | .transpose _ _ _ body => countPureChecks body
  | .block ss => ss.foldl (fun acc s => acc + countPureChecks s) 0
  | .async _ t b => countPureChecks t + countPureChecks b
  | .nop | .callStmt .. | .copyStmt .. => 0

def checkNoChecksMatchesFunctional (opEnv : OpEnv) (rtEnv : RuntimeOpEnv)
    (spec : PipelineSpec) (argVals : List Int)
    (inBufs outBufs : List BufferVal) (h₀ : Heap) (fuel : Nat := 1000) : Bool :=
  match buildPipelineNoChecks spec with
  | .error _ => false
  | .ok pipe =>
    countPureChecks pipe.body == 0 &&
    match evalFuncGraphOrdered opEnv spec argVals inBufs (inBufs.map (readMathBuf h₀)) outBufs,
          execPipeline rtEnv fuel pipe argVals inBufs outBufs (RuntimeState.ofHeap h₀) with
    | .ok expectedOuts, .ok (.ok stFinal) =>
      expectedOuts.length == outBufs.length &&
      (outBufs.zip expectedOuts).all fun (ob, expMB) =>
        (Box.allCoords ob.domain).all fun c =>
          let got := stFinal.heap.readBuf ob c
          got.isSome && got == expMB.data c
    | _, _ => false

def runRemoveChecksAndNoChecksTest : Bool :=
  let vX : Var := ⟨0⟩
  let vSem : Var := ⟨1⟩
  let vBuf : Var := ⟨2⟩
  -- Unit check: strips pure checks, preserves semaphore & early-free checks
  let mixed : Stmt := .block [
    .check (.binOp .lt (.const 0) (.var vX)),
    .check (.intrinsic .semaphoreInit [some (.var vSem), some (.const 0)]),
    .check (.intrinsic .free [some (.var vBuf)])
  ]
  let stripped := removeChecks mixed
  let unitOk :=
    countPureChecks stripped == 0 &&
    hasFreeCheckFor vBuf stripped &&
    match stripped with
    | .block [.nop, .check (.intrinsic .semaphoreInit _), .check (.intrinsic .free _)] => true
    | _ => false
  -- End-to-end `buildPipelineNoChecks` on Elementwise and StencilFold
  let dim10 : DimVal := ⟨0, 9, 4, DimVal.unfolded⟩
  let (_, inE, hE1) := Heap.empty.allocInit [dim10] 4 (fun c => some (c.getD 0 0 + 10))
  let (_, outE, hE2) := hE1.alloc [dim10] 4
  let elemOk := checkNoChecksMatchesFunctional Elementwise.testOpEnv Elementwise.testRtEnv
    (Elementwise.elementwiseSpec 3) [] [inE] [outE] hE2
  let (_, inS, hS1) := Heap.empty.allocInit
    [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 4, 12, DimVal.unfolded⟩] 2
    (fun c => some (c.getD 0 0 + 10 * c.getD 1 0 + 5))
  let (_, outS, hS2) := hS1.alloc
    [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 3, 8, DimVal.unfolded⟩] 2
  let stencilOk := checkNoChecksMatchesFunctional StencilFold.stencilOpEnv StencilFold.stencilRtEnv
    StencilFold.stencilSpec [] [inS] [outS] hS2
  unitOk && elemOk && stencilOk

end Slinky.Examples.StmtOptTests
