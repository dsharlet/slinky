/-
Stage 4 of verified DAG-based `build_pipeline`: direct imperative `Stmt` emission
(`buildPipeline : PipelineSpec → Except BuildError Pipeline`) and exact evaluation
characterizations of emitted runtime checks and block wrappers.

Mirrors `emit_copy_edge`, `emit_func`, `emit_buffer_decl`, `emit_loop_crops`, `make_loop`,
`add_input_checks`, `define_constants`, `check_buffer`, `check_buffer_constraints`, and
`build_pipeline_impl` in `slinky/builder/pipeline.cc`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Expr
public import Slinky.Output.IR
public import Slinky.Output.Semantics
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Sanitize
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze
public import Slinky.Builder.SlideFold

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 4: Direct `Stmt` Emission -/

/-- Return the symbol a consumer should read when accessing buffer `sym`:
    if `sym` is cropped strictly below its `storeAt`, consumers read its uncropped clone. -/
def inputSymForUse (ap : AnalyzedPipeline) (sym : Var) : Var :=
  match ap.findNode? sym with
  | some n => if n.needsUncropped then n.uncroppedSym.getD sym else sym
  | none => sym

/-- Emit a single copy edge (`cropBuffer` inputCrop → `cropBuffer` outputCrop →
    `sliceBuffer` outputSlice → `copyStmt`) using fresh view symbols strictly above `fp.nextVarId`. -/
def emitCopyEdge (fp : FoldedPipeline) (copyOp : Option CopyOpId)
    (o : FuncOutput) (sinp : SanitizedFuncInput) (padSym? : Option Var) : Stmt :=
  let ap := fp.base
  let src0 := inputSymForUse ap sinp.orig.buffer
  let dst0 := o.buffer
  let pad? := padSym?.map (inputSymForUse ap)
  let srcView : Var := ⟨fp.nextVarId⟩
  let dstCropView : Var := ⟨fp.nextVarId + 1⟩
  let dstSliceView : Var := ⟨fp.nextVarId + 2⟩
  let dstRank := (ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
  let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  let hasOutSlice := sinp.outputSlice.any Option.isSome
  let srcFinal := if hasInCrop then srcView else src0
  let dstAfterCrop := if hasOutCrop then dstCropView else dst0
  let dstFinal := if hasOutSlice then dstSliceView else dstAfterCrop
  let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
  let s0 : Stmt := .copyStmt copyOp srcFinal srcX dstFinal o.dims pad?
  let s1 : Stmt :=
    if hasOutSlice then .sliceBuffer dstSliceView dstAfterCrop sinp.outputSlice s0
    else s0
  let s2 : Stmt :=
    if hasOutCrop then .cropBuffer dstCropView dst0 sinp.outputCrop s1
    else s1
  if hasInCrop then .cropBuffer srcView src0 sinp.inputCrop s2
  else s2

/-- Emit a single `SanitizedFunc` (`callStmt` with hoisted scalar refs, or `copyStmt` / block). -/
def emitFunc (fp : FoldedPipeline) (sf : SanitizedFunc) : Stmt :=
  match sf.orig.kind with
  | .call opId _ attrs =>
    let inSyms := sf.inputs.map (fun sinp => inputSymForUse fp.base sinp.orig.buffer)
    let outSyms := sf.orig.outputs.map (·.buffer)
    let scalarRefs := sf.scalarVars.map (fun (v, _) => Expr.var v)
    .callStmt opId inSyms outSyms scalarRefs attrs
  | .copy copyOp isPadded =>
    match sf.orig.outputs with
    | [o] =>
      if isPadded then
        match sf.inputs with
        | [srcInp, padInp] => emitCopyEdge fp copyOp o srcInp (some padInp.orig.buffer)
        | _ => .nop
      else
        Stmt.mkBlock (sf.inputs.map fun sinp => emitCopyEdge fp copyOp o sinp none)
    | _ => .nop

/-- Wrap `body` with `allocate` (emitting Stage 3a ring-buffer `foldFactor`s and raw allocation
    bounds) and optional `cloneBuffer` for `uncroppedSym` for an internal buffer `n` owned at
    its `storeAt` scope. -/
def emitBufferDecl (fp : FoldedPipeline) (n : BufferNode) (body : Stmt) : Stmt :=
  let withClone :=
    match n.uncroppedSym with
    | some u => .cloneBuffer u n.sym body
    | none => body
  let allocBox := (fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds
  let allocDims : List DimExpr :=
    (allocBox.zipIdx).map fun (iv, d) =>
      { bounds := iv
        stride := none
        foldFactor := (fp.dimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) }
  .allocate n.sym n.expr.storage n.elemSize allocDims withClone

/-- Internal buffers owned at scope `r` that need an `allocate` declaration. -/
def scopeOwnedNodes (ap : AnalyzedPipeline) (r : LoopRef) : List BufferNode :=
  ap.nodes.filter fun n =>
    !n.isInput && !n.isOutput && !n.isConstant &&
    (ap.spec.findProducer? n.sym).isSome &&
    n.storeAt == r

/-- Internal buffers produced at/inside non-root loop `r`, stored strictly outside `r`,
    and not already tiled by `loopCrops r`: cropped via `cropBuffer` to `scopeBoundsAt r`. -/
def loopCropNodes (ap : AnalyzedPipeline) (r : LoopRef) : List BufferNode :=
  let crops := ap.resolved.loopCrops r
  let par := ap.spec.loops.parentOf r
  ap.nodes.filter fun n =>
    !n.isInput && !n.isOutput && !n.isConstant &&
    !(crops.any fun p => p.1 == n.sym) &&
    ap.spec.loops.isAncestor n.storeAt par &&
    match ap.spec.findProducer? n.sym with
    | some f => ap.spec.loops.isAncestor r (ap.resolved.computeAt f.id)
    | none => false

/-- Wrap `body` in `cropBuffer` statements for all untiled internal buffers produced in `r`
    and stored strictly outside `r`, using Stage 3a slid production bounds `fp.curBoundsAt r`. -/
def emitLoopCrops (fp : FoldedPipeline) (r : LoopRef) (body : Stmt) : Stmt :=
  (loopCropNodes fp.base r).foldr (fun n acc =>
    match fp.curBoundsAt r n.sym with
    | some curBox => .cropBuffer n.sym n.sym curBox acc
    | none => acc) body

/-- Whether a `step` expression is statically a positive integer constant. -/
def isStaticPosConst : Expr → Bool
  | .const k => k > 0
  | _ => false

/-- Recursively emit scope `r` (`0` = root, `r ≥ 1` = loop node) with fuel `fuel`. -/
def makeLoop (fp : FoldedPipeline) : Nat → LoopRef → Stmt
  | 0, _ => .nop
  | fuel + 1, r =>
    let ap := fp.base
    let itemStmts := (ap.resolved.scopeItems r).map fun item =>
      match item with
      | .directFunc fid =>
        match ap.findSanFunc? fid with
        | some sf => emitFunc fp sf
        | none => .nop
      | .childLoop childRef =>
        makeLoop fp fuel childRef
    let body0 := Stmt.mkBlock itemStmts
    let body1 := (scopeOwnedNodes ap r).foldr (emitBufferDecl fp) body0
    if r == 0 then
      body1
    else
      match ap.findScope? r, fp.findScopeFold? r with
      | some sa, some sfi =>
        let tile : IntervalExpr :=
          ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
        let body2 := emitLoopCrops fp r body1
        let body3 := (ap.resolved.loopCrops r).foldr
          (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body2
        let loopStmt : Stmt :=
          .loop sa.loopVar sa.maxWorkers sfi.loopBounds (some sa.step) body3
        let withOrigMin : Stmt :=
          match sfi.origMinVar? with
          | some mv =>
            .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] loopStmt false false none
          | none => loopStmt
        if isStaticPosConst sa.step then
          withOrigMin
        else
          Stmt.mkBlock [.check (.lt (.const 0) sa.step), withOrigMin]
      | _, _ => body1

/-! ### Runtime Check Expressions -/

/-- Expression evaluating to `1` iff bounded interval `iv` is empty (`hi < lo`), `0` otherwise. -/
def intervalEmptyGuardExpr (iv : IntervalExpr) : Expr :=
  match iv.min, iv.max with
  | some lo, some hi => .lt hi lo
  | _, _ => .const 0

/-- Expression evaluating to `1` iff some bounded dimension of `box` is empty (`hi < lo`). -/
def boxIsEmptyExpr (box : BoxExpr) : Expr :=
  box.foldr (fun iv acc => .or (intervalEmptyGuardExpr iv) acc) (.const 0)

/-- Fold a list of boolean integer expressions with `.and` (empty list → `.const 1`). -/
def exprAll (es : List Expr) : Expr :=
  es.foldr Expr.and (.const 1)

/-- Fold a list of boolean integer expressions with `.or` (empty list → `.const 0`). -/
def exprAny (es : List Expr) : Expr :=
  es.foldr Expr.or (.const 0)

/-- Point `x` lies in at least one closed interval `[a, b] ∈ ivs`. -/
def pointCoveredByIntervalsExpr (x : Expr) (ivs : List (Expr × Expr)) : Expr :=
  exprAny (ivs.map fun (a, b) => .and (.le a x) (.le x b))

/-- Exact (sound AND complete) integer interval-cover predicate on `ℤ`:
    evaluates to `1` iff `∀ x ∈ [L, R], ∃ (a, b) ∈ ivs, a ≤ x ∧ x ≤ b`. -/
def finiteIntervalCoverCheck (L R : Expr) (ivs : List (Expr × Expr)) : Expr :=
  let coverL := pointCoveredByIntervalsExpr L ivs
  let coverSuccs := exprAll (ivs.map fun (_, b) =>
    .or (.le R b) (.or (.lt b L) (pointCoveredByIntervalsExpr (.add b (.const 1)) ivs)))
  .or (.lt R L) (.and coverL coverSuccs)

/-- Per-dimension coverage expression checking that external buffer `v` covers `box`. -/
def boxCoveredByExtBufExpr (v : Var) (box : BoxExpr) : Expr :=
  exprAll ((box.zipIdx).map fun (iv, d) =>
    let bcast := Expr.eq (.bufStride v d) (.const 0)
    let loOk := match iv.min with | some lo => Expr.le (.bufMin v d) lo | none => .const 1
    let hiOk := match iv.max with | some hi => Expr.le hi (.bufMax v d) | none => .const 1
    .or bcast (.and loOk hiOk))

/-- Per-dimension coverage expression checking that constant buffer `cb` covers `box`. -/
def boxCoveredByConstBufExpr (cb : ConstBuffer) (box : BoxExpr) : Expr :=
  exprAll ((box.zipIdx).map fun (iv, d) =>
    let dv := cb.dim d
    if dv.stride == 0 then .const 1
    else
      let loOk := match iv.min with | some lo => Expr.le (.const dv.min) lo | none => .const 0
      let hiOk := match iv.max with | some hi => Expr.le hi (.const dv.max) | none => .const 0
      .and loOk hiOk)

/-- Unconditional checks ensuring every external-output copy writes every output cell
    and every padded copy with external input source has a non-null source when needed.
    Always emitted (even when `spec.options.noChecks = true`) to guarantee soundness. -/
def emitExtCopyCoverChecks (ap : AnalyzedPipeline) (body : Stmt) : Stmt :=
  let checks : List Stmt := ap.sanFuncs.flatMap fun sf =>
    match sf.orig.kind, sf.orig.outputs with
    | .copy _ false, [o] =>
      if o.buffer ∈ ap.spec.outputs then
        let obRoot := (ap.scopeBoundsAt 0 o.buffer).getD []
        let coverChecks : List Stmt :=
          match sf.extCover? with
          | some .direct | none => []
          | some (.stackDim d sliceExprs) =>
            match obRoot[d]? with
            | some ⟨some L, some R⟩ =>
              let ivs := sliceExprs.map fun e => (e, e)
              [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ivs))]
            | _ => []
          | some (.concatDim d ranges) =>
            match obRoot[d]? with
            | some ⟨some L, some R⟩ =>
              [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ranges))]
            | _ => []
        let srcChecks : List Stmt := sf.inputs.flatMap fun sinp =>
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
          if sinp.orig.buffer ∈ ap.spec.inputs then
            let v := sinp.orig.buffer
            [.check (.or (boxIsEmptyExpr rawIn)
              (.and (.ne (.bufferAt v []) (.const 0)) (boxCoveredByExtBufExpr v rawIn)))]
          else
            match ap.spec.findBuffer? sinp.orig.buffer with
            | some b =>
              match b.constant with
              | some cb =>
                [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))]
              | none => []
            | none => []
        coverChecks ++ srcChecks
      else []
    | .copy _ true, [o] =>
      match sf.inputs with
      | [srcInp, _] =>
        if srcInp.orig.buffer ∈ ap.spec.inputs then
          let obRoot := (ap.scopeBoundsAt 0 o.buffer).getD []
          let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot]
          [.check (.or (boxIsEmptyExpr rawIn) (.ne (.bufferAt srcInp.orig.buffer []) (.const 0)))]
        else []
      | _ => []
    | .call _ _ _, _ =>
      match sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) with
      | none => []
      | some outBoxes =>
        sf.inputs.flatMap fun sinp =>
          match ap.spec.findBuffer? sinp.orig.buffer with
          | some b =>
            match b.constant with
            | some cb =>
              let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
              [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))]
            | none => []
          | none => []
    | _, _ => []
  if checks.isEmpty then body
  else Stmt.mkBlock (checks ++ [body])

/-- Emit input-buffer bounds sufficiency checks from `ap.rootReqBounds`
    (elided when `ap.spec.options.noChecks = true`). -/
def addInputChecks (ap : AnalyzedPipeline) (body : Stmt) : Stmt :=
  if ap.spec.options.noChecks then body
  else
    let checks : List Stmt := ap.spec.inputs.flatMap fun v =>
      match getBoxAssoc ap.rootReqBounds v with
      | none => []
      | some rqBox =>
        (rqBox.zipIdx).map fun (iv, d) =>
          let emptyG := intervalEmptyGuardExpr iv
          let bcastG := Expr.eq (.bufStride v d) (.const 0)
          let loOk := match iv.min with | some lo => Expr.le (.bufMin v d) lo | none => .const 1
          let hiOk := match iv.max with | some hi => Expr.le hi (.bufMax v d) | none => .const 1
          .check (.or emptyG (.or bcastG (.and loOk hiOk)))
    if checks.isEmpty then body
    else Stmt.mkBlock (checks ++ [body])

/-- Bind all constant buffers in `ap.constants` via a constant `letStmt`. -/
def defineConstants (ap : AnalyzedPipeline) (body : Stmt) : Stmt :=
  let bindings : List (Var × Expr) := ap.constants.filterMap fun b =>
    b.constant.map fun cb => (b.sym, .constBuf cb)
  if bindings.isEmpty then body
  else .letStmt bindings body false true none

/-- Bind all hoisted call scalar expressions at root (adding `0` enforces integer type even
    for calls inside 0-iteration loops). -/
def defineHoistedScalars (ap : AnalyzedPipeline) (body : Stmt) : Stmt :=
  if ap.hoistedScalars.isEmpty then body
  else .letStmt (ap.hoistedScalars.map fun (v, e) => (v, .add e (.const 0))) body false false none

/-- Emit structural buffer checks (`non-null`, `rank`, `validateBuffer`) for external buffer `v`. -/
def checkBufferStmts (spec : PipelineSpec) (v : Var) : List Stmt :=
  match spec.findBuffer? v with
  | none => []
  | some b =>
    [ .check (.ne (.var v) (.const 0)),
      .check (.eq (.bufRank v) (.const b.dims.length)),
      .check (.validateBuffer v) ]

/-- Emit `SatisfiesBufferConstraint` checks for external buffer `v` (`isOutput` toggles
    output non-self-aliasing check `foldFactor ≤ 0 ∨ extent ≤ foldFactor`). -/
def checkBufferConstraintStmts (spec : PipelineSpec) (v : Var) (isOutput : Bool) : List Stmt :=
  match spec.findBuffer? v with
  | none => []
  | some b =>
    let elemCheck := [Stmt.check (.eq (.bufElemSize v) b.elemSize)]
    let dimChecks := (b.dims.zipIdx).flatMap fun (de, d) =>
      let cMin := match de.bounds.min with
        | some e => [Stmt.check (.eq (.bufMin v d) e)]
        | none => []
      let cMax := match de.bounds.max with
        | some e => [Stmt.check (.eq (.bufMax v d) e)]
        | none => []
      let cStride := match de.stride with
        | some e => [Stmt.check (.orElse [.eq (.bufExtent v d) (.const 1), .eq (.bufStride v d) e])]
        | none => []
      let cFold := match de.foldFactor with
        | some e => [Stmt.check (.orElse [.eq (.bufExtent v d) (.const 1), .eq (.bufFoldFactor v d) e])]
        | none => []
      let cOutFold :=
        if isOutput then
          [Stmt.check (.or (.le (.bufFoldFactor v d) (.const 0))
                           (.le (.bufExtent v d) (.bufFoldFactor v d)))]
        else []
      cMin ++ cMax ++ cStride ++ cFold ++ cOutFold
    elemCheck ++ dimChecks

/-- Wrap `body` with top-level user `spec.lets`. -/
def defineSpecLets (spec : PipelineSpec) (body : Stmt) : Stmt :=
  if spec.lets.isEmpty then body
  else .letStmt spec.lets body false false none

/-- Emit the complete imperative `Pipeline` from a Stage 3a `FoldedPipeline`. -/
def emitPipeline (fp : FoldedPipeline) : Pipeline :=
  let ap := fp.base
  let spec := ap.spec
  let s0 := makeLoop fp (spec.loops.size + 1) 0
  let s1 := emitExtCopyCoverChecks ap s0
  let s2 := addInputChecks ap s1
  let s3 := defineConstants ap s2
  let s4 := defineHoistedScalars ap s3
  let s5 := ap.sanitizer.defineReplacements s4
  let s6 :=
    if spec.options.noChecks then s5
    else
      let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
      let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
      let cs := cIn ++ cOut
      if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
  let s7 := defineSpecLets spec s6
  let s8 :=
    if spec.options.noChecks then s7
    else
      let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
      if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])
  { args := spec.args
    inputs := spec.inputs
    outputs := spec.outputs
    body := s8 }

/-- **Verified DAG-Based `build_pipeline`**:
    Stage 1 (`resolveSchedule`) → Stage 2 (`analyzePipeline`) → Stage 3a (`slideAndFold`) →
    Stage 4 (`emitPipeline`). -/
def buildPipeline (spec : PipelineSpec) : Except BuildError Pipeline := do
  let sched ← resolveSchedule spec
  let ap ← analyzePipeline spec sched
  let fp ← slideAndFold ap
  .ok (emitPipeline fp)

/-! ### Top-Level Stage Composition Lemma -/

/-- Whenever `buildPipeline spec = .ok pipe`, Stages 1, 2, and 3a all succeeded and their full
    invariant bundles (`ResolvedValid`, `AnalyzedValid`, `FoldedValid`) hold on the emitted `pipe`. -/
theorem buildPipeline_ok_inv {spec : PipelineSpec} {pipe : Pipeline}
    (h : buildPipeline spec = .ok pipe) :
    ∃ (sched : ResolvedSchedule) (ap : AnalyzedPipeline) (fp : FoldedPipeline),
      resolveSchedule spec = .ok sched ∧
      analyzePipeline spec sched = .ok ap ∧
      slideAndFold ap = .ok fp ∧
      ResolvedValid spec sched ∧
      AnalyzedValid spec ap ∧
      FoldedValid spec fp ∧
      pipe = emitPipeline fp := by
  unfold buildPipeline at h
  simp only [bind, Except.bind] at h
  cases hRes : resolveSchedule spec with
  | error _ => simp [hRes] at h
  | ok sched =>
    simp only [hRes] at h
    cases hAna : analyzePipeline spec sched with
    | error _ => simp [hAna] at h
    | ok ap =>
      simp only [hAna] at h
      cases hSlide : slideAndFold ap with
      | error _ => simp [hSlide] at h
      | ok fp =>
        simp only [hSlide, Except.ok.injEq] at h
        have hv := resolveSchedule_valid hRes
        have ha := analyzePipeline_valid hv hAna
        have hf := slideAndFold_valid ha hSlide
        exact ⟨sched, ap, fp, rfl, hAna, hSlide, hv, ha, hf, h.symm⟩

/-! ### `Stmt.mkBlock` & `EvalStmts` Structural Lemmas -/

theorem evalStmts_append_iff {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {xs ys : List Stmt} {st : RuntimeState} {out : EvalOutcome},
      EvalStmts rtEnv env st (xs ++ ys) out ↔
      (∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmts rtEnv env st₁ ys out) ∨
      (∃ c st₁, out = .failed c st₁ ∧ EvalStmts rtEnv env st xs (.failed c st₁))
  | [], ys, st, out => by
    constructor
    · intro h; exact Or.inl ⟨st, EvalStmts.nil env st, h⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, _, h1⟩)
      · cases h1; exact h2
      · cases h1
  | x :: rest, ys, st, out => by
    constructor
    · intro h
      cases h with
      | cons_ok hx hrest =>
        rcases (evalStmts_append_iff (xs := rest) (ys := ys)).mp hrest with
          ⟨st₂, h1, h2⟩ | ⟨c, st₂, rfl, h1⟩
        · exact Or.inl ⟨st₂, EvalStmts.cons_ok hx h1, h2⟩
        · exact Or.inr ⟨c, st₂, rfl, EvalStmts.cons_ok hx h1⟩
      | cons_fail hx =>
        exact Or.inr ⟨_, _, rfl, EvalStmts.cons_fail hx⟩
    · rintro (⟨st₂, h1, h2⟩ | ⟨c, st₂, rfl, h1⟩)
      · cases h1 with
        | cons_ok hx hrest =>
          exact EvalStmts.cons_ok hx ((evalStmts_append_iff (xs := rest) (ys := ys)).mpr (Or.inl ⟨st₂, hrest, h2⟩))
      · cases h1 with
        | cons_ok hx hrest =>
          exact EvalStmts.cons_ok hx ((evalStmts_append_iff (xs := rest) (ys := ys)).mpr (Or.inr ⟨c, st₂, rfl, hrest⟩))
        | cons_fail hx =>
          exact EvalStmts.cons_fail hx

theorem evalStmts_singleton_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {s : Stmt} {st : RuntimeState} {out : EvalOutcome} :
    EvalStmts rtEnv env st [s] out ↔ EvalStmt rtEnv env st s out := by
  constructor
  · intro h
    cases h with
    | cons_ok hs hnil => cases hnil; exact hs
    | cons_fail hs => exact hs
  · intro h
    cases out with
    | ok st₁ => exact EvalStmts.cons_ok h (EvalStmts.nil env st₁)
    | failed c st₁ => exact EvalStmts.cons_fail h

theorem evalStmts_flatMap_mkBlock_iff {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {xs : List Stmt} {st : RuntimeState} {out : EvalOutcome},
      EvalStmts rtEnv env st
        (xs.flatMap fun s => match s with | .nop => [] | .block ys => ys | other => [other]) out ↔
      EvalStmts rtEnv env st xs out
  | [], st, out => by simp
  | x :: rest, st, out => by
    simp only [List.flatMap_cons]
    rw [evalStmts_append_iff]
    have hRest : ∀ s' o',
        EvalStmts rtEnv env s'
          (rest.flatMap fun s => match s with | .nop => [] | .block ys => ys | other => [other]) o' ↔
        EvalStmts rtEnv env s' rest o' :=
      fun _ _ => evalStmts_flatMap_mkBlock_iff (xs := rest)
    have hHead : ∀ o',
        EvalStmts rtEnv env st (match x with | .nop => [] | .block ys => ys | other => [other]) o' ↔
        EvalStmt rtEnv env st x o' := by
      intro o'
      cases x with
      | nop =>
        constructor
        · intro h; cases h; exact EvalStmt.nop env st
        · intro h; cases h; exact EvalStmts.nil env st
      | block ys =>
        constructor
        · intro h; exact EvalStmt.block h
        · intro h; cases h with | block hb => exact hb
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _
      | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _
      | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
      | async _ _ _ | check _ =>
        exact evalStmts_singleton_iff
    constructor
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · exact EvalStmts.cons_ok ((hHead _).mp h1) ((hRest _ _).mp h2)
      · exact EvalStmts.cons_fail ((hHead _).mp h1)
    · intro h
      cases h with
      | cons_ok hx hr => exact Or.inl ⟨_, (hHead _).mpr hx, (hRest _ _).mpr hr⟩
      | cons_fail hx => exact Or.inr ⟨_, _, rfl, (hHead _).mpr hx⟩

/-- Exact operational equivalence of `Stmt.mkBlock xs` and `EvalStmts ... xs`. -/
theorem evalStmt_mkBlock_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {xs : List Stmt} {st : RuntimeState} {out : EvalOutcome} :
    EvalStmt rtEnv env st (Stmt.mkBlock xs) out ↔ EvalStmts rtEnv env st xs out := by
  unfold Stmt.mkBlock
  suffices ∀ flat : List Stmt,
      EvalStmt rtEnv env st (match flat with | [] => .nop | [s] => s | xs => .block xs) out ↔
      EvalStmts rtEnv env st flat out from
    (this _).trans evalStmts_flatMap_mkBlock_iff
  intro flat
  cases flat with
  | nil =>
    constructor
    · intro he; cases he; exact EvalStmts.nil env st
    · intro he; cases he; exact EvalStmt.nop env st
  | cons a rest =>
    cases rest with
    | nil => exact evalStmts_singleton_iff.symm
    | cons b bs =>
      constructor
      · intro he; cases he with | block hb => exact hb
      · intro he; exact EvalStmt.block he

theorem evalStmt_mkBlock_ok_append_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {xs ys : List Stmt} {st st' : RuntimeState} :
    EvalStmt rtEnv env st (Stmt.mkBlock (xs ++ ys)) (.ok st') ↔
    ∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmts rtEnv env st₁ ys (.ok st') := by
  rw [evalStmt_mkBlock_iff, evalStmts_append_iff]
  simp

theorem evalStmt_mkBlock_ok_snoc_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {xs : List Stmt} {body : Stmt} {st st' : RuntimeState} :
    EvalStmt rtEnv env st (Stmt.mkBlock (xs ++ [body])) (.ok st') ↔
    ∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmt rtEnv env st₁ body (.ok st') := by
  rw [evalStmt_mkBlock_ok_append_iff]
  simp only [evalStmts_singleton_iff]

/-! ### Exact Evaluation Lemmas for Emitted Check Expressions -/

theorem evalExpr_ofBool_truthy (b : Bool) :
    (RuntimeVal.int (ofBool b)).isTruthy = b := by
  cases b <;> rfl

theorem toBool_ofBool (b : Bool) : toBool (ofBool b) = b := by
  cases b <;> rfl

theorem evalExpr_of_evalPureInt {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} {n : Int}
    (hp : isPureExpr e = true) (h : evalPureInt fnEnv env e = .ok n) :
    evalExpr fnEnv td env st e = .ok (.int n, st) := by
  have h1 := (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st) hp).mpr ⟨h, rfl⟩
  unfold evalIntExpr at h1
  simp only [bind, Except.bind] at h1
  cases he : evalExpr fnEnv td env st e with
  | error _ => simp [he] at h1
  | ok p =>
    rcases p with ⟨v, st'⟩
    simp only [he] at h1
    cases v with
    | int m => simp only [Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩; rfl
    | buf _ | ptr _ | task _ => simp at h1

theorem evalExpr_binOp_int {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {op : BinOp} {a b : Expr} {x y : Int}
    (ha : evalExpr fnEnv td env st a = .ok (.int x, st))
    (hb : evalExpr fnEnv td env st b = .ok (.int y, st)) :
    evalExpr fnEnv td env st (.binOp op a b) = .ok (.int (evalIntBinOp op x y), st) := by
  simp [evalExpr, bind, Except.bind, ha, hb, evalBinOp]

theorem evalExpr_and_bool {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {a b : Expr} {ba bb : Bool}
    (ha : evalExpr fnEnv td env st a = .ok (.int (ofBool ba), st))
    (hb : evalExpr fnEnv td env st b = .ok (.int (ofBool bb), st)) :
    evalExpr fnEnv td env st (.and a b) = .ok (.int (ofBool (ba && bb)), st) := by
  simpa [Expr.and, evalIntBinOp, toBool_ofBool] using evalExpr_binOp_int (op := .and) ha hb

theorem evalExpr_or_bool {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {a b : Expr} {ba bb : Bool}
    (ha : evalExpr fnEnv td env st a = .ok (.int (ofBool ba), st))
    (hb : evalExpr fnEnv td env st b = .ok (.int (ofBool bb), st)) :
    evalExpr fnEnv td env st (.or a b) = .ok (.int (ofBool (ba || bb)), st) := by
  simpa [Expr.or, evalIntBinOp, toBool_ofBool] using evalExpr_binOp_int (op := .or) ha hb

theorem evalExpr_exprAll {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} :
    ∀ {es : List Expr} {ps : List Bool},
      es.length = ps.length →
      (∀ (i : Nat) (e : Expr) (b : Bool), es[i]? = some e → ps[i]? = some b →
        evalExpr fnEnv td env st e = .ok (.int (ofBool b), st)) →
      evalExpr fnEnv td env st (exprAll es) = .ok (.int (ofBool (ps.all id)), st)
  | [], [], _, _ => by simp [exprAll, evalExpr, ofBool]
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen
  | e :: rest, b :: brest, hlen, h => by
    simp only [exprAll, List.foldr_cons, List.all_cons, id_eq]
    have h0 := h 0 e b rfl rfl
    have hRest := evalExpr_exprAll (es := rest) (ps := brest) (by simpa using hlen)
      (fun i e' b' he hb => h (i + 1) e' b' (by simpa using he) (by simpa using hb))
    exact evalExpr_and_bool h0 hRest

theorem evalExpr_exprAny {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} :
    ∀ {es : List Expr} {ps : List Bool},
      es.length = ps.length →
      (∀ (i : Nat) (e : Expr) (b : Bool), es[i]? = some e → ps[i]? = some b →
        evalExpr fnEnv td env st e = .ok (.int (ofBool b), st)) →
      evalExpr fnEnv td env st (exprAny es) = .ok (.int (ofBool (ps.any id)), st)
  | [], [], _, _ => by simp [exprAny, evalExpr, ofBool]
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen
  | e :: rest, b :: brest, hlen, h => by
    simp only [exprAny, List.foldr_cons, List.any_cons, id_eq]
    have h0 := h 0 e b rfl rfl
    have hRest := evalExpr_exprAny (es := rest) (ps := brest) (by simpa using hlen)
      (fun i e' b' he hb => h (i + 1) e' b' (by simpa using he) (by simpa using hb))
    exact evalExpr_or_bool h0 hRest

theorem evalExpr_intervalEmptyGuardExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {iv : IntervalExpr} {oi : Option Int × Option Int}
    (hSafe : IntervalSafe (fun _ => True) iv)
    (hEv : evalPureInterval fnEnv env iv = .ok oi) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (intervalEmptyGuardExpr iv) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) := by
  rcases oi with ⟨lo?, hi?⟩
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv lo? hi?).mp hEv
  unfold intervalEmptyGuardExpr
  cases hm : iv.min with
  | none =>
    rw [hm] at hLo
    cases lo? with
    | none => exact ⟨false, by simp [evalExpr, ofBool], by simp⟩
    | some _ => simp [OptEndpointEval] at hLo
  | some eLo =>
    cases hM : iv.max with
    | none =>
      rw [hM] at hHi
      cases hi? with
      | none => exact ⟨false, by simp [evalExpr, ofBool], by simp⟩
      | some _ => simp [OptEndpointEval] at hHi
    | some eHi =>
      rw [hm] at hLo; rw [hM] at hHi
      cases lo? with
      | none => simp [OptEndpointEval] at hLo
      | some vLo =>
        cases hi? with
        | none => simp [OptEndpointEval] at hHi
        | some vHi =>
          dsimp only [OptEndpointEval] at hLo hHi
          have he1 := evalExpr_of_evalPureInt (td := td) (st := st) (hSafe.1 eLo hm).1 hLo
          have he2 := evalExpr_of_evalPureInt (td := td) (st := st) (hSafe.2 eHi hM).1 hHi
          refine ⟨decide (vHi < vLo), ?_, ?_⟩
          · simpa [Expr.lt, evalIntBinOp] using evalExpr_binOp_int (op := .lt) he2 he1
          · simp

theorem evalExpr_boxIsEmptyExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} :
    ∀ {box : BoxExpr} {eBox : List (Option Int × Option Int)},
      BoxSafe (fun _ => True) box →
      evalPureBox fnEnv env box = .ok eBox →
      ∃ b : Bool,
        evalExpr fnEnv td env st (boxIsEmptyExpr box) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∃ (d : Nat) (lo hi : Int), eBox[d]? = some (some lo, some hi) ∧ hi < lo)
  | [], eBox, _, hEv => by
    simp only [evalPureBox, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hEv
    subst hEv
    exact ⟨false, by simp [boxIsEmptyExpr, evalExpr, ofBool], by simp⟩
  | iv :: rest, eBox, hSafe, hEv => by
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at hEv
    cases h1 : evalPureInterval fnEnv env iv with
    | error _ => simp [h1] at hEv
    | ok oi =>
      simp only [h1] at hEv
      cases h2 : rest.mapM (evalPureInterval fnEnv env) with
      | error _ => simp [h2] at hEv
      | ok eRest =>
        simp only [h2, Except.ok.injEq] at hEv; subst hEv
        obtain ⟨b1, he1, hiff1⟩ := evalExpr_intervalEmptyGuardExpr (td := td) (st := st)
          (hSafe iv List.mem_cons_self) h1
        obtain ⟨b2, he2, hiff2⟩ := evalExpr_boxIsEmptyExpr (td := td) (st := st)
          (fun x hx => hSafe x (List.mem_cons_of_mem _ hx)) h2
        refine ⟨b1 || b2, ?_, ?_⟩
        · simpa [boxIsEmptyExpr, List.foldr_cons] using evalExpr_or_bool he1 he2
        · simp only [Bool.or_eq_true, hiff1, hiff2]
          constructor
          · rintro (⟨lo, hi, hlo, hhi, hlt⟩ | ⟨d, lo, hi, hget, hlt⟩)
            · refine ⟨0, lo, hi, ?_, hlt⟩
              rcases oi with ⟨o1, o2⟩; simp at hlo hhi; simp [hlo, hhi]
            · exact ⟨d + 1, lo, hi, by simpa using hget, hlt⟩
          · rintro ⟨d, lo, hi, hget, hlt⟩
            cases d with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
              exact Or.inl ⟨lo, hi, by rw [hget], by rw [hget], hlt⟩
            | succ d' =>
              simp only [List.getElem?_cons_succ] at hget
              exact Or.inr ⟨d', lo, hi, hget, hlt⟩

theorem evalExpr_pointCoveredByIntervalsExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {xE : Expr} {x : Int}
    (hx : evalExpr fnEnv td env st xE = .ok (.int x, st)) :
    ∀ {ivs : List (Expr × Expr)} {evalIvs : List (Int × Int)},
      ivs.length = evalIvs.length →
      (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
        evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧
        evalExpr fnEnv td env st p.2 = .ok (.int q.2, st)) →
      ∃ b : Bool,
        evalExpr fnEnv td env st (pointCoveredByIntervalsExpr xE ivs) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2)
  | [], [], _, _ => ⟨false, by simp [pointCoveredByIntervalsExpr, exprAny, evalExpr, ofBool], by simp⟩
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen
  | (a, b) :: rest, (va, vb) :: erest, hlen, hEv => by
    obtain ⟨ha, hb⟩ := hEv 0 (a, b) (va, vb) rfl rfl
    obtain ⟨br, her, hiffr⟩ := evalExpr_pointCoveredByIntervalsExpr hx (ivs := rest) (evalIvs := erest)
      (by simpa using hlen) (fun i p q hp hq => hEv (i + 1) p q (by simpa using hp) (by simpa using hq))
    have hLe1 : evalExpr fnEnv td env st (.le a xE) = .ok (.int (ofBool (decide (va ≤ x))), st) := by
      simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) ha hx
    have hLe2 : evalExpr fnEnv td env st (.le xE b) = .ok (.int (ofBool (decide (x ≤ vb))), st) := by
      simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) hx hb
    have hAnd := evalExpr_and_bool hLe1 hLe2
    refine ⟨(decide (va ≤ x) && decide (x ≤ vb)) || br, ?_, ?_⟩
    · simpa [pointCoveredByIntervalsExpr, exprAny, List.map_cons, List.foldr_cons] using
        evalExpr_or_bool hAnd her
    · simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, hiffr, List.mem_cons]
      constructor
      · rintro (⟨h1, h2⟩ | ⟨q, hq, h1, h2⟩)
        · exact ⟨(va, vb), Or.inl rfl, h1, h2⟩
        · exact ⟨q, Or.inr hq, h1, h2⟩
      · rintro ⟨q, rfl | hq, h1, h2⟩
        · exact Or.inl ⟨h1, h2⟩
        · exact Or.inr ⟨q, hq, h1, h2⟩

/-- **Exact Soundness and Completeness of `finiteIntervalCoverCheck` on `ℤ`**:
    evaluates to `1` iff every integer `x ∈ [vL, vR]` lies in some `[q.1, q.2] ∈ evalIvs`. -/
theorem evalExpr_finiteIntervalCoverCheck {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {L R : Expr} {vL vR : Int}
    {ivs : List (Expr × Expr)} {evalIvs : List (Int × Int)}
    (hL : evalExpr fnEnv td env st L = .ok (.int vL, st))
    (hR : evalExpr fnEnv td env st R = .ok (.int vR, st))
    (hLen : ivs.length = evalIvs.length)
    (hEv : ∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
      evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧
      evalExpr fnEnv td env st p.2 = .ok (.int q.2, st)) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (finiteIntervalCoverCheck L R ivs) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∀ x : Int, vL ≤ x → x ≤ vR → ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2) := by
  have hEmpty : evalExpr fnEnv td env st (.lt R L) = .ok (.int (ofBool (decide (vR < vL))), st) := by
    simpa [Expr.lt, evalIntBinOp] using evalExpr_binOp_int (op := .lt) hR hL
  obtain ⟨bCovL, hCovL, hIffL⟩ := evalExpr_pointCoveredByIntervalsExpr hL hLen hEv
  have hSuccAll : ∀ (subIvs : List (Expr × Expr)) (subEval : List (Int × Int)),
      subIvs.length = subEval.length →
      (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), subIvs[i]? = some p → subEval[i]? = some q →
        evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧
        evalExpr fnEnv td env st p.2 = .ok (.int q.2, st)) →
      ∃ b : Bool,
        evalExpr fnEnv td env st (exprAll (subIvs.map fun (_, bE) =>
          .or (.le R bE) (.or (.lt bE L) (pointCoveredByIntervalsExpr (.add bE (.const 1)) ivs)))) =
          .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∀ q ∈ subEval, vR ≤ q.2 ∨ q.2 < vL ∨ ∃ q' ∈ evalIvs, q'.1 ≤ q.2 + 1 ∧ q.2 + 1 ≤ q'.2) := by
    intro subIvs
    induction subIvs with
    | nil =>
      intro subEval hl _
      cases subEval with
      | nil => exact ⟨true, by simp [exprAll, evalExpr, ofBool], by simp⟩
      | cons _ _ => simp at hl
    | cons hd rest ih =>
      intro subEval hl hSub
      cases subEval with
      | nil => simp at hl
      | cons q0 qrest =>
        obtain ⟨_, hb0⟩ := hSub 0 hd q0 rfl rfl
        have hLeR : evalExpr fnEnv td env st (.le R hd.2) = .ok (.int (ofBool (decide (vR ≤ q0.2))), st) := by
          simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) hR hb0
        have hLtL : evalExpr fnEnv td env st (.lt hd.2 L) = .ok (.int (ofBool (decide (q0.2 < vL))), st) := by
          simpa [Expr.lt, evalIntBinOp] using evalExpr_binOp_int (op := .lt) hb0 hL
        have hAdd1 : evalExpr fnEnv td env st (.add hd.2 (.const 1)) = .ok (.int (q0.2 + 1), st) := by
          simpa [Expr.add, evalIntBinOp] using evalExpr_binOp_int (op := .add) hb0 (by simp [evalExpr])
        obtain ⟨bSucc0, hSucc0, hIffSucc0⟩ := evalExpr_pointCoveredByIntervalsExpr hAdd1 hLen hEv
        have hItem0 := evalExpr_or_bool hLeR (evalExpr_or_bool hLtL hSucc0)
        obtain ⟨bRest, hRest, hIffRest⟩ := ih qrest (by simpa using hl)
          (fun i p q hp hq => hSub (i + 1) p q (by simpa using hp) (by simpa using hq))
        refine ⟨(decide (vR ≤ q0.2) || (decide (q0.2 < vL) || bSucc0)) && bRest, ?_, ?_⟩
        · simpa [exprAll, List.map_cons, List.foldr_cons] using evalExpr_and_bool hItem0 hRest
        · simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, hIffSucc0, hIffRest, List.mem_cons]
          constructor
          · rintro ⟨h0, hr⟩ q (rfl | hqr)
            · exact h0
            · exact hr q hqr
          · intro hall
            exact ⟨hall q0 (Or.inl rfl), fun q hqr => hall q (Or.inr hqr)⟩
  obtain ⟨bSuccs, hSuccs, hIffSuccs⟩ := hSuccAll ivs evalIvs hLen hEv
  refine ⟨decide (vR < vL) || (bCovL && bSuccs), ?_, ?_⟩
  · simpa [finiteIntervalCoverCheck] using evalExpr_or_bool hEmpty (evalExpr_and_bool hCovL hSuccs)
  · simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, hIffL, hIffSuccs]
    constructor
    · rintro (hEmp | ⟨hLIn, hStep⟩) x hxL hxR
      · omega
      · -- Strong induction on `(x - vL).toNat`
        suffices ∀ (k : Nat), vL + (k : Int) ≤ vR →
            ∃ q ∈ evalIvs, q.1 ≤ vL + (k : Int) ∧ vL + (k : Int) ≤ q.2 by
          have hk : vL + (((x - vL).toNat : Nat) : Int) = x := by omega
          rw [← hk]
          exact this (x - vL).toNat (by omega)
        intro k
        induction k with
        | zero => intro _; simpa using hLIn
        | succ k' ih =>
          intro hLe
          obtain ⟨q, hq, hq1, hq2⟩ := ih (by omega)
          by_cases hIn : vL + ((k' + 1 : Nat) : Int) ≤ q.2
          · exact ⟨q, hq, by omega, hIn⟩
          · have hEq : q.2 = vL + (k' : Int) := by omega
            rcases hStep q hq with hGeR | hLtL | ⟨q', hq', h1', h2'⟩
            · omega
            · omega
            · exact ⟨q', hq', by omega, by omega⟩
    · intro hall
      by_cases hEmp : vR < vL
      · exact Or.inl hEmp
      · refine Or.inr ⟨hall vL (Int.le_refl _) (by omega), fun q hq => ?_⟩
        by_cases h1 : vR ≤ q.2
        · exact Or.inl h1
        · by_cases h2 : q.2 < vL
          · exact Or.inr (Or.inl h2)
          · exact Or.inr (Or.inr (hall (q.2 + 1) (by omega) (by omega)))

theorem evalExpr_bufferAt_ne_zero {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {v : Var} {bv : BufferVal}
    (hlk : env.lookupBuf v = some bv) :
    evalExpr fnEnv td env st (.ne (.bufferAt v []) (.const 0)) =
      .ok (.int (ofBool (!bv.isNull)), st) := by
  simp only [Expr.ne, Expr.bufferAt, evalExpr, hlk, evalOptIntExprList, bind, Except.bind,
    evalBinOp, BufferVal.bufferAt, BufferVal.isNull]
  cases h : bv.backing.isNone with
  | true => simp
  | false => simp

theorem evalExpr_boxCoveredByExtBufExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {v : Var} {bv : BufferVal}
    (hlk : env.lookupBuf v = some bv)
    {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hSafe : BoxSafe (fun _ => True) box)
    (hEv : evalPureBox fnEnv env box = .ok eBox) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (boxCoveredByExtBufExpr v box) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∀ (d : Nat) (oi : Option Int × Option Int), eBox[d]? = some oi →
        (bv.dim d).stride = 0 ∨
        ((∀ lo, oi.1 = some lo → (bv.dim d).min ≤ lo) ∧
         (∀ hi, oi.2 = some hi → hi ≤ (bv.dim d).max))) := by
  suffices ∀ (offset : Nat) (xs : BoxExpr) (exs : List (Option Int × Option Int)),
      BoxSafe (fun _ => True) xs →
      evalPureBox fnEnv env xs = .ok exs →
      ∃ b : Bool,
        evalExpr fnEnv td env st (exprAll ((xs.zipIdx offset).map fun (iv, d) =>
          let bcast := Expr.eq (.bufStride v d) (.const 0)
          let loOk := match iv.min with | some lo => Expr.le (.bufMin v d) lo | none => .const 1
          let hiOk := match iv.max with | some hi => Expr.le hi (.bufMax v d) | none => .const 1
          .or bcast (.and loOk hiOk))) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∀ (k : Nat) (oi : Option Int × Option Int), exs[k]? = some oi →
          (bv.dim (offset + k)).stride = 0 ∨
          ((∀ lo, oi.1 = some lo → (bv.dim (offset + k)).min ≤ lo) ∧
           (∀ hi, oi.2 = some hi → hi ≤ (bv.dim (offset + k)).max))) by
    simpa [boxCoveredByExtBufExpr] using this 0 box eBox hSafe hEv
  intro offset xs
  induction xs generalizing offset with
  | nil =>
    intro exs _ h0
    simp only [evalPureBox, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h0; subst h0
    exact ⟨true, by simp [exprAll, evalExpr, ofBool], by simp⟩
  | cons iv rest ih =>
    intro exs hS h0
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at h0
    cases h1 : evalPureInterval fnEnv env iv with
    | error _ => simp [h1] at h0
    | ok oi =>
      simp only [h1] at h0
      cases h2 : rest.mapM (evalPureInterval fnEnv env) with
      | error _ => simp [h2] at h0
      | ok erest =>
        simp only [h2, Except.ok.injEq] at h0; subst h0
        rcases oi with ⟨lo?, hi?⟩
        have hIvS := hS iv List.mem_cons_self
        obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv lo? hi?).mp h1
        have hBcast : evalExpr fnEnv td env st (.eq (.bufStride v offset) (.const 0)) =
            .ok (.int (ofBool (decide ((bv.dim offset).stride = 0))), st) := by
          simp [Expr.eq, Expr.bufStride, evalExpr, hlk, evalBufField, evalBinOp, evalIntBinOp, bind, Except.bind]
          congr 1
        have hLoE : ∃ bLo : Bool,
            evalExpr fnEnv td env st (match iv.min with | some lo => Expr.le (.bufMin v offset) lo | none => .const 1) =
              .ok (.int (ofBool bLo), st) ∧
            (bLo = true ↔ ∀ lo, lo? = some lo → (bv.dim offset).min ≤ lo) := by
          cases hm : iv.min with
          | none =>
            rw [hm] at hLo
            cases lo? with
            | none => exact ⟨true, by simp [evalExpr, ofBool], by simp⟩
            | some _ => simp [OptEndpointEval] at hLo
          | some eLo =>
            rw [hm] at hLo
            cases lo? with
            | none => simp [OptEndpointEval] at hLo
            | some vLo =>
              dsimp only [OptEndpointEval] at hLo
              have heLo := evalExpr_of_evalPureInt (td := td) (st := st) (hIvS.1 eLo hm).1 hLo
              refine ⟨decide ((bv.dim offset).min ≤ vLo), ?_, ?_⟩
              · simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le)
                  (by simp [Expr.bufMin, evalExpr, hlk, evalBufField]) heLo
              · simp
        have hHiE : ∃ bHi : Bool,
            evalExpr fnEnv td env st (match iv.max with | some hi => Expr.le hi (.bufMax v offset) | none => .const 1) =
              .ok (.int (ofBool bHi), st) ∧
            (bHi = true ↔ ∀ hi, hi? = some hi → hi ≤ (bv.dim offset).max) := by
          cases hM : iv.max with
          | none =>
            rw [hM] at hHi
            cases hi? with
            | none => exact ⟨true, by simp [evalExpr, ofBool], by simp⟩
            | some _ => simp [OptEndpointEval] at hHi
          | some eHi =>
            rw [hM] at hHi
            cases hi? with
            | none => simp [OptEndpointEval] at hHi
            | some vHi =>
              dsimp only [OptEndpointEval] at hHi
              have heHi := evalExpr_of_evalPureInt (td := td) (st := st) (hIvS.2 eHi hM).1 hHi
              refine ⟨decide (vHi ≤ (bv.dim offset).max), ?_, ?_⟩
              · simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) heHi
                  (by simp [Expr.bufMax, evalExpr, hlk, evalBufField])
              · simp
        obtain ⟨bLo, heLo, hIffLo⟩ := hLoE
        obtain ⟨bHi, heHi, hIffHi⟩ := hHiE
        have hHead := evalExpr_or_bool hBcast (evalExpr_and_bool heLo heHi)
        obtain ⟨bRest, heRest, hIffRest⟩ := ih (offset + 1) erest
          (fun x hx => hS x (List.mem_cons_of_mem _ hx)) h2
        refine ⟨(decide ((bv.dim offset).stride = 0) || (bLo && bHi)) && bRest, ?_, ?_⟩
        · simpa [exprAll, List.zipIdx_cons, List.map_cons, List.foldr_cons] using
            evalExpr_and_bool hHead heRest
        · simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, hIffLo, hIffHi, hIffRest]
          constructor
          · rintro ⟨hHead', hRest'⟩ k oi' hk
            cases k with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
              simpa using hHead'
            | succ k' =>
              simp only [List.getElem?_cons_succ] at hk
              have hEq : offset + (k' + 1) = (offset + 1) + k' := by omega
              rw [hEq]; exact hRest' k' oi' hk
          · intro hall
            refine ⟨by simpa using hall 0 (lo?, hi?) rfl, fun k oi' hk => ?_⟩
            have hEq : (offset + 1) + k = offset + (k + 1) := by omega
            rw [hEq]; exact hall (k + 1) oi' (by simpa using hk)

theorem evalExpr_boxCoveredByConstBufExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} (cb : ConstBuffer)
    {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hSafe : BoxSafe (fun _ => True) box)
    (hEv : evalPureBox fnEnv env box = .ok eBox) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (boxCoveredByConstBufExpr cb box) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∀ (d : Nat) (oi : Option Int × Option Int), eBox[d]? = some oi →
        (cb.dim d).stride = 0 ∨
        ((∃ lo, oi.1 = some lo ∧ (cb.dim d).min ≤ lo) ∧
         (∃ hi, oi.2 = some hi ∧ hi ≤ (cb.dim d).max))) := by
  suffices ∀ (offset : Nat) (xs : BoxExpr) (exs : List (Option Int × Option Int)),
      BoxSafe (fun _ => True) xs →
      evalPureBox fnEnv env xs = .ok exs →
      ∃ b : Bool,
        evalExpr fnEnv td env st (exprAll ((xs.zipIdx offset).map fun (iv, d) =>
          let dv := cb.dim d
          if dv.stride == 0 then .const 1
          else
            let loOk := match iv.min with | some lo => Expr.le (.const dv.min) lo | none => .const 0
            let hiOk := match iv.max with | some hi => Expr.le hi (.const dv.max) | none => .const 0
            .and loOk hiOk)) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∀ (k : Nat) (oi : Option Int × Option Int), exs[k]? = some oi →
          (cb.dim (offset + k)).stride = 0 ∨
          ((∃ lo, oi.1 = some lo ∧ (cb.dim (offset + k)).min ≤ lo) ∧
           (∃ hi, oi.2 = some hi ∧ hi ≤ (cb.dim (offset + k)).max))) by
    simpa [boxCoveredByConstBufExpr] using this 0 box eBox hSafe hEv
  intro offset xs
  induction xs generalizing offset with
  | nil =>
    intro exs _ h0
    simp only [evalPureBox, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h0; subst h0
    exact ⟨true, by simp [exprAll, evalExpr, ofBool], by simp⟩
  | cons iv rest ih =>
    intro exs hS h0
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at h0
    cases h1 : evalPureInterval fnEnv env iv with
    | error _ => simp [h1] at h0
    | ok oi =>
      simp only [h1] at h0
      cases h2 : rest.mapM (evalPureInterval fnEnv env) with
      | error _ => simp [h2] at h0
      | ok erest =>
        simp only [h2, Except.ok.injEq] at h0; subst h0
        rcases oi with ⟨lo?, hi?⟩
        have hIvS := hS iv List.mem_cons_self
        obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv lo? hi?).mp h1
        obtain ⟨bRest, heRest, hIffRest⟩ := ih (offset + 1) erest
          (fun x hx => hS x (List.mem_cons_of_mem _ hx)) h2
        by_cases hStr0 : (cb.dim offset).stride = 0
        · refine ⟨true && bRest, ?_, ?_⟩
          · simpa [exprAll, List.zipIdx_cons, List.map_cons, List.foldr_cons, hStr0] using
              evalExpr_and_bool (a := .const 1) (ba := true) (by simp [evalExpr, ofBool]) heRest
          · simp only [Bool.true_and, hIffRest]
            constructor
            · intro hr k oi' hk
              cases k with
              | zero => simp [hStr0]
              | succ k' =>
                simp only [List.getElem?_cons_succ] at hk
                have hEq : offset + (k' + 1) = (offset + 1) + k' := by omega
                rw [hEq]; exact hr k' oi' hk
            · intro hall k oi' hk
              have hEq : (offset + 1) + k = offset + (k + 1) := by omega
              rw [hEq]; exact hall (k + 1) oi' (by simpa using hk)
        · have hLoE : ∃ bLo : Bool,
              evalExpr fnEnv td env st (match iv.min with | some lo => Expr.le (.const (cb.dim offset).min) lo | none => .const 0) =
                .ok (.int (ofBool bLo), st) ∧
              (bLo = true ↔ ∃ lo, lo? = some lo ∧ (cb.dim offset).min ≤ lo) := by
            cases hm : iv.min with
            | none =>
              rw [hm] at hLo
              cases lo? with
              | none => exact ⟨false, by simp [evalExpr, ofBool], by simp⟩
              | some _ => simp [OptEndpointEval] at hLo
            | some eLo =>
              rw [hm] at hLo
              cases lo? with
              | none => simp [OptEndpointEval] at hLo
              | some vLo =>
                dsimp only [OptEndpointEval] at hLo
                have heLo := evalExpr_of_evalPureInt (td := td) (st := st) (hIvS.1 eLo hm).1 hLo
                refine ⟨decide ((cb.dim offset).min ≤ vLo), ?_, ?_⟩
                · simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) (by simp [evalExpr]) heLo
                · simp
          have hHiE : ∃ bHi : Bool,
              evalExpr fnEnv td env st (match iv.max with | some hi => Expr.le hi (.const (cb.dim offset).max) | none => .const 0) =
                .ok (.int (ofBool bHi), st) ∧
              (bHi = true ↔ ∃ hi, hi? = some hi ∧ hi ≤ (cb.dim offset).max) := by
            cases hM : iv.max with
            | none =>
              rw [hM] at hHi
              cases hi? with
              | none => exact ⟨false, by simp [evalExpr, ofBool], by simp⟩
              | some _ => simp [OptEndpointEval] at hHi
            | some eHi =>
              rw [hM] at hHi
              cases hi? with
              | none => simp [OptEndpointEval] at hHi
              | some vHi =>
                dsimp only [OptEndpointEval] at hHi
                have heHi := evalExpr_of_evalPureInt (td := td) (st := st) (hIvS.2 eHi hM).1 hHi
                refine ⟨decide (vHi ≤ (cb.dim offset).max), ?_, ?_⟩
                · simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) heHi (by simp [evalExpr])
                · simp
          obtain ⟨bLo, heLo, hIffLo⟩ := hLoE
          obtain ⟨bHi, heHi, hIffHi⟩ := hHiE
          have hHead := evalExpr_and_bool heLo heHi
          refine ⟨(bLo && bHi) && bRest, ?_, ?_⟩
          · simpa [exprAll, List.zipIdx_cons, List.map_cons, List.foldr_cons, hStr0] using
              evalExpr_and_bool hHead heRest
          · simp only [Bool.and_eq_true, hIffLo, hIffHi, hIffRest]
            constructor
            · rintro ⟨⟨h1', h2'⟩, hr⟩ k oi' hk
              cases k with
              | zero =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
                exact Or.inr ⟨by simpa using h1', by simpa using h2'⟩
              | succ k' =>
                simp only [List.getElem?_cons_succ] at hk
                have hEq : offset + (k' + 1) = (offset + 1) + k' := by omega
                rw [hEq]; exact hr k' oi' hk
            · intro hall
              have h0' := hall 0 (lo?, hi?) rfl
              simp only [Nat.add_zero] at h0'
              rcases h0' with hZ | ⟨h1', h2'⟩
              · exact absurd hZ hStr0
              · refine ⟨⟨h1', h2'⟩, fun k oi' hk => ?_⟩
                have hEq : (offset + 1) + k = offset + (k + 1) := by omega
                rw [hEq]; exact hall (k + 1) oi' (by simpa using hk)

end Slinky.Builder
