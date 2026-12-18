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
public import Slinky.Builder.Analyze.Valid
public import Slinky.Builder.SlideFold.Valid
public import Slinky.Builder.Alias.Valid
public import Slinky.Builder.LowerCopy
public import Slinky.Builder.InPlace.Refines
public import Slinky.Builder.Concurrency.Closure
public import Slinky.Builder.StmtOpt.Pipeline

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 4: Direct `Stmt` Emission -/

/-- Return the symbol a consumer should read when accessing buffer `sym`:
    if `sym` is cropped strictly below its `storeAt`, consumers read its uncropped clone. -/
def inputSymForUse (ap : AnalyzedPipeline) (sym : Var) : Var :=
  match ap.findNode? sym with
  | some n => if n.needsUncropped then n.uncroppedSym.getD sym else sym
  | none => sym

/-- Uncropped root symbol for external output `sym` if it has any alias child in `al.forest`. -/
def extOutAliasBaseSym? (al : AliasedPipeline) (sym : Var) : Option Var :=
  if al.forest.parentOf.any (fun (_, p, _) => p == sym) then
    (al.spec.outputs.idxOf? sym).map fun k => ⟨al.nextVarId + 3 + k⟩
  else none

/-- Effective backing symbol of `parentSym` when emitting an alias child in Stage 4:
    for aliased external outputs, uses the root-scoped uncropped clone; otherwise `al.backingSymForAlias`. -/
def emitBackingSymForAlias (al : AliasedPipeline) (parentSym : Var) : Var :=
  match extOutAliasBaseSym? al parentSym with
  | some u => u
  | none => al.backingSymForAlias parentSym

/-- Wrap `body` at root scope `0` with `.cloneBuffer` for every external output that has
    an alias child, so inner-scope alias views always see the full uncropped output descriptor. -/
def emitExtOutAliasClones (al : AliasedPipeline) (body : Stmt) : Stmt :=
  (al.spec.outputs.zipIdx).foldr (fun (outSym, k) acc =>
    if al.forest.parentOf.any (fun (_, p, _) => p == outSym) then .cloneBuffer ⟨al.nextVarId + 3 + k⟩ outSym acc else acc) body

/-- Pure expression that evaluates to `1` iff every present endpoint of `box` evaluates cleanly
    to an integer (and errors if any endpoint fails to evaluate). Empty for unconstrained boxes. -/
def boxEndpointsEvalCheckExpr (box : BoxExpr) : Expr :=
  (box.flatMap fun iv => (iv.min.toList ++ iv.max.toList).map fun e => Expr.eq e e).foldr Expr.and (.const 1)

/-- Emit root-level endpoint-evaluation checks for any aliased copy edge whose `outputCrop`
    (backward unpadded) or `inputCrop` (padded) is constrained, ensuring eliminated/aliased
    edges cannot hide failing crop expressions. Emits nothing for unconstrained copies. -/
def emitAliasCropChecks (al : AliasedPipeline) (body : Stmt) : Stmt :=
  let checks : List Stmt := al.forest.parentOf.flatMap fun (_, _, tr) =>
    match al.ap.findSanFunc? tr.copyFunc with
    | none => []
    | some sf =>
      match sf.inputs[tr.inputIdx]? with
      | none => []
      | some sinp =>
        let cOut := if !tr.isForward && !tr.isPadded && !sinp.outputCrop.all isUnconstrainedInterval then [.check (boxEndpointsEvalCheckExpr sinp.outputCrop)] else []
        let cIn := if tr.isPadded && !sinp.inputCrop.all isUnconstrainedInterval then [.check (boxEndpointsEvalCheckExpr sinp.inputCrop)] else []
        cOut ++ cIn
  if checks.isEmpty then body else Stmt.mkBlock (checks ++ [body])

/-- Emit a single copy edge (`cropBuffer` inputCrop → `cropBuffer` outputCrop →
    `sliceBuffer` outputSlice → `copyStmt`) using fresh view symbols strictly above `al.nextVarId`. -/
def emitCopyEdge (al : AliasedPipeline) (copyOp : Option CopyOpId)
    (o : FuncOutput) (sinp : SanitizedFuncInput) (padSym? : Option Var) : Stmt :=
  let ap := al.ap
  let src0 := inputSymForUse ap sinp.orig.buffer
  let dst0 := o.buffer
  let pad? := padSym?.map (inputSymForUse ap)
  let srcView : Var := ⟨al.nextVarId⟩
  let dstCropView : Var := ⟨al.nextVarId + 1⟩
  let dstSliceView : Var := ⟨al.nextVarId + 2⟩
  let dstRank := (ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
  let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  let hasOutSlice := sinp.outputSlice.any Option.isSome
  let srcFinal := if hasInCrop then srcView else src0
  let dstAfterCrop := if hasOutCrop then dstCropView else dst0
  let dstFinal := if hasOutSlice then dstSliceView else dstAfterCrop
  let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
  let s0 : Stmt := .copyStmt copyOp srcFinal srcX dstFinal o.dims pad?
  let s1 : Stmt := if hasOutSlice then .sliceBuffer dstSliceView dstAfterCrop sinp.outputSlice s0 else s0
  let s2 : Stmt := if hasOutCrop then .cropBuffer dstCropView dst0 sinp.outputCrop s1 else s1
  if hasInCrop then .cropBuffer srcView src0 sinp.inputCrop s2 else s2

/-- Emit a single `SanitizedFunc` (`callStmt` with hoisted scalar refs, or `copyStmt` / block
    skipping Stage 3b eliminated unpadded copy edges). -/
def emitFunc (al : AliasedPipeline) (sf : SanitizedFunc) : Stmt :=
  match sf.orig.kind with
  | .call opId _ attrs =>
    let inSyms := sf.inputs.map (fun sinp => inputSymForUse al.ap sinp.orig.buffer)
    let outSyms := sf.orig.outputs.map (·.buffer)
    let scalarRefs := sf.scalarVars.map (fun (v, _) => Expr.var v)
    .callStmt opId inSyms outSyms scalarRefs attrs
  | .copy copyOp isPadded =>
    match sf.orig.outputs with
    | [o] =>
      if isPadded then
        match sf.inputs with
        | [srcInp, padInp] => emitCopyEdge al copyOp o srcInp (some padInp.orig.buffer)
        | _ => .nop
      else
        let stmts := (sf.inputs.zipIdx).filterMap fun (sinp, idx) =>
          if al.forest.isEliminatedEdge sf.orig.id idx then none else some (emitCopyEdge al copyOp o sinp none)
        Stmt.mkBlock stmts
    | _ => .nop

/-- Wrap `body` with either:
    - an `allocate` declaration (emitting Stage 3a fold factors, Stage 3b grown `physBounds`,
      and optional `sharedSym` + `cropBuffer` when grown) for unaliased root buffers, or
    - a zero-copy alias view (`cloneBuffer` / `cropBuffer` / `sliceBuffer` / `transpose` /
      `makeBuffer(bufferAt(...))`) for Stage 3b aliased buffers,
    plus optional `cloneBuffer` for `uncroppedSym`. -/
def emitBufferDecl (al : AliasedPipeline) (n : BufferNode) (body : Stmt) : Stmt :=
  let withClone := match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body
  match al.forest.parentOf? n.sym with
  | none =>
    let allocBox := al.physBoundsAtStore n.sym
    let allocDims : List DimExpr := (allocBox.zipIdx).map fun (iv, d) =>
      { bounds := iv, stride := none, foldFactor := (al.folded.dimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) }
    match al.forest.sharedSym? n.sym with
    | some sharedSym =>
      let origBox := (al.folded.rawBoundsAt n.storeAt n.sym).getD n.allocBounds
      .allocate sharedSym n.expr.storage n.elemSize allocDims (.cropBuffer n.sym sharedSym origBox withClone)
    | none => .allocate n.sym n.expr.storage n.elemSize allocDims withClone
  | some (parentSym, tr) =>
    let baseSym := emitBackingSymForAlias al parentSym
    let childBox := (al.folded.rawBoundsAt n.storeAt n.sym).getD n.allocBounds
    match tr.emitKind with
    | .cropOnly noCrop => if noCrop then .cloneBuffer n.sym baseSym withClone else .cropBuffer n.sym baseSym childBox withClone
    | .sliceView slices =>
      match al.forest.viewTmpSym? n.sym with
      | some tmpSym => .sliceBuffer tmpSym baseSym slices (.cropBuffer n.sym tmpSym childBox withClone)
      | none => .sliceBuffer n.sym baseSym slices withClone
    | .transposeView perm noCrop =>
      if noCrop then .transpose n.sym baseSym perm withClone
      else match al.forest.viewTmpSym? n.sym with
        | some tmpSym => .transpose tmpSym baseSym perm (.cropBuffer n.sym tmpSym childBox withClone)
        | none => .transpose n.sym baseSym perm withClone
    | .shiftedMakeBuffer offs inh =>
      let atCoords : List (Option Expr) := (childBox.zipIdx).map fun (iv, d) =>
        if inh.getD d false then none
        else let loD := iv.min.getD (.const 0); let offD := offs.getD d (.const 0); some (simpAddOff loD offD)
      let mbDims : List DimExpr := (childBox.zipIdx).map fun (iv, d) =>
        { bounds := iv, stride := none,
          foldFactor := if inh.getD d false then (al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none }
      .makeBuffer n.sym (some (.bufferAt baseSym atCoords)) (some n.elemSize) mbDims withClone

/-- Internal buffers owned at scope `r` that need an `allocate` declaration. -/
def scopeOwnedNodes (ap : AnalyzedPipeline) (r : LoopRef) : List BufferNode :=
  ap.nodes.filter fun n =>
    !n.isInput && !n.isOutput && !n.isConstant &&
    (ap.spec.findProducer? n.sym).isSome &&
    n.storeAt == r

/-- Wrap `body` in `cropBuffer` statements for all untiled internal buffers produced in `r`
    and stored strictly outside `r`, using Stage 3a slid production bounds `al.folded.curBoundsAt r`
    and skipping read-only external-input / constant-rooted aliases (`noCrop = true`). -/
def emitLoopCrops (al : AliasedPipeline) (r : LoopRef) (body : Stmt) : Stmt :=
  (loopCropNodes al.ap r).foldr (fun n acc =>
    if al.isExtReadOnlyRoot n.sym then acc
    else match al.folded.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body

/-- Whether a `step` expression is statically a positive integer constant. -/
def isStaticPosConst : Expr → Bool
  | .const k => k > 0
  | _ => false

/-- Partition a list of scope-item statements into `S` contiguous pipeline stages:
    each of stages `0 .. S - 2` holds one scope item, and stage `S - 1` holds the tail.
    Preserves topological order and flattens identically to `stmts` whenever `1 ≤ S`. -/
def partitionSyncStages (S : Nat) (stmts : List Stmt) : List (List Stmt) :=
  if S == 0 then []
  else ((stmts.take (S - 1)).map fun s => [s]) ++ [stmts.drop (S - 1)]

theorem partitionSyncStages_length {S : Nat} {stmts : List Stmt} (hPos : 1 ≤ S) (hLe : S ≤ stmts.length) :
    (partitionSyncStages S stmts).length = S := by
  unfold partitionSyncStages
  have hNe : (S == 0) = false := beq_false_of_ne (by omega)
  simp only [hNe, Bool.false_eq_true, ↓reduceIte, List.length_append, List.length_map, List.length_take,
    List.length_singleton]
  omega

theorem partitionSyncStages_flatten {S : Nat} {stmts : List Stmt} (hPos : 1 ≤ S) :
    (partitionSyncStages S stmts).flatten = stmts := by
  unfold partitionSyncStages
  have hNe : (S == 0) = false := beq_false_of_ne (by omega)
  simp only [hNe, Bool.false_eq_true, ↓reduceIte, List.flatten_append, List.flatten_singleton]
  have hSing : ∀ xs : List Stmt, (xs.map fun s => [s]).flatten = xs := fun xs => by
    induction xs with | nil => rfl | cons x r ih => simp [ih]
  rw [hSing, List.take_append_drop]

/-- Pointer expression `buffer_at(semSym, row, col)` for a 2D pipeline-stage semaphore table. -/
def semPtrExpr (semSym : Var) (row col : Expr) : Expr :=
  .bufferAt semSym [some row, some col]

/-- Wrap pipeline stage `s` (`0 ≤ s < S`) of a synchronized parallel loop with atomic
    `semaphore_wait` (including backpressure row `S` at stage `0`) and `semaphore_signal`
    (including backpressure row `S` at stage `S - 1`). -/
def emitSyncStage (semSym lv : Var) (lbMinE stepE : Expr) (S s : Nat) (stageStmts : List Stmt) : Stmt :=
  let kE := Expr.div (.sub (.var lv) lbMinE) stepE
  let waitArgs : List (Option Expr) :=
    if s == 0 then
      [some (semPtrExpr semSym (.const 0) (.sub kE (.const 1))), some (.const 1),
       some (semPtrExpr semSym (.const S) (.sub kE (.const S))), some (.const 1)]
    else
      [some (semPtrExpr semSym (.const s) (.sub kE (.const 1))), some (.const 1)]
  let sigArgs : List (Option Expr) :=
    if s + 1 == S then
      [some (semPtrExpr semSym (.const s) kE), some (.const 1),
       some (semPtrExpr semSym (.const S) kE), some (.const 1)]
    else
      [some (semPtrExpr semSym (.const s) kE), some (.const 1)]
  Stmt.mkBlock ([.check (.intrinsic .semaphoreWait waitArgs)] ++ stageStmts ++
    [.check (.intrinsic .semaphoreSignal sigArgs)])

/-- Allocate and initialize the 2D semaphore table `[0..S] × [-S..max(numItersM1, -1)]` around
    `loopStmt` when `sci.syncStages ≥ 2`; otherwise return `loopStmt` unchanged. -/
def emitSyncBuffers (sci : ScopeConcInfo) (sa : ScopeAnalysis) (sfi : ScopeFoldInfo)
    (loopStmt : Stmt) : Stmt :=
  if 2 ≤ sci.syncStages then
    match sci.semSym?, sci.semInitVar? with
    | some semSym, some initVar =>
      let S : Nat := sci.syncStages
      let lbMinE := sfi.loopBounds.min.getD (.const 0)
      let lbMaxE := sfi.loopBounds.max.getD (.const 0)
      let numItersM1 := Expr.div (.sub lbMaxE lbMinE) sa.step
      let colMax := Expr.max numItersM1 (.const (-1))
      let semDims : List DimExpr :=
        [ { bounds := ⟨some (.const 0), some (.const S)⟩, stride := none, foldFactor := none },
          { bounds := ⟨some (.const (-(S : Int))), some colMax⟩, stride := none, foldFactor := none } ]
      let initStageUnblocks : List Stmt := (List.range S).map fun (s : Nat) =>
        .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])
      let initBackpressure : List Stmt := (List.range S).map fun (j : Nat) =>
        .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])
      let initIterBody : Stmt := Stmt.mkBlock ((List.range (S + 1)).map fun (s : Nat) =>
        .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))
      let initLoop : Stmt := .loop initVar (.const 1) ⟨some (.const 0), some numItersM1⟩ (some (.const 1)) initIterBody
      .allocate semSym .stack (.const 1) semDims (Stmt.mkBlock (initStageUnblocks ++ initBackpressure ++ [initLoop, loopStmt]))
    | _, _ => loopStmt
  else loopStmt

/-- Recursively emit scope `r` (`0` = root, `r ≥ 1` = loop node) with fuel `fuel`. -/
def makeLoop (al : AliasedPipeline) : Nat → LoopRef → Stmt
  | 0, _ => .nop
  | fuel + 1, r =>
    let ap := al.ap
    let fp := al.folded
    let itemStmts := (ap.resolved.scopeItems r).map fun item =>
      match item with
      | .directFunc fid => match ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
      | .childLoop childRef => makeLoop al fuel childRef
    let ownedSorted := sortNodesByAliasDepth al.forest (scopeOwnedNodes ap r)
    if r == 0 then
      ownedSorted.foldr (emitBufferDecl al) (Stmt.mkBlock itemStmts)
    else
      match ap.findScope? r, fp.findScopeFold? r with
      | some sa, some sfi =>
        let sci? := fp.findScopeConc? r
        let body0 := match sci? with
          | some sci =>
            if 2 ≤ sci.syncStages then
              match sci.semSym? with
              | some semSym =>
                let stages := partitionSyncStages sci.syncStages itemStmts
                Stmt.mkBlock ((stages.zipIdx).map fun (stgs, s) =>
                  emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
              | none => Stmt.mkBlock itemStmts
            else Stmt.mkBlock itemStmts
          | none => Stmt.mkBlock itemStmts
        let body1 := ownedSorted.foldr (emitBufferDecl al) body0
        let tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
        let body2 := emitLoopCrops al r body1
        let body3 := (ap.resolved.loopCrops r).foldr (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body2
        let effMW := fp.effectiveMaxWorkersAt r
        let loopStmt : Stmt := .loop sa.loopVar effMW sfi.loopBounds (some sa.step) body3
        let withSync : Stmt := match sci? with
          | some sci => emitSyncBuffers sci sa sfi loopStmt
          | none => loopStmt
        let withOrigMin : Stmt := match sfi.origMinVar? with
          | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] withSync false false none
          | none => withSync
        if isStaticPosConst sa.step then withOrigMin else Stmt.mkBlock [.check (.lt (.const 0) sa.step), withOrigMin]
      | _, _ => ownedSorted.foldr (emitBufferDecl al) (Stmt.mkBlock itemStmts)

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
            | some ⟨some L, some R⟩ => [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ranges))]
            | _ => []
        let srcChecks : List Stmt := sf.inputs.flatMap fun sinp =>
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
          if sinp.orig.buffer ∈ ap.spec.inputs then
            let v := sinp.orig.buffer
            [.check (.or (boxIsEmptyExpr rawIn) (.and (.ne (.bufferAt v []) (.const 0)) (boxCoveredByExtBufExpr v rawIn)))]
          else match ap.spec.findBuffer? sinp.orig.buffer with
            | some b => match b.constant with | some cb => [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))] | none => []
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
          | some b => match b.constant with
            | some cb =>
              let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
              [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))]
            | none => []
          | none => []
    | _, _ => []
  if checks.isEmpty then body else Stmt.mkBlock (checks ++ [body])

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
    if checks.isEmpty then body else Stmt.mkBlock (checks ++ [body])

/-- Bind all constant buffers in `ap.constants` via a constant `letStmt`. -/
def defineConstants (ap : AnalyzedPipeline) (body : Stmt) : Stmt :=
  let bindings : List (Var × Expr) := ap.constants.filterMap fun b => b.constant.map fun cb => (b.sym, .constBuf cb)
  if bindings.isEmpty then body else .letStmt bindings body false true none

/-- Bind all hoisted call scalar expressions at root (adding `0` enforces integer type even
    for calls inside 0-iteration loops). -/
def defineHoistedScalars (ap : AnalyzedPipeline) (body : Stmt) : Stmt :=
  if ap.hoistedScalars.isEmpty then body else .letStmt (ap.hoistedScalars.map fun (v, e) => (v, .add e (.const 0))) body false false none

/-- Emit structural buffer checks (`non-null`, `rank`, `validateBuffer`) for external buffer `v`. -/
def checkBufferStmts (spec : PipelineSpec) (v : Var) : List Stmt :=
  match spec.findBuffer? v with
  | none => []
  | some b => [.check (.ne (.var v) (.const 0)), .check (.eq (.bufRank v) (.const b.dims.length)), .check (.validateBuffer v)]

/-- Emit `SatisfiesBufferConstraint` checks for external buffer `v` (`isOutput` toggles
    output non-self-aliasing check `foldFactor ≤ 0 ∨ extent ≤ foldFactor`). -/
def checkBufferConstraintStmts (spec : PipelineSpec) (v : Var) (isOutput : Bool) : List Stmt :=
  match spec.findBuffer? v with
  | none => []
  | some b =>
    let elemCheck := [Stmt.check (.eq (.bufElemSize v) b.elemSize)]
    let dimChecks := (b.dims.zipIdx).flatMap fun (de, d) =>
      let cMin := match de.bounds.min with | some e => [Stmt.check (.eq (.bufMin v d) e)] | none => []
      let cMax := match de.bounds.max with | some e => [Stmt.check (.eq (.bufMax v d) e)] | none => []
      let cStride := match de.stride with | some e => [Stmt.check (.orElse [.eq (.bufExtent v d) (.const 1), .eq (.bufStride v d) e])] | none => []
      let cFold := match de.foldFactor with | some e => [Stmt.check (.orElse [.eq (.bufExtent v d) (.const 1), .eq (.bufFoldFactor v d) e])] | none => []
      let cOutFold := if isOutput then [Stmt.check (.or (.le (.bufFoldFactor v d) (.const 0)) (.le (.bufExtent v d) (.bufFoldFactor v d)))] else []
      cMin ++ cMax ++ cStride ++ cFold ++ cOutFold
    elemCheck ++ dimChecks

/-- Wrap `body` with top-level user `spec.lets`. -/
def defineSpecLets (spec : PipelineSpec) (body : Stmt) : Stmt :=
  if spec.lets.isEmpty then body else .letStmt spec.lets body false false none

/-- Emit the raw (pre-in-place, pre-copy-lowering) imperative `Pipeline` from a Stage 3b
    `AliasedPipeline`. -/
def emitRawPipeline (al : AliasedPipeline) : Pipeline :=
  let ap := al.ap
  let spec := ap.spec
  let s0 := makeLoop al (spec.loops.size + 1) 0
  let s0' := emitExtOutAliasClones al s0
  let s0'' := emitAliasCropChecks al s0'
  let s1 := emitExtCopyCoverChecks ap s0''
  let s2 := addInputChecks ap s1
  let s3 := defineConstants ap s2
  let s4 := defineHoistedScalars ap s3
  let s5 := ap.sanitizer.defineReplacements s4
  let s6 := if spec.options.noChecks then s5 else
    let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
    let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
    let cs := cIn ++ cOut
    if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
  let s7 := defineSpecLets spec s6
  let s8 := if spec.options.noChecks then s7 else
    let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
    if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])
  { args := spec.args, inputs := spec.inputs, outputs := spec.outputs, body := s8 }

/-- Post-emission verified passes: in-place buffer reuse (`aliasInPlace`, skipped when
    `spec.options.noAliasBuffers = true`), copy lowering (`implementCopies`), Layer 6
    statement optimization (`optimizeStmt`), and parallel-loop closure wrapping
    (`wrapPipelineClosures`). -/
def optimizePipeline (spec : PipelineSpec) (startVarId : Nat) (pipe : Pipeline) : Pipeline :=
  let s1 := if spec.options.noAliasBuffers then pipe.body else aliasInPlace pipe.body
  let nextId := max startVarId (stmtMaxVarId s1 + 1)
  let s2 := implementCopies s1 nextId
  let s3 := optimizeStmt (pipe.args ++ pipe.inputs ++ pipe.outputs) pipe.outputs s2
  wrapPipelineClosures { pipe with body := s3 }

/-- Unchecked post-emission pipeline variant stripping all pure assertion checks via
    `removeChecks` after `optimizeStmt` (preserving semaphore and early-free checks). -/
def optimizePipelineNoChecks (spec : PipelineSpec) (startVarId : Nat) (pipe : Pipeline) : Pipeline :=
  let s1 := if spec.options.noAliasBuffers then pipe.body else aliasInPlace pipe.body
  let nextId := max startVarId (stmtMaxVarId s1 + 1)
  let s2 := implementCopies s1 nextId
  let s3 := optimizeStmt (pipe.args ++ pipe.inputs ++ pipe.outputs) pipe.outputs s2
  wrapPipelineClosures { pipe with body := removeChecks s3 }

/-- **Verified DAG-Based `build_pipeline`**:
    Stage 1 (`resolveSchedule`) → Stage 2 (`analyzePipeline`) → Stage 3a (`slideAndFold`) →
    Stage 3b (`aliasCopies`) → Stage 4 (`emitRawPipeline` → `aliasInPlace` → `implementCopies` →
    `optimizeStmt` → `wrapPipelineClosures`). -/
def buildPipeline (spec : PipelineSpec) : Except BuildError Pipeline := do
  let sched ← resolveSchedule spec
  let ap ← analyzePipeline spec sched
  let fp ← slideAndFold ap
  let al ← aliasCopies fp
  .ok (optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al))

/-- Unchecked `build_pipeline` variant (`buildPipelineNoChecks`) stripping pure assertion checks
    after full optimization; proven complete and sound under `FunctionalInputsSufficient`. -/
def buildPipelineNoChecks (spec : PipelineSpec) : Except BuildError Pipeline := do
  let sched ← resolveSchedule spec
  let ap ← analyzePipeline spec sched
  let fp ← slideAndFold ap
  let al ← aliasCopies fp
  .ok (optimizePipelineNoChecks spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al))

/-! ### `AllCallsInSpec` Preservation for `emitRawPipeline` -/

section AllCallsInSpec
variable {spec : PipelineSpec}

private theorem allCallsInSpecList_iff :
    ∀ {xs : List Stmt}, AllCallsInSpecList spec xs ↔ ∀ s ∈ xs, AllCallsInSpec spec s
  | [] => ⟨fun _ _ h => by simp at h, fun _ => trivial⟩
  | _ :: _ =>
    ⟨fun ⟨h1, h2⟩ _ h => by rcases List.mem_cons.mp h with rfl | hr; exact h1; exact allCallsInSpecList_iff.mp h2 _ hr,
     fun h => ⟨h _ List.mem_cons_self, allCallsInSpecList_iff.mpr fun s hs => h s (List.mem_cons_of_mem _ hs)⟩⟩

private theorem allCallsInSpec_foldr {α : Type _} {f : α → Stmt → Stmt} {xs : List α} {b : Stmt}
    (hf : ∀ a s, AllCallsInSpec spec s → AllCallsInSpec spec (f a s)) (hb : AllCallsInSpec spec b) :
    AllCallsInSpec spec (xs.foldr f b) := by
  induction xs with | nil => exact hb | cons a _ ih => exact hf a _ ih

theorem allCallsInSpec_mkBlock {xs : List Stmt} (h : ∀ s ∈ xs, AllCallsInSpec spec s) :
    AllCallsInSpec spec (Stmt.mkBlock xs) := by
  unfold Stmt.mkBlock; dsimp only
  suffices ∀ flat : List Stmt, (∀ s ∈ flat, AllCallsInSpec spec s) →
      AllCallsInSpec spec (match flat with | [] => .nop | [s] => s | xs => .block xs) by
    refine this _ fun s hs => ?_
    rw [List.mem_flatMap] at hs; rcases hs with ⟨x, hx, hmem⟩; have hxC := h x hx
    cases x with
    | nop => simp at hmem
    | block _ => exact allCallsInSpecList_iff.mp hxC s hmem
    | _ => simp only [List.mem_singleton] at hmem; subst hmem; exact hxC
  rintro (_ | ⟨a, _ | ⟨b, bs⟩⟩) hFlat
  · trivial
  · exact hFlat a List.mem_cons_self
  · exact allCallsInSpecList_iff.mpr hFlat

private theorem allCallsInSpec_wrapChecks {cs : List Stmt} {b : Stmt}
    (hC : ∀ c ∈ cs, AllCallsInSpec spec c) (hb : AllCallsInSpec spec b) :
    AllCallsInSpec spec (if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) := by
  split; · exact hb
  exact allCallsInSpec_mkBlock fun s hs => by
    simp only [List.mem_append, List.mem_singleton] at hs; rcases hs with h1 | rfl; exact hC s h1; exact hb

private theorem allCallsInSpec_optChecks {p : Bool} {cs : List Stmt} {b : Stmt}
    (hC : ∀ c ∈ cs, AllCallsInSpec spec c) (hb : AllCallsInSpec spec b) :
    AllCallsInSpec spec (if p then b else if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) := by
  split; · exact hb
  exact allCallsInSpec_wrapChecks hC hb

private theorem allCallsInSpec_ifLet {p : Bool} {ls : List (Var × Expr)} {b : Stmt}
    {i1 i2 : Bool} {m : Option Nat} (hb : AllCallsInSpec spec b) :
    AllCallsInSpec spec (if p then b else .letStmt ls b i1 i2 m) := by split <;> exact hb

local macro "crush_checks" h:ident : tactic =>
  `(tactic| (
    revert $h:ident; intro h__
    repeat (
      (try dsimp only at h__)
      first
        | trivial | (exfalso; exact List.not_mem_nil h__)
        | (rw [List.mem_append] at h__; rcases h__ with h__ | h__)
        | (rw [List.mem_flatMap] at h__; rcases h__ with ⟨_, _, h__⟩)
        | (rw [List.mem_map] at h__; rcases h__ with ⟨_, _, h__⟩; rw [← h__]; try dsimp only; trivial)
        | (rw [List.mem_cons] at h__; rcases h__ with h__ | h__; rw [h__]; try dsimp only; trivial)
        | split at h__)))

section
variable {al : AliasedPipeline}

theorem allCallsInSpec_emitCopyEdge {copyOp : Option CopyOpId} {o : FuncOutput}
    {sinp : SanitizedFuncInput} {padSym? : Option Var} :
    AllCallsInSpec spec (emitCopyEdge al copyOp o sinp padSym?) := by
  unfold emitCopyEdge; dsimp only; split <;> split <;> split <;> trivial

theorem allCallsInSpec_emitFunc (hal : AliasedValid spec al)
    {sf : SanitizedFunc} (hsf : sf ∈ al.ap.sanFuncs) : AllCallsInSpec spec (emitFunc al sf) := by
  unfold emitFunc
  cases hk : sf.orig.kind with
  | call _ scalars _ => exact ⟨sf.orig, (hal.folded_valid.base_valid.sanFuncs_props sf hsf).orig_mem, scalars, hk⟩
  | copy _ _ =>
    dsimp only; split <;> try trivial
    split
    · split <;> first | exact allCallsInSpec_emitCopyEdge | trivial
    · exact allCallsInSpec_mkBlock fun s hs => by
        rw [List.mem_filterMap] at hs; rcases hs with ⟨_, _, hEq⟩
        split at hEq; · cases hEq
        simp only [Option.some.injEq] at hEq; subst hEq; exact allCallsInSpec_emitCopyEdge

theorem allCallsInSpec_emitBufferDecl {n : BufferNode} {body : Stmt}
    (h : AllCallsInSpec spec body) : AllCallsInSpec spec (emitBufferDecl al n body) := by
  have hC : AllCallsInSpec spec (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) := by
    cases n.uncroppedSym <;> exact h
  unfold emitBufferDecl; dsimp only; repeat first | exact hC | split

theorem allCallsInSpec_emitLoopCrops {r : LoopRef} {body : Stmt}
    (h : AllCallsInSpec spec body) : AllCallsInSpec spec (emitLoopCrops al r body) := by
  unfold emitLoopCrops; exact allCallsInSpec_foldr (fun _ _ hs => by repeat first | exact hs | split) h

theorem allCallsInSpec_emitSyncStage {semSym lv : Var} {lbMinE stepE : Expr} {S s : Nat}
    {stageStmts : List Stmt} (h : ∀ st ∈ stageStmts, AllCallsInSpec spec st) :
    AllCallsInSpec spec (emitSyncStage semSym lv lbMinE stepE S s stageStmts) := by
  unfold emitSyncStage; refine allCallsInSpec_mkBlock fun st hst => ?_
  simp only [List.mem_append, List.mem_singleton] at hst
  rcases hst with (rfl | hm) | rfl
  · trivial
  · exact h st hm
  · trivial

theorem allCallsInSpec_emitSyncBuffers {sci : ScopeConcInfo} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {loopStmt : Stmt} (h : AllCallsInSpec spec loopStmt) :
    AllCallsInSpec spec (emitSyncBuffers sci sa sfi loopStmt) := by
  unfold emitSyncBuffers; dsimp only
  split; swap; · exact h
  cases sci.semSym? <;> try exact h
  cases sci.semInitVar? <;> try exact h
  refine allCallsInSpec_mkBlock fun st hst => ?_
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with (hm | hm) | (rfl | rfl)
  · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩; trivial
  · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩; trivial
  · exact allCallsInSpec_mkBlock fun st' h' => by rcases List.mem_map.mp h' with ⟨_, _, rfl⟩; trivial
  · exact h

theorem allCallsInSpec_makeLoop (hal : AliasedValid spec al) :
    ∀ (fuel : Nat) (r : LoopRef), AllCallsInSpec spec (makeLoop al fuel r)
  | 0, _ => trivial
  | fuel + 1, r => by
    unfold makeLoop; dsimp only
    set itemStmts := (al.ap.resolved.scopeItems r).map fun item => match item with
      | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
      | .childLoop childRef => makeLoop al fuel childRef
    have hItems : ∀ s ∈ itemStmts, AllCallsInSpec spec s := by
      intro s hs; rw [List.mem_map] at hs; rcases hs with ⟨item, _, rfl⟩
      cases item with
      | directFunc fid =>
        dsimp only
        cases hsf : al.ap.findSanFunc? fid with
        | none => trivial
        | some sf => exact allCallsInSpec_emitFunc hal (List.mem_of_find?_eq_some hsf)
      | childLoop childRef => exact allCallsInSpec_makeLoop hal fuel childRef
    have hMkB0 : AllCallsInSpec spec (Stmt.mkBlock itemStmts) := allCallsInSpec_mkBlock hItems
    split; · exact allCallsInSpec_foldr (fun _ _ => allCallsInSpec_emitBufferDecl) hMkB0
    split; swap; · exact allCallsInSpec_foldr (fun _ _ => allCallsInSpec_emitBufferDecl) hMkB0
    rename_i sa sfi _ _
    set body0 := match al.folded.findScopeConc? r with
      | some sci => if 2 ≤ sci.syncStages then match sci.semSym? with
          | some semSym => Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
              emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
          | none => Stmt.mkBlock itemStmts else Stmt.mkBlock itemStmts
      | none => Stmt.mkBlock itemStmts
    have hBody0 : AllCallsInSpec spec body0 := by
      dsimp only [body0]
      cases al.folded.findScopeConc? r with
      | none => exact hMkB0
      | some sci =>
        dsimp only; split; swap; · exact hMkB0
        cases sci.semSym? with
        | none => exact hMkB0
        | some semSym =>
          refine allCallsInSpec_mkBlock fun st hst => ?_
          rcases List.mem_map.mp hst with ⟨⟨stgs, s⟩, hm, rfl⟩
          refine allCallsInSpec_emitSyncStage fun u hu => hItems u ?_
          have hMemStgs : stgs ∈ partitionSyncStages sci.syncStages itemStmts := by
            obtain ⟨idx, hidx, hEq⟩ := List.getElem_of_mem hm
            rw [List.getElem_zipIdx] at hEq
            have hFst := congrArg Prod.fst hEq; dsimp only at hFst
            rw [← hFst]; exact List.getElem_mem (by simpa using hidx)
          have hFlat : u ∈ (partitionSyncStages sci.syncStages itemStmts).flatten := List.mem_flatten.mpr ⟨stgs, hMemStgs, hu⟩
          rwa [partitionSyncStages_flatten (by omega)] at hFlat
    set body1 := (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) body0
    have hB1 : AllCallsInSpec spec body1 := allCallsInSpec_foldr (fun _ _ => allCallsInSpec_emitBufferDecl) hBody0
    set loopStmt : Stmt := .loop sa.loopVar (al.folded.effectiveMaxWorkersAt r) sfi.loopBounds (some sa.step)
      ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc => .cropDim buf buf dim
        ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) (emitLoopCrops al r body1))
    have hLoop : AllCallsInSpec spec loopStmt := allCallsInSpec_foldr (fun _ _ hs => hs) (allCallsInSpec_emitLoopCrops hB1)
    set withSync : Stmt := match al.folded.findScopeConc? r with | some sci => emitSyncBuffers sci sa sfi loopStmt | none => loopStmt
    have hSync : AllCallsInSpec spec withSync := by
      dsimp only [withSync]; cases al.folded.findScopeConc? r with | none => exact hLoop | some sci => exact allCallsInSpec_emitSyncBuffers hLoop
    have hW : AllCallsInSpec spec (match sfi.origMinVar? with
        | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] withSync false false none | none => withSync) := by
      cases sfi.origMinVar? <;> exact hSync
    split
    · exact hW
    · exact allCallsInSpec_mkBlock fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        rcases hs with rfl | rfl; · trivial
        exact hW

theorem emitRawPipeline_allCallsInSpec (hal : AliasedValid spec al) :
    AllCallsInSpec spec (emitRawPipeline al).body := by
  unfold emitRawPipeline; dsimp only
  refine allCallsInSpec_optChecks (fun c hc => ?_) ?_
  · unfold checkBufferStmts at hc; crush_checks hc
  unfold defineSpecLets; refine allCallsInSpec_ifLet ?_
  refine allCallsInSpec_optChecks (fun c hc => ?_) ?_
  · unfold checkBufferConstraintStmts at hc; crush_checks hc
  unfold Sanitizer.defineReplacements defineHoistedScalars defineConstants; dsimp only
  refine allCallsInSpec_ifLet (allCallsInSpec_ifLet (allCallsInSpec_ifLet ?_))
  unfold addInputChecks; refine allCallsInSpec_optChecks (fun c hc => ?_) ?_
  · crush_checks hc
  unfold emitExtCopyCoverChecks; dsimp only; refine allCallsInSpec_wrapChecks (fun c hc => ?_) ?_
  · crush_checks hc
  unfold emitAliasCropChecks; dsimp only; refine allCallsInSpec_wrapChecks (fun c hc => ?_) ?_
  · crush_checks hc
  unfold emitExtOutAliasClones
  exact allCallsInSpec_foldr (fun _ _ hs => by dsimp only; split <;> exact hs) (allCallsInSpec_makeLoop hal _ 0)

end
end AllCallsInSpec

/-! ### `Stmt.mkBlock` & `EvalStmts` Structural Lemmas -/

section EvalMkBlock
variable {rtEnv : RuntimeOpEnv} {env : Env}

theorem evalStmts_append_iff :
    ∀ {xs ys : List Stmt} {st : RuntimeState} {out : EvalOutcome},
      EvalStmts rtEnv env st (xs ++ ys) out ↔
      (∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmts rtEnv env st₁ ys out) ∨
      (∃ c st₁, out = .failed c st₁ ∧ EvalStmts rtEnv env st xs (.failed c st₁))
  | [], _, st, _ => ⟨fun h => Or.inl ⟨st, .nil env st, h⟩, by rintro (⟨_, h1, h2⟩ | ⟨_, _, _, h1⟩) <;> cases h1; exact h2⟩
  | _ :: rest, ys, _, _ =>
    ⟨fun h => by cases h with
       | cons_ok hx hr =>
         rcases (evalStmts_append_iff (xs := rest) (ys := ys)).mp hr with ⟨st₂, h1, h2⟩ | ⟨c, st₂, rfl, h1⟩
         · exact Or.inl ⟨st₂, .cons_ok hx h1, h2⟩
         · exact Or.inr ⟨c, st₂, rfl, .cons_ok hx h1⟩
       | cons_fail hx => exact Or.inr ⟨_, _, rfl, .cons_fail hx⟩,
     by rintro (⟨st₂, h1, h2⟩ | ⟨c, st₂, rfl, h1⟩)
        · cases h1 with | cons_ok hx hr => exact .cons_ok hx (evalStmts_append_iff.mpr (Or.inl ⟨st₂, hr, h2⟩))
        · cases h1 with
          | cons_ok hx hr => exact .cons_ok hx (evalStmts_append_iff.mpr (Or.inr ⟨c, st₂, rfl, hr⟩))
          | cons_fail hx => exact .cons_fail hx⟩

theorem evalStmts_singleton_iff {s : Stmt} {st : RuntimeState} {out : EvalOutcome} :
    EvalStmts rtEnv env st [s] out ↔ EvalStmt rtEnv env st s out :=
  ⟨fun h => by cases h with | cons_ok hs hn => cases hn; exact hs | cons_fail hs => exact hs,
   fun h => match out, h with | .ok st₁, h => .cons_ok h (.nil env st₁) | .failed _ _, h => .cons_fail h⟩

theorem evalStmts_flatMap_mkBlock_iff :
    ∀ {xs : List Stmt} {st : RuntimeState} {out : EvalOutcome},
      EvalStmts rtEnv env st (xs.flatMap fun s => match s with | .nop => [] | .block ys => ys | other => [other]) out ↔
      EvalStmts rtEnv env st xs out
  | [], _, _ => by simp
  | x :: _, st, _ => by
    simp only [List.flatMap_cons, evalStmts_append_iff]
    have hHead : ∀ o', EvalStmts rtEnv env st (match x with | .nop => [] | .block ys => ys | other => [other]) o' ↔
        EvalStmt rtEnv env st x o' := fun o' => by
      cases x with
      | nop => exact ⟨fun h => by cases h; exact .nop env st, fun h => by cases h; exact .nil env st⟩
      | block _ => exact ⟨.block, fun h => by cases h with | block hb => exact hb⟩
      | _ => exact evalStmts_singleton_iff
    exact ⟨by rintro (⟨_, h1, h2⟩ | ⟨_, _, rfl, h1⟩)
              · exact .cons_ok ((hHead _).mp h1) (evalStmts_flatMap_mkBlock_iff.mp h2)
              · exact .cons_fail ((hHead _).mp h1),
           fun h => by cases h with
              | cons_ok hx hr => exact Or.inl ⟨_, (hHead _).mpr hx, evalStmts_flatMap_mkBlock_iff.mpr hr⟩
              | cons_fail hx => exact Or.inr ⟨_, _, rfl, (hHead _).mpr hx⟩⟩

/-- Exact operational equivalence of `Stmt.mkBlock xs` and `EvalStmts ... xs`. -/
theorem evalStmt_mkBlock_iff {xs : List Stmt} {st : RuntimeState} {out : EvalOutcome} :
    EvalStmt rtEnv env st (Stmt.mkBlock xs) out ↔ EvalStmts rtEnv env st xs out := by
  unfold Stmt.mkBlock
  refine (?_ : ∀ flat, EvalStmt rtEnv env st (match flat with | [] => .nop | [s] => s | xs => .block xs) out ↔
      EvalStmts rtEnv env st flat out) _ |>.trans evalStmts_flatMap_mkBlock_iff
  rintro (_ | ⟨_, _ | ⟨_, _⟩⟩)
  · exact ⟨fun h => by cases h; exact .nil env st, fun h => by cases h; exact .nop env st⟩
  · exact evalStmts_singleton_iff.symm
  · exact ⟨fun h => by cases h with | block hb => exact hb, .block⟩

theorem evalStmt_mkBlock_ok_append_iff {xs ys : List Stmt} {st st' : RuntimeState} :
    EvalStmt rtEnv env st (Stmt.mkBlock (xs ++ ys)) (.ok st') ↔
    ∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmts rtEnv env st₁ ys (.ok st') := by
  rw [evalStmt_mkBlock_iff, evalStmts_append_iff]; simp

theorem evalStmt_mkBlock_ok_snoc_iff {xs : List Stmt} {body : Stmt} {st st' : RuntimeState} :
    EvalStmt rtEnv env st (Stmt.mkBlock (xs ++ [body])) (.ok st') ↔
    ∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmt rtEnv env st₁ body (.ok st') := by
  rw [evalStmt_mkBlock_ok_append_iff]; simp only [evalStmts_singleton_iff]

end EvalMkBlock

section EvalValidMkBlock
variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {env : Env}

theorem evalStmtsValid_append_ok :
    ∀ {xs ys : List Stmt} {st st₁ st' : RuntimeState},
      EvalStmtsValid opEnv spec rtEnv env st xs (.ok st₁) →
      EvalStmtsValid opEnv spec rtEnv env st₁ ys (.ok st') →
      EvalStmtsValid opEnv spec rtEnv env st (xs ++ ys) (.ok st')
  | [], _, _, _, _, h1, h2 => by cases h1; exact h2
  | _ :: _, _, _, _, _, h1, h2 => by cases h1 with | cons_ok hx hr => exact .cons_ok hx (evalStmtsValid_append_ok hr h2)

theorem evalStmtsValid_singleton_ok {s : Stmt} {st st' : RuntimeState}
    (h : EvalStmtValid opEnv spec rtEnv env st s (.ok st')) :
    EvalStmtsValid opEnv spec rtEnv env st [s] (.ok st') := .cons_ok h (.nil env st')

theorem evalStmtsValid_flatMap_mkBlock_ok :
    ∀ {xs : List Stmt} {st st' : RuntimeState},
      EvalStmtsValid opEnv spec rtEnv env st xs (.ok st') →
      EvalStmtsValid opEnv spec rtEnv env st
        (xs.flatMap fun s => match s with | .nop => [] | .block ys => ys | other => [other]) (.ok st')
  | [], st, _, h => by cases h; exact .nil env st
  | x :: _, st, _, h => by
    cases h with | cons_ok hx hr =>
      simp only [List.flatMap_cons]; refine evalStmtsValid_append_ok ?_ (evalStmtsValid_flatMap_mkBlock_ok hr)
      cases x with
      | nop => cases hx; exact .nil env st
      | block _ => cases hx with | block hb => exact hb
      | _ => exact evalStmtsValid_singleton_ok hx

theorem evalStmtValid_mkBlock_ok {xs : List Stmt} {st st' : RuntimeState}
    (h : EvalStmtsValid opEnv spec rtEnv env st xs (.ok st')) :
    EvalStmtValid opEnv spec rtEnv env st (Stmt.mkBlock xs) (.ok st') := by
  unfold Stmt.mkBlock; have hf := evalStmtsValid_flatMap_mkBlock_ok h
  generalize xs.flatMap _ = flat at hf ⊢
  rcases flat with _ | ⟨_, _ | ⟨_, _⟩⟩
  · cases hf; exact .nop env st
  · cases hf with | cons_ok ha hn => cases hn; exact ha
  · exact .block hf

theorem evalStmtValid_mkBlock_ok_snoc {xs : List Stmt} {body : Stmt} {st st₁ st' : RuntimeState}
    (h1 : EvalStmtsValid opEnv spec rtEnv env st xs (.ok st₁))
    (h2 : EvalStmtValid opEnv spec rtEnv env st₁ body (.ok st')) :
    EvalStmtValid opEnv spec rtEnv env st (Stmt.mkBlock (xs ++ [body])) (.ok st') :=
  evalStmtValid_mkBlock_ok (evalStmtsValid_append_ok h1 (evalStmtsValid_singleton_ok h2))

end EvalValidMkBlock

/-! ### Exact Evaluation Lemmas for Emitted Check Expressions -/

theorem evalExpr_ofBool_truthy (b : Bool) : (RuntimeVal.int (ofBool b)).isTruthy = b := by cases b <;> rfl
theorem toBool_ofBool (b : Bool) : toBool (ofBool b) = b := by cases b <;> rfl

section EvalCheckExprs
variable {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st : RuntimeState}

theorem evalExpr_of_evalPureInt {e : Expr} {n : Int}
    (hp : isPureExpr e = true) (h : evalPureInt fnEnv env e = .ok n) :
    evalExpr fnEnv td env st e = .ok (.int n, st) :=
  evalIntExpr_eq_ok_iff.mp ((evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st) hp).mpr ⟨h, rfl⟩)

theorem evalExpr_binOp_int {op : BinOp} {a b : Expr} {x y : Int}
    (ha : evalExpr fnEnv td env st a = .ok (.int x, st)) (hb : evalExpr fnEnv td env st b = .ok (.int y, st)) :
    evalExpr fnEnv td env st (.binOp op a b) = .ok (.int (evalIntBinOp op x y), st) := by
  simp [evalExpr, bind, Except.bind, ha, hb, evalBinOp]

theorem evalExpr_and_bool {a b : Expr} {ba bb : Bool}
    (ha : evalExpr fnEnv td env st a = .ok (.int (ofBool ba), st))
    (hb : evalExpr fnEnv td env st b = .ok (.int (ofBool bb), st)) :
    evalExpr fnEnv td env st (.and a b) = .ok (.int (ofBool (ba && bb)), st) := by
  simpa [Expr.and, evalIntBinOp, toBool_ofBool] using evalExpr_binOp_int (op := .and) ha hb

theorem evalExpr_or_bool {a b : Expr} {ba bb : Bool}
    (ha : evalExpr fnEnv td env st a = .ok (.int (ofBool ba), st))
    (hb : evalExpr fnEnv td env st b = .ok (.int (ofBool bb), st)) :
    evalExpr fnEnv td env st (.or a b) = .ok (.int (ofBool (ba || bb)), st) := by
  simpa [Expr.or, evalIntBinOp, toBool_ofBool] using evalExpr_binOp_int (op := .or) ha hb

private theorem evalExpr_le_int {a b : Expr} {x y : Int}
    (ha : evalExpr fnEnv td env st a = .ok (.int x, st)) (hb : evalExpr fnEnv td env st b = .ok (.int y, st)) :
    evalExpr fnEnv td env st (.le a b) = .ok (.int (ofBool (decide (x ≤ y))), st) := by
  simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) ha hb

private theorem evalExpr_lt_int {a b : Expr} {x y : Int}
    (ha : evalExpr fnEnv td env st a = .ok (.int x, st)) (hb : evalExpr fnEnv td env st b = .ok (.int y, st)) :
    evalExpr fnEnv td env st (.lt a b) = .ok (.int (ofBool (decide (x < y))), st) := by
  simpa [Expr.lt, evalIntBinOp] using evalExpr_binOp_int (op := .lt) ha hb

theorem evalExpr_exprAll :
    ∀ {es : List Expr} {ps : List Bool}, es.length = ps.length →
      (∀ (i : Nat) (e : Expr) (b : Bool), es[i]? = some e → ps[i]? = some b →
        evalExpr fnEnv td env st e = .ok (.int (ofBool b), st)) →
      evalExpr fnEnv td env st (exprAll es) = .ok (.int (ofBool (ps.all id)), st)
  | [], [], _, _ => by simp [exprAll, evalExpr, ofBool]
  | [], _ :: _, h, _ | _ :: _, [], h, _ => by simp at h
  | _ :: _, _ :: _, hlen, h => by
    simpa [exprAll, List.foldr_cons, List.all_cons] using
      evalExpr_and_bool (h 0 _ _ rfl rfl) (evalExpr_exprAll (by simpa using hlen) (fun i => h (i + 1)))

theorem evalExpr_exprAny :
    ∀ {es : List Expr} {ps : List Bool}, es.length = ps.length →
      (∀ (i : Nat) (e : Expr) (b : Bool), es[i]? = some e → ps[i]? = some b →
        evalExpr fnEnv td env st e = .ok (.int (ofBool b), st)) →
      evalExpr fnEnv td env st (exprAny es) = .ok (.int (ofBool (ps.any id)), st)
  | [], [], _, _ => by simp [exprAny, evalExpr, ofBool]
  | [], _ :: _, h, _ | _ :: _, [], h, _ => by simp at h
  | _ :: _, _ :: _, hlen, h => by
    simpa [exprAny, List.foldr_cons, List.any_cons] using
      evalExpr_or_bool (h 0 _ _ rfl rfl) (evalExpr_exprAny (by simpa using hlen) (fun i => h (i + 1)))

private theorem evalExpr_exprAll_map_idx {α β : Type _} {f : α → Expr} :
    ∀ {P : Nat → β → Prop} {xs : List α} {ys : List β}, xs.length = ys.length →
      (∀ (i : Nat) x y, xs[i]? = some x → ys[i]? = some y →
        ∃ b : Bool, evalExpr fnEnv td env st (f x) = .ok (.int (ofBool b), st) ∧ (b = true ↔ P i y)) →
      ∃ b : Bool, evalExpr fnEnv td env st (exprAll (xs.map f)) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∀ (i : Nat) y, ys[i]? = some y → P i y)
  | _, [], [], _, _ => ⟨true, by simp [exprAll, evalExpr, ofBool], by simp⟩
  | _, [], _ :: _, h, _ | _, _ :: _, [], h, _ => by simp at h
  | P, x :: _, y :: _, hlen, h => by
    obtain ⟨b0, he0, hp0⟩ := h 0 x y rfl rfl
    obtain ⟨br, her, hpr⟩ := evalExpr_exprAll_map_idx (P := fun i => P (i + 1)) (by simpa using hlen) (fun i => h (i + 1))
    refine ⟨b0 && br, by simpa [exprAll, List.map_cons, List.foldr_cons] using evalExpr_and_bool he0 her, ?_⟩
    simp only [Bool.and_eq_true, hp0, hpr]
    exact ⟨fun ⟨h0, hr⟩ i y' hy => by cases i with | zero => simp_all | succ i => exact hr i y' hy,
           fun hall => ⟨hall 0 y rfl, fun i => hall (i + 1)⟩⟩

private theorem evalExpr_exprAny_map_idx {α β : Type _} {f : α → Expr} :
    ∀ {P : Nat → β → Prop} {xs : List α} {ys : List β}, xs.length = ys.length →
      (∀ (i : Nat) x y, xs[i]? = some x → ys[i]? = some y →
        ∃ b : Bool, evalExpr fnEnv td env st (f x) = .ok (.int (ofBool b), st) ∧ (b = true ↔ P i y)) →
      ∃ b : Bool, evalExpr fnEnv td env st (exprAny (xs.map f)) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∃ (i : Nat) (y : β), ys[i]? = some y ∧ P i y)
  | _, [], [], _, _ => ⟨false, by simp [exprAny, evalExpr, ofBool], by simp⟩
  | _, [], _ :: _, h, _ | _, _ :: _, [], h, _ => by simp at h
  | P, x :: _, y :: _, hlen, h => by
    obtain ⟨b0, he0, hp0⟩ := h 0 x y rfl rfl
    obtain ⟨br, her, hpr⟩ := evalExpr_exprAny_map_idx (P := fun i => P (i + 1)) (by simpa using hlen) (fun i => h (i + 1))
    refine ⟨b0 || br, by simpa [exprAny, List.map_cons, List.foldr_cons] using evalExpr_or_bool he0 her, ?_⟩
    simp only [Bool.or_eq_true, hp0, hpr]
    exact ⟨by rintro (h0 | ⟨i, y', hy, hp⟩) <;> [exact ⟨0, y, rfl, h0⟩; exact ⟨i + 1, y', hy, hp⟩],
           fun ⟨i, y', hy, hp⟩ => by cases i with | zero => simp_all | succ i => exact Or.inr ⟨i, y', hy, hp⟩⟩

private theorem evalExpr_optCmp {eOpt : Option Expr} {vOpt : Option Int}
    (hSafe : ∀ e, eOpt = some e → isPureExpr e = true) (hEv : OptEndpointEval fnEnv env eOpt vOpt)
    (cmpE : Expr → Expr) (cmpP : Int → Prop) [DecidablePred cmpP] (dflt : Bool)
    (hCmp : ∀ e v, evalExpr fnEnv td env st e = .ok (.int v, st) →
      evalExpr fnEnv td env st (cmpE e) = .ok (.int (ofBool (decide (cmpP v))), st)) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (match (generalizing := false) eOpt with | some e => cmpE e | none => .const (ofBool dflt)) =
        .ok (.int (ofBool b), st) ∧
      (b = true ↔ match (generalizing := false) vOpt with | some v => cmpP v | none => dflt = true) := by
  cases eOpt <;> cases vOpt <;> simp only [OptEndpointEval] at hEv
  · exact ⟨dflt, by simp [evalExpr], Iff.rfl⟩
  · exact ⟨decide (cmpP _), hCmp _ _ (evalExpr_of_evalPureInt (hSafe _ rfl) hEv), by simp⟩

theorem evalExpr_intervalEmptyGuardExpr {iv : IntervalExpr} {oi : Option Int × Option Int}
    (hSafe : IntervalSafe (fun _ => True) iv) (hEv : evalPureInterval fnEnv env iv = .ok oi) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (intervalEmptyGuardExpr iv) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) := by
  rcases oi with ⟨lo?, hi?⟩; obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv lo? hi?).mp hEv
  unfold intervalEmptyGuardExpr
  cases hm : iv.min <;> cases lo? <;> simp only [hm, OptEndpointEval] at hLo
  · exact ⟨false, by cases iv.max <;> simp [evalExpr, ofBool], by simp⟩
  · cases hM : iv.max <;> cases hi? <;> simp only [hM, OptEndpointEval] at hHi
    · exact ⟨false, by simp [evalExpr, ofBool], by simp⟩
    · exact ⟨decide (_ < _), evalExpr_lt_int (evalExpr_of_evalPureInt (hSafe.2 _ hM).1 hHi)
        (evalExpr_of_evalPureInt (hSafe.1 _ hm).1 hLo), by simp⟩

theorem evalExpr_boxIsEmptyExpr :
    ∀ {box : BoxExpr} {eBox : List (Option Int × Option Int)},
      BoxSafe (fun _ => True) box → evalPureBox fnEnv env box = .ok eBox →
      ∃ b : Bool,
        evalExpr fnEnv td env st (boxIsEmptyExpr box) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∃ (d : Nat) (lo hi : Int), eBox[d]? = some (some lo, some hi) ∧ hi < lo) := by
  intro box eBox hSafe hEv; obtain ⟨hlen, hget⟩ := evalPureBox_eq_ok_iff.mp hEv
  obtain ⟨b, he, hiff⟩ := evalExpr_exprAny_map_idx (f := intervalEmptyGuardExpr)
    (P := fun _ oi => ∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) hlen.symm fun d iv oi hiv hoi =>
      evalExpr_intervalEmptyGuardExpr (hSafe iv (List.mem_of_getElem? hiv)) (hget d iv oi hiv hoi)
  refine ⟨b, by simpa [boxIsEmptyExpr, exprAny, List.foldr_map] using he, hiff.trans ⟨?_, ?_⟩⟩
  · rintro ⟨d, ⟨_, _⟩, hd, lo, hi, rfl, rfl, hlt⟩; exact ⟨d, lo, hi, hd, hlt⟩
  · rintro ⟨d, lo, hi, hd, hlt⟩; exact ⟨d, (some lo, some hi), hd, lo, hi, rfl, rfl, hlt⟩

theorem evalExpr_pointCoveredByIntervalsExpr {xE : Expr} {x : Int}
    (hx : evalExpr fnEnv td env st xE = .ok (.int x, st)) :
    ∀ {ivs : List (Expr × Expr)} {evalIvs : List (Int × Int)}, ivs.length = evalIvs.length →
      (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
        evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧ evalExpr fnEnv td env st p.2 = .ok (.int q.2, st)) →
      ∃ b : Bool,
        evalExpr fnEnv td env st (pointCoveredByIntervalsExpr xE ivs) = .ok (.int (ofBool b), st) ∧
        (b = true ↔ ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2) := by
  intro ivs evalIvs hlen hEv
  obtain ⟨b, he, hiff⟩ := evalExpr_exprAny_map_idx
    (f := fun (a, b) => Expr.and (.le a xE) (.le xE b)) (P := fun _ q => q.1 ≤ x ∧ x ≤ q.2) hlen fun i p q hp hq => by
      obtain ⟨ha, hb⟩ := hEv i p q hp hq
      exact ⟨decide (q.1 ≤ x) && decide (x ≤ q.2), evalExpr_and_bool (evalExpr_le_int ha hx) (evalExpr_le_int hx hb), by simp⟩
  refine ⟨b, he, hiff.trans ⟨fun ⟨_, q, hq, h⟩ => ⟨q, List.mem_of_getElem? hq, h⟩, fun ⟨q, hq, h⟩ => ?_⟩⟩
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hq; exact ⟨i, evalIvs[i], List.getElem?_eq_getElem hi, h⟩

/-- **Exact Soundness and Completeness of `finiteIntervalCoverCheck` on `ℤ`**:
    evaluates to `1` iff every integer `x ∈ [vL, vR]` lies in some `[q.1, q.2] ∈ evalIvs`. -/
theorem evalExpr_finiteIntervalCoverCheck {L R : Expr} {vL vR : Int}
    {ivs : List (Expr × Expr)} {evalIvs : List (Int × Int)}
    (hL : evalExpr fnEnv td env st L = .ok (.int vL, st)) (hR : evalExpr fnEnv td env st R = .ok (.int vR, st))
    (hLen : ivs.length = evalIvs.length)
    (hEv : ∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
      evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧ evalExpr fnEnv td env st p.2 = .ok (.int q.2, st)) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (finiteIntervalCoverCheck L R ivs) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∀ x : Int, vL ≤ x → x ≤ vR → ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2) := by
  obtain ⟨bCovL, hCovL, hIffL⟩ := evalExpr_pointCoveredByIntervalsExpr hL hLen hEv
  obtain ⟨bSuccs, hSuccs, hIffSuccs⟩ := evalExpr_exprAll_map_idx
    (f := fun (_, bE) => .or (.le R bE) (.or (.lt bE L) (pointCoveredByIntervalsExpr (.add bE (.const 1)) ivs)))
    (P := fun _ q => vR ≤ q.2 ∨ q.2 < vL ∨ ∃ q' ∈ evalIvs, q'.1 ≤ q.2 + 1 ∧ q.2 + 1 ≤ q'.2) hLen fun i p q hp hq => by
      obtain ⟨_, hb⟩ := hEv i p q hp hq
      obtain ⟨bS, hS, hIS⟩ := evalExpr_pointCoveredByIntervalsExpr
        (by simpa [Expr.add, evalIntBinOp] using evalExpr_binOp_int (op := .add) hb (b := .const 1) (y := 1) (by simp [evalExpr])) hLen hEv
      exact ⟨decide (vR ≤ q.2) || (decide (q.2 < vL) || bS),
        evalExpr_or_bool (evalExpr_le_int hR hb) (evalExpr_or_bool (evalExpr_lt_int hb hL) hS), by simp [hIS]⟩
  refine ⟨decide (vR < vL) || (bCovL && bSuccs),
    by simpa [finiteIntervalCoverCheck] using evalExpr_or_bool (evalExpr_lt_int hR hL) (evalExpr_and_bool hCovL hSuccs), ?_⟩
  simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, hIffL, hIffSuccs]
  refine ⟨?_, fun hall => ?_⟩
  · rintro (hEmp | ⟨hLIn, hStep⟩) x hxL hxR; · omega
    suffices ∀ k : Nat, vL + (k : Int) ≤ vR → ∃ q ∈ evalIvs, q.1 ≤ vL + k ∧ vL + k ≤ q.2 by
      have hk : vL + ((x - vL).toNat : Int) = x := by omega
      rw [← hk]; exact this _ (by omega)
    intro k; induction k with
    | zero => intro _; simpa using hLIn
    | succ k' ih =>
      intro hLe; obtain ⟨q, hq, _, _⟩ := ih (by omega)
      by_cases hIn : vL + ((k' + 1 : Nat) : Int) ≤ q.2; · exact ⟨q, hq, by omega, hIn⟩
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hq
      rcases hStep i evalIvs[i] (List.getElem?_eq_getElem hi) with _ | _ | ⟨q', hq', _, _⟩ <;> try omega
      exact ⟨q', hq', by omega, by omega⟩
  · by_cases hEmp : vR < vL; · exact Or.inl hEmp
    refine Or.inr ⟨hall vL (Int.le_refl _) (by omega), fun i q _ => ?_⟩
    by_cases h1 : vR ≤ q.2; · exact Or.inl h1
    by_cases h2 : q.2 < vL; · exact Or.inr (Or.inl h2)
    exact Or.inr (Or.inr (hall (q.2 + 1) (by omega) (by omega)))

theorem evalExpr_bufferAt_ne_zero {v : Var} {bv : BufferVal} (hlk : env.lookupBuf v = some bv) :
    evalExpr fnEnv td env st (.ne (.bufferAt v []) (.const 0)) = .ok (.int (ofBool (!bv.isNull)), st) := by
  simp only [Expr.ne, Expr.bufferAt, evalExpr, hlk, evalOptIntExprList, bind, Except.bind, evalBinOp, BufferVal.bufferAt, BufferVal.isNull]
  cases bv.backing.isNone <;> simp

theorem evalExpr_boxCoveredByExtBufExpr {v : Var} {bv : BufferVal} (hlk : env.lookupBuf v = some bv)
    {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hSafe : BoxSafe (fun _ => True) box) (hEv : evalPureBox fnEnv env box = .ok eBox) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (boxCoveredByExtBufExpr v box) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∀ (d : Nat) (oi : Option Int × Option Int), eBox[d]? = some oi →
        (bv.dim d).stride = 0 ∨
        ((∀ lo, oi.1 = some lo → (bv.dim d).min ≤ lo) ∧ (∀ hi, oi.2 = some hi → hi ≤ (bv.dim d).max))) := by
  obtain ⟨hlen, hget⟩ := evalPureBox_eq_ok_iff.mp hEv
  exact evalExpr_exprAll_map_idx (xs := box.zipIdx) (ys := eBox) (by simp [hlen]) fun d p oi hp hoi => by
    simp only [List.getElem?_zipIdx, Option.map_eq_some_iff] at hp; rcases hp with ⟨iv, hiv, rfl⟩; simp only [Nat.zero_add]
    obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv oi.1 oi.2).mp (hget d iv oi hiv hoi)
    have hIvS := hSafe iv (List.mem_of_getElem? hiv)
    have hBcast : evalExpr fnEnv td env st (.eq (.bufStride v d) (.const 0)) =
        .ok (.int (ofBool (decide ((bv.dim d).stride = 0))), st) := by
      simp [Expr.eq, Expr.bufStride, evalExpr, hlk, evalBufField, evalBinOp, evalIntBinOp, bind, Except.bind]; congr 1
    obtain ⟨bLo, heLo, hILo⟩ := evalExpr_optCmp (td := td) (st := st) (fun e hm => (hIvS.1 e hm).1) hLo
      (Expr.le (.bufMin v d)) ((bv.dim d).min ≤ ·) true fun _ _ he => evalExpr_le_int (by simp [Expr.bufMin, evalExpr, hlk, evalBufField]) he
    obtain ⟨bHi, heHi, hIHi⟩ := evalExpr_optCmp (td := td) (st := st) (fun e hM => (hIvS.2 e hM).1) hHi
      (Expr.le · (.bufMax v d)) (· ≤ (bv.dim d).max) true fun _ _ he => evalExpr_le_int he (by simp [Expr.bufMax, evalExpr, hlk, evalBufField])
    refine ⟨decide ((bv.dim d).stride = 0) || (bLo && bHi),
      evalExpr_or_bool hBcast (evalExpr_and_bool (by simpa [ofBool] using heLo) (by simpa [ofBool] using heHi)), ?_⟩
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, hILo, hIHi]; rcases oi with ⟨_ | _, _ | _⟩ <;> simp

theorem evalExpr_boxCoveredByConstBufExpr (cb : ConstBuffer)
    {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hSafe : BoxSafe (fun _ => True) box) (hEv : evalPureBox fnEnv env box = .ok eBox) :
    ∃ b : Bool,
      evalExpr fnEnv td env st (boxCoveredByConstBufExpr cb box) = .ok (.int (ofBool b), st) ∧
      (b = true ↔ ∀ (d : Nat) (oi : Option Int × Option Int), eBox[d]? = some oi →
        (cb.dim d).stride = 0 ∨
        ((∃ lo, oi.1 = some lo ∧ (cb.dim d).min ≤ lo) ∧ (∃ hi, oi.2 = some hi ∧ hi ≤ (cb.dim d).max))) := by
  obtain ⟨hlen, hget⟩ := evalPureBox_eq_ok_iff.mp hEv
  exact evalExpr_exprAll_map_idx (xs := box.zipIdx) (ys := eBox) (by simp [hlen]) fun d p oi hp hoi => by
    simp only [List.getElem?_zipIdx, Option.map_eq_some_iff] at hp; rcases hp with ⟨iv, hiv, rfl⟩; simp only [Nat.zero_add]
    by_cases hStr0 : (cb.dim d).stride = 0; · exact ⟨true, by simp [hStr0, evalExpr, ofBool], by simp [hStr0]⟩
    obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv oi.1 oi.2).mp (hget d iv oi hiv hoi)
    have hIvS := hSafe iv (List.mem_of_getElem? hiv)
    obtain ⟨bLo, heLo, hILo⟩ := evalExpr_optCmp (td := td) (st := st) (fun e hm => (hIvS.1 e hm).1) hLo
      (Expr.le (.const (cb.dim d).min)) ((cb.dim d).min ≤ ·) false fun _ _ he => evalExpr_le_int (by simp [evalExpr]) he
    obtain ⟨bHi, heHi, hIHi⟩ := evalExpr_optCmp (td := td) (st := st) (fun e hM => (hIvS.2 e hM).1) hHi
      (Expr.le · (.const (cb.dim d).max)) (· ≤ (cb.dim d).max) false fun _ _ he => evalExpr_le_int he (by simp [evalExpr])
    refine ⟨bLo && bHi, by simpa [hStr0, ofBool] using evalExpr_and_bool heLo heHi, ?_⟩
    simp only [Bool.and_eq_true, hILo, hIHi, hStr0, false_or]; rcases oi with ⟨_ | _, _ | _⟩ <;> simp

private theorem evalExpr_optEqAnd_truthy_iff {o : Option Expr} {r : Expr}
    (hp : ∀ e, o = some e → isPureExpr e = true) :
    (∃ v, evalExpr fnEnv td env st ((o.toList.map fun e => Expr.eq e e).foldr Expr.and r) = .ok (v, st) ∧ v.isTruthy = true) ↔
    (∃ v?, OptEndpointEval fnEnv env o v?) ∧ (∃ v, evalExpr fnEnv td env st r = .ok (v, st) ∧ v.isTruthy = true) := by
  have hAnd1 : ∀ v2, evalBinOp .and (.int 1) v2 = .ok (.int (ofBool v2.isTruthy)) := by
    rintro (_ | _ | _ | _) <;> simp [evalBinOp, evalIntBinOp, toBool, RuntimeVal.isTruthy, ofBool, Option.isSome_iff_ne_none]
  cases o with
  | none => exact ⟨fun h => ⟨⟨none, trivial⟩, h⟩, fun ⟨_, h⟩ => h⟩
  | some e =>
    have hpE := hp e rfl
    have hP := evalExpr_eq_evalPureExpr (fnEnv := fnEnv) (td := td) (env := env) (st := st) hpE
    refine ⟨fun ⟨v, hEv, hTr⟩ => ?_, fun ⟨⟨v?, hv⟩, v2, h2, hTr2⟩ => ?_⟩
    · simp only [Option.toList_some, List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil,
        Expr.and, Expr.eq, evalExpr, hP, bind, Except.bind] at hEv
      cases h0 : evalPureExpr fnEnv env e with
      | error _ => simp [h0, Except.map] at hEv
      | ok w =>
        cases w with
        | int n =>
          have hEq1 : evalBinOp .eq (.int n) (.int n) = .ok (.int 1) := by simp [evalBinOp, evalIntBinOp, ofBool]
          simp only [h0, Except.map, hP, hEq1] at hEv
          split_ok hEv : evalExpr fnEnv td env st r => ⟨v2, st2⟩, h2
          simp only [hAnd1, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
          exact ⟨⟨some n, evalPureInt_eq_ok_iff.mpr h0⟩, v2, h2, by simpa [evalExpr_ofBool_truthy] using hTr⟩
        | _ => simp [h0, Except.map, hP, evalBinOp] at hEv
    · cases v? with
      | none => simp [OptEndpointEval] at hv
      | some n =>
        have he := evalExpr_of_evalPureInt (td := td) (st := st) hpE hv
        have heEq : evalExpr fnEnv td env st (.eq e e) = .ok (.int 1, st) := by
          simpa [Expr.eq, evalIntBinOp, ofBool] using evalExpr_binOp_int (op := .eq) he he
        exact ⟨.int (ofBool true), by simp [Expr.and, evalExpr, bind, Except.bind, heEq, h2, hAnd1, hTr2], rfl⟩

/-- Exact soundness & completeness of `boxEndpointsEvalCheckExpr`: evaluates to `1` iff
    `evalPureBox fnEnv env box` succeeds. -/
theorem evalExpr_boxEndpointsEvalCheckExpr_iff {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) :
    (∃ v : RuntimeVal, evalExpr fnEnv td env st (boxEndpointsEvalCheckExpr box) = .ok (v, st) ∧ v.isTruthy = true) ↔
    ∃ eBox, evalPureBox fnEnv env box = .ok eBox := by
  induction box with
  | nil => exact ⟨fun _ => ⟨[], by simp [evalPureBox, pure, Except.pure]⟩, fun _ => ⟨.int 1, by simp [boxEndpointsEvalCheckExpr, evalExpr], rfl⟩⟩
  | cons iv rest ih =>
    have hIvS := hSafe iv List.mem_cons_self
    have hIH := ih (fun x hx => hSafe x (List.mem_cons_of_mem _ hx))
    have hEq : boxEndpointsEvalCheckExpr (iv :: rest) =
        (iv.min.toList.map fun e => Expr.eq e e).foldr Expr.and
          ((iv.max.toList.map fun e => Expr.eq e e).foldr Expr.and (boxEndpointsEvalCheckExpr rest)) := by
      simp [boxEndpointsEvalCheckExpr, List.flatMap_cons, List.map_append, List.foldr_append]
    rw [hEq, evalExpr_optEqAnd_truthy_iff (fun e h => (hIvS.1 e h).1), evalExpr_optEqAnd_truthy_iff (fun e h => (hIvS.2 e h).1)]
    simp only [hIH, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure]
    refine ⟨fun ⟨⟨lo?, hLo⟩, ⟨hi?, hHi⟩, eRest, hRest⟩ =>
        ⟨(lo?, hi?) :: eRest, by simp [(evalPureInterval_iff fnEnv env iv lo? hi?).mpr ⟨hLo, hHi⟩, hRest]⟩,
      fun ⟨eBox, hEv⟩ => ?_⟩
    split_ok hEv : evalPureInterval fnEnv env iv => ⟨lo?, hi?⟩, h1
    cases h2 : rest.mapM (evalPureInterval fnEnv env) with
    | error _ => simp [h2] at hEv
    | ok eRest =>
      obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv lo? hi?).mp h1
      exact ⟨⟨lo?, hLo⟩, ⟨hi?, hHi⟩, eRest, rfl⟩

end EvalCheckExprs

/-! ### `stmtHasNoClosures` Preservation for Emission & Optimization Passes -/

section NoClosures

private theorem stmtListHasNoClosures_iff :
    ∀ {xs : List Stmt}, stmtListHasNoClosures xs = true ↔ ∀ s ∈ xs, stmtHasNoClosures s = true
  | [] => by simp [stmtListHasNoClosures]
  | s :: rest => by
    simp only [stmtListHasNoClosures, Bool.and_eq_true, stmtListHasNoClosures_iff, List.mem_cons]
    exact ⟨fun ⟨h1, h2⟩ x hx => hx.elim (fun h => h ▸ h1) (h2 x),
           fun h => ⟨h s (Or.inl rfl), fun x hx => h x (Or.inr hx)⟩⟩

private theorem stmtHasNoClosures_foldr {α : Type _} {f : α → Stmt → Stmt} {xs : List α} {b : Stmt}
    (hf : ∀ a s, stmtHasNoClosures s = true → stmtHasNoClosures (f a s) = true)
    (hb : stmtHasNoClosures b = true) : stmtHasNoClosures (xs.foldr f b) = true := by
  induction xs with | nil => exact hb | cons a _ ih => exact hf a _ ih

private theorem stmtHasNoClosures_mkBlock {xs : List Stmt}
    (h : ∀ s ∈ xs, stmtHasNoClosures s = true) : stmtHasNoClosures (Stmt.mkBlock xs) = true := by
  unfold Stmt.mkBlock; dsimp only
  suffices ∀ flat : List Stmt, (∀ s ∈ flat, stmtHasNoClosures s = true) →
      stmtHasNoClosures (match flat with | [] => .nop | [s] => s | xs => .block xs) = true by
    refine this _ fun s hs => ?_
    rw [List.mem_flatMap] at hs; rcases hs with ⟨x, hx, hm⟩; have hxN := h x hx
    cases x with
    | nop => simp at hm
    | block _ => exact stmtListHasNoClosures_iff.mp hxN s hm
    | _ => simp only [List.mem_singleton] at hm; subst hm; exact hxN
  rintro (_ | ⟨a, _ | ⟨b, bs⟩⟩) hFlat
  · rfl
  · exact hFlat a List.mem_cons_self
  · exact stmtListHasNoClosures_iff.mpr hFlat

private theorem stmtHasNoClosures_wrapChecks {cs : List Stmt} {b : Stmt}
    (hC : ∀ c ∈ cs, stmtHasNoClosures c = true) (hb : stmtHasNoClosures b = true) :
    stmtHasNoClosures (if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) = true := by
  split; · exact hb
  exact stmtHasNoClosures_mkBlock fun s hs => by
    simp only [List.mem_append, List.mem_singleton] at hs; rcases hs with h1 | rfl; exact hC s h1; exact hb

private theorem stmtHasNoClosures_optChecks {p : Bool} {cs : List Stmt} {b : Stmt}
    (hC : ∀ c ∈ cs, stmtHasNoClosures c = true) (hb : stmtHasNoClosures b = true) :
    stmtHasNoClosures (if p then b else if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) = true := by
  split; · exact hb
  exact stmtHasNoClosures_wrapChecks hC hb

private theorem stmtHasNoClosures_ifLetFalse {p : Bool} {ls : List (Var × Expr)} {b : Stmt}
    {i2 : Bool} {m : Option Nat} (hb : stmtHasNoClosures b = true) :
    stmtHasNoClosures (if p then b else .letStmt ls b false i2 m) = true := by
  split; · exact hb
  simpa [stmtHasNoClosures] using hb

theorem stmtHasNoClosures_emitCopyEdge {al : AliasedPipeline} {copyOp : Option CopyOpId} {o : FuncOutput}
    {sinp : SanitizedFuncInput} {padSym? : Option Var} :
    stmtHasNoClosures (emitCopyEdge al copyOp o sinp padSym?) = true := by
  unfold emitCopyEdge; dsimp only; split <;> split <;> split <;> rfl

theorem stmtHasNoClosures_emitFunc {al : AliasedPipeline} {sf : SanitizedFunc} :
    stmtHasNoClosures (emitFunc al sf) = true := by
  unfold emitFunc
  cases sf.orig.kind with
  | call _ _ _ => rfl
  | copy _ _ =>
    dsimp only; split <;> try rfl
    split
    · split <;> first | exact stmtHasNoClosures_emitCopyEdge | rfl
    · exact stmtHasNoClosures_mkBlock fun s hs => by
        rw [List.mem_filterMap] at hs; rcases hs with ⟨_, _, hEq⟩
        split at hEq; · cases hEq
        simp only [Option.some.injEq] at hEq; subst hEq; exact stmtHasNoClosures_emitCopyEdge

theorem stmtHasNoClosures_emitBufferDecl {al : AliasedPipeline} {n : BufferNode} {body : Stmt}
    (h : stmtHasNoClosures body = true) : stmtHasNoClosures (emitBufferDecl al n body) = true := by
  have hC : stmtHasNoClosures (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) = true := by
    cases n.uncroppedSym <;> exact h
  unfold emitBufferDecl; dsimp only; repeat first | exact hC | split

theorem stmtHasNoClosures_emitSyncStage {semSym lv : Var} {lbMinE stepE : Expr} {S s : Nat}
    {stageStmts : List Stmt} (h : ∀ st ∈ stageStmts, stmtHasNoClosures st = true) :
    stmtHasNoClosures (emitSyncStage semSym lv lbMinE stepE S s stageStmts) = true := by
  unfold emitSyncStage; refine stmtHasNoClosures_mkBlock fun st hst => ?_
  simp only [List.mem_append, List.mem_singleton] at hst
  rcases hst with (rfl | hm) | rfl
  · rfl
  · exact h st hm
  · rfl

theorem stmtHasNoClosures_emitSyncBuffers {sci : ScopeConcInfo} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {loopStmt : Stmt} (h : stmtHasNoClosures loopStmt = true) :
    stmtHasNoClosures (emitSyncBuffers sci sa sfi loopStmt) = true := by
  unfold emitSyncBuffers; dsimp only
  split; swap; · exact h
  cases sci.semSym? <;> try exact h
  cases sci.semInitVar? <;> try exact h
  refine stmtHasNoClosures_mkBlock fun st hst => ?_
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with (hm | hm) | (rfl | rfl)
  · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩; rfl
  · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩; rfl
  · exact stmtHasNoClosures_mkBlock fun st' h' => by rcases List.mem_map.mp h' with ⟨_, _, rfl⟩; rfl
  · exact h

theorem stmtHasNoClosures_makeLoop (al : AliasedPipeline) :
    ∀ (fuel : Nat) (r : LoopRef), stmtHasNoClosures (makeLoop al fuel r) = true
  | 0, _ => rfl
  | fuel + 1, r => by
    unfold makeLoop; dsimp only
    set itemStmts := (al.ap.resolved.scopeItems r).map fun item => match item with
      | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
      | .childLoop childRef => makeLoop al fuel childRef
    have hItems : ∀ s ∈ itemStmts, stmtHasNoClosures s = true := by
      intro s hs; rw [List.mem_map] at hs; rcases hs with ⟨item, _, rfl⟩
      cases item with
      | directFunc fid =>
        dsimp only; cases al.ap.findSanFunc? fid with | none => rfl | some sf => exact stmtHasNoClosures_emitFunc
      | childLoop childRef => exact stmtHasNoClosures_makeLoop al fuel childRef
    have hMkB0 := stmtHasNoClosures_mkBlock hItems
    split; · exact stmtHasNoClosures_foldr (fun _ _ => stmtHasNoClosures_emitBufferDecl) hMkB0
    split; swap; · exact stmtHasNoClosures_foldr (fun _ _ => stmtHasNoClosures_emitBufferDecl) hMkB0
    rename_i sa sfi _ _
    set body0 := match al.folded.findScopeConc? r with
      | some sci => if 2 ≤ sci.syncStages then match sci.semSym? with
          | some semSym => Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
              emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
          | none => Stmt.mkBlock itemStmts else Stmt.mkBlock itemStmts
      | none => Stmt.mkBlock itemStmts
    have hBody0 : stmtHasNoClosures body0 = true := by
      dsimp only [body0]
      cases al.folded.findScopeConc? r with
      | none => exact hMkB0
      | some sci =>
        dsimp only; split; swap; · exact hMkB0
        cases sci.semSym? with
        | none => exact hMkB0
        | some semSym =>
          refine stmtHasNoClosures_mkBlock fun st hst => ?_
          rcases List.mem_map.mp hst with ⟨⟨stgs, s⟩, hm, rfl⟩
          refine stmtHasNoClosures_emitSyncStage fun u hu => hItems u ?_
          have hMemStgs : stgs ∈ partitionSyncStages sci.syncStages itemStmts := by
            obtain ⟨idx, hidx, hEq⟩ := List.getElem_of_mem hm
            rw [List.getElem_zipIdx] at hEq
            have hFst := congrArg Prod.fst hEq; dsimp only at hFst
            rw [← hFst]; exact List.getElem_mem (by simpa using hidx)
          have hFlat : u ∈ (partitionSyncStages sci.syncStages itemStmts).flatten := List.mem_flatten.mpr ⟨stgs, hMemStgs, hu⟩
          rwa [partitionSyncStages_flatten (by omega)] at hFlat
    set body1 := (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) body0
    have hB1 : stmtHasNoClosures body1 = true := stmtHasNoClosures_foldr (fun _ _ => stmtHasNoClosures_emitBufferDecl) hBody0
    have hB2 : stmtHasNoClosures (emitLoopCrops al r body1) = true :=
      stmtHasNoClosures_foldr (fun _ _ hs => by repeat first | exact hs | split) hB1
    set loopStmt : Stmt := .loop sa.loopVar (al.folded.effectiveMaxWorkersAt r) sfi.loopBounds (some sa.step)
      ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc => .cropDim buf buf dim
        ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) (emitLoopCrops al r body1))
    have hLoop : stmtHasNoClosures loopStmt = true := stmtHasNoClosures_foldr (fun _ _ hs => hs) hB2
    set withSync : Stmt := match al.folded.findScopeConc? r with | some sci => emitSyncBuffers sci sa sfi loopStmt | none => loopStmt
    have hSync : stmtHasNoClosures withSync = true := by
      dsimp only [withSync]; cases al.folded.findScopeConc? r with | none => exact hLoop | some sci => exact stmtHasNoClosures_emitSyncBuffers hLoop
    have hW : stmtHasNoClosures (match sfi.origMinVar? with
        | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] withSync false false none | none => withSync) = true := by
      cases sfi.origMinVar? <;> simpa [stmtHasNoClosures] using hSync
    split
    · exact hW
    · exact stmtHasNoClosures_mkBlock fun s hs => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
        rcases hs with rfl | rfl; · rfl
        exact hW

local macro "crush_checks_nc" h:ident : tactic =>
  `(tactic| (
    revert $h:ident; intro h__
    repeat (
      (try dsimp only at h__)
      first
        | rfl | (exfalso; exact List.not_mem_nil h__)
        | (rw [List.mem_append] at h__; rcases h__ with h__ | h__)
        | (rw [List.mem_flatMap] at h__; rcases h__ with ⟨_, _, h__⟩)
        | (rw [List.mem_map] at h__; rcases h__ with ⟨_, _, h__⟩; rw [← h__]; try dsimp only; rfl)
        | (rw [List.mem_cons] at h__; rcases h__ with h__ | h__; rw [h__]; try dsimp only; rfl)
        | split at h__)))

theorem emitRawPipeline_hasNoClosures (al : AliasedPipeline) :
    stmtHasNoClosures (emitRawPipeline al).body = true := by
  unfold emitRawPipeline; dsimp only
  refine stmtHasNoClosures_optChecks (fun c hc => ?_) ?_
  · unfold checkBufferStmts at hc; crush_checks_nc hc
  unfold defineSpecLets; refine stmtHasNoClosures_ifLetFalse ?_
  refine stmtHasNoClosures_optChecks (fun c hc => ?_) ?_
  · unfold checkBufferConstraintStmts at hc; crush_checks_nc hc
  unfold Sanitizer.defineReplacements defineHoistedScalars defineConstants; dsimp only
  refine stmtHasNoClosures_ifLetFalse (stmtHasNoClosures_ifLetFalse (stmtHasNoClosures_ifLetFalse ?_))
  unfold addInputChecks; refine stmtHasNoClosures_optChecks (fun c hc => ?_) ?_
  · crush_checks_nc hc
  unfold emitExtCopyCoverChecks; dsimp only; refine stmtHasNoClosures_wrapChecks (fun c hc => ?_) ?_
  · crush_checks_nc hc
  unfold emitAliasCropChecks; dsimp only; refine stmtHasNoClosures_wrapChecks (fun c hc => ?_) ?_
  · crush_checks_nc hc
  unfold emitExtOutAliasClones
  exact stmtHasNoClosures_foldr (fun _ _ hs => by dsimp only; split <;> exact hs) (stmtHasNoClosures_makeLoop al _ 0)

private theorem tryAliasTarget_hasNoClosures {symA : Var} {storageA : MemoryType} {esA : Expr}
    {dimsA : List DimExpr} :
    ∀ (aliasesA shadowed : List Var) (s s' : Stmt),
      stmtHasNoClosures s = true →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      stmtHasNoClosures s' = true
  | aliasesA, shadowed, .allocate symB storageB esB dimsB bodyB, s', hNC, h => by
    unfold tryAliasTarget at h; dsimp only at h
    split at h
    · rename_i d h1; simp only [Option.some.injEq] at h; subst h
      split at h1; swap; · cases h1
      split at h1
      · split at h1
        · simp only [Option.some.injEq] at h1; subst h1; exact hNC
        · cases h1
      · split at h1
        · simp only [Option.some.injEq] at h1; subst h1; exact hNC
        · cases h1
      · cases h1
    · split at h; · cases h
      rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
      exact tryAliasTarget_hasNoClosures _ _ bodyB b' hNC hb'
  | _, _, .makeBuffer _ _ _ _ body, _, hNC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_hasNoClosures _ _ body b' hNC hb'
  | _, _, .cloneBuffer _ _ body, _, hNC, h
  | _, _, .cropBuffer _ _ _ body, _, hNC, h
  | _, _, .cropDim _ _ _ _ body, _, hNC, h
  | _, _, .sliceBuffer _ _ _ body, _, hNC, h
  | _, _, .sliceDim _ _ _ _ body, _, hNC, h
  | _, _, .transpose _ _ _ body, _, hNC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_hasNoClosures _ _ body b' hNC hb'
  | _, _, .letStmt lets body isCl isCo maxS, _, hNC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
    simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC ⊢
    exact ⟨hNC.1, tryAliasTarget_hasNoClosures _ _ body b' hNC.2 hb'⟩
  | _, _, .nop, _, _, h | _, _, .callStmt _ _ _ _ _, _, _, h | _, _, .copyStmt _ _ _ _ _ _, _, _, h
  | _, _, .block _, _, _, h | _, _, .loop _ _ _ _ _, _, _, h | _, _, .async _ _ _, _, _, h
  | _, _, .check _, _, _, h => by simp [tryAliasTarget] at h

private theorem aliasInPlaceStep_hasNoClosures_aux :
    (∀ (s s' : Stmt), stmtHasNoClosures s = true → aliasInPlaceStep s = some s' → stmtHasNoClosures s' = true) ∧
    (∀ (ss ss' : List Stmt), stmtListHasNoClosures ss = true → aliasInPlaceStepList ss = some ss' → stmtListHasNoClosures ss' = true) := by
  suffices ∀ n,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ s', stmtHasNoClosures s = true → aliasInPlaceStep s = some s' → stmtHasNoClosures s' = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ ss', stmtListHasNoClosures ss = true → aliasInPlaceStepList ss = some ss' → stmtListHasNoClosures ss' = true) by
    exact ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle s' hNC h
      cases s with
      | allocate sym storage es dims body =>
        unfold aliasInPlaceStep at h
        cases hT : tryAliasTarget sym storage es dims [sym] [sym] body with
        | some b' => simp only [hT, Option.some.injEq] at h; subst h; exact tryAliasTarget_hasNoClosures [sym] [sym] body b' hNC hT
        | none =>
          simp only [hT] at h; rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl b' hNC hb'
      | letStmt lets body isCl isCo maxS =>
        unfold aliasInPlaceStep at h; rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
        simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC ⊢
        exact ⟨hNC.1, (ih _ (by simp at hle; omega)).1 body le_rfl b' hNC.2 hb'⟩
      | block stmts =>
        unfold aliasInPlaceStep at h; rcases Option.map_eq_some_iff.mp h with ⟨ss', hss', rfl⟩
        exact (ih _ (by simp at hle; omega)).2 stmts le_rfl ss' hNC hss'
      | loop _ _ _ _ body | makeBuffer _ _ _ _ body | cloneBuffer _ _ body | cropBuffer _ _ _ body
      | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        unfold aliasInPlaceStep at h; rcases Option.map_eq_some_iff.mp h with ⟨b', hb', rfl⟩
        exact (ih _ (by simp at hle; omega)).1 body le_rfl b' hNC hb'
      | _ => simp [aliasInPlaceStep] at h
    · intro ss hle ss' hNC h
      cases ss with
      | nil => simp [aliasInPlaceStepList] at h
      | cons s rest =>
        unfold aliasInPlaceStepList at h; simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        cases h1 : aliasInPlaceStep s with
        | some s1 =>
          simp only [h1, Option.some.injEq] at h; subst h
          simp only [stmtListHasNoClosures, Bool.and_eq_true]
          exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl s1 hNC.1 h1, hNC.2⟩
        | none =>
          simp only [h1] at h; rcases Option.map_eq_some_iff.mp h with ⟨r', hr', rfl⟩
          simp only [stmtListHasNoClosures, Bool.and_eq_true]
          exact ⟨hNC.1, (ih _ (by simp at hle; omega)).2 rest le_rfl r' hNC.2 hr'⟩

theorem aliasInPlace_hasNoClosures {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (aliasInPlace s) = true := by
  unfold aliasInPlace; split; swap; · exact h
  suffices ∀ fuel s, stmtHasNoClosures s = true → stmtHasNoClosures (aliasInPlaceLoop fuel s) = true from this _ s h
  intro fuel; induction fuel with
  | zero => intro s hs; exact hs
  | succ f ih =>
    intro s hs; unfold aliasInPlaceLoop
    cases hStep : aliasInPlaceStep s with
    | none => exact hs
    | some s' => exact ih s' (aliasInPlaceStep_hasNoClosures_aux.1 s s' hs hStep)

private theorem lowerCopyStmt_hasNoClosures (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr)
    (dst : Var) : ∀ (dstX : List Var) (pad? : Option Var) (nxt : Nat),
      stmtHasNoClosures (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 = true
  | [], _, _ => by unfold lowerCopyStmt; split <;> rfl
  | d0 :: restX, pad?, nxt => by
    rw [lowerCopyStmt]; split; · rfl
    dsimp only; split; · rfl
    cases pad? with
    | none => exact lowerCopyStmt_hasNoClosures copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)
    | some _ => exact lowerCopyStmt_hasNoClosures copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)

theorem implementCopies_hasNoClosures {s : Stmt} {startVarId : Nat} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (implementCopies s startVarId) = true := by
  suffices ∀ n,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ nxt, stmtHasNoClosures s = true → stmtHasNoClosures (implementCopiesAux s nxt).1 = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ nxt, stmtListHasNoClosures ss = true → stmtListHasNoClosures (implementCopiesListAux ss nxt).1 = true) from
    (this (sizeOf s)).1 s le_rfl startVarId h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle nxt hNC
      cases s with
      | nop | callStmt _ _ _ _ _ | check _ => rfl
      | copyStmt copyOp src srcX dst dstX pad? => exact lowerCopyStmt_hasNoClosures copyOp src srcX dst dstX pad? nxt
      | letStmt lets body isCl isCo maxS =>
        simp only [implementCopiesAux, stmtHasNoClosures, Bool.and_eq_true] at hNC ⊢
        exact ⟨hNC.1, (ih _ (by simp at hle; omega)).1 body le_rfl nxt hNC.2⟩
      | block stmts =>
        simp only [implementCopiesAux, stmtHasNoClosures] at hNC ⊢
        exact (ih _ (by simp at hle; omega)).2 stmts le_rfl nxt hNC
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body | cloneBuffer _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body =>
        simp only [implementCopiesAux, stmtHasNoClosures] at hNC ⊢
        exact (ih _ (by simp at hle; omega)).1 body le_rfl nxt hNC
      | async _ task body =>
        simp only [implementCopiesAux, stmtHasNoClosures, Bool.and_eq_true] at hNC ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 task le_rfl nxt hNC.1,
               (ih _ (by simp at hle; omega)).1 body le_rfl (implementCopiesAux task nxt).2 hNC.2⟩
    · intro ss hle nxt hNC
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [implementCopiesListAux, stmtListHasNoClosures, Bool.and_eq_true] at hNC ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl nxt hNC.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl (implementCopiesAux s nxt).2 hNC.2⟩

end NoClosures

end Slinky.Builder
