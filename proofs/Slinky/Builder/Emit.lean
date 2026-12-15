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
public import Slinky.Builder.Alias
public import Slinky.Builder.LowerCopy
public import Slinky.Builder.InPlace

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
    if al.forest.parentOf.any (fun (_, p, _) => p == outSym) then
      .cloneBuffer ⟨al.nextVarId + 3 + k⟩ outSym acc
    else acc) body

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
        let cOut :=
          if !tr.isForward && !tr.isPadded && !sinp.outputCrop.all isUnconstrainedInterval then
            [.check (boxEndpointsEvalCheckExpr sinp.outputCrop)]
          else []
        let cIn :=
          if tr.isPadded && !sinp.inputCrop.all isUnconstrainedInterval then
            [.check (boxEndpointsEvalCheckExpr sinp.inputCrop)]
          else []
        cOut ++ cIn
  if checks.isEmpty then body
  else Stmt.mkBlock (checks ++ [body])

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
  let s1 : Stmt :=
    if hasOutSlice then .sliceBuffer dstSliceView dstAfterCrop sinp.outputSlice s0
    else s0
  let s2 : Stmt :=
    if hasOutCrop then .cropBuffer dstCropView dst0 sinp.outputCrop s1
    else s1
  if hasInCrop then .cropBuffer srcView src0 sinp.inputCrop s2
  else s2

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
          if al.forest.isEliminatedEdge sf.orig.id idx then none
          else some (emitCopyEdge al copyOp o sinp none)
        Stmt.mkBlock stmts
    | _ => .nop

/-- Wrap `body` with either:
    - an `allocate` declaration (emitting Stage 3a fold factors, Stage 3b grown `physBounds`,
      and optional `sharedSym` + `cropBuffer` when grown) for unaliased root buffers, or
    - a zero-copy alias view (`cloneBuffer` / `cropBuffer` / `sliceBuffer` / `transpose` /
      `makeBuffer(bufferAt(...))`) for Stage 3b aliased buffers,
    plus optional `cloneBuffer` for `uncroppedSym`. -/
def emitBufferDecl (al : AliasedPipeline) (n : BufferNode) (body : Stmt) : Stmt :=
  let withClone :=
    match n.uncroppedSym with
    | some u => .cloneBuffer u n.sym body
    | none => body
  match al.forest.parentOf? n.sym with
  | none =>
    let allocBox := al.physBoundsAtStore n.sym
    let allocDims : List DimExpr :=
      (allocBox.zipIdx).map fun (iv, d) =>
        { bounds := iv
          stride := none
          foldFactor := (al.folded.dimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) }
    match al.forest.sharedSym? n.sym with
    | some sharedSym =>
      let origBox := (al.folded.rawBoundsAt n.storeAt n.sym).getD n.allocBounds
      .allocate sharedSym n.expr.storage n.elemSize allocDims
        (.cropBuffer n.sym sharedSym origBox withClone)
    | none =>
      .allocate n.sym n.expr.storage n.elemSize allocDims withClone
  | some (parentSym, tr) =>
    let baseSym := emitBackingSymForAlias al parentSym
    let childBox := (al.folded.rawBoundsAt n.storeAt n.sym).getD n.allocBounds
    match tr.emitKind with
    | .cropOnly noCrop =>
      if noCrop then .cloneBuffer n.sym baseSym withClone
      else .cropBuffer n.sym baseSym childBox withClone
    | .sliceView slices =>
      match al.forest.viewTmpSym? n.sym with
      | some tmpSym =>
        .sliceBuffer tmpSym baseSym slices (.cropBuffer n.sym tmpSym childBox withClone)
      | none =>
        .sliceBuffer n.sym baseSym slices withClone
    | .transposeView perm noCrop =>
      if noCrop then .transpose n.sym baseSym perm withClone
      else
        match al.forest.viewTmpSym? n.sym with
        | some tmpSym =>
          .transpose tmpSym baseSym perm (.cropBuffer n.sym tmpSym childBox withClone)
        | none =>
          .transpose n.sym baseSym perm withClone
    | .shiftedMakeBuffer offs inh =>
      let atCoords : List (Option Expr) := (childBox.zipIdx).map fun (iv, d) =>
        if inh.getD d false then none
        else
          let loD := iv.min.getD (.const 0)
          let offD := offs.getD d (.const 0)
          some (simpAddOff loD offD)
      let mbDims : List DimExpr := (childBox.zipIdx).map fun (iv, d) =>
        { bounds := iv
          stride := none
          foldFactor :=
            if inh.getD d false then
              (al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor)
            else none }
      .makeBuffer n.sym (some (.bufferAt baseSym atCoords)) (some n.elemSize) mbDims withClone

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
    and stored strictly outside `r`, using Stage 3a slid production bounds `al.folded.curBoundsAt r`
    and skipping read-only external-input / constant-rooted aliases (`noCrop = true`). -/
def emitLoopCrops (al : AliasedPipeline) (r : LoopRef) (body : Stmt) : Stmt :=
  (loopCropNodes al.ap r).foldr (fun n acc =>
    if al.isExtReadOnlyRoot n.sym then acc
    else
      match al.folded.curBoundsAt r n.sym with
      | some curBox => .cropBuffer n.sym n.sym curBox acc
      | none => acc) body

/-- Whether a `step` expression is statically a positive integer constant. -/
def isStaticPosConst : Expr → Bool
  | .const k => k > 0
  | _ => false

/-- Recursively emit scope `r` (`0` = root, `r ≥ 1` = loop node) with fuel `fuel`. -/
def makeLoop (al : AliasedPipeline) : Nat → LoopRef → Stmt
  | 0, _ => .nop
  | fuel + 1, r =>
    let ap := al.ap
    let fp := al.folded
    let itemStmts := (ap.resolved.scopeItems r).map fun item =>
      match item with
      | .directFunc fid =>
        match ap.findSanFunc? fid with
        | some sf => emitFunc al sf
        | none => .nop
      | .childLoop childRef =>
        makeLoop al fuel childRef
    let body0 := Stmt.mkBlock itemStmts
    let ownedSorted := sortNodesByAliasDepth al.forest (scopeOwnedNodes ap r)
    let body1 := ownedSorted.foldr (emitBufferDecl al) body0
    if r == 0 then
      body1
    else
      match ap.findScope? r, fp.findScopeFold? r with
      | some sa, some sfi =>
        let tile : IntervalExpr :=
          ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
        let body2 := emitLoopCrops al r body1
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

/-- Post-emission verified passes: in-place buffer reuse (`aliasInPlace`, skipped when
    `spec.options.noAliasBuffers = true`) followed by copy lowering (`implementCopies`). -/
def optimizePipeline (spec : PipelineSpec) (startVarId : Nat) (pipe : Pipeline) : Pipeline :=
  let s1 := if spec.options.noAliasBuffers then pipe.body else aliasInPlace pipe.body
  let nextId := max startVarId (stmtMaxVarId s1 + 1)
  let s2 := implementCopies s1 nextId
  { pipe with body := s2 }

/-- **Verified DAG-Based `build_pipeline`**:
    Stage 1 (`resolveSchedule`) → Stage 2 (`analyzePipeline`) → Stage 3a (`slideAndFold`) →
    Stage 3b (`aliasCopies`) → Stage 4 (`emitRawPipeline` → `aliasInPlace` → `implementCopies`). -/
def buildPipeline (spec : PipelineSpec) : Except BuildError Pipeline := do
  let sched ← resolveSchedule spec
  let ap ← analyzePipeline spec sched
  let fp ← slideAndFold ap
  let al ← aliasCopies fp
  .ok (optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al))

/-! ### Top-Level Stage Composition Lemma -/

/-- Whenever `buildPipeline spec = .ok pipe`, Stages 1, 2, 3a, and 3b all succeeded and their full
    invariant bundles (`ResolvedValid`, `AnalyzedValid`, `FoldedValid`, `AliasedValid`) hold on
    the emitted `pipe`. -/
theorem buildPipeline_ok_inv {spec : PipelineSpec} {pipe : Pipeline}
    (h : buildPipeline spec = .ok pipe) :
    ∃ (sched : ResolvedSchedule) (ap : AnalyzedPipeline) (fp : FoldedPipeline) (al : AliasedPipeline),
      resolveSchedule spec = .ok sched ∧
      analyzePipeline spec sched = .ok ap ∧
      slideAndFold ap = .ok fp ∧
      aliasCopies fp = .ok al ∧
      ResolvedValid spec sched ∧
      AnalyzedValid spec ap ∧
      FoldedValid spec fp ∧
      AliasedValid spec al ∧
      pipe = optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al) := by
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
        simp only [hSlide] at h
        cases hAlias : aliasCopies fp with
        | error _ => simp [hAlias] at h
        | ok al =>
          simp only [hAlias, Except.ok.injEq] at h
          have hv := resolveSchedule_valid hRes
          have ha := analyzePipeline_valid hv hAna
          have hf := slideAndFold_valid ha hSlide
          have hal := aliasCopies_valid hf hAlias
          exact ⟨sched, ap, fp, al, rfl, hAna, hSlide, hAlias, hv, ha, hf, hal, h.symm⟩

/-! ### `AllCallsInSpec` Preservation for `emitRawPipeline` -/

theorem allCallsInSpec_mkBlock {spec : PipelineSpec} {xs : List Stmt}
    (h : ∀ s ∈ xs, AllCallsInSpec spec s) :
    AllCallsInSpec spec (Stmt.mkBlock xs) := by
  unfold Stmt.mkBlock
  suffices ∀ flat : List Stmt, (∀ s ∈ flat, AllCallsInSpec spec s) →
      AllCallsInSpec spec (match flat with | [] => .nop | [s] => s | xs => .block xs) by
    apply this
    intro s hs
    rw [List.mem_flatMap] at hs
    rcases hs with ⟨x, hx, hmem⟩
    have hxC := h x hx
    cases x with
    | nop => simp at hmem
    | block ys =>
      have hL : ∀ y ∈ ys, AllCallsInSpec spec y := by
        suffices ∀ (zs : List Stmt), AllCallsInSpecList spec zs → ∀ z ∈ zs, AllCallsInSpec spec z from
          this ys hxC
        intro zs; induction zs with
        | nil => intro _ _ hz; simp at hz
        | cons a r ih =>
          intro hC z hz; rcases List.mem_cons.mp hz with rfl | hr
          · exact hC.1
          · exact ih hC.2 z hr
      exact hL s hmem
    | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
    | loop _ _ _ _ _ | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _
    | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _
    | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
    | async _ _ _ | check _ =>
      simp only [List.mem_singleton] at hmem; subst hmem; exact hxC
  intro flat hFlat
  cases flat with
  | nil => trivial
  | cons a rest =>
    cases rest with
    | nil => exact hFlat a List.mem_cons_self
    | cons b bs =>
      have hList : ∀ (zs : List Stmt), (∀ z ∈ zs, AllCallsInSpec spec z) → AllCallsInSpecList spec zs := by
        intro zs; induction zs with
        | nil => intro _; trivial
        | cons z zr ih => intro hz; exact ⟨hz z List.mem_cons_self, ih (fun w hw => hz w (List.mem_cons_of_mem _ hw))⟩
      exact hList (a :: b :: bs) hFlat

theorem allCallsInSpec_emitCopyEdge {spec : PipelineSpec} {al : AliasedPipeline}
    {copyOp : Option CopyOpId} {o : FuncOutput} {sinp : SanitizedFuncInput} {padSym? : Option Var} :
    AllCallsInSpec spec (emitCopyEdge al copyOp o sinp padSym?) := by
  unfold emitCopyEdge; dsimp only
  split <;> split <;> split <;> trivial

theorem allCallsInSpec_emitFunc {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {sf : SanitizedFunc} (hsf : sf ∈ al.ap.sanFuncs) :
    AllCallsInSpec spec (emitFunc al sf) := by
  unfold emitFunc
  cases hk : sf.orig.kind with
  | call opId scalars attrs =>
    dsimp only
    have hfMem : sf.orig ∈ spec.funcs := (hal.folded_valid.base_valid.sanFuncs_props sf hsf).1
    exact ⟨sf.orig, hfMem, scalars, hk⟩
  | copy copyOp isPadded =>
    dsimp only
    cases sf.orig.outputs with
    | nil => trivial
    | cons o rest =>
      cases rest with
      | cons _ _ => trivial
      | nil =>
        cases isPadded with
        | true =>
          dsimp only
          cases sf.inputs with
          | nil => trivial
          | cons a r =>
            cases r with
            | nil => trivial
            | cons b r2 =>
              cases r2 with
              | nil => exact allCallsInSpec_emitCopyEdge
              | cons _ _ => trivial
        | false =>
          dsimp only
          apply allCallsInSpec_mkBlock
          intro s hs
          rw [List.mem_filterMap] at hs
          rcases hs with ⟨⟨sinp, idx⟩, _, hEq⟩
          split at hEq
          · cases hEq
          · simp only [Option.some.injEq] at hEq; subst s
            exact allCallsInSpec_emitCopyEdge

theorem allCallsInSpec_emitBufferDecl {spec : PipelineSpec} {al : AliasedPipeline}
    {n : BufferNode} {body : Stmt} (h : AllCallsInSpec spec body) :
    AllCallsInSpec spec (emitBufferDecl al n body) := by
  have hClone : AllCallsInSpec spec (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) := by
    cases n.uncroppedSym <;> exact h
  unfold emitBufferDecl; dsimp only
  cases al.forest.parentOf? n.sym with
  | none =>
    dsimp only
    cases al.forest.sharedSym? n.sym <;> exact hClone
  | some p =>
    rcases p with ⟨parentSym, tr⟩; dsimp only
    cases tr.emitKind with
    | cropOnly noCrop => cases noCrop <;> exact hClone
    | sliceView slices => cases al.forest.viewTmpSym? n.sym <;> exact hClone
    | transposeView perm noCrop =>
      cases noCrop with
      | true => exact hClone
      | false => cases al.forest.viewTmpSym? n.sym <;> exact hClone
    | shiftedMakeBuffer offs inh => exact hClone

theorem allCallsInSpec_emitLoopCrops {spec : PipelineSpec} {al : AliasedPipeline}
    {r : LoopRef} {body : Stmt} (h : AllCallsInSpec spec body) :
    AllCallsInSpec spec (emitLoopCrops al r body) := by
  unfold emitLoopCrops
  induction (loopCropNodes al.ap r) with
  | nil => exact h
  | cons n rest ih =>
    simp only [List.foldr_cons]
    split
    · exact ih
    · cases al.folded.curBoundsAt r n.sym <;> exact ih

theorem allCallsInSpec_makeLoop {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) :
    ∀ (fuel : Nat) (r : LoopRef), AllCallsInSpec spec (makeLoop al fuel r)
  | 0, _ => trivial
  | fuel + 1, r => by
    unfold makeLoop; dsimp only
    have hBody0 : AllCallsInSpec spec (Stmt.mkBlock ((al.ap.resolved.scopeItems r).map fun item =>
        match item with
        | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
        | .childLoop childRef => makeLoop al fuel childRef)) := by
      apply allCallsInSpec_mkBlock
      intro s hs; rw [List.mem_map] at hs; rcases hs with ⟨item, _, rfl⟩
      cases item with
      | directFunc fid =>
        dsimp only
        cases hsf : al.ap.findSanFunc? fid with
        | none => trivial
        | some sf => exact allCallsInSpec_emitFunc hal (List.mem_of_find?_eq_some hsf)
      | childLoop childRef => exact allCallsInSpec_makeLoop hal fuel childRef
    have hBody1 : ∀ (ns : List BufferNode) (b : Stmt), AllCallsInSpec spec b →
        AllCallsInSpec spec (ns.foldr (emitBufferDecl al) b) := by
      intro ns; induction ns with
      | nil => intro b hb; exact hb
      | cons n nr ih => intro b hb; exact allCallsInSpec_emitBufferDecl (ih b hb)
    have hB1 := hBody1 (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)) _ hBody0
    split
    · exact hB1
    · cases al.ap.findScope? r with
      | none => exact hB1
      | some sa =>
        cases al.folded.findScopeFold? r with
        | none => exact hB1
        | some sfi =>
          dsimp only
          have hB2 := allCallsInSpec_emitLoopCrops (al := al) (r := r) hB1
          have hB3 : ∀ (cs : List (Var × Nat)) (b : Stmt), AllCallsInSpec spec b →
              AllCallsInSpec spec (cs.foldr (fun p acc =>
                .cropDim p.1 p.1 p.2 ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) b) := by
            intro cs; induction cs with
            | nil => intro b hb; exact hb
            | cons p cr ih => intro b hb; exact ih b hb
          set loopS := Stmt.loop sa.loopVar sa.maxWorkers sfi.loopBounds (some sa.step)
            ((al.ap.resolved.loopCrops r).foldr (fun p acc =>
              .cropDim p.1 p.1 p.2 ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
              (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
                (Stmt.mkBlock ((al.ap.resolved.scopeItems r).map fun item =>
                  match item with
                  | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
                  | .childLoop childRef => makeLoop al fuel childRef)))))
          have hLoop : AllCallsInSpec spec loopS := hB3 (al.ap.resolved.loopCrops r) _ hB2
          have hWithOrig : AllCallsInSpec spec (match sfi.origMinVar? with
              | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] loopS false false none
              | none => loopS) := by
            cases sfi.origMinVar? <;> exact hLoop
          split
          · exact hWithOrig
          · apply allCallsInSpec_mkBlock
            intro s hs; simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
            rcases hs with rfl | rfl
            · trivial
            · exact hWithOrig

theorem emitRawPipeline_allCallsInSpec {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) :
    AllCallsInSpec spec (emitRawPipeline al).body := by
  have hChecksWrap : ∀ (cs : List Stmt) (b : Stmt),
      (∀ c ∈ cs, AllCallsInSpec spec c) → AllCallsInSpec spec b →
      AllCallsInSpec spec (if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) := by
    intro cs b hC hb
    split
    · exact hb
    · apply allCallsInSpec_mkBlock
      intro s hs; rw [List.mem_append, List.mem_singleton] at hs
      rcases hs with h1 | rfl
      · exact hC s h1
      · exact hb
  have h0 : AllCallsInSpec spec (makeLoop al (al.ap.spec.loops.size + 1) 0) :=
    allCallsInSpec_makeLoop hal _ 0
  have h0' : AllCallsInSpec spec (emitExtOutAliasClones al (makeLoop al (al.ap.spec.loops.size + 1) 0)) := by
    unfold emitExtOutAliasClones
    induction (al.spec.outputs.zipIdx) with
    | nil => exact h0
    | cons p rest ih => simp only [List.foldr_cons]; split <;> exact ih
  have h0'' : AllCallsInSpec spec (emitAliasCropChecks al (emitExtOutAliasClones al (makeLoop al (al.ap.spec.loops.size + 1) 0))) := by
    unfold emitAliasCropChecks; dsimp only
    apply hChecksWrap _ _ _ h0'
    intro c hc; rw [List.mem_flatMap] at hc; rcases hc with ⟨⟨_, _, tr⟩, _, htr⟩
    cases hSf : al.ap.findSanFunc? tr.copyFunc with
    | none => rw [hSf] at htr; simp at htr
    | some sf =>
      rw [hSf] at htr; dsimp only at htr
      cases hSi : sf.inputs[tr.inputIdx]? with
      | none => rw [hSi] at htr; simp at htr
      | some sinp =>
        rw [hSi] at htr; dsimp only at htr
        rw [List.mem_append] at htr
        rcases htr with h1' | h2'
        · split at h1'
          · simp only [List.mem_singleton] at h1'; subst c; trivial
          · simp at h1'
        · split at h2'
          · simp only [List.mem_singleton] at h2'; subst c; trivial
          · simp at h2'
  have h1 : AllCallsInSpec spec (emitExtCopyCoverChecks al.ap (emitAliasCropChecks al (emitExtOutAliasClones al (makeLoop al (al.ap.spec.loops.size + 1) 0)))) := by
    unfold emitExtCopyCoverChecks; dsimp only
    apply hChecksWrap _ _ _ h0''
    intro c hc; rw [List.mem_flatMap] at hc; rcases hc with ⟨sf, _, hsf⟩
    cases hK : sf.orig.kind with
    | call _ _ _ =>
      rw [hK] at hsf; dsimp only at hsf
      cases hM : sf.orig.outputs.mapM (fun o => al.ap.scopeBoundsAt 0 o.buffer) with
      | none => rw [hM] at hsf; simp at hsf
      | some _ =>
        rw [hM] at hsf; rw [List.mem_flatMap] at hsf; rcases hsf with ⟨sinp, _, hsi⟩
        cases hB : al.ap.spec.findBuffer? sinp.orig.buffer with
        | none => rw [hB] at hsi; simp at hsi
        | some b =>
          rw [hB] at hsi; dsimp only at hsi
          cases hC : b.constant with
          | none => rw [hC] at hsi; simp at hsi
          | some _ => rw [hC] at hsi; simp only [List.mem_singleton] at hsi; subst c; trivial
    | copy _ isPadded =>
      rw [hK] at hsf
      cases hO : sf.orig.outputs with
      | nil => rw [hO] at hsf; simp at hsf
      | cons o r =>
        cases r with
        | cons _ _ => rw [hO] at hsf; simp at hsf
        | nil =>
          rw [hO] at hsf
          cases isPadded with
          | true =>
            dsimp only at hsf
            cases hI : sf.inputs with
            | nil => rw [hI] at hsf; simp at hsf
            | cons a r1 =>
              cases r1 with
              | nil => rw [hI] at hsf; simp at hsf
              | cons b r2 =>
                cases r2 with
                | cons _ _ => rw [hI] at hsf; simp at hsf
                | nil =>
                  rw [hI] at hsf; dsimp only at hsf
                  split at hsf
                  · simp only [List.mem_singleton] at hsf; subst c; trivial
                  · simp at hsf
          | false =>
            dsimp only at hsf
            split at hsf
            · rw [List.mem_append] at hsf
              rcases hsf with hcov | hsrc
              · cases hE : sf.extCover? with
                | none => rw [hE] at hcov; simp at hcov
                | some ec =>
                  rw [hE] at hcov
                  cases ec with
                  | direct => simp at hcov
                  | stackDim d _ | concatDim d _ =>
                    dsimp only at hcov
                    cases hG : ((al.ap.scopeBoundsAt 0 o.buffer).getD [])[d]? with
                    | none => rw [hG] at hcov; simp at hcov
                    | some iv =>
                      rw [hG] at hcov; rcases iv with ⟨min?, max?⟩
                      cases min? <;> cases max? <;> simp at hcov
                      subst c; trivial
              · rw [List.mem_flatMap] at hsrc; rcases hsrc with ⟨sinp, _, hsi⟩
                split at hsi
                · simp only [List.mem_singleton] at hsi; subst c; trivial
                · cases hB : al.ap.spec.findBuffer? sinp.orig.buffer with
                  | none => rw [hB] at hsi; simp at hsi
                  | some b =>
                    rw [hB] at hsi; dsimp only at hsi
                    cases hC : b.constant with
                    | none => rw [hC] at hsi; simp at hsi
                    | some _ => rw [hC] at hsi; simp only [List.mem_singleton] at hsi; subst c; trivial
            · simp at hsf
  set s1 := emitExtCopyCoverChecks al.ap (emitAliasCropChecks al (emitExtOutAliasClones al (makeLoop al (al.ap.spec.loops.size + 1) 0)))
  set s2 := addInputChecks al.ap s1
  set s3 := defineConstants al.ap s2
  set s4 := defineHoistedScalars al.ap s3
  set s5 := al.ap.sanitizer.defineReplacements s4
  have h2 : AllCallsInSpec spec s2 := by
    unfold s2 addInputChecks; split; · exact h1
    apply hChecksWrap _ _ _ h1
    intro c hc; rw [List.mem_flatMap] at hc; rcases hc with ⟨v, _, hv⟩
    cases hR : getBoxAssoc al.ap.rootReqBounds v with
    | none => rw [hR] at hv; simp at hv
    | some _ => rw [hR] at hv; rw [List.mem_map] at hv; rcases hv with ⟨_, _, rfl⟩; trivial
  have h3 : AllCallsInSpec spec s3 := by
    unfold s3 defineConstants; dsimp only; split <;> exact h2
  have h4 : AllCallsInSpec spec s4 := by
    unfold s4 defineHoistedScalars; split <;> exact h3
  have h5 : AllCallsInSpec spec s5 := by
    unfold s5 Sanitizer.defineReplacements; split <;> exact h4
  have hCB : ∀ v isOut c, c ∈ checkBufferConstraintStmts al.ap.spec v isOut → AllCallsInSpec spec c := by
    intro v isOut c hmem
    unfold checkBufferConstraintStmts at hmem
    cases hF : al.ap.spec.findBuffer? v with
    | none => rw [hF] at hmem; simp at hmem
    | some b =>
      rw [hF] at hmem; dsimp only at hmem
      rw [List.mem_append, List.mem_singleton] at hmem
      rcases hmem with rfl | hdims
      · trivial
      · rw [List.mem_flatMap] at hdims; rcases hdims with ⟨⟨⟨⟨min?, max?⟩, str?, fl?⟩, d⟩, _, hd⟩
        simp only [List.mem_append] at hd
        rcases hd with (((h1' | h2') | h3') | h4') | h5'
        · cases min? <;> simp at h1'; subst c; trivial
        · cases max? <;> simp at h2'; subst c; trivial
        · cases str? <;> simp at h3'; subst c; trivial
        · cases fl? <;> simp at h4'; subst c; trivial
        · cases isOut <;> simp at h5'; subst c; trivial
  set s6 := if al.ap.spec.options.noChecks then s5 else
      let cIn := al.ap.spec.inputs.flatMap fun v => checkBufferConstraintStmts al.ap.spec v false
      let cOut := al.ap.spec.outputs.flatMap fun v => checkBufferConstraintStmts al.ap.spec v true
      let cs := cIn ++ cOut
      if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
  have h6 : AllCallsInSpec spec s6 := by
    unfold s6; split; · exact h5
    dsimp only
    apply hChecksWrap _ _ _ h5
    intro c hc; rw [List.mem_append] at hc
    rcases hc with hIn | hOut
    · rw [List.mem_flatMap] at hIn; rcases hIn with ⟨v, _, hv⟩; exact hCB v false c hv
    · rw [List.mem_flatMap] at hOut; rcases hOut with ⟨v, _, hv⟩; exact hCB v true c hv
  set s7 := defineSpecLets al.ap.spec s6
  have h7 : AllCallsInSpec spec s7 := by
    unfold s7 defineSpecLets; split <;> exact h6
  unfold emitRawPipeline; dsimp only
  change AllCallsInSpec spec (if al.ap.spec.options.noChecks then s7 else
    let bChecks := (al.ap.spec.inputs ++ al.ap.spec.outputs).flatMap (checkBufferStmts al.ap.spec)
    if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7]))
  split; · exact h7
  dsimp only
  apply hChecksWrap _ _ _ h7
  intro c hc; rw [List.mem_flatMap] at hc; rcases hc with ⟨v, _, hv⟩
  unfold checkBufferStmts at hv
  cases hF : al.ap.spec.findBuffer? v with
  | none => rw [hF] at hv; simp at hv
  | some b =>
    rw [hF] at hv; simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
    rcases hv with rfl | rfl | rfl <;> trivial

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

theorem evalStmtsValid_append_ok {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {xs ys : List Stmt} {st st₁ st' : RuntimeState},
      EvalStmtsValid opEnv spec rtEnv env st xs (.ok st₁) →
      EvalStmtsValid opEnv spec rtEnv env st₁ ys (.ok st') →
      EvalStmtsValid opEnv spec rtEnv env st (xs ++ ys) (.ok st')
  | [], _, _, _, _, h1, h2 => by cases h1; exact h2
  | _ :: _, _, _, _, _, h1, h2 => by
    cases h1 with
    | cons_ok hx hrest => exact .cons_ok hx (evalStmtsValid_append_ok hrest h2)

theorem evalStmtsValid_singleton_ok {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {s : Stmt} {st st' : RuntimeState}
    (h : EvalStmtValid opEnv spec rtEnv env st s (.ok st')) :
    EvalStmtsValid opEnv spec rtEnv env st [s] (.ok st') :=
  .cons_ok h (.nil env st')

theorem evalStmtsValid_flatMap_mkBlock_ok {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {xs : List Stmt} {st st' : RuntimeState},
      EvalStmtsValid opEnv spec rtEnv env st xs (.ok st') →
      EvalStmtsValid opEnv spec rtEnv env st
        (xs.flatMap fun s => match s with | .nop => [] | .block ys => ys | other => [other]) (.ok st')
  | [], st, _, h => by cases h; exact .nil env st
  | x :: rest, st, _, h => by
    cases h with
    | cons_ok hx hrest =>
      simp only [List.flatMap_cons]
      apply evalStmtsValid_append_ok _ (evalStmtsValid_flatMap_mkBlock_ok hrest)
      cases x with
      | nop => cases hx; exact .nil env st
      | block ys => cases hx with | block hb => exact hb
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _
      | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _
      | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
      | async _ _ _ | check _ => exact evalStmtsValid_singleton_ok hx

theorem evalStmtValid_mkBlock_ok {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {env : Env}
    {xs : List Stmt} {st st' : RuntimeState}
    (h : EvalStmtsValid opEnv spec rtEnv env st xs (.ok st')) :
    EvalStmtValid opEnv spec rtEnv env st (Stmt.mkBlock xs) (.ok st') := by
  unfold Stmt.mkBlock
  suffices ∀ flat : List Stmt,
      EvalStmtsValid opEnv spec rtEnv env st flat (.ok st') →
      EvalStmtValid opEnv spec rtEnv env st (match flat with | [] => .nop | [s] => s | xs => .block xs) (.ok st') from
    this _ (evalStmtsValid_flatMap_mkBlock_ok h)
  intro flat hf
  cases flat with
  | nil => cases hf; exact .nop env st
  | cons a rest =>
    cases rest with
    | nil => cases hf with | cons_ok ha hn => cases hn; exact ha
    | cons b bs => exact .block hf

theorem evalStmtValid_mkBlock_ok_snoc {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {env : Env}
    {xs : List Stmt} {body : Stmt} {st st₁ st' : RuntimeState}
    (h1 : EvalStmtsValid opEnv spec rtEnv env st xs (.ok st₁))
    (h2 : EvalStmtValid opEnv spec rtEnv env st₁ body (.ok st')) :
    EvalStmtValid opEnv spec rtEnv env st (Stmt.mkBlock (xs ++ [body])) (.ok st') :=
  evalStmtValid_mkBlock_ok (evalStmtsValid_append_ok h1 (evalStmtsValid_singleton_ok h2))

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

/-- Exact soundness & completeness of `boxEndpointsEvalCheckExpr`: evaluates to `1` iff
    `evalPureBox fnEnv env box` succeeds. -/
theorem evalExpr_boxEndpointsEvalCheckExpr_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) :
    (∃ v : RuntimeVal, evalExpr fnEnv td env st (boxEndpointsEvalCheckExpr box) = .ok (v, st) ∧ v.isTruthy = true) ↔
    ∃ eBox, evalPureBox fnEnv env box = .ok eBox := by
  have hEqSelf : ∀ (e : Expr), isPureExpr e = true →
      ((∃ v : RuntimeVal, evalExpr fnEnv td env st (Expr.eq e e) = .ok (v, st) ∧ v.isTruthy = true) ↔
       ∃ n : Int, evalPureInt fnEnv env e = .ok n) := by
    intro e hpE
    constructor
    · rintro ⟨v, hEv, _⟩
      simp only [Expr.eq, evalExpr, bind, Except.bind] at hEv
      cases h1 : evalExpr fnEnv td env st e with
      | error _ => simp [h1] at hEv
      | ok p1 =>
        rcases p1 with ⟨v1, st1⟩
        have hP := evalExpr_eq_evalPureExpr (fnEnv := fnEnv) (td := td) (env := env) (st := st) hpE
        rw [hP] at h1
        cases h0 : evalPureExpr fnEnv env e with
        | error _ => simp [h0, Except.map] at h1
        | ok w =>
          simp only [h0, Except.map, Except.ok.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, rfl⟩
          simp only [hP, h0, Except.map] at hEv
          cases w with
          | buf _ | ptr _ | task _ => simp [evalBinOp] at hEv
          | int n => exact ⟨n, by simp [evalPureInt, h0, bind, Except.bind]⟩
    · rintro ⟨n, hEv⟩
      have he := evalExpr_of_evalPureInt (td := td) (st := st) hpE hEv
      refine ⟨.int (ofBool true), ?_, rfl⟩
      simpa [Expr.eq, evalIntBinOp] using evalExpr_binOp_int (op := .eq) he he
  have hAux : ∀ (es : List Expr), (∀ e ∈ es, isPureExpr e = true) →
      ((∃ v : RuntimeVal, evalExpr fnEnv td env st ((es.map fun e => Expr.eq e e).foldr Expr.and (.const 1)) = .ok (v, st) ∧ v.isTruthy = true) ↔
        ∀ e ∈ es, ∃ n : Int, evalPureInt fnEnv env e = .ok n) := by
    intro es; induction es with
    | nil =>
      intro _
      exact ⟨fun _ _ h => by simp at h, fun _ => ⟨.int 1, by simp [evalExpr], rfl⟩⟩
    | cons e rest ih =>
      intro hp
      have hpE : isPureExpr e = true := hp e List.mem_cons_self
      have hpR : ∀ x ∈ rest, isPureExpr x = true := fun x hx => hp x (List.mem_cons_of_mem _ hx)
      have hpEq : isPureExpr (Expr.eq e e) = true := by simp [Expr.eq, isPureExpr, hpE]
      have hpRest : isPureExpr ((rest.map fun x => Expr.eq x x).foldr Expr.and (.const 1)) = true := by
        clear ih hpE hpEq hp
        induction rest with
        | nil => rfl
        | cons x xr ihR =>
          simp only [List.map_cons, List.foldr_cons, Expr.and, Expr.eq, isPureExpr, Bool.and_eq_true]
          exact ⟨⟨hpR x List.mem_cons_self, hpR x List.mem_cons_self⟩, ihR (fun y hy => hpR y (List.mem_cons_of_mem _ hy))⟩
      constructor
      · rintro ⟨v, hEv, hTr⟩
        simp only [List.map_cons, List.foldr_cons, Expr.and, evalExpr, bind, Except.bind] at hEv
        cases h1 : evalExpr fnEnv td env st (Expr.eq e e) with
        | error _ => simp [h1] at hEv
        | ok p1 =>
          rcases p1 with ⟨v1, st1⟩
          have hst1 : st1 = st := by
            have hP := evalExpr_eq_evalPureExpr (fnEnv := fnEnv) (td := td) (env := env) (st := st) hpEq
            rw [hP] at h1
            cases h0 : evalPureExpr fnEnv env (Expr.eq e e) with
            | error _ => simp [h0, Except.map] at h1
            | ok w => simp [h0, Except.map] at h1; exact h1.2.symm
          subst st1; simp only [h1] at hEv
          cases h2 : evalExpr fnEnv td env st ((rest.map fun x => Expr.eq x x).foldr Expr.and (.const 1)) with
          | error _ => simp [h2] at hEv
          | ok p2 =>
            rcases p2 with ⟨v2, st2⟩
            have hst2 : st2 = st := by
              have hP := evalExpr_eq_evalPureExpr (fnEnv := fnEnv) (td := td) (env := env) (st := st) hpRest
              rw [hP] at h2
              cases h0 : evalPureExpr fnEnv env ((rest.map fun x => Expr.eq x x).foldr Expr.and (.const 1)) with
              | error _ => simp [h0, Except.map] at h2
              | ok w => simp [h0, Except.map] at h2; exact h2.2.symm
            subst st2; simp only [h2] at hEv
            have hTrBoth : v1.isTruthy = true ∧ v2.isTruthy = true := by
              cases v1 <;> cases v2 <;> simp [evalBinOp, evalIntBinOp, toBool] at hEv <;>
                rcases hEv with ⟨rfl, _⟩ <;> simp [RuntimeVal.isTruthy, ofBool, Option.isSome_iff_ne_none] at hTr ⊢ <;>
                exact hTr
            have hEvE := (hEqSelf e hpE).mp ⟨v1, h1, hTrBoth.1⟩
            have hEvR := (ih hpR).mp ⟨v2, h2, hTrBoth.2⟩
            intro x hx; rcases List.mem_cons.mp hx with rfl | hxR
            · exact hEvE
            · exact hEvR x hxR
      · intro hall
        obtain ⟨n1, hEvE⟩ := hall e List.mem_cons_self
        have he := evalExpr_of_evalPureInt (td := td) (st := st) hpE hEvE
        have heEq : evalExpr fnEnv td env st (Expr.eq e e) = .ok (.int (ofBool true), st) := by
          simpa [Expr.eq, evalIntBinOp] using evalExpr_binOp_int (op := .eq) he he
        obtain ⟨v2, h2, hTr2⟩ := (ih hpR).mpr (fun x hx => hall x (List.mem_cons_of_mem _ hx))
        refine ⟨.int (ofBool true), ?_, rfl⟩
        simp only [List.map_cons, List.foldr_cons, Expr.and, evalExpr, bind, Except.bind, heEq, h2]
        cases v2 with
        | int n2 =>
          have hB2 : toBool n2 = true := by unfold toBool; unfold RuntimeVal.isTruthy at hTr2; exact hTr2
          simp [evalBinOp, evalIntBinOp, hB2]
        | buf _ => simp [evalBinOp, RuntimeVal.isTruthy, ofBool]
        | ptr p => simp [evalBinOp, RuntimeVal.isTruthy, ofBool, Option.isSome_iff_ne_none] at hTr2 ⊢; exact hTr2
        | task _ => simp [evalBinOp, RuntimeVal.isTruthy, ofBool]
  let endpts : List Expr := box.flatMap fun iv => iv.min.toList ++ iv.max.toList
  have hMapEq : (box.flatMap fun iv => (iv.min.toList ++ iv.max.toList).map fun e => Expr.eq e e) =
      endpts.map (fun e => Expr.eq e e) := by
    simp [endpts, List.map_flatMap]
  have hpEndpts : ∀ e ∈ endpts, isPureExpr e = true := by
    intro e he
    rw [List.mem_flatMap] at he
    rcases he with ⟨iv, hiv, hmem⟩
    rw [List.mem_append] at hmem
    rcases hmem with h1 | h2
    · cases hm : iv.min with | none => simp [hm] at h1 | some e1 =>
      simp only [hm, Option.toList_some, List.mem_singleton] at h1; subst e
      exact ((hSafe iv hiv).1 e1 hm).1
    · cases hM : iv.max with | none => simp [hM] at h2 | some e2 =>
      simp only [hM, Option.toList_some, List.mem_singleton] at h2; subst e
      exact ((hSafe iv hiv).2 e2 hM).1
  unfold boxEndpointsEvalCheckExpr
  rw [hMapEq, hAux endpts hpEndpts]
  constructor
  · intro hall
    apply evalPureBox_of_getElem?_ok
    intro d iv hd
    have hiv : iv ∈ box := List.mem_of_getElem? hd
    have hLo : ∃ lo?, OptEndpointEval fnEnv env iv.min lo? := by
      cases hm : iv.min with
      | none => exact ⟨none, trivial⟩
      | some e =>
        obtain ⟨n, hn⟩ := hall e (List.mem_flatMap.mpr ⟨iv, hiv, by simp [hm]⟩)
        exact ⟨some n, hn⟩
    have hHi : ∃ hi?, OptEndpointEval fnEnv env iv.max hi? := by
      cases hM : iv.max with
      | none => exact ⟨none, trivial⟩
      | some e =>
        obtain ⟨n, hn⟩ := hall e (List.mem_flatMap.mpr ⟨iv, hiv, by simp [hM]⟩)
        exact ⟨some n, hn⟩
    obtain ⟨lo?, hlo⟩ := hLo
    obtain ⟨hi?, hhi⟩ := hHi
    exact ⟨(lo?, hi?), (evalPureInterval_iff fnEnv env iv lo? hi?).mpr ⟨hlo, hhi⟩⟩
  · rintro ⟨eBox, hEv⟩ e he
    rw [List.mem_flatMap] at he
    rcases he with ⟨iv, hiv, hmem⟩
    obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hiv
    obtain ⟨⟨lo?, hi?⟩, _, hEvIv⟩ := (evalPureBox_getElem?_ok hEv).2 d iv (by rw [List.getElem?_eq_getElem hd, hgd])
    obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv env iv lo? hi?).mp hEvIv
    rw [List.mem_append] at hmem
    rcases hmem with h1 | h2
    · cases hm : iv.min with | none => simp [hm] at h1 | some e1 =>
      simp only [hm, Option.toList_some, List.mem_singleton] at h1; subst e
      rw [hm] at hLo
      cases lo? with | none => simp [OptEndpointEval] at hLo | some n => exact ⟨n, hLo⟩
    · cases hM : iv.max with | none => simp [hM] at h2 | some e2 =>
      simp only [hM, Option.toList_some, List.mem_singleton] at h2; subst e
      rw [hM] at hHi
      cases hi? with | none => simp [OptEndpointEval] at hHi | some n => exact ⟨n, hHi⟩

end Slinky.Builder
