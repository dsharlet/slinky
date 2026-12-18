/-
Stage 3b invariants (AliasEdgeValid, AliasedValid) and alias-depth node sorting.
-/

module

public import Slinky.Builder.Alias.Defs

@[expose] public section

namespace Slinky.Builder

/-! ### Section 7: Stage 3b Invariants (`AliasedValid`) & Verification -/

/-- Topological sort of `nodes` at scope `r` by increasing `aliasDepth` so every parent
    is declared strictly outside (before) its same-scope alias children. -/
def sortNodesByAliasDepth (af : AliasForest) (nodes : List BufferNode) : List BufferNode :=
  nodes.mergeSort (fun a b => af.aliasDepth a.sym ≤ af.aliasDepth b.sym)

/-- Emit-kind invariants for `.cropOnly noCrop` alias edges. -/
structure AliasEdgeCropOnlyValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (childSym : Var) (tr : AliasTransform) (child parent : BufferNode) (noCrop : Bool) : Prop where
  rank_eq : child.expr.dims.length = parent.expr.dims.length
  perm_id : isIdentityPerm child.expr.dims.length tr.permutation = true
  offsets_zero : tr.offsets.all isConstZero = true
  noCrop_forward : noCrop = true → tr.isForward = true
  noCrop_unpadded : noCrop = true → tr.isPadded = false
  noCrop_safeCopy : noCrop = true → isSrcOfUnsafeCopyForExtRoot spec childSym = false
  noCrop_notLoopCropped : noCrop = true → isLoopCroppedAnywhere fp.base childSym = false

/-- Emit-kind invariants for `.sliceView slices` alias edges. -/
structure AliasEdgeSliceViewValid (tr : AliasTransform)
    (child parent : BufferNode) (sinp : SanitizedFuncInput) (slices : List (Option Expr)) : Prop where
  isBackward : tr.isForward = false
  unpadded : tr.isPadded = false
  slices_eq : slices = sinp.outputSlice
  slices_len_le : slices.length ≤ parent.expr.dims.length
  rank_add : child.expr.dims.length + slices.countP Option.isSome = parent.expr.dims.length
  offsets_zero : tr.offsets.all isConstZero = true
  perm_unsliced : ∀ d < child.expr.dims.length, tr.permutation[d]? = some (some (unslicedDim slices d))

/-- Emit-kind invariants for `.transposeView perm noCrop` alias edges. -/
structure AliasEdgeTransposeValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (childSym : Var) (tr : AliasTransform) (child parent : BufferNode)
    (perm : List (Option Nat)) (noCrop : Bool) : Prop where
  unpadded : tr.isPadded = false
  perm_eq : perm = tr.permutation
  rank_eq : child.expr.dims.length = parent.expr.dims.length
  bijective : isBijectivePerm child.expr.dims.length perm = true
  offsets_zero : tr.offsets.all isConstZero = true
  noCrop_forward : noCrop = true → tr.isForward = true
  noCrop_safeCopy : noCrop = true → isSrcOfUnsafeCopyForExtRoot spec childSym = false
  noCrop_notLoopCropped : noCrop = true → isLoopCroppedAnywhere fp.base childSym = false

/-- Emit-kind invariants for `.shiftedMakeBuffer offs inh` alias edges. -/
structure AliasEdgeShiftedValid (fp : FoldedPipeline) (af : AliasForest)
    (parentSym : Var) (tr : AliasTransform) (child parent : BufferNode)
    (offs : List Expr) (inh : List Bool) : Prop where
  offs_eq : offs = tr.offsets
  inh_eq : inh = tr.inheritFold
  rank_eq : child.expr.dims.length = parent.expr.dims.length
  perm_id : isIdentityPerm child.expr.dims.length tr.permutation = true
  root_internal : ∃ rn, fp.base.findNode? (af.findRoot parentSym) = some rn ∧
    rn.isInput = false ∧ rn.isOutput = false ∧ rn.isConstant = false
  chain_diag : af.chainIsDiagonal parentSym = true
  inh_iff_fold : ∀ d < child.expr.dims.length,
    inh.getD d false = true ↔ (fp.dimFoldAt parentSym d).isSome = true
  inh_zero_off : ∀ d < child.expr.dims.length,
    inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true

/-- Emit-kind dispatch predicate for alias edges. -/
def AliasEdgeEmitKindValid (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (childSym parentSym : Var) (tr : AliasTransform)
    (child parent : BufferNode) (sinp : SanitizedFuncInput) : Prop :=
  match tr.emitKind with
  | .cropOnly noCrop =>
    AliasEdgeCropOnlyValid spec fp childSym tr child parent noCrop
  | .sliceView slices =>
    AliasEdgeSliceViewValid tr child parent sinp slices
  | .transposeView perm noCrop =>
    AliasEdgeTransposeValid spec fp childSym tr child parent perm noCrop
  | .shiftedMakeBuffer offs inh =>
    AliasEdgeShiftedValid fp af parentSym tr child parent offs inh

/-- Padded-edge invariants for alias edges with `tr.isPadded = true`. -/
structure AliasEdgePaddedProps (fp : FoldedPipeline) (af : AliasForest)
    (childSym parentSym : Var) (tr : AliasTransform)
    (child parent : BufferNode) (sinp : SanitizedFuncInput) : Prop where
  root_noFoldOrSlide : hasAnyFoldOrSlide fp (af.findRoot parentSym) = false
  parent_noFoldOrSlide : hasAnyFoldOrSlide fp parentSym = false
  inputCrop_safe : paddedInputCropSafe fp sinp (if tr.isForward then parent else child) = true
  fwd_storeAt_eq : tr.isForward = true → parent.storeAt = child.storeAt
  fwd_parentUnaliased : tr.isForward = true → af.parentOf? parentSym = none
  fwd_parent_notInput : tr.isForward = true → parent.isInput = false
  fwd_parent_notOutput : tr.isForward = true → parent.isOutput = false
  fwd_parent_notConst : tr.isForward = true → parent.isConstant = false
  fwd_child_noChildren : tr.isForward = true →
    ∀ c' p' tr', (c', p', tr') ∈ af.parentOf → p' = childSym → False

/-- Invariants for alias edges rooted at an external input or constant buffer. -/
structure AliasEdgeExtRootProps (spec : PipelineSpec) (fp : FoldedPipeline)
    (childSym : Var) (tr : AliasTransform) (rn : BufferNode) : Prop where
  isForward : tr.isForward = true
  unpadded : tr.isPadded = false
  safeCopy : isSrcOfUnsafeCopyForExtRoot spec childSym = false
  notLoopCropped : isLoopCroppedAnywhere fp.base childSym = false
  emitKind_valid :
    match tr.emitKind with
    | .cropOnly true =>
      ∀ cb, rn.expr.constant = some cb → cb.dims.length ≤ rn.expr.dims.length
    | .transposeView _ true =>
      rn.isInput = false ∧
      ∃ cb, rn.expr.constant = some cb ∧ cb.dims.length = rn.expr.dims.length ∧
        ∀ d ∈ cb.dims, d.stride ≠ 0
    | _ => False

/-- Bounds-fit and multi-input disjointness invariants for mutable-rooted alias edges. -/
structure AliasEdgeMutRootBoundsProps (af : AliasForest) (parentSym : Var) (tr : AliasTransform)
    (parent : BufferNode) (sf : SanitizedFunc) (sinp : SanitizedFuncInput)
    (childAtPar parentOrig : BoxExpr) : Prop where
  multiInput_safe : tr.isMultiInput = true →
    tr.isForward = false ∧ tr.isPadded = false ∧
    multiInputSliceSafe sf tr.inputIdx parent.expr.dims.length
      (mapChildBoxToParent tr childAtPar parent.expr.dims.length) parentOrig = true
  bwd_outputCrop_sub : tr.isForward = false → tr.isPadded = false →
    sinp.outputCrop.isEmpty = false →
    proveBoxSubset (mapChildBoxToParent tr childAtPar parent.expr.dims.length) sinp.outputCrop = true
  notGrown_sub_orig : (¬ (tr.isForward = true ∧ tr.isPadded = true ∧ parentSym ∈ af.wasGrown)) →
    proveBoxSubset (mapChildBoxToParent tr childAtPar parent.expr.dims.length) parentOrig = true
  covers_phys : ∀ pPhys,
    (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrig) = pPhys →
    ∀ fnEnv env, BoxEvalCovers fnEnv env (mapChildBoxToParent tr childAtPar parent.expr.dims.length) pPhys

/-- Invariants for alias edges rooted at a mutable (internal or external output) buffer. -/
structure AliasEdgeMutRootProps (fp : FoldedPipeline) (af : AliasForest)
    (childSym parentSym : Var) (tr : AliasTransform)
    (parent : BufferNode) (sf : SanitizedFunc) (sinp : SanitizedFuncInput) : Prop where
  noCrop_false :
    match tr.emitKind with
    | .cropOnly nc => nc = false
    | .transposeView _ nc => nc = false
    | _ => True
  rootFold_shifted : hasAnyFold fp (af.findRoot parentSym) = true →
    ∃ offs inh, tr.emitKind = .shiftedMakeBuffer offs inh
  foldOrSlide_forward :
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true) →
    tr.isForward = true
  foldOrSlide_unpadded :
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true) →
    tr.isPadded = false
  foldOrSlide_parentUnaliased :
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true) →
    af.parentOf? parentSym = none
  foldOrSlide_notLoopCropped :
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true) →
    isLoopCroppedAnywhere fp.base childSym = false
  foldOrSlide_foldConsumers :
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true) →
    ∀ d fi, fp.dimFoldAt parentSym d = some fi → allConsumersInLoop fp.base fi.loopRef childSym = true
  foldOrSlide_slideConsumers :
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true) →
    ∀ si, fp.slideInfoOf parentSym = some si → allConsumersInLoop fp.base si.loopRef childSym = true
  boundsProps : ∀ childAtPar parentOrig,
    fp.rawBoundsAt parent.storeAt childSym = some childAtPar →
    fp.rawBoundsAt parent.storeAt parentSym = some parentOrig →
    AliasEdgeMutRootBoundsProps af parentSym tr parent sf sinp childAtPar parentOrig
  parallel_loops_safe : ∀ r, 1 ≤ r → r < fp.base.spec.loops.size →
    fp.base.spec.loops.Ancestor parent.storeAt (fp.base.spec.loops.parentOf r) →
    (fp.base.spec.loops.Ancestor r (fp.base.resolved.storeAt childSym) ∨
      fp.base.spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id)) →
    fp.isStaticSerialLoop r = false →
    tr.isPadded = false ∧
    ∀ rC rP, fp.rawBoundsAt r childSym = some rC → fp.rawBoundsAt r parentSym = some rP →
      proveBoxSubset (mapChildBoxToParent tr rC parent.expr.dims.length) rP = true

/-- Full per-edge semantic & structural invariants given resolved witnesses `(child, parent, sf, sinp, o)`. -/
structure AliasEdgeProps (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (childSym parentSym : Var) (tr : AliasTransform)
    (child parent : BufferNode) (sf : SanitizedFunc) (sinp : SanitizedFuncInput)
    (o : FuncOutput) : Prop where
  kind_copy : ∃ copyOp, sf.orig.kind = .copy copyOp tr.isPadded
  fwd_sinp_buf : tr.isForward = true → sinp.orig.buffer = parentSym
  fwd_out_buf : tr.isForward = true → o.buffer = childSym
  fwd_notMulti : tr.isForward = true → tr.isMultiInput = false
  fwd_noSlice : tr.isForward = true → sinp.outputSlice.all Option.isNone = true
  fwd_unconstrainedCrop : tr.isForward = true → sinp.outputCrop.all isUnconstrainedInterval = true
  bwd_sinp_buf : tr.isForward = false → sinp.orig.buffer = childSym
  bwd_out_buf : tr.isForward = false → o.buffer = parentSym
  bwd_noSlice_unless_sliceView : tr.isForward = false →
    (∀ slices, tr.emitKind ≠ .sliceView slices) → sinp.outputSlice.all Option.isNone = true
  bwd_outputSlice_eq : tr.isForward = false → tr.outputSlice = sinp.outputSlice
  unpadded_isMulti : tr.isPadded = false → tr.isMultiInput = decide (sf.inputs.length > 1)
  unpadded_eliminated : tr.isPadded = false → (tr.copyFunc, tr.inputIdx) ∈ af.eliminatedEdges
  child_notInput : child.isInput = false
  child_notOutput : child.isOutput = false
  child_notConst : child.isConstant = false
  child_hasProducer : (spec.findProducer? childSym).isSome = true
  storeAt_anc : spec.loops.Ancestor parent.storeAt child.storeAt
  elemSize_beq : exprBeq child.elemSize parent.elemSize = true
  perm_len : tr.permutation.length = child.expr.dims.length
  offsets_len : tr.offsets.length = child.expr.dims.length
  inheritFold_len : tr.inheritFold.length = child.expr.dims.length
  offsets_safe : ∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off
  outputSlice_safe : ∀ s? ∈ tr.outputSlice, ∀ e, s? = some e →
    ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e
  emitKind_valid : AliasEdgeEmitKindValid spec fp af childSym parentSym tr child parent sinp
  coord_eq_fwd : tr.isForward = true →
    ∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
      tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
      ∀ (c : Coord),
        sinp.bounds.mapM (fun iv => match iv.min with
          | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims c) e
          | none => Except.error .outOfBounds) =
          Except.ok (evalEdgeMap tr parent.expr.dims.length offVals sliceVals c)
  coord_eq_bwd_left : tr.isForward = false →
    ∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
      tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
      ∀ (c : Coord),
        let cP := evalEdgeMap tr parent.expr.dims.length offVals sliceVals c
        sinp.bounds.mapM (fun iv => match iv.min with
          | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
          | none => Except.error .outOfBounds) =
          Except.ok ((List.range child.expr.dims.length).map fun d => c.getD d 0)
  coord_eq_bwd_right : tr.isForward = false →
    ∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
      tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
      ∀ (cP cSrc : Coord),
        (∀ d v, sliceVals[d]? = some (some v) → cP.getD d 0 = v) →
        sinp.bounds.mapM (fun iv => match iv.min with
          | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
          | none => Except.error .outOfBounds) = Except.ok cSrc →
        evalEdgeMap tr parent.expr.dims.length offVals sliceVals cSrc =
          (List.range parent.expr.dims.length).map fun d => cP.getD d 0
  unpadded_inputCrop_safe : tr.isPadded = false → unpaddedInputCropSafe fp.base sf sinp = true
  paddedProps : tr.isPadded = true → AliasEdgePaddedProps fp af childSym parentSym tr child parent sinp
  child_noFoldOrSlide : hasAnyFoldOrSlide fp childSym = false
  child_notGrown : af.isGrown childSym = false
  extRootProps : ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
    (rn.isInput = true ∨ rn.isConstant = true) →
    AliasEdgeExtRootProps spec fp childSym tr rn
  mutRootProps : ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
    rn.isInput = false → rn.isConstant = false →
    AliasEdgeMutRootProps fp af childSym parentSym tr parent sf sinp

/-- Every alias edge `(child, parent, tr)` in `af` satisfies all structural, scope, bounds,
    and semantic safety invariants needed by `Emit` and `Soundness`. -/
structure AliasEdgeValid (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (childSym parentSym : Var) (tr : AliasTransform) : Prop where
  exists_witnesses : ∃ child parent sf sinp o,
    fp.base.findNode? childSym = some child ∧
    fp.base.findNode? parentSym = some parent ∧
    fp.base.findSanFunc? tr.copyFunc = some sf ∧
    sf.orig.outputs = [o] ∧
    sf.inputs[tr.inputIdx]? = some sinp
  props : ∀ {child parent sf sinp o},
    fp.base.findNode? childSym = some child →
    fp.base.findNode? parentSym = some parent →
    fp.base.findSanFunc? tr.copyFunc = some sf →
    sf.orig.outputs = [o] →
    sf.inputs[tr.inputIdx]? = some sinp →
    AliasEdgeProps spec fp af childSym parentSym tr child parent sf sinp o

/-- Construct `AliasEdgeValid` from concrete witnesses and `AliasEdgeProps`. -/
theorem AliasEdgeValid.ofProps {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    {child parent : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    (hCh : fp.base.findNode? childSym = some child)
    (hPa : fp.base.findNode? parentSym = some parent)
    (hSf : fp.base.findSanFunc? tr.copyFunc = some sf)
    (hOut : sf.orig.outputs = [o])
    (hSinp : sf.inputs[tr.inputIdx]? = some sinp)
    (hProps : AliasEdgeProps spec fp af childSym parentSym tr child parent sf sinp o) :
    AliasEdgeValid spec fp af childSym parentSym tr where
  exists_witnesses := ⟨child, parent, sf, sinp, o, hCh, hPa, hSf, hOut, hSinp⟩
  props := fun hCh' hPa' hSf' hOut' hSinp' => by
    rw [hCh, Option.some.injEq] at hCh'; subst hCh'
    rw [hPa, Option.some.injEq] at hPa'; subst hPa'
    rw [hSf, Option.some.injEq] at hSf'; subst hSf'
    rw [hOut, List.cons.injEq] at hOut'; obtain ⟨rfl, _⟩ := hOut'
    rw [hSinp, Option.some.injEq] at hSinp'; subst hSinp'
    exact hProps

/-- Unpack witnesses alongside `AliasEdgeProps` from `AliasEdgeValid`. -/
theorem AliasEdgeValid.unpack {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) :
    ∃ child parent sf sinp o,
      fp.base.findNode? childSym = some child ∧
      fp.base.findNode? parentSym = some parent ∧
      fp.base.findSanFunc? tr.copyFunc = some sf ∧
      sf.orig.outputs = [o] ∧
      sf.inputs[tr.inputIdx]? = some sinp ∧
      AliasEdgeProps spec fp af childSym parentSym tr child parent sf sinp o := by
  obtain ⟨child, parent, sf, sinp, o, hCh, hPa, hSf, hOut, hSinp⟩ := ev.exists_witnesses
  exact ⟨child, parent, sf, sinp, o, hCh, hPa, hSf, hOut, hSinp, ev.props hCh hPa hSf hOut hSinp⟩

theorem AliasEdgeValid.extRootProps {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr)
    (rn : BufferNode) (hRn : fp.base.findNode? (af.findRoot parentSym) = some rn)
    (hExt : rn.isInput = true ∨ rn.isConstant = true) :
    AliasEdgeExtRootProps spec fp childSym tr rn := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.extRootProps rn hRn hExt

theorem AliasEdgeValid.child_noFoldOrSlide {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) :
    hasAnyFoldOrSlide fp childSym = false := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.child_noFoldOrSlide

theorem AliasEdgeValid.child_notGrown {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) :
    af.isGrown childSym = false := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.child_notGrown

theorem AliasEdgeValid.child_hasProducer {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) :
    (spec.findProducer? childSym).isSome = true := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.child_hasProducer

theorem AliasEdgeValid.offsets_safe {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) :
    ∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.offsets_safe

theorem AliasEdgeValid.outputSlice_safe {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) :
    ∀ s? ∈ tr.outputSlice, ∀ e, s? = some e →
      ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.outputSlice_safe

theorem AliasEdgeValid.unpadded_eliminated {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (ev : AliasEdgeValid spec fp af childSym parentSym tr) (hUnp : tr.isPadded = false) :
    (tr.copyFunc, tr.inputIdx) ∈ af.eliminatedEdges := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := ev.unpack
  exact ep.unpadded_eliminated hUnp

/-- Invariants for a grown internal root buffer (`v ∈ af.wasGrown`). Shared between
    `ForestStateInv` and `AliasedValid`. -/
structure GrownBufValid (fp : FoldedPipeline) (af : AliasForest) (v : Var)
    (n : BufferNode) (pBox origBox : BoxExpr) : Prop where
  findNode : fp.base.findNode? v = some n
  notInput : n.isInput = false
  notOutput : n.isOutput = false
  notConst : n.isConstant = false
  unaliased : af.parentOf? v = none
  noFoldOrSlide : hasAnyFoldOrSlide fp v = false
  physBounds : af.physBoundsOf? v = some pBox
  origBounds : fp.rawBoundsAt n.storeAt v = some origBox
  rank_eq : pBox.length = n.expr.dims.length
  boxSafe : BoxSafe (OkVarAtFoldScope fp n.storeAt) pBox
  bounded : isBoundedBox pBox = true
  covers_orig : ∀ fnEnv env, BoxEvalSub fnEnv env origBox pBox

/-- Acyclicity & well-formedness invariant bundle for Stage 3b (`aliasCopies`). -/
structure AliasedValid (spec : PipelineSpec) (al : AliasedPipeline) : Prop where
  folded_valid : FoldedValid spec al.folded
  nextVarId_ge : al.folded.nextVarId ≤ al.nextVarId
  /-- Each child appears at most once in `parentOf`. -/
  parentOf_nodup : (al.forest.parentOf.map Prod.fst).Nodup
  /-- Strict acyclicity: every edge strictly increases `aliasDepth` (`depth parent < depth child`)
      and `findRoot` reaches a root (`parentOf? root = none`). -/
  acyclic : ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
    al.forest.aliasDepth parent < al.forest.aliasDepth child ∧
    al.forest.findRoot child = al.forest.findRoot parent
  root_unaliased : ∀ v, al.forest.parentOf? (al.forest.findRoot v) = none
  /-- Fresh `.shared` and intermediate view symbols are distinct and strictly in `[folded.nextVarId, al.nextVarId)`. -/
  fresh_syms_nodup : (al.forest.sharedSyms.map Prod.snd ++ al.forest.viewTmpSyms.map Prod.snd).Nodup
  fresh_syms_range : ∀ v ∈ al.forest.sharedSyms.map Prod.snd ++ al.forest.viewTmpSyms.map Prod.snd,
    al.folded.nextVarId ≤ v.id ∧ v.id < al.nextVarId
  sharedSyms_complete : ∀ v, v ∈ al.forest.wasGrown ↔ (al.forest.sharedSym? v).isSome = true
  viewTmpSyms_complete : ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
    (match tr.emitKind with | .sliceView _ | .transposeView _ false => True | _ => False) →
    (al.forest.viewTmpSym? child).isSome = true
  /-- Grown buffers are unaliased, unfolded internal roots whose `physBounds` are `BoxSafe`,
      bounded, matching rank, and cover `origBounds`. -/
  grown_valid : ∀ v ∈ al.forest.wasGrown,
    ∃ n pBox origBox, GrownBufValid al.folded al.forest v n pBox origBox
  /-- Global call & padded-copy tree disjointness (preserves `ValidCallArgs`!). -/
  trees_call_pad_disjoint :
    ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          al.forest.findRoot o1.buffer ≠ al.forest.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          al.forest.findRoot inp.buffer ≠ al.forest.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          al.forest.findRoot padInp.buffer ≠ al.forest.findRoot o.buffer ∧
          (al.forest.findRoot srcInp.buffer ≠ al.forest.findRoot o.buffer ∨
            ∃ c p tr, (c, p, tr) ∈ al.forest.parentOf ∧ tr.copyFunc = f.id ∧ tr.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            al.forest.isEliminatedEdge f.id i = false →
            al.forest.findRoot inp.buffer ≠ al.forest.findRoot o.buffer
  /-- Every eliminated edge corresponds to a committed unpadded alias edge in `parentOf`. -/
  eliminated_valid : ∀ fid idx, (fid, idx) ∈ al.forest.eliminatedEdges →
    ∃ child parent tr, (child, parent, tr) ∈ al.forest.parentOf ∧
      tr.copyFunc = fid ∧ tr.inputIdx = idx ∧ tr.isPadded = false
  /-- At most one padded alias edge exists in any single alias tree. -/
  tree_at_most_one_padded :
    ∀ c1 p1 tr1 c2 p2 tr2,
      (c1, p1, tr1) ∈ al.forest.parentOf → (c2, p2, tr2) ∈ al.forest.parentOf →
      al.forest.findRoot p1 = al.forest.findRoot p2 →
      tr1.isPadded = true → tr2.isPadded = true → c1 = c2
  /-- No internal buffer produced by an unpadded copy is aliased into an external-output tree. -/
  extOut_tree_producers_total :
    ∀ b ∈ spec.buffers, b.sym ∉ spec.outputs →
      al.forest.findRoot b.sym ∈ spec.outputs →
      ∀ f, spec.findProducer? b.sym = some f → ∀ copyOp, f.kind ≠ .copy copyOp false
  /-- Every alias edge in `parentOf` satisfies `AliasEdgeValid`. -/
  edges_valid : ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
    AliasEdgeValid spec al.folded al.forest child parent tr
  /-- Completeness helper: every alias edge's offsets evaluate cleanly whenever `evalFuncInputBounds`
      succeeds on its copy edge. -/
  edges_offsets_eval_ok :
    ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
      ∀ sf sinp o, al.ap.findSanFunc? tr.copyFunc = some sf →
        sf.orig.outputs = [o] → sf.inputs[tr.inputIdx]? = some sinp →
        ∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
          (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
          evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
          ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals
  /-- Completeness helper: every grown root's `physBounds` evaluates cleanly whenever its original
      bounds, its forward-padded child's bounds, and the child edge's offsets evaluate cleanly. -/
  grown_eval_ok :
    ∀ v ∈ al.forest.wasGrown,
      ∃ n pBox origBox cSym tr cBox,
        al.ap.findNode? v = some n ∧
        al.forest.physBoundsOf? v = some pBox ∧
        al.folded.rawBoundsAt n.storeAt v = some origBox ∧
        (cSym, v, tr) ∈ al.forest.parentOf ∧
        al.folded.rawBoundsAt n.storeAt cSym = some cBox ∧
        ∀ fnEnv env eOrig eChild offVals,
          evalPureBox fnEnv env origBox = .ok eOrig →
          evalPureBox fnEnv env cBox = .ok eChild →
          tr.offsets.mapM (evalPureInt fnEnv env) = .ok offVals →
          ∃ ePBox, evalPureBox fnEnv env pBox = .ok ePBox
  /-- Every forward alias edge has empty `outputSlice`. -/
  forward_outputSlice_nil : ∀ c p tr, (c, p, tr) ∈ al.forest.parentOf → tr.isForward = true → tr.outputSlice = []
  /-- Only grown buffers have `physBoundsOf?` set. -/
  physBounds_only_grown : ∀ v, (al.forest.physBoundsOf? v).isSome = true → v ∈ al.forest.wasGrown

/-- Direct `GrownBufValid` lookup when `n`, `pBox`, and `origBox` are already known. -/
theorem AliasedValid.grownValid {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {v : Var} (hv : v ∈ al.forest.wasGrown)
    {n : BufferNode} {pBox origBox : BoxExpr}
    (hn : al.ap.findNode? v = some n)
    (hp : al.forest.physBoundsOf? v = some pBox)
    (ho : al.folded.rawBoundsAt n.storeAt v = some origBox) :
    GrownBufValid al.folded al.forest v n pBox origBox := by
  obtain ⟨n', pBox', origBox', gv⟩ := hal.grown_valid v hv
  have hfn' := gv.findNode
  rw [hn, Option.some.injEq] at hfn'; subst hfn'
  have hp' := gv.physBounds
  rw [hp, Option.some.injEq] at hp'; subst hp'
  have ho' := gv.origBounds
  rw [ho, Option.some.injEq] at ho'; subst ho'
  exact gv

end Slinky.Builder
