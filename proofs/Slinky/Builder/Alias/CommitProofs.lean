/-
ForestStateInv, tryCommitAlias_preserves, and top-level aliasCopies_valid verification.
-/

module

public import Slinky.Builder.Alias.ForestProofs
public import Slinky.Builder.Analyze.LoopBounds

@[expose] public section

namespace Slinky.Builder

/-! #### `ForestStateInv`, `tryCommitAlias_preserves`, and `aliasCopies_valid` -/

/-- Unified specification of a transform produced by either `buildForwardTransform` or
    `buildBackwardTransform` for edge `(sf, tr.inputIdx)` aliasing `childSym` onto `parentSym`. -/
def TransformBuiltSpec (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (childSym parentSym : Var) (tr : AliasTransform) : Prop :=
  ∃ (child parent : BufferNode) (sinp : SanitizedFuncInput) (o : FuncOutput) (copyOp : Option CopyOpId),
    sf ∈ fp.base.sanFuncs ∧
    fp.base.findNode? childSym = some child ∧
    fp.base.findNode? parentSym = some parent ∧
    sf.orig.kind = .copy copyOp tr.isPadded ∧
    sf.orig.outputs = [o] ∧
    sf.inputs[tr.inputIdx]? = some sinp ∧
    tr.copyFunc = sf.orig.id ∧
    (tr.isMultiInput = true → tr.isForward = false ∧ tr.isPadded = false) ∧
    (tr.isPadded = false → tr.isMultiInput = decide (sf.inputs.length > 1)) ∧
    (tr.isForward = true → sinp.orig.buffer = parentSym ∧ o.buffer = childSym ∧
      tr.isMultiInput = false ∧
      sinp.outputSlice.all Option.isNone = true ∧
      sinp.outputCrop.all isUnconstrainedInterval = true) ∧
    (tr.isForward = false → sinp.orig.buffer = childSym ∧ o.buffer = parentSym ∧
      ((∀ slices, tr.emitKind ≠ .sliceView slices) → sinp.outputSlice.all Option.isNone = true) ∧
      tr.outputSlice = sinp.outputSlice) ∧
    tr.permutation.length = child.expr.dims.length ∧
    tr.offsets.length = child.expr.dims.length ∧
    tr.inheritFold.length = child.expr.dims.length ∧
    (∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off) ∧
    (∀ s? ∈ tr.outputSlice, ∀ e, s? = some e →
      ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e) ∧
    (match tr.emitKind with
     | .cropOnly noCrop =>
       child.expr.dims.length = parent.expr.dims.length ∧
       isIdentityPerm child.expr.dims.length tr.permutation = true ∧
       tr.offsets.all isConstZero = true ∧
       (tr.isForward = true → hasAnyFold fp parentSym = false) ∧
       (noCrop = true → tr.isForward = true ∧
         ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
           rn.isInput = true ∨ rn.isConstant = true)
     | .sliceView slices =>
       tr.isForward = false ∧ tr.isPadded = false ∧
       slices = sinp.outputSlice ∧ slices = tr.outputSlice ∧
       slices.length ≤ parent.expr.dims.length ∧
       child.expr.dims.length + slices.countP Option.isSome = parent.expr.dims.length ∧
       tr.offsets.all isConstZero = true ∧
       (∀ d < child.expr.dims.length, tr.permutation[d]? = some (some (unslicedDim slices d)))
     | .transposeView perm noCrop =>
       tr.isPadded = false ∧
       perm = tr.permutation ∧
       child.expr.dims.length = parent.expr.dims.length ∧
       isBijectivePerm child.expr.dims.length perm = true ∧
       tr.offsets.all isConstZero = true ∧
       (tr.isForward = true → hasAnyFold fp parentSym = false) ∧
       (noCrop = true → tr.isForward = true ∧
         ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
           rn.isInput = true ∨ rn.isConstant = true)
     | .shiftedMakeBuffer offs inh =>
       offs = tr.offsets ∧ inh = tr.inheritFold ∧
       child.expr.dims.length = parent.expr.dims.length ∧
       isIdentityPerm child.expr.dims.length tr.permutation = true ∧
       (∃ rn, fp.base.findNode? (af.findRoot parentSym) = some rn ∧
         rn.isInput = false ∧ rn.isOutput = false ∧ rn.isConstant = false) ∧
       af.chainIsDiagonal parentSym = true ∧
       (∀ d < child.expr.dims.length,
         (tr.isForward = true →
           (inh.getD d false = true ↔ (fp.dimFoldAt parentSym d).isSome = true) ∧
           (inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true)) ∧
         (tr.isForward = false → inh.getD d false = false))) ∧
    (∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
      tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
      if tr.isForward then
        ∀ (c : Coord),
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims c) e
            | none => Except.error .outOfBounds) =
          Except.ok (evalEdgeMap tr parent.expr.dims.length offVals sliceVals c)
      else
        (∀ (c : Coord),
          let cP := evalEdgeMap tr parent.expr.dims.length offVals sliceVals c
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) =
          Except.ok ((List.range child.expr.dims.length).map fun d => c.getD d 0)) ∧
        (∀ (cP cSrc : Coord),
          (∀ d v, sliceVals[d]? = some (some v) → cP.getD d 0 = v) →
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) = Except.ok cSrc →
          evalEdgeMap tr parent.expr.dims.length offVals sliceVals cSrc =
            (List.range parent.expr.dims.length).map fun d => cP.getD d 0)) ∧
    (∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
      (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
      evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
      ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals) ∧
    (tr.isForward = true → tr.outputSlice = [])

/-- Loop invariant maintained throughout Stage 3b's fixpoint edge commitment (before fresh symbol assignment). -/
structure ForestStateInv (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest) : Prop where
  acyclic : ForestAcyclic af
  grown_nodup : af.wasGrown.Nodup
  grown_valid : ∀ v ∈ af.wasGrown,
    ∃ n pBox origBox, GrownBufValid fp af v n pBox origBox
  grown_has_child : ∀ v ∈ af.wasGrown, hasAliasChild af v = true
  physBounds_only_grown : ∀ v, (af.physBoundsOf? v).isSome = true → v ∈ af.wasGrown
  trees_call_pad_disjoint :
    ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          af.findRoot o1.buffer ≠ af.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          af.findRoot inp.buffer ≠ af.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          af.findRoot padInp.buffer ≠ af.findRoot o.buffer ∧
          (af.findRoot srcInp.buffer ≠ af.findRoot o.buffer ∨
            ∃ c p tr, (c, p, tr) ∈ af.parentOf ∧ tr.copyFunc = f.id ∧ tr.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            af.isEliminatedEdge f.id i = false →
            af.findRoot inp.buffer ≠ af.findRoot o.buffer
  eliminated_valid : ∀ fid idx, (fid, idx) ∈ af.eliminatedEdges →
    ∃ child parent tr, (child, parent, tr) ∈ af.parentOf ∧
      tr.copyFunc = fid ∧ tr.inputIdx = idx ∧ tr.isPadded = false
  tree_at_most_one_padded :
    ∀ c1 p1 tr1 c2 p2 tr2,
      (c1, p1, tr1) ∈ af.parentOf → (c2, p2, tr2) ∈ af.parentOf →
      af.findRoot p1 = af.findRoot p2 →
      tr1.isPadded = true → tr2.isPadded = true → c1 = c2
  extOut_tree_producers_total :
    ∀ b ∈ spec.buffers, b.sym ∉ spec.outputs →
      af.findRoot b.sym ∈ spec.outputs →
      ∀ f, spec.findProducer? b.sym = some f → ∀ copyOp, f.kind ≠ .copy copyOp false
  edges_valid : ∀ child parent tr, (child, parent, tr) ∈ af.parentOf →
    AliasEdgeValid spec fp af child parent tr
  edges_offsets_eval_ok :
    ∀ child parent tr, (child, parent, tr) ∈ af.parentOf →
      ∀ sf sinp o, fp.base.findSanFunc? tr.copyFunc = some sf →
        sf.orig.outputs = [o] → sf.inputs[tr.inputIdx]? = some sinp →
        ∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
          (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
          evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
          ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals
  grown_eval_ok :
    ∀ v ∈ af.wasGrown,
      ∃ n pBox origBox cSym tr cBox,
        fp.base.findNode? v = some n ∧
        af.physBoundsOf? v = some pBox ∧
        fp.rawBoundsAt n.storeAt v = some origBox ∧
        (cSym, v, tr) ∈ af.parentOf ∧
        fp.rawBoundsAt n.storeAt cSym = some cBox ∧
        ∀ fnEnv env eOrig eChild offVals,
          evalPureBox fnEnv env origBox = .ok eOrig →
          evalPureBox fnEnv env cBox = .ok eChild →
          tr.offsets.mapM (evalPureInt fnEnv env) = .ok offVals →
          ∃ ePBox, evalPureBox fnEnv env pBox = .ok ePBox
  forward_outputSlice_nil : ∀ c p tr, (c, p, tr) ∈ af.parentOf → tr.isForward = true → tr.outputSlice = []

/-! #### Private Forest-Congruence, Edge-Transport & Peeling Helpers -/

private theorem if_none_left {α : Type} {b : Bool} {e : Option α} {x : α} :
    ((if b then none else e) = some x) ↔ b = false ∧ e = some x := by cases b <;> simp
private theorem if_none_right {α : Type} {b : Bool} {e : Option α} {x : α} :
    ((if b then e else none) = some x) ↔ b = true ∧ e = some x := by cases b <;> simp
local macro "peel_bool " h:ident : tactic =>
  `(tactic| simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', Bool.not_eq_false',
      Bool.and_eq_false_iff, Bool.or_eq_false_iff,
      decide_eq_true_eq, beq_iff_eq, beq_eq_false_iff_ne, bne_iff_ne, bne_eq_false_iff_eq] at $h:ident)
private theorem parentOf?_eq_none_of_isAliased {af : AliasForest} {v : Var} (h : af.isAliased v = false) :
    af.parentOf? v = none := by unfold AliasForest.isAliased at h; cases h0 : af.parentOf? v <;> simp [h0] at h ⊢
private theorem forestFuel_congr {af1 af2 : AliasForest} (h : af1.parentOf = af2.parentOf) :
    ∀ k v, af1.findRootFuel k v = af2.findRootFuel k v ∧
      af1.aliasDepthFuel k v = af2.aliasDepthFuel k v ∧ af1.chainIsDiagonalFuel k v = af2.chainIsDiagonalFuel k v
  | 0, _ => ⟨rfl, rfl, rfl⟩
  | k + 1, v => by
    have hP : af1.parentOf? v = af2.parentOf? v := by simp [AliasForest.parentOf?, h]
    simp only [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, AliasForest.chainIsDiagonalFuel, hP]
    cases af2.parentOf? v with
    | none => simp
    | some pr => obtain ⟨hR, hD, hC⟩ := forestFuel_congr h k pr.1; dsimp only; refine ⟨hR, congrArg (1 + ·) hD, ?_⟩; cases pr.2.emitKind <;> first | exact hC | rfl
private theorem forest_parentOf_congr {af1 af2 : AliasForest} (h : af1.parentOf = af2.parentOf) (v : Var) :
    af1.findRoot v = af2.findRoot v ∧ af1.aliasDepth v = af2.aliasDepth v ∧ af1.chainIsDiagonal v = af2.chainIsDiagonal v := by
  unfold AliasForest.findRoot AliasForest.aliasDepth AliasForest.chainIsDiagonal; rw [h]; exact forestFuel_congr h _ v
private theorem aliasDepth_edge {af : AliasForest} (hA : ForestAcyclic af)
    {u p : Var} {t : AliasTransform} (hm : (u, p, t) ∈ af.parentOf) : af.aliasDepth u = 1 + af.aliasDepth p := by
  have hP := (parentOf?_eq_some_iff hA.1).mpr hm
  rw [← ((forestAcyclic_props hA).2.2 (af.parentOf.length + 2) u (by omega)).2]; simp [AliasForest.aliasDepth, AliasForest.aliasDepthFuel, hP]
private theorem mem_zipIdx_of_getElem? {α : Type _} {xs : List α} {i : Nat} {x : α} (h : xs[i]? = some x) :
    (x, i) ∈ xs.zipIdx := by obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp h; rw [List.mem_iff_getElem]; exact ⟨i, by simp [hi], by simp⟩
private theorem hasAnyFoldOrSlide_of_dimFoldAt {fp : FoldedPipeline} {v : Var} {d : Nat} {fi : DimFoldInfo}
    (h : fp.dimFoldAt v d = some fi) : hasAnyFoldOrSlide fp v = true := by
  unfold FoldedPipeline.dimFoldAt at h; unfold hasAnyFoldOrSlide
  cases hBF : fp.findBufFold? v with
  | none => simp [hBF] at h
  | some bf =>
    simp only [hBF, Option.bind_some] at h ⊢
    cases hG : bf.foldFactors[d]? with
    | none => simp [hG] at h
    | some x => simp only [hG, Option.bind_some, id_eq] at h; subst x; simp only [Bool.or_eq_true, List.any_eq_true]; exact Or.inl ⟨some fi, List.mem_of_getElem? hG, rfl⟩
private theorem transportEdgeValid_sameRoot {spec : PipelineSpec} {fp : FoldedPipeline}
    {af af' : AliasForest} {c p : Var} {tr : AliasTransform} (hev : AliasEdgeValid spec fp af c p tr)
    (hRootEq : af'.findRoot p = af.findRoot p) (hDiagEq : af'.chainIsDiagonal p = af.chainIsDiagonal p)
    (hParP : af'.parentOf? p = af.parentOf? p) (hElimMono : ∀ x ∈ af.eliminatedEdges, x ∈ af'.eliminatedEdges)
    (hCGrown : af'.isGrown c = af.isGrown c) (hPhysP : af'.physBoundsOf? p = af.physBoundsOf? p)
    (hWasP : p ∈ af'.wasGrown ↔ p ∈ af.wasGrown)
    (hNoNewChild : tr.isPadded = true → tr.isForward = true → ∀ c' p' t', (c', p', t') ∈ af'.parentOf → p' = c → False) :
    AliasEdgeValid spec fp af' c p tr := by
  obtain ⟨ch, pa, sf, sinp, o, h1, h2, h3, h4, h5, ep⟩ := hev.unpack
  refine AliasEdgeValid.ofProps h1 h2 h3 h4 h5
    { ep with
      unpadded_eliminated := fun hp => hElimMono _ (ep.unpadded_eliminated hp), emitKind_valid := ?_, child_notGrown := hCGrown.trans ep.child_notGrown
      paddedProps := fun hp => let hP := ep.paddedProps hp; { hP with
        root_noFoldOrSlide := hRootEq.symm ▸ hP.root_noFoldOrSlide, fwd_parentUnaliased := fun hf => hParP.trans (hP.fwd_parentUnaliased hf), fwd_child_noChildren := hNoNewChild hp }
      extRootProps := fun rn hRn hExt => ep.extRootProps rn (hRootEq ▸ hRn) hExt
      mutRootProps := fun rn hRn hNI hNC => let hN := ep.mutRootProps rn (hRootEq ▸ hRn) hNI hNC; { hN with
        rootFold_shifted := fun h => hN.rootFold_shifted (hRootEq ▸ h), foldOrSlide_forward := fun h => hN.foldOrSlide_forward (hRootEq ▸ h)
        foldOrSlide_unpadded := fun h => hN.foldOrSlide_unpadded (hRootEq ▸ h), foldOrSlide_parentUnaliased := fun h => hParP.trans (hN.foldOrSlide_parentUnaliased (hRootEq ▸ h))
        foldOrSlide_notLoopCropped := fun h => hN.foldOrSlide_notLoopCropped (hRootEq ▸ h), foldOrSlide_foldConsumers := fun h => hN.foldOrSlide_foldConsumers (hRootEq ▸ h)
        foldOrSlide_slideConsumers := fun h => hN.foldOrSlide_slideConsumers (hRootEq ▸ h)
        boundsProps := fun cAP pO h1 h2 => let hB := hN.boundsProps cAP pO h1 h2
          ⟨hB.multiInput_safe, hB.bwd_outputCrop_sub, fun hNG => hB.notGrown_sub_orig (fun ⟨hf, hp, hm⟩ => hNG ⟨hf, hp, hWasP.mpr hm⟩), fun pPhys hP => hB.covers_phys pPhys (hPhysP ▸ hP)⟩ } }
  have hEk := ep.emitKind_valid; unfold AliasEdgeEmitKindValid at hEk ⊢
  cases hEt : tr.emitKind <;> simp only [hEt] at hEk ⊢ <;> try exact hEk
  exact { hEk with root_internal := hRootEq.symm ▸ hEk.root_internal, chain_diag := hDiagEq.trans hEk.chain_diag }

/-! #### Core Forest Lemmas -/

theorem forestStateInv_empty {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) :
    ForestStateInv spec fp AliasForest.empty := by
  have hv := hfv.base_valid.resolved_valid
  have hInpNeOut : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs, ∀ o ∈ f.outputs, inp.buffer ≠ o.buffer := fun f hf inp hinp o ho hEq => by
    obtain ⟨_, _, h1, h2, _⟩ := hv.order_dep f hf f hf ⟨inp, hinp, hEq ▸ findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hf ho⟩
    rw [h1, Option.some.injEq] at h2; omega
  refine ⟨⟨List.nodup_nil, fun _ => 0, by simp [AliasForest.empty]⟩, List.nodup_nil, by simp [AliasForest.empty],
    by simp [AliasForest.empty], by simp [AliasForest.empty, AliasForest.physBoundsOf?, getBoxAssoc], ?_,
    by simp [AliasForest.empty], by simp [AliasForest.empty], fun _ _ hNO hRO => absurd hRO hNO,
    by simp [AliasForest.empty], by simp [AliasForest.empty], by simp [AliasForest.empty], by simp [AliasForest.empty]⟩
  intro f hf; cases hk : f.kind with
  | call _ _ _ =>
    refine ⟨fun j1 j2 o1 o2 hne hj1 hj2 hEq => hne ?_, fun inp hinp o ho => hInpNeOut f hf inp hinp o ho⟩
    obtain ⟨l₁, l₂, hSp⟩ := List.append_of_mem hf; have hAll := hv.all_out_bufs_nodup
    rw [hSp, List.flatMap_append, List.flatMap_cons, List.nodup_append, List.nodup_append] at hAll
    exact nodup_getElem?_inj hAll.2.1.1 (x := o2.buffer) (by simp [hj1, show o1.buffer = o2.buffer from hEq]) (by simp [hj2])
  | copy _ isPadded => cases isPadded with
    | true => intro src pad o hI hO; exact ⟨hInpNeOut f hf pad (by simp [hI]) o (by simp [hO]), Or.inl (hInpNeOut f hf src (by simp [hI]) o (by simp [hO]))⟩
    | false => intro o hO _ inp hI _; exact hInpNeOut f hf inp (List.mem_of_getElem? hI) o (by simp [hO])

/-- If `(c, p, tr) ∈ af.parentOf` and `af.findRoot p = r`, then `hasAliasChild af r = true`. -/
theorem hasAliasChild_of_edge_root {af : AliasForest} (hA : ForestAcyclic af)
    {c p r : Var} {tr : AliasTransform}
    (hMem : (c, p, tr) ∈ af.parentOf) (hR : af.findRoot p = r) :
    hasAliasChild af r = true := by
  have hProps := forestAcyclic_props hA
  suffices ∀ d u, af.aliasDepth u = d → af.findRoot u = r → (∃ p' t', (u, p', t') ∈ af.parentOf) → hasAliasChild af r = true from
    this (af.aliasDepth c) c rfl ((hProps.2.1 c p tr hMem).1.trans hR) ⟨p, tr, hMem⟩
  intro d; induction d with
  | zero => rintro u hd _ ⟨p', t', hm⟩; have := (hProps.2.1 u p' t' hm).2; omega
  | succ d' ih =>
    rintro u hd hRu ⟨p', t', hm⟩; have hRpEq := (hProps.2.1 u p' t' hm).1.symm.trans hRu
    cases hPp : af.parentOf? p' with
    | none => exact List.any_eq_true.mpr ⟨(u, p', t'), hm, by simp [(findRoot_of_parentOf?_none hPp).symm.trans hRpEq]⟩
    | some pr => have := aliasDepth_edge hA hm; exact ih p' (by omega) hRpEq ⟨pr.1, pr.2, (parentOf?_eq_some_iff hA.1).mp hPp⟩

/-- Adding a diagonal edge `(child, parent, tr)` with `af.chainIsDiagonal parent = true` preserves
    `chainIsDiagonal = true` for every node in `af`. -/
theorem chainIsDiagonal_add_edge {af : AliasForest} (hA : ForestAcyclic af)
    {child parent : Var} {tr : AliasTransform}
    (hUnaliased : af.parentOf? child = none)
    (hDiff : af.findRoot child ≠ af.findRoot parent)
    (hParDiag : af.chainIsDiagonal parent = true)
    (hEkDiag : match tr.emitKind with | .cropOnly _ | .shiftedMakeBuffer _ _ => true | _ => false) :
    let af' : AliasForest := { af with parentOf := (child, parent, tr) :: af.parentOf }
    ∀ v, af.chainIsDiagonal v = true → af'.chainIsDiagonal v = true := by
  intro af' v hDiagV; obtain ⟨hA', _, hUnch⟩ := forestAcyclic_add_edge hA hUnaliased hDiff (tr := tr)
  by_cases hNe : af.findRoot v ≠ child
  · rw [(hUnch v hNe).2]; exact hDiagV
  · push Not at hNe; have hProps := forestAcyclic_props hA
    suffices ∀ d u, af.aliasDepth u = d → af.findRoot u = child → af.chainIsDiagonal u = true → af'.chainIsDiagonal u = true from
      this (af.aliasDepth v) v rfl hNe hDiagV
    intro d; induction d with
    | zero =>
      intro u hd hRu _; cases hPu : af.parentOf? u with
      | some pr => have := (hProps.2.1 u pr.1 pr.2 ((parentOf?_eq_some_iff hA.1).mp hPu)).2; omega
      | none =>
        have hEq : u = child := (findRoot_of_parentOf?_none hPu).symm.trans hRu; subst hEq
        rw [chainIsDiagonal_step hA' (by dsimp [af']; exact List.mem_cons_self)]
        have hParUnch := (hUnch parent (fun h => hDiff ((findRoot_of_parentOf?_none hUnaliased).trans h.symm))).2
        cases hEk : tr.emitKind <;> simp_all
    | succ d' ih =>
      intro u hd hRu hDu; cases hPu : af.parentOf? u with
      | none => have : af.aliasDepth u = 0 := (by simp [AliasForest.aliasDepth, AliasForest.aliasDepthFuel, hPu]); omega
      | some pr =>
        have hMem := (parentOf?_eq_some_iff hA.1).mp hPu; have := aliasDepth_edge hA hMem
        rw [chainIsDiagonal_step hA hMem] at hDu; rw [chainIsDiagonal_step hA' (by dsimp [af']; exact List.mem_cons_of_mem _ hMem)]
        cases hEt : pr.2.emitKind <;> simp only [hEt] at hDu ⊢ <;>
          first | cases hDu | exact ih pr.1 (by omega) ((hProps.2.1 u pr.1 pr.2 hMem).1.symm.trans hRu) hDu

/-- Helper: adding edge `(child, parent, tr)` preserves `trees_call_pad_disjoint` when
    `callAndPadTreesDisjoint spec afPre childRoot parentRoot = true`. -/
theorem callAndPadTreesDisjoint_step {spec : PipelineSpec} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (hNewRoot : ∀ v, ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).findRoot v =
      if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v)
    (hDisjOld : ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          af.findRoot o1.buffer ≠ af.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          af.findRoot inp.buffer ≠ af.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          af.findRoot padInp.buffer ≠ af.findRoot o.buffer ∧
          (af.findRoot srcInp.buffer ≠ af.findRoot o.buffer ∨
            ∃ c p tr, (c, p, tr) ∈ af.parentOf ∧ tr.copyFunc = f.id ∧ tr.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            af.isEliminatedEdge f.id i = false →
            af.findRoot inp.buffer ≠ af.findRoot o.buffer)
    (hCheck : callAndPadTreesDisjoint spec
      (if tr.isPadded then af else { af with eliminatedEdges := (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges })
      childSym (af.findRoot parentSym) (if tr.isPadded then some tr.copyFunc else none) = true)
    (af' : AliasForest)
    (hParEq : af'.parentOf = (childSym, parentSym, tr) :: af.parentOf)
    (hElimEq : af'.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges) :
    ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          af'.findRoot o1.buffer ≠ af'.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          af'.findRoot inp.buffer ≠ af'.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          af'.findRoot padInp.buffer ≠ af'.findRoot o.buffer ∧
          (af'.findRoot srcInp.buffer ≠ af'.findRoot o.buffer ∨
            ∃ c p tr', (c, p, tr') ∈ af'.parentOf ∧ tr'.copyFunc = f.id ∧ tr'.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            af'.isEliminatedEdge f.id i = false →
            af'.findRoot inp.buffer ≠ af'.findRoot o.buffer := by
  have hFindEq : ∀ v, af'.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v :=
    fun v => (forest_parentOf_congr (af2 := { af with parentOf := (childSym, parentSym, tr) :: af.parentOf }) hParEq v).1.trans (hNewRoot v)
  let afPre := if tr.isPadded then af else { af with eliminatedEdges := (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges }
  have hPreParEq : afPre.parentOf = af.parentOf := by dsimp [afPre]; cases tr.isPadded <;> rfl
  have hPreElim : ∀ fid i, afPre.isEliminatedEdge fid i = af'.isEliminatedEdge fid i := fun fid i => by
    unfold AliasForest.isEliminatedEdge; rw [hElimEq]; dsimp [afPre]; cases tr.isPadded <;> rfl
  have hPairDisj : ∀ u w, af.findRoot u ≠ af.findRoot w →
      (!(((afPre.findRoot u == childSym) && (afPre.findRoot w == af.findRoot parentSym)) ||
         ((afPre.findRoot u == af.findRoot parentSym) && (afPre.findRoot w == childSym)))) = true →
      af'.findRoot u ≠ af'.findRoot w := fun u w hOld hNC hEq => by
    rw [(forest_parentOf_congr hPreParEq u).1, (forest_parentOf_congr hPreParEq w).1] at hNC; rw [hFindEq u, hFindEq w] at hEq
    by_cases hu : af.findRoot u = childSym <;> by_cases hw : af.findRoot w = childSym <;> simp_all
  change callAndPadTreesDisjoint spec afPre childSym (af.findRoot parentSym) (if tr.isPadded then some tr.copyFunc else none) = true at hCheck
  unfold callAndPadTreesDisjoint at hCheck; intro f hf; have hCf := List.all_eq_true.mp hCheck f hf; have hOf := hDisjOld f hf
  cases hk : f.kind with
  | call _ _ _ =>
    rw [hk] at hCf hOf; simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at hCf
    refine ⟨fun j1 j2 o1 o2 hne hj1 hj2 => (hCf.1 (o1.buffer, j1) (mem_zipIdx_of_getElem? (by simp [hj1])) (o2.buffer, j2)
        (mem_zipIdx_of_getElem? (by simp [hj2]))).elim (fun h => absurd h hne) (hPairDisj _ _ (hOf.1 j1 j2 o1 o2 hne hj1 hj2)),
      fun inp hinp o ho => hPairDisj _ _ (hOf.2 inp hinp o ho)
        (hCf.2 inp.buffer (List.mem_map.mpr ⟨inp, hinp, rfl⟩) o.buffer (List.mem_map.mpr ⟨o, ho, rfl⟩))⟩
  | copy _ isPadded => cases isPadded with
    | true =>
      rw [hk] at hCf hOf; intro srcInp padInp o hIns hOuts; rw [hIns, hOuts] at hCf
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hCf; obtain ⟨hPadOld, hSrcOld⟩ := hOf srcInp padInp o hIns hOuts
      refine ⟨hPairDisj _ _ hPadOld hCf.1, hSrcOld.elim (fun hDisjS => ?_) (fun ⟨c, p, t, hm, h1, h2⟩ => Or.inr ⟨c, p, t, hParEq ▸ List.mem_cons_of_mem _ hm, h1, h2⟩)⟩
      rcases hCf.2 with (hNewP | hAnyP) | hNCS
      · cases htp : tr.isPadded with
        | false => simp [htp] at hNewP
        | true => simp only [htp, ↓reduceIte, Option.some.injEq] at hNewP; exact Or.inr ⟨childSym, parentSym, tr, hParEq ▸ List.mem_cons_self, hNewP, htp⟩
      · obtain ⟨⟨c, p, t⟩, hm, ht⟩ := List.any_eq_true.mp hAnyP; simp only [Bool.and_eq_true, beq_iff_eq] at ht
        exact Or.inr ⟨c, p, t, hParEq ▸ List.mem_cons_of_mem _ (hPreParEq ▸ hm), ht.1, ht.2⟩
      · exact Or.inl (hPairDisj _ _ hDisjS hNCS)
    | false =>
      rw [hk] at hCf hOf; intro o hOuts i inp hInp hNotElim'; rw [hOuts] at hCf
      have hNotElimOld : af.isEliminatedEdge f.id i = false := by
        unfold AliasForest.isEliminatedEdge at hNotElim' ⊢; rw [hElimEq] at hNotElim'
        cases htp : tr.isPadded with
        | true => simpa [htp] using hNotElim'
        | false => simp only [htp, Bool.false_eq_true, ↓reduceIte, List.any_cons, Bool.or_eq_false_iff] at hNotElim'; exact hNotElim'.2
      have hC := List.all_eq_true.mp hCf (inp, i) (mem_zipIdx_of_getElem? hInp)
      dsimp only at hC; rw [hPreElim, hNotElim', Bool.false_or] at hC; exact hPairDisj _ _ (hOf o hOuts i inp hInp hNotElimOld) hC

/-! #### Modular Context & Obligations for `tryCommitAlias_preserves` -/

/-- Shared context extracted from the common guards (checks 1..3) of `tryCommitAlias`. -/
private structure CommitCtx (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (childSym parentSym : Var) (tr : AliasTransform)
    (child parent rootNode : BufferNode) (sinp : SanitizedFuncInput) (o : FuncOutput) where
  hfv : FoldedValid spec fp
  hInv : ForestStateInv spec fp af
  hSpec : TransformBuiltSpec spec fp af sf childSym parentSym tr
  hNodes : fp.base.findNode? childSym = some child ∧ fp.base.findNode? parentSym = some parent ∧
    fp.base.findNode? (af.findRoot parentSym) = some rootNode
  hSfInfo : fp.base.findSanFunc? tr.copyFunc = some sf ∧ sf.orig.outputs = [o] ∧
    sf.inputs[tr.inputIdx]? = some sinp ∧ tr.copyFunc = sf.orig.id
  hCNotExt : child.isInput = false ∧ child.isOutput = false ∧ child.isConstant = false
  hBasic : (spec.findProducer? childSym).isSome = true ∧ af.parentOf? childSym = none ∧
    af.findRoot childSym ≠ af.findRoot parentSym ∧ isForwardPaddedChild af parentSym = false ∧
    spec.loops.Ancestor parent.storeAt child.storeAt ∧ exprBeq child.elemSize parent.elemSize = true
  hDisjOk : callAndPadTreesDisjoint spec
    (if tr.isPadded then af else { af with eliminatedEdges := (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges })
    childSym (af.findRoot parentSym) (if tr.isPadded then some tr.copyFunc else none) = true
  hCropOk : (tr.isPadded = false → unpaddedInputCropSafe fp.base sf sinp = true) ∧
    (tr.isPadded = true → paddedInputCropSafe fp sinp (if tr.isForward then parent else child) = true)
  hParentStLt : parent.storeAt < spec.loops.size
  childOrigBox : BoxExpr
  parentOrigBox : BoxExpr
  hChildOrig : fp.rawBoundsAt child.storeAt childSym = some childOrigBox ∧ childOrigBox.length = child.expr.dims.length
  hParOrig : fp.rawBoundsAt parent.storeAt parentSym = some parentOrigBox ∧
    parentOrigBox.length = parent.expr.dims.length ∧ BoxSafe (OkVarAtFoldScope fp parent.storeAt) parentOrigBox ∧
    (parentSym ∉ spec.inputs → isBoundedBox parentOrigBox = true)

namespace CommitCtx

section Helpers
variable {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest} {sf : SanitizedFunc}
  {childSym parentSym : Var} {tr : AliasTransform} {child parent rootNode : BufferNode}
  {sinp : SanitizedFuncInput} {o : FuncOutput}

set_option quotPrecheck false in
local notation "Ctx" => CommitCtx spec fp af sf childSym parentSym tr child parent rootNode sinp o

private def afEdge (_ : Ctx) : AliasForest := { af with parentOf := (childSym, parentSym, tr) :: af.parentOf }
private def afNoGrow (_ : Ctx) : AliasForest :=
  { af with parentOf := (childSym, parentSym, tr) :: af.parentOf, eliminatedEdges := if tr.isPadded then af.eliminatedEdges else (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
private def ChainOk (_ : Ctx) : Prop :=
  hasAliasChild af childSym = true → rootNode.isInput = false ∧ rootNode.isConstant = false ∧
    hasAnyFoldOrSlide fp (af.findRoot parentSym) = false ∧ hasAnyFoldOrSlide fp childSym = false ∧ treeHasNoPaddedChild af childSym = true ∧
    (treeHasShiftedMakeBuffer af childSym = true → rootNode.isOutput = false ∧ af.chainIsDiagonal parentSym = true ∧
      match tr.emitKind with | .cropOnly _ | .shiftedMakeBuffer _ _ => true | _ => false)
private def ExtOk (_ : Ctx) : Prop :=
  ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn → (rn.isInput = true ∨ rn.isConstant = true) → AliasEdgeExtRootProps spec fp childSym tr rn
private def PadOk (_ : Ctx) (af' : AliasForest) : Prop :=
  tr.isPadded = true → hasAnyFoldOrSlide fp (af.findRoot parentSym) = false ∧ hasAnyFoldOrSlide fp parentSym = false ∧
    (tr.isForward = true → parent.storeAt = child.storeAt ∧ af'.parentOf? parentSym = none ∧
      parent.isInput = false ∧ parent.isOutput = false ∧ parent.isConstant = false ∧ hasAliasChild af childSym = false)
private def MutOk (_ : Ctx) (af' : AliasForest) : Prop :=
  ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn → rn.isInput = false → rn.isConstant = false →
    (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true →
      tr.isForward = true ∧ tr.isPadded = false ∧ af'.parentOf? parentSym = none ∧ isLoopCroppedAnywhere fp.base childSym = false ∧
      (∀ d fi, fp.dimFoldAt parentSym d = some fi → allConsumersInLoop fp.base fi.loopRef childSym = true) ∧
      (∀ si, fp.slideInfoOf parentSym = some si → allConsumersInLoop fp.base si.loopRef childSym = true)) ∧
    (∀ cAP pO, fp.rawBoundsAt parent.storeAt childSym = some cAP → fp.rawBoundsAt parent.storeAt parentSym = some pO →
      AliasEdgeMutRootBoundsProps af' parentSym tr parent sf sinp cAP pO) ∧
    (∀ r, 1 ≤ r → r < fp.base.spec.loops.size →
      fp.base.spec.loops.Ancestor parent.storeAt (fp.base.spec.loops.parentOf r) →
      (fp.base.spec.loops.Ancestor r (fp.base.resolved.storeAt childSym) ∨
        fp.base.spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id)) →
      fp.isStaticSerialLoop r = false →
      tr.isPadded = false ∧
      ∀ rC rP, fp.rawBoundsAt r childSym = some rC → fp.rawBoundsAt r parentSym = some rP →
        proveBoxSubset (mapChildBoxToParent tr rC parent.expr.dims.length) rP = true)

private theorem rootChild (ctx : Ctx) : af.findRoot childSym = childSym := findRoot_of_parentOf?_none ctx.hBasic.2.1
private theorem parRootNeChild (ctx : Ctx) : af.findRoot parentSym ≠ childSym := fun h => ctx.hBasic.2.2.1 (ctx.rootChild.trans h.symm)
private theorem parNeChild (ctx : Ctx) : parentSym ≠ childSym := fun h => ctx.parRootNeChild (h ▸ ctx.rootChild)
private theorem addEdge (ctx : Ctx) :
    ForestAcyclic ctx.afEdge ∧
    (∀ v, ctx.afEdge.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v) ∧
    (∀ v, af.findRoot v ≠ childSym → ctx.afEdge.findRoot v = af.findRoot v ∧ ctx.afEdge.chainIsDiagonal v = af.chainIsDiagonal v) :=
  forestAcyclic_add_edge ctx.hInv.acyclic ctx.hBasic.2.1 ctx.hBasic.2.2.1 (tr := tr)
private theorem rootStep (ctx : Ctx) {af' : AliasForest} (hPar : af'.parentOf = ctx.afEdge.parentOf) (v : Var) :
    af'.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v := (forest_parentOf_congr hPar v).1.trans (ctx.addEdge.2.1 v)
private theorem diagUnch (ctx : Ctx) {af' : AliasForest} (hPar : af'.parentOf = ctx.afEdge.parentOf) (v : Var) (hNe : af.findRoot v ≠ childSym) :
    af'.chainIsDiagonal v = af.chainIsDiagonal v := (forest_parentOf_congr hPar v).2.2.trans (ctx.addEdge.2.2 v hNe).2
private theorem parOfNe (ctx : Ctx) {af' : AliasForest} (hPar : af'.parentOf = ctx.afEdge.parentOf) (u : Var) (hne : u ≠ childSym) :
    af'.parentOf? u = af.parentOf? u := by unfold AliasForest.parentOf?; rw [hPar, afEdge, List.find?_cons, beq_false_of_ne hne.symm]
private theorem notGrownOfNoChild (ctx : Ctx) (hNoCh : hasAliasChild af childSym = false) : childSym ∉ af.wasGrown :=
  fun hm => by have := ctx.hInv.grown_has_child childSym hm; rw [hNoCh] at this; cases this
private theorem extOkOfMut (ctx : Ctx) (hNI : rootNode.isInput = false) (hNC : rootNode.isConstant = false) : ctx.ExtOk :=
  fun rn hRn hExt => by rw [ctx.hNodes.2.2, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hNI, hNC] at h
private theorem afNoGrow_unpad (ctx : Ctx) (h : tr.isPadded = false) :
    { af with parentOf := (childSym, parentSym, tr) :: af.parentOf, eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges } = ctx.afNoGrow := by simp [afNoGrow, h]
private theorem afNoGrow_pad (ctx : Ctx) (h : tr.isPadded = true) :
    { af with parentOf := (childSym, parentSym, tr) :: af.parentOf } = ctx.afNoGrow := by simp [afNoGrow, h]

private theorem childAtParProps (ctx : Ctx) (cAP : BoxExpr) (hCAP : fp.rawBoundsAt parent.storeAt childSym = some cAP) :
    (mapChildBoxToParent tr cAP parent.expr.dims.length).length = parent.expr.dims.length ∧
    BoxSafe (OkVarAtFoldScope fp parent.storeAt) (mapChildBoxToParent tr cAP parent.expr.dims.length) ∧
    isBoundedBox (mapChildBoxToParent tr cAP parent.expr.dims.length) = true := by
  obtain ⟨ch, pa, _, _, _, _, hCh', hPa', _, _, _, _, _, _, _, _, hPermLen, _, _, hOffSafe, hSlSafe, hEkSpec, _, _, _⟩ := ctx.hSpec
  rw [ctx.hNodes.1, Option.some.injEq] at hCh'; subst ch; rw [ctx.hNodes.2.1, Option.some.injEq] at hPa'; subst pa
  have hChInfo := findNode?_basic ctx.hfv ctx.hNodes.1
  obtain ⟨rawB, _, hRawB, _, hLenB, _, hSafeB, _, hBndB⟩ := ctx.hfv.bounds_complete parent.storeAt ctx.hParentStLt child.expr hChInfo.expr_mem
  rw [hChInfo.expr_sym_eq] at hRawB hBndB; rw [hRawB, Option.some.injEq] at hCAP; subst cAP
  have hBndTrue : isBoundedBox rawB = true := (hBndB fun hm => by have := hChInfo.isInput_eq.symm; rw [decide_eq_true_eq.mpr hm, ctx.hCNotExt.1] at this; cases this).1
  refine ⟨?_, ?_, ?_⟩
  · apply mapChildBoxToParent_length; cases hEt : tr.emitKind <;> simp only [hEt] at hEkSpec ⊢; omega
  · apply mapChildBoxToParent_safe hSafeB
      (fun off h => exprSafe_mono (fun _ hv => okVarAtScope_zero_to_foldScope ctx.hfv ctx.hParentStLt hv) (hOffSafe off h))
      (fun s? hs? e he => exprSafe_mono (fun _ hv => okVarAtScope_zero_to_foldScope ctx.hfv ctx.hParentStLt hv) (hSlSafe s? hs? e he))
    cases hEt : tr.emitKind <;> simp only [hEt] at hEkSpec ⊢; exact hEkSpec.2.2.2.1; exact hEkSpec.1
  · apply mapChildBoxToParent_bounded hBndTrue; cases hEt : tr.emitKind <;> simp only [hEt] at hEkSpec ⊢
    · omega
    · exact ⟨hEkSpec.2.2.2.2.1, by omega⟩
    · intro pd _ cd hF; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk; have : _ = child.expr.dims.length := hEkSpec.2.1 ▸ hPermLen; simp only [List.length_zipIdx] at hk; omega
    · omega

private theorem covers_phys_of_subset (ctx : Ctx) (cAP : BoxExpr) (hCAP : fp.rawBoundsAt parent.storeAt childSym = some cAP)
    (hSub : proveBoxSubset (mapChildBoxToParent tr cAP parent.expr.dims.length) ctx.parentOrigBox = true) :
    ∀ pPhys, (match af.physBoundsOf? parentSym with | some bx => bx | none => ctx.parentOrigBox) = pPhys →
      ∀ fnEnv env, BoxEvalCovers fnEnv env (mapChildBoxToParent tr cAP parent.expr.dims.length) pPhys := by
  obtain ⟨hMLen, hMSafe, _⟩ := ctx.childAtParProps cAP hCAP; intro pPhys hP fnEnv env
  have hCovOrig := proveBoxSubset_boxEvalCovers (fnEnv := fnEnv) (ρ := env)
    (boxSafe_to_true hMSafe) (boxSafe_to_true ctx.hParOrig.2.2.1) (ctx.hParOrig.2.1.trans hMLen.symm).le hSub
  cases hPh : af.physBoundsOf? parentSym with
  | none => rw [hPh] at hP; subst pPhys; exact hCovOrig
  | some pBox =>
    rw [hPh] at hP; subst pPhys
    obtain ⟨nG, pBoxG, origBoxG, gv⟩ := ctx.hInv.grown_valid parentSym (ctx.hInv.physBounds_only_grown _ (by simp [hPh]))
    have h1 := gv.findNode; rw [ctx.hNodes.2.1, Option.some.injEq] at h1; subst nG
    have h2 := gv.physBounds; rw [hPh, Option.some.injEq] at h2; subst pBoxG
    have h3 := gv.origBounds; rw [ctx.hParOrig.1, Option.some.injEq] at h3; subst origBoxG
    exact fun eM eP hM hP' pt hpt => let ⟨eO, hO, hOinP⟩ := gv.covers_orig fnEnv env eP hP'; hOinP pt (hCovOrig eM eO hM hO pt hpt)

private theorem preserveOldEdges (ctx : Ctx) {af' : AliasForest} (hPar : af'.parentOf = ctx.afEdge.parentOf)
    (hElim : af'.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges)
    (hGrownOldC : ∀ v ∈ af.parentOf.map Prod.fst, af'.isGrown v = af.isGrown v)
    (hPhysOldP : ∀ cOld pOld trOld, (cOld, pOld, trOld) ∈ af.parentOf → af'.physBoundsOf? pOld = af.physBoundsOf? pOld ∧ (pOld ∈ af'.wasGrown ↔ pOld ∈ af.wasGrown))
    (hChainCase : ctx.ChainOk) :
    ∀ cOld pOld trOld, (cOld, pOld, trOld) ∈ af.parentOf → AliasEdgeValid spec fp af' cOld pOld trOld := by
  intro cOld pOld trOld hOldMem
  have hElimMono : ∀ x ∈ af.eliminatedEdges, x ∈ af'.eliminatedEdges := fun x hx => by rw [hElim]; cases tr.isPadded <;> [exact List.mem_cons_of_mem _ hx; exact hx]
  have hGrownC := hGrownOldC cOld (List.mem_map.mpr ⟨(cOld, pOld, trOld), hOldMem, rfl⟩)
  obtain ⟨hPhysP, hWasP⟩ := hPhysOldP cOld pOld trOld hOldMem
  by_cases hROld : af.findRoot pOld ≠ childSym
  · exact transportEdgeValid_sameRoot (ctx.hInv.edges_valid cOld pOld trOld hOldMem)
      (by rw [ctx.rootStep hPar, beq_false_of_ne hROld]; rfl) (ctx.diagUnch hPar pOld hROld)
      (ctx.parOfNe hPar pOld fun h => hROld (h ▸ ctx.rootChild)) hElimMono hGrownC hPhysP hWasP fun hp hf c' p' t' hm hpEq => by
        simp only [hPar, afEdge, List.mem_cons, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩ | hM
        · have hPCOld := (parentOf?_eq_some_iff ctx.hInv.acyclic.1).mpr hOldMem
          have hFwdP := ctx.hBasic.2.2.2.1; rw [hpEq] at hFwdP; simp [isForwardPaddedChild, hPCOld, hp, hf] at hFwdP
        · obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := (ctx.hInv.edges_valid cOld pOld trOld hOldMem).unpack; exact (ep.paddedProps hp).fwd_child_noChildren hf c' p' t' hM hpEq
  · push Not at hROld
    obtain ⟨chO, paO, sfO, sinpO, oO, hChO, hPaO, hSfO, hOutsO, hSinpO, ep⟩ := (ctx.hInv.edges_valid cOld pOld trOld hOldMem).unpack
    obtain ⟨hRnNI, hRnNC, hRnNoFold, hChildNoFold, hNoPadSub, hShiftSub⟩ := hChainCase (hasAliasChild_of_edge_root ctx.hInv.acyclic hOldMem hROld)
    have hRootEq : af'.findRoot pOld = af.findRoot parentSym := by rw [ctx.rootStep hPar, hROld, beq_self_eq_true]; rfl
    have hTrOldNotPad : trOld.isPadded = false := by
      have hAll := List.all_eq_true.mp hNoPadSub (cOld, pOld, trOld) hOldMem; cases h0 : trOld.isPadded <;> simp [hROld, h0] at hAll ⊢
    have hOldNonExt := ep.mutRootProps child (hROld ▸ ctx.hNodes.1) ctx.hCNotExt.1 ctx.hCNotExt.2.2
    have hPOldNoFold : hasAnyFoldOrSlide fp pOld = false := by
      cases h0 : hasAnyFoldOrSlide fp pOld with
      | false => rfl
      | true => have hEq := (findRoot_of_parentOf?_none (hOldNonExt.foldOrSlide_parentUnaliased (Or.inr h0))).symm.trans hROld; subst hEq; rw [hChildNoFold] at h0; cases h0
    have hNoFoldBoth : ¬(hasAnyFoldOrSlide fp (af'.findRoot pOld) = true ∨ hasAnyFoldOrSlide fp pOld = true) := by simp [hRootEq, hRnNoFold, hPOldNoFold]
    have hRnNoFoldPure : hasAnyFold fp (af.findRoot parentSym) = false := by
      unfold hasAnyFoldOrSlide at hRnNoFold; unfold hasAnyFold
      cases hBF : fp.findBufFold? (af.findRoot parentSym) with
      | none => rfl | some _ => simp only [hBF, Bool.or_eq_false_iff] at hRnNoFold; exact hRnNoFold.1
    refine AliasEdgeValid.ofProps hChO hPaO hSfO hOutsO hSinpO
      { ep with
        unpadded_eliminated := fun hp => hElimMono _ (ep.unpadded_eliminated hp), emitKind_valid := ?_
        paddedProps := fun hp => by simp [hTrOldNotPad] at hp, child_notGrown := hGrownC.trans ep.child_notGrown
        extRootProps := fun rn hRn hExt => by rw [hRootEq, ctx.hNodes.2.2, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h
        mutRootProps := fun _ _ _ _ =>
          { noCrop_false := hOldNonExt.noCrop_false, rootFold_shifted := fun hF => by rw [hRootEq, hRnNoFoldPure] at hF; cases hF
            foldOrSlide_forward := fun h => absurd h hNoFoldBoth, foldOrSlide_unpadded := fun h => absurd h hNoFoldBoth, foldOrSlide_parentUnaliased := fun h => absurd h hNoFoldBoth
            foldOrSlide_notLoopCropped := fun h => absurd h hNoFoldBoth, foldOrSlide_foldConsumers := fun h => absurd h hNoFoldBoth, foldOrSlide_slideConsumers := fun h => absurd h hNoFoldBoth
            boundsProps := fun cAP pO h1 h2 => let hB := hOldNonExt.boundsProps cAP pO h1 h2
              ⟨hB.multiInput_safe, hB.bwd_outputCrop_sub, fun _ => hB.notGrown_sub_orig (by simp [hTrOldNotPad]), fun pPhys hP => hB.covers_phys pPhys (hPhysP ▸ hP)⟩
            parallel_loops_safe := hOldNonExt.parallel_loops_safe } }
    have hEkO := ep.emitKind_valid; unfold AliasEdgeEmitKindValid at hEkO ⊢
    cases hEt : trOld.emitKind <;> simp only [hEt] at hEkO ⊢ <;> try exact hEkO
    obtain ⟨hRnNO, hParDiag, hEkDiag⟩ := hShiftSub (List.any_eq_true.mpr ⟨(cOld, pOld, trOld), hOldMem, by simp [hROld, hEt]⟩)
    exact { hEkO with
      root_internal := ⟨rootNode, hRootEq.symm ▸ ctx.hNodes.2.2, hRnNI, hRnNO, hRnNC⟩
      chain_diag := (forest_parentOf_congr hPar pOld).2.2.trans
        (chainIsDiagonal_add_edge ctx.hInv.acyclic ctx.hBasic.2.1 ctx.hBasic.2.2.1 hParDiag hEkDiag pOld hEkO.chain_diag) }

private theorem makeNewEdge (ctx : Ctx) {af' : AliasForest} (hPar : af'.parentOf = ctx.afEdge.parentOf)
    (hElim : af'.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges)
    (hCNoFold : hasAnyFoldOrSlide fp childSym = false) (hCGrown' : af'.isGrown childSym = false)
    (hExtClause : ctx.ExtOk) (hPadClause : ctx.PadOk af') (hNonExtClause : ctx.MutOk af') :
    AliasEdgeValid spec fp af' childSym parentSym tr := by
  obtain ⟨ch, pa, sinp', o', copyOp, _, hCh', hPa', hKind, hOuts', hSinp', _, _, hMultiEq,
    hFwdBufs, hBwdBufs, hPermLen, hOffLen, hInhLen, hOffSafe, hSlSafe, hEkSpec, hCoordEq, _, _⟩ := ctx.hSpec
  rw [ctx.hNodes.1, Option.some.injEq] at hCh'; subst ch; rw [ctx.hNodes.2.1, Option.some.injEq] at hPa'; subst pa
  rw [ctx.hSfInfo.2.1, List.cons.injEq] at hOuts'; rcases hOuts' with ⟨rfl, _⟩; rw [ctx.hSfInfo.2.2.1, Option.some.injEq] at hSinp'; subst sinp'
  have hPRootEq : af'.findRoot parentSym = af.findRoot parentSym := by rw [ctx.rootStep hPar, beq_false_of_ne ctx.parRootNeChild]; rfl
  refine AliasEdgeValid.ofProps ctx.hNodes.1 ctx.hNodes.2.1 ctx.hSfInfo.1 ctx.hSfInfo.2.1 ctx.hSfInfo.2.2.1
    { kind_copy := ⟨copyOp, hKind⟩, fwd_sinp_buf := fun hf => (hFwdBufs hf).1, fwd_out_buf := fun hf => (hFwdBufs hf).2.1
      fwd_notMulti := fun hf => (hFwdBufs hf).2.2.1, fwd_noSlice := fun hf => (hFwdBufs hf).2.2.2.1, fwd_unconstrainedCrop := fun hf => (hFwdBufs hf).2.2.2.2
      bwd_sinp_buf := fun hf => (hBwdBufs hf).1, bwd_out_buf := fun hf => (hBwdBufs hf).2.1
      bwd_noSlice_unless_sliceView := fun hf => (hBwdBufs hf).2.2.1, bwd_outputSlice_eq := fun hf => (hBwdBufs hf).2.2.2
      unpadded_isMulti := hMultiEq, unpadded_eliminated := fun hp => by rw [hElim, hp]; exact List.mem_cons_self
      child_notInput := ctx.hCNotExt.1, child_notOutput := ctx.hCNotExt.2.1, child_notConst := ctx.hCNotExt.2.2
      child_hasProducer := ctx.hBasic.1, storeAt_anc := ctx.hBasic.2.2.2.2.1, elemSize_beq := ctx.hBasic.2.2.2.2.2
      perm_len := hPermLen, offsets_len := hOffLen, inheritFold_len := hInhLen, offsets_safe := hOffSafe, outputSlice_safe := hSlSafe, emitKind_valid := ?_
      coord_eq_fwd := fun hf fnEnv ρ oV sV hO hS c => by have h := hCoordEq fnEnv ρ oV sV hO hS; simp only [hf, ↓reduceIte] at h; exact h c
      coord_eq_bwd_left := fun hf fnEnv ρ oV sV hO hS c => by have h := hCoordEq fnEnv ρ oV sV hO hS; simp only [hf, Bool.false_eq_true, ↓reduceIte] at h; exact h.1 c
      coord_eq_bwd_right := fun hf fnEnv ρ oV sV hO hS cP cSrc hSl hM => by have h := hCoordEq fnEnv ρ oV sV hO hS; simp only [hf, Bool.false_eq_true, ↓reduceIte] at h; exact h.2 cP cSrc hSl hM
      unpadded_inputCrop_safe := ctx.hCropOk.1, child_noFoldOrSlide := hCNoFold, child_notGrown := hCGrown'
      paddedProps := fun hp => let hP := hPadClause hp
        { root_noFoldOrSlide := hPRootEq.symm ▸ hP.1, parent_noFoldOrSlide := hP.2.1, inputCrop_safe := ctx.hCropOk.2 hp
          fwd_storeAt_eq := fun hf => (hP.2.2 hf).1, fwd_parentUnaliased := fun hf => (hP.2.2 hf).2.1
          fwd_parent_notInput := fun hf => (hP.2.2 hf).2.2.1, fwd_parent_notOutput := fun hf => (hP.2.2 hf).2.2.2.1, fwd_parent_notConst := fun hf => (hP.2.2 hf).2.2.2.2.1
          fwd_child_noChildren := fun hf c' p' t' hm hpEq => by
            simp only [hPar, afEdge, List.mem_cons, Prod.mk.injEq] at hm; rcases hm with ⟨_, rfl, _⟩ | hM
            · exact ctx.parNeChild hpEq
            · have : hasAliasChild af childSym = true := List.any_eq_true.mpr ⟨(c', p', t'), hM, by simp [hpEq]⟩; rw [(hP.2.2 hf).2.2.2.2.2] at this; cases this }
      extRootProps := fun rn hRn hExt => hExtClause rn (hPRootEq ▸ hRn) hExt, mutRootProps := fun rn hRn hNI hNC => ?_ }
  · unfold AliasEdgeEmitKindValid; cases hEt : tr.emitKind with
    | cropOnly _ =>
      simp only [hEt] at hEkSpec ⊢; have hE := fun hnc => hExtClause rootNode ctx.hNodes.2.2 ((hEkSpec.2.2.2.2 hnc).2 rootNode ctx.hNodes.2.2)
      exact ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, fun h => (hE h).isForward, fun h => (hE h).unpadded, fun h => (hE h).safeCopy, fun h => (hE h).notLoopCropped⟩
    | sliceView _ => simp only [hEt] at hEkSpec ⊢; exact ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, hEkSpec.2.2.2.2.1, hEkSpec.2.2.2.2.2.1, hEkSpec.2.2.2.2.2.2.1, hEkSpec.2.2.2.2.2.2.2⟩
    | transposeView _ _ =>
      simp only [hEt] at hEkSpec ⊢; have hE := fun hnc => hExtClause rootNode ctx.hNodes.2.2 ((hEkSpec.2.2.2.2.2.2 hnc).2 rootNode ctx.hNodes.2.2)
      exact ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, hEkSpec.2.2.2.1, hEkSpec.2.2.2.2.1, fun h => (hE h).isForward, fun h => (hE h).safeCopy, fun h => (hE h).notLoopCropped⟩
    | shiftedMakeBuffer offs inh =>
      simp only [hEt] at hEkSpec ⊢
      have hInhProps : ∀ d < child.expr.dims.length, (inh.getD d false = true ↔ (fp.dimFoldAt parentSym d).isSome = true) ∧
          (inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true) := fun d hd => by
        cases hFwd0 : tr.isForward with
        | true => exact (hEkSpec.2.2.2.2.2.2 d hd).1 hFwd0
        | false =>
          have hInhF := (hEkSpec.2.2.2.2.2.2 d hd).2 hFwd0; obtain ⟨rn, hRnF, hNI, _, hNC⟩ := hEkSpec.2.2.2.2.1
          have hNoFoldP : (fp.dimFoldAt parentSym d).isSome = false := by
            cases hDF : fp.dimFoldAt parentSym d with
            | none => rfl | some fi => have hT := ((hNonExtClause rn hRnF hNI hNC).1 (Or.inr (hasAnyFoldOrSlide_of_dimFoldAt hDF))).1; simp [hFwd0] at hT
          exact ⟨by rw [hInhF, hNoFoldP], fun h => by rw [hInhF] at h; cases h⟩
      exact ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, hEkSpec.2.2.2.1, hPRootEq.symm ▸ hEkSpec.2.2.2.2.1,
        (ctx.diagUnch hPar parentSym ctx.parRootNeChild).trans hEkSpec.2.2.2.2.2.1, fun d hd => (hInhProps d hd).1, fun d hd => (hInhProps d hd).2⟩
  · rw [hPRootEq] at hRn; have hNE := hNonExtClause rn hRn hNI hNC
    refine
      { noCrop_false := ?_, rootFold_shifted := ?_, boundsProps := hNE.2.1, parallel_loops_safe := hNE.2.2
        foldOrSlide_forward := fun h => (hNE.1 (hPRootEq ▸ h)).1, foldOrSlide_unpadded := fun h => (hNE.1 (hPRootEq ▸ h)).2.1
        foldOrSlide_parentUnaliased := fun h => (hNE.1 (hPRootEq ▸ h)).2.2.1, foldOrSlide_notLoopCropped := fun h => (hNE.1 (hPRootEq ▸ h)).2.2.2.1
        foldOrSlide_foldConsumers := fun h => (hNE.1 (hPRootEq ▸ h)).2.2.2.2.1, foldOrSlide_slideConsumers := fun h => (hNE.1 (hPRootEq ▸ h)).2.2.2.2.2 }
    · cases hEt : tr.emitKind with
      | cropOnly nc => simp only [hEt] at hEkSpec; cases nc with | false => rfl | true => rcases (hEkSpec.2.2.2.2 rfl).2 rn hRn with h | h <;> simp [hNI, hNC] at h
      | transposeView _ nc => simp only [hEt] at hEkSpec; cases nc with | false => rfl | true => rcases (hEkSpec.2.2.2.2.2.2 rfl).2 rn hRn with h | h <;> simp [hNI, hNC] at h
      | sliceView _ | shiftedMakeBuffer _ _ => trivial
    · intro hHasF; rw [hPRootEq] at hHasF
      have hFInfo := hNE.1 (Or.inl (by unfold hasAnyFold at hHasF; unfold hasAnyFoldOrSlide; cases hBF : fp.findBufFold? (af.findRoot parentSym) <;> simp_all))
      rw [findRoot_of_parentOf?_none ((ctx.parOfNe hPar parentSym ctx.parNeChild).symm.trans hFInfo.2.2.1)] at hHasF
      cases hEt : tr.emitKind with
      | shiftedMakeBuffer offs inh => exact ⟨offs, inh, rfl⟩
      | cropOnly _ => simp only [hEt] at hEkSpec; have := hEkSpec.2.2.2.1 hFInfo.1; simp_all
      | transposeView _ _ => simp only [hEt] at hEkSpec; have := hEkSpec.2.2.2.2.2.1 hFInfo.1; simp_all
      | sliceView _ => simp only [hEt] at hEkSpec; have := hEkSpec.1; simp_all

/-- Shared `ForestStateInv` assembly for any commit step `(childSym, parentSym, tr)`. -/
private theorem mkInv (ctx : Ctx) {af' : AliasForest} (hPar : af'.parentOf = ctx.afEdge.parentOf)
    (hElim : af'.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges)
    (hGnd : af'.wasGrown.Nodup) (hGVal : ∀ v ∈ af'.wasGrown, ∃ n pBox origBox, GrownBufValid fp af' v n pBox origBox)
    (hGCh : ∀ v ∈ af'.wasGrown, hasAliasChild af' v = true) (hPhysG : ∀ v, (af'.physBoundsOf? v).isSome = true → v ∈ af'.wasGrown)
    (hGEv : ∀ v ∈ af'.wasGrown, ∃ n pBox origBox cSym t cBox, fp.base.findNode? v = some n ∧ af'.physBoundsOf? v = some pBox ∧
      fp.rawBoundsAt n.storeAt v = some origBox ∧ (cSym, v, t) ∈ af'.parentOf ∧ fp.rawBoundsAt n.storeAt cSym = some cBox ∧
      ∀ fnEnv env eOrig eChild offVals, evalPureBox fnEnv env origBox = .ok eOrig →
        evalPureBox fnEnv env cBox = .ok eChild → t.offsets.mapM (evalPureInt fnEnv env) = .ok offVals → ∃ ePBox, evalPureBox fnEnv env pBox = .ok ePBox)
    (hPadNew : tr.isPadded = true → treeHasNoPaddedChild af (af.findRoot parentSym) = true ∧ treeHasNoPaddedChild af childSym = true)
    (hUnpadChain : tr.isPadded = false → hasAliasChild af childSym = true → treeHasNoPaddedChild af childSym = true)
    (hExtOutTot : rootNode.isOutput = true → treeProducersTotalForExtOut spec af childSym = true)
    (hNewEdge : AliasEdgeValid spec fp af' childSym parentSym tr) (hOldEdges : ∀ c p t, (c, p, t) ∈ af.parentOf → AliasEdgeValid spec fp af' c p t) :
    ForestStateInv spec fp af' := by
  obtain ⟨_, _, sinp', o', _, _, _, _, _, hOuts', hSinp', _, _, _, _, _, _, _, _, _, _, _, _, hOffEvalOk, hFwdOSNil⟩ := ctx.hSpec
  rw [ctx.hSfInfo.2.1, List.cons.injEq] at hOuts'; rcases hOuts' with ⟨rfl, _⟩; rw [ctx.hSfInfo.2.2.1, Option.some.injEq] at hSinp'; subst sinp'
  refine ⟨⟨hPar ▸ ctx.addEdge.1.1, hPar ▸ ctx.addEdge.1.2⟩, hGnd, hGVal, hGCh, hPhysG,
    callAndPadTreesDisjoint_step ctx.addEdge.2.1 ctx.hInv.trees_call_pad_disjoint ctx.hDisjOk af' hPar hElim, ?_, ?_, ?_, ?_, ?_, hGEv, ?_⟩
  · intro fid idx hm; rw [hElim] at hm; cases htp : tr.isPadded with
    | true => rw [htp] at hm; obtain ⟨c, p, t, hmP, h1, h2, h3⟩ := ctx.hInv.eliminated_valid fid idx hm; exact ⟨c, p, t, hPar ▸ List.mem_cons_of_mem _ hmP, h1, h2, h3⟩
    | false =>
      simp only [htp, Bool.false_eq_true, ↓reduceIte, List.mem_cons, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl⟩ | hOld
      · exact ⟨childSym, parentSym, tr, hPar ▸ List.mem_cons_self, rfl, rfl, htp⟩
      · obtain ⟨c, p, t, hmP, h1, h2, h3⟩ := ctx.hInv.eliminated_valid fid idx hOld; exact ⟨c, p, t, hPar ▸ List.mem_cons_of_mem _ hmP, h1, h2, h3⟩
  · intro c1 p1 tr1 c2 p2 tr2 h1 h2 hR hP1 hP2
    have hOldNotC : ∀ cO pO tO, (cO, pO, tO) ∈ af.parentOf → tO.isPadded = true → af.findRoot pO ≠ childSym := fun cO pO tO hmO hpO hEqR => by
      have hNoP := match hTP : tr.isPadded with | true => (hPadNew hTP).2 | false => hUnpadChain hTP (hasAliasChild_of_edge_root ctx.hInv.acyclic hmO hEqR)
      have := List.all_eq_true.mp hNoP (cO, pO, tO) hmO; simp [hEqR, hpO] at this
    have hCross : ∀ cO pO tO, (cO, pO, tO) ∈ af.parentOf → tO.isPadded = true → tr.isPadded = true → af'.findRoot pO = af'.findRoot parentSym → False :=
      fun cO pO tO hmO hpO hpN hEq => by
        simp only [ctx.rootStep hPar, beq_false_of_ne ctx.parRootNeChild, beq_false_of_ne (hOldNotC cO pO tO hmO hpO), Bool.false_eq_true, ↓reduceIte] at hEq
        have := List.all_eq_true.mp (hPadNew hpN).1 (cO, pO, tO) hmO; simp [hEq, hpO] at this
    simp only [hPar, afEdge, List.mem_cons, Prod.mk.injEq] at h1 h2
    rcases h1 with ⟨rfl, rfl, rfl⟩ | h1O <;> rcases h2 with ⟨rfl, rfl, rfl⟩ | h2O
    · rfl
    · exact absurd hR.symm (hCross _ _ _ h2O hP2 hP1)
    · exact absurd hR (hCross _ _ _ h1O hP1 hP2)
    · simp only [ctx.rootStep hPar, beq_false_of_ne (hOldNotC _ _ _ h1O hP1), beq_false_of_ne (hOldNotC _ _ _ h2O hP2), Bool.false_eq_true, ↓reduceIte] at hR
      exact ctx.hInv.tree_at_most_one_padded c1 p1 tr1 c2 p2 tr2 h1O h2O hR hP1 hP2
  · intro b hb hNO hRX f hf copyOp hk; rw [ctx.rootStep hPar b.sym] at hRX
    by_cases hInC : af.findRoot b.sym = childSym
    · simp only [hInC, beq_self_eq_true, ↓reduceIte] at hRX
      have hAll := List.all_eq_true.mp (hExtOutTot (by rw [(findNode?_basic ctx.hfv ctx.hNodes.2.2).isOutput_eq]; exact decide_eq_true_eq.mpr hRX)) b hb
      simp [hInC, hf, hk] at hAll
    · simp only [beq_false_of_ne hInC, Bool.false_eq_true, ↓reduceIte] at hRX; exact ctx.hInv.extOut_tree_producers_total b hb hNO hRX f hf copyOp hk
  · intro c p t hm; simp only [hPar, afEdge, List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨rfl, rfl, rfl⟩ | hOld; exact hNewEdge; exact hOldEdges c p t hOld
  · intro c p t hm sf' sinp'' o'' hSf' hOuts'' hSinp'' fnEnv ρ outBox inOptBox hOBLen hEvIB
    simp only [hPar, afEdge, List.mem_cons, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl, rfl⟩ | hOld
    · rw [ctx.hSfInfo.1, Option.some.injEq] at hSf'; subst sf'; rw [ctx.hSfInfo.2.1, List.cons.injEq] at hOuts''; rcases hOuts'' with ⟨rfl, _⟩
      rw [ctx.hSfInfo.2.2.1, Option.some.injEq] at hSinp''; subst sinp''; exact hOffEvalOk fnEnv ρ outBox inOptBox hOBLen hEvIB
    · exact ctx.hInv.edges_offsets_eval_ok c p t hOld sf' sinp'' o'' hSf' hOuts'' hSinp'' fnEnv ρ outBox inOptBox hOBLen hEvIB
  · intro c p t hm hFt; simp only [hPar, afEdge, List.mem_cons, Prod.mk.injEq] at hm
    rcases hm with ⟨rfl, rfl, rfl⟩ | hOld; exact hFwdOSNil hFt; exact ctx.hInv.forward_outputSlice_nil c p t hOld hFt

/-- Unified `ForestStateInv` finisher for all 6 non-growing branches of `tryCommitAlias`. -/
private theorem finishNoGrow (ctx : Ctx) (hCNG : childSym ∉ af.wasGrown) (hCNoFold : hasAnyFoldOrSlide fp childSym = false)
    (hPadNew : tr.isPadded = true → treeHasNoPaddedChild af (af.findRoot parentSym) = true ∧ treeHasNoPaddedChild af childSym = true)
    (hUnpadChain : tr.isPadded = false → hasAliasChild af childSym = true → treeHasNoPaddedChild af childSym = true)
    (hExtOutTot : rootNode.isOutput = true → treeProducersTotalForExtOut spec af childSym = true)
    (hChainCase : ctx.ChainOk) (hExtClause : ctx.ExtOk) (hPadClause : ctx.PadOk ctx.afNoGrow) (hNonExtClause : ctx.MutOk ctx.afNoGrow) :
    ForestStateInv spec fp ctx.afNoGrow := by
  have hElim : ctx.afNoGrow.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges := by simp [afNoGrow, ctx.hSfInfo.2.2.2]
  refine ctx.mkInv rfl hElim ctx.hInv.grown_nodup
    (fun v hv => let ⟨n, pBox, origBox, gv⟩ := ctx.hInv.grown_valid v hv
      ⟨n, pBox, origBox, { gv with unaliased := (ctx.parOfNe rfl v (fun h => hCNG (h ▸ hv))).trans gv.unaliased, physBounds := gv.physBounds }⟩)
    (fun v hv => let ⟨e, he, hp⟩ := List.any_eq_true.mp (ctx.hInv.grown_has_child v hv); List.any_eq_true.mpr ⟨e, List.mem_cons_of_mem _ he, hp⟩)
    ctx.hInv.physBounds_only_grown
    (fun v hv => let ⟨n, pBox, origBox, cSym, t, cBox, h1, h2, h3, h4, h5, h6⟩ := ctx.hInv.grown_eval_ok v hv
      ⟨n, pBox, origBox, cSym, t, cBox, h1, h2, h3, List.mem_cons_of_mem _ h4, h5, h6⟩)
    hPadNew hUnpadChain hExtOutTot
    (ctx.makeNewEdge rfl hElim hCNoFold (by simp [afNoGrow, AliasForest.isGrown, hCNG]) hExtClause hPadClause hNonExtClause)
    (ctx.preserveOldEdges rfl hElim (fun _ _ => rfl) (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩) hChainCase)

/-- Specialized finisher for all 4 unfolded mutable non-growing branches (6a-nogrow, 6b, 6c, 6d). -/
private theorem finishUnfoldedNoGrow (ctx : Ctx) (hRnNI : rootNode.isInput = false) (hRnNC : rootNode.isConstant = false)
    (hExtOutTot : rootNode.isOutput = true → treeProducersTotalForExtOut spec af childSym = true)
    (hParSafe : ∀ r, 1 ≤ r → r < fp.base.spec.loops.size →
      fp.base.spec.loops.Ancestor parent.storeAt (fp.base.spec.loops.parentOf r) →
      (fp.base.spec.loops.Ancestor r (fp.base.resolved.storeAt childSym) ∨
        fp.base.spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id)) →
      fp.isStaticSerialLoop r = false →
      tr.isPadded = false ∧
      ∀ rC rP, fp.rawBoundsAt r childSym = some rC → fp.rawBoundsAt r parentSym = some rP →
        proveBoxSubset (mapChildBoxToParent tr rC parent.expr.dims.length) rP = true)
    (hNoFoldC : hasAnyFoldOrSlide fp childSym = false) (hRnNoFold : hasAnyFoldOrSlide fp (af.findRoot parentSym) = false)
    (hParNoFold : hasAnyFoldOrSlide fp parentSym = false) (hCNG : childSym ∉ af.wasGrown)
    (hPadNew : tr.isPadded = true → treeHasNoPaddedChild af (af.findRoot parentSym) = true ∧ treeHasNoPaddedChild af childSym = true)
    (hUnpadChain : tr.isPadded = false → hasAliasChild af childSym = true → treeHasNoPaddedChild af childSym = true)
    (hChainCase : ctx.ChainOk) (hPadClause : ctx.PadOk ctx.afNoGrow)
    (hBounds : ∀ cAP, fp.rawBoundsAt parent.storeAt childSym = some cAP → let mapped := mapChildBoxToParent tr cAP parent.expr.dims.length
      proveBoxSubset mapped ctx.parentOrigBox = true ∧
      (tr.isMultiInput = true → tr.isForward = false ∧ tr.isPadded = false ∧ multiInputSliceSafe sf tr.inputIdx parent.expr.dims.length mapped ctx.parentOrigBox = true) ∧
      (tr.isForward = false → tr.isPadded = false → sinp.outputCrop.isEmpty = false → proveBoxSubset mapped sinp.outputCrop = true)) :
    ForestStateInv spec fp ctx.afNoGrow :=
  ctx.finishNoGrow hCNG hNoFoldC hPadNew hUnpadChain hExtOutTot hChainCase (ctx.extOkOfMut hRnNI hRnNC) hPadClause
    (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
      rw [ctx.hParOrig.1, Option.some.injEq] at hPO; subst pO
      obtain ⟨hSub, hMI, hOC⟩ := hBounds cAP hCAP; exact ⟨hMI, hOC, fun _ => hSub, ctx.covers_phys_of_subset cAP hCAP hSub⟩, hParSafe⟩)

/-- Branch 6a-grow finisher: forward padded copy that grows internal root `parentSym`. -/
private theorem finishGrow (ctx : Ctx) (hRnNI : rootNode.isInput = false) (hRnNO : rootNode.isOutput = false) (hRnNC : rootNode.isConstant = false)
    (hParSafe : ∀ r, 1 ≤ r → r < fp.base.spec.loops.size →
      fp.base.spec.loops.Ancestor parent.storeAt (fp.base.spec.loops.parentOf r) →
      (fp.base.spec.loops.Ancestor r (fp.base.resolved.storeAt childSym) ∨
        fp.base.spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id)) →
      fp.isStaticSerialLoop r = false →
      tr.isPadded = false ∧
      ∀ rC rP, fp.rawBoundsAt r childSym = some rC → fp.rawBoundsAt r parentSym = some rP →
        proveBoxSubset (mapChildBoxToParent tr rC parent.expr.dims.length) rP = true)
    (hNoFoldC : hasAnyFoldOrSlide fp childSym = false) (hRnNoFold : hasAnyFoldOrSlide fp (af.findRoot parentSym) = false) (hParNoFold : hasAnyFoldOrSlide fp parentSym = false)
    (hParNG : parentSym ∉ af.wasGrown) (hPadT : tr.isPadded = true) (hFwdT : tr.isForward = true)
    (hNoPadBoth : treeHasNoPaddedChild af (af.findRoot parentSym) = true ∧ treeHasNoPaddedChild af childSym = true)
    (hParUnal : af.parentOf? parentSym = none) (hNoChP : hasAliasChild af parentSym = false) (hNoChC : hasAliasChild af childSym = false) (hStEq : parent.storeAt = child.storeAt) :
    let grown := boxUnion ((fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds)
      (mapChildBoxToParent tr ((fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds) parent.expr.dims.length)
    ForestStateInv spec fp { af with parentOf := (childSym, parentSym, tr) :: af.parentOf, physBounds := setBoxAssoc af.physBounds parentSym grown, wasGrown := parentSym :: af.wasGrown } := by
  intro grownExpr
  let af' : AliasForest := { af with parentOf := (childSym, parentSym, tr) :: af.parentOf, physBounds := setBoxAssoc af.physBounds parentSym grownExpr, wasGrown := parentSym :: af.wasGrown }
  obtain ⟨ch, pa, _, _, _, _, hCh', hPa', _, _, _, _, hMultiSpec, _, _, _, _, hOffLen, _, hOffSafe, _, hEkSpec, _, _, _⟩ := ctx.hSpec
  rw [ctx.hNodes.1, Option.some.injEq] at hCh'; subst ch; rw [ctx.hNodes.2.1, Option.some.injEq] at hPa'; subst pa
  have hCNG := ctx.notGrownOfNoChild hNoChC
  have hParEqRoot : parent = rootNode := by have hRF := ctx.hNodes.2.2; rw [findRoot_of_parentOf?_none hParUnal, ctx.hNodes.2.1, Option.some.injEq] at hRF; exact hRF
  have hParBnd : isBoundedBox ctx.parentOrigBox = true := ctx.hParOrig.2.2.2 fun hm => by
    have hPIn := (findNode?_basic ctx.hfv ctx.hNodes.2.1).isInput_eq; rw [hParEqRoot, hRnNI, decide_eq_true_eq.mpr hm] at hPIn; cases hPIn
  have hChildAtParEq : fp.rawBoundsAt parent.storeAt childSym = some ctx.childOrigBox := hStEq ▸ ctx.hChildOrig.1
  obtain ⟨hMLen, hMSafe, hMBnd⟩ := ctx.childAtParProps ctx.childOrigBox hChildAtParEq
  let mapped := mapChildBoxToParent tr ctx.childOrigBox parent.expr.dims.length
  let grown := boxUnion ctx.parentOrigBox mapped
  have hEqGrown : grownExpr = grown := by simp only [grownExpr, ctx.hParOrig.1, ctx.hChildOrig.1, Option.getD_some, mapped, grown]
  have hPhSelf : af'.physBoundsOf? parentSym = some grown := by unfold AliasForest.physBoundsOf?; dsimp [af']; rw [hEqGrown]; exact getBoxAssoc_set_self ..
  have hPhNe : ∀ v, v ≠ parentSym → af'.physBoundsOf? v = af.physBoundsOf? v := fun v h => getBoxAssoc_set_ne af.physBounds _ h
  have hElim : af'.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges := by simp [af', hPadT]
  refine ctx.mkInv (af' := af') rfl hElim (List.nodup_cons.mpr ⟨hParNG, ctx.hInv.grown_nodup⟩) ?_ ?_ ?_ ?_
    (fun _ => hNoPadBoth) (by simp [hPadT]) (by simp [hRnNO]) ?_ ?_
  · intro v hv; rcases List.mem_cons.mp hv with hvEq | hOldG
    · subst v; refine ⟨parent, grown, ctx.parentOrigBox,
        ⟨ctx.hNodes.2.1, hParEqRoot ▸ hRnNI, hParEqRoot ▸ hRnNO, hParEqRoot ▸ hRnNC,
         (ctx.parOfNe (af' := af') rfl parentSym ctx.parNeChild).trans hParUnal, hParNoFold, hPhSelf, ctx.hParOrig.1,
         by dsimp [grown]; rw [boxUnion_length, ctx.hParOrig.2.1, hMLen, Nat.max_self],
         boxUnion_safe ctx.hParOrig.2.2.1 hMSafe, isBoundedBox_boxUnion hParBnd hMBnd, fun fnEnv env eU hU => ?_⟩⟩
      obtain ⟨va, _, hva, _, hL, _⟩ := evalPureBox_boxUnion_inv (ctx.hParOrig.2.1.trans hMLen.symm) hParBnd hMBnd
        (boxSafe_to_true ctx.hParOrig.2.2.1) (boxSafe_to_true hMSafe) hU
      exact ⟨va, hva, hL⟩
    · obtain ⟨n, pBox, origBox, gv⟩ := ctx.hInv.grown_valid v hOldG
      exact ⟨n, pBox, origBox, { gv with
        unaliased := (ctx.parOfNe (af' := af') rfl v (fun h => hCNG (h ▸ hOldG))).trans gv.unaliased
        physBounds := (hPhNe v (fun h => hParNG (h ▸ hOldG))).trans gv.physBounds }⟩
  · intro v hv; rcases List.mem_cons.mp hv with hvEq | hOldG
    · subst v; exact List.any_eq_true.mpr ⟨(childSym, parentSym, tr), List.mem_cons_self, by simp⟩
    · obtain ⟨e, he, hp⟩ := List.any_eq_true.mp (ctx.hInv.grown_has_child v hOldG); exact List.any_eq_true.mpr ⟨e, List.mem_cons_of_mem _ he, hp⟩
  · intro v hv; by_cases hvp : v = parentSym
    · exact hvp ▸ List.mem_cons_self
    · rw [hPhNe v hvp] at hv; exact List.mem_cons_of_mem _ (ctx.hInv.physBounds_only_grown v hv)
  · intro v hv; rcases List.mem_cons.mp hv with hvEq | hOldG
    · subst v; refine ⟨parent, grown, ctx.parentOrigBox, childSym, tr, ctx.childOrigBox, ctx.hNodes.2.1, hPhSelf,
        ctx.hParOrig.1, List.mem_cons_self, hChildAtParEq, fun fnEnv env eOrig eChild offVals hEvO hEvC hEvOffs => ?_⟩
      obtain ⟨eM, hEvM⟩ := evalPureBox_mapChildBoxToParent_ok (parentRank := parent.expr.dims.length) (eChild := eChild) (offVals := offVals)
        (fun sl hSl => by rw [hSl] at hEkSpec; simp [hFwdT] at hEkSpec)
        (by cases hEt : tr.emitKind with
            | cropOnly _ => simp only [hEt] at hEkSpec; rw [ctx.hChildOrig.2, hEkSpec.1]
            | sliceView _ => trivial
            | transposeView _ _ => simp only [hEt] at hEkSpec; simp [hPadT] at hEkSpec
            | shiftedMakeBuffer _ _ => simp only [hEt] at hEkSpec; exact ⟨by rw [ctx.hChildOrig.2, hEkSpec.2.2.1], hEkSpec.1, by rw [hOffLen, hEkSpec.2.2.1], fun off h => (hOffSafe off h).1⟩)
        hEvC hEvOffs
      exact evalPureBox_boxUnion_ok (ctx.hParOrig.2.1.trans hMLen.symm) (boxSafe_to_true ctx.hParOrig.2.2.1) (boxSafe_to_true hMSafe) hEvO hEvM
    · obtain ⟨n, pBox, origBox, cSym, t, cBox, h1, h2, h3, h4, h5, h6⟩ := ctx.hInv.grown_eval_ok v hOldG
      exact ⟨n, pBox, origBox, cSym, t, cBox, h1, (hPhNe v (fun h => hParNG (h ▸ hOldG))).trans h2, h3, List.mem_cons_of_mem _ h4, h5, h6⟩
  · exact ctx.makeNewEdge (af' := af') rfl hElim hNoFoldC (by simp [af', AliasForest.isGrown, hCNG, ctx.parNeChild.symm]) (ctx.extOkOfMut hRnNI hRnNC)
      (fun _ => ⟨hRnNoFold, hParNoFold, fun _ =>
        ⟨hStEq, (ctx.parOfNe (af' := af') rfl parentSym ctx.parNeChild).trans hParUnal, hParEqRoot ▸ hRnNI, hParEqRoot ▸ hRnNO, hParEqRoot ▸ hRnNC, hNoChC⟩⟩)
      (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
        rw [hChildAtParEq, Option.some.injEq] at hCAP; subst cAP; rw [ctx.hParOrig.1, Option.some.injEq] at hPO; subst pO
        refine ⟨fun hm => absurd (hMultiSpec hm).2 (by simp [hPadT]), fun _ hp => by simp [hPadT] at hp,
          fun hNG => absurd ⟨hFwdT, hPadT, List.mem_cons_self⟩ hNG, fun pPhys hP fnEnv env => by
            rw [hPhSelf] at hP; subst pPhys
            exact boxUnion_boxEvalCovers_right (ctx.hParOrig.2.1.trans hMLen.symm) hParBnd hMBnd (boxSafe_to_true ctx.hParOrig.2.2.1) (boxSafe_to_true hMSafe)⟩, hParSafe⟩)
  · exact ctx.preserveOldEdges (af' := af') rfl hElim
      (fun v hv => by
        have hvNeP : v ≠ parentSym := fun hEq => by
          obtain ⟨⟨u, p, t⟩, hm, rfl⟩ := List.mem_map.mp hv; dsimp only at hEq
          have := (parentOf?_eq_some_iff ctx.hInv.acyclic.1).mpr hm; rw [hEq, hParUnal] at this; cases this
        simp [af', AliasForest.isGrown, hvNeP])
      (fun cOld pOld trOld hm => by
        have hpNeP : pOld ≠ parentSym := fun hEq => by
          have : hasAliasChild af parentSym = true := List.any_eq_true.mpr ⟨(cOld, pOld, trOld), hm, by simp [hEq]⟩; rw [hNoChP] at this; cases this
        exact ⟨hPhNe pOld hpNeP, by simp [af', hpNeP]⟩)
      (fun h => by simp [hNoChC] at h)

end Helpers
end CommitCtx

/-- Core Stage 3b preservation theorem: every successful `tryCommitAlias` preserves `ForestStateInv`. -/
theorem tryCommitAlias_preserves {spec : PipelineSpec} {fp : FoldedPipeline} {af af' : AliasForest}
    {sf : SanitizedFunc} {childSym parentSym : Var} {tr : AliasTransform}
    (hfv : FoldedValid spec fp)
    (hInv : ForestStateInv spec fp af)
    (hSpec : TransformBuiltSpec spec fp af sf childSym parentSym tr)
    (hCommit : tryCommitAlias fp af sf childSym parentSym tr = some af') :
    ForestStateInv spec fp af' := by
  have ha := hfv.base_valid; have hv := ha.resolved_valid
  have ⟨child, parent, sinp, o, _, hSfMem, hChildF, hParentF, _, hSfOuts, hSinpAt,
    hCopyId, hMultiSpec, _, hFwdBufs, hBwdBufs, _⟩ := hSpec
  have hSfFind : fp.base.findSanFunc? tr.copyFunc = some sf := by
    rw [hCopyId]; exact (list_find?_eq_some_of_nodup_key ha.sanFuncs_nodup).mpr ⟨hSfMem, rfl⟩
  unfold tryCommitAlias at hCommit; dsimp only at hCommit
  rw [ha.spec_eq, hChildF, hParentF, hSinpAt] at hCommit; dsimp only at hCommit
  simp only [if_none_left] at hCommit
  rcases hCommit with ⟨hExtC, hNoProd, hAliased, hSameRoot, hFwdPadP, hNotAnc, hElemNe, hCommit⟩
  peel_bool hExtC; peel_bool hSameRoot; peel_bool hNotAnc; peel_bool hElemNe
  have hHasProd : (spec.findProducer? childSym).isSome = true := by cases h0 : spec.findProducer? childSym <;> simp [h0] at hNoProd ⊢
  have hUnaliased := parentOf?_eq_none_of_isAliased hAliased
  have hRootChild := findRoot_of_parentOf?_none hUnaliased
  have hParentUsed : parent.isInput = true ∨ parent.isOutput = true ∨ parent.isConstant = true ∨ (spec.findProducer? parentSym).isSome = true := by
    have hSfOrig := (ha.sanFuncs_props sf hSfMem).orig_mem
    cases htf : tr.isForward with
    | false => exact Or.inr (Or.inr (Or.inr (by rw [← (hBwdBufs htf).2.1, findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hSfOrig (by simp [hSfOuts])]; rfl)))
    | true =>
      have hInpLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := (ha.sanFuncs_props sf hSfMem).inputs_len; omega
      have hOrigEq := ((ha.sanFuncs_props sf hSfMem).inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hInpLt)).orig_eq
      obtain ⟨b, hbF, _, _, _, _, hSrcKind⟩ := hv.funcs_inputs_valid sf.orig hSfOrig sinp.orig (hOrigEq ▸ List.getElem_mem hInpLt)
      rw [(hFwdBufs htf).1] at hbF hSrcKind
      have hPInfo := findNode?_basic hfv hParentF; have hBFind := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hbF
      rcases hSrcKind with hI | hC | ⟨g, hg, og, hog, hogEq⟩
      · exact Or.inl (by rw [hPInfo.isInput_eq]; exact decide_eq_true_eq.mpr hI)
      · exact Or.inr (Or.inr (Or.inl (by rw [hPInfo.isConstant_eq, (ha.nodeValid hBFind.1 (hBFind.2 ▸ hParentF)).expr_eq]; exact hC)))
      · exact Or.inr (Or.inr (Or.inr (by rw [← hogEq, findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hg hog]; rfl)))
  obtain ⟨hChildStLt, childOrigBox, hChildOrig, hChildOrigLen, _, _⟩ := findNode?_storeAt_lt hfv hChildF (Or.inr (Or.inr (Or.inr hHasProd)))
  obtain ⟨hParentStLt, parentOrigBox, hParentOrig, hParentOrigLen, hParentOrigSafe, hParentOrigBnd⟩ := findNode?_storeAt_lt hfv hParentF hParentUsed
  cases hRootF : fp.base.findNode? (af.findRoot parentSym) with
  | none => simp [hRootF] at hCommit
  | some rootNode =>
    simp only [hRootF, if_none_left] at hCommit
    rcases hCommit with ⟨hDisjBad, hUnpCropBad, hPadCropBad, hCommit⟩; peel_bool hDisjBad
    let ctx : CommitCtx spec fp af sf childSym parentSym tr child parent rootNode sinp o :=
      { hfv, hInv, hSpec, hNodes := ⟨hChildF, hParentF, hRootF⟩, hSfInfo := ⟨hSfFind, hSfOuts, hSinpAt, hCopyId⟩,
        hCNotExt := ⟨hExtC.1.1, hExtC.1.2, hExtC.2⟩,
        hBasic := ⟨hHasProd, hUnaliased, hSameRoot, hFwdPadP, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hChildStLt).mp hNotAnc, hElemNe⟩,
        hDisjOk := by rw [hCopyId, ← hRootChild]; exact hDisjBad,
        hCropOk := ⟨fun hp => by simp [hp] at hUnpCropBad; exact hUnpCropBad, fun hp => by simp [hp] at hPadCropBad; exact hPadCropBad⟩,
        hParentStLt, childOrigBox, parentOrigBox, hChildOrig := ⟨hChildOrig, hChildOrigLen⟩,
        hParOrig := ⟨hParentOrig, hParentOrigLen, hParentOrigSafe, hParentOrigBnd⟩ }
    cases hExtRoot : (rootNode.isInput || rootNode.isConstant) with
    | true =>
      -- Branch 4: External input or constant root.
      simp only [hExtRoot, ↓reduceIte, if_none_left] at hCommit
      rcases hCommit with ⟨hB4, hNC, hAf⟩; simp only [Option.some.injEq] at hAf; subst af'
      peel_bool hB4; peel_bool hNC
      obtain ⟨⟨⟨⟨⟨hFwdT, hPadF⟩, hNoChC⟩, hNoSrcPad⟩, hNoLoopCrop⟩, hNoFoldC⟩ := hB4
      have hNoCropOk : match tr.emitKind with
          | .cropOnly true => ∀ cb, rootNode.expr.constant = some cb → cb.dims.length ≤ rootNode.expr.dims.length
          | .transposeView _ true => rootNode.isInput = false ∧ ∃ cb, rootNode.expr.constant = some cb ∧
              cb.dims.length = rootNode.expr.dims.length ∧ ∀ d ∈ cb.dims, d.stride ≠ 0
          | _ => False := by
        cases hEt : tr.emitKind <;> simp only [hEt] at hNC ⊢ <;> try cases hNC
        · rename_i nc; cases nc with | false => cases hNC | true => exact fun cb hcb => by rw [hcb] at hNC; exact decide_eq_true_eq.mp hNC
        · rename_i _ nc; cases nc with
          | false => cases hNC
          | true =>
            cases hRIn : rootNode.isInput <;> cases hRC : rootNode.expr.constant <;> simp [hRIn, hRC] at hNC
            exact ⟨rfl, _, rfl, hNC.1, hNC.2⟩
      rw [ctx.afNoGrow_unpad hPadF]
      refine ctx.finishNoGrow (ctx.notGrownOfNoChild hNoChC) hNoFoldC (by simp [hPadF]) (by simp [hNoChC]) ?_
        (by simp [CommitCtx.ChainOk, hNoChC])
        (fun rn hRn _ => by rw [hRootF, Option.some.injEq] at hRn; subst rn; exact ⟨hFwdT, hPadF, hNoSrcPad, hNoLoopCrop, hNoCropOk⟩)
        (by simp [CommitCtx.PadOk, hPadF]) (fun rn hRn hNI hNC => by rw [hRootF, Option.some.injEq] at hRn; subst rn; simp [hNI, hNC] at hExtRoot)
      intro hRnOut; exfalso; have hRInfo := findNode?_basic hfv hRootF; have hMemOut := decide_eq_true_eq.mp (hRInfo.isOutput_eq.symm.trans hRnOut)
      rcases (Bool.or_eq_true _ _).mp hExtRoot with hI | hC
      · exact (List.nodup_append.mp hv.ext_nodup).2.2 _ (List.mem_append_right _ (decide_eq_true_eq.mp (hRInfo.isInput_eq.symm.trans hI))) _ hMemOut rfl
      · obtain ⟨rb, hfrb, hCNone, _⟩ := hv.outputs_valid _ hMemOut; have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
        have hRC := hRInfo.isConstant_eq; rw [(ha.nodeValid hrbM.1 (hrbM.2 ▸ hRootF)).expr_eq] at hRC; rw [hRC] at hC; cases h0 : rb.constant <;> simp [h0] at hC hCNone
    | false =>
      -- Branches 5 & 6: Mutable (internal or external output) root.
      simp only [hExtRoot, Bool.false_eq_true, ↓reduceIte, if_none_left] at hCommit
      rcases hCommit with ⟨hExtOutBad, hParLoopBad, hNoFoldC, hCommit⟩; peel_bool hExtRoot; obtain ⟨hRnNI, hRnNC⟩ := hExtRoot
      have hExtOutTot : rootNode.isOutput = true → treeProducersTotalForExtOut spec af childSym = true := fun hO => by rw [← hRootChild]; simp [hO] at hExtOutBad; exact hExtOutBad
      have hParSafe : ∀ r, 1 ≤ r → r < fp.base.spec.loops.size →
          fp.base.spec.loops.Ancestor parent.storeAt (fp.base.spec.loops.parentOf r) →
          (fp.base.spec.loops.Ancestor r (fp.base.resolved.storeAt childSym) ∨
            fp.base.spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id)) →
          fp.isStaticSerialLoop r = false →
          tr.isPadded = false ∧
          ∀ rC rP, fp.rawBoundsAt r childSym = some rC → fp.rawBoundsAt r parentSym = some rP →
            proveBoxSubset (mapChildBoxToParent tr rC parent.expr.dims.length) rP = true := by
        peel_bool hParLoopBad; unfold aliasSafeAcrossParallelLoops at hParLoopBad
        intro r hr1 hrLt hAncPar hAncAct hNS
        have hiMem : r - 1 ∈ List.range (fp.base.spec.loops.size - 1) := List.mem_range.mpr (by unfold LoopNest.size at *; dsimp [LoopRef] at *; omega)
        have hAll := List.all_eq_true.mp hParLoopBad (r - 1) hiMem; dsimp only at hAll
        rw [show r - 1 + 1 = r by omega] at hAll
        have hChInfo := findNode?_basic hfv hChildF; have hPaInfo := findNode?_basic hfv hParentF
        have hParLt := Nat.lt_trans (LoopNest.parentOf_lt (ha.spec_eq ▸ hv.tree_wf) (Nat.ne_of_gt hr1) hrLt) hrLt
        have hAP : fp.base.spec.loops.isAncestor parent.storeAt (fp.base.spec.loops.parentOf r) = true :=
          (LoopNest.isAncestor_iff_Ancestor (ha.spec_eq ▸ hv.tree_wf) hParLt).mpr hAncPar
        have hAA : (fp.base.spec.loops.isAncestor r child.storeAt || fp.base.spec.loops.isAncestor r (fp.base.resolved.computeAt sf.orig.id)) = true := by
          rw [Bool.or_eq_true]; rcases hAncAct with hC | hF
          · exact Or.inl ((LoopNest.isAncestor_iff_Ancestor (ha.spec_eq ▸ hv.tree_wf) (ha.spec_eq ▸ hChildStLt)).mpr (hChInfo.storeAt_eq ▸ hC))
          · have hCompLt := (hv.func_scopes_valid sf.orig (ha.sanFuncs_props sf hSfMem).orig_mem).2.1
            exact Or.inr ((LoopNest.isAncestor_iff_Ancestor (ha.spec_eq ▸ hv.tree_wf) (ha.spec_eq ▸ hCompLt)).mpr hF)
        simp only [hAP, hAA, hNS, Bool.not_false, Bool.and_self, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hAll
        refine ⟨hAll.1, fun rC rP hRC hRP => ?_⟩
        have h2 := hAll.2; rw [hChInfo.sym_eq, hPaInfo.sym_eq, hRC, hRP] at h2; exact h2
      cases hFoldP : (hasAnyFoldOrSlide fp (af.findRoot parentSym) || hasAnyFoldOrSlide fp parentSym) with
      | true =>
        -- Branch 5: Folded or slid parent.
        simp only [hFoldP, ↓reduceIte, if_none_left] at hCommit; rcases hCommit with ⟨hB5, hCommit⟩; peel_bool hB5
        obtain ⟨⟨⟨⟨hFwdT, hPadF⟩, hNoChC⟩, hParAl⟩, hNoLoopCrop⟩ := hB5; have hParUnal := parentOf?_eq_none_of_isAliased hParAl
        cases hBF0 : fp.findBufFold? parentSym with
        | none => simp [hBF0] at hCommit
        | some bf0 =>
          simp only [hBF0, if_none_right, Option.some.injEq] at hCommit; rcases hCommit with ⟨hB5Ok, rfl⟩; peel_bool hB5Ok; obtain ⟨⟨hFoldOk, hSlideOk⟩, hSubOk⟩ := hB5Ok
          rw [ctx.afNoGrow_unpad hPadF]
          exact ctx.finishNoGrow (ctx.notGrownOfNoChild hNoChC) hNoFoldC (by simp [hPadF]) (by simp [hNoChC]) hExtOutTot
            (by simp [CommitCtx.ChainOk, hNoChC]) (ctx.extOkOfMut hRnNI hRnNC) (by simp [CommitCtx.PadOk, hPadF])
            (fun _ _ _ _ => ⟨fun _ => ⟨hFwdT, hPadF, (ctx.parOfNe (af' := ctx.afNoGrow) rfl parentSym ctx.parNeChild).trans hParUnal, hNoLoopCrop,
              fun d fi hDF => by
                unfold FoldedPipeline.dimFoldAt at hDF; rw [hBF0] at hDF; simp only [Option.bind_some] at hDF
                cases hG : bf0.foldFactors[d]? with
                | none => simp [hG] at hDF | some x => simp only [hG, Option.bind_some, id_eq] at hDF; subst x; exact List.all_eq_true.mp hFoldOk (some fi) (List.mem_of_getElem? hG),
              fun si hSI => by unfold FoldedPipeline.slideInfoOf at hSI; rw [hBF0] at hSI; simp only [Option.bind_some] at hSI; rw [hSI] at hSlideOk; exact hSlideOk⟩,
              fun cAP pO hCAP hPO => by
                rw [hCAP, hPO, Option.getD_some, Option.getD_some] at hSubOk; rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                exact ⟨fun hm => absurd (hMultiSpec hm).1 (by simp [hFwdT]), fun hf => by simp [hFwdT] at hf, fun _ => hSubOk, ctx.covers_phys_of_subset cAP hCAP hSubOk⟩, hParSafe⟩)
      | false =>
        -- Branch 6: Unfolded, mutable parent.
        simp only [hFoldP, Bool.false_eq_true, ↓reduceIte, if_none_left] at hCommit; rcases hCommit with ⟨hCGrown, hCommit⟩
        peel_bool hFoldP; obtain ⟨hRnNoFold, hParNoFold⟩ := hFoldP; have hCNG : childSym ∉ af.wasGrown := by simpa [AliasForest.isGrown] using hCGrown
        cases hPadT : tr.isPadded with
        | true =>
          simp only [hPadT, ↓reduceIte, if_none_left] at hCommit; rcases hCommit with ⟨hHasPad, hCommit⟩; peel_bool hHasPad; rw [hRootChild] at hHasPad
          cases hFwdT : tr.isForward with
          | true =>
            simp only [hFwdT, ↓reduceIte, if_none_left] at hCommit; rcases hCommit with ⟨h6a, hCommit⟩; peel_bool h6a
            obtain ⟨⟨⟨⟨⟨hRnNO, hParAl⟩, hParG⟩, hNoChP⟩, hNoChC⟩, hStEq⟩ := h6a; have hParUnal := parentOf?_eq_none_of_isAliased hParAl
            by_cases hFits : proveBoxSubset (mapChildBoxToParent tr ((fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds) parent.expr.dims.length)
                ((fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds) = true
            · simp only [hFits, ↓reduceIte, Option.some.injEq] at hCommit; subst af'; rw [hChildOrig, hParentOrig, Option.getD_some, Option.getD_some] at hFits
              have hParEqRoot : parent = rootNode := by have hRF := hRootF; rw [findRoot_of_parentOf?_none hParUnal, hParentF, Option.some.injEq] at hRF; exact hRF
              rw [ctx.afNoGrow_pad hPadT]
              exact ctx.finishUnfoldedNoGrow hRnNI hRnNC hExtOutTot hParSafe hNoFoldC hRnNoFold hParNoFold hCNG (fun _ => hHasPad) (by simp [hPadT]) (by simp [CommitCtx.ChainOk, hNoChC])
                (fun _ => ⟨hRnNoFold, hParNoFold, fun _ => ⟨hStEq, (ctx.parOfNe (af' := ctx.afNoGrow) rfl parentSym ctx.parNeChild).trans hParUnal,
                  hParEqRoot ▸ hRnNI, hParEqRoot ▸ hRnNO, hParEqRoot ▸ hRnNC, hNoChC⟩⟩)
                (fun cAP hCAP => by
                  rw [hStEq, hChildOrig, Option.some.injEq] at hCAP; subst cAP
                  exact ⟨hFits, fun hm => absurd (hMultiSpec hm).2 (by simp [hPadT]), fun _ hp => by simp [hPadT] at hp⟩)
            · simp only [hFits, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hCommit; subst af'
              exact ctx.finishGrow hRnNI hRnNO hRnNC hParSafe hNoFoldC hRnNoFold hParNoFold (by simpa [AliasForest.isGrown] using hParG) hPadT hFwdT hHasPad hParUnal hNoChP hNoChC hStEq
          | false =>
            simp only [hFwdT, Bool.false_eq_true, ↓reduceIte, if_none_left, if_none_right, Option.some.injEq] at hCommit
            rcases hCommit with ⟨h6b, hSubOk, rfl⟩; peel_bool h6b; rw [ctx.afNoGrow_pad hPadT]
            exact ctx.finishUnfoldedNoGrow hRnNI hRnNC hExtOutTot hParSafe hNoFoldC hRnNoFold hParNoFold hCNG (fun _ => hHasPad) (by simp [hPadT]) (by simp [CommitCtx.ChainOk, h6b.2])
              (fun _ => ⟨hRnNoFold, hParNoFold, fun hf => by simp [hFwdT] at hf⟩)
              (fun cAP hCAP => by
                rw [hCAP, hParentOrig, Option.getD_some, Option.getD_some] at hSubOk
                exact ⟨hSubOk, fun hm => absurd (hMultiSpec hm).2 (by simp [hPadT]), fun _ hp => by simp [hPadT] at hp⟩)
        | false =>
          simp only [hPadT, Bool.false_eq_true, ↓reduceIte] at hCommit
          cases hMulti : tr.isMultiInput with
          | true =>
            simp only [hMulti, ↓reduceIte, if_none_left, if_none_right, Option.some.injEq] at hCommit
            rcases hCommit with ⟨h6c, hMultiOk, rfl⟩; peel_bool h6c; obtain ⟨⟨hFwdF, _⟩, hNoChC⟩ := h6c; rw [ctx.afNoGrow_unpad hPadT]
            exact ctx.finishUnfoldedNoGrow hRnNI hRnNC hExtOutTot hParSafe hNoFoldC hRnNoFold hParNoFold hCNG
              (by simp [hPadT]) (by simp [hNoChC]) (by simp [CommitCtx.ChainOk, hNoChC]) (by simp [CommitCtx.PadOk, hPadT])
              (fun cAP hCAP => by
                rw [hCAP, hParentOrig, Option.getD_some, Option.getD_some] at hMultiOk
                have hM := hMultiOk; unfold multiInputSliceSafe at hM; rw [hSinpAt] at hM; simp only [Bool.and_eq_true] at hM
                refine ⟨hM.2, fun _ => ⟨hFwdF, hPadT, hMultiOk⟩, fun _ _ hNE => by have hOC := hM.1.2; simp only [hNE, Bool.false_eq_true, ↓reduceIte] at hOC; exact hOC⟩)
          | false =>
            simp only [hMulti, Bool.false_eq_true, ↓reduceIte, if_none_left, if_none_right, Option.some.injEq] at hCommit
            rcases hCommit with ⟨h6d, hSubOk, rfl⟩; simp only [Bool.or_eq_false_iff, Bool.not_eq_false'] at h6d
            obtain ⟨⟨hChainOk, hSubDiagOk⟩, hOutCropOk⟩ := h6d
            have hC1 : hasAliasChild af childSym = true → treeHasNoPaddedChild af childSym = true := fun hc => by simp [hc] at hChainOk; exact hChainOk.2
            rw [ctx.afNoGrow_unpad hPadT]
            exact ctx.finishUnfoldedNoGrow hRnNI hRnNC hExtOutTot hParSafe hNoFoldC hRnNoFold hParNoFold hCNG (by simp [hPadT]) (fun _ => hC1)
              (fun hc => ⟨hRnNI, hRnNC, hRnNoFold, hNoFoldC, hC1 hc, fun hSh => by
                simp only [hSh, Bool.not_true, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true'] at hSubDiagOk
                exact ⟨hSubDiagOk.1.1.1.2, hSubDiagOk.1.2, by cases hEt : tr.emitKind <;> simp [hEt] at hSubDiagOk ⊢⟩⟩)
              (by simp [CommitCtx.PadOk, hPadT])
              (fun cAP hCAP => by
                rw [hCAP, hParentOrig, Option.getD_some, Option.getD_some] at hSubOk; rw [hCAP, Option.getD_some] at hOutCropOk
                exact ⟨hSubOk, fun hm => by simp [hMulti] at hm, fun hFwdF _ hNE => by simp [hFwdF, hNE] at hOutCropOk; exact hOutCropOk⟩)

/-! #### Transform-Spec Adapters & Fixpoint Driver Verification -/

/-- Convert `buildForwardTransform` into `TransformBuiltSpec`. -/
theorem buildForwardTransform_to_spec {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    (hfv : FoldedValid spec fp) {e : CopyEdgeCandidate} {tr : AliasTransform}
    (heSf : e.sf ∈ fp.base.sanFuncs)
    (heSrc : ∀ sinp, e.sf.inputs[e.inputIdx]? = some sinp → sinp.orig.buffer = e.src)
    (heDst : ∀ o, e.sf.orig.outputs = [o] → o.buffer = e.dst)
    (hBuild : buildForwardTransform fp af e.sf e.inputIdx = some tr) :
    TransformBuiltSpec spec fp af e.sf e.dst e.src tr := by
  obtain ⟨srcNode, dstNode, sinp, o, copyOp, hSrcF, hDstF, hKind, hOuts, hInp, hCopyId, hIdx,
    hFwd, hMulti, hNotMulti, hSlAllNone, hOCAllUncon, hOS, hPLen, hOLen, hILen, hOSafe, hEk, hCoord, hOffEv⟩ :=
    buildForwardTransform_spec hfv e.sf e.inputIdx tr heSf hBuild
  have hSrcEq := heSrc sinp hInp; have hDstEq := heDst o hOuts
  have hSrcSym : srcNode.sym = e.src := by rw [← hSrcEq]; exact (findNode?_basic hfv hSrcF).sym_eq
  refine ⟨dstNode, srcNode, sinp, o, copyOp, heSf, hDstEq ▸ hDstF, hSrcEq ▸ hSrcF, hKind, hOuts, hIdx ▸ hInp,
    hCopyId, (fun hm => by simp [hMulti] at hm), (fun hp => by rw [hMulti, hNotMulti hp]),
    (fun _ => ⟨hSrcEq, hDstEq, hMulti, hSlAllNone, hOCAllUncon⟩), (fun hf => by simp [hFwd] at hf),
    hPLen, hOLen, hILen, hOSafe, (by rw [hOS]; simp), ?_,
    fun fnEnv ρ oV sV hOffM _ => by simp only [hFwd, ↓reduceIte]; exact hCoord fnEnv ρ oV sV hOffM, hOffEv, fun _ => hOS⟩
  cases hEt : tr.emitKind with
  | cropOnly _ => simp only [hEt] at hEk ⊢; exact ⟨hEk.1, hEk.2.1, hEk.2.2.1, fun _ => hSrcSym ▸ hEk.2.2.2.1, fun hnc => ⟨hFwd, hSrcSym ▸ hEk.2.2.2.2 hnc⟩⟩
  | sliceView _ => simp [hEt] at hEk
  | transposeView _ _ => simp only [hEt] at hEk ⊢; exact ⟨hEk.1, hEk.2.1, hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, fun _ => hSrcSym ▸ hEk.2.2.2.2.2.1, fun hnc => ⟨hFwd, hSrcSym ▸ hEk.2.2.2.2.2.2 hnc⟩⟩
  | shiftedMakeBuffer _ _ => simp only [hEt] at hEk ⊢; rw [← hSrcSym]; exact ⟨hEk.1, hEk.2.1, hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2.1, fun d hd => ⟨fun _ => hEk.2.2.2.2.2.2 d hd, fun hf => by simp [hFwd] at hf⟩⟩

/-- Convert `buildBackwardTransform` into `TransformBuiltSpec`. -/
theorem buildBackwardTransform_to_spec {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    (hfv : FoldedValid spec fp) {e : CopyEdgeCandidate} {tr : AliasTransform}
    (heSf : e.sf ∈ fp.base.sanFuncs)
    (heSrc : ∀ sinp, e.sf.inputs[e.inputIdx]? = some sinp → sinp.orig.buffer = e.src)
    (heDst : ∀ o, e.sf.orig.outputs = [o] → o.buffer = e.dst)
    (hBuild : buildBackwardTransform fp af e.sf e.inputIdx = some tr) :
    TransformBuiltSpec spec fp af e.sf e.src e.dst tr := by
  obtain ⟨srcNode, dstNode, sinp, o, copyOp, hSrcF, hDstF, hKind, hOuts, hInp, hCopyId, hIdx,
    hFwd, hMulti, hOS, hPLen, hOLen, hILen, hOSafe, hSSafe, hEk, hCoord, hOffEv⟩ :=
    buildBackwardTransform_spec hfv e.sf e.inputIdx tr heSf hBuild
  have hSrcEq := heSrc sinp hInp; have hDstEq := heDst o hOuts
  have hDstSym : dstNode.sym = e.dst := by rw [← hDstEq]; exact (findNode?_basic hfv hDstF).sym_eq
  refine ⟨srcNode, dstNode, sinp, o, copyOp, heSf, hSrcEq ▸ hSrcF, hDstEq ▸ hDstF, hKind, hOuts, hIdx ▸ hInp,
    hCopyId, (fun hm => ⟨hFwd, by rw [hMulti] at hm; peel_bool hm; exact hm.1⟩), (fun hp => by simp [hMulti, hp]),
    (fun hf => by simp [hFwd] at hf),
    (fun _ => ⟨hSrcEq, hDstEq, fun hNe => by
      cases hEt : tr.emitKind with
      | sliceView sl => exact absurd hEt (hNe sl)
      | cropOnly _ => simp only [hEt] at hEk; exact hEk.2.1
      | transposeView _ _ => simp only [hEt] at hEk; exact hEk.2.1
      | shiftedMakeBuffer _ _ => simp only [hEt] at hEk; exact hEk.2.2.1, hOS⟩),
    hPLen, hOLen, hILen, hOSafe, hSSafe, ?_,
    fun fnEnv ρ oV sV hOffM hSlM => by simp only [hFwd, Bool.false_eq_true, ↓reduceIte]; exact hCoord fnEnv ρ oV sV hOffM hSlM,
    hOffEv, fun hf => by simp [hFwd] at hf⟩
  cases hEt : tr.emitKind with
  | cropOnly _ => simp only [hEt] at hEk ⊢; exact ⟨hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2, fun hf => by simp [hFwd] at hf, fun hnc => by simp [hEk.1] at hnc⟩
  | sliceView _ => simp only [hEt] at hEk ⊢; exact ⟨hFwd, hEk.1, hEk.2.1, hEk.2.1.trans hOS.symm, hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2⟩
  | transposeView _ _ => simp only [hEt] at hEk ⊢; exact ⟨hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2.1, hEk.2.2.2.2.2.2, fun hf => by simp [hFwd] at hf, fun hnc => by simp [hEk.1] at hnc⟩
  | shiftedMakeBuffer _ _ => simp only [hEt] at hEk ⊢; rw [← hDstSym]; exact ⟨hEk.1, hEk.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2.1, hEk.2.2.2.2.2.2.1, fun d hd => ⟨fun hf => by simp [hFwd] at hf, fun _ => hEk.2.2.2.2.2.2.2 d hd⟩⟩

/-- Validity predicate for a `CopyEdgeCandidate` produced by `collectCopyEdges`. -/
def ValidCopyCandidate (fp : FoldedPipeline) (e : CopyEdgeCandidate) : Prop :=
  e.sf ∈ fp.base.sanFuncs ∧
  (∀ sinp, e.sf.inputs[e.inputIdx]? = some sinp → sinp.orig.buffer = e.src) ∧
  (∀ o, e.sf.orig.outputs = [o] → o.buffer = e.dst)

theorem collectCopyEdges_valid (fp : FoldedPipeline) :
    ∀ e ∈ collectCopyEdges fp, ValidCopyCandidate fp e := by
  intro e he; unfold collectCopyEdges at he; obtain ⟨sf, hSf, hInSf⟩ := List.mem_flatMap.mp he
  cases hk : sf.orig.kind with
  | call _ _ _ => simp [hk] at hInSf
  | copy _ _ => cases hOuts : sf.orig.outputs with
    | nil => simp [hk, hOuts] at hInSf
    | cons o oRest => cases oRest with
      | cons _ _ => simp [hk, hOuts] at hInSf
      | nil =>
        simp only [hk, hOuts, List.mem_filterMap, List.mem_range] at hInSf
        rcases hInSf with ⟨i, _, hMap⟩; split_some hMap : sf.inputs[i]? => sinp, hInp
        simp only [Option.some.injEq] at hMap; subst e; exact ⟨hSf, fun _ h' => by simp_all, fun _ h' => by simp_all⟩

theorem tryEdge_preserves {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {e : CopyEdgeCandidate} {onlyToExternal : Bool}
    (hfv : FoldedValid spec fp)
    (hInv : ForestStateInv spec fp af)
    (he : ValidCopyCandidate fp e) :
    ForestStateInv spec fp (tryEdge fp af e onlyToExternal).1 := by
  have hFwd : ∀ af', ((buildForwardTransform fp af e.sf e.inputIdx).bind fun tr => tryCommitAlias fp af e.sf e.dst e.src tr) = some af' → ForestStateInv spec fp af' :=
    fun _ hB => by peel_monad at hB; rcases hB with ⟨tr, hTr, hC⟩; exact tryCommitAlias_preserves hfv hInv (buildForwardTransform_to_spec hfv he.1 he.2.1 he.2.2 hTr) hC
  have hBwd : ∀ af', ((buildBackwardTransform fp af e.sf e.inputIdx).bind fun tr => tryCommitAlias fp af e.sf e.src e.dst tr) = some af' → ForestStateInv spec fp af' :=
    fun _ hB => by peel_monad at hB; rcases hB with ⟨tr, hTr, hC⟩; exact tryCommitAlias_preserves hfv hInv (buildBackwardTransform_to_spec hfv he.1 he.2.1 he.2.2 hTr) hC
  have hOr : ∀ {o1 o2 : Option AliasForest}, (∀ x, o1 = some x → ForestStateInv spec fp x) → (∀ x, o2 = some x → ForestStateInv spec fp x) →
      ∀ x, o1.orElse (fun _ => o2) = some x → ForestStateInv spec fp x := fun {o1} _ h1 h2 x hx => by cases o1 <;> simp [Option.orElse] at hx; exact h2 x hx; exact hx ▸ h1 _ rfl
  have hIf : ∀ (c : Bool) {o1 o2 : Option AliasForest}, (∀ x, o1 = some x → ForestStateInv spec fp x) → (∀ x, o2 = some x → ForestStateInv spec fp x) →
      ∀ x, (if c then o1 else o2) = some x → ForestStateInv spec fp x := fun c _ _ h1 h2 x hx => by cases c <;> simp only [Bool.false_eq_true, ↓reduceIte] at hx; exact h2 x hx; exact h1 x hx
  have hNone : ∀ x, (none : Option AliasForest) = some x → ForestStateInv spec fp x := fun _ h => by cases h
  unfold tryEdge; dsimp only; split
  · exact hInv
  · split
    · rename_i af' hRes
      exact hIf _ (hIf _ (hOr hFwd (hIf _ hBwd hNone)) (hIf _ hBwd hNone)) (hIf _ hBwd (hIf _ (hOr hBwd hFwd) (hOr hFwd hBwd))) af' hRes
    · exact hInv

theorem runEdgesPass_preserves {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) (onlyToExternal : Bool) :
    ∀ (edges : List CopyEdgeCandidate) (af : AliasForest),
      ForestStateInv spec fp af →
      (∀ e ∈ edges, ValidCopyCandidate fp e) →
      ForestStateInv spec fp (runEdgesPass fp edges onlyToExternal af).1 := by
  intro edges af hInv hEs; unfold runEdgesPass
  suffices ∀ (es : List CopyEdgeCandidate) (cur : AliasForest) (chg : Bool), ForestStateInv spec fp cur → (∀ e ∈ es, ValidCopyCandidate fp e) →
      ForestStateInv spec fp (es.foldl (fun (p : AliasForest × Bool) e => let r := tryEdge fp p.1 e onlyToExternal; (r.1, p.2 || r.2)) (cur, chg)).1 from this edges af false hInv hEs
  intro es; induction es with
  | nil => exact fun _ _ h _ => h
  | cons e rest ih => intro cur chg h hes; simp only [List.foldl_cons]; exact ih _ _ (tryEdge_preserves hfv h (hes e List.mem_cons_self)) (fun e' he' => hes e' (List.mem_cons_of_mem _ he'))

theorem runEdgesFixpoint_preserves {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) (edges : List CopyEdgeCandidate) (onlyToExternal : Bool)
    (hEs : ∀ e ∈ edges, ValidCopyCandidate fp e) :
    ∀ (fuel : Nat) (af : AliasForest),
      ForestStateInv spec fp af →
      ForestStateInv spec fp (runEdgesFixpoint fp edges onlyToExternal fuel af)
  | 0, _, hInv => hInv
  | fuel + 1, af, hInv => by
    unfold runEdgesFixpoint; dsimp only; have h1 := runEdgesPass_preserves hfv onlyToExternal edges af hInv hEs
    split; exact runEdgesFixpoint_preserves hfv edges onlyToExternal hEs fuel _ h1; exact h1

/-- Helper: fresh symbol allocation via `foldl` produces strictly increasing, `Nodup` IDs in `[lo, nxt)`. -/
theorem assignFreshList_props {α : Type} (pred : α → Option Var) :
    ∀ (xs : List α) (acc : List (Var × Var)) (lo nxt0 : Nat),
      lo ≤ nxt0 →
      (acc.map Prod.snd).Nodup →
      (∀ v ∈ acc.map Prod.snd, lo ≤ v.id ∧ v.id < nxt0) →
      let res := xs.foldl (fun (p : List (Var × Var) × Nat) x =>
        match pred x with
        | some k => (p.1 ++ [(k, ⟨p.2⟩)], p.2 + 1)
        | none => p) (acc, nxt0)
      nxt0 ≤ res.2 ∧
      (res.1.map Prod.snd).Nodup ∧
      (∀ v ∈ res.1.map Prod.snd, lo ≤ v.id ∧ v.id < res.2) ∧
      (∀ k, k ∈ res.1.map Prod.fst ↔ k ∈ acc.map Prod.fst ∨ ∃ x ∈ xs, pred x = some k)
  | [], _, _, _, _, hnd, hrng => ⟨Nat.le_refl _, hnd, hrng, fun _ => by simp⟩
  | x :: rest, acc, lo, nxt0, hle, hnd, hrng => by
    simp only [List.foldl_cons]; cases hp : pred x with
    | none => have hSub := assignFreshList_props pred rest acc lo nxt0 hle hnd hrng; exact ⟨hSub.1, hSub.2.1, hSub.2.2.1, fun k => by rw [hSub.2.2.2 k]; grind⟩
    | some k0 =>
      have hSub := assignFreshList_props pred rest (acc ++ [(k0, Var.mk nxt0)]) lo (nxt0 + 1) (by omega)
        (by rw [List.map_append, List.map_singleton, List.nodup_append]; exact ⟨hnd, List.nodup_singleton _, fun a ha b hb hEq => by simp only [List.mem_singleton] at hb; subst hb hEq; have := (hrng _ ha).2; simp at this⟩)
        (fun v hv => by simp only [List.map_append, List.map_singleton, List.mem_append, List.mem_singleton] at hv; rcases hv with hOld | rfl; have := hrng v hOld; omega; dsimp only; omega)
      exact ⟨Nat.le_trans (Nat.le_succ _) hSub.1, hSub.2.1, hSub.2.2.1, fun k => by rw [hSub.2.2.2 k]; simp only [List.map_append, List.map_singleton, List.mem_append, List.mem_singleton]; grind⟩

theorem find_fst_isSome_iff {α : Type} {xs : List (Var × α)} {k : Var} :
    ((xs.find? (fun p => p.1 == k)).map Prod.snd).isSome = true ↔ k ∈ xs.map Prod.fst := by
  constructor
  · intro h; obtain ⟨_, hv⟩ := Option.isSome_iff_exists.mp h; obtain ⟨⟨k', v'⟩, hF, _⟩ := Option.map_eq_some_iff.mp hv
    have hBeq := List.find?_some hF; simp only [beq_iff_eq] at hBeq; subst k'; exact List.mem_map.mpr ⟨(k, v'), List.mem_of_find?_eq_some hF, rfl⟩
  · intro h; obtain ⟨⟨k', v'⟩, hMem, hEq⟩ := List.mem_map.mp h; dsimp only at hEq; subst k'
    cases hF : xs.find? (fun p => p.1 == k) with
    | some _ => simp | none => have := List.find?_eq_none.mp hF (k, v') hMem; simp at this

private theorem forestStateInv_to_aliasedValid {spec : PipelineSpec} {fp : FoldedPipeline} {af0 : AliasForest}
    (hfv : FoldedValid spec fp) (hInv0 : ForestStateInv spec fp af0) (sh vt : List (Var × Var)) (nxt : Nat)
    (hNxtGe : fp.nextVarId ≤ nxt) (hFreshNd : (sh.map Prod.snd ++ vt.map Prod.snd).Nodup)
    (hFreshRng : ∀ v ∈ sh.map Prod.snd ++ vt.map Prod.snd, fp.nextVarId ≤ v.id ∧ v.id < nxt)
    (hShComp : ∀ v, v ∈ af0.wasGrown ↔ v ∈ sh.map Prod.fst)
    (hVtComp : ∀ c p t, (c, p, t) ∈ af0.parentOf → (match t.emitKind with | .sliceView _ | .transposeView _ false => True | _ => False) → c ∈ vt.map Prod.fst) :
    AliasedValid spec { folded := fp, forest := { af0 with sharedSyms := sh, viewTmpSyms := vt }, nextVarId := nxt } := by
  let afFin : AliasForest := { af0 with sharedSyms := sh, viewTmpSyms := vt }
  have hProps := forestAcyclic_props hInv0.acyclic; have hC := forest_parentOf_congr (af1 := afFin) (af2 := af0) rfl
  refine
    { folded_valid := hfv, nextVarId_ge := hNxtGe, parentOf_nodup := hInv0.acyclic.1
      acyclic := fun c p t hm => by rw [(hC p).2.1, (hC c).2.1, (hC c).1, (hC p).1]; exact (hProps.2.1 c p t hm).symm
      root_unaliased := fun v => by rw [(hC v).1]; exact hProps.1 v
      fresh_syms_nodup := hFreshNd, fresh_syms_range := hFreshRng
      sharedSyms_complete := fun v => by unfold AliasForest.sharedSym?; rw [find_fst_isSome_iff]; exact hShComp v
      viewTmpSyms_complete := fun c p t hm hk => by unfold AliasForest.viewTmpSym?; rw [find_fst_isSome_iff]; exact hVtComp c p t hm hk
      grown_valid := fun v hv => let ⟨n, p, o, g⟩ := hInv0.grown_valid v hv; ⟨n, p, o, ⟨g.1, g.2, g.3, g.4, g.5, g.6, g.7, g.8, g.9, g.10, g.11, g.12⟩⟩
      trees_call_pad_disjoint := fun f hf => by
        have h0 := hInv0.trees_call_pad_disjoint f hf
        cases hk : f.kind with
        | call _ _ _ => rw [hk] at h0; exact ⟨fun j1 j2 o1 o2 hne h1 h2 => by rw [(hC _).1, (hC _).1]; exact h0.1 j1 j2 o1 o2 hne h1 h2, fun inp hinp o ho => by rw [(hC _).1, (hC _).1]; exact h0.2 inp hinp o ho⟩
        | copy _ isPadded => cases isPadded with
          | false => rw [hk] at h0; exact fun o h1 i inp h2 h3 => by rw [(hC _).1, (hC _).1]; exact h0 o h1 i inp h2 h3
          | true => rw [hk] at h0; intro s p o h1 h2; rw [(hC _).1, (hC _).1, (hC _).1]; exact h0 s p o h1 h2
      eliminated_valid := hInv0.eliminated_valid
      tree_at_most_one_padded := fun c1 p1 t1 c2 p2 t2 h1 h2 hR hp1 hp2 => by rw [(hC p1).1, (hC p2).1] at hR; exact hInv0.tree_at_most_one_padded c1 p1 t1 c2 p2 t2 h1 h2 hR hp1 hp2
      extOut_tree_producers_total := fun b hb hNO hR f hf copyOp => by rw [(hC b.sym).1] at hR; exact hInv0.extOut_tree_producers_total b hb hNO hR f hf copyOp
      edges_valid := fun c p t hm => transportEdgeValid_sameRoot (hInv0.edges_valid c p t hm) (hC p).1 (hC p).2.2 rfl (fun _ h => h) rfl rfl Iff.rfl
        (fun hp hf c' p' t' hm' hpEq => by obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := (hInv0.edges_valid c p t hm).unpack; exact (ep.paddedProps hp).fwd_child_noChildren hf c' p' t' hm' hpEq)
      edges_offsets_eval_ok := hInv0.edges_offsets_eval_ok, grown_eval_ok := hInv0.grown_eval_ok
      forward_outputSlice_nil := hInv0.forward_outputSlice_nil, physBounds_only_grown := hInv0.physBounds_only_grown }

/-- Main Stage 3b correctness theorem: `aliasCopies` always certifies `AliasedValid`. -/
theorem aliasCopies_valid {spec : PipelineSpec} {fp : FoldedPipeline} {al : AliasedPipeline}
    (hfv : FoldedValid spec fp)
    (hRun : aliasCopies fp = .ok al) :
    AliasedValid spec al := by
  unfold aliasCopies at hRun
  by_cases hNoAlias : fp.base.spec.options.noAliasBuffers = true
  · simp only [hNoAlias, ↓reduceIte, Except.ok.injEq] at hRun; subst al
    exact forestStateInv_to_aliasedValid hfv (forestStateInv_empty hfv) [] [] fp.nextVarId (Nat.le_refl _) List.nodup_nil (by simp) (by simp [AliasForest.empty]) (by simp [AliasForest.empty])
  · simp only [hNoAlias, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hRun
    let edges := collectCopyEdges fp; let depths := (List.range (edges.foldl (fun acc e => max acc e.maxDepth) 0 + 1)).reverse; let fuel := edges.length + 1
    let step (af : AliasForest) (depth : Nat) : AliasForest :=
      (runEdgesPass fp (edges.filter fun e => e.maxDepth == depth && e.isPadded) false
        (runEdgesFixpoint fp (edges.filter fun e => e.maxDepth == depth && !e.isPadded) false fuel
          (runEdgesFixpoint fp (edges.filter fun e => e.maxDepth == depth && !e.isPadded) true fuel af))).1
    let af0 := depths.foldl step AliasForest.empty
    have hInv0 : ForestStateInv spec fp af0 := by
      have hFilt : ∀ p, ∀ e ∈ edges.filter p, ValidCopyCandidate fp e := fun _ e he => collectCopyEdges_valid fp e (List.mem_filter.mp he).1
      suffices ∀ (ds : List Nat) (cur : AliasForest), ForestStateInv spec fp cur → ForestStateInv spec fp (ds.foldl step cur) from this depths AliasForest.empty (forestStateInv_empty hfv)
      intro ds; induction ds with
      | nil => exact fun _ h => h
      | cons d rest ih => intro cur h; exact ih _ (runEdgesPass_preserves hfv false _ _ (runEdgesFixpoint_preserves hfv _ false (hFilt _) fuel _ (runEdgesFixpoint_preserves hfv _ true (hFilt _) fuel cur h)) (hFilt _))
    let shRes := af0.wasGrown.foldl (fun (p : List (Var × Var) × Nat) v => (p.1 ++ [(v, ⟨p.2⟩)], p.2 + 1)) ([], fp.nextVarId)
    let vtPred (e : Var × Var × AliasTransform) : Option Var := match e.2.2.emitKind with | .sliceView _ | .transposeView _ false => some e.1 | _ => none
    let vtRes := af0.parentOf.foldl (fun (p : List (Var × Var) × Nat) (e : Var × Var × AliasTransform) =>
      match e.2.2.emitKind with | .sliceView _ | .transposeView _ false => (p.1 ++ [(e.1, ⟨p.2⟩)], p.2 + 1) | _ => p) ([], shRes.2)
    have hSh := assignFreshList_props (fun v : Var => some v) af0.wasGrown [] fp.nextVarId fp.nextVarId (Nat.le_refl _) List.nodup_nil (by simp)
    have hShEq : shRes = af0.wasGrown.foldl (fun (p : List (Var × Var) × Nat) x => match (some x : Option Var) with | some k => (p.1 ++ [(k, ⟨p.2⟩)], p.2 + 1) | none => p) ([], fp.nextVarId) := rfl
    have hVt := assignFreshList_props vtPred af0.parentOf [] shRes.2 shRes.2 (Nat.le_refl _) List.nodup_nil (by simp)
    have hVtEq : vtRes = af0.parentOf.foldl (fun (p : List (Var × Var) × Nat) x => match vtPred x with | some k => (p.1 ++ [(k, ⟨p.2⟩)], p.2 + 1) | none => p) ([], shRes.2) := by
      dsimp only [vtRes]; congr 1; funext p x; cases hEt : x.2.2.emitKind with
      | transposeView _ nc => cases nc <;> simp [vtPred, hEt] | cropOnly _ | sliceView _ | shiftedMakeBuffer _ _ => simp [vtPred, hEt]
    change { folded := fp, forest := { af0 with sharedSyms := shRes.1, viewTmpSyms := vtRes.1 }, nextVarId := vtRes.2 } = al at hRun
    subst al; rw [← hShEq] at hSh; rw [← hVtEq] at hVt
    refine forestStateInv_to_aliasedValid hfv hInv0 shRes.1 vtRes.1 vtRes.2 (Nat.le_trans hSh.1 hVt.1)
      (List.nodup_append.mpr ⟨hSh.2.1, hVt.2.1, fun a ha b hb hEq => by have := (hSh.2.2.1 a ha).2; have := (hVt.2.2.1 b hb).1; rw [hEq] at *; omega⟩)
      (fun v hv => (List.mem_append.mp hv).elim (fun h1 => let h := hSh.2.2.1 v h1; ⟨h.1, Nat.lt_of_lt_of_le h.2 hVt.1⟩) (fun h2 => let h := hVt.2.2.1 v h2; ⟨Nat.le_trans hSh.1 h.1, h.2⟩))
      (fun v => by simpa using (hSh.2.2.2 v).symm) (fun c p t hm hKind => by
        rw [hVt.2.2.2 c]; right; refine ⟨(c, p, t), hm, ?_⟩
        cases hEt : t.emitKind with
        | sliceView _ => simp [vtPred, hEt]
        | transposeView _ nc => cases nc with | false => simp [vtPred, hEt] | true => simp [hEt] at hKind
        | cropOnly _ | shiftedMakeBuffer _ _ => simp [hEt] at hKind)

end Slinky.Builder
