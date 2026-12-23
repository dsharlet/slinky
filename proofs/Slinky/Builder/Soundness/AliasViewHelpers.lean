/-
Stage 3b alias view lemmas and AliasParentInfo / lookupAliasParent.
-/

module

public import Slinky.Builder.Soundness.CopyFunc
public import Slinky.Builder.Soundness.ScopeDone

@[expose] public section

namespace Slinky.Builder

/-! #### Stage 3b Alias View Lemmas & `SimInv.extendAlias` -/

theorem canonCoord_of_length_eq {r : Nat} {c : Coord} (h : c.length = r) :
    canonCoord r c = c := by
  apply List.ext_getElem?; intro d
  by_cases hd : d < r
  · simp [canonCoord, List.getElem?_range hd, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem (h.symm ▸ hd)]
  · rw [canonCoord, List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by omega)]

theorem sliceBuffer_dims_mem {b : BufferVal} {vals : List (Option Int)} {dv : DimVal}
    (h : dv ∈ (b.sliceBuffer vals).dims) : dv ∈ b.dims := by
  unfold BufferVal.sliceBuffer at h
  suffices ∀ (ps : List (Option Int × Nat)) (acc : BufferVal),
      dv ∈ (ps.foldl (fun a (v?, d) => match v? with | some v => a.sliceDim d v | none => a) acc).dims →
      dv ∈ acc.dims from this vals.zipIdx.reverse b h
  intro ps; induction ps with
  | nil => exact fun _ hm => hm
  | cons p _ ih =>
    intro acc hm; have h1 := ih _ hm; rcases p with ⟨_ | v, d⟩; · exact h1
    unfold BufferVal.sliceDim at h1; dsimp only at h1; split at h1; exacts [List.mem_of_mem_eraseIdx h1, h1]

theorem sliceBuffer_nonSelfAliased {b : BufferVal} {vals : List (Option Int)}
    (hNsa : NonSelfAliased b) : NonSelfAliased (b.sliceBuffer vals) :=
  fun dv hdv => hNsa dv (sliceBuffer_dims_mem hdv)

theorem transpose_dims_mem {b : BufferVal} {perm : List (Option Nat)} {r : Nat}
    (hNb : NonBroadcast b) (hRk : b.rank = r) (hBij : isBijectivePerm r perm = true)
    {dv : DimVal} (h : dv ∈ (b.transpose perm).dims) : dv ∈ b.dims := by
  obtain ⟨_, _, hTRk, _, hGet⟩ := transpose_nonBroadcast_props hNb hRk hBij
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem h
  obtain ⟨k, _, hpi⟩ := (isBijectivePerm_props hBij).2.2 i (hTRk ▸ hi)
  have hdi := hGet i (hTRk ▸ hi) k hpi; rw [List.getElem?_eq_getElem hi] at hdi
  exact List.mem_of_getElem? hdi.symm

theorem transpose_nonSelfAliased {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hBij : isBijectivePerm r perm = true)
    (hNsa : NonSelfAliased b) : NonSelfAliased (b.transpose perm) :=
  fun dv hdv => hNsa dv (transpose_dims_mem hNb hRank hBij hdv)

theorem sliceBuffer_rank_eq {b : BufferVal} {vals : List (Option Int)}
    (hLen : vals.length ≤ b.rank) :
    (b.sliceBuffer vals).rank + vals.countP Option.isSome = b.rank := by
  have := sliceBuffer_rank hLen; have := List.length_filter_le Option.isSome vals
  rw [List.countP_eq_length_filter]; omega

theorem coordMapInRange_transpose {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hBij : isBijectivePerm r perm = true) :
    CoordMapInRange (b.transpose perm) := by
  obtain ⟨_, _, hTRank, _, _⟩ := transpose_nonBroadcast_props hNb hRank hBij
  obtain ⟨hLen, _, _⟩ := isBijectivePerm_props hBij
  have hTake : perm.take (b.transpose perm).dims.length = perm := by
    rw [show (b.transpose perm).dims.length = r from hTRank, ← hLen, List.take_length]
  intro ae hae p hp
  have hCMT : (b.transpose perm).coordMap = b.coordMap.composeTranspose perm
      (fun k => let dk := b.dim k; if dk.stride == 0 || dk.foldFactor > 0 then 0 else dk.min) :=
    congrArg (fun ps => b.coordMap.composeTranspose ps _) hTake
  rw [hCMT] at hae; rcases List.mem_map.mp hae with ⟨ae0, _, rfl⟩
  unfold AxisExpr.composeTranspose at hp; rw [hTRank]
  suffices ∀ (ts : List (Nat × Int)) (acc : AxisExpr), (∀ q ∈ acc.terms, q.1 < r) →
      ∀ q ∈ (ts.foldl (fun acc (k, s) =>
        let m := (perm.zipIdx).filterMap fun (p0, newIdx) => if p0 == some k then some (newIdx, s) else none
        if m.isEmpty then { acc with offset := acc.offset + s * (fun k => let dk := b.dim k; if dk.stride == 0 || dk.foldFactor > 0 then 0 else dk.min) k }
        else { acc with terms := acc.terms ++ m }) acc).terms, q.1 < r from
    this ae0.terms ⟨ae0.offset, []⟩ (fun _ h => by simp at h) p hp
  intro ts; induction ts with
  | nil => exact fun _ h => h
  | cons t _ ih =>
    intro acc hacc; rcases t with ⟨k, s⟩; simp only [List.foldl_cons]; apply ih; split
    · exact hacc
    · intro q hq; rcases List.mem_append.mp hq with h1 | h2
      · exact hacc q h1
      · rcases List.mem_filterMap.mp h2 with ⟨⟨p0, idx⟩, hmem, hEq⟩
        split at hEq <;> [skip; cases hEq]
        peel_monad at hEq; subst q; obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem
        have : j < perm.length := by simpa using hj
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj; omega

/-- Helper: for a `.shiftedMakeBuffer offs inh` alias edge `(c, p, tr)`, relates `effectiveDimFoldAt`
    on `c` and `p` to `inh[d]` and `fp.dimFoldAt p d`. -/
theorem effectiveDimFoldAt_step_shifted {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    {offs : List Expr} {inh : List Bool}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .shiftedMakeBuffer offs inh)
    {child : BufferNode} (hChF : ctx.ap.findNode? c = some child)
    {d : Nat} (hd : d < child.expr.dims.length) :
    (inh.getD d false = false →
      ctx.al.effectiveDimFoldAt c d = none ∧ ctx.al.effectiveDimFoldAt p d = none) ∧
    (inh.getD d false = true →
      ∃ fi, ctx.al.effectiveDimFoldAt c d = some fi ∧
        ctx.al.effectiveDimFoldAt p d = some fi ∧
        ctx.fp.dimFoldAt p d = some fi ∧ 0 < fi.factor) := by
  have hPar := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge
  obtain ⟨ch, pa, _, _, _, hChF', hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  rw [hChF, Option.some.injEq] at hChF'; subst ch
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  obtain ⟨rn, hRnF, hRnNI, _, hRnNC⟩ := hEkV.root_internal
  have hInhIff := hEkV.inh_iff_fold d hd; have hPaInfo := findNode?_basic ctx.hf hPaF
  constructor
  · intro hInhF
    refine ⟨by unfold AliasedPipeline.effectiveDimFoldAt AliasedPipeline.effectiveDimFoldFuel; rw [hPar]; dsimp only; rw [← hEkV.inh_eq, hInhF]; rfl, ?_⟩
    cases hParP : ctx.al.forest.parentOf? p with
    | none =>
      rw [ctx.al.effectiveDimFoldAt_root d hParP]
      cases h0 : ctx.fp.dimFoldAt p d with
      | none => rfl | some _ => have := hInhIff.mpr (by simp [h0]); rw [hInhF] at this; cases this
    | some _ =>
      refine ctx.al.effectiveDimFoldAt_none_of_unfolded ctx.hal d ?_
      cases hF : hasAnyFold ctx.fp (ctx.al.forest.findRoot p) with
      | false => rfl
      | true =>
        exfalso
        have hFS : hasAnyFoldOrSlide ctx.fp (ctx.al.forest.findRoot p) = true := by
          unfold hasAnyFoldOrSlide; unfold hasAnyFold at hF
          cases hbf : ctx.fp.findBufFold? (ctx.al.forest.findRoot p) <;> simp [hbf] at hF ⊢; exact Or.inl hF
        rw [(ep.mutRootProps rn hRnF hRnNI hRnNC).foldOrSlide_parentUnaliased (Or.inl hFS)] at hParP; cases hParP
  · intro hInhT
    obtain ⟨fi, hDF⟩ := Option.isSome_iff_exists.mp (hInhIff.mp hInhT)
    have hHasFP : hasAnyFoldOrSlide ctx.fp p = true := by
      unfold hasAnyFoldOrSlide; unfold FoldedPipeline.dimFoldAt at hDF
      cases hbf : ctx.fp.findBufFold? p with
      | none => simp [hbf] at hDF
      | some bf =>
        simp only [hbf, Option.bind_some] at hDF ⊢
        cases h0 : bf.foldFactors[d]? with
        | none => simp [h0] at hDF
        | some x => cases x with | none => simp [h0] at hDF | some _ => simp; exact Or.inl ⟨_, List.mem_of_getElem? h0, rfl⟩
    have hUnalP := (ep.mutRootProps rn hRnF hRnNI hRnNC).foldOrSlide_parentUnaliased (Or.inr hHasFP)
    have hEffC : ctx.al.effectiveDimFoldAt c d = some fi := by
      have := List.length_pos_of_mem hEdge
      unfold AliasedPipeline.effectiveDimFoldAt AliasedPipeline.effectiveDimFoldFuel
      rw [hPar]; dsimp only; rw [← hEkV.inh_eq, hInhT, (isIdentityPerm_spec hEkV.perm_id).2 d hd]; dsimp only
      cases hL : ctx.al.forest.parentOf.length with | zero => omega | succ _ => unfold AliasedPipeline.effectiveDimFoldFuel; rw [hUnalP]; exact hDF
    obtain ⟨_, _, hDFV⟩ := ctx.hf.dimFoldValid hPaInfo.expr_mem (hPaInfo.expr_sym_eq.symm ▸ hDF)
    exact ⟨fi, hEffC, (ctx.al.effectiveDimFoldAt_root d hUnalP).trans hDF, hDF, hDFV.factor_pos⟩

/-- Pure coordinate properties of `evalEdgeMap` for any valid Stage 3b alias edge. -/
theorem evalEdgeMap_props {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    {child parent : BufferNode}
    (hChF : ctx.ap.findNode? c = some child) (hPaF : ctx.ap.findNode? p = some parent)
    {offVals : List Int} {sliceVals : List (Option Int)}
    (_hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals) :
    let cr := child.expr.dims.length
    let pr := parent.expr.dims.length
    (∀ x, (evalEdgeMap tr pr offVals sliceVals x).length = pr) ∧
    (∀ x₁ x₂, (∀ d < cr, x₁.getD d 0 = x₂.getD d 0) →
      evalEdgeMap tr pr offVals sliceVals x₁ = evalEdgeMap tr pr offVals sliceVals x₂) ∧
    (∀ x₁ x₂, evalEdgeMap tr pr offVals sliceVals x₁ = evalEdgeMap tr pr offVals sliceVals x₂ →
      ∀ d < cr, x₁.getD d 0 = x₂.getD d 0) ∧
    (∀ x, evalEdgeMap tr pr offVals sliceVals (canonCoord cr x) =
      evalEdgeMap tr pr offVals sliceVals x) := by
  obtain ⟨ch, pa, _, _, _, hChF', hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
  rw [hChF, Option.some.injEq] at hChF'; subst ch; rw [hPaF, Option.some.injEq] at hPaF'; subst pa
  have hEkV := ep.emitKind_valid; set cr := child.expr.dims.length; set pr := parent.expr.dims.length
  have hCongr : ∀ x₁ x₂, (∀ d < cr, x₁.getD d 0 = x₂.getD d 0) →
      evalEdgeMap tr pr offVals sliceVals x₁ = evalEdgeMap tr pr offVals sliceVals x₂ := by
    intro x₁ x₂ hEq; unfold evalEdgeMap
    cases hEt : tr.emitKind with
    | cropOnly _ | shiftedMakeBuffer _ _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; have := hEkV.rank_eq
      exact List.map_congr_left fun d hd => by rw [hEq d (by rw [List.mem_range] at hd; omega)]
    | transposeView perm _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; have := hEkV.rank_eq
      have := (isBijectivePerm_props hEkV.bijective).1
      refine List.map_congr_left fun pd _ => ?_
      cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
      | none => rfl
      | some pair =>
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
        have : j < perm.length := by simpa using hj
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj; exact hEq pair.2 (by omega)
    | sliceView slices =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV
      have hSlLe := hEkV.slices_len_le; have hSlAdd := hEkV.rank_add
      obtain ⟨hSlLen, hSlShape⟩ := mapM_optExpr_isSome_match (((ep.bwd_outputSlice_eq hEkV.isBackward).trans hEkV.slices_eq.symm) ▸ hSlM)
      have hCountEq : sliceVals.countP Option.isSome = slices.countP Option.isSome := by
        simp only [List.countP_eq_length_filter]; exact (filter_isSome_length_eq slices sliceVals hSlLen hSlShape).symm
      suffices ∀ (n ci : Nat) (sv : List (Option Int)), ci + (n - sv.countP Option.isSome) ≤ cr → sv.length ≤ n →
          evalEdgeMap.ins x₁ n sv ci = evalEdgeMap.ins x₂ n sv ci from this pr 0 sliceVals (by omega) (by omega)
      intro n; induction n with
      | zero => exact fun _ _ _ _ => rfl
      | succ _ ih =>
        intro ci sv hBnd hLen; cases sv with
        | nil => simp only [evalEdgeMap.ins, hEq ci (by simp at hBnd; omega)]; exact congrArg _ (ih (ci + 1) [] (by simp at hBnd ⊢; omega) (by simp))
        | cons s0 sr =>
          have := List.countP_le_length (p := Option.isSome) (l := sr)
          cases s0 with
          | some _ => simp only [evalEdgeMap.ins]; exact congrArg _ (ih ci sr (by simp at hBnd; omega) (by simp at hLen; omega))
          | none => simp only [evalEdgeMap.ins, hEq ci (by simp at hBnd hLen; omega)]; exact congrArg _ (ih (ci + 1) sr (by simp at hBnd hLen; omega) (by simp at hLen; omega))
  have hCanon : ∀ x, evalEdgeMap tr pr offVals sliceVals (canonCoord cr x) = evalEdgeMap tr pr offVals sliceVals x :=
    fun x => hCongr _ x fun _ hd => canonCoord_getD hd x
  refine ⟨evalEdgeMap_length tr pr offVals sliceVals, hCongr, fun x₁ x₂ hEq d hd => ?_, hCanon⟩
  have hCanEq : canonCoord cr x₁ = canonCoord cr x₂ := by
    refine evalEdgeMap_injective ?_ (canonCoord_length cr x₁) (canonCoord_length cr x₂) (by rw [hCanon, hCanon, hEq])
    cases hEt : tr.emitKind with
    | cropOnly _ | shiftedMakeBuffer _ _ => simp only [AliasEdgeEmitKindValid, hEt] at hEkV; exact hEkV.rank_eq
    | transposeView _ _ => simp only [AliasEdgeEmitKindValid, hEt] at hEkV; exact ⟨hEkV.rank_eq, hEkV.bijective⟩
    | sliceView slices =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV
      obtain ⟨hSlLen, hSlShape⟩ := mapM_optExpr_isSome_match (((ep.bwd_outputSlice_eq hEkV.isBackward).trans hEkV.slices_eq.symm) ▸ hSlM)
      exact ⟨hSlLen, hEkV.slices_len_le, hSlShape, hEkV.rank_add⟩
  have := congrArg (fun l => l.getD d 0) hCanEq; rwa [canonCoord_getD hd x₁, canonCoord_getD hd x₂] at this

/-! ##### Shared Private Helpers for Stage 3b Alias Edges -/

section AliasEdgeHelpers

private abbrev sliceCheckBool (fnEnv : PureExprEnv) (ρ : Env) (xs : List (Option Expr)) (c : Coord) : Bool :=
  (xs.zipIdx).all fun (sliceE?, d) => match sliceE? with
    | none => true
    | some e => match evalPureInt fnEnv ρ e with | .ok v => c.getD d 0 == v | .error _ => false

private theorem list_mapM_congr {α β ε : Type} {f g : α → Except ε β} :
    ∀ {xs : List α}, (∀ x ∈ xs, f x = g x) → xs.mapM f = xs.mapM g
  | [], _ => rfl
  | x :: _, h => by simp only [List.mapM_cons, h x List.mem_cons_self, list_mapM_congr (fun y hy => h y (List.mem_cons_of_mem _ hy))]

private theorem mapM_bounds_toOpt {fnEnv : PureExprEnv} {ρ : Env} {xs : BoxExpr} {ys : Coord}
    (h : xs.mapM (fun iv => match iv.min with | some e => evalPureInt fnEnv ρ e | none => .error .outOfBounds) = .ok ys) :
    xs.mapM (fun iv => match iv.min with | some e => (evalPureInt fnEnv ρ e).toOption | none => none) = some ys := by
  obtain ⟨hL, hG⟩ := list_mapM_except_ok_iff.mp h
  refine list_mapM_option_eq_some_iff.mpr ⟨hL, fun i iv v hi hv => ?_⟩
  have h1 := hG i iv v hi hv; cases hm : iv.min with | none => simp [hm] at h1 | some _ => simp [hm] at h1 ⊢; rw [h1]; rfl

private theorem sliceCheck_getElem? {fnEnv : PureExprEnv} {ρ : Env} {xs : List (Option Expr)} {c : Coord}
    (hOk : sliceCheckBool fnEnv ρ xs c = true) {d : Nat} {e : Expr} (hd : xs[d]? = some (some e)) :
    evalPureInt fnEnv ρ e = .ok (c.getD d 0) := by
  have hdL := (List.getElem?_eq_some_iff.mp hd).1
  have hAll := List.all_eq_true.mp hOk (some e, d) (List.mem_iff_getElem.mpr
    ⟨d, by simp [hdL], by simp [List.getElem_zipIdx, Option.some.inj ((List.getElem?_eq_getElem hdL).symm.trans hd)]⟩)
  dsimp only at hAll
  cases h0 : evalPureInt fnEnv ρ e with | error _ => simp [h0] at hAll | ok _ => simp only [h0, beq_iff_eq] at hAll; rw [hAll]

private theorem sliceCheck_of_all_none {fnEnv : PureExprEnv} {ρ : Env} {xs : List (Option Expr)}
    (hAll : xs.all Option.isNone = true) (c : Coord) : sliceCheckBool fnEnv ρ xs c = true := by
  rw [List.all_eq_true]; rintro ⟨s?, _⟩ hmem
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem; have hkL : k < xs.length := by simpa using hk
  rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
  have hN := List.all_eq_true.mp hAll s? (hgk.1 ▸ List.getElem_mem hkL); cases s? <;> simp at hN ⊢

private theorem optExprList_mem_safe :
    ∀ {ss : List (Option Expr)}, isPureExprOptList ss = true → exprHasNoBufFieldOptList ss = true →
      ∀ s? ∈ ss, ∀ e, s? = some e → ExprSafe (fun _ => True) e
  | [], _, _, _, h, _, _ => by simp at h
  | none :: _, hp, hnb, _, hm, e, he => by
    simp only [isPureExprOptList, exprHasNoBufFieldOptList] at hp hnb
    rcases List.mem_cons.mp hm with rfl | h2; { cases he }; exact optExprList_mem_safe hp hnb _ h2 e he
  | some _ :: _, hp, hnb, _, hm, e, he => by
    simp only [isPureExprOptList, exprHasNoBufFieldOptList, Bool.and_eq_true] at hp hnb
    rcases List.mem_cons.mp hm with rfl | h2
    · cases he; exact ⟨hp.1, hnb.1, fun _ _ => trivial⟩
    · exact optExprList_mem_safe hp.2 hnb.2 _ h2 e he

private theorem foldl_copyInputs_none (f : FuncInput → MathBuf → Option Val) :
    ∀ {ys : List (FuncInput × MathBuf)} (a0 : Option Val), (∀ q ∈ ys, f q.1 q.2 = none) →
      ys.foldl (fun a (inp, srcBuf) => match f inp srcBuf with | some v => some v | none => a) a0 = a0
  | [], _, _ => rfl
  | ⟨yI, yB⟩ :: _, a0, hy => by
    simp only [List.foldl_cons, hy (yI, yB) List.mem_cons_self]
    exact foldl_copyInputs_none f a0 fun q hq => hy q (List.mem_cons_of_mem _ hq)

private theorem foldl_copyInputs_pick (f : FuncInput → MathBuf → Option Val) :
    ∀ {xs : List (FuncInput × MathBuf)} {idx : Nat} {p : FuncInput × MathBuf} (acc : Option Val),
      xs[idx]? = some p → (∀ j q, j ≠ idx → xs[j]? = some q → f q.1 q.2 = none) →
      xs.foldl (fun a (inp, srcBuf) => match f inp srcBuf with | some v => some v | none => a) acc =
        (match f p.1 p.2 with | some v => some v | none => acc)
  | [], _, _, _, h, _ => by simp at h
  | ⟨_, _⟩ :: _, 0, p, _, hAt, hOther => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hAt; subst p; simp only [List.foldl_cons]
    exact foldl_copyInputs_none f _ fun q hq => by
      obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hq
      exact hOther (k + 1) _ (Nat.succ_ne_zero k) (by simp [List.getElem?_eq_getElem hk])
  | ⟨hdI, hdB⟩ :: _, idx' + 1, _, acc, hAt, hOther => by
    simp only [List.foldl_cons, hOther 0 (hdI, hdB) (Nat.zero_ne_add_one idx') rfl]
    exact foldl_copyInputs_pick f acc hAt fun j q hne hq => hOther (j + 1) q (fun h => hne (Nat.succ.inj h)) (by simpa using hq)

private theorem findRoot_has_node (ctx : SimCtx) {v : Var} (hBuf : (ctx.spec.findBuffer? v).isSome = true) :
    ∃ rb rn, ctx.spec.findBuffer? (ctx.al.forest.findRoot v) = some rb ∧ ctx.ap.findNode? (ctx.al.forest.findRoot v) = some rn ∧
      rb ∈ ctx.spec.buffers ∧ rb.sym = ctx.al.forest.findRoot v ∧
      rn.isInput = decide (rb.sym ∈ ctx.spec.inputs) ∧ rn.isConstant = rb.constant.isSome := by
  have hv := ctx.ha.resolved_valid
  have hFuel : ∀ (fuel : Nat) (w : Var), (ctx.spec.findBuffer? w).isSome = true →
      (ctx.spec.findBuffer? (ctx.al.forest.findRootFuel fuel w)).isSome = true := by
    intro fuel; induction fuel with
    | zero => exact fun _ h => h
    | succ _ ih =>
      intro w hw; unfold AliasForest.findRootFuel
      cases hp : ctx.al.forest.parentOf? w with
      | none => exact hw
      | some pr =>
        obtain ⟨_, pa0, _, _, _, _, hPa0F, _, _, _, _⟩ :=
          (ctx.hal.edges_valid w pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hp)).unpack
        have hB0 := findNode?_basic ctx.hf hPa0F
        exact ih pr.1 (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB0.expr_mem, hB0.expr_sym_eq⟩]; rfl)
  obtain ⟨rb, hfrb⟩ : ∃ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot v) = some rb := Option.isSome_iff_exists.mp (hFuel _ v hBuf)
  have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
  obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
  exact ⟨rb, rn, hfrb, hrbM.2 ▸ hRnF, hrbM.1, hrbM.2, hRnV.isInput_eq, hRnV.isConstant_eq⟩

private theorem mapChildBoxToParent_go_mem_ok {fnEnv : PureExprEnv} {ρ : Env} {childBox : BoxExpr}
    (hChild : ∀ j < childBox.length, ∃ oi, evalPureInterval fnEnv ρ (childBox.getD j IntervalExpr.all) = .ok oi) :
    ∀ (k ci : Nat) (ss : List (Option Expr)), (∀ s? ∈ ss, ∀ e, s? = some e → ∃ v, evalPureInt fnEnv ρ e = .ok v) →
      ci + (k - ss.countP Option.isSome) ≤ childBox.length → ss.length ≤ k →
      ∀ iv ∈ mapChildBoxToParent.go childBox k ss ci, ∃ oi, evalPureInterval fnEnv ρ iv = .ok oi
  | 0, _, _, _, _, _, _, h => by simp [mapChildBoxToParent.go] at h
  | m + 1, ci, [], _, hCi, _, iv, h => by
    rcases List.mem_cons.mp h with rfl | h'
    · exact hChild ci (by simp at hCi; omega)
    · exact mapChildBoxToParent_go_mem_ok hChild m (ci + 1) [] (by simp) (by simp at hCi ⊢; omega) (by simp) iv h'
  | m + 1, ci, some se :: sr, hSS, hCi, hLen, iv, h => by
    rcases List.mem_cons.mp h with rfl | h'
    · obtain ⟨v, hv⟩ := hSS _ List.mem_cons_self se rfl
      exact ⟨(some v, some v), by simp [IntervalExpr.point, evalPureInterval, hv, Except.map, bind, Except.bind]⟩
    · exact mapChildBoxToParent_go_mem_ok hChild m ci sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx)) (by simp at hCi; omega) (by simp at hLen; omega) iv h'
  | m + 1, ci, none :: sr, hSS, hCi, hLen, iv, h => by
    have := List.countP_le_length (p := Option.isSome) (l := sr)
    rcases List.mem_cons.mp h with rfl | h'
    · exact hChild ci (by simp at hCi hLen; omega)
    · exact mapChildBoxToParent_go_mem_ok hChild m (ci + 1) sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx)) (by simp at hCi hLen; omega) (by simp at hLen; omega) iv h'

variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
variable {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput} {tr : AliasTransform}

private theorem mapChildBoxToParent_edge_ok (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym) (hStEq : ctx.ap.resolved.storeAt n.sym = r)
    {parentSym : Var} (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    {parentNode : BufferNode} (hPaF : ctx.ap.findNode? parentSym = some parentNode)
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals)
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox) (hEvChild : evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild) :
    ∃ childAtPar eMapped, ctx.fp.rawBoundsAt parentNode.storeAt n.expr.sym = some childAtPar ∧
      evalPureBox ctx.opEnv.exprFns env (mapChildBoxToParent tr childAtPar parentNode.expr.dims.length) = .ok eMapped ∧
      BoxSafe (fun _ => True) (mapChildBoxToParent tr childAtPar parentNode.expr.dims.length) ∧
      (∀ c : Coord, MathBuf.CoordInOptBox eChild c → MathBuf.CoordInOptBox eMapped (evalEdgeMap tr parentNode.expr.dims.length offVals sliceVals c)) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa
  have hChInfo := findNode?_basic ctx.hf hChF
  have hChExprEq : ch.expr = n.expr := Option.some.inj
    (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hChInfo.expr_mem, hChInfo.expr_sym_eq⟩).symm.trans
     ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInt.mem, hbSym⟩))
  have hAncPS' : ctx.spec.loops.Ancestor parentNode.storeAt r := (hChInfo.storeAt_eq.trans hStEq) ▸ ep.storeAt_anc
  obtain ⟨childAtPar, eChildAtPar, hChildAtPar, hEvChildAtPar, hSubAtPar⟩ :=
    rawBounds_to_anc_any ctx.hf hInt.mem hInt.notInput hInv.hr hAncPS' hInv.hAncLV (hbSym.symm ▸ hChildB) hEvChild
  obtain ⟨childAtPar', _, hCAP', _, hCAPLen, _, hCAPSafe, _, _⟩ :=
    ctx.hf.bounds_complete parentNode.storeAt (LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr hAncPS') n.expr hInt.mem
  rw [hChildAtPar, Option.some.injEq] at hCAP'; subst childAtPar'
  have hOffEnv := (list_mapM_congr fun e he => evalPureInt_agreeOn_scope (ep.offsets_safe e he) hInv.hAg0).trans hOffM
  have hSlEnv : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns env e).map some) = .ok sliceVals :=
    (list_mapM_congr fun s? hs => by cases s? with | none => rfl | some e => dsimp only; rw [evalPureInt_agreeOn_scope (ep.outputSlice_safe _ hs e rfl) hInv.hAg0]).trans hSlM
  have hEkV := ep.emitKind_valid
  have hEkMap : match tr.emitKind with
      | .cropOnly _ => parentNode.expr.dims.length ≤ childAtPar.length
      | .sliceView sl => sl = tr.outputSlice ∧ sl.length ≤ parentNode.expr.dims.length ∧ parentNode.expr.dims.length ≤ childAtPar.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < parentNode.expr.dims.length, ∀ cd, (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childAtPar.length
      | .shiftedMakeBuffer offs _ => offs = tr.offsets ∧ parentNode.expr.dims.length ≤ childAtPar.length ∧
          parentNode.expr.dims.length ≤ tr.offsets.length ∧ ∀ off ∈ tr.offsets, isPureExpr off = true := by
    cases hEt : tr.emitKind with
    | cropOnly _ => simp only [AliasEdgeEmitKindValid, hEt] at hEkV; rw [hCAPLen, ← hChExprEq, hEkV.rank_eq]
    | sliceView _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; have := hEkV.rank_add
      exact ⟨hEkV.slices_eq.trans (ep.bwd_outputSlice_eq hEkV.isBackward).symm, hEkV.slices_len_le, by rw [hCAPLen, ← hChExprEq]; omega⟩
    | transposeView perm _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; intro _ _ cd hF
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
      have : j < perm.length := by simpa using hj
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj
      have := (isBijectivePerm_props hEkV.bijective).1; rw [hCAPLen, ← hChExprEq]; omega
    | shiftedMakeBuffer _ _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV
      exact ⟨hEkV.offs_eq, by rw [hCAPLen, ← hChExprEq, hEkV.rank_eq], by rw [ep.offsets_len, hEkV.rank_eq], fun off hoff => (ep.offsets_safe off hoff).1⟩
  have hSafeMap := mapChildBoxToParent_safe (parentRank := parentNode.expr.dims.length) (boxSafe_to_true hCAPSafe)
    (fun _ h => exprSafe_mono (fun _ _ => trivial) (ep.offsets_safe _ h))
    (fun _ h _ he => exprSafe_mono (fun _ _ => trivial) (ep.outputSlice_safe _ h _ he))
    (by cases hEt : tr.emitKind <;> simp only [hEt] at hEkMap ⊢ <;> exact hEkMap.1)
  obtain ⟨eMapped, hEvMap⟩ : ∃ eMapped, evalPureBox ctx.opEnv.exprFns env (mapChildBoxToParent tr childAtPar parentNode.expr.dims.length) = .ok eMapped := by
    cases hEt : tr.emitKind with
    | cropOnly _ | transposeView _ _ => exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h) (by simpa [hEt] using hEkMap) hEvChildAtPar hOffEnv
    | shiftedMakeBuffer _ _ =>
      exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h)
        (by simp only [hEt] at hEkMap ⊢; exact ⟨hEkMap.2.1, hEkMap.1, hEkMap.2.2⟩) hEvChildAtPar hOffEnv
    | sliceView sl =>
      simp only [hEt] at hEkMap; unfold mapChildBoxToParent; simp only [hEt]
      apply evalPureBox_of_getElem?_ok; intro _ iv hd
      refine mapChildBoxToParent_go_mem_ok (fun j hj => by
        obtain ⟨oi, _, hEv⟩ := (evalPureBox_getElem?_ok hEvChildAtPar).2 j childAtPar[j] (List.getElem?_eq_getElem hj)
        exact ⟨oi, by simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using hEv⟩)
        parentNode.expr.dims.length 0 sl ?_ (by omega) hEkMap.2.1 iv (List.mem_of_getElem? hd)
      intro _ hs? e he; subst he; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs?
      obtain ⟨hLenSE, hAllSE⟩ := mapM_except_eq_ok_iff.mp hSlEnv
      have hkV : k < sliceVals.length := by rw [← hEkMap.1] at hLenSE; omega
      have hIt := hAllSE k (some e) sliceVals[k] (by rw [← hEkMap.1, List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkV)
      cases hEv : evalPureInt ctx.opEnv.exprFns env e with | error _ => simp [hEv, Except.map] at hIt | ok v => exact ⟨v, rfl⟩
  exact ⟨childAtPar, eMapped, hChildAtPar, hEvMap, hSafeMap, fun c hc => mapChildBoxToParent_eval hEvChildAtPar hEvMap hOffEnv hSlEnv hEkMap (hSubAtPar c hc)⟩

private theorem paddedCopy_edge_props {copyOp : Option CopyOpId} {inMBs : List MathBuf} {srcMB : MathBuf}
    (hfOrigMem : sf.orig ∈ ctx.spec.funcs) (hKind : sf.orig.kind = .copy copyOp tr.isPadded) (hPad : tr.isPadded = true)
    (hOuts : sf.orig.outputs = [o]) (hInLen : inMBs.length = sf.orig.inputs.length)
    (hOrigGet : sf.orig.inputs[tr.inputIdx]? = some sinp.orig) (hSrcIn : inMBs[tr.inputIdx]? = some srcMB)
    (hSameRoot : ctx.al.forest.findRoot sinp.orig.buffer = ctx.al.forest.findRoot o.buffer) :
    ∃ padOrig padMB, sinp.orig.outputCrop.all isUnconstrainedInterval = true ∧ sf.orig.inputs.zip inMBs = [(sinp.orig, srcMB), (padOrig, padMB)] := by
  obtain ⟨srcOrig, padOrig, _, _, _, hInsEq, _, _, hSrcOCU, _⟩ := (ctx.ha.resolved_valid.copy_struct sf.orig hfOrigMem copyOp true (hPad ▸ hKind)).2.2.1 rfl
  have hIdxLt : tr.inputIdx < 2 := by have := (List.getElem?_eq_some_iff.mp hOrigGet).1; rw [hInsEq] at this; exact this
  have hIdx0 : tr.inputIdx = 0 := by
    by_contra hNe; have h1 : tr.inputIdx = 1 := by omega
    have hPadDisj := ctx.hal.trees_call_pad_disjoint sf.orig hfOrigMem; rw [hKind, hPad] at hPadDisj
    rw [h1, hInsEq] at hOrigGet; simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hOrigGet
    exact (hPadDisj srcOrig padOrig o hInsEq hOuts).1 (hOrigGet ▸ hSameRoot)
  rw [hIdx0, hInsEq] at hOrigGet; simp only [List.getElem?_cons_zero, Option.some.injEq] at hOrigGet; subst srcOrig
  rcases inMBs with _ | ⟨a, _ | ⟨b, _ | _⟩⟩ <;> try (simp [hInsEq] at hInLen; done)
  rw [hIdx0] at hSrcIn; simp only [List.getElem?_cons_zero, Option.some.injEq] at hSrcIn; subst a
  exact ⟨padOrig, b, hSrcOCU, by simp [hInsEq]⟩

private theorem padded_inCrop_hit (hInv : SimInv ctx r env live done st)
    {box : BoxExpr} {eBox eIC : List (Option Int × Option Int)} {c : Coord}
    (hSafeIC : BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.inputCrop) (hSafeBox : BoxSafe (fun _ => True) box)
    (hPadSafe : (if sinp.inputCrop.all isUnconstrainedInterval then true else proveBoxSubset box sinp.inputCrop) = true)
    (hEvBox : evalPureBox ctx.opEnv.exprFns env box = .ok eBox) (hEvIC : evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.inputCrop = .ok eIC)
    (hcBox : MathBuf.CoordInOptBox eBox c) : MathBuf.CoordInOptBox eIC c := by
  by_cases hAllIC : sinp.inputCrop.all isUnconstrainedInterval = true
  · obtain ⟨eIC', hEvIC', hContIC'⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := ctx.sanEnv) hAllIC
    rw [hEvIC, Except.ok.injEq] at hEvIC'; subst eIC'; exact hContIC' c
  · simp only [hAllIC, Bool.false_eq_true, ↓reduceIte] at hPadSafe
    exact proveBoxSubset_boxEvalCovers_any hSafeBox (boxSafe_to_true hSafeIC) hPadSafe eBox eIC
      hEvBox ((evalPureBox_agreeOn_scope hSafeIC hInv.hAg0).trans hEvIC) c hcBox

private theorem bwd_unpadded_sibling_none {parentNode : BufferNode} {mappedInParent parOrig : BoxExpr}
    {cP : Coord} {eOC : List (Option Int × Option Int)}
    (hSfMem : sf ∈ ctx.ap.sanFuncs) (hSinpAt : sf.inputs[tr.inputIdx]? = some sinp)
    (hIsMulti : tr.isMultiInput = decide (sf.inputs.length > 1))
    (hMultiSafe : tr.isMultiInput = true → multiInputSliceSafe sf tr.inputIdx parentNode.expr.dims.length mappedInParent parOrig = true)
    (hEvOC : evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.outputCrop = .ok eOC) (hcOC : MathBuf.CoordInOptBox eOC cP)
    (hSlOkP : sliceCheckBool ctx.opEnv.exprFns ctx.sanEnv sinp.outputSlice cP = true)
    {j : Nat} {inpJ : FuncInput} {mbJ : MathBuf} (hjNe : j ≠ tr.inputIdx) (hjInp : sf.orig.inputs[j]? = some inpJ) :
    evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inpJ mbJ none cP = none := by
  have hSfP := ctx.ha.sanFuncs_props sf hSfMem
  have hIdxLt := (List.getElem?_eq_some_iff.mp hSinpAt).1
  have hIdxO : tr.inputIdx < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
  have hjLtS : j < sf.inputs.length := by have := (List.getElem?_eq_some_iff.mp hjInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxO)
  have hMSafe := hMultiSafe (by rw [hIsMulti]; exact decide_eq_true (by omega))
  unfold multiInputSliceSafe at hMSafe; rw [hSinpAt] at hMSafe; dsimp only at hMSafe; simp_bool at hMSafe
  have hDisjAll := List.all_eq_true.mp hMSafe.1.1 (sf.inputs[j], j) (List.mem_iff_getElem.mpr ⟨j, by simp [hjLtS], by simp [List.getElem_zipIdx]⟩)
  simp_bool at hDisjAll
  have hInpPJ := hSfP.inputProps j sf.inputs[j] inpJ (List.getElem?_eq_getElem hjLtS) hjInp
  cases hEvJ : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inpJ mbJ none cP with
  | none => rfl
  | some _ =>
    exfalso; obtain ⟨hSlJT, eOCJ, hEvOCJ, hcOCJ⟩ := evalCopyInputAt_slice_hit_of_some hEvJ
    obtain ⟨svJ, hSvOrigJ⟩ := evalOptIntExprList_of_all_ok (hInpPJ.orig_outputSlice_pure ctx.hSan) fun _ hs? e he => by
      subst he; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
      exact ⟨_, sliceCheck_getElem? hSlJT (by rw [List.getElem?_eq_getElem hd, hgd])⟩
    have hSvSanGet := (evalOptIntExprList_getElem_iff hInpPJ.outputSlice_safe.1).mp ((hInpPJ.eval_outputSlice ctx.hSan).trans hSvOrigJ)
    have hSvOrigGet := (evalOptIntExprList_getElem_iff (hInpPJ.orig_outputSlice_pure ctx.hSan)).mp hSvOrigJ
    have hSlSanJ : ∀ d e, sf.inputs[j].outputSlice[d]? = some (some e) → evalPureInt ctx.opEnv.exprFns ctx.sanEnv e = .ok (cP.getD d 0) := fun d e hd => by
      have hSh := hInpPJ.outputSlice_isSome d; rw [hd] at hSh
      cases hO : inpJ.outputSlice[d]? with
      | none => simp [hO] at hSh
      | some oe => cases oe with
        | none => simp [hO] at hSh
        | some eO =>
          have hdV : d < svJ.length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := hSvSanGet.1; omega
          have hEvSan := hSvSanGet.2 d (some e) svJ[d] hd (List.getElem?_eq_getElem hdV)
          have hEvOrig := hSvOrigGet.2 d (some eO) svJ[d] hO (List.getElem?_eq_getElem hdV)
          cases hvD : svJ[d] with
          | none => rw [hvD] at hEvSan; exact False.elim hEvSan
          | some _ => rw [hvD] at hEvSan hEvOrig; have h1 := sliceCheck_getElem? hSlJT hO; rw [hEvOrig, Except.ok.injEq] at h1; rw [hEvSan, h1]
    exact copyEdgesDisjoint_sound (boxSafe_to_true hInpP.outputCrop_safe) (boxSafe_to_true hInpPJ.outputCrop_safe)
      (optExprList_mem_safe hInpP.outputSlice_safe.1 hInpP.outputSlice_safe.2.1) (optExprList_mem_safe hInpPJ.outputSlice_safe.1 hInpPJ.outputSlice_safe.2.1)
      (hDisjAll.resolve_left hjNe) (fun _ _ hd => sliceCheck_getElem? hSlOkP hd) hSlSanJ hEvOC ((hInpPJ.eval_outputCrop ctx.hSan).trans hEvOCJ) hcOC hcOCJ

private theorem alias_edge_unpInCrop {copyOp : Option CopyOpId}
    (hSfMem : sf ∈ ctx.ap.sanFuncs) (hOuts : sf.orig.outputs = [o]) (hSinpAt : sf.inputs[tr.inputIdx]? = some sinp)
    (hKind : sf.orig.kind = .copy copyOp tr.isPadded) (hUnpS : unpaddedInputCropSafe ctx.ap sf sinp = true)
    {cOut cSrc : Coord} {eOC : List (Option Int × Option Int)}
    (hEvOC : evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.outputCrop = .ok eOC) (hcOC : MathBuf.CoordInOptBox eOC cOut)
    (hBndEv : sinp.bounds.mapM (fun iv => match iv.min with
      | some e => evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.sanEnv o.dims (dropSlicedCoords sinp.outputSlice cOut)) e
      | none => .error .outOfBounds) = .ok cSrc) :
    ∃ eIC, evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.inputCrop = .ok eIC ∧ MathBuf.CoordInOptBox eIC cSrc := by
  have hv := ctx.ha.resolved_valid; have hSfP := ctx.ha.sanFuncs_props sf hSfMem; have hSinpMem := List.mem_of_getElem? hSinpAt
  have hIdxO : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxO)
  obtain ⟨_, _, hDimsNd, _⟩ := hv.funcs_outputs_valid sf.orig hSfP.orig_mem o (by rw [hOuts]; exact List.mem_cons_self)
  unfold unpaddedInputCropSafe at hUnpS; rw [hOuts] at hUnpS; dsimp only at hUnpS
  have hSanP : ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
    fun iv hiv => let ⟨e, h1, h2, _⟩ := (hSfP.copyProps copyOp tr.isPadded hKind).point_bounds sinp hSinpMem iv hiv; ⟨e, h1, h2⟩
  have hOrigP : ∀ iv ∈ sinp.orig.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
    (hv.copy_struct sf.orig hSfP.orig_mem copyOp tr.isPadded hKind).2.1 sinp.orig (hInpP.orig_eq ▸ List.getElem_mem hIdxO)
  have hEvSanBox := (pointBox_eval_iff_mapM (fnEnv := ctx.opEnv.exprFns)
      (ρ := bindOutputCoords ctx.sanEnv o.dims (dropSlicedCoords sinp.outputSlice cOut)) hSanP).mpr
    ((list_mapM_map_except _ _ _).trans ((list_mapM_congr fun iv hiv => by obtain ⟨e, hm, _⟩ := hSanP iv hiv; simp [hm]).trans hBndEv))
  rw [dropSlicedCoords_eq_of_shape (s₂ := sinp.orig.outputSlice) cOut (fun idx => by rw [hInpP.orig_eq]; exact hInpP.outputSlice_isSome idx),
      evalPureBox_sanBounds_eq ctx.ha ctx.hSan (fun _ _ => rfl) hSfMem hSinpMem (by simp [hOuts]) _] at hEvSanBox
  obtain ⟨eIC, hEvICOrig, hcIC⟩ := edgeInputCropImplied_sound (by simpa [ctx.ha.spec_eq] using hUnpS) hDimsNd
    (hInpP.orig_eq ▸ hInpP.orig_outputCrop_pure ctx.hSan) (by rw [hInpP.orig_eq, ← hInpP.eval_outputCrop ctx.hSan]; exact hEvOC) hcOC
    (pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hOrigP iv hiv; ⟨e, h1⟩) ((pointBox_eval_iff_mapM hOrigP).mp hEvSanBox))
  exact ⟨eIC, by rw [hInpP.eval_inputCrop ctx.hSan, ← hInpP.orig_eq]; exact hEvICOrig, hcIC⟩

private theorem bwd_sliceCheck_ok {ch pa : BufferNode} {cSym pSym : Var}
    {offVals : List Int} {sliceVals : List (Option Int)} {c : Coord}
    (ep : AliasEdgeProps ctx.spec ctx.al.folded ctx.al.forest cSym pSym tr ch pa sf sinp o)
    (hFwdF : tr.isForward = false)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals) :
    sliceCheckBool ctx.opEnv.exprFns ctx.sanEnv sinp.outputSlice (evalEdgeMap tr pa.expr.dims.length offVals sliceVals c) = true := by
  cases hEt : tr.emitKind with
  | cropOnly _ | transposeView _ _ | shiftedMakeBuffer _ _ =>
    exact sliceCheck_of_all_none (ep.bwd_noSlice_unless_sliceView hFwdF fun _ h => by rw [hEt] at h; cases h) _
  | sliceView _ =>
    have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEt] at hEkV
    have hTrSlEq := ep.bwd_outputSlice_eq hFwdF
    rw [List.all_eq_true]; rintro ⟨s?, d'⟩ hpr; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hpr
    have hdL : d < sinp.outputSlice.length := by simpa using hd
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgd; have : d' = d := by omega
    subst d'; cases s? with
    | none => rfl
    | some e =>
      obtain ⟨hLenSl, hMapSl⟩ := mapM_except_eq_ok_iff.mp hSlM; rw [hTrSlEq] at hLenSl
      have hdV : d < sliceVals.length := by omega
      have hEvD := hMapSl d (some e) sliceVals[d] (by rw [hTrSlEq, List.getElem?_eq_getElem hdL, hgd.1]) (List.getElem?_eq_getElem hdV)
      cases hEvE : evalPureInt ctx.opEnv.exprFns ctx.sanEnv e with
      | error _ => simp [hEvE, Except.map] at hEvD
      | ok v =>
        simp only [hEvE, Except.map, Except.ok.injEq] at hEvD; simp only [hEvE, beq_iff_eq]
        exact evalEdgeMap_sliceView_matches_slice (parentRank := pa.expr.dims.length) (offVals := offVals)
          hEt c d v (by have := hEkV.slices_len_le; rw [← hEkV.slices_eq] at hdL; omega) (by rw [List.getElem?_eq_getElem hdV, ← hEvD])

end AliasEdgeHelpers

/-- Unified functional-semantics bridge for a single Stage 3b alias edge `(n.sym, parentSym, tr)`:
    relates `mbChild.data` and `mbParent.data` along `evalEdgeMap` across all 4
    `(tr.isForward, tr.isPadded)` combinations. -/
theorem alias_edge_val_eq {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r)
    {parentSym : Var} {tr : AliasTransform}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    {parentNode : BufferNode} (hPaF : ctx.ap.findNode? parentSym = some parentNode)
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals)
    {mbChild mbParent : MathBuf}
    (hmbC : ctx.valMap n.sym = some mbChild) (hmbP : ctx.valMap parentSym = some mbParent) :
    let cr := n.expr.dims.length
    let pr := parentNode.expr.dims.length
    let cMap : Coord → Coord := evalEdgeMap tr pr offVals sliceVals
    -- (1) Forward padded: whenever `cP ∈ rawBoundsAt parent.storeAt parentSym` and `mbParent.ContainsCoord cP`
    (tr.isForward = true → tr.isPadded = true →
      ∀ parOrig eParOrig, ctx.fp.rawBoundsAt parentNode.storeAt parentSym = some parOrig →
        evalPureBox ctx.opEnv.exprFns env parOrig = .ok eParOrig →
        ∀ c : Coord, MathBuf.CoordInOptBox eParOrig (cMap c) →
          mbParent.ContainsCoord (cMap c) →
          mbChild.data (canonCoord cr c) = mbParent.data (cMap c)) ∧
    -- (2) Forward unpadded: exact formula for `mbChild.data x`!
    (tr.isForward = true → tr.isPadded = false →
      (∀ x : Coord, mbChild.data x =
        if mbParent.containsCoord (cMap x) then mbParent.data (cMap x) else none) ∧
      (∀ x : Coord, mbChild.data x = mbChild.data (canonCoord cr x))) ∧
    -- (3) Backward (padded or unpadded): whenever `c ∈ rawBoundsAt r n.sym`, `parOrig` evaluates, and `mbChild.ContainsCoord (canonCoord cr c)`!
    (tr.isForward = false →
      ∀ childBox eChild parOrig eParOrig,
        ctx.fp.rawBoundsAt r n.sym = some childBox →
        evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild →
        ctx.fp.rawBoundsAt parentNode.storeAt parentSym = some parOrig →
        evalPureBox ctx.opEnv.exprFns env parOrig = .ok eParOrig →
        ∀ c : Coord, MathBuf.CoordInOptBox eChild c →
          mbChild.ContainsCoord (canonCoord cr c) →
          mbChild.data (canonCoord cr c) = mbParent.data (cMap c)) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, sf, sinp, o, hChF, hPaF', hSfF, hOuts, hSinpAt, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  have hChInfo := findNode?_basic ctx.hf hChF; have hPaInfo := findNode?_basic ctx.hf hPaF
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa
  have hChExprEq : ch.expr = n.expr := Option.some.inj
    (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hChInfo.expr_mem, hChInfo.expr_sym_eq⟩).symm.trans
     ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInt.mem, hbSym⟩))
  have hChSt : ch.storeAt = r := hChInfo.storeAt_eq.trans hStEq
  have hSfMem := List.mem_of_find?_eq_some hSfF; have hSfP := ctx.ha.sanFuncs_props sf hSfMem
  have hfOrigMem := hSfP.orig_mem; have hIdxLt := (List.getElem?_eq_some_iff.mp hSinpAt).1
  have hIdxOrigLt : tr.inputIdx < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxOrigLt)
  obtain ⟨copyOp, hKind⟩ := ep.kind_copy
  obtain ⟨inMBs, hInLen, hInLookup, hSat⟩ := ctx.hValMap.2.2 sf.orig hfOrigMem; rw [hKind] at hSat
  obtain ⟨mbOut, hmbOut, hOutData⟩ := hSat o (by rw [hOuts]; exact List.mem_cons_self)
  obtain ⟨srcMB, hSrcVM, hSrcIn⟩ := hInLookup tr.inputIdx sinp.orig (hInpP.orig_eq ▸ List.getElem?_eq_getElem hIdxOrigLt)
  have hSliceOkSan : ∃ slVals, evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) ctx.sanEnv {} sinp.outputSlice = .ok (slVals, {}) := by
    cases hFwd : tr.isForward with
    | true => exact ⟨_, evalOptIntExprList_of_all_none (ep.fwd_noSlice hFwd)⟩
    | false =>
      rw [ep.bwd_outputSlice_eq hFwd] at hSlM; obtain ⟨hLenSl, hMapSl⟩ := mapM_except_eq_ok_iff.mp hSlM
      refine ⟨sliceVals, (evalOptIntExprList_getElem_iff hInpP.outputSlice_safe.1).mpr ⟨hLenSl.symm, fun d oe ov h1 h2 => ?_⟩⟩
      have hEv := hMapSl d oe ov h1 h2
      cases oe with
      | none => peel_monad at hEv; subst ov; trivial
      | some e => cases h0 : evalPureInt ctx.opEnv.exprFns ctx.sanEnv e with
        | error _ => simp [h0, Except.map] at hEv | ok _ => simp only [h0, Except.map, Except.ok.injEq] at hEv; subst ov; exact h0
  have hBridgeSinp := evalCopyInputAt_san_eq ctx.ha ctx.hSan (fun _ _ => rfl) hSfMem hKind (List.mem_of_getElem? hSinpAt)
    (by rw [hOuts]; exact List.mem_cons_self) hSliceOkSan srcMB
  have hOrigGet : sf.orig.inputs[tr.inputIdx]? = some sinp.orig := by rw [List.getElem?_eq_getElem hIdxOrigLt, hInpP.orig_eq]
  have hCropChk := ctx.hAliasCropChecks n.sym parentSym tr hEdge sf sinp hSfF hSinpAt
  have hEdgeProps := evalEdgeMap_props hEdge hChF hPaF hOffM hSlM
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Forward padded (`tr.isForward = true ∧ tr.isPadded = true`)
    intro hFwd hPad
    have hSinpBuf := ep.fwd_sinp_buf hFwd; have hOBuf := ep.fwd_out_buf hFwd; have hSlNone := ep.fwd_noSlice hFwd
    rw [hOBuf, hmbC, Option.some.injEq] at hmbOut; rw [hSinpBuf, hmbP, Option.some.injEq] at hSrcVM; subst mbOut srcMB
    obtain ⟨_, padMB, _, hZipEq⟩ := paddedCopy_edge_props hfOrigMem hKind hPad hOuts hInLen hOrigGet hSrcIn
      (by rw [hSinpBuf, hOBuf]; exact (ctx.hal.acyclic n.sym parentSym tr hEdge).2.symm)
    have hPadP := ep.paddedProps hPad; have hPadSafe := hPadP.inputCrop_safe; simp only [hFwd, ↓reduceIte] at hPadSafe
    obtain ⟨eIC, hEvIC⟩ := hCropChk.2 hPad
    intro parOrig eParOrig hParOrig hEvParOrig c hcPar hcContP
    rw [hOutData (canonCoord n.expr.dims.length c)]; unfold evalCopyFuncAt; simp only [hPad, ↓reduceIte, hZipEq]; rw [← hBridgeSinp (some padMB)]
    obtain ⟨eOC, hEvOC, hContOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := ctx.sanEnv) (ep.fwd_unconstrainedCrop hFwd)
    have hSrcEv := mapM_bounds_toOpt (ep.coord_eq_fwd hFwd ctx.opEnv.exprFns ctx.sanEnv offVals sliceVals hOffM hSlM (canonCoord n.expr.dims.length c))
    rw [hChExprEq] at hEdgeProps; rw [hEdgeProps.2.2.2 c] at hSrcEv
    obtain ⟨parOrig', _, hPO', _, _, _, hPOSafe, _, _⟩ :=
      ctx.hf.bounds_complete parentNode.storeAt (by rw [hPadP.fwd_storeAt_eq hFwd, hChSt]; exact hInv.hr) parentNode.expr hPaInfo.expr_mem
    rw [hPaInfo.expr_sym_eq, hParOrig, Option.some.injEq] at hPO'; subst parOrig'
    unfold paddedInputCropSafe at hPadSafe; rw [hPaInfo.sym_eq, hParOrig, Option.getD_some] at hPadSafe
    rw [evalCopyInputAt_eq_of_hit' (inp := sinp.toFuncInput) (sliceCheck_of_all_none hSlNone _) hEvOC (hContOC _)
          (by dsimp only [SanitizedFuncInput.toFuncInput]; rw [dropSlicedCoords_of_all_none hSlNone]; exact hSrcEv) hEvIC
          (padded_inCrop_hit hInv hInpP.inputCrop_safe (boxSafe_true_of_foldScope hPOSafe) hPadSafe hEvParOrig hEvIC hcPar),
        (mathBuf_containsCoord_iff mbParent _).mpr hcContP]; rfl
  · -- (2) Forward unpadded (`tr.isForward = true ∧ tr.isPadded = false`)
    intro hFwd hPadF
    have hSinpBuf := ep.fwd_sinp_buf hFwd; have hOBuf := ep.fwd_out_buf hFwd; have hSlNone := ep.fwd_noSlice hFwd
    rw [hOBuf, hmbC, Option.some.injEq] at hmbOut; rw [hSinpBuf, hmbP, Option.some.injEq] at hSrcVM; subst mbOut srcMB
    have hLen1 : sf.orig.inputs.length = 1 := by
      have hDec := ep.unpadded_isMulti hPadF; rw [ep.fwd_notMulti hFwd] at hDec
      have : sf.inputs.length ≤ 1 := by by_contra hGt; rw [decide_eq_true (by omega)] at hDec; cases hDec
      have := hSfP.inputs_len; omega
    have hZipEq : sf.orig.inputs.zip inMBs = [(sinp.orig, mbParent)] := by
      have hIdx0 : tr.inputIdx = 0 := by omega
      rcases hOI : sf.orig.inputs with _ | ⟨a, _ | _⟩ <;> try (simp [hOI] at hLen1; done)
      rcases hIM : inMBs with _ | ⟨b, _ | _⟩ <;> try (simp [hIM, hOI] at hInLen; done)
      rw [hIdx0, hOI] at hOrigGet; rw [hIdx0, hIM] at hSrcIn; simp only [List.getElem?_cons_zero, Option.some.injEq] at hOrigGet hSrcIn; subst a b; rfl
    have hEvalAt : ∀ x : Coord, mbChild.data x = if mbParent.containsCoord (evalEdgeMap tr parentNode.expr.dims.length offVals sliceVals x) then
        mbParent.data (evalEdgeMap tr parentNode.expr.dims.length offVals sliceVals x) else none := fun x => by
      rw [hOutData x]; unfold evalCopyFuncAt; simp only [hPadF, Bool.false_eq_true, ↓reduceIte, hZipEq, List.foldl_cons, List.foldl_nil]; rw [← hBridgeSinp none x]
      obtain ⟨eOC, hEvOC, hContOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := ctx.sanEnv) (ep.fwd_unconstrainedCrop hFwd)
      have hBndEv := ep.coord_eq_fwd hFwd ctx.opEnv.exprFns ctx.sanEnv offVals sliceVals hOffM hSlM x
      obtain ⟨eIC, hEvIC, hcIC⟩ := alias_edge_unpInCrop hSfMem hOuts hSinpAt hKind (ep.unpadded_inputCrop_safe hPadF) hEvOC (hContOC x)
        (by rw [dropSlicedCoords_of_all_none hSlNone]; exact hBndEv)
      rw [evalCopyInputAt_eq_of_hit' (inp := sinp.toFuncInput) (sliceCheck_of_all_none hSlNone x) hEvOC (hContOC x)
            (by dsimp only [SanitizedFuncInput.toFuncInput]; rw [dropSlicedCoords_of_all_none hSlNone]; exact mapM_bounds_toOpt hBndEv) hEvIC hcIC]
      cases mbParent.containsCoord _ <;> cases mbParent.data _ <;> rfl
    exact ⟨hEvalAt, fun x => by have hE := hEdgeProps.2.2.2 x; rw [hChExprEq] at hE; rw [hEvalAt x, hEvalAt _, hE]⟩
  · -- (3) Backward (`tr.isForward = false`, padded or unpadded!)
    intro hFwdF childBox eChild parOrig eParOrig hChildB hEvChild hParOrig hEvParOrig c hcChild hcContC
    have hSinpBuf := ep.bwd_sinp_buf hFwdF; have hOBuf := ep.bwd_out_buf hFwdF
    rw [hOBuf, hmbP, Option.some.injEq] at hmbOut; rw [hSinpBuf, hmbC, Option.some.injEq] at hSrcVM; subst mbOut srcMB
    set cP := evalEdgeMap tr parentNode.expr.dims.length offVals sliceVals c; set cCan := canonCoord n.expr.dims.length c
    obtain ⟨childAtPar, eMapped, hChildAtPar, hEvMap, hSafeMap, hcMappedAll⟩ :=
      mapChildBoxToParent_edge_ok hInv hInt hbSym hStEq hEdge hPaF hOffM hSlM hChildB hEvChild
    obtain ⟨_, rn, _, hRnF, _, _, _, _⟩ := findRoot_has_node ctx (v := parentSym)
      (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩]; rfl)
    have hRnNI : rn.isInput = false := by
      cases h1 : rn.isInput with | false => rfl | true => have := (ep.extRootProps rn hRnF (Or.inl h1)).isForward; rw [hFwdF] at this; cases this
    have hRnNC : rn.isConstant = false := by
      cases h2 : rn.isConstant with | false => rfl | true => have := (ep.extRootProps rn hRnF (Or.inr h2)).isForward; rw [hFwdF] at this; cases this
    have hBoundsNonExt := (ep.mutRootProps rn hRnF hRnNI hRnNC).boundsProps childAtPar parOrig (hbSym ▸ hChildAtPar) hParOrig
    have hSlOkP := bwd_sliceCheck_ok (offVals := offVals) (c := c) ep hFwdF hSlM
    have hOutCropOk : ∃ eOC, evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.outputCrop = .ok eOC ∧ MathBuf.CoordInOptBox eOC cP := by
      cases hPadB : tr.isPadded with
      | true =>
        obtain ⟨_, _, hSrcOCU, _⟩ := paddedCopy_edge_props hfOrigMem hKind hPadB hOuts hInLen hOrigGet hSrcIn
          (by rw [hSinpBuf, hOBuf]; exact (ctx.hal.acyclic n.sym parentSym tr hEdge).2)
        obtain ⟨eOC, hEvOCO, hContOCO⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := ctx.rootEnv) hSrcOCU
        exact ⟨eOC, (hInpP.orig_eq ▸ hInpP.eval_outputCrop ctx.hSan).trans hEvOCO, hContOCO cP⟩
      | false =>
        by_cases hAllOC : sinp.outputCrop.all isUnconstrainedInterval = true
        · obtain ⟨eOC, hEvOC, hContOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := ctx.sanEnv) hAllOC; exact ⟨eOC, hEvOC, hContOC cP⟩
        · obtain ⟨eOC, hEvOC⟩ := hCropChk.1 hFwdF hPadB
          exact ⟨eOC, hEvOC, proveBoxSubset_boxEvalCovers_any hSafeMap (boxSafe_to_true hInpP.outputCrop_safe)
            (hBoundsNonExt.bwd_outputCrop_sub hFwdF hPadB (by cases h0 : sinp.outputCrop <;> simp [h0] at hAllOC ⊢))
            eMapped eOC hEvMap ((evalPureBox_agreeOn_scope hInpP.outputCrop_safe hInv.hAg0).trans hEvOC) cP (hcMappedAll c hcChild)⟩
    obtain ⟨eOC, hEvOC, hcOC⟩ := hOutCropOk
    have hBndEv := ep.coord_eq_bwd_left hFwdF ctx.opEnv.exprFns ctx.sanEnv offVals sliceVals hOffM hSlM c
    rw [show ((List.range ch.expr.dims.length).map fun d => c.getD d 0) = cCan by simp [cCan, canonCoord, hChExprEq]] at hBndEv
    have hInCropOk : ∃ eIC, evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.inputCrop = .ok eIC ∧ MathBuf.CoordInOptBox eIC cCan := by
      cases hPadB : tr.isPadded with
      | false => exact alias_edge_unpInCrop hSfMem hOuts hSinpAt hKind (ep.unpadded_inputCrop_safe hPadB) hEvOC hcOC hBndEv
      | true =>
        obtain ⟨eIC, hEvIC⟩ := hCropChk.2 hPadB
        have hPadSafe := (ep.paddedProps hPadB).inputCrop_safe; simp only [hFwdF, Bool.false_eq_true, ↓reduceIte] at hPadSafe
        unfold paddedInputCropSafe at hPadSafe; rw [hChSt, hChInfo.sym_eq, hChildB, Option.getD_some] at hPadSafe
        obtain ⟨childBox', _, hCB', _, _, _, hCBSafe, _, _⟩ := ctx.hf.bounds_complete r hInv.hr n.expr hInt.mem
        rw [hbSym, hChildB, Option.some.injEq] at hCB'; subst childBox'
        refine ⟨eIC, hEvIC, padded_inCrop_hit hInv hInpP.inputCrop_safe (boxSafe_true_of_foldScope hCBSafe) hPadSafe hEvChild hEvIC fun d lo? hi? hd => ?_⟩
        have hdLt : d < n.expr.dims.length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_getElem?_ok hEvChild).1; omega
        have hGet := hcChild d lo? hi? hd; change (∀ lo, lo? = some lo → lo ≤ cCan.getD d 0) ∧ (∀ hi, hi? = some hi → cCan.getD d 0 ≤ hi); rwa [canonCoord_getD hdLt c]
    obtain ⟨eIC, hEvIC, hcIC⟩ := hInCropOk
    have hEdgeEval : ∀ padBuf?, evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig mbChild padBuf? cP = mbChild.data cCan := fun padBuf? => by
      rw [← hBridgeSinp padBuf? cP, evalCopyInputAt_eq_of_hit' (inp := sinp.toFuncInput) hSlOkP hEvOC hcOC (mapM_bounds_toOpt hBndEv) hEvIC hcIC,
          (mathBuf_containsCoord_iff mbChild cCan).mpr hcContC]; rfl
    rw [hOutData cP]
    cases hPadB : tr.isPadded with
    | true =>
      obtain ⟨_, padMB, _, hZipEq⟩ := paddedCopy_edge_props hfOrigMem hKind hPadB hOuts hInLen hOrigGet hSrcIn
        (by rw [hSinpBuf, hOBuf]; exact (ctx.hal.acyclic n.sym parentSym tr hEdge).2)
      unfold evalCopyFuncAt; simp only [hZipEq]; exact (hEdgeEval (some padMB)).symm
    | false =>
      unfold evalCopyFuncAt; simp only [Bool.false_eq_true, ↓reduceIte]
      have hZipAt : (sf.orig.inputs.zip inMBs)[tr.inputIdx]? = some (sinp.orig, mbChild) := by
        rw [List.getElem?_eq_getElem (by simp [List.length_zip, hInLen, hIdxOrigLt]), List.getElem_zip]
        simp [hInpP.orig_eq.symm, Option.some.inj ((List.getElem?_eq_getElem (by omega)).symm.trans hSrcIn)]
      have hFoldRes := foldl_copyInputs_pick (fun inp srcBuf => evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp srcBuf none cP)
        none hZipAt fun j q hjNe hq => by
          have hjZ := (List.getElem?_eq_some_iff.mp hq).1; rw [List.length_zip] at hjZ
          rw [List.getElem?_eq_getElem (by rw [List.length_zip]; omega), List.getElem_zip, Option.some.injEq] at hq; subst q
          exact bwd_unpadded_sibling_none hSfMem hSinpAt (ep.unpadded_isMulti hPadB)
            (fun hM => (hBoundsNonExt.multiInput_safe hM).2.2) hEvOC hcOC hSlOkP hjNe (List.getElem?_eq_getElem (by omega))
      refine Eq.trans ?_ hFoldRes.symm; rw [hEdgeEval none]; cases mbChild.data cCan <;> rfl

/-- Resolved runtime & invariant metadata for the alias parent of an aliased buffer node `n`. -/
structure AliasParentInfo (ctx : SimCtx) (env : Env) (live : LiveMap) (st : RuntimeState)
    (parentSym : Var) where
  parentNode  : BufferNode
  baseBuf     : BufferVal
  rootSym     : Var
  rootBacking : BufBacking
  allocDims   : List DimVal
  rootBuf     : BufferVal
  pToRoot     : Coord → Coord
  pDiagOffs?  : Option (List Int)
  pElemSize   : Int
  pStorage    : MemoryType
  hPaF        : ctx.ap.findNode? parentSym = some parentNode
  hLkBase     : env.lookupBuf (emitBackingSymForAlias ctx.al parentSym) = some baseBuf
  hRootSym    : rootSym = ctx.al.forest.findRoot parentSym
  hBaseBacking : baseBuf.backing = rootBacking ∨ baseBuf.backing = .none
  hBaseCM     : CoordMapInRange baseBuf
  hBaseToRoot : ∀ cP : Coord, baseBuf.ContainsCoord cP →
    baseBuf.backing = rootBacking ∧
    rootBuf.ContainsCoord (pToRoot cP) ∧
    baseBuf.toAllocCoord cP = rootBuf.toAllocCoord (pToRoot cP)
  hCase       :
    (∃ pInfo, live parentSym = some pInfo ∧
      pInfo.rootSym = rootSym ∧ pInfo.rootBacking = rootBacking ∧
      pInfo.allocDims = allocDims ∧ pInfo.rootBuf = rootBuf ∧
      pInfo.toRoot = pToRoot ∧ pInfo.elemSize = pElemSize ∧ pInfo.storage = pStorage ∧
      (∀ sh, ctx.al.forest.sharedSym? parentSym = some sh → baseBuf = pInfo.sharedBuf) ∧
      (ctx.al.forest.sharedSym? parentSym = none → baseBuf = pInfo.fullBuf) ∧
      (∀ rInfo, live rootSym = some rInfo →
        (∀ p' tr', ctx.al.forest.parentOf? parentSym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true)) →
        ∀ cP, pInfo.fullBuf.ContainsCoord cP → rInfo.fullBuf.ContainsCoord (pToRoot cP))) ∨
    (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some parentSym ∧ ctx.outBufs[j]? = some ob0 ∧
      live parentSym = none ∧ parentSym = rootSym ∧ rootBacking = ob0.backing ∧
      rootBuf = ob0 ∧ baseBuf = ob0 ∧ pToRoot = canonCoord ob0.rank ∧
      (∀ id a0, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a0 → allocDims = a0.dims)) ∨
    (∃ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some parentSym ∧ ctx.inBufs[i]? = some ib ∧
      live parentSym = none ∧ parentSym = rootSym ∧ rootBacking = ib.backing ∧
      rootBuf = ib ∧ baseBuf = ib ∧ pToRoot = canonCoord ib.rank) ∨
    (∃ pb cb, ctx.spec.findBuffer? parentSym = some pb ∧ pb.constant = some cb ∧
      live parentSym = none ∧ parentSym = rootSym ∧ rootBacking = .const cb ∧
      rootBuf = BufferVal.ofConst cb ∧ baseBuf = BufferVal.ofConst cb ∧
      pToRoot = canonCoord pb.dims.length ∧ pb.dims.length = cb.dims.length)
  hMutBase    : rootSym ∉ ctx.spec.inputs →
    (∀ rb, ctx.spec.findBuffer? rootSym = some rb → rb.constant.isNone = true) →
    baseBuf.rank = parentNode.expr.dims.length ∧
    NonBroadcast baseBuf ∧
    (∀ cP, (pToRoot cP).length = rootBuf.rank) ∧
    (∀ c₁ c₂, (∀ d < parentNode.expr.dims.length, c₁.getD d 0 = c₂.getD d 0) → pToRoot c₁ = pToRoot c₂) ∧
    (∀ c₁ c₂, pToRoot c₁ = pToRoot c₂ → ∀ d < parentNode.expr.dims.length, c₁.getD d 0 = c₂.getD d 0) ∧
    (rootSym ∈ ctx.spec.outputs → NonSelfAliased baseBuf) ∧
    (∀ origBox eOrig, ctx.fp.rawBoundsAt parentNode.storeAt parentSym = some origBox →
      evalPureBox ctx.opEnv.exprFns env origBox = .ok eOrig →
      ∀ cP, MathBuf.CoordInOptBox eOrig cP → baseBuf.ContainsCoord cP) ∧
    (∀ pPhys ePhys, (match ctx.al.forest.physBoundsOf? parentSym with
        | some bx => bx
        | none => (ctx.fp.rawBoundsAt parentNode.storeAt parentSym).getD parentNode.allocBounds) = pPhys →
      evalPureBox ctx.opEnv.exprFns env pPhys = .ok ePhys →
      ∀ cP, MathBuf.CoordInOptBox ePhys cP → baseBuf.ContainsCoord cP) ∧
    (rootSym ∉ ctx.spec.outputs →
      (∀ d dv, baseBuf.dims[d]? = some dv →
        dv.foldFactor = ((ctx.al.effectiveDimFoldAt parentSym d).map (·.factor)).getD DimVal.unfolded) ∧
      (ctx.al.forest.chainIsDiagonal parentSym = true →
        ∃ pOffs, pDiagOffs? = some pOffs ∧
          (baseBuf.isEmpty = false → DiagonalCoordMap baseBuf pOffs) ∧
          (∀ (d : Nat) (dv : DimVal), baseBuf.dims[d]? = some dv → dv.stride = 1)))

section AliasParentHelpers

variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem selfRoot_baseToRoot {b : BufferVal} (hCM : CoordMapInRange b) {rk : Nat} (hRk : b.rank = rk) :
    ∀ cP : Coord, b.ContainsCoord cP →
      b.backing = b.backing ∧ b.ContainsCoord (canonCoord rk cP) ∧
      b.toAllocCoord cP = b.toAllocCoord (canonCoord rk cP) :=
  fun cP hcP => ⟨rfl,
    (ContainsCoord_congr b fun _ hd => canonCoord_getD (hRk ▸ hd) cP).mpr hcP,
    toAllocCoord_congr hCM fun _ hd => (canonCoord_getD (hRk ▸ hd) cP).symm⟩

private theorem nonInternal_alias_props (hInv : SimInv ctx r env live done st)
    {sym : Var} {pa : BufferNode} (hPaF : ctx.ap.findNode? sym = some pa)
    (hNotInt : sym ∈ ctx.spec.outputs ∨ sym ∈ ctx.spec.inputs ∨ pa.expr.constant.isSome = true) :
    ctx.al.forest.parentOf? sym = none ∧ ctx.al.forest.findRoot sym = sym ∧
    live sym = none ∧ sym ∉ ctx.al.forest.wasGrown ∧
    ctx.al.forest.sharedSym? sym = none ∧ ctx.al.forest.physBoundsOf? sym = none ∧
    (sym ∉ ctx.spec.outputs → pa.needsUncropped = false) := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf hPaF
  have hPaBufFind : ctx.spec.findBuffer? sym = some pa.expr := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
  have hNotAll : pa.isOutput = true ∨ pa.isInput = true ∨ pa.isConstant = true := by
    rcases hNotInt with h | h | h <;> simp [hPaInfo.isOutput_eq, hPaInfo.isInput_eq, hPaInfo.isConstant_eq, h]
  have hUnal : ctx.al.forest.parentOf? sym = none := by
    cases hP : ctx.al.forest.parentOf? sym with
    | none => rfl
    | some pr =>
      exfalso; obtain ⟨ch', _, _, _, _, hCh'F, _, _, _, _, ep'⟩ :=
        (ctx.hal.edges_valid sym pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).unpack
      rw [hPaF, Option.some.injEq] at hCh'F; subst ch'
      rcases hNotAll with h | h | h <;> simp [ep'.child_notOutput, ep'.child_notInput, ep'.child_notConst] at h
  have hLvNone : live sym = none := by
    cases hL : live sym with
    | none => rfl
    | some info =>
      exfalso; obtain ⟨b', hfb', hInt', _⟩ := hInv.hLiveSound sym info hL; rw [hPaBufFind, Option.some.injEq] at hfb'; subst b'
      rcases hNotInt with hO | hI | hC
      · exact hInt'.notOutput (hPaInfo.expr_sym_eq.symm ▸ hO)
      · exact hInt'.notInput (hPaInfo.expr_sym_eq.symm ▸ hI)
      · have := hInt'.notConst; cases h1 : pa.expr.constant <;> simp [h1] at hC this
  have hNotGrown : sym ∉ ctx.al.forest.wasGrown := fun hG => by
    obtain ⟨nG, _, _, gv⟩ := ctx.hal.grown_valid sym hG; have hF := gv.findNode; rw [hPaF, Option.some.injEq] at hF; subst nG
    rcases hNotAll with h | h | h <;> simp [gv.notOutput, gv.notInput, gv.notConst] at h
  have hNeedF : sym ∉ ctx.spec.outputs → pa.needsUncropped = false := fun hNO => by
    cases h0 : pa.needsUncropped with | false => rfl | true =>
    have hNU := hPaInfo.valid.needsUncropped_iff.mp h0
    rcases hNotInt with hO | hI | hC
    · exact absurd hO hNO
    · exact absurd (hPaInfo.expr_sym_eq.symm ▸ hI) hNU.1
    · have := hNU.2.2.1; cases h1 : pa.expr.constant <;> simp [h1] at hC this
  exact ⟨hUnal, findRoot_of_parentOf?_none hUnal, hLvNone, hNotGrown,
    Option.eq_none_iff_forall_ne_some.mpr fun _ hs => hNotGrown ((ctx.hal.sharedSyms_complete sym).mpr (by simp [hs])),
    Option.eq_none_iff_forall_ne_some.mpr fun _ hs => hNotGrown (ctx.hal.physBounds_only_grown sym (by simp [hs])), hNeedF⟩

private theorem extOut_rootBounds_contains (hInv : SimInv ctx r env live done st)
    {sym : Var} {pa : BufferNode} (hPaF : ctx.ap.findNode? sym = some pa)
    {k : Nat} {ob0 : BufferVal} (hkSym : ctx.spec.outputs[k]? = some sym) (hkOb : ctx.outBufs[k]? = some ob0) :
    ∃ boxR eBoxR, ctx.fp.rawBoundsAt pa.storeAt sym = some boxR ∧
      evalPureBox ctx.opEnv.exprFns env boxR = .ok eBoxR ∧
      ∀ cP, MathBuf.CoordInOptBox eBoxR cP → ob0.ContainsCoord cP := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf hPaF
  have hOut := List.mem_of_getElem? hkSym
  have hPaBufFind : ctx.spec.findBuffer? sym = some pa.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
  have hSt0 : pa.storeAt = 0 := by
    rw [hPaInfo.storeAt_eq, ← hPaInfo.expr_sym_eq]
    exact hv.storeAt_ext_zero pa.expr hPaInfo.expr_mem (Or.inr (Or.inl (hPaInfo.expr_sym_eq.symm ▸ hOut)))
  obtain ⟨boxR, hBoxR, hEvR⟩ := ctx.ha.rootBounds_extOut sym hOut pa.expr hPaBufFind
  obtain ⟨boxR', hBoxR', _, hSafeR, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) pa.expr hPaInfo.expr_mem
  rw [hPaInfo.expr_sym_eq, hBoxR, Option.some.injEq] at hBoxR'; subst boxR'
  have hEvEnv := (evalPureBox_agreeOn_scope hSafeR hInv.hAg0).trans
    (hEvR ctx.hSan (buildSpecEnv_lookupBuf_out hv ctx.outBufs_len ctx.hRootEnv k sym ob0 hkSym hkOb))
  have hObRk := ctx.hOutRank k sym pa.expr ob0 hkSym hPaBufFind hkOb
  refine ⟨boxR, _, hSt0 ▸ hBoxR, hEvEnv, fun cP hcP d dv hdv => ?_⟩
  have hdB : d < pa.expr.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; unfold BufferVal.rank at hObRk; omega
  have hC := hcP d _ _ (by rw [List.getElem?_map, List.getElem?_range hdB]; rfl)
  rw [show ob0.dim d = dv by simp [BufferVal.dim, List.getD_eq_getElem?_getD, hdv]] at hC
  exact Or.inr ⟨hC.1 dv.min rfl, hC.2 dv.max rfl⟩

private theorem lookupAliasParent_extOut (hInv : SimInv ctx r env live done st)
    {parentSym : Var} {pa : BufferNode} (hPaF : ctx.ap.findNode? parentSym = some pa)
    (hHasCh : ctx.al.forest.parentOf.any (fun (_, p, _) => p == parentSym) = true)
    (hOut : parentSym ∈ ctx.spec.outputs) :
    Nonempty (AliasParentInfo ctx env live st parentSym) := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf hPaF
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hOut
  have hkB : k < ctx.outBufs.length := by have := ctx.outBufs_len; omega
  have hkSym : ctx.spec.outputs[k]? = some parentSym := by rw [List.getElem?_eq_getElem hk, hgk]
  have hkOb : ctx.outBufs[k]? = some ctx.outBufs[k] := List.getElem?_eq_getElem hkB
  have hIdxEq : ctx.spec.outputs.idxOf? parentSym = some k := List.idxOf?_eq_some_iff.mpr ⟨hk, hgk, fun j hj hEq =>
    List.pairwise_iff_getElem.mp (List.nodup_append.mp hv.ext_nodup).2.1 j k (Nat.lt_trans hj hk) hk hj (hEq.trans hgk.symm)⟩
  have hBaseSym : emitBackingSymForAlias ctx.al parentSym = ⟨ctx.al.nextVarId + 3 + k⟩ := by
    unfold emitBackingSymForAlias extOutAliasBaseSym?; dsimp only [AliasedPipeline.spec]; rw [hHasCh, ctx.ha.spec_eq, hIdxEq]; rfl
  obtain ⟨_, hRootEq, hLvNone, _, _, hPhysNone, _⟩ := nonInternal_alias_props hInv hPaF (Or.inl hOut)
  set ob0 := ctx.outBufs[k]; have hObMem := List.getElem_mem hkB
  have hObRk := ctx.hOutRank k parentSym pa.expr ob0 hkSym
    ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩) hkOb
  have hObCM := ctx.extBuf_coordMapInRange ob0 (List.mem_append_right _ hObMem)
  obtain ⟨boxR, eBoxR, hBoxR, hEvBoxR, hBoxCont⟩ := extOut_rootBounds_contains hInv hPaF hkSym hkOb
  exact ⟨{
    parentNode := pa, baseBuf := ob0, rootSym := parentSym, rootBacking := ob0.backing,
    allocDims := match ob0.backing with | .alloc id => (ctx.st₀.heap.get? id).map (·.dims) |>.getD [] | _ => [],
    rootBuf := ob0, pToRoot := canonCoord ob0.rank, pDiagOffs? := none, pElemSize := ob0.elemSize, pStorage := pa.expr.storage,
    hPaF := hPaF, hLkBase := hBaseSym ▸ hInv.hExtOutClones k parentSym ob0 hkSym hkOb hHasCh,
    hRootSym := hRootEq.symm, hBaseBacking := Or.inl rfl, hBaseCM := hObCM, hBaseToRoot := selfRoot_baseToRoot hObCM rfl,
    hCase := Or.inr (Or.inl ⟨k, ob0, hkSym, hkOb, hLvNone, rfl, rfl, rfl, rfl, rfl, fun _ _ hbk hg0 => by simp [hbk, hg0]⟩),
    hMutBase := fun _ _ => ⟨hObRk, ctx.outBuf_nonBroadcast ob0 hObMem, canonCoord_length ob0.rank,
      fun _ _ h => List.map_congr_left fun d hd => h d (hObRk ▸ List.mem_range.mp hd),
      fun c₁ c₂ h d hd => by have := congrArg (fun x => x.getD d 0) h; rwa [canonCoord_getD (hObRk.symm ▸ hd), canonCoord_getD (hObRk.symm ▸ hd)] at this,
      fun _ => ctx.hOutNsa ob0 hObMem,
      fun _ _ hO hE cP hcP => by rw [hBoxR, Option.some.injEq] at hO; subst hO; rw [hEvBoxR, Except.ok.injEq] at hE; subst hE; exact hBoxCont cP hcP,
      fun _ _ hP hE cP hcP => by rw [hPhysNone, hBoxR, Option.getD_some] at hP; subst hP; rw [hEvBoxR, Except.ok.injEq] at hE; subst hE; exact hBoxCont cP hcP,
      fun hNO => absurd hOut hNO⟩ }⟩

private theorem lookupAliasParent_internal (hInv : SimInv ctx r env live done st)
    {parentSym : Var} {pa : BufferNode} (hPaF : ctx.ap.findNode? parentSym = some pa)
    (hBaseSym : emitBackingSymForAlias ctx.al parentSym = ctx.al.backingSymForAlias parentSym)
    (hOut : parentSym ∉ ctx.spec.outputs) (hIn : parentSym ∉ ctx.spec.inputs)
    (hcb : pa.expr.constant = none) {pInfo : LiveBufInfo} (hLvP : live parentSym = some pInfo) :
    Nonempty (AliasParentInfo ctx env live st parentSym) := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf hPaF
  have hPaBufFind : ctx.spec.findBuffer? parentSym = some pa.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
  have hLPP := hInv.hLiveProps pa.expr pInfo (hPaInfo.expr_sym_eq ▸ hPaBufFind) (hPaInfo.expr_sym_eq.symm ▸ hLvP)
  cases hSh : ctx.al.forest.sharedSym? parentSym with
  | some shSym =>
    have hGrown := (ctx.hal.sharedSyms_complete parentSym).mpr (by simp [hSh])
    obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid parentSym hGrown
    have hPEqR : parentSym = pInfo.rootSym := by rw [hLPP.hRootSym, hPaInfo.expr_sym_eq, findRoot_of_parentOf?_none gv.unaliased]
    cases hLPP.hRoot with
    | extOut _ _ hOR => exact absurd (List.mem_of_getElem? (hPEqR ▸ hOR.output_at)) hOut
    | extIn _ _ hInR => exact absurd (List.mem_of_getElem? (hPEqR ▸ hInR.input_at)) hIn
    | constBuf rb _ hCR =>
      exfalso; have hfrb := hCR.findBuffer; rw [← hPEqR, hPaBufFind, Option.some.injEq] at hfrb; subst rb
      have := hCR.constant_eq; rw [hcb] at this; cases this
    | internal rb rInfo _ hIR =>
      have := hIR.self_rInfo_eq (hPaInfo.expr_sym_eq.trans hPEqR); subst rInfo
      obtain ⟨shSym', pBox, ePBox, hSh', hLkSh, hPB, hEvPB, hDomPB, _⟩ :=
        hIR.self_grown (hPaInfo.expr_sym_eq.trans hPEqR) (hPaInfo.expr_sym_eq.symm ▸ hGrown)
      rw [hPaInfo.expr_sym_eq, hSh, Option.some.injEq] at hSh'; subst shSym'
      have hrbEq : rb = pa.expr := Option.some.inj ((hPEqR ▸ hIR.findBuffer).symm.trans hPaBufFind); subst rb
      have hShCM : CoordMapInRange pInfo.sharedBuf := fun ae hae p hp => by
        rw [hIR.sharedBuf_coordMap] at hae; simp only [CoordMap.identity, List.mem_map, List.mem_range] at hae
        rcases hae with ⟨d, hd, rfl⟩; simp only [AxisExpr.var, List.mem_singleton] at hp; subst p; exact hIR.sharedBuf_rank ▸ hd
      have hBaseEqSh : emitBackingSymForAlias ctx.al parentSym = shSym := by rw [hBaseSym]; unfold AliasedPipeline.backingSymForAlias; rw [hSh]
      exact ⟨{
        parentNode := pa, baseBuf := pInfo.sharedBuf, rootSym := pInfo.rootSym,
        rootBacking := pInfo.rootBacking, allocDims := pInfo.allocDims, rootBuf := pInfo.rootBuf,
        pToRoot := pInfo.toRoot, pDiagOffs? := some (List.replicate pa.expr.dims.length 0),
        pElemSize := pInfo.elemSize, pStorage := pInfo.storage,
        hPaF := hPaF, hLkBase := hBaseEqSh ▸ hLkSh, hRootSym := hPaInfo.expr_sym_eq ▸ hLPP.hRootSym,
        hBaseBacking := Or.inl (hIR.sharedBuf_backing.trans hIR.rootBacking_eq.symm), hBaseCM := hShCM,
        hBaseToRoot := fun cP hcP => by
          have hMutP := hLPP.hMutable (hPEqR ▸ hIn) fun rb' hfrb' => by rw [← hPEqR, hPaBufFind, Option.some.injEq] at hfrb'; subst rb'; simp [hcb]
          rw [hIR.rootBuf_eq, (hMutP.self_root (hPaInfo.expr_sym_eq.trans hPEqR)).2.2 cP]
          exact ⟨hIR.sharedBuf_backing.trans hIR.rootBacking_eq.symm,
            (ContainsCoord_congr pInfo.sharedBuf fun _ hd => canonCoord_getD (hIR.sharedBuf_rank ▸ hd) cP).mpr hcP,
            toAllocCoord_congr hShCM fun _ hd => (canonCoord_getD (hIR.sharedBuf_rank ▸ hd) cP).symm⟩,
        hCase := Or.inl ⟨pInfo, hLvP, rfl, rfl, rfl, rfl, rfl, rfl, rfl, (fun _ _ => rfl), (fun hN => by rw [hSh] at hN; cases hN),
          fun rInfo' hLvR' hNotFP cP hcP => hLPP.hInRootOrig rInfo' hLvR' (hPaInfo.expr_sym_eq.symm ▸ hNotFP) cP hcP⟩,
        hMutBase := fun hNI hNC => by
          have hMutP := hLPP.hMutable hNI hNC
          refine ⟨hIR.sharedBuf_rank, hIR.sharedBuf_nonBroadcast, hMutP.toRoot_len, hMutP.toRoot_congr, hMutP.toRoot_inj,
            fun hO => absurd (hPEqR ▸ hO) hOut, fun _ _ hOrig hEvOrig cP hcP => ?_, fun _ _ hPhys hEvPhys cP hcP => ?_,
            fun _ => ⟨fun d dv hdv => by
                rw [hIR.sharedBuf_dims] at hdv
                rw [ctx.al.effectiveDimFoldAt_root d gv.unaliased, ← hPaInfo.expr_sym_eq]
                exact (hIR.allocDims_props d dv hdv).2,
              fun _ => ⟨List.replicate pa.expr.dims.length 0, rfl,
                fun _ => by simpa [hIR.sharedBuf_rank] using diagonalCoordMap_identity pInfo.sharedBuf (hIR.sharedBuf_rank.symm ▸ hIR.sharedBuf_coordMap),
                fun d dv hdv => (hIR.allocDims_props d dv (hIR.sharedBuf_dims ▸ hdv)).1⟩⟩⟩
          · obtain ⟨allocB, eAllocB, hAlB, hEvAlB, hAlIff, _⟩ := hMutP.allocBox_ok
            rw [hPaInfo.expr_sym_eq, ← hPaInfo.storeAt_eq, hOrig, Option.some.injEq] at hAlB; subst allocB
            rw [hEvOrig, Except.ok.injEq] at hEvAlB; subst eAllocB
            have hR := (hLPP.hFullToRoot cP ((hAlIff cP).mpr hcP)).2.1
            rw [hIR.rootBuf_eq, (hMutP.self_root (hPaInfo.expr_sym_eq.trans hPEqR)).2.2 cP] at hR
            exact (ContainsCoord_congr pInfo.sharedBuf fun _ hd => canonCoord_getD (hIR.sharedBuf_rank ▸ hd) cP).mp hR
          · rw [hPaInfo.expr_sym_eq] at hPB; rw [hPB] at hPhys; subst hPhys
            rw [hEvPB, Except.ok.injEq] at hEvPhys; subst hEvPhys; exact (hDomPB cP).mpr hcP }⟩
  | none =>
    have hBaseEqIn : emitBackingSymForAlias ctx.al parentSym = inputSymForUse ctx.ap parentSym := by
      rw [hBaseSym]; unfold AliasedPipeline.backingSymForAlias inputSymForUse; rw [hSh]; rfl
    have hPhysNone : ctx.al.forest.physBoundsOf? parentSym = none :=
      Option.eq_none_iff_forall_ne_some.mpr fun _ h0 => by
        have := (ctx.hal.sharedSyms_complete parentSym).mp (ctx.hal.physBounds_only_grown parentSym (by simp [h0])); simp [hSh] at this
    exact ⟨{
      parentNode := pa, baseBuf := pInfo.fullBuf, rootSym := pInfo.rootSym,
      rootBacking := pInfo.rootBacking, allocDims := pInfo.allocDims, rootBuf := pInfo.rootBuf,
      pToRoot := pInfo.toRoot, pDiagOffs? := pInfo.diagOffs?, pElemSize := pInfo.elemSize, pStorage := pInfo.storage,
      hPaF := hPaF, hLkBase := hBaseEqIn ▸ hPaInfo.expr_sym_eq ▸ hLPP.hEnvFull,
      hRootSym := hPaInfo.expr_sym_eq ▸ hLPP.hRootSym,
      hBaseBacking := hLPP.hFullBacking, hBaseCM := hLPP.hFullCM, hBaseToRoot := hLPP.hFullToRoot,
      hCase := Or.inl ⟨pInfo, hLvP, rfl, rfl, rfl, rfl, rfl, rfl, rfl, (fun _ hS => by rw [hSh] at hS; cases hS), (fun _ => rfl),
        fun rInfo' hLvR' hNotFP cP hcP => hLPP.hInRootOrig rInfo' hLvR' (hPaInfo.expr_sym_eq.symm ▸ hNotFP) cP hcP⟩,
      hMutBase := fun hNI hNC => by
        have hMutP := hLPP.hMutable hNI hNC
        obtain ⟨allocB, eAllocB, hAlB, hEvAlB, hAlIff, _⟩ := hMutP.allocBox_ok
        refine ⟨hMutP.full_rank, hMutP.full_nonBroadcast, hMutP.toRoot_len, hMutP.toRoot_congr, hMutP.toRoot_inj,
          fun hO => (hMutP.extOut_nsa (hLPP.hRootSym ▸ hO)).1,
          fun _ _ hOrig hEvOrig cP hcP => by
            rw [hPaInfo.expr_sym_eq, ← hPaInfo.storeAt_eq, hOrig, Option.some.injEq] at hAlB; subst allocB
            rw [hEvOrig, Except.ok.injEq] at hEvAlB; subst eAllocB; exact (hAlIff cP).mpr hcP,
          fun _ _ hPhys hEvPhys cP hcP => by
            rw [hPhysNone] at hPhys; rw [hPaInfo.expr_sym_eq, ← hPaInfo.storeAt_eq] at hAlB
            rw [hAlB, Option.getD_some] at hPhys; subst hPhys
            rw [hEvAlB, Except.ok.injEq] at hEvPhys; subst hEvPhys; exact (hAlIff cP).mpr hcP,
          fun hNO => ⟨hPaInfo.expr_sym_eq ▸ hMutP.full_foldFactor hNO, hPaInfo.expr_sym_eq ▸ hMutP.diag_valid hNO⟩⟩ }⟩

end AliasParentHelpers

/-- Look up the alias parent of `(n.sym, parentSym, tr)` in `SimInv`, covering all 4 parent classes
    (live internal buffer — grown or ungrown — external output via root clone, external input, constant). -/
theorem SimInv.lookupAliasParent {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} {parentSym : Var} {tr : AliasTransform}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (hParentLive : ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = parentSym → (live parentSym).isSome = true) :
    Nonempty (AliasParentInfo ctx env live st parentSym) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, pa, sf, sinp, o, _, hPaF, hSfF, hOuts, hSinpAt, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  have hPaInfo := findNode?_basic ctx.hf hPaF
  have hPaBufFind : ctx.spec.findBuffer? parentSym = some pa.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
  have hHasCh : ctx.al.forest.parentOf.any (fun (_, p, _) => p == parentSym) = true :=
    List.any_eq_true.mpr ⟨(n.sym, parentSym, tr), hEdge, by simp⟩
  have hNotOutBase : parentSym ∉ ctx.spec.outputs → emitBackingSymForAlias ctx.al parentSym = ctx.al.backingSymForAlias parentSym := fun hNO => by
    unfold emitBackingSymForAlias extOutAliasBaseSym?; dsimp only [AliasedPipeline.spec]
    rw [ctx.ha.spec_eq, List.idxOf?_eq_none_iff.mpr hNO]; simp [hHasCh]
  by_cases hOut : parentSym ∈ ctx.spec.outputs
  · exact lookupAliasParent_extOut hInv hPaF hHasCh hOut
  · have hBaseSelf : ctx.al.forest.sharedSym? parentSym = none → pa.needsUncropped = false → emitBackingSymForAlias ctx.al parentSym = parentSym := fun hShN hNF => by
      rw [hNotOutBase hOut]; unfold AliasedPipeline.backingSymForAlias; rw [hShN, hPaF]; dsimp only; rw [hNF]; rfl
    by_cases hIn : parentSym ∈ ctx.spec.inputs
    · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn; have hiB : i < ctx.inBufs.length := by have := ctx.inBufs_len; omega
      obtain ⟨_, hRootEq, hLvNone, _, hShNone, _, hNeedF⟩ := nonInternal_alias_props hInv hPaF (Or.inr (Or.inl hIn))
      set ib := ctx.inBufs[i]; have hIbCM := ctx.extBuf_coordMapInRange ib (List.mem_append_left _ (List.getElem_mem hiB))
      exact ⟨{
        parentNode := pa, baseBuf := ib, rootSym := parentSym, rootBacking := ib.backing, allocDims := [], rootBuf := ib,
        pToRoot := canonCoord ib.rank, pDiagOffs? := none, pElemSize := ib.elemSize, pStorage := pa.expr.storage,
        hPaF := hPaF, hLkBase := (hBaseSelf hShNone (hNeedF hOut)).symm ▸ hInv.hExtIn i parentSym ib (by rw [List.getElem?_eq_getElem hi, hgi]) (List.getElem?_eq_getElem hiB),
        hRootSym := hRootEq.symm, hBaseBacking := Or.inl rfl, hBaseCM := hIbCM, hBaseToRoot := selfRoot_baseToRoot hIbCM rfl,
        hCase := Or.inr (Or.inr (Or.inl ⟨i, ib, by rw [List.getElem?_eq_getElem hi, hgi], List.getElem?_eq_getElem hiB, hLvNone, rfl, rfl, rfl, rfl, rfl⟩)),
        hMutBase := fun hNI _ => absurd hIn hNI }⟩
    · cases hcb : pa.expr.constant with
      | some cb =>
        obtain ⟨_, hRootEq, hLvNone, _, hShNone, _, hNeedF⟩ := nonInternal_alias_props hInv hPaF (Or.inr (Or.inr (by simp [hcb])))
        have hCbRk := (ctx.ha.rootBounds_const pa.expr hPaInfo.expr_mem cb hcb).1; have hCbCM := coordMapInRange_identity cb.dims (.const cb) cb.elemSize
        exact ⟨{
          parentNode := pa, baseBuf := BufferVal.ofConst cb, rootSym := parentSym, rootBacking := .const cb, allocDims := [],
          rootBuf := BufferVal.ofConst cb, pToRoot := canonCoord pa.expr.dims.length, pDiagOffs? := none, pElemSize := cb.elemSize, pStorage := pa.expr.storage,
          hPaF := hPaF, hLkBase := (hBaseSelf hShNone (hNeedF hOut)).symm ▸ hPaInfo.expr_sym_eq ▸ hInv.hConst pa.expr hPaInfo.expr_mem cb hcb,
          hRootSym := hRootEq.symm, hBaseBacking := Or.inl rfl, hBaseCM := hCbCM, hBaseToRoot := selfRoot_baseToRoot hCbCM (by simp [BufferVal.rank, hCbRk]),
          hCase := Or.inr (Or.inr (Or.inr ⟨pa.expr, cb, hPaBufFind, hcb, hLvNone, rfl, rfl, rfl, rfl, rfl, hCbRk⟩)),
          hMutBase := fun _ hNC => by have := hNC pa.expr hPaBufFind; rw [hcb] at this; simp at this }⟩
      | none =>
        have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
        have hProdSome : (ctx.spec.findProducer? pa.expr.sym).isSome = true := by
          cases hFwd : tr.isForward with
          | false =>
            rw [hPaInfo.expr_sym_eq, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
              ⟨hSfP.orig_mem, o, by rw [hOuts]; exact List.mem_cons_self, ep.bwd_out_buf hFwd⟩]; rfl
          | true =>
            have hIdxO : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
            have hOrigS := (hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxO)).orig_eq
            obtain ⟨bIn, hfbIn, _, _, _, _, hInValid⟩ := hv.funcs_inputs_valid sf.orig hSfP.orig_mem sinp.orig (hOrigS ▸ List.getElem_mem hIdxO)
            rw [ep.fwd_sinp_buf hFwd] at hfbIn hInValid; rw [hPaBufFind, Option.some.injEq] at hfbIn; subst bIn
            rcases hInValid with h1 | hC | ⟨g, hg, og, hog, hogEq⟩
            · exact absurd h1 hIn
            · rw [hcb] at hC; simp at hC
            · rw [hPaInfo.expr_sym_eq, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, hogEq⟩]; rfl
        have hLvSome := hParentLive pa.expr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq.symm ▸ hIn, hPaInfo.expr_sym_eq.symm ▸ hOut, by simp [hcb], hProdSome⟩ hPaInfo.expr_sym_eq
        cases hLvP : live parentSym with
        | none => simp [hLvP] at hLvSome
        | some _ => exact lookupAliasParent_internal hInv hPaF (hNotOutBase hOut) hOut hIn hcb hLvP

/-- Helper: for any mutable-rooted alias edge `(n.sym, parentSym, tr)`, coordinates in `n`'s
    `rawBoundsAt r n.sym` map under `evalEdgeMap` into `pi.baseBuf` (and into `parentOrig` when
    the edge is not a forward-padded grown child). -/
theorem aliasChild_cMap_in_parentBase {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r)
    {parentSym : Var} {tr : AliasTransform}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (pi : AliasParentInfo ctx env live st parentSym)
    (hRootNI : pi.rootSym ∉ ctx.spec.inputs)
    (hRootNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true)
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals)
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild) :
    let cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
    (∀ c : Coord, MathBuf.CoordInOptBox eChild c → pi.baseBuf.ContainsCoord (cMap c)) ∧
    ∃ parOrig eParOrig,
      ctx.fp.rawBoundsAt pi.parentNode.storeAt parentSym = some parOrig ∧
      evalPureBox ctx.opEnv.exprFns env parOrig = .ok eParOrig ∧
      (¬ (tr.isForward = true ∧ tr.isPadded = true ∧ parentSym ∈ ctx.al.forest.wasGrown) →
        ∀ c : Coord, MathBuf.CoordInOptBox eChild c → MathBuf.CoordInOptBox eParOrig (cMap c)) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  rw [pi.hPaF, Option.some.injEq] at hPaF'; subst pa; have hPaInfo := findNode?_basic ctx.hf pi.hPaF
  have hParStLt := LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr (((findNode?_basic ctx.hf hChF).storeAt_eq.trans hStEq) ▸ ep.storeAt_anc)
  obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node ctx (v := parentSym)
    (by rw [(findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩]; rfl)
  have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (by rw [hrbSym, ← pi.hRootSym]; exact hRootNI))
  have hRnNC : rn.isConstant = false := by rw [hRnC]; have := hRootNC rb (pi.hRootSym ▸ hfrb); cases h1 : rb.constant <;> simp [h1] at this ⊢
  have hParBoundsOk : ∃ parOrig eParOrig pPhys ePPhys,
      ctx.fp.rawBoundsAt pi.parentNode.storeAt parentSym = some parOrig ∧ evalPureBox ctx.opEnv.exprFns env parOrig = .ok eParOrig ∧
      (match ctx.al.forest.physBoundsOf? parentSym with | some bx => bx | none => parOrig) = pPhys ∧ evalPureBox ctx.opEnv.exprFns env pPhys = .ok ePPhys := by
    rcases pi.hCase with ⟨pInfo, hLvP, hRS, _⟩ | ⟨j, ob0, hj, hob0, _, _, _⟩ | ⟨_, _, hi, _, _, hEqR, _⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, _⟩
    · obtain ⟨pb, hfpb, hIntP, _⟩ := hInv.hLiveSound parentSym pInfo hLvP
      have hpbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpb
      have hLPP := hInv.hLiveProps pb pInfo (hpbM.2 ▸ hfpb) (hpbM.2.symm ▸ hLvP)
      obtain ⟨parOrig, eParOrig, hParO, hEvParO, _, _⟩ := (hLPP.hMutable (hRS.symm ▸ hRootNI) (hRS.symm ▸ hRootNC)).allocBox_ok
      have hParO' : ctx.fp.rawBoundsAt pi.parentNode.storeAt parentSym = some parOrig := by rw [hPaInfo.storeAt_eq, ← hpbM.2]; exact hParO
      by_cases hG : parentSym ∈ ctx.al.forest.wasGrown
      · obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid parentSym hG
        have hPEqR : pb.sym = pInfo.rootSym := by rw [hLPP.hRootSym, hpbM.2, findRoot_of_parentOf?_none gv.unaliased]
        cases hLPP.hRoot with
        | internal _ _ _ hIR =>
          obtain ⟨_, pBox, ePBox, _, _, hPB, hEvPB, _, _⟩ := hIR.self_grown hPEqR (hpbM.2.symm ▸ hG)
          exact ⟨parOrig, eParOrig, pBox, ePBox, hParO', hEvParO, by rw [hpbM.2] at hPB; simp [hPB], hEvPB⟩
        | extOut _ _ hOR => exact absurd (hpbM.2.symm ▸ List.mem_of_getElem? (hpbM.2 ▸ hPEqR ▸ hOR.output_at)) hIntP.notOutput
        | extIn _ _ hInR => exact absurd (hpbM.2.symm ▸ List.mem_of_getElem? (hpbM.2 ▸ hPEqR ▸ hInR.input_at)) hIntP.notInput
        | constBuf rb' _ hCR =>
          exfalso; have hfrb' := hCR.findBuffer; rw [← hPEqR, hpbM.2, hfpb, Option.some.injEq] at hfrb'; subst rb'
          have := hIntP.notConst; rw [hCR.constant_eq] at this; simp at this
      · have hPhysN : ctx.al.forest.physBoundsOf? parentSym = none :=
          Option.eq_none_iff_forall_ne_some.mpr fun _ h0 => hG (ctx.hal.physBounds_only_grown parentSym (by simp [h0]))
        exact ⟨parOrig, eParOrig, parOrig, eParOrig, hParO', hEvParO, by simp [hPhysN], hEvParO⟩
    · obtain ⟨_, _, _, _, _, hPhysN, _⟩ := nonInternal_alias_props hInv pi.hPaF (Or.inl (List.mem_of_getElem? hj))
      obtain ⟨boxR, eBoxR, hBoxR, hEvEnv, _⟩ := extOut_rootBounds_contains hInv pi.hPaF hj hob0
      exact ⟨boxR, eBoxR, boxR, eBoxR, hBoxR, hEvEnv, by simp [hPhysN], hEvEnv⟩
    · exact absurd (hEqR ▸ List.mem_of_getElem? hi) hRootNI
    · rw [hEqR] at hfpb; have := hRootNC pb hfpb; rw [hcb] at this; simp at this
  obtain ⟨parOrig, eParOrig, pPhys, ePPhys, hParOrig, hEvParOrig, hPPhysEq, hEvPPhys⟩ := hParBoundsOk
  obtain ⟨childAtPar, eMapped, hChildAtPar, hEvMap, hSafeMap, hcMappedAll⟩ :=
    mapChildBoxToParent_edge_ok hInv hInt hbSym hStEq hEdge pi.hPaF hOffM hSlM hChildB hEvChild
  obtain ⟨parOrig', _, hPO', _, _, _, hPOSafe, _, _⟩ := ctx.hf.bounds_complete pi.parentNode.storeAt hParStLt pi.parentNode.expr hPaInfo.expr_mem
  rw [hPaInfo.expr_sym_eq, hParOrig, Option.some.injEq] at hPO'; subst parOrig'
  have hBndRel := (ep.mutRootProps rn hRnF hRnNI hRnNC).boundsProps childAtPar parOrig (hbSym ▸ hChildAtPar) hParOrig
  refine ⟨fun c hc => (pi.hMutBase hRootNI hRootNC).2.2.2.2.2.2.2.1 pPhys ePPhys ?_ hEvPPhys _
      (hBndRel.covers_phys pPhys hPPhysEq ctx.opEnv.exprFns env eMapped ePPhys hEvMap hEvPPhys _ (hcMappedAll c hc)),
    parOrig, eParOrig, hParOrig, hEvParOrig, fun hNotFPG c hc =>
      proveBoxSubset_boxEvalCovers_any hSafeMap (boxSafe_to_true hPOSafe) (hBndRel.notGrown_sub_orig hNotFPG) eMapped eParOrig hEvMap hEvParOrig _ (hcMappedAll c hc)⟩
  cases h0 : ctx.al.forest.physBoundsOf? parentSym <;> simpa [h0, hParOrig] using hPPhysEq

end Slinky.Builder
