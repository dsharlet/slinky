/-
SimInv.extendAlias and per-emit-kind alias view extension theorems.
-/

module

public import Slinky.Builder.Soundness.BufferDecl
public import Slinky.Builder.Soundness.AliasViewHelpers

namespace Slinky.Builder

@[expose] public section

/-! ### Public Utility Lemmas -/

theorem isConstZero_evalPureInt {fnEnv : PureExprEnv} {ρ : Env} {e : Expr}
    (h : isConstZero e = true) : evalPureInt fnEnv ρ e = .ok 0 := by
  cases e with
  | const k => simp only [isConstZero, beq_iff_eq] at h; subst k; simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
  | _ => simp [isConstZero] at h

theorem effectiveDimFoldAt_factor_pos {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {v : Var} {d : Nat} {fi : DimFoldInfo}
    (h : al.effectiveDimFoldAt v d = some fi) : 0 < fi.factor := by
  suffices ∀ (k : Nat) (w : Var) (d' : Nat), al.effectiveDimFoldFuel k w d' = some fi → 0 < fi.factor from this _ v d h
  intro k; induction k with
  | zero => intro _ _ hw; cases hw
  | succ k' ih =>
    intro w d' hw; unfold AliasedPipeline.effectiveDimFoldFuel at hw
    cases hP : al.forest.parentOf? w with
    | none =>
      rw [hP] at hw; have hHw := hw; unfold FoldedPipeline.dimFoldAt at hw
      cases hF : al.folded.findBufFold? w with
      | none => simp [hF] at hw
      | some bf =>
        have hKey : bf.sym = w := beq_iff_eq.mp (List.find?_some (p := fun (bf : BufferFoldInfo) => bf.sym == w) hF)
        obtain ⟨b, hb, hbEq⟩ := List.mem_map.mp (hal.folded_valid.bufFolds_map ▸ List.mem_map.mpr ⟨bf, List.mem_of_find?_eq_some hF, rfl⟩)
        obtain ⟨_, _, hDFV⟩ := hal.folded_valid.dimFoldValid hb (by rw [hbEq, hKey]; exact hHw); exact hDFV.factor_pos
    | some pr =>
      rw [hP] at hw; dsimp only at hw; split at hw
      · cases hPm : pr.2.permutation[d']? with | none => simp [hPm] at hw | some pd? => cases pd? with | none => simp [hPm] at hw | some pd => simp only [hPm] at hw; exact ih pr.1 pd hw
      · cases hw

theorem simpAddOff_inv_pure {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr} {va vSum : Int}
    (hpA : isPureExpr a = true)
    (ha : evalPureInt fnEnv ρ a = .ok va)
    (hSum : evalPureInt fnEnv ρ (simpAddOff a b) = .ok vSum) :
    ∃ vb : Int, evalPureInt fnEnv ρ b = .ok vb ∧ vSum = va + vb := by
  unfold simpAddOff at hSum; split at hSum
  · rename_i hza; rw [isConstZero_evalPureInt hza, Except.ok.injEq] at ha; subst va; exact ⟨vSum, hSum, by omega⟩
  · split at hSum
    · rename_i hzb; rw [ha, Except.ok.injEq] at hSum; subst vSum; exact ⟨0, isConstZero_evalPureInt hzb, by omega⟩
    · have haE := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hpA ha
      unfold Expr.add evalPureInt evalPureExpr evalExpr at hSum; simp only [haE, bind, Except.bind] at hSum
      split_ok hSum : evalExpr fnEnv (fun _ => false) ρ {} b => ⟨rv2, s2⟩, h2
      cases rv2 with
      | int n2 => simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hSum; exact ⟨n2, by simp [evalPureInt, evalPureExpr, h2, Except.map, bind, Except.bind], hSum.symm⟩
      | _ => simp [evalBinOp] at hSum

theorem evalPureInt_simpAddOff {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr} {va vb : Int}
    (hpB : isPureExpr b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) :
    evalPureInt fnEnv ρ (simpAddOff a b) = .ok (va + vb) := by
  unfold simpAddOff; split
  · rename_i hza; rw [isConstZero_evalPureInt hza, Except.ok.injEq] at ha; subst va; simpa using hb
  · split
    · rename_i hzb; rw [isConstZero_evalPureInt hzb, Except.ok.injEq] at hb; subst vb; simpa using ha
    · simpa [Expr.add, evalIntBinOp] using evalPureInt_binOp (op := .add) hpB ha hb

end

/-! ### Private Pure & Alias-Tree Helpers -/

private abbrev evalSliceOpt (fnEnv : PureExprEnv) (ρ : Env) : Option Expr → Except EvalError (Option Int)
  | none => .ok none | some e => (evalPureInt fnEnv ρ e).map some

private theorem all_isConstZero_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (es : List Expr), es.all isConstZero = true → es.mapM (evalPureInt fnEnv ρ) = .ok (List.replicate es.length 0)
  | [], _ => rfl
  | e :: rest, h => by simp only [List.all_cons, Bool.and_eq_true] at h; simp [List.mapM_cons, isConstZero_evalPureInt h.1, all_isConstZero_mapM rest h.2, bind, Except.bind, pure, Except.pure, List.replicate_succ]

private theorem all_isNone_slice_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (xs : List (Option Expr)), xs.all Option.isNone = true → xs.mapM (evalSliceOpt fnEnv ρ) = .ok (List.replicate xs.length none)
  | [], _ => rfl
  | none :: rest, h => by simp only [List.all_cons, Bool.and_eq_true] at h; simp [List.mapM_cons, all_isNone_slice_mapM rest h.2, bind, Except.bind, pure, Except.pure, List.replicate_succ]
  | some _ :: _, h => by simp at h

private theorem exists_containsCoord_of_isEmpty_false {b : BufferVal} (hNb : NonBroadcast b) (h : b.isEmpty = false) :
    ∃ c : Coord, b.ContainsCoord c := by
  by_contra hNo; push Not at hNo; rw [(isEmpty_iff_no_coord hNb).mpr hNo] at h; cases h

private theorem chainIsDiagonalFuel_mono {af : AliasForest} :
    ∀ {k : Nat} {v : Var}, af.chainIsDiagonalFuel k v = true → af.chainIsDiagonalFuel (k + 1) v = true
  | 0, _, h => by simp [AliasForest.chainIsDiagonalFuel] at h
  | k + 1, v, h => by
    simp only [AliasForest.chainIsDiagonalFuel] at h ⊢
    cases hP : af.parentOf? v with
    | none => rfl
    | some pr => rw [hP] at h; dsimp only at h ⊢; cases hEt : pr.2.emitKind <;> rw [hEt] at h <;> first | exact chainIsDiagonalFuel_mono h | cases h

private theorem allUnconBox_eval {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (bx : BoxExpr), bx.all isUnconstrainedInterval = true → ∃ eb, evalPureBox fnEnv ρ bx = .ok eb ∧ ∀ x, MathBuf.CoordInOptBox eb x
  | [], _ => ⟨[], by simp [evalPureBox, pure, Except.pure], fun _ _ _ _ h => by simp at h⟩
  | iv :: rest, hall => by
    simp only [List.all_cons, Bool.and_eq_true, isUnconstrainedInterval] at hall
    cases hm : iv.min with | some _ => simp [hm] at hall | none => cases hM : iv.max with | some _ => simp [hm, hM] at hall | none =>
    obtain ⟨er, her, hcr⟩ := allUnconBox_eval (fnEnv := fnEnv) (ρ := ρ) rest hall.2
    refine ⟨(none, none) :: er, by unfold evalPureBox at her ⊢; simp [List.mapM_cons, evalPureInterval, hm, hM, her, bind, Except.bind, pure, Except.pure], fun x d lo? hi? hd => ?_⟩
    cases d with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hd; rcases hd with ⟨rfl, rfl⟩; exact ⟨(fun _ h => by cases h), (fun _ h => by cases h)⟩
    | succ d' => have hT : x.tail.getD d' 0 = x.getD (d' + 1) 0 := by cases x <;> rfl
                 simpa [hT] using hcr x.tail d' lo? hi? hd

private theorem readBuf_eq_of_canonCoord_eq {h : Heap} {b : BufferVal} (hCM : CoordMapInRange b)
    {c₁ c₂ : Coord} (hEq : canonCoord b.rank c₁ = canonCoord b.rank c₂) : h.readBuf b c₁ = h.readBuf b c₂ := by
  have hD : ∀ d < b.rank, c₁.getD d 0 = c₂.getD d 0 := fun d hd => by have := congrArg (fun q => q.getD d 0) hEq; rwa [canonCoord_getD hd, canonCoord_getD hd] at this
  unfold Heap.readBuf; rw [Bool.eq_iff_iff.mpr ((containsCoord_iff _ _).trans ((ContainsCoord_congr _ hD).trans (containsCoord_iff _ _).symm)), toAllocCoord_congr hCM hD]

private theorem readBuf_eq_of_backing_const {h : Heap} {b₁ b₂ : BufferVal} {cb : ConstBuffer} {c₁ c₂ : Coord}
    (hBk₁ : b₁.backing = .const cb) (hBk₂ : b₂.backing = .const cb) (hCont : b₁.ContainsCoord c₁ ↔ b₂.ContainsCoord c₂)
    (hMap : b₁.toAllocCoord c₁ = b₂.toAllocCoord c₂) : h.readBuf b₁ c₁ = h.readBuf b₂ c₂ := by
  unfold Heap.readBuf; rw [Bool.eq_iff_iff.mpr ((containsCoord_iff _ _).trans (hCont.trans (containsCoord_iff _ _).symm)), hBk₁, hBk₂, hMap]

private theorem readBuf_ofConst_full (h : Heap) (cb : ConstBuffer) (c : Coord) :
    h.readBuf (BufferVal.ofConst cb) c = if (MathBuf.ofConst cb).containsCoord c then (MathBuf.ofConst cb).data c else none := by
  by_cases hc : (BufferVal.ofConst cb).ContainsCoord c
  · simp [(mathBuf_containsCoord_iff (MathBuf.ofConst cb) c).mpr hc, readBuf_ofConst_eq h cb hc]
  · have h1 : (BufferVal.ofConst cb).containsCoord c = false := by cases h0 : (BufferVal.ofConst cb).containsCoord c <;> simp_all [containsCoord_iff]
    have h2 : (MathBuf.ofConst cb).containsCoord c = false := by cases h0 : (MathBuf.ofConst cb).containsCoord c with | false => rfl | true => exact absurd ((mathBuf_containsCoord_iff (MathBuf.ofConst cb) c).mp h0) hc
    simp [Heap.readBuf, h1, h2]

private theorem countP_isSome_of_slice_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {es : List (Option Expr)} {vs : List (Option Int)},
      es.mapM (evalSliceOpt fnEnv ρ) = .ok vs → vs.countP Option.isSome = es.countP Option.isSome
  | [], vs, h => by simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; subst vs; rfl
  | e? :: er, vs, h => by
    simp only [List.mapM_cons, bind, Except.bind] at h
    cases hE : evalSliceOpt fnEnv ρ e? with
    | error _ => simp [hE] at h
    | ok v =>
      rw [hE] at h; dsimp only at h
      split_ok h : er.mapM (evalSliceOpt fnEnv ρ) => vr, hR
      simp only [pure, Except.pure, Except.ok.injEq] at h; subst vs
      have hS : v.isSome = e?.isSome := by
        cases e? with
        | none => simp [evalSliceOpt] at hE; subst hE; rfl
        | some e => cases h0 : evalPureInt fnEnv ρ e <;> simp [evalSliceOpt, h0, Except.map] at hE; subst hE; rfl
      simp only [List.countP_cons, hS, countP_isSome_of_slice_mapM hR]

section AliasHelpers

variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState} {parentSym : Var}

private abbrev ViewMutProp (ctx : SimCtx) (r : LoopRef) (env : Env) (n : BufferNode)
    (rootSym : Var) (viewBuf : BufferVal) (diagOffs? : Option (List Int)) : Prop :=
  viewBuf.rank = n.expr.dims.length ∧ NonBroadcast viewBuf ∧
  (∃ allocBox eAllocBox, ctx.fp.rawBoundsAt r n.sym = some allocBox ∧ evalPureBox ctx.opEnv.exprFns env allocBox = .ok eAllocBox ∧
    (∀ c : Coord, viewBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eAllocBox c) ∧ DimBoundedByBox viewBuf eAllocBox) ∧
  (rootSym ∉ ctx.spec.outputs → ∀ d dv, viewBuf.dims[d]? = some dv → dv.foldFactor = ((ctx.al.effectiveDimFoldAt n.sym d).map (·.factor)).getD DimVal.unfolded) ∧
  (rootSym ∈ ctx.spec.outputs → NonSelfAliased viewBuf) ∧
  (rootSym ∉ ctx.spec.outputs → ctx.al.forest.chainIsDiagonal n.sym = true →
    ∃ offs, diagOffs? = some offs ∧ (viewBuf.isEmpty = false → DiagonalCoordMap viewBuf offs) ∧
      (∀ (d : Nat) (dv : DimVal), viewBuf.dims[d]? = some dv → dv.stride = 1))

private theorem ext_in_ne_out {v : Var} (hIn : v ∈ ctx.spec.inputs) (hOut : v ∈ ctx.spec.outputs) : False :=
  (List.nodup_append.mp ctx.ha.resolved_valid.ext_nodup).2.2 _ (List.mem_append_right _ hIn) _ hOut rfl

private theorem ext_not_const {v : Var} {rb : BufferExpr} (hExt : v ∈ ctx.spec.inputs ∨ v ∈ ctx.spec.outputs)
    (hfb : ctx.spec.findBuffer? v = some rb) (hC : rb.constant.isSome = true) : False := by
  have hnc : rb.constant.isNone = true := hExt.elim
    (fun h => let ⟨_, hfb', hnc, _⟩ := ctx.ha.resolved_valid.inputs_valid v h; by rw [hfb, Option.some.injEq] at hfb'; exact hfb' ▸ hnc)
    (fun h => let ⟨_, hfb', hnc, _⟩ := ctx.ha.resolved_valid.outputs_valid v h; by rw [hfb, Option.some.injEq] at hfb'; exact hfb' ▸ hnc)
  cases h0 : rb.constant <;> simp [h0] at hC hnc

private theorem SimInv.clearDone_nonLive (hInv : SimInv ctx r env live done st)
    {v0 : Var} (hNotOut : v0 ∉ ctx.spec.outputs) (hLiveNone : live v0 = none) :
    SimInv ctx r env live (fun v c => if v = v0 then False else done v c) st :=
  { hInv with
    hExtOut := fun j v ob0 hj hob0 => let ⟨curOb, hEO⟩ := hInv.hExtOut j v ob0 hj hob0
      ⟨curOb, { hEO with done_ok := fun mb hmb c hc hd => hEO.done_ok mb hmb c hc (by simpa [show v ≠ v0 from fun h => hNotOut (h ▸ List.mem_of_getElem? hj)] using hd) }⟩
    hLiveProps := fun b info hfb hLv => let hLP := hInv.hLiveProps b info hfb hLv
      { hLP with hValDone := fun mb hmb => let hVD := hLP.hValDone mb hmb
          { hVD with done_cell := fun c hc hd => hVD.done_cell c hc (by simpa [show b.sym ≠ v0 from fun h => by rw [h, hLiveNone] at hLv; cases hLv] using hd) } } }

private theorem LiveRootValid.toInternal {b : BufferExpr} {info : LiveBufInfo} (hRoot : LiveRootValid ctx live env st b info)
    (hNI : info.rootSym ∉ ctx.spec.inputs) (hNO : info.rootSym ∉ ctx.spec.outputs)
    (hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) :
    ∃ rb rInfo id, LiveRootInternal ctx live env st b info rb rInfo id := by
  cases hRoot with
  | internal rb rInfo id hIR => exact ⟨rb, rInfo, id, hIR⟩
  | extOut _ _ hOR => exact absurd (List.mem_of_getElem? hOR.output_at) hNO
  | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNI
  | constBuf rb _ hCR => have := hNC rb hCR.findBuffer; rw [hCR.constant_eq] at this; simp at this

private theorem findNode_extRo (ctx : SimCtx) {v : Var}
    (hExt : v ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? v = some rb ∧ rb.constant.isSome = true) :
    ∃ rn, ctx.ap.findNode? v = some rn ∧ (rn.isInput = true ∨ rn.isConstant = true) ∧ (v ∈ ctx.spec.inputs → rn.isInput = true) ∧
      (∀ rb cb, ctx.spec.findBuffer? v = some rb → rb.constant = some cb → rn.expr = rb ∧ rn.isConstant = true) := by
  have hv := ctx.ha.resolved_valid
  rcases hExt with hIn | ⟨rb, hfrb, hC⟩
  · obtain ⟨rb, hfrb, _⟩ := hv.inputs_valid _ hIn; have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
    obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1; have hInT : rn.isInput = true := hRnV.isInput_eq.trans (decide_eq_true_eq.mpr (hrbM.2.symm ▸ hIn))
    exact ⟨rn, hrbM.2 ▸ hRnF, Or.inl hInT, fun _ => hInT, fun _ _ hfrb' hcb => False.elim (ext_not_const (Or.inl hIn) hfrb' (by simp [hcb]))⟩
  · have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb; obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
    have hCT : rn.isConstant = true := hRnV.isConstant_eq.trans hC
    exact ⟨rn, hrbM.2 ▸ hRnF, Or.inr hCT, fun hIn => False.elim (ext_not_const (Or.inl hIn) hfrb hC),
      fun rb' _ hfrb' _ => by rw [hfrb, Option.some.injEq] at hfrb'; subst rb'; exact ⟨hRnV.expr_eq, hCT⟩⟩

private theorem aliasEdge_unpack {n : BufferNode} (hn : n ∈ ctx.ap.nodes) {tr : AliasTransform}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf) (pi : AliasParentInfo ctx env live st parentSym) :
    n.expr ∈ ctx.spec.buffers ∧ ctx.ap.findNode? n.sym = some n ∧
    ∃ sf sinp o, ctx.ap.findSanFunc? tr.copyFunc = some sf ∧ sf.orig.outputs = [o] ∧ sf.inputs[tr.inputIdx]? = some sinp ∧
      AliasEdgeProps ctx.spec ctx.fp ctx.al.forest n.sym parentSym tr n pi.parentNode sf sinp o := by
  obtain ⟨hbMem, _, hfn⟩ := mem_nodes_spec_buf ctx.ha hn
  obtain ⟨ch, pa, sf, sinp, o, hChF, hPaF', hSfF, hOuts, hSinpAt, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  rw [hfn, Option.some.injEq] at hChF; subst ch; rw [pi.hPaF, Option.some.injEq] at hPaF'; subst pa; exact ⟨hbMem, hfn, sf, sinp, o, hSfF, hOuts, hSinpAt, ep⟩

private theorem aliasParent_liveValid (hInv : SimInv ctx r env live done st)
    (pi : AliasParentInfo ctx env live st parentSym) {pInfo : LiveBufInfo} (hLvP : live parentSym = some pInfo) :
    IsInternalBuf ctx.spec pi.parentNode.expr ∧ LiveBufValid ctx r env live done st pi.parentNode.expr pInfo ∧
    ctx.spec.findBuffer? parentSym = some pi.parentNode.expr := by
  have hPaInfo := findNode?_basic ctx.hf pi.hPaF
  have hPaF : ctx.spec.findBuffer? parentSym = some pi.parentNode.expr := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
  obtain ⟨pb, hfpb, hIntP, _⟩ := hInv.hLiveSound parentSym pInfo hLvP; rw [hPaF, Option.some.injEq] at hfpb; subst pb
  exact ⟨hIntP, hInv.hLiveProps _ pInfo (by rw [hPaInfo.expr_sym_eq]; exact hPaF) (by rw [hPaInfo.expr_sym_eq]; exact hLvP), hPaF⟩

private theorem aliasParent_sharedNone_of_extRo (pi : AliasParentInfo ctx env live st parentSym)
    (hIntP : IsInternalBuf ctx.spec pi.parentNode.expr) (hfpb : ctx.spec.findBuffer? parentSym = some pi.parentNode.expr)
    (hExt : pi.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? pi.rootSym = some rb ∧ rb.constant.isSome = true) :
    ctx.al.forest.sharedSym? parentSym = none := by
  cases h0 : ctx.al.forest.sharedSym? parentSym with
  | none => rfl
  | some _ =>
    exfalso; obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid parentSym ((ctx.hal.sharedSyms_complete parentSym).mpr (by simp [h0]))
    have hPR : parentSym = pi.rootSym := (findRoot_of_parentOf?_none gv.unaliased).symm.trans pi.hRootSym.symm
    rcases hExt with hIn | ⟨rb, hfrb, hC⟩
    · exact hIntP.notInput (by rw [(findNode?_basic ctx.hf pi.hPaF).expr_sym_eq, hPR]; exact hIn)
    · rw [← hPR, hfpb, Option.some.injEq] at hfrb; subst rb; have hnc := hIntP.notConst; cases h1 : pi.parentNode.expr.constant <;> simp [h1] at hC hnc

private theorem aliasParent_extIn_props (hInv : SimInv ctx r env live done st)
    (pi : AliasParentInfo ctx env live st parentSym) {i : Nat} {ib : BufferVal}
    (hi : ctx.spec.inputs[i]? = some pi.rootSym) (hib : ctx.inBufs[i]? = some ib) :
    pi.baseBuf = ib ∧ (∀ c, pi.pToRoot c = canonCoord ib.rank c) ∧ pi.baseBuf.rank = pi.parentNode.expr.dims.length := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf pi.hPaF; have hIn : pi.rootSym ∈ ctx.spec.inputs := List.mem_of_getElem? hi
  rcases pi.hCase with ⟨pInfo, hLvP, hRS, _, _, _, hToR, _, _, _, hNoShB, _⟩ |
    ⟨j, _, hj, _, _, hEqR, _⟩ | ⟨i', ib', hi', hib', _, hEqR, _, _, hBaseEq, hPToR⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, _⟩
  · obtain ⟨hIntP, hLPP, hfpb⟩ := aliasParent_liveValid hInv pi hLvP
    have hInR : LiveRootExtIn ctx pi.parentNode.expr pInfo i ib := by
      cases hLPP.hRoot with
      | internal _ _ _ hIR => obtain ⟨rb0, hfrb0, _⟩ := hv.inputs_valid _ hIn; have hEq := hIR.findBuffer; rw [hRS, hfrb0, Option.some.injEq] at hEq; subst rb0; exact absurd ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb0 |>.2.symm ▸ hIn) hIR.isInternal.notInput
      | extOut _ _ hOR => exact False.elim (ext_in_ne_out hIn (hRS ▸ List.mem_of_getElem? hOR.output_at))
      | extIn i' ib' hInR => have hii' := nodup_getElem?_inj (List.nodup_append.mp (List.nodup_append.mp hv.ext_nodup).1).2.1 (hRS ▸ hInR.input_at) hi; subst i'; have hib' := hInR.inBuf_at; rw [hib, Option.some.injEq] at hib'; subst ib'; exact hInR
      | constBuf _ _ hCR => exact False.elim (ext_not_const (Or.inl hIn) (hRS ▸ hCR.findBuffer) (by simp [hCR.constant_eq]))
    rw [hNoShB (aliasParent_sharedNone_of_extRo pi hIntP hfpb (Or.inl hIn))]; exact ⟨hInR.fullBuf_eq, fun c => hToR ▸ hInR.toRoot_eq c, hInR.full_rank⟩
  · exact False.elim (ext_in_ne_out hIn (hEqR ▸ List.mem_of_getElem? hj))
  · have hii' := nodup_getElem?_inj (List.nodup_append.mp (List.nodup_append.mp hv.ext_nodup).1).2.1 (hEqR ▸ hi') hi
    subst i'; have hibEq : ib' = ib := Option.some.inj (hib'.symm.trans hib); rw [hibEq] at hBaseEq hPToR
    exact ⟨hBaseEq, fun c => by rw [hPToR], hBaseEq.symm ▸ ctx.hInRank i parentSym _ ib hi' ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩) hib⟩
  · exact False.elim (ext_not_const (Or.inl hIn) (hEqR ▸ hfpb) (by simp [hcb]))

private theorem aliasParent_const_props (hInv : SimInv ctx r env live done st)
    (pi : AliasParentInfo ctx env live st parentSym) {rb : BufferExpr} {cb : ConstBuffer}
    (hfrb : ctx.spec.findBuffer? pi.rootSym = some rb) (hcb : rb.constant = some cb) :
    pi.baseBuf.backing = .const cb ∧ (∀ c, (pi.pToRoot c).length = rb.dims.length) ∧
    (∀ c, pi.baseBuf.ContainsCoord c ↔ (BufferVal.ofConst cb).ContainsCoord (pi.pToRoot c)) ∧
    (∀ c, pi.baseBuf.toAllocCoord c = (BufferVal.ofConst cb).toAllocCoord (pi.pToRoot c)) ∧
    pi.baseBuf.rank = pi.parentNode.expr.dims.length ∧ (NonBroadcast (BufferVal.ofConst cb) → NonBroadcast pi.baseBuf) := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf pi.hPaF
  rcases pi.hCase with ⟨pInfo, hLvP, hRS, _, _, _, hToR, _, _, _, hNoShB, _⟩ |
    ⟨j, _, hj, _, _, hEqR, _⟩ | ⟨i, _, hi, _, _, hEqR, _⟩ | ⟨pb, cb', hfpb, hcb', _, hEqR, _, _, hBaseEq, hPToR, hCbRk⟩
  · obtain ⟨hIntP, hLPP, hfpb⟩ := aliasParent_liveValid hInv pi hLvP
    have hCR : LiveRootConst ctx pi.parentNode.expr pInfo rb cb := by
      cases hLPP.hRoot with
      | internal rb' _ _ hIR => have hEq := hIR.findBuffer; rw [hRS, hfrb, Option.some.injEq] at hEq; subst rb'; have hnc := hIR.isInternal.notConst; rw [hcb] at hnc; simp at hnc
      | extOut _ _ hOR => exact False.elim (ext_not_const (Or.inr (hRS ▸ List.mem_of_getElem? hOR.output_at)) hfrb (by simp [hcb]))
      | extIn _ _ hInR => exact False.elim (ext_not_const (Or.inl (hRS ▸ List.mem_of_getElem? hInR.input_at)) hfrb (by simp [hcb]))
      | constBuf rb' cb' hCR => have hEq := hCR.findBuffer; rw [hRS, hfrb, Option.some.injEq] at hEq; subst rb'; have hcb' := hCR.constant_eq; rw [hcb, Option.some.injEq] at hcb'; subst cb'; exact hCR
    rw [hNoShB (aliasParent_sharedNone_of_extRo pi hIntP hfpb (Or.inr ⟨rb, hfrb, by simp [hcb]⟩))]
    exact ⟨hCR.fullBuf_backing, fun c => hToR ▸ hCR.toRoot_len c, fun c => hToR ▸ hCR.full_contains_iff c, fun c => hToR ▸ hCR.full_toAllocCoord c, hCR.full_rank, hCR.full_nonBroadcast⟩
  · exact False.elim (ext_not_const (Or.inr (hEqR ▸ List.mem_of_getElem? hj)) hfrb (by simp [hcb]))
  · exact False.elim (ext_not_const (Or.inl (hEqR ▸ List.mem_of_getElem? hi)) hfrb (by simp [hcb]))
  · rw [hEqR, hfrb, Option.some.injEq] at hfpb; subst pb; rw [hcb, Option.some.injEq] at hcb'; subst cb'
    have hfrbP : ctx.spec.findBuffer? parentSym = some rb := hEqR ▸ hfrb
    have hrbEq : rb = pi.parentNode.expr := Option.some.inj (hfrbP.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩))
    subst rb; rw [hBaseEq]
    exact ⟨rfl, fun c => by rw [hPToR, canonCoord_length],
      fun c => by rw [hPToR]; exact (ContainsCoord_congr _ (fun d hd => canonCoord_getD (hCbRk.symm ▸ hd) c)).symm,
      fun c => by rw [hPToR]; exact (toAllocCoord_congr (coordMapInRange_identity cb.dims (.const cb) cb.elemSize) (fun d hd => canonCoord_getD (hCbRk.symm ▸ hd) c)).symm, hCbRk.symm, id⟩

private theorem aliasParent_mutRoot_node (hInv : SimInv ctx r env live done st)
    (pi : AliasParentInfo ctx env live st parentSym) (hNI : pi.rootSym ∉ ctx.spec.inputs)
    (hNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true) :
    ∃ rn, ctx.ap.findNode? (ctx.al.forest.findRoot parentSym) = some rn ∧ rn.isInput = false ∧ rn.isConstant = false := by
  have hv := ctx.ha.resolved_valid
  have mkNode : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb →
      ∃ rn, ctx.ap.findNode? (ctx.al.forest.findRoot parentSym) = some rn ∧ rn.isInput = false ∧ rn.isConstant = false := fun rb hfrb => by
    have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb; obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
    refine ⟨rn, by rw [← pi.hRootSym, ← hrbM.2]; exact hRnF, hRnV.isInput_eq.trans (decide_eq_false (hrbM.2.symm ▸ hNI)), ?_⟩
    rw [hRnV.isConstant_eq]; have hnc := hNC rb hfrb; cases h1 : rb.constant <;> simp [h1] at hnc ⊢
  rcases pi.hCase with ⟨pInfo, hLvP, hRS, _⟩ | ⟨j, _, hj, _, _, hEqR, _⟩ | ⟨i, _, hi, _, _, hEqR, _⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, _⟩
  · cases (aliasParent_liveValid hInv pi hLvP).2.1.hRoot with
    | internal rb _ _ hIR => exact mkNode rb (hRS ▸ hIR.findBuffer)
    | extOut _ _ hOR => obtain ⟨rb, hfrb, _⟩ := hv.outputs_valid _ (List.mem_of_getElem? hOR.output_at); exact mkNode rb (hRS ▸ hfrb)
    | extIn _ _ hInR => exact absurd (hRS ▸ List.mem_of_getElem? hInR.input_at) hNI
    | constBuf rb _ hCR => have := hNC rb (hRS ▸ hCR.findBuffer); rw [hCR.constant_eq] at this; simp at this
  · obtain ⟨rb, hfrb, _⟩ := hv.outputs_valid _ (List.mem_of_getElem? hj); exact mkNode rb (hEqR ▸ hfrb)
  · exact absurd (hEqR ▸ List.mem_of_getElem? hi) hNI
  · have := hNC pb (hEqR ▸ hfpb); rw [hcb] at this; simp at this

private theorem mb_containsCoord_of_rawBounds (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} (hb : b ∈ ctx.spec.buffers) (hNI : b.sym ∉ ctx.spec.inputs)
    (hNC : b.constant.isNone = true) (hProd : (ctx.spec.findProducer? b.sym).isSome = true)
    {mb : MathBuf} (hmb : ctx.valMap b.sym = some mb) {stScope : LoopRef} (hAnc : ctx.spec.loops.Ancestor stScope r)
    {box : BoxExpr} {eBox : List (Option Int × Option Int)} (hBox : ctx.fp.rawBoundsAt stScope b.sym = some box)
    (hEv : evalPureBox ctx.opEnv.exprFns env box = .ok eBox) {x : Coord} (hx : MathBuf.CoordInOptBox eBox x) : mb.ContainsCoord x := by
  have hv := ctx.ha.resolved_valid; have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr hAnc
  obtain ⟨mb', hmb', hDom⟩ := ctx.hProdDom_at b hb hNI hNC hProd; rw [hmb, Option.some.injEq] at hmb'; subst mb'
  rcases hDom with hAll | ⟨box0, eBox0, hB0, hEvB0, hOn0⟩
  · exact hAll x
  · obtain ⟨box0', eBox0', hRaw0, hEv0, hSub0⟩ := rawBounds_to_anc_any ctx.hf hb hNI hStLt (LoopNest.root_ancestor hv.tree_wf hStLt) (ancLoopEnvOk_of_anc hAnc hInv.hAncLV) hBox hEv
    have hRawEq : box0' = box0 := Option.some.inj (hRaw0.symm.trans hB0); subst box0'
    obtain ⟨box0'', hB0'', _, hSafe0, _⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hb
    rw [hB0, Option.some.injEq] at hB0''; subst box0''
    have hEvEq := Except.ok.inj (hEv0.symm.trans ((evalPureBox_agreeOn_scope hSafe0 hInv.hAg0).trans hEvB0)); subst eBox0'; exact hOn0 x (hSub0 x hx)

section AliasEdgePropsHelpers

variable {c p : Var} {tr : AliasTransform} {ch pa : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}

private theorem aliasEdge_slice_allNone (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest c p tr ch pa sf sinp o) (hNotSlice : ∀ sl, tr.emitKind ≠ .sliceView sl) :
    tr.outputSlice.mapM (evalSliceOpt ctx.opEnv.exprFns ctx.sanEnv) = .ok (List.replicate tr.outputSlice.length none) := by
  apply all_isNone_slice_mapM; cases hFwd : tr.isForward with
  | true => rw [ctx.hal.forward_outputSlice_nil c p tr hEdge hFwd]; rfl
  | false => rw [ep.bwd_outputSlice_eq hFwd]; exact ep.bwd_noSlice_unless_sliceView hFwd hNotSlice

private theorem aliasEdge_rootMut_of_noExt (pi : AliasParentInfo ctx env live st p)
    (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest c p tr ch pa sf sinp o)
    (hNotCT : (∀ nc, tr.emitKind ≠ .cropOnly nc) ∧ (∀ perm nc, tr.emitKind ≠ .transposeView perm nc)) :
    pi.rootSym ∉ ctx.spec.inputs ∧ ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true := by
  have hContrad : (pi.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? pi.rootSym = some rb ∧ rb.constant.isSome = true) → False := fun hExt => by
    obtain ⟨rn, hRnF, hOr, _⟩ := findNode_extRo ctx hExt; have hE := (ep.extRootProps rn (pi.hRootSym ▸ hRnF) hOr).emitKind_valid
    cases hK : tr.emitKind with
    | cropOnly nc => exact hNotCT.1 nc hK | transposeView perm nc => exact hNotCT.2 perm nc hK
    | sliceView _ | shiftedMakeBuffer _ _ => rw [hK] at hE; exact hE
  exact ⟨fun hIn => hContrad (Or.inl hIn), fun rb hfrb => by cases h0 : rb.constant with | none => rfl | some _ => exact False.elim (hContrad (Or.inr ⟨rb, hfrb, by simp [h0]⟩))⟩

private theorem aliasEdge_rootUnfolded_of_notShifted (hInv : SimInv ctx r env live done st)
    (pi : AliasParentInfo ctx env live st p) (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest c p tr ch pa sf sinp o)
    (hNI : pi.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true)
    (hNotSh : ∀ offs inh, tr.emitKind ≠ .shiftedMakeBuffer offs inh) : hasAnyFold ctx.fp pi.rootSym = false := by
  cases hF : hasAnyFold ctx.fp pi.rootSym with
  | false => rfl
  | true =>
    obtain ⟨rn, hRnF, hRnNI, hRnNC⟩ := aliasParent_mutRoot_node hInv pi hNI hNC
    obtain ⟨offs, inh, hSh⟩ := (ep.mutRootProps rn hRnF hRnNI hRnNC).rootFold_shifted (pi.hRootSym ▸ hF); exact absurd hSh (hNotSh offs inh)

private theorem aliasEdge_mutRoot_noCrop_unfolded (hInv : SimInv ctx r env live done st) {nc : Bool}
    (pi : AliasParentInfo ctx env live st p) (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest c p tr ch pa sf sinp o)
    (hEk : tr.emitKind = .cropOnly nc ∨ ∃ perm, tr.emitKind = .transposeView perm nc)
    (hNI : pi.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true) :
    nc = false ∧ hasAnyFold ctx.fp pi.rootSym = false := by
  obtain ⟨rn, hRnF, hRnNI, hRnNC⟩ := aliasParent_mutRoot_node hInv pi hNI hNC
  exact ⟨by have h := (ep.mutRootProps rn hRnF hRnNI hRnNC).noCrop_false; rcases hEk with hK | ⟨_, hK⟩ <;> simpa [hK] using h,
    aliasEdge_rootUnfolded_of_notShifted hInv pi ep hNI hNC fun _ _ h => by rcases hEk with hK | ⟨_, hK⟩ <;> (rw [hK] at h; cases h)⟩

private theorem aliasEdge_not_diag (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf)
    (hEk : (∃ sl, tr.emitKind = .sliceView sl) ∨ (∃ perm nc, tr.emitKind = .transposeView perm nc))
    (hDiag : ctx.al.forest.chainIsDiagonal c = true) : False := by
  unfold AliasForest.chainIsDiagonal at hDiag
  rcases hEk with ⟨_, hK⟩ | ⟨_, _, hK⟩ <;> simp [AliasForest.chainIsDiagonalFuel, (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, hK] at hDiag

end AliasEdgePropsHelpers

private theorem cropBuffer_childBox_props (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hbMem : n.expr ∈ ctx.spec.buffers) (hbSym : n.expr.sym = n.sym)
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox) (hEvChild : evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild)
    {buf : BufferVal} (hNb : NonBroadcast buf) (hRk : buf.rank = n.expr.dims.length) :
    (∀ c : Coord, (buf.cropBuffer eChild).ContainsCoord c ↔ buf.ContainsCoord c ∧ MathBuf.CoordInOptBox eChild c) ∧
    (∀ c : Coord, (buf.cropBuffer eChild).ContainsCoord c → (buf.cropBuffer eChild).backing = buf.backing) ∧
    DimBoundedByBox (buf.cropBuffer eChild) eChild := by
  obtain ⟨childBox', _, hCB', _, hCBLen, _⟩ := ctx.hf.bounds_complete r hInv.hr n.expr hbMem
  rw [hbSym, hChildB, Option.some.injEq] at hCB'; subst childBox'
  have hELen : eChild.length ≤ buf.rank := by rw [(evalPureBox_getElem?_ok hEvChild).1, hCBLen, hRk]
  obtain ⟨hCont, hBk⟩ := cropBuffer_containsCoord_and_backing hELen fun d _ _ hd _ => by
    have hdLt : d < buf.dims.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hd).1 hELen
    simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt] using hNb _ (List.getElem_mem hdLt)
  exact ⟨hCont, hBk, fun d dv lo? hi? hdv hoi => (cropBuffer_dim_props buf eChild d).2.2.2 lo? hi? dv hoi hdv⟩

end AliasHelpers

/-! ### Private Helpers for `SimInv.extendAlias` -/

section ExtendAliasCore

variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
  {n : BufferNode} {parentSym : Var} {tr : AliasTransform} {offVals : List Int} {sliceVals : List (Option Int)}
  {viewBuf : BufferVal} {diagOffs? : Option (List Int)} {elemSize : Int} {pi : AliasParentInfo ctx env live st parentSym}

private abbrev mkAliasInfo (pi : AliasParentInfo ctx env live st parentSym)
    (tr : AliasTransform) (offVals : List Int) (sliceVals : List (Option Int))
    (viewBuf : BufferVal) (diagOffs? : Option (List Int)) (elemSize : Int) : LiveBufInfo :=
  { rootSym := pi.rootSym, rootBacking := pi.rootBacking, allocDims := pi.allocDims, elemSize := elemSize,
    storage := pi.pStorage, rootBuf := pi.rootBuf, sharedBuf := viewBuf, fullBuf := viewBuf, curBuf := viewBuf,
    toRoot := fun c => pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c), diagOffs? := diagOffs? }

variable (hInv : SimInv ctx r env live done st)
  (hn : n ∈ ctx.ap.nodes) (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
  (hStEq : ctx.ap.resolved.storeAt n.sym = r) (hLiveNone : live n.sym = none)
  (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
  (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
  (hSlM : tr.outputSlice.mapM (evalSliceOpt ctx.opEnv.exprFns ctx.sanEnv) = .ok sliceVals)
  (hViewToBase : ∀ c : Coord, viewBuf.ContainsCoord c →
    let cP := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c
    viewBuf.backing = pi.baseBuf.backing ∧ pi.baseBuf.ContainsCoord cP ∧ viewBuf.toAllocCoord c = pi.baseBuf.toAllocCoord cP)
  (hViewMut : pi.rootSym ∉ ctx.spec.inputs → (∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true) →
    ViewMutProp ctx r env n pi.rootSym viewBuf diagOffs?)
  (hViewExtIn : ∀ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some pi.rootSym → ctx.inBufs[i]? = some ib →
    viewBuf = ib ∧ (∀ c, pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c) = canonCoord ib.rank c) ∧ viewBuf.rank = n.expr.dims.length)
  (hViewConst : ∀ rb cb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant = some cb →
    viewBuf.backing = .const cb ∧ (∀ c, (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c)).length = rb.dims.length) ∧
    (∀ c, viewBuf.ContainsCoord c ↔ (BufferVal.ofConst cb).ContainsCoord (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c))) ∧
    (∀ c, viewBuf.toAllocCoord c = (BufferVal.ofConst cb).toAllocCoord (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c))) ∧
    viewBuf.rank = n.expr.dims.length ∧ (NonBroadcast (BufferVal.ofConst cb) → NonBroadcast viewBuf))
  (hEmptyIfFwdPad : tr.isForward = true → tr.isPadded = true → ∀ c : Coord, st.heap.readBuf viewBuf c = none)

include hInv hInt hbSym hStEq hEdge hOffM hSlM in
private theorem croppedView_mut_bundle {childBox : BoxExpr} {eChild : List (Option Int × Option Int)} {preBuf : BufferVal}
    (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox) (hEvChild : evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild)
    (hNI : pi.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true)
    (hRootUnf : hasAnyFold ctx.fp pi.rootSym = false) (hPreRk : preBuf.rank = n.expr.dims.length) (hPreNb : NonBroadcast preBuf)
    (hPreCont : ∀ c, pi.baseBuf.ContainsCoord (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c) → preBuf.ContainsCoord c)
    (hPreDimsMem : ∀ dv ∈ preBuf.dims, dv ∈ pi.baseBuf.dims) (hPreNsa : pi.rootSym ∈ ctx.spec.outputs → NonSelfAliased preBuf)
    (hDiag : pi.rootSym ∉ ctx.spec.outputs → ctx.al.forest.chainIsDiagonal n.sym = true →
      ∃ offs, diagOffs? = some offs ∧ ((preBuf.cropBuffer eChild).isEmpty = false → DiagonalCoordMap (preBuf.cropBuffer eChild) offs) ∧
        (∀ (d : Nat) (dv : DimVal), (preBuf.cropBuffer eChild).dims[d]? = some dv → dv.stride = 1)) :
    ViewMutProp ctx r env n pi.rootSym (preBuf.cropBuffer eChild) diagOffs? := by
  have hBM := pi.hMutBase hNI hNC
  obtain ⟨hCBCont, _, hDimBnd⟩ := cropBuffer_childBox_props hInv hInt.mem hbSym hChildB hEvChild hPreNb hPreRk
  obtain ⟨hInBaseAll, _⟩ := aliasChild_cMap_in_parentBase hInv hInt hbSym hStEq hEdge pi hNI hNC hOffM hSlM hChildB hEvChild
  refine ⟨(cropBuffer_rank ..).trans hPreRk, cropBuffer_nonBroadcast hPreNb eChild,
    ⟨childBox, eChild, hChildB, hEvChild, fun c => by rw [hCBCont c]; exact ⟨fun p => p.2, fun hc => ⟨hPreCont c (hInBaseAll c hc), hc⟩⟩, hDimBnd⟩,
    fun hNO d dv hdv => ?_, fun hO => cropBuffer_nonSelfAliased (hPreNsa hO) eChild, hDiag⟩
  have hdLt : d < preBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; have : (preBuf.cropBuffer eChild).dims.length = preBuf.dims.length := cropBuffer_rank ..; omega
  have hF := (cropBuffer_dim_props preBuf eChild d).2.1
  rw [hdv, List.getElem?_eq_getElem hdLt, Option.map_some, Option.map_some, Option.some.injEq] at hF
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (hPreDimsMem _ (List.getElem_mem hdLt))
  rw [hF, ← hgk, (hBM.2.2.2.2.2.2.2.2 hNO).1 k pi.baseBuf.dims[k] (List.getElem?_eq_getElem hk),
    ctx.al.effectiveDimFoldAt_none_of_unfolded ctx.hal d ((ctx.hal.acyclic n.sym parentSym tr hEdge).2 ▸ pi.hRootSym ▸ hRootUnf),
    ctx.al.effectiveDimFoldAt_none_of_unfolded ctx.hal k (pi.hRootSym ▸ hRootUnf)]

include hInv hbSym hViewExtIn hViewConst in
private theorem extendAlias_hRoot {env1 : Env} (hNeRoot : n.sym ≠ pi.rootSym) :
    let info := mkAliasInfo pi tr offVals sliceVals viewBuf diagOffs? elemSize
    LiveRootValid ctx (fun v => if v == n.sym then some info else live v) env1 st n.expr info := by
  dsimp only [mkAliasInfo]
  let info := mkAliasInfo pi tr offVals sliceVals viewBuf diagOffs? elemSize
  let live1 : LiveMap := fun v => if v == n.sym then some info else live v
  have mkExtIn : ∀ i ib, ctx.spec.inputs[i]? = some pi.rootSym → ctx.inBufs[i]? = some ib → pi.rootBacking = ib.backing → pi.rootBuf = ib → LiveRootValid ctx live1 env1 st n.expr info :=
    fun i ib hi hib hRB hRBuf => let ⟨hEqIb, hTR, hRk⟩ := hViewExtIn i ib hi hib; .extIn i ib ⟨hi, hib, hRB, hRBuf, hEqIb, hEqIb, hTR, hRk⟩
  have mkConst : ∀ rb cb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant = some cb → cb.dims.length ≤ rb.dims.length → pi.rootBacking = .const cb → pi.rootBuf = BufferVal.ofConst cb → LiveRootValid ctx live1 env1 st n.expr info :=
    fun rb cb hfrb hcb hLe hRB hRBuf => let ⟨hBk, hLen, hCont, hMap, hRk, hNbC⟩ := hViewConst rb cb hfrb hcb; .constBuf rb cb ⟨hfrb, hcb, hLe, hRB, hRBuf, rfl, hBk, hLen, hCont, hMap, hRk, hNbC⟩
  rcases pi.hCase with ⟨pInfo, hLvP, hRS, hRB, hAD, hRBuf, _, _, _, _, _, _⟩ |
    ⟨j, ob0, hj, hob0, _, hEqR, hRB, hRBuf, _, _, hAD⟩ | ⟨i, ib, hi, hib, _, hEqR, hRB, hRBuf, _, _⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, hRB, hRBuf, _, _, hCbRk⟩
  · cases (aliasParent_liveValid hInv pi hLvP).2.1.hRoot with
    | internal rb rInfo id0 hIR =>
      have hNeB : n.expr.sym ≠ pi.rootSym := fun hEq => hNeRoot (hbSym.symm.trans hEq)
      exact .internal rb rInfo id0 { hIR with
        findBuffer := hRS ▸ hIR.findBuffer, rootBacking_eq := hRB ▸ hIR.rootBacking_eq, allocDims_eq := hAD ▸ hIR.allocDims_eq,
        rootBuf_eq := hRBuf ▸ hIR.rootBuf_eq, alloc_alive := hAD ▸ hIR.alloc_alive, sharedBuf_dims := hAD ▸ hIR.sharedBuf_dims, allocDims_props := hAD ▸ hIR.allocDims_props,
        self_rInfo_eq := fun h => absurd h hNeB, self_grown := fun h => absurd h hNeB, self_notGrown := fun h => absurd h hNeB,
        live_root := by dsimp only [mkAliasInfo]; simp [hNeRoot.symm]; exact hRS ▸ hIR.live_root }
    | extOut j ob0 hOR => exact .extOut j ob0 ⟨hRS ▸ hOR.output_at, hOR.outBuf_at, hRB ▸ hOR.rootBacking_eq, hRBuf ▸ hOR.rootBuf_eq, hAD ▸ hOR.allocDims_eq⟩
    | extIn i ib hInR => exact mkExtIn i ib (hRS ▸ hInR.input_at) hInR.inBuf_at (hRB ▸ hInR.rootBacking_eq) (hRBuf ▸ hInR.rootBuf_eq)
    | constBuf rb cb hCR => exact mkConst rb cb (hRS ▸ hCR.findBuffer) hCR.constant_eq hCR.dims_le (hRB ▸ hCR.rootBacking_eq) (hRBuf ▸ hCR.rootBuf_eq)
  · exact .extOut j ob0 ⟨hEqR ▸ hj, hob0, hRB, hRBuf, hAD⟩
  · exact mkExtIn i ib (hEqR ▸ hi) hib hRB hRBuf
  · exact mkConst pb cb (hEqR ▸ hfpb) hcb (Nat.le_of_eq hCbRk.symm) hRB hRBuf

include hInv hInt hbSym hStEq hEdge hOffM hSlM hViewMut in
private theorem extendAlias_hInRootOrig
    (hParNotFP : ∀ p' tr', ctx.al.forest.parentOf? parentSym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true))
    (rInfo : LiveBufInfo) (hLvR : live pi.rootSym = some rInfo)
    (hNotFP : ∀ p' tr', ctx.al.forest.parentOf? n.sym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true))
    (c : Coord) (hc : viewBuf.ContainsCoord c) :
    rInfo.fullBuf.ContainsCoord (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c)) := by
  obtain ⟨rb, hfrb, hIntR, _⟩ := hInv.hLiveSound pi.rootSym rInfo hLvR
  have hRootNI : pi.rootSym ∉ ctx.spec.inputs := ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfrb).2 ▸ hIntR.notInput
  have hRootNC : ∀ rb', ctx.spec.findBuffer? pi.rootSym = some rb' → rb'.constant.isNone = true := fun rb' hfrb' => by rw [hfrb, Option.some.injEq] at hfrb'; subst rb'; exact hIntR.notConst
  obtain ⟨childBox, eChild, hChildB, hEvChild, hChildIff, _⟩ := (hViewMut hRootNI hRootNC).2.2.1
  obtain ⟨_, parOrig, eParOrig, hParOrig, hEvParOrig, hInParOrig⟩ := aliasChild_cMap_in_parentBase hInv hInt hbSym hStEq hEdge pi hRootNI hRootNC hOffM hSlM hChildB hEvChild
  have hcParOrig := hInParOrig (fun h => hNotFP parentSym tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge) ⟨h.1, h.2.1⟩) c ((hChildIff c).mp hc)
  rcases pi.hCase with ⟨pInfo, hLvP, hRS, _, _, _, _, _, _, _, _, hInRO⟩ | ⟨_, _, _, _, hLvN, hEqR, _⟩ | ⟨_, _, _, _, hLvN, hEqR, _⟩ | ⟨_, _, _, _, hLvN, hEqR, _⟩
  · have hPaInfo := findNode?_basic ctx.hf pi.hPaF
    obtain ⟨parOrig', eParOrig', hPO', hEvPO', hPOIff, _⟩ := ((aliasParent_liveValid hInv pi hLvP).2.1.hMutable (hRS.symm ▸ hRootNI) (hRS.symm ▸ hRootNC)).allocBox_ok
    have hPOEq : parOrig' = parOrig := Option.some.inj (hPO'.symm.trans (by rw [hPaInfo.expr_sym_eq, ← hPaInfo.storeAt_eq]; exact hParOrig))
    subst parOrig'; rw [hEvParOrig, Except.ok.injEq] at hEvPO'; subst eParOrig'; exact hInRO rInfo hLvR hParNotFP _ ((hPOIff _).mpr hcParOrig)
  all_goals (rw [hEqR, hLvR] at hLvN; cases hLvN)

include hn hInt hbSym hEdge hOffM hSlM in
private theorem extendAlias_fwdUnp_box0_lift (hIntP : IsInternalBuf ctx.spec pi.parentNode.expr) (hFwd : tr.isForward = true) (hPadF : tr.isPadded = false)
    {cBox0 pBox0 : BoxExpr} {eCBox0 ePBox0 : List (Option Int × Option Int)}
    (hCB0 : ctx.ap.scopeBoundsAt 0 n.expr.sym = some cBox0) (hEvCB0 : evalPureBox ctx.opEnv.exprFns ctx.sanEnv cBox0 = .ok eCBox0)
    (hPB0 : ctx.ap.scopeBoundsAt 0 pi.parentNode.expr.sym = some pBox0) (hEvPB0 : evalPureBox ctx.opEnv.exprFns ctx.sanEnv pBox0 = .ok ePBox0)
    {c : Coord} (hcC0 : MathBuf.CoordInOptBox eCBox0 c) :
    MathBuf.CoordInOptBox ePBox0 (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c) := by
  have hv := ctx.ha.resolved_valid; have hPaInfo := findNode?_basic ctx.hf pi.hPaF
  obtain ⟨_, _, sf, sinp, o, hSfF, hOuts, hSinpAt, ep⟩ := aliasEdge_unpack hn hEdge pi; obtain ⟨copyOp, hKind⟩ := ep.kind_copy
  have hSfMem := List.mem_of_find?_eq_some hSfF; have hSfP := ctx.ha.sanFuncs_props sf hSfMem
  have hSinpMem := List.mem_of_getElem? hSinpAt; have hOBuf := ep.fwd_out_buf hFwd; have hSlNone := ep.fwd_noSlice hFwd
  obtain ⟨eRawIn, hEvRawIn, hSubP0⟩ := (((ctx.ha.rootBounds_covers_inputs sf hSfMem [cBox0] (by simp [hOuts, hOBuf, ← hbSym, hCB0, bind, Option.bind, pure])).1 sinp hSinpMem
    pi.parentNode.expr (by rw [ep.fwd_sinp_buf hFwd]; exact (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩)).1
    hIntP.notInput hIntP.notConst).2.2 pBox0 hPB0 ctx.opEnv.exprFns ctx.sanEnv ePBox0 hEvPB0
  obtain ⟨cBox0', hCB0', hLenCB0, hSafeCB0, hBndCB0⟩ := ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) n.expr hInt.mem
  rw [hCB0, Option.some.injEq] at hCB0'; subst cBox0'
  have hIdxOLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
  have hInP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxOLt)
  obtain ⟨bo, hfbo, hDimsNd, _, hOD, _⟩ := hv.funcs_outputs_valid sf.orig hSfP.orig_mem o (by rw [hOuts]; exact List.mem_cons_self)
  have hBndAll : ∀ oi ∈ eCBox0, ∃ lo hi, oi = (some lo, some hi) := fun ⟨lo?, hi?⟩ hoi => by
    obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvCB0; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hoi
    obtain ⟨oi', hoi', hEvD⟩ := hMapE d cBox0[d] (List.getElem?_eq_getElem (by omega)); rw [List.getElem?_eq_getElem hd, hgd, Option.some.injEq] at hoi'; subst oi'
    have hIv := List.all_eq_true.mp (hBndCB0 hInt.notInput) cBox0[d] (List.getElem_mem (by omega)); simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hIv
    rcases hIv with ⟨⟨_, hL⟩, ⟨_, hH⟩⟩; obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvD; rw [hL] at hLo; rw [hH] at hHi
    cases lo? <;> cases hi? <;> first | exact ⟨_, _, rfl⟩ | simp [OptEndpointEval] at hLo hHi
  have hSanP : ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
    fun iv hiv => let ⟨e, h1, h2, _⟩ := (hSfP.copyProps copyOp tr.isPadded hKind).point_bounds sinp hSinpMem iv hiv; ⟨e, h1, h2⟩
  have hBndMap : (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.sanEnv o.dims c)) =
      .ok (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c) := by
    rw [list_mapM_map_except]
    have hCongr : ∀ bs : BoxExpr, (∀ iv ∈ bs, ∃ e, iv.min = some e) →
        bs.mapM (fun iv => evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.sanEnv o.dims c) (iv.min.getD (.const 0))) =
        bs.mapM (fun iv => match iv.min with | some e => evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.sanEnv o.dims c) e | none => .error .outOfBounds) := by
      intro bs; induction bs with | nil => intro _; rfl | cons iv br ih => intro hp; obtain ⟨e, hm⟩ := hp iv List.mem_cons_self; simp only [List.mapM_cons, hm, Option.getD_some, ih (fun x hx => hp x (List.mem_cons_of_mem _ hx))]
    rw [hCongr sinp.bounds (fun iv hiv => let ⟨e, h1, _⟩ := hSanP iv hiv; ⟨e, h1⟩)]; exact ep.coord_eq_fwd hFwd ctx.opEnv.exprFns ctx.sanEnv offVals sliceVals hOffM hSlM c
  have hReqEv : evalPureBox ctx.opEnv.exprFns (bindOutputCoords ctx.sanEnv o.dims (dropSlicedCoords sinp.outputSlice c)) sinp.bounds =
      .ok ((evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c).map fun v => (some v, some v)) := by
    rw [dropSlicedCoords_of_all_none hSlNone c]; exact (pointBox_eval_iff_mapM hSanP).mpr hBndMap
  obtain ⟨eOC, hEvOC, hcOC⟩ := allUnconBox_eval sinp.outputCrop (ep.fwd_unconstrainedCrop hFwd)
  have hOrigP : ∀ iv ∈ sinp.orig.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
    (hv.copy_struct sf.orig hSfP.orig_mem copyOp tr.isPadded hKind).2.1 sinp.orig (hInP.orig_eq ▸ List.getElem_mem hIdxOLt)
  have hEvOrigBox := hReqEv
  rw [dropSlicedCoords_eq_of_shape c (by simpa [← hInP.orig_eq] using hInP.outputSlice_isSome),
    evalPureBox_sanBounds_eq ctx.ha ctx.hSan (fun _ _ => rfl) hSfMem hSinpMem (by simp [hOuts])] at hEvOrigBox
  obtain ⟨eIC, hEvICRoot, hcIC⟩ := edgeInputCropImplied_sound (by have h := ep.unpadded_inputCrop_safe hPadF; unfold unpaddedInputCropSafe at h; simpa [hOuts, ctx.ha.spec_eq] using h) hDimsNd
    (hInP.orig_eq ▸ hInP.orig_outputCrop_pure ctx.hSan) (by rw [hInP.orig_eq, ← hInP.eval_outputCrop ctx.hSan]; exact hEvOC) (hcOC c)
    (pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hOrigP iv hiv; ⟨e, h1⟩) ((pointBox_eval_iff_mapM hOrigP).mp hEvOrigBox))
  exact hSubP0 _ (computeInputBounds_sound (f := sf.toFunc) (inp := sinp.toFuncInput) (outBoxes := [cBox0]) (evalOutBoxes := [eCBox0])
    (by simp [SanitizedFunc.toFunc, hOuts]) rfl (fun ob hob => by simp at hob; subst ob; exact boxSafe_to_true hSafeCB0)
    (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst ob; subst eob; exact ⟨hEvCB0, hBndAll⟩ | succ _ => simp at h1)
    (fun iv hiv => let ⟨hMin, hMax⟩ := hInP.bounds_safe iv hiv; ⟨fun e' he' => ⟨(hMin e' he').1, (hMin e' he').2.1⟩, fun e' he' => ⟨(hMax e' he').1, (hMax e' he').2.1⟩⟩)
    (boxSafe_to_true hInP.inputCrop_safe) (j := 0) (by simp [SanitizedFunc.toFunc, hOuts]) rfl hDimsNd
    (fun o' ho' v hv' => by simp [SanitizedFunc.toFunc, hOuts] at ho'; subst o'; exact hv')
    (fun d hd => by dsimp only [SanitizedFuncInput.toFuncInput]; rw [unslicedDim_of_all_none hSlNone d, (evalPureBox_getElem?_ok hEvCB0).1, hLenCB0]; have hboEq : bo = n.expr := Option.some.inj (hfbo.symm.trans (hOBuf.symm ▸ (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInt.mem, hbSym⟩)); subst bo; omega)
    hcC0 hReqEv (by dsimp only [SanitizedFuncInput.toFuncInput]; rw [hInP.eval_inputCrop ctx.hSan, ← hInP.orig_eq]; exact hEvICRoot) hEvRawIn (pointBox_coordInOptBox _) hcIC)

include hInv hn hInt hbSym hStEq hEdge hOffM hSlM hViewMut hViewExtIn hViewConst in
private theorem extendAlias_hTreeVal (hNePar : parentSym ≠ n.sym)
    (hParNotFP : ∀ p' tr', ctx.al.forest.parentOf? parentSym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true))
    {mb mbRoot : MathBuf} (hmb : ctx.valMap n.expr.sym = some mb) (hmbRoot : ctx.valMap pi.rootSym = some mbRoot) :
    let info := mkAliasInfo pi tr offVals sliceVals viewBuf diagOffs? elemSize
    LiveTreeValValid ctx (fun v => if v == n.sym then some info else live v) st n.expr info mb mbRoot := by
  intro info; have hv := ctx.ha.resolved_valid; obtain ⟨hbMem, hfn, _, _, _, _, _, _, ep⟩ := aliasEdge_unpack hn hEdge pi
  have hStNodeR : n.storeAt = r := (ctx.ha.nodeValid hbMem (hbSym ▸ hfn)).storeAt_eq.trans (hbSym ▸ hStEq)
  have hPaInfo := findNode?_basic ctx.hf pi.hPaF; have hParOf := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge
  have hEdgeProps := evalEdgeMap_props hEdge hfn pi.hPaF hOffM hSlM; set cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
  obtain ⟨mbParent, hmbParent⟩ : ∃ mbP, ctx.valMap parentSym = some mbP := by
    rcases pi.hCase with ⟨pInfo, hLvP, _⟩ | ⟨j, _, hj, _⟩ | ⟨i, ib, hi, hib, _⟩ | ⟨pb, cb, hfpb, hcb, _⟩
    · obtain ⟨mbP, hmbP, _⟩ := ctx.hIntDom_at _ (aliasParent_liveValid hInv pi hLvP).1; exact ⟨mbP, hPaInfo.expr_sym_eq ▸ hmbP⟩
    · obtain ⟨pb, hfpb, hnc, f, hf, o', ho', hoEq⟩ := hv.outputs_valid parentSym (List.mem_of_getElem? hj); have hpbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpb
      obtain ⟨mbP, hmbP, _⟩ := ctx.hProdDom_at pb hpbM.1 (fun h => ext_in_ne_out (hpbM.2 ▸ h) (List.mem_of_getElem? hj)) hnc
        (by rw [hpbM.2, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o', ho', hoEq⟩]; rfl); exact ⟨mbP, hpbM.2 ▸ hmbP⟩
    · exact ⟨_, ctx.hValMap.1 i parentSym ib hi hib⟩
    · have hpbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpb; exact ⟨_, hpbM.2 ▸ ctx.hValMap.2.1 pb cb hpbM.1 hcb⟩
  have hEdgeVal := alias_edge_val_eq hInv hInt hbSym hStEq hEdge pi.hPaF hOffM hSlM (hbSym ▸ hmb) hmbParent
  let AllDom := ∀ b' ∈ ctx.spec.buffers, b'.sym ∉ ctx.spec.inputs → b'.constant.isNone = true →
    (ctx.spec.findProducer? b'.sym).isSome = true → ∃ mb', ctx.valMap b'.sym = some mb' ∧ ∀ c, mb'.ContainsCoord c
  have hExtRoRes : (pi.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? pi.rootSym = some rb ∧ rb.constant.isSome = true) →
      (AllDom → ∀ c, st.heap.readBuf viewBuf c = mb.data c) ∧
      (∀ box0 eBox0, ctx.ap.scopeBoundsAt 0 n.expr.sym = some box0 → evalPureBox ctx.opEnv.exprFns ctx.sanEnv box0 = .ok eBox0 →
        ∀ c, MathBuf.CoordInOptBox eBox0 c → st.heap.readBuf viewBuf c = mb.data c) := fun hExtRo => by
    obtain ⟨rn, hRnF, hOr, _⟩ := findNode_extRo ctx hExtRo; have hER := ep.extRootProps rn (pi.hRootSym ▸ hRnF) hOr
    have hEdgeAt := (hEdgeVal.2.1 hER.isForward hER.unpadded).1
    rcases pi.hCase with ⟨pInfo, hLvP, hRS, _, _, _, _, _, _, _, hNoShB, _⟩ |
      ⟨j, _, hj, _, _, hEqR, _⟩ | ⟨i, ib, hi, hib, _, hEqR, _, _, _, hPToR⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, _, _, _, hPToR, hCbRk⟩
    · obtain ⟨hIntP, hLPP, hfpb⟩ := aliasParent_liveValid hInv pi hLvP
      have hReadP : ∀ x, st.heap.readBuf viewBuf x = st.heap.readBuf pInfo.fullBuf (cMap x) := fun x => by
        rw [← hNoShB (aliasParent_sharedNone_of_extRo pi hIntP hfpb hExtRo)]
        rcases hExtRo with hIn | ⟨rb, hfrb, hC⟩
        · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn; have hiB : i < ctx.inBufs.length := by have := ctx.inBufs_len; omega
          have hvi : ctx.spec.inputs[i]? = some pi.rootSym := by rw [List.getElem?_eq_getElem hi, hgi]
          obtain ⟨hEqIb, hTR, _⟩ := hViewExtIn i ctx.inBufs[i] hvi (List.getElem?_eq_getElem hiB)
          obtain ⟨hBIb, hPTR, _⟩ := aliasParent_extIn_props hInv pi hvi (List.getElem?_eq_getElem hiB)
          rw [hEqIb, hBIb]; exact readBuf_eq_of_canonCoord_eq (ctx.extBuf_coordMapInRange _ (List.mem_append_left _ (List.getElem_mem hiB))) ((hTR x).symm.trans (hPTR (cMap x)))
        · cases hcb : rb.constant with | none => simp [hcb] at hC | some cb =>
          obtain ⟨hBkC, _, hContC, hMapC, _, _⟩ := hViewConst rb cb hfrb hcb; obtain ⟨hBBk, _, hBCont, hBMap, _, _⟩ := aliasParent_const_props hInv pi hfrb hcb
          exact readBuf_eq_of_backing_const hBkC hBBk ((hContC x).trans (hBCont (cMap x)).symm) ((hMapC x).trans (hBMap (cMap x)).symm)
      have hTVP := hLPP.hTreeVal mbParent mbRoot (by rw [hPaInfo.expr_sym_eq]; exact hmbParent) (hRS.symm ▸ hmbRoot)
      have hNotFPP : ∀ p' tr', ctx.al.forest.parentOf? pi.parentNode.expr.sym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true) := by rw [hPaInfo.expr_sym_eq]; exact hParNotFP
      have hOfAllDom : AllDom → ∀ c, st.heap.readBuf viewBuf c = mb.data c := fun hAllDom c => by
        obtain ⟨mbP', hmbP', hContAll⟩ := hAllDom _ hIntP.mem hIntP.notInput hIntP.notConst hIntP.hasProducer
        rw [hPaInfo.expr_sym_eq, hmbParent, Option.some.injEq] at hmbP'; subst mbP'
        rw [hReadP c, hTVP.extRo_all hNotFPP (hRS.symm ▸ hExtRo) hAllDom (cMap c), hEdgeAt c, (mathBuf_containsCoord_iff mbParent (cMap c)).mpr (hContAll (cMap c))]; rfl
      refine ⟨hOfAllDom, fun cBox0 eCBox0 hCB0 hEvCB0 c hcC0 => ctx.hIntDom.elim (fun hA => hOfAllDom hA c) fun hBoxDom => ?_⟩
      obtain ⟨mbP', hmbP', pBox0, ePBox0, hPB0, hEvPB0, hOnPB0⟩ := hBoxDom _ hIntP.mem hIntP.notInput hIntP.notConst hIntP.hasProducer
      rw [hPaInfo.expr_sym_eq, hmbParent, Option.some.injEq] at hmbP'; subst mbP'
      have hcP0 := extendAlias_fwdUnp_box0_lift hn hInt hbSym hEdge hOffM hSlM hIntP hER.isForward hER.unpadded hCB0 hEvCB0 hPB0 hEvPB0 hcC0
      rw [hReadP c, hTVP.extRo_box0 hNotFPP (hRS.symm ▸ hExtRo) pBox0 ePBox0 hPB0 hEvPB0 (cMap c) hcP0, hEdgeAt c, (mathBuf_containsCoord_iff mbParent (cMap c)).mpr (hOnPB0 (cMap c) hcP0)]; rfl
    · exact False.elim (hExtRo.elim (fun hIn => ext_in_ne_out hIn (hEqR ▸ List.mem_of_getElem? hj)) (fun ⟨_, hfrb, hC⟩ => ext_not_const (Or.inr (hEqR ▸ List.mem_of_getElem? hj)) hfrb hC))
    · have hAll : ∀ c, st.heap.readBuf viewBuf c = mb.data c := fun c => by
        obtain ⟨hEqIb, hTR, _⟩ := hViewExtIn i ib (hEqR ▸ hi) hib; have hVMIn := ctx.hValMap.1 i parentSym ib hi hib; rw [hmbParent, Option.some.injEq] at hVMIn; subst mbParent
        rw [hEdgeAt c, hEqIb, readBuf_eq_of_canonCoord_eq (ctx.extBuf_coordMapInRange ib (List.mem_append_left _ (List.mem_of_getElem? hib))) ((hTR c).symm.trans (by rw [hPToR]))]
        change st.heap.readBuf ib (cMap c) = if ib.containsCoord (cMap c) then (readMathBuf ctx.st₀.heap ib).data (cMap c) else none
        rw [← congrArg (fun m => m.data (cMap c)) (ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hib)), readMathBuf]; cases hC : ib.containsCoord (cMap c) <;> simp [Heap.readBuf, hC]
      exact ⟨fun _ => hAll, fun _ _ _ _ c _ => hAll c⟩
    · have hAll : ∀ c, st.heap.readBuf viewBuf c = mb.data c := fun c => by
        obtain ⟨hBkC, _, hContC, hMapC, _, _⟩ := hViewConst pb cb (hEqR ▸ hfpb) hcb; have hpbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpb
        have hVMC := ctx.hValMap.2.1 pb cb hpbM.1 hcb; rw [hpbM.2, hmbParent, Option.some.injEq] at hVMC; subst mbParent
        have hEqD : ∀ d < (BufferVal.ofConst cb).rank, (pi.pToRoot (cMap c)).getD d 0 = (cMap c).getD d 0 := fun d hd => by rw [hPToR]; exact canonCoord_getD (hCbRk.symm ▸ hd) _
        rw [hEdgeAt c, readBuf_eq_of_backing_const hBkC rfl ((hContC c).trans (ContainsCoord_congr (BufferVal.ofConst cb) hEqD))
          ((hMapC c).trans (toAllocCoord_congr (coordMapInRange_identity cb.dims (.const cb) cb.elemSize) hEqD)), readBuf_ofConst_full]
      exact ⟨fun _ => hAll, fun _ _ _ _ c _ => hAll c⟩
  refine
    { mut_notFwdPad := fun hNotFP hRootNI hRootNC c hc => ?_
      extRo_all := fun _ hExt hAll => (hExtRoRes hExt).1 hAll
      extRo_box0 := fun _ hExt => (hExtRoRes hExt).2
      fwdPad := fun p' tr' hP' hFwd hPad => ?_ }
  · dsimp only [info, mkAliasInfo] at hRootNI hRootNC
    have hNotFPE : ¬ (tr.isForward = true ∧ tr.isPadded = true) := hNotFP parentSym tr (hbSym.symm ▸ hParOf)
    obtain ⟨childBox, eChild, hChildB, hEvChild, hChildIff, _⟩ := (hViewMut hRootNI hRootNC).2.2.1
    obtain ⟨_, parOrig, eParOrig, hParOrig, hEvParOrig, hInParOrig⟩ := aliasChild_cMap_in_parentBase hInv hInt hbSym hStEq hEdge pi hRootNI hRootNC hOffM hSlM hChildB hEvChild
    have hcChild := (hChildIff c).mp hc; have hcParOrig := hInParOrig (fun h => hNotFPE ⟨h.1, h.2.1⟩) c hcChild
    have hStep1 : (pi.parentNode.expr.sym ∉ ctx.spec.inputs ∧ pi.parentNode.expr.constant.isNone = true ∧ (ctx.spec.findProducer? pi.parentNode.expr.sym).isSome = true) →
        mb.data (canonCoord n.expr.dims.length c) = mbParent.data (cMap c) := fun hParProd => by
      cases hFwd : tr.isForward with
      | true =>
        have hPadF : tr.isPadded = false := by cases hPd : tr.isPadded with | false => rfl | true => exact absurd ⟨hFwd, hPd⟩ hNotFPE
        have hEqAt := (hEdgeVal.2.1 hFwd hPadF).1 (canonCoord n.expr.dims.length c); rw [hEdgeProps.2.2.2 c] at hEqAt
        have hMbPCont := mb_containsCoord_of_rawBounds hInv hPaInfo.expr_mem hParProd.1 hParProd.2.1 hParProd.2.2
          (by rw [hPaInfo.expr_sym_eq]; exact hmbParent) (hStNodeR ▸ ep.storeAt_anc) (by rw [hPaInfo.expr_sym_eq]; exact hParOrig) hEvParOrig hcParOrig
        rw [hEqAt, (mathBuf_containsCoord_iff mbParent (cMap c)).mpr hMbPCont]; rfl
      | false =>
        have hcCan : MathBuf.CoordInOptBox eChild (canonCoord n.expr.dims.length c) := fun d lo? hi? hd => by
          obtain ⟨childBox', _, hCB', _, hCBLen, _⟩ := ctx.hf.bounds_complete r hInv.hr n.expr hbMem; rw [hbSym, hChildB, Option.some.injEq] at hCB'; subst childBox'
          have hdLt : d < n.expr.dims.length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_getElem?_ok hEvChild).1; omega
          simpa only [← List.getD_eq_getElem?_getD, canonCoord_getD hdLt c] using hcChild d lo? hi? hd
        exact hEdgeVal.2.2 hFwd childBox eChild parOrig eParOrig hChildB hEvChild hParOrig hEvParOrig c hcChild
          (mb_containsCoord_of_rawBounds hInv hbMem hInt.notInput hInt.notConst hInt.hasProducer hmb (LoopNest.Ancestor.refl r) (by rw [hbSym]; exact hChildB) hEvChild hcCan)
    rcases pi.hCase with ⟨pInfo, hLvP, hRS, _, _, _, hToR, _⟩ | ⟨j, ob0, hj, hob0, _, hEqR, _, _, _, hPToR, _⟩ | ⟨i, _, hi, _, _, hEqR, _⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, _⟩
    · obtain ⟨hIntP, hLPP, _⟩ := aliasParent_liveValid hInv pi hLvP
      rw [hStep1 ⟨hIntP.notInput, hIntP.notConst, hIntP.hasProducer⟩]
      obtain ⟨parOrig', eParOrig', hPO', hEvPO', hPOIff, _⟩ := (hLPP.hMutable (hRS.symm ▸ hRootNI) (hRS.symm ▸ hRootNC)).allocBox_ok
      have hPOEq : parOrig' = parOrig := Option.some.inj (hPO'.symm.trans (by rw [hPaInfo.expr_sym_eq, ← hPaInfo.storeAt_eq]; exact hParOrig))
      subst parOrig'; rw [hEvParOrig, Except.ok.injEq] at hEvPO'; subst eParOrig'
      have hTVP := (hLPP.hTreeVal mbParent mbRoot (by rw [hPaInfo.expr_sym_eq]; exact hmbParent) (hRS.symm ▸ hmbRoot)).mut_notFwdPad
        (by rw [hPaInfo.expr_sym_eq]; exact hParNotFP) (hRS.symm ▸ hRootNI) (hRS.symm ▸ hRootNC) (cMap c) ((hPOIff _).mpr hcParOrig)
      rwa [canonCoord_of_length_eq (hEdgeProps.1 c), hToR] at hTVP
    · obtain ⟨pb, hfpb, hnc, f, hf, o', ho', hoEq⟩ := hv.outputs_valid parentSym (List.mem_of_getElem? hj)
      have hPaFB := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
      have hpbEq : pb = pi.parentNode.expr := Option.some.inj (hfpb.symm.trans hPaFB); subst pb
      rw [hStep1 ⟨fun h => ext_in_ne_out (hPaInfo.expr_sym_eq ▸ h) (List.mem_of_getElem? hj), hnc, by rw [hPaInfo.expr_sym_eq, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o', ho', hoEq⟩]; rfl⟩]
      rw [hEqR, hmbRoot, Option.some.injEq] at hmbParent; subst mbParent
      dsimp only [info, mkAliasInfo]; rw [hPToR, ctx.hOutRank j parentSym _ ob0 hj hPaFB hob0, canonCoord_of_length_eq (hEdgeProps.1 c)]
    · exact absurd (hEqR ▸ List.mem_of_getElem? hi) hRootNI
    · have := hRootNC pb (hEqR ▸ hfpb); rw [hcb] at this; simp at this
  · rw [hbSym, hParOf, Option.some.injEq, Prod.mk.injEq] at hP'; rcases hP' with ⟨rfl, rfl⟩
    have hPadP := ep.paddedProps hPad; have hPEqR : parentSym = pi.rootSym := (findRoot_of_parentOf?_none (hPadP.fwd_parentUnaliased hFwd)).symm.trans pi.hRootSym.symm
    rcases pi.hCase with ⟨pInfo, hLvP, hRS, _, _, _, hToR, _⟩ | ⟨_, _, hj, _⟩ | ⟨_, _, hi, _⟩ | ⟨pb, cb, hfpb, hcb, _⟩
    · refine ⟨pInfo, by dsimp only [info, mkAliasInfo]; simp [← hPEqR, hNePar, hLvP], fun c _ hcR => ?_⟩
      obtain ⟨hIntP, hLPP, hfpb⟩ := aliasParent_liveValid hInv pi hLvP
      have hMutP := hLPP.hMutable (hRS.symm ▸ hPEqR ▸ hPaInfo.expr_sym_eq ▸ hIntP.notInput) (fun rb' hfrb' => by rw [hRS, ← hPEqR, hfpb, Option.some.injEq] at hfrb'; subst rb'; exact hIntP.notConst)
      obtain ⟨parOrig, eParOrig, hPO, hEvPO, hPOIff, _⟩ := hMutP.allocBox_ok
      have hToREq : info.toRoot c = cMap c := by dsimp only [info, mkAliasInfo]; rw [← hToR, (hMutP.self_root (hPaInfo.expr_sym_eq.trans (hPEqR.trans hRS.symm))).2.2]; exact canonCoord_of_length_eq (hEdgeProps.1 c)
      rw [hToREq] at hcR ⊢
      have hPOP : ctx.fp.rawBoundsAt pi.parentNode.storeAt pi.parentNode.expr.sym = some parOrig := (hPaInfo.storeAt_eq.trans (congrArg _ hPaInfo.expr_sym_eq.symm)).symm ▸ hPO
      have hMbPCont := mb_containsCoord_of_rawBounds hInv hIntP.mem hIntP.notInput hIntP.notConst hIntP.hasProducer
        (by rw [hPaInfo.expr_sym_eq]; exact hmbParent) (hStNodeR ▸ ep.storeAt_anc) hPOP hEvPO ((hPOIff _).mp hcR)
      rw [hPEqR, hmbRoot, Option.some.injEq] at hmbParent; subst mbParent
      exact hEdgeVal.1 hFwd hPad parOrig eParOrig (by rwa [hPaInfo.expr_sym_eq] at hPOP) hEvPO c ((hPOIff _).mp hcR) hMbPCont
    · have hT := hPaInfo.isOutput_eq; rw [hPadP.fwd_parent_notOutput hFwd, decide_eq_true_eq.mpr (List.mem_of_getElem? hj)] at hT; cases hT
    · have hT := hPaInfo.isInput_eq; rw [hPadP.fwd_parent_notInput hFwd, decide_eq_true_eq.mpr (List.mem_of_getElem? hi)] at hT; cases hT
    · have hpbEq : pb = pi.parentNode.expr := Option.some.inj (hfpb.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩))
      subst pb; have hCT : pi.parentNode.isConstant = true := by rw [hPaInfo.isConstant_eq, hcb]; rfl
      rw [hPadP.fwd_parent_notConst hFwd] at hCT; cases hCT

include hInv hn hInt hbSym hStEq hEdge hOffM hSlM hViewToBase hViewMut hViewExtIn hViewConst hEmptyIfFwdPad in
private theorem extendAlias_hValDone (hRootSymN : pi.rootSym = ctx.al.forest.findRoot n.sym) (hNeRoot : n.sym ≠ pi.rootSym) (hNePar : parentSym ≠ n.sym)
    (hParNotFP : ∀ p' tr', ctx.al.forest.parentOf? parentSym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true))
    {mb : MathBuf} (hmb : ctx.valMap n.expr.sym = some mb) :
    let info := mkAliasInfo pi tr offVals sliceVals viewBuf diagOffs? elemSize
    LiveValDoneValid ctx (fun v c => if v = n.sym then False else done v c) st n.expr info mb := by
  intro info; have hv := ctx.ha.resolved_valid; have hParOf := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge
  refine ⟨fun hStF hNI hNO hNC c hc => ?_, fun _ _ hd1 => by simp [hbSym] at hd1⟩
  dsimp only [info, mkAliasInfo] at hStF hNI hNO hNC
  by_cases hFP : tr.isForward = true ∧ tr.isPadded = true
  · exact Or.inl (hEmptyIfFwdPad hFP.1 hFP.2 c)
  · obtain ⟨rb, rInfo, _, hIR⟩ := (extendAlias_hRoot (elemSize := elemSize) (diagOffs? := diagOffs?) (env1 := env) hInv hbSym hViewExtIn hViewConst hNeRoot).toInternal hNI hNO hNC
    have hLvR : live pi.rootSym = some rInfo := by simpa [info, mkAliasInfo, beq_false_of_ne hNeRoot.symm] using hIR.live_root
    have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hIR.findBuffer; dsimp only [mkAliasInfo] at hrbM
    have hLPR := hInv.hLiveProps rb rInfo (hrbM.2 ▸ hIR.findBuffer) (hrbM.2.symm ▸ hLvR); obtain ⟨mbRoot, hmbRoot, _⟩ := ctx.hIntDom_at rb hIR.isInternal
    have hNotFP : ∀ p' tr', ctx.al.forest.parentOf? n.sym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true) := fun p' tr' hP' => by rw [hParOf, Option.some.injEq, Prod.mk.injEq] at hP'; rcases hP' with ⟨rfl, rfl⟩; exact hFP
    have hcRFull := extendAlias_hInRootOrig hInv hInt hbSym hStEq hEdge hOffM hSlM hViewMut hParNotFP rInfo hLvR hNotFP c hc
    have hRR : rInfo.rootSym = pi.rootSym := by rw [hLPR.hRootSym, hrbM.2, findRoot_of_parentOf?_none (hRootSymN ▸ ctx.hal.root_unaliased n.sym)]
    have hLenTR : (info.toRoot c).length = rb.dims.length := by
      have h1 := (pi.hMutBase hNI hNC).2.2.1 (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c)
      have hRBuf := hIR.rootBuf_eq; dsimp only [info, mkAliasInfo] at hRBuf; rw [hRBuf] at h1; exact h1.trans hIR.sharedBuf_rank
    have hReadEq : st.heap.readBuf viewBuf c = st.heap.readBuf rInfo.fullBuf (info.toRoot c) := by
      obtain ⟨hBk1, hcP, hMap1⟩ := hViewToBase c hc; obtain ⟨hBk1', _, hMap1'⟩ := pi.hBaseToRoot _ hcP; obtain ⟨hBk2, _, hMap2⟩ := hLPR.hFullToRoot (info.toRoot c) hcRFull
      obtain ⟨_, rI', _, hIRR⟩ := hLPR.hRoot.toInternal (hRR ▸ hNI) (hRR ▸ hNO) (hRR ▸ hNC); have hEqRI := hIRR.self_rInfo_eq (hrbM.2.trans hRR.symm); subst rI'
      unfold Heap.readBuf; rw [(containsCoord_iff viewBuf c).mpr hc, (containsCoord_iff rInfo.fullBuf _).mpr hcRFull, hBk1.trans hBk1', hBk2,
        hIRR.rootBacking_eq.trans (hIRR.rInfo_rootBacking_eq.symm.trans (hIR.rInfo_rootBacking_eq.trans hIR.rootBacking_eq.symm)), hMap1.trans hMap1', hMap2,
        hIRR.rootBuf_eq.trans hIR.rootBuf_eq.symm, ((hLPR.hMutable (hRR ▸ hNI) (hRR ▸ hNC)).self_root (hrbM.2.trans hRR.symm)).2.2, canonCoord_of_length_eq hLenTR]
    rw [hReadEq]; have hmbRoot' : ctx.valMap pi.rootSym = some mbRoot := by rw [← hrbM.2]; exact hmbRoot
    exact (hLPR.hValDone mbRoot hmbRoot).unfolded_cell (hRR ▸ hStF) (hRR ▸ hNI) (hRR ▸ hNO) (hRR ▸ hNC) _ hcRFull |>.elim Or.inl fun hEq =>
      Or.inr (by rw [hEq, (extendAlias_hTreeVal (elemSize := elemSize) (diagOffs? := diagOffs?) hInv hn hInt hbSym hStEq hEdge hOffM hSlM hViewMut hViewExtIn hViewConst hNePar hParNotFP hmb hmbRoot').mut_notFwdPad (hbSym.symm ▸ hNotFP) hNI hNC c hc, canonCoord_of_length_eq hLenTR])

include hInv hn hInt hbSym hLiveNone in
private theorem extendAlias_oldLiveBuf {env1 : Env} {infoNew : LiveBufInfo}
    (hEnvPres : ∀ v, v ≠ n.sym → (∀ u, n.uncroppedSym = some u → v ≠ u) → (∀ t, ctx.al.forest.viewTmpSym? n.sym = some t → v ≠ t) → env1 v = env v)
    {b : BufferExpr} {info' : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info') :
    LiveBufValid ctx r env1 (fun v => if v == n.sym then some infoNew else live v) done st b info' := by
  have hv := ctx.ha.resolved_valid; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨b', hfb', hIntB, hStAnc⟩ := hInv.hLiveSound b.sym info' hLv; rw [hfb, Option.some.injEq] at hfb'; subst b'
  obtain ⟨hNotOkS, hNotOkU, _, _, _, _, hNotBufU, _, _, _, hNotShO, _, hTmpFresh⟩ := emitBufferDecl_vars_fresh hInv.hr hn
  have hAgR : ∀ w, OkVarAtFoldScope ctx.fp r w → env1 w = env w := fun w hw => hEnvPres w (hNotOkS w hw) (fun u hu => hNotOkU u hu w hw) (fun t ht => (hTmpFresh t ht).1 w hw)
  have hLP := hInv.hLiveProps b info' hfb hLv; have hEq : b.sym ≠ n.sym := fun h => by rw [h, hLiveNone] at hLv; cases hLv
  have hRN : info'.rootSym ≠ n.sym := fun h => by
    cases hLP.hRoot with
    | internal _ _ _ hIR => have := hIR.live_root; rw [h, hLiveNone] at this; cases this
    | extOut _ _ hOR => exact hInt.notOutput (hbSym.symm ▸ h ▸ List.mem_of_getElem? hOR.output_at)
    | extIn _ _ hInR => exact hInt.notInput (hbSym.symm ▸ h ▸ List.mem_of_getElem? hInR.input_at)
    | constBuf rb _ hCR => have hrbEq : rb = n.expr := Option.some.inj ((h ▸ hCR.findBuffer).symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInt.mem, hbSym⟩)); subst rb; have hnc := hInt.notConst; rw [hCR.constant_eq] at hnc; simp at hnc
  have hParNe : ∀ p tr', ctx.al.forest.parentOf? b.sym = some (p, tr') → p ≠ n.sym := fun p tr' hP => by
    obtain ⟨_, _, _, _, _, _, hPEq⟩ := (hLP.hEdgeMap p tr' hP).unpack
    exact hPEq.elim (fun ⟨_, hLvP, _⟩ h => by rw [h, hLiveNone] at hLvP; cases hLvP) (fun ⟨_, hPEqR, _⟩ => hPEqR ▸ hRN)
  have hEnvB := hEnvPres b.sym hEq (hNotBufU b hbM.1 hEq) (fun t ht => (hTmpFresh t ht).2.2.2.1 b hbM.1)
  have hUncEq : ∀ n'' u'', ctx.ap.findNode? b.sym = some n'' → n''.uncroppedSym = some u'' → env1 u'' = env u'' := fun n'' u'' hfn'' hu'' => by
    obtain ⟨hn''Mem, hn''Sym⟩ := (findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn''
    refine hEnvPres u'' (fun hEqS => by have hLt := (mem_buffers_sym_lt_nextVarId hv hInt.mem).2; have := (ctx.ha.uncropped_disjoint_hoisted n'' hn''Mem u'' hu'').1; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; rw [hbSym, ← hEqS] at hLt; omega)
      (fun u hu hEqU => by
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hn''Mem; obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hn
        have hij : i ≠ j := fun h => by subst h; exact hEq (hn''Sym ▸ congrArg BufferNode.sym (hgi.symm.trans hgj))
        exact filterMap_nodup_ne_of_idx_ne ctx.ap.nodes ctx.ha.uncropped_ids_nodup hij (by rw [List.getElem?_eq_getElem hi, hgi]) (by rw [List.getElem?_eq_getElem hj, hgj]) hu'' hu hEqU)
      (fun t ht => (hTmpFresh t ht).2.2.2.2.1 n'' hn''Mem u'' hu'')
  have hLkFull : env1.lookupBuf (inputSymForUse ctx.ap b.sym) = some info'.fullBuf := by
    have hOld := hLP.hEnvFull; unfold inputSymForUse at hOld ⊢
    cases hfnB : ctx.ap.findNode? b.sym with | none => simpa [hfnB, Env.lookupBuf, hEnvB] using hOld | some nB =>
    cases hNeedB : nB.needsUncropped with | false => simpa [hfnB, hNeedB, Env.lookupBuf, hEnvB] using hOld | true =>
    cases huB : nB.uncroppedSym with | none => simpa [hfnB, hNeedB, huB, Env.lookupBuf, hEnvB] using hOld | some uB => simpa [hfnB, hNeedB, huB, Env.lookupBuf, hUncEq nB uB hfnB huB] using hOld
  have hLkSh : b.sym = info'.rootSym → b.sym ∈ ctx.al.forest.wasGrown → ∀ shSym, ctx.al.forest.sharedSym? b.sym = some shSym → env1.lookupBuf shSym = some info'.sharedBuf := fun hSelf hG shSym hShB => by
    obtain ⟨_, _, _, hIR⟩ := hLP.hRoot.toInternal (hSelf ▸ hIntB.notInput) (hSelf ▸ hIntB.notOutput) (fun rb hfrb => by rw [← hSelf, hfb, Option.some.injEq] at hfrb; subst rb; exact hIntB.notConst)
    obtain ⟨sh', _, _, hSh', hLkOld, _⟩ := hIR.self_grown hSelf hG; rw [hShB, Option.some.injEq] at hSh'; subst sh'
    simpa [Env.lookupBuf, hEnvPres shSym (hNotShO b.sym shSym hShB).1 (hNotShO b.sym shSym hShB).2 (fun t ht => (hTmpFresh t ht).2.2.2.2.2.2.2 b.sym shSym hShB)] using hLkOld
  exact (hLP.mapEnv hInv.hr hbM.1 hStAnc hAgR (by simpa [Env.lookupBuf, hEnvB] using hLP.hEnvCur) hLkFull
    (fun n'' u'' hfn'' hu'' => by simpa [Env.lookupBuf, hUncEq n'' u'' hfn'' hu''] using hLP.hEnvUnc n'' u'' hfn'' hu'') hLkSh).withLiveExt
    (by simp [beq_false_of_ne hRN]) (fun p tr' hP => by simp [beq_false_of_ne (hParNe p tr' hP)])

end ExtendAliasCore

@[expose] public section

/-! ### `SimInv.extendAlias` -/

/-- Extend `SimInv` with an aliased child buffer view `n` (`(n.sym, parentSym, tr) ∈ forest.parentOf`)
    whose runtime view `viewBuf` (plus optional intermediate `tmpBind?`) has been evaluated. -/
theorem SimInv.extendAlias {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r)
    (hLiveNone : live n.sym = none)
    {parentSym : Var} {tr : AliasTransform}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (pi : AliasParentInfo ctx env live st parentSym)
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals)
    (viewBuf : BufferVal) (diagOffs? : Option (List Int)) (elemSize : Int)
    (tmpBind? : Option (Var × BufferVal))
    (hTmpBind : ∀ t tb, tmpBind? = some (t, tb) → ctx.al.forest.viewTmpSym? n.sym = some t)
    (hViewBk : viewBuf.backing = pi.baseBuf.backing ∨ viewBuf.backing = .none)
    (hViewCM : CoordMapInRange viewBuf)
    (hViewToBase : ∀ c : Coord, viewBuf.ContainsCoord c →
      let cP := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c
      viewBuf.backing = pi.baseBuf.backing ∧
      pi.baseBuf.ContainsCoord cP ∧
      viewBuf.toAllocCoord c = pi.baseBuf.toAllocCoord cP)
    (hViewMut : pi.rootSym ∉ ctx.spec.inputs →
      (∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true) →
      viewBuf.rank = n.expr.dims.length ∧
      NonBroadcast viewBuf ∧
      (∃ allocBox eAllocBox,
        ctx.fp.rawBoundsAt r n.sym = some allocBox ∧
        evalPureBox ctx.opEnv.exprFns env allocBox = .ok eAllocBox ∧
        (∀ c : Coord, viewBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eAllocBox c) ∧
        DimBoundedByBox viewBuf eAllocBox) ∧
      (pi.rootSym ∉ ctx.spec.outputs →
        ∀ d dv, viewBuf.dims[d]? = some dv →
          dv.foldFactor = ((ctx.al.effectiveDimFoldAt n.sym d).map (·.factor)).getD DimVal.unfolded) ∧
      (pi.rootSym ∈ ctx.spec.outputs → NonSelfAliased viewBuf) ∧
      (pi.rootSym ∉ ctx.spec.outputs →
        ctx.al.forest.chainIsDiagonal n.sym = true →
        ∃ offs, diagOffs? = some offs ∧
          (viewBuf.isEmpty = false → DiagonalCoordMap viewBuf offs) ∧
          (∀ (d : Nat) (dv : DimVal), viewBuf.dims[d]? = some dv → dv.stride = 1)))
    (hViewExtIn : ∀ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some pi.rootSym → ctx.inBufs[i]? = some ib →
      viewBuf = ib ∧
      (∀ c, pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c) = canonCoord ib.rank c) ∧
      viewBuf.rank = n.expr.dims.length)
    (hViewConst : ∀ rb cb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant = some cb →
      viewBuf.backing = .const cb ∧
      (∀ c, (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c)).length = rb.dims.length) ∧
      (∀ c, viewBuf.ContainsCoord c ↔
        (BufferVal.ofConst cb).ContainsCoord (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c))) ∧
      (∀ c, viewBuf.toAllocCoord c =
        (BufferVal.ofConst cb).toAllocCoord (pi.pToRoot (evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals c))) ∧
      viewBuf.rank = n.expr.dims.length ∧
      (NonBroadcast (BufferVal.ofConst cb) → NonBroadcast viewBuf))
    (hEmptyIfFwdPad : tr.isForward = true → tr.isPadded = true → ∀ c : Coord, st.heap.readBuf viewBuf c = none) :
    let cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
    let toRoot : Coord → Coord := fun c => pi.pToRoot (cMap c)
    let envBase := match tmpBind? with
      | some (t, tb) => (env.set t (.buf tb)).set n.sym (.buf viewBuf)
      | none => env.set n.sym (.buf viewBuf)
    let env1 := match n.uncroppedSym with
      | some u => envBase.set u (.buf viewBuf)
      | none => envBase
    let info : LiveBufInfo :=
      { rootSym := pi.rootSym, rootBacking := pi.rootBacking, allocDims := pi.allocDims,
        elemSize := elemSize, storage := pi.pStorage, rootBuf := pi.rootBuf,
        sharedBuf := viewBuf, fullBuf := viewBuf, curBuf := viewBuf,
        toRoot := toRoot, diagOffs? := diagOffs? }
    let live1 : LiveMap := fun v => if v == n.sym then some info else live v
    let done1 : DonePred := fun v c => if v = n.sym then False else done v c
    SimInv ctx r env1 live1 done1 st ∧
    (∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) := by
  intro cMap toRoot envBase env1 info live1 done1
  have hv := ctx.ha.resolved_valid
  obtain ⟨hbMem, hfn, _, _, _, _, _, _, ep⟩ := aliasEdge_unpack hn hEdge pi
  have hNV := ctx.ha.nodeValid hbMem (hbSym ▸ hfn); have hPaInfo := findNode?_basic ctx.hf pi.hPaF
  have hParOf := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge
  have hRootSymN : pi.rootSym = ctx.al.forest.findRoot n.sym := pi.hRootSym.trans (ctx.hal.acyclic n.sym parentSym tr hEdge).2.symm
  have hNeRoot : n.sym ≠ pi.rootSym := fun hEq => by have hU := ctx.hal.root_unaliased n.sym; rw [← hRootSymN, ← hEq, hParOf] at hU; cases hU
  have hNePar : parentSym ≠ n.sym := fun hEq => Nat.lt_irrefl _ (hEq ▸ (ctx.hal.acyclic n.sym parentSym tr hEdge).1)
  have hEdgeProps := evalEdgeMap_props hEdge hfn pi.hPaF hOffM hSlM
  obtain ⟨hNotOkS, hNotOkU, _, _, hNotHoistS, hNotHoistU, hNotBufU, hUncNeS, _, hNotExtClone, _, _, hTmpFresh⟩ := emitBufferDecl_vars_fresh hInv.hr hn
  have hEnvPres : ∀ v, v ≠ n.sym → (∀ u, n.uncroppedSym = some u → v ≠ u) →
      (∀ t, ctx.al.forest.viewTmpSym? n.sym = some t → v ≠ t) → env1 v = env v := fun v hns hnu hnt => by
    have hBase : envBase v = env v := by
      dsimp only [envBase]; revert hTmpBind; cases tmpBind? with
      | none => intro _; exact Env.set_ne env _ hns
      | some pr => intro hTB; rcases pr with ⟨t, tb⟩; simp [Env.set, beq_false_of_ne hns, beq_false_of_ne (hnt t (hTB t tb rfl))]
    dsimp only [env1]; cases hu : n.uncroppedSym with | none => exact hBase | some u => simp [Env.set, beq_false_of_ne (hnu u hu), hBase]
  have hAgR : ∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v := fun v hvOk => hEnvPres v (hNotOkS v hvOk) (fun u hu => hNotOkU u hu v hvOk) (fun t ht => (hTmpFresh t ht).1 v hvOk)
  have hParNotFP : ∀ p' tr', ctx.al.forest.parentOf? parentSym = some (p', tr') → ¬ (tr'.isForward = true ∧ tr'.isPadded = true) := fun p' tr' hP' ⟨hF', hPd'⟩ =>
    let ⟨_, _, _, _, _, _, _, _, _, _, ep'⟩ := (ctx.hal.edges_valid parentSym p' tr' ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP')).unpack
    (ep'.paddedProps hPd').fwd_child_noChildren hF' n.sym parentSym tr hEdge rfl
  have hFullToRootN : ∀ c, viewBuf.ContainsCoord c →
      viewBuf.backing = pi.rootBacking ∧ pi.rootBuf.ContainsCoord (toRoot c) ∧ viewBuf.toAllocCoord c = pi.rootBuf.toAllocCoord (toRoot c) :=
    fun c hc => let ⟨h1, hcP, hm1⟩ := hViewToBase c hc; let ⟨h2, hcR, hm2⟩ := pi.hBaseToRoot (cMap c) hcP; ⟨h1.trans h2, hcR, hm1.trans hm2⟩
  have hLiveNew : LiveBufValid ctx r env1 live1 done1 st n.expr info := by
    have hLkSym : env1.lookupBuf n.sym = some viewBuf := by
      have hB : envBase n.sym = some (.buf viewBuf) := by dsimp only [envBase]; cases tmpBind? <;> simp [Env.set]
      dsimp only [env1, Env.lookupBuf]; cases hu : n.uncroppedSym with
      | none => simp [hB, RuntimeVal.asBuf?] | some u => simp [Env.set, beq_false_of_ne (hUncNeS u hu).symm, hB, RuntimeVal.asBuf?]
    have hLkUnc : ∀ n'' u, ctx.ap.findNode? n.sym = some n'' → n''.uncroppedSym = some u → env1.lookupBuf u = some viewBuf := fun n'' u hfn'' hu => by
      rw [hfn, Option.some.injEq] at hfn''; subst n''; simp [env1, hu, Env.lookupBuf, RuntimeVal.asBuf?]
    have hLkIn : env1.lookupBuf (inputSymForUse ctx.ap n.sym) = some viewBuf := by
      unfold inputSymForUse; rw [hfn]; dsimp only; cases hNeed : n.needsUncropped with
      | false => exact hLkSym
      | true => have hU := hNV.uncroppedSym_isSome; rw [hNeed] at hU; cases hu : n.uncroppedSym with | none => simp [hu] at hU | some u => exact hLkUnc n u hfn hu
    obtain ⟨bf, hFindBf, _⟩ := ctx.hf.bufFolds_valid n.expr hbMem
    have hChNoFS := ep.child_noFoldOrSlide; unfold hasAnyFoldOrSlide at hChNoFS; rw [← hbSym, hFindBf] at hChNoFS
    simp only [Bool.or_eq_false_iff, List.any_eq_false, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at hChNoFS
    have hViewBkR : viewBuf.backing = pi.rootBacking ∨ viewBuf.backing = .none := hViewBk.elim (· ▸ pi.hBaseBacking) Or.inr
    have hAlBox : ∀ (hNI : pi.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true),
        ∃ allocBox eAllocBox, ctx.fp.rawBoundsAt r n.expr.sym = some allocBox ∧ evalPureBox ctx.opEnv.exprFns env1 allocBox = .ok eAllocBox ∧
          (∀ c, viewBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eAllocBox c) ∧ DimBoundedByBox viewBuf eAllocBox := fun hNI hNC => by
      obtain ⟨allocBox, eAllocBox, hAlB, hEvAlB, hAlIff, hAlDim⟩ := (hViewMut hNI hNC).2.2.1
      obtain ⟨allocBox', _, hAlB', _, _, _, hAlSafe, _, _⟩ := ctx.hf.bounds_complete r hInv.hr n.expr hbMem
      rw [hbSym, hAlB, Option.some.injEq] at hAlB'; subst allocBox'
      exact ⟨allocBox, eAllocBox, hbSym.symm ▸ hAlB, (evalPureBox_agreeOn_foldScope hAlSafe hAgR).trans hEvAlB, hAlIff, hAlDim⟩
    refine
      { hRootSym := hbSym.symm ▸ hRootSymN, hRoot := extendAlias_hRoot hInv hbSym hViewExtIn hViewConst hNeRoot,
        hEnvCur := hbSym.symm ▸ hLkSym, hEnvFull := hbSym.symm ▸ hLkIn, hEnvUnc := fun n'' u hfn'' hu => hLkUnc n'' u (hbSym ▸ hfn'') hu,
        hFullBacking := hViewBkR, hCurBacking := hViewBkR, hFullCM := hViewCM, hCurCM := hViewCM,
        hFullToRoot := hFullToRootN, hCurToFull := fun c hc => ⟨(hFullToRootN c hc).1, hc, rfl⟩,
        hInRootOrig := fun rInfo hLvR1 hNFP => extendAlias_hInRootOrig hInv hInt hbSym hStEq hEdge hOffM hSlM hViewMut hParNotFP rInfo
          (by simpa [live1, info, hNeRoot.symm] using hLvR1) (hbSym ▸ hNFP),
        hMutable := fun hNI hNC => by
          have hVM := hViewMut hNI hNC; have hBM := pi.hMutBase hNI hNC
          obtain ⟨allocBox, eAllocBox, hAlB, hEvAlB, hAlIff, hAlDim⟩ := hAlBox hNI hNC
          exact
            { full_rank := hVM.1, cur_rank := hVM.1, full_nonBroadcast := hVM.2.1, cur_nonBroadcast := hVM.2.1,
              toRoot_len := fun c => hBM.2.2.1 (cMap c),
              toRoot_congr := fun c₁ c₂ hEqD => hBM.2.2.2.1 (cMap c₁) (cMap c₂) (fun _ _ => by dsimp only [cMap]; rw [hEdgeProps.2.1 c₁ c₂ hEqD]),
              toRoot_inj := fun c₁ c₂ hEqTR d hd =>
                hEdgeProps.2.2.1 c₁ c₂ (List.ext_getElem ((hEdgeProps.1 c₁).trans (hEdgeProps.1 c₂).symm) fun k hk1 hk2 => by
                  simpa [cMap, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk1, List.getElem?_eq_getElem hk2] using hBM.2.2.2.2.1 (cMap c₁) (cMap c₂) hEqTR k (hEdgeProps.1 c₁ ▸ hk1)) d hd,
              allocBox_ok := ⟨allocBox, eAllocBox, by rw [hbSym, hStEq, ← hbSym]; exact hAlB, hEvAlB, hAlIff, hAlDim⟩,
              full_foldFactor := fun hNO d dv hdv => hbSym.symm ▸ hVM.2.2.2.1 hNO d dv hdv,
              cur_foldFactor := fun hNO d dv hdv => hbSym.symm ▸ hVM.2.2.2.1 hNO d dv hdv,
              cur_extent_le_fold := fun d _ _ _ hDF _ => by
                unfold FoldedPipeline.dimFoldAt at hDF; rw [hFindBf] at hDF; simp only [Option.bind_some] at hDF
                cases h0 : bf.foldFactors[d]? with | none => simp [h0] at hDF | some x => cases x with | none => simp [h0] at hDF | some _ => exact absurd rfl (hChNoFS.1 _ (List.mem_of_getElem? h0)),
              extOut_nsa := fun hOut => ⟨hVM.2.2.2.2.1 (hRootSymN.trans (congrArg _ hbSym.symm) ▸ hOut), hVM.2.2.2.2.1 (hRootSymN.trans (congrArg _ hbSym.symm) ▸ hOut)⟩,
              diag_valid := fun hNO hDiag => hVM.2.2.2.2.2 hNO (hbSym ▸ hDiag),
              self_root := fun hEqR => absurd (hbSym.symm.trans hEqR) hNeRoot },
        hCurDom := fun _ hNI hNC => by
          obtain ⟨allocBox, eAllocBox, hAlB, hEvAlB, hAlIff, hAlDim⟩ := hAlBox hNI hNC
          exact ⟨allocBox, eAllocBox, by rw [fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc ctx.hf hInv.hr hbMem (fun _ hSl _ => by simp [FoldedPipeline.slideInfoOf, hFindBf, hChNoFS.2] at hSl)]; exact hAlB, hEvAlB, hAlIff, hAlDim⟩,
        hEdgeMap := fun p' tr' hP' => by
          rw [hbSym, hParOf, Option.some.injEq, Prod.mk.injEq] at hP'; rcases hP' with ⟨rfl, rfl⟩
          refine LiveEdgeMapValid.ofWitnesses pi.hPaF hOffM hSlM ?_
          have hPaFB := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaInfo.expr_mem, hPaInfo.expr_sym_eq⟩
          rcases pi.hCase with ⟨pInfo, hLvP, _, _, _, _, hToR, _⟩ | ⟨j, ob0, hj, hob0, hLvN, hEqR, _, _, _, hPToR, _⟩ |
            ⟨i, ib, hi, hib, hLvN, hEqR, _, _, _, hPToR⟩ | ⟨pb, _, hfpb, _, hLvN, hEqR, _, _, _, hPToR, _⟩
          · exact Or.inl ⟨pInfo, by simp [live1, hNePar, hLvP], fun c => by dsimp only [info, toRoot]; rw [hToR]⟩
          · exact Or.inr ⟨by simp [live1, hNePar, hLvN], hEqR, fun c => by dsimp only [info, toRoot]; rw [hPToR, ctx.hOutRank j parentSym _ ob0 hj hPaFB hob0, canonCoord_of_length_eq (hEdgeProps.1 c)]⟩
          · exact Or.inr ⟨by simp [live1, hNePar, hLvN], hEqR, fun c => by dsimp only [info, toRoot]; rw [hPToR, ctx.hInRank i parentSym _ ib hi hPaFB hib, canonCoord_of_length_eq (hEdgeProps.1 c)]⟩
          · have hpbEq : pb = pi.parentNode.expr := Option.some.inj (hfpb.symm.trans hPaFB); subst pb
            exact Or.inr ⟨by simp [live1, hNePar, hLvN], hEqR, fun c => by dsimp only [info, toRoot]; rw [hPToR, canonCoord_of_length_eq (hEdgeProps.1 c)]⟩,
        hTreeVal := fun _ _ hmb hmbR => extendAlias_hTreeVal hInv hn hInt hbSym hStEq hEdge hOffM hSlM hViewMut hViewExtIn hViewConst hNePar hParNotFP hmb hmbR,
        hValDone := fun _ hmb => extendAlias_hValDone hInv hn hInt hbSym hStEq hEdge hOffM hSlM hViewToBase hViewMut hViewExtIn hViewConst hEmptyIfFwdPad hRootSymN hNeRoot hNePar hParNotFP hmb }
  have hInvDone1 := hInv.clearDone_nonLive (hbSym ▸ hInt.notOutput) hLiveNone
  have hLive1Eq : (fun v => if v == n.expr.sym then some info else live v) = live1 := by funext v; simp [live1, hbSym]
  have hPush := hInvDone1.pushLive ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, rfl⟩) hInt
    (by rw [hbSym, hStEq]; exact LoopNest.Ancestor.refl r) hInv.hHeapLen hInv.hFrame hAgR
    (fun p hp => hEnvPres p.1 (hNotHoistS p hp) (fun u hu => hNotHoistU u hu p hp) (fun t ht => (hTmpFresh t ht).2.2.1 p hp))
    (fun b hb hNe => by have hNe' : b.sym ≠ n.sym := hbSym ▸ hNe; simp [Env.lookupBuf, hEnvPres b.sym hNe' (hNotBufU b hb hNe') (fun t ht => (hTmpFresh t ht).2.2.2.1 b hb)])
    (fun k _ => by obtain ⟨h1, h2⟩ := hNotExtClone k; simp [Env.lookupBuf, hEnvPres ⟨ctx.al.nextVarId + 3 + k⟩ h1 h2 (fun t ht => (hTmpFresh t ht).2.2.2.2.2.2.1 k)])
    (fun _ _ _ _ _ _ _ => rfl) (hLive1Eq.symm ▸ hLiveNew)
    (fun b info' hfb hLv _ => hLive1Eq.symm ▸ extendAlias_oldLiveBuf hInvDone1 hn hInt hbSym hLiveNone hEnvPres hfb hLv)
    (fun vOld infoOld hLvOld _ hNeR hNBI id1 hRB1 hRB2 => by
      dsimp only [info] at hRB1; obtain ⟨b', hfb', _, _⟩ := hInv.hLiveSound vOld infoOld hLvOld
      have hb'M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
      rw [hbSym, (ctx.hal.acyclic n.sym parentSym tr hEdge).2] at hNeR hNBI
      rcases pi.hCase with ⟨pInfo, hLvP, _, hRB, _⟩ | ⟨j, ob0, hj, hob0, _, _, hRB, _⟩ | ⟨i, ib, hi, hib, _, _, hRB, _⟩ | ⟨_, _, _, _, _, _, hRB, _⟩
      · exact hInv.hLiveDisj parentSym vOld pInfo infoOld hNeR hNBI hLvP hLvOld id1 (hRB ▸ hRB1) hRB2
      · exact hInv.alloc_disj_of_root_ne hNeR hNBI (Or.inr (Or.inl ⟨j, ob0, hj, hob0, rfl⟩)) (Or.inr (Or.inr ⟨b', infoOld, hfb', hb'M.2.symm ▸ hLvOld, rfl⟩)) (hRB.symm.trans hRB1) hRB2
      · exact hInv.alloc_disj_of_root_ne hNeR hNBI (Or.inl ⟨i, ib, hi, hib, rfl⟩) (Or.inr (Or.inr ⟨b', infoOld, hfb', hb'M.2.symm ▸ hLvOld, rfl⟩)) (hRB.symm.trans hRB1) hRB2
      · rw [hRB] at hRB1; cases hRB1)
  rw [hLive1Eq] at hPush; exact ⟨hPush, hAgR⟩

/-! ### Per-Emit-Kind Alias View Extension Theorems -/

/-- Helper: build `SimInv` after emitting a `.cropOnly noCrop` alias view. -/
theorem SimInv.extendAlias_cropOnly {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r) (hLiveNone : live n.sym = none)
    {parentSym : Var} {tr : AliasTransform} {nc : Bool}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .cropOnly nc)
    (pi : AliasParentInfo ctx env live st parentSym)
    {childBox : BoxExpr} (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox)
    {viewBuf : BufferVal}
    (hViewSpec :
      (nc = true ∧ viewBuf = pi.baseBuf) ∨
      (nc = false ∧ ∃ eChild, evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild ∧
        viewBuf = pi.baseBuf.cropBuffer eChild))
    (hEmptyIfFwdPad : tr.isForward = true → tr.isPadded = true → ∀ c : Coord, st.heap.readBuf viewBuf c = none) :
    let offVals := List.replicate tr.offsets.length 0
    let sliceVals := List.replicate tr.outputSlice.length none
    let cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
    let toRoot : Coord → Coord := fun c => pi.pToRoot (cMap c)
    let env1 := match n.uncroppedSym with
      | some u => (env.set n.sym (.buf viewBuf)).set u (.buf viewBuf)
      | none => env.set n.sym (.buf viewBuf)
    let info : LiveBufInfo :=
      { rootSym := pi.rootSym, rootBacking := pi.rootBacking, allocDims := pi.allocDims,
        elemSize := pi.pElemSize, storage := pi.pStorage, rootBuf := pi.rootBuf,
        sharedBuf := viewBuf, fullBuf := viewBuf, curBuf := viewBuf,
        toRoot := toRoot, diagOffs? := if nc then none else pi.pDiagOffs? }
    SimInv ctx r env1 (fun v => if v == n.sym then some info else live v)
      (fun v c => if v = n.sym then False else done v c) st ∧
    (∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) := by
  obtain ⟨hbMem, _, _, _, _, _, _, _, ep⟩ := aliasEdge_unpack hn hEdge pi
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV; have hRkEq := hEkV.rank_eq
  have hOffM := all_isConstZero_mapM (fnEnv := ctx.opEnv.exprFns) (ρ := ctx.sanEnv) tr.offsets hEkV.offsets_zero
  have hSlM := aliasEdge_slice_allNone hEdge ep (fun _ h => by rw [hEk] at h; cases h)
  have hCMapEq : ∀ c, evalEdgeMap tr pi.parentNode.expr.dims.length (List.replicate tr.offsets.length 0) (List.replicate tr.outputSlice.length none) c =
      canonCoord pi.parentNode.expr.dims.length c := fun c => by simp [evalEdgeMap, hEk, canonCoord]
  have hNcFalseOfMut := aliasEdge_mutRoot_noCrop_unfolded hInv pi ep (Or.inl hEk)
  have hNcTrueOfExtRo : (pi.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? pi.rootSym = some rb ∧ rb.constant.isSome = true) → nc = true := fun hExt => by
    obtain ⟨rn, hRnF, hOr, _⟩ := findNode_extRo ctx hExt; have hE := (ep.extRootProps rn (pi.hRootSym ▸ hRnF) hOr).emitKind_valid
    simp only [hEk] at hE; cases nc with | true => rfl | false => exact False.elim hE
  apply hInv.extendAlias hn hInt hbSym hStEq hLiveNone hEdge pi hOffM hSlM viewBuf (if nc then none else pi.pDiagOffs?) pi.pElemSize none (fun _ _ h => by cases h)
  · rcases hViewSpec with ⟨_, rfl⟩ | ⟨_, eChild, _, rfl⟩; exact Or.inl rfl; exact cropBuffer_backing_cases pi.baseBuf eChild
  · rcases hViewSpec with ⟨_, rfl⟩ | ⟨_, eChild, _, rfl⟩; exact pi.hBaseCM; exact coordMapInRange_cropBuffer pi.hBaseCM eChild
  · intro c hc; rw [hCMapEq c]
    rcases hViewSpec with ⟨_, rfl⟩ | ⟨hNcF, eChild, hEvChild, rfl⟩
    · have hBaseRk : pi.baseBuf.rank = pi.parentNode.expr.dims.length := by
        by_cases hIn : pi.rootSym ∈ ctx.spec.inputs
        · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn; have hiB : i < ctx.inBufs.length := by have := ctx.inBufs_len; omega
          exact (aliasParent_extIn_props hInv pi (by rw [List.getElem?_eq_getElem hi, hgi]) (List.getElem?_eq_getElem hiB)).2.2
        · by_cases hC : ∃ rb cb, ctx.spec.findBuffer? pi.rootSym = some rb ∧ rb.constant = some cb
          · obtain ⟨_, _, hfrb, hcb⟩ := hC; exact (aliasParent_const_props hInv pi hfrb hcb).2.2.2.2.1
          · push Not at hC; exact (pi.hMutBase hIn fun rb hfrb => by cases h0 : rb.constant with | none => rfl | some cb => exact absurd h0 (hC rb cb hfrb)).1
      exact ⟨rfl, (ContainsCoord_congr pi.baseBuf (fun d hd => canonCoord_getD (hBaseRk ▸ hd) c)).mpr hc,
        toAllocCoord_congr pi.hBaseCM (fun d hd => (canonCoord_getD (hBaseRk ▸ hd) c).symm)⟩
    · have hNI : pi.rootSym ∉ ctx.spec.inputs := fun hIn => by have := hNcTrueOfExtRo (Or.inl hIn); rw [hNcF] at this; cases this
      have hNC : ∀ rb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant.isNone = true := fun rb hfrb => by
        cases h0 : rb.constant with | none => rfl | some _ => have := hNcTrueOfExtRo (Or.inr ⟨rb, hfrb, by simp [h0]⟩); rw [hNcF] at this; cases this
      have hBM := pi.hMutBase hNI hNC
      obtain ⟨hCBCont, hCBBk, _⟩ := cropBuffer_childBox_props hInv hbMem hbSym hChildB hEvChild hBM.2.1 (hBM.1.trans hRkEq.symm)
      exact ⟨hCBBk c hc, (ContainsCoord_congr pi.baseBuf (fun d hd => canonCoord_getD (hBM.1 ▸ hd) c)).mpr ((hCBCont c).mp hc).1,
        by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]; exact toAllocCoord_congr pi.hBaseCM (fun d hd => (canonCoord_getD (hBM.1 ▸ hd) c).symm)⟩
  · intro hNI hNC; obtain ⟨hNcF, hRootUnf⟩ := hNcFalseOfMut hNI hNC
    rcases hViewSpec with ⟨hNcT, _⟩ | ⟨_, eChild, hEvChild, rfl⟩
    · rw [hNcF] at hNcT; cases hNcT
    · have hBM := pi.hMutBase hNI hNC
      obtain ⟨hCBCont, _, _⟩ := cropBuffer_childBox_props hInv hbMem hbSym hChildB hEvChild hBM.2.1 (hBM.1.trans hRkEq.symm)
      refine croppedView_mut_bundle hInv hInt hbSym hStEq hEdge hOffM hSlM hChildB hEvChild hNI hNC hRootUnf (hBM.1.trans hRkEq.symm) hBM.2.1
        (fun c hIn => by rw [hCMapEq c] at hIn; exact (ContainsCoord_congr pi.baseBuf (fun d hd => canonCoord_getD (hBM.1 ▸ hd) c)).mp hIn)
        (fun _ h => h) hBM.2.2.2.2.2.1 fun hNO hDiag => ?_
      have hParDiag : ctx.al.forest.chainIsDiagonal parentSym = true := by
        unfold AliasForest.chainIsDiagonal at hDiag ⊢
        simp only [AliasForest.chainIsDiagonalFuel, (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mpr hEdge, hEk] at hDiag; exact chainIsDiagonalFuel_mono hDiag
      obtain ⟨pOffs, hpOffs, hpDiag, hpStr⟩ := (hBM.2.2.2.2.2.2.2.2 hNO).2 hParDiag
      refine ⟨pOffs, by simp [hNcF, hpOffs], fun hNE => diagonalCoordMap_cropBuffer (hpDiag (by
        cases h0 : pi.baseBuf.isEmpty with | false => rfl | true =>
        obtain ⟨c, hc⟩ := exists_containsCoord_of_isEmpty_false (cropBuffer_nonBroadcast hBM.2.1 eChild) hNE
        exact absurd ((hCBCont c).mp hc).1 ((isEmpty_iff_no_coord hBM.2.1).mp h0 c))) eChild, fun d dv hdv => ?_⟩
      have hdLt : d < pi.baseBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; have : (pi.baseBuf.cropBuffer eChild).dims.length = pi.baseBuf.dims.length := cropBuffer_rank ..; omega
      have hS := (cropBuffer_dim_props pi.baseBuf eChild d).1
      rw [hdv, List.getElem?_eq_getElem hdLt, Option.map_some, Option.map_some, Option.some.injEq] at hS
      exact hS.trans (hpStr d pi.baseBuf.dims[d] (List.getElem?_eq_getElem hdLt))
  · intro i ib hi hib; have hNcT := hNcTrueOfExtRo (Or.inl (List.mem_of_getElem? hi))
    rcases hViewSpec with ⟨_, rfl⟩ | ⟨hNcF, _⟩
    · obtain ⟨hBIb, hPTR, hBRk⟩ := aliasParent_extIn_props hInv pi hi hib
      exact ⟨hBIb, fun c => by rw [hPTR, hCMapEq c, ← hBRk, hBIb, canonCoord_of_length_eq (canonCoord_length ib.rank c)], hBRk.trans hRkEq.symm⟩
    · rw [hNcT] at hNcF; cases hNcF
  · intro rb cb hfrb hcb; have hNcT := hNcTrueOfExtRo (Or.inr ⟨rb, hfrb, by simp [hcb]⟩)
    rcases hViewSpec with ⟨_, rfl⟩ | ⟨hNcF, _⟩
    · obtain ⟨hBk, hLen, hCont, hMap, hBRk, hNb⟩ := aliasParent_const_props hInv pi hfrb hcb
      exact ⟨hBk, fun _ => hLen _, fun c => by rw [hCMapEq c, ← hCont]; exact (ContainsCoord_congr pi.baseBuf (fun d hd => canonCoord_getD (hBRk ▸ hd) c)).symm,
        fun c => by rw [hCMapEq c, ← hMap]; exact (toAllocCoord_congr pi.hBaseCM (fun d hd => canonCoord_getD (hBRk ▸ hd) c)).symm, hBRk.trans hRkEq.symm, hNb⟩
    · rw [hNcT] at hNcF; cases hNcF
  · exact hEmptyIfFwdPad

/-- Helper: build `SimInv` after emitting a `.sliceView slices` alias view (`sliceBuffer` + `cropBuffer`). -/
theorem SimInv.extendAlias_sliceView {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r) (hLiveNone : live n.sym = none)
    {parentSym : Var} {tr : AliasTransform} {slices : List (Option Expr)}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .sliceView slices)
    (pi : AliasParentInfo ctx env live st parentSym)
    {tmpSym : Var} (hTmp : ctx.al.forest.viewTmpSym? n.sym = some tmpSym)
    {sliceVals : List (Option Int)}
    (hSlM : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals)
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild)
    (hEmptyIfFwdPad : tr.isForward = true → tr.isPadded = true →
      ∀ c : Coord, st.heap.readBuf ((pi.baseBuf.sliceBuffer sliceVals).cropBuffer eChild) c = none) :
    let offVals := List.replicate tr.offsets.length 0
    let cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
    let toRoot : Coord → Coord := fun c => pi.pToRoot (cMap c)
    let tmpBuf := pi.baseBuf.sliceBuffer sliceVals
    let viewBuf := tmpBuf.cropBuffer eChild
    let envBase := (env.set tmpSym (.buf tmpBuf)).set n.sym (.buf viewBuf)
    let env1 := match n.uncroppedSym with
      | some u => envBase.set u (.buf viewBuf)
      | none => envBase
    let info : LiveBufInfo :=
      { rootSym := pi.rootSym, rootBacking := pi.rootBacking, allocDims := pi.allocDims,
        elemSize := pi.pElemSize, storage := pi.pStorage, rootBuf := pi.rootBuf,
        sharedBuf := viewBuf, fullBuf := viewBuf, curBuf := viewBuf,
        toRoot := toRoot, diagOffs? := none }
    SimInv ctx r env1 (fun v => if v == n.sym then some info else live v)
      (fun v c => if v = n.sym then False else done v c) st ∧
    (∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) := by
  obtain ⟨hbMem, _, _, _, _, _, _, _, ep⟩ := aliasEdge_unpack hn hEdge pi
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  have hTrSl : tr.outputSlice = slices := (ep.bwd_outputSlice_eq hEkV.isBackward).trans hEkV.slices_eq.symm
  have hOffM := all_isConstZero_mapM (fnEnv := ctx.opEnv.exprFns) (ρ := ctx.sanEnv) tr.offsets hEkV.offsets_zero
  have hRootMut := aliasEdge_rootMut_of_noExt pi ep ⟨(fun _ h => by rw [hEk] at h; cases h), (fun _ _ h => by rw [hEk] at h; cases h)⟩
  have hRootUnf := aliasEdge_rootUnfolded_of_notShifted hInv pi ep hRootMut.1 hRootMut.2 (fun _ _ h => by rw [hEk] at h; cases h)
  have hBM := pi.hMutBase hRootMut.1 hRootMut.2
  have hSlValLe : sliceVals.length ≤ pi.baseBuf.rank := by rw [(mapM_except_eq_ok_iff.mp hSlM).1.symm, hTrSl, hBM.1]; exact hEkV.slices_len_le
  set tmpBuf := pi.baseBuf.sliceBuffer sliceVals; set viewBuf := tmpBuf.cropBuffer eChild
  have hTmpRk : tmpBuf.rank = n.expr.dims.length := by
    have h1 := sliceBuffer_rank_eq hSlValLe; have h2 := countP_isSome_of_slice_mapM (hTrSl ▸ hSlM); have h3 := hEkV.rank_add
    change tmpBuf.rank + _ = _ at h1; rw [hBM.1, h2] at h1; omega
  obtain ⟨hTmpCM, hTmpNbF, hTmpBkEq, hTmpMap, hTmpContIff⟩ := sliceBuffer_props hSlValLe pi.hBaseCM
  have hTmpNb : NonBroadcast tmpBuf := hTmpNbF hBM.2.1
  obtain ⟨hCBCont, hCBBk, _⟩ := cropBuffer_childBox_props hInv hbMem hbSym hChildB hEvChild hTmpNb hTmpRk
  obtain ⟨hInBaseAll, _⟩ := aliasChild_cMap_in_parentBase hInv hInt hbSym hStEq hEdge pi hRootMut.1 hRootMut.2 hOffM hSlM hChildB hEvChild
  have hInsEq : ∀ c, ∀ d < pi.baseBuf.rank, (evalEdgeMap tr pi.parentNode.expr.dims.length (List.replicate tr.offsets.length 0) sliceVals c).getD d 0 =
      (insertSlicedCoords sliceVals c).getD d 0 := fun c d hd => evalEdgeMap_sliceView_getD_eq_insertSlicedCoords hEk _ _ _ c d (hBM.1 ▸ hd)
  apply hInv.extendAlias hn hInt hbSym hStEq hLiveNone hEdge pi hOffM hSlM viewBuf none pi.pElemSize
    (some (tmpSym, tmpBuf)) (fun t _ h => by peel_monad at h; exact h.1 ▸ hTmp)
  · exact (cropBuffer_backing_cases tmpBuf eChild).elim (fun h1 => by rw [h1, hTmpBkEq]; split <;> [exact Or.inl rfl; exact Or.inr rfl]) Or.inr
  · exact coordMapInRange_cropBuffer hTmpCM eChild
  · intro c hc; have hInBase := hInBaseAll c ((hCBCont c).mp hc).2
    have hSlAll := ((hTmpContIff c).mpr ((ContainsCoord_congr pi.baseBuf (fun d hd => hInsEq c d hd)).mp hInBase)).2
    have hAllB : ((sliceVals.zipIdx).all fun (v?, d) => match v? with | some v => (pi.baseBuf.dim d).contains v | none => true) = true := by
      rw [List.all_eq_true]; intro ⟨v?, d⟩ hp
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp; have hkL : k < sliceVals.length := by simpa using hk
      rw [List.getElem_zipIdx] at hgk; simp only [Nat.zero_add, Prod.mk.injEq] at hgk; rcases hgk with ⟨h1, rfl⟩
      cases v? with | none => rfl | some v => rcases hSlAll k v (by rw [List.getElem?_eq_getElem hkL, h1]) with h0 | ⟨hLo, hHi⟩ <;> simp [DimVal.contains, *]
    exact ⟨(hCBBk c hc).trans (by rw [hTmpBkEq]; split; rfl; rename_i hF; exact absurd hAllB hF), hInBase,
      by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]; exact (hTmpMap c).trans (toAllocCoord_congr pi.hBaseCM (fun d hd => (hInsEq c d hd).symm))⟩
  · intro _ _; exact croppedView_mut_bundle hInv hInt hbSym hStEq hEdge hOffM hSlM hChildB hEvChild hRootMut.1 hRootMut.2 hRootUnf hTmpRk hTmpNb
      (fun c hIn => ((hTmpContIff c).mpr ((ContainsCoord_congr pi.baseBuf (fun d hd => hInsEq c d hd)).mp hIn)).1)
      (fun _ h => sliceBuffer_dims_mem h) (fun hO => sliceBuffer_nonSelfAliased (hBM.2.2.2.2.2.1 hO)) (fun _ hD => False.elim (aliasEdge_not_diag hEdge (Or.inl ⟨_, hEk⟩) hD))
  · intro _ _ hi _; exact absurd (List.mem_of_getElem? hi) hRootMut.1
  · intro rb _ hfrb hcb; have := hRootMut.2 rb hfrb; rw [hcb] at this; simp at this
  · exact hEmptyIfFwdPad

/-- Helper: build `SimInv` after emitting a `.transposeView perm nc` alias view. -/
theorem SimInv.extendAlias_transposeView {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r) (hLiveNone : live n.sym = none)
    {parentSym : Var} {tr : AliasTransform} {perm : List (Option Nat)} {nc : Bool}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .transposeView perm nc)
    (pi : AliasParentInfo ctx env live st parentSym)
    {childBox : BoxExpr} (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox)
    {viewBuf : BufferVal} {tmpBind? : Option (Var × BufferVal)}
    (hViewSpec :
      (nc = true ∧ tmpBind? = none ∧ viewBuf = pi.baseBuf.transpose perm) ∨
      (nc = false ∧ ∃ tmpSym eChild,
        ctx.al.forest.viewTmpSym? n.sym = some tmpSym ∧
        evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild ∧
        tmpBind? = some (tmpSym, pi.baseBuf.transpose perm) ∧
        viewBuf = (pi.baseBuf.transpose perm).cropBuffer eChild))
    (hEmptyIfFwdPad : tr.isForward = true → tr.isPadded = true → ∀ c : Coord, st.heap.readBuf viewBuf c = none) :
    let offVals := List.replicate tr.offsets.length 0
    let sliceVals := List.replicate tr.outputSlice.length none
    let cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
    let toRoot : Coord → Coord := fun c => pi.pToRoot (cMap c)
    let envBase := match tmpBind? with
      | some (t, tb) => (env.set t (.buf tb)).set n.sym (.buf viewBuf)
      | none => env.set n.sym (.buf viewBuf)
    let env1 := match n.uncroppedSym with
      | some u => envBase.set u (.buf viewBuf)
      | none => envBase
    let info : LiveBufInfo :=
      { rootSym := pi.rootSym, rootBacking := pi.rootBacking, allocDims := pi.allocDims,
        elemSize := pi.pElemSize, storage := pi.pStorage, rootBuf := pi.rootBuf,
        sharedBuf := viewBuf, fullBuf := viewBuf, curBuf := viewBuf,
        toRoot := toRoot, diagOffs? := none }
    SimInv ctx r env1 (fun v => if v == n.sym then some info else live v)
      (fun v c => if v = n.sym then False else done v c) st ∧
    (∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) := by
  obtain ⟨hbMem, _, _, _, _, _, _, _, ep⟩ := aliasEdge_unpack hn hEdge pi
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV; have hRkEq := hEkV.rank_eq
  have hBijP : isBijectivePerm pi.parentNode.expr.dims.length perm = true := hRkEq ▸ hEkV.bijective
  have hOffM := all_isConstZero_mapM (fnEnv := ctx.opEnv.exprFns) (ρ := ctx.sanEnv) tr.offsets hEkV.offsets_zero
  have hSlM := aliasEdge_slice_allNone hEdge ep (fun _ h => by rw [hEk] at h; cases h)
  have hCMapEq : ∀ c, evalEdgeMap tr pi.parentNode.expr.dims.length (List.replicate tr.offsets.length 0) (List.replicate tr.outputSlice.length none) c =
      transposeInvCoord pi.parentNode.expr.dims.length perm c := fun c => by unfold evalEdgeMap transposeInvCoord; rw [hEk]; exact List.map_congr_left fun _ _ => rfl
  have hNotExtIn : pi.rootSym ∉ ctx.spec.inputs := fun hIn => by
    obtain ⟨rn, hRnF, _, hInT, _⟩ := findNode_extRo ctx (Or.inl hIn)
    have hE := (ep.extRootProps rn (pi.hRootSym ▸ hRnF) (Or.inl (hInT hIn))).emitKind_valid
    simp only [hEk] at hE; cases nc with | false => exact hE | true => rw [hE.1] at hInT; exact Bool.false_ne_true (hInT hIn)
  have hNcFalseOfMut := aliasEdge_mutRoot_noCrop_unfolded hInv pi ep (Or.inr ⟨perm, hEk⟩) hNotExtIn
  have hConstExtProps : ∀ rb cb, ctx.spec.findBuffer? pi.rootSym = some rb → rb.constant = some cb → nc = true ∧ NonBroadcast (BufferVal.ofConst cb) := fun rb cb hfrb hcb => by
    obtain ⟨rn, hRnF, _, _, hCT⟩ := findNode_extRo ctx (Or.inr ⟨rb, hfrb, by simp [hcb]⟩)
    obtain ⟨hRnExpr, hRnC⟩ := hCT rb cb hfrb hcb; have hE := (ep.extRootProps rn (pi.hRootSym ▸ hRnF) (Or.inr hRnC)).emitKind_valid
    simp only [hEk] at hE; cases nc with | false => exact False.elim hE | true => obtain ⟨_, cb', hcb', _, hNbCb⟩ := hE; rw [hRnExpr, hcb, Option.some.injEq] at hcb'; subst cb'; exact ⟨rfl, hNbCb⟩
  obtain ⟨hBaseNb, hBaseRk⟩ : NonBroadcast pi.baseBuf ∧ pi.baseBuf.rank = pi.parentNode.expr.dims.length := by
    by_cases hC : ∃ rb cb, ctx.spec.findBuffer? pi.rootSym = some rb ∧ rb.constant = some cb
    · obtain ⟨rb, cb, hfrb, hcb⟩ := hC; obtain ⟨_, _, _, _, hRk, hNb⟩ := aliasParent_const_props hInv pi hfrb hcb; exact ⟨hNb (hConstExtProps rb cb hfrb hcb).2, hRk⟩
    · push Not at hC
      have hBM := pi.hMutBase hNotExtIn fun rb hfrb => by cases h0 : rb.constant with | none => rfl | some cb => exact absurd h0 (hC rb cb hfrb)
      exact ⟨hBM.2.1, hBM.1⟩
  set tmpBuf := pi.baseBuf.transpose perm
  obtain ⟨hTmpBk, _, hTmpRk, hTmpNb, _⟩ := transpose_nonBroadcast_props hBaseNb hBaseRk hBijP
  have hTmpCM := coordMapInRange_transpose hBaseNb hBaseRk hBijP; have hTmpCont := transpose_containsCoord_iff (le_of_eq hBaseRk) hBijP
  have hTmpMap := transpose_toAllocCoord_of_nonBroadcast hBaseNb hBaseRk pi.hBaseCM hBijP
  have hMain := hInv.extendAlias hn hInt hbSym hStEq hLiveNone hEdge pi hOffM hSlM viewBuf none pi.pElemSize tmpBind?
    (fun t _ h => hViewSpec.elim (fun h1 => by rw [h1.2.1] at h; cases h)
      (fun ⟨_, _, _, hTmp, _, hSome, _⟩ => by rw [hSome, Option.some.injEq, Prod.mk.injEq] at h; exact h.1 ▸ hTmp))
  refine (fun hRes => ?_) (hMain ?_ ?_ ?_ ?_ ?_ ?_ hEmptyIfFwdPad)
  · clear hMain; cases tmpBind? <;> assumption
  · rcases hViewSpec with ⟨_, _, rfl⟩ | ⟨_, _, eChild, _, _, _, rfl⟩; exact Or.inl hTmpBk; exact (cropBuffer_backing_cases tmpBuf eChild).elim (fun h1 => Or.inl (h1.trans hTmpBk)) Or.inr
  · rcases hViewSpec with ⟨_, _, rfl⟩ | ⟨_, _, eChild, _, _, _, rfl⟩; exact hTmpCM; exact coordMapInRange_cropBuffer hTmpCM eChild
  · intro c hc; rw [hCMapEq c]
    rcases hViewSpec with ⟨_, _, rfl⟩ | ⟨_, _, eChild, _, hEvChild, _, rfl⟩
    · exact ⟨hTmpBk, (hTmpCont c).mp hc, hTmpMap c⟩
    · obtain ⟨hCBCont, hCBBk, _⟩ := cropBuffer_childBox_props hInv hbMem hbSym hChildB hEvChild hTmpNb (hTmpRk.trans hRkEq.symm)
      exact ⟨(hCBBk c hc).trans hTmpBk, (hTmpCont c).mp ((hCBCont c).mp hc).1, by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]; exact hTmpMap c⟩
  · intro hNI hNC; obtain ⟨hNcF, hRootUnf⟩ := hNcFalseOfMut hNC
    rcases hViewSpec with ⟨hNcT, _, _⟩ | ⟨_, _, eChild, _, hEvChild, _, rfl⟩
    · rw [hNcF] at hNcT; cases hNcT
    · exact croppedView_mut_bundle hInv hInt hbSym hStEq hEdge hOffM hSlM hChildB hEvChild hNI hNC hRootUnf (hTmpRk.trans hRkEq.symm) hTmpNb
        (fun c hIn => (hTmpCont c).mpr (by rwa [← hCMapEq c])) (fun _ h => transpose_dims_mem hBaseNb hBaseRk hBijP h)
        (fun hO => transpose_nonSelfAliased hBaseNb hBaseRk hBijP ((pi.hMutBase hNI hNC).2.2.2.2.2.1 hO)) (fun _ hD => False.elim (aliasEdge_not_diag hEdge (Or.inr ⟨_, _, hEk⟩) hD))
  · intro _ _ hi _; exact absurd (List.mem_of_getElem? hi) hNotExtIn
  · intro rb cb hfrb hcb; have hNcT := (hConstExtProps rb cb hfrb hcb).1
    rcases hViewSpec with ⟨_, _, rfl⟩ | ⟨hNcF, _⟩
    · obtain ⟨hBk, hLen, hCont, hMap, _, _⟩ := aliasParent_const_props hInv pi hfrb hcb
      exact ⟨hTmpBk.trans hBk, fun _ => hLen _, fun c => (hTmpCont c).trans (by rw [hCMapEq c]; exact hCont _),
        fun c => (hTmpMap c).trans (by rw [hCMapEq c]; exact hMap _), hTmpRk.trans hRkEq.symm, fun _ => hTmpNb⟩
    · rw [hNcT] at hNcF; cases hNcF

/-- Helper: build `SimInv` after emitting a `.shiftedMakeBuffer offs inh` alias view. -/
theorem SimInv.extendAlias_shiftedMakeBuffer {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r) (hLiveNone : live n.sym = none)
    {parentSym : Var} {tr : AliasTransform} {offs : List Expr} {inh : List Bool}
    (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (hEk : tr.emitKind = .shiftedMakeBuffer offs inh)
    (pi : AliasParentInfo ctx env live st parentSym)
    {offVals : List Int} (hOffM : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    {childBox : BoxExpr} {eChild : List (Option Int × Option Int)}
    (hChildB : ctx.fp.rawBoundsAt r n.sym = some childBox)
    (hEvChild : evalPureBox ctx.opEnv.exprFns env childBox = .ok eChild)
    {elemSize : Int} (hElNN : elemSize ≥ 0)
    {rawDims : List DimVal} {atVals : List (Option Int)} {viewBuf : BufferVal}
    (hRawLen : rawDims.length = n.expr.dims.length)
    (hAtLen : atVals.length = n.expr.dims.length)
    (hRawAllD : ∀ d dv, rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.allocExtent ≥ 0 ∧
      dv.foldFactor = ((if inh.getD d false then ctx.al.effectiveDimFoldAt n.sym d else none).map (·.factor)).getD DimVal.unfolded ∧
      (inh.getD d false = true → atVals[d]? = some none) ∧
      (inh.getD d false = false → atVals[d]? = some (some (dv.min + offVals.getD d 0))))
    (hDimEq : ∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → eChild[d]? = some oi → oi = (some dv.min, some dv.max))
    (hContRaw : ∀ c : Coord, (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔ MathBuf.CoordInOptBox eChild c)
    (hBuild : buildMakeBufferVal (some (.ptr (pi.baseBuf.bufferAt atVals))) elemSize rawDims = .ok viewBuf)
    (hEmptyIfFwdPad : tr.isForward = true → tr.isPadded = true → ∀ c : Coord, st.heap.readBuf viewBuf c = none) :
    let sliceVals := List.replicate tr.outputSlice.length none
    let cMap := evalEdgeMap tr pi.parentNode.expr.dims.length offVals sliceVals
    let toRoot : Coord → Coord := fun c => pi.pToRoot (cMap c)
    let env1 := match n.uncroppedSym with
      | some u => (env.set n.sym (.buf viewBuf)).set u (.buf viewBuf)
      | none => env.set n.sym (.buf viewBuf)
    let diagOffs? := pi.pDiagOffs?.map (fun pOffs => List.zipWith (· + ·) pOffs offVals)
    let info : LiveBufInfo :=
      { rootSym := pi.rootSym, rootBacking := pi.rootBacking, allocDims := pi.allocDims,
        elemSize := elemSize, storage := pi.pStorage, rootBuf := pi.rootBuf,
        sharedBuf := viewBuf, fullBuf := viewBuf, curBuf := viewBuf,
        toRoot := toRoot, diagOffs? := diagOffs? }
    SimInv ctx r env1 (fun v => if v == n.sym then some info else live v)
      (fun v c => if v = n.sym then False else done v c) st ∧
    (∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) := by
  obtain ⟨_, hfn, _, _, _, _, _, _, ep⟩ := aliasEdge_unpack hn hEdge pi
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV; have hRkEq := hEkV.rank_eq
  obtain ⟨rn, hRnF, _, hRnNO, _⟩ := hEkV.root_internal
  have hSlM := aliasEdge_slice_allNone hEdge ep (fun _ h => by rw [hEk] at h; cases h)
  have hRootMut := aliasEdge_rootMut_of_noExt pi ep ⟨(fun _ h => by rw [hEk] at h; cases h), (fun _ _ h => by rw [hEk] at h; cases h)⟩
  have hRootNO : pi.rootSym ∉ ctx.spec.outputs := fun hOut => by
    have hO := (findNode?_basic ctx.hf hRnF).isOutput_eq; rw [hRnNO, decide_eq_true_eq.mpr (pi.hRootSym ▸ hOut)] at hO; cases hO
  have hBM := pi.hMutBase hRootMut.1 hRootMut.2
  obtain ⟨child0, hB0, _, _, hDims0, hNb0, hCM0, hBk0⟩ := shiftedMakeBuffer_any_props hElNN
    (fun d hd => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hd; have := (hRawAllD k d (by rw [List.getElem?_eq_getElem hk, hgk])).1; omega)
    (fun d hd => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hd; exact (hRawAllD k d (by rw [List.getElem?_eq_getElem hk, hgk])).2.1)
  rw [hBuild, Except.ok.injEq] at hB0; subst child0
  have hViewContIff : ∀ c, viewBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eChild c := fun c => by unfold BufferVal.ContainsCoord; rw [hDims0]; exact hContRaw c
  obtain ⟨pOffs, hpOffs, hpDiag, _⟩ := (hBM.2.2.2.2.2.2.2.2 hRootNO).2 hEkV.chain_diag
  have hOffValLen : offVals.length = pi.parentNode.expr.dims.length := by rw [(mapM_except_eq_ok_iff.mp hOffM).1.symm, ep.offsets_len, hRkEq]
  obtain ⟨hInBaseAll, _⟩ := aliasChild_cMap_in_parentBase hInv hInt hbSym hStEq hEdge pi hRootMut.1 hRootMut.2 hOffM hSlM hChildB hEvChild
  have hNonEmptyProps : viewBuf.isEmpty = false → viewBuf.backing = pi.baseBuf.backing ∧ DiagonalCoordMap viewBuf (List.zipWith (· + ·) pOffs offVals) ∧
      (∀ c, viewBuf.toAllocCoord c = pi.baseBuf.toAllocCoord (evalEdgeMap tr pi.parentNode.expr.dims.length offVals (List.replicate tr.outputSlice.length none) c)) := fun hNE => by
    obtain ⟨c0, hc0⟩ := exists_containsCoord_of_isEmpty_false hNb0 hNE; have hInBase0 := hInBaseAll c0 ((hViewContIff c0).mp hc0)
    have hBaseNE : pi.baseBuf.isEmpty = false := by cases h0 : pi.baseBuf.isEmpty with | false => rfl | true => exact absurd hInBase0 ((isEmpty_iff_no_coord hBM.2.1).mp h0 _)
    have hBaseBkNN : pi.baseBuf.backing.isNone = false := by
      have hBkEq := (pi.hBaseToRoot _ hInBase0).1
      rcases pi.hCase with ⟨pInfo, hLvP, hRS, hRB, _⟩ | ⟨j, _, hj, _, _, hEqR, _⟩ | ⟨i, _, hi, _, _, hEqR, _⟩ | ⟨pb, cb, hfpb, hcb, _, hEqR, _⟩
      · obtain ⟨_, _, _, hIR⟩ := (aliasParent_liveValid hInv pi hLvP).2.1.hRoot.toInternal (hRS.symm ▸ hRootMut.1) (hRS.symm ▸ hRootNO) (hRS.symm ▸ hRootMut.2)
        rw [hBkEq, ← hRB, hIR.rootBacking_eq]; rfl
      · exact absurd (hEqR ▸ List.mem_of_getElem? hj) hRootNO
      · exact absurd (hEqR ▸ List.mem_of_getElem? hi) hRootMut.1
      · have := hRootMut.2 pb (hEqR ▸ hfpb); rw [hcb] at this; simp at this
    have hMinInBase := hInBaseAll (rawDims.map (·.min)) ((hViewContIff _).mp fun d dv hdv => by
      rw [hDims0] at hdv; have := (hRawAllD d dv hdv).1
      have hMinLeMax : dv.min ≤ dv.max := by rcases hc0 d dv (hDims0 ▸ hdv) with _ | ⟨_, _⟩ <;> omega
      simp [List.getD_eq_getElem?_getD, List.getElem?_map, hdv]; exact Or.inr ⟨le_refl _, hMinLeMax⟩)
    obtain ⟨child1, hB1, _, hBk1, _, _, _, hDiag1, hMap1⟩ :=
      shiftedMakeBuffer_nonempty_props hBM.1 hBaseBkNN (hpDiag hBaseNE) hElNN (hRawLen.trans hRkEq) hOffValLen (hAtLen.trans hRkEq) fun d hd dv hdv => by
        have hRD := hRawAllD d dv hdv; have hdB : d < pi.baseBuf.dims.length := by have : pi.baseBuf.rank = pi.baseBuf.dims.length := rfl; omega
        have hParDimEq : pi.baseBuf.dim d = pi.baseBuf.dims[d] := by simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdB]
        have hParFold := (hBM.2.2.2.2.2.2.2.2 hRootNO).1 d pi.baseBuf.dims[d] (List.getElem?_eq_getElem hdB)
        have hEffStep := effectiveDimFoldAt_step_shifted hEdge hEk hfn (hRkEq.symm ▸ hd)
        refine ⟨hRD.1, hRD.2.1, fun hInhT => ?_, fun hInhF => ?_⟩
        · obtain ⟨fi, hEffC, hEffP, _, hFiPos⟩ := hEffStep.2 hInhT
          have hOff0 : offVals.getD d 0 = 0 := by
            have hdO : d < tr.offsets.length := by rw [ep.offsets_len, hRkEq]; exact hd
            have hGetO : tr.offsets[d]? = some (offs.getD d (.const 0)) := by rw [← hEkV.offs_eq, List.getElem?_eq_getElem (hEkV.offs_eq ▸ hdO), List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (hEkV.offs_eq ▸ hdO)]; rfl
            have hMapD := (mapM_except_eq_ok_iff.mp hOffM).2 d (offs.getD d (.const 0)) (offVals[d]'(by omega)) hGetO (List.getElem?_eq_getElem (by omega))
            rw [isConstZero_evalPureInt (hEkV.inh_zero_off d (hRkEq.symm ▸ hd) hInhT), Except.ok.injEq] at hMapD
            simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show d < offVals.length by omega), ← hMapD]
          exact ⟨by rw [hRD.2.2.1, hInhT]; simp [hEffC, hFiPos], by rw [hParDimEq, hParFold, hEffP]; exact hFiPos, hOff0, hRD.2.2.2.1 hInhT⟩
        · have hAtD : (evalEdgeMap tr pi.parentNode.expr.dims.length offVals (List.replicate tr.outputSlice.length none) (rawDims.map (·.min))).getD d 0 =
              dv.min + offVals.getD d 0 := by simp [evalEdgeMap, hEk, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd, hdv]
          exact ⟨by rw [hRD.2.2.1, hInhF]; simp [DimVal.unfolded], by rw [hParDimEq, hParFold, (hEffStep.1 hInhF).2]; simp [DimVal.unfolded],
            hRD.2.2.2.2 hInhF, by rw [hParDimEq, ← hAtD]; exact hMinInBase d pi.baseBuf.dims[d] (List.getElem?_eq_getElem hdB)⟩
    rw [hBuild, Except.ok.injEq] at hB1; subst child1; exact ⟨hBk1, hDiag1, fun c => by simpa [evalEdgeMap, hEk] using hMap1 c⟩
  apply hInv.extendAlias hn hInt hbSym hStEq hLiveNone hEdge pi hOffM hSlM viewBuf
    (pi.pDiagOffs?.map (fun pOffs => List.zipWith (· + ·) pOffs offVals)) elemSize none (fun _ _ h => by cases h)
  · exact hBk0
  · exact hCM0
  · intro c hc
    obtain ⟨hBkNE, _, hMapNE⟩ := hNonEmptyProps (by cases h0 : viewBuf.isEmpty with | false => rfl | true => exact absurd hc ((isEmpty_iff_no_coord hNb0).mp h0 c))
    exact ⟨hBkNE, hInBaseAll c ((hViewContIff c).mp hc), hMapNE c⟩
  · intro _ _
    refine ⟨by rw [BufferVal.rank, hDims0, hRawLen], hNb0, ⟨childBox, eChild, hChildB, hEvChild, hViewContIff, fun d dv lo? hi? hdv hoi => by
      rw [hDims0] at hdv; rcases Prod.mk.inj (hDimEq d dv (lo?, hi?) hdv hoi) with ⟨rfl, rfl⟩
      exact ⟨fun _ h => by simp at h; omega, fun _ h => by simp at h; omega⟩⟩, fun _ d dv hdv => ?_,
      fun hO => absurd hO hRootNO, fun _ _ => ⟨List.zipWith (· + ·) pOffs offVals, by simp [hpOffs],
        fun hNE => (hNonEmptyProps hNE).2.1, fun d dv hdv => by rw [hDims0] at hdv; exact (hRawAllD d dv hdv).1⟩⟩
    rw [hDims0] at hdv; have hEffStep := effectiveDimFoldAt_step_shifted hEdge hEk hfn (hRawLen ▸ (List.getElem?_eq_some_iff.mp hdv).1)
    rw [(hRawAllD d dv hdv).2.2.1]; cases hInh : inh.getD d false with | true => simp | false => rw [(hEffStep.1 hInh).1]; simp
  · intro _ _ hi _; exact absurd (List.mem_of_getElem? hi) hRootMut.1
  · intro rb _ hfrb hcb; have := hRootMut.2 rb hfrb; rw [hcb] at this; simp at this
  · exact hEmptyIfFwdPad

end

end Slinky.Builder
