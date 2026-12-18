/-
Outer heap-access specification (`OuterAccessSpec`), loop-scope DAG convexity (`scope_dag_convex`,
`scope_dep_topIdx_le`), alias-tree shape & coordinate injectivity (`written_buf_isMutableRoot`,
`chain_all_bwd_of_write`, `chainMapRel_inj`), and footprint/access extraction for `.callStmt` and
`.copyStmt` steps.
-/

module

public import Slinky.Builder.Concurrency.OracleEnv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `OuterAccessSpec` & `StageTag` Uniqueness -/

/-- Certified specification of an outer (`idOpt.id < oc.N₀`) heap read or write performed by worker
    `w` during a `.callStmt` or `.copyStmt` step at reference heap `hRef`. -/
structure OuterAccessSpec (oc : OracleLoopCtx) (w : Nat) (envRawRoot : Env)
    (idOpt : AllocId) (key : Coord) (hRef : Heap) : Type where
  rCur : LoopRef
  hr1 : 1 ≤ rCur
  hrLt : rCur < oc.ctx.spec.loops.size
  hAncRoot : oc.ctx.spec.loops.Ancestor oc.rRoot rCur
  sf : SanitizedFunc
  hSfMem : sf ∈ oc.ctx.ap.sanFuncs
  hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur
  envRaw : Env
  hFoldInt : FoldIntEnv oc.ctx.fp rCur envRaw
  hAg0 : ∀ v, OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0 v → envRaw v = oc.ctx.sanEnv v
  hAncLV : AncLoopEnvOk oc.ctx.spec oc.ctx.fp oc.ctx.opEnv.exprFns rCur envRaw
  hAgRoot : ∀ v, OkVarAtFoldScope oc.ctx.fp oc.rRoot v → envRaw v = envRawRoot v
  hRootCrops : RootCropsEvalOk oc envRawRoot rCur []
  hOwnedRaw : OwnedRawEvalOk oc rCur [] envRaw
  tag? : Option (StageTag oc)
  hTagF : StageTagFuncOk oc rCur tag? sf.orig.id
  bufSym : Var
  bufExpr : BufferExpr
  hFindBuf : oc.ctx.spec.findBuffer? bufSym = some bufExpr
  coord : Coord
  isWrite : Bool
  idRaw : AllocId
  rootBufRaw : BufferVal
  toRootF : Coord → Coord
  hφ : oc.φ idOpt = some idRaw
  hRootInfo : OuterRootInfo oc.ctx oc.live oc.stRaw (oc.ctx.al.forest.findRoot bufSym) idRaw rootBufRaw
  hChain : ChainMapRel oc.ctx bufSym (oc.ctx.al.forest.findRoot bufSym) toRootF
  hRootCont : rootBufRaw.ContainsCoord (toRootF coord)
  hKey : ∃ aOpt, hRef.get? idOpt = some aOpt ∧ foldCoord aOpt.dims (rootBufRaw.toAllocCoord (toRootF coord)) = key
  hWriteProps : isWrite = true →
    (∃ o ∈ sf.orig.outputs, o.buffer = bufSym) ∧
    (∀ copyOp isPadded, sf.orig.kind = .copy copyOp isPadded →
      ∃ o sinp idx outCropBox sliceVals,
        sf.orig.outputs = [o] ∧ o.buffer = bufSym ∧
        sf.inputs[idx]? = some sinp ∧
        (isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false) ∧
        evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok outCropBox ∧
        MathBuf.CoordInOptBox outCropBox coord ∧
        evalOptIntExprList oc.ctx.opEnv.exprFns (fun _ => false) oc.ctx.sanEnv {} sinp.outputSlice = .ok (sliceVals, {}) ∧
        (∀ d v, sliceVals[d]? = some (some v) → coord.getD d 0 = v)) ∧
    (∃ curBox eCurBox, oc.ctx.fp.curBoundsAt rCur bufSym = some curBox ∧
      evalPureBox oc.ctx.opEnv.exprFns envRaw curBox = .ok eCurBox ∧
      MathBuf.CoordInOptBox eCurBox coord)
  hReadProps : isWrite = false →
    (∃ inp ∈ sf.orig.inputs, inp.buffer = bufSym) ∧
    (IsMutableRoot oc.ctx bufSym → bufSym ∉ oc.ctx.spec.inputs → bufExpr.constant.isNone = true →
      ∀ prod, oc.ctx.spec.findProducer? bufSym = some prod →
        ∀ rAnc, oc.ctx.spec.loops.Ancestor rAnc rCur →
          oc.ctx.spec.loops.Ancestor rAnc (oc.ctx.ap.resolved.computeAt prod.id) →
          ∀ inBox eIn, oc.ctx.fp.rawBoundsAt rAnc bufSym = some inBox →
            evalPureBox oc.ctx.opEnv.exprFns envRaw inBox = .ok eIn →
            MathBuf.CoordInOptBox eIn coord)

/-- A Mode-2 `StageTag` matching `(rCur, fid)` identifies the exact `scopeItemOf` at `oc.rRoot`. -/
theorem stageTagMatchesFunc_scopeItemOf {oc : OracleLoopCtx} {rCur : LoopRef} {fid : FuncId}
    {tag : StageTag oc} (hrLt : rCur < oc.ctx.spec.loops.size)
    (hMatch : StageTagMatchesFunc oc rCur tag.it fid) :
    scopeItemOf oc.ctx.spec.loops oc.rRoot rCur fid = some tag.it ∧
    idxOf? (oc.ctx.ap.resolved.scopeItems oc.rRoot) tag.it = some tag.topIdx := by
  have hv := oc.ctx.ha.resolved_valid
  have hItMem := List.mem_of_getElem? tag.hAt
  have hSnd := hv.scopeItems_sound oc.rRoot oc.hRootLt tag.it hItMem
  have hIdx : idxOf? (oc.ctx.ap.resolved.scopeItems oc.rRoot) tag.it = some tag.topIdx := by
    have hNd := hv.scopeItems_nodup oc.rRoot oc.hRootLt
    exact idxOf?_eq_some_of_nodup hNd tag.hAt
  refine ⟨?_, hIdx⟩
  cases hIt : tag.it with
  | directFunc fid0 =>
    rw [hIt] at hMatch; rcases hMatch with ⟨rfl, rfl⟩
    simp [scopeItemOf]
  | childLoop c =>
    rw [hIt] at hMatch hSnd
    obtain ⟨hc1, hcLt, hParC⟩ := hSnd
    have hNe : oc.rRoot ≠ rCur := fun hEq => by
      subst hEq
      have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
      have hLe := LoopNest.Ancestor_le hv.tree_wf oc.hRootLt hMatch
      exact Nat.not_lt_of_le hLe (hParC ▸ hParLt)
    have hAncR : oc.ctx.spec.loops.Ancestor oc.rRoot rCur :=
      .trans (hParC ▸ .step (Nat.ne_of_gt hc1) (.refl (oc.ctx.spec.loops.parentOf c))) hMatch
    obtain ⟨c', hc', hc'0, _, hc'Par, hc'Anc⟩ := LoopNest.directChildOf_exists hv.tree_wf hrLt hNe hAncR
    have hEqC : c' = c := LoopNest.directChildOf_unique hv.tree_wf hrLt hc'0 hc'Par hc'Anc (Nat.ne_of_gt hc1) hParC hMatch
    simp [scopeItemOf, beq_false_of_ne hNe.symm, hc', hEqC]

/-- Two `StageTag`s matching the same `(rCur, fid)` have the exact same `topIdx`. -/
theorem stageTagMatchesFunc_unique_topIdx {oc : OracleLoopCtx} {rCur : LoopRef} {fid : FuncId}
    {tag₁ tag₂ : StageTag oc} (hrLt : rCur < oc.ctx.spec.loops.size)
    (h1 : StageTagMatchesFunc oc rCur tag₁.it fid)
    (h2 : StageTagMatchesFunc oc rCur tag₂.it fid) :
    tag₁.topIdx = tag₂.topIdx := by
  obtain ⟨hS1, hI1⟩ := stageTagMatchesFunc_scopeItemOf hrLt h1
  obtain ⟨hS2, hI2⟩ := stageTagMatchesFunc_scopeItemOf hrLt h2
  have hItEq : tag₁.it = tag₂.it := Option.some.inj (hS1.symm.trans hS2)
  exact Option.some.inj ((hItEq ▸ hI1).symm.trans hI2)

/-! ### Section 2: Loop-Scope DAG Convexity & Topological Ordering (`execPath`) -/

/-- Strict lexicographic ordering on `List Nat`. -/
inductive ListLexLt : List Nat → List Nat → Prop where
  | head_lt {a b : Nat} {xs ys : List Nat} : a < b → ListLexLt (a :: xs) (b :: ys)
  | cons_eq {a : Nat} {xs ys : List Nat} : ListLexLt xs ys → ListLexLt (a :: xs) (a :: ys)

/-- Reflexive-transitive closure of `ListLexLt`. -/
def ListLexLe (xs ys : List Nat) : Prop := xs = ys ∨ ListLexLt xs ys

theorem listLexLt_trans {xs ys zs : List Nat} (h1 : ListLexLt xs ys) (h2 : ListLexLt ys zs) :
    ListLexLt xs zs := by
  induction h1 generalizing zs with
  | head_lt hlt =>
    cases h2 with
    | head_lt hlt2 => exact .head_lt (Nat.lt_trans hlt hlt2)
    | cons_eq _ => exact .head_lt hlt
  | cons_eq _ ih =>
    cases h2 with
    | head_lt hlt2 => exact .head_lt hlt2
    | cons_eq h2' => exact .cons_eq (ih h2')

theorem listLexLe_trans {xs ys zs : List Nat} (h1 : ListLexLe xs ys) (h2 : ListLexLe ys zs) :
    ListLexLe xs zs := by
  rcases h1 with rfl | h1
  · exact h2
  · rcases h2 with rfl | h2
    · exact .inr h1
    · exact .inr (listLexLt_trans h1 h2)

theorem listLexLt_append_head {p xs ys : List Nat} {a b : Nat} (h : a < b) :
    ListLexLt (p ++ a :: xs) (p ++ b :: ys) := by
  induction p with
  | nil => exact .head_lt h
  | cons x rest ih => exact .cons_eq ih

theorem listLexLe_sandwich_prefix : ∀ {p xs ys zs : List Nat},
    p <+: xs → p <+: zs → ListLexLe xs ys → ListLexLe ys zs → p <+: ys
  | [], _, _, _, _, _, _, _ => List.nil_prefix
  | a :: p', xs, ys, zs, ⟨tx, htx⟩, ⟨tz, htz⟩, hxy, hyz => by
    subst htx; subst htz
    cases ys with
    | nil =>
      rcases hxy with h | h <;> cases h
    | cons b ys' =>
      have hab : a ≤ b := by
        rcases hxy with h | h
        · exact Nat.le_of_eq (List.cons.inj h).1
        · cases h with | head_lt hlt => exact Nat.le_of_lt hlt | cons_eq _ => exact le_rfl
      have hba : b ≤ a := by
        rcases hyz with h | h
        · exact Nat.le_of_eq (List.cons.inj h).1
        · cases h with | head_lt hlt => exact Nat.le_of_lt hlt | cons_eq _ => exact le_rfl
      have hEq : a = b := Nat.le_antisymm hab hba
      subst hEq
      have hxy' : ListLexLe (p' ++ tx) ys' := by
        rcases hxy with h | h
        · exact .inl (List.cons.inj h).2
        · cases h with | head_lt hlt => omega | cons_eq h' => exact .inr h'
      have hyz' : ListLexLe ys' (p' ++ tz) := by
        rcases hyz with h | h
        · exact .inl (List.cons.inj h).2
        · cases h with | head_lt hlt => omega | cons_eq h' => exact .inr h'
      obtain ⟨ty, hty⟩ := listLexLe_sandwich_prefix ⟨tx, rfl⟩ ⟨tz, rfl⟩ hxy' hyz'
      exact ⟨ty, by simp [hty]⟩

theorem listLexLe_prefix_idx_le : ∀ {p xs ys : List Nat} {a b : Nat},
    p ++ [a] <+: xs → p ++ [b] <+: ys → ListLexLe xs ys → a ≤ b
  | [], xs, ys, a, b, ⟨tx, htx⟩, ⟨tz, htz⟩, hle => by
    subst htx; subst htz; simp only [List.nil_append, List.cons_append] at hle
    rcases hle with h | h
    · exact Nat.le_of_eq (List.cons.inj h).1
    · cases h with | head_lt hlt => exact Nat.le_of_lt hlt | cons_eq _ => exact le_rfl
  | x :: p', xs, ys, a, b, ⟨tx, htx⟩, ⟨tz, htz⟩, hle => by
    subst htx; subst htz; simp only [List.cons_append, List.append_assoc] at hle
    have hle' : ListLexLe (p' ++ a :: tx) (p' ++ b :: tz) := by
      rcases hle with h | h
      · exact .inl (List.cons.inj h).2
      · cases h with | head_lt hlt => omega | cons_eq h' => exact .inr h'
    exact listLexLe_prefix_idx_le (p := p') ⟨tx, by simp⟩ ⟨tz, by simp⟩ hle'

/-- Path of `scopeItems` indices from root `0` down to loop scope `r`. -/
def loopPathFuel (spec : PipelineSpec) (sched : ResolvedSchedule) : Nat → LoopRef → List Nat
  | 0, _ => []
  | fuel + 1, r =>
    if r == 0 then []
    else
      let p := spec.loops.parentOf r
      loopPathFuel spec sched fuel p ++ [(idxOf? (sched.scopeItems p) (.childLoop r)).getD 0]

def loopPath (spec : PipelineSpec) (sched : ResolvedSchedule) (r : LoopRef) : List Nat :=
  loopPathFuel spec sched r r

/-- Full lexicographic execution path of a `Func` from root `0` down to its `directFunc` item. -/
def execPath (spec : PipelineSpec) (sched : ResolvedSchedule) (f : Func) : List Nat :=
  let c := sched.computeAt f.id
  loopPath spec sched c ++ [(idxOf? (sched.scopeItems c) (.directFunc f.id)).getD 0]

private theorem loopPathFuel_indep {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hwf : spec.loops.TreeWellFormed) :
    ∀ {f₁ f₂ r : Nat}, r < spec.loops.size → r ≤ f₁ → r ≤ f₂ →
      loopPathFuel spec sched f₁ r = loopPathFuel spec sched f₂ r
  | 0, _, r, _, h1, _ => by
    have hr0 : r = 0 := Nat.le_zero.mp h1
    subst hr0; cases ‹Nat› <;> rfl
  | _ + 1, 0, r, _, _, h2 => by
    have hr0 : r = 0 := Nat.le_zero.mp h2
    subst hr0; rfl
  | f₁ + 1, f₂ + 1, r, hrLt, h1, h2 => by
    by_cases hr0 : r = 0
    · subst hr0; rfl
    · simp only [loopPathFuel, beq_false_of_ne hr0, Bool.false_eq_true, ↓reduceIte]
      have hParLt : spec.loops.parentOf r < r := LoopNest.parentOf_lt hwf hr0 hrLt
      rw [loopPathFuel_indep hwf (Nat.lt_trans hParLt hrLt) (Nat.lt_succ_iff.mp (Nat.lt_of_lt_of_le hParLt h1))
        (Nat.lt_succ_iff.mp (Nat.lt_of_lt_of_le hParLt h2))]

private theorem loopPath_step {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hwf : spec.loops.TreeWellFormed) {r : Nat} (hr0 : r ≠ 0) (hrLt : r < spec.loops.size) :
    loopPath spec sched r =
      loopPath spec sched (spec.loops.parentOf r) ++
        [(idxOf? (sched.scopeItems (spec.loops.parentOf r)) (.childLoop r)).getD 0] := by
  have hParLt : spec.loops.parentOf r < r := LoopNest.parentOf_lt hwf hr0 hrLt
  obtain ⟨k, rfl⟩ : ∃ k, r = k + 1 := ⟨r - 1, by omega⟩
  unfold loopPath; simp only [loopPathFuel, beq_false_of_ne hr0, Bool.false_eq_true, ↓reduceIte]
  rw [loopPathFuel_indep hwf (Nat.lt_trans hParLt hrLt) (Nat.lt_succ_iff.mp hParLt) le_rfl]

theorem loopPath_prefix_of_anc {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hwf : spec.loops.TreeWellFormed) {a r : LoopRef} (hrLt : r < spec.loops.size)
    (hAnc : spec.loops.Ancestor a r) :
    loopPath spec sched a <+: loopPath spec sched r := by
  induction r using Nat.strong_induction_on with
  | ind r ih =>
    by_cases hEq : a = r
    · subst hEq; exact List.prefix_refl _
    · obtain ⟨hr0, hAncP⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hAnc
      have hParLt := LoopNest.parentOf_lt hwf hr0 hrLt
      rw [loopPath_step hwf hr0 hrLt]
      exact (ih _ hParLt (Nat.lt_trans hParLt hrLt) hAncP).trans (List.prefix_append _ _)

theorem execPath_prefix_of_anc_item {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {a : LoopRef} {f : Func} {it : ScopeItem} {idx : Nat}
    (hfMem : f ∈ spec.funcs) (hAnc : spec.loops.Ancestor a (sched.computeAt f.id))
    (hItem : scopeItemOf spec.loops a (sched.computeAt f.id) f.id = some it)
    (hIdx : idxOf? (sched.scopeItems a) it = some idx) :
    loopPath spec sched a ++ [idx] <+: execPath spec sched f := by
  have hCompLt := (hv.func_scopes_valid f hfMem).2.1
  by_cases hEq : a = sched.computeAt f.id
  · subst hEq; simp only [scopeItemOf, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hItem
    subst it; unfold execPath; dsimp only; rw [hIdx]; exact List.prefix_refl _
  · simp only [scopeItemOf, beq_false_of_ne (Ne.symm hEq), Bool.false_eq_true, ↓reduceIte] at hItem
    cases hDC : spec.loops.directChildOf a (sched.computeAt f.id) with
    | none => rw [hDC] at hItem; cases hItem
    | some c =>
      rw [hDC, Option.map_some, Option.some.injEq] at hItem; subst it
      obtain ⟨hc0, hcLt, hParC, hCAnc⟩ := LoopNest.directChildOf_spec hv.tree_wf hCompLt hDC
      have hStep := loopPath_step (sched := sched) hv.tree_wf hc0 hcLt
      rw [hParC, hIdx] at hStep
      have hPref := loopPath_prefix_of_anc (sched := sched) hv.tree_wf hCompLt hCAnc
      rw [hStep] at hPref
      exact hPref.trans (List.prefix_append _ _)

private theorem loopPath_prefix_imp_anc {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r : LoopRef} {f : Func}
    (hrLt : r < spec.loops.size) (hfMem : f ∈ spec.funcs)
    (hPref : loopPath spec sched r <+: execPath spec sched f) :
    spec.loops.Ancestor r (sched.computeAt f.id) := by
  induction r using Nat.strong_induction_on with
  | ind r ih =>
    by_cases hr0 : r = 0
    · subst hr0; exact loopNest_ancestor_zero hv.tree_wf (hv.func_scopes_valid f hfMem).2.1
    · have hParLt := LoopNest.parentOf_lt hv.tree_wf hr0 hrLt
      have hParSz := Nat.lt_trans hParLt hrLt
      have hStep := loopPath_step (sched := sched) hv.tree_wf hr0 hrLt
      have hParAnc : spec.loops.Ancestor (spec.loops.parentOf r) (sched.computeAt f.id) :=
        ih _ hParLt hParSz ((List.prefix_append _ _).trans (hStep ▸ hPref))
      have hChildMem : ScopeItem.childLoop r ∈ sched.scopeItems (spec.loops.parentOf r) :=
        (hv.scopeItems_childLoop_iff _ hParSz r (Nat.pos_of_ne_zero hr0) hrLt).mpr rfl
      obtain ⟨idxR, hIdxR, hAtR⟩ := idxOf?_some_of_mem hChildMem
      rw [hIdxR, Option.getD_some] at hStep
      have hCompLt := (hv.func_scopes_valid f hfMem).2.1
      by_cases hParEq : spec.loops.parentOf r = sched.computeAt f.id
      · have hDirMem : ScopeItem.directFunc f.id ∈ sched.scopeItems (spec.loops.parentOf r) :=
          (hv.scopeItems_directFunc_iff _ hParSz f hfMem).mpr hParEq.symm
        obtain ⟨idxF, hIdxF, hAtF⟩ := idxOf?_some_of_mem hDirMem
        have hFPref : loopPath spec sched (spec.loops.parentOf r) ++ [idxF] <+: execPath spec sched f :=
          execPath_prefix_of_anc_item hv hfMem hParAnc (by simp [scopeItemOf, hParEq]) hIdxF
        have hRPref : loopPath spec sched (spec.loops.parentOf r) ++ [idxR] <+: execPath spec sched f :=
          hStep ▸ hPref
        obtain ⟨t1, ht1⟩ := hFPref; obtain ⟨t2, ht2⟩ := hRPref
        have hEqIdx : idxF = idxR := by
          simp only [List.append_assoc, List.singleton_append] at ht1 ht2
          exact (List.cons.inj (List.append_cancel_left (ht1.trans ht2.symm))).1
        subst hEqIdx
        have hItEq := Option.some.inj (hAtF.symm.trans hAtR); cases hItEq
      · obtain ⟨c, hcDC, hc0, hcLt, hParC, hCAnc⟩ :=
          LoopNest.directChildOf_exists hv.tree_wf hCompLt hParEq hParAnc
        have hCMem : ScopeItem.childLoop c ∈ sched.scopeItems (spec.loops.parentOf r) :=
          (hv.scopeItems_childLoop_iff _ hParSz c (Nat.pos_of_ne_zero hc0) hcLt).mpr hParC
        obtain ⟨idxC, hIdxC, hAtC⟩ := idxOf?_some_of_mem hCMem
        have hCPref : loopPath spec sched (spec.loops.parentOf r) ++ [idxC] <+: execPath spec sched f :=
          execPath_prefix_of_anc_item hv hfMem hParAnc
            (by simp [scopeItemOf, beq_false_of_ne (Ne.symm hParEq), hcDC]) hIdxC
        have hRPref : loopPath spec sched (spec.loops.parentOf r) ++ [idxR] <+: execPath spec sched f :=
          hStep ▸ hPref
        obtain ⟨t1, ht1⟩ := hCPref; obtain ⟨t2, ht2⟩ := hRPref
        have hEqIdx : idxC = idxR := by
          simp only [List.append_assoc, List.singleton_append] at ht1 ht2
          exact (List.cons.inj (List.append_cancel_left (ht1.trans ht2.symm))).1
        subst hEqIdx
        have hCEq : c = r := ScopeItem.childLoop.inj (Option.some.inj (hAtC.symm.trans hAtR))
        exact hCEq ▸ hCAnc

/-- Single DAG edge `f₁ → f₂` strictly increases `execPath` in lexicographic order. -/
theorem execPath_dep_lt {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {f₁ f₂ : Func}
    (hf1 : f₁ ∈ spec.funcs) (hf2 : f₂ ∈ spec.funcs)
    (hDep : ∃ inp ∈ f₂.inputs, spec.findProducer? inp.buffer = some f₁) :
    ListLexLt (execPath spec sched f₁) (execPath spec sched f₂) := by
  have hLt1 := (hv.func_scopes_valid f₁ hf1).2.1
  have hLt2 := (hv.func_scopes_valid f₂ hf2).2.1
  have hNeId : f₁.id ≠ f₂.id := fun hEq => by
    obtain ⟨i₂, i₁, hi2, hi1, hlt⟩ := hv.order_dep f₁ hf1 f₂ hf2 hDep
    rw [hEq, hi2, Option.some.injEq] at hi1; omega
  -- Walk down from root `0` to the deepest common ancestor of `computeAt f₁.id` and `computeAt f₂.id`.
  suffices ∀ n, ∀ a < spec.loops.size, spec.loops.size - a ≤ n →
      spec.loops.Ancestor a (sched.computeAt f₁.id) →
      spec.loops.Ancestor a (sched.computeAt f₂.id) →
      ListLexLt (execPath spec sched f₁) (execPath spec sched f₂) from
    this spec.loops.size 0 (by unfold LoopNest.size; omega) (Nat.sub_le _ _)
      (loopNest_ancestor_zero hv.tree_wf hLt1) (loopNest_ancestor_zero hv.tree_wf hLt2)
  intro n; induction n with
  | zero => intro a ha hle; omega
  | succ n' ih =>
    intro a ha hle hA1 hA2
    have hItemOf : ∀ (f : Func), f ∈ spec.funcs → spec.loops.Ancestor a (sched.computeAt f.id) →
        ∃ it, scopeItemOf spec.loops a (sched.computeAt f.id) f.id = some it := fun f hf hAf => by
      by_cases hEq : a = sched.computeAt f.id
      · exact ⟨.directFunc f.id, by simp [scopeItemOf, hEq]⟩
      · obtain ⟨c, hc, _⟩ := LoopNest.directChildOf_exists hv.tree_wf (hv.func_scopes_valid f hf).2.1 hEq hAf
        exact ⟨.childLoop c, by simp [scopeItemOf, beq_false_of_ne (Ne.symm hEq), hc]⟩
    obtain ⟨it1, hIt1⟩ := hItemOf f₁ hf1 hA1
    obtain ⟨it2, hIt2⟩ := hItemOf f₂ hf2 hA2
    by_cases hSame : it1 = it2
    · subst hSame
      cases it1 with
      | directFunc fid =>
        have h1 : f₁.id = fid := by
          unfold scopeItemOf at hIt1; split at hIt1
          · exact ScopeItem.directFunc.inj (Option.some.inj hIt1)
          · cases hD : spec.loops.directChildOf a (sched.computeAt f₁.id) <;> simp [hD] at hIt1
        have h2 : f₂.id = fid := by
          unfold scopeItemOf at hIt2; split at hIt2
          · exact ScopeItem.directFunc.inj (Option.some.inj hIt2)
          · cases hD : spec.loops.directChildOf a (sched.computeAt f₂.id) <;> simp [hD] at hIt2
        exact absurd (h1.trans h2.symm) hNeId
      | childLoop c =>
        have hDC1 : spec.loops.directChildOf a (sched.computeAt f₁.id) = some c := by
          unfold scopeItemOf at hIt1; split at hIt1
          · cases hIt1
          · cases hD : spec.loops.directChildOf a (sched.computeAt f₁.id) with
            | none => rw [hD] at hIt1; cases hIt1
            | some c' => rw [hD] at hIt1; exact congrArg some (ScopeItem.childLoop.inj (Option.some.inj hIt1))
        have hDC2 : spec.loops.directChildOf a (sched.computeAt f₂.id) = some c := by
          unfold scopeItemOf at hIt2; split at hIt2
          · cases hIt2
          · cases hD : spec.loops.directChildOf a (sched.computeAt f₂.id) with
            | none => rw [hD] at hIt2; cases hIt2
            | some c' => rw [hD] at hIt2; exact congrArg some (ScopeItem.childLoop.inj (Option.some.inj hIt2))
        obtain ⟨hc0, hcLt, hParC, hC1⟩ := LoopNest.directChildOf_spec hv.tree_wf hLt1 hDC1
        obtain ⟨_, _, _, hC2⟩ := LoopNest.directChildOf_spec hv.tree_wf hLt2 hDC2
        have hALtC : a < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf hc0 hcLt
        exact ih c hcLt (by omega) hC1 hC2
    · obtain ⟨idx1, idx2, hI1, hI2, hLt⟩ := hv.scopeItems_dep a ha f₁ hf1 f₂ hf2 hDep hA1 hA2 it1 it2 hIt1 hIt2 hSame
      obtain ⟨t1, ht1⟩ := execPath_prefix_of_anc_item hv hf1 hA1 hIt1 hI1
      obtain ⟨t2, ht2⟩ := execPath_prefix_of_anc_item hv hf2 hA2 hIt2 hI2
      rw [← ht1, ← ht2]; simp only [List.append_assoc, List.singleton_append]
      exact listLexLt_append_head hLt

/-- Reflexive-transitive producer→consumer dependency reachability in `spec.funcs`. -/
inductive FuncDepPath (spec : PipelineSpec) : Func → Func → Prop where
  | refl (f : Func) : f ∈ spec.funcs → FuncDepPath spec f f
  | step {f₁ f₂ f₃ : Func} :
      f₁ ∈ spec.funcs → f₂ ∈ spec.funcs →
      (∃ inp ∈ f₂.inputs, spec.findProducer? inp.buffer = some f₁) →
      FuncDepPath spec f₂ f₃ → FuncDepPath spec f₁ f₃

theorem funcDepPath_trans {spec : PipelineSpec} {f₁ f₂ f₃ : Func}
    (h12 : FuncDepPath spec f₁ f₂) (h23 : FuncDepPath spec f₂ f₃) : FuncDepPath spec f₁ f₃ := by
  induction h12 with
  | refl _ _ => exact h23
  | step hf1 hf2 hDep _ ih => exact .step hf1 hf2 hDep (ih h23)

theorem funcDepPath_execPath_le {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {f₁ f₂ : Func} (h : FuncDepPath spec f₁ f₂) :
    ListLexLe (execPath spec sched f₁) (execPath spec sched f₂) := by
  induction h with
  | refl _ _ => exact .inl rfl
  | step hf1 hf2 hDep _ ih => exact listLexLe_trans (.inr (execPath_dep_lt hv hf1 hf2 hDep)) ih

/-- **Loop-scope DAG convexity**: if `f₁ →* f₂ →* f₃` and `f₁`, `f₃` run inside scope `r`,
    then `f₂` MUST ALSO run inside scope `r`. -/
theorem scope_dag_convex {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r : LoopRef} (hrLt : r < spec.loops.size)
    {f₁ f₂ f₃ : Func} (hf1 : f₁ ∈ spec.funcs) (hf2 : f₂ ∈ spec.funcs) (hf3 : f₃ ∈ spec.funcs)
    (h12 : FuncDepPath spec f₁ f₂) (h23 : FuncDepPath spec f₂ f₃)
    (hA1 : spec.loops.Ancestor r (sched.computeAt f₁.id))
    (hA3 : spec.loops.Ancestor r (sched.computeAt f₃.id)) :
    spec.loops.Ancestor r (sched.computeAt f₂.id) := by
  have hP1 : loopPath spec sched r <+: execPath spec sched f₁ :=
    (loopPath_prefix_of_anc hv.tree_wf (hv.func_scopes_valid f₁ hf1).2.1 hA1).trans (List.prefix_append _ _)
  have hP3 : loopPath spec sched r <+: execPath spec sched f₃ :=
    (loopPath_prefix_of_anc hv.tree_wf (hv.func_scopes_valid f₃ hf3).2.1 hA3).trans (List.prefix_append _ _)
  have hP2 := listLexLe_sandwich_prefix hP1 hP3
    (funcDepPath_execPath_le hv h12) (funcDepPath_execPath_le hv h23)
  exact loopPath_prefix_imp_anc hv hrLt hf2 hP2

/-- **Topological ordering of `StageTag.topIdx`**: if `f₁ →* f₂` and both run inside `oc.rRoot`
    matching Mode-2 stage tags `tag₁`, `tag₂`, then `tag₁.topIdx ≤ tag₂.topIdx`. -/
theorem scope_dep_topIdx_le {oc : OracleLoopCtx} {f₁ f₂ : Func} {tag₁ tag₂ : StageTag oc}
    (hf1 : f₁ ∈ oc.ctx.spec.funcs) (hf2 : f₂ ∈ oc.ctx.spec.funcs)
    (hDep : FuncDepPath oc.ctx.spec f₁ f₂)
    (hA1 : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt f₁.id))
    (hA2 : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt f₂.id))
    (hM1 : StageTagMatchesFunc oc (oc.ctx.ap.resolved.computeAt f₁.id) tag₁.it f₁.id)
    (hM2 : StageTagMatchesFunc oc (oc.ctx.ap.resolved.computeAt f₂.id) tag₂.it f₂.id) :
    tag₁.topIdx ≤ tag₂.topIdx := by
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨hS1, hI1⟩ := stageTagMatchesFunc_scopeItemOf (hv.func_scopes_valid f₁ hf1).2.1 hM1
  obtain ⟨hS2, hI2⟩ := stageTagMatchesFunc_scopeItemOf (hv.func_scopes_valid f₂ hf2).2.1 hM2
  exact listLexLe_prefix_idx_le
    (execPath_prefix_of_anc_item hv hf1 hA1 hS1 hI1)
    (execPath_prefix_of_anc_item hv hf2 hA2 hS2 hI2)
    (funcDepPath_execPath_le hv hDep)

/-! ### Section 3: Alias-Tree Shape Theorem & Static Edge-Map Injectivity -/

/-- Any buffer written by an executed `.callStmt` or `.copyStmt` has a mutable alias root. -/
theorem written_buf_isMutableRoot {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w envRawRoot idOpt key hRef) (hW : acc.isWrite = true) :
    IsMutableRoot oc.ctx acc.bufSym := by
  have hv := oc.ctx.ha.resolved_valid
  have hSfP := oc.ctx.ha.sanFuncs_props acc.sf acc.hSfMem
  obtain ⟨⟨o, hoM, hoEq⟩, hCopyW, _⟩ := acc.hWriteProps hW
  have hNotIn : acc.bufSym ∉ oc.ctx.spec.inputs := fun hIn =>
    let ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
    hNP acc.sf.orig hSfP.orig_mem o hoM hoEq
  have hNotConst : acc.bufExpr.constant.isNone = true := by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp acc.hFindBuf
    cases hcb : acc.bufExpr.constant with
    | none => rfl
    | some _ =>
      exact absurd (hoEq.trans hbM.2.symm)
        ((hv.buffers_disjoint_args_lets acc.bufExpr hbM.1).2.2 (by simp [hcb]) acc.sf.orig hSfP.orig_mem o hoM)
  have hProd : oc.ctx.spec.findProducer? acc.bufSym = some acc.sf.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, hoM, hoEq⟩
  cases hk : acc.sf.orig.kind with
  | call _ _ _ =>
    by_cases hOut : acc.bufSym ∈ oc.ctx.spec.outputs
    · exact oc.ctx.isMutableRoot_of_extOut hOut
    · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp acc.hFindBuf
      have hInt : IsInternalBuf oc.ctx.spec acc.bufExpr :=
        ⟨hbM.1, hbM.2 ▸ hNotIn, hbM.2 ▸ hOut, hNotConst, by simp [hbM.2, hProd]⟩
      have hNotElim : oc.ctx.al.isEliminatedProducer acc.bufSym = false := by
        unfold AliasedPipeline.isEliminatedProducer AliasedPipeline.spec AliasedPipeline.isEliminatedCopyFunc
        rw [oc.ctx.ha.spec_eq, hProd]; simp [hk]
      exact hbM.2 ▸ oc.ctx.root_mutable_of_not_elim hInt (hbM.2.symm ▸ hNotElim)
  | copy copyOp isPadded =>
    obtain ⟨o', sinp, idx, _, _, hOuts, hOBuf, hInp, hNotElim, _⟩ := hCopyW copyOp isPadded hk
    exact hOBuf ▸ isMutableRoot_of_copyEdge acc.hSfMem hk hOuts hInp hNotElim

/-- A backward alias edge can NEVER have a forward parent edge (Shape Theorem step). -/
theorem bwd_parent_not_fwd {ctx : SimCtx} {u v p : Var} {trU trV : AliasTransform}
    (hU : (u, v, trU) ∈ ctx.al.forest.parentOf)
    (hV : (v, p, trV) ∈ ctx.al.forest.parentOf)
    (hBwd : trU.isForward = false) :
    trV.isForward = false := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, sfU, sinpU, oU, _, _, hSfU, hOutU, hInpU, epU⟩ := (ctx.hal.edges_valid u v trU hU).unpack
  obtain ⟨_, _, sfV, sinpV, oV, _, _, hSfV, hOutV, hInpV, epV⟩ := (ctx.hal.edges_valid v p trV hV).unpack
  cases hFwdV : trV.isForward with
  | false => rfl
  | true =>
    exfalso
    cases hPadV : trV.isPadded with
    | true =>
      exact (epV.paddedProps hPadV).fwd_child_noChildren hFwdV u v trU hU rfl
    | false =>
      have hProdU : ctx.spec.findProducer? v = some sfU.orig :=
        (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
          ⟨(ctx.ha.sanFuncs_props sfU (List.mem_of_find?_eq_some hSfU)).orig_mem, oU, by simp [hOutU], epU.bwd_out_buf hBwd⟩
      have hProdV : ctx.spec.findProducer? v = some sfV.orig :=
        (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
          ⟨(ctx.ha.sanFuncs_props sfV (List.mem_of_find?_eq_some hSfV)).orig_mem, oV, by simp [hOutV], epV.fwd_out_buf hFwdV⟩
      have hOrigEq : sfU.orig = sfV.orig := Option.some.inj (hProdU.symm.trans hProdV)
      have hIdV : sfV.orig.id = trV.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == trV.copyFunc) hSfV)
      have hSfEq : sfV = sfU := findSanFunc?_eq_of_mem ctx.ha (List.mem_of_find?_eq_some hSfU)
        (by rw [congrArg Func.id hOrigEq, hIdV]; exact hSfV)
      subst sfV
      have hNM := epV.fwd_notMulti hFwdV
      rw [epV.unpadded_isMulti hPadV, decide_eq_false_iff_not] at hNM
      have hLtU := (List.getElem?_eq_some_iff.mp hInpU).1
      have hLtV := (List.getElem?_eq_some_iff.mp hInpV).1
      have hIdxEq : trU.inputIdx = trV.inputIdx := by omega
      rw [hIdxEq, hInpV, Option.some.injEq] at hInpU; subst sinpV
      have hUP : u = p := (epU.bwd_sinp_buf hBwd).symm.trans (epV.fwd_sinp_buf hFwdV)
      subst hUP
      have hA1 := (ctx.hal.acyclic u v trU hU).1
      have hA2 := (ctx.hal.acyclic v u trV hV).1
      omega

/-- Every edge along a `ChainMapRel` starting from an outer written buffer inside a non-static-serial
    loop `oc.rRoot` is backward (`tr.isForward = false`). -/
theorem written_buf_no_fwd_edge {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hNotSerial : oc.ctx.fp.isStaticSerialLoop oc.rRoot = false)
    (acc : OuterAccessSpec oc w envRawRoot idOpt key hRef) (hW : acc.isWrite = true)
    (hRootSt : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt (oc.ctx.al.forest.findRoot acc.bufSym))
      (oc.ctx.spec.loops.parentOf oc.rRoot))
    {p : Var} {tr : AliasTransform}
    (hPar : oc.ctx.al.forest.parentOf? acc.bufSym = some (p, tr)) :
    tr.isForward = false := by
  have hv := oc.ctx.ha.resolved_valid
  have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hPar
  obtain ⟨_, pa, sfTr, sinpTr, oTr, _, hPaF, hSfTr, hOutTr, hInpTr, epTr⟩ :=
    (oc.ctx.hal.edges_valid acc.bufSym p tr hMem).unpack
  obtain ⟨⟨o, hoM, hoEq⟩, hCopyW, _⟩ := acc.hWriteProps hW
  have hSfP := oc.ctx.ha.sanFuncs_props acc.sf acc.hSfMem
  cases hFwd : tr.isForward with
  | false => rfl
  | true =>
    exfalso
    have hProdA : oc.ctx.spec.findProducer? acc.bufSym = some acc.sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, hoM, hoEq⟩
    have hProdTr : oc.ctx.spec.findProducer? acc.bufSym = some sfTr.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
        ⟨(oc.ctx.ha.sanFuncs_props sfTr (List.mem_of_find?_eq_some hSfTr)).orig_mem, oTr, by simp [hOutTr], epTr.fwd_out_buf hFwd⟩
    have hOrigEq : acc.sf.orig = sfTr.orig := Option.some.inj (hProdA.symm.trans hProdTr)
    have hIdTr : sfTr.orig.id = tr.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == tr.copyFunc) hSfTr)
    have hSfEq : sfTr = acc.sf := findSanFunc?_eq_of_mem oc.ctx.ha acc.hSfMem
      (by rw [congrArg Func.id hOrigEq, hIdTr]; exact hSfTr)
    subst sfTr
    obtain ⟨copyOp, hKind⟩ := epTr.kind_copy
    obtain ⟨o', sinp', idx', _, _, hOuts', _, hInp', hNotElim', _⟩ := hCopyW copyOp tr.isPadded hKind
    cases hPad : tr.isPadded with
    | false =>
      have hNM := epTr.fwd_notMulti hFwd
      rw [epTr.unpadded_isMulti hPad, decide_eq_false_iff_not] at hNM
      have hLt1 := (List.getElem?_eq_some_iff.mp hInp').1
      have hLt2 := (List.getElem?_eq_some_iff.mp hInpTr).1
      have hIdxEq : idx' = tr.inputIdx := by omega
      have hElim := epTr.unpadded_eliminated hPad
      have hFidEq : tr.copyFunc = acc.sf.orig.id := hIdTr.symm
      have hElimB : oc.ctx.al.forest.isEliminatedEdge acc.sf.orig.id idx' = true := by
        unfold AliasForest.isEliminatedEdge
        exact List.any_eq_true.mpr ⟨(tr.copyFunc, tr.inputIdx), hElim, by simp [hFidEq, hIdxEq]⟩
      rw [hNotElim' hPad] at hElimB; cases hElimB
    | true =>
      have hPP := epTr.paddedProps hPad
      have hPRoot : oc.ctx.al.forest.findRoot acc.bufSym = p :=
        (oc.ctx.hal.acyclic acc.bufSym p tr hMem).2.trans (findRoot_of_parentOf?_none (hPP.fwd_parentUnaliased hFwd))
      have hMutP : IsMutableRoot oc.ctx acc.bufSym := written_buf_isMutableRoot acc hW
      have hRn := findRoot_has_node_conc oc.ctx (by rw [acc.hFindBuf]; rfl)
      obtain ⟨rb, rn, hfrb, hfnRn, _, hRbSym, hRnIn, hRnConst⟩ := hRn
      have hRnP : oc.ctx.ap.findNode? (oc.ctx.al.forest.findRoot p) = some rn := by
        rw [← (oc.ctx.hal.acyclic acc.bufSym p tr hMem).2]; exact hfnRn
      have hRnNI : rn.isInput = false := by
        rw [hRnIn, decide_eq_false_iff_not, hRbSym]; exact hMutP.1
      have hRnNC : rn.isConstant = false := by
        rw [hRnConst]
        cases hcb : rb.constant with | none => rfl | some _ =>
          have := hMutP.2 rb hfrb; rw [hcb] at this; cases this
      have hPaB := findNode?_basic oc.ctx.hf hPaF
      have hPaSt : oc.ctx.al.folded.base.spec.loops.Ancestor pa.storeAt (oc.ctx.al.folded.base.spec.loops.parentOf oc.rRoot) := by
        rw [oc.ctx.ha.spec_eq, hPaB.storeAt_eq, ← hPRoot]; exact hRootSt
      have hSafe := (epTr.mutRootProps rn hRnP hRnNI hRnNC).parallel_loops_safe oc.rRoot oc.hRoot1
        (oc.ctx.ha.spec_eq.symm ▸ oc.hRootLt) hPaSt (.inr (oc.ctx.ha.spec_eq.symm ▸ acc.hComp.symm ▸ acc.hAncRoot)) hNotSerial
      rw [hPad] at hSafe; cases hSafe.1

/-- Inductive lifting: every edge along a `ChainMapRel` starting at a backward edge is backward. -/
inductive ChainAllBwd (ctx : SimCtx) : {u v : Var} → {f : Coord → Coord} → ChainMapRel ctx u v f → Prop where
  | refl (u : Var) : ChainAllBwd ctx (.refl u)
  | step {v p u : Var} {tr : AliasTransform} {eF rF : Coord → Coord}
      {hE : EdgeMapRel ctx v p tr eF} {hRest : ChainMapRel ctx p u rF} :
      tr.isForward = false → ChainAllBwd ctx hRest → ChainAllBwd ctx (.step hE hRest)

theorem chainAllBwd_of_first_bwd {ctx : SimCtx} :
    ∀ {u v : Var} {f : Coord → Coord} (hCh : ChainMapRel ctx u v f),
      (∀ p tr, ctx.al.forest.parentOf? u = some (p, tr) → tr.isForward = false) →
      ChainAllBwd ctx hCh
  | _, _, _, .refl u, _ => .refl u
  | u, _, _, .step (p := p) (tr := tr) hE hRest, hFirst => by
    have hBwd : tr.isForward = false := hFirst p tr hE.1
    refine .step (hE := hE) hBwd (chainAllBwd_of_first_bwd hRest fun q trQ hQ => ?_)
    exact bwd_parent_not_fwd ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
      ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hQ) hBwd

/-- Every static alias edge `EdgeMapRel` depends only on canonical coordinates `< childRank`. -/
theorem edgeMapRel_congr {ctx : SimCtx} {v p : Var} {tr : AliasTransform} {eF : Coord → Coord}
    {cNode pNode : BufferNode}
    (hE : EdgeMapRel ctx v p tr eF)
    (hCh : ctx.ap.findNode? v = some cNode) (hPa : ctx.ap.findNode? p = some pNode)
    {c₁ c₂ : Coord} (hAg : ∀ d < cNode.expr.dims.length, c₁.getD d 0 = c₂.getD d 0) :
    ∀ d < pNode.expr.dims.length, (eF c₁).getD d 0 = (eF c₂).getD d 0 := by
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
  obtain ⟨ch, pa, _, _, _, hCh', hPa', _, _, _, ep⟩ := (ctx.hal.edges_valid v p tr hMem).unpack
  rw [hCh, Option.some.injEq] at hCh'; subst ch
  rw [hPa, Option.some.injEq] at hPa'; subst pa
  obtain ⟨pN', offVals, sliceVals, hPN', _, hSlM, hFEq⟩ := hE.2
  rw [hPa, Option.some.injEq] at hPN'; subst pN'
  have hEk := ep.emitKind_valid; unfold AliasEdgeEmitKindValid at hEk
  intro d hd; rw [hFEq c₁, hFEq c₂]; unfold evalEdgeMap
  cases hEt : tr.emitKind <;> simp only [hEt] at hEk ⊢
  · rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_map,
      List.getElem?_range hd]; exact hAg d (hEk.rank_eq.symm ▸ hd)
  · have hSlLen : sliceVals.length = tr.outputSlice.length := (list_mapM_except_ok_iff.mp hSlM).1
    have hCountEq : sliceVals.countP Option.isSome = tr.outputSlice.countP Option.isSome := by
      have hAll := (list_mapM_except_ok_iff.mp hSlM).2
      suffices ∀ (xs : List (Option Expr)) (ys : List (Option Int)), xs.length = ys.length →
          (∀ (i : Nat) (x : Option Expr) (y : Option Int), xs[i]? = some x → ys[i]? = some y →
            (match x with | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok y) →
          ys.countP Option.isSome = xs.countP Option.isSome from this tr.outputSlice sliceVals hSlLen.symm hAll
      intro xs; induction xs with
      | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => cases hl
      | cons x xr ih =>
        intro ys hl hA; cases ys with
        | nil => cases hl
        | cons y yr =>
          have h0 := hA 0 x y rfl rfl
          have hB : y.isSome = x.isSome := by
            cases x with
            | none => simp only [Except.ok.injEq] at h0; subst h0; rfl
            | some e => cases he : evalPureInt ctx.opEnv.exprFns ctx.sanEnv e with | error _ => simp [he, Except.map] at h0 | ok v => simp [he, Except.map] at h0; subst h0; rfl
          simp only [List.countP_cons, hB]
          rw [ih yr (Nat.succ.inj hl) (fun i => hA (i + 1))]
    have hRankAdd : cNode.expr.dims.length + sliceVals.countP Option.isSome = pNode.expr.dims.length := by
      rw [hCountEq, ep.bwd_outputSlice_eq hEk.isBackward, ← hEk.slices_eq]; exact hEk.rank_add
    have hSvLen : sliceVals.length ≤ pNode.expr.dims.length := by
      rw [hSlLen, ep.bwd_outputSlice_eq hEk.isBackward, ← hEk.slices_eq]; exact hEk.slices_len_le
    suffices ∀ n (sv : List (Option Int)) ci, sv.length ≤ n → ci + (n - sv.countP Option.isSome) ≤ cNode.expr.dims.length →
        ∀ k < n, (evalEdgeMap.ins c₁ n sv ci).getD k 0 = (evalEdgeMap.ins c₂ n sv ci).getD k 0 from
      this pNode.expr.dims.length sliceVals 0 hSvLen (by omega) d hd
    intro n; induction n with
    | zero => intro _ _ _ _ k hk; omega
    | succ n' ih =>
      intro sv ci hSL hLe k hk
      cases sv with
      | nil =>
        cases k with
        | zero => exact hAg ci (by simp at hLe; omega)
        | succ k' => exact ih [] (ci + 1) (Nat.zero_le _) (by simp at hLe ⊢; omega) k' (by omega)
      | cons s? sRest =>
        have hCL : sRest.countP Option.isSome ≤ sRest.length := List.countP_le_length
        cases s? with
        | none =>
          have hC : (none :: sRest).countP Option.isSome = sRest.countP Option.isSome := by simp
          rw [hC] at hLe; simp only [List.length_cons] at hSL
          cases k with
          | zero => exact hAg ci (by omega)
          | succ k' => exact ih sRest (ci + 1) (by omega) (by omega) k' (by omega)
        | some v =>
          have hC : (some v :: sRest).countP Option.isSome = sRest.countP Option.isSome + 1 := by simp
          rw [hC] at hLe; simp only [List.length_cons] at hSL
          cases k with
          | zero => rfl
          | succ k' => exact ih sRest ci (by omega) (by omega) k' (by omega)
  · rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_map,
      List.getElem?_range hd]; simp only [Option.map_some, Option.getD_some, hEk.perm_eq]
    cases hF : (tr.permutation.zipIdx).find? (fun (p?, _) => p? == some d) with
    | none => rfl
    | some pr =>
      rcases pr with ⟨p?, cd⟩
      have hMemZ := List.mem_of_find?_eq_some hF
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMemZ
      rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgk
      have hCdLt : cd < cNode.expr.dims.length := by
        have hPL := ep.perm_len; simp only [List.length_zipIdx] at hk; omega
      exact hAg cd hCdLt
  · rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_map,
      List.getElem?_range hd]; simp only [Option.map_some, Option.getD_some]
    rw [hAg d (hEk.rank_eq.symm ▸ hd)]

/-- Every static alias edge `EdgeMapRel` is injective on canonical coordinates `< childRank`. -/
theorem edgeMapRel_inj {ctx : SimCtx} {v p : Var} {tr : AliasTransform} {eF : Coord → Coord}
    {cNode pNode : BufferNode}
    (hE : EdgeMapRel ctx v p tr eF)
    (hCh : ctx.ap.findNode? v = some cNode) (hPa : ctx.ap.findNode? p = some pNode)
    {c₁ c₂ : Coord} (hEqP : ∀ d < pNode.expr.dims.length, (eF c₁).getD d 0 = (eF c₂).getD d 0) :
    ∀ d < cNode.expr.dims.length, c₁.getD d 0 = c₂.getD d 0 := by
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
  obtain ⟨ch, pa, _, _, _, hCh', hPa', _, _, _, ep⟩ := (ctx.hal.edges_valid v p tr hMem).unpack
  rw [hCh, Option.some.injEq] at hCh'; subst ch
  rw [hPa, Option.some.injEq] at hPa'; subst pa
  obtain ⟨pN', offVals, sliceVals, hPN', _, hSlM, hFEq⟩ := hE.2
  rw [hPa, Option.some.injEq] at hPN'; subst pN'
  have hEk := ep.emitKind_valid; unfold AliasEdgeEmitKindValid at hEk
  cases hEt : tr.emitKind <;> simp only [hEt] at hEk
  · intro d hd
    have h := hEqP d (hEk.rank_eq ▸ hd); rw [hFEq c₁, hFEq c₂] at h
    simpa [evalEdgeMap, hEt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (hEk.rank_eq ▸ hd)] using h
  · have hSlLen : sliceVals.length = tr.outputSlice.length := (list_mapM_except_ok_iff.mp hSlM).1
    have hCountEq : sliceVals.countP Option.isSome = tr.outputSlice.countP Option.isSome := by
      have hAll := (list_mapM_except_ok_iff.mp hSlM).2
      suffices ∀ (xs : List (Option Expr)) (ys : List (Option Int)), xs.length = ys.length →
          (∀ (i : Nat) (x : Option Expr) (y : Option Int), xs[i]? = some x → ys[i]? = some y →
            (match x with | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok y) →
          ys.countP Option.isSome = xs.countP Option.isSome from this tr.outputSlice sliceVals hSlLen.symm hAll
      intro xs; induction xs with
      | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => cases hl
      | cons x xr ih =>
        intro ys hl hA; cases ys with
        | nil => cases hl
        | cons y yr =>
          have h0 := hA 0 x y rfl rfl
          have hB : y.isSome = x.isSome := by
            cases x with
            | none => simp only [Except.ok.injEq] at h0; subst h0; rfl
            | some e => cases he : evalPureInt ctx.opEnv.exprFns ctx.sanEnv e with | error _ => simp [he, Except.map] at h0 | ok v => simp [he, Except.map] at h0; subst h0; rfl
          simp only [List.countP_cons, hB]; rw [ih yr (Nat.succ.inj hl) (fun i => hA (i + 1))]
    have hRankAdd : cNode.expr.dims.length + sliceVals.countP Option.isSome = pNode.expr.dims.length := by
      rw [hCountEq, ep.bwd_outputSlice_eq hEk.isBackward, ← hEk.slices_eq]; exact hEk.rank_add
    have hSvLen : sliceVals.length ≤ pNode.expr.dims.length := by
      rw [hSlLen, ep.bwd_outputSlice_eq hEk.isBackward, ← hEk.slices_eq]; exact hEk.slices_len_le
    suffices ∀ n (sv : List (Option Int)) ci, sv.length ≤ n →
        (∀ k < n, (evalEdgeMap.ins c₁ n sv ci).getD k 0 = (evalEdgeMap.ins c₂ n sv ci).getD k 0) →
        ∀ d, ci ≤ d → d < ci + (n - sv.countP Option.isSome) → c₁.getD d 0 = c₂.getD d 0 by
      intro d hd
      exact this pNode.expr.dims.length sliceVals 0 hSvLen (fun k hk => by
        have h := hEqP k hk; rw [hFEq c₁, hFEq c₂] at h; simpa [evalEdgeMap, hEt] using h) d (Nat.zero_le _) (by omega)
    intro n; induction n with
    | zero => intro _ _ _ _ _ _ hlt; omega
    | succ n' ih =>
      intro sv ci hSL hEq d hGe hLt
      cases sv with
      | nil =>
        by_cases h0 : d = ci
        · subst h0; simpa [evalEdgeMap.ins] using hEq 0 (Nat.succ_pos _)
        · exact ih [] (ci + 1) (Nat.zero_le _) (fun k hk => by simpa [evalEdgeMap.ins] using hEq (k + 1) (by omega)) d (by omega) (by simp at hLt ⊢; omega)
      | cons s? sRest =>
        have hCL : sRest.countP Option.isSome ≤ sRest.length := List.countP_le_length
        simp only [List.length_cons] at hSL
        cases s? with
        | none =>
          have hC : (none :: sRest).countP Option.isSome = sRest.countP Option.isSome := by simp
          rw [hC] at hLt
          by_cases h0 : d = ci
          · subst h0; simpa [evalEdgeMap.ins] using hEq 0 (Nat.succ_pos _)
          · exact ih sRest (ci + 1) (by omega) (fun k hk => by simpa [evalEdgeMap.ins] using hEq (k + 1) (by omega)) d (by omega) (by omega)
        | some v =>
          have hC : (some v :: sRest).countP Option.isSome = sRest.countP Option.isSome + 1 := by simp
          rw [hC] at hLt
          exact ih sRest ci (by omega) (fun k hk => by simpa [evalEdgeMap.ins] using hEq (k + 1) (by omega)) d hGe (by omega)
  · -- `.transposeView perm _`: bijective permutation on `0 .. rank - 1`
    have hBij := hEk.bijective; rw [hEk.perm_eq] at hBij
    unfold isBijectivePerm at hBij; simp_bool at hBij
    obtain ⟨hPLen, ⟨hFLen, hFAll⟩, hEraseLen⟩ := hBij
    have hNdF : (tr.permutation.filterMap id).Nodup :=
      nodup_of_eraseDups_length_eq (hEraseLen.trans hFLen.symm)
    have hAllSome : ∀ cd < cNode.expr.dims.length, ∃ pd, tr.permutation[cd]? = some (some pd) ∧ pd < cNode.expr.dims.length := by
      have hNoneF : ∀ x ∈ tr.permutation, x.isSome = true := by
        by_contra hNot; push Not at hNot; obtain ⟨x, hxM, hxN⟩ := hNot
        have hxNone : x = none := by cases x <;> simp at hxN ⊢
        subst hxNone
        have hLt : (tr.permutation.filterMap id).length < tr.permutation.length := by
          generalize hPerm : tr.permutation = perm at hxM
          clear hPerm hFLen hFAll hEraseLen hNdF hPLen
          induction perm with
          | nil => cases hxM
          | cons y ys ih =>
            rcases List.mem_cons.mp hxM with rfl | hIn
            · rw [List.filterMap_cons_none rfl, List.length_cons]
              have := List.length_filterMap_le id ys; omega
            · cases y with
              | none => rw [List.filterMap_cons_none rfl, List.length_cons]; have := ih hIn; omega
              | some _ => rw [List.filterMap_cons_some (f := id) rfl, List.length_cons, List.length_cons]; have := ih hIn; omega
        omega
      intro cd hcd
      have hcdP : cd < tr.permutation.length := hPLen ▸ hcd
      obtain ⟨pd, hpd⟩ := Option.isSome_iff_exists.mp (hNoneF tr.permutation[cd] (List.getElem_mem hcdP))
      have hpdMem : pd ∈ tr.permutation.filterMap id :=
        List.mem_filterMap.mpr ⟨tr.permutation[cd], List.getElem_mem hcdP, hpd⟩
      exact ⟨pd, by rw [List.getElem?_eq_getElem hcdP, hpd], decide_eq_true_eq.mp (List.all_eq_true.mp hFAll pd hpdMem)⟩
    intro cd hcd
    obtain ⟨pd, hPdAt, hPdLt⟩ := hAllSome cd hcd
    have hPdLtP : pd < pNode.expr.dims.length := hEk.rank_eq ▸ hPdLt
    have hFindSome : (tr.permutation.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) := by
      have hIdxLt : cd < (tr.permutation.zipIdx).length := by simp [hPLen, hcd]
      have hMemZ : (some pd, cd) ∈ tr.permutation.zipIdx :=
        List.mem_iff_getElem.mpr ⟨cd, hIdxLt, by rw [List.getElem_zipIdx, Nat.zero_add]; exact Prod.ext (Option.some.inj ((List.getElem?_eq_getElem (hPLen ▸ hcd)).symm.trans hPdAt)) rfl⟩
      cases hF : (tr.permutation.zipIdx).find? (fun (p?, _) => p? == some pd) with
      | none =>
        have := List.find?_eq_none.mp hF (some pd, cd) hMemZ; simp at this
      | some pr =>
        rcases pr with ⟨p?, cd'⟩
        have hBeq := beq_iff_eq.mp (List.find?_some (p := fun (pr : Option Nat × Nat) => pr.1 == some pd) hF); dsimp only at hBeq; subst p?
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
        rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgk
        rcases hgk with ⟨hGetK, rfl⟩
        have hkP : k < tr.permutation.length := by simpa using hk
        have hCdP : cd < tr.permutation.length := hPLen ▸ hcd
        have hGetCd : tr.permutation[cd] = some pd :=
          Option.some.inj ((List.getElem?_eq_getElem hCdP).symm.trans hPdAt)
        have hEqK : k = cd := nodup_filterMap_idx_eq tr.permutation hNdF k cd hkP hCdP hGetK hGetCd
        subst hEqK; rfl
    have h := hEqP pd hPdLtP; rw [hFEq c₁, hFEq c₂] at h
    simpa [evalEdgeMap, hEt, hEk.perm_eq, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range hPdLtP, hFindSome] using h
  · intro d hd
    have h := hEqP d (hEk.rank_eq ▸ hd); rw [hFEq c₁, hFEq c₂] at h
    simp only [evalEdgeMap, hEt, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range (hEk.rank_eq ▸ hd), Option.map_some, Option.getD_some] at h
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]; omega

/-- Composed static alias chains depend only on canonical coordinates `< startRank`. -/
theorem chainMapRel_congr {ctx : SimCtx} :
    ∀ {u v : Var} {f : Coord → Coord} (_ : ChainMapRel ctx u v f) {uN vN : BufferNode},
      ctx.ap.findNode? u = some uN → ctx.ap.findNode? v = some vN →
      ∀ {c₁ c₂ : Coord}, (∀ d < uN.expr.dims.length, c₁.getD d 0 = c₂.getD d 0) →
      ∀ d < vN.expr.dims.length, (f c₁).getD d 0 = (f c₂).getD d 0
  | _, _, _, .refl _, uN, vN, huN, hvN, _, _, hAg => by
    rw [huN, Option.some.injEq] at hvN; subst hvN; exact hAg
  | _, _, _, .step hE hRest, _, vN, huN, hvN, _, _, hAg => by
    obtain ⟨pN, _, _, hpN, _⟩ := hE.2
    exact chainMapRel_congr hRest hpN hvN (edgeMapRel_congr hE huN hpN hAg)

/-- Composed static alias chains are injective on canonical coordinates `< startRank`. -/
theorem chainMapRel_inj {ctx : SimCtx} :
    ∀ {u v : Var} {f : Coord → Coord} (_ : ChainMapRel ctx u v f) {uN vN : BufferNode},
      ctx.ap.findNode? u = some uN → ctx.ap.findNode? v = some vN →
      ∀ {c₁ c₂ : Coord}, (∀ d < vN.expr.dims.length, (f c₁).getD d 0 = (f c₂).getD d 0) →
      ∀ d < uN.expr.dims.length, c₁.getD d 0 = c₂.getD d 0
  | _, _, _, .refl _, uN, vN, huN, hvN, _, _, hEqV => by
    rw [huN, Option.some.injEq] at hvN; subst hvN; exact hEqV
  | _, _, _, .step hE hRest, _, vN, huN, hvN, _, _, hEqV => by
    obtain ⟨pN, _, _, hpN, _⟩ := hE.2
    exact edgeMapRel_inj hE huN hpN (chainMapRel_inj hRest hpN hvN hEqV)

/-! ### Section 4: Footprint & `OuterAccessSpec` Extraction for `.callStmt` and `.copyStmt` -/

private theorem containsCoord_of_mem_allCoords {b : BufferVal} {c : Coord}
    (hc : c ∈ Box.allCoords b.domain) : b.ContainsCoord c := by
  have hDom := ((Box.mem_allCoords_iff b.domain c).mp hc).2
  intro i dv hdv
  exact .inr (hDom i dv.bounds (by simp [BufferVal.domain, hdv]))

private theorem stepFootprintOwned_of_heapRW {N₀ w : Nat} {owner : TaskId → Nat} {ao : AllocId → Nat}
    {cs : ConcState} {tid : TaskId} {stmt : Stmt} {env : Env} {k : List KontFrame}
    {R W : PhysCell → Prop} {L : AllocId → Prop}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv N₀ owner ao cs)
    (hTidPos : 1 ≤ tid.id) (hOwn : owner tid = w)
    (hAt : cs.tasks[tid.id]? = some (.running stmt env k))
    (hLFromEnv : ∀ id, L id → ∃ v b, env.lookupBuf v = some b ∧ b.backing = .alloc id)
    (hRSub : ∀ id key, R (id, key) → L id) (hWSub : ∀ id key, W (id, key) → L id) :
    StepFootprintOwned N₀ w ao cs.shared.heap.allocs.length cs tid
      { R := R, W := W, L := L, freed? := none, semPtrs := [], joinChildren := [] } := by
  have hB : EnvBound cs.shared.heap.allocs.length env :=
    (hInv.tasks_bound _ (List.mem_of_getElem? hAt)).1
  have hEqW : owner ⟨tid.id⟩ = w := by simpa [show TaskId.mk tid.id = tid by cases tid; rfl] using hOwn
  have hO : EnvAllocsOwned N₀ w ao env := hEqW ▸ (hAl.tasks_owned tid.id _ hTidPos hAt).1
  exact
    { l_lt := fun id hL => let ⟨_, _, hLk, hBk⟩ := hLFromEnv id hL; envBound_lookupBuf hB hLk id hBk
      l_owned := fun id hL => let ⟨_, _, hLk, hBk⟩ := hLFromEnv id hL; envAllocsOwned_lookupBuf hO hLk id hBk
      r_sub_l := hRSub
      w_sub_l := hWSub
      free_ok := fun _ h => by cases h
      join_ok := fun _ h => by cases h }

private theorem call_eval_scalars_orig {oc : OracleLoopCtx} {rCur : LoopRef}
    {env envRaw envRawRoot : Env} {M : Var → Bool} {td : TaskId → Bool} {sh sh₁ : RuntimeState}
    {sf : SanitizedFunc} {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    {scalars : List Int}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hk : sf.orig.kind = .call opId origScalars attrs)
    (hSc : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur env envRaw M)
    (hM : ∀ p ∈ sf.scalarVars, M p.1 = true)
    (hEvSc : evalIntExprList oc.ctx.opEnv.exprFns td env sh (sf.scalarVars.map fun (v, _) => Expr.var v) = .ok (scalars, sh₁)) :
    origScalars.mapM (evalPureInt oc.ctx.opEnv.exprFns oc.ctx.rootEnv) = .ok scalars := by
  have hCP := (oc.ctx.ha.sanFuncs_props sf hsf).callProps opId origScalars attrs hk
  have hPure : isPureExprList (sf.scalarVars.map fun (v, _) => Expr.var v) = true := by
    induction sf.scalarVars with | nil => rfl | cons _ _ ih => simp [isPureExprList, isPureExpr, ih]
  have hMap := ((evalIntExprList_of_pure_ok_iff hPure).mp hEvSc).1
  rw [list_mapM_map_except, list_mapM_except_ok_iff] at hMap
  have hSanSc : sf.scalars.mapM (evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv) = .ok scalars := by
    rw [list_mapM_except_ok_iff]
    refine ⟨by rw [hMap.1, hCP.scalarVars_len, hCP.scalars_len], fun k e val he hval => ?_⟩
    have hkLt : k < sf.scalarVars.length := by
      have := (List.getElem?_eq_some_iff.mp he).1; rw [hCP.scalarVars_len, ← hCP.scalars_len]; exact this
    have hpAt := List.getElem?_eq_getElem hkLt
    have hEqE := hCP.scalarVars_expr k sf.scalarVars[k] e hpAt he
    have hEvV := hMap.2 k sf.scalarVars[k] val hpAt hval
    have hEnvV : env sf.scalarVars[k].1 = some (.int val) := by
      cases hLk : env sf.scalarVars[k].1 with
      | none => simp [evalPureInt, evalPureExpr, evalExpr, hLk, bind, Except.bind, Except.map] at hEvV
      | some rv =>
        cases rv with
        | int n =>
          simp only [evalPureInt, evalPureExpr, evalExpr, hLk, bind, Except.bind, Except.map, Except.ok.injEq] at hEvV
          rw [hEvV]
        | buf _ | ptr _ | task _ => simp [evalPureInt, evalPureExpr, evalExpr, hLk, bind, Except.bind, Except.map] at hEvV
    obtain ⟨val₀, hEv₀, hRaw₀⟩ := hSc.hHoist sf.scalarVars[k] (hCP.scalarVars_mem _ (List.getElem_mem hkLt))
    have hEnvV₀ := hSc.hHoistAg sf.scalarVars[k] (hCP.scalarVars_mem _ (List.getElem_mem hkLt))
      (hM _ (List.getElem_mem hkLt)) val₀ hRaw₀
    rw [hEnvV, Option.some.injEq, RuntimeVal.int.injEq] at hEnvV₀
    rw [← hEqE, hEnvV₀]; exact hEv₀
  exact (hCP.eval_scalars oc.ctx.hSan).symm.trans hSanSc

private theorem call_outBoxes_eval {oc : OracleLoopCtx} {rCur fuel : LoopRef}
    {env envRaw envRawRoot : Env} {loc : LocalAllocMap}
    {sf : SanitizedFunc} {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    {outBufs : List BufferVal}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] []
      (stmtMentionsVar · (.callStmt opId
        (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sf.orig.outputs.map (·.buffer))
        (sf.scalarVars.map fun (v, _) => Expr.var v) attrs)))
    (hOut : lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufs) :
    ∃ (outBoxesR : List BoxExpr) (eOutBoxesR : List (List (Option Int × Option Int))),
      sf.orig.outputs.mapM (fun o => oc.ctx.fp.curBoundsAt rCur o.buffer) = some outBoxesR ∧
      eOutBoxesR.length = outBoxesR.length ∧
      (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)), outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob →
        evalPureBox oc.ctx.opEnv.exprFns envRaw ob = .ok eob) ∧
      (∀ (j : Nat) (o : FuncOutput) (ob : BufferVal) (eob : List (Option Int × Option Int)), sf.orig.outputs[j]? = some o → outBufs[j]? = some ob → eOutBoxesR[j]? = some eob →
        ∀ c, ob.ContainsCoord c → MathBuf.CoordInOptBox eob c) := by
  have hv := oc.ctx.ha.resolved_valid
  have hfMem := (oc.ctx.ha.sanFuncs_props sf hsf).orig_mem
  have hOutOk := lookupBuffers_ok_iff.mp hOut
  have hEach : ∀ (j : Nat) (hj : j < sf.orig.outputs.length),
      ∃ curBox eCurBox, oc.ctx.fp.curBoundsAt rCur sf.orig.outputs[j].buffer = some curBox ∧
        evalPureBox oc.ctx.opEnv.exprFns envRaw curBox = .ok eCurBox ∧
        ∀ (ob : BufferVal), outBufs[j]? = some ob → ∀ c, ob.ContainsCoord c → MathBuf.CoordInOptBox eCurBox c := by
    intro j hj
    let o := sf.orig.outputs[j]
    have hoMem : o ∈ sf.orig.outputs := List.getElem_mem hj
    have hDecl := isDeclaredBuf_of_funcOutput hsf hComp hoMem
    have hMent : stmtMentionsVar o.buffer (.callStmt opId
        (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sf.orig.outputs.map (·.buffer))
        (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) = true := by
      simp only [stmtMentionsVar, Bool.or_eq_true, List.any_eq_true, beq_iff_eq]
      exact .inl (.inr ⟨o.buffer, List.mem_map.mpr ⟨o, hoMem, rfl⟩, rfl⟩)
    obtain ⟨curB, hLkCur, hCurP⟩ := hEnv.hBuf.hCur o.buffer hDecl hMent
    have hProd : oc.ctx.spec.findProducer? o.buffer = some sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, hoMem, rfl⟩
    have hMut : IsMutableRoot oc.ctx o.buffer := by
      by_cases hExt : o.buffer ∈ oc.ctx.spec.outputs
      · exact oc.ctx.isMutableRoot_of_extOut hExt
      · obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        have hNotIn : b.sym ∉ oc.ctx.spec.inputs := fun hIn =>
          let ⟨_, _, _, hNP⟩ := hv.inputs_valid b.sym hIn; hNP sf.orig hfMem o hoMem hbM.2.symm
        have hNotConst : b.constant.isNone = true := by
          cases hcb : b.constant with | none => rfl | some _ =>
            exact absurd hbM.2.symm ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hcb]) sf.orig hfMem o hoMem)
        have hInt : IsInternalBuf oc.ctx.spec b := ⟨hbM.1, hNotIn, hbM.2 ▸ hExt, hNotConst, by simp [hbM.2, hProd]⟩
        exact hbM.2 ▸ oc.ctx.root_mutable_of_not_elim hInt (hbM.2.symm ▸ oc.ctx.not_elim_of_call hfMem hk hoMem)
    obtain ⟨curBox, eCurBox, hCB, hEvC, hDomC⟩ := hCurP.hCurDom hMut ⟨sf.orig, hProd, hComp ▸ .refl _⟩
    refine ⟨curBox, eCurBox, hCB, hEvC, fun ob hob c hc => ?_⟩
    have hLkOb := hOutOk.2 j o.buffer ob (by rw [List.getElem?_map, List.getElem?_eq_getElem hj]; rfl) hob
    rw [hLkOb, Option.some.injEq] at hLkCur; subst curB
    exact hDomC c hc
  let outBoxesR : List BoxExpr := List.ofFn fun j : Fin sf.orig.outputs.length => Classical.choose (hEach j.1 j.2)
  let eOutBoxesR : List (List (Option Int × Option Int)) :=
    List.ofFn fun j : Fin sf.orig.outputs.length => Classical.choose (Classical.choose_spec (hEach j.1 j.2))
  refine ⟨outBoxesR, eOutBoxesR, ?_, by simp [outBoxesR, eOutBoxesR], ?_, ?_⟩
  · rw [list_mapM_option_eq_some_iff]
    refine ⟨by simp [outBoxesR], fun j o box ho hbox => ?_⟩
    simp only [outBoxesR, List.getElem?_ofFn] at hbox
    split at hbox
    · rename_i hj; injection hbox with hEq; subst hEq
      rw [List.getElem?_eq_getElem hj, Option.some.injEq] at ho; subst o
      exact (Classical.choose_spec (Classical.choose_spec (hEach j hj))).1
    · cases hbox
  · intro k ob eob hob heob
    simp only [outBoxesR, List.getElem?_ofFn] at hob
    simp only [eOutBoxesR, List.getElem?_ofFn] at heob
    split at hob
    · rename_i hk'; injection hob with hEq1; subst hEq1
      simp only [hk', ↓reduceDIte, Option.some.injEq] at heob; subst heob
      exact (Classical.choose_spec (Classical.choose_spec (hEach k hk'))).2.1
    · cases hob
  · intro j o ob eob ho hob heob c hc
    simp only [eOutBoxesR, List.getElem?_ofFn] at heob
    split at heob
    · rename_i hj; injection heob with hEq; subst hEq
      rw [List.getElem?_eq_getElem hj, Option.some.injEq] at ho; subst o
      exact (Classical.choose_spec (Classical.choose_spec (hEach j hj))).2.2 ob hob c hc
    · cases heob

/-- Extract certified footprint, ownership, and `OuterAccessSpec` for any `.callStmt` step
    satisfying `ExecStmtSpec.call`. -/
theorem extract_call_footprint_and_access {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {owner : TaskId → Nat} {ao : AllocId → Nat}
    {tag? : Option (StageTag oc)} {rCur fuel : LoopRef}
    {sf : SanitizedFunc} {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    {env envRaw : Env} {loc : LocalAllocMap}
    {tid : TaskId} {cs cs' : ConcState} {k : List KontFrame}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv oc.N₀ owner ao cs)
    (hTidPos : 1 ≤ tid.id) (hOwn : owner tid = w)
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hTag : StageTagFuncOk oc rCur tag? sf.orig.id)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] []
      (stmtMentionsVar · (.callStmt opId
        (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sf.orig.outputs.map (·.buffer))
        (sf.scalarVars.map fun (v, _) => Expr.var v) attrs)))
    (hAt : cs.tasks[tid.id]? = some (.running (.callStmt opId
        (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sf.orig.outputs.map (·.buffer))
        (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) env k))
    {inBufs outBufs : List BufferVal} {scalars : List Int} {sh₁ : RuntimeState}
    {opSpec : OpSpec} {h' : Heap}
    (hIn : lookupBuffers env (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer) = .ok inBufs)
    (hOut : lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufs)
    (hSc : evalIntExprList oc.ctx.opEnv.exprFns cs.isTaskDone env cs.shared
      (sf.scalarVars.map fun (v, _) => Expr.var v) = .ok (scalars, sh₁))
    (hOp : oc.ctx.opEnv.ops opId = some opSpec)
    (hCb : cbSpec opSpec inBufs outBufs scalars sh₁.heap = .ok h')
    (hCs' : cs' = { cs.setTask tid (.returnOk k) with shared := { sh₁ with heap := h' } }) :
    ∃ fp : StepFootprint,
      StepHasFootprint oc.ctx.opEnv tid false cs cs' fp ∧
      StepFootprintOwned oc.N₀ w ao cs.shared.heap.allocs.length cs tid fp ∧
      fp.semPtrs = [] ∧
      (∀ idOpt key, idOpt.id < oc.N₀ → fp.W (idOpt, key) →
        ∃ acc : OuterAccessSpec oc w envRawRoot idOpt key cs.shared.heap, acc.isWrite = true ∧ acc.tag? = tag?) ∧
      (∀ idOpt key, idOpt.id < oc.N₀ → fp.R (idOpt, key) →
        ∃ acc : OuterAccessSpec oc w envRawRoot idOpt key cs.shared.heap, acc.isWrite = false ∧ acc.tag? = tag?) := by
  subst hCs'
  have hv := oc.ctx.ha.resolved_valid
  have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
  have hfMem := hSfP.orig_mem
  have hInOk := lookupBuffers_ok_iff.mp hIn
  have hOutOk := lookupBuffers_ok_iff.mp hOut
  have hMSc : ∀ p ∈ sf.scalarVars, stmtMentionsVar p.1 (.callStmt opId
      (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
      (sf.orig.outputs.map (·.buffer))
      (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) = true := fun p hp => by
    have hL : exprMentionsVarList p.1 (sf.scalarVars.map fun (v, _) => Expr.var v) = true := by
      generalize hvs : sf.scalarVars = vs at hp; clear hvs
      induction vs with
      | nil => cases hp
      | cons q qs ih =>
        simp only [List.map_cons, exprMentionsVarList, Bool.or_eq_true]
        rcases List.mem_cons.mp hp with rfl | hr
        · exact .inl (by simp [exprMentionsVar])
        · exact .inr (ih hr)
    simp [stmtMentionsVar, hL]
  have hOrigSc := call_eval_scalars_orig hsf hk hEnv.hSc hMSc hSc
  obtain ⟨opSpec', _, hOp', _, _, hResp, _⟩ := oc.ctx.hRef.ops_refine sf.orig hfMem opId origScalars attrs hk
  rw [hOp, Option.some.injEq] at hOp'; subst opSpec'
  have hInLen : inBufs.length = sf.orig.inputs.length := by rw [hInOk.1]; simp [hSfP.inputs_len]
  have hOutLen : outBufs.length = sf.orig.outputs.length := by rw [hOutOk.1]; simp
  let fp : StepFootprint :=
    { R := callReadCells oc.ctx.opEnv.exprFns sf.orig oc.ctx.rootEnv inBufs outBufs cs.shared.heap
      W := callWriteCells outBufs cs.shared.heap
      L := callLiveIds inBufs outBufs
      freed? := none, semPtrs := [], joinChildren := [] }
  have hLoc := callReadLocality_of_respectsBounds (hRef := cs.shared.heap) (hResp oc.ctx.rootEnv scalars hOrigSc) hInLen hOutLen (fun _ h => h)
  have hFP := stepHasFootprint_call hInv.wf hAt hIn hOut hSc hOp hCb hLoc
    callReadCells_sub_live callWriteCells_sub_live (fun _ h => h) (fun id a key hg hW => ⟨a, hg, hW⟩)
  have hOwned : StepFootprintOwned oc.N₀ w ao cs.shared.heap.allocs.length cs tid fp := by
    refine stepFootprintOwned_of_heapRW hInv hAl hTidPos hOwn hAt (fun id hL => ?_) callReadCells_sub_live callWriteCells_sub_live
    obtain ⟨b, hbM, hBk⟩ := hL
    rcases List.mem_append.mp hbM with hInM | hOutM
    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hInM
      have hiS : i < (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer).length := by omega
      exact ⟨_, _, hInOk.2 i _ _ (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hi), hBk⟩
    · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hOutM
      have hjS : j < (sf.orig.outputs.map (·.buffer)).length := by omega
      exact ⟨_, _, hOutOk.2 j _ _ (List.getElem?_eq_getElem hjS) (List.getElem?_eq_getElem hj), hBk⟩
  obtain ⟨outBoxesR, eOutBoxesR, hOBR, hLenER, hEvR, hOutDom⟩ := call_outBoxes_eval hsf hComp hk hEnv hOut
  refine ⟨fp, hFP, hOwned, rfl, ?_, ?_⟩
  · -- Write cells
    rintro idOpt key hLt0 ⟨aOpt, hgOpt, ob, hobM, hBkOb, _, c, hcOb, hFold⟩
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hobM
    have hjO : j < sf.orig.outputs.length := by omega
    let o := sf.orig.outputs[j]
    have hoAt : sf.orig.outputs[j]? = some o := List.getElem?_eq_getElem hjO
    have hoMem : o ∈ sf.orig.outputs := List.getElem_mem hjO
    have hLkOb := hOutOk.2 j o.buffer outBufs[j] (by rw [List.getElem?_map, hoAt]; rfl) (List.getElem?_eq_getElem hj)
    have hMentO : stmtMentionsVar o.buffer (.callStmt opId
        (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sf.orig.outputs.map (·.buffer))
        (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) = true := by
      simp only [stmtMentionsVar, Bool.or_eq_true, List.any_eq_true, beq_iff_eq]
      exact .inl (.inr ⟨o.buffer, List.mem_map.mpr ⟨o, hoMem, rfl⟩, rfl⟩)
    obtain ⟨curB, hLkCur, hCurP⟩ := hEnv.hBuf.hCur o.buffer (isDeclaredBuf_of_funcOutput hsf hComp hoMem) hMentO
    rw [hLkOb, Option.some.injEq] at hLkCur; subst curB
    obtain ⟨bExpr, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
    obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRootInfo, hChain, hMap⟩ := hCurP.hOuterView idOpt hBkOb hLt0
    obtain ⟨hRootCont, hToAlloc⟩ := hMap c hcOb
    have hjLenOB : j < outBoxesR.length := by have := (list_mapM_option_eq_some_iff.mp hOBR).1; omega
    have hjER : j < eOutBoxesR.length := by omega
    have hCurBoxAt : oc.ctx.fp.curBoundsAt rCur o.buffer = some outBoxesR[j] :=
      (list_mapM_option_eq_some_iff.mp hOBR).2 j o outBoxesR[j] hoAt (List.getElem?_eq_getElem hjLenOB)
    refine ⟨{
      rCur := rCur, hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hAncRoot := hEnv.hSc.hAncRoot
      sf := sf, hSfMem := hsf, hComp := hComp
      envRaw := envRaw, hFoldInt := hEnv.hSc.hFoldInt, hAg0 := hEnv.hSc.hAg0
      hAncLV := hEnv.hSc.hAncLV, hAgRoot := hEnv.hSc.hAgRoot
      hRootCrops := hEnv.hRootCrops, hOwnedRaw := hEnv.hOwnedRaw
      tag? := tag?, hTagF := hTag
      bufSym := o.buffer, bufExpr := bExpr, hFindBuf := hfb
      coord := c, isWrite := true
      idRaw := idRaw, rootBufRaw := rootBufRaw, toRootF := toRootF
      hφ := hφ, hRootInfo := hRootInfo, hChain := hChain
      hRootCont := hRootCont, hKey := ⟨aOpt, hgOpt, hToAlloc ▸ hFold⟩
      hWriteProps := fun _ => ⟨⟨o, hoMem, rfl⟩, (fun _ _ hC => by rw [hk] at hC; cases hC),
        ⟨outBoxesR[j], eOutBoxesR[j], hCurBoxAt,
          hEvR j _ _ (List.getElem?_eq_getElem hjLenOB) (List.getElem?_eq_getElem hjER),
          hOutDom j o outBufs[j] eOutBoxesR[j] hoAt (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hjER) c hcOb⟩⟩
      hReadProps := fun h => by cases h }, rfl, rfl⟩
  · -- Read cells
    rintro idOpt key hLt0 ⟨j, ob, o, c, hobAt, hoAt, _, _, hcOb, i, inp, ib, reqBox, hinpAt, hibAt, hReqOrig, hBkIb, cIn, aOpt, hcInReq, hcInCont, hgOpt, hFold⟩
    have hiS : i < sf.inputs.length := hSfP.inputs_len.symm ▸ (List.getElem?_eq_some_iff.mp hinpAt).1
    let sinp := sf.inputs[i]
    have hSinpAt : sf.inputs[i]? = some sinp := List.getElem?_eq_getElem hiS
    have hSinpP := hSfP.inputProps i sinp inp hSinpAt hinpAt
    have hOrigI : sinp.orig = inp := hSinpP.orig_eq
    have hinpMem : inp ∈ sf.orig.inputs := List.mem_of_getElem? hinpAt
    have hLkIb := hInOk.2 i (inputSymForUse oc.ctx.ap sinp.orig.buffer) ib (by rw [List.getElem?_map, hSinpAt]; rfl) hibAt
    have hMentI : stmtMentionsVar (inputSymForUse oc.ctx.ap inp.buffer) (.callStmt opId
        (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sf.orig.outputs.map (·.buffer))
        (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) = true := by
      simp only [stmtMentionsVar, Bool.or_eq_true, List.any_eq_true, beq_iff_eq]
      exact .inl (.inl ⟨inputSymForUse oc.ctx.ap inp.buffer, List.mem_map.mpr ⟨sinp, List.getElem_mem hiS, by rw [hOrigI]⟩, rfl⟩)
    obtain ⟨ib', hLkIb', hInP⟩ := hEnv.hBuf.hInUse inp.buffer (isDeclaredBuf_of_funcInput hsf hComp hinpMem) hMentI
    rw [hOrigI] at hLkIb; rw [hLkIb, Option.some.injEq] at hLkIb'; subst ib'
    obtain ⟨inBufExpr, hfin, _⟩ := hv.funcs_inputs_valid sf.orig hfMem inp hinpMem
    obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRootInfo, hChain, hMap⟩ := hInP.hOuterView idOpt hBkIb hLt0
    obtain ⟨hRootCont, hToAlloc⟩ := hMap cIn hcInCont
    refine ⟨{
      rCur := rCur, hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hAncRoot := hEnv.hSc.hAncRoot
      sf := sf, hSfMem := hsf, hComp := hComp
      envRaw := envRaw, hFoldInt := hEnv.hSc.hFoldInt, hAg0 := hEnv.hSc.hAg0
      hAncLV := hEnv.hSc.hAncLV, hAgRoot := hEnv.hSc.hAgRoot
      hRootCrops := hEnv.hRootCrops, hOwnedRaw := hEnv.hOwnedRaw
      tag? := tag?, hTagF := hTag
      bufSym := inp.buffer, bufExpr := inBufExpr, hFindBuf := hfin
      coord := cIn, isWrite := false
      idRaw := idRaw, rootBufRaw := rootBufRaw, toRootF := toRootF
      hφ := hφ, hRootInfo := hRootInfo, hChain := hChain
      hRootCont := hRootCont, hKey := ⟨aOpt, hgOpt, hToAlloc ▸ hFold⟩
      hWriteProps := fun h => by cases h
      hReadProps := fun _ => ⟨⟨inp, hinpMem, rfl⟩, fun _ hNotIn hNotConst prod hProd rAnc hAncR hAncP inBox eIn hInBox hEvIn => by
        obtain ⟨hInCropPlain, _, hOutSlicePlain⟩ := hv.call_inputs_plain sf.orig hfMem opId origScalars attrs hk inp hinpMem
        have hSinpSlicePlain : sinp.outputSlice.all Option.isNone = true := by
          rw [List.all_eq_true]; intro s? hs?; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
          have hSh := hSinpP.outputSlice_isSome d; rw [List.getElem?_eq_getElem hd, hgd] at hSh
          cases hOD : inp.outputSlice[d]? with
          | none => cases s? <;> simp_all
          | some os? => have := List.all_eq_true.mp hOutSlicePlain os? (List.mem_of_getElem? hOD); cases os? <;> cases s? <;> simp_all
        have hEvU : evalPureBox oc.ctx.opEnv.exprFns envRaw sinp.inputCrop = .ok (List.replicate sinp.inputCrop.length (none, none)) := by
          rw [evalPureBox_eq_ok_iff]; refine ⟨by simp, fun d iv eiv hiv heiv => ?_⟩
          have hdO : d < inp.inputCrop.length := hSinpP.inputCrop_len ▸ (List.getElem?_eq_some_iff.mp hiv).1
          obtain ⟨h1, h2, _⟩ := hSinpP.eval_inputCrop_dim oc.ctx.hSan d iv inp.inputCrop[d] hiv (List.getElem?_eq_getElem hdO)
          have hU := List.all_eq_true.mp hInCropPlain _ (List.getElem_mem hdO)
          simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
          simp only [List.getElem?_replicate] at heiv; split at heiv <;> simp_all [evalPureInterval]
          cases hm : iv.min <;> cases hM : iv.max <;> simp_all [bind, Except.bind]
        have hjER : j < eOutBoxesR.length := by
          have := (List.getElem?_eq_some_iff.mp hoAt).1; have := (list_mapM_option_eq_some_iff.mp hOBR).1; omega
        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfin
        exact input_in_scopeBounds_of_anc oc.ctx.hf hsf hEnv.hrLt (hComp ▸ .refl _)
          hEnv.hSc.hFoldInt hEnv.hSc.hAncLV hOBR hLenER hEvR hoAt (List.getElem?_eq_getElem hjER)
          (hOutDom j o ob eOutBoxesR[j] hoAt hobAt (List.getElem?_eq_getElem hjER) c hcOb)
          (List.getElem_mem hiS) (hOrigI.symm ▸ hfin) (hbMem.2 ▸ hNotIn) hNotConst (hbMem.2 ▸ hProd)
          (by rw [dropSlicedCoords_of_all_none hSinpSlicePlain c,
            evalPureBox_sanBounds_eq oc.ctx.ha oc.ctx.hSan hEnv.hSc.hAg0 hsf (List.getElem_mem hiS) (List.mem_of_getElem? hoAt) c, hOrigI]; exact hReqOrig)
          hEvU hcInReq (fun d lo? hi? hd => by simp only [List.getElem?_replicate] at hd; split at hd <;> simp_all; rcases hd with ⟨rfl, rfl⟩; simp)
          rAnc hAncR hAncP inBox eIn (hbMem.2 ▸ hInBox) hEvIn⟩ }, rfl, rfl⟩

private theorem lowerCopyPhase_at_copyStmt {copyOp copyOp' : Option CopyOpId} {srcX srcX' : List Expr}
    {origEnv env : Env} {origSrcBuf origDstBuf : BufferVal} {origPadBuf? : Option BufferVal}
    {origDstX dstX : List Var} {src dst : Var} {pad? : Option Var}
    (hPhase : LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
      (.copyStmt copyOp' src srcX' dst dstX pad?) env) :
    copyOp' = copyOp ∧ srcX' = srcX ∧
    ∃ nxt, LoweredCopySpec origEnv origSrcBuf origDstBuf origPadBuf? srcX origDstX src dst dstX pad? nxt env := by
  generalize hs : Stmt.copyStmt copyOp' src srcX' dst dstX pad? = s at hPhase
  cases hPhase with
  | @start src0 dst0 dstX0 pad0? nxt0 _ hSpec =>
    unfold lowerCopyStmt at hs
    split at hs
    · cases hs; exact ⟨rfl, rfl, nxt0, hSpec⟩
    · cases dstX0 with
      | nil => cases hs; exact ⟨rfl, rfl, nxt0, hSpec⟩
      | cons _ _ =>
        dsimp only at hs; split at hs
        · cases hs; exact ⟨rfl, rfl, nxt0, hSpec⟩
        · cases pad0? <;> (dsimp only at hs; cases hs)
  | afterSrcCloneNone _ _ | afterSrcClonePad _ | afterPadClone _ _
  | atLoopBodyNone _ _ | atLoopBodyPad _ _ | afterDstSlicePad _ _ _ _ => cases hs

private theorem mapM_evalPureInt_congr {fnEnv : PureExprEnv} {e₁ e₂ : Env} :
    ∀ {es : List Expr}, (∀ v, exprMentionsVarList v es = true → e₁ v = e₂ v) →
      es.mapM (evalPureInt fnEnv e₁) = es.mapM (evalPureInt fnEnv e₂)
  | [], _ => rfl
  | x :: rest, hAg => by
    rw [List.mapM_cons, List.mapM_cons]
    have hx : evalPureInt fnEnv e₁ x = evalPureInt fnEnv e₂ x := by
      unfold evalPureInt evalPureExpr
      rw [evalExpr_env_congr_mentions (fnEnv := fnEnv) (taskDone := fun _ => false) x e₁ e₂ {}
        (fun v hv => hAg v (by simp [exprMentionsVarList, hv]))]
    rw [hx, mapM_evalPureInt_congr fun v hv => hAg v (by simp [exprMentionsVarList, hv])]

private theorem copy_src_in_inputCrop {oc : OracleLoopCtx} {rCur : LoopRef}
    {envRawRoot envRaw origEnv : Env} {origSrcBuf origDstBuf : BufferVal} {origPadBuf? : Option BufferVal}
    (cm : CopyEdgeMeta oc envRawRoot rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf?)
    {cOut cSrc : Coord}
    (hMutS : IsMutableRoot oc.ctx cm.sinp.orig.buffer)
    (hSrcCont : origSrcBuf.ContainsCoord cSrc)
    (hcOC : MathBuf.CoordInOptBox cm.outCropBox cOut)
    (hEvRawSrc : (cm.sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
      (evalPureInt oc.ctx.opEnv.exprFns (bindOutputCoords envRaw cm.o.dims (dropSlicedCoords cm.sinp.outputSlice cOut))) = .ok cSrc) :
    ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns envRaw cm.sinp.inputCrop = .ok inCropBox ∧
      MathBuf.CoordInOptBox inCropBox cSrc := by
  have hv := oc.ctx.ha.resolved_valid
  have hSfP := oc.ctx.ha.sanFuncs_props cm.sf cm.hSfMem
  have hIdxLt : cm.idx < cm.sf.orig.inputs.length := by
    have := (List.getElem?_eq_some_iff.mp cm.hInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps cm.idx cm.sinp cm.sf.orig.inputs[cm.idx] cm.hInp (List.getElem?_eq_getElem hIdxLt)
  cases hImp : edgeInputCropImplied cm.o ((oc.ctx.spec.findBuffer? cm.o.buffer).map (·.dims.length) |>.getD 0) cm.sinp.orig with
  | false =>
    obtain ⟨inCropBox, hEvSan, hInBox⟩ := cm.hSrcInCrop hMutS (by simp [hImp]) cSrc hSrcCont
    exact ⟨inCropBox, (evalPureBox_agreeOn_scope hInpP.inputCrop_safe cm.hAg0).trans hEvSan, hInBox⟩
  | true =>
    obtain ⟨_, _, hDimsNd, _⟩ := hv.funcs_outputs_valid cm.sf.orig hSfP.orig_mem cm.o (by simp [cm.hOut])
    have hPointOrig : ∀ iv ∈ cm.sinp.orig.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
      (hv.copy_struct cm.sf.orig hSfP.orig_mem cm.copyOp cm.isPadded cm.hKind).2.1 cm.sinp.orig (hInpP.orig_eq ▸ List.getElem_mem hIdxLt)
    have hPointSan : ∀ iv ∈ cm.sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e := fun iv hiv =>
      let ⟨e, h1, h2, _⟩ := (hSfP.copyProps cm.copyOp cm.isPadded cm.hKind).point_bounds cm.sinp (List.mem_of_getElem? cm.hInp) iv hiv
      ⟨e, h1, h2⟩
    have hBoxRaw : evalPureBox oc.ctx.opEnv.exprFns
        (bindOutputCoords envRaw cm.o.dims (dropSlicedCoords cm.sinp.outputSlice cOut)) cm.sinp.bounds =
        .ok (cSrc.map fun v => (some v, some v)) :=
      (pointBox_eval_iff_mapM hPointSan).mpr hEvRawSrc
    have hBoxRoot : evalPureBox oc.ctx.opEnv.exprFns
        (bindOutputCoords oc.ctx.rootEnv cm.o.dims (dropSlicedCoords cm.sinp.orig.outputSlice cOut)) cm.sinp.orig.bounds =
        .ok (cSrc.map fun v => (some v, some v)) := by
      have hDropEq : dropSlicedCoords cm.sinp.outputSlice cOut = dropSlicedCoords cm.sinp.orig.outputSlice cOut :=
        dropSlicedCoords_eq_of_shape cOut (fun d => hInpP.orig_eq ▸ hInpP.outputSlice_isSome d)
      rw [← hDropEq, ← evalPureBox_sanBounds_eq oc.ctx.ha oc.ctx.hSan cm.hAg0 cm.hSfMem
        (List.mem_of_getElem? cm.hInp) (by simp [cm.hOut])]
      exact hBoxRaw
    have hEvRootSrc := pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hPointOrig iv hiv; ⟨e, h1⟩)
      ((pointBox_eval_iff_mapM hPointOrig).mp hBoxRoot)
    have hEvOCRoot : evalPureBox oc.ctx.opEnv.exprFns oc.ctx.rootEnv cm.sinp.orig.outputCrop = .ok cm.outCropBox := by
      rw [hInpP.orig_eq, ← hInpP.eval_outputCrop oc.ctx.hSan]; exact cm.hEvOC
    obtain ⟨inCropBox, hEvICRoot, hInIC⟩ := edgeInputCropImplied_sound hImp hDimsNd
      (hInpP.orig_eq ▸ hInpP.orig_outputCrop_pure oc.ctx.hSan) hEvOCRoot hcOC hEvRootSrc
    exact ⟨inCropBox, by
      rw [evalPureBox_agreeOn_scope hInpP.inputCrop_safe cm.hAg0, hInpP.eval_inputCrop oc.ctx.hSan, ← hInpP.orig_eq]
      exact hEvICRoot, hInIC⟩

private theorem copyEdgeMeta_padSpec_some {oc : OracleLoopCtx} {envRawRoot : Env} {rCur : LoopRef}
    {envRaw origEnv : Env} {origSrcBuf origDstBuf origPadBuf : BufferVal}
    (cm : CopyEdgeMeta oc envRawRoot rCur envRaw origEnv origSrcBuf origDstBuf (some origPadBuf)) :
    cm.isPadded = true ∧ ∃ padInp, cm.sf.inputs = [cm.sinp, padInp] ∧
      OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw padInp.orig.buffer origPadBuf := by
  rcases cm with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, isPadded, _, _, _, hPadSpec, _⟩
  cases isPadded with
  | false => exact False.elim hPadSpec
  | true => exact ⟨rfl, hPadSpec.2⟩

/-- Extract certified footprint, ownership, and `OuterAccessSpec` for any `.copyStmt` step
    satisfying `ExecStmtSpec.lowerCopy`. -/
theorem extract_copy_footprint_and_access {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {owner : TaskId → Nat} {ao : AllocId → Nat}
    {tag? : Option (StageTag oc)} {rCur : LoopRef}
    {envRaw origEnv env : Env} {origSrcBuf origDstBuf : BufferVal} {origPadBuf? : Option BufferVal}
    {copyOp' : Option CopyOpId} {src dst : Var} {srcX' : List Expr} {dstX : List Var} {pad? : Option Var}
    {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} {sh' : RuntimeState}
    {tid : TaskId} {cs cs' : ConcState} {k : List KontFrame}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv oc.N₀ owner ao cs)
    (hTidPos : 1 ≤ tid.id) (hOwn : owner tid = w)
    (cm : CopyEdgeMeta oc envRawRoot rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf?)
    (hTag : StageTagFuncOk oc rCur tag? cm.sf.orig.id)
    (hPhase : LowerCopyPhase cm.copyOp (cm.sinp.bounds.map fun iv => iv.min.getD (.const 0))
      origEnv origSrcBuf origDstBuf origPadBuf? cm.o.dims (.copyStmt copyOp' src srcX' dst dstX pad?) env)
    (hAt : cs.tasks[tid.id]? = some (.running (.copyStmt copyOp' src srcX' dst dstX pad?) env k))
    (hSrc : env.lookupBuf src = some srcBuf) (hDst : env.lookupBuf dst = some dstBuf)
    (hPad : match (generalizing := false) pad? with
      | none => padBuf? = none | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb)
    (hCopy : execCopyStmt oc.ctx.opEnv.exprFns cs.isTaskDone env cs.shared srcBuf srcX' dstBuf dstX padBuf? = .ok sh')
    (hCs' : cs' = { cs.setTask tid (.returnOk k) with shared := sh' }) :
    ∃ fp : StepFootprint,
      StepHasFootprint oc.ctx.opEnv tid false cs cs' fp ∧
      StepFootprintOwned oc.N₀ w ao cs.shared.heap.allocs.length cs tid fp ∧
      fp.semPtrs = [] ∧
      (∀ idOpt key, idOpt.id < oc.N₀ → fp.W (idOpt, key) →
        ∃ acc : OuterAccessSpec oc w envRawRoot idOpt key cs.shared.heap, acc.isWrite = true ∧ acc.tag? = tag?) ∧
      (∀ idOpt key, idOpt.id < oc.N₀ → fp.R (idOpt, key) →
        ∃ acc : OuterAccessSpec oc w envRawRoot idOpt key cs.shared.heap, acc.isWrite = false ∧ acc.tag? = tag?) := by
  subst hCs'
  obtain ⟨rfl, rfl, nxt, hSpec⟩ := lowerCopyPhase_at_copyStmt hPhase
  have hv := oc.ctx.ha.resolved_valid
  have hSfP := oc.ctx.ha.sanFuncs_props cm.sf cm.hSfMem
  have hfMem := hSfP.orig_mem
  have hr1 : 1 ≤ rCur :=
    Nat.le_trans oc.hRoot1 (LoopNest.Ancestor_le hv.tree_wf
      (cm.hComp ▸ (hv.func_scopes_valid cm.sf.orig hfMem).2.1) cm.hAncRoot)
  have hrLt : rCur < oc.ctx.spec.loops.size := cm.hComp ▸ (hv.func_scopes_valid cm.sf.orig hfMem).2.1
  have hSrcEq : srcBuf = origSrcBuf := Option.some.inj (hSrc.symm.trans hSpec.src_lookup)
  subst srcBuf
  obtain ⟨dstBuf', pref, hDstLk', _, hDstContRel, hDstCoordRel, hBindRel, hPadRel⟩ := hSpec.dst_rel
  rw [hDst, Option.some.injEq] at hDstLk'; subst dstBuf'
  let srcX := cm.sinp.bounds.map fun iv => iv.min.getD (.const 0)
  let fp : StepFootprint :=
    { R := copyReadCells oc.ctx.opEnv.exprFns env origSrcBuf srcX dstBuf dstX padBuf? cs.shared.heap
      W := copyWriteCells dstBuf cs.shared.heap
      L := copyLiveIds origSrcBuf dstBuf padBuf?
      freed? := none, semPtrs := [], joinChildren := [] }
  have hFP := stepHasFootprint_copy hInv.wf hAt hSrc hDst hPad hCopy
  have hOwned : StepFootprintOwned oc.N₀ w ao cs.shared.heap.allocs.length cs tid fp := by
    refine stepFootprintOwned_of_heapRW hInv hAl hTidPos hOwn hAt (fun id hL => ?_)
      (fun id key hR => by rcases hR.2.2 with ⟨_, _, _, _, (⟨hBk, _⟩ | ⟨_, pb, hpb, hBk, _⟩)⟩; exact .inl hBk; exact .inr (.inr ⟨pb, hpb, hBk⟩))
      (fun id key hW => .inr (.inl hW.1))
    rcases hL with hS | hD | ⟨pb, hpb, hBk⟩
    · exact ⟨src, origSrcBuf, hSrc, hS⟩
    · exact ⟨dst, dstBuf, hDst, hD⟩
    · cases pad? with
      | none => rw [hPad] at hpb; cases hpb
      | some pv => obtain ⟨pb', hLkP, hEqP⟩ := hPad; rw [hEqP, Option.some.injEq] at hpb; subst pb'; exact ⟨pv, pb, hLkP, hBk⟩
  have hMutO : IsMutableRoot oc.ctx cm.o.buffer :=
    isMutableRoot_of_copyEdge cm.hSfMem cm.hKind cm.hOut cm.hInp cm.hNotElim
  have hProdO : oc.ctx.spec.findProducer? cm.o.buffer = some cm.sf.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, cm.o, by simp [cm.hOut], rfl⟩
  have hCompAnc : oc.ctx.spec.loops.Ancestor rCur (oc.ctx.ap.resolved.computeAt cm.sf.orig.id) := by
    rw [cm.hComp]; exact .refl _
  obtain ⟨curBoxO, eCurBoxO, hCurBoxO, hEvCurBoxO, hDomCurO⟩ :=
    cm.hDstCur.hCurDom hMutO ⟨cm.sf.orig, hProdO, hCompAnc⟩
  simp only [Bool.false_eq_true, ↓reduceIte] at hCurBoxO
  refine ⟨fp, hFP, hOwned, rfl, ?_, ?_⟩
  · -- Write cells
    rintro idOpt key hLt0 ⟨hBkDst, _, hNNDst, aOpt, c, hgOpt, hcDst, hFold⟩
    have hOrigC : (!origDstBuf.isNull && origDstBuf.containsCoord (pref ++ c)) = true := by
      rw [← hDstContRel c, hNNDst, (containsCoord_iff dstBuf c).mpr hcDst]; rfl
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hOrigC
    obtain ⟨hOrigNN, hOrigCont⟩ : origDstBuf.isNull = false ∧ origDstBuf.ContainsCoord (pref ++ c) :=
      ⟨hOrigC.1, (containsCoord_iff origDstBuf (pref ++ c)).mp hOrigC.2⟩
    obtain ⟨hBkD, hCoordD⟩ := hDstCoordRel c hNNDst hcDst
    let cOut := if cm.sinp.outputSlice.any Option.isSome then insertSlicedCoords cm.sliceVals (pref ++ c) else pref ++ c
    obtain ⟨hBk0, hCoord0, hcOut0, hcOC, hSlEq, _⟩ := cm.hDstLift (pref ++ c) hOrigNN hOrigCont
    have hBk0Alloc : cm.dstBuf0.backing = .alloc idOpt := hBk0.trans (hBkD.symm.trans hBkDst)
    obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRootInfo, hChain, hMap⟩ := cm.hDstCur.hOuterView idOpt hBk0Alloc hLt0
    obtain ⟨hRootCont, hToAlloc⟩ := hMap cOut hcOut0
    obtain ⟨outBufExpr, hfbo, _⟩ := hv.funcs_outputs_valid cm.sf.orig hfMem cm.o (by simp [cm.hOut])
    refine ⟨{
      rCur := rCur, hr1 := hr1, hrLt := hrLt, hAncRoot := cm.hAncRoot
      sf := cm.sf, hSfMem := cm.hSfMem, hComp := cm.hComp
      envRaw := envRaw, hFoldInt := cm.hFoldInt, hAg0 := cm.hAg0
      hAncLV := cm.hAncLV, hAgRoot := cm.hAgRoot
      hRootCrops := cm.hRootCrops, hOwnedRaw := cm.hOwnedRaw
      tag? := tag?, hTagF := hTag
      bufSym := cm.o.buffer, bufExpr := outBufExpr, hFindBuf := hfbo
      coord := cOut, isWrite := true
      idRaw := idRaw, rootBufRaw := rootBufRaw, toRootF := toRootF
      hφ := hφ, hRootInfo := hRootInfo, hChain := hChain
      hRootCont := hRootCont, hKey := ⟨aOpt, hgOpt, by rw [← hToAlloc, ← hCoord0, ← hCoordD]; exact hFold⟩
      hWriteProps := fun _ => ⟨⟨cm.o, by simp [cm.hOut], rfl⟩, fun copyOp isPadded hk' => by
        rw [cm.hKind, FuncKind.copy.injEq] at hk'; rcases hk' with ⟨rfl, rfl⟩
        exact ⟨cm.o, cm.sinp, cm.idx, cm.outCropBox, cm.sliceVals, cm.hOut, rfl, cm.hInp,
          cm.hNotElim, cm.hEvOC, hcOC, cm.hEvOS, hSlEq⟩,
        ⟨curBoxO, eCurBoxO, hCurBoxO, hEvCurBoxO, hDomCurO cOut hcOut0⟩⟩
      hReadProps := fun h => by cases h }, rfl, rfl⟩
  · -- Read cells (`src` or `pad`)
    rintro idOpt key hLt0 ⟨_, hNNDst, c, hcAll, cSrc, hEvSrc, hCase⟩
    have hcDst : dstBuf.ContainsCoord c := containsCoord_of_mem_allCoords hcAll
    have hOrigC : (!origDstBuf.isNull && origDstBuf.containsCoord (pref ++ c)) = true := by
      rw [← hDstContRel c, hNNDst, (containsCoord_iff dstBuf c).mpr hcDst]; rfl
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hOrigC
    obtain ⟨hOrigNN, hOrigCont⟩ : origDstBuf.isNull = false ∧ origDstBuf.ContainsCoord (pref ++ c) :=
      ⟨hOrigC.1, (containsCoord_iff origDstBuf (pref ++ c)).mp hOrigC.2⟩
    rcases hCase with ⟨hBkSrc, _, hcSrc, aOpt, hgOpt, hFold⟩ | ⟨_, pb, hpbEq, hBkPb, hNNPb, hcPb, aOpt, hgOpt, hFold⟩
    · -- `src` read
      let cOut := if cm.sinp.outputSlice.any Option.isSome then insertSlicedCoords cm.sliceVals (pref ++ c) else pref ++ c
      obtain ⟨_, _, hcOut0, hcOC, _, hSrcLift⟩ := cm.hDstLift (pref ++ c) hOrigNN hOrigCont
      have hEvOrigSrc : srcX.mapM (evalPureInt oc.ctx.opEnv.exprFns (bindOutputCoords origEnv cm.o.dims (pref ++ c))) = .ok cSrc := by
        rw [← mapM_evalPureInt_congr (hBindRel c)]; exact hEvSrc
      have hEvRawSrc := hSrcLift cSrc hEvOrigSrc
      obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRootInfo, hChain, hMap⟩ := cm.hSrcView idOpt hBkSrc hLt0
      obtain ⟨hRootCont, hToAlloc⟩ := hMap cSrc hcSrc
      have hIdxLt : cm.idx < cm.sf.orig.inputs.length := by
        have := (List.getElem?_eq_some_iff.mp cm.hInp).1; have := hSfP.inputs_len; omega
      have hInpP := hSfP.inputProps cm.idx cm.sinp cm.sf.orig.inputs[cm.idx] cm.hInp (List.getElem?_eq_getElem hIdxLt)
      have hSrcMem : cm.sinp.orig ∈ cm.sf.orig.inputs := hInpP.orig_eq ▸ List.getElem_mem hIdxLt
      obtain ⟨srcBufExpr, hfbs, _⟩ := hv.funcs_inputs_valid cm.sf.orig hfMem cm.sinp.orig hSrcMem
      have hPointSan : ∀ iv ∈ cm.sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e := fun iv hiv =>
        let ⟨e, h1, h2, _⟩ := (hSfP.copyProps cm.copyOp cm.isPadded cm.hKind).point_bounds cm.sinp (List.mem_of_getElem? cm.hInp) iv hiv
        ⟨e, h1, h2⟩
      refine ⟨{
        rCur := rCur, hr1 := hr1, hrLt := hrLt, hAncRoot := cm.hAncRoot
        sf := cm.sf, hSfMem := cm.hSfMem, hComp := cm.hComp
        envRaw := envRaw, hFoldInt := cm.hFoldInt, hAg0 := cm.hAg0
        hAncLV := cm.hAncLV, hAgRoot := cm.hAgRoot
        hRootCrops := cm.hRootCrops, hOwnedRaw := cm.hOwnedRaw
        tag? := tag?, hTagF := hTag
        bufSym := cm.sinp.orig.buffer, bufExpr := srcBufExpr, hFindBuf := hfbs
        coord := cSrc, isWrite := false
        idRaw := idRaw, rootBufRaw := rootBufRaw, toRootF := toRootF
        hφ := hφ, hRootInfo := hRootInfo, hChain := hChain
        hRootCont := hRootCont, hKey := ⟨aOpt, hgOpt, hToAlloc ▸ hFold⟩
        hWriteProps := fun h => by cases h
        hReadProps := fun _ => ⟨⟨cm.sinp.orig, hSrcMem, rfl⟩, fun hMutS hNotIn hNotConst prod hProd rAnc hAncR hAncP inBox eIn hInBox hEvIn => by
          obtain ⟨inCropBox, hEvIC, hInIC⟩ := copy_src_in_inputCrop cm hMutS hcSrc hcOC hEvRawSrc
          have hOBR : cm.sf.orig.outputs.mapM (fun o => oc.ctx.fp.curBoundsAt rCur o.buffer) = some [curBoxO] := by
            simp [cm.hOut, hCurBoxO, bind, Option.bind, pure]
          have hEvRSing : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)), ([curBoxO])[k]? = some ob → ([eCurBoxO])[k]? = some eob →
              evalPureBox oc.ctx.opEnv.exprFns envRaw ob = .ok eob := fun k _ _ h1 h2 => by
            cases k with | zero => simp at h1 h2; subst_vars; exact hEvCurBoxO | succ _ => simp at h1
          have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
          exact input_in_scopeBounds_of_anc oc.ctx.hf cm.hSfMem hrLt hCompAnc
            cm.hFoldInt cm.hAncLV hOBR rfl hEvRSing (j := 0) (by simp [cm.hOut]) rfl (hDomCurO cOut hcOut0)
            (List.mem_of_getElem? cm.hInp) hfbs (hbMem.2 ▸ hNotIn) hNotConst (hbMem.2 ▸ hProd)
            ((pointBox_eval_iff_mapM hPointSan).mpr hEvRawSrc) hEvIC (pointBox_coordInOptBox cSrc) hInIC
            rAnc hAncR hAncP inBox eIn (hbMem.2 ▸ hInBox) hEvIn⟩ }, rfl, rfl⟩
    · -- `pad` read
      cases pad? with
      | none => rw [hPad] at hpbEq; cases hpbEq
      | some pv =>
        obtain ⟨pb', hLkPb, hEqPb⟩ := hPad; rw [hEqPb, Option.some.injEq] at hpbEq; subst pb'
        cases origPadBuf? with
        | none => exact False.elim hPadRel
        | some origPadBuf =>
          obtain ⟨pb2, hLkPb2, hPContRel, hPCoordRel⟩ := hPadRel
          rw [hLkPb, Option.some.injEq] at hLkPb2; subst pb2
          have hOrigPC : (!origPadBuf.isNull && origPadBuf.containsCoord (pref ++ c)) = true := by
            rw [← hPContRel c, hNNPb, (containsCoord_iff pb c).mpr hcPb]; rfl
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hOrigPC
          have hOrigPCont : origPadBuf.ContainsCoord (pref ++ c) := (containsCoord_iff origPadBuf (pref ++ c)).mp hOrigPC.2
          obtain ⟨hBkP, hCoordP⟩ := hPCoordRel c hNNPb hcPb
          obtain ⟨hIsPad, padInp, hInpsS, hPadView⟩ := copyEdgeMeta_padSpec_some cm
          have hPadInMem : padInp.orig ∈ cm.sf.orig.inputs := by
            have h1Lt : 1 < cm.sf.orig.inputs.length := by have := hSfP.inputs_len; rw [hInpsS] at this; simp at this; omega
            exact (hSfP.inputProps 1 padInp cm.sf.orig.inputs[1] (by simp [hInpsS]) (List.getElem?_eq_getElem h1Lt)).orig_eq ▸ List.getElem_mem h1Lt
          obtain ⟨padBufExpr, hfpb, _⟩ := hv.funcs_inputs_valid cm.sf.orig hfMem padInp.orig hPadInMem
          obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRootInfo, hChain, hMap⟩ := hPadView idOpt (hBkP.symm.trans hBkPb) hLt0
          obtain ⟨hRootCont, hToAlloc⟩ := hMap (pref ++ c) hOrigPCont
          have hDst0Cont : cm.dstBuf0.ContainsCoord (pref ++ c) := cm.hPadLift hIsPad origPadBuf rfl (pref ++ c) hOrigCont
          refine ⟨{
            rCur := rCur, hr1 := hr1, hrLt := hrLt, hAncRoot := cm.hAncRoot
            sf := cm.sf, hSfMem := cm.hSfMem, hComp := cm.hComp
            envRaw := envRaw, hFoldInt := cm.hFoldInt, hAg0 := cm.hAg0
            hAncLV := cm.hAncLV, hAgRoot := cm.hAgRoot
            hRootCrops := cm.hRootCrops, hOwnedRaw := cm.hOwnedRaw
            tag? := tag?, hTagF := hTag
            bufSym := padInp.orig.buffer, bufExpr := padBufExpr, hFindBuf := hfpb
            coord := pref ++ c, isWrite := false
            idRaw := idRaw, rootBufRaw := rootBufRaw, toRootF := toRootF
            hφ := hφ, hRootInfo := hRootInfo, hChain := hChain
            hRootCont := hRootCont, hKey := ⟨aOpt, hgOpt, by rw [← hToAlloc, ← hCoordP]; exact hFold⟩
            hWriteProps := fun h => by cases h
            hReadProps := fun _ => ⟨⟨padInp.orig, hPadInMem, rfl⟩, fun _ hNotIn hNotConst prod hProd rAnc hAncR hAncP inBox eIn hInBox hEvIn => by
              have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpb
              exact pad_in_scopeBounds_of_anc oc.ctx.hf cm.hSfMem (hIsPad ▸ cm.hKind) cm.hOut hInpsS
                hrLt hCompAnc cm.hFoldInt cm.hAncLV hCurBoxO hEvCurBoxO (hDomCurO (pref ++ c) hDst0Cont)
                hfpb (hbMem.2 ▸ hNotIn) hNotConst (hbMem.2 ▸ hProd)
                rAnc hAncR hAncP inBox eIn (hbMem.2 ▸ hInBox) hEvIn⟩ }, rfl, rfl⟩

end Slinky.Builder
