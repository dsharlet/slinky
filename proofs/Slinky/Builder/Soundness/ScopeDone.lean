/-
LoopNest LCA, node lookup, ScopePreDone, ScopePostDone, and SlideCarryInv.
-/

module

public import Slinky.Builder.Soundness.RootExtCover
public import Slinky.Builder.Soundness.StmtSpec

@[expose] public section

namespace Slinky.Builder

/-! ### Section 5: Scope Tree Invariants, `emitBufferDecl`, Loop Crops, and `makeLoop` -/
/-! #### Section 5a: LoopNest LCA, Node Lookup, `ScopePreDone`, and `ScopePostDone` -/

private theorem LoopNest.child_anc_props {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {a c x : LoopRef} (hc0 : c ≠ 0) (hcLt : c < nest.size) (hcp : nest.parentOf c = a)
    (hxLt : x < nest.size) (hcx : nest.Ancestor c x) :
    x ≠ a ∧ nest.Ancestor a x ∧ nest.directChildOf a x = some c ∧
    ∀ fid, scopeItemOf nest a x fid = some (.childLoop c) := by
  have hne : x ≠ a := fun h => Nat.not_le.mpr (hcp ▸ LoopNest.parentOf_lt hwf hc0 hcLt) (h ▸ LoopNest.Ancestor_le hwf hxLt hcx)
  have hax : nest.Ancestor a x := .trans (.step hc0 (hcp ▸ .refl _)) hcx
  obtain ⟨c', hc', hc'0, _, hc'p, hc'a⟩ := LoopNest.directChildOf_exists hwf hxLt hne.symm hax
  have hdc : nest.directChildOf a x = some c := LoopNest.directChildOf_unique hwf hxLt hc'0 hc'p hc'a hc0 hcp hcx ▸ hc'
  exact ⟨hne, hax, hdc, fun fid => by simp [scopeItemOf, beq_false_of_ne hne, hdc]⟩
private theorem split_nodup_idx {α : Type _} [BEq α] [LawfulBEq α] {xs a b : List α} {it : α}
    (hnd : xs.Nodup) (hSplit : xs = a ++ it :: b) :
    it ∉ a ∧ (∀ {x i1 i2}, idxOf? xs x = some i1 → idxOf? xs it = some i2 → i1 < i2 → x ∈ a) ∧
    (∀ {x}, x ∈ a → ∃ i1 i2, idxOf? xs x = some i1 ∧ idxOf? xs it = some i2 ∧ i1 < i2) := by
  have hIdxIt : idxOf? xs it = some a.length :=
    idxOf?_eq_some_of_nodup hnd (by rw [hSplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl)
  refine ⟨fun hm => (List.nodup_append.mp (hSplit ▸ hnd)).2.2 it hm it List.mem_cons_self rfl, fun {x i1 i2} h1 h2 hlt => ?_, fun {x} hm => ?_⟩
  · rw [hIdxIt, Option.some.injEq] at h2; have hg := idxOf?_some_getElem? h1
    rw [hSplit, List.getElem?_append_left (by omega)] at hg; exact List.mem_of_getElem? hg
  · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hm
    exact ⟨k, a.length, idxOf?_eq_some_of_nodup hnd (by rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]), hIdxIt, hk⟩
private theorem coordInOptBox_set {eCur : List (Option Int × Option Int)} {dim : Nat} {lo hi : Int} {c : Coord}
    (hdim : dim < eCur.length) :
    MathBuf.CoordInOptBox (eCur.set dim (some lo, some hi)) c ↔ (lo ≤ c.getD dim 0 ∧ c.getD dim 0 ≤ hi) ∧
      ∀ d lo? hi?, d ≠ dim → eCur[d]? = some (lo?, hi?) →
        (∀ l, lo? = some l → l ≤ c.getD d 0) ∧ (∀ u, hi? = some u → c.getD d 0 ≤ u) :=
  ⟨fun h => let hD := h dim _ _ (List.getElem?_set_self hdim)
     ⟨⟨hD.1 lo rfl, hD.2 hi rfl⟩, fun d lo? hi? hne hd => h d lo? hi? (by rw [List.getElem?_set_ne hne.symm]; exact hd)⟩,
   fun ⟨⟨hLo, hHi⟩, hOth⟩ d lo? hi? hd => by
     by_cases hdd : d = dim
     · subst d; rw [List.getElem?_set_self hdim, Option.some.injEq, Prod.mk.injEq] at hd; rcases hd with ⟨rfl, rfl⟩
       exact ⟨fun _ h => by cases h; exact hLo, fun _ h => by cases h; exact hHi⟩
     · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd; exact hOth d lo? hi? hdd hd⟩
private theorem evalPureBox_bounded_getElem? {fnEnv : PureExprEnv} {ρ : Env} {box : BoxExpr}
    {ebox : List (Option Int × Option Int)} {d : Nat}
    (hEv : evalPureBox fnEnv ρ box = .ok ebox) (hBnd : box.all isBoundedInterval = true) (hd : d < box.length) :
    ∃ lo hi, ebox[d]? = some (some lo, some hi) := by
  obtain ⟨hLen, hMap⟩ := evalPureBox_eq_ok_iff.mp hEv; have hBI := List.all_eq_true.mp hBnd box[d] (List.getElem_mem hd)
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBI; rcases hgd : ebox[d]'(by omega) with ⟨lo?, hi?⟩
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp (hMap d box[d] _ (List.getElem?_eq_getElem hd) (by rw [List.getElem?_eq_getElem (by omega), hgd]))
  obtain ⟨⟨_, hL⟩, ⟨_, hH⟩⟩ := hBI; rw [hL] at hLo; rw [hH] at hHi
  cases lo? <;> cases hi? <;> simp only [OptEndpointEval] at hLo hHi; exact ⟨_, _, by rw [List.getElem?_eq_getElem (by omega), hgd]⟩

theorem LoopNest.Ancestor_zero_of_lt {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {r : LoopRef}, r < nest.size → nest.Ancestor 0 r := by
  intro r; induction r using Nat.strong_induction_on with
  | ind r ih => intro hr; by_cases hr0 : r = 0; · subst hr0; exact .refl 0
                · have hplt := LoopNest.parentOf_lt hwf hr0 hr; exact .step hr0 (ih _ hplt (Nat.lt_trans hplt hr))

theorem LoopNest.exists_lca {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {u v : LoopRef}, u < nest.size → v < nest.size →
      ∃ a : LoopRef, a < nest.size ∧ nest.Ancestor a u ∧ nest.Ancestor a v ∧
        (a ≠ u → a ≠ v → nest.directChildOf a u ≠ nest.directChildOf a v) := by
  intro u; induction u using Nat.strong_induction_on with
  | ind u ih =>
    intro v hu hv; by_cases huv : nest.isAncestor u v = true
    · exact ⟨u, hu, .refl u, (LoopNest.isAncestor_iff_Ancestor hwf hv).mp huv, fun h _ => absurd rfl h⟩
    · have hNotAnc : ¬ nest.Ancestor u v := fun h => huv ((LoopNest.isAncestor_iff_Ancestor hwf hv).mpr h)
      have hu0 : u ≠ 0 := fun h0 => hNotAnc (h0 ▸ LoopNest.Ancestor_zero_of_lt hwf hv)
      have hplt := LoopNest.parentOf_lt hwf hu0 hu; have hpLt := Nat.lt_trans hplt hu
      obtain ⟨a, haLt, haP, haV, haMax⟩ := ih _ hplt hpLt hv
      refine ⟨a, haLt, .step hu0 haP, haV, fun hau hav hEq => ?_⟩
      obtain ⟨c, hcu, hc0, _, hcp, hcaU⟩ := LoopNest.directChildOf_exists hwf hu hau (.step hu0 haP)
      have hcv : nest.directChildOf a v = some c := hEq.symm.trans hcu
      have hcaV := (LoopNest.directChildOf_spec hwf hv hcv).2.2.2
      have hcaP := (LoopNest.Ancestor_parentOf_of_ne (fun h => hNotAnc (by rw [← h]; exact hcaV)) hcaU).2
      have haNeP : a ≠ nest.parentOf u := fun h => Nat.not_lt.mpr (LoopNest.Ancestor_le hwf hpLt hcaP)
        (h ▸ hcp ▸ LoopNest.parentOf_lt hwf hc0 (LoopNest.Ancestor_lt_size hwf hu hcaU))
      obtain ⟨c', hc'P, hc'0, _, hc'p, hc'a⟩ := LoopNest.directChildOf_exists hwf hpLt haNeP haP
      cases LoopNest.directChildOf_unique hwf hpLt hc'0 hc'p hc'a hc0 hcp hcaP
      exact haMax haNeP hav (hc'P.trans hcv.symm)

theorem findNode?_eq_some_iff {ap : AnalyzedPipeline} (hnd : (ap.nodes.map (·.sym)).Nodup)
    {v : Var} {n : BufferNode} : ap.findNode? v = some n ↔ n ∈ ap.nodes ∧ n.sym = v :=
  list_find?_eq_some_of_nodup_key hnd

theorem mem_nodes_spec_buf {spec : PipelineSpec} {ap : AnalyzedPipeline} (ha : AnalyzedValid spec ap)
    {n : BufferNode} (hn : n ∈ ap.nodes) : n.expr ∈ spec.buffers ∧ n.expr.sym = n.sym ∧ ap.findNode? n.sym = some n :=
  let hfn := (findNode?_eq_some_iff ha.nodes_nodup).mpr ⟨hn, rfl⟩
  let h := ha.findNode?_info hfn; ⟨h.expr_mem, h.expr_sym_eq, hfn⟩

/-- Variant of `findNode?_basic` exposing `n.expr.sym = sym` in the first component. -/
theorem findNode?_expr_basic {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sym : Var} {n : BufferNode} (hFind : fp.base.findNode? sym = some n) :
    n.expr.sym = sym ∧ n.expr ∈ spec.buffers ∧ n.isInput = decide (sym ∈ spec.inputs) ∧
    n.isOutput = decide (sym ∈ spec.outputs) ∧ n.isConstant = n.expr.constant.isSome ∧ n.storeAt = fp.base.resolved.storeAt sym :=
  let h := findNode?_basic hfv hFind; ⟨h.expr_sym_eq, h.expr_mem, h.isInput_eq, h.isOutput_eq, h.isConstant_eq, h.storeAt_eq⟩

/-- Buffer `v` escapes scope `r` iff it is an external output or consumed by some func outside `r`. -/
def EscapesScope (ctx : SimCtx) (r : LoopRef) (v : Var) : Prop :=
  v ∈ ctx.spec.outputs ∨
  ∃ g ∈ ctx.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = v) ∧ ¬ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt g.id)

/-- Every internal buffer stored at an ancestor of `r` is live in `live`. -/
def LiveComplete (ctx : SimCtx) (r : LoopRef) (live : LiveMap) : Prop :=
  ∀ b, IsInternalBuf ctx.spec b → ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true

/-- Live-map precondition immediately before allocating `scopeOwnedNodes ap r` at scope `r`. -/
def LiveBeforeScope (ctx : SimCtx) (r : LoopRef) (live : LiveMap) : Prop :=
  (∀ b : BufferExpr, IsInternalBuf ctx.spec b → ctx.ap.resolved.storeAt b.sym ≠ r →
    ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true) ∧
  (∀ b : BufferExpr, ctx.ap.resolved.storeAt b.sym = r → live b.sym = none)

theorem liveBeforeScope_of_parent {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hInv : SimInv ctx (ctx.spec.loops.parentOf r) env live done st)
    (hLC : LiveComplete ctx (ctx.spec.loops.parentOf r) live) : LiveBeforeScope ctx r live := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun b hb hne hAnc => hLC b hb (LoopNest.Ancestor_parentOf_of_ne hne hAnc).2, fun b hStEq => ?_⟩
  cases hLv : live b.sym with
  | none => rfl
  | some info =>
    obtain ⟨_, _, _, hStAnc⟩ := hInv.hLiveSound b.sym info hLv
    have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
    have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hrLt) hStAnc
    rw [hStEq] at hLe; exact absurd hParLt (Nat.not_lt.mpr hLe)

/-- Every box returned by `scopeDoneBoundsAt fp r b.sym` is `BoxSafe (OkVarAtFoldScope fp r)`. -/
theorem scopeDoneBoundsAt_safe {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size)
    {b : BufferExpr} (hb : b ∈ spec.buffers) {ob : BoxExpr} (hOb : scopeDoneBoundsAt fp r b.sym = some ob) :
    BoxSafe (OkVarAtFoldScope fp r) ob := by
  obtain ⟨_, _, hRaw, hCur, _, _, hRawSafe, hCurSafe, _⟩ := hf.bounds_complete r hr b hb
  unfold scopeDoneBoundsAt at hOb
  cases hSl : fp.slideInfoOf b.sym with | none => simp_all | some si => simp only [hSl] at hOb; split at hOb <;> simp_all

/-- Lift `rawBoundsAt r` to any ancestor `anc` of `r` for ANY non-input buffer `b` (consumed or unconsumed). -/
theorem rawBounds_to_anc_any {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers) (hni : b.sym ∉ spec.inputs)
    {r anc : LoopRef} (hr : r < spec.loops.size) (hAnc : spec.loops.Ancestor anc r)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv) {rawBox : BoxExpr} {eRaw : List (Option Int × Option Int)}
    (hRaw : fp.rawBoundsAt r b.sym = some rawBox) (hEvRaw : evalPureBox fnEnv curEnv rawBox = .ok eRaw) :
    ∃ ancBox eAnc, fp.rawBoundsAt anc b.sym = some ancBox ∧ evalPureBox fnEnv curEnv ancBox = .ok eAnc ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox eAnc c := by
  by_cases hLive : b.sym ∈ spec.outputs ∨ b.constant.isSome = true ∨ ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym
  · exact rawBounds_to_anc hf hb hni hr hAnc hLive rawBox eRaw hRaw hEvRaw
  · push Not at hLive; obtain ⟨hno, _, hUncon⟩ := hLive
    have hEvAll := scopeBounds_unconsumed_eval hf hb hni hno (by cases h : b.constant <;> simp_all) hUncon hr hAncLV
    suffices ∀ s, spec.loops.Ancestor anc s → spec.loops.Ancestor s r →
        ∀ boxS eS, fp.rawBoundsAt s b.sym = some boxS → evalPureBox fnEnv curEnv boxS = .ok eS →
        ∃ ancBox eAnc, fp.rawBoundsAt anc b.sym = some ancBox ∧ evalPureBox fnEnv curEnv ancBox = .ok eAnc ∧
          ∀ c : Coord, MathBuf.CoordInOptBox eS c → MathBuf.CoordInOptBox eAnc c from this r hAnc (.refl r) rawBox eRaw hRaw hEvRaw
    intro s; induction s using Nat.strong_induction_on with
    | ind s ih =>
      intro hAncS hSR boxS eS hBoxS hEvS; by_cases hEq : anc = s; · subst s; exact ⟨boxS, eS, hBoxS, hEvS, fun _ hc => hc⟩
      obtain ⟨hs0, hAncPar⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hAncS
      have hsLt := LoopNest.Ancestor_lt_size hf.base_valid.resolved_valid.tree_wf hr hSR
      have hParLtS := LoopNest.parentOf_lt hf.base_valid.resolved_valid.tree_wf hs0 hsLt
      have hParAncR : spec.loops.Ancestor (spec.loops.parentOf s) r := .trans (.step hs0 (.refl _)) hSR
      obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete s (Nat.pos_of_ne_zero hs0) hsLt
      obtain ⟨parRaw, parCur, hParRaw, hParCur, _⟩ := hf.bounds_complete _ (Nat.lt_trans hParLtS hsLt) b hb
      obtain ⟨rawS', curS, hRawS', hCurS, _⟩ := hf.bounds_complete s hsLt b hb
      rw [hBoxS, Option.some.injEq] at hRawS'; subst rawS'
      obtain ⟨⟨ePar, hEvPar⟩, _⟩ := hEvAll _ hParAncR parRaw parCur hParRaw hParCur
      have hCov := (hf.bounds_rel_parent s (Nat.pos_of_ne_zero hs0) hsLt sa sfi hSa hSfi b hb parRaw parCur boxS curS
        hParRaw hParCur hBoxS hCurS).raw_covers_parent hni fnEnv curEnv eS ePar hEvS hEvPar
      obtain ⟨ancBox, eAnc, hAncB, hEvAnc, hSubAnc⟩ := ih _ hParLtS hAncPar hParAncR parRaw ePar hParRaw hEvPar
      exact ⟨ancBox, eAnc, hAncB, hEvAnc, fun c hc => hSubAnc c (hCov c hc)⟩

/-- Ancestor-and-prefix completion invariant at scope `r` after executing `doneItems`. -/
def ScopePreDone (ctx : SimCtx) (r : LoopRef) (env : Env) (done : DonePred) (doneItems : List ScopeItem) : Prop :=
  (∀ f₁ ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f₁.id) →
    ∀ it₁, scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁ → it₁ ∈ doneItems →
    ∀ o ∈ f₁.outputs, IsMutableRoot ctx o.buffer → (it₁ = .directFunc f₁.id ∨ ∃ c, it₁ = .childLoop c ∧ EscapesScope ctx c o.buffer) →
    ∃ ob eob, scopeDoneBoundsAt ctx.fp r o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
      ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x) ∧
  (∀ a, a < ctx.spec.loops.size → a ≠ r → ctx.spec.loops.Ancestor a r → ∀ c_r, ctx.spec.loops.directChildOf a r = some c_r →
    ∀ f₁ ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor a (ctx.ap.resolved.computeAt f₁.id) →
    ∀ it₁, scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁ →
    (∃ idx₁ idx₂, idxOf? (ctx.ap.resolved.scopeItems a) it₁ = some idx₁ ∧
      idxOf? (ctx.ap.resolved.scopeItems a) (.childLoop c_r) = some idx₂ ∧ idx₁ < idx₂) →
    ∀ o ∈ f₁.outputs, IsMutableRoot ctx o.buffer → (it₁ = .directFunc f₁.id ∨ ∃ c₁, it₁ = .childLoop c₁ ∧ EscapesScope ctx c₁ o.buffer) →
    ∃ ob eob, scopeDoneBoundsAt ctx.fp a o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
      ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x)

/-- Sliding-window carry invariant at scope `r` after executing prefix `doneItems` of `scopeItems r`. -/
def SlideCarryInv (ctx : SimCtx) (r : LoopRef) (env : Env) (done : DonePred) (doneItems : List ScopeItem) : Prop :=
  1 ≤ r → ∀ sa sfi lbLo lbHi stepVal i,
    ctx.ap.findScope? r = some sa → ctx.fp.findScopeFold? r = some sfi →
    evalPureInterval ctx.opEnv.exprFns env sfi.loopBounds = .ok (some lbLo, some lbHi) →
    evalPureInt ctx.opEnv.exprFns env sa.step = .ok stepVal → 0 < stepVal → env sa.loopVar = some (.int i) →
    lbLo ≤ i ∧ (lbLo < i → ∀ b ∈ ctx.spec.buffers, ∀ si, ctx.fp.slideInfoOf b.sym = some si → si.loopRef = r →
      (∀ prod it, ctx.spec.findProducer? b.sym = some prod →
        scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt prod.id) prod.id = some it → it ∉ doneItems) →
      ∀ rawB eRawPrev, ctx.fp.rawBoundsAt r b.sym = some rawB →
        evalPureBox ctx.opEnv.exprFns (env.set sa.loopVar (.int (i - stepVal))) rawB = .ok eRawPrev →
        ∀ c : Coord, MathBuf.CoordInOptBox eRawPrev c → done b.sym c)

/-- Escaping-output and slid-raw postcondition after completing scope `r` (`body1`). -/
def ScopePostDone (ctx : SimCtx) (r : LoopRef) (live : LiveMap) (env : Env) (done done' : DonePred) : Prop :=
  DonePreserved ctx r live done done' ∧
  (∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
    ∀ o ∈ f.outputs, IsMutableRoot ctx o.buffer → EscapesScope ctx r o.buffer →
      ∃ ob eob, ctx.fp.curBoundsAt r o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done' o.buffer x) ∧
  (∀ b ∈ ctx.spec.buffers, ∀ si, ctx.fp.slideInfoOf b.sym = some si → si.loopRef = r →
    ∃ rawB eRaw, ctx.fp.rawBoundsAt r b.sym = some rawB ∧ evalPureBox ctx.opEnv.exprFns env rawB = .ok eRaw ∧
      ∀ x : Coord, MathBuf.CoordInOptBox eRaw x → done' b.sym x)

/-- Postcondition after completing child loop `c` (`parentOf c = r`) observed at parent scope `r`. -/
def ChildLoopPostDone (ctx : SimCtx) (r c : LoopRef) (live : LiveMap) (env : Env) (done done' : DonePred) : Prop :=
  DonePreserved ctx c live done done' ∧
  ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt f.id) →
    ∀ o ∈ f.outputs, IsMutableRoot ctx o.buffer → EscapesScope ctx c o.buffer →
      ∃ ob eob, ctx.fp.curBoundsAt r o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done' o.buffer x

section
variable {ctx : SimCtx} {r c : LoopRef} {env env' env_c : Env} {live : LiveMap}
  {done done' : DonePred} {st : RuntimeState} {doneItems rest : List ScopeItem}

private theorem scopeDone_env_congr {a : LoopRef} {f : Func} {o : FuncOutput}
    (ha : a < ctx.spec.loops.size) (hf : f ∈ ctx.spec.funcs) (ho : o ∈ f.outputs)
    (hAg : ∀ v, OkVarAtFoldScope ctx.fp a v → env' v = env v)
    (h : ∃ ob eob, scopeDoneBoundsAt ctx.fp a o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
      ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x) :
    ∃ ob eob, scopeDoneBoundsAt ctx.fp a o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env' ob = .ok eob ∧
      ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x := by
  obtain ⟨ob, eob, hOb, hEv, hD⟩ := h; obtain ⟨bo, hfbo, _⟩ := ctx.ha.resolved_valid.funcs_outputs_valid f hf o ho
  have hboM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfbo
  exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_foldScope (scopeDoneBoundsAt_safe ctx.hf ha hboM.1 (hboM.2 ▸ hOb)) hAg).trans hEv, hD⟩
private theorem slideInfo_findRoot {v : Var} {si : SlideInfo} (hSl : ctx.fp.slideInfoOf v = some si) :
    ctx.al.forest.findRoot v = v := by
  apply findRoot_of_parentOf?_none; cases hP : ctx.al.forest.parentOf? v with
  | none => rfl
  | some pr =>
    have hNo := (ctx.hal.edges_valid v pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).child_noFoldOrSlide
    unfold hasAnyFoldOrSlide at hNo; unfold FoldedPipeline.slideInfoOf at hSl; cases hbf : ctx.fp.findBufFold? v <;> simp_all
private theorem slideInfo_valid_full {b : BufferExpr} {si : SlideInfo}
    (hb : b ∈ ctx.spec.buffers) (hSl : ctx.fp.slideInfoOf b.sym = some si) :
    ∃ bf, ctx.fp.findBufFold? b.sym = some bf ∧ bf.slideInfo? = some si ∧
      SlideInfoValid ctx.spec ctx.fp b si ∧ IsInternalBuf ctx.spec b := by
  obtain ⟨bf, hbf, hBfV⟩ := ctx.hf.bufFolds_valid b hb
  have hBfSl : bf.slideInfo? = some si := by unfold FoldedPipeline.slideInfoOf at hSl; rwa [hbf] at hSl
  have hNoExt : ¬ (b.sym ∈ ctx.spec.inputs ∨ b.sym ∈ ctx.spec.outputs ∨ b.constant.isSome = true) :=
    fun h => by have := hBfV.extOrConst_noSlide h; simp [hBfSl] at this
  have hProdS : (ctx.spec.findProducer? b.sym).isSome = true := by
    cases h : ctx.spec.findProducer? b.sym with
    | some _ => rfl | none => have := hBfV.noProducer_noSlide (by simp [h]); simp [hBfSl] at this
  exact ⟨bf, hbf, hBfSl, hBfV.slideInfo si hBfSl,
    ⟨hb, fun h => hNoExt (.inl h), fun h => hNoExt (.inr (.inl h)), by cases h : b.constant <;> simp_all, hProdS⟩⟩
private theorem SlideCarryInv.mono_step {items items' : List ScopeItem}
    (hSlide : SlideCarryInv ctx r env done items) (hSub : ∀ x ∈ items, x ∈ items')
    (hPres : ∀ b ∈ ctx.spec.buffers, ∀ si, ctx.fp.slideInfoOf b.sym = some si → si.loopRef = r →
      (∀ prod it, ctx.spec.findProducer? b.sym = some prod →
        scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt prod.id) prod.id = some it → it ∉ items') →
      ∀ c, done b.sym c → done' b.sym c) : SlideCarryInv ctx r env done' items' :=
  fun hr1 sa sfi lbLo lbHi stepVal i hSa hSfi hEvLB hEvStp hPos hLV =>
    let ⟨hLe, hC⟩ := hSlide hr1 sa sfi lbLo lbHi stepVal i hSa hSfi hEvLB hEvStp hPos hLV
    ⟨hLe, fun hLt b hb si hSl hSiR hNotIn rawB eRawPrev hRaw hEvPrev c hc =>
      hPres b hb si hSl hSiR hNotIn c (hC hLt b hb si hSl hSiR (fun p it hP hI hm => hNotIn p it hP hI (hSub it hm)) rawB eRawPrev hRaw hEvPrev c hc)⟩
private theorem not_dep_of_item_after {a : LoopRef} {g f₁ : Func} {itG it₁ : ScopeItem}
    (ha : a < ctx.spec.loops.size) (hg : g ∈ ctx.spec.funcs) (hf₁ : f₁ ∈ ctx.spec.funcs)
    (hAg : ctx.spec.loops.Ancestor a (ctx.ap.resolved.computeAt g.id))
    (hAf₁ : ctx.spec.loops.Ancestor a (ctx.ap.resolved.computeAt f₁.id))
    (hitG : scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt g.id) g.id = some itG)
    (hit₁ : scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁)
    (hBefore : ∃ i1 i2, idxOf? (ctx.ap.resolved.scopeItems a) it₁ = some i1 ∧
      idxOf? (ctx.ap.resolved.scopeItems a) itG = some i2 ∧ i1 < i2) :
    g ≠ f₁ ∧ ¬ ∃ inp ∈ f₁.inputs, ctx.spec.findProducer? inp.buffer = some g := by
  obtain ⟨i1, i2, h1, h2, hlt⟩ := hBefore
  have hItNe : itG ≠ it₁ := fun h => by subst h; rw [h1, Option.some.injEq] at h2; omega
  refine ⟨fun h => by subst h; rw [hitG, Option.some.injEq] at hit₁; exact hItNe hit₁, fun hDep => ?_⟩
  obtain ⟨iG, i1', hIG, hI1', _⟩ := ctx.ha.resolved_valid.scopeItems_dep a ha g hg f₁ hf₁ hDep hAg hAf₁ itG it₁ hitG hit₁ hItNe
  rw [h1, Option.some.injEq] at hI1'; rw [h2, Option.some.injEq] at hIG; omega

theorem ScopePreDone.env_congr {items : List ScopeItem} (hr : r < ctx.spec.loops.size)
    (hAg : ∀ v, OkVarAtFoldScope ctx.fp r v → env' v = env v) (hPre : ScopePreDone ctx r env done items) :
    ScopePreDone ctx r env' done items :=
  ⟨fun f hf hA it hit hM o ho hMut hE => scopeDone_env_congr hr hf ho hAg (hPre.1 f hf hA it hit hM o ho hMut hE),
   fun a ha hne hAr c_r hcr f hf hAf it hit hIdx o ho hMut hE =>
     scopeDone_env_congr ha hf ho (fun v hvA => hAg v (okVarAtFoldScope_mono ctx.ha.spec_eq hAr hvA))
       (hPre.2 a ha hne hAr c_r hcr f hf hAf it hit hIdx o ho hMut hE)⟩

theorem SlideCarryInv.env_congr {items : List ScopeItem} (hr : r < ctx.spec.loops.size)
    (hAg : ∀ v, OkVarAtFoldScope ctx.fp r v → env' v = env v) (hSlide : SlideCarryInv ctx r env done items) :
    SlideCarryInv ctx r env' done items := by
  have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq
  intro hr1 sa sfi lbLo lbHi stepVal i hSa hSfi hEvLB hEvStp hPos hLV
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hr hSa
  obtain ⟨hLe, hCarry⟩ := hSlide hr1 sa sfi lbLo lbHi stepVal i hSa hSfi
    ((evalPureInterval_agreeOn_foldScope (ctx.hf.scopeFoldValid hr1 hr hSfi).loopBounds_safe
      fun v hvP => hAg v (okVarAtFoldScope_mono hSpec (.step (Nat.ne_of_gt hr1) (.refl _)) hvP)).symm.trans hEvLB)
    ((evalPureInt_agreeOn_scope hScV.step_safe fun v hv0 => hAg v (okVarAtFoldScope_mono hSpec
      (LoopNest.root_ancestor hv.tree_wf hr) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hv0))).symm.trans hEvStp) hPos
    ((hAg _ (.inl (hSpec.symm ▸ hScV.loopVar_eq ▸ okVarAtScope_loopVar hv ctx.ha.san_wf ctx.ha.san_init hr1 hr))).symm.trans hLV)
  refine ⟨hLe, fun hLt b hb si hSl hSiR hNotIn rawB eRawPrev hRaw hEvPrev c hc => ?_⟩
  obtain ⟨rawB', _, hRaw', _, _, _, hRawSafe, _, _⟩ := ctx.hf.bounds_complete r hr b hb
  rw [hRaw, Option.some.injEq] at hRaw'; subst rawB'
  exact hCarry hLt b hb si hSl hSiR hNotIn rawB eRawPrev hRaw ((evalPureBox_agreeOn_foldScope hRawSafe fun v hvR =>
    if h : v = sa.loopVar then by subst v; simp [Env.set] else by rw [Env.set_ne env' _ h, Env.set_ne env _ h, hAg v hvR]).symm.trans hEvPrev) c hc

theorem SlideCarryInv.reset_owned_nil (hr : r < ctx.spec.loops.size)
    (hSlide : SlideCarryInv ctx r env done []) {b0 : BufferExpr} (hStEq : ctx.ap.resolved.storeAt b0.sym = r) :
    SlideCarryInv ctx r env (fun v c => if v = b0.sym then False else done v c) [] :=
  hSlide.mono_step (fun _ h => h) fun b hb si hSl hSiR _ c hd => by
    have hNe : b.sym ≠ b0.sym := fun hEq => by
      have hSlV := ctx.hf.slideInfoValid hb hSl
      have hParLt := LoopNest.parentOf_lt ctx.ha.resolved_valid.tree_wf (Nat.ne_of_gt (hSiR ▸ hSlV.loopRef_pos)) hr
      have hStAnc := hSlV.storeAt_anc_parent; rw [hSiR, hEq, hStEq] at hStAnc
      exact Nat.not_le.mpr hParLt (LoopNest.Ancestor_le ctx.ha.resolved_valid.tree_wf (Nat.lt_trans hParLt hr) hStAnc)
    simp [hNe, hd]

/-- Core sliding-window soundness step: if buffer `b` is slid at scope `r` (`si.loopRef = r`),
    its producer just established `done'` on `curBoundsAt r b.sym`, `SlideCarryInv` held for `b`
    prior to running the producer, and `DonePreserved` Clause 3 preserves physical ring-buffer slots
    disjoint from `info.curBuf`, then `done'` holds on ALL of `rawBoundsAt r b.sym`! -/
theorem slide_raw_done_of_cur_and_carry (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} {si : SlideInfo}
    (hb : b ∈ ctx.spec.buffers) (hfb : ctx.spec.findBuffer? b.sym = some b) (hInt : IsInternalBuf ctx.spec b)
    (hLv : live b.sym = some info) (hSl : ctx.fp.slideInfoOf b.sym = some si) (hSiR : si.loopRef = r)
    {curB : BoxExpr} {eCur : List (Option Int × Option Int)} (hCurB : ctx.fp.curBoundsAt r b.sym = some curB)
    (hEvCur : evalPureBox ctx.opEnv.exprFns env curB = .ok eCur)
    (hCurDone : ∀ c : Coord, MathBuf.CoordInOptBox eCur c → done' b.sym c)
    (hSlotPres : ∀ c, done b.sym c → (∀ cW, info.curBuf.ContainsCoord cW → foldCoord info.allocDims c ≠ foldCoord info.allocDims cW) → done' b.sym c)
    (hCarry : ∀ sa sfi lbLo lbHi stepVal i, ctx.ap.findScope? r = some sa → ctx.fp.findScopeFold? r = some sfi →
      evalPureInterval ctx.opEnv.exprFns env sfi.loopBounds = .ok (some lbLo, some lbHi) →
      evalPureInt ctx.opEnv.exprFns env sa.step = .ok stepVal → 0 < stepVal → env sa.loopVar = some (.int i) →
      lbLo ≤ i ∧ (lbLo < i → ∀ rawB eRawPrev, ctx.fp.rawBoundsAt r b.sym = some rawB →
        evalPureBox ctx.opEnv.exprFns (env.set sa.loopVar (.int (i - stepVal))) rawB = .ok eRawPrev →
        ∀ c : Coord, MathBuf.CoordInOptBox eRawPrev c → done b.sym c)) :
    ∃ rawB eRaw, ctx.fp.rawBoundsAt r b.sym = some rawB ∧ evalPureBox ctx.opEnv.exprFns env rawB = .ok eRaw ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → done' b.sym c := by
  subst hSiR; have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq
  obtain ⟨bf, hFindBf, hBfSl, hSlV, _⟩ := slideInfo_valid_full hb hSl
  have hr1 := hSlV.loopRef_pos; have hrLt := hSlV.loopRef_lt; have hSiDimLt := hSlV.dim_lt
  obtain ⟨sfi, sa, hSfi, hSa, _⟩ := ctx.hf.scopeFolds_complete si.loopRef hr1 hrLt
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hSa
  obtain ⟨⟨i, hLV'⟩, hStpAll, hSfiAll⟩ := hInv.hAncLV si.loopRef hr1 (.refl _)
  have hLV : env sa.loopVar = some (.int i) := hScV.loopVar_eq.symm ▸ hLV'
  obtain ⟨stepVal, hEvStp, hStepPos⟩ := hStpAll sa hSa; obtain ⟨lbLo, lbHi, hEvLB, hBindOMV⟩ := hSfiAll sfi hSfi
  obtain ⟨hLbLe, hCarryPrev⟩ := hCarry sa sfi lbLo lbHi stepVal i hSa hSfi hEvLB hEvStp hStepPos hLV
  obtain ⟨rawB, curB', hRawB, hCurB', hRawLen, hCurLen, hRawSafe, hCurSafe, _⟩ := ctx.hf.bounds_complete si.loopRef hrLt b hb
  rw [hCurB, Option.some.injEq] at hCurB'; subst curB'
  have hOther := hSlV.otherDims_indep sa sfi rawB curB hSa hSfi hRawB hCurB
  obtain ⟨rawD, curD, hRawD, hCurD, hSlideDim⟩ := hSlV.slideDim_valid sa sfi rawB curB hSa hSfi hRawB hCurB
  have hFIntPar := foldIntEnv_of_anc hSpec (.step (Nat.ne_of_gt hr1) (.refl _)) hInv.foldIntEnv
  let envAt : Int → Env := fun x => match sfi.origMinVar? with
    | some mv => (env.set mv (.int lbLo)).set sa.loopVar (.int x) | none => env.set sa.loopVar (.int x)
  have hEnvAtEq : ∀ x w, envAt x w = (env.set sa.loopVar (.int x)) w := fun x w => by
    dsimp only [envAt]; cases hM : sfi.origMinVar? with | none => rfl | some mv =>
      exact if h1 : w = sa.loopVar then by subst w; simp [Env.set]
        else if h2 : w = mv then by subst w; simp [Env.set, h1, hBindOMV mv hM] else by simp [Env.set, h1, h2]
  have hEnvAtI : ∀ w, envAt i w = env w := fun w => by
    rw [hEnvAtEq]; exact if h : w = sa.loopVar then by subst w; simp [Env.set, hLV] else Env.set_ne env _ h
  have hSemSub := hSlideDim.eval_sub ctx.opEnv.exprFns env stepVal lbLo lbHi hFIntPar hEvStp hStepPos hEvLB
  obtain ⟨rLo, rHi, sLo, hEvRawDI', hEvCurDI', hRLoLeSLo⟩ := hSemSub i
  have hEvRawDI := (evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))) hEnvAtI).symm.trans hEvRawDI'
  have hEvCurDI := (evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hCurSafe curD (List.mem_of_getElem? hCurD))) hEnvAtI).symm.trans hEvCurDI'
  obtain ⟨hLenECur, hMapECur⟩ := evalPureBox_eq_ok_iff.mp hEvCur; have hSiDimECur : si.dim < eCur.length := by omega
  have hECurDim : eCur[si.dim]? = some (some sLo, some rHi) := by
    have hD := hMapECur si.dim curD eCur[si.dim] hCurD (List.getElem?_eq_getElem hSiDimECur)
    rw [hEvCurDI, Except.ok.injEq] at hD; rw [List.getElem?_eq_getElem hSiDimECur, hD]
  have hEvalSetBox : ∀ (e2 : Env) (vLo vHi : Int),
      (∀ d' ≠ si.dim, ∀ iv, rawB[d']? = some iv → evalPureInterval ctx.opEnv.exprFns e2 iv = evalPureInterval ctx.opEnv.exprFns env iv) →
      evalPureInterval ctx.opEnv.exprFns e2 rawD = .ok (some vLo, some vHi) →
      evalPureBox ctx.opEnv.exprFns e2 rawB = .ok (eCur.set si.dim (some vLo, some vHi)) := fun e2 vLo vHi hAgO hEvD2 =>
    evalPureBox_eq_ok_iff.mpr ⟨by simp [hLenECur, hRawLen, hCurLen], fun d iv eiv hd heiv => by
      by_cases hdd : d = si.dim
      · subst d; rw [hRawD, Option.some.injEq] at hd; rw [List.getElem?_set_self hSiDimECur, Option.some.injEq] at heiv; subst iv eiv; exact hEvD2
      · rw [List.getElem?_set_ne (Ne.symm hdd)] at heiv; rw [hAgO d hdd iv hd]; exact hMapECur d iv eiv (hOther d hdd iv hd).2 heiv⟩
  set eRaw := eCur.set si.dim (some rLo, some rHi)
  have hEvRaw := hEvalSetBox env rLo rHi (fun _ _ _ _ => rfl) hEvRawDI
  refine ⟨rawB, eRaw, hRawB, hEvRaw, fun c hcRaw => ?_⟩
  obtain ⟨⟨hCRLo, hCRHi⟩, hcRawOth⟩ := (coordInOptBox_set hSiDimECur).mp hcRaw
  by_cases hInCurDim : sLo ≤ c.getD si.dim 0
  · apply hCurDone c; intro d lo? hi? hd; by_cases hdd : d = si.dim
    · subst d; rw [hECurDim, Option.some.injEq, Prod.mk.injEq] at hd; rcases hd with ⟨rfl, rfl⟩
      exact ⟨fun _ h => by cases h; exact hInCurDim, fun _ h => by cases h; exact hCRHi⟩
    · exact hcRawOth d lo? hi? hdd hd
  · have hLbLt : lbLo < i := by
      by_contra h; have hEq : i = lbLo := by omega
      have := hSlideDim.base_cover ctx.opEnv.exprFns env stepVal lbLo lbHi hFIntPar hEvStp hStepPos hEvLB rLo rHi sLo (hEq ▸ hEvRawDI') (hEq ▸ hEvCurDI'); omega
    obtain ⟨pLo, pHi, _, hEvPrevD', _, _⟩ := hSemSub (i - stepVal)
    have hMonoD := hSlideDim.raw_mono ctx.opEnv.exprFns env stepVal lbLo lbHi hFIntPar hEvStp hStepPos hEvLB (i - stepVal) i pLo pHi rLo rHi (by omega) hEvPrevD' hEvRawDI'
    have hStepD := hSlideDim.step_cover ctx.opEnv.exprFns env stepVal lbLo lbHi hFIntPar hEvStp hStepPos hEvLB i pLo pHi rLo rHi sLo hLbLt hEvPrevD' hEvRawDI' hEvCurDI'
    have hEvRawPrev := hEvalSetBox (env.set sa.loopVar (.int (i - stepVal))) pLo pHi (fun d' hne' iv hiv => by
      have hNotM := (hOther d' hne' iv hiv).1; have hIvS := intervalSafe_true_of_foldScope (hRawSafe iv (List.mem_of_getElem? hiv))
      simp only [intervalMentionsVar, Bool.or_eq_false_iff] at hNotM
      exact evalPureInterval_agreeOn
        ⟨fun e he => ⟨(hIvS.1 e he).1, (hIvS.1 e he).2.1, fun w hwm => Env.set_ne env _ (fun h => by subst w; simp [he, hwm] at hNotM)⟩,
         fun e he => ⟨(hIvS.2 e he).1, (hIvS.2 e he).2.1, fun w hwm => Env.set_ne env _ (fun h => by subst w; simp [he, hwm] at hNotM)⟩⟩)
      ((evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))) (hEnvAtEq _)).symm.trans hEvPrevD')
    apply hSlotPres c (hCarryPrev hLbLt rawB _ hRawB hEvRawPrev c ((coordInOptBox_set hSiDimECur).mpr ⟨⟨by omega, by omega⟩, hcRawOth⟩))
    intro cW hcW hFoldEq
    have hLP := hInv.hLiveProps b info hfb hLv; have hSelfRoot : b.sym = info.rootSym := by rw [hLP.hRootSym, slideInfo_findRoot hSl]
    obtain ⟨hAllocLen, hAllocProps⟩ : info.allocDims.length = b.dims.length ∧ ∀ d dv, info.allocDims[d]? = some dv →
        dv.stride = 1 ∧ dv.foldFactor = ((ctx.fp.dimFoldAt b.sym d).map (·.factor)).getD DimVal.unfolded := by
      cases hLP.hRoot with
      | internal rb _ _ hIR => cases Option.some.inj ((hSelfRoot ▸ hIR.findBuffer).symm.trans hfb); exact ⟨hIR.sharedBuf_dims ▸ hIR.sharedBuf_rank, hIR.allocDims_props⟩
      | extOut _ _ hOR => exact absurd (hSelfRoot ▸ List.mem_of_getElem? hOR.output_at) hInt.notOutput
      | extIn _ _ hInR => exact absurd (hSelfRoot ▸ List.mem_of_getElem? hInR.input_at) hInt.notInput
      | constBuf rb _ hCR => cases Option.some.inj ((hSelfRoot ▸ hCR.findBuffer).symm.trans hfb); have := hInt.notConst; simp [hCR.constant_eq] at this
    have hMutB := ctx.isMutableRoot_of_slide hb hSl
    obtain ⟨curB2, eCur2, hCur2, hEvCur2, hCurIff, _⟩ := hLP.hCurDom
      (let ⟨prod, hP⟩ := Option.isSome_iff_exists.mp hInt.hasProducer; ⟨prod, hP, hSlV.producer_anc prod hP⟩) (hLP.hRootSym ▸ hMutB.1) (hLP.hRootSym ▸ hMutB.2)
    rw [hCurB, Option.some.injEq] at hCur2; subst curB2; rw [hEvCur, Except.ok.injEq] at hEvCur2; subst eCur2
    have hcWCur := (hCurIff cW).mp hcW; have hWDim := hcWCur si.dim (some sLo) (some rHi) hECurDim
    have hcWRaw : MathBuf.CoordInOptBox eRaw cW := (coordInOptBox_set hSiDimECur).mpr
      ⟨⟨by have := hWDim.1 sLo rfl; omega, hWDim.2 rHi rfl⟩, fun d lo? hi? _ hd => hcWCur d lo? hi? hd⟩
    have hCoordEq := foldCoord_eq_imp_coord_eq_of_window (allocDims := info.allocDims)
      (fun dv hdv => by obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hdv; rw [(hAllocProps d _ (List.getElem?_eq_getElem hd)).1]; omega)
      (fun d dv hdv hFldPos => by
        have hFldEq := (hAllocProps d dv hdv).2
        cases hDF : ctx.fp.dimFoldAt b.sym d with
        | none => rw [hFldEq, hDF] at hFldPos; simp [DimVal.unfolded] at hFldPos
        | some fi =>
          obtain ⟨bf', hFindBf', hFV⟩ := ctx.hf.dimFoldValid hb hDF; rw [hFindBf, Option.some.injEq] at hFindBf'; subst bf'
          have hFiAncR := hFV.anc_slide si hBfSl
          obtain ⟨ancRaw, eAncRaw, hAncRaw, hEvAncRaw, hSubAnc⟩ := rawBounds_to_anc_any ctx.hf hb hInt.notInput hrLt hFiAncR hInv.hAncLV hRawB hEvRaw
          obtain ⟨ancRaw', _, hAncRaw', _, hAncLen, _, _, _, hAncBnd⟩ :=
            ctx.hf.bounds_complete fi.loopRef (LoopNest.Ancestor_lt_size hv.tree_wf hrLt hFiAncR) b hb
          rw [hAncRaw, Option.some.injEq] at hAncRaw'; subst ancRaw'
          have hdLt : d < ancRaw.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
          obtain ⟨loA, hiA, hGetA⟩ := evalPureBox_bounded_getElem? hEvAncRaw (hAncBnd hInt.notInput).1 hdLt
          have hWidth := hFV.extent_le ancRaw hAncRaw ctx.opEnv.exprFns env eAncRaw (foldIntEnv_of_anc hSpec hFiAncR hInv.foldIntEnv)
            (fun sa' h1 hSa' => let ⟨s, hs, _⟩ := (hInv.hAncLV fi.loopRef h1 hFiAncR).2.1 sa' hSa'; ⟨s, hs⟩) hEvAncRaw loA hiA hGetA
          have hc1A := hSubAnc c hcRaw d (some loA) (some hiA) hGetA; have hc2A := hSubAnc cW hcWRaw d (some loA) (some hiA) hGetA
          rw [hFldEq, hDF]; exact ⟨loA, hiA, hc1A.1 loA rfl, hc1A.2 hiA rfl, hc2A.1 loA rfl, hc2A.2 hiA rfl, hWidth⟩)
      hFoldEq si.dim (by omega)
    have := hWDim.1 sLo rfl; omega

theorem ScopePreDone.reset_owned_nil (hr : r < ctx.spec.loops.size)
    (hPre : ScopePreDone ctx r env done []) {b : BufferExpr} (hInt : IsInternalBuf ctx.spec b)
    (hStEq : ctx.ap.resolved.storeAt b.sym = r) :
    ScopePreDone ctx r env (fun v c => if v = b.sym then False else done v c) [] := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun _ _ _ _ _ hM => by simp at hM, fun a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩
  obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE
  have hNeSym : o.buffer ≠ b.sym := fun hEq => by
    have hProd : ctx.spec.findProducer? b.sym = some f₁ := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf₁, o, ho, hEq⟩
    have hStAncF : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f₁.id) := hStEq ▸
      .trans (hv.storeAt_internal_valid b hInt.mem hInt.notInput hInt.notOutput hInt.notConst f₁ hProd).2.1 (hv.func_scopes_valid f₁ hf₁).2.2
    obtain ⟨hcr0, hcrLt, hcrP, hcrR⟩ := LoopNest.directChildOf_spec hv.tree_wf hr hcr
    rw [(LoopNest.child_anc_props hv.tree_wf hcr0 hcrLt hcrP (hv.func_scopes_valid f₁ hf₁).2.1 (.trans hcrR hStAncF)).2.2.2 f₁.id, Option.some.injEq] at hit₁
    subst it₁; obtain ⟨_, _, h1, h2, _⟩ := hIdx; rw [h1, Option.some.injEq] at h2; omega
  exact ⟨ob, eob, hOb, hEv, fun x hx => by simp [hNeSym, hD x hx]⟩

theorem ScopePreDone.to_preFuncInputsDone {f : Func} (hr : r < ctx.spec.loops.size) (hf : f ∈ ctx.spec.funcs)
    (hSplit : ctx.ap.resolved.scopeItems r = doneItems ++ .directFunc f.id :: rest)
    (hPre : ScopePreDone ctx r env done doneItems) : PreFuncInputsDone ctx r env done f := by
  have hv := ctx.ha.resolved_valid
  have hCompF : ctx.ap.resolved.computeAt f.id = r := (hv.scopeItems_directFunc_iff r hr f hf).mp (by rw [hSplit]; simp)
  intro inp hinp inBuf prod hfb _ hProd hMut
  obtain ⟨hProdMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨a, haLt, haP, haR, haMax⟩ := LoopNest.exists_lca hv.tree_wf (hv.func_scopes_valid prod hProdMem).2.1 hr
  have hDep : ∃ inp' ∈ f.inputs, ctx.spec.findProducer? inp'.buffer = some prod := ⟨inp, hinp, hInBufMem.2 ▸ hProd⟩
  have hProdNeF : prod.id ≠ f.id := fun hEqId => by
    obtain ⟨_, _, hi2, hi1, _⟩ := hv.order_dep prod hProdMem f hf hDep; rw [hEqId, hi2, Option.some.injEq] at hi1; omega
  obtain ⟨it1, hit1, hIt1⟩ : ∃ it, scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt prod.id) prod.id = some it ∧
      (it = .directFunc prod.id ∨ ∃ c, ctx.ap.resolved.computeAt prod.id ≠ a ∧
        ctx.spec.loops.directChildOf a (ctx.ap.resolved.computeAt prod.id) = some c ∧ it = .childLoop c) := by
    by_cases hEq : ctx.ap.resolved.computeAt prod.id = a
    · exact ⟨.directFunc prod.id, by simp [scopeItemOf, hEq], .inl rfl⟩
    · obtain ⟨c, hc, _⟩ := LoopNest.directChildOf_exists hv.tree_wf (hv.func_scopes_valid prod hProdMem).2.1 (Ne.symm hEq) haP
      exact ⟨.childLoop c, by simp [scopeItemOf, beq_false_of_ne hEq, hc], .inr ⟨c, hEq, hc, rfl⟩⟩
  have hDoneRawEq := scopeDoneBoundsAt_eq_raw_of_not_strict ctx.hf haLt fun si hSl hStr =>
    not_slid_strict_anc_of_consumer ctx.hf hInBufMem.1 hProd hf ⟨inp, hinp, hInBufMem.2.symm⟩ haLt haP (hCompF.symm ▸ haR) si hSl hStr
  have hMakeEsc : ∀ {it2}, scopeItemOf ctx.spec.loops a r f.id = some it2 → it1 ≠ it2 →
      it1 = .directFunc prod.id ∨ ∃ c1, it1 = .childLoop c1 ∧ EscapesScope ctx c1 o.buffer := fun hit2 hItNe =>
    hIt1.elim .inl fun ⟨c1, _, hc1, hEq⟩ =>
      let ⟨hc10, hc1Lt, hc1p, _⟩ := LoopNest.directChildOf_spec hv.tree_wf (hv.func_scopes_valid prod hProdMem).2.1 hc1
      .inr ⟨c1, hEq, .inr ⟨f, hf, ⟨inp, hinp, hInBufMem.2.symm.trans hoEq.symm⟩, fun hAncC1F => by
        rw [(LoopNest.child_anc_props hv.tree_wf hc10 hc1Lt hc1p hr (hCompF ▸ hAncC1F)).2.2.2 f.id, Option.some.injEq] at hit2
        exact hItNe (hEq.trans hit2)⟩⟩
  obtain ⟨ob, eob, hOb, hEv, hD⟩ : ∃ ob eob, scopeDoneBoundsAt ctx.fp a o.buffer = some ob ∧
      evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧ ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x := by
    by_cases haEqR : a = r
    · subst haEqR
      have hit2 : scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt f.id) f.id = some (.directFunc f.id) := by simp [scopeItemOf, hCompF]
      have hItNe : it1 ≠ .directFunc f.id := hIt1.elim (fun h h' => hProdNeF (ScopeItem.directFunc.inj (h.symm.trans h'))) (fun ⟨_, _, _, h⟩ h' => by cases h.symm.trans h')
      obtain ⟨_, _, hIdx1, hIdx2, hIdxLt⟩ := hv.scopeItems_dep a haLt prod hProdMem f hf hDep haP (hCompF.symm ▸ haR) it1 _ hit1 hit2 hItNe
      exact hPre.1 prod hProdMem haP it1 hit1 ((split_nodup_idx (hv.scopeItems_nodup a haLt) hSplit).2.1 hIdx1 hIdx2 hIdxLt)
        o ho (hoEq.symm ▸ hMut) (hMakeEsc (hCompF ▸ hit2) hItNe)
    · obtain ⟨c_r, hcr, _⟩ := LoopNest.directChildOf_exists hv.tree_wf hr haEqR haR
      have hit2 : scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt f.id) f.id = some (.childLoop c_r) := by
        simp [scopeItemOf, hCompF, beq_false_of_ne (Ne.symm haEqR), hcr]
      have hItNe : it1 ≠ .childLoop c_r := hIt1.elim (fun h h' => by cases h.symm.trans h') fun ⟨c1, hNe1, hc1, h⟩ h' => by
        cases ScopeItem.childLoop.inj (h.symm.trans h'); exact haMax (Ne.symm hNe1) haEqR (hc1.trans hcr.symm)
      obtain ⟨idx1, idx2, hIdx1, hIdx2, hIdxLt⟩ := hv.scopeItems_dep a haLt prod hProdMem f hf hDep haP (hCompF.symm ▸ haR) it1 _ hit1 hit2 hItNe
      exact hPre.2 a haLt haEqR haR c_r hcr prod hProdMem haP it1 hit1 ⟨idx1, idx2, hIdx1, hIdx2, hIdxLt⟩
        o ho (hoEq.symm ▸ hMut) (hMakeEsc (hCompF ▸ hit2) hItNe)
  rw [hoEq, hDoneRawEq] at hOb; exact ⟨a, ob, eob, haR, haP, hOb, hEv, fun c hc => hoEq ▸ hD c hc⟩

theorem ScopePreDone.to_childLoop (hr : r < ctx.spec.loops.size) (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size)
    (hPar : ctx.spec.loops.parentOf c = r) (hSplit : ctx.ap.resolved.scopeItems r = doneItems ++ .childLoop c :: rest)
    (hAg : ∀ v, OkVarAtFoldScope ctx.fp r v → env_c v = env v) (hPre : ScopePreDone ctx r env done doneItems) :
    ScopePreDone ctx c env_c done [] := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun _ _ _ _ _ hM => by simp at hM, fun a ha hne hAc c_c hcc f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩
  have hAr : ctx.spec.loops.Ancestor a r := hPar ▸ (LoopNest.Ancestor_parentOf_of_ne hne hAc).2
  by_cases haEqR : a = r
  · subst haEqR
    have hccEq : c_c = c := Option.some.inj (hcc.symm.trans (LoopNest.child_anc_props hv.tree_wf (Nat.ne_of_gt hc1) hcLt hPar hcLt (.refl c)).2.2.1)
    subst c_c; obtain ⟨_, _, hIdx1, hIdx2, hIdxLt⟩ := hIdx
    exact scopeDone_env_congr ha hf₁ ho hAg
      (hPre.1 f₁ hf₁ hAf₁ it₁ hit₁ ((split_nodup_idx (hv.scopeItems_nodup a ha) hSplit).2.1 hIdx1 hIdx2 hIdxLt) o ho hMut hE)
  · obtain ⟨c_r, hcr, hcr0, hcrLt, hcrP, hcrAncR⟩ := LoopNest.directChildOf_exists hv.tree_wf hr haEqR hAr
    have hccEq : c_c = c_r := Option.some.inj (hcc.symm.trans
      (LoopNest.child_anc_props hv.tree_wf hcr0 hcrLt hcrP hcLt (.step (Nat.ne_of_gt hc1) (hPar.symm ▸ hcrAncR))).2.2.1)
    subst c_c
    exact scopeDone_env_congr ha hf₁ ho (fun v hvA => hAg v (okVarAtFoldScope_mono ctx.ha.spec_eq hAr hvA))
      (hPre.2 a ha haEqR hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE)

/-- Any aliased child `v` whose tree root is ring-folded (`hasAnyFold fp (findRoot v) = true`)
    is a depth-1 forward eliminated copy directly from its root `findRoot v`. -/
theorem folded_aliased_child_props {v p : Var} {tr : AliasTransform}
    (hP : ctx.al.forest.parentOf? v = some (p, tr))
    (hFold : hasAnyFold ctx.fp (ctx.al.forest.findRoot v) = true) :
    ctx.al.isEliminatedProducer v = true ∧ p = ctx.al.forest.findRoot v ∧
    ∃ prodV ∈ ctx.spec.funcs, ctx.spec.findProducer? v = some prodV ∧
      ∃ inp ∈ prodV.inputs, inp.buffer = ctx.al.forest.findRoot v := by
  have hv := ctx.ha.resolved_valid; have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP
  have hSameR := (ctx.hal.acyclic v p tr hMem).2
  obtain ⟨_, _, sf, sinp, o, _, _, hSfF, hOuts, hSinp, ep⟩ := (ctx.hal.edges_valid v p tr hMem).unpack
  have hFoldP : hasAnyFold ctx.fp (ctx.al.forest.findRoot p) = true := hSameR ▸ hFold
  unfold hasAnyFold at hFoldP
  cases hBf : ctx.fp.findBufFold? (ctx.al.forest.findRoot p) with
  | none => simp [hBf] at hFoldP
  | some bf =>
    simp only [hBf] at hFoldP
    obtain ⟨rb, hrbM, hrbSym⟩ := List.mem_map.mp (ctx.hf.bufFolds_map ▸ List.mem_map.mpr
      ⟨bf, List.mem_of_find?_eq_some hBf, beq_iff_eq.mp (by simpa using List.find?_some hBf)⟩)
    obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM; have hBfV := ctx.hf.bufFoldValid hrbM (hrbSym ▸ hBf)
    have hNotExt : ¬ (rb.sym ∈ ctx.spec.inputs ∨ rb.sym ∈ ctx.spec.outputs ∨ rb.constant.isSome = true) := fun h => by
      obtain ⟨fi?, hfiM, hfiS⟩ := List.any_eq_true.mp hFoldP; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hfiM
      cases fi? with | none => simp at hfiS | some fi => exact hBfV.extOrConst_noFold h d fi (by rw [List.getElem?_eq_getElem hd, hgd])
    have hMutR := ep.mutRootProps rn (hrbSym ▸ hRnF) (hRnV.isInput_eq.trans (decide_eq_false fun h => hNotExt (.inl h)))
      (by rw [hRnV.isConstant_eq]; cases h : rb.constant <;> [rfl; exact absurd (.inr (.inr (by simp [h]))) hNotExt])
    have hFS : hasAnyFoldOrSlide ctx.fp (ctx.al.forest.findRoot p) = true ∨ hasAnyFoldOrSlide ctx.fp p = true :=
      .inl (by unfold hasAnyFoldOrSlide; rw [hBf]; simp [hFoldP])
    have hIsFwd := hMutR.foldOrSlide_forward hFS; have hNotPad := hMutR.foldOrSlide_unpadded hFS
    have hPEqR : p = ctx.al.forest.findRoot v := by rw [hSameR, findRoot_of_parentOf?_none (hMutR.foldOrSlide_parentUnaliased hFS)]
    have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
    have hIdxLt := (List.getElem?_eq_some_iff.mp hSinp).1; have hMultiEq := ep.unpadded_isMulti hNotPad; rw [ep.fwd_notMulti hIsFwd] at hMultiEq
    have hNotGt : ¬ (sf.inputs.length > 1) := fun h => by simp [decide_eq_true_eq.mpr h] at hMultiEq
    have hOrigLen := hSfP.inputs_len
    exact ⟨ctx.isEliminatedProducer_of_fwd_unpadded hP hIsFwd hNotPad, hPEqR, sf.orig, hSfP.orig_mem,
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, by simp [hOuts], ep.fwd_out_buf hIsFwd⟩,
      sinp.orig, by rw [(hSfP.inputProps 0 sinp (sf.orig.inputs[0]'(by omega)) ((show tr.inputIdx = 0 by omega) ▸ hSinp)
        (List.getElem?_eq_getElem (by omega))).orig_eq]; exact List.getElem_mem (by omega), (ep.fwd_sinp_buf hIsFwd).trans hPEqR⟩

private theorem step_new_doneBounds {r' : LoopRef} (hInv : SimInv ctx r env live done st)
    (hLC : LiveComplete ctx r live) (hSlide : SlideCarryInv ctx r env done doneItems)
    (hPres : DonePreserved ctx r' live done done') {f₁ : Func} (hf₁ : f₁ ∈ ctx.spec.funcs) {it₁ : ScopeItem}
    (hit₁ : scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁) (hNotIn : it₁ ∉ doneItems)
    {o : FuncOutput} (ho : o ∈ f₁.outputs) {curB : BoxExpr} {eCur : List (Option Int × Option Int)}
    (hCurB : ctx.fp.curBoundsAt r o.buffer = some curB) (hEvCur : evalPureBox ctx.opEnv.exprFns env curB = .ok eCur)
    (hCurD : ∀ c : Coord, MathBuf.CoordInOptBox eCur c → done' o.buffer c) :
    ∃ ob eob, scopeDoneBoundsAt ctx.fp r o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
      ∀ x : Coord, MathBuf.CoordInOptBox eob x → done' o.buffer x := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho; have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  by_cases hSlHere : ∃ si, ctx.fp.slideInfoOf o.buffer = some si ∧ si.loopRef = r
  · obtain ⟨si, hSl, hSiR⟩ := hSlHere; obtain ⟨_, _, _, hSlV, hInt⟩ := slideInfo_valid_full hboM.1 (hboM.2 ▸ hSl)
    have hProdO : ctx.spec.findProducer? bo.sym = some f₁ := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf₁, o, ho, hboM.2.symm⟩
    have hHr1 : 1 ≤ r := hSiR ▸ hSlV.loopRef_pos
    obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (hLC bo hInt (.trans (hSiR ▸ hSlV.storeAt_anc_parent) (.step (Nat.ne_of_gt hHr1) (.refl _))))
    have hSelfBo : bo.sym = info.rootSym := by rw [(hInv.hLiveProps bo info (hboM.2 ▸ hfbo) hLv).hRootSym, slideInfo_findRoot (hboM.2 ▸ hSl)]
    obtain ⟨rawB, eRaw, hRawB, hEvRaw, hRawD⟩ := slide_raw_done_of_cur_and_carry hInv hboM.1 (hboM.2 ▸ hfbo) hInt hLv (hboM.2 ▸ hSl) hSiR
      (hboM.2 ▸ hCurB) hEvCur (fun c hc => hboM.2 ▸ hCurD c hc)
      (fun c hcD hDisj => hPres.rootDisjointSlot bo info (hboM.2 ▸ hfbo) hLv hSelfBo c hcD hDisj)
      (fun sa sfi lbLo lbHi stepVal i hSa hSfi hEvLB hEvStp hPos hLV =>
        let ⟨hLe, hC⟩ := hSlide hHr1 sa sfi lbLo lbHi stepVal i hSa hSfi hEvLB hEvStp hPos hLV
        ⟨hLe, fun hLt rawB eRawPrev hRaw hEvPrev c hc => hC hLt bo hboM.1 si (hboM.2 ▸ hSl) hSiR
          (fun prod it hPr hit => by rw [hProdO, Option.some.injEq] at hPr; subst prod; rw [hit₁, Option.some.injEq] at hit; subst it; exact hNotIn)
          rawB eRawPrev hRaw hEvPrev c hc⟩)
    exact ⟨rawB, eRaw, by simp [scopeDoneBoundsAt, hSl, hSiR, hboM.2.symm ▸ hRawB], hEvRaw, fun x hx => hboM.2.symm ▸ hRawD x hx⟩
  · push Not at hSlHere
    exact ⟨curB, eCur, (hboM.2 ▸ scopeDoneBoundsAt_eq_cur_of_not_slid_here ctx.hf hInv.hr hboM.1 (fun si hSl => hSlHere si (hboM.2 ▸ hSl))).trans hCurB, hEvCur, hCurD⟩

private theorem root_not_in_child_of_before {a c_a : LoopRef} {f₁ : Func} {it₁ : ScopeItem} {o : FuncOutput}
    (ha : a < ctx.spec.loops.size) (hc_a0 : c_a ≠ 0) (hc_aLt : c_a < ctx.spec.loops.size)
    (hc_ap : ctx.spec.loops.parentOf c_a = a) (hca_c : ctx.spec.loops.Ancestor c_a c)
    (hf₁ : f₁ ∈ ctx.spec.funcs) (hAf₁ : ctx.spec.loops.Ancestor a (ctx.ap.resolved.computeAt f₁.id))
    (hit₁ : scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁)
    (hBefore : ∃ i1 i2, idxOf? (ctx.ap.resolved.scopeItems a) it₁ = some i1 ∧
      idxOf? (ctx.ap.resolved.scopeItems a) (.childLoop c_a) = some i2 ∧ i1 < i2) (ho : o ∈ f₁.outputs) :
    hasAnyFold ctx.fp (ctx.al.forest.findRoot o.buffer) = false ∨
      ∀ prodR, ctx.spec.findProducer? (ctx.al.forest.findRoot o.buffer) = some prodR →
        ¬ ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt prodR.id) := by
  have hv := ctx.ha.resolved_valid
  have hProdO : ctx.spec.findProducer? o.buffer = some f₁ := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf₁, o, ho, rfl⟩
  have hNotAnc : ∀ g ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt g.id) →
      g ≠ f₁ ∧ ¬ ∃ inp ∈ f₁.inputs, ctx.spec.findProducer? inp.buffer = some g := fun g hg hAncC =>
    let ⟨_, hAg, _, hitG⟩ := LoopNest.child_anc_props hv.tree_wf hc_a0 hc_aLt hc_ap (hv.func_scopes_valid g hg).2.1 (.trans hca_c hAncC)
    not_dep_of_item_after ha hg hf₁ hAg hAf₁ (hitG g.id) hit₁ hBefore
  cases hFold : hasAnyFold ctx.fp (ctx.al.forest.findRoot o.buffer) with
  | false => exact .inl rfl
  | true =>
    refine .inr fun prodR hProdR hAncCR => ?_
    cases hPO : ctx.al.forest.parentOf? o.buffer with
    | none => rw [findRoot_of_parentOf?_none hPO, hProdO, Option.some.injEq] at hProdR; subst prodR; exact (hNotAnc f₁ hf₁ hAncCR).1 rfl
    | some _ =>
      obtain ⟨_, _, prod1, _, hPr1, inp1, hinp1, hInp1Buf⟩ := folded_aliased_child_props hPO hFold
      rw [hProdO, Option.some.injEq] at hPr1; subst prod1
      exact (hNotAnc prodR ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdR).1 hAncCR).2 ⟨inp1, hinp1, hInp1Buf ▸ hProdR⟩

theorem ScopePreDone.step_directFunc {f : Func}
    (hInv : SimInv ctx r env live done st) (hLC : LiveComplete ctx r live) (hf : f ∈ ctx.spec.funcs)
    (hSplit : ctx.ap.resolved.scopeItems r = doneItems ++ .directFunc f.id :: rest)
    (hPre : ScopePreDone ctx r env done doneItems) (hSlide : SlideCarryInv ctx r env done doneItems)
    (hPost : FuncPostDone ctx r live env f done done') :
    ScopePreDone ctx r env done' (doneItems ++ [.directFunc f.id]) ∧
    SlideCarryInv ctx r env done' (doneItems ++ [.directFunc f.id]) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hFNotInDone, _, hLtLeft⟩ := split_nodup_idx (hv.scopeItems_nodup r hInv.hr) hSplit
  have hCompF : ctx.ap.resolved.computeAt f.id = r := (hv.scopeItems_directFunc_iff r hInv.hr f hf).mp (by rw [hSplit]; simp)
  have hUntouched : ∀ {v : Var}, (∀ o ∈ f.outputs, o.buffer ≠ v ∧
      (ctx.al.forest.parentOf? o.buffer = none → hasAnyFold ctx.fp (ctx.al.forest.findRoot o.buffer) = true →
        ctx.al.forest.findRoot v ≠ ctx.al.forest.findRoot o.buffer)) → ∀ x, done v x → done' v x := fun hC x hx =>
    hPost.untouched _ x (fun o ho => let ⟨hNe, hContra⟩ := hC o ho; ⟨hNe, fun hSameR => by
      cases hFold : hasAnyFold ctx.fp (ctx.al.forest.findRoot o.buffer) with
      | false => exact .inl rfl
      | true => cases hP : ctx.al.forest.parentOf? o.buffer with
        | some _ => exact .inr (folded_aliased_child_props hP hFold).1 | none => exact absurd hSameR (hContra hP hFold)⟩) hx
  have hPresOld : ∀ {f₁}, f₁ ∈ ctx.spec.funcs → f ≠ f₁ → (¬ ∃ inp ∈ f₁.inputs, ctx.spec.findProducer? inp.buffer = some f) →
      ∀ {o₁}, o₁ ∈ f₁.outputs → ∀ x, done o₁.buffer x → done' o₁.buffer x := fun {f₁} hf₁ hne hNoDep {o₁} ho₁ =>
    hUntouched fun o ho => by
      have hP1 := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf₁, o₁, ho₁, rfl⟩
      have hPO := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, rfl⟩
      have hBufNe : o.buffer ≠ o₁.buffer := fun hEq => hne (Option.some.inj (hPO.symm.trans (hEq ▸ hP1)))
      refine ⟨hBufNe, fun hP hFold hSameR => ?_⟩; have hOEqR := (findRoot_of_parentOf?_none hP).symm
      cases hP1' : ctx.al.forest.parentOf? o₁.buffer with
      | none => exact hBufNe (hOEqR.trans (hSameR.symm.trans (findRoot_of_parentOf?_none hP1')))
      | some _ =>
        obtain ⟨_, _, prod1, _, hPr1, inp1, hinp1, hInp1Buf⟩ := folded_aliased_child_props hP1' (hSameR.symm ▸ hFold)
        rw [hP1, Option.some.injEq] at hPr1; subst prod1; exact hNoDep ⟨inp1, hinp1, by rw [hInp1Buf, hSameR, ← hOEqR]; exact hPO⟩
  refine ⟨⟨fun f₁ hf₁ hAf₁ it₁ hit₁ hMem o ho hMut hE => ?_, fun a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩, ?_⟩
  · simp only [List.mem_append, List.mem_singleton] at hMem
    rcases hMem with hOld | rfl
    · obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.1 f₁ hf₁ hAf₁ it₁ hit₁ hOld o ho hMut hE
      obtain ⟨hne, hNoDep⟩ := not_dep_of_item_after hInv.hr hf hf₁ (hCompF.symm ▸ .refl r) hAf₁ (by simp [scopeItemOf, hCompF]) hit₁ (hLtLeft hOld)
      exact ⟨ob, eob, hOb, hEv, fun x hx => hPresOld hf₁ hne hNoDep ho x (hD x hx)⟩
    · have hEqId : f₁.id = f.id := by
        unfold scopeItemOf at hit₁; split at hit₁; · simpa using hit₁
        · cases hdc : ctx.spec.loops.directChildOf r (ctx.ap.resolved.computeAt f₁.id) <;> simp [hdc] at hit₁
      cases Option.some.inj (((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hf₁, hEqId⟩).symm.trans ((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hf, rfl⟩))
      obtain ⟨curB, eCur, hCurB, hEvCur, hCurD⟩ := hPost.outputs_done o ho hMut
      exact step_new_doneBounds hInv hLC hSlide hPost.preserved hf hit₁ hFNotInDone ho hCurB hEvCur hCurD
  · obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE
    obtain ⟨hneF, hNoDep⟩ := not_dep_of_item_after ha hf hf₁ (hCompF.symm ▸ hAr) hAf₁ (by simp [scopeItemOf, hCompF, Ne.symm hne, hcr]) hit₁ hIdx
    exact ⟨ob, eob, hOb, hEv, fun x hx => hPresOld hf₁ hneF hNoDep ho x (hD x hx)⟩
  · exact hSlide.mono_step (fun _ => List.mem_append_left _) fun b _ si hSl _ hNotIn =>
      hUntouched fun o ho =>
        have hBufNe : o.buffer ≠ b.sym := fun hEq =>
          hNotIn f (.directFunc f.id) ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, hEq⟩) (by simp [scopeItemOf, hCompF]) (by simp)
        ⟨hBufNe, fun hPO _ hSameR => by rw [slideInfo_findRoot hSl, findRoot_of_parentOf?_none hPO] at hSameR; exact hBufNe hSameR.symm⟩

theorem ScopePreDone.step_childLoop (hInv : SimInv ctx r env live done st) (hLC : LiveComplete ctx r live)
    (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size) (hPar : ctx.spec.loops.parentOf c = r)
    (hSplit : ctx.ap.resolved.scopeItems r = doneItems ++ .childLoop c :: rest)
    (hPre : ScopePreDone ctx r env done doneItems) (hSlide : SlideCarryInv ctx r env done doneItems)
    (hPost : ChildLoopPostDone ctx r c live env done done') :
    ScopePreDone ctx r env done' (doneItems ++ [.childLoop c]) ∧
    SlideCarryInv ctx r env done' (doneItems ++ [.childLoop c]) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hCNotInDone, _, hLtLeft⟩ := split_nodup_idx (hv.scopeItems_nodup r hInv.hr) hSplit
  have hPresNotInC : ∀ v, (hasAnyFold ctx.fp (ctx.al.forest.findRoot v) = false ∨
      ∀ prodR, ctx.spec.findProducer? (ctx.al.forest.findRoot v) = some prodR →
        ¬ ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt prodR.id)) → ∀ x, done v x → done' v x := fun v hCond x hx => by
    cases hLv : live v with
    | none => exact hPost.1.nonLive v x hLv hx
    | some info =>
      obtain ⟨b, hfb, _, _⟩ := hInv.hLiveSound v info hLv; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      exact hbM.2 ▸ hPost.1.unfoldedOrOutside b info (hbM.2 ▸ hfb) (hbM.2.symm ▸ hLv)
        (by rw [(hInv.hLiveProps b info (hbM.2 ▸ hfb) (hbM.2.symm ▸ hLv)).hRootSym, hbM.2]; exact hCond) x (hbM.2.symm ▸ hx)
  refine ⟨⟨fun f₁ hf₁ hAf₁ it₁ hit₁ hMem o ho hMut hE => ?_, fun a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩, ?_⟩
  · simp only [List.mem_append, List.mem_singleton] at hMem
    rcases hMem with hOld | rfl
    · obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.1 f₁ hf₁ hAf₁ it₁ hit₁ hOld o ho hMut hE
      exact ⟨ob, eob, hOb, hEv, fun x hx => hPresNotInC o.buffer
        (root_not_in_child_of_before hInv.hr (Nat.ne_of_gt hc1) hcLt hPar (.refl c) hf₁ hAf₁ hit₁ (hLtLeft hOld) ho) x (hD x hx)⟩
    · have hcAncF : ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt f₁.id) := by
        unfold scopeItemOf at hit₁; split at hit₁; · simp at hit₁
        · cases hdc : ctx.spec.loops.directChildOf r (ctx.ap.resolved.computeAt f₁.id) with
          | none => simp [hdc] at hit₁
          | some c' => simp only [hdc, Option.map_some, Option.some.injEq, ScopeItem.childLoop.injEq] at hit₁
                       exact hit₁ ▸ (LoopNest.directChildOf_spec hv.tree_wf (hv.func_scopes_valid f₁ hf₁).2.1 hdc).2.2.2
      rcases hE with hDir | ⟨_, hEqC, hEsc⟩
      · cases hDir
      · cases hEqC; obtain ⟨curB, eCur, hCurB, hEvCur, hCurD⟩ := hPost.2 f₁ hf₁ hcAncF o ho hMut hEsc
        exact step_new_doneBounds hInv hLC hSlide hPost.1 hf₁ hit₁ hCNotInDone ho hCurB hEvCur hCurD
  · obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE
    obtain ⟨hcr0, hcrLt, hcrP, hcrR⟩ := LoopNest.directChildOf_spec hv.tree_wf hInv.hr hcr
    exact ⟨ob, eob, hOb, hEv, fun x hx => hPresNotInC o.buffer
      (root_not_in_child_of_before ha hcr0 hcrLt hcrP (.step (Nat.ne_of_gt hc1) (hPar.symm ▸ hcrR)) hf₁ hAf₁ hit₁ hIdx ho) x (hD x hx)⟩
  · exact hSlide.mono_step (fun _ => List.mem_append_left _) fun b _ si hSl _ hNotIn x hx =>
      hPresNotInC b.sym (.inr fun prod hPr hAncC => by
        rw [slideInfo_findRoot hSl] at hPr
        exact hNotIn prod (.childLoop c) hPr ((LoopNest.child_anc_props hv.tree_wf (Nat.ne_of_gt hc1) hcLt hPar
          (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hPr).1).2.1 hAncC).2.2.2 prod.id) (by simp)) x hx

end

theorem ScopePreDone.to_scopePostDone {ctx : SimCtx} {r : LoopRef} {live : LiveMap} {env : Env}
    {done done' : DonePred} (hr : r < ctx.spec.loops.size) (hPres : DonePreserved ctx r live done done')
    (hAll : ScopePreDone ctx r env done' (ctx.ap.resolved.scopeItems r)) : ScopePostDone ctx r live env done done' := by
  have hv := ctx.ha.resolved_valid
  have hFromAll : ∀ {f o}, f ∈ ctx.spec.funcs → ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
      o ∈ f.outputs → IsMutableRoot ctx o.buffer →
      (ctx.ap.resolved.computeAt f.id = r ∨ ∃ c, ctx.spec.loops.directChildOf r (ctx.ap.resolved.computeAt f.id) = some c ∧ EscapesScope ctx c o.buffer) →
      ∃ ob eob, scopeDoneBoundsAt ctx.fp r o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done' o.buffer x := by
    intro f o hf hAf ho hMut hCase; rcases hCase with hEq | ⟨c, hdc, hEscC⟩
    · exact hAll.1 f hf hAf (.directFunc f.id) (by simp [scopeItemOf, hEq]) ((hv.scopeItems_directFunc_iff r hr f hf).mpr hEq) o ho hMut (.inl rfl)
    · obtain ⟨hc0, hcLt, hcp, hca⟩ := LoopNest.directChildOf_spec hv.tree_wf (hv.func_scopes_valid f hf).2.1 hdc
      exact hAll.1 f hf hAf (.childLoop c) ((LoopNest.child_anc_props hv.tree_wf hc0 hcLt hcp (hv.func_scopes_valid f hf).2.1 hca).2.2.2 f.id)
        ((hv.scopeItems_childLoop_iff r hr c (Nat.pos_of_ne_zero hc0) hcLt).mpr hcp) o ho hMut (.inr ⟨c, rfl, hEscC⟩)
  refine ⟨hPres, fun f hf hAf o ho hMut hEsc => ?_, fun b hb si hSl hSiR => ?_⟩
  · obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho; have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    have hDoneEq := hboM.2 ▸ scopeDoneBoundsAt_eq_cur_of_not_slid_here ctx.hf hr hboM.1 fun si hSl hSiR => by
      have hSlV := ctx.hf.slideInfoValid hboM.1 hSl
      obtain ⟨_, d, hdCrop⟩ := hv.escaping_tiled r (hSiR ▸ hSlV.loopRef_pos) hr f hf hAf o ho hEsc
      exact (hSiR ▸ hSlV.not_loopCropped) d (hboM.2.symm ▸ hdCrop)
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hFromAll hf hAf ho hMut (by
      by_cases hEq : ctx.ap.resolved.computeAt f.id = r; · exact .inl hEq
      · obtain ⟨c, hc, hc0, _, hcp, _⟩ := LoopNest.directChildOf_exists hv.tree_wf (hv.func_scopes_valid f hf).2.1 (Ne.symm hEq) hAf
        exact .inr ⟨c, hc, hEsc.elim .inl fun ⟨g, hg, hCons, hNotAncR⟩ => .inr ⟨g, hg, hCons, fun hAncC => hNotAncR (.trans (.step hc0 (hcp.symm ▸ .refl r)) hAncC)⟩⟩)
    exact ⟨ob, eob, hDoneEq ▸ hOb, hEv, hD⟩
  · obtain ⟨_, _, _, hSlV, hInt⟩ := slideInfo_valid_full hb hSl
    obtain ⟨prod, hProd⟩ := Option.isSome_iff_exists.mp hInt.hasProducer
    obtain ⟨hProdMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hFromAll hProdMem (hSiR ▸ hSlV.producer_anc prod hProd) ho (hoEq.symm ▸ ctx.isMutableRoot_of_slide hb hSl)
      ((hSiR ▸ hSlV.producer_or_consumer_sep prod hProd).elim .inl fun ⟨c, hdc, g, hg, hConsG, hNotAncG⟩ =>
        .inr ⟨c, hdc, .inr ⟨g, hg, hoEq.symm ▸ hConsG, hNotAncG⟩⟩)
    rw [hoEq, show scopeDoneBoundsAt ctx.fp r b.sym = ctx.fp.rawBoundsAt r b.sym by simp [scopeDoneBoundsAt, hSl, hSiR]] at hOb
    exact ⟨ob, eob, hOb, hEv, fun x hx => hoEq ▸ hD x hx⟩

end Slinky.Builder
