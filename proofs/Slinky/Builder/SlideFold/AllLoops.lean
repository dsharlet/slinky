/-
All-loops and user fold-factor certification (slideAndFold_valid).
-/

module

public import Slinky.Builder.SlideFold.Concurrency

@[expose] public section

namespace Slinky.Builder

/-! ### All-Loops & User Fold-Factor Certification (`slideAndFold_valid`) -/

theorem okVarWithOMV_of_mem_sub {ap : AnalyzedPipeline} {r : LoopRef} {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p, p ∈ omvs₁ → p ∈ omvs₂) {v : Var} :
    OkVarWithOMV ap r omvs₁ v → OkVarWithOMV ap r omvs₂ v :=
  okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSub

theorem intEnvWithOMV_of_mem_sub {ap : AnalyzedPipeline} {r : LoopRef} {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p, p ∈ omvs₂ → p ∈ omvs₁) {env : Env} :
    IntEnvWithOMV ap r omvs₁ env → IntEnvWithOMV ap r omvs₂ env :=
  fun ⟨h1, h2, h3, h4⟩ => ⟨h1, h2, h3, fun a mv hm hAnc => h4 a mv (hSub (a, mv) hm) hAnc⟩

theorem range_split_eq {n : Nat} {done rem : List Nat} {i : Nat}
    (h : List.range n = done ++ i :: rem) :
    i = done.length ∧ i < n := by
  have hlt : done.length < n := by have := congrArg List.length h; simp at this; omega
  have hGet := congrArg (·[done.length]?) h; simp [List.getElem?_range hlt] at hGet; exact ⟨hGet.symm, hGet.symm ▸ hlt⟩

theorem sfs_find?_of_refs {sfs : List ScopeFoldInfo}
    (hRefs : ∀ k < sfs.length, ∃ sfi, sfs[k]? = some sfi ∧ sfi.ref = k + 1) :
    (∀ k < sfs.length, ∀ sfi, sfs[k]? = some sfi → sfs.find? (fun s => s.ref == k + 1) = some sfi) ∧
    (∀ r, r = 0 ∨ sfs.length < r → sfs.find? (fun s => s.ref == r) = none) := by
  have hRefAt : ∀ k (hk : k < sfs.length), sfs[k].ref = k + 1 := fun k hk => by
    obtain ⟨s, hs, hr⟩ := hRefs k hk; rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hs; exact hs ▸ hr
  have hNodup : (sfs.map (·.ref)).Nodup := List.nodup_iff_injective_getElem.mpr fun ⟨i, hi⟩ ⟨j, hj⟩ heq =>
    Fin.ext (by simp only [List.length_map] at hi hj; simp only [List.getElem_map] at heq; have := hRefAt i hi; have := hRefAt j hj; dsimp [LoopRef] at *; omega)
  exact ⟨fun k hk sfi hget => (list_find?_eq_some_of_nodup_key (key := (·.ref)) hNodup).mpr
    ⟨List.mem_of_getElem? hget, by rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hget; exact hget ▸ hRefAt k hk⟩,
    fun r hr => List.find?_eq_none.mpr fun s hs => by obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hs; have := hRefAt k hk; simp_bool; dsimp [LoopRef] at *; omega⟩

theorem isAlwaysIntVar_lt_next {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} {omvs : List (LoopRef × Var)} {nxt : Nat}
    (hNxtGe : ap.nextVarId ≤ nxt)
    (hOmvLt : ∀ p ∈ omvs, p.2.id < nxt)
    {v : Var} (hvAI : isAlwaysIntVar ap r omvs v = true) :
    v.id < nxt := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hResLe := le_trans (ha.san_init ▸ ha.san_wf.init_le) ha.san_next_le; have hNxtEq := hv.nextVarId_eq
  simp only [isAlwaysIntVar, Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, List.mem_range, Bool.and_eq_true, beq_iff_eq] at hvAI
  rcases hvAI with ((⟨hA, _⟩ | ⟨p, hp, rfl⟩) | ⟨i, hi, _, rfl⟩) | ⟨p, hp, _, rfl⟩
  · have := mem_args_le_specMaxVarId hA; unfold LoopNest.size at *; omega
  · have := (ha.san_wf.repl_bounds p hp).2; have := ha.san_next_le; omega
  · rw [hv.loopVar_eq (i + 1) (by unfold LoopNest.size at *; omega)]; dsimp only; omega
  · exact hOmvLt p hp

section AllLoopsHelpers
private abbrev sfiOf (l : List ScopeFoldInfo) (k : LoopRef) := l.find? (fun s => s.ref == k)
private abbrev rawOf (ap : AnalyzedPipeline) (l : List ScopeFoldInfo) (k : LoopRef) (v : Var) := if k == 0 then getBoxAssoc ap.rootBounds v else (sfiOf l k).bind (fun s => getBoxAssoc s.rawBounds v)
private abbrev curOf (ap : AnalyzedPipeline) (l : List ScopeFoldInfo) (k : LoopRef) (v : Var) := if k == 0 then getBoxAssoc ap.rootBounds v else (sfiOf l k).bind (fun s => getBoxAssoc s.curBounds v)
private abbrev fpOf (ap : AnalyzedPipeline) (l : List ScopeFoldInfo) (bfs : List BufferFoldInfo) (nxt : Nat) : FoldedPipeline :=
  { base := ap, scopeFolds := l, scopeConcs := [], bufFolds := bfs, nextVarId := nxt }
private theorem boxSafe_mono {P Q : Var → Prop} (hPQ : ∀ v, P v → Q v) {box : BoxExpr} (h : BoxSafe P box) : BoxSafe Q box := fun iv hiv => intervalSafe_mono hPQ (h iv hiv)

variable {ap : AnalyzedPipeline} {l : List ScopeFoldInfo} {bfs : List BufferFoldInfo} {nxt : Nat}

private theorem find_of_mem_refs (hRefs : ∀ k < l.length, ∃ sfi, l[k]? = some sfi ∧ sfi.ref = k + 1)
    {s : ScopeFoldInfo} (hs : s ∈ l) : 1 ≤ s.ref ∧ s.ref ≤ l.length ∧ sfiOf l s.ref = some s := by
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs; obtain ⟨s', hs', hRef⟩ := hRefs k hk
  rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hs'; subst s'
  exact ⟨by dsimp [LoopRef] at *; omega, by dsimp [LoopRef] at *; omega, hRef.symm ▸ (sfs_find?_of_refs hRefs).1 k hk s (by rw [List.getElem?_eq_getElem hk, hgk])⟩

private theorem okVarWithOMV_iff_foldScope (hwf : ap.spec.loops.TreeWellFormed)
    (hRefs : ∀ k < l.length, ∃ sfi, l[k]? = some sfi ∧ sfi.ref = k + 1) {r : LoopRef} (hr : r < ap.spec.loops.size) {v : Var} :
    OkVarWithOMV ap r (omvsOf ap l r) v ↔ OkVarAtFoldScope (fpOf ap l bfs nxt) r v :=
  ⟨Or.imp id fun ⟨_, _, hM, hA, hE⟩ => let ⟨s, hs, _, hmo, hEq⟩ := mem_omvsOf_iff.mp hM; let ⟨h1, _, hF⟩ := find_of_mem_refs hRefs hs; ⟨s.ref, s, _, h1, hEq ▸ hA, hF, hmo, hE⟩,
   Or.imp id fun ⟨a, s, mv, _, hA, hF, hmo, hE⟩ => let hrEq : s.ref = a := beq_iff_eq.mp (List.find?_some (p := fun x : ScopeFoldInfo => x.ref == a) hF)
     ⟨a, mv, mem_omvsOf_iff.mpr ⟨s, List.mem_of_find?_eq_some hF, (LoopNest.isAncestor_iff_Ancestor hwf hr).mpr (hrEq.symm ▸ hA), hmo, hrEq.symm⟩, hA, hE⟩⟩

private theorem foldIntEnv_imp_withOMV {fp : FoldedPipeline}
    (hRefs : ∀ k < fp.scopeFolds.length, ∃ sfi, fp.scopeFolds[k]? = some sfi ∧ sfi.ref = k + 1)
    {r : LoopRef} {env : Env} (hEnv : FoldIntEnv fp r env) : IntEnvWithOMV fp.base r (omvsOf fp.base fp.scopeFolds r) env :=
  ⟨hEnv.1, hEnv.2.1, hEnv.2.2.1, fun _ mv hM hA => let ⟨s, hs, _, hmo, hE⟩ := mem_omvsOf_iff.mp hM; let ⟨h1, _, hF⟩ := find_of_mem_refs hRefs hs; hEnv.2.2.2 s.ref s mv h1 (hE ▸ hA) hF hmo⟩

private theorem prevBufFoldsInv_congr {maxRef : LoopRef} {sfi₁ sfi₂ : LoopRef → Option ScopeFoldInfo}
    {raw₁ raw₂ : LoopRef → Var → Option BoxExpr} {omvs₁ omvs₂ : LoopRef → List (LoopRef × Var)} (hwf : ap.spec.loops.TreeWellFormed)
    (hSfi : ∀ k ≤ maxRef, sfi₂ k = sfi₁ k) (hRaw : ∀ k ≤ maxRef, ∀ v, raw₂ k v = raw₁ k v)
    (hOmv : ∀ k ≤ maxRef, ∀ p, p ∈ omvs₁ k → p ∈ omvs₂ k) (h : PrevBufFoldsInv ap maxRef sfi₁ raw₁ omvs₁ bfs) :
    PrevBufFoldsInv ap maxRef sfi₂ raw₂ omvs₂ bfs := ⟨h.1, fun b hb =>
  let ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := h.2 b hb
  ⟨bf, hF, hS, hL, hE, hNP, fun d fi hFi => let ⟨h1, h2, ⟨p1, p2, p3, p4, p5, p6⟩, hA⟩ := hFolds d fi hFi
      ⟨h1, h2, ⟨p1, p2, p3, p4, p5, fun rB hR f e eR hI => p6 rB (hRaw _ h2 _ ▸ hR) f e eR (intEnvWithOMV_of_mem_sub (hOmv _ h2) hI)⟩, hA⟩,
    fun si hSi => let ⟨h1, h2, ⟨q1, q2, q3, q4, q5, q6, q7⟩⟩ := hSl si hSi
      let hPL := Nat.le_trans (Nat.le_of_lt (LoopNest.parentOf_lt hwf (Nat.ne_of_gt q1) q2)) h2
      ⟨h1, h2, ⟨q1, q2, q3, q4, q5, q6, fun sak sfk rB cB hSak hSfk hR hC => let ⟨hO, rD, cD, g1, g2, hM⟩ := q7 sak sfk rB cB hSak (hSfi _ h2 ▸ hSfk) hR hC
        ⟨hO, rD, cD, g1, g2, fun f pE s l1 l2 hPE => hM f pE s l1 l2 (intEnvWithOMV_of_mem_sub (hOmv _ hPL) hPE)⟩⟩⟩⟩⟩

private theorem omvsOf_append_props {sfi : ScopeFoldInfo} (hwf : ap.spec.loops.TreeWellFormed)
    (hLRefs : ∀ k < l.length, ∃ s, l[k]? = some s ∧ s.ref = k + 1)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size) (hLen : l.length + 1 = r) (hSfiRef : sfi.ref = r) :
    (∀ k < r, omvsOf ap (l ++ [sfi]) k = omvsOf ap l k) ∧
    (∀ p, p ∈ omvsOf ap (l ++ [sfi]) r ↔ p ∈ match sfi.origMinVar? with | some mv => (r, mv) :: omvsOf ap l (ap.spec.loops.parentOf r) | none => omvsOf ap l (ap.spec.loops.parentOf r)) := by
  set par := ap.spec.loops.parentOf r; have hParLtSz := Nat.lt_trans (LoopNest.parentOf_lt hwf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hAncPar : ∀ s ∈ l, ap.spec.loops.isAncestor s.ref r = true ↔ ap.spec.loops.isAncestor s.ref par = true := fun s hs => by
    have hne : s.ref ≠ r := by have := (find_of_mem_refs hLRefs hs).2.1; dsimp [LoopRef] at *; omega
    rw [LoopNest.isAncestor_iff_Ancestor hwf hrLt, LoopNest.isAncestor_iff_Ancestor hwf hParLtSz]
    exact ⟨fun h => (LoopNest.Ancestor_parentOf_of_ne hne h).2, fun h => LoopNest.Ancestor.trans h (.step (Nat.ne_of_gt hr1) (.refl _))⟩
  have hFromAnc : ∀ {p}, p ∈ omvsOf ap l par → ∃ s ∈ l ++ [sfi], ap.spec.loops.isAncestor s.ref r = true ∧ s.origMinVar? = some p.2 ∧ p.1 = s.ref := fun hp =>
    let ⟨s, hs, hAP, hmo, h1⟩ := mem_omvsOf_iff.mp hp; ⟨s, List.mem_append_left _ hs, (hAncPar s hs).mpr hAP, hmo, h1⟩
  refine ⟨fun k hlt => by
    unfold omvsOf; rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
    have hNA : ap.spec.loops.isAncestor sfi.ref k = false := by cases hA : ap.spec.loops.isAncestor sfi.ref k with | false => rfl | true =>
      have hLe := LoopNest.Ancestor_le hwf (Nat.lt_trans hlt hrLt) ((LoopNest.isAncestor_iff_Ancestor hwf (Nat.lt_trans hlt hrLt)).mp hA); rw [hSfiRef] at hLe; dsimp [LoopRef] at *; omega
    simp [hNA], fun p => mem_omvsOf_iff.trans ⟨fun ⟨s, hs, hA, hmo, h1⟩ => by
    rcases List.mem_append.mp hs with hL | hS
    · have hIn := mem_omvsOf_iff.mpr ⟨s, hL, (hAncPar s hL).mp hA, hmo, h1⟩; cases sfi.origMinVar? <;> [exact hIn; exact List.mem_cons_of_mem _ hIn]
    · simp only [List.mem_singleton] at hS; subst s; rcases p with ⟨a, mv⟩; dsimp only at h1 hmo; rw [hmo]; exact List.mem_cons.mpr (.inl (by rw [h1, hSfiRef]))
  , fun hp => by cases hO : sfi.origMinVar? with | none => rw [hO] at hp; exact hFromAnc hp | some mv =>
    rw [hO] at hp; rcases List.mem_cons.mp hp with rfl | hIn
    · exact ⟨sfi, List.mem_append_right _ List.mem_cons_self, (LoopNest.isAncestor_iff_Ancestor hwf hrLt).mpr (hSfiRef ▸ .refl _), hO, hSfiRef.symm⟩
    · exact hFromAnc hIn⟩⟩

private structure AllLoopsInv (ap : AnalyzedPipeline) (nextVarId0 m : Nat) (l : List ScopeFoldInfo) (bfs : List BufferFoldInfo) (nxt : Nat) : Prop where
  nxt_ge : nextVarId0 ≤ nxt
  len : l.length = m
  refs : ∀ k < l.length, ∃ sfi, l[k]? = some sfi ∧ sfi.ref = k + 1
  omv_nodup : (l.filterMap (·.origMinVar?)).Nodup
  omv_rng : ∀ sfi ∈ l, ∀ mv, sfi.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nxt
  scopeFolds : ∀ r, 1 ≤ r → r ≤ m → ∃ sfi sa, sfiOf l r = some sfi ∧ ap.findScope? r = some sa ∧ ScopeFoldValid ap.spec (fpOf ap l bfs nxt) r sfi
  bounds : ∀ r, r ≤ m → ∀ b ∈ ap.spec.buffers, ∃ rawB curB, rawOf ap l r b.sym = some rawB ∧ curOf ap l r b.sym = some curB ∧ rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
    BoxSafe (OkVarAtFoldScope (fpOf ap l bfs nxt) r) rawB ∧ BoxSafe (OkVarAtFoldScope (fpOf ap l bfs nxt) r) curB ∧ (b.sym ∉ ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)
  boundsRel : ∀ r, 1 ≤ r → r ≤ m → ∀ sa sfi, ap.findScope? r = some sa → sfiOf l r = some sfi → ∀ b ∈ ap.spec.buffers, ∀ parRaw parCur rawB curB,
    rawOf ap l (ap.spec.loops.parentOf r) b.sym = some parRaw → curOf ap l (ap.spec.loops.parentOf r) b.sym = some parCur →
    rawOf ap l r b.sym = some rawB → curOf ap l r b.sym = some curB → ScopeBoundsFoldRel ap.spec (fpOf ap l bfs nxt) r sa b parRaw parCur rawB curB
  prevBufs : PrevBufFoldsInv ap m (sfiOf l) (rawOf ap l) (omvsOf ap l) bfs

private theorem allLoopsInv_base (ha : AnalyzedValid ap.spec ap) {bufFolds0 : List BufferFoldInfo} {nextVarId0 : Nat}
    (hInitBufs : PrevBufFoldsInv ap 0 (fun _ => none) (fun _ _ => none) (fun _ => []) bufFolds0) : AllLoopsInv ap nextVarId0 0 [] bufFolds0 nextVarId0 :=
  ⟨le_rfl, rfl, by simp, by simp, by simp, fun _ _ _ => by omega, fun r hr0 b hb => by
    rw [Nat.le_zero.mp hr0]; obtain ⟨box, hbox, hLen, hSafe, hBnd⟩ := ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hb
    have hbox' : getBoxAssoc ap.rootBounds b.sym = some box := by simpa [AnalyzedPipeline.scopeBoundsAt] using hbox
    exact ⟨box, box, by simpa [rawOf] using hbox', by simpa [curOf] using hbox', hLen, hLen, boxSafe_mono (fun _ => .inl) hSafe, boxSafe_mono (fun _ => .inl) hSafe, fun h => ⟨hBnd h, hBnd h⟩⟩,
   fun _ _ _ => by omega, ⟨hInitBufs.1, fun b hb => let ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hInitBufs.2 b hb
    ⟨bf, hF, hS, hL, hE, hNP, fun d fi h => by have := (hFolds d fi h).1; have := (hFolds d fi h).2.1; dsimp [LoopRef] at *; omega,
      fun si h => by have := (hSl si h).1; have := (hSl si h).2.1; dsimp [LoopRef] at *; omega⟩⟩⟩

private theorem allLoopsInv_step (ha : AnalyzedValid ap.spec ap) {nextVarId0 i : Nat} {sa : ScopeAnalysis}
    {parRaw parCur : List (Var × BoxExpr)} {sfi : ScopeFoldInfo} {bfs1 : List BufferFoldInfo} {nxt1 : Nat}
    (hNxt0Ge : ap.nextVarId ≤ nextVarId0) (hrLt : i + 1 < ap.spec.loops.size) (hInv : AllLoopsInv ap nextVarId0 i l bfs nxt)
    (hFindSa : ap.findScope? (i + 1) = some sa) (hParRawEq : ∀ v, getBoxAssoc parRaw v = rawOf ap l (ap.spec.loops.parentOf (i + 1)) v)
    (hParCurEq : ∀ v, getBoxAssoc parCur v = curOf ap l (ap.spec.loops.parentOf (i + 1)) v)
    (hOne : slideAndFoldOneLoop ap sa parRaw parCur (omvsOf ap l (ap.spec.loops.parentOf (i + 1))) bfs nxt = .ok (sfi, bfs1, nxt1)) :
    AllLoopsInv ap nextVarId0 (i + 1) (l ++ [sfi]) bfs1 nxt1 := by
  have hv := ha.resolved_valid; set r : LoopRef := i + 1; have hr1 : 1 ≤ r := Nat.succ_pos i
  set par : LoopRef := ap.spec.loops.parentOf r; have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
  have hParLeM : par ≤ i := by dsimp [LoopRef, r, par] at *; omega
  have hParLtSz := Nat.lt_trans hParLt hrLt; set ancOMV := omvsOf ap l par
  have hSaRef : sa.ref = r := by obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hFindSa; exact hsv.ref_eq
  have hParRel : ∀ (hp0 : par ≠ 0), ∀ b ∈ ap.spec.buffers, ∀ pR pC, rawOf ap l par b.sym = some pR → curOf ap l par b.sym = some pC →
      ∃ psa ppR ppC, ScopeBoundsFoldRel ap.spec (fpOf ap l bfs nxt) par psa b ppR ppC pR pC := fun hp0 b hb pR pC hpR hpC => by
    obtain ⟨psf, psa, hPsf, hPsa, _⟩ := hInv.scopeFolds par (Nat.pos_of_ne_zero hp0) hParLeM
    obtain ⟨ppR, ppC, hppR, hppC, _⟩ := hInv.bounds (ap.spec.loops.parentOf par) (by have := LoopNest.parentOf_lt hv.tree_wf hp0 hParLtSz; dsimp [LoopRef] at *; omega) b hb
    exact ⟨psa, ppR, ppC, hInv.boundsRel par (Nat.pos_of_ne_zero hp0) hParLeM psa psf hPsa hPsf b hb ppR ppC pR pC hppR hppC hpR hpC⟩
  have hPrevSub : PrevBufFoldsInv ap (sa.ref - 1) (sfiOf l) (rawOf ap l) (omvsOf ap l) bfs := by rw [show sa.ref - 1 = i by rw [hSaRef]; rfl]; exact hInv.prevBufs
  obtain ⟨hSfiRef, hNxt1Ge, hSfiOmvRng, hOrigS, hOrigB, hFinS, hFinB, hO2F, hF2O, hFinCov, hOneComp, hOneRel, hSlMono1, hSlSrc1, hPrev1⟩ :=
    slideAndFoldOneLoop_props ha (hSaRef ▸ hr1) (hSaRef ▸ hrLt) (hSaRef ▸ hFindSa) (le_trans hNxt0Ge hInv.nxt_ge)
      (fun p hp => let ⟨s, hs, _, hmo, _⟩ := mem_omvsOf_iff.mp hp; let ⟨h1, h2⟩ := hInv.omv_rng s hs p.2 hmo; ⟨le_trans hNxt0Ge h1, h2⟩)
      (fun p hp => let ⟨s, hs, _, _, h1⟩ := mem_omvsOf_iff.mp hp; let ⟨_, hLe, _⟩ := find_of_mem_refs hInv.refs hs; by rw [h1, hSaRef, hInv.len] at *; dsimp [LoopRef, r] at *; omega)
      (fun p hp => let ⟨s, hs, hA, _, h1⟩ := mem_omvsOf_iff.mp hp; by rw [h1, hSaRef]; exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hA)
      (fun b hb => by
        obtain ⟨pR, pC, hpR, hpC, hRL, hCL, hRS, hCS, hBnd⟩ := hInv.bounds par hParLeM b hb
        have hC := fun v => (okVarWithOMV_iff_foldScope (bfs := bfs) (nxt := nxt) hv.tree_wf hInv.refs hParLtSz (v := v)).mpr
        refine ⟨pR, pC, (hParRawEq b.sym).trans hpR, (hParCurEq b.sym).trans hpC, hRL, hCL, hSaRef ▸ boxSafe_mono hC hRS, hSaRef ▸ boxSafe_mono hC hCS, fun hni => ⟨(hBnd hni).1, (hBnd hni).2, fun f e => ?_⟩⟩
        by_cases hp0 : par = 0
        · simp only [rawOf, curOf, hp0, beq_self_eq_true, ↓reduceIte] at hpR hpC; rw [hpR, Option.some.injEq] at hpC; subst pC; exact boxEvalCovers_refl f e pR
        · obtain ⟨_, _, _, hRel⟩ := hParRel hp0 b hb pR pC hpR hpC; exact hRel.cur_covers_raw hni f e)
      (fun b hb hNoSl => by
        rw [hParCurEq b.sym, hParRawEq b.sym]; by_cases hp0 : par = 0; · simp [rawOf, curOf, hp0]
        · obtain ⟨pR, pC, hpR, hpC, _⟩ := hInv.bounds par hParLeM b hb; obtain ⟨_, _, _, hRel⟩ := hParRel hp0 b hb pR pC hpR hpC
          rw [hpC, hpR, hRel.not_slid_eq fun si hSl => let ⟨bf, hF, hS⟩ := option_bind_eq_some.mp hSl; fun hAnc => hNoSl bf si hF hS (hSaRef.symm ▸ hAnc)])
      hPrevSub hOne
  have hSfiRefR : sfi.ref = r := hSfiRef.trans hSaRef; rw [hSaRef] at hOrigS hFinS hFinCov hOneComp hOneRel hSlSrc1 hPrev1
  have hNewRefs : ∀ k < (l ++ [sfi]).length, ∃ s, (l ++ [sfi])[k]? = some s ∧ s.ref = k + 1 := fun k hk =>
    if hlt : k < l.length then by rw [List.getElem?_append_left hlt]; exact hInv.refs k hlt
    else by rw [show k = l.length by simp at hk; omega, List.getElem?_append_right le_rfl]; simp [hSfiRefR, r, hInv.len]
  have hSfiAtLt : ∀ k < r, sfiOf (l ++ [sfi]) k = sfiOf l k := fun k hlt => by unfold sfiOf; rw [List.find?_append]; simp [hSfiRefR, beq_false_of_ne (Nat.ne_of_gt hlt)]
  have hSfiAtR : sfiOf (l ++ [sfi]) r = some sfi := by unfold sfiOf; rw [List.find?_append, (sfs_find?_of_refs hInv.refs).2 r (.inr (by rw [hInv.len]; dsimp [LoopRef, r]; omega))]; simp [hSfiRefR]
  have hRawAtLt : ∀ k < r, ∀ v, rawOf ap (l ++ [sfi]) k v = rawOf ap l k v := fun k hlt v => by dsimp [rawOf]; rw [hSfiAtLt k hlt]
  have hCurAtLt : ∀ k < r, ∀ v, curOf ap (l ++ [sfi]) k v = curOf ap l k v := fun k hlt v => by dsimp [curOf]; rw [hSfiAtLt k hlt]
  have hRawAtR : ∀ v, rawOf ap (l ++ [sfi]) r v = getBoxAssoc sfi.rawBounds v := fun v => by dsimp [rawOf, r]; rw [hSfiAtR]; rfl
  have hCurAtR : ∀ v, curOf ap (l ++ [sfi]) r v = getBoxAssoc sfi.curBounds v := fun v => by dsimp [curOf, r]; rw [hSfiAtR]; rfl
  obtain ⟨hOmvsLt, hOmvsRIff⟩ := omvsOf_append_props hv.tree_wf hInv.refs hr1 hrLt (by rw [hInv.len]) hSfiRefR
  have hOkMono : ∀ {k v}, OkVarAtFoldScope (fpOf ap l bfs nxt) k v → OkVarAtFoldScope (fpOf ap (l ++ [sfi]) bfs1 nxt1) k v
    | _, _, .inl h => .inl h
    | _, v, .inr ⟨a, s, _, h1, hAnc, hF, hmo, rfl⟩ =>
      .inr ⟨a, s, v, h1, hAnc, (hSfiAtLt a (by have := (find_of_mem_refs hInv.refs (List.mem_of_find?_eq_some hF)).2.1; have hEq : s.ref = a := beq_iff_eq.mp (List.find?_some (p := fun x : ScopeFoldInfo => x.ref == a) hF); rw [hInv.len] at this; dsimp [LoopRef, r] at *; omega)).trans hF, hmo, rfl⟩
  have hNewOmvNd : ((l ++ [sfi]).filterMap (·.origMinVar?)).Nodup := by
    rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
    cases hO : sfi.origMinVar? with | none => simpa using hInv.omv_nodup | some mv =>
      exact List.nodup_append.mpr ⟨hInv.omv_nodup, by simp, fun x hx y hy heq => by
        simp only [List.mem_singleton] at hy; rw [hy] at heq; subst x; obtain ⟨s, hs, hsm⟩ := List.mem_filterMap.mp hx; have := (hInv.omv_rng s hs mv hsm).2; have := (hSfiOmvRng mv hO).1; omega⟩
  refine ⟨le_trans hInv.nxt_ge hNxt1Ge, by simp [hInv.len, r], hNewRefs, hNewOmvNd, fun s hs mv hmv =>
    (List.mem_append.mp hs).elim (fun hL => ⟨(hInv.omv_rng s hL mv hmv).1, Nat.lt_of_lt_of_le (hInv.omv_rng s hL mv hmv).2 hNxt1Ge⟩)
      (fun hS => by simp only [List.mem_singleton] at hS; subst s; exact ⟨le_trans hInv.nxt_ge (hSfiOmvRng mv hmv).1, (hSfiOmvRng mv hmv).2⟩), ?_, ?_, ?_, ?_⟩
  · intro k hk1 hkLe; by_cases hlt : k < r
    · obtain ⟨sfk, sak, h1, h2, hSFV⟩ := hInv.scopeFolds k hk1 (by dsimp [LoopRef, r] at *; omega)
      have hParKLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hk1) (Nat.lt_trans hlt hrLt)) hlt
      exact ⟨sfk, sak, (hSfiAtLt k hlt).trans h1, h2, ⟨hSFV.ref_eq, intervalSafe_mono (fun _ => hOkMono) hSFV.origLoopBounds_safe, hSFV.origLoopBounds_bounded,
        intervalSafe_mono (fun _ => hOkMono) hSFV.loopBounds_safe, hSFV.loopBounds_bounded, hSFV.loopBounds_of_orig, hSFV.orig_of_loopBounds,
        fun buf dim hC pC piv hpC => hSFV.covers_crops buf dim hC pC piv (by change curOf ap (l ++ [sfi]) _ buf = some pC at hpC; rwa [hCurAtLt _ hParKLt buf] at hpC)⟩⟩
    · obtain rfl : k = r := by dsimp [LoopRef, r] at *; omega
      have hParC := fun v hv' => (okVarWithOMV_iff_foldScope (bfs := bfs1) (nxt := nxt1) hv.tree_wf hNewRefs hParLtSz (v := v)).mp (hOmvsLt par hParLt ▸ hv')
      exact ⟨sfi, sa, hSfiAtR, hFindSa, ⟨hSfiRefR, intervalSafe_mono hParC hOrigS, hOrigB, intervalSafe_mono hParC hFinS, hFinB, hO2F, hF2O,
        fun buf dim hC pC piv hpC => hFinCov buf dim hC pC piv (by change curOf ap (l ++ [sfi]) par buf = some pC at hpC; rwa [hCurAtLt par hParLt buf, ← hParCurEq buf] at hpC)⟩⟩
  · intro k hkLe b hb; by_cases hlt : k < r
    · obtain ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := hInv.bounds k (by dsimp [LoopRef, r] at *; omega) b hb
      exact ⟨rB, cB, (hRawAtLt k hlt b.sym).trans h1, (hCurAtLt k hlt b.sym).trans h2, h3, h4, boxSafe_mono (fun _ => hOkMono) h5, boxSafe_mono (fun _ => hOkMono) h6, h7⟩
    · obtain rfl : k = r := by dsimp [LoopRef, r] at *; omega
      obtain ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := hOneComp b hb
      have hC := fun v hv' => (okVarWithOMV_iff_foldScope (bfs := bfs1) (nxt := nxt1) hv.tree_wf hNewRefs hrLt (v := v)).mp (okVarWithOMV_of_mem_sub (fun p => (hOmvsRIff p).mpr) hv')
      exact ⟨rB, cB, (hRawAtR b.sym).trans h1, (hCurAtR b.sym).trans h2, h3, h4, boxSafe_mono hC h5, boxSafe_mono hC h6, h7⟩
  · intro k hk1 hkLe sak sfk hSak hSfk b hb pR pC rB cB hpR hpC hrB hcB; by_cases hlt : k < r
    · have hParKLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hk1) (Nat.lt_trans hlt hrLt)) hlt
      have hRel := hInv.boundsRel k hk1 (by dsimp [LoopRef, r] at *; omega) sak sfk hSak (hSfiAtLt k hlt ▸ hSfk) b hb pR pC rB cB
        (hRawAtLt _ hParKLt b.sym ▸ hpR) (hCurAtLt _ hParKLt b.sym ▸ hpC) (hRawAtLt k hlt b.sym ▸ hrB) (hCurAtLt k hlt b.sym ▸ hcB)
      have hObsC : ∀ {sg : SanitizedFunc} {obs}, sg.orig.outputs.mapM (fun o => curOf ap (l ++ [sfi]) k o.buffer) = some obs →
          sg.orig.outputs.mapM (fun o => curOf ap l k o.buffer) = some obs := fun hObs => by rw [← mapM_option_congr (fun o _ => hCurAtLt k hlt o.buffer)]; exact hObs
      exact ⟨hRel.raw_covers_parent, hRel.cur_covers_raw, hRel.cur_covers_parent, hRel.tiled_eq, hRel.untiled_outside_eq, hRel.untiled_unconsumed,
        fun h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs => hRel.untiled_consumer_input h1 h2 h3 h4 f hP hAF sg hsg hLF obs (hObsC hObs),
        fun h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs => hRel.untiled_consumer_pad h1 h2 h3 h4 f hP hAF sg hsg hLF obs (hObsC hObs),
        fun hNoSl => hRel.not_slid_eq fun si hSl => let ⟨bf0, hF0, hS0⟩ := option_bind_eq_some.mp hSl; let ⟨bf1, hF1, hS1⟩ := hSlMono1 b.sym bf0 si hF0 hS0; hNoSl si (option_bind_eq_some.mpr ⟨bf1, hF1, hS1⟩),
        fun hni si hSl hne hAncK => let ⟨bf1, hF1, hS1⟩ := option_bind_eq_some.mp hSl
          (hSlSrc1 b.sym bf1 si hF1 hS1).elim (fun ⟨bf0, hF0, hS0⟩ => hRel.slid_strict_desc_iff hni si (option_bind_eq_some.mpr ⟨bf0, hF0, hS0⟩) hne hAncK)
            (fun hEqR => absurd (LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hlt hrLt) hAncK) (by rw [hEqR]; dsimp [LoopRef, r] at *; omega))⟩
    · obtain rfl : k = r := by dsimp [LoopRef, r] at *; omega
      rw [hFindSa, Option.some.injEq] at hSak; subst sak; rw [hSfiAtR, Option.some.injEq] at hSfk; subst sfk
      obtain ⟨c1, c2, c3, c4, c5, c6⟩ := hOneRel b hb pR pC rB cB ((hParRawEq b.sym).trans (hRawAtLt par hParLt b.sym ▸ hpR))
        ((hParCurEq b.sym).trans (hCurAtLt par hParLt b.sym ▸ hpC)) (hRawAtR b.sym ▸ hrB) (hCurAtR b.sym ▸ hcB)
      have hObsC : ∀ {sg : SanitizedFunc} {obs}, sg.orig.outputs.mapM (fun o => curOf ap (l ++ [sfi]) r o.buffer) = some obs →
          sg.orig.outputs.mapM (fun o => getBoxAssoc sfi.curBounds o.buffer) = some obs := fun hObs => by rw [← mapM_option_congr (fun o _ => hCurAtR o.buffer)]; exact hObs
      exact ⟨fun hni f e => (c1 hni f e).1, fun hni f e => (c1 hni f e).2.1, fun hni f e => (c1 hni f e).2.2, c2, fun hnt => (c3 hnt).1, fun hnt => (c3 hnt).2,
        fun h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs => (c4 h1 h2 h3 h4 f hP hAF sg hsg hLF obs (hObsC hObs)).1,
        fun h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs => (c4 h1 h2 h3 h4 f hP hAF sg hsg hLF obs (hObsC hObs)).2,
        fun hNoSl => c5 fun bf si hF hS => hNoSl si (option_bind_eq_some.mpr ⟨bf, hF, hS⟩),
        fun hni si hSl hne hAncR => let ⟨bf1, hF1, hS1⟩ := option_bind_eq_some.mp hSl; (hSlSrc1 b.sym bf1 si hF1 hS1).elim (fun ⟨bf0, hF0, hS0⟩ => c6 hni bf0 si hF0 hS0 hAncR) (fun hEqR => absurd hEqR hne)⟩
  · refine prevBufFoldsInv_congr hv.tree_wf
      (fun k hk => if he : k = r then by subst he; simp [hSfiAtR] else by rw [hSfiAtLt k (by dsimp [LoopRef, r] at *; omega), beq_false_of_ne he]; rfl)
      (fun k hk v => if he : k = r then by subst he; simp [hRawAtR] else by rw [hRawAtLt k (by dsimp [LoopRef, r] at *; omega) v, beq_false_of_ne he]; rfl)
      (fun k hk p hp => if he : k = r then by subst he; simp only [beq_self_eq_true, ↓reduceIte] at hp; exact (hOmvsRIff p).mpr hp
        else by rw [hOmvsLt k (by dsimp [LoopRef, r] at *; omega)]; simp only [beq_false_of_ne he, Bool.false_eq_true, ↓reduceIte] at hp
                by_cases hpEq : k = par; · subst hpEq; simpa [ancOMV] using hp
                · simp only [show (k == ap.spec.loops.parentOf r) = false from beq_false_of_ne hpEq, Bool.false_eq_true, ↓reduceIte] at hp; exact hp)
      (hPrev1 (fun _ _ hEq => by rw [hEq]))

private theorem slideAndFoldAllLoops_inv (ha : AnalyzedValid ap.spec ap) {bufFolds0 : List BufferFoldInfo} {nextVarId0 : Nat}
    {sfs : List ScopeFoldInfo} {bufFoldsFinal : List BufferFoldInfo} {nextVarIdFinal : Nat}
    (hNxt0Ge : ap.nextVarId ≤ nextVarId0) (hInitBufs : PrevBufFoldsInv ap 0 (fun _ => none) (fun _ _ => none) (fun _ => []) bufFolds0)
    (hRun : slideAndFoldAllLoops ap bufFolds0 nextVarId0 = .ok (sfs, bufFoldsFinal, nextVarIdFinal)) :
    AllLoopsInv ap nextVarId0 (ap.spec.loops.size - 1) sfs bufFoldsFinal nextVarIdFinal := by
  suffices AllLoopsInv ap nextVarId0 (List.range (ap.spec.loops.size - 1)).length sfs bufFoldsFinal nextVarIdFinal by rwa [List.length_range] at this
  unfold slideAndFoldAllLoops at hRun
  refine foldlM_except_inv (P := fun done acc => AllLoopsInv ap nextVarId0 done.length acc.1 acc.2.1 acc.2.2)
    (List.range (ap.spec.loops.size - 1)) ([], bufFolds0, nextVarId0) (sfs, bufFoldsFinal, nextVarIdFinal) (allLoopsInv_base ha hInitBufs) ?_ hRun
  intro done i rem ⟨l, bfs, nxt⟩ ⟨l', bfs', nxt'⟩ hSplit hP hStep
  obtain ⟨hiEq, hiLt⟩ := range_split_eq hSplit; have hrLt : i + 1 < ap.spec.loops.size := by unfold LoopNest.size at hiLt ⊢; omega
  simp only [bind, Except.bind] at hStep; cases hFindSa : ap.findScope? (i + 1) with | none => simp [hFindSa] at hStep | some sa =>
  simp only [hFindSa] at hStep
  have ⟨parRaw, parCur, hPR, hPC, hS1⟩ : ∃ parRaw parCur, (∀ v, getBoxAssoc parRaw v = rawOf ap l (ap.spec.loops.parentOf (i + 1)) v) ∧
      (∀ v, getBoxAssoc parCur v = curOf ap l (ap.spec.loops.parentOf (i + 1)) v) ∧
      (slideAndFoldOneLoop ap sa parRaw parCur (omvsOf ap l (ap.spec.loops.parentOf (i + 1))) bfs nxt >>= fun (sfi, bfs', nxt') => .ok (l ++ [sfi], bfs', nxt')) = .ok (l', bfs', nxt') := by
    by_cases hp0 : ap.spec.loops.parentOf (i + 1) = 0
    · simp only [hp0, beq_self_eq_true, ↓reduceIte] at hStep
      exact ⟨ap.rootBounds, ap.rootBounds, fun v => by simp [rawOf, hp0], fun v => by simp [curOf, hp0], by simpa [omvsOf, hp0, bind, Except.bind] using hStep⟩
    · have hne : (ap.spec.loops.parentOf (i + 1) == 0) = false := beq_false_of_ne hp0; simp only [hne, Bool.false_eq_true, ↓reduceIte] at hStep
      cases hPsf : l.find? (fun s => s.ref == ap.spec.loops.parentOf (i + 1)) with | none => simp [hPsf] at hStep | some psf =>
      exact ⟨psf.rawBounds, psf.curBounds, fun v => by simp [rawOf, sfiOf, hne, hPsf], fun v => by simp [curOf, sfiOf, hne, hPsf], by simpa [hPsf, omvsOf, bind, Except.bind] using hStep⟩
  peel_monad at hS1; obtain ⟨⟨sfi, bfs1, nxt1⟩, hOne, rfl, rfl, rfl⟩ := hS1
  simpa [List.length_append, hiEq] using allLoopsInv_step ha hNxt0Ge hrLt (hiEq ▸ hP) hFindSa hPR hPC hOne
end AllLoopsHelpers

/-- Certify `slideAndFoldAllLoops` across all non-root loops `1 .. spec.loops.size - 1`. -/
theorem slideAndFoldAllLoops_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {bufFolds0 : List BufferFoldInfo} {nextVarId0 : Nat}
    {sfs : List ScopeFoldInfo} {bufFoldsFinal : List BufferFoldInfo} {nextVarIdFinal : Nat}
    (hNxt0Ge : ap.nextVarId ≤ nextVarId0)
    (hInitBufs : PrevBufFoldsInv ap 0 (fun _ => none) (fun _ _ => none) (fun _ => []) bufFolds0)
    (hRun : slideAndFoldAllLoops ap bufFolds0 nextVarId0 = .ok (sfs, bufFoldsFinal, nextVarIdFinal)) :
    let sfiAt (k : LoopRef) : Option ScopeFoldInfo := sfs.find? (fun s => s.ref == k)
    let rawAt (k : LoopRef) (v : Var) : Option BoxExpr :=
      if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.rawBounds v)
    let curAt (k : LoopRef) (v : Var) : Option BoxExpr :=
      if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.curBounds v)
    nextVarId0 ≤ nextVarIdFinal ∧
    sfs.length = spec.loops.size - 1 ∧
    (∀ k < sfs.length, ∃ sfi, sfs[k]? = some sfi ∧ sfi.ref = k + 1) ∧
    (sfs.filterMap (·.origMinVar?)).Nodup ∧
    (∀ sfi ∈ sfs, ∀ mv, sfi.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nextVarIdFinal) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size →
      ∃ sfi sa, sfiAt r = some sfi ∧ ap.findScope? r = some sa ∧ sfi.ref = r ∧
        IntervalSafe (OkVarWithOMV ap (spec.loops.parentOf r) (omvsOf ap sfs (spec.loops.parentOf r))) sfi.origLoopBounds ∧
        isBoundedInterval sfi.origLoopBounds = true ∧
        IntervalSafe (OkVarWithOMV ap (spec.loops.parentOf r) (omvsOf ap sfs (spec.loops.parentOf r))) sfi.loopBounds ∧
        isBoundedInterval sfi.loopBounds = true ∧
        (∀ fnEnv env oLo oHi,
          evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
          ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
        (∀ fnEnv env lLo lHi,
          evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
          ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) ∧
        (∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
          ∀ parCur piv, curAt (spec.loops.parentOf r) buf = some parCur → parCur[dim]? = some piv →
            ∀ fnEnv env lbLo lbHi,
              evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
              ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))) ∧
    (∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
      ∃ rawB curB, rawAt r b.sym = some rawB ∧ curAt r b.sym = some curB ∧
        rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap r (omvsOf ap sfs r)) rawB ∧
        BoxSafe (OkVarWithOMV ap r (omvsOf ap sfs r)) curB ∧
        (b.sym ∉ spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size → ∀ sa sfi, ap.findScope? r = some sa → sfiAt r = some sfi →
      ∀ b ∈ spec.buffers, ∀ parRaw parCur rawB curB,
        rawAt (spec.loops.parentOf r) b.sym = some parRaw →
        curAt (spec.loops.parentOf r) b.sym = some parCur →
        rawAt r b.sym = some rawB → curAt r b.sym = some curB →
        (b.sym ∉ spec.inputs → ∀ fnEnv env,
          BoxEvalCovers fnEnv env rawB parRaw ∧ BoxEvalCovers fnEnv env curB rawB ∧ BoxEvalCovers fnEnv env curB parCur) ∧
        (∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
          ∃ pRawIv pCurIv, parRaw[dim]? = some pRawIv ∧ parCur[dim]? = some pCurIv ∧
            let tile : IntervalExpr :=
              ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
            rawB = parRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
            curB = parCur.set dim (IntervalExpr.intersect pCurIv tile)) ∧
        ((∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ((b.sym ∈ spec.outputs ∨
            ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
            rawB = parRaw ∧ curB = parCur) ∧
          (b.sym ∉ spec.outputs → b.constant.isNone = true →
            (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
            (rawB = parRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
            (curB = parCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
              curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) parCur))) ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
            ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
              ∀ outBoxes, sg.orig.outputs.mapM (fun o => curAt r o.buffer) = some outBoxes →
                (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                  let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                  rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn parRaw rawB) ∧
                (∀ copyOp o ob padInp,
                  sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                  sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) parRaw rawB)) ∧
        ((∀ bf si, findBufFoldList? bufFoldsFinal b.sym = some bf → bf.slideInfo? = some si →
            ¬ spec.loops.Ancestor si.loopRef r) → curB = rawB) ∧
        (b.sym ∉ spec.inputs →
          ∀ bf si, findBufFoldList? bufFoldsFinal b.sym = some bf → bf.slideInfo? = some si →
            si.loopRef ≠ r → spec.loops.Ancestor si.loopRef r →
            ∀ fnEnv env eRaw eParCur eCur,
              evalPureBox fnEnv env rawB = .ok eRaw → evalPureBox fnEnv env parCur = .ok eParCur →
              evalPureBox fnEnv env curB = .ok eCur →
              ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c)) ∧
    PrevBufFoldsInv ap (spec.loops.size - 1) sfiAt rawAt (omvsOf ap sfs) bufFoldsFinal := by
  have hspec := ha.spec_eq; subst hspec; have hInv := slideAndFoldAllLoops_inv ha hNxt0Ge hInitBufs hRun; have hwf := ha.resolved_valid.tree_wf
  have hConv := fun {r} (hr : r < ap.spec.loops.size) v => (okVarWithOMV_iff_foldScope (bfs := bufFoldsFinal) (nxt := nextVarIdFinal) hwf hInv.refs hr (v := v)).mpr
  exact ⟨hInv.nxt_ge, hInv.len, hInv.refs, hInv.omv_nodup, hInv.omv_rng,
    fun r hr1 hrLt => let ⟨sfi, sa, h1, h2, hV⟩ := hInv.scopeFolds r hr1 (by omega); let hC := hConv (Nat.lt_trans (LoopNest.parentOf_lt hwf (Nat.ne_of_gt hr1) hrLt) hrLt)
      ⟨sfi, sa, h1, h2, hV.ref_eq, intervalSafe_mono hC hV.origLoopBounds_safe, hV.origLoopBounds_bounded, intervalSafe_mono hC hV.loopBounds_safe, hV.loopBounds_bounded, hV.loopBounds_of_orig, hV.orig_of_loopBounds, hV.covers_crops⟩,
    fun r hrLt b hb => let ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := hInv.bounds r (by omega) b hb
      ⟨rB, cB, h1, h2, h3, h4, boxSafe_mono (hConv hrLt) h5, boxSafe_mono (hConv hrLt) h6, h7⟩,
    fun r hr1 hrLt sa sfi hSa hSfi b hb pR pC rB cB hpR hpC hrB hcB =>
      let hR := hInv.boundsRel r hr1 (by omega) sa sfi hSa hSfi b hb pR pC rB cB hpR hpC hrB hcB
      ⟨fun h f e => ⟨hR.raw_covers_parent h f e, hR.cur_covers_raw h f e, hR.cur_covers_parent h f e⟩, hR.tiled_eq, fun h => ⟨hR.untiled_outside_eq h, hR.untiled_unconsumed h⟩,
       fun h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs => ⟨hR.untiled_consumer_input h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs, hR.untiled_consumer_pad h1 h2 h3 h4 f hP hAF sg hsg hLF obs hObs⟩,
       fun hNoSl => hR.not_slid_eq fun si hSl => let ⟨bf, hF, hS⟩ := option_bind_eq_some.mp hSl; hNoSl bf si hF hS,
       fun hni bf si hF hS => hR.slid_strict_desc_iff hni si (option_bind_eq_some.mpr ⟨bf, hF, hS⟩)⟩, hInv.prevBufs⟩

section UserFoldHelpers
variable {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo} {bfs1 : List BufferFoldInfo}

private def UserBufsInv (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo) (bfs1 bfs : List BufferFoldInfo) : Prop :=
  bfs.map (·.sym) = ap.spec.buffers.map (·.sym) ∧
  (∀ v, (findBufFoldList? bfs v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) ∧
  (∀ (v : Var) (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo), findBufFoldList? bfs v = some bf → bf.foldFactors[d]? = some (some fi) →
    (∃ bf1 fi1, findBufFoldList? bfs1 v = some bf1 ∧ bf1.foldFactors[d]? = some (some fi1) ∧
      fi1.loopRef = fi.loopRef ∧ fi1.factor ≤ fi.factor) ∨ fi.loopRef = ap.resolved.storeAt v) ∧
  ∀ b ∈ ap.spec.buffers, ∃ bf, findBufFoldList? bfs b.sym = some bf ∧ bf.sym = b.sym ∧ bf.foldFactors.length = b.dims.length ∧
    ((b.sym ∈ ap.spec.inputs ∨ b.sym ∈ ap.spec.outputs ∨ b.constant.isSome = true) → (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧ bf.slideInfo? = none) ∧
    ((ap.spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
    (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → DimFoldValidAt ap (rawOf ap sfs) (omvsOf ap sfs) b d fi ∧ ∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef) ∧
    (∀ si, bf.slideInfo? = some si → 1 ≤ si.loopRef ∧ si.loopRef < ap.spec.loops.size ∧ SlideValidAt ap (sfiOf sfs) (omvsOf ap sfs) b si)

private theorem userBufsInv_setDimFold (ha : AnalyzedValid ap.spec ap) {bfs : List BufferFoldInfo} (hInv : UserBufsInv ap sfs bfs1 bfs)
    {bN : BufferExpr} (hbN : bN ∈ ap.spec.buffers) (hNotIn : bN.sym ∉ ap.spec.inputs) (hNotOut : bN.sym ∉ ap.spec.outputs) (hNotConst : bN.constant.isNone = true)
    {bfN : BufferFoldInfo} (hFindN : findBufFoldList? bfs bN.sym = some bfN) {d : Nat} (hdLt : d < bN.dims.length) {newFi : DimFoldInfo}
    (hWidenNew : (∃ bf1 fi1, findBufFoldList? bfs1 bN.sym = some bf1 ∧ bf1.foldFactors[d]? = some (some fi1) ∧
        fi1.loopRef = newFi.loopRef ∧ fi1.factor ≤ newFi.factor) ∨ newFi.loopRef = ap.resolved.storeAt bN.sym)
    (hDF : DimFoldValidAt ap (rawOf ap sfs) (omvsOf ap sfs) bN d newFi) (hAncSi : ∀ si, bfN.slideInfo? = some si → ap.spec.loops.Ancestor newFi.loopRef si.loopRef) :
    UserBufsInv ap sfs bfs1 (setDimFoldList bfs bN.sym d newFi) := by
  obtain ⟨hMap, hSl, hWid, hBufs⟩ := hInv; have hnd := hMap ▸ ha.resolved_valid.buf_syms_nodup
  obtain ⟨bf', hF', hSymN, hLenN, _, hNoProdN, hFoldsN, hSlideN⟩ := hBufs bN hbN; rw [hFindN, Option.some.injEq] at hF'; subst bf'
  refine ⟨(setDimFoldList_map_sym ..).trans hMap,
    fun v => if hv : v = bN.sym then by subst hv; rw [setDimFoldList_find_self hnd hFindN, ← hSl bN.sym, hFindN]; rfl else by rw [setDimFoldList_find_ne hnd hv, hSl v],
    fun v bf d' fi hF hG => if hv : v = bN.sym then by
        subst hv; rw [setDimFoldList_find_self hnd hFindN, Option.some.injEq] at hF; subst bf
        by_cases hd : d' = d
        · subst hd; rw [List.getElem?_set_self (by omega), Option.some.injEq, Option.some.injEq] at hG; subst fi; exact hWidenNew
        · rw [List.getElem?_set_ne (Ne.symm hd)] at hG; exact hWid bN.sym bfN d' fi hFindN hG
      else by rw [setDimFoldList_find_ne hnd hv] at hF; exact hWid v bf d' fi hF hG,
    fun b hb => ?_⟩
  by_cases hbEq : b.sym = bN.sym
  · obtain rfl : b = bN := Option.some.inj (((findBuffer?_eq_some_iff ha.resolved_valid.buf_syms_nodup).mpr ⟨hb, hbEq⟩).symm.trans ((findBuffer?_eq_some_iff ha.resolved_valid.buf_syms_nodup).mpr ⟨hbN, rfl⟩))
    exact ⟨_, setDimFoldList_find_self hnd hFindN d newFi, hSymN, by simp [hLenN],
      fun | .inl h => absurd h hNotIn | .inr (.inl h) => absurd h hNotOut | .inr (.inr h) => by cases hC : b.constant <;> simp [hC] at hNotConst h,
      hNoProdN, fun d' fi' hGet' => if hdeq : d' = d then by subst hdeq; rw [List.getElem?_set_self (by omega)] at hGet'; simp only [Option.some.injEq] at hGet'; subst fi'; exact ⟨hDF, hAncSi⟩
        else by rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'; exact hFoldsN d' fi' hGet', hSlideN⟩
  · obtain ⟨bf0, hF0, hRest⟩ := hBufs b hb; exact ⟨bf0, (setDimFoldList_find_ne hnd hbEq ..).trans hF0, hRest⟩

private theorem userStaticDimFold (ha : AnalyzedValid ap.spec ap) {nxt1 : Nat} (hNxtGe : ap.nextVarId ≤ nxt1)
    (hOmvRng : ∀ sfi ∈ sfs, ∀ mv, sfi.origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ mv.id < nxt1)
    {bN : BufferExpr} (hbN : bN ∈ ap.spec.buffers) {st : LoopRef} (hStLt : st < ap.spec.loops.size) (hStEq : st = ap.resolved.storeAt bN.sym)
    {rawBN : BoxExpr} (hRawBN : rawOf ap sfs st bN.sym = some rawBN) {d : Nat} {allocD : IntervalExpr} (hGetD : rawBN[d]? = some allocD)
    (hT : isTotalArithInterval allocD = true) (hAI : intervalAlwaysInt ap st (omvsOf ap sfs st) allocD = true)
    {ext k : Int} (hkPos : k > 0) (hExtLe : ext ≤ k) (hExtUB : constExtentUpperBound ⟨nxt1⟩ (.const 1) allocD = some ext) :
    DimFoldValidAt ap (rawOf ap sfs) (omvsOf ap sfs) bN d ⟨k, k, st⟩ := by
  have hOmvLt : ∀ p ∈ omvsOf ap sfs st, p.2.id < nxt1 := fun p hp => let ⟨s, hs, _, hmo, _⟩ := mem_omvsOf_iff.mp hp; (hOmvRng s hs p.2 hmo).2
  rcases allocD with ⟨_ | loE, _ | hiE⟩ <;> simp [isTotalArithInterval] at hT; simp only [intervalAlwaysInt, Bool.and_eq_true] at hAI
  have hEI : ∀ e, isTotalArithExpr e = true → exprAlwaysInt ap st (omvsOf ap sfs st) e = true →
      exprMentionsVar ⟨nxt1⟩ e = false ∧ ∀ env v, IntEnvWithOMV ap st (omvsOf ap sfs st) env → exprMentionsVar v e = true → ∃ val : Int, (env.set ⟨nxt1⟩ (.int 0)) v = some (.int val) := fun e heT heAI =>
    ⟨by cases hM : exprMentionsVar ⟨nxt1⟩ e with | false => rfl | true => have hlt := isAlwaysIntVar_lt_next ha hNxtGe hOmvLt (exprAlwaysInt_imp (isTotalArithExpr_noBufField heT) heAI hM); dsimp at hlt; omega,
     fun env v hInt hvm => by have hvAI := exprAlwaysInt_imp (isTotalArithExpr_noBufField heT) heAI hvm; rw [Env.set_ne env (.int 0) (fun heq => by have hlt := isAlwaysIntVar_lt_next ha hNxtGe hOmvLt hvAI; rw [heq] at hlt; dsimp at hlt; omega)]; exact isAlwaysIntVar_imp_intEnv ha hStLt hInt hvAI⟩
  have hLoI := hEI loE hT.1 hAI.1; have hHiI := hEI hiE hT.2 hAI.2
  exact ⟨hkPos, hStLt, hStEq ▸ .refl _, fun prod hP => hStEq ▸ resolved_storeAt_encloses_computeAt ha.resolved_valid hbN hP, fun hne => absurd hStEq hne,
    fun rawB hRaw fnEnv env eRaw hInt _ hEv lo hi hGetE => by
      rw [hRawBN, Option.some.injEq] at hRaw; subst rawB; obtain ⟨oi, hGetE2, hEvD⟩ := (evalPureBox_getElem?_ok hEv).2 d _ hGetD; rw [hGetE, Option.some.injEq] at hGetE2; subst oi
      have hSound := (constExtentUpperBound_sound hExtUB).2 fnEnv (env.set ⟨nxt1⟩ (.int 0)) 0 1 lo hi (by simp [isTotalArithInterval, hT.1, hT.2]) (by simp [Env.set]) (evalPureInt_const ..)
        (fun e he v hvm => by simp only [Option.some.injEq] at he; subst e; exact hLoI.2 env v hInt hvm) (fun e he v hvm => by simp only [Option.some.injEq] at he; subst e; exact hHiI.2 env v hInt hvm)
        (by rw [evalPureInterval_set_nonmention (by simp [intervalMentionsVar, hLoI.1, hHiI.1])]; exact hEvD)
      dsimp only; omega⟩
end UserFoldHelpers

/-- Certify `applyUserFoldFactors`: preserves `slideInfo?` and validates widened or static user folds. -/
theorem applyUserFoldFactors_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {sfs : List ScopeFoldInfo} {bfs1 bfs2 : List BufferFoldInfo} {nxt1 : Nat}
    (hNxtGe : ap.nextVarId ≤ nxt1)
    (hSfsLen : sfs.length = spec.loops.size - 1)
    (_hSfsRefs : ∀ k < sfs.length, ∃ sfi, sfs[k]? = some sfi ∧ sfi.ref = k + 1)
    (hOmvRng : ∀ sfi ∈ sfs, ∀ mv, sfi.origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ mv.id < nxt1)
    (hPrev1 : PrevBufFoldsInv ap (spec.loops.size - 1)
      (fun k => sfs.find? (fun s => s.ref == k))
      (fun k v => if k == 0 then getBoxAssoc ap.rootBounds v else (sfs.find? (fun s => s.ref == k)).bind (fun s => getBoxAssoc s.rawBounds v))
      (omvsOf ap sfs) bfs1)
    (hRawComp : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
      ∃ rawB, (if r == 0 then getBoxAssoc ap.rootBounds b.sym else (sfs.find? (fun s => s.ref == r)).bind (fun s => getBoxAssoc s.rawBounds b.sym)) = some rawB ∧
        rawB.length = b.dims.length)
    (hRun : applyUserFoldFactors ap sfs bfs1 ⟨nxt1⟩ = .ok bfs2) :
    let sfiAt (k : LoopRef) : Option ScopeFoldInfo := sfs.find? (fun s => s.ref == k)
    let rawAt (k : LoopRef) (v : Var) : Option BoxExpr :=
      if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.rawBounds v)
    bfs2.map (·.sym) = spec.buffers.map (·.sym) ∧
    (∀ v, (findBufFoldList? bfs2 v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) ∧
    (∀ (v : Var) (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo), findBufFoldList? bfs2 v = some bf → bf.foldFactors[d]? = some (some fi) →
      (∃ bf1 fi1, findBufFoldList? bfs1 v = some bf1 ∧ bf1.foldFactors[d]? = some (some fi1) ∧
        fi1.loopRef = fi.loopRef ∧ fi1.factor ≤ fi.factor) ∨ fi.loopRef = ap.resolved.storeAt v) ∧
    ∀ b ∈ spec.buffers, ∃ bf, findBufFoldList? bfs2 b.sym = some bf ∧
      bf.sym = b.sym ∧
      bf.foldFactors.length = b.dims.length ∧
      ((b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) →
        (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧ bf.slideInfo? = none) ∧
      ((spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
        DimFoldValidAt ap rawAt (omvsOf ap sfs) b d fi ∧
        ∀ si, bf.slideInfo? = some si → spec.loops.Ancestor fi.loopRef si.loopRef) ∧
      (∀ si, bf.slideInfo? = some si →
        1 ≤ si.loopRef ∧ si.loopRef < spec.loops.size ∧
        SlideValidAt ap sfiAt (omvsOf ap sfs) b si) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hInit : UserBufsInv ap sfs bfs1 bfs1 := ⟨hPrev1.1, fun _ => rfl, fun _ bf _ fi hF hG => Or.inl ⟨bf, fi, hF, hG, rfl, le_rfl⟩,
    fun b hb => let ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hPrev1.2 b hb
      ⟨bf, hF, hS, hL, hE, hNP, fun d fi h => let ⟨_, _, hD, hA⟩ := hFolds d fi h; ⟨hD, hA⟩, fun si h => let ⟨h1, h2, hSV⟩ := hSl si h; ⟨h1, by unfold LoopNest.size at *; dsimp [LoopRef] at *; omega, hSV⟩⟩⟩
  unfold applyUserFoldFactors at hRun
  refine foldlM_except_inv (P := fun _ => UserBufsInv ap sfs bfs1) ap.nodes bfs1 bfs2 hInit ?_ hRun
  intro doneN n remN bfsA bfsB hSplitN hPA hStepN
  have hnMem : n ∈ ap.nodes := by rw [hSplitN]; simp
  by_cases hExt : (n.isInput || n.isOutput || n.isConstant) = true
  · simp only [hExt, ↓reduceIte, Except.ok.injEq] at hStepN; exact hStepN ▸ hPA
  · simp only [hExt, Bool.false_eq_true, ↓reduceIte] at hStepN
    have hStoreLt : n.storeAt < ap.spec.loops.size := by by_cases h : n.storeAt ≥ ap.spec.loops.size <;> [simp [h] at hStepN; (dsimp [LoopRef] at *; omega)]
    simp only [show ¬ n.storeAt ≥ ap.spec.loops.size by dsimp [LoopRef] at *; omega, ↓reduceIte] at hStepN
    obtain ⟨bN, hbNMem, hbNSym⟩ := List.mem_map.mp (ha.nodes_map ▸ List.mem_map.mpr ⟨n, hnMem, rfl⟩)
    obtain ⟨n', hn'Find, hnv⟩ := ha.nodes_complete bN hbNMem
    have hnEq : n' = n := Option.some.inj (hn'Find.symm.trans (by unfold AnalyzedPipeline.findNode?; exact (list_find?_eq_some_of_nodup_key (key := fun x : BufferNode => x.sym) (ha.nodes_map ▸ hv.buf_syms_nodup)).mpr ⟨hnMem, hbNSym.symm⟩))
    subst n'
    have ⟨hNotIn, hNotOut, hNotConst⟩ : bN.sym ∉ ap.spec.inputs ∧ bN.sym ∉ ap.spec.outputs ∧ bN.constant.isNone = true := by
      have hEF : n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false := by cases h1 : n.isInput <;> cases h2 : n.isOutput <;> cases h3 : n.isConstant <;> simp [h1, h2, h3] at hExt ⊢
      exact ⟨by simpa [hEF.1] using hnv.isInput_eq.symm, by simpa [hEF.2.1] using hnv.isOutput_eq.symm, by cases hC : bN.constant with | none => rfl | some _ => simpa [hC, hEF.2.2] using hnv.isConstant_eq⟩
    obtain ⟨rawBN, hRawBN, _⟩ := hRawComp n.storeAt hStoreLt bN hbNMem
    have hAllocEqRaw : (if n.storeAt == 0 then (getBoxAssoc ap.rootBounds n.sym).getD n.allocBounds
        else ((sfs.find? (fun s => s.ref == n.storeAt)).bind (fun s => getBoxAssoc s.rawBounds n.sym)).getD n.allocBounds) = rawBN := by
      rw [← hbNSym]; by_cases h0 : n.storeAt = 0 <;> [simp only [h0, beq_self_eq_true, ↓reduceIte] at hRawBN ⊢; simp only [beq_false_of_ne h0, Bool.false_eq_true, ↓reduceIte] at hRawBN ⊢] <;> simp [hRawBN]
    refine foldlM_except_inv (P := fun _ => UserBufsInv ap sfs bfs1) (n.expr.dims.zipIdx) bfsA bfsB hPA ?_ hStepN
    intro doneD ⟨de, d⟩ remD bfs1' bfs2' hSplitD hP1 hStD
    have hdLt : d < bN.dims.length := by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (show (de, d) ∈ n.expr.dims.zipIdx by rw [hSplitD]; simp); simp at hk hgk; rw [← hgk.2, ← hnv.expr_eq]; exact hk
    dsimp only at hStD; cases hUF : userConstFoldFactor? n.sym d de with
    | none => simp only [hUF, Except.ok.injEq] at hStD; exact hStD ▸ hP1
    | some k =>
      have hkPos : k > 0 := by unfold userConstFoldFactor? at hUF; split at hUF <;> [simp at hUF; (split at hUF <;> [(split at hUF <;> [(simp only [Option.some.injEq] at hUF; subst k; assumption); simp at hUF]); simp at hUF])]
      obtain ⟨bfN, hFindN, _, _, _, _, hFoldsN, hSlideN⟩ := hP1.2.2.2 bN hbNMem
      simp only [hUF, hbNSym ▸ hFindN, Option.bind_some] at hStD
      cases hCurFi : (bfN.foldFactors[d]?).bind id with
      | some fi =>
        simp only [hCurFi] at hStD; by_cases hLe : fi.factor ≤ k
        · simp only [hLe, ↓reduceIte, Except.ok.injEq] at hStD; subst bfs2'
          have hGetFi : bfN.foldFactors[d]? = some (some fi) := by cases h0 : bfN.foldFactors[d]? with | none => simp [h0] at hCurFi | some x => cases x with | none => simp [h0] at hCurFi | some fi' => simp only [h0, Option.bind_some, id_eq, Option.some.injEq] at hCurFi; exact hCurFi ▸ rfl
          obtain ⟨⟨_, q2, q3, q4, q5, q6⟩, hAncSi⟩ := hFoldsN d fi hGetFi; rw [← hbNSym]
          have hWidNew : (∃ bf1 fi1, findBufFoldList? bfs1 bN.sym = some bf1 ∧ bf1.foldFactors[d]? = some (some fi1) ∧
              fi1.loopRef = fi.loopRef ∧ fi1.factor ≤ k) ∨ fi.loopRef = ap.resolved.storeAt bN.sym :=
            (hP1.2.2.1 bN.sym bfN d fi hFindN hGetFi).imp (fun ⟨bf1, fi1, hF1, hG1, hR1, hFac1⟩ => ⟨bf1, fi1, hF1, hG1, hR1, le_trans hFac1 hLe⟩) id
          exact userBufsInv_setDimFold ha hP1 hbNMem hNotIn hNotOut hNotConst hFindN hdLt hWidNew ⟨hkPos, q2, q3, q4, q5, fun rB hR f e eR hI hS hE lo hi hG => le_trans (q6 rB hR f e eR hI hS hE lo hi hG) hLe⟩ hAncSi
        · simp [hLe] at hStD
      | none =>
        simp only [hCurFi, hAllocEqRaw] at hStD; cases hGetD : rawBN[d]? with | none => simp [hGetD] at hStD | some allocD =>
        simp only [hGetD] at hStD; by_cases hTAI : isTotalArithInterval allocD = true ∧ intervalAlwaysInt ap n.storeAt (omvsOf ap sfs n.storeAt) allocD = true
        · simp only [omvsOf] at hTAI; simp only [hTAI.1, hTAI.2, Bool.and_self, ↓reduceIte] at hStD
          cases hExtUB : constExtentUpperBound ⟨nxt1⟩ (.const 1) allocD with | none => simp [hExtUB] at hStD | some ext =>
          simp only [hExtUB] at hStD; by_cases hExtLe : ext ≤ k
          · simp only [hExtLe, ↓reduceIte, Except.ok.injEq] at hStD; subst bfs2'; rw [← hbNSym]
            exact userBufsInv_setDimFold ha hP1 hbNMem hNotIn hNotOut hNotConst hFindN hdLt (Or.inr hnv.storeAt_eq)
              (userStaticDimFold ha hNxtGe hOmvRng hbNMem hStoreLt hnv.storeAt_eq hRawBN hGetD hTAI.1 hTAI.2 hkPos hExtLe hExtUB)
              (fun si hSi => let ⟨h1, _, hSV⟩ := hSlideN si hSi; hnv.storeAt_eq ▸ LoopNest.Ancestor.trans hSV.2.2.1 (.step (Nat.ne_of_gt h1) (.refl _)))
          · simp [hExtLe] at hStD
        · simp only [omvsOf] at hTAI; simp [hTAI] at hStD

/-- Main Stage 3a soundness theorem: every `FoldedPipeline` produced by `slideAndFold` satisfies `FoldedValid`. -/
theorem slideAndFold_valid {spec : PipelineSpec} {ap : AnalyzedPipeline} {fp : FoldedPipeline}
    (ha : AnalyzedValid spec ap) (hRun : slideAndFold ap = .ok fp) :
    FoldedValid spec fp := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  unfold slideAndFold at hRun; peel_monad at hRun; obtain ⟨⟨sfs, bfs1, nxt1⟩, hAll, bfs3, hUser, rfl⟩ := hRun
  set scRes := scheduleConcurrency ap sfs bfs1 nxt1
  set scs := scRes.1; set bfs2 := scRes.2.1; set nxt2 := scRes.2.2
  set initBufFolds : List BufferFoldInfo := ap.nodes.map fun n => ⟨n.sym, List.replicate n.expr.dims.length none, none⟩
  have hInitMap : initBufFolds.map (·.sym) = ap.spec.buffers.map (·.sym) := by simp only [initBufFolds, List.map_map]; exact ha.nodes_map
  have hInitBufs : PrevBufFoldsInv ap 0 (fun _ => none) (fun _ _ => none) (fun _ => []) initBufFolds := ⟨hInitMap, fun b hb => by
    obtain ⟨n, hnFind, hnv⟩ := ha.nodes_complete b hb; have hnSym : n.sym = b.sym := beq_iff_eq.mp (List.find?_some (p := fun x : BufferNode => x.sym == b.sym) hnFind)
    have hF : findBufFoldList? initBufFolds b.sym = some ⟨n.sym, List.replicate n.expr.dims.length none, none⟩ :=
      (list_find?_eq_some_of_nodup_key (key := fun bf : BufferFoldInfo => bf.sym) (hInitMap ▸ hv.buf_syms_nodup)).mpr ⟨List.mem_map.mpr ⟨n, List.mem_of_find?_eq_some hnFind, rfl⟩, hnSym⟩
    exact ⟨_, hF, hnSym, by simp [hnv.expr_eq], fun _ => ⟨fun _ _ h => by simp [List.getElem?_replicate] at h, rfl⟩, fun _ => rfl, fun _ _ h => by simp [List.getElem?_replicate] at h, fun _ h => by simp at h⟩⟩
  have hInv := slideAndFoldAllLoops_inv ha le_rfl hInitBufs hAll
  have hNotSlidAll : ∀ r, 1 ≤ r → r < ap.spec.loops.size → ∀ sfi, sfs.find? (fun s => s.ref == r) = some sfi →
      ∀ b ∈ ap.spec.buffers, ∀ rawB curB,
        getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
        ∀ bf, findBufFoldList? bfs1 b.sym = some bf →
        (∀ si, bf.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawB := fun r hr1 hrLt sfi hSfi b hb rB cB hR hC bf hF hNo => by
    obtain ⟨sa, _, hSa, _, _⟩ := ha.scopes_complete r hr1 hrLt
    have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
    obtain ⟨pR, pC, hpR, hpC, _⟩ := hInv.bounds (ap.spec.loops.parentOf r) (by dsimp [LoopRef] at *; omega) b hb
    have hRel := hInv.boundsRel r hr1 (by omega) sa sfi hSa hSfi b hb pR pC rB cB hpR hpC
      (by simp [rawOf, sfiOf, beq_false_of_ne (Nat.ne_of_gt hr1), hSfi, hR])
      (by simp [curOf, sfiOf, beq_false_of_ne (Nat.ne_of_gt hr1), hSfi, hC])
    exact hRel.not_slid_eq fun si hSl => by
      dsimp only [FoldedPipeline.slideInfoOf, FoldedPipeline.findBufFold?, fpOf] at hSl
      unfold findBufFoldList? at hF; rw [hF, Option.bind_some] at hSl; exact hNo si hSl
  obtain ⟨hNxt2Ge, hScsLen, hScsRefs, hSemNd, hSemRng, hPrev2, hSl2Eq1, hScsComp⟩ :=
    scheduleConcurrency_props ha hInv.len hInv.refs hInv.omv_nodup hInv.omv_rng hNotSlidAll hInv.prevBufs rfl
  obtain ⟨hMap3, hSl3Eq2, hWid3, hBufs3⟩ := applyUserFoldFactors_props ha (le_trans hInv.nxt_ge hNxt2Ge) hInv.len hInv.refs
    (fun s hs mv hmv => ⟨(hInv.omv_rng s hs mv hmv).1, Nat.lt_of_lt_of_le (hInv.omv_rng s hs mv hmv).2 hNxt2Ge⟩) hPrev2
    (fun r _ b hb => let ⟨rB, _, hR, _, hRL, _⟩ := hInv.bounds r (by omega) b hb; ⟨rB, hR, hRL⟩) hUser
  let fp' : FoldedPipeline := { base := ap, scopeFolds := sfs, scopeConcs := scs, bufFolds := bfs3, nextVarId := nxt2 }
  have hEnvConv : ∀ r env, FoldIntEnv fp' r env → IntEnvWithOMV ap r (omvsOf ap sfs r) env := fun _ _ => foldIntEnv_imp_withOMV hInv.refs
  have hSl3Eq1 : ∀ v, (findBufFoldList? bfs3 v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?) :=
    fun v => (hSl3Eq2 v).trans (hSl2Eq1 v)
  have hDimAt_iff : ∀ v d fi, fp'.dimFoldAt v d = some fi ↔ ∃ bf, findBufFoldList? bfs3 v = some bf ∧ bf.foldFactors[d]? = some (some fi) := fun v d fi => by
    unfold FoldedPipeline.dimFoldAt FoldedPipeline.findBufFold? findBufFoldList?; dsimp only [fp']
    constructor
    · intro h; cases hF : bfs3.find? (fun bf => bf.sym == v) with | none => simp [hF] at h | some bf =>
      rw [hF, Option.bind_some] at h; cases hG : bf.foldFactors[d]? with | none => simp [hG] at h | some opt =>
      cases opt with | none => simp [hG] at h | some fi' => simp only [hG, Option.bind_some, id_eq, Option.some.injEq] at h; subst h; exact ⟨bf, rfl, hG⟩
    · rintro ⟨bf, hF, hG⟩; simp [hF, hG]
  change FoldedValid ap.spec fp'
  exact {
    base_valid := ha, nextVarId_ge := le_trans hInv.nxt_ge hNxt2Ge, scopeFolds_len := hInv.len, scopeFolds_refs := hInv.refs, origMinVars_nodup := hInv.omv_nodup
    origMinVars_range := fun s hs mv hmv => ⟨(hInv.omv_rng s hs mv hmv).1, Nat.lt_of_lt_of_le (hInv.omv_rng s hs mv hmv).2 hNxt2Ge⟩
    scopeFolds_complete := fun r hr1 hrLt => let ⟨sfi, sa, h1, h2, ⟨a, b, c, d, e, f, g, h⟩⟩ := hInv.scopeFolds r hr1 (by omega); ⟨sfi, sa, h1, h2, ⟨a, b, c, d, e, f, g, h⟩⟩
    scopeConcs_len := hScsLen, scopeConcs_refs := hScsRefs
    scopeConcs_complete := fun r hr1 hrLt => by
      obtain ⟨sa, sfi, sci, hSa, hSfi, hSci, hScV2⟩ := hScsComp r hr1 hrLt
      have hScV3 := hScV2.of_widen ha hr1 hrLt hSl3Eq2 hWid3
      have hNe0 : (r == 0) = false := beq_false_of_ne (Nat.ne_of_gt hr1)
      refine ⟨sa, sfi, sci, hSa, hSfi, hSci, ⟨hScV3.ref_eq, hScV3.effectiveMaxWorkers_safe, hScV3.effectiveMaxWorkers_eval, hScV3.mode_trichotomy,
        fun hNS buf dim hCrop d fi hDF => let ⟨bf, hF, hG⟩ := (hDimAt_iff buf d fi).mp hDF; hScV3.crops_noFold hNS buf dim hCrop bf d fi hF hG,
        fun hNS n hn d fi hDF => let ⟨bf, hF, hG⟩ := (hDimAt_iff n.sym d fi).mp hDF; hScV3.cropNodes_noDescFold hNS n hn bf d fi hF hG,
        fun hNS n hn => (hScV3.cropNodes_disjoint hNS n hn).imp (fun ⟨hS, bf, si, hF, hSl, hR⟩ => ⟨hS, si, by simp [FoldedPipeline.slideInfoOf, FoldedPipeline.findBufFold?, fp', show bfs3.find? (fun bf => bf.sym == n.sym) = some bf from hF, hSl], hR⟩)
          (fun ⟨rawB, d, rawD, hRaw, hD, hDisj⟩ => ⟨rawB, d, rawD, by simp [FoldedPipeline.rawBoundsAt, FoldedPipeline.findScopeFold?, fp', hNe0, hSfi, hRaw], hD,
            fun fnEnv parEnv stepVal lbLo lbHi hPar => hDisj fnEnv parEnv stepVal lbLo lbHi (hEnvConv _ _ hPar)⟩),
        fun hS n hn d fi hDF hRef rawB curB hRaw hCur fnEnv parEnv stepVal lbLo lbHi hPar =>
          let ⟨bf, hF, hG⟩ := (hDimAt_iff n.sym d fi).mp hDF
          hScV3.folded_ring_sep hS n hn bf d fi hF hG hRef rawB curB
            (by simpa [FoldedPipeline.rawBoundsAt, FoldedPipeline.findScopeFold?, fp', hNe0, hSfi] using hRaw)
            (by simpa [FoldedPipeline.curBoundsAt, FoldedPipeline.findScopeFold?, fp', hNe0, hSfi] using hCur)
            fnEnv parEnv stepVal lbLo lbHi (hEnvConv _ _ hPar)⟩⟩
    semVars_nodup := hSemNd
    semVars_range := fun sc hsc v hvM => ⟨le_trans hInv.nxt_ge (hSemRng sc hsc v hvM).1, (hSemRng sc hsc v hvM).2⟩
    semVars_disjoint_origMinVars := fun sc hsc v hvM sfi hsfi mv hmv => Nat.lt_of_lt_of_le (hInv.omv_rng sfi hsfi mv hmv).2 (hSemRng sc hsc v hvM).1
    bounds_complete := fun r _ => hInv.bounds r (by omega)
    bounds_rel_parent := fun r hr1 _ sa sfi hSa hSfi b hb pR pC rB cB hpR hpC hrB hcB =>
      let hR := hInv.boundsRel r hr1 (by omega) sa sfi hSa hSfi b hb pR pC rB cB hpR hpC hrB hcB
      ⟨hR.raw_covers_parent, hR.cur_covers_raw, hR.cur_covers_parent, hR.tiled_eq, hR.untiled_outside_eq, hR.untiled_unconsumed, hR.untiled_consumer_input, hR.untiled_consumer_pad,
       fun hNoSl => hR.not_slid_eq fun si hSl => hNoSl si ((hSl3Eq1 b.sym).trans hSl), fun hni si hSl => hR.slid_strict_desc_iff hni si ((hSl3Eq1 b.sym).symm.trans hSl)⟩
    bufFolds_map := hMap3
    bufFolds_valid := fun b hb => let ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hBufs3 b hb
      ⟨bf, hF, ⟨hS, hL, fun h => (hE h).1, fun h => (hE h).2, hNP,
        fun d fi hFi => let ⟨⟨q1, q2, q3, q4, q5, q6⟩, hAncSi⟩ := hFolds d fi hFi
          ⟨q1, q2, q3, q4, fun h => (q5 h).1, fun h => (q5 h).2.1, fun h => (q5 h).2.2.1, fun h => (q5 h).2.2.2, hAncSi, fun rB hR f e eR hI => q6 rB hR f e eR (hEnvConv _ _ hI)⟩,
        fun si hSi => let ⟨_, _, ⟨q1, q2, q3, q4, q5, q6, q7⟩⟩ := hSl si hSi; let hNe0 : (si.loopRef == 0) = false := beq_false_of_ne (Nat.ne_of_gt q1)
          let hQ7 := fun {sa sfi rB cB} (hSa : ap.findScope? si.loopRef = some sa) (hSfi : fp'.findScopeFold? si.loopRef = some sfi) (hR : fp'.rawBoundsAt si.loopRef b.sym = some rB) (hC : fp'.curBoundsAt si.loopRef b.sym = some cB) =>
            q7 sa sfi rB cB hSa hSfi (by simpa [fp', FoldedPipeline.rawBoundsAt, FoldedPipeline.findScopeFold?, sfiOf, hNe0, show sfiOf sfs si.loopRef = some sfi from hSfi] using hR)
              (by simpa [fp', FoldedPipeline.curBoundsAt, FoldedPipeline.findScopeFold?, sfiOf, hNe0, show sfiOf sfs si.loopRef = some sfi from hSfi] using hC)
          ⟨q1, q2, q3, fun p hp => (q4 p hp).1, fun p hp => (q4 p hp).2, q5, q6, fun sa sfi rB cB hSa hSfi hR hC => (hQ7 hSa hSfi hR hC).1,
           fun sa sfi rB cB hSa hSfi hR hC => let ⟨_, rD, cD, g1, g2, hM⟩ := hQ7 hSa hSfi hR hC; let hM' := fun f e s a b p h1 h2 h3 => hM f e s a b (hEnvConv _ _ p) h1 h2 h3
             ⟨rD, cD, g1, g2, ⟨fun f e s a b p h1 h2 h3 => (hM' f e s a b p h1 h2 h3).1, fun f e s a b p h1 h2 h3 => (hM' f e s a b p h1 h2 h3).2.1,
               fun f e s a b p h1 h2 h3 => (hM' f e s a b p h1 h2 h3).2.2.1, fun f e s a b p h1 h2 h3 => (hM' f e s a b p h1 h2 h3).2.2.2⟩⟩⟩⟩⟩
  }

end Slinky.Builder
