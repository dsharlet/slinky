/-
Stage 3a concurrency scheduling certification (`scheduleConcurrency_props`) and
monotone fold-factor widening (`ScopeConcValidAt.of_widen`).
-/

module

public import Slinky.Builder.SlideFold.LoopProofs

@[expose] public section

namespace Slinky.Builder

/-! ### Concurrency Scheduling Invariants (`ScopeConcValidAt`) -/

/-- Helper computing the iteration environment at `lv = x` given parent env `parEnv` and loop min `lbLo`. -/
abbrev concEnvAt (sa : ScopeAnalysis) (sfi : ScopeFoldInfo) (parEnv : Env) (lbLo x : Int) : Env :=
  match sfi.origMinVar? with
  | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
  | none => parEnv.set sa.loopVar (.int x)

/-- Per-loop concurrency invariant parameterized over `(sfs, bfs)` (prior to `applyUserFoldFactors`). -/
structure ScopeConcValidAt (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo)
    (bfs : List BufferFoldInfo) (r : LoopRef) (sa : ScopeAnalysis)
    (sfi : ScopeFoldInfo) (sci : ScopeConcInfo) : Prop where
  ref_eq : sci.ref = r
  effectiveMaxWorkers_safe : ExprSafe (OkVarAtScope ap.spec ap.resolved ap.sanitizer 0) sci.effectiveMaxWorkers
  effectiveMaxWorkers_eval : ∀ fnEnv env mw,
    evalPureInt fnEnv env sa.maxWorkers = .ok mw →
    ∃ mw', evalPureInt fnEnv env sci.effectiveMaxWorkers = .ok mw'
  mode_trichotomy :
    (sci.dataParallel = false ∧ sci.syncStages = 0 ∧ sci.effectiveMaxWorkers = .const 1 ∧
      sci.semSym? = none ∧ sci.semInitVar? = none) ∨
    (sci.dataParallel = true ∧ sci.syncStages = 0 ∧ sci.effectiveMaxWorkers = sa.maxWorkers ∧
      sci.semSym? = none ∧ sci.semInitVar? = none ∧ sfi.dataParallel = true) ∨
    (sci.dataParallel = false ∧ 2 ≤ sci.syncStages ∧
      sci.syncStages ≤ (ap.resolved.scopeItems r).length ∧
      sci.effectiveMaxWorkers = .const sci.syncStages ∧
      ∃ semSym initVar, sci.semSym? = some semSym ∧ sci.semInitVar? = some initVar ∧ semSym ≠ initVar)
  crops_noFold : isStaticSerial sci.effectiveMaxWorkers = false →
    ∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
      ∀ (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo),
        findBufFoldList? bfs buf = some bf → bf.foldFactors[d]? = some (some fi) →
        ¬ ap.spec.loops.Ancestor r fi.loopRef
  cropNodes_noDescFold : isStaticSerial sci.effectiveMaxWorkers = false →
    ∀ n ∈ loopCropNodes ap r, ∀ (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo),
      findBufFoldList? bfs n.sym = some bf → bf.foldFactors[d]? = some (some fi) →
      (sci.dataParallel = true → ¬ ap.spec.loops.Ancestor r fi.loopRef) ∧
      (sci.dataParallel = false → fi.loopRef = r ∨ ¬ ap.spec.loops.Ancestor r fi.loopRef)
  cropNodes_disjoint : isStaticSerial sci.effectiveMaxWorkers = false →
    ∀ n ∈ loopCropNodes ap r,
      (2 ≤ sci.syncStages ∧ ∃ bf si, findBufFoldList? bfs n.sym = some bf ∧ bf.slideInfo? = some si ∧ si.loopRef = r) ∨
      (∃ (rawB : BoxExpr) (d : Nat) (rawD : IntervalExpr),
        getBoxAssoc sfi.rawBounds n.sym = some rawB ∧ rawB[d]? = some rawD ∧
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ + stepVal ≤ x₂ →
            evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₁) rawD = .ok (some rLo₁, some rHi₁) →
            evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₂) rawD = .ok (some rLo₂, some rHi₂) →
            rHi₁ < rLo₂)
  folded_ring_sep : 2 ≤ sci.syncStages →
    ∀ n ∈ loopCropNodes ap r, ∀ (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo),
      findBufFoldList? bfs n.sym = some bf → bf.foldFactors[d]? = some (some fi) → fi.loopRef = r →
      ∀ rawB curB, getBoxAssoc sfi.rawBounds n.sym = some rawB → getBoxAssoc sfi.curBounds n.sym = some curB →
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
            k₁ < k₂ → k₂ - k₁ < sci.syncStages →
            evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawB = .ok eRaw₁ →
            evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
            eRaw₁[d]? = some (some rLo₁, some rHi₁) →
            eCur₂[d]? = some (some cLo₂, some cHi₂) →
            ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
              x < y ∧ y - x < fi.factor ∧ slinkyMod x fi.factor ≠ slinkyMod y fi.factor

/-! ### Shared Helper Lemmas -/

theorem mem_omvsOf_iff {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo} {k : LoopRef} {p : LoopRef × Var} :
    p ∈ omvsOf ap sfs k ↔
      ∃ s ∈ sfs, ap.spec.loops.isAncestor s.ref k = true ∧ s.origMinVar? = some p.2 ∧ p.1 = s.ref := by
  simp only [omvsOf, List.mem_filterMap]
  refine ⟨fun ⟨s, hs, h⟩ => ?_, fun ⟨s, hs, hA, ho, h1⟩ => ⟨s, hs, by rcases p with ⟨a, mv⟩; simp_all⟩⟩
  split at h <;> simp_all; rcases h with ⟨mv, hmo, rfl⟩; exact ⟨s, hs, ‹_›, hmo, rfl⟩

/-- Every buffer in `loopCropNodes ap r` is stored strictly outside `r` (`storeAt < r`). -/
theorem loopCropNodes_storeAt_lt {ap : AnalyzedPipeline} (ha : AnalyzedValid ap.spec ap)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size) {n : BufferNode}
    (hn : n ∈ loopCropNodes ap r) :
    ap.resolved.storeAt n.sym < r := by
  have hv := ha.resolved_valid; have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
  have hF := (List.mem_filter.mp hn).2; simp only [Bool.and_eq_true] at hF
  have hnMem := (List.mem_filter.mp hn).1
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp (ha.nodes_map ▸ List.mem_map.mpr ⟨n, hnMem, rfl⟩)
  obtain ⟨n', hn'F, hnv⟩ := ha.nodes_complete b hbMem
  have hnEq : n' = n := Option.some.inj (hn'F.symm.trans (by
    unfold AnalyzedPipeline.findNode?
    exact (list_find?_eq_some_of_nodup_key (key := fun x : BufferNode => x.sym) (ha.nodes_map ▸ hv.buf_syms_nodup)).mpr ⟨hnMem, hbSym.symm⟩))
  subst n'
  have hAnc := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (Nat.lt_trans hParLt hrLt)).mp hF.1.2
  have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hrLt) hAnc
  rw [hnv.storeAt_eq, hbSym] at hLe
  exact Nat.lt_of_le_of_lt hLe hParLt

/-- Monotone widening of `ScopeConcValidAt` when `bfs₂` keeps `slideInfo?` and only widens existing
    fold factors or adds static user folds at `storeAt`. -/
theorem ScopeConcValidAt.of_widen {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    {bfs₁ bfs₂ : List BufferFoldInfo} {r : LoopRef} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {sci : ScopeConcInfo}
    (ha : AnalyzedValid ap.spec ap) (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    (hSlideEq : ∀ v, (findBufFoldList? bfs₂ v).bind (·.slideInfo?) = (findBufFoldList? bfs₁ v).bind (·.slideInfo?))
    (hFoldWiden : ∀ (v : Var) (bf₂ : BufferFoldInfo) (d : Nat) (fi₂ : DimFoldInfo),
      findBufFoldList? bfs₂ v = some bf₂ → bf₂.foldFactors[d]? = some (some fi₂) →
      (∃ bf₁ fi₁, findBufFoldList? bfs₁ v = some bf₁ ∧ bf₁.foldFactors[d]? = some (some fi₁) ∧
        fi₁.loopRef = fi₂.loopRef ∧ fi₁.factor ≤ fi₂.factor) ∨
      fi₂.loopRef = ap.resolved.storeAt v)
    (hV : ScopeConcValidAt ap sfs bfs₁ r sa sfi sci) :
    ScopeConcValidAt ap sfs bfs₂ r sa sfi sci := by
  have hv := ha.resolved_valid
  have hNotAncOfLt : ∀ {a : LoopRef}, a < r → ¬ ap.spec.loops.Ancestor r a := fun hlt hAnc =>
    Nat.not_le.mpr hlt (LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hlt hrLt) hAnc)
  refine { hV with crops_noFold := ?_, cropNodes_noDescFold := ?_, cropNodes_disjoint := ?_, folded_ring_sep := ?_ }
  · intro hNS buf dim hCrop bf₂ d fi₂ hF₂ hGet₂
    rcases hFoldWiden buf bf₂ d fi₂ hF₂ hGet₂ with ⟨bf₁, fi₁, hF₁, hGet₁, hRefEq, _⟩ | hSt
    · exact hRefEq ▸ hV.crops_noFold hNS buf dim hCrop bf₁ d fi₁ hF₁ hGet₁
    · obtain ⟨_, _, _, _, _, _, hStAnc, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 buf dim hCrop
      have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
      exact hNotAncOfLt (hSt ▸ Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hrLt) hStAnc) hParLt)
  · intro hNS n hn bf₂ d fi₂ hF₂ hGet₂
    rcases hFoldWiden n.sym bf₂ d fi₂ hF₂ hGet₂ with ⟨bf₁, fi₁, hF₁, hGet₁, hRefEq, _⟩ | hSt
    · exact hRefEq ▸ hV.cropNodes_noDescFold hNS n hn bf₁ d fi₁ hF₁ hGet₁
    · have hLt := loopCropNodes_storeAt_lt ha hr1 hrLt hn
      exact ⟨fun _ => hNotAncOfLt (hSt ▸ hLt), fun _ => Or.inr (hNotAncOfLt (hSt ▸ hLt))⟩
  · intro hNS n hn
    rcases hV.cropNodes_disjoint hNS n hn with ⟨hS, bf₁, si, hF₁, hSl₁, hRef⟩ | hDisj
    · have hSl₂ : (findBufFoldList? bfs₂ n.sym).bind (·.slideInfo?) = some si := by
        rw [hSlideEq n.sym, hF₁, Option.bind_some]; exact hSl₁
      obtain ⟨bf₂, hF₂, hSl₂'⟩ := option_bind_eq_some.mp hSl₂
      exact Or.inl ⟨hS, bf₂, si, hF₂, hSl₂', hRef⟩
    · exact Or.inr hDisj
  · intro hS n hn bf₂ d fi₂ hF₂ hGet₂ hRef₂ rawB curB hRaw hCur fnEnv parEnv stepVal lbLo lbHi hParEnv hStep hStepPos hLB
      k₁ k₂ eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂ hkLt hkDiff hEv₁ hEv₂ hG₁ hG₂ x y hx1 hx2 hy1 hy2
    rcases hFoldWiden n.sym bf₂ d fi₂ hF₂ hGet₂ with ⟨bf₁, fi₁, hF₁, hGet₁, hRefEq, hFacLe⟩ | hSt
    · obtain ⟨hxy, hDist, _⟩ := hV.folded_ring_sep hS n hn bf₁ d fi₁ hF₁ hGet₁ (hRefEq.trans hRef₂) rawB curB hRaw hCur
        fnEnv parEnv stepVal lbLo lbHi hParEnv hStep hStepPos hLB k₁ k₂ eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂ hkLt hkDiff hEv₁ hEv₂ hG₁ hG₂ x y hx1 hx2 hy1 hy2
      refine ⟨hxy, by omega, fun hMod => ?_⟩
      have := eq_of_slinkyMod_eq_of_dist_lt (by omega : 0 < fi₂.factor) (by omega : x - y < fi₂.factor) (by omega : y - x < fi₂.factor) hMod
      omega
    · exact absurd (hRef₂.symm.trans hSt) (Nat.ne_of_gt (loopCropNodes_storeAt_lt ha hr1 hrLt hn))

/-! ### `envAt`, Monotone-Disjoint, Advance & Fold-Scaling Helpers -/

section ConcLoopHelpers

private abbrev sfiAtList (sfs : List ScopeFoldInfo) (k : LoopRef) : Option ScopeFoldInfo :=
  sfs.find? (fun s => s.ref == k)

private abbrev rawAtList (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo) (k : LoopRef) (v : Var) : Option BoxExpr :=
  if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAtList sfs k).bind (fun s => getBoxAssoc s.rawBounds v)

private theorem concEnvAt_eq_set (sa : ScopeAnalysis) (sfi : ScopeFoldInfo) (parEnv : Env) (lbLo x : Int) :
    concEnvAt sa sfi parEnv lbLo x =
      (match sfi.origMinVar? with | some mv => parEnv.set mv (.int lbLo) | none => parEnv).set sa.loopVar (.int x) := by
  unfold concEnvAt; cases sfi.origMinVar? <;> rfl

private theorem omvsOf_at_r_sub {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (hwf : ap.spec.loops.TreeWellFormed)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi) :
    ∀ p, p ∈ omvsOf ap sfs r →
      p ∈ (match sfi.origMinVar? with
           | some mv => (r, mv) :: omvsOf ap sfs (ap.spec.loops.parentOf r)
           | none => omvsOf ap sfs (ap.spec.loops.parentOf r)) := by
  have hRefAt : ∀ k (hk : k < sfs.length), sfs[k].ref = k + 1 := fun k hk => by
    obtain ⟨s, hs, hr⟩ := hRefs k hk; rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hs; exact hs ▸ hr
  have hNd : (sfs.map (·.ref)).Nodup := List.nodup_iff_injective_getElem.mpr fun ⟨i, hi⟩ ⟨j, hj⟩ heq =>
    Fin.ext (by simp only [List.length_map] at hi hj; simp only [List.getElem_map] at heq; have := hRefAt i hi; have := hRefAt j hj; dsimp [LoopRef] at *; omega)
  have hParLt := LoopNest.parentOf_lt hwf (Nat.ne_of_gt hr1) hrLt
  intro p hp
  obtain ⟨s, hs, hAncB, hmo, h1⟩ := mem_omvsOf_iff.mp hp
  have hAnc := (LoopNest.isAncestor_iff_Ancestor hwf hrLt).mp hAncB
  by_cases heq : s.ref = r
  · have hsEq : s = sfi := Option.some.inj (((list_find?_eq_some_of_nodup_key (key := (·.ref)) hNd).mpr ⟨hs, heq⟩).symm.trans hSfi)
    subst hsEq; rw [hmo]; rcases p with ⟨a, mv⟩; dsimp only at h1; rw [h1, heq]; exact List.mem_cons_self
  · have hAncPar := (LoopNest.Ancestor_parentOf_of_ne heq hAnc).2
    have hInPar : p ∈ omvsOf ap sfs (ap.spec.loops.parentOf r) :=
      mem_omvsOf_iff.mpr ⟨s, hs, (LoopNest.isAncestor_iff_Ancestor hwf (Nat.lt_trans hParLt hrLt)).mpr hAncPar, hmo, h1⟩
    cases sfi.origMinVar? <;> [exact hInPar; exact List.mem_cons_of_mem _ hInPar]

private theorem nodup_filterMap_origMinVar_ne {mv : Var} :
    ∀ (l : List ScopeFoldInfo) (i j : Nat) (hi : i < l.length) (hj : j < l.length),
      i ≠ j → l[i].origMinVar? = some mv → l[j].origMinVar? = some mv →
      ¬ (l.filterMap (·.origMinVar?)).Nodup
  | [], _, _, hi, _, _, _, _, _ => by simp at hi
  | a :: rest, 0, 0, _, _, hne, _, _, _ => hne rfl
  | a :: rest, 0, j' + 1, _, hj, _, hmi, hmj, hnd => by
    have hj' : j' < rest.length := Nat.lt_of_succ_lt_succ hj
    simp only [List.getElem_cons_zero] at hmi; simp only [List.getElem_cons_succ] at hmj
    simp only [List.filterMap_cons, hmi, List.nodup_cons] at hnd
    exact hnd.1 (List.mem_filterMap.mpr ⟨rest[j'], List.getElem_mem hj', hmj⟩)
  | a :: rest, i' + 1, 0, hi, _, _, hmi, hmj, hnd => by
    have hi' : i' < rest.length := Nat.lt_of_succ_lt_succ hi
    simp only [List.getElem_cons_succ] at hmi; simp only [List.getElem_cons_zero] at hmj
    simp only [List.filterMap_cons, hmj, List.nodup_cons] at hnd
    exact hnd.1 (List.mem_filterMap.mpr ⟨rest[i'], List.getElem_mem hi', hmi⟩)
  | a :: rest, i' + 1, j' + 1, hi, hj, hne, hmi, hmj, hnd => by
    have hnd' : (rest.filterMap (·.origMinVar?)).Nodup := by
      simp only [List.filterMap_cons] at hnd
      cases hO : a.origMinVar? with
      | none => rw [hO] at hnd; exact hnd
      | some _ => rw [hO] at hnd; exact (List.nodup_cons.mp hnd).2
    exact nodup_filterMap_origMinVar_ne rest i' j' (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hj)
      (fun h => hne (congrArg Nat.succ h)) hmi hmj hnd'

private theorem envAt_intEnvWithOMV {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {parEnv : Env} (hPar : IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv)
    (lbLo x : Int) :
    IntEnvWithOMV ap r (omvsOf ap sfs r) (concEnvAt sa sfi parEnv lbLo x) := by
  rw [concEnvAt_eq_set]
  have hv := ha.resolved_valid; obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hSa
  have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
  have hAncFresh : ∀ p ∈ omvsOf ap sfs (ap.spec.loops.parentOf r), ap.nextVarId ≤ p.2.id := fun p hp =>
    let ⟨s, hs, _, hmo, _⟩ := mem_omvsOf_iff.mp hp; hOmvRng s hs p.2 hmo
  have hAncNeR : ∀ p ∈ omvsOf ap sfs (ap.spec.loops.parentOf r), p.1 ≠ r := fun p hp hEq => by
    obtain ⟨s, _, hAncB, _, h1⟩ := mem_omvsOf_iff.mp hp
    have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hrLt) ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf (Nat.lt_trans hParLt hrLt)).mp hAncB)
    rw [← h1, hEq] at hLe; dsimp [LoopRef] at *; omega
  have hSub := omvsOf_at_r_sub hv.tree_wf hRefs hr1 hrLt hSfi
  have hSubInt : ∀ {omvs' env}, (∀ p, p ∈ omvsOf ap sfs r → p ∈ omvs') → IntEnvWithOMV ap r omvs' env → IntEnvWithOMV ap r (omvsOf ap sfs r) env :=
    fun hs ⟨a, b, c, d⟩ => ⟨a, b, c, fun x mv hm => d x mv (hs _ hm)⟩
  rw [hsv.loopVar_eq]
  cases hO : sfi.origMinVar? with
  | none =>
    exact hSubInt (by simpa [hO] using hSub) (intEnvWithOMV_set_loopVar ha hr1 hrLt hPar hAncFresh hAncNeR x)
  | some mv =>
    have hMvFresh : ap.nextVarId ≤ mv.id := hOmvRng sfi (List.mem_of_find?_eq_some hSfi) mv hO
    have hMvNotPar : ∀ p ∈ omvsOf ap sfs (ap.spec.loops.parentOf r), p.2 ≠ mv := fun p hp hEq => by
      obtain ⟨s, hs, _, hmo, h1⟩ := mem_omvsOf_iff.mp hp
      have hSfiRef : sfi.ref = r := beq_iff_eq.mp (List.find?_some (p := fun z : ScopeFoldInfo => z.ref == r) hSfi)
      have hsNe : s ≠ sfi := fun he => (h1 ▸ hAncNeR p hp) (he ▸ hSfiRef)
      obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hs
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hSfi)
      exact nodup_filterMap_origMinVar_ne sfs i j hi hj (fun he => by subst he; exact hsNe (hgi.symm.trans hgj))
        (by rw [hgi, hmo, hEq]) (by rw [hgj, hO]) hOmvNd
    exact hSubInt (by simpa [hO] using hSub) (intEnvWithOMV_set_omv_loopVar ha hr1 hrLt hPar hAncFresh hAncNeR hMvFresh hMvNotPar lbLo x)

private theorem baseEnv_step_eval {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {fnEnv : PureExprEnv} {parEnv : Env} {stepVal : Int} (lbLo : Int)
    (hStep : evalPureInt fnEnv parEnv sa.step = .ok stepVal) :
    evalPureInt fnEnv (match sfi.origMinVar? with | some mv => parEnv.set mv (.int lbLo) | none => parEnv) sa.step = .ok stepVal ∧
    exprMentionsVar sa.loopVar sa.step = false := by
  have hv := ha.resolved_valid; obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hSa
  have hNm : exprMentionsVar sa.loopVar sa.step = false := by
    cases hm : exprMentionsVar sa.loopVar sa.step with
    | false => rfl
    | true =>
      have h0 := (hsv.step_safe.2.2 sa.loopVar hm).2.2
      have hLvFresh := resolved_loopVars_fresh hv hr1 hrLt
      rw [hsv.loopVar_eq] at h0
      rcases h0 with hLe | ⟨a, ha1, _, hAnc0, _⟩ | hGe
      · have := hv.baseVarId_eq; omega
      · have := LoopNest.Ancestor_le hv.tree_wf (Nat.succ_pos _) hAnc0; dsimp [LoopRef] at *; omega
      · omega
  refine ⟨?_, hNm⟩
  cases hO : sfi.origMinVar? with
  | none => exact hStep
  | some mv =>
    have hMvGe := hOmvRng sfi (List.mem_of_find?_eq_some hSfi) mv hO
    have hNmMv : exprMentionsVar mv sa.step = false := by
      cases hm : exprMentionsVar mv sa.step with
      | false => rfl
      | true => have := (hsv.step_safe.2.2 mv hm).1; have := ha.san_next_le; omega
    dsimp only; rw [evalPureInt_set_nonmention _ _ _ hNmMv]; exact hStep

/-- Soundness of `isMonoDisjointDim`: any two iterations `x₁ + stepVal ≤ x₂` yield `rHi₁ < rLo₂`. -/
private theorem monoDisjointDim_sound {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {rawD : IntervalExpr} (hMD : isMonoDisjointDim ap r (omvsOf ap sfs r) sa.loopVar sa.step rawD = true) :
    ∀ fnEnv parEnv stepVal lbLo lbHi,
      IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
      evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
      evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
      ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ + stepVal ≤ x₂ →
        evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₁) rawD = .ok (some rLo₁, some rHi₁) →
        evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₂) rawD = .ok (some rLo₂, some rHi₂) →
        rHi₁ < rLo₂ := by
  rcases rawD with ⟨_ | loE, _ | hiE⟩ <;> simp [isMonoDisjointDim, isTotalArithInterval] at hMD
  obtain ⟨⟨⟨⟨hT1, hT2⟩, hAI⟩, hDisj⟩, _, hMonoHi⟩ := hMD
  intro fnEnv parEnv stepVal lbLo _ hPar hStep hStepPos _ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂ hGap hEv1 hEv2
  rw [concEnvAt_eq_set] at hEv1 hEv2
  set baseEnv := match sfi.origMinVar? with | some mv => parEnv.set mv (.int lbLo) | none => parEnv
  obtain ⟨hBaseStep, hStepNm⟩ := baseEnv_step_eval ha hOmvRng hr1 hrLt hSa hSfi lbLo hStep
  have hIntAt := fun x => by have := envAt_intEnvWithOMV ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hPar lbLo x; rwa [concEnvAt_eq_set] at this
  have hBaseInt : ∀ e, isTotalArithExpr e = true → exprAlwaysInt ap r (omvsOf ap sfs r) e = true →
      ∀ v, exprMentionsVar v e = true → v ≠ sa.loopVar → ∃ val : Int, baseEnv v = some (.int val) := fun e heT heAI v hvm hne => by
    obtain ⟨val, hv⟩ := isAlwaysIntVar_imp_intEnv ha hrLt (hIntAt 0) (exprAlwaysInt_imp (isTotalArithExpr_noBufField heT) heAI hvm)
    rw [Env.set_ne baseEnv (.int 0) hne] at hv; exact ⟨val, hv⟩
  simp only [intervalAlwaysInt, Bool.and_eq_true] at hAI
  obtain ⟨pLo, pHi, hEvP⟩ := evalPureInterval_total_of_alwaysInt (fnEnv := fnEnv) (iv := ⟨some loE, some hiE⟩) ha hrLt
    (hIntAt (x₂ - stepVal)) (by simp [isTotalArithInterval, hT1, hT2]) (by simp [intervalAlwaysInt, hAI.1, hAI.2])
  have hMono := (evalPureInt_isMono (by omega : x₁ ≤ x₂ - stepVal) hiE hT2 (hBaseInt hiE hT2 hAI.2)
    rHi₁ pHi ((evalPureInterval_iff ..).mp hEv1).2 ((evalPureInterval_iff ..).mp hEvP).2).1 hMonoHi
  have hDisjLt := proveDisjoint_sound hDisj (by simp [isTotalArithInterval, hT1, hT2]) hStepNm hBaseStep hStepPos
    (fun _ h => by cases h; exact hBaseInt loE hT1 hAI.1) (fun _ h => by cases h; exact hBaseInt hiE hT2 hAI.2) hEvP hEv2
  omega

/-- Telescoping advance bound across `m` loop iterations: `e(x + m * step) - e(x) ≤ m * adv`. -/
private theorem advance_telescope {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {e : Expr} {adv : Int} (hET : isTotalArithExpr e = true) (hEAI : exprAlwaysInt ap r (omvsOf ap sfs r) e = true)
    (hStT : isTotalArithExpr sa.step = true) (hStAI : exprAlwaysInt ap 0 [] sa.step = true)
    (hAdv : exprAdvanceUpperBound sa.loopVar sa.step e = some adv)
    {fnEnv : PureExprEnv} {parEnv : Env} {stepVal lbLo : Int}
    (hPar : IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv)
    (hStep : evalPureInt fnEnv parEnv sa.step = .ok stepVal) :
    ∀ (m : Nat) (x₀ v₀ vM : Int),
      evalPureInt fnEnv (concEnvAt sa sfi parEnv lbLo x₀) e = .ok v₀ →
      evalPureInt fnEnv (concEnvAt sa sfi parEnv lbLo (x₀ + (m : Int) * stepVal)) e = .ok vM →
      vM - v₀ ≤ (m : Int) * adv := by
  set baseEnv := match sfi.origMinVar? with | some mv => parEnv.set mv (.int lbLo) | none => parEnv
  obtain ⟨hBaseStep, hStepNm⟩ := baseEnv_step_eval ha hOmvRng hr1 hrLt hSa hSfi lbLo hStep
  have hIntAt := fun x => by have := envAt_intEnvWithOMV ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hPar lbLo x; rwa [concEnvAt_eq_set] at this
  have hBaseIntE : ∀ v, exprMentionsVar v e = true → v ≠ sa.loopVar → ∃ val : Int, baseEnv v = some (.int val) := fun v hvm hne => by
    obtain ⟨val, hv⟩ := isAlwaysIntVar_imp_intEnv ha hrLt (hIntAt 0) (exprAlwaysInt_imp (isTotalArithExpr_noBufField hET) hEAI hvm)
    rw [Env.set_ne baseEnv (.int 0) hne] at hv; exact ⟨val, hv⟩
  have hBaseIntSt : ∀ v, exprMentionsVar v sa.step = true → ∃ val : Int, baseEnv v = some (.int val) := fun v hvm => by
    have hne : v ≠ sa.loopVar := fun he => by subst he; simp [hvm] at hStepNm
    have hAIr := exprAlwaysInt_mono (omvs₂ := omvsOf ap sfs r) ha.resolved_valid.tree_wf hrLt (LoopNest.root_ancestor ha.resolved_valid.tree_wf hrLt) (fun _ h => by simp at h) (isTotalArithExpr_noBufField hStT) hStAI
    obtain ⟨val, hv⟩ := isAlwaysIntVar_imp_intEnv ha hrLt (hIntAt 0) (exprAlwaysInt_imp (isTotalArithExpr_noBufField hStT) hAIr hvm)
    rw [Env.set_ne baseEnv (.int 0) hne] at hv; exact ⟨val, hv⟩
  have hStepBound := (exprAdvanceUpperBound_sound hAdv).2
  intro m; induction m with
  | zero => intro x₀ v₀ vM h0 hM; simp only [Nat.cast_zero, Int.zero_mul, Int.add_zero] at hM ⊢; rw [h0, Except.ok.injEq] at hM; omega
  | succ m ih =>
    intro x₀ v₀ vM h0 hM
    rw [concEnvAt_eq_set] at h0 hM
    obtain ⟨vMid, hMid⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt (hIntAt (x₀ + (m : Int) * stepVal)) hET hEAI
    have hIH := ih x₀ v₀ vMid (by rwa [concEnvAt_eq_set]) (by rwa [concEnvAt_eq_set])
    have hShift : x₀ + ((m + 1 : Nat) : Int) * stepVal - stepVal = x₀ + (m : Int) * stepVal := by push_cast; ring
    have hOne := hStepBound fnEnv baseEnv (x₀ + ((m + 1 : Nat) : Int) * stepVal) stepVal vMid vM hET hStT hStepNm hBaseStep hBaseIntSt hBaseIntE (hShift.symm ▸ hMid) hM
    have : ((m + 1 : Nat) : Int) * adv = (m : Int) * adv + adv := by push_cast; ring
    omega

/-- Widening a single existing fold factor preserves `PrevBufFoldsInv`. -/
private theorem widenDimFold_prevBufFoldsInv {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap) {bfs : List BufferFoldInfo} {sym : Var}
    {bf : BufferFoldInfo} {d : Nat} {fi : DimFoldInfo} {scaled : Int}
    (hP : PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs)
    (hF : findBufFoldList? bfs sym = some bf) (hG : bf.foldFactors[d]? = some (some fi)) (hLe : fi.factor ≤ scaled) :
    PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs)
      (setDimFoldList bfs sym d { fi with factor := scaled }) := by
  have hnd := hP.1 ▸ ha.resolved_valid.buf_syms_nodup
  refine ⟨(setDimFoldList_map_sym ..).trans hP.1, fun b hb => ?_⟩
  obtain ⟨bf0, hF0, hSym0, hLen0, hExt0, hNP0, hFolds0, hSl0⟩ := hP.2 b hb
  by_cases heq : b.sym = sym
  · rw [heq, hF, Option.some.injEq] at hF0; subst bf0
    refine ⟨{ bf with foldFactors := bf.foldFactors.set d (some { fi with factor := scaled }) },
      heq ▸ setDimFoldList_find_self hnd hF d _, hSym0, by simp [hLen0],
      fun hE => ⟨fun d' fi' hG' => by
        dsimp only at hG'
        by_cases hd : d' = d
        · exact (hExt0 hE).1 d fi hG
        · rw [List.getElem?_set_ne (Ne.symm hd)] at hG'; exact (hExt0 hE).1 d' fi' hG', (hExt0 hE).2⟩, hNP0,
      fun d' fi' hG' => by
        dsimp only at hG'
        by_cases hd : d' = d
        · subst hd; rw [List.getElem?_set_self (List.getElem?_eq_some_iff.mp hG).1, Option.some.injEq, Option.some.injEq] at hG'; subst fi'
          obtain ⟨h1, h2, ⟨q1, q2, q3, q4, q5, q6⟩, hAnc⟩ := hFolds0 d' fi hG
          exact ⟨h1, h2, ⟨by dsimp only; omega, q2, q3, q4, q5, fun rB hR f e eR hI hSt hEv lo hi hGE => le_trans (q6 rB hR f e eR hI hSt hEv lo hi hGE) hLe⟩, hAnc⟩
        · rw [List.getElem?_set_ne (Ne.symm hd)] at hG'; exact hFolds0 d' fi' hG', hSl0⟩
  · exact ⟨bf0, (setDimFoldList_find_ne hnd heq ..).trans hF0, hSym0, hLen0, hExt0, hNP0, hFolds0, hSl0⟩

/-- Core scaled ring-buffer separation theorem for a single dimension `d` folded at pipelined loop `r`. -/
private theorem ringSep_of_scaleDim {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {bN : BufferExpr} {bfN : BufferFoldInfo} {d : Nat} {fi : DimFoldInfo}
    {rawBN curB : BoxExpr} {rawD : IntervalExpr} {rawHi : Expr} {adv : Int} {S : Nat}
    (hNotSlidEq : (∀ si, bfN.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawBN)
    (hDF0 : DimFoldValidAt ap (rawAtList ap sfs) (omvsOf ap sfs) bN d fi)
    (hAncSl : ∀ si, bfN.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef)
    (hSlideBfN : ∀ si, bfN.slideInfo? = some si → 1 ≤ si.loopRef ∧ si.loopRef ≤ ap.spec.loops.size - 1 ∧ SlideValidAt ap (sfiAtList sfs) (omvsOf ap sfs) bN si)
    (hRefEq : fi.loopRef = r) (hRawBN : getBoxAssoc sfi.rawBounds bN.sym = some rawBN)
    (hCurB : getBoxAssoc sfi.curBounds bN.sym = some curB) (hRawD : rawBN[d]? = some rawD)
    (hT : isTotalArithInterval rawD = true) (hAI : intervalAlwaysInt ap r (omvsOf ap sfs r) rawD = true)
    (hStT : isTotalArithExpr sa.step = true) (hStAI : exprAlwaysInt ap 0 [] sa.step = true)
    (hMax : rawD.max = some rawHi) (hAdv : exprAdvanceUpperBound sa.loopVar sa.step rawHi = some adv)
    (hSlOrMD : (match bfN.slideInfo? with | some si => si.loopRef == r && si.dim == d | none => false) = true ∨
      isMonoDisjointDim ap r (omvsOf ap sfs r) sa.loopVar sa.step rawD = true) :
    let scaled : Int := fi.factor + ((S - 1 : Nat) : Int) * adv
    ∀ fnEnv parEnv stepVal lbLo lbHi,
      IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
      evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
      evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
      ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
        k₁ < k₂ → k₂ - k₁ < S →
        evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawBN = .ok eRaw₁ →
        evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
        eRaw₁[d]? = some (some rLo₁, some rHi₁) →
        eCur₂[d]? = some (some cLo₂, some cHi₂) →
        ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
          x < y ∧ y - x < scaled ∧ slinkyMod x scaled ≠ slinkyMod y scaled := by
  have hv := ha.resolved_valid
  intro scaled fnEnv parEnv stepVal lbLo lbHi hPar hEvSt hStPos hLB k₁ k₂ eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂
    hkLt hkDiff hEv₁ hEv₂ hG₁ hG₂ x y hx1 hx2 hy1 hy2
  have hAdv0 : 0 ≤ adv := (exprAdvanceUpperBound_sound hAdv).1
  have hIntAt := fun z => envAt_intEnvWithOMV ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hPar lbLo z
  obtain ⟨hBaseStep, hStepNm⟩ := baseEnv_step_eval ha hOmvRng hr1 hrLt hSa hSfi lbLo hEvSt
  have hStepAt : ∀ z, evalPureInt fnEnv (concEnvAt sa sfi parEnv lbLo z) sa.step = .ok stepVal := fun z => by
    rw [concEnvAt_eq_set, evalPureInt_set_nonmention _ _ _ hStepNm]; exact hBaseStep
  have hRawAtR : rawAtList ap sfs fi.loopRef bN.sym = some rawBN := by
    rw [hRefEq]; simp [rawAtList, beq_false_of_ne (Nat.ne_of_gt hr1), hSfi, hRawBN]
  have hExt1 : rHi₁ - rLo₁ + 1 ≤ fi.factor :=
    hDF0.2.2.2.2.2 rawBN hRawAtR fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) eRaw₁ (hRefEq ▸ hIntAt _)
      (fun sa' _ hSa' => by rw [hRefEq, hSa, Option.some.injEq] at hSa'; subst sa'; exact ⟨stepVal, hStepAt _⟩) hEv₁ rLo₁ rHi₁ hG₁
  obtain ⟨oi1, hG1', hEvD1⟩ := (evalPureBox_getElem?_ok hEv₁).2 d rawD hRawD; rw [hG₁, Option.some.injEq] at hG1'; subst oi1
  obtain ⟨rLo₂, rHi₂, hEvD2⟩ := evalPureInterval_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt (hIntAt (lbLo + (k₂ : Int) * stepVal)) hT hAI
  have hHiT : isTotalArithExpr rawHi = true := by rcases rawD with ⟨_ | _, _ | _⟩ <;> simp [isTotalArithInterval] at hMax hT; cases hMax; exact hT.2
  have hHiAI : exprAlwaysInt ap r (omvsOf ap sfs r) rawHi = true := by simp only [intervalAlwaysInt, hMax, Bool.and_eq_true] at hAI; exact hAI.2
  have hEvHi1 : evalPureInt fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawHi = .ok rHi₁ := by
    have h := ((evalPureInterval_iff ..).mp hEvD1).2; rwa [hMax] at h
  have hEvHi2 : evalPureInt fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) rawHi = .ok rHi₂ := by
    have h := ((evalPureInterval_iff ..).mp hEvD2).2; rwa [hMax] at h
  have hK2Eq : lbLo + (k₁ : Int) * stepVal + ((k₂ - k₁ : Nat) : Int) * stepVal = lbLo + (k₂ : Int) * stepVal := by
    have hSub : ((k₂ - k₁ : Nat) : Int) = (k₂ : Int) - (k₁ : Int) := Int.ofNat_sub (Nat.le_of_lt hkLt); rw [hSub]; ring
  have hAdvDiff : rHi₂ - rHi₁ ≤ ((k₂ - k₁ : Nat) : Int) * adv :=
    advance_telescope ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hHiT hHiAI hStT hStAI hAdv hPar hEvSt (k₂ - k₁)
      (lbLo + (k₁ : Int) * stepVal) rHi₁ rHi₂ hEvHi1 (hK2Eq.symm ▸ hEvHi2)
  have hAdvLe : ((k₂ - k₁ : Nat) : Int) * adv ≤ ((S - 1 : Nat) : Int) * adv :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr (by omega)) hAdv0
  have hGapStep : lbLo + (k₁ : Int) * stepVal + stepVal ≤ lbLo + (k₂ : Int) * stepVal := by
    have : ((k₁ : Int) + 1) * stepVal ≤ (k₂ : Int) * stepVal := Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
    have : ((k₁ : Int) + 1) * stepVal = (k₁ : Int) * stepVal + stepVal := by ring
    omega
  have ⟨hxy, hHiLe⟩ : x < y ∧ cHi₂ ≤ rHi₂ := by
    rcases hSlOrMD with hSlDim | hMD
    · cases hSl : bfN.slideInfo? with
      | none => simp [hSl] at hSlDim
      | some si =>
        simp only [hSl, Bool.and_eq_true, beq_iff_eq] at hSlDim; rcases hSlDim with ⟨hSiR, hSiD⟩
        obtain ⟨_, _, hSV⟩ := hSlideBfN si hSl
        obtain ⟨_, rawD', curD', hRD', hCD', hSD⟩ := hSV.2.2.2.2.2.2 sa sfi rawBN curB (hSiR ▸ hSa) (hSiR ▸ hSfi) hRawBN hCurB
        rw [hSiD, hRawD, Option.some.injEq] at hRD'; subst rawD'
        obtain ⟨oi2, hG2', hEvC2⟩ := (evalPureBox_getElem?_ok hEv₂).2 d curD' (hSiD ▸ hCD'); rw [hG₂, Option.some.injEq] at hG2'; subst oi2
        obtain ⟨hSub, hMono, _, hStepCov⟩ := hSD fnEnv parEnv stepVal lbLo lbHi (hSiR ▸ hPar) hEvSt hStPos hLB
        obtain ⟨rLo₂', rHi₂', sLo₂, hEvR2', hEvC2', _⟩ := hSub (lbLo + (k₂ : Int) * stepVal)
        change evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo _) rawD = _ at hEvR2'
        change evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo _) curD' = _ at hEvC2'
        rw [hEvD2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvR2'; rcases hEvR2' with ⟨hR2Lo, hR2Hi⟩
        rw [hEvC2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvC2'; rcases hEvC2' with ⟨hC2Lo, hC2Hi⟩
        have hLbLt : lbLo < lbLo + (k₂ : Int) * stepVal := by
          have : 1 * stepVal ≤ (k₂ : Int) * stepVal := Int.mul_le_mul_of_nonneg_right (by omega) (by omega); omega
        obtain ⟨pLo, pHi, _, hEvPrev, _, _⟩ := hSub (lbLo + (k₂ : Int) * stepVal - stepVal)
        have hHiMono := (hMono _ _ rLo₁ rHi₁ pLo pHi (by omega) hEvD1 hEvPrev).2
        have hEqStep := hStepCov (lbLo + (k₂ : Int) * stepVal) pLo pHi rLo₂ rHi₂ cLo₂ hLbLt hEvPrev hEvD2 (by rw [hR2Hi, ← hC2Hi]; exact hEvC2)
        omega
    · have hDisjLt := monoDisjointDim_sound ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hMD fnEnv parEnv stepVal lbLo lbHi hPar hEvSt hStPos hLB
        (lbLo + (k₁ : Int) * stepVal) (lbLo + (k₂ : Int) * stepVal) rLo₁ rHi₁ rLo₂ rHi₂ hGapStep hEvD1 hEvD2
      cases hSl : bfN.slideInfo? with
      | none =>
        have hEq := hNotSlidEq (fun _ h => by rw [hSl] at h; cases h)
        obtain ⟨oi2, hG2', hEvC2⟩ := (evalPureBox_getElem?_ok hEv₂).2 d rawD (hEq ▸ hRawD)
        rw [hG₂, Option.some.injEq] at hG2'; subst oi2; rw [hEvD2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvC2; omega
      | some si =>
        by_cases hSiR : si.loopRef = r
        · obtain ⟨_, _, hSV⟩ := hSlideBfN si hSl
          obtain ⟨hOth, rawD', curD', hRD', hCD', hSD⟩ := hSV.2.2.2.2.2.2 sa sfi rawBN curB (hSiR ▸ hSa) (hSiR ▸ hSfi) hRawBN hCurB
          by_cases hSiD : d = si.dim
          · subst hSiD; rw [hRawD, Option.some.injEq] at hRD'; subst rawD'
            obtain ⟨oi2, hG2', hEvC2⟩ := (evalPureBox_getElem?_ok hEv₂).2 si.dim curD' hCD'; rw [hG₂, Option.some.injEq] at hG2'; subst oi2
            obtain ⟨rLo₂', rHi₂', sLo₂, hEvR2', hEvC2', hGe⟩ := (hSD fnEnv parEnv stepVal lbLo lbHi (hSiR ▸ hPar) hEvSt hStPos hLB).1 (lbLo + (k₂ : Int) * stepVal)
            change evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo _) rawD = _ at hEvR2'
            change evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo _) curD' = _ at hEvC2'
            rw [hEvD2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvR2'; rcases hEvR2' with ⟨rfl, rfl⟩
            rw [hEvC2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvC2'; omega
          · have hCurD := (hOth d hSiD rawD hRawD).2
            obtain ⟨oi2, hG2', hEvC2⟩ := (evalPureBox_getElem?_ok hEv₂).2 d rawD hCurD
            rw [hG₂, Option.some.injEq] at hG2'; subst oi2; rw [hEvD2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvC2; omega
        · have hAncR : ap.spec.loops.Ancestor r si.loopRef := hRefEq ▸ hAncSl si hSl
          have hNotAnc : ¬ ap.spec.loops.Ancestor si.loopRef r := fun hRev => by
            have h1 := LoopNest.Ancestor_le hv.tree_wf hrLt hRev
            have h2 := LoopNest.Ancestor_le hv.tree_wf (by have := (hSlideBfN si hSl).2.1; unfold LoopNest.size at *; dsimp [LoopRef] at *; omega) hAncR
            exact hSiR (Nat.le_antisymm h1 h2)
          have hEq := hNotSlidEq (fun si' h => by rw [hSl, Option.some.injEq] at h; subst si'; exact hNotAnc)
          obtain ⟨oi2, hG2', hEvC2⟩ := (evalPureBox_getElem?_ok hEv₂).2 d rawD (hEq ▸ hRawD)
          rw [hG₂, Option.some.injEq] at hG2'; subst oi2; rw [hEvD2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvC2; omega
  have hDist : y - x < scaled := by omega
  have hPosSc : 0 < scaled := by have := hDF0.1; have : 0 ≤ ((S - 1 : Nat) : Int) * adv := Int.mul_nonneg (Int.natCast_nonneg _) hAdv0; omega
  exact ⟨hxy, hDist, fun hMod => by have := eq_of_slinkyMod_eq_of_dist_lt hPosSc (by omega : x - y < scaled) hDist hMod; omega⟩

/-- Inner dim-fold step body inside `scaleBufFoldsAtLoop`, extracted for clean modular proofs. -/
private abbrev scaleNodeDimStep (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (sfs : List ScopeFoldInfo)
    (r : LoopRef) (S : Nat) (nSym : Var) (bfN : BufferFoldInfo) (rawBN : BoxExpr)
    (bfs' : List BufferFoldInfo) (item : Option DimFoldInfo × Nat) : Option (List BufferFoldInfo) :=
  let (fi?, d) := item
  match fi? with
  | none => some bfs'
  | some fi =>
    if fi.loopRef != r then some bfs'
    else if !(isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step) then none
    else match rawBN[d]? with
      | none => none
      | some rawD =>
        let isSlidDim := match bfN.slideInfo? with | some si => si.loopRef == r && si.dim == d | none => false
        let dimOk := isTotalArithInterval rawD && intervalAlwaysInt ap r (omvsOf ap sfs r) rawD &&
          (isSlidDim || isMonoDisjointDim ap r (omvsOf ap sfs r) sa.loopVar sa.step rawD)
        if !dimOk then none
        else match rawD.max with
          | none => none
          | some rawHi => match exprAdvanceUpperBound sa.loopVar sa.step rawHi with
            | none => none
            | some adv => some (setDimFoldList bfs' nSym d { fi with factor := fi.factor + ((S - 1 : Nat) : Int) * adv })

/-- Certify the inner dim-fold loop of `scaleBufFoldsAtLoop` for a single buffer `bN`. -/
private theorem scaleNodeDims_props {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {S : Nat} {bN : BufferExpr} (hbNMem : bN ∈ ap.spec.buffers)
    {bfs bfsN : List BufferFoldInfo} {bfN : BufferFoldInfo} {rawBN : BoxExpr}
    (hPrev : PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs)
    (hBfN : findBufFoldList? bfs bN.sym = some bfN)
    (hRawBN : getBoxAssoc sfi.rawBounds bN.sym = some rawBN)
    (hNotSlidB : ∀ curB, getBoxAssoc sfi.curBounds bN.sym = some curB →
      (∀ si, bfN.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawBN)
    (hStepN : bfN.foldFactors.zipIdx.foldlM (scaleNodeDimStep ap sa sfs r S bN.sym bfN rawBN) bfs = some bfsN) :
    PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfsN ∧
    (∀ v, v ≠ bN.sym → findBufFoldList? bfsN v = findBufFoldList? bfs v) ∧
    (∃ bf', findBufFoldList? bfsN bN.sym = some bf' ∧ bf'.slideInfo? = bfN.slideInfo? ∧
      bf'.foldFactors.length = bfN.foldFactors.length ∧
      (∀ (d : Nat) (fi' : DimFoldInfo), bf'.foldFactors[d]? = some (some fi') →
        ∃ fi0, bfN.foldFactors[d]? = some (some fi0) ∧ fi0.loopRef = fi'.loopRef ∧ fi0.factor ≤ fi'.factor) ∧
      (∀ (d : Nat) (fi' : DimFoldInfo), bf'.foldFactors[d]? = some (some fi') → fi'.loopRef = r →
        ∀ curB, getBoxAssoc sfi.curBounds bN.sym = some curB →
          ∀ fnEnv parEnv stepVal lbLo lbHi,
            IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
            evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
            evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
            ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
              k₁ < k₂ → k₂ - k₁ < S →
              evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawBN = .ok eRaw₁ →
              evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
              eRaw₁[d]? = some (some rLo₁, some rHi₁) →
              eCur₂[d]? = some (some cLo₂, some cHi₂) →
              ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
                x < y ∧ y - x < fi'.factor ∧ slinkyMod x fi'.factor ≠ slinkyMod y fi'.factor)) := by
  have hv := ha.resolved_valid
  obtain ⟨bfN', hBfN', _, _, _, _, hFoldsBfN, hSlideBfN⟩ := hPrev.2 bN hbNMem
  rw [hBfN, Option.some.injEq] at hBfN'; subst bfN'
  let DimInv (doneD : List (Option DimFoldInfo × Nat)) (bfs' : List BufferFoldInfo) : Prop :=
    PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs' ∧
    (∀ v, v ≠ bN.sym → findBufFoldList? bfs' v = findBufFoldList? bfs v) ∧
    (∃ bf', findBufFoldList? bfs' bN.sym = some bf' ∧ bf'.slideInfo? = bfN.slideInfo? ∧
      bf'.foldFactors.length = bfN.foldFactors.length ∧
      (∀ d, (∀ fi?, (fi?, d) ∉ doneD) → bf'.foldFactors[d]? = bfN.foldFactors[d]?) ∧
      (∀ (d : Nat) (fi' : DimFoldInfo), bf'.foldFactors[d]? = some (some fi') →
        ∃ fi0, bfN.foldFactors[d]? = some (some fi0) ∧ fi0.loopRef = fi'.loopRef ∧ fi0.factor ≤ fi'.factor) ∧
      (∀ (fi? : Option DimFoldInfo) (d : Nat), (fi?, d) ∈ doneD → ∀ fi', bf'.foldFactors[d]? = some (some fi') → fi'.loopRef = r →
        ∀ curB, getBoxAssoc sfi.curBounds bN.sym = some curB →
          ∀ fnEnv parEnv stepVal lbLo lbHi,
            IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
            evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
            evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
            ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
              k₁ < k₂ → k₂ - k₁ < S →
              evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawBN = .ok eRaw₁ →
              evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
              eRaw₁[d]? = some (some rLo₁, some rHi₁) →
              eCur₂[d]? = some (some cLo₂, some cHi₂) →
              ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
                x < y ∧ y - x < fi'.factor ∧ slinkyMod x fi'.factor ≠ slinkyMod y fi'.factor))
  have hFull : DimInv bfN.foldFactors.zipIdx bfsN := by
    suffices ∀ (pD sD : List (Option DimFoldInfo × Nat)) (bfs' : List BufferFoldInfo),
        bfN.foldFactors.zipIdx = pD ++ sD → DimInv pD bfs' →
        sD.foldlM (scaleNodeDimStep ap sa sfs r S bN.sym bfN rawBN) bfs' = some bfsN →
        DimInv (pD ++ sD) bfsN by
      simpa using this [] bfN.foldFactors.zipIdx bfs rfl
        ⟨hPrev, fun _ _ => rfl, bfN, hBfN, rfl, rfl, fun _ _ => rfl, fun _ fi' hG => ⟨fi', hG, rfl, le_rfl⟩, fun _ _ h => by simp at h⟩ hStepN
    intro pD sD; induction sD generalizing pD with
    | nil => intro bfs' _ hD hR; simp only [List.foldlM_nil] at hR; cases hR; simpa using hD
    | cons item rD ihD =>
      intro bfs' hSpD ⟨hP', hNe', bf', hF', hSl', hLen', hUnt', hWid', hSep'⟩ hR
      rcases item with ⟨fi?, d⟩
      have hdEq : bfN.foldFactors[d]? = some fi? ∧ d < bfN.foldFactors.length := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (show (fi?, d) ∈ bfN.foldFactors.zipIdx by rw [hSpD]; simp)
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk; simp only [Nat.zero_add] at hgk
        have hkLt : k < bfN.foldFactors.length := by simpa using hk
        rcases hgk with ⟨h1, rfl⟩; exact ⟨by rw [List.getElem?_eq_getElem hkLt, h1], hkLt⟩
      have hdNotInP : ∀ x, (x, d) ∉ pD := fun x hx => by
        obtain ⟨k₁, hk₁, hgk₁⟩ := List.getElem_of_mem hx
        have hLenZ : bfN.foldFactors.zipIdx.length = pD.length + (rD.length + 1) := by rw [hSpD]; simp
        have hZ1 : k₁ < bfN.foldFactors.zipIdx.length := by omega
        have hZ2 : pD.length < bfN.foldFactors.zipIdx.length := by omega
        have h1 : bfN.foldFactors.zipIdx[k₁] = (x, d) := by
          have := congrArg (·[k₁]?) hSpD; rw [List.getElem?_eq_getElem hZ1, List.getElem?_append_left hk₁, List.getElem?_eq_getElem hk₁, hgk₁, Option.some.injEq] at this; exact this
        have h2 : bfN.foldFactors.zipIdx[pD.length] = (fi?, d) := by
          have := congrArg (·[pD.length]?) hSpD; rw [List.getElem?_eq_getElem hZ2, List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at this; exact this
        rw [List.getElem_zipIdx, Prod.mk.injEq] at h1 h2; omega
      have hCurD : bf'.foldFactors[d]? = some fi? := (hUnt' d hdNotInP).trans hdEq.1
      rw [List.foldlM_cons] at hR
      cases hStepD : scaleNodeDimStep ap sa sfs r S bN.sym bfN rawBN bfs' (fi?, d) with
      | none => simp [hStepD, bind, Option.bind] at hR
      | some bfsNext =>
        simp only [hStepD, bind, Option.bind] at hR
        unfold scaleNodeDimStep at hStepD; dsimp only at hStepD
        cases fi? with
        | none =>
          dsimp only at hStepD; rw [Option.some.injEq] at hStepD; subst bfsNext
          simpa [List.append_assoc] using ihD (pD ++ [(none, d)]) bfs' (by simpa [List.append_assoc] using hSpD)
            ⟨hP', hNe', bf', hF', hSl', hLen', fun d' hN => hUnt' d' (fun x hx => hN x (List.mem_append_left _ hx)), hWid',
             fun x d' hm fi' hG' hRef' => (List.mem_append.mp hm).elim (fun hp => hSep' x d' hp fi' hG' hRef')
               (fun hs => by simp only [List.mem_singleton, Prod.mk.injEq] at hs; rcases hs with ⟨_, rfl⟩; rw [hCurD] at hG'; cases hG')⟩ hR
        | some fi =>
          dsimp only at hStepD
          split_ifs at hStepD with hRefB hStBad
          · have hRefNe : fi.loopRef ≠ r := bne_iff_ne.mp hRefB
            rw [Option.some.injEq] at hStepD; subst bfsNext
            simpa [List.append_assoc] using ihD (pD ++ [(some fi, d)]) bfs' (by simpa [List.append_assoc] using hSpD)
              ⟨hP', hNe', bf', hF', hSl', hLen', fun d' hN => hUnt' d' (fun x hx => hN x (List.mem_append_left _ hx)), hWid',
               fun x d' hm fi' hG' hRef' => (List.mem_append.mp hm).elim (fun hp => hSep' x d' hp fi' hG' hRef')
                 (fun hs => by simp only [List.mem_singleton, Prod.mk.injEq] at hs; rcases hs with ⟨_, rfl⟩; rw [hCurD, Option.some.injEq, Option.some.injEq] at hG'; subst fi'; exact absurd hRef' hRefNe)⟩ hR
          · have hRefNe : fi.loopRef = r := by simpa [bne_iff_ne] using hRefB
            have hStOk : isTotalArithExpr sa.step = true ∧ exprAlwaysInt ap 0 [] sa.step = true := by simpa using hStBad
            cases hRawD : rawBN[d]? with | none => simp [hRawD] at hStepD | some rawD =>
            simp only [hRawD] at hStepD
            split_ifs at hStepD with hDBad
            have hDOk : (isTotalArithInterval rawD = true ∧ intervalAlwaysInt ap r (omvsOf ap sfs r) rawD = true) ∧
                ((match bfN.slideInfo? with | some si => si.loopRef == r && si.dim == d | none => false) = true ∨
                  isMonoDisjointDim ap r (omvsOf ap sfs r) sa.loopVar sa.step rawD = true) := by
              simp only [Bool.not_eq_true', Bool.and_eq_false_iff, Bool.or_eq_false_iff, not_or, not_and, Bool.not_eq_false] at hDBad
              exact ⟨hDBad.1, by_cases (fun h => Or.inl h) (fun h => Or.inr (hDBad.2 (Bool.eq_false_iff.mpr h)))⟩
            cases hMax : rawD.max with | none => simp [hMax] at hStepD | some rawHi =>
            cases hAdv : exprAdvanceUpperBound sa.loopVar sa.step rawHi with | none => simp [hMax, hAdv] at hStepD | some adv =>
            simp only [hMax, hAdv, Option.some.injEq] at hStepD; subst bfsNext
            set scaled : Int := fi.factor + ((S - 1 : Nat) : Int) * adv
            have hFacLe : fi.factor ≤ scaled := by
              have := Int.mul_nonneg (Int.natCast_nonneg (S - 1)) (exprAdvanceUpperBound_sound hAdv).1; omega
            have hnd' := hP'.1 ▸ hv.buf_syms_nodup
            obtain ⟨_, _, hDF0, hAncSl⟩ := hFoldsBfN d fi hdEq.1
            simpa [List.append_assoc] using ihD (pD ++ [(some fi, d)]) (setDimFoldList bfs' bN.sym d { fi with factor := scaled })
              (by simpa [List.append_assoc] using hSpD)
              ⟨widenDimFold_prevBufFoldsInv ha hP' hF' hCurD hFacLe,
               fun v hv => (setDimFoldList_find_ne hnd' hv ..).trans (hNe' v hv),
               { bf' with foldFactors := bf'.foldFactors.set d (some { fi with factor := scaled }) },
               setDimFoldList_find_self hnd' hF' d _, hSl', by simp [hLen'],
               fun d' hNot => by
                 rw [List.getElem?_set_ne (fun he => hNot (some fi) (by rw [← he]; exact List.mem_append_right _ List.mem_cons_self))]
                 exact hUnt' d' (fun x hx => hNot x (List.mem_append_left _ hx)),
               fun d' fi' hG' => if hd' : d' = d then by
                   subst hd'; rw [List.getElem?_set_self (by omega), Option.some.injEq, Option.some.injEq] at hG'; subst fi'; exact ⟨fi, hdEq.1, rfl, hFacLe⟩
                 else by rw [List.getElem?_set_ne (Ne.symm hd')] at hG'; exact hWid' d' fi' hG',
               fun x d' hm fi' hG' hRef' => if hd' : d' = d then by
                   subst hd'; rw [List.getElem?_set_self (by omega), Option.some.injEq, Option.some.injEq] at hG'; subst fi'
                   exact fun curB hCurB => ringSep_of_scaleDim ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi
                     (hNotSlidB curB hCurB) hDF0 hAncSl hSlideBfN hRefNe hRawBN hCurB
                     hRawD hDOk.1.1 hDOk.1.2 hStOk.1 hStOk.2 hMax hAdv hDOk.2
                 else by
                   rw [List.getElem?_set_ne (Ne.symm hd')] at hG'
                   exact (List.mem_append.mp hm).elim (fun hp => hSep' x d' hp fi' hG' hRef')
                     (fun hs => by simp only [List.mem_singleton, Prod.mk.injEq] at hs; exact absurd hs.2 hd')⟩ hR
  obtain ⟨hPFin, hNeFin, bfFin, hFFin, hSlFin, hLenFin, _, hWidFin, hSepFin⟩ := hFull
  exact ⟨hPFin, hNeFin, bfFin, hFFin, hSlFin, hLenFin, hWidFin, fun d fi' hG' hRef' => by
    have hdLt : d < bfN.foldFactors.length := by have := (List.getElem?_eq_some_iff.mp hG').1; omega
    have hMemZ : (bfN.foldFactors[d], d) ∈ bfN.foldFactors.zipIdx := by
      have h := List.getElem_mem (l := bfN.foldFactors.zipIdx) (n := d) (by simpa using hdLt)
      rwa [List.getElem_zipIdx, Nat.zero_add] at h
    exact hSepFin bfN.foldFactors[d] d hMemZ fi' hG' hRef'⟩

/-- Certify `scaleBufFoldsAtLoop` for a pipelined loop `r` (`S ≥ 2`). -/
private theorem scaleBufFoldsAtLoop_props {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {S : Nat} {bfs0 bfs1 : List BufferFoldInfo}
    (hNotSlidEqAll : ∀ b ∈ ap.spec.buffers, ∀ rawB curB,
      getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
      ∀ bf, findBufFoldList? bfs0 b.sym = some bf →
      (∀ si, bf.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawB)
    (hPrev0 : PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs0)
    (hScale : scaleBufFoldsAtLoop ap sa sfi (omvsOf ap sfs r) S bfs0 = some bfs1) :
    PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs1 ∧
    (∀ v, (findBufFoldList? bfs1 v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?)) ∧
    (∀ (v : Var) (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs1 v = some bf1 → bf1.foldFactors[d]? = some (some fi1) →
      ∃ bf0 fi0, findBufFoldList? bfs0 v = some bf0 ∧ bf0.foldFactors[d]? = some (some fi0) ∧
        fi0.loopRef = fi1.loopRef ∧ fi0.factor ≤ fi1.factor) ∧
    (∀ n ∈ loopCropNodes ap r, ∀ (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs1 n.sym = some bf1 → bf1.foldFactors[d]? = some (some fi1) →
      fi1.loopRef = r ∨ ¬ ap.spec.loops.Ancestor r fi1.loopRef) ∧
    (∀ n ∈ loopCropNodes ap r,
      (∃ bf1 si, findBufFoldList? bfs1 n.sym = some bf1 ∧ bf1.slideInfo? = some si ∧ si.loopRef = r) ∨
      (∃ (rawB : BoxExpr) (d : Nat) (rawD : IntervalExpr), getBoxAssoc sfi.rawBounds n.sym = some rawB ∧ rawB[d]? = some rawD ∧
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ + stepVal ≤ x₂ →
            evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₁) rawD = .ok (some rLo₁, some rHi₁) →
            evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₂) rawD = .ok (some rLo₂, some rHi₂) →
            rHi₁ < rLo₂)) ∧
    (∀ n ∈ loopCropNodes ap r, ∀ (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs1 n.sym = some bf1 →
      bf1.foldFactors[d]? = some (some fi1) → fi1.loopRef = r →
      ∀ rawB curB, getBoxAssoc sfi.rawBounds n.sym = some rawB → getBoxAssoc sfi.curBounds n.sym = some curB →
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
            k₁ < k₂ → k₂ - k₁ < S →
            evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawB = .ok eRaw₁ →
            evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
            eRaw₁[d]? = some (some rLo₁, some rHi₁) →
            eCur₂[d]? = some (some cLo₂, some cHi₂) →
            ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
              x < y ∧ y - x < fi1.factor ∧ slinkyMod x fi1.factor ≠ slinkyMod y fi1.factor) := by
  have hv := ha.resolved_valid; obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hSa
  have hSaRef := hsv.ref_eq; have hNdLCN : ((loopCropNodes ap r).map (·.sym)).Nodup := ha.nodes_nodup.sublist (List.Sublist.map _ List.filter_sublist)
  let NodeDone (n : BufferNode) (bfs : List BufferFoldInfo) : Prop :=
    (∀ (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs n.sym = some bf1 → bf1.foldFactors[d]? = some (some fi1) →
      fi1.loopRef = r ∨ ¬ ap.spec.loops.Ancestor r fi1.loopRef) ∧
    ((∃ bf1 si, findBufFoldList? bfs n.sym = some bf1 ∧ bf1.slideInfo? = some si ∧ si.loopRef = r) ∨
      (∃ (rawB : BoxExpr) (d : Nat) (rawD : IntervalExpr), getBoxAssoc sfi.rawBounds n.sym = some rawB ∧ rawB[d]? = some rawD ∧
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ + stepVal ≤ x₂ →
            evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₁) rawD = .ok (some rLo₁, some rHi₁) →
            evalPureInterval fnEnv (concEnvAt sa sfi parEnv lbLo x₂) rawD = .ok (some rLo₂, some rHi₂) →
            rHi₁ < rLo₂)) ∧
    (∀ (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs n.sym = some bf1 → bf1.foldFactors[d]? = some (some fi1) → fi1.loopRef = r →
      ∀ rawB curB, getBoxAssoc sfi.rawBounds n.sym = some rawB → getBoxAssoc sfi.curBounds n.sym = some curB →
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap sfs (ap.spec.loops.parentOf r)) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
            k₁ < k₂ → k₂ - k₁ < S →
            evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₁ : Int) * stepVal)) rawB = .ok eRaw₁ →
            evalPureBox fnEnv (concEnvAt sa sfi parEnv lbLo (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
            eRaw₁[d]? = some (some rLo₁, some rHi₁) →
            eCur₂[d]? = some (some cLo₂, some cHi₂) →
            ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
              x < y ∧ y - x < fi1.factor ∧ slinkyMod x fi1.factor ≠ slinkyMod y fi1.factor)
  let OuterInv (done : List BufferNode) (bfs : List BufferFoldInfo) : Prop :=
    PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs ∧
    (∀ v, (findBufFoldList? bfs v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?)) ∧
    (∀ (v : Var) (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs v = some bf1 → bf1.foldFactors[d]? = some (some fi1) →
      ∃ bf0 fi0, findBufFoldList? bfs0 v = some bf0 ∧ bf0.foldFactors[d]? = some (some fi0) ∧
        fi0.loopRef = fi1.loopRef ∧ fi0.factor ≤ fi1.factor) ∧
    (∀ n ∈ done, NodeDone n bfs)
  have hFold : OuterInv (loopCropNodes ap r) bfs1 := by
    unfold scaleBufFoldsAtLoop at hScale; rw [hSaRef] at hScale
    suffices ∀ (pref suff : List BufferNode) (bfs : List BufferFoldInfo),
        loopCropNodes ap r = pref ++ suff → OuterInv pref bfs →
        suff.foldlM (fun bfs n =>
          if !noDescendantFoldAt ap bfs r n.sym then none
          else do
            let bf ← findBufFoldList? bfs n.sym
            let rawB ← getBoxAssoc sfi.rawBounds n.sym
            let isSlidHere := match bf.slideInfo? with | some si => si.loopRef == r | none => false
            let hasMonoDisj := rawB.any (isMonoDisjointDim ap r (omvsOf ap sfs r) sa.loopVar sa.step)
            if !isSlidHere && !hasMonoDisj then none
            else bf.foldFactors.zipIdx.foldlM (scaleNodeDimStep ap sa sfs r S n.sym bf rawB) bfs) bfs = some bfs1 →
        OuterInv (pref ++ suff) bfs1 by
      simpa using this [] (loopCropNodes ap r) bfs0 rfl
        ⟨hPrev0, fun _ => rfl, fun _ bf1 _ fi1 hF hG => ⟨bf1, fi1, hF, hG, rfl, le_rfl⟩, fun _ h => by simp at h⟩ hScale
    intro pref suff; induction suff generalizing pref with
    | nil => intro bfs _ hInv hRun; simp only [List.foldlM_nil] at hRun; cases hRun; simpa using hInv
    | cons n rest ih =>
      intro bfs hSplit ⟨hPrev, hSlEq, hWid, hDone⟩ hRun
      rw [List.foldlM_cons] at hRun
      dsimp only [bind] at hRun
      obtain ⟨bfsN, hStepN, hRun⟩ := Option.bind_eq_some_iff.mp hRun
      cases hNoDesc : noDescendantFoldAt ap bfs r n.sym with | false => simp [hNoDesc] at hStepN | true =>
      simp only [hNoDesc, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Option.bind] at hStepN
      cases hBfN : findBufFoldList? bfs n.sym with | none => simp [hBfN] at hStepN | some bfN =>
      cases hRawBN : getBoxAssoc sfi.rawBounds n.sym with | none => simp [hBfN, hRawBN] at hStepN | some rawBN =>
      simp only [hBfN, hRawBN] at hStepN
      cases hGuard : (!(match bfN.slideInfo? with | some si => si.loopRef == r | none => false) &&
          !rawBN.any (isMonoDisjointDim ap r (omvsOf ap sfs r) sa.loopVar sa.step)) with
      | true => simp [hGuard] at hStepN
      | false =>
        simp only [hGuard, Bool.false_eq_true, ↓reduceIte] at hStepN
        have hnMemLCN : n ∈ loopCropNodes ap r := by rw [hSplit]; simp
        obtain ⟨bN, hbNMem, hbNSym⟩ := List.mem_map.mp (ha.nodes_map ▸ List.mem_map.mpr ⟨n, (List.mem_filter.mp hnMemLCN).1, rfl⟩)
        obtain ⟨bfN', hBfN', _, _, _, _, hFoldsBfN, _⟩ := hPrev.2 bN hbNMem
        rw [hbNSym, hBfN, Option.some.injEq] at hBfN'; subst bfN'
        have hNotSlidB : ∀ curB, getBoxAssoc sfi.curBounds bN.sym = some curB →
            (∀ si, bfN.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawBN := fun curB hCur hNo => by
          obtain ⟨bf0, hF0, _⟩ := hPrev0.2 bN hbNMem
          have hSl0 : bf0.slideInfo? = bfN.slideInfo? := by
            have h := hSlEq bN.sym; rw [hbNSym, hBfN, Option.bind_some, ← hbNSym, hF0, Option.bind_some] at h; exact h.symm
          exact hNotSlidEqAll bN hbNMem rawBN curB (hbNSym ▸ hRawBN) hCur bf0 hF0 (fun si hsi => hNo si (hSl0 ▸ hsi))
        obtain ⟨hPrevN, hNeN, bfNFin, hFindNFin, hSlNFin, _, hWidNFin, hSepNFin⟩ :=
          scaleNodeDims_props ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hbNMem hPrev (hbNSym ▸ hBfN) (hbNSym ▸ hRawBN) hNotSlidB (hbNSym ▸ hStepN)
        rw [hbNSym] at hNeN hFindNFin hSepNFin
        have hNodeDoneN : NodeDone n bfsN := by
          refine ⟨fun bf1 d fi1 hF1 hG1 => ?_, ?_, fun bf1 d fi1 hF1 hG1 hRef1 rawB curB hRaw hCur => ?_⟩
          · rw [hFindNFin, Option.some.injEq] at hF1; subst bf1
            obtain ⟨fi0, hG0, hRefEq, _⟩ := hWidNFin d fi1 hG1
            unfold noDescendantFoldAt at hNoDesc; rw [hBfN] at hNoDesc
            have hAll := List.all_eq_true.mp hNoDesc (some fi0) (List.mem_of_getElem? hG0)
            simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at hAll
            exact hAll.elim (fun h => Or.inl (hRefEq.symm.trans h)) (fun hNotAnc => Or.inr fun hAnc => by
              have := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hFoldsBfN d fi0 hG0).2.2.1.2.1).mpr (hRefEq ▸ hAnc); simp [this] at hNotAnc)
          · simp only [Bool.and_eq_false_iff, Bool.not_eq_false'] at hGuard
            rcases hGuard with hSlH | hMDH
            · cases hSl0 : bfN.slideInfo? with | none => simp [hSl0] at hSlH | some si =>
              simp only [hSl0, beq_iff_eq] at hSlH; exact Or.inl ⟨bfNFin, si, hFindNFin, hSlNFin.trans hSl0, hSlH⟩
            · obtain ⟨rawD, hMemD, hMD⟩ := List.any_eq_true.mp hMDH; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hMemD
              exact Or.inr ⟨rawBN, d, rawD, hRawBN, by rw [List.getElem?_eq_getElem hd, hgd], monoDisjointDim_sound ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hMD⟩
          · rw [hFindNFin, Option.some.injEq] at hF1; subst bf1; rw [hRawBN, Option.some.injEq] at hRaw; subst rawB
            exact hSepNFin d fi1 hG1 hRef1 curB hCur
        have hNextOuter : OuterInv (pref ++ [n]) bfsN :=
          ⟨hPrevN,
           fun v => if hvEq : v = n.sym then by subst hvEq; rw [hFindNFin, Option.bind_some, hSlNFin, ← hSlEq n.sym, hBfN]; rfl
             else by rw [hNeN v hvEq, hSlEq v],
           fun v bf1 d fi1 hF1 hG1 => if hvEq : v = n.sym then by
               subst hvEq; rw [hFindNFin, Option.some.injEq] at hF1; subst bf1
               obtain ⟨fiMid, hGMid, hRefMid, hFacMid⟩ := hWidNFin d fi1 hG1
               obtain ⟨bf0, fi0, hF0, hG0, hRef0, hFac0⟩ := hWid n.sym bfN d fiMid hBfN hGMid
               exact ⟨bf0, fi0, hF0, hG0, hRef0.trans hRefMid, le_trans hFac0 hFacMid⟩
             else by rw [hNeN v hvEq] at hF1; exact hWid v bf1 d fi1 hF1 hG1,
           fun m hm => (List.mem_append.mp hm).elim (fun hP => by
             have hNe : m.sym ≠ n.sym := fun hEq => by
               rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hNdLCN
               exact hNdLCN.2.2 m.sym (List.mem_map.mpr ⟨m, hP, rfl⟩) n.sym List.mem_cons_self hEq
             have hSame := hNeN m.sym hNe; obtain ⟨h1, h2, h3⟩ := hDone m hP
             exact ⟨fun bf1 d fi1 hF => h1 bf1 d fi1 (hSame ▸ hF),
               h2.imp (fun ⟨bf1, si, hF, hS, hR⟩ => ⟨bf1, si, hSame.symm ▸ hF, hS, hR⟩) id,
               fun bf1 d fi1 hF => h3 bf1 d fi1 (hSame ▸ hF)⟩) (fun hS => by simp only [List.mem_singleton] at hS; subst m; exact hNodeDoneN)⟩
        simpa [List.append_assoc] using ih (pref ++ [n]) bfsN (by simpa [List.append_assoc] using hSplit) hNextOuter hRun
  obtain ⟨hPrev1, hSl1, hWid1, hDoneAll⟩ := hFold
  exact ⟨hPrev1, hSl1, hWid1, fun n hn => (hDoneAll n hn).1, fun n hn => (hDoneAll n hn).2.1, fun n hn => (hDoneAll n hn).2.2⟩

/-- Certify `scheduleConcOneLoop` for a single loop `r = sa.ref`. -/
private theorem scheduleConcOneLoop_props {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    (ha : AnalyzedValid ap.spec ap)
    (hRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ap.spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa)
    {sfi : ScopeFoldInfo} (hSfi : sfiAtList sfs r = some sfi)
    {bfs0 : List BufferFoldInfo} {nxt0 : Nat}
    (hNotSlidEqAll : ∀ b ∈ ap.spec.buffers, ∀ rawB curB,
      getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
      ∀ bf, findBufFoldList? bfs0 b.sym = some bf →
      (∀ si, bf.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawB)
    (hPrev0 : PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs0) :
    let res := scheduleConcOneLoop ap sa sfi (omvsOf ap sfs r) bfs0 nxt0
    nxt0 ≤ res.2.2 ∧
    (∀ v ∈ res.1.semSym?.toList ++ res.1.semInitVar?.toList, nxt0 ≤ v.id ∧ v.id < res.2.2) ∧
    (res.1.semSym?.toList ++ res.1.semInitVar?.toList).Nodup ∧
    PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) res.2.1 ∧
    (∀ v, (findBufFoldList? res.2.1 v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?)) ∧
    (∀ (v : Var) (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? res.2.1 v = some bf1 → bf1.foldFactors[d]? = some (some fi1) →
      ∃ bf0 fi0, findBufFoldList? bfs0 v = some bf0 ∧ bf0.foldFactors[d]? = some (some fi0) ∧
        fi0.loopRef = fi1.loopRef ∧ fi0.factor ≤ fi1.factor) ∧
    ScopeConcValidAt ap sfs res.2.1 r sa sfi res.1 := by
  have hv := ha.resolved_valid; obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hrLt hSa
  have hSaRef := hsv.ref_eq
  have hConstSafe : ∀ k : Int, ExprSafe (OkVarAtScope ap.spec ap.resolved ap.sanitizer 0) (.const k) :=
    fun _ => ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
  have hSerialOk : ∀ {sci : ScopeConcInfo},
      sci = { ref := r, dataParallel := false, effectiveMaxWorkers := .const 1, syncStages := 0, semSym? := none, semInitVar? := none } →
      nxt0 ≤ nxt0 ∧ (∀ v ∈ sci.semSym?.toList ++ sci.semInitVar?.toList, nxt0 ≤ v.id ∧ v.id < nxt0) ∧
      (sci.semSym?.toList ++ sci.semInitVar?.toList).Nodup ∧
      PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs0 ∧
      (∀ v, (findBufFoldList? bfs0 v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?)) ∧
      (∀ (v : Var) (bf1 : BufferFoldInfo) (d : Nat) (fi1 : DimFoldInfo), findBufFoldList? bfs0 v = some bf1 → bf1.foldFactors[d]? = some (some fi1) →
        ∃ bf0 fi0, findBufFoldList? bfs0 v = some bf0 ∧ bf0.foldFactors[d]? = some (some fi0) ∧ fi0.loopRef = fi1.loopRef ∧ fi0.factor ≤ fi1.factor) ∧
      ScopeConcValidAt ap sfs bfs0 r sa sfi sci := fun {sci} hEq => by
    subst hEq
    exact ⟨le_rfl, by simp, by simp, hPrev0, fun _ => rfl, fun _ bf _ fi hF hG => ⟨bf, fi, hF, hG, rfl, le_rfl⟩,
      ⟨rfl, hConstSafe 1, fun _ _ _ _ => ⟨1, evalPureInt_const_ok ..⟩, Or.inl ⟨rfl, rfl, rfl, rfl, rfl⟩,
       fun h => by simp [isStaticSerial] at h, fun h => by simp [isStaticSerial] at h, fun h => by simp [isStaticSerial] at h, fun h => by simp at h⟩⟩
  have hNoFoldImp : ∀ {bfs} {sym : Var},
      PrevBufFoldsInv ap (ap.spec.loops.size - 1) (sfiAtList sfs) (rawAtList ap sfs) (omvsOf ap sfs) bfs →
      noFoldAtOrBelow ap bfs r sym = true → ∀ (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo),
        findBufFoldList? bfs sym = some bf → bf.foldFactors[d]? = some (some fi) →
        ¬ ap.spec.loops.Ancestor r fi.loopRef := fun {bfs} {sym} hP hNF bf d fi hF hG hAnc => by
    unfold noFoldAtOrBelow at hNF; rw [hF] at hNF
    have h1 := List.all_eq_true.mp hNF (some fi) (List.mem_of_getElem? hG)
    obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp (hP.1 ▸ List.mem_map.mpr ⟨bf, List.mem_of_find?_eq_some hF, rfl⟩)
    obtain ⟨bf', hF', _, _, _, _, hFolds', _⟩ := hP.2 b hbMem
    have hBfSym : bf.sym = sym := beq_iff_eq.mp (List.find?_some (p := fun x : BufferFoldInfo => x.sym == sym) hF)
    rw [hbSym, hBfSym, hF, Option.some.injEq] at hF'; subst bf'
    have hLt := (hFolds' d fi hG).2.2.1.2.1
    have := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hLt).mpr hAnc; simp [this] at h1
  unfold scheduleConcOneLoop; dsimp only; rw [hSaRef]
  split_ifs with hSer hDP hDPOk
  · exact hSerialOk rfl
  · simp only [Bool.and_eq_true] at hDPOk
    refine ⟨le_rfl, by simp, by simp, hPrev0, fun _ => rfl, fun _ bf _ fi hF hG => ⟨bf, fi, hF, hG, rfl, le_rfl⟩,
      ⟨rfl, hsv.maxWorkers_safe, fun _ _ mw h => ⟨mw, h⟩, Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl, rfl, hDP⟩),
       fun _ buf dim hCrop => hNoFoldImp hPrev0 (List.all_eq_true.mp hDPOk.1 (buf, dim) hCrop),
       fun _ n hn bf d fi hF hG => by
         have hN := List.all_eq_true.mp hDPOk.2 n hn; simp only [Bool.and_eq_true] at hN
         exact ⟨fun _ => hNoFoldImp hPrev0 hN.1 bf d fi hF hG, fun h => by simp at h⟩,
       fun _ n hn => by
         have hN := List.all_eq_true.mp hDPOk.2 n hn; simp only [Bool.and_eq_true] at hN
         cases hR : getBoxAssoc sfi.rawBounds n.sym with
         | none => simp [hR] at hN
         | some rawB =>
           simp only [hR] at hN; obtain ⟨rawD, hMemD, hMD⟩ := List.any_eq_true.mp hN.2
           obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hMemD
           exact Or.inr ⟨rawB, d, rawD, rfl, by rw [List.getElem?_eq_getElem hd, hgd], monoDisjointDim_sound ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hMD⟩,
       fun h => by simp at h⟩⟩
  · exact hSerialOk rfl
  · cases hMW : staticMaxWorkers? sa.maxWorkers with
    | none => exact hSerialOk rfl
    | some maxCap =>
      dsimp only; split_ifs with hCond
      · simp only [Bool.and_eq_true, decide_eq_true_eq] at hCond
        set S := min (ap.resolved.scopeItems r).length maxCap
        cases hSc : scaleBufFoldsAtLoop ap sa sfi (omvsOf ap sfs r) S bfs0 with
        | none => exact hSerialOk rfl
        | some bfs1 =>
          dsimp only
          obtain ⟨hP1, hSl1, hWid1, hNoDesc1, hDisj1, hSep1⟩ := scaleBufFoldsAtLoop_props ha hRefs hOmvNd hOmvRng hr1 hrLt hSa hSfi hNotSlidEqAll hPrev0 hSc
          refine ⟨by omega, fun v hvM => by simp at hvM; rcases hvM with rfl | rfl <;> dsimp <;> omega,
            by simp [Var.mk.injEq], hP1, hSl1, hWid1,
            ⟨rfl, hConstSafe S, fun _ _ _ _ => ⟨S, evalPureInt_const_ok ..⟩,
             Or.inr (Or.inr ⟨rfl, hCond.1, Nat.min_le_left .., rfl, ⟨nxt0⟩, ⟨nxt0 + 1⟩, rfl, rfl, by simp [Var.mk.injEq]⟩),
             fun _ buf dim hCrop bf1 d fi1 hF1 hG1 => by
               obtain ⟨bf0, fi0, hF0, hG0, hRefEq, _⟩ := hWid1 buf bf1 d fi1 hF1 hG1
               exact hRefEq ▸ hNoFoldImp hPrev0 (List.all_eq_true.mp hCond.2 (buf, dim) hCrop) bf0 d fi0 hF0 hG0,
             fun _ n hn bf1 d fi1 hF1 hG1 => ⟨fun h => by simp at h, fun _ => hNoDesc1 n hn bf1 d fi1 hF1 hG1⟩,
             fun _ n hn => (hDisj1 n hn).imp (fun h => ⟨hCond.1, h⟩) id,
             fun _ => hSep1⟩⟩
      · exact hSerialOk rfl

end ConcLoopHelpers

/-! ### Top-Level Stage 3a Concurrency Certification (`scheduleConcurrency_props`) -/

/-- Certify `scheduleConcurrency` across all non-root loops `1 .. spec.loops.size - 1`. -/
theorem scheduleConcurrency_props {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo}
    {bfs1 bfs2 : List BufferFoldInfo} {scs : List ScopeConcInfo} {nxt1 nxt2 : Nat}
    (ha : AnalyzedValid ap.spec ap)
    (hSfsLen : sfs.length = ap.spec.loops.size - 1)
    (hSfsRefs : ∀ k < sfs.length, ∃ s, sfs[k]? = some s ∧ s.ref = k + 1)
    (hOmvNd : (sfs.filterMap (·.origMinVar?)).Nodup)
    (hOmvRng : ∀ s ∈ sfs, ∀ mv, s.origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ mv.id < nxt1)
    (hNotSlidAll : ∀ r, 1 ≤ r → r < ap.spec.loops.size → ∀ sfi, sfs.find? (fun s => s.ref == r) = some sfi →
      ∀ b ∈ ap.spec.buffers, ∀ rawB curB,
        getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
        ∀ bf, findBufFoldList? bfs1 b.sym = some bf →
        (∀ si, bf.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawB)
    (hPrev1 : PrevBufFoldsInv ap (ap.spec.loops.size - 1)
      (fun k => sfs.find? (fun s => s.ref == k))
      (fun k v => if k == 0 then getBoxAssoc ap.rootBounds v else (sfs.find? (fun s => s.ref == k)).bind (fun s => getBoxAssoc s.rawBounds v))
      (omvsOf ap sfs) bfs1)
    (hRun : scheduleConcurrency ap sfs bfs1 nxt1 = (scs, bfs2, nxt2)) :
    nxt1 ≤ nxt2 ∧
    scs.length = ap.spec.loops.size - 1 ∧
    (∀ k < scs.length, ∃ sci, scs[k]? = some sci ∧ sci.ref = k + 1) ∧
    (scs.flatMap fun sc => sc.semSym?.toList ++ sc.semInitVar?.toList).Nodup ∧
    (∀ sc ∈ scs, ∀ v ∈ sc.semSym?.toList ++ sc.semInitVar?.toList, nxt1 ≤ v.id ∧ v.id < nxt2) ∧
    PrevBufFoldsInv ap (ap.spec.loops.size - 1)
      (fun k => sfs.find? (fun s => s.ref == k))
      (fun k v => if k == 0 then getBoxAssoc ap.rootBounds v else (sfs.find? (fun s => s.ref == k)).bind (fun s => getBoxAssoc s.rawBounds v))
      (omvsOf ap sfs) bfs2 ∧
    (∀ v, (findBufFoldList? bfs2 v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) ∧
    (∀ r, 1 ≤ r → r < ap.spec.loops.size →
      ∃ sa sfi sci, ap.findScope? r = some sa ∧ sfs.find? (fun s => s.ref == r) = some sfi ∧
        scs.find? (fun s => s.ref == r) = some sci ∧ ScopeConcValidAt ap sfs bfs2 r sa sfi sci) := by
  let Inv (m : Nat) (acc : List ScopeConcInfo × List BufferFoldInfo × Nat) : Prop :=
    let (l, bfs, nxt) := acc
    nxt1 ≤ nxt ∧ l.length = m ∧
    (∀ k < l.length, ∃ sci, l[k]? = some sci ∧ sci.ref = k + 1) ∧
    (l.flatMap fun sc => sc.semSym?.toList ++ sc.semInitVar?.toList).Nodup ∧
    (∀ sc ∈ l, ∀ v ∈ sc.semSym?.toList ++ sc.semInitVar?.toList, nxt1 ≤ v.id ∧ v.id < nxt) ∧
    PrevBufFoldsInv ap (ap.spec.loops.size - 1)
      (fun k => sfs.find? (fun s => s.ref == k))
      (fun k v => if k == 0 then getBoxAssoc ap.rootBounds v else (sfs.find? (fun s => s.ref == k)).bind (fun s => getBoxAssoc s.rawBounds v))
      (omvsOf ap sfs) bfs ∧
    (∀ v, (findBufFoldList? bfs v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) ∧
    (∀ r, 1 ≤ r → r ≤ m →
      ∃ sa sfi sci, ap.findScope? r = some sa ∧ sfs.find? (fun s => s.ref == r) = some sfi ∧
        l.find? (fun s => s.ref == r) = some sci ∧ ScopeConcValidAt ap sfs bfs r sa sfi sci)
  have hSfsFind : ∀ r, 1 ≤ r → r < ap.spec.loops.size → ∃ sfi, sfs.find? (fun s => s.ref == r) = some sfi := fun r hr1 hrLt => by
    have hi : r - 1 < sfs.length := by rw [hSfsLen]; unfold LoopNest.size at hrLt ⊢; omega
    obtain ⟨sfi, hget, href⟩ := hSfsRefs (r - 1) hi
    have hRefAt : ∀ k (hk : k < sfs.length), sfs[k].ref = k + 1 := fun k hk => by
      obtain ⟨s, hs, hr⟩ := hSfsRefs k hk; rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hs; exact hs ▸ hr
    have hNd : (sfs.map (·.ref)).Nodup := List.nodup_iff_injective_getElem.mpr fun ⟨a, ha'⟩ ⟨b, hb'⟩ heq =>
      Fin.ext (by simp only [List.length_map] at ha' hb'; simp only [List.getElem_map] at heq; have := hRefAt a ha'; have := hRefAt b hb'; dsimp [LoopRef] at *; omega)
    exact ⟨sfi, (list_find?_eq_some_of_nodup_key (key := (·.ref)) hNd).mpr ⟨List.mem_of_getElem? hget, by dsimp [LoopRef] at *; omega⟩⟩
  have hFold : Inv (ap.spec.loops.size - 1) (scs, bfs2, nxt2) := by
    rw [← hRun]; unfold scheduleConcurrency
    suffices Inv (List.range (ap.spec.loops.size - 1)).length _ by rwa [List.length_range] at this
    refine foldl_inv (P := fun done acc => Inv done.length acc) (List.range (ap.spec.loops.size - 1)) ([], bfs1, nxt1)
      ⟨le_rfl, rfl, by simp, by simp, by simp, hPrev1, fun _ => rfl, fun r hr1 hr0 => by simp at hr0; omega⟩ ?_
    intro done i rem ⟨l, bfs, nxt⟩ hSplit ⟨hNxtGe, hLen, hRefsL, hNdL, hRngL, hPrevL, hSlL, hScL⟩
    have hiEq : i = done.length ∧ i < ap.spec.loops.size - 1 := by
      have hlt : done.length < ap.spec.loops.size - 1 := by have := congrArg List.length hSplit; simp at this; omega
      have hG := congrArg (·[done.length]?) hSplit; simp [List.getElem?_range hlt] at hG; exact ⟨hG.symm, hG.symm ▸ hlt⟩
    set r : LoopRef := i + 1; have hr1 : 1 ≤ r := Nat.succ_pos i
    have hrLt : r < ap.spec.loops.size := by dsimp [LoopRef, r]; unfold LoopNest.size at *; omega
    obtain ⟨sa, _, hSa, _, _⟩ := ha.scopes_complete r hr1 hrLt
    obtain ⟨sfi, hSfi⟩ := hSfsFind r hr1 hrLt
    dsimp only; rw [hSa, hSfi]
    have hNotSlidBfs : ∀ b ∈ ap.spec.buffers, ∀ rawB curB,
        getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
        ∀ bf, findBufFoldList? bfs b.sym = some bf →
        (∀ si, bf.slideInfo? = some si → ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawB := fun b hb rB cB hR hC bf hF hNo => by
      obtain ⟨bf1, hF1, _⟩ := hPrev1.2 b hb
      have hEqSl : bf1.slideInfo? = bf.slideInfo? := by
        have h := hSlL b.sym; rw [hF, hF1, Option.bind_some, Option.bind_some] at h; exact h.symm
      exact hNotSlidAll r hr1 hrLt sfi hSfi b hb rB cB hR hC bf1 hF1 (fun si hsi => hNo si (hEqSl ▸ hsi))
    have hOne := scheduleConcOneLoop_props (nxt0 := nxt) ha hSfsRefs hOmvNd (fun s hs mv hmv => (hOmvRng s hs mv hmv).1) hr1 hrLt hSa hSfi hNotSlidBfs hPrevL
    set res := scheduleConcOneLoop ap sa sfi (omvsOf ap sfs r) bfs nxt
    obtain ⟨hNxt1, hSemRng1, hSemNd1, hPrev1', hSl1', hWid1', hScV1⟩ := hOne
    have hRefAtL : ∀ k (hk : k < l.length), l[k].ref = k + 1 := fun k hk => by
      obtain ⟨sc, hs, hr⟩ := hRefsL k hk; rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hs; exact hs ▸ hr
    have hFindLt : ∀ k, 1 ≤ k → k < r → (l ++ [res.1]).find? (fun s => s.ref == k) = l.find? (fun s => s.ref == k) := fun k _ hlt => by
      rw [List.find?_append]; cases hF : l.find? (fun s => s.ref == k) with
      | some sc => rfl
      | none => simp [hScV1.ref_eq, beq_false_of_ne (Nat.ne_of_gt hlt)]
    have hFindR : (l ++ [res.1]).find? (fun s => s.ref == r) = some res.1 := by
      rw [List.find?_append, List.find?_eq_none.mpr fun sc hsc => by
        obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hsc; have := hRefAtL k hk; rw [hLen, ← hiEq.1] at hk; simp_bool; dsimp [LoopRef, r] at *; omega]
      simp [hScV1.ref_eq]
    refine ⟨le_trans hNxtGe hNxt1, by simp [hLen], fun k hk => if hlt : k < l.length then by
        rw [List.getElem?_append_left hlt]; exact hRefsL k hlt
      else by
        have hkEq : k = l.length := by simp at hk; omega
        rw [hkEq, List.getElem?_append_right le_rfl]
        exact ⟨res.1, by simp only [Nat.sub_self, List.getElem?_cons_zero]; rfl, by rw [hScV1.ref_eq]; dsimp [r]; rw [hiEq.1, ← hLen]⟩,
      by rw [List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
         exact List.nodup_append.mpr ⟨hNdL, hSemNd1, fun x hx y hy heq => by
           subst heq; obtain ⟨sc, hsc, hxv⟩ := List.mem_flatMap.mp hx
           have := (hRngL sc hsc x hxv).2; have := (hSemRng1 x hy).1; omega⟩,
      fun sc hsc v hvM => (List.mem_append.mp hsc).elim
        (fun hL => ⟨(hRngL sc hL v hvM).1, Nat.lt_of_lt_of_le (hRngL sc hL v hvM).2 hNxt1⟩)
        (fun hS => by simp only [List.mem_singleton] at hS; subst sc; exact ⟨le_trans hNxtGe (hSemRng1 v hvM).1, (hSemRng1 v hvM).2⟩),
      hPrev1', fun v => (hSl1' v).trans (hSlL v), fun k hk1 hkLe => ?_⟩
    simp only [List.length_append, List.length_singleton] at hkLe
    by_cases hlt : k < r
    · obtain ⟨sak, sfik, scik, hSak, hSfik, hScik, hScVk⟩ := hScL k hk1 (by dsimp [LoopRef, r] at *; omega)
      exact ⟨sak, sfik, scik, hSak, hSfik, (hFindLt k hk1 hlt).trans hScik,
        hScVk.of_widen ha hk1 (Nat.lt_trans hlt hrLt) hSl1' (fun v bf2 d fi2 hF2 hG2 => Or.inl (hWid1' v bf2 d fi2 hF2 hG2))⟩
    · obtain rfl : k = r := by dsimp [LoopRef, r] at *; omega
      exact ⟨sa, sfi, res.1, hSa, hSfi, hFindR, hScV1⟩
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := hFold
  exact ⟨h1, h2, h3, h4, h5, h6, h7, fun r hr1 hrLt => h8 r hr1 (by unfold LoopNest.size at hrLt ⊢; omega)⟩

end Slinky.Builder
