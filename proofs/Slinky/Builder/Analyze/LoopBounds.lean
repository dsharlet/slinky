/-
Multi-loop analysis, buffer node initialization, and top-level analyzePipeline_valid / analyze_mono_reqBox.
-/

module

public import Slinky.Builder.Analyze.SingleLoop

@[expose] public section

namespace Slinky.Builder

/-! ### Section 3b: Multi-Loop Analysis, Buffer Nodes, & Top-Level Stage 2 Theorems -/

theorem boxHasNoBufSyms_imp {bufSyms : List Var} {box : BoxExpr}
    (h : boxHasNoBufSyms bufSyms box = true) :
    ∀ iv ∈ box,
      (∀ e, iv.min = some e → exprHasNoBufField e = true → ∀ v, exprMentionsVar v e = true → v ∉ bufSyms) ∧
      (∀ e, iv.max = some e → exprHasNoBufField e = true → ∀ v, exprMentionsVar v e = true → v ∉ bufSyms) := by
  intro iv hiv
  have h1 := List.all_eq_true.mp h iv hiv; simp only [intervalHasNoBufSyms, Bool.and_eq_true] at h1
  exact ⟨fun e he hnb v hvm => exprHasNoBufSyms_imp hnb (by rw [he] at h1; exact h1.1) hvm,
         fun e he hnb v hvm => exprHasNoBufSyms_imp hnb (by rw [he] at h1; exact h1.2) hvm⟩

/-- Helper: lookup in a list of `ScopeAnalysis` whose `k`-th element has `ref = k + 1`. -/
theorem findScope?_eq_getElem? {scopes : List ScopeAnalysis}
    (hRef : ∀ k < scopes.length, ∃ sa, scopes[k]? = some sa ∧ sa.ref = k + 1)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLe : r ≤ scopes.length) :
    scopes.find? (fun sa => sa.ref == r) = scopes[r - 1]? := by
  have hnd : (scopes.map (·.ref)).Nodup := List.nodup_iff_injective_getElem.mpr fun ⟨i, hi⟩ ⟨j, hj⟩ heq => by
    have hi' : i < scopes.length := by simpa using hi
    have hj' : j < scopes.length := by simpa using hj
    obtain ⟨si, hsi, hri⟩ := hRef i hi'; obtain ⟨sj, hsj, hrj⟩ := hRef j hj'
    simp only [List.getElem?_eq_getElem hi', Option.some.injEq] at hsi
    simp only [List.getElem?_eq_getElem hj', Option.some.injEq] at hsj
    simp only [List.getElem_map, hsi, hsj, hri, hrj] at heq; exact Fin.ext (Nat.succ.inj heq)
  obtain ⟨sa, hget, href⟩ := hRef (r - 1) (Nat.sub_lt_left_of_lt_add hr1 (Nat.add_comm _ 1 ▸ Nat.lt_succ_of_le hrLe))
  rw [hget, list_find?_eq_some_of_nodup_key hnd]
  exact ⟨List.mem_of_getElem? hget, href.trans (Nat.sub_add_cancel hr1)⟩

/-- Helper: `LoopNest.get? r = spec.loops.loops[r - 1]?` for `r ≥ 1`. -/
theorem loopNest_get?_eq {nest : LoopNest} {r : LoopRef} (hr1 : 1 ≤ r) :
    nest.get? r = nest.loops[r - 1]? := by
  simp [LoopNest.get?, beq_false_of_ne (Nat.ne_of_gt hr1)]

section LoopFoldHelpers
variable {spec : PipelineSpec} {sched : ResolvedSchedule} {sanFuncs : List SanitizedFunc}
  {rootBounds : List (Var × BoxExpr)} {sanLoops : List (Expr × Expr)}

private abbrev parBoundsOf (spec : PipelineSpec) (rootBounds : List (Var × BoxExpr)) (sc : List ScopeAnalysis) (r : LoopRef) :=
  if spec.loops.parentOf r == 0 then rootBounds else ((sc.find? (fun s => s.ref == spec.loops.parentOf r)).map (·.bounds)).getD []

private abbrev ScopeRefIdx (sc : List ScopeAnalysis) : Prop := ∀ k < sc.length, ∃ sa, sc[k]? = some sa ∧ sa.ref = k + 1

private abbrev BoundsCompleteAt (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer)
    (r : LoopRef) (bounds : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc bounds b.sym = some box ∧ box.length = b.dims.length ∧
    BoxSafe (OkVarAtScope spec sched san r) box ∧ (b.sym ∉ spec.inputs → isBoundedBox box = true)

private abbrev LoopEntryAt (spec : PipelineSpec) (rootBounds : List (Var × BoxExpr)) (sanLoops : List (Expr × Expr))
    (P : LoopRef → List (Var × BoxExpr) → Prop) (Q : LoopRef → Expr → Expr → List (Var × BoxExpr) → ScopeAnalysis → Prop)
    (sc : List ScopeAnalysis) (r : LoopRef) : Prop :=
  ∃ sa p node, sc.find? (fun s => s.ref == r) = some sa ∧ sanLoops[r - 1]? = some p ∧ spec.loops.get? r = some node ∧
    P r sa.bounds ∧ Q r p.1 p.2 (parBoundsOf spec rootBounds sc r) sa

private theorem analyzeAllLoops_ind
    {P : LoopRef → List (Var × BoxExpr) → Prop}
    {Q : LoopRef → Expr → Expr → List (Var × BoxExpr) → ScopeAnalysis → Prop} {scopes : List ScopeAnalysis}
    (hv : ResolvedValid spec sched) (hLenLoops : sanLoops.length = spec.loops.loops.length) (hRoot : P 0 rootBounds)
    (hStep : ∀ (r : LoopRef) (step mw : Expr) (node : LoopNode) (parBounds : List (Var × BoxExpr)) (sa : ScopeAnalysis),
      1 ≤ r → r < spec.loops.size → sanLoops[r - 1]? = some (step, mw) → spec.loops.loops[r - 1]? = some node →
      P (spec.loops.parentOf r) parBounds → analyzeOneLoop spec sched sanFuncs r step mw parBounds = .ok sa →
      sa.ref = r ∧ P r sa.bounds ∧ Q r step mw parBounds sa)
    (hRun : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops = .ok scopes) :
    scopes.length = spec.loops.loops.length ∧ ScopeRefIdx scopes ∧
    ∀ r, 1 ≤ r → r < spec.loops.size → LoopEntryAt spec rootBounds sanLoops P Q scopes r := by
  let Inv (done : List ((Expr × Expr) × Nat)) (sc : List ScopeAnalysis) : Prop :=
    sc.length = done.length ∧ ScopeRefIdx sc ∧ ∀ r, 1 ≤ r → r ≤ sc.length → LoopEntryAt spec rootBounds sanLoops P Q sc r
  have hInv : Inv sanLoops.zipIdx scopes := by
    refine foldlM_except_inv (P := Inv) sanLoops.zipIdx [] scopes
      ⟨rfl, by simp [ScopeRefIdx], fun r _ h2 => by simp at h2; omega⟩ ?_ hRun
    intro done ⟨⟨step, mw⟩, i⟩ rem sc0 sc1 hSplit ⟨hLen0, hRef0, hAll0⟩ hSt
    have hIdxLt : done.length < sanLoops.length := by have := congrArg List.length hSplit; simp at this; omega
    have hItem : sanLoops.zipIdx[done.length]? = some ((step, mw), i) := by rw [hSplit]; simp
    simp only [List.getElem?_zipIdx, List.getElem?_eq_getElem hIdxLt, Nat.zero_add, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hItem
    rcases hItem with ⟨hPairEq, rfl⟩
    have hr1 : 1 ≤ done.length + 1 := Nat.succ_pos _; have hrLt : done.length + 1 < spec.loops.size := (by unfold LoopNest.size; omega)
    have hSanGet : sanLoops[done.length]? = some (step, mw) := by rw [List.getElem?_eq_getElem hIdxLt, hPairEq]
    have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
    simp only [bind, Except.bind] at hSt
    obtain ⟨parBounds, hPB, hPPar, hSt'⟩ : ∃ parBounds, parBounds = parBoundsOf spec rootBounds sc0 (done.length + 1) ∧
        P (spec.loops.parentOf (done.length + 1)) parBounds ∧
        ((analyzeOneLoop spec sched sanFuncs (done.length + 1) step mw parBounds).bind fun sa => .ok (sc0 ++ [sa])) = .ok sc1 := by
      by_cases hp0 : spec.loops.parentOf (done.length + 1) = 0
      · simp only [hp0, beq_self_eq_true, ↓reduceIte] at hSt; exact ⟨rootBounds, by simp [parBoundsOf, hp0], hp0 ▸ hRoot, hSt⟩
      · have hpne := beq_false_of_ne hp0; simp only [hpne, Bool.false_eq_true, ↓reduceIte] at hSt
        cases hFP : sc0.find? (fun s => s.ref == spec.loops.parentOf (done.length + 1)) with
        | none => simp [hFP] at hSt
        | some saP =>
          obtain ⟨_, _, _, hFP', _, _, hPP, _⟩ := hAll0 _ (Nat.pos_of_ne_zero hp0) (Nat.le_of_lt_succ (hLen0 ▸ hParLt))
          cases hFP.symm.trans hFP'; simp only [hFP] at hSt; exact ⟨saP.bounds, by simp [parBoundsOf, hpne, hFP], hPP, hSt⟩
    cases hOne : analyzeOneLoop spec sched sanFuncs (done.length + 1) step mw parBounds with | error _ => simp [hOne, Except.bind] at hSt' | ok saNew =>
      simp only [hOne, Except.bind, Except.ok.injEq] at hSt'; subst hSt'
      obtain ⟨hRefN, hPN, hQN⟩ := hStep (done.length + 1) step mw spec.loops.loops[done.length] parBounds saNew
        hr1 hrLt (by simp [hSanGet]) (by simp [List.getElem?_eq_getElem (show done.length < spec.loops.loops.length by omega)]) hPPar hOne
      have hRef1 : ScopeRefIdx (sc0 ++ [saNew]) := fun k hk => by
        simp only [List.length_append, List.length_singleton] at hk
        by_cases hkl : k < sc0.length
        · rw [List.getElem?_append_left hkl]; exact hRef0 k hkl
        · obtain rfl : k = sc0.length := by omega
          exact ⟨saNew, by simp, by rw [hRefN, hLen0]⟩
      have hFindPres : ∀ q : Nat, 1 ≤ q → q ≤ sc0.length →
          (sc0 ++ [saNew]).find? (fun s => s.ref == q) = sc0.find? (fun s => s.ref == q) := fun q hq1 hqLe => by
        rw [findScope?_eq_getElem? hRef1 hq1 (by simp only [List.length_append, List.length_singleton]; exact Nat.le_succ_of_le hqLe),
          findScope?_eq_getElem? hRef0 hq1 hqLe, List.getElem?_append_left (Nat.sub_lt_left_of_lt_add hq1 (Nat.add_comm _ 1 ▸ Nat.lt_succ_of_le hqLe))]
      have hParPres : ∀ q : Nat, 1 ≤ q → q ≤ sc0.length + 1 →
          parBoundsOf spec rootBounds (sc0 ++ [saNew]) q = parBoundsOf spec rootBounds sc0 q := fun q hq1 hqLe => by
        have hParQLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hq1) (by unfold LoopNest.size; exact Nat.lt_succ_of_le (Nat.le_trans hqLe (by omega)))
        unfold parBoundsOf; by_cases hp0 : spec.loops.parentOf q = 0
        · simp [hp0]
        · simp only [beq_false_of_ne hp0, Bool.false_eq_true, ↓reduceIte]
          exact congrArg (fun o => (o.map (·.bounds)).getD []) (hFindPres _ (Nat.pos_of_ne_zero hp0) (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hParQLt hqLe)))
      refine ⟨by simp [hLen0], hRef1, fun q hq1 hqLe => ?_⟩
      simp only [List.length_append, List.length_singleton] at hqLe
      by_cases hqOld : q ≤ sc0.length
      · obtain ⟨saQ, pQ, ndQ, hFQ, hSanQ, hNdQ, hPQ, hQQ⟩ := hAll0 q hq1 hqOld
        exact ⟨saQ, pQ, ndQ, by rw [hFindPres q hq1 hqOld]; exact hFQ, hSanQ, hNdQ, hPQ, by rw [hParPres q hq1 (Nat.le_succ_of_le hqOld)]; exact hQQ⟩
      · obtain rfl : q = done.length + 1 := (Nat.le_antisymm hqLe (Nat.gt_of_not_le hqOld)).trans (by rw [hLen0])
        exact ⟨saNew, (step, mw), spec.loops.loops[done.length],
          by rw [findScope?_eq_getElem? hRef1 hr1 (by simp [hLen0])]; simp [hLen0], by simp [hSanGet],
          by rw [loopNest_get?_eq hr1]; simp [List.getElem?_eq_getElem (show done.length < spec.loops.loops.length by omega)],
          hPN, by rw [hParPres _ hr1 (by simp [hLen0]), ← hPB]; exact hQN⟩
  have hLenExact : scopes.length = spec.loops.loops.length := by simpa [hLenLoops] using hInv.1
  exact ⟨hLenExact, hInv.2.1, fun r hr1 hrLt => hInv.2.2 r hr1 (by unfold LoopNest.size at hrLt; exact hLenExact ▸ Nat.le_of_lt_succ hrLt)⟩
end LoopFoldHelpers

/-- Certification of `analyzeAllLoops` over `sanLoops.zipIdx` using `TreeWellFormed.parent_lt`. -/
theorem analyzeAllLoops_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {rootBounds : List (Var × BoxExpr)} {sanLoops : List (Expr × Expr)}
    {scopes : List ScopeAnalysis}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hLenLoops : sanLoops.length = spec.loops.loops.length)
    (hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
      sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
      ExprSafe (OkVarAtScope spec sched san 0) p.1 ∧
      ExprSafe (OkVarAtScope spec sched san 0) p.2)
    (hRootComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc rootBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san 0) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hRun : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops = .ok scopes) :
    scopes.length = spec.loops.loops.length ∧
    (∀ k < scopes.length, ∃ sa, scopes[k]? = some sa ∧ sa.ref = k + 1) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size →
      ∃ sa p node, scopes.find? (fun s => s.ref == r) = some sa ∧
        sanLoops[r - 1]? = some p ∧ spec.loops.get? r = some node ∧
        sa.ref = r ∧ sa.loopVar = sched.loopVar r ∧ sa.step = p.1 ∧ sa.maxWorkers = p.2 ∧
        IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) sa.loopBounds ∧
        isBoundedInterval sa.loopBounds = true ∧
        (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc sa.bounds b.sym = some box ∧
          box.length = b.dims.length ∧
          BoxSafe (OkVarAtScope spec sched san r) box ∧
          (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
        (let parBounds := if spec.loops.parentOf r == 0 then rootBounds
            else ((scopes.find? (fun s => s.ref == spec.loops.parentOf r)).map (·.bounds)).getD [];
          (∀ buf dim, (buf, dim) ∈ sched.loopCrops r →
            ∀ parBox piv, getBoxAssoc parBounds buf = some parBox → parBox[dim]? = some piv →
              ∀ fnEnv env lbLo lbHi,
                evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
                ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                  OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
          (∀ b ∈ spec.buffers, ∀ parBox curBox,
            getBoxAssoc parBounds b.sym = some parBox →
            getBoxAssoc sa.bounds b.sym = some curBox →
            (b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox) ∧
            (∀ dim, (b.sym, dim) ∈ sched.loopCrops r →
              ∃ piv, parBox[dim]? = some piv ∧
                let tile : IntervalExpr :=
                  ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
                curBox = parBox.set dim (IntervalExpr.intersect piv tile)) ∧
            ((∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              (b.sym ∈ spec.outputs ∨
                ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (sched.computeAt f.id)) →
              curBox = parBox) ∧
            (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
              (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (sched.computeAt f.id) →
                ∀ sg ∈ sanFuncs, sg.orig.id ∈ sched.loopFuncs r →
                  ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc sa.bounds o.buffer) = some outBoxes →
                    (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                      let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                      rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                      ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                        ∃ eRaw ePar, evalPureBox fnEnv env rawIn = .ok eRaw ∧
                          evalPureBox fnEnv env parBox = .ok ePar ∧
                          ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox ePar c →
                            MathBuf.CoordInOptBox eCur c) ∧
                    (∀ copyOp o ob padInp,
                      sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                      sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                      ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
                        ∃ ePad ePar, evalPureBox fnEnv env (ob.take b.dims.length) = .ok ePad ∧
                          evalPureBox fnEnv env parBox = .ok ePar ∧
                          ∀ c : Coord, MathBuf.CoordInOptBox ePad c → MathBuf.CoordInOptBox ePar c →
                            MathBuf.CoordInOptBox eCur c)) ∧
            (b.sym ∉ spec.outputs → (∀ dim, (b.sym, dim) ∉ sched.loopCrops r) →
              (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
              curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr)))) := by
  obtain ⟨hLen, hRef, hAll⟩ := analyzeAllLoops_ind (P := BoundsCompleteAt spec sched san) hv hLenLoops hRootComplete
    (fun r step mw node parBounds sa hr1 hrLt hSanG hNdG hParComp hOne =>
      let h := analyzeOneLoop_props hv hwf hInit hsfr hr1 hrLt (hLoopsSafe (r - 1) (step, mw) node hSanG hNdG).1 hParComp hOne
      ⟨h.1, h.2.2.2.2.2.2.2.1, h⟩) hRun
  exact ⟨hLen, hRef, fun r hr1 hrLt =>
    let ⟨sa, p, node, hF, hS, hN, _, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := hAll r hr1 hrLt
    ⟨sa, p, node, hF, hS, hN, h1, h2, h3, h4, h5, h6, h8, h7, h9⟩⟩

/-- Unified monotonicity of `analyzeAllLoops` at any ancestor scope of `target` in `curEnv`:
    (1) For every analyzed loop `sa` with `Ancestor sa.ref target`, all non-constant `sa.bounds`
        satisfy `BoxDimSub fnEnv curEnv box (reqBox b.sym)`.
    (2) For every analyzed loop `sa` with `Ancestor (parentOf sa.ref) target` (note: does NOT
        require `curEnv (loopVar sa.ref)` to be bound!), `sa.loopBounds` evaluates cleanly in
        `curEnv` to `.ok (some lo, some hi)`. -/
theorem analyzeAllLoops_mono {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {rootBounds : List (Var × BoxExpr)} {sanLoops : List (Expr × Expr)}
    {scopes : List ScopeAnalysis}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hLenLoops : sanLoops.length = spec.loops.loops.length)
    (hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode),
      sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
      ExprSafe (OkVarAtScope spec sched san 0) p.1 ∧
      ExprSafe (OkVarAtScope spec sched san 0) p.2)
    (hStepsEval : ∀ (i : Nat) (p : Expr × Expr), sanLoops[i]? = some p → ∃ sVal : Int, evalPureInt fnEnv sanEnv p.1 = .ok sVal)
    (hRootComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc rootBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san 0) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hRootSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc rootBounds b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym))
    {target : LoopRef} (_hTargetLt : target < spec.loops.size)
    (hAncBound : ∀ a, 1 ≤ a → spec.loops.Ancestor a target → ∃ v : Int, curEnv (sched.loopVar a) = some (.int v))
    (hRun : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops = .ok scopes) :
    (∀ sa ∈ scopes, spec.loops.Ancestor sa.ref target →
      ∀ b ∈ spec.buffers, b.constant.isNone = true →
        ∀ box, getBoxAssoc sa.bounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym)) ∧
    (∀ sa ∈ scopes, spec.loops.Ancestor (spec.loops.parentOf sa.ref) target →
      ∃ lo hi, evalPureInterval fnEnv curEnv sa.loopBounds = .ok (some lo, some hi)) := by
  let PM (r : LoopRef) (bounds : List (Var × BoxExpr)) : Prop :=
    BoundsCompleteAt spec sched san r bounds ∧
    (spec.loops.Ancestor r target → ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc bounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym))
  obtain ⟨hLen, hRef, hAll⟩ := analyzeAllLoops_ind (P := PM)
    (Q := fun r _ _ _ sa => spec.loops.Ancestor (spec.loops.parentOf r) target →
      ∃ lo hi, evalPureInterval fnEnv curEnv sa.loopBounds = .ok (some lo, some hi))
    hv hLenLoops ⟨hRootComplete, fun _ b hb hnc box hget => by
      obtain ⟨bx, hbx, _, hSf, _⟩ := hRootComplete b hb; rw [hget, Option.some.injEq] at hbx; subst hbx
      exact boxDimSub_agreeOn hSf (fun v hv0 => (hAgree0 v hv0).symm) (hRootSub b hb hnc box hget)⟩
    (fun r step mw node parBounds sa hr1 hrLt hSanG hNdG ⟨hParComp, hParSub⟩ hOne =>
      let hStepSafe := (hLoopsSafe (r - 1) (step, mw) node hSanG hNdG).1
      let hOneP := analyzeOneLoop_props hv hwf hInit hsfr hr1 hrLt hStepSafe hParComp hOne
      ⟨hOneP.1, ⟨hOneP.2.2.2.2.2.2.2.1, fun hAncT =>
        analyzeOneLoop_bounds_mono hv hwf hExt hInit hsfr hEv hSound hAgree0 hReq
          hr1 hrLt hStepSafe (hStepsEval (r - 1) (step, mw) hSanG) (hAncBound r hr1 hAncT) hParComp
          (hParSub ((LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)).trans hAncT)) hOne⟩,
       fun hParAnc => analyzeOneLoop_loopBounds_eval hv hr1 hrLt hParComp (hParSub hParAnc) hOne⟩) hRun
  have hOfMem : ∀ sa ∈ scopes, PM sa.ref sa.bounds ∧ (spec.loops.Ancestor (spec.loops.parentOf sa.ref) target →
      ∃ lo hi, evalPureInterval fnEnv curEnv sa.loopBounds = .ok (some lo, some hi)) := fun sa hsa => by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsa; obtain ⟨_, hget, href⟩ := hRef k hk
    rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hget; subst hget
    have hr1 : 1 ≤ sa.ref := href ▸ Nat.succ_pos k
    obtain ⟨_, _, _, hF', _, _, hPM, hLB⟩ := hAll sa.ref hr1 (by unfold LoopNest.size; rw [href, ← hLen]; exact Nat.succ_lt_succ hk)
    rw [findScope?_eq_getElem? hRef hr1 (href ▸ hk), href] at hF'
    cases hF'.symm.trans (by simpa [hgk] using List.getElem?_eq_getElem hk); exact ⟨hPM, hLB⟩
  exact ⟨fun sa hsa hAnc => (hOfMem sa hsa).1.2 hAnc, fun sa hsa hParAnc => (hOfMem sa hsa).2 hParAnc⟩

/-- Certification of `buildBufferNodesAux` by structural induction over `bufs`. -/
theorem buildBufferNodesAux_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {rootBounds : List (Var × BoxExpr)} {scopes : List ScopeAnalysis}
    {elemSizes : List (Var × Expr)}
    (hv : ResolvedValid spec sched)
    (hScopeComplete : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
      ∃ box, (if r == 0 then getBoxAssoc rootBounds b.sym
              else (scopes.find? (fun sa => sa.ref == r)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some box)
    (hElemProps : ∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.sym ∉ spec.outputs →
      b.constant.isNone = true →
      ∃ sz, elemSizes.find? (fun p => p.1 == b.sym) = some (b.sym, sz) ∧
        ExprSafe (OkVarAtScope spec sched san 0) sz ∧
        ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
          san.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          evalPureInt fnEnv curEnv sz = evalPureInt fnEnv rootEnv b.elemSize) :
    ∀ {bufs : List BufferExpr} {nextId finalId : Nat} {nodes : List BufferNode},
      (∀ b ∈ bufs, b ∈ spec.buffers) →
      (bufs.map (·.sym)).Nodup →
      buildBufferNodesAux spec sched rootBounds scopes elemSizes nextId bufs = .ok (nodes, finalId) →
      nextId ≤ finalId ∧
      nodes.map (·.sym) = bufs.map (·.sym) ∧
      (nodes.filterMap (·.uncroppedSym)).Nodup ∧
      (∀ n ∈ nodes, ∀ u, n.uncroppedSym = some u → nextId ≤ u.id ∧ u.id < finalId) ∧
      (∀ b ∈ bufs, ∃ n, nodes.find? (fun x => x.sym == b.sym) = some n ∧
        n.sym = b.sym ∧ n.expr = b ∧
        n.isInput = decide (b.sym ∈ spec.inputs) ∧
        n.isOutput = decide (b.sym ∈ spec.outputs) ∧
        n.isConstant = b.constant.isSome ∧
        n.storeAt = sched.storeAt b.sym ∧
        (if n.storeAt == 0 then getBoxAssoc rootBounds b.sym
         else (scopes.find? (fun sa => sa.ref == n.storeAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some n.allocBounds ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → ExprSafe (OkVarAtScope spec sched san 0) n.elemSize) ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
          ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
            san.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
            evalPureInt fnEnv curEnv n.elemSize = evalPureInt fnEnv rootEnv b.elemSize) ∧
        (n.needsUncropped = true ↔
          b.sym ∉ spec.inputs ∧ b.sym ∉ spec.outputs ∧ b.constant.isNone = true ∧
          ∃ f, spec.findProducer? b.sym = some f ∧ sched.computeAt f.id ≠ n.storeAt) ∧
        n.uncroppedSym.isSome = n.needsUncropped)
  | [], nextId, finalId, nodes, _, _, h => by
    simp only [buildBufferNodesAux, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    exact ⟨Nat.le_refl _, rfl, List.nodup_nil, by simp, by simp⟩
  | b :: rest, nextId, finalId, nodes, hBufs, hNd, h => by
    simp only [List.map_cons, List.nodup_cons] at hNd; obtain ⟨hNotInRest, hNdRest⟩ := hNd
    have hbMem : b ∈ spec.buffers := hBufs b List.mem_cons_self
    unfold buildBufferNodesAux at h; dsimp only at h
    set isIn := decide (b.sym ∈ spec.inputs); set isOut := decide (b.sym ∈ spec.outputs)
    set isConst := b.constant.isSome; set sAt := sched.storeAt b.sym
    set elemSz : Expr := match b.constant with
      | some cb => .const cb.elemSize
      | none => match elemSizes.find? (fun p => p.1 == b.sym) with | some (_, e) => e | none => b.elemSize
    set needsUnc := if (isIn || isOut || isConst) then false
      else match spec.findProducer? b.sym with | some f => sched.computeAt f.id != sAt | none => false
    let pair : Option Var × Nat := if needsUnc then (some ⟨nextId⟩, nextId + 1) else (none, nextId)
    let mkNd (a : BoxExpr) : BufferNode := ⟨b.sym, b, elemSz, isIn, isOut, isConst, sAt, a, needsUnc, pair.1⟩
    obtain ⟨allocB, restNodes, hAllocEq, hRec, rfl⟩ : ∃ allocB restNodes,
        (if sAt == 0 then getBoxAssoc rootBounds b.sym
         else (scopes.find? (fun sa => sa.ref == sAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym)) = some allocB ∧
        buildBufferNodesAux spec sched rootBounds scopes elemSizes pair.2 rest = .ok (restNodes, finalId) ∧
        nodes = mkNd allocB :: restNodes := by
      have hEnd : ∀ allocB,
          (Except.bind (buildBufferNodesAux spec sched rootBounds scopes elemSizes pair.2 rest) fun v =>
            Except.ok (mkNd allocB :: v.1, v.2)) = Except.ok (nodes, finalId) →
          ∃ restNodes, buildBufferNodesAux spec sched rootBounds scopes elemSizes pair.2 rest = .ok (restNodes, finalId) ∧
            nodes = mkNd allocB :: restNodes := by
        intro _ hM; peel_monad at hM; obtain ⟨⟨rn, _⟩, hR, rfl, rfl⟩ := hM; exact ⟨rn, hR, rfl⟩
      cases hs : (sAt == 0) <;> simp only [hs, Bool.false_eq_true, ↓reduceIte] at h ⊢
      · cases hg : (scopes.find? (fun sa => sa.ref == sAt)).bind (fun sa => getBoxAssoc sa.bounds b.sym) with
        | none => simp [hg, bind, Except.bind] at h
        | some sb => simp only [hg, bind] at h; exact let ⟨rn, hR, hN⟩ := hEnd sb h; ⟨sb, rn, rfl, hR, hN⟩
      · cases hg : getBoxAssoc rootBounds b.sym with
        | none => simp [hg, bind, Except.bind] at h
        | some rb => simp only [hg, bind] at h; exact let ⟨rn, hR, hN⟩ := hEnd rb h; ⟨rb, rn, rfl, hR, hN⟩
    have hLeStep : nextId ≤ pair.2 := by cases hnu : needsUnc <;> simp [pair, hnu]
    obtain ⟨hLeR, hMapR, hUncNdR, hUncRangeR, hNodesR⟩ :=
      buildBufferNodesAux_props hv hScopeComplete hElemProps (fun x hx => hBufs x (List.mem_cons_of_mem _ hx)) hNdRest hRec
    have hUncNd : ((mkNd allocB :: restNodes).filterMap (·.uncroppedSym)).Nodup := by
      cases hnu : needsUnc
      · simpa [mkNd, pair, hnu] using hUncNdR
      · simp only [List.filterMap_cons, mkNd, pair, hnu, ↓reduceIte, List.nodup_cons]
        exact ⟨fun hm => let ⟨n', hn', hu'⟩ := List.mem_filterMap.mp hm; by have := (hUncRangeR n' hn' ⟨nextId⟩ hu').1; simp [pair, hnu] at this, hUncNdR⟩
    refine ⟨Nat.le_trans hLeStep hLeR, by simp [mkNd, hMapR], hUncNd, fun n hn u hu => ?_, fun x hx => ?_⟩
    · rcases List.mem_cons.mp hn with rfl | hnr
      · cases hnu : needsUnc <;> simp [mkNd, pair, hnu] at hu
        subst hu; simp only [pair, hnu, ↓reduceIte] at hLeR; exact ⟨Nat.le_refl _, hLeR⟩
      · exact ⟨Nat.le_trans hLeStep (hUncRangeR n hnr u hu).1, (hUncRangeR n hnr u hu).2⟩
    · rcases List.mem_cons.mp hx with hxb | hxr
      · subst x
        refine ⟨mkNd allocB, by simp [mkNd], rfl, rfl, rfl, rfl, rfl, rfl, hAllocEq, ?_, ?_, ?_, by cases hnu : needsUnc <;> simp [mkNd, pair, hnu]⟩
        · intro hni hno; cases hcb : b.constant with
          | some cb => simp [mkNd, elemSz, hcb]; exact exprSafe_const _ _
          | none => obtain ⟨sz, hFS, hSf, _⟩ := hElemProps b hbMem hni hno (by simp [hcb]); simp [mkNd, elemSz, hcb, hFS, hSf]
        · intro hni hno hnc _ _ _ _ hS; cases hcb : b.constant with
          | some cb => simp [hcb] at hnc
          | none => obtain ⟨sz, hFS, _, hEv⟩ := hElemProps b hbMem hni hno hnc; simp only [mkNd, elemSz, hcb, hFS]; exact hEv hS
        · dsimp only [mkNd, needsUnc]
          cases hcb : b.constant <;> cases hfp : spec.findProducer? b.sym <;>
            by_cases hi : b.sym ∈ spec.inputs <;> by_cases ho : b.sym ∈ spec.outputs <;>
            simp [isIn, isOut, isConst, hcb, hi, ho, bne_iff_ne]
      · obtain ⟨n, hFN, restP⟩ := hNodesR x hxr
        exact ⟨n, by simp [mkNd, beq_false_of_ne fun heq => hNotInRest (List.mem_map.mpr ⟨x, hxr, heq.symm⟩), hFN], restP⟩

/-! ### Private Helpers for Top-Level Stage 2 Theorems -/

section PipelineHelpers

private abbrev NoBufFuncsOk (bufSyms : List Var) (sfs : List SanitizedFunc) : Prop :=
  (sfs.all fun sf => sf.inputs.all (fun sinp => boxHasNoBufSyms bufSyms sinp.bounds && boxHasNoBufSyms bufSyms sinp.inputCrop &&
    boxHasNoBufSyms bufSyms sinp.outputCrop && optExprListHasNoBufSyms bufSyms sinp.outputSlice) && exprListHasNoBufSyms bufSyms sf.scalars) = true

section LiftSafe
variable {spec : PipelineSpec} {sched : ResolvedSchedule} {sanA san3 : Sanitizer} {extPrev : List Var}
  (hwf3 : san3.WellFormed) (hInit3 : san3.initVarId = sched.nextVarId) (hExt : sanA.Extends san3)
include hwf3 hInit3 hExt

private abbrev SanVarOk (sched : ResolvedSchedule) (sanA : Sanitizer) (extPrev : List Var) (v : Var) : Prop :=
  v.id < sanA.nextVarId ∧ v ∉ extPrev ∧ (v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ sanA.replacements)

private theorem liftVarOk {v : Var} (h : SanVarOk sched sanA extPrev v) (hnb : v ∉ spec.buffers.map (·.sym)) :
    OkVarAtScope spec sched san3 0 v :=
  okVarAtScope_of_sanitized hwf3 hInit3 (Nat.lt_of_lt_of_le h.1 hExt.next_le) hnb (h.2.2.imp id fun ⟨r, hr⟩ => ⟨r, hExt.repl_sub _ hr⟩)

private theorem liftExprSafe {e : Expr} (hPure : isPureExpr e = true) (hNoF : exprHasNoBufField e = true)
    (hVars : ∀ v, exprMentionsVar v e = true → SanVarOk sched sanA extPrev v)
    (hNoBuf : exprHasNoBufSyms (spec.buffers.map (·.sym)) e = true) : ExprSafe (OkVarAtScope spec sched san3 0) e :=
  ⟨hPure, hNoF, fun v hvm => liftVarOk hwf3 hInit3 hExt (hVars v hvm) (exprHasNoBufSyms_imp hNoF hNoBuf hvm)⟩

private theorem liftBoxSafe {box : BoxExpr} (hBox : BoxSafe (SanVarOk sched sanA extPrev) box)
    (hNoBuf : boxHasNoBufSyms (spec.buffers.map (·.sym)) box = true) : BoxSafe (OkVarAtScope spec sched san3 0) box := fun iv hiv => by
  have hnb := List.all_eq_true.mp hNoBuf iv hiv; simp only [intervalHasNoBufSyms, Bool.and_eq_true] at hnb
  exact ⟨fun e he => let ⟨hp, hnf, hvs⟩ := (hBox iv hiv).1 e he; liftExprSafe hwf3 hInit3 hExt hp hnf hvs (by rw [he] at hnb; exact hnb.1),
         fun e he => let ⟨hp, hnf, hvs⟩ := (hBox iv hiv).2 e he; liftExprSafe hwf3 hInit3 hExt hp hnf hvs (by rw [he] at hnb; exact hnb.2)⟩

private theorem liftExprListSafe {xs : List Expr} (hPure : isPureExprList xs = true) (hNoF : exprHasNoBufFieldList xs = true)
    (hVars : ∀ v, exprMentionsVarList v xs = true → SanVarOk sched sanA extPrev v)
    (hNoBuf : exprListHasNoBufSyms (spec.buffers.map (·.sym)) xs = true) : ∀ e ∈ xs, ExprSafe (OkVarAtScope spec sched san3 0) e := by
  induction xs with
  | nil => intro _ h; cases h
  | cons x rest ih =>
    simp only [isPureExprList, exprHasNoBufFieldList, Bool.and_eq_true] at hPure hNoF
    simp only [exprListHasNoBufSyms, exprUsesVarPredList, Bool.not_or, Bool.and_eq_true] at hNoBuf
    intro e he; rcases List.mem_cons.mp he with rfl | hr
    · exact liftExprSafe hwf3 hInit3 hExt hPure.1 hNoF.1 (fun v hv => hVars v (by simp [exprMentionsVarList, hv])) hNoBuf.1
    · exact ih hPure.2 hNoF.2 (fun v hv => hVars v (by simp [exprMentionsVarList, hv])) hNoBuf.2 e hr
end LiftSafe

variable {spec : PipelineSpec} {ap : AnalyzedPipeline}

private theorem scopeBoundsAt_imp_parBounds {r : LoopRef} {v : Var} {box : BoxExpr}
    (h : ap.scopeBoundsAt (spec.loops.parentOf r) v = some box) : getBoxAssoc (parBoundsOf spec ap.rootBounds ap.scopes r) v = some box := by
  unfold AnalyzedPipeline.scopeBoundsAt AnalyzedPipeline.findScope? at h; unfold parBoundsOf
  cases h0 : (spec.loops.parentOf r == 0)
  · simp only [h0, Bool.false_eq_true, ↓reduceIte] at h ⊢
    cases hF : ap.scopes.find? (fun s => s.ref == spec.loops.parentOf r) <;> simp_all
  · simpa [h0] using h

private theorem sanFuncsReady_of_props (hNodup : (ap.sanFuncs.map (fun sf => sf.orig.id)).Nodup)
    (hComplete : ∀ f ∈ spec.funcs, ∃ sf, ap.findSanFunc? f.id = some sf ∧ sf.orig = f)
    (hProps : ∀ sf ∈ ap.sanFuncs, SanFuncProps spec ap sf) : SanFuncsReady spec ap.resolved ap.sanitizer ap.sanFuncs :=
  { nodup := hNodup, complete := hComplete, mem_spec := fun sf hsf => (hProps sf hsf).orig_mem
    inputs_len := fun sf hsf => (hProps sf hsf).inputs_len
    inputs_safe := fun sf hsf i sinp inp hgi hgo => let hp := (hProps sf hsf).inputProps i sinp inp hgi hgo
      ⟨hp.orig_eq, hp.bounds_len, hp.inputCrop_len, hp.outputSlice_len, hp.outputSlice_isSome, hp.inputCrop_safe, hp.bounds_safe⟩ }

private theorem build_sanFuncs_props (ap : AnalyzedPipeline) {san1 sanCur : Sanitizer}
    {rawSanFuncs : List SanitizedFunc} {nextId1 : Nat} (hv : ResolvedValid spec ap.resolved)
    (hwf1 : san1.WellFormed) (hInit1 : san1.initVarId = ap.resolved.nextVarId) (hExtSym1 : san1.externalSyms = spec.inputs ++ spec.outputs)
    (hSanFs : sanitizeFuncs spec san1 spec.funcs = .ok (rawSanFuncs, sanCur))
    (hExtC3 : sanCur.Extends ap.sanitizer) (hwf3 : ap.sanitizer.WellFormed)
    (hNoBufFuncs : NoBufFuncsOk (spec.buffers.map (·.sym)) rawSanFuncs)
    (hHoist : allocateHoistedScalars ap.sanitizer.nextVarId rawSanFuncs = (ap.sanFuncs, ap.hoistedScalars, nextId1)) :
    ap.sanitizer.nextVarId ≤ nextId1 ∧ (ap.hoistedScalars.map Prod.fst).Nodup ∧
    (∀ p ∈ ap.hoistedScalars, ap.sanitizer.nextVarId ≤ p.1.id ∧ p.1.id < nextId1 ∧
      ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.2 ∧
      ∃ sf ∈ ap.sanFuncs, (∃ opId origS attrs, sf.orig.kind = .call opId origS attrs) ∧ p.2 ∈ sf.scalars) ∧
    (ap.sanFuncs.map (fun sf => sf.orig.id)).Nodup ∧
    (∀ f ∈ spec.funcs, ∃ sf, ap.findSanFunc? f.id = some sf ∧ sf.orig = f) ∧ (∀ sf ∈ ap.sanFuncs, SanFuncProps spec ap sf) := by
  obtain ⟨_, hExt1C, hLenRawFs, _, hRawFsP⟩ := sanitizeFuncs_props hv hwf1 hInit1 (fun _ h => h) hSanFs
  have hHoistP := allocateHoistedScalars_props ap.sanitizer.nextVarId rawSanFuncs; rw [hHoist] at hHoistP; dsimp only at hHoistP
  obtain ⟨hNext1Le, hLenHoist, hHoistNd, hHoistRange, hHoistGet⟩ := hHoistP
  have hExt13 : san1.Extends ap.sanitizer := hExt1C.trans hExtC3
  have hInit3 : ap.sanitizer.initVarId = ap.resolved.nextVarId := hExt13.init_eq.trans hInit1
  have hExtSym3 : ap.sanitizer.externalSyms = spec.inputs ++ spec.outputs := hExt13.ext_eq.trans hExtSym1
  have hOrigAt : ∀ i (hi : i < ap.sanFuncs.length), ap.sanFuncs[i].orig = spec.funcs[i]'(by omega) := fun i hi =>
    (hHoistGet i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem (by omega))).1.trans
      (hRawFsP i _ _ (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem (by omega))).1
  have hMapId : ap.sanFuncs.map (fun sf => sf.orig.id) = spec.funcs.map (·.id) :=
    List.ext_getElem (by simp [hLenHoist, hLenRawFs]) fun i h1 _ => by simp [hOrigAt i (by simpa using h1)]
  have hNodup : (ap.sanFuncs.map (fun sf => sf.orig.id)).Nodup := hMapId ▸ hv.func_ids_nodup
  refine ⟨hNext1Le, hHoistNd, fun p hp => ?_, hNodup, fun f hf => ?_, fun sf hsf => ?_⟩
  · obtain ⟨h1, h2, sfRaw, hsfRaw, hckRaw, hMemSc⟩ := hHoistRange p hp
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hsfRaw; have hjS : j < ap.sanFuncs.length := by omega
    obtain ⟨hOrigEq, _, hScEq, _⟩ := hHoistGet j ap.sanFuncs[j] sfRaw (List.getElem?_eq_getElem hjS) (by rw [List.getElem?_eq_getElem hj, hgj])
    obtain ⟨_, _, _, ⟨hpL, hnbL, hvsL⟩, _⟩ := hRawFsP j sfRaw spec.funcs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem (by omega))
    have hnb := List.all_eq_true.mp hNoBufFuncs sfRaw hsfRaw; simp only [Bool.and_eq_true] at hnb
    exact ⟨h1, h2, liftExprListSafe hwf3 hInit3 hExtC3 hpL hnbL hvsL hnb.2 p.2 hMemSc, ap.sanFuncs[j], List.getElem_mem hjS, hOrigEq ▸ hckRaw, hScEq ▸ hMemSc⟩
  · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hf
    exact ⟨ap.sanFuncs[i]'(by omega), (list_find?_eq_some_of_nodup_key hNodup).mpr ⟨List.getElem_mem _, by simp [hOrigAt i (by omega), hgi]⟩, (hOrigAt i (by omega)).trans hgi⟩
  · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hsf
    have hjR : j < rawSanFuncs.length := (by omega); have hjF : j < spec.funcs.length := (by omega)
    obtain ⟨hOrigH, hInpsH, hScH, hCovH, hCallH⟩ := hHoistGet j sf rawSanFuncs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjR)
    obtain ⟨hOrigR, hLenI, hInpsR, _, hCallR, hCopyR⟩ := hRawFsP j rawSanFuncs[j] spec.funcs[j] (List.getElem?_eq_getElem hjR) (List.getElem?_eq_getElem hjF)
    have hNoBufSf := List.all_eq_true.mp hNoBufFuncs rawSanFuncs[j] (List.getElem_mem hjR); simp only [Bool.and_eq_true] at hNoBufSf
    have hOrigEq : sf.orig = spec.funcs[j] := hOrigH.trans hOrigR
    refine
      { orig_mem := hOrigEq ▸ List.getElem_mem hjF, inputs_len := by rw [hInpsH, hOrigEq]; exact hLenI
        inputProps := fun i sinp inp hgi hgo => by
          rw [hInpsH] at hgi; rw [hOrigEq] at hgo
          obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, ⟨hp10, hnb10, hvs10⟩, p11, p12, p13⟩ := hInpsR i sinp inp hgi hgo
          have hnb := List.all_eq_true.mp hNoBufSf.1 sinp (List.mem_of_getElem? hgi); simp only [Bool.and_eq_true] at hnb
          exact
            { orig_eq := p1, bounds_len := p2, inputCrop_len := p3, outputCrop_len := p4, outputSlice_len := p5, outputSlice_isSome := p6
              inputCrop_safe := liftBoxSafe hwf3 hInit3 hExtC3 p8 hnb.1.1.2, outputCrop_safe := liftBoxSafe hwf3 hInit3 hExtC3 p9 hnb.1.2
              outputSlice_safe := ⟨hp10, hnb10, fun v hvm => liftVarOk hwf3 hInit3 hExtC3 (hvs10 v hvm) (optExprListHasNoBufSyms_imp hnb10 hnb.2 hvm)⟩
              bounds_safe := liftBoxSafe hwf3 hInit3 hExtC3 p7 hnb.1.1.1
              eval_bounds := fun hS => p11 hExtC3 (by simpa [hOrigEq] using hS)
              eval_inputCrop := fun hS => (p12 hExtC3 hS).1, eval_outputCrop := fun hS => (p12 hExtC3 hS).2.1
              eval_outputSlice := fun hS => (p12 hExtC3 hS).2.2.1, eval_inputCrop_dim := fun hS => (p12 hExtC3 hS).2.2.2.1
              orig_outputSlice_pure := fun hS => (p12 hExtC3 hS).2.2.2.2.1, orig_outputCrop_pure := fun hS => (p12 hExtC3 hS).2.2.2.2.2
              eval_intervalBounds := fun hS hDim => p13 hExtC3 (by simpa [hOrigEq] using hS) fun v hv' =>
                let ⟨a, b, c⟩ := hDim v hv'; ⟨by simpa [hOrigEq] using a, by rw [hInit1, ← hInit3]; exact b, by rw [hExtSym1, ← hExtSym3]; exact c⟩ }
        callProps := fun opId origScalars attrs hck => by
          have hckR : rawSanFuncs[j].orig.kind = .call opId origScalars attrs := hOrigH ▸ hck
          obtain ⟨hLenC, hEvC⟩ := hCallR opId origScalars attrs (hOrigR ▸ hckR); obtain ⟨hLenSV, hMemSV, hGetSV⟩ := hCallH opId origScalars attrs hckR
          exact ⟨by rw [hScH]; exact hLenC, by rw [hLenSV]; exact hLenC, hMemSV,
            fun k p es hgp hge => hGetSV k p es hgp (hScH ▸ hge), fun hS => by rw [hScH]; exact hEvC hExtC3 hS⟩
        copyProps := fun copyOp isPadded hck => by
          obtain ⟨h1, h2, h3⟩ := hCopyR copyOp isPadded (hOrigEq ▸ hck)
          exact ⟨by rw [hInpsH]; exact h1, by rw [hInpsH]; exact h2, fun hF o db ho hoOut hdb => by
            obtain ⟨hRankS, cov, hCov, hCls⟩ := h3 hF o db (hOrigEq ▸ ho) hoOut hdb
            exact ⟨by rw [hInpsH]; exact hRankS, cov, hCovH.trans hCov, by rw [hInpsH]; exact hCls⟩⟩ }

private abbrev ExtOutBoxSpec (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer) (v : Var) (box : BoxExpr) : Prop :=
  ∃ b, spec.findBuffer? v = some b ∧ box.length = b.dims.length ∧ isBoundedBox box = true ∧
    BoxSafe (OkVarAtScope spec sched san 0) box ∧
    ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {ob : BufferVal},
      san.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv → rootEnv.lookupBuf v = some ob →
      evalPureBox fnEnv curEnv box = .ok ((List.range b.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max))

private theorem analyzePipeline_full {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) (hRun : analyzePipeline spec sched = .ok ap) :
    sched = ap.resolved ∧ AnalyzedValid spec ap ∧
    ∃ extOutBoxes sanLoops, extOutBoxes.map Prod.fst = spec.outputs ∧
      (∀ v box, (v, box) ∈ extOutBoxes → ExtOutBoxSpec spec sched ap.sanitizer v box) ∧
      sanLoops.length = spec.loops.loops.length ∧
      (∀ (i : Nat) (p : Expr × Expr) (node : LoopNode), sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
        ExprSafe (OkVarAtScope spec sched ap.sanitizer 0) p.1 ∧ ExprSafe (OkVarAtScope spec sched ap.sanitizer 0) p.2 ∧
        ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}, ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
          evalPureInt fnEnv curEnv p.1 = evalPureInt fnEnv rootEnv node.step) ∧
      computeRootBounds spec sched ap.sanFuncs extOutBoxes = .ok (ap.rootBounds, ap.rootReqBounds) ∧
      analyzeAllLoops spec sched ap.sanFuncs ap.rootBounds sanLoops = .ok ap.scopes := by
  have hOutsNodup : spec.outputs.Nodup := (List.nodup_append.mp hv.ext_nodup).2.1
  unfold analyzePipeline at hRun
  set extSyms := spec.inputs ++ spec.outputs; set bufSyms := spec.buffers.map (·.sym)
  have hwf0 : (Sanitizer.init extSyms sched.nextVarId).WellFormed := Sanitizer.init_wellFormed fun v hvExt => by
    rw [hv.nextVarId_eq]; unfold LoopNest.size
    rcases List.mem_append.mp hvExt with h | h <;> [have := mem_inputs_le_specMaxVarId h; have := mem_outputs_le_specMaxVarId h] <;> omega
  split_ok hRun : sanitizeExtOutputBoxes spec (Sanitizer.init extSyms sched.nextVarId) spec.outputs => ⟨extOutBoxes, san1⟩, hExtOut
  split_ok hRun : sanitizeFuncs spec san1 spec.funcs => ⟨rawSanFuncs, sanCur⟩, hSanFs
  split_ok hRun : sanitizeLoopNodes sanCur spec.loops.loops => ⟨sanLoops, san2⟩, hSanLoops
  split_ok hRun : sanitizeInternalElemSizes spec san2 spec.buffers => ⟨intElemSizes, san3⟩, hIntSz
  split at hRun; · simp at hRun
  rename_i hTotNot; split at hRun; · simp at hRun
  rename_i hNoBufNot
  have ⟨hNB1, hNB2, hNB3⟩ : NoBufFuncsOk bufSyms rawSanFuncs ∧
      (sanLoops.all fun (st, mw) => exprHasNoBufSyms bufSyms st && exprHasNoBufSyms bufSyms mw) = true ∧
      (intElemSizes.all fun (_, sz) => exprHasNoBufSyms bufSyms sz) = true := by
    simpa [NoBufFuncsOk, Bool.and_eq_true, and_assoc] using hNoBufNot
  rcases hHoist : allocateHoistedScalars san3.nextVarId rawSanFuncs with ⟨sanFuncs, hoistedScalars, nextId1⟩
  simp only [hHoist] at hRun
  split_ok hRun : computeRootBounds spec sched sanFuncs extOutBoxes => ⟨rootBounds, rootReqBounds⟩, hRoot
  cases hLoops : analyzeAllLoops spec sched sanFuncs rootBounds sanLoops with | error _ => simp [hLoops] at hRun | ok scopes =>
  simp only [hLoops] at hRun
  split_ok hRun : buildBufferNodes spec sched rootBounds scopes intElemSizes nextId1 => ⟨nodes, nextId2⟩, hNodes
  peel_monad at hRun; subst hRun
  obtain ⟨hwf1, hExt01, hExtOutMap, hExtOutP⟩ := sanitizeExtOutputBoxes_props hv hwf0 rfl rfl (fun _ h => h) hOutsNodup hExtOut
  obtain ⟨hwfCur, hExt1C, _, _, _⟩ := sanitizeFuncs_props hv hwf1 hExt01.init_eq (fun _ h => h) hSanFs
  obtain ⟨hwf2, hExtC2, hLenLoops, hLoopsP⟩ := sanitizeLoopNodes_props hv hwfCur (hExt1C.init_eq.trans hExt01.init_eq) (fun _ h => h) hSanLoops
  obtain ⟨hwf3, hExt23, _, _, hIntSzP⟩ :=
    sanitizeInternalElemSizes_props hv hwf2 (hExtC2.init_eq.trans (hExt1C.init_eq.trans hExt01.init_eq)) (fun _ h => h) hv.buf_syms_nodup hIntSz
  have hExtC3 : sanCur.Extends san3 := hExtC2.trans hExt23; have hExt13 : san1.Extends san3 := hExt1C.trans hExtC3
  have hInit3 : san3.initVarId = sched.nextVarId := hExt13.init_eq.trans hExt01.init_eq
  have hExtSym3 : san3.externalSyms = extSyms := hExt13.ext_eq.trans hExt01.ext_eq
  have hTot : ∀ a b, (a, b) ∈ san3.replacements → isTotalSanReplacement extSyms b = true := by simpa using hTotNot
  let apV : AnalyzedPipeline := ⟨spec, sched, san3, sanFuncs, hoistedScalars, rootBounds, rootReqBounds, scopes, nodes,
    spec.buffers.filter (fun b => b.constant.isSome), nextId2⟩
  obtain ⟨hNext1Le, hHoistNd, hHoistRange', hSanFuncsNodup, hSanFuncsComplete, hSanFuncsProps⟩ :=
    build_sanFuncs_props apV hv hwf1 hExt01.init_eq hExt01.ext_eq hSanFs hExtC3 hwf3 hNB1 hHoist
  have hsfr := sanFuncsReady_of_props hSanFuncsNodup hSanFuncsComplete hSanFuncsProps
  have hConstRank : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → b.dims.length = cb.dims.length := fun b hb cb hcb =>
    have hEq := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
    (hIntSzP b hb (fun hi => by obtain ⟨_, hfb, hnc, _⟩ := hv.inputs_valid b.sym hi; cases hfb.symm.trans hEq; simp [hcb] at hnc)
      (fun ho => by obtain ⟨_, hfb, hnc, _⟩ := hv.outputs_valid b.sym ho; cases hfb.symm.trans hEq; simp [hcb] at hnc)).1 cb hcb
  have hExtOutSpec : ∀ v box, (v, box) ∈ extOutBoxes → ExtOutBoxSpec spec sched san3 v box := fun v box hm =>
    let ⟨b, hfb, hlen, hbnd, hsf, hEv⟩ := hExtOutP v box hm; ⟨b, hfb, hlen, hbnd, hsf san3 hExt13 hwf3, fun hS hLk => hEv hExt13 hS hLk⟩
  obtain ⟨hR_extOut, hR_const, hR_complete, hR_req, hR_uncon, hR_covers⟩ := computeRootBounds_props hv hsfr hExtOutMap
    (fun v box hm => let ⟨b, h1, h2, h3, h4, _⟩ := hExtOutSpec v box hm; ⟨b, h1, h2, h3, h4⟩) hConstRank hRoot
  have hLoopsSafe : ∀ (i : Nat) (p : Expr × Expr) (node : LoopNode), sanLoops[i]? = some p → spec.loops.loops[i]? = some node →
      ExprSafe (OkVarAtScope spec sched san3 0) p.1 ∧ ExprSafe (OkVarAtScope spec sched san3 0) p.2 := fun i p node hgp hgn => by
    obtain ⟨⟨hp1, hnb1, hvs1⟩, ⟨hp2, hnb2, hvs2⟩, _⟩ := hLoopsP i p node hgp hgn
    have hnbP := List.all_eq_true.mp hNB2 p (List.mem_of_getElem? hgp); simp only [Bool.and_eq_true] at hnbP
    exact ⟨liftExprSafe hwf3 hInit3 hExt23 hp1 hnb1 hvs1 hnbP.1, liftExprSafe hwf3 hInit3 hExt23 hp2 hnb2 hvs2 hnbP.2⟩
  obtain ⟨_, _, hScAll⟩ := analyzeAllLoops_props hv hwf3 hInit3 hsfr hLenLoops hLoopsSafe hR_complete hLoops
  have hScBndsComp : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers, ∃ box, apV.scopeBoundsAt r b.sym = some box ∧
      box.length = b.dims.length ∧ BoxSafe (OkVarAtScope spec sched san3 r) box ∧ (b.sym ∉ spec.inputs → isBoundedBox box = true) := fun r hr b hb => by
    by_cases hr0 : r = 0
    · exact hr0 ▸ hR_complete b hb
    · obtain ⟨sa, _, _, hFind, _, _, _, _, _, _, _, _, hComp, _⟩ := hScAll r (Nat.pos_of_ne_zero hr0) hr
      exact let ⟨box, hbox, hRest⟩ := hComp b hb; ⟨box, by simp [apV, AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, beq_false_of_ne hr0, hFind, hbox], hRest⟩
  obtain ⟨hNext2Le, hNodesMap, hUncNd, hUncRange, hNodesComp⟩ := buildBufferNodesAux_props hv
    (fun r hr b hb => let ⟨box, hbox, _⟩ := hScBndsComp r hr b hb; ⟨box, hbox⟩)
    (fun b hb hni hno hnc => by
      obtain ⟨sz, hFS, hp, hnb, hvs, hEv⟩ := (hIntSzP b hb hni hno).2 hnc
      exact ⟨sz, hFS, liftExprSafe hwf3 hInit3 (Sanitizer.Extends.refl _) hp hnb hvs
        (List.all_eq_true.mp hNB3 (b.sym, sz) (List.mem_of_find?_eq_some hFS)), fun hS => hEv (Sanitizer.Extends.refl _) hS⟩)
    (fun _ h => h) hv.buf_syms_nodup hNodes
  refine ⟨rfl, ?_, extOutBoxes, sanLoops, hExtOutMap, hExtOutSpec, hLenLoops,
    fun i p node hgp hgn => ⟨(hLoopsSafe i p node hgp hgn).1, (hLoopsSafe i p node hgp hgn).2,
      fun hS => ((hLoopsP i p node hgp hgn).2.2 hExt23 hS).1⟩, hRoot, hLoops⟩
  exact
    { spec_eq := rfl, resolved_valid := hv, san_wf := hwf3, san_ext := hExtSym3, san_init := hInit3, constants_eq := rfl
      san_next_le := Nat.le_trans hNext1Le hNext2Le, hoisted_ids_nodup := hHoistNd, nodes_map := hNodesMap
      nodes_nodup := hNodesMap ▸ hv.buf_syms_nodup, uncropped_ids_nodup := hUncNd, scopeBounds_complete := hScBndsComp
      san_total := fun p hp => hExtSym3.symm ▸ hTot p.1 p.2 hp
      hoisted_ids_range := fun p hp => let ⟨h1, h2, h3, h4⟩ := hHoistRange' p hp; ⟨h1, Nat.lt_of_lt_of_le h2 hNext2Le, h3, h4⟩
      uncropped_disjoint_hoisted := fun n hn u hu => let ⟨h1, h2⟩ := hUncRange n hn u hu
        ⟨Nat.le_trans hNext1Le h1, h2, fun p hp heq => by have := (hHoistRange' p hp).2.1; rw [heq] at this; omega⟩
      sanFuncs_nodup := hSanFuncsNodup, sanFuncs_complete := hSanFuncsComplete, sanFuncs_props := hSanFuncsProps
      scopes_complete := fun r hr1 hrLt => by
        obtain ⟨sa, p, node, hFind, hSanG, hNdG, hRef, hLv, hSt, hMw, hLBS, hLBB, _, _⟩ := hScAll r hr1 hrLt
        have hNdG' : spec.loops.loops[r - 1]? = some node := by rwa [loopNest_get?_eq hr1] at hNdG
        obtain ⟨hStSafe, hMwSafe⟩ := hLoopsSafe (r - 1) p node hSanG hNdG'; obtain ⟨_, _, hEvLoop⟩ := hLoopsP (r - 1) p node hSanG hNdG'
        exact ⟨sa, node, hFind, hNdG, ⟨hRef, hLv, hSt ▸ hStSafe, hMw ▸ hMwSafe, hLBS, hLBB,
          fun hS => by rw [hSt]; exact (hEvLoop hExt23 hS).1, fun hS => by rw [hMw]; exact (hEvLoop hExt23 hS).2⟩⟩
      rootBounds_extOut := fun v hvOut b hfb => by
        obtain ⟨⟨_, box⟩, hmemP, rfl⟩ := List.mem_map.mp (hExtOutMap ▸ hvOut)
        obtain ⟨_, hfb', _, _, _, hEvO⟩ := hExtOutSpec _ box hmemP; cases hfb.symm.trans hfb'; exact ⟨box, hR_extOut _ box hmemP, hEvO⟩
      rootBounds_const := fun b hb cb hcb => ⟨hConstRank b hb cb hcb, hR_const b hb cb hcb⟩
      rootBounds_unconsumed := hR_uncon, rootReqBounds_extOrConst := hR_req, rootBounds_covers_inputs := hR_covers
      loopBounds_covers_crops := fun r hr1 hrLt sa hFind buf dim hcrop parBox piv hPar hPiv fnEnv env lbLo lbHi hEvLB => by
        obtain ⟨_, _, _, hFind', _, _, _, _, _, _, _, _, _, hLBCov, _⟩ := hScAll r hr1 hrLt; cases hFind.symm.trans hFind'
        exact hLBCov buf dim hcrop parBox piv (scopeBoundsAt_imp_parBounds hPar) hPiv fnEnv env lbLo lbHi hEvLB
      scopeBounds_rel_parent := fun r hr1 hrLt sa hFind b hb parBox curBox hPar hCur => by
        obtain ⟨_, _, _, hFind', _, _, _, _, _, _, _, _, _, _, hRel⟩ := hScAll r hr1 hrLt
        cases hFind.symm.trans hFind'; have hrne := beq_false_of_ne (Nat.ne_of_gt hr1)
        obtain ⟨r1, r2, r3, r4, r5⟩ := hRel b hb parBox curBox (scopeBoundsAt_imp_parBounds hPar)
          (by simpa [AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, hrne, hFind'] using hCur)
        have hOBEq : ∀ {fs : List FuncOutput} {obs}, fs.mapM (fun o => apV.scopeBoundsAt r o.buffer) = some obs →
            fs.mapM (fun o => getBoxAssoc sa.bounds o.buffer) = some obs := fun h => by
          simpa [apV, AnalyzedPipeline.scopeBoundsAt, AnalyzedPipeline.findScope?, hrne, hFind'] using h
        exact ⟨r1, r2, r3, fun h1 h2 h3 h4 f hP hA sg hsg hLF obs hOB => (r4 h1 h2 h3 h4 f hP hA sg hsg hLF obs (hOBEq hOB)).1,
          fun h1 h2 h3 h4 f hP hA sg hsg hLF obs hOB => (r4 h1 h2 h3 h4 f hP hA sg hsg hLF obs (hOBEq hOB)).2, r5⟩
      nodes_complete := fun b hb => let ⟨n, hfn, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11⟩ := hNodesComp b hb
        ⟨n, hfn, ⟨n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11⟩⟩ }
end PipelineHelpers

/-! ### Top-Level Stage 2 Theorems (`analyzePipeline_valid` & `analyze_mono_reqBox`) -/

/-- **Top-Level Stage 2 Soundness**: whenever `analyzePipeline spec sched = .ok ap` on a
    Stage-1-valid schedule, `ap` satisfies the complete `AnalyzedValid spec ap` invariant bundle. -/
theorem analyzePipeline_valid {spec : PipelineSpec} {sched : ResolvedSchedule} {ap : AnalyzedPipeline}
    (hv : ResolvedValid spec sched)
    (hRun : analyzePipeline spec sched = .ok ap) :
    AnalyzedValid spec ap :=
  (analyzePipeline_full hv hRun).2.1

/-- **Top-Level Stage 2 Monotonicity**: given a concrete `ReqBoxValid` witness and runtime
    environment matching `ap.sanitizer`, every analyzed bound at root and inside every loop
    (under any runtime environment agreeing on root variables and binding ancestor loop vars)
    evaluates cleanly and is contained in `reqBox`, and every loop's `loopBounds` evaluates cleanly! -/
theorem analyze_mono_reqBox {spec : PipelineSpec} {sched : ResolvedSchedule} {ap : AnalyzedPipeline}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched)
    (hRun : analyzePipeline spec sched = .ok ap)
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hExtOutBufs : ∀ v ∈ spec.outputs, ∃ ob, rootEnv.lookupBuf v = some ob)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox) :
    (∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, ap.scopeBoundsAt 0 b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym)) ∧
    (∀ b ∈ spec.buffers, (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
      ∀ rqBox, getBoxAssoc ap.rootReqBounds b.sym = some rqBox → BoxDimSub fnEnv sanEnv rqBox (reqBox b.sym)) ∧
    (∀ sf ∈ ap.sanFuncs,
      ∀ outBoxes, sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
        ∀ sinp ∈ sf.inputs,
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
            rawIn[d]? = some siv → (reqBox sinp.orig.buffer)[d]? = some civ →
            ∃ oi, evalPureInterval fnEnv sanEnv siv = .ok oi ∧
              OptIntervalSubset oi (some civ.min, some civ.max)) ∧
    ((∀ r, 1 ≤ r → r < spec.loops.size → ∀ node, spec.loops.get? r = some node →
        ∃ s : Int, evalPureInt fnEnv rootEnv node.step = .ok s) →
      (∀ r < spec.loops.size, ∀ curEnv : Env,
        (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v) →
        (∀ a, 1 ≤ a → spec.loops.Ancestor a r → ∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) →
        ∀ b ∈ spec.buffers, b.constant.isNone = true →
          ∀ box, ap.scopeBoundsAt r b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym)) ∧
      (∀ r, 1 ≤ r → r < spec.loops.size → ∀ sa, ap.findScope? r = some sa →
        ∀ parEnv : Env,
        (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → parEnv v = sanEnv v) →
        (∀ a, 1 ≤ a → spec.loops.Ancestor a (spec.loops.parentOf r) → ∃ v : Int, parEnv (ap.resolved.loopVar a) = some (.int v)) →
        ∃ lo hi, evalPureInterval fnEnv parEnv sa.loopBounds = .ok (some lo, some hi))) := by
  obtain ⟨rfl, hVal, extOutBoxes, sanLoops, hExtOutMap, hExtOutP, hLenLoops, hLoopsInfo, hRoot, hLoops⟩ := analyzePipeline_full hv hRun
  have hsfr := sanFuncsReady_of_props hVal.sanFuncs_nodup hVal.sanFuncs_complete hVal.sanFuncs_props
  have hEv : SanFuncsEvalEq fnEnv ap.sanitizer rootEnv sanEnv ap.sanFuncs :=
    ⟨fun sf hsf i sinp inp hgi hgo d icS icO h1 h2 => ((hVal.sanFuncs_props sf hsf).inputProps i sinp inp hgi hgo).eval_inputCrop_dim hSound d icS icO h1 h2,
     fun sf hsf i sinp inp hgi hgo _ hSOut hDL d ivS ivO h1 h2 => ((hVal.sanFuncs_props sf hsf).inputProps i sinp inp hgi hgo).eval_intervalBounds hSOut hDL d ivS ivO h1 h2⟩
  obtain ⟨hRSub, hRqSub, hRawSub⟩ := computeRootBounds_mono hv hsfr hEv hVal.san_ext hVal.san_init hSound hReq hExtOutMap
    (fun v box hm => let ⟨b, h1, h2, h3, h4, _⟩ := hExtOutP v box hm; ⟨b, h1, h2, h3, h4⟩)
    (fun v box hm b hfb => by
      obtain ⟨ob, hob⟩ := hExtOutBufs v (hExtOutMap ▸ List.mem_map.mpr ⟨(v, box), hm, rfl⟩)
      obtain ⟨b', hfb', _, _, _, hEvO⟩ := hExtOutP v box hm; rw [hfb, Option.some.injEq] at hfb'; subst hfb'
      exact ⟨ob, hob, hEvO hSound hob⟩)
    (fun b hb cb hcb => (hVal.rootBounds_const b hb cb hcb).1) hRoot
  have hRootComplete : BoundsCompleteAt spec ap.resolved ap.sanitizer 0 ap.rootBounds :=
    fun b hb => hVal.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hb
  refine ⟨hRSub, hRqSub, hRawSub, fun hStepsRoot => ?_⟩
  let hLS := fun (i : Nat) (p : Expr × Expr) (node : LoopNode) (hg : sanLoops[i]? = some p) (hn : spec.loops.loops[i]? = some node) =>
    let ⟨h1, h2, _⟩ := hLoopsInfo i p node hg hn; And.intro h1 h2
  have hStepsEval : ∀ (i : Nat) (p : Expr × Expr), sanLoops[i]? = some p → ∃ sVal : Int, evalPureInt fnEnv sanEnv p.1 = .ok sVal := fun i p hgp => by
    have hiLt : i < spec.loops.loops.length := by have := (List.getElem?_eq_some_iff.mp hgp).1; omega
    obtain ⟨s, hs⟩ := hStepsRoot (i + 1) (Nat.succ_pos i) (by unfold LoopNest.size; omega) spec.loops.loops[i] (by rw [loopNest_get?_eq (Nat.succ_pos i)]; simp)
    exact ⟨s, by rw [(hLoopsInfo i p _ hgp (List.getElem?_eq_getElem hiLt)).2.2 hSound]; exact hs⟩
  have hMono := fun {t : LoopRef} (ht : t < spec.loops.size) {env : Env}
      (hAg : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
      (hAnc : ∀ a, 1 ≤ a → spec.loops.Ancestor a t → ∃ v : Int, env (ap.resolved.loopVar a) = some (.int v)) =>
    analyzeAllLoops_mono hv hVal.san_wf hVal.san_ext hVal.san_init hsfr hEv hSound hAg hReq hLenLoops hLS hStepsEval hRootComplete hRSub ht hAnc hLoops
  refine ⟨fun r hr curEnv hAgree0 hAncBound b hb hnc box hBox => ?_, fun r hr1 hrLt sa hFind parEnv hAgree0 hParAncBound => ?_⟩
  · by_cases hr0 : r = 0
    · subst hr0; obtain ⟨bx, hbx, _, hSf, _⟩ := hRootComplete b hb
      have hget : getBoxAssoc ap.rootBounds b.sym = some box := by simpa [AnalyzedPipeline.scopeBoundsAt] using hBox
      cases hget.symm.trans hbx; exact boxDimSub_agreeOn hSf (fun v hv0 => (hAgree0 v hv0).symm) (hRSub b hb hnc box hget)
    · have hr1 := Nat.pos_of_ne_zero hr0
      obtain ⟨sa, _, hFind, _, hsv⟩ := hVal.scopes_complete r hr1 hr
      exact (hMono hr hAgree0 hAncBound).1 sa (List.mem_of_find?_eq_some hFind) (by rw [hsv.ref_eq]; exact LoopNest.Ancestor.refl r) b hb hnc box
        (by simpa [AnalyzedPipeline.scopeBoundsAt, beq_false_of_ne hr0, hFind] using hBox)
  · have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
    unfold AnalyzedPipeline.findScope? at hFind
    have hRef : sa.ref = r := beq_iff_eq.mp (List.find?_some (p := fun s : ScopeAnalysis => s.ref == r) hFind)
    exact (hMono hParLt hAgree0 hParAncBound).2 sa (List.mem_of_find?_eq_some hFind) (by rw [hRef]; exact LoopNest.Ancestor.refl _)

end Slinky.Builder
