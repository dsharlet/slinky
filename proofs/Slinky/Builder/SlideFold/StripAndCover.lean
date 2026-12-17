/-
stripAndIntersectReq correctness, modular invariants, BoxEvalCovers, and Step-2 sliding/folding lemmas.
-/

module

public import Slinky.Builder.SlideFold.Valid
public import Slinky.Builder.Bounds
public import Slinky.Builder.Analyze

@[expose] public section

namespace Slinky.Builder

section PrivateHelpers
variable {fnEnv : PureExprEnv} {env : Env}
private abbrev omvOf (r : LoopRef) (ancOMV : List (LoopRef × Var)) (o : Option Var) : List (LoopRef × Var) :=
  match o with | some mv => (r, mv) :: ancOMV | none => ancOMV
private theorem evalPureInterval_some_iff {a b : Expr} {lo hi : Int} :
    evalPureInterval fnEnv env ⟨some a, some b⟩ = .ok (some lo, some hi) ↔ evalPureInt fnEnv env a = .ok lo ∧ evalPureInt fnEnv env b = .ok hi := by
  simpa [OptEndpointEval] using evalPureInterval_iff fnEnv env ⟨some a, some b⟩ (some lo) (some hi)
private theorem evalPureInterval_some_inv {a b : Expr} {oi : Option Int × Option Int} (h : evalPureInterval fnEnv env ⟨some a, some b⟩ = .ok oi) :
    ∃ lo hi, oi = (some lo, some hi) ∧ evalPureInt fnEnv env a = .ok lo ∧ evalPureInt fnEnv env b = .ok hi := by
  rcases oi with ⟨_ | lo, _ | hi⟩ <;> rw [evalPureInterval_iff] at h <;> first | exact False.elim h.1 | exact False.elim h.2 | exact ⟨lo, hi, rfl, h.1, h.2⟩
private theorem isBoundedInterval_elim {iv : IntervalExpr} (hB : isBoundedInterval iv = true) : ∃ lo hi, iv = ⟨some lo, some hi⟩ := by
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> simp [isBoundedInterval] at hB; exact ⟨lo, hi, rfl⟩
private theorem mem_set_or {α : Type _} {xs : List α} {d : Nat} {y x : α} (h : x ∈ xs.set d y) : x = y ∨ x ∈ xs := by
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem h
  exact if hkd : k = d then .inl (by subst hkd; simp) else .inr (by rw [List.getElem_set_ne (Ne.symm hkd)]; exact List.getElem_mem (by simpa using hk))
private theorem stripAndIntersectReq_all {Q : IntervalExpr → Prop} {ap : AnalyzedPipeline} {r : LoopRef} {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hStrip : ∀ iv, Q iv → Q (stripEmptyGuardReq iv)) (hInter : ∀ a b, Q a → Q b → Q (IntervalExpr.intersect a b))
    (hReq : ∀ iv ∈ req, Q iv) (hPar : ∀ iv ∈ parRaw, Q iv) : ∀ iv ∈ stripAndIntersectReq ap r omvs req parRaw, Q iv := by
  intro iv hiv; simp only [stripAndIntersectReq, List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨d, hd, rfl⟩
  cases h1 : req[d]? <;> cases h2 : parRaw[d]?
  · grind
  · exact hPar _ (List.mem_of_getElem? h2)
  · exact hReq _ (List.mem_of_getElem? h1)
  · exact hInter _ _ (by split <;> [exact hStrip _ (hReq _ (List.mem_of_getElem? h1)); exact hReq _ (List.mem_of_getElem? h1)]) (hPar _ (List.mem_of_getElem? h2))
private theorem stripAndIntersectReq_dim_eval {ap : AnalyzedPipeline} {r : LoopRef} {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length) (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {eOut : List (Option Int × Option Int)} (hEvOut : evalPureBox fnEnv env (stripAndIntersectReq ap r omvs req parRaw) = .ok eOut)
    {d : Nat} (hd : d < parRaw.length) :
    let rIv := req[d]'(by omega); let chosen := if isTotalArithInterval (stripEmptyGuardReq rIv) && intervalAlwaysInt ap r omvs (stripEmptyGuardReq rIv) then stripEmptyGuardReq rIv else rIv
    ∃ loA hiA loP hiP : Int, evalPureInterval fnEnv env chosen = .ok (some loA, some hiA) ∧ evalPureInterval fnEnv env parRaw[d] = .ok (some loP, some hiP) ∧
      eOut[d]? = some (optIntervalIntersect (some loA, some hiA) (some loP, some hiP)) := by
  intro rIv chosen; have hrD : req[d]? = some rIv := List.getElem?_eq_getElem (by omega); have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
  have hGetS : (stripAndIntersectReq ap r omvs req parRaw)[d]? = some (IntervalExpr.intersect chosen parRaw[d]) := by
    simp [stripAndIntersectReq, List.getElem?_range (show d < max req.length parRaw.length by omega), hrD, hpD, chosen]
  obtain ⟨_, hGetO, hEvI⟩ := (evalPureBox_getElem?_ok hEvOut).2 d _ hGetS
  have hRB := List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD); have hRS := hReqS _ (List.mem_of_getElem? hrD)
  obtain ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hEqOi⟩ := evalPureInterval_intersect_inv
    (by dsimp only [chosen]; split <;> [exact isBoundedInterval_stripEmptyGuardReq _ hRB; exact hRB]) (List.all_eq_true.mp hParB _ (List.mem_of_getElem? hpD))
    (by dsimp only [chosen]; split <;> [exact intervalSafe_stripEmptyGuardReq _ hRS; exact hRS]) (hParS _ (List.mem_of_getElem? hpD)) hEvI
  exact ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hEqOi ▸ hGetO⟩
end PrivateHelpers

theorem stripAndIntersectReq_length (ap : AnalyzedPipeline) (r : LoopRef)
    (omvs : List (LoopRef × Var)) (req parRaw : BoxExpr) :
    (stripAndIntersectReq ap r omvs req parRaw).length = max req.length parRaw.length := by
  simp [stripAndIntersectReq]

theorem stripAndIntersectReq_bounded {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hReq : isBoundedBox req = true) (hPar : isBoundedBox parRaw = true) :
    isBoundedBox (stripAndIntersectReq ap r omvs req parRaw) = true :=
  List.all_eq_true.mpr (stripAndIntersectReq_all isBoundedInterval_stripEmptyGuardReq
    (fun _ _ => isBoundedInterval_intersect) (List.all_eq_true.mp hReq) (List.all_eq_true.mp hPar))

theorem stripAndIntersectReq_safe {P : Var → Prop} {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hReq : BoxSafe P req) (hPar : BoxSafe P parRaw) :
    BoxSafe P (stripAndIntersectReq ap r omvs req parRaw) :=
  stripAndIntersectReq_all intervalSafe_stripEmptyGuardReq (fun _ _ => intervalSafe_intersect) hReq hPar

theorem stripAndIntersectReq_covers_par {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    (fnEnv : PureExprEnv) (env : Env) :
    BoxEvalCovers fnEnv env (stripAndIntersectReq ap r omvs req parRaw) parRaw := by
  intro eOut ePar hEvOut hEvPar c hcOut d loP? hiP? hGetP
  have hd : d < parRaw.length := by have := (evalPureBox_getElem?_ok hEvPar).1; grind
  obtain ⟨loA, hiA, loP, hiP, _, hEvP, hGetO⟩ := stripAndIntersectReq_dim_eval hLen hReqB hParB hReqS hParS hEvOut hd
  obtain ⟨oiP, hGetP2, hEvP2⟩ := (evalPureBox_getElem?_ok hEvPar).2 d parRaw[d] (List.getElem?_eq_getElem hd)
  rw [hGetP, Option.some.injEq] at hGetP2; subst oiP; rw [hEvP, Except.ok.injEq] at hEvP2; rcases Prod.mk.inj hEvP2 with ⟨rfl, rfl⟩
  exact ((optIntervalIntersect_contains_iff (some loA, some hiA) (some loP, some hiP) _).mp
    (hcOut d _ _ (by simpa [optIntervalIntersect] using hGetO))).2

theorem stripAndIntersectReq_covers_req_and_par {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {fnEnv : PureExprEnv} {env : Env}
    {eOut eReq ePar : List (Option Int × Option Int)}
    (hEvOut : evalPureBox fnEnv env (stripAndIntersectReq ap r omvs req parRaw) = .ok eOut)
    (hEvReq : evalPureBox fnEnv env req = .ok eReq)
    (hEvPar : evalPureBox fnEnv env parRaw = .ok ePar)
    {c : Coord} (hcReq : MathBuf.CoordInOptBox eReq c) (hcPar : MathBuf.CoordInOptBox ePar c) :
    MathBuf.CoordInOptBox eOut c := by
  intro d lo? hi? hGetO
  have hd : d < parRaw.length := by
    have := (evalPureBox_getElem?_ok hEvOut).1; have := stripAndIntersectReq_length ap r omvs req parRaw; grind
  obtain ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hGetO2⟩ := stripAndIntersectReq_dim_eval hLen hReqB hParB hReqS hParS hEvOut hd
  have hrD : req[d]? = some (req[d]'(by omega)) := List.getElem?_eq_getElem (by omega)
  obtain ⟨oiR, hGetR, hEvR⟩ := (evalPureBox_getElem?_ok hEvReq).2 d _ hrD
  obtain ⟨oiP, hGetP, hEvP2⟩ := (evalPureBox_getElem?_ok hEvPar).2 d _ (List.getElem?_eq_getElem hd)
  rw [hGetO, Option.some.injEq] at hGetO2; rw [hEvP, Except.ok.injEq] at hEvP2; subst oiP
  have hSubCh : OptIntervalSubset oiR (some loA, some hiA) := by
    split at hEvCh
    · exact stripEmptyGuardReq_superset _ (hReqS _ (List.mem_of_getElem? hrD)) hEvR hEvCh
    · rw [hEvR, Except.ok.injEq] at hEvCh; subst oiR; exact optIntervalSubset_refl _
  change OptIntervalContains (lo?, hi?) (c.getD d 0); rw [hGetO2]
  exact (optIntervalIntersect_contains_iff ..).mpr ⟨optIntervalSubset_contains hSubCh (hcReq d _ _ hGetR), hcPar d _ _ hGetP⟩

/-- Per-dimension interval containment that survives both direct evaluation AND `stripEmptyGuardReqAux`. -/
def IvStripSub (fnEnv : PureExprEnv) (env : Env) (sub sup : IntervalExpr) : Prop :=
  (∀ vSup, evalPureInterval fnEnv env sup = .ok vSup →
    ∃ vSub, evalPureInterval fnEnv env sub = .ok vSub ∧ OptIntervalSubset vSub vSup) ∧
  (∀ fuel vStr,
    evalPureInterval fnEnv env (stripEmptyGuardReqAux fuel sup) = .ok vStr →
    ∃ k ≤ fuel, ∃ vSub,
      evalPureInterval fnEnv env (stripEmptyGuardReqAux k sub) = .ok vSub ∧
      OptIntervalSubset vSub vStr)

/-- Per-box `IvStripSub`: used for loop-local demand `reqInL` so consumer coverage holds across
    both stripped and unstripped dimensions of `stripAndIntersectReq`. -/
def BoxStripSub (fnEnv : PureExprEnv) (env : Env) (sub sup : BoxExpr) : Prop :=
  sub.length = sup.length ∧
  ∀ (d : Nat) (a b : IntervalExpr), sub[d]? = some a → sup[d]? = some b → IvStripSub fnEnv env a b

theorem ivStripSub_refl {fnEnv : PureExprEnv} {env : Env} {iv : IntervalExpr}
    (_hSafe : IntervalSafe (fun _ => True) iv) :
    IvStripSub fnEnv env iv iv :=
  ⟨fun v h => ⟨v, h, optIntervalSubset_refl _⟩, fun f v h => ⟨f, le_refl _, v, h, optIntervalSubset_refl _⟩⟩

theorem boxStripSub_refl {fnEnv : PureExprEnv} {env : Env} {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) :
    BoxStripSub fnEnv env box box :=
  ⟨rfl, fun _ a b ha hb => by rw [ha, Option.some.injEq] at hb; subst hb; exact ivStripSub_refl (hSafe a (List.mem_of_getElem? ha))⟩

section StripSubHelpers
variable {fnEnv : PureExprEnv} {env : Env}
private theorem optIntervalSubset_of_sub_empty {v w : Option Int × Option Int} (h : OptIntervalSubset v (some 1, some 0)) : OptIntervalSubset v w := by
  rcases h with hE | ⟨hMin, hMax⟩; · exact .inl hE
  obtain ⟨lo, hlo, _⟩ := hMin 1 rfl; obtain ⟨hi, hhi, _⟩ := hMax 0 rfl; exact .inl ⟨lo, hi, hlo, hhi, by omega⟩
private theorem optIntervalSubset_emptyAwareUnion (la ha lb hb : Int) :
    OptIntervalSubset (some la, some ha) (optIntervalEmptyAwareUnion (some la, some ha) (some lb, some hb)) ∧
    OptIntervalSubset (some lb, some hb) (optIntervalEmptyAwareUnion (some la, some ha) (some lb, some hb)) := by
  unfold optIntervalEmptyAwareUnion; by_cases h1 : ha < la <;> by_cases h2 : hb < lb <;> simp [h1, h2]
  all_goals first | exact ⟨.inl ⟨la, ha, rfl, rfl, h1⟩, optIntervalSubset_refl _⟩ | exact ⟨optIntervalSubset_refl _, .inl ⟨lb, hb, rfl, rfl, h2⟩⟩ | exact ⟨.inr ⟨by simp, by simp⟩, .inr ⟨by simp, by simp⟩⟩
private theorem evalPureInterval_union_inv {a b : IntervalExpr} (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b) {v : Option Int × Option Int} (hEv : evalPureInterval fnEnv env (IntervalExpr.union a b) = .ok v) :
    ∃ la ha lb hb : Int, evalPureInterval fnEnv env a = .ok (some la, some ha) ∧ evalPureInterval fnEnv env b = .ok (some lb, some hb) ∧ v = (some (min la lb), some (max ha hb)) := by
  obtain ⟨la, ha, rfl⟩ := isBoundedInterval_elim hBA; obtain ⟨lb, hb, rfl⟩ := isBoundedInterval_elim hBB; obtain ⟨_, _, rfl, hMin, hMax⟩ := evalPureInterval_some_inv hEv
  obtain ⟨x1, x2, hx1, hx2, hxEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hSB.1 lb rfl).1 hMin
  obtain ⟨y1, y2, hy1, hy2, hyEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hSB.2 hb rfl).1 hMax
  exact ⟨x1, y1, x2, y2, evalPureInterval_some_iff.mpr ⟨hx1, hy1⟩, evalPureInterval_some_iff.mpr ⟨hx2, hy2⟩, by simp [hxEq, hyEq, evalIntBinOp]⟩
private theorem ivStripSub_emptyAwareUnion_both (isLeft : Bool) {x a b : IntervalExpr} (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b) (hSub : IvStripSub fnEnv env x (if isLeft then a else b)) :
    IvStripSub fnEnv env x (emptyAwareIntervalUnion a b) := by
  obtain ⟨la, ha, rfl⟩ := isBoundedInterval_elim hBA; obtain ⟨lb, hb, rfl⟩ := isBoundedInterval_elim hBB
  have hPart1 : ∀ vU, evalPureInterval fnEnv env (emptyAwareIntervalUnion ⟨some la, some ha⟩ ⟨some lb, some hb⟩) = .ok vU →
      ∃ vX, evalPureInterval fnEnv env x = .ok vX ∧ OptIntervalSubset vX vU := fun vU hEvU => by
    obtain ⟨loA, hiA, loB, hiB, hEvA, hEvB, rfl⟩ := evalPureInterval_emptyAwareIntervalUnion_inv hBA hBB hSA hSB hEvU
    cases isLeft
    · exact let ⟨vX, h1, h2⟩ := hSub.1 _ hEvB; ⟨vX, h1, optIntervalSubset_trans h2 (optIntervalSubset_emptyAwareUnion loA hiA loB hiB).2⟩
    · exact let ⟨vX, h1, h2⟩ := hSub.1 _ hEvA; ⟨vX, h1, optIntervalSubset_trans h2 (optIntervalSubset_emptyAwareUnion loA hiA loB hiB).1⟩
  refine ⟨hPart1, fun fuel vStr hEvStr => ?_⟩
  cases fuel with | zero => exact let ⟨vX, h1, h2⟩ := hPart1 vStr hEvStr; ⟨0, le_refl _, vX, h1, h2⟩ | succ f =>
    unfold stripEmptyGuardReqAux at hEvStr
    cases hm : stripEmptyGuardMatch (emptyAwareIntervalUnion ⟨some la, some ha⟩ ⟨some lb, some hb⟩) with
    | none => exact let ⟨vX, h1, h2⟩ := hPart1 vStr (by simpa [hm] using hEvStr); ⟨0, Nat.zero_le _, vX, h1, h2⟩
    | some s =>
      simp only [hm] at hEvStr; cases s with
      | inl p =>
        rcases p with ⟨c, lo, hi⟩; have hEq := stripEmptyGuardMatch_spec.1 c lo hi hm
        simp only [emptyAwareIntervalUnion, IntervalExpr.mk.injEq, Option.some.injEq, Expr.select.injEq] at hEq; rcases hEq with ⟨⟨_, rfl, rfl⟩, ⟨_, rfl, rfl⟩⟩
        have hSubE : ∀ (hS0 : IvStripSub fnEnv env x ⟨some (.const 1), some (.const 0)⟩), ∃ k ≤ f + 1, ∃ vX, evalPureInterval fnEnv env (stripEmptyGuardReqAux k x) = .ok vX ∧ OptIntervalSubset vX vStr :=
          fun hS0 => let ⟨vX, h1, h2⟩ := hS0.1 _ (evalPureInterval_some_iff.mpr ⟨evalPureInt_const .., evalPureInt_const ..⟩); ⟨0, Nat.zero_le _, vX, h1, optIntervalSubset_of_sub_empty h2⟩
        cases isLeft
        · exact hSubE hSub
        · by_cases hLaE : la = .const 1 ∧ ha = .const 0
          · rcases hLaE with ⟨rfl, rfl⟩; exact hSubE hSub
          · let iv0 : IntervalExpr := ⟨some (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))), some (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0)))⟩
            have hFix : stripEmptyGuardReqAux f iv0 = iv0 := by
              cases f with | zero => rfl | succ _ =>
                have hG : matchGuardEmpty? iv0 = none := by unfold matchGuardEmpty?; dsimp only [iv0]; split <;> [(rename_i h1 h2; simp only [Option.some.injEq, Expr.select.injEq] at h1 h2; exact absurd ⟨h1.2.1, h2.2.1⟩ hLaE); rfl]
                have hU : matchEmptyAwareUnion? iv0 = none := rfl; unfold stripEmptyGuardReqAux; simp [stripEmptyGuardMatch, hG, hU]
            change evalPureInterval fnEnv env (stripEmptyGuardReqAux f iv0) = .ok vStr at hEvStr; rw [hFix] at hEvStr
            have hCond : evalPureInt fnEnv env (.lt (.const 0) (.const 1)) = .ok 1 := by unfold Expr.lt; rw [evalPureInt_binOp rfl (evalPureInt_const ..) (evalPureInt_const ..)]; rfl
            have hSel : ∀ e op k, isPureExpr e = true → evalPureInt fnEnv env (.select (.lt (.const 0) (.const 1)) e (.binOp op e (.const k))) = evalPureInt fnEnv env e :=
              fun e op k hp => by rw [evalPureInt_select hp (by simp [isPureExpr, hp]) hCond]; rfl
            exact let ⟨vX, h1, h2⟩ := hSub.1 vStr (by simpa [iv0, evalPureInterval, Expr.min, Expr.max, hSel la .min 1 (hSA.1 la rfl).1, hSel ha .max 0 (hSA.2 ha rfl).1] using hEvStr); ⟨0, Nat.zero_le _, vX, h1, h2⟩
      | inr p =>
        rcases p with ⟨la', ha', lb', hb'⟩; have hEq := stripEmptyGuardMatch_spec.2 la' ha' lb' hb' hm
        simp only [emptyAwareIntervalUnion, IntervalExpr.mk.injEq, Option.some.injEq, Expr.select.injEq] at hEq; rcases hEq with ⟨⟨_, rfl, _, rfl, _⟩, ⟨_, rfl, _, rfl, _⟩⟩
        obtain ⟨_, _, _, _, hEvA', hEvB', rfl⟩ := evalPureInterval_union_inv (isBoundedInterval_stripEmptyGuardReqAux f _ rfl) (isBoundedInterval_stripEmptyGuardReqAux f _ rfl)
          (intervalSafe_stripEmptyGuardReqAux f _ hSA) (intervalSafe_stripEmptyGuardReqAux f _ hSB) hEvStr
        cases isLeft
        · exact let ⟨k, hk, vX, h1, h2⟩ := hSub.2 f _ hEvB'; ⟨k, Nat.le_succ_of_le hk, vX, h1, optIntervalSubset_trans h2 (.inr ⟨by simp, by simp⟩)⟩
        · exact let ⟨k, hk, vX, h1, h2⟩ := hSub.2 f _ hEvA'; ⟨k, Nat.le_succ_of_le hk, vX, h1, optIntervalSubset_trans h2 (.inr ⟨by simp, by simp⟩)⟩
private theorem boxStripSub_boxUnion_aux (isLeft : Bool) {x a b : BoxExpr} (hLen : a.length = b.length)
    (hBA : isBoundedBox a = true) (hBB : isBoundedBox b = true) (hSA : BoxSafe (fun _ => True) a) (hSB : BoxSafe (fun _ => True) b)
    (hSub : BoxStripSub fnEnv env x (if isLeft then a else b)) : BoxStripSub fnEnv env x (boxUnion a b) := by
  refine ⟨by rw [hSub.1, boxUnion_length, hLen, max_self]; cases isLeft <;> simp [hLen], fun d xi ui hxi hui => ?_⟩
  have hd : d < a.length := by have := (List.getElem?_eq_some_iff.mp hxi).1; have := hSub.1; cases isLeft <;> simp_all
  have hGetU : (boxUnion a b)[d]? = some (emptyAwareIntervalUnion a[d] (b[d]'(by omega))) := by
    simp [boxUnion, List.getElem?_range (show d < max a.length b.length by omega), List.getElem?_eq_getElem hd, List.getElem?_eq_getElem (show d < b.length by omega)]
  rw [hGetU, Option.some.injEq] at hui; subst ui
  exact ivStripSub_emptyAwareUnion_both isLeft (List.all_eq_true.mp hBA _ (List.getElem_mem hd)) (List.all_eq_true.mp hBB _ (List.getElem_mem (by omega)))
    (hSA _ (List.getElem_mem hd)) (hSB _ (List.getElem_mem (by omega))) (by cases isLeft <;> exact hSub.2 d xi _ hxi (List.getElem?_eq_getElem (by simp; omega)))
end StripSubHelpers

theorem ivStripSub_emptyAwareUnion_left {fnEnv : PureExprEnv} {env : Env} {x a b : IntervalExpr}
    (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b)
    (hSub : IvStripSub fnEnv env x a) :
    IvStripSub fnEnv env x (emptyAwareIntervalUnion a b) :=
  ivStripSub_emptyAwareUnion_both true hBA hBB hSA hSB hSub

theorem ivStripSub_emptyAwareUnion_right {fnEnv : PureExprEnv} {env : Env} {x a b : IntervalExpr}
    (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b)
    (hSub : IvStripSub fnEnv env x b) :
    IvStripSub fnEnv env x (emptyAwareIntervalUnion a b) :=
  ivStripSub_emptyAwareUnion_both false hBA hBB hSA hSB hSub

theorem boxStripSub_boxUnion_left {fnEnv : PureExprEnv} {env : Env} {x a b : BoxExpr}
    (hLen : a.length = b.length)
    (hBA : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hSA : BoxSafe (fun _ => True) a) (hSB : BoxSafe (fun _ => True) b)
    (hSub : BoxStripSub fnEnv env x a) :
    BoxStripSub fnEnv env x (boxUnion a b) :=
  boxStripSub_boxUnion_aux true hLen hBA hBB hSA hSB hSub

theorem boxStripSub_boxUnion_right {fnEnv : PureExprEnv} {env : Env} {x a b : BoxExpr}
    (hLen : a.length = b.length)
    (hBA : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hSA : BoxSafe (fun _ => True) a) (hSB : BoxSafe (fun _ => True) b)
    (hSub : BoxStripSub fnEnv env x b) :
    BoxStripSub fnEnv env x (boxUnion a b) :=
  boxStripSub_boxUnion_aux false hLen hBA hBB hSA hSB hSub

theorem stripAndIntersectReq_covers_sub_and_par {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {sub req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {fnEnv : PureExprEnv} {env : Env}
    (hSub : BoxStripSub fnEnv env sub req) :
    BoxCoversSubAndPar fnEnv env sub parRaw (stripAndIntersectReq ap r omvs req parRaw) := by
  intro eOut hEvOut; have hDim := fun d (hd : d < parRaw.length) => stripAndIntersectReq_dim_eval hLen hReqB hParB hReqS hParS hEvOut hd
  obtain ⟨ePar, hEvPar⟩ := evalPureBox_of_getElem?_ok parRaw fun d iv hd => by
    have hdLt := (List.getElem?_eq_some_iff.mp hd).1; obtain ⟨_, _, _, _, _, hEvP, _⟩ := hDim d hdLt
    exact ⟨_, (Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hd]) : parRaw[d] = iv) ▸ hEvP⟩
  refine ⟨ePar, hEvPar, fun d iv hsD => ?_⟩
  have hd : d < parRaw.length := by have := (List.getElem?_eq_some_iff.mp hsD).1; have := hSub.1; omega
  obtain ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hGetO⟩ := hDim d hd; have hIvSub := hSub.2 d iv _ hsD (List.getElem?_eq_getElem (by omega))
  obtain ⟨k, hk, oiSub, hEvSub, hSubCh⟩ : ∃ k ≤ 16, ∃ oiSub, evalPureInterval fnEnv env (stripEmptyGuardReqAux k iv) = .ok oiSub ∧ OptIntervalSubset oiSub (some loA, some hiA) := by
    split at hEvCh; · exact hIvSub.2 16 _ hEvCh
    exact let ⟨oiS, hEvS, hSS⟩ := hIvSub.1 _ hEvCh; ⟨0, Nat.zero_le 16, oiS, hEvS, hSS⟩
  refine ⟨k, hk, oiSub, hEvSub, fun oiP oiR hGetP hGetR x hxSub hxP => ?_⟩
  obtain ⟨oiP', hGetP', hEvP'⟩ := (evalPureBox_getElem?_ok hEvPar).2 d _ (List.getElem?_eq_getElem hd)
  rw [hGetP, Option.some.injEq] at hGetP'; subst oiP'; rw [hEvP, Except.ok.injEq] at hEvP'; subst oiP; rw [hGetO, Option.some.injEq] at hGetR; subst oiR
  exact (optIntervalIntersect_contains_iff ..).mpr ⟨optIntervalSubset_contains hSubCh hxSub, hxP⟩

theorem boxIntersect_covers_sub_and_par {sub req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {fnEnv : PureExprEnv} {env : Env}
    (hSub : BoxStripSub fnEnv env sub req) :
    BoxCoversSubAndPar fnEnv env sub parRaw (boxIntersect req parRaw) := by
  intro eOut hEvOut; obtain ⟨eReq, ePar, hEvReq, hEvPar, _⟩ := evalPureBox_boxIntersect_inv hLen hReqB hParB hReqS hParS hEvOut
  refine ⟨ePar, hEvPar, fun d iv hsD => ?_⟩
  have hd : d < parRaw.length := by have := (List.getElem?_eq_some_iff.mp hsD).1; have := hSub.1; omega
  have hrD : req[d]? = some (req[d]'(by omega)) := List.getElem?_eq_getElem (by omega); have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
  obtain ⟨oiR, _, hEvR⟩ := (evalPureBox_getElem?_ok hEvReq).2 d _ hrD; obtain ⟨oiP, hGetPar, hEvP⟩ := (evalPureBox_getElem?_ok hEvPar).2 d _ hpD
  obtain ⟨oiSub, hEvSub, hSubI⟩ := (hSub.2 d iv _ hsD hrD).1 _ hEvR
  refine ⟨0, Nat.zero_le 16, oiSub, hEvSub, fun oiP' oiO' hGP hGO x hxSub hxP => ?_⟩
  obtain ⟨oiO2, hGO2, hEvO2⟩ := (evalPureBox_getElem?_ok hEvOut).2 d (IntervalExpr.intersect (req[d]'(by omega)) parRaw[d]) (by simp [boxIntersect, List.getElem?_range (show d < max req.length parRaw.length by omega), hrD, hpD])
  rw [evalPureInterval_intersect (hParS _ (List.mem_of_getElem? hpD)) hEvR hEvP, Except.ok.injEq] at hEvO2
  rw [hGetPar, Option.some.injEq] at hGP; rw [hGO, Option.some.injEq] at hGO2; subst oiP' oiO2 hEvO2
  exact (optIntervalIntersect_contains_iff ..).mpr ⟨optIntervalSubset_contains hSubI hxSub, hxP⟩

theorem slideOutputDims_emptyReplicate (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var)) (f : Func) (sym : Var)
    (n : Nat) (allCons isTiled stepTotalOk : Bool) (st : LoopFoldState) (curB : BoxExpr) :
    ((List.replicate n emptyIntervalExpr).zipIdx).foldl
      (slideDimStep ap sa origLMin? ancOMV f sym (List.replicate n emptyIntervalExpr) allCons isTiled stepTotalOk)
      (st, curB) = (st, curB) := by
  have hNm : intervalMentionsVar sa.loopVar emptyIntervalExpr = false := by simp [intervalMentionsVar, emptyIntervalExpr, exprMentionsVar]
  have go : ∀ (items : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr), (∀ p ∈ items, p.1 = emptyIntervalExpr) →
      items.foldl (slideDimStep ap sa origLMin? ancOMV f sym (List.replicate n emptyIntervalExpr) allCons isTiled stepTotalOk) acc = acc := by
    intro items; induction items with | nil => intro _ _; rfl | cons p rest ih =>
      intro ⟨s, cb⟩ hall; rcases p with ⟨iv, d⟩; have : iv = emptyIntervalExpr := hall (iv, d) List.mem_cons_self; subst iv
      simpa [slideDimStep, hNm] using ih (s, cb) fun q hq => hall q (List.mem_cons_of_mem _ hq)
  exact go _ (st, curB) fun p hp => by obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hp; simp [List.getElem_zipIdx]

/-! ### Auxiliary Lemmas for Sliding & Folding Certification -/

theorem intervalMentionsVar_eq_false_iff {v : Var} {iv : IntervalExpr} :
    intervalMentionsVar v iv = false ↔
      (∀ e, iv.min = some e → exprMentionsVar v e = false) ∧
      (∀ e, iv.max = some e → exprMentionsVar v e = false) := by
  unfold intervalMentionsVar; cases iv.min <;> cases iv.max <;> simp

theorem evalPureInterval_set_nonmention {fnEnv : PureExprEnv} {env : Env}
    {v : Var} {val : RuntimeVal} {iv : IntervalExpr}
    (hnm : intervalMentionsVar v iv = false) :
    evalPureInterval fnEnv (env.set v val) iv = evalPureInterval fnEnv env iv := by
  obtain ⟨hMin, hMax⟩ := intervalMentionsVar_eq_false_iff.mp hnm
  unfold evalPureInterval; cases h1 : iv.min <;> cases h2 : iv.max <;> simp [evalPureInt_set_nonmention, hMin, hMax, h1, h2]

theorem boxMentionsVarExcept_eq_false_imp {v : Var} {skip : Nat} {box : BoxExpr}
    (hF : boxMentionsVarExcept v skip box = false) {d : Nat} (hne : d ≠ skip)
    {iv : IntervalExpr} (hGet : box[d]? = some iv) :
    intervalMentionsVar v iv = false := by
  have hMem : (iv, d) ∈ box.zipIdx := List.mem_of_getElem? (by simp [List.getElem?_zipIdx, hGet] : (box.zipIdx)[d]? = some (iv, d))
  simp only [boxMentionsVarExcept, List.any_eq_false, Bool.and_eq_true, bne_iff_ne] at hF
  cases hM : intervalMentionsVar v iv <;> [rfl; exact absurd ⟨hne, hM⟩ (hF (iv, d) hMem)]

theorem isAlwaysIntVar_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hwf : ap.spec.loops.TreeWellFormed) (hb : b < ap.spec.loops.size)
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {v : Var}
    (h : isAlwaysIntVar ap a omvs₁ v = true) :
    isAlwaysIntVar ap b omvs₂ v = true := by
  have ha := Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hwf hb hab) hb
  have hAnc : ∀ x, ap.spec.loops.isAncestor x a = true → ap.spec.loops.isAncestor x b = true :=
    fun x hx => (LoopNest.isAncestor_iff_Ancestor hwf hb).mpr (LoopNest.Ancestor.trans ((LoopNest.isAncestor_iff_Ancestor hwf ha).mp hx) hab)
  simp only [isAlwaysIntVar, Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at h ⊢
  rcases h with ((h1 | h2) | ⟨i, hi, hA, hEq⟩) | ⟨p, hM, hA, hEq⟩
  · exact .inl (.inl (.inl h1))
  · exact .inl (.inl (.inr h2))
  · exact .inl (.inr ⟨i, hi, hAnc _ hA, hEq⟩)
  · exact .inr ⟨p, hSub _ hM, hAnc _ hA, hEq⟩

theorem exprAlwaysInt_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hwf : ap.spec.loops.TreeWellFormed) (hb : b < ap.spec.loops.size)
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {e : Expr}
    (hnb : exprHasNoBufField e = true)
    (h : exprAlwaysInt ap a omvs₁ e = true) :
    exprAlwaysInt ap b omvs₂ e = true := by
  simp only [exprAlwaysInt, Bool.not_eq_true']
  cases hu : exprUsesVarPred (fun v => !isAlwaysIntVar ap b omvs₂ v) e with
  | false => rfl
  | true => obtain ⟨v, _, hvm⟩ := exprUsesVarPred_imp_mentionsVar e hu
            have := isAlwaysIntVar_mono hwf hb hab hSub (exprAlwaysInt_imp hnb h hvm); simp_all

theorem intervalAlwaysInt_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hwf : ap.spec.loops.TreeWellFormed) (hb : b < ap.spec.loops.size)
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {iv : IntervalExpr}
    (hT : isTotalArithInterval iv = true)
    (h : intervalAlwaysInt ap a omvs₁ iv = true) :
    intervalAlwaysInt ap b omvs₂ iv = true := by
  rcases iv with ⟨_ | loE, _ | hiE⟩ <;> simp [isTotalArithInterval] at hT
  simp only [intervalAlwaysInt, Bool.and_eq_true] at h ⊢
  exact ⟨exprAlwaysInt_mono hwf hb hab hSub (isTotalArithExpr_noBufField hT.1) h.1,
         exprAlwaysInt_mono hwf hb hab hSub (isTotalArithExpr_noBufField hT.2) h.2⟩

theorem intEnvWithOMV_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {env : Env}
    (h : IntEnvWithOMV ap b omvs₂ env) :
    IntEnvWithOMV ap a omvs₁ env :=
  ⟨h.1, h.2.1, fun r' hr1 hrAnc => h.2.2.1 r' hr1 (LoopNest.Ancestor.trans hrAnc hab),
   fun r' mv hMem hrAnc => h.2.2.2 r' mv (hSub _ hMem) (LoopNest.Ancestor.trans hrAnc hab)⟩

theorem intEnvWithOMV_set_nonmem {ap : AnalyzedPipeline} {r : LoopRef}
    (ha : AnalyzedValid ap.spec ap) (hr : r < ap.spec.loops.size)
    {omvs : List (LoopRef × Var)} {env : Env}
    (hEnv : IntEnvWithOMV ap r omvs env) {v : Var} {val : RuntimeVal}
    (hFresh : ap.nextVarId ≤ v.id)
    (hNotOmv : ∀ p ∈ omvs, p.2 ≠ v) :
    IntEnvWithOMV ap r omvs (env.set v val) := by
  have hv := ha.resolved_valid; have := ha.san_next_le; have := ha.san_wf.init_le; have := hv.nextVarId_eq; have := ha.san_init
  exact ⟨fun w hw => by have := mem_args_le_specMaxVarId hw; have : 0 < ap.spec.loops.size := Nat.succ_pos _; rw [Env.set_ne _ _ (by var_omega)]; exact hEnv.1 w hw,
    fun p hp => by have := (ha.san_wf.repl_bounds p hp).2.1; rw [Env.set_ne _ _ (by var_omega)]; exact hEnv.2.1 p hp,
    fun a ha1 hAnc => by have := resolved_loopVars_fresh hv ha1 (Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hv.tree_wf hr hAnc) hr); rw [Env.set_ne _ _ (by var_omega)]; exact hEnv.2.2.1 a ha1 hAnc,
    fun a mv hM hAnc => by rw [Env.set_ne _ _ (hNotOmv (a, mv) hM)]; exact hEnv.2.2.2 a mv hM hAnc⟩

theorem intEnvWithOMV_set_loopVar {ap : AnalyzedPipeline} {r : LoopRef}
    (ha : AnalyzedValid ap.spec ap) (hr1 : 1 ≤ r) (hr : r < ap.spec.loops.size)
    {omvs : List (LoopRef × Var)} {parEnv : Env}
    (hPar : IntEnvWithOMV ap (ap.spec.loops.parentOf r) omvs parEnv)
    (hOmvsFresh : ∀ p ∈ omvs, ap.nextVarId ≤ p.2.id)
    (hOmvsNeR : ∀ p ∈ omvs, p.1 ≠ r)
    (x : Int) :
    IntEnvWithOMV ap r omvs (parEnv.set (ap.resolved.loopVar r) (.int x)) := by
  have hv := ha.resolved_valid; have := resolved_loopVars_fresh hv hr1 hr; have := ha.san_next_le
  have := ha.san_wf.init_le; have := ha.san_init; have := hv.baseVarId_eq
  refine ⟨fun w hw => by have := mem_args_le_specMaxVarId hw; rw [Env.set_ne _ _ (by var_omega)]; exact hPar.1 w hw,
    fun p hp => by have := (ha.san_wf.repl_bounds p hp).1; rw [Env.set_ne _ _ (by var_omega)]; exact hPar.2.1 p hp,
    fun a ha1 hAnc => ?_, fun a mv hM hAnc => by have := hOmvsFresh (a, mv) hM; rw [Env.set_ne _ _ (by dsimp at *; var_omega)]; exact hPar.2.2.2 a mv hM (LoopNest.Ancestor_parentOf_of_ne (hOmvsNeR (a, mv) hM) hAnc).2⟩
  by_cases har : a = r
  · exact ⟨x, by subst har; simp [Env.set]⟩
  · have haLt := Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hv.tree_wf hr hAnc) hr
    rw [Env.set_ne _ _ (by rw [hv.loopVar_eq a haLt, hv.loopVar_eq r hr]; dsimp [LoopRef] at har; var_omega)]
    exact hPar.2.2.1 a ha1 (LoopNest.Ancestor_parentOf_of_ne har hAnc).2

theorem intEnvWithOMV_set_omv_loopVar {ap : AnalyzedPipeline} {r : LoopRef}
    (ha : AnalyzedValid ap.spec ap) (hr1 : 1 ≤ r) (hr : r < ap.spec.loops.size)
    {omvs : List (LoopRef × Var)} {parEnv : Env}
    (hPar : IntEnvWithOMV ap (ap.spec.loops.parentOf r) omvs parEnv)
    (hOmvsFresh : ∀ p ∈ omvs, ap.nextVarId ≤ p.2.id)
    (hOmvsNeR : ∀ p ∈ omvs, p.1 ≠ r)
    {mv : Var} (hMvFresh : ap.nextVarId ≤ mv.id) (hMvNotOmv : ∀ p ∈ omvs, p.2 ≠ mv)
    (lbLo x : Int) :
    IntEnvWithOMV ap r ((r, mv) :: omvs) ((parEnv.set mv (.int lbLo)).set (ap.resolved.loopVar r) (.int x)) := by
  have hv := ha.resolved_valid; have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hr) hr
  have hBase := intEnvWithOMV_set_loopVar ha hr1 hr (intEnvWithOMV_set_nonmem ha hParLt hPar (val := .int lbLo) hMvFresh hMvNotOmv) hOmvsFresh hOmvsNeR x
  have hMvNeLv : mv ≠ ap.resolved.loopVar r := by have := resolved_loopVars_fresh hv hr1 hr; have := ha.san_next_le; have := ha.san_wf.init_le; have := ha.san_init; var_omega
  refine ⟨hBase.1, hBase.2.1, hBase.2.2.1, fun a mv' hM hAnc => (List.mem_cons.mp hM).elim (fun hEq => ?_) (fun hOld => hBase.2.2.2 a mv' hOld hAnc)⟩
  rcases Prod.mk.inj hEq with ⟨_, rfl⟩; exact ⟨lbLo, by rw [Env.set_ne _ _ hMvNeLv]; simp [Env.set]⟩

theorem allConsumersInLoop_imp {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size) {sym : Var}
    (hAll : allConsumersInLoop ap r sym = true) :
    sym ∉ spec.outputs ∧
    ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = sym) →
      spec.loops.Ancestor r (ap.resolved.computeAt g.id) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  simp only [allConsumersInLoop, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, List.all_eq_true] at hAll
  refine ⟨hAll.1, fun g hg ⟨inp, hinp, hEq⟩ => ?_⟩
  have hG := hAll.2 g hg; simp only [Bool.or_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq] at hG
  exact hG.elim (fun h => absurd hEq (h inp hinp)) ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid g hg).2.1).mp)

theorem isSlideFoldCandidate_imp {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {bfs : List BufferFoldInfo} {sym : Var}
    (hCand : isSlideFoldCandidate ap r bfs sym = true) :
    ∃ n bf, ap.findNode? sym = some n ∧
      findBufFoldList? bfs sym = some bf ∧
      n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false ∧
      spec.loops.Ancestor n.storeAt (spec.loops.parentOf r) ∧
      bf.slideInfo? = none ∧
      (∀ prod copyOp, spec.findProducer? sym = some prod → prod.kind ≠ .copy copyOp false) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec; unfold isSlideFoldCandidate at hCand
  cases hn : ap.findNode? sym <;> simp only [hn] at hCand; · simp at hCand
  cases hbf : findBufFoldList? bfs sym <;> simp only [hbf] at hCand; · simp at hCand
  simp only [Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at hCand
  exact ⟨_, _, rfl, rfl, hCand.1.1.1.1.1.1, hCand.1.1.1.1.1.2, hCand.1.1.1.1.2,
    (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hr) hr)).mp hCand.1.2,
    hCand.2, fun prod copyOp hP hK => by have hU := hCand.1.1.2; simp [isUnpaddedCopyProducer, hP, hK] at hU⟩

theorem evalPureInt_prevHi_spec {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {step rawHi : Expr}
    (hStepT : isTotalArithExpr step = true) (hStepAI : exprAlwaysInt ap 0 [] step = true)
    (hHiT : isTotalArithExpr rawHi = true) (hHiAI : exprAlwaysInt ap r omvs rawHi = true) :
    let lv := ap.resolved.loopVar r
    let prevHi := substVar lv (.sub (.var lv) step) rawHi
    isTotalArithExpr prevHi = true ∧
    exprAlwaysInt ap r omvs prevHi = true ∧
    exprMentionsVar lv step = false ∧
    ∀ (fnEnv : PureExprEnv) (baseEnv : Env) (x stepVal : Int),
      (∀ v, isAlwaysIntVar ap r omvs v = true → v ≠ lv → ∃ val : Int, baseEnv v = some (.int val)) →
      evalPureInt fnEnv baseEnv step = .ok stepVal →
      evalPureInt fnEnv (baseEnv.set lv (.int x)) prevHi =
        evalPureInt fnEnv (baseEnv.set lv (.int (x - stepVal))) rawHi := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec; intro lv prevHi
  have hStepNoLv : exprMentionsVar lv step = false := by
    cases hm : exprMentionsVar lv step with | false => rfl | true =>
      exfalso; rcases isAlwaysIntVar_imp_okVar ha (Nat.succ_pos _) (exprAlwaysInt_imp (isTotalArithExpr_noBufField hStepT) hStepAI hm) with hB | ⟨_, _, hM, _, _⟩
      · have := resolved_loopVars_fresh hv hr1 hr
        rcases hB.2.2 with h1 | ⟨_, _, _, hAnc0, _⟩ | h3
        · dsimp only [lv] at h1; omega
        · have := LoopNest.Ancestor_le hv.tree_wf (Nat.succ_pos _) hAnc0; dsimp [LoopRef] at *; omega
        · dsimp only [lv] at h3; omega
      · simp at hM
  have hSubT : isTotalArithExpr (.sub (.var lv) step) = true := by simp [Expr.sub, isTotalArithExpr, hStepT]
  have hLvAI : isAlwaysIntVar ap r omvs lv = true := by
    simp only [isAlwaysIntVar, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
    exact .inl (.inr ⟨r - 1, List.mem_range.mpr (by dsimp [LoopRef] at *; omega),
      by rw [Nat.sub_add_cancel hr1]; exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hr).mpr (LoopNest.Ancestor.refl r), by rw [Nat.sub_add_cancel hr1]⟩)
  have hStepAIr : exprAlwaysInt ap r omvs step = true :=
    exprAlwaysInt_mono hv.tree_wf hr (LoopNest.root_ancestor hv.tree_wf hr) (by simp) (isTotalArithExpr_noBufField hStepT) hStepAI
  have hPrevAI : exprAlwaysInt ap r omvs prevHi = true := by
    simp only [exprAlwaysInt, Bool.not_eq_true']
    cases hu : exprUsesVarPred (fun v => !isAlwaysIntVar ap r omvs v) prevHi with | false => rfl | true =>
      obtain ⟨v, _, hvm⟩ := exprUsesVarPred_imp_mentionsVar prevHi hu
      rcases exprMentionsVar_substVar rawHi hHiT hvm with ⟨hmHi, _⟩ | ⟨_, hmRep⟩
      · have := exprAlwaysInt_imp (isTotalArithExpr_noBufField hHiT) hHiAI hmHi; simp_all
      · simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true, beq_iff_eq] at hmRep
        rcases hmRep with rfl | hmSt <;> [simp_all; (have := exprAlwaysInt_imp (isTotalArithExpr_noBufField hStepT) hStepAIr hmSt; simp_all)]
  refine ⟨isTotalArithExpr_substVar hSubT hHiT, hPrevAI, hStepNoLv, fun fnEnv baseEnv x stepVal _ hEvStep => ?_⟩
  have hEvRep : evalPureInt fnEnv (baseEnv.set lv (.int x)) (.sub (.var lv) step) = .ok (x - stepVal) :=
    evalPureInt_binOp (op := .sub) (isTotalArithExpr_isPure hStepT) (evalPureInt_var_ok (by simp [Env.set])) (by rw [evalPureInt_set_nonmention _ _ _ hStepNoLv]; exact hEvStep)
  rw [evalPureInt_substVar hSubT hEvRep hHiT]; congr 1; funext w; by_cases hw : w = lv <;> simp [Env.set, hw]

/-! ### Modular Invariant Predicates for `slideAndFold` Certification -/

/-- Validated per-dimension fold entry relative to a lookup of `rawBounds` and `origMinVars`. -/
def DimFoldValidAt (ap : AnalyzedPipeline)
    (rawAt : LoopRef → Var → Option BoxExpr)
    (omvsAt : LoopRef → List (LoopRef × Var))
    (b : BufferExpr) (d : Nat) (fi : DimFoldInfo) : Prop :=
  fi.factor > 0 ∧
  fi.loopRef < ap.spec.loops.size ∧
  ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) fi.loopRef ∧
  (∀ prod, ap.spec.findProducer? b.sym = some prod →
    ap.spec.loops.Ancestor fi.loopRef (ap.resolved.computeAt prod.id)) ∧
  (fi.loopRef ≠ ap.resolved.storeAt b.sym →
    1 ≤ fi.loopRef ∧
    ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf fi.loopRef) ∧
    (∀ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ap.spec.loops.Ancestor fi.loopRef (ap.resolved.computeAt g.id)) ∧
    (∀ prod copyOp, ap.spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false)) ∧
  (∀ rawB, rawAt fi.loopRef b.sym = some rawB →
    ∀ fnEnv env eRaw,
      IntEnvWithOMV ap fi.loopRef (omvsAt fi.loopRef) env →
      (∀ sa, 1 ≤ fi.loopRef → ap.findScope? fi.loopRef = some sa →
        ∃ s : Int, evalPureInt fnEnv env sa.step = .ok s) →
      evalPureBox fnEnv env rawB = .ok eRaw →
      ∀ lo hi, eRaw[d]? = some (some lo, some hi) → hi - lo + 1 ≤ fi.factor)

/-- Validated per-buffer slide entry for a finalized loop `si.loopRef`. -/
def SlideValidAt (ap : AnalyzedPipeline)
    (sfiAt : LoopRef → Option ScopeFoldInfo)
    (omvsAt : LoopRef → List (LoopRef × Var))
    (b : BufferExpr) (si : SlideInfo) : Prop :=
  1 ≤ si.loopRef ∧ si.loopRef < ap.spec.loops.size ∧
  ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf si.loopRef) ∧
  (∀ prod, ap.spec.findProducer? b.sym = some prod →
    ap.spec.loops.Ancestor si.loopRef (ap.resolved.computeAt prod.id) ∧
    (ap.resolved.computeAt prod.id = si.loopRef ∨
      ∃ c, ap.spec.loops.directChildOf si.loopRef (ap.resolved.computeAt prod.id) = some c ∧
        ∃ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          ¬ ap.spec.loops.Ancestor c (ap.resolved.computeAt g.id))) ∧
  si.dim < b.dims.length ∧
  (∀ d, (b.sym, d) ∉ ap.resolved.loopCrops si.loopRef) ∧
  ∀ sa sfi rawB curB,
    ap.findScope? si.loopRef = some sa →
    sfiAt si.loopRef = some sfi →
    getBoxAssoc sfi.rawBounds b.sym = some rawB →
    getBoxAssoc sfi.curBounds b.sym = some curB →
    (∀ d', d' ≠ si.dim → ∀ iv, rawB[d']? = some iv →
      intervalMentionsVar sa.loopVar iv = false ∧ curB[d']? = some iv) ∧
    ∃ rawD curD, rawB[si.dim]? = some rawD ∧ curB[si.dim]? = some curD ∧
      ∀ fnEnv parEnv stepVal lbLo lbHi,
        IntEnvWithOMV ap (ap.spec.loops.parentOf si.loopRef) (omvsAt (ap.spec.loops.parentOf si.loopRef)) parEnv →
        evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
        evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
        let envAt : Int → Env := fun x =>
          match sfi.origMinVar? with
          | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
          | none => parEnv.set sa.loopVar (.int x)
        (∀ x : Int, ∃ rLo rHi sLo,
          evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) ∧
          evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) ∧
          rLo ≤ sLo) ∧
        (∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
          evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
          evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
          rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂) ∧
        (∀ rLo rHi sLo,
          evalPureInterval fnEnv (envAt lbLo) rawD = .ok (some rLo, some rHi) →
          evalPureInterval fnEnv (envAt lbLo) curD = .ok (some sLo, some rHi) →
          sLo ≤ rLo) ∧
        (∀ x pLo pHi rLo rHi sLo, lbLo < x →
          evalPureInterval fnEnv (envAt (x - stepVal)) rawD = .ok (some pLo, some pHi) →
          evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) →
          evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) →
          sLo ≤ max rLo (pHi + 1))

/-- Intermediate sliding certificate for a buffer slid in the active loop `sa.ref` while
    `curShift` and `origMinVar?` may still grow from later outputs in the same loop. -/
def SlidePendingInLoop (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLoopBounds : IntervalExpr) (ancOMV : List (LoopRef × Var))
    (rawMap curMap : List (Var × BoxExpr))
    (curShift : Int) (origMinVar? : Option Var) (b : BufferExpr) (d : Nat) : Prop :=
  let r := sa.ref
  let lv := sa.loopVar
  let curOMV := match origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
  ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf r) ∧
  (∀ prod, ap.spec.findProducer? b.sym = some prod →
    ap.spec.loops.Ancestor r (ap.resolved.computeAt prod.id) ∧
    (ap.resolved.computeAt prod.id = r ∨
      ∃ c, ap.spec.loops.directChildOf r (ap.resolved.computeAt prod.id) = some c ∧
        ∃ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          ¬ ap.spec.loops.Ancestor c (ap.resolved.computeAt g.id))) ∧
  d < b.dims.length ∧
  (∀ d', (b.sym, d') ∉ ap.resolved.loopCrops r) ∧
  ∀ rawB curB,
    getBoxAssoc rawMap b.sym = some rawB →
    getBoxAssoc curMap b.sym = some curB →
    (∀ d', d' ≠ d → ∀ iv, rawB[d']? = some iv →
      intervalMentionsVar lv iv = false ∧ curB[d']? = some iv) ∧
    ∃ rawLo rawHi curLo,
      rawB[d]? = some ⟨some rawLo, some rawHi⟩ ∧
      curB[d]? = some ⟨some curLo, some rawHi⟩ ∧
      isTotalArithExpr rawLo = true ∧ isTotalArithExpr rawHi = true ∧
      isTotalArithExpr sa.step = true ∧ exprAlwaysInt ap 0 [] sa.step = true ∧
      exprAlwaysInt ap r curOMV rawLo = true ∧ exprAlwaysInt ap r curOMV rawHi = true ∧
      isMonoNonDec lv rawLo = true ∧ isMonoNonDec lv rawHi = true ∧
      let prevHi := substVar lv (.sub (.var lv) sa.step) rawHi
      let newMin := Expr.max rawLo (.add prevHi (.const 1))
      ((curLo = newMin ∧
        ∃ origMin sh₀ sh,
          origLoopBounds.min = some origMin ∧
          exprMentionsVar lv origMin = false ∧
          0 ≤ sh ∧ sh ≤ curShift ∧
          findWarmupShift lv sa.step origMin sh₀ ⟨some rawLo, some rawHi⟩ = some sh) ∨
       (∃ mv, origMinVar? = some mv ∧
          curLo = Expr.select (.le (.var lv) (.var mv)) rawLo newMin))

def slideBaseEnv (origMinVar? : Option Var) (parEnv : Env) (lbLo : Int) : Env :=
  match origMinVar? with
  | some mv => parEnv.set mv (.int lbLo)
  | none => parEnv

private theorem evalPureInt_slideBaseEnv_eq {ap : AnalyzedPipeline} (ha : AnalyzedValid ap.spec ap)
    {r : LoopRef} {ancOMV : List (LoopRef × Var)} (origMinVar? : Option Var) {fnEnv : PureExprEnv} {parEnv : Env} {lbLo : Int} {e : Expr}
    (hMvFresh : ∀ mv, origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ ∀ p ∈ ancOMV, p.2.id < mv.id)
    (hOk : ∀ v, exprMentionsVar v e = true → OkVarWithOMV ap r ancOMV v) :
    evalPureInt fnEnv (slideBaseEnv origMinVar? parEnv lbLo) e = evalPureInt fnEnv parEnv e := by
  cases origMinVar? with | none => rfl | some mv =>
    refine evalPureInt_set_nonmention _ _ _ (by cases hm : exprMentionsVar mv e with | false => rfl | true =>
      exfalso; obtain ⟨hMvF, hAncLt⟩ := hMvFresh mv rfl; have := ha.san_next_le
      rcases hOk mv hm with hB | ⟨a', mv', hM, _, hEq'⟩; · have := hB.1; omega
      have := hAncLt (a', mv') hM; dsimp at this; rw [← hEq'] at this; omega)

theorem slidePending_to_valid_clauses {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size) (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr}
    {ancOMV : List (LoopRef × Var)}
    (hAncFresh : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id)
    (hAncNeR : ∀ p ∈ ancOMV, p.1 ≠ sa.ref)
    {rawMap curMap : List (Var × BoxExpr)} {curShift : Int} {origMinVar? : Option Var}
    (hShiftNN : 0 ≤ curShift)
    (hMvFresh : ∀ mv, origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ ∀ p ∈ ancOMV, p.2 ≠ mv)
    (hOrigSafe : IntervalSafe (OkVarWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV) origLoopBounds)
    (hAncLtNext : ∀ mv, origMinVar? = some mv → ∀ p ∈ ancOMV, p.2.id < mv.id)
    {b : BufferExpr} {d : Nat}
    (hPend : SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap curMap curShift origMinVar? b d) :
    let finalLB : IntervalExpr :=
      if curShift > 0 then ⟨origLoopBounds.min.map (fun m => .sub m (.const curShift)), origLoopBounds.max⟩
      else origLoopBounds
    ∀ rawB curB,
      getBoxAssoc rawMap b.sym = some rawB →
      getBoxAssoc curMap b.sym = some curB →
      (∀ d', d' ≠ d → ∀ iv, rawB[d']? = some iv →
        intervalMentionsVar sa.loopVar iv = false ∧ curB[d']? = some iv) ∧
      ∃ rawD curD, rawB[d]? = some rawD ∧ curB[d]? = some curD ∧
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv finalLB = .ok (some lbLo, some lbHi) →
          let envAt : Int → Env := fun x => (slideBaseEnv origMinVar? parEnv lbLo).set sa.loopVar (.int x)
          (∀ x : Int, ∃ rLo rHi sLo,
            evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) ∧
            evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) ∧
            rLo ≤ sLo) ∧
          (∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
            evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
            evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
            rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂) ∧
          (∀ rLo rHi sLo,
            evalPureInterval fnEnv (envAt lbLo) rawD = .ok (some rLo, some rHi) →
            evalPureInterval fnEnv (envAt lbLo) curD = .ok (some sLo, some rHi) →
            sLo ≤ rLo) ∧
          (∀ x pLo pHi rLo rHi sLo, lbLo < x →
            evalPureInterval fnEnv (envAt (x - stepVal)) rawD = .ok (some pLo, some pHi) →
            evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) →
            evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) →
            sLo ≤ max rLo (pHi + 1)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec; intro finalLB rawB curB hRaw hCur
  obtain ⟨hOther, rawLo, rawHi, curLo, hGetR, hGetC, hLoT, hHiT, hStT, hStAI, hLoAI, hHiAI, hMonoLo, hMonoHi, hKind⟩ := hPend.2.2.2.2 rawB curB hRaw hCur
  refine ⟨hOther, ⟨some rawLo, some rawHi⟩, ⟨some curLo, some rawHi⟩, hGetR, hGetC, fun fnEnv parEnv stepVal lbLo lbHi hParEnv hEvStep _ hEvLB => ?_⟩
  let curOMV := omvOf sa.ref ancOMV origMinVar?; let baseEnv := slideBaseEnv origMinVar? parEnv lbLo; let envAt : Int → Env := fun x => baseEnv.set sa.loopVar (.int x)
  have hIntAt' : ∀ x, IntEnvWithOMV ap sa.ref curOMV (envAt x) := fun x => by
    dsimp only [envAt, baseEnv, curOMV, omvOf, slideBaseEnv]; rw [hLvEq]
    cases hO : origMinVar? with | none => exact intEnvWithOMV_set_loopVar ha hr1 hrLt hParEnv hAncFresh hAncNeR x | some mv => exact let ⟨hF, hN⟩ := hMvFresh mv hO; intEnvWithOMV_set_omv_loopVar ha hr1 hrLt hParEnv hAncFresh hAncNeR hF hN lbLo x
  have hBaseInt : ∀ v, isAlwaysIntVar ap sa.ref curOMV v = true → v ≠ sa.loopVar → ∃ val : Int, baseEnv v = some (.int val) := fun v hAI hne =>
    let ⟨val, hvEq⟩ := isAlwaysIntVar_imp_intEnv ha hrLt (hIntAt' 0) hAI; ⟨val, by dsimp only [envAt] at hvEq; rwa [Env.set_ne baseEnv (.int 0) hne] at hvEq⟩
  have hBaseStep : evalPureInt fnEnv baseEnv sa.step = .ok stepVal := by
    rw [evalPureInt_slideBaseEnv_eq (r := 0) (ancOMV := []) ha origMinVar? (fun mv hm => ⟨(hMvFresh mv hm).1, by simp⟩)
      (fun v hm => isAlwaysIntVar_imp_okVar ha (Nat.succ_pos _) (exprAlwaysInt_imp (isTotalArithExpr_noBufField hStT) hStAI hm))]; exact hEvStep
  obtain ⟨hPrevT, _, _, hEvalPrev⟩ := evalPureInt_prevHi_spec ha hr1 hrLt hStT hStAI hHiT hHiAI; rw [← hLvEq] at hPrevT hEvalPrev
  set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi; set newMin := Expr.max rawLo (.add prevHi (.const 1))
  have hEvalRaw : ∀ x, ∃ rLo rHi, evalPureInt fnEnv (envAt x) rawLo = .ok rLo ∧ evalPureInt fnEnv (envAt x) rawHi = .ok rHi := fun x =>
    ⟨_, _, (evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt (hIntAt' x) hLoT hLoAI).choose_spec, (evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt (hIntAt' x) hHiT hHiAI).choose_spec⟩
  have hEvalNewMin : ∀ x rLo pHi, evalPureInt fnEnv (envAt x) rawLo = .ok rLo → evalPureInt fnEnv (envAt (x - stepVal)) rawHi = .ok pHi → evalPureInt fnEnv (envAt x) newMin = .ok (max rLo (pHi + 1)) :=
    fun x rLo pHi hRlo hPhi => evalPureInt_binOp (op := .max) (by simp [Expr.add, isPureExpr, isTotalArithExpr_isPure hPrevT]) hRlo
      (evalPureInt_binOp (op := .add) rfl (by rw [hEvalPrev fnEnv baseEnv x stepVal hBaseInt hBaseStep]; exact hPhi) (evalPureInt_const ..))
  have hBndOf := fun (e : Expr) (hT : isTotalArithExpr e = true) (hAI : exprAlwaysInt ap sa.ref curOMV e = true) v hm hne =>
    hBaseInt v (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT) hAI hm) hne
  suffices ∃ f : Int → Int → Int → Int,
      (∀ x rLo pHi, evalPureInt fnEnv (envAt x) rawLo = .ok rLo → evalPureInt fnEnv (envAt (x - stepVal)) rawHi = .ok pHi → evalPureInt fnEnv (envAt x) curLo = .ok (f x rLo pHi)) ∧
      (∀ x rLo pHi, rLo ≤ f x rLo pHi) ∧ (∀ rLo pHi, evalPureInt fnEnv (envAt lbLo) rawLo = .ok rLo → evalPureInt fnEnv (envAt (lbLo - stepVal)) rawHi = .ok pHi → f lbLo rLo pHi ≤ rLo) ∧
      (∀ x rLo pHi, lbLo < x → f x rLo pHi ≤ max rLo (pHi + 1)) by
    obtain ⟨f, hEvF, hGe, hBase, hStep⟩ := this
    exact ⟨fun x => let ⟨rLo, rHi, h1, h2⟩ := hEvalRaw x; let ⟨_, pHi, _, hP⟩ := hEvalRaw (x - stepVal)
        ⟨rLo, rHi, f x rLo pHi, evalPureInterval_some_iff.mpr ⟨h1, h2⟩, evalPureInterval_some_iff.mpr ⟨hEvF x rLo pHi h1 hP, h2⟩, hGe x rLo pHi⟩,
      fun x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂ hle h1 h2 => ⟨(evalPureInt_isMono hle rawLo hLoT (hBndOf rawLo hLoT hLoAI) rLo₁ rLo₂ (evalPureInterval_some_iff.mp h1).1 (evalPureInterval_some_iff.mp h2).1).1 hMonoLo,
        (evalPureInt_isMono hle rawHi hHiT (hBndOf rawHi hHiT hHiAI) rHi₁ rHi₂ (evalPureInterval_some_iff.mp h1).2 (evalPureInterval_some_iff.mp h2).2).1 hMonoHi⟩,
      fun rLo _ sLo hEvR hEvC => by obtain ⟨_, pHi, _, hP⟩ := hEvalRaw (lbLo - stepVal); have hRlo := (evalPureInterval_some_iff.mp hEvR).1
                                    have hClo := (evalPureInterval_some_iff.mp hEvC).1; rw [hEvF lbLo rLo pHi hRlo hP, Except.ok.injEq] at hClo; subst sLo; exact hBase rLo pHi hRlo hP,
      fun x _ pHi rLo _ sLo hGt hEvP hEvR hEvC => by have hClo := (evalPureInterval_some_iff.mp hEvC).1
                                                     rw [hEvF x rLo pHi (evalPureInterval_some_iff.mp hEvR).1 (evalPureInterval_some_iff.mp hEvP).2, Except.ok.injEq] at hClo; subst sLo; exact hStep x rLo pHi hGt⟩
  rcases hKind with ⟨rfl, origMin, sh₀, sh, hOrigMin, hOrigNoLv, _, hShLe, hWS⟩ | ⟨mv, hOmvSome, rfl⟩
  · obtain ⟨_, _, s, hStepEq, _, hWSSound⟩ := findWarmupShift_sound hWS
    have : stepVal = s := by rw [hStepEq, evalPureInt_const] at hEvStep; exact (Except.ok.inj hEvStep).symm
    subst this
    obtain ⟨origLMinVal, hEvOrigPar, hLbLe⟩ : ∃ origLMinVal, evalPureInt fnEnv parEnv origMin = .ok origLMinVal ∧ lbLo ≤ origLMinVal - sh := by
      by_cases hPos : curShift > 0
      · simp only [finalLB, hPos, ↓reduceIte, hOrigMin, Option.map_some] at hEvLB
        obtain ⟨oVal, cVal, hEvO, hEvC, hEqSub⟩ := evalPureInt_binOp_inv (op := .sub) (.inr (.inl rfl)) rfl ((evalPureInterval_iff ..).mp hEvLB).1
        rw [evalPureInt_const, Except.ok.injEq] at hEvC; subst cVal; simp only [evalIntBinOp] at hEqSub; exact ⟨oVal, hEvO, by omega⟩
      · simp only [finalLB, hPos, ↓reduceIte] at hEvLB; have hEvM := ((evalPureInterval_iff ..).mp hEvLB).1; rw [hOrigMin] at hEvM; exact ⟨lbLo, hEvM, by omega⟩
    have hEvOrigBase : evalPureInt fnEnv baseEnv origMin = .ok origLMinVal := by
      rw [evalPureInt_slideBaseEnv_eq ha origMinVar? (fun mv hm => ⟨(hMvFresh mv hm).1, hAncLtNext mv hm⟩) (hOrigSafe.1 origMin hOrigMin).2.2]; exact hEvOrigPar
    refine ⟨fun _ rLo pHi => max rLo (pHi + 1), hEvalNewMin, fun _ _ _ => le_max_left _ _, fun rLo pHi hRlo hP => ?_, fun _ _ _ _ => le_rfl⟩
    have := hWSSound fnEnv baseEnv origLMinVal lbLo pHi rLo (by simp [isTotalArithInterval, hLoT, hHiT]) hOrigNoLv hEvOrigBase hLbLe
      (fun _ he => by simp at he; subst he; exact hBndOf rawLo hLoT hLoAI) (fun _ he => by simp at he; subst he; exact hBndOf rawHi hHiT hHiAI)
      (fun _ he => by simp at he; subst he; exact hP) (fun _ he => by simp at he; subst he; exact hRlo); dsimp only; omega
  · have hMvNeLv : mv ≠ sa.loopVar := by have := (hMvFresh mv hOmvSome).1; have := resolved_loopVars_fresh hv hr1 hrLt; have := ha.san_next_le; have := ha.san_wf.init_le; have := ha.san_init; rw [hLvEq]; var_omega
    have hNewMinP : isPureExpr newMin = true := by simp [newMin, Expr.max, Expr.add, isPureExpr, isTotalArithExpr_isPure hLoT, isTotalArithExpr_isPure hPrevT]
    refine ⟨fun x rLo pHi => if x ≤ lbLo then rLo else max rLo (pHi + 1), fun x rLo pHi hRlo hPhi => ?_,
      fun _ _ _ => by dsimp only; split <;> [exact le_rfl; exact le_max_left _ _], fun _ _ _ _ => by simp, fun x _ _ hGt => by simp [show ¬(x ≤ lbLo) by omega]⟩
    have hCond : evalPureInt fnEnv (envAt x) (.le (.var sa.loopVar) (.var mv)) = .ok (if x ≤ lbLo then 1 else 0) := by
      simpa [Expr.le, evalIntBinOp, ofBool, decide_eq_true_eq] using evalPureInt_binOp (fnEnv := fnEnv) (op := .le) rfl
        (evalPureInt_var_ok (by simp [envAt] : envAt x sa.loopVar = some (.int x)))
        (evalPureInt_var_ok (by simp [envAt, baseEnv, slideBaseEnv, hOmvSome, Env.set_ne _ _ hMvNeLv, Env.set] : envAt x mv = some (.int lbLo)))
    rw [evalPureInt_select (isTotalArithExpr_isPure hLoT) hNewMinP hCond]; by_cases hle : x ≤ lbLo <;> simp [hle, hRlo, hEvalNewMin x rLo pHi hRlo hPhi]

theorem boxEvalCovers_trans {fnEnv : PureExprEnv} {env : Env} {a b c : BoxExpr}
    (hab : BoxEvalCovers fnEnv env a b) (hbc : BoxEvalCovers fnEnv env b c)
    (hEvalB : ∀ eA, evalPureBox fnEnv env a = .ok eA → ∃ eB, evalPureBox fnEnv env b = .ok eB) :
    BoxEvalCovers fnEnv env a c := fun eA eC hA hC x hx =>
  let ⟨eB, hB⟩ := hEvalB eA hA; hbc eB eC hB hC x (hab eA eB hA hB x hx)

theorem boxEvalCovers_boxIntersect_left {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    (hLen : a.length = b.length)
    (hAB : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hAS : BoxSafe (fun _ => True) a) (hBS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv env (boxIntersect a b) a := fun _ _ hI hA c hc => by
  obtain ⟨eA', _, hA', _, hSub⟩ := evalPureBox_boxIntersect_inv hLen hAB hBB hAS hBS hI
  rw [hA, Except.ok.injEq] at hA'; subst eA'; exact ((hSub c).mp hc).1

theorem boxEvalCovers_boxIntersect_right {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    (hLen : a.length = b.length)
    (hAB : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hAS : BoxSafe (fun _ => True) a) (hBS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv env (boxIntersect a b) b := fun _ _ hI hB c hc => by
  obtain ⟨_, eB', _, hB', hSub⟩ := evalPureBox_boxIntersect_inv hLen hAB hBB hAS hBS hI
  rw [hB, Except.ok.injEq] at hB'; subst eB'; exact ((hSub c).mp hc).2

theorem evalPureBox_set_slidLo_imp_raw {fnEnv : PureExprEnv} {env : Env}
    {rawB : BoxExpr} {d : Nat} {rawLo rawHi slidLo : Expr}
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hSlidGe : ∀ sLo, evalPureInt fnEnv env slidLo = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo)
    {eC : List (Option Int × Option Int)}
    (hC : evalPureBox fnEnv env (rawB.set d ⟨some slidLo, some rawHi⟩) = .ok eC) :
    ∃ eR, evalPureBox fnEnv env rawB = .ok eR := by
  obtain ⟨_, hMapC⟩ := evalPureBox_getElem?_ok hC; have hdLt := (List.getElem?_eq_some_iff.mp hGet).1
  refine evalPureBox_of_getElem?_ok rawB fun dim iv hDim => if hdeq : dim = d then by
    subst hdeq; rw [hGet, Option.some.injEq] at hDim; subst iv
    obtain ⟨_, _, hEvC⟩ := hMapC dim ⟨some slidLo, some rawHi⟩ (by simp [hdLt])
    obtain ⟨sLo, _, _, hCL, hCH⟩ := evalPureInterval_some_inv hEvC; exact let ⟨_, hRLo, _⟩ := hSlidGe sLo hCL; ⟨_, evalPureInterval_some_iff.mpr ⟨hRLo, hCH⟩⟩
  else let ⟨oi, _, hEv⟩ := hMapC dim iv (by rw [List.getElem?_set_ne (Ne.symm hdeq), hDim]); ⟨oi, hEv⟩

theorem boxEvalCovers_set_slidLo {fnEnv : PureExprEnv} {env : Env}
    {rawB : BoxExpr} {d : Nat} {rawLo rawHi slidLo : Expr}
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hSlidGe : ∀ sLo, evalPureInt fnEnv env slidLo = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) :
    BoxEvalCovers fnEnv env (rawB.set d ⟨some slidLo, some rawHi⟩) rawB := by
  intro eC eR hC hR c hc dim lo? hi? hGetR
  obtain ⟨_, hMapC⟩ := evalPureBox_getElem?_ok hC; obtain ⟨hLenR, hMapR⟩ := evalPureBox_getElem?_ok hR
  have hDimLt : dim < rawB.length := by have := (List.getElem?_eq_some_iff.mp hGetR).1; omega
  have hdLt := (List.getElem?_eq_some_iff.mp hGet).1
  by_cases hdeq : dim = d
  · subst hdeq; obtain ⟨oiC, hGetC, hEvC⟩ := hMapC dim ⟨some slidLo, some rawHi⟩ (by simp [hdLt])
    obtain ⟨oiR, hGetR2, hEvR⟩ := hMapR dim _ hGet; rw [hGetR, Option.some.injEq] at hGetR2; subst oiR
    obtain ⟨sLo, sHi, rfl, hCL, hCH⟩ := evalPureInterval_some_inv hEvC; obtain ⟨rLo, hEvRLo, hLe⟩ := hSlidGe sLo hCL
    rw [evalPureInterval_some_iff.mpr ⟨hEvRLo, hCH⟩, Except.ok.injEq] at hEvR; rcases Prod.mk.inj hEvR with ⟨rfl, rfl⟩
    have hInC := hc dim (some sLo) (some sHi) hGetC
    exact ⟨fun lo hlo => by simp at hlo; subst lo; have := hInC.1 sLo rfl; omega, fun hi hhi => by simp at hhi; subst hi; exact hInC.2 sHi rfl⟩
  · obtain ⟨oiC, hGetC, hEvC⟩ := hMapC dim _ (by rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hDimLt])
    obtain ⟨oiR, hGetR2, hEvR⟩ := hMapR dim _ (List.getElem?_eq_getElem hDimLt)
    rw [hGetR, Option.some.injEq] at hGetR2; subst oiR; rw [hEvC, Except.ok.injEq] at hEvR; subst hEvR; exact hc dim lo? hi? hGetC

theorem evalPureInt_slidLo_ge_rawLo {fnEnv : PureExprEnv} {env : Env}
    {rawLo rhs : Expr} (hRawP : isPureExpr rawLo = true) (hRhsP : isPureExpr rhs = true) :
    (∀ sLo, evalPureInt fnEnv env (Expr.max rawLo rhs) = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) ∧
    (∀ cond sLo, evalPureInt fnEnv env (Expr.select cond rawLo (Expr.max rawLo rhs)) = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) := by
  have hMax : ∀ sLo, evalPureInt fnEnv env (Expr.max rawLo rhs) = .ok sLo → ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo :=
    fun _ hEv => let ⟨a, _, hA, _, hEq⟩ := evalPureInt_binOp_inv (op := .max) (.inr (.inr (.inr (.inr (.inr (.inr rfl)))))) hRhsP hEv; ⟨a, hA, by simp [evalIntBinOp] at hEq; omega⟩
  exact ⟨hMax, fun _ sLo hEv => (evalPureInt_select_inv hRawP (by simp [Expr.max, isPureExpr, hRawP, hRhsP]) hEv).elim (fun hT => ⟨sLo, hT, le_rfl⟩) (hMax sLo)⟩

private theorem evalPureBox_set_intersect_spec {fnEnv : PureExprEnv} {env : Env} {par : BoxExpr} {dim : Nat} {piv tile : IntervalExpr} {eSet : List (Option Int × Option Int)}
    (hGet : par[dim]? = some piv) (hPB : isBoundedInterval piv = true) (hTB : isBoundedInterval tile = true)
    (hPS : IntervalSafe (fun _ => True) piv) (hTS : IntervalSafe (fun _ => True) tile) (hSet : evalPureBox fnEnv env (par.set dim (IntervalExpr.intersect piv tile)) = .ok eSet) :
    ∃ ePar loT hiT, evalPureBox fnEnv env par = .ok ePar ∧ evalPureInterval fnEnv env tile = .ok (some loT, some hiT) ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eSet c ↔ MathBuf.CoordInOptBox ePar c ∧ OptIntervalContains (some loT, some hiT) (c.getD dim 0) := by
  obtain ⟨hLenS, hMapS⟩ := evalPureBox_getElem?_ok hSet; have hdLt := (List.getElem?_eq_some_iff.mp hGet).1
  obtain ⟨oiS, hGetES, hEvI⟩ := hMapS dim (IntervalExpr.intersect piv tile) (by simp [hdLt])
  obtain ⟨_, _, loT, hiT, hEvP, hEvT, hEqS⟩ := evalPureInterval_intersect_inv hPB hTB hPS hTS hEvI
  obtain ⟨ePar, hPar⟩ := evalPureBox_of_getElem?_ok par fun d iv hd => if h : d = dim then by subst h; rw [hGet, Option.some.injEq] at hd; exact ⟨_, hd ▸ hEvP⟩
    else let ⟨oi, _, hE⟩ := hMapS d iv (by rw [List.getElem?_set_ne (Ne.symm h), hd]); ⟨oi, hE⟩
  obtain ⟨_, hMapP⟩ := evalPureBox_getElem?_ok hPar
  refine ⟨ePar, loT, hiT, hPar, hEvT, fun c => ⟨fun hcS => ⟨boxEvalCovers_set_intersect hGet hPB hTB hPS hTS eSet ePar hSet hPar c hcS,
    ((optIntervalIntersect_contains_iff ..).mp (hEqS ▸ (by rcases oiS with ⟨l, h⟩; exact hcS dim l h hGetES : OptIntervalContains oiS (c.getD dim 0)))).2⟩, fun ⟨hcP, hcT⟩ d lo? hi? hGd => ?_⟩⟩
  have hdLt' : d < par.length := by have := (List.getElem?_eq_some_iff.mp hGd).1; simp at hLenS; omega
  by_cases hdeq : d = dim
  · subst hdeq; rw [hGetES, Option.some.injEq] at hGd; obtain ⟨oiP, hGP, hEP⟩ := hMapP d _ hGet; rw [hEvP, Except.ok.injEq] at hEP; subst oiP
    change OptIntervalContains (lo?, hi?) (c.getD d 0); rw [← hGd, hEqS]; exact (optIntervalIntersect_contains_iff ..).mpr ⟨hcP d _ _ hGP, hcT⟩
  · obtain ⟨oi1, hG1, hE1⟩ := hMapS d _ (by rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hdLt'])
    obtain ⟨oi2, hG2, hE2⟩ := hMapP d _ (List.getElem?_eq_getElem hdLt')
    rw [hGd, Option.some.injEq] at hG1; subst oi1; rw [hE1, Except.ok.injEq] at hE2; subst oi2; exact hcP d lo? hi? hG2

theorem boxEvalCovers_set_intersect_cur {fnEnv : PureExprEnv} {env : Env}
    {parRaw parCur : BoxExpr} {dim : Nat} {pRawIv pCurIv tile : IntervalExpr}
    (hLen : parRaw.length = parCur.length)
    (hGetR : parRaw[dim]? = some pRawIv) (hGetC : parCur[dim]? = some pCurIv)
    (hParCov : BoxEvalCovers fnEnv env parCur parRaw)
    (hPRB : isBoundedInterval pRawIv = true) (hPCB : isBoundedInterval pCurIv = true)
    (hTB : isBoundedInterval tile = true)
    (hPRS : IntervalSafe (fun _ => True) pRawIv) (hPCS : IntervalSafe (fun _ => True) pCurIv)
    (hTS : IntervalSafe (fun _ => True) tile) :
    (∀ eR ePC eC,
      evalPureBox fnEnv env (parRaw.set dim (IntervalExpr.intersect pRawIv tile)) = .ok eR →
      evalPureBox fnEnv env parCur = .ok ePC →
      evalPureBox fnEnv env (parCur.set dim (IntervalExpr.intersect pCurIv tile)) = .ok eC →
      ∀ c : Coord, MathBuf.CoordInOptBox eC c ↔
        MathBuf.CoordInOptBox eR c ∧ MathBuf.CoordInOptBox ePC c) ∧
    (BoxEvalCovers fnEnv env (parCur.set dim (IntervalExpr.intersect pCurIv tile))
      (parRaw.set dim (IntervalExpr.intersect pRawIv tile))) := by
  have _ := hLen
  suffices hPair : ∀ eR eC, evalPureBox fnEnv env (parRaw.set dim (IntervalExpr.intersect pRawIv tile)) = .ok eR →
      evalPureBox fnEnv env (parCur.set dim (IntervalExpr.intersect pCurIv tile)) = .ok eC →
      ∃ ePC, evalPureBox fnEnv env parCur = .ok ePC ∧ ∀ c, MathBuf.CoordInOptBox eC c ↔ MathBuf.CoordInOptBox eR c ∧ MathBuf.CoordInOptBox ePC c by
    exact ⟨fun eR ePC eC hR hPC hC c => by obtain ⟨ePC', hPC', hIff⟩ := hPair eR eC hR hC; rw [hPC, Except.ok.injEq] at hPC'; subst ePC'; exact hIff c,
      fun eC eR hC hR c hcC => let ⟨_, _, hIff⟩ := hPair eR eC hR hC; ((hIff c).mp hcC).1⟩
  intro eR eC hR hC
  obtain ⟨ePR, loT, hiT, hPR, hEvT, hIffR⟩ := evalPureBox_set_intersect_spec hGetR hPRB hTB hPRS hTS hR
  obtain ⟨ePC, loT2, hiT2, hPC, hEvT2, hIffC⟩ := evalPureBox_set_intersect_spec hGetC hPCB hTB hPCS hTS hC
  rw [hEvT, Except.ok.injEq] at hEvT2; rcases Prod.mk.inj hEvT2 with ⟨h1, h2⟩; simp only [Option.some.injEq] at h1 h2; subst loT2 hiT2
  exact ⟨ePC, hPC, fun c => by rw [hIffC, hIffR]; exact ⟨fun ⟨a, b⟩ => ⟨⟨hParCov ePC ePR hPC hPR c a, b⟩, a⟩, fun ⟨⟨_, b⟩, a⟩ => ⟨a, b⟩⟩⟩

/-- Invariant for a deferred disjoint fold `(sym, d, ff)` queued inside loop `sa.ref`. -/
def DeferredFoldValid (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (ancOMV : List (LoopRef × Var)) (origMinVar? : Option Var)
    (rawMap : List (Var × BoxExpr)) (sym : Var) (d : Nat) (ff : Int) : Prop :=
  ∃ b ∈ ap.spec.buffers, b.sym = sym ∧
    b.sym ∉ ap.spec.inputs ∧ b.sym ∉ ap.spec.outputs ∧ b.constant.isNone = true ∧
    d < b.dims.length ∧
    ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf sa.ref) ∧
    (∀ prod, ap.spec.findProducer? b.sym = some prod →
      ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id)) ∧
    (∀ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt g.id)) ∧
    (∀ prod copyOp, ap.spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false) ∧
    ff > 0 ∧
    ∃ rawB rawD, getBoxAssoc rawMap sym = some rawB ∧ rawB[d]? = some rawD ∧
      isTotalArithInterval rawD = true ∧
      intervalAlwaysInt ap sa.ref
        (match origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD = true ∧
      constExtentUpperBound sa.loopVar sa.step rawD = some ff

/-- Helper: turning `constExtentUpperBound sa.loopVar sa.step rawD = some ff` into `DimFoldValidAt` at `sa.ref`. -/
theorem dimFoldValidAt_of_constExtent {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {omvs : List (LoopRef × Var)} {rawAt : LoopRef → Var → Option BoxExpr}
    {omvsAt : LoopRef → List (LoopRef × Var)}
    {b : BufferExpr} (hb : b ∈ spec.buffers) {d : Nat} {rawB : BoxExpr} {rawD : IntervalExpr} {ff : Int}
    (hStorePar : spec.loops.Ancestor (ap.resolved.storeAt b.sym) (spec.loops.parentOf sa.ref))
    (hProdAnc : ∀ prod, spec.findProducer? b.sym = some prod →
      spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id))
    (hAllCons : ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      spec.loops.Ancestor sa.ref (ap.resolved.computeAt g.id))
    (hNoUnpad : ∀ prod copyOp, spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false)
    (hRawAt : rawAt sa.ref b.sym = some rawB)
    (hOmvsAt : ∀ p ∈ omvs, p ∈ omvsAt sa.ref)
    (hGetD : rawB[d]? = some rawD)
    (hT : isTotalArithInterval rawD = true)
    (hAI : intervalAlwaysInt ap sa.ref omvs rawD = true)
    (hExt : constExtentUpperBound sa.loopVar sa.step rawD = some ff)
    (ov : Int) :
    DimFoldValidAt ap rawAt omvsAt b d ⟨ff, ov, sa.ref⟩ := by
  have hspec := ha.spec_eq; subst hspec; obtain ⟨hFfPos, hSound⟩ := constExtentUpperBound_sound hExt
  refine ⟨hFfPos, hrLt, LoopNest.Ancestor.trans hStorePar (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)),
    hProdAnc, fun _ => ⟨hr1, hStorePar, hAllCons, hNoUnpad⟩, fun rawB' hRaw' fnEnv env eRaw hIntEnv hStepEv hEvBox lo hi hGetE => ?_⟩
  rw [hRawAt, Option.some.injEq] at hRaw'; subst rawB'
  obtain ⟨lvVal, hLv⟩ := hIntEnv.2.2.1 sa.ref hr1 (LoopNest.Ancestor.refl _); rw [← hLvEq] at hLv
  obtain ⟨stepVal, hStep⟩ := hStepEv sa hr1 hFindSa; obtain ⟨oi, hGetE2, hEvD⟩ := (evalPureBox_getElem?_ok hEvBox).2 d rawD hGetD
  rw [hGetE, Option.some.injEq] at hGetE2; subst oi; have hIntSub := intEnvWithOMV_mono (LoopNest.Ancestor.refl _) hOmvsAt hIntEnv
  rcases rawD with ⟨_ | loE, _ | hiE⟩ <;> simp [isTotalArithInterval] at hT; simp only [intervalAlwaysInt, Bool.and_eq_true] at hAI
  exact hSound fnEnv env lvVal stepVal lo hi (by simp [isTotalArithInterval, hT]) hLv hStep
    (fun _ he _ hvm => by simp at he; subst he; exact isAlwaysIntVar_imp_intEnv ha hrLt hIntSub (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.1) hAI.1 hvm))
    (fun _ he _ hvm => by simp at he; subst he; exact isAlwaysIntVar_imp_intEnv ha hrLt hIntSub (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.2) hAI.2 hvm)) hEvD

theorem list_foldl_inv {α β : Type} (P : β → Prop) (f : β → α → β) :
    ∀ (xs : List α) (init : β), P init → (∀ acc x, x ∈ xs → P acc → P (f acc x)) → P (xs.foldl f init)
  | [], _, h0, _ => h0
  | x :: rest, init, h0, hStep =>
    list_foldl_inv P f rest (f init x) (hStep init x List.mem_cons_self h0) (fun acc y hy => hStep acc y (List.mem_cons_of_mem x hy))

/-- Unified invariant on `bufFolds` while analyzing loop `sa.ref`, given previously finalized
    loops `prevSfiAt` / `prevRawAt` / `prevOmvsAt` (for `1 ≤ r' < sa.ref`). -/
def LoopBufFoldsInv (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLoopBounds : IntervalExpr) (ancOMV : List (LoopRef × Var))
    (prevSfiAt : LoopRef → Option ScopeFoldInfo)
    (prevRawAt : LoopRef → Var → Option BoxExpr)
    (prevOmvsAt : LoopRef → List (LoopRef × Var))
    (rawMap curMap : List (Var × BoxExpr))
    (curShift : Int) (origMinVar? : Option Var)
    (finalizedSyms : Var → Prop)
    (bfs : List BufferFoldInfo) : Prop :=
  let r := sa.ref
  let curOMV := match origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
  bfs.map (·.sym) = ap.spec.buffers.map (·.sym) ∧
  ∀ b ∈ ap.spec.buffers, ∃ bf, findBufFoldList? bfs b.sym = some bf ∧
    bf.sym = b.sym ∧
    bf.foldFactors.length = b.dims.length ∧
    ((b.sym ∈ ap.spec.inputs ∨ b.sym ∈ ap.spec.outputs ∨ b.constant.isSome = true) →
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧
      bf.slideInfo? = none) ∧
    ((ap.spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
    (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
      1 ≤ fi.loopRef ∧ fi.loopRef ≤ r ∧
      (fi.loopRef < r → DimFoldValidAt ap prevRawAt prevOmvsAt b d fi) ∧
      (fi.loopRef = r →
        finalizedSyms b.sym ∧
        DimFoldValidAt ap (fun _ v => getBoxAssoc rawMap v) (fun _ => curOMV) b d fi) ∧
      (∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef)) ∧
    (∀ si, bf.slideInfo? = some si →
      1 ≤ si.loopRef ∧ si.loopRef ≤ r ∧
      (si.loopRef < r → SlideValidAt ap prevSfiAt prevOmvsAt b si) ∧
      (si.loopRef = r →
        finalizedSyms b.sym ∧
        SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap curMap curShift origMinVar? b si.dim))

section LoopBufHelpers
variable {spec : PipelineSpec} {ap : AnalyzedPipeline} {sa : ScopeAnalysis} {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
  {prevSfiAt : LoopRef → Option ScopeFoldInfo} {prevRawAt : LoopRef → Var → Option BoxExpr} {prevOmvsAt : LoopRef → List (LoopRef × Var)}
private theorem omvList_sub {r : LoopRef} {omv₁ omv₂ : Option Var} (hOmv : ∀ mv, omv₁ = some mv → omv₂ = some mv) :
    ∀ p ∈ omvOf r ancOMV omv₁, p ∈ omvOf r ancOMV omv₂ := fun _ hp => by
  cases omv₁ with | none => (cases omv₂ with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp) | some mv => rw [hOmv mv rfl]; exact hp
private theorem dimFoldValidAt_mono_raw {rawMap₁ rawMap₂ : List (Var × BoxExpr)} {omvs₁ omvs₂ : List (LoopRef × Var)} {b : BufferExpr} {d : Nat} {fi : DimFoldInfo}
    (hDF : DimFoldValidAt ap (fun _ v => getBoxAssoc rawMap₁ v) (fun _ => omvs₁) b d fi) (hRawAgree : getBoxAssoc rawMap₂ b.sym = getBoxAssoc rawMap₁ b.sym) (hSubOMV : ∀ p ∈ omvs₁, p ∈ omvs₂) :
    DimFoldValidAt ap (fun _ v => getBoxAssoc rawMap₂ v) (fun _ => omvs₂) b d fi :=
  ⟨hDF.1, hDF.2.1, hDF.2.2.1, hDF.2.2.2.1, hDF.2.2.2.2.1, fun rawB hR2 fnEnv env eRaw hInt2 =>
    hDF.2.2.2.2.2 rawB (by dsimp only at hR2 ⊢; rwa [hRawAgree] at hR2) fnEnv env eRaw (intEnvWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV hInt2)⟩
private theorem slidePendingInLoop_mono (hwf : ap.spec.loops.TreeWellFormed) (hrLt : sa.ref < ap.spec.loops.size)
    {rawMap₁ curMap₁ rawMap₂ curMap₂ : List (Var × BoxExpr)} {sh₁ sh₂ : Int} {omv₁ omv₂ : Option Var} {b : BufferExpr} {d : Nat}
    (hPend : SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap₁ curMap₁ sh₁ omv₁ b d) (hSh : sh₁ ≤ sh₂) (hOmv : ∀ mv, omv₁ = some mv → omv₂ = some mv)
    (hRawAgree : getBoxAssoc rawMap₂ b.sym = getBoxAssoc rawMap₁ b.sym) (hCurAgree : getBoxAssoc curMap₂ b.sym = getBoxAssoc curMap₁ b.sym) :
    SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap₂ curMap₂ sh₂ omv₂ b d := by
  have hSubOMV := omvList_sub (r := sa.ref) (ancOMV := ancOMV) hOmv
  refine ⟨hPend.1, hPend.2.1, hPend.2.2.1, hPend.2.2.2.1, fun rawB curB hR2 hC2 => ?_⟩
  obtain ⟨hO, rL, rH, cL, hGR, hGC, hLT, hHT, hST, hSAI, hLAI, hHAI, hML, hMH, hK⟩ := hPend.2.2.2.2 rawB curB (hRawAgree ▸ hR2) (hCurAgree ▸ hC2)
  exact ⟨hO, rL, rH, cL, hGR, hGC, hLT, hHT, hST, hSAI,
    exprAlwaysInt_mono hwf hrLt (LoopNest.Ancestor.refl _) hSubOMV (isTotalArithExpr_noBufField hLT) hLAI,
    exprAlwaysInt_mono hwf hrLt (LoopNest.Ancestor.refl _) hSubOMV (isTotalArithExpr_noBufField hHT) hHAI, hML, hMH,
    hK.elim (fun ⟨h1, oM, s0, sh, h2, h3, h4, hLe, h5⟩ => .inl ⟨h1, oM, s0, sh, h2, h3, h4, le_trans hLe hSh, h5⟩) (fun ⟨mv, hm, h1⟩ => .inr ⟨mv, hOmv mv hm, h1⟩)⟩
private theorem loopBufFoldsInv_setDimFold (ha : AnalyzedValid spec ap) (hr1 : 1 ≤ sa.ref) {rawMap curMap : List (Var × BoxExpr)} {curShift : Int}
    {origMinVar? : Option Var} {finalizedSyms : Var → Prop} {bfs : List BufferFoldInfo} {b : BufferExpr} {bf : BufferFoldInfo} {d : Nat} {fi : DimFoldInfo}
    (hInv : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt rawMap curMap curShift origMinVar? finalizedSyms bfs)
    (hb : b ∈ spec.buffers) (hFind : findBufFoldList? bfs b.sym = some bf) (hdLt : d < b.dims.length) (hFiRef : fi.loopRef = sa.ref)
    (hNotIn : b.sym ∉ spec.inputs) (hNotOut : b.sym ∉ spec.outputs) (hNotConst : b.constant.isNone = true) (hFinSym : finalizedSyms b.sym)
    (hDF : DimFoldValidAt ap (fun _ v => getBoxAssoc rawMap v) (fun _ => omvOf sa.ref ancOMV origMinVar?) b d fi)
    (hAncSlide : ∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor sa.ref si.loopRef) :
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt rawMap curMap curShift origMinVar? finalizedSyms (setDimFoldList bfs b.sym d fi) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec; have hnd : (bfs.map (·.sym)).Nodup := hInv.1 ▸ hv.buf_syms_nodup
  refine ⟨(setDimFoldList_map_sym ..).trans hInv.1, fun b' hb' => ?_⟩
  by_cases hEqSym : b'.sym = b.sym
  · have : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEqSym⟩).symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
    subst this; obtain ⟨bf0, hFind0, hSym0, hLen0, _, hNoProd0, hFolds0, hSlide0⟩ := hInv.2 b' hb'; rw [hFind, Option.some.injEq] at hFind0; subst bf0
    refine ⟨_, setDimFoldList_find_self hnd hFind d fi, hSym0, by simp [hLen0],
      by rintro (h | h | h); exact absurd h hNotIn; exact absurd h hNotOut; cases hC : b'.constant <;> simp [hC] at hNotConst h, hNoProd0, fun d' fi' hGet' => ?_, hSlide0⟩
    by_cases hdeq : d' = d
    · subst hdeq; rw [List.getElem?_set_self (by omega)] at hGet'; simp only [Option.some.injEq] at hGet'; subst fi'
      exact ⟨hFiRef ▸ hr1, hFiRef ▸ le_rfl, fun hlt => by dsimp [LoopRef] at *; omega, fun _ => ⟨hFinSym, hDF⟩, fun si hSi => hFiRef ▸ hAncSlide si hSi⟩
    · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'; exact hFolds0 d' fi' hGet'
  · exact let ⟨bf0, hFind0, hRest⟩ := hInv.2 b' hb'; ⟨bf0, (setDimFoldList_find_ne hnd hEqSym d fi).trans hFind0, hRest⟩
private theorem loopBufFoldsInv_setSlide (ha : AnalyzedValid spec ap) (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    {rawMap curMap₁ curMap₂ : List (Var × BoxExpr)} {sh₁ sh₂ : Int} {omv₁ omv₂ : Option Var} {finalizedSyms : Var → Prop} {bfs : List BufferFoldInfo} {b : BufferExpr} {bf : BufferFoldInfo} {f : Func} {d : Nat}
    (hInv : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt rawMap curMap₁ sh₁ omv₁ finalizedSyms bfs)
    (hSh : sh₁ ≤ sh₂) (hOmv : ∀ mv, omv₁ = some mv → omv₂ = some mv) (hCurNe : ∀ v, v ≠ b.sym → getBoxAssoc curMap₂ v = getBoxAssoc curMap₁ v)
    (hb : b ∈ spec.buffers) (hFind : findBufFoldList? bfs b.sym = some bf) (hfMem : f ∈ spec.funcs) (hProd : spec.findProducer? b.sym = some f)
    (hProdAnc : spec.loops.Ancestor sa.ref (ap.resolved.computeAt f.id)) (hNotIn : b.sym ∉ spec.inputs) (hNotOut : b.sym ∉ spec.outputs)
    (hNotConst : b.constant.isNone = true) (hFinSym : finalizedSyms b.sym) (hPendNew : SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap curMap₂ sh₂ omv₂ b d) :
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt rawMap curMap₂ sh₂ omv₂ finalizedSyms (setSlideInfoList bfs b.sym ⟨sa.ref, d⟩) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec; have hnd : (bfs.map (·.sym)).Nodup := hInv.1 ▸ hv.buf_syms_nodup
  have hSubOMV := omvList_sub (r := sa.ref) (ancOMV := ancOMV) hOmv
  refine ⟨(setSlideInfoList_map_sym ..).trans hInv.1, fun b' hb' => ?_⟩
  by_cases hEqSym : b'.sym = b.sym
  · have : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEqSym⟩).symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
    subst this; obtain ⟨bf0, hFind0, hSym0, hLen0, _, _, hFolds0, _⟩ := hInv.2 b' hb'; rw [hFind, Option.some.injEq] at hFind0; subst bf0
    refine ⟨_, setSlideInfoList_find_self hnd hFind ⟨sa.ref, d⟩, hSym0, hLen0,
      by rintro (h | h | h); exact absurd h hNotIn; exact absurd h hNotOut; cases hC : b'.constant <;> simp [hC] at hNotConst h,
      fun hNp => by rw [hProd] at hNp; simp at hNp, fun d' fi' hGet' => ?_,
      fun si' hSi' => by simp only [Option.some.injEq] at hSi'; subst si'; exact ⟨hr1, le_rfl, fun hlt => by dsimp [LoopRef] at hlt; omega, fun _ => ⟨hFinSym, hPendNew⟩⟩⟩
    obtain ⟨h1, h2, hLt, hEqR, _⟩ := hFolds0 d' fi' hGet'
    refine ⟨h1, h2, hLt, fun hR => let ⟨hFB, hDF⟩ := hEqR hR; ⟨hFB, dimFoldValidAt_mono_raw hDF rfl hSubOMV⟩, fun si' hSi' => ?_⟩
    simp only [Option.some.injEq] at hSi'; subst si'
    exact LoopNest.Ancestor_of_common_desc hv.tree_wf (hv.func_scopes_valid f hfMem).2.1
      (if hlt : fi'.loopRef < sa.ref then (hLt hlt).2.2.2.1 f hProd else (show fi'.loopRef = sa.ref by dsimp [LoopRef] at *; omega) ▸ hProdAnc) hProdAnc h2
  · obtain ⟨bf0, hFind0, hSym0, hLen0, hExt0, hNoProd0, hFolds0, hSlide0⟩ := hInv.2 b' hb'
    exact ⟨bf0, (setSlideInfoList_find_ne hnd hEqSym _).trans hFind0, hSym0, hLen0, hExt0, hNoProd0,
      fun d' fi' hFi' => let ⟨h1, h2, hLt, hEqR, hAncSi⟩ := hFolds0 d' fi' hFi'; ⟨h1, h2, hLt, fun hR => let ⟨hFB, hDF⟩ := hEqR hR; ⟨hFB, dimFoldValidAt_mono_raw hDF rfl hSubOMV⟩, hAncSi⟩,
      fun si' hSi' => let ⟨h1, h2, hLt, hEqR⟩ := hSlide0 si' hSi'; ⟨h1, h2, hLt, fun hR => let ⟨hFB, hP0⟩ := hEqR hR; ⟨hFB, slidePendingInLoop_mono hv.tree_wf hrLt hP0 hSh hOmv rfl (hCurNe b'.sym hEqSym)⟩⟩⟩
end LoopBufHelpers

theorem loopBufFoldsInv_mono {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis} (hrLt : sa.ref < spec.loops.size)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {prevSfiAt prevRawAt prevOmvsAt}
    {rawMap₁ curMap₁ rawMap₂ curMap₂ : List (Var × BoxExpr)}
    {sh₁ sh₂ : Int} {omv₁ omv₂ : Option Var}
    {fin₁ fin₂ : Var → Prop} {bfs : List BufferFoldInfo}
    (hInv : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap₁ curMap₁ sh₁ omv₁ fin₁ bfs)
    (hSh : sh₁ ≤ sh₂)
    (hOmv : ∀ mv, omv₁ = some mv → omv₂ = some mv)
    (hFin : ∀ v, fin₁ v → fin₂ v)
    (hRawAgree : ∀ v, fin₁ v → getBoxAssoc rawMap₂ v = getBoxAssoc rawMap₁ v)
    (hCurAgree : ∀ v, fin₁ v → getBoxAssoc curMap₂ v = getBoxAssoc curMap₁ v) :
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap₂ curMap₂ sh₂ omv₂ fin₂ bfs := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec; have hSubOMV := omvList_sub (r := sa.ref) (ancOMV := ancOMV) hOmv
  refine ⟨hInv.1, fun b hb => let ⟨bf, hFind, hSym, hLen, hExt, hNoProd, hFolds, hSlide⟩ := hInv.2 b hb; ⟨bf, hFind, hSym, hLen, hExt, hNoProd,
    fun d fi hFi => let ⟨h1, h2, hLt, hEq, hAncSi⟩ := hFolds d fi hFi
      ⟨h1, h2, hLt, fun hEqR => let ⟨hFB, hDF⟩ := hEq hEqR; ⟨hFin b.sym hFB, dimFoldValidAt_mono_raw hDF (hRawAgree b.sym hFB) hSubOMV⟩, hAncSi⟩,
    fun si hSi => let ⟨h1, h2, hLt, hEq⟩ := hSlide si hSi
      ⟨h1, h2, hLt, fun hEqR => let ⟨hFB, hPend⟩ := hEq hEqR
        ⟨hFin b.sym hFB, slidePendingInLoop_mono hv.tree_wf hrLt hPend hSh hOmv (hRawAgree b.sym hFB) (hCurAgree b.sym hFB)⟩⟩⟩⟩

theorem flushDeferredFolds_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {prevSfiAt prevRawAt prevOmvsAt}
    {rawMap curMap : List (Var × BoxExpr)}
    {curShift : Int} {origMinVar? : Option Var}
    {finalizedSyms : Var → Prop}
    {bfs0 : List BufferFoldInfo} {defs : List (Var × Nat × Int)}
    (hInv0 : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap curMap curShift origMinVar? finalizedSyms bfs0)
    (hDefs : ∀ t ∈ defs, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV origMinVar? rawMap t.1 t.2.1 t.2.2) :
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap curMap curShift origMinVar? finalizedSyms
      (defs.foldl (fun bfs (sym, d, ff) =>
        match findBufFoldList? bfs sym with
        | some bf =>
          if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then
            setDimFoldList bfs sym d ⟨ff, ff, sa.ref⟩
          else bfs
        | none => bfs) bfs0) := by
  have hspec := ha.spec_eq; subst hspec
  refine list_foldl_inv _ _ defs bfs0 hInv0 fun bfs ⟨sym, d, ff⟩ ht hInv => ?_
  obtain ⟨hFinSym, b, hb, rfl, hNotIn, hNotOut, hNotConst, hdLt, hStorePar, hProdAnc, hAllCons, hNoUnpad, _, rawB, rawD, hGetR, hGetD, hT, hAI, hExt⟩ := hDefs (sym, d, ff) ht
  dsimp only; cases hFind : findBufFoldList? bfs b.sym with | none => exact hInv | some bf =>
    dsimp only; split
    · rename_i hCond; simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hCond
      exact loopBufFoldsInv_setDimFold ha hr1 hInv hb hFind hdLt rfl hNotIn hNotOut hNotConst hFinSym
        (dimFoldValidAt_of_constExtent ha hr1 hrLt hFindSa hLvEq hb hStorePar hProdAnc hAllCons hNoUnpad hGetR (fun _ h => h) hGetD hT hAI hExt ff)
        (fun si hSi => by rw [hCond.2] at hSi; simp at hSi)
    · exact hInv

theorem flushDeferredFolds_slideInfo {bfs0 : List BufferFoldInfo} (hnd0 : (bfs0.map (·.sym)).Nodup)
    (r : LoopRef) (defs : List (Var × Nat × Int)) :
    let bfsF := defs.foldl (fun bfs (sym, d, ff) =>
      match findBufFoldList? bfs sym with
      | some bf =>
        if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then
          setDimFoldList bfs sym d ⟨ff, ff, r⟩
        else bfs
      | none => bfs) bfs0
    bfsF.map (·.sym) = bfs0.map (·.sym) ∧
    ∀ v, (findBufFoldList? bfsF v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?) := by
  refine list_foldl_inv (fun bfs => bfs.map (·.sym) = bfs0.map (·.sym) ∧ ∀ v, (findBufFoldList? bfs v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?))
    _ defs bfs0 ⟨rfl, fun _ => rfl⟩ fun bfs ⟨sym, d, ff⟩ _ ⟨hMap, hSl⟩ => ?_
  have hnd : (bfs.map (·.sym)).Nodup := hMap ▸ hnd0
  dsimp only; cases hF : findBufFoldList? bfs sym with | none => exact ⟨hMap, hSl⟩ | some bf =>
    dsimp only; split
    · exact ⟨(setDimFoldList_map_sym ..).trans hMap, fun v => if hv : v = sym then by subst hv; rw [setDimFoldList_find_self hnd hF, ← hSl v, hF]; rfl else by rw [setDimFoldList_find_ne hnd hv, hSl v]⟩
    · exact ⟨hMap, hSl⟩

theorem computeSlideChoice_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {stD : LoopFoldState} {rawLo rawHi : Expr}
    (hLoT : isTotalArithExpr rawLo = true) (hHiT : isTotalArithExpr rawHi = true)
    (hStT : isTotalArithExpr sa.step = true) (hStAI : exprAlwaysInt ap 0 [] sa.step = true)
    (hLoAI : exprAlwaysInt ap sa.ref
      (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawLo = true)
    (hHiAI : exprAlwaysInt ap sa.ref
      (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawHi = true)
    {nextVarId0 : Nat} (hNxtGe : nextVarId0 ≤ stD.nextVarId)
    (hOmvRng : ∀ mv, stD.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stD.nextVarId) :
    let prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi
    let newMin := Expr.max rawLo (.add prevHi (.const 1))
    let res := computeSlideChoice sa origLoopBounds.min stD ⟨some rawLo, some rawHi⟩ rawLo newMin
    let stSlide := res.1
    let slidLo := res.2
    stSlide.rawMap = stD.rawMap ∧
    stSlide.curMap = stD.curMap ∧
    stSlide.reqInL = stD.reqInL ∧
    stSlide.bufFolds = stD.bufFolds ∧
    stSlide.deferredFolds = stD.deferredFolds ∧
    stD.curShift ≤ stSlide.curShift ∧
    stD.nextVarId ≤ stSlide.nextVarId ∧
    (∀ mv, stD.origMinVar? = some mv → stSlide.origMinVar? = some mv) ∧
    (∀ mv, stSlide.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stSlide.nextVarId) ∧
    ExprSafe (OkVarWithOMV ap sa.ref
      (match stSlide.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) slidLo ∧
    (∀ fnEnv env sLo, evalPureInt fnEnv env slidLo = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) ∧
    ((slidLo = newMin ∧
      ∃ origMin sh₀ sh, origLoopBounds.min = some origMin ∧
        exprMentionsVar sa.loopVar origMin = false ∧
        0 ≤ sh ∧ sh ≤ stSlide.curShift ∧
        findWarmupShift sa.loopVar sa.step origMin sh₀ ⟨some rawLo, some rawHi⟩ = some sh) ∨
     (∃ mv, stSlide.origMinVar? = some mv ∧
        slidLo = Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨hPrevT, hPrevAI, _, _⟩ := evalPureInt_prevHi_spec ha hr1 hrLt hStT hStAI hHiT hHiAI; rw [← hLvEq] at hPrevT hPrevAI
  set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi; set newMin := Expr.max rawLo (.add prevHi (.const 1))
  have hAddT : isTotalArithExpr (.add prevHi (.const 1)) = true := by simp [Expr.add, isTotalArithExpr, hPrevT]
  have hNewMinT : isTotalArithExpr newMin = true := by simp [newMin, Expr.max, isTotalArithExpr, hLoT, hAddT]
  have hLoS0 := exprSafe_of_total_alwaysInt ha hrLt hLoT hLoAI
  have hNewMinSafe0 : ExprSafe (OkVarWithOMV ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?)) newMin :=
    ⟨isTotalArithExpr_isPure hNewMinT, isTotalArithExpr_noBufField hNewMinT, fun v hvm => by
      simp only [newMin, Expr.max, Expr.add, exprMentionsVar, Bool.or_eq_true, Bool.or_false] at hvm
      exact hvm.elim (hLoS0.2.2 v) ((exprSafe_of_total_alwaysInt ha hrLt hPrevT hPrevAI).2.2 v)⟩
  have mkSelSafe : ∀ (mv : Var), ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV)) rawLo → ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV)) newMin →
      ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV)) (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) :=
    fun mv hLoS hNewS => ⟨by simp [Expr.le, isPureExpr, hLoS.1, hNewS.1], by simp [Expr.le, exprHasNoBufField, hLoS.2.1, hNewS.2.1], fun v hvm => by
      simp only [Expr.le, exprMentionsVar, Bool.or_eq_true, beq_iff_eq] at hvm
      rcases hvm with ((rfl | hEq) | h1) | h2
      · exact .inl (hLvEq ▸ okVarAtScope_loopVar hv ha.san_wf ha.san_init hr1 hrLt)
      · exact .inr ⟨sa.ref, mv, List.mem_cons_self, LoopNest.Ancestor.refl _, hEq⟩
      · exact hLoS.2.2 v h1
      · exact hNewS.2.2 v h2⟩
  have hGe := fun fnEnv env => evalPureInt_slidLo_ge_rawLo (fnEnv := fnEnv) (env := env) (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hAddT)
  dsimp only [computeSlideChoice]
  cases hWS : origLoopBounds.min.bind (fun origMin => if !exprMentionsVar sa.loopVar origMin then findWarmupShift sa.loopVar sa.step origMin stD.curShift ⟨some rawLo, some rawHi⟩ else none) with
  | some newShift =>
    cases hOM : origLoopBounds.min with | none => simp [hOM] at hWS | some origMin =>
      simp only [hOM, Option.bind_some] at hWS; split at hWS; swap; · simp at hWS
      obtain ⟨hShLe, hShNN, _⟩ := findWarmupShift_sound hWS
      exact ⟨rfl, rfl, rfl, rfl, rfl, hShLe, le_rfl, fun _ h => h, hOmvRng, hNewMinSafe0, fun fnEnv env => (hGe fnEnv env).1,
        .inl ⟨rfl, origMin, stD.curShift, newShift, rfl, by cases h0 : exprMentionsVar sa.loopVar origMin <;> simp_all, hShNN, le_rfl, hWS⟩⟩
  | none =>
    cases hO : stD.origMinVar? with
    | some mv => exact ⟨rfl, rfl, rfl, rfl, rfl, le_rfl, le_rfl, fun _ h => h, fun mv' hm => by simp at hm; subst mv'; exact hOmvRng mv hO,
        mkSelSafe mv (by simpa [hO] using hLoS0) (by simpa [hO] using hNewMinSafe0), fun fnEnv env => (hGe fnEnv env).2 _, .inr ⟨mv, rfl, rfl⟩⟩
    | none =>
      set mv : Var := ⟨stD.nextVarId⟩
      have hLift := fun {e} (h : ExprSafe (OkVarWithOMV ap sa.ref ancOMV) e) => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) (fun p (hp : p ∈ ancOMV) => List.mem_cons_of_mem (sa.ref, mv) hp)) h
      exact ⟨rfl, rfl, rfl, rfl, rfl, le_rfl, Nat.le_succ _, fun _ h => by simp at h, fun mv' hm => by simp at hm; subst mv'; exact ⟨by omega, by simp [mv]⟩,
        mkSelSafe mv (hLift (by simpa [hO] using hLoS0)) (hLift (by simpa [hO] using hNewMinSafe0)), fun fnEnv env => (hGe fnEnv env).2 _, .inr ⟨mv, rfl, rfl⟩⟩

theorem slideOutputDims_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {prevSfiAt prevRawAt prevOmvsAt}
    {sf : SanitizedFunc} (hsfMem : sf ∈ ap.sanFuncs)
    (hSfInLF : sf.orig.id ∈ ap.resolved.loopFuncs sa.ref)
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hProd : spec.findProducer? b.sym = some sf.orig)
    {st : LoopFoldState} {rawB : BoxExpr}
    (hRawGet : getBoxAssoc st.rawMap b.sym = some rawB)
    (hCurGet : getBoxAssoc st.curMap b.sym = some rawB)
    (hRawLen : rawB.length = b.dims.length)
    (hRawBnd : isBoundedBox rawB = true)
    (hRawSafe : BoxSafe (OkVarWithOMV ap sa.ref
      (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) rawB)
    (hCand : isSlideFoldCandidate ap sa.ref st.bufFolds b.sym = true)
    {nextVarId0 : Nat} (hNxtGe : nextVarId0 ≤ st.nextVarId)
    (hOmvRange : ∀ mv, st.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < st.nextVarId)
    {finalizedSyms : Var → Prop}
    (hFinSym : finalizedSyms b.sym)
    (hBufInv : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      st.rawMap st.curMap st.curShift st.origMinVar? finalizedSyms st.bufFolds)
    (hDefsInv : ∀ t ∈ st.deferredFolds, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV st.origMinVar? st.rawMap t.1 t.2.1 t.2.2)
    (hNoPriorSlideAtR : ∀ bf, findBufFoldList? st.bufFolds b.sym = some bf → bf.slideInfo? = none) :
    let r := sa.ref
    let crops := ap.resolved.loopCrops r
    let stepTotalOk := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
    let allCons := allConsumersInLoop ap r b.sym
    let isTiledHere := crops.any (fun p => p.1 == b.sym)
    let res := (rawB.zipIdx).foldl
      (slideDimStep ap sa origLoopBounds.min ancOMV sf.orig b.sym rawB allCons isTiledHere stepTotalOk)
      (st, rawB)
    let stF := res.1
    let curBF := res.2
    let curMapF := setBoxAssoc stF.curMap b.sym curBF
    stF.rawMap = st.rawMap ∧
    stF.curMap = st.curMap ∧
    stF.reqInL = st.reqInL ∧
    st.curShift ≤ stF.curShift ∧
    st.nextVarId ≤ stF.nextVarId ∧
    (∀ mv, st.origMinVar? = some mv → stF.origMinVar? = some mv) ∧
    (∀ mv, stF.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stF.nextVarId) ∧
    curBF.length = b.dims.length ∧
    isBoundedBox curBF = true ∧
    BoxSafe (OkVarWithOMV ap r (match stF.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV)) curBF ∧
    (∀ fnEnv env, BoxEvalCovers fnEnv env curBF rawB ∧
      ∀ eC, evalPureBox fnEnv env curBF = .ok eC → ∃ eR, evalPureBox fnEnv env rawB = .ok eR) ∧
    (∀ bf, findBufFoldList? stF.bufFolds b.sym = some bf → bf.slideInfo? = none → curBF = rawB) ∧
    (∀ bf si, findBufFoldList? stF.bufFolds b.sym = some bf → bf.slideInfo? = some si → si.loopRef = r) ∧
    (∀ v, v ≠ b.sym → findBufFoldList? stF.bufFolds v = findBufFoldList? st.bufFolds v) ∧
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      stF.rawMap curMapF stF.curShift stF.origMinVar? finalizedSyms stF.bufFolds ∧
    (∀ t ∈ stF.deferredFolds, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV stF.origMinVar? stF.rawMap t.1 t.2.1 t.2.2) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨node, _, hNodeFind, _, hNotInN, hNotOutN, hNotConstN, hStorePar, _, hNoUnpad⟩ := isSlideFoldCandidate_imp ha hr1 hrLt hCand
  have hnv := ha.nodeValid hb hNodeFind; have hSfMemSpec : sf.orig ∈ ap.spec.funcs := (ha.sanFuncs_props sf hsfMem).orig_mem
  have hNotIn : b.sym ∉ ap.spec.inputs := by have := hnv.isInput_eq; rw [hNotInN] at this; simpa using this.symm
  have hNotOut : b.sym ∉ ap.spec.outputs := by have := hnv.isOutput_eq; rw [hNotOutN] at this; simpa using this.symm
  have hNotConst : b.constant.isNone = true := by have := hnv.isConstant_eq; cases hC : b.constant <;> simp_all
  have hStorePar' : ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf sa.ref) := hnv.storeAt_eq ▸ hStorePar
  have hProdAnc : ∀ prod, ap.spec.findProducer? b.sym = some prod → ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id) := fun prod hP => by
    rw [hProd, Option.some.injEq] at hP; subst prod; rw [hv.loopFuncs_eq sa.ref hrLt, List.mem_filter] at hSfInLF
    exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hSfMemSpec).2.1).mp hSfInLF.2
  let PDim : LoopFoldState × BoxExpr → Prop := fun (stD, curB) =>
    stD.rawMap = st.rawMap ∧ stD.curMap = st.curMap ∧ stD.reqInL = st.reqInL ∧ st.curShift ≤ stD.curShift ∧ st.nextVarId ≤ stD.nextVarId ∧
    (∀ mv, st.origMinVar? = some mv → stD.origMinVar? = some mv) ∧ (∀ mv, stD.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stD.nextVarId) ∧
    curB.length = b.dims.length ∧ isBoundedBox curB = true ∧ BoxSafe (OkVarWithOMV ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?)) curB ∧
    (∀ fnEnv env, BoxEvalCovers fnEnv env curB rawB ∧ ∀ eC, evalPureBox fnEnv env curB = .ok eC → ∃ eR, evalPureBox fnEnv env rawB = .ok eR) ∧
    (∀ bf, findBufFoldList? stD.bufFolds b.sym = some bf → bf.slideInfo? = none → curB = rawB) ∧
    (∀ bf si, findBufFoldList? stD.bufFolds b.sym = some bf → bf.slideInfo? = some si → si.loopRef = sa.ref) ∧
    (∀ v, v ≠ b.sym → findBufFoldList? stD.bufFolds v = findBufFoldList? st.bufFolds v) ∧
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt stD.rawMap (setBoxAssoc stD.curMap b.sym curB) stD.curShift stD.origMinVar? finalizedSyms stD.bufFolds ∧
    (∀ t ∈ stD.deferredFolds, finalizedSyms t.1 ∧ DeferredFoldValid ap sa ancOMV stD.origMinVar? stD.rawMap t.1 t.2.1 t.2.2)
  have hInit : PDim (st, rawB) := ⟨rfl, rfl, rfl, le_rfl, le_rfl, fun _ h => h, hOmvRange, hRawLen, hRawBnd, hRawSafe,
    fun fnEnv env => ⟨boxEvalCovers_refl fnEnv env rawB, fun eC h => ⟨eC, h⟩⟩, fun _ _ _ => rfl, fun bf si hF hS => by rw [hNoPriorSlideAtR bf hF] at hS; simp at hS, fun _ _ => rfl,
    loopBufFoldsInv_mono ha hrLt hBufInv le_rfl (fun _ h => h) (fun _ h => h) (fun _ _ => rfl) (fun v _ => by by_cases hvEq : v = b.sym <;> simp_all [getBoxAssoc_set_self, getBoxAssoc_set_ne]), hDefsInv⟩
  set stepFn := slideDimStep ap sa origLoopBounds.min ancOMV sf.orig b.sym rawB (allConsumersInLoop ap sa.ref b.sym) ((ap.resolved.loopCrops sa.ref).any (fun p => p.1 == b.sym)) (isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step)
  refine list_foldl_inv PDim stepFn rawB.zipIdx (st, rawB) hInit fun ⟨stD, curB⟩ ⟨rawD, d⟩ hMemZip hPD => ?_
  have hPD0 : PDim (stD, curB) := hPD; obtain ⟨hRawEq, hCurEq, hReqEq, hShGe, hNxtDGe, hOmvMono, hOmvRng, hLenC, hBndC, hSafeC, hCovC, hNoSlEq, hSlAtR, hOtherBf, hBufD, hDefsD⟩ := hPD
  have hGetRawD : rawB[d]? = some rawD := by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMemZip; simp [List.getElem_zipIdx] at hgk; rcases hgk with ⟨rfl, rfl⟩; exact List.getElem?_eq_getElem (by simpa using hk)
  have hdLt : d < b.dims.length := by have := (List.getElem?_eq_some_iff.mp hGetRawD).1; omega
  have hndD : (stD.bufFolds.map (·.sym)).Nodup := hBufD.1 ▸ hv.buf_syms_nodup; obtain ⟨bfCur, hBfCurFind, _⟩ := hBufD.2 b hb
  show PDim (stepFn (stD, curB) (rawD, d)); unfold stepFn slideDimStep; dsimp only; simp only [hBfCurFind]
  split; · exact hPD0
  by_cases hTotAI' : isTotalArithInterval rawD = true ∧ intervalAlwaysInt ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?) rawD = true
  swap; · rw [ite_eq_left]; · exact hPD0
          change (!(isTotalArithInterval rawD && intervalAlwaysInt ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?) rawD)) = true
          cases h1 : isTotalArithInterval rawD <;> cases h2 : intervalAlwaysInt ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?) rawD <;> simp_all
  rw [ite_eq_right]; swap; · change ¬((!(isTotalArithInterval rawD && intervalAlwaysInt ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?) rawD)) = true); simp [hTotAI'.1, hTotAI'.2]
  split
  · split; swap; · exact hPD0
    rename_i hAllConsB; obtain ⟨_, hAllCons⟩ := allConsumersInLoop_imp ha hrLt hAllConsB
    cases hExt : constExtentUpperBound sa.loopVar sa.step rawD with | none => exact hPD0 | some ff =>
      dsimp only; split
      · dsimp only [PDim]; have hBfNewFind := setDimFoldList_find_self hndD hBfCurFind d ⟨ff, ff, sa.ref⟩
        exact ⟨hRawEq, hCurEq, hReqEq, hShGe, hNxtDGe, hOmvMono, hOmvRng, hLenC, hBndC, hSafeC, hCovC,
          fun bf' hF' hNS' => by rw [hBfNewFind, Option.some.injEq] at hF'; subst bf'; exact hNoSlEq bfCur hBfCurFind hNS',
          fun bf' si' hF' hS' => by rw [hBfNewFind, Option.some.injEq] at hF'; subst bf'; exact hSlAtR bfCur si' hBfCurFind hS',
          fun v hne => (setDimFoldList_find_ne hndD hne d _).trans (hOtherBf v hne),
          loopBufFoldsInv_setDimFold ha hr1 hBufD hb hBfCurFind hdLt rfl hNotIn hNotOut hNotConst hFinSym
            (dimFoldValidAt_of_constExtent ha hr1 hrLt hFindSa hLvEq hb hStorePar' hProdAnc hAllCons hNoUnpad (hRawEq ▸ hRawGet) (fun _ h => h) hGetRawD hTotAI'.1 hTotAI'.2 hExt ff)
            (fun si hSi => (hSlAtR bfCur si hBfCurFind hSi) ▸ LoopNest.Ancestor.refl _), hDefsD⟩
      · dsimp only [PDim]
        exact ⟨hRawEq, hCurEq, hReqEq, hShGe, hNxtDGe, hOmvMono, hOmvRng, hLenC, hBndC, hSafeC, hCovC, hNoSlEq, hSlAtR, hOtherBf, hBufD,
          fun t ht => (List.mem_append.mp ht).elim (hDefsD t) fun hNew => by
            simp only [List.mem_singleton] at hNew; subst t
            exact ⟨hFinSym, b, hb, rfl, hNotIn, hNotOut, hNotConst, hdLt, hStorePar', hProdAnc, hAllCons, hNoUnpad, (constExtentUpperBound_sound hExt).1, rawB, rawD, hRawEq ▸ hRawGet, hGetRawD, hTotAI'.1, hTotAI'.2, hExt⟩⟩
  · split; swap; · exact hPD0
    rename_i hSlideGuard; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hSlideGuard
    obtain ⟨⟨⟨⟨hNotTiledB, _⟩, ⟨hStT, hStAI⟩⟩, hFullCurB⟩, hCanSlideB⟩ := hSlideGuard
    have hNotTiled : ∀ d', (b.sym, d') ∉ ap.resolved.loopCrops sa.ref := fun d' hm => by have hAny : (ap.resolved.loopCrops sa.ref).any (fun p => p.1 == b.sym) = true := List.any_eq_true.mpr ⟨(b.sym, d'), hm, beq_self_eq_true _⟩; rw [hAny] at hNotTiledB; simp at hNotTiledB
    have hCurEqRaw : curB = rawB := hNoSlEq bfCur hBfCurFind (by cases hS : bfCur.slideInfo? <;> simp_all)
    have hNoMentOther : boxMentionsVarExcept sa.loopVar d rawB = false := by unfold canSlideOutput at hCanSlideB; simp_bool at hCanSlideB; exact hCanSlideB.1
    rcases rawD with ⟨_ | rawLo, _ | rawHi⟩ <;> simp [isTotalArithInterval] at hTotAI'; dsimp only; split; swap; · exact hPD0
    rename_i hMonoB; obtain ⟨hMonoLo, hMonoHi⟩ := Bool.and_eq_true .. |>.mp hMonoB
    simp only [intervalAlwaysInt, Bool.and_eq_true] at hTotAI'; obtain ⟨⟨hLoT, hHiT⟩, ⟨hLoAI, hHiAI⟩⟩ := hTotAI'
    set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi; set newMin := Expr.max rawLo (.add prevHi (.const 1))
    have hChoice := computeSlideChoice_props ha hr1 hrLt hLvEq (origLoopBounds := origLoopBounds) hLoT hHiT hStT hStAI hLoAI hHiAI (le_trans hNxtGe hNxtDGe) hOmvRng
    rcases hPair : computeSlideChoice sa origLoopBounds.min stD ⟨some rawLo, some rawHi⟩ rawLo newMin with ⟨stSlide, slidLo⟩
    dsimp only at hChoice; rw [hPair] at hChoice; dsimp only at hChoice ⊢
    obtain ⟨hSlRaw, hSlCur, hSlReq, hSlBf, hSlDef, hSlSh, hSlNxt, hSlOmvMono, hSlOmvRng, hSlSafe, hSlGe, hSlKind⟩ := hChoice
    have hSubOMV' := omvList_sub (r := sa.ref) (ancOMV := ancOMV) hSlOmvMono
    set bf1 := setSlideInfoList stSlide.bufFolds b.sym ⟨sa.ref, d⟩; set curB' := curB.set d ⟨some slidLo, some rawHi⟩
    have hCurB'Eq : curB' = rawB.set d ⟨some slidLo, some rawHi⟩ := by simp [curB', hCurEqRaw]
    have hLiftS := fun {e} => exprSafe_mono (p := OkVarWithOMV ap sa.ref (omvOf sa.ref ancOMV stD.origMinVar?)) (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV') (e := e)
    have hBf1Self := setSlideInfoList_find_self (hSlBf ▸ hndD) (hSlBf ▸ hBfCurFind) ⟨sa.ref, d⟩
    have hBf1Ne : ∀ v, v ≠ b.sym → findBufFoldList? bf1 v = findBufFoldList? stD.bufFolds v := fun v hne => by dsimp only [bf1]; rw [setSlideInfoList_find_ne (hSlBf ▸ hndD) hne, hSlBf]
    have hPendNew : SlidePendingInLoop ap sa origLoopBounds ancOMV stSlide.rawMap (setBoxAssoc stSlide.curMap b.sym curB') stSlide.curShift stSlide.origMinVar? b d :=
      ⟨hStorePar', fun prod hProd' => ⟨hProdAnc prod hProd', by
          have : prod = sf.orig := Option.some.inj (hProd'.symm.trans hProd); subst this; unfold producerComputesFullCurAt at hFullCurB
          rcases Bool.or_eq_true .. |>.mp hFullCurB with hEq | hCh; · exact .inl (beq_iff_eq.mp hEq)
          cases hDC : ap.spec.loops.directChildOf sa.ref (ap.resolved.computeAt sf.orig.id) with | none => simp [hDC] at hCh | some c =>
            rw [hDC] at hCh; obtain ⟨g, hgMem, hgProp⟩ := List.any_eq_true.mp hCh; simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, beq_iff_eq] at hgProp
            exact .inr ⟨c, rfl, g, hgMem, hgProp.1, fun hAncG => by rw [(LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid g hgMem).2.1).mpr hAncG] at hgProp; simp at hgProp⟩⟩,
        hdLt, hNotTiled, fun rawB' curB'' hR' hC' => by
          rw [hSlRaw, hRawEq, hRawGet, Option.some.injEq] at hR'; subst rawB'; rw [getBoxAssoc_set_self, Option.some.injEq] at hC'; subst curB''
          exact ⟨fun d' hne iv hGetIv => ⟨boxMentionsVarExcept_eq_false_imp hNoMentOther hne hGetIv, by rw [hCurB'Eq, List.getElem?_set_ne (Ne.symm hne), hGetIv]⟩,
            rawLo, rawHi, slidLo, hGetRawD, by rw [hCurB'Eq, List.getElem?_set_self (by omega)], hLoT, hHiT, hStT, hStAI,
            exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (isTotalArithExpr_noBufField hLoT) hLoAI,
            exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (isTotalArithExpr_noBufField hHiT) hHiAI, hMonoLo, hMonoHi, hSlKind⟩⟩
    have hInv1 := loopBufFoldsInv_setSlide ha hr1 hrLt (hSlRaw ▸ hSlBf ▸ hBufD) hSlSh hSlOmvMono
      (fun v hne => by rw [getBoxAssoc_set_ne _ _ hne, hSlCur, getBoxAssoc_set_ne _ _ hne]) hb (hSlBf ▸ hBfCurFind) hSfMemSpec hProd (hProdAnc sf.orig hProd) hNotIn hNotOut hNotConst hFinSym hPendNew
    let BfOk (bf2 : List BufferFoldInfo) : Prop := (∃ bf', findBufFoldList? bf2 b.sym = some bf' ∧ bf'.slideInfo? = some ⟨sa.ref, d⟩) ∧
      (∀ v, v ≠ b.sym → findBufFoldList? bf2 v = findBufFoldList? st.bufFolds v) ∧
      LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt stSlide.rawMap (setBoxAssoc stSlide.curMap b.sym curB') stSlide.curShift stSlide.origMinVar? finalizedSyms bf2
    have hBf1Pkg : BfOk bf1 := ⟨⟨_, hBf1Self, rfl⟩, fun v hne => (hBf1Ne v hne).trans (hOtherBf v hne), hInv1⟩
    have finish : ∀ bf2, BfOk bf2 → PDim ({ stSlide with bufFolds := bf2 }, curB') := fun bf2 ⟨⟨_, hF2, hSl2⟩, h3, h4⟩ =>
      ⟨hSlRaw.trans hRawEq, hSlCur.trans hCurEq, hSlReq.trans hReqEq, le_trans hShGe hSlSh, le_trans hNxtDGe hSlNxt, fun mv hm => hSlOmvMono mv (hOmvMono mv hm), hSlOmvRng,
        by simp [curB', hLenC], List.all_eq_true.mpr fun iv hiv => (mem_set_or hiv).elim (fun h => h ▸ rfl) (List.all_eq_true.mp hBndC iv),
        fun iv hiv => (mem_set_or hiv).elim (fun h => h ▸ ⟨fun _ he => by simp at he; exact he ▸ hSlSafe, fun _ he => by simp at he; exact he ▸ hLiftS (exprSafe_of_total_alwaysInt ha hrLt hHiT hHiAI)⟩)
          (fun hm => let hIv := hSafeC iv hm; ⟨fun _ he => hLiftS (hIv.1 _ he), fun _ he => hLiftS (hIv.2 _ he)⟩),
        fun fnEnv env => by rw [hCurB'Eq]; exact ⟨boxEvalCovers_set_slidLo hGetRawD (hSlGe fnEnv env), fun eC hEC => evalPureBox_set_slidLo_imp_raw hGetRawD (hSlGe fnEnv env) hEC⟩,
        fun bf hF hNS => by rw [hF2, Option.some.injEq] at hF; subst bf; simp [hSl2] at hNS,
        fun bf si hF hS => by rw [hF2, Option.some.injEq] at hF; subst bf; simp [hSl2] at hS; subst si; rfl, h3, h4,
        fun t ht => let ⟨hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT, hGRT, hGDT, hTT, hAIT, hExtT⟩ := hDefsD t (hSlDef ▸ ht)
          ⟨hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT, hSlRaw ▸ hGRT, hGDT, hTT, intervalAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' hTT hAIT, hExtT⟩⟩
    apply finish; split; swap; · exact hBf1Pkg
    rename_i hAllConsB; obtain ⟨_, hAllCons⟩ := allConsumersInLoop_imp ha hrLt hAllConsB
    cases hExt : constExtentUpperBound sa.loopVar sa.step ⟨some rawLo, some rawHi⟩ with | none => exact hBf1Pkg | some ff =>
      dsimp only; have hnd1 : (bf1.map (·.sym)).Nodup := hInv1.1 ▸ hv.buf_syms_nodup
      exact ⟨⟨_, setDimFoldList_find_self hnd1 hBf1Self d _, rfl⟩, fun v hne => (setDimFoldList_find_ne hnd1 hne d _).trans ((hBf1Ne v hne).trans (hOtherBf v hne)),
        loopBufFoldsInv_setDimFold ha hr1 hInv1 hb hBf1Self hdLt rfl hNotIn hNotOut hNotConst hFinSym
          (dimFoldValidAt_of_constExtent ha hr1 hrLt hFindSa hLvEq hb hStorePar' hProdAnc hAllCons hNoUnpad (by rw [hSlRaw, hRawEq, hRawGet]) (fun _ h => h) hGetRawD
            (by simp [isTotalArithInterval, hLoT, hHiT]) (intervalAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (by simp [isTotalArithInterval, hLoT, hHiT]) (by simp [intervalAlwaysInt, hLoAI, hHiAI])) hExt _)
          (fun si hSi => by simp at hSi; subst si; exact LoopNest.Ancestor.refl _)⟩

end Slinky.Builder
