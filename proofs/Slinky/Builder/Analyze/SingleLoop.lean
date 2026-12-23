/-
Single-loop bounds analysis certification and monotonicity (analyzeOneLoop_props).
-/

module

public import Slinky.Builder.Analyze.RootBounds

@[expose] public section

namespace Slinky.Builder

/-! ### Section 3a: Single-Loop Analysis Certification & Monotonicity -/

theorem boxEvalCovers_refl (fnEnv : PureExprEnv) (env : Env) (b : BoxExpr) :
    BoxEvalCovers fnEnv env b b := by
  intro e1 e2 h1 h2 c hc; rw [h1, Except.ok.injEq] at h2; subst h2; exact hc

theorem boxEvalCovers_emptyReplicate {fnEnv : PureExprEnv} {env : Env} {parBox : BoxExpr} :
    BoxEvalCovers fnEnv env (List.replicate parBox.length emptyIntervalExpr) parBox := by
  intro eSub ePar hSub hPar c hc
  rw [evalPureBox_emptyReplicate, Except.ok.injEq] at hSub; subst hSub
  cases hLen : parBox.length with
  | zero => rw [List.eq_nil_of_length_eq_zero ((evalPureBox_eq_ok_iff.mp hPar).1.trans hLen)]; intro _ _ _ hd; simp at hd
  | succ _ => have hc0 := hc 0 (some 1) (some 0) (by simp [hLen]); simp at hc0; omega

theorem boxEvalCovers_set_intersect {fnEnv : PureExprEnv} {env : Env}
    {parBox : BoxExpr} {dim : Nat} {piv tile : IntervalExpr}
    (hGet : parBox[dim]? = some piv)
    (hPivBnd : isBoundedInterval piv = true) (hTileBnd : isBoundedInterval tile = true)
    (hPivSafe : IntervalSafe (fun _ => True) piv) (hTileSafe : IntervalSafe (fun _ => True) tile) :
    BoxEvalCovers fnEnv env (parBox.set dim (IntervalExpr.intersect piv tile)) parBox := by
  intro eCur ePar hCur hPar c hc d lo hi hd
  obtain ⟨_, hMapC⟩ := evalPureBox_getElem?_ok hCur; obtain ⟨hLenP, hMapP⟩ := evalPureBox_getElem?_ok hPar
  have hltP : d < parBox.length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
  have hltDim : dim < parBox.length := (List.getElem?_eq_some_iff.mp hGet).1
  by_cases hdeq : d = dim
  · subst hdeq; obtain ⟨⟨lC, hC⟩, hoiC, hEvC⟩ := hMapC d (IntervalExpr.intersect piv tile) (by simp [hltDim])
    obtain ⟨_, _, _, _, hEvPiv, _, hEqI⟩ := evalPureInterval_intersect_inv hPivBnd hTileBnd hPivSafe hTileSafe hEvC
    obtain ⟨oiP, hoiP, hEvP⟩ := hMapP d piv hGet; rw [hd, Option.some.injEq] at hoiP; subst hoiP
    rw [hEvPiv, Except.ok.injEq, Prod.mk.injEq] at hEvP; rcases hEvP with ⟨rfl, rfl⟩
    have hcI : OptIntervalContains (lC, hC) (c.getD d 0) := hc d lC hC hoiC
    rw [hEqI] at hcI; exact ((optIntervalIntersect_contains_iff ..).mp hcI).1
  · obtain ⟨oiC, hoiC, hEvC⟩ := hMapC d parBox[d] (by rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hltP])
    obtain ⟨oiP, hoiP, hEvP⟩ := hMapP d parBox[d] (List.getElem?_eq_getElem hltP)
    rw [hd, Option.some.injEq] at hoiP; subst hoiP; rw [hEvC, Except.ok.injEq] at hEvP; subst hEvP; exact hc d lo hi hoiC

theorem idxOf?_filter_lt {α : Type} [BEq α] [LawfulBEq α] {p : α → Bool} :
    ∀ {l : List α} {a b : α} {ia ib : Nat},
      l.Nodup →
      idxOf? l a = some ia → idxOf? l b = some ib → ia < ib →
      p a = true → p b = true →
      ∃ ja jb, idxOf? (l.filter p) a = some ja ∧ idxOf? (l.filter p) b = some jb ∧ ja < jb
  | [], _, _, _, _, _, ha, _, _, _, _ => by simp [idxOf?] at ha
  | x :: rest, a, b, ia, ib, hnd, ha, hb, hlt, hpa, hpb => by
    simp only [List.nodup_cons] at hnd; unfold idxOf? at ha hb; simp only [List.filter_cons]
    by_cases hxa : x = a
    · subst hxa; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at ha; subst ha
      have hbf : (x == b) = false := beq_false_of_ne fun h => by subst h; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hb; omega
      simp only [hbf, Bool.false_eq_true, ↓reduceIte, hpa] at hb ⊢
      cases hrb : idxOf? rest b with | none => simp [hrb] at hb | some _ =>
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (List.mem_filter.mpr ⟨List.mem_of_getElem? (idxOf?_some_getElem? hrb), hpb⟩)
      exact ⟨0, k + 1, by simp [idxOf?], by unfold idxOf?; simp [hbf, idxOf?_eq_some_of_nodup (hnd.2.filter p) (by rw [List.getElem?_eq_getElem hk, hgk])], Nat.zero_lt_succ k⟩
    · have haf : (x == a) = false := beq_false_of_ne hxa; simp only [haf, Bool.false_eq_true, ↓reduceIte] at ha
      cases hra : idxOf? rest a with | none => simp [hra] at ha | some ia' =>
      simp only [hra, Option.map_some, Option.some.injEq] at ha
      have hbf : (x == b) = false := beq_false_of_ne fun h => by subst h; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hb; omega
      simp only [hbf, Bool.false_eq_true, ↓reduceIte] at hb
      cases hrb : idxOf? rest b with | none => simp [hrb] at hb | some ib' =>
      simp only [hrb, Option.map_some, Option.some.injEq] at hb
      obtain ⟨ja, jb, hja, hjb, hjlt⟩ := idxOf?_filter_lt hnd.2 hra hrb (by omega) hpa hpb
      cases p x with | false => exact ⟨ja, jb, hja, hjb, hjlt⟩ | true => exact ⟨ja + 1, jb + 1, by unfold idxOf?; simp [haf, hja], by unfold idxOf?; simp [hbf, hjb], by omega⟩

/-! ### Private Helpers for Single-Loop Certification & Monotonicity -/

section SingleLoopHelpers

private structure LoopAn where
  spec : PipelineSpec
  sched : ResolvedSchedule
  san : Sanitizer
  sanFuncs : List SanitizedFunc
  r : LoopRef
  parentBounds : List (Var × BoxExpr)
  hv : ResolvedValid spec sched
  hsfr : SanFuncsReady spec sched san sanFuncs
  hr1 : 1 ≤ r
  hrLt : r < spec.loops.size
  hPar : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧ box.length = b.dims.length ∧
    BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧ (b.sym ∉ spec.inputs → isBoundedBox box = true)

private abbrev tileIv (lv : Var) (step : Expr) : IntervalExpr := ⟨some (.var lv), some (.sub (.add (.var lv) step) (.const 1))⟩
private abbrev isIntBuf (spec : PipelineSpec) (b : BufferExpr) : Prop := b.sym ∉ spec.inputs ∧ b.constant.isNone = true
private abbrev BufMapInv (spec : PipelineSpec) (P : BufferExpr → BoxExpr → Prop) (m : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, ∀ box, getBoxAssoc m b.sym = some box → P b box
private abbrev rawInBox (sf : SanitizedFunc) (sinp : SanitizedFuncInput) (obs : List BoxExpr) : BoxExpr :=
  computeInputBounds sf.toFunc sinp.toFuncInput obs
private abbrev optReqBox (rq0 : List (Var × BoxExpr)) (v : Var) (parBox : BoxExpr) (rank : Nat) : BoxExpr :=
  match getBoxAssoc rq0 v with | some rb => boxIntersect rb parBox | none => List.replicate rank emptyIntervalExpr
private abbrev LoopCbProps (c : LoopAn) (b : BufferExpr) (box : BoxExpr) : Prop :=
  box.length = b.dims.length ∧ BoxSafe (OkVarAtScope c.spec c.sched c.san c.r) box ∧
  (b.sym ∉ c.spec.inputs → isBoundedBox box = true ∧ ∀ parBox, getBoxAssoc c.parentBounds b.sym = some parBox → ∀ fnEnv env, BoxEvalCovers fnEnv env box parBox)
private abbrev LoopReqSafe (c : LoopAn) (b : BufferExpr) (box : BoxExpr) : Prop :=
  isIntBuf c.spec b ∧ box.length = b.dims.length ∧ BoxSafe (OkVarAtScope c.spec c.sched c.san c.r) box ∧ isBoundedBox box = true
private abbrev LoopReqMono (spec : PipelineSpec) (rqA rqB : List (Var × BoxExpr)) : Prop :=
  ∀ b ∈ spec.buffers, ∀ prevBox, getBoxAssoc rqA b.sym = some prevBox →
    ∃ newBox, getBoxAssoc rqB b.sym = some newBox ∧ ∀ fnEnv env, BoxEvalSub fnEnv env prevBox newBox

variable {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer} {sanFuncs : List SanitizedFunc}

private theorem buf_eq_of_sym_eq (hv : ResolvedValid spec sched) {a b : BufferExpr} (ha : a ∈ spec.buffers) (hb : b ∈ spec.buffers) (heq : a.sym = b.sym) : a = b :=
  Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨ha, rfl⟩).symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, heq.symm⟩))
private theorem not_len_or_unbounded {box : BoxExpr} {rank : Nat} (h : ¬ ((box.length != rank || !isBoundedBox box) = true)) :
    box.length = rank ∧ isBoundedBox box = true := by
  simp only [Bool.or_eq_true, bne_iff_ne, Bool.not_eq_true', not_or, Decidable.not_not, Bool.not_eq_false] at h; exact h
private theorem isIntBuf_bool_iff {b : BufferExpr} : (!(b.sym ∈ spec.inputs) && b.constant.isNone) = true ↔ isIntBuf spec b := by simp [isIntBuf]
private theorem skipOut_bool_iff {crops : List (Var × Nat)} {v : Var} :
    (decide (v ∈ spec.outputs) || crops.any (fun p => p.1 == v)) = true ↔ v ∈ spec.outputs ∨ ∃ d, (v, d) ∈ crops := by simp [List.any_eq_true, beq_iff_eq]
private theorem boxSafe_par_to_r {r : LoopRef} (hr1 : 1 ≤ r) {box : BoxExpr}
    (h : BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box) : BoxSafe (OkVarAtScope spec sched san r) box :=
  fun iv hiv => intervalSafe_mono (fun _ => okVarAtScope_mono (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _))) (h iv hiv)
private theorem outBoxes_buf_get (hv : ResolvedValid spec sched) {f : Func} (hf : f ∈ spec.funcs) {cb : List (Var × BoxExpr)} {outBoxes : List BoxExpr}
    (hMap : f.outputs.mapM (fun o => getBoxAssoc cb o.buffer) = some outBoxes) {j : Nat} {o : FuncOutput} {ob : BoxExpr}
    (hgo : f.outputs[j]? = some o) (hgob : outBoxes[j]? = some ob) :
    ∃ b ∈ spec.buffers, b.sym = o.buffer ∧ isIntBuf spec b ∧ getBoxAssoc cb b.sym = some ob := by
  obtain ⟨ob', hob', hget⟩ := (mapM_option_getElem hMap).2 j o hgo; rw [hgob, Option.some.injEq] at hob'; subst hob'
  have hoMem := List.mem_of_getElem? hgo; obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid f hf o hoMem
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  exact ⟨b, hbM.1, hbM.2, ⟨fun hi => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi; hNoP f hf o hoMem hbM.2.symm,
    by cases hc : b.constant with | none => rfl | some _ => exact absurd hbM.2.symm ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hc]) f hf o hoMem)⟩, hbM.2 ▸ hget⟩
private theorem crop_buf_props (hv : ResolvedValid spec sched) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    {buf : Var} {dim : Nat} (hmem : (buf, dim) ∈ sched.loopCrops r) : ∃ b ∈ spec.buffers, b.sym = buf ∧ isIntBuf spec b ∧ dim < b.dims.length := by
  obtain ⟨fP, b, hProd, hfb, hdLt, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 buf dim hmem
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  exact ⟨b, hbM.1, hbM.2, ⟨fun hi => let ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi; hNoP fP hfP oP hoP (hoEq.trans hbM.2.symm),
    by cases hc : b.constant with | none => rfl | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hc]) fP hfP oP hoP)⟩, hdLt⟩
private theorem tileIv_safe (hv : ResolvedValid spec sched) (hwf : san.WellFormed) (hInit : san.initVarId = sched.nextVarId) {r : LoopRef} {step : Expr}
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) (hStepSafe : ExprSafe (OkVarAtScope spec sched san 0) step) :
    IntervalSafe (OkVarAtScope spec sched san r) (tileIv (sched.loopVar r) step) := by
  have hLvOk := okVarAtScope_loopVar hv hwf hInit hr1 hrLt
  have hStepR := exprSafe_mono (fun _ => okVarAtScope_mono (LoopNest.root_ancestor hv.tree_wf hrLt)) hStepSafe
  refine ⟨fun _ he => by simp only [Option.some.injEq] at he; subst he; exact ⟨rfl, rfl, fun v h => by simp [exprMentionsVar] at h; exact h ▸ hLvOk⟩,
    fun _ he => by simp only [Option.some.injEq] at he; subst he; refine ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStepR.1],
      by simp [Expr.sub, Expr.add, exprHasNoBufField, hStepR.2.1], fun v hvm => ?_⟩
                   simp only [Expr.sub, Expr.add, exprMentionsVar, Bool.or_eq_true, beq_iff_eq, Bool.or_false] at hvm; exact hvm.elim (· ▸ hLvOk) (hStepR.2.2 v)⟩
private theorem bufMapInv_union {P : BufferExpr → BoxExpr → Prop} (hv : ResolvedValid spec sched) {m : List (Var × BoxExpr)} {b : BufferExpr} {box : BoxExpr}
    (hm : BufMapInv spec P m) (hb : b ∈ spec.buffers) (hP : P b box) (hJoin : ∀ prev, P b prev → P b (boxUnion prev box)) :
    BufMapInv spec P (unionBoxAssoc m b.sym box) := fun x hx bx hg => by
  by_cases hxs : x.sym = b.sym
  · obtain rfl := buf_eq_of_sym_eq hv hx hb hxs; rw [getBoxAssoc_union_self] at hg
    cases hp : getBoxAssoc m x.sym <;> simp only [hp, Option.some.injEq] at hg <;> subst hg; exact hP; exact hJoin _ (hm x hx _ hp)
  · rw [getBoxAssoc_union_ne _ _ hxs] at hg; exact hm x hx bx hg
private theorem optIntervalEmptyAwareUnion_sub {loA hiA loB hiB : Int} :
    OptIntervalSubset (some loA, some hiA) (optIntervalEmptyAwareUnion (some loA, some hiA) (some loB, some hiB)) ∧
    OptIntervalSubset (some loB, some hiB) (optIntervalEmptyAwareUnion (some loA, some hiA) (some loB, some hiB)) := by
  dsimp only [optIntervalEmptyAwareUnion]; split_ifs with h1 h2
  · exact ⟨Or.inl ⟨loA, hiA, rfl, rfl, h1⟩, optIntervalSubset_refl _⟩
  · exact ⟨optIntervalSubset_refl _, Or.inl ⟨loB, hiB, rfl, rfl, h2⟩⟩
  · exact ⟨Or.inr ⟨by simp, by simp⟩, Or.inr ⟨by simp, by simp⟩⟩

private theorem analyzeOneLoop_elim (hv : ResolvedValid spec sched) {r : LoopRef} {step mw : Expr}
    {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    sa.ref = r ∧ sa.loopVar = sched.loopVar r ∧ sa.step = step ∧ sa.maxWorkers = mw ∧
    (∀ (Q : List (Var × Nat) → IntervalExpr → Prop),
      (∀ buf dim rem pb piv, sched.loopCrops r = (buf, dim) :: rem → getBoxAssoc parentBounds buf = some pb → pb[dim]? = some piv → isBoundedInterval piv = true → Q [(buf, dim)] piv) →
      (∀ done buf dim rem acc pb piv, sched.loopCrops r = done ++ (buf, dim) :: rem → done ≠ [] → Q done acc →
        getBoxAssoc parentBounds buf = some pb → pb[dim]? = some piv → isBoundedInterval piv = true → Q (done ++ [(buf, dim)]) (emptyAwareIntervalUnion acc piv)) →
      Q (sched.loopCrops r) sa.loopBounds) ∧
    ∃ curBounds0 reqFin,
      ((∀ v, (∀ dim, (v, dim) ∉ sched.loopCrops r) → getBoxAssoc curBounds0 v = getBoxAssoc parentBounds v) ∧
       (∀ buf dim, (buf, dim) ∈ sched.loopCrops r → ∃ parBox piv, getBoxAssoc parentBounds buf = some parBox ∧ parBox[dim]? = some piv ∧
          getBoxAssoc curBounds0 buf = some (parBox.set dim (IntervalExpr.intersect piv (tileIv (sched.loopVar r) step))))) ∧
      (sched.loopFuncs r).foldlM (loopPropagateFunc spec sanFuncs r (sched.loopCrops r) parentBounds) (curBounds0, []) = .ok (sa.bounds, reqFin) := by
  obtain ⟨hCropsNe, hCropsNodup, _⟩ := hv.loopCrops_valid r hr1 hrLt
  unfold analyzeOneLoop at hRun; simp only [bind, Except.bind] at hRun
  split at hRun <;> [simp at hRun; rename_i lBounds? hFoldLB]
  split at hRun <;> [rename_i lb; simp at hRun]
  split at hRun <;> [simp at hRun; rename_i curBounds0 hFoldCB0]
  split at hRun <;> [simp at hRun; rename_i pFin hFoldLF]
  rcases pFin with ⟨curBounds, reqFin⟩; peel_monad at hRun; subst hRun
  refine ⟨rfl, rfl, rfl, rfl, fun Q hBase hStepQ => ?_, curBounds0, reqFin, ?_, hFoldLF⟩
  · have hInv := foldlM_except_inv (P := fun done acc? => (done = [] → acc? = none) ∧ (done ≠ [] → ∃ acc, acc? = some acc ∧ Q done acc))
      (sched.loopCrops r) none (some lb) ⟨fun _ => rfl, fun h => absurd rfl h⟩ ?_ hFoldLB
    · obtain ⟨acc, hEq, hQ⟩ := hInv.2 hCropsNe; exact Option.some.inj hEq ▸ hQ
    · rintro done ⟨buf, dim⟩ rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep
      cases hpb : getBoxAssoc parentBounds buf with | none => simp [hpb] at hStep | some pb =>
      simp only [hpb] at hStep; cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
      simp only [hpiv] at hStep; split at hStep <;> [simp at hStep; rename_i hBnd]
      simp only [Bool.not_eq_true', Bool.not_eq_false] at hBnd; peel_monad at hStep; subst hStep; refine ⟨by simp, fun _ => ?_⟩
      cases hAcc : acc? with
      | none => have hD : done = [] := by by_contra hne; obtain ⟨_, ha, _⟩ := hNe hne; simp [hAcc] at ha
                subst hD; exact ⟨piv, rfl, hBase buf dim rem pb piv (by simpa using hSplit) hpb hpiv hBnd⟩
      | some acc => have hD : done ≠ [] := fun h => by rw [hNil h] at hAcc; simp at hAcc
                    obtain ⟨acc0, hEq, hQ⟩ := hNe hD; rw [hAcc, Option.some.injEq] at hEq; subst hEq
                    exact ⟨emptyAwareIntervalUnion acc piv, rfl, hStepQ done buf dim rem acc pb piv hSplit hD hQ hpb hpiv hBnd⟩
  · refine foldlM_except_inv (P := fun done cb => (∀ v, (∀ dim, (v, dim) ∉ done) → getBoxAssoc cb v = getBoxAssoc parentBounds v) ∧
      (∀ buf dim, (buf, dim) ∈ done → ∃ parBox piv, getBoxAssoc parentBounds buf = some parBox ∧ parBox[dim]? = some piv ∧
        getBoxAssoc cb buf = some (parBox.set dim (IntervalExpr.intersect piv (tileIv (sched.loopVar r) step)))))
      (sched.loopCrops r) parentBounds curBounds0 ⟨fun _ _ => rfl, by simp⟩ ?_ hFoldCB0
    rintro done ⟨buf, dim⟩ rem cbA cbB hSplit ⟨hPres, hDone⟩ hStep
    have hBufNotDone : ∀ d', (buf, d') ∉ done := fun d' hm => by
      have hnd := hCropsNodup; rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hnd
      exact hnd.2.2 buf (List.mem_map.mpr ⟨(buf, d'), hm, rfl⟩) buf List.mem_cons_self rfl
    cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
    simp only [hpb] at hStep; cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
    simp only [hpiv, Except.ok.injEq] at hStep; subst hStep
    refine ⟨fun v hv => by rw [getBoxAssoc_set_ne _ _ fun heq => hv dim (by simp [heq])]; exact hPres v fun d' hd' => hv d' (by simp [hd']),
      fun buf' dim' hmem => (List.mem_append.mp hmem).elim
        (fun hInD => let ⟨pB', piv', h1, h2, h3⟩ := hDone buf' dim' hInD; ⟨pB', piv', h1, h2,
          by rw [getBoxAssoc_set_ne cbA (v := buf) (w := buf') _ fun heq => hBufNotDone dim' (heq ▸ hInD)]; exact h3⟩)
        (fun hEq => by simp only [List.mem_singleton, Prod.mk.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
                       exact ⟨pb, piv, (hPres buf' hBufNotDone).symm.trans hpb, hpiv, getBoxAssoc_set_self ..⟩)⟩

private abbrev LoopOutSpec (c : LoopAn) (outs : List FuncOutput) (cb0 rq0 cb : List (Var × BoxExpr)) : Prop :=
  (∀ v, (∀ o ∈ outs, o.buffer ∈ c.spec.outputs ∨ (∃ d, (o.buffer, d) ∈ c.sched.loopCrops c.r) ∨ o.buffer ≠ v) → getBoxAssoc cb v = getBoxAssoc cb0 v) ∧
  (∀ o ∈ outs, o.buffer ∉ c.spec.outputs → (∀ d, (o.buffer, d) ∉ c.sched.loopCrops c.r) →
    ∃ bExpr pb, c.spec.findBuffer? o.buffer = some bExpr ∧ getBoxAssoc c.parentBounds o.buffer = some pb ∧
      let reqB := optReqBox rq0 o.buffer pb bExpr.dims.length; reqB.length = bExpr.dims.length ∧ isBoundedBox reqB = true ∧ getBoxAssoc cb o.buffer = some reqB)
private abbrev LoopInStep (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr) (rqA : List (Var × BoxExpr)) (sinp : SanitizedFuncInput) (rqB : List (Var × BoxExpr)) : Prop :=
  ∃ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf ∧ ((isIntBuf spec inBuf ∧ (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧
    isBoundedBox (rawInBox sf sinp outBoxes) = true ∧ rqB = unionBoxAssoc rqA inBuf.sym (rawInBox sf sinp outBoxes)) ∨ (¬ isIntBuf spec inBuf ∧ rqB = rqA))
private abbrev LoopPadSpec (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr) (rq1 rq2 : List (Var × BoxExpr)) : Prop :=
  (rq2 = rq1 ∧ ∀ copyOp o ob padInp padBuf, sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
    sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf → ¬ isIntBuf spec padBuf) ∨
  (∃ copyOp s0 padInp o ob padBuf, sf.orig.kind = .copy copyOp true ∧ sf.inputs = [s0, padInp] ∧ sf.orig.outputs = [o] ∧ outBoxes = [ob] ∧
    spec.findBuffer? padInp.orig.buffer = some padBuf ∧ isIntBuf spec padBuf ∧ (ob.take padBuf.dims.length).length = padBuf.dims.length ∧
    isBoundedBox (ob.take padBuf.dims.length) = true ∧ rq2 = unionBoxAssoc rq1 padBuf.sym (ob.take padBuf.dims.length))

private theorem loopPropagateFunc_elim (c : LoopAn) {cb0 rq0 cb2 rq2 : List (Var × BoxExpr)} {fid : FuncId}
    (hStep : loopPropagateFunc c.spec c.sanFuncs c.r (c.sched.loopCrops c.r) c.parentBounds (cb0, rq0) fid = .ok (cb2, rq2)) :
    ∃ sf outBoxes rq1, c.sanFuncs.find? (fun x => x.orig.id == fid) = some sf ∧ LoopOutSpec c sf.orig.outputs cb0 rq0 cb2 ∧
      sf.orig.outputs.mapM (fun o => getBoxAssoc cb2 o.buffer) = some outBoxes ∧
      (∀ (P : List SanitizedFuncInput → List (Var × BoxExpr) → Prop), P [] rq0 →
        (∀ doneI sinp remI rqA rqB, sf.inputs = doneI ++ sinp :: remI → P doneI rqA → LoopInStep c.spec sf outBoxes rqA sinp rqB → P (doneI ++ [sinp]) rqB) → P sf.inputs rq1) ∧
      LoopPadSpec c.spec sf outBoxes rq1 rq2 := by
  unfold loopPropagateFunc at hStep; simp only [bind, Except.bind] at hStep
  cases hFindSf : c.sanFuncs.find? (fun x => x.orig.id == fid) with | none => simp [hFindSf] at hStep | some sf =>
  simp only [hFindSf] at hStep; have hsfMem := List.mem_of_find?_eq_some hFindSf; have hfMem := c.hsfr.mem_spec sf hsfMem
  split at hStep <;> [simp at hStep; rename_i cb1 hOutFold]
  split at hStep <;> [simp at hStep; rename_i outBoxes hOutBoxes]
  split at hStep <;> [simp at hStep; rename_i rq1 hInFold]
  have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc cb1 o.buffer) = some outBoxes :=
    mapM_option_of_except (fun o ob ho => by cases h0 : getBoxAssoc cb1 o.buffer <;> simp_all) hOutBoxes
  have hPadBoth : cb2 = cb1 ∧ LoopPadSpec c.spec sf outBoxes rq1 rq2 := by
    cases hk : sf.orig.kind with
    | call _ _ _ => simp only [hk] at hStep; peel_monad at hStep; exact ⟨hStep.1.symm, Or.inl ⟨hStep.2.symm, by simp [hk]⟩⟩
    | copy copyOp isPadded =>
      cases isPadded with
      | false => simp only [hk] at hStep; peel_monad at hStep; exact ⟨hStep.1.symm, Or.inl ⟨hStep.2.symm, by simp [hk]⟩⟩
      | true =>
        obtain ⟨_, _, o, _, _, hInO, hOutO, _⟩ := (c.hv.copy_struct sf.orig hfMem copyOp true hk).2.2.1 rfl
        have hInLen : sf.inputs.length = 2 := by rw [c.hsfr.inputs_len sf hsfMem, hInO]; rfl
        have hOBLen : outBoxes.length = 1 := by rw [(mapM_option_getElem hOutBoxesOpt).1, hOutO]; rfl
        rcases hsi : sf.inputs with _ | ⟨s0, _ | ⟨padInp, _ | _⟩⟩ <;> simp [hsi] at hInLen
        rcases hob : outBoxes with _ | ⟨ob, _ | _⟩ <;> simp [hob] at hOBLen
        simp only [hk, hsi, hob] at hStep
        cases hfbP : c.spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
        simp only [hfbP] at hStep
        by_cases hIntP : (!(padBuf.sym ∈ c.spec.inputs) && padBuf.constant.isNone) = true
        · simp only [hIntP, ↓reduceIte] at hStep; split at hStep <;> [simp at hStep; rename_i hNB]
          peel_monad at hStep; obtain ⟨hL, hB⟩ := not_len_or_unbounded hNB
          exact ⟨hStep.1.symm, Or.inr ⟨copyOp, s0, padInp, o, ob, padBuf, hk, hsi, hOutO, rfl, hfbP, isIntBuf_bool_iff.mp hIntP, hL, hB, hStep.2.symm⟩⟩
        · simp only [hIntP, Bool.false_eq_true, ↓reduceIte] at hStep; peel_monad at hStep
          refine ⟨hStep.1.symm, Or.inl ⟨hStep.2.symm, fun _ _ _ pI pB _ _ _ hgetP hfbP' => ?_⟩⟩
          simp only [hsi, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP
          subst hgetP; rw [hfbP, Option.some.injEq] at hfbP'; subst hfbP'; exact fun h => hIntP (isIntBuf_bool_iff.mpr h)
  obtain ⟨rfl, hPad⟩ := hPadBoth
  have hOutInv : LoopOutSpec c sf.orig.outputs cb0 rq0 cb2 := by
    refine foldlM_except_inv (P := fun doneO cb => LoopOutSpec c doneO cb0 rq0 cb) sf.orig.outputs cb0 cb2 ⟨fun _ _ => rfl, by simp⟩ ?_ hOutFold
    intro doneO o _ cbA cbB hSplitO ⟨hPres, hDone⟩ hStepO
    by_cases hSkip : (decide (o.buffer ∈ c.spec.outputs) || (c.sched.loopCrops c.r).any (fun p => p.1 == o.buffer)) = true
    · simp only [hSkip, ↓reduceIte] at hStepO; peel_monad at hStepO; subst hStepO
      exact ⟨fun v hv => hPres v fun x hx => hv x (by simp [hx]), fun x hx hno hnt => (List.mem_append.mp hx).elim (hDone x · hno hnt)
        (fun h2 => by simp at h2; subst h2; exact (skipOut_bool_iff.mp hSkip).elim (absurd · hno) fun ⟨d, hd⟩ => absurd hd (hnt d))⟩
    · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hStepO
      have hNotSkip : o.buffer ∉ c.spec.outputs ∧ ∀ d, (o.buffer, d) ∉ c.sched.loopCrops c.r :=
        ⟨fun h => hSkip (skipOut_bool_iff.mpr (Or.inl h)), fun d hd => hSkip (skipOut_bool_iff.mpr (Or.inr ⟨d, hd⟩))⟩
      cases hfb : c.spec.findBuffer? o.buffer with | none => simp [hfb] at hStepO | some bExpr =>
      simp only [hfb] at hStepO; cases hpb : getBoxAssoc c.parentBounds o.buffer with | none => simp [hpb] at hStepO | some pb =>
      simp only [hpb] at hStepO; set reqB := optReqBox rq0 o.buffer pb bExpr.dims.length
      change (if (reqB.length != bExpr.dims.length || !isBoundedBox reqB) = true then Except.error _ else Except.ok (setBoxAssoc cbA o.buffer reqB)) = .ok cbB at hStepO
      by_cases hBad : (reqB.length != bExpr.dims.length || !isBoundedBox reqB) = true
      · simp [hBad] at hStepO
      · simp only [hBad, Bool.false_eq_true, ↓reduceIte] at hStepO; peel_monad at hStepO; subst hStepO
        obtain ⟨hL, hB⟩ := not_len_or_unbounded hBad
        have hoNd : ∀ x ∈ doneO, x.buffer ≠ o.buffer := fun x hx heq => by
          have hnd := c.hv.all_out_bufs_nodup; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hfMem
          rw [show c.spec.funcs = c.spec.funcs.take k ++ sf.orig :: c.spec.funcs.drop (k + 1) by
            conv_lhs => rw [← List.take_append_drop k c.spec.funcs]; rw [List.drop_eq_getElem_cons hk, hgk], List.flatMap_append, List.flatMap_cons] at hnd
          have hndO := (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
          rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hndO
          exact hndO.2.2 o.buffer (List.mem_map.mpr ⟨x, hx, heq⟩) o.buffer List.mem_cons_self rfl
        refine ⟨fun v hv => ?_, fun x hx hno hnt => (List.mem_append.mp hx).elim
          (fun hxd => let ⟨bX, pbX, h1, h2, h3, h4, h5⟩ := hDone x hxd hno hnt; ⟨bX, pbX, h1, h2, h3, h4, by rw [getBoxAssoc_set_ne _ _ (hoNd x hxd)]; exact h5⟩)
          (fun hx1 => by simp at hx1; subst hx1; exact ⟨bExpr, pb, hfb, hpb, hL, hB, getBoxAssoc_set_self ..⟩)⟩
        have hne : v ≠ o.buffer := by rcases hv o (by simp) with h1 | ⟨d, hd⟩ | h3; exact absurd h1 hNotSkip.1; exact absurd hd (hNotSkip.2 d); exact Ne.symm h3
        rw [getBoxAssoc_set_ne _ _ hne]; exact hPres v fun x hx => hv x (by simp [hx])
  refine ⟨sf, outBoxes, rq1, rfl, hOutInv, hOutBoxesOpt, fun P h0 hS => foldlM_except_inv (P := P) sf.inputs rq0 rq1 h0 (fun doneI sinp remI rqA rqB hSp hP hSt => ?_) hInFold, hPad⟩
  cases hfb : c.spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hSt | some inBuf =>
  simp only [hfb] at hSt; refine hS doneI sinp remI rqA rqB hSp hP ⟨inBuf, hfb, ?_⟩
  by_cases hInt : (!(inBuf.sym ∈ c.spec.inputs) && inBuf.constant.isNone) = true
  · simp only [hInt, ↓reduceIte] at hSt; split at hSt <;> [simp at hSt; rename_i hNB]
    peel_monad at hSt; obtain ⟨hL, hB⟩ := not_len_or_unbounded hNB; exact Or.inl ⟨isIntBuf_bool_iff.mp hInt, hL, hB, hSt.symm⟩
  · simp only [hInt, Bool.false_eq_true, ↓reduceIte] at hSt; peel_monad at hSt; exact Or.inr ⟨fun h => hInt (isIntBuf_bool_iff.mpr h), hSt.symm⟩

private theorem cb2_upd {P : BufferExpr → BoxExpr → Prop} (c : LoopAn) {cb0 cb2 rq0 : List (Var × BoxExpr)} {sf : SanitizedFunc}
    (hOut : LoopOutSpec c sf.orig.outputs cb0 rq0 cb2)
    (hNew : ∀ o ∈ sf.orig.outputs, o.buffer ∉ c.spec.outputs → (∀ d, (o.buffer, d) ∉ c.sched.loopCrops c.r) →
      ∀ bExpr pb, c.spec.findBuffer? o.buffer = some bExpr → getBoxAssoc c.parentBounds o.buffer = some pb →
        let reqB := optReqBox rq0 o.buffer pb bExpr.dims.length; reqB.length = bExpr.dims.length → isBoundedBox reqB = true → P bExpr reqB) :
    (BufMapInv c.spec P cb0 → BufMapInv c.spec P cb2) ∧
    ((∀ b ∈ c.spec.buffers, ∃ box, getBoxAssoc cb0 b.sym = some box) → ∀ b ∈ c.spec.buffers, ∃ box, getBoxAssoc cb2 b.sym = some box) := by
  have hCase : ∀ b ∈ c.spec.buffers, (∃ box, getBoxAssoc cb2 b.sym = some box ∧ P b box) ∨ getBoxAssoc cb2 b.sym = getBoxAssoc cb0 b.sym := fun b hb => by
    by_cases hHit : ∃ o ∈ sf.orig.outputs, o.buffer = b.sym ∧ o.buffer ∉ c.spec.outputs ∧ (∀ d, (o.buffer, d) ∉ c.sched.loopCrops c.r)
    · obtain ⟨o, ho, hob, hno, hnt⟩ := hHit; obtain ⟨bExpr, pb, hfb, hpb, hlen, hbnd, hget⟩ := hOut.2 o ho hno hnt
      have hbM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfb
      obtain rfl := buf_eq_of_sym_eq c.hv hb hbM.1 (hob.symm.trans hbM.2.symm)
      exact Or.inl ⟨_, hob ▸ hget, hNew o ho hno hnt b pb hfb hpb hlen hbnd⟩
    · refine Or.inr (hOut.1 b.sym fun o ho => ?_)
      by_cases h1 : o.buffer ∈ c.spec.outputs; · exact Or.inl h1
      by_cases h2 : ∃ d, (o.buffer, d) ∈ c.sched.loopCrops c.r; · exact Or.inr (Or.inl h2)
      exact Or.inr (Or.inr fun heq => hHit ⟨o, ho, heq, h1, fun d hd => h2 ⟨d, hd⟩⟩)
  exact ⟨fun hCb0 b hb box hg => (hCase b hb).elim (fun ⟨bx, hbx, hp⟩ => Option.some.inj (hg.symm.trans hbx) ▸ hp) (fun hEq => hCb0 b hb box (hEq ▸ hg)),
    fun hDom b hb => (hCase b hb).elim (fun ⟨bx, hbx, _⟩ => ⟨bx, hbx⟩) (fun hEq => hEq ▸ hDom b hb)⟩

private theorem loopReqMono_trans {a b d : List (Var × BoxExpr)} (h1 : LoopReqMono spec a b) (h2 : LoopReqMono spec b d) : LoopReqMono spec a d :=
  fun buf hb pb hp => let ⟨mb, hm, s1⟩ := h1 buf hb pb hp; let ⟨nb, hn, s2⟩ := h2 buf hb mb hm; ⟨nb, hn, fun fnEnv env => boxEvalSub_trans (s1 fnEnv env) (s2 fnEnv env)⟩

private theorem loopUnion_props (c : LoopAn) {rqA : List (Var × BoxExpr)} {inBuf : BufferExpr} {addBox : BoxExpr}
    (hMem : inBuf ∈ c.spec.buffers) (hSafe : BufMapInv c.spec (LoopReqSafe c) rqA) (hAdd : LoopReqSafe c inBuf addBox) :
    BufMapInv c.spec (LoopReqSafe c) (unionBoxAssoc rqA inBuf.sym addBox) ∧ LoopReqMono c.spec rqA (unionBoxAssoc rqA inBuf.sym addBox) ∧
    ∃ newBox, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addBox) inBuf.sym = some newBox ∧ ∀ fnEnv env, BoxEvalSub fnEnv env addBox newBox := by
  have hUn : ∀ prev, getBoxAssoc rqA inBuf.sym = some prev →
      (∀ fnEnv env, BoxEvalSub fnEnv env prev (boxUnion prev addBox)) ∧ (∀ fnEnv env, BoxEvalSub fnEnv env addBox (boxUnion prev addBox)) := fun prev hp => by
    obtain ⟨_, hPL, hPS, hPB⟩ := hSafe inBuf hMem prev hp
    have hI := fun (fnEnv : PureExprEnv) (env : Env) v (hU : evalPureBox fnEnv env (boxUnion prev addBox) = .ok v) =>
      evalPureBox_boxUnion_inv (hPL.trans hAdd.2.1.symm) hPB hAdd.2.2.2 (boxSafe_true_of_okVar hPS) (boxSafe_true_of_okVar hAdd.2.2.1) hU
    exact ⟨fun fnEnv env _ hU => let ⟨va, _, hva, _, hL, _⟩ := hI fnEnv env _ hU; ⟨va, hva, hL⟩,
           fun fnEnv env _ hU => let ⟨_, vb, _, hvb, _, hR⟩ := hI fnEnv env _ hU; ⟨vb, hvb, hR⟩⟩
  refine ⟨bufMapInv_union c.hv hSafe hMem hAdd fun _ ⟨_, hl, hs, hb⟩ =>
      ⟨hAdd.1, by rw [boxUnion_length, hl, hAdd.2.1, Nat.max_self], boxUnion_safe hs hAdd.2.2.1, isBoundedBox_boxUnion hb hAdd.2.2.2⟩,
    fun b hb prev hprev => if hbs : b.sym = inBuf.sym then by
      obtain rfl := buf_eq_of_sym_eq c.hv hb hMem hbs; exact ⟨_, by rw [getBoxAssoc_union_self, hprev], (hUn prev hprev).1⟩
    else ⟨prev, by rw [getBoxAssoc_union_ne _ _ hbs]; exact hprev, fun fnEnv env => boxEvalSub_refl fnEnv env prev⟩,
    by rw [getBoxAssoc_union_self]; cases hprev : getBoxAssoc rqA inBuf.sym with
      | none => exact ⟨addBox, rfl, fun fnEnv env => boxEvalSub_refl fnEnv env addBox⟩ | some prev => exact ⟨_, rfl, (hUn prev hprev).2⟩⟩

private abbrev LoopInpsCov (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr) (inps : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
  ∀ sinp ∈ inps, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf → isIntBuf spec inBuf →
    (rawInBox sf sinp outBoxes).length = inBuf.dims.length ∧ isBoundedBox (rawInBox sf sinp outBoxes) = true ∧
    ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧ ∀ fnEnv env, BoxEvalSub fnEnv env (rawInBox sf sinp outBoxes) rqBox
private abbrev LoopPadCov (spec : PipelineSpec) (sf : SanitizedFunc) (outBoxes : List BoxExpr) (rq : List (Var × BoxExpr)) : Prop :=
  ∀ copyOp o ob padInp padBuf, sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
    sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf → isIntBuf spec padBuf →
    ∃ rqPad, getBoxAssoc rq padBuf.sym = some rqPad ∧ ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rqPad
private theorem loopInpsCov_mono (hv : ResolvedValid spec sched) {sf : SanitizedFunc} {outBoxes : List BoxExpr} {inps : List SanitizedFuncInput} {rqA rqB : List (Var × BoxExpr)}
    (hM : LoopReqMono spec rqA rqB) (hC : LoopInpsCov spec sf outBoxes inps rqA) : LoopInpsCov spec sf outBoxes inps rqB := fun sinp hsinp inBuf hfb hint =>
  let ⟨hl, hb, bx, hbx, hs⟩ := hC sinp hsinp inBuf hfb hint; let ⟨bx', hbx', hs'⟩ := hM inBuf ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).1 bx hbx
  ⟨hl, hb, bx', hbx', fun fnEnv env => boxEvalSub_trans (hs fnEnv env) (hs' fnEnv env)⟩

private structure LoopFoldInv (c : LoopAn) (curBounds0 : List (Var × BoxExpr)) (done : List FuncId) (st : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop where
  dom : ∀ b ∈ c.spec.buffers, ∃ box, getBoxAssoc st.1 b.sym = some box
  cb : BufMapInv c.spec (LoopCbProps c) st.1
  rq : BufMapInv c.spec (LoopReqSafe c) st.2
  pres : ∀ v, (v ∈ c.spec.outputs ∨ (∃ d, (v, d) ∈ c.sched.loopCrops c.r) ∨
      ∀ fid ∈ done, ∀ sf, c.sanFuncs.find? (fun x => x.orig.id == fid) = some sf → ∀ o ∈ sf.orig.outputs, o.buffer ≠ v) → getBoxAssoc st.1 v = getBoxAssoc curBounds0 v
  cov : ∀ fid ∈ done, ∀ sf, c.sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
    ∀ outBoxes, sf.orig.outputs.mapM (fun o => getBoxAssoc st.1 o.buffer) = some outBoxes → LoopInpsCov c.spec sf outBoxes sf.inputs st.2 ∧ LoopPadCov c.spec sf outBoxes st.2
  eq : ∀ fid ∈ done, ∀ sf, c.sanFuncs.find? (fun x => x.orig.id == fid) = some sf →
    ∀ o ∈ sf.orig.outputs, o.buffer ∉ c.spec.outputs → (∀ d, (o.buffer, d) ∉ c.sched.loopCrops c.r) →
      ∀ b parBox, c.spec.findBuffer? o.buffer = some b → getBoxAssoc c.parentBounds o.buffer = some parBox → getBoxAssoc st.1 o.buffer = some (optReqBox st.2 o.buffer parBox b.dims.length)
  uncon : ∀ v, (∀ g ∈ c.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ v) → getBoxAssoc st.2 v = none

private theorem loopPropagateFunc_props_step (c : LoopAn) {curBounds0 cb0 rq0 cb2 rq2 : List (Var × BoxExpr)}
    {done rem : List FuncId} {fid : FuncId} (hSplit : c.sched.loopFuncs c.r = done ++ fid :: rem)
    (hInv : LoopFoldInv c curBounds0 done (cb0, rq0))
    (hStep : loopPropagateFunc c.spec c.sanFuncs c.r (c.sched.loopCrops c.r) c.parentBounds (cb0, rq0) fid = .ok (cb2, rq2)) :
    LoopFoldInv c curBounds0 (done ++ [fid]) (cb2, rq2) := by
  have hLFEq := c.hv.loopFuncs_eq c.r c.hrLt; have hLFNodup : (c.sched.loopFuncs c.r).Nodup := hLFEq ▸ c.hv.order_nodup.filter _
  have hFidNotInDone : fid ∉ done := fun hm => by have hnd := hLFNodup; rw [hSplit, List.nodup_append] at hnd; exact hnd.2.2 fid hm fid List.mem_cons_self rfl
  obtain ⟨sf, outBoxes, rq1, hFindSf, hOut, hOutBoxesOpt, hInFold, hPad⟩ := loopPropagateFunc_elim c hStep
  have ⟨hsfMem, hsfId⟩ := (findSanFunc?_eq_some_iff c.hsfr).mp hFindSf; have hfMem := c.hsfr.mem_spec sf hsfMem
  obtain ⟨hCb2Upd, hDom2Upd⟩ := cb2_upd (P := LoopCbProps c) c hOut fun o _ _ _ bExpr pb hfb hpb hlen hbnd => by
    have hbM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfb; obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := c.hPar bExpr hbM.1
    have hpbB : getBoxAssoc c.parentBounds bExpr.sym = some pb := hbM.2 ▸ hpb; rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
    have hPbSafeR := boxSafe_par_to_r c.hr1 hPbSafe
    refine ⟨hlen, ?_, fun hni => ⟨hbnd, fun parBox hPar fnEnv env => ?_⟩⟩
    · cases hrq : getBoxAssoc rq0 o.buffer with
      | none => simp only [optReqBox, hrq]; exact boxSafe_replicate_empty _
      | some rb => simp only [optReqBox, hrq]; exact boxIntersect_safe (hInv.rq bExpr hbM.1 rb (hbM.2 ▸ hrq)).2.2.1 hPbSafeR
    · rw [hpbB, Option.some.injEq] at hPar; subst hPar
      cases hrq : getBoxAssoc rq0 o.buffer with
      | none => simp only [optReqBox, hrq, ← hPbLen]; exact boxEvalCovers_emptyReplicate
      | some rb =>
        simp only [optReqBox, hrq]; obtain ⟨_, hRbLen, hRbSafe, hRbBnd⟩ := hInv.rq bExpr hbM.1 rb (hbM.2 ▸ hrq)
        intro eCur ePar hCur hParE c' hc'
        obtain ⟨_, vb, _, hvb, hIff⟩ := evalPureBox_boxIntersect_inv (hRbLen.trans hPbLen.symm) hRbBnd (hPbBnd hni) (boxSafe_true_of_okVar hRbSafe) (boxSafe_true_of_okVar hPbSafeR) hCur
        rw [hParE, Except.ok.injEq] at hvb; subst hvb; exact ((hIff c').mp hc').2
  have hCb2Safe := hCb2Upd hInv.cb
  have hCb2PresDoneOut : ∀ fid' ∈ done, ∀ sf', c.sanFuncs.find? (fun x => x.orig.id == fid') = some sf' →
      ∀ o' ∈ sf'.orig.outputs, getBoxAssoc cb2 o'.buffer = getBoxAssoc cb0 o'.buffer :=
    fun fid' hfid' sf' hfsf' o' ho' => hOut.1 o'.buffer fun o ho => Or.inr (Or.inr fun heq => by
      have ⟨hsf'Mem, hsf'Id⟩ := (findSanFunc?_eq_some_iff c.hsfr).mp hfsf'
      have hf'Eq : sf'.orig = sf.orig := Option.some.inj (((findProducer?_some_iff c.hv.all_out_bufs_nodup).mpr ⟨c.hsfr.mem_spec sf' hsf'Mem, o', ho', heq.symm⟩).symm.trans
        ((findProducer?_some_iff c.hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩))
      exact hFidNotInDone (by rw [← hsfId, ← hf'Eq, hsf'Id]; exact hfid'))
  have hOutBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope c.spec c.sched c.san c.r) ob := fun ob hob => by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hob
    obtain ⟨b, hb, _, _, hget⟩ := outBoxes_buf_get c.hv hfMem hOutBoxesOpt (List.getElem?_eq_getElem ((mapM_option_getElem hOutBoxesOpt).1 ▸ hk)) (by rw [List.getElem?_eq_getElem hk, hgk])
    exact (hCb2Safe b hb ob hget).2.1
  let PIn (doneI : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop := BufMapInv c.spec (LoopReqSafe c) rq ∧
    (∀ v, (∀ sinp ∈ doneI, sinp.orig.buffer ≠ v) → getBoxAssoc rq v = getBoxAssoc rq0 v) ∧ LoopReqMono c.spec rq0 rq ∧ LoopInpsCov c.spec sf outBoxes doneI rq
  have ⟨hRq1Safe, hRq1Pres, hRq1Mono, hRq1Done⟩ : PIn sf.inputs rq1 := by
    refine hInFold PIn ⟨hInv.rq, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩, fun _ h => by simp at h⟩ ?_
    rintro doneI sinp remI rqA rqB hSplitI ⟨hSafeA, hPresA, hMonoA, hDoneIA⟩ ⟨inBuf, hfb, hCase⟩
    have hInM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfb
    rcases hCase with ⟨hint, hLen, hBnd, rfl⟩ | ⟨hNotInt, rfl⟩
    · have hRawSafe := computeInputBounds_safe_at_scope c.hv c.hsfr c.hrLt hsfMem (sinp := sinp) (by rw [hSplitI]; simp) hOutBoxesSafe
      obtain ⟨hSafeB, hMonoS, hNew⟩ := loopUnion_props c hInM.1 hSafeA ⟨hint, hLen, hRawSafe, hBnd⟩
      refine ⟨hSafeB, fun v hv' => by rw [getBoxAssoc_union_ne _ _ (hInM.2 ▸ Ne.symm (hv' sinp (by simp)))]; exact hPresA v fun x hx => hv' x (by simp [hx]),
        loopReqMono_trans hMonoA hMonoS, fun x hx inB hinB hintX => (List.mem_append.mp hx).elim (loopInpsCov_mono c.hv hMonoS hDoneIA x · inB hinB hintX)
          (fun hx1 => by simp only [List.mem_singleton] at hx1; subst hx1; rw [hfb, Option.some.injEq] at hinB; subst hinB; exact ⟨hLen, hBnd, hNew⟩)⟩
    · exact ⟨hSafeA, fun v hv' => hPresA v fun x hx => hv' x (by simp [hx]), hMonoA, fun x hx inB hinB hintX =>
        (List.mem_append.mp hx).elim (hDoneIA x · inB hinB hintX) (fun hx1 => by simp only [List.mem_singleton] at hx1; subst hx1; rw [hfb, Option.some.injEq] at hinB; subst hinB; exact absurd hintX hNotInt)⟩
  have ⟨hRq2Safe, hPadPres, hPadMono, hPadNew⟩ : BufMapInv c.spec (LoopReqSafe c) rq2 ∧
      (∀ v, (∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v) → getBoxAssoc rq2 v = getBoxAssoc rq1 v) ∧ LoopReqMono c.spec rq1 rq2 ∧ LoopPadCov c.spec sf outBoxes rq2 := by
    rcases hPad with ⟨rfl, hNotPad⟩ | ⟨copyOp, s0, padInp, o, ob, padBuf, hk, hsi, ho, hob, hfbP, hintP, hPLen, hPBnd, rfl⟩
    · exact ⟨hRq1Safe, fun _ _ => rfl, fun _ _ pb hp => ⟨pb, hp, fun fnEnv env => boxEvalSub_refl fnEnv env pb⟩, fun c' o ob pI pB h1 h2 h3 h4 h5 hint => absurd hint (hNotPad c' o ob pI pB h1 h2 h3 h4 h5)⟩
    · have hPM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfbP
      obtain ⟨hSafe2, hMono2, hNew2⟩ := loopUnion_props c hPM.1 hRq1Safe ⟨hintP, hPLen, boxSafe_take (hOutBoxesSafe ob (by rw [hob]; exact List.mem_cons_self)) _, hPBnd⟩
      refine ⟨hSafe2, fun v hv' => getBoxAssoc_union_ne _ _ (hPM.2 ▸ Ne.symm (hv' padInp (by simp [hsi]))), hMono2, fun _ _ ob' padInp' padBuf' _ _ hob' hgetP hfbP' _ => ?_⟩
      simp only [hob, hsi, List.cons.injEq, and_true, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hob' hgetP
      subst hob'; subst hgetP; rw [hfbP, Option.some.injEq] at hfbP'; subst hfbP'; exact hNew2
  have hRqMono := loopReqMono_trans hRq1Mono hPadMono
  have hInputNotDone : ∀ sinp ∈ sf.inputs, ∀ fid' ∈ done ++ [fid], ∀ sf', c.sanFuncs.find? (fun x => x.orig.id == fid') = some sf' → ∀ o' ∈ sf'.orig.outputs, o'.buffer ≠ sinp.orig.buffer :=
    fun sinp hsinp fid' hfid' sf' hfsf' o' ho' heq => by
      have ⟨hsf'Mem, hsf'Id⟩ := (findSanFunc?_eq_some_iff c.hsfr).mp hfsf'
      obtain ⟨i2, i1, hi2, hi1, hlt⟩ := c.hv.order_dep sf'.orig (c.hsfr.mem_spec sf' hsf'Mem) sf.orig hfMem
        ⟨sinp.orig, (sanFunc_input_safe c.hsfr hsfMem hsinp).1, (findProducer?_some_iff c.hv.all_out_bufs_nodup).mpr ⟨c.hsfr.mem_spec sf' hsf'Mem, o', ho', heq⟩⟩
      have hFilt : ∀ x ∈ done ++ [fid], c.spec.loops.isAncestor c.r (c.sched.computeAt x) = true := fun x hx => by
        have hmx : x ∈ c.sched.loopFuncs c.r := by rw [hSplit, show done ++ fid :: rem = (done ++ [fid]) ++ rem by simp]; exact List.mem_append_left _ hx
        rw [hLFEq, List.mem_filter] at hmx; exact hmx.2
      obtain ⟨j2, j1, hj2, hj1, hjlt⟩ := idxOf?_filter_lt (p := fun x => c.spec.loops.isAncestor c.r (c.sched.computeAt x)) c.hv.order_nodup (hsfId ▸ hi2) (hsf'Id ▸ hi1) hlt (hFilt fid (by simp)) (hFilt fid' hfid')
      rw [← hLFEq] at hj2 hj1; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hfid'
      have hj2Eq : j2 = done.length := Option.some.inj (hj2.symm.trans (idxOf?_eq_some_of_nodup hLFNodup (by rw [hSplit]; simp)))
      have hj1Eq : j1 = k := Option.some.inj (hj1.symm.trans (idxOf?_eq_some_of_nodup hLFNodup
        (by rw [hSplit, show done ++ fid :: rem = (done ++ [fid]) ++ rem by simp, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk])))
      simp only [List.length_append, List.length_singleton] at hk; omega
  exact
    { dom := hDom2Upd hInv.dom, cb := hCb2Safe, rq := hRq2Safe
      pres := fun v hv' => (hOut.1 v fun o ho => by
          rcases hv' with h1 | h2 | h3
          · by_cases h : o.buffer = v <;> [exact Or.inl (h ▸ h1); exact Or.inr (Or.inr h)]
          · by_cases h : o.buffer = v <;> [exact Or.inr (Or.inl (h ▸ h2)); exact Or.inr (Or.inr h)]
          · exact Or.inr (Or.inr (h3 fid (by simp) sf hFindSf o ho))).trans
        (hInv.pres v (hv'.imp id (Or.imp id fun h3 fid' hfid' => h3 fid' (by simp [hfid']))))
      cov := fun fid' hfid' sf' hfsf' obs hobs => (List.mem_append.mp hfid').elim
        (fun hInD => by
          rw [mapM_option_congr (hCb2PresDoneOut fid' hInD sf' hfsf')] at hobs; obtain ⟨hI, hP⟩ := hInv.cov fid' hInD sf' hfsf' obs hobs
          exact ⟨loopInpsCov_mono c.hv hRqMono hI, fun c' o ob pI pB hk ho hob hgp hfp hint =>
            let ⟨bx, hbx, hs⟩ := hP c' o ob pI pB hk ho hob hgp hfp hint; let ⟨bx', hbx', hs'⟩ := hRqMono pB ((findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfp).1 bx hbx
            ⟨bx', hbx', fun fnEnv env => boxEvalSub_trans (hs fnEnv env) (hs' fnEnv env)⟩⟩)
        (fun hEqF => by simp only [List.mem_singleton] at hEqF; subst hEqF; rw [hFindSf, Option.some.injEq] at hfsf'; subst hfsf'
                        rw [hOutBoxesOpt, Option.some.injEq] at hobs; subst hobs; exact ⟨loopInpsCov_mono c.hv hPadMono hRq1Done, hPadNew⟩)
      eq := fun fid' hfid' sf' hfsf' o' ho' hno hnt b' parBox hfb' hpar => by
        have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ o'.buffer := fun sinp hsinp heq => hInputNotDone sinp hsinp fid' hfid' sf' hfsf' o' ho' heq.symm
        simp only [optReqBox, hPadPres o'.buffer hNoIn, hRq1Pres o'.buffer hNoIn]
        rcases List.mem_append.mp hfid' with hInDone | hEqFid
        · rw [hCb2PresDoneOut fid' hInDone sf' hfsf' o' ho']; exact hInv.eq fid' hInDone sf' hfsf' o' ho' hno hnt b' parBox hfb' hpar
        · simp only [List.mem_singleton] at hEqFid; subst hEqFid; rw [hFindSf, Option.some.injEq] at hfsf'; subst hfsf'
          obtain ⟨bExpr, pb, hfbE, hpbE, _, _, hgetCb⟩ := hOut.2 o' ho' hno hnt; rw [hfb', Option.some.injEq] at hfbE; subst hfbE; rw [hpar, Option.some.injEq] at hpbE; subst hpbE; exact hgetCb
      uncon := fun v hvU => by
        have hNoIn : ∀ sinp ∈ sf.inputs, sinp.orig.buffer ≠ v := fun sinp hsinp => hvU sf.orig hfMem sinp.orig (sanFunc_input_safe c.hsfr hsfMem hsinp).1
        rw [hPadPres v hNoIn, hRq1Pres v hNoIn]; exact hInv.uncon v hvU }

private abbrev LoopMonoCb (c : LoopAn) (fnEnv : PureExprEnv) (curEnv : Env) (reqBox : Var → Box) (b : BufferExpr) (box : BoxExpr) : Prop :=
  b.constant.isNone = true → BoxSafe (OkVarAtScope c.spec c.sched c.san c.r) box ∧ (b.sym ∉ c.spec.inputs → isBoundedBox box = true) ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym)
private abbrev LoopMonoRq (c : LoopAn) (fnEnv : PureExprEnv) (curEnv : Env) (reqBox : Var → Box) (b : BufferExpr) (box : BoxExpr) : Prop :=
  BoxSafe (OkVarAtScope c.spec c.sched c.san c.r) box ∧ BoxDimSub fnEnv curEnv box (reqBox b.sym)

private theorem loopPropagateFunc_mono_step (c : LoopAn) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hEv : SanFuncsEvalEq fnEnv c.san rootEnv sanEnv c.sanFuncs) (hExt : c.san.externalSyms = c.spec.inputs ++ c.spec.outputs)
    (hInit : c.san.initVarId = c.sched.nextVarId) (hSound : c.san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope c.spec c.sched c.san 0 v → curEnv v = sanEnv v) (hReq : ReqBoxValid fnEnv c.spec rootEnv reqBox)
    (hParSub : ∀ b ∈ c.spec.buffers, b.constant.isNone = true → ∀ box, getBoxAssoc c.parentBounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym))
    {cb0 rq0 cb2 rq2 : List (Var × BoxExpr)} {fid : FuncId}
    (hCb0 : BufMapInv c.spec (LoopMonoCb c fnEnv curEnv reqBox) cb0) (hRq0 : BufMapInv c.spec (LoopMonoRq c fnEnv curEnv reqBox) rq0)
    (hStep : loopPropagateFunc c.spec c.sanFuncs c.r (c.sched.loopCrops c.r) c.parentBounds (cb0, rq0) fid = .ok (cb2, rq2)) :
    BufMapInv c.spec (LoopMonoCb c fnEnv curEnv reqBox) cb2 ∧ BufMapInv c.spec (LoopMonoRq c fnEnv curEnv reqBox) rq2 := by
  have hUn : ∀ {rq : List (Var × BoxExpr)} {b : BufferExpr} {box : BoxExpr}, BufMapInv c.spec (LoopMonoRq c fnEnv curEnv reqBox) rq → b ∈ c.spec.buffers →
      LoopMonoRq c fnEnv curEnv reqBox b box → BufMapInv c.spec (LoopMonoRq c fnEnv curEnv reqBox) (unionBoxAssoc rq b.sym box) :=
    fun hRq hb hAdd => bufMapInv_union c.hv hRq hb hAdd fun _ ⟨hPS, hPD⟩ => ⟨boxUnion_safe hPS hAdd.1, boxDimSub_boxUnion (boxSafe_true_of_okVar hPS) (boxSafe_true_of_okVar hAdd.1) hPD hAdd.2⟩
  obtain ⟨sf, outBoxes, rq1, hFindSf, hOut, hOutBoxesOpt, hInFold, hPad⟩ := loopPropagateFunc_elim c hStep
  have hsfMem := List.mem_of_find?_eq_some hFindSf; have hfMem := c.hsfr.mem_spec sf hsfMem
  have hCb2 := (cb2_upd (P := LoopMonoCb c fnEnv curEnv reqBox) c hOut fun o _ _ _ bExpr pb hfb hpb _ hbnd hnc => by
    have hbM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfb; obtain ⟨pb', hpb', _, hPbSafe, _⟩ := c.hPar bExpr hbM.1
    have hpbB : getBoxAssoc c.parentBounds bExpr.sym = some pb := hbM.2 ▸ hpb; rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
    have hPbSafeR := boxSafe_par_to_r c.hr1 hPbSafe; have hPbSub := hParSub bExpr hbM.1 hnc pb hpbB
    cases hrq : getBoxAssoc rq0 o.buffer with
    | none => simp only [optReqBox, hrq]; exact ⟨boxSafe_replicate_empty _, fun _ => isBoundedBox_emptyReplicate _, hReq.ranks bExpr hbM.1 ▸ boxDimSub_emptyReplicate ..⟩
    | some rb => simp only [optReqBox, hrq] at hbnd ⊢; obtain ⟨hRbSafe, hRbSub⟩ := hRq0 bExpr hbM.1 rb (hbM.2 ▸ hrq)
                 exact ⟨boxIntersect_safe hRbSafe hPbSafeR, fun _ => hbnd, boxDimSub_boxIntersect (boxSafe_true_of_okVar hPbSafeR) hRbSub hPbSub⟩).1 hCb0
  have hLenOB := (mapM_option_getElem hOutBoxesOpt).1
  have hOBFull : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr), sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
      BoxSafe (OkVarAtScope c.spec c.sched c.san c.r) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv curEnv ob (reqBox o.buffer) := fun j o ob hgo hgob =>
    let ⟨b, hb, hbs, ⟨hni, hnc⟩, hget⟩ := outBoxes_buf_get c.hv hfMem hOutBoxesOpt hgo hgob; let ⟨hS, hB, hD⟩ := hCb2 b hb ob hget hnc; ⟨hS, hB hni, hbs ▸ hD⟩
  have hRq1 : BufMapInv c.spec (LoopMonoRq c fnEnv curEnv reqBox) rq1 :=
    hInFold (fun _ rq => BufMapInv c.spec (LoopMonoRq c fnEnv curEnv reqBox) rq) hRq0 fun _ sinp _ rqA rqB hSp hA ⟨inBuf, hfb, hCase⟩ =>
      hCase.elim (fun ⟨_, hLen, _, hEq⟩ => hEq ▸ by
        have hsinpMem : sinp ∈ sf.inputs := by rw [hSp]; simp
        have hInM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfb
        have hRawSafe := computeInputBounds_safe_at_scope c.hv c.hsfr c.hrLt hsfMem hsinpMem fun ob hob =>
          let ⟨j, hj, hgj⟩ := List.getElem_of_mem hob; (hOBFull j sf.orig.outputs[j] ob (List.getElem?_eq_getElem (hLenOB ▸ hj)) (by rw [List.getElem?_eq_getElem hj, hgj])).1
        have hRawDimSub := computeInputBounds_dimSub_reqBox c.hv c.hsfr hEv hExt hInit hSound hAgree0 hReq hsfMem hLenOB
          (fun j o ob h1 h2 => let ⟨hS, hB, hD⟩ := hOBFull j o ob h1 h2; ⟨boxSafe_true_of_okVar hS, hB, hD⟩) hsinpMem
        exact hUn hA hInM.1 ⟨hRawSafe, ⟨by rw [hLen, hReq.ranks inBuf hInM.1], hInM.2 ▸ hRawDimSub⟩⟩) (fun ⟨_, hEq⟩ => hEq ▸ hA)
  refine ⟨hCb2, hPad.elim (fun ⟨hEq, _⟩ => hEq ▸ hRq1) fun ⟨copyOp, s0, padInp, o, ob, padBuf, hk, hsi, ho, hob, hfbP, _, hPLen, _, hEq⟩ => hEq ▸ ?_⟩
  have hPM := (findBuffer?_eq_some_iff c.hv.buf_syms_nodup).mp hfbP
  obtain ⟨hObSafe, _, hObSub⟩ := hOBFull 0 o ob (by rw [ho]; rfl) (by rw [hob]; rfl)
  have hlt1 : 1 < sf.orig.inputs.length := by rw [← c.hsfr.inputs_len sf hsfMem, hsi]; simp
  have hOrigPadGet : sf.orig.inputs[1]? = some padInp.orig := (c.hsfr.inputs_safe sf hsfMem 1 padInp sf.orig.inputs[1] (by rw [hsi]; rfl) (List.getElem?_eq_getElem hlt1)).1 ▸ List.getElem?_eq_getElem hlt1
  exact hUn hRq1 hPM.1 ⟨boxSafe_take hObSafe _, ⟨by rw [hPLen, hReq.ranks padBuf hPM.1], fun d siv civ hsiv hciv => by
    rw [List.getElem?_take_of_lt (by have := (List.getElem?_eq_some_iff.mp hsiv).1; omega)] at hsiv
    have hdLt : d < (reqBox o.buffer).length := hObSub.1 ▸ (List.getElem?_eq_some_iff.mp hsiv).1
    obtain ⟨oi, hoiEval, hoiSub⟩ := hObSub.2 d siv (reqBox o.buffer)[d] hsiv (List.getElem?_eq_getElem hdLt)
    exact ⟨oi, hoiEval, optIntervalSubset_trans hoiSub (hReq.padded_cov sf.orig hfMem copyOp hk o (by rw [ho]; simp)
      padInp.orig hOrigPadGet d (reqBox o.buffer)[d] civ (List.getElem?_eq_getElem hdLt) (hPM.2 ▸ hciv))⟩⟩⟩

end SingleLoopHelpers

/-- Certification of `analyzeOneLoop` (safety, boundedness, `loopBounds_covers_crops`,
    `scopeBounds_complete`, and `scopeBounds_rel_parent`). -/
theorem analyzeOneLoop_props {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {r : LoopRef} {step mw : Expr} {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hStepSafe : ExprSafe (OkVarAtScope spec sched san 0) step)
    (hParComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    sa.ref = r ∧ sa.loopVar = sched.loopVar r ∧ sa.step = step ∧ sa.maxWorkers = mw ∧
    IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) sa.loopBounds ∧
    isBoundedInterval sa.loopBounds = true ∧
    -- `loopBounds_covers_crops` at `r`
    (∀ buf dim, (buf, dim) ∈ sched.loopCrops r →
      ∀ parBox piv, getBoxAssoc parentBounds buf = some parBox → parBox[dim]? = some piv →
        ∀ fnEnv env lbLo lbHi,
          evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
          ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
            OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
    -- `scopeBounds_complete` at `r`
    (∀ b ∈ spec.buffers, ∃ box, getBoxAssoc sa.bounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san r) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true)) ∧
    -- `scopeBounds_rel_parent` at `r`
    (∀ b ∈ spec.buffers, ∀ parBox curBox,
      getBoxAssoc parentBounds b.sym = some parBox →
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
        curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr)) := by
  let ctx : LoopAn := ⟨spec, sched, san, sanFuncs, r, parentBounds, hv, hsfr, hr1, hrLt, hParComplete⟩
  obtain ⟨hRef, hLv, hSt, hMw, hLBElim, curBounds0, reqFin, ⟨hCB0Pres, hCB0Done⟩, hFoldLF⟩ := analyzeOneLoop_elim hv hr1 hrLt hRun
  have hLFEq := hv.loopFuncs_eq r hrLt; have hTileSafe := tileIv_safe hv hwf hInit hr1 hrLt hStepSafe
  have hPivSafePar : ∀ buf dim pb piv, (buf, dim) ∈ sched.loopCrops r → getBoxAssoc parentBounds buf = some pb → pb[dim]? = some piv →
      IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) piv := fun buf dim pb piv hm hpb hpiv => by
    obtain ⟨b, hb, hbs, _, _⟩ := crop_buf_props hv hr1 hrLt hm; obtain ⟨pb', hpb', _, hPbSafe, _⟩ := hParComplete b hb
    rw [← hbs] at hpb; rw [hpb, Option.some.injEq] at hpb'; subst hpb'; exact hPbSafe piv (List.mem_of_getElem? hpiv)
  have ⟨hLBSafe, hLBBnd, hLBCov⟩ := hLBElim (fun done acc => IntervalSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) acc ∧ isBoundedInterval acc = true ∧
      ∀ buf dim, (buf, dim) ∈ done → ∀ parBox piv, getBoxAssoc parentBounds buf = some parBox → parBox[dim]? = some piv →
        ∀ fnEnv env lbLo lbHi, evalPureInterval fnEnv env acc = .ok (some lbLo, some lbHi) →
          ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧ OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))
    (fun buf dim _ pb piv hSp hpb hpiv hBnd => ⟨hPivSafePar buf dim pb piv (by simp [hSp]) hpb hpiv, hBnd, fun _ _ hm _ _ hpb2 hpiv2 _ _ lbLo lbHi hEv => by
      simp only [List.mem_singleton, Prod.mk.injEq] at hm; rcases hm with ⟨rfl, rfl⟩
      rw [hpb, Option.some.injEq] at hpb2; subst hpb2; rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2; exact ⟨lbLo, lbHi, hEv, optIntervalSubset_refl _⟩⟩)
    (fun _ buf dim _ acc pb piv hSp _ ⟨hAccS, hAccB, hAccC⟩ hpb hpiv hBnd => by
      have hPivS := hPivSafePar buf dim pb piv (by simp [hSp]) hpb hpiv
      refine ⟨intervalSafe_emptyAwareIntervalUnion hAccS hPivS, isBoundedInterval_emptyAwareIntervalUnion hAccB hBnd, fun buf' dim' hm parBox' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv => ?_⟩
      obtain ⟨loA, hiA, loB, hiB, hEvA, hEvB, hEqU⟩ := evalPureInterval_emptyAwareIntervalUnion_inv hAccB hBnd (intervalSafe_mono (fun _ _ => trivial) hAccS) (intervalSafe_mono (fun _ _ => trivial) hPivS) hEv
      obtain ⟨hSubA, hSubB⟩ := hEqU ▸ (optIntervalEmptyAwareUnion_sub (loA := loA) (hiA := hiA) (loB := loB) (hiB := hiB))
      rcases List.mem_append.mp hm with hInD | hEqP
      · obtain ⟨pLo, pHi, hEvP, hSubP⟩ := hAccC buf' dim' hInD parBox' piv' hpb2 hpiv2 fnEnv env loA hiA hEvA; exact ⟨pLo, pHi, hEvP, optIntervalSubset_trans hSubP hSubA⟩
      · simp only [List.mem_singleton, Prod.mk.injEq] at hEqP; rcases hEqP with ⟨rfl, rfl⟩
        rw [hpb, Option.some.injEq] at hpb2; subst hpb2; rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2; exact ⟨loB, hiB, hEvB, hSubB⟩)
  have hCB0All : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc curBounds0 b.sym = some box ∧ LoopCbProps ctx b box := fun b hb => by
    obtain ⟨parBox, hPar, hParLen, hParSafe, hParBnd⟩ := hParComplete b hb
    by_cases hT : ∃ dim, (b.sym, dim) ∈ sched.loopCrops r
    · rcases hT with ⟨dim, hdim⟩; obtain ⟨pB', piv, hPB', hpiv, hCB'⟩ := hCB0Done b.sym dim hdim; rw [hPar, Option.some.injEq] at hPB'; subst hPB'
      refine ⟨_, hCB', by simp [hParLen], boxSafe_set (boxSafe_par_to_r hr1 hParSafe) (intervalSafe_intersect (boxSafe_par_to_r hr1 hParSafe piv (List.mem_of_getElem? hpiv)) hTileSafe), fun hni => ?_⟩
      have hPivBnd := List.all_eq_true.mp (hParBnd hni) piv (List.mem_of_getElem? hpiv)
      refine ⟨isBoundedBox_set (hParBnd hni) (isBoundedInterval_intersect hPivBnd rfl), fun parBox' hPar' fnEnv env => ?_⟩
      rw [hPar, Option.some.injEq] at hPar'; subst hPar'
      exact boxEvalCovers_set_intersect hpiv hPivBnd rfl (intervalSafe_mono (fun _ _ => trivial) (hParSafe piv (List.mem_of_getElem? hpiv))) (intervalSafe_mono (fun _ _ => trivial) hTileSafe)
    · push Not at hT; refine ⟨parBox, (hCB0Pres b.sym hT).trans hPar, hParLen, boxSafe_par_to_r hr1 hParSafe, fun hni => ⟨hParBnd hni, fun parBox' hPar' fnEnv env => ?_⟩⟩
      rw [hPar, Option.some.injEq] at hPar'; subst hPar'; exact boxEvalCovers_refl fnEnv env parBox
  have hF := foldlM_except_inv (f := loopPropagateFunc spec sanFuncs r (sched.loopCrops r) parentBounds)
    (P := LoopFoldInv ctx curBounds0) (sched.loopFuncs r) (curBounds0, []) (sa.bounds, reqFin)
    ⟨fun b hb => let ⟨bx, hbx, _⟩ := hCB0All b hb; ⟨bx, hbx⟩, fun b hb bx hg => let ⟨_, hbx', hp⟩ := hCB0All b hb; Option.some.inj (hg.symm.trans hbx') ▸ hp,
     by simp [BufMapInv, getBoxAssoc], fun _ _ => rfl, by simp, by simp, fun _ _ => rfl⟩
    (fun _ _ _ ⟨_, _⟩ ⟨_, _⟩ hSp hI hSt => loopPropagateFunc_props_step ctx hSp hI hSt) hFoldLF
  refine ⟨hRef, hLv, hSt, hMw, hLBSafe, hLBBnd, hLBCov, fun b hb => let ⟨bx, hbx⟩ := hF.dom b hb; let ⟨hl, hs, hbn⟩ := hF.cb b hb bx hbx; ⟨bx, hbx, hl, hs, fun hni => (hbn hni).1⟩, ?_⟩
  intro b hb parBox curBox hPar hCur
  have hNoProdPres : (∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (sched.computeAt f.id)) → getBoxAssoc sa.bounds b.sym = getBoxAssoc curBounds0 b.sym := fun hNoProd =>
    hF.pres b.sym (Or.inr (Or.inr fun fid hfid sf hfsf o ho heq => by
      have ⟨hsfMem, hsfId⟩ := (findSanFunc?_eq_some_iff hsfr).mp hfsf; have hfMem := hsfr.mem_spec sf hsfMem; rw [hLFEq, List.mem_filter] at hfid
      exact hNoProd sf.orig ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩) ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hfid.2))))
  have hProdOut : ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (sched.computeAt f.id) →
      b.sym ∉ spec.outputs → (∀ d, (b.sym, d) ∉ sched.loopCrops r) → curBox = optReqBox reqFin b.sym parBox b.dims.length := fun f hProd hFAnc hno hNT => by
    obtain ⟨hfMem, oF, hoF, hoFEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd; obtain ⟨sf, hsfFind, hsfOrig⟩ := hsfr.complete f hfMem
    have hfInLF : f.id ∈ sched.loopFuncs r := hLFEq ▸ List.mem_filter.mpr ⟨hv.order_mem f hfMem, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid f hfMem).2.1).mpr hFAnc⟩
    have hEq := hF.eq f.id hfInLF sf hsfFind oF (hsfOrig ▸ hoF) (hoFEq ▸ hno) (fun d => hoFEq ▸ hNT d) b parBox (hoFEq ▸ (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩) (hoFEq ▸ hPar)
    rw [hoFEq, hCur, Option.some.injEq] at hEq; exact hEq
  refine ⟨fun hni => (hF.cb b hb curBox hCur).2.2 hni |>.2 parBox hPar, fun dim hdim => ?_, fun hNT hCond => ?_,
    fun hni hno hnc hNT f hProd hFAnc sg hsg hsgLF outBoxes hOutBoxes => ?_, fun hno hNT hUncon => ?_⟩
  · obtain ⟨pB', piv, hPB', hpiv, hCB'⟩ := hCB0Done b.sym dim hdim; rw [hPar, Option.some.injEq] at hPB'; subst hPB'
    rw [hF.pres b.sym (Or.inr (Or.inl ⟨dim, hdim⟩)), hCB', Option.some.injEq] at hCur; exact ⟨piv, hpiv, hLv ▸ hSt ▸ hCur.symm⟩
  · rw [hCond.elim (fun hOut => hF.pres b.sym (Or.inl hOut)) hNoProdPres, hCB0Pres b.sym hNT, hPar, Option.some.injEq] at hCur; exact hCur.symm
  · obtain ⟨hInC, hPadC⟩ := hF.cov sg.orig.id hsgLF sg ((findSanFunc?_eq_some_iff hsfr).mpr ⟨hsg, rfl⟩) outBoxes hOutBoxes
    obtain ⟨parBox', hPar', hParLen, hParSafe, hParBnd⟩ := hParComplete b hb; rw [hPar, Option.some.injEq] at hPar'; subst hPar'
    have hfbB : spec.findBuffer? b.sym = some b := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
    have hViaRq : ∀ rqBox box, getBoxAssoc reqFin b.sym = some rqBox → (∀ fnEnv env, BoxEvalSub fnEnv env box rqBox) →
        ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur → ∃ eB ePar, evalPureBox fnEnv env box = .ok eB ∧ evalPureBox fnEnv env parBox = .ok ePar ∧
          ∀ c, MathBuf.CoordInOptBox eB c → MathBuf.CoordInOptBox ePar c → MathBuf.CoordInOptBox eCur c := fun rqBox box hrq hSub fnEnv env eCur hEvCur => by
      have hCurEq := hProdOut f hProd hFAnc hno hNT; simp only [optReqBox, hrq] at hCurEq; subst hCurEq
      obtain ⟨_, hRqLen, hRqSafe, hRqBnd⟩ := hF.rq b hb rqBox hrq
      obtain ⟨eRq, ePar, hEvRq, hEvPar, hIff⟩ := evalPureBox_boxIntersect_inv (hRqLen.trans hParLen.symm) hRqBnd (hParBnd hni) (boxSafe_true_of_okVar hRqSafe) (boxSafe_true_of_okVar (boxSafe_par_to_r hr1 hParSafe)) hEvCur
      obtain ⟨eB, hEvB, hBSub⟩ := hSub fnEnv env eRq hEvRq; exact ⟨eB, ePar, hEvB, hEvPar, fun c hcB hcPar => (hIff c).mpr ⟨hBSub c hcB, hcPar⟩⟩
    exact ⟨fun sinp hsinp hEqSym => let ⟨hl, hbnd, rqBox, hrq, hSub⟩ := hInC sinp hsinp b (hEqSym ▸ hfbB) ⟨hni, hnc⟩; ⟨hl, hbnd, hViaRq rqBox _ hrq hSub⟩,
      fun copyOp o ob padInp hk ho hob hgetP hEqSym => let ⟨rqPad, hrq, hSub⟩ := hPadC copyOp o ob padInp b hk ho hob hgetP (hEqSym ▸ hfbB) ⟨hni, hnc⟩; hViaRq rqPad _ hrq hSub⟩
  · by_cases hP : ∃ f, spec.findProducer? b.sym = some f ∧ spec.loops.Ancestor r (sched.computeAt f.id)
    · rcases hP with ⟨f, hProd, hFAnc⟩; have hEq := hProdOut f hProd hFAnc hno hNT; simp only [optReqBox, hF.uncon b.sym hUncon] at hEq; exact Or.inr hEq
    · push Not at hP; rw [hNoProdPres hP, hCB0Pres b.sym hNT, hPar, Option.some.injEq] at hCur; exact Or.inl hCur.symm

/-- Part 1 of single-loop monotonicity: `sa.loopBounds` evaluates cleanly to a bounded integer
    interval in any parent environment where parent non-constant bounds satisfy `BoxDimSub`. -/
theorem analyzeOneLoop_loopBounds_eval {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {r : LoopRef} {step mw : Expr} {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis}
    {fnEnv : PureExprEnv} {parEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched)
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hParComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hParSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc parentBounds b.sym = some box → BoxDimSub fnEnv parEnv box (reqBox b.sym))
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    ∃ lo hi, evalPureInterval fnEnv parEnv sa.loopBounds = .ok (some lo, some hi) := by
  obtain ⟨_, _, _, _, hLBElim, _⟩ := analyzeOneLoop_elim hv hr1 hrLt hRun
  have hPivEval : ∀ buf dim pb piv, (buf, dim) ∈ sched.loopCrops r → getBoxAssoc parentBounds buf = some pb → pb[dim]? = some piv →
      IntervalSafe (fun _ => True) piv ∧ ∃ lo hi, evalPureInterval fnEnv parEnv piv = .ok (some lo, some hi) := fun buf dim pb piv hm hpb hpiv => by
    obtain ⟨b, hb, hbs, ⟨hni, hnc⟩, hdLt⟩ := crop_buf_props hv hr1 hrLt hm
    obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hParComplete b hb; rw [← hbs] at hpb; rw [hpb, Option.some.injEq] at hpb'; subst hpb'
    have hSubPb := hParSub b hb hnc pb hpb; have hdLtReq : dim < (reqBox b.sym).length := hSubPb.1 ▸ hPbLen ▸ hdLt
    obtain ⟨pLo, pHi, hEvPiv, _⟩ := boxDimSub_bounded_eval (hPbBnd hni) hSubPb dim piv (reqBox b.sym)[dim] hpiv (List.getElem?_eq_getElem hdLtReq)
    exact ⟨intervalSafe_mono (fun _ _ => trivial) (hPbSafe piv (List.mem_of_getElem? hpiv)), pLo, pHi, hEvPiv⟩
  exact (hLBElim (fun _ acc => IntervalSafe (fun _ => True) acc ∧ ∃ lo hi, evalPureInterval fnEnv parEnv acc = .ok (some lo, some hi))
    (fun buf dim _ pb piv hSp hpb hpiv _ => hPivEval buf dim pb piv (by simp [hSp]) hpb hpiv)
    (fun _ buf dim _ acc pb piv hSp _ ⟨hAccS, _, _, hEvA⟩ hpb hpiv _ => by
      obtain ⟨hPivS, _, _, hEvPiv⟩ := hPivEval buf dim pb piv (by simp [hSp]) hpb hpiv
      have hEvU := evalPureInterval_emptyAwareIntervalUnion hAccS hPivS hEvA hEvPiv
      refine ⟨intervalSafe_emptyAwareIntervalUnion hAccS hPivS, ?_⟩; dsimp only [optIntervalEmptyAwareUnion] at hEvU; split_ifs at hEvU <;> exact ⟨_, _, hEvU⟩)).2

/-- Part 2 of single-loop monotonicity: inside loop `r`, every non-constant buffer's loop bounds
    satisfy `BoxDimSub fnEnv curEnv box (reqBox b.sym)`. -/
theorem analyzeOneLoop_bounds_mono {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} {sanFuncs : List SanitizedFunc}
    {r : LoopRef} {step mw : Expr} {parentBounds : List (Var × BoxExpr)} {sa : ScopeAnalysis}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    (hInit : san.initVarId = sched.nextVarId)
    (hsfr : SanFuncsReady spec sched san sanFuncs)
    (hEv : SanFuncsEvalEq fnEnv san rootEnv sanEnv sanFuncs)
    (hSound : san.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hStepSafe : ExprSafe (OkVarAtScope spec sched san 0) step)
    (hStepEval : ∃ sVal : Int, evalPureInt fnEnv sanEnv step = .ok sVal)
    (hLvBound : ∃ lvVal : Int, curEnv (sched.loopVar r) = some (.int lvVal))
    (hParComplete : ∀ b ∈ spec.buffers, ∃ box, getBoxAssoc parentBounds b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec sched san (spec.loops.parentOf r)) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true))
    (hParSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc parentBounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym))
    (hRun : analyzeOneLoop spec sched sanFuncs r step mw parentBounds = .ok sa) :
    ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc sa.bounds b.sym = some box → BoxDimSub fnEnv curEnv box (reqBox b.sym) := by
  let ctx : LoopAn := ⟨spec, sched, san, sanFuncs, r, parentBounds, hv, hsfr, hr1, hrLt, hParComplete⟩
  obtain ⟨_, _, _, _, _, curBounds0, reqFin, ⟨hCB0Pres, hCB0Done⟩, hFoldLF⟩ := analyzeOneLoop_elim hv hr1 hrLt hRun
  obtain ⟨lvVal, hLv⟩ := hLvBound; obtain ⟨sVal, hStepSan⟩ := hStepEval
  have hStepCur : evalPureInt fnEnv curEnv step = .ok sVal := evalPureInt_agreeOn fnEnv step (fun v hvm => hAgree0 v (hStepSafe.2.2 v hvm)) ▸ hStepSan
  have hTileSafe := tileIv_safe hv hwf hInit hr1 hrLt hStepSafe
  have hTileEval : evalPureInterval fnEnv curEnv (tileIv (sched.loopVar r) step) = .ok (some lvVal, some (lvVal + sVal - 1)) := by
    have hEvLv : evalPureInt fnEnv curEnv (.var (sched.loopVar r)) = .ok lvVal := by simp [evalPureInt, evalPureExpr, evalExpr, hLv, bind, Except.bind, Except.map]
    exact (evalPureInterval_iff ..).mpr ⟨hEvLv, evalPureInt_binOp (op := .sub) rfl (evalPureInt_binOp (op := .add) hStepSafe.1 hEvLv hStepCur) (evalPureInt_const ..)⟩
  have hCB0M : BufMapInv spec (LoopMonoCb ctx fnEnv curEnv reqBox) curBounds0 := fun b hb box hget hnc => by
    obtain ⟨parBox, hPar, _, hParSafe, hParBnd⟩ := hParComplete b hb; have hParSubB := hParSub b hb hnc parBox hPar
    by_cases hT : ∃ dim, (b.sym, dim) ∈ sched.loopCrops r
    · rcases hT with ⟨dim, hdim⟩; obtain ⟨pB', piv, hPB', hpiv, hCB'⟩ := hCB0Done b.sym dim hdim
      rw [hPar, Option.some.injEq] at hPB'; subst hPB'; rw [hCB', Option.some.injEq] at hget; subst hget
      have hParSafeR := boxSafe_par_to_r hr1 hParSafe
      refine ⟨boxSafe_set hParSafeR (intervalSafe_intersect (hParSafeR piv (List.mem_of_getElem? hpiv)) hTileSafe),
        fun hni => isBoundedBox_set (hParBnd hni) (isBoundedInterval_intersect (List.all_eq_true.mp (hParBnd hni) piv (List.mem_of_getElem? hpiv)) rfl),
        ⟨by simp [hParSubB.1], fun d siv civ hsiv hciv => ?_⟩⟩
      by_cases hdeq : d = dim
      · subst hdeq; simp only [List.getElem?_set_self (List.getElem?_eq_some_iff.mp hpiv).1, Option.some.injEq] at hsiv; subst hsiv
        obtain ⟨oiP, hEvP, hSubP⟩ := hParSubB.2 d piv civ hpiv hciv
        exact ⟨_, evalPureInterval_intersect (intervalSafe_mono (fun _ _ => trivial) hTileSafe) hEvP hTileEval, optIntervalSubset_trans (optIntervalIntersect_subset_left oiP _) hSubP⟩
      · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hsiv; exact hParSubB.2 d siv civ hsiv hciv
    · push Not at hT; rw [hCB0Pres b.sym hT, hPar, Option.some.injEq] at hget; subst hget; exact ⟨boxSafe_par_to_r hr1 hParSafe, hParBnd, hParSubB⟩
  obtain ⟨hFinCb, _⟩ := foldlM_except_inv (f := loopPropagateFunc spec sanFuncs r (sched.loopCrops r) parentBounds)
    (P := fun _ st => BufMapInv spec (LoopMonoCb ctx fnEnv curEnv reqBox) st.1 ∧ BufMapInv spec (LoopMonoRq ctx fnEnv curEnv reqBox) st.2)
    (sched.loopFuncs r) (curBounds0, []) (sa.bounds, reqFin) ⟨hCB0M, by simp [BufMapInv, getBoxAssoc]⟩
    (fun _ _ _ ⟨_, _⟩ ⟨_, _⟩ _ ⟨hCb, hRq⟩ hSt => loopPropagateFunc_mono_step ctx hEv hExt hInit hSound hAgree0 hReq hParSub hCb hRq hSt) hFoldLF
  exact fun b hb hnc box hget => (hFinCb b hb box hget hnc).2.2

end Slinky.Builder
