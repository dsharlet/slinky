/-
RootChecksOk, ancestor box lemmas, and root wrapper soundness/completeness.
-/

module

public import Slinky.Builder.Soundness.Helpers
public import Slinky.Builder.Soundness.Witness

@[expose] public section

namespace Slinky.Builder

/-! ### Section 3: Root Wrapper Soundness, Completeness & Ancestor Box Lemmas -/

/-- Exact facts established by `emitExtCopyCoverChecks` at root. -/
structure RootChecksOk (ap : AnalyzedPipeline) (fnEnv : PureExprEnv)
    (sanEnv : Env) (inBufs outBufs : List BufferVal) : Prop where
  extCopy_stack :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o d sliceExprs,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → sf.extCover? = some (.stackDim d sliceExprs) →
      ∀ obRoot L R, ap.scopeBoundsAt 0 o.buffer = some obRoot →
        obRoot[d]? = some ⟨some L, some R⟩ →
        ∀ (j : Nat) (ob : BufferVal), ap.spec.outputs[j]? = some o.buffer → outBufs[j]? = some ob →
          ob.isEmpty = false →
          ∃ vals : List Int, sliceExprs.length = vals.length ∧
            (∀ (i : Nat) (e : Expr) (v : Int), sliceExprs[i]? = some e → vals[i]? = some v →
              evalPureInt fnEnv sanEnv e = .ok v) ∧
            ∀ x : Int, (ob.dim d).min ≤ x → x ≤ (ob.dim d).max → x ∈ vals
  extCopy_concat :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o d ranges,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → sf.extCover? = some (.concatDim d ranges) →
      ∀ obRoot L R, ap.scopeBoundsAt 0 o.buffer = some obRoot →
        obRoot[d]? = some ⟨some L, some R⟩ →
        ∀ (j : Nat) (ob : BufferVal), ap.spec.outputs[j]? = some o.buffer → outBufs[j]? = some ob →
          ob.isEmpty = false →
          ∃ evalRanges : List (Int × Int), ranges.length = evalRanges.length ∧
            (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ranges[i]? = some p → evalRanges[i]? = some q →
              evalPureInt fnEnv sanEnv p.1 = .ok q.1 ∧ evalPureInt fnEnv sanEnv p.2 = .ok q.2) ∧
            ∀ x : Int, (ob.dim d).min ≤ x → x ≤ (ob.dim d).max →
              ∃ q ∈ evalRanges, q.1 ≤ x ∧ x ≤ q.2
  extCopy_srcExt :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o obRoot,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ sinp ∈ sf.inputs, ∀ (i : Nat) (ib : BufferVal),
        ap.spec.inputs[i]? = some sinp.orig.buffer → inBufs[i]? = some ib →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        (ib.isNull = false ∧
          ∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv →
            (ib.dim d).stride = 0 ∨
            ∃ lo hi, evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧
              (ib.dim d).min ≤ lo ∧ hi ≤ (ib.dim d).max)
  extCopy_srcConst :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o obRoot,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ sinp ∈ sf.inputs, ∀ b cb,
        ap.spec.findBuffer? sinp.orig.buffer = some b → b.constant = some cb →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        (∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv →
          (cb.dim d).stride = 0 ∨
          ∃ lo hi, evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧
            (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max)
  paddedCopy_srcExt :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o obRoot srcInp padInp,
      sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] →
      sf.inputs = [srcInp, padInp] → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ (i : Nat) (ib : BufferVal), ap.spec.inputs[i]? = some srcInp.orig.buffer → inBufs[i]? = some ib →
        let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot]
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        ib.isNull = false
  call_srcConst :
    ∀ sf ∈ ap.sanFuncs, ∀ opId origS attrs outBoxes,
      sf.orig.kind = .call opId origS attrs →
      sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
      ∀ sinp ∈ sf.inputs, ∀ b cb,
        ap.spec.findBuffer? sinp.orig.buffer = some b → b.constant = some cb →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        (∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv →
          (cb.dim d).stride = 0 ∨
          ∃ lo hi, evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧
            (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max)

theorem evalStmts_checks_sound {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {checks : List Stmt} {st st' : RuntimeState},
      (∀ s ∈ checks, ∃ c, s = .check c ∧ isPureExpr c = true) →
      EvalStmts rtEnv env st checks (.ok st') →
      st' = st ∧ ∀ c, Stmt.check c ∈ checks →
        ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true
  | [], _, _, _, .nil _ _ => ⟨rfl, by simp⟩
  | _ :: _, _, _, hPure, .cons_ok h0 hR => by
    obtain ⟨c0, rfl, hp0⟩ := hPure _ List.mem_cons_self
    cases h0 with | check_pass hev htr =>
    obtain ⟨_, rfl⟩ := (evalExpr_of_pure_ok_iff hp0).mp hev
    obtain ⟨rfl, hallR⟩ := evalStmts_checks_sound (fun x hx => hPure x (.tail _ hx)) hR
    exact ⟨rfl, fun c hc => (List.mem_cons.mp hc).elim (fun h => by cases h; exact ⟨_, hev, htr⟩) (hallR c)⟩

theorem evalStmts_checks_complete {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {checks : List Stmt} (st : RuntimeState),
      (∀ s ∈ checks, ∃ c v, s = .check c ∧
        evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true) →
      EvalStmts rtEnv env st checks (.ok st)
  | [], st, _ => .nil env st
  | _ :: _, st, h => by
    obtain ⟨_, _, rfl, hev0, htr0⟩ := h _ List.mem_cons_self
    exact .cons_ok (.check_pass hev0 htr0) (evalStmts_checks_complete st (fun x hx => h x (.tail _ hx)))

private theorem boxSafe_mono {P Q : Var → Prop} {box : BoxExpr} (hPQ : ∀ v, P v → Q v) (h : BoxSafe P box) : BoxSafe Q box :=
  fun iv hiv => intervalSafe_mono hPQ (h iv hiv)

private theorem evalPureInt_agreeOn_P {P : Var → Prop} {fnEnv : PureExprEnv} {e₁ e₂ : Env} {expr : Expr}
    (hS : ExprSafe P expr) (hAg : ∀ v, P v → e₁ v = e₂ v) : evalPureInt fnEnv e₁ expr = evalPureInt fnEnv e₂ expr := by
  unfold evalPureInt; rw [evalPureExpr_agreeOn fnEnv expr (fun v hm => hAg v (hS.2.2 v hm))]

private theorem evalPureInterval_agreeOn_P {P : Var → Prop} {fnEnv : PureExprEnv} {e₁ e₂ : Env} {iv : IntervalExpr}
    (hS : IntervalSafe P iv) (hAg : ∀ v, P v → e₁ v = e₂ v) : evalPureInterval fnEnv e₁ iv = evalPureInterval fnEnv e₂ iv :=
  evalPureInterval_agreeOn (fnEnv := fnEnv) (intervalSafe_mono hAg hS)

private theorem evalPureBox_agreeOn_P {P : Var → Prop} {fnEnv : PureExprEnv} {e₁ e₂ : Env} :
    ∀ {box : BoxExpr}, BoxSafe P box → (∀ v, P v → e₁ v = e₂ v) → evalPureBox fnEnv e₁ box = evalPureBox fnEnv e₂ box
  | [], _, _ => rfl
  | iv :: _, hS, hAg => by
    have hR := evalPureBox_agreeOn_P (fnEnv := fnEnv) (fun x hx => hS x (.tail _ hx)) hAg
    simp only [evalPureBox, List.mapM_cons, evalPureInterval_agreeOn_P (hS iv List.mem_cons_self) hAg] at hR ⊢; rw [hR]

theorem boxSafe_true_of_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {r : LoopRef} {box : BoxExpr} (h : BoxSafe (OkVarAtScope spec sched san r) box) :
    BoxSafe (fun _ => True) box := boxSafe_mono (fun _ _ => trivial) h

theorem intervalSafe_true_of_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {r : LoopRef} {iv : IntervalExpr} (h : IntervalSafe (OkVarAtScope spec sched san r) iv) :
    IntervalSafe (fun _ => True) iv := intervalSafe_mono (fun _ _ => trivial) h

theorem computeInputBounds_safe_scope {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {outBoxes : List BoxExpr}
    (hOB : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer r) ob) :
    BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer r)
      (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) :=
  computeInputBounds_safe_at_scope ha.resolved_valid
    { nodup := ha.sanFuncs_nodup, complete := ha.sanFuncs_complete
      mem_spec := fun _ h => (ha.sanFuncs_props _ h).orig_mem, inputs_len := fun _ h => (ha.sanFuncs_props _ h).inputs_len
      inputs_safe := fun _ h i si oi h1 h2 => let hp := (ha.sanFuncs_props _ h).inputProps i si oi h1 h2
        ⟨hp.orig_eq, hp.bounds_len, hp.inputCrop_len, hp.outputSlice_len, hp.outputSlice_isSome, hp.inputCrop_safe, hp.bounds_safe⟩ }
    hr hsf hsinp hOB

theorem evalPureInt_agreeOn_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {fnEnv : PureExprEnv} {r : LoopRef} {e₁ e₂ : Env} {expr : Expr}
    (hSafe : ExprSafe (OkVarAtScope spec sched san r) expr)
    (hAg : ∀ v, OkVarAtScope spec sched san r v → e₁ v = e₂ v) :
    evalPureInt fnEnv e₁ expr = evalPureInt fnEnv e₂ expr := evalPureInt_agreeOn_P hSafe hAg

theorem evalPureInterval_agreeOn_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {fnEnv : PureExprEnv} {r : LoopRef} {e₁ e₂ : Env} {iv : IntervalExpr}
    (hSafe : IntervalSafe (OkVarAtScope spec sched san r) iv)
    (hAg : ∀ v, OkVarAtScope spec sched san r v → e₁ v = e₂ v) :
    evalPureInterval fnEnv e₁ iv = evalPureInterval fnEnv e₂ iv := evalPureInterval_agreeOn_P hSafe hAg

theorem evalPureBox_agreeOn_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {fnEnv : PureExprEnv} {r : LoopRef} {e₁ e₂ : Env} {box : BoxExpr}
    (hSafe : BoxSafe (OkVarAtScope spec sched san r) box)
    (hAg : ∀ v, OkVarAtScope spec sched san r v → e₁ v = e₂ v) :
    evalPureBox fnEnv e₁ box = evalPureBox fnEnv e₂ box := evalPureBox_agreeOn_P hSafe hAg

theorem boxSafe_true_of_foldScope {fp : FoldedPipeline} {r : LoopRef} {box : BoxExpr}
    (h : BoxSafe (OkVarAtFoldScope fp r) box) :
    BoxSafe (fun _ => True) box := boxSafe_mono (fun _ _ => trivial) h

theorem intervalSafe_true_of_foldScope {fp : FoldedPipeline} {r : LoopRef} {iv : IntervalExpr}
    (h : IntervalSafe (OkVarAtFoldScope fp r) iv) :
    IntervalSafe (fun _ => True) iv := intervalSafe_mono (fun _ _ => trivial) h

theorem evalPureInt_agreeOn_foldScope {fp : FoldedPipeline} {fnEnv : PureExprEnv}
    {r : LoopRef} {e₁ e₂ : Env} {expr : Expr}
    (hSafe : ExprSafe (OkVarAtFoldScope fp r) expr)
    (hAg : ∀ v, OkVarAtFoldScope fp r v → e₁ v = e₂ v) :
    evalPureInt fnEnv e₁ expr = evalPureInt fnEnv e₂ expr := evalPureInt_agreeOn_P hSafe hAg

theorem evalPureInterval_agreeOn_foldScope {fp : FoldedPipeline} {fnEnv : PureExprEnv}
    {r : LoopRef} {e₁ e₂ : Env} {iv : IntervalExpr}
    (hSafe : IntervalSafe (OkVarAtFoldScope fp r) iv)
    (hAg : ∀ v, OkVarAtFoldScope fp r v → e₁ v = e₂ v) :
    evalPureInterval fnEnv e₁ iv = evalPureInterval fnEnv e₂ iv := evalPureInterval_agreeOn_P hSafe hAg

theorem evalPureInterval_agreeOn_all {fnEnv : PureExprEnv} {ρ₁ ρ₂ : Env} {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun _ => True) iv) (hAg : ∀ v, ρ₁ v = ρ₂ v) :
    evalPureInterval fnEnv ρ₁ iv = evalPureInterval fnEnv ρ₂ iv := evalPureInterval_agreeOn_P hSafe (fun v _ => hAg v)

theorem evalPureBox_agreeOn_foldScope {fp : FoldedPipeline} {fnEnv : PureExprEnv}
    {r : LoopRef} {e₁ e₂ : Env} {box : BoxExpr}
    (hSafe : BoxSafe (OkVarAtFoldScope fp r) box)
    (hAg : ∀ v, OkVarAtFoldScope fp r v → e₁ v = e₂ v) :
    evalPureBox fnEnv e₁ box = evalPureBox fnEnv e₂ box := evalPureBox_agreeOn_P hSafe hAg

theorem okVarAtFoldScope_zero_iff {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {v : Var} :
    OkVarAtFoldScope fp 0 v ↔ OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0 v :=
  ⟨fun h => h.elim (fun hB => hf.base_valid.spec_eq ▸ hB) fun ⟨_, _, _, ha1, hAnc0, _⟩ =>
      absurd (Nat.le_zero.mp (LoopNest.Ancestor_le hf.base_valid.resolved_valid.tree_wf (Nat.succ_pos _) (hf.base_valid.spec_eq ▸ hAnc0))) (Nat.ne_of_gt ha1),
   fun hB => Or.inl (hf.base_valid.spec_eq.symm ▸ hB)⟩

theorem foldIntEnv_of_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hSpec : fp.base.spec = spec) {a r : LoopRef} (hAnc : spec.loops.Ancestor a r)
    {env : Env} (h : FoldIntEnv fp r env) : FoldIntEnv fp a env :=
  ⟨h.1, h.2.1, fun x hx1 hxa => h.2.2.1 x hx1 (.trans hxa (hSpec ▸ hAnc)),
   fun x sfi mv hx1 hxa => h.2.2.2 x sfi mv hx1 (.trans hxa (hSpec ▸ hAnc))⟩

/-- Active ancestor loop environment invariant at scope `r`: loop variables, positive steps,
    evaluated Stage 3a loop bounds, and `origMinVar` bindings. -/
def AncLoopEnvOk (spec : PipelineSpec) (fp : FoldedPipeline) (fnEnv : PureExprEnv)
    (r : LoopRef) (env : Env) : Prop :=
  ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
    (∃ v : Int, env (fp.base.resolved.loopVar a) = some (.int v)) ∧
    (∀ sa, fp.base.findScope? a = some sa →
      ∃ stp : Int, evalPureInt fnEnv env sa.step = .ok stp ∧ 0 < stp) ∧
    (∀ sfi, fp.findScopeFold? a = some sfi →
      ∃ lbLo lbHi : Int,
        evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) ∧
        ∀ mv, sfi.origMinVar? = some mv → env mv = some (.int lbLo))

theorem ancLoopEnvOk_of_anc {spec : PipelineSpec} {fp : FoldedPipeline} {fnEnv : PureExprEnv}
    {a r : LoopRef} (hAnc : spec.loops.Ancestor a r) {env : Env}
    (h : AncLoopEnvOk spec fp fnEnv r env) : AncLoopEnvOk spec fp fnEnv a env :=
  fun x hx1 hxa => h x hx1 (.trans hxa hAnc)

theorem filterMap_nodup_ne_of_idx_ne {α β : Type} {f : α → Option β} :
    ∀ (l : List α), (l.filterMap f).Nodup →
      ∀ {i j : Nat} {a b : α} {x y : β}, i ≠ j →
        l[i]? = some a → l[j]? = some b → f a = some x → f b = some y → x ≠ y
  | [], _, _, _, _, _, _, _, _, h1, _, _, _ => by simp at h1
  | _ :: _, _, 0, 0, _, _, _, _, hne, _, _, _, _ => absurd rfl hne
  | _ :: _, hnd, 0, _ + 1, _, b, _, _, _, h1, h2, hfx, hfy => fun hEq => by
    cases h1; simp only [List.filterMap_cons, hfx, List.nodup_cons] at hnd
    exact hnd.1 (hEq ▸ List.mem_filterMap.mpr ⟨b, List.mem_of_getElem? h2, hfy⟩)
  | _ :: _, hnd, _ + 1, 0, a, _, _, _, _, h1, h2, hfx, hfy => fun hEq => by
    cases h2; simp only [List.filterMap_cons, hfy, List.nodup_cons] at hnd
    exact hnd.1 (hEq ▸ List.mem_filterMap.mpr ⟨a, List.mem_of_getElem? h1, hfx⟩)
  | hd :: tl, hnd, _ + 1, _ + 1, _, _, _, _, hne, h1, h2, hfx, hfy =>
    filterMap_nodup_ne_of_idx_ne tl (by cases h : f hd <;> simp_all) (by omega) h1 h2 hfx hfy

theorem findScopeFold?_getElem? {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (_hr1 : 1 ≤ r) (_hr : r < spec.loops.size)
    {sfi : ScopeFoldInfo} (hFind : fp.findScopeFold? r = some sfi) :
    fp.scopeFolds[r - 1]? = some sfi ∧ sfi ∈ fp.scopeFolds := by
  have hMem := List.mem_of_find?_eq_some hFind
  have hRef : sfi.ref = r := beq_iff_eq.mp (List.find?_some (p := fun s : ScopeFoldInfo => s.ref == r) hFind)
  obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hMem; obtain ⟨sfiJ, hGetJ, hRefJ⟩ := hf.scopeFolds_refs j hj
  cases Option.some.inj (hGetJ.symm.trans (by rw [List.getElem?_eq_getElem hj, hgj]))
  have : j = r - 1 := by have : j + 1 = r := hRefJ.symm.trans hRef; omega
  subst this; exact ⟨by rw [List.getElem?_eq_getElem hj, hgj], hMem⟩

theorem origMinVar_ne_of_loop_ne {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r₁ r₂ : LoopRef} {sfi₁ sfi₂ : ScopeFoldInfo} {mv₁ mv₂ : Var}
    (hr1 : 1 ≤ r₁) (hr1Lt : r₁ < spec.loops.size) (hr2 : 1 ≤ r₂) (hr2Lt : r₂ < spec.loops.size)
    (hne : r₁ ≠ r₂) (hF1 : fp.findScopeFold? r₁ = some sfi₁) (hF2 : fp.findScopeFold? r₂ = some sfi₂)
    (hm1 : sfi₁.origMinVar? = some mv₁) (hm2 : sfi₂.origMinVar? = some mv₂) : mv₁ ≠ mv₂ :=
  filterMap_nodup_ne_of_idx_ne fp.scopeFolds hf.origMinVars_nodup (by dsimp only [LoopRef] at *; omega)
    (findScopeFold?_getElem? hf hr1 hr1Lt hF1).1 (findScopeFold?_getElem? hf hr2 hr2Lt hF2).1 hm1 hm2

private theorem foldOrigMinVar_ge {spec : PipelineSpec} {fp : FoldedPipeline} (hf : FoldedValid spec fp)
    {r a : LoopRef} {sfi : ScopeFoldInfo} {mv : Var} (hr : r < spec.loops.size) (ha1 : 1 ≤ a)
    (hAnc : fp.base.spec.loops.Ancestor a r) (hF : fp.findScopeFold? a = some sfi) (hM : sfi.origMinVar? = some mv) :
    fp.base.nextVarId ≤ mv.id :=
  (hf.origMinVars_range sfi (findScopeFold?_getElem? hf ha1
    (LoopNest.Ancestor_lt_size hf.base_valid.resolved_valid.tree_wf hr (hf.base_valid.spec_eq ▸ hAnc)) hF).2 mv hM).1

theorem origMinVar_ne_of_okVarAtFoldScope_not_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r a : LoopRef} {sfi : ScopeFoldInfo} {mv v : Var}
    (hr1 : 1 ≤ r) (hr : r < spec.loops.size) (ha : a < spec.loops.size)
    (hNotAnc : ¬ spec.loops.Ancestor r a)
    (hFind : fp.findScopeFold? r = some sfi) (hOmv : sfi.origMinVar? = some mv)
    (hvOk : OkVarAtFoldScope fp a v) : v ≠ mv := by
  have hMvGe := (hf.origMinVars_range sfi (findScopeFold?_getElem? hf hr1 hr hFind).2 mv hOmv).1
  rcases hvOk with hBase | ⟨r', sfi', mv', hr'1, hr'Anc, hF', hM', rfl⟩
  · have := hf.base_valid.san_next_le; have := hBase.1; var_omega
  · exact origMinVar_ne_of_loop_ne hf hr'1 (LoopNest.Ancestor_lt_size hf.base_valid.resolved_valid.tree_wf ha (hf.base_valid.spec_eq ▸ hr'Anc))
      hr1 hr (fun hEq => hNotAnc (hEq ▸ hf.base_valid.spec_eq ▸ hr'Anc)) hF' hFind hM' hOmv

theorem loopVar_ne_of_okVarAtFoldScope_par {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {v : Var} (hvOk : OkVarAtFoldScope fp (spec.loops.parentOf r) v) :
    v ≠ fp.base.resolved.loopVar r := by
  have hv := hf.base_valid.resolved_valid; have hSpec := hf.base_valid.spec_eq
  have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hr
  have hParLt := Nat.lt_trans hParLtR hr; have hLvFr := resolved_loopVars_fresh hv hr1 hr
  rcases hvOk with hBase | ⟨a, sfi, mv, ha1, hAnc, hF, hM, rfl⟩
  · intro hEq; rcases hBase.2.2 with h1 | ⟨anc, _, _, hAncP, hEqA⟩ | h3
    · rw [hEq] at h1; omega
    · have hEqL := hEqA.symm.trans hEq
      rw [hv.loopVar_eq anc (LoopNest.Ancestor_lt_size hv.tree_wf hParLt (hSpec ▸ hAncP)), hv.loopVar_eq r hr, Var.mk.injEq] at hEqL
      have := LoopNest.Ancestor_le hv.tree_wf hParLt (hSpec ▸ hAncP); dsimp only [LoopRef] at *; omega
    · rw [hEq] at h3; omega
  · have := foldOrigMinVar_ge hf hParLt ha1 hAnc hF hM
    have := hf.base_valid.san_init; have := hf.base_valid.san_wf.init_le; have := hf.base_valid.san_next_le; var_omega

theorem buf_ne_of_okVarAtFoldScope {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size)
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    {v : Var} (hvOk : OkVarAtFoldScope fp r v) : v ≠ b.sym := by
  rcases hvOk with hBase | ⟨a, sfi, mv, ha1, hAnc, hF, hM, rfl⟩
  · exact fun hEq => hBase.2.1 (hf.base_valid.spec_eq.symm ▸ hEq ▸ List.mem_map.mpr ⟨b, hb, rfl⟩)
  · have := foldOrigMinVar_ge hf hr ha1 hAnc hF hM; have := (mem_buffers_sym_lt_nextVarId hf.base_valid.resolved_valid hb).2
    have := hf.base_valid.san_init; have := hf.base_valid.san_wf.init_le; have := hf.base_valid.san_next_le; var_omega

theorem uncropped_ne_of_okVarAtFoldScope {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size)
    {n : BufferNode} (hn : n ∈ fp.base.nodes) {u : Var} (hu : n.uncroppedSym = some u)
    {v : Var} (hvOk : OkVarAtFoldScope fp r v) : v ≠ u := by
  obtain ⟨hUGe, hULt, _⟩ := hf.base_valid.uncropped_disjoint_hoisted n hn u hu
  rcases hvOk with hBase | ⟨a, sfi, mv, ha1, hAnc, hF, hM, rfl⟩
  · have := hBase.1; var_omega
  · have := foldOrigMinVar_ge hf hr ha1 hAnc hF hM; var_omega

theorem fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size)
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hNoSl : ∀ si, fp.slideInfoOf b.sym = some si → ¬ spec.loops.Ancestor si.loopRef r) :
    fp.curBoundsAt r b.sym = fp.rawBoundsAt r b.sym := by
  by_cases hr0 : r = 0
  · subst r; rfl
  · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
    obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete r hr1 hr
    obtain ⟨parRaw, parCur, hPR, hPC, _⟩ := hf.bounds_complete _ (Nat.lt_trans (LoopNest.parentOf_lt hf.base_valid.resolved_valid.tree_wf hr0 hr) hr) b hb
    obtain ⟨rawB, curB, hR, hC, _⟩ := hf.bounds_complete r hr b hb
    rw [hC, hR, (hf.bounds_rel_parent r hr1 hr sa sfi hSa hSfi b hb parRaw parCur rawB curB hPR hPC hR hC).not_slid_eq hNoSl]

theorem not_slid_strict_anc_of_consumer {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {prod g : Func} (hProd : spec.findProducer? b.sym = some prod)
    (hg : g ∈ spec.funcs) (hCons : ∃ inp ∈ g.inputs, inp.buffer = b.sym)
    {a : LoopRef} (haLt : a < spec.loops.size)
    (hAncP : spec.loops.Ancestor a (fp.base.resolved.computeAt prod.id))
    (hAncG : spec.loops.Ancestor a (fp.base.resolved.computeAt g.id)) :
    ∀ si, fp.slideInfoOf b.sym = some si → ¬ (si.loopRef ≠ a ∧ spec.loops.Ancestor si.loopRef a) := by
  have hv := hf.base_valid.resolved_valid; intro si hSl ⟨hne, hSiAncA⟩
  obtain ⟨hProdMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  have hCompPLt := (hv.func_scopes_valid prod hProdMem).2.1
  rcases (hf.slideInfoValid hb hSl).producer_or_consumer_sep prod hProd with hEqComp | ⟨c, hcDC, g', hg', hCons', hNotAncG'⟩
  · have hLe1 := LoopNest.Ancestor_le hv.tree_wf hCompPLt hAncP; rw [hEqComp] at hLe1
    exact hne (Nat.le_antisymm (LoopNest.Ancestor_le hv.tree_wf haLt hSiAncA) hLe1)
  · obtain ⟨hc0, hcLt, hcPar, hcAncP⟩ := LoopNest.directChildOf_spec hv.tree_wf hCompPLt hcDC
    obtain ⟨_, dim, hDimCrop⟩ := hv.escaping_tiled c (Nat.pos_of_ne_zero hc0) hcLt prod hProdMem hcAncP o ho
      (Or.inr ⟨g', hg', by simpa [hoEq] using hCons', hNotAncG'⟩)
    obtain ⟨_, _, _, _, _, _, _, hNoCons⟩ := (hv.loopCrops_valid c (Nat.pos_of_ne_zero hc0) hcLt).2.2 o.buffer dim hDimCrop
    obtain ⟨c', _, hc'0, _, hc'Par, hc'AncA⟩ := LoopNest.directChildOf_exists hv.tree_wf haLt hne hSiAncA
    have := LoopNest.directChildOf_unique hv.tree_wf hCompPLt hc'0 hc'Par (.trans hc'AncA hAncP) hc0 hcPar hcAncP
    subst c'; exact hNoCons g hg (by simpa [hoEq] using hCons) (.trans hc'AncA hAncG)

private theorem list_mapM_option_exists {α β : Type} {f : α → Option β} :
    ∀ {xs : List α}, (∀ x ∈ xs, ∃ y, f x = some y) → ∃ ys, xs.mapM f = some ys
  | [], _ => ⟨[], rfl⟩
  | x :: _, h => let ⟨y, hy⟩ := h x List.mem_cons_self; let ⟨ys, hys⟩ := list_mapM_option_exists (fun a ha => h a (.tail _ ha))
    ⟨y :: ys, by simp [List.mapM_cons, hy, hys, bind, Option.bind, pure]⟩

private theorem evalPureBox_parent_of_tiled {spec : PipelineSpec} {ap : AnalyzedPipeline} (ha : AnalyzedValid spec ap)
    {fnEnv : PureExprEnv} {curEnv : Env} {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {sa : ScopeAnalysis} (hSa : ap.findScope? r = some sa) {parBox curBox : BoxExpr} {dim : Nat} {piv : IntervalExpr}
    (hpiv : parBox[dim]? = some piv)
    (hCurEq : curBox = parBox.set dim (IntervalExpr.intersect piv ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩))
    (hParBnd : parBox.all isBoundedInterval = true) (hParSafe : BoxSafe (fun _ => True) parBox)
    {eCur : List (Option Int × Option Int)} (hEvCur : evalPureBox fnEnv curEnv curBox = .ok eCur) :
    ∃ ePar, evalPureBox fnEnv curEnv parBox = .ok ePar := by
  have hdimLt := (List.getElem?_eq_some_iff.mp hpiv).1; obtain ⟨_, hMapCur⟩ := evalPureBox_getElem?_ok hEvCur
  apply evalPureBox_of_getElem?_ok; intro d iv hd
  by_cases hdd : d = dim
  · subst d; cases Option.some.inj (hpiv.symm.trans hd)
    obtain ⟨_, _, hEvC⟩ := hMapCur dim _ (by rw [hCurEq, List.getElem?_set_self hdimLt])
    obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hr1 hr hSa; have hStP := exprSafe_mono (fun _ _ => trivial) hsv.step_safe
    obtain ⟨loA, hiA, _, _, hEvIv, _⟩ := evalPureInterval_intersect_inv
      (list_all_mem hParBnd (List.mem_of_getElem? hpiv)) (by simp [isBoundedInterval]) (hParSafe piv (List.mem_of_getElem? hpiv))
      ⟨fun _ he => by cases he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
       fun _ he => by cases he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStP.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hStP.2.1], fun _ _ => trivial⟩⟩ hEvC
    exact ⟨(some loA, some hiA), hEvIv⟩
  · obtain ⟨oiC, _, hEvC⟩ := hMapCur d iv (by rw [hCurEq, List.getElem?_set_ne (Ne.symm hdd), hd]); exact ⟨oiC, hEvC⟩

private theorem evalPureBox_raw_of_cur_slid_here {spec : PipelineSpec} {fp : FoldedPipeline} (hf : FoldedValid spec fp)
    {fnEnv : PureExprEnv} {curEnv : Env} {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {b : BufferExpr} (hb : b ∈ spec.buffers) (hFInt : FoldIntEnv fp r curEnv) (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} (hSa : fp.base.findScope? r = some sa) (hSfi : fp.findScopeFold? r = some sfi)
    {rawB curBox : BoxExpr} (hRaw : fp.rawBoundsAt r b.sym = some rawB) (hCur : fp.curBoundsAt r b.sym = some curBox)
    (hRawSafe : BoxSafe (OkVarAtFoldScope fp r) rawB) {si : SlideInfo} (hSl : fp.slideInfoOf b.sym = some si) (hSiR : si.loopRef = r)
    {eCur : List (Option Int × Option Int)} (hEvCur : evalPureBox fnEnv curEnv curBox = .ok eCur) :
    ∃ eRaw, evalPureBox fnEnv curEnv rawB = .ok eRaw := by
  have hSlV := hf.slideInfoValid hb hSl
  have hOth := hSlV.otherDims_indep sa sfi rawB curBox (hSiR.symm ▸ hSa) (hSiR.symm ▸ hSfi) (hSiR.symm ▸ hRaw) (hSiR.symm ▸ hCur)
  obtain ⟨rawD, _, hRawD, _, hSlDim⟩ := hSlV.slideDim_valid sa sfi rawB curBox (hSiR.symm ▸ hSa) (hSiR.symm ▸ hSfi) (hSiR.symm ▸ hRaw) (hSiR.symm ▸ hCur)
  obtain ⟨⟨lvVal, hLv⟩, hStp, hSfiEv⟩ := hAncLV r hr1 (.refl r)
  obtain ⟨_, _, hsv⟩ := hf.base_valid.scopeValid_of_find hr1 hr hSa; have hLvEq := hsv.loopVar_eq
  obtain ⟨stepVal, hEvStp, hStpPos⟩ := hStp sa hSa; obtain ⟨lbLo, lbHi, hEvLB, hOmvBind⟩ := hSfiEv sfi hSfi
  obtain ⟨rLo, rHi, _, hEvRawDAt, _⟩ := hSlDim.eval_sub fnEnv curEnv stepVal lbLo lbHi
    (hSiR.symm ▸ foldIntEnv_of_anc hf.base_valid.spec_eq (.step (Nat.ne_of_gt hr1) (.refl _)) hFInt) hEvStp hStpPos hEvLB lvVal
  have hSet : ∀ (e : Env) (x : Var) (v : RuntimeVal) w, e x = some v → (e.set x v) w = e w := fun e x v w hx => by
    by_cases h : w = x <;> simp [Env.set, h, hx]
  have hEnvAtEq : ∀ w, (match sfi.origMinVar? with
      | some mv => (curEnv.set mv (.int lbLo)).set sa.loopVar (.int lvVal)
      | none => curEnv.set sa.loopVar (.int lvVal)) w = curEnv w := fun w => by
    cases hOmv : sfi.origMinVar? with
    | none => exact hSet _ _ _ w (hLvEq ▸ hLv)
    | some mv => have h1 := fun u => hSet curEnv mv (.int lbLo) u (hOmvBind mv hOmv); exact (hSet _ _ _ w ((h1 _).trans (hLvEq ▸ hLv))).trans (h1 w)
  have hEvRawD : evalPureInterval fnEnv curEnv rawD = .ok (some rLo, some rHi) :=
    (evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))) hEnvAtEq) ▸ hEvRawDAt
  obtain ⟨_, hMapCur⟩ := evalPureBox_getElem?_ok hEvCur
  apply evalPureBox_of_getElem?_ok; intro d iv hd
  by_cases hdd : d = si.dim
  · subst d; cases Option.some.inj (hRawD.symm.trans hd); exact ⟨(some rLo, some rHi), hEvRawD⟩
  · obtain ⟨oiC, _, hEvC⟩ := hMapCur d iv (hOth d hdd iv hd).2; exact ⟨oiC, hEvC⟩

private theorem bounds_to_anc_core {spec : PipelineSpec} {fp : FoldedPipeline} (hf : FoldedValid spec fp)
    {fnEnv : PureExprEnv} {curEnv : Env} {b : BufferExpr} (hb : b ∈ spec.buffers) (hni : b.sym ∉ spec.inputs) (isCur : Bool) :
    ∀ {r anc : LoopRef}, r < spec.loops.size → spec.loops.Ancestor anc r →
      (isCur = true → FoldIntEnv fp r curEnv ∧ AncLoopEnvOk spec fp fnEnv r curEnv) →
      (b.sym ∈ spec.outputs ∨ b.constant.isSome = true ∨ ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ∀ box eBox, (if isCur then fp.curBoundsAt r b.sym else fp.rawBoundsAt r b.sym) = some box →
        evalPureBox fnEnv curEnv box = .ok eBox →
        ∃ ancBox eAnc, (if isCur then fp.curBoundsAt anc b.sym else fp.rawBoundsAt anc b.sym) = some ancBox ∧
          evalPureBox fnEnv curEnv ancBox = .ok eAnc ∧ ∀ c : Coord, MathBuf.CoordInOptBox eBox c → MathBuf.CoordInOptBox eAnc c := by
  have ha := hf.base_valid; have hv := ha.resolved_valid
  intro r; induction r using Nat.strong_induction_on with | ind r ih =>
  intro anc hr hAnc hCurCtx hLive box eBox hBox hEvBox
  by_cases hEq : anc = r
  · subst hEq; exact ⟨box, eBox, hBox, hEvBox, fun _ hc => hc⟩
  · obtain ⟨hr0, hAncPar⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hAnc
    have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
    have hParLtR := LoopNest.parentOf_lt hv.tree_wf hr0 hr; have hParLt := Nat.lt_trans hParLtR hr
    have hParStep : spec.loops.Ancestor (spec.loops.parentOf r) r := .step hr0 (.refl _)
    obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete r hr1 hr
    obtain ⟨parRaw, parCur, hParRaw, hParCur, _, _, hParRawS, hParCurS, hParBnd⟩ := hf.bounds_complete _ hParLt b hb
    obtain ⟨rawB, curB, hRaw, hCur, _, _, hRawS, _, _⟩ := hf.bounds_complete r hr b hb
    have hRel := hf.bounds_rel_parent r hr1 hr sa sfi hSa hSfi b hb parRaw parCur rawB curB hParRaw hParCur hRaw hCur
    have hBoxEq : box = if isCur then curB else rawB := by cases isCur <;> exact Option.some.inj (hBox.symm.trans (by assumption))
    subst box
    have ⟨ePar, hEvPar⟩ : ∃ ePar, evalPureBox fnEnv curEnv (if isCur then parCur else parRaw) = .ok ePar := by
      by_cases hIsTiled : ∃ dim, (b.sym, dim) ∈ fp.base.resolved.loopCrops r
      · obtain ⟨dim, hDim⟩ := hIsTiled; obtain ⟨pivR, pivC, hpivR, hpivC, hRawEq, hCurEq⟩ := hRel.tiled_eq dim hDim
        cases isCur with
        | false => exact evalPureBox_parent_of_tiled ha hr1 hr hSa hpivR hRawEq (hParBnd hni).1 (boxSafe_true_of_foldScope hParRawS) hEvBox
        | true => exact evalPureBox_parent_of_tiled ha hr1 hr hSa hpivC hCurEq (hParBnd hni).2 (boxSafe_true_of_foldScope hParCurS) hEvBox
      · push Not at hIsTiled
        by_cases hOutOrNotProd : b.sym ∈ spec.outputs ∨ ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (fp.base.resolved.computeAt f.id)
        · have hEqO := hRel.untiled_outside_eq hIsTiled hOutOrNotProd
          cases isCur with | false => exact ⟨eBox, hEqO.1 ▸ hEvBox⟩ | true => exact ⟨eBox, hEqO.2 ▸ hEvBox⟩
        · push Not at hOutOrNotProd; obtain ⟨hno, f, hProd, hFAnc⟩ := hOutOrNotProd
          obtain ⟨hfMem, o, ho, hobEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
          have hnc : b.constant.isNone = true := by
            cases hc : b.constant with | none => rfl | some _ => exact absurd hobEq ((hv.buffers_disjoint_args_lets b hb).2.2 (by simp [hc]) f hfMem o ho)
          have ⟨g, hg, inp, hinp, hbuf⟩ : ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym :=
            hLive.elim (fun h1 => absurd h1 hno) fun h => h.elim (fun h2 => by cases hc : b.constant <;> simp [hc] at h2 hnc) id
          have hGAnc : spec.loops.Ancestor r (fp.base.resolved.computeAt g.id) := by
            by_contra hNotG; obtain ⟨_, d, hd⟩ := hv.escaping_tiled r hr1 hr f hfMem hFAnc o ho (Or.inr ⟨g, hg, ⟨inp, hinp, hbuf.trans hobEq.symm⟩, hNotG⟩); exact hIsTiled d (hobEq ▸ hd)
          have hRawStep : ∀ eRaw, evalPureBox fnEnv curEnv rawB = .ok eRaw → ∃ ePar, evalPureBox fnEnv curEnv parRaw = .ok ePar := fun eRaw hEvRaw => by
            obtain ⟨sg, hsgFind, hsgOrig⟩ := ha.sanFuncs_complete g hg; have hsgMem := List.mem_of_find?_eq_some hsgFind
            have hsgLF : sg.orig.id ∈ fp.base.resolved.loopFuncs r := by
              rw [hv.loopFuncs_eq r hr, List.mem_filter]; exact ⟨hv.order_mem sg.orig (hsgOrig ▸ hg), hsgOrig ▸ (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid g hg).2.1).mpr hGAnc⟩
            obtain ⟨outBoxes, hOB⟩ := list_mapM_option_exists (f := fun o : FuncOutput => fp.curBoundsAt r o.buffer) fun o ho => by
              obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid g hg o (hsgOrig ▸ ho); have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
              obtain ⟨_, ob, _, hob, _⟩ := hf.bounds_complete r hr bo hboMem.1; exact ⟨ob, hboMem.2 ▸ hob⟩
            obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (hsgOrig ▸ hinp); have hkS : k < sg.inputs.length := by have := (ha.sanFuncs_props sg hsgMem).inputs_len; omega
            have hOrigK := ((ha.sanFuncs_props sg hsgMem).inputProps k sg.inputs[k] inp (List.getElem?_eq_getElem hkS) (by rw [List.getElem?_eq_getElem hk, hgk])).orig_eq
            obtain ⟨_, _, hStep⟩ := hRel.untiled_consumer_input hni hno hnc hIsTiled f hProd hFAnc sg hsgMem hsgLF outBoxes hOB sg.inputs[k] (List.getElem_mem hkS) ((congrArg FuncInput.buffer hOrigK).trans hbuf)
            exact let ⟨ePar, hEvPar, _⟩ := hStep fnEnv curEnv eRaw hEvRaw; ⟨ePar, hEvPar⟩
          cases isCur with
          | false => exact hRawStep eBox hEvBox
          | true =>
            obtain ⟨hF, hA⟩ := hCurCtx rfl; have hNoSlStrict := not_slid_strict_anc_of_consumer hf hb hProd hg ⟨inp, hinp, hbuf⟩ hr hFAnc hGAnc
            have hParCurEq : parCur = parRaw := Option.some.inj (hParCur.symm.trans ((fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc hf hParLt hb
              fun si hSl hAncP => hNoSlStrict si hSl ⟨fun h => Nat.not_le.mpr hParLtR (by have := LoopNest.Ancestor_le hv.tree_wf hParLt hAncP; rwa [h] at this), .trans hAncP hParStep⟩).trans hParRaw))
            have ⟨eRaw, hEvRaw⟩ : ∃ eRaw, evalPureBox fnEnv curEnv rawB = .ok eRaw := match hSl : fp.slideInfoOf b.sym with
              | none => ⟨eBox, hRel.not_slid_eq (by simp [hSl]) ▸ hEvBox⟩
              | some si => if hSiR : si.loopRef = r then evalPureBox_raw_of_cur_slid_here hf hr1 hr hb hF hA hSa hSfi hRaw hCur hRawS hSl hSiR hEvBox
                else ⟨eBox, hRel.not_slid_eq (fun si' hSl' => by cases Option.some.inj (hSl.symm.trans hSl'); exact fun hAncR => hNoSlStrict si hSl ⟨hSiR, hAncR⟩) ▸ hEvBox⟩
            obtain ⟨ePar, hEvPar⟩ := hRawStep eRaw hEvRaw; exact ⟨ePar, hParCurEq.symm ▸ hEvPar⟩
    have hSubPar : ∀ c, MathBuf.CoordInOptBox eBox c → MathBuf.CoordInOptBox ePar c := by
      cases isCur with | false => exact hRel.raw_covers_parent hni fnEnv curEnv eBox ePar hEvBox hEvPar | true => exact hRel.cur_covers_parent hni fnEnv curEnv eBox ePar hEvBox hEvPar
    obtain ⟨ancBox, eAnc, hAncB, hEvAnc, hSubAnc⟩ := ih _ hParLtR hParLt hAncPar
      (fun hT => let ⟨hF, hA⟩ := hCurCtx hT; ⟨foldIntEnv_of_anc ha.spec_eq hParStep hF, ancLoopEnvOk_of_anc hParStep hA⟩)
      hLive _ ePar (by cases isCur <;> simp [hParRaw, hParCur]) hEvPar
    exact ⟨ancBox, eAnc, hAncB, hEvAnc, fun c hc => hSubAnc c (hSubPar c hc)⟩

theorem rawBounds_to_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers) (hni : b.sym ∉ spec.inputs) :
    ∀ {r anc : LoopRef}, r < spec.loops.size →
      spec.loops.Ancestor anc r →
      (b.sym ∈ spec.outputs ∨ b.constant.isSome = true ∨
        ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ∀ rawBox eRaw, fp.rawBoundsAt r b.sym = some rawBox →
        evalPureBox fnEnv curEnv rawBox = .ok eRaw →
        ∃ ancBox eAnc, fp.rawBoundsAt anc b.sym = some ancBox ∧
          evalPureBox fnEnv curEnv ancBox = .ok eAnc ∧
          ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox eAnc c :=
  fun hr hAnc hLive rawBox eRaw hRaw hEvRaw =>
    bounds_to_anc_core hf hb hni false hr hAnc (fun h => by cases h) hLive rawBox eRaw hRaw hEvRaw

theorem curBounds_to_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers) (hni : b.sym ∉ spec.inputs) :
    ∀ {r anc : LoopRef}, r < spec.loops.size →
      spec.loops.Ancestor anc r →
      FoldIntEnv fp r curEnv →
      AncLoopEnvOk spec fp fnEnv r curEnv →
      (b.sym ∈ spec.outputs ∨ b.constant.isSome = true ∨
        ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ∀ curBox eCur, fp.curBoundsAt r b.sym = some curBox →
        evalPureBox fnEnv curEnv curBox = .ok eCur →
        ∃ ancBox eAnc, fp.curBoundsAt anc b.sym = some ancBox ∧
          evalPureBox fnEnv curEnv ancBox = .ok eAnc ∧
          ∀ c : Coord, MathBuf.CoordInOptBox eCur c → MathBuf.CoordInOptBox eAnc c :=
  fun hr hAnc hFInt hAncLV hLive curBox eCur hCur hEvCur =>
    bounds_to_anc_core hf hb hni true hr hAnc (fun _ => ⟨hFInt, hAncLV⟩) hLive curBox eCur hCur hEvCur

theorem bufferVal_isEmpty_false_iff (b : BufferVal) :
    b.isEmpty = false ↔ ∀ d < b.rank, (b.dim d).min ≤ (b.dim d).max := by
  have hD : ∀ d (hd : d < b.dims.length), b.dim d = b.dims[d] := fun d hd => by
    simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]
  unfold BufferVal.isEmpty BufferVal.rank; simp only [List.any_eq_false, DimVal.isEmpty, decide_eq_true_eq, not_lt]
  exact ⟨fun h d hd => hD d hd ▸ h _ (List.getElem_mem hd),
    fun h dv hdv => by obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hdv; exact hD d hd ▸ h d hd⟩

theorem evalCopyFuncAt_unpadded_some_inv {fnEnv : PureExprEnv} {ρ : Env}
    {inputs : List (FuncInput × MathBuf)} {o : FuncOutput} {c : Coord} {v : Val}
    (h : evalCopyFuncAt fnEnv ρ false inputs o c = some v) :
    ∃ p ∈ inputs, (evalCopyInputAt fnEnv ρ o p.1 p.2 none c).isSome = true := by
  unfold evalCopyFuncAt at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
  suffices ∀ (xs : List (FuncInput × MathBuf)) (acc : Option Val),
      xs.foldl (fun a (inp, srcBuf) => match evalCopyInputAt fnEnv ρ o inp srcBuf none c with | some w => some w | none => a) acc = some v →
      acc = some v ∨ ∃ p ∈ xs, (evalCopyInputAt fnEnv ρ o p.1 p.2 none c).isSome = true from (this inputs none h).resolve_left (by simp)
  intro xs; induction xs with
  | nil => exact fun _ => Or.inl
  | cons p rest ih =>
    intro acc h0; simp only [List.foldl_cons] at h0
    cases hEv : evalCopyInputAt fnEnv ρ o p.1 p.2 none c with
    | some _ => exact Or.inr ⟨p, List.mem_cons_self, by simp [hEv]⟩
    | none => rw [hEv] at h0; exact (ih acc h0).imp_right fun ⟨q, hq, hqS⟩ => ⟨q, .tail _ hq, hqS⟩

/-! ### Shared Utilities & Cover-Check Evaluation Helpers -/

private theorem exprSafe_of_optList_getElem? {P : Var → Prop} {e : Expr} :
    ∀ {xs : List (Option Expr)} {idx : Nat},
      isPureExprOptList xs = true → exprHasNoBufFieldOptList xs = true →
      (∀ v, exprMentionsVarOptList v xs = true → P v) → xs[idx]? = some (some e) → ExprSafe P e
  | some _ :: _, 0, hp, hnb, hm, h => by
    cases h; simp only [isPureExprOptList, exprHasNoBufFieldOptList, Bool.and_eq_true] at hp hnb
    exact ⟨hp.1, hnb.1, fun v hv => hm v (by simp [exprMentionsVarOptList, hv])⟩
  | none :: rest, _ + 1, hp, hnb, hm, h => exprSafe_of_optList_getElem? (xs := rest) hp hnb hm h
  | some _ :: rest, _ + 1, hp, hnb, hm, h =>
    exprSafe_of_optList_getElem? (xs := rest) (Bool.and_eq_true _ _ |>.mp hp).2 (Bool.and_eq_true _ _ |>.mp hnb).2
      (fun v hv => hm v (by simp [exprMentionsVarOptList, hv])) h
  | [], _, _, _, _, h | none :: _, 0, _, _, _, h => by simp at h

private theorem evalOptIntExprList_of_all_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : List (Option Expr)},
      (∀ s? ∈ xs, ∀ e', s? = some e' → ∃ v, evalPureInt fnEnv ρ e' = .ok v) → isPureExprOptList xs = true →
      ∃ vs, evalOptIntExprList fnEnv (fun _ => false) ρ {} xs = .ok (vs, {})
  | [], _, _ => ⟨[], by simp [evalOptIntExprList]⟩
  | none :: _, hEvX, hPX =>
    let ⟨vs, hvs⟩ := evalOptIntExprList_of_all_ok (fun a ha => hEvX a (.tail _ ha)) hPX
    ⟨none :: vs, by simp [evalOptIntExprList, hvs, bind, Except.bind]⟩
  | some ex :: _, hEvX, hPX => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hPX
    obtain ⟨vx, hvx⟩ := hEvX (some ex) List.mem_cons_self ex rfl
    obtain ⟨vs, hvs⟩ := evalOptIntExprList_of_all_ok (fun a ha => hEvX a (.tail _ ha)) hPX.2
    exact ⟨some vx :: vs, by simp [evalOptIntExprList, evalExpr_of_evalPureInt hPX.1 hvx, hvs, bind, Except.bind]⟩

private theorem isPureExpr_finiteIntervalCoverCheck {L R : Expr} {ivs : List (Expr × Expr)}
    (hpL : isPureExpr L = true) (hpR : isPureExpr R = true) (hpIvs : ∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true) :
    isPureExpr (finiteIntervalCoverCheck L R ivs) = true := by
  have hpPt : ∀ e, isPureExpr e = true → isPureExpr (pointCoveredByIntervalsExpr e ivs) = true := fun e hpe =>
    isPureExpr_exprAny fun x hx => by obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx; simp [Expr.and, Expr.le, isPureExpr, (hpIvs p hp).1, (hpIvs p hp).2, hpe]
  simp only [finiteIntervalCoverCheck, Expr.or, Expr.and, Expr.lt, isPureExpr, Bool.and_eq_true, hpR, hpL, true_and, and_true]
  exact ⟨hpPt L hpL, isPureExpr_exprAll fun e he => by
    obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp he; have hpb := (hpIvs (a, b) hab).2
    simp only [Expr.le, isPureExpr, Bool.and_eq_true, hpR, hpL, hpb, true_and, and_true]
    exact hpPt (.add b (.const 1)) (by simp [Expr.add, isPureExpr, hpb])⟩

private def extCopyCoverPerFunc (ap : AnalyzedPipeline) (sf : SanitizedFunc) : List Stmt :=
  match sf.orig.kind, sf.orig.outputs with
  | .copy _ false, [o] =>
    if o.buffer ∈ ap.spec.outputs then
      let obRoot := (ap.scopeBoundsAt 0 o.buffer).getD []
      let coverChecks : List Stmt := match sf.extCover? with
        | some .direct | none => []
        | some (.stackDim d sliceExprs) => match obRoot[d]? with
          | some ⟨some L, some R⟩ => [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R (sliceExprs.map fun e => (e, e))))] | _ => []
        | some (.concatDim d ranges) => match obRoot[d]? with
          | some ⟨some L, some R⟩ => [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ranges))] | _ => []
      let srcChecks : List Stmt := sf.inputs.flatMap fun sinp =>
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
        if sinp.orig.buffer ∈ ap.spec.inputs then
          [.check (.or (boxIsEmptyExpr rawIn) (.and (.ne (.bufferAt sinp.orig.buffer []) (.const 0)) (boxCoveredByExtBufExpr sinp.orig.buffer rawIn)))]
        else match ap.spec.findBuffer? sinp.orig.buffer with
          | some b => match b.constant with | some cb => [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))] | none => []
          | none => []
      coverChecks ++ srcChecks
    else []
  | .copy _ true, [o] => match sf.inputs with
    | [srcInp, _] => if srcInp.orig.buffer ∈ ap.spec.inputs then
        let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [(ap.scopeBoundsAt 0 o.buffer).getD []]
        [.check (.or (boxIsEmptyExpr rawIn) (.ne (.bufferAt srcInp.orig.buffer []) (.const 0)))] else [] | _ => []
  | .call _ _ _, _ => match sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) with
    | none => []
    | some outBoxes => sf.inputs.flatMap fun sinp => match ap.spec.findBuffer? sinp.orig.buffer with
      | some b => (match b.constant with | some cb => let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))] | none => [])
      | none => []
  | _, _ => []

private def extCopyCoverChecks (ap : AnalyzedPipeline) : List Stmt := ap.sanFuncs.flatMap (extCopyCoverPerFunc ap)

private theorem emitExtCopyCoverChecks_eq (ap : AnalyzedPipeline) (body : Stmt) :
    emitExtCopyCoverChecks ap body = if (extCopyCoverChecks ap).isEmpty then body else Stmt.mkBlock (extCopyCoverChecks ap ++ [body]) := rfl

private def ExtCoverIvs (cov? : Option ExtCopyCoverKind) (d : Nat) (ivs : List (Expr × Expr)) : Prop :=
  (∃ ss, cov? = some (.stackDim d ss) ∧ ivs = ss.map fun e => (e, e)) ∨ cov? = some (.concatDim d ivs)

section AnalyzedCheckHelpers
variable {spec : PipelineSpec} {ap : AnalyzedPipeline} (ha : AnalyzedValid spec ap)
include ha

private theorem rootScopeBounds_safe {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {o : FuncOutput} (ho : o ∈ sf.orig.outputs) {obRoot : BoxExpr} (hOb : ap.scopeBoundsAt 0 o.buffer = some obRoot) :
    BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) obRoot := by
  have hv := ha.resolved_valid
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).orig_mem o ho
  have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  obtain ⟨box, hbox, _, hSafe, _⟩ := ha.scopeBounds_complete 0 (Nat.succ_pos _) bo hboMem.1
  rw [hboMem.2, hOb, Option.some.injEq] at hbox; subst hbox; exact hSafe

private theorem rootOutBoxes_safe {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {outBoxes : List BoxExpr} (hOB : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes) :
    ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) ob := fun ob hob => by
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hob; obtain ⟨hLenOB, hAllOB⟩ := list_mapM_option_eq_some_iff.mp hOB
  have hkO : k < sf.orig.outputs.length := by omega
  exact rootScopeBounds_safe ha hsf (List.getElem_mem hkO) (hAllOB k _ ob (List.getElem?_eq_getElem hkO) (by rw [List.getElem?_eq_getElem hk, hgk]))

private theorem extCover_ivs_safe {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {copyOp : Option CopyOpId} {o : FuncOutput} {d : Nat} {ivs : List (Expr × Expr)}
    (hk : sf.orig.kind = .copy copyOp false) (ho : sf.orig.outputs = [o]) (hOut : o.buffer ∈ spec.outputs)
    (hCov : ExtCoverIvs sf.extCover? d ivs) :
    ∀ p ∈ ivs, ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.1 ∧ ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.2 := fun p hp => by
  obtain ⟨db, hfdb, _⟩ := ha.resolved_valid.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).orig_mem o (by simp [ho])
  obtain ⟨_, cov, hCovEq, hCls⟩ := ((ha.sanFuncs_props sf hsf).copyProps copyOp false hk).unpadded_extOut rfl o db ho hOut hfdb
  have hInLen := (ha.sanFuncs_props sf hsf).inputs_len
  rcases hCov with ⟨ss, hCov, rfl⟩ | hCov
  · rw [hCov, Option.some.injEq] at hCovEq; subst cov
    obtain ⟨_, hLenS, hAllS⟩ := classifyExtOutputCopy_spec hCls; obtain ⟨e, he, rfl⟩ := List.mem_map.mp hp
    obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem he; have hkI : k < sf.inputs.length := by simp at hLenS; omega
    obtain ⟨_, hSlD, _⟩ := extractSingleSlice_spec (hAllS k sf.inputs[k].toFuncInput e (by simp [List.getElem?_eq_getElem hkI]) (by rw [List.getElem?_eq_getElem hk', hgk])).2.2
    have hSlS := ((ha.sanFuncs_props sf hsf).inputProps k _ _ (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem (by omega))).outputSlice_safe
    have h := exprSafe_of_optList_getElem? hSlS.1 hSlS.2.1 hSlS.2.2 hSlD; exact ⟨h, h⟩
  · rw [hCov, Option.some.injEq] at hCovEq; subst cov
    obtain ⟨_, hLenR, _, _, hAllR⟩ := classifyExtOutputCopy_spec hCls; obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hp
    have hkI : k < sf.inputs.length := by simp at hLenR; omega
    obtain ⟨_, hCropD, _⟩ := extractSingleCrop_spec (hAllR k sf.inputs[k].toFuncInput p (by simp [List.getElem?_eq_getElem hkI]) (by rw [List.getElem?_eq_getElem hk', hgk])).2.1
    have hIvS := ((ha.sanFuncs_props sf hsf).inputProps k _ _ (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem (by omega))).outputCrop_safe ⟨some p.1, some p.2⟩ (List.mem_of_getElem? hCropD)
    exact ⟨hIvS.1 p.1 rfl, hIvS.2 p.2 rfl⟩

/-- 4-way eliminator for every check statement emitted by `emitExtCopyCoverChecks`. -/
private theorem mem_extCopyCoverChecks_elim {P : Expr → Prop}
    (hCover : ∀ {sf copyOp o bo obRoot d L R ivs}, sf ∈ ap.sanFuncs → sf.orig.kind = .copy copyOp false →
      sf.orig.outputs = [o] → o.buffer ∈ spec.outputs → spec.findBuffer? o.buffer = some bo →
      ap.scopeBoundsAt 0 o.buffer = some obRoot → BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) obRoot →
      ExtCoverIvs sf.extCover? d ivs → obRoot[d]? = some ⟨some L, some R⟩ →
      P (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ivs)))
    (hSrcExt : ∀ {sf copyOp o bo obRoot sinp}, sf ∈ ap.sanFuncs → sf.orig.kind = .copy copyOp false →
      sf.orig.outputs = [o] → o.buffer ∈ spec.outputs → spec.findBuffer? o.buffer = some bo →
      ap.scopeBoundsAt 0 o.buffer = some obRoot → BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) obRoot →
      sinp ∈ sf.inputs → sinp.orig.buffer ∈ spec.inputs →
      P (.or (boxIsEmptyExpr (computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]))
        (.and (.ne (.bufferAt sinp.orig.buffer []) (.const 0)) (boxCoveredByExtBufExpr sinp.orig.buffer (computeInputBounds sf.toFunc sinp.toFuncInput [obRoot])))))
    (hPadExt : ∀ {sf copyOp o obRoot srcInp padInp}, sf ∈ ap.sanFuncs → sf.orig.kind = .copy copyOp true →
      sf.orig.outputs = [o] → sf.inputs = [srcInp, padInp] → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) obRoot → srcInp.orig.buffer ∈ spec.inputs →
      P (.or (boxIsEmptyExpr (computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot])) (.ne (.bufferAt srcInp.orig.buffer []) (.const 0))))
    (hConst : ∀ {sf outBoxes sinp b cb}, sf ∈ ap.sanFuncs →
      sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
      sinp ∈ sf.inputs → spec.findBuffer? sinp.orig.buffer = some b → b.constant = some cb →
      P (.or (boxIsEmptyExpr (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes))
        (boxCoveredByConstBufExpr cb (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes))))
    {s : Stmt} (hs : s ∈ extCopyCoverChecks ap) : ∃ c, s = .check c ∧ P c := by
  have hv := ha.resolved_valid; have hSpec := ha.spec_eq
  obtain ⟨sf, hsf, hsF⟩ := List.mem_flatMap.mp hs; dsimp only [extCopyCoverPerFunc] at hsF
  have mkOut : ∀ {o}, o ∈ sf.orig.outputs → ∃ bo obRoot,
      spec.findBuffer? o.buffer = some bo ∧ ap.scopeBoundsAt 0 o.buffer = some obRoot ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) obRoot := fun ho => by
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).orig_mem _ ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨obRoot, hOb, _, hObS, _⟩ := ha.scopeBounds_complete 0 (Nat.succ_pos _) bo hboMem.1
    exact ⟨bo, obRoot, hfbo, hboMem.2 ▸ hOb, hObS⟩
  have doConst : ∀ {outBoxes sinp}, sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes → sinp ∈ sf.inputs →
      s ∈ (match ap.spec.findBuffer? sinp.orig.buffer with
        | some b => (match b.constant with | some cb => [Stmt.check (.or (boxIsEmptyExpr (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes))
              (boxCoveredByConstBufExpr cb (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes)))] | none => []) | none => []) →
      ∃ c, s = .check c ∧ P c := fun hOB hsinp hsm => by
    split at hsm <;> try simp only [List.not_mem_nil] at hsm
    rename_i b hfb; split at hsm <;> try simp only [List.not_mem_nil] at hsm
    rename_i cb hcb; simp only [List.mem_singleton] at hsm; exact ⟨_, hsm, hConst hsf hOB hsinp (hSpec ▸ hfb) hcb⟩
  split at hsF <;> try simp only [List.not_mem_nil] at hsF
  · rename_i copyOp o hk ho; obtain ⟨bo, obRoot, hfbo, hOb', hObS⟩ := mkOut (o := o) (by simp [ho])
    split at hsF <;> simp only [List.not_mem_nil] at hsF
    rename_i hOut; simp only [hOb', Option.getD_some, List.mem_append] at hsF
    have hOutS : o.buffer ∈ spec.outputs := hSpec ▸ hOut
    rcases hsF with hCovMem | hSrcMem
    · split at hCovMem <;> try simp only [List.not_mem_nil] at hCovMem
      · rename_i d ss hCov; split at hCovMem <;> try simp only [List.not_mem_nil] at hCovMem
        rename_i L R hget; simp only [List.mem_singleton] at hCovMem
        exact ⟨_, hCovMem, hCover hsf hk ho hOutS hfbo hOb' hObS (Or.inl ⟨ss, hCov, rfl⟩) hget⟩
      · rename_i d ranges hCov; split at hCovMem <;> try simp only [List.not_mem_nil] at hCovMem
        rename_i L R hget; simp only [List.mem_singleton] at hCovMem
        exact ⟨_, hCovMem, hCover hsf hk ho hOutS hfbo hOb' hObS (Or.inr hCov) hget⟩
    · obtain ⟨sinp, hsinp, hsm⟩ := List.mem_flatMap.mp hSrcMem; split at hsm
      · rename_i hIn; simp only [List.mem_singleton] at hsm; exact ⟨_, hsm, hSrcExt hsf hk ho hOutS hfbo hOb' hObS hsinp (hSpec ▸ hIn)⟩
      · exact doConst (outBoxes := [obRoot]) (by simp [ho, hOb', bind, Option.bind, pure]) hsinp hsm
  · rename_i copyOp o hk ho; obtain ⟨_, obRoot, _, hOb', hObS⟩ := mkOut (o := o) (by simp [ho])
    split at hsF <;> try simp only [List.not_mem_nil] at hsF
    rename_i srcInp padInp hInps; split at hsF <;> try simp only [List.not_mem_nil] at hsF
    rename_i hIn; simp only [hOb', Option.getD_some, List.mem_singleton] at hsF; exact ⟨_, hsF, hPadExt hsf hk ho hInps hOb' hObS (hSpec ▸ hIn)⟩
  · split at hsF <;> try simp only [List.not_mem_nil] at hsF
    rename_i outBoxes hOB; obtain ⟨sinp, hsinp, hsm⟩ := List.mem_flatMap.mp hsF; exact doConst hOB hsinp hsm

private theorem extCopyCoverChecks_pure :
    ∀ s ∈ extCopyCoverChecks ap, ∃ c, s = .check c ∧ isPureExpr c = true := fun _ hs =>
  mem_extCopyCoverChecks_elim ha
    (fun hsf hk ho hOut _ _ hObS hCov hget => by
      have hIvS := hObS _ (List.mem_of_getElem? hget); simp only [Expr.or, isPureExpr, Bool.and_eq_true]
      exact ⟨isPureExpr_boxIsEmptyExpr (boxSafe_true_of_scope hObS), isPureExpr_finiteIntervalCoverCheck (hIvS.1 _ rfl).1 (hIvS.2 _ rfl).1
        fun p hp => let h := extCover_ivs_safe ha hsf hk ho hOut hCov p hp; ⟨h.1.1, h.2.1⟩⟩)
    (fun {_ _ _ _ obRoot _} hsf _ _ _ _ _ hObS hsinp _ => by
      have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (outBoxes := [obRoot]) (by simp [hObS]))
      simp [Expr.or, Expr.and, Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList, isPureExpr_boxIsEmptyExpr hRawS, isPureExpr_boxCoveredByExtBufExpr _ hRawS])
    (fun {_ _ _ obRoot srcInp _} hsf _ _ hInps _ hObS _ => by
      have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf (sinp := srcInp) (outBoxes := [obRoot]) (by simp [hInps]) (by simp [hObS]))
      simp [Expr.or, Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList, isPureExpr_boxIsEmptyExpr hRawS])
    (fun hsf hOB hsinp _ _ => by
      have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (rootOutBoxes_safe ha hsf hOB))
      simp [Expr.or, isPureExpr, isPureExpr_boxIsEmptyExpr hRawS, isPureExpr_boxCoveredByConstBufExpr _ hRawS]) hs

end AnalyzedCheckHelpers

private structure RootCheckEnv where
  spec : PipelineSpec
  ap : AnalyzedPipeline
  ha : AnalyzedValid spec ap
  fnEnv : PureExprEnv
  rootEnv : Env
  sanEnv : Env
  env : Env
  inBufs : List BufferVal
  outBufs : List BufferVal
  hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv
  hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v
  hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal), spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib
  hOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal), spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob
  hOutRank : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
    spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob → ob.rank = b.dims.length

private theorem RootCheckEnv.extOut_evalPureBox (rc : RootCheckEnv) {sf : SanitizedFunc} (hsf : sf ∈ rc.ap.sanFuncs)
    {o : FuncOutput} (ho : o ∈ sf.orig.outputs) (hOut : o.buffer ∈ rc.spec.outputs)
    {obRoot : BoxExpr} (hOb : rc.ap.scopeBoundsAt 0 o.buffer = some obRoot)
    {j : Nat} {ob : BufferVal} (hj : rc.spec.outputs[j]? = some o.buffer) (hob : rc.outBufs[j]? = some ob) :
    ∃ bo, rc.spec.findBuffer? o.buffer = some bo ∧ ob.rank = bo.dims.length ∧ obRoot.length = bo.dims.length ∧
      evalPureBox rc.fnEnv rc.env obRoot = .ok ((List.range bo.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max)) := by
  obtain ⟨bo, hfbo, _⟩ := rc.ha.resolved_valid.funcs_outputs_valid sf.orig (rc.ha.sanFuncs_props sf hsf).orig_mem o ho
  obtain ⟨box, hbox, hEvalOut⟩ := rc.ha.rootBounds_extOut o.buffer hOut bo hfbo; cases Option.some.inj (hOb.symm.trans hbox)
  have hEvEnv := (evalPureBox_agreeOn_scope (rootScopeBounds_safe rc.ha hsf ho hOb) rc.hAg0).trans (hEvalOut rc.hSan (rc.hOutLk j o.buffer ob hj hob))
  exact ⟨bo, hfbo, rc.hOutRank j o.buffer bo ob hj hfbo hob, by simpa using (evalPureBox_getElem?_ok hEvEnv).1.symm, hEvEnv⟩

private theorem rootExtOut_endpoints_eval {fnEnv : PureExprEnv} {env : Env} {st : RuntimeState}
    {P : Var → Prop} {obRoot : BoxExpr} {ob : BufferVal} {n d : Nat} {L R : Expr} (hObS : BoxSafe P obRoot)
    (hEvOb : evalPureBox fnEnv env obRoot = .ok ((List.range n).map fun k => (some (ob.dim k).min, some (ob.dim k).max)))
    (hGetD : obRoot[d]? = some ⟨some L, some R⟩) (hdLt : d < n) :
    evalExpr fnEnv (fun _ => true) env st L = .ok (.int (ob.dim d).min, st) ∧
    evalExpr fnEnv (fun _ => true) env st R = .ok (.int (ob.dim d).max, st) := by
  have hIvS := hObS _ (List.mem_of_getElem? hGetD)
  obtain ⟨oiD, hGetE, hEvIvD⟩ := (evalPureBox_getElem?_ok hEvOb).2 d _ hGetD
  simp only [List.getElem?_map, List.getElem?_range hdLt, Option.map_some, Option.some.injEq] at hGetE; subst oiD
  obtain ⟨hPL, hPR⟩ := (evalPureInterval_iff fnEnv env ⟨some L, some R⟩ _ _).mp hEvIvD
  exact ⟨evalExpr_of_evalPureInt (hIvS.1 L rfl).1 hPL, evalExpr_of_evalPureInt (hIvS.2 R rfl).1 hPR⟩

private theorem rootExtOut_boxIsEmpty_iff {fnEnv : PureExprEnv} {env : Env} {st : RuntimeState}
    {obRoot : BoxExpr} {ob : BufferVal} {n : Nat} (hObS : BoxSafe (fun _ => True) obRoot) (hRank : ob.rank = n)
    (hEvOb : evalPureBox fnEnv env obRoot = .ok ((List.range n).map fun k => (some (ob.dim k).min, some (ob.dim k).max))) :
    ∃ bEmp : Bool, evalExpr fnEnv (fun _ => true) env st (boxIsEmptyExpr obRoot) = .ok (.int (ofBool bEmp), st) ∧ (bEmp = false ↔ ob.isEmpty = false) := by
  obtain ⟨bEmp, hEmpEv, hEmpIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st) hObS hEvOb
  refine ⟨bEmp, hEmpEv, ⟨fun hbF => (bufferVal_isEmpty_false_iff ob).mpr fun k hkR => by
      by_contra hlt; push Not at hlt
      exact Bool.noConfusion (hbF.symm.trans (hEmpIff.mpr ⟨k, _, _, by rw [List.getElem?_map, List.getElem?_range (by omega)]; rfl, hlt⟩)),
    fun hNE => Bool.eq_false_iff.mpr fun hT => by
      obtain ⟨d, _, _, hGetE, hlt⟩ := hEmpIff.mp hT
      simp only [List.getElem?_map, Option.map_eq_some_iff, List.getElem?_eq_some_iff, List.length_range, List.getElem_range] at hGetE
      obtain ⟨_, ⟨hdB, rfl⟩, hEq⟩ := hGetE; cases hEq; have := (bufferVal_isEmpty_false_iff ob).mp hNE d (by omega); omega⟩⟩

private theorem bufferAt_ne_zero_sound {fnEnv : PureExprEnv} {env : Env} {st : RuntimeState}
    {v : Var} {ib : BufferVal} {vNN : RuntimeVal} (hLk : env.lookupBuf v = some ib)
    (hNN : evalExpr fnEnv (fun _ => true) env st (.ne (.bufferAt v []) (.const 0)) = .ok (vNN, st))
    (htNN : vNN.isTruthy = true) : ib.isNull = false := by
  rw [evalExpr_bufferAt_ne_zero hLk, Except.ok.injEq, Prod.mk.injEq] at hNN
  simpa [← hNN.1, evalExpr_ofBool_truthy] using htNN

section RootCheckSoundHelpers
variable {st : RuntimeState}

private theorem RootCheckEnv.boxEmptyOr_sound (rc : RootCheckEnv) {rawIn : BoxExpr} {rhs : Expr} {v : RuntimeVal}
    (hRawS : BoxSafe (OkVarAtScope rc.spec rc.ap.resolved rc.ap.sanitizer 0) rawIn) (hRhsP : isPureExpr rhs = true)
    (hvEv : evalExpr rc.fnEnv (fun _ => true) rc.env st (.or (boxIsEmptyExpr rawIn) rhs) = .ok (v, st)) (htr : v.isTruthy = true) :
    (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval rc.fnEnv rc.sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
    ∃ vR, evalExpr rc.fnEnv (fun _ => true) rc.env st rhs = .ok (vR, st) ∧ vR.isTruthy = true := by
  obtain ⟨_, vEmp, vR, hEmp, hREv, hDisj⟩ := evalExpr_or_truthy_inv (isPureExpr_boxIsEmptyExpr (boxSafe_true_of_scope hRawS)) hRhsP hvEv htr
  refine hDisj.imp (fun htEmp => ?_) (fun htR => ⟨vR, hREv, htR⟩)
  obtain ⟨_, d, iv, lo, hi, hget, hEvIv, hlt⟩ := evalExpr_boxIsEmptyExpr_truthy_inv (boxSafe_true_of_scope hRawS) hEmp htEmp
  exact ⟨d, iv, lo, hi, hget, evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) rc.hAg0 ▸ hEvIv, hlt⟩

private theorem RootCheckEnv.boxEmptyOrConstCovered_sound (rc : RootCheckEnv) {cb : ConstBuffer} {rawIn : BoxExpr} {v : RuntimeVal}
    (hRawS : BoxSafe (OkVarAtScope rc.spec rc.ap.resolved rc.ap.sanitizer 0) rawIn)
    (hvEv : evalExpr rc.fnEnv (fun _ => true) rc.env st (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn)) = .ok (v, st))
    (htr : v.isTruthy = true) :
    (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval rc.fnEnv rc.sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
    (∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv → (cb.dim d).stride = 0 ∨
      ∃ lo hi, evalPureInterval rc.fnEnv rc.sanEnv iv = .ok (some lo, some hi) ∧ (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max) :=
  (rc.boxEmptyOr_sound hRawS (isPureExpr_boxCoveredByConstBufExpr cb (boxSafe_true_of_scope hRawS)) hvEv htr).imp_right fun ⟨_, hCovEv, htCov⟩ =>
    fun d iv hget => ((evalExpr_boxCoveredByConstBufExpr_truthy_inv cb (boxSafe_true_of_scope hRawS) hCovEv htCov).2 d iv hget).imp_right
      fun ⟨lo, hi, hEvIv, h1, h2⟩ => ⟨lo, hi, evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) rc.hAg0 ▸ hEvIv, h1, h2⟩

private theorem RootCheckEnv.extCopy_coverCheck_sound (rc : RootCheckEnv) {sf : SanitizedFunc} (hsf : sf ∈ rc.ap.sanFuncs)
    {copyOp : Option CopyOpId} {o : FuncOutput} {obRoot : BoxExpr} {d : Nat} {L R : Expr} {ivs : List (Expr × Expr)}
    (hk : sf.orig.kind = .copy copyOp false) (ho : sf.orig.outputs = [o]) (hOut : o.buffer ∈ rc.spec.outputs)
    (hCov : ExtCoverIvs sf.extCover? d ivs) (hOb : rc.ap.scopeBoundsAt 0 o.buffer = some obRoot) (hGetD : obRoot[d]? = some ⟨some L, some R⟩)
    {j : Nat} {ob : BufferVal} (hj : rc.spec.outputs[j]? = some o.buffer) (hob : rc.outBufs[j]? = some ob) (hNE : ob.isEmpty = false) {v : RuntimeVal}
    (hvEv : evalExpr rc.fnEnv (fun _ => true) rc.env st (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ivs)) = .ok (v, st))
    (htr : v.isTruthy = true) :
    ∃ evalIvs : List (Int × Int), ivs.length = evalIvs.length ∧
      (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
        evalPureInt rc.fnEnv rc.sanEnv p.1 = .ok q.1 ∧ evalPureInt rc.fnEnv rc.sanEnv p.2 = .ok q.2) ∧
      ∀ x : Int, (ob.dim d).min ≤ x → x ≤ (ob.dim d).max → ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2 := by
  have hObS := rootScopeBounds_safe rc.ha hsf (by simp [ho]) hOb; have hObST := boxSafe_true_of_scope hObS
  have hIvS := hObS _ (List.mem_of_getElem? hGetD); have hIvsS := extCover_ivs_safe rc.ha hsf hk ho hOut hCov
  have hIvsP : ∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true := fun p hp => ⟨(hIvsS p hp).1.1, (hIvsS p hp).2.1⟩
  obtain ⟨_, _, _, hEmp, hCovEv, hDisj⟩ := evalExpr_or_truthy_inv
    (isPureExpr_boxIsEmptyExpr hObST) (isPureExpr_finiteIntervalCoverCheck (hIvS.1 L rfl).1 (hIvS.2 R rfl).1 hIvsP) hvEv htr
  obtain ⟨_, _, hRank, hLenR, hEvOb⟩ := rc.extOut_evalPureBox hsf (by simp [ho]) hOut hOb hj hob
  obtain ⟨_, hEmpEv, hEmpIff⟩ := rootExtOut_boxIsEmpty_iff (st := st) hObST hRank hEvOb
  rw [hEmpEv, Except.ok.injEq, Prod.mk.injEq] at hEmp
  have htrCov := hDisj.resolve_left (by rw [← hEmp.1, hEmpIff.mpr hNE, evalExpr_ofBool_truthy]; simp)
  obtain ⟨hLEv, hREv⟩ := rootExtOut_endpoints_eval (st := st) hObS hEvOb hGetD (by have := (List.getElem?_eq_some_iff.mp hGetD).1; omega)
  obtain ⟨_, evalIvs, hLenI, hEvI, hCovPts⟩ := evalExpr_finiteIntervalCoverCheck_truthy_inv (hIvS.1 L rfl).1 (hIvS.2 R rfl).1 hLEv hREv hIvsP hCovEv htrCov
  refine ⟨evalIvs, hLenI, fun i p q hp hq => ?_, hCovPts⟩
  have hpS := hIvsS p (List.mem_of_getElem? hp)
  rw [← evalPureInt_agreeOn_scope hpS.1 rc.hAg0, ← evalPureInt_agreeOn_scope hpS.2 rc.hAg0]; exact hEvI i p q hp hq

end RootCheckSoundHelpers

theorem emitExtCopyCoverChecks_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {rtEnv : RuntimeOpEnv} {rootEnv sanEnv env : Env}
    {inBufs outBufs : List BufferVal} {body : Stmt} {st st' : RuntimeState}
    (hSan : ap.sanitizer.EnvSoundAt rtEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
    (hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib)
    (hOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob)
    (hOutRank : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
      spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob →
      ob.rank = b.dims.length)
    (hEval : EvalStmt rtEnv env st (emitExtCopyCoverChecks ap body) (.ok st')) :
    RootChecksOk ap rtEnv.exprFns sanEnv inBufs outBufs ∧
    EvalStmt rtEnv env st body (.ok st') := by
  have hv := ha.resolved_valid; have hSpec := ha.spec_eq
  let rc : RootCheckEnv := { spec, ap, ha, fnEnv := rtEnv.exprFns, rootEnv, sanEnv, env, inBufs, outBufs, hSan, hAg0, hInLk, hOutLk, hOutRank }
  have ⟨hAllChecks, hBody⟩ : (∀ c, Stmt.check c ∈ extCopyCoverChecks ap →
      ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true) ∧ EvalStmt rtEnv env st body (.ok st') := by
    rw [emitExtCopyCoverChecks_eq] at hEval; split at hEval
    · rename_i hEmp; exact ⟨fun _ hc => by simp [List.isEmpty_iff.mp hEmp] at hc, hEval⟩
    · obtain ⟨_, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
      obtain ⟨rfl, hAll⟩ := evalStmts_checks_sound (extCopyCoverChecks_pure ha) hChks; exact ⟨hAll, hBody⟩
  have chk : ∀ {sf} c, sf ∈ ap.sanFuncs → Stmt.check c ∈ extCopyCoverPerFunc ap sf →
      ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true := fun c hsf hm => hAllChecks c (List.mem_flatMap.mpr ⟨_, hsf, hm⟩)
  have mkRawS : ∀ {sf o obRoot sinp}, sf ∈ ap.sanFuncs → o ∈ sf.orig.outputs → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      sinp ∈ sf.inputs → BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) (computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]) :=
    fun hsf ho hOb hsinp => computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (by simp [rootScopeBounds_safe ha hsf ho hOb])
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, hBody⟩
  · intro sf hsf copyOp o d sliceExprs hk ho hOut hCov obRoot L R hOb hGetD j ob hj hob hNE
    obtain ⟨v, hvEv, htr⟩ := chk (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R (sliceExprs.map fun e => (e, e)))) hsf (by simp [extCopyCoverPerFunc, hk, ho, hOut, hOb, hCov, hGetD])
    obtain ⟨evalIvs, hLenI, hEvI, hCovPts⟩ := rc.extCopy_coverCheck_sound hsf hk ho (show o.buffer ∈ spec.outputs from hSpec ▸ hOut) (Or.inl ⟨sliceExprs, hCov, rfl⟩) hOb hGetD (show spec.outputs[j]? = some o.buffer from hSpec ▸ hj) hob hNE hvEv htr
    refine ⟨evalIvs.map Prod.fst, by simp [← hLenI], fun i e val hi hval => ?_, fun x hx1 hx2 => ?_⟩
    · have hiLt : i < evalIvs.length := by have := (List.getElem?_eq_some_iff.mp hval).1; simpa using this
      rw [List.getElem?_map, List.getElem?_eq_getElem hiLt, Option.map_some, Option.some.injEq] at hval; subst val
      exact (hEvI i (e, e) evalIvs[i] (by rw [List.getElem?_map, hi]; rfl) (List.getElem?_eq_getElem hiLt)).1
    · obtain ⟨q, hqMem, hq1, hq2⟩ := hCovPts x hx1 hx2; obtain ⟨k, hkI, hgk⟩ := List.getElem_of_mem hqMem
      obtain ⟨h1, h2⟩ := hEvI k _ q (by rw [List.getElem?_map, List.getElem?_eq_getElem (by simp at hLenI; omega)]; rfl) (by rw [List.getElem?_eq_getElem hkI, hgk])
      rw [h1, Except.ok.injEq] at h2; exact (show q.1 = x by omega) ▸ List.mem_map.mpr ⟨q, hqMem, rfl⟩
  · intro sf hsf copyOp o d ranges hk ho hOut hCov obRoot L R hOb hGetD j ob hj hob hNE
    obtain ⟨v, hvEv, htr⟩ := chk (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ranges)) hsf (by simp [extCopyCoverPerFunc, hk, ho, hOut, hOb, hCov, hGetD])
    exact rc.extCopy_coverCheck_sound hsf hk ho (show o.buffer ∈ spec.outputs from hSpec ▸ hOut) (Or.inr hCov) hOb hGetD (show spec.outputs[j]? = some o.buffer from hSpec ▸ hj) hob hNE hvEv htr
  · intro sf hsf copyOp o obRoot hk ho hOut hOb sinp hsinp i ib hi hib
    have hInMem : sinp.orig.buffer ∈ ap.spec.inputs := List.mem_of_getElem? hi
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]; have hRawS := mkRawS hsf (by simp [ho]) hOb hsinp; have hRawST := boxSafe_true_of_scope hRawS
    obtain ⟨v, hvEv, htr⟩ := chk (.or (boxIsEmptyExpr rawIn) (.and (.ne (.bufferAt sinp.orig.buffer []) (.const 0)) (boxCoveredByExtBufExpr sinp.orig.buffer rawIn))) hsf
      (by simp only [extCopyCoverPerFunc, hk, ho, hOut, ↓reduceIte, hOb, Option.getD_some, List.mem_append]; exact Or.inr (List.mem_flatMap.mpr ⟨sinp, hsinp, by simp [hInMem, rawIn]⟩))
    have hRawBnd : isBoundedBox rawIn = true := by
      obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hsinp; have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).inputs_len; omega
      have hEq := ((ha.sanFuncs_props sf hsf).inputProps k sinp sf.orig.inputs[k] (by rw [List.getElem?_eq_getElem hk', hgk]) (List.getElem?_eq_getElem hkO)).orig_eq
      obtain ⟨inBuf, hfin, _⟩ := hv.funcs_inputs_valid sf.orig (ha.sanFuncs_props sf hsf).orig_mem sinp.orig (hEq ▸ List.getElem_mem hkO)
      exact (((ha.rootBounds_covers_inputs sf hsf [obRoot] (by simp [ho, hOb, bind, Option.bind, pure])).1 sinp hsinp inBuf hfin).2 copyOp o hk ho (hSpec ▸ hOut)).2
    have hLk := hInLk i sinp.orig.buffer ib (hSpec ▸ hi) hib
    exact (rc.boxEmptyOr_sound hRawS (by simp only [Expr.and, isPureExpr, Bool.and_eq_true]; exact ⟨rfl, isPureExpr_boxCoveredByExtBufExpr _ hRawST⟩) hvEv htr).imp_right fun ⟨_, hCovEv, htCov⟩ => by
      obtain ⟨_, _, _, hNN, hBox, htNN, htBox⟩ := evalExpr_and_truthy_inv (by simp [Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList]) (isPureExpr_boxCoveredByExtBufExpr _ hRawST) hCovEv htCov
      exact ⟨bufferAt_ne_zero_sound hLk hNN htNN, fun d iv hget => ((evalExpr_boxCoveredByExtBufExpr_truthy_inv hLk hRawST hRawBnd hBox htBox).2 d iv hget).imp_right
        fun ⟨lo, hi, hEvIv, h1, h2⟩ => ⟨lo, hi, evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0 ▸ hEvIv, h1, h2⟩⟩
  · intro sf hsf copyOp o obRoot hk ho hOut hOb sinp hsinp b cb hfb hcb
    have hNotIn : sinp.orig.buffer ∉ ap.spec.inputs := fun hIn => by
      obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid sinp.orig.buffer (hSpec ▸ hIn); rw [hSpec] at hfb; cases Option.some.inj (hfb.symm.trans hfb'); simp [hcb] at hnc'
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
    obtain ⟨v, hvEv, htr⟩ := chk (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn)) hsf
      (by simp only [extCopyCoverPerFunc, hk, ho, hOut, ↓reduceIte, hOb, Option.getD_some, List.mem_append]; exact Or.inr (List.mem_flatMap.mpr ⟨sinp, hsinp, by simp [hNotIn, hfb, hcb, rawIn]⟩))
    exact rc.boxEmptyOrConstCovered_sound (mkRawS hsf (by simp [ho]) hOb hsinp) hvEv htr
  · intro sf hsf copyOp o obRoot srcInp padInp hk ho hInps hOb i ib hi hib
    have hInMem : srcInp.orig.buffer ∈ ap.spec.inputs := List.mem_of_getElem? hi
    let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot]
    obtain ⟨v, hvEv, htr⟩ := chk (.or (boxIsEmptyExpr rawIn) (.ne (.bufferAt srcInp.orig.buffer []) (.const 0))) hsf (by simp [extCopyCoverPerFunc, hk, ho, hInps, hInMem, hOb, rawIn])
    exact (rc.boxEmptyOr_sound (mkRawS hsf (by simp [ho]) hOb (by simp [hInps])) (by simp [Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList]) hvEv htr).imp_right
      fun ⟨_, hNN, htNN⟩ => bufferAt_ne_zero_sound (hInLk i srcInp.orig.buffer ib (hSpec ▸ hi) hib) hNN htNN
  · intro sf hsf opId origS attrs outBoxes hk hOB sinp hsinp b cb hfb hcb
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
    obtain ⟨v, hvEv, htr⟩ := chk (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn)) hsf (by simp only [extCopyCoverPerFunc, hk, hOB]; exact List.mem_flatMap.mpr ⟨sinp, hsinp, by simp [hfb, hcb, rawIn]⟩)
    exact rc.boxEmptyOrConstCovered_sound (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (rootOutBoxes_safe ha hsf hOB)) hvEv htr

theorem coordInOptBox_iff (box : List (Option Int × Option Int)) (c : Coord) :
    MathBuf.coordInOptBox box c = true ↔ MathBuf.CoordInOptBox box c := by
  unfold MathBuf.coordInOptBox MathBuf.CoordInOptBox; rw [List.all_eq_true]
  refine ⟨fun hAll d lo? hi? hd => ?_, fun hP ⟨⟨lo?, hi?⟩, idx⟩ hp => ?_⟩
  · have hdLt := (List.getElem?_eq_some_iff.mp hd).1
    have hEq : box[d] = (lo?, hi?) := Option.some.inj ((List.getElem?_eq_getElem hdLt).symm.trans hd)
    have hD := hAll ((lo?, hi?), d) (List.mem_iff_getElem.mpr ⟨d, by simp [hdLt], by rw [List.getElem_zipIdx]; simp [hEq]⟩)
    simp_bool at hD; exact ⟨fun lo hlo => by rw [hlo] at hD; simpa using hD.1, fun hi hhi => by rw [hhi] at hD; simpa using hD.2⟩
  · obtain ⟨d, hd, hgp⟩ := List.getElem_of_mem hp; have hdLt : d < box.length := by simpa using hd
    rw [List.getElem_zipIdx] at hgp; simp only [Nat.zero_add, Prod.mk.injEq] at hgp; rcases hgp with ⟨hEq, rfl⟩
    obtain ⟨hLo, hHi⟩ := hP d lo? hi? (by rw [List.getElem?_eq_getElem hdLt, hEq])
    simp_bool; exact ⟨by cases lo? with | none => simp | some v => simpa using hLo v rfl, by cases hi? with | none => simp | some v => simpa using hHi v rfl⟩

/-! ### Per-Check Completeness Context & Helpers -/

private structure CompleteCheckCtx where
  opEnv : OpEnv
  rc : RootCheckEnv
  hFnEq : rc.fnEnv = opEnv.exprFns
  hRun : analyzePipeline rc.spec rc.ap.resolved = .ok rc.ap
  valMap : Var → Option MathBuf
  outMathBufs : List MathBuf
  reqBox : Var → Box
  st : RuntimeState
  hInLen : rc.inBufs.length = rc.spec.inputs.length
  hOutLen : rc.outBufs.length = rc.spec.outputs.length
  hOutMBLen : outMathBufs.length = rc.spec.outputs.length
  hReq : ReqBoxValid opEnv.exprFns rc.spec rc.rootEnv reqBox
  hValMap : ValMapValid opEnv rc.spec rc.rootEnv rc.inBufs st.heap valMap
  hOutAgree : ∀ (j : Nat) (v : Var) (ob : BufferVal) (om : MathBuf),
    rc.spec.outputs[j]? = some v → rc.outBufs[j]? = some ob → outMathBufs[j]? = some om → ∃ mb, valMap v = some mb ∧ MathBuf.AgreeOnDomain ob.dims mb om
  hInCov : ∀ (i : Nat) (v : Var) (ib : BufferVal), rc.spec.inputs[i]? = some v → rc.inBufs[i]? = some ib →
    ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv → BufferCoversOptInterval ib d (some iv.min, some iv.max)
  hConstCov : ∀ (bExpr : BufferExpr) (cb : ConstBuffer), bExpr ∈ rc.spec.buffers → bExpr.constant = some cb →
    ∀ (d : Nat) (iv : Interval), (reqBox bExpr.sym)[d]? = some iv → BufferCoversOptInterval (BufferVal.ofConst cb) d (some iv.min, some iv.max)
  hDef : ∀ (bExpr : BufferExpr), bExpr ∈ rc.spec.buffers → ∃ mb, valMap bExpr.sym = some mb ∧
    ∀ c : Coord, Box.ContainsCoord (reqBox bExpr.sym) c → mb.ContainsCoord c ∧ (mb.data c).isSome
  hOutDef : ∀ (j : Nat) (ob : BufferVal) (om : MathBuf), rc.outBufs[j]? = some ob → outMathBufs[j]? = some om →
    ∀ c : Coord, ob.ContainsCoord c → (om.data c).isSome
  hCopyPure : ∀ f ∈ rc.spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded → ∀ inp ∈ f.inputs,
    (∃ b, evalPureBox opEnv.exprFns rc.rootEnv inp.outputCrop = .ok b) ∧
    (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt opEnv.exprFns rc.rootEnv e = .ok v)

private theorem optInterval_covered_of_sub_reqBox {eRaw : List (Option Int × Option Int)} {reqB : Box} {buf : BufferVal}
    (hNoEmp : ∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo)
    (hSub : ∀ (d : Nat) (oi : Option Int × Option Int) (civ : Interval), eRaw[d]? = some oi → reqB[d]? = some civ → OptIntervalSubset oi (some civ.min, some civ.max))
    (hCov : ∀ (d : Nat) (civ : Interval), reqB[d]? = some civ → BufferCoversOptInterval buf d (some civ.min, some civ.max))
    {d : Nat} {oi : Option Int × Option Int} {civ : Interval} (hGetD : eRaw[d]? = some oi) (hGetC : reqB[d]? = some civ) :
    (buf.dim d).stride = 0 ∨ ((∃ loA, oi.1 = some loA ∧ (buf.dim d).min ≤ loA) ∧ (∃ hiA, oi.2 = some hiA ∧ hiA ≤ (buf.dim d).max)) := by
  rcases oi with ⟨a, b⟩
  rcases hSub d (a, b) civ hGetD hGetC with ⟨lo, hi, rfl, rfl, hlt⟩ | ⟨hLoS, hHiS⟩
  · exact absurd hlt (hNoEmp d lo hi hGetD)
  · obtain ⟨loA, rfl, hle1⟩ := hLoS civ.min rfl; obtain ⟨hiA, rfl, hle2⟩ := hHiS civ.max rfl
    have := hNoEmp d loA hiA hGetD
    rcases hCov d civ hGetC with ⟨_, _, h1, h2, hlt⟩ | hStr0 | ⟨hCovLo, hCovHi⟩
    · cases h1; cases h2; omega
    · exact Or.inl hStr0
    · exact Or.inr ⟨⟨loA, rfl, Int.le_trans (hCovLo civ.min rfl) hle1⟩, ⟨hiA, rfl, Int.le_trans hle2 (hCovHi civ.max rfl)⟩⟩

private theorem CompleteCheckCtx.rawIn_eval_sub_reqBox (ctx : CompleteCheckCtx)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.rc.ap.sanFuncs) {outBoxes : List BoxExpr}
    (hOB : sf.orig.outputs.mapM (fun o => ctx.rc.ap.scopeBoundsAt 0 o.buffer) = some outBoxes)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) :
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
    ∃ eRaw, evalPureBox ctx.opEnv.exprFns ctx.rc.env rawIn = .ok eRaw ∧
      eRaw.length = sinp.bounds.length ∧ eRaw.length ≤ (ctx.reqBox sinp.orig.buffer).length ∧
      ∀ (d : Nat) (oi : Option Int × Option Int) (civ : Interval),
        eRaw[d]? = some oi → (ctx.reqBox sinp.orig.buffer)[d]? = some civ → OptIntervalSubset oi (some civ.min, some civ.max) := by
  have ha := ctx.rc.ha; have hv := ha.resolved_valid
  have hRawMono := (analyze_mono_reqBox hv ctx.hRun (ctx.hFnEq ▸ ctx.rc.hSan) (fun v hvOut => by
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut; have hjB : j < ctx.rc.outBufs.length := by have := ctx.hOutLen; omega
    exact ⟨ctx.rc.outBufs[j]'hjB, ctx.rc.hOutLk j v _ (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩) ctx.hReq).2.2.1
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).inputs_len; omega
  have hIP := (ha.sanFuncs_props sf hsf).inputProps k sinp sf.orig.inputs[k] (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
  obtain ⟨inBuf, hfin, hLeLen, _⟩ := hv.funcs_inputs_valid sf.orig (ha.sanFuncs_props sf hsf).orig_mem sf.orig.inputs[k] (List.getElem_mem hkO)
  have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfin
  have hReqLen : (ctx.reqBox sinp.orig.buffer).length = inBuf.dims.length := by rw [hIP.orig_eq, ← hInBufMem.2]; exact ctx.hReq.1 inBuf hInBufMem.1
  have hRawLen : (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes).length = sinp.bounds.length := by simp [computeInputBounds, SanitizedFuncInput.toFuncInput]
  obtain ⟨eRaw, hEvSan⟩ : ∃ eRaw, evalPureBox ctx.opEnv.exprFns ctx.rc.sanEnv (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) = .ok eRaw := by
    apply evalPureBox_of_getElem?_ok; intro d siv hget
    have hdLt : d < (ctx.reqBox sinp.orig.buffer).length := by have := (List.getElem?_eq_some_iff.mp hget).1; have := hIP.bounds_len; omega
    obtain ⟨oi, hEv, _⟩ := hRawMono sf hsf outBoxes hOB sinp hsinp d siv _ hget (List.getElem?_eq_getElem hdLt); exact ⟨oi, hEv⟩
  obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvSan
  refine ⟨eRaw, (evalPureBox_agreeOn_scope (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (rootOutBoxes_safe ha hsf hOB)) ctx.rc.hAg0).trans hEvSan,
    by omega, by have := hIP.bounds_len; omega, fun d oi civ hGetE hGetC => ?_⟩
  have hdLt : d < (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes).length := by have := (List.getElem?_eq_some_iff.mp hGetE).1; omega
  obtain ⟨oi', hGetE', hEvIv'⟩ := hMapE d _ (List.getElem?_eq_getElem hdLt); cases Option.some.inj (hGetE.symm.trans hGetE')
  obtain ⟨oi'', hEvIv'', hSub⟩ := hRawMono sf hsf outBoxes hOB sinp hsinp d _ civ (List.getElem?_eq_getElem hdLt) hGetC
  cases Except.ok.inj (hEvIv'.symm.trans hEvIv''); exact hSub

private theorem boxEmptyOr_complete {fnEnv : PureExprEnv} {env : Env} {st : RuntimeState}
    {rawIn : BoxExpr} {eRaw : List (Option Int × Option Int)} {rhs : Expr} {bRhs : Bool}
    (hRawS : BoxSafe (fun _ => True) rawIn) (hEvRaw : evalPureBox fnEnv env rawIn = .ok eRaw)
    (hRhsEv : evalExpr fnEnv (fun _ => true) env st rhs = .ok (.int (ofBool bRhs), st))
    (hWhenNE : (∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo) → bRhs = true) :
    ∃ val : RuntimeVal, evalExpr fnEnv (fun _ => true) env st (.or (boxIsEmptyExpr rawIn) rhs) = .ok (val, st) ∧ val.isTruthy = true := by
  obtain ⟨bEmpR, hEmpREv, hEmpRIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st) hRawS hEvRaw
  refine ⟨_, evalExpr_or_bool hEmpREv hRhsEv, ?_⟩
  cases hbE : bEmpR with
  | true => simp [evalExpr_ofBool_truthy]
  | false => simp [hWhenNE (fun d lo hi hget hlt => by have := hEmpRIff.mpr ⟨d, lo, hi, hget, hlt⟩; rw [hbE] at this; cases this), evalExpr_ofBool_truthy]

private theorem CompleteCheckCtx.extCopy_cover_from_perIdx (ctx : CompleteCheckCtx)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.rc.ap.sanFuncs) {copyOp : Option CopyOpId} {o : FuncOutput} {bo : BufferExpr} {obRoot : BoxExpr}
    {d : Nat} {L R : Expr} {ivs : List (Expr × Expr)}
    (hk : sf.orig.kind = .copy copyOp false) (ho : sf.orig.outputs = [o]) (hOut : o.buffer ∈ ctx.rc.spec.outputs)
    (hfbo : ctx.rc.spec.findBuffer? o.buffer = some bo) (hOb : ctx.rc.ap.scopeBoundsAt 0 o.buffer = some obRoot)
    (hObS : BoxSafe (OkVarAtScope ctx.rc.spec ctx.rc.ap.resolved ctx.rc.ap.sanitizer 0) obRoot)
    (hGetD : obRoot[d]? = some ⟨some L, some R⟩) (hdLt : d < bo.dims.length) (hLenI : ivs.length = sf.orig.inputs.length)
    (hPerIdx : ∀ (k : Nat) (hk' : k < ivs.length), ∃ q : Int × Int,
      evalExpr ctx.opEnv.exprFns (fun _ => true) ctx.rc.env ctx.st (ivs[k]'hk').1 = .ok (.int q.1, ctx.st) ∧
      evalExpr ctx.opEnv.exprFns (fun _ => true) ctx.rc.env ctx.st (ivs[k]'hk').2 = .ok (.int q.2, ctx.st) ∧
      ∀ (inp : FuncInput) (srcMB : MathBuf) (c : Coord), sf.orig.inputs[k]? = some inp →
        (evalCopyInputAt ctx.opEnv.exprFns ctx.rc.rootEnv o inp srcMB none c).isSome = true → q.1 ≤ c.getD d 0 ∧ c.getD d 0 ≤ q.2) :
    ∃ val : RuntimeVal, evalExpr ctx.opEnv.exprFns (fun _ => true) ctx.rc.env ctx.st
      (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ivs)) = .ok (val, ctx.st) ∧ val.isTruthy = true := by
  obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
  have hj' : ctx.rc.spec.outputs[j]? = some o.buffer := by rw [List.getElem?_eq_getElem hj, hgj]
  have hjB : j < ctx.rc.outBufs.length := by have := ctx.hOutLen; omega
  have hjM : j < ctx.outMathBufs.length := by have := ctx.hOutMBLen; omega
  obtain ⟨bo', hfbo', hRank, _, hEvOb⟩ := ctx.rc.extOut_evalPureBox hsf (by simp [ho]) hOut hOb hj' (List.getElem?_eq_getElem hjB)
  cases Option.some.inj (hfbo.symm.trans hfbo'); rw [ctx.hFnEq] at hEvOb
  let evalIvs : List (Int × Int) := List.ofFn fun i : Fin ivs.length => Classical.choose (hPerIdx i.1 i.2)
  obtain ⟨hLEv, hREv⟩ := rootExtOut_endpoints_eval (st := ctx.st) hObS hEvOb hGetD hdLt
  obtain ⟨bEmp, hEmpEv, hEmpIff⟩ := rootExtOut_boxIsEmpty_iff (st := ctx.st) (boxSafe_true_of_scope hObS) hRank hEvOb
  obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_finiteIntervalCoverCheck (ivs := ivs) (evalIvs := evalIvs) hLEv hREv (by simp [evalIvs]) fun k p q hp hq => by
    have hk' : k < ivs.length := (List.getElem?_eq_some_iff.mp hp).1
    cases Option.some.inj ((List.getElem?_eq_getElem hk').symm.trans hp)
    simp only [evalIvs, List.getElem?_ofFn, hk', ↓reduceDIte, Option.some.injEq] at hq; subst q
    have hSp := Classical.choose_spec (hPerIdx k hk'); exact ⟨hSp.1, hSp.2.1⟩
  refine ⟨_, evalExpr_or_bool hEmpEv hCovEv, ?_⟩
  cases hbE : bEmp with
  | true => simp [evalExpr_ofBool_truthy]
  | false =>
    rw [Bool.false_or, evalExpr_ofBool_truthy, hCovIff]; intro x hx1 hx2
    let ob := ctx.rc.outBufs[j]; let om := ctx.outMathBufs[j]
    let c : Coord := (List.range ob.rank).map fun k => if k == d then x else (ob.dim k).min
    have hcIn : ob.ContainsCoord c := fun k dv hkd => by
      have hkR : k < ob.rank := (List.getElem?_eq_some_iff.mp hkd).1
      cases (show dv = ob.dim k by unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, hkd]; rfl)
      right; have hcGet : c.getD k 0 = if k == d then x else (ob.dim k).min := by rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hkR]; rfl
      rw [hcGet]; by_cases hkd' : k = d
      · subst k; simp [ob, hx1, hx2]
      · simp only [beq_false_of_ne hkd', Bool.false_eq_true, ↓reduceIte]; exact ⟨Int.le_refl _, (bufferVal_isEmpty_false_iff ob).mp (hEmpIff.mp hbE) k hkR⟩
    have hcD : c.getD d 0 = x := by rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by dsimp [ob]; omega)]; simp
    obtain ⟨mb, hmbVM, hAgree⟩ := ctx.hOutAgree j o.buffer ob om hj' (List.getElem?_eq_getElem hjB) (List.getElem?_eq_getElem hjM)
    obtain ⟨inMBs, hInMBLen, _, hKindSat⟩ := ctx.hValMap.2.2 sf.orig (ctx.rc.ha.sanFuncs_props sf hsf).orig_mem
    obtain ⟨outMB, hOutVM, hOutData⟩ := (hk ▸ hKindSat) o (by simp [ho]); cases Option.some.inj (hmbVM.symm.trans hOutVM)
    have hCopySome : (evalCopyFuncAt ctx.opEnv.exprFns ctx.rc.rootEnv false (sf.orig.inputs.zip inMBs) o c).isSome = true :=
      (hOutData c).symm ▸ (hAgree c hcIn).symm ▸ ctx.hOutDef j ob om (List.getElem?_eq_getElem hjB) (List.getElem?_eq_getElem hjM) c hcIn
    cases hCF : evalCopyFuncAt ctx.opEnv.exprFns ctx.rc.rootEnv false (sf.orig.inputs.zip inMBs) o c with
    | none => simp [hCF] at hCopySome
    | some _ =>
      obtain ⟨⟨inp, srcMB⟩, hPairMem, hEdgeSome⟩ := evalCopyFuncAt_unpadded_some_inv hCF
      obtain ⟨k, hkZ, hgkZ⟩ := List.getElem_of_mem hPairMem
      have hkO : k < sf.orig.inputs.length := by simp [hInMBLen] at hkZ; omega
      have hkI : k < ivs.length := by omega
      have hInpEq : sf.orig.inputs[k] = inp := by rw [List.getElem_zip, Prod.mk.injEq] at hgkZ; exact hgkZ.1
      have ⟨h1, h2⟩ := (Classical.choose_spec (hPerIdx k hkI)).2.2 _ srcMB c (List.getElem?_eq_getElem hkO) (hInpEq.symm ▸ hEdgeSome)
      exact ⟨Classical.choose (hPerIdx k hkI), by dsimp only [evalIvs]; exact List.mem_ofFn.mpr ⟨⟨k, hkI⟩, rfl⟩, hcD ▸ h1, hcD ▸ h2⟩

private theorem CompleteCheckCtx.extCopy_cover_complete (ctx : CompleteCheckCtx)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.rc.ap.sanFuncs) {copyOp : Option CopyOpId} {o : FuncOutput} {bo : BufferExpr} {obRoot : BoxExpr}
    {d : Nat} {L R : Expr} {ivs : List (Expr × Expr)} (hk : sf.orig.kind = .copy copyOp false) (ho : sf.orig.outputs = [o])
    (hOut : o.buffer ∈ ctx.rc.spec.outputs) (hfbo : ctx.rc.spec.findBuffer? o.buffer = some bo)
    (hOb : ctx.rc.ap.scopeBoundsAt 0 o.buffer = some obRoot) (hObS : BoxSafe (OkVarAtScope ctx.rc.spec ctx.rc.ap.resolved ctx.rc.ap.sanitizer 0) obRoot)
    (hCov : ExtCoverIvs sf.extCover? d ivs) (hGetD : obRoot[d]? = some ⟨some L, some R⟩) :
    ∃ val : RuntimeVal, evalExpr ctx.opEnv.exprFns (fun _ => true) ctx.rc.env ctx.st
      (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ivs)) = .ok (val, ctx.st) ∧ val.isTruthy = true := by
  have hProps := ctx.rc.ha.sanFuncs_props sf hsf; have hInLen := hProps.inputs_len
  obtain ⟨_, cov, hCovEq, hCls⟩ := (hProps.copyProps copyOp false hk).unpadded_extOut rfl o bo ho hOut hfbo
  have hSanOp : ctx.rc.ap.sanitizer.EnvSoundAt ctx.opEnv.exprFns [] ctx.rc.rootEnv ctx.rc.sanEnv ctx.rc.sanEnv := ctx.hFnEq ▸ ctx.rc.hSan
  rcases hCov with ⟨ss, hCov, rfl⟩ | hCov
  · rw [hCov, Option.some.injEq] at hCovEq; subst cov; obtain ⟨hdLt, hLenS, hAllS⟩ := classifyExtOutputCopy_spec hCls
    refine ctx.extCopy_cover_from_perIdx hsf hk ho hOut hfbo hOb hObS hGetD hdLt (by simp at hLenS ⊢; omega) fun k hk' => ?_
    have hkS : k < ss.length := by simpa using hk'
    have hkI : k < sf.inputs.length := by simp at hLenS; omega
    have hkO : k < sf.orig.inputs.length := by omega
    obtain ⟨_, hSlD, _⟩ := extractSingleSlice_spec (hAllS k sf.inputs[k].toFuncInput ss[k] (by simp [List.getElem?_eq_getElem hkI]) (List.getElem?_eq_getElem hkS)).2.2
    have hIP := hProps.inputProps k sf.inputs[k] sf.orig.inputs[k] (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem hkO)
    have hSlShapeD := hIP.outputSlice_isSome d; dsimp only [SanitizedFuncInput.toFuncInput] at hSlD; rw [hSlD] at hSlShapeD
    cases hOrigD : sf.orig.inputs[k].outputSlice[d]? with
    | none => simp [hOrigD] at hSlShapeD
    | some s? => cases s? with
      | none => simp [hOrigD] at hSlShapeD
      | some eOrig =>
        have hPureK := (ctx.hCopyPure sf.orig hProps.orig_mem copyOp false hk sf.orig.inputs[k] (List.getElem_mem hkO)).2
        obtain ⟨val, hVal⟩ := hPureK (some eOrig) (List.mem_of_getElem? hOrigD) eOrig rfl
        have hpOrigOS := hIP.orig_outputSlice_pure hSanOp
        obtain ⟨oVals, hOVals⟩ := evalOptIntExprList_of_all_ok hPureK hpOrigOS
        obtain ⟨hLenOV, hGetOV⟩ := (evalOptIntExprList_getElem_iff hpOrigOS).mp hOVals
        have hdLen := (List.getElem?_eq_some_iff.mp hOrigD).1; have hdOV : d < oVals.length := by omega
        have hOvD : oVals[d]? = some (some val) := by
          have h0 := hGetOV d (some eOrig) oVals[d] hOrigD (List.getElem?_eq_getElem hdOV)
          cases hv0 : oVals[d] with | none => rw [hv0] at h0; cases h0 | some v0 =>
            rw [hv0] at h0; dsimp only at h0; rw [hVal, Except.ok.injEq] at h0; subst v0; rw [List.getElem?_eq_getElem hdOV, hv0]
        have hSanListOk : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) ctx.rc.env {} sf.inputs[k].outputSlice = .ok (oVals, {}) := by
          rw [evalOptIntExprList_agreeOn _ _ _ _ (fun v hvm => ctx.rc.hAg0 v (hIP.outputSlice_safe.2.2 v hvm)), hIP.eval_outputSlice hSanOp, hOVals]
        have hEvK := evalExpr_of_evalPureInt (td := fun _ => true) (st := ctx.st)
          (exprSafe_of_optList_getElem? hIP.outputSlice_safe.1 hIP.outputSlice_safe.2.1 hIP.outputSlice_safe.2.2 hSlD).1
          (((evalOptIntExprList_getElem_iff hIP.outputSlice_safe.1).mp hSanListOk).2 d _ _ hSlD hOvD)
        refine ⟨(val, val), by simpa using hEvK, by simpa using hEvK, fun inp _ c hinp hEdgeSome => ?_⟩
        cases Option.some.inj (hinp.symm.trans (List.getElem?_eq_getElem hkO))
        unfold evalCopyInputAt at hEdgeSome; dsimp only at hEdgeSome; split at hEdgeSome; · simp at hEdgeSome
        rename_i hSlB; simp only [Bool.not_eq_true'] at hSlB
        have hEq : sf.orig.inputs[k].outputSlice[d] = some eOrig := Option.some.inj ((List.getElem?_eq_getElem hdLen).symm.trans hOrigD)
        have hAllD := List.all_eq_true.mp (Bool.eq_true_of_not_eq_false hSlB) (some eOrig, d)
          (List.mem_iff_getElem.mpr ⟨d, by simp [hdLen], by rw [List.getElem_zipIdx]; simp [hEq]⟩)
        simp only [hVal, beq_iff_eq] at hAllD; omega
  · rw [hCov, Option.some.injEq] at hCovEq; subst cov; obtain ⟨hdLt, hLenR, _, _, hAllR⟩ := classifyExtOutputCopy_spec hCls
    refine ctx.extCopy_cover_from_perIdx hsf hk ho hOut hfbo hOb hObS hGetD hdLt (by simp at hLenR; omega) fun k hk' => ?_
    have hkI : k < sf.inputs.length := by simp at hLenR; omega
    have hkO : k < sf.orig.inputs.length := by omega
    obtain ⟨_, hCropD, _⟩ := extractSingleCrop_spec (hAllR k sf.inputs[k].toFuncInput ivs[k] (by simp [List.getElem?_eq_getElem hkI]) (List.getElem?_eq_getElem hk')).2.1
    have hIP := hProps.inputProps k sf.inputs[k] sf.orig.inputs[k] (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem hkO)
    obtain ⟨eOC, hEvOCOrig⟩ := (ctx.hCopyPure sf.orig hProps.orig_mem copyOp false hk sf.orig.inputs[k] (List.getElem_mem hkO)).1
    have hEvOCSan : evalPureBox ctx.opEnv.exprFns ctx.rc.env sf.inputs[k].outputCrop = .ok eOC := by
      rw [evalPureBox_agreeOn_scope hIP.outputCrop_safe ctx.rc.hAg0, hIP.eval_outputCrop hSanOp, hEvOCOrig]
    obtain ⟨⟨lo?, hi?⟩, hGetOC, hEvIvC⟩ := (evalPureBox_getElem?_ok hEvOCSan).2 d _ hCropD
    obtain ⟨hLoC, hHiC⟩ := (evalPureInterval_iff ctx.opEnv.exprFns ctx.rc.env ⟨some ivs[k].1, some ivs[k].2⟩ lo? hi?).mp hEvIvC
    cases lo? with | none => simp [OptEndpointEval] at hLoC | some vLo =>
    cases hi? with | none => simp [OptEndpointEval] at hHiC | some vHi =>
    have hIvCS := hIP.outputCrop_safe ⟨some ivs[k].1, some ivs[k].2⟩ (List.mem_of_getElem? hCropD)
    refine ⟨(vLo, vHi), evalExpr_of_evalPureInt (hIvCS.1 _ rfl).1 hLoC, evalExpr_of_evalPureInt (hIvCS.2 _ rfl).1 hHiC, fun inp _ c hinp hEdgeSome => ?_⟩
    cases Option.some.inj (hinp.symm.trans (List.getElem?_eq_getElem hkO))
    unfold evalCopyInputAt at hEdgeSome; dsimp only at hEdgeSome; split at hEdgeSome; · simp at hEdgeSome
    simp only [hEvOCOrig] at hEdgeSome
    have hOCOk : MathBuf.coordInOptBox eOC c = true := by cases hB : MathBuf.coordInOptBox eOC c <;> simp [hB] at hEdgeSome ⊢
    obtain ⟨h1, h2⟩ := (coordInOptBox_iff eOC c).mp hOCOk d _ _ hGetOC; exact ⟨h1 _ rfl, h2 _ rfl⟩

private theorem CompleteCheckCtx.extIn_check_complete (ctx : CompleteCheckCtx) (withCov : Bool)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.rc.ap.sanFuncs) {o : FuncOutput} {obRoot : BoxExpr}
    (ho : sf.orig.outputs = [o]) (hOb' : ctx.rc.ap.scopeBoundsAt 0 o.buffer = some obRoot)
    (hObS : BoxSafe (OkVarAtScope ctx.rc.spec ctx.rc.ap.resolved ctx.rc.ap.sanitizer 0) obRoot)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) (hInS : sinp.orig.buffer ∈ ctx.rc.spec.inputs)
    (hRankEq : ∀ inB, ctx.rc.spec.findBuffer? sinp.orig.buffer = some inB → sinp.bounds.length = inB.dims.length) :
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
    let rhs := if withCov then .and (.ne (.bufferAt sinp.orig.buffer []) (.const 0)) (boxCoveredByExtBufExpr sinp.orig.buffer rawIn)
               else .ne (.bufferAt sinp.orig.buffer []) (.const 0)
    ∃ val : RuntimeVal, evalExpr ctx.opEnv.exprFns (fun _ => true) ctx.rc.env ctx.st (.or (boxIsEmptyExpr rawIn) rhs) = .ok (val, ctx.st) ∧ val.isTruthy = true := by
  have ha := ctx.rc.ha; have hv := ha.resolved_valid
  have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (outBoxes := [obRoot]) (by simp [hObS]))
  obtain ⟨eRaw, hEvRaw, hLenRaw, _, hSubRaw⟩ := ctx.rawIn_eval_sub_reqBox hsf (outBoxes := [obRoot]) (by simp [ho, hOb', bind, Option.bind, pure]) hsinp
  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hInS
  have hi' : ctx.rc.spec.inputs[i]? = some sinp.orig.buffer := by rw [List.getElem?_eq_getElem hi, hgi]
  have hiB : i < ctx.rc.inBufs.length := by have := ctx.hInLen; omega
  have hib' : ctx.rc.inBufs[i]? = some ctx.rc.inBufs[i] := List.getElem?_eq_getElem hiB
  obtain ⟨inB, hfinB, _⟩ := hv.inputs_valid sinp.orig.buffer hInS
  have hInBMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfinB
  have hLenEq : eRaw.length = (ctx.reqBox sinp.orig.buffer).length := by rw [hLenRaw, hRankEq inB hfinB, ← hInBMem.2, ctx.hReq.1 inB hInBMem.1]
  have hLk := ctx.rc.hInLk i sinp.orig.buffer ctx.rc.inBufs[i] hi' hib'
  have hNN := evalExpr_bufferAt_ne_zero (fnEnv := ctx.opEnv.exprFns) (td := fun _ => true) (st := ctx.st) hLk
  have hNonNull : (∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo) → ctx.rc.inBufs[i].isNull = false := fun hNoEmp => by
    let c : Coord := (ctx.reqBox sinp.orig.buffer).map Interval.min
    have hcIn : Box.ContainsCoord (ctx.reqBox sinp.orig.buffer) c := fun d civ hGetC => by
      have hdLt : d < eRaw.length := by have := (List.getElem?_eq_some_iff.mp hGetC).1; omega
      have hGetD : eRaw[d]? = some eRaw[d] := List.getElem?_eq_getElem hdLt
      rcases hP : eRaw[d] with ⟨a, b⟩; rw [hP] at hGetD
      have hLE : civ.min ≤ civ.max := by
        rcases hSubRaw d (a, b) civ hGetD hGetC with ⟨lo, hi, rfl, rfl, hlt⟩ | ⟨hLo, hHi⟩
        · exact absurd hlt (hNoEmp d lo hi hGetD)
        · obtain ⟨loA, rfl, _⟩ := hLo civ.min rfl; obtain ⟨hiA, rfl, _⟩ := hHi civ.max rfl; have := hNoEmp d loA hiA hGetD; omega
      exact (show c.getD d 0 = civ.min by rw [List.getD_eq_getElem?_getD, List.getElem?_map, hGetC]; rfl) ▸ ⟨Int.le_refl _, hLE⟩
    obtain ⟨mb, hmb, hmbDef⟩ := ctx.hDef inB hInBMem.1
    rw [hInBMem.2, ctx.hValMap.1 i sinp.orig.buffer _ hi' hib', Option.some.injEq] at hmb; subst mb
    have hSome := (hmbDef c (hInBMem.2.symm ▸ hcIn)).2
    cases hNull : ctx.rc.inBufs[i].isNull with | false => rfl | true =>
      have hBack : ctx.rc.inBufs[i].backing = .none := by unfold BufferVal.isNull at hNull; cases hbk : ctx.rc.inBufs[i].backing <;> simp [hbk, BufBacking.isNone] at hNull ⊢
      simp [readMathBuf, Heap.readBuf, hBack] at hSome
  cases withCov
  · exact boxEmptyOr_complete hRawS hEvRaw hNN fun hNoEmp => by simp [hNonNull hNoEmp]
  · obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_boxCoveredByExtBufExpr (td := fun _ => true) (st := ctx.st) hLk hRawS hEvRaw
    refine boxEmptyOr_complete hRawS hEvRaw (evalExpr_and_bool hNN hCovEv) fun hNoEmp =>
      Bool.and_eq_true _ _ |>.mpr ⟨by simp [hNonNull hNoEmp], hCovIff.mpr fun d oi hGetD =>
        (optInterval_covered_of_sub_reqBox hNoEmp hSubRaw (ctx.hInCov i sinp.orig.buffer _ hi' hib') hGetD
          (List.getElem?_eq_getElem (by have := (List.getElem?_eq_some_iff.mp hGetD).1; omega))).imp_right
          fun ⟨⟨_, h1', hle1⟩, ⟨_, h2', hle2⟩⟩ => ⟨fun _ hlo => by cases Option.some.inj (hlo.symm.trans h1'); exact hle1,
            fun _ hhi => by cases Option.some.inj (hhi.symm.trans h2'); exact hle2⟩⟩

private theorem CompleteCheckCtx.constSrc_check_complete (ctx : CompleteCheckCtx)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.rc.ap.sanFuncs) {outBoxes : List BoxExpr}
    (hOB : sf.orig.outputs.mapM (fun o => ctx.rc.ap.scopeBoundsAt 0 o.buffer) = some outBoxes)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {b : BufferExpr} {cb : ConstBuffer} (hfb : ctx.rc.spec.findBuffer? sinp.orig.buffer = some b) (hcb : b.constant = some cb) :
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
    ∃ val : RuntimeVal, evalExpr ctx.opEnv.exprFns (fun _ => true) ctx.rc.env ctx.st
      (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn)) = .ok (val, ctx.st) ∧ val.isTruthy = true := by
  have ha := ctx.rc.ha
  have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha (Nat.succ_pos _) hsf hsinp (rootOutBoxes_safe ha hsf hOB))
  obtain ⟨eRaw, hEvRaw, _, hLenLe, hSubRaw⟩ := ctx.rawIn_eval_sub_reqBox hsf hOB hsinp
  have hbMem := (findBuffer?_eq_some_iff ha.resolved_valid.buf_syms_nodup).mp hfb
  obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_boxCoveredByConstBufExpr (td := fun _ => true) (st := ctx.st) cb hRawS hEvRaw
  refine boxEmptyOr_complete hRawS hEvRaw hCovEv fun hNoEmp => hCovIff.mpr fun d oi hGetD => by
    simpa only [BufferVal.ofConst, BufferVal.dim, ConstBuffer.dim] using optInterval_covered_of_sub_reqBox hNoEmp (hbMem.2.symm ▸ hSubRaw)
      (ctx.hConstCov b cb hbMem.1 hcb) hGetD (List.getElem?_eq_getElem (by have := (List.getElem?_eq_some_iff.mp hGetD).1; rw [hbMem.2]; omega))

/-- Completeness of `emitExtCopyCoverChecks`: under `FunctionalInputsSufficient`, every check
    emitted by `emitExtCopyCoverChecks` evaluates cleanly to `1`. -/
theorem emitExtCopyCoverChecks_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    (hRun : analyzePipeline spec ap.resolved = .ok ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env : Env} {inBufs outBufs : List BufferVal}
    {valMap : Var → Option MathBuf} {outMathBufs : List MathBuf} {reqBox : Var → Box}
    {body : Stmt} {st st' : RuntimeState}
    (hSan : ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hOutMBLen : outMathBufs.length = spec.outputs.length)
    (hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib)
    (hOutLkRoot : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob)
    (hOutRank : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
      spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob →
      ob.rank = b.dims.length)
    (hReq : ReqBoxValid opEnv.exprFns spec rootEnv reqBox)
    (hValMap : ValMapValid opEnv spec rootEnv inBufs st.heap valMap)
    (hOutAgree : ∀ (j : Nat) (v : Var) (ob : BufferVal) (om : MathBuf),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → outMathBufs[j]? = some om →
      ∃ mb, valMap v = some mb ∧ MathBuf.AgreeOnDomain ob.dims mb om)
    (hInCov : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib →
      ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
        BufferCoversOptInterval ib d (some iv.min, some iv.max))
    (hConstCov : ∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb →
      ∀ (d : Nat) (iv : Interval), (reqBox bExpr.sym)[d]? = some iv →
        BufferCoversOptInterval (BufferVal.ofConst cb) d (some iv.min, some iv.max))
    (hDef : ∀ (bExpr : BufferExpr), bExpr ∈ spec.buffers →
      ∃ mb, valMap bExpr.sym = some mb ∧
        ∀ c : Coord, Box.ContainsCoord (reqBox bExpr.sym) c →
          mb.ContainsCoord c ∧ (mb.data c).isSome)
    (hOutDef : ∀ (j : Nat) (ob : BufferVal) (om : MathBuf),
      outBufs[j]? = some ob → outMathBufs[j]? = some om →
      ∀ c : Coord, ob.ContainsCoord c → (om.data c).isSome)
    (hCopyPure : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      ∀ inp ∈ f.inputs,
        (∃ b, evalPureBox opEnv.exprFns rootEnv inp.outputCrop = .ok b) ∧
        (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt opEnv.exprFns rootEnv e = .ok v))
    (hBody : EvalStmt rtEnv env st body (.ok st')) :
    EvalStmt rtEnv env st (emitExtCopyCoverChecks ap body) (.ok st') := by
  let rc : RootCheckEnv := { spec, ap, ha, fnEnv := opEnv.exprFns, rootEnv, sanEnv, env, inBufs, outBufs, hSan, hAg0, hInLk, hOutLk := hOutLkRoot, hOutRank }
  let ctx : CompleteCheckCtx := { opEnv, rc, hFnEq := rfl, hRun, valMap, outMathBufs, reqBox, st, hInLen, hOutLen, hOutMBLen, hReq, hValMap, hOutAgree, hInCov, hConstCov, hDef, hOutDef, hCopyPure }
  rw [emitExtCopyCoverChecks_eq]; split
  · exact hBody
  · rw [evalStmt_mkBlock_ok_snoc_iff]
    refine ⟨st, evalStmts_checks_complete st fun s hs => ?_, hBody⟩
    rw [hRef.exprFns_eq]
    obtain ⟨c, rfl, v, hEv, htr⟩ := mem_extCopyCoverChecks_elim ha
      (P := fun c => ∃ v, evalExpr opEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true)
      (fun hsf hk ho hOut hfbo hOb hObS hCov hGetD => ctx.extCopy_cover_complete hsf hk ho hOut hfbo hOb hObS hCov hGetD)
      (fun {sf copyOp o bo _ sinp} hsf hk ho hOut hfbo hOb hObS hsinp hIn =>
        ctx.extIn_check_complete true hsf ho hOb hObS hsinp hIn ((((ha.sanFuncs_props sf hsf).copyProps copyOp false hk).unpadded_extOut rfl o bo ho hOut hfbo).1 sinp hsinp))
      (fun {sf copyOp _ _ _ _} hsf hk ho hInps hOb hObS hIn => by
        obtain ⟨_, _, sb, hInps', hfsb, hSBlen⟩ := ((ha.sanFuncs_props sf hsf).copyProps copyOp true hk).padded_inputs rfl
        rw [hInps, List.cons.injEq] at hInps'; rcases hInps' with ⟨rfl, _⟩
        exact ctx.extIn_check_complete false hsf ho hOb hObS (by simp [hInps]) hIn fun inB hfin => by cases Option.some.inj (hfsb.symm.trans hfin); exact hSBlen)
      (fun hsf hOB hsinp hfb hcb => ctx.constSrc_check_complete hsf hOB hsinp hfb hcb) hs
    exact ⟨c, v, rfl, hEv, htr⟩

end Slinky.Builder
