/-
Top-level buildPipeline_ok_inv, emitPipeline, and buildPipeline soundness & completeness.
-/

module

public import Slinky.Builder.Alias
public import Slinky.Builder.InPlace
public import Slinky.Builder.Concurrency.Closure
public import Slinky.Builder.Soundness.MakeLoop

@[expose] public section

namespace Slinky.Builder

/-! ### Top-Level Stage Composition Lemma -/

/-- Whenever `buildPipeline spec = .ok pipe`, Stages 1–3b succeeded and all validity invariants hold. -/
theorem buildPipeline_ok_inv {spec : PipelineSpec} {pipe : Pipeline}
    (h : buildPipeline spec = .ok pipe) :
    ∃ (sched : ResolvedSchedule) (ap : AnalyzedPipeline) (fp : FoldedPipeline) (al : AliasedPipeline),
      resolveSchedule spec = .ok sched ∧
      analyzePipeline spec sched = .ok ap ∧
      slideAndFold ap = .ok fp ∧
      aliasCopies fp = .ok al ∧
      ResolvedValid spec sched ∧
      AnalyzedValid spec ap ∧
      FoldedValid spec fp ∧
      AliasedValid spec al ∧
      pipe = optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al) := by
  unfold buildPipeline at h; peel_monad at h
  rcases h with ⟨sched, hRes, ap, hAna, fp, hSlide, al, hAlias, rfl⟩
  have hv := resolveSchedule_valid hRes; have ha := analyzePipeline_valid hv hAna; have hf := slideAndFold_valid ha hSlide
  exact ⟨sched, ap, fp, al, hRes, hAna, hSlide, hAlias, hv, ha, hf, aliasCopies_valid hf hAlias, rfl⟩

/-! ### Section 6: Top-Level `emitPipeline` / `buildPipeline` Soundness & Completeness -/

/-- `analyzePipeline spec sched = .ok ap` preserves `ap.resolved = sched`. -/
theorem analyzePipeline_resolved_eq {spec : PipelineSpec} {sched : ResolvedSchedule}
    {ap : AnalyzedPipeline} (h : analyzePipeline spec sched = .ok ap) :
    ap.resolved = sched := by
  unfold analyzePipeline at h; peel_monad at h; rcases h with ⟨_, _, _, _, _, _, _, _, h⟩
  split at h; · cases h
  split at h; · cases h
  peel_monad at h; rcases h with ⟨_, _, _, _, _, _, rfl⟩; rfl

/-! ### Environment Setup & Check/Let Wrapping Helpers -/

private theorem foldl_set_pres {α : Type} (f : α → RuntimeVal) :
    ∀ (ps : List (Var × α)) (e : Env) {v : Var}, (∀ p ∈ ps, p.1 ≠ v) →
      (ps.foldl (fun e (x, y) => e.set x (f y)) e) v = e v
  | [], _, _, _ => rfl
  | (x, y) :: rest, e, v, hne => by
    simp only [List.foldl_cons]
    rw [foldl_set_pres f rest _ (fun q hq => hne q (List.mem_cons_of_mem _ hq)),
      Env.set_ne e _ (hne (x, y) List.mem_cons_self).symm]

private theorem foldl_set_mem {α : Type} (f : α → RuntimeVal) :
    ∀ (ps : List (Var × α)) (e : Env) {v : Var} {rv : RuntimeVal},
      (ps.foldl (fun e (x, y) => e.set x (f y)) e) v = some rv →
      e v = some rv ∨ ∃ p ∈ ps, rv = f p.2
  | [], _, _, _, h => Or.inl h
  | (x, y) :: rest, e, v, rv, h => by
    rcases foldl_set_mem f rest (e.set x (f y)) h with h0 | ⟨p, hp, rfl⟩
    · by_cases hvx : v = x
      · subst v; simp only [Env.set_same, Option.some.injEq] at h0; exact Or.inr ⟨(x, y), List.mem_cons_self, h0.symm⟩
      · exact Or.inl (by rwa [Env.set_ne e _ hvx] at h0)
    · exact Or.inr ⟨p, List.mem_cons_of_mem _ hp, rfl⟩

private theorem foldl_set_buf_lookup {vs : List Var} {bs : List BufferVal} {e0 : Env}
    (hnd : vs.Nodup) (hlen : bs.length = vs.length)
    {k : Nat} {v : Var} {bv : BufferVal} (hvk : vs[k]? = some v) (hbk : bs[k]? = some bv) :
    ((vs.zip bs).foldl (fun e (w, b) => e.set w (.buf b)) e0) v = some (.buf bv) := by
  induction vs generalizing bs e0 k with
  | nil => simp at hvk
  | cons w wr ih =>
    cases bs with | nil => simp at hlen | cons b0 br =>
      obtain ⟨hwNot, hndR⟩ := List.nodup_cons.mp hnd
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hvk hbk; subst v bv
        simp only [List.zip_cons_cons, List.foldl_cons]
        rw [foldl_set_pres .buf (wr.zip br) _ (fun p hp heq => hwNot (by rw [← heq]; exact (List.of_mem_zip hp).1)), Env.set_same]
      | succ k' => exact ih hndR (by simpa using hlen) hvk hbk

/-- External buffer lookups in `setupPipelineEnv (emitRawPipeline al)`. -/
theorem setupPipelineEnv_lookupBuf_in_out {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al)
    {argVals : List Int} {inBufs outBufs : List BufferVal}
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length) :
    let setupEnv := setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs
    (∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → setupEnv.lookupBuf v = some ib) ∧
    (∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → setupEnv.lookupBuf v = some ob) := by
  obtain ⟨hNdAI, hNdO, hDisjAIO⟩ := List.nodup_append.mp hal.folded_valid.base_valid.resolved_valid.ext_nodup
  obtain ⟨_, hNdI, _⟩ := List.nodup_append.mp hNdAI
  refine ⟨fun i v ib hvi hib => ?_, fun j v ob hvj hob => ?_⟩
  · have hvNotO : v ∉ spec.outputs := fun hmo => hDisjAIO v (List.mem_append_right _ (List.mem_of_getElem? hvi)) v hmo rfl
    simp only [setupPipelineEnv, emitRawPipeline, hal.folded_valid.base_valid.spec_eq, Env.lookupBuf]
    rw [foldl_set_pres .buf _ _ (fun p hp heq => hvNotO (by rw [← heq]; exact (List.of_mem_zip hp).1)),
      foldl_set_buf_lookup hNdI hInLen hvi hib]; rfl
  · simp only [setupPipelineEnv, emitRawPipeline, hal.folded_valid.base_valid.spec_eq, Env.lookupBuf]
    rw [foldl_set_buf_lookup hNdO hOutLen hvj hob]; rfl

/-- `setupPipelineEnv` satisfies `EnvInitOk` and `EnvCoordMapInRange` under `ExternalInputsValid`. -/
theorem setupPipelineEnv_initOk {opEnv : OpEnv} {spec : PipelineSpec} {al : AliasedPipeline}
    (_hal : AliasedValid spec al)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {h₀ : Heap}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs h₀) :
    let setupEnv := setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs
    EnvInitOk h₀ setupEnv ∧ EnvCoordMapInRange setupEnv := by
  have hInit : EnvInitOk h₀ (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) := by
    intro v rv hv; unfold setupPipelineEnv at hv
    rcases foldl_set_mem .buf _ _ hv with h1 | ⟨p, hp, rfl⟩
    · rcases foldl_set_mem .buf _ _ h1 with h2 | ⟨p, hp, rfl⟩
      · rcases foldl_set_mem .int _ _ h2 with h3 | ⟨_, _, rfl⟩
        · simp [Env.empty] at h3
        · exact ⟨fun _ hA => by simp [ValHasAllocId] at hA, fun _ hB => by cases hB⟩
      · have hb := (List.of_mem_zip hp).2
        exact ⟨fun id hA => hExt.2.2.2.1 p.2 hb id (by simpa [ValHasAllocId] using hA),
               fun _ hB => by cases hB; exact hExt.2.2.2.2.2.2.2.1 p.2 (List.mem_append_left _ hb)⟩
    · have hb := (List.of_mem_zip hp).2
      exact ⟨fun id hA => hExt.2.2.2.2.1 p.2 hb id (by simpa [ValHasAllocId] using hA),
             fun _ hB => by cases hB; exact hExt.2.2.2.2.2.2.2.1 p.2 (List.mem_append_right _ hb)⟩
  exact ⟨hInit, fun v b hv => (hInit v (.buf b) hv).2 b rfl⟩

/-- `buildSpecEnv` binds every external input buffer symbol `spec.inputs[i]` to `inBufs[i]`. -/
theorem buildSpecEnv_lookupBuf_in {fnEnv : PureExprEnv} {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {ρ : Env}
    (hInLen : inBufs.length = spec.inputs.length)
    (hRoot : buildSpecEnv fnEnv spec argVals inBufs outBufs = .ok ρ)
    (i : Nat) (v : Var) (ib : BufferVal)
    (hvi : spec.inputs[i]? = some v) (hib : inBufs[i]? = some ib) :
    ρ.lookupBuf v = some ib := by
  unfold buildSpecEnv at hRoot
  have hLetsPres : ∀ (ls : List (Var × Expr)) (e0 e1 : Env), (∀ p ∈ ls, p.1 ≠ v) →
      ls.foldlM (fun e (w, ex) => do let rv ← evalPureExpr fnEnv e ex; .ok (e.set w rv)) e0 = .ok e1 → e1 v = e0 v := by
    intro ls; induction ls with
    | nil => intro _ _ _ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; rw [h]
    | cons p rest ih =>
      intro e0 e1 hne h; simp only [List.foldlM_cons] at h; peel_monad at h; rcases h with ⟨_, ⟨rv, _, rfl⟩, h⟩
      rw [ih _ e1 (fun q hq => hne q (List.mem_cons_of_mem _ hq)) h, Env.set_ne e0 rv (hne p List.mem_cons_self).symm]
  have hNoLet : ∀ p ∈ spec.lets, p.1 ≠ v := fun p hp heq => by
    obtain ⟨b, hfb, _, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi)
    have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact (hv.buffers_disjoint_args_lets b hbm.1).2.1 (by rw [hbm.2, ← heq]; exact List.mem_map.mpr ⟨p, hp, rfl⟩)
  obtain ⟨hNdAI, _, hDisjAIO⟩ := List.nodup_append.mp hv.ext_nodup; obtain ⟨_, hNdI, _⟩ := List.nodup_append.mp hNdAI
  have hvNotO : v ∉ spec.outputs := fun hmo => hDisjAIO v (List.mem_append_right _ (List.mem_of_getElem? hvi)) v hmo rfl
  simp only [Env.lookupBuf, hLetsPres spec.lets _ ρ hNoLet hRoot]
  rw [foldl_set_pres .buf _ _ (fun p hp heq => hvNotO (by rw [← heq]; exact (List.of_mem_zip hp).1)),
    foldl_set_buf_lookup hNdI hInLen hvi hib]; rfl

/-- Bidirectional equivalence between `evalLetExprBindings` on pure expressions and `List.foldlM`. -/
theorem evalLetExprBindings_pure_foldlM {fnEnv : PureExprEnv} {td : TaskId → Bool} :
    ∀ (ls : List (Var × Expr)) {env env' : Env} {st st' : RuntimeState},
      (∀ p ∈ ls, isPureExpr p.2 = true) →
      (evalLetExprBindings fnEnv td env st ls = .ok (env', st') ↔
        ls.foldlM (fun e (v, ex) => do let rv ← evalPureExpr fnEnv e ex; .ok (e.set v rv)) env = .ok env' ∧
        st' = st) :=
  fun _ => evalLetExprBindings_pure_iff

/-- Helper: append two `EvalStmtsValid` derivations. -/
theorem evalStmtsValid_append {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} : ∀ {xs ys : List Stmt} {st st₁ : RuntimeState} {out : EvalOutcome},
      EvalStmtsValid opEnv spec rtEnv env st xs (.ok st₁) →
      EvalStmtsValid opEnv spec rtEnv env st₁ ys out →
      EvalStmtsValid opEnv spec rtEnv env st (xs ++ ys) out
  | [], _, _, _, _, h1, h2 => by cases h1; exact h2
  | _ :: _, _, _, _, _, h1, h2 => by cases h1 with | cons_ok ha hr => exact .cons_ok ha (evalStmtsValid_append hr h2)

/-- Helper: lift a pure list of `.check` statements from `EvalStmts` to `EvalStmtsValid`. -/
theorem evalStmtsValid_of_checks {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} : ∀ {cs : List Stmt} {st st' : RuntimeState},
      (∀ c ∈ cs, ∃ e, c = .check e) →
      EvalStmts rtEnv env st cs (.ok st') →
      EvalStmtsValid opEnv spec rtEnv env st cs (.ok st')
  | [], _, _, _, h => by cases h; exact .nil _ _
  | c :: _, _, _, hC, h => by
    obtain ⟨e, rfl⟩ := hC c List.mem_cons_self
    cases h with | cons_ok h1 h2 => cases h1 with
    | check_pass hEv hTr => exact .cons_ok (.check_ok hEv hTr) (evalStmtsValid_of_checks (fun x hx => hC x (List.mem_cons_of_mem _ hx)) h2)

private theorem wrapChecks_valid {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {cs : List Stmt} {body : Stmt} {st₀ st₁ : RuntimeState}
    (hChks : ∀ c ∈ cs, ∃ e, c = .check e) (hEvalCs : EvalStmts rtEnv env st₀ cs (.ok st₀))
    (hBody : EvalStmtValid opEnv spec rtEnv env st₀ body (.ok st₁)) :
    EvalStmtValid opEnv spec rtEnv env st₀ (if cs.isEmpty then body else Stmt.mkBlock (cs ++ [body])) (.ok st₁) := by
  split
  · exact hBody
  · exact evalStmtValid_mkBlock_of_evalStmtsValid _ (evalStmtsValid_append (evalStmtsValid_of_checks hChks hEvalCs) (.cons_ok hBody (.nil _ _)))

/-- Lift any check-list prefix to `EvalStmtValid` given that running the checks against `.nop` succeeds. -/
theorem evalStmtValid_wrapChecks {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {cs : List Stmt} {body : Stmt} {st₀ st₁ : RuntimeState}
    (hChks : ∀ c ∈ cs, ∃ e, c = .check e)
    (hNop : EvalStmt rtEnv env st₀ (if cs.isEmpty then .nop else Stmt.mkBlock (cs ++ [.nop])) (.ok st₀))
    (hBody : EvalStmtValid opEnv spec rtEnv env st₀ body (.ok st₁)) :
    EvalStmtValid opEnv spec rtEnv env st₀
      (if cs.isEmpty then body else Stmt.mkBlock (cs ++ [body])) (.ok st₁) := by
  cases hEmp : cs.isEmpty with
  | true => simp only [hEmp, ↓reduceIte] at hNop ⊢; exact hBody
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hNop
    obtain ⟨_, hCs, hN⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hNop; cases hN
    rw [← hEmp]; exact wrapChecks_valid hChks hCs hBody

theorem wrapChecks_sound {rtEnv : RuntimeOpEnv} {env : Env} {cs : List Stmt} {body : Stmt} {st st' : RuntimeState}
    (hPure : ∀ s ∈ cs, ∃ c, s = .check c ∧ isPureExpr c = true)
    (hEval : EvalStmt rtEnv env st (if cs.isEmpty then body else Stmt.mkBlock (cs ++ [body])) (.ok st')) :
    (∀ e, Stmt.check e ∈ cs → ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st e = .ok (v, st) ∧ v.isTruthy = true) ∧
    EvalStmt rtEnv env st body (.ok st') := by
  cases hEmp : cs.isEmpty with
  | true => simp only [hEmp, ↓reduceIte] at hEval; exact ⟨fun _ hm => by simp [List.isEmpty_iff.mp hEmp] at hm, hEval⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hEval
    obtain ⟨_, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
    obtain ⟨rfl, hPass⟩ := evalStmts_checks_sound hPure hChks; exact ⟨hPass, hBody⟩

private theorem evalStmts_flatMap_ok {α : Type} {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState}
    {f : α → List Stmt} : ∀ (xs : List α), (∀ x ∈ xs, EvalStmts rtEnv env st (f x) (.ok st)) →
      EvalStmts rtEnv env st (xs.flatMap f) (.ok st)
  | [], _ => .nil _ _
  | x :: rest, h => (evalStmts_append_iff ..).mpr
      (Or.inl ⟨st, h x List.mem_cons_self, evalStmts_flatMap_ok rest (fun y hy => h y (List.mem_cons_of_mem _ hy))⟩)

private theorem evalStmt_letOpt_iff {rtEnv : RuntimeOpEnv} {env env' : Env} {st : RuntimeState}
    {lets : List (Var × Expr)} {body : Stmt} {isConst : Bool}
    (hEv : evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env', st)) :
    (∀ out, EvalStmt rtEnv env st (if lets.isEmpty then body else .letStmt lets body false isConst none) out ↔
      EvalStmt rtEnv env' st body out) ∧
    (∀ {opEnv spec out}, EvalStmtValid opEnv spec rtEnv env' st body out →
      EvalStmtValid opEnv spec rtEnv env st (if lets.isEmpty then body else .letStmt lets body false isConst none) out) := by
  cases hEmp : lets.isEmpty with
  | true =>
    simp only [List.isEmpty_iff.mp hEmp, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEv
    obtain ⟨rfl, _⟩ := hEv; exact ⟨fun _ => Iff.rfl, id⟩
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨fun _ => ⟨fun h => by cases h with | let_stmt hL hB => rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hL; rcases hL with ⟨rfl, rfl⟩; simpa [applyLetEnv] using hB,
        fun hB => .let_stmt hEv (by simpa [applyLetEnv] using hB)⟩, fun hB => .let_stmt hEv (by simpa [applyLetEnv] using hB)⟩

/-! ### Outer Pipeline Layers (`s8` down to `s0'`) -/

/-- Layer `s7` (`defineSpecLets`): bidirectional bridge from `setupPipelineEnv` to `rootEnv`, plus `EvalStmtValid` lift. -/
theorem defineSpecLets_iff {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {rootEnv : Env}
    (hRoot : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv)
    {body : Stmt} {st : RuntimeState} {out : EvalOutcome} :
    (EvalStmt rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st
      (defineSpecLets spec body) out ↔
    EvalStmt rtEnv rootEnv st body out) ∧
    (EvalStmtValid opEnv spec rtEnv rootEnv st body out →
      EvalStmtValid opEnv spec rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st
        (defineSpecLets spec body) out) := by
  have hFoldRoot : spec.lets.foldlM (fun e (v, ex) => do let rv ← evalPureExpr opEnv.exprFns e ex; .ok (e.set v rv))
      (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) = .ok rootEnv := by
    simpa [buildSpecEnv, setupPipelineEnv, emitRawPipeline, hal.folded_valid.base_valid.spec_eq] using hRoot
  have hEv : evalLetExprBindings rtEnv.exprFns (fun _ => true)
      (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st spec.lets = .ok (rootEnv, st) := by
    rw [hRef.exprFns_eq]
    exact (evalLetExprBindings_pure_iff hal.folded_valid.base_valid.resolved_valid.lets_pure).mpr ⟨hFoldRoot, rfl⟩
  have hOpt := evalStmt_letOpt_iff (body := body) (isConst := false) hEv
  exact ⟨hOpt.1 out, hOpt.2⟩

/-- Layer `s8` soundness: structural buffer checks are pure. -/
theorem s8_checkBuffers_sound {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {s7 : Stmt} {st st' : RuntimeState}
    (hEval : EvalStmt rtEnv env st
      (if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) (.ok st')) :
    EvalStmt rtEnv env st s7 (.ok st') := by
  split at hEval
  · exact hEval
  · exact (wrapChecks_sound (fun s hs => let ⟨v, _, hsV⟩ := List.mem_flatMap.mp hs; checkBufferStmts_pure spec v s hsV) hEval).2

/-- Layer `s8` completeness: structural buffer checks pass under `ExternalInputsValid`. -/
theorem s8_checkBuffers_complete {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    {s7 : Stmt}
    (hBody : EvalStmtValid opEnv spec rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀ s7 (.ok st₁)) :
    EvalStmtValid opEnv spec rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀
      (if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) (.ok st₁) := by
  have hv := hal.folded_valid.base_valid.resolved_valid
  obtain ⟨_, hInLen, hOutLen, _, _, _, _, _, _, _, _, _, _, hSatIn, hSatOut⟩ := hExt
  obtain ⟨hLkIn, hLkOut⟩ := setupPipelineEnv_lookupBuf_in_out hal hInLen hOutLen
  split
  · exact hBody
  · refine wrapChecks_valid (fun s hs => let ⟨v, _, hsV⟩ := List.mem_flatMap.mp hs
        let ⟨c, hc, _⟩ := checkBufferStmts_pure spec v s hsV; ⟨c, hc⟩)
      (evalStmts_flatMap_ok _ fun v hvM => ?_) hBody
    rcases List.mem_append.mp hvM with hvIn | hvOut
    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hvIn; obtain ⟨b, hfb, _⟩ := hv.inputs_valid _ hvIn; have hiB : i < inBufs.length := by omega
      have hSat := hSatIn i _ b _ (List.getElem?_eq_getElem hi) hfb (List.getElem?_eq_getElem hiB)
      exact checkBufferStmts_complete hfb (hLkIn i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB)) hSat.1 hSat.2.1
    · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hvOut; obtain ⟨b, hfb, _⟩ := hv.outputs_valid _ hvOut; have hjB : j < outBufs.length := by omega
      have hSat := hSatOut j _ b _ (List.getElem?_eq_getElem hj) hfb (List.getElem?_eq_getElem hjB)
      exact checkBufferStmts_complete hfb (hLkOut j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hjB)) hSat.1 hSat.2.1

/-- Layer `s6` soundness: external buffer constraint checks are pure. -/
theorem s6_checkConstraints_sound {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {rtEnv : RuntimeOpEnv}
    {env : Env} {s5 : Stmt} {st st' : RuntimeState}
    (hEval : EvalStmt rtEnv env st
      (if spec.options.noChecks then s5
       else
         let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
         let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
         let cs := cIn ++ cOut
         if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])) (.ok st')) :
    EvalStmt rtEnv env st s5 (.ok st') := by
  split at hEval
  · exact hEval
  · refine (wrapChecks_sound (fun s hs => ?_) hEval).2
    rcases List.mem_append.mp hs with hsIn | hsOut
    · obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hsIn; exact checkBufferConstraintStmts_pure hv (List.mem_append_left _ hvIn) false s hsV
    · obtain ⟨v, hvOut, hsV⟩ := List.mem_flatMap.mp hsOut; exact checkBufferConstraintStmts_pure hv (List.mem_append_right _ hvOut) true s hsV

/-- Layer `s6` completeness: external buffer constraint checks pass under `ExternalInputsValid`. -/
theorem s6_checkConstraints_complete {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {rootEnv : Env}
    {st₀ st₁ : RuntimeState}
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hRoot : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv)
    (hSatIn : ∀ (i : Nat) (sym : Var) (bExpr : BufferExpr) (bVal : BufferVal),
      spec.inputs[i]? = some sym → spec.findBuffer? sym = some bExpr → inBufs[i]? = some bVal →
      SatisfiesBufferConstraint opEnv.exprFns rootEnv bExpr bVal false)
    (hSatOut : ∀ (j : Nat) (sym : Var) (bExpr : BufferExpr) (bVal : BufferVal),
      spec.outputs[j]? = some sym → spec.findBuffer? sym = some bExpr → outBufs[j]? = some bVal →
      SatisfiesBufferConstraint opEnv.exprFns rootEnv bExpr bVal true)
    {s5 : Stmt}
    (hBody : EvalStmtValid opEnv spec rtEnv rootEnv st₀ s5 (.ok st₁)) :
    EvalStmtValid opEnv spec rtEnv rootEnv st₀
      (if spec.options.noChecks then s5
       else
         let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
         let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
         let cs := cIn ++ cOut
         if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])) (.ok st₁) := by
  split
  · exact hBody
  · refine wrapChecks_valid (fun s hs => ?_) ((evalStmts_append_iff ..).mpr (Or.inl ⟨st₀,
      evalStmts_flatMap_ok spec.inputs fun v hvIn => ?_,
      evalStmts_flatMap_ok spec.outputs fun v hvOut => ?_⟩)) hBody
    · rcases List.mem_append.mp hs with hsIn | hsOut
      · obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hsIn
        obtain ⟨c, rfl, _⟩ := checkBufferConstraintStmts_pure hv (List.mem_append_left _ hvIn) false s hsV; exact ⟨c, rfl⟩
      · obtain ⟨v, hvOut, hsV⟩ := List.mem_flatMap.mp hsOut
        obtain ⟨c, rfl, _⟩ := checkBufferConstraintStmts_pure hv (List.mem_append_right _ hvOut) true s hsV; exact ⟨c, rfl⟩
    · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hvIn; obtain ⟨b, hfb, _⟩ := hv.inputs_valid _ hvIn; have hiB : i < inBufs.length := by omega
      exact checkBufferConstraintStmts_complete hv (List.mem_append_left _ hvIn) hfb
        (buildSpecEnv_lookupBuf_in hv hInLen hRoot i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB))
        (hRef.exprFns_eq.symm ▸ hSatIn i _ b _ (List.getElem?_eq_getElem hi) hfb (List.getElem?_eq_getElem hiB))
    · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hvOut; obtain ⟨b, hfb, _⟩ := hv.outputs_valid _ hvOut; have hjB : j < outBufs.length := by omega
      exact checkBufferConstraintStmts_complete hv (List.mem_append_right _ hvOut) hfb
        (buildSpecEnv_lookupBuf_out hv hOutLen hRoot j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hjB))
        (hRef.exprFns_eq.symm ▸ hSatOut j _ b _ (List.getElem?_eq_getElem hj) hfb (List.getElem?_eq_getElem hjB))

private theorem isPureExprLets_of_forall : ∀ (l : List (Var × Expr)), (∀ p ∈ l, isPureExpr p.2 = true) → isPureExprLets l = true
  | [], _ => rfl
  | hd :: tl, hl => by simp only [isPureExprLets, Bool.and_eq_true]; exact ⟨hl hd List.mem_cons_self, isPureExprLets_of_forall tl (fun q hq => hl q (List.mem_cons_of_mem _ hq))⟩

private theorem sanEnvSound_of_eval {spec : PipelineSpec} {ap : AnalyzedPipeline} (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec) {rootEnv sanEnv : Env} {st₀ st1 : RuntimeState}
    (hEv : evalLetExprBindings rtEnv.exprFns (fun _ => true) rootEnv st₀ ap.sanitizer.replacements = .ok (sanEnv, st1)) :
    st1 = st₀ ∧ ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv ∧
    (∀ v : Var, v.id < ap.sanitizer.initVarId → sanEnv v = rootEnv v) := by
  obtain ⟨hSt, hRootAg, _⟩ := evalSanitizerReplacements_props ha.san_wf hEv; subst st1
  have hPureAll := isPureExprLets_of_forall ap.sanitizer.replacements (fun p hp => (ha.san_wf.repl_bounds p hp).2.2.1)
  rw [hRef.exprFns_eq, evalLetExprBindings_of_isPure opEnv.exprFns (fun _ => true) (fun _ => false) rootEnv st₀ {} _ hPureAll] at hEv
  split_ok hEv : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} ap.sanitizer.replacements => ⟨e0, s0⟩, h0
  peel_monad at hEv; obtain ⟨rfl, _⟩ := hEv
  have hs0 : s0 = {} := (evalSanitizerReplacements_props ha.san_wf h0).1; subst s0
  exact ⟨rfl, Sanitizer.EnvSoundAt.of_eval ha.san_wf h0 (fun v hv _ => hRootAg v hv) (fun _ _ => rfl), hRootAg⟩

/-- Layer `s5` soundness (`ap.sanitizer.defineReplacements`). -/
theorem defineReplacements_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec)
    {rootEnv : Env} {s4 : Stmt} {st₀ st₁ : RuntimeState}
    (hEval : EvalStmt rtEnv rootEnv st₀ (ap.sanitizer.defineReplacements s4) (.ok st₁)) :
    ∃ sanEnv : Env,
      ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv ∧
      (∀ v : Var, v.id < ap.sanitizer.initVarId → sanEnv v = rootEnv v) ∧
      EvalStmt rtEnv sanEnv st₀ s4 (.ok st₁) := by
  obtain ⟨sanEnv, st1, hEvLets, hBody⟩ : ∃ sanEnv st1,
      evalLetExprBindings rtEnv.exprFns (fun _ => true) rootEnv st₀ ap.sanitizer.replacements = .ok (sanEnv, st1) ∧
      EvalStmt rtEnv sanEnv st1 s4 (.ok st₁) := by
    unfold Sanitizer.defineReplacements at hEval
    cases hEmp : ap.sanitizer.replacements.isEmpty with
    | true => exact ⟨rootEnv, st₀, by simp [List.isEmpty_iff.mp hEmp, evalLetExprBindings], by simpa [hEmp] using hEval⟩
    | false => simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hEval; cases hEval with | let_stmt hL hB => exact ⟨_, _, hL, by simpa [applyLetEnv] using hB⟩
  obtain ⟨rfl, hSan, hRootAg⟩ := sanEnvSound_of_eval ha hRef hEvLets
  exact ⟨sanEnv, hSan, hRootAg, hBody⟩

/-- Layer `s5` completeness (`ap.sanitizer.defineReplacements`). -/
theorem defineReplacements_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv : Env} (st₀ : RuntimeState)
    (hExtBuf : ∀ v ∈ spec.inputs ++ spec.outputs, ∃ b, rootEnv.lookupBuf v = some b) :
    ∃ sanEnv : Env,
      ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv ∧
      (∀ v : Var, v.id < ap.sanitizer.initVarId → sanEnv v = rootEnv v) ∧
      ∀ {s4 : Stmt} {out : EvalOutcome},
        EvalStmtValid opEnv spec rtEnv sanEnv st₀ s4 out →
        EvalStmtValid opEnv spec rtEnv rootEnv st₀ (ap.sanitizer.defineReplacements s4) out := by
  obtain ⟨sanEnv, hEvLets⟩ := evalSanitizerReplacements_total (fnEnv := rtEnv.exprFns) (td := fun _ => true)
    ha.san_wf ha.san_total (by rw [ha.san_ext]; exact hExtBuf) st₀
  obtain ⟨_, hSan, hRootAg⟩ := sanEnvSound_of_eval ha (refinesSound_of_refines hRef) hEvLets
  exact ⟨sanEnv, hSan, hRootAg, fun hBody => (evalStmt_letOpt_iff (isConst := false) hEvLets).2 hBody⟩

theorem evalHoistedScalars_sound_aux {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {td : TaskId → Bool} {sanEnv : Env} :
    ∀ (ps : List (Var × Expr)) {env env' : Env} {st st' : RuntimeState},
      (∀ p ∈ ps, p ∈ ap.hoistedScalars) → (ps.map Prod.fst).Nodup →
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v) →
      evalLetExprBindings fnEnv td env st (ps.map fun (v, e) => (v, .add e (.const 0))) = .ok (env', st') →
      st' = st ∧ (∀ v, v ∉ ps.map Prod.fst → env' v = env v) ∧
      (∀ p ∈ ps, ∃ val : Int, evalPureInt fnEnv sanEnv p.2 = .ok val ∧ env' p.1 = some (.int val))
  | [], _, _, _, _, _, _, _, h => by
    simp only [List.map_nil, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, fun _ _ => rfl, fun _ hm => by simp at hm⟩
  | (v, e) :: rest, env, env', st, st', hSub, hNd, hAg, h => by
    obtain ⟨hvNotR, hNdR⟩ := List.nodup_cons.mp hNd
    obtain ⟨hVGe, _, hSafe, _⟩ := ha.hoisted_ids_range (v, e) (hSub (v, e) List.mem_cons_self)
    simp only [List.map_cons, evalLetExprBindings] at h
    split_ok h : evalExpr fnEnv td env st (.add e (.const 0)) => ⟨rv, st1⟩, hEv
    have hEvAdd : evalExpr fnEnv td env st (.add e (.const 0)) = .ok (rv, st1) := hEv
    obtain ⟨rfl, va, vb, hEvA, hEvB, hBin⟩ := evalExpr_binOp_int_inv hSafe.1 rfl hEvAdd
    simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hEvB; obtain ⟨rfl, _⟩ := hEvB
    cases va with
    | buf _ | ptr _ | task _ => simp [evalBinOp] at hBin
    | int val =>
      simp only [evalBinOp, evalIntBinOp, Int.add_zero, Except.ok.injEq] at hBin; subst rv
      have hEvIntSan := (evalPureInt_agreeOn_scope hSafe hAg).symm.trans (evalPureInt_of_evalExpr_int hSafe.1 hEvA)
      obtain ⟨hSt', hPresR, hRestProps⟩ := evalHoistedScalars_sound_aux ha rest (fun q hq => hSub q (List.mem_cons_of_mem _ hq)) hNdR
        (fun w hw => (Env.set_ne env _ (fun heq => by have := hw.1; rw [heq] at this; dsimp at hVGe; omega)).trans (hAg w hw)) h
      exact ⟨hSt', fun w hwNot => by simp only [List.map_cons, List.mem_cons, not_or] at hwNot; exact (hPresR w hwNot.2).trans (Env.set_ne env _ hwNot.1),
        fun p hp => (List.mem_cons.mp hp).elim (fun h => h ▸ ⟨val, hEvIntSan, (hPresR v hvNotR).trans (Env.set_same _ _ _)⟩) (hRestProps p)⟩

/-- Layer `s4` soundness (`defineHoistedScalars`). -/
theorem defineHoistedScalars_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec)
    {sanEnv : Env} {s3 : Stmt} {st₀ st₁ : RuntimeState}
    (hEval : EvalStmt rtEnv sanEnv st₀ (defineHoistedScalars ap s3) (.ok st₁)) :
    ∃ env4 : Env,
      (∀ v : Var, v.id < ap.sanitizer.nextVarId → env4 v = sanEnv v) ∧
      (∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)) ∧
      EvalStmt rtEnv env4 st₀ s3 (.ok st₁) := by
  unfold defineHoistedScalars at hEval
  cases hEmp : ap.hoistedScalars.isEmpty with
  | true => simp only [hEmp, ↓reduceIte] at hEval; exact ⟨sanEnv, fun _ _ => rfl, fun _ hm => by simp [List.isEmpty_iff.mp hEmp] at hm, hEval⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hEval
    cases hEval with | let_stmt hEvLets hBody =>
      obtain ⟨rfl, hPres, hProps⟩ := evalHoistedScalars_sound_aux ha ap.hoistedScalars
        (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl) (hRef.exprFns_eq ▸ hEvLets)
      exact ⟨_, fun v hvLt => hPres v (fun hm => by obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hm; have := (ha.hoisted_ids_range p hp).1; omega),
        hProps, by simpa [applyLetEnv] using hBody⟩

/-- Layer `s4` completeness (`defineHoistedScalars`). -/
theorem defineHoistedScalars_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {sanEnv : Env} (st₀ : RuntimeState)
    (hAllEval : ∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val) :
    ∃ env4 : Env,
      (∀ v : Var, v.id < ap.sanitizer.nextVarId → env4 v = sanEnv v) ∧
      (∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)) ∧
      ∀ {s3 : Stmt} {out : EvalOutcome},
        EvalStmtValid opEnv spec rtEnv env4 st₀ s3 out →
        EvalStmtValid opEnv spec rtEnv sanEnv st₀ (defineHoistedScalars ap s3) out := by
  have hAux : ∀ (ps : List (Var × Expr)) (env : Env), (∀ p ∈ ps, p ∈ ap.hoistedScalars) → (ps.map Prod.fst).Nodup →
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v) →
      ∃ env', evalLetExprBindings rtEnv.exprFns (fun _ => true) env st₀ (ps.map fun (v, e) => (v, .add e (.const 0))) = .ok (env', st₀) := by
    intro ps; induction ps with
    | nil => intro env _ _ _; exact ⟨env, by simp [evalLetExprBindings]⟩
    | cons p rest ih =>
      rcases p with ⟨v, e⟩; intro env hSub hNd hAg
      obtain ⟨hVGe, _, hSafe, _⟩ := ha.hoisted_ids_range (v, e) (hSub (v, e) List.mem_cons_self)
      obtain ⟨val, hValSan⟩ := hAllEval (v, e) (hSub (v, e) List.mem_cons_self)
      have hEvAdd : evalExpr rtEnv.exprFns (fun _ => true) env st₀ (.add e (.const 0)) = .ok (.int val, st₀) := by
        simpa [Expr.add, evalIntBinOp, Int.add_zero] using evalExpr_binOp_int (op := .add) (b := .const 0) (y := 0)
          (hRef.exprFns_eq.symm ▸ evalExpr_of_evalPureInt hSafe.1 ((evalPureInt_agreeOn_scope hSafe hAg).trans hValSan)) (by simp [evalExpr])
      obtain ⟨env', hRest⟩ := ih (env.set v (.int val)) (fun q hq => hSub q (List.mem_cons_of_mem _ hq)) (List.nodup_cons.mp hNd).2
        (fun w hw => (Env.set_ne env _ (fun heq => by have := hw.1; rw [heq] at this; dsimp at hVGe; omega)).trans (hAg w hw))
      exact ⟨env', by simp only [List.map_cons, evalLetExprBindings, hEvAdd, bind, Except.bind, hRest]⟩
  obtain ⟨env4, hEvLets⟩ := hAux ap.hoistedScalars sanEnv (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl)
  obtain ⟨_, hPres, hProps⟩ := evalHoistedScalars_sound_aux ha ap.hoistedScalars
    (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl) (hRef.exprFns_eq ▸ hEvLets)
  refine ⟨env4, fun v hvLt => hPres v (fun hm => by obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hm; have := (ha.hoisted_ids_range p hp).1; omega),
    hProps, fun hBody => ?_⟩
  unfold defineHoistedScalars; rw [← List.isEmpty_map (f := fun (v, e) => (v, Expr.add e (.const 0)))]
  exact (evalStmt_letOpt_iff (isConst := false) hEvLets).2 hBody

/-- Layer `s3` (`defineConstants`): bidirectional unfolding of constant buffer bindings, plus `EvalStmtValid` lift. -/
theorem defineConstants_iff {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {rtEnv : RuntimeOpEnv} {env4 : Env} (st₀ : RuntimeState) (s2 : Stmt) :
    ∃ env3 : Env,
      (∀ v, v ∉ ap.constants.map (·.sym) → env3 v = env4 v) ∧
      (∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → env3.lookupBuf b.sym = some (BufferVal.ofConst cb)) ∧
      (∀ out : EvalOutcome,
        EvalStmt rtEnv env4 st₀ (defineConstants ap s2) out ↔ EvalStmt rtEnv env3 st₀ s2 out) ∧
      (∀ {opEnv : OpEnv} {out : EvalOutcome},
        EvalStmtValid opEnv spec rtEnv env3 st₀ s2 out →
        EvalStmtValid opEnv spec rtEnv env4 st₀ (defineConstants ap s2) out) := by
  have hBindAux : ∀ (bs : List BufferExpr) (env : Env), (bs.map (·.sym)).Nodup →
      ∃ env', evalLetExprBindings rtEnv.exprFns (fun _ => true) env st₀
          (bs.filterMap fun b => b.constant.map fun cb => (b.sym, .constBuf cb)) = .ok (env', st₀) ∧
        (∀ v, v ∉ bs.map (·.sym) → env' v = env v) ∧
        (∀ b ∈ bs, ∀ cb, b.constant = some cb → env' b.sym = some (.buf (BufferVal.ofConst cb))) := by
    intro bs; induction bs with
    | nil => intro env _; exact ⟨env, by simp [evalLetExprBindings], fun _ _ => rfl, fun _ hm => by simp at hm⟩
    | cons b rest ih =>
      intro env hNd; obtain ⟨hbNot, hNdR⟩ := List.nodup_cons.mp hNd
      cases hcb : b.constant with
      | none =>
        obtain ⟨env', hEv, hPres, hSet⟩ := ih env hNdR
        exact ⟨env', by simpa [hcb] using hEv, fun v hv => hPres v (fun hm => hv (List.mem_cons_of_mem _ hm)),
          fun b' hb' cb' hcb' => (List.mem_cons.mp hb').elim (fun h => by subst h; simp [hcb] at hcb') (fun h => hSet b' h cb' hcb')⟩
      | some cb =>
        obtain ⟨env', hEvR, hPresR, hSetR⟩ := ih (env.set b.sym (.buf (BufferVal.ofConst cb))) hNdR
        exact ⟨env', by simp [hcb, evalLetExprBindings, evalExpr, bind, Except.bind, hEvR],
          fun v hv => by simp only [List.map_cons, List.mem_cons, not_or] at hv; exact (hPresR v hv.2).trans (Env.set_ne env _ hv.1),
          fun b' hb' cb' hcb' => (List.mem_cons.mp hb').elim (fun h => by subst h; simp only [hcb, Option.some.injEq] at hcb'; subst cb'; exact (hPresR b'.sym hbNot).trans (Env.set_same _ _ _)) (fun h => hSetR b' h cb' hcb')⟩
  obtain ⟨env3, hEvLets, hPres, hSet⟩ := hBindAux ap.constants env4
    (by rw [ha.constants_eq]; exact ha.resolved_valid.buf_syms_nodup.sublist (List.filter_sublist.map _))
  have hOpt := evalStmt_letOpt_iff (body := s2) (isConst := true) hEvLets
  exact ⟨env3, hPres, fun b hb cb hcb => by
      have hbC : b ∈ ap.constants := ha.constants_eq ▸ List.mem_filter.mpr ⟨hb, by simp [hcb]⟩
      simp [Env.lookupBuf, hSet b hbC cb hcb, RuntimeVal.asBuf?], hOpt.1, hOpt.2⟩

/-- Layer `s0'` (`emitExtOutAliasClones`): bidirectional unfolding of root external-output clones. -/
theorem emitExtOutAliasClones_iff {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {rtEnv : RuntimeOpEnv}
    {outBufs : List BufferVal} {env3 : Env} (st₀ : RuntimeState) (s0 : Stmt)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hExtOut3 : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → env3.lookupBuf v = some ob) :
    ∃ env0 : Env,
      (∀ v : Var, v.id < al.nextVarId + 3 → env0 v = env3 v) ∧
      (∀ (k : Nat) (v : Var) (ob0 : BufferVal),
        spec.outputs[k]? = some v → outBufs[k]? = some ob0 →
        al.forest.parentOf.any (fun (_, p, _) => p == v) = true →
        env0.lookupBuf ⟨al.nextVarId + 3 + k⟩ = some ob0) ∧
      (∀ out : EvalOutcome,
        EvalStmt rtEnv env3 st₀ (emitExtOutAliasClones al s0) out ↔ EvalStmt rtEnv env0 st₀ s0 out) ∧
      (∀ {opEnv : OpEnv} {out : EvalOutcome},
        EvalStmtValid opEnv spec rtEnv env0 st₀ s0 out →
        EvalStmtValid opEnv spec rtEnv env3 st₀ (emitExtOutAliasClones al s0) out) := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
  let wrap (ps : List (Var × Nat)) : Stmt := ps.foldr (fun (outSym, k) acc =>
    if al.forest.parentOf.any (fun (_, q, _) => q == outSym) then .cloneBuffer ⟨al.nextVarId + 3 + k⟩ outSym acc else acc) s0
  have hAux : ∀ (ps : List (Var × Nat)) (env : Env), (ps.map Prod.snd).Nodup →
      (∀ p ∈ ps, ∃ ob, outBufs[p.2]? = some ob ∧ env.lookupBuf p.1 = some ob ∧ p.1.id < al.nextVarId + 3) →
      ∃ env' : Env, (∀ v : Var, (∀ p ∈ ps, v ≠ ⟨al.nextVarId + 3 + p.2⟩) → env' v = env v) ∧
        (∀ p ∈ ps, ∀ ob0, outBufs[p.2]? = some ob0 → al.forest.parentOf.any (fun (_, q, _) => q == p.1) = true →
          env'.lookupBuf ⟨al.nextVarId + 3 + p.2⟩ = some ob0) ∧
        (∀ out, EvalStmt rtEnv env st₀ (wrap ps) out ↔ EvalStmt rtEnv env' st₀ s0 out) ∧
        (∀ {opEnv : OpEnv} {out}, EvalStmtValid opEnv spec rtEnv env' st₀ s0 out → EvalStmtValid opEnv spec rtEnv env st₀ (wrap ps) out) := by
    intro ps; induction ps with
    | nil => intro env _ _; exact ⟨env, fun _ _ => rfl, fun _ hm => by simp at hm, fun _ => Iff.rfl, id⟩
    | cons p rest ih =>
      rcases p with ⟨outSym, k⟩; intro env hNd hLk; obtain ⟨hkNotR, hNdR⟩ := List.nodup_cons.mp hNd
      simp only [wrap, List.foldr_cons]
      cases hHas : al.forest.parentOf.any (fun (_, q, _) => q == outSym) with
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        obtain ⟨env', hPres, hSet, hIff, hVal⟩ := ih env hNdR (fun q hq => hLk q (List.mem_cons_of_mem _ hq))
        exact ⟨env', fun v hv => hPres v (fun q hq => hv q (List.mem_cons_of_mem _ hq)),
          fun q hq ob0 hob0 hAny => (List.mem_cons.mp hq).elim (fun h => by subst h; simp [hHas] at hAny) (fun h => hSet q h ob0 hob0 hAny), hIff, hVal⟩
      | true =>
        simp only [↓reduceIte]; obtain ⟨obK, hObK, hLkK, _⟩ := hLk (outSym, k) List.mem_cons_self
        let cloneSym : Var := ⟨al.nextVarId + 3 + k⟩
        obtain ⟨env', hPres, hSet, hIff, hVal⟩ := ih (env.set cloneSym (.buf obK.clone)) hNdR fun q hq => by
          obtain ⟨ob, hob, hlk, hlt⟩ := hLk q (List.mem_cons_of_mem _ hq)
          exact ⟨ob, hob, by simpa [env_lookupBuf_set_ne env _ (show q.1 ≠ cloneSym by dsimp [cloneSym]; var_omega)] using hlk, hlt⟩
        refine ⟨env', fun v hv => (hPres v (fun q hq => hv q (List.mem_cons_of_mem _ hq))).trans (Env.set_ne env _ (hv _ List.mem_cons_self)),
          fun q hq ob0 hob0 hAny => (List.mem_cons.mp hq).elim (fun h => ?_) (fun h => hSet q h ob0 hob0 hAny),
          fun out => ⟨fun hEv => by cases hEv with | cloneBuffer hL hB => rw [hLkK, Option.some.injEq] at hL; subst hL; exact (hIff out).mp hB,
            fun hB => .cloneBuffer hLkK ((hIff out).mpr hB)⟩, fun hB => .cloneBuffer hLkK (hVal hB)⟩
        subst h; rw [hObK, Option.some.injEq] at hob0; subst ob0
        have hEqE := hPres cloneSym (fun r hr heq => hkNotR (List.mem_map.mpr ⟨r, hr, by dsimp [cloneSym] at heq; var_omega⟩))
        change (env' cloneSym).bind RuntimeVal.asBuf? = some obK; rw [hEqE, Env.set_same]; rfl
  have hNdZip : (spec.outputs.zipIdx.map Prod.snd).Nodup :=
    (List.ext_getElem (l₁ := spec.outputs.zipIdx.map Prod.snd) (l₂ := List.range spec.outputs.length) (by simp) (fun _ _ _ => by simp)) ▸ List.nodup_range
  obtain ⟨env0, hPres, hSet, hIff, hVal⟩ := hAux spec.outputs.zipIdx env3 hNdZip fun p hp => by
    obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp; rw [List.getElem_zipIdx] at hgp
    rcases p with ⟨v, k⟩; simp only [Nat.zero_add, Prod.mk.injEq] at hgp; rcases hgp with ⟨rfl, rfl⟩
    have hkO : idx < spec.outputs.length := by simpa using hidx
    have hkB : idx < outBufs.length := by omega
    obtain ⟨b, hfb, _⟩ := hv.outputs_valid _ (List.getElem_mem hkO); have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have := (mem_buffers_sym_lt_nextVarId hv hbM.1).2; have := ha.san_init; have := ha.san_wf.init_le; have := ha.san_next_le; have := hf.nextVarId_ge; have := hal.nextVarId_ge
    exact ⟨outBufs[idx], List.getElem?_eq_getElem hkB, hExtOut3 idx _ _ (List.getElem?_eq_getElem hkO) (List.getElem?_eq_getElem hkB), by dsimp; rw [← hbM.2]; omega⟩
  have hFoldEq : emitExtOutAliasClones al s0 = wrap spec.outputs.zipIdx := by unfold emitExtOutAliasClones AliasedPipeline.spec wrap; rw [ha.spec_eq]
  exact ⟨env0, fun v hvLt => hPres v (fun p _ heq => by rw [heq] at hvLt; dsimp at hvLt; omega),
    fun k v ob0 hvk hob0 hAny => hSet (v, k) (List.mem_iff_getElem.mpr ⟨k, by simp [(List.getElem?_eq_some_iff.mp hvk).1],
      by rw [List.getElem_zipIdx, Nat.zero_add]; simp [(List.getElem?_eq_some_iff.mp hvk).2]⟩) ob0 hob0 hAny,
    fun out => hFoldEq ▸ hIff out, fun hB => hFoldEq ▸ hVal hB⟩

private theorem isPureExpr_boxEndpointsEvalCheckExpr {box : BoxExpr} (hSafe : BoxSafe (fun _ => True) box) :
    isPureExpr (boxEndpointsEvalCheckExpr box) = true := by
  refine isPureExpr_exprAll fun e he => ?_
  obtain ⟨iv, hiv, hmem⟩ := List.mem_flatMap.mp he; obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hmem
  simp only [Expr.eq, isPureExpr, Bool.and_self]
  rcases List.mem_append.mp hx with h1 | h2
  · cases hm : iv.min <;> simp [hm] at h1; subst x; exact ((hSafe iv hiv).1 _ hm).1
  · cases hM : iv.max <;> simp [hM] at h2; subst x; exact ((hSafe iv hiv).2 _ hM).1

private def aliasCropChecks (al : AliasedPipeline) : List Stmt :=
  al.forest.parentOf.flatMap fun (_, _, tr) =>
    match al.ap.findSanFunc? tr.copyFunc with
    | none => []
    | some sf => match sf.inputs[tr.inputIdx]? with
      | none => []
      | some sinp =>
        (if !tr.isForward && !tr.isPadded && !sinp.outputCrop.all isUnconstrainedInterval then [.check (boxEndpointsEvalCheckExpr sinp.outputCrop)] else []) ++
        (if tr.isPadded && !sinp.inputCrop.all isUnconstrainedInterval then [.check (boxEndpointsEvalCheckExpr sinp.inputCrop)] else [])

private theorem aliasCropChecks_cropSafe {spec : PipelineSpec} {al : AliasedPipeline} (hal : AliasedValid spec al)
    {tr : AliasTransform} {sf : SanitizedFunc} {sinp : SanitizedFuncInput}
    (hsf : al.ap.findSanFunc? tr.copyFunc = some sf) (hsi : sf.inputs[tr.inputIdx]? = some sinp) :
    BoxSafe (OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0) sinp.inputCrop ∧
    BoxSafe (OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0) sinp.outputCrop := by
  have hSfP := hal.folded_valid.base_valid.sanFuncs_props sf (List.mem_of_find?_eq_some hsf)
  have hkLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hsi).1; have := hSfP.inputs_len; omega
  have hInP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hsi (List.getElem?_eq_getElem hkLt)
  exact ⟨hInP.inputCrop_safe, hInP.outputCrop_safe⟩

private theorem mem_aliasCropChecks_cases {al : AliasedPipeline} {s : Stmt} (hs : s ∈ aliasCropChecks al) :
    ∃ c p tr sf sinp, (c, p, tr) ∈ al.forest.parentOf ∧ al.ap.findSanFunc? tr.copyFunc = some sf ∧ sf.inputs[tr.inputIdx]? = some sinp ∧
      (s = .check (boxEndpointsEvalCheckExpr sinp.outputCrop) ∨ s = .check (boxEndpointsEvalCheckExpr sinp.inputCrop)) := by
  obtain ⟨⟨c, p, tr⟩, hMem, hTr⟩ := List.mem_flatMap.mp hs; dsimp only at hTr
  cases hsf : al.ap.findSanFunc? tr.copyFunc <;> simp [hsf] at hTr; rename_i sf
  cases hsi : sf.inputs[tr.inputIdx]? <;> simp [hsi] at hTr; rename_i sinp
  exact ⟨c, p, tr, sf, sinp, hMem, hsf, hsi, hTr.elim (fun h => .inl h.2) (fun h => .inr h.2)⟩

/-- Layer `s0''` soundness (`emitAliasCropChecks`). -/
theorem emitAliasCropChecks_sound {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec)
    {sanEnv env3 : Env} {body : Stmt} {st₀ st₁ : RuntimeState}
    (hAg0 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → env3 v = sanEnv v)
    (hEval : EvalStmt rtEnv env3 st₀ (emitAliasCropChecks al body) (.ok st₁)) :
    (∀ c p tr, (c, p, tr) ∈ al.forest.parentOf →
      ∀ sf sinp, al.ap.findSanFunc? tr.copyFunc = some sf → sf.inputs[tr.inputIdx]? = some sinp →
        (tr.isForward = false → tr.isPadded = false →
          ∃ eOC, evalPureBox opEnv.exprFns sanEnv sinp.outputCrop = .ok eOC) ∧
        (tr.isPadded = true →
          ∃ eIC, evalPureBox opEnv.exprFns sanEnv sinp.inputCrop = .ok eIC)) ∧
    EvalStmt rtEnv env3 st₀ body (.ok st₁) := by
  have hPure : ∀ s ∈ aliasCropChecks al, ∃ e, s = .check e ∧ isPureExpr e = true := fun s hs => by
    obtain ⟨_, _, _, _, _, _, hsf, hsi, rfl | rfl⟩ := mem_aliasCropChecks_cases hs
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheckExpr (boxSafe_true_of_scope (aliasCropChecks_cropSafe hal hsf hsi).2)⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheckExpr (boxSafe_true_of_scope (aliasCropChecks_cropSafe hal hsf hsi).1)⟩
  obtain ⟨hPass, hBody⟩ := wrapChecks_sound hPure
    (show EvalStmt rtEnv env3 st₀ (if (aliasCropChecks al).isEmpty then body else Stmt.mkBlock (aliasCropChecks al ++ [body])) (.ok st₁) from hEval)
  have hBoxOk : ∀ {box : BoxExpr}, BoxSafe (OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0) box →
      (box.all isUnconstrainedInterval = false → Stmt.check (boxEndpointsEvalCheckExpr box) ∈ aliasCropChecks al) →
      ∃ eBox, evalPureBox opEnv.exprFns sanEnv box = .ok eBox := fun {box} hS hMem => by
    cases hU : box.all isUnconstrainedInterval with
    | true => exact let ⟨eB, hEv, _⟩ := evalPureBox_of_all_unconstrained (fnEnv := opEnv.exprFns) (env := sanEnv) hU; ⟨eB, hEv⟩
    | false =>
      obtain ⟨eB, hEv3⟩ := (evalExpr_boxEndpointsEvalCheckExpr_iff (boxSafe_true_of_scope hS)).mp (hRef.exprFns_eq ▸ hPass _ (hMem hU))
      exact ⟨eB, (evalPureBox_agreeOn_scope hS hAg0).symm.trans hEv3⟩
  refine ⟨fun c p tr hMem sf sinp hsf hsi => ?_, hBody⟩
  obtain ⟨hICS, hOCS⟩ := aliasCropChecks_cropSafe hal hsf hsi
  exact ⟨fun hFwd hPad => hBoxOk hOCS (fun hU => List.mem_flatMap.mpr ⟨(c, p, tr), hMem, by simp [hsf, hsi, hFwd, hPad, hU]⟩),
    fun hPad => hBoxOk hICS (fun hU => List.mem_flatMap.mpr ⟨(c, p, tr), hMem, by simp [hsf, hsi, hPad, hU]⟩)⟩

/-- Layer `s0''` completeness (`emitAliasCropChecks`). -/
theorem emitAliasCropChecks_complete {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env3 : Env} (st₀ : RuntimeState)
    (hSan : al.ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → env3 v = sanEnv v)
    (hCopyPure : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      ∀ inp ∈ f.inputs,
        (∃ b, evalPureBox opEnv.exprFns rootEnv inp.inputCrop = .ok b) ∧
        (∃ b, evalPureBox opEnv.exprFns rootEnv inp.outputCrop = .ok b)) :
    (∀ c p tr, (c, p, tr) ∈ al.forest.parentOf →
      ∀ sf sinp, al.ap.findSanFunc? tr.copyFunc = some sf → sf.inputs[tr.inputIdx]? = some sinp →
        (tr.isForward = false → tr.isPadded = false →
          ∃ eOC, evalPureBox opEnv.exprFns sanEnv sinp.outputCrop = .ok eOC) ∧
        (tr.isPadded = true →
          ∃ eIC, evalPureBox opEnv.exprFns sanEnv sinp.inputCrop = .ok eIC)) ∧
    ∀ {body : Stmt} {st₁ : RuntimeState},
      EvalStmtValid opEnv spec rtEnv env3 st₀ body (.ok st₁) →
      EvalStmtValid opEnv spec rtEnv env3 st₀ (emitAliasCropChecks al body) (.ok st₁) := by
  have ha := hal.folded_valid.base_valid
  have hEdgeCrops : ∀ c p tr, (c, p, tr) ∈ al.forest.parentOf →
      ∀ sf sinp, al.ap.findSanFunc? tr.copyFunc = some sf → sf.inputs[tr.inputIdx]? = some sinp →
        BoxSafe (OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0) sinp.inputCrop ∧
        BoxSafe (OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0) sinp.outputCrop ∧
        (∃ eIC, evalPureBox opEnv.exprFns sanEnv sinp.inputCrop = .ok eIC) ∧
        (∃ eOC, evalPureBox opEnv.exprFns sanEnv sinp.outputCrop = .ok eOC) := fun c p tr hMem sf sinp hsf hsi => by
    obtain ⟨_, _, sf', sinp', _, _, _, hsf', _, hsi', ep⟩ := (hal.edges_valid c p tr hMem).unpack
    rw [hsf, Option.some.injEq] at hsf'; subst sf'; rw [hsi, Option.some.injEq] at hsi'; subst sinp'
    obtain ⟨copyOp, hKind⟩ := ep.kind_copy; have hSfP := ha.sanFuncs_props sf (List.mem_of_find?_eq_some hsf)
    have hkLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hsi).1; have := hSfP.inputs_len; omega
    have hInP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hsi (List.getElem?_eq_getElem hkLt)
    obtain ⟨⟨b1, hb1⟩, ⟨b2, hb2⟩⟩ := hCopyPure sf.orig hSfP.orig_mem copyOp tr.isPadded hKind _ (List.getElem_mem hkLt)
    exact ⟨hInP.inputCrop_safe, hInP.outputCrop_safe, ⟨b1, (hInP.eval_inputCrop hSan).trans hb1⟩, ⟨b2, (hInP.eval_outputCrop hSan).trans hb2⟩⟩
  have mkChk : ∀ {box eB}, BoxSafe (OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0) box →
      evalPureBox opEnv.exprFns sanEnv box = .ok eB →
      ∃ e v, Stmt.check (boxEndpointsEvalCheckExpr box) = .check e ∧ evalExpr rtEnv.exprFns (fun _ => true) env3 st₀ e = .ok (v, st₀) ∧ v.isTruthy = true := fun hS hEv => by
    obtain ⟨v, hEvV, hTrV⟩ := (evalExpr_boxEndpointsEvalCheckExpr_iff (td := fun _ => true) (st := st₀) (boxSafe_true_of_scope hS)).mpr
      ⟨_, (evalPureBox_agreeOn_scope hS hAg0).trans hEv⟩
    exact ⟨_, v, rfl, hRef.exprFns_eq.symm ▸ hEvV, hTrV⟩
  refine ⟨fun c p tr hMem sf sinp hsf hsi => let ⟨_, _, hIC, hOC⟩ := hEdgeCrops c p tr hMem sf sinp hsf hsi; ⟨fun _ _ => hOC, fun _ => hIC⟩,
    fun hBody => wrapChecks_valid (fun s hs => let ⟨_, _, _, _, _, _, _, _, h⟩ := mem_aliasCropChecks_cases hs; h.elim (⟨_, ·⟩) (⟨_, ·⟩))
      (evalStmts_checks_complete st₀ fun s hs => by
        obtain ⟨c, p, tr, sf, sinp, hMem, hsf, hsi, rfl | rfl⟩ := mem_aliasCropChecks_cases hs <;>
          obtain ⟨hICS, hOCS, ⟨_, hEvIC⟩, ⟨_, hEvOC⟩⟩ := hEdgeCrops c p tr hMem sf sinp hsf hsi
        · exact mkChk hOCS hEvOC
        · exact mkChk hICS hEvIC) hBody⟩

/-- Lift `emitExtCopyCoverChecks_complete` to `EvalStmtValid` via `evalStmtValid_wrapChecks`. -/
theorem emitExtCopyCoverChecks_valid {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) (hRun : analyzePipeline spec ap.resolved = .ok ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env : Env} {inBufs outBufs : List BufferVal}
    {outMathBufs : List MathBuf} {reqBox : Var → Box} {valMap : Var → Option MathBuf}
    {body : Stmt} {st₀ st₁ : RuntimeState}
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
    (hValMap : ValMapValid opEnv spec rootEnv inBufs st₀.heap valMap)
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
    (hDef : ∀ bExpr ∈ spec.buffers,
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
    (hBody : EvalStmtValid opEnv spec rtEnv env st₀ body (.ok st₁)) :
    EvalStmtValid opEnv spec rtEnv env st₀ (emitExtCopyCoverChecks ap body) (.ok st₁) := by
  have hNop := emitExtCopyCoverChecks_complete ha hRun hRef hSan hAg0 hInLen hOutLen hOutMBLen
    hInLk hOutLkRoot hOutRank hReq hValMap hOutAgree hInCov hConstCov hDef hOutDef hCopyPure (.nop env st₀)
  unfold emitExtCopyCoverChecks at hNop ⊢
  refine evalStmtValid_wrapChecks (fun c hc => ?_) hNop hBody
  obtain ⟨sf, _, hsf⟩ := List.mem_flatMap.mp hc
  split at hsf
  · split at hsf <;> simp at hsf
    rcases hsf with hcov | ⟨_, _, hsi⟩
    · split at hcov <;> (try simp at hcov); all_goals (split at hcov <;> simp at hcov; exact ⟨_, hcov⟩)
    · split at hsi; · (simp at hsi; exact ⟨_, hsi⟩)
      · split at hsi <;> (try simp at hsi); split at hsi <;> simp at hsi; exact ⟨_, hsi⟩
  · split at hsf <;> simp at hsf; exact ⟨_, hsf.2⟩
  · split at hsf <;> simp at hsf; obtain ⟨_, _, hsi⟩ := hsf
    split at hsi <;> (try simp at hsi); split at hsi <;> simp at hsi; exact ⟨_, hsi⟩
  · simp at hsf

/-- Lift `addInputChecks_complete` to `EvalStmtValid` via `evalStmtValid_wrapChecks`. -/
theorem addInputChecks_valid {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) (hRun : analyzePipeline spec ap.resolved = .ok ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env : Env} {inBufs outBufs : List BufferVal} {reqBox : Var → Box}
    {body : Stmt} {st₀ st₁ : RuntimeState}
    (hSan : ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib)
    (hOutLkRoot : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob)
    (hReq : ReqBoxValid opEnv.exprFns spec rootEnv reqBox)
    (hInCov : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib →
      ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
        BufferCoversOptInterval ib d (some iv.min, some iv.max))
    (hBody : EvalStmtValid opEnv spec rtEnv env st₀ body (.ok st₁)) :
    EvalStmtValid opEnv spec rtEnv env st₀ (addInputChecks ap body) (.ok st₁) := by
  have hNop := addInputChecks_complete ha hRun hRef hSan hAg0 hInLen hOutLen hInLk hOutLkRoot hReq hInCov (.nop env st₀)
  unfold addInputChecks at hNop ⊢
  cases hNC : ap.spec.options.noChecks <;> simp only [hNC, Bool.false_eq_true, ↓reduceIte] at hNop ⊢
  · refine evalStmtValid_wrapChecks (fun c hc => ?_) hNop hBody
    obtain ⟨_, _, hv⟩ := List.mem_flatMap.mp hc; split at hv <;> simp at hv; obtain ⟨_, _, _, rfl⟩ := hv; exact ⟨_, rfl⟩
  · exact hBody

/-! ### Root `SimInv` Initialization & Postcondition Extraction -/

/-- Extract `hInRank`, `hOutRank`, and `hOutNsa` from `ExternalInputsValid` and `ResolvedValid`. -/
theorem ext_ranks_and_nsa {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {opEnv : OpEnv}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {h₀ : Heap}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs h₀) :
    (∀ (i : Nat) (v : Var) (b : BufferExpr) (ib : BufferVal),
      spec.inputs[i]? = some v → spec.findBuffer? v = some b → inBufs[i]? = some ib → ib.rank = b.dims.length) ∧
    (∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
      spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob → ob.rank = b.dims.length) ∧
    (∀ ob ∈ outBufs, NonSelfAliased ob) := by
  obtain ⟨_, _, hOutLen, _, _, _, _, _, _, _, _, _, _, hSatIn, hSatOut⟩ := hExt
  refine ⟨fun i v b ib hvi hfb hib => (hSatIn i v b ib hvi hfb hib).1,
    fun j v b ob hvj hfb hob => (hSatOut j v b ob hvj hfb hob).1, fun ob hob => ?_⟩
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob; have hjO : j < spec.outputs.length := by omega
  obtain ⟨b, hfb, _⟩ := hv.outputs_valid _ (List.getElem_mem hjO)
  obtain ⟨hRk, _, _, hDims⟩ := hSatOut j _ b _ (List.getElem?_eq_getElem hjO) hfb (List.getElem?_eq_getElem hj)
  intro d hd; obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hd
  have hkB : k < b.dims.length := by have : outBufs[j].rank = outBufs[j].dims.length := rfl; omega
  have hDimEq : outBufs[j].dim k = outBufs[j].dims[k] := by simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]
  exact Or.inr (hDimEq ▸ (hDims k b.dims[k] (List.getElem?_eq_getElem hkB)).2.2.2.2 rfl)

/-- Initial simulation invariants at root scope `r = 0` immediately before `makeLoop al (size + 1) 0`. -/
theorem init_simInv_root (ctx : SimCtx) {env0 : Env}
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env0 v = ctx.sanEnv v)
    (hHoist : ∀ p ∈ ctx.ap.hoistedScalars,
      ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ env0 p.1 = some (.int val))
    (hExtIn : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib → env0.lookupBuf v = some ib)
    (hExtOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob → env0.lookupBuf v = some ob)
    (hConst : ∀ b ∈ ctx.spec.buffers, ∀ cb, b.constant = some cb →
      env0.lookupBuf b.sym = some (BufferVal.ofConst cb))
    (hExtOutClones : ∀ (k : Nat) (v : Var) (ob0 : BufferVal),
      ctx.spec.outputs[k]? = some v → ctx.outBufs[k]? = some ob0 →
      ctx.al.forest.parentOf.any (fun (_, p, _) => p == v) = true →
      env0.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩ = some ob0) :
    SimInv ctx 0 env0 (fun _ => none) (fun _ _ => False) ctx.st₀ ∧
    LiveBeforeScope ctx 0 (fun _ => none) ∧
    ScopePreDone ctx 0 env0 (fun _ _ => False) [] := by
  have hv := ctx.ha.resolved_valid; have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
  have hAncZero : ∀ {a}, ctx.spec.loops.Ancestor a 0 → a = 0 := fun hA => Nat.le_zero.mp (LoopNest.Ancestor_le hv.tree_wf h0Lt hA)
  refine ⟨
    { hr := h0Lt, hHeapLen := Nat.le_refl _, hAg0, hHoist, hExtIn, hConst, hExtOutClones,
      hFrame := ⟨fun _ _ _ hg => hg, fun _ _ a _ _ hg => ⟨a, hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩⟩,
      hAncLV := fun _ ha1 hA => absurd (hAncZero hA) (Nat.ne_of_gt ha1),
      hExtOut := ?_, hLiveSound := fun _ _ h => (by cases h),
      hLiveProps := fun _ _ _ h => (by cases h), hLiveDisj := fun _ _ _ _ _ _ _ h => (by cases h) },
    ⟨fun _ _ hne hA => absurd (hAncZero hA) hne, fun _ _ => rfl⟩,
    ⟨fun _ _ _ _ _ hM => by simp at hM, fun _ _ hne hA => absurd (hAncZero hA) hne⟩⟩
  intro j v ob0 hvj hob0; have hObMem := List.mem_of_getElem? hob0
  refine ⟨ob0,
    { env_lookup := hExtOutLk j v ob0 hvj hob0, rank_eq := rfl, backing_ok := Or.inl rfl,
      toBase := fun _ hc => ⟨rfl, hc, rfl⟩, nonBroadcast := ctx.outBuf_nonBroadcast ob0 hObMem,
      nonSelfAliased := ctx.hOutNsa ob0 hObMem, coordMapInRange := ctx.extBuf_coordMapInRange ob0 (List.mem_append_right _ hObMem),
      injective := fun id a hbk hg => ctx.outBuf_injective ob0 hObMem id a hbk hg,
      curDom := fun _ => ?_, done_ok := fun _ _ _ _ hf => False.elim hf }⟩
  have hvOut := List.mem_of_getElem? hvj; obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hvOut
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨box, hBox, hEvRootOut⟩ := ctx.ha.rootBounds_extOut v hvOut b hfb
  obtain ⟨box', hBox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete 0 h0Lt b hbM.1
  rw [hbM.2, hBox, Option.some.injEq] at hBox'; subst box'
  have hLen : ob0.dims.length = b.dims.length := ctx.hOutRank j v b ob0 hvj hfb hob0
  refine ⟨box, (List.range b.dims.length).map fun d => (some (ob0.dim d).min, some (ob0.dim d).max),
    by simpa [FoldedPipeline.curBoundsAt, AnalyzedPipeline.scopeBoundsAt] using hBox,
    (evalPureBox_agreeOn_scope hSafe hAg0).trans (hEvRootOut ctx.hSan (buildSpecEnv_lookupBuf_out hv ctx.outBufs_len ctx.hRootEnv j v ob0 hvj hob0)),
    fun c => ⟨fun hc d lo? hi? hd => ?_, fun hc d dv hd => ?_⟩⟩
  · rw [List.getElem?_map] at hd; peel_monad at hd; rcases hd with ⟨k, hk, rfl, rfl⟩
    obtain ⟨hkLt, hdk⟩ := List.getElem?_eq_some_iff.mp hk; have hkEq : d = k := (by simpa using hdk); subst hkEq
    have hdOb : d < ob0.dims.length := by simp at hkLt; omega
    have hDimEq : ob0.dim d = ob0.dims[d] := by simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdOb]
    rcases hc d ob0.dims[d] (List.getElem?_eq_getElem hdOb) with h0 | ⟨h1, h2⟩
    · exact absurd h0 (ctx.outBuf_nonBroadcast ob0 hObMem _ (List.getElem_mem hdOb))
    · rw [hDimEq]; exact ⟨fun _ h => by cases h; exact h1, fun _ h => by cases h; exact h2⟩
  · have hB := hc d _ _ (by rw [List.getElem?_map, List.getElem?_range (hLen ▸ (List.getElem?_eq_some_iff.mp hd).1)]; rfl)
    have hDimEq : ob0.dim d = dv := by simp [BufferVal.dim, List.getD_eq_getElem?_getD, hd]
    rw [hDimEq] at hB; exact Or.inr ⟨hB.1 dv.min rfl, hB.2 dv.max rfl⟩

/-- Extract `OutputsMatchFunctional ∧ HeapFrame` from root `makeLoop_sound` postconditions. -/
theorem rootPost_to_outputsMatchFunctional (ctx : SimCtx) {env0 : Env} {done' : DonePred}
    {st₁ : RuntimeState}
    (hExtOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob → env0.lookupBuf v = some ob)
    (hInv1 : SimInv ctx 0 env0 (fun _ => none) done' st₁)
    (hPost : ChildLoopPostDone ctx 0 0 (fun _ => none) env0 (fun _ _ => False) done') :
    OutputsMatchFunctional ctx.opEnv ctx.spec ctx.argVals ctx.inBufs ctx.outBufs ctx.st₀.heap st₁.heap ∧
    HeapFrame ctx.outBufs ctx.st₀.heap st₁.heap := by
  have hv := ctx.ha.resolved_valid
  refine ⟨⟨ctx.inBufs_len, by simp [ctx.inBufs_len], ctx.outBufs_len, by simp [ctx.outBufs_len],
    ctx.rootEnv, ctx.valMap, ctx.hRootEnv, fun i v mb hvi hmb => ?_, ctx.hValMap.2.1, ctx.hValMap.2.2,
    fun j v ob0 om hvj hob0 hom => ?_⟩, hInv1.hFrame⟩
  · rw [List.getElem?_map] at hmb; peel_monad at hmb; rcases hmb with ⟨ib, hib, rfl⟩; exact ctx.hValMap.1 i v ib hvi hib
  · simp only [List.getElem?_map, hob0, Option.map_some, Option.some.injEq] at hom; subst om
    have hvOut := List.mem_of_getElem? hvj; obtain ⟨_, _, _, f, hf, o, ho, hoEq⟩ := hv.outputs_valid v hvOut
    have hProd := (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, hoEq⟩
    have hAnc0 := LoopNest.Ancestor_zero_of_lt hv.tree_wf (hv.func_scopes_valid f hf).2.1
    obtain ⟨mb, hmb⟩ : ∃ mb, ctx.valMap v = some mb := by
      obtain ⟨_, _, _, hSat⟩ := ctx.hValMap.2.2 f hf; cases hKind : f.kind <;> rw [hKind] at hSat
      · obtain ⟨_, _, _, _, hOuts⟩ := hSat; obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem ho
        obtain ⟨mb, hmb, _⟩ := hOuts k _ (List.getElem?_eq_getElem hk); exact ⟨mb, hoEq ▸ hmb⟩
      · obtain ⟨mb, hmb, _⟩ := hSat o ho; exact ⟨mb, hoEq ▸ hmb⟩
    obtain ⟨ob, eob, hOb, hEvOb, hDone'⟩ :=
      hPost.2 f hf hAnc0 o ho (hoEq.symm ▸ ctx.isMutableRoot_of_extOut hvOut) (Or.inl (hoEq.symm ▸ hvOut))
    have hEO := hInv1.extOutValid hvj hob0 (hExtOutLk j v ob0 hvj hob0)
    obtain ⟨curBox, eCurBox, hCurB, hEvCurB, hIff⟩ := hEO.curDom ⟨f, hProd, hAnc0⟩
    rw [hoEq, hCurB, Option.some.injEq] at hOb; subst ob; rw [hEvCurB, Except.ok.injEq] at hEvOb; subst eob
    exact ⟨mb, hmb, fun c hc => (hEO.done_ok mb hmb c hc (hoEq ▸ hDone' c ((hIff c).mp hc))).1.symm⟩

/-! ### Shared Root Environment Setup for `emitRawPipeline` -/

def rawS6 (spec : PipelineSpec) (s5 : Stmt) : Stmt :=
  if spec.options.noChecks then s5 else
    let cs := (spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false) ++ (spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true)
    if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])

def rawS8 (spec : PipelineSpec) (s7 : Stmt) : Stmt :=
  if spec.options.noChecks then s7 else
    let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
    if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])

def rawS2 (spec : PipelineSpec) (al : AliasedPipeline) : Stmt :=
  addInputChecks al.ap (emitExtCopyCoverChecks al.ap (emitAliasCropChecks al (emitExtOutAliasClones al (makeLoop al (spec.loops.size + 1) 0))))

theorem emitRawPipeline_body_eq {spec : PipelineSpec} {al : AliasedPipeline} (hSpec : al.ap.spec = spec) :
    (emitRawPipeline al).body = rawS8 spec (defineSpecLets spec (rawS6 spec
      (al.ap.sanitizer.defineReplacements (defineHoistedScalars al.ap (defineConstants al.ap (rawS2 spec al)))))) := by
  unfold emitRawPipeline rawS8 rawS6 rawS2; dsimp only; rw [hSpec]

structure RootEnvBundle (spec : PipelineSpec) (al : AliasedPipeline) (opEnv : OpEnv) (rtEnv : RuntimeOpEnv)
    (inBufs outBufs : List BufferVal) (st₀ : RuntimeState) (sanEnv env4 env3 env0 : Env) : Prop where
  ag0_3 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → env3 v = sanEnv v
  extIn3 : ∀ (i : Nat) (v : Var) (ib : BufferVal), spec.inputs[i]? = some v → inBufs[i]? = some ib → env3.lookupBuf v = some ib
  ag0 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → env0 v = sanEnv v
  hoist0 : ∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env0 p.1 = some (.int val)
  extIn0 : ∀ (i : Nat) (v : Var) (ib : BufferVal), spec.inputs[i]? = some v → inBufs[i]? = some ib → env0.lookupBuf v = some ib
  extOut0 : ∀ (j : Nat) (v : Var) (ob : BufferVal), spec.outputs[j]? = some v → outBufs[j]? = some ob → env0.lookupBuf v = some ob
  const0 : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → env0.lookupBuf b.sym = some (BufferVal.ofConst cb)
  clones0 : ∀ (k : Nat) (v : Var) (ob0 : BufferVal), spec.outputs[k]? = some v → outBufs[k]? = some ob0 →
    al.forest.parentOf.any (fun (_, p, _) => p == v) = true → env0.lookupBuf ⟨al.nextVarId + 3 + k⟩ = some ob0
  iffS3 : ∀ out, EvalStmt rtEnv env4 st₀ (defineConstants al.ap (rawS2 spec al)) out ↔ EvalStmt rtEnv env3 st₀ (rawS2 spec al) out
  liftS3 : ∀ {out}, EvalStmtValid opEnv spec rtEnv env3 st₀ (rawS2 spec al) out → EvalStmtValid opEnv spec rtEnv env4 st₀ (defineConstants al.ap (rawS2 spec al)) out
  iffS0' : ∀ out, EvalStmt rtEnv env3 st₀ (emitExtOutAliasClones al (makeLoop al (spec.loops.size + 1) 0)) out ↔ EvalStmt rtEnv env0 st₀ (makeLoop al (spec.loops.size + 1) 0) out
  liftS0' : ∀ {out}, EvalStmtValid opEnv spec rtEnv env0 st₀ (makeLoop al (spec.loops.size + 1) 0) out → EvalStmtValid opEnv spec rtEnv env3 st₀ (emitExtOutAliasClones al (makeLoop al (spec.loops.size + 1) 0)) out

theorem buildRootEnvBundle {spec : PipelineSpec} {al : AliasedPipeline} (hal : AliasedValid spec al)
    {opEnv : OpEnv} (rtEnv : RuntimeOpEnv) {argVals : List Int} {inBufs outBufs : List BufferVal}
    {rootEnv sanEnv env4 : Env} (st₀ : RuntimeState)
    (hInLen : inBufs.length = spec.inputs.length) (hOutLen : outBufs.length = spec.outputs.length)
    (hRootEnv : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv)
    (hSanAgRoot : ∀ v : Var, v.id < al.ap.sanitizer.initVarId → sanEnv v = rootEnv v)
    (hEnv4AgSan : ∀ v : Var, v.id < al.ap.sanitizer.nextVarId → env4 v = sanEnv v)
    (hHoisted4 : ∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)) :
    ∃ env3 env0 : Env, RootEnvBundle spec al opEnv rtEnv inBufs outBufs st₀ sanEnv env4 env3 env0 := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
  obtain ⟨env3, hEnv3Pres, hConst3, hIffS3, hLiftS3⟩ := defineConstants_iff ha st₀ (rawS2 spec al)
  have hBufEqRoot : ∀ v b, spec.findBuffer? v = some b → b.constant.isNone = true → env3 v = rootEnv v := fun v b hfb hCN => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotC : v ∉ al.ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b', hb'C, hb'Sym⟩ := List.mem_map.mp hm; rw [ha.constants_eq] at hb'C
      have hbEq : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(List.mem_filter.mp hb'C).1, hb'Sym⟩).symm.trans hfb)
      have hIs := (List.mem_filter.mp hb'C).2; rw [hbEq] at hIs; cases hcb : b.constant <;> simp [hcb] at hCN hIs
    have hvLt : v.id < al.ap.sanitizer.initVarId := by have := (mem_buffers_sym_lt_nextVarId hv hbM.1).2; rw [hbM.2] at this; rw [ha.san_init]; exact this
    exact (hEnv3Pres v hNotC).trans ((hEnv4AgSan v (Nat.lt_of_lt_of_le hvLt ha.san_wf.init_le)).trans (hSanAgRoot v hvLt))
  have hAg0_3 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → env3 v = sanEnv v := fun v hv0 =>
    (hEnv3Pres v (fun hm => by obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm; rw [ha.constants_eq] at hbC
                               exact hv0.2.1 (List.mem_map.mpr ⟨b, (List.mem_filter.mp hbC).1, hbSym⟩))).trans (hEnv4AgSan v hv0.1)
  have hExtIn3 : ∀ (i : Nat) (v : Var) (ib : BufferVal), spec.inputs[i]? = some v → inBufs[i]? = some ib → env3.lookupBuf v = some ib :=
    fun i v ib hvi hib => by obtain ⟨b, hfb, hCN, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi); simpa [Env.lookupBuf, hBufEqRoot v b hfb hCN] using buildSpecEnv_lookupBuf_in hv hInLen hRootEnv i v ib hvi hib
  have hExtOut3 : ∀ (j : Nat) (v : Var) (ob : BufferVal), spec.outputs[j]? = some v → outBufs[j]? = some ob → env3.lookupBuf v = some ob :=
    fun j v ob hvj hob => by obtain ⟨b, hfb, hCN, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hvj); simpa [Env.lookupBuf, hBufEqRoot v b hfb hCN] using buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j v ob hvj hob
  obtain ⟨env0, hEnv0Pres, hClones0, hIffS0', hLiftS0'⟩ := emitExtOutAliasClones_iff hal st₀ (makeLoop al (spec.loops.size + 1) 0) hOutLen hExtOut3
  have hBufLt0 : ∀ b ∈ spec.buffers, b.sym.id < al.nextVarId + 3 := fun b hb => by
    have := (mem_buffers_sym_lt_nextVarId hv hb).2; have := ha.san_init; have := ha.san_wf.init_le; have := ha.san_next_le; have := hf.nextVarId_ge; have := hal.nextVarId_ge; omega
  have hEnv0Buf : ∀ {v b}, spec.findBuffer? v = some b → env0.lookupBuf v = env3.lookupBuf v := fun {v b} hfb => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; simp [Env.lookupBuf, hEnv0Pres v (hbM.2 ▸ hBufLt0 b hbM.1)]
  refine ⟨env3, env0, hAg0_3, hExtIn3,
    fun v hv0 => (hEnv0Pres v (by have := hv0.1; dsimp [AliasedPipeline.ap] at this; have := ha.san_next_le; have := hf.nextVarId_ge; have := hal.nextVarId_ge; omega)).trans (hAg0_3 v hv0),
    fun p hp => by
      obtain ⟨val, hEv, hP4⟩ := hHoisted4 p hp
      have hNotC : p.1 ∉ al.ap.constants.map (·.sym) := fun hm => by
        obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm; rw [ha.constants_eq] at hbC
        have := (mem_buffers_sym_lt_nextVarId hv (List.mem_filter.mp hbC).1).2; have := (ha.hoisted_ids_range p hp).1; have := ha.san_init; have := ha.san_wf.init_le; rw [hbSym] at *; omega
      exact ⟨val, hEv, (hEnv0Pres p.1 (by have := (ha.hoisted_ids_range p hp).2.1; have := hf.nextVarId_ge; have := hal.nextVarId_ge; omega)).trans ((hEnv3Pres p.1 hNotC).trans hP4)⟩,
    fun i v ib hvi hib => (hEnv0Buf (hv.inputs_valid v (List.mem_of_getElem? hvi)).choose_spec.1).trans (hExtIn3 i v ib hvi hib),
    fun j v ob hvj hob => (hEnv0Buf (hv.outputs_valid v (List.mem_of_getElem? hvj)).choose_spec.1).trans (hExtOut3 j v ob hvj hob),
    fun b hb cb hcb => by simpa [Env.lookupBuf, hEnv0Pres b.sym (hBufLt0 b hb)] using hConst3 b hb cb hcb,
    hClones0, hIffS3, hLiftS3, hIffS0', hLiftS0'⟩

theorem list_mapM_except_of_forall {α β ε : Type} {f : α → Except ε β} :
    ∀ (xs : List α), (∀ x ∈ xs, ∃ y, f x = .ok y) → ∃ ys, xs.mapM f = .ok ys
  | [], _ => ⟨[], rfl⟩
  | x :: rest, h => let ⟨y, hy⟩ := h x List.mem_cons_self
    let ⟨ys, hys⟩ := list_mapM_except_of_forall rest (fun z hz => h z (List.mem_cons_of_mem _ hz))
    ⟨y :: ys, by simp [hy, hys, bind, Except.bind, pure, Except.pure]⟩

/-- Soundness of the raw (pre-in-place, pre-copy-lowering) emitted pipeline `emitRawPipeline al`. -/
theorem emitRawPipeline_sound {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    (hEvS8 : EvalStmt rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀
      (emitRawPipeline al).body (.ok st₁)) :
    OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
    HeapFrame outBufs st₀.heap st₁.heap := by
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have ⟨_, hInLen, hOutLen, _, _, _, _, _, _, _, _, rootEnv, hRootEnv, _, _⟩ := hExt
  obtain ⟨hInRank, hOutRank, hOutNsa⟩ := ext_ranks_and_nsa hv hExt
  rw [emitRawPipeline_body_eq ha.spec_eq] at hEvS8
  have hEvS5 := s6_checkConstraints_sound hv ((defineSpecLets_iff hal hRef hRootEnv).1.mp (s8_checkBuffers_sound hEvS8))
  obtain ⟨sanEnv, hSan, hSanAgRoot, hEvS4⟩ := defineReplacements_sound ha hRef hEvS5
  obtain ⟨env4, hEnv4AgSan, hHoisted4, hEvS3⟩ := defineHoistedScalars_sound ha hRef hEvS4
  obtain ⟨env3, env0, rb⟩ := buildRootEnvBundle hal rtEnv st₀ hInLen hOutLen hRootEnv hSanAgRoot hEnv4AgSan hHoisted4
  obtain ⟨hChecksRt, hEvS0''⟩ := emitExtCopyCoverChecks_sound ha (hRef.exprFns_eq.symm ▸ hSan) rb.ag0_3 rb.extIn3
    (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank (addInputChecks_sound ha ((rb.iffS3 (.ok st₁)).mp hEvS3))
  obtain ⟨hAliasCropChecks, hEvS0'⟩ := emitAliasCropChecks_sound hal hRef rb.ag0_3 hEvS0''
  obtain ⟨hValMap, hWitnessDims⟩ := buildWitnessValMap_valid hv hRef hInLen fun f hfM opId scalarExprs attrs hKind => by
    obtain ⟨sf, hFindSf, hOrigEq⟩ := ha.sanFuncs_complete f hfM
    have hCallP := (ha.sanFuncs_props sf (List.mem_of_find?_eq_some hFindSf)).callProps opId scalarExprs attrs (hOrigEq.symm ▸ hKind)
    obtain ⟨vals, hVals⟩ := list_mapM_except_of_forall sf.scalars fun e he => by
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem he
      have hkSV : k < sf.scalarVars.length := by have := hCallP.scalars_len; have := hCallP.scalarVars_len; omega
      obtain ⟨val, hVal, _⟩ := hHoisted4 sf.scalarVars[k] (hCallP.scalarVars_mem _ (List.getElem_mem hkSV))
      exact ⟨val, (hCallP.scalarVars_expr k _ e (List.getElem?_eq_getElem hkSV) (by rw [List.getElem?_eq_getElem hk, hgk])) ▸ hVal⟩
    exact ⟨vals, (hCallP.eval_scalars hSan).symm.trans hVals⟩
  let ctx : SimCtx :=
    { spec, al, hal, opEnv, rtEnv, hRef, argVals, inBufs, outBufs, st₀, hExt, rootEnv, hRootEnv, sanEnv, hSan
      hInRank, hOutRank, hOutNsa, hChecks := hRef.exprFns_eq ▸ hChecksRt, hAliasCropChecks
      valMap := buildWitnessValMap opEnv spec al.ap.resolved rootEnv inBufs st₀.heap, hValMap
      hHoisted := fun p hp => let ⟨val, hEv, _⟩ := hHoisted4 p hp; ⟨val, hEv⟩
      hIntDom := Or.inl fun b _ _ _ hProd => by
        obtain ⟨f, hfProd⟩ := Option.isSome_iff_exists.mp hProd
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hfProd
        obtain ⟨mb, hmb, hDimsNil⟩ := hWitnessDims f hfM o ho
        exact ⟨mb, hoEq ▸ hmb, fun _ _ _ hd => by simp [hDimsNil] at hd⟩ }
  obtain ⟨hInv0, hLBS0, hPre0⟩ := init_simInv_root ctx rb.ag0 rb.hoist0 rb.extIn0 rb.extOut0 rb.const0 rb.clones0
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  obtain ⟨_, hInv1, hPost1, _⟩ := makeLoop_sound (ctx := ctx) (spec.loops.size + 1) 0 h0Lt
    (Nat.lt_succ_of_le (Nat.sub_le _ _)) hInv0 (fun _ => hLBS0) (fun h => absurd h (by decide)) hPre0 ((rb.iffS0' (.ok st₁)).mp hEvS0')
  exact rootPost_to_outputsMatchFunctional ctx rb.extOut0 hInv1 hPost1

/-- Completeness of the raw emitted pipeline `emitRawPipeline al`, returning `EvalStmtValid`. -/
theorem emitRawPipeline_complete {spec : PipelineSpec} {sched : ResolvedSchedule}
    {ap : AnalyzedPipeline} {fp : FoldedPipeline} {al : AliasedPipeline}
    (hAna : analyzePipeline spec sched = .ok ap)
    (hSlide : slideAndFold ap = .ok fp)
    (hAlias : aliasCopies fp = .ok al)
    (hal : AliasedValid spec al)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    (hSuff : FunctionalInputsSufficient opEnv spec argVals inBufs outBufs st₀.heap) :
    ∃ st₁ : RuntimeState,
      EvalStmtValid opEnv spec rtEnv
        (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀
        (emitRawPipeline al).body (.ok st₁) := by
  have hFoldedEq : al.folded = fp := by unfold aliasCopies at hAlias; split at hAlias <;> (peel_monad at hAlias; rw [← hAlias])
  subst hFoldedEq
  have hBaseEq : al.folded.base = ap := by unfold slideAndFold at hSlide; peel_monad at hSlide; rcases hSlide with ⟨_, _, _, _, hEq⟩; rw [← hEq]
  subst hBaseEq
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have hRun : analyzePipeline spec al.ap.resolved = .ok al.ap := (analyzePipeline_resolved_eq hAna).symm ▸ hAna
  have ⟨_, hInLen, hOutLen, _, _, _, _, _, _, _, _, rootEnv0, hRootEnv0, hSatIn0, hSatOut0⟩ := hExt
  obtain ⟨hInRank, hOutRank, hOutNsa⟩ := ext_ranks_and_nsa hv hExt
  obtain ⟨rootEnv, valMap, outMathBufs, reqBox, hRootEnv, hEFG, hVMIn, hVMConst, hVMFuncs, hOutAgree,
    hReqRanks, hReqOuts, hReqClosed, hInCov, hConstCov, hDef, hOutDef, hIntElemSz, hLoopsPure, hCopyPure⟩ := hSuff
  have hRootEq : rootEnv0 = rootEnv := Except.ok.inj (hRootEnv0.symm.trans hRootEnv); subst rootEnv0
  have hReq : ReqBoxValid opEnv.exprFns spec rootEnv reqBox :=
    { ranks := hReqRanks, backward_closed := hReqClosed, padded_cov := fun f hfM copyOp hKind => (hCopyPure f hfM copyOp true hKind).2 rfl
      extOut_cov := fun v hvOut ob hLk d iv hd => by
        obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hvOut
        have hLkJ := buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem (by omega))
        rw [hLk, Option.some.injEq] at hLkJ; subst ob; exact (hReqOuts j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem (by omega))).2 d iv hd }
  have hValMap : ValMapValid opEnv spec rootEnv inBufs st₀.heap valMap := ⟨hVMIn, hVMConst, hVMFuncs⟩
  have hExtBufRoot : ∀ v ∈ spec.inputs ++ spec.outputs, ∃ b, rootEnv.lookupBuf v = some b := fun v hvExt =>
    (List.mem_append.mp hvExt).elim
      (fun h => let ⟨i, hi, heq⟩ := List.getElem_of_mem h; ⟨_, buildSpecEnv_lookupBuf_in hv hInLen hRootEnv i _ _ (by rw [List.getElem?_eq_getElem hi, heq]) (List.getElem?_eq_getElem (by omega))⟩)
      (fun h => let ⟨j, hj, heq⟩ := List.getElem_of_mem h; ⟨_, buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j _ _ (by rw [List.getElem?_eq_getElem hj, heq]) (List.getElem?_eq_getElem (by omega))⟩)
  obtain ⟨sanEnv, hSan, hSanAgRoot, hLiftS5⟩ := defineReplacements_complete ha hRef st₀ hExtBufRoot
  have hHoistAllEval : ∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val := fun p hp => by
    obtain ⟨_, _, _, sf, hsf, ⟨opId, origScalars, attrs, hKind⟩, hp2Mem⟩ := ha.hoisted_ids_range p hp
    have hSfP := ha.sanFuncs_props sf hsf; obtain ⟨_, _, _, hSat⟩ := hVMFuncs sf.orig hSfP.orig_mem; rw [hKind] at hSat
    obtain ⟨_, scalars, _, hEvOrig, _⟩ := hSat
    obtain ⟨hLen, hMap⟩ := list_mapM_except_ok_iff.mp (((hSfP.callProps opId origScalars attrs hKind).eval_scalars hSan).trans hEvOrig)
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp2Mem
    exact ⟨scalars[k]'(by omega), hMap k _ _ (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem (by omega))⟩
  obtain ⟨env4, hEnv4AgSan, hHoisted4, hLiftS4⟩ := defineHoistedScalars_complete ha hRef st₀ hHoistAllEval
  obtain ⟨env3, env0, rb⟩ := buildRootEnvBundle hal rtEnv st₀ hInLen hOutLen hRootEnv hSanAgRoot hEnv4AgSan hHoisted4
  have hCopyPureExt : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded → ∀ inp ∈ f.inputs,
      (∃ b, evalPureBox opEnv.exprFns rootEnv inp.outputCrop = .ok b) ∧ (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt opEnv.exprFns rootEnv e = .ok v) :=
    fun f hfM copyOp isPadded hKind inp hinp => let hP := (hCopyPure f hfM copyOp isPadded hKind).1 inp hinp; ⟨hP.2.1, hP.2.2.1⟩
  have hChecks := hRef.exprFns_eq ▸ (emitExtCopyCoverChecks_sound ha (hRef.exprFns_eq.symm ▸ hSan) rb.ag0_3 rb.extIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank
    (emitExtCopyCoverChecks_complete ha hRun hRef hSan rb.ag0_3 hInLen hOutLen hEFG.2.2.2.1 rb.extIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank hReq hValMap hOutAgree hInCov hConstCov hDef hOutDef hCopyPureExt (.nop env3 st₀))).1
  obtain ⟨hAliasCropChecks, hLiftS0''⟩ := emitAliasCropChecks_complete hal hRef st₀ hSan rb.ag0_3
    (fun f hfM copyOp isPadded hKind inp hinp => let hP := (hCopyPure f hfM copyOp isPadded hKind).1 inp hinp; ⟨hP.1, hP.2.1⟩)
  have hMonoRoot := (analyze_mono_reqBox hv hRun hSan (fun v hvO => hExtBufRoot v (List.mem_append_right _ hvO)) hReq).1
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  let ctx : SimCtx :=
    { spec, al, hal, opEnv, rtEnv, hRef := refinesSound_of_refines hRef, argVals, inBufs, outBufs, st₀, hExt
      rootEnv, hRootEnv, sanEnv, hSan, hInRank, hOutRank, hOutNsa, hChecks, hAliasCropChecks, valMap, hValMap, hHoisted := hHoistAllEval
      hIntDom := Or.inr fun b hb _ hNC _ => by
        obtain ⟨mb, hmb, hDefB⟩ := hDef b hb; obtain ⟨box0, hBox0, hLenBox0, _, _⟩ := ha.scopeBounds_complete 0 h0Lt b hb
        have hSub := hMonoRoot b hb hNC box0 hBox0; have hReqLen := hReqRanks b hb
        obtain ⟨eBox0, hEvBox0⟩ : ∃ eBox0, evalPureBox opEnv.exprFns sanEnv box0 = .ok eBox0 := by
          apply evalPureBox_of_getElem?_ok; intro d iv hd; have hdReq : d < (reqBox b.sym).length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
          exact let ⟨oi, hEvD, _⟩ := hSub.2 d iv (reqBox b.sym)[d] hd (List.getElem?_eq_getElem hdReq); ⟨oi, hEvD⟩
        refine ⟨mb, hmb, box0, eBox0, hBox0, hEvBox0, fun c hc => (hDefB c fun d iv hd => ?_).1⟩
        have hdLt : d < box0.length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
        obtain ⟨oi, hEvD, hSubD⟩ := hSub.2 d box0[d] iv (List.getElem?_eq_getElem hdLt) hd
        obtain ⟨oi2, hGetE, hEvD2⟩ := (evalPureBox_getElem?_ok hEvBox0).2 d box0[d] (List.getElem?_eq_getElem hdLt)
        rw [hEvD, Except.ok.injEq] at hEvD2; subst oi2
        have hIn := optIntervalSubset_contains hSubD (hc d oi.1 oi.2 hGetE); exact ⟨hIn.1 iv.min rfl, hIn.2 iv.max rfl⟩ }
  let cctx : CompleteCtx ctx :=
    { hRefFull := hRef, hRun, hSlide, outMathBufs, reqBox, hOutMBLen := hEFG.2.2.2.1, hOutAgree, hReq, hInCov, hConstCov, hDef, hOutDef, hIntElemSz, hLoopsPure, hCopyPure }
  obtain ⟨hInv0, hLBS0, hPre0⟩ := init_simInv_root ctx rb.ag0 rb.hoist0 rb.extIn0 rb.extOut0 rb.const0 rb.clones0
  obtain ⟨st₁, hEvS0⟩ := makeLoop_complete cctx (spec.loops.size + 1) 0 h0Lt (Nat.lt_succ_of_le (Nat.sub_le _ _)) hInv0 (fun _ => hLBS0) (fun h => absurd h (by decide)) hPre0
  exact ⟨st₁, (emitRawPipeline_body_eq ha.spec_eq).symm ▸ s8_checkBuffers_complete hal hExt ((defineSpecLets_iff hal (refinesSound_of_refines hRef) hRootEnv).2
    (s6_checkConstraints_complete hv hRef hInLen hOutLen hRootEnv hSatIn0 hSatOut0 (hLiftS5 (hLiftS4 (rb.liftS3
      (addInputChecks_valid ha hRun hRef hSan rb.ag0_3 hInLen hOutLen rb.extIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hReq hInCov
        (emitExtCopyCoverChecks_valid ha hRun hRef hSan rb.ag0_3 hInLen hOutLen hEFG.2.2.2.1 rb.extIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank hReq hValMap hOutAgree hInCov hConstCov hDef hOutDef hCopyPureExt (hLiftS0'' (rb.liftS0' hEvS0)))))))))⟩

/-! ### Main Top-Level Theorems (`buildPipeline_sound` & `buildPipeline_complete`) -/

theorem transfer_post_of_initHeapEq {opEnv : OpEnv} {spec : PipelineSpec}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {h₀ h₁ h₂ : Heap}
    (hOutLive : ∀ ob ∈ outBufs, ∀ id, ob.backing = .alloc id → h₀.isLive id = true)
    (hEq : ∀ id : AllocId, id.id < h₀.allocs.length → h₁.get? id = h₂.get? id)
    (hMatch : OutputsMatchFunctional opEnv spec argVals inBufs outBufs h₀ h₂)
    (hFrame : HeapFrame outBufs h₀ h₂) :
    OutputsMatchFunctional opEnv spec argVals inBufs outBufs h₀ h₁ ∧ HeapFrame outBufs h₀ h₁ := by
  have hMapEq : outBufs.map (readMathBuf h₁) = outBufs.map (readMathBuf h₂) :=
    List.map_congr_left fun ob hob => by
      unfold readMathBuf; congr 1; funext c; unfold Heap.readBuf
      cases hbk : ob.backing with
      | none | const _ => rfl
      | alloc id =>
        have hL := hOutLive ob hob id hbk; unfold Heap.isLive at hL
        cases hg : h₀.get? id <;> simp [hg] at hL ⊢; rw [hEq id (List.getElem?_eq_some_iff.mp hg).1]
  refine ⟨by unfold OutputsMatchFunctional at hMatch ⊢; rwa [hMapEq],
    fun id a hNot hg0 => by rw [hEq id (List.getElem?_eq_some_iff.mp hg0).1]; exact hFrame.1 id a hNot hg0,
    fun ob id a hob hbk hg0 => let ⟨a', hg2, rest⟩ := hFrame.2 ob id a hob hbk hg0
      ⟨a', (hEq id (List.getElem?_eq_some_iff.mp hg0).1).trans hg2, rest⟩⟩

/-- Soundness under `RefinesSound` (usable with `rtEnvSpec opEnv` in concurrent soundness). -/
theorem buildPipeline_sound_of_refinesSound {spec : PipelineSpec} {pipe : Pipeline}
    (hBuild : buildPipeline spec = .ok pipe)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : RefinesSound rtEnv opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    (hEvalPipe : EvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁)) :
    OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
    HeapFrame outBufs st₀.heap st₁.heap := by
  obtain ⟨_, _, _, al, _, _, _, _, _, _, _, hal, rfl⟩ := buildPipeline_ok_inv hBuild
  obtain ⟨hInitOk, hCoordRange⟩ := setupPipelineEnv_initOk hal hExt
  set rawBody := (emitRawPipeline al).body
  set s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
  set nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
  set preWrapPipe : Pipeline := { emitRawPipeline al with body := implementCopies s1 nextId }
  have hEvalPre : EvalPipeline rtEnv preWrapPipe argVals inBufs outBufs st₀ (.ok st₁) :=
    wrapPipelineClosures_evalPipeline_iff.mp hEvalPipe
  have hEvS2 : EvalStmt rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀ (implementCopies s1 nextId) (.ok st₁) := hEvalPre.2.2.2
  have hEvS1 := implementCopies_sound hCoordRange (by omega) hEvS2
  by_cases hNoAlias : spec.options.noAliasBuffers = true
  · exact emitRawPipeline_sound hal hRef hExt (by simpa [s1, hNoAlias] using hEvS1)
  · simp only [s1, hNoAlias, Bool.false_eq_true, ↓reduceIte] at hEvS1
    cases hPureSeq : stmtIsPureSeq rawBody with
    | false => unfold aliasInPlace at hEvS1; simp only [hPureSeq, Bool.false_eq_true, ↓reduceIte] at hEvS1; exact emitRawPipeline_sound hal hRef hExt hEvS1
    | true =>
      obtain ⟨_, hEvOrig, hInitHeapEq, _, _, _⟩ := aliasInPlace_sound_to_spec hRef hPureSeq (emitRawPipeline_allCallsInSpec hal) hInitOk hEvS1
      obtain ⟨hMatch, hFrame⟩ := emitRawPipeline_sound hal (rtEnvSpec_refinesSound hRef) hExt hEvOrig
      exact transfer_post_of_initHeapEq hExt.2.2.2.2.1 hInitHeapEq hMatch hFrame

/-- **Main Soundness Theorem (`buildPipeline_sound`)**: every succeeding sequential execution
    matches `EvalFuncGraph` and satisfies `HeapFrame`. -/
theorem buildPipeline_sound : BuildPipelineSound buildPipeline :=
  fun _ _ _ hBuild _ _ hRef _ _ _ _ _ hExt hEvalPipe =>
    buildPipeline_sound_of_refinesSound hBuild (refinesSound_of_refines hRef) hExt hEvalPipe

/-- **Main Completeness Theorem (`buildPipeline_complete`)**: under `ExternalInputsValid` and
    `FunctionalInputsSufficient`, the compiled pipeline evaluates to `.ok st₁` matching `EvalFuncGraph`. -/
theorem buildPipeline_complete : BuildPipelineComplete buildPipeline := by
  intro spec pipe hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ hExt hSuff
  obtain ⟨_, _, _, al, _, hAna, hSlide, hAlias, _, _, _, hal, rfl⟩ := buildPipeline_ok_inv hBuild
  obtain ⟨hInitOk, hCoordRange⟩ := setupPipelineEnv_initOk hal hExt
  obtain ⟨stRaw, hEvRawValid⟩ := emitRawPipeline_complete hAna hSlide hAlias hal hRef hExt hSuff
  set rawBody := (emitRawPipeline al).body
  set s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
  set nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
  obtain ⟨st₁, hEvS1⟩ : ∃ st₁, EvalStmt rtEnv (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀ s1 (.ok st₁) := by
    by_cases hNoAlias : spec.options.noAliasBuffers = true
    · exact ⟨stRaw, by simpa [s1, hNoAlias] using hEvRawValid.toEvalStmt⟩
    · simp only [s1, hNoAlias, Bool.false_eq_true, ↓reduceIte]
      cases hPureSeq : stmtIsPureSeq rawBody with
      | false => unfold aliasInPlace; simp only [hPureSeq, Bool.false_eq_true, ↓reduceIte]; exact ⟨stRaw, hEvRawValid.toEvalStmt⟩
      | true => obtain ⟨stOpt, hEvOptValid, _, _, _, _⟩ := aliasInPlace_complete hRef hPureSeq hInitOk hEvRawValid; exact ⟨stOpt, hEvOptValid.toEvalStmt⟩
  have hEvS2 := implementCopies_complete hCoordRange (startVarId := nextId) (by omega) hEvS1
  have hSpecAl : al.ap.spec = spec := hal.folded_valid.base_valid.spec_eq
  set preWrapPipe : Pipeline := { emitRawPipeline al with body := implementCopies s1 nextId }
  have hEvalPre : EvalPipeline rtEnv preWrapPipe argVals inBufs outBufs st₀ (.ok st₁) :=
    ⟨by simp [preWrapPipe, emitRawPipeline, hSpecAl, hExt.1], by simp [preWrapPipe, emitRawPipeline, hSpecAl, hExt.2.1],
     by simp [preWrapPipe, emitRawPipeline, hSpecAl, hExt.2.2.1], hEvS2⟩
  have hEvalPipe : EvalPipeline rtEnv (optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al)) argVals inBufs outBufs st₀ (.ok st₁) :=
    wrapPipelineClosures_evalPipeline_iff.mpr hEvalPre
  obtain ⟨hMatch, hFrame⟩ := buildPipeline_sound spec _ hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ st₁ hExt hEvalPipe
  exact ⟨st₁, hEvalPipe, hMatch, hFrame⟩

end Slinky.Builder
