/-
Input checks, buffer constraint checks, and emitExtCopyCoverChecks verification.
-/

module

public import Slinky.Builder.Soundness.RootChecks

@[expose] public section

namespace Slinky.Builder

section
variable {α : Type _} {xs : List α} {x : α} {d : Nat}

private theorem getElem?_of_mem_zipIdx (h : (x, d) ∈ xs.zipIdx) : xs[d]? = some x := by
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem h
  simp only [List.length_zipIdx, List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hk hgk
  rw [← hgk.2, List.getElem?_eq_getElem hk, hgk.1]

private theorem mem_zipIdx_of_getElem? (h : xs[d]? = some x) : (x, d) ∈ xs.zipIdx := by
  obtain ⟨hd, rfl⟩ := List.getElem?_eq_some_iff.mp h
  have := List.getElem_mem (l := xs.zipIdx) (n := d) (by simpa); rwa [List.getElem_zipIdx, Nat.zero_add] at this
end

private theorem evalPureBox_bounded {fnEnv : PureExprEnv} {ρ : Env} {box : BoxExpr}
    {ebox : List (Option Int × Option Int)} (hEv : evalPureBox fnEnv ρ box = .ok ebox)
    (hBnd : box.all isBoundedInterval = true) : ∀ oi ∈ ebox, ∃ lo hi, oi = (some lo, some hi) := by
  obtain ⟨hLen, hMap⟩ := evalPureBox_eq_ok_iff.mp hEv; intro ⟨lo?, hi?⟩ hoi
  obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hoi; have hdB : d < box.length := by omega
  have hBI := List.all_eq_true.mp hBnd box[d] (List.getElem_mem hdB)
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBI
  obtain ⟨⟨_, hm⟩, ⟨_, hM⟩⟩ := hBI
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv ρ box[d] lo? hi?).mp
    (hMap d box[d] (lo?, hi?) (List.getElem?_eq_getElem hdB) (by rw [List.getElem?_eq_getElem hd, hgd]))
  rw [hm] at hLo; rw [hM] at hHi; cases lo? <;> cases hi? <;> simp only [OptEndpointEval] at hLo hHi; exact ⟨_, _, rfl⟩

private theorem sanInput_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs) :
    sinp.orig ∈ sf.orig.inputs ∧ SanFuncInputProps spec ap sf sinp sinp.orig := by
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).inputs_len; omega
  have hIP := (ha.sanFuncs_props sf hsf).inputProps k sinp sf.orig.inputs[k] (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
  have hEq := hIP.orig_eq; exact ⟨hEq ▸ List.getElem_mem hkO, hEq ▸ hIP⟩

/-- Soundness of `addInputChecks`: all checks are pure, so `body` runs from the same state `st`. -/
theorem addInputChecks_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {rtEnv : RuntimeOpEnv} {env : Env}
    {body : Stmt} {st st' : RuntimeState}
    (hEval : EvalStmt rtEnv env st (addInputChecks ap body) (.ok st')) :
    EvalStmt rtEnv env st body (.ok st') := by
  unfold addInputChecks at hEval
  split at hEval; · exact hEval
  dsimp only at hEval; split at hEval; · exact hEval
  obtain ⟨st₁, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
  obtain ⟨rfl, _⟩ := evalStmts_checks_sound (fun s hs => by
    obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
    cases hRq : getBoxAssoc ap.rootReqBounds v with | none => simp [hRq] at hsV | some rqBox =>
    rw [hRq] at hsV; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
    obtain ⟨b, hfb, _⟩ := ha.resolved_valid.inputs_valid v (ha.spec_eq ▸ hvIn)
    have hbMem := (findBuffer?_eq_some_iff ha.resolved_valid.buf_syms_nodup).mp hfb
    obtain ⟨rqBox', hRq', _, hSafe, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ ha.spec_eq ▸ hvIn))
    rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
    have hIvS := intervalSafe_true_of_scope (hSafe iv (List.mem_of_getElem? (getElem?_of_mem_zipIdx hmem)))
    refine ⟨_, rfl, ?_⟩
    simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
    exact ⟨isPureExpr_intervalEmptyGuardExpr hIvS,
      by cases hm : iv.min with | none => rfl | some e => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 e hm).1],
      by cases hM : iv.max with | none => rfl | some e => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 e hM).1]⟩) hChks
  exact hBody

/-- Completeness of `addInputChecks`: under `ReqBoxValid` and `BufferCoversOptInterval`, every
    input bounds check evaluates cleanly to `1`. -/
theorem addInputChecks_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    (hRun : analyzePipeline spec ap.resolved = .ok ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env : Env} {inBufs outBufs : List BufferVal} {reqBox : Var → Box}
    {body : Stmt} {st st' : RuntimeState}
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
    (hBody : EvalStmt rtEnv env st body (.ok st')) :
    EvalStmt rtEnv env st (addInputChecks ap body) (.ok st') := by
  have hv := ha.resolved_valid; unfold addInputChecks
  split; · exact hBody
  dsimp only; split; · exact hBody
  rw [evalStmt_mkBlock_ok_snoc_iff]
  refine ⟨st, evalStmts_checks_complete st ?_, hBody⟩
  have hRqMono := (analyze_mono_reqBox hv hRun hSan (fun v hvOut => by
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
    exact ⟨outBufs[j]'(by omega), hOutLkRoot j v _ (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem (by omega))⟩) hReq).2.1
  intro s hs; obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
  cases hRq : getBoxAssoc ap.rootReqBounds v with | none => simp [hRq] at hsV | some rqBox =>
  rw [hRq] at hsV; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
  have hvInS : v ∈ spec.inputs := ha.spec_eq ▸ hvIn
  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hvInS; set ib := inBufs[i]'(by omega)
  have hi' : spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
  have hib' : inBufs[i]? = some ib := List.getElem?_eq_getElem (by omega)
  have hLk := hInLk i v ib hi' hib'; obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hvInS
  have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨rqBox', hRq', hLenRq, hSafeRq, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ hvInS))
  rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
  have hGetRq := getElem?_of_mem_zipIdx hmem
  have hdReq : d < (reqBox v).length := by have := hReq.1 b hbMem.1; rw [hbMem.2] at this; have := (List.getElem?_eq_some_iff.mp hGetRq).1; omega
  set civ := (reqBox v)[d]
  obtain ⟨⟨lo?, hi?⟩, hEvSan, hSub⟩ := (hRqMono b hbMem.1 (Or.inl (hbMem.2 ▸ hvInS)) rqBox (hbMem.2 ▸ hRq)).2 d iv civ hGetRq
    (hbMem.2.symm ▸ List.getElem?_eq_getElem hdReq)
  have hIvS := hSafeRq iv (List.mem_of_getElem? hGetRq)
  have hEvEnv : evalPureInterval opEnv.exprFns env iv = .ok (lo?, hi?) := by rw [evalPureInterval_agreeOn_scope hIvS hAg0]; exact hEvSan
  obtain ⟨bEmpI, hEmpEv, hEmpIff⟩ := evalExpr_intervalEmptyGuardExpr (td := fun _ => true) (st := st) (intervalSafe_true_of_scope hIvS) hEvEnv
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff opEnv.exprFns env iv lo? hi?).mp hEvEnv
  have hEnd : ∀ (e? : Option Expr) (v? : Option Int) (mk : Expr → Expr) (P : Int → Prop) [DecidablePred P],
      OptEndpointEval opEnv.exprFns env e? v? →
      (∀ e x, e? = some e → evalPureInt opEnv.exprFns env e = .ok x →
        evalExpr opEnv.exprFns (fun _ => true) env st (mk e) = .ok (.int (ofBool (decide (P x))), st)) →
      ∃ b : Bool, evalExpr opEnv.exprFns (fun _ => true) env st (match e? with | some e => mk e | none => .const 1) =
        .ok (.int (ofBool b), st) ∧ (b = true ↔ ∀ x, v? = some x → P x) := fun e? v? mk P _ hEvE hMk => by
    cases e? <;> cases v? <;> simp only [OptEndpointEval] at hEvE
    · exact ⟨true, by simp [evalExpr, ofBool], by simp⟩
    · rename_i e x; exact ⟨decide (P x), hMk e x rfl hEvE, by simp⟩
  obtain ⟨bLo, heLo, hIffLo⟩ := hEnd iv.min lo? (Expr.le (.bufMin v d)) ((ib.dim d).min ≤ ·) hLo fun e x hm hx => by
    simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) (by simp [Expr.bufMin, evalExpr, hLk, evalBufField])
      (evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.1 e hm).1 hx)
  obtain ⟨bHi, heHi, hIffHi⟩ := hEnd iv.max hi? (Expr.le · (.bufMax v d)) (· ≤ (ib.dim d).max) hHi fun e x hM hx => by
    simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le)
      (evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.2 e hM).1 hx) (by simp [Expr.bufMax, evalExpr, hLk, evalBufField])
  have hBcast : evalExpr opEnv.exprFns (fun _ => true) env st (.eq (.bufStride v d) (.const 0)) =
      .ok (.int (ofBool (decide ((ib.dim d).stride = 0))), st) := by
    simp [Expr.eq, Expr.bufStride, evalExpr, hLk, evalBufField, evalBinOp, evalIntBinOp, bind, Except.bind]; congr 1
  have hAll := evalExpr_or_bool hEmpEv (evalExpr_or_bool hBcast (evalExpr_and_bool heLo heHi))
  have hTrue : (bEmpI || (decide ((ib.dim d).stride = 0) || (bLo && bHi))) = true := by
    rcases hSub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
    · simp [hEmpIff.mpr ⟨lo, hi, h1, h2, hlt⟩]
    · rcases hInCov i v ib hi' hib' d civ (List.getElem?_eq_getElem hdReq) with ⟨_, _, ha1, ha2, hlt⟩ | hStr0 | ⟨hCovLo, hCovHi⟩
      · simp only [Option.some.injEq] at ha1 ha2; subst_vars
        obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl; obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
        simp [hEmpIff.mpr ⟨loA, hiA, h1', h2', by omega⟩]
      · simp [hStr0]
      · have hbLo : bLo = true := hIffLo.mpr fun lo hlo => by obtain ⟨_, h1', hle1⟩ := hLoS civ.min rfl; rw [hlo, Option.some.injEq] at h1'; exact Int.le_trans (hCovLo civ.min rfl) (h1' ▸ hle1)
        have hbHi : bHi = true := hIffHi.mpr fun hi hhi => by obtain ⟨_, h2', hle2⟩ := hHiS civ.max rfl; rw [hhi, Option.some.injEq] at h2'; exact Int.le_trans (h2' ▸ hle2) (hCovHi civ.max rfl)
        simp [hbLo, hbHi]
  rw [hTrue] at hAll; exact ⟨_, _, rfl, hRef.exprFns_eq ▸ hAll, by simp [evalExpr_ofBool_truthy]⟩

/-- Every statement emitted by `checkBufferStmts` is a pure `.check`. -/
theorem checkBufferStmts_pure (spec : PipelineSpec) (v : Var) :
    ∀ s ∈ checkBufferStmts spec v, ∃ c, s = .check c ∧ isPureExpr c = true := by
  intro s hs; unfold checkBufferStmts at hs
  cases hfb : spec.findBuffer? v with | none => simp [hfb] at hs | some b =>
  simp only [hfb, List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl <;> exact ⟨_, rfl, rfl⟩

/-- Completeness of `checkBufferStmts`: succeeds without changing state when `env.lookupBuf v = some bv`
    with matching rank and `bv.validate = true`. -/
theorem checkBufferStmts_complete {rtEnv : RuntimeOpEnv} {spec : PipelineSpec} {env : Env}
    {st : RuntimeState} {v : Var} {b : BufferExpr} {bv : BufferVal}
    (hfb : spec.findBuffer? v = some b)
    (hlk : env.lookupBuf v = some bv)
    (hrank : bv.rank = b.dims.length)
    (hval : bv.validate = true) :
    EvalStmts rtEnv env st (checkBufferStmts spec v) (.ok st) := by
  unfold checkBufferStmts; rw [hfb]; apply evalStmts_checks_complete st; intro s hs
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl
  · exact ⟨_, .int 1, rfl, by simp [Expr.ne, evalExpr, env_lookupBuf_eq_some_iff.mp hlk, evalBinOp, bind, Except.bind], rfl⟩
  · exact ⟨_, .int 1, rfl, by simp [Expr.eq, Expr.bufRank, evalExpr, hlk, evalBufField, evalBinOp, evalIntBinOp, hrank, ofBool, bind, Except.bind], rfl⟩
  · exact ⟨_, .int 1, rfl, by simp [Expr.validateBuffer, evalExpr, hlk, hval, ofBool], rfl⟩

/-- Every statement emitted by `checkBufferConstraintStmts` for an external buffer is a pure `.check`. -/
theorem checkBufferConstraintStmts_pure {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {v : Var} (hvExt : v ∈ spec.inputs ++ spec.outputs) (isOut : Bool) :
    ∀ s ∈ checkBufferConstraintStmts spec v isOut, ∃ c, s = .check c ∧ isPureExpr c = true := by
  intro s hs; unfold checkBufferConstraintStmts at hs
  cases hfb : spec.findBuffer? v with | none => simp [hfb] at hs | some b =>
  simp only [hfb, List.mem_append, List.mem_singleton] at hs
  obtain ⟨hpES, hpDims⟩ := hv.ext_buf_exprs_pure v hvExt b hfb
  rcases hs with rfl | hsDim
  · exact ⟨_, rfl, by simp [Expr.eq, Expr.bufElemSize, isPureExpr, hpES]⟩
  · obtain ⟨⟨de, d⟩, hmem, hsD⟩ := List.mem_flatMap.mp hsDim
    obtain ⟨hpMin, hpMax, hpStr, hpFold⟩ := hpDims de (List.mem_of_getElem? (getElem?_of_mem_zipIdx hmem))
    have hOpt : ∀ {e? : Option Expr} {mk : Expr → Expr}, s ∈ (match e? with | some e => [Stmt.check (mk e)] | none => []) →
        (∀ e, e? = some e → isPureExpr (mk e) = true) → ∃ c, s = .check c ∧ isPureExpr c = true := fun {e? _} h hp => by
      cases hm : e? with | none => simp [hm] at h | some e => simp only [hm, List.mem_singleton] at h; exact ⟨_, h, hp e hm⟩
    simp only [List.mem_append] at hsD; rcases hsD with (((h | h) | h) | h) | h
    · exact hOpt h fun e hm => by simp [Expr.eq, Expr.bufMin, isPureExpr, hpMin e hm]
    · exact hOpt h fun e hM => by simp [Expr.eq, Expr.bufMax, isPureExpr, hpMax e hM]
    · exact hOpt h fun e hS => by simp [Expr.orElse, Expr.eq, Expr.bufExtent, Expr.add, Expr.sub, Expr.bufMax, Expr.bufMin, Expr.bufStride, isPureExpr, isPureIntrinsic, isPureExprOptList, hpStr e hS]
    · exact hOpt h fun e hF => by simp [Expr.orElse, Expr.eq, Expr.bufExtent, Expr.add, Expr.sub, Expr.bufMax, Expr.bufMin, Expr.bufFoldFactor, isPureExpr, isPureIntrinsic, isPureExprOptList, hpFold e hF]
    · cases isOut with | false => simp at h | true => simp only [↓reduceIte, List.mem_singleton] at h; exact ⟨_, h, rfl⟩

/-- Completeness of `checkBufferConstraintStmts`: succeeds without changing state under
    `SatisfiesBufferConstraint`. -/
theorem checkBufferConstraintStmts_complete {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {sched : ResolvedSchedule} (hv : ResolvedValid spec sched)
    {env : Env} {st : RuntimeState} {v : Var} {b : BufferExpr} {bv : BufferVal} {isOut : Bool}
    (hvExt : v ∈ spec.inputs ++ spec.outputs)
    (hfb : spec.findBuffer? v = some b)
    (hlk : env.lookupBuf v = some bv)
    (hSat : SatisfiesBufferConstraint rtEnv.exprFns env b bv isOut) :
    EvalStmts rtEnv env st (checkBufferConstraintStmts spec v isOut) (.ok st) := by
  obtain ⟨_, _, hES, hDims⟩ := hSat; obtain ⟨hpES, hpDims⟩ := hv.ext_buf_exprs_pure v hvExt b hfb
  unfold checkBufferConstraintStmts; rw [hfb]; apply evalStmts_checks_complete st; intro s hs
  simp only [List.mem_append, List.mem_singleton] at hs
  have hEqPure : ∀ (lhs e : Expr) (val : Int), evalExpr rtEnv.exprFns (fun _ => true) env st lhs = .ok (.int val, st) →
      isPureExpr e = true → evalPureInt rtEnv.exprFns env e = .ok val →
      evalExpr rtEnv.exprFns (fun _ => true) env st (.eq lhs e) = .ok (.int 1, st) := fun _ _ _ hL hpE hEv => by
    simpa [Expr.eq, evalIntBinOp, ofBool] using evalExpr_binOp_int (op := .eq) hL (evalExpr_of_evalPureInt (td := fun _ => true) (st := st) hpE hEv)
  rcases hs with rfl | hsDim
  · exact ⟨_, .int 1, rfl, hEqPure _ _ bv.elemSize (by simp [Expr.bufElemSize, evalExpr, hlk, evalBufField]) hpES hES, rfl⟩
  · obtain ⟨⟨de, d⟩, hmem, hsD⟩ := List.mem_flatMap.mp hsDim
    have hGetD := getElem?_of_mem_zipIdx hmem
    obtain ⟨hMin, hMax, hStr, hFold, hOutF⟩ := hDims d de hGetD
    obtain ⟨hpMin, hpMax, hpStr, hpFold⟩ := hpDims de (List.mem_of_getElem? hGetD)
    have hEvExt : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufExtent v d) = .ok (.int ((bv.dim d).max - (bv.dim d).min + 1), st) := by
      simpa [Expr.bufExtent, Expr.add, Expr.sub, evalIntBinOp] using evalExpr_binOp_int (op := .add)
        (evalExpr_binOp_int (op := .sub)
          (by simp [Expr.bufMax, evalExpr, hlk, evalBufField] : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufMax v d) = .ok (.int (bv.dim d).max, st))
          (by simp [Expr.bufMin, evalExpr, hlk, evalBufField] : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufMin v d) = .ok (.int (bv.dim d).min, st)))
        (b := .const 1) (y := 1) (by simp [evalExpr])
    have hExt1Iff : ((bv.dim d).max - (bv.dim d).min + 1 = 1) ↔ (bv.dim d).extent = 1 := by unfold DimVal.extent; split <;> omega
    have hOrElse : ∀ (lhs e : Expr) (val : Int), evalExpr rtEnv.exprFns (fun _ => true) env st lhs = .ok (.int val, st) →
        ((bv.dim d).extent ≠ 1 → isPureExpr e = true ∧ evalPureInt rtEnv.exprFns env e = .ok val) →
        evalExpr rtEnv.exprFns (fun _ => true) env st (Expr.orElse [Expr.eq (.bufExtent v d) (.const 1), Expr.eq lhs e]) = .ok (.int 1, st) := by
      intro lhs e val hLhs hNe
      have hEqExt := evalExpr_binOp_int (op := .eq) hEvExt (b := .const 1) (y := 1) (by simp [evalExpr])
      simp only [Expr.orElse, List.map, evalExpr, evalShortCircuit, bind, Except.bind]
      rw [show Expr.eq (.bufExtent v d) (.const 1) = .binOp .eq (.bufExtent v d) (.const 1) from rfl, hEqExt]
      by_cases hExt1 : (bv.dim d).extent = 1
      · simp [evalIntBinOp, hExt1Iff.mpr hExt1, ofBool, RuntimeVal.isTruthy]
      · obtain ⟨hpE, hEvE⟩ := hNe hExt1
        have hMNe1 : ((bv.dim d).max - (bv.dim d).min + 1 == 1) = false := beq_false_of_ne (fun h => hExt1 (hExt1Iff.mp h))
        simp only [evalIntBinOp, hMNe1, ofBool, RuntimeVal.isTruthy, Bool.false_eq_true, Bool.not_false, ↓reduceIte]
        simp [hEqPure lhs e val hLhs hpE hEvE]
    simp only [List.mem_append] at hsD; rcases hsD with (((h | h) | h) | h) | h
    · cases hm : de.bounds.min with | none => simp [hm] at h | some e =>
      simp only [hm, List.mem_singleton] at h; exact ⟨_, .int 1, h, hEqPure _ e _ (by simp [Expr.bufMin, evalExpr, hlk, evalBufField]) (hpMin e hm) (hMin e hm), rfl⟩
    · cases hM : de.bounds.max with | none => simp [hM] at h | some e =>
      simp only [hM, List.mem_singleton] at h; exact ⟨_, .int 1, h, hEqPure _ e _ (by simp [Expr.bufMax, evalExpr, hlk, evalBufField]) (hpMax e hM) (hMax e hM), rfl⟩
    · cases hS : de.stride with | none => simp [hS] at h | some e =>
      simp only [hS, List.mem_singleton] at h; exact ⟨_, .int 1, h, hOrElse _ e _ (by simp [Expr.bufStride, evalExpr, hlk, evalBufField]) (fun hne => ⟨hpStr e hS, hStr hne e hS⟩), rfl⟩
    · cases hF : de.foldFactor with | none => simp [hF] at h | some e =>
      simp only [hF, List.mem_singleton] at h; exact ⟨_, .int 1, h, hOrElse _ e _ (by simp [Expr.bufFoldFactor, evalExpr, hlk, evalBufField]) (fun hne => ⟨hpFold e hF, hFold hne e hF⟩), rfl⟩
    · cases isOut with | false => simp at h | true =>
      simp only [↓reduceIte, List.mem_singleton] at h
      have hOr := evalExpr_or_bool
        (by simp [Expr.le, Expr.bufFoldFactor, evalExpr, hlk, evalBufField, evalBinOp, evalIntBinOp, bind, Except.bind] :
          evalExpr rtEnv.exprFns (fun _ => true) env st (.le (.bufFoldFactor v d) (.const 0)) = .ok (.int (ofBool (decide ((bv.dim d).foldFactor ≤ 0))), st))
        (by simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) hEvExt (by simp [Expr.bufFoldFactor, evalExpr, hlk, evalBufField]) :
          evalExpr rtEnv.exprFns (fun _ => true) env st (.le (.bufExtent v d) (.bufFoldFactor v d)) = .ok (.int (ofBool (decide ((bv.dim d).max - (bv.dim d).min + 1 ≤ (bv.dim d).foldFactor))), st))
      have hTr : (decide ((bv.dim d).foldFactor ≤ 0) || decide ((bv.dim d).max - (bv.dim d).min + 1 ≤ (bv.dim d).foldFactor)) = true := by
        simp_bool; exact (hOutF rfl).imp_right fun hLeF => by unfold DimVal.extent at hLeF; split at hLeF <;> omega
      rw [hTr] at hOr; exact ⟨_, _, h, hOr, by simp [evalExpr_ofBool_truthy]⟩

/-- Helper: binding output coords of `o` preserves `Sanitizer.EnvSoundAt` (from `[]` to `o.dims`). -/
theorem sanEnv_bindOutputCoords_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv : Env}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    {f : Func} (hf : f ∈ spec.funcs) {o : FuncOutput} (ho : o ∈ f.outputs) (c : Coord) :
    ap.sanitizer.EnvSoundAt fnEnv o.dims (bindOutputCoords rootEnv o.dims c) sanEnv (bindOutputCoords sanEnv o.dims c) := by
  have hv := ha.resolved_valid; obtain ⟨_, _, _, hDisj, _⟩ := hv.funcs_outputs_valid f hf o ho
  have hDimVars : ∀ dv ∈ o.dims, dv.id < ap.sanitizer.initVarId ∧ dv ∉ ap.sanitizer.externalSyms := fun dv hdv => by
    have hD := hDisj dv hdv
    refine ⟨?_, by rw [ha.san_ext, List.mem_append]; push Not; exact ⟨hD.1, hD.2.1⟩⟩
    rw [ha.san_init, hv.nextVarId_eq]; unfold LoopNest.size
    have h1 : dv.id ≤ funcOutputMaxVarId o := foldl_max_mem_le (fun v : Var => v.id) hdv
    have h2 : funcOutputMaxVarId o ≤ funcMaxVarId f := Nat.le_trans (foldl_max_mem_le funcOutputMaxVarId ho) (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
    have h3 : funcMaxVarId f ≤ specMaxVarId spec := mem_funcs_le_specMaxVarId hf; omega
  suffices ∀ (ps : List (Var × Nat)) (locs : List Var) (rE cE : Env),
      (∀ p ∈ ps, p.1.id < ap.sanitizer.initVarId ∧ p.1 ∉ ap.sanitizer.externalSyms) →
      ap.sanitizer.EnvSoundAt fnEnv locs rE sanEnv cE →
      ap.sanitizer.EnvSoundAt fnEnv (ps.map Prod.fst ++ locs)
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) rE) sanEnv
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) cE) by
    have h := this o.dims.zipIdx [] rootEnv sanEnv (fun p hp => hDimVars p.1 (List.mem_of_getElem? (getElem?_of_mem_zipIdx hp))) hSan
    rwa [show o.dims.zipIdx.map Prod.fst ++ [] = o.dims from by simp only [List.append_nil]; apply List.ext_getElem (by simp); intro i _ _; simp] at h
  intro ps; induction ps with
  | nil => intro _ _ _ _ hs; simpa using hs
  | cons p rest ih =>
    intro locs rE cE hps hs; have hp := hps p List.mem_cons_self
    obtain ⟨hwf, hExtL, hCR, hSR, hRepl⟩ :=
      ih (p.1 :: locs) (rE.set p.1 (.int (c.getD p.2 0))) (cE.set p.1 (.int (c.getD p.2 0)))
        (fun q hq => hps q (List.mem_cons_of_mem _ hq)) (hs.set_local hp.1 hp.2 (.int (c.getD p.2 0)))
    have hMem : ∀ z, z ∈ (p :: rest).map Prod.fst ++ locs ↔ z ∈ rest.map Prod.fst ++ p.1 :: locs := fun z => by
      simp [List.mem_append, List.mem_cons, or_left_comm]
    exact ⟨hwf, fun x hx hm => hExtL x hx ((hMem x).mp hm), hCR, fun v hvL hvN => hSR v hvL fun hm => hvN ((hMem v).mpr hm), hRepl⟩

/-- Helper: `bindOutputCoords curEnv o.dims c` agrees with `bindOutputCoords sanEnv o.dims c`
    on every variable in `OkVarAtScope spec sched san 0`. -/
theorem bindOutputCoords_agreeOn_scope0 {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {curEnv sanEnv : Env}
    (hAg0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (dims : List Var) (c : Coord) :
    ∀ v, OkVarAtScope spec sched san 0 v →
      (bindOutputCoords curEnv dims c) v = (bindOutputCoords sanEnv dims c) v := by
  suffices ∀ (ps : List (Var × Nat)) (e₁ e₂ : Env), (∀ v, OkVarAtScope spec sched san 0 v → e₁ v = e₂ v) →
      ∀ v, OkVarAtScope spec sched san 0 v → (ps.foldl (fun e (w, i) => e.set w (.int (c.getD i 0))) e₁) v =
        (ps.foldl (fun e (w, i) => e.set w (.int (c.getD i 0))) e₂) v from this dims.zipIdx curEnv sanEnv hAg0
  intro ps; induction ps with
  | nil => intro _ _ h; exact h
  | cons p rest ih => intro e₁ e₂ h; exact ih _ _ fun w hw => by by_cases hwp : w = p.1 <;> simp [Env.set, hwp, h w hw]

/-- Bridge sanitized `sinp.bounds` evaluated at `bindOutputCoords curEnv o.dims c` to original
    `sinp.orig.bounds` evaluated at `bindOutputCoords rootEnv o.dims c` (for ANY output `o` of `sf`). -/
theorem evalPureBox_sanBounds_eq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {o : FuncOutput} (ho : o ∈ sf.orig.outputs) (c : Coord) :
    evalPureBox fnEnv (bindOutputCoords curEnv o.dims c) sinp.bounds =
      evalPureBox fnEnv (bindOutputCoords rootEnv o.dims c) sinp.orig.bounds := by
  have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨_, hIP⟩ := sanInput_props ha hsf hsinp
  have hSanHead : ap.sanitizer.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD [])
      (bindOutputCoords rootEnv o.dims c) sanEnv (bindOutputCoords sanEnv o.dims c) := by
    cases hOuts : sf.orig.outputs with
    | nil => exact False.elim (hv.funcs_outputs_nonempty sf.orig hfMem hOuts)
    | cons o0 _ =>
      have ho0 : o0 ∈ sf.orig.outputs := by simp [hOuts]
      obtain ⟨hwf, hExtL, hCR, hSR, hRepl⟩ := sanEnv_bindOutputCoords_sound ha hSan hfMem ho c
      exact ⟨hwf, fun x hx hm => hExtL x hx (hv.funcs_dims_homog sf.orig hfMem o ho o0 ho0 x hm),
        hCR, fun v hvLt hvNL => hSR v hvLt (fun hm => hvNL (hv.funcs_dims_homog sf.orig hfMem o0 ho0 o ho v hm)), hRepl⟩
  rw [evalPureBox_agreeOn_scope hIP.bounds_safe (bindOutputCoords_agreeOn_scope0 hAg0 o.dims c)]
  exact (@SanFuncInputProps.eval_bounds _ _ _ _ _ hIP) hSanHead

/-- Per-dimension soundness of `computeInputBounds` (does not require other dimensions of
    `computeInputBounds` to evaluate cleanly — critical for constant buffers with broadcast dims). -/
theorem computeInputBounds_dim_sound {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {inp : FuncInput} {outBoxes : List BoxExpr}
    {evalOutBoxes : List (List (Option Int × Option Int))}
    (hLen : outBoxes.length = f.outputs.length)
    (hEvalLen : evalOutBoxes.length = outBoxes.length)
    (hBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesEval : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxes[k]? = some ob → evalOutBoxes[k]? = some eob →
      evalPureBox fnEnv ρ ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi))
    (hBoundsSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hCropSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {j : Nat} {o : FuncOutput} {eob : List (Option Int × Option Int)}
    (ho : f.outputs[j]? = some o)
    (heob : evalOutBoxes[j]? = some eob)
    (hDimsUnique : o.dims.Nodup)
    (hAllDimVarsInO : ∀ o' ∈ f.outputs, ∀ v ∈ o'.dims, v ∈ o.dims)
    (hDimsInRange : ∀ d < o.dims.length, unslicedDim inp.outputSlice d < eob.length)
    {c : Coord} (hc : MathBuf.CoordInOptBox eob c)
    {d : Nat} {ib compIv : IntervalExpr} {reqIv outIv : Option Int × Option Int} {x : Int}
    (hib : inp.bounds[d]? = some ib)
    (hcomp : (computeInputBounds f inp outBoxes)[d]? = some compIv)
    (hReq : evalPureInterval fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) ib = .ok reqIv)
    (hCrop : ∀ ic, inp.inputCrop[d]? = some ic → (ic.min.isSome || ic.max.isSome) = true →
      ∃ cropIv, evalPureInterval fnEnv ρ ic = .ok cropIv ∧ OptIntervalContains cropIv x)
    (hxReq : OptIntervalContains reqIv x)
    (hOut : evalPureInterval fnEnv ρ compIv = .ok outIv) :
    OptIntervalContains outIv x := by
  let dummyInp : FuncInput := { buffer := inp.buffer, bounds := [ib], inputCrop := match inp.inputCrop[d]? with | some ic => [ic] | none => [], outputCrop := [], outputSlice := inp.outputSlice }
  have hBox1 : ∀ {env e oi}, evalPureInterval fnEnv env e = .ok oi → evalPureBox fnEnv env [e] = .ok [oi] := fun h => by
    simp [evalPureBox, List.mapM_cons, List.mapM_nil, h, bind, Except.bind, pure, Except.pure]
  have hSing : ∀ {oi}, OptIntervalContains oi x → MathBuf.CoordInOptBox [oi] [x] := fun h k _ _ hk => by cases k with | zero => simp at hk; rcases hk with rfl; exact h | succ _ => simp at hk
  have hCompEq : compIv = boundsOfIntervalWithCrop (collectSymOutputDimEnv f inp.outputSlice outBoxes) ib inp.inputCrop[d]? := by
    unfold computeInputBounds at hcomp; obtain ⟨hdLt, hIbEq⟩ := List.getElem?_eq_some_iff.mp hib
    simp only [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hdLt, Nat.zero_add, hIbEq, Option.map_some, Option.some.injEq] at hcomp; exact hcomp.symm
  have hDummyComp : evalPureBox fnEnv ρ (computeInputBounds f dummyInp outBoxes) = .ok [outIv] := by
    rw [show computeInputBounds f dummyInp outBoxes = [compIv] from by
      unfold computeInputBounds; simp only [dummyInp, List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, List.cons.injEq, and_true]; rw [hCompEq]; cases inp.inputCrop[d]? <;> rfl]
    exact hBox1 hOut
  obtain ⟨cropBox, hEvCrop, hxCrop⟩ : ∃ cropBox, evalPureBox fnEnv ρ dummyInp.inputCrop = .ok cropBox ∧ MathBuf.CoordInOptBox cropBox [x] := by
    cases hcd : inp.inputCrop[d]? with
    | none => exact ⟨[], by simp [dummyInp, hcd, evalPureBox, pure, Except.pure], fun _ _ _ h => by simp at h⟩
    | some ic =>
      by_cases hCon : (ic.min.isSome || ic.max.isSome) = true
      · obtain ⟨cropIv, hEvC, hxC⟩ := hCrop ic hcd hCon
        exact ⟨[cropIv], by simp only [dummyInp, hcd]; exact hBox1 hEvC, hSing hxC⟩
      · have ⟨hMinN, hMaxN⟩ : ic.min = none ∧ ic.max = none := by simpa using hCon
        exact ⟨[(none, none)], by simp only [dummyInp, hcd]; exact hBox1 ((evalPureInterval_iff ..).mpr (by simp [hMinN, hMaxN, OptEndpointEval])), hSing (by simp [OptIntervalContains])⟩
  exact computeInputBounds_sound hLen hEvalLen hBoxesSafe hBoxesEval (inp := dummyInp)
    (fun iv hiv => by simp [dummyInp] at hiv; subst iv; exact hBoundsSafe ib (List.mem_of_getElem? hib))
    (fun ic hic => by cases hcd : inp.inputCrop[d]? <;> simp [dummyInp, hcd] at hic; subst ic; exact hCropSafe _ (List.mem_of_getElem? hcd))
    ho heob hDimsUnique hAllDimVarsInO hDimsInRange hc
    (reqBox := [reqIv]) (by simp only [dummyInp]; exact hBox1 hReq) hEvCrop hDummyComp (cIn := [x]) (hSing hxReq) hxCrop 0 outIv.1 outIv.2 rfl

/-- Helper: `evalPureBox` on `List.replicate n emptyIntervalExpr` always succeeds cleanly. -/
theorem evalPureBox_replicate_empty (fnEnv : PureExprEnv) (env : Env) :
    ∀ n : Nat, evalPureBox fnEnv env (List.replicate n emptyIntervalExpr) =
      .ok (List.replicate n (some 1, some 0))
  | 0 => rfl
  | n + 1 => by
    have hE : evalPureInterval fnEnv env emptyIntervalExpr = .ok (some 1, some 0) := by
      simp [emptyIntervalExpr, evalPureInterval, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
    have ih := evalPureBox_replicate_empty fnEnv env n
    simp only [List.replicate_succ, evalPureBox, List.mapM_cons, hE, bind, Except.bind, pure, Except.pure] at ih ⊢; rw [ih]

/-- Helper: `evalPureBox` on `boxIntersect a b` always succeeds when `a` and `b` both evaluate
    cleanly and `b` is `BoxSafe (fun _ => True)`. -/
theorem evalPureBox_boxIntersect_ok {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    {eA eB : List (Option Int × Option Int)}
    (hSafeB : BoxSafe (fun _ => True) b)
    (hEvA : evalPureBox fnEnv env a = .ok eA) (hEvB : evalPureBox fnEnv env b = .ok eB) :
    ∃ eI, evalPureBox fnEnv env (boxIntersect a b) = .ok eI := by
  obtain ⟨_, hMapA⟩ := evalPureBox_getElem?_ok hEvA; obtain ⟨_, hMapB⟩ := evalPureBox_getElem?_ok hEvB
  apply evalPureBox_of_getElem?_ok; intro d iv hd
  have hdLt : d < max a.length b.length := by simpa [boxIntersect] using (List.getElem?_eq_some_iff.mp hd).1
  simp only [boxIntersect, List.getElem?_map, List.getElem?_range hdLt, Option.map_some, Option.some.injEq] at hd; subst iv
  cases haD : a[d]? <;> cases hbD : b[d]?
  · exact ⟨(none, none), rfl⟩
  · rename_i ib; obtain ⟨oiB, _, hEv⟩ := hMapB d ib hbD; exact ⟨oiB, hEv⟩
  · rename_i ia; obtain ⟨oiA, _, hEv⟩ := hMapA d ia haD; exact ⟨oiA, hEv⟩
  · rename_i ia ib; obtain ⟨_, _, hEvIa⟩ := hMapA d ia haD; obtain ⟨_, _, hEvIb⟩ := hMapB d ib hbD
    exact ⟨_, evalPureInterval_intersect (hSafeB ib (List.mem_of_getElem? hbD)) hEvIa hEvIb⟩

/-- Helper: for an unconsumed internal buffer `b`, BOTH `fp.rawBoundsAt s b.sym` and
    `fp.curBoundsAt s b.sym` evaluate cleanly at every ancestor `s` of `r`. -/
theorem scopeBounds_unconsumed_eval {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hni : b.sym ∉ spec.inputs) (hno : b.sym ∉ spec.outputs) (hnc : b.constant.isNone = true)
    (hUncon : ∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv) :
    ∀ s, spec.loops.Ancestor s r →
      ∀ rawB curB, fp.rawBoundsAt s b.sym = some rawB → fp.curBoundsAt s b.sym = some curB →
        (∃ eRaw, evalPureBox fnEnv curEnv rawB = .ok eRaw) ∧
        (∃ eCur, evalPureBox fnEnv curEnv curB = .ok eCur) := by
  have ha := hf.base_valid; have hv := ha.resolved_valid
  intro s; induction s using Nat.strong_induction_on with
  | ind s ih =>
    intro hSAnc rawB curB hRawB hCurB
    by_cases hs0 : s = 0
    · subst s
      change fp.base.scopeBoundsAt 0 b.sym = some rawB at hRawB; change fp.base.scopeBoundsAt 0 b.sym = some curB at hCurB
      rw [ha.rootBounds_unconsumed b hb hni hno hnc hUncon, Option.some.injEq] at hRawB hCurB; subst rawB; subst curB
      exact ⟨⟨_, evalPureBox_replicate_empty fnEnv curEnv b.dims.length⟩, ⟨_, evalPureBox_replicate_empty fnEnv curEnv b.dims.length⟩⟩
    · have hs1 : 1 ≤ s := Nat.pos_of_ne_zero hs0
      have hsLt : s < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hSAnc
      have hParLtS : spec.loops.parentOf s < s := LoopNest.parentOf_lt hv.tree_wf hs0 hsLt
      have hParAncR := LoopNest.Ancestor.trans (LoopNest.Ancestor.step hs0 (LoopNest.Ancestor.refl _)) hSAnc
      obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete s hs1 hsLt
      obtain ⟨_, _, hsv⟩ := ha.scopeValid_of_find hs1 hsLt hSa
      obtain ⟨parRaw, parCur, hParRaw, hParCur, _, _, _, hParCurSafe, _⟩ := hf.bounds_complete (spec.loops.parentOf s) (Nat.lt_trans hParLtS hsLt) b hb
      have hRel := hf.bounds_rel_parent s hs1 hsLt sa sfi hSa hSfi b hb parRaw parCur rawB curB hParRaw hParCur hRawB hCurB
      obtain ⟨⟨eParRaw, hEvParRaw⟩, ⟨eParCur, hEvParCur⟩⟩ := ih (spec.loops.parentOf s) hParLtS hParAncR parRaw parCur hParRaw hParCur
      by_cases hIsTiled : ∃ dim, (b.sym, dim) ∈ fp.base.resolved.loopCrops s
      · obtain ⟨dim, hDim⟩ := hIsTiled
        obtain ⟨pRawIv, pCurIv, hpRawIv, hpCurIv, hRawEq, hCurEq⟩ := hRel.tiled_eq dim hDim
        obtain ⟨⟨lvVal, hLv⟩, hStp, _⟩ := hAncLV s hs1 hSAnc; obtain ⟨stpVal, hStpEv, _⟩ := hStp sa hSa
        set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
        have hTileEv : evalPureInterval fnEnv curEnv tile = .ok (some lvVal, some (lvVal + stpVal - 1)) := by
          have hLvEv : evalPureInt fnEnv curEnv (.var sa.loopVar) = .ok lvVal := by
            simp [evalPureInt, evalPureExpr, evalExpr, hsv.loopVar_eq, hLv, Except.map, bind, Except.bind]
          have hHiEv := evalPureInt_binOp (op := .sub) rfl (evalPureInt_binOp (op := .add) hsv.step_safe.1 hLvEv hStpEv) (evalPureInt_const fnEnv curEnv 1)
          exact (evalPureInterval_iff ..).mpr ⟨hLvEv, by simpa [tile, Expr.sub, Expr.add, evalIntBinOp, OptEndpointEval] using hHiEv⟩
        have hTileST : IntervalSafe (fun _ => True) tile :=
          ⟨fun _ he => by cases he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
           fun _ he => by cases he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hsv.step_safe.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hsv.step_safe.2.1], fun _ _ => trivial⟩⟩
        have hSetTile : ∀ (pBox : BoxExpr) (eP : List (Option Int × Option Int)) (piv : IntervalExpr),
            evalPureBox fnEnv curEnv pBox = .ok eP → pBox[dim]? = some piv →
            ∃ eOut, evalPureBox fnEnv curEnv (pBox.set dim (IntervalExpr.intersect piv tile)) = .ok eOut := fun pBox _ piv hEvP hpiv => by
          obtain ⟨_, hMapP⟩ := evalPureBox_getElem?_ok hEvP; obtain ⟨_, _, hEvPiv⟩ := hMapP dim piv hpiv
          apply evalPureBox_of_getElem?_ok; intro d iv hd
          by_cases hdd : d = dim
          · subst d; rw [List.getElem?_set_self (List.getElem?_eq_some_iff.mp hpiv).1, Option.some.injEq] at hd; subst iv
            exact ⟨_, evalPureInterval_intersect hTileST hEvPiv hTileEv⟩
          · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd; obtain ⟨oi', _, hEv'⟩ := hMapP d iv hd; exact ⟨oi', hEv'⟩
        exact ⟨hRawEq ▸ hSetTile parRaw eParRaw pRawIv hEvParRaw hpRawIv, hCurEq ▸ hSetTile parCur eParCur pCurIv hEvParCur hpCurIv⟩
      · push Not at hIsTiled; obtain ⟨hRawCases, hCurCases⟩ := hRel.untiled_unconsumed hIsTiled hno hnc hUncon
        exact ⟨by rcases hRawCases with rfl | rfl; exact ⟨eParRaw, hEvParRaw⟩; exact ⟨_, evalPureBox_replicate_empty fnEnv curEnv b.dims.length⟩,
               by rcases hCurCases with rfl | rfl | rfl
                  · exact ⟨eParCur, hEvParCur⟩
                  · exact ⟨_, evalPureBox_replicate_empty fnEnv curEnv b.dims.length⟩
                  · exact evalPureBox_boxIntersect_ok (boxSafe_true_of_foldScope hParCurSafe) (evalPureBox_replicate_empty fnEnv curEnv b.dims.length) hEvParCur⟩

/-- Helper: lift `evalPureBox` of all outputs of `sf` (`fp.curBoundsAt r`) up to any ancestor `anc` of `r`
    (handling both used buffers via `curBounds_to_anc` and unused dead outputs via
    `scopeBounds_unconsumed_eval` + `bounds_rel_parent`). -/
theorem evalOutBoxes_to_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {sf : SanitizedFunc} (hsf : sf ∈ fp.base.sanFuncs)
    {r anc : LoopRef} (hr : r < spec.loops.size) (hAnc : spec.loops.Ancestor anc r)
    (hFInt : FoldIntEnv fp r curEnv)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    (hOBR : sf.orig.outputs.mapM (fun o => fp.curBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob) :
    ∃ (outBoxesA : List BoxExpr) (eOutBoxesA : List (List (Option Int × Option Int))),
      sf.orig.outputs.mapM (fun o => fp.curBoundsAt anc o.buffer) = some outBoxesA ∧
      outBoxesA.length = sf.orig.outputs.length ∧
      eOutBoxesA.length = outBoxesA.length ∧
      (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
        outBoxesA[k]? = some ob → eOutBoxesA[k]? = some eob →
        evalPureBox fnEnv curEnv ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi)) ∧
      (∀ (k : Nat) (eobR eobA : List (Option Int × Option Int)),
        eOutBoxesR[k]? = some eobR → eOutBoxesA[k]? = some eobA →
        ∀ c : Coord, MathBuf.CoordInOptBox eobR c → MathBuf.CoordInOptBox eobA c) := by
  have ha := hf.base_valid; have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  have hAncLt : anc < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hAnc
  obtain ⟨hLenOBR, hAllOBR⟩ := list_mapM_option_eq_some_iff.mp hOBR
  have hPerOut : ∀ (k : Nat) (hk : k < sf.orig.outputs.length),
      ∃ obA eobA, fp.curBoundsAt anc (sf.orig.outputs[k]'hk).buffer = some obA ∧ evalPureBox fnEnv curEnv obA = .ok eobA ∧
        (∀ oi ∈ eobA, ∃ lo hi, oi = (some lo, some hi)) ∧
        ∀ eobR, eOutBoxesR[k]? = some eobR → ∀ c : Coord, MathBuf.CoordInOptBox eobR c → MathBuf.CoordInOptBox eobA c := by
    intro k hk; set o := sf.orig.outputs[k]; have ho : o ∈ sf.orig.outputs := List.getElem_mem hk
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    have hni : bo.sym ∉ spec.inputs := fun hIn => by obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bo.sym hIn; exact hNoOut sf.orig hfMem o ho hboMem.2.symm
    have hnc : bo.constant.isNone = true := by
      cases hcb : bo.constant with | none => rfl | some _ => exact absurd hboMem.2.symm ((hv.buffers_disjoint_args_lets bo hboMem.1).2.2 (by simp [hcb]) sf.orig hfMem o ho)
    have hGetR := hAllOBR k o (outBoxesR[k]'(by omega)) (List.getElem?_eq_getElem hk) (List.getElem?_eq_getElem (by omega))
    have hEvK := hEvR k (outBoxesR[k]'(by omega)) (eOutBoxesR[k]'(by omega)) (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem (by omega))
    obtain ⟨_, obA, _, hObA, _, _, _, _, hBndA⟩ := hf.bounds_complete anc hAncLt bo hboMem.1
    obtain ⟨eA, hEvA, hSubA⟩ : ∃ eA, evalPureBox fnEnv curEnv obA = .ok eA ∧
        ∀ c, MathBuf.CoordInOptBox (eOutBoxesR[k]'(by omega)) c → MathBuf.CoordInOptBox eA c := by
      by_cases hLive : bo.sym ∈ spec.outputs ∨ bo.constant.isSome = true ∨ ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = bo.sym
      · obtain ⟨ancBox, eAnc, hAncB, hEvAnc, hSubAnc⟩ := curBounds_to_anc hf hboMem.1 hni hr hAnc hFInt hAncLV hLive
          (outBoxesR[k]'(by omega)) (eOutBoxesR[k]'(by omega)) (hboMem.2.symm ▸ hGetR) hEvK
        rw [hObA, Option.some.injEq] at hAncB; exact ⟨eAnc, hAncB ▸ hEvAnc, hSubAnc⟩
      · push Not at hLive; obtain ⟨hno, _, hUncon⟩ := hLive
        have hEvAll := scopeBounds_unconsumed_eval hf hboMem.1 hni hno hnc hUncon hr hAncLV
        have hChain : ∀ s, spec.loops.Ancestor anc s → spec.loops.Ancestor s r → ∀ boxS eS, fp.curBoundsAt s bo.sym = some boxS →
            evalPureBox fnEnv curEnv boxS = .ok eS → ∃ eA, evalPureBox fnEnv curEnv obA = .ok eA ∧ ∀ c, MathBuf.CoordInOptBox eS c → MathBuf.CoordInOptBox eA c := by
          intro s; induction s using Nat.strong_induction_on with | ind s ih =>
          intro hAncS hSR boxS eS hBoxS hEvS
          by_cases hEq : anc = s
          · subst s; rw [hObA, Option.some.injEq] at hBoxS; exact ⟨eS, hBoxS ▸ hEvS, fun _ hc => hc⟩
          · obtain ⟨hs0, hAncPar⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hAncS
            have hs1 : 1 ≤ s := Nat.pos_of_ne_zero hs0; have hsLt := LoopNest.Ancestor_lt_size hv.tree_wf hr hSR
            have hParLtS := LoopNest.parentOf_lt hv.tree_wf hs0 hsLt
            have hParAncR := LoopNest.Ancestor.trans (LoopNest.Ancestor.step hs0 (LoopNest.Ancestor.refl _)) hSR
            obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete s hs1 hsLt
            obtain ⟨parRaw, parCur, hParRaw, hParCur, _⟩ := hf.bounds_complete (spec.loops.parentOf s) (Nat.lt_trans hParLtS hsLt) bo hboMem.1
            obtain ⟨rawS, curS', hRawS, hCurS', _⟩ := hf.bounds_complete s hsLt bo hboMem.1
            rw [hBoxS, Option.some.injEq] at hCurS'; subst curS'
            obtain ⟨_, ⟨ePar, hEvPar⟩⟩ := hEvAll (spec.loops.parentOf s) hParAncR parRaw parCur hParRaw hParCur
            have hCov := (hf.bounds_rel_parent s hs1 hsLt sa sfi hSa hSfi bo hboMem.1 parRaw parCur rawS boxS hParRaw hParCur hRawS hBoxS).cur_covers_parent hni fnEnv curEnv eS ePar hEvS hEvPar
            obtain ⟨eA, hEvA, hSubA⟩ := ih (spec.loops.parentOf s) hParLtS hAncPar hParAncR parCur ePar hParCur hEvPar
            exact ⟨eA, hEvA, fun c hc => hSubA c (hCov c hc)⟩
        exact hChain r hAnc (LoopNest.Ancestor.refl r) (outBoxesR[k]'(by omega)) (eOutBoxesR[k]'(by omega)) (hboMem.2.symm ▸ hGetR) hEvK
    exact ⟨obA, eA, hboMem.2 ▸ hObA, hEvA, evalPureBox_bounded hEvA (hBndA hni).2,
      fun eobR heobR c hc => hSubA c (Option.some.inj (heobR.symm.trans (List.getElem?_eq_getElem (by omega))) ▸ hc)⟩
  let outBoxesA := List.ofFn fun i : Fin sf.orig.outputs.length => (hPerOut i.1 i.2).choose
  let eOutBoxesA := List.ofFn fun i : Fin sf.orig.outputs.length => (hPerOut i.1 i.2).choose_spec.choose
  refine ⟨outBoxesA, eOutBoxesA, list_mapM_option_eq_some_iff.mpr ⟨by simp [outBoxesA], fun k o b ho hb => ?_⟩,
    by simp [outBoxesA], by simp [outBoxesA, eOutBoxesA], fun k ob eob hob heob => ?_, fun k eobR eobA heobR heobA c hc => ?_⟩
  · obtain ⟨hk, rfl⟩ := List.getElem?_eq_some_iff.mp ho
    simp only [outBoxesA, List.getElem?_ofFn, hk, ↓reduceDIte, Option.some.injEq] at hb; exact hb ▸ (hPerOut k hk).choose_spec.choose_spec.1
  · have hk : k < sf.orig.outputs.length := by simpa [outBoxesA] using (List.getElem?_eq_some_iff.mp hob).1
    simp only [outBoxesA, eOutBoxesA, List.getElem?_ofFn, hk, ↓reduceDIte, Option.some.injEq] at hob heob
    subst ob; subst eob; have hSp := (hPerOut k hk).choose_spec.choose_spec; exact ⟨hSp.2.1, hSp.2.2.1⟩
  · have hk : k < sf.orig.outputs.length := by simpa [eOutBoxesA] using (List.getElem?_eq_some_iff.mp heobA).1
    simp only [eOutBoxesA, List.getElem?_ofFn, hk, ↓reduceDIte, Option.some.injEq] at heobA
    exact heobA ▸ (hPerOut k hk).choose_spec.choose_spec.2.2.2 eobR heobR c hc

mutual
theorem exprBeq_refl : ∀ e : Expr, exprBeq e e = true
  | .var _ | .bufField _ _ | .const _ | .constBuf _ => by simp [exprBeq]
  | .letE lets body => by simp [exprBeq, exprLetsBeq_refl lets, exprBeq_refl body]
  | .binOp _ a b => by simp [exprBeq, exprBeq_refl a, exprBeq_refl b]
  | .not a => by simp [exprBeq, exprBeq_refl a]
  | .select c t f => by simp [exprBeq, exprBeq_refl c, exprBeq_refl t, exprBeq_refl f]
  | .intrinsic _ args => by simp [exprBeq, exprOptListBeq_refl args]
  | .call _ args => by simp [exprBeq, exprListBeq_refl args]
theorem exprLetsBeq_refl : ∀ lets : List (Var × Expr), exprLetsBeq lets lets = true
  | [] => by simp [exprLetsBeq]
  | (_, e) :: rest => by simp [exprLetsBeq, exprBeq_refl e, exprLetsBeq_refl rest]
theorem exprOptListBeq_refl : ∀ args : List (Option Expr), exprOptListBeq args args = true
  | [] => by simp [exprOptListBeq]
  | none :: rest => by simp [exprOptListBeq, exprOptListBeq_refl rest]
  | some e :: rest => by simp [exprOptListBeq, exprBeq_refl e, exprOptListBeq_refl rest]
theorem exprListBeq_refl : ∀ args : List Expr, exprListBeq args args = true
  | [] => by simp [exprListBeq]
  | e :: rest => by simp [exprListBeq, exprBeq_refl e, exprListBeq_refl rest]
end

private theorem foldl_monotone_hit {α β : Type _} (f : β → α → β) (P : β → Prop) (Q : α → Prop)
    (hPres : ∀ acc a, P acc → P (f acc a)) (hHit : ∀ acc a, Q a → P (f acc a)) :
    ∀ (xs : List α) (acc : β), (P acc ∨ ∃ a ∈ xs, Q a) → P (xs.foldl f acc)
  | [], _, Or.inl h => h
  | [], _, Or.inr ⟨_, hm, _⟩ => nomatch hm
  | a :: rest, acc, h => foldl_monotone_hit f P Q hPres hHit rest (f acc a) <| by
      rcases h with h | ⟨x, hx, hqx⟩
      · exact Or.inl (hPres acc a h)
      · rcases List.mem_cons.mp hx with rfl | hxR
        · exact Or.inl (hHit acc x hqx)
        · exact Or.inr ⟨x, hxR, hqx⟩

private theorem dimEnvLookup_updateDimEnv_isSome (de : List (Var × IntervalExpr)) (dv : Var)
    (iv0 : IntervalExpr) (w : Var) :
    (dimEnvLookup (updateDimEnv de dv iv0) w).isSome = (w == dv || (dimEnvLookup de w).isSome) := by
  induction de with
  | nil => by_cases h : dv = w <;> (try subst h) <;> simp [updateDimEnv, dimEnvLookup, beq_false_of_ne, Ne.symm, *]
  | cons p rest ih =>
    rcases p with ⟨k0, prev⟩
    by_cases hk : k0 = dv <;> by_cases hw : k0 = w <;> subst_vars <;>
      simp_all [updateDimEnv, dimEnvLookup, beq_false_of_ne, Ne.symm]

private theorem dimEnvLookup_collectSymOutputDimEnv_isSome {f : Func} {slices : List (Option Expr)}
    {outBoxes : List BoxExpr} {j : Nat} {o : FuncOutput} {ob : BoxExpr} {v : Var}
    (ho : f.outputs[j]? = some o) (hob : outBoxes[j]? = some ob) (hv : v ∈ o.dims)
    (hLt : ∀ dm < o.dims.length, unslicedDim slices dm < ob.length) :
    (dimEnvLookup (collectSymOutputDimEnv f slices outBoxes) v).isSome = true := by
  have hInner := fun (ob' : BoxExpr) => foldl_monotone_hit
    (fun env' (p : Var × Nat) => match ob'[unslicedDim slices p.2]? with | some iv0 => updateDimEnv env' p.1 iv0 | none => env')
    (fun e => (dimEnvLookup e v).isSome = true) (fun p => p.1 = v ∧ (ob'[unslicedDim slices p.2]?).isSome = true)
    (fun acc p h => by cases ob'[unslicedDim slices p.2]? <;> simp [dimEnvLookup_updateDimEnv_isSome, h])
    (fun acc p hp => by cases hG : ob'[unslicedDim slices p.2]? with | none => simp [hG] at hp | some _ => simp [dimEnvLookup_updateDimEnv_isSome, hp.1])
  refine foldl_monotone_hit _ (fun e => (dimEnvLookup e v).isSome = true)
    (fun p : FuncOutput × BoxExpr => v ∈ p.1.dims ∧ ∀ dm < p.1.dims.length, (p.2[unslicedDim slices dm]?).isSome = true)
    (fun acc p h => hInner p.2 p.1.dims.zipIdx acc (Or.inl h))
    (fun acc p hp => by
      obtain ⟨dm, hdm, hgdm⟩ := List.getElem_of_mem hp.1
      exact hInner p.2 p.1.dims.zipIdx acc (Or.inr ⟨(v, dm), mem_zipIdx_of_getElem? (by rw [List.getElem?_eq_getElem hdm, hgdm]), rfl, hp.2 dm hdm⟩))
    (f.outputs.zip outBoxes) [] (Or.inr ?_)
  obtain ⟨hjO, rfl⟩ := List.getElem?_eq_some_iff.mp ho; obtain ⟨hjB, rfl⟩ := List.getElem?_eq_some_iff.mp hob
  have hjZ : j < (f.outputs.zip outBoxes).length := by simp; omega
  exact ⟨(f.outputs[j], outBoxes[j]), by have := List.getElem_mem hjZ; rwa [List.getElem_zip] at this,
    hv, fun dm hdm => by rw [List.getElem?_eq_getElem (hLt dm hdm)]; rfl⟩

private theorem rawBoundsOfExpr_select_inv (dimBounds : Var → Option IntervalExpr) (e : Expr)
    (hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) e = true) (c t f : Expr)
    (h : (rawBoundsOfExpr dimBounds e).min = some (.select c t f) ∨
         (rawBoundsOfExpr dimBounds e).max = some (.select c t f)) :
    ∃ v iv, e = .var v ∧ dimBounds v = some iv ∧
      (iv.min = some (.select c t f) ∨ iv.max = some (.select c t f)) := by
  unfold rawBoundsOfExpr at h
  simp only [hUses, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
  split at h
  case h_2 v =>
    cases hLk : dimBounds v with
    | none => simp only [hLk, Option.some.injEq, reduceCtorEq, or_self] at h
    | some iv => rw [hLk] at h; exact ⟨v, iv, rfl, hLk, h⟩
  all_goals
    rcases h with h | h
    all_goals
      try simp only [IntervalExpr.union] at h
      (try split at h) <;>
        simp only [IntervalExpr.all, Option.bind_eq_some_iff, Option.map_eq_some_iff, Option.some.injEq,
          Expr.add, Expr.sub, Expr.min, Expr.max, Expr.div, reduceCtorEq, exists_false, and_false] at h

private theorem guardIntervalByEmpty_eval {fnEnv : PureExprEnv} {curEnv : Env}
    {cond : Expr} {vc : Int} {iv : IntervalExpr} {oi : Option Int × Option Int}
    (hCond : evalPureInt fnEnv curEnv cond = .ok vc) (hPure : isPureExpr cond = true)
    (hEv : evalPureInterval fnEnv curEnv iv = .ok oi) :
    ∃ oi', evalPureInterval fnEnv curEnv (guardIntervalByEmpty cond iv) = .ok oi' := by
  unfold guardIntervalByEmpty
  cases hCm : iv.min with | none => exact ⟨oi, hEv⟩ | some lo =>
  cases hCM : iv.max with | none => exact ⟨oi, hEv⟩ | some hi =>
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv curEnv iv oi.1 oi.2).mp hEv
  rw [hCm] at hLo; rw [hCM] at hHi
  cases h1 : oi.1 <;> cases h2 : oi.2 <;> simp only [h1, h2, OptEndpointEval] at hLo hHi
  have hCondEv := evalExpr_of_evalPureExpr (td := fun _ => false) (st := {}) hPure (evalPureInt_eq_ok_iff.mp hCond)
  have hSel : ∀ (tVal : Int) (fE : Expr) (fV : Int), evalPureInt fnEnv curEnv fE = .ok fV →
      ∃ w, evalPureInt fnEnv curEnv (.select cond (.const tVal) fE) = .ok w := fun tVal fE fV hF => by
    have hStep : evalExpr fnEnv (fun _ => false) curEnv {} (.select cond (.const tVal) fE) =
        if (RuntimeVal.int vc).isTruthy then evalExpr fnEnv (fun _ => false) curEnv {} (.const tVal)
        else evalExpr fnEnv (fun _ => false) curEnv {} fE := by simp [evalExpr, bind, Except.bind, hCondEv]
    unfold evalPureInt evalPureExpr; rw [hStep]
    split
    · exact ⟨tVal, by simp [evalExpr, Except.map, bind, Except.bind]⟩
    · exact ⟨fV, hF⟩
  obtain ⟨w1, hw1⟩ := hSel 1 lo _ hLo; obtain ⟨w2, hw2⟩ := hSel 0 hi _ hHi
  exact ⟨(some w1, some w2), (evalPureInterval_iff ..).mpr ⟨hw1, hw2⟩⟩

/-- Soundness of `stripEmptyGuardReqAux` on any dimension of `computeInputBounds`:
    if `stripEmptyGuardReqAux k rawIn[d]` evaluates cleanly to `oiSub`, then `rawIn[d]`
    itself evaluates cleanly, and hence `oiSub` contains `cSrc.getD d 0`. -/
theorem stripEmptyGuardReqAux_computeInputBounds_contains {fnEnv : PureExprEnv} {curEnv : Env}
    {f : Func} {inp : FuncInput} {outBoxesA : List BoxExpr}
    {eOutBoxesA : List (List (Option Int × Option Int))}
    (hLenA : outBoxesA.length = f.outputs.length)
    (hLenEA : eOutBoxesA.length = outBoxesA.length)
    (hBoxesSafe : ∀ ob ∈ outBoxesA, BoxSafe (fun _ => True) ob)
    (hEvA : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesA[k]? = some ob → eOutBoxesA[k]? = some eob →
      evalPureBox fnEnv curEnv ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi))
    (hBSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hICSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {j : Nat} {o : FuncOutput} {eobA : List (Option Int × Option Int)}
    (ho : f.outputs[j]? = some o) (hEobA : eOutBoxesA[j]? = some eobA)
    (hDimsNd : o.dims.Nodup)
    (hDimsHomog : ∀ o' ∈ f.outputs, ∀ v ∈ o'.dims, v ∈ o.dims)
    (hUnslLt : ∀ d' < o.dims.length, unslicedDim inp.outputSlice d' < eobA.length)
    {c cSrc : Coord} (hcA : MathBuf.CoordInOptBox eobA c)
    {reqBox cropBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords inp.outputSlice c)) inp.bounds = .ok reqBox)
    (hCrop : evalPureBox fnEnv curEnv inp.inputCrop = .ok cropBox)
    (hcReq : MathBuf.CoordInOptBox reqBox cSrc) (hcCrop : MathBuf.CoordInOptBox cropBox cSrc)
    {d : Nat} {iv : IntervalExpr} (hComp : (computeInputBounds f inp outBoxesA)[d]? = some iv)
    {k : Nat} {oiSub : Option Int × Option Int}
    (hEvSub : evalPureInterval fnEnv curEnv (stripEmptyGuardReqAux k iv) = .ok oiSub) :
    OptIntervalContains oiSub (cSrc.getD d 0) := by
  set dimEnv := collectSymOutputDimEnv f inp.outputSlice outBoxesA
  let concOutBoxes : List Box := eOutBoxesA.map (List.map fun p => ⟨p.1.getD 0, p.2.getD 0⟩)
  obtain ⟨_, hDimEnvEv⟩ := collectSymOutputDimEnv_rel_conc (f := f) (slices := inp.outputSlice)
    (concOutBoxes := concOutBoxes) (by simp [concOutBoxes, hLenEA]) hBoxesSafe fun idx sb cb hsb hcb => by
      have hIdxLt : idx < eOutBoxesA.length := by simpa [concOutBoxes] using (List.getElem?_eq_some_iff.mp hcb).1
      have hCbEq : cb = eOutBoxesA[idx].map (fun p => ⟨p.1.getD 0, p.2.getD 0⟩) := by
        rw [List.getElem?_eq_getElem (by simp [concOutBoxes, hIdxLt])] at hcb; simp only [concOutBoxes, List.getElem_map, Option.some.injEq] at hcb; exact hcb.symm
      obtain ⟨hEvIdx, hBndIdx⟩ := hEvA idx sb eOutBoxesA[idx] hsb (List.getElem?_eq_getElem hIdxLt)
      obtain ⟨hLenIdx, hMapIdx⟩ := evalPureBox_getElem?_ok hEvIdx
      refine ⟨by rw [hCbEq]; simp [hLenIdx], fun dm siv civ hsiv hciv => ?_⟩
      obtain ⟨oi, hGetOi, hEvSiv⟩ := hMapIdx dm siv hsiv; obtain ⟨lo, hi, rfl⟩ := hBndIdx oi (List.mem_of_getElem? hGetOi)
      rw [hCbEq, List.getElem?_map, hGetOi, Option.map_some, Option.some.injEq] at hciv; exact ⟨lo, hi, hEvSiv, hciv ▸ optIntervalSubset_refl _⟩
  have hjLt : j < outBoxesA.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
  have hODimInEnv : ∀ v ∈ o.dims, (dimEnvLookup dimEnv v).isSome = true := fun v hv =>
    dimEnvLookup_collectSymOutputDimEnv_isSome ho (List.getElem?_eq_getElem hjLt) hv fun dm hdm => by
      have := (evalPureBox_getElem?_ok (hEvA j outBoxesA[j] eobA (List.getElem?_eq_getElem hjLt) hEobA).1).1; have := hUnslLt dm hdm; omega
  have hdB : d < inp.bounds.length := by simpa [computeInputBounds] using (List.getElem?_eq_some_iff.mp hComp).1
  have hIvEq : iv = boundsOfIntervalWithCrop dimEnv inp.bounds[d] inp.inputCrop[d]? := by
    unfold computeInputBounds at hComp
    simp only [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hdB, Nat.zero_add, Option.map_some, Option.some.injEq] at hComp
    exact hComp.symm
  set ib := inp.bounds[d]; set crop? := inp.inputCrop[d]?
  obtain ⟨reqIv, hGetReq, hEvReq⟩ := (evalPureBox_getElem?_ok hReq).2 d ib (List.getElem?_eq_getElem hdB)
  have hRawSel : ∀ (e : Expr) (val : Int), exprHasNoBufField e = true →
      evalPureInt fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords inp.outputSlice c)) e = .ok val →
      ∀ c1 t1 f1, ((rawBoundsOfExpr (dimEnvLookup dimEnv) e).min = some (.select c1 t1 f1) ∨
                   (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max = some (.select c1 t1 f1)) →
        ∃ w : Int, evalPureInt fnEnv curEnv (.select c1 t1 f1) = .ok w := fun e val hnb hEvE c1 t1 f1 hEq => by
    by_cases hUses : exprUsesVarPred (fun v => (dimEnvLookup dimEnv v).isSome) e = true
    · obtain ⟨v, div, rfl, hLk, hSel⟩ := rawBoundsOfExpr_select_inv (dimEnvLookup dimEnv) e hUses c1 t1 f1 hEq
      obtain ⟨lo, hi, hEvDiv, _⟩ := hDimEnvEv (v, div) ((mem_dimEnv_iff_lookup (collectSymOutputDimEnv_nodup f inp.outputSlice outBoxesA)).mpr hLk)
      obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv curEnv div (some lo) (some hi)).mp hEvDiv
      rcases hSel with h | h
      · rw [h] at hLo; exact ⟨lo, hLo⟩
      · rw [h] at hHi; exact ⟨hi, hHi⟩
    · unfold rawBoundsOfExpr at hEq; simp only [hUses, Bool.not_false, ↓reduceIte] at hEq
      have hEvCurE : evalPureInt fnEnv curEnv e = .ok val := by
        unfold evalPureInt at hEvE ⊢
        rwa [← evalPureExpr_agreeOn fnEnv e fun w hwm => bindOutputCoords_not_mem curEnv o.dims _ fun hwO =>
          hUses (exprMentionsVar_imp_usesVarPred (hODimInEnv w hwO) e hnb hwm)]
      rcases hEq with h | h <;> (simp only [Option.some.injEq] at h; exact ⟨val, h ▸ hEvCurE⟩)
  set raw : IntervalExpr := ⟨ib.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
    ib.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩
  set cropped := cropRawInterval raw crop?
  have hCroppedSel : ∀ c1 t1 f1, (cropped.min = some (.select c1 t1 f1) ∨ cropped.max = some (.select c1 t1 f1)) →
      ∃ w : Int, evalPureInt fnEnv curEnv (.select c1 t1 f1) = .ok w := by
    have hRawEnd : ∀ c1 t1 f1, (raw.min = some (.select c1 t1 f1) ∨ raw.max = some (.select c1 t1 f1)) →
        ∃ w : Int, evalPureInt fnEnv curEnv (.select c1 t1 f1) = .ok w := fun c1 t1 f1 hEq => by
      obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv _ ib reqIv.1 reqIv.2).mp hEvReq
      rcases hEq with hEq | hEq
      · rw [show raw.min = ib.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min from rfl] at hEq
        cases hm : ib.min <;> cases hR : reqIv.1 <;> simp only [hm, hR, OptEndpointEval, Option.bind_none, Option.bind_some, reduceCtorEq] at hLo hEq
        exact hRawSel _ _ ((hBSafe ib (List.getElem_mem hdB)).1 _ hm).2 hLo c1 t1 f1 (Or.inl hEq)
      · rw [show raw.max = ib.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max from rfl] at hEq
        cases hM : ib.max <;> cases hR : reqIv.2 <;> simp only [hM, hR, OptEndpointEval, Option.bind_none, Option.bind_some, reduceCtorEq] at hHi hEq
        exact hRawSel _ _ ((hBSafe ib (List.getElem_mem hdB)).2 _ hM).2 hHi c1 t1 f1 (Or.inr hEq)
    intro c1 t1 f1 hEq; dsimp only [cropped, cropRawInterval] at hEq
    cases hCr : crop? with | none => rw [hCr] at hEq; exact hRawEnd c1 t1 f1 hEq | some ic =>
    simp only [hCr] at hEq; split at hEq; swap; · exact hRawEnd c1 t1 f1 hEq
    obtain ⟨oiC, _, hEvIc⟩ := (evalPureBox_getElem?_ok hCrop).2 d ic hCr
    obtain ⟨hCLo, hCHi⟩ := (evalPureInterval_iff fnEnv curEnv ic oiC.1 oiC.2).mp hEvIc
    rcases hEq with hEq | hEq
    · simp only [IntervalExpr.intersect] at hEq; cases hrm : raw.min <;> cases him : ic.min <;> simp [hrm, him, Expr.max] at hEq
      · rw [hEq] at him; rw [him] at hCLo; cases h1 : oiC.1 <;> simp only [h1, OptEndpointEval] at hCLo; exact ⟨_, hCLo⟩
      · rw [hEq] at hrm; exact hRawEnd c1 t1 f1 (Or.inl hrm)
    · simp only [IntervalExpr.intersect] at hEq; cases hrm : raw.max <;> cases him : ic.max <;> simp [hrm, him, Expr.min] at hEq
      · rw [hEq] at him; rw [him] at hCHi; cases h2 : oiC.2 <;> simp only [h2, OptEndpointEval] at hCHi; exact ⟨_, hCHi⟩
      · rw [hEq] at hrm; exact hRawEnd c1 t1 f1 (Or.inr hrm)
  have hGuardLift : ∀ (cond : Expr) (oiC : Option Int × Option Int),
      intervalEmptyGuard dimEnv ib = some cond → evalPureInterval fnEnv curEnv cropped = .ok oiC →
      ∃ oiOrig, evalPureInterval fnEnv curEnv (guardIntervalByEmpty cond cropped) = .ok oiOrig := fun cond oiC hG hEvC => by
    have hDS := collectSymOutputDimEnv_safe hBoxesSafe (f := f) (slices := inp.outputSlice)
    have hg := intervalEmptyGuard_eval hDS (fun p hp => let ⟨lo, hi, h, _⟩ := hDimEnvEv p hp; ⟨lo, hi, h⟩) (iv := ib)
    rw [hG] at hg; exact guardIntervalByEmpty_eval hg.choose_spec.1 (intervalEmptyGuard_safe hDS ib cond hG).1 hEvC
  obtain ⟨oiOrig, hEvOrig⟩ : ∃ oiOrig, evalPureInterval fnEnv curEnv iv = .ok oiOrig := by
    cases hmC : stripEmptyGuardMatch cropped with
    | some s =>
      have hPair : ∀ {c1 t1 f1 c2 t2 f2}, cropped = ⟨some (.select c1 t1 f1), some (.select c2 t2 f2)⟩ →
          ∃ oiC, evalPureInterval fnEnv curEnv cropped = .ok oiC := fun hEq => by
        obtain ⟨w1, hw1⟩ := hCroppedSel _ _ _ (Or.inl (by rw [hEq]))
        obtain ⟨w2, hw2⟩ := hCroppedSel _ _ _ (Or.inr (by rw [hEq]))
        exact ⟨(some w1, some w2), by rw [hEq]; exact (evalPureInterval_iff ..).mpr ⟨hw1, hw2⟩⟩
      obtain ⟨oiC, hEvC⟩ : ∃ oiC, evalPureInterval fnEnv curEnv cropped = .ok oiC := by
        rcases s with ⟨c0, lo0, hi0⟩ | ⟨la, ha, lb, hb⟩
        · exact hPair (stripEmptyGuardMatch_spec.1 c0 lo0 hi0 hmC)
        · exact hPair (by simpa only [emptyAwareIntervalUnion] using stripEmptyGuardMatch_spec.2 la ha lb hb hmC)
      rw [hIvEq]; unfold boundsOfIntervalWithCrop; dsimp only
      cases hG : intervalEmptyGuard dimEnv ib with | none => exact ⟨oiC, hEvC⟩ | some cond => exact hGuardLift cond oiC hG hEvC
    | none =>
      have hStripCrop : ∀ m, stripEmptyGuardReqAux m cropped = cropped := fun m => by cases m <;> simp [stripEmptyGuardReqAux, hmC]
      rw [hIvEq] at hEvSub ⊢; unfold boundsOfIntervalWithCrop at hEvSub ⊢; dsimp only at hEvSub ⊢
      cases hG : intervalEmptyGuard dimEnv ib with
      | none => simp only [hG] at hEvSub ⊢; rw [hStripCrop k] at hEvSub; exact ⟨oiSub, hEvSub⟩
      | some cond =>
        simp only [hG] at hEvSub ⊢
        cases k with | zero => exact ⟨oiSub, hEvSub⟩ | succ k' =>
        cases hCm : cropped.min <;> cases hCM : cropped.max
        case some.some lo hi =>
          have hGEq : guardIntervalByEmpty cond cropped = ⟨some (.select cond (.const 1) lo), some (.select cond (.const 0) hi)⟩ := by simp [guardIntervalByEmpty, hCm, hCM]
          have hCropEq : (⟨some lo, some hi⟩ : IntervalExpr) = cropped := by cases hC : cropped with | mk _ _ => simp only [hC] at hCm hCM; rw [hCm, hCM]
          rw [hGEq] at hEvSub; unfold stripEmptyGuardReqAux at hEvSub
          rw [show stripEmptyGuardMatch ⟨some (.select cond (.const 1) lo), some (.select cond (.const 0) hi)⟩ = some (.inl (cond, lo, hi))
            from by simp [stripEmptyGuardMatch, matchGuardEmpty?, exprBeq_refl]] at hEvSub
          dsimp only at hEvSub; rw [hCropEq, hStripCrop k'] at hEvSub; exact hGuardLift cond oiSub hG hEvSub
        all_goals
          have hGEq : guardIntervalByEmpty cond cropped = cropped := by simp only [guardIntervalByEmpty, hCm, hCM]
          rw [hGEq] at hEvSub ⊢; rw [hStripCrop (k' + 1)] at hEvSub; exact ⟨oiSub, hEvSub⟩
  exact optIntervalSubset_contains
    (stripEmptyGuardReqAux_superset k iv (computeInputBounds_safe (f := f) (inp := inp) (okVar := fun _ => True) hBoxesSafe
      (fun iv' hiv' => ⟨fun e he => let h := (hBSafe iv' hiv').1 e he; ⟨h.1, h.2, fun _ _ _ => trivial⟩,
        fun e he => let h := (hBSafe iv' hiv').2 e he; ⟨h.1, h.2, fun _ _ _ => trivial⟩⟩) hICSafe iv (List.mem_of_getElem? hComp))
      oiOrig oiSub hEvOrig hEvSub)
    (computeInputBounds_dim_sound hLenA hLenEA hBoxesSafe hEvA hBSafe hICSafe ho hEobA hDimsNd hDimsHomog hUnslLt hcA
      (List.getElem?_eq_getElem hdB) hComp hEvReq (fun ic hic _ => by obtain ⟨oiC, hGetC, hEvC⟩ := (evalPureBox_getElem?_ok hCrop).2 d ic hic; exact ⟨oiC, hEvC, hcCrop d oiC.1 oiC.2 hGetC⟩)
      (hcReq d reqIv.1 reqIv.2 hGetReq) hEvOrig)

private theorem sanInput_anc_facts {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {buf : BufferExpr} (hfb : spec.findBuffer? sinp.orig.buffer = some buf)
    {r_anc : LoopRef} (hr1 : 1 ≤ r_anc) (hrLt : r_anc < spec.loops.size)
    (hAncSf : spec.loops.Ancestor r_anc (ap.resolved.computeAt sf.orig.id)) :
    buf.sym ∉ spec.outputs ∧ (∀ dim, (buf.sym, dim) ∉ ap.resolved.loopCrops r_anc) ∧
      sf.orig.id ∈ ap.resolved.loopFuncs r_anc := by
  have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hOrigMem := (sanInput_props ha hsf hsinp).1
  refine ⟨hbm.2 ▸ hv.outputs_sinks sf.orig hfMem sinp.orig hOrigMem, fun dim hDim => ?_, by
    rw [hv.loopFuncs_eq r_anc hrLt, List.mem_filter]
    exact ⟨hv.order_mem sf.orig hfMem, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mpr hAncSf⟩⟩
  obtain ⟨_, _, _, _, _, _, _, hNoCons⟩ := (hv.loopCrops_valid r_anc hr1 hrLt).2.2 buf.sym dim hDim
  exact hNoCons sf.orig hfMem ⟨sinp.orig, hOrigMem, hbm.2.symm⟩ hAncSf

private theorem outBoxes_curBounds_safe_and_len {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {sf : SanitizedFunc} (hsf : sf ∈ fp.base.sanFuncs)
    {a : LoopRef} (haLt : a < spec.loops.size) {outBoxes : List BoxExpr}
    (hOB : sf.orig.outputs.mapM (fun o => fp.curBoundsAt a o.buffer) = some outBoxes) :
    (∀ ob ∈ outBoxes, BoxSafe (OkVarAtFoldScope fp a) ob) ∧
    ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr) (bo : BufferExpr),
      sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
      spec.findBuffer? o.buffer = some bo → ob.length = bo.dims.length := by
  have hv := hf.base_valid.resolved_valid; have hfMem := (hf.base_valid.sanFuncs_props sf hsf).orig_mem
  obtain ⟨hLen, hMapGet⟩ := list_mapM_option_eq_some_iff.mp hOB
  refine ⟨fun ob hob => ?_, fun j o ob bo ho hob hfbo => ?_⟩
  · obtain ⟨idx, hidx, hgidx⟩ := List.getElem_of_mem hob; have hidxO : idx < sf.orig.outputs.length := by omega
    obtain ⟨bm, hfbm, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hidxO)
    have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbm
    obtain ⟨_, box', _, hbox', _, _, _, hSafe', _⟩ := hf.bounds_complete a haLt bm hbm.1
    rw [hbm.2, hMapGet idx _ ob (List.getElem?_eq_getElem hidxO) (by rw [List.getElem?_eq_getElem hidx, hgidx]), Option.some.injEq] at hbox'
    exact hbox' ▸ hSafe'
  · have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨_, ob', _, hOb', _, hLenOb', _, _, _⟩ := hf.bounds_complete a haLt bo hbm.1
    rw [hbm.2, hMapGet j o ob ho hob, Option.some.injEq] at hOb'; exact hOb' ▸ hLenOb'

/-- Core soundness bridge for internal inputs: if `sf` runs at scope `r` with output coord `c`
    in `eOutBoxesR[j]` (`fp.curBoundsAt r`), and `cSrc` lies in `sinp`'s required input box (and
    `sinp.inputCrop`), then for EVERY ancestor `r_anc` of `r` with `Ancestor r_anc (computeAt prod.id)`
    (where `prod` produces `sinp.orig.buffer`), `cSrc` lies in `fp.rawBoundsAt r_anc sinp.orig.buffer`! -/
theorem input_in_scopeBounds_of_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {sf : SanitizedFunc} (hsf : sf ∈ fp.base.sanFuncs)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hSfAnc : spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id))
    (hFInt : FoldIntEnv fp r curEnv)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    (hOBR : sf.orig.outputs.mapM (fun o => fp.curBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob)
    {j : Nat} {o : FuncOutput} {eobR : List (Option Int × Option Int)}
    (ho : sf.orig.outputs[j]? = some o) (heobR : eOutBoxesR[j]? = some eobR)
    {c : Coord} (hc : MathBuf.CoordInOptBox eobR c)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {inBuf : BufferExpr} (hfin : spec.findBuffer? sinp.orig.buffer = some inBuf)
    (hni : inBuf.sym ∉ spec.inputs) (hnc : inBuf.constant.isNone = true)
    {prod : Func} (hProd : spec.findProducer? inBuf.sym = some prod)
    {reqBox cropBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice c)) sinp.bounds = .ok reqBox)
    (hCrop : evalPureBox fnEnv curEnv sinp.inputCrop = .ok cropBox)
    {cSrc : Coord} (hcReq : MathBuf.CoordInOptBox reqBox cSrc) (hcCrop : MathBuf.CoordInOptBox cropBox cSrc) :
    ∀ r_anc, spec.loops.Ancestor r_anc r →
      spec.loops.Ancestor r_anc (fp.base.resolved.computeAt prod.id) →
      ∀ inBox eIn, fp.rawBoundsAt r_anc inBuf.sym = some inBox →
        evalPureBox fnEnv curEnv inBox = .ok eIn →
        MathBuf.CoordInOptBox eIn cSrc := by
  have ha := hf.base_valid; have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfin
  obtain ⟨hOrigMem, hIP⟩ := sanInput_props ha hsf hsinp
  obtain ⟨bo, hfbo, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (List.mem_of_getElem? ho)
  intro r_anc; induction r_anc using Nat.strong_induction_on with
  | ind r_anc ih =>
    intro hAncR hAncP inBox eIn hInBox hEvIn
    obtain ⟨outBoxesA, eOutBoxesA, hOBA, hLenA, hLenEA, hEvA, hSubA⟩ := evalOutBoxes_to_anc hf hsf hr hAncR hFInt hAncLV hOBR hLenER hEvR
    have hStrip : ∀ (d : Nat) iv (m : Nat) oiSub, (computeInputBounds sf.toFunc sinp.toFuncInput outBoxesA)[d]? = some iv →
        evalPureInterval fnEnv curEnv (stripEmptyGuardReqAux m iv) = .ok oiSub → OptIntervalContains oiSub (cSrc.getD d 0) := by
      intro d iv m oiSub hComp hEvSub
      obtain ⟨hBS, hLenOB⟩ := outBoxes_curBounds_safe_and_len hf hsf (LoopNest.Ancestor_lt_size hv.tree_wf hr hAncR) hOBA
      have hjLt : j < eOutBoxesA.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
      have hEobALen : eOutBoxesA[j].length = bo.dims.length := by
        have h1 := hLenOB j o (outBoxesA[j]'(by omega)) bo ho (List.getElem?_eq_getElem (by omega)) hfbo
        have h2 := (evalPureBox_getElem?_ok (hEvA j _ _ (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hjLt)).1).1; omega
      exact stripEmptyGuardReqAux_computeInputBounds_contains (f := sf.toFunc) (inp := sinp.toFuncInput)
        hLenA hLenEA (fun ob hob => boxSafe_true_of_foldScope (hBS ob hob)) hEvA
        (fun iv' hiv' => ⟨fun e he => let h := (hIP.bounds_safe iv' hiv').1 e he; ⟨h.1, h.2.1⟩, fun e he => let h := (hIP.bounds_safe iv' hiv').2 e he; ⟨h.1, h.2.1⟩⟩)
        (boxSafe_true_of_scope hIP.inputCrop_safe) ho (List.getElem?_eq_getElem hjLt) hDimsNd
        (fun o' ho' v hv' => hv.funcs_dims_homog sf.orig hfMem o (List.mem_of_getElem? ho) o' ho' v hv')
        (fun d' hd' => by rw [SanitizedFuncInput.toFuncInput, unslicedDim_eq_of_isSome_eq hIP.outputSlice_len hIP.outputSlice_isSome d', hEobALen]; exact (hInOutValid sinp.orig hOrigMem).2.2 d' hd')
        (hSubA j eobR _ heobR (List.getElem?_eq_getElem hjLt) c hc) hReq hCrop hcReq hcCrop hComp hEvSub
    by_cases hr0 : r_anc = 0
    · subst r_anc
      obtain ⟨eRaw0, hEvRaw0, hSubRaw0⟩ := (((ha.rootBounds_covers_inputs sf hsf outBoxesA hOBA).1 sinp hsinp inBuf hfin).1 hni hnc).2.2 inBox hInBox fnEnv curEnv eIn hEvIn
      refine hSubRaw0 cSrc fun d lo? hi? hd => ?_
      obtain ⟨hLenR, hMapR⟩ := evalPureBox_getElem?_ok hEvRaw0
      have hdLt : d < (computeInputBounds sf.toFunc sinp.toFuncInput outBoxesA).length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
      obtain ⟨oi, hGetO, hEvIv⟩ := hMapR d _ (List.getElem?_eq_getElem hdLt)
      rw [hd, Option.some.injEq] at hGetO; subst oi; exact hStrip d _ 0 (lo?, hi?) (List.getElem?_eq_getElem hdLt) hEvIv
    · have hr1 : 1 ≤ r_anc := Nat.pos_of_ne_zero hr0; have hrALt := LoopNest.Ancestor_lt_size hv.tree_wf hr hAncR
      have hParLtA := LoopNest.parentOf_lt hv.tree_wf hr0 hrALt
      have hParStep : spec.loops.Ancestor (spec.loops.parentOf r_anc) r_anc := LoopNest.Ancestor.step hr0 (LoopNest.Ancestor.refl _)
      obtain ⟨hno, hNotTiled, hSfLF⟩ := sanInput_anc_facts ha hsf hsinp hfin hr1 hrALt (LoopNest.Ancestor.trans hAncR hSfAnc)
      obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete r_anc hr1 hrALt
      obtain ⟨parRaw, parCur, hParRaw, hParCur, hParLen, _⟩ := hf.bounds_complete (spec.loops.parentOf r_anc) (Nat.lt_trans hParLtA hrALt) inBuf hInBufMem.1
      obtain ⟨inBox', inCur, hInBox', hInCur, hInLen, _⟩ := hf.bounds_complete r_anc hrALt inBuf hInBufMem.1
      rw [hInBox, Option.some.injEq] at hInBox'; subst inBox'
      obtain ⟨hRawLen, _, hCovSubPar⟩ := (hf.bounds_rel_parent r_anc hr1 hrALt sa sfi hSa hSfi inBuf hInBufMem.1 parRaw parCur inBox inCur
        hParRaw hParCur hInBox hInCur).untiled_consumer_input hni hno hnc hNotTiled prod hProd hAncP sf hsf hSfLF outBoxesA hOBA sinp hsinp hInBufMem.2.symm
      obtain ⟨ePar, hEvPar, hPerDim⟩ := hCovSubPar fnEnv curEnv eIn hEvIn
      have hcPar := ih (spec.loops.parentOf r_anc) hParLtA (LoopNest.Ancestor.trans hParStep hAncR) (LoopNest.Ancestor.trans hParStep hAncP) parRaw ePar hParRaw hEvPar
      intro d lo? hi? hd
      have hdSub : d < (computeInputBounds sf.toFunc sinp.toFuncInput outBoxesA).length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_getElem?_ok hEvIn).1; omega
      have hdPar : d < ePar.length := by have := (evalPureBox_getElem?_ok hEvPar).1; omega
      obtain ⟨m, _, oiSub, hEvSub, hComb⟩ := hPerDim d _ (List.getElem?_eq_getElem hdSub)
      exact hComb ePar[d] (lo?, hi?) (List.getElem?_eq_getElem hdPar) hd (cSrc.getD d 0)
        (hStrip d _ m oiSub (List.getElem?_eq_getElem hdSub) hEvSub) (hcPar d ePar[d].1 ePar[d].2 (List.getElem?_eq_getElem hdPar))

/-- Same bridge as `input_in_scopeBounds_of_anc`, specialized to the `padBuf` input of a padded copy! -/
theorem pad_in_scopeBounds_of_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {sf : SanitizedFunc} (hsf : sf ∈ fp.base.sanFuncs)
    {copyOp : Option CopyOpId} {o : FuncOutput} {srcInp padInp : SanitizedFuncInput}
    (hk : sf.orig.kind = .copy copyOp true) (ho : sf.orig.outputs = [o])
    (hInps : sf.inputs = [srcInp, padInp])
    {r : LoopRef} (hr : r < spec.loops.size)
    (hSfAnc : spec.loops.Ancestor r (fp.base.resolved.computeAt sf.orig.id))
    (hFInt : FoldIntEnv fp r curEnv)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hObR : fp.curBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox fnEnv curEnv obR = .ok eobR)
    {c : Coord} (hc : MathBuf.CoordInOptBox eobR c)
    {padBuf : BufferExpr} (hfp : spec.findBuffer? padInp.orig.buffer = some padBuf)
    (hni : padBuf.sym ∉ spec.inputs) (hnc : padBuf.constant.isNone = true)
    {prod : Func} (hProd : spec.findProducer? padBuf.sym = some prod) :
    ∀ r_anc, spec.loops.Ancestor r_anc r →
      spec.loops.Ancestor r_anc (fp.base.resolved.computeAt prod.id) →
      ∀ padBox ePad, fp.rawBoundsAt r_anc padBuf.sym = some padBox →
        evalPureBox fnEnv curEnv padBox = .ok ePad →
        MathBuf.CoordInOptBox ePad c := by
  have ha := hf.base_valid; have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfp
  have hPadMem : padInp ∈ sf.inputs := by simp [hInps]
  have hOBR : sf.orig.outputs.mapM (fun o' => fp.curBoundsAt r o'.buffer) = some [obR] := by simp [ho, hObR, bind, Option.bind, pure]
  have hEvRSing : ∀ (k : Nat) ob eob, ([obR])[k]? = some ob → ([eobR])[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob :=
    fun k _ _ h1 h2 => by cases k with | zero => simp at h1 h2; subst_vars; exact hEvObR | succ _ => simp at h1
  intro r_anc; induction r_anc using Nat.strong_induction_on with
  | ind r_anc ih =>
    intro hAncR hAncP padBox ePad hPadBox hEvPad
    obtain ⟨outBoxesA, eOutBoxesA, hOBA, hLenA, hLenEA, hEvA, hSubA⟩ :=
      evalOutBoxes_to_anc hf hsf hr hAncR hFInt hAncLV hOBR (eOutBoxesR := [eobR]) rfl hEvRSing
    rcases outBoxesA with _ | ⟨obA, _ | _⟩ <;> simp [ho] at hLenA
    rcases eOutBoxesA with _ | ⟨eobA, _ | _⟩ <;> simp at hLenEA
    by_cases hr0 : r_anc = 0
    · subst r_anc
      obtain ⟨eTake0, hEvTake0, hSubTake0⟩ := (ha.rootBounds_covers_inputs sf hsf [obA] hOBA).2 copyOp o obA padInp padBuf
        hk ho rfl (by simp [hInps]) hfp hni hnc padBox hPadBox fnEnv curEnv ePad hEvPad
      refine hSubTake0 c fun d lo? hi? hd => ?_
      obtain ⟨hLen1, hMap1⟩ := evalPureBox_getElem?_ok (hEvA 0 obA eobA rfl rfl).1
      obtain ⟨hLen2, hMap2⟩ := evalPureBox_getElem?_ok hEvTake0
      have ⟨hdP, hdO⟩ : d < padBuf.dims.length ∧ d < obA.length := by have := (List.getElem?_eq_some_iff.mp hd).1; simp at hLen2; omega
      obtain ⟨oi2, hG2, hE2⟩ := hMap2 d obA[d] (by rw [List.getElem?_take_of_lt hdP, List.getElem?_eq_getElem hdO])
      obtain ⟨oi1, hG1, hE1⟩ := hMap1 d obA[d] (List.getElem?_eq_getElem hdO)
      rw [hd, Option.some.injEq] at hG2; rw [hE1, Except.ok.injEq] at hE2; subst oi2; subst oi1
      exact hSubA 0 eobR eobA rfl rfl c hc d lo? hi? hG1
    · have hr1 : 1 ≤ r_anc := Nat.pos_of_ne_zero hr0; have hrALt := LoopNest.Ancestor_lt_size hv.tree_wf hr hAncR
      have hParLtA := LoopNest.parentOf_lt hv.tree_wf hr0 hrALt
      have hParStep : spec.loops.Ancestor (spec.loops.parentOf r_anc) r_anc := LoopNest.Ancestor.step hr0 (LoopNest.Ancestor.refl _)
      obtain ⟨hno, hNotTiled, hSfLF⟩ := sanInput_anc_facts ha hsf hPadMem hfp hr1 hrALt (LoopNest.Ancestor.trans hAncR hSfAnc)
      obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete r_anc hr1 hrALt
      obtain ⟨parRaw, parCur, hParRaw, hParCur, hParLen, _⟩ := hf.bounds_complete (spec.loops.parentOf r_anc) (Nat.lt_trans hParLtA hrALt) padBuf hPadBufMem.1
      obtain ⟨padBox', padCur, hPadBox', hPadCur, hPadLen, _⟩ := hf.bounds_complete r_anc hrALt padBuf hPadBufMem.1
      rw [hPadBox, Option.some.injEq] at hPadBox'; subst padBox'
      obtain ⟨ePar, hEvPar, hPerDim⟩ := (hf.bounds_rel_parent r_anc hr1 hrALt sa sfi hSa hSfi padBuf hPadBufMem.1 parRaw parCur padBox padCur
        hParRaw hParCur hPadBox hPadCur).untiled_consumer_pad hni hno hnc hNotTiled prod hProd hAncP sf hsf hSfLF [obA] hOBA
        copyOp o obA padInp hk ho rfl (by simp [hInps]) hPadBufMem.2.symm fnEnv curEnv ePad hEvPad
      have hcPar := ih (spec.loops.parentOf r_anc) hParLtA (LoopNest.Ancestor.trans hParStep hAncR) (LoopNest.Ancestor.trans hParStep hAncP) parRaw ePar hParRaw hEvPar
      obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
      obtain ⟨hObASafeAll, hObALenAll⟩ := outBoxes_curBounds_safe_and_len hf hsf hrALt hOBA
      have hObALen := hObALenAll 0 o obA bo (by simp [ho]) rfl hfbo
      have hPadRankLe : padBuf.dims.length ≤ obA.length := by
        obtain ⟨_, padInp', _, pb, db, hInEq, hOutEq, _, _, _, _, _, hpb, hdb, hLeP⟩ := (hv.copy_struct sf.orig hfMem copyOp true hk).2.2.1 rfl
        have hOrig1 := ((ha.sanFuncs_props sf hsf).inputProps 1 padInp padInp' (by simp [hInps]) (by simp [hInEq])).orig_eq
        rw [hOrig1, hpb, Option.some.injEq] at hfp; subst pb
        rw [ho, List.cons.injEq] at hOutEq; rw [← hOutEq.1, hfbo, Option.some.injEq] at hdb; subst db; omega
      intro d lo? hi? hd
      have hdLt : d < padBox.length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_getElem?_ok hEvPad).1; omega
      have hdPar : d < ePar.length := by have := (evalPureBox_getElem?_ok hEvPar).1; omega
      have hdOb : d < obA.length := by omega
      obtain ⟨m, _, oiSub, hEvSub, hComb⟩ := hPerDim d obA[d] (by rw [List.getElem?_take_of_lt (by omega), List.getElem?_eq_getElem hdOb])
      obtain ⟨oiA, hGetEobA, hEvObAD⟩ := (evalPureBox_getElem?_ok (hEvA 0 obA eobA rfl rfl).1).2 d obA[d] (List.getElem?_eq_getElem hdOb)
      exact hComb ePar[d] (lo?, hi?) (List.getElem?_eq_getElem hdPar) hd (c.getD d 0)
        (optIntervalSubset_contains
          (stripEmptyGuardReqAux_superset m obA[d] (intervalSafe_true_of_foldScope (hObASafeAll obA List.mem_cons_self obA[d] (List.getElem_mem hdOb))) oiA oiSub hEvObAD hEvSub)
          (hSubA 0 eobR eobA rfl rfl c hc d oiA.1 oiA.2 hGetEobA))
        (hcPar d ePar[d].1 ePar[d].2 (List.getElem?_eq_getElem hdPar))

/-- Soundness bridge for constant buffer inputs to `.call` funcs: using `RootChecksOk.call_srcConst`,
    `computeInputBounds_dim_sound`, and `hv.funcs_inputs_valid`, every required source coordinate
    `cSrc` lies within `(BufferVal.ofConst cb).ContainsCoord`. -/
theorem call_const_in_bounds {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}
    {inBufs outBufs : List BufferVal}
    (hSan : fp.base.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hChecks : RootChecksOk fp.base fnEnv sanEnv inBufs outBufs)
    (hAg0 : ∀ v, OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ fp.base.sanFuncs)
    {opId : OpId} {origS : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origS attrs)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hFInt : FoldIntEnv fp r curEnv)
    (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    (hOBR : sf.orig.outputs.mapM (fun o => fp.curBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob)
    {j : Nat} {o : FuncOutput} {eobR : List (Option Int × Option Int)}
    (ho : sf.orig.outputs[j]? = some o) (heobR : eOutBoxesR[j]? = some eobR)
    {c : Coord} (hc : MathBuf.CoordInOptBox eobR c)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {b : BufferExpr} {cb : ConstBuffer}
    (hfb : spec.findBuffer? sinp.orig.buffer = some b) (hcb : b.constant = some cb)
    {reqBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords sanEnv o.dims c) sinp.bounds = .ok reqBox)
    {cSrc : Coord} (hcReq : MathBuf.CoordInOptBox reqBox cSrc) :
    (BufferVal.ofConst cb).ContainsCoord cSrc := by
  have ha := hf.base_valid; have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨outBoxes0, eOutBoxes0, hOB0, hLen0, hLenE0, hEv0, hSub0⟩ :=
    evalOutBoxes_to_anc hf hsf hr (LoopNest.root_ancestor hv.tree_wf hr) hFInt hAncLV hOBR hLenER hEvR
  obtain ⟨hBoxes0Safe, hBoxes0Len⟩ := outBoxes_curBounds_safe_and_len hf hsf (a := 0) (Nat.zero_lt_of_lt hr) hOB0
  have hEv0San : ∀ k ob eob, outBoxes0[k]? = some ob → eOutBoxes0[k]? = some eob →
      evalPureBox fnEnv sanEnv ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi) := fun k ob eob hob heob => by
    obtain ⟨h1, h2⟩ := hEv0 k ob eob hob heob
    rw [evalPureBox_agreeOn_foldScope (hBoxes0Safe ob (List.mem_of_getElem? hob)) (fun v hv => hAg0 v ((okVarAtFoldScope_zero_iff hf).mp hv))] at h1
    exact ⟨h1, h2⟩
  obtain ⟨hOrigMem, hIP⟩ := sanInput_props ha hsf hsinp
  obtain ⟨hInCropPlain, _, hOutSlicePlain⟩ := hv.call_inputs_plain sf.orig hfMem opId origS attrs hk sinp.orig hOrigMem
  have hDropId : dropSlicedCoords sinp.outputSlice c = c := dropSlicedCoords_of_all_none (by
    rw [List.all_eq_true]; intro s? hs?; obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
    have hdO : d < sinp.orig.outputSlice.length := hIP.outputSlice_len ▸ hd
    have hSh := hIP.outputSlice_isSome d; rw [List.getElem?_eq_getElem hd, hgd, List.getElem?_eq_getElem hdO] at hSh
    have hN := List.all_eq_true.mp hOutSlicePlain _ (List.getElem_mem hdO)
    cases hO : sinp.orig.outputSlice[d] with | some _ => simp [hO] at hN | none => cases s? <;> simp [hO] at hSh ⊢) c
  obtain ⟨bo, hfbo, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (List.mem_of_getElem? ho)
  have hjLt : j < eOutBoxes0.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
  have hEob0Len : eOutBoxes0[j].length = bo.dims.length := by
    have h1 := hBoxes0Len j o (outBoxes0[j]'(by omega)) bo ho (List.getElem?_eq_getElem (by omega)) hfbo
    have h2 := (evalPureBox_getElem?_ok (hEv0San j _ _ (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hjLt)).1).1; omega
  let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes0
  have hDimSound : ∀ d compIv outIv, rawIn[d]? = some compIv → evalPureInterval fnEnv sanEnv compIv = .ok outIv →
      OptIntervalContains outIv (cSrc.getD d 0) := fun d compIv outIv hcomp hOut => by
    have hdB : d < sinp.bounds.length := by simpa [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput] using (List.getElem?_eq_some_iff.mp hcomp).1
    obtain ⟨reqIv, hGetReq, hEvReq⟩ := (evalPureBox_getElem?_ok hReq).2 d sinp.bounds[d] (List.getElem?_eq_getElem hdB)
    exact computeInputBounds_dim_sound (f := sf.toFunc) (inp := sinp.toFuncInput)
      hLen0 hLenE0 (fun ob hob => boxSafe_true_of_foldScope (hBoxes0Safe ob hob)) hEv0San
      (fun iv hiv => ⟨fun e he => let h := (hIP.bounds_safe iv hiv).1 e he; ⟨h.1, h.2.1⟩, fun e he => let h := (hIP.bounds_safe iv hiv).2 e he; ⟨h.1, h.2.1⟩⟩)
      (boxSafe_true_of_scope hIP.inputCrop_safe) ho (List.getElem?_eq_getElem hjLt) hDimsNd
      (fun o' ho' v hv' => hv.funcs_dims_homog sf.orig hfMem o (List.mem_of_getElem? ho) o' ho' v hv')
      (fun d' hd' => by rw [SanitizedFuncInput.toFuncInput, unslicedDim_eq_of_isSome_eq hIP.outputSlice_len hIP.outputSlice_isSome d', hEob0Len]; exact (hInOutValid sinp.orig hOrigMem).2.2 d' hd')
      (hSub0 j eobR _ heobR (List.getElem?_eq_getElem hjLt) c hc) (List.getElem?_eq_getElem hdB) hcomp
      (by rw [SanitizedFuncInput.toFuncInput, hDropId]; exact hEvReq)
      (fun ic hic hcon => by
        have hdO : d < sinp.orig.inputCrop.length := by have := (List.getElem?_eq_some_iff.mp hic).1; simp only [SanitizedFuncInput.toFuncInput] at this; have := hIP.inputCrop_len; omega
        obtain ⟨hMinEq, hMaxEq, _⟩ := hIP.eval_inputCrop_dim hSan d ic sinp.orig.inputCrop[d] hic (List.getElem?_eq_getElem hdO)
        have hU := List.all_eq_true.mp hInCropPlain _ (List.getElem_mem hdO)
        simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
        simp [hMinEq, hMaxEq, hU.1, hU.2] at hcon)
      (hcReq d reqIv.1 reqIv.2 hGetReq) hOut
  rcases hChecks.call_srcConst sf hsf opId origS attrs outBoxes0 hk hOB0 sinp hsinp b cb (ha.spec_eq.symm ▸ hfb) hcb with
      ⟨d0, iv0, lo0, hi0, hget0, hEv0', hlt0⟩ | hCovAll
  · obtain ⟨h1, h2⟩ := hDimSound d0 iv0 (some lo0, some hi0) hget0 hEv0'; have := h1 lo0 rfl; have := h2 hi0 rfl; omega
  · intro d dv hd; dsimp only [BufferVal.ofConst] at hd
    have hRankEq := (ha.rootBounds_const b ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).1 cb hcb).1
    have hdvEq : dv = cb.dim d := by unfold ConstBuffer.dim; rw [List.getD_eq_getElem?_getD, hd]; rfl
    subst dv
    by_cases hdRaw : d < rawIn.length
    · rcases hCovAll d rawIn[d] (List.getElem?_eq_getElem hdRaw) with hStr0 | ⟨lo, hi, hEvD, hLoLe, hHiLe⟩
      · exact Or.inl hStr0
      · obtain ⟨h1, h2⟩ := hDimSound d rawIn[d] (some lo, some hi) (List.getElem?_eq_getElem hdRaw) hEvD
        exact Or.inr ⟨Int.le_trans hLoLe (h1 lo rfl), Int.le_trans (h2 hi rfl) hHiLe⟩
    · have hRawLen : rawIn.length = sinp.orig.bounds.length := by simp [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput, hIP.bounds_len]
      obtain ⟨b', hfb', _, _, hConstRankCov, _, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hOrigMem
      rw [hfb, Option.some.injEq] at hfb'; subst b'
      rcases hConstRankCov cb hcb d (by have := (List.getElem?_eq_some_iff.mp hd).1; omega) with hlt | hStr0
      · omega
      · exact Or.inl hStr0

/-- Bridge sanitized `evalCopyInputAt` (using `sinp.toFuncInput` and `curEnv`) to original
    `evalCopyInputAt` (using `sinp.orig` and `rootEnv`)! -/
theorem evalCopyInputAt_san_eq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {o : FuncOutput} (ho : o ∈ sf.orig.outputs)
    (hSliceOk : ∃ sliceVals, evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice = .ok (sliceVals, {}))
    (srcBuf : MathBuf) (padBuf? : Option MathBuf) (c : Coord) :
    evalCopyInputAt fnEnv curEnv o sinp.toFuncInput srcBuf padBuf? c =
      evalCopyInputAt fnEnv rootEnv o sinp.orig srcBuf padBuf? c := by
  have hv := ha.resolved_valid; have hfMem := (ha.sanFuncs_props sf hsf).orig_mem
  obtain ⟨hOrigMem, hIP⟩ := sanInput_props ha hsf hsinp
  have hDropEq : dropSlicedCoords sinp.outputSlice c = dropSlicedCoords sinp.orig.outputSlice c := by
    unfold dropSlicedCoords; congr 1; funext ⟨x, d⟩
    have hM : ∀ a b : Option (Option Expr), (a.bind id).isSome = (b.bind id).isSome →
        (match a with | some (some _) => none | _ => some x) = (match b with | some (some _) => none | _ => some x) := by
      rintro (_ | _ | _) (_ | _ | _) h <;> first | rfl | exact nomatch h
    exact hM _ _ (hIP.outputSlice_isSome d)
  have hICEqCur : evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv sinp.orig.inputCrop := by
    rw [evalPureBox_agreeOn_scope hIP.inputCrop_safe hAg0]; exact hIP.eval_inputCrop hSan
  have hOCEqCur : evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv sinp.orig.outputCrop := by
    rw [evalPureBox_agreeOn_scope hIP.outputCrop_safe hAg0]; exact hIP.eval_outputCrop hSan
  have hSlOkEq : ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with | none => true | some e => match evalPureInt fnEnv curEnv e with | .ok v => c.getD d 0 == v | .error _ => false) =
    ((sinp.orig.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with | none => true | some e => match evalPureInt fnEnv rootEnv e with | .ok v => c.getD d 0 == v | .error _ => false) := by
    obtain ⟨sliceVals, hSlCurOk⟩ := hSliceOk
    have hSlOrigOk : evalOptIntExprList fnEnv (fun _ => false) rootEnv {} sinp.orig.outputSlice = .ok (sliceVals, {}) := by
      rw [← hIP.eval_outputSlice hSan, ← evalOptIntExprList_agreeOn fnEnv (fun _ => false) {} sinp.outputSlice
        (fun v hvm => hAg0 v (hIP.outputSlice_safe.2.2 v hvm))]; exact hSlCurOk
    obtain ⟨hLenS, hGetS⟩ := (evalOptIntExprList_getElem_iff hIP.outputSlice_safe.1).mp hSlCurOk
    obtain ⟨hLenO, hGetO⟩ := (evalOptIntExprList_getElem_iff (hIP.orig_outputSlice_pure hSan)).mp hSlOrigOk
    have hElemEq : ∀ d eS? eO?, sinp.outputSlice[d]? = some eS? → sinp.orig.outputSlice[d]? = some eO? →
        (match eS? with | none => true | some e => match evalPureInt fnEnv curEnv e with | .ok v => c.getD d 0 == v | .error _ => false) =
        (match eO? with | none => true | some e => match evalPureInt fnEnv rootEnv e with | .ok v => c.getD d 0 == v | .error _ => false) := fun d eS? eO? h1 h2 => by
      have hdV : d < sliceVals.length := by have := (List.getElem?_eq_some_iff.mp h1).1; omega
      have hS := hGetS d eS? sliceVals[d] h1 (List.getElem?_eq_getElem hdV)
      have hO := hGetO d eO? sliceVals[d] h2 (List.getElem?_eq_getElem hdV)
      cases hvD : sliceVals[d] <;> rw [hvD] at hS hO <;> cases eS? <;> cases eO? <;>
        (try exact False.elim hS) <;> (try exact False.elim hO) <;> (try rfl); simp only [hS, hO]
    apply Bool.eq_iff_iff.mpr; simp only [List.all_eq_true]
    constructor <;> intro hAll ⟨e?, d⟩ hp
    · have h2 := getElem?_of_mem_zipIdx hp; have hdS : d < sinp.outputSlice.length := by have := (List.getElem?_eq_some_iff.mp h2).1; omega
      exact (hElemEq d _ e? (List.getElem?_eq_getElem hdS) h2).symm.trans (hAll _ (mem_zipIdx_of_getElem? (List.getElem?_eq_getElem hdS)))
    · have h1 := getElem?_of_mem_zipIdx hp; have hdO : d < sinp.orig.outputSlice.length := by have := (List.getElem?_eq_some_iff.mp h1).1; omega
      exact (hElemEq d e? _ h1 (List.getElem?_eq_getElem hdO)).trans (hAll _ (mem_zipIdx_of_getElem? (List.getElem?_eq_getElem hdO)))
  have hPointMapM : ∀ (ρ : Env) (bs : BoxExpr), (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ iv.max = some e) →
      bs.mapM (fun iv => match iv.min with | some e => (evalPureInt fnEnv ρ e).toOption | none => none) =
        (evalPureBox fnEnv ρ bs).toOption.map (List.map fun p => p.1.getD 0) := by
    intro ρ bs; induction bs with | nil => intro _; rfl | cons iv rest ih =>
    intro hPts; obtain ⟨e, hmin, hmax⟩ := hPts iv List.mem_cons_self; have hRest := ih (fun x hx => hPts x (List.mem_cons_of_mem _ hx))
    simp only [List.mapM_cons, evalPureBox, evalPureInterval, hmin, hmax, bind, Option.bind, Except.bind, pure, Except.pure] at hRest ⊢
    cases evalPureInt fnEnv ρ e with | error _ => rfl | ok _ => rw [hRest]; cases List.mapM (evalPureInterval fnEnv ρ) rest <;> rfl
  have hSrcCoordEq : (sinp.bounds.mapM fun iv => match iv.min with | some e => (evalPureInt fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.orig.outputSlice c)) e).toOption | none => none) =
      (sinp.orig.bounds.mapM fun iv => match iv.min with | some e => (evalPureInt fnEnv (bindOutputCoords rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice c)) e).toOption | none => none) := by
    rw [hPointMapM _ _ fun iv hiv => let ⟨e, h1, h2, _⟩ := ((ha.sanFuncs_props sf hsf).copyProps copyOp isPadded hk).point_bounds sinp hsinp iv hiv; ⟨e, h1, h2⟩,
      hPointMapM _ _ ((hv.copy_struct sf.orig hfMem copyOp isPadded hk).2.1 sinp.orig hOrigMem),
      evalPureBox_sanBounds_eq ha hSan hAg0 hsf hsinp ho (dropSlicedCoords sinp.orig.outputSlice c)]
  unfold evalCopyInputAt; simp only [SanitizedFuncInput.toFuncInput, hDropEq, hOCEqCur, hICEqCur]
  refine ite_congr (congrArg (fun b => (!b) = true) hSlOkEq) (fun _ => rfl) fun _ => ite_congr rfl (fun _ => rfl) fun _ =>
    (by rintro _ _ _ rfl; rfl : ∀ {a b : Option Coord} (f : Coord → Option Val), a = b →
      (match a with | none => none | some x => f x) = (match b with | none => none | some x => f x)) _ hSrcCoordEq

end Slinky.Builder
