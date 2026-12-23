/-
Sequential soundness and completeness (`StmtSpec`) for pipelined semaphore synchronization
(`emitSyncBuffers` and `emitSyncStage`), plus `SemsPreservedBelow` and `emitFunc_sems_eq`.
-/

module

public import Slinky.Builder.Soundness.CopyFunc
public import Slinky.Builder.Soundness.OwnedNodes
public import Slinky.Builder.Soundness.LoopCrops

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `SemsPreservedBelow` and `emitFunc_sems_eq` -/

/-- Semaphore entries backed by any allocation `id.id < n` are unchanged from `s₁` to `s₂`. -/
def SemsPreservedBelow (n : Nat) (s₁ s₂ : Semaphores) : Prop :=
  ∀ (p : BufPtr) (id : AllocId), p.backing = .alloc id → id.id < n → s₂ p = s₁ p

theorem SemsPreservedBelow.refl (n : Nat) (s : Semaphores) : SemsPreservedBelow n s s :=
  fun _ _ _ _ => rfl

theorem SemsPreservedBelow.of_eq {n : Nat} {s₁ s₂ : Semaphores} (h : s₂ = s₁) :
    SemsPreservedBelow n s₁ s₂ := fun _ _ _ _ => h ▸ rfl

theorem SemsPreservedBelow.mono {n₁ n₂ : Nat} {s₁ s₂ : Semaphores}
    (hle : n₁ ≤ n₂) (h : SemsPreservedBelow n₂ s₁ s₂) : SemsPreservedBelow n₁ s₁ s₂ :=
  fun p id hbk hlt => h p id hbk (Nat.lt_of_lt_of_le hlt hle)

theorem SemsPreservedBelow.trans {n : Nat} {s₁ s₂ s₃ : Semaphores}
    (h12 : SemsPreservedBelow n s₁ s₂) (h23 : SemsPreservedBelow n s₂ s₃) :
    SemsPreservedBelow n s₁ s₃ :=
  fun p id hbk hlt => (h23 p id hbk hlt).trans (h12 p id hbk hlt)

theorem SemsPreservedBelow.set_ge {n : Nat} {s : Semaphores} {p : BufPtr} {semId : AllocId}
    (hbk : p.backing = .alloc semId) (hge : n ≤ semId.id) (v : Int) :
    SemsPreservedBelow n s (s.set p v) := by
  intro q id hq hlt
  have hNe : q ≠ p := fun h => by
    rw [h, hbk, BufBacking.alloc.injEq] at hq
    have := congrArg AllocId.id hq; omega
  simp [Semaphores.set, hNe]

theorem SemsPreservedBelow.add_ge {n : Nat} {s : Semaphores} {p : BufPtr} {semId : AllocId}
    (hbk : p.backing = .alloc semId) (hge : n ≤ semId.id) (delta : Int) :
    SemsPreservedBelow n s (s.add p delta) := by
  intro q id hq hlt
  have hNe : q ≠ p := fun h => by
    rw [h, hbk, BufBacking.alloc.injEq] at hq
    have := congrArg AllocId.id hq; omega
  simp [Semaphores.add, hNe]

private theorem execCopyStmt_pure_sems_eq {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} {srcX : List Expr} {dstX : List Var}
    {st st' : RuntimeState} (hp : isPureExprList srcX = true)
    (hEv : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.sems = st.sems := by
  unfold execCopyStmt at hEv
  split at hEv
  · simp only [pure, Except.pure, Except.ok.injEq] at hEv; subst hEv; rfl
  · dsimp only at hEv
    let stepFn : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c =>
      let envC := bindOutputCoords env dstX c
      do
        let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt srcX
        if !srcBuf.isNull && srcBuf.containsCoord cSrc then
          match st₁.heap.readBuf srcBuf cSrc with
          | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
          | none => .error .outOfBounds
        else
          match padBuf? with
          | some padBuf =>
            if !padBuf.isNull && padBuf.containsCoord c then
              match st₁.heap.readBuf padBuf c with
              | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
              | none => .error .outOfBounds
            else .error .outOfBounds
          | none => .ok st₁
    have hStepSems : ∀ s₀ c s₁, stepFn s₀ c = .ok s₁ → s₁.sems = s₀.sems := by
      intro s₀ c s₁ hs; dsimp only [stepFn, bind, Except.bind] at hs
      cases h1 : evalIntExprList fnEnv td (bindOutputCoords env dstX c) s₀ srcX with
      | error _ => rw [h1] at hs; cases hs
      | ok p =>
        rcases p with ⟨cSrc, sA⟩
        have hEqA : sA = s₀ := ((evalIntExprList_of_pure_ok_iff hp).mp h1).2
        subst sA; rw [h1] at hs; dsimp only at hs
        split at hs
        · cases hr : s₀.heap.readBuf srcBuf cSrc with
          | none => rw [hr] at hs; cases hs
          | some v =>
            rw [hr] at hs; dsimp only at hs
            cases hw : s₀.heap.writeBuf dstBuf c v with
            | none => rw [hw] at hs; cases hs
            | some h' => rw [hw] at hs; cases hs; rfl
        · cases hPad : padBuf? with
          | none => rw [hPad] at hs; cases hs; rfl
          | some padBuf =>
            rw [hPad] at hs; dsimp only at hs
            split at hs
            · cases hr : s₀.heap.readBuf padBuf c with
              | none => rw [hr] at hs; cases hs
              | some v =>
                rw [hr] at hs; dsimp only at hs
                cases hw : s₀.heap.writeBuf dstBuf c v with
                | none => rw [hw] at hs; cases hs
                | some h' => rw [hw] at hs; cases hs; rfl
            · cases hs
    suffices ∀ (coords : List Coord) (s₀ : RuntimeState),
        coords.foldlM stepFn s₀ = .ok st' → st'.sems = s₀.sems from this _ st hEv
    intro coords; induction coords with
    | nil => intro s₀ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
    | cons c rest ih =>
      intro s₀ h; simp only [List.foldlM_cons, bind, Except.bind] at h
      cases hs : stepFn s₀ c with
      | error _ => rw [hs] at h; cases h
      | ok s₁ => rw [hs] at h; exact (ih s₁ h).trans (hStepSems s₀ c s₁ hs)

private theorem emitCopyEdge_sems_eq {ctx : SimCtx} {copyOp : Option CopyOpId}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {padSym? : Option Var}
    (hInSafe : BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.inputCrop)
    (hOutSafe : BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.outputCrop)
    (hPureSl : isPureExprOptList sinp.outputSlice = true)
    (hBndPure : ∀ iv ∈ sinp.bounds, ∀ e, iv.min = some e → isPureExpr e = true)
    {env : Env} {st st' : RuntimeState}
    (hEv : EvalStmt ctx.rtEnv env st (emitCopyEdge ctx.al copyOp o sinp padSym?) (.ok st')) :
    st'.sems = st.sems := by
  have hPureBox : ∀ box, BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) box →
      BoxSafe (fun _ => True) box := fun box hb iv hiv =>
    ⟨fun e he => ⟨((hb iv hiv).1 e he).1, ((hb iv hiv).1 e he).2.1, fun _ _ => trivial⟩,
     fun e he => ⟨((hb iv hiv).2 e he).1, ((hb iv hiv).2 e he).2.1, fun _ _ => trivial⟩⟩
  have hPureSrcX : isPureExprList (sinp.bounds.map (fun iv => iv.min.getD (.const 0))) = true := by
    suffices ∀ bs : List IntervalExpr, (∀ iv ∈ bs, ∀ e, iv.min = some e → isPureExpr e = true) →
        isPureExprList (bs.map fun iv => iv.min.getD (.const 0)) = true from this sinp.bounds hBndPure
    intro bs; induction bs with
    | nil => intro _; rfl
    | cons iv r ih =>
      intro h
      have hHd : isPureExpr (iv.min.getD (.const 0)) = true := by
        cases hm : iv.min with | none => rfl | some e0 => exact h iv List.mem_cons_self e0 hm
      simp [isPureExprList, hHd, ih fun iv' hiv' => h iv' (List.mem_cons_of_mem _ hiv')]
  unfold emitCopyEdge at hEv
  dsimp only at hEv
  set hasInCrop := !edgeInputCropImplied o ((ctx.al.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
  set hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  set hasOutSlice := sinp.outputSlice.any Option.isSome
  set srcF : Var := if hasInCrop then ⟨ctx.al.nextVarId⟩ else inputSymForUse ctx.al.ap sinp.orig.buffer
  set dstAC : Var := if hasOutCrop then ⟨ctx.al.nextVarId + 1⟩ else o.buffer
  set dstF : Var := if hasOutSlice then ⟨ctx.al.nextVarId + 2⟩ else dstAC
  have hS0 : ∀ {e0 s0}, EvalStmt ctx.rtEnv e0 s0 (.copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) (.ok st') → st'.sems = s0.sems := by
    intro e0 s0 h; cases h with | copy_ok _ _ _ hExec => exact execCopyStmt_pure_sems_eq hPureSrcX hExec
  have hS1 : ∀ {e0 s0}, EvalStmt ctx.rtEnv e0 s0 (if hasOutSlice then .sliceBuffer ⟨ctx.al.nextVarId + 2⟩ dstAC sinp.outputSlice (.copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) else .copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) (.ok st') → st'.sems = s0.sems := by
    intro e0 s0 h; split at h
    · cases h with | sliceBuffer _ hEvS hB =>
      have hEq : _ = s0 := ((evalOptIntExprList_of_pure_ok_iff hPureSl).mp hEvS).2
      subst hEq; exact hS0 hB
    · exact hS0 h
  have hS2 : ∀ {e0 s0}, EvalStmt ctx.rtEnv e0 s0 (if hasOutCrop then .cropBuffer ⟨ctx.al.nextVarId + 1⟩ o.buffer sinp.outputCrop (if hasOutSlice then .sliceBuffer ⟨ctx.al.nextVarId + 2⟩ dstAC sinp.outputSlice (.copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) else .copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) else if hasOutSlice then .sliceBuffer ⟨ctx.al.nextVarId + 2⟩ dstAC sinp.outputSlice (.copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) else .copyStmt copyOp srcF (sinp.bounds.map fun iv => iv.min.getD (.const 0)) dstF o.dims (padSym?.map (inputSymForUse ctx.al.ap))) (.ok st') → st'.sems = s0.sems := by
    intro e0 s0 h; split at h
    · cases h with | cropBuffer _ hEvC hB =>
      have hEq : _ = s0 := ((evalOptIntervalList_of_pure_ok_iff (hPureBox _ hOutSafe)).mp hEvC).2
      subst hEq; exact hS1 hB
    · exact hS1 h
  split at hEv
  · cases hEv with | cropBuffer _ hEvC hB =>
    have hEq : _ = st := ((evalOptIntervalList_of_pure_ok_iff (hPureBox _ hInSafe)).mp hEvC).2
    subst hEq; exact hS2 hB
  · exact hS2 hEv

/-- Every `emitFunc ctx.al sf` leaves `st.sems` completely unchanged. -/
theorem emitFunc_sems_eq {ctx : SimCtx} {sf : SanitizedFunc} (hSfMem : sf ∈ ctx.ap.sanFuncs)
    {env : Env} {st st' : RuntimeState} (hEv : EvalStmt ctx.rtEnv env st (emitFunc ctx.al sf) (.ok st')) :
    st'.sems = st.sems := by
  have hSfP := ctx.ha.sanFuncs_props sf hSfMem
  have hSinpProps : ∀ sinp ∈ sf.inputs,
      BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.inputCrop ∧
      BoxSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) sinp.outputCrop ∧
      isPureExprOptList sinp.outputSlice = true ∧
      (∀ iv ∈ sinp.bounds, ∀ e, iv.min = some e → isPureExpr e = true) := by
    intro sinp hMem
    obtain ⟨idx, hIdx, hGet⟩ := List.getElem_of_mem hMem
    have hIdxO : idx < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
    have hIP := hSfP.inputProps idx sinp sf.orig.inputs[idx] (by rw [List.getElem?_eq_getElem hIdx, hGet]) (List.getElem?_eq_getElem hIdxO)
    exact ⟨hIP.inputCrop_safe, hIP.outputCrop_safe, hIP.outputSlice_safe.1,
      fun iv hiv e he => ((hIP.bounds_safe iv hiv).1 e he).1⟩
  unfold emitFunc at hEv
  cases hk : sf.orig.kind with
  | call opId scs attrs =>
    simp only [hk] at hEv
    cases hEv with
    | call_ok _ _ hSc _ _ =>
      have hpSc : isPureExprList (sf.scalarVars.map fun (v, _) => Expr.var v) = true := by
        induction sf.scalarVars with | nil => rfl | cons _ r ih => simp [isPureExprList, isPureExpr, ih]
      have hSt1 : _ = st := ((evalIntExprList_of_pure_ok_iff hpSc).mp hSc).2
      simp [hSt1]
  | copy copyOp isPadded =>
    simp only [hk] at hEv
    cases hOuts : sf.orig.outputs with
    | nil => simp only [hOuts] at hEv; cases hEv; rfl
    | cons o rest =>
      cases rest with
      | cons _ _ => simp only [hOuts] at hEv; cases hEv; rfl
      | nil =>
        simp only [hOuts] at hEv
        cases isPadded with
        | true =>
          simp only [↓reduceIte] at hEv
          cases hIns : sf.inputs with
          | nil => simp only [hIns] at hEv; cases hEv; rfl
          | cons a r1 => cases r1 with
            | nil => simp only [hIns] at hEv; cases hEv; rfl
            | cons b r2 => cases r2 with
              | cons _ _ => simp only [hIns] at hEv; cases hEv; rfl
              | nil =>
                simp only [hIns] at hEv
                obtain ⟨h1, h2, h3, h4⟩ := hSinpProps a (by simp [hIns])
                exact emitCopyEdge_sems_eq h1 h2 h3 h4 hEv
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at hEv
          rw [evalStmt_mkBlock_iff] at hEv
          suffices ∀ (xs : List Stmt) (s₀ : RuntimeState),
              (∀ u ∈ xs, ∃ sinp ∈ sf.inputs, u = emitCopyEdge ctx.al copyOp o sinp none) →
              EvalStmts ctx.rtEnv env s₀ xs (.ok st') → st'.sems = s₀.sems by
            refine this _ st (fun u hu => ?_) hEv
            obtain ⟨⟨sinp, idx⟩, hMem, hF⟩ := List.mem_filterMap.mp hu
            split at hF; · cases hF
            simp only [Option.some.injEq] at hF
            have hIn : sinp ∈ sf.inputs := by
              obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMem
              rw [List.getElem_zipIdx] at hgk; exact (Prod.mk.inj hgk).1 ▸ List.getElem_mem (by simpa using hk)
            exact ⟨sinp, hIn, hF.symm⟩
          intro xs; induction xs with
          | nil => intro s₀ _ h; cases h; rfl
          | cons u ur ih =>
            intro s₀ hU h
            cases h with
            | cons_ok h1 h2 =>
              obtain ⟨sinp, hIn, rfl⟩ := hU u List.mem_cons_self
              obtain ⟨p1, p2, p3, p4⟩ := hSinpProps sinp hIn
              exact (ih _ (fun x hx => hU x (List.mem_cons_of_mem _ hx)) h2).trans (emitCopyEdge_sems_eq p1 p2 p3 p4 h1)

/-! ### Section 2: `SimInv` Transfer Across Fresh Semaphore Allocation & Exit Free -/

theorem semVar_ne_okVarAtFoldScope {ctx : SimCtx} {r : LoopRef} {sci : ScopeConcInfo} {v : Var}
    (hSci : ctx.fp.findScopeConc? r = some sci) (hv : v ∈ sci.semSym?.toList ++ sci.semInitVar?.toList)
    {a : LoopRef} {w : Var} (hw : OkVarAtFoldScope ctx.fp a w) : w ≠ v := by
  have hSciMem : sci ∈ ctx.fp.scopeConcs := List.mem_of_find?_eq_some hSci
  have ⟨hVGe, _⟩ := ctx.hf.semVars_range sci hSciMem v hv
  rcases hw with hwScope | ⟨a', sfi', mv, _, _, hSfi', hOmv', hEq⟩
  · have hWLt : w.id < ctx.ap.nextVarId := by
      have h1 := hwScope.1; have h2 := ctx.ha.san_next_le
      dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
    dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at hVGe hWLt
    var_omega
  · subst hEq
    have hLt := ctx.hf.semVars_disjoint_origMinVars sci hSciMem v hv sfi' (List.mem_of_find?_eq_some hSfi') w hOmv'
    var_omega

private theorem SimInv.mapEnv_semVar {ctx : SimCtx} {r a : LoopRef} {sci : ScopeConcInfo} {v : Var}
    {env₁ env₂ : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hSci : ctx.fp.findScopeConc? r = some sci) (hv : v ∈ sci.semSym?.toList ++ sci.semInitVar?.toList)
    (hEq : ∀ w, w ≠ v → env₂ w = env₁ w) (hInv : SimInv ctx a env₁ live done st) :
    SimInv ctx a env₂ live done st := by
  have hSciMem : sci ∈ ctx.fp.scopeConcs := List.mem_of_find?_eq_some hSci
  have ⟨hVGe, hVLt⟩ := ctx.hf.semVars_range sci hSciMem v hv
  have hLk : ∀ w, w ≠ v → env₂.lookupBuf w = env₁.lookupBuf w := fun w hw => by simp [Env.lookupBuf, hEq w hw]
  exact hInv.mapEnv
    (fun w hw => hEq w (semVar_ne_okVarAtFoldScope hSci hv hw))
    (fun p hp => hEq p.1 fun h => by have := (ctx.ha.hoisted_ids_range p hp).2.1; dsimp only [SimCtx.ap] at *; rw [h] at this; omega)
    (fun b hb => hLk b.sym fun h => by have := (mem_buffers_sym_lt_nextVarId ctx.ha.resolved_valid hb).2; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le; dsimp only [SimCtx.ap] at *; rw [h] at *; omega)
    (fun n hn u hu => hLk u fun h => by have := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).2.1; dsimp only [SimCtx.ap] at *; rw [h] at this; omega)
    (fun _ shSym hSh => hLk shSym fun h => by
      unfold AliasForest.sharedSym? at hSh; obtain ⟨⟨_, s'⟩, hF, hS⟩ := Option.map_eq_some_iff.mp hSh; dsimp only at hS; subst s'
      have := (ctx.hal.fresh_syms_range shSym (List.mem_append_left _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))).1
      dsimp only [SimCtx.fp] at hVLt; rw [h] at this; omega)
    (fun _ _ => hLk _ fun h => by have := ctx.hal.nextVarId_ge; dsimp only [SimCtx.fp] at hVLt; var_omega)

/-- Every live internal buffer's backing allocation has `id.id < st.heap.allocs.length`. -/
theorem SimInv.live_allocId_lt {ctx : SimCtx} {a : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx a env live done st)
    {v : Var} {info : LiveBufInfo} (hLv : live v = some info) {id : AllocId}
    (hBk : info.rootBacking = .alloc id) : id.id < st.heap.allocs.length := by
  obtain ⟨b, hfb, _, _⟩ := hInv.hLiveSound v info hLv
  have hbSym := ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb).2
  have hLP := hInv.hLiveProps b info (hbSym ▸ hfb) (hbSym.symm ▸ hLv)
  cases hLP.hRoot with
  | internal _ _ id' hIR =>
    have hEq := hIR.rootBacking_eq.symm.trans hBk; cases hEq; exact hIR.id_lt
  | extOut _ ob0 hOR =>
    have hL0 := ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hOR.outBuf_at) id (hOR.rootBacking_eq.symm.trans hBk)
    unfold Heap.isLive at hL0
    cases hg : ctx.st₀.heap.get? id with
    | none => simp [hg] at hL0
    | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg).1 hInv.hHeapLen
  | extIn _ ib hInR =>
    have hL0 := ctx.inBuf_isLive₀ ib (List.mem_of_getElem? hInR.inBuf_at) id (hInR.rootBacking_eq.symm.trans hBk)
    unfold Heap.isLive at hL0
    cases hg : ctx.st₀.heap.get? id with
    | none => simp [hg] at hL0
    | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg).1 hInv.hHeapLen
  | constBuf _ _ hCR =>
    have := hCR.rootBacking_eq.symm.trans hBk; cases this

/-- Transfer `SimInv` across a fresh `.allocate semSym` whose `AllocId` is `⟨st.heap.allocs.length⟩`. -/
theorem SimInv.alloc_semSym {ctx : SimCtx} {r a : LoopRef} {sci : ScopeConcInfo} {semSym : Var}
    {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hSci : ctx.fp.findScopeConc? r = some sci) (hSem : sci.semSym? = some semSym)
    (hInv : SimInv ctx a env live done st) (alloc0 : Alloc) (semBuf : BufferVal) :
    SimInv ctx a (env.set semSym (.buf semBuf)) live done { st with heap := ⟨st.heap.allocs ++ [alloc0]⟩ } := by
  have hvMem : semSym ∈ sci.semSym?.toList ++ sci.semInitVar?.toList := by simp [hSem]
  have hInvEnv : SimInv ctx a (env.set semSym (.buf semBuf)) live done st :=
    hInv.mapEnv_semVar (env₂ := env.set semSym (.buf semBuf)) hSci hvMem (fun _ => Env.set_ne env _)
  let h' : Heap := ⟨st.heap.allocs ++ [alloc0]⟩
  have hGetOld : ∀ id : AllocId, id.id < st.heap.allocs.length → h'.get? id = st.heap.get? id := fun id hlt => by
    simp [h', Heap.get?, List.getElem?_append_left hlt]
  have hReadOld : ∀ (b : BufferVal) (c : Coord), (∀ id, b.backing = .alloc id → id.id < st.heap.allocs.length) →
      h'.readBuf b c = st.heap.readBuf b c := fun b c hLt => by
    unfold Heap.readBuf; split; · rfl
    cases hBk : b.backing with
    | none | const _ => rfl
    | alloc id => simp [hGetOld id (hLt id hBk)]
  have hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap h' := by
    refine ⟨fun id a0 hNot hg0 => ?_, fun ob id a0 hob hbk hg0 => ?_⟩
    · have hLt : id.id < st.heap.allocs.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv.hHeapLen
      rw [hGetOld id hLt]; exact hInv.hFrame.1 id a0 hNot hg0
    · have hLt : id.id < st.heap.allocs.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv.hHeapLen
      obtain ⟨a1, hg1, hRest⟩ := hInv.hFrame.2 ob id a0 hob hbk hg0
      exact ⟨a1, (hGetOld id hLt).trans hg1, hRest⟩
  refine hInvEnv.withHeapFrame (by have := hInv.hHeapLen; dsimp only [h']; simp; omega) hFrame'
    (fun j v ob0 curOb hj hob0 hEO mb hmb c hc hd => ?_)
    (fun b info hfb hLv => (hInvEnv.hLiveProps b info hfb hLv).withHeapUnchanged (by dsimp only [h']; simp)
      (fun id a0 hBk _ hg => ⟨a0, (hGetOld id (hInv.live_allocId_lt hLv hBk)).trans hg, rfl, rfl, rfl, rfl⟩)
      (fun c => hReadOld info.fullBuf c fun id hBk => by
        have hFB := (hInvEnv.hLiveProps b info hfb hLv).hFullBacking
        rcases hFB with h1 | h2
        · exact hInv.live_allocId_lt hLv (h1.symm.trans hBk)
        · rw [h2] at hBk; cases hBk)
      (fun _ _ hd => hd))
  rw [hReadOld ob0 c fun id hBk => by
    have hL0 := ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hob0) id hBk
    unfold Heap.isLive at hL0; cases hg : ctx.st₀.heap.get? id with
    | none => simp [hg] at hL0
    | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg).1 hInv.hHeapLen]
  exact hEO.done_ok mb hmb c hc hd

/-- Transfer `SimInv` back on exit from `.allocate semSym`, freeing `semId` and dropping `semSym`. -/
theorem SimInv.drop_semSym_free {ctx : SimCtx} {r a : LoopRef} {sci : ScopeConcInfo} {semSym : Var}
    {semBuf : BufferVal} {semId : AllocId}
    {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hSci : ctx.fp.findScopeConc? r = some sci) (hSem : sci.semSym? = some semSym)
    (hInv : SimInv ctx a (env.set semSym (.buf semBuf)) live done st)
    (hBaseLe : ctx.st₀.heap.allocs.length ≤ semId.id)
    (hLiveLt : ∀ v info, live v = some info → ∀ id, info.rootBacking = .alloc id → id.id < semId.id) :
    SimInv ctx a env live done { st with heap := st.heap.freeIfAlive semId } := by
  have hvMem : semSym ∈ sci.semSym?.toList ++ sci.semInitVar?.toList := by simp [hSem]
  let h' : Heap := st.heap.freeIfAlive semId
  have hLenEq : h'.allocs.length = st.heap.allocs.length := by
    unfold h' Heap.freeIfAlive; cases st.heap.allocs[semId.id]? with
    | none => rfl
    | some a0 => dsimp only; split <;> simp
  have hGetNe : ∀ id : AllocId, id.id < semId.id → h'.get? id = st.heap.get? id := fun id hlt => by
    unfold h' Heap.freeIfAlive Heap.get?; cases st.heap.allocs[semId.id]? with
    | none => rfl
    | some a0 => dsimp only; split; · simp [List.getElem?_set_ne (by omega : semId.id ≠ id.id)]
                 · rfl
  have hReadLt : ∀ (b : BufferVal) (c : Coord), (∀ id, b.backing = .alloc id → id.id < semId.id) →
      h'.readBuf b c = st.heap.readBuf b c := fun b c hLt => by
    unfold Heap.readBuf; split; · rfl
    cases hBk : b.backing with
    | none | const _ => rfl
    | alloc id => simp [hGetNe id (hLt id hBk)]
  have hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap h' := by
    refine ⟨fun id a0 hNot hg0 => ?_, fun ob id a0 hob hbk hg0 => ?_⟩
    · have hLt : id.id < semId.id := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hBaseLe
      rw [hGetNe id hLt]; exact hInv.hFrame.1 id a0 hNot hg0
    · have hLt : id.id < semId.id := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hBaseLe
      obtain ⟨a1, hg1, hRest⟩ := hInv.hFrame.2 ob id a0 hob hbk hg0
      exact ⟨a1, (hGetNe id hLt).trans hg1, hRest⟩
  have hInvHeap : SimInv ctx a (env.set semSym (.buf semBuf)) live done { st with heap := h' } := by
    refine hInv.withHeapFrame (hLenEq.symm ▸ hInv.hHeapLen) hFrame'
      (fun j v ob0 curOb hj hob0 hEO mb hmb c hc hd => ?_)
      (fun b info hfb hLv => (hInv.hLiveProps b info hfb hLv).withHeapUnchanged (by dsimp only; omega)
        (fun id a0 hBk _ hg => ⟨a0, (hGetNe id (hLiveLt b.sym info hLv id hBk)).trans hg, rfl, rfl, rfl, rfl⟩)
        (fun c => hReadLt info.fullBuf c fun id hBk => by
          rcases (hInv.hLiveProps b info hfb hLv).hFullBacking with h1 | h2
          · exact hLiveLt b.sym info hLv id (h1.symm.trans hBk)
          · rw [h2] at hBk; cases hBk)
        (fun _ _ hd => hd))
    rw [hReadLt ob0 c fun id hBk => by
      have hL0 := ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hob0) id hBk
      unfold Heap.isLive at hL0; cases hg : ctx.st₀.heap.get? id with
      | none => simp [hg] at hL0
      | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg).1 hBaseLe]
    exact hEO.done_ok mb hmb c hc hd
  exact hInvHeap.mapEnv_semVar hSci hvMem (fun _ h => (Env.set_ne env _ h).symm)

/-- `SimInv` depends only on `st.heap` (never `st.sems` or `st.trace`). -/
theorem SimInv.of_heap_eq {ctx : SimCtx} {a : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st₁ st₂ : RuntimeState}
    (hInv : SimInv ctx a env live done st₁) (hEq : st₂.heap = st₁.heap) :
    SimInv ctx a env live done st₂ where
  hr := hInv.hr
  hHeapLen := hEq ▸ hInv.hHeapLen
  hFrame := hEq ▸ hInv.hFrame
  hAg0 := hInv.hAg0
  hAncLV := hInv.hAncLV
  hHoist := hInv.hHoist
  hExtIn := hInv.hExtIn
  hConst := hInv.hConst
  hExtOutClones := hInv.hExtOutClones
  hExtOut := fun j v ob0 hj hob0 =>
    let ⟨curOb, hEO⟩ := hInv.hExtOut j v ob0 hj hob0
    ⟨curOb, { hEO with done_ok := fun mb hmb c hc hd => hEq ▸ hEO.done_ok mb hmb c hc hd }⟩
  hLiveSound := hInv.hLiveSound
  hLiveProps := fun b info hfb hLv =>
    (hInv.hLiveProps b info hfb hLv).withHeapUnchanged (hEq ▸ Nat.le_refl _)
      (fun _ a0 _ _ hg => ⟨a0, hEq ▸ hg, rfl, rfl, rfl, rfl⟩)
      (fun _ => hEq ▸ rfl) (fun _ _ hd => hd)
  hLiveDisj := hInv.hLiveDisj

/-! ### Section 3: 2D Semaphore Buffer, `SeqSemInv`, & Initialization -/

/-- Canonical 2D semaphore table `[0..S] × [-S..colMaxVal]` backed by `semId`. -/
def mkSemBuf (semId : AllocId) (S : Nat) (colMaxVal : Int) : BufferVal :=
  { backing := .alloc semId
    elemSize := 1
    dims := [ { min := 0, max := (S : Int), stride := 1, foldFactor := DimVal.unfolded },
              { min := -(S : Int), max := colMaxVal, stride := 1, foldFactor := DimVal.unfolded } ]
    coordMap := CoordMap.identity 2 }

theorem mkSemBuf_bufferAt {semId : AllocId} {S : Nat} {colMaxVal rVal cVal : Int}
    (hr0 : 0 ≤ rVal) (hrS : rVal ≤ (S : Int)) (hc0 : -(S : Int) ≤ cVal) (hcM : cVal ≤ colMaxVal) :
    (mkSemBuf semId S colMaxVal).bufferAt [some rVal, some cVal] = some ⟨.alloc semId, [rVal, cVal]⟩ := by
  simp [mkSemBuf, BufferVal.bufferAt, BufferVal.dim, BufferVal.rank, BufferVal.toAllocCoord,
    DimVal.contains, BufBacking.isNone, CoordMap.identity, CoordMap.eval, AxisExpr.eval, AxisExpr.var,
    List.zipIdx, List.all, List.range, List.range.loop, List.map, List.getD]
  exact ⟨⟨hr0, hrS⟩, hc0, hcM⟩

/-- Sequential loop-boundary semaphore invariant at the start of iteration `k` (`0 ≤ k`). -/
structure SeqSemInv (semId : AllocId) (S : Nat) (numItersM1 : Int) (k : Nat) (sems : Semaphores) : Prop where
  stages_ready : ∀ s < S, sems ⟨.alloc semId, [(s : Int), (k : Int) - 1]⟩ = 1
  bp_ready : ∀ j : Int, (k : Int) - (S : Int) ≤ j → j < (k : Int) → sems ⟨.alloc semId, [(S : Int), j]⟩ = 1
  future_zero : ∀ s ≤ S, ∀ j : Int, (k : Int) ≤ j → j ≤ numItersM1 → sems ⟨.alloc semId, [(s : Int), j]⟩ = 0

/-- Per-stage semaphore invariant inside iteration `k` after stages `0 .. sDone - 1` have completed. -/
structure SeqSemInvStage (semId : AllocId) (S : Nat) (numItersM1 : Int) (k sDone : Nat) (sems : Semaphores) : Prop where
  done_signaled : ∀ s < sDone, sems ⟨.alloc semId, [(s : Int), (k : Int)]⟩ = 1
  rem_ready : ∀ s, sDone ≤ s → s < S → sems ⟨.alloc semId, [(s : Int), (k : Int) - 1]⟩ = 1
  bp_ready : ∀ j : Int, (if sDone = 0 then (k : Int) - (S : Int) else (k : Int) - (S : Int) + 1) ≤ j →
    j < (if sDone = S then (k : Int) + 1 else (k : Int)) →
    sems ⟨.alloc semId, [(S : Int), j]⟩ = 1
  future_zero_s : ∀ s, sDone ≤ s → s < S → ∀ j : Int, (k : Int) ≤ j → j ≤ numItersM1 →
    sems ⟨.alloc semId, [(s : Int), j]⟩ = 0
  future_zero_done : ∀ s < sDone, ∀ j : Int, (k : Int) + 1 ≤ j → j ≤ numItersM1 →
    sems ⟨.alloc semId, [(s : Int), j]⟩ = 0
  future_zero_bp : ∀ j : Int, (if sDone = S then (k : Int) + 1 else (k : Int)) ≤ j → j ≤ numItersM1 →
    sems ⟨.alloc semId, [(S : Int), j]⟩ = 0

theorem SeqSemInv.toStage0 {semId : AllocId} {S : Nat} {numItersM1 : Int} {k : Nat} {sems : Semaphores}
    (hS : 1 ≤ S) (h : SeqSemInv semId S numItersM1 k sems) : SeqSemInvStage semId S numItersM1 k 0 sems where
  done_signaled _ hs := by omega
  rem_ready s _ hs := h.stages_ready s hs
  bp_ready j hj1 hj2 := by
    simp only [↓reduceIte, show (0 : Nat) ≠ S by omega] at hj1 hj2
    exact h.bp_ready j hj1 hj2
  future_zero_s s _ hs j hj1 hj2 := h.future_zero s (Nat.le_of_lt hs) j hj1 hj2
  future_zero_done _ hs := by omega
  future_zero_bp j hj1 hj2 := by
    simp only [show (0 : Nat) ≠ S by omega, ↓reduceIte] at hj1
    exact h.future_zero S (Nat.le_refl _) j hj1 hj2

theorem SeqSemInvStage.toNextIter {semId : AllocId} {S : Nat} {numItersM1 : Int} {k : Nat} {sems : Semaphores}
    (hS : 1 ≤ S) (h : SeqSemInvStage semId S numItersM1 k S sems) : SeqSemInv semId S numItersM1 (k + 1) sems where
  stages_ready s hs := by
    have := h.done_signaled s hs
    have hK : ((k + 1 : Nat) : Int) - 1 = (k : Int) := by omega
    rwa [hK]
  bp_ready j hj1 hj2 := by
    have h1 : (if S = 0 then (k : Int) - (S : Int) else (k : Int) - (S : Int) + 1) ≤ j := by
      simp only [show S ≠ 0 by omega, ↓reduceIte]; omega
    have h2 : j < (if S = S then (k : Int) + 1 else (k : Int)) := by simp only [↓reduceIte]; omega
    exact h.bp_ready j h1 h2
  future_zero s hs j hj1 hj2 := by
    by_cases hEq : s = S
    · subst s
      exact h.future_zero_bp j (by simp only [↓reduceIte]; omega) hj2
    · exact h.future_zero_done s (by omega) j (by omega) hj2

theorem eval_semPtrExpr_ok {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal rVal cVal : Int} {rowE colE : Expr}
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpR : isPureExpr rowE = true) (hpC : isPureExpr colE = true)
    (hEvR : evalPureInt fnEnv env rowE = .ok rVal) (hEvC : evalPureInt fnEnv env colE = .ok cVal)
    (hr0 : 0 ≤ rVal) (hrS : rVal ≤ (S : Int)) (hc0 : -(S : Int) ≤ cVal) (hcM : cVal ≤ colMaxVal) :
    evalExpr fnEnv td env st (semPtrExpr semSym rowE colE) = .ok (.ptr (some ⟨.alloc semId, [rVal, cVal]⟩), st) := by
  have h1 := (evalExpr_of_pure_ok_iff (td := td) (st := st) hpR).mpr ⟨evalPureInt_eq_ok_iff.mp hEvR, rfl⟩
  have h2 := (evalExpr_of_pure_ok_iff (td := td) (st := st) hpC).mpr ⟨evalPureInt_eq_ok_iff.mp hEvC, rfl⟩
  simp only [semPtrExpr, Expr.bufferAt, evalExpr, hLk, evalOptIntExprList, h1, h2, bind, Except.bind,
    mkSemBuf_bufferAt hr0 hrS hc0 hcM]

theorem semInitCheck_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal rVal cVal cnt : Int} {rowE colE : Expr}
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpR : isPureExpr rowE = true) (hpC : isPureExpr colE = true)
    (hEvR : evalPureInt ctx.opEnv.exprFns env rowE = .ok rVal) (hEvC : evalPureInt ctx.opEnv.exprFns env colE = .ok cVal)
    (hr0 : 0 ≤ rVal) (hrS : rVal ≤ (S : Int)) (hc0 : -(S : Int) ≤ cVal) (hcM : cVal ≤ colMaxVal) :
    StmtSpec ctx env st
      (.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym rowE colE), some (.const cnt)]))
      (fun st' => st' = { st with sems := st.sems.set ⟨.alloc semId, [rVal, cVal]⟩ cnt }) := by
  have hEv : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st
      (.intrinsic .semaphoreInit [some (semPtrExpr semSym rowE colE), some (.const cnt)]) =
      .ok (.int 1, { st with sems := st.sems.set ⟨.alloc semId, [rVal, cVal]⟩ cnt }) := by
    have hP := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR hpC (ctx.hRef.exprFns_eq ▸ hEvR) (ctx.hRef.exprFns_eq ▸ hEvC) hr0 hrS hc0 hcM
    rw [evalExpr]; simp [bind, Except.bind, hP, evalExpr]
  exact
    { sound := fun st' h => by cases h with | check_pass hE _ => rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hE; exact hE.2.symm
      complete := fun _ => ⟨_, EvalStmtValid.check_ok hEv (by decide)⟩ }

theorem semWait1_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal rVal cVal : Int} {rowE colE : Expr}
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpR : isPureExpr rowE = true) (hpC : isPureExpr colE = true)
    (hEvR : evalPureInt ctx.opEnv.exprFns env rowE = .ok rVal) (hEvC : evalPureInt ctx.opEnv.exprFns env colE = .ok cVal)
    (hr0 : 0 ≤ rVal) (hrS : rVal ≤ (S : Int)) (hc0 : -(S : Int) ≤ cVal) (hcM : cVal ≤ colMaxVal)
    (hReady : st.sems ⟨.alloc semId, [rVal, cVal]⟩ ≥ 1) :
    StmtSpec ctx env st
      (.check (.intrinsic .semaphoreWait [some (semPtrExpr semSym rowE colE), some (.const 1)]))
      (fun st' => st' = { st with sems := st.sems.add ⟨.alloc semId, [rVal, cVal]⟩ (-1) }) := by
  have hP := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR hpC (ctx.hRef.exprFns_eq ▸ hEvR) (ctx.hRef.exprFns_eq ▸ hEvC) hr0 hrS hc0 hcM
  have hEv : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st
      (.intrinsic .semaphoreWait [some (semPtrExpr semSym rowE colE), some (.const 1)]) =
      .ok (.int 1, { st with sems := st.sems.add ⟨.alloc semId, [rVal, cVal]⟩ (-1) }) := by
    rw [evalExpr]; simp [evalSemPairs, bind, Except.bind, hP, evalExpr, hReady]
  exact
    { sound := fun st' h => by cases h with | check_pass hE _ => rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hE; exact hE.2.symm
      complete := fun _ => ⟨_, EvalStmtValid.check_ok hEv (by decide)⟩ }

theorem semWait2_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal r₁ c₁ r₂ c₂ : Int} {rE₁ cE₁ rE₂ cE₂ : Expr}
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpR₁ : isPureExpr rE₁ = true) (hpC₁ : isPureExpr cE₁ = true)
    (hpR₂ : isPureExpr rE₂ = true) (hpC₂ : isPureExpr cE₂ = true)
    (hEvR₁ : evalPureInt ctx.opEnv.exprFns env rE₁ = .ok r₁) (hEvC₁ : evalPureInt ctx.opEnv.exprFns env cE₁ = .ok c₁)
    (hEvR₂ : evalPureInt ctx.opEnv.exprFns env rE₂ = .ok r₂) (hEvC₂ : evalPureInt ctx.opEnv.exprFns env cE₂ = .ok c₂)
    (hr0₁ : 0 ≤ r₁) (hrS₁ : r₁ ≤ (S : Int)) (hc0₁ : -(S : Int) ≤ c₁) (hcM₁ : c₁ ≤ colMaxVal)
    (hr0₂ : 0 ≤ r₂) (hrS₂ : r₂ ≤ (S : Int)) (hc0₂ : -(S : Int) ≤ c₂) (hcM₂ : c₂ ≤ colMaxVal)
    (hReady₁ : st.sems ⟨.alloc semId, [r₁, c₁]⟩ ≥ 1) (hReady₂ : st.sems ⟨.alloc semId, [r₂, c₂]⟩ ≥ 1) :
    StmtSpec ctx env st
      (.check (.intrinsic .semaphoreWait [some (semPtrExpr semSym rE₁ cE₁), some (.const 1),
        some (semPtrExpr semSym rE₂ cE₂), some (.const 1)]))
      (fun st' => st' = { st with sems := (st.sems.add ⟨.alloc semId, [r₁, c₁]⟩ (-1)).add ⟨.alloc semId, [r₂, c₂]⟩ (-1) }) := by
  have hP₁ := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR₁ hpC₁ (ctx.hRef.exprFns_eq ▸ hEvR₁) (ctx.hRef.exprFns_eq ▸ hEvC₁) hr0₁ hrS₁ hc0₁ hcM₁
  have hP₂ := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR₂ hpC₂ (ctx.hRef.exprFns_eq ▸ hEvR₂) (ctx.hRef.exprFns_eq ▸ hEvC₂) hr0₂ hrS₂ hc0₂ hcM₂
  have hEv : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st
      (.intrinsic .semaphoreWait [some (semPtrExpr semSym rE₁ cE₁), some (.const 1),
        some (semPtrExpr semSym rE₂ cE₂), some (.const 1)]) =
      .ok (.int 1, { st with sems := (st.sems.add ⟨.alloc semId, [r₁, c₁]⟩ (-1)).add ⟨.alloc semId, [r₂, c₂]⟩ (-1) }) := by
    rw [evalExpr]; simp [evalSemPairs, bind, Except.bind, hP₁, hP₂, evalExpr, hReady₁, hReady₂]
  exact
    { sound := fun st' h => by cases h with | check_pass hE _ => rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hE; exact hE.2.symm
      complete := fun _ => ⟨_, EvalStmtValid.check_ok hEv (by decide)⟩ }

theorem semSignal1_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal rVal cVal : Int} {rowE colE : Expr}
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpR : isPureExpr rowE = true) (hpC : isPureExpr colE = true)
    (hEvR : evalPureInt ctx.opEnv.exprFns env rowE = .ok rVal) (hEvC : evalPureInt ctx.opEnv.exprFns env colE = .ok cVal)
    (hr0 : 0 ≤ rVal) (hrS : rVal ≤ (S : Int)) (hc0 : -(S : Int) ≤ cVal) (hcM : cVal ≤ colMaxVal) :
    StmtSpec ctx env st
      (.check (.intrinsic .semaphoreSignal [some (semPtrExpr semSym rowE colE), some (.const 1)]))
      (fun st' => st' = { st with sems := st.sems.add ⟨.alloc semId, [rVal, cVal]⟩ 1 }) := by
  have hP := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR hpC (ctx.hRef.exprFns_eq ▸ hEvR) (ctx.hRef.exprFns_eq ▸ hEvC) hr0 hrS hc0 hcM
  have hEv : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st
      (.intrinsic .semaphoreSignal [some (semPtrExpr semSym rowE colE), some (.const 1)]) =
      .ok (.int 1, { st with sems := st.sems.add ⟨.alloc semId, [rVal, cVal]⟩ 1 }) := by
    rw [evalExpr]; simp [evalSemPairs, bind, Except.bind, hP, evalExpr]
  exact
    { sound := fun st' h => by cases h with | check_pass hE _ => rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hE; exact hE.2.symm
      complete := fun _ => ⟨_, EvalStmtValid.check_ok hEv (by decide)⟩ }

theorem semSignal2_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal r₁ c₁ r₂ c₂ : Int} {rE₁ cE₁ rE₂ cE₂ : Expr}
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpR₁ : isPureExpr rE₁ = true) (hpC₁ : isPureExpr cE₁ = true)
    (hpR₂ : isPureExpr rE₂ = true) (hpC₂ : isPureExpr cE₂ = true)
    (hEvR₁ : evalPureInt ctx.opEnv.exprFns env rE₁ = .ok r₁) (hEvC₁ : evalPureInt ctx.opEnv.exprFns env cE₁ = .ok c₁)
    (hEvR₂ : evalPureInt ctx.opEnv.exprFns env rE₂ = .ok r₂) (hEvC₂ : evalPureInt ctx.opEnv.exprFns env cE₂ = .ok c₂)
    (hr0₁ : 0 ≤ r₁) (hrS₁ : r₁ ≤ (S : Int)) (hc0₁ : -(S : Int) ≤ c₁) (hcM₁ : c₁ ≤ colMaxVal)
    (hr0₂ : 0 ≤ r₂) (hrS₂ : r₂ ≤ (S : Int)) (hc0₂ : -(S : Int) ≤ c₂) (hcM₂ : c₂ ≤ colMaxVal) :
    StmtSpec ctx env st
      (.check (.intrinsic .semaphoreSignal [some (semPtrExpr semSym rE₁ cE₁), some (.const 1),
        some (semPtrExpr semSym rE₂ cE₂), some (.const 1)]))
      (fun st' => st' = { st with sems := (st.sems.add ⟨.alloc semId, [r₁, c₁]⟩ 1).add ⟨.alloc semId, [r₂, c₂]⟩ 1 }) := by
  have hP₁ := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR₁ hpC₁ (ctx.hRef.exprFns_eq ▸ hEvR₁) (ctx.hRef.exprFns_eq ▸ hEvC₁) hr0₁ hrS₁ hc0₁ hcM₁
  have hP₂ := eval_semPtrExpr_ok (td := fun _ => true) (st := st) hLk hpR₂ hpC₂ (ctx.hRef.exprFns_eq ▸ hEvR₂) (ctx.hRef.exprFns_eq ▸ hEvC₂) hr0₂ hrS₂ hc0₂ hcM₂
  have hEv : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st
      (.intrinsic .semaphoreSignal [some (semPtrExpr semSym rE₁ cE₁), some (.const 1),
        some (semPtrExpr semSym rE₂ cE₂), some (.const 1)]) =
      .ok (.int 1, { st with sems := (st.sems.add ⟨.alloc semId, [r₁, c₁]⟩ 1).add ⟨.alloc semId, [r₂, c₂]⟩ 1 }) := by
    rw [evalExpr]; simp [evalSemPairs, bind, Except.bind, hP₁, hP₂, evalExpr]
  exact
    { sound := fun st' h => by cases h with | check_pass hE _ => rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hE; exact hE.2.symm
      complete := fun _ => ⟨_, EvalStmtValid.check_ok hEv (by decide)⟩ }

theorem evalPureInt_const_sync (fnEnv : PureExprEnv) (env : Env) (k : Int) :
    evalPureInt fnEnv env (.const k) = .ok k := by
  simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]

/-- `StmtSpec` lifted to statement lists (`EvalStmts` / `EvalStmtsValid`), enabling associative `append`. -/
structure ListSpec (ctx : SimCtx) (env : Env) (st : RuntimeState) (stmts : List Stmt)
    (Post : RuntimeState → Prop) : Prop where
  sound : ∀ st', EvalStmts ctx.rtEnv env st stmts (.ok st') → Post st'
  complete : CompleteCtx ctx →
    ∃ st', EvalStmtsValid ctx.opEnv ctx.spec ctx.rtEnv env st stmts (.ok st')

theorem ListSpec.conseq {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {stmts : List Stmt} {P Q : RuntimeState → Prop}
    (h : ListSpec ctx env st stmts P) (hImp : ∀ st', P st' → Q st') :
    ListSpec ctx env st stmts Q where
  sound st' hEv := hImp st' (h.sound st' hEv)
  complete := h.complete

theorem ListSpec.toMkBlock {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {stmts : List Stmt} {Post : RuntimeState → Prop}
    (h : ListSpec ctx env st stmts Post) : StmtSpec ctx env st (Stmt.mkBlock stmts) Post where
  sound st' hEv := h.sound st' (evalStmt_mkBlock_iff.mp hEv)
  complete cctx := let ⟨st', hv⟩ := h.complete cctx; ⟨st', evalStmtValid_mkBlock_of_evalStmtsValid stmts hv⟩

theorem ListSpec.ofSingle {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {s : Stmt} {Post : RuntimeState → Prop}
    (h : StmtSpec ctx env st s Post) : ListSpec ctx env st [s] Post where
  sound st' hEv := by cases hEv with | cons_ok h1 h2 => cases h2; exact h.sound st' h1
  complete cctx := let ⟨st', hv⟩ := h.complete cctx; ⟨st', .cons_ok hv (.nil env st')⟩

private theorem evalStmtsValid_append_local {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} : ∀ {xs ys : List Stmt} {s0 s1 s2 : RuntimeState},
      EvalStmtsValid opEnv spec rtEnv env s0 xs (.ok s1) →
      EvalStmtsValid opEnv spec rtEnv env s1 ys (.ok s2) →
      EvalStmtsValid opEnv spec rtEnv env s0 (xs ++ ys) (.ok s2)
  | [], _, _, _, _, h1, h2 => by cases h1; exact h2
  | _ :: _, _, _, _, _, h1, h2 => by cases h1 with | cons_ok ha hr => exact .cons_ok ha (evalStmtsValid_append_local hr h2)

theorem ListSpec.append {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {xs ys : List Stmt} {Mid Post : RuntimeState → Prop}
    (h₁ : ListSpec ctx env st xs Mid)
    (h₂ : ∀ st₁, Mid st₁ → ListSpec ctx env st₁ ys Post) :
    ListSpec ctx env st (xs ++ ys) Post where
  sound st' hEv := by
    rcases (evalStmts_append_iff ..).mp hEv with ⟨st₁, hX, hY⟩ | ⟨_, _, hF⟩
    · exact (h₂ st₁ (h₁.sound st₁ hX)).sound st' hY
    · exact absurd hF (by simp)
  complete cctx := by
    obtain ⟨st₁, hv1⟩ := h₁.complete cctx
    have hM := h₁.sound st₁ hv1.toEvalStmts
    obtain ⟨st₂, hv2⟩ := (h₂ st₁ hM).complete cctx
    exact ⟨st₂, evalStmtsValid_append_local hv1 hv2⟩

theorem ListSpec.ofList {ctx : SimCtx} {env : Env} (Inv : List Stmt → RuntimeState → Prop) :
    ∀ {stmts : List Stmt} {st : RuntimeState}, Inv stmts st →
      (∀ s rest stCur, Inv (s :: rest) stCur → StmtSpec ctx env stCur s (Inv rest)) →
      ListSpec ctx env st stmts (Inv [])
  | [], st, hInv, _ => ⟨fun _ h => by cases h; exact hInv, fun _ => ⟨st, .nil env st⟩⟩
  | s :: rest, st, hInv, hStep => by
    have hS := hStep s rest st hInv
    exact
      { sound := fun st' hEv => by cases hEv with | cons_ok h1 hR => exact (ListSpec.ofList Inv (hS.sound _ h1) hStep).sound st' hR
        complete := fun cctx => by
          obtain ⟨st₁, hv1, hInv1⟩ := hS.complete_post cctx
          obtain ⟨st₂, hvR⟩ := (ListSpec.ofList Inv hInv1 hStep).complete cctx
          exact ⟨st₂, .cons_ok hv1 hvR⟩ }

/-! ### Section 4: Semaphore Table Initialization, `emitSyncStage`, & `emitSyncBuffers` -/

theorem initStageUnblocks_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal : Int} {N : Nat}
    (hS : 2 ≤ S) (hCol : -1 ≤ colMaxVal) (hSemGe : N ≤ semId.id)
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal)) :
    ListSpec ctx env st
      ((List.range S).map fun (s : Nat) =>
        .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)]))
      (fun st' => st'.heap = st.heap ∧ SemsPreservedBelow N st.sems st'.sems ∧
        (∀ s < S, st'.sems ⟨.alloc semId, [(s : Int), -1]⟩ = 1) ∧
        (∀ p : BufPtr, (∀ s < S, p ≠ ⟨.alloc semId, [(s : Int), -1]⟩) → st'.sems p = st.sems p)) := by
  let f : Nat → Stmt := fun (s : Nat) =>
    .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])
  let Inv : List Stmt → RuntimeState → Prop := fun rem curSt =>
    ∃ k ≤ S, rem = ((List.range (S - k)).map (· + k)).map f ∧
      curSt.heap = st.heap ∧ SemsPreservedBelow N st.sems curSt.sems ∧
      (∀ s < k, curSt.sems ⟨.alloc semId, [(s : Int), -1]⟩ = 1) ∧
      (∀ p : BufPtr, (∀ s < k, p ≠ ⟨.alloc semId, [(s : Int), -1]⟩) → curSt.sems p = st.sems p)
  have hInit : Inv ((List.range S).map f) st :=
    ⟨0, Nat.zero_le S, by simp, rfl, SemsPreservedBelow.refl N st.sems, fun _ h => by omega, fun _ _ => rfl⟩
  have hRes : ListSpec ctx env st ((List.range S).map f) (Inv []) :=
    ListSpec.ofList (ctx := ctx) (env := env) Inv hInit fun u rest curSt ⟨k, hkLe, hRem, hHeap, hPres, hDone, hOther⟩ => by
    cases hDiff : S - k with
    | zero => simp [hDiff] at hRem
    | succ m =>
      have hkLt : k < S := by omega
      have hRange : List.range (m + 1) = 0 :: (List.range m).map (· + 1) := by
        rw [List.range_succ_eq_map]
      rw [hDiff, hRange] at hRem
      simp only [List.map_cons, List.map_map, Nat.zero_add, List.cons.injEq] at hRem
      rcases hRem with ⟨rfl, rfl⟩
      refine (semInitCheck_spec (rVal := (k : Int)) (cVal := -1) (cnt := 1) hLk rfl rfl
        (evalPureInt_const_sync ..) (evalPureInt_const_sync ..) (by omega) (by omega) (by omega) (by omega)).conseq fun st1 hEq => ?_
      subst hEq
      refine ⟨k + 1, by omega, ?_, hHeap, hPres.trans (SemsPreservedBelow.set_ge rfl hSemGe 1),
        fun s hs => ?_, fun p hp => ?_⟩
      · rw [show S - (k + 1) = m by omega, List.map_map]
        congr 1; funext x; simp [Function.comp, Nat.add_assoc, Nat.add_comm 1 k]
      · by_cases hsk : s = k
        · subst s; simp [Semaphores.set]
        · have hNe : (⟨.alloc semId, [(s : Int), -1]⟩ : BufPtr) ≠ ⟨.alloc semId, [(k : Int), -1]⟩ := fun h => by
            have := congrArg BufPtr.coord h; simp at this; omega
          simp [Semaphores.set, hNe, hDone s (by omega)]
      · have hNe : p ≠ ⟨.alloc semId, [(k : Int), -1]⟩ := hp k (by omega)
        simp [Semaphores.set, hNe, hOther p (fun s hs => hp s (by omega))]
  exact
    { sound := fun st' hEv => by
        obtain ⟨k, hkLe, hNil, hHeap, hPres, hDone, hOther⟩ := hRes.sound st' hEv
        have hkEq : k = S := by have := congrArg List.length hNil; simp at this; omega
        subst k; exact ⟨hHeap, hPres, hDone, hOther⟩
      complete := hRes.complete }

theorem initBackpressure_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym : Var} {semId : AllocId} {S : Nat} {colMaxVal : Int} {N : Nat}
    (hS : 2 ≤ S) (hCol : -1 ≤ colMaxVal) (hSemGe : N ≤ semId.id)
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal)) :
    ListSpec ctx env st
      ((List.range S).map fun (j : Nat) =>
        .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)]))
      (fun st' => st'.heap = st.heap ∧ SemsPreservedBelow N st.sems st'.sems ∧
        (∀ j : Int, -(S : Int) ≤ j → j < 0 → st'.sems ⟨.alloc semId, [(S : Int), j]⟩ = 1) ∧
        (∀ p : BufPtr, (∀ j : Int, -(S : Int) ≤ j → j < 0 → p ≠ ⟨.alloc semId, [(S : Int), j]⟩) → st'.sems p = st.sems p)) := by
  let f : Nat → Stmt := fun (j : Nat) =>
    .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])
  let Inv : List Stmt → RuntimeState → Prop := fun rem curSt =>
    ∃ k ≤ S, rem = ((List.range (S - k)).map (· + k)).map f ∧
      curSt.heap = st.heap ∧ SemsPreservedBelow N st.sems curSt.sems ∧
      (∀ j : Nat, j < k → curSt.sems ⟨.alloc semId, [(S : Int), -((j + 1 : Nat) : Int)]⟩ = 1) ∧
      (∀ p : BufPtr, (∀ j : Nat, j < k → p ≠ ⟨.alloc semId, [(S : Int), -((j + 1 : Nat) : Int)]⟩) → curSt.sems p = st.sems p)
  have hInit : Inv ((List.range S).map f) st :=
    ⟨0, Nat.zero_le S, by simp, rfl, SemsPreservedBelow.refl N st.sems, fun _ h => by omega, fun _ _ => rfl⟩
  have hRes : ListSpec ctx env st ((List.range S).map f) (Inv []) :=
    ListSpec.ofList (ctx := ctx) (env := env) Inv hInit fun u rest curSt ⟨k, hkLe, hRem, hHeap, hPres, hDone, hOther⟩ => by
    cases hDiff : S - k with
    | zero => simp [hDiff] at hRem
    | succ m =>
      have hkLt : k < S := by omega
      rw [hDiff, List.range_succ_eq_map] at hRem
      simp only [List.map_cons, List.map_map, Nat.zero_add, List.cons.injEq] at hRem
      rcases hRem with ⟨rfl, rfl⟩
      refine (semInitCheck_spec (rVal := (S : Int)) (cVal := -((k + 1 : Nat) : Int)) (cnt := 1) hLk rfl rfl
        (evalPureInt_const_sync ..) (evalPureInt_const_sync ..) (by omega) (by omega) (by omega) (by omega)).conseq fun st1 hEq => ?_
      subst hEq
      refine ⟨k + 1, by omega, ?_, hHeap, hPres.trans (SemsPreservedBelow.set_ge rfl hSemGe 1),
        fun j hj => ?_, fun p hp => ?_⟩
      · rw [show S - (k + 1) = m by omega, List.map_map]
        congr 1; funext x; simp [Function.comp, Nat.add_assoc, Nat.add_comm 1 k]
      · by_cases hjk : j = k
        · subst j; simp only [Semaphores.set, beq_self_eq_true, ↓reduceIte]
        · have hNe : (⟨.alloc semId, [(S : Int), -((j + 1 : Nat) : Int)]⟩ : BufPtr) ≠ ⟨.alloc semId, [(S : Int), -((k + 1 : Nat) : Int)]⟩ := fun h => by
            have := congrArg BufPtr.coord h; simp at this; omega
          simp only [Semaphores.set, beq_iff_eq, hNe, ↓reduceIte]; exact hDone j (by omega)
      · have hNe : p ≠ ⟨.alloc semId, [(S : Int), -((k + 1 : Nat) : Int)]⟩ := hp k (by omega)
        simp only [Semaphores.set, beq_iff_eq, hNe, ↓reduceIte]; exact hOther p (fun j hj => hp j (by omega))
  exact
    { sound := fun st' hEv => by
        obtain ⟨k, hkLe, hNil, hHeap, hPres, hDone, hOther⟩ := hRes.sound st' hEv
        have hkEq : k = S := by have := congrArg List.length hNil; simp at this; omega
        subst k
        refine ⟨hHeap, hPres, fun j hj1 hj2 => ?_, fun p hp => hOther p fun j hj => hp (-((j + 1 : Nat) : Int)) (by omega) (by omega)⟩
        have hIdx : ((-j - 1).toNat) < S := by omega
        have hEqJ : -(((-j - 1).toNat + 1 : Nat) : Int) = j := by omega
        rw [← hEqJ]; exact hDone (-j - 1).toNat hIdx
      complete := hRes.complete }

theorem initLoop_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym initVar : Var} {semId : AllocId} {S : Nat} {numItersM1Expr : Expr} {numItersM1Val colMaxVal : Int} {N : Nat}
    (hS : 2 ≤ S) (hNeVar : semSym ≠ initVar)
    (hpNum : isPureExpr numItersM1Expr = true)
    (hEvNum : evalPureInt ctx.opEnv.exprFns env numItersM1Expr = .ok numItersM1Val)
    (hColEq : colMaxVal = max numItersM1Val (-1)) (hSemGe : N ≤ semId.id)
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal)) :
    StmtSpec ctx env st
      (.loop initVar (.const 1) ⟨some (.const 0), some numItersM1Expr⟩ (some (.const 1))
        (Stmt.mkBlock ((List.range (S + 1)).map fun (s : Nat) =>
          .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))))
      (fun st' => st'.heap = st.heap ∧ SemsPreservedBelow N st.sems st'.sems ∧
        (∀ s ≤ S, ∀ j : Int, 0 ≤ j → j ≤ numItersM1Val → st'.sems ⟨.alloc semId, [(s : Int), j]⟩ = 0) ∧
        (∀ p : BufPtr, (∀ s ≤ S, ∀ j : Int, 0 ≤ j → j ≤ numItersM1Val → p ≠ ⟨.alloc semId, [(s : Int), j]⟩) → st'.sems p = st.sems p)) := by
  have hEvIv : evalPureInterval ctx.opEnv.exprFns env ⟨some (.const 0), some numItersM1Expr⟩ = .ok (some 0, some numItersM1Val) := by
    simp [evalPureInterval, evalPureInt_const_sync, hEvNum, bind, Except.bind, Except.map]
  have hItersEx := mem_loopIters_pos (iv := ⟨0, numItersM1Val⟩) (step := 1) (by omega) 0
  refine StmtSpec.forLoop rfl (fun e he => he.elim (fun h => by cases h; rfl) (fun h => by cases h; exact hpNum))
    (fun e he => by cases he; rfl) (fun _ step iv iters _ hEvLB hEvStp hIters => ?_)
    (fun _ => ⟨1, 1, ⟨0, numItersM1Val⟩, hItersEx.choose, evalPureInt_const_sync .., hEvIv, evalPureInt_const_sync .., hItersEx.choose_spec.1⟩)
  rw [hEvIv, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvLB
  rcases iv with ⟨lo, hi⟩; simp only at hEvLB; rcases hEvLB with ⟨rfl, rfl⟩
  rw [OptStepEval, evalPureInt_const_sync, Except.ok.injEq] at hEvStp; subst step
  let LoopInv : List Int → RuntimeState → Prop := fun suff curSt =>
    ∃ pref, iters = pref ++ suff ∧ curSt.heap = st.heap ∧ SemsPreservedBelow N st.sems curSt.sems ∧
      (∀ j ∈ pref, ∀ s ≤ S, curSt.sems ⟨.alloc semId, [(s : Int), j]⟩ = 0) ∧
      (∀ p : BufPtr, (∀ j ∈ pref, ∀ s ≤ S, p ≠ ⟨.alloc semId, [(s : Int), j]⟩) → curSt.sems p = st.sems p)
  refine ⟨LoopInv, ⟨[], rfl, rfl, SemsPreservedBelow.refl N st.sems, fun _ h => by simp at h, fun _ _ => rfl⟩,
    fun st' ⟨pref, hSp, hHeap, hPres, hZero, hOther⟩ => ?_,
    fun i rest curSt ⟨pref, hSp, hHeap, hPres, hZero, hOther⟩ => ?_⟩
  · rw [List.append_nil] at hSp; subst pref
    have hMemIters : ∀ j : Int, 0 ≤ j → j ≤ numItersM1Val → j ∈ iters := fun j hj1 hj2 => by
      obtain ⟨iters', hIt', hIff⟩ := mem_loopIters_pos (iv := ⟨0, numItersM1Val⟩) (step := 1) (by omega) j
      rw [hIters, Option.some.injEq] at hIt'; subst iters'
      exact hIff.mpr ⟨j.toNat, by dsimp only; omega, by dsimp only; exact hj2⟩
    have hOfMem : ∀ j ∈ iters, 0 ≤ j ∧ j ≤ numItersM1Val := fun j hj => by
      obtain ⟨iters', hIt', hIff⟩ := mem_loopIters_pos (iv := ⟨0, numItersM1Val⟩) (step := 1) (by omega) j
      rw [hIters, Option.some.injEq] at hIt'; subst iters'
      obtain ⟨k, rfl, hle⟩ := hIff.mp hj; dsimp only at hle ⊢; omega
    exact ⟨hHeap, hPres, fun s hs j hj1 hj2 => hZero j (hMemIters j hj1 hj2) s hs,
      fun p hp => hOther p fun j hj s hs => let ⟨h1, h2⟩ := hOfMem j hj; hp s hs j h1 h2⟩
  · have hIBnd : 0 ≤ i ∧ i ≤ numItersM1Val := by
      obtain ⟨iters', hIt', hIff⟩ := mem_loopIters_pos (iv := ⟨0, numItersM1Val⟩) (step := 1) (by omega) i
      rw [hIters, Option.some.injEq] at hIt'; subst iters'
      obtain ⟨k, rfl, hle⟩ := hIff.mp (by rw [hSp]; simp); dsimp only at hle ⊢; omega
    have hLkI : (env.set initVar (.int i)).lookupBuf semSym = some (mkSemBuf semId S colMaxVal) := by
      rw [env_lookupBuf_set_ne env _ hNeVar]; exact hLk
    have hEvInitVar : evalPureInt ctx.opEnv.exprFns (env.set initVar (.int i)) (.var initVar) = .ok i := by
      simp [evalPureInt, evalPureExpr, evalExpr, Env.set_same, Except.map, bind, Except.bind]
    let f : Nat → Stmt := fun (s : Nat) =>
      .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)])
    let RowInv : List Stmt → RuntimeState → Prop := fun rem rSt =>
      ∃ rIdx ≤ S + 1, rem = ((List.range (S + 1 - rIdx)).map (· + rIdx)).map f ∧
        rSt.heap = st.heap ∧ SemsPreservedBelow N st.sems rSt.sems ∧
        (∀ s < rIdx, rSt.sems ⟨.alloc semId, [(s : Int), i]⟩ = 0) ∧
        (∀ p : BufPtr, (∀ s < rIdx, p ≠ ⟨.alloc semId, [(s : Int), i]⟩) → rSt.sems p = curSt.sems p)
    have hRowInit : RowInv ((List.range (S + 1)).map f) curSt :=
      ⟨0, Nat.zero_le _, by simp, hHeap, hPres, fun _ h => by omega, fun _ _ => rfl⟩
    have hRowRes : StmtSpec ctx (env.set initVar (.int i)) curSt (Stmt.mkBlock ((List.range (S + 1)).map f)) (RowInv []) :=
      (ListSpec.ofList (ctx := ctx) (env := env.set initVar (.int i)) RowInv hRowInit
        fun u rRest rSt ⟨rIdx, hrLe, hRem, hRH, hRP, hRD, hRO⟩ => by
          cases hDiff : S + 1 - rIdx with
          | zero => simp [hDiff] at hRem
          | succ m =>
            have hrLt : rIdx < S + 1 := by omega
            rw [hDiff, List.range_succ_eq_map] at hRem
            simp only [List.map_cons, List.map_map, Nat.zero_add, List.cons.injEq] at hRem
            rcases hRem with ⟨rfl, rfl⟩
            refine (semInitCheck_spec (rVal := (rIdx : Int)) (cVal := i) (cnt := 0) hLkI rfl rfl
              (evalPureInt_const_sync ..) hEvInitVar (by omega) (by omega) (by omega) (by omega)).conseq fun st1 hEq => ?_
            subst hEq
            refine ⟨rIdx + 1, by omega, ?_, hRH, hRP.trans (SemsPreservedBelow.set_ge rfl hSemGe 0),
              fun s hs => ?_, fun p hp => ?_⟩
            · rw [show S + 1 - (rIdx + 1) = m by omega, List.map_map]
              congr 1; funext x; simp [Function.comp, Nat.add_assoc, Nat.add_comm 1 rIdx]
            · by_cases hsr : s = rIdx
              · subst s; simp [Semaphores.set]
              · have hNe : (⟨.alloc semId, [(s : Int), i]⟩ : BufPtr) ≠ ⟨.alloc semId, [(rIdx : Int), i]⟩ := fun h => by
                  have := congrArg BufPtr.coord h; simp at this; omega
                simp [Semaphores.set, hNe, hRD s (by omega)]
            · have hNe : p ≠ ⟨.alloc semId, [(rIdx : Int), i]⟩ := hp rIdx (by omega)
              simp [Semaphores.set, hNe, hRO p (fun s hs => hp s (by omega))]
      ).toMkBlock
    refine hRowRes.conseq fun st1 ⟨rIdx, hrLe, hNil, hRH, hRP, hRD, hRO⟩ => ?_
    have hrEq : rIdx = S + 1 := by have := congrArg List.length hNil; simp at this; omega
    subst hrEq
    have hINotInPref : i ∉ pref := by
      have hNd : iters.Nodup := by
        unfold loopIters at hIters; simp only [show ((1 : Int) == 0) = false by decide, show (1 : Int) > 0 by omega, ↓reduceIte, Bool.false_eq_true] at hIters
        split at hIters
        · simp only [Option.some.injEq] at hIters; rw [← hIters]
          exact List.Nodup.map (fun _ _ h => by omega) List.nodup_range
        · simp only [Option.some.injEq] at hIters; rw [← hIters]; exact List.nodup_nil
      rw [hSp, List.nodup_append] at hNd
      exact fun hm => hNd.2.2 i hm i List.mem_cons_self rfl
    refine ⟨pref ++ [i], by rw [hSp]; simp, hRH, hRP, fun j hj s hs => ?_, fun p hp => ?_⟩
    · rcases List.mem_append.mp hj with hOld | hEqI
      · have hNe : (⟨.alloc semId, [(s : Int), j]⟩ : BufPtr) ≠ ⟨.alloc semId, [(s : Int), i]⟩ := fun h => by
          have := congrArg BufPtr.coord h; simp at this; exact hINotInPref (this ▸ hOld)
        rw [hRO _ fun s' _ h => by have := congrArg BufPtr.coord h; simp at this; exact hINotInPref (this.2 ▸ hOld)]
        exact hZero j hOld s hs
      · rw [List.mem_singleton] at hEqI; subst j; exact hRD s (by omega)
    · rw [hRO p fun s hs => hp i (by simp) s (by omega)]
      exact hOther p fun j hj s hs => hp j (List.mem_append_left _ hj) s hs

/-- Exact `evalPureInt` value of the iteration index expression `(lv - lbMinE) / stepE` at `i = lbLo + k * step`. -/
theorem eval_kExpr_ok {fnEnv : PureExprEnv} {env : Env} {lv : Var} {lbMinE stepE : Expr}
    {lbLo stepVal : Int} {k : Nat}
    (hpMin : isPureExpr lbMinE = true) (hpStep : isPureExpr stepE = true)
    (hLv : env lv = some (.int (lbLo + (k : Int) * stepVal)))
    (hEvMin : evalPureInt fnEnv env lbMinE = .ok lbLo)
    (hEvStep : evalPureInt fnEnv env stepE = .ok stepVal) (hStepPos : 0 < stepVal) :
    evalPureInt fnEnv env (.div (.sub (.var lv) lbMinE) stepE) = .ok (k : Int) := by
  have hEvLv : evalPureInt fnEnv env (.var lv) = .ok (lbLo + (k : Int) * stepVal) := by
    simp [evalPureInt, evalPureExpr, evalExpr, hLv, Except.map, bind, Except.bind]
  have hEvSub : evalPureInt fnEnv env (.sub (.var lv) lbMinE) = .ok ((k : Int) * stepVal) := by
    have h := evalPureInt_binOp (op := .sub) hpMin hEvLv hEvMin
    simpa [Expr.sub, evalIntBinOp] using h
  have hEvDiv := evalPureInt_binOp (op := .div) hpStep hEvSub hEvStep
  have hDivEq : slinkyDiv ((k : Int) * stepVal) stepVal = (k : Int) := by
    rw [slinkyDiv_eq_ediv _ (by omega), Int.mul_ediv_cancel _ (by omega)]
  simpa [Expr.div, evalIntBinOp, hDivEq] using hEvDiv

/-- Combined soundness & completeness (`StmtSpec`) for a single synchronized pipeline stage
    `emitSyncStage semSym lv lbMinE stepE S s stageStmts`. -/
theorem emitSyncStage_spec {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {semSym lv : Var} {semId : AllocId} {lbMinE stepE : Expr}
    {S s k N : Nat} {lbLo stepVal numItersM1Val colMaxVal : Int}
    {stageStmts : List Stmt} {PostHeap : Heap → Prop}
    (hS : 2 ≤ S) (hsLt : s < S) (hSemGe : N ≤ semId.id) (hSemLtSt : semId.id < st.heap.allocs.length)
    (hkLe : (k : Int) ≤ numItersM1Val) (hColEq : colMaxVal = max numItersM1Val (-1))
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hpMin : isPureExpr lbMinE = true) (hpStep : isPureExpr stepE = true)
    (hLv : env lv = some (.int (lbLo + (k : Int) * stepVal)))
    (hEvMin : evalPureInt ctx.opEnv.exprFns env lbMinE = .ok lbLo)
    (hEvStep : evalPureInt ctx.opEnv.exprFns env stepE = .ok stepVal) (hStepPos : 0 < stepVal)
    (hStageInv : SeqSemInvStage semId S numItersM1Val k s st.sems)
    (hCore : ∀ stW : RuntimeState, stW.heap = st.heap →
      ListSpec ctx env stW stageStmts
        (fun stM => PostHeap stM.heap ∧ stW.heap.allocs.length ≤ stM.heap.allocs.length ∧
          SemsPreservedBelow stW.heap.allocs.length stW.sems stM.sems)) :
    StmtSpec ctx env st (emitSyncStage semSym lv lbMinE stepE S s stageStmts)
      (fun st' => PostHeap st'.heap ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length ∧
        SemsPreservedBelow N st.sems st'.sems ∧
        SeqSemInvStage semId S numItersM1Val k (s + 1) st'.sems) := by
  let kE := Expr.div (.sub (.var lv) lbMinE) stepE
  have hpKE : isPureExpr kE = true := by simp [kE, Expr.div, Expr.sub, isPureExpr, hpMin, hpStep]
  have hEvKE : evalPureInt ctx.opEnv.exprFns env kE = .ok (k : Int) :=
    eval_kExpr_ok hpMin hpStep hLv hEvMin hEvStep hStepPos
  have hEvKM1 : evalPureInt ctx.opEnv.exprFns env (.sub kE (.const 1)) = .ok ((k : Int) - 1) := by
    simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl hEvKE (evalPureInt_const_sync ..)
  have hEvKMS : evalPureInt ctx.opEnv.exprFns env (.sub kE (.const S)) = .ok ((k : Int) - (S : Int)) := by
    simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl hEvKE (evalPureInt_const_sync ..)
  have hpKM1 : isPureExpr (.sub kE (.const 1)) = true := by simp [Expr.sub, isPureExpr, hpKE]
  have hpKMS : isPureExpr (.sub kE (.const S)) = true := by simp [Expr.sub, isPureExpr, hpKE]
  let MidInv : Semaphores → Prop := fun sems =>
    (∀ s' < s, sems ⟨.alloc semId, [(s' : Int), (k : Int)]⟩ = 1) ∧
    (∀ s', s + 1 ≤ s' → s' < S → sems ⟨.alloc semId, [(s' : Int), (k : Int) - 1]⟩ = 1) ∧
    (∀ j : Int, (k : Int) - (S : Int) + 1 ≤ j → j < (k : Int) → sems ⟨.alloc semId, [(S : Int), j]⟩ = 1) ∧
    (∀ s', s ≤ s' → s' < S → ∀ j : Int, (k : Int) ≤ j → j ≤ numItersM1Val → sems ⟨.alloc semId, [(s' : Int), j]⟩ = 0) ∧
    (∀ s' < s, ∀ j : Int, (k : Int) + 1 ≤ j → j ≤ numItersM1Val → sems ⟨.alloc semId, [(s' : Int), j]⟩ = 0) ∧
    (∀ j : Int, (k : Int) ≤ j → j ≤ numItersM1Val → sems ⟨.alloc semId, [(S : Int), j]⟩ = 0)
  have hWait : ListSpec ctx env st
      [.check (.intrinsic .semaphoreWait
        (if s == 0 then
          [some (semPtrExpr semSym (.const 0) (.sub kE (.const 1))), some (.const 1),
           some (semPtrExpr semSym (.const S) (.sub kE (.const S))), some (.const 1)]
        else
          [some (semPtrExpr semSym (.const s) (.sub kE (.const 1))), some (.const 1)]))]
      (fun stW => stW.heap = st.heap ∧ SemsPreservedBelow N st.sems stW.sems ∧ MidInv stW.sems) := by
    apply ListSpec.ofSingle
    by_cases hs0 : s = 0
    · subst hs0
      simp only [beq_self_eq_true, ↓reduceIte]
      have hR1 : st.sems ⟨.alloc semId, [0, (k : Int) - 1]⟩ ≥ 1 := by
        have := hStageInv.rem_ready 0 (Nat.le_refl _) (by omega); simp only [Nat.cast_zero] at this; omega
      have hR2 : st.sems ⟨.alloc semId, [(S : Int), (k : Int) - (S : Int)]⟩ ≥ 1 := by
        have := hStageInv.bp_ready ((k : Int) - (S : Int)) (by simp) (by simp [show (0 : Nat) ≠ S by omega]; omega); omega
      refine (semWait2_spec hLk rfl hpKM1 rfl hpKMS (evalPureInt_const_sync ..) hEvKM1 (evalPureInt_const_sync ..) hEvKMS
        (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) hR1 hR2).conseq fun stW hEq => ?_
      subst hEq
      have hNePair : ∀ (r' : Int) (c' : Int), (r' ≠ 0 ∨ c' ≠ (k : Int) - 1) → (r' ≠ (S : Int) ∨ c' ≠ (k : Int) - (S : Int)) →
          ((st.sems.add ⟨.alloc semId, [0, (k : Int) - 1]⟩ (-1)).add ⟨.alloc semId, [(S : Int), (k : Int) - (S : Int)]⟩ (-1))
            ⟨.alloc semId, [r', c']⟩ = st.sems ⟨.alloc semId, [r', c']⟩ := fun r' c' h1 h2 => by
        have hp1 : (⟨.alloc semId, [r', c']⟩ : BufPtr) ≠ ⟨.alloc semId, [0, (k : Int) - 1]⟩ := fun h => by
          have := congrArg BufPtr.coord h; simp at this; rcases h1 with h1 | h1 <;> omega
        have hp2 : (⟨.alloc semId, [r', c']⟩ : BufPtr) ≠ ⟨.alloc semId, [(S : Int), (k : Int) - (S : Int)]⟩ := fun h => by
          have := congrArg BufPtr.coord h; simp at this; rcases h2 with h2 | h2 <;> omega
        simp [Semaphores.add, hp1, hp2]
      refine ⟨rfl, (SemsPreservedBelow.add_ge rfl hSemGe (-1)).trans (SemsPreservedBelow.add_ge rfl hSemGe (-1)),
        fun _ h => by omega,
        fun s' hs1 hs2 => by dsimp only; rw [hNePair s' ((k : Int) - 1) (Or.inl (by omega)) (Or.inl (by omega))]; exact hStageInv.rem_ready s' (by omega) hs2,
        fun j hj1 hj2 => by dsimp only; rw [hNePair S j (Or.inl (by omega)) (Or.inr (by omega))]; exact hStageInv.bp_ready j (by simp; omega) (by simp [show (0 : Nat) ≠ S by omega]; omega),
        fun s' hs1 hs2 j hj1 hj2 => by dsimp only; rw [hNePair s' j (Or.inr (by omega)) (Or.inl (by omega))]; exact hStageInv.future_zero_s s' hs1 hs2 j hj1 hj2,
        fun _ h => by omega,
        fun j hj1 hj2 => by dsimp only; rw [hNePair S j (Or.inl (by omega)) (Or.inr (by omega))]; exact hStageInv.future_zero_bp j (by simp [show (0 : Nat) ≠ S by omega]; omega) hj2⟩
    · simp only [beq_false_of_ne hs0, Bool.false_eq_true, ↓reduceIte]
      have hR1 : st.sems ⟨.alloc semId, [(s : Int), (k : Int) - 1]⟩ ≥ 1 := by
        have := hStageInv.rem_ready s (Nat.le_refl _) hsLt; omega
      refine (semWait1_spec hLk rfl hpKM1 (evalPureInt_const_sync ..) hEvKM1
        (by omega) (by omega) (by omega) (by omega) hR1).conseq fun stW hEq => ?_
      subst hEq
      have hNeP : ∀ (r' c' : Int), (r' ≠ (s : Int) ∨ c' ≠ (k : Int) - 1) →
          (st.sems.add ⟨.alloc semId, [(s : Int), (k : Int) - 1]⟩ (-1)) ⟨.alloc semId, [r', c']⟩ = st.sems ⟨.alloc semId, [r', c']⟩ := fun r' c' h1 => by
        have hp1 : (⟨.alloc semId, [r', c']⟩ : BufPtr) ≠ ⟨.alloc semId, [(s : Int), (k : Int) - 1]⟩ := fun h => by
          have := congrArg BufPtr.coord h; simp at this; rcases h1 with h1 | h1 <;> omega
        simp [Semaphores.add, hp1]
      refine ⟨rfl, SemsPreservedBelow.add_ge rfl hSemGe (-1),
        fun s' hs' => by dsimp only; rw [hNeP s' k (Or.inl (by omega))]; exact hStageInv.done_signaled s' hs',
        fun s' hs1 hs2 => by dsimp only; rw [hNeP s' ((k : Int) - 1) (Or.inl (by omega))]; exact hStageInv.rem_ready s' (by omega) hs2,
        fun j hj1 hj2 => by dsimp only; rw [hNeP S j (Or.inl (by omega))]; exact hStageInv.bp_ready j (by simp [hs0]; omega) (by simp [show s ≠ S by omega]; omega),
        fun s' hs1 hs2 j hj1 hj2 => by dsimp only; rw [hNeP s' j (Or.inr (by omega))]; exact hStageInv.future_zero_s s' hs1 hs2 j hj1 hj2,
        fun s' hs' j hj1 hj2 => by dsimp only; rw [hNeP s' j (Or.inl (by omega))]; exact hStageInv.future_zero_done s' hs' j hj1 hj2,
        fun j hj1 hj2 => by dsimp only; rw [hNeP S j (Or.inl (by omega))]; exact hStageInv.future_zero_bp j (by simp [show s ≠ S by omega]; omega) hj2⟩
  have hMid : ListSpec ctx env st
      ([.check (.intrinsic .semaphoreWait
        (if s == 0 then
          [some (semPtrExpr semSym (.const 0) (.sub kE (.const 1))), some (.const 1),
           some (semPtrExpr semSym (.const S) (.sub kE (.const S))), some (.const 1)]
        else
          [some (semPtrExpr semSym (.const s) (.sub kE (.const 1))), some (.const 1)]))] ++ stageStmts)
      (fun stM => PostHeap stM.heap ∧ st.heap.allocs.length ≤ stM.heap.allocs.length ∧
        SemsPreservedBelow N st.sems stM.sems ∧ MidInv stM.sems) := by
    refine hWait.append fun stW ⟨hWH, hWPres, hWMid⟩ => (hCore stW hWH).conseq fun stM ⟨hPostM, hLenM, hMPres⟩ => ?_
    have hSemEq : ∀ c : Coord, stM.sems ⟨.alloc semId, c⟩ = stW.sems ⟨.alloc semId, c⟩ := fun c =>
      hMPres ⟨.alloc semId, c⟩ semId rfl (hWH.symm ▸ hSemLtSt)
    refine ⟨hPostM, hWH ▸ hLenM, hWPres.trans (hMPres.mono (Nat.le_trans hSemGe (Nat.le_of_lt (hWH.symm ▸ hSemLtSt)))),
      fun s' hs' => (hSemEq _).trans (hWMid.1 s' hs'),
      fun s' h1 h2 => (hSemEq _).trans (hWMid.2.1 s' h1 h2),
      fun j h1 h2 => (hSemEq _).trans (hWMid.2.2.1 j h1 h2),
      fun s' h1 h2 j h3 h4 => (hSemEq _).trans (hWMid.2.2.2.1 s' h1 h2 j h3 h4),
      fun s' h1 j h2 h3 => (hSemEq _).trans (hWMid.2.2.2.2.1 s' h1 j h2 h3),
      fun j h1 h2 => (hSemEq _).trans (hWMid.2.2.2.2.2 j h1 h2)⟩
  unfold emitSyncStage; dsimp only
  refine (hMid.append fun stM ⟨hPostM, hLenM, hMPres, hMMid⟩ => ListSpec.ofSingle ?_).toMkBlock
  by_cases hsLast : s + 1 = S
  · simp only [beq_iff_eq.mpr hsLast, ↓reduceIte]
    refine (semSignal2_spec hLk rfl hpKE rfl hpKE (evalPureInt_const_sync ..) hEvKE (evalPureInt_const_sync ..) hEvKE
      (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)).conseq fun st' hEq => ?_
    subst hEq
    have hAtS : ((stM.sems.add ⟨.alloc semId, [(s : Int), (k : Int)]⟩ 1).add ⟨.alloc semId, [(S : Int), (k : Int)]⟩ 1)
        ⟨.alloc semId, [(s : Int), (k : Int)]⟩ = 1 := by
      have hNe : (⟨.alloc semId, [(s : Int), (k : Int)]⟩ : BufPtr) ≠ ⟨.alloc semId, [(S : Int), (k : Int)]⟩ := fun h => by
        have := congrArg BufPtr.coord h; simp at this; omega
      have hZ := hMMid.2.2.2.1 s (Nat.le_refl _) hsLt k (Int.le_refl _) hkLe
      simp [Semaphores.add, hNe, hZ]
    have hAtBP : ((stM.sems.add ⟨.alloc semId, [(s : Int), (k : Int)]⟩ 1).add ⟨.alloc semId, [(S : Int), (k : Int)]⟩ 1)
        ⟨.alloc semId, [(S : Int), (k : Int)]⟩ = 1 := by
      have hNe : (⟨.alloc semId, [(S : Int), (k : Int)]⟩ : BufPtr) ≠ ⟨.alloc semId, [(s : Int), (k : Int)]⟩ := fun h => by
        have := congrArg BufPtr.coord h; simp at this; omega
      have hZ := hMMid.2.2.2.2.2 k (Int.le_refl _) hkLe
      simp [Semaphores.add, hNe, hZ]
    have hNePair : ∀ (r' c' : Int), (r' ≠ (s : Int) ∨ c' ≠ (k : Int)) → (r' ≠ (S : Int) ∨ c' ≠ (k : Int)) →
        ((stM.sems.add ⟨.alloc semId, [(s : Int), (k : Int)]⟩ 1).add ⟨.alloc semId, [(S : Int), (k : Int)]⟩ 1)
          ⟨.alloc semId, [r', c']⟩ = stM.sems ⟨.alloc semId, [r', c']⟩ := fun r' c' h1 h2 => by
      have hp1 : (⟨.alloc semId, [r', c']⟩ : BufPtr) ≠ ⟨.alloc semId, [(s : Int), (k : Int)]⟩ := fun h => by
        have := congrArg BufPtr.coord h; simp at this; rcases h1 with h1 | h1 <;> omega
      have hp2 : (⟨.alloc semId, [r', c']⟩ : BufPtr) ≠ ⟨.alloc semId, [(S : Int), (k : Int)]⟩ := fun h => by
        have := congrArg BufPtr.coord h; simp at this; rcases h2 with h2 | h2 <;> omega
      simp [Semaphores.add, hp1, hp2]
    refine ⟨hPostM, hLenM,
      hMPres.trans ((SemsPreservedBelow.add_ge rfl hSemGe 1).trans (SemsPreservedBelow.add_ge rfl hSemGe 1)),
      ⟨fun s' hs' => by
        dsimp only
        by_cases hEqS : s' = s
        · subst s'; exact hAtS
        · rw [hNePair s' k (Or.inl (by omega)) (Or.inl (by omega))]; exact hMMid.1 s' (by omega),
       fun s' h1 h2 => by omega,
       fun j hj1 hj2 => by
         dsimp only
         simp only [hsLast, show S ≠ 0 by omega, ↓reduceIte] at hj1 hj2
         by_cases hEqJ : j = (k : Int)
         · subst j; exact hAtBP
         · rw [hNePair S j (Or.inl (by omega)) (Or.inr hEqJ)]; exact hMMid.2.2.1 j hj1 (by omega),
       fun s' h1 h2 => by omega,
       fun s' hs' j hj1 hj2 => by
         dsimp only
         rw [hNePair s' j (Or.inr (by omega)) (Or.inl (by omega))]
         by_cases hEqS : s' = s
         · subst s'; exact hMMid.2.2.2.1 s (Nat.le_refl _) hsLt j (by omega) hj2
         · exact hMMid.2.2.2.2.1 s' (by omega) j hj1 hj2,
       fun j hj1 hj2 => by
         dsimp only
         simp only [hsLast, ↓reduceIte] at hj1
         rw [hNePair S j (Or.inl (by omega)) (Or.inr (by omega))]
         exact hMMid.2.2.2.2.2 j (by omega) hj2⟩⟩
  · simp only [beq_false_of_ne hsLast, Bool.false_eq_true, ↓reduceIte]
    refine (semSignal1_spec hLk rfl hpKE (evalPureInt_const_sync ..) hEvKE
      (by omega) (by omega) (by omega) (by omega)).conseq fun st' hEq => ?_
    subst hEq
    have hAtS : (stM.sems.add ⟨.alloc semId, [(s : Int), (k : Int)]⟩ 1) ⟨.alloc semId, [(s : Int), (k : Int)]⟩ = 1 := by
      have hZ := hMMid.2.2.2.1 s (Nat.le_refl _) hsLt k (Int.le_refl _) hkLe
      simp [Semaphores.add, hZ]
    have hNeP : ∀ (r' c' : Int), (r' ≠ (s : Int) ∨ c' ≠ (k : Int)) →
        (stM.sems.add ⟨.alloc semId, [(s : Int), (k : Int)]⟩ 1) ⟨.alloc semId, [r', c']⟩ = stM.sems ⟨.alloc semId, [r', c']⟩ := fun r' c' h1 => by
      have hp1 : (⟨.alloc semId, [r', c']⟩ : BufPtr) ≠ ⟨.alloc semId, [(s : Int), (k : Int)]⟩ := fun h => by
        have := congrArg BufPtr.coord h; simp at this; rcases h1 with h1 | h1 <;> omega
      simp [Semaphores.add, hp1]
    refine ⟨hPostM, hLenM, hMPres.trans (SemsPreservedBelow.add_ge rfl hSemGe 1),
      ⟨fun s' hs' => by
        dsimp only
        by_cases hEqS : s' = s
        · subst s'; exact hAtS
        · rw [hNeP s' k (Or.inl (by omega))]; exact hMMid.1 s' (by omega),
       fun s' h1 h2 => by dsimp only; rw [hNeP s' ((k : Int) - 1) (Or.inr (by omega))]; exact hMMid.2.1 s' h1 h2,
       fun j hj1 hj2 => by
         dsimp only
         simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, hsLast, ↓reduceIte] at hj1 hj2
         rw [hNeP S j (Or.inl (by omega))]; exact hMMid.2.2.1 j hj1 hj2,
       fun s' h1 h2 j hj1 hj2 => by dsimp only; rw [hNeP s' j (Or.inl (by omega))]; exact hMMid.2.2.2.1 s' (by omega) h2 j hj1 hj2,
       fun s' hs' j hj1 hj2 => by
         dsimp only
         rw [hNeP s' j (Or.inr (by omega))]
         by_cases hEqS : s' = s
         · subst s'; exact hMMid.2.2.2.1 s (Nat.le_refl _) hsLt j (by omega) hj2
         · exact hMMid.2.2.2.2.1 s' (by omega) j hj1 hj2,
       fun j hj1 hj2 => by
         dsimp only
         simp only [hsLast, ↓reduceIte] at hj1
         rw [hNeP S j (Or.inl (by omega))]; exact hMMid.2.2.2.2.2 j hj1 hj2⟩⟩

/-- Combined soundness & completeness (`StmtSpec`) for `emitSyncBuffers sci sa sfi loopStmt`
    in the synchronized case (`2 ≤ sci.syncStages`, `sci.semSym? = some semSym`, `sci.semInitVar? = some initVar`). -/
theorem emitSyncBuffers_spec {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {sci : ScopeConcInfo} {semSym initVar : Var} {loopEnv env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} {loopStmt : Stmt}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hSci : ctx.fp.findScopeConc? r = some sci)
    (hS : 2 ≤ sci.syncStages) (hSem : sci.semSym? = some semSym) (hInit : sci.semInitVar? = some initVar)
    (hNeVar : semSym ≠ initVar)
    (hInvIn : SimInv ctx (ctx.spec.loops.parentOf r) env live done st)
    (hAgLoop : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w)
    (hStepPosFn : ∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step)
    (hStepC : CompleteCtx ctx → ∃ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step ∧ 0 < step)
    (hInvLoopOfLB : ∀ lbLo lbHi : Int, evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
      SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done st ∧
      (∀ done' st', SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done' st' → SimInv ctx (ctx.spec.loops.parentOf r) env live done' st') ∧
      (∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int lbLo)))
    (hLoop : ∀ (lbLo lbHi stepVal : Int) (st_init : RuntimeState),
      let semId : AllocId := ⟨st.heap.allocs.length⟩
      let numItersM1Val : Int := slinkyDiv (lbHi - lbLo) stepVal
      let colMaxVal : Int := max numItersM1Val (-1)
      let semBuf : BufferVal := mkSemBuf semId sci.syncStages colMaxVal
      let env_alloc : Env := loopEnv.set semSym (.buf semBuf)
      evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
      evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal → 0 < stepVal →
      st_init.heap.allocs.length = st.heap.allocs.length + 1 →
      SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done st_init →
      SemsPreservedBelow st.heap.allocs.length st.sems st_init.sems →
      SeqSemInv semId sci.syncStages numItersM1Val 0 st_init.sems →
      StmtSpec ctx env_alloc st_init loopStmt
        (fun st_loop => ∃ done' : DonePred,
          SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done' st_loop ∧
          ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧
          st_init.heap.allocs.length ≤ st_loop.heap.allocs.length ∧
          SemsPreservedBelow st.heap.allocs.length st.sems st_loop.sems)) :
    StmtSpec ctx loopEnv st (emitSyncBuffers sci sa sfi loopStmt)
      (fun st' => ∃ done' : DonePred,
        SimInv ctx (ctx.spec.loops.parentOf r) env live done' st' ∧
        ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length ∧
        SemsPreservedBelow st.heap.allocs.length st.sems st'.sems) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hAg0Loop : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → loopEnv w = env w := fun w hw0 =>
    hAgLoop w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))
  obtain ⟨eMin, hEMin, eMax, hEMax⟩ : ∃ eMin, sfi.loopBounds.min = some eMin ∧ ∃ eMax, sfi.loopBounds.max = some eMax := by
    have hB := hSFV.loopBounds_bounded
    simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hB
    obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := hB; exact ⟨a, ha, b, hb⟩
  have hpMin : isPureExpr eMin = true := (hSFV.loopBounds_safe.1 eMin hEMin).1
  have hpMax : isPureExpr eMax = true := (hSFV.loopBounds_safe.2 eMax hEMax).1
  have hpStep : isPureExpr sa.step = true := hScV.step_safe.1
  let numE := Expr.div (.sub eMax eMin) sa.step
  let colMaxE := Expr.max numE (.const (-1))
  have hpNum : isPureExpr numE = true := by simp [numE, Expr.div, Expr.sub, isPureExpr, hpMax, hpMin, hpStep]
  have hpColMax : isPureExpr colMaxE = true := by simp [colMaxE, Expr.max, isPureExpr, hpNum]
  let S := sci.syncStages
  let semDims : List DimExpr :=
    [ { bounds := ⟨some (.const 0), some (.const S)⟩, stride := none, foldFactor := none },
      { bounds := ⟨some (.const (-(S : Int))), some colMaxE⟩, stride := none, foldFactor := none } ]
  have hSemDimsEval : ∀ (s0 : RuntimeState) (lbLo lbHi stepVal : Int),
      evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
      evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal →
      let numVal := slinkyDiv (lbHi - lbLo) stepVal
      let colMaxVal := max numVal (-1)
      let rawDims : List DimVal :=
        [ { min := 0, max := (S : Int), stride := 1, foldFactor := DimVal.unfolded },
          { min := -(S : Int), max := colMaxVal, stride := 1, foldFactor := DimVal.unfolded } ]
      evalPureInt ctx.opEnv.exprFns loopEnv numE = .ok numVal ∧
      evalDimExprs ctx.rtEnv.exprFns (fun _ => true) loopEnv s0 semDims 1 DimVal.unfolded = .ok (rawDims, s0) ∧
      dropTrailingBroadcasts rawDims = rawDims ∧
      rawDims.all (fun d => d.allocExtent ≥ 0) = true := by
    intro s0 lbLo lbHi stepVal hLB hStp
    obtain ⟨hEvMin, hEvMax⟩ := (evalPureInterval_iff ..).mp hLB
    rw [hEMin] at hEvMin; rw [hEMax] at hEvMax
    have hEvSub : evalPureInt ctx.opEnv.exprFns loopEnv (.sub eMax eMin) = .ok (lbHi - lbLo) := by
      simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) hpMin hEvMax hEvMin
    have hEvNum : evalPureInt ctx.opEnv.exprFns loopEnv numE = .ok (slinkyDiv (lbHi - lbLo) stepVal) := by
      simpa [numE, Expr.div, evalIntBinOp] using evalPureInt_binOp (op := .div) hpStep hEvSub hStp
    have hEvColMax : evalPureInt ctx.opEnv.exprFns loopEnv colMaxE = .ok (max (slinkyDiv (lbHi - lbLo) stepVal) (-1)) := by
      simpa [colMaxE, Expr.max, evalIntBinOp] using evalPureInt_binOp (op := .max) rfl hEvNum (evalPureInt_const_sync ..)
    have hEvColMaxR : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv s0 colMaxE = .ok (max (slinkyDiv (lbHi - lbLo) stepVal) (-1), s0) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalIntExpr_ok_iff_evalPureInt_ok hpColMax).mpr ⟨hEvColMax, rfl⟩
    have hConstInt : ∀ c : Int, evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv s0 (.const c) = .ok (c, s0) := fun c => by
      simp [evalIntExpr, evalExpr, bind, Except.bind]
    refine ⟨hEvNum, ?_, ?_, ?_⟩
    · simp only [semDims, evalDimExprs, List.foldlM_cons, List.foldlM_nil, evalDimExpr, evalIntervalExpr,
        evalOptIntExpr, bind, Except.bind, pure, Except.pure, hConstInt, hEvColMaxR]
      rfl
    · simp only [dropTrailingBroadcasts, List.reverse_cons, List.reverse_nil, List.nil_append,
        List.cons_append, List.dropWhile_cons, DimVal.isBroadcast, show ((1 : Int) == 0) = false by decide,
        Bool.and_false, Bool.false_eq_true, ↓reduceIte]
    · simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq,
        DimVal.allocExtent, DimVal.extent, DimVal.unfolded]
      constructor <;> split <;> omega
  have hBodySpec : ∀ (lbLo lbHi stepVal : Int),
      evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
      evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal → 0 < stepVal →
      let semId : AllocId := ⟨st.heap.allocs.length⟩
      let numVal := slinkyDiv (lbHi - lbLo) stepVal
      let colMaxVal := max numVal (-1)
      let rawDims : List DimVal :=
        [ { min := 0, max := (S : Int), stride := 1, foldFactor := DimVal.unfolded },
          { min := -(S : Int), max := colMaxVal, stride := 1, foldFactor := DimVal.unfolded } ]
      let semBuf := mkSemBuf semId S colMaxVal
      let st_alloc : RuntimeState := { st with heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims 1 .stack]⟩ }
      let env_alloc : Env := loopEnv.set semSym (.buf semBuf)
      StmtSpec ctx env_alloc st_alloc
        (Stmt.mkBlock
          (((List.range S).map fun (s : Nat) =>
              .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])) ++
            ((List.range S).map fun (j : Nat) =>
              .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])) ++
            [ .loop initVar (.const 1) ⟨some (.const 0), some numE⟩ (some (.const 1))
                (Stmt.mkBlock ((List.range (S + 1)).map fun (s : Nat) =>
                  .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))),
              loopStmt ]))
        (fun st_loop => ∃ done' : DonePred,
          SimInv ctx (ctx.spec.loops.parentOf r) env live done' { st_loop with heap := st_loop.heap.freeIfAlive semId } ∧
          ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧
          st.heap.allocs.length ≤ (st_loop.heap.freeIfAlive semId).allocs.length ∧
          SemsPreservedBelow st.heap.allocs.length st.sems st_loop.sems) := by
    intro lbLo lbHi stepVal hLB hStp hPos semId numVal colMaxVal rawDims semBuf st_alloc env_alloc
    obtain ⟨hInvLoop, hDropLoop, _⟩ := hInvLoopOfLB lbLo lbHi hLB
    have hInvAlloc : SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done st_alloc :=
      hInvLoop.alloc_semSym hSci hSem (Alloc.empty rawDims 1 .stack) semBuf
    have hEvNumLoop := (hSemDimsEval st lbLo lbHi stepVal hLB hStp).1
    have hEvNumAlloc : evalPureInt ctx.opEnv.exprFns env_alloc numE = .ok numVal := by
      have hSafeNum : ExprSafe (OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r)) numE := by
        have hMinS := hSFV.loopBounds_safe.1 eMin hEMin
        have hMaxS := hSFV.loopBounds_safe.2 eMax hEMax
        have hStpS : ExprSafe (OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r)) sa.step :=
          ⟨hScV.step_safe.1, hScV.step_safe.2.1, fun w hw => okVarAtFoldScope_mono ctx.ha.spec_eq
            (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr (hScV.step_safe.2.2 w hw))⟩
        exact ⟨hpNum, by simp [numE, Expr.div, Expr.sub, exprHasNoBufField, hMaxS.2.1, hMinS.2.1, hStpS.2.1],
          fun w hw => by
            simp only [numE, Expr.div, Expr.sub, exprMentionsVar, Bool.or_eq_true] at hw
            rcases hw with (h | h) | h
            · exact hMaxS.2.2 w h
            · exact hMinS.2.2 w h
            · exact hStpS.2.2 w h⟩
      exact (evalPureInt_agreeOn_foldScope hSafeNum fun w hw =>
        Env.set_ne loopEnv _ (semVar_ne_okVarAtFoldScope hSci (by simp [hSem]) hw)).trans hEvNumLoop
    have hLkSem : env_alloc.lookupBuf semSym = some (mkSemBuf semId S colMaxVal) := by
      simp [env_alloc, semBuf, env_lookupBuf_set_same]
    have hStep1 := initStageUnblocks_spec (ctx := ctx) (env := env_alloc) (st := st_alloc)
      (N := st.heap.allocs.length) hS (by omega) (Nat.le_refl _) hLkSem
    have hStep2 : ListSpec ctx env_alloc st_alloc _
        (fun st2 => st2.heap = st_alloc.heap ∧ SemsPreservedBelow st.heap.allocs.length st_alloc.sems st2.sems ∧
          (∀ s < S, st2.sems ⟨.alloc semId, [(s : Int), -1]⟩ = 1) ∧
          (∀ j : Int, -(S : Int) ≤ j → j < 0 → st2.sems ⟨.alloc semId, [(S : Int), j]⟩ = 1)) :=
      hStep1.append fun st1 ⟨hH1, hP1, hU1, _⟩ =>
        (initBackpressure_spec (ctx := ctx) (env := env_alloc) (st := st1)
          (N := st.heap.allocs.length) hS (by omega) (Nat.le_refl _) hLkSem).conseq
        fun st2 ⟨hH2, hP2, hBP2, hO2⟩ =>
          ⟨hH2.trans hH1, hP1.trans hP2,
           fun s hs => (hO2 _ fun j _ _ h => by have := congrArg BufPtr.coord h; simp at this; omega).trans (hU1 s hs),
           hBP2⟩
    have hStep3 : ListSpec ctx env_alloc st_alloc _
        (fun st_loop => ∃ done' : DonePred,
          SimInv ctx (ctx.spec.loops.parentOf r) env live done' { st_loop with heap := st_loop.heap.freeIfAlive semId } ∧
          ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r live env done done' ∧
          st.heap.allocs.length ≤ (st_loop.heap.freeIfAlive semId).allocs.length ∧
          SemsPreservedBelow st.heap.allocs.length st.sems st_loop.sems) :=
      hStep2.append fun st2 ⟨hH2, hP2, hU2, hBP2⟩ =>
      (ListSpec.ofSingle (initLoop_spec (ctx := ctx) (env := env_alloc) (st := st2) (N := st.heap.allocs.length)
        hS hNeVar hpNum hEvNumAlloc rfl (Nat.le_refl _) hLkSem)).append fun st3 ⟨hH3, hP3, hZ3, hO3⟩ =>
      have hInv3 : SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done st3 :=
        hInvAlloc.of_heap_eq (hH3.trans hH2)
      have hSeq0 : SeqSemInv semId S numVal 0 st3.sems :=
        ⟨fun s hs => by
          have := hO3 ⟨.alloc semId, [(s : Int), -1]⟩ fun _ _ j hj1 _ h => by have := congrArg BufPtr.coord h; simp at this; omega
          simpa using this.trans (hU2 s hs),
         fun j hj1 hj2 => by
          have := hO3 ⟨.alloc semId, [(S : Int), j]⟩ fun _ _ j' hj' _ h => by have := congrArg BufPtr.coord h; simp at this; omega
          exact this.trans (hBP2 j (by omega) (by omega)),
         fun s hs j hj1 hj2 => hZ3 s hs j (by omega) hj2⟩
      ListSpec.ofSingle ((hLoop lbLo lbHi stepVal st3 hLB hStp hPos (by rw [hH3, hH2]; simp [st_alloc])
        hInv3 (hP2.trans hP3) hSeq0).conseq fun st_loop ⟨done', hInvL, hPostL, hLenL, hPresL⟩ => by
          have hFreeLen : (st_loop.heap.freeIfAlive semId).allocs.length = st_loop.heap.allocs.length := by
            unfold Heap.freeIfAlive; cases st_loop.heap.allocs[semId.id]? with | none => rfl | some _ => dsimp only; split <;> simp
          have hLiveLt : ∀ v info, live v = some info → ∀ id, info.rootBacking = .alloc id → id.id < semId.id :=
            fun v info hLv id hBk => hInvIn.live_allocId_lt hLv hBk
          have hInvDropped := hInvL.drop_semSym_free hSci hSem hInvIn.hHeapLen hLiveLt
          exact ⟨done', hDropLoop done' _ hInvDropped, hPostL, by rw [hFreeLen]; rw [hH3, hH2] at hLenL; simp [st_alloc] at hLenL; omega, hPresL⟩)
    simpa [List.append_assoc] using hStep3.toMkBlock
  unfold emitSyncBuffers
  simp only [hS, ↓reduceIte, hSem, hInit, hEMin, hEMax, Option.getD_some]
  refine ⟨fun st' hEv => ?_, fun cctx => ?_⟩
  · generalize hOutEq : EvalOutcome.ok st' = outFinal at hEv
    cases hEv with
    | allocate_fail _ _ _ => simp at hOutEq
    | @allocate_ok _ _ st₁ st₂ _ _ _ _ _ elemSize rawDims id semBuf hAlloc out hEvEl hEvDims _ _ hAllocEqS hB =>
      cases out with
      | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok st_loop =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst st'
        have hEl : elemSize = 1 ∧ st₁ = st := by
          simp only [evalIntExpr, evalExpr, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEvEl
          exact ⟨hEvEl.1.symm, hEvEl.2.symm⟩
        have hElemEq := hEl.1; have hSt1Eq := hEl.2; subst elemSize; subst st₁
        have hConstInt : ∀ c : Int, evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (.const c) = .ok (c, st) := fun c => by
          simp [evalIntExpr, evalExpr, bind, Except.bind]
        simp only [evalDimExprs, List.foldlM_cons, List.foldlM_nil, evalDimExpr, evalIntervalExpr, evalOptIntExpr,
          bind, Except.bind, pure, Except.pure, hConstInt] at hEvDims
        cases hEvCM : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (((eMax.sub eMin).div sa.step).max (.const (-1))) with
        | error _ => rw [hEvCM] at hEvDims; cases hEvDims
        | ok pCM =>
          rw [hEvCM] at hEvDims
          simp only [Except.ok.injEq, Prod.mk.injEq] at hEvDims
          rcases hEvDims with ⟨rfl, hSt2Eq⟩
          have hCMpure : evalPureInt ctx.opEnv.exprFns loopEnv colMaxE = .ok pCM.1 ∧ pCM.2 = st := by
            rw [ctx.hRef.exprFns_eq] at hEvCM
            exact (evalIntExpr_ok_iff_evalPureInt_ok hpColMax).mp hEvCM
          rcases hCMpure with ⟨hEvColMax, hP2Eq⟩
          have hSt2 : st₂ = st := hSt2Eq.symm.trans hP2Eq; subst st₂
          simp only [colMaxE, numE, Expr.max, Expr.div, Expr.sub, evalPureInt, evalPureExpr, evalExpr,
            bind, Except.bind, Except.map] at hEvColMax
          cases hMx : evalExpr ctx.opEnv.exprFns (fun _ => false) loopEnv {} eMax with
          | error _ => simp [hMx] at hEvColMax
          | ok pMx =>
            simp only [hMx] at hEvColMax
            cases hMn : evalExpr ctx.opEnv.exprFns (fun _ => false) loopEnv pMx.2 eMin with
            | error _ => simp [hMn] at hEvColMax
            | ok pMn =>
              simp only [hMn] at hEvColMax
              cases hSubOp : evalBinOp .sub pMx.1 pMn.1 with
              | error _ => simp [hSubOp] at hEvColMax
              | ok vSub =>
                simp only [hSubOp] at hEvColMax
                cases hSt : evalExpr ctx.opEnv.exprFns (fun _ => false) loopEnv pMn.2 sa.step with
                | error _ => simp [hSt] at hEvColMax
                | ok pSt =>
                  simp only [hSt] at hEvColMax
                  cases hDivOp : evalBinOp .div vSub pSt.1 with
                  | error _ => simp [hDivOp] at hEvColMax
                  | ok vDiv =>
                    simp only [hDivOp] at hEvColMax
                    rcases pMx with ⟨vMx, sMx⟩; rcases pMn with ⟨vMn, sMn⟩; rcases pSt with ⟨vSt, sSt⟩
                    dsimp only at hSubOp hDivOp hMn hSt
                    cases vMx with
                    | int lbHi =>
                      cases vMn with
                      | int lbLo =>
                        cases vSt with
                        | int stepVal =>
                          have hEvMax : evalPureInt ctx.opEnv.exprFns loopEnv eMax = .ok lbHi :=
                            evalPureInt_eq_ok_iff.mpr ((evalExpr_of_pure_ok_iff hpMax).mp hMx).1
                          have hPMx2 : sMx = {} := ((evalExpr_of_pure_ok_iff hpMax).mp hMx).2
                          subst sMx
                          have hEvMin : evalPureInt ctx.opEnv.exprFns loopEnv eMin = .ok lbLo :=
                            evalPureInt_eq_ok_iff.mpr ((evalExpr_of_pure_ok_iff hpMin).mp hMn).1
                          have hPMn2 : sMn = {} := ((evalExpr_of_pure_ok_iff hpMin).mp hMn).2
                          subst sMn
                          have hEvStp : evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal :=
                            evalPureInt_eq_ok_iff.mpr ((evalExpr_of_pure_ok_iff hpStep).mp hSt).1
                          have hLB : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) := by
                            simp [evalPureInterval, hEMin, hEMax, hEvMin, hEvMax, bind, Except.bind, Except.map]
                          have hPos : 0 < stepVal := hStepPosFn stepVal ((evalPureInt_agreeOn_scope hScV.step_safe hAg0Loop).symm.trans hEvStp)
                          have hCmEq : pCM.1 = max (slinkyDiv (lbHi - lbLo) stepVal) (-1) := by
                            simp [evalBinOp, evalIntBinOp] at hSubOp; subst vSub
                            simp [evalBinOp, evalIntBinOp] at hDivOp; subst vDiv
                            simp [evalBinOp, evalIntBinOp] at hEvColMax; exact hEvColMax.symm
                          rw [hCmEq] at hAllocEqS
                          simp only [List.nil_append, List.cons_append, hP2Eq] at hAllocEqS hB
                          have hDrop := (hSemDimsEval st lbLo lbHi stepVal hLB hEvStp).2.2.1
                          rw [hDrop] at hAllocEqS; unfold Heap.alloc at hAllocEqS
                          simp only [Prod.mk.injEq] at hAllocEqS; rcases hAllocEqS with ⟨rfl, rfl, rfl⟩
                          exact (hBodySpec lbLo lbHi stepVal hLB hEvStp hPos).sound st_loop hB
                        | _ => simp [evalBinOp, evalIntBinOp] at hSubOp; subst vSub; simp [evalBinOp] at hDivOp
                      | _ => simp [evalBinOp] at hSubOp
                    | _ => simp [evalBinOp] at hSubOp
  · obtain ⟨stepVal, hEvStpEnv, hPos⟩ := hStepC cctx
    obtain ⟨lbLo, lbHi, hEvLBEnv⟩ := cctx.evalLoopBounds_ok hr1 hrLt hSfi hInvIn
    have hLB : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) :=
      (evalPureInterval_agreeOn_foldScope hSFV.loopBounds_safe hAgLoop).trans hEvLBEnv
    have hStp : evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal :=
      (evalPureInt_agreeOn_scope hScV.step_safe hAg0Loop).trans hEvStpEnv
    obtain ⟨_, hEvDims, hDrop, hExtNN⟩ := hSemDimsEval st lbLo lbHi stepVal hLB hStp
    obtain ⟨st_loop, hvLoop⟩ := (hBodySpec lbLo lbHi stepVal hLB hStp hPos).complete cctx
    exact ⟨{ st_loop with heap := st_loop.heap.freeIfAlive ⟨st.heap.allocs.length⟩ },
      EvalStmtValid.allocate_ok
        (show evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (.const 1) = .ok (1, st) by simp [evalIntExpr, evalExpr, bind, Except.bind])
        hEvDims (by omega) (hDrop.symm ▸ hExtNN) (by rw [hDrop]; rfl) hvLoop⟩

end Slinky.Builder


