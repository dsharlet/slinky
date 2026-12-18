/-
Per-phase `NoFailStep` preservation helpers for the concurrent swap oracle:
1. `StepPostInv` & `step_noHeap` (preserving `stmtNoHeap` across all `NoFailStep`s).
2. `step_localAlloc_like` (unified handler for `.allocate`, `.allocate_clone`, `.allocate_crop`).
3. `step_loopCrops`, `step_emitLoopCrops`, `finish_owned_sym_bind`, `step_ownedDecls_root`.
-/

module

public import Slinky.Builder.Concurrency.OracleStmtSpec

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `StepPostInv` & `step_noHeap` -/

/-- Post-step invariant for a single `NoFailStep` taken by task `tid` from `.running stmt env k`,
    holding the worker's Mode-2 phase `phaseW?` fixed (`wait`/`sig` phase transitions are handled
    separately). Since no `.running` step ever pushes `.seq _ _` onto a `.running` task's
    continuation, `TaskOuterInv`'s 3rd conjunct holds vacuously on `tid` and any spawned children. -/
def StepPostInv (oc : OracleLoopCtx) (envRawRoot : Env) (tag? : Option (StageTag oc))
    (phaseW? : Option Nat) (tid : TaskId) (k : List KontFrame) (cs cs' : ConcState) : Prop :=
  cs.tasks.length ≤ cs'.tasks.length ∧
  (∀ j, j ≠ tid.id → j < cs.tasks.length → cs'.tasks[j]? = cs.tasks[j]?) ∧
  (∀ ts', cs'.tasks[tid.id]? = some ts' →
    match ts' with
    | .running s' env' k' =>
        ExecStmtSpec oc envRawRoot tag? s' env' ∧
        (∀ f ∈ k', f ∈ k ∨ KontFrameOuterOk oc envRawRoot phaseW? f) ∧
        (∀ stmts e rest, k' ≠ .seq stmts e :: rest)
    | .returnOk k' => ∀ f ∈ k', f ∈ k ∨ KontFrameOuterOk oc envRawRoot phaseW? f
    | _ => False) ∧
  (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
    ∃ s' env', ts' = .running s' env' [] ∧ ExecStmtSpec oc envRawRoot tag? s' env')

theorem stepPostInv_setRunning {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {tid : TaskId} {k : List KontFrame} {cs : ConcState} {sh' : RuntimeState}
    {s' : Stmt} {env' : Env} {f0 : KontFrame}
    (hTidLt : tid.id < cs.tasks.length)
    (hSpec : ExecStmtSpec oc envRawRoot tag? s' env')
    (hF0 : KontFrameOuterOk oc envRawRoot phaseW? f0)
    (hNotSeq : ∀ stmts e, f0 ≠ .seq stmts e) :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs
      { cs.setTask tid (.running s' env' (f0 :: k)) with shared := sh' } := by
  refine ⟨by simp [ConcState.setTask], fun j hNe _ => by simp [ConcState.setTask, List.getElem?_set_ne (Ne.symm hNe)],
    fun ts' hAt => ?_, fun j ts' hGe hAt => by
      have hLt := (List.getElem?_eq_some_iff.mp hAt).1
      simp [ConcState.setTask] at hLt; omega⟩
  simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt; subst ts'
  refine ⟨hSpec, fun f hf => (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ hF0)) .inl,
    fun stmts e rest hEq => hNotSeq stmts e (List.cons.inj hEq).1⟩

theorem stepPostInv_setReturn {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {tid : TaskId} {k k' : List KontFrame} {cs : ConcState} {sh' : RuntimeState}
    (hTidLt : tid.id < cs.tasks.length)
    (hK : ∀ f ∈ k', f ∈ k ∨ KontFrameOuterOk oc envRawRoot phaseW? f) :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs
      { cs.setTask tid (.returnOk k') with shared := sh' } := by
  refine ⟨by simp [ConcState.setTask], fun j hNe _ => by simp [ConcState.setTask, List.getElem?_set_ne (Ne.symm hNe)],
    fun ts' hAt => ?_, fun j ts' hGe hAt => by
      have hLt := (List.getElem?_eq_some_iff.mp hAt).1
      simp [ConcState.setTask] at hLt; omega⟩
  simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt; subst ts'
  exact hK

theorem stepPostInv_spawnPar {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {tid : TaskId} {k : List KontFrame} {cs : ConcState} {sh' : RuntimeState}
    {env : Env} {sym : Var} {body : Stmt} {iters : List Int}
    (hTidLt : tid.id < cs.tasks.length)
    (hChild : ∀ x ∈ iters,
      let (wBody, wEnv) := initWorkerTask env body (some sym)
      ExecStmtSpec oc envRawRoot tag? wBody (wEnv.set sym (.int x))) :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs
      (spawnParallelLoop cs sh' tid env k sym body iters) := by
  refine ⟨by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask],
    fun j hNe hLt => by
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
      rw [List.getElem?_set_ne (Ne.symm hNe), List.getElem?_append_left hLt],
    fun ts' hAt => ?_, fun j ts' hGe hAt => ?_⟩
  · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt
    rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at hAt; subst ts'
    intro f hf
    exact (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .cleanup (.inr (.inr (.inl ⟨_, _, rfl⟩))))) .inl
  · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt
    rw [List.getElem?_set_ne (by omega), List.getElem?_append_right hGe, List.getElem?_map] at hAt
    obtain ⟨x, hxAt, hTsEq⟩ := Option.map_eq_some_iff.mp hAt
    have hxMem := List.mem_of_getElem? hxAt
    exact ⟨_, _, hTsEq.symm, hChild x hxMem⟩

theorem step_noHeap {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    {stmt : Stmt} {env : Env} {k : List KontFrame}
    (hAt : cs.tasks[tid.id]? = some (.running stmt env k))
    (hNH : stmtNoHeap stmt = true)
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hStep with
  | step_nop hA =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact stepPostInv_setReturn (sh' := cs.shared) hTidLt (fun _ h => .inl h)
  | step_check_pass hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact stepPostInv_setReturn hTidLt (fun _ h => .inl h)
  | step_block hA =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    simp only [stmtNoHeap, stmtListNoHeap_iff_all] at hNH
    exact stepPostInv_setReturn (sh' := cs.shared) hTidLt fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .seqNoHeap hNH)) .inl
  | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt; simp [stmtNoHeap] at hNH
  | step_let hA _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact stepPostInv_setRunning hTidLt (.noHeap hNH) (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
  | step_allocate_ok hA _ _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact stepPostInv_setRunning hTidLt (.noHeap hNH) (.cleanup (.inr (.inl ⟨_, _, rfl⟩))) (fun _ _ h => by cases h)
  | step_makeBuffer_ok hA _ _ _ _ _ | step_cloneBuffer hA _ | step_cropBuffer hA _ _
  | step_cropDim hA _ _ | step_sliceBuffer hA _ _ | step_sliceDim hA _ _ | step_transpose hA _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact stepPostInv_setRunning (sh' := _) hTidLt (.noHeap hNH) (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
  | step_loop_serial hA _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact stepPostInv_setReturn hTidLt fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .loopNextNoHeap hNH)) .inl
  | step_loop_parallel hA _ _ _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    have hInitNH : ∀ b e s, stmtNoHeap b = true → stmtNoHeap (initWorkerTask e b s).1 = true := fun b e s hb => by
      unfold initWorkerTask; cases b with
      | letStmt _ _ isCl _ _ => cases isCl <;> exact hb
      | _ => exact hb
    refine stepPostInv_spawnPar hTidLt fun x _ => .noHeap (hInitNH _ _ _ hNH)
  | _ => simp [hAt] at *

/-! ### Section 2: `step_localAlloc_like` (`.allocate`, `.allocate_clone`, `.allocate_crop`) -/

private theorem dimExprListEquiv_length {xs ys : List DimExpr}
    (h : dimExprListEquiv xs ys = true) : xs.length = ys.length := by
  induction xs generalizing ys with
  | nil => cases ys with | nil => rfl | cons _ _ => simp [dimExprListEquiv] at h
  | cons _ _ ih =>
    cases ys with
    | nil => simp [dimExprListEquiv] at h
    | cons _ _ => simp only [dimExprListEquiv, Bool.and_eq_true] at h; exact congrArg Nat.succ (ih h.2)

private theorem evalDimExprs_stride_one {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st' : RuntimeState} {dims : List DimExpr} {rawDims : List DimVal}
    (hNoStr : ∀ d ∈ dims, d.stride = none)
    (hEv : evalDimExprs fnEnv td env st dims 1 DimVal.unfolded = .ok (rawDims, st')) :
    rawDims.length = dims.length ∧ ∀ dv ∈ rawDims, dv.stride = 1 := by
  unfold evalDimExprs at hEv
  suffices ∀ (ds : List DimExpr) (acc : List DimVal) (s0 : RuntimeState),
      (∀ d ∈ ds, d.stride = none) → (∀ dv ∈ acc, dv.stride = 1) →
      ds.foldlM (fun p d => do let (dv, s1) ← evalDimExpr fnEnv td env p.2 d 1 DimVal.unfolded; .ok (p.1 ++ [dv], s1))
        (acc, s0) = .ok (rawDims, st') →
      rawDims.length = acc.length + ds.length ∧ ∀ dv ∈ rawDims, dv.stride = 1 by
    simpa using this dims [] st hNoStr (fun _ h => by cases h) hEv
  intro ds; induction ds with
  | nil =>
    intro acc s0 _ hAcc h
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    exact ⟨by rw [← h.1]; simp, fun dv hdv => hAcc dv (h.1 ▸ hdv)⟩
  | cons d rest ih =>
    intro acc s0 hNS hAcc h
    simp only [List.foldlM_cons, bind_except_eq_ok] at h
    obtain ⟨⟨acc1, s1⟩, hStep1, hRest⟩ := h
    simp only [Except.ok.injEq, Prod.mk.injEq] at hStep1
    obtain ⟨⟨dv, s1'⟩, hD, rfl, rfl⟩ := hStep1
    have hStr1 : dv.stride = 1 := by
      unfold evalDimExpr at hD
      rw [hNS d List.mem_cons_self] at hD
      simp only [bind_except_eq_ok, Except.ok.injEq] at hD
      obtain ⟨⟨iv, s2⟩, _, ⟨st1, s3⟩, hS1, ⟨ff, s4⟩, _, hEq⟩ := hD
      injection hS1 with hSt1; injection hSt1 with hSt2
      injection hEq with hDv; rw [← hDv]; exact hSt2.symm
    obtain ⟨hL, hAll⟩ := ih (acc ++ [dv]) s1' (fun x hx => hNS x (List.mem_cons_of_mem _ hx))
      (fun x hx => (List.mem_append.mp hx).elim (hAcc x) (fun h1 => (List.mem_singleton.mp h1) ▸ hStr1)) hRest
    exact ⟨by simp at hL ⊢; omega, hAll⟩

theorem suffix_of_cons_suffix {α : Type _} {a : α} {xs ys : List α} (h : (a :: xs) <:+ ys) : xs <:+ ys :=
  let ⟨p, hp⟩ := h; ⟨p ++ [a], by simpa [List.append_assoc] using hp⟩

/-- Unified handler for `.allocate targetSym storage esE dimsB bodyRaw` under `SameOuterStmt`
    (`.allocate`, `.allocate_clone`, or `.allocate_crop`), producing a local (`≥ N₀`) buffer `buf`
    together with pure `evalDimExprs` in `envRaw` and updated `LocalLocPairOk`. -/
theorem step_localAlloc_like {oc : OracleLoopCtx} {envRawRoot : Env} {rCur : LoopRef}
    {env envRaw : Env} {loc : LocalAllocMap}
    {targetSym : Var} {storage : MemoryType} {esE : Expr} {dimsB : List DimExpr}
    {bodyRaw s1 : Stmt} {nxt : Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSO : SameOuterStmt loc (.allocate targetSym storage esE dimsB bodyRaw) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hSc : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur env envRaw (stmtMentionsVar · s1))
    (hLoc : LocalLocPairOk oc.N₀ oc.ctx.opEnv.exprFns loc env envRaw)
    (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length)
    (hEsSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) esE)
    (hBoxSafe : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) (dimsB.map (·.bounds)))
    (hDimsSafe : ∀ d ∈ dimsB, d.stride = none ∧
      ∀ e, d.foldFactor = some e → ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) e)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    ∃ (body1 : Stmt) (buf : BufferVal) (rawDims : List DimVal) (f0 : KontFrame) (sh' : RuntimeState),
      SameOuterStmt (addLoc targetSym dimsB loc) bodyRaw body1 ∧
      (s1 = .allocate targetSym storage esE dimsB bodyRaw → body1 = bodyRaw) ∧
      stmtMaxVarId body1 < nxt ∧
      (∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v s1 = true) ∧
      ((∃ id, f0 = .freeOnExit id env) ∨ f0 = .restoreEnv env) ∧
      cs' = { cs.setTask tid (.running (implementCopiesAux body1 nxt).1 (env.set targetSym (.buf buf)) (f0 :: k))
              with shared := sh' } ∧
      (∀ id, buf.backing = .alloc id → oc.N₀ ≤ id.id) ∧
      NonBroadcast buf ∧ buf.rank = dimsB.length ∧ CoordMapInRange buf ∧
      evalDimExprs oc.ctx.opEnv.exprFns (fun _ => false) envRaw {} dimsB 1 DimVal.unfolded = .ok (rawDims, {}) ∧
      (∀ c : Coord, buf.ContainsCoord c → ∀ d (dv : DimVal), rawDims[d]? = some dv → dv.contains (c.getD d 0) = true) ∧
      LocalLocPairOk oc.N₀ oc.ctx.opEnv.exprFns (addLoc targetSym dimsB loc) (env.set targetSym (.buf buf)) envRaw := by
  have hDimsPure : dimsB.all isPureDimExpr = true := List.all_eq_true.mpr fun d hd => by
    have hI := hBoxSafe d.bounds (List.mem_map.mpr ⟨d, hd, rfl⟩)
    obtain ⟨hStr, hFF⟩ := hDimsSafe d hd
    simp only [isPureDimExpr, isPureIntervalExpr, Bool.and_eq_true]
    refine ⟨⟨⟨by cases h : d.bounds.min with | none => rfl | some e => exact (hI.1 e h).1,
              by cases h : d.bounds.max with | none => rfl | some e => exact (hI.2 e h).1⟩,
            by simp [isPureOptExpr, hStr]⟩,
            by cases h : d.foldFactor with | none => rfl | some e => exact (hFF e h).1⟩
  have hDimsOk : ∀ v, dimsB.any (dimExprMentionsVar v) = true → OkVarAtFoldScope oc.ctx.fp rCur v := fun v hv => by
    obtain ⟨d, hd, hM⟩ := List.any_eq_true.mp hv
    obtain ⟨hStr, hFF⟩ := hDimsSafe d hd
    have hI := hBoxSafe d.bounds (List.mem_map.mpr ⟨d, hd, rfl⟩)
    simp only [dimExprMentionsVar, hStr, Bool.or_eq_true, Bool.or_false] at hM
    rcases hM with hIv | hF
    · rcases d with ⟨⟨lo?, hi?⟩, _, _⟩
      simp only [intervalMentionsVar, Bool.or_eq_true] at hIv
      rcases hIv with h1 | h2
      · cases lo? with | none => simp at h1 | some e => exact (hI.1 e rfl).2.2 v h1
      · cases hi? with | none => simp at h2 | some e => exact (hI.2 e rfl).2.2 v h2
    · cases hf : d.foldFactor with | none => simp [hf] at hF | some e => exact (hFF e hf).2.2 v (by simpa [hf] using hF)
  cases hSO with
  | allocate hBodySO =>
    rename_i body1
    simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_allocate_ok _ _ _ _ _ _ _ _ _ elemSize rawDims id buf hAlloc sh₁ sh₂ hA hEvEs hEvD _ _ hAl =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hSub : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.allocate targetSym storage esE dimsB body1) = true :=
        fun v hv => by simp [stmtMentionsVar, hv]
      have hSh1Eq : sh₁ = cs.shared :=
        (hSc.evalInt_to_raw hEsSafe (fun v hv => by simp [stmtMentionsVar, hv]) hEvEs).1
      subst hSh1Eq
      obtain ⟨hSh2Eq, hEvDRaw⟩ := evalDimExprs_of_valRelOpt hDimsPure
        (fun v hv => hSc.hValAg v (by simp [stmtMentionsVar, hv]) (hDimsOk v hv)) hEvD
      subst hSh2Eq
      obtain ⟨hRLen, hAllStr1⟩ := evalDimExprs_stride_one (fun d hd => (hDimsSafe d hd).1) hEvD
      have hDropEq : dropTrailingBroadcasts rawDims = rawDims :=
        dropTrailingBroadcasts_of_nonBroadcast fun dv hdv => by have := hAllStr1 dv hdv; omega
      unfold Heap.alloc at hAl; simp only [Prod.mk.injEq] at hAl
      obtain ⟨rfl, rfl, rfl⟩ := hAl
      have hBufDims : (⟨.alloc ⟨cs.shared.heap.allocs.length⟩, elemSize, dropTrailingBroadcasts rawDims,
          CoordMap.identity (dropTrailingBroadcasts rawDims).length⟩ : BufferVal).dims = rawDims := hDropEq
      have hBufNb : NonBroadcast ⟨.alloc ⟨cs.shared.heap.allocs.length⟩, elemSize, dropTrailingBroadcasts rawDims,
          CoordMap.identity (dropTrailingBroadcasts rawDims).length⟩ := fun dv hdv => by
        rw [hBufDims] at hdv; have := hAllStr1 dv hdv; omega
      have hBufRk : (⟨.alloc ⟨cs.shared.heap.allocs.length⟩, elemSize, dropTrailingBroadcasts rawDims,
          CoordMap.identity (dropTrailingBroadcasts rawDims).length⟩ : BufferVal).rank = dimsB.length := by
        unfold BufferVal.rank; rw [hBufDims]; exact hRLen
      have hBufCM : CoordMapInRange ⟨.alloc ⟨cs.shared.heap.allocs.length⟩, elemSize, dropTrailingBroadcasts rawDims,
          CoordMap.identity (dropTrailingBroadcasts rawDims).length⟩ :=
        coordMapInRange_identity _ _ _
      have hBufCont : ∀ c : Coord, (⟨.alloc ⟨cs.shared.heap.allocs.length⟩, elemSize, dropTrailingBroadcasts rawDims,
          CoordMap.identity (dropTrailingBroadcasts rawDims).length⟩ : BufferVal).ContainsCoord c →
          ∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv → dv.contains (c.getD d 0) = true := fun c hc d dv hdv =>
        (DimVal.contains_iff dv _).mpr (hc d dv (hDropEq.symm ▸ hdv))
      have hBkGe : ∀ id' : AllocId, (⟨.alloc ⟨cs.shared.heap.allocs.length⟩, elemSize, dropTrailingBroadcasts rawDims,
          CoordMap.identity (dropTrailingBroadcasts rawDims).length⟩ : BufferVal).backing = .alloc id' → oc.N₀ ≤ id'.id :=
        fun id' h => by cases h; exact hN0Le
      refine ⟨body1, _, rawDims, .freeOnExit ⟨cs.shared.heap.allocs.length⟩ env, _, hBodySO,
        (fun hEq => by injection hEq), by simp only [stmtMaxVarId] at hNxt; omega, hSub, .inl ⟨_, rfl⟩, rfl,
        hBkGe, hBufNb, hBufRk, hBufCM, hEvDRaw, hBufCont,
        localLocPairOk_add_env hLoc targetSym dimsB _ hBkGe hBufNb hBufRk hBufCM fun _ _ _ => ⟨rawDims, hEvDRaw, hBufCont⟩⟩
    | _ => simp [hAt] at *
  | @allocate_clone _ _ _ _ _ symA dimsA _ body1 hLocA hpB hpA _ hEquiv hBodySO =>
    simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hA hLk =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      obtain ⟨bA, rawDimsA, hLkA, hBkA, hNbA, hRkA, hCMA, hEvA, hDomA⟩ := hLoc symA dimsA hLocA
      rw [hLk, Option.some.injEq] at hLkA; subst bA
      have hEvB : evalDimExprs oc.ctx.opEnv.exprFns (fun _ => false) envRaw {} dimsB 1 DimVal.unfolded = .ok (rawDimsA, {}) :=
        (evalDimExprs_of_dimExprListEquiv hpB hpA hEquiv).mpr hEvA
      have hRkB : srcBuf.clone.rank = dimsB.length := hRkA.trans (dimExprListEquiv_length hEquiv).symm
      refine ⟨body1, srcBuf.clone, rawDimsA, .restoreEnv env, cs.shared, hBodySO, (fun hEq => by cases hEq),
        by simp only [stmtMaxVarId] at hNxt; omega, fun v hv => by simp [stmtMentionsVar, hv],
        .inr rfl, rfl, hBkA, hNbA, hRkB, hCMA, hEvB, hDomA,
        localLocPairOk_add_env hLoc targetSym dimsB srcBuf.clone hBkA hNbA hRkB hCMA fun _ _ _ => ⟨rawDimsA, hEvB, hDomA⟩⟩
    | _ => simp [hAt] at *
  | @allocate_crop _ _ _ _ _ symA dimsA _ body1 hLocA hpB _ hLenAB hCC hBodySO =>
    simp only [implementCopiesAux] at hAt
    cases hStep with
    | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds sh₁ hA hLk hEvBnd =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      obtain ⟨bA, _, hLkA, hBkA, hNbA, hRkA, hCMA, _, _⟩ := hLoc symA dimsA hLocA
      rw [hLk, Option.some.injEq] at hLkA; subst bA
      obtain ⟨hSh1Eq, hEvBoxRaw⟩ := hSc.evalOptIntervalList_to_raw hBoxSafe
        (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
      have hEvRawList : evalOptIntervalList oc.ctx.opEnv.exprFns (fun _ => false) envRaw {} (dimsB.map (·.bounds)) =
          .ok (evalBounds, {}) :=
        (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hBoxSafe)).mpr ⟨hEvBoxRaw, rfl⟩
      obtain ⟨rawDimsB, hEvB, hLenEB, hSpecB⟩ :=
        evalOptIntervalList_to_evalDimExprs_crop hpB hLenAB hCC hEvRawList
      have hRkC : (srcBuf.cropBuffer evalBounds).rank = dimsB.length :=
        (cropBuffer_rank srcBuf evalBounds).trans (hRkA.trans hLenAB)
      have hBkC : ∀ id, (srcBuf.cropBuffer evalBounds).backing = .alloc id → oc.N₀ ≤ id.id :=
        fun id h => hBkA id (cropBuffer_backing_alloc srcBuf evalBounds id h)
      have hNbC : NonBroadcast (srcBuf.cropBuffer evalBounds) := cropBuffer_nonBroadcast hNbA evalBounds
      have hCMC : CoordMapInRange (srcBuf.cropBuffer evalBounds) := coordMapInRange_cropBuffer hCMA evalBounds
      have hLenRawB : rawDimsB.length = dimsB.length :=
        (evalDimExprs_stride_one (fun d hd => (hDimsSafe d hd).1) hEvB).1
      have hStrOk : ∀ (d : Nat) (lo? hi? : Option Int), evalBounds[d]? = some (lo?, hi?) →
          (lo?.isSome || hi?.isSome) = true → (srcBuf.dim d).stride ≠ 0 := fun d _ _ hgd _ => by
        have hdLt : d < srcBuf.dims.length := by
          have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hRkA; omega
        unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt]
        exact hNbA _ (List.getElem_mem hdLt)
      obtain ⟨hCropIff, _⟩ := cropBuffer_containsCoord_and_backing (b := srcBuf) (bounds := evalBounds)
        (by rw [← hLenEB, hLenRawB, ← hLenAB, hRkA]) hStrOk
      have hDomC : ∀ c : Coord, (srcBuf.cropBuffer evalBounds).ContainsCoord c →
          ∀ (d : Nat) (dv : DimVal), rawDimsB[d]? = some dv → dv.contains (c.getD d 0) = true := fun c hc d dv hdv => by
        have hInBox := ((hCropIff c).mp hc).2
        have hdE : d < evalBounds.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
        rcases hAtE : evalBounds[d] with ⟨lo?, hi?⟩
        obtain ⟨rfl, rfl, hStr1, _⟩ := hSpecB d dv lo? hi? hdv (by rw [List.getElem?_eq_getElem hdE, hAtE])
        obtain ⟨hLo, hHi⟩ := hInBox d (some dv.min) (some dv.max) (by rw [List.getElem?_eq_getElem hdE, hAtE])
        exact (DimVal.contains_iff dv _).mpr (.inr ⟨hLo _ rfl, hHi _ rfl⟩)
      refine ⟨body1, srcBuf.cropBuffer evalBounds, rawDimsB, .restoreEnv env, sh₁, hBodySO, (fun hEq => by cases hEq),
        by simp only [stmtMaxVarId] at hNxt; omega, fun v hv => by simp [stmtMentionsVar, hv],
        .inr rfl, rfl, hBkC, hNbC, hRkC, hCMC, hEvB, hDomC,
        localLocPairOk_add_env hLoc targetSym dimsB (srcBuf.cropBuffer evalBounds) hBkC hNbC hRkC hCMC
          fun _ _ _ => ⟨rawDimsB, hEvB, hDomC⟩⟩
    | _ => simp [hAt] at *

/-! ### Section 3: `step_loopCrops`, `step_emitLoopCrops`, `step_ownedDecls`, `step_declMid` -/

private theorem okVar_of_ancLoopVar_local {ctx : SimCtx} {r a : LoopRef} (hr : r < ctx.spec.loops.size)
    (ha1 : 1 ≤ a) (hAnc : ctx.spec.loops.Ancestor a r) :
    OkVarAtFoldScope ctx.fp r (ctx.ap.resolved.loopVar a) := by
  have hv := ctx.ha.resolved_valid
  have haLt := LoopNest.Ancestor_lt_size hv.tree_wf hr hAnc
  have hFr := resolved_loopVars_fresh hv ha1 haLt
  have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le
  exact .inl ⟨by change (ctx.ap.resolved.loopVar a).id < ctx.ap.sanitizer.nextVarId; omega,
    fun hm => by
      obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm
      have := (mem_buffers_sym_lt_nextVarId hv (ctx.ha.spec_eq ▸ hb)).1
      rw [hEq] at this; omega,
    .inr (.inl ⟨a, ha1, ctx.ha.spec_eq.symm ▸ haLt, ctx.ha.spec_eq.symm ▸ hAnc, rfl⟩)⟩

theorem step_topPipe_env_lookup {ps : PipeSemSpec} {env : Env}
    {w : Var} {val : RuntimeVal}
    (hLk : env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal))
    (hNe : w ≠ ps.semSym) :
    (env.set w val).lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) := by
  rw [Env.lookupBuf, Env.set_ne env val hNe.symm]; exact hLk

theorem var_ne_pipeSemSym_of_bufOrAux {oc : OracleLoopCtx} {ps : PipeSemSpec}
    (hPipe : oc.pipe? = some ps) {w : Var}
    (hW : (∃ b ∈ oc.ctx.spec.buffers, b.sym = w) ∨
      (∃ n ∈ oc.ctx.ap.nodes, n.uncroppedSym = some w) ∨
      (∃ v, oc.ctx.al.forest.sharedSym? v = some w) ∨
      (∃ v, oc.ctx.al.forest.viewTmpSym? v = some w)) :
    w ≠ ps.semSym := by
  obtain ⟨sci, hSci, hSem⟩ := oc.hPipeSemSym ps hPipe
  have hSR := semVar_ne_bufOrAux oc.ctx.hal hSci (v := ps.semSym) (by simp [hSem])
  rcases hW with ⟨b, hb, rfl⟩ | ⟨n, hn, hu⟩ | ⟨v, hsh⟩ | ⟨v, htmp⟩
  · exact hSR.1 b hb
  · exact hSR.2.1 n hn w hu
  · exact hSR.2.2.1 v w hsh
  · exact hSR.2.2.2.1 v w htmp

private theorem bufSym_not_okVar_or_hoist {ctx : SimCtx} {rCur : LoopRef} {b : BufferExpr}
    (hrCur : rCur < ctx.spec.loops.size) (hb : b ∈ ctx.spec.buffers) :
    (∀ v, OkVarAtFoldScope ctx.fp rCur v → v ≠ b.sym) ∧
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ b.sym) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨n, hfn, hnv⟩ := ctx.ha.nodes_complete b hb
  have hFr := emitBufferDecl_vars_fresh hrCur ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1
  rw [hnv.sym_eq] at hFr
  exact ⟨hFr.1, hFr.2.2.2.2.1⟩

/-- Step helper for `ExecStmtSpec.loopCrops`. -/
theorem step_loopCrops {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc : LocalAllocMap} {remCrops : List (Var × Nat)} {rawS s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : remCrops <:+ oc.ctx.ap.resolved.loopCrops rCur)
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = rawS)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hRaw : rawS = remCrops.foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
      (emitLoopCrops oc.ctx.al rCur
        ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al)
          (scopeBody0 oc rCur fuel sa sfi))))
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc remCrops (loopCropNodes oc.ctx.ap rCur)
      (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs')
    (hNext : remCrops = [] →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env →
      StepPostInv oc envRawRoot tag? phaseW? tid k cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  cases remCrops with
  | nil =>
    exact hNext rfl (.emitLoopCrops isTopPipe hSa hSfi (List.suffix_refl _) hTopT hTopF hRaw hSO hNxt hEnv)
  | cons hd rest =>
    rcases hd with ⟨buf, dim⟩
    rw [List.foldr_cons] at hRaw; subst rawS
    cases hSO with
    | cropDim hBodySO =>
      rename_i body1
      simp only [implementCopiesAux] at hAt
      cases hStep with
      | @step_cropDim _ _ _ _ _ _ _ _ _ srcBuf iv sh₁ hA hLk hEvIv =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hA).1
        obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find hEnv.hr1 hEnv.hrLt hSa
        have hCropMem : (buf, dim) ∈ oc.ctx.ap.resolved.loopCrops rCur :=
          hSuf.subset List.mem_cons_self
        have hNdCrops := (hv.loopCrops_valid rCur hEnv.hr1 hEnv.hrLt).2.1
        obtain ⟨pref, hPrefEq⟩ := hSuf
        have hNotInRest : ∀ p ∈ rest, p.1 ≠ buf := fun p hp hEq => by
          rw [← hPrefEq, List.map_append, List.map_cons, List.nodup_append, List.nodup_cons] at hNdCrops
          exact hNdCrops.2.1.1 (List.mem_map.mpr ⟨p, hp, hEq⟩)
        have hNotInEmit : ∀ n ∈ loopCropNodes oc.ctx.ap rCur, n.sym ≠ buf := fun n hn hEq => by
          simp only [loopCropNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hn
          have hAny := List.any_eq_false.mp hn.2.1.1.2 (buf, dim) hCropMem
          simp [hEq] at hAny
        have hLvOk : OkVarAtFoldScope oc.ctx.fp rCur sa.loopVar :=
          hScV.loopVar_eq.symm ▸ okVar_of_ancLoopVar_local hEnv.hrLt hEnv.hr1 (.refl rCur)
        have hStepSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) sa.step :=
          exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
            (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt)
            (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
        have hTileSafe : IntervalSafe (OkVarAtFoldScope oc.ctx.fp rCur)
            ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ :=
          ⟨fun _ h => by cases h; exact ⟨rfl, rfl, fun v hvM => by simp only [exprMentionsVar, beq_iff_eq] at hvM; exact hvM ▸ hLvOk⟩,
           fun _ h => by
             cases h; refine ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStepSafe.1],
               by simp [Expr.sub, Expr.add, exprHasNoBufField, hStepSafe.2.1], fun v hvM => ?_⟩
             simp only [Expr.sub, Expr.add, exprMentionsVar, beq_iff_eq, Bool.or_eq_true, Bool.or_false] at hvM
             rcases hvM with rfl | hS
             · exact hLvOk
             · exact hStepSafe.2.2 v hS⟩
        obtain ⟨_, hEvTile⟩ := evalIntervalExprWithDefault_of_valRelOpt (φ := oc.φ) (envRaw := envRaw)
          (⟨fun e he => ⟨(hTileSafe.1 e he).1, (hTileSafe.1 e he).2.1, fun _ _ => trivial⟩,
            fun e he => ⟨(hTileSafe.2 e he).1, (hTileSafe.2 e he).2.1, fun _ _ => trivial⟩⟩)
          rfl
          (fun v hvM => hEnv.hSc.hValAg v (by simp [stmtMentionsVar, hvM]) (by
            simp only [intervalMentionsVar, Option.map_some, Option.getD_some, Expr.sub, Expr.add,
              exprMentionsVar, beq_iff_eq, Bool.or_eq_true, Bool.or_false] at hvM
            rcases hvM with rfl | h2
            · exact hLvOk
            · rcases h2 with rfl | hS
              · exact hLvOk
              · exact hStepSafe.2.2 v hS))
          hEvIv
        obtain ⟨iterVal, hLvVal⟩ := (hEnv.hSc.hAncLV rCur hEnv.hr1 (.refl rCur)).1
        rw [← hScV.loopVar_eq] at hLvVal
        obtain ⟨stepVal, hStepVal, _⟩ := (hEnv.hSc.hAncLV rCur hEnv.hr1 (.refl rCur)).2.1 sa hSa
        have hEvLv : evalPureInt oc.ctx.opEnv.exprFns envRaw (.var sa.loopVar) = .ok iterVal := by
          simp [evalPureInt, evalPureExpr, evalExpr, hLvVal, Except.map, bind, Except.bind]
        have hEvMax : evalPureInt oc.ctx.opEnv.exprFns envRaw (.sub (.add (.var sa.loopVar) sa.step) (.const 1)) =
            .ok (iterVal + stepVal - 1) := by
          have hAdd := evalPureInt_binOp (op := .add) hStepSafe.1 hEvLv hStepVal
          have hC1 : evalPureInt oc.ctx.opEnv.exprFns envRaw (.const 1) = .ok 1 := evalPureInt_const_sync _ _ 1
          simpa [Expr.sub, Expr.add, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl hAdd hC1
        have hIvEq : iv.min = iterVal ∧ iv.max = iterVal + stepVal - 1 := by
          simp only [evalPureInterval, hEvLv, hEvMax, bind, Except.bind, Except.map, Except.ok.injEq,
            Prod.mk.injEq, Option.some.injEq] at hEvTile
          exact ⟨hEvTile.1.symm, hEvTile.2.symm⟩
        obtain ⟨_, bExpr, _, hfbB, _, _, _, _⟩ := (hv.loopCrops_valid rCur hEnv.hr1 hEnv.hrLt).2.2 buf dim hCropMem
        have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbB
        obtain ⟨hNotOk, hNotHoist⟩ := bufSym_not_okVar_or_hoist hEnv.hrLt hbM.1
        rw [hbM.2] at hNotOk hNotHoist
        have hSub : ∀ v, stmtMentionsVar v body1 = true →
            stmtMentionsVar v (.cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ body1) = true :=
          fun v hv => by simp [stmtMentionsVar, hv]
        have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel
            (env.set buf (.buf (srcBuf.cropDim dim iv.min iv.max))) envRaw (killLoc buf loc)
            rest (loopCropNodes oc.ctx.ap rCur)
            (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
            (stmtMentionsVar · body1) :=
          { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
            hSc := (hEnv.hSc.set_env_disj _ hNotOk hNotHoist).mono hSub
            hBuf := hEnv.hBuf.step_loopCrop hEnv.hr1 hEnv.hrLt hSa hCropMem hNotInRest hNotInEmit
              hLvVal hStepVal hIvEq hLk (by simp [stmtMentionsVar]) hSub
            hLoc := localLocPairOk_kill_env hEnv.hLoc buf _
            hRootCrops := hEnv.hRootCrops
            hOwnedRaw := hEnv.hOwnedRaw }
        have hTopT' : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
            ∃ ps, oc.pipe? = some ps ∧
              (env.set buf (.buf (srcBuf.cropDim dim iv.min iv.max))).lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
              (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
              body1 = rest.foldr (fun (buf, dim) acc =>
                .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
                (emitLoopCrops oc.ctx.al rCur
                  ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al)
                    (scopeBody0 oc rCur fuel sa sfi))) := fun ht => by
          obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
          exact ⟨r1, f1, t1, ps, hP,
            step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inl ⟨bExpr, hbM.1, hbM.2⟩)),
            hBlk, by injection hEq1⟩
        exact stepPostInv_setRunning hTidLt
          (.loopCrops isTopPipe hSa hSfi (suffix_of_cons_suffix ⟨pref, hPrefEq⟩) hTopT' hTopF rfl hBodySO
            (by simp only [stmtMaxVarId] at hNxt; omega) hEnv')
          (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
      | _ => simp [hAt] at *

/-- Step helper for `ExecStmtSpec.emitLoopCrops`. -/
theorem step_emitLoopCrops {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc : LocalAllocMap} {remEmit : List BufferNode} {rawS s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : remEmit <:+ loopCropNodes oc.ctx.ap rCur)
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = rawS)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hRaw : rawS = remEmit.foldr (fun n acc => if oc.ctx.al.isExtReadOnlyRoot n.sym then acc
      else match oc.ctx.fp.curBoundsAt rCur n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
      ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al)
        (scopeBody0 oc rCur fuel sa sfi)))
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] remEmit
      (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs')
    (hNext : ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env →
      StepPostInv oc envRawRoot tag? phaseW? tid k cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  induction remEmit generalizing rawS s1 with
  | nil =>
    exact hNext (.ownedDecls isTopPipe hSa hSfi (List.suffix_refl _) hTopT hTopF hRaw hSO hNxt hEnv)
  | cons n rest ih =>
    have hnMem : n ∈ loopCropNodes oc.ctx.ap rCur := hSuf.subset List.mem_cons_self
    have hNodeM : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hnMem).1
    obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf oc.ctx.ha hNodeM
    have hNdEmit : ((loopCropNodes oc.ctx.ap rCur).map (·.sym)).Nodup := by
      have hSub : ((loopCropNodes oc.ctx.ap rCur).map BufferNode.sym).Sublist (oc.ctx.ap.nodes.map BufferNode.sym) :=
        List.Sublist.map BufferNode.sym List.filter_sublist
      exact hSub.nodup oc.ctx.ha.nodes_nodup
    obtain ⟨pref, hPrefEq⟩ := hSuf
    have hNotInRest : ∀ n' ∈ rest, n'.sym ≠ n.sym := fun n' hn' hEq => by
      rw [← hPrefEq, List.map_append, List.map_cons, List.nodup_append, List.nodup_cons] at hNdEmit
      exact hNdEmit.2.1.1 (List.mem_map.mpr ⟨n', hn', hEq⟩)
    rw [List.foldr_cons] at hRaw
    cases hRo : oc.ctx.al.isExtReadOnlyRoot n.sym with
    | true =>
      simp only [hRo, ↓reduceIte] at hRaw
      have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] rest
          (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1) :=
        { hEnv with
          hBuf := hEnv.hBuf.step_emitCrop hEnv.hr1 hEnv.hrLt hnMem hNotInRest (fun _ h => h) (.inl ⟨hRo, rfl⟩)
          hRootCrops := rootCropsEvalOk_step_emitCrop hEnv.hRootCrops hEnv.hSc.hAgRoot (.inl hRo) }
      exact ih (suffix_of_cons_suffix ⟨pref, hPrefEq⟩) hTopT hRaw hSO hNxt hEnv' hAt hNext
    | false =>
      simp only [hRo, Bool.false_eq_true, ↓reduceIte] at hRaw
      obtain ⟨_, curBox, _, hCurB, _, _, _, hCurSafe, _⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
      rw [hbS] at hCurB
      rw [hCurB] at hRaw; dsimp only at hRaw; subst rawS
      cases hSO with
      | cropBuffer hBodySO =>
        rename_i body1
        simp only [implementCopiesAux] at hAt
        cases hStep with
        | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds sh₁ hA hLk hEvBnd =>
          rw [hA, Option.some.injEq] at hAt; cases hAt
          have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hA).1
          obtain ⟨_, hEvCurRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hCurSafe
            (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
          obtain ⟨hNotOk, hNotHoist⟩ := bufSym_not_okVar_or_hoist hEnv.hrLt hbM
          rw [hbS] at hNotOk hNotHoist
          have hSub : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cropBuffer n.sym n.sym curBox body1) = true :=
            fun v hv => by simp [stmtMentionsVar, hv]
          have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel
              (env.set n.sym (.buf (srcBuf.cropBuffer evalBounds))) envRaw (killLoc n.sym loc)
              [] rest (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
              (stmtMentionsVar · body1) :=
            { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
              hSc := (hEnv.hSc.set_env_disj _ hNotOk hNotHoist).mono hSub
              hBuf := hEnv.hBuf.step_emitCrop hEnv.hr1 hEnv.hrLt hnMem hNotInRest hSub
                (.inr ⟨hRo, curBox, evalBounds, srcBuf, hCurB, hEvCurRaw, hLk, by simp [stmtMentionsVar], rfl⟩)
              hLoc := localLocPairOk_kill_env hEnv.hLoc n.sym _
              hRootCrops := rootCropsEvalOk_step_emitCrop hEnv.hRootCrops hEnv.hSc.hAgRoot (.inr ⟨curBox, evalBounds, hCurB, hEvCurRaw⟩)
              hOwnedRaw := hEnv.hOwnedRaw }
          have hTopT' : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
              ∃ ps, oc.pipe? = some ps ∧
                (env.set n.sym (.buf (srcBuf.cropBuffer evalBounds))).lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
                (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
                body1 = rest.foldr (fun n acc => if oc.ctx.al.isExtReadOnlyRoot n.sym then acc
                  else match oc.ctx.fp.curBoundsAt rCur n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
                  ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al)
                    (scopeBody0 oc rCur fuel sa sfi)) := fun ht => by
            obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
            exact ⟨r1, f1, t1, ps, hP,
              step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inl ⟨n.expr, hbM, hbS⟩)),
              hBlk, by injection hEq1⟩
          exact stepPostInv_setRunning hTidLt
            (.emitLoopCrops isTopPipe hSa hSfi (suffix_of_cons_suffix ⟨pref, hPrefEq⟩) hTopT' hTopF rfl hBodySO
              (by simp only [stmtMaxVarId] at hNxt; omega) hEnv')
            (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
        | _ => simp [hAt] at *

theorem isDeclaredBuf_aliasParent {oc : OracleLoopCtx} {rCur : LoopRef}
    {n : BufferNode} {restOwned : List BufferNode} {p : Var} {tr : AliasTransform}
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hEdge : (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf) :
    isDeclaredBuf oc.ctx rCur (n :: restOwned) p := by
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨ch, pa, sfE, sinpE, oE, hChF, hPaF, hSfF, hOutsE, hSinpAtE, ep⟩ := (oc.ctx.hal.edges_valid n.sym p tr hEdge).unpack
  have hPaB := findNode?_basic oc.ctx.hf hPaF
  have hfbP : oc.ctx.spec.findBuffer? p = some pa.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
  by_cases hIn : p ∈ oc.ctx.spec.inputs
  · exact .inl hIn
  · by_cases hOut : p ∈ oc.ctx.spec.outputs
    · exact .inr (.inl hOut)
    · cases hcb : pa.expr.constant with
      | some _ => exact .inr (.inr (.inl ⟨pa.expr, hfbP, by simp [hcb]⟩))
      | none =>
        have hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur :=
          (sortNodesByAliasDepth_perm _ _).subset (hSuf.subset List.mem_cons_self)
        have hStN : oc.ctx.ap.resolved.storeAt n.sym = rCur := by
          simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hNOwn
          have hB := findNode?_basic oc.ctx.hf (mem_nodes_spec_buf oc.ctx.ha hNOwn.1).2.2
          rw [← hB.storeAt_eq]; exact hNOwn.2.2
        have hAncP : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) rCur := by
          have hStCh := (findNode?_basic oc.ctx.hf hChF).storeAt_eq
          have hStPa := hPaB.storeAt_eq
          have hAnc := ep.storeAt_anc
          rw [hStCh, hStPa, hStN] at hAnc; exact hAnc
        have hProdP : (oc.ctx.spec.findProducer? pa.expr.sym).isSome = true := by
          have hSfM := List.mem_of_find?_eq_some hSfF
          have hSfP := oc.ctx.ha.sanFuncs_props sfE hSfM
          rw [hPaB.expr_sym_eq]
          cases hDir : tr.isForward with
          | true =>
            have hPEq : p = sinpE.orig.buffer := (ep.fwd_sinp_buf hDir).symm
            have hIdxLt : tr.inputIdx < sfE.orig.inputs.length := by
              have := (List.getElem?_eq_some_iff.mp hSinpAtE).1; have := hSfP.inputs_len; omega
            have hOrigP := hSfP.inputProps tr.inputIdx sinpE sfE.orig.inputs[tr.inputIdx] hSinpAtE (List.getElem?_eq_getElem hIdxLt)
            have hOrigM : sinpE.orig ∈ sfE.orig.inputs := hOrigP.orig_eq ▸ List.getElem_mem hIdxLt
            obtain ⟨b0, hfb0, _, _, _, _, hSrc⟩ := hv.funcs_inputs_valid sfE.orig hSfP.orig_mem sinpE.orig hOrigM
            rw [← hPEq] at hfb0 hSrc
            rw [hfbP, Option.some.injEq] at hfb0; subst b0
            rcases hSrc with hI | hC | ⟨g, hgM, o', ho', hoEq⟩
            · exact absurd hI hIn
            · simp [hcb] at hC
            · rw [(findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hgM, o', ho', hoEq⟩]; rfl
          | false =>
            have hPEq : p = oE.buffer := (ep.bwd_out_buf hDir).symm
            rw [(findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, oE, by simp [hOutsE], hPEq.symm⟩]; rfl
        refine .inr (.inr (.inr ⟨pa.expr, hfbP, ⟨hPaB.expr_mem, hPaB.expr_sym_eq.symm ▸ hIn,
          hPaB.expr_sym_eq.symm ▸ hOut, by simp [hcb], hProdP⟩, hAncP, fun n' hn' hEq => ?_⟩))
        obtain ⟨pref, hPref⟩ := hSuf
        rcases List.mem_cons.mp hn' with hEqN | hInRest
        · rw [hEqN] at hEq; have := (oc.ctx.hal.acyclic n.sym p tr hEdge).1; rw [hEq] at this; omega
        · exact sortNodesByAliasDepth_parent_before_child
            (fun c' p' tr' h => (oc.ctx.hal.acyclic c' p' tr' h).1)
            hPref.symm hInRest (hEq.symm ▸ hEdge)

theorem scopeBufEnvOk_set_nonDecl {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {rCur : LoopRef} {env envRaw : Env}
    {n : BufferNode} {restOwned : List BufferNode} {M : Var → Bool}
    (h : ScopeBufEnvOk ctx N₀ φ live stRaw rCur env envRaw [] [] (n :: restOwned) M)
    (hrCur : rCur < ctx.spec.loops.size)
    (hn : n ∈ scopeOwnedNodes ctx.ap rCur)
    {w : Var} (val : RuntimeVal)
    (hW : w = n.sym ∨ ctx.al.forest.sharedSym? n.sym = some w ∨ ctx.al.forest.viewTmpSym? n.sym = some w) :
    ScopeBufEnvOk ctx N₀ φ live stRaw rCur (env.set w val) envRaw [] [] (n :: restOwned) M := by
  have hv := ctx.ha.resolved_valid
  have hNMem : n ∈ ctx.ap.nodes := (List.mem_filter.mp hn).1
  have hFr := emitBufferDecl_vars_fresh hrCur hNMem
  refine h.set_fresh val fun v hd => ?_
  have hVNeN : v ≠ n.sym := fun hEq => by
    subst hEq
    simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hn
    obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf ctx.ha hNMem
    have hB := findNode?_basic ctx.hf hfnN
    rcases hd with hIn | hOut | ⟨b, hfb, hcb⟩ | ⟨_, _, _, _, hNR⟩
    · have := hB.isInput_eq; rw [hn.2.1.1.1.1, decide_eq_true_eq.mpr (hbS ▸ hIn)] at this; cases this
    · have := hB.isOutput_eq; rw [hn.2.1.1.1.2, decide_eq_true_eq.mpr (hbS ▸ hOut)] at this; cases this
    · have hEqB : b = n.expr := Option.some.inj (hfb.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbM, hbS⟩))
      subst b; have := hB.isConstant_eq; rw [hn.2.1.1.2] at this; cases h0 : n.expr.constant <;> simp [h0] at hcb this
    · exact hNR n List.mem_cons_self rfl
  obtain ⟨vb, hfbV⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
  have hvbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbV
  have hNeSym : v ≠ w := by
    rcases hW with rfl | hSh | hTmp
    · exact hVNeN
    · exact hvbM.2 ▸ (hFr.2.2.2.2.2.2.2.2.2.2.2.1 w hSh).2.2.2.1 vb hvbM.1
    · exact hvbM.2 ▸ (hFr.2.2.2.2.2.2.2.2.2.2.2.2 w hTmp).2.2.2.1 vb hvbM.1
  have hNeIn : inputSymForUse ctx.ap v ≠ w := by
    unfold inputSymForUse; cases hfn : ctx.ap.findNode? v with
    | none => exact hNeSym
    | some vn =>
      dsimp only; split
      · cases hu : vn.uncroppedSym with
        | none => exact hNeSym
        | some u =>
          have hvnM := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1
          simp only [Option.getD_some]
          rcases hW with rfl | hSh | hTmp
          · obtain ⟨nbM, nbS, _⟩ := mem_nodes_spec_buf ctx.ha hNMem
            have h1 := (ctx.ha.uncropped_disjoint_hoisted vn hvnM u hu).1
            have h2 := (mem_buffers_sym_lt_nextVarId hv nbM).2
            have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le
            intro hEq; rw [hEq, ← nbS] at h1; omega
          · exact (hFr.2.2.2.2.2.2.2.2.2.2.2.1 w hSh).2.2.2.2.1 vn hvnM u hu
          · exact (hFr.2.2.2.2.2.2.2.2.2.2.2.2 w hTmp).2.2.2.2.1 vn hvnM u hu
      · exact hNeSym
  have hNeBk : emitBackingSymForAlias ctx.al v ≠ w := by
    unfold emitBackingSymForAlias
    cases hExt : extOutAliasBaseSym? ctx.al v with
    | some extU =>
      unfold extOutAliasBaseSym? at hExt; split at hExt
      · obtain ⟨k, _, hEq⟩ := Option.map_eq_some_iff.mp hExt; subst extU
        rcases hW with rfl | hSh | hTmp
        · exact (hFr.2.2.2.2.2.2.2.2.2.1 k).1
        · exact (hFr.2.2.2.2.2.2.2.2.2.2.2.1 w hSh).2.2.2.2.2.2.1 k
        · exact (hFr.2.2.2.2.2.2.2.2.2.2.2.2 w hTmp).2.2.2.2.2.2.1 k
      · cases hExt
    | none =>
      unfold AliasedPipeline.backingSymForAlias
      cases hSh' : ctx.al.forest.sharedSym? v with
      | some sh' =>
        dsimp only
        rcases hW with rfl | hSh | hTmp
        · exact (hFr.2.2.2.2.2.2.2.2.2.2.1 v sh' hSh').1
        · exact (hFr.2.2.2.2.2.2.2.2.2.2.2.1 w hSh).2.2.2.2.2.2.2 v hVNeN sh' hSh'
        · exact (hFr.2.2.2.2.2.2.2.2.2.2.2.2 w hTmp).2.2.2.2.2.2.2 v sh' hSh'
      | none => exact hNeIn
  exact ⟨hNeSym, hNeIn, hNeBk⟩

/-- Helper: finish binding `n.sym := curBuf` (either moving to `DeclMidKind.uncropped` when
    `n.uncroppedSym = some u`, or completing `step_owned` directly when `n.uncroppedSym = none`). -/
theorem finish_owned_sym_bind {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc loc' : LocalAllocMap}
    {n : BufferNode} {restOwned : List BufferNode} {withClone1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {curBuf : BufferVal}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        withClone1 = match n.uncroppedSym with
          | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
          | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc' (match n.uncroppedSym with
        | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
        | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) withClone1)
    (hNxt : stmtMaxVarId withClone1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · withClone1))
    (hLoc' : LocalLocPairOk oc.N₀ oc.ctx.opEnv.exprFns loc' (env.set n.sym (.buf curBuf)) envRaw)
    (hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym curBuf)
    (hBack : oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
      match oc.ctx.al.forest.sharedSym? n.sym with
      | some sh => ∃ backBuf, env.lookupBuf sh = some backBuf ∧
          OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym backBuf
      | none => OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym curBuf) :
    ExecStmtSpec oc envRawRoot tag? (implementCopiesAux withClone1 nxt).1 (env.set n.sym (.buf curBuf)) := by
  have hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur :=
    (sortNodesByAliasDepth_perm _ _).subset (hSuf.subset List.mem_cons_self)
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  have hFr := emitBufferDecl_vars_fresh hEnv.hrLt hNMem
  have hSc' : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur
      (env.set n.sym (.buf curBuf)) envRaw (stmtMentionsVar · withClone1) :=
    hEnv.hSc.set_env_disj _ hFr.1 hFr.2.2.2.2.1
  have hTopLk : ∀ ps, oc.pipe? = some ps →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      (env.set n.sym (.buf curBuf)).lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) :=
    fun ps hP hLk => step_topPipe_env_lookup hLk (var_ne_pipeSemSym_of_bufOrAux hP (.inl ⟨n.expr, hbM, hbS⟩))
  cases hUnc : n.uncroppedSym with
  | some u =>
    simp only [hUnc] at hSO hTopT
    have hEnvMid : ScopeEnvInv oc envRawRoot rCur fuel (env.set n.sym (.buf curBuf)) envRaw loc'
        [] [] (n :: restOwned) (stmtMentionsVar · withClone1) :=
      { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel, hSc := hSc'
        hBuf := scopeBufEnvOk_set_nonDecl hEnv.hBuf hEnv.hrLt hNOwn _ (.inl rfl), hLoc := hLoc'
        hRootCrops := hEnv.hRootCrops, hOwnedRaw := hEnv.hOwnedRaw }
    have hBack' : oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
        match oc.ctx.al.forest.sharedSym? n.sym with
        | some sh => ∃ backBuf, (env.set n.sym (.buf curBuf)).lookupBuf sh = some backBuf ∧
            OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym backBuf
        | none => OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym curBuf := fun hCh => by
      have hB := hBack hCh
      cases hSh : oc.ctx.al.forest.sharedSym? n.sym with
      | none => simpa [hSh] using hB
      | some sh =>
        rw [hSh] at hB; obtain ⟨bb, hLkB, hPB⟩ := hB
        exact ⟨bb, by rw [Env.lookupBuf, Env.set_ne env _ (hFr.2.2.2.2.2.2.2.2.2.2.1 n.sym sh hSh).1]; exact hLkB, hPB⟩
    exact .declMid isTopPipe hSa hSfi hSuf
      (fun ht => let ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht; ⟨r1, f1, t1, ps, hP, hTopLk ps hP hLkS, hBlk, hEq1⟩)
      hTopF (by simp [hUnc])
      (.uncropped u curBuf _ hUnc rfl (by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]) hCurP hBack')
      hSO hNxt hEnvMid
  | none =>
    simp only [hUnc] at hSO hTopT
    have hInUseSym : inputSymForUse oc.ctx.ap n.sym = n.sym := by
      unfold inputSymForUse; rw [hfnN]; simp [hUnc]
    have hNotOut : n.sym ∉ oc.ctx.spec.outputs := by
      simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hNOwn
      have hB := findNode?_basic oc.ctx.hf hfnN
      intro hO; have := hB.isOutput_eq; rw [hNOwn.2.1.1.1.2, decide_eq_true_eq.mpr (hbS ▸ hO)] at this; cases this
    have hExtNone : extOutAliasBaseSym? oc.ctx.al n.sym = none := by
      unfold extOutAliasBaseSym?; split
      · rw [AliasedPipeline.spec, oc.ctx.ha.spec_eq]
        have : oc.ctx.spec.outputs.idxOf? n.sym = none := by
          cases h : oc.ctx.spec.outputs.idxOf? n.sym with
          | none => rfl
          | some k =>
            have hk := List.idxOf?_eq_some_iff.mp h
            have hGet : oc.ctx.spec.outputs[k]? = some n.sym := by rw [List.getElem?_eq_getElem hk.1, hk.2.1]
            exact absurd (List.mem_of_getElem? hGet) hNotOut
        simp [this]
      · rfl
    have hBackChoice : ∃ backBuf : BufferVal,
        oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
        (env.set n.sym (.buf curBuf)).lookupBuf (emitBackingSymForAlias oc.ctx.al n.sym) = some backBuf ∧
        OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym backBuf := by
      by_cases hCh : oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true
      · have hB := hBack hCh
        unfold emitBackingSymForAlias; rw [hExtNone]; unfold AliasedPipeline.backingSymForAlias
        cases hSh : oc.ctx.al.forest.sharedSym? n.sym with
        | some sh =>
          rw [hSh] at hB; obtain ⟨bb, hLkB, hPB⟩ := hB
          exact ⟨bb, fun _ => ⟨by rw [Env.lookupBuf, Env.set_ne env _ (hFr.2.2.2.2.2.2.2.2.2.2.1 n.sym sh hSh).1]; exact hLkB, hPB⟩⟩
        | none =>
          rw [hSh] at hB
          exact ⟨curBuf, fun _ => ⟨by change (env.set n.sym (.buf curBuf)).lookupBuf (inputSymForUse oc.ctx.ap n.sym) = _; rw [hInUseSym]; simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?], hB⟩⟩
      · exact ⟨curBuf, fun h => absurd h hCh⟩
    obtain ⟨backBuf, hBackP⟩ := hBackChoice
    have hBuf' := hEnv.hBuf.step_owned hEnv.hrLt hNOwn (fun _ h => h)
      (fun w hNe _ _ _ => Env.set_ne env _ hNe)
      (by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]) hCurP
      (by rw [hInUseSym]; simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]) ⟨hCurP.hOuterView, hCurP.hMutMeta⟩ hBackP
    exact .ownedDecls isTopPipe hSa hSfi (suffix_of_cons_suffix hSuf)
      (fun ht => let ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht; ⟨r1, f1, t1, ps, hP, hTopLk ps hP hLkS, hBlk, hEq1⟩)
      hTopF rfl hSO hNxt
      { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel, hSc := hSc', hBuf := hBuf', hLoc := hLoc'
        hRootCrops := hEnv.hRootCrops
        hOwnedRaw := ownedRawEvalOk_step_owned hEnv.hOwnedRaw hEnv.hrLt hNOwn hCurP }

/-- Step helper for `ExecStmtSpec.ownedDecls` when `parentOf? n.sym = none` (unaliased root allocation). -/
theorem step_ownedDecls_root {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat} {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {env envRaw : Env} {loc : LocalAllocMap} {n : BufferNode} {restOwned : List BufferNode} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa)
    (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hParNone : oc.ctx.al.forest.parentOf? n.sym = none)
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = (n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc ((n :: restOwned).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1))
    (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur :=
    (sortNodesByAliasDepth_perm _ _).subset (hSuf.subset List.mem_cons_self)
  have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
  obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
  have hNB := findNode?_basic oc.ctx.hf hfnN
  have hNOwnSpec : n ∈ oc.ctx.ap.nodes ∧ ((((!n.isInput) = true ∧ (!n.isOutput) = true) ∧ (!n.isConstant) = true) ∧
      (oc.ctx.ap.spec.findProducer? n.sym).isSome = true) ∧ n.storeAt = rCur := by
    simpa [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, beq_iff_eq] using hNOwn
  have hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur := by
    rw [← hNB.storeAt_eq]; exact hNOwnSpec.2.2
  have hStoreAtN : n.storeAt = rCur := hNB.storeAt_eq.trans hStEq
  have hNotIn : n.expr.sym ∉ oc.ctx.spec.inputs := fun hI => by
    have hF := hNOwnSpec.2.1.1.1.1; simp [hNB.isInput_eq, hbS ▸ hI] at hF
  have hNotOut : n.expr.sym ∉ oc.ctx.spec.outputs := fun hO => by
    have hF := hNOwnSpec.2.1.1.1.2; simp [hNB.isOutput_eq, hbS ▸ hO] at hF
  have hNV := oc.ctx.ha.nodeValid hbM (hbS ▸ hfnN)
  have hEsSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) n.elemSize :=
    exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
      (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0)))
      (hNV.elemSize_safe hNotIn hNotOut)
  obtain ⟨rawBox, _, hRawB, _, hRawLen, _, hRawSafe, _, hRawBndFn⟩ :=
    oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
  have hRawBnd : isBoundedBox rawBox = true := (hRawBndFn hNotIn).1
  rw [hbS] at hRawB
  have hOrigEq : (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds = rawBox := by
    rw [hStoreAtN, hRawB]; rfl
  let allocBox := oc.ctx.al.physBoundsAtStore n.sym
  let allocDims : List DimExpr := (allocBox.zipIdx).map fun (iv, d) =>
    { bounds := iv, stride := none, foldFactor := (oc.ctx.fp.dimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) }
  have hAllocBoxProps : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur) allocBox ∧
      isBoundedBox allocBox = true ∧ allocBox.length = n.expr.dims.length ∧
      (oc.ctx.al.forest.sharedSym? n.sym = none → allocBox = rawBox) := by
    cases hSh : oc.ctx.al.forest.sharedSym? n.sym with
    | none =>
      have hNotG : n.sym ∉ oc.ctx.al.forest.wasGrown := fun hG => by
        have := (oc.ctx.hal.sharedSyms_complete n.sym).mp hG; simp [hSh] at this
      have hPhysNone : oc.ctx.al.forest.physBoundsOf? n.sym = none := by
        cases hp : oc.ctx.al.forest.physBoundsOf? n.sym with
        | none => rfl
        | some pb =>
          exact absurd (oc.ctx.hal.physBounds_only_grown n.sym (by simp [hp])) hNotG
      have hEq : allocBox = rawBox := by
        simp only [allocBox, AliasedPipeline.physBoundsAtStore, hPhysNone, hfnN, hOrigEq]
      exact ⟨hEq ▸ hRawSafe, hEq ▸ hRawBnd, hEq ▸ hRawLen, fun _ => hEq⟩
    | some sh =>
      have hG : n.sym ∈ oc.ctx.al.forest.wasGrown := (oc.ctx.hal.sharedSyms_complete n.sym).mpr (by simp [hSh])
      obtain ⟨n', pBox, _, hGV⟩ := oc.ctx.hal.grown_valid n.sym hG
      have hNEq : n' = n := Option.some.inj (hGV.findNode.symm.trans hfnN); subst n'
      have hEq : allocBox = pBox := by simp [allocBox, AliasedPipeline.physBoundsAtStore, hGV.physBounds]
      exact ⟨hEq ▸ hStoreAtN ▸ hGV.boxSafe, hEq ▸ hGV.bounded, hEq ▸ hGV.rank_eq, fun h => by cases h⟩
  obtain ⟨hAllocSafe, hAllocBnd, hAllocLen, hAllocUngrown⟩ := hAllocBoxProps
  have hMapBounds : allocDims.map (·.bounds) = allocBox := by
    suffices ∀ (xs : List IntervalExpr) (k : Nat), ((xs.zipIdx k).map fun p => p.1) = xs by
      simp [allocDims, List.map_map, Function.comp_def, this allocBox 0]
    intro xs; induction xs with
    | nil => intro _; rfl
    | cons x rest ih => intro k; simp [List.zipIdx_cons, ih (k + 1)]
  have hDimsSafe : ∀ d ∈ allocDims, d.stride = none ∧
      ∀ e, d.foldFactor = some e → ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) e := fun d hd => by
    obtain ⟨⟨iv, idx⟩, _, rfl⟩ := List.mem_map.mp hd
    refine ⟨rfl, fun e he => ?_⟩
    obtain ⟨fi, _, rfl⟩ := Option.map_eq_some_iff.mp he
    exact ⟨rfl, rfl, fun _ hm => by simp [exprMentionsVar] at hm⟩
  have hFr := emitBufferDecl_vars_fresh hEnv.hrLt hNMem
  rw [List.foldr_cons] at hSO hTopT; unfold emitBufferDecl at hSO hTopT
  simp only [hParNone] at hSO hTopT
  cases hSh : oc.ctx.al.forest.sharedSym? n.sym with
  | some sh =>
    simp only [hSh] at hSO hTopT
    obtain ⟨body1, shBuf, _, f0, sh', hBodySO, hEqBody1, hNxt1, hSub1, hF0, hCs', hBkGe, hNbSh, hRkSh, hCMSh, _, _, hLoc1⟩ :=
      step_localAlloc_like hSO hNxt hEnv.hSc hEnv.hLoc hN0Le hEsSafe (hMapBounds ▸ hAllocSafe) hDimsSafe hAt hStep
    rw [hCs']
    have hRkSh' : shBuf.rank = n.expr.dims.length := by
      rw [hRkSh]; simp only [List.length_map, List.length_zipIdx]; exact hAllocLen
    have hEnv1 : ScopeEnvInv oc envRawRoot rCur fuel (env.set sh (.buf shBuf)) envRaw (addLoc sh allocDims loc)
        [] [] (n :: restOwned) (stmtMentionsVar · body1) :=
      { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
        hSc := (hEnv.hSc.set_env_disj _ (hFr.2.2.2.2.2.2.2.2.2.2.2.1 sh hSh).1
          (hFr.2.2.2.2.2.2.2.2.2.2.2.1 sh hSh).2.2.1).mono hSub1
        hBuf := (scopeBufEnvOk_set_nonDecl hEnv.hBuf hEnv.hrLt hNOwn _ (.inr (.inl hSh))).mono hSub1
        hLoc := hLoc1
        hRootCrops := hEnv.hRootCrops
        hOwnedRaw := hEnv.hOwnedRaw }
    have hTopT1 : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧
          (env.set sh (.buf shBuf)).lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
          body1 = .cropBuffer n.sym sh ((oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds)
            (match n.uncroppedSym with
              | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
              | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) := fun ht => by
      obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
      exact ⟨r1, f1, t1, ps, hP,
        step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inr (.inr (.inl ⟨n.sym, hSh⟩)))),
        hBlk, hEqBody1 hEq1⟩
    have hLkSh : (env.set sh (.buf shBuf)).lookupBuf sh = some shBuf := by
      simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]
    rw [hOrigEq] at hTopT1
    exact stepPostInv_setRunning hTidLt
      (.declMid isTopPipe hSa hSfi hSuf hTopT1 hTopF rfl
        (.rootCrop sh shBuf rawBox hParNone hSh hRawB hOrigEq.symm hLkSh hBkGe hNbSh hRkSh' hCMSh)
        (hOrigEq ▸ hBodySO) hNxt1 hEnv1)
      (.cleanup (hF0.elim (fun ⟨id, e⟩ => .inr (.inl ⟨id, env, e⟩)) (fun e => .inl ⟨env, e⟩)))
      (fun _ _ h => by rcases hF0 with ⟨_, h1⟩ | h1 <;> rw [h1] at h <;> cases h)
  | none =>
    simp only [hSh] at hSO hTopT
    obtain ⟨body1, curBuf, rawDims, f0, sh', hBodySO, hEqBody1, hNxt1, hSub1, hF0, hCs', hBkGe, hNbC, hRkC, hCMC, hEvD, hDomC, hLoc1⟩ :=
      step_localAlloc_like hSO hNxt hEnv.hSc hEnv.hLoc hN0Le hEsSafe (hMapBounds ▸ hAllocSafe) hDimsSafe hAt hStep
    rw [hCs']
    have hAllocEqRaw : allocBox = rawBox := hAllocUngrown hSh
    have hRkC' : curBuf.rank = n.expr.dims.length := by
      rw [hRkC]; simp only [List.length_map, List.length_zipIdx]; exact hAllocLen
    have hFoldPos : ∀ d k, (oc.ctx.fp.dimFoldAt n.sym d).map (·.factor) = some k → 0 < k := fun d k hk => by
      obtain ⟨fi, hfi, rfl⟩ := Option.map_eq_some_iff.mp hk
      obtain ⟨_, _, hDFV⟩ := oc.ctx.hf.dimFoldValid hbM (hbS.symm ▸ hfi)
      exact hDFV.factor_pos
    have hEvD' : evalDimExprs oc.ctx.opEnv.exprFns (fun _ => false) envRaw {}
        ((rawBox.zipIdx).map fun (iv, d) =>
          { bounds := iv, stride := none, foldFactor := ((oc.ctx.fp.dimFoldAt n.sym d).map (·.factor)).map Expr.const })
        1 DimVal.unfolded = .ok (rawDims, {}) := by
      have hEqL : ((rawBox.zipIdx).map fun (iv, d) =>
          { bounds := iv, stride := none, foldFactor := ((oc.ctx.fp.dimFoldAt n.sym d).map (·.factor)).map Expr.const }) =
          allocDims := by
        dsimp only [allocDims]; rw [hAllocEqRaw]
        refine List.map_congr_left fun ⟨iv, d⟩ _ => ?_
        simp only [Option.map_map]; rfl
      rw [hEqL]; exact hEvD
    obtain ⟨_, _, _, _, eRaw, hEvRaw, _, _, hContIff⟩ :=
      evalDimExprs_alloc_props (boxSafe_true_of_foldScope hRawSafe) hRawBnd hFoldPos hEvD'
    have hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym curBuf :=
      curBufProps_of_owned hEnv.hrLt hNMem hStEq
        (fun id hBk hLt => absurd (hBkGe id hBk) (Nat.not_le_of_lt hLt)) hCMC
        (fun _ => ⟨hNbC, fun bn hbn => by rw [hfnN, Option.some.injEq] at hbn; subst bn; exact hRkC'⟩)
        (fun _ => ⟨rawBox, eRaw, hRawB, hEvRaw, fun c hc => (hContIff c).mp fun i d hd => (DimVal.contains_iff d _).mp (hDomC c hc i d hd)⟩)
    have hBackLocal : OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym curBuf :=
      outerBackingProps_of_local hBkGe hCMC
        (fun _ bn hbn => by rw [hfnN, Option.some.injEq] at hbn; subst bn; exact hRkC')
        (fun _ => ⟨hNbC, fun bn hbn => by rw [hfnN, Option.some.injEq] at hbn; subst bn; exact hRkC'⟩)
    have hTopT1 : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
          body1 = match n.uncroppedSym with
            | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
            | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi) := fun ht => by
      obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
      exact ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEqBody1 hEq1⟩
    exact stepPostInv_setRunning hTidLt
      (finish_owned_sym_bind hSa hSfi hSuf hTopT1 hTopF hBodySO hNxt1 (hEnv.mono hSub1) hLoc1 hCurP
        (fun _ => by simp [hSh]; exact hBackLocal))
      (.cleanup (hF0.elim (fun ⟨id, e⟩ => .inr (.inl ⟨id, env, e⟩)) (fun e => .inl ⟨env, e⟩)))
      (fun _ _ h => by rcases hF0 with ⟨_, h1⟩ | h1 <;> rw [h1] at h <;> cases h)


end Slinky.Builder
