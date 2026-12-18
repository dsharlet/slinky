/-
Sequential completeness of `insertEarlyFree` (`insertEarlyFree_complete`).

Imports `EarlyFreeHeap` for `EarlyFreeHeapRel`, `EfCompState`, and step transport lemmas,
and proves the main lockstep induction `insertEarlyFree_complete_all` and top-level
`insertEarlyFree_complete`.
-/

module

public import Slinky.Builder.StmtOpt.EarlyFreeHeap

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Main Completeness Induction & `insertEarlyFree_complete` -/

private abbrev EfPost (n₀ : Nat) (φ : AllocId → Option AllocId) (dead' : AllocId → Prop)
    (I' : BufPtr → Prop) (stOpt stOrig stOrig' : RuntimeState) (ev : RuntimeState → Prop) : Prop :=
  ∃ stOpt' φ', ev stOpt' ∧ EfCompState n₀ φ' dead' I' stOpt' stOrig' ∧
    (∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2) ∧
    stOpt.heap.allocs.length ≤ stOpt'.heap.allocs.length ∧
    stOrig.heap.allocs.length ≤ stOrig'.heap.allocs.length

private structure EfFreeTarget (n₀ : Nat) (dead : AllocId → Prop) (eOpt : Env)
    (stOpt : RuntimeState) (sym : Var) (names : List Var) (idF : AllocId) : Prop where
  sym_mem : sym ∈ names
  not_dead : ¬ dead idF
  ge_n0 : n₀ ≤ idF.id
  is_live : stOpt.heap.isLive idF = true
  lookup : ∃ bSym, eOpt.lookupBuf sym = some bSym ∧ bSym.backing = .alloc idF
  in_names : EnvIdsInNames idF eOpt names

section EfComplete

variable (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) (n₀ : Nat)

private abbrev EfCompPlainStmt (m : Nat) : Prop :=
  ∀ s : Stmt, sizeOf s ≤ m → ∀ {eOrig stOrig I stOrig' I'},
    EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I s stOrig' I' →
    stmtSyncWellFormed s = true → EnvAllocLt stOrig.heap.allocs.length eOrig →
    ∀ {φ dead eOpt stOpt}, EfCompState n₀ φ dead I stOpt stOrig → EnvValRel φ eOpt eOrig →
      EnvAvoidsDead dead eOpt s →
      EfPost n₀ φ dead I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt (insertEarlyFree s) (.ok stOpt'))

private abbrev EfCompPlainList (m : Nat) : Prop :=
  ∀ ss : List Stmt, sizeOf ss ≤ m → ∀ {eOrig stOrig I stOrig' I'},
    EvalStmtsSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I ss stOrig' I' →
    stmtListSyncWellFormed ss = true → EnvAllocLt stOrig.heap.allocs.length eOrig →
    ∀ {φ dead eOpt stOpt}, EfCompState n₀ φ dead I stOpt stOrig → EnvValRel φ eOpt eOrig →
      EnvAvoidsDeadList dead eOpt ss →
      EfPost n₀ φ dead I' stOpt stOrig stOrig' (fun stOpt' => EvalStmts rtEnv eOpt stOpt (insertEarlyFreeList ss) (.ok stOpt'))

private abbrev EfCompAuxStmt (m : Nat) : Prop :=
  ∀ s : Stmt, sizeOf s ≤ m → ∀ {eOrig stOrig I stOrig' I'},
    EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I s stOrig' I' →
    stmtSyncWellFormed s = true → EnvAllocLt stOrig.heap.allocs.length eOrig →
    ∀ {φ dead eOpt stOpt sym names vis idF},
      EfCompState n₀ φ dead I stOpt stOrig → EnvValRel φ eOpt eOrig → EnvAvoidsDead dead eOpt s →
      EfFreeTarget n₀ dead eOpt stOpt sym names idF →
      let res := insertFreeAux sym names vis (insertEarlyFree s)
      let dead' := if res.2 == .inserted then fun x => dead x ∨ x = idF else dead
      EfPost n₀ φ dead' I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt res.1 (.ok stOpt'))

private abbrev EfCompAuxList (m : Nat) : Prop :=
  ∀ ss : List Stmt, sizeOf ss ≤ m → ∀ {eOrig stOrig I stOrig' I'},
    EvalStmtsSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I ss stOrig' I' →
    stmtListSyncWellFormed ss = true → EnvAllocLt stOrig.heap.allocs.length eOrig →
    ∀ {φ dead eOpt stOpt sym names vis idF},
      EfCompState n₀ φ dead I stOpt stOrig → EnvValRel φ eOpt eOrig → EnvAvoidsDeadList dead eOpt ss →
      EfFreeTarget n₀ dead eOpt stOpt sym names idF →
      let res := insertFreeList sym names vis (insertEarlyFreeList ss)
      let dead' := if res.2 == .inserted then fun x => dead x ∨ x = idF else dead
      EfPost n₀ φ dead' I' stOpt stOrig stOrig' (fun stOpt' => EvalStmts rtEnv eOpt stOpt res.1 (.ok stOpt'))

private abbrev EfCompAll (m : Nat) : Prop :=
  (EfCompPlainStmt opEnv spec rtEnv n₀ m ∧ EfCompPlainList opEnv spec rtEnv n₀ m) ∧
  (EfCompAuxStmt opEnv spec rtEnv n₀ m ∧ EfCompAuxList opEnv spec rtEnv n₀ m)

end EfComplete

section EfStepHelpers

variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {n₀ : Nat}
  {eOrig eOpt : Env} {stOrig stOrig' stOpt : RuntimeState} {I I' : BufPtr → Prop}
  {φ : AllocId → Option AllocId} {dead : AllocId → Prop}

private theorem ef_makeBuffer_origAllocLt {base? : Option Expr} {baseVal? : Option RuntimeVal}
    {elemSize : Int} {rawDims : List DimVal} {bufOrig : BufferVal}
    (hPure : isPureOptExpr base? = true) (hELt : EnvAllocLt stOrig.heap.allocs.length eOrig)
    (hBase : match (generalizing := false) base? with
      | none => baseVal? = none
      | some be => ∃ bv, evalExpr (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig be = .ok (bv, stOrig) ∧ baseVal? = some bv)
    (hMk : buildMakeBufferVal baseVal? elemSize rawDims = .ok bufOrig) :
    ValAllocLt stOrig.heap.allocs.length (.buf bufOrig) := fun id hBk => by
  obtain ⟨bv, hBv, hHas⟩ := buildMakeBufferVal_alloc_ef hMk hBk
  cases base? with
  | none => rw [hBase] at hBv; cases hBv
  | some be =>
    obtain ⟨bv0, hEv0, hEq0⟩ := hBase; rw [hEq0, Option.some.injEq] at hBv; subst hBv
    have hLt := evalExpr_allocLt be hPure hELt hEv0
    cases bv0 with
    | ptr op => cases op with | none => cases hHas | some p => exact hLt id hHas
    | buf _ => exact hLt id hHas
    | int _ | task _ => simp [ValHasAllocId] at hHas

private abbrev EfAuxViewEq (sym symV : Var) (names : List Var) (vis hdrUses : Bool)
    (s body : Stmt) (mk : Stmt → Stmt) : Prop :=
  insertFreeAux sym names vis (insertEarlyFree s) =
    if names.contains symV then insertFreeTerminal sym names vis (insertEarlyFree s)
    else if hdrUses && vis then (.block [insertEarlyFree s, freeCheckStmt sym], .inserted)
    else
      let names' := if hdrUses then symV :: names else names
      let (body', stB) := insertFreeAux sym names' vis (insertEarlyFree body)
      let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
      (mk body', stOut)

section WithState

variable (hELt : EnvAllocLt stOrig.heap.allocs.length eOrig)
  (hSt : EfCompState n₀ φ dead I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
include hELt hSt hV

private theorem ef_complete_plain_let {lets : List (Var × Expr)} {body : Stmt}
    {isCl isCo : Bool} {maxS : Option Nat}
    (hEv : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I (.letStmt lets body isCl isCo maxS) stOrig' I')
    (hWf : stmtSyncWellFormed (.letStmt lets body isCl isCo maxS) = true)
    (hAv : EnvAvoidsDead dead eOpt (.letStmt lets body isCl isCo maxS))
    (ihB : EfCompPlainStmt opEnv spec rtEnv n₀ (sizeOf body)) :
    EfPost n₀ φ dead I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt (insertEarlyFree (.letStmt lets body isCl isCo maxS)) (.ok stOpt')) := by
  simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
  cases hEv with | let_stmt hLets hBody =>
    rename_i eOrig1
    have hR := evalLetExprBindings_rel (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) lets eOpt eOrig stOpt stOrig hWf.1 hV
    rw [hLets] at hR
    cases hLetsOpt : evalLetExprBindings rtEnv.exprFns (fun _ => true) eOpt stOpt lets with
    | error _ =>
      change evalLetExprBindings (rtEnvValid opEnv spec rtEnv).exprFns _ _ _ _ = _ at hLetsOpt
      rw [hLetsOpt] at hR; cases hR
    | ok pr =>
      rcases pr with ⟨eOpt1, s1⟩
      have hLetsOpt' : evalLetExprBindings (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOpt stOpt lets = .ok (eOpt1, s1) := hLetsOpt
      rw [hLetsOpt'] at hR; rcases hR with ⟨hV1, hS1Eq, _⟩; subst s1
      have hELt1 := envAllocLt_evalLets_ef lets hWf.1 hELt hLets
      have hAv1 : EnvAvoidsDead dead eOpt1 body := by
        intro v rv hv ⟨d, hd, hHas⟩
        have hNotLets : ∀ u rvu, eOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId d rvu := by
          intro u rvu hu hM hId
          have hF := hAv u rvu hu ⟨d, hd, hId⟩; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF
          have hAny : ∀ ls, exprMentionsVarLets u ls = true → ls.any (fun (w, e) => w == u || exprMentionsVar u e) = true := by
            intro ls; induction ls with
            | nil => simp [exprMentionsVarLets]
            | cons p rs ihl =>
              intro hm; simp only [exprMentionsVarLets, Bool.or_eq_true] at hm
              simp only [List.any_cons, Bool.or_eq_true]; exact hm.elim (Or.inl ∘ Or.inr) (Or.inr ∘ ihl)
          simp [hAny lets hM] at hF
        rcases evalLetExprBindings_noAllocId rtEnv.exprFns (fun _ => true) d lets eOpt stOpt eOpt1 stOpt hWf.1 hNotLets hLetsOpt v rv hv with hN | ⟨_, hOld⟩
        · exact absurd hHas hN
        · have hF := hAv v rv hOld ⟨d, hd, hHas⟩; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2
      obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hL1, hL2⟩ := ihB body le_rfl hBody hWf.2 hELt1 hSt hV1 hAv1
      exact ⟨stOpt', φ', .let_stmt hLetsOpt hEvalB, hSt', hSub, hL1, hL2⟩

private theorem ef_complete_plain_loop {sym : Var} {mw : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {body : Stmt}
    (hEv : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I (.loop sym mw bounds stepE? body) stOrig' I')
    (hWf : stmtSyncWellFormed (.loop sym mw bounds stepE? body) = true)
    (hAv : EnvAvoidsDead dead eOpt (.loop sym mw bounds stepE? body))
    (ihB : EfCompPlainStmt opEnv spec rtEnv n₀ (sizeOf body)) :
    EfPost n₀ φ dead I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt (insertEarlyFree (.loop sym mw bounds stepE? body)) (.ok stOpt')) := by
  simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
  cases hEv with | loop hMw hBnd hStp hIt hL =>
    rename_i _ _ _ iters
    have hAvB : ∀ i : Int, EnvAvoidsDead dead (eOpt.set sym (.int i)) body := fun i =>
      envAvoidsDead_set (fun v r hv hd => by
        have hF := hAv v r hv hd; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2)
        (fun _ _ h => by simp [ValHasAllocId] at h)
    have hLoop : ∀ (its : List Int) {sO sO' : RuntimeState} {IA IA' : BufPtr → Prop},
        EvalLoopItersSemInit (rtEnvValid opEnv spec rtEnv) eOrig sO IA sym body its sO' IA' →
        EnvAllocLt sO.heap.allocs.length eOrig →
        ∀ {φA sOp}, EfCompState n₀ φA dead IA sOp sO → EnvValRel φA eOpt eOrig →
          EfPost n₀ φA dead IA' sOp sO sO' (fun sOp' => EvalLoopIters rtEnv eOpt sOp sym (insertEarlyFree body) its (.ok sOp')) := by
      intro its; induction its with
      | nil => intro sO sO' IA IA' hLI _ φA sOp hSA _; cases hLI; exact ⟨sOp, φA, .nil _ _ _ _, hSA, fun _ _ h => h, le_rfl, le_rfl⟩
      | cons i rest ihI =>
        intro sO sO' IA IA' hLI hEL φA sOp hSA hVA
        cases hLI with | cons h1 h2 =>
          obtain ⟨sOp1, φ1, hE1, hS1, hSub1, hL1a, hL2a⟩ :=
            ihB body le_rfl h1 hWf.2 (envAllocLt_set_val_ef hEL trivial) hSA (envValRel_set_int_ef i hVA) (hAvB i)
          obtain ⟨sOp2, φ2, hE2, hS2, hSub2, hL1b, hL2b⟩ :=
            ihI h2 (envAllocLt_mono hL2a hEL) hS1 (envValRel_of_phiExt_ef hSub1 hVA)
          exact ⟨sOp2, φ2, .cons_ok hE1 hE2, hS2, fun i1 i2 hi => hSub2 i1 i2 (hSub1 i1 i2 hi), le_trans hL1a hL1b, le_trans hL2a hL2b⟩
    obtain ⟨stOpt', φ', hEvalL, hSt', hSub, hL1, hL2⟩ := hLoop iters hL hELt hSt hV
    exact ⟨stOpt', φ', .loop (evalIntExpr_rel_rev_ef (stOpt := stOpt) hWf.1.1.1 hV hMw)
      (evalIntervalExpr_rel_rev_ef (stOpt := stOpt) hWf.1.1.2 hV hBnd)
      (evalOptIntExpr_rel_rev_ef (stOpt := stOpt) hWf.1.2 hV hStp) hIt hEvalL, hSt', hSub, hL1, hL2⟩

private theorem ef_complete_plain_allocate {sym : Var} {storage : MemoryType}
    {es : Expr} {dims : List DimExpr} {body : Stmt}
    (hEv : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I (.allocate sym storage es dims body) stOrig' I')
    (hWf : stmtSyncWellFormed (.allocate sym storage es dims body) = true)
    (hAv : EnvAvoidsDead dead eOpt (.allocate sym storage es dims body))
    (ihPlain : EfCompPlainStmt opEnv spec rtEnv n₀ (sizeOf body))
    (ihAux : EfCompAuxStmt opEnv spec rtEnv n₀ (sizeOf body)) :
    EfPost n₀ φ dead I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt (insertEarlyFree (.allocate sym storage es dims body)) (.ok stOpt')) := by
  simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
  cases hEv with | allocate_ok hEs hDs hGe hAl hAlc hBody =>
    rename_i stOrigB elemSize rawDims idOrig bufOrig hAllocOrig
    have hEsOpt := evalIntExpr_rel_rev_ef (stOpt := stOpt) hWf.1.1 hV hEs
    have hDsOpt := evalDimExprs_rel_rev_ef (stOpt := stOpt) hWf.1.2 hV hDs
    let rOpt := stOpt.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage
    have hOptAlc : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (rOpt.1, rOpt.2.1, rOpt.2.2) := rfl
    obtain ⟨hH1, hExt, hBufR, hNdNew, hGeNew, hLvNew, hL1a, hL2a⟩ := efHeapRel_alloc_sync hSt.heap_rel (dropTrailingBroadcasts rawDims) elemSize storage
    rw [hAlc] at hH1 hExt hBufR hL2a
    have hId2 : idOrig = ⟨stOrig.heap.allocs.length⟩ := by unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; exact hAlc.1.symm
    have hSt1 : EfCompState n₀ (fun id => if id == rOpt.1 then some idOrig else φ id) dead I
        { stOpt with heap := rOpt.2.2 } { stOrig with heap := hAllocOrig } :=
      ⟨hH1, hId2 ▸ alloc_extend_semsRelInit_ef hSt.sems_rel hSt.init_lt, initSemsLt_mono hL2a hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩
    have hBufOrigLt : ValAllocLt hAllocOrig.allocs.length (.buf bufOrig) := fun id hbk => by
      unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc
      rw [← hAlc.2.1] at hbk; simp only [BufBacking.alloc.injEq] at hbk; subst hbk; rw [← hAlc.2.2]; simp
    have hELt1 := envAllocLt_set_val_ef (v := sym) (envAllocLt_mono hL2a hELt) hBufOrigLt
    have hV1 := envValRel_set_buf_ef (sym := sym) (envValRel_of_phiExt_ef hExt hV) hBufR
    have hAv1 : EnvAvoidsDead dead (eOpt.set sym (.buf rOpt.2.1)) body :=
      envAvoidsDead_set (fun v r hv hd => by
        have hF := hAv v r hv hd; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2)
        (fun d hd hHas => by simp only [ValHasAllocId, rOpt, Heap.alloc, BufBacking.alloc.injEq] at hHas; subst hHas; exact hNdNew hd)
    have hFreeLen : ∀ (h : Heap) (id : AllocId), (h.freeIfAlive id).allocs.length = h.allocs.length := fun h id => by
      unfold Heap.freeIfAlive; cases h.allocs[id.id]? with | none => rfl | some a => dsimp only; split <;> simp
    have hFinish : ∀ {bodyOpt : Stmt} {deadB : AllocId → Prop} {stOptB : RuntimeState} {φ' : AllocId → Option AllocId},
        EvalStmt rtEnv (eOpt.set sym (.buf rOpt.2.1)) { stOpt with heap := rOpt.2.2 } bodyOpt (.ok stOptB) →
        EfCompState n₀ φ' deadB I' stOptB stOrigB →
        (∀ i1 i2, (if i1 == rOpt.1 then some idOrig else φ i1) = some i2 → φ' i1 = some i2) →
        rOpt.2.2.allocs.length ≤ stOptB.heap.allocs.length → hAllocOrig.allocs.length ≤ stOrigB.heap.allocs.length →
        (∀ x, (deadB x ∧ x ≠ rOpt.1) ↔ dead x) →
        EfPost n₀ φ dead I' stOpt stOrig { stOrigB with heap := stOrigB.heap.freeIfAlive idOrig }
          (fun stOpt' => EvalStmt rtEnv eOpt stOpt (.allocate sym storage es dims bodyOpt) (.ok stOpt')) := by
      intro bodyOpt deadB stOptB φ' hEvalB hStB hSub1 hL1b hL2b hDeadIff
      have hHFree0 := efHeapRel_freeIfAlive_sync hStB.heap_rel (hSub1 rOpt.1 idOrig (by simp)) hGeNew
      rw [show (fun x => deadB x ∧ x ≠ rOpt.1) = dead from funext fun x => propext (hDeadIff x)] at hHFree0
      refine ⟨{ stOptB with heap := stOptB.heap.freeIfAlive rOpt.1 }, φ',
        EvalStmt.allocate_ok (rtEnv := rtEnv) hEsOpt hDsOpt hGe hAl hOptAlc hEvalB,
        ⟨hHFree0, hStB.sems_rel, by rw [hFreeLen]; exact hStB.init_lt, hStB.trace_eq, hStB.token_eq⟩,
        fun i1 i2 hi => hSub1 i1 i2 (hExt i1 i2 hi),
        by dsimp only; rw [hFreeLen]; exact le_trans hL1a hL1b,
        by dsimp only; rw [hFreeLen]; exact le_trans hL2a hL2b⟩
    cases storage with
    | heap =>
      have hInNames : EnvIdsInNames rOpt.1 (eOpt.set sym (.buf rOpt.2.1)) [sym] := by
        intro v rv hv hHas; by_cases hEq : v = sym
        · subst hEq; exact List.mem_cons_self
        · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
          have hLtOld := envAllocLt_opt_of_valRel hSt.heap_rel hV v rv hv
          have hLt : rOpt.1.id < stOpt.heap.allocs.length := by
            cases rv with
            | int _ | task _ => cases hHas
            | buf b => exact hLtOld rOpt.1 hHas
            | ptr op => cases op with | none => cases hHas | some p => exact hLtOld rOpt.1 hHas
          exact absurd hLt (Nat.lt_irrefl _)
      have hLkSym : (eOpt.set sym (.buf rOpt.2.1)).lookupBuf sym = some rOpt.2.1 := by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?]
      obtain ⟨stOptB, φ', hEvalB, hStB, hSub1, hL1b, hL2b⟩ :=
        ihAux body le_rfl hBody hWf.2 hELt1 hSt1 hV1 hAv1 (vis := false)
          ⟨List.mem_cons_self, hNdNew, hGeNew, hLvNew, ⟨rOpt.2.1, hLkSym, rfl⟩, hInNames⟩
      exact hFinish hEvalB hStB hSub1 hL1b hL2b fun x => by
        split
        · exact ⟨fun ⟨hx, hne⟩ => hx.resolve_right hne, fun hx => ⟨Or.inl hx, fun heq => hNdNew (heq ▸ hx)⟩⟩
        · exact ⟨fun ⟨hx, _⟩ => hx, fun hx => ⟨hx, fun heq => hNdNew (heq ▸ hx)⟩⟩
    | automatic | stack =>
      obtain ⟨stOptB, φ', hEvalB, hStB, hSub1, hL1b, hL2b⟩ := ihPlain body le_rfl hBody hWf.2 hELt1 hSt1 hV1 hAv1
      exact hFinish hEvalB hStB hSub1 hL1b hL2b fun x =>
        ⟨fun h => h.1, fun hx => ⟨hx, fun heq => hNdNew (heq ▸ hx)⟩⟩

private theorem ef_complete_plain_srcView {sym src : Var} {s body : Stmt} {mk : Stmt → Stmt}
    {f : BufferVal → BufferVal} {srcBuf : BufferVal}
    (hLk : eOrig.lookupBuf src = some srcBuf)
    (hBody : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) (eOrig.set sym (.buf (f srcBuf))) stOrig I body stOrig' I')
    (hWfB : stmtSyncWellFormed body = true) (hAv : EnvAvoidsDead dead eOpt s)
    (hAvBody : ∀ v, stmtMentionsVar v s = false → stmtMentionsVar v body = false)
    (hMentSrc : stmtMentionsVar src s = true)
    (hBkPres : ∀ b id, (f b).backing = .alloc id → b.backing = .alloc id)
    (hBufRel : ∀ b1 b2, BufRel φ b1 b2 → BufRel φ (f b1) (f b2))
    (ihB : EfCompPlainStmt opEnv spec rtEnv n₀ (sizeOf body))
    (hWrap : ∀ srcOpt stOpt', eOpt.lookupBuf src = some srcOpt → BufRel φ srcOpt srcBuf →
      EvalStmt rtEnv (eOpt.set sym (.buf (f srcOpt))) stOpt (insertEarlyFree body) (.ok stOpt') →
      EvalStmt rtEnv eOpt stOpt (mk (insertEarlyFree body)) (.ok stOpt')) :
    EfPost n₀ φ dead I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt (mk (insertEarlyFree body)) (.ok stOpt')) := by
  obtain ⟨srcOpt, hLkOpt, hBr⟩ := lookupBuf_rel_rev_ef hV hLk
  have hAv1 : EnvAvoidsDead dead (eOpt.set sym (.buf (f srcOpt))) body :=
    envAvoidsDead_set (fun v r hv hd => hAvBody v (hAv v r hv hd)) fun d hd hHas => by
      have hF := hAv src (.buf srcOpt) (env_eq_some_buf_of_lookupBuf hLkOpt) ⟨d, hd, hBkPres srcOpt d hHas⟩
      rw [hMentSrc] at hF; cases hF
  obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hL1, hL2⟩ :=
    ihB body le_rfl hBody hWfB (envAllocLt_set_val_ef hELt fun id hbk => envAllocLt_lookupBuf_ef hELt hLk id (hBkPres srcBuf id hbk))
      hSt (envValRel_set_buf_ef hV (hBufRel srcOpt srcBuf hBr)) hAv1
  exact ⟨stOpt', φ', hWrap srcOpt stOpt' hLkOpt hBr hEvalB, hSt', hSub, hL1, hL2⟩

section WithAux

variable (hRef : rtEnv.Refines opEnv spec) {m : Nat} {s : Stmt} (hle : sizeOf s ≤ m)
  {sym : Var} {names : List Var} {vis : Bool} {idF : AllocId}
  (hEv : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I s stOrig' I')
  (hWf : stmtSyncWellFormed s = true) (hAv : EnvAvoidsDead dead eOpt s)
include hRef hle hEv hWf hAv

private theorem ef_complete_terminal (hA1 : EfCompPlainStmt opEnv spec rtEnv n₀ m)
    (hTgt : EfFreeTarget n₀ dead eOpt stOpt sym names idF) :
    let res := insertFreeTerminal sym names vis (insertEarlyFree s)
    let dead' := if res.2 == .inserted then fun x => dead x ∨ x = idF else dead
    EfPost n₀ φ dead' I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt res.1 (.ok stOpt')) := by
  obtain ⟨stOpt1, φ', hEval1, hSt1, hSub, hL1, hL2⟩ := hA1 s hle hEv hWf hELt hSt hV hAv
  dsimp only [insertFreeTerminal]
  split
  · split
    · simp only [beq_self_eq_true, ↓reduceIte]
      obtain ⟨_, hLk, hBk⟩ := hTgt.lookup
      obtain ⟨stOpt2, hEval2, hSt2, hL1b⟩ :=
        ef_append_free hRef hEval1 hSt hSt1 hSub hEv hWf hV hTgt.not_dead hTgt.ge_n0 hTgt.is_live hLk hBk
      exact ⟨stOpt2, φ', hEval2, hSt2, hSub, le_trans hL1 hL1b, hL2⟩
    · exact ⟨stOpt1, φ', hEval1, hSt1, hSub, hL1, hL2⟩
  · exact ⟨stOpt1, φ', hEval1, hSt1, hSub, hL1, hL2⟩

private theorem ef_complete_aux_view_case (hA1 : EfCompPlainStmt opEnv spec rtEnv n₀ m)
    (hTgt : EfFreeTarget n₀ dead eOpt stOpt sym names idF)
    (symV : Var) (hdrUses : Bool) (body : Stmt) (mk : Stmt → Stmt)
    (ihB : EfCompAuxStmt opEnv spec rtEnv n₀ (sizeOf body))
    (hEqAux : EfAuxViewEq sym symV names vis hdrUses s body mk)
    (hStepBody : names.contains symV = false →
      let names' := if hdrUses then symV :: names else names
      ∃ eOrigB eOptB : Env,
        EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrigB stOrig I body stOrig' I' ∧
        stmtSyncWellFormed body = true ∧ EnvAllocLt stOrig.heap.allocs.length eOrigB ∧
        EnvValRel φ eOptB eOrigB ∧ EnvAvoidsDead dead eOptB body ∧
        EfFreeTarget n₀ dead eOptB stOpt sym names' idF ∧
        (∀ body' stOpt', EvalStmt rtEnv eOptB stOpt body' (.ok stOpt') → EvalStmt rtEnv eOpt stOpt (mk body') (.ok stOpt'))) :
    let res := insertFreeAux sym names vis (insertEarlyFree s)
    let dead' := if res.2 == .inserted then fun x => dead x ∨ x = idF else dead
    EfPost n₀ φ dead' I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt res.1 (.ok stOpt')) := by
  dsimp only; rw [hEqAux]
  cases hSh : names.contains symV with
  | true => simp only [↓reduceIte]; exact ef_complete_terminal hELt hSt hV hRef hle hEv hWf hAv hA1 hTgt
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases hHV : (hdrUses && vis) with
    | true =>
      simp only [↓reduceIte, beq_self_eq_true]
      obtain ⟨stOpt1, φ', hEval1, hSt1, hSub, hL1, hL2⟩ := hA1 s hle hEv hWf hELt hSt hV hAv
      obtain ⟨_, hLk, hBk⟩ := hTgt.lookup
      obtain ⟨stOpt2, hEval2, hSt2, hL1b⟩ :=
        ef_append_free hRef hEval1 hSt hSt1 hSub hEv hWf hV hTgt.not_dead hTgt.ge_n0 hTgt.is_live hLk hBk
      exact ⟨stOpt2, φ', hEval2, hSt2, hSub, le_trans hL1 hL1b, hL2⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      obtain ⟨eOrigB, eOptB, hBody, hWfB, hELtB, hVB, hAvB, hTgt', hWrap⟩ := hStepBody hSh
      obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hL1, hL2⟩ := ihB body le_rfl hBody hWfB hELtB hSt hVB hAvB hTgt'
      have hStEq : ((if hdrUses && (insertFreeAux sym (if hdrUses then symV :: names else names) vis (insertEarlyFree body)).2 == .notFound
          then FreeInsertStatus.foundNotInserted else (insertFreeAux sym (if hdrUses then symV :: names else names) vis (insertEarlyFree body)).2) == .inserted) =
          ((insertFreeAux sym (if hdrUses then symV :: names else names) vis (insertEarlyFree body)).2 == .inserted) := by
        cases hdrUses <;> cases (insertFreeAux sym _ vis (insertEarlyFree body)).2 <;> rfl
      simp only [hStEq]
      exact ⟨stOpt', φ', hWrap _ _ hEvalB, hSt', hSub, hL1, hL2⟩

private theorem ef_complete_aux_srcView (hA1 : EfCompPlainStmt opEnv spec rtEnv n₀ m)
    (hTgt : EfFreeTarget n₀ dead eOpt stOpt sym names idF)
    {symV src : Var} {hdrUses : Bool} {body : Stmt} {mk : Stmt → Stmt} {f : BufferVal → BufferVal} {srcBuf : BufferVal}
    (ihB : EfCompAuxStmt opEnv spec rtEnv n₀ (sizeOf body))
    (hEqAux : EfAuxViewEq sym symV names vis hdrUses s body mk)
    (hLkS : eOrig.lookupBuf src = some srcBuf)
    (hBody : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) (eOrig.set symV (.buf (f srcBuf))) stOrig I body stOrig' I')
    (hWfB : stmtSyncWellFormed body = true)
    (hAvBody : ∀ v, stmtMentionsVar v s = false → stmtMentionsVar v body = false)
    (hMentSrc : stmtMentionsVar src s = true)
    (hHdrSrc : hdrUses = false → names.contains src = false)
    (hBkPres : ∀ b id, (f b).backing = .alloc id → b.backing = .alloc id)
    (hBufRel : ∀ b1 b2, BufRel φ b1 b2 → BufRel φ (f b1) (f b2))
    (hWrap : ∀ srcOpt body' stOpt', eOpt.lookupBuf src = some srcOpt → BufRel φ srcOpt srcBuf →
      EvalStmt rtEnv (eOpt.set symV (.buf (f srcOpt))) stOpt body' (.ok stOpt') →
      EvalStmt rtEnv eOpt stOpt (mk body') (.ok stOpt')) :
    let res := insertFreeAux sym names vis (insertEarlyFree s)
    let dead' := if res.2 == .inserted then fun x => dead x ∨ x = idF else dead
    EfPost n₀ φ dead' I' stOpt stOrig stOrig' (fun stOpt' => EvalStmt rtEnv eOpt stOpt res.1 (.ok stOpt')) := by
  refine ef_complete_aux_view_case hELt hSt hV hRef hle hEv hWf hAv hA1 hTgt symV hdrUses body mk ihB hEqAux fun hSh => ?_
  have hSymNe : sym ≠ symV := fun hEq => by subst hEq; simp [List.contains_eq_mem, hTgt.sym_mem] at hSh
  obtain ⟨srcOpt, hLkOpt, hBr⟩ := lookupBuf_rel_rev_ef hV hLkS
  obtain ⟨bSym, hLk, hBk⟩ := hTgt.lookup
  refine ⟨_, _, hBody, hWfB,
    envAllocLt_set_val_ef hELt fun id hbk => envAllocLt_lookupBuf_ef hELt hLkS id (hBkPres srcBuf id hbk),
    envValRel_set_buf_ef hV (hBufRel srcOpt srcBuf hBr),
    envAvoidsDead_set (fun v r hv hd => hAvBody v (hAv v r hv hd)) (fun d hd hHas => by
      have hF := hAv src (.buf srcOpt) (env_eq_some_buf_of_lookupBuf hLkOpt) ⟨d, hd, hBkPres srcOpt d hHas⟩
      rw [hMentSrc] at hF; cases hF),
    ⟨by split; exact List.mem_cons_of_mem _ hTgt.sym_mem; exact hTgt.sym_mem,
      hTgt.not_dead, hTgt.ge_n0, hTgt.is_live,
      ⟨bSym, by simpa [Env.lookupBuf, Env.set, hSymNe] using hLk, hBk⟩, ?_⟩,
    fun body' stOpt' hE => hWrap srcOpt body' stOpt' hLkOpt hBr hE⟩
  split
  · exact envIdsInNames_set_cons hTgt.in_names symV _
  · rename_i hNot
    have hSrcF := hHdrSrc (Bool.eq_false_iff.mpr hNot)
    exact envIdsInNames_set_noId hTgt.in_names fun hHas => by
      have hM := hTgt.in_names src (.buf srcOpt) (env_eq_some_buf_of_lookupBuf hLkOpt) (hBkPres srcOpt idF hHas)
      simp [List.contains_eq_mem, hM] at hSrcF

end WithAux

end WithState

private theorem ef_complete_plain_stmt (hRef : rtEnv.Refines opEnv spec) {m : Nat}
    (ih : ∀ k < m, EfCompAll opEnv spec rtEnv n₀ k) :
    EfCompPlainStmt opEnv spec rtEnv n₀ m := by
  intro s hle eOrig stOrig I stOrig' I' hEv hWf hELt φ dead eOpt stOpt hSt hV hAv
  cases s with
  | nop => cases hEv; exact ⟨stOpt, φ, .nop _ _, hSt, fun _ _ h => h, le_rfl, le_rfl⟩
  | callStmt opId ins outs sc attrs =>
    simp only [stmtSyncWellFormed] at hWf
    cases hEv with | call_ok hIn hOut hSc hOp hCb =>
      obtain ⟨inOpt, hInOpt, hInL, hInR, hInM⟩ := lookupBuffers_rel_rev_ef hV hIn
      obtain ⟨outOpt, hOutOpt, hOutL, hOutR, hOutM⟩ := lookupBuffers_rel_rev_ef hV hOut
      have hScOpt := evalIntExprList_rel_rev_ef (stOpt := stOpt) hWf hV hSc
      have hNd : ∀ {vs : List Var} {bs : List BufferVal}, (∀ b ∈ bs, ∃ v ∈ vs, eOpt.lookupBuf v = some b) →
          (∀ v ∈ vs, stmtMentionsVar v (.callStmt opId ins outs sc attrs) = true) →
          ∀ b ∈ bs, ∀ id1, b.backing = .alloc id1 → ¬ dead id1 := fun hM hVMem b hb id1 hBk hd => by
        obtain ⟨v, hv, hLk⟩ := hM b hb
        have hF := hAv v (.buf b) (env_eq_some_buf_of_lookupBuf hLk) ⟨id1, hd, hBk⟩
        rw [hVMem v hv] at hF; cases hF
      have hInNd := hNd hInM fun v hv => by simp [stmtMentionsVar, hv]
      have hOutNd := hNd hOutM fun v hv => by simp [stmtMentionsVar, hv]
      obtain ⟨cb, hOpt', hOpRt, hCbOpt, hH', hL1, hL2⟩ :=
        ef_call_complete hRef hSt.heap_rel hOp hCb hInL hInR hInNd hOutL hOutR hOutNd
      exact ⟨{ stOpt with heap := hOpt' }, φ, .call_ok hInOpt hOutOpt hScOpt hOpRt hCbOpt,
        ⟨hH', hSt.sems_rel, initSemsLt_mono hL2 hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩, fun _ _ h => h, hL1, hL2⟩
  | copyStmt copyOp src srcX dst dstX pad? =>
    simp only [stmtSyncWellFormed] at hWf
    cases hEv with | copy_ok hSrc hDst hPad hCopy =>
      rename_i srcOrig dstOrig padOrig?
      obtain ⟨srcOpt, hSrcOpt, hSrcR⟩ := lookupBuf_rel_rev_ef hV hSrc
      obtain ⟨dstOpt, hDstOpt, hDstR⟩ := lookupBuf_rel_rev_ef hV hDst
      have hSrcNd : ∀ id1, srcOpt.backing = .alloc id1 → ¬ dead id1 := fun id1 hBk hd => by
        have hF := hAv src (.buf srcOpt) (env_eq_some_buf_of_lookupBuf hSrcOpt) ⟨id1, hd, hBk⟩; simp [stmtMentionsVar] at hF
      have hDstNd : ∀ id1, dstOpt.backing = .alloc id1 → ¬ dead id1 := fun id1 hBk hd => by
        have hF := hAv dst (.buf dstOpt) (env_eq_some_buf_of_lookupBuf hDstOpt) ⟨id1, hd, hBk⟩; simp [stmtMentionsVar] at hF
      obtain ⟨padOpt?, hPadOpt, hPadR⟩ : ∃ padOpt? : Option BufferVal,
          (match (generalizing := false) pad? with | none => padOpt? = none | some pv => ∃ pb, eOpt.lookupBuf pv = some pb ∧ padOpt? = some pb) ∧
          (match (generalizing := false) padOpt?, padOrig? with | none, none => True | some p1, some p2 => BufRel φ p1 p2 ∧ ∀ id1, p1.backing = .alloc id1 → ¬ dead id1 | _, _ => False) := by
        cases pad? with
        | none => subst hPad; exact ⟨none, rfl, trivial⟩
        | some pv =>
          obtain ⟨pb2, hPb2, rfl⟩ := hPad; obtain ⟨pb1, hPb1, hPbR⟩ := lookupBuf_rel_rev_ef hV hPb2
          refine ⟨some pb1, ⟨pb1, hPb1, rfl⟩, hPbR, fun id1 hBk hd => ?_⟩
          have hF := hAv pv (.buf pb1) (env_eq_some_buf_of_lookupBuf hPb1) ⟨id1, hd, hBk⟩; simp [stmtMentionsVar] at hF
      obtain ⟨stOpt', hCopyOpt, hSt', hL1, hL2⟩ := ef_copy_complete hWf hSt hV hSrcR hSrcNd hDstR hDstNd hPadR hCopy
      exact ⟨stOpt', φ, .copy_ok hSrcOpt hDstOpt hPadOpt hCopyOpt, hSt', fun _ _ h => h, hL1, hL2⟩
  | letStmt lets body isCl isCo maxS =>
    exact ef_complete_plain_let hELt hSt hV hEv hWf hAv (ih _ (by simp at hle; omega)).1.1
  | block ss =>
    cases hEv with | block hSs =>
      obtain ⟨stOpt', φ', hEvalSs, hSt', hSub, hL1, hL2⟩ := (ih _ (by simp at hle; omega)).1.2 ss le_rfl hSs hWf hELt hSt hV hAv
      exact ⟨stOpt', φ', .block hEvalSs, hSt', hSub, hL1, hL2⟩
  | loop sym mw bounds stepE? body =>
    exact ef_complete_plain_loop hELt hSt hV hEv hWf hAv (ih _ (by simp at hle; omega)).1.1
  | allocate sym storage es dims body =>
    exact ef_complete_plain_allocate hELt hSt hV hEv hWf hAv (ih _ (by simp at hle; omega)).1.1 (ih _ (by simp at hle; omega)).2.1
  | makeBuffer sym base? es? dims body =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | makeBuffer_ok hEs hBase hDs hMk hVal hBody =>
      obtain ⟨baseValOpt?, bufOpt, hEsOpt, hBaseOpt, hDsOpt, hMkOpt, hValOpt, hBR, hNoD, _⟩ :=
        ef_step_makeBuffer_header (stOpt := stOpt) ⟨hWf.1.1.1, hWf.1.1.2, hWf.1.2⟩ hV hAv hEs hBase hDs hMk hVal
      have hAvB : EnvAvoidsDead dead (eOpt.set sym (.buf bufOpt)) body :=
        envAvoidsDead_set (fun v r hv hd => by have hF := hAv v r hv hd; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2) hNoD
      obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hL1, hL2⟩ :=
        (ih _ (by simp at hle; omega)).1.1 body le_rfl hBody hWf.2
          (envAllocLt_set_val_ef hELt (ef_makeBuffer_origAllocLt hWf.1.1.1 hELt hBase hMk)) hSt (envValRel_set_buf_ef hV hBR) hAvB
      exact ⟨stOpt', φ', .makeBuffer_ok hEsOpt hBaseOpt hDsOpt hMkOpt hValOpt hEvalB, hSt', hSub, hL1, hL2⟩
  | cloneBuffer sym src body =>
    cases hEv with | cloneBuffer hLk hBody =>
      exact ef_complete_plain_srcView hELt hSt hV (mk := .cloneBuffer sym src) (f := BufferVal.clone) hLk hBody hWf hAv
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun _ _ h => h) (fun _ _ h => bufRel_clone h) (ih _ (by simp at hle; omega)).1.1 (fun _ _ hLkO _ hE => .cloneBuffer hLkO hE)
  | cropBuffer sym src bounds body =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | cropBuffer hLk hEvB hBody =>
      exact ef_complete_plain_srcView hELt hSt hV (mk := .cropBuffer sym src bounds) (f := fun b => b.cropBuffer _) hLk hBody hWf.2 hAv
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun _ _ h => cropBuffer_backing_alloc_ef h) (fun _ _ h => bufRel_cropBuffer h _) (ih _ (by simp at hle; omega)).1.1
        (fun _ _ hLkO _ hE => .cropBuffer hLkO (evalOptIntervalList_rel_rev_ef (stOpt := stOpt) hWf.1 hV hEvB) hE)
  | cropDim sym src d bounds body =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | cropDim hLk hEvB hBody =>
      rename_i srcBuf iv
      exact ef_complete_plain_srcView hELt hSt hV (mk := .cropDim sym src d bounds) (f := fun b => b.cropDim d iv.min iv.max) hLk hBody hWf.2 hAv
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun _ _ h => cropDim_backing_alloc_ef h) (fun _ _ h => bufRel_cropDim h d iv.min iv.max) (ih _ (by simp at hle; omega)).1.1
        (fun srcOpt _ hLkO hBr hE =>
          have hDimEq : (srcOpt.dim d).bounds = (srcBuf.dim d).bounds := by simp [BufferVal.dim, hBr.2.1]
          .cropDim hLkO (hDimEq ▸ evalIntervalExprWithDefault_rel_rev_ef (stOpt := stOpt) hWf.1 hV hEvB) hE)
  | sliceBuffer sym src atCoords body =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | sliceBuffer hLk hEvA hBody =>
      exact ef_complete_plain_srcView hELt hSt hV (mk := .sliceBuffer sym src atCoords) (f := fun b => b.sliceBuffer _) hLk hBody hWf.2 hAv
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun _ _ h => sliceBuffer_backing_alloc_ef h) (fun _ _ h => bufRel_sliceBuffer h _) (ih _ (by simp at hle; omega)).1.1
        (fun _ _ hLkO _ hE => .sliceBuffer hLkO (evalOptIntExprList_rel_rev_ef (stOpt := stOpt) hWf.1 hV hEvA) hE)
  | sliceDim sym src d atCoord body =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | sliceDim hLk hEvA hBody =>
      exact ef_complete_plain_srcView hELt hSt hV (mk := .sliceDim sym src d atCoord) (f := fun b => b.sliceDim d _) hLk hBody hWf.2 hAv
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun _ _ h => sliceDim_backing_alloc_ef h) (fun _ _ h => bufRel_sliceDim h d _) (ih _ (by simp at hle; omega)).1.1
        (fun _ _ hLkO _ hE => .sliceDim hLkO (evalIntExpr_rel_rev_ef (stOpt := stOpt) hWf.1 hV hEvA) hE)
  | transpose sym src dims body =>
    cases hEv with | transpose hLk hBody =>
      exact ef_complete_plain_srcView hELt hSt hV (mk := .transpose sym src dims) (f := fun b => b.transpose dims) hLk hBody hWf hAv
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun _ _ h => h) (fun _ _ h => bufRel_transpose h dims) (ih _ (by simp at hle; omega)).1.1 (fun _ _ hLkO _ hE => .transpose hLkO hE)
  | async _ _ _ => cases hEv
  | check _ =>
    cases hEv with | check_ok hStep =>
      obtain ⟨vOpt, stOpt', hEvOpt, hTrOpt, hSt', hH1, hH2⟩ := ef_semInitStep_rel hSt hV hELt hStep
      exact ⟨stOpt', φ, .check_pass hEvOpt hTrOpt, hSt', fun _ _ h => h, by rw [hH1], by rw [hH2]⟩

private theorem ef_complete_plain_list {m : Nat} (ih : ∀ k < m, EfCompAll opEnv spec rtEnv n₀ k) :
    EfCompPlainList opEnv spec rtEnv n₀ m := by
  intro ss hle eOrig stOrig I stOrig' I' hEv hWf hELt φ dead eOpt stOpt hSt hV hAv
  cases ss with
  | nil => cases hEv; exact ⟨stOpt, φ, .nil _ _, hSt, fun _ _ h => h, le_rfl, le_rfl⟩
  | cons s rest =>
    simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | cons h1 h2 =>
      have hAv1 : EnvAvoidsDead dead eOpt s := fun v r hv hd => by
        have hF := hAv v r hv hd; simp only [stmtListMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.1
      have hAv2 : EnvAvoidsDeadList dead eOpt rest := fun v r hv hd => by
        have hF := hAv v r hv hd; simp only [stmtListMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2
      obtain ⟨stOpt1, φ1, hE1, hSt1, hSub1, hL1a, hL2a⟩ := (ih _ (by simp at hle; omega)).1.1 s le_rfl h1 hWf.1 hELt hSt hV hAv1
      obtain ⟨stOpt2, φ2, hE2, hSt2, hSub2, hL1b, hL2b⟩ :=
        (ih _ (by simp at hle; omega)).1.2 rest le_rfl h2 hWf.2 (envAllocLt_mono hL2a hELt) hSt1 (envValRel_of_phiExt_ef hSub1 hV) hAv2
      exact ⟨stOpt2, φ2, .cons_ok hE1 hE2, hSt2, fun i1 i2 hi => hSub2 i1 i2 (hSub1 i1 i2 hi), le_trans hL1a hL1b, le_trans hL2a hL2b⟩

private theorem ef_complete_aux_stmt (hRef : rtEnv.Refines opEnv spec) {m : Nat}
    (hA1 : EfCompPlainStmt opEnv spec rtEnv n₀ m) (ih : ∀ k < m, EfCompAll opEnv spec rtEnv n₀ k) :
    EfCompAuxStmt opEnv spec rtEnv n₀ m := by
  intro s hle eOrig stOrig I stOrig' I' hEv hWf hELt φ dead eOpt stOpt sym names vis idF hSt hV hAv hTgt
  cases s with
  | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
  | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
    exact ef_complete_terminal hELt hSt hV hRef hle hEv hWf hAv hA1 hTgt
  | block ss =>
    cases hEv with | block hSs =>
      obtain ⟨stOpt', φ', hEvalSs, hSt', hSub, hL1, hL2⟩ := (ih _ (by simp at hle; omega)).2.2 ss le_rfl hSs hWf hELt hSt hV hAv hTgt
      exact ⟨stOpt', φ', .block hEvalSs, hSt', hSub, hL1, hL2⟩
  | makeBuffer symV base? es? dims body =>
    refine ef_complete_aux_view_case hELt hSt hV hRef hle hEv hWf hAv hA1 hTgt
      symV _ body (.makeBuffer symV base? es? dims) (ih _ (by simp at hle; omega)).2.1 rfl fun hSh => ?_
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | makeBuffer_ok hEs hBase hDs hMk hVal hBody =>
      have hSymNe : sym ≠ symV := fun hEq => by subst hEq; simp [List.contains_eq_mem, hTgt.sym_mem] at hSh
      obtain ⟨baseValOpt?, bufOpt, hEsOpt, hBaseOpt, hDsOpt, hMkOpt, hValOpt, hBR, hNoD, hNoId⟩ :=
        ef_step_makeBuffer_header (stOpt := stOpt) ⟨hWf.1.1.1, hWf.1.1.2, hWf.1.2⟩ hV hAv hEs hBase hDs hMk hVal
      obtain ⟨bSym, hLk, hBk⟩ := hTgt.lookup
      refine ⟨_, _, hBody, hWf.2, envAllocLt_set_val_ef hELt (ef_makeBuffer_origAllocLt hWf.1.1.1 hELt hBase hMk),
        envValRel_set_buf_ef hV hBR,
        envAvoidsDead_set (fun v r hv hd => by have hF := hAv v r hv hd; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2) hNoD,
        ⟨by split; exact List.mem_cons_of_mem _ hTgt.sym_mem; exact hTgt.sym_mem,
          hTgt.not_dead, hTgt.ge_n0, hTgt.is_live, ⟨bSym, by simpa [Env.lookupBuf, Env.set, hSymNe] using hLk, hBk⟩, ?_⟩,
        fun _ _ hE => .makeBuffer_ok hEsOpt hBaseOpt hDsOpt hMkOpt hValOpt hE⟩
      split
      · exact envIdsInNames_set_cons hTgt.in_names symV (.buf bufOpt)
      · rename_i hHdrF; simp only [Bool.or_eq_true, not_or] at hHdrF
        exact envIdsInNames_set_noId hTgt.in_names (hNoId idF names hTgt.in_names (Bool.eq_false_iff.mpr hHdrF.1.1))
  | cloneBuffer symV src body =>
    cases hEv with | cloneBuffer hLkS hBody =>
      exact ef_complete_aux_srcView hELt hSt hV hRef hle (.cloneBuffer hLkS hBody) hWf hAv hA1 hTgt
        (mk := .cloneBuffer symV src) (f := BufferVal.clone) (ih _ (by simp at hle; omega)).2.1 rfl hLkS hBody hWf
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        id (fun _ _ h => h) (fun _ _ h => bufRel_clone h) (fun _ _ _ hLkO _ hE => .cloneBuffer hLkO hE)
  | cropBuffer symV src bounds body =>
    cases hEv with | cropBuffer hLkS hEvB hBody =>
      have hWf' := Bool.and_eq_true _ _ |>.mp hWf
      exact ef_complete_aux_srcView hELt hSt hV hRef hle (.cropBuffer hLkS hEvB hBody) hWf hAv hA1 hTgt
        (mk := .cropBuffer symV src bounds) (f := fun b => b.cropBuffer _) (ih _ (by simp at hle; omega)).2.1 rfl hLkS hBody hWf'.2
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun h => (Bool.or_eq_false_iff.mp h).1) (fun _ _ h => cropBuffer_backing_alloc_ef h) (fun _ _ h => bufRel_cropBuffer h _)
        (fun _ _ _ hLkO _ hE => .cropBuffer hLkO (evalOptIntervalList_rel_rev_ef (stOpt := stOpt) hWf'.1 hV hEvB) hE)
  | cropDim symV src d bounds body =>
    cases hEv with | cropDim hLkS hEvB hBody =>
      rename_i srcBuf iv
      have hWf' := Bool.and_eq_true _ _ |>.mp hWf
      exact ef_complete_aux_srcView hELt hSt hV hRef hle (.cropDim hLkS hEvB hBody) hWf hAv hA1 hTgt
        (mk := .cropDim symV src d bounds) (f := fun b => b.cropDim d iv.min iv.max) (ih _ (by simp at hle; omega)).2.1 rfl hLkS hBody hWf'.2
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun h => (Bool.or_eq_false_iff.mp h).1) (fun _ _ h => cropDim_backing_alloc_ef h) (fun _ _ h => bufRel_cropDim h d iv.min iv.max)
        (fun srcOpt _ _ hLkO hBr hE =>
          have hDimEq : (srcOpt.dim d).bounds = (srcBuf.dim d).bounds := by simp [BufferVal.dim, hBr.2.1]
          .cropDim hLkO (hDimEq ▸ evalIntervalExprWithDefault_rel_rev_ef (stOpt := stOpt) hWf'.1 hV hEvB) hE)
  | sliceBuffer symV src atCoords body =>
    cases hEv with | sliceBuffer hLkS hEvA hBody =>
      have hWf' := Bool.and_eq_true _ _ |>.mp hWf
      exact ef_complete_aux_srcView hELt hSt hV hRef hle (.sliceBuffer hLkS hEvA hBody) hWf hAv hA1 hTgt
        (mk := .sliceBuffer symV src atCoords) (f := fun b => b.sliceBuffer _) (ih _ (by simp at hle; omega)).2.1 rfl hLkS hBody hWf'.2
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun h => (Bool.or_eq_false_iff.mp h).1) (fun _ _ h => sliceBuffer_backing_alloc_ef h) (fun _ _ h => bufRel_sliceBuffer h _)
        (fun _ _ _ hLkO _ hE => .sliceBuffer hLkO (evalOptIntExprList_rel_rev_ef (stOpt := stOpt) hWf'.1 hV hEvA) hE)
  | sliceDim symV src d atCoord body =>
    cases hEv with | sliceDim hLkS hEvA hBody =>
      have hWf' := Bool.and_eq_true _ _ |>.mp hWf
      exact ef_complete_aux_srcView hELt hSt hV hRef hle (.sliceDim hLkS hEvA hBody) hWf hAv hA1 hTgt
        (mk := .sliceDim symV src d atCoord) (f := fun b => b.sliceDim d _) (ih _ (by simp at hle; omega)).2.1 rfl hLkS hBody hWf'.2
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        (fun h => (Bool.or_eq_false_iff.mp h).1) (fun _ _ h => sliceDim_backing_alloc_ef h) (fun _ _ h => bufRel_sliceDim h d _)
        (fun _ _ _ hLkO _ hE => .sliceDim hLkO (evalIntExpr_rel_rev_ef (stOpt := stOpt) hWf'.1 hV hEvA) hE)
  | transpose symV src dims body =>
    cases hEv with | transpose hLkS hBody =>
      exact ef_complete_aux_srcView hELt hSt hV hRef hle (.transpose hLkS hBody) hWf hAv hA1 hTgt
        (mk := .transpose symV src dims) (f := fun b => b.transpose dims) (ih _ (by simp at hle; omega)).2.1 rfl hLkS hBody hWf
        (fun _ h => by simp only [stmtMentionsVar, Bool.or_eq_false_iff] at h; exact h.2) (by simp [stmtMentionsVar])
        id (fun _ _ h => h) (fun _ _ h => bufRel_transpose h dims) (fun _ _ _ hLkO _ hE => .transpose hLkO hE)

private theorem ef_complete_aux_list (hRef : rtEnv.Refines opEnv spec) {m : Nat}
    (ih : ∀ k < m, EfCompAll opEnv spec rtEnv n₀ k) :
    EfCompAuxList opEnv spec rtEnv n₀ m := by
  intro ss hle eOrig stOrig I stOrig' I' hEv hWf hELt φ dead eOpt stOpt sym names vis idF hSt hV hAv hTgt
  cases ss with
  | nil => cases hEv; exact ⟨stOpt, φ, .nil _ _, hSt, fun _ _ h => h, le_rfl, le_rfl⟩
  | cons s rest =>
    simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hWf
    cases hEv with | cons h1 h2 =>
      have hAv1 : EnvAvoidsDead dead eOpt s := fun v r hv hd => by
        have hF := hAv v r hv hd; simp only [stmtListMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.1
      have hAv2 : EnvAvoidsDeadList dead eOpt rest := fun v r hv hd => by
        have hF := hAv v r hv hd; simp only [stmtListMentionsVar, Bool.or_eq_false_iff] at hF; exact hF.2
      dsimp only [insertEarlyFreeList, insertFreeList]
      cases hR : insertFreeList sym names vis (insertEarlyFreeList rest) with
      | mk rest' stR =>
        cases stR with
        | notFound =>
          obtain ⟨hEqR, hNoM⟩ := insertFreeList_notFound_spec (by rw [hR])
          simp only [hR] at hEqR; subst hEqR
          obtain ⟨stOpt1, φ1, hE1, hSt1, hSub1, hL1a, hL2a⟩ :=
            (ih _ (by simp at hle; omega)).2.1 s le_rfl h1 hWf.1 hELt hSt hV hAv1 hTgt
          have hAv2' : EnvAvoidsDeadList
              (if (insertFreeAux sym names (vis || !(insertEarlyFreeList rest).isEmpty) (insertEarlyFree s)).2 == .inserted
                then fun x => dead x ∨ x = idF else dead) eOpt rest := by
            split
            · intro v rv hv ⟨d, hd, hHas⟩
              rcases hd with hdOld | rfl
              · exact hAv2 v rv hv ⟨d, hdOld, hHas⟩
              · exact insertEarlyFreeList_mentionsVar_false (stmtListMentionsAny_false_iff.mp hNoM v (hTgt.in_names v rv hv hHas))
            · exact hAv2
          obtain ⟨stOpt2, φ2, hE2, hSt2, hSub2, hL1b, hL2b⟩ :=
            (ih _ (by simp at hle; omega)).1.2 rest le_rfl h2 hWf.2 (envAllocLt_mono hL2a hELt) hSt1 (envValRel_of_phiExt_ef hSub1 hV) hAv2'
          exact ⟨stOpt2, φ2, .cons_ok hE1 hE2, hSt2, fun i1 i2 hi => hSub2 i1 i2 (hSub1 i1 i2 hi), le_trans hL1a hL1b, le_trans hL2a hL2b⟩
        | foundNotInserted | inserted =>
          obtain ⟨stOpt1, φ1, hE1, hSt1, hSub1, hL1a, hL2a⟩ :=
            (ih _ (by simp at hle; omega)).1.1 s le_rfl h1 hWf.1 hELt hSt hV hAv1
          obtain ⟨bSym, hLk, hBk⟩ := hTgt.lookup
          have hEx2 : ∃ id2, φ idF = some id2 := by
            have hv := hV sym; unfold Env.lookupBuf at hLk
            cases h1e : eOpt sym with
            | none => simp [h1e] at hLk
            | some rv1 =>
              rw [h1e] at hLk hv; cases rv1 <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk
              cases h2e : eOrig sym with
              | none => rw [h2e] at hv; exact hv.elim
              | some rv2 =>
                rw [h2e] at hv; cases rv2 <;> simp [ValRel] at hv
                rename_i b2; have hb := hv.2.2.2
                cases hbk2 : b2.backing <;> simp [hBk, hbk2, BackingRel] at hb; exact ⟨_, hb⟩
          obtain ⟨id2, hφ2⟩ := hEx2
          have hLv1 : stOpt1.heap.isLive idF = true := by
            have hLvO := (efHeapRel_isLive hSt.heap_rel hφ2 hTgt.not_dead).symm.trans hTgt.is_live
            have hLvO1 := (evalStmtSemInit_preserves_live_all hRef (sizeOf s)).1 s le_rfl hWf.1 h1 |>.2 id2 (hSt.heap_rel.dom_lt idF id2 hφ2).2 hLvO
            exact (efHeapRel_isLive hSt1.heap_rel (hSub1 idF id2 hφ2) hTgt.not_dead).trans hLvO1
          have hIH2 := (ih _ (by simp at hle; omega)).2.2 rest le_rfl h2 hWf.2 (envAllocLt_mono hL2a hELt)
            (vis := vis) hSt1 (envValRel_of_phiExt_ef hSub1 hV) hAv2 { hTgt with is_live := hLv1 }
          rw [hR] at hIH2
          obtain ⟨stOpt2, φ2, hE2, hSt2, hSub2, hL1b, hL2b⟩ := hIH2
          exact ⟨stOpt2, φ2, .cons_ok hE1 hE2, hSt2, fun i1 i2 hi => hSub2 i1 i2 (hSub1 i1 i2 hi), le_trans hL1a hL1b, le_trans hL2a hL2b⟩

private theorem insertEarlyFree_complete_all (hRef : rtEnv.Refines opEnv spec) :
    ∀ m : Nat, EfCompAll opEnv spec rtEnv n₀ m := by
  intro m; induction m using Nat.strong_induction_on with
  | ind m ih =>
    have hA1 := ef_complete_plain_stmt (n₀ := n₀) hRef ih
    exact ⟨⟨hA1, ef_complete_plain_list ih⟩, ef_complete_aux_stmt hRef hA1 ih, ef_complete_aux_list hRef ih⟩

end EfStepHelpers

/-- Top-level sequential completeness of `insertEarlyFree`: given universal-`sems` termination of
    a sync-well-formed statement `s` under `rtEnvValid opEnv spec rtEnv`, `insertEarlyFree s`
    terminates under `rtEnv`. -/
theorem insertEarlyFree_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec)
    {s : Stmt} {env : Env} {st₀ : RuntimeState}
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hELt : EnvAllocLt st₀.heap.allocs.length env)
    (hAll : ∀ sems₀, ∃ st₁, EvalStmt (rtEnvValid opEnv spec rtEnv) env { st₀ with sems := sems₀ } s (.ok st₁)) :
    ∃ st₂, EvalStmt rtEnv env st₀ (insertEarlyFree s) (.ok st₂) := by
  obtain ⟨_, _, hSemInit⟩ := evalStmt_to_semInit hWf hNC hAll
  let φ₀ : AllocId → Option AllocId := fun id => if id.id < st₀.heap.allocs.length then some id else none
  have hSt₀ : EfCompState st₀.heap.allocs.length φ₀ (fun _ => False) (fun _ => False) st₀ st₀ :=
    ⟨efHeapRel_init st₀.heap, fun _ _ _ h => h.elim, fun _ _ h => h.elim, rfl, rfl⟩
  have hV₀ : EnvValRel φ₀ env env := by
    intro v; cases hv : env v with
    | none => trivial
    | some rv =>
      have hLt := hELt v rv hv
      cases rv with
      | int _ | task _ => rfl
      | ptr op => cases op with
        | none => trivial
        | some p =>
          refine ⟨rfl, ?_⟩
          cases hbk : p.backing with | none => trivial | const _ => rfl | alloc id => simp [BackingRel, φ₀, hLt id hbk]
      | buf b =>
        refine ⟨rfl, rfl, rfl, ?_⟩
        cases hbk : b.backing with | none => trivial | const _ => rfl | alloc id => simp [BackingRel, φ₀, hLt id hbk]
  obtain ⟨st₂, _, hEvalOpt, _, _, _, _⟩ :=
    (insertEarlyFree_complete_all hRef (sizeOf s)).1.1 s le_rfl hSemInit hWf hELt hSt₀ hV₀ (fun _ _ _ ⟨_, hd, _⟩ => hd.elim)
  exact ⟨st₂, hEvalOpt⟩

end Slinky.Builder
