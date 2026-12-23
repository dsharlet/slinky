/-
Concurrent soundness well-formedness & heap/state transport lemmas for `insertEarlyFree`:
1. `insertEarlyFree_syncFreeWellFormed` & `insertEarlyFree_freeVarsBound`
2. `EfConcHeap` / `EfConcShared` (`φ = id` specialization for `rtEnvSpec opEnv`) +
   `efConcHeap_cbSpec`, `efConcShared_copy`, `evalExpr_syncCheck_heap_irrel`.
-/

module

public import Slinky.Builder.StmtOpt.EarlyFreeHeap
public import Slinky.Builder.StmtOpt.ConcSim

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `stmtSyncFreeWellFormed` & `stmtFreeVarsBound` Preservation -/

theorem insertFreeTerminal_syncFreeWellFormed {sym : Var} {names : List Var} {vis : Bool} {s : Stmt}
    (h : stmtSyncFreeWellFormed s = true) :
    stmtSyncFreeWellFormed (insertFreeTerminal sym names vis s).1 = true := by
  unfold insertFreeTerminal
  split
  · split
    · simp [stmtSyncFreeWellFormed, stmtListSyncFreeWellFormed, freeCheckStmt,
        isSyncOrFreeCheckExpr, h]
    · exact h
  · exact h

private theorem syncFree_block_free {sym : Var} {s : Stmt} (h : stmtSyncFreeWellFormed s = true) :
    stmtSyncFreeWellFormed (.block [s, freeCheckStmt sym]) = true := by
  simp [stmtSyncFreeWellFormed, stmtListSyncFreeWellFormed, freeCheckStmt, isSyncOrFreeCheckExpr, h]

theorem insertFreeAux_syncFreeWellFormed_all :
    ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ sym names vis,
        stmtSyncFreeWellFormed s = true →
        stmtSyncFreeWellFormed (insertFreeAux sym names vis s).1 = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ sym names vis,
        stmtListSyncFreeWellFormed ss = true →
        stmtListSyncFreeWellFormed (insertFreeList sym names vis ss).1 = true) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle sym names vis hW
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
        exact insertFreeTerminal_syncFreeWellFormed hW
      | block ss =>
        exact (ih _ (by simp at hle; omega)).2 ss le_rfl sym names vis hW
      | makeBuffer symV base? es? dims body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at hW ⊢
            exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW.2⟩
      | cloneBuffer symV src body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · exact (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW
      | cropBuffer symV src bounds body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at hW ⊢
            exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW.2⟩
      | cropDim symV src d bounds body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at hW ⊢
            exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW.2⟩
      | sliceBuffer symV src atC body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at hW ⊢
            exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW.2⟩
      | sliceDim symV src d atC body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at hW ⊢
            exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW.2⟩
      | transpose symV src dims body =>
        unfold insertFreeAux; split
        · exact insertFreeTerminal_syncFreeWellFormed hW
        · dsimp only; split
          · exact syncFree_block_free hW
          · exact (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis hW
    · intro ss hle sym names vis hW
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncFreeWellFormed, Bool.and_eq_true] at hW
        have hR := (ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis hW.2
        unfold insertFreeList
        cases hEq : insertFreeList sym names vis rest with
        | mk rest' stR =>
          rw [hEq] at hR
          cases stR with
          | notFound =>
            simp only [stmtListSyncFreeWellFormed, Bool.and_eq_true]
            exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl sym names _ hW.1, hR⟩
          | foundNotInserted | inserted =>
            simp only [stmtListSyncFreeWellFormed, Bool.and_eq_true]
            exact ⟨hW.1, hR⟩

theorem insertEarlyFree_syncFreeWellFormed_all :
    ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → stmtSyncWellFormed s = true →
        stmtSyncFreeWellFormed (insertEarlyFree s) = true) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → stmtListSyncWellFormed ss = true →
        stmtListSyncFreeWellFormed (insertEarlyFreeList ss) = true) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle hW
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ =>
        exact stmtSyncWellFormed_to_syncFree.1 _ hW
      | async _ _ _ => simp [stmtSyncWellFormed] at hW
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl hW
      | allocate sym storage es dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        have hB := (ih _ (by simp at hle; omega)).1 body le_rfl hW.2
        cases storage <;> simp only [insertEarlyFree, stmtSyncFreeWellFormed, Bool.and_eq_true]
        · exact ⟨hW.1, hB⟩
        · exact ⟨hW.1, hB⟩
        · exact ⟨hW.1, (insertFreeAux_syncFreeWellFormed_all _).1 _ le_rfl sym [sym] false hB⟩
      | letStmt _ body _ _ _ | loop _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [insertEarlyFree, stmtSyncFreeWellFormed, Bool.and_eq_true]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl hW.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl hW
    · intro ss hle hW
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hW
        simp only [insertEarlyFreeList, stmtListSyncFreeWellFormed, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hW.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl hW.2⟩

theorem insertEarlyFree_syncFreeWellFormed {s : Stmt} (h : stmtSyncWellFormed s = true) :
    stmtSyncFreeWellFormed (insertEarlyFree s) = true :=
  (insertEarlyFree_syncFreeWellFormed_all (sizeOf s)).1 s le_rfl h

private theorem freeVarsBound_block_free {sym : Var} {bound : List Var} {s : Stmt}
    (hMem : sym ∈ bound) (h : stmtFreeVarsBound bound s = true) :
    stmtFreeVarsBound bound (.block [s, freeCheckStmt sym]) = true := by
  simp [stmtFreeVarsBound, stmtListFreeVarsBound, freeCheckStmt, h, List.contains_eq_mem, hMem]

private theorem insertFreeTerminal_freeVarsBound {sym : Var} {names bound : List Var} {vis : Bool}
    {s : Stmt} (hMem : sym ∈ bound) (h : stmtFreeVarsBound bound s = true) :
    stmtFreeVarsBound bound (insertFreeTerminal sym names vis s).1 = true := by
  unfold insertFreeTerminal; split
  · split
    · exact freeVarsBound_block_free hMem h
    · exact h
  · exact h

theorem insertFreeAux_freeVarsBound_all :
    ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ sym names vis bound,
        sym ∈ names → sym ∈ bound → stmtFreeVarsBound bound s = true →
        stmtFreeVarsBound bound (insertFreeAux sym names vis s).1 = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ sym names vis bound,
        sym ∈ names → sym ∈ bound → stmtListFreeVarsBound bound ss = true →
        stmtListFreeVarsBound bound (insertFreeList sym names vis ss).1 = true) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    have hView : ∀ (sym symV : Var) (names bound : List Var) (vis hdrUses : Bool) (body : Stmt),
        sizeOf body < n → sym ∈ names → sym ∈ bound →
        stmtFreeVarsBound (bound.filter (· != symV)) body = true →
        names.contains symV = false →
        stmtFreeVarsBound (bound.filter (· != symV))
          (insertFreeAux sym (if hdrUses then symV :: names else names) vis body).1 = true := by
      intro sym symV names bound vis hdrUses body hlt hInN hInB hB hNoSh
      have hNe : sym ≠ symV := fun hEq => by
        subst hEq; simp [List.contains_eq_mem, hInN] at hNoSh
      have hInN' : sym ∈ (if hdrUses then symV :: names else names) := by
        split
        · exact List.mem_cons_of_mem _ hInN
        · exact hInN
      have hInB' : sym ∈ bound.filter (· != symV) :=
        List.mem_filter.mpr ⟨hInB, bne_iff_ne.mpr hNe⟩
      exact (ih (sizeOf body) hlt).1 body le_rfl sym _ vis _ hInN' hInB' hB
    constructor
    · intro s hle sym names vis bound hInN hInB hW
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
        exact insertFreeTerminal_freeVarsBound hInB hW
      | block ss =>
        exact (ih _ (by simp at hle; omega)).2 ss le_rfl sym names vis bound hInN hInB hW
      | makeBuffer symV _ _ _ body | cloneBuffer symV _ body | cropBuffer symV _ _ body
      | cropDim symV _ _ _ body | sliceBuffer symV _ _ body | sliceDim symV _ _ _ body
      | transpose symV _ _ body =>
        unfold insertFreeAux
        cases hSh : names.contains symV with
        | true =>
          simp only [↓reduceIte]
          exact insertFreeTerminal_freeVarsBound hInB hW
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          split
          · exact freeVarsBound_block_free hInB hW
          · exact hView sym symV names bound vis _ body (by simp at hle; omega) hInN hInB hW hSh
    · intro ss hle sym names vis bound hInN hInB hW
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListFreeVarsBound, Bool.and_eq_true] at hW
        have hR := (ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis bound hInN hInB hW.2
        unfold insertFreeList
        cases hEq : insertFreeList sym names vis rest with
        | mk rest' stR =>
          rw [hEq] at hR
          cases stR with
          | notFound =>
            simp only [stmtListFreeVarsBound, Bool.and_eq_true]
            exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl sym names _ bound hInN hInB hW.1, hR⟩
          | foundNotInserted | inserted =>
            simp only [stmtListFreeVarsBound, Bool.and_eq_true]
            exact ⟨hW.1, hR⟩

theorem insertEarlyFree_freeVarsBound_all :
    ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → ∀ bound, stmtFreeVarsBound bound s = true →
        stmtFreeVarsBound bound (insertEarlyFree s) = true) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → ∀ bound, stmtListFreeVarsBound bound ss = true →
        stmtListFreeVarsBound bound (insertEarlyFreeList ss) = true) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle bound hW
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | async _ _ _ | check _ => exact hW
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl bound hW
      | allocate sym storage es dims body =>
        cases storage with
        | heap =>
          have hB := (ih _ (by simp at hle; omega)).1 body le_rfl (sym :: bound) hW
          exact (insertFreeAux_freeVarsBound_all _).1 _ le_rfl sym [sym] false (sym :: bound)
            List.mem_cons_self List.mem_cons_self hB
        | automatic | stack =>
          exact (ih _ (by simp at hle; omega)).1 body le_rfl _ hW
      | letStmt _ body _ _ _ | loop _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ hW
    · intro ss hle bound hW
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListFreeVarsBound, Bool.and_eq_true] at hW
        simp only [insertEarlyFreeList, stmtListFreeVarsBound, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl bound hW.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl bound hW.2⟩

theorem insertEarlyFree_freeVarsBound {s : Stmt} (h : stmtSyncWellFormed s = true) :
    stmtFreeVarsBound [] (insertEarlyFree s) = true :=
  (insertEarlyFree_freeVarsBound_all (sizeOf s)).1 s le_rfl []
    (stmtSyncWellFormed_to_freeVarsBound.1 s [] h)

/-! ### Section 2: `EfConcHeap`, `EfConcShared`, and Primitive Step Transport -/

/-- Concurrent heap relation (`φ = id` specialization of `EarlyFreeHeapRel`): allocations in
    `dead` are already freed (`alive = false`) in `hOpt` while still potentially live in `hOrig`. -/
structure EfConcHeap (n₀ : Nat) (dead : AllocId → Prop) (hOpt hOrig : Heap) : Prop where
  len_eq : hOpt.allocs.length = hOrig.allocs.length
  n0_le : n₀ ≤ hOpt.allocs.length
  dead_ge : ∀ id, dead id → n₀ ≤ id.id
  dead_lt : ∀ id, dead id → id.id < hOpt.allocs.length
  init_eq : ∀ id : AllocId, id.id < n₀ → hOpt.get? id = hOrig.get? id
  alloc_rel : ∀ id a1 a2, hOpt.get? id = some a1 → hOrig.get? id = some a2 →
    a1.dims = a2.dims ∧ a1.elemSize = a2.elemSize ∧ a1.storage = a2.storage ∧
    (dead id → a1.alive = false) ∧
    (¬ dead id → a1.alive = a2.alive ∧ (a1.alive = true → a1.cells = a2.cells))

structure EfConcShared (n₀ : Nat) (dead : AllocId → Prop) (shOpt shOrig : RuntimeState) : Prop where
  heap_rel : EfConcHeap n₀ dead shOpt.heap shOrig.heap
  sems_eq : shOpt.sems = shOrig.sems
  trace_eq : shOpt.trace = shOrig.trace
  token_eq : shOpt.nextTraceToken = shOrig.nextTraceToken

theorem efConcHeap_init (h : Heap) :
    EfConcHeap h.allocs.length (fun _ => False) h h where
  len_eq := rfl
  n0_le := le_rfl
  dead_ge _ hd := hd.elim
  dead_lt _ hd := hd.elim
  init_eq _ _ := rfl
  alloc_rel _ _ _ g1 g2 := by
    rw [g1, Option.some.injEq] at g2; subst g2
    exact ⟨rfl, rfl, rfl, False.elim, fun _ => ⟨rfl, fun _ => rfl⟩⟩

theorem efConcHeap_earlyFree {n₀ : Nat} {dead : AllocId → Prop} {hOpt hOpt' hOrig : Heap}
    {idF : AllocId} (hH : EfConcHeap n₀ dead hOpt hOrig) (hGe : n₀ ≤ idF.id)
    (hFree : hOpt.free idF = some hOpt') :
    EfConcHeap n₀ (fun x => dead x ∨ x = idF) hOpt' hOrig := by
  unfold Heap.free at hFree
  cases hg : hOpt.allocs[idF.id]? with
  | none => rw [hg] at hFree; cases hFree
  | some a =>
    rw [hg] at hFree; dsimp only at hFree
    split at hFree; swap; · cases hFree
    simp only [Option.some.injEq] at hFree; subst hFree
    have hlt := (List.getElem?_eq_some_iff.mp hg).1
    refine ⟨by simpa using hH.len_eq, by simpa using hH.n0_le,
      fun x hx => hx.elim (hH.dead_ge x) (fun e => e ▸ hGe),
      fun x hx => by simpa using hx.elim (hH.dead_lt x) (fun e => e ▸ hlt), ?_, ?_⟩
    · intro x hx
      have hNe : idF.id ≠ x.id := by omega
      have hEq : (⟨hOpt.allocs.set idF.id { a with alive := false }⟩ : Heap).get? x = hOpt.get? x := by
        unfold Heap.get?; exact List.getElem?_set_ne hNe
      rw [hEq]; exact hH.init_eq x hx
    · intro x a1 a2 g1' g2
      by_cases hEq : x = idF
      · subst hEq
        unfold Heap.get? at g1'; dsimp only at g1'
        rw [List.getElem?_set_self hlt, Option.some.injEq] at g1'; subst g1'
        have hOld := hH.alloc_rel x a a2 hg g2
        exact ⟨hOld.1, hOld.2.1, hOld.2.2.1, fun _ => rfl, fun hNd => absurd (Or.inr rfl) hNd⟩
      · have hNe : idF.id ≠ x.id := fun e => hEq (by cases x; cases idF; simp at e; subst e; rfl)
        unfold Heap.get? at g1'; dsimp only at g1'; rw [List.getElem?_set_ne hNe] at g1'
        have hOld := hH.alloc_rel x a1 a2 g1' g2
        exact ⟨hOld.1, hOld.2.1, hOld.2.2.1,
          fun hd => hOld.2.2.2.1 (hd.elim (fun h => h) (fun e => absurd e hEq)),
          fun hNd => hOld.2.2.2.2 (fun hd => hNd (Or.inl hd))⟩

theorem efConcHeap_freeIfAlive_sync {n₀ : Nat} {dead : AllocId → Prop} {hOpt hOrig : Heap}
    {id : AllocId} (hH : EfConcHeap n₀ dead hOpt hOrig) :
    EfConcHeap n₀ (fun x => dead x ∧ x ≠ id) (hOpt.freeIfAlive id) (hOrig.freeIfAlive id) := by
  have hLen : ∀ (h : Heap), (h.freeIfAlive id).allocs.length = h.allocs.length := fun h => by
    unfold Heap.freeIfAlive; cases h.allocs[id.id]? with | none => rfl | some a => dsimp only; split <;> simp
  have hGetNe : ∀ (h : Heap) (j : AllocId), j ≠ id → (h.freeIfAlive id).get? j = h.get? j := fun h j hne => by
    have hNe : id.id ≠ j.id := fun e => hne (by cases j; cases id; simp at e; subst e; rfl)
    unfold Heap.freeIfAlive Heap.get?; cases h.allocs[id.id]? with
    | none => rfl
    | some a =>
      dsimp only; split
      · exact List.getElem?_set_ne hNe
      · rfl
  have hGetSelf : ∀ (h : Heap) (a : Alloc), h.get? id = some a →
      (h.freeIfAlive id).get? id = some { a with alive := false } := fun h a hg => by
    have hlt := (List.getElem?_eq_some_iff.mp hg).1
    unfold Heap.get? at hg
    unfold Heap.freeIfAlive Heap.get?; rw [hg]; dsimp only
    cases hAl : a.alive with
    | true => simp [List.getElem?_set_self hlt]
    | false => cases a; simp at hAl; subst hAl; simp [hg]
  refine ⟨by rw [hLen, hLen, hH.len_eq], by rw [hLen]; exact hH.n0_le,
    fun x hx => hH.dead_ge x hx.1,
    fun x hx => by rw [hLen]; exact hH.dead_lt x hx.1, ?_, ?_⟩
  · intro x hx
    by_cases hEq : x = id
    · subst hEq
      have hlt1 : x.id < hOpt.allocs.length := lt_of_lt_of_le hx hH.n0_le
      have hlt2 : x.id < hOrig.allocs.length := hH.len_eq ▸ hlt1
      have g1 : hOpt.get? x = some hOpt.allocs[x.id] := List.getElem?_eq_getElem hlt1
      have g2 : hOrig.get? x = some hOrig.allocs[x.id] := List.getElem?_eq_getElem hlt2
      have hInit := hH.init_eq x hx; rw [g1, g2, Option.some.injEq] at hInit
      rw [hGetSelf hOpt _ g1, hGetSelf hOrig _ g2, hInit]
    · rw [hGetNe hOpt x hEq, hGetNe hOrig x hEq]; exact hH.init_eq x hx
  · intro x a1' a2' g1' g2'
    by_cases hEq : x = id
    · subst hEq
      have hlt1 : x.id < hOpt.allocs.length := by
        unfold Heap.get? at g1'; have := (List.getElem?_eq_some_iff.mp g1').1; rw [hLen] at this; exact this
      have hlt2 : x.id < hOrig.allocs.length := hH.len_eq ▸ hlt1
      have g1 : hOpt.get? x = some hOpt.allocs[x.id] := List.getElem?_eq_getElem hlt1
      have g2 : hOrig.get? x = some hOrig.allocs[x.id] := List.getElem?_eq_getElem hlt2
      have hOld := hH.alloc_rel x _ _ g1 g2
      rw [hGetSelf hOpt _ g1, Option.some.injEq] at g1'; subst g1'
      rw [hGetSelf hOrig _ g2, Option.some.injEq] at g2'; subst g2'
      exact ⟨hOld.1, hOld.2.1, hOld.2.2.1, fun _ => rfl, fun _ => ⟨rfl, fun h => by cases h⟩⟩
    · rw [hGetNe hOpt x hEq] at g1'; rw [hGetNe hOrig x hEq] at g2'
      have hOld := hH.alloc_rel x a1' a2' g1' g2'
      exact ⟨hOld.1, hOld.2.1, hOld.2.2.1,
        fun hx => hOld.2.2.2.1 hx.1,
        fun hNd => hOld.2.2.2.2 (fun hd => hNd ⟨hd, hEq⟩)⟩

theorem efConcHeap_alloc_sync {n₀ : Nat} {dead : AllocId → Prop} {hOpt hOrig : Heap}
    (hH : EfConcHeap n₀ dead hOpt hOrig) (dims : List DimVal) (elemSize : Int) (storage : MemoryType) :
    let r1 := hOpt.alloc dims elemSize storage
    let r2 := hOrig.alloc dims elemSize storage
    r1.1 = r2.1 ∧ r1.2.1 = r2.2.1 ∧ EfConcHeap n₀ dead r1.2.2 r2.2.2 ∧
    n₀ ≤ r1.1.id ∧ ¬ dead r1.1 ∧ r1.1 = ⟨hOpt.allocs.length⟩ := by
  dsimp only
  refine ⟨by simp [Heap.alloc, hH.len_eq], by simp [Heap.alloc, hH.len_eq], ?_,
    hH.n0_le, fun hd => by have := hH.dead_lt _ hd; simp [Heap.alloc] at this, rfl⟩
  refine ⟨by simp [Heap.alloc, hH.len_eq], by simp [Heap.alloc]; have := hH.n0_le; omega,
    hH.dead_ge, fun id hd => by simp [Heap.alloc]; have := hH.dead_lt id hd; omega, ?_, ?_⟩
  · intro id hid
    have h1 := lt_of_lt_of_le hid hH.n0_le; have h2 := hH.len_eq ▸ h1
    rw [Heap.get?_alloc_old _ _ _ _ h1, Heap.get?_alloc_old _ _ _ _ h2]; exact hH.init_eq id hid
  · intro id a1 a2 g1 g2
    by_cases hlt : id.id < hOpt.allocs.length
    · have hlt2 : id.id < hOrig.allocs.length := hH.len_eq ▸ hlt
      rw [Heap.get?_alloc_old _ _ _ _ hlt] at g1; rw [Heap.get?_alloc_old _ _ _ _ hlt2] at g2
      exact hH.alloc_rel id a1 a2 g1 g2
    · unfold Heap.alloc Heap.get? at g1 g2; dsimp only at g1 g2
      have hEq1 : id.id = hOpt.allocs.length := by
        have := (List.getElem?_eq_some_iff.mp g1).1; simp at this; omega
      have hEq2 : id.id = hOrig.allocs.length := hH.len_eq ▸ hEq1
      rw [hEq1, List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at g1
      rw [hEq2, List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at g2
      subst g1; subst g2
      exact ⟨rfl, rfl, rfl, fun hd => by have := hH.dead_lt id hd; omega, fun _ => ⟨rfl, fun _ => rfl⟩⟩

theorem efConcHeap_readBuf {n₀ : Nat} {dead : AllocId → Prop} {hOpt hOrig : Heap}
    (hH : EfConcHeap n₀ dead hOpt hOrig) {b : BufferVal}
    (hNd : ∀ id, b.backing = .alloc id → ¬ dead id) (c : Coord) :
    hOpt.readBuf b c = hOrig.readBuf b c := by
  unfold Heap.readBuf; split; · rfl
  cases hb : b.backing with
  | none | const _ => rfl
  | alloc id =>
    cases g1 : hOpt.get? id with
    | none =>
      have hge := List.getElem?_eq_none_iff.mp g1
      have g2 : hOrig.get? id = none := List.getElem?_eq_none (by have := hH.len_eq; omega)
      simp [g1, g2]
    | some a1 =>
      have hlt1 := (List.getElem?_eq_some_iff.mp g1).1
      have hlt2 : id.id < hOrig.allocs.length := hH.len_eq ▸ hlt1
      have g2 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hlt2
      have hR := hH.alloc_rel id a1 _ g1 g2
      obtain ⟨hAlEq, hCellsEq⟩ := hR.2.2.2.2 (hNd id hb)
      simp only [g1, g2]
      cases hAl1 : a1.alive with
      | false => have hAl2 : hOrig.allocs[id.id].alive = false := hAlEq.symm.trans hAl1; simp [hAl2]
      | true => have hAl2 : hOrig.allocs[id.id].alive = true := hAlEq.symm.trans hAl1; simp [hAl2, Alloc.read, hR.1, hCellsEq hAl1]

theorem efConcHeap_readMathBuf {n₀ : Nat} {dead : AllocId → Prop} {hOpt hOrig : Heap}
    (hH : EfConcHeap n₀ dead hOpt hOrig) {b : BufferVal}
    (hNd : ∀ id, b.backing = .alloc id → ¬ dead id) :
    readMathBuf hOpt b = readMathBuf hOrig b := by
  unfold readMathBuf; congr 1; funext c; exact efConcHeap_readBuf hH hNd c

theorem efConcHeap_writeBuf {n₀ : Nat} {dead : AllocId → Prop} {hOpt hOpt' hOrig : Heap}
    (hH : EfConcHeap n₀ dead hOpt hOrig) {b : BufferVal}
    (hNd : ∀ id, b.backing = .alloc id → ¬ dead id) (c : Coord) (v : Val)
    (hW1 : hOpt.writeBuf b c v = some hOpt') :
    ∃ hOrig', hOrig.writeBuf b c v = some hOrig' ∧ EfConcHeap n₀ dead hOpt' hOrig' := by
  unfold Heap.writeBuf at hW1 ⊢; split at hW1; · cases hW1
  rename_i hNot; simp only [hNot]
  cases hb : b.backing with
  | none | const _ => simp [hb] at hW1
  | alloc id =>
    simp only [hb] at hW1 ⊢
    cases g1 : hOpt.get? id with
    | none => simp [g1] at hW1
    | some a1 =>
      rw [g1] at hW1; dsimp only at hW1
      split at hW1; swap; · cases hW1
      rename_i hAl1; simp only [Option.some.injEq] at hW1; subst hW1
      have hlt1 := (List.getElem?_eq_some_iff.mp g1).1
      have hlt2 : id.id < hOrig.allocs.length := hH.len_eq ▸ hlt1
      have g2 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hlt2
      have hR := hH.alloc_rel id a1 _ g1 g2
      obtain ⟨hAlEq, hCellsEq⟩ := hR.2.2.2.2 (hNd id hb)
      have hAl2 : hOrig.allocs[id.id].alive = true := hAlEq.symm.trans hAl1
      have hAEq : a1 = hOrig.allocs[id.id] := by
        cases a1; cases ha2 : hOrig.allocs[id.id]
        simp only [ha2] at hR hAlEq hCellsEq hAl1
        have hc := hCellsEq hAl1; subst hc; rcases hR with ⟨rfl, rfl, rfl, _⟩; subst hAlEq; rfl
      refine ⟨⟨hOrig.allocs.set id.id (hOrig.allocs[id.id].write (b.toAllocCoord c) v)⟩,
        by simp [g2, hAl2], ?_⟩
      refine ⟨by simpa using hH.len_eq, by simpa using hH.n0_le, hH.dead_ge,
        fun x hx => by simpa using hH.dead_lt x hx, ?_, ?_⟩
      · intro x hx
        by_cases hEq : x = id
        · subst hEq; unfold Heap.get?; dsimp only
          rw [List.getElem?_set_self hlt1, List.getElem?_set_self hlt2, hAEq]
        · have hNe : id.id ≠ x.id := fun e => hEq (by cases x; cases id; simp at e; subst e; rfl)
          unfold Heap.get?; dsimp only
          rw [List.getElem?_set_ne hNe, List.getElem?_set_ne hNe]; exact hH.init_eq x hx
      · intro x a1' a2' g1' g2'
        by_cases hEq : x = id
        · subst hEq; unfold Heap.get? at g1' g2'; dsimp only at g1' g2'
          rw [List.getElem?_set_self hlt1, Option.some.injEq] at g1'; subst g1'
          rw [List.getElem?_set_self hlt2, Option.some.injEq] at g2'; subst g2'
          rw [hAEq]; exact ⟨rfl, rfl, rfl, fun hd => absurd hd (hNd x hb), fun _ => ⟨rfl, fun _ => rfl⟩⟩
        · have hNe : id.id ≠ x.id := fun e => hEq (by cases x; cases id; simp at e; subst e; rfl)
          unfold Heap.get? at g1' g2'; dsimp only at g1' g2'
          rw [List.getElem?_set_ne hNe] at g1'; rw [List.getElem?_set_ne hNe] at g2'
          exact hH.alloc_rel x a1' a2' g1' g2'

theorem efConcHeap_cbSpec {n₀ : Nat} {dead : AllocId → Prop} {opSpec : OpSpec}
    {inBufs outBufs : List BufferVal} {scalars : List Int} {hOpt hOpt' hOrig : Heap}
    (hH : EfConcHeap n₀ dead hOpt hOrig)
    (hInNd : ∀ b ∈ inBufs, ∀ id, b.backing = .alloc id → ¬ dead id)
    (hOutNd : ∀ b ∈ outBufs, ∀ id, b.backing = .alloc id → ¬ dead id)
    (hCb1 : cbSpec opSpec inBufs outBufs scalars hOpt = .ok hOpt') :
    ∃ hOrig', cbSpec opSpec inBufs outBufs scalars hOrig = .ok hOrig' ∧
      EfConcHeap n₀ dead hOpt' hOrig' := by
  simp only [cbSpec] at hCb1 ⊢
  split at hCb1; swap; · cases hCb1
  rename_i hPost1
  simp only [Except.ok.injEq] at hCb1; subst hCb1
  set h1' := applySpecWrites opSpec inBufs outBufs scalars hOpt
  set h2' := applySpecWrites opSpec inBufs outBufs scalars hOrig
  have hInEq : inBufs.map (readMathBuf hOpt) = inBufs.map (readMathBuf hOrig) := by
    apply List.map_congr_left; intro b hb; exact efConcHeap_readMathBuf hH (hInNd b hb)
  have hH' : EfConcHeap n₀ dead h1' h2' := by
    refine ⟨by simp [h1', h2', applySpecWrites_length, hH.len_eq],
      by simp [h1', applySpecWrites_length, hH.n0_le], hH.dead_ge,
      fun id hd => by simp [h1', applySpecWrites_length, hH.dead_lt id hd], ?_, ?_⟩
    · intro id hid
      rw [applySpecWrites_get?, applySpecWrites_get?, hH.init_eq id hid, hInEq]
    · intro id a1' a2' g1' g2'
      rw [applySpecWrites_get?] at g1' g2'
      cases g1 : hOpt.get? id with
      | none => simp [g1] at g1'
      | some a1 =>
        have hlt2 : id.id < hOrig.allocs.length := hH.len_eq ▸ (List.getElem?_eq_some_iff.mp g1).1
        have g2 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hlt2
        simp only [g1, g2, Option.map_some, Option.some.injEq] at g1' g2'
        subst g1'; subst g2'
        have hOld := hH.alloc_rel id a1 _ g1 g2
        refine ⟨by split <;> split <;> exact hOld.1,
          by split <;> split <;> exact hOld.2.1,
          by split <;> split <;> exact hOld.2.2.1,
          fun hd => by have hF := hOld.2.2.2.1 hd; simp [hF],
          fun hNd => ?_⟩
        obtain ⟨hAlEq, hCellsEq⟩ := hOld.2.2.2.2 hNd
        cases hAl1 : a1.alive with
        | false =>
          have hAl2 : hOrig.allocs[id.id].alive = false := hAlEq.symm.trans hAl1
          simp [hAl1, hAl2]
        | true =>
          have hAl2 : hOrig.allocs[id.id].alive = true := hAlEq.symm.trans hAl1
          simp only [hAl2, ↓reduceIte, true_and]
          intro _; funext key; rw [hOld.1, hInEq, hCellsEq hAl1]
  have hPost2 : CallbackPost opSpec inBufs outBufs scalars hOrig h2' := by
    refine ⟨?_, ?_, ?_⟩
    · intro j ob hj hNull hNe c hC
      have hMem : ob ∈ outBufs := List.mem_of_getElem? hj
      rw [← efConcHeap_readBuf hH' (hOutNd ob hMem) c, ← hInEq]
      exact hPost1.1 j ob hj hNull hNe c hC
    · intro ob id a _ _ hg
      rw [applySpecWrites_get?, hg, Option.map_some]
      refine ⟨_, rfl, by split <;> rfl, by split <;> rfl, by split <;> rfl, by split <;> rfl, ?_⟩
      intro key hNotWr
      split
      · dsimp only; split
        · rename_i hw; obtain ⟨j, ob', c, hj, hBk', hNe', hC', hKey⟩ := hw
          exact absurd ⟨ob', List.mem_of_getElem? hj, hBk', hNe', c, hC', hKey⟩ hNotWr
        · rfl
      · rfl
    · intro id a hNotMem hg
      rw [applySpecWrites_get?, hg, Option.map_some, Option.some.injEq]
      split
      · cases a; simp only [Alloc.mk.injEq, true_and]; funext key
        split
        · rename_i hw; obtain ⟨j, ob', _, hj, hBk', _, _, _⟩ := hw
          exact absurd (List.mem_filterMap.mpr ⟨ob', List.mem_of_getElem? hj, by simp [BufferVal.allocId?, BufBacking.allocId?, hBk']⟩) hNotMem
        · rfl
      · rfl
  simp only [hPost2, ↓reduceIte]
  exact ⟨h2', rfl, hH'⟩

theorem evalExpr_syncCheck_heap_irrel {fnEnv : PureExprEnv} {isDone : TaskId → Bool}
    {env : Env} {sh₁ sh₂ sh₁' : RuntimeState} {e : Expr} {v : RuntimeVal}
    (hWf : isSyncCheckExpr e = true)
    (hSems : sh₁.sems = sh₂.sems) (hTrace : sh₁.trace = sh₂.trace) (hTok : sh₁.nextTraceToken = sh₂.nextTraceToken)
    (hEv : evalExpr fnEnv isDone env sh₁ e = .ok (v, sh₁')) :
    sh₁'.heap = sh₁.heap ∧
    evalExpr fnEnv isDone env sh₂ e = .ok (v, { sh₁' with heap := sh₂.heap }) := by
  have hPureSt : ∀ (e0 : Expr) (stA stB stA' : RuntimeState) (v0 : RuntimeVal),
      isPureExpr e0 = true → evalExpr fnEnv isDone env stA e0 = .ok (v0, stA') →
      stA' = stA ∧ evalExpr fnEnv isDone env stB e0 = .ok (v0, stB) := by
    intro e0 stA stB stA' v0 hP h1
    have hAll := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ _ a b e0 hP) h1
    exact ⟨hAll.1.symm, hAll.2 stB⟩
  have hPairs : ∀ (fn : Intrinsic) (args : List (Option Expr)) (stA stB stA' : RuntimeState)
      (ps : List (BufPtr × Int)),
      isPureExprOptList args = true →
      evalSemPairs fnEnv isDone env stA fn args = .ok (ps, stA') →
      stA' = stA ∧ evalSemPairs fnEnv isDone env stB fn args = .ok (ps, stB) := by
    intro fn args stA stB stA' ps hP hEvP
    suffices ∀ m (xs : List (Option Expr)), xs.length ≤ m → isPureExprOptList xs = true →
        ∀ sA sB sA' qs, evalSemPairs fnEnv isDone env sA fn xs = .ok (qs, sA') →
        sA' = sA ∧ evalSemPairs fnEnv isDone env sB fn xs = .ok (qs, sB) from
      this args.length args le_rfl hP stA stB stA' ps hEvP
    intro m; induction m with
    | zero =>
      intro xs hlen _ sA sB sA' qs h1
      cases xs with
      | nil =>
        simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at h1
        rcases h1 with ⟨rfl, rfl⟩; exact ⟨rfl, by simp [evalSemPairs]⟩
      | cons _ _ => simp at hlen
    | succ m ih =>
      intro xs hlen hPx sA sB sA' qs h1
      cases xs with
      | nil =>
        simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at h1
        rcases h1 with ⟨rfl, rfl⟩; exact ⟨rfl, by simp [evalSemPairs]⟩
      | cons a rest =>
        cases a with | none => simp [evalSemPairs] at h1 | some semE =>
        cases rest with | nil => simp [evalSemPairs] at h1 | cons cntE? tail =>
        simp only [isPureExprOptList, Bool.and_eq_true] at hPx
        simp only [evalSemPairs, bind, Except.bind] at h1
        cases hs : evalExpr fnEnv isDone env sA semE with
        | error _ => rw [hs] at h1; cases h1
        | ok q =>
          rcases q with ⟨sv, s1⟩; rw [hs] at h1; dsimp only at h1
          obtain ⟨hS1Eq, hsB⟩ := hPureSt semE sA sB s1 sv hPx.1 hs; subst s1
          cases sv with
          | ptr op =>
            cases op with
            | none => cases h1
            | some bp =>
              dsimp only at h1
              cases cntE? with
              | none =>
                simp only [isPureExprOptList] at hPx; dsimp only at h1
                cases hm : evalSemPairs fnEnv isDone env sA fn tail with
                | error _ => rw [hm] at h1; cases h1
                | ok mr =>
                  rcases mr with ⟨more, sm⟩; rw [hm] at h1
                  simp only [Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩
                  obtain ⟨hSmEq, hmB⟩ := ih tail (by simp at hlen; omega) hPx.2 sA sB sm more hm
                  exact ⟨hSmEq, by simp [evalSemPairs, bind, Except.bind, hsB, hmB]⟩
              | some ce =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hPx; dsimp only at h1
                cases hc : evalExpr fnEnv isDone env sA ce with
                | error _ => rw [hc] at h1; cases h1
                | ok qc =>
                  rcases qc with ⟨cv, sc⟩; rw [hc] at h1; dsimp only at h1
                  obtain ⟨hScEq, hcB⟩ := hPureSt ce sA sB sc cv hPx.2.1 hc; subst sc
                  cases cv with
                  | int n =>
                    cases hm : evalSemPairs fnEnv isDone env sA fn tail with
                    | error _ => rw [hm] at h1; cases h1
                    | ok mr =>
                      rcases mr with ⟨more, sm⟩; rw [hm] at h1
                      simp only [Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩
                      obtain ⟨hSmEq, hmB⟩ := ih tail (by simp at hlen; omega) hPx.2.2 sA sB sm more hm
                      exact ⟨hSmEq, by simp [evalSemPairs, bind, Except.bind, hsB, hcB, hmB]⟩
                  | buf _ | ptr _ | task _ => cases h1
          | int _ | buf _ | task _ => cases h1
  simp only [isSyncCheckExpr, Bool.or_eq_true] at hWf
  rcases hWf with hP | hSem
  · obtain ⟨hEqSt, h2⟩ := hPureSt e sh₁ sh₂ sh₁' v hP hEv; subst sh₁'
    have hEq : ({ sh₁ with heap := sh₂.heap } : RuntimeState) = sh₂ := by
      cases sh₁; cases sh₂; simp only at hSems hTrace hTok; subst hSems hTrace hTok; rfl
    exact ⟨rfl, hEq ▸ h2⟩
  · cases e with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      rcases hSem with ⟨hFn, hArgs⟩
      cases fn with
      | semaphoreInit =>
        cases args with | nil => simp [evalExpr] at hEv | cons a r1 =>
        cases a with | none => simp [evalExpr] at hEv | some semE =>
        cases r1 with | nil => simp [evalExpr] at hEv | cons cntE? r2 =>
        cases r2 with | cons _ _ => simp [evalExpr] at hEv | nil =>
        simp only [isPureExprOptList, Bool.and_eq_true] at hArgs
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hs : evalExpr fnEnv isDone env sh₁ semE with
        | error _ => rw [hs] at hEv; cases hEv
        | ok q =>
          rcases q with ⟨sv, s1⟩; rw [hs] at hEv; dsimp only at hEv
          obtain ⟨hS1Eq, hsB⟩ := hPureSt semE sh₁ sh₂ s1 sv hArgs.1 hs; subst s1
          cases sv with
          | ptr op =>
            cases op with
            | none => cases hEv
            | some bp =>
              dsimp only at hEv
              cases cntE? with
              | none =>
                simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                refine ⟨rfl, ?_⟩
                have hEq : ({ sh₂ with sems := sh₂.sems.set bp 0 } : RuntimeState) =
                    { ({ sh₁ with sems := sh₁.sems.set bp 0 } : RuntimeState) with heap := sh₂.heap } := by
                  cases sh₁; cases sh₂; simp only at hSems hTrace hTok; subst hSems hTrace hTok; rfl
                simp [evalExpr, bind, Except.bind, hsB, hEq]
              | some ce =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hArgs
                dsimp only at hEv
                cases hc : evalExpr fnEnv isDone env sh₁ ce with
                | error _ => rw [hc] at hEv; cases hEv
                | ok qc =>
                  rcases qc with ⟨cv, sc⟩; rw [hc] at hEv; dsimp only at hEv
                  obtain ⟨hScEq, hcB⟩ := hPureSt ce sh₁ sh₂ sc cv hArgs.2.1 hc; subst sc
                  cases cv with
                  | int n =>
                    simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                    refine ⟨rfl, ?_⟩
                    simp [evalExpr, bind, Except.bind, hsB, hcB, hSems, hTrace, hTok]
                  | buf _ | ptr _ | task _ => cases hEv
          | int _ | buf _ | task _ => cases hEv
      | semaphoreSignal =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hp : evalSemPairs fnEnv isDone env sh₁ .semaphoreSignal args with
        | error _ => rw [hp] at hEv; cases hEv
        | ok pr =>
          rcases pr with ⟨ps, sp⟩; rw [hp] at hEv
          simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
          obtain ⟨hSpEq, hpB⟩ := hPairs .semaphoreSignal args sh₁ sh₂ sp ps hArgs hp; subst sp
          exact ⟨rfl, by simp [evalExpr, bind, Except.bind, hpB, hSems, hTrace, hTok]⟩
      | semaphoreWait =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hp : evalSemPairs fnEnv isDone env sh₁ .semaphoreWait args with
        | error _ => rw [hp] at hEv; cases hEv
        | ok pr =>
          rcases pr with ⟨ps, sp⟩; rw [hp] at hEv; dsimp only at hEv
          obtain ⟨hSpEq, hpB⟩ := hPairs .semaphoreWait args sh₁ sh₂ sp ps hArgs hp; subst sp
          split at hEv; swap; · cases hEv
          rename_i hAll
          simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
          exact ⟨rfl, by simp [evalExpr, bind, Except.bind, hpB, ← hSems, hAll, hTrace, hTok]⟩
      | _ => simp [isSemIntrinsic] at hFn
    | _ => simp at hSem

theorem efConcShared_copy {n₀ : Nat} {dead : AllocId → Prop} {fnEnv : PureExprEnv}
    {isDone : TaskId → Bool} {env : Env} {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
    {srcX : List Expr} {dstX : List Var} {shOpt shOpt' shOrig : RuntimeState}
    (hP : isPureExprList srcX = true) (hSh : EfConcShared n₀ dead shOpt shOrig)
    (hSrcNd : ∀ id, srcBuf.backing = .alloc id → ¬ dead id)
    (hDstNd : ∀ id, dstBuf.backing = .alloc id → ¬ dead id)
    (hPadNd : ∀ pb, padBuf? = some pb → ∀ id, pb.backing = .alloc id → ¬ dead id)
    (hCopy : execCopyStmt fnEnv isDone env shOpt srcBuf srcX dstBuf dstX padBuf? = .ok shOpt') :
    ∃ shOrig', execCopyStmt fnEnv isDone env shOrig srcBuf srcX dstBuf dstX padBuf? = .ok shOrig' ∧
      EfConcShared n₀ dead shOpt' shOrig' := by
  unfold execCopyStmt at hCopy ⊢; split at hCopy
  · rename_i hT; simp only [hT, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hCopy ⊢
    subst hCopy; exact ⟨shOrig, rfl, hSh⟩
  · rename_i hNT; simp only [hNT]
    let step := fun curSt c => do
      let (cSrc, st₁) ← evalIntExprList fnEnv isDone (bindOutputCoords env dstX c) curSt srcX
      if !srcBuf.isNull && srcBuf.containsCoord cSrc then
        match st₁.heap.readBuf srcBuf cSrc with
        | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else match padBuf? with
        | some pb =>
          if !pb.isNull && pb.containsCoord c then
            match st₁.heap.readBuf pb c with
            | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else .error .outOfBounds
        | none => .ok st₁
    have hStep : ∀ (c : Coord) (s1 s1M s2 : RuntimeState), EfConcShared n₀ dead s1 s2 →
        step s1 c = .ok s1M → ∃ s2M, step s2 c = .ok s2M ∧ EfConcShared n₀ dead s1M s2M := by
      intro c s1 s1M s2 hS h
      simp only [step, bind, Except.bind] at h ⊢
      cases hSc : evalIntExprList fnEnv isDone (bindOutputCoords env dstX c) s1 srcX with
      | error _ => rw [hSc] at h; cases h
      | ok q =>
        rcases q with ⟨cSrc, sM⟩; rw [hSc] at h; dsimp only at h
        obtain ⟨hSmEq, hSc2⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b srcX hP) hSc; subst sM
        rw [hSc2 s2]; dsimp only
        cases hCond : (!srcBuf.isNull && srcBuf.containsCoord cSrc) with
        | true =>
          simp only [hCond, ↓reduceIte] at h ⊢
          rw [← efConcHeap_readBuf hS.heap_rel hSrcNd cSrc]
          cases hR : s1.heap.readBuf srcBuf cSrc with
          | none => rw [hR] at h; cases h
          | some v =>
            rw [hR] at h; dsimp only at h
            cases hW : s1.heap.writeBuf dstBuf c v with
            | none => rw [hW] at h; cases h
            | some h1' =>
              rw [hW] at h; simp only [Except.ok.injEq] at h; subst h
              obtain ⟨h2', hW2, hH'⟩ := efConcHeap_writeBuf hS.heap_rel hDstNd c v hW
              exact ⟨{ s2 with heap := h2' }, by simp [hW2], ⟨hH', hS.sems_eq, hS.trace_eq, hS.token_eq⟩⟩
        | false =>
          simp only [hCond, Bool.false_eq_true, ↓reduceIte] at h ⊢
          cases hPad : padBuf? with
          | none =>
            rw [hPad] at h; simp only [Except.ok.injEq] at h ⊢
            subst h; exact ⟨s2, rfl, hS⟩
          | some pb =>
            rw [hPad] at h; dsimp only at h ⊢
            cases hCondP : (!pb.isNull && pb.containsCoord c) with
            | false => simp only [hCondP, Bool.false_eq_true, ↓reduceIte] at h; cases h
            | true =>
              simp only [hCondP, ↓reduceIte] at h ⊢
              rw [← efConcHeap_readBuf hS.heap_rel (hPadNd pb hPad) c]
              cases hR : s1.heap.readBuf pb c with
              | none => rw [hR] at h; cases h
              | some v =>
                rw [hR] at h; dsimp only at h
                cases hW : s1.heap.writeBuf dstBuf c v with
                | none => rw [hW] at h; cases h
                | some h1' =>
                  rw [hW] at h; simp only [Except.ok.injEq] at h; subst h
                  obtain ⟨h2', hW2, hH'⟩ := efConcHeap_writeBuf hS.heap_rel hDstNd c v hW
                  exact ⟨{ s2 with heap := h2' }, by simp [hW2], ⟨hH', hS.sems_eq, hS.trace_eq, hS.token_eq⟩⟩
    suffices ∀ (cs : List Coord) (s1 s1' s2 : RuntimeState), EfConcShared n₀ dead s1 s2 →
        cs.foldlM step s1 = .ok s1' →
        ∃ s2', cs.foldlM step s2 = .ok s2' ∧ EfConcShared n₀ dead s1' s2' from
      this (Box.allCoords dstBuf.domain) shOpt shOpt' shOrig hSh hCopy
    intro cs; induction cs with
    | nil =>
      intro s1 s1' s2 hS h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h ⊢
      subst h; exact ⟨s2, rfl, hS⟩
    | cons c rest ih =>
      intro s1 s1' s2 hS h; simp only [List.foldlM_cons, bind, Except.bind] at h ⊢
      cases h1 : step s1 c with
      | error _ => rw [h1] at h; cases h
      | ok s1M =>
        rw [h1] at h; dsimp only at h
        obtain ⟨s2M, h2, hSM⟩ := hStep c s1 s1M s2 hS h1
        rw [h2]; dsimp only; exact ih s1M s1' s2M hSM h

end Slinky.Builder
