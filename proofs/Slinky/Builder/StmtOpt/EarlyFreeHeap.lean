/-
Shared heap relation and evaluation transport lemmas for `insertEarlyFree`
(`EarlyFreeProof.lean` and `EarlyFreeConc.lean`).

Exports:
- `EarlyFreeHeapRel n₀ φ dead hOpt hOrig` and `EfCompState`
- `EnvAvoidsDead`, `EnvAvoidsDeadList`, `EnvIdsInNames`
- `efHeapRel_init`, `efHeapRel_isLive`, `efHeapRel_earlyFree`, `efHeapRel_freeIfAlive_sync`,
  `efHeapRel_alloc_sync`, `efHeapRel_readBuf`, `efHeapRel_readMathBuf`, `efHeapRel_writeBuf`
- `ef_copy_complete`, `ef_call_complete`, `ef_semInitStep_rel`
- `evalStmtSemInit_preserves_live_all`, `ef_append_free`, `ef_step_makeBuffer_header`
- Environment and backing-extraction helper lemmas.
-/

module

public import Slinky.Builder.StmtOpt.EarlyFree
public import Slinky.Builder.StmtOpt.SemInit

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `EarlyFreeHeapRel` & Primitive Heap Operations -/

/-- Heap relation for `insertEarlyFree`: like `HeapRel`, except allocations in `dead` are
    already freed (`alive = false`) in `hOpt` while still potentially live in `hOrig`. -/
structure EarlyFreeHeapRel (n₀ : Nat) (φ : AllocId → Option AllocId) (dead : AllocId → Prop)
    (hOpt hOrig : Heap) : Prop where
  n0_le_opt : n₀ ≤ hOpt.allocs.length
  n0_le_orig : n₀ ≤ hOrig.allocs.length
  dead_ge : ∀ id, dead id → n₀ ≤ id.id
  dead_lt : ∀ id, dead id → id.id < hOpt.allocs.length
  init_fixed : ∀ id : AllocId, id.id < n₀ → φ id = some id ∧ hOpt.get? id = hOrig.get? id
  dom_lt : ∀ i1 i2, φ i1 = some i2 → i1.id < hOpt.allocs.length ∧ i2.id < hOrig.allocs.length
  inj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1
  alloc_rel : ∀ i1 i2 a1 a2, φ i1 = some i2 → hOpt.get? i1 = some a1 → hOrig.get? i2 = some a2 →
    a1.dims = a2.dims ∧ a1.elemSize = a2.elemSize ∧ a1.storage = a2.storage ∧
    (dead i1 → a1.alive = false) ∧
    (¬ dead i1 → a1.alive = a2.alive ∧ (a1.alive = true → a1.cells = a2.cells))

structure EfCompState (n₀ : Nat) (φ : AllocId → Option AllocId) (dead : AllocId → Prop)
    (I : BufPtr → Prop) (stOpt stOrig : RuntimeState) : Prop where
  heap_rel : EarlyFreeHeapRel n₀ φ dead stOpt.heap stOrig.heap
  sems_rel : SemsRelInit φ I stOpt.sems stOrig.sems
  init_lt : InitSemsLt stOrig.heap.allocs.length I
  trace_eq : stOpt.trace = stOrig.trace
  token_eq : stOpt.nextTraceToken = stOrig.nextTraceToken

def EnvAvoidsDead (dead : AllocId → Prop) (env : Env) (s : Stmt) : Prop :=
  ∀ v rv, env v = some rv → (∃ d, dead d ∧ ValHasAllocId d rv) → stmtMentionsVar v s = false

def EnvAvoidsDeadList (dead : AllocId → Prop) (env : Env) (ss : List Stmt) : Prop :=
  ∀ v rv, env v = some rv → (∃ d, dead d ∧ ValHasAllocId d rv) → stmtListMentionsVar v ss = false

def EnvIdsInNames (idF : AllocId) (env : Env) (names : List Var) : Prop :=
  ∀ v rv, env v = some rv → ValHasAllocId idF rv → v ∈ names

theorem efHeapRel_init (h : Heap) :
    EarlyFreeHeapRel h.allocs.length (fun id => if id.id < h.allocs.length then some id else none)
      (fun _ => False) h h where
  n0_le_opt := le_rfl
  n0_le_orig := le_rfl
  dead_ge _ hd := hd.elim
  dead_lt _ hd := hd.elim
  init_fixed id hid := ⟨by simp [hid], rfl⟩
  dom_lt i1 i2 hφ := by
    by_cases hlt : i1.id < h.allocs.length
    · simp only [hlt, ↓reduceIte, Option.some.injEq] at hφ; subst hφ; exact ⟨hlt, hlt⟩
    · simp [hlt] at hφ
  inj i1 j1 i2 h1 h2 := by
    by_cases hlt1 : i1.id < h.allocs.length <;> by_cases hlt2 : j1.id < h.allocs.length <;>
      simp [hlt1, hlt2] at h1 h2
    exact h1.trans h2.symm
  alloc_rel i1 i2 a1 a2 hφ g1 g2 := by
    by_cases hlt : i1.id < h.allocs.length
    · simp only [hlt, ↓reduceIte, Option.some.injEq] at hφ; subst hφ
      rw [g1, Option.some.injEq] at g2; subst g2
      exact ⟨rfl, rfl, rfl, False.elim, fun _ => ⟨rfl, fun _ => rfl⟩⟩
    · simp [hlt] at hφ

theorem efHeapRel_isLive {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {hOpt hOrig : Heap} (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    {i1 i2 : AllocId} (hφ : φ i1 = some i2) (hNd : ¬ dead i1) :
    hOpt.isLive i1 = hOrig.isLive i2 := by
  obtain ⟨hlt1, hlt2⟩ := hH.dom_lt i1 i2 hφ
  have g1 : hOpt.get? i1 = some hOpt.allocs[i1.id] := List.getElem?_eq_getElem hlt1
  have g2 : hOrig.get? i2 = some hOrig.allocs[i2.id] := List.getElem?_eq_getElem hlt2
  unfold Heap.isLive; simp [g1, g2, ((hH.alloc_rel i1 i2 _ _ hφ g1 g2).2.2.2.2 hNd).1]

theorem efHeapRel_earlyFree {n₀ : Nat} {φ : AllocId → Option AllocId}
    {dead : AllocId → Prop} {hOpt hOrig hOpt' : Heap} {idF : AllocId}
    (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig) (hGe : n₀ ≤ idF.id)
    (hFree : hOpt.free idF = some hOpt') :
    EarlyFreeHeapRel n₀ φ (fun x => dead x ∨ x = idF) hOpt' hOrig := by
  unfold Heap.free at hFree
  cases hg : hOpt.allocs[idF.id]? with
  | none => rw [hg] at hFree; cases hFree
  | some aF =>
    rw [hg] at hFree; dsimp only at hFree
    cases hAl : aF.alive with
    | false => rw [hAl] at hFree; cases hFree
    | true =>
      rw [hAl] at hFree; simp only [↓reduceIte, Option.some.injEq] at hFree; subst hFree
      have hLtF : idF.id < hOpt.allocs.length := (List.getElem?_eq_some_iff.mp hg).1
      refine ⟨by simpa using hH.n0_le_opt, hH.n0_le_orig, ?_, ?_, ?_, ?_, hH.inj, ?_⟩
      · rintro id (hd | rfl); exact hH.dead_ge id hd; exact hGe
      · rintro id (hd | rfl); simpa using hH.dead_lt id hd; simpa using hLtF
      · intro id hid
        have hNe : idF.id ≠ id.id := by omega
        exact ⟨(hH.init_fixed id hid).1, by
          unfold Heap.get?; dsimp only; rw [List.getElem?_set_ne hNe]; exact (hH.init_fixed id hid).2⟩
      · intro i1 i2 hφ; simpa using hH.dom_lt i1 i2 hφ
      · intro i1 i2 a1 a2 hφ g1 g2
        by_cases hEq : i1 = idF
        · subst hEq
          have g1' : a1 = { aF with alive := false } := by
            unfold Heap.get? at g1; dsimp only at g1; rw [List.getElem?_set_self hLtF, Option.some.injEq] at g1; exact g1.symm
          subst g1'
          have hR := hH.alloc_rel i1 i2 aF a2 hφ hg g2
          exact ⟨hR.1, hR.2.1, hR.2.2.1, fun _ => rfl, fun hNd => absurd (Or.inr rfl) hNd⟩
        · have hNe : idF.id ≠ i1.id := fun e => hEq (by cases i1; cases idF; simp at e; subst e; rfl)
          have g1' : hOpt.get? i1 = some a1 := by
            unfold Heap.get? at g1 ⊢; dsimp only at g1; rwa [List.getElem?_set_ne hNe] at g1
          have hR := hH.alloc_rel i1 i2 a1 a2 hφ g1' g2
          refine ⟨hR.1, hR.2.1, hR.2.2.1, fun hD => hR.2.2.2.1 (hD.resolve_right hEq),
            fun hNd => hR.2.2.2.2 fun hd => hNd (Or.inl hd)⟩

theorem efHeapRel_freeIfAlive_sync {n₀ : Nat} {φ : AllocId → Option AllocId}
    {dead : AllocId → Prop} {hOpt hOrig : Heap} {id1 id2 : AllocId}
    (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig) (hφ : φ id1 = some id2) (hGe : n₀ ≤ id1.id) :
    EarlyFreeHeapRel n₀ φ (fun x => dead x ∧ x ≠ id1) (hOpt.freeIfAlive id1) (hOrig.freeIfAlive id2) := by
  have hLen : ∀ (h : Heap) (id : AllocId), (h.freeIfAlive id).allocs.length = h.allocs.length := fun h id => by
    unfold Heap.freeIfAlive; cases h.allocs[id.id]? with | none => rfl | some a => dsimp only; split <;> simp
  have hGetNe : ∀ (h : Heap) (id j : AllocId), id ≠ j → (h.freeIfAlive id).get? j = h.get? j := fun h id j hNe => by
    have hNeN : id.id ≠ j.id := fun e => hNe (by cases id; cases j; simp at e; subst e; rfl)
    unfold Heap.freeIfAlive Heap.get?; cases h.allocs[id.id]? with
    | none => rfl
    | some a =>
      dsimp only
      split
      · exact List.getElem?_set_ne hNeN
      · rfl
  have hGetSelf : ∀ (h : Heap) (id : AllocId) (a : Alloc), h.get? id = some a →
      (h.freeIfAlive id).get? id = some { a with alive := false } := fun h id a hg => by
    have hlt : id.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hg).1
    unfold Heap.get? at hg; unfold Heap.freeIfAlive Heap.get?; rw [hg]; dsimp only
    cases hAl : a.alive with
    | true => simp [List.getElem?_set_self hlt]
    | false => simp only [Bool.false_eq_true, ↓reduceIte, hg, Option.some.injEq]; cases a; simp only at hAl; subst hAl; rfl
  refine ⟨by rw [hLen]; exact hH.n0_le_opt, by rw [hLen]; exact hH.n0_le_orig,
    fun id hd => hH.dead_ge id hd.1, fun id hd => by rw [hLen]; exact hH.dead_lt id hd.1, ?_,
    fun i1 i2 h => by rw [hLen, hLen]; exact hH.dom_lt i1 i2 h, hH.inj, ?_⟩
  · intro id hid
    have hNe1 : id1 ≠ id := fun e => by rw [e] at hGe; omega
    have hNe2 : id2 ≠ id := fun e => by
      subst e; have h12 := hH.inj id1 id2 id2 hφ (hH.init_fixed id2 hid).1; subst h12; omega
    rw [hGetNe hOpt id1 id hNe1, hGetNe hOrig id2 id hNe2]; exact hH.init_fixed id hid
  · intro i1 i2 a1 a2 hφi g1 g2
    by_cases hEq : i1 = id1
    · subst hEq; have hEq2 := Option.some.inj (hφ.symm.trans hφi); subst hEq2
      obtain ⟨hlt1, hlt2⟩ := hH.dom_lt i1 id2 hφ
      have g10 : hOpt.get? i1 = some hOpt.allocs[i1.id] := List.getElem?_eq_getElem hlt1
      have g20 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hlt2
      rw [hGetSelf hOpt i1 _ g10, Option.some.injEq] at g1; subst g1
      rw [hGetSelf hOrig id2 _ g20, Option.some.injEq] at g2; subst g2
      have hR := hH.alloc_rel i1 id2 _ _ hφ g10 g20
      exact ⟨hR.1, hR.2.1, hR.2.2.1, fun hD => absurd rfl hD.2, fun _ => ⟨rfl, fun h => by cases h⟩⟩
    · have hNe1 : id1 ≠ i1 := Ne.symm hEq
      have hNe2 : id2 ≠ i2 := fun e => hEq (hH.inj i1 id1 i2 hφi (e ▸ hφ))
      rw [hGetNe hOpt id1 i1 hNe1] at g1; rw [hGetNe hOrig id2 i2 hNe2] at g2
      have hR := hH.alloc_rel i1 i2 a1 a2 hφi g1 g2
      exact ⟨hR.1, hR.2.1, hR.2.2.1, fun hD => hR.2.2.2.1 hD.1,
        fun hNd => hR.2.2.2.2 fun hd => hNd ⟨hd, hEq⟩⟩

theorem efHeapRel_alloc_sync {n₀ : Nat} {φ : AllocId → Option AllocId}
    {dead : AllocId → Prop} {hOpt hOrig : Heap}
    (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig) (dims : List DimVal) (es : Int) (st : MemoryType) :
    let r1 := hOpt.alloc dims es st
    let r2 := hOrig.alloc dims es st
    let φ' : AllocId → Option AllocId := fun id => if id == r1.1 then some r2.1 else φ id
    EarlyFreeHeapRel n₀ φ' dead r1.2.2 r2.2.2 ∧
    (∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2) ∧
    BufRel φ' r1.2.1 r2.2.1 ∧ ¬ dead r1.1 ∧ n₀ ≤ r1.1.id ∧
    r1.2.2.isLive r1.1 = true ∧ hOpt.allocs.length ≤ r1.2.2.allocs.length ∧
    hOrig.allocs.length ≤ r2.2.2.allocs.length := by
  dsimp only
  set r1 := hOpt.alloc dims es st
  set r2 := hOrig.alloc dims es st
  set φ' : AllocId → Option AllocId := fun id => if id == r1.1 then some r2.1 else φ id
  have hSub : ∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2 := fun i1 i2 hφ => by
    have hlt := (hH.dom_lt i1 i2 hφ).1
    have hNe : i1 ≠ r1.1 := fun e => by rw [e] at hlt; simp [r1, Heap.alloc] at hlt
    simp [φ', hNe, hφ]
  have hGetSelf1 : r1.2.2.get? r1.1 = some (Alloc.empty dims es st) := by
    simp [r1, Heap.alloc, Heap.get?]
  have hGetSelf2 : r2.2.2.get? r2.1 = some (Alloc.empty dims es st) := by
    simp [r2, Heap.alloc, Heap.get?]
  have hHR : EarlyFreeHeapRel n₀ φ' dead r1.2.2 r2.2.2 := by
    refine ⟨by simp [r1, Heap.alloc]; have := hH.n0_le_opt; omega,
      by simp [r2, Heap.alloc]; have := hH.n0_le_orig; omega,
      hH.dead_ge, fun id hd => by simp [r1, Heap.alloc]; have := hH.dead_lt id hd; omega, ?_, ?_, ?_, ?_⟩
    · intro id hid
      have hNe : id ≠ r1.1 := fun e => by rw [e] at hid; simp [r1, Heap.alloc] at hid; have := hH.n0_le_opt; omega
      have hlt1 : id.id < hOpt.allocs.length := lt_of_lt_of_le hid hH.n0_le_opt
      have hlt2 : id.id < hOrig.allocs.length := lt_of_lt_of_le hid hH.n0_le_orig
      exact ⟨by simp [φ', hNe, (hH.init_fixed id hid).1], by
        rw [Heap.get?_alloc_old hOpt dims es st hlt1, Heap.get?_alloc_old hOrig dims es st hlt2]
        exact (hH.init_fixed id hid).2⟩
    · intro i1 i2 hφ; simp only [φ'] at hφ
      by_cases hEq : i1 = r1.1
      · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst hφ
        simp [r1, r2, Heap.alloc]
      · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hφ
        obtain ⟨h1, h2⟩ := hH.dom_lt i1 i2 hφ; simp [r1, r2, Heap.alloc]; omega
    · intro i1 j1 i2 h1 h2; simp only [φ'] at h1 h2
      by_cases hi : i1 = r1.1 <;> by_cases hj : j1 = r1.1
      · exact hi.trans hj.symm
      · simp only [hi, beq_self_eq_true, ↓reduceIte, Option.some.injEq, beq_false_of_ne hj, Bool.false_eq_true] at h1 h2
        subst h1; have := (hH.dom_lt j1 r2.1 h2).2; simp [r2, Heap.alloc] at this
      · simp only [hj, beq_self_eq_true, ↓reduceIte, Option.some.injEq, beq_false_of_ne hi, Bool.false_eq_true] at h1 h2
        subst h2; have := (hH.dom_lt i1 r2.1 h1).2; simp [r2, Heap.alloc] at this
      · simp only [beq_false_of_ne hi, beq_false_of_ne hj, Bool.false_eq_true, ↓reduceIte] at h1 h2
        exact hH.inj i1 j1 i2 h1 h2
    · intro i1 i2 a1 a2 hφ g1 g2; simp only [φ'] at hφ
      by_cases hEq : i1 = r1.1
      · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst hφ
        rw [hGetSelf1, Option.some.injEq] at g1; subst g1
        rw [hGetSelf2, Option.some.injEq] at g2; subst g2
        have hNd : ¬ dead r1.1 := fun hd => by have := hH.dead_lt _ hd; simp [r1, Heap.alloc] at this
        exact ⟨rfl, rfl, rfl, fun hd => absurd hd hNd, fun _ => ⟨rfl, fun _ => rfl⟩⟩
      · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hφ
        obtain ⟨h1, h2⟩ := hH.dom_lt i1 i2 hφ
        rw [Heap.get?_alloc_old hOpt dims es st h1] at g1
        rw [Heap.get?_alloc_old hOrig dims es st h2] at g2
        exact hH.alloc_rel i1 i2 a1 a2 hφ g1 g2
  refine ⟨hHR, hSub, ⟨rfl, rfl, rfl, by simp [r1, r2, Heap.alloc, BackingRel, φ']⟩,
    fun hd => by have := hH.dead_lt _ hd; simp [r1, Heap.alloc] at this,
    by simpa [r1, Heap.alloc] using hH.n0_le_opt,
    by unfold Heap.isLive; simp [hGetSelf1, Alloc.empty],
    by simp [r1, Heap.alloc], by simp [r2, Heap.alloc]⟩

theorem efHeapRel_readBuf {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {hOpt hOrig : Heap} (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    {b1 b2 : BufferVal} (hB : BufRel φ b1 b2)
    (hNd : ∀ id1, b1.backing = .alloc id1 → ¬ dead id1) (c : Coord) :
    hOpt.readBuf b1 c = hOrig.readBuf b2 c := by
  unfold Heap.readBuf; rw [bufRel_containsCoord hB]
  split; · rfl
  have hBk := hB.2.2.2
  cases hb1 : b1.backing <;> cases hb2 : b2.backing <;> simp [hb1, hb2, BackingRel] at hBk
  · rfl
  · rename_i id1 id2
    obtain ⟨hlt1, hlt2⟩ := hH.dom_lt id1 id2 hBk
    have g1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hlt1
    have g2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hlt2
    have hR := hH.alloc_rel id1 id2 _ _ hBk g1 g2
    obtain ⟨hAlEq, hCellsEq⟩ := hR.2.2.2.2 (hNd id1 hb1)
    simp only [g1, g2, BufferVal.toAllocCoord, hB.2.2.1]
    cases hAl1 : hOpt.allocs[id1.id].alive with
    | false => have hAl2 : hOrig.allocs[id2.id].alive = false := hAlEq.symm.trans hAl1; simp [hAl2]
    | true => have hAl2 : hOrig.allocs[id2.id].alive = true := hAlEq.symm.trans hAl1; simp [hAl2, Alloc.read, hR.1, hCellsEq hAl1]
  · subst hBk; simp [BufferVal.toAllocCoord, hB.2.2.1]

theorem efHeapRel_readMathBuf {n₀ : Nat} {φ : AllocId → Option AllocId}
    {dead : AllocId → Prop} {hOpt hOrig : Heap} (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    {b1 b2 : BufferVal} (hB : BufRel φ b1 b2)
    (hNd : ∀ id1, b1.backing = .alloc id1 → ¬ dead id1) :
    readMathBuf hOpt b1 = readMathBuf hOrig b2 := by
  unfold readMathBuf; congr 1
  · simp [BufferVal.rank, hB.2.1]
  · exact hB.1
  · exact hB.2.1
  · funext c; exact efHeapRel_readBuf hH hB hNd c

theorem efHeapRel_writeBuf {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {hOpt hOrig hOrig' : Heap} (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    {b1 b2 : BufferVal} (hB : BufRel φ b1 b2)
    (hNd : ∀ id1, b1.backing = .alloc id1 → ¬ dead id1) (c : Coord) (v : Val)
    (hW2 : hOrig.writeBuf b2 c v = some hOrig') :
    ∃ hOpt', hOpt.writeBuf b1 c v = some hOpt' ∧ EarlyFreeHeapRel n₀ φ dead hOpt' hOrig' ∧
      hOpt'.allocs.length = hOpt.allocs.length ∧ hOrig'.allocs.length = hOrig.allocs.length := by
  unfold Heap.writeBuf at hW2 ⊢; rw [bufRel_containsCoord hB]
  split at hW2
  · cases hW2
  · rename_i hNot; simp only [hNot]
    have hBk := hB.2.2.2
    cases hb1 : b1.backing <;> cases hb2 : b2.backing <;> simp [hb1, hb2, BackingRel] at hBk hW2
    rename_i id1 id2
    obtain ⟨hlt1, hlt2⟩ := hH.dom_lt id1 id2 hBk
    have g1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hlt1
    have g2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hlt2
    have hR := hH.alloc_rel id1 id2 _ _ hBk g1 g2
    obtain ⟨hAlEq, hCellsEq⟩ := hR.2.2.2.2 (hNd id1 hb1)
    rw [g2] at hW2; dsimp only at hW2
    split at hW2; swap; · cases hW2
    rename_i hAl2; simp only [Option.some.injEq] at hW2; subst hW2
    have hAl1 : hOpt.allocs[id1.id].alive = true := hAlEq.trans hAl2
    refine ⟨⟨hOpt.allocs.set id1.id (hOpt.allocs[id1.id].write (b1.toAllocCoord c) v)⟩,
      by simp [g1, hAl1], ?_, by simp, by simp⟩
    have hCEq : b1.toAllocCoord c = b2.toAllocCoord c := by simp [BufferVal.toAllocCoord, hB.2.2.1]
    have hWrEq : hOpt.allocs[id1.id].write (b1.toAllocCoord c) v =
        hOrig.allocs[id2.id].write (b2.toAllocCoord c) v := by
      have hAEq : hOpt.allocs[id1.id] = hOrig.allocs[id2.id] := by
        cases ha1 : hOpt.allocs[id1.id]; cases ha2 : hOrig.allocs[id2.id]
        simp only [ha1, ha2] at hR hAlEq hCellsEq hAl1
        have hc := hCellsEq hAl1; subst hc
        rcases hR with ⟨rfl, rfl, rfl, _⟩; subst hAlEq; rfl
      rw [hAEq, hCEq]
    refine ⟨by simpa using hH.n0_le_opt, by simpa using hH.n0_le_orig, hH.dead_ge,
      fun id hd => by simpa using hH.dead_lt id hd, ?_,
      fun i1 i2 h => by simpa using hH.dom_lt i1 i2 h, hH.inj, ?_⟩
    · intro id hid
      refine ⟨(hH.init_fixed id hid).1, ?_⟩
      by_cases hEq : id = id1
      · subst hEq; have h2Eq := Option.some.inj (hBk.symm.trans (hH.init_fixed id hid).1); subst h2Eq
        unfold Heap.get?; dsimp only
        rw [List.getElem?_set_self hlt1, List.getElem?_set_self hlt2, hWrEq]
      · have hNe1 : id1.id ≠ id.id := fun e => hEq (by cases id; cases id1; simp at e; subst e; rfl)
        have hNe2 : id2.id ≠ id.id := fun e => by
          have hEq2 : id2 = id := by cases id; cases id2; simp at e; subst e; rfl
          exact hEq (hH.inj id id1 id (hH.init_fixed id hid).1 (hEq2 ▸ hBk))
        unfold Heap.get?; dsimp only
        rw [List.getElem?_set_ne hNe1, List.getElem?_set_ne hNe2]; exact (hH.init_fixed id hid).2
    · intro i1 i2 a1 a2 hφ g1' g2'
      by_cases hEq : i1 = id1
      · subst hEq; cases Option.some.inj (hBk.symm.trans hφ)
        unfold Heap.get? at g1' g2'; dsimp only at g1' g2'
        rw [List.getElem?_set_self hlt1, Option.some.injEq] at g1'; subst g1'
        rw [List.getElem?_set_self hlt2, Option.some.injEq] at g2'; subst g2'
        rw [hWrEq]; exact ⟨rfl, rfl, rfl, fun hd => absurd hd (hNd i1 hb1), fun _ => ⟨rfl, fun _ => rfl⟩⟩
      · have hNe1 : id1.id ≠ i1.id := fun e => hEq (by cases i1; cases id1; simp at e; subst e; rfl)
        have hNe2 : id2.id ≠ i2.id := fun e => by
          have hEq2 : id2 = i2 := by cases i2; cases id2; simp at e; subst e; rfl
          exact hEq (hH.inj i1 id1 i2 hφ (hEq2 ▸ hBk))
        unfold Heap.get? at g1' g2'; dsimp only at g1' g2'
        rw [List.getElem?_set_ne hNe1] at g1'; rw [List.getElem?_set_ne hNe2] at g2'
        exact hH.alloc_rel i1 i2 a1 a2 hφ g1' g2'

/-! ### Section 2: Copy, Call, and Semaphore Step Transport -/

private def efCopyCoordStep (src dst : BufferVal) (pad? : Option BufferVal)
    (cSrc c : Coord) (st : RuntimeState) : Except EvalError RuntimeState :=
  if !src.isNull && src.containsCoord cSrc then
    match st.heap.readBuf src cSrc with
    | some v => match st.heap.writeBuf dst c v with | some h' => .ok { st with heap := h' } | none => .error .outOfBounds
    | none => .error .outOfBounds
  else
    match pad? with
    | some pb =>
      if !pb.isNull && pb.containsCoord c then
        match st.heap.readBuf pb c with
        | some v => match st.heap.writeBuf dst c v with | some h' => .ok { st with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else .error .outOfBounds
    | none => .ok st

theorem ef_copy_complete {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {I : BufPtr → Prop} {fnEnv : PureExprEnv} {eOpt eOrig : Env}
    {srcOpt srcOrig dstOpt dstOrig : BufferVal} {padOpt? padOrig? : Option BufferVal}
    {srcX : List Expr} {dstX : List Var} {stOpt stOrig stOrig' : RuntimeState}
    (hP : isPureExprList srcX = true)
    (hSt : EfCompState n₀ φ dead I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
    (hSrc : BufRel φ srcOpt srcOrig) (hSrcNd : ∀ id1, srcOpt.backing = .alloc id1 → ¬ dead id1)
    (hDst : BufRel φ dstOpt dstOrig) (hDstNd : ∀ id1, dstOpt.backing = .alloc id1 → ¬ dead id1)
    (hPad : match padOpt?, padOrig? with
      | none, none => True
      | some p1, some p2 => BufRel φ p1 p2 ∧ ∀ id1, p1.backing = .alloc id1 → ¬ dead id1
      | _, _ => False)
    (hCopy : execCopyStmt fnEnv (fun _ => true) eOrig stOrig srcOrig srcX dstOrig dstX padOrig? = .ok stOrig') :
    ∃ stOpt', execCopyStmt fnEnv (fun _ => true) eOpt stOpt srcOpt srcX dstOpt dstX padOpt? = .ok stOpt' ∧
      EfCompState n₀ φ dead I stOpt' stOrig' ∧
      stOpt.heap.allocs.length ≤ stOpt'.heap.allocs.length ∧
      stOrig.heap.allocs.length ≤ stOrig'.heap.allocs.length := by
  unfold execCopyStmt at hCopy ⊢
  rw [bufRel_isNull hDst, bufRel_isEmpty hDst]
  split at hCopy
  · rename_i hTriv; simp only [hTriv, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hCopy ⊢
    subst hCopy; exact ⟨stOpt, rfl, hSt, le_rfl, le_rfl⟩
  · rename_i hNT; simp only [hNT]
    have hDomEq : dstOpt.domain = dstOrig.domain := by simp [BufferVal.domain, hDst.2.1]
    rw [hDomEq]
    suffices ∀ (cs : List Coord) (s1 s2 s2' : RuntimeState), EfCompState n₀ φ dead I s1 s2 →
        cs.foldlM (fun curSt c => do
          let (cSrc, st₁) ← evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOrig dstX c) curSt srcX
          efCopyCoordStep srcOrig dstOrig padOrig? cSrc c st₁) s2 = .ok s2' →
        ∃ s1', cs.foldlM (fun curSt c => do
          let (cSrc, st₁) ← evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOpt dstX c) curSt srcX
          efCopyCoordStep srcOpt dstOpt padOpt? cSrc c st₁) s1 = .ok s1' ∧ EfCompState n₀ φ dead I s1' s2' ∧
          s1.heap.allocs.length ≤ s1'.heap.allocs.length ∧ s2.heap.allocs.length ≤ s2'.heap.allocs.length from
      this (Box.allCoords dstOrig.domain) stOpt stOrig stOrig' hSt hCopy
    intro cs; induction cs with
    | nil =>
      intro s1 s2 s2' hS h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
      subst s2'; exact ⟨s1, rfl, hS, le_rfl, le_rfl⟩
    | cons c rest ih =>
      intro s1 s2 s2' hS h; simp only [List.foldlM_cons, bind, Except.bind] at h ⊢
      have hVC : EnvValRel φ (bindOutputCoords eOpt dstX c) (bindOutputCoords eOrig dstX c) := by
        clear h ih
        suffices ∀ (xs : List Var) (k : Nat) (a b : Env), EnvValRel φ a b →
            EnvValRel φ (xs.zipIdx k |>.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a)
                        (xs.zipIdx k |>.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) b) from this dstX 0 eOpt eOrig hV
        intro xs; induction xs with
        | nil => intros; exact ‹_›
        | cons x xs ihx =>
          intro k a b hab; simp only [List.zipIdx_cons, List.foldl_cons]
          exact ihx _ _ _ (fun w => by
            by_cases hEq : w = x
            · subst hEq; simp [Env.set, ValRel]
            · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]; exact hab w)
      cases hSc : evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOrig dstX c) s2 srcX with
      | error _ => rw [hSc] at h; cases h
      | ok qs =>
        rcases qs with ⟨cSrc, sMid⟩; rw [hSc] at h; dsimp only at h
        obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b srcX hP) hSc
        have hSc1 : evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOpt dstX c) s1 srcX = .ok (cSrc, s1) := by
          have hR := evalIntExprList_rel fnEnv (fun _ => true) srcX (bindOutputCoords eOpt dstX c) (bindOutputCoords eOrig dstX c) s1 s2 hP hVC
          rw [hSc] at hR; cases h1 : evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOpt dstX c) s1 srcX with
          | error _ => rw [h1] at hR; cases hR
          | ok p => rw [h1] at hR; rcases hR with ⟨rfl, rfl, _⟩; rfl
        rw [hSc1]; dsimp only
        have hWr : ∀ {r1 r2 : BufferVal} (cR : Coord), BufRel φ r1 r2 → (∀ id1, r1.backing = .alloc id1 → ¬ dead id1) →
            ∀ {s2M}, (match s2.heap.readBuf r2 cR with
              | some v => match s2.heap.writeBuf dstOrig c v with | some h' => Except.ok { s2 with heap := h' } | none => Except.error EvalError.outOfBounds
              | none => Except.error EvalError.outOfBounds) = Except.ok s2M →
            ∃ s1M, (match s1.heap.readBuf r1 cR with
              | some v => match s1.heap.writeBuf dstOpt c v with | some h' => Except.ok { s1 with heap := h' } | none => Except.error EvalError.outOfBounds
              | none => Except.error EvalError.outOfBounds) = Except.ok s1M ∧
              EfCompState n₀ φ dead I s1M s2M ∧ s1.heap.allocs.length ≤ s1M.heap.allocs.length ∧ s2.heap.allocs.length ≤ s2M.heap.allocs.length := by
          intro r1 r2 cR hR hRNd s2M hW
          rw [efHeapRel_readBuf hS.heap_rel hR hRNd cR]
          cases hRd : s2.heap.readBuf r2 cR with
          | none => rw [hRd] at hW; cases hW
          | some v =>
            rw [hRd] at hW; dsimp only at hW ⊢
            cases hW2 : s2.heap.writeBuf dstOrig c v with
            | none => rw [hW2] at hW; cases hW
            | some h2' =>
              rw [hW2, Except.ok.injEq] at hW; subst hW
              obtain ⟨h1', hW1, hH', hL1, hL2⟩ := efHeapRel_writeBuf hS.heap_rel hDst hDstNd c v hW2
              exact ⟨{ s1 with heap := h1' }, by rw [hW1],
                ⟨hH', hS.sems_rel, initSemsLt_mono (Nat.le_of_eq hL2.symm) hS.init_lt, hS.trace_eq, hS.token_eq⟩,
                Nat.le_of_eq hL1.symm, Nat.le_of_eq hL2.symm⟩
        have hStepEq : ∀ {s2M}, efCopyCoordStep srcOrig dstOrig padOrig? cSrc c s2 = .ok s2M →
            ∃ s1M, efCopyCoordStep srcOpt dstOpt padOpt? cSrc c s1 = .ok s1M ∧
              EfCompState n₀ φ dead I s1M s2M ∧ s1.heap.allocs.length ≤ s1M.heap.allocs.length ∧ s2.heap.allocs.length ≤ s2M.heap.allocs.length := by
          intro s2M hStep; unfold efCopyCoordStep at hStep ⊢
          rw [bufRel_isNull hSrc, bufRel_containsCoord hSrc]
          by_cases hIn : (!srcOrig.isNull && srcOrig.containsCoord cSrc) = true
          · simp only [hIn, ↓reduceIte] at hStep ⊢; exact hWr cSrc hSrc hSrcNd hStep
          · simp only [hIn, Bool.false_eq_true, ↓reduceIte] at hStep ⊢
            cases padOpt? with
            | none => cases padOrig? with | none => simp only [Except.ok.injEq] at hStep; subst s2M; exact ⟨s1, rfl, hS, le_rfl, le_rfl⟩ | some _ => cases hPad
            | some p1 => cases padOrig? with
              | none => cases hPad
              | some p2 =>
                dsimp only at hStep ⊢; rw [bufRel_isNull hPad.1, bufRel_containsCoord hPad.1]
                by_cases hInP : (!p2.isNull && p2.containsCoord c) = true
                · simp only [hInP, ↓reduceIte] at hStep ⊢; exact hWr c hPad.1 hPad.2 hStep
                · simp only [hInP, Bool.false_eq_true, ↓reduceIte] at hStep; cases hStep
        cases hCur : efCopyCoordStep srcOrig dstOrig padOrig? cSrc c s2 with
        | error _ => rw [hCur] at h; cases h
        | ok s2M =>
          rw [hCur] at h; dsimp only at h
          obtain ⟨s1M, hCur1, hSM, hL1a, hL2a⟩ := hStepEq hCur
          rw [hCur1]; dsimp only
          obtain ⟨s1', hR, hSF, hL1b, hL2b⟩ := ih s1M s2M s2' hSM h
          exact ⟨s1', hR, hSF, le_trans hL1a hL1b, le_trans hL2a hL2b⟩

private theorem allocId?_eq_some_backing {ob : BufferVal} {id : AllocId}
    (h : ob.allocId? = some id) : ob.backing = .alloc id := by
  cases hb : ob.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, hb] at h ⊢; exact h

private theorem isNull_false_of_alloc {ob : BufferVal} {id : AllocId}
    (h : ob.backing = .alloc id) : ob.isNull = false := by
  simp [BufferVal.isNull, BufBacking.isNone, h]

section EfCallHelpers
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
variable {hOpt hOrig : Heap}

private theorem callbackPost_len_le {opSpec : OpSpec} {inBs bs : List BufferVal}
    {scalars : List Int} {h h' : Heap}
    (hP : CallbackPost opSpec inBs bs scalars h h') : h.allocs.length ≤ h'.allocs.length := by
  by_cases hZ : h.allocs.length = 0; · omega
  have hLt : h.allocs.length - 1 < h.allocs.length := by omega
  have hG : h.get? ⟨h.allocs.length - 1⟩ = some h.allocs[h.allocs.length - 1] := List.getElem?_eq_getElem hLt
  by_cases hMem : (⟨h.allocs.length - 1⟩ : AllocId) ∈ bs.filterMap BufferVal.allocId?
  · obtain ⟨ob, hOb, hBk⟩ := List.mem_filterMap.mp hMem
    obtain ⟨_, hG', _⟩ := hP.2.1 ob _ _ hOb (allocId?_eq_some_backing hBk) hG
    unfold Heap.get? at hG'; have := (List.getElem?_eq_some_iff.mp hG').1; dsimp only at this; omega
  · have hG' := hP.2.2 _ _ hMem hG; unfold Heap.get? at hG'; have := (List.getElem?_eq_some_iff.mp hG').1; dsimp only at this; omega

private theorem ef_call_validCallArgs {f : Func} {attrs : CallAttrs}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal}
    (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    (hValOrig : ValidCallArgs f attrs inBufsOrig outBufsOrig hOrig)
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 → BufRel φ b1 b2)
    (hInNd : ∀ b ∈ inBufsOpt, ∀ id1, b.backing = .alloc id1 → ¬ dead id1)
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φ b1 b2)
    (hOutNd : ∀ b ∈ outBufsOpt, ∀ id1, b.backing = .alloc id1 → ¬ dead id1) :
    ValidCallArgs f attrs inBufsOpt outBufsOpt hOpt := by
  have hLiveOfRel : ∀ (bs1 bs2 : List BufferVal), bs1.length = bs2.length →
      (∀ (i : Nat) b1 b2, bs1[i]? = some b1 → bs2[i]? = some b2 → BufRel φ b1 b2) →
      (∀ b ∈ bs1, ∀ id1, b.backing = .alloc id1 → ¬ dead id1) →
      (∀ b ∈ bs2, ∀ id2, b.backing = .alloc id2 → hOrig.isLive id2 = true) →
      ∀ b ∈ bs1, ∀ id1, b.backing = .alloc id1 → hOpt.isLive id1 = true := fun bs1 bs2 hL hR hNd hLv b hb id1 hBk1 => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hb; have hi' := hL ▸ hi
    have hBr := hR i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')
    have hB := hBr.2.2.2; cases hBk2 : bs2[i].backing <;> simp [hBk1, hBk2, BackingRel] at hB
    rename_i id2
    rw [efHeapRel_isLive hH hB (hNd _ (List.getElem_mem hi) id1 hBk1)]
    exact hLv _ (List.getElem_mem hi') id2 hBk2
  rcases hValOrig with ⟨hIL, hOL, hInL, hOutL, hNSA, hOutDisj, hInOut⟩
  refine ⟨hInLen.trans hIL, hOutLen.trans hOL, hLiveOfRel _ _ hInLen hInRel hInNd hInL,
    hLiveOfRel _ _ hOutLen hOutRel hOutNd hOutL, ?_, ?_, ?_⟩
  · intro b hb; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb; have hj' := hOutLen ▸ hj
    simpa [NonSelfAliased, (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.1] using hNSA _ (List.getElem_mem hj')
  · intro j1 j2 o1 o2 id1 hne hj1 hj2 hNe1 hNe2 hBk1 hBk2
    have hlt1 : j1 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
    have hlt2 : j2 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj2).1
    have hB1 := hOutRel j1 _ _ hj1 (List.getElem?_eq_getElem hlt1); have hB2 := hOutRel j2 _ _ hj2 (List.getElem?_eq_getElem hlt2)
    have hb1 := hB1.2.2.2; have hb2 := hB2.2.2.2
    cases h1 : outBufsOrig[j1].backing <;> simp [hBk1, h1, BackingRel] at hb1
    cases h2 : outBufsOrig[j2].backing <;> simp [hBk2, h2, BackingRel] at hb2
    cases Option.some.inj (hb1.symm.trans hb2)
    exact hOutDisj j1 j2 _ _ _ hne (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
      ((bufRel_isEmpty hB1).symm.trans hNe1) ((bufRel_isEmpty hB2).symm.trans hNe2) h1 h2
  · intro i j ib ob id1 hi hj hNeI hNeO hBkI hBkO
    have hlt1 : i < inBufsOrig.length := hInLen ▸ (List.getElem?_eq_some_iff.mp hi).1
    have hlt2 : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj).1
    have hB1 := hInRel i _ _ hi (List.getElem?_eq_getElem hlt1); have hB2 := hOutRel j _ _ hj (List.getElem?_eq_getElem hlt2)
    have hb1 := hB1.2.2.2; have hb2 := hB2.2.2.2
    cases h1 : inBufsOrig[i].backing <;> simp [hBkI, h1, BackingRel] at hb1
    cases h2 : outBufsOrig[j].backing <;> simp [hBkO, h2, BackingRel] at hb2
    cases Option.some.inj (hb1.symm.trans hb2)
    exact hInOut i j _ _ _ (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
      ((bufRel_isEmpty hB1).symm.trans hNeI) ((bufRel_isEmpty hB2).symm.trans hNeO) h1 h2

private theorem ef_call_init_fixed {f : Func} {attrs : CallAttrs} {opSpec : OpSpec}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {scalars : List Int} {hOpt' hOrig' : Heap}
    (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    (hValOpt : ValidCallArgs f attrs inBufsOpt outBufsOpt hOpt)
    (hPostOpt : CallbackPost opSpec inBufsOpt outBufsOpt scalars hOpt hOpt')
    (hPostOrig : CallbackPost opSpec inBufsOrig outBufsOrig scalars hOrig hOrig')
    (hL1 : hOpt.allocs.length ≤ hOpt'.allocs.length) (hL2 : hOrig.allocs.length ≤ hOrig'.allocs.length)
    (hMemIff : ∀ i1 i2, φ i1 = some i2 → (i1 ∈ outBufsOpt.filterMap BufferVal.allocId? ↔ i2 ∈ outBufsOrig.filterMap BufferVal.allocId?))
    (hAllocRel' : ∀ i1 i2 a1' a2', φ i1 = some i2 → hOpt'.get? i1 = some a1' → hOrig'.get? i2 = some a2' →
      a1'.dims = a2'.dims ∧ a1'.elemSize = a2'.elemSize ∧ a1'.storage = a2'.storage ∧
      (dead i1 → a1'.alive = false) ∧ (¬ dead i1 → a1'.alive = a2'.alive ∧ (a1'.alive = true → a1'.cells = a2'.cells))) :
    ∀ id : AllocId, id.id < n₀ → φ id = some id ∧ hOpt'.get? id = hOrig'.get? id := by
  intro id hid
  refine ⟨(hH.init_fixed id hid).1, ?_⟩
  have hlt1 := lt_of_lt_of_le hid (le_trans hH.n0_le_opt hL1)
  have hlt2 := lt_of_lt_of_le hid (le_trans hH.n0_le_orig hL2)
  have g1' : hOpt'.get? id = some hOpt'.allocs[id.id] := List.getElem?_eq_getElem hlt1
  have g2' : hOrig'.get? id = some hOrig'.allocs[id.id] := List.getElem?_eq_getElem hlt2
  have hR := hAllocRel' id id _ _ (hH.init_fixed id hid).1 g1' g2'
  have hNd : ¬ dead id := fun hd => by have := hH.dead_ge id hd; omega
  obtain ⟨hAlEq, hCellsEq⟩ := hR.2.2.2.2 hNd
  rw [g1', g2', Option.some.injEq]
  by_cases hAl : hOpt'.allocs[id.id].alive = true
  · cases ha1 : hOpt'.allocs[id.id]; cases ha2 : hOrig'.allocs[id.id]
    simp only [ha1, ha2] at hR hAlEq hCellsEq hAl
    have hc := hCellsEq hAl; subst hc; rcases hR with ⟨rfl, rfl, rfl, _⟩; subst hAlEq; rfl
  · have hF1 : hOpt'.allocs[id.id].alive = false := Bool.eq_false_iff.mpr hAl
    have hLt10 : id.id < hOpt.allocs.length := lt_of_lt_of_le hid hH.n0_le_opt
    have hLt20 : id.id < hOrig.allocs.length := lt_of_lt_of_le hid hH.n0_le_orig
    have hG10 : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem hLt10
    have hG20 : hOrig.get? id = some hOrig.allocs[id.id] := List.getElem?_eq_getElem hLt20
    have hNotMem : id ∉ outBufsOpt.filterMap BufferVal.allocId? := by
      intro hm; obtain ⟨ob, hOb, hBk⟩ := List.mem_filterMap.mp hm
      have hBk' := allocId?_eq_some_backing hBk
      have hLv := hValOpt.2.2.2.1 ob hOb id hBk'
      obtain ⟨a', hg', _, _, _, hAl', _⟩ := hPostOpt.2.1 ob id _ hOb hBk' hG10
      rw [g1', Option.some.injEq] at hg'; subst hg'
      unfold Heap.isLive at hLv; simp [hG10] at hLv
      rw [hAl', hLv] at hF1; cases hF1
    have hNotMem2 := mt (hMemIff id id (hH.init_fixed id hid).1).mpr hNotMem
    have hg10 := hPostOpt.2.2 id _ hNotMem hG10
    have hg20 := hPostOrig.2.2 id _ hNotMem2 hG20
    have hInitEq := (hH.init_fixed id hid).2
    rw [hG10, hG20, Option.some.injEq] at hInitEq
    rw [g1', Option.some.injEq] at hg10; rw [g2', Option.some.injEq] at hg20
    rw [hg10, hg20, hInitEq]

end EfCallHelpers

theorem ef_call_complete {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {opId : OpId} {cbV : RuntimeCallback} {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal}
    {scalars : List Int} {hOpt hOrig hOrig' : Heap}
    (hRef : rtEnv.Refines opEnv spec) (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig)
    (hOpV : (rtEnvValid opEnv spec rtEnv).ops opId = some cbV)
    (hCbOrig : cbV inBufsOrig outBufsOrig scalars hOrig = .ok hOrig')
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 → BufRel φ b1 b2)
    (hInNd : ∀ b ∈ inBufsOpt, ∀ id1, b.backing = .alloc id1 → ¬ dead id1)
    (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φ b1 b2)
    (hOutNd : ∀ b ∈ outBufsOpt, ∀ id1, b.backing = .alloc id1 → ¬ dead id1) :
    ∃ cb hOpt', rtEnv.ops opId = some cb ∧ cb inBufsOpt outBufsOpt scalars hOpt = .ok hOpt' ∧
      EarlyFreeHeapRel n₀ φ dead hOpt' hOrig' ∧
      hOpt.allocs.length ≤ hOpt'.allocs.length ∧ hOrig.allocs.length ≤ hOrig'.allocs.length := by
  obtain ⟨cb, hOpRt, hCbOrigRt, f, hf, se, attrs, opSpec, hKind, hOpSpec, hValOrig, hDefOrig⟩ :=
    rtEnvValid_call_ok_spec hOpV hCbOrig
  obtain ⟨opSpec', cb', hOpSpec', hOpRt', hMatch, hTotal, _, _⟩ := hRef.ops_refine f hf opId se attrs hKind
  rw [hOpSpec, Option.some.injEq] at hOpSpec'; subst hOpSpec'
  rw [hOpRt, Option.some.injEq] at hOpRt'; subst hOpRt'
  have hInMathEq : inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig) := by
    apply List.ext_getElem?; intro i; simp only [List.getElem?_map]
    by_cases hi : i < inBufsOpt.length
    · have hi' : i < inBufsOrig.length := hInLen ▸ hi
      rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi']; simp only [Option.map_some, Option.some.injEq]
      exact efHeapRel_readMathBuf hH (hInRel i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi'))
        (hInNd _ (List.getElem_mem hi))
    · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]; rfl
  have hValOpt := ef_call_validCallArgs hH hValOrig hInLen hInRel hInNd hOutLen hOutRel hOutNd
  have hDefOpt : ∀ (j : Nat) (ob : BufferVal), outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome := fun j ob1 hj1 hNull1 hNe1 c hC1 => by
    rw [hInMathEq]; have hj' : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
    have hB := hOutRel j _ _ hj1 (List.getElem?_eq_getElem hj')
    exact hDefOrig j _ (List.getElem?_eq_getElem hj') ((bufRel_isNull hB).symm.trans hNull1)
      ((bufRel_isEmpty hB).symm.trans hNe1) c ((bufRel_ContainsCoord_iff hB c).mp hC1)
  obtain ⟨hOpt', hCbOpt⟩ := hTotal inBufsOpt outBufsOpt scalars hOpt hValOpt hDefOpt
  have hPostOpt := hMatch inBufsOpt outBufsOpt scalars hOpt hOpt' hCbOpt
  have hPostOrig := hMatch inBufsOrig outBufsOrig scalars hOrig hOrig' hCbOrigRt
  have hL1 := callbackPost_len_le hPostOpt; have hL2 := callbackPost_len_le hPostOrig
  have hMemIff : ∀ i1 i2, φ i1 = some i2 → (i1 ∈ outBufsOpt.filterMap BufferVal.allocId? ↔ i2 ∈ outBufsOrig.filterMap BufferVal.allocId?) := by
    intro i1 i2 hφ; constructor <;> intro hm
    · obtain ⟨o1, ho1, hbk1⟩ := List.mem_filterMap.mp hm; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem ho1
      have hj' : j < outBufsOrig.length := hOutLen ▸ hj
      have hb1 := allocId?_eq_some_backing hbk1
      have hB := (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.2.2
      cases hb2 : outBufsOrig[j].backing <;> simp [hb1, hb2, BackingRel] at hB
      cases Option.some.inj (hφ.symm.trans hB)
      exact List.mem_filterMap.mpr ⟨outBufsOrig[j], List.getElem_mem hj', by simp [BufferVal.allocId?, BufBacking.allocId?, hb2]⟩
    · obtain ⟨o2, ho2, hbk2⟩ := List.mem_filterMap.mp hm; obtain ⟨j, hj', rfl⟩ := List.getElem_of_mem ho2
      have hj : j < outBufsOpt.length := hOutLen.symm ▸ hj'
      have hb2 := allocId?_eq_some_backing hbk2
      have hB := (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.2.2
      cases hb1 : outBufsOpt[j].backing <;> simp [hb1, hb2, BackingRel] at hB
      have := hH.inj _ _ _ hB hφ; subst this
      exact List.mem_filterMap.mpr ⟨outBufsOpt[j], List.getElem_mem hj, by simp [BufferVal.allocId?, BufBacking.allocId?, hb1]⟩
  have hAllocRel' : ∀ i1 i2 a1' a2', φ i1 = some i2 → hOpt'.get? i1 = some a1' → hOrig'.get? i2 = some a2' →
      a1'.dims = a2'.dims ∧ a1'.elemSize = a2'.elemSize ∧ a1'.storage = a2'.storage ∧
      (dead i1 → a1'.alive = false) ∧ (¬ dead i1 → a1'.alive = a2'.alive ∧ (a1'.alive = true → a1'.cells = a2'.cells)) := by
    intro i1 i2 a1' a2' hφ g1' g2'
    obtain ⟨hlt1, hlt2⟩ := hH.dom_lt i1 i2 hφ
    have g1 : hOpt.get? i1 = some hOpt.allocs[i1.id] := List.getElem?_eq_getElem hlt1
    have g2 : hOrig.get? i2 = some hOrig.allocs[i2.id] := List.getElem?_eq_getElem hlt2
    have hOld := hH.alloc_rel i1 i2 _ _ hφ g1 g2
    by_cases hMem1 : i1 ∈ outBufsOpt.filterMap BufferVal.allocId?
    · have hMem2 := (hMemIff i1 i2 hφ).mp hMem1
      obtain ⟨o1, ho1, hbk1⟩ := List.mem_filterMap.mp hMem1; obtain ⟨o2, ho2, hbk2⟩ := List.mem_filterMap.mp hMem2
      have hBk1 := allocId?_eq_some_backing hbk1; have hBk2 := allocId?_eq_some_backing hbk2
      have hNd1 : ¬ dead i1 := hOutNd o1 ho1 i1 hBk1
      obtain ⟨a1p, hg1p, hD1, hE1, hS1, hA1, hOut1⟩ := hPostOpt.2.1 o1 i1 _ ho1 hBk1 g1
      obtain ⟨a2p, hg2p, hD2, hE2, hS2, hA2, hOut2⟩ := hPostOrig.2.1 o2 i2 _ ho2 hBk2 g2
      rw [g1', Option.some.injEq] at hg1p; subst hg1p; rw [g2', Option.some.injEq] at hg2p; subst hg2p
      obtain ⟨hAlOld, hCellsOld⟩ := hOld.2.2.2.2 hNd1
      refine ⟨hD1.trans (hOld.1.trans hD2.symm), hE1.trans (hOld.2.1.trans hE2.symm),
        hS1.trans (hOld.2.2.1.trans hS2.symm), fun hd => absurd hd hNd1, fun _ => ⟨hA1.trans (hAlOld.trans hA2.symm), fun hAl1' => ?_⟩⟩
      have hAl1 : hOpt.allocs[i1.id].alive = true := hA1.symm.trans hAl1'
      have hAl2' : a2'.alive = true := hA2.trans (hAlOld.symm.trans hAl1)
      funext key
      by_cases hWr : CellInWrittenRegion outBufsOpt i1 hOpt.allocs[i1.id].dims key
      · obtain ⟨ob1, hOb1, hObBk1, hNe1, c, hC1, rfl⟩ := hWr
        obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hOb1; have hj' : j < outBufsOrig.length := hOutLen ▸ hj
        have hBr := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
        have hObBk2 : outBufsOrig[j].backing = .alloc i2 := by
          have hb := hBr.2.2.2; cases h2 : outBufsOrig[j].backing <;> simp [hObBk1, h2, BackingRel] at hb
          rw [Option.some.inj (hφ.symm.trans hb)]
        have hNull1 := isNull_false_of_alloc hObBk1; have hNull2 := isNull_false_of_alloc hObBk2
        have hR1 := hPostOpt.1 j _ (List.getElem?_eq_getElem hj) hNull1 hNe1 c hC1
        have hR2 := hPostOrig.1 j _ (List.getElem?_eq_getElem hj') hNull2 ((bufRel_isEmpty hBr).symm.trans hNe1) c ((bufRel_ContainsCoord_iff hBr c).mp hC1)
        have hEq := hR1.trans (hInMathEq ▸ hR2.symm)
        have hCont1 : outBufsOpt[j].containsCoord c = true := (containsCoord_iff _ _).mpr hC1
        have hCont2 : outBufsOrig[j].containsCoord c = true := (bufRel_containsCoord hBr c).symm.trans hCont1
        simp only [Heap.readBuf, hCont1, hCont2, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
          hObBk1, hObBk2, g1', g2', hAl1', hAl2', Alloc.read, BufferVal.toAllocCoord, hBr.2.2.1] at hEq
        simpa [BufferVal.toAllocCoord, hBr.2.2.1, hD1, hD2, hOld.1] using hEq
      · have hNotWr2 : ¬ CellInWrittenRegion outBufsOrig i2 hOrig.allocs[i2.id].dims key := by
          intro ⟨ob2, hOb2, hObBk2, hNe2, c, hC2, hKey⟩
          obtain ⟨j, hj', rfl⟩ := List.getElem_of_mem hOb2; have hj : j < outBufsOpt.length := hOutLen.symm ▸ hj'
          have hBr := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')
          have hObBk1 : outBufsOpt[j].backing = .alloc i1 := by
            have hb := hBr.2.2.2; cases h1 : outBufsOpt[j].backing <;> simp [hObBk2, h1, BackingRel] at hb
            rw [hH.inj _ _ _ hb hφ]
          exact hWr ⟨outBufsOpt[j], List.getElem_mem hj, hObBk1, (bufRel_isEmpty hBr).trans hNe2, c,
            (bufRel_ContainsCoord_iff hBr c).mpr hC2, by simpa [hOld.1, BufferVal.toAllocCoord, hBr.2.2.1] using hKey⟩
        rw [hOut1 key hWr, hOut2 key hNotWr2, hCellsOld hAl1]
    · have hNotMem2 : i2 ∉ outBufsOrig.filterMap BufferVal.allocId? := mt (hMemIff i1 i2 hφ).mpr hMem1
      have hg1p := hPostOpt.2.2 i1 _ hMem1 g1; have hg2p := hPostOrig.2.2 i2 _ hNotMem2 g2
      rw [g1', Option.some.injEq] at hg1p; subst hg1p; rw [g2', Option.some.injEq] at hg2p; subst hg2p; exact hOld
  exact ⟨cb, hOpt', hOpRt, hCbOpt, ⟨le_trans hH.n0_le_opt hL1, le_trans hH.n0_le_orig hL2, hH.dead_ge,
    fun id hd => lt_of_lt_of_le (hH.dead_lt id hd) hL1,
    ef_call_init_fixed hH hValOpt hPostOpt hPostOrig hL1 hL2 hMemIff hAllocRel',
    fun i1 i2 hφ => let ⟨h1, h2⟩ := hH.dom_lt i1 i2 hφ; ⟨lt_of_lt_of_le h1 hL1, lt_of_lt_of_le h2 hL2⟩,
    hH.inj, hAllocRel'⟩, hL1, hL2⟩

section EfSemInitHelpers
variable {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv} {eOpt eOrig : Env}

private theorem evalExpr_rel_rev_ef {stOpt stOrig : RuntimeState} {e : Expr} {rvOrig : RuntimeVal}
    (hP : isPureExpr e = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalExpr fnEnv (fun _ => true) eOrig stOrig e = .ok (rvOrig, stOrig)) :
    ∃ rvOpt, ValRel φ rvOpt rvOrig ∧ evalExpr fnEnv (fun _ => true) eOpt stOpt e = .ok (rvOpt, stOpt) := by
  have hR := evalExpr_rel fnEnv (fun _ => true) e eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalExpr fnEnv (fun _ => true) eOpt stOpt e with
  | error _ => rw [h1] at hR; cases hR
  | ok q1 => rw [h1] at hR; rcases hR with ⟨hVR, rfl, _⟩; exact ⟨q1.1, hVR, rfl⟩

private theorem ef_ptrRel_eq_iff (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1)
    {p1 p2 q1 q2 : BufPtr} (hp : PtrRel φ p1 p2) (hq : PtrRel φ q1 q2) :
    q1 = p1 ↔ q2 = p2 := by
  rcases p1 with ⟨bk1, co1⟩; rcases p2 with ⟨bk2, co2⟩; rcases q1 with ⟨bk3, co3⟩; rcases q2 with ⟨bk4, co4⟩
  simp only [PtrRel, BufPtr.mk.injEq] at hp hq ⊢
  constructor
  · rintro ⟨rfl, rfl⟩; refine ⟨?_, hq.1.symm.trans hp.1⟩
    cases bk3 <;> cases bk2 <;> cases bk4 <;> simp [BackingRel] at hp hq ⊢
    · exact Option.some.inj (hq.2.symm.trans hp.2)
    · exact hq.2.symm.trans hp.2
  · rintro ⟨rfl, rfl⟩; refine ⟨?_, hq.1.trans hp.1.symm⟩
    cases bk1 <;> cases bk4 <;> cases bk3 <;> simp [BackingRel] at hp hq ⊢
    · exact hInj _ _ _ hq.2 hp.2
    · exact hq.2.trans hp.2.symm

private theorem evalSemPairs_rel_rev_ef {stOpt stOrig : RuntimeState} {fn : Intrinsic} :
    ∀ (args : List (Option Expr)), isPureExprOptList args = true → EnvValRel φ eOpt eOrig →
      ∀ {pairs}, evalSemPairs fnEnv (fun _ => true) eOrig stOrig fn args = .ok (pairs, stOrig) →
        ∃ pairsOpt, evalSemPairs fnEnv (fun _ => true) eOpt stOpt fn args = .ok (pairsOpt, stOpt) ∧
          List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) pairsOpt pairs
  | [], _, _, _, hEv => by
    simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩
    exact ⟨[], by simp [evalSemPairs], .nil⟩
  | [some _], _, _, _, hEv => by simp [evalSemPairs] at hEv
  | none :: _, _, _, _, hEv => by simp [evalSemPairs] at hEv
  | some semE :: cntE? :: tail, hP, hV, _, hEv => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    simp only [evalSemPairs, bind, Except.bind] at hEv ⊢
    cases h1 : evalExpr fnEnv (fun _ => true) eOrig stOrig semE with
    | error _ => rw [h1] at hEv; cases hEv
    | ok pr =>
      rcases pr with ⟨sv, s1⟩; rw [h1] at hEv; dsimp only at hEv
      obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ _ a b semE hP.1) h1
      obtain ⟨svO, hSR, h1Opt⟩ := evalExpr_rel_rev_ef (stOpt := stOpt) hP.1 hV h1
      rw [h1Opt]; dsimp only
      cases sv with
      | ptr op => cases op with
        | none => cases hEv
        | some bp => cases svO with
          | ptr opO => cases opO with
            | none => cases hSR
            | some bpO =>
              dsimp only at hEv ⊢
              cases cntE? with
              | none =>
                simp only [isPureExprOptList] at hP; dsimp only at hEv ⊢
                cases hM : evalSemPairs fnEnv (fun _ => true) eOrig stOrig fn tail with
                | error _ => rw [hM] at hEv; cases hEv
                | ok mr =>
                  rw [hM] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                  obtain ⟨moreO, hMO, hRM⟩ := evalSemPairs_rel_rev_ef tail hP.2 hV hM
                  rw [hMO]; exact ⟨(bpO, 1) :: moreO, rfl, .cons ⟨hSR, rfl⟩ hRM⟩
              | some ce =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hP; dsimp only at hEv ⊢
                cases h2 : evalExpr fnEnv (fun _ => true) eOrig stOrig ce with
                | error _ => rw [h2] at hEv; cases hEv
                | ok pr2 =>
                  rcases pr2 with ⟨cv, s2⟩; rw [h2] at hEv; dsimp only at hEv
                  obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ _ a b ce hP.2.1) h2
                  obtain ⟨cvO, hCR, h2Opt⟩ := evalExpr_rel_rev_ef (stOpt := stOpt) hP.2.1 hV h2
                  rw [h2Opt]; dsimp only
                  cases cv with
                  | int n => cases cvO with
                    | int nO =>
                      simp only [ValRel] at hCR; subst nO; dsimp only at hEv ⊢
                      cases hM : evalSemPairs fnEnv (fun _ => true) eOrig stOrig fn tail with
                      | error _ => rw [hM] at hEv; cases hEv
                      | ok mr =>
                        rw [hM] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                        obtain ⟨moreO, hMO, hRM⟩ := evalSemPairs_rel_rev_ef tail hP.2.2 hV hM
                        rw [hMO]; exact ⟨(bpO, n) :: moreO, rfl, .cons ⟨hSR, rfl⟩ hRM⟩
                    | _ => cases hCR
                  | _ => cases hEv
          | _ => cases hSR
      | _ => cases hEv

private theorem ef_semsRelInit_foldl_add {I : BufPtr → Prop}
    (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1) (sign : Int) :
    ∀ {ps1 ps2 : List (BufPtr × Int)} {s1 s2 : Semaphores},
      List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) ps1 ps2 →
      SemsRelInit φ I s1 s2 →
      SemsRelInit φ I (ps1.foldl (fun s (p, c) => s.add p (sign * c)) s1)
                      (ps2.foldl (fun s (p, c) => s.add p (sign * c)) s2)
  | [], [], _, _, .nil, hS => hS
  | (p1, c1) :: _, (p2, c2) :: _, s1, s2, .cons ⟨hp, hc⟩ hr, hS => by
    subst hc; simp only [List.foldl_cons]
    refine ef_semsRelInit_foldl_add hInj sign hr fun q1 q2 hq hIq => ?_
    have hIff := ef_ptrRel_eq_iff hInj hp hq
    simp only [Semaphores.add, beq_iff_eq]
    by_cases h1 : q1 = p1
    · have h2 := hIff.mp h1; have hEq := hS q1 q2 hq hIq
      simp only [h1, h2, ↓reduceIte] at hEq ⊢; rw [hEq]
    · simp only [h1, mt hIff.mpr h1, ↓reduceIte]; exact hS q1 q2 hq hIq

end EfSemInitHelpers

theorem ef_semInitStep_rel {n₀ : Nat} {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {I I' : BufPtr → Prop} {fnEnv : PureExprEnv} {eOpt eOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {cond : Expr} (hSt : EfCompState n₀ φ dead I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
    (hELt : EnvAllocLt stOrig.heap.allocs.length eOrig)
    (hStep : SemInitStep fnEnv eOrig stOrig I cond stOrig' I') :
    ∃ vOpt stOpt', evalExpr fnEnv (fun _ => true) eOpt stOpt cond = .ok (vOpt, stOpt') ∧
      vOpt.isTruthy = true ∧ EfCompState n₀ φ dead I' stOpt' stOrig' ∧
      stOpt'.heap = stOpt.heap ∧ stOrig'.heap = stOrig.heap := by
  cases hStep with
  | pure hP hEv hTr =>
    obtain ⟨v1, hVR, hEv1⟩ := evalExpr_rel_rev_ef (stOpt := stOpt) hP hV hEv
    exact ⟨v1, stOpt, hEv1, (valRel_isTruthy hVR).trans hTr, hSt, rfl, rfl⟩
  | semInit hPs hPc hEvS hEvC =>
    rename_i semE cntE? pOrig cnt
    obtain ⟨sv, hVR, hS1⟩ := evalExpr_rel_rev_ef (stOpt := stOpt) hPs hV hEvS
    cases sv with
    | ptr op => cases op with
      | none => cases hVR
      | some bp1 =>
        have hCOpt : evalOptIntExpr fnEnv (fun _ => true) eOpt stOpt cntE? 0 = .ok (cnt, stOpt) := by
          have hRC := evalOptIntExpr_rel fnEnv (fun _ => true) 0 hPc hV (stOpt := stOpt) (stOrig := stOrig)
          rw [hEvC] at hRC; cases h1 : evalOptIntExpr fnEnv (fun _ => true) eOpt stOpt cntE? 0 <;> rw [h1] at hRC <;> [cases hRC; (rcases hRC with ⟨rfl, rfl, _⟩; rfl)]
        have hEvOpt : evalExpr fnEnv (fun _ => true) eOpt stOpt (.intrinsic .semaphoreInit [some semE, cntE?]) =
            .ok (.int 1, { stOpt with sems := stOpt.sems.set bp1 cnt }) := by
          simp only [evalExpr, bind, Except.bind, hS1]
          cases cntE? with
          | none => simp [evalOptIntExpr] at hCOpt; subst cnt; rfl
          | some ce =>
            simp only [evalOptIntExpr, evalIntExpr, bind, Except.bind] at hCOpt
            cases hC : evalExpr fnEnv (fun _ => true) eOpt stOpt ce with
            | error _ => rw [hC] at hCOpt; cases hCOpt
            | ok qc =>
              rcases qc with ⟨cv, sc⟩; rw [hC] at hCOpt
              cases cv with
              | int n => simp only [Except.ok.injEq, Prod.mk.injEq] at hCOpt; rcases hCOpt with ⟨rfl, rfl⟩; simp [hC]
              | _ => cases hCOpt
        have hBpLt := evalExpr_allocLt semE hPs hELt hEvS
        refine ⟨.int 1, { stOpt with sems := stOpt.sems.set bp1 cnt }, hEvOpt, rfl,
          ⟨hSt.heap_rel, ?_, ?_, hSt.trace_eq, hSt.token_eq⟩, rfl, rfl⟩
        · intro q1 q2 hq hIq
          have hIff := ef_ptrRel_eq_iff hSt.heap_rel.inj hVR hq
          simp only [Semaphores.set, beq_iff_eq]
          by_cases h1 : q1 = bp1
          · simp [h1, hIff.mp h1]
          · simp [h1, mt hIff.mpr h1]; rcases hIq with hOld | rfl; exact hSt.sems_rel q1 q2 hq hOld; exact absurd (hIff.mpr rfl) h1
        · intro p id hp hbk; rcases hp with hOld | rfl; exact hSt.init_lt p id hOld hbk; exact hBpLt id hbk
    | _ => cases hVR
  | semSignal hP hPs =>
    obtain ⟨psOpt, hPsOpt, hRel⟩ := evalSemPairs_rel_rev_ef (stOpt := stOpt) _ hP hV hPs
    refine ⟨.int 1, { stOpt with sems := psOpt.foldl (fun s (p, c) => s.add p c) stOpt.sems },
      by simp [evalExpr, bind, Except.bind, hPsOpt], rfl,
      ⟨hSt.heap_rel, by simpa using ef_semsRelInit_foldl_add hSt.heap_rel.inj 1 hRel hSt.sems_rel, hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩, rfl, rfl⟩
  | semWait hP hPs hInit hGe =>
    rename_i args pairs
    obtain ⟨psOpt, hPsOpt, hRel⟩ := evalSemPairs_rel_rev_ef (stOpt := stOpt) _ hP hV hPs
    have hGeOpt : psOpt.all (fun (p, c) => decide (stOpt.sems p ≥ c)) = true := by
      rw [List.all_eq_true]; intro ⟨p1, c1⟩ hm1
      have hEx : ∃ b ∈ pairs, (PtrRel φ p1 b.1 ∧ c1 = b.2) := by
        clear hPs hPsOpt hGe hInit
        induction hRel with
        | nil => cases hm1
        | cons hhd _ ih =>
          rcases List.mem_cons.mp hm1 with rfl | htl
          · exact ⟨_, List.mem_cons_self, hhd⟩
          · obtain ⟨b, hb, h⟩ := ih htl; exact ⟨b, List.mem_cons_of_mem _ hb, h⟩
      obtain ⟨⟨p2, c2⟩, hm2, hp, rfl⟩ := hEx
      have h2 := List.all_eq_true.mp hGe (p2, c1) hm2
      simp only [decide_eq_true_eq] at h2 ⊢; rw [hSt.sems_rel p1 p2 hp (hInit _ _ hm2)]; exact h2
    refine ⟨.int 1, { stOpt with sems := psOpt.foldl (fun s (p, c) => s.add p (-c)) stOpt.sems },
      by simp [evalExpr, bind, Except.bind, hPsOpt, hGeOpt], rfl,
      ⟨hSt.heap_rel, by simpa using ef_semsRelInit_foldl_add hSt.heap_rel.inj (-1) hRel hSt.sems_rel, hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩, rfl, rfl⟩

/-! ### Section 3: Liveness Preservation & Environment Helpers -/

private theorem execCopyStmt_preserves_live {fnEnv : PureExprEnv} {e : Env}
    {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} {srcX : List Expr} {dstX : List Var}
    {st st' : RuntimeState} (hWf : isPureExprList srcX = true)
    (hCopy : execCopyStmt fnEnv (fun _ => true) e st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st.heap.allocs.length ≤ st'.heap.allocs.length ∧
    ∀ id : AllocId, id.id < st.heap.allocs.length → st.heap.isLive id = true → st'.heap.isLive id = true := by
  have hWrPres : ∀ (h h' : Heap) (b : BufferVal) (c : Coord) (v : Val),
      h.writeBuf b c v = some h' →
      h'.allocs.length = h.allocs.length ∧ ∀ id, h.isLive id = true → h'.isLive id = true := by
    intro h h' b c v hw; unfold Heap.writeBuf at hw; split at hw; · cases hw
    cases hb : b.backing <;> simp only [hb] at hw <;> try cases hw
    rename_i idW; cases hg : h.get? idW with
    | none => simp only [hg] at hw; cases hw
    | some aW =>
      simp only [hg] at hw; split at hw; swap; · cases hw
      simp only [Option.some.injEq] at hw; subst hw
      refine ⟨by simp, fun id hLv => ?_⟩
      unfold Heap.isLive at hLv ⊢
      by_cases hEq : id = idW
      · subst hEq; have hlt := (List.getElem?_eq_some_iff.mp hg).1
        have hSet : (⟨h.allocs.set id.id (aW.write (b.toAllocCoord c) v)⟩ : Heap).get? id =
            some (aW.write (b.toAllocCoord c) v) := by
          unfold Heap.get?; simp [List.getElem?_set_self hlt]
        rw [hSet]; rw [hg] at hLv; simp only [Alloc.write] at ⊢; exact hLv
      · have hNe : idW.id ≠ id.id := fun e => hEq (by cases id; cases idW; simp at e; subst e; rfl)
        have hSet : (⟨h.allocs.set idW.id (aW.write (b.toAllocCoord c) v)⟩ : Heap).get? id = h.get? id := by
          unfold Heap.get?; exact List.getElem?_set_ne hNe
        rwa [hSet]
  unfold execCopyStmt at hCopy; split at hCopy
  · simp only [pure, Except.pure, Except.ok.injEq] at hCopy; rw [← hCopy]; exact ⟨le_rfl, fun _ _ h => h⟩
  · suffices ∀ (cs : List Coord) (s1 s2 : RuntimeState),
        cs.foldlM (fun curSt c => do
          let (cSrc, st₁) ← evalIntExprList fnEnv (fun _ => true) (bindOutputCoords e dstX c) curSt srcX
          efCopyCoordStep srcBuf dstBuf padBuf? cSrc c st₁) s1 = .ok s2 →
        s1.heap.allocs.length ≤ s2.heap.allocs.length ∧
        ∀ id, id.id < s1.heap.allocs.length → s1.heap.isLive id = true → s2.heap.isLive id = true from
      this _ st st' hCopy
    intro cs; induction cs with
    | nil => intro s1 s2 h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; rw [← h]; exact ⟨le_rfl, fun _ _ hl => hl⟩
    | cons c rs ihc =>
      intro s1 s2 h; simp only [List.foldlM_cons, bind, Except.bind] at h
      cases hSc : evalIntExprList fnEnv (fun _ => true) (bindOutputCoords e dstX c) s1 srcX with
      | error _ => rw [hSc] at h; cases h
      | ok q =>
        rcases q with ⟨cSrc, sM⟩; rw [hSc] at h; dsimp only at h
        obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b srcX hWf) hSc
        have hStep : ∀ {sM'}, efCopyCoordStep srcBuf dstBuf padBuf? cSrc c s1 = .ok sM' →
            sM'.heap.allocs.length = s1.heap.allocs.length ∧ ∀ id, s1.heap.isLive id = true → sM'.heap.isLive id = true := by
          intro sM' hs; unfold efCopyCoordStep at hs
          split at hs
          · cases hR : s1.heap.readBuf srcBuf cSrc with
            | none => rw [hR] at hs; cases hs
            | some v =>
              rw [hR] at hs; dsimp only at hs
              cases hW : s1.heap.writeBuf dstBuf c v with
              | none => rw [hW] at hs; cases hs
              | some h' => rw [hW, Except.ok.injEq] at hs; subst hs; exact hWrPres _ _ _ _ _ hW
          · cases padBuf? with
            | none => simp only [Except.ok.injEq] at hs; subst hs; exact ⟨rfl, fun _ hl => hl⟩
            | some pb =>
              dsimp only at hs; split at hs
              · cases hR : s1.heap.readBuf pb c with
                | none => rw [hR] at hs; cases hs
                | some v =>
                  rw [hR] at hs; dsimp only at hs
                  cases hW : s1.heap.writeBuf dstBuf c v with
                  | none => rw [hW] at hs; cases hs
                  | some h' => rw [hW, Except.ok.injEq] at hs; subst hs; exact hWrPres _ _ _ _ _ hW
              · cases hs
        cases hCur : efCopyCoordStep srcBuf dstBuf padBuf? cSrc c s1 with
        | error _ => rw [hCur] at h; cases h
        | ok sM' =>
          rw [hCur] at h; dsimp only at h
          obtain ⟨hLe, hLv⟩ := hStep hCur
          obtain ⟨hL2, hLv2⟩ := ihc _ _ h
          exact ⟨by rw [← hLe]; exact hL2, fun id hlt hl => hLv2 id (by simpa [hLe] using hlt) (hLv id hl)⟩

theorem evalStmtSemInit_preserves_live_all {opEnv : OpEnv} {spec : PipelineSpec}
    {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec) :
    ∀ m : Nat,
      (∀ s : Stmt, sizeOf s ≤ m → stmtSyncWellFormed s = true → ∀ {e st I st' I'},
        EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) e st I s st' I' →
        st.heap.allocs.length ≤ st'.heap.allocs.length ∧
        ∀ id : AllocId, id.id < st.heap.allocs.length → st.heap.isLive id = true → st'.heap.isLive id = true) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ m → stmtListSyncWellFormed ss = true → ∀ {e st I st' I'},
        EvalStmtsSemInit (rtEnvValid opEnv spec rtEnv) e st I ss st' I' →
        st.heap.allocs.length ≤ st'.heap.allocs.length ∧
        ∀ id : AllocId, id.id < st.heap.allocs.length → st.heap.isLive id = true → st'.heap.isLive id = true) := by
  intro m; induction m using Nat.strong_induction_on with
  | ind m ih =>
    constructor
    · intro s hle hWf e st I st' I' hEv
      cases hEv with
      | nop => exact ⟨le_rfl, fun _ _ h => h⟩
      | @call_ok _ _ _ opId inSyms outSyms sc attrs inBufs outBufs scalars cb h' _ _ _ hOp hCb =>
        obtain ⟨cbRt, hOpRt, hCbRt, f, hf, se, attrs', opSpec, hKind, hOpSpec, _, _⟩ := rtEnvValid_call_ok_spec hOp hCb
        obtain ⟨opSpec', cb', hOpSpec', hOpRt', hMatch, _, _, _⟩ := hRef.ops_refine f hf opId se attrs' hKind
        rw [hOpSpec, Option.some.injEq] at hOpSpec'; subst hOpSpec'
        rw [hOpRt, Option.some.injEq] at hOpRt'; subst hOpRt'
        have hPost := hMatch inBufs outBufs scalars st.heap h' hCbRt
        have hPres : ∀ (id : AllocId) (hlt : id.id < st.heap.allocs.length),
            ∃ a', h'.get? id = some a' ∧ a'.alive = st.heap.allocs[id.id].alive := fun id hlt => by
          have hg : st.heap.get? id = some st.heap.allocs[id.id] := List.getElem?_eq_getElem hlt
          by_cases hMem : id ∈ outBufs.filterMap BufferVal.allocId?
          · obtain ⟨ob, hOb, hBk⟩ := List.mem_filterMap.mp hMem
            obtain ⟨a', hg', _, _, _, hAl, _⟩ := hPost.2.1 ob id _ hOb (allocId?_eq_some_backing hBk) hg; exact ⟨a', hg', hAl⟩
          · exact ⟨st.heap.allocs[id.id], hPost.2.2 id _ hMem hg, rfl⟩
        refine ⟨?_, fun id hlt hLv => ?_⟩
        · dsimp only
          by_cases hZ : st.heap.allocs.length = 0; · omega
          obtain ⟨_, hg', _⟩ := hPres ⟨st.heap.allocs.length - 1⟩ (by dsimp only; omega)
          unfold Heap.get? at hg'; have := (List.getElem?_eq_some_iff.mp hg').1; dsimp only at this; omega
        · obtain ⟨a', hg', hAl⟩ := hPres id hlt
          have hG : st.heap.get? id = some st.heap.allocs[id.id] := List.getElem?_eq_getElem hlt
          unfold Heap.isLive at hLv ⊢; simp only [hG] at hLv; simp [hg', hAl, hLv]
      | copy_ok _ _ _ hCopy => exact execCopyStmt_preserves_live hWf hCopy
      | let_stmt _ hB =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl hWf.2 hB
      | block hSs => exact (ih _ (by simp at hle; omega)).2 _ le_rfl hWf hSs
      | @loop _ _ _ _ _ _ _ _ _ body _ _ _ iters _ _ _ _ hL =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have ihB := fun {e0 s0 I0 s1 I1} hE => (ih (sizeOf body) (by simp at hle; omega)).1 body le_rfl hWf.2 (e := e0) (st := s0) (I := I0) (st' := s1) (I' := I1) hE
        suffices ∀ (its : List Int) {s0 I0 s1 I1}, EvalLoopItersSemInit (rtEnvValid opEnv spec rtEnv) e s0 I0 _ body its s1 I1 →
            s0.heap.allocs.length ≤ s1.heap.allocs.length ∧
            ∀ id, id.id < s0.heap.allocs.length → s0.heap.isLive id = true → s1.heap.isLive id = true from
          this iters hL
        intro its; induction its with
        | nil => intro s0 I0 s1 I1 h; cases h; exact ⟨le_rfl, fun _ _ h => h⟩
        | cons i rest ihI =>
          intro s0 I0 s1 I1 h; cases h with | cons h1 h2 =>
            obtain ⟨hL1, hLv1⟩ := ihB h1; obtain ⟨hL2, hLv2⟩ := ihI h2
            exact ⟨le_trans hL1 hL2, fun id hlt hl => hLv2 id (lt_of_lt_of_le hlt hL1) (hLv1 id hlt hl)⟩
      | @allocate_ok _ _ stB _ _ _ storage _ _ body elemSize rawDims idN _ hAlloc _ _ _ _ hAlc hB =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have hIdN : idN = ⟨st.heap.allocs.length⟩ := by unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; exact hAlc.1.symm
        have hHAl : hAlloc = (st.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage).2.2 := by
          unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; exact hAlc.2.2.symm
        have hLen1 : st.heap.allocs.length ≤ hAlloc.allocs.length := by rw [hHAl]; simp [Heap.alloc]
        obtain ⟨hL2, hLv2⟩ := (ih (sizeOf body) (by simp at hle; omega)).1 body le_rfl hWf.2 hB
        have hFreeLen : (stB.heap.freeIfAlive idN).allocs.length = stB.heap.allocs.length := by
          unfold Heap.freeIfAlive; cases stB.heap.allocs[idN.id]? with | none => rfl | some a => dsimp only; split <;> simp
        refine ⟨by dsimp only; rw [hFreeLen]; exact le_trans hLen1 hL2, fun id hlt hLv => ?_⟩
        have hLvAlloc : hAlloc.isLive id = true := by
          unfold Heap.isLive at hLv ⊢; rw [hHAl, Heap.get?_alloc_old _ _ _ _ hlt]; exact hLv
        have hLvB := hLv2 id (lt_of_lt_of_le hlt hLen1) hLvAlloc
        have hNe : idN.id ≠ id.id := by rw [hIdN]; dsimp only; omega
        unfold Heap.isLive at hLvB ⊢; dsimp only; unfold Heap.freeIfAlive Heap.get?
        cases hG : stB.heap.allocs[idN.id]? with
        | none => exact hLvB
        | some a =>
          dsimp only
          by_cases hA : a.alive = true
          · simp only [hA, ↓reduceIte]; rwa [List.getElem?_set_ne hNe]
          · simp only [hA]; exact hLvB
      | makeBuffer_ok _ _ _ _ _ hB | cropBuffer _ _ hB | cropDim _ _ hB | sliceBuffer _ _ hB | sliceDim _ _ hB =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl hWf.2 hB
      | @cloneBuffer _ _ _ _ _ _ _ body _ _ hB =>
        exact (ih (sizeOf body) (by simp at hle; omega)).1 body le_rfl hWf hB
      | @transpose _ _ _ _ _ _ _ _ body _ _ hB =>
        exact (ih (sizeOf body) (by simp at hle; omega)).1 body le_rfl hWf hB
      | check_ok hStep =>
        have hEq : st'.heap = st.heap := by cases hStep <;> rfl
        rw [hEq]; exact ⟨le_rfl, fun _ _ h => h⟩
    · intro ss hle hWf e st I st' I' hEv
      cases hEv with
      | nil => exact ⟨le_rfl, fun _ _ h => h⟩
      | cons h1 h2 =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hWf
        obtain ⟨hL1, hLv1⟩ := (ih _ (by simp at hle; omega)).1 _ le_rfl hWf.1 h1
        obtain ⟨hL2, hLv2⟩ := (ih _ (by simp at hle; omega)).2 _ le_rfl hWf.2 h2
        exact ⟨le_trans hL1 hL2, fun id hlt hl => hLv2 id (lt_of_lt_of_le hlt hL1) (hLv1 id hlt hl)⟩

theorem envValRel_of_phiExt_ef {φ φ' : AllocId → Option AllocId} {eOpt eOrig : Env}
    (hSub : ∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2) (hV : EnvValRel φ eOpt eOrig) :
    EnvValRel φ' eOpt eOrig := by
  intro v; have hv := hV v
  cases h1 : eOpt v with
  | none => cases h2 : eOrig v with | none => trivial | some _ => rw [h1, h2] at hv; exact hv
  | some r1 => cases h2 : eOrig v with
    | none => rw [h1, h2] at hv; exact hv
    | some r2 =>
      rw [h1, h2] at hv; cases r1 <;> cases r2 <;> simp [ValRel] at hv ⊢
      · exact hv
      · rename_i b1 b2; refine ⟨hv.1, hv.2.1, hv.2.2.1, ?_⟩
        have hbk := hv.2.2.2
        cases hb1 : b1.backing <;> cases hb2 : b2.backing <;> rw [hb1, hb2] at hbk <;> simp only [BackingRel] at hbk ⊢
        · exact hSub _ _ hbk
        · exact hbk
      · rename_i op1 op2
        cases op1 with
        | none => cases op2 with | none => trivial | some _ => cases hv
        | some p1 => cases op2 with
          | none => cases hv
          | some p2 =>
            refine ⟨hv.1, ?_⟩; have hbk := hv.2
            cases hb1 : p1.backing <;> cases hb2 : p2.backing <;> rw [hb1, hb2] at hbk <;> simp only [BackingRel] at hbk ⊢
            · exact hSub _ _ hbk
            · exact hbk
      · exact hv

theorem envValRel_set_buf_ef {φ : AllocId → Option AllocId} {eOpt eOrig : Env} {sym : Var}
    {b1 b2 : BufferVal} (hV : EnvValRel φ eOpt eOrig) (hB : BufRel φ b1 b2) :
    EnvValRel φ (eOpt.set sym (.buf b1)) (eOrig.set sym (.buf b2)) := fun w => by
  by_cases h : w = sym
  · subst h; simp only [Env.set, beq_self_eq_true, ↓reduceIte]; exact hB
  · simp only [Env.set, beq_false_of_ne h, Bool.false_eq_true, ↓reduceIte]; exact hV w

theorem envValRel_set_int_ef {φ : AllocId → Option AllocId} {eOpt eOrig : Env} {sym : Var}
    (i : Int) (hV : EnvValRel φ eOpt eOrig) :
    EnvValRel φ (eOpt.set sym (.int i)) (eOrig.set sym (.int i)) := fun w => by
  by_cases h : w = sym
  · subst h; simp [Env.set, ValRel]
  · simp only [Env.set, beq_false_of_ne h, Bool.false_eq_true, ↓reduceIte]; exact hV w

theorem envAllocLt_set_val_ef {n : Nat} {env : Env} {v : Var} {rv : RuntimeVal}
    (hE : EnvAllocLt n env) (hV : ValAllocLt n rv) : EnvAllocLt n (env.set v rv) := by
  intro w r hw; simp only [Env.set] at hw; by_cases hEq : w = v
  · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hw; subst hw; exact hV
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hw; exact hE w r hw

theorem envAllocLt_lookupBuf_ef {n : Nat} {env : Env} {src : Var} {b : BufferVal}
    (hE : EnvAllocLt n env) (hLk : env.lookupBuf src = some b) :
    ∀ id, b.backing = .alloc id → id.id < n := by
  unfold Env.lookupBuf at hLk; cases hv : env src with
  | none => simp [hv] at hLk
  | some r => rw [hv] at hLk; cases r <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk; exact hE src _ hv

theorem envAllocLt_opt_of_valRel {n₀ : Nat} {φ : AllocId → Option AllocId}
    {dead : AllocId → Prop} {hOpt hOrig : Heap} {eOpt eOrig : Env}
    (hH : EarlyFreeHeapRel n₀ φ dead hOpt hOrig) (hV : EnvValRel φ eOpt eOrig) :
    EnvAllocLt hOpt.allocs.length eOpt := by
  intro v rv1 hv1; have hv := hV v; rw [hv1] at hv
  cases hv2 : eOrig v with
  | none => rw [hv2] at hv; exact hv.elim
  | some rv2 =>
    rw [hv2] at hv
    cases rv1 with
    | int _ | task _ => trivial
    | buf b1 =>
      cases rv2 <;> simp only [ValRel] at hv
      rename_i b2; intro id1 hBk1
      have hB := hv.2.2.2; cases hBk2 : b2.backing <;> simp [hBk1, hBk2, BackingRel] at hB
      exact (hH.dom_lt id1 _ hB).1
    | ptr op1 =>
      cases rv2 <;> simp only [ValRel] at hv
      rename_i op2; cases op1 with
      | none => trivial
      | some p1 => cases op2 with
        | none => exact hv.elim
        | some p2 =>
          intro id1 hBk1; have hB := hv.2
          cases hBk2 : p2.backing <;> simp [hBk1, hBk2, BackingRel] at hB
          exact (hH.dom_lt id1 _ hB).1

theorem lookupBuffers_rel_rev_ef {φ : AllocId → Option AllocId} {eOpt eOrig : Env}
    (hV : EnvValRel φ eOpt eOrig) :
    ∀ {syms : List Var} {bsOrig : List BufferVal},
      lookupBuffers eOrig syms = .ok bsOrig →
      ∃ bsOpt, lookupBuffers eOpt syms = .ok bsOpt ∧ bsOpt.length = bsOrig.length ∧
        (∀ (i : Nat) b1 b2, bsOpt[i]? = some b1 → bsOrig[i]? = some b2 → BufRel φ b1 b2) ∧
        (∀ b ∈ bsOpt, ∃ v ∈ syms, eOpt.lookupBuf v = some b)
  | [], bsOrig, h => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; subst bsOrig
    exact ⟨[], rfl, rfl, fun _ _ _ h1 => by simp at h1, fun _ hm => by cases hm⟩
  | s :: rest, bsOrig, h => by
    simp only [lookupBuffers, List.mapM_cons, bind, Except.bind] at h ⊢
    cases hLk2 : eOrig.lookupBuf s with
    | none => rw [hLk2] at h; cases h
    | some b2 =>
      rw [hLk2] at h; dsimp only at h
      cases hRest : lookupBuffers eOrig rest with
      | error _ => unfold lookupBuffers at hRest; rw [hRest] at h; cases h
      | ok r2 =>
        have hRest' := hRest; unfold lookupBuffers at hRest'; rw [hRest'] at h
        simp only [pure, Except.pure, Except.ok.injEq] at h; subst bsOrig
        have hv := hV s; unfold Env.lookupBuf at hLk2
        cases h2 : eOrig s with
        | none => simp [h2] at hLk2
        | some rv2 =>
          rw [h2] at hLk2 hv; cases rv2 <;> simp [RuntimeVal.asBuf?] at hLk2; subst hLk2
          cases h1 : eOpt s with
          | none => rw [h1] at hv; exact hv.elim
          | some rv1 =>
            rw [h1] at hv; cases rv1 <;> simp [ValRel] at hv
            rename_i b1
            obtain ⟨r1, hR1, hLen, hRel, hMem⟩ := lookupBuffers_rel_rev_ef hV hRest
            have hLk1 : eOpt.lookupBuf s = some b1 := by simp [Env.lookupBuf, h1, RuntimeVal.asBuf?]
            unfold lookupBuffers at hR1
            refine ⟨b1 :: r1, by rw [hLk1]; dsimp only; rw [hR1]; rfl, by simp [hLen], ?_, ?_⟩
            · intro i x1 x2 hx1 hx2
              cases i with
              | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hx1 hx2; subst hx1; subst hx2; exact hv
              | succ i' => exact hRel i' x1 x2 hx1 hx2
            · intro b hb; rcases List.mem_cons.mp hb with rfl | htl
              · exact ⟨s, List.mem_cons_self, hLk1⟩
              · obtain ⟨v, hvMem, hLv⟩ := hMem b htl; exact ⟨v, List.mem_cons_of_mem _ hvMem, hLv⟩

theorem lookupBuf_rel_rev_ef {φ : AllocId → Option AllocId} {eOpt eOrig : Env}
    (hV : EnvValRel φ eOpt eOrig) {v : Var} {bOrig : BufferVal} (hLk : eOrig.lookupBuf v = some bOrig) :
    ∃ bOpt, eOpt.lookupBuf v = some bOpt ∧ BufRel φ bOpt bOrig := by
  have hv := hV v; unfold Env.lookupBuf at hLk
  cases h2 : eOrig v with
  | none => simp [h2] at hLk
  | some rv2 =>
    rw [h2] at hLk hv; cases rv2 <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk
    cases h1 : eOpt v with
    | none => rw [h1] at hv; exact hv.elim
    | some rv1 =>
      rw [h1] at hv; cases rv1 <;> simp [ValRel] at hv
      exact ⟨_, by simp [Env.lookupBuf, h1, RuntimeVal.asBuf?], hv⟩

theorem evalIntExpr_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {e : Expr} {x : Int}
    (hP : isPureExpr e = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntExpr fnEnv (fun _ => true) eOrig stOrig e = .ok (x, stOrig)) :
    evalIntExpr fnEnv (fun _ => true) eOpt stOpt e = .ok (x, stOpt) := by
  have hR := evalIntExpr_rel fnEnv (fun _ => true) hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalIntExpr fnEnv (fun _ => true) eOpt stOpt e <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalOptIntExpr_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {oe : Option Expr} {defV x : Int}
    (hP : isPureOptExpr oe = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalOptIntExpr fnEnv (fun _ => true) eOrig stOrig oe defV = .ok (x, stOrig)) :
    evalOptIntExpr fnEnv (fun _ => true) eOpt stOpt oe defV = .ok (x, stOpt) := by
  have hR := evalOptIntExpr_rel fnEnv (fun _ => true) defV hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalOptIntExpr fnEnv (fun _ => true) eOpt stOpt oe defV <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalIntervalExpr_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {ivE : IntervalExpr} {iv : Interval}
    (hP : isPureIntervalExpr ivE = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntervalExpr fnEnv (fun _ => true) eOrig stOrig ivE = .ok (iv, stOrig)) :
    evalIntervalExpr fnEnv (fun _ => true) eOpt stOpt ivE = .ok (iv, stOpt) := by
  have hR := evalIntervalExpr_rel fnEnv (fun _ => true) hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalIntervalExpr fnEnv (fun _ => true) eOpt stOpt ivE <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalIntervalExprWithDefault_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {ivE : IntervalExpr} {defIv iv : Interval}
    (hP : isPureIntervalExpr ivE = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntervalExprWithDefault fnEnv (fun _ => true) eOrig stOrig ivE defIv = .ok (iv, stOrig)) :
    evalIntervalExprWithDefault fnEnv (fun _ => true) eOpt stOpt ivE defIv = .ok (iv, stOpt) := by
  have hR := evalIntervalExprWithDefault_rel fnEnv (fun _ => true) defIv hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalIntervalExprWithDefault fnEnv (fun _ => true) eOpt stOpt ivE defIv <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalDimExprs_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {ds : List DimExpr} {defS defF : Int} {rawDims : List DimVal}
    (hP : ds.all isPureDimExpr = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalDimExprs fnEnv (fun _ => true) eOrig stOrig ds defS defF = .ok (rawDims, stOrig)) :
    evalDimExprs fnEnv (fun _ => true) eOpt stOpt ds defS defF = .ok (rawDims, stOpt) := by
  have hR := evalDimExprs_rel fnEnv (fun _ => true) defS defF hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalDimExprs fnEnv (fun _ => true) eOpt stOpt ds defS defF <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalIntExprList_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {es : List Expr} {xs : List Int}
    (hP : isPureExprList es = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntExprList fnEnv (fun _ => true) eOrig stOrig es = .ok (xs, stOrig)) :
    evalIntExprList fnEnv (fun _ => true) eOpt stOpt es = .ok (xs, stOpt) := by
  have hR := evalIntExprList_rel fnEnv (fun _ => true) es eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalIntExprList fnEnv (fun _ => true) eOpt stOpt es <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalOptIntervalList_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {bs : List IntervalExpr} {res : List (Option Int × Option Int)}
    (hP : bs.all isPureIntervalExpr = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalOptIntervalList fnEnv (fun _ => true) eOrig stOrig bs = .ok (res, stOrig)) :
    evalOptIntervalList fnEnv (fun _ => true) eOpt stOpt bs = .ok (res, stOpt) := by
  have hR := evalOptIntervalList_rel fnEnv (fun _ => true) hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalOptIntervalList fnEnv (fun _ => true) eOpt stOpt bs <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem evalOptIntExprList_rel_rev_ef {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {es : List (Option Expr)} {res : List (Option Int)}
    (hP : isPureExprOptList es = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalOptIntExprList fnEnv (fun _ => true) eOrig stOrig es = .ok (res, stOrig)) :
    evalOptIntExprList fnEnv (fun _ => true) eOpt stOpt es = .ok (res, stOpt) := by
  have hR := evalOptIntExprList_rel fnEnv (fun _ => true) es eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalOptIntExprList fnEnv (fun _ => true) eOpt stOpt es <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

theorem envAvoidsDead_set {dead : AllocId → Prop} {env : Env} {sym : Var} {rv : RuntimeVal}
    {body : Stmt} (hPrev : ∀ v rv', env v = some rv' → (∃ d, dead d ∧ ValHasAllocId d rv') → stmtMentionsVar v body = false)
    (hNew : ∀ d, dead d → ¬ ValHasAllocId d rv) :
    EnvAvoidsDead dead (env.set sym rv) body := by
  intro v r hv hd; by_cases hEq : v = sym
  · subst hEq; simp only [Env.set, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hv; subst hv
    rcases hd with ⟨d, hdd, hhas⟩; exact absurd hhas (hNew d hdd)
  · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv; exact hPrev v r hv hd

theorem envIdsInNames_set_cons {idF : AllocId} {env : Env} {names : List Var}
    (hI : EnvIdsInNames idF env names) (sym : Var) (rv : RuntimeVal) :
    EnvIdsInNames idF (env.set sym rv) (sym :: names) := by
  intro v r hv hhas; by_cases hEq : v = sym
  · subst hEq; exact List.mem_cons_self
  · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
    exact List.mem_cons_of_mem _ (hI v r hv hhas)

theorem envIdsInNames_set_noId {idF : AllocId} {env : Env} {names : List Var}
    (hI : EnvIdsInNames idF env names) {sym : Var} {rv : RuntimeVal} (hNo : ¬ ValHasAllocId idF rv) :
    EnvIdsInNames idF (env.set sym rv) names := by
  intro v r hv hhas; by_cases hEq : v = sym
  · subst hEq; simp only [Env.set, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hv; subst hv
    exact absurd hhas hNo
  · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
    exact hI v r hv hhas

theorem alloc_extend_semsRelInit_ef {φ : AllocId → Option AllocId} {I : BufPtr → Prop}
    {hOpt hOrig : Heap} {sOpt sOrig : Semaphores}
    (hS : SemsRelInit φ I sOpt sOrig) (hLt : InitSemsLt hOrig.allocs.length I) :
    let id1 : AllocId := ⟨hOpt.allocs.length⟩
    let id2 : AllocId := ⟨hOrig.allocs.length⟩
    let φ' : AllocId → Option AllocId := fun id => if id == id1 then some id2 else φ id
    SemsRelInit φ' I sOpt sOrig := by
  intro id1 id2 φ' p1 p2 hp hI
  refine hS p1 p2 ⟨hp.1, ?_⟩ hI
  have hB := hp.2; cases hb1 : p1.backing <;> cases hb2 : p2.backing <;> simp [BackingRel, hb1, hb2] at hB ⊢
  · rename_i i1 i2; simp only [φ'] at hB
    by_cases hEq : i1 = id1
    · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hB
      have hFail := hLt p2 i2 hI hb2; rw [← hB] at hFail; exact absurd hFail (Nat.lt_irrefl _)
    · simpa [hEq] using hB
  · exact hB

theorem cropDim_backing_alloc_ef {b : BufferVal} {d : Nat} {lo hi : Int} {id : AllocId}
    (h : (b.cropDim d lo hi).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.cropDim at h; split at h
  · dsimp only at h; split at h; cases h; exact h
  · exact h

theorem cropBuffer_backing_alloc_ef {b : BufferVal} {bs : List (Option Int × Option Int)}
    {id : AllocId} (h : (b.cropBuffer bs).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.cropBuffer at h
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (xs.foldl (fun c ((lo?, hi?), i) => if lo?.isSome || hi?.isSome then c.cropDim i (lo?.getD (c.dim i).min) (hi?.getD (c.dim i).max) else c) cur).backing = .alloc id →
      cur.backing = .alloc id from this bs.zipIdx b h
  intro xs; induction xs with
  | nil => exact fun _ hc => hc
  | cons p rs ih =>
    intro cur hc; rcases p with ⟨⟨lo?, hi?⟩, i⟩; simp only [List.foldl_cons] at hc
    have h1 := ih _ hc
    split at h1
    · exact cropDim_backing_alloc_ef h1
    · exact h1

theorem sliceDim_backing_alloc_ef {b : BufferVal} {d : Nat} {atV : Int} {id : AllocId}
    (h : (b.sliceDim d atV).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.sliceDim at h; split at h
  · dsimp only at h; split at h; exact h; cases h
  · exact h

theorem sliceBuffer_backing_alloc_ef {b : BufferVal} {vs : List (Option Int)} {id : AllocId}
    (h : (b.sliceBuffer vs).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.sliceBuffer at h
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      (xs.foldl (fun c (a?, d) => match a? with | some v => c.sliceDim d v | none => c) cur).backing = .alloc id →
      cur.backing = .alloc id from this vs.zipIdx.reverse b h
  intro xs; induction xs with
  | nil => exact fun _ hc => hc
  | cons p rs ih =>
    intro cur hc; rcases p with ⟨a?, d⟩; simp only [List.foldl_cons] at hc
    have h1 := ih _ hc; cases a? with | none => exact h1 | some v => exact sliceDim_backing_alloc_ef h1

theorem buildMakeBufferVal_alloc_ef {baseVal? : Option RuntimeVal} {es : Int}
    {rawDims : List DimVal} {buf : BufferVal} (hMk : buildMakeBufferVal baseVal? es rawDims = .ok buf)
    {id : AllocId} (hBk : buf.backing = .alloc id) :
    ∃ bv, baseVal? = some bv ∧ ValHasAllocId id bv := by
  unfold buildMakeBufferVal at hMk; cases baseVal? with
  | none => simp [Except.ok.injEq] at hMk; subst hMk; cases hBk
  | some bv =>
    cases bv with
    | int n => by_cases hn : n = 0 <;> simp [hn] at hMk; subst hMk; cases hBk
    | ptr p =>
      cases p with
      | none => simp at hMk; subst hMk; cases hBk
      | some bp => simp at hMk; subst hMk; exact ⟨.ptr (some bp), rfl, hBk⟩
    | buf _ | task _ => simp at hMk

theorem envAllocLt_evalLets_ef {fnEnv : PureExprEnv} {n : Nat} {st : RuntimeState} :
    ∀ (ls : List (Var × Expr)) {e e' : Env}, isPureExprLets ls = true → EnvAllocLt n e →
      evalLetExprBindings fnEnv (fun _ => true) e st ls = .ok (e', st) → EnvAllocLt n e'
  | [], _, _, _, hE, h => by simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rw [← h.1]; exact hE
  | (v, ex) :: rest, e, e', hP, hE, h => by
    simp only [isPureExprLets, Bool.and_eq_true] at hP; simp only [evalLetExprBindings, bind, Except.bind] at h
    cases h1 : evalExpr fnEnv (fun _ => true) e st ex with
    | error _ => rw [h1] at h; cases h
    | ok q =>
      rcases q with ⟨rv, s1⟩; rw [h1] at h; dsimp only at h
      obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ e a b ex hP.1) h1
      exact envAllocLt_evalLets_ef rest hP.2 (envAllocLt_set_val_ef hE (evalExpr_allocLt ex hP.1 hE h1)) h

theorem ef_append_free {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} {φ φ' : AllocId → Option AllocId}
    {dead : AllocId → Prop} {I I' : BufPtr → Prop} {eOpt eOrig : Env}
    {stOpt stOpt1 stOrig stOrig' : RuntimeState} {s s1 : Stmt} {sym : Var}
    {bSym : BufferVal} {idF : AllocId}
    (hEval1 : EvalStmt rtEnv eOpt stOpt s1 (.ok stOpt1))
    (hSt : EfCompState n₀ φ dead I stOpt stOrig) (hSt1 : EfCompState n₀ φ' dead I' stOpt1 stOrig')
    (hSub : ∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2)
    (hEvOrig : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I s stOrig' I')
    (hWf : stmtSyncWellFormed s = true) (hV : EnvValRel φ eOpt eOrig)
    (hNd : ¬ dead idF) (hGe : n₀ ≤ idF.id) (hLive : stOpt.heap.isLive idF = true)
    (hLk : eOpt.lookupBuf sym = some bSym) (hBk : bSym.backing = .alloc idF) :
    ∃ stOpt2, EvalStmt rtEnv eOpt stOpt (.block [s1, freeCheckStmt sym]) (.ok stOpt2) ∧
      EfCompState n₀ φ' (fun x => dead x ∨ x = idF) I' stOpt2 stOrig' ∧
      stOpt1.heap.allocs.length ≤ stOpt2.heap.allocs.length := by
  have hEx2 : ∃ id2, φ idF = some id2 := by
    have hv := hV sym; unfold Env.lookupBuf at hLk
    cases h1 : eOpt sym with
    | none => simp [h1] at hLk
    | some rv1 =>
      rw [h1] at hLk hv; cases rv1 <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk
      cases h2 : eOrig sym with
      | none => rw [h2] at hv; exact hv.elim
      | some rv2 =>
        rw [h2] at hv; cases rv2 <;> simp [ValRel] at hv
        rename_i b2; have hb := hv.2.2.2
        cases hbk2 : b2.backing <;> simp [hBk, hbk2, BackingRel] at hb; exact ⟨_, hb⟩
  obtain ⟨id2, hφ2⟩ := hEx2
  have hLt2 := (hSt.heap_rel.dom_lt idF id2 hφ2).2
  have hLvOrig := (efHeapRel_isLive hSt.heap_rel hφ2 hNd).symm.trans hLive
  have hLvOrig' := (evalStmtSemInit_preserves_live_all hRef (sizeOf s)).1 s le_rfl hWf hEvOrig |>.2 id2 hLt2 hLvOrig
  have hLv1 : stOpt1.heap.isLive idF = true := (efHeapRel_isLive hSt1.heap_rel (hSub idF id2 hφ2) hNd).trans hLvOrig'
  unfold Heap.isLive at hLv1
  cases hg1 : stOpt1.heap.get? idF with
  | none => simp [hg1] at hLv1
  | some a1 =>
    simp only [hg1] at hLv1
    have hg1' : stOpt1.heap.allocs[idF.id]? = some a1 := hg1
    have hFree : stOpt1.heap.free idF = some ⟨stOpt1.heap.allocs.set idF.id { a1 with alive := false }⟩ := by
      unfold Heap.free; simp [hg1', hLv1]
    have hEvFree : evalExpr rtEnv.exprFns (fun _ => true) eOpt stOpt1 (.intrinsic .free [some (.var sym)]) =
        .ok (.int 1, { stOpt1 with heap := ⟨stOpt1.heap.allocs.set idF.id { a1 with alive := false }⟩ }) := by
      simp [evalExpr, hLk, hBk, hFree]
    refine ⟨{ stOpt1 with heap := ⟨stOpt1.heap.allocs.set idF.id { a1 with alive := false }⟩ },
      .block (.cons_ok hEval1 (.cons_ok (.check_pass hEvFree rfl) (.nil _ _))),
      ⟨efHeapRel_earlyFree hSt1.heap_rel hGe hFree, hSt1.sems_rel, hSt1.init_lt, hSt1.trace_eq, hSt1.token_eq⟩,
      by simp⟩

theorem ef_step_makeBuffer_header {φ : AllocId → Option AllocId} {dead : AllocId → Prop}
    {fnEnv : PureExprEnv} {eOpt eOrig : Env} {stOpt stOrig : RuntimeState}
    {sym : Var} {base? es? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {elemSize : Int} {baseValOrig? : Option RuntimeVal} {rawDims : List DimVal} {bufOrig : BufferVal}
    (hWf : isPureOptExpr base? = true ∧ isPureOptExpr es? = true ∧ dims.all isPureDimExpr = true)
    (hV : EnvValRel φ eOpt eOrig) (hAv : EnvAvoidsDead dead eOpt (.makeBuffer sym base? es? dims body))
    (hEs : evalOptIntExpr fnEnv (fun _ => true) eOrig stOrig es? 0 = .ok (elemSize, stOrig))
    (hBase : match (generalizing := false) base? with | none => baseValOrig? = none | some be => ∃ bv, evalExpr fnEnv (fun _ => true) eOrig stOrig be = .ok (bv, stOrig) ∧ baseValOrig? = some bv)
    (hDs : evalDimExprs fnEnv (fun _ => true) eOrig stOrig dims = .ok (rawDims, stOrig))
    (hMk : buildMakeBufferVal baseValOrig? elemSize rawDims = .ok bufOrig) (hVal : bufOrig.validate = true) :
    ∃ baseValOpt? bufOpt,
      evalOptIntExpr fnEnv (fun _ => true) eOpt stOpt es? 0 = .ok (elemSize, stOpt) ∧
      (match (generalizing := false) base? with | none => baseValOpt? = none ∧ stOpt = stOpt | some be => ∃ bv, evalExpr fnEnv (fun _ => true) eOpt stOpt be = .ok (bv, stOpt) ∧ baseValOpt? = some bv) ∧
      evalDimExprs fnEnv (fun _ => true) eOpt stOpt dims = .ok (rawDims, stOpt) ∧
      buildMakeBufferVal baseValOpt? elemSize rawDims = .ok bufOpt ∧
      bufOpt.validate = true ∧ BufRel φ bufOpt bufOrig ∧
      (∀ d, dead d → ¬ ValHasAllocId d (.buf bufOpt)) ∧
      (∀ idF names, EnvIdsInNames idF eOpt names → optExprMentionsAny names base? = false → ¬ ValHasAllocId idF (.buf bufOpt)) := by
  have hEsOpt := evalOptIntExpr_rel_rev_ef (stOpt := stOpt) hWf.2.1 hV hEs
  have hDsOpt := evalDimExprs_rel_rev_ef (stOpt := stOpt) hWf.2.2 hV hDs
  cases base? with
  | none =>
    subst hBase
    have hBR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := none) (baseOrig? := none) elemSize rawDims trivial
    rw [hMk] at hBR
    refine ⟨none, bufOrig, hEsOpt, ⟨rfl, rfl⟩, hDsOpt, hMk, hVal, hBR, fun d _ hHas => ?_, fun idF _ _ _ hHas => ?_⟩
    · obtain ⟨_, h, _⟩ := buildMakeBufferVal_alloc_ef hMk hHas; cases h
    · obtain ⟨_, h, _⟩ := buildMakeBufferVal_alloc_ef hMk hHas; cases h
  | some be =>
    obtain ⟨bvOrig, hEvB, rfl⟩ := hBase
    obtain ⟨bvOpt, hVR, hEvOpt⟩ := evalExpr_rel_rev_ef (stOpt := stOpt) hWf.1 hV hEvB
    have hBR := buildMakeBufferVal_rel (baseOpt? := some bvOpt) (baseOrig? := some bvOrig) elemSize rawDims hVR
    rw [hMk] at hBR
    cases hMkOpt : buildMakeBufferVal (some bvOpt) elemSize rawDims with
    | error _ => rw [hMkOpt] at hBR; cases hBR
    | ok bufOpt =>
      rw [hMkOpt] at hBR
      have hValOpt : bufOpt.validate = true := by unfold BufferVal.validate at hVal ⊢; rwa [hBR.1, hBR.2.1]
      refine ⟨some bvOpt, bufOpt, hEsOpt, ⟨bvOpt, hEvOpt, rfl⟩, hDsOpt, hMkOpt, hValOpt, hBR, fun d hd hHas => ?_, fun idF names hIn hNoM hHas => ?_⟩
      · obtain ⟨_, hEq, hBv⟩ := buildMakeBufferVal_alloc_ef hMkOpt hHas; cases Option.some.inj hEq
        exact evalExpr_noAllocId fnEnv (fun _ => true) d be eOpt stOpt stOpt bvOpt hWf.1
          (fun u rvu hu hM hId => by
            have hF := hAv u rvu hu ⟨d, hd, hId⟩; simp [stmtMentionsVar, hM] at hF) hEvOpt hBv
      · obtain ⟨_, hEq, hBv⟩ := buildMakeBufferVal_alloc_ef hMkOpt hHas; cases Option.some.inj hEq
        exact evalExpr_noAllocId fnEnv (fun _ => true) idF be eOpt stOpt stOpt bvOpt hWf.1
          (fun u rvu hu hM hId => by
            have hF := optExprMentionsAny_false_iff.mp hNoM u (hIn u rvu hu hId); simp [hM] at hF) hEvOpt hBv

end Slinky.Builder
