/-
Semantic heap-step (`HeapStepSound`) and semaphore-step (`SemStepSound`) commutation primitives,
plus instantiations for `cbSpec`, `execCopyStmt`, and `evalSyncCheck`.
-/

module

public import Slinky.Builder.Concurrency.Embed
public import Slinky.Builder.ViewLemmas.Basic

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Semantic Heap & Semaphore Commutation Primitives -/

abbrev PhysCell := AllocId × Coord

def AllocMetaEq (a₁ a₂ : Alloc) : Prop :=
  a₁.dims = a₂.dims ∧ a₁.elemSize = a₂.elemSize ∧ a₁.storage = a₂.storage ∧ a₁.alive = a₂.alive

def HeapMetaEqOn (L : AllocId → Prop) (h₁ h₂ : Heap) : Prop :=
  ∀ id, L id →
    (h₁.get? id = none ∧ h₂.get? id = none) ∨
    (∃ a₁ a₂, h₁.get? id = some a₁ ∧ h₂.get? id = some a₂ ∧ AllocMetaEq a₁ a₂)

def HeapDimsEqOn (L : AllocId → Prop) (hRef h : Heap) : Prop :=
  ∀ id, L id →
    (hRef.get? id = none ∧ h.get? id = none) ∨
    (∃ a₀ a, hRef.get? id = some a₀ ∧ h.get? id = some a ∧ a.dims = a₀.dims)

def HeapCellsEqOn (R : PhysCell → Prop) (h₁ h₂ : Heap) : Prop :=
  ∀ id a₁ a₂ key, R (id, key) → h₁.get? id = some a₁ → h₂.get? id = some a₂ →
    a₁.cells key = a₂.cells key

/-- Semantic footprint soundness for a heap-modifying operation `step h h'` with read set `R`,
    write over-approximation `W`, and touched-allocation domain `L`. -/
structure HeapStepSound (step : Heap → Heap → Prop)
    (R W : PhysCell → Prop) (L : AllocId → Prop) : Prop where
  r_sub_l : ∀ id key, R (id, key) → L id
  w_sub_l : ∀ id key, W (id, key) → L id
  preserves_len : ∀ {h h'}, step h h' → h'.allocs.length = h.allocs.length
  preserves_meta : ∀ {h h'}, step h h' → ∀ id a, h.get? id = some a →
    ∃ a', h'.get? id = some a' ∧ AllocMetaEq a a'
  write_confined : ∀ {h h'}, step h h' → ∀ id a a' key,
    h.get? id = some a → h'.get? id = some a' → ¬ W (id, key) → a'.cells key = a.cells key
  transport : ∀ {h₁ h₁' h₂}, step h₁ h₁' →
    HeapMetaEqOn L h₁ h₂ → HeapCellsEqOn R h₁ h₂ →
    ∃ h₂', step h₂ h₂' ∧
      ∀ id a₁ a₁' a₂ a₂' key, W (id, key) →
        h₁.get? id = some a₁ → h₁'.get? id = some a₁' →
        h₂.get? id = some a₂ → h₂'.get? id = some a₂' →
        a₂'.cells key = a₁'.cells key ∨ (a₁'.cells key = a₁.cells key ∧ a₂'.cells key = a₂.cells key)

theorem alloc_ext_of_meta_cells {a₁ a₂ : Alloc} (hM : AllocMetaEq a₁ a₂)
    (hC : ∀ key, a₁.cells key = a₂.cells key) : a₁ = a₂ := by
  cases a₁; cases a₂; rcases hM with ⟨rfl, rfl, rfl, rfl⟩
  congr 1; funext key; exact hC key

theorem heap_ext_of_get? {h₁ h₂ : Heap} (hLen : h₁.allocs.length = h₂.allocs.length)
    (hGet : ∀ id a₁ a₂, h₁.get? id = some a₁ → h₂.get? id = some a₂ → a₁ = a₂) : h₁ = h₂ := by
  cases h₁ with | mk l₁ => cases h₂ with | mk l₂ =>
  congr 1; refine List.ext_getElem hLen fun i hi1 hi2 => ?_
  exact hGet ⟨i⟩ l₁[i] l₂[i] (List.getElem?_eq_getElem hi1) (List.getElem?_eq_getElem hi2)

theorem heapMetaEqOn_of_preserves {L : AllocId → Prop} {h₁ h₂ : Heap}
    (hLen : h₂.allocs.length = h₁.allocs.length)
    (hM : ∀ id a, h₁.get? id = some a → ∃ a', h₂.get? id = some a' ∧ AllocMetaEq a a') :
    HeapMetaEqOn L h₁ h₂ := by
  intro id _
  cases hg1 : h₁.get? id with
  | none =>
    have hGe : h₁.allocs.length ≤ id.id := List.getElem?_eq_none_iff.mp hg1
    exact Or.inl ⟨rfl, List.getElem?_eq_none (by omega)⟩
  | some a₁ =>
    obtain ⟨a₂, hg2, hm⟩ := hM id a₁ hg1
    exact Or.inr ⟨a₁, a₂, rfl, hg2, hm⟩

theorem heapMetaEqOn_symm {L : AllocId → Prop} {h₁ h₂ : Heap} (h : HeapMetaEqOn L h₁ h₂) :
    HeapMetaEqOn L h₂ h₁ := fun id hid => by
  rcases h id hid with ⟨h1, h2⟩ | ⟨a1, a2, h1, h2, hm⟩
  · exact Or.inl ⟨h2, h1⟩
  · exact Or.inr ⟨a2, a1, h2, h1, ⟨hm.1.symm, hm.2.1.symm, hm.2.2.1.symm, hm.2.2.2.symm⟩⟩

theorem heapDimsEqOn_refl (L : AllocId → Prop) (h : Heap) : HeapDimsEqOn L h h := fun id _ => by
  cases h.get? id with
  | none => exact Or.inl ⟨rfl, rfl⟩
  | some a => exact Or.inr ⟨a, a, rfl, rfl, rfl⟩

theorem heapDimsEqOn_of_meta {L : AllocId → Prop} {hRef h₁ h₂ : Heap}
    (hD : HeapDimsEqOn L hRef h₁) (hM : HeapMetaEqOn L h₁ h₂) : HeapDimsEqOn L hRef h₂ := by
  intro id hid
  rcases hD id hid with ⟨h0, h1⟩ | ⟨a₀, a₁, h0, h1, hd⟩
  · rcases hM id hid with ⟨_, h2⟩ | ⟨a1', _, h1', _, _⟩
    · exact Or.inl ⟨h0, h2⟩
    · rw [h1] at h1'; cases h1'
  · rcases hM id hid with ⟨h1', _⟩ | ⟨a1', a₂, h1', h2, hm⟩
    · rw [h1] at h1'; cases h1'
    · rw [h1] at h1'; cases h1'; exact Or.inr ⟨a₀, a₂, h0, h2, hm.1.symm.trans hd⟩

theorem heapStepSound_commute {f₁ f₂ : Heap → Heap → Prop}
    {R₁ W₁ R₂ W₂ : PhysCell → Prop} {L₁ L₂ : AllocId → Prop}
    (hS₁ : HeapStepSound f₁ R₁ W₁ L₁) (hS₂ : HeapStepSound f₂ R₂ W₂ L₂)
    (hD₁ : ∀ p, W₁ p → ¬ R₂ p ∧ ¬ W₂ p) (hD₂ : ∀ p, W₂ p → ¬ R₁ p ∧ ¬ W₁ p)
    {h₀ h₁ h₂ : Heap} (hf₁ : f₁ h₀ h₁) (hf₂ : f₂ h₁ h₂) :
    ∃ h₁', f₂ h₀ h₁' ∧ f₁ h₁' h₂ := by
  have hM01 : HeapMetaEqOn L₂ h₁ h₀ :=
    heapMetaEqOn_symm (heapMetaEqOn_of_preserves (hS₁.preserves_len hf₁) (hS₁.preserves_meta hf₁))
  have hC01 : HeapCellsEqOn R₂ h₁ h₀ := fun id a1 a0 key hr hg1 hg0 =>
    hS₁.write_confined hf₁ id a0 a1 key hg0 hg1 (fun hw => (hD₁ _ hw).1 hr)
  obtain ⟨h₁', hf₂', hW₂Eq⟩ := hS₂.transport hf₂ hM01 hC01
  have hM01' : HeapMetaEqOn L₁ h₀ h₁' :=
    heapMetaEqOn_of_preserves (hS₂.preserves_len hf₂') (hS₂.preserves_meta hf₂')
  have hC01' : HeapCellsEqOn R₁ h₀ h₁' := fun id a0 a1' key hr hg0 hg1' =>
    (hS₂.write_confined hf₂' id a0 a1' key hg0 hg1' (fun hw => (hD₂ _ hw).1 hr)).symm
  obtain ⟨h₂', hf₁', hW₁Eq⟩ := hS₁.transport hf₁ hM01' hC01'
  have hEq : h₂' = h₂ := by
    refine heap_ext_of_get?
      (by rw [hS₁.preserves_len hf₁', hS₂.preserves_len hf₂', hS₂.preserves_len hf₂, hS₁.preserves_len hf₁]) ?_
    intro id a2' a2 hg2' hg2
    have hLt0 : id.id < h₀.allocs.length := by
      have := (List.getElem?_eq_some_iff.mp hg2).1
      rw [hS₂.preserves_len hf₂, hS₁.preserves_len hf₁] at this; exact this
    obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hLt0⟩
    obtain ⟨a1, hg1, hm01⟩ := hS₁.preserves_meta hf₁ id a0 hg0
    obtain ⟨a2_, hg2_, hm12⟩ := hS₂.preserves_meta hf₂ id a1 hg1
    rw [hg2] at hg2_; cases hg2_
    obtain ⟨a1', hg1', hm01'⟩ := hS₂.preserves_meta hf₂' id a0 hg0
    obtain ⟨a2'_, hg2'_, hm1'2'⟩ := hS₁.preserves_meta hf₁' id a1' hg1'
    rw [hg2'] at hg2'_; cases hg2'_
    refine alloc_ext_of_meta_cells
      ⟨by rw [← hm1'2'.1, ← hm01'.1, hm01.1, hm12.1],
       by rw [← hm1'2'.2.1, ← hm01'.2.1, hm01.2.1, hm12.2.1],
       by rw [← hm1'2'.2.2.1, ← hm01'.2.2.1, hm01.2.2.1, hm12.2.2.1],
       by rw [← hm1'2'.2.2.2, ← hm01'.2.2.2, hm01.2.2.2, hm12.2.2.2]⟩ (fun key => ?_)
    by_cases hw1 : W₁ (id, key)
    · have hnw2 := (hD₁ _ hw1).2
      have h12 := hS₂.write_confined hf₂ id a1 a2 key hg1 hg2 hnw2
      have h01' := hS₂.write_confined hf₂' id a0 a1' key hg0 hg1' hnw2
      rcases hW₁Eq id a0 a1 a1' a2' key hw1 hg0 hg1 hg1' hg2' with hSame | ⟨hUn1, hUn2⟩
      · rw [hSame, h12]
      · rw [hUn2, h01', ← hUn1, h12]
    · by_cases hw2 : W₂ (id, key)
      · have h2'1' := hS₁.write_confined hf₁' id a1' a2' key hg1' hg2' hw1
        have h10 := hS₁.write_confined hf₁ id a0 a1 key hg0 hg1 hw1
        rcases hW₂Eq id a1 a2 a0 a1' key hw2 hg1 hg2 hg0 hg1' with hSame | ⟨hUn1, hUn2⟩
        · rw [h2'1', hSame]
        · rw [h2'1', hUn2, ← h10, ← hUn1]
      · rw [hS₁.write_confined hf₁' id a1' a2' key hg1' hg2' hw1,
            hS₂.write_confined hf₂' id a0 a1' key hg0 hg1' hw2,
            hS₂.write_confined hf₂ id a1 a2 key hg1 hg2 hw2,
            hS₁.write_confined hf₁ id a0 a1 key hg0 hg1 hw1]
  exact ⟨h₁', hf₂', hEq ▸ hf₁'⟩

theorem freeIfAlive_length (h : Heap) (id : AllocId) :
    (h.freeIfAlive id).allocs.length = h.allocs.length := by
  unfold Heap.freeIfAlive
  cases h.allocs[id.id]? with
  | none => rfl
  | some a => dsimp only; cases a.alive <;> simp

theorem freeIfAlive_get?_ne (h : Heap) {id id' : AllocId} (hNe : id' ≠ id) :
    (h.freeIfAlive id).get? id' = h.get? id' := by
  unfold Heap.freeIfAlive Heap.get?
  cases h.allocs[id.id]? with
  | none => rfl
  | some a =>
    dsimp only; cases a.alive with
    | false => rfl
    | true => exact List.getElem?_set_ne (fun heq => hNe (by cases id; cases id'; simp_all))

theorem freeIfAlive_get?_self (h : Heap) (id : AllocId) :
    (h.freeIfAlive id).get? id = (h.get? id).map fun a => { a with alive := false } := by
  unfold Heap.freeIfAlive Heap.get?
  cases hg : h.allocs[id.id]? with
  | none => simp [hg]
  | some a =>
    have hLt := (List.getElem?_eq_some_iff.mp hg).1
    dsimp only; cases ha : a.alive with
    | true => simp [List.getElem?_set_self hLt]
    | false => cases a with | mk _ _ _ al _ => dsimp only at ha; subst ha; simp [hg]

theorem freeIfAlive_comm (h : Heap) (id₁ id₂ : AllocId) :
    (h.freeIfAlive id₁).freeIfAlive id₂ = (h.freeIfAlive id₂).freeIfAlive id₁ := by
  refine heap_ext_of_get? (by simp [freeIfAlive_length]) (fun id a1 a2 hg1 hg2 => ?_)
  by_cases h1 : id = id₁
  · subst h1
    by_cases h2 : id = id₂
    · subst h2; rw [hg1] at hg2; exact Option.some.inj hg2
    · rw [freeIfAlive_get?_ne _ h2, freeIfAlive_get?_self] at hg1
      rw [freeIfAlive_get?_self, freeIfAlive_get?_ne _ h2] at hg2
      rw [hg1] at hg2; exact Option.some.inj hg2
  · by_cases h2 : id = id₂
    · subst h2
      rw [freeIfAlive_get?_self, freeIfAlive_get?_ne _ h1] at hg1
      rw [freeIfAlive_get?_ne _ h1, freeIfAlive_get?_self] at hg2
      rw [hg1] at hg2; exact Option.some.inj hg2
    · rw [freeIfAlive_get?_ne _ h2, freeIfAlive_get?_ne _ h1] at hg1
      rw [freeIfAlive_get?_ne _ h1, freeIfAlive_get?_ne _ h2] at hg2
      rw [hg1] at hg2; exact Option.some.inj hg2

theorem freeIfAlive_alloc_comm (h : Heap) {fid : AllocId} (hLt : fid.id < h.allocs.length)
    (dims : List DimVal) (es : Int) (stg : MemoryType) :
    let (aid, buf, h1) := h.alloc dims es stg
    (h.freeIfAlive fid).alloc dims es stg = (aid, buf, h1.freeIfAlive fid) := by
  simp only [Heap.alloc, freeIfAlive_length, Prod.mk.injEq, true_and]
  refine heap_ext_of_get? (by simp [freeIfAlive_length]) (fun id a1 a2 hg1 hg2 => ?_)
  by_cases hEq : id = fid
  · subst hEq
    simp only [Heap.get?] at hg1 hg2
    rw [List.getElem?_append_left (by rw [freeIfAlive_length]; exact hLt)] at hg1
    change ((Heap.mk (h.allocs ++ [Alloc.empty dims es stg])).freeIfAlive id).get? id = some a2 at hg2
    rw [freeIfAlive_get?_self] at hg2
    change (h.freeIfAlive id).get? id = some a1 at hg1
    rw [freeIfAlive_get?_self] at hg1
    simp only [Heap.get?, List.getElem?_append_left hLt] at hg2
    simp only [Heap.get?] at hg1
    rw [hg1] at hg2; exact Option.some.inj hg2
  · change ((Heap.mk (h.allocs ++ [Alloc.empty dims es stg])).freeIfAlive fid).get? id = some a2 at hg2
    rw [freeIfAlive_get?_ne _ hEq] at hg2
    by_cases hOld : id.id < h.allocs.length
    · rw [Heap.get?, List.getElem?_append_left (by rw [freeIfAlive_length]; exact hOld)] at hg1
      change (h.freeIfAlive fid).get? id = some a1 at hg1
      rw [freeIfAlive_get?_ne _ hEq] at hg1
      simp only [Heap.get?, List.getElem?_append_left hOld] at hg2
      simp only [Heap.get?] at hg1
      rw [hg1] at hg2; exact Option.some.inj hg2
    · rw [Heap.get?, List.getElem?_append_right (by rw [freeIfAlive_length]; omega), freeIfAlive_length] at hg1
      rw [Heap.get?, List.getElem?_append_right (by omega)] at hg2
      rw [hg1] at hg2; exact Option.some.inj hg2

theorem heapStepSound_commute_free_lr {f : Heap → Heap → Prop}
    {R W : PhysCell → Prop} {L : AllocId → Prop} (hS : HeapStepSound f R W L)
    {fid : AllocId} (hNotL : ¬ L fid) {h₀ h₁ : Heap} (hf : f h₀ h₁) :
    f (h₀.freeIfAlive fid) (h₁.freeIfAlive fid) := by
  have hM : HeapMetaEqOn L h₀ (h₀.freeIfAlive fid) := fun id hid => by
    have hNe : id ≠ fid := fun heq => hNotL (heq ▸ hid)
    rw [freeIfAlive_get?_ne _ hNe]
    cases h₀.get? id with
    | none => exact Or.inl ⟨rfl, rfl⟩
    | some a => exact Or.inr ⟨a, a, rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
  have hC : HeapCellsEqOn R h₀ (h₀.freeIfAlive fid) := fun id a1 a2 key hr hg1 hg2 => by
    have hNe : id ≠ fid := fun heq => hNotL (heq ▸ hS.r_sub_l id key hr)
    rw [freeIfAlive_get?_ne _ hNe, hg1, Option.some.injEq] at hg2; subst hg2; rfl
  obtain ⟨h₂, hf2, hWEq⟩ := hS.transport hf hM hC
  have hEq : h₂ = h₁.freeIfAlive fid := by
    refine heap_ext_of_get?
      (by rw [hS.preserves_len hf2, freeIfAlive_length, freeIfAlive_length, hS.preserves_len hf]) ?_
    intro id a2 a1f hg2 hg1f
    by_cases hEqId : id = fid
    · subst hEqId
      have hLt0 : id.id < h₀.allocs.length := by
        have := (List.getElem?_eq_some_iff.mp hg2).1
        rw [hS.preserves_len hf2, freeIfAlive_length] at this; exact this
      obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hLt0⟩
      obtain ⟨a1, hg1, hm01⟩ := hS.preserves_meta hf id a0 hg0
      have hg0f : (h₀.freeIfAlive id).get? id = some { a0 with alive := false } := by
        rw [freeIfAlive_get?_self, hg0]; rfl
      obtain ⟨a2_, hg2_, hm0f2⟩ := hS.preserves_meta hf2 id _ hg0f
      rw [hg2] at hg2_; cases hg2_
      rw [freeIfAlive_get?_self, hg1, Option.map_some, Option.some.injEq] at hg1f; subst hg1f
      refine alloc_ext_of_meta_cells
        ⟨by rw [← hm0f2.1, hm01.1], by rw [← hm0f2.2.1, hm01.2.1],
         by rw [← hm0f2.2.2.1, hm01.2.2.1], by rw [← hm0f2.2.2.2]⟩ (fun key => ?_)
      have hNW : ¬ W (id, key) := fun hw => hNotL (hS.w_sub_l id key hw)
      rw [hS.write_confined hf2 id _ a2 key hg0f hg2 hNW,
          hS.write_confined hf id a0 a1 key hg0 hg1 hNW]
    · rw [freeIfAlive_get?_ne _ hEqId] at hg1f
      have hLt0 : id.id < h₀.allocs.length := by
        have := (List.getElem?_eq_some_iff.mp hg1f).1; rw [hS.preserves_len hf] at this; exact this
      obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hLt0⟩
      have hg0f : (h₀.freeIfAlive fid).get? id = some a0 := by rw [freeIfAlive_get?_ne _ hEqId]; exact hg0
      obtain ⟨a1_, hg1_, hm01⟩ := hS.preserves_meta hf id a0 hg0
      rw [hg1f] at hg1_; cases hg1_
      obtain ⟨a2_, hg2_, hm02⟩ := hS.preserves_meta hf2 id a0 hg0f
      rw [hg2] at hg2_; cases hg2_
      refine alloc_ext_of_meta_cells
        ⟨by rw [← hm02.1, hm01.1], by rw [← hm02.2.1, hm01.2.1],
         by rw [← hm02.2.2.1, hm01.2.2.1], by rw [← hm02.2.2.2, hm01.2.2.2]⟩ (fun key => ?_)
      by_cases hw : W (id, key)
      · rcases hWEq id a0 a1f a0 a2 key hw hg0 hg1f hg0f hg2 with hSame | ⟨hU1, hU2⟩
        · exact hSame
        · rw [hU2, hU1]
      · rw [hS.write_confined hf2 id a0 a2 key hg0f hg2 hw,
            hS.write_confined hf id a0 a1f key hg0 hg1f hw]
  exact hEq ▸ hf2

theorem heapStepSound_commute_free_rl {f : Heap → Heap → Prop}
    {R W : PhysCell → Prop} {L : AllocId → Prop} (hS : HeapStepSound f R W L)
    {fid : AllocId} (hNotL : ¬ L fid) {h₀ h₂ : Heap} (hf : f (h₀.freeIfAlive fid) h₂) :
    ∃ h₁', f h₀ h₁' ∧ h₁'.freeIfAlive fid = h₂ := by
  have hM : HeapMetaEqOn L (h₀.freeIfAlive fid) h₀ := fun id hid => by
    have hNe : id ≠ fid := fun heq => hNotL (heq ▸ hid)
    rw [freeIfAlive_get?_ne _ hNe]
    cases h₀.get? id with
    | none => exact Or.inl ⟨rfl, rfl⟩
    | some a => exact Or.inr ⟨a, a, rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
  have hC : HeapCellsEqOn R (h₀.freeIfAlive fid) h₀ := fun id a1 a2 key hr hg1 hg2 => by
    have hNe : id ≠ fid := fun heq => hNotL (heq ▸ hS.r_sub_l id key hr)
    rw [freeIfAlive_get?_ne _ hNe, hg2, Option.some.injEq] at hg1; subst hg1; rfl
  obtain ⟨h₁', hf1', hWEq⟩ := hS.transport hf hM hC
  refine ⟨h₁', hf1', ?_⟩
  refine heap_ext_of_get?
    (by rw [freeIfAlive_length, hS.preserves_len hf1', hS.preserves_len hf, freeIfAlive_length]) ?_
  intro id a1f a2 hg1f hg2
  by_cases hEqId : id = fid
  · subst hEqId
    have hLt0 : id.id < h₀.allocs.length := by
      have := (List.getElem?_eq_some_iff.mp hg1f).1
      rw [freeIfAlive_length, hS.preserves_len hf1'] at this; exact this
    obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hLt0⟩
    obtain ⟨a1', hg1', hm01'⟩ := hS.preserves_meta hf1' id a0 hg0
    rw [freeIfAlive_get?_self, hg1', Option.map_some, Option.some.injEq] at hg1f; subst hg1f
    have hg0f : (h₀.freeIfAlive id).get? id = some { a0 with alive := false } := by
      rw [freeIfAlive_get?_self, hg0]; rfl
    obtain ⟨a2_, hg2_, hm0f2⟩ := hS.preserves_meta hf id _ hg0f
    rw [hg2] at hg2_; cases hg2_
    refine alloc_ext_of_meta_cells
      ⟨by rw [← hm01'.1, hm0f2.1], by rw [← hm01'.2.1, hm0f2.2.1],
       by rw [← hm01'.2.2.1, hm0f2.2.2.1], by rw [hm0f2.2.2.2]⟩ (fun key => ?_)
    have hNW : ¬ W (id, key) := fun hw => hNotL (hS.w_sub_l id key hw)
    rw [hS.write_confined hf1' id a0 a1' key hg0 hg1' hNW,
        hS.write_confined hf id _ a2 key hg0f hg2 hNW]
  · rw [freeIfAlive_get?_ne _ hEqId] at hg1f
    have hLt0 : id.id < h₀.allocs.length := by
      have := (List.getElem?_eq_some_iff.mp hg1f).1; rw [hS.preserves_len hf1'] at this; exact this
    obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hLt0⟩
    have hg0f : (h₀.freeIfAlive fid).get? id = some a0 := by rw [freeIfAlive_get?_ne _ hEqId]; exact hg0
    obtain ⟨a1'_, hg1'_, hm01'⟩ := hS.preserves_meta hf1' id a0 hg0
    rw [hg1f] at hg1'_; cases hg1'_
    obtain ⟨a2_, hg2_, hm02⟩ := hS.preserves_meta hf id a0 hg0f
    rw [hg2] at hg2_; cases hg2_
    refine alloc_ext_of_meta_cells
      ⟨by rw [← hm01'.1, hm02.1], by rw [← hm01'.2.1, hm02.2.1],
       by rw [← hm01'.2.2.1, hm02.2.2.1], by rw [← hm01'.2.2.2, hm02.2.2.2]⟩ (fun key => ?_)
    by_cases hw : W (id, key)
    · rcases hWEq id a0 a2 a0 a1f key hw hg0f hg2 hg0 hg1f with hSame | ⟨hU1, hU2⟩
      · exact hSame
      · rw [hU2, hU1]
    · rw [hS.write_confined hf1' id a0 a1f key hg0 hg1f hw,
          hS.write_confined hf id a0 a2 key hg0f hg2 hw]

theorem heapStepSound_commute_alloc_lr {f : Heap → Heap → Prop}
    {R W : PhysCell → Prop} {L : AllocId → Prop} (hS : HeapStepSound f R W L)
    {h₀ h₁ : Heap} (hf : f h₀ h₁) (hLBd : ∀ id, L id → id.id < h₀.allocs.length)
    (dims : List DimVal) (es : Int) (stg : MemoryType) :
    let (id, buf, h₂) := h₁.alloc dims es stg
    let (id', buf', h₁') := h₀.alloc dims es stg
    id' = id ∧ buf' = buf ∧ f h₁' h₂ := by
  have hLen := hS.preserves_len hf
  have hM : HeapMetaEqOn L h₀ (h₀.alloc dims es stg).2.2 := fun id hid => by
    rw [Heap.get?_alloc_old _ _ _ _ (hLBd id hid)]
    cases h₀.get? id with
    | none => exact Or.inl ⟨rfl, rfl⟩
    | some a => exact Or.inr ⟨a, a, rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
  have hC : HeapCellsEqOn R h₀ (h₀.alloc dims es stg).2.2 := fun id a1 a2 key hr hg1 hg2 => by
    rw [Heap.get?_alloc_old _ _ _ _ (hLBd id (hS.r_sub_l id key hr)), hg1, Option.some.injEq] at hg2
    subst hg2; rfl
  obtain ⟨h₂', hf2', hWEq⟩ := hS.transport hf hM hC
  refine ⟨by simp [hLen], by simp [hLen], ?_⟩
  have hEq : h₂' = (h₁.alloc dims es stg).2.2 := by
    refine heap_ext_of_get?
      (by rw [hS.preserves_len hf2']; simp [Heap.alloc, hLen]) ?_
    intro id a2' a2 hg2' hg2
    by_cases hOld : id.id < h₀.allocs.length
    · rw [Heap.get?_alloc_old _ _ _ _ (hLen ▸ hOld)] at hg2
      obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hOld⟩
      have hg0a : (h₀.alloc dims es stg).2.2.get? id = some a0 := by
        rw [Heap.get?_alloc_old _ _ _ _ hOld]; exact hg0
      obtain ⟨a1_, hg1_, hm01⟩ := hS.preserves_meta hf id a0 hg0
      rw [hg2] at hg1_; cases hg1_
      obtain ⟨a2'_, hg2'_, hm02'⟩ := hS.preserves_meta hf2' id a0 hg0a
      rw [hg2'] at hg2'_; cases hg2'_
      refine alloc_ext_of_meta_cells
        ⟨by rw [← hm02'.1, hm01.1], by rw [← hm02'.2.1, hm01.2.1],
         by rw [← hm02'.2.2.1, hm01.2.2.1], by rw [← hm02'.2.2.2, hm01.2.2.2]⟩ (fun key => ?_)
      by_cases hw : W (id, key)
      · rcases hWEq id a0 a2 a0 a2' key hw hg0 hg2 hg0a hg2' with hSame | ⟨hU1, hU2⟩
        · exact hSame
        · rw [hU2, hU1]
      · rw [hS.write_confined hf2' id a0 a2' key hg0a hg2' hw,
            hS.write_confined hf id a0 a2 key hg0 hg2 hw]
    · have hLt2 : id.id < h₀.allocs.length + 1 := by
        have := (List.getElem?_eq_some_iff.mp hg2').1
        rw [hS.preserves_len hf2'] at this; simpa [Heap.alloc] using this
      have hIdEq : id = ⟨h₀.allocs.length⟩ := by cases id; simp_all; omega
      subst hIdEq
      have hg0a : (h₀.alloc dims es stg).2.2.get? ⟨h₀.allocs.length⟩ = some (Alloc.empty dims es stg) :=
        Heap.get?_alloc_self h₀ dims es stg
      have hg1a : (h₁.alloc dims es stg).2.2.get? ⟨h₀.allocs.length⟩ = some (Alloc.empty dims es stg) := by
        rw [← hLen]; exact Heap.get?_alloc_self h₁ dims es stg
      rw [hg1a, Option.some.injEq] at hg2; subst hg2
      obtain ⟨a2'_, hg2'_, hm⟩ := hS.preserves_meta hf2' _ _ hg0a
      rw [hg2'] at hg2'_; cases hg2'_
      refine alloc_ext_of_meta_cells ⟨hm.1.symm, hm.2.1.symm, hm.2.2.1.symm, hm.2.2.2.symm⟩ (fun key => ?_)
      have hNW : ¬ W (⟨h₀.allocs.length⟩, key) := fun hw => by have := hLBd _ (hS.w_sub_l _ _ hw); omega
      exact hS.write_confined hf2' _ _ a2' key hg0a hg2' hNW
  change f _ (h₁.alloc dims es stg).2.2; rw [← hEq]; exact hf2'

theorem heapStepSound_commute_alloc_rl {f : Heap → Heap → Prop}
    {R W : PhysCell → Prop} {L : AllocId → Prop} (hS : HeapStepSound f R W L)
    {h₀ h₂ : Heap} (hLBd : ∀ id, L id → id.id < h₀.allocs.length)
    (dims : List DimVal) (es : Int) (stg : MemoryType)
    (hf : f (h₀.alloc dims es stg).2.2 h₂) :
    ∃ h₁', f h₀ h₁' ∧
      let (id, buf, _) := h₀.alloc dims es stg
      h₁'.alloc dims es stg = (id, buf, h₂) := by
  have hM : HeapMetaEqOn L (h₀.alloc dims es stg).2.2 h₀ := fun id hid => by
    rw [Heap.get?_alloc_old _ _ _ _ (hLBd id hid)]
    cases h₀.get? id with
    | none => exact Or.inl ⟨rfl, rfl⟩
    | some a => exact Or.inr ⟨a, a, rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
  have hC : HeapCellsEqOn R (h₀.alloc dims es stg).2.2 h₀ := fun id a1 a2 key hr hg1 hg2 => by
    rw [Heap.get?_alloc_old _ _ _ _ (hLBd id (hS.r_sub_l id key hr)), hg2, Option.some.injEq] at hg1
    subst hg1; rfl
  obtain ⟨h₁', hf1', hWEq⟩ := hS.transport hf hM hC
  have hLen1' := hS.preserves_len hf1'
  refine ⟨h₁', hf1', ?_⟩
  simp only [Heap.alloc, hLen1', Prod.mk.injEq, true_and]
  refine heap_ext_of_get?
    (by rw [hS.preserves_len hf]; simp [Heap.alloc, hLen1']) ?_
  intro id a1a a2 hg1a hg2
  by_cases hOld : id.id < h₀.allocs.length
  · have hg1' : h₁'.get? id = some a1a := by
      simpa [Heap.get?, List.getElem?_append_left (hLen1'.symm ▸ hOld)] using hg1a
    obtain ⟨a0, hg0⟩ : ∃ a0, h₀.get? id = some a0 := ⟨_, List.getElem?_eq_getElem hOld⟩
    have hg0a : (h₀.alloc dims es stg).2.2.get? id = some a0 := by
      rw [Heap.get?_alloc_old _ _ _ _ hOld]; exact hg0
    obtain ⟨a1'_, hg1'_, hm01'⟩ := hS.preserves_meta hf1' id a0 hg0
    rw [hg1'] at hg1'_; cases hg1'_
    obtain ⟨a2_, hg2_, hm02⟩ := hS.preserves_meta hf id a0 hg0a
    rw [hg2] at hg2_; cases hg2_
    refine alloc_ext_of_meta_cells
      ⟨by rw [← hm01'.1, hm02.1], by rw [← hm01'.2.1, hm02.2.1],
       by rw [← hm01'.2.2.1, hm02.2.2.1], by rw [← hm01'.2.2.2, hm02.2.2.2]⟩ (fun key => ?_)
    by_cases hw : W (id, key)
    · rcases hWEq id a0 a2 a0 a1a key hw hg0a hg2 hg0 hg1' with hSame | ⟨hU1, hU2⟩
      · exact hSame
      · rw [hU2, hU1]
    · rw [hS.write_confined hf1' id a0 a1a key hg0 hg1' hw,
          hS.write_confined hf id a0 a2 key hg0a hg2 hw]
  · have hLt2 : id.id < h₀.allocs.length + 1 := by
      have := (List.getElem?_eq_some_iff.mp hg2).1
      rw [hS.preserves_len hf] at this; simpa [Heap.alloc] using this
    have hIdEq : id = ⟨h₀.allocs.length⟩ := by cases id; simp_all; omega
    subst hIdEq
    have hg1'a : (h₁'.alloc dims es stg).2.2.get? ⟨h₀.allocs.length⟩ = some (Alloc.empty dims es stg) := by
      rw [← hLen1']; exact Heap.get?_alloc_self h₁' dims es stg
    change (h₁'.alloc dims es stg).2.2.get? ⟨h₀.allocs.length⟩ = some a1a at hg1a
    rw [hg1'a, Option.some.injEq] at hg1a; subst hg1a
    have hg0a : (h₀.alloc dims es stg).2.2.get? ⟨h₀.allocs.length⟩ = some (Alloc.empty dims es stg) :=
      Heap.get?_alloc_self h₀ dims es stg
    obtain ⟨a2_, hg2_, hm⟩ := hS.preserves_meta hf _ _ hg0a
    rw [hg2] at hg2_; cases hg2_
    refine alloc_ext_of_meta_cells hm (fun key => ?_)
    have hNW : ¬ W (⟨h₀.allocs.length⟩, key) := fun hw => by have := hLBd _ (hS.w_sub_l _ _ hw); omega
    exact (hS.write_confined hf _ _ a2 key hg0a hg2 hNW).symm

/-! #### Instantiation for `cbSpec`, `execCopyStmt`, and `evalSyncCheck` -/

/-- Read-locality certificate for a `callStmt` evaluated via `cbSpec opSpec`. -/
def CallReadLocality (opSpec : OpSpec) (inBufs outBufs : List BufferVal) (scalars : List Int)
    (hRef : Heap) (R : PhysCell → Prop) (L : AllocId → Prop) : Prop :=
  ∀ h₁ h₂, HeapDimsEqOn L hRef h₁ → HeapMetaEqOn L h₁ h₂ → HeapCellsEqOn R h₁ h₂ →
    ∀ j ob c, outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ob.ContainsCoord c →
      opSpec scalars (inBufs.map (readMathBuf h₁)) j c =
      opSpec scalars (inBufs.map (readMathBuf h₂)) j c

def callLiveIds (inBufs outBufs : List BufferVal) : AllocId → Prop :=
  fun id => ∃ b ∈ inBufs ++ outBufs, b.backing = .alloc id

theorem cbSpec_heapStepSound {opSpec : OpSpec} {inBufs outBufs : List BufferVal}
    {scalars : List Int} {hRef : Heap} {R W : PhysCell → Prop} {L : AllocId → Prop}
    (hLoc : CallReadLocality opSpec inBufs outBufs scalars hRef R L)
    (hRSub : ∀ id key, R (id, key) → L id) (hWSub : ∀ id key, W (id, key) → L id)
    (hLInOut : ∀ id, callLiveIds inBufs outBufs id → L id)
    (hWCov : ∀ id a key, hRef.get? id = some a → CellInWrittenRegion outBufs id a.dims key → W (id, key)) :
    HeapStepSound
      (fun h h' => HeapDimsEqOn L hRef h ∧ cbSpec opSpec inBufs outBufs scalars h = .ok h')
      R W L where
  r_sub_l := hRSub
  w_sub_l := hWSub
  preserves_len {h h'} hOk := by
    rcases hOk with ⟨_, hOk⟩; simp only [cbSpec] at hOk; split at hOk
    · cases hOk; exact applySpecWrites_length opSpec inBufs outBufs scalars h
    · cases hOk
  preserves_meta {h h'} hOk id a hg := by
    rcases hOk with ⟨_, hOk⟩; simp only [cbSpec] at hOk; split at hOk
    · cases hOk
      refine ⟨_, by rw [applySpecWrites_get?, hg]; rfl, ?_⟩
      cases ha : a.alive <;> simp [ha, AllocMetaEq]
    · cases hOk
  write_confined {h h'} hOk id a a' key hg hg' hNW := by
    rcases hOk with ⟨hD, hOk⟩; simp only [cbSpec] at hOk; split at hOk
    · cases hOk
      rw [applySpecWrites_get?, hg, Option.map_some, Option.some.injEq] at hg'; subst hg'
      cases ha : a.alive with
      | false => simp
      | true =>
        simp only [↓reduceIte]
        split
        · rename_i hw; rcases hw with ⟨j, ob, c, hGet, hBk, hNE, hCont, hFold⟩
          have hLId : L id := hLInOut id ⟨ob, List.mem_append_right _ (List.mem_of_getElem? hGet), hBk⟩
          rcases hD id hLId with ⟨_, hN⟩ | ⟨a₀, a_, hRefG, hg_, hDims⟩
          · rw [hg] at hN; cases hN
          · rw [hg] at hg_; cases hg_
            exact False.elim (hNW (hWCov id a₀ key hRefG
              ⟨ob, List.mem_of_getElem? hGet, hBk, hNE, c, hCont, hDims ▸ hFold⟩))
        · rfl
    · cases hOk
  transport {h₁ h₁' h₂} hOk hMeta hCells := by
    rcases hOk with ⟨hD1, hOk⟩
    have hPost1 : CallbackPost opSpec inBufs outBufs scalars h₁ h₁' ∧
        h₁' = applySpecWrites opSpec inBufs outBufs scalars h₁ := by
      simp only [cbSpec] at hOk; split at hOk
      · cases hOk; exact ⟨‹_›, rfl⟩
      · cases hOk
    rcases hPost1 with ⟨hP1, rfl⟩
    let h₂' := applySpecWrites opSpec inBufs outBufs scalars h₂
    have hMetaOut : ∀ ob ∈ outBufs, ∀ id, ob.backing = .alloc id →
        (h₁.get? id = none ∧ h₂.get? id = none) ∨
        (∃ a₁ a₂, h₁.get? id = some a₁ ∧ h₂.get? id = some a₂ ∧ AllocMetaEq a₁ a₂) :=
      fun ob hob id hbk => hMeta id (hLInOut id ⟨ob, List.mem_append_right _ hob, hbk⟩)
    have hPost2 : CallbackPost opSpec inBufs outBufs scalars h₂ h₂' := by
      refine ⟨?_, ?_, ?_⟩
      · intro j ob hGet hNN hNE c hCont
        have hEq1 := hP1.1 j ob hGet hNN hNE c hCont
        have hOpEq := hLoc h₁ h₂ hD1 hMeta hCells j ob c hGet hNN hNE hCont
        rw [← hOpEq, ← hEq1]
        unfold Heap.readBuf
        have hC : ob.containsCoord c = true := (containsCoord_iff ob c).mpr hCont
        simp only [hC, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases hBk : ob.backing with
        | none | const _ => rfl
        | alloc id =>
          rcases hMetaOut ob (List.mem_of_getElem? hGet) id hBk with ⟨g1, g2⟩ | ⟨a1, a2, g1, g2, hm⟩
          · simp [h₂', applySpecWrites_get?, g1, g2]
          · rcases a1 with ⟨d1, es1, s1, al1, c1⟩; rcases a2 with ⟨d2, es2, s2, al2, c2⟩
            rcases hm with ⟨rfl, rfl, rfl, rfl⟩
            simp only [h₂', applySpecWrites_get?, g1, g2, Option.map_some]
            cases al1 with
            | false => rfl
            | true =>
              simp only [↓reduceIte, Alloc.read]
              have hWit : ∃ (j' : Nat) (ob' : BufferVal) (c' : Coord),
                  outBufs[j']? = some ob' ∧ ob'.backing = .alloc id ∧
                  ob'.isEmpty = false ∧ ob'.ContainsCoord c' ∧
                  foldCoord d1 (ob'.toAllocCoord c') = foldCoord d1 (ob.toAllocCoord c) :=
                ⟨j, ob, c, hGet, hBk, hNE, hCont, rfl⟩
              simp only [hWit, ↓reduceDIte]
              let hChOb := hWit.choose_spec.choose
              let hCh := hWit.choose_spec.choose_spec
              have hChNN : hChOb.isNull = false := by
                unfold BufferVal.isNull; rw [hCh.choose_spec.2.1]; rfl
              exact (hLoc h₁ h₂ hD1 hMeta hCells hWit.choose hChOb hCh.choose
                hCh.choose_spec.1 hChNN hCh.choose_spec.2.2.1 hCh.choose_spec.2.2.2.1).symm
      · intro ob id a hMem hBk hg
        refine ⟨_, by rw [applySpecWrites_get?, hg]; rfl, ?_⟩
        cases ha : a.alive with
        | false => simp [ha]
        | true =>
          refine ⟨by simp [ha], by simp [ha], by simp [ha], by simp [ha], fun key hNot => ?_⟩
          simp only [ha, ↓reduceIte]; split
          · rename_i hw; rcases hw with ⟨j, ob', c', hG', hBk', hNE', hC', hF'⟩
            exact False.elim (hNot ⟨ob', List.mem_of_getElem? hG', hBk', hNE', c', hC', hF'⟩)
          · rfl
      · intro id a hNot hg
        rw [applySpecWrites_get?, hg, Option.map_some, Option.some.injEq]
        cases ha : a.alive with
        | false => rfl
        | true =>
          simp only [↓reduceIte]; rcases a with ⟨_, _, _, al, _⟩; dsimp only at ha; subst ha; congr 1; funext key; split
          · rename_i hw; rcases hw with ⟨j, ob', _, hG', hBk', _⟩
            exact False.elim (hNot (List.mem_filterMap.mpr ⟨ob', List.mem_of_getElem? hG', by simp [BufferVal.allocId?, BufBacking.allocId?, hBk']⟩))
          · rfl
    refine ⟨h₂', ⟨heapDimsEqOn_of_meta hD1 hMeta, by simp [cbSpec, h₂', hPost2]⟩,
      fun id a1 a1' a2 a2' key hw hg1 hg1' hg2 hg2' => ?_⟩
    rcases hMeta id (hWSub id key hw) with ⟨g1, _⟩ | ⟨a1_, a2_, g1, g2, hm⟩
    · rw [hg1] at g1; cases g1
    · rw [hg1] at g1; cases g1; rw [hg2] at g2; cases g2
      rw [applySpecWrites_get?, hg1, Option.map_some, Option.some.injEq] at hg1'; subst hg1'
      rw [applySpecWrites_get?, hg2, Option.map_some, Option.some.injEq] at hg2'; subst hg2'
      rcases a1 with ⟨d1, es1, s1, al1, c1⟩; rcases a2 with ⟨d2, es2, s2, al2, c2⟩
      rcases hm with ⟨rfl, rfl, rfl, rfl⟩
      cases al1 with
      | false => exact Or.inr ⟨rfl, rfl⟩
      | true =>
        simp only [↓reduceIte]
        by_cases hwWit : ∃ (j : Nat) (ob : BufferVal) (c : Coord), outBufs[j]? = some ob ∧
            ob.backing = .alloc id ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
            foldCoord d1 (ob.toAllocCoord c) = key
        · simp only [hwWit, ↓reduceDIte]
          let hChOb := hwWit.choose_spec.choose
          let hCh := hwWit.choose_spec.choose_spec
          have hChNN : hChOb.isNull = false := by
            unfold BufferVal.isNull; rw [hCh.choose_spec.2.1]; rfl
          exact Or.inl (hLoc h₁ h₂ hD1 hMeta hCells hwWit.choose hChOb hCh.choose
            hCh.choose_spec.1 hChNN hCh.choose_spec.2.2.1 hCh.choose_spec.2.2.2.1).symm
        · simp only [hwWit, ↓reduceDIte]; exact Or.inr ⟨trivial, trivial⟩

def copyLiveIds (src dst : BufferVal) (pad? : Option BufferVal) : AllocId → Prop :=
  fun id => src.backing = .alloc id ∨ dst.backing = .alloc id ∨
    ∃ pb, pad? = some pb ∧ pb.backing = .alloc id

def copyReadCells (fnEnv : PureExprEnv) (env : Env) (src : BufferVal) (srcX : List Expr)
    (dst : BufferVal) (dstX : List Var) (pad? : Option BufferVal) (hRef : Heap) : PhysCell → Prop :=
  fun (id, key) =>
    dst.isEmpty = false ∧ dst.isNull = false ∧
    ∃ c ∈ Box.allCoords dst.domain, ∃ cSrc,
      srcX.mapM (evalPureInt fnEnv (bindOutputCoords env dstX c)) = .ok cSrc ∧
      ((src.backing = .alloc id ∧ src.isNull = false ∧ src.ContainsCoord cSrc ∧
          ∃ a, hRef.get? id = some a ∧ foldCoord a.dims (src.toAllocCoord cSrc) = key) ∨
       (¬ (src.isNull = false ∧ src.ContainsCoord cSrc) ∧
          ∃ pb, pad? = some pb ∧ pb.backing = .alloc id ∧ pb.isNull = false ∧ pb.ContainsCoord c ∧
            ∃ a, hRef.get? id = some a ∧ foldCoord a.dims (pb.toAllocCoord c) = key))

def copyWriteCells (dst : BufferVal) (hRef : Heap) : PhysCell → Prop :=
  fun (id, key) =>
    dst.backing = .alloc id ∧ dst.isEmpty = false ∧ dst.isNull = false ∧
    ∃ a c, hRef.get? id = some a ∧ dst.ContainsCoord c ∧ foldCoord a.dims (dst.toAllocCoord c) = key

private theorem writeBuf_meta_and_cells {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hw : h.writeBuf b c v = some h') :
    h'.allocs.length = h.allocs.length ∧
    (∀ id a, h.get? id = some a → ∃ a', h'.get? id = some a' ∧ AllocMetaEq a a') ∧
    ∃ id a, b.backing = .alloc id ∧ b.ContainsCoord c ∧ h.get? id = some a ∧ a.alive = true ∧
      (∀ id' a' a'', h.get? id' = some a' → h'.get? id' = some a'' → ∀ key,
        (id' = id ∧ key = foldCoord a.dims (b.toAllocCoord c) ∧ a''.cells key = some v) ∨
        ((id' ≠ id ∨ key ≠ foldCoord a.dims (b.toAllocCoord c)) ∧ a''.cells key = a'.cells key)) := by
  unfold Heap.writeBuf at hw
  cases hC : b.containsCoord c with
  | false => simp [hC] at hw
  | true =>
    simp only [hC, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hw
    cases hBk : b.backing with
    | none | const _ => simp [hBk] at hw
    | alloc id =>
      simp only [hBk] at hw
      cases hg : h.get? id with
      | none => simp [hg] at hw
      | some a =>
        simp only [hg] at hw
        cases ha : a.alive with
        | false => simp [ha] at hw
        | true =>
          simp only [ha, ↓reduceIte, Option.some.injEq] at hw; subst hw
          have hLt := (List.getElem?_eq_some_iff.mp hg).1
          refine ⟨by simp, fun id' a' hg' => ?_, id, a, rfl, (containsCoord_iff b c).mp hC, hg, ha, ?_⟩
          · by_cases heq : id' = id
            · subst heq; rw [hg, Option.some.injEq] at hg'; subst hg'
              exact ⟨a.write (b.toAllocCoord c) v, by simp [Heap.get?, List.getElem?_set_self hLt], ⟨rfl, rfl, rfl, rfl⟩⟩
            · have hIdNe : id.id ≠ id'.id := fun h => heq (by cases id; cases id'; simp_all)
              exact ⟨a', by simpa [Heap.get?, List.getElem?_set_ne hIdNe] using hg', ⟨rfl, rfl, rfl, rfl⟩⟩
          · intro id' a' a'' hg' hg'' key
            by_cases heq : id' = id
            · subst heq; rw [hg, Option.some.injEq] at hg'; subst hg'
              simp only [Heap.get?, List.getElem?_set_self hLt, Option.some.injEq] at hg''; subst hg''
              unfold Alloc.write; dsimp only
              by_cases hk : key = foldCoord a.dims (b.toAllocCoord c)
              · subst hk; exact Or.inl ⟨rfl, rfl, by simp⟩
              · exact Or.inr ⟨Or.inr hk, by simp [beq_false_of_ne hk]⟩
            · have hIdNe : id.id ≠ id'.id := fun h => heq (by cases id; cases id'; simp_all)
              simp only [Heap.get?, List.getElem?_set_ne hIdNe] at hg''
              change h.get? id' = some a'' at hg''
              rw [hg', Option.some.injEq] at hg''; subst hg''
              exact Or.inr ⟨Or.inl heq, rfl⟩

private theorem evalIntExprList_ok_iff_pure {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} :
    ∀ {es : List Expr} {vals : List Int} {st' : RuntimeState}, isPureExprList es = true →
      (evalIntExprList fnEnv td env st es = .ok (vals, st') ↔
        es.mapM (evalPureInt fnEnv env) = .ok vals ∧ st' = st)
  | [], vals, st', _ => by
    simp only [evalIntExprList, List.mapM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq]; tauto
  | e :: rest, vals, st', hP => by
    simp only [isPureExprList, Bool.and_eq_true] at hP
    rw [evalIntExprList, List.mapM_cons]
    simp only [bind, Except.bind, pure, Except.pure, evalExpr_eq_evalPureExpr hP.1]
    conv_rhs => rw [evalPureInt]
    simp only [bind, Except.bind]
    cases evalPureExpr fnEnv env e with
    | error _ => simp [Except.map]
    | ok rv =>
      cases rv with
      | ptr _ | buf _ | task _ => simp [Except.map]
      | int n =>
        dsimp only [Except.map]
        cases hL : evalIntExprList fnEnv td env st rest with
        | error _ =>
          constructor
          · intro h; cases h
          · rintro ⟨hM, rfl⟩
            cases hR : rest.mapM (evalPureInt fnEnv env) with
            | error _ => rw [hR] at hM; cases hM
            | ok rs =>
              have hOk := (evalIntExprList_ok_iff_pure (td := td) (st := st') hP.2).mpr ⟨hR, rfl⟩
              rw [hOk] at hL; cases hL
        | ok pr =>
          rcases pr with ⟨rs, sr⟩
          obtain ⟨hR, rfl⟩ := (evalIntExprList_ok_iff_pure hP.2).mp hL
          rw [hR]; simp only [Except.ok.injEq, Prod.mk.injEq]; tauto

theorem execCopyStmt_heapStepSound {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {sems : Semaphores} {src dst : BufferVal} {srcX : List Expr} {dstX : List Var}
    {pad? : Option BufferVal} {hRef : Heap} (hP : isPureExprList srcX = true) :
    HeapStepSound
      (fun h h' =>
        HeapDimsEqOn (copyLiveIds src dst pad?) hRef h ∧
        execCopyStmt fnEnv td env ⟨h, sems, [], 0⟩ src srcX dst dstX pad? = .ok ⟨h', sems, [], 0⟩)
      (copyReadCells fnEnv env src srcX dst dstX pad? hRef)
      (copyWriteCells dst hRef)
      (copyLiveIds src dst pad?) := by
  let L := copyLiveIds src dst pad?
  let R := copyReadCells fnEnv env src srcX dst dstX pad? hRef
  let W := copyWriteCells dst hRef
  have hStepProps : ∀ {c : Coord} {h h' : Heap},
      c ∈ Box.allCoords dst.domain → dst.isEmpty = false → dst.isNull = false →
      HeapDimsEqOn L hRef h →
      execCopyStep fnEnv td env src dst srcX dstX pad? ⟨h, sems, [], 0⟩ c = .ok ⟨h', sems, [], 0⟩ →
      h'.allocs.length = h.allocs.length ∧
      (∀ id a, h.get? id = some a → ∃ a', h'.get? id = some a' ∧ AllocMetaEq a a') ∧
      (∀ id a a' key, h.get? id = some a → h'.get? id = some a' → ¬ W (id, key) → a'.cells key = a.cells key) := by
    intro c h h' hc hNE hNN hD hSt
    unfold execCopyStep at hSt; simp only [bind, Except.bind] at hSt
    cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) ⟨h, sems, [], 0⟩ srcX with
    | error _ => rw [hEv] at hSt; cases hSt
    | ok pr =>
      rcases pr with ⟨cSrc, st1⟩; rw [hEv] at hSt
      obtain ⟨_, rfl⟩ := (evalIntExprList_ok_iff_pure hP).mp hEv
      dsimp only at hSt
      have hWrite : ∀ {v : Val}, h.writeBuf dst c v = some h' →
          h'.allocs.length = h.allocs.length ∧
          (∀ id a, h.get? id = some a → ∃ a', h'.get? id = some a' ∧ AllocMetaEq a a') ∧
          (∀ id a a' key, h.get? id = some a → h'.get? id = some a' → ¬ W (id, key) → a'.cells key = a.cells key) := fun hw => by
        obtain ⟨hLen, hMeta, id, a, hBk, hCont, hg, _, hCells⟩ := writeBuf_meta_and_cells hw
        refine ⟨hLen, hMeta, fun id' a' a'' key hg' hg'' hNW => ?_⟩
        rcases hCells id' a' a'' hg' hg'' key with ⟨rfl, rfl, _⟩ | ⟨_, hEq⟩
        · rcases hD id' (Or.inr (Or.inl hBk)) with ⟨_, hN⟩ | ⟨a₀, a_, hRefG, hg_, hDims⟩
          · rw [hg] at hN; cases hN
          · rw [hg] at hg_; cases hg_
            exact False.elim (hNW ⟨hBk, hNE, hNN, a₀, c, hRefG, hCont, congrArg (fun d => foldCoord d _) hDims.symm⟩)
        · exact hEq
      split at hSt
      · cases hR : h.readBuf src cSrc with
        | none => rw [hR] at hSt; cases hSt
        | some v =>
          rw [hR] at hSt; dsimp only at hSt
          cases hw : h.writeBuf dst c v with
          | none => rw [hw] at hSt; cases hSt
          | some h1 => rw [hw] at hSt; cases hSt; exact hWrite hw
      · cases hPad : pad? with
        | none => rw [hPad] at hSt; cases hSt; exact ⟨rfl, fun _ a hg => ⟨a, hg, ⟨rfl, rfl, rfl, rfl⟩⟩, fun _ _ _ _ h1 h2 _ => by rw [h1] at h2; cases h2; rfl⟩
        | some pb =>
          rw [hPad] at hSt; dsimp only at hSt; split at hSt
          · cases hR : h.readBuf pb c with
            | none => rw [hR] at hSt; cases hSt
            | some v =>
              rw [hR] at hSt; dsimp only at hSt
              cases hw : h.writeBuf dst c v with
              | none => rw [hw] at hSt; cases hSt
              | some h1 => rw [hw] at hSt; cases hSt; exact hWrite hw
          · cases hSt
  have hStepSems : ∀ {c : Coord} {st st' : RuntimeState},
      execCopyStep fnEnv td env src dst srcX dstX pad? st c = .ok st' →
      st'.sems = st.sems ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken := by
    intro c st st' hSt
    unfold execCopyStep at hSt; simp only [bind, Except.bind] at hSt
    cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) st srcX with
    | error _ => rw [hEv] at hSt; cases hSt
    | ok pr =>
      rcases pr with ⟨cSrc, st1⟩; rw [hEv] at hSt
      obtain ⟨_, hStEq⟩ := (evalIntExprList_ok_iff_pure hP).mp hEv; subst hStEq
      dsimp only at hSt
      split at hSt
      · cases hR : st1.heap.readBuf src cSrc with
        | none => rw [hR] at hSt; cases hSt
        | some v =>
          rw [hR] at hSt; dsimp only at hSt
          cases hw : st1.heap.writeBuf dst c v with
          | none => rw [hw] at hSt; cases hSt
          | some _ => rw [hw] at hSt; cases hSt; exact ⟨rfl, rfl, rfl⟩
      · cases hPad : pad? with
        | none => rw [hPad] at hSt; cases hSt; exact ⟨rfl, rfl, rfl⟩
        | some pb =>
          rw [hPad] at hSt; dsimp only at hSt; split at hSt
          · cases hR : st1.heap.readBuf pb c with
            | none => rw [hR] at hSt; cases hSt
            | some v =>
              rw [hR] at hSt; dsimp only at hSt
              cases hw : st1.heap.writeBuf dst c v with
              | none => rw [hw] at hSt; cases hSt
              | some _ => rw [hw] at hSt; cases hSt; exact ⟨rfl, rfl, rfl⟩
          · cases hSt
  have hFoldProps : ∀ (cs : List Coord) (h h' : Heap),
      (∀ c ∈ cs, c ∈ Box.allCoords dst.domain) → dst.isEmpty = false → dst.isNull = false →
      HeapDimsEqOn L hRef h →
      cs.foldlM (execCopyStep fnEnv td env src dst srcX dstX pad?) ⟨h, sems, [], 0⟩ = .ok ⟨h', sems, [], 0⟩ →
      h'.allocs.length = h.allocs.length ∧
      (∀ id a, h.get? id = some a → ∃ a', h'.get? id = some a' ∧ AllocMetaEq a a') ∧
      (∀ id a a' key, h.get? id = some a → h'.get? id = some a' → ¬ W (id, key) → a'.cells key = a.cells key) := by
    intro cs; induction cs with
    | nil =>
      intro h h' _ _ _ _ hF; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, RuntimeState.mk.injEq] at hF
      rcases hF with ⟨rfl, _, _, _⟩
      exact ⟨rfl, fun _ a hg => ⟨a, hg, ⟨rfl, rfl, rfl, rfl⟩⟩, fun _ _ _ _ h1 h2 _ => by rw [h1] at h2; cases h2; rfl⟩
    | cons c rest ih =>
      intro h h' hIn hNE hNN hD hF
      simp only [List.foldlM_cons, bind, Except.bind] at hF
      cases hs1 : execCopyStep fnEnv td env src dst srcX dstX pad? ⟨h, sems, [], 0⟩ c with
      | error _ => rw [hs1] at hF; cases hF
      | ok st1 =>
        rw [hs1] at hF; obtain ⟨hsm1, ht1, hn1⟩ := hStepSems hs1
        rcases st1 with ⟨h1, s1, tr1, nt1⟩; simp only at hsm1 ht1 hn1; subst hsm1 ht1 hn1
        obtain ⟨hL1, hM1, hW1⟩ := hStepProps (hIn c List.mem_cons_self) hNE hNN hD hs1
        have hD1 := heapDimsEqOn_of_meta hD (heapMetaEqOn_of_preserves hL1 hM1)
        obtain ⟨hL2, hM2, hW2⟩ := ih h1 h' (fun x hx => hIn x (List.mem_cons_of_mem _ hx)) hNE hNN hD1 hF
        refine ⟨hL2.trans hL1, fun id a hg => ?_, fun id a a' key hg hg' hNW => ?_⟩
        · obtain ⟨a1, hg1, hm1⟩ := hM1 id a hg; obtain ⟨a2, hg2, hm2⟩ := hM2 id a1 hg1
          exact ⟨a2, hg2, ⟨hm1.1.trans hm2.1, hm1.2.1.trans hm2.2.1, hm1.2.2.1.trans hm2.2.2.1, hm1.2.2.2.trans hm2.2.2.2⟩⟩
        · obtain ⟨a1, hg1, _⟩ := hM1 id a hg
          exact (hW2 id a1 a' key hg1 hg' hNW).trans (hW1 id a a1 key hg hg1 hNW)
  have hStepTransport : ∀ {c : Coord} {h1 h1' h2 : Heap} {P : PhysCell → Prop},
      c ∈ Box.allCoords dst.domain → dst.isEmpty = false → dst.isNull = false →
      HeapDimsEqOn L hRef h1 → HeapMetaEqOn L h1 h2 →
      HeapCellsEqOn (fun p => R p ∨ P p) h1 h2 →
      execCopyStep fnEnv td env src dst srcX dstX pad? ⟨h1, sems, [], 0⟩ c = .ok ⟨h1', sems, [], 0⟩ →
      ∃ h2', execCopyStep fnEnv td env src dst srcX dstX pad? ⟨h2, sems, [], 0⟩ c = .ok ⟨h2', sems, [], 0⟩ ∧
        HeapMetaEqOn L h1' h2' ∧
        (∀ id a1 a1' a2 a2' key, h1.get? id = some a1 → h1'.get? id = some a1' →
          h2.get? id = some a2 → h2'.get? id = some a2' →
          a2'.cells key = a1'.cells key ∨ (a1'.cells key = a1.cells key ∧ a2'.cells key = a2.cells key)) := by
    intro c h1 h1' h2 P hc hNE hNN hD1 hMeta hCells hSt
    have hReadEq : ∀ {b : BufferVal} {coord : Coord},
        (∀ id, b.backing = .alloc id → L id) →
        (∀ id a0, b.backing = .alloc id → b.isNull = false → b.ContainsCoord coord →
          hRef.get? id = some a0 → R (id, foldCoord a0.dims (b.toAllocCoord coord))) →
        h2.readBuf b coord = h1.readBuf b coord := by
      intro b coord hBL hBR
      unfold Heap.readBuf
      cases hC : b.containsCoord coord with
      | false => rfl
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases hBk : b.backing with
        | none | const _ => rfl
        | alloc id =>
          rcases hMeta id (hBL id hBk) with ⟨g1, g2⟩ | ⟨a1, a2, g1, g2, hm⟩
          · simp [g1, g2]
          · simp only [g1, g2, hm.2.2.2]
            cases a2.alive with
            | false => rfl
            | true =>
              simp only [↓reduceIte, Alloc.read, hm.1]
              rcases hD1 id (hBL id hBk) with ⟨_, hN⟩ | ⟨a0, a1_, hRefG, g1_, hd1⟩
              · rw [g1] at hN; cases hN
              · rw [g1] at g1_; cases g1_
                have hInR := hBR id a0 hBk (by unfold BufferVal.isNull; rw [hBk]; rfl) ((containsCoord_iff b coord).mp hC) hRefG
                rw [← hm.1, hd1]
                exact (hCells id a1 a2 _ (Or.inl hInR) g1 g2).symm
    have hWriteTransport : ∀ {v : Val}, h1.writeBuf dst c v = some h1' →
        ∃ h2', h2.writeBuf dst c v = some h2' ∧
          HeapMetaEqOn L h1' h2' ∧
          (∀ id a1 a1' a2 a2' key, h1.get? id = some a1 → h1'.get? id = some a1' →
            h2.get? id = some a2 → h2'.get? id = some a2' →
            a2'.cells key = a1'.cells key ∨ (a1'.cells key = a1.cells key ∧ a2'.cells key = a2.cells key)) := by
      intro v hw1
      obtain ⟨hL1, hM1, idD, aD1, hBkD, hContD, hgD1, haD1, hCells1⟩ := writeBuf_meta_and_cells hw1
      rcases hMeta idD (Or.inr (Or.inl hBkD)) with ⟨g1, _⟩ | ⟨a1_, aD2, g1, hgD2, hmD⟩
      · rw [hgD1] at g1; cases g1
      · rw [hgD1] at g1; cases g1
        have haD2 : aD2.alive = true := hmD.2.2.2 ▸ haD1
        have hw2 : h2.writeBuf dst c v = some ⟨h2.allocs.set idD.id (aD2.write (dst.toAllocCoord c) v)⟩ := by
          unfold Heap.writeBuf
          simp only [(containsCoord_iff dst c).mpr hContD, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hBkD, hgD2, haD2]
        obtain ⟨hL2, hM2, idD2, aD2_, hBkD2, _, hgD2_, _, hCells2⟩ := writeBuf_meta_and_cells hw2
        rw [hBkD, BufBacking.alloc.injEq] at hBkD2; subst hBkD2
        rw [hgD2, Option.some.injEq] at hgD2_; subst hgD2_
        refine ⟨_, hw2, ?_, ?_⟩
        · intro id hid
          rcases hMeta id hid with ⟨g1, g2⟩ | ⟨a1, a2, g1, g2, hm⟩
          · have hGe1 := List.getElem?_eq_none_iff.mp g1; have hGe2 := List.getElem?_eq_none_iff.mp g2
            exact Or.inl ⟨List.getElem?_eq_none (by rw [hL1]; omega), List.getElem?_eq_none (by rw [hL2]; omega)⟩
          · obtain ⟨a1', g1', hm1⟩ := hM1 id a1 g1; obtain ⟨a2', g2', hm2⟩ := hM2 id a2 g2
            exact Or.inr ⟨a1', a2', g1', g2',
              ⟨by rw [← hm1.1, hm.1, hm2.1], by rw [← hm1.2.1, hm.2.1, hm2.2.1],
               by rw [← hm1.2.2.1, hm.2.2.1, hm2.2.2.1], by rw [← hm1.2.2.2, hm.2.2.2, hm2.2.2.2]⟩⟩
        · intro id a1 a1' a2 a2' key hg1 hg1' hg2 hg2'
          rcases hCells1 id a1 a1' hg1 hg1' key with ⟨rfl, rfl, hV1⟩ | ⟨hNe1, hU1⟩
          · rcases hCells2 id a2 a2' hg2 hg2' _ with ⟨_, _, hV2⟩ | ⟨hNe2, _⟩
            · exact Or.inl (hV2.trans hV1.symm)
            · exfalso; rcases hNe2 with h | h; exact h rfl; exact h (by rw [hmD.1])
          · rcases hCells2 id a2 a2' hg2 hg2' key with ⟨rfl, rfl, _⟩ | ⟨_, hU2⟩
            · exfalso; rcases hNe1 with h | h; exact h rfl; exact h (by rw [hmD.1])
            · exact Or.inr ⟨hU1, hU2⟩
    unfold execCopyStep at hSt ⊢
    simp only [bind, Except.bind] at hSt ⊢
    cases hEv1 : evalIntExprList fnEnv td (bindOutputCoords env dstX c) ⟨h1, sems, [], 0⟩ srcX with
    | error _ => rw [hEv1] at hSt; cases hSt
    | ok pr =>
      rcases pr with ⟨cSrc, st1⟩; rw [hEv1] at hSt
      obtain ⟨hEv, rfl⟩ := (evalIntExprList_ok_iff_pure hP).mp hEv1
      have hEv2 := (evalIntExprList_ok_iff_pure (td := td) (st := ⟨h2, sems, [], 0⟩) hP).mpr ⟨hEv, rfl⟩
      rw [hEv2]; dsimp only at hSt ⊢
      by_cases hSrcIn : (!src.isNull && src.containsCoord cSrc) = true
      · simp only [hSrcIn] at hSt ⊢
        have hREq := hReadEq (b := src) (coord := cSrc) (fun _ h => Or.inl h)
          (fun id a0 hBk hN hC hRefG => ⟨hNE, hNN, c, hc, cSrc, hEv, Or.inl ⟨hBk, hN, hC, a0, hRefG, rfl⟩⟩)
        rw [hREq]
        cases hR : h1.readBuf src cSrc with
        | none => rw [hR] at hSt; cases hSt
        | some v =>
          rw [hR] at hSt; dsimp only at hSt
          cases hw1 : h1.writeBuf dst c v with
          | none => rw [hw1] at hSt; cases hSt
          | some h1_ =>
            rw [hw1] at hSt; cases hSt
            obtain ⟨h2', hw2, hM', hC'⟩ := hWriteTransport hw1
            exact ⟨h2', by simp [hw2], hM', hC'⟩
      · simp only [hSrcIn] at hSt ⊢
        cases hPad : pad? with
        | none =>
          rw [hPad] at hSt; cases hSt
          exact ⟨h2, rfl, hMeta, fun _ _ _ _ _ _ h1a h1b h2a h2b => by
            rw [h1a] at h1b; cases h1b; rw [h2a] at h2b; cases h2b; exact Or.inr ⟨rfl, rfl⟩⟩
        | some pb =>
          rw [hPad] at hSt; dsimp only at hSt ⊢
          by_cases hPadIn : (!pb.isNull && pb.containsCoord c) = true
          · simp only [hPadIn, ↓reduceIte] at hSt ⊢
            have hNotSrc : ¬ (src.isNull = false ∧ src.ContainsCoord cSrc) := by
              rintro ⟨hN, hC⟩; apply hSrcIn
              simp [hN, (containsCoord_iff src cSrc).mpr hC]
            have hREq := hReadEq (b := pb) (coord := c) (fun _ h => Or.inr (Or.inr ⟨pb, hPad, h⟩))
              (fun id a0 hBk hN hC hRefG => ⟨hNE, hNN, c, hc, cSrc, hEv, Or.inr ⟨hNotSrc, pb, hPad, hBk, hN, hC, a0, hRefG, rfl⟩⟩)
            rw [hREq]
            cases hR : h1.readBuf pb c with
            | none => rw [hR] at hSt; cases hSt
            | some v =>
              rw [hR] at hSt; dsimp only at hSt
              cases hw1 : h1.writeBuf dst c v with
              | none => rw [hw1] at hSt; cases hSt
              | some h1_ =>
                rw [hw1] at hSt; cases hSt
                obtain ⟨h2', hw2, hM', hC'⟩ := hWriteTransport hw1
                exact ⟨h2', by simp [hw2], hM', hC'⟩
          · simp only [hPadIn] at hSt; cases hSt
  have hFoldTransport : ∀ (cs : List Coord) (h1 h1' h2 : Heap) (P : PhysCell → Prop),
      (∀ c ∈ cs, c ∈ Box.allCoords dst.domain) → dst.isEmpty = false → dst.isNull = false →
      HeapDimsEqOn L hRef h1 → HeapMetaEqOn L h1 h2 →
      HeapCellsEqOn (fun p => R p ∨ P p) h1 h2 →
      cs.foldlM (execCopyStep fnEnv td env src dst srcX dstX pad?) ⟨h1, sems, [], 0⟩ = .ok ⟨h1', sems, [], 0⟩ →
      ∃ h2', cs.foldlM (execCopyStep fnEnv td env src dst srcX dstX pad?) ⟨h2, sems, [], 0⟩ = .ok ⟨h2', sems, [], 0⟩ ∧
        ∀ id a1 a1' a2 a2' key, h1.get? id = some a1 → h1'.get? id = some a1' →
          h2.get? id = some a2 → h2'.get? id = some a2' →
          a2'.cells key = a1'.cells key ∨ (a1'.cells key = a1.cells key ∧ a2'.cells key = a2.cells key) := by
    intro cs; induction cs with
    | nil =>
      intro h1 h1' h2 _ _ _ _ _ _ _ hF
      simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, RuntimeState.mk.injEq] at hF
      rcases hF with ⟨rfl, _, _, _⟩
      exact ⟨h2, rfl, fun _ _ _ _ _ _ h1a h1b h2a h2b => by
        rw [h1a] at h1b; cases h1b; rw [h2a] at h2b; cases h2b; exact Or.inr ⟨rfl, rfl⟩⟩
    | cons c rest ih =>
      intro h1 h1' h2 P hIn hNE hNN hD1 hMeta hCells hF
      simp only [List.foldlM_cons, bind, Except.bind] at hF ⊢
      cases hs1 : execCopyStep fnEnv td env src dst srcX dstX pad? ⟨h1, sems, [], 0⟩ c with
      | error _ => rw [hs1] at hF; cases hF
      | ok st1 =>
        rw [hs1] at hF; obtain ⟨hs, ht, hn⟩ := hStepSems hs1
        rcases st1 with ⟨h1m, s1, tr1, nt1⟩; simp only at hs ht hn; subst hs ht hn
        obtain ⟨h2m, hs2, hMetaM, hCellStep⟩ :=
          hStepTransport (hIn c List.mem_cons_self) hNE hNN hD1 hMeta hCells hs1
        obtain ⟨hL1, hM1, _⟩ := hStepProps (hIn c List.mem_cons_self) hNE hNN hD1 hs1
        have hD1m := heapDimsEqOn_of_meta hD1 (heapMetaEqOn_of_preserves hL1 hM1)
        have hD2 := heapDimsEqOn_of_meta hD1 hMeta
        obtain ⟨hL2, hM2, _⟩ := hStepProps (hIn c List.mem_cons_self) hNE hNN hD2 hs2
        have hCellsM : HeapCellsEqOn (fun p => R p ∨ P p) h1m h2m := fun id a1m a2m key hrp hg1m hg2m => by
          have hLt1 : id.id < h1.allocs.length := by have := (List.getElem?_eq_some_iff.mp hg1m).1; omega
          have hLt2 : id.id < h2.allocs.length := by have := (List.getElem?_eq_some_iff.mp hg2m).1; omega
          obtain ⟨a1, hg1⟩ : ∃ a1, h1.get? id = some a1 := ⟨_, List.getElem?_eq_getElem hLt1⟩
          obtain ⟨a2, hg2⟩ : ∃ a2, h2.get? id = some a2 := ⟨_, List.getElem?_eq_getElem hLt2⟩
          rcases hCellStep id a1 a1m a2 a2m key hg1 hg1m hg2 hg2m with hEq | ⟨hU1, hU2⟩
          · exact hEq.symm
          · rw [hU1, hU2]; exact hCells id a1 a2 key hrp hg1 hg2
        obtain ⟨h2', hF2, hCellRest⟩ :=
          ih h1m h1' h2m P (fun x hx => hIn x (List.mem_cons_of_mem _ hx)) hNE hNN hD1m hMetaM hCellsM hF
        refine ⟨h2', by simp [hs2, hF2], fun id a1 a1' a2 a2' key hg1 hg1' hg2 hg2' => ?_⟩
        obtain ⟨a1m, hg1m, _⟩ := hM1 id a1 hg1
        obtain ⟨a2m, hg2m, _⟩ := hM2 id a2 hg2
        rcases hCellRest id a1m a1' a2m a2' key hg1m hg1' hg2m hg2' with hEq | ⟨hU1r, hU2r⟩
        · exact Or.inl hEq
        · rcases hCellStep id a1 a1m a2 a2m key hg1 hg1m hg2 hg2m with hEq | ⟨hU1s, hU2s⟩
          · exact Or.inl (by rw [hU2r, hEq, ← hU1r])
          · exact Or.inr ⟨hU1r.trans hU1s, hU2r.trans hU2s⟩
  refine
    { r_sub_l := fun id key hr => by
        rcases hr with ⟨_, _, _, _, _, _, ⟨hBk, _⟩ | ⟨_, pb, hPad, hBk, _⟩⟩
        · exact Or.inl hBk
        · exact Or.inr (Or.inr ⟨pb, hPad, hBk⟩)
      w_sub_l := fun id key hw => Or.inr (Or.inl hw.1)
      preserves_len := fun {h h'} ⟨hD, hOk⟩ => by
        by_cases hE : (dst.isEmpty || dst.isNull) = true
        · simp [execCopyStmt, hE] at hOk; cases hOk; rfl
        · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hE] at hOk
          simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hE
          exact (hFoldProps _ h h' (fun _ h => h) hE.1 hE.2 hD hOk).1
      preserves_meta := fun {h h'} ⟨hD, hOk⟩ => by
        by_cases hE : (dst.isEmpty || dst.isNull) = true
        · simp [execCopyStmt, hE] at hOk; cases hOk; exact fun _ a hg => ⟨a, hg, ⟨rfl, rfl, rfl, rfl⟩⟩
        · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hE] at hOk
          simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hE
          exact (hFoldProps _ h h' (fun _ h => h) hE.1 hE.2 hD hOk).2.1
      write_confined := fun {h h'} ⟨hD, hOk⟩ => by
        by_cases hE : (dst.isEmpty || dst.isNull) = true
        · simp [execCopyStmt, hE] at hOk; cases hOk; exact fun _ _ _ _ h1 h2 _ => by rw [h1] at h2; cases h2; rfl
        · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hE] at hOk
          simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hE
          exact (hFoldProps _ h h' (fun _ h => h) hE.1 hE.2 hD hOk).2.2
      transport := fun {h₁ h₁' h₂} ⟨hD1, hOk⟩ hMeta hCells => by
        by_cases hE : (dst.isEmpty || dst.isNull) = true
        · simp [execCopyStmt, hE] at hOk; cases hOk
          refine ⟨h₂, ⟨heapDimsEqOn_of_meta hD1 hMeta, by unfold execCopyStmt; simp only [hE, ↓reduceIte]; rfl⟩,
            fun _ _ _ _ _ _ _ h1a h1b h2a h2b => by rw [h1a] at h1b; cases h1b; rw [h2a] at h2b; cases h2b; exact Or.inr ⟨rfl, rfl⟩⟩
        · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hE] at hOk
          have hNot := hE; simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hNot
          obtain ⟨h2', hF2, hCell⟩ := hFoldTransport _ h₁ h₁' h₂ (fun _ => False) (fun _ h => h)
            hNot.1 hNot.2 hD1 hMeta (fun id a1 a2 key hr => hCells id a1 a2 key (hr.elim (fun x => x) False.elim)) hOk
          refine ⟨h2', ⟨heapDimsEqOn_of_meta hD1 hMeta, by rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hE]; exact hF2⟩,
            fun id a1 a1' a2 a2' key _ => hCell id a1 a1' a2 a2' key⟩ }

/-- Semantic footprint soundness for a semaphore-modifying operation `step s s'` touching `P`. -/
structure SemStepSound (step : Semaphores → Semaphores → Prop) (P : BufPtr → Prop) : Prop where
  write_confined : ∀ {s s'}, step s s' → ∀ p, ¬ P p → s' p = s p
  transport : ∀ {s₁ s₁' s₂}, step s₁ s₁' → (∀ p, P p → s₂ p = s₁ p) →
    ∃ s₂', step s₂ s₂' ∧ ∀ p, P p → s₂' p = s₁' p

theorem semStepSound_commute {f₁ f₂ : Semaphores → Semaphores → Prop} {P₁ P₂ : BufPtr → Prop}
    (hS₁ : SemStepSound f₁ P₁) (hS₂ : SemStepSound f₂ P₂)
    (hDisj : ∀ p, P₁ p → ¬ P₂ p) {s₀ s₁ s₂ : Semaphores} (hf₁ : f₁ s₀ s₁) (hf₂ : f₂ s₁ s₂) :
    ∃ s₁', f₂ s₀ s₁' ∧ f₁ s₁' s₂ := by
  have hEq01 : ∀ p, P₂ p → s₀ p = s₁ p := fun p hp2 =>
    (hS₁.write_confined hf₁ p (fun hp1 => hDisj p hp1 hp2)).symm
  obtain ⟨s₁', hf₂', hEq2⟩ := hS₂.transport hf₂ hEq01
  have hEq01' : ∀ p, P₁ p → s₁' p = s₀ p := fun p hp1 =>
    hS₂.write_confined hf₂' p (hDisj p hp1)
  obtain ⟨s₂', hf₁', hEq1⟩ := hS₁.transport hf₁ hEq01'
  have hEq : s₂' = s₂ := by
    funext p
    by_cases hp1 : P₁ p
    · rw [hEq1 p hp1, hS₂.write_confined hf₂ p (hDisj p hp1)]
    · by_cases hp2 : P₂ p
      · rw [hS₁.write_confined hf₁' p hp1, hEq2 p hp2]
      · rw [hS₁.write_confined hf₁' p hp1, hS₂.write_confined hf₂' p hp2,
            hS₂.write_confined hf₂ p hp2, hS₁.write_confined hf₁ p hp1]
  exact ⟨s₁', hf₂', hEq ▸ hf₁'⟩

private theorem sems_foldl_add_outside (sign : Int) :
    ∀ (pairs : List (BufPtr × Int)) (s : Semaphores) (p : BufPtr),
      p ∉ pairs.map Prod.fst →
      pairs.foldl (fun acc (q, c) => acc.add q (sign * c)) s p = s p
  | [], _, _, _ => rfl
  | (q, c) :: rest, s, p, hNot => by
    simp only [List.map_cons, List.mem_cons, not_or] at hNot
    simp only [List.foldl_cons]
    rw [sems_foldl_add_outside sign rest _ p hNot.2]
    simp [Semaphores.add, beq_false_of_ne hNot.1]

private theorem sems_foldl_add_agree (sign : Int) :
    ∀ (pairs : List (BufPtr × Int)) (s₁ s₂ : Semaphores),
      (∀ q ∈ pairs.map Prod.fst, s₂ q = s₁ q) →
      ∀ q ∈ pairs.map Prod.fst,
        pairs.foldl (fun acc (r, c) => acc.add r (sign * c)) s₂ q =
        pairs.foldl (fun acc (r, c) => acc.add r (sign * c)) s₁ q
  | [], _, _, _, _, h => by cases h
  | (r, c) :: rest, s₁, s₂, hAg, q, hq => by
    simp only [List.foldl_cons]
    have hStepAg : ∀ x ∈ (r, c).1 :: rest.map Prod.fst, s₂.add r (sign * c) x = s₁.add r (sign * c) x := by
      intro x hx; simp only [Semaphores.add]
      by_cases hxr : x = r
      · subst hxr; simp [hAg x hx]
      · simp [beq_false_of_ne hxr, hAg x hx]
    by_cases hInR : q ∈ rest.map Prod.fst
    · exact sems_foldl_add_agree sign rest _ _ (fun x hx => hStepAg x (List.mem_cons_of_mem _ hx)) q hInR
    · rw [sems_foldl_add_outside sign rest _ q hInR, sems_foldl_add_outside sign rest _ q hInR]
      exact hStepAg q hq

private theorem evalSemPairs_sems_indep (fnEnv : PureExprEnv) (td : TaskId → Bool)
    (env : Env) (fn : Intrinsic) :
    ∀ (args : List (Option Expr)), isPureExprOptList args = true →
      ∀ (st₁ st₂ : RuntimeState) (pairs : List (BufPtr × Int)) (st₁' : RuntimeState),
        evalSemPairs fnEnv td env st₁ fn args = .ok (pairs, st₁') →
        st₁' = st₁ ∧ evalSemPairs fnEnv td env st₂ fn args = .ok (pairs, st₂)
  | [], _, st₁, st₂, pairs, st₁', hEv => by
    simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv ⊢; exact ⟨hEv.2.symm, hEv.1, trivial⟩
  | [some _], _, _, _, _, _, hEv | none :: _, _, _, _, _, _, hEv => by simp [evalSemPairs] at hEv
  | some semE :: cntE? :: rest, hP, st₁, st₂, pairs, st₁', hEv => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    simp only [evalSemPairs, bind, Except.bind, evalExpr_eq_evalPureExpr hP.1] at hEv ⊢
    cases hS : evalPureExpr fnEnv env semE with
    | error _ => rw [hS] at hEv; cases hEv
    | ok sv =>
      rw [hS] at hEv; dsimp only [Except.map] at hEv ⊢
      cases sv with
      | int _ | buf _ | task _ => cases hEv
      | ptr op =>
        cases op with
        | none => cases hEv
        | some ptr =>
          dsimp only at hEv ⊢
          have hRest : ∀ (cnt : Int), isPureExprOptList rest = true →
              (do let (more, st₃) ← evalSemPairs fnEnv td env st₁ fn rest; Except.ok ((ptr, cnt) :: more, st₃)) =
                Except.ok (pairs, st₁') →
              st₁' = st₁ ∧
              (do let (more, st₃) ← evalSemPairs fnEnv td env st₂ fn rest; Except.ok ((ptr, cnt) :: more, st₃)) =
                Except.ok (pairs, st₂) := by
            intro cnt hPR hR
            cases hM : evalSemPairs fnEnv td env st₁ fn rest with
            | error _ => rw [hM] at hR; cases hR
            | ok pr =>
              rcases pr with ⟨more, s3⟩; rw [hM] at hR
              cases hR
              obtain ⟨rfl, hM2⟩ := evalSemPairs_sems_indep fnEnv td env fn rest hPR st₁ st₂ more st₁' hM
              exact ⟨rfl, by simp [bind, Except.bind, hM2]⟩
          cases cntE? with
          | none => exact hRest 1 hP.2 hEv
          | some ce =>
            have hPC := hP.2; simp only [isPureExprOptList, Bool.and_eq_true] at hPC
            simp only [evalExpr_eq_evalPureExpr hPC.1] at hEv ⊢
            cases hC : evalPureExpr fnEnv env ce with
            | error _ => rw [hC] at hEv; cases hEv
            | ok cv =>
              rw [hC] at hEv; dsimp only [Except.map] at hEv ⊢
              cases cv with
              | int n => exact hRest n hPC.2 hEv
              | ptr _ | buf _ | task _ => cases hEv

/-- Exact characterization of the `BufPtr` list touched by a sync-check expression `cond`. -/
def SyncCheckPtrsRel (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env)
    (cond : Expr) (ptrs : List BufPtr) : Prop :=
  (isPureExpr cond = true ∧ ptrs = []) ∨
  (∃ semE cntE? ptr, cond = .intrinsic .semaphoreInit [some semE, cntE?] ∧
    evalPureExpr fnEnv env semE = .ok (.ptr (some ptr)) ∧ ptrs = [ptr]) ∨
  (∃ fn args pairs, (fn = .semaphoreSignal ∨ fn = .semaphoreWait) ∧ cond = .intrinsic fn args ∧
    (∀ st, evalSemPairs fnEnv td env st fn args = .ok (pairs, st)) ∧ ptrs = pairs.map Prod.fst)

/-- Extract the exact list of `BufPtr`s touched by a `step_check_pass` expression `cond` and
    certify `SemStepSound` for `evalExpr` on `cond`. -/
theorem evalSyncCheck_semStepSound {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {h : Heap} {sems₀ sems₁ : Semaphores} {cond : Expr} {v : RuntimeVal}
    {tr : List TraceEvent} {nt : Nat}
    (hSync : isSyncCheckExpr cond = true)
    (hEv : evalExpr fnEnv td env ⟨h, sems₀, tr, nt⟩ cond = .ok (v, ⟨h, sems₁, tr, nt⟩)) :
    ∃ (ptrs : List BufPtr),
      SyncCheckPtrsRel fnEnv td env cond ptrs ∧
      (∀ id, (∃ p ∈ ptrs, p.backing = .alloc id) →
        ∀ (P : AllocId → Prop) [DecidablePred P],
          EnvValRel (fun a => if P a then some a else none) env env → P id) ∧
      SemStepSound
        (fun s s' => ∀ h' tr' nt',
          evalExpr fnEnv td env ⟨h', s, tr', nt'⟩ cond = .ok (v, ⟨h', s', tr', nt'⟩))
        (fun p => p ∈ ptrs) ∧
      (∀ h' tr' nt', evalExpr fnEnv td env ⟨h', sems₀, tr', nt'⟩ cond = .ok (v, ⟨h', sems₁, tr', nt'⟩)) := by
  by_cases hPure : isPureExpr cond = true
  · rw [evalExpr_eq_evalPureExpr hPure] at hEv
    cases hP : evalPureExpr fnEnv env cond with
    | error _ => rw [hP] at hEv; cases hEv
    | ok rv =>
      rw [hP] at hEv; simp only [Except.map, Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at hEv
      rcases hEv with ⟨rfl, _, rfl, _, _⟩
      refine ⟨[], Or.inl ⟨hPure, rfl⟩, (fun _ ⟨_, hm, _⟩ => by cases hm), ?_, fun h' tr' nt' => by rw [evalExpr_eq_evalPureExpr hPure, hP]; rfl⟩
      exact ⟨fun hSt p _ => by
          have h1 := hSt h tr nt; rw [evalExpr_eq_evalPureExpr hPure, hP] at h1
          simp only [Except.map, Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at h1; rw [h1.2.2.1],
        fun hSt _ => ⟨_, fun h' tr' nt' => by rw [evalExpr_eq_evalPureExpr hPure, hP]; rfl, fun _ hm => by cases hm⟩⟩
  · simp only [isSyncCheckExpr, hPure, Bool.false_or] at hSync
    cases cond with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSync
      cases fn with
      | semaphoreInit =>
        cases args with
        | cons a1 rest =>
          cases a1 with
          | none => simp [evalExpr] at hEv
          | some semE =>
            cases rest with
            | cons cntE? tail =>
              cases tail with
              | cons _ _ => simp [evalExpr] at hEv
              | nil =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hSync
                simp only [evalExpr, bind, Except.bind, evalExpr_eq_evalPureExpr hSync.2.1] at hEv
                cases hS : evalPureExpr fnEnv env semE with
                | error _ => rw [hS] at hEv; cases hEv
                | ok sv =>
                  rw [hS] at hEv; dsimp only [Except.map] at hEv
                  cases sv with
                  | int _ | buf _ | task _ => cases hEv
                  | ptr op =>
                    cases op with
                    | none => cases hEv
                    | some ptr =>
                      have hPtrBd : ∀ id, ptr.backing = .alloc id →
                          ∀ (P : AllocId → Prop) [DecidablePred P],
                            EnvValRel (fun a => if P a then some a else none) env env → P id := by
                        intro id hBk P _ hEnvB
                        have hRel := evalExpr_rel_ok (fnEnv := fnEnv) (td := td) (st₁ := ⟨h, sems₀, tr, nt⟩)
                          hSync.2.1 hEnvB (by rw [evalExpr_eq_evalPureExpr hSync.2.1, hS]; rfl)
                        obtain ⟨_, rv2, hVR, hEv2⟩ := hRel
                        have hEq2 := hEv2 ⟨h, sems₀, tr, nt⟩
                        rw [evalExpr_eq_evalPureExpr hSync.2.1, hS] at hEq2
                        simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hEq2; cases hEq2.1
                        rcases hVR with ⟨_, hBkR⟩; rw [hBk] at hBkR; simp only [BackingRel] at hBkR
                        split at hBkR <;> [assumption; cases hBkR]
                      have hFinish : ∀ (cnt : Int),
                          (∀ h' s tr' nt',
                            evalExpr fnEnv td env ⟨h', s, tr', nt'⟩ (.intrinsic .semaphoreInit [some semE, cntE?]) =
                              .ok (.int 1, ⟨h', s.set ptr cnt, tr', nt'⟩)) →
                          v = .int 1 → sems₁ = sems₀.set ptr cnt →
                          ∃ (ptrs : List BufPtr),
                            SyncCheckPtrsRel fnEnv td env (.intrinsic .semaphoreInit [some semE, cntE?]) ptrs ∧
                            (∀ id, (∃ p ∈ ptrs, p.backing = .alloc id) →
                              ∀ (P : AllocId → Prop) [DecidablePred P],
                                EnvValRel (fun a => if P a then some a else none) env env → P id) ∧
                            SemStepSound
                              (fun s s' => ∀ h' tr' nt',
                                evalExpr fnEnv td env ⟨h', s, tr', nt'⟩ (.intrinsic .semaphoreInit [some semE, cntE?]) =
                                  .ok (v, ⟨h', s', tr', nt'⟩))
                              (fun p => p ∈ ptrs) ∧
                            (∀ h' tr' nt', evalExpr fnEnv td env ⟨h', sems₀, tr', nt'⟩
                              (.intrinsic .semaphoreInit [some semE, cntE?]) = .ok (v, ⟨h', sems₁, tr', nt'⟩)) := by
                        intro cnt hEval rfl rfl
                        refine ⟨[ptr], Or.inr (Or.inl ⟨semE, cntE?, ptr, rfl, hS, rfl⟩),
                          fun id ⟨p, hp, hBk⟩ => by simp at hp; subst hp; exact hPtrBd id hBk,
                          ?_, fun h' tr' nt' => hEval h' sems₀ tr' nt'⟩
                        refine ⟨fun hSt p hNot => ?_, fun hSt _ => ?_⟩
                        · have h1 := hSt h tr nt; rw [hEval] at h1
                          simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at h1
                          rw [← h1.2.2.1]; simp [Semaphores.set, beq_false_of_ne (by simpa using hNot)]
                        · refine ⟨_, fun h' tr' nt' => hEval h' _ tr' nt', fun p hp => ?_⟩
                          simp only [List.mem_singleton] at hp; subst hp
                          have h1 := hSt h tr nt; rw [hEval] at h1
                          simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at h1
                          rw [← h1.2.2.1]; simp [Semaphores.set]
                      cases cntE? with
                      | none =>
                        simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at hEv
                        exact hFinish 0 (fun h' s tr' nt' => by
                          simp [evalExpr, bind, Except.bind, Except.map, evalExpr_eq_evalPureExpr hSync.2.1, hS]) hEv.1.symm hEv.2.2.1.symm
                      | some ce =>
                        have hPC := hSync.2.2; simp only [isPureExprOptList, Bool.and_eq_true] at hPC
                        simp only [evalExpr_eq_evalPureExpr hPC.1] at hEv
                        cases hC : evalPureExpr fnEnv env ce with
                        | error _ => rw [hC] at hEv; cases hEv
                        | ok cv =>
                          rw [hC] at hEv; dsimp only [Except.map] at hEv
                          cases cv with
                          | int n =>
                            simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at hEv
                            exact hFinish n (fun h' s tr' nt' => by
                              simp [evalExpr, bind, Except.bind, Except.map, evalExpr_eq_evalPureExpr hSync.2.1, hS,
                                evalExpr_eq_evalPureExpr hPC.1, hC]) hEv.1.symm hEv.2.2.1.symm
                          | ptr _ | buf _ | task _ => cases hEv
            | nil => simp [evalExpr] at hEv
        | nil => simp [evalExpr] at hEv
      | semaphoreSignal =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hPairs : evalSemPairs fnEnv td env ⟨h, sems₀, tr, nt⟩ .semaphoreSignal args with
        | error _ => rw [hPairs] at hEv; cases hEv
        | ok pr =>
          rcases pr with ⟨pairs, st1⟩; rw [hPairs] at hEv
          have hIndep := fun st2 => evalSemPairs_sems_indep fnEnv td env .semaphoreSignal args hSync.2 _ st2 pairs st1 hPairs
          have hSt1Eq : st1 = ⟨h, sems₀, tr, nt⟩ := (hIndep ⟨h, sems₀, tr, nt⟩).1
          subst hSt1Eq
          simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at hEv
          rcases hEv with ⟨rfl, _, rfl, _, _⟩
          have hEval : ∀ h' s tr' nt',
              evalExpr fnEnv td env ⟨h', s, tr', nt'⟩ (.intrinsic .semaphoreSignal args) =
                .ok (.int 1, ⟨h', pairs.foldl (fun acc (p, c) => acc.add p c) s, tr', nt'⟩) := by
            intro h' s tr' nt'; simp only [evalExpr, bind, Except.bind, (hIndep ⟨h', s, tr', nt'⟩).2]
          refine ⟨pairs.map Prod.fst,
            Or.inr (Or.inr ⟨.semaphoreSignal, args, pairs, Or.inl rfl, rfl, fun st2 => (hIndep st2).2, rfl⟩),
            ?_, ?_, fun h' tr' nt' => hEval h' sems₀ tr' nt'⟩
          · intro id ⟨p, hp, hBk⟩ P _ hEnvB
            obtain ⟨_, pairs2, hP2, hF2⟩ := evalSemPairs_rel (φ := fun a => if P a then some a else none)
              fnEnv td .semaphoreSignal args hSync.2 hEnvB pairs _ hPairs
            rw [hPairs, Except.ok.injEq, Prod.mk.injEq] at hP2; rcases hP2 with ⟨rfl, _⟩
            obtain ⟨⟨p', c'⟩, hm, rfl⟩ := List.mem_map.mp hp
            obtain ⟨i, hi, hAt⟩ := List.getElem_of_mem hm
            obtain ⟨y, hAt2, hR⟩ := list_forall₂_getElem? hF2 (List.getElem?_eq_getElem hi)
            rw [List.getElem?_eq_getElem hi, Option.some.injEq] at hAt2; subst hAt2
            rw [hAt] at hR; rcases hR.1 with ⟨_, hBkR⟩; rw [hBk] at hBkR
            simp only [BackingRel] at hBkR; split at hBkR
            · assumption
            · cases hBkR
          · have hSign : ∀ s : Semaphores, pairs.foldl (fun (acc : Semaphores) (p, c) => acc.add p c) s =
                pairs.foldl (fun (acc : Semaphores) (p, c) => acc.add p (1 * c)) s := by
              intro s; congr 1; funext acc x; simp
            refine ⟨fun hSt p hNot => ?_, fun hSt hAg => ?_⟩
            · have h1 := hSt h tr nt; rw [hEval] at h1
              simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at h1
              rw [← h1.2.2.1, hSign]; exact sems_foldl_add_outside 1 pairs _ p hNot
            · refine ⟨_, fun h' tr' nt' => hEval h' _ tr' nt', fun p hp => ?_⟩
              have h1 := hSt h tr nt; rw [hEval] at h1
              simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at h1
              rw [← h1.2.2.1, hSign, hSign]; exact sems_foldl_add_agree 1 pairs _ _ hAg p hp
      | semaphoreWait =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hPairs : evalSemPairs fnEnv td env ⟨h, sems₀, tr, nt⟩ .semaphoreWait args with
        | error _ => rw [hPairs] at hEv; cases hEv
        | ok pr =>
          rcases pr with ⟨pairs, st1⟩; rw [hPairs] at hEv
          have hIndep := fun st2 => evalSemPairs_sems_indep fnEnv td env .semaphoreWait args hSync.2 _ st2 pairs st1 hPairs
          have hSt1Eq : st1 = ⟨h, sems₀, tr, nt⟩ := (hIndep ⟨h, sems₀, tr, nt⟩).1
          subst hSt1Eq
          dsimp only at hEv; split at hEv
          · rename_i hAll0
            simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at hEv
            rcases hEv with ⟨rfl, _, rfl, _, _⟩
            have hEval : ∀ h' s tr' nt', pairs.all (fun (p, c) => decide (s p ≥ c)) = true →
                evalExpr fnEnv td env ⟨h', s, tr', nt'⟩ (.intrinsic .semaphoreWait args) =
                  .ok (.int 1, ⟨h', pairs.foldl (fun acc (p, c) => acc.add p (-c)) s, tr', nt'⟩) := by
              intro h' s tr' nt' hAll; simp only [evalExpr, bind, Except.bind, (hIndep ⟨h', s, tr', nt'⟩).2, hAll, ↓reduceIte]
            refine ⟨pairs.map Prod.fst,
              Or.inr (Or.inr ⟨.semaphoreWait, args, pairs, Or.inr rfl, rfl, fun st2 => (hIndep st2).2, rfl⟩),
              ?_, ?_, fun h' tr' nt' => hEval h' sems₀ tr' nt' hAll0⟩
            · intro id ⟨p, hp, hBk⟩ P _ hEnvB
              obtain ⟨_, pairs2, hP2, hF2⟩ := evalSemPairs_rel (φ := fun a => if P a then some a else none)
                fnEnv td .semaphoreWait args hSync.2 hEnvB pairs _ hPairs
              rw [hPairs, Except.ok.injEq, Prod.mk.injEq] at hP2; rcases hP2 with ⟨rfl, _⟩
              obtain ⟨⟨p', c'⟩, hm, rfl⟩ := List.mem_map.mp hp
              obtain ⟨i, hi, hAt⟩ := List.getElem_of_mem hm
              obtain ⟨y, hAt2, hR⟩ := list_forall₂_getElem? hF2 (List.getElem?_eq_getElem hi)
              rw [List.getElem?_eq_getElem hi, Option.some.injEq] at hAt2; subst hAt2
              rw [hAt] at hR; rcases hR.1 with ⟨_, hBkR⟩; rw [hBk] at hBkR
              simp only [BackingRel] at hBkR; split at hBkR
              · assumption
              · cases hBkR
            · have hSign : ∀ s : Semaphores, pairs.foldl (fun (acc : Semaphores) (p, c) => acc.add p (-c)) s =
                  pairs.foldl (fun (acc : Semaphores) (p, c) => acc.add p ((-1) * c)) s := by
                intro s; congr 1; funext acc x; simp
              have hAllOfStep : ∀ {s s'}, (∀ h' tr' nt',
                    evalExpr fnEnv td env ⟨h', s, tr', nt'⟩ (.intrinsic .semaphoreWait args) =
                      .ok (.int 1, ⟨h', s', tr', nt'⟩)) →
                  pairs.all (fun (p, c) => decide (s p ≥ c)) = true ∧
                  s' = pairs.foldl (fun (acc : Semaphores) (p, c) => acc.add p (-c)) s := by
                intro s s' hSt
                have h1 := hSt h tr nt; simp only [evalExpr, bind, Except.bind, (hIndep ⟨h, s, tr, nt⟩).2] at h1
                split at h1
                · simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeState.mk.injEq] at h1
                  exact ⟨‹_›, h1.2.2.1.symm⟩
                · cases h1
              refine ⟨fun hSt p hNot => ?_, fun {s₁ s₁' s₂} hSt hAg => ?_⟩
              · obtain ⟨_, rfl⟩ := hAllOfStep hSt
                rw [hSign]; exact sems_foldl_add_outside (-1) pairs _ p hNot
              · obtain ⟨hAll1, rfl⟩ := hAllOfStep hSt
                have hAll2 : pairs.all (fun (p, c) => decide (s₂ p ≥ c)) = true := by
                  rw [List.all_eq_true] at hAll1 ⊢
                  rintro ⟨p, c⟩ hx; dsimp only; rw [hAg p (List.mem_map.mpr ⟨(p, c), hx, rfl⟩)]; exact hAll1 (p, c) hx
                refine ⟨_, fun h' tr' nt' => hEval h' _ tr' nt' hAll2, fun p hp => ?_⟩
                rw [hSign, hSign]; exact sems_foldl_add_agree (-1) pairs _ _ hAg p hp
          · cases hEv
      | _ => simp [isSemIntrinsic] at hSync
    | _ => simp at hSync


end Slinky.Builder
