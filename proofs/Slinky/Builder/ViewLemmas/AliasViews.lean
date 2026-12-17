/-
Stage 3b view lemmas: bijective transpose, sliceView bridge, and shiftedMakeBuffer.
-/

module

public import Slinky.Builder.ViewLemmas.CopyExec

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 3b View Lemmas: Bijective `transpose`, `.sliceView` Bridge, and `.shiftedMakeBuffer` -/

/-- Inverse coordinate mapping of a `transpose` view (`c_parent[pd] = c_child[cd]` where `perm[cd] = some pd`).
    Matches `evalEdgeMap` for `.transposeView perm _`. -/
def transposeInvCoord (r : Nat) (perm : List (Option Nat)) (c : Coord) : Coord :=
  (List.range r).map fun pd =>
    match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
    | some (_, cd) => c.getD cd 0
    | none => 0

theorem transposeInvCoord_length (r : Nat) (perm : List (Option Nat)) (c : Coord) :
    (transposeInvCoord r perm c).length = r := by
  simp [transposeInvCoord]

/-! #### Private Helpers -/

private theorem mem_zipIdx_iff {α : Type _} {xs : List α} {x : α} {i : Nat} : (x, i) ∈ xs.zipIdx ↔ xs[i]? = some x :=
  ⟨fun h => let ⟨_, hk, hG⟩ := List.getElem_of_mem h; by
     simp only [List.length_zipIdx] at hk; rw [List.getElem_zipIdx, Prod.mk.injEq] at hG; grind,
   fun h => let ⟨hi, hE⟩ := List.getElem?_eq_some_iff.mp h; List.mem_iff_getElem.mpr ⟨i, by simp [hi], by simp [hE]⟩⟩

private theorem buf_dim_eq_getElem {b : BufferVal} {d : Nat} (hd : d < b.dims.length) : b.dim d = b.dims[d] := by
  simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd, Option.getD_some]

private theorem takeWhile_prop {α : Type _} {p : α → Bool} : ∀ {l : List α} {x : α}, x ∈ l.takeWhile p → p x = true
  | [], _, h => by cases h
  | _ :: _, _, h => by rw [List.takeWhile_cons] at h; split at h <;> [exact (List.mem_cons.mp h).elim (· ▸ ‹_›) takeWhile_prop; cases h]

private theorem dropTrailingBroadcasts_split (xs : List DimVal) :
    ∃ suf, xs = dropTrailingBroadcasts xs ++ suf ∧ ∀ d ∈ suf, d.stride = 0 := by
  refine ⟨(xs.reverse.takeWhile DimVal.isBroadcast).reverse, ?_, fun d hd => ?_⟩
  · conv_lhs => rw [← List.reverse_reverse xs, ← List.takeWhile_append_dropWhile (p := DimVal.isBroadcast) (l := xs.reverse)]
    rw [List.reverse_append]; rfl
  · have h := takeWhile_prop (List.mem_reverse.mp hd); simp only [DimVal.isBroadcast] at h; simp_bool at h; exact h.2

private theorem filterMap_id_length_eq : ∀ (ps : List (Option Nat)), (ps.filterMap id).length = ps.length →
    ∀ i < ps.length, ∃ k, ps[i]? = some (some k) ∧ (ps.filterMap id)[i]? = some k
  | [], _, _, hi => by cases hi
  | none :: rest, hEq, _, _ => by rw [List.filterMap_cons_none rfl, List.length_cons] at hEq; have := List.length_filterMap_le id rest; omega
  | some k :: _, _, 0, _ => ⟨k, rfl, rfl⟩
  | some _ :: rest, hEq, i + 1, hi => filterMap_id_length_eq rest (by simpa using hEq) i (by simpa using hi)

private theorem eraseDups_nodup_of_length_eq : ∀ (xs : List Nat),
    xs.eraseDups.length ≤ xs.length ∧ (xs.eraseDups.length = xs.length → xs.Nodup)
  | [] => ⟨Nat.le_refl 0, fun _ => List.nodup_nil⟩
  | x :: rest => by
    have ⟨hLe, hNd⟩ := eraseDups_nodup_of_length_eq (rest.filter (fun y => !(y == x)))
    have hF := List.length_filter_le (fun y => !(y == x)) rest
    rw [List.eraseDups_cons]; simp only [List.length_cons]
    refine ⟨by omega, fun h => ?_⟩
    have hAll := List.length_filter_eq_length_iff.mp (show (rest.filter (fun y => !(y == x))).length = rest.length by omega)
    exact List.nodup_cons.mpr ⟨fun hx => by simpa using hAll x hx, by rw [List.filter_eq_self.mpr hAll] at hNd h; exact hNd (by omega)⟩
termination_by xs => xs.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le _ _)

private theorem zipIdx_filterMap_unique (ps : List (Option Nat)) (n i k : Nat) (s : Int)
    (hi : ps[i]? = some (some k)) (hU : ∀ j, ps[j]? = some (some k) → j = i) :
    ((ps.zipIdx n).filterMap fun (p, idx) => if p == some k then some (idx, s) else none) = [(n + i, s)] := by
  induction ps generalizing n i with
  | nil => cases hi
  | cons p rest ih =>
    simp only [List.zipIdx_cons, List.filterMap_cons]
    cases i with
    | zero =>
      cases hi; simp only [beq_self_eq_true, ↓reduceIte, Nat.add_zero, List.cons.injEq, true_and, List.filterMap_eq_nil_iff]
      intro ⟨q, idx⟩ hm; obtain ⟨j, hj, hG⟩ := List.getElem_of_mem hm
      simp only [List.length_zipIdx] at hj; rw [List.getElem_zipIdx, Prod.mk.injEq] at hG
      simp [show q ≠ some k from fun h => by have := hU (j + 1) (by rw [List.getElem?_cons_succ, List.getElem?_eq_getElem hj, hG.1, h]); omega]
    | succ i' =>
      simpa [show p ≠ some k from fun h => by have := hU 0 (by simp [h]); omega, Nat.add_assoc, Nat.add_comm 1 i'] using
        ih (n + 1) i' hi fun j hj => by have := hU (j + 1) hj; omega

private abbrev transposeRawDims (b : BufferVal) (perm : List (Option Nat)) : List DimVal :=
  perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast

/-! #### Bijective `transpose` Lemmas -/

theorem isBijectivePerm_props {r : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm r perm = true) :
    perm.length = r ∧
    (∀ k < r, ∃! i, i < r ∧ perm[i]? = some (some k)) ∧
    (∀ i < r, ∃ k < r, perm[i]? = some (some k)) := by
  unfold isBijectivePerm at hBij; simp_bool at hBij; simp only [List.all_eq_true, decide_eq_true_eq] at hBij
  rcases hBij with ⟨hLen, ⟨⟨hIdxsLen, hIdxsLt⟩, hEraseLen⟩⟩
  set idxs := perm.filterMap id
  have hEachSome (i : Nat) (hi : i < r) := filterMap_id_length_eq perm (hIdxsLen.trans hLen.symm) i (hLen.symm ▸ hi)
  have hIdxsNd : idxs.Nodup := (eraseDups_nodup_of_length_eq idxs).2 (hEraseLen.trans hIdxsLen.symm)
  refine ⟨hLen, fun k hk => ?_, fun i hi => let ⟨k, hpk, hik⟩ := hEachSome i hi; ⟨k, hIdxsLt k (List.mem_of_getElem? hik), hpk⟩⟩
  have hkMem : k ∈ idxs := by
    by_contra hNot
    have hLe := hIdxsNd.length_le_of_subset fun x hx =>
      (List.mem_erase_of_ne (fun (h : x = k) => hNot (h ▸ hx))).mpr (List.mem_range.mpr (hIdxsLt x hx))
    rw [hIdxsLen, List.length_erase_of_mem (List.mem_range.mpr hk), List.length_range] at hLe; omega
  obtain ⟨i, hi, hik⟩ := List.getElem_of_mem hkMem
  obtain ⟨k', hpk', hik'⟩ := hEachSome i (hIdxsLen ▸ hi)
  rw [List.getElem?_eq_getElem hi, hik, Option.some.injEq] at hik'; subst k'
  refine ⟨i, ⟨hIdxsLen ▸ hi, hpk'⟩, fun j ⟨hjR, hpj⟩ => ?_⟩
  obtain ⟨kj, hpkj, hij⟩ := hEachSome j hjR; rw [hpj, Option.some.injEq, Option.some.injEq] at hpkj; subst kj
  exact nodup_getElem?_inj hIdxsNd hij (by rw [List.getElem?_eq_getElem hi, hik])

theorem transposeInvCoord_getD_of_perm {r i k : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm r perm = true) (hi : i < r) (hk : k < r)
    (hp : perm[i]? = some (some k)) (c : Coord) :
    (transposeInvCoord r perm c).getD k 0 = c.getD i 0 := by
  obtain ⟨hLen, hUniq, _⟩ := isBijectivePerm_props hBij
  simp only [transposeInvCoord, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hk, Option.map_some, Option.getD_some]
  cases hf : (perm.zipIdx).find? (fun (p?, _) => p? == some k) with
  | none => exact absurd (List.find?_eq_none.mp hf _ (mem_zipIdx_iff.mpr hp)) (by simp)
  | some q =>
    rcases q with ⟨p?, cd⟩; have hP := List.find?_some hf; simp only [beq_iff_eq] at hP; subst p?
    have hCd := mem_zipIdx_iff.mp (List.mem_of_find?_eq_some hf); obtain ⟨_, _, hu⟩ := hUniq k hk
    rw [(hu cd ⟨by have := (List.getElem?_eq_some_iff.mp hCd).1; omega, hCd⟩).trans (hu i ⟨hi, hp⟩).symm]

theorem transpose_nonBroadcast_props {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hBij : isBijectivePerm r perm = true) :
    (b.transpose perm).backing = b.backing ∧
    (b.transpose perm).elemSize = b.elemSize ∧
    (b.transpose perm).rank = r ∧
    NonBroadcast (b.transpose perm) ∧
    (∀ i < r, ∀ k, perm[i]? = some (some k) → (b.transpose perm).dims[i]? = b.dims[k]?) := by
  obtain ⟨hLen, _, hEach⟩ := isBijectivePerm_props hBij
  have hRawNb : ∀ d ∈ transposeRawDims b perm, d.stride ≠ 0 := fun d hd => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd; have hiP : i < perm.length := by simpa [transposeRawDims] using hi
    obtain ⟨k, hk, hpk⟩ := hEach i (hLen ▸ hiP); have hkB : k < b.dims.length := by unfold BufferVal.rank at hRank; omega
    simp only [transposeRawDims, List.getElem_map, Option.some.inj ((List.getElem?_eq_getElem hiP).symm.trans hpk), buf_dim_eq_getElem hkB]
    exact hNb _ (List.getElem_mem hkB)
  have hDimsEq : (b.transpose perm).dims = transposeRawDims b perm := dropTrailingBroadcasts_of_all_nonzero hRawNb
  refine ⟨rfl, rfl, by simp [BufferVal.rank, hDimsEq, transposeRawDims, hLen], fun d hd => hRawNb d (hDimsEq ▸ hd), fun i hi k hpk => ?_⟩
  obtain ⟨k', hk', hpk'⟩ := hEach i hi; rw [hpk, Option.some.injEq, Option.some.injEq] at hpk'; subst k'
  have hkB : k < b.dims.length := by unfold BufferVal.rank at hRank; omega
  simp [hDimsEq, transposeRawDims, hpk, buf_dim_eq_getElem hkB, List.getElem?_eq_getElem hkB]

theorem axisExpr_composeTranspose_eval_bijective {r : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm r perm = true) (ae : AxisExpr) (defFn : Nat → Int) (c : Coord)
    (hRange : ∀ p ∈ ae.terms, p.1 < r) :
    (ae.composeTranspose perm defFn).eval c = ae.eval (transposeInvCoord r perm c) := by
  obtain ⟨hLen, hUniq, _⟩ := isBijectivePerm_props hBij
  unfold AxisExpr.composeTranspose
  suffices ∀ (ts : List (Nat × Int)) (acc : AxisExpr), (∀ p ∈ ts, p.1 < r) →
      (ts.foldl (fun acc (k, s) =>
        let matchingNew := (perm.zipIdx).filterMap fun (p, newIdx) => if p == some k then some (newIdx, s) else none
        if matchingNew.isEmpty then { acc with offset := acc.offset + s * defFn k }
        else { acc with terms := acc.terms ++ matchingNew }) acc).eval c =
      acc.offset + ts.foldl (fun s0 (k, s) => s0 + s * (transposeInvCoord r perm c).getD k 0)
        (acc.terms.foldl (fun s0 (j, s) => s0 + s * c.getD j 0) 0) by
    simpa [AxisExpr.eval] using this ae.terms ⟨ae.offset, []⟩ hRange
  intro ts; induction ts with
  | nil => exact fun _ _ => rfl
  | cons t tr ih =>
    intro acc hts; rcases t with ⟨k, s⟩; have hk : k < r := hts (k, s) List.mem_cons_self
    obtain ⟨i, ⟨hi, hpi⟩, hiU⟩ := hUniq k hk
    have hM := zipIdx_filterMap_unique perm 0 i k s hpi fun j hj => hiU j ⟨by have := (List.getElem?_eq_some_iff.mp hj).1; omega, hj⟩
    simp only [List.foldl_cons, Nat.zero_add, hM, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
    rw [ih _ fun p hp => hts p (List.mem_cons_of_mem _ hp)]
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, transposeInvCoord_getD_of_perm hBij hi hk hpi c]

theorem transpose_toAllocCoord_of_nonBroadcast {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hCM : CoordMapInRange b)
    (hBij : isBijectivePerm r perm = true) (c : Coord) :
    (b.transpose perm).toAllocCoord c = b.toAllocCoord (transposeInvCoord r perm c) := by
  have hTake : perm.take (b.transpose perm).dims.length = perm := by
    rw [show (b.transpose perm).dims.length = r from (transpose_nonBroadcast_props hNb hRank hBij).2.2.1,
      ← (isBijectivePerm_props hBij).1, List.take_length]
  have hCMT : (b.transpose perm).coordMap = b.coordMap.composeTranspose perm _ :=
    congrArg (fun p => b.coordMap.composeTranspose p _) hTake
  simp only [BufferVal.toAllocCoord, hCMT, CoordMap.eval, CoordMap.composeTranspose, List.map_map]
  exact List.map_congr_left fun ae hae => axisExpr_composeTranspose_eval_bijective hBij ae _ c fun p hp => hRank ▸ hCM ae hae p hp

theorem transpose_containsCoord_iff {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hRank : b.rank ≤ r) (hBij : isBijectivePerm r perm = true) (c : Coord) :
    (b.transpose perm).ContainsCoord c ↔ b.ContainsCoord (transposeInvCoord r perm c) := by
  obtain ⟨hLen, hUniq, hEach⟩ := isBijectivePerm_props hBij
  obtain ⟨suf, hSplit, hSuf0⟩ := dropTrailingBroadcasts_split (transposeRawDims b perm)
  have hFLen : (dropTrailingBroadcasts (transposeRawDims b perm)).length ≤ r := by
    have := congrArg List.length hSplit; simp only [List.length_append, List.length_map, hLen] at this; omega
  refine ⟨fun hc k dk hdk => ?_, fun hc i di hdi => ?_⟩
  · have hkR : k < r := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hdk).1 hRank
    obtain ⟨i, ⟨hi, hpi⟩, _⟩ := hUniq k hkR; rw [transposeInvCoord_getD_of_perm hBij hi hkR hpi c]
    have hRawI : (transposeRawDims b perm)[i]? = some dk := by simp [transposeRawDims, hpi, BufferVal.dim, List.getD_eq_getElem?_getD, hdk]
    by_cases hLt : i < (dropTrailingBroadcasts (transposeRawDims b perm)).length
    · rw [hSplit, List.getElem?_append_left hLt] at hRawI; exact hc i dk hRawI
    · rw [hSplit, List.getElem?_append_right (Nat.le_of_not_lt hLt)] at hRawI; exact Or.inl (hSuf0 dk (List.mem_of_getElem? hRawI))
  · have hiF : i < (dropTrailingBroadcasts (transposeRawDims b perm)).length := (List.getElem?_eq_some_iff.mp hdi).1
    have hiR : i < r := Nat.lt_of_lt_of_le hiF hFLen; obtain ⟨k, hkR, hpi⟩ := hEach i hiR
    have hRawI : (transposeRawDims b perm)[i]? = some di := by rw [hSplit, List.getElem?_append_left hiF]; exact hdi
    simp only [transposeRawDims, List.getElem?_map, hpi, Option.map_some, Option.some.injEq] at hRawI
    rw [← transposeInvCoord_getD_of_perm hBij hiR hkR hpi c]
    by_cases hkB : k < b.dims.length
    · rw [buf_dim_eq_getElem hkB] at hRawI; subst di; exact hc k _ (List.getElem?_eq_getElem hkB)
    · simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hkB), Option.getD_none] at hRawI
      subst di; exact Or.inl rfl

theorem injectiveStorage_transpose {b : BufferVal} {allocDims : List DimVal} {r : Nat}
    {perm : List (Option Nat)}
    (hNb : NonBroadcast b) (hRank : b.rank = r) (hCM : CoordMapInRange b)
    (hBij : isBijectivePerm r perm = true) (hInj : InjectiveStorage b allocDims) :
    InjectiveStorage (b.transpose perm) allocDims := by
  intro c₁ c₂ hc₁ hc₂ hFold d hd
  rw [(transpose_nonBroadcast_props hNb hRank hBij).2.2.1] at hd; obtain ⟨k, hk, hpd⟩ := (isBijectivePerm_props hBij).2.2 d hd
  rw [transpose_toAllocCoord_of_nonBroadcast hNb hRank hCM hBij c₁, transpose_toAllocCoord_of_nonBroadcast hNb hRank hCM hBij c₂] at hFold
  have hEq := hInj _ _ ((transpose_containsCoord_iff (le_of_eq hRank) hBij c₁).mp hc₁)
    ((transpose_containsCoord_iff (le_of_eq hRank) hBij c₂).mp hc₂) hFold k (hRank.symm ▸ hk)
  rwa [transposeInvCoord_getD_of_perm hBij hd hk hpd c₁, transposeInvCoord_getD_of_perm hBij hd hk hpd c₂] at hEq

/-- For a possibly-broadcast buffer `b` whose `coordMap = CoordMap.identity b.dims.length`
    (such as an external input or constant buffer) and storage dims `storageDims = b.dims`,
    `transpose` preserves `foldCoord storageDims` on every coordinate even when
    `dropTrailingBroadcasts` drops broadcast dimensions! -/
theorem transpose_foldCoord_of_identity {b : BufferVal} {r : Nat} {perm : List (Option Nat)}
    (hRank : b.rank ≤ r) (hId : b.coordMap = CoordMap.identity b.dims.length)
    (hBij : isBijectivePerm r perm = true) (c : Coord) :
    foldCoord b.dims ((b.transpose perm).toAllocCoord c) =
      foldCoord b.dims (b.toAllocCoord (transposeInvCoord r perm c)) := by
  obtain ⟨hLen, hUniq, _⟩ := isBijectivePerm_props hBij
  set finalDims := dropTrailingBroadcasts (transposeRawDims b perm); set effPerm := perm.take finalDims.length
  obtain ⟨suf, hSplit, hSuf0⟩ := dropTrailingBroadcasts_split (transposeRawDims b perm)
  apply List.ext_getElem?; intro k; simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx]
  by_cases hk : k < b.dims.length
  · simp only [List.getElem?_eq_getElem hk, Nat.zero_add, Option.map_some, Option.some.injEq]
    by_cases hStr0 : b.dims[k].stride = 0
    · simp [DimVal.slotCoord, hStr0]
    · congr 1; have hkR : k < r := Nat.lt_of_lt_of_le hk hRank; obtain ⟨i, ⟨hi, hpi⟩, hiU⟩ := hUniq k hkR
      have hiF : i < finalDims.length := by
        by_contra hGe; have hRawI : (transposeRawDims b perm)[i]? = some b.dims[k] := by simp [transposeRawDims, hpi, buf_dim_eq_getElem hk]
        rw [hSplit, List.getElem?_append_right (Nat.le_of_not_lt hGe)] at hRawI; exact hStr0 (hSuf0 _ (List.mem_of_getElem? hRawI))
      have hMatch := zipIdx_filterMap_unique effPerm 0 i k 1 (by simp [effPerm, hiF, hpi]) fun j hj => by
        simp only [effPerm, List.getElem?_take] at hj
        split at hj <;> [exact hiU j ⟨by have := (List.getElem?_eq_some_iff.mp hj).1; omega, hj⟩; cases hj]
      rw [Nat.zero_add] at hMatch; rw [(toAllocCoord_identity_getD hId _ hk).trans (transposeInvCoord_getD_of_perm hBij hi hkR hpi c)]
      simp only [BufferVal.toAllocCoord, BufferVal.transpose, hId, CoordMap.eval, CoordMap.composeTranspose,
        CoordMap.identity, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hk, Option.map_some, Option.getD_some]
      change ((AxisExpr.var k).composeTranspose effPerm _).eval c = c.getD i 0
      unfold AxisExpr.var AxisExpr.composeTranspose
      simp only [List.foldl_cons, List.foldl_nil, hMatch, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte,
        List.nil_append, AxisExpr.eval]; omega
  · rw [List.getElem?_eq_none (Nat.le_of_not_lt hk)]; rfl

theorem transpose_readBuf_eq_of_identity (h : Heap) {b : BufferVal} {r : Nat}
    {perm : List (Option Nat)}
    (hRank : b.rank ≤ r) (hId : b.coordMap = CoordMap.identity b.dims.length)
    (hBij : isBijectivePerm r perm = true)
    (hStorageDims : (∀ cb, b.backing = .const cb → cb.dims = b.dims) ∧
      (∀ id a, b.backing = .alloc id → h.get? id = some a → a.dims = b.dims))
    (c : Coord) :
    h.readBuf (b.transpose perm) c = h.readBuf b (transposeInvCoord r perm c) := by
  have hCont : (b.transpose perm).containsCoord c = b.containsCoord (transposeInvCoord r perm c) :=
    Bool.eq_iff_iff.mpr ((containsCoord_iff _ _).trans ((transpose_containsCoord_iff hRank hBij c).trans (containsCoord_iff _ _).symm))
  unfold Heap.readBuf; rw [hCont]; split; · rfl
  have hFold := transpose_foldCoord_of_identity hRank hId hBij c
  have hBk : (b.transpose perm).backing = b.backing := rfl
  rw [hBk]; dsimp only; cases hbk : b.backing with
  | none => rfl
  | const cb => simp [ConstBuffer.read, hStorageDims.1 cb hbk, hFold]
  | alloc id => cases hG : h.get? id with
    | none => simp [hG]
    | some a => simp [hG, Alloc.read, hStorageDims.2 id a hbk hG, hFold]

/-! #### `DiagonalCoordMap` & `.shiftedMakeBuffer` Lemmas -/

/-- Diagonal coordinate-map invariant for Stage 3b `.shiftedMakeBuffer` chains:
    each axis `d < b.rank` is either `AxisExpr.var d` (when folded) or `⟨offs[d], [(d, 1)]⟩`. -/
def DiagonalCoordMap (b : BufferVal) (offs : List Int) : Prop :=
  b.coordMap.length = b.rank ∧ offs.length = b.rank ∧
  ∀ d < b.rank,
    b.coordMap[d]? = some (if (b.dim d).foldFactor > 0 then AxisExpr.var d else ⟨offs.getD d 0, [(d, 1)]⟩)

theorem diagonalCoordMap_identity (b : BufferVal) (hId : b.coordMap = CoordMap.identity b.rank) :
    DiagonalCoordMap b (List.replicate b.rank 0) := by
  refine ⟨by simp [hId, CoordMap.identity], by simp, fun d hd => ?_⟩
  simp only [hId, CoordMap.identity, List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.some.injEq]
  split <;> simp [AxisExpr.var, List.getD_eq_getElem?_getD, hd]

private theorem diagonalCoordMap_of_eq {b b' : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) (hRank : b'.rank = b.rank) (hCM : b'.coordMap = b.coordMap)
    (hFl : ∀ i : Nat, (b'.dims[i]?).map DimVal.foldFactor = (b.dims[i]?).map DimVal.foldFactor) :
    DiagonalCoordMap b' offs := by
  refine ⟨by rw [hCM, hRank]; exact hDiag.1, by rw [hRank]; exact hDiag.2.1, fun i hi => ?_⟩
  have hFlEq : (b'.dim i).foldFactor = (b.dim i).foldFactor := by
    have h := hFl i; simp only [BufferVal.dim, List.getD_eq_getElem?_getD]; cases h1 : b'.dims[i]? <;> cases h2 : b.dims[i]? <;> simp_all
  rw [hCM, hFlEq]; exact hDiag.2.2 i (hRank ▸ hi)

theorem diagonalCoordMap_cropDim {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) (d : Nat) (lo hi : Int) :
    DiagonalCoordMap (b.cropDim d lo hi) offs :=
  diagonalCoordMap_of_eq hDiag (BufferVal.cropDim_rank ..) (BufferVal.cropDim_coordMap ..) fun i => (cropDim_dim_props b d lo hi i).2.1

theorem diagonalCoordMap_cropBuffer {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) (bounds : List (Option Int × Option Int)) :
    DiagonalCoordMap (b.cropBuffer bounds) offs :=
  diagonalCoordMap_of_eq hDiag (cropBuffer_rank ..) (cropBuffer_coordMap ..) fun i => (cropBuffer_dim_props b bounds i).2.1

theorem diagonalCoordMap_coordMapInRange {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) : CoordMapInRange b := by
  intro ae hae p hp; obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hae
  have hGet := hDiag.2.2 d (hDiag.1 ▸ hd); rw [List.getElem?_eq_getElem hd, Option.some.injEq] at hGet
  rw [hGet] at hp; split at hp <;> simp only [AxisExpr.var, List.mem_singleton] at hp <;> exact hp ▸ (hDiag.1 ▸ hd)

private theorem diagonalCoordMap_toAllocCoord {b : BufferVal} {offs : List Int}
    (hDiag : DiagonalCoordMap b offs) (c : Coord) {d : Nat} (hd : d < b.rank) :
    (b.toAllocCoord c)[d]? = some (if (b.dim d).foldFactor > 0 then c.getD d 0 else offs.getD d 0 + c.getD d 0) := by
  simp only [BufferVal.toAllocCoord, CoordMap.eval, List.getElem?_map, hDiag.2.2 d hd, Option.map_some, Option.some.injEq]
  split <;> simp [AxisExpr.var, AxisExpr.eval]

private abbrev mkPtrBuf (ptr : BufPtr) (esV : Int) (rawDims : List DimVal) : BufferVal :=
  { backing := ptr.backing, elemSize := esV, dims := rawDims
    coordMap := (ptr.coord.zipIdx).map fun (offset, d) =>
      if d < rawDims.length then
        let dd := rawDims.getD d DimVal.broadcast
        if dd.stride == 0 then AxisExpr.const offset else if dd.foldFactor > 0 then AxisExpr.var d else ⟨offset - dd.min, [(d, 1)]⟩
      else AxisExpr.const offset }

private theorem buf_validate_of_nonneg {bk : BufBacking} {esV : Int} {rawDims : List DimVal} {cm : CoordMap}
    (hEs : esV ≥ 0) (hOk : ∀ d ∈ rawDims, d.allocExtent ≥ 0) :
    ({ backing := bk, elemSize := esV, dims := rawDims, coordMap := cm } : BufferVal).validate = true := by
  simp only [BufferVal.validate, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]; exact ⟨hEs, hOk⟩

/-- Unconditional properties of `buildMakeBufferVal` emitted for `.shiftedMakeBuffer`
    (valid whether `rawDims` is empty or non-empty). -/
theorem shiftedMakeBuffer_any_props {parent : BufferVal} {atVals : List (Option Int)}
    {esV : Int} {rawDims : List DimVal}
    (hEs : esV ≥ 0)
    (hRawNb : ∀ d ∈ rawDims, d.stride ≠ 0)
    (hRawOk : ∀ d ∈ rawDims, d.allocExtent ≥ 0) :
    ∃ child : BufferVal,
      buildMakeBufferVal (some (.ptr (parent.bufferAt atVals))) esV rawDims = .ok child ∧
      child.validate = true ∧
      child.elemSize = esV ∧
      child.dims = rawDims ∧
      NonBroadcast child ∧
      CoordMapInRange child ∧
      (child.backing = parent.backing ∨ child.backing = .none) := by
  have hDrop := dropTrailingBroadcasts_of_all_nonzero hRawNb
  cases hAt : parent.bufferAt atVals with
  | none =>
    exact ⟨⟨.none, esV, rawDims, CoordMap.identity rawDims.length⟩, by simp [buildMakeBufferVal, hDrop],
      buf_validate_of_nonneg hEs hRawOk, rfl, rfl, hRawNb, coordMapInRange_identity rawDims .none esV, Or.inr rfl⟩
  | some ptr =>
    have hPtrBk : ptr.backing = parent.backing := by
      unfold BufferVal.bufferAt at hAt
      split at hAt <;> [cases hAt; (dsimp only at hAt; split at hAt <;> [cases hAt; exact congrArg BufPtr.backing (Option.some.inj hAt.symm)])]
    refine ⟨mkPtrBuf ptr esV rawDims, by simp [buildMakeBufferVal, hDrop, mkPtrBuf], buf_validate_of_nonneg hEs hRawOk,
      rfl, rfl, hRawNb, ?_, Or.inl hPtrBk⟩
    intro ae hae p hp; obtain ⟨⟨off, d⟩, _, rfl⟩ := List.mem_map.mp hae; dsimp only at hp
    split at hp <;> [split at hp <;> [simp [AxisExpr.const] at hp;
      (split at hp <;> (simp only [AxisExpr.var, List.mem_singleton] at hp; exact hp ▸ ‹_›))]; simp [AxisExpr.const] at hp]

/-- Exact properties of `buildMakeBufferVal` emitted for `.shiftedMakeBuffer` when the child box
    is non-empty and `parent` is a live `NonBroadcast` buffer with `DiagonalCoordMap parent pOffs`:
    `parent.bufferAt atVals` returns `some ptr`, `child` inherits `parent.backing`, preserves
    `DiagonalCoordMap` with summed offsets `pOffs + offVals`, and satisfies
    `child.toAllocCoord c = parent.toAllocCoord (c + offVals)` on every coordinate `c`! -/
theorem shiftedMakeBuffer_nonempty_props {parent : BufferVal} {pOffs offVals : List Int}
    {inh : List Bool} {atVals : List (Option Int)} {esV : Int} {rawDims : List DimVal}
    {r : Nat}
    (hRankP : parent.rank = r)
    (hBkP : parent.backing.isNone = false)
    (hDiagP : DiagonalCoordMap parent pOffs)
    (hEs : esV ≥ 0)
    (hRawLen : rawDims.length = r)
    (hOffLen : offVals.length = r)
    (hAtLen : atVals.length = r)
    (hRawProps : ∀ d < r, ∀ dv, rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.allocExtent ≥ 0 ∧
      (inh.getD d false = true →
        dv.foldFactor > 0 ∧ (parent.dim d).foldFactor > 0 ∧ offVals.getD d 0 = 0 ∧ atVals[d]? = some none) ∧
      (inh.getD d false = false →
        dv.foldFactor ≤ 0 ∧ (parent.dim d).foldFactor ≤ 0 ∧
        atVals[d]? = some (some (dv.min + offVals.getD d 0)) ∧
        (parent.dim d).Contains (dv.min + offVals.getD d 0))) :
    ∃ child : BufferVal,
      buildMakeBufferVal (some (.ptr (parent.bufferAt atVals))) esV rawDims = .ok child ∧
      child.validate = true ∧
      child.backing = parent.backing ∧
      child.elemSize = esV ∧
      child.dims = rawDims ∧
      NonBroadcast child ∧
      DiagonalCoordMap child (List.zipWith (· + ·) pOffs offVals) ∧
      (∀ c : Coord,
        child.toAllocCoord c =
          parent.toAllocCoord ((List.range r).map fun d => c.getD d 0 + offVals.getD d 0)) := by
  have hPOffLen : pOffs.length = r := hRankP ▸ hDiagP.2.1
  have hRawNb : ∀ d ∈ rawDims, d.stride ≠ 0 := fun d hd => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd; have := (hRawProps i (hRawLen ▸ hi) _ (List.getElem?_eq_getElem hi)).1; omega
  have hDrop := dropTrailingBroadcasts_of_all_nonzero hRawNb
  have hSum (d : Nat) (hd : d < r) : (List.zipWith (· + ·) pOffs offVals).getD d 0 = pOffs.getD d 0 + offVals.getD d 0 := by
    simp [List.getD_eq_getElem?_getD, List.getElem?_zipWith,
      List.getElem?_eq_getElem (show d < pOffs.length by omega), List.getElem?_eq_getElem (show d < offVals.length by omega)]
  have hInBounds : ((atVals.zipIdx).all fun p => match p.1 with | some v => (parent.dim p.2).contains v | none => true) = true := by
    rw [List.all_eq_true]; intro ⟨at?, i⟩ hp; have hAtI := mem_zipIdx_iff.mp hp
    have hiR : i < r := hAtLen ▸ (List.getElem?_eq_some_iff.mp hAtI).1
    have hP := hRawProps i hiR _ (List.getElem?_eq_getElem (hRawLen.symm ▸ hiR))
    cases hInh : inh.getD i false with
    | true => have hN := (hP.2.2.1 hInh).2.2.2; rw [hAtI, Option.some.injEq] at hN; simp [hN]
    | false => obtain ⟨_, _, hS, hCont⟩ := hP.2.2.2 hInh; rw [hAtI, Option.some.injEq] at hS; rw [hS]; exact (DimVal.contains_iff _ _).mpr hCont
  set fullCoord : Coord := (List.range parent.rank).map fun i =>
    match atVals.getD i none with | some v => v | none => let di := parent.dim i; if di.stride == 0 || di.foldFactor > 0 then 0 else di.min
  set ptr : BufPtr := ⟨parent.backing, parent.toAllocCoord fullCoord⟩
  have hAtSome : parent.bufferAt atVals = some ptr := by
    unfold BufferVal.bufferAt; simp only [hBkP, Bool.false_eq_true, ↓reduceIte]; split
    · rename_i hBad; simp only [Bool.not_eq_true'] at hBad; exact Bool.noConfusion (hInBounds.symm.trans hBad)
    · rfl
  have hPtrCoordGet (d : Nat) (hd : d < r) : ptr.coord[d]? =
      some (if inh.getD d false then 0 else pOffs.getD d 0 + (rawDims[d]'(hRawLen.symm ▸ hd)).min + offVals.getD d 0) := by
    have hdP : d < parent.rank := hRankP.symm ▸ hd; have hP := hRawProps d hd _ (List.getElem?_eq_getElem (hRawLen.symm ▸ hd))
    rw [show ptr.coord[d]? = _ from diagonalCoordMap_toAllocCoord hDiagP fullCoord hdP]
    cases hInh : inh.getD d false with
    | true => obtain ⟨_, hFlP, _, hAtN⟩ := hP.2.2.1 hInh; simp [fullCoord, hFlP, List.getD_eq_getElem?_getD, List.getElem?_range hdP, hAtN]
    | false =>
      obtain ⟨_, hFlP, hAtS, _⟩ := hP.2.2.2 hInh
      simp only [show ¬ ((parent.dim d).foldFactor > 0) by omega, Bool.false_eq_true, ↓reduceIte, fullCoord,
        List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hdP, Option.map_some, Option.getD_some, hAtS, Option.some.injEq]; omega
  set child := mkPtrBuf ptr esV rawDims
  have hDiagC : DiagonalCoordMap child (List.zipWith (· + ·) pOffs offVals) := by
    refine ⟨by simp [child, mkPtrBuf, ptr, BufferVal.toAllocCoord, CoordMap.eval, hDiagP.1, hRankP]; exact hRawLen.symm,
      by simp [child, BufferVal.rank, hPOffLen, hOffLen, hRawLen], fun d hd => ?_⟩
    have hdR : d < r := by simpa [child, BufferVal.rank, hRawLen] using hd
    have hRawD : d < rawDims.length := hRawLen.symm ▸ hdR
    have hP := hRawProps d hdR _ (List.getElem?_eq_getElem hRawD)
    simp only [child, BufferVal.dim, List.getElem?_map, List.getElem?_zipIdx, hPtrCoordGet d hdR, Nat.zero_add, Option.map_some,
      Option.some.injEq, hRawD, ↓reduceIte, show rawDims.getD d DimVal.broadcast = rawDims[d] from buf_dim_eq_getElem (b := child) hRawD, hP.1,
      show ((1 : Int) == 0) = false by decide, Bool.false_eq_true]
    cases hInh : inh.getD d false with
    | true => simp [(hP.2.2.1 hInh).1]
    | false =>
      have := (hP.2.2.2 hInh).1
      simp only [Bool.false_eq_true, ↓reduceIte, show ¬ (rawDims[d].foldFactor > 0) by omega, hSum d hdR]; congr 1; omega
  refine ⟨child, by rw [hAtSome]; simp [buildMakeBufferVal, hDrop, child, mkPtrBuf],
    buf_validate_of_nonneg hEs fun d hd =>
      let ⟨i, hi, hgi⟩ := List.getElem_of_mem hd; hgi ▸ (hRawProps i (hRawLen ▸ hi) _ (List.getElem?_eq_getElem hi)).2.1,
    rfl, rfl, rfl, hRawNb, hDiagC, fun c => ?_⟩
  apply List.ext_getElem?; intro d
  by_cases hd : d < r
  · have hRawD : d < rawDims.length := hRawLen.symm ▸ hd; have hP := hRawProps d hd _ (List.getElem?_eq_getElem hRawD)
    rw [diagonalCoordMap_toAllocCoord hDiagC c (by simp [child, BufferVal.rank, hRawLen, hd]),
      diagonalCoordMap_toAllocCoord hDiagP _ (hRankP.symm ▸ hd), show child.dim d = rawDims[d] from buf_dim_eq_getElem hRawD]
    simp only [Option.some.injEq, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.getD_some]
    cases hInh : inh.getD d false with
    | true => obtain ⟨h1, h2, h3, _⟩ := hP.2.2.1 hInh; rw [List.getD_eq_getElem?_getD] at h3; simp [h1, h2, h3]
    | false => obtain ⟨h1, h2, _, _⟩ := hP.2.2.2 hInh; have hS := hSum d hd; simp only [List.getD_eq_getElem?_getD] at hS; split_ifs <;> omega
  · simp only [BufferVal.toAllocCoord, CoordMap.eval, List.getElem?_map]
    rw [List.getElem?_eq_none (by rw [hDiagC.1]; simp [child, BufferVal.rank, hRawLen]; omega),
      List.getElem?_eq_none (by rw [hDiagP.1, hRankP]; omega)]; rfl

/-! #### `.sliceView` Bridge -/

theorem evalEdgeMap_sliceView_getD_eq_insertSlicedCoords {tr : AliasTransform}
    {slices : List (Option Expr)} (hEk : tr.emitKind = .sliceView slices)
    (parentRank : Nat) (offVals : List Int) (sliceVals : List (Option Int)) (c : Coord) :
    ∀ d < parentRank,
      (evalEdgeMap tr parentRank offVals sliceVals c).getD d 0 =
        (insertSlicedCoords sliceVals c).getD d 0 := by
  unfold evalEdgeMap; rw [hEk]; dsimp only
  suffices ∀ (n : Nat) (svs : List (Option Int)) (ci d : Nat), d < n →
      (evalEdgeMap.ins c n svs ci).getD d 0 = (insertSlicedCoords svs (c.drop ci)).getD d 0 from
    fun d hd => by simpa using this parentRank sliceVals 0 d hd
  intro n; induction n with
  | zero => intro _ _ _ hd; omega
  | succ _ ih =>
    intro svs ci d hd; cases svs with
    | nil => cases d with
      | zero => simp [evalEdgeMap.ins, insertSlicedCoords, List.getD_eq_getElem?_getD]
      | succ d' =>
        simpa [evalEdgeMap.ins, insertSlicedCoords, List.getD_eq_getElem?_getD, Nat.add_assoc, Nat.add_comm 1 d']
          using ih [] (ci + 1) d' (by omega)
    | cons s? sRest => cases s? with
      | some _ => cases d with | zero => rfl | succ d' => exact ih sRest ci d' (by omega)
      | none => rw [insertSlicedCoords_cons_none]; cases d with
        | zero => simp [evalEdgeMap.ins, List.getD_eq_getElem?_getD]
        | succ d' => simpa [evalEdgeMap.ins, List.tail_drop] using ih sRest (ci + 1) d' (by omega)

end Slinky.Builder
