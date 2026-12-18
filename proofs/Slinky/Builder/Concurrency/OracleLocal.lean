/-
Local-allocation & copy-lowering infrastructure for the concurrent swap oracle:
1. `SameOuterStmt` & `LocalLocEnvOk`: structural relation tracking multi-step `InPlaceBodySteps`
   rewrites (local `.allocate` → `.cloneBuffer` / `.cropBuffer` chains) while preserving worker-local
   backing (`≥ N₀`) and evaluated dimension domains.
2. `LoweredCopySpec`: dim-0 peeling specification for `lowerCopyStmt` / `implementCopiesAux`
   relating lowered `.copyStmt` loops back to the original unlowered `.copyStmt`.
-/

module

public import Slinky.Builder.Concurrency.OraclePipe

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `SameOuterStmt` & `LocalLocEnvOk` for `InPlaceBodySteps` -/

abbrev LocalAllocMap := Var → Option (List DimExpr)

def killLoc (w : Var) (loc : LocalAllocMap) : LocalAllocMap :=
  fun v =>
    if v == w then none
    else match loc v with
      | some dims => if dims.any (dimExprMentionsVar w) then none else some dims
      | none => none

def killLocOpt (w? : Option Var) (loc : LocalAllocMap) : LocalAllocMap :=
  match w? with | some w => killLoc w loc | none => loc

def killLocList (ws : List Var) (loc : LocalAllocMap) : LocalAllocMap :=
  ws.foldr killLoc loc

def addLoc (sym : Var) (dims : List DimExpr) (loc : LocalAllocMap) : LocalAllocMap :=
  if dims.all (fun d => d.stride.isNone) && dims.all isPureDimExpr &&
     !dims.any (dimExprMentionsVar sym) then
    fun v => if v == sym then some dims else killLoc sym loc v
  else
    killLoc sym loc

private theorem killLoc_eq_of_ne {w v : Var} {loc : LocalAllocMap} {dims : List DimExpr}
    (hNe : v ≠ w) (hLoc : loc v = some dims) (hNoM : dims.any (dimExprMentionsVar w) = false) :
    killLoc w loc v = some dims := by
  simp [killLoc, beq_false_of_ne hNe, hLoc, hNoM]

private theorem addLoc_self {sym : Var} {dims : List DimExpr} {loc : LocalAllocMap}
    (hStr : dims.all (fun d => d.stride.isNone) = true)
    (hPure : dims.all isPureDimExpr = true)
    (hNoM : dims.any (dimExprMentionsVar sym) = false) :
    addLoc sym dims loc sym = some dims := by
  simp [addLoc, hStr, hPure, hNoM]

private theorem addLoc_other {sym v : Var} {dims dimsV : List DimExpr} {loc : LocalAllocMap}
    (hNe : v ≠ sym) (hLoc : loc v = some dimsV) (hNoM : dimsV.any (dimExprMentionsVar sym) = false) :
    addLoc sym dims loc v = some dimsV := by
  unfold addLoc; split
  · simp [beq_false_of_ne hNe, killLoc_eq_of_ne hNe hLoc hNoM]
  · exact killLoc_eq_of_ne hNe hLoc hNoM

private theorem killLocList_eq_of_not_mem {ws : List Var} {v : Var} {loc : LocalAllocMap}
    {dims : List DimExpr}
    (hNotMem : v ∉ ws) (hLoc : loc v = some dims)
    (hNoM : ∀ w ∈ ws, dims.any (dimExprMentionsVar w) = false) :
    killLocList ws loc v = some dims := by
  induction ws with
  | nil => exact hLoc
  | cons w rest ih =>
    simp only [killLocList, List.foldr_cons]
    have hRec := ih (fun h => hNotMem (List.mem_cons_of_mem _ h))
      (fun u hu => hNoM u (List.mem_cons_of_mem _ hu))
    exact killLoc_eq_of_ne (fun h => hNotMem (h ▸ List.mem_cons_self)) hRec
      (hNoM w List.mem_cons_self)

private theorem dims_no_var_of_any_shadowed {dims : List DimExpr} {shadowed : List Var} {w : Var}
    (hAny : dims.any (dimExprMentionsAny shadowed) = false) (hw : w ∈ shadowed) :
    dims.any (dimExprMentionsVar w) = false := by
  by_contra hT; simp only [Bool.not_eq_false, List.any_eq_true] at hT
  obtain ⟨de, hde, hM⟩ := hT
  have h1 : dims.any (dimExprMentionsAny shadowed) = true :=
    List.any_eq_true.mpr ⟨de, hde, List.any_eq_true.mpr ⟨w, hw, hM⟩⟩
  rw [hAny] at h1; cases h1

mutual

/-- Structural correspondence between a raw statement `orig` and an in-place-optimized statement `opt`
    under local-allocation map `loc`: every outer statement is identical, and every rewritten inner
    `.allocate` becomes `.cloneBuffer` or `.cropBuffer` referencing a tracked local allocation. -/
inductive SameOuterStmt : LocalAllocMap → Stmt → Stmt → Prop where
  | nop (loc) : SameOuterStmt loc .nop .nop
  | callStmt (loc opId ins outs scalars attrs) :
      SameOuterStmt loc (.callStmt opId ins outs scalars attrs) (.callStmt opId ins outs scalars attrs)
  | copyStmt (loc copyOp src srcX dst dstX pad?) :
      SameOuterStmt loc (.copyStmt copyOp src srcX dst dstX pad?) (.copyStmt copyOp src srcX dst dstX pad?)
  | check (loc cond) : SameOuterStmt loc (.check cond) (.check cond)
  | block {loc xs ys} : SameOuterStmtList loc xs ys → SameOuterStmt loc (.block xs) (.block ys)
  | letStmt {loc lets b1 b2 isCl isCo maxS} :
      SameOuterStmt (if isCl then fun _ => none else killLocList (lets.map Prod.fst) loc) b1 b2 →
      SameOuterStmt loc (.letStmt lets b1 isCl isCo maxS) (.letStmt lets b2 isCl isCo maxS)
  | loop {loc sym mw bnds stp b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.loop sym mw bnds stp b1) (.loop sym mw bnds stp b2)
  | allocate {loc sym stg es dims b1 b2} :
      SameOuterStmt (addLoc sym dims loc) b1 b2 →
      SameOuterStmt loc (.allocate sym stg es dims b1) (.allocate sym stg es dims b2)
  | allocate_clone {loc symB stgB esB dimsB symA dimsA b1 b2} :
      loc symA = some dimsA →
      dimsB.all isPureDimExpr = true →
      dimsA.all isPureDimExpr = true →
      dimsA.all (fun d => d.stride.isNone) = true →
      dimExprListEquiv dimsB dimsA = true →
      SameOuterStmt (addLoc symB dimsB loc) b1 b2 →
      SameOuterStmt loc (.allocate symB stgB esB dimsB b1) (.cloneBuffer symB symA b2)
  | allocate_crop {loc symB stgB esB dimsB symA dimsA b1 b2} :
      loc symA = some dimsA →
      dimsB.all isPureDimExpr = true →
      dimsA.all isPureDimExpr = true →
      dimsA.length = dimsB.length →
      (∀ i < dimsA.length, ∀ dA dB, dimsA[i]? = some dA → dimsB[i]? = some dB → checkDimCropCompat dA dB = true) →
      SameOuterStmt (addLoc symB dimsB loc) b1 b2 →
      SameOuterStmt loc (.allocate symB stgB esB dimsB b1) (.cropBuffer symB symA (dimsB.map (·.bounds)) b2)
  | makeBuffer {loc sym base? es? dims b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.makeBuffer sym base? es? dims b1) (.makeBuffer sym base? es? dims b2)
  | cloneBuffer {loc sym src b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.cloneBuffer sym src b1) (.cloneBuffer sym src b2)
  | cropBuffer {loc sym src bnds b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.cropBuffer sym src bnds b1) (.cropBuffer sym src bnds b2)
  | cropDim {loc sym src d bnds b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.cropDim sym src d bnds b1) (.cropDim sym src d bnds b2)
  | sliceBuffer {loc sym src atC b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.sliceBuffer sym src atC b1) (.sliceBuffer sym src atC b2)
  | sliceDim {loc sym src d atC b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.sliceDim sym src d atC b1) (.sliceDim sym src d atC b2)
  | transpose {loc sym src perm b1 b2} :
      SameOuterStmt (killLoc sym loc) b1 b2 →
      SameOuterStmt loc (.transpose sym src perm b1) (.transpose sym src perm b2)
  | async {loc sym? t1 t2 b1 b2} :
      SameOuterStmt loc t1 t2 →
      SameOuterStmt (killLocOpt sym? loc) b1 b2 →
      SameOuterStmt loc (.async sym? t1 b1) (.async sym? t2 b2)

inductive SameOuterStmtList : LocalAllocMap → List Stmt → List Stmt → Prop where
  | nil (loc) : SameOuterStmtList loc [] []
  | cons {loc x y xs ys} :
      SameOuterStmt loc x y → SameOuterStmtList loc xs ys →
      SameOuterStmtList loc (x :: xs) (y :: ys)

end

theorem sameOuterStmt_refl :
    (∀ s loc, SameOuterStmt loc s s) ∧ (∀ ss loc, SameOuterStmtList loc ss ss) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ loc, SameOuterStmt loc s s) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ loc, SameOuterStmtList loc ss ss) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle loc
      cases s with
      | nop => exact .nop loc
      | callStmt => exact .callStmt loc _ _ _ _ _
      | copyStmt => exact .copyStmt loc _ _ _ _ _ _
      | check => exact .check loc _
      | block xs => exact .block ((ih _ (by simp at hle; omega)).2 xs le_rfl loc)
      | letStmt _ body _ _ _ => exact .letStmt ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | loop _ _ _ _ body => exact .loop ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | allocate _ _ _ _ body => exact .allocate ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | makeBuffer _ _ _ _ body => exact .makeBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | cloneBuffer _ _ body => exact .cloneBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | cropBuffer _ _ _ body => exact .cropBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | cropDim _ _ _ _ body => exact .cropDim ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | sliceBuffer _ _ _ body => exact .sliceBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | sliceDim _ _ _ _ body => exact .sliceDim ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | transpose _ _ _ body => exact .transpose ((ih _ (by simp at hle; omega)).1 body le_rfl _)
      | async _ t b =>
        exact .async ((ih _ (by simp at hle; omega)).1 t le_rfl loc)
          ((ih _ (by simp at hle; omega)).1 b le_rfl _)
    · intro ss hle loc
      cases ss with
      | nil => exact .nil loc
      | cons x rest =>
        exact .cons ((ih _ (by simp at hle; omega)).1 x le_rfl loc)
          ((ih _ (by simp at hle; omega)).2 rest le_rfl loc)

private theorem tryAliasTarget_dimsA_props {symA : Var} {stgA : MemoryType} {esA : Expr}
    {dimsA : List DimExpr} :
    ∀ {aliasesA shadowed : List Var} {s s' : Stmt},
      tryAliasTarget symA stgA esA dimsA aliasesA shadowed s = some s' →
      dimsA.all isPureDimExpr = true ∧
      dimsA.all (fun d => d.stride.isNone) = true ∧
      dimsA.any (dimExprMentionsAny shadowed) = false
  | aliasesA, shadowed, s, s', hTry => by
    have hSub : ∀ {ws1 ws2 : List Var}, (∀ w ∈ ws1, w ∈ ws2) →
        dimsA.any (dimExprMentionsAny ws2) = false → dimsA.any (dimExprMentionsAny ws1) = false := by
      intro ws1 ws2 hIn hF
      by_contra hT; simp only [Bool.not_eq_false, List.any_eq_true] at hT
      obtain ⟨de, hde, hM⟩ := hT; obtain ⟨w, hw, hW⟩ := List.any_eq_true.mp hM
      have := dims_no_var_of_any_shadowed hF (hIn w hw)
      have h1 : dimsA.any (dimExprMentionsVar w) = true := List.any_eq_true.mpr ⟨de, hde, hW⟩
      rw [this] at h1; cases h1
    cases s with
    | allocate symB stgB esB dimsB bodyB =>
      unfold tryAliasTarget at hTry; dsimp only at hTry
      split at hTry
      · rename_i hDir
        split at hDir; swap; · cases hDir
        cases hC : checkInPlaceCompat stgA esA dimsA stgB esB dimsB shadowed with
        | none => rw [hC] at hDir; cases hDir
        | some kind =>
          have hInv := checkInPlaceCompat_inv hC
          refine ⟨hInv.2.2.2.1, ?_, hInv.2.2.2.2.2.2.1⟩
          cases kind with
          | clone => exact hInv.2.2.2.2.2.2.2.2.1
          | crop bounds =>
            obtain ⟨_, hLen, hCC⟩ := hInv.2.2.2.2.2.2.2.2
            refine List.all_eq_true.mpr fun dA hdA => ?_
            obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdA
            have hiB : i < dimsB.length := hLen ▸ hi
            have hK := hCC i hi dimsA[i] dimsB[i] (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiB)
            simp only [checkDimCropCompat, Bool.and_eq_true] at hK; exact hK.1.1.1.1
      · split at hTry; · cases hTry
        obtain ⟨b', hRec, _⟩ := Option.map_eq_some_iff.mp hTry
        have hP := tryAliasTarget_dimsA_props hRec
        exact ⟨hP.1, hP.2.1, hSub (fun w hw => List.mem_cons_of_mem _ hw) hP.2.2⟩
    | makeBuffer _ _ _ _ body | cloneBuffer _ _ body | cropBuffer _ _ _ body
    | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
    | transpose _ _ _ body =>
      unfold tryAliasTarget at hTry
      split at hTry; · cases hTry
      obtain ⟨b', hRec, _⟩ := Option.map_eq_some_iff.mp hTry
      have hP := tryAliasTarget_dimsA_props hRec
      exact ⟨hP.1, hP.2.1, hSub (fun w hw => List.mem_cons_of_mem _ hw) hP.2.2⟩
    | letStmt lets body _ _ _ =>
      unfold tryAliasTarget at hTry
      split at hTry; · cases hTry
      obtain ⟨b', hRec, _⟩ := Option.map_eq_some_iff.mp hTry
      have hP := tryAliasTarget_dimsA_props hRec
      exact ⟨hP.1, hP.2.1, hSub (fun w hw => List.mem_append_right _ hw) hP.2.2⟩
    | _ => unfold tryAliasTarget at hTry; cases hTry

private theorem sameOuterStmt_tryAliasTarget {symA : Var} {stgA : MemoryType} {esA : Expr}
    {dimsA : List DimExpr} :
    ∀ {loc : LocalAllocMap} {orig s1 s2 : Stmt} {aliasesA shadowed : List Var},
      SameOuterStmt loc orig s1 →
      loc symA = some dimsA →
      tryAliasTarget symA stgA esA dimsA aliasesA shadowed s1 = some s2 →
      SameOuterStmt loc orig s2 := by
  intro loc orig s1 s2 aliasesA shadowed hSO hLoc hTry
  suffices ∀ n, ∀ {loc : LocalAllocMap} {orig s1 s2 : Stmt} {aliasesA shadowed : List Var},
      sizeOf s1 ≤ n → SameOuterStmt loc orig s1 → loc symA = some dimsA →
      tryAliasTarget symA stgA esA dimsA aliasesA shadowed s1 = some s2 →
      SameOuterStmt loc orig s2 from this _ le_rfl hSO hLoc hTry
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro loc orig s1 s2 aliasesA shadowed hle hSO hLoc hTry
    cases hSO with
    | allocate hB =>
      rename_i symB stgB esB dimsB origB bodyB
      unfold tryAliasTarget at hTry; dsimp only at hTry
      split at hTry
      · rename_i s' hDir
        injection hTry with hEq; subst hEq
        split at hDir; swap; · cases hDir
        cases hC : checkInPlaceCompat stgA esA dimsA stgB esB dimsB shadowed with
        | none => rw [hC] at hDir; cases hDir
        | some kind =>
          rw [hC] at hDir; have hInv := checkInPlaceCompat_inv hC
          cases kind with
          | clone =>
            dsimp only at hDir; split at hDir; swap; · cases hDir
            injection hDir with hEq; subst hEq
            exact .allocate_clone hLoc hInv.2.2.2.2.1 hInv.2.2.2.1
              hInv.2.2.2.2.2.2.2.2.1 hInv.2.2.2.2.2.2.2.2.2 hB
          | crop bounds =>
            dsimp only at hDir; split at hDir; swap; · cases hDir
            injection hDir with hEq; subst hEq
            obtain ⟨rfl, hLen, hCC⟩ := hInv.2.2.2.2.2.2.2.2
            exact .allocate_crop hLoc hInv.2.2.2.2.1 hInv.2.2.2.1 hLen hCC hB
      · split at hTry; · cases hTry
        rename_i hNeB
        have hNe : symA ≠ symB := fun h => hNeB (by simp [h])
        obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
        have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
        exact .allocate (ih _ (by simp at hle; omega) le_rfl hB (addLoc_other hNe hLoc hNoM) hRec)
    | allocate_clone hA hPB hPA hStr hEq hB =>
      rename_i symB _ _ dimsB symA' _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      have hNe : symA ≠ symB := fun h => hNeB (by simp [h])
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .allocate_clone hA hPB hPA hStr hEq (ih _ (by simp at hle; omega) le_rfl hB (addLoc_other hNe hLoc hNoM) hRec)
    | allocate_crop hA hPB hPA hLen hCC hB =>
      rename_i symB _ _ dimsB symA' _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      have hNe : symA ≠ symB := fun h => hNeB (by simp [h])
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .allocate_crop hA hPB hPA hLen hCC (ih _ (by simp at hle; omega) le_rfl hB (addLoc_other hNe hLoc hNoM) hRec)
    | letStmt hB =>
      rename_i lets _ _ isCl isCo maxS
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hCond
      simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at hCond
      have hIsCl : isCl = false := hCond.1.1
      have hNotIn : symA ∉ lets.map Prod.fst := by
        intro hM; obtain ⟨⟨w, e⟩, hwe, hEq⟩ := List.mem_map.mp hM
        dsimp only at hEq; subst hEq
        have : lets.any (fun (u, _) => u == w) = true := List.any_eq_true.mpr ⟨(w, e), hwe, by simp⟩
        rw [hCond.1.2] at this; cases this
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hSh := (tryAliasTarget_dimsA_props hRec).2.2
      have hLoc' : (if isCl then fun _ => none else killLocList (lets.map Prod.fst) loc) symA = some dimsA := by
        simp only [hIsCl, Bool.false_eq_true, ↓reduceIte]
        exact killLocList_eq_of_not_mem hNotIn hLoc fun w hw =>
          dims_no_var_of_any_shadowed hSh (List.mem_append_left _ hw)
      exact .letStmt (ih _ (by simp at hle; omega) le_rfl hB hLoc' hRec)
    | makeBuffer hB =>
      rename_i sym _ _ _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hCond; simp only [Bool.or_eq_true, not_or, beq_iff_eq] at hCond
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .makeBuffer (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (Ne.symm hCond.1) hLoc hNoM) hRec)
    | cloneBuffer hB =>
      rename_i sym _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .cloneBuffer (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (fun h => hNeB (by simp [h])) hLoc hNoM) hRec)
    | cropBuffer hB =>
      rename_i sym _ _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .cropBuffer (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (fun h => hNeB (by simp [h])) hLoc hNoM) hRec)
    | cropDim hB =>
      rename_i sym _ _ _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .cropDim (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (fun h => hNeB (by simp [h])) hLoc hNoM) hRec)
    | sliceBuffer hB =>
      rename_i sym _ _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .sliceBuffer (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (fun h => hNeB (by simp [h])) hLoc hNoM) hRec)
    | sliceDim hB =>
      rename_i sym _ _ _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .sliceDim (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (fun h => hNeB (by simp [h])) hLoc hNoM) hRec)
    | transpose hB =>
      rename_i sym _ _ _ _
      unfold tryAliasTarget at hTry; split at hTry; · cases hTry
      rename_i hNeB
      obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hTry
      have hNoM := dims_no_var_of_any_shadowed (tryAliasTarget_dimsA_props hRec).2.2 List.mem_cons_self
      exact .transpose (ih _ (by simp at hle; omega) le_rfl hB (killLoc_eq_of_ne (fun h => hNeB (by simp [h])) hLoc hNoM) hRec)
    | nop | callStmt | copyStmt | check | block _ | loop _ | async _ _ =>
      unfold tryAliasTarget at hTry; cases hTry

theorem sameOuterStmt_aliasStep :
    (∀ {loc orig s1 s2}, SameOuterStmt loc orig s1 → aliasInPlaceStep s1 = some s2 → SameOuterStmt loc orig s2) ∧
    (∀ {loc xs ys zs}, SameOuterStmtList loc xs ys → aliasInPlaceStepList ys = some zs → SameOuterStmtList loc xs zs) := by
  suffices ∀ n,
      (∀ {loc orig s1 s2}, sizeOf s1 ≤ n → SameOuterStmt loc orig s1 → aliasInPlaceStep s1 = some s2 → SameOuterStmt loc orig s2) ∧
      (∀ {loc xs ys zs}, sizeOf ys ≤ n → SameOuterStmtList loc xs ys → aliasInPlaceStepList ys = some zs → SameOuterStmtList loc xs zs) from
    ⟨fun hSO hSt => (this _).1 le_rfl hSO hSt, fun hSO hSt => (this _).2 le_rfl hSO hSt⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro loc orig s1 s2 hle hSO hSt
      cases hSO with
      | nop | callStmt | copyStmt | check | async _ _ => unfold aliasInPlaceStep at hSt; cases hSt
      | block hL =>
        unfold aliasInPlaceStep at hSt; obtain ⟨zs, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .block ((ih _ (by simp at hle; omega)).2 le_rfl hL hRec)
      | letStmt hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .letStmt ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | loop hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .loop ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | allocate hB =>
        rename_i sym stg es dims origB bodyB
        unfold aliasInPlaceStep at hSt
        cases hTry : tryAliasTarget sym stg es dims [sym] [sym] bodyB with
        | some b2 =>
          rw [hTry] at hSt; injection hSt with hEq; subst hEq
          have hP := tryAliasTarget_dimsA_props hTry
          have hNoM := dims_no_var_of_any_shadowed hP.2.2 List.mem_cons_self
          exact .allocate (sameOuterStmt_tryAliasTarget hB (addLoc_self hP.2.1 hP.1 hNoM) hTry)
        | none =>
          rw [hTry] at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
          exact .allocate ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | allocate_clone hA hPB hPA hStr hEq hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .allocate_clone hA hPB hPA hStr hEq ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | allocate_crop hA hPB hPA hLen hCC hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .allocate_crop hA hPB hPA hLen hCC ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | makeBuffer hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .makeBuffer ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | cloneBuffer hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .cloneBuffer ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | cropBuffer hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .cropBuffer ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | cropDim hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .cropDim ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | sliceBuffer hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .sliceBuffer ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | sliceDim hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .sliceDim ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
      | transpose hB =>
        unfold aliasInPlaceStep at hSt; obtain ⟨b2, hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
        exact .transpose ((ih _ (by simp at hle; omega)).1 le_rfl hB hRec)
    · intro loc xs ys zs hle hL hSt
      cases hL with
      | nil => unfold aliasInPlaceStepList at hSt; cases hSt
      | cons hx hr =>
        rename_i x y xs' ys'
        unfold aliasInPlaceStepList at hSt
        cases h1 : aliasInPlaceStep y with
        | some y' =>
          rw [h1] at hSt; injection hSt with hEq; subst hEq
          exact .cons ((ih _ (by simp at hle; omega)).1 le_rfl hx h1) hr
        | none =>
          rw [h1] at hSt; obtain ⟨zs', hRec, rfl⟩ := Option.map_eq_some_iff.mp hSt
          exact .cons hx ((ih _ (by simp at hle; omega)).2 le_rfl hr hRec)

theorem inPlaceBodySteps_sameOuter {orig opt : Stmt} (hSteps : InPlaceBodySteps orig opt) :
    SameOuterStmt (fun _ => none) orig opt := by
  suffices ∀ s1 s2, InPlaceBodySteps s1 s2 → ∀ {loc raw}, SameOuterStmt loc raw s1 → SameOuterStmt loc raw s2 from
    this orig opt hSteps (sameOuterStmt_refl.1 orig _)
  intro s1 s2 h; induction h with
  | refl => intro _ _ hSO; exact hSO
  | step hSt _ ih => intro _ _ hSO; exact ih (sameOuterStmt_aliasStep.1 hSO hSt)

/-- Runtime invariant on tracked worker-local allocations in `loc`: every `loc v = some dims`
    maps in `env` to a buffer `b` backed only by local (`≥ N₀`) or non-heap storage, whose
    coordinates lie inside the evaluated dimensions of `dims`. -/
def LocalLocEnvOk (N₀ : Nat) (fnEnv : PureExprEnv) (loc : LocalAllocMap) (env : Env) : Prop :=
  ∀ (v : Var) (dims : List DimExpr), loc v = some dims →
    ∃ (b : BufferVal) (rawDims : List DimVal),
      env.lookupBuf v = some b ∧
      (∀ id, b.backing = .alloc id → N₀ ≤ id.id) ∧
      evalDimExprs fnEnv (fun _ => false) env {} dims 1 DimVal.unfolded = .ok (rawDims, {}) ∧
      (∀ c : Coord, b.ContainsCoord c → ∀ d (dv : DimVal), rawDims[d]? = some dv → dv.contains (c.getD d 0) = true)

theorem localLocEnvOk_empty (N₀ : Nat) (fnEnv : PureExprEnv) (env : Env) :
    LocalLocEnvOk N₀ fnEnv (fun _ => none) env := fun _ _ h => by cases h

theorem localLocEnvOk_kill {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap} {env : Env}
    (hOk : LocalLocEnvOk N₀ fnEnv loc env) (w : Var) (val : RuntimeVal) :
    LocalLocEnvOk N₀ fnEnv (killLoc w loc) (env.set w val) := by
  intro v dims hK
  unfold killLoc at hK
  by_cases hvw : v = w
  · simp [hvw] at hK
  · simp only [beq_false_of_ne hvw, Bool.false_eq_true, ↓reduceIte] at hK
    cases hL : loc v with
    | none => rw [hL] at hK; cases hK
    | some dims' =>
      rw [hL] at hK; dsimp only at hK
      cases hM : dims'.any (dimExprMentionsVar w) with
      | true => rw [hM] at hK; cases hK
      | false =>
        rw [hM] at hK; injection hK with hEq; subst dims'
        obtain ⟨b, rawDims, hLk, hBk, hEv, hDom⟩ := hOk v dims hL
        have hEv' : evalDimExprs fnEnv (fun _ => false) (env.set w val) ({} : RuntimeState) dims 1 DimVal.unfolded = .ok (rawDims, {}) := by
          rw [evalDimExprs_env_congr_mentions fnEnv (fun _ => false) ({} : RuntimeState) 1 DimVal.unfolded (env₂ := env) fun u hu =>
            Env.set_ne env _ (fun h => by rw [h, hM] at hu; cases hu)]
          exact hEv
        exact ⟨b, rawDims, by rw [Env.lookupBuf, Env.set_ne env _ hvw]; exact hLk, hBk, hEv', hDom⟩

theorem localLocEnvOk_killList {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap}
    {env env' : Env} {ws : List Var}
    (hOk : LocalLocEnvOk N₀ fnEnv loc env)
    (hAg : ∀ v, v ∉ ws → env' v = env v) :
    LocalLocEnvOk N₀ fnEnv (killLocList ws loc) env' := by
  have hKillSpec : ∀ {ws' : List Var} {v : Var} {dims : List DimExpr},
      killLocList ws' loc v = some dims →
      v ∉ ws' ∧ loc v = some dims ∧ ∀ w ∈ ws', dims.any (dimExprMentionsVar w) = false := by
    intro ws'; induction ws' with
    | nil => intro _ _ h; exact ⟨by simp, h, fun _ h => by cases h⟩
    | cons w rest ih =>
      intro v dims h
      rw [killLocList, List.foldr_cons] at h
      change killLoc w (killLocList rest loc) v = some dims at h
      unfold killLoc at h
      by_cases hvw : v = w
      · simp [hvw] at h
      · simp only [beq_false_of_ne hvw, Bool.false_eq_true, ↓reduceIte] at h
        cases hR : killLocList rest loc v with
        | none => rw [hR] at h; cases h
        | some dims' =>
          rw [hR] at h; dsimp only at h
          cases hM : dims'.any (dimExprMentionsVar w) with
          | true => rw [hM] at h; cases h
          | false =>
            rw [hM] at h; injection h with hEq; subst dims'
            obtain ⟨hNM, hL, hNoM⟩ := ih hR
            exact ⟨fun h => (List.mem_cons.mp h).elim hvw hNM, hL,
              fun u hu => (List.mem_cons.mp hu).elim (fun e => e ▸ hM) (hNoM u)⟩
  intro v dims hK
  obtain ⟨hNM, hL, hNoM⟩ := hKillSpec hK
  obtain ⟨b, rawDims, hLk, hBk, hEv, hDom⟩ := hOk v dims hL
  have hEv' : evalDimExprs fnEnv (fun _ => false) env' ({} : RuntimeState) dims 1 DimVal.unfolded = .ok (rawDims, {}) := by
    rw [evalDimExprs_env_congr_mentions fnEnv (fun _ => false) ({} : RuntimeState) 1 DimVal.unfolded (env₂ := env) fun u hu =>
      hAg u (fun hIn => by rw [hNoM u hIn] at hu; cases hu)]
    exact hEv
  exact ⟨b, rawDims, by rw [Env.lookupBuf, hAg v hNM]; exact hLk, hBk, hEv', hDom⟩

theorem localLocEnvOk_add {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap} {env : Env}
    (hOk : LocalLocEnvOk N₀ fnEnv loc env) (sym : Var) (dims : List DimExpr) (b : BufferVal)
    (hBk : ∀ id, b.backing = .alloc id → N₀ ≤ id.id)
    (hSelf : dims.all (fun d => d.stride.isNone) = true → dims.all isPureDimExpr = true →
      dims.any (dimExprMentionsVar sym) = false →
      ∃ rawDims : List DimVal,
        evalDimExprs fnEnv (fun _ => false) env {} dims 1 DimVal.unfolded = .ok (rawDims, {}) ∧
        ∀ c : Coord, b.ContainsCoord c → ∀ d (dv : DimVal), rawDims[d]? = some dv → dv.contains (c.getD d 0) = true) :
    LocalLocEnvOk N₀ fnEnv (addLoc sym dims loc) (env.set sym (.buf b)) := by
  unfold addLoc; split
  · rename_i hCond
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
    intro v dimsV hA
    by_cases hvs : v = sym
    · subst hvs; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hA; subst hA
      obtain ⟨rawDims, hEv, hDom⟩ := hSelf hCond.1.1 hCond.1.2 hCond.2
      have hEv' : evalDimExprs fnEnv (fun _ => false) (env.set v (.buf b)) ({} : RuntimeState) dims 1 DimVal.unfolded = .ok (rawDims, {}) := by
        rw [evalDimExprs_env_congr_mentions fnEnv (fun _ => false) ({} : RuntimeState) 1 DimVal.unfolded (env₂ := env) fun u hu =>
          Env.set_ne env _ (fun h => by rw [h, hCond.2] at hu; cases hu)]
        exact hEv
      exact ⟨b, rawDims, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?], hBk, hEv', hDom⟩
    · simp only [beq_false_of_ne hvs, Bool.false_eq_true, ↓reduceIte] at hA
      exact localLocEnvOk_kill hOk sym (.buf b) v dimsV hA
  · exact localLocEnvOk_kill hOk sym (.buf b)

private theorem evalIntExpr_pure_inv {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st' : RuntimeState} {e : Expr} {v : Int}
    (hp : isPureExpr e = true) (h : evalIntExpr fnEnv td env st e = .ok (v, st')) :
    evalPureInt fnEnv env e = .ok v ∧ st' = st := by
  unfold evalIntExpr at h
  rw [evalExpr_eq_evalPureExpr hp] at h
  cases hE : evalPureExpr fnEnv env e with
  | error _ => rw [hE] at h; cases h
  | ok rv =>
    rw [hE] at h
    cases rv with
    | int n =>
      simp only [Except.map, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨by unfold evalPureInt; rw [hE]; rfl, rfl⟩
    | _ => simp [Except.map, bind, Except.bind] at h

private theorem evalDimExpr_pure_to_interval {fnEnv : PureExprEnv} {env : Env}
    {de : DimExpr} {dv : DimVal} {st' : RuntimeState}
    (hp : isPureDimExpr de = true)
    (h : evalDimExpr fnEnv (fun _ => false) env {} de 1 DimVal.unfolded = .ok (dv, st')) :
    evalPureInterval fnEnv env de.bounds = .ok (some dv.min, some dv.max) ∧ st' = {} := by
  simp only [isPureDimExpr, Bool.and_eq_true] at hp
  unfold evalDimExpr at h
  cases hB : evalIntervalExpr fnEnv (fun _ => false) env {} de.bounds with
  | error _ => rw [hB] at h; cases h
  | ok p1 =>
    rcases p1 with ⟨iv, s1⟩; rw [hB] at h; dsimp only [bind, Except.bind] at h
    have hPureIv : evalPureInterval fnEnv env de.bounds = .ok (some iv.min, some iv.max) ∧ s1 = {} := by
      unfold evalIntervalExpr at hB
      rcases de with ⟨⟨lo?, hi?⟩, str?, fl?⟩
      simp only [isPureIntervalExpr, Bool.and_eq_true] at hp
      cases lo? with
      | none => cases hB
      | some lo =>
        cases hi? with
        | none => cases hB
        | some hi =>
          simp only [isPureOptExpr] at hp
          simp only [bind, Except.bind] at hB
          cases h1 : evalIntExpr fnEnv (fun _ => false) env {} lo with
          | error _ => rw [h1] at hB; cases hB
          | ok q1 =>
            rcases q1 with ⟨vLo, t1⟩; rw [h1] at hB; dsimp only at hB
            obtain ⟨hLoOk, ht1⟩ := evalIntExpr_pure_inv hp.1.1.1 h1
            subst ht1
            cases h2 : evalIntExpr fnEnv (fun _ => false) env {} hi with
            | error _ => rw [h2] at hB; cases hB
            | ok q2 =>
              rcases q2 with ⟨vHi, t2⟩; rw [h2] at hB; dsimp only at hB
              obtain ⟨hHiOk, ht2⟩ := evalIntExpr_pure_inv hp.1.1.2 h2
              subst ht2
              simp only [Except.ok.injEq, Prod.mk.injEq] at hB; rcases hB with ⟨rfl, rfl⟩
              exact ⟨by simp [evalPureInterval, hLoOk, hHiOk, Except.map, bind, Except.bind], rfl⟩
    rcases hPureIv with ⟨hPI, rfl⟩
    have hOptPure : ∀ {oe : Option Expr} {defV v : Int} {t : RuntimeState},
        isPureOptExpr oe = true → evalOptIntExpr fnEnv (fun _ => false) env {} oe defV = .ok (v, t) → t = {} := by
      intro oe defV v t hpo ho
      cases oe with
      | none => simp [evalOptIntExpr] at ho; exact ho.2.symm
      | some e => exact (evalIntExpr_pure_inv hpo ho).2
    cases hS : evalOptIntExpr fnEnv (fun _ => false) env {} de.stride 1 with
    | error _ => rw [hS] at h; cases h
    | ok p2 =>
      rcases p2 with ⟨sv, s2⟩; rw [hS] at h; dsimp only [bind, Except.bind] at h
      have rflS2 := hOptPure hp.1.2 hS; subst rflS2
      cases hF : evalOptIntExpr fnEnv (fun _ => false) env {} de.foldFactor DimVal.unfolded with
      | error _ => rw [hF] at h; cases h
      | ok p3 =>
        rcases p3 with ⟨fv, s3⟩; rw [hF] at h; dsimp only [bind, Except.bind] at h
        have rflS3 := hOptPure hp.2 hF; subst rflS3
        simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        exact ⟨hPI, rfl⟩

/-- Pure `evalDimExprs` yields exact `evalPureBox` on `dims.map (·.bounds)` with matching bounds. -/
theorem evalDimExprs_to_evalPureBox {fnEnv : PureExprEnv} {env : Env}
    {dims : List DimExpr} {rawDims : List DimVal}
    (hp : dims.all isPureDimExpr = true)
    (hEv : evalDimExprs fnEnv (fun _ => false) env {} dims 1 DimVal.unfolded = .ok (rawDims, {})) :
    evalPureBox fnEnv env (dims.map (·.bounds)) = .ok (rawDims.map fun dv => (some dv.min, some dv.max)) := by
  unfold evalDimExprs at hEv
  suffices ∀ (ds : List DimExpr) (acc : List DimVal),
      ds.all isPureDimExpr = true →
      ds.foldlM (fun p d => do
        let (dv, s') ← evalDimExpr fnEnv (fun _ => false) env p.2 d 1 DimVal.unfolded
        .ok (p.1 ++ [dv], s')) (acc, {}) = .ok (rawDims, {}) →
      ∃ tail, rawDims = acc ++ tail ∧
        evalPureBox fnEnv env (ds.map (·.bounds)) = .ok (tail.map fun dv => (some dv.min, some dv.max)) by
    obtain ⟨tail, rfl, hB⟩ := this dims [] hp hEv; simpa using hB
  intro ds; induction ds with
  | nil =>
    intro acc _ hF
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hF
    exact ⟨[], by simp [hF.1], by simp [evalPureBox, pure, Except.pure]⟩
  | cons d rest ih =>
    intro acc hP hF
    simp only [List.all_cons, Bool.and_eq_true] at hP
    simp only [List.foldlM_cons, bind, Except.bind] at hF
    cases h1 : evalDimExpr fnEnv (fun _ => false) env {} d 1 DimVal.unfolded with
    | error _ => rw [h1] at hF; cases hF
    | ok p1 =>
      rcases p1 with ⟨dv, s1⟩; rw [h1] at hF
      obtain ⟨hIv, rfl⟩ := evalDimExpr_pure_to_interval hP.1 h1
      obtain ⟨tail, hRaw, hBox⟩ := ih (acc ++ [dv]) hP.2 hF
      refine ⟨dv :: tail, by simpa [List.append_assoc] using hRaw, ?_⟩
      simp only [List.map_cons, evalPureBox, List.mapM_cons, hIv, bind, Except.bind]
      simp only [evalPureBox] at hBox; rw [hBox]; rfl

/-- Reverse bridge for `.allocate_crop`: evaluating `dimsB.map (·.bounds)` via `evalOptIntervalList`
    under `checkDimCropCompat` yields exact `evalDimExprs` for `dimsB` covering the cropped buffer. -/
theorem evalOptIntervalList_to_evalDimExprs_crop {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {dimsA dimsB : List DimExpr}
    {eBnds : List (Option Int × Option Int)}
    (hpB : dimsB.all isPureDimExpr = true)
    (hLen : dimsA.length = dimsB.length)
    (hCC : ∀ i < dimsA.length, ∀ dA dB, dimsA[i]? = some dA → dimsB[i]? = some dB → checkDimCropCompat dA dB = true)
    (hEv : evalOptIntervalList fnEnv td env st (dimsB.map (·.bounds)) = .ok (eBnds, st')) :
    ∃ rawDimsB : List DimVal,
      evalDimExprs fnEnv (fun _ => false) env {} dimsB 1 DimVal.unfolded = .ok (rawDimsB, {}) ∧
      rawDimsB.length = eBnds.length ∧
      ∀ (i : Nat) (dv : DimVal) (lo? hi? : Option Int), rawDimsB[i]? = some dv → eBnds[i]? = some (lo?, hi?) →
        lo? = some dv.min ∧ hi? = some dv.max ∧ dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded := by
  have hEach : ∀ i (hi : i < dimsB.length),
      dimsB[i].stride = none ∧ dimsB[i].foldFactor = none ∧
      ∃ loB hiB, dimsB[i].bounds.min = some loB ∧ dimsB[i].bounds.max = some hiB := by
    intro i hi
    have hiA : i < dimsA.length := hLen ▸ hi
    have hK := hCC i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
    simp only [checkDimCropCompat, Bool.and_eq_true, Option.isNone_iff_eq_none] at hK
    rcases hK with ⟨⟨⟨⟨_, _⟩, hS⟩, hF⟩, hM⟩
    cases hMin : dimsA[i].bounds.min <;> cases hMax : dimsA[i].bounds.max <;>
    cases hMinB : dimsB[i].bounds.min <;> cases hMaxB : dimsB[i].bounds.max <;>
      simp [hMin, hMax, hMinB, hMaxB] at hM
    exact ⟨hS, hF, _, _, rfl, rfl⟩
  have hStep : ∀ (ds : List DimExpr) (accB : List (Option Int × Option Int)) (s0 : RuntimeState),
      ds.all isPureDimExpr = true →
      (∀ d ∈ ds, d.stride = none ∧ d.foldFactor = none ∧ ∃ lo hi, d.bounds.min = some lo ∧ d.bounds.max = some hi) →
      (ds.map (·.bounds)).foldlM (fun p iv => do
        let (oi, s1) ← evalOptIntervalExpr fnEnv td env p.2 iv
        .ok (p.1 ++ [oi], s1)) (accB, s0) = .ok (eBnds, st') →
      ∀ accD : List DimVal,
        ∃ (rawTail : List DimVal) (bTail : List (Option Int × Option Int)),
          eBnds = accB ++ bTail ∧
          ds.foldlM (fun p d => do
            let (dv, s1) ← evalDimExpr fnEnv (fun _ => false) env p.2 d 1 DimVal.unfolded
            .ok (p.1 ++ [dv], s1)) (accD, {}) = .ok (accD ++ rawTail, {}) ∧
          rawTail.length = bTail.length ∧
          ∀ (i : Nat) (dv : DimVal) (lo? hi? : Option Int), rawTail[i]? = some dv → bTail[i]? = some (lo?, hi?) →
            lo? = some dv.min ∧ hi? = some dv.max ∧ dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded := by
    intro ds; induction ds with
    | nil =>
      intro accB s0 _ _ hF accD
      simp only [List.map_nil, List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at hF
      exact ⟨[], [], by simp [hF.1], by simp [pure, Except.pure], rfl, fun _ _ _ _ h => by cases h⟩
    | cons d rest ih =>
      intro accB s0 hP hE hF accD
      simp only [List.all_cons, Bool.and_eq_true] at hP
      obtain ⟨hStr, hFld, lo, hi, hLo, hHi⟩ := hE d List.mem_cons_self
      simp only [List.map_cons, List.foldlM_cons, bind, Except.bind] at hF
      cases h1 : evalOptIntervalExpr fnEnv td env s0 d.bounds with
      | error _ => rw [h1] at hF; cases hF
      | ok p1 =>
        rcases p1 with ⟨oi, s1⟩; rw [h1] at hF
        have hP1 : isPureExpr lo = true ∧ isPureExpr hi = true := by
          simp only [isPureDimExpr, isPureIntervalExpr, hLo, hHi, isPureOptExpr, Bool.and_eq_true] at hP
          exact ⟨hP.1.1.1.1, hP.1.1.1.2⟩
        have hEvLoHi : ∃ vLo vHi, oi = (some vLo, some vHi) ∧
            evalPureInt fnEnv env lo = .ok vLo ∧ evalPureInt fnEnv env hi = .ok vHi := by
          unfold evalOptIntervalExpr at h1; rw [hLo, hHi] at h1; dsimp only at h1
          cases hA : evalIntExpr fnEnv td env s0 lo with
          | error _ => rw [hA] at h1; cases h1
          | ok q1 =>
            rcases q1 with ⟨vLo, t1⟩; rw [hA] at h1; dsimp only [bind, Except.bind] at h1
            obtain ⟨hLoOk, ht1⟩ := evalIntExpr_pure_inv hP1.1 hA
            rw [ht1] at h1
            cases hB : evalIntExpr fnEnv td env s0 hi with
            | error _ => rw [hB] at h1; cases h1
            | ok q2 =>
              rcases q2 with ⟨vHi, t2⟩; rw [hB] at h1; dsimp only at h1
              obtain ⟨hHiOk, _⟩ := evalIntExpr_pure_inv hP1.2 hB
              simp only [Except.ok.injEq, Prod.mk.injEq] at h1
              exact ⟨vLo, vHi, h1.1.symm, hLoOk, hHiOk⟩
        rcases hEvLoHi with ⟨vLo, vHi, rfl, hLoOk, hHiOk⟩
        let dv0 : DimVal := ⟨vLo, vHi, 1, DimVal.unfolded⟩
        have hDimEv : evalDimExpr fnEnv (fun _ => false) env {} d 1 DimVal.unfolded = .ok (dv0, {}) := by
          unfold evalDimExpr evalIntervalExpr; rw [hLo, hHi, hStr, hFld]
          simp only [evalIntExpr, evalExpr_eq_evalPureExpr hP1.1, evalExpr_eq_evalPureExpr hP1.2,
            evalPureInt_eq_ok_iff.mp hLoOk, evalPureInt_eq_ok_iff.mp hHiOk, Except.map, evalOptIntExpr, bind, Except.bind]; rfl
        obtain ⟨rawTail, bTail, hEB, hFoldD, hLenT, hSpecT⟩ :=
          ih (accB ++ [(some vLo, some vHi)]) s1 hP.2 (fun x hx => hE x (List.mem_cons_of_mem _ hx)) hF (accD ++ [dv0])
        refine ⟨dv0 :: rawTail, (some vLo, some vHi) :: bTail,
          by simpa [List.append_assoc] using hEB,
          by simp only [List.foldlM_cons, hDimEv, bind, Except.bind]; simpa [List.append_assoc, List.cons_append, bind, Except.bind] using hFoldD,
          by simp [hLenT], fun i dv lo? hi? hR hB => ?_⟩
        cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hR hB
          subst hR; exact ⟨hB.1.symm, hB.2.symm, rfl, rfl⟩
        | succ i' => exact hSpecT i' dv lo? hi? hR hB
  obtain ⟨rawDimsB, bTail, hEB, hFoldD, hLenT, hSpecT⟩ :=
    hStep dimsB [] st hpB (fun d hd => let ⟨i, hi, heq⟩ := List.getElem_of_mem hd; heq ▸ hEach i hi) hEv []
  simp only [List.nil_append] at hEB hFoldD; subst hEB
  exact ⟨rawDimsB, hFoldD, hLenT, hSpecT⟩

/-! ### Section 2: `LoweredCopySpec` for Peeling `lowerCopyStmt` -/

/-- Exact relation between an in-progress lowered copy statement (produced by `lowerCopyStmt`)
    and the original unlowered `.copyStmt` buffers and coordinate binding environment. -/
structure LoweredCopySpec
    (origEnv : Env) (origSrcBuf origDstBuf : BufferVal) (origPadBuf? : Option BufferVal)
    (srcX : List Expr) (origDstX : List Var)
    (src dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat)
    (env : Env) : Prop where
  src_max_lt : exprMaxVarIdList srcX < nxt
  src_lt : src.id < nxt
  dst_lt : dst.id < nxt
  dstX_lt : ∀ v ∈ dstX, v.id < nxt
  pad_lt : ∀ pv, pad? = some pv → pv.id < nxt
  src_lookup : env.lookupBuf src = some origSrcBuf
  dst_rel : ∃ dstBuf pref,
    env.lookupBuf dst = some dstBuf ∧
    pref.length + dstX.length = origDstX.length ∧
    (∀ c, (!dstBuf.isNull && dstBuf.containsCoord c) = (!origDstBuf.isNull && origDstBuf.containsCoord (pref ++ c))) ∧
    (∀ c, dstBuf.isNull = false → dstBuf.ContainsCoord c →
      dstBuf.backing = origDstBuf.backing ∧ dstBuf.toAllocCoord c = origDstBuf.toAllocCoord (pref ++ c)) ∧
    (∀ c v, exprMentionsVarList v srcX = true →
      bindOutputCoords env dstX c v = bindOutputCoords origEnv origDstX (pref ++ c) v) ∧
    (match pad?, origPadBuf? with
     | none, none => True
     | some pv, some origPadBuf =>
       ∃ padBuf, env.lookupBuf pv = some padBuf ∧
         (∀ c, (!padBuf.isNull && padBuf.containsCoord c) = (!origPadBuf.isNull && origPadBuf.containsCoord (pref ++ c))) ∧
         (∀ c, padBuf.isNull = false → padBuf.ContainsCoord c →
           padBuf.backing = origPadBuf.backing ∧ padBuf.toAllocCoord c = origPadBuf.toAllocCoord (pref ++ c))
     | _, _ => False)

private theorem foldl_max_varId_bounds (ws : List Var) (init : Nat) :
    init ≤ ws.foldl (fun acc v => max acc v.id) init ∧
    ∀ v ∈ ws, v.id ≤ ws.foldl (fun acc v => max acc v.id) init := by
  induction ws generalizing init with
  | nil => exact ⟨le_rfl, fun _ h => by cases h⟩
  | cons w rest ih =>
    simp only [List.foldl_cons]
    obtain ⟨h1, h2⟩ := ih (max init w.id)
    exact ⟨le_trans (le_max_left _ _) h1, fun v hv =>
      (List.mem_cons.mp hv).elim (fun e => e.symm ▸ le_trans (le_max_right _ _) h1) (h2 v)⟩

theorem loweredCopySpec_init {copyOp : Option CopyOpId} {src dst : Var}
    {srcX : List Expr} {dstX : List Var} {pad? : Option Var} {nxt : Nat}
    {env : Env} {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
    (hLt : stmtMaxVarId (.copyStmt copyOp src srcX dst dstX pad?) < nxt)
    (hSrc : env.lookupBuf src = some srcBuf)
    (hDst : env.lookupBuf dst = some dstBuf)
    (hPad : match pad?, padBuf? with
      | none, none => True | some pv, some pb => env.lookupBuf pv = some pb | _, _ => False) :
    LoweredCopySpec env srcBuf dstBuf padBuf? srcX dstX src dst dstX pad? nxt env := by
  simp only [stmtMaxVarId] at hLt
  have hF := foldl_max_varId_bounds dstX (max src.id dst.id)
  have hM3 : dstX.foldl (fun acc v => max acc v.id) (max src.id dst.id) < nxt := by
    cases pad? <;> simp at hLt <;> omega
  refine
    { src_max_lt := by omega
      src_lt := by have := hF.1; omega
      dst_lt := by have := hF.1; omega
      dstX_lt := fun v hv => by have := hF.2 v hv; omega
      pad_lt := fun pv hpv => by rw [hpv] at hLt; simp at hLt; omega
      src_lookup := hSrc
      dst_rel := ⟨dstBuf, [], hDst, by simp, fun _ => rfl, fun _ _ _ => ⟨rfl, rfl⟩,
        fun _ _ _ => rfl, ?_⟩ }
  cases pad? <;> cases padBuf?
  · trivial
  · exact False.elim hPad
  · exact False.elim hPad
  · exact ⟨_, hPad, fun _ => rfl, fun _ _ _ => ⟨rfl, rfl⟩⟩

private theorem sliceDim0_backing_of_notNull {b : BufferVal} {x : Int}
    (hNN : (b.sliceDim 0 x).isNull = false) : (b.sliceDim 0 x).backing = b.backing := by
  by_cases hPos : 0 < b.dims.length
  · simp only [BufferVal.sliceDim, hPos, ↓reduceDIte, BufferVal.isNull, BufBacking.isNone] at hNN ⊢
    by_cases hC : b.dims[0].contains x = true
    · simp [hC]
    · simp [hC] at hNN
  · simp [BufferVal.sliceDim, hPos]

private theorem var_not_mentioned_in_srcX {srcX : List Expr} {nxt : Nat} {v : Var}
    (hLt : exprMaxVarIdList srcX < nxt) (hGe : nxt ≤ v.id) :
    exprMentionsVarList v srcX = false := by
  by_contra hT; simp only [Bool.not_eq_false] at hT
  have hLe := exprMentionsVarList_le_maxVarId v srcX hT; omega

theorem loweredCopySpec_peel_none
    {origEnv : Env} {origSrcBuf origDstBuf : BufferVal}
    {srcX : List Expr} {origDstX : List Var}
    {src dst d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {x : Int}
    (hSpec : LoweredCopySpec origEnv origSrcBuf origDstBuf none srcX origDstX src dst (d0 :: restX) none nxt env)
    (hCM : EnvCoordMapInRange env) :
    let srcTmp : Var := ⟨nxt⟩
    let dstTmp : Var := ⟨nxt + 1⟩
    let env₁ := env.set srcTmp (.buf origSrcBuf)
    let env₂ := env₁.set d0 (.int x)
    ∀ dstBuf, env.lookupBuf dst = some dstBuf →
      let env₃ := env₂.set dstTmp (.buf (dstBuf.sliceDim 0 x))
      LoweredCopySpec origEnv origSrcBuf origDstBuf none srcX origDstX
        srcTmp dstTmp restX none (nxt + 2) env₃ := by
  intro srcTmp dstTmp env₁ env₂ dstBuf hDstLk env₃
  obtain ⟨dstBuf', pref, hDstLk', hLen, hCont, hCoord, hBind, _⟩ := hSpec.dst_rel
  rw [hDstLk, Option.some.injEq] at hDstLk'; subst dstBuf'
  have hRange := envCoordMapInRange_lookupBuf hCM hDstLk
  have hD0Lt : d0.id < nxt := hSpec.dstX_lt d0 List.mem_cons_self
  have hNeTmpD0 : srcTmp ≠ d0 := fun h => by have := congrArg Var.id h; dsimp only [srcTmp] at this; omega
  have hNeDstTmp : dstTmp ≠ srcTmp := fun h => by have := congrArg Var.id h; dsimp only [srcTmp, dstTmp] at this; omega
  refine
    { src_max_lt := by have := hSpec.src_max_lt; omega
      src_lt := by dsimp only [srcTmp]; omega
      dst_lt := by dsimp only [dstTmp]; omega
      dstX_lt := fun v hv => by have := hSpec.dstX_lt v (List.mem_cons_of_mem _ hv); omega
      pad_lt := fun _ h => by cases h
      src_lookup := by
        simp only [env₃, env₂, env₁, Env.lookupBuf, Env.set_ne _ _ hNeDstTmp.symm,
          Env.set_ne _ _ hNeTmpD0, Env.set_same, Option.bind_some, RuntimeVal.asBuf?]
      dst_rel := ⟨dstBuf.sliceDim 0 x, pref ++ [x], by simp [env₃, Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
        by simp at hLen ⊢; omega,
        fun c => by rw [sliceDim0_containsCoord_and_backing, hCont, List.append_assoc]; rfl,
        fun c hNN hC => by
          have hC1 : (!(dstBuf.sliceDim 0 x).isNull && (dstBuf.sliceDim 0 x).containsCoord c) = true := by
            rw [hNN, (containsCoord_iff _ _).mpr hC]; rfl
          rw [sliceDim0_containsCoord_and_backing, Bool.and_eq_true, Bool.not_eq_true'] at hC1
          have hOrig := hCoord (x :: c) hC1.1 ((containsCoord_iff _ _).mp hC1.2)
          exact ⟨(sliceDim0_backing_of_notNull hNN).trans hOrig.1, by rw [sliceDim0_toAllocCoord hRange, hOrig.2, List.append_assoc]; rfl⟩,
        fun c v hv => by
          have h1 : env₃ v = (env.set d0 (.int x)) v := by
            have hNe1 : v ≠ dstTmp := fun h => by rw [h, var_not_mentioned_in_srcX hSpec.src_max_lt (show nxt ≤ dstTmp.id by dsimp [dstTmp]; omega)] at hv; cases hv
            have hNe2 : v ≠ srcTmp := fun h => by rw [h, var_not_mentioned_in_srcX hSpec.src_max_lt (show nxt ≤ srcTmp.id by dsimp [srcTmp]; omega)] at hv; cases hv
            simp only [env₃, env₂, env₁, Env.set_ne _ _ hNe1]
            by_cases hvd : v = d0
            · subst hvd; simp [Env.set_same]
            · simp [Env.set_ne _ _ hvd, Env.set_ne _ _ hNe2]
          rw [bindOutputCoords_env_congr h1, ← bindOutputCoords_cons_cons, hBind (x :: c) v hv, List.append_assoc]; rfl,
        trivial⟩ }

theorem loweredCopySpec_peel_some
    {origEnv : Env} {origSrcBuf origDstBuf origPadBuf : BufferVal}
    {srcX : List Expr} {origDstX : List Var}
    {src dst pv d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {x : Int}
    (hSpec : LoweredCopySpec origEnv origSrcBuf origDstBuf (some origPadBuf) srcX origDstX src dst (d0 :: restX) (some pv) nxt env)
    (hCM : EnvCoordMapInRange env) :
    let srcTmp : Var := ⟨nxt⟩
    let dstTmp : Var := ⟨nxt + 1⟩
    let padTmp : Var := ⟨nxt + 2⟩
    let padSliceTmp : Var := ⟨nxt + 3⟩
    let env₁ := env.set srcTmp (.buf origSrcBuf)
    ∀ dstBuf padBuf, env.lookupBuf dst = some dstBuf → env.lookupBuf pv = some padBuf →
      let env₂ := env₁.set padTmp (.buf padBuf)
      let env₃ := env₂.set d0 (.int x)
      let env₄ := env₃.set dstTmp (.buf (dstBuf.sliceDim 0 x))
      let env₅ := env₄.set padSliceTmp (.buf (padBuf.sliceDim 0 x))
      LoweredCopySpec origEnv origSrcBuf origDstBuf (some origPadBuf) srcX origDstX
        srcTmp dstTmp restX (some padSliceTmp) (nxt + 4) env₅ := by
  intro srcTmp dstTmp padTmp padSliceTmp env₁ dstBuf padBuf hDstLk hPadLk env₂ env₃ env₄ env₅
  obtain ⟨dstBuf', pref, hDstLk', hLen, hCont, hCoord, hBind, padBuf', hPadLk', hPCont, hPCoord⟩ := hSpec.dst_rel
  rw [hDstLk, Option.some.injEq] at hDstLk'; subst dstBuf'
  rw [hPadLk, Option.some.injEq] at hPadLk'; subst padBuf'
  have hRangeD := envCoordMapInRange_lookupBuf hCM hDstLk
  have hRangeP := envCoordMapInRange_lookupBuf hCM hPadLk
  have hD0Lt : d0.id < nxt := hSpec.dstX_lt d0 List.mem_cons_self
  have hNeSD : srcTmp ≠ dstTmp := fun h => by have := congrArg Var.id h; dsimp [srcTmp, dstTmp] at this; omega
  have hNeSP : srcTmp ≠ padTmp := fun h => by have := congrArg Var.id h; dsimp [srcTmp, padTmp] at this; omega
  have hNeSPS : srcTmp ≠ padSliceTmp := fun h => by have := congrArg Var.id h; dsimp [srcTmp, padSliceTmp] at this; omega
  have hNeSD0 : srcTmp ≠ d0 := fun h => by have := congrArg Var.id h; dsimp [srcTmp] at this; omega
  have hNeDPS : dstTmp ≠ padSliceTmp := fun h => by have := congrArg Var.id h; dsimp [dstTmp, padSliceTmp] at this; omega
  refine
    { src_max_lt := by have := hSpec.src_max_lt; omega
      src_lt := by dsimp [srcTmp]; omega
      dst_lt := by dsimp [dstTmp]; omega
      dstX_lt := fun v hv => by have := hSpec.dstX_lt v (List.mem_cons_of_mem _ hv); omega
      pad_lt := fun p hp => by cases hp; dsimp [padSliceTmp]; omega
      src_lookup := by
        simp only [env₅, env₄, env₃, env₂, env₁, Env.lookupBuf,
          Env.set_ne _ _ hNeSPS, Env.set_ne _ _ hNeSD, Env.set_ne _ _ hNeSD0, Env.set_ne _ _ hNeSP,
          Env.set_same, Option.bind_some, RuntimeVal.asBuf?]
      dst_rel := ⟨dstBuf.sliceDim 0 x, pref ++ [x],
        by simp only [env₅, env₄, Env.lookupBuf, Env.set_ne _ _ hNeDPS, Env.set_same, Option.bind_some, RuntimeVal.asBuf?],
        by simp at hLen ⊢; omega,
        fun c => by rw [sliceDim0_containsCoord_and_backing, hCont, List.append_assoc]; rfl,
        fun c hNN hC => by
          have hC1 : (!(dstBuf.sliceDim 0 x).isNull && (dstBuf.sliceDim 0 x).containsCoord c) = true := by
            rw [hNN, (containsCoord_iff _ _).mpr hC]; rfl
          rw [sliceDim0_containsCoord_and_backing, Bool.and_eq_true, Bool.not_eq_true'] at hC1
          have hOrig := hCoord (x :: c) hC1.1 ((containsCoord_iff _ _).mp hC1.2)
          exact ⟨(sliceDim0_backing_of_notNull hNN).trans hOrig.1, by rw [sliceDim0_toAllocCoord hRangeD, hOrig.2, List.append_assoc]; rfl⟩,
        fun c v hv => by
          have h1 : env₅ v = (env.set d0 (.int x)) v := by
            have hGt : ∀ w : Var, nxt ≤ w.id → v ≠ w := fun w hw hEq => by
              rw [hEq, var_not_mentioned_in_srcX hSpec.src_max_lt hw] at hv; cases hv
            simp only [env₅, env₄, env₃, env₂, env₁,
              Env.set_ne _ _ (hGt padSliceTmp (by dsimp [padSliceTmp]; omega)),
              Env.set_ne _ _ (hGt dstTmp (by dsimp [dstTmp]; omega))]
            by_cases hvd : v = d0
            · subst hvd; simp [Env.set_same]
            · simp [Env.set_ne _ _ hvd, Env.set_ne _ _ (hGt padTmp (by dsimp [padTmp]; omega)),
                Env.set_ne _ _ (hGt srcTmp (by dsimp [srcTmp]; omega))]
          rw [bindOutputCoords_env_congr h1, ← bindOutputCoords_cons_cons, hBind (x :: c) v hv, List.append_assoc]; rfl,
        ⟨padBuf.sliceDim 0 x, by simp [env₅, Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?],
          fun c => by rw [sliceDim0_containsCoord_and_backing, hPCont, List.append_assoc]; rfl,
          fun c hNN hC => by
            have hC1 : (!(padBuf.sliceDim 0 x).isNull && (padBuf.sliceDim 0 x).containsCoord c) = true := by
              rw [hNN, (containsCoord_iff _ _).mpr hC]; rfl
            rw [sliceDim0_containsCoord_and_backing, Bool.and_eq_true, Bool.not_eq_true'] at hC1
            have hOrig := hPCoord (x :: c) hC1.1 ((containsCoord_iff _ _).mp hC1.2)
            exact ⟨(sliceDim0_backing_of_notNull hNN).trans hOrig.1, by rw [sliceDim0_toAllocCoord hRangeP, hOrig.2, List.append_assoc]; rfl⟩⟩⟩ }

end Slinky.Builder
