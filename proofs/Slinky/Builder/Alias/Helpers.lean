/-
Downstream alias forest helpers consumed by Emit and Soundness.
-/

module

public import Slinky.Builder.Alias.ForestProofs

@[expose] public section

namespace Slinky.Builder

/-! ### Section 9: Downstream Helpers for `Emit` and `Soundness` -/

theorem sortNodesByAliasDepth_perm (af : AliasForest) (nodes : List BufferNode) :
    (sortNodesByAliasDepth af nodes).Perm nodes :=
  List.mergeSort_perm nodes _

/-- In `sortNodesByAliasDepth af nodes`, an alias parent ALWAYS appears strictly before
    its same-scope alias child (so parent declarations wrap child view declarations). -/
theorem sortNodesByAliasDepth_parent_before_child {af : AliasForest}
    (hAcy : ∀ c p tr, (c, p, tr) ∈ af.parentOf → af.aliasDepth p < af.aliasDepth c)
    {nodes : List BufferNode} {l₁ l₂ : List BufferNode} {child parent : BufferNode} {tr : AliasTransform}
    (hSplit : sortNodesByAliasDepth af nodes = l₁ ++ child :: l₂)
    (hParMem : parent ∈ l₂)
    (hEdge : (child.sym, parent.sym, tr) ∈ af.parentOf) : False := by
  have hPw : List.Pairwise (fun a b => decide (af.aliasDepth a.sym ≤ af.aliasDepth b.sym) = true)
      (sortNodesByAliasDepth af nodes) :=
    List.pairwise_mergeSort (fun _ _ _ h1 h2 => by simp_bool at h1 h2 ⊢; omega)
      (fun _ _ => by simp_bool; omega) nodes
  rw [hSplit, List.pairwise_append, List.pairwise_cons] at hPw
  have hLe := hPw.2.1.1 parent hParMem; simp_bool at hLe
  have := hAcy child.sym parent.sym tr hEdge; omega

/-- Injectivity of `evalEdgeMap` on child coordinates of length `childRank`. -/
theorem evalEdgeMap_injective {tr : AliasTransform} {childRank parentRank : Nat}
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hEk : match tr.emitKind with
      | .cropOnly _ => childRank = parentRank
      | .sliceView slices =>
        slices.length = sliceVals.length ∧
        slices.length ≤ parentRank ∧
        (∀ d : Nat, (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome) ∧
        childRank + slices.countP Option.isSome = parentRank
      | .transposeView perm _ => childRank = parentRank ∧ isBijectivePerm childRank perm = true
      | .shiftedMakeBuffer _ _ => childRank = parentRank)
    {c₁ c₂ : Coord} (hLen1 : c₁.length = childRank) (hLen2 : c₂.length = childRank)
    (hEq : evalEdgeMap tr parentRank offVals sliceVals c₁ =
           evalEdgeMap tr parentRank offVals sliceVals c₂) :
    c₁ = c₂ := by
  apply List.ext_getElem (by omega); intro d hd1 hd2
  unfold evalEdgeMap at hEq
  cases hEt : tr.emitKind with
  | cropOnly _ | shiftedMakeBuffer _ _ =>
    simp only [hEt] at hEk hEq; have hD := congrArg (·[d]?) hEq
    simp only [List.getElem?_map, List.getElem?_range (by omega : d < parentRank), Option.map_some,
      Option.some.injEq, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd1,
      List.getElem?_eq_getElem hd2, Option.getD_some] at hD; omega
  | sliceView slices =>
    simp only [hEt] at hEk hEq; have hDrop := congrArg (dropSlicedCoords slices) hEq
    rw [dropSlicedCoords_evalEdgeMap_sliceView hEk.1 hEk.2.2.1 hEk.2.2.2 hEk.2.1 c₁,
        dropSlicedCoords_evalEdgeMap_sliceView hEk.1 hEk.2.2.1 hEk.2.2.2 hEk.2.1 c₂] at hDrop
    have hD := congrArg (·[d]?) hDrop
    simp only [List.getElem?_map, List.getElem?_range (by omega : d < childRank), Option.map_some,
      Option.some.injEq, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd1,
      List.getElem?_eq_getElem hd2, Option.getD_some] at hD; exact hD
  | transposeView perm _ =>
    simp only [hEt] at hEk hEq; obtain ⟨pd, hpdLt, hPermAt⟩ := (isBijectivePerm_spec hEk.2).2.1 d (by omega)
    have hD := congrArg (·[pd]?) hEq
    simp only [List.getElem?_map, List.getElem?_range (by omega : pd < parentRank), Option.map_some,
      isBijectivePerm_find? hEk.2 hPermAt, Option.some.injEq, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hd1, List.getElem?_eq_getElem hd2, Option.getD_some] at hD; exact hD

section
variable {fnEnv : PureExprEnv} {ρ : Env}

private theorem coordInOptBox_cons {oi : Option Int × Option Int} {eR : List (Option Int × Option Int)}
    {x : Int} {xs : Coord} (h0 : OptIntervalContains oi x) (hR : MathBuf.CoordInOptBox eR xs) :
    MathBuf.CoordInOptBox (oi :: eR) (x :: xs)
  | 0, _, _, hd => by cases hd; exact h0
  | d' + 1, lo?, hi?, hd => hR d' lo? hi? hd

private theorem evalPureInterval_point_eq {e : Expr} {v : Int} {oi : Option Int × Option Int}
    (hEv : evalPureInterval fnEnv ρ (IntervalExpr.point e) = .ok oi)
    (hv : evalPureInt fnEnv ρ e = .ok v) : oi = (some v, some v) := by
  simp [evalPureInterval, IntervalExpr.point, hv, Except.map, bind, Except.bind] at hEv; exact hEv.symm

private theorem mapChildBoxToParent_eval_sliceView {childBox : BoxExpr} {c : Coord}
    (hGetChild : ∀ ci < childBox.length, ∀ oi,
      evalPureInterval fnEnv ρ (childBox.getD ci IntervalExpr.all) = .ok oi →
      OptIntervalContains oi (c.getD ci 0)) :
    ∀ (n ci : Nat) (slE : List (Option Expr)) (slV : List (Option Int)) (eG : List (Option Int × Option Int)),
      slE.length ≤ n → ci + n ≤ childBox.length + slE.countP Option.isSome →
      slE.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some) = .ok slV →
      evalPureBox fnEnv ρ (mapChildBoxToParent.go childBox n slE ci) = .ok eG →
      MathBuf.CoordInOptBox eG (evalEdgeMap.ins c n slV ci)
  | 0, _, _, _, _, _, _, _, hEv => by
    simp only [mapChildBoxToParent.go, evalPureBox, List.mapM_nil] at hEv; peel_monad at hEv; subst hEv
    intro _ _ _ h; simp at h
  | n' + 1, ci, [], _, _, _, hSum, hSlM, hEv => by
    simp only [List.mapM_nil] at hSlM; peel_monad at hSlM; subst hSlM
    simp only [mapChildBoxToParent.go, evalPureBox, List.mapM_cons] at hEv; peel_monad at hEv
    rcases hEv with ⟨oi0, h0, eR, hR, rfl⟩
    exact coordInOptBox_cons (hGetChild ci (by simp only [List.countP_nil] at hSum; omega) oi0 h0)
      (mapChildBoxToParent_eval_sliceView hGetChild n' (ci + 1) [] [] eR (Nat.zero_le _)
        (by simp only [List.countP_nil] at hSum ⊢; omega) rfl hR)
  | n' + 1, ci, none :: eRest, _, _, hLe, hSum, hSlM, hEv => by
    simp only [List.mapM_cons] at hSlM; peel_monad at hSlM; rcases hSlM with ⟨_, rfl, vRest, hSlR, rfl⟩
    simp only [mapChildBoxToParent.go, evalPureBox, List.mapM_cons] at hEv; peel_monad at hEv
    rcases hEv with ⟨oi0, h0, eR, hR, rfl⟩
    have := List.countP_le_length (l := eRest) (p := Option.isSome)
    simp only [List.length_cons] at hLe; simp only [List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hSum
    exact coordInOptBox_cons (hGetChild ci (by omega) oi0 h0)
      (mapChildBoxToParent_eval_sliceView hGetChild n' (ci + 1) eRest vRest eR (by omega) (by omega) hSlR hR)
  | n' + 1, ci, some se :: eRest, _, _, hLe, hSum, hSlM, hEv => by
    simp only [List.mapM_cons] at hSlM; peel_monad at hSlM; rcases hSlM with ⟨_, ⟨v, hv, rfl⟩, vRest, hSlR, rfl⟩
    simp only [mapChildBoxToParent.go, evalPureBox, List.mapM_cons] at hEv; peel_monad at hEv
    rcases hEv with ⟨oi0, h0, eR, hR, rfl⟩
    simp only [List.length_cons] at hLe; simp only [List.countP_cons, Option.isSome_some, ↓reduceIte] at hSum
    rw [evalPureInterval_point_eq h0 (evalPureInt_eq_ok_iff.mpr hv)]
    exact coordInOptBox_cons (by simp [OptIntervalContains])
      (mapChildBoxToParent_eval_sliceView hGetChild n' ci eRest vRest eR (by omega) (by omega) hSlR hR)

end

/-- Semantic soundness of `mapChildBoxToParent`: if `c` lies in `evalPureBox childBox`, then
    `evalEdgeMap tr parentRank offVals sliceVals c` lies in `evalPureBox (mapChildBoxToParent tr childBox parentRank)`. -/
theorem mapChildBoxToParent_eval {fnEnv : PureExprEnv} {ρ : Env}
    {tr : AliasTransform} {childBox : BoxExpr} {parentRank : Nat}
    {eChild eMapped : List (Option Int × Option Int)}
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hEvChild : evalPureBox fnEnv ρ childBox = .ok eChild)
    (hEvMap : evalPureBox fnEnv ρ (mapChildBoxToParent tr childBox parentRank) = .ok eMapped)
    (hOffM : tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals)
    (hSlM : tr.outputSlice.mapM (fun s? => match s? with
      | none => (Except.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt fnEnv ρ e).map some) = .ok sliceVals)
    (hEk : match tr.emitKind with
      | .cropOnly _ => parentRank ≤ childBox.length
      | .sliceView sl => sl = tr.outputSlice ∧ sl.length ≤ parentRank ∧
        parentRank ≤ childBox.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < parentRank, ∀ cd,
        (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childBox.length
      | .shiftedMakeBuffer offs _ => offs = tr.offsets ∧ parentRank ≤ childBox.length ∧
        parentRank ≤ tr.offsets.length ∧
        ∀ off ∈ tr.offsets, isPureExpr off = true)
    {c : Coord} (hc : MathBuf.CoordInOptBox eChild c) :
    MathBuf.CoordInOptBox eMapped (evalEdgeMap tr parentRank offVals sliceVals c) := by
  obtain ⟨hCLen, hCMap⟩ := evalPureBox_eq_ok_iff.mp hEvChild
  obtain ⟨hMLen, hMMap⟩ := evalPureBox_eq_ok_iff.mp hEvMap
  have hGetChild : ∀ ci < childBox.length, ∀ oi,
      evalPureInterval fnEnv ρ (childBox.getD ci IntervalExpr.all) = .ok oi →
      OptIntervalContains oi (c.getD ci 0) := by
    intro ci hci oi hoi
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hci, Option.getD_some] at hoi
    have hEq := hCMap ci childBox[ci] eChild[ci] (List.getElem?_eq_getElem hci) (List.getElem?_eq_getElem (by omega))
    rw [hoi, Except.ok.injEq] at hEq; subst hEq
    exact hc ci eChild[ci].1 eChild[ci].2 (List.getElem?_eq_getElem (by omega))
  have hLenM : eMapped.length = parentRank :=
    hMLen.trans (mapChildBoxToParent_length tr childBox parentRank (by cases h : tr.emitKind <;> simp only [h] at hEk ⊢; exact hEk))
  cases hEt : tr.emitKind with
  | cropOnly _ =>
    simp only [hEt] at hEk; intro pd lo? hi? hpd
    have hpdLt : pd < parentRank := by have := (List.getElem?_eq_some_iff.mp hpd).1; omega
    have hEv := hMMap pd childBox[pd] (lo?, hi?)
      (by unfold mapChildBoxToParent; rw [hEt, List.getElem?_take_of_lt hpdLt, List.getElem?_eq_getElem (by omega)]) hpd
    simp only [evalEdgeMap, hEt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hpdLt, Option.map_some, Option.getD_some]
    exact hGetChild pd (by omega) (lo?, hi?) (by simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : pd < childBox.length)] using hEv)
  | sliceView slices =>
    simp only [hEt] at hEk; rcases hEk with ⟨rfl, hSlLe, hRankLe⟩
    unfold mapChildBoxToParent at hEvMap; unfold evalEdgeMap; simp only [hEt] at hEvMap ⊢
    exact mapChildBoxToParent_eval_sliceView hGetChild parentRank 0 tr.outputSlice sliceVals eMapped hSlLe (by omega) hSlM hEvMap
  | transposeView perm _ =>
    simp only [hEt] at hEk; intro pd lo? hi? hpd
    have hpdLt : pd < parentRank := by have := (List.getElem?_eq_some_iff.mp hpd).1; omega
    have hEv := hMMap pd _ (lo?, hi?) (by unfold mapChildBoxToParent; rw [hEt, List.getElem?_map, List.getElem?_range hpdLt]; rfl) hpd
    simp only [evalEdgeMap, hEt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hpdLt, Option.map_some, Option.getD_some]
    cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
    | none => simp only [hF] at hEv ⊢; rcases Prod.mk.inj (evalPureInterval_point_eq hEv (evalPureInt_const fnEnv ρ 0)) with ⟨rfl, rfl⟩; simp
    | some pr =>
      rcases pr with ⟨p?, cd⟩; have hBeq := List.find?_some hF; simp_bool at hBeq; subst p?
      simp only [hF] at hEv ⊢; exact hGetChild cd (hEk pd hpdLt cd hF) (lo?, hi?) hEv
  | shiftedMakeBuffer offs _ =>
    simp only [hEt] at hEk; rcases hEk with ⟨rfl, hRankLe, hOffLe, hOffPure⟩
    obtain ⟨hOffLen, hOffAll⟩ := list_mapM_except_ok_iff.mp hOffM
    intro pd lo? hi? hpd
    have hpdLt : pd < parentRank := by have := (List.getElem?_eq_some_iff.mp hpd).1; omega
    have hEv := hMMap pd _ (lo?, hi?) (by unfold mapChildBoxToParent; rw [hEt, List.getElem?_map, List.getElem?_range hpdLt]; rfl) hpd
    have hEvC := hCMap pd childBox[pd] eChild[pd] (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem (by omega))
    have hEvOff := hOffAll pd tr.offsets[pd] offVals[pd] (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem (by omega))
    have hShift := shiftIntervalExpr_eval (fnEnv := fnEnv) (ρ := ρ) hEvC hEvOff (hOffPure _ (List.getElem_mem (by omega)))
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : pd < childBox.length),
      List.getElem?_eq_getElem (by omega : pd < tr.offsets.length), Option.getD_some, hShift, Except.ok.injEq] at hEv
    have hcC : OptIntervalContains eChild[pd] (c.getD pd 0) := hc pd eChild[pd].1 eChild[pd].2 (List.getElem?_eq_getElem (by omega))
    simp only [evalEdgeMap, hEt, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hpdLt,
      List.getElem?_eq_getElem (by omega : pd < offVals.length), Option.map_some, Option.getD_some]
    rcases hEq : eChild[pd] with ⟨_ | lc, _ | uc⟩ <;> rw [hEq] at hEv hcC <;>
      rcases Prod.mk.inj hEv with ⟨rfl, rfl⟩ <;>
      simp only [OptIntervalContains, Option.map_none, Option.map_some, Option.some.injEq,
        reduceCtorEq, false_implies, forall_const, forall_eq', and_true, true_and, List.getD_eq_getElem?_getD] at hcC ⊢ <;> omega

/-- For a `.sliceView slices` transform, `evalEdgeMap` equals `sliceVals[d]` at every sliced dimension `d`. -/
theorem evalEdgeMap_sliceView_matches_slice {tr : AliasTransform} {slices : List (Option Expr)}
    {parentRank : Nat} {offVals : List Int} {sliceVals : List (Option Int)}
    (hEt : tr.emitKind = .sliceView slices) (c : Coord) :
    ∀ (d : Nat) (v : Int), d < parentRank → sliceVals[d]? = some (some v) →
      (evalEdgeMap tr parentRank offVals sliceVals c).getD d 0 = v := by
  unfold evalEdgeMap; rw [hEt]
  let rec go : ∀ n ci (sv : List (Option Int)) d v, d < n → sv[d]? = some (some v) →
      (evalEdgeMap.ins c n sv ci).getD d 0 = v
    | 0, _, _, _, _, hd, _ => by omega
    | _ + 1, _, [], _, _, _, hsv => by simp at hsv
    | _ + 1, _, _ :: _, 0, _, _, hsv => by simp at hsv; subst hsv; simp [evalEdgeMap.ins]
    | _ + 1, ci, none :: rest, d' + 1, v, hd, hsv => by simpa [evalEdgeMap.ins] using go _ (ci + 1) rest d' v (by omega) hsv
    | _ + 1, ci, some _ :: rest, d' + 1, v, hd, hsv => by simpa [evalEdgeMap.ins] using go _ ci rest d' v (by omega) hsv
  exact go parentRank 0 sliceVals

/-- Soundness of `copyEdgesDisjoint`: if `copyEdgesDisjoint sinpI sinpJ dstRank = true`, then
    no coordinate `c` satisfies both `sinpI`'s (`outputSlice`, `outputCrop`) and `sinpJ`'s
    (`outputSlice`, `outputCrop`). -/
theorem copyEdgesDisjoint_sound {fnEnv : PureExprEnv} {ρ : Env}
    {sinpI sinpJ : SanitizedFuncInput} {dstRank : Nat}
    (hSafeI : BoxSafe (fun _ => True) sinpI.outputCrop)
    (hSafeJ : BoxSafe (fun _ => True) sinpJ.outputCrop)
    (hSlSafeI : ∀ s? ∈ sinpI.outputSlice, ∀ e, s? = some e → ExprSafe (fun _ => True) e)
    (hSlSafeJ : ∀ s? ∈ sinpJ.outputSlice, ∀ e, s? = some e → ExprSafe (fun _ => True) e)
    (hDisj : copyEdgesDisjoint sinpI sinpJ dstRank = true)
    {c : Coord}
    (hSlI : ∀ (d : Nat) (e : Expr), sinpI.outputSlice[d]? = some (some e) → evalPureInt fnEnv ρ e = .ok (c.getD d 0))
    (hSlJ : ∀ (d : Nat) (e : Expr), sinpJ.outputSlice[d]? = some (some e) → evalPureInt fnEnv ρ e = .ok (c.getD d 0))
    {eOCI eOCJ : List (Option Int × Option Int)}
    (hEvI : evalPureBox fnEnv ρ sinpI.outputCrop = .ok eOCI)
    (hEvJ : evalPureBox fnEnv ρ sinpJ.outputCrop = .ok eOCJ)
    (hInI : MathBuf.CoordInOptBox eOCI c)
    (hInJ : MathBuf.CoordInOptBox eOCJ c) : False := by
  unfold copyEdgesDisjoint at hDisj
  obtain ⟨d, _, hdOk⟩ := List.any_eq_true.mp hDisj; simp_bool at hdOk
  rcases hdOk with hSlDisj | hCrDisj
  · split at hSlDisj <;> [rename_i e1 e2 h1 h2; simp at hSlDisj]
    exact proveNe_sound (hSlSafeI _ (List.mem_of_getElem? h1) e1 rfl).1
      (hSlSafeJ _ (List.mem_of_getElem? h2) e2 rfl).1 hSlDisj (hSlI d e1 h1) (hSlJ d e2 h2) rfl
  · split at hCrDisj <;> [rename_i iv1 iv2 h1 h2; simp at hCrDisj]
    obtain ⟨oi1, hoi1, hEv1⟩ := (evalPureBox_getElem?_ok hEvI).2 d iv1 h1
    obtain ⟨oi2, hoi2, hEv2⟩ := (evalPureBox_getElem?_ok hEvJ).2 d iv2 h2
    exact proveIntervalDisjoint_sound (hSafeI iv1 (List.mem_of_getElem? h1))
      (hSafeJ iv2 (List.mem_of_getElem? h2)) hCrDisj hEv1 hEv2 (c.getD d 0)
      ⟨hInI d oi1.1 oi1.2 hoi1, hInJ d oi2.1 oi2.2 hoi2⟩

end Slinky.Builder
