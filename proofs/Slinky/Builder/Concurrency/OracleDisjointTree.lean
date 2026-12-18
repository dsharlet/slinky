/-
Alias-tree topology, loop-scope disjointness, and multi-input copy-edge separation
helpers for `OracleDisjoint`:
1. Alias-chain topology, DAG reachability (`bwd_chain_dep_and_inRoot`, `fwd_chain_dep_and_inRoot`),
   last-edge extraction (`chain_split_last_edge`), boundary-edge extraction (`chain_first_boundary_edge`),
   and alias-tree LCA decomposition (`chain_split_at_lca`).
2. Loop-scope separation (`rawBounds_at_rRoot_disjoint`, `slid_at_rRoot_disjoint`) and
   multi-input copy-edge separation (`bwd_edge_outputSlice`, `bwd_edge_outputCrop`, `multiInput_bwd_contra`).
-/

module

public import Slinky.Builder.Concurrency.OracleDisjointHelpers

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Alias-Chain Topology, DAG Paths, Boundary Edge, & LCA Decomposition -/

/-- A forward alias edge forces EVERY child edge below it to be forward as well (contrapositive of `bwd_parent_not_fwd`). -/
theorem fwd_child_is_fwd {ctx : SimCtx} {u v p : Var} {trU trV : AliasTransform}
    (hU : (u, v, trU) ∈ ctx.al.forest.parentOf)
    (hV : (v, p, trV) ∈ ctx.al.forest.parentOf)
    (hFwdV : trV.isForward = true) :
    trU.isForward = true := by
  cases hU' : trU.isForward with
  | true => rfl
  | false =>
    have := bwd_parent_not_fwd hU hV hU'
    rw [hFwdV] at this; cases this

/-- Extract `AliasEdgeMutRootProps` for an edge `(u, p, tr)` when `p` is a mutable root tree member. -/
theorem mutRootProps_of_buf {ctx : SimCtx} {u p : Var} {tr : AliasTransform}
    {ch pa : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest u p tr ch pa sf sinp o)
    (hfbP : (ctx.spec.findBuffer? p).isSome = true)
    (hMutP : IsMutableRoot ctx p) :
    ∃ rn, ctx.ap.findNode? (ctx.al.forest.findRoot p) = some rn ∧
      AliasEdgeMutRootProps ctx.fp ctx.al.forest u p tr pa sf sinp := by
  obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc ctx hfbP
  have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (hrbSym.symm ▸ hMutP.1))
  have hRnNC : rn.isConstant = false := by
    rw [hRnC]; have := hMutP.2 rb hfrb; cases h1 : rb.constant <;> simp [h1] at this ⊢
  exact ⟨rn, hRnF, ep.mutRootProps rn hRnF hRnNI hRnNC⟩

/-- Any buffer `p` that has a backward alias child `c` cannot have `hasAnyFoldOrSlide`, hence is never slid. -/
theorem not_slid_of_bwd_child {ctx : SimCtx} {c p : Var} {tr : AliasTransform}
    {ch pa : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    (ep : AliasEdgeProps ctx.spec ctx.fp ctx.al.forest c p tr ch pa sf sinp o)
    (hfbP : (ctx.spec.findBuffer? p).isSome = true)
    (hMutP : IsMutableRoot ctx p) (hBwd : tr.isForward = false) :
    ∀ si, ctx.fp.slideInfoOf p = some si → ∀ r, si.loopRef ≠ r := fun si hSl _ _ => by
  obtain ⟨_, _, hMR⟩ := mutRootProps_of_buf ep hfbP hMutP
  have hFS : hasAnyFoldOrSlide ctx.fp p = true := by
    unfold FoldedPipeline.slideInfoOf at hSl; unfold hasAnyFoldOrSlide
    cases h0 : ctx.fp.findBufFold? p with
    | none => simp [h0] at hSl
    | some bf => rw [h0, Option.bind_some] at hSl; simp [hSl]
  have hFwd := hMR.foldOrSlide_forward (.inr hFS)
  rw [hBwd] at hFwd; cases hFwd

/-- For any mutable outer access `acc`, its alias root is stored at or above `parentOf oc.rRoot`. -/
theorem DisjCtx.root_storeAt_anc_par {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    (hMut : IsMutableRoot oc.ctx acc.bufSym) :
    oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt (oc.ctx.al.forest.findRoot acc.bufSym))
      (oc.ctx.spec.loops.parentOf oc.rRoot) := by
  have hv := oc.ctx.ha.resolved_valid
  cases hRI : acc.hRootInfo with
  | extIn i hInI _ _ _ => exact False.elim (hMut.1 (List.mem_of_getElem? hInI))
  | extOut j hOutJ _ _ _ =>
    obtain ⟨bE, hfbE, _, _⟩ := hv.outputs_valid _ (List.mem_of_getElem? hOutJ)
    have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbE
    have hSt0 : oc.ctx.ap.resolved.storeAt (oc.ctx.al.forest.findRoot acc.bufSym) = 0 :=
      hbm.2 ▸ hv.storeAt_ext_zero bE hbm.1 (.inr (.inl (hbm.2.symm ▸ List.mem_of_getElem? hOutJ)))
    rw [hSt0]
    exact loopNest_ancestor_zero hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt)
  | internal _ rI _ _ _ hlv _ _ _ =>
    obtain ⟨_, _, _, hSt⟩ := D.hSimPar.hLiveSound _ rI hlv; exact hSt

/-- Extract finite endpoints `(some a, some b)` from `evalPureBox` on a bounded box at dimension `d`. -/
theorem evalPureBox_bounded_getElem? {exprFns : PureExprEnv} {env : Env}
    {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hEv : evalPureBox exprFns env box = .ok eBox)
    (hBnd : box.all isBoundedInterval = true)
    {d : Nat} (hd : d < box.length) :
    ∃ a b, eBox[d]? = some (some a, some b) ∧ evalPureInterval exprFns env box[d] = .ok (some a, some b) := by
  obtain ⟨oi, hoi, hEvIv⟩ := (evalPureBox_getElem?_ok hEv).2 d box[d] (List.getElem?_eq_getElem hd)
  have hB := list_all_mem hBnd (List.getElem_mem hd)
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hB
  obtain ⟨⟨e1, he1⟩, ⟨e2, he2⟩⟩ := hB
  rcases oi with ⟨a?, b?⟩; have hI := (evalPureInterval_iff ..).mp hEvIv
  rw [he1] at hI; rw [he2] at hI
  cases a? <;> cases b? <;> simp [OptEndpointEval] at hI
  exact ⟨_, _, hoi, hEvIv⟩

/-- A backward chain `u →* v` produces a `FuncDepPath` from `prod(u)` up to `prod(v)`
    and, when sandwiched inside `oc.rRoot`, certifies `ChainEdgesInRoot`. -/
theorem bwd_chain_dep_and_inRoot {oc : OracleLoopCtx}
    {u v : Var} {g : Coord → Coord} {hCh : ChainMapRel oc.ctx u v g}
    (hAllBwd : ChainAllBwd oc.ctx hCh) :
    ∀ {fU : Func}, oc.ctx.spec.findProducer? u = some fU →
      ∃ fV, oc.ctx.spec.findProducer? v = some fV ∧ FuncDepPath oc.ctx.spec fU fV ∧
        (∀ fEnd, fEnd ∈ oc.ctx.spec.funcs →
          FuncDepPath oc.ctx.spec fV fEnd →
          oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fU.id) →
          oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fEnd.id) →
          ChainEdgesInRoot oc hCh) := by
  induction hAllBwd with
  | refl u =>
    intro fU hProdU
    have hv := oc.ctx.ha.resolved_valid
    have hfU := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU).1
    exact ⟨fU, hProdU, .refl fU hfU, fun _ _ _ _ _ => .refl u⟩
  | @step u p v tr eF rF hE hRest hBwd hRestBwd ih =>
    intro fU hProdU
    have hv := oc.ctx.ha.resolved_valid
    have hfUM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU).1
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨_, _, sfE, sinpE, oE, _, _, hSfF, hOutsE, hSinpAtE, ep⟩ := (oc.ctx.hal.edges_valid u p tr hMem).unpack
    have hSfM := List.mem_of_find?_eq_some hSfF
    have hSfP := oc.ctx.ha.sanFuncs_props sfE hSfM
    have hFidEq : sfE.orig.id = tr.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == tr.copyFunc) hSfF)
    have hProdP : oc.ctx.spec.findProducer? p = some sfE.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, oE, by simp [hOutsE], ep.bwd_out_buf hBwd⟩
    have hIdxLt : tr.inputIdx < sfE.orig.inputs.length := by
      have := (List.getElem?_eq_some_iff.mp hSinpAtE).1; have := hSfP.inputs_len; omega
    have hSinpMem : sinpE.orig ∈ sfE.orig.inputs :=
      (hSfP.inputProps tr.inputIdx sinpE sfE.orig.inputs[tr.inputIdx] hSinpAtE (List.getElem?_eq_getElem hIdxLt)).orig_eq ▸ List.getElem_mem hIdxLt
    have hDepUP : ∃ inp ∈ sfE.orig.inputs, oc.ctx.spec.findProducer? inp.buffer = some fU :=
      ⟨sinpE.orig, hSinpMem, by rw [ep.bwd_sinp_buf hBwd]; exact hProdU⟩
    obtain ⟨fV, hProdV, hDepPV, hRestInR⟩ := ih hProdP
    refine ⟨fV, hProdV, .step hfUM hSfP.orig_mem hDepUP hDepPV, fun fEnd hfEnd hDepVEnd hAUR hAEndR => ?_⟩
    have hAPos : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt sfE.orig.id) :=
      scope_dag_convex hv oc.hRootLt hfUM hSfP.orig_mem hfEnd
        (.step hfUM hSfP.orig_mem hDepUP (.refl _ hSfP.orig_mem)) (funcDepPath_trans hDepPV hDepVEnd) hAUR hAEndR
    exact .step (hE := hE) (hFidEq ▸ hAPos) ⟨sfE.orig, hProdP, hAPos⟩ (hRestInR fEnd hfEnd hDepVEnd hAPos hAEndR)

/-- Inductive predicate: every edge along `hCh` is forward (`tr.isForward = true`). -/
inductive ChainAllFwd (ctx : SimCtx) : {u v : Var} → {g : Coord → Coord} → ChainMapRel ctx u v g → Prop where
  | refl (u : Var) : ChainAllFwd ctx (.refl u)
  | step {v p u : Var} {tr : AliasTransform} {eF rF : Coord → Coord}
      {hE : EdgeMapRel ctx v p tr eF} {hRest : ChainMapRel ctx p u rF} :
      tr.isForward = true → ChainAllFwd ctx hRest → ChainAllFwd ctx (.step hE hRest)

/-- If the last edge `(c, v, tr)` of a non-empty chain `u →* c → v` is forward, then EVERY edge
    along `u →* c → v` is forward. -/
theorem chainAllFwd_of_last_fwd {ctx : SimCtx} {u c v : Var} {g : Coord → Coord}
    {tr : AliasTransform} {eF : Coord → Coord}
    (hCh : ChainMapRel ctx u c g) (hLast : EdgeMapRel ctx c v tr eF)
    (hFwd : tr.isForward = true) :
    ∃ (hFull : ChainMapRel ctx u v (fun x => eF (g x))), ChainAllFwd ctx hFull := by
  suffices ∀ {u' c' : Var} {g' : Coord → Coord} (hCh' : ChainMapRel ctx u' c' g'),
      EdgeMapRel ctx c' v tr eF →
      (∃ (hFull : ChainMapRel ctx u' v (fun x => eF (g' x))), ChainAllFwd ctx hFull) ∧
      (∀ p' tr', ctx.al.forest.parentOf? u' = some (p', tr') → tr'.isForward = true) from
    (this hCh hLast).1
  intro u' c' g' hCh'; induction hCh' with
  | refl c' =>
    intro hL
    have hStep : ChainMapRel ctx c' v (fun x => eF (id x)) := ChainMapRel.step (rF := id) hL (.refl v)
    refine ⟨⟨hStep, .step (hE := hL) hFwd (.refl v)⟩, fun p' tr' hPar => ?_⟩
    have hEq := Option.some.inj (hL.1.symm.trans hPar)
    rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩; exact hFwd
  | @step u' p c' trU eFU rFU hE hRest ih =>
    intro hL
    obtain ⟨⟨hFullP, hAllP⟩, hTopP⟩ := ih hL
    have hFwdU : trU.isForward = true := by
      cases hRest with
      | refl _ =>
        exact fwd_child_is_fwd ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
          ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hL.1) hFwd
      | step hE2 _ =>
        exact fwd_child_is_fwd ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
          ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE2.1) (hTopP _ _ hE2.1)
    have hStep : ChainMapRel ctx u' v (fun x => eF (rFU (eFU x))) :=
      ChainMapRel.step (rF := fun x => eF (rFU x)) hE hFullP
    refine ⟨⟨hStep, .step (hE := hE) hFwdU hAllP⟩, fun p' tr' hPar => ?_⟩
    have hEq := Option.some.inj (hE.1.symm.trans hPar)
    rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩; exact hFwdU

/-- Any all-forward chain `u →* v` produces a `FuncDepPath` from `prod(v)` DOWN to `prod(u)`
    and, when sandwiched inside `oc.rRoot`, certifies `ChainEdgesInRoot` and (if the top edge is
    unpadded) `ChainAllFwdUnpInRoot`. -/
theorem fwd_chain_dep_and_inRoot {oc : OracleLoopCtx}
    {u v : Var} {g : Coord → Coord} {hCh : ChainMapRel oc.ctx u v g}
    (hAllFwd : ChainAllFwd oc.ctx hCh) :
    ∀ {fV : Func}, oc.ctx.spec.findProducer? v = some fV →
      ∃ fU, oc.ctx.spec.findProducer? u = some fU ∧ FuncDepPath oc.ctx.spec fV fU ∧
        (∀ fEnd, fEnd ∈ oc.ctx.spec.funcs →
          FuncDepPath oc.ctx.spec fU fEnd →
          oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fV.id) →
          oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fEnd.id) →
          ChainEdgesInRoot oc hCh ∧
          ((∀ c0 tr0, (c0, v, tr0) ∈ oc.ctx.al.forest.parentOf → tr0.isForward = true → tr0.isPadded = false) →
            ChainAllFwdUnpInRoot oc hCh)) := by
  induction hAllFwd with
  | refl u =>
    intro fV hProdV
    have hv := oc.ctx.ha.resolved_valid
    have hfV := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdV).1
    exact ⟨fV, hProdV, .refl fV hfV, fun _ _ _ _ _ => ⟨.refl u, fun _ => .refl u⟩⟩
  | @step u p v tr eF rF hE hRest hFwd hRestFwd ih =>
    intro fV hProdV
    have hv := oc.ctx.ha.resolved_valid
    obtain ⟨fP, hProdP, hDepVP, hRestInR⟩ := ih hProdV
    have hfPM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP).1
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨_, _, sfE, sinpE, oE, _, _, hSfF, hOutsE, hSinpAtE, ep⟩ := (oc.ctx.hal.edges_valid u p tr hMem).unpack
    have hSfM := List.mem_of_find?_eq_some hSfF
    have hSfP := oc.ctx.ha.sanFuncs_props sfE hSfM
    have hFidEq : sfE.orig.id = tr.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == tr.copyFunc) hSfF)
    have hProdU : oc.ctx.spec.findProducer? u = some sfE.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, oE, by simp [hOutsE], ep.fwd_out_buf hFwd⟩
    have hIdxLt : tr.inputIdx < sfE.orig.inputs.length := by
      have := (List.getElem?_eq_some_iff.mp hSinpAtE).1; have := hSfP.inputs_len; omega
    have hSinpMem : sinpE.orig ∈ sfE.orig.inputs :=
      (hSfP.inputProps tr.inputIdx sinpE sfE.orig.inputs[tr.inputIdx] hSinpAtE (List.getElem?_eq_getElem hIdxLt)).orig_eq ▸ List.getElem_mem hIdxLt
    have hDepPU : FuncDepPath oc.ctx.spec fP sfE.orig :=
      .step hfPM hSfP.orig_mem ⟨sinpE.orig, hSinpMem, by rw [ep.fwd_sinp_buf hFwd]; exact hProdP⟩ (.refl _ hSfP.orig_mem)
    refine ⟨sfE.orig, hProdU, funcDepPath_trans hDepVP hDepPU, fun fEnd hfEnd hDepUEnd hAVR hAEndR => ?_⟩
    have hfVM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdV).1
    have hCopyR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt sfE.orig.id) :=
      scope_dag_convex hv oc.hRootLt hfVM hSfP.orig_mem hfEnd (funcDepPath_trans hDepVP hDepPU) hDepUEnd hAVR hAEndR
    have hPR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fP.id) :=
      scope_dag_convex hv oc.hRootLt hfVM hfPM hfEnd hDepVP (funcDepPath_trans hDepPU hDepUEnd) hAVR hAEndR
    obtain ⟨hRInR, hRUnp⟩ := hRestInR fEnd hfEnd (funcDepPath_trans hDepPU hDepUEnd) hAVR hAEndR
    refine ⟨.step (hE := hE) (hFidEq ▸ hCopyR) ⟨fP, hProdP, hPR⟩ hRInR, fun hTopUnp => ?_⟩
    have hUnp : tr.isPadded = false := by
      cases hPad : tr.isPadded with
      | false => rfl
      | true =>
        have hPNone := (ep.paddedProps hPad).fwd_parentUnaliased hFwd
        have hPEqV : p = v := by cases hRest with | refl _ => rfl | step hE' _ => rw [hE'.1] at hPNone; cases hPNone
        subst hPEqV
        have := hTopUnp u tr hMem hFwd; rw [hPad] at this; cases this
    exact .step (hE := hE) hFwd hUnp (hFidEq ▸ hCopyR) ⟨fP, hProdP, hPR⟩ (hRUnp hTopUnp)

/-- `aliasDepth` monotonically decreases along any `ChainMapRel`. -/
theorem chainMapRel_depth_le {ctx : SimCtx} {u v : Var} {f : Coord → Coord}
    (hCh : ChainMapRel ctx u v f) :
    ctx.al.forest.aliasDepth v ≤ ctx.al.forest.aliasDepth u :=
  (chainMapRel_props hCh).1

private theorem chainAllBwd_head {ctx : SimCtx} {u r : Var} {f : Coord → Coord} {hFull : ChainMapRel ctx u r f}
    (hBwd : ChainAllBwd ctx hFull) :
    ∀ {p tr}, ctx.al.forest.parentOf? u = some (p, tr) → u ≠ r → tr.isForward = false := by
  induction hBwd with
  | refl _ => intro _ _ _ hNe; exact absurd rfl hNe
  | @step v p u tr _ _ hE _ hB _ =>
    intro p' tr' hPar _
    have hEq := Option.some.inj (hE.1.symm.trans hPar)
    rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩; exact hB

private theorem chain_propagates_first_bwd {ctx : SimCtx} {u v : Var} {g : Coord → Coord}
    (hCh : ChainMapRel ctx u v g)
    (hFirst : ∀ p tr, ctx.al.forest.parentOf? u = some (p, tr) → tr.isForward = false) :
    ∀ p tr, ctx.al.forest.parentOf? v = some (p, tr) → tr.isForward = false := by
  induction hCh with
  | refl _ => exact hFirst
  | @step a b _ tr _ _ hE _ ih =>
    have hB := hFirst b tr hE.1
    exact ih fun q trQ hQ => bwd_parent_not_fwd ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
      ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hQ) hB

/-- Split any `ChainAllBwd` witness across a prefix+suffix factorization `u →* v →* r`. -/
theorem chainAllBwd_split {ctx : SimCtx} {u v r : Var} {g toR f : Coord → Coord}
    (h1 : ChainMapRel ctx u v g) (h2 : ChainMapRel ctx v r toR) (hFull : ChainMapRel ctx u r f)
    (hBwd : ChainAllBwd ctx hFull) : ChainAllBwd ctx h1 ∧ ChainAllBwd ctx h2 := by
  by_cases hEq : u = r
  · subst hEq
    have hD1 := chainMapRel_depth_le h1; have hD2 := chainMapRel_depth_le h2
    have hUV : u = v := by
      cases h1 with
      | refl _ => rfl
      | step hE hRest =>
        have := (ctx.hal.acyclic u _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)).1
        have := chainMapRel_depth_le hRest; omega
    subst hUV
    have h1R : ChainAllBwd ctx h1 := by
      cases h1 with
      | refl _ => exact .refl _
      | step hE hRest =>
        have := (ctx.hal.acyclic u _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)).1
        have := chainMapRel_depth_le hRest; omega
    have h2R : ChainAllBwd ctx h2 := by
      cases h2 with
      | refl _ => exact .refl _
      | step hE hRest =>
        have := (ctx.hal.acyclic u _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)).1
        have := chainMapRel_depth_le hRest; omega
    exact ⟨h1R, h2R⟩
  · have hFirstU : ∀ p tr, ctx.al.forest.parentOf? u = some (p, tr) → tr.isForward = false :=
      fun _ _ hP => chainAllBwd_head hBwd hP hEq
    exact ⟨chainAllBwd_of_first_bwd h1 hFirstU,
      chainAllBwd_of_first_bwd h2 (chain_propagates_first_bwd h1 hFirstU)⟩

/-- Peel the final edge `(c, v, tr)` entering `v` off any non-empty `ChainMapRel ctx u v g`. -/
theorem chain_split_last_edge {ctx : SimCtx} {u v : Var} {g : Coord → Coord}
    (hCh : ChainMapRel ctx u v g) (hNe : u ≠ v) :
    ∃ c tr eF pF,
      ChainMapRel ctx u c pF ∧ EdgeMapRel ctx c v tr eF ∧ (∀ x, g x = eF (pF x)) ∧
      ctx.al.forest.aliasDepth c ≤ ctx.al.forest.aliasDepth u ∧
      (c = u ∨ ctx.al.forest.aliasDepth c < ctx.al.forest.aliasDepth u) := by
  induction hCh with
  | refl _ => exact absurd rfl hNe
  | @step a b v trA eFA rFA hEA hRA ih =>
    cases hRA with
    | refl _ => exact ⟨a, trA, eFA, id, .refl a, hEA, (fun _ => rfl), le_rfl, .inl rfl⟩
    | step hEB hRB =>
      have hDepB := (ctx.hal.acyclic a b trA ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hEA.1)).1
      have hBNe : b ≠ v := fun h => by
        subst h
        have := (ctx.hal.acyclic b _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hEB.1)).1
        have := chainMapRel_depth_le hRB; omega
      obtain ⟨c, trL, eFL, pFL, hP, hEL, hEq, hDLe, _⟩ := ih hBNe
      exact ⟨c, trL, eFL, (fun x => pFL (eFA x)), .step hEA hP, hEL, (fun x => hEq (eFA x)),
        by omega, .inr (by omega)⟩

/-- Extract the first boundary edge `(bHi, bLo, tr)` on a chain crossing from inside `oc.rRoot`
    (`rRoot ≤ storeAt u`) to outside (`storeAt r ≤ parentOf rRoot`). -/
theorem chain_first_boundary_edge {oc : OracleLoopCtx} :
    ∀ {u r : Var} {f : Coord → Coord}, ChainMapRel oc.ctx u r f →
      oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt u) →
      oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt r) (oc.ctx.spec.loops.parentOf oc.rRoot) →
      (∀ v, (∃ g, ChainMapRel oc.ctx v r g) → oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt v) (oc.ctx.ap.resolved.storeAt u) →
        oc.ctx.ap.resolved.storeAt v < oc.ctx.spec.loops.size) →
      ∃ (bHi bLo : Var) (tr : AliasTransform) (eF gHi gLo : Coord → Coord),
        ChainMapRel oc.ctx u bHi gHi ∧
        EdgeMapRel oc.ctx bHi bLo tr eF ∧
        ChainMapRel oc.ctx bLo r gLo ∧
        (∀ c, f c = gLo (eF (gHi c))) ∧
        oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt bHi) ∧
        oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt bLo) (oc.ctx.spec.loops.parentOf oc.rRoot)
  | u, _, _, .refl _, hInR, hParR, _ => by
    have hv := oc.ctx.ha.resolved_valid
    have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt oc.hRoot1) oc.hRootLt
    have h1 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt oc.hRootLt) hParR
    have h2 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans (Nat.lt_of_le_of_lt h1 hParLt) oc.hRootLt) hInR
    exact False.elim (Nat.not_lt_of_le (Nat.le_trans h2 h1) hParLt)
  | u, r, _, .step (p := p) (tr := tr) (eF := eF) hE hRest, hInR, hParR, hLtFn => by
    have hv := oc.ctx.ha.resolved_valid
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid u p tr hMem).unpack
    have hAncPU : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) (oc.ctx.ap.resolved.storeAt u) := by
      have := ep.storeAt_anc
      rwa [(findNode?_basic oc.ctx.hf hChF).storeAt_eq, (findNode?_basic oc.ctx.hf hPaF).storeAt_eq] at this
    by_cases hPInR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt p)
    · obtain ⟨bHi, bLo, trB, eFB, gHi, gLo, hHi, hEB, hLo, hComp, hBHiR, hBLoP⟩ :=
        chain_first_boundary_edge hRest hPInR hParR (fun v hvC hAncVP => hLtFn v hvC (.trans hAncVP hAncPU))
      exact ⟨bHi, bLo, trB, eFB, fun c => gHi (eF c), gLo, .step hE hHi, hEB, hLo,
        fun c => hComp (eF c), hBHiR, hBLoP⟩
    · have hULt := hLtFn u ⟨_, .step hE hRest⟩ (.refl _)
      have hPPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) (oc.ctx.spec.loops.parentOf oc.rRoot) := by
        by_cases hLe : oc.rRoot ≤ oc.ctx.ap.resolved.storeAt p
        · exact False.elim (hPInR (LoopNest.Ancestor_of_common_desc hv.tree_wf hULt hInR hAncPU hLe))
        · exact (LoopNest.Ancestor_parentOf_of_ne (fun h => hPInR (by rw [h]; exact .refl _))
            (LoopNest.Ancestor_of_common_desc hv.tree_wf hULt hAncPU hInR (Nat.le_of_not_le hLe))).2
      exact ⟨u, p, tr, eF, id, _, .refl u, hE, hRest, fun _ => rfl, hInR, hPPar⟩

/-- Classification of two alias chains `u₁ →* r` and `u₂ →* r` meeting at their lowest common ancestor `lca`. -/
inductive LcaMeet (ctx : SimCtx) (u₁ u₂ lca : Var) (g₁ g₂ : Coord → Coord) : Prop where
  | left_eq : u₁ = lca → (∀ c, g₁ c = c) → LcaMeet ctx u₁ u₂ lca g₁ g₂
  | right_eq : u₂ = lca → (∀ c, g₂ c = c) → LcaMeet ctx u₁ u₂ lca g₁ g₂
  | distinct (c₁ c₂ : Var) (tr₁ tr₂ : AliasTransform) (eF₁ eF₂ pF₁ pF₂ : Coord → Coord) :
      c₁ ≠ c₂ →
      ChainMapRel ctx u₁ c₁ pF₁ → EdgeMapRel ctx c₁ lca tr₁ eF₁ → (∀ c, g₁ c = eF₁ (pF₁ c)) →
      ChainMapRel ctx u₂ c₂ pF₂ → EdgeMapRel ctx c₂ lca tr₂ eF₂ → (∀ c, g₂ c = eF₂ (pF₂ c)) →
      LcaMeet ctx u₁ u₂ lca g₁ g₂

/-- Every pair of chains to the same root `r` splits at their lowest common ancestor `lca`. -/
theorem chain_split_at_lca {ctx : SimCtx} {u₁ u₂ r : Var} {f₁ f₂ : Coord → Coord}
    (h1 : ChainMapRel ctx u₁ r f₁) (h2 : ChainMapRel ctx u₂ r f₂) :
    ∃ (lca : Var) (g₁ g₂ toR : Coord → Coord),
      ChainMapRel ctx u₁ lca g₁ ∧ ChainMapRel ctx u₂ lca g₂ ∧ ChainMapRel ctx lca r toR ∧
      (∀ c, f₁ c = toR (g₁ c)) ∧ (∀ c, f₂ c = toR (g₂ c)) ∧
      LcaMeet ctx u₁ u₂ lca g₁ g₂ := by
  suffices ∀ n, ∀ {u₁ u₂ : Var} {f₁ f₂ : Coord → Coord},
      ctx.al.forest.aliasDepth u₁ + ctx.al.forest.aliasDepth u₂ ≤ n →
      ChainMapRel ctx u₁ r f₁ → ChainMapRel ctx u₂ r f₂ →
      ∃ (lca : Var) (g₁ g₂ toR : Coord → Coord),
        ChainMapRel ctx u₁ lca g₁ ∧ ChainMapRel ctx u₂ lca g₂ ∧ ChainMapRel ctx lca r toR ∧
        (∀ c, f₁ c = toR (g₁ c)) ∧ (∀ c, f₂ c = toR (g₂ c)) ∧
        LcaMeet ctx u₁ u₂ lca g₁ g₂ from
    this (ctx.al.forest.aliasDepth u₁ + ctx.al.forest.aliasDepth u₂) le_rfl h1 h2
  intro n; induction n with
  | zero =>
    intro u₁ u₂ f₁ f₂ hLe h1 h2
    cases h1 with
    | refl =>
      cases h2 with
      | refl => exact ⟨r, id, id, id, .refl _, .refl _, .refl _, (fun _ => rfl), (fun _ => rfl), .left_eq rfl (fun _ => rfl)⟩
      | step hE2 _ =>
        have := (ctx.hal.acyclic u₂ _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE2.1)).1; omega
    | step hE1 _ =>
      have := (ctx.hal.acyclic u₁ _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE1.1)).1; omega
  | succ n' ih =>
    intro u₁ u₂ f₁ f₂ hLe h1 h2
    by_cases hEq : u₁ = u₂
    · subst hEq
      exact ⟨u₁, id, id, f₁, .refl _, .refl _, h1, (fun _ => rfl), (fun c => (chainMapRel_unique h1 h2 c).symm), .left_eq rfl (fun _ => rfl)⟩
    · by_cases hGt : ctx.al.forest.aliasDepth u₂ < ctx.al.forest.aliasDepth u₁
      · cases h1 with
        | refl => have := chainMapRel_depth_le h2; omega
        | @step _ p₁ _ tr₁ eF₁ rF₁ hE1 hRest1 =>
          have hDp1 := (ctx.hal.acyclic u₁ p₁ tr₁ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE1.1)).1
          obtain ⟨lca, g₁', g₂, toR, hG1, hG2, hToR, hF1, hF2, hMeet⟩ := ih (by omega) hRest1 h2
          refine ⟨lca, fun c => g₁' (eF₁ c), g₂, toR, .step hE1 hG1, hG2, hToR, (fun c => hF1 (eF₁ c)), hF2, ?_⟩
          cases hMeet with
          | left_eq hP1Eq hG1Id =>
            subst hP1Eq
            cases hG2 with
            | refl => exact .right_eq rfl (fun _ => rfl)
            | step hE2 hRest2 =>
              have hU2Ne : u₂ ≠ p₁ := fun h => by
                subst h; have := (ctx.hal.acyclic u₂ _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE2.1)).1
                have := chainMapRel_depth_le hRest2; omega
              obtain ⟨c₂, tr₂, eF₂, pF₂, hP2, hE2Last, hG2Eq, hDC2, _⟩ := chain_split_last_edge (.step hE2 hRest2) hU2Ne
              have hNe : u₁ ≠ c₂ := fun h => by subst h; omega
              exact .distinct u₁ c₂ tr₁ tr₂ eF₁ eF₂ id pF₂ hNe (.refl u₁) hE1 (fun c => hG1Id (eF₁ c)) hP2 hE2Last hG2Eq
          | right_eq hU2Eq hG2Id => exact .right_eq hU2Eq hG2Id
          | distinct c₁ c₂ trA trB eFA eFB pFA pFB hNe hPA hEA hEqA hPB hEB hEqB =>
            exact .distinct c₁ c₂ trA trB eFA eFB (fun c => pFA (eF₁ c)) pFB hNe (.step hE1 hPA) hEA (fun c => hEqA (eF₁ c)) hPB hEB hEqB
      · cases h2 with
        | refl =>
          have hDLe := chainMapRel_depth_le h1
          cases h1 with
          | refl => exact absurd rfl hEq
          | step hE1 hRest1 =>
            have := (ctx.hal.acyclic u₁ _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE1.1)).1
            have := chainMapRel_depth_le hRest1; omega
        | @step _ p₂ _ tr₂ eF₂ rF₂ hE2 hRest2 =>
          have hDp2 := (ctx.hal.acyclic u₂ p₂ tr₂ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE2.1)).1
          obtain ⟨lca, g₁, g₂', toR, hG1, hG2, hToR, hF1, hF2, hMeet⟩ := ih (by omega) h1 hRest2
          refine ⟨lca, g₁, fun c => g₂' (eF₂ c), toR, hG1, .step hE2 hG2, hToR, hF1, (fun c => hF2 (eF₂ c)), ?_⟩
          cases hMeet with
          | left_eq hU1Eq hG1Id => exact .left_eq hU1Eq hG1Id
          | right_eq hP2Eq hG2Id =>
            subst hP2Eq
            cases hG1 with
            | refl => exact .left_eq rfl (fun _ => rfl)
            | step hE1 hRest1 =>
              have hU1Ne : u₁ ≠ p₂ := fun h => by
                subst h; have := (ctx.hal.acyclic u₁ _ _ ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE1.1)).1
                have := chainMapRel_depth_le hRest1; omega
              obtain ⟨c₁, tr₁, eF₁, pF₁, hP1, hE1Last, hG1Eq, _, hC1Or⟩ := chain_split_last_edge (.step hE1 hRest1) hU1Ne
              have hNe : c₁ ≠ u₂ := fun h => by rcases hC1Or with rfl | hLt <;> [exact hEq h; (subst h; omega)]
              exact .distinct c₁ u₂ tr₁ tr₂ eF₁ eF₂ pF₁ id hNe hP1 hE1Last hG1Eq (.refl u₂) hE2 (fun c => hG2Id (eF₂ c))
          | distinct c₁ c₂ trA trB eFA eFB pFA pFB hNe hPA hEA hEqA hPB hEB hEqB =>
            exact .distinct c₁ c₂ trA trB eFA eFB pFA (fun c => pFB (eF₂ c)) hNe hPA hEA hEqA (.step hE2 hPB) hEB (fun c => hEqB (eF₂ c))

/-! ### Section 2: `rRoot` Separation & Multi-Input Copy-Edge Disjointness -/

/-- Helper: `u` stored outside `oc.rRoot` and produced inside `oc.rRoot` belongs to `loopCrops oc.rRoot`
    or `loopCropNodes oc.ctx.ap oc.rRoot`. -/
theorem mem_loopCrops_or_cropNodes {oc : OracleLoopCtx} (D : DisjCtx oc)
    {u : Var} {bExpr : BufferExpr} {prod : Func}
    (hfb : oc.ctx.spec.findBuffer? u = some bExpr)
    (hProd : oc.ctx.spec.findProducer? u = some prod)
    (hStPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hProdRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prod.id)) :
    (∃ dim, (u, dim) ∈ oc.ctx.ap.resolved.loopCrops oc.rRoot) ∨
    (∃ bn ∈ loopCropNodes oc.ctx.ap oc.rRoot, bn.sym = u) := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  by_cases hTiled : ∃ dim, (u, dim) ∈ oc.ctx.ap.resolved.loopCrops oc.rRoot
  · exact .inl hTiled
  · right
    have hni : bExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
      exact hNP prod hfM o ho (hoEq.trans hbM.2.symm)
    have hno : u ∉ oc.ctx.spec.outputs := fun hOut => by
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      obtain ⟨_, dim, hDim⟩ := hv.escaping_tiled oc.rRoot oc.hRoot1 oc.hRootLt prod hfM hProdRoot o ho (.inl (hoEq ▸ hOut))
      exact hTiled ⟨dim, hoEq ▸ hDim⟩
    have hnc : bExpr.constant.isNone = true := by
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      cases hcb : bExpr.constant with
      | none => rfl
      | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets bExpr hbM.1).2.2 (by simp [hcb]) prod hfM o ho)
    obtain ⟨bn, hbnF, hbnV⟩ := oc.ctx.ha.nodes_complete bExpr hbM.1
    have hParLt := Nat.lt_trans D.parLt oc.hRootLt
    have hCompLt := (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
    refine ⟨bn, List.mem_filter.mpr ⟨((findNode?_eq_some_iff oc.ctx.ha.nodes_nodup).mp hbnF).1, ?_⟩, hbnV.sym_eq.trans hbM.2⟩
    have hNotAny : ((oc.ctx.ap.resolved.loopCrops oc.rRoot).any fun p => p.1 == u) = false :=
      List.any_eq_false.mpr fun p hp => by simp only [beq_iff_eq]; exact fun hEq => hTiled ⟨p.2, hEq ▸ hp⟩
    have hncB : bn.isConstant = false := by rw [hbnV.isConstant_eq]; cases h0 : bExpr.constant <;> simp [h0] at hnc ⊢
    simp only [oc.ctx.ha.spec_eq, hbnV.isInput_eq.trans (decide_eq_false hni),
      hbnV.isOutput_eq.trans (decide_eq_false (hbM.2 ▸ hno)), hncB,
      hbnV.storeAt_eq, hbnV.sym_eq, hbM.2,
      (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mpr hStPar,
      hProd, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mpr hProdRoot,
      hNotAny, Bool.not_false, Bool.and_true]

/-- Disjointness at `oc.rRoot` for any buffer `u` stored outside `oc.rRoot`, produced inside `oc.rRoot`,
    and NOT slid at `oc.rRoot` (or in Mode 1). -/
theorem DisjCtx.rawBounds_at_rRoot_disjoint {oc : OracleLoopCtx} (D : DisjCtx oc)
    {u : Var} {bExpr : BufferExpr} {prod : Func}
    (hfb : oc.ctx.spec.findBuffer? u = some bExpr)
    (hProd : oc.ctx.spec.findProducer? u = some prod)
    (hStPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hProdRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prod.id))
    (hNotSlidHere : D.sciRoot.syncStages < 2 ∨ ∀ si, oc.ctx.fp.slideInfoOf u = some si → si.loopRef ≠ oc.rRoot)
    {w₁ w₂ : Nat} (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    {rawB : BoxExpr} {eRaw₁ eRaw₂ : List (Option Int × Option Int)} {c₁ c₂ : Coord}
    (hRaw : oc.ctx.fp.rawBoundsAt oc.rRoot u = some rawB)
    (hEv1 : evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w₁) rawB = .ok eRaw₁)
    (hEv2 : evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w₂) rawB = .ok eRaw₂)
    (hc1 : MathBuf.CoordInOptBox eRaw₁ c₁) (hc2 : MathBuf.CoordInOptBox eRaw₂ c₂)
    (hEqC : ∀ d < bExpr.dims.length, c₁.getD d 0 = c₂.getD d 0) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hParLt := Nat.lt_trans D.parLt oc.hRootLt
  have hIsStat : isStaticSerial D.sciRoot.effectiveMaxWorkers = false := by
    have hNS := D.hNotSerial; unfold FoldedPipeline.isStaticSerialLoop FoldedPipeline.effectiveMaxWorkersAt at hNS
    rw [D.hSciRoot] at hNS; exact hNS
  have hni : bExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
    exact hNP prod hfM o ho (hoEq.trans hbM.2.symm)
  obtain ⟨rawB', curB, hRawB', hCurB, hRawLen, _, hRawSafe, _, hRawBnd⟩ :=
    oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt bExpr hbM.1
  rw [hbM.2, hRaw, Option.some.injEq] at hRawB'; subst rawB'
  rcases mem_loopCrops_or_cropNodes D hfb hProd hStPar hProdRoot with ⟨dim, hDim⟩ | ⟨bn, hBnMem, hBnSym⟩
  · -- Tiled at `oc.rRoot` along `dim`: tile intervals `[iter(w₂), iter(w₂)+step-1]` and `[iter(w₁), iter(w₁)+step-1]` are disjoint.
    obtain ⟨parRaw, parCur, hParRaw, hParCur, hParLen, _, hParSafe, _, hParBnd⟩ :=
      oc.ctx.hf.bounds_complete _ hParLt bExpr hbM.1
    obtain ⟨pRawIv, _, hpRawIv, _, hRawEq, _⟩ :=
      (oc.ctx.hf.bounds_rel_parent oc.rRoot oc.hRoot1 oc.hRootLt oc.saRoot oc.sfiRoot oc.hSaRoot oc.hSfiRoot
        bExpr hbM.1 parRaw parCur rawB curB hParRaw hParCur (hbM.2.symm ▸ hRaw) hCurB).tiled_eq dim (hbM.2 ▸ hDim)
    have hDimLt : dim < parRaw.length := (List.getElem?_eq_some_iff.mp hpRawIv).1
    obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find oc.hRoot1 oc.hRootLt oc.hSaRoot
    have hStepSafePar : ExprSafe (OkVarAtFoldScope oc.ctx.fp (oc.ctx.spec.loops.parentOf oc.rRoot)) oc.saRoot.step :=
      exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono (by rw [oc.ctx.ha.spec_eq]; exact loopNest_ancestor_zero hv.tree_wf hParLt)
        (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
    have hTileSafe : IntervalSafe (fun _ => True)
        ⟨some (.var oc.saRoot.loopVar), some (.sub (.add (.var oc.saRoot.loopVar) oc.saRoot.step) (.const 1))⟩ :=
      ⟨fun _ h => by cases h; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
       fun _ h => by cases h; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hScV.step_safe.1],
         by simp [Expr.sub, Expr.add, exprHasNoBufField, hScV.step_safe.2.1], fun _ _ => trivial⟩⟩
    have hInTile : ∀ (w : Nat) (eRaw : List (Option Int × Option Int)) (c : Coord),
        evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw → MathBuf.CoordInOptBox eRaw c →
        D.iters.getD w 0 ≤ c.getD dim 0 ∧ c.getD dim 0 ≤ D.iters.getD w 0 + D.step - 1 := fun w eRaw c hEv hc => by
      obtain ⟨oi, hoi, hEvIv⟩ := (evalPureBox_getElem?_ok hEv).2 dim _ (by rw [hRawEq, List.getElem?_set_self hDimLt])
      obtain ⟨_, _, tLo, tHi, _, hEvTile, hEqIv⟩ := evalPureInterval_intersect_inv
        (list_all_mem (hParBnd hni).1 (List.mem_of_getElem? hpRawIv)) rfl
        (boxSafe_true_of_foldScope hParSafe pRawIv (List.mem_of_getElem? hpRawIv)) hTileSafe hEvIv
      have hEvLv : evalPureInt oc.ctx.opEnv.exprFns (D.envRawRoot w) (.var oc.saRoot.loopVar) = .ok (D.iters.getD w 0) := by
        simp [DisjCtx.envRawRoot, evalPureInt, evalPureExpr, evalExpr, Env.set_same, Except.map, bind, Except.bind]
      have hEvStp : evalPureInt oc.ctx.opEnv.exprFns (D.envRawRoot w) oc.saRoot.step = .ok D.step :=
        (evalPureInt_agreeOn_foldScope hStepSafePar (D.envRawRoot_agree_par w)).trans D.hStep
      have hEvMax : evalPureInt oc.ctx.opEnv.exprFns (D.envRawRoot w)
          (.sub (.add (.var oc.saRoot.loopVar) oc.saRoot.step) (.const 1)) = .ok (D.iters.getD w 0 + D.step - 1) := by
        simpa [Expr.sub, Expr.add, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl
          (evalPureInt_binOp (op := .add) hScV.step_safe.1 hEvLv hEvStp)
          (evalPureInt_const_sync oc.ctx.opEnv.exprFns (D.envRawRoot w) 1)
      have hTEq : (some tLo, some tHi) = (some (D.iters.getD w 0), some (D.iters.getD w 0 + D.step - 1)) :=
        Except.ok.inj (hEvTile.symm.trans ((evalPureInterval_iff ..).mpr ⟨hEvLv, hEvMax⟩))
      rcases Prod.mk.inj hTEq with ⟨hLoEq, hHiEq⟩
      injection hLoEq with hLoEq; injection hHiEq with hHiEq; subst tLo; subst tHi
      have hC := hc dim oi.1 oi.2 hoi; rw [hEqIv] at hC
      have h1 := hC.1 _ rfl; have h2 := hC.2 _ rfl; omega
    have h1 := hInTile w₁ eRaw₁ c₁ hEv1 hc1; have h2 := hInTile w₂ eRaw₂ c₂ hEv2 hc2
    rw [D.iter_eq hw1] at h1; rw [D.iter_eq hw2] at h2
    have hEqD := hEqC dim (by omega)
    have hMul : ((w₂ : Int) + 1) * D.step ≤ (w₁ : Int) * D.step :=
      Int.mul_le_mul_of_nonneg_right (by omega) (by have := D.hStepPos; omega)
    rw [Int.add_mul, Int.one_mul] at hMul; omega
  · -- In `loopCropNodes oc.ctx.ap oc.rRoot`: `D.hScCV.cropNodes_disjoint`.
    rcases D.hScCV.cropNodes_disjoint hIsStat bn hBnMem with ⟨hS2, si, hSl, hSiR⟩ | ⟨rawB', d, rawD, hRaw', hRawD, hDisj⟩
    · rcases hNotSlidHere with hLt2 | hNoSl
      · omega
      · exact hNoSl si (hBnSym ▸ hSl) hSiR
    · rw [hBnSym, hRaw, Option.some.injEq] at hRaw'; subst rawB'
      have hdR : d < rawB.length := (List.getElem?_eq_some_iff.mp hRawD).1
      have hAtD : rawB[d] = rawD := Option.some.inj ((List.getElem?_eq_getElem hdR).symm.trans hRawD)
      obtain ⟨rLo1, rHi1, hoi1, hEv1D⟩ := evalPureBox_bounded_getElem? hEv1 (hRawBnd hni).1 hdR
      obtain ⟨rLo2, rHi2, hoi2, hEv2D⟩ := evalPureBox_bounded_getElem? hEv2 (hRawBnd hni).1 hdR
      have hSafeD := intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))
      have hEvAt1 := (evalPureInterval_agreeOn_all hSafeD (D.envAt_eq_envRawRoot hw1)).trans (hAtD ▸ hEv1D)
      have hEvAt2 := (evalPureInterval_agreeOn_all hSafeD (D.envAt_eq_envRawRoot hw2)).trans (hAtD ▸ hEv2D)
      have hStepLe : D.iv.min + (w₂ : Int) * D.step + D.step ≤ D.iv.min + (w₁ : Int) * D.step := by
        have hM := Int.mul_le_mul_of_nonneg_right (show (w₂ : Int) + 1 ≤ (w₁ : Int) by omega) (show 0 ≤ D.step by have := D.hStepPos; omega)
        rw [Int.add_mul, Int.one_mul] at hM; omega
      have hSep := hDisj oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max D.hSimPar.foldIntEnv
        D.hStep D.hStepPos D.hLB (D.iv.min + (w₂ : Int) * D.step) (D.iv.min + (w₁ : Int) * D.step)
        rLo2 rHi2 rLo1 rHi1 hStepLe hEvAt2 hEvAt1
      have hEqD := hEqC d (by omega)
      have h1Lo := (hc1 d (some rLo1) (some rHi1) hoi1).1 rLo1 rfl
      have h2Hi := (hc2 d (some rLo2) (some rHi2) hoi2).2 rHi2 rfl; omega

/-- Disjointness at `oc.rRoot` for a buffer `u` slid at `oc.rRoot` (`w₂ < w₁`, `c₁ ∈ curB(w₁)`, `c₂ ∈ rawB(w₂)`). -/
theorem DisjCtx.slid_at_rRoot_disjoint {oc : OracleLoopCtx} (D : DisjCtx oc)
    {u : Var} {bExpr : BufferExpr} {si : SlideInfo}
    (hfb : oc.ctx.spec.findBuffer? u = some bExpr)
    (hSl : oc.ctx.fp.slideInfoOf u = some si) (hSiR : si.loopRef = oc.rRoot)
    {w₁ w₂ : Nat} (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    {rawB curB : BoxExpr} {eCur₁ eRaw₂ : List (Option Int × Option Int)} {c₁ c₂ : Coord}
    (hRaw : oc.ctx.fp.rawBoundsAt oc.rRoot u = some rawB)
    (hCur : oc.ctx.fp.curBoundsAt oc.rRoot u = some curB)
    (hEvCur1 : evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w₁) curB = .ok eCur₁)
    (hEvRaw2 : evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w₂) rawB = .ok eRaw₂)
    (hc1 : MathBuf.CoordInOptBox eCur₁ c₁) (hc2 : MathBuf.CoordInOptBox eRaw₂ c₂)
    (hEqC : ∀ d < bExpr.dims.length, c₁.getD d 0 = c₂.getD d 0) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hSlV := oc.ctx.hf.slideInfoValid hbM.1 (hbM.2.symm ▸ hSl)
  obtain ⟨rawD, curD, hRawD, hCurD, hSlDim⟩ := hSlV.slideDim_valid oc.saRoot oc.sfiRoot rawB curB
    (hSiR.symm ▸ oc.hSaRoot) (hSiR.symm ▸ oc.hSfiRoot) (by rw [hSiR, hbM.2]; exact hRaw) (by rw [hSiR, hbM.2]; exact hCur)
  obtain ⟨rawB', curB', hRaw', hCur', _, _, hRawSafe, hCurSafe, _⟩ :=
    oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt bExpr hbM.1
  rw [hbM.2, hRaw, Option.some.injEq] at hRaw'; subst rawB'
  rw [hbM.2, hCur, Option.some.injEq] at hCur'; subst curB'
  have hSafeRD := intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))
  have hSafeCD := intervalSafe_true_of_foldScope (hCurSafe curD (List.mem_of_getElem? hCurD))
  have hFPar : FoldIntEnv oc.ctx.fp (oc.ctx.spec.loops.parentOf si.loopRef) D.loopEnvRaw := hSiR.symm ▸ D.hSimPar.foldIntEnv
  obtain ⟨rLo1, rHi1, sLo1, hEvR1, hEvC1, _⟩ := hSlDim.eval_sub oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max
    hFPar D.hStep D.hStepPos D.hLB (D.iv.min + (w₁ : Int) * D.step)
  obtain ⟨pLo, pHi, _, hEvRP, _, _⟩ := hSlDim.eval_sub oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max
    hFPar D.hStep D.hStepPos D.hLB (D.iv.min + (w₁ : Int) * D.step - D.step)
  obtain ⟨rLo2, rHi2, _, hEvR2, _, _⟩ := hSlDim.eval_sub oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max
    hFPar D.hStep D.hStepPos D.hLB (D.iv.min + (w₂ : Int) * D.step)
  have hX1Gt : D.iv.min < D.iv.min + (w₁ : Int) * D.step := by
    have hM := Int.mul_le_mul_of_nonneg_right (show (1 : Int) ≤ (w₁ : Int) by omega) (show 0 ≤ D.step by have := D.hStepPos; omega)
    have := D.hStepPos; omega
  have hStepCov := hSlDim.step_cover oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max
    hFPar D.hStep D.hStepPos D.hLB (D.iv.min + (w₁ : Int) * D.step) pLo pHi rLo1 rHi1 sLo1 hX1Gt hEvRP hEvR1 hEvC1
  have hX2Le : D.iv.min + (w₂ : Int) * D.step ≤ D.iv.min + (w₁ : Int) * D.step - D.step := by
    have hM := Int.mul_le_mul_of_nonneg_right (show (w₂ : Int) + 1 ≤ (w₁ : Int) by omega) (show 0 ≤ D.step by have := D.hStepPos; omega)
    rw [Int.add_mul, Int.one_mul] at hM; omega
  have hMono := (hSlDim.raw_mono oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max
    hFPar D.hStep D.hStepPos D.hLB _ _ rLo2 rHi2 pLo pHi hX2Le hEvR2 hEvRP).2
  obtain ⟨oi1, hoi1, hEv1D⟩ := (evalPureBox_getElem?_ok hEvCur1).2 si.dim curD hCurD
  obtain ⟨oi2, hoi2, hEv2D⟩ := (evalPureBox_getElem?_ok hEvRaw2).2 si.dim rawD hRawD
  have hEq1 : oi1 = (some sLo1, some rHi1) :=
    Except.ok.inj (hEv1D.symm.trans ((evalPureInterval_agreeOn_all hSafeCD (D.envAt_eq_envRawRoot hw1)).symm.trans hEvC1))
  have hEq2 : oi2 = (some rLo2, some rHi2) :=
    Except.ok.inj (hEv2D.symm.trans ((evalPureInterval_agreeOn_all hSafeRD (D.envAt_eq_envRawRoot hw2)).symm.trans hEvR2))
  subst hEq1; subst hEq2
  have hc1D := (hc1 si.dim (some sLo1) (some rHi1) hoi1).1 sLo1 rfl
  have hc2D := (hc2 si.dim (some rLo2) (some rHi2) hoi2).2 rHi2 rfl
  have hEqD := hEqC si.dim hSlV.dim_lt
  omega

/-- Extract `outputSlice` coordinate matching in `sanEnv` for a backward alias edge `(c, p, tr)`. -/
theorem bwd_edge_outputSlice {ctx : SimCtx} {c p : Var} {tr : AliasTransform} {eF : Coord → Coord}
    {ch pa : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput} {coord : Coord}
    (hE : EdgeMapRel ctx c p tr eF)
    (hChF : ctx.ap.findNode? c = some ch) (hPaF : ctx.ap.findNode? p = some pa)
    (hSfF : ctx.ap.findSanFunc? tr.copyFunc = some sf)
    (hOuts : sf.orig.outputs = [o]) (hSinpAt : sf.inputs[tr.inputIdx]? = some sinp)
    (hBwd : tr.isForward = false) :
    ∀ d e, sinp.outputSlice[d]? = some (some e) →
      evalPureInt ctx.opEnv.exprFns ctx.sanEnv e = .ok ((eF coord).getD d 0) := by
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
  have ep := (ctx.hal.edges_valid c p tr hMem).props hChF hPaF hSfF hOuts hSinpAt
  obtain ⟨pa', _, sliceVals, hPaF', _, hSlM, hFEq⟩ := hE.2
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  intro d e hde
  cases hEt : tr.emitKind with
  | sliceView slices =>
    have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEt] at hEkV
    have hSlEq : tr.outputSlice = sinp.outputSlice := ep.bwd_outputSlice_eq hBwd
    obtain ⟨hLenSl, hAllSl⟩ := mapM_except_eq_ok_iff.mp hSlM
    have hdLt : d < sliceVals.length := by have := (List.getElem?_eq_some_iff.mp hde).1; rw [← hSlEq] at this; omega
    have hIt := hAllSl d (some e) sliceVals[d] (hSlEq.symm ▸ hde) (List.getElem?_eq_getElem hdLt)
    cases hEv : evalPureInt ctx.opEnv.exprFns ctx.sanEnv e with
    | error _ => simp [hEv, Except.map] at hIt
    | ok v =>
      simp only [hEv, Except.map, Except.ok.injEq] at hIt
      have hdRank : d < pa.expr.dims.length := by
        have := (List.getElem?_eq_some_iff.mp hde).1; have := hEkV.slices_len_le; rw [hEkV.slices_eq] at this; omega
      rw [hFEq coord, evalEdgeMap_sliceView_matches_slice hEt coord d v hdRank (by rw [List.getElem?_eq_getElem hdLt, ← hIt])]
  | cropOnly _ | transposeView _ _ | shiftedMakeBuffer _ _ =>
    have hAllN := ep.bwd_noSlice_unless_sliceView hBwd (fun _ h => by rw [hEt] at h; cases h)
    have := List.all_eq_true.mp hAllN (some e) (List.mem_of_getElem? hde); cases this

private theorem mapChildBoxToParent_go_eval_ok {exprFns : PureExprEnv} {env : Env}
    {rawC : BoxExpr} {eC : List (Option Int × Option Int)}
    (hEvC : evalPureBox exprFns env rawC = .ok eC) :
    ∀ (k ci : Nat) (ss : List (Option Expr)),
      (∀ s? ∈ ss, ∀ e, s? = some e → ∃ v, evalPureInt exprFns env e = .ok v) →
      ci + (k - ss.countP Option.isSome) ≤ rawC.length → ss.length ≤ k →
      ∀ iv ∈ mapChildBoxToParent.go rawC k ss ci, ∃ oi, evalPureInterval exprFns env iv = .ok oi
  | 0, _, _, _, _, _, _, h => by simp [mapChildBoxToParent.go] at h
  | m + 1, ci, ss, hSS, hCi, hLen, iv', hM => by
    have hChild : ∀ j < rawC.length, ∃ oi, evalPureInterval exprFns env (rawC.getD j IntervalExpr.all) = .ok oi := fun j hj => by
      obtain ⟨oi, _, hEv⟩ := (evalPureBox_getElem?_ok hEvC).2 j rawC[j] (List.getElem?_eq_getElem hj)
      exact ⟨oi, by simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using hEv⟩
    cases ss with
    | nil =>
      rcases List.mem_cons.mp hM with rfl | h'
      · exact hChild ci (by simp at hCi; omega)
      · exact mapChildBoxToParent_go_eval_ok hEvC m (ci + 1) [] (by simp) (by simp at hCi ⊢; omega) (by simp) iv' h'
    | cons s? sr =>
      cases s? with
      | some se =>
        rcases List.mem_cons.mp hM with rfl | h'
        · obtain ⟨v, hv⟩ := hSS _ List.mem_cons_self se rfl
          exact ⟨(some v, some v), by simp [IntervalExpr.point, evalPureInterval, hv, Except.map, bind, Except.bind]⟩
        · exact mapChildBoxToParent_go_eval_ok hEvC m ci sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx))
            (by simp at hCi; omega) (by simp at hLen; omega) iv' h'
      | none =>
        have := List.countP_le_length (p := Option.isSome) (l := sr)
        rcases List.mem_cons.mp hM with rfl | h'
        · exact hChild ci (by simp at hCi hLen; omega)
        · exact mapChildBoxToParent_go_eval_ok hEvC m (ci + 1) sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx))
            (by simp at hCi hLen; omega) (by simp at hLen; omega) iv' h'

/-- Extract `outputCrop` containment in `sanEnv` for a coordinate mapped through a backward unpadded
    alias edge `(c, p, tr)` at `p.storeAt`. -/
theorem bwd_edge_outputCrop {ctx : SimCtx} {env : Env}
    {c p : Var} {tr : AliasTransform} {eF : Coord → Coord}
    {ch pa : BufferNode} {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput}
    {rawC : BoxExpr} {eC : List (Option Int × Option Int)} {coord : Coord}
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    (hE : EdgeMapRel ctx c p tr eF)
    (hChF : ctx.ap.findNode? c = some ch) (hPaF : ctx.ap.findNode? p = some pa)
    (hSfF : ctx.ap.findSanFunc? tr.copyFunc = some sf)
    (hOuts : sf.orig.outputs = [o]) (hSinpAt : sf.inputs[tr.inputIdx]? = some sinp)
    (hBwd : tr.isForward = false) (hUnp : tr.isPadded = false)
    (hMut : IsMutableRoot ctx c) (hParStLt : pa.storeAt < ctx.spec.loops.size)
    (hRawC : ctx.fp.rawBoundsAt pa.storeAt c = some rawC)
    (hEvC : evalPureBox ctx.opEnv.exprFns env rawC = .ok eC)
    (hcC : MathBuf.CoordInOptBox eC coord) :
    ∃ eOC, evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.outputCrop = .ok eOC ∧
      MathBuf.CoordInOptBox eOC (eF coord) := by
  have hv := ctx.ha.resolved_valid
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
  have ep := (ctx.hal.edges_valid c p tr hMem).props hChF hPaF hSfF hOuts hSinpAt
  obtain ⟨pa', offVals, sliceVals, hPaF', hOffM, hSlM, hFEq⟩ := hE.2
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  have hChB := findNode?_basic ctx.hf hChF
  have hPaB := findNode?_basic ctx.hf hPaF
  have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
  have hIdxO : tr.inputIdx < sf.orig.inputs.length := by
    have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxO)
  obtain ⟨eOC, hEvOC⟩ := (ctx.hAliasCropChecks c p tr hMem sf sinp hSfF hSinpAt).1 hBwd hUnp
  refine ⟨eOC, hEvOC, ?_⟩
  cases hEmp : sinp.outputCrop.isEmpty with
  | true =>
    have hNil : sinp.outputCrop = [] := List.isEmpty_iff.mp hEmp
    rw [hNil] at hEvOC; simp only [evalPureBox, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hEvOC
    subst eOC; intro d _ _ hd; simp at hd
  | false =>
    have hMutP : IsMutableRoot ctx p := (isMutableRoot_of_chain (.step hE (.refl p))).mp hMut
    have hfbP : ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    obtain ⟨_, _, hMR⟩ := mutRootProps_of_buf ep (by rw [hfbP]; rfl) hMutP
    obtain ⟨parOrig, _, hParOrig, _, _, _, _, _, _⟩ := ctx.hf.bounds_complete pa.storeAt hParStLt pa.expr hPaB.expr_mem
    have hSubOC := (hMR.boundsProps rawC parOrig hRawC (hPaB.expr_sym_eq ▸ hParOrig)).bwd_outputCrop_sub hBwd hUnp hEmp
    have hEvOCEnv : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok eOC :=
      (evalPureBox_agreeOn_scope hInpP.outputCrop_safe hAg0).trans hEvOC
    obtain ⟨rawC', _, hRawC', _, hRawCLen, _, hRawCSafe, _, _⟩ := ctx.hf.bounds_complete pa.storeAt hParStLt ch.expr hChB.expr_mem
    rw [hChB.expr_sym_eq, hRawC, Option.some.injEq] at hRawC'; subst rawC'
    have hOffEnv : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns env) = .ok offVals := by
      have hEq : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns env) = tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) := by
        have hAll := ep.offsets_safe; generalize tr.offsets = xs at hAll ⊢
        induction xs with | nil => rfl | cons x xr ih =>
          rw [List.mapM_cons, List.mapM_cons, evalPureInt_agreeOn_scope (hAll x List.mem_cons_self) hAg0,
            ih (fun y hy => hAll y (List.mem_cons_of_mem _ hy))]
      rw [hEq, hOffM]
    have hSlEnv : (tr.outputSlice.mapM fun s? => match s? with
        | none => (.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt ctx.opEnv.exprFns env e).map some) = .ok sliceVals := by
      have hEq : (tr.outputSlice.mapM fun s? => match s? with
          | none => (.ok none : Except EvalError (Option Int))
          | some e => (evalPureInt ctx.opEnv.exprFns env e).map some) =
          (tr.outputSlice.mapM fun s? => match s? with
            | none => (.ok none : Except EvalError (Option Int))
            | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) := by
        have hAll := ep.outputSlice_safe; generalize tr.outputSlice = xs at hAll ⊢
        induction xs with | nil => rfl | cons x xr ih =>
          rw [List.mapM_cons, List.mapM_cons]
          cases x with
          | none => rw [ih (fun y hy => hAll y (List.mem_cons_of_mem _ hy))]
          | some e =>
            dsimp only; rw [evalPureInt_agreeOn_scope (hAll _ List.mem_cons_self e rfl) hAg0,
              ih (fun y hy => hAll y (List.mem_cons_of_mem _ hy))]
      exact hEq.trans hSlM
    have hEkV := ep.emitKind_valid
    have hEkMap : match tr.emitKind with
        | .cropOnly _ => pa.expr.dims.length ≤ rawC.length
        | .sliceView sl => sl = tr.outputSlice ∧ sl.length ≤ pa.expr.dims.length ∧ pa.expr.dims.length ≤ rawC.length + sl.countP Option.isSome
        | .transposeView perm _ => ∀ pd < pa.expr.dims.length, ∀ cd, (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < rawC.length
        | .shiftedMakeBuffer offs _ => offs = tr.offsets ∧ pa.expr.dims.length ≤ rawC.length ∧
            pa.expr.dims.length ≤ tr.offsets.length ∧ ∀ off ∈ tr.offsets, isPureExpr off = true := by
      cases hEt : tr.emitKind with
      | cropOnly _ => simp only [AliasEdgeEmitKindValid, hEt] at hEkV; rw [hRawCLen, hEkV.rank_eq]
      | sliceView _ =>
        simp only [AliasEdgeEmitKindValid, hEt] at hEkV; have := hEkV.rank_add
        exact ⟨hEkV.slices_eq.trans (ep.bwd_outputSlice_eq hEkV.isBackward).symm, hEkV.slices_len_le, by rw [hRawCLen]; omega⟩
      | transposeView perm _ =>
        simp only [AliasEdgeEmitKindValid, hEt] at hEkV; intro _ _ cd hF
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
        have : j < perm.length := by simpa using hj
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj
        have := (isBijectivePerm_props hEkV.bijective).1; rw [hRawCLen]; omega
      | shiftedMakeBuffer _ _ =>
        simp only [AliasEdgeEmitKindValid, hEt] at hEkV
        exact ⟨hEkV.offs_eq, by rw [hRawCLen, hEkV.rank_eq], by rw [ep.offsets_len, hEkV.rank_eq], fun off hoff => (ep.offsets_safe off hoff).1⟩
    obtain ⟨eMapped, hEvMap⟩ : ∃ eMapped, evalPureBox ctx.opEnv.exprFns env (mapChildBoxToParent tr rawC pa.expr.dims.length) = .ok eMapped := by
      cases hEt : tr.emitKind with
      | cropOnly _ | transposeView _ _ =>
        exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h) (by simpa [hEt] using hEkMap) hEvC hOffEnv
      | shiftedMakeBuffer _ _ =>
        exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h)
          (by simp only [hEt] at hEkMap ⊢; exact ⟨hEkMap.2.1, hEkMap.1, hEkMap.2.2⟩) hEvC hOffEnv
      | sliceView sl =>
        simp only [hEt] at hEkMap; unfold mapChildBoxToParent; simp only [hEt]
        apply evalPureBox_of_getElem?_ok; intro _ iv hd
        refine mapChildBoxToParent_go_eval_ok hEvC pa.expr.dims.length 0 sl ?_ (by omega) hEkMap.2.1 iv (List.mem_of_getElem? hd)
        intro _ hs? e he; subst he; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs?
        obtain ⟨hLenSE, hAllSE⟩ := mapM_except_eq_ok_iff.mp hSlEnv
        have hkV : k < sliceVals.length := by rw [← hEkMap.1] at hLenSE; omega
        have hIt := hAllSE k (some e) sliceVals[k] (by rw [← hEkMap.1, List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkV)
        cases hEv : evalPureInt ctx.opEnv.exprFns env e with | error _ => simp [hEv, Except.map] at hIt | ok v => exact ⟨v, rfl⟩
    have hMapSafe : BoxSafe (fun _ => True) (mapChildBoxToParent tr rawC pa.expr.dims.length) :=
      mapChildBoxToParent_safe (boxSafe_true_of_foldScope hRawCSafe)
        (fun off hoff => exprSafe_mono (fun _ _ => trivial) (ep.offsets_safe off hoff))
        (fun s? hs? e he => exprSafe_mono (fun _ _ => trivial) (ep.outputSlice_safe s? hs? e he))
        (by cases hEt : tr.emitKind <;> simp only [hEt] at hEkMap ⊢ <;> exact hEkMap.1)
    rw [hFEq coord]
    exact proveBoxSubset_boxEvalCovers_any hMapSafe (boxSafe_to_true hInpP.outputCrop_safe) hSubOC eMapped eOC
      hEvMap hEvOCEnv _ (mapChildBoxToParent_eval hEvC hEvMap hOffEnv hSlEnv hEkMap hcC)

/-- Multi-input copy-edge separation: if `(c₁, lca, tr₁)` is a backward unpadded alias edge of `sf = prod(lca)`
    and `j ≠ tr₁.inputIdx` is any other input edge of `sf` whose (`outputSlice`, `outputCrop`) holds at `cP`
    matching `eF₁ coord₁` on `< lca.dims.length`, then `False`. -/
theorem multiInput_bwd_contra {ctx : SimCtx} {env₁ : Env}
    {c₁ lca : Var} {tr₁ : AliasTransform} {eF₁ : Coord → Coord}
    {ch₁ pa : BufferNode} {sf : SanitizedFunc} {sinp₁ sinpJ : SanitizedFuncInput} {o : FuncOutput}
    {rawC₁ : BoxExpr} {eC₁ : List (Option Int × Option Int)} {coord₁ cP : Coord} {j : Nat}
    {eOCJ : List (Option Int × Option Int)}
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env₁ v = ctx.sanEnv v)
    (hE₁ : EdgeMapRel ctx c₁ lca tr₁ eF₁)
    (hChF : ctx.ap.findNode? c₁ = some ch₁) (hPaF : ctx.ap.findNode? lca = some pa)
    (hSfF : ctx.ap.findSanFunc? tr₁.copyFunc = some sf)
    (hOuts : sf.orig.outputs = [o]) (hSinp1 : sf.inputs[tr₁.inputIdx]? = some sinp₁)
    (hSinpJ : sf.inputs[j]? = some sinpJ) (hjNe : j ≠ tr₁.inputIdx)
    (hBwd : tr₁.isForward = false) (hUnp : tr₁.isPadded = false)
    (hMut : IsMutableRoot ctx c₁) (hParStLt : pa.storeAt < ctx.spec.loops.size)
    (hRawC₁ : ctx.fp.rawBoundsAt pa.storeAt c₁ = some rawC₁)
    (hEvC₁ : evalPureBox ctx.opEnv.exprFns env₁ rawC₁ = .ok eC₁)
    (hcC₁ : MathBuf.CoordInOptBox eC₁ coord₁)
    (hSlJ : ∀ d e, sinpJ.outputSlice[d]? = some (some e) → evalPureInt ctx.opEnv.exprFns ctx.sanEnv e = .ok (cP.getD d 0))
    (hEvOCJ : evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinpJ.outputCrop = .ok eOCJ)
    (hcOCJ : MathBuf.CoordInOptBox eOCJ cP)
    (hEqP : ∀ d < pa.expr.dims.length, (eF₁ coord₁).getD d 0 = cP.getD d 0) : False := by
  have hv := ctx.ha.resolved_valid
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE₁.1
  have ep := (ctx.hal.edges_valid c₁ lca tr₁ hMem).props hChF hPaF hSfF hOuts hSinp1
  have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
  have hIdx1Lt := (List.getElem?_eq_some_iff.mp hSinp1).1
  have hjLt := (List.getElem?_eq_some_iff.mp hSinpJ).1
  have hIsMulti : tr₁.isMultiInput = true := by rw [ep.unpadded_isMulti hUnp]; exact decide_eq_true (by omega)
  have hPaB := findNode?_basic ctx.hf hPaF
  have hfbP : ctx.spec.findBuffer? lca = some pa.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
  have hMutP : IsMutableRoot ctx lca := (isMutableRoot_of_chain (.step hE₁ (.refl lca))).mp hMut
  obtain ⟨_, _, hMR⟩ := mutRootProps_of_buf ep (by rw [hfbP]; rfl) hMutP
  obtain ⟨parOrig, _, hParOrig, _, _, _, _, _, _⟩ := ctx.hf.bounds_complete pa.storeAt hParStLt pa.expr hPaB.expr_mem
  have hMSafe := (hMR.boundsProps rawC₁ parOrig hRawC₁ (hPaB.expr_sym_eq ▸ hParOrig)).multiInput_safe hIsMulti |>.2.2
  unfold multiInputSliceSafe at hMSafe; rw [hSinp1] at hMSafe; dsimp only at hMSafe; simp_bool at hMSafe
  have hDisjAll := List.all_eq_true.mp hMSafe.1.1 (sinpJ, j)
    (List.mem_iff_getElem.mpr ⟨j, by simp [hjLt], by simp only [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq, and_true]; exact (List.getElem?_eq_some_iff.mp hSinpJ).2⟩)
  simp_bool at hDisjAll
  have hDisj := hDisjAll.resolve_left hjNe
  have hSl1 := bwd_edge_outputSlice (coord := coord₁) hE₁ hChF hPaF hSfF hOuts hSinp1 hBwd
  obtain ⟨eOC1, hEvOC1, hcOC1⟩ := bwd_edge_outputCrop hAg0 hE₁ hChF hPaF hSfF hOuts hSinp1 hBwd hUnp hMut hParStLt hRawC₁ hEvC₁ hcC₁
  have hIdx1O : tr₁.inputIdx < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
  have hjO : j < sf.orig.inputs.length := by have := hSfP.inputs_len; omega
  have hInp1P := hSfP.inputProps tr₁.inputIdx sinp₁ sf.orig.inputs[tr₁.inputIdx] hSinp1 (List.getElem?_eq_getElem hIdx1O)
  have hInpJP := hSfP.inputProps j sinpJ sf.orig.inputs[j] hSinpJ (List.getElem?_eq_getElem hjO)
  obtain ⟨bo, hfbo, _, _, _, hInOutV⟩ := hv.funcs_outputs_valid sf.orig hSfP.orig_mem o (by simp [hOuts])
  have hboEq : bo = pa.expr := Option.some.inj ((ep.bwd_out_buf hBwd ▸ hfbo).symm.trans hfbP)
  subst hboEq
  have hOC1Len : sinp₁.outputCrop.length ≤ pa.expr.dims.length :=
    hInp1P.outputCrop_len ▸ (hInOutV sf.orig.inputs[tr₁.inputIdx] (List.getElem_mem hIdx1O)).1
  have hOS1Len : sinp₁.outputSlice.length ≤ pa.expr.dims.length :=
    hInp1P.outputSlice_len ▸ (hInOutV sf.orig.inputs[tr₁.inputIdx] (List.getElem_mem hIdx1O)).2.1
  have hSl1CP : ∀ d e, sinp₁.outputSlice[d]? = some (some e) →
      evalPureInt ctx.opEnv.exprFns ctx.sanEnv e = .ok (cP.getD d 0) := fun d e hde => by
    have hdLt : d < pa.expr.dims.length := by have := (List.getElem?_eq_some_iff.mp hde).1; omega
    rw [← hEqP d hdLt]; exact hSl1 d e hde
  have hcOC1CP : MathBuf.CoordInOptBox eOC1 cP := fun d lo? hi? hd => by
    have hdLt : d < pa.expr.dims.length := by
      have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_eq_ok_iff.mp hEvOC1).1; omega
    rw [← hEqP d hdLt]; exact hcOC1 d lo? hi? hd
  have hOptSafe : ∀ (xs : List (Option Expr)),
      isPureExprOptList xs = true → exprHasNoBufFieldOptList xs = true →
      ∀ s? ∈ xs, ∀ e, s? = some e → ExprSafe (fun _ => True) e := by
    intro xs; induction xs with
    | nil => intro _ _ _ h; cases h
    | cons s? sr ih =>
      intro h1 h2 x hx e he; subst he
      cases s? with
      | none =>
        rcases List.mem_cons.mp hx with h | h
        · cases h
        · exact ih h1 h2 _ h e rfl
      | some e0 =>
        simp only [isPureExprOptList, exprHasNoBufFieldOptList, Bool.and_eq_true] at h1 h2
        rcases List.mem_cons.mp hx with h | h
        · injection h with h; subst h; exact ⟨h1.1, h2.1, fun _ _ => trivial⟩
        · exact ih h1.2 h2.2 _ h e rfl
  exact copyEdgesDisjoint_sound (boxSafe_to_true hInp1P.outputCrop_safe) (boxSafe_to_true hInpJP.outputCrop_safe)
    (hOptSafe _ hInp1P.outputSlice_safe.1 hInp1P.outputSlice_safe.2.1)
    (hOptSafe _ hInpJP.outputSlice_safe.1 hInpJP.outputSlice_safe.2.1)
    hDisj hSl1CP hSlJ hEvOC1 hEvOCJ hcOC1CP hcOCJ

end Slinky.Builder
