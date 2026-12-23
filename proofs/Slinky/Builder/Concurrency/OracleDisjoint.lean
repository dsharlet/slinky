/-
Main disjointness proof (`outerAccess_disjoint`) for the concurrent swap oracle:
1. Root coordinate equality and Mode-2 folded ring-buffer separation (`DisjCtx.root_coord_eq`).
2. LCA case handlers (`lca_caseA_boundary_contra`, `lca_write_vs_bwd_child_contra`,
   `lca_write_vs_self_or_fwd_contra`, `lca_bwd_write_branch_contra`).
3. Top-level outer heap-access disjointness (`DisjCtx.outerAccess_disjoint`).
-/

module

public import Slinky.Builder.Concurrency.OracleDisjointTree

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Root Coordinate Equality & Mode-2 Folded Ring-Buffer Separation -/

/-- Extract `tr.isForward = false` from the first edge of a non-empty `ChainAllBwd` without dependent elimination. -/
private theorem chainAllBwd_first_bwd {ctx : SimCtx} {u p r : Var} {tr : AliasTransform}
    {eF rF : Coord → Coord} (hE : EdgeMapRel ctx u p tr eF) (hRest : ChainMapRel ctx p r rF)
    (hBwd : ChainAllBwd ctx (.step hE hRest)) : tr.isForward = false := by
  have hAux : ∀ {a b : Var} {f : Coord → Coord} {hC : ChainMapRel ctx a b f},
      ChainAllBwd ctx hC → ∀ {q trQ}, ctx.al.forest.parentOf? a = some (q, trQ) → a ≠ b → trQ.isForward = false := by
    intro a b f hC hB; induction hB with
    | refl _ => intro _ _ _ hNe; exact absurd rfl hNe
    | @step v p' _ tr' _ _ hE' _ hB' _ =>
      intro q trQ hPar _; rcases Prod.mk.inj (Option.some.inj (hE'.1.symm.trans hPar)) with ⟨rfl, rfl⟩; exact hB'
  have hNe : u ≠ r := fun h => by
    subst h; have := (ctx.hal.acyclic u p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)).1
    have := chainMapRel_depth_le hRest; omega
  exact hAux hBwd hE.1 hNe

/-- If `hasAnyFoldOrSlide fp rootSym = true` and `acc` writes `acc.bufSym` with
    `findRoot acc.bufSym = rootSym`, then `acc.bufSym = rootSym`. -/
theorem written_eq_root_of_foldOrSlide {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hNotSerial : oc.ctx.fp.isStaticSerialLoop oc.rRoot = false)
    (acc : OuterAccessSpec oc w envRawRoot idOpt key hRef) (hW : acc.isWrite = true)
    (hRootSt : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt (oc.ctx.al.forest.findRoot acc.bufSym))
      (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hFS : hasAnyFoldOrSlide oc.ctx.fp (oc.ctx.al.forest.findRoot acc.bufSym) = true) :
    acc.bufSym = oc.ctx.al.forest.findRoot acc.bufSym := by
  cases hPar : oc.ctx.al.forest.parentOf? acc.bufSym with
  | none => exact (findRoot_of_parentOf?_none hPar).symm
  | some pt =>
    rcases pt with ⟨p, tr⟩
    exfalso
    have hBwd := written_buf_no_fwd_edge hNotSerial acc hW hRootSt hPar
    have hMut := written_buf_isMutableRoot acc hW
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hPar
    obtain ⟨_, pa, _, _, _, _, hPaF, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid acc.bufSym p tr hMem).unpack
    have hPaB := findNode?_basic oc.ctx.hf hPaF
    have hfbP : oc.ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff oc.ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    have hRootEq : oc.ctx.al.forest.findRoot acc.bufSym = oc.ctx.al.forest.findRoot p :=
      (oc.ctx.hal.acyclic acc.bufSym p tr hMem).2
    have hMutP : IsMutableRoot oc.ctx p := by simp only [IsMutableRoot, ← hRootEq]; exact hMut
    obtain ⟨_, _, hMR⟩ := mutRootProps_of_buf ep (by rw [hfbP]; rfl) hMutP
    have hFwd := hMR.foldOrSlide_forward (.inl (hRootEq ▸ hFS))
    rw [hBwd] at hFwd; cases hFwd

/-- If `hasAnyFoldOrSlide fp rootSym = true`, then every edge along a mutable chain to `rootSym` is forward. -/
theorem chain_all_fwd_of_root_foldOrSlide {ctx : SimCtx} {u rootSym : Var} {g : Coord → Coord}
    (hCh : ChainMapRel ctx u rootSym g) (hMut : IsMutableRoot ctx u)
    (hFS : hasAnyFoldOrSlide ctx.fp rootSym = true)
    (hRoot : ctx.al.forest.findRoot u = rootSym) :
    ChainAllFwd ctx hCh := by
  induction hCh with
  | refl _ => exact .refl _
  | @step v p r tr _ _ hE hRest ih =>
    have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨_, pa, _, _, _, _, hPaF, _, _, _, ep⟩ := (ctx.hal.edges_valid v p tr hMem).unpack
    have hPaB := findNode?_basic ctx.hf hPaF
    have hfbP : ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    have hRootP : ctx.al.forest.findRoot p = r := (ctx.hal.acyclic v p tr hMem).2.symm.trans hRoot
    have hMutP : IsMutableRoot ctx p := by simp only [IsMutableRoot, hRootP, ← hRoot]; exact hMut
    obtain ⟨_, _, hMR⟩ := mutRootProps_of_buf ep (by rw [hfbP]; rfl) hMutP
    exact .step (hE := hE) (hMR.foldOrSlide_forward (.inl (hRootP ▸ hFS))) (ih hMutP hFS hRootP)

/-- Helper: characterize any access `acc` in a folded/slid mutable root tree (`rb.sym`) as either
    a direct write to `rb.sym` by `prodR` or a read via an all-forward unpadded chain from `prodR`. -/
private theorem DisjCtx.foldOrSlide_acc_classify {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    {rb : BufferExpr} {prodR : Func}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    (hR : oc.ctx.al.forest.findRoot acc.bufSym = rb.sym)
    (hM : IsMutableRoot oc.ctx acc.bufSym)
    (hfb : oc.ctx.spec.findBuffer? rb.sym = some rb)
    (hRootSt : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt rb.sym) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hFS : hasAnyFoldOrSlide oc.ctx.fp rb.sym = true)
    (hProdR : oc.ctx.spec.findProducer? rb.sym = some prodR)
    (hProdRInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodR.id)) :
    (acc.isWrite = true → acc.bufSym = rb.sym ∧ acc.sf.orig = prodR ∧ ∀ c, acc.toRootF c = c) ∧
    (acc.isWrite = false →
      ∃ (hCh : ChainMapRel oc.ctx acc.bufSym rb.sym acc.toRootF),
        ChainAllFwd oc.ctx hCh ∧ FuncDepPath oc.ctx.spec prodR acc.sf.orig ∧
        ChainEdgesInRoot oc hCh ∧ ChainAllFwdUnpInRoot oc hCh ∧
        ∃ prod0, oc.ctx.spec.findProducer? acc.bufSym = some prod0 ∧
          oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prod0.id)) := by
  have hv := oc.ctx.ha.resolved_valid
  have hProdRM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdR).1
  have hSfP := oc.ctx.ha.sanFuncs_props acc.sf acc.hSfMem
  constructor
  · intro hW
    have hEq := (written_eq_root_of_foldOrSlide D.hNotSerial acc hW (hR ▸ hRootSt) (hR ▸ hFS)).trans hR
    obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc.hWriteProps hW
    have hP : oc.ctx.spec.findProducer? rb.sym = some acc.sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, hoM, hoEq.trans hEq⟩
    have hChR : ChainMapRel oc.ctx rb.sym rb.sym acc.toRootF := by
      have h := hR ▸ acc.hChain; rwa [hEq] at h
    exact ⟨hEq, Option.some.inj (hP.symm.trans hProdR), fun c => chainMapRel_unique hChR (.refl rb.sym) c⟩
  · intro hRead
    have hCh : ChainMapRel oc.ctx acc.bufSym rb.sym acc.toRootF := hR ▸ acc.hChain
    have hAllF := chain_all_fwd_of_root_foldOrSlide hCh hM hFS hR
    obtain ⟨fU, hProdU, hDepRU, hInR⟩ := fwd_chain_dep_and_inRoot hAllF hProdR
    have hfUM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU).1
    obtain ⟨⟨inp, hInM, hInEq⟩, _⟩ := acc.hReadProps hRead
    have hDepUEnd : FuncDepPath oc.ctx.spec fU acc.sf.orig :=
      .step hfUM hSfP.orig_mem ⟨inp, hInM, hInEq ▸ hProdU⟩ (.refl _ hSfP.orig_mem)
    have hTopUnp : ∀ c0 tr0, (c0, rb.sym, tr0) ∈ oc.ctx.al.forest.parentOf → tr0.isForward = true → tr0.isPadded = false := by
      intro c0 tr0 hMem0 _
      obtain ⟨_, _, _, _, _, _, _, _, _, _, ep0⟩ := (oc.ctx.hal.edges_valid c0 rb.sym tr0 hMem0).unpack
      obtain ⟨_, _, hMR0⟩ := mutRootProps_of_buf ep0 (by rw [hfb]; rfl) ((isMutableRoot_of_chain hCh).mp hM)
      exact hMR0.foldOrSlide_unpadded (.inr hFS)
    obtain ⟨hEInR, hUnpInR⟩ := hInR acc.sf.orig hSfP.orig_mem hDepUEnd hProdRInRoot (acc.hComp.symm ▸ acc.hAncRoot)
    have hProdUR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fU.id) :=
      scope_dag_convex hv oc.hRootLt hProdRM hfUM hSfP.orig_mem hDepRU hDepUEnd hProdRInRoot (acc.hComp.symm ▸ acc.hAncRoot)
    exact ⟨hCh, hAllF, funcDepPath_trans hDepRU hDepUEnd, hEInR, hUnpInR hTopUnp, fU, hProdU, hProdUR⟩

/-- Folded-dimension case `oc.rRoot ≤ fi.loopRef`: impossible in Mode 1, contradicts `folded_ring_sep` in Mode 2. -/
private theorem DisjCtx.folded_dim_in_rRoot_contra {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    (hWrite : acc₁.isWrite = true ∨ acc₂.isWrite = true)
    (hMode2 : ∀ ps, oc.pipe? = some ps → w₁ - w₂ < ps.S ∧
      ∀ t₁ t₂, acc₁.tag? = some t₁ → acc₂.tag? = some t₂ → t₁.s < t₂.s)
    {rb : BufferExpr} {prodR : Func} {d : Nat} {fi : DimFoldInfo}
    (hRoot1 : oc.ctx.al.forest.findRoot acc₁.bufSym = rb.sym)
    (hRoot2 : oc.ctx.al.forest.findRoot acc₂.bufSym = rb.sym)
    (hfb : oc.ctx.spec.findBuffer? rb.sym = some rb) (hInt : IsInternalBuf oc.ctx.spec rb)
    (hRootSt : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt rb.sym) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hFS : hasAnyFoldOrSlide oc.ctx.fp rb.sym = true)
    (hProdR : oc.ctx.spec.findProducer? rb.sym = some prodR)
    (hProdRInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodR.id))
    (hMut1 : IsMutableRoot oc.ctx acc₁.bufSym) (hMut2 : IsMutableRoot oc.ctx acc₂.bufSym)
    (hFi : oc.ctx.fp.dimFoldAt rb.sym d = some fi) (hdLt : d < rb.dims.length)
    (hFiInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot fi.loopRef)
    (hModEq : slinkyMod ((acc₁.toRootF acc₁.coord).getD d 0) fi.factor =
      slinkyMod ((acc₂.toRootF acc₂.coord).getD d 0) fi.factor) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hProdRM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdR).1
  have hIsStat : isStaticSerial D.sciRoot.effectiveMaxWorkers = false := by
    have hNS := D.hNotSerial; unfold FoldedPipeline.isStaticSerialLoop FoldedPipeline.effectiveMaxWorkersAt at hNS
    rw [D.hSciRoot] at hNS; exact hNS
  rcases mem_loopCrops_or_cropNodes D hfb hProdR hRootSt hProdRInRoot with ⟨dim, hDim⟩ | ⟨bn, hBnMem, hBnSym⟩
  · exact D.hScCV.crops_noFold hIsStat rb.sym dim hDim d fi hFi hFiInRoot
  · have hNoDesc := D.hScCV.cropNodes_noDescFold hIsStat bn hBnMem d fi (hBnSym.symm ▸ hFi)
    rcases D.hMode with ⟨_, hDP, _, _⟩ | ⟨ps, hPipe, hDPF, hS2, hSEq⟩
    · exact hNoDesc.1 hDP hFiInRoot
    · have hFiEqRoot : fi.loopRef = oc.rRoot := (hNoDesc.2 hDPF).resolve_right (fun h => h hFiInRoot)
      obtain ⟨hDiffLt, hStageLt⟩ := hMode2 ps hPipe
      obtain ⟨t1, ht1⟩ := Option.isSome_iff_exists.mp (acc₁.hTagF.1 (by simp [hPipe]))
      obtain ⟨t2, ht2⟩ := Option.isSome_iff_exists.mp (acc₂.hTagF.1 (by simp [hPipe]))
      have hTopLt : t1.topIdx < t2.topIdx :=
        mode2_stage_idx_lt (hStageLt t1 t2 ht1 ht2) ((Option.some.inj (t2.hPipe.symm.trans hPipe)) ▸ t2.hs)
          ((Option.some.inj (t1.hPipe.symm.trans hPipe)) ▸ t1.hRange)
          ((Option.some.inj (t2.hPipe.symm.trans hPipe)) ▸ t2.hRange)
      have hM1 := acc₁.hTagF.2 t1 ht1; have hM2 := acc₂.hTagF.2 t2 ht2
      have hAcc2Read : acc₂.isWrite = false := by
        cases hW2 : acc₂.isWrite with
        | false => rfl
        | true =>
          exfalso
          obtain ⟨_, hSf2Eq, _⟩ := (D.foldOrSlide_acc_classify acc₂ hRoot2 hMut2 hfb hRootSt hFS hProdR hProdRInRoot).1 hW2
          cases hW1 : acc₁.isWrite with
          | true =>
            obtain ⟨_, hSf1Eq, _⟩ := (D.foldOrSlide_acc_classify acc₁ hRoot1 hMut1 hfb hRootSt hFS hProdR hProdRInRoot).1 hW1
            have := stageTagMatchesFunc_unique_topIdx acc₁.hrLt hM1 (by rw [← acc₁.hComp, hSf1Eq, ← hSf2Eq, acc₂.hComp]; exact hM2)
            omega
          | false =>
            obtain ⟨_, _, hDep21, _⟩ := (D.foldOrSlide_acc_classify acc₁ hRoot1 hMut1 hfb hRootSt hFS hProdR hProdRInRoot).2 hW1
            have := scope_dep_topIdx_le hProdRM (oc.ctx.ha.sanFuncs_props acc₁.sf acc₁.hSfMem).orig_mem
              hDep21 hProdRInRoot (acc₁.hComp.symm ▸ acc₁.hAncRoot)
              (by rw [← hSf2Eq, acc₂.hComp]; exact hM2) (by rw [acc₁.hComp]; exact hM1)
            omega
      have hAcc1Write : acc₁.isWrite = true := hWrite.resolve_right (by simp [hAcc2Read])
      obtain ⟨hBuf1Eq, _, hToR1Id⟩ := (D.foldOrSlide_acc_classify acc₁ hRoot1 hMut1 hfb hRootSt hFS hProdR hProdRInRoot).1 hAcc1Write
      obtain ⟨curB, eCur1, hCurB, hEvCur1, hcCur1⟩ := D.cur_to_cur_at_rRoot acc₁ hAcc1Write
      rw [hBuf1Eq] at hCurB
      obtain ⟨hCh2, _, _, hEInR2, _, fU2, hProdU2, hProdU2R⟩ :=
        (D.foldOrSlide_acc_classify acc₂ hRoot2 hMut2 hfb hRootSt hFS hProdR hProdRInRoot).2 hAcc2Read
      obtain ⟨rawB, eRaw2, hRawB, hEvRaw2, hcRaw2⟩ := D.push_chain_to_rRoot acc₂ hMut2 hCh2 hEInR2 hRootSt ⟨fU2, hProdU2, hProdU2R⟩
      obtain ⟨rawB', curB', hRawB', hCurB', hRLen, hCLen, hRawSafe, hCurSafe, hBndR⟩ :=
        oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt rb hInt.mem
      rw [hRawB, Option.some.injEq] at hRawB'; subst rawB'
      rw [hCurB, Option.some.injEq] at hCurB'; subst curB'
      have hEvR2At := (evalPureBox_agreeOn_foldScope hRawSafe (fun x _ => D.envAt_eq_envRawRoot hw2 x)).trans hEvRaw2
      have hEvC1At := (evalPureBox_agreeOn_foldScope hCurSafe (fun x _ => D.envAt_eq_envRawRoot hw1 x)).trans hEvCur1
      obtain ⟨rLo2, rHi2, hAtR2, _⟩ := evalPureBox_bounded_getElem? hEvRaw2 (hBndR hInt.notInput).1 (by rw [hRLen]; exact hdLt)
      obtain ⟨cLo1, cHi1, hAtC1, _⟩ := evalPureBox_bounded_getElem? hEvCur1 (hBndR hInt.notInput).2 (by rw [hCLen]; exact hdLt)
      have hRing := D.hScCV.folded_ring_sep hS2 bn hBnMem d fi (hBnSym.symm ▸ hFi) hFiEqRoot rawB curB
        (hBnSym.symm ▸ hRawB) (hBnSym.symm ▸ hCurB) oc.ctx.opEnv.exprFns D.loopEnvRaw D.step D.iv.min D.iv.max
        D.hSimPar.foldIntEnv D.hStep D.hStepPos D.hLB w₂ w₁ eRaw2 eCur1 rLo2 rHi2 cLo1 cHi1
        hWlt (hSEq ▸ hDiffLt) hEvR2At hEvC1At hAtR2 hAtC1
        ((acc₂.toRootF acc₂.coord).getD d 0) ((acc₁.toRootF acc₁.coord).getD d 0)
        ((hcRaw2 d (some rLo2) (some rHi2) hAtR2).1 rLo2 rfl)
        ((hcRaw2 d (some rLo2) (some rHi2) hAtR2).2 rHi2 rfl)
        (by rw [hToR1Id acc₁.coord]; exact (hcCur1 d (some cLo1) (some cHi1) hAtC1).1 cLo1 rfl)
        (by rw [hToR1Id acc₁.coord]; exact (hcCur1 d (some cLo1) (some cHi1) hAtC1).2 cHi1 rfl)
      exact hRing.2.2 hModEq.symm

/-- Folded-dimension case `fi.loopRef ≤ parentOf oc.rRoot`: both coordinates lie in `rawBoundsAt fi.loopRef rb.sym`
    at `D.loopEnvRaw`, so `DimFoldValid.extent_le` forces equality. -/
private theorem DisjCtx.folded_dim_anc_par_eq {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    {rb : BufferExpr} {prodR : Func} {d : Nat} {fi : DimFoldInfo}
    (hRoot1 : oc.ctx.al.forest.findRoot acc₁.bufSym = rb.sym)
    (hRoot2 : oc.ctx.al.forest.findRoot acc₂.bufSym = rb.sym)
    (hfb : oc.ctx.spec.findBuffer? rb.sym = some rb) (hInt : IsInternalBuf oc.ctx.spec rb)
    (hRootSt : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt rb.sym) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hFS : hasAnyFoldOrSlide oc.ctx.fp rb.sym = true)
    (hProdR : oc.ctx.spec.findProducer? rb.sym = some prodR)
    (hProdRInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodR.id))
    (hMut1 : IsMutableRoot oc.ctx acc₁.bufSym) (hMut2 : IsMutableRoot oc.ctx acc₂.bufSym)
    (hFi : oc.ctx.fp.dimFoldAt rb.sym d = some fi) (hdLt : d < rb.dims.length)
    (hFiAncPar : oc.ctx.spec.loops.Ancestor fi.loopRef (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hModEq : slinkyMod ((acc₁.toRootF acc₁.coord).getD d 0) fi.factor =
      slinkyMod ((acc₂.toRootF acc₂.coord).getD d 0) fi.factor) :
    (acc₁.toRootF acc₁.coord).getD d 0 = (acc₂.toRootF acc₂.coord).getD d 0 := by
  have hv := oc.ctx.ha.resolved_valid
  have hParLt := Nat.lt_trans D.parLt oc.hRootLt
  have hFiLt := LoopNest.Ancestor_lt_size hv.tree_wf hParLt hFiAncPar
  obtain ⟨_, _, hDFV⟩ := oc.ctx.hf.dimFoldValid hInt.mem hFi
  have hInFi : ∀ {w'} (acc : OuterAccessSpec oc w' (D.envRawRoot w') idOpt key hRef),
      oc.ctx.al.forest.findRoot acc.bufSym = rb.sym → IsMutableRoot oc.ctx acc.bufSym →
      ∃ rawFi eFi, oc.ctx.fp.rawBoundsAt fi.loopRef rb.sym = some rawFi ∧
        evalPureBox oc.ctx.opEnv.exprFns D.loopEnvRaw rawFi = .ok eFi ∧
        MathBuf.CoordInOptBox eFi (acc.toRootF acc.coord) := fun {w'} acc hR hM => by
    cases hW : acc.isWrite with
    | true =>
      obtain ⟨hBufEq, _, hToRId⟩ := (D.foldOrSlide_acc_classify acc hR hM hfb hRootSt hFS hProdR hProdRInRoot).1 hW
      obtain ⟨curB, eCur, hCB, hEvC, hcC⟩ := D.cur_to_cur_at_rRoot acc hW
      rw [hBufEq] at hCB
      obtain ⟨rawR, eRawR, hRawR, hEvRawR, hSubR⟩ := eval_rawBounds_of_curBounds oc.ctx.hf hInt.mem hInt.notInput
        hProdR oc.hRootLt hProdRInRoot (D.foldIntEnv_at_rRoot acc) (D.ancLoopEnvOk_at_rRoot acc) hCB hEvC
      obtain ⟨rawFi, eFi, hRawFi, hEvFiR, hSubFi⟩ := rawBounds_to_anc_any oc.ctx.hf hInt.mem hInt.notInput
        oc.hRootLt (.trans hFiAncPar D.parStep) (D.ancLoopEnvOk_at_rRoot acc) hRawR hEvRawR
      obtain ⟨rFi', _, hRFi', _, _, _, hSafeFi, _, _⟩ := oc.ctx.hf.bounds_complete fi.loopRef hFiLt rb hInt.mem
      rw [hRawFi, Option.some.injEq] at hRFi'; subst rFi'
      have hAgFi : ∀ v, OkVarAtFoldScope oc.ctx.fp fi.loopRef v → D.loopEnvRaw v = D.envRawRoot w' v :=
        fun v hv => (D.envRawRoot_agree_par w' v (okVarAtFoldScope_mono oc.ctx.ha.spec_eq hFiAncPar hv)).symm
      exact ⟨rawFi, eFi, hRawFi, (evalPureBox_agreeOn_foldScope hSafeFi hAgFi).trans hEvFiR,
        by rw [hToRId acc.coord]; exact hSubFi acc.coord (hSubR acc.coord hcC)⟩
    | false =>
      obtain ⟨_, _, _, _, hUnpInR, fU, hProdU, hProdUR⟩ := (D.foldOrSlide_acc_classify acc hR hM hfb hRootSt hFS hProdR hProdRInRoot).2 hW
      have hDeclU := isDeclaredBuf_of_acc acc
      have hStAncU := isDeclaredBuf_storeAt_anc acc.hrLt hDeclU
      have hFiAncC : oc.ctx.spec.loops.Ancestor fi.loopRef acc.rCur := .trans (.trans hFiAncPar D.parStep) acc.hAncRoot
      have hCaseU : (oc.ctx.spec.loops.Ancestor fi.loopRef (oc.ctx.ap.resolved.storeAt acc.bufSym) ∧ isDeclaredBuf oc.ctx acc.rCur [] acc.bufSym) ∨
          (oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt acc.bufSym) (oc.ctx.spec.loops.parentOf oc.rRoot) ∧
            oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt fU.id)) := by
        by_cases hLe : fi.loopRef ≤ oc.ctx.ap.resolved.storeAt acc.bufSym
        · exact .inl ⟨LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hFiAncC hStAncU hLe, hDeclU⟩
        · exact .inr ⟨.trans (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hStAncU hFiAncC (Nat.le_of_not_le hLe)) hFiAncPar, hProdUR⟩
      obtain ⟨rawU, eRawU, hRawU, hEvU⟩ := D.eval_rawBounds_at_anc_le_par acc acc.hFindBuf hProdU hM hFiAncPar hCaseU
      have hbMU := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp acc.hFindBuf
      obtain ⟨rU', _, hRU', _, _, _, hSafeU, _, _⟩ := oc.ctx.hf.bounds_complete fi.loopRef hFiLt acc.bufExpr hbMU.1
      rw [hbMU.2, hRawU, Option.some.injEq] at hRU'; subst rU'
      have hEvUAcc : evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawU = .ok eRawU :=
        (evalPureBox_agreeOn_foldScope hSafeU fun v hv => D.envRaw_agree_par acc v (okVarAtFoldScope_mono oc.ctx.ha.spec_eq hFiAncPar hv)).trans hEvU
      have hniU : acc.bufSym ∉ oc.ctx.spec.inputs := fun hIn => by
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU
        obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn; exact hNP fU hfM o ho hoEq
      have hncU : acc.bufExpr.constant.isNone = true := by
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU
        cases hcb : acc.bufExpr.constant with
        | none => rfl
        | some _ => exact absurd (hoEq.trans hbMU.2.symm) ((hv.buffers_disjoint_args_lets acc.bufExpr hbMU.1).2.2 (by simp [hcb]) fU hfM o ho)
      have hcU : MathBuf.CoordInOptBox eRawU acc.coord :=
        (acc.hReadProps hW).2 hM hniU hncU fU hProdU fi.loopRef hFiAncC (.trans (.trans hFiAncPar D.parStep) hProdUR) rawU eRawU hRawU hEvUAcc
      exact D.push_fwd_chain_to_anc_le_par acc hFiAncPar hUnpInR hDeclU hM ⟨rawU, eRawU, hRawU, hEvU, hcU⟩
  obtain ⟨rawFi, eFi, hRawFi, hEvFi, hcFi1⟩ := hInFi acc₁ hRoot1 hMut1
  obtain ⟨rawFi2, eFi2, hRawFi2, hEvFi2, hcFi2⟩ := hInFi acc₂ hRoot2 hMut2
  rw [hRawFi, Option.some.injEq] at hRawFi2; subst rawFi2
  rw [hEvFi, Except.ok.injEq] at hEvFi2; subst eFi2
  obtain ⟨rFi', _, hRFi', _, hRFiLen, _, _, _, hBndFi⟩ := oc.ctx.hf.bounds_complete fi.loopRef hFiLt rb hInt.mem
  rw [hRawFi, Option.some.injEq] at hRFi'; subst rFi'
  obtain ⟨lo, hi, hoi, _⟩ := evalPureBox_bounded_getElem? hEvFi (hBndFi hInt.notInput).1 (by rw [hRFiLen]; exact hdLt)
  have hStepEx : ∀ sa, 1 ≤ fi.loopRef → oc.ctx.ap.findScope? fi.loopRef = some sa →
      ∃ s : Int, evalPureInt oc.ctx.opEnv.exprFns D.loopEnvRaw sa.step = .ok s := fun sa h1 hSa =>
    let ⟨s, hs, _⟩ := (D.hSimPar.hAncLV fi.loopRef h1 hFiAncPar).2.1 sa hSa; ⟨s, hs⟩
  have hExtLe := hDFV.extent_le rawFi hRawFi oc.ctx.opEnv.exprFns D.loopEnvRaw eFi
    (foldIntEnv_of_anc oc.ctx.ha.spec_eq hFiAncPar D.hSimPar.foldIntEnv) hStepEx hEvFi lo hi hoi
  have h1 := hcFi1 d (some lo) (some hi) hoi; have h2 := hcFi2 d (some lo) (some hi) hoi
  have h1Lo := h1.1 lo rfl; have h1Hi := h1.2 hi rfl
  have h2Lo := h2.1 lo rfl; have h2Hi := h2.2 hi rfl
  exact eq_of_slinkyMod_eq_of_dist_lt hDFV.factor_pos (by omega) (by omega) hModEq

/-- Dispatcher for a folded dimension `d` of internal root `rb.sym`. -/
private theorem DisjCtx.internal_root_folded_dim_eq {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    (hWrite : acc₁.isWrite = true ∨ acc₂.isWrite = true)
    (hMode2 : ∀ ps, oc.pipe? = some ps → w₁ - w₂ < ps.S ∧
      ∀ t₁ t₂, acc₁.tag? = some t₁ → acc₂.tag? = some t₂ → t₁.s < t₂.s)
    {rb : BufferExpr} {rInfo : LiveBufInfo}
    (hRoot1 : oc.ctx.al.forest.findRoot acc₁.bufSym = rb.sym)
    (hRoot2 : oc.ctx.al.forest.findRoot acc₂.bufSym = rb.sym)
    (hfb : oc.ctx.spec.findBuffer? rb.sym = some rb) (hInt : IsInternalBuf oc.ctx.spec rb)
    (hlv : oc.live rb.sym = some rInfo)
    (hMut1 : IsMutableRoot oc.ctx acc₁.bufSym) (hMut2 : IsMutableRoot oc.ctx acc₂.bufSym)
    {d : Nat} {fi : DimFoldInfo}
    (hFi : oc.ctx.fp.dimFoldAt rb.sym d = some fi) (hdLt : d < rb.dims.length)
    (hModEq : slinkyMod ((acc₁.toRootF acc₁.coord).getD d 0) fi.factor =
      slinkyMod ((acc₂.toRootF acc₂.coord).getD d 0) fi.factor) :
    (acc₁.toRootF acc₁.coord).getD d 0 = (acc₂.toRootF acc₂.coord).getD d 0 := by
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨_, _, _, hRootSt⟩ := D.hSimPar.hLiveSound rb.sym rInfo hlv
  have hFS : hasAnyFoldOrSlide oc.ctx.fp rb.sym = true := by
    obtain ⟨bf, hbf, _⟩ := oc.ctx.hf.dimFoldValid hInt.mem hFi
    unfold FoldedPipeline.dimFoldAt at hFi; rw [hbf, Option.bind_some] at hFi
    unfold hasAnyFoldOrSlide; rw [hbf]; simp only [Bool.or_eq_true, List.any_eq_true]; left
    cases hGet : bf.foldFactors[d]? with
    | none => simp [hGet] at hFi
    | some opt => rw [hGet] at hFi; cases opt with | none => simp at hFi | some _ => exact ⟨_, List.mem_of_getElem? hGet, rfl⟩
  have hProdRoot : ∃ prodR, oc.ctx.spec.findProducer? rb.sym = some prodR ∧
      oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodR.id) := by
    rcases hWrite with hW1 | hW2
    · have hEq1 := written_eq_root_of_foldOrSlide D.hNotSerial acc₁ hW1 (hRoot1 ▸ hRootSt) (hRoot1 ▸ hFS)
      obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc₁.hWriteProps hW1
      exact ⟨acc₁.sf.orig, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
        ⟨(oc.ctx.ha.sanFuncs_props acc₁.sf acc₁.hSfMem).orig_mem, o, hoM, hoEq.trans (hEq1.trans hRoot1)⟩,
        acc₁.hComp.symm ▸ acc₁.hAncRoot⟩
    · have hEq2 := written_eq_root_of_foldOrSlide D.hNotSerial acc₂ hW2 (hRoot2 ▸ hRootSt) (hRoot2 ▸ hFS)
      obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc₂.hWriteProps hW2
      exact ⟨acc₂.sf.orig, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
        ⟨(oc.ctx.ha.sanFuncs_props acc₂.sf acc₂.hSfMem).orig_mem, o, hoM, hoEq.trans (hEq2.trans hRoot2)⟩,
        acc₂.hComp.symm ▸ acc₂.hAncRoot⟩
  obtain ⟨prodR, hProdR, hProdRInRoot⟩ := hProdRoot
  obtain ⟨_, _, hDFV⟩ := oc.ctx.hf.dimFoldValid hInt.mem hFi
  have hFiAncP := hDFV.anc_computeAt prodR hProdR
  have hCompLt := (hv.func_scopes_valid prodR ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdR).1).2.1
  by_cases hFiInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot fi.loopRef
  · exact False.elim (D.folded_dim_in_rRoot_contra hw1 hw2 hWlt acc₁ acc₂ hWrite hMode2
      hRoot1 hRoot2 hfb hInt hRootSt hFS hProdR hProdRInRoot hMut1 hMut2 hFi hdLt hFiInRoot hModEq)
  · have hFiAncPar : oc.ctx.spec.loops.Ancestor fi.loopRef (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      by_cases hLe : oc.rRoot ≤ fi.loopRef
      · exact False.elim (hFiInRoot (LoopNest.Ancestor_of_common_desc hv.tree_wf hCompLt hProdRInRoot hFiAncP hLe))
      · exact (LoopNest.Ancestor_parentOf_of_ne (fun h => hFiInRoot (by rw [h]; exact .refl _))
          (LoopNest.Ancestor_of_common_desc hv.tree_wf hCompLt hFiAncP hProdRInRoot (Nat.le_of_not_le hLe))).2
    exact D.folded_dim_anc_par_eq acc₁ acc₂ hRoot1 hRoot2 hfb hInt hRootSt hFS hProdR hProdRInRoot
      hMut1 hMut2 hFi hdLt hFiAncPar hModEq

/-- **Root coordinate equality**: two outer accesses to the same `(idOpt, key)` where at least one
    is a write share the exact same mutable alias root and have equal canonical root coordinates. -/
theorem DisjCtx.root_coord_eq {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    (hLt0 : idOpt.id < oc.N₀) (hOM : OuterMetaInv oc.N₀ D.stPre.heap hRef)
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    (hWrite : acc₁.isWrite = true ∨ acc₂.isWrite = true)
    (hMode2 : ∀ ps, oc.pipe? = some ps → w₁ - w₂ < ps.S ∧
      ∀ t₁ t₂, acc₁.tag? = some t₁ → acc₂.tag? = some t₂ → t₁.s < t₂.s) :
    ∃ (rootSym : Var) (rootExpr : BufferExpr),
      oc.ctx.al.forest.findRoot acc₁.bufSym = rootSym ∧
      oc.ctx.al.forest.findRoot acc₂.bufSym = rootSym ∧
      oc.ctx.spec.findBuffer? rootSym = some rootExpr ∧
      IsMutableRoot oc.ctx acc₁.bufSym ∧ IsMutableRoot oc.ctx acc₂.bufSym ∧
      oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt rootSym) (oc.ctx.spec.loops.parentOf oc.rRoot) ∧
      ∀ d < rootExpr.dims.length, (acc₁.toRootF acc₁.coord).getD d 0 = (acc₂.toRootF acc₂.coord).getD d 0 := by
  have hv := oc.ctx.ha.resolved_valid
  have hIdRawEq : acc₁.idRaw = acc₂.idRaw := Option.some.inj (acc₁.hφ.symm.trans acc₂.hφ)
  have hNotIn : oc.ctx.al.forest.findRoot acc₁.bufSym ∉ oc.ctx.spec.inputs ∨
      oc.ctx.al.forest.findRoot acc₂.bufSym ∉ oc.ctx.spec.inputs :=
    hWrite.elim (fun h => .inl (written_buf_isMutableRoot acc₁ h).1) (fun h => .inr (written_buf_isMutableRoot acc₂ h).1)
  obtain ⟨hRootEq, hBufEq⟩ := outerRootInfo_same_alloc_eq D.hSimPar acc₁.hRootInfo (hIdRawEq ▸ acc₂.hRootInfo) hNotIn
  have hMut1 : IsMutableRoot oc.ctx acc₁.bufSym := by
    rcases hWrite with hW1 | hW2
    · exact written_buf_isMutableRoot acc₁ hW1
    · have := written_buf_isMutableRoot acc₂ hW2; simp only [IsMutableRoot, hRootEq]; exact this
  have hMut2 : IsMutableRoot oc.ctx acc₂.bufSym := by simp only [IsMutableRoot, ← hRootEq]; exact hMut1
  obtain ⟨aOpt, hgOpt, hFold1⟩ := acc₁.hKey
  obtain ⟨aOpt2, hgOpt2, hFold2⟩ := acc₂.hKey
  rw [hgOpt, Option.some.injEq] at hgOpt2; subst aOpt2
  have hIdLtPre : idOpt.id < D.stPre.heap.allocs.length := D.hN0Eq ▸ hLt0
  obtain ⟨aPre, hgPre⟩ : ∃ aPre, D.stPre.heap.get? idOpt = some aPre :=
    ⟨D.stPre.heap.allocs[idOpt.id], List.getElem?_eq_getElem hIdLtPre⟩
  obtain ⟨aOpt', hgOpt', hMeta⟩ := hOM.meta_eq idOpt hLt0 aPre hgPre
  rw [hgOpt, Option.some.injEq] at hgOpt'; subst aOpt'
  have hFoldPre : foldCoord aPre.dims (acc₁.rootBufRaw.toAllocCoord (acc₁.toRootF acc₁.coord)) =
      foldCoord aPre.dims (acc₁.rootBufRaw.toAllocCoord (acc₂.toRootF acc₂.coord)) := by
    rw [hMeta.1]; exact hFold1.trans (hFold2.symm.trans (by rw [hBufEq]))
  cases hRI : acc₁.hRootInfo with
  | extIn i hInI _ _ _ => exact False.elim (hMut1.1 (List.mem_of_getElem? hInI))
  | extOut j hOutJ hOB hBk hLtSt0 =>
    obtain ⟨rootExpr, hfbR, _, _⟩ := hv.outputs_valid _ (List.mem_of_getElem? hOutJ)
    have hrm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbR
    have hSt0 : oc.ctx.ap.resolved.storeAt (oc.ctx.al.forest.findRoot acc₁.bufSym) = 0 :=
      hrm.2 ▸ hv.storeAt_ext_zero rootExpr hrm.1 (.inr (.inl (hrm.2.symm ▸ List.mem_of_getElem? hOutJ)))
    have hStPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt (oc.ctx.al.forest.findRoot acc₁.bufSym))
        (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      rw [hSt0]; exact loopNest_ancestor_zero hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt)
    obtain ⟨a0, hg0⟩ : ∃ a0, oc.ctx.st₀.heap.get? acc₁.idRaw = some a0 :=
      ⟨oc.ctx.st₀.heap.allocs[acc₁.idRaw.id], List.getElem?_eq_getElem hLtSt0⟩
    obtain ⟨aRaw, hgRaw, hDimsRaw, _, _, _, _⟩ := D.hSimPar.hFrame.2 acc₁.rootBufRaw acc₁.idRaw a0 (List.mem_of_getElem? hOB) hBk hg0
    have hCompat := D.hAllocCompat idOpt acc₁.idRaw aPre aRaw acc₁.hφ hgPre hgRaw
    have hFoldRaw : foldCoord aRaw.dims (acc₁.rootBufRaw.toAllocCoord (acc₁.toRootF acc₁.coord)) =
        foldCoord aRaw.dims (acc₁.rootBufRaw.toAllocCoord (acc₂.toRootF acc₂.coord)) := by
      rw [← allocCompat_foldCoord_eq hCompat, ← allocCompat_foldCoord_eq hCompat]; exact hFoldPre
    have hInj := oc.ctx.outBuf_injective acc₁.rootBufRaw (List.mem_of_getElem? hOB) acc₁.idRaw a0 hBk hg0
    have hRk := oc.ctx.hOutRank j _ rootExpr acc₁.rootBufRaw hOutJ hfbR hOB
    have hEq := hInj (acc₁.toRootF acc₁.coord) (acc₂.toRootF acc₂.coord) acc₁.hRootCont (hBufEq ▸ acc₂.hRootCont) (hDimsRaw ▸ hFoldRaw)
    exact ⟨_, rootExpr, rfl, hRootEq.symm, hfbR, hMut1, hMut2, hStPar, fun d hd => hEq d (hRk.symm ▸ hd)⟩
  | internal rb rInfo hPNone hfb hInt hlv hBk hBufEqR _ =>
    have hSym : rb.sym = oc.ctx.al.forest.findRoot acc₁.bufSym := ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2
    obtain ⟨_, _, _, hRootSt⟩ := D.hSimPar.hLiveSound rb.sym rInfo (hSym ▸ hlv)
    have hLP := D.hSimPar.hLiveProps rb rInfo (hSym ▸ hfb) (hSym ▸ hlv)
    have hRS : rInfo.rootSym = rb.sym := hLP.hRootSym.trans (findRoot_of_parentOf?_none (hSym ▸ hPNone))
    cases hR : hLP.hRoot with
    | extOut j _ hEO => exact False.elim (hInt.notOutput (hRS ▸ List.mem_of_getElem? hEO.output_at))
    | extIn i _ hEI => exact False.elim (hInt.notInput (hRS ▸ List.mem_of_getElem? hEI.input_at))
    | constBuf rb' _ hCB =>
      have hEq : rb' = rb := Option.some.inj ((hRS ▸ hCB.findBuffer).symm.trans (hSym ▸ hfb))
      subst hEq; have := hInt.notConst; rw [hCB.constant_eq] at this; cases this
    | internal rb' rI' id' hIR =>
      have hRI' : rI' = rInfo := Option.some.inj ((hRS ▸ hIR.live_root).symm.trans (hSym ▸ hlv))
      subst rI'
      have hIdEq : id' = acc₁.idRaw := by have := hIR.rInfo_rootBacking_eq.symm.trans hBk; cases this; rfl
      subst id'
      have hRb'Eq : rb' = rb := Option.some.inj ((hRS ▸ hIR.findBuffer).symm.trans (hSym ▸ hfb))
      subst rb'
      obtain ⟨aRaw, hgRaw, _, hDimsRaw, _, _⟩ := hIR.alloc_alive
      have hCompat := D.hAllocCompat idOpt acc₁.idRaw aPre aRaw acc₁.hφ hgPre hgRaw
      have hFoldRaw : foldCoord aRaw.dims (acc₁.rootBufRaw.toAllocCoord (acc₁.toRootF acc₁.coord)) =
          foldCoord aRaw.dims (acc₁.rootBufRaw.toAllocCoord (acc₂.toRootF acc₂.coord)) := by
        rw [← allocCompat_foldCoord_eq hCompat, ← allocCompat_foldCoord_eq hCompat]; exact hFoldPre
      have hLenA : aRaw.dims.length = acc₁.rootBufRaw.dims.length := by rw [hDimsRaw, hBufEqR, hIR.sharedBuf_dims]
      have hCM : acc₁.rootBufRaw.coordMap = CoordMap.identity acc₁.rootBufRaw.dims.length := by
        rw [hBufEqR, hIR.sharedBuf_coordMap]; congr 1; exact hIR.sharedBuf_rank.symm
      rw [foldCoord_toAllocCoord_identity hLenA hCM, foldCoord_toAllocCoord_identity hLenA hCM] at hFoldRaw
      refine ⟨rb.sym, rb, hSym.symm, hRootEq.symm.trans hSym.symm, hSym ▸ hfb, hMut1, hMut2, hRootSt, fun d hd => ?_⟩
      have hdA : d < aRaw.dims.length := by rw [hDimsRaw, ← hIR.sharedBuf_dims]; have := hIR.sharedBuf_rank; unfold BufferVal.rank at this; omega
      have hAtD := congrArg (·[d]?) hFoldRaw
      have hPropsD := hIR.allocDims_props d aRaw.dims[d] (by rw [← hDimsRaw]; exact List.getElem?_eq_getElem hdA)
      have hStrF : (aRaw.dims[d].stride == 0) = false := beq_false_of_ne (by omega)
      simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hdA,
        Nat.zero_add, Option.map_some, Option.some.injEq, DimVal.slotCoord, hStrF, Bool.false_eq_true, ↓reduceIte] at hAtD
      cases hFi : oc.ctx.fp.dimFoldAt rb.sym d with
      | none =>
        have hFFNeg : aRaw.dims[d].foldFactor ≤ 0 := by rw [hPropsD.2, hFi]; simp [DimVal.unfolded]
        have hNotPos : ¬ (aRaw.dims[d].foldFactor > 0) := by omega
        simp only [hNotPos, ↓reduceIte] at hAtD; exact hAtD
      | some fi =>
        have hFF : aRaw.dims[d].foldFactor = fi.factor := by rw [hPropsD.2, hFi]; rfl
        obtain ⟨_, _, hDFV⟩ := oc.ctx.hf.dimFoldValid hInt.mem hFi
        have hPos : fi.factor > 0 := hDFV.factor_pos
        rw [hFF] at hAtD; simp only [hPos, ↓reduceIte] at hAtD
        exact D.internal_root_folded_dim_eq hw1 hw2 hWlt acc₁ acc₂ hWrite hMode2
          hSym.symm (hRootEq.symm.trans hSym.symm) (hSym ▸ hfb) hInt (hSym ▸ hlv) hMut1 hMut2 hFi hd hAtD

/-! ### Section 2: LCA Case Handlers & Top-Level Outer Access Disjointness -/

/-- Case A (`rRoot ≤ storeAt lca`): the shared suffix `lca →* rootSym` crosses `rRoot` via a backward
    boundary edge `(bHi, bLo, trB)`, pushing both workers into `rawBoundsAt oc.rRoot bLo`. -/
private theorem DisjCtx.lca_caseA_boundary_contra {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    (hWrite : acc₁.isWrite = true ∨ acc₂.isWrite = true)
    {rootSym lca : Var} {rootExpr : BufferExpr} {rnRoot : BufferNode}
    {g₁ g₂ toR : Coord → Coord}
    (hR1 : oc.ctx.al.forest.findRoot acc₁.bufSym = rootSym)
    (hR2 : oc.ctx.al.forest.findRoot acc₂.bufSym = rootSym)
    (hRnRootF : oc.ctx.ap.findNode? rootSym = some rnRoot)
    (hRnExpr : rnRoot.expr = rootExpr)
    (hMut1 : IsMutableRoot oc.ctx acc₁.bufSym) (hMut2 : IsMutableRoot oc.ctx acc₂.bufSym)
    (hRootSt : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt rootSym) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hG1 : ChainMapRel oc.ctx acc₁.bufSym lca g₁) (hG2 : ChainMapRel oc.ctx acc₂.bufSym lca g₂)
    (hToR : ChainMapRel oc.ctx lca rootSym toR)
    (hF1Eq : ∀ c, acc₁.toRootF c = toR (g₁ c)) (hF2Eq : ∀ c, acc₂.toRootF c = toR (g₂ c))
    (hEqRoot : ∀ d < rootExpr.dims.length, (acc₁.toRootF acc₁.coord).getD d 0 = (acc₂.toRootF acc₂.coord).getD d 0)
    (hLcaInR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt lca)) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hCh1R : ChainMapRel oc.ctx acc₁.bufSym rootSym acc₁.toRootF := hR1 ▸ acc₁.hChain
  have hCh2R : ChainMapRel oc.ctx acc₂.bufSym rootSym acc₂.toRootF := hR2 ▸ acc₂.hChain
  have hDeclLca := isDeclaredBuf_of_chain acc₁ hG1 (isDeclaredBuf_of_acc acc₁)
  have hLcaStLt := LoopNest.Ancestor_lt_size hv.tree_wf acc₁.hrLt (isDeclaredBuf_storeAt_anc acc₁.hrLt hDeclLca)
  obtain ⟨bHi, bLo, trB, eFB, gHi, gLo, hHi, hEB, hLo, hToREq, hBHiR, hBLoPar⟩ :=
    chain_first_boundary_edge hToR hLcaInR hRootSt (fun _ _ hAnc => LoopNest.Ancestor_lt_size hv.tree_wf hLcaStLt hAnc)
  have hBwdAndProd : trB.isForward = false ∧ ∃ fHi, oc.ctx.spec.findProducer? bHi = some fHi := by
    rcases hWrite with hW1 | hW2
    · have hAllB := chainAllBwd_of_first_bwd hCh1R (fun _ _ hP => written_buf_no_fwd_edge D.hNotSerial acc₁ hW1 (hR1.symm ▸ hRootSt) hP)
      obtain ⟨hG1B, hToRB⟩ := chainAllBwd_split hG1 hToR hCh1R hAllB
      obtain ⟨hHiB, hStepB⟩ := chainAllBwd_split hHi (.step hEB hLo) hToR hToRB
      have hToHiB := (chainAllBwd_split (chainMapRel_trans hG1 hHi) (.step hEB hLo) hCh1R hAllB).1
      obtain ⟨⟨o1, ho1M, ho1Eq⟩, _, _⟩ := acc₁.hWriteProps hW1
      have hProd1 : oc.ctx.spec.findProducer? acc₁.bufSym = some acc₁.sf.orig :=
        (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨(oc.ctx.ha.sanFuncs_props acc₁.sf acc₁.hSfMem).orig_mem, o1, ho1M, ho1Eq⟩
      obtain ⟨fHi, hProdHi, _⟩ := bwd_chain_dep_and_inRoot (oc := oc) hToHiB hProd1
      exact ⟨chainAllBwd_first_bwd hEB hLo hStepB, fHi, hProdHi⟩
    · have hAllB := chainAllBwd_of_first_bwd hCh2R (fun _ _ hP => written_buf_no_fwd_edge D.hNotSerial acc₂ hW2 (hR2.symm ▸ hRootSt) hP)
      obtain ⟨_, hToRB⟩ := chainAllBwd_split hG2 hToR hCh2R hAllB
      obtain ⟨_, hStepB⟩ := chainAllBwd_split hHi (.step hEB hLo) hToR hToRB
      have hToHiB := (chainAllBwd_split (chainMapRel_trans hG2 hHi) (.step hEB hLo) hCh2R hAllB).1
      obtain ⟨⟨o2, ho2M, ho2Eq⟩, _, _⟩ := acc₂.hWriteProps hW2
      have hProd2 : oc.ctx.spec.findProducer? acc₂.bufSym = some acc₂.sf.orig :=
        (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨(oc.ctx.ha.sanFuncs_props acc₂.sf acc₂.hSfMem).orig_mem, o2, ho2M, ho2Eq⟩
      obtain ⟨fHi, hProdHi, _⟩ := bwd_chain_dep_and_inRoot (oc := oc) hToHiB hProd2
      exact ⟨chainAllBwd_first_bwd hEB hLo hStepB, fHi, hProdHi⟩
  obtain ⟨hBwdB, fHi, hProdHi⟩ := hBwdAndProd
  have hMemB := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hEB.1
  obtain ⟨chB, paB, sfB, sinpB, oB, hChBF, hPaBF, hSfBF, hOutsB, hSinpB, epB⟩ := (oc.ctx.hal.edges_valid bHi bLo trB hMemB).unpack
  have hChBB := findNode?_basic oc.ctx.hf hChBF
  have hPaBB := findNode?_basic oc.ctx.hf hPaBF
  have hfbBLo : oc.ctx.spec.findBuffer? bLo = some paB.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaBB.expr_mem, hPaBB.expr_sym_eq⟩
  have hSfBP := oc.ctx.ha.sanFuncs_props sfB (List.mem_of_find?_eq_some hSfBF)
  have hProdBLo : oc.ctx.spec.findProducer? bLo = some sfB.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfBP.orig_mem, oB, by simp [hOutsB], epB.bwd_out_buf hBwdB⟩
  have hProdBLoR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt sfB.orig.id) := by
    have hNotExt : chB.expr.sym ∉ oc.ctx.spec.inputs ∧ chB.expr.sym ∉ oc.ctx.spec.outputs ∧ chB.expr.constant.isNone = true := by
      have hStNe0 : oc.ctx.ap.resolved.storeAt chB.expr.sym ≠ 0 := fun h0 => by
        have hSt0 : oc.ctx.ap.resolved.storeAt bHi = 0 := hChBB.expr_sym_eq ▸ h0
        have hLe := LoopNest.Ancestor_le hv.tree_wf (by rw [hSt0]; exact Nat.zero_lt_of_lt oc.hRootLt) hBHiR
        rw [hSt0] at hLe; exact Nat.not_lt_of_le hLe oc.hRoot1
      refine ⟨fun h => hStNe0 (hv.storeAt_ext_zero chB.expr hChBB.expr_mem (.inl h)),
        fun h => hStNe0 (hv.storeAt_ext_zero chB.expr hChBB.expr_mem (.inr (.inl h))), ?_⟩
      cases hC : chB.expr.constant with
      | none => rfl
      | some _ => exact absurd (hv.storeAt_ext_zero chB.expr hChBB.expr_mem (.inr (.inr (by simp [hC])))) hStNe0
    have hIdxLt : trB.inputIdx < sfB.orig.inputs.length := by
      have := (List.getElem?_eq_some_iff.mp hSinpB).1; have := hSfBP.inputs_len; omega
    have hBufEq : sfB.orig.inputs[trB.inputIdx].buffer = bHi := by
      rw [← (hSfBP.inputProps trB.inputIdx _ _ hSinpB (List.getElem?_eq_getElem hIdxLt)).orig_eq]
      exact epB.bwd_sinp_buf hBwdB
    have hStAncF := (hv.storeAt_internal_valid chB.expr hChBB.expr_mem hNotExt.1 hNotExt.2.1 hNotExt.2.2 fHi
      (hChBB.expr_sym_eq.symm ▸ hProdHi)).2.2 sfB.orig hSfBP.orig_mem
      ⟨sfB.orig.inputs[trB.inputIdx], List.getElem_mem hIdxLt, hBufEq.trans hChBB.expr_sym_eq.symm⟩
    exact .trans hBHiR (hChBB.expr_sym_eq ▸ hStAncF)
  have hPushBLo : ∀ {w'} {g : Coord → Coord} (acc : OuterAccessSpec oc w' (D.envRawRoot w') idOpt key hRef),
      IsMutableRoot oc.ctx acc.bufSym → ChainMapRel oc.ctx acc.bufSym lca g →
      ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot bLo = some rawB ∧
        evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w') rawB = .ok eRaw ∧
        MathBuf.CoordInOptBox eRaw (eFB (gHi (g acc.coord))) := fun {w'} {g} acc hM hG => by
    have hToHi := chainMapRel_trans hG hHi
    obtain ⟨rSt, eSt, hRSt, hEvSt, hcSt⟩ := D.push_chain_to_storeAt acc hM hToHi (by simp [hEB.1])
    have hDeclHi := isDeclaredBuf_of_chain acc hToHi (isDeclaredBuf_of_acc acc)
    have hStAncHi := isDeclaredBuf_storeAt_anc acc.hrLt hDeclHi
    have hStHiLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hStAncHi
    have hChNI : chB.expr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
      have := hChBB.isInput_eq; rw [epB.child_notInput, decide_eq_true_eq.mpr (hChBB.expr_sym_eq ▸ hIn)] at this; cases this
    obtain ⟨rHiR, eHiR, hRHiR, hEvHiR, hSubHi⟩ := rawBounds_to_anc_any oc.ctx.hf hChBB.expr_mem hChNI
      hStHiLt hBHiR (ancLoopEnvOk_of_anc hStAncHi acc.hAncLV) (hChBB.expr_sym_eq.symm ▸ hRSt) hEvSt
    obtain ⟨rHiR', _, hRHiR', _, _, _, hSafeHi, _, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt chB.expr hChBB.expr_mem
    rw [hRHiR, Option.some.injEq] at hRHiR'; subst rHiR'
    have hEvHiRoot : evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w') rHiR = .ok eHiR :=
      (evalPureBox_agreeOn_foldScope hSafeHi fun x hx => (acc.hAgRoot x hx).symm).trans hEvHiR
    have hDeclLo := isDeclaredBuf_of_chain acc (.step hEB (.refl bLo)) hDeclHi
    have hMutLo := (isMutableRoot_of_chain (chainMapRel_trans hToHi (.step hEB (.refl bLo)))).mp hM
    obtain ⟨rawLo, eRawLo, hRawLo, hEvLo⟩ := D.eval_rawBounds_at_rRoot acc hfbBLo hProdBLo hProdBLoR hDeclLo hMutLo
    obtain ⟨_, _, hMRB⟩ := mutRootProps_of_buf epB (by rw [hfbBLo]; rfl) hMutLo
    have hSub := (hMRB.parallel_loops_safe oc.rRoot oc.hRoot1 (oc.ctx.ha.spec_eq.symm ▸ oc.hRootLt)
      (by rw [oc.ctx.ha.spec_eq, hPaBB.storeAt_eq]; exact hBLoPar) (.inl (oc.ctx.ha.spec_eq.symm ▸ hBHiR)) D.hNotSerial).2
      rHiR rawLo (hChBB.expr_sym_eq ▸ hRHiR) hRawLo
    have hZPar : oc.ctx.ap.spec.loops.Ancestor 0 (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      rw [oc.ctx.ha.spec_eq]; exact loopNest_ancestor_zero hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt)
    have hAg0R : ∀ x, OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0 x →
        D.envRawRoot w' x = oc.ctx.sanEnv x := fun x hx =>
      (D.envRawRoot_agree_par w' x (.inl (okVarAtScope_mono hZPar (oc.ctx.ha.spec_eq.symm ▸ hx)))).trans (D.hSimPar.hAg0 x hx)
    exact ⟨rawLo, eRawLo, hRawLo, hEvLo,
      edge_in_rawBounds_via_proveSubset oc.hRootLt hAg0R hEB hChBF hPaBF (hChBB.expr_sym_eq ▸ hRHiR) hRawLo
        hEvHiRoot hEvLo hSub (hSubHi _ hcSt)⟩
  obtain ⟨rawLo, eLo1, hRawLo, hEvLo1, hcLo1⟩ := hPushBLo acc₁ hMut1 hG1
  obtain ⟨rawLo2, eLo2, hRawLo2, hEvLo2, hcLo2⟩ := hPushBLo acc₂ hMut2 hG2
  rw [hRawLo, Option.some.injEq] at hRawLo2; subst rawLo2
  have hEqBLo : ∀ d < paB.expr.dims.length, (eFB (gHi (g₁ acc₁.coord))).getD d 0 = (eFB (gHi (g₂ acc₂.coord))).getD d 0 :=
    chainMapRel_inj hLo hPaBF hRnRootF fun d hd => by
      rw [← hToREq, ← hToREq, ← hF1Eq, ← hF2Eq]; exact hEqRoot d (hRnExpr ▸ hd)
  have hMutLo : IsMutableRoot oc.ctx bLo := (isMutableRoot_of_chain (chainMapRel_trans (chainMapRel_trans hG1 hHi) (.step hEB (.refl bLo)))).mp hMut1
  exact D.rawBounds_at_rRoot_disjoint hfbBLo hProdBLo hBLoPar hProdBLoR
    (.inr fun si hSl => not_slid_of_bwd_child epB (by rw [hfbBLo]; rfl) hMutLo hBwdB si hSl oc.rRoot)
    hw1 hw2 hWlt hRawLo hEvLo1 hEvLo2 hcLo1 hcLo2 hEqBLo

/-- Case B3c / B2-write helper: `accW` writes `lca` directly, while `accO` accesses a backward
    child branch `accO.bufSym →* cO → lca` (`trO.isForward = false`). -/
private theorem DisjCtx.lca_write_vs_bwd_child_contra {oc : OracleLoopCtx} (D : DisjCtx oc)
    {wW wO : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (accW : OuterAccessSpec oc wW (D.envRawRoot wW) idOpt key hRef)
    (accO : OuterAccessSpec oc wO (D.envRawRoot wO) idOpt key hRef)
    (hWW : accW.isWrite = true) (hMutO : IsMutableRoot oc.ctx accO.bufSym)
    {lca cO : Var} {trO : AliasTransform} {eFO pFO : Coord → Coord}
    (hWBuf : accW.bufSym = lca)
    (hStLcaPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt lca) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hPO : ChainMapRel oc.ctx accO.bufSym cO pFO) (hEO : EdgeMapRel oc.ctx cO lca trO eFO)
    (hBwdO : trO.isForward = false)
    {pa : BufferNode} (hPaF : oc.ctx.ap.findNode? lca = some pa)
    (hEqLca : ∀ d < pa.expr.dims.length, accW.coord.getD d 0 = (eFO (pFO accO.coord)).getD d 0) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hMemO := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hEO.1
  obtain ⟨chO, pa', sfO, sinpO, oO, hChOF, hPaF', hSfOF, hOutsO, hSinpO, epO⟩ := (oc.ctx.hal.edges_valid cO lca trO hMemO).unpack
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  have hSfOP := oc.ctx.ha.sanFuncs_props sfO (List.mem_of_find?_eq_some hSfOF)
  have hSfWP := oc.ctx.ha.sanFuncs_props accW.sf accW.hSfMem
  obtain ⟨⟨oW, hoWM, hoWEq⟩, hCopyW, _⟩ := accW.hWriteProps hWW
  have hProdW : oc.ctx.spec.findProducer? lca = some accW.sf.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfWP.orig_mem, oW, hoWM, hoWEq.trans hWBuf⟩
  have hProdO : oc.ctx.spec.findProducer? lca = some sfO.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfOP.orig_mem, oO, by simp [hOutsO], epO.bwd_out_buf hBwdO⟩
  have hOrigEq : sfO.orig = accW.sf.orig := Option.some.inj (hProdO.symm.trans hProdW)
  have hIdO : sfO.orig.id = trO.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == trO.copyFunc) hSfOF)
  have hSfEq : sfO = accW.sf := findSanFunc?_eq_of_mem oc.ctx.ha accW.hSfMem (by rw [← hOrigEq, hIdO]; exact hSfOF)
  subst sfO
  have hPaB := findNode?_basic oc.ctx.hf hPaF
  have hfbLca : oc.ctx.spec.findBuffer? lca = some pa.expr :=
    (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
  have hMutCO : IsMutableRoot oc.ctx cO := (isMutableRoot_of_chain hPO).mp hMutO
  have hMutLca : IsMutableRoot oc.ctx lca := (isMutableRoot_of_chain (.step hEO (.refl lca))).mp hMutCO
  obtain ⟨_, _, hMRO⟩ := mutRootProps_of_buf epO (by rw [hfbLca]; rfl) hMutLca
  have hUnpO : trO.isPadded = false :=
    (hMRO.parallel_loops_safe oc.rRoot oc.hRoot1 (oc.ctx.ha.spec_eq.symm ▸ oc.hRootLt)
      (by rw [oc.ctx.ha.spec_eq, hPaB.storeAt_eq]; exact hStLcaPar)
      (.inr (oc.ctx.ha.spec_eq.symm ▸ accW.hComp.symm ▸ accW.hAncRoot)) D.hNotSerial).1
  obtain ⟨copyOp, hKind⟩ := epO.kind_copy
  obtain ⟨_, sinpW, idxW, eOCW, slValsW, _, _, hSinpW, hNotElimW, hEvOCW, hcOCW, hEvOSW, hSlEqW⟩ :=
    hCopyW copyOp trO.isPadded hKind
  have hIdxNe : idxW ≠ trO.inputIdx := fun hEq => by
    have hElimB : oc.ctx.al.forest.isEliminatedEdge accW.sf.orig.id idxW = true :=
      List.any_eq_true.mpr ⟨(trO.copyFunc, trO.inputIdx), epO.unpadded_eliminated hUnpO, by simp [hIdO.symm, hEq]⟩
    rw [hNotElimW hUnpO] at hElimB; cases hElimB
  obtain ⟨rawStCO, eStCO, hRawStCO, hEvStCO, hcStCO⟩ := D.push_chain_to_storeAt accO hMutO hPO (by simp [hEO.1])
  have hDeclCO := isDeclaredBuf_of_chain accO hPO (isDeclaredBuf_of_acc accO)
  have hStAncCO := isDeclaredBuf_storeAt_anc accO.hrLt hDeclCO
  have hStCOLt := LoopNest.Ancestor_lt_size hv.tree_wf accO.hrLt hStAncCO
  have hChOB := findNode?_basic oc.ctx.hf hChOF
  have hAncPaCO : oc.ctx.spec.loops.Ancestor pa.storeAt (oc.ctx.ap.resolved.storeAt cO) := by
    have := epO.storeAt_anc; rwa [hChOB.storeAt_eq] at this
  have hChONI : chO.expr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
    have := hChOB.isInput_eq; rw [epO.child_notInput, decide_eq_true_eq.mpr (hChOB.expr_sym_eq ▸ hIn)] at this; cases this
  obtain ⟨rawCOAtPa, eCOAtPa, hRawCOAtPa, hEvCOAtPa, hSubCO⟩ := rawBounds_to_anc_any oc.ctx.hf hChOB.expr_mem hChONI
    hStCOLt hAncPaCO (ancLoopEnvOk_of_anc hStAncCO accO.hAncLV) (hChOB.expr_sym_eq.symm ▸ hRawStCO) hEvStCO
  have hParStLt := LoopNest.Ancestor_lt_size hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt) (hPaB.storeAt_eq.symm ▸ hStLcaPar)
  have hIdxWO : idxW < accW.sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpW).1; have := hSfWP.inputs_len; omega
  have hInpWP := hSfWP.inputProps idxW sinpW accW.sf.orig.inputs[idxW] hSinpW (List.getElem?_eq_getElem hIdxWO)
  have hSlW : ∀ d e, sinpW.outputSlice[d]? = some (some e) → evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv e = .ok (accW.coord.getD d 0) := by
    intro d e hde
    have hGet := (evalOptIntExprList_getElem_iff hInpWP.outputSlice_safe.1).mp hEvOSW
    have hdLt : d < slValsW.length := by have := (List.getElem?_eq_some_iff.mp hde).1; omega
    have hIt := hGet.2 d (some e) slValsW[d] hde (List.getElem?_eq_getElem hdLt)
    cases hV : slValsW[d] with
    | none => rw [hV] at hIt; exact False.elim hIt
    | some v => rw [hV] at hIt; rw [hSlEqW d v (by rw [List.getElem?_eq_getElem hdLt, hV])]; exact hIt
  exact multiInput_bwd_contra accO.hAg0 hEO hChOF hPaF hSfOF hOutsO hSinpO hSinpW hIdxNe hBwdO hUnpO hMutCO
    hParStLt (hChOB.expr_sym_eq ▸ hRawCOAtPa) hEvCOAtPa (hSubCO _ hcStCO) hSlW hEvOCW hcOCW
    (fun d hd => (hEqLca d hd).symm)

/-- Helper for `lca_write_vs_self_or_fwd_contra`: push either side (direct write/read at `lca` or
    all-forward chain to `lca`) into `rawBoundsAt oc.rRoot lca`, plus `curBoundsAt` on writes and
    `FuncDepPath` on reads. -/
private theorem DisjCtx.lca_self_or_fwd_side {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    {lca : Var} {lcaExpr : BufferExpr} {prodLca : Func} {g : Coord → Coord}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    (hfbLca : oc.ctx.spec.findBuffer? lca = some lcaExpr)
    (hProdLca : oc.ctx.spec.findProducer? lca = some prodLca)
    (hProdLcaR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodLca.id))
    (hStLcaPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt lca) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hMut : IsMutableRoot oc.ctx acc.bufSym) (hCh : ChainMapRel oc.ctx acc.bufSym lca g)
    (hOr : (acc.isWrite = true ∧ acc.bufSym = lca ∧ ∀ c, g c = c) ∨ acc.bufSym = lca ∨ ChainAllFwd oc.ctx hCh) :
    (∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot lca = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw ∧
      MathBuf.CoordInOptBox eRaw (g acc.coord)) ∧
    (acc.isWrite = true → acc.bufSym = lca ∧ (∀ c, g c = c) ∧ acc.sf.orig = prodLca ∧
      ∃ curB eCur, oc.ctx.fp.curBoundsAt oc.rRoot lca = some curB ∧
        evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) curB = .ok eCur ∧
        MathBuf.CoordInOptBox eCur (g acc.coord)) ∧
    (acc.isWrite = false → FuncDepPath oc.ctx.spec prodLca acc.sf.orig) := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbLca
  have hProdLcaM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdLca).1
  have hSfP := oc.ctx.ha.sanFuncs_props acc.sf acc.hSfMem
  have hniLca : lcaExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdLca
    obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn; exact hNP prodLca hfM o ho (hoEq.trans hbM.2.symm)
  have hWPart : acc.isWrite = true → acc.bufSym = lca ∧ (∀ c, g c = c) ∧ acc.sf.orig = prodLca ∧
      ∃ curB eCur, oc.ctx.fp.curBoundsAt oc.rRoot lca = some curB ∧
        evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) curB = .ok eCur ∧
        MathBuf.CoordInOptBox eCur (g acc.coord) := fun hW => by
    have hEq : acc.bufSym = lca := by
      rcases hOr with ⟨_, h, _⟩ | h | hF
      · exact h
      · exact h
      · cases hF with
        | refl _ => rfl
        | @step _ _ _ _ _ _ hE _ hFwd _ =>
          have hB := written_buf_no_fwd_edge D.hNotSerial acc hW (D.root_storeAt_anc_par acc hMut) hE.1
          rw [hFwd] at hB; cases hB
    have hG : ∀ c, g c = c := fun c => chainMapRel_unique (hEq ▸ hCh) (.refl lca) c
    obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc.hWriteProps hW
    have hP : oc.ctx.spec.findProducer? lca = some acc.sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, hoM, hoEq.trans hEq⟩
    obtain ⟨curB, eCur, hCB, hEvC, hcC⟩ := D.cur_to_cur_at_rRoot acc hW
    exact ⟨hEq, hG, Option.some.inj (hP.symm.trans hProdLca), curB, eCur, hEq ▸ hCB, hEvC, by rw [hG acc.coord]; exact hcC⟩
  have hAllF : acc.isWrite = false → ChainAllFwd oc.ctx hCh := fun hRead => by
    rcases hOr with ⟨hT, _⟩ | hEq | hF
    · rw [hRead] at hT; cases hT
    · cases hCh with
      | refl _ => exact .refl _
      | step hE hRest =>
        exfalso
        have h1 := (oc.ctx.hal.acyclic _ _ _ ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1)).1
        have h2 := chainMapRel_depth_le hRest; rw [hEq] at h1; omega
    · exact hF
  refine ⟨?_, hWPart, fun hRead => ?_⟩
  · cases hW : acc.isWrite with
    | true =>
      obtain ⟨_, _, _, curB, eCur, hCB, hEvC, hcC⟩ := hWPart hW
      obtain ⟨rawB, eRaw, hRB, hEvR, hSubR⟩ := eval_rawBounds_of_curBounds oc.ctx.hf hbM.1 hniLca
        (hbM.2.symm ▸ hProdLca) oc.hRootLt hProdLcaR (D.foldIntEnv_at_rRoot acc) (D.ancLoopEnvOk_at_rRoot acc)
        (hbM.2.symm ▸ hCB) hEvC
      exact ⟨rawB, eRaw, hbM.2 ▸ hRB, hEvR, hSubR _ hcC⟩
    | false =>
      obtain ⟨fU, hProdU, hDepLU, hInR⟩ := fwd_chain_dep_and_inRoot (hAllF hW) hProdLca
      have hfUM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU).1
      obtain ⟨⟨inp, hInM, hInEq⟩, _⟩ := acc.hReadProps hW
      have hDepUEnd : FuncDepPath oc.ctx.spec fU acc.sf.orig :=
        .step hfUM hSfP.orig_mem ⟨inp, hInM, hInEq ▸ hProdU⟩ (.refl _ hSfP.orig_mem)
      have hProdUR := scope_dag_convex hv oc.hRootLt hProdLcaM hfUM hSfP.orig_mem hDepLU hDepUEnd hProdLcaR (acc.hComp.symm ▸ acc.hAncRoot)
      exact D.push_chain_to_rRoot acc hMut hCh
        (hInR acc.sf.orig hSfP.orig_mem hDepUEnd hProdLcaR (acc.hComp.symm ▸ acc.hAncRoot)).1 hStLcaPar ⟨fU, hProdU, hProdUR⟩
  · obtain ⟨fU, hProdU, hDepLU, _⟩ := fwd_chain_dep_and_inRoot (hAllF hRead) hProdLca
    have hfUM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdU).1
    obtain ⟨⟨inp, hInM, hInEq⟩, _⟩ := acc.hReadProps hRead
    exact funcDepPath_trans hDepLU (.step hfUM hSfP.orig_mem ⟨inp, hInM, hInEq ▸ hProdU⟩ (.refl _ hSfP.orig_mem))

/-- Case B3a/B3b helper: `accW` writes `lca` directly, while `accO` either accesses `lca` directly or
    through an all-forward chain `accO.bufSym →* lca`. Handles Mode 1 & Mode 2 (including slid `lca`). -/
private theorem DisjCtx.lca_write_vs_self_or_fwd_contra {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    (hMode2 : ∀ ps, oc.pipe? = some ps → w₁ - w₂ < ps.S ∧
      ∀ t₁ t₂, acc₁.tag? = some t₁ → acc₂.tag? = some t₂ → t₁.s < t₂.s)
    {lca : Var} {lcaExpr : BufferExpr} {g₁ g₂ : Coord → Coord}
    (hfbLca : oc.ctx.spec.findBuffer? lca = some lcaExpr)
    (hStLcaPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt lca) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hMut1 : IsMutableRoot oc.ctx acc₁.bufSym) (hMut2 : IsMutableRoot oc.ctx acc₂.bufSym)
    (hCh1 : ChainMapRel oc.ctx acc₁.bufSym lca g₁) (hCh2 : ChainMapRel oc.ctx acc₂.bufSym lca g₂)
    (hEqLca : ∀ d < lcaExpr.dims.length, (g₁ acc₁.coord).getD d 0 = (g₂ acc₂.coord).getD d 0)
    (hCase : (acc₁.isWrite = true ∧ acc₁.bufSym = lca ∧ (∀ c, g₁ c = c) ∧ (acc₂.bufSym = lca ∨ ChainAllFwd oc.ctx hCh2)) ∨
             (acc₂.isWrite = true ∧ acc₂.bufSym = lca ∧ (∀ c, g₂ c = c) ∧ (acc₁.bufSym = lca ∨ ChainAllFwd oc.ctx hCh1))) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hProdLca : ∃ prodLca, oc.ctx.spec.findProducer? lca = some prodLca ∧
      oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodLca.id) := by
    rcases hCase with ⟨hW1, hEq1, _, _⟩ | ⟨hW2, hEq2, _, _⟩
    · obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc₁.hWriteProps hW1
      exact ⟨acc₁.sf.orig, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
        ⟨(oc.ctx.ha.sanFuncs_props acc₁.sf acc₁.hSfMem).orig_mem, o, hoM, hoEq.trans hEq1⟩, acc₁.hComp.symm ▸ acc₁.hAncRoot⟩
    · obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc₂.hWriteProps hW2
      exact ⟨acc₂.sf.orig, (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
        ⟨(oc.ctx.ha.sanFuncs_props acc₂.sf acc₂.hSfMem).orig_mem, o, hoM, hoEq.trans hEq2⟩, acc₂.hComp.symm ▸ acc₂.hAncRoot⟩
  obtain ⟨prodLca, hProdLca, hProdLcaR⟩ := hProdLca
  have hProdLcaM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdLca).1
  obtain ⟨⟨rawB, eRaw1, hRaw1, hEvRaw1, hcRaw1⟩, hW1Part, hR1Dep⟩ :=
    D.lca_self_or_fwd_side acc₁ hfbLca hProdLca hProdLcaR hStLcaPar hMut1 hCh1
      (hCase.elim (fun ⟨a, b, c, _⟩ => .inl ⟨a, b, c⟩) (fun ⟨_, _, _, d⟩ => .inr d))
  obtain ⟨⟨rawB2, eRaw2, hRaw2, hEvRaw2, hcRaw2⟩, hW2Part, _⟩ :=
    D.lca_self_or_fwd_side acc₂ hfbLca hProdLca hProdLcaR hStLcaPar hMut2 hCh2
      (hCase.elim (fun ⟨_, _, _, d⟩ => .inr d) (fun ⟨a, b, c, _⟩ => .inl ⟨a, b, c⟩))
  rw [hRaw1, Option.some.injEq] at hRaw2; subst rawB2
  by_cases hNotSlid : D.sciRoot.syncStages < 2 ∨ ∀ si, oc.ctx.fp.slideInfoOf lca = some si → si.loopRef ≠ oc.rRoot
  · exact D.rawBounds_at_rRoot_disjoint hfbLca hProdLca hStLcaPar hProdLcaR hNotSlid hw1 hw2 hWlt
      hRaw1 hEvRaw1 hEvRaw2 hcRaw1 hcRaw2 hEqLca
  · push Not at hNotSlid
    obtain ⟨hS2, si, hSl, hSiR⟩ := hNotSlid
    obtain ⟨ps, hPipe, _⟩ := D.hMode.resolve_left (fun ⟨_, _, h0, _⟩ => by omega)
    obtain ⟨_, hStageLt⟩ := hMode2 ps hPipe
    obtain ⟨t1, ht1⟩ := Option.isSome_iff_exists.mp (acc₁.hTagF.1 (by simp [hPipe]))
    obtain ⟨t2, ht2⟩ := Option.isSome_iff_exists.mp (acc₂.hTagF.1 (by simp [hPipe]))
    have hTopLt : t1.topIdx < t2.topIdx :=
      mode2_stage_idx_lt (hStageLt t1 t2 ht1 ht2) ((Option.some.inj (t2.hPipe.symm.trans hPipe)) ▸ t2.hs)
        ((Option.some.inj (t1.hPipe.symm.trans hPipe)) ▸ t1.hRange)
        ((Option.some.inj (t2.hPipe.symm.trans hPipe)) ▸ t2.hRange)
    have hM1 := acc₁.hTagF.2 t1 ht1; have hM2 := acc₂.hTagF.2 t2 ht2
    rcases hCase with ⟨hW1, _, _, _⟩ | ⟨hW2, _, _, _⟩
    · obtain ⟨_, _, _, curB, eCur1, hCur1, hEvCur1, hcCur1⟩ := hW1Part hW1
      exact D.slid_at_rRoot_disjoint hfbLca hSl hSiR hw1 hw2 hWlt hRaw1 hCur1 hEvCur1 hEvRaw2 hcCur1 hcRaw2 hEqLca
    · obtain ⟨_, _, hSf2Eq, _⟩ := hW2Part hW2
      cases hW1 : acc₁.isWrite with
      | true =>
        obtain ⟨_, _, hSf1Eq, _⟩ := hW1Part hW1
        have := stageTagMatchesFunc_unique_topIdx acc₁.hrLt hM1 (by rw [← acc₁.hComp, hSf1Eq, ← hSf2Eq, acc₂.hComp]; exact hM2)
        omega
      | false =>
        have := scope_dep_topIdx_le hProdLcaM (oc.ctx.ha.sanFuncs_props acc₁.sf acc₁.hSfMem).orig_mem
          (hR1Dep hW1) hProdLcaR (acc₁.hComp.symm ▸ acc₁.hAncRoot)
          (by rw [← hSf2Eq, acc₂.hComp]; exact hM2) (by rw [acc₁.hComp]; exact hM1)
        omega

/-- Case B1 (`lca ≠ accW.bufSym`, `lca ≠ accO.bufSym`, `storeAt lca ≤ parentOf oc.rRoot`) &
    Case B2-read (`lca = accO.bufSym`, `accO.isWrite = false`, `accW.bufSym ≠ lca`). -/
private theorem DisjCtx.lca_bwd_write_branch_contra {oc : OracleLoopCtx} (D : DisjCtx oc)
    {wW wO : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hwW : wW < D.iters.length) (hwO : wO < D.iters.length) (hWNe : wW ≠ wO)
    (accW : OuterAccessSpec oc wW (D.envRawRoot wW) idOpt key hRef)
    (accO : OuterAccessSpec oc wO (D.envRawRoot wO) idOpt key hRef)
    (hWW : accW.isWrite = true)
    (hMutW : IsMutableRoot oc.ctx accW.bufSym) (hMutO : IsMutableRoot oc.ctx accO.bufSym)
    {lca cW : Var} {lcaExpr : BufferExpr} {pa : BufferNode}
    {trW : AliasTransform} {eFW pFW gO : Coord → Coord}
    (hfbLca : oc.ctx.spec.findBuffer? lca = some lcaExpr)
    (hPaF : oc.ctx.ap.findNode? lca = some pa)
    (hStLcaPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt lca) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hPW : ChainMapRel oc.ctx accW.bufSym cW pFW) (hEW : EdgeMapRel oc.ctx cW lca trW eFW)
    (hAllBwdW : ChainAllBwd oc.ctx (chainMapRel_trans hPW (.step hEW (.refl lca))))
    (_hChO : ChainMapRel oc.ctx accO.bufSym lca gO)
    (hEqLca : ∀ d < lcaExpr.dims.length, (eFW (pFW accW.coord)).getD d 0 = (gO accO.coord).getD d 0)
    (hOBranch : (accO.bufSym = lca ∧ accO.isWrite = false ∧ ∀ c, gO c = c) ∨
      ∃ cO trO eFO pFO, cW ≠ cO ∧ ChainMapRel oc.ctx accO.bufSym cO pFO ∧
        EdgeMapRel oc.ctx cO lca trO eFO ∧ (∀ c, gO c = eFO (pFO c))) : False := by
  have hv := oc.ctx.ha.resolved_valid
  have hPaB := findNode?_basic oc.ctx.hf hPaF
  have hPaEq : pa.expr = lcaExpr := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩).symm.trans hfbLca)
  have hChW : ChainMapRel oc.ctx accW.bufSym lca (fun c => eFW (pFW c)) := chainMapRel_trans hPW (ChainMapRel.step (rF := id) hEW (.refl lca))
  have hMemW := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hEW.1
  obtain ⟨chW, pa', sfW, sinpW, oW, hChWF, hPaF', hSfWF, hOutsW, hSinpW, epW⟩ := (oc.ctx.hal.edges_valid cW lca trW hMemW).unpack
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  have hBwdW : trW.isForward = false :=
    chainAllBwd_first_bwd hEW (.refl lca) (chainAllBwd_split hPW (ChainMapRel.step (rF := id) hEW (.refl lca)) hChW hAllBwdW).2
  have hMutLca : IsMutableRoot oc.ctx lca := (isMutableRoot_of_chain hChW).mp hMutW
  have hLcaNotSlid : ∀ si, oc.ctx.fp.slideInfoOf lca = some si → si.loopRef ≠ oc.rRoot :=
    fun si hSl => not_slid_of_bwd_child epW (by rw [hfbLca]; rfl) hMutLca hBwdW si hSl oc.rRoot
  obtain ⟨⟨oAccW, hoAccWM, hoAccWEq⟩, _, _⟩ := accW.hWriteProps hWW
  have hSfAccWP := oc.ctx.ha.sanFuncs_props accW.sf accW.hSfMem
  have hProdAccW : oc.ctx.spec.findProducer? accW.bufSym = some accW.sf.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfAccWP.orig_mem, oAccW, hoAccWM, hoAccWEq⟩
  obtain ⟨prodLca, hProdLca, hDepWLca, hWInRFn⟩ := bwd_chain_dep_and_inRoot hAllBwdW hProdAccW
  have hProdLcaM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdLca).1
  have hViaRRoot : FuncDepPath oc.ctx.spec prodLca accO.sf.orig →
      (oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodLca.id) →
        ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot lca = some rawB ∧
          evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot wO) rawB = .ok eRaw ∧
          MathBuf.CoordInOptBox eRaw (gO accO.coord)) → False := fun hDepLcaO hOAtR => by
    have hSfOP := oc.ctx.ha.sanFuncs_props accO.sf accO.hSfMem
    have hProdLcaR := scope_dag_convex hv oc.hRootLt hSfAccWP.orig_mem hProdLcaM hSfOP.orig_mem hDepWLca hDepLcaO
      (accW.hComp.symm ▸ accW.hAncRoot) (accO.hComp.symm ▸ accO.hAncRoot)
    have hWInR := hWInRFn accO.sf.orig hSfOP.orig_mem hDepLcaO (accW.hComp.symm ▸ accW.hAncRoot) (accO.hComp.symm ▸ accO.hAncRoot)
    obtain ⟨rawB, eRawW, hRawW, hEvRawW, hcRawW⟩ := D.push_chain_to_rRoot accW hMutW hChW hWInR hStLcaPar
      ⟨accW.sf.orig, hProdAccW, accW.hComp.symm ▸ accW.hAncRoot⟩
    obtain ⟨rawB2, eRawO, hRawO, hEvRawO, hcRawO⟩ := hOAtR hProdLcaR
    rw [hRawW, Option.some.injEq] at hRawO; subst rawB2
    rcases Nat.lt_or_gt_of_ne hWNe with hWltO | hOltW
    · exact D.rawBounds_at_rRoot_disjoint hfbLca hProdLca hStLcaPar hProdLcaR (.inr hLcaNotSlid) hwO hwW hWltO
        hRawW hEvRawO hEvRawW hcRawO hcRawW (fun d hd => (hEqLca d hd).symm)
    · exact D.rawBounds_at_rRoot_disjoint hfbLca hProdLca hStLcaPar hProdLcaR (.inr hLcaNotSlid) hwW hwO hOltW
        hRawW hEvRawW hEvRawO hcRawW hcRawO hEqLca
  rcases hOBranch with ⟨hOBuf, hORead, hGId⟩ | ⟨cO, trO, eFO, pFO, hCNe, hPO, hEO, hGOEq⟩
  · -- Case B2-read (`accO` reads `lca` directly)
    have hSfOP := oc.ctx.ha.sanFuncs_props accO.sf accO.hSfMem
    obtain ⟨⟨inp, hInM, hInEq⟩, hORP⟩ := accO.hReadProps hORead
    refine hViaRRoot (.step hProdLcaM hSfOP.orig_mem ⟨inp, hInM, by rw [hInEq, hOBuf]; exact hProdLca⟩ (.refl _ hSfOP.orig_mem)) fun hProdLcaR => ?_
    obtain ⟨rawB, eRawO, hRawO, hEvRawO⟩ := D.eval_rawBounds_at_rRoot accO (hOBuf ▸ accO.hFindBuf) hProdLca hProdLcaR
      (hOBuf ▸ isDeclaredBuf_of_acc accO) (hOBuf ▸ hMutO)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbLca
    obtain ⟨rB', _, hRB', _, _, _, hSafeR, _, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt lcaExpr hbM.1
    rw [hbM.2, hRawO, Option.some.injEq] at hRB'; subst rB'
    have hniLca : lca ∉ oc.ctx.spec.inputs := fun hIn => by
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdLca
      obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn; exact hNP prodLca hfM o ho hoEq
    have hncLca : accO.bufExpr.constant.isNone = true := by
      have hEqE : accO.bufExpr = lcaExpr := Option.some.inj ((hOBuf ▸ accO.hFindBuf).symm.trans hfbLca)
      rw [hEqE]; obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdLca
      cases hcb : lcaExpr.constant with
      | none => rfl
      | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets lcaExpr hbM.1).2.2 (by simp [hcb]) prodLca hfM o ho)
    exact ⟨rawB, eRawO, hRawO, hEvRawO, by
      rw [hGId accO.coord]
      exact hORP hMutO (hOBuf.symm ▸ hniLca) hncLca prodLca (hOBuf.symm ▸ hProdLca) oc.rRoot accO.hAncRoot hProdLcaR
        rawB eRawO (hOBuf.symm ▸ hRawO) ((evalPureBox_agreeOn_foldScope hSafeR accO.hAgRoot).trans hEvRawO)⟩
  · -- Case B1 (`cW ≠ cO`)
    cases hDirO : trO.isForward with
    | true =>
      obtain ⟨hFullO, hAllFO⟩ := chainAllFwd_of_last_fwd hPO hEO hDirO
      have hORead : accO.isWrite = false := by
        cases hWO : accO.isWrite with
        | false => rfl
        | true =>
          exfalso
          have hAux : ∀ {a b : Var} {f : Coord → Coord} {hC : ChainMapRel oc.ctx a b f},
              ChainAllFwd oc.ctx hC → a ≠ b → ∃ p tr, oc.ctx.al.forest.parentOf? a = some (p, tr) ∧ tr.isForward = true := by
            intro a b f hC hF; induction hF with
            | refl _ => intro hNe; exact absurd rfl hNe
            | @step v p' _ tr' _ _ hE' _ hF' _ => intro _; exact ⟨p', tr', hE'.1, hF'⟩
          have hNe : accO.bufSym ≠ lca := fun hEq => by
            have h1 := chainMapRel_depth_le hPO
            have h2 := (oc.ctx.hal.acyclic cO lca trO ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hEO.1)).1
            rw [hEq] at h1; omega
          obtain ⟨_, _, hPar0, hFwd0⟩ := hAux hAllFO hNe
          have hB := written_buf_no_fwd_edge D.hNotSerial accO hWO (D.root_storeAt_anc_par accO hMutO) hPar0
          rw [hFwd0] at hB; cases hB
      have hSfOP := oc.ctx.ha.sanFuncs_props accO.sf accO.hSfMem
      obtain ⟨fUO, hProdUO, hDepLcaU, hOInRFn⟩ := fwd_chain_dep_and_inRoot hAllFO hProdLca
      have hfUOM := ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdUO).1
      obtain ⟨⟨inp, hInM, hInEq⟩, _⟩ := accO.hReadProps hORead
      have hDepUEnd : FuncDepPath oc.ctx.spec fUO accO.sf.orig :=
        .step hfUOM hSfOP.orig_mem ⟨inp, hInM, hInEq ▸ hProdUO⟩ (.refl _ hSfOP.orig_mem)
      refine hViaRRoot (funcDepPath_trans hDepLcaU hDepUEnd) fun hProdLcaR => ?_
      have hProdUOR := scope_dag_convex hv oc.hRootLt hProdLcaM hfUOM hSfOP.orig_mem hDepLcaU hDepUEnd hProdLcaR (accO.hComp.symm ▸ accO.hAncRoot)
      have hOInR := (hOInRFn accO.sf.orig hSfOP.orig_mem hDepUEnd hProdLcaR (accO.hComp.symm ▸ accO.hAncRoot)).1
      obtain ⟨rawB, eRawO, hRawO, hEvRawO, hcRawO⟩ := D.push_chain_to_rRoot accO hMutO hFullO hOInR hStLcaPar ⟨fUO, hProdUO, hProdUOR⟩
      exact ⟨rawB, eRawO, hRawO, hEvRawO, by rw [hGOEq accO.coord]; exact hcRawO⟩
    | false =>
      have hMemO := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hEO.1
      obtain ⟨chO, pa'', sfO, sinpO, oO, hChOF, hPaF'', hSfOF, hOutsO, hSinpO, epO⟩ := (oc.ctx.hal.edges_valid cO lca trO hMemO).unpack
      rw [hPaF, Option.some.injEq] at hPaF''; subst pa''
      have hSfWP := oc.ctx.ha.sanFuncs_props sfW (List.mem_of_find?_eq_some hSfWF)
      have hSfOP := oc.ctx.ha.sanFuncs_props sfO (List.mem_of_find?_eq_some hSfOF)
      have hOrigEq : sfO.orig = sfW.orig := Option.some.inj (
        ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfOP.orig_mem, oO, by simp [hOutsO], epO.bwd_out_buf hDirO⟩).symm.trans
        ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfWP.orig_mem, oW, by simp [hOutsW], epW.bwd_out_buf hBwdW⟩))
      have hIdO : sfO.orig.id = trO.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == trO.copyFunc) hSfOF)
      have hSfEq : sfO = sfW := findSanFunc?_eq_of_mem oc.ctx.ha (List.mem_of_find?_eq_some hSfWF) (by rw [← hOrigEq, hIdO]; exact hSfOF)
      subst sfO
      obtain ⟨_, hKindW⟩ := epW.kind_copy; obtain ⟨_, hKindO⟩ := epO.kind_copy
      have hPadEq : trW.isPadded = trO.isPadded := by rw [hKindW, FuncKind.copy.injEq] at hKindO; exact hKindO.2
      have hUnpW : trW.isPadded = false := by
        cases hP : trW.isPadded with
        | false => rfl
        | true => exact absurd (oc.ctx.hal.tree_at_most_one_padded cW lca trW cO lca trO hMemW hMemO rfl hP (hPadEq ▸ hP)) hCNe
      have hIdxNe : trO.inputIdx ≠ trW.inputIdx := fun hEq => by
        rw [hEq, hSinpW, Option.some.injEq] at hSinpO; subst sinpO
        exact hCNe ((epW.bwd_sinp_buf hBwdW).symm.trans (epO.bwd_sinp_buf hDirO))
      have hParStLt := LoopNest.Ancestor_lt_size hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt) (hPaB.storeAt_eq.symm ▸ hStLcaPar)
      have hPushToPa : ∀ {w'} {c : Var} {ch : BufferNode} {tr : AliasTransform} {eF pF : Coord → Coord}
          (acc : OuterAccessSpec oc w' (D.envRawRoot w') idOpt key hRef),
          IsMutableRoot oc.ctx acc.bufSym → ChainMapRel oc.ctx acc.bufSym c pF →
          EdgeMapRel oc.ctx c lca tr eF → oc.ctx.ap.findNode? c = some ch →
          ∃ rawC eC, oc.ctx.fp.rawBoundsAt pa.storeAt c = some rawC ∧
            evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawC = .ok eC ∧
            MathBuf.CoordInOptBox eC (pF acc.coord) := fun {w'} {c} {ch} {tr} {eF} {pF} acc hM hP hE hChF => by
        obtain ⟨rSt, eSt, hRSt, hEvSt, hcSt⟩ := D.push_chain_to_storeAt acc hM hP (by simp [hE.1])
        have hDeclC := isDeclaredBuf_of_chain acc hP (isDeclaredBuf_of_acc acc)
        have hStAncC := isDeclaredBuf_storeAt_anc acc.hrLt hDeclC
        have hStCLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hStAncC
        have hChB := findNode?_basic oc.ctx.hf hChF
        obtain ⟨ch', pa', _, _, _, hChF', hPaF', _, _, _, ep⟩ := (oc.ctx.hal.edges_valid c lca tr ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1)).unpack
        rw [hChF, Option.some.injEq] at hChF'; subst ch'; rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
        have hAncPaC : oc.ctx.spec.loops.Ancestor pa.storeAt (oc.ctx.ap.resolved.storeAt c) := by have := ep.storeAt_anc; rwa [hChB.storeAt_eq] at this
        have hChNI : ch.expr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
          have := hChB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr (hChB.expr_sym_eq ▸ hIn)] at this; cases this
        obtain ⟨rAtPa, eAtPa, hRAtPa, hEvAtPa, hSubAtPa⟩ := rawBounds_to_anc_any oc.ctx.hf hChB.expr_mem hChNI
          hStCLt hAncPaC (ancLoopEnvOk_of_anc hStAncC acc.hAncLV) (hChB.expr_sym_eq.symm ▸ hRSt) hEvSt
        exact ⟨rAtPa, eAtPa, hChB.expr_sym_eq ▸ hRAtPa, hEvAtPa, hSubAtPa _ hcSt⟩
      obtain ⟨rawCW, eCW, hRawCW, hEvCW, hcCW⟩ := hPushToPa accW hMutW hPW hEW hChWF
      obtain ⟨rawCO, eCO, hRawCO, hEvCO, hcCO⟩ := hPushToPa accO hMutO hPO hEO hChOF
      have hSlO := bwd_edge_outputSlice (coord := pFO accO.coord) hEO hChOF hPaF hSfOF hOutsO hSinpO hDirO
      obtain ⟨eOCO, hEvOCO, hcOCO⟩ := bwd_edge_outputCrop accO.hAg0 hEO hChOF hPaF hSfOF hOutsO hSinpO hDirO (hPadEq ▸ hUnpW)
        ((isMutableRoot_of_chain hPO).mp hMutO) hParStLt hRawCO hEvCO hcCO
      exact multiInput_bwd_contra accW.hAg0 hEW hChWF hPaF hSfWF hOutsW hSinpW hSinpO hIdxNe hBwdW hUnpW
        ((isMutableRoot_of_chain hPW).mp hMutW) hParStLt hRawCW hEvCW hcCW hSlO hEvOCO hcOCO
        (by intro d hd; rw [hPaEq] at hd; rw [← hGOEq accO.coord]; exact hEqLca d hd)

/-- **Main Outer Access Disjointness Theorem**: two outer (`idOpt.id < oc.N₀`) heap accesses from
    distinct workers `w₂ < w₁` to the same `(idOpt, key)`, where at least one is a write (and Mode-2
    stage/backpressure ordering holds when pipelined), yield `False`. -/
theorem DisjCtx.outerAccess_disjoint {oc : OracleLoopCtx} (D : DisjCtx oc)
    {w₁ w₂ : Nat} {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (hw1 : w₁ < D.iters.length) (hw2 : w₂ < D.iters.length) (hWlt : w₂ < w₁)
    (hLt0 : idOpt.id < oc.N₀) (hOM : OuterMetaInv oc.N₀ D.stPre.heap hRef)
    (acc₁ : OuterAccessSpec oc w₁ (D.envRawRoot w₁) idOpt key hRef)
    (acc₂ : OuterAccessSpec oc w₂ (D.envRawRoot w₂) idOpt key hRef)
    (hWrite : acc₁.isWrite = true ∨ acc₂.isWrite = true)
    (hMode2 : ∀ ps, oc.pipe? = some ps → w₁ - w₂ < ps.S ∧
      ∀ t₁ t₂, acc₁.tag? = some t₁ → acc₂.tag? = some t₂ → t₁.s < t₂.s) : False := by
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨rootSym, rootExpr, hR1, hR2, hfbR, hMut1, hMut2, hRootSt, hEqRoot⟩ :=
    D.root_coord_eq hw1 hw2 hWlt hLt0 hOM acc₁ acc₂ hWrite hMode2
  obtain ⟨lca, g₁, g₂, toR, hG1, hG2, hToR, hF1Eq, hF2Eq, hMeet⟩ := chain_split_at_lca (hR1 ▸ acc₁.hChain) (hR2 ▸ acc₂.hChain)
  have hDeclLca := isDeclaredBuf_of_chain acc₁ hG1 (isDeclaredBuf_of_acc acc₁)
  obtain ⟨lcaExpr, hfbLca⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hDeclLca)
  have hLcaM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbLca
  obtain ⟨paLca, hPaLcaF, _⟩ := oc.ctx.ha.nodes_complete lcaExpr hLcaM.1
  have hPaF : oc.ctx.ap.findNode? lca = some paLca := hLcaM.2 ▸ hPaLcaF
  have hRootM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbR
  obtain ⟨rnRoot, hRnRootF, hRnV⟩ := oc.ctx.ha.nodes_complete rootExpr hRootM.1
  by_cases hLcaInR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt lca)
  · exact D.lca_caseA_boundary_contra hw1 hw2 hWlt acc₁ acc₂ hWrite hR1 hR2 (hRootM.2 ▸ hRnRootF)
      hRnV.expr_eq hMut1 hMut2 hRootSt hG1 hG2 hToR hF1Eq hF2Eq hEqRoot hLcaInR
  · have hStAncLca := isDeclaredBuf_storeAt_anc acc₁.hrLt hDeclLca
    have hStLcaPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt lca) (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      by_cases hLe : oc.rRoot ≤ oc.ctx.ap.resolved.storeAt lca
      · exact False.elim (hLcaInR (LoopNest.Ancestor_of_common_desc hv.tree_wf acc₁.hrLt acc₁.hAncRoot hStAncLca hLe))
      · exact (LoopNest.Ancestor_parentOf_of_ne (fun h => hLcaInR (by rw [h]; exact .refl _))
          (LoopNest.Ancestor_of_common_desc hv.tree_wf acc₁.hrLt hStAncLca acc₁.hAncRoot (Nat.le_of_not_le hLe))).2
    have hPaExprEq : paLca.expr = lcaExpr := Option.some.inj (
      ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(findNode?_basic oc.ctx.hf hPaF).expr_mem,
        (findNode?_basic oc.ctx.hf hPaF).expr_sym_eq⟩).symm.trans hfbLca)
    have hEqLca : ∀ d < lcaExpr.dims.length, (g₁ acc₁.coord).getD d 0 = (g₂ acc₂.coord).getD d 0 := fun d hd =>
      chainMapRel_inj hToR hPaF (hRootM.2 ▸ hRnRootF)
        (fun j hj => by rw [← hF1Eq, ← hF2Eq]; exact hEqRoot j (hRnV.expr_eq ▸ hj)) d (hPaExprEq.symm ▸ hd)
    cases hMeet with
    | left_eq hU1Eq hG1Id =>
      cases hW1 : acc₁.isWrite with
      | true =>
        cases hG2 with
        | refl _ =>
          exact D.lca_write_vs_self_or_fwd_contra hw1 hw2 hWlt acc₁ acc₂ hMode2 hfbLca hStLcaPar hMut1 hMut2 hG1 (.refl _)
            hEqLca (.inl ⟨hW1, hU1Eq, hG1Id, .inl rfl⟩)
        | step hE2 hRest2 =>
          have hU2Ne : acc₂.bufSym ≠ lca := fun h => by
            subst h; have := (oc.ctx.hal.acyclic _ _ _ ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE2.1)).1
            have := chainMapRel_depth_le hRest2; omega
          obtain ⟨c₂, trL, eFL, pFL, hP2, hEL, hG2Eq, _, _⟩ := chain_split_last_edge (.step hE2 hRest2) hU2Ne
          cases hDir : trL.isForward with
          | true =>
            obtain ⟨hFull2, hAllF2⟩ := chainAllFwd_of_last_fwd hP2 hEL hDir
            exact D.lca_write_vs_self_or_fwd_contra hw1 hw2 hWlt acc₁ acc₂ hMode2 hfbLca hStLcaPar hMut1 hMut2 hG1 hFull2
              (fun d hd => by rw [← hG2Eq]; exact hEqLca d hd) (.inl ⟨hW1, hU1Eq, hG1Id, .inr hAllF2⟩)
          | false =>
            exact D.lca_write_vs_bwd_child_contra acc₁ acc₂ hW1 hMut2 hU1Eq hStLcaPar hP2 hEL hDir hPaF
              (fun d hd => by rw [hPaExprEq] at hd; rw [← hG1Id acc₁.coord, ← hG2Eq acc₂.coord]; exact hEqLca d hd)
      | false =>
        have hW2 : acc₂.isWrite = true := hWrite.resolve_left (by simp [hW1])
        cases hG2 with
        | refl _ =>
          exact D.lca_write_vs_self_or_fwd_contra hw1 hw2 hWlt acc₁ acc₂ hMode2 hfbLca hStLcaPar hMut1 hMut2 hG1 (.refl _)
            hEqLca (.inr ⟨hW2, rfl, (fun _ => rfl), .inl hU1Eq⟩)
        | step hE2 hRest2 =>
          have hU2Ne : acc₂.bufSym ≠ lca := fun h => by
            subst h; have := (oc.ctx.hal.acyclic _ _ _ ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE2.1)).1
            have := chainMapRel_depth_le hRest2; omega
          obtain ⟨c₂, trL, eFL, pFL, hP2, hEL, hG2Eq, _, _⟩ := chain_split_last_edge (.step hE2 hRest2) hU2Ne
          have hAllB2 := chainAllBwd_of_first_bwd (chainMapRel_trans hP2 (.step hEL (.refl lca)))
            (fun _ _ hP => written_buf_no_fwd_edge D.hNotSerial acc₂ hW2 (hR2.symm ▸ hRootSt) hP)
          exact D.lca_bwd_write_branch_contra hw2 hw1 (Nat.ne_of_lt hWlt) acc₂ acc₁ hW2 hMut2 hMut1
            hfbLca hPaF hStLcaPar hP2 hEL hAllB2 hG1 (fun d hd => by rw [← hG2Eq acc₂.coord]; exact (hEqLca d hd).symm)
            (.inl ⟨hU1Eq, hW1, hG1Id⟩)
    | right_eq hU2Eq hG2Id =>
      cases hW2 : acc₂.isWrite with
      | true =>
        cases hG1 with
        | refl _ =>
          exact D.lca_write_vs_self_or_fwd_contra hw1 hw2 hWlt acc₁ acc₂ hMode2 hfbLca hStLcaPar hMut1 hMut2 (.refl _) hG2
            hEqLca (.inr ⟨hW2, hU2Eq, hG2Id, .inl rfl⟩)
        | step hE1 hRest1 =>
          have hU1Ne : acc₁.bufSym ≠ lca := fun h => by
            subst h; have := (oc.ctx.hal.acyclic _ _ _ ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE1.1)).1
            have := chainMapRel_depth_le hRest1; omega
          obtain ⟨c₁, trL, eFL, pFL, hP1, hEL, hG1Eq, _, _⟩ := chain_split_last_edge (.step hE1 hRest1) hU1Ne
          cases hDir : trL.isForward with
          | true =>
            obtain ⟨hFull1, hAllF1⟩ := chainAllFwd_of_last_fwd hP1 hEL hDir
            exact D.lca_write_vs_self_or_fwd_contra hw1 hw2 hWlt acc₁ acc₂ hMode2 hfbLca hStLcaPar hMut1 hMut2 hFull1 hG2
              (fun d hd => by rw [← hG1Eq]; exact hEqLca d hd) (.inr ⟨hW2, hU2Eq, hG2Id, .inr hAllF1⟩)
          | false =>
            exact D.lca_write_vs_bwd_child_contra acc₂ acc₁ hW2 hMut1 hU2Eq hStLcaPar hP1 hEL hDir hPaF
              (fun d hd => by rw [hPaExprEq] at hd; rw [← hG2Id acc₂.coord, ← hG1Eq acc₁.coord]; exact (hEqLca d hd).symm)
      | false =>
        have hW1 : acc₁.isWrite = true := hWrite.resolve_right (by simp [hW2])
        cases hG1 with
        | refl _ =>
          exact D.lca_write_vs_self_or_fwd_contra hw1 hw2 hWlt acc₁ acc₂ hMode2 hfbLca hStLcaPar hMut1 hMut2 (.refl _) hG2
            hEqLca (.inl ⟨hW1, rfl, (fun _ => rfl), .inl hU2Eq⟩)
        | step hE1 hRest1 =>
          have hU1Ne : acc₁.bufSym ≠ lca := fun h => by
            subst h; have := (oc.ctx.hal.acyclic _ _ _ ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE1.1)).1
            have := chainMapRel_depth_le hRest1; omega
          obtain ⟨c₁, trL, eFL, pFL, hP1, hEL, hG1Eq, _, _⟩ := chain_split_last_edge (.step hE1 hRest1) hU1Ne
          have hAllB1 := chainAllBwd_of_first_bwd (chainMapRel_trans hP1 (.step hEL (.refl lca)))
            (fun _ _ hP => written_buf_no_fwd_edge D.hNotSerial acc₁ hW1 (hR1.symm ▸ hRootSt) hP)
          exact D.lca_bwd_write_branch_contra hw1 hw2 (Nat.ne_of_gt hWlt) acc₁ acc₂ hW1 hMut1 hMut2
            hfbLca hPaF hStLcaPar hP1 hEL hAllB1 hG2 (fun d hd => by rw [← hG1Eq acc₁.coord]; exact hEqLca d hd)
            (.inl ⟨hU2Eq, hW2, hG2Id⟩)
    | distinct c₁ c₂ tr₁ tr₂ eF₁ eF₂ pF₁ pF₂ hCNe hP1 hE1 hG1Eq hP2 hE2 hG2Eq =>
      rcases hWrite with hW1 | hW2
      · have hAllB1 := chainAllBwd_of_first_bwd (chainMapRel_trans hP1 (.step hE1 (.refl lca)))
          (fun _ _ hP => written_buf_no_fwd_edge D.hNotSerial acc₁ hW1 (hR1.symm ▸ hRootSt) hP)
        exact D.lca_bwd_write_branch_contra hw1 hw2 (Nat.ne_of_gt hWlt) acc₁ acc₂ hW1 hMut1 hMut2
          hfbLca hPaF hStLcaPar hP1 hE1 hAllB1 hG2 (fun d hd => by rw [← hG1Eq acc₁.coord]; exact hEqLca d hd)
          (.inr ⟨c₂, tr₂, eF₂, pF₂, hCNe, hP2, hE2, hG2Eq⟩)
      · have hAllB2 := chainAllBwd_of_first_bwd (chainMapRel_trans hP2 (.step hE2 (.refl lca)))
          (fun _ _ hP => written_buf_no_fwd_edge D.hNotSerial acc₂ hW2 (hR2.symm ▸ hRootSt) hP)
        exact D.lca_bwd_write_branch_contra hw2 hw1 (Nat.ne_of_lt hWlt) acc₂ acc₁ hW2 hMut2 hMut1
          hfbLca hPaF hStLcaPar hP2 hE2 hAllB2 hG1 (fun d hd => by rw [← hG2Eq acc₂.coord]; exact (hEqLca d hd).symm)
          (.inr ⟨c₁, tr₁, eF₁, pF₁, hCNe.symm, hP1, hE1, hG1Eq⟩)

end Slinky.Builder
