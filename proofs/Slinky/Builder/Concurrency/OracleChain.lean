/-
Static alias-chain coordinate maps (`EdgeMapRel`, `ChainMapRel`, `chainMapRel_lca`),
outer root classification (`OuterRootInfo`, `outerRootInfo_same_alloc_eq`), and outer buffer view
semantics (`OuterBufView`) for the concurrent swap oracle.
-/

module

public import Slinky.Builder.Concurrency.OracleLocal

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Static `EdgeMapRel` & `ChainMapRel` (with LCA Decomposition) -/

/-- Static one-edge alias coordinate map evaluated under `ctx.sanEnv`. -/
def EdgeMapRel (ctx : SimCtx) (child parent : Var) (tr : AliasTransform) (f : Coord → Coord) : Prop :=
  ctx.al.forest.parentOf? child = some (parent, tr) ∧
  ∃ pNode offVals sliceVals,
    ctx.ap.findNode? parent = some pNode ∧
    tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals ∧
    (tr.outputSlice.mapM (fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some)) = .ok sliceVals ∧
    ∀ c, f c = evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c

theorem edgeMapRel_unique {ctx : SimCtx} {v p₁ p₂ : Var} {tr₁ tr₂ : AliasTransform}
    {f₁ f₂ : Coord → Coord}
    (h1 : EdgeMapRel ctx v p₁ tr₁ f₁) (h2 : EdgeMapRel ctx v p₂ tr₂ f₂) :
    p₁ = p₂ ∧ tr₁ = tr₂ ∧ ∀ c, f₁ c = f₂ c := by
  have hP := h1.1.symm.trans h2.1
  simp only [Option.some.injEq, Prod.mk.injEq] at hP
  rcases hP with ⟨rfl, rfl⟩
  obtain ⟨pN1, o1, s1, hN1, hO1, hS1, hF1⟩ := h1.2
  obtain ⟨pN2, o2, s2, hN2, hO2, hS2, hF2⟩ := h2.2
  cases Option.some.inj (hN1.symm.trans hN2)
  cases Except.ok.inj (hO1.symm.trans hO2)
  cases Except.ok.inj (hS1.symm.trans hS2)
  exact ⟨rfl, rfl, fun c => (hF1 c).trans (hF2 c).symm⟩

/-- Reflexive-transitive composition of static alias-edge coordinate maps from `v` up to `u`. -/
inductive ChainMapRel (ctx : SimCtx) : Var → Var → (Coord → Coord) → Prop where
  | refl (v : Var) : ChainMapRel ctx v v id
  | step {v p u : Var} {tr : AliasTransform} {eF rF : Coord → Coord} :
      EdgeMapRel ctx v p tr eF →
      ChainMapRel ctx p u rF →
      ChainMapRel ctx v u (fun c => rF (eF c))

theorem chainMapRel_props {ctx : SimCtx} {v u : Var} {f : Coord → Coord}
    (h : ChainMapRel ctx v u f) :
    ctx.al.forest.aliasDepth u ≤ ctx.al.forest.aliasDepth v ∧
    ctx.al.forest.findRoot v = ctx.al.forest.findRoot u ∧
    (v ≠ u → ctx.al.forest.aliasDepth u < ctx.al.forest.aliasDepth v) ∧
    (v = u → ∀ c, f c = c) := by
  induction h with
  | refl v => exact ⟨le_rfl, rfl, fun h => absurd rfl h, fun _ _ => rfl⟩
  | @step v p u tr eF rF hE hRest ih =>
    have hAc := ctx.hal.acyclic v p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
    refine ⟨by omega, hAc.2.trans ih.2.1, fun _ => by omega, fun hEq => by subst hEq; omega⟩

theorem chainMapRel_trans {ctx : SimCtx} {v u w : Var} {f g : Coord → Coord}
    (h1 : ChainMapRel ctx v u f) (h2 : ChainMapRel ctx u w g) :
    ChainMapRel ctx v w (fun c => g (f c)) := by
  induction h1 with
  | refl => exact h2
  | @step v p u tr eF rF hE _ ih => exact ChainMapRel.step (rF := fun c => g (rF c)) hE (ih h2)

theorem chainMapRel_unique {ctx : SimCtx} {v u : Var} {f₁ f₂ : Coord → Coord}
    (h1 : ChainMapRel ctx v u f₁) (h2 : ChainMapRel ctx v u f₂) :
    ∀ c, f₁ c = f₂ c := by
  induction h1 generalizing f₂ with
  | refl v => exact fun c => ((chainMapRel_props h2).2.2.2 rfl c).symm
  | @step v p u tr eF rF hE hRest ih =>
    cases h2 with
    | refl =>
      have hAc := ctx.hal.acyclic v p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
      have hP := chainMapRel_props hRest; omega
    | @step _ p₂ _ tr₂ eF₂ rF₂ hE₂ hRest₂ =>
      obtain ⟨rfl, rfl, hEF⟩ := edgeMapRel_unique hE hE₂
      intro c; dsimp only; rw [hEF c]; exact ih hRest₂ (eF₂ c)

private theorem chainMapRel_peel_last {ctx : SimCtx} {a b : Var} {f : Coord → Coord}
    (hNe : a ≠ b) (hCh : ChainMapRel ctx a b f) :
    ∃ y trY eY gAY, ChainMapRel ctx a y gAY ∧ EdgeMapRel ctx y b trY eY ∧ ∀ c, f c = eY (gAY c) := by
  induction hCh with
  | refl => exact absurd rfl hNe
  | @step a' p' b' tr' e' r' hE' hR' ihR =>
    by_cases hpb : p' = b'
    · subst hpb; have hEqId := (chainMapRel_props hR').2.2.2 rfl
      exact ⟨a', tr', e', id, .refl a', hE', fun c => hEqId (e' c)⟩
    · obtain ⟨y, trY, eY, gPY, hPY, hYB, hR⟩ := ihR hpb
      exact ⟨y, trY, eY, fun c => gPY (e' c), .step hE' hPY, hYB, fun c => hR (e' c)⟩

/-- LCA decomposition of two `ChainMapRel` paths ending at a common ancestor `r`:
    either one node is an ancestor of the other, or they enter a common `lca` via distinct children
    `x ≠ y`. -/
theorem chainMapRel_lca {ctx : SimCtx} {v w r : Var} {fV fW : Coord → Coord}
    (hV : ChainMapRel ctx v r fV) (hW : ChainMapRel ctx w r fW) :
    ∃ (lca : Var) (gV gW gR : Coord → Coord),
      ChainMapRel ctx v lca gV ∧ ChainMapRel ctx w lca gW ∧ ChainMapRel ctx lca r gR ∧
      (∀ c, fV c = gR (gV c)) ∧ (∀ c, fW c = gR (gW c)) ∧
      (v = lca ∨ w = lca ∨
        ∃ x y trX trY eX eY gVX gWY,
          x ≠ y ∧
          ChainMapRel ctx v x gVX ∧ EdgeMapRel ctx x lca trX eX ∧ (∀ c, gV c = eX (gVX c)) ∧
          ChainMapRel ctx w y gWY ∧ EdgeMapRel ctx y lca trY eY ∧ (∀ c, gW c = eY (gWY c))) := by
  suffices ∀ n, ∀ v w fV fW,
      ctx.al.forest.aliasDepth v + ctx.al.forest.aliasDepth w ≤ n →
      ChainMapRel ctx v r fV → ChainMapRel ctx w r fW →
      ∃ (lca : Var) (gV gW gR : Coord → Coord),
        ChainMapRel ctx v lca gV ∧ ChainMapRel ctx w lca gW ∧ ChainMapRel ctx lca r gR ∧
        (∀ c, fV c = gR (gV c)) ∧ (∀ c, fW c = gR (gW c)) ∧
        (v = lca ∨ w = lca ∨
          ∃ x y trX trY eX eY gVX gWY,
            x ≠ y ∧
            ChainMapRel ctx v x gVX ∧ EdgeMapRel ctx x lca trX eX ∧ (∀ c, gV c = eX (gVX c)) ∧
            ChainMapRel ctx w y gWY ∧ EdgeMapRel ctx y lca trY eY ∧ (∀ c, gW c = eY (gWY c))) from
    this (ctx.al.forest.aliasDepth v + ctx.al.forest.aliasDepth w) v w fV fW le_rfl hV hW
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro v w fV fW hSum hV hW
    by_cases hEq : v = w
    · subst hEq
      exact ⟨v, id, id, fV, .refl v, .refl v, hV, fun _ => rfl, fun c => chainMapRel_unique hW hV c, Or.inl rfl⟩
    · by_cases hCmp : ctx.al.forest.aliasDepth w ≤ ctx.al.forest.aliasDepth v
      · cases hV with
        | refl => have := (chainMapRel_props hW).2.2.1 (Ne.symm hEq); omega
        | @step _ p _ tr eF rF hE hRest =>
          have hAc := ctx.hal.acyclic v p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
          obtain ⟨lca, gP, gW', gR, hP, hWL, hLR, hFP, hFW, hCases⟩ :=
            ih (ctx.al.forest.aliasDepth p + ctx.al.forest.aliasDepth w) (by omega) p w rF fW le_rfl hRest hW
          refine ⟨lca, fun c => gP (eF c), gW', gR, .step hE hP, hWL, hLR, fun c => hFP (eF c), hFW, ?_⟩
          rcases hCases with rfl | rfl | ⟨x, y, trX, trY, eX, eY, gPX, gWY, hXY, hPX, hXL, hGP, hWY, hYL, hGW⟩
          · by_cases hwp : w = p
            · exact Or.inr (Or.inl hwp)
            · obtain ⟨y, trY, eY, gWY, hWY, hYP, hGW⟩ := chainMapRel_peel_last hwp hWL
              by_cases hvy : v = y
              · subst hvy; have := (chainMapRel_props hWY).2.2.1 (Ne.symm hEq); omega
              · exact Or.inr (Or.inr ⟨v, y, tr, trY, eF, eY, id, gWY, hvy, .refl v, hE,
                  fun c => (chainMapRel_props hP).2.2.2 rfl (eF c), hWY, hYP, hGW⟩)
          · exact Or.inr (Or.inl rfl)
          · exact Or.inr (Or.inr ⟨x, y, trX, trY, eX, eY, fun c => gPX (eF c), gWY, hXY,
              .step hE hPX, hXL, fun c => hGP (eF c), hWY, hYL, hGW⟩)
      · cases hW with
        | refl => have := (chainMapRel_props hV).2.2.1 hEq; omega
        | @step _ p _ tr eF rF hE hRest =>
          have hAc := ctx.hal.acyclic w p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)
          obtain ⟨lca, gV', gP, gR, hVL, hP, hLR, hFV, hFP, hCases⟩ :=
            ih (ctx.al.forest.aliasDepth v + ctx.al.forest.aliasDepth p) (by omega) v p fV rF le_rfl hV hRest
          refine ⟨lca, gV', fun c => gP (eF c), gR, hVL, .step hE hP, hLR, hFV, fun c => hFP (eF c), ?_⟩
          rcases hCases with rfl | rfl | ⟨x, y, trX, trY, eX, eY, gVX, gPY, hXY, hVX, hXL, hGV, hPY, hYL, hGP⟩
          · exact Or.inl rfl
          · by_cases hvp : v = p
            · exact Or.inl hvp
            · obtain ⟨x, trX, eX, gVX, hVX, hXP, hGV⟩ := chainMapRel_peel_last hvp hVL
              by_cases hxw : x = w
              · subst hxw; have := (chainMapRel_props hVX).2.2.1 hEq; omega
              · exact Or.inr (Or.inr ⟨x, w, trX, tr, eX, eF, gVX, id, hxw, hVX, hXP, hGV, .refl w, hE,
                  fun c => (chainMapRel_props hP).2.2.2 rfl (eF c)⟩)
          · exact Or.inr (Or.inr ⟨x, y, trX, trY, eX, eY, gVX, fun c => gPY (eF c), hXY,
              hVX, hXL, hGV, .step hE hPY, hYL, fun c => hGP (eF c)⟩)

private theorem liveRootValid_same_rootBuf_and_backing {ctx : SimCtx} {r : LoopRef} {env : Env}
    {live : LiveMap} {done : DonePred} {st : RuntimeState}
    {b₁ b₂ : BufferExpr} {info₁ info₂ : LiveBufInfo}
    (hLP₁ : LiveBufValid ctx r env live done st b₁ info₁)
    (hLP₂ : LiveBufValid ctx r env live done st b₂ info₂)
    (hRootEq : info₁.rootSym = info₂.rootSym) :
    info₁.rootBuf = info₂.rootBuf ∧ info₁.rootBacking = info₂.rootBacking := by
  have hv := ctx.ha.resolved_valid
  have hInOutDisj := (List.nodup_append.mp hv.ext_nodup).2.2
  cases hR1 : hLP₁.hRoot <;> cases hR2 : hLP₂.hRoot
  · rename_i rb1 rI1 _ h1 rb2 rI2 _ h2
    have hRI : rI1 = rI2 := Option.some.inj ((hRootEq ▸ h1.live_root).symm.trans h2.live_root)
    subst hRI
    exact ⟨by rw [h1.rootBuf_eq, h2.rootBuf_eq], by rw [h1.rootBacking_eq, h2.rootBacking_eq, ← h1.rInfo_rootBacking_eq, h2.rInfo_rootBacking_eq]⟩
  · rename_i rb1 _ _ h1 j2 _ h2
    have hm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp h1.findBuffer
    exact False.elim (h1.isInternal.notOutput (hm.2 ▸ hRootEq ▸ List.mem_of_getElem? h2.output_at))
  · rename_i rb1 _ _ h1 i2 _ h2
    have hm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp h1.findBuffer
    exact False.elim (h1.isInternal.notInput (hm.2 ▸ hRootEq ▸ List.mem_of_getElem? h2.input_at))
  · rename_i rb1 _ _ h1 rb2 _ h2
    have : rb1 = rb2 := Option.some.inj ((hRootEq ▸ h1.findBuffer).symm.trans h2.findBuffer)
    subst this; have := h1.isInternal.notConst; rw [h2.constant_eq] at this; cases this
  · rename_i j1 _ h1 rb2 _ _ h2
    have hm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp h2.findBuffer
    exact False.elim (h2.isInternal.notOutput (hm.2 ▸ hRootEq.symm ▸ List.mem_of_getElem? h1.output_at))
  · rename_i j1 ob1 h1 j2 ob2 h2
    have hJ := nodup_getElem?_inj (List.nodup_append.mp hv.ext_nodup).2.1 (hRootEq ▸ h1.output_at) h2.output_at
    subst hJ; have hOB : ob1 = ob2 := Option.some.inj (h1.outBuf_at.symm.trans h2.outBuf_at)
    subst hOB; exact ⟨h1.rootBuf_eq.trans h2.rootBuf_eq.symm, h1.rootBacking_eq.trans h2.rootBacking_eq.symm⟩
  · rename_i j1 _ h1 i2 _ h2
    exact False.elim (hInOutDisj _ (List.mem_append_right _ (List.mem_of_getElem? h2.input_at)) _
      (hRootEq ▸ List.mem_of_getElem? h1.output_at) rfl)
  · rename_i j1 _ h1 rb2 _ h2
    obtain ⟨rb1, hfb1, hnc1, _⟩ := hv.outputs_valid _ (hRootEq ▸ List.mem_of_getElem? h1.output_at)
    have : rb2 = rb1 := Option.some.inj (h2.findBuffer.symm.trans hfb1)
    subst this; rw [h2.constant_eq] at hnc1; cases hnc1
  · rename_i i1 _ h1 rb2 _ _ h2
    have hm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp h2.findBuffer
    exact False.elim (h2.isInternal.notInput (hm.2 ▸ hRootEq.symm ▸ List.mem_of_getElem? h1.input_at))
  · rename_i i1 _ h1 j2 _ h2
    exact False.elim (hInOutDisj _ (List.mem_append_right _ (hRootEq ▸ List.mem_of_getElem? h1.input_at)) _
      (List.mem_of_getElem? h2.output_at) rfl)
  · rename_i i1 ib1 h1 i2 ib2 h2
    have hI := nodup_getElem?_inj (List.nodup_append.mp (List.nodup_append.mp hv.ext_nodup).1).2.1
      (hRootEq ▸ h1.input_at) h2.input_at
    subst hI; have hIB : ib1 = ib2 := Option.some.inj (h1.inBuf_at.symm.trans h2.inBuf_at)
    subst hIB; exact ⟨h1.rootBuf_eq.trans h2.rootBuf_eq.symm, h1.rootBacking_eq.trans h2.rootBacking_eq.symm⟩
  · rename_i i1 _ h1 rb2 _ h2
    obtain ⟨rb1, hfb1, hnc1, _⟩ := hv.inputs_valid _ (hRootEq ▸ List.mem_of_getElem? h1.input_at)
    have : rb2 = rb1 := Option.some.inj (h2.findBuffer.symm.trans hfb1)
    subst this; rw [h2.constant_eq] at hnc1; cases hnc1
  · rename_i rb1 _ h1 rb2 _ _ h2
    have : rb1 = rb2 := Option.some.inj ((hRootEq ▸ h1.findBuffer).symm.trans h2.findBuffer)
    subst this; have := h2.isInternal.notConst; rw [h1.constant_eq] at this; cases this
  · rename_i rb1 _ h1 j2 _ h2
    obtain ⟨rb2, hfb2, hnc2, _⟩ := hv.outputs_valid _ (List.mem_of_getElem? h2.output_at)
    have : rb1 = rb2 := Option.some.inj ((hRootEq ▸ h1.findBuffer).symm.trans hfb2)
    subst this; rw [h1.constant_eq] at hnc2; cases hnc2
  · rename_i rb1 _ h1 i2 _ h2
    obtain ⟨rb2, hfb2, hnc2, _⟩ := hv.inputs_valid _ (List.mem_of_getElem? h2.input_at)
    have : rb1 = rb2 := Option.some.inj ((hRootEq ▸ h1.findBuffer).symm.trans hfb2)
    subst this; rw [h1.constant_eq] at hnc2; cases hnc2
  · rename_i rb1 cb1 h1 rb2 cb2 h2
    have : rb1 = rb2 := Option.some.inj ((hRootEq ▸ h1.findBuffer).symm.trans h2.findBuffer)
    subst this; have : cb1 = cb2 := Option.some.inj (h1.constant_eq.symm.trans h2.constant_eq)
    subst this; exact ⟨h1.rootBuf_eq.trans h2.rootBuf_eq.symm, h1.rootBacking_eq.trans h2.rootBacking_eq.symm⟩

/-- Extract a `ChainMapRel ctx v rootSym f` from `SimInv` / `LiveBufValid` for any heap-backed
    live buffer such that `info.toRoot c = canonCoord info.rootBuf.rank (f c)`. -/
theorem chainMapRel_of_liveBufValid {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hSim : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} {aid : AllocId}
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hlive : live b.sym = some info)
    (hAlloc : info.rootBacking = .alloc aid) :
    ∃ f, ChainMapRel ctx b.sym info.rootSym f ∧
      ∀ c : Coord, info.toRoot c = canonCoord info.rootBuf.rank (f c) := by
  suffices ∀ n, ∀ v (b : BufferExpr) (info : LiveBufInfo),
      ctx.al.forest.aliasDepth v ≤ n →
      ctx.spec.findBuffer? v = some b → live v = some info →
      info.rootBacking = .alloc aid →
      ∃ f, ChainMapRel ctx v info.rootSym f ∧
        ∀ c : Coord, info.toRoot c = canonCoord info.rootBuf.rank (f c) from
    this (ctx.al.forest.aliasDepth b.sym) b.sym b info le_rfl hfb hlive hAlloc
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro v b info hDep hfb hlv hBk
    have hbm := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb
    have hSym : b.sym = v := hbm.2; subst hSym
    have hLP := hSim.hLiveProps b info hfb hlv
    cases hP : ctx.al.forest.parentOf? b.sym with
    | none =>
      have hRootEq : b.sym = info.rootSym := (hLP.hRootSym.trans (findRoot_of_parentOf?_none hP)).symm
      refine ⟨id, hRootEq ▸ .refl b.sym, fun c => ?_⟩
      cases hR : hLP.hRoot with
      | internal rb rInfo _ hInt =>
        have hRbEq : rb = b := Option.some.inj ((hRootEq ▸ hInt.findBuffer).symm.trans hfb)
        subst hRbEq
        have hMut := hLP.hMutable (by rw [← hRootEq]; exact hInt.isInternal.notInput)
          (fun rb' hrb' => by rw [hInt.findBuffer, Option.some.injEq] at hrb'; subst hrb'; exact hInt.isInternal.notConst)
        have hRk : info.rootBuf.rank = rb.dims.length := by rw [hInt.rootBuf_eq, hInt.sharedBuf_rank]
        rw [hRk]; exact (hMut.self_root hRootEq).2.2 c
      | extOut j _ hEO =>
        obtain ⟨b', hfb', hInt', _⟩ := hSim.hLiveSound b.sym info hlv
        rw [hfb, Option.some.injEq] at hfb'; subst b'
        exact False.elim (hInt'.notOutput (hRootEq ▸ List.mem_of_getElem? hEO.output_at))
      | extIn _ _ hEI => exact hEI.rootBuf_eq ▸ hEI.toRoot_eq c
      | constBuf _ _ hCB => rw [hCB.rootBacking_eq] at hBk; cases hBk
    | some pr =>
      rcases pr with ⟨p, tr⟩
      have hAc := ctx.hal.acyclic b.sym p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)
      obtain ⟨pNode, offVals, sliceVals, hPN, hOff, hSl, hEqCase⟩ := (hLP.hEdgeMap p tr hP).unpack
      let eF : Coord → Coord := evalEdgeMap tr pNode.expr.dims.length offVals sliceVals
      have hEdge : EdgeMapRel ctx b.sym p tr eF := ⟨hP, pNode, offVals, sliceVals, hPN, hOff, hSl, fun _ => rfl⟩
      rcases hEqCase with ⟨pInfo, hPLive, hToRoot⟩ | ⟨_, hPRoot, hToRoot⟩
      · obtain ⟨pb, hfpb, _, _⟩ := hSim.hLiveSound p pInfo hPLive
        have hbmP := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfpb
        have hPLP := hSim.hLiveProps pb pInfo (hbmP.2 ▸ hfpb) (hbmP.2 ▸ hPLive)
        have hRootSame : pInfo.rootSym = info.rootSym := by rw [hPLP.hRootSym, hLP.hRootSym, hAc.2, hbmP.2]
        obtain ⟨hBufSame, hBkSame⟩ := liveRootValid_same_rootBuf_and_backing hPLP hLP hRootSame
        obtain ⟨rF, hChainP, hEqP⟩ :=
          ih (ctx.al.forest.aliasDepth p) (by omega) p pb pInfo le_rfl hfpb hPLive (hBkSame.trans hBk)
        refine ⟨fun c => rF (eF c), .step hEdge (hRootSame ▸ hChainP), fun c => ?_⟩
        rw [hToRoot c, hEqP (eF c), hBufSame]
      · obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ctx.ha (List.mem_of_find?_eq_some hPN)
        have hPNSym : pNode.sym = p := beq_iff_eq.mp (List.find?_some (p := fun n : BufferNode => n.sym == p) hPN)
        have hfpN : ctx.spec.findBuffer? p = some pNode.expr :=
          (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hbM, hbS.trans hPNSym⟩
        have hRankEq : info.rootBuf.rank = pNode.expr.dims.length := by
          cases hR : hLP.hRoot with
          | internal rb rInfo _ hInt =>
            have hRbEq : rb = pNode.expr := Option.some.inj ((hPRoot ▸ hInt.findBuffer).symm.trans hfpN)
            rw [hInt.rootBuf_eq, hInt.sharedBuf_rank, hRbEq]
          | extOut j ob0 hEO => rw [hEO.rootBuf_eq]; exact ctx.hOutRank j p pNode.expr ob0 (hPRoot ▸ hEO.output_at) hfpN hEO.outBuf_at
          | extIn i ib hEI => rw [hEI.rootBuf_eq]; exact ctx.hInRank i p pNode.expr ib (hPRoot ▸ hEI.input_at) hfpN hEI.inBuf_at
          | constBuf _ _ hCB => rw [hCB.rootBacking_eq] at hBk; cases hBk
        refine ⟨fun c => eF c, hPRoot ▸ ChainMapRel.step (rF := id) hEdge (.refl p), fun c => ?_⟩
        rw [hToRoot c, hRankEq, canonCoord_of_length (evalEdgeMap_length tr _ _ _ c)]

/-! ### Section 2: `OuterRootInfo` & `OuterBufView` -/

/-- Classification of an outer (`< N₀`) root allocation in `stRaw` / `live`. -/
inductive OuterRootInfo (ctx : SimCtx) (live : LiveMap) (stRaw : RuntimeState)
    (rootSym : Var) (idRaw : AllocId) (rootBufRaw : BufferVal) : Prop where
  | internal (rb : BufferExpr) (rInfo : LiveBufInfo) :
      ctx.al.forest.parentOf? rootSym = none →
      ctx.spec.findBuffer? rootSym = some rb →
      IsInternalBuf ctx.spec rb →
      live rootSym = some rInfo →
      rInfo.rootBacking = .alloc idRaw →
      rootBufRaw = rInfo.sharedBuf →
      ctx.st₀.heap.allocs.length ≤ idRaw.id →
      OuterRootInfo ctx live stRaw rootSym idRaw rootBufRaw
  | extOut (j : Nat) :
      ctx.spec.outputs[j]? = some rootSym →
      ctx.outBufs[j]? = some rootBufRaw →
      rootBufRaw.backing = .alloc idRaw →
      idRaw.id < ctx.st₀.heap.allocs.length →
      OuterRootInfo ctx live stRaw rootSym idRaw rootBufRaw
  | extIn (i : Nat) :
      ctx.spec.inputs[i]? = some rootSym →
      ctx.inBufs[i]? = some rootBufRaw →
      rootBufRaw.backing = .alloc idRaw →
      idRaw.id < ctx.st₀.heap.allocs.length →
      OuterRootInfo ctx live stRaw rootSym idRaw rootBufRaw

private theorem extSym_findRoot_self {ctx : SimCtx} {v : Var}
    (h : v ∈ ctx.spec.inputs ∨ v ∈ ctx.spec.outputs) : ctx.al.forest.findRoot v = v :=
  findRoot_of_parentOf?_none (by
    cases hP : ctx.al.forest.parentOf? v with
    | none => rfl
    | some pr =>
      obtain ⟨_, _, _, _, _, hCh, _, _, _, _, ep⟩ :=
        (ctx.hal.edges_valid v pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).unpack
      have hB := findNode?_basic ctx.hf hCh
      rcases h with hIn | hOut
      · have := hB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr hIn] at this; cases this
      · have := hB.isOutput_eq; rw [ep.child_notOutput, decide_eq_true_eq.mpr hOut] at this; cases this)

theorem outerRootInfo_root_unaliased {ctx : SimCtx} {live : LiveMap} {st : RuntimeState}
    {rootSym : Var} {idRaw : AllocId} {rootBufRaw : BufferVal}
    (h : OuterRootInfo ctx live st rootSym idRaw rootBufRaw) :
    ctx.al.forest.findRoot rootSym = rootSym := by
  cases h with
  | internal _ _ hP _ _ _ _ _ _ => exact findRoot_of_parentOf?_none hP
  | extOut j hO _ _ _ => exact extSym_findRoot_self (.inr (List.mem_of_getElem? hO))
  | extIn i hI _ _ _ => exact extSym_findRoot_self (.inl (List.mem_of_getElem? hI))

theorem outerRootInfo_coordMapInRange {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hSim : SimInv ctx r env live done st)
    {rootSym : Var} {idRaw : AllocId} {rootBufRaw : BufferVal}
    (h : OuterRootInfo ctx live st rootSym idRaw rootBufRaw) :
    CoordMapInRange rootBufRaw := by
  cases h with
  | internal rb rInfo hP hfb hInt hlv _ hBuf _ =>
    have hbm := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb
    have hSym : rb.sym = rootSym := hbm.2; subst hSym
    have hLP := hSim.hLiveProps rb rInfo hfb hlv
    have hRS : rInfo.rootSym = rb.sym := hLP.hRootSym.trans (findRoot_of_parentOf?_none hP)
    cases hR : hLP.hRoot with
    | internal rb' rI' _ hI =>
      have hRI : rI' = rInfo := Option.some.inj ((hRS ▸ hI.live_root).symm.trans hlv)
      subst hRI; rw [hBuf]
      intro ae hae p hp
      rw [hI.sharedBuf_coordMap] at hae; rw [hI.sharedBuf_rank]
      unfold CoordMap.identity at hae
      obtain ⟨d, hd, hEq⟩ := List.mem_map.mp hae; rw [List.mem_range] at hd
      subst hEq; simp only [AxisExpr.var, List.mem_singleton] at hp; rw [hp]; exact hd
    | extOut j _ hEO => exact False.elim (hInt.notOutput (hRS ▸ List.mem_of_getElem? hEO.output_at))
    | extIn i _ hEI => exact False.elim (hInt.notInput (hRS ▸ List.mem_of_getElem? hEI.input_at))
    | constBuf rb' _ hCB =>
      have hEq : rb' = rb := Option.some.inj ((hRS ▸ hCB.findBuffer).symm.trans hfb)
      subst hEq; have := hInt.notConst; rw [hCB.constant_eq] at this; cases this
  | extOut _ _ hOB _ _ => exact ctx.extBuf_coordMapInRange rootBufRaw (List.mem_append_right _ (List.mem_of_getElem? hOB))
  | extIn _ _ hIB _ _ => exact ctx.extBuf_coordMapInRange rootBufRaw (List.mem_append_left _ (List.mem_of_getElem? hIB))

/-- Two `OuterRootInfo`s sharing the same raw allocation `idRaw`, where at least one is not an
    external input, MUST be the exact same alias-tree root with the exact same `rootBufRaw`. -/
theorem outerRootInfo_same_alloc_eq {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hSim : SimInv ctx r env live done st)
    {root₁ root₂ : Var} {idRaw : AllocId} {buf₁ buf₂ : BufferVal}
    (h1 : OuterRootInfo ctx live st root₁ idRaw buf₁)
    (h2 : OuterRootInfo ctx live st root₂ idRaw buf₂)
    (hMut : root₁ ∉ ctx.spec.inputs ∨ root₂ ∉ ctx.spec.inputs) :
    root₁ = root₂ ∧ buf₁ = buf₂ := by
  have hR1 := outerRootInfo_root_unaliased h1
  have hR2 := outerRootInfo_root_unaliased h2
  cases h1 with
  | internal rb1 rI1 _ hfb1 hInt1 hlv1 hBk1 hBuf1 hGe1 =>
    cases h2 with
    | internal rb2 rI2 _ hfb2 hInt2 hlv2 hBk2 hBuf2 _ =>
      by_cases hEq : root₁ = root₂
      · subst hEq; cases Option.some.inj (hlv1.symm.trans hlv2); exact ⟨rfl, hBuf1.trans hBuf2.symm⟩
      · have hNotIn : ctx.al.forest.findRoot root₁ ∉ ctx.spec.inputs := by
          have hm := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb1
          rw [hR1, ← hm.2]; exact hInt1.notInput
        exact False.elim (hSim.hLiveDisj root₁ root₂ rI1 rI2 (by rw [hR1, hR2]; exact hEq)
          (Or.inl hNotIn) hlv1 hlv2 idRaw hBk1 hBk2)
    | extOut _ _ _ _ hLt2 => omega
    | extIn _ _ _ _ hLt2 => omega
  | extOut j1 hO1 hOB1 hBk1 hLt1 =>
    cases h2 with
    | internal _ _ _ _ _ _ _ _ hGe2 => omega
    | extOut j2 hO2 hOB2 hBk2 _ =>
      by_cases hJ : j1 = j2
      · subst hJ; exact ⟨Option.some.inj (hO1.symm.trans hO2), Option.some.inj (hOB1.symm.trans hOB2)⟩
      · exact False.elim (ctx.outOut_disjoint j1 j2 buf₁ buf₂ idRaw hJ hOB1 hOB2 hBk1 hBk2)
    | extIn i2 _ hIB2 hBk2 _ =>
      exact False.elim (ctx.inOut_disjoint buf₂ (List.mem_of_getElem? hIB2) buf₁ (List.mem_of_getElem? hOB1) idRaw hBk2 hBk1)
  | extIn i1 hI1 hIB1 hBk1 hLt1 =>
    cases h2 with
    | internal _ _ _ _ _ _ _ _ hGe2 => omega
    | extOut j2 _ hOB2 hBk2 _ =>
      exact False.elim (ctx.inOut_disjoint buf₁ (List.mem_of_getElem? hIB1) buf₂ (List.mem_of_getElem? hOB2) idRaw hBk1 hBk2)
    | extIn i2 hI2 _ _ _ =>
      exact False.elim (hMut.elim (fun h => h (List.mem_of_getElem? hI1)) (fun h => h (List.mem_of_getElem? hI2)))

/-- Semantics of a buffer value `b` held in a worker's environment for spec buffer `v`:
    either `b` uses only local (`≥ N₀`) or non-heap storage, OR `b` aliases an outer (`< N₀`)
    pre-loop root allocation `findRoot v` via `ChainMapRel ctx v (findRoot v) toRootF`. -/
def OuterBufView (ctx : SimCtx) (N₀ : Nat) (φ : AllocId → Option AllocId)
    (live : LiveMap) (stRaw : RuntimeState) (v : Var) (b : BufferVal) : Prop :=
  ∀ idOpt, b.backing = .alloc idOpt → idOpt.id < N₀ →
    ∃ idRaw rootBufRaw toRootF,
      φ idOpt = some idRaw ∧
      OuterRootInfo ctx live stRaw (ctx.al.forest.findRoot v) idRaw rootBufRaw ∧
      ChainMapRel ctx v (ctx.al.forest.findRoot v) toRootF ∧
      (∀ c : Coord, b.ContainsCoord c →
        rootBufRaw.ContainsCoord (toRootF c) ∧
        b.toAllocCoord c = rootBufRaw.toAllocCoord (toRootF c))

theorem outerBufView_of_local {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {v : Var} {b : BufferVal}
    (hLoc : ∀ id, b.backing = .alloc id → N₀ ≤ id.id) :
    OuterBufView ctx N₀ φ live stRaw v b :=
  fun id hBk hLt => absurd hLt (Nat.not_lt_of_ge (hLoc id hBk))

private theorem cropDim_containsCoord_imp (b : BufferVal) (d : Nat) (lo hi : Int) (c : Coord)
    (hc : (b.cropDim d lo hi).ContainsCoord c) : b.ContainsCoord c := by
  intro i dv hi'
  obtain ⟨hS, _, hMinMax, _⟩ := cropDim_dim_props b d lo hi i
  have hi'' : i < (b.cropDim d lo hi).dims.length := by
    have := (List.getElem?_eq_some_iff.mp hi').1; have hRk := BufferVal.cropDim_rank b d lo hi
    unfold BufferVal.rank at hRk; omega
  have hdv' := List.getElem?_eq_getElem hi''
  have hC' := hc i _ hdv'
  simp only [hi', hdv', Option.map_some, Option.some.injEq] at hS
  obtain ⟨hLo, hHi, _⟩ := hMinMax dv _ hi' hdv'
  rcases hC' with h0 | ⟨h1, h2⟩
  · left; rw [← hS]; exact h0
  · right; omega

private theorem cropBuffer_containsCoord_imp (b : BufferVal) (bounds : List (Option Int × Option Int))
    (c : Coord) (hc : (b.cropBuffer bounds).ContainsCoord c) : b.ContainsCoord c := by
  unfold BufferVal.cropBuffer at hc
  suffices ∀ (ps : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (ps.foldl (fun cur p => match p with
        | ((lo?, hi?), d) => if lo?.isSome || hi?.isSome then cur.cropDim d (lo?.getD (cur.dim d).min) (hi?.getD (cur.dim d).max) else cur) cur).ContainsCoord c →
      cur.ContainsCoord c from this (bounds.zipIdx) b hc
  intro ps; induction ps with
  | nil => intro _ h; exact h
  | cons p rest ih =>
    intro cur h; rcases p with ⟨⟨lo?, hi?⟩, d⟩; simp only [List.foldl_cons] at h
    split at h
    · exact cropDim_containsCoord_imp cur d _ _ c (ih _ h)
    · exact ih _ h

theorem outerBufView_of_cropBuffer {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {v : Var} {b : BufferVal}
    (hView : OuterBufView ctx N₀ φ live stRaw v b) (bounds : List (Option Int × Option Int)) :
    OuterBufView ctx N₀ φ live stRaw v (b.cropBuffer bounds) := by
  intro idOpt hBk hLt
  have hBkOrig : b.backing = .alloc idOpt := by
    rcases cropBuffer_backing_cases b bounds with hEq | hNone
    · exact hEq.symm.trans hBk
    · rw [hNone] at hBk; cases hBk
  obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRoot, hChain, hMap⟩ := hView idOpt hBkOrig hLt
  refine ⟨idRaw, rootBufRaw, toRootF, hφ, hRoot, hChain, fun c hc => ?_⟩
  have hM := hMap c (cropBuffer_containsCoord_imp b bounds c hc)
  exact ⟨hM.1, by simp only [BufferVal.toAllocCoord, cropBuffer_coordMap]; exact hM.2⟩

theorem outerBufView_of_cropDim {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {v : Var} {b : BufferVal}
    (hView : OuterBufView ctx N₀ φ live stRaw v b) (d : Nat) (lo hi : Int) :
    OuterBufView ctx N₀ φ live stRaw v (b.cropDim d lo hi) := by
  intro idOpt hBk hLt
  have hBkOrig : b.backing = .alloc idOpt := by
    rcases cropDim_backing_cases b d lo hi with hEq | hNone
    · exact hEq.symm.trans hBk
    · rw [hNone] at hBk; cases hBk
  obtain ⟨idRaw, rootBufRaw, toRootF, hφ, hRoot, hChain, hMap⟩ := hView idOpt hBkOrig hLt
  refine ⟨idRaw, rootBufRaw, toRootF, hφ, hRoot, hChain, fun c hc => ?_⟩
  have hM := hMap c (cropDim_containsCoord_imp b d lo hi c hc)
  exact ⟨hM.1, by simp only [BufferVal.toAllocCoord, BufferVal.cropDim_coordMap]; exact hM.2⟩

theorem outerBufView_step {ctx : SimCtx} {N₀ : Nat} {φ : AllocId → Option AllocId}
    {live : LiveMap} {stRaw : RuntimeState} {v p : Var} {tr : AliasTransform}
    {eF : Coord → Coord} {b bP : BufferVal}
    (hEdge : EdgeMapRel ctx v p tr eF)
    (hPar : OuterBufView ctx N₀ φ live stRaw p bP)
    (hBkSub : ∀ id, b.backing = .alloc id → bP.backing = .alloc id)
    (hMapP : ∀ c : Coord, b.ContainsCoord c →
      bP.ContainsCoord (eF c) ∧ b.toAllocCoord c = bP.toAllocCoord (eF c)) :
    OuterBufView ctx N₀ φ live stRaw v b := by
  have hRootEq : ctx.al.forest.findRoot v = ctx.al.forest.findRoot p :=
    (ctx.hal.acyclic v p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hEdge.1)).2
  intro idOpt hBk hLt
  obtain ⟨idRaw, rootBufRaw, pToRoot, hφ, hRoot, hChain, hPMap⟩ := hPar idOpt (hBkSub idOpt hBk) hLt
  refine ⟨idRaw, rootBufRaw, fun c => pToRoot (eF c), hφ, hRootEq ▸ hRoot,
    hRootEq ▸ ChainMapRel.step hEdge hChain, fun c hc => ?_⟩
  obtain ⟨hPC, hPT⟩ := hMapP c hc
  obtain ⟨hRC, hRT⟩ := hPMap (eF c) hPC
  exact ⟨hRC, hPT.trans hRT⟩

private theorem isLive_id_lt {h : Heap} {id : AllocId} (hL : h.isLive id = true) :
    id.id < h.allocs.length := by
  unfold Heap.isLive Heap.get? at hL
  cases hg : h.allocs[id.id]? with
  | none => rw [hg] at hL; simp at hL
  | some _ => exact (List.getElem?_eq_some_iff.mp hg).1

theorem outerBufView_of_valRel_live {ctx : SimCtx} {r : LoopRef} {envRaw : Env} {live : LiveMap}
    {done : DonePred} {stRaw : RuntimeState} (hSim : SimInv ctx r envRaw live done stRaw)
    {N₀ : Nat} {φ : AllocId → Option AllocId} {b : BufferExpr} {info : LiveBufInfo}
    {bOpt bRaw : BufferVal}
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hlive : live b.sym = some info)
    (hVR : ValRel φ (.buf bOpt) (.buf bRaw))
    (hToRootRaw : ∀ c : Coord, bRaw.ContainsCoord c →
      bRaw.backing = info.rootBacking ∧ info.rootBuf.ContainsCoord (info.toRoot c) ∧
      bRaw.toAllocCoord c = info.rootBuf.toAllocCoord (info.toRoot c))
    (hBkSub : bRaw.backing = info.rootBacking ∨ bRaw.backing = .none) :
    OuterBufView ctx N₀ φ live stRaw b.sym bOpt := by
  have hLP := hSim.hLiveProps b info hfb hlive
  rcases hVR with ⟨_, hDims, hCM, hBkRel⟩
  intro idOpt hBkOpt _
  cases hBkR : bRaw.backing with
  | none => rw [hBkOpt, hBkR] at hBkRel; exact False.elim hBkRel
  | const _ => rw [hBkOpt, hBkR] at hBkRel; exact False.elim hBkRel
  | alloc idRaw =>
    rw [hBkOpt, hBkR] at hBkRel
    have hRootBk : info.rootBacking = .alloc idRaw :=
      hBkSub.elim (fun h => h.symm.trans hBkR) (fun h => by rw [h] at hBkR; cases hBkR)
    have hRootInfo : OuterRootInfo ctx live stRaw (ctx.al.forest.findRoot b.sym) idRaw info.rootBuf := by
      rw [← hLP.hRootSym]
      cases hR : hLP.hRoot with
      | internal rb rInfo _ hInt =>
        rw [hInt.rootBacking_eq] at hRootBk; injection hRootBk with hEq; subst hEq
        exact .internal rb rInfo (hLP.hRootSym ▸ ctx.hal.root_unaliased b.sym) hInt.findBuffer
          hInt.isInternal hInt.live_root hInt.rInfo_rootBacking_eq hInt.rootBuf_eq hInt.id_ge
      | extOut j ob0 hEO =>
        rw [hEO.rootBacking_eq] at hRootBk
        have hLt := isLive_id_lt (ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hEO.outBuf_at) idRaw hRootBk)
        exact .extOut j hEO.output_at (hEO.rootBuf_eq ▸ hEO.outBuf_at) (hEO.rootBuf_eq ▸ hRootBk) hLt
      | extIn i ib hEI =>
        rw [hEI.rootBacking_eq] at hRootBk
        have hLt := isLive_id_lt (ctx.inBuf_isLive₀ ib (List.mem_of_getElem? hEI.inBuf_at) idRaw hRootBk)
        exact .extIn i hEI.input_at (hEI.rootBuf_eq ▸ hEI.inBuf_at) (hEI.rootBuf_eq ▸ hRootBk) hLt
      | constBuf _ _ hCB => rw [hCB.rootBacking_eq] at hRootBk; cases hRootBk
    obtain ⟨toRootF, hChain, hToRootEq⟩ := chainMapRel_of_liveBufValid hSim hfb hlive hRootBk
    have hCMR := outerRootInfo_coordMapInRange hSim hRootInfo
    refine ⟨idRaw, info.rootBuf, toRootF, hBkRel, hRootInfo, hLP.hRootSym ▸ hChain, fun c hc => ?_⟩
    have hcRaw : bRaw.ContainsCoord c := by unfold BufferVal.ContainsCoord at hc ⊢; rwa [← hDims]
    obtain ⟨_, hRC, hRT⟩ := hToRootRaw c hcRaw
    rw [hToRootEq c] at hRC hRT
    have hEqC : ∀ d < info.rootBuf.rank, (canonCoord info.rootBuf.rank (toRootF c)).getD d 0 = (toRootF c).getD d 0 :=
      fun d hd => canonCoord_getD hd (toRootF c)
    refine ⟨(ContainsCoord_congr info.rootBuf hEqC).mp hRC, ?_⟩
    have hT1 : bOpt.toAllocCoord c = bRaw.toAllocCoord c := by simp only [BufferVal.toAllocCoord, hCM]
    exact hT1.trans (hRT.trans (toAllocCoord_congr hCMR hEqC))

theorem outerBufView_of_valRel_extOut {ctx : SimCtx} {live : LiveMap} {stRaw : RuntimeState}
    {N₀ : Nat} {φ : AllocId → Option AllocId} {j : Nat} {v : Var} {ob0 curOb bOpt : BufferVal}
    (hOut : ctx.spec.outputs[j]? = some v) (hOB : ctx.outBufs[j]? = some ob0)
    (hVR : ValRel φ (.buf bOpt) (.buf curOb))
    (hToBase : ∀ c : Coord, curOb.ContainsCoord c →
      curOb.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ curOb.toAllocCoord c = ob0.toAllocCoord c)
    (hBkSub : curOb.backing = ob0.backing ∨ curOb.backing = .none) :
    OuterBufView ctx N₀ φ live stRaw v bOpt := by
  have hRootSelf : ctx.al.forest.findRoot v = v := extSym_findRoot_self (.inr (List.mem_of_getElem? hOut))
  rcases hVR with ⟨_, hDims, hCM, hBkRel⟩
  intro idOpt hBkOpt _
  cases hBkR : curOb.backing with
  | none => rw [hBkOpt, hBkR] at hBkRel; exact False.elim hBkRel
  | const _ => rw [hBkOpt, hBkR] at hBkRel; exact False.elim hBkRel
  | alloc idRaw =>
    rw [hBkOpt, hBkR] at hBkRel
    have hObBk : ob0.backing = .alloc idRaw :=
      hBkSub.elim (fun h => h.symm.trans hBkR) (fun h => by rw [h] at hBkR; cases hBkR)
    have hLt := isLive_id_lt (ctx.outBuf_isLive₀ ob0 (List.mem_of_getElem? hOB) idRaw hObBk)
    refine ⟨idRaw, ob0, id, hBkRel, hRootSelf.symm ▸ .extOut j hOut hOB hObBk hLt, hRootSelf.symm ▸ .refl v, fun c hc => ?_⟩
    have hcCur : curOb.ContainsCoord c := by unfold BufferVal.ContainsCoord at hc ⊢; rwa [← hDims]
    obtain ⟨_, hOC, hOT⟩ := hToBase c hcCur
    exact ⟨hOC, (show bOpt.toAllocCoord c = curOb.toAllocCoord c by simp [BufferVal.toAllocCoord, hCM]).trans hOT⟩

theorem outerBufView_of_valRel_extIn {ctx : SimCtx} {live : LiveMap} {stRaw : RuntimeState}
    {N₀ : Nat} {φ : AllocId → Option AllocId} {i : Nat} {v : Var} {ib bOpt : BufferVal}
    (hIn : ctx.spec.inputs[i]? = some v) (hIB : ctx.inBufs[i]? = some ib)
    (hVR : ValRel φ (.buf bOpt) (.buf ib)) :
    OuterBufView ctx N₀ φ live stRaw v bOpt := by
  have hRootSelf : ctx.al.forest.findRoot v = v := extSym_findRoot_self (.inl (List.mem_of_getElem? hIn))
  rcases hVR with ⟨_, hDims, hCM, hBkRel⟩
  intro idOpt hBkOpt _
  cases hBkR : ib.backing with
  | none => rw [hBkOpt, hBkR] at hBkRel; exact False.elim hBkRel
  | const _ => rw [hBkOpt, hBkR] at hBkRel; exact False.elim hBkRel
  | alloc idRaw =>
    rw [hBkOpt, hBkR] at hBkRel
    have hLt := isLive_id_lt (ctx.inBuf_isLive₀ ib (List.mem_of_getElem? hIB) idRaw hBkR)
    refine ⟨idRaw, ib, id, hBkRel, hRootSelf.symm ▸ .extIn i hIn hIB hBkR hLt, hRootSelf.symm ▸ .refl v, fun c hc => ?_⟩
    exact ⟨by unfold BufferVal.ContainsCoord at hc ⊢; rwa [← hDims],
      by simp [BufferVal.toAllocCoord, hCM]⟩

end Slinky.Builder
