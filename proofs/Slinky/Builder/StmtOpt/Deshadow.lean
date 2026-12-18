/-
Verified alpha-renaming / deshadowing pass (`deshadow`).

Renames any shadowed statement-level binder (including binders colliding with external
variables, free variables, or earlier sibling binders) to a fresh `Var` ID strictly above
`stmtMaxVarId`. Establishes global binder uniqueness (`StmtBindersUnique`), which is the
exact precondition required by `liftConstants` and simplifies downstream passes.

Proves:
- `deshadow_hasNoClosures`
- `deshadow_allCallsInSpec`
- `deshadow_bindersUnique`
- `deshadow_evalStmt_iff` (bidirectional `EvalStmt` equivalence)

Does NOT import `Slinky.Builder.Concurrency.NoFail` (kept below `Emit.lean` in the import DAG).
-/

module

public import Slinky.Builder.StmtOpt.RenameExpr

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Statement Binders & Uniqueness Specification -/

mutual

/-- All statement-level bound variables occurring anywhere inside a `Stmt`. -/
def stmtBinders : Stmt → List Var
  | .nop | .callStmt _ _ _ _ _ | .copyStmt _ _ _ _ _ _ | .check _ => []
  | .letStmt lets body _ _ _ => lets.map Prod.fst ++ stmtBinders body
  | .block ss => stmtListBinders ss
  | .loop sym _ _ _ body | .allocate sym _ _ _ body | .makeBuffer sym _ _ _ body
  | .cloneBuffer sym _ body | .cropBuffer sym _ _ body | .cropDim sym _ _ _ body
  | .sliceBuffer sym _ _ body | .sliceDim sym _ _ _ body | .transpose sym _ _ body =>
    sym :: stmtBinders body
  | .async sym? task body => stmtBinders task ++ sym?.toList ++ stmtBinders body

/-- All statement-level bound variables occurring in a list of statements. -/
def stmtListBinders : List Stmt → List Var
  | [] => []
  | s :: rest => stmtBinders s ++ stmtListBinders rest

end

/-- Global binder uniqueness invariant established by `deshadow`:
    every statement-level binder in `s` is distinct, disjoint from `extSyms`,
    and disjoint from `stmtFreeVars s`. -/
structure StmtBindersUnique (extSyms : List Var) (s : Stmt) : Prop where
  nodup : (stmtBinders s).Nodup
  disj_ext : ∀ v ∈ stmtBinders s, v ∉ extSyms
  disj_fvs : ∀ v ∈ stmtBinders s, v ∉ stmtFreeVars s

/-! ### Section 2: Statement Deshadowing (`deshadow`) -/

/-- State threaded sequentially through `deshadowAux` to ensure global binder uniqueness. -/
structure DeshadowSt where
  seen : List Var
  nextId : Nat

/-- Allocate a binder name for `v`: keep `v` if not in `st.seen`, otherwise allocate fresh `⟨st.nextId⟩`. -/
def allocBinder (st : DeshadowSt) (v : Var) : Var × DeshadowSt :=
  if v ∈ st.seen then
    let v' : Var := ⟨st.nextId⟩
    (v', { seen := v' :: st.seen, nextId := st.nextId + 1 })
  else
    (v, { seen := v :: st.seen, nextId := st.nextId })

/-- Deshadow a sequential list of `letStmt` bindings. -/
def deshadowLetBindings (ren : VarRen) (st : DeshadowSt) :
    List (Var × Expr) → List (Var × Expr) × VarRen × DeshadowSt
  | [] => ([], ren, st)
  | (v, e) :: rest =>
    let e' := renameExpr ren e
    let (v', st1) := allocBinder st v
    let (rest', ren', st2) := deshadowLetBindings (ren.set v v') st1 rest
    ((v', e') :: rest', ren', st2)

mutual

/-- Core state-passing alpha-renaming traversal for `deshadow`. -/
def deshadowAux (ren : VarRen) (st : DeshadowSt) : Stmt → Stmt × DeshadowSt
  | .nop => (.nop, st)
  | .callStmt opId ins outs scalars attrs =>
    (.callStmt opId (ins.map ren) (outs.map ren) (renameExprList ren scalars) attrs, st)
  | .copyStmt copyOp src srcX dst dstX pad? =>
    let srcRen := dstX.foldl (fun r v => r.set v v) ren
    (.copyStmt copyOp (ren src) (renameExprList srcRen srcX) (ren dst) dstX (pad?.map ren), st)
  | .letStmt lets body isCl isCo maxS =>
    if isCl then (.letStmt lets body true isCo maxS, st)
    else
      let (lets', ren', st1) := deshadowLetBindings ren st lets
      let (body', st2) := deshadowAux ren' st1 body
      (.letStmt lets' body' false isCo maxS, st2)
  | .block ss =>
    let (ss', st') := deshadowListAux ren st ss
    (.block ss', st')
  | .loop sym mw bounds step? body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.loop sym' (renameExpr ren mw) (renameIntervalExpr ren bounds) (renameOptExpr ren step?) body', st2)
  | .allocate sym storage es dims body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.allocate sym' storage (renameExpr ren es) (renameDimExprs ren dims) body', st2)
  | .makeBuffer sym base? es? dims body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.makeBuffer sym' (renameOptExpr ren base?) (renameOptExpr ren es?) (renameDimExprs ren dims) body', st2)
  | .cloneBuffer sym src body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.cloneBuffer sym' (ren src) body', st2)
  | .cropBuffer sym src bounds body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.cropBuffer sym' (ren src) (renameBoxExpr ren bounds) body', st2)
  | .cropDim sym src dim bounds body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.cropDim sym' (ren src) dim (renameIntervalExpr ren bounds) body', st2)
  | .sliceBuffer sym src atCoords body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.sliceBuffer sym' (ren src) (renameExprOptList ren atCoords) body', st2)
  | .sliceDim sym src dim atCoord body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.sliceDim sym' (ren src) dim (renameExpr ren atCoord) body', st2)
  | .transpose sym src dims body =>
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    (.transpose sym' (ren src) dims body', st2)
  | .async sym? task body =>
    let (task', st1) := deshadowAux ren st task
    match sym? with
    | none =>
      let (body', st2) := deshadowAux ren st1 body
      (.async none task' body', st2)
    | some v =>
      let (v', st2) := allocBinder st1 v
      let (body', st3) := deshadowAux (ren.set v v') st2 body
      (.async (some v') task' body', st3)
  | .check cond => (.check (renameExpr ren cond), st)

def deshadowListAux (ren : VarRen) (st : DeshadowSt) : List Stmt → List Stmt × DeshadowSt
  | [] => ([], st)
  | s :: rest =>
    let (s', st1) := deshadowAux ren st s
    let (rest', st2) := deshadowListAux ren st1 rest
    (s' :: rest', st2)

end

/-- Top-level verified deshadowing pass: guarantees all statement-level binders are
    globally unique and disjoint from `extSyms` and `stmtFreeVars`. -/
def deshadow (s : Stmt) (extSyms : List Var) : Stmt :=
  let initSeen := extSyms ++ stmtFreeVars s
  let baseId := max (initSeen.foldl (fun acc v => max acc v.id) 0) (stmtMaxVarId s) + 1
  (deshadowAux id { seen := initSeen, nextId := baseId } s).1

/-! ### Section 3: Structural Invariants (`DeshadowPost`, `hasNoClosures`, `AllCallsInSpec`) -/

/-- Input invariant for `deshadowAux`. -/
structure DeshadowPre (baseId : Nat) (ren : VarRen) (st : DeshadowSt) (fvs : List Var) : Prop where
  base_le : baseId ≤ st.nextId
  seen_lt : ∀ v ∈ st.seen, v.id < st.nextId
  ren_safe : RenSafe baseId ren
  fvs_seen : ∀ v ∈ fvs, ren v ∈ st.seen

/-- Output postcondition for `deshadowAux` establishing global binder uniqueness, freshness,
    and free-variable image preservation. -/
structure DeshadowPost (ren : VarRen) (st st' : DeshadowSt) (binders fvs fvs' : List Var) : Prop where
  nextId_le : st.nextId ≤ st'.nextId
  seen_lt : ∀ v ∈ st'.seen, v.id < st'.nextId
  seen_sub : ∀ v ∈ st.seen, v ∈ st'.seen
  nodup : binders.Nodup
  fresh : ∀ v ∈ binders, v ∉ st.seen
  in_seen' : ∀ v ∈ binders, v ∈ st'.seen
  fvs_img : ∀ u ∈ fvs', ∃ x ∈ fvs, ren x = u

private theorem allocBinder_props {baseId : Nat} {st : DeshadowSt} {v : Var}
    (hBase : baseId ≤ st.nextId) (hSeenLt : ∀ u ∈ st.seen, u.id < st.nextId) (hVLt : v.id < baseId) :
    let p := allocBinder st v
    p.1 ∉ st.seen ∧
    (p.1 = v ∨ baseId ≤ p.1.id) ∧
    p.2.seen = p.1 :: st.seen ∧
    st.nextId ≤ p.2.nextId ∧
    (∀ u ∈ p.2.seen, u.id < p.2.nextId) := by
  unfold allocBinder
  split
  · refine ⟨fun hm => Nat.lt_irrefl _ (hSeenLt _ hm), Or.inr hBase, rfl, Nat.le_succ _, fun u hu => ?_⟩
    rcases List.mem_cons.mp hu with rfl | hr
    · exact Nat.lt_succ_self _
    · exact Nat.lt_succ_of_lt (hSeenLt u hr)
  · rename_i hMem
    refine ⟨hMem, Or.inl rfl, rfl, Nat.le_refl _, fun u hu => ?_⟩
    rcases List.mem_cons.mp hu with rfl | hr
    · exact Nat.lt_of_lt_of_le hVLt hBase
    · exact hSeenLt u hr

theorem deshadowPre_alloc {baseId : Nat} {ren : VarRen} {st : DeshadowSt} {fvs : List Var} {v : Var}
    (hBase : baseId ≤ st.nextId) (hSeenLt : ∀ u ∈ st.seen, u.id < st.nextId)
    (hSafe : RenSafe baseId ren) (hVLt : v.id < baseId)
    (hFvs : ∀ x ∈ fvs.filter (· != v), ren x ∈ st.seen) :
    let (v', st1) := allocBinder st v
    v' ∉ st.seen ∧ st1.seen = v' :: st.seen ∧ st.nextId ≤ st1.nextId ∧
    DeshadowPre baseId (ren.set v v') st1 fvs := by
  have hA := allocBinder_props hBase hSeenLt hVLt
  rcases hEq : allocBinder st v with ⟨v', st1⟩
  rw [hEq] at hA
  refine ⟨hA.1, hA.2.2.1, hA.2.2.2.1, Nat.le_trans hBase hA.2.2.2.1, hA.2.2.2.2, ?_, ?_⟩
  · rcases hA.2.1 with rfl | hge
    · exact renSafe_set_self hSafe v'
    · exact renSafe_set_fresh hSafe v hge
  · intro x hx
    rw [hA.2.2.1]
    by_cases hxv : x = v
    · subst hxv; simp [VarRen.set]
    · rw [VarRen.set_ne ren v' hxv]
      exact List.mem_cons_of_mem _ (hFvs x (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩))

theorem deshadow_bindStep {baseId : Nat} {ren : VarRen} {dst : DeshadowSt} {e₁ e₂ : Env}
    {v : Var} {fvs : List Var}
    (hPre : DeshadowPre baseId ren dst (fvs.filter (· != v))) (hVLt : v.id < baseId)
    (hRel : EnvRenRel (fvs.filter (· != v)) ren e₁ e₂) :
    let (v', dst1) := allocBinder dst v
    DeshadowPre baseId (ren.set v v') dst1 fvs ∧
    ∀ val, EnvRenRel fvs (ren.set v v') (e₁.set v' val) (e₂.set v val) := by
  have hStep := deshadowPre_alloc hPre.base_le hPre.seen_lt hPre.ren_safe hVLt hPre.fvs_seen
  rcases hAl : allocBinder dst v with ⟨v', dst1⟩; rw [hAl] at hStep
  exact ⟨hStep.2.2.2, fun val => envRenRel_set_fresh (fun x hx hxv he =>
    hStep.1 (he ▸ hPre.fvs_seen x (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩))) hRel⟩

private theorem deshadowLetBindings_props {baseId : Nat} :
    ∀ (lets : List (Var × Expr)) (bodyFVs : List Var) {ren : VarRen} {st : DeshadowSt},
      DeshadowPre baseId ren st (exprLetsFreeVars lets bodyFVs) →
      (∀ p ∈ lets, p.1.id < baseId ∧ exprMaxVarId p.2 < baseId) →
      let (lets', ren', st') := deshadowLetBindings ren st lets
      st.nextId ≤ st'.nextId ∧
      (∀ v ∈ st'.seen, v.id < st'.nextId) ∧
      (∀ v ∈ st.seen, v ∈ st'.seen) ∧
      (lets'.map Prod.fst).Nodup ∧
      (∀ v ∈ lets'.map Prod.fst, v ∉ st.seen) ∧
      (∀ v ∈ lets'.map Prod.fst, v ∈ st'.seen) ∧
      DeshadowPre baseId ren' st' bodyFVs ∧
      (∀ bodyFVs', (∀ u ∈ bodyFVs', ∃ x ∈ bodyFVs, ren' x = u) →
        ∀ u ∈ exprLetsFreeVars lets' bodyFVs', ∃ x ∈ exprLetsFreeVars lets bodyFVs, ren x = u)
  | [], bodyFVs, ren, st, hPre, _ => by
    simp only [deshadowLetBindings, List.map_nil]
    exact ⟨Nat.le_refl _, hPre.seen_lt, fun _ h => h, List.nodup_nil,
      fun _ h => by simp at h, fun _ h => by simp at h, hPre, fun _ h u hu => h u hu⟩
  | (v, e) :: rest, bodyFVs, ren, st, hPre, hLt => by
    simp only [exprLetsFreeVars] at hPre
    have hV := hLt (v, e) List.mem_cons_self
    have hStep := deshadowPre_alloc hPre.base_le hPre.seen_lt hPre.ren_safe hV.1
      (fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx))
    rcases hAlloc : allocBinder st v with ⟨v', st1⟩
    rw [hAlloc] at hStep
    obtain ⟨hvFresh, hSt1Seen, hNext1, hPre1⟩ := hStep
    have hIH := deshadowLetBindings_props rest bodyFVs hPre1
      (fun p hp => hLt p (List.mem_cons_of_mem _ hp))
    rcases hRest : deshadowLetBindings (ren.set v v') st1 rest with ⟨rest', ren', st2⟩
    rw [hRest] at hIH
    obtain ⟨hNext2, hSeenLt2, hSub2, hNd2, hFresh2, hIn2, hPre2, hFvs2⟩ := hIH
    simp only [deshadowLetBindings, hAlloc, hRest, List.map_cons, List.nodup_cons]
    refine ⟨Nat.le_trans hNext1 hNext2, hSeenLt2,
      fun u hu => hSub2 u (by rw [hSt1Seen]; exact List.mem_cons_of_mem _ hu),
      ⟨fun hm => hFresh2 v' hm (by rw [hSt1Seen]; exact List.mem_cons_self), hNd2⟩,
      fun u hu => ?_, fun u hu => ?_, hPre2, fun bodyFVs' hBF u hu => ?_⟩
    · rcases List.mem_cons.mp hu with rfl | hr
      · exact hvFresh
      · intro hm; exact hFresh2 u hr (by rw [hSt1Seen]; exact List.mem_cons_of_mem _ hm)
    · rcases List.mem_cons.mp hu with rfl | hr
      · exact hSub2 u (by rw [hSt1Seen]; exact List.mem_cons_self)
      · exact hIn2 u hr
    · simp only [exprLetsFreeVars, List.mem_append, List.mem_filter, bne_iff_ne] at hu ⊢
      rcases hu with h1 | ⟨h2, hne⟩
      · obtain ⟨x, hx, he⟩ := renameExpr_freeVars h1; exact ⟨x, Or.inl hx, he⟩
      · obtain ⟨x, hx, he⟩ := hFvs2 bodyFVs' hBF u h2
        by_cases hxv : x = v
        · subst hxv; rw [VarRen.set_self] at he; exact absurd he.symm hne
        · rw [VarRen.set_ne ren v' hxv] at he; exact ⟨x, Or.inr ⟨hx, hxv⟩, he⟩

private theorem deshadowPost_bind1 {ren : VarRen} {st st1 st2 : DeshadowSt} {v v' : Var}
    {bs fvsB fvsB' extra extra' : List Var}
    (hFresh : v' ∉ st.seen) (hSt1 : st1.seen = v' :: st.seen) (hN1 : st.nextId ≤ st1.nextId)
    (hExtra : ∀ u ∈ extra', ∃ x ∈ extra, ren x = u)
    (hP : DeshadowPost (ren.set v v') st1 st2 bs fvsB fvsB') :
    DeshadowPost ren st st2 (v' :: bs) (extra ++ fvsB.filter (· != v)) (extra' ++ fvsB'.filter (· != v')) := by
  refine ⟨Nat.le_trans hN1 hP.nextId_le, hP.seen_lt,
    fun u hu => hP.seen_sub u (by rw [hSt1]; exact List.mem_cons_of_mem _ hu),
    List.nodup_cons.mpr ⟨fun hm => hP.fresh v' hm (by rw [hSt1]; exact List.mem_cons_self), hP.nodup⟩,
    fun u hu => (List.mem_cons.mp hu).elim (fun he => he ▸ hFresh)
      (fun hr hm => hP.fresh u hr (by rw [hSt1]; exact List.mem_cons_of_mem _ hm)),
    fun u hu => (List.mem_cons.mp hu).elim (fun he => he ▸ hP.seen_sub v' (by rw [hSt1]; exact List.mem_cons_self))
      (fun hr => hP.in_seen' u hr),
    fun u hu => ?_⟩
  rcases List.mem_append.mp hu with h1 | h2
  · obtain ⟨x, hx, he⟩ := hExtra u h1; exact ⟨x, List.mem_append_left _ hx, he⟩
  · obtain ⟨hIn, hNe⟩ := List.mem_filter.mp h2
    obtain ⟨x, hx, he⟩ := hP.fvs_img u hIn
    by_cases hxv : x = v
    · subst hxv; rw [VarRen.set_self] at he; exact absurd he.symm (bne_iff_ne.mp hNe)
    · rw [VarRen.set_ne ren v' hxv] at he
      exact ⟨x, List.mem_append_right _ (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩), he⟩

private theorem deshadowPost_seq {ren : VarRen} {st st1 st2 : DeshadowSt}
    {bs1 bs2 fvs1 fvs2 fvs1' fvs2' : List Var}
    (hP1 : DeshadowPost ren st st1 bs1 fvs1 fvs1')
    (hP2 : DeshadowPost ren st1 st2 bs2 fvs2 fvs2') :
    DeshadowPost ren st st2 (bs1 ++ bs2) (fvs1 ++ fvs2) (fvs1' ++ fvs2') := by
  refine ⟨Nat.le_trans hP1.nextId_le hP2.nextId_le, hP2.seen_lt,
    fun u hu => hP2.seen_sub u (hP1.seen_sub u hu),
    List.nodup_append.mpr ⟨hP1.nodup, hP2.nodup, fun a ha b hb he => hP2.fresh b hb (he ▸ hP1.in_seen' a ha)⟩,
    fun u hu => (List.mem_append.mp hu).elim (hP1.fresh u) (fun hr hm => hP2.fresh u hr (hP1.seen_sub u hm)),
    fun u hu => (List.mem_append.mp hu).elim (fun hl => hP2.seen_sub u (hP1.in_seen' u hl)) (hP2.in_seen' u),
    fun u hu => ?_⟩
  rcases List.mem_append.mp hu with h1 | h2
  · obtain ⟨x, hx, he⟩ := hP1.fvs_img u h1; exact ⟨x, List.mem_append_left _ hx, he⟩
  · obtain ⟨x, hx, he⟩ := hP2.fvs_img u h2; exact ⟨x, List.mem_append_right _ hx, he⟩

private theorem deshadowPost_leaf {baseId : Nat} {ren : VarRen} {st : DeshadowSt} {fvs fvs' : List Var}
    (hPre : DeshadowPre baseId ren st fvs) (hImg : ∀ u ∈ fvs', ∃ x ∈ fvs, ren x = u) :
    DeshadowPost ren st st [] fvs fvs' :=
  ⟨Nat.le_refl _, hPre.seen_lt, fun _ h => h, List.nodup_nil,
    (fun _ h => by cases h), (fun _ h => by cases h), hImg⟩

private theorem deshadowPre_left {baseId : Nat} {ren : VarRen} {st : DeshadowSt} {fvs1 fvs2 : List Var}
    (hPre : DeshadowPre baseId ren st (fvs1 ++ fvs2)) : DeshadowPre baseId ren st fvs1 :=
  ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_append_left _ hx)⟩

private theorem deshadowPre_next {baseId : Nat} {ren : VarRen} {st st1 : DeshadowSt}
    {bs1 fvs1 fvs1' fvs2 : List Var}
    (hPre : DeshadowPre baseId ren st (fvs1 ++ fvs2)) (hP1 : DeshadowPost ren st st1 bs1 fvs1 fvs1') :
    DeshadowPre baseId ren st1 fvs2 :=
  ⟨Nat.le_trans hPre.base_le hP1.nextId_le, hP1.seen_lt, hPre.ren_safe,
    fun x hx => hP1.seen_sub _ (hPre.fvs_seen x (List.mem_append_right _ hx))⟩

private theorem fvs_img_cons {ren : VarRen} {src : Var} {xs xs' : List Var}
    (h : ∀ u ∈ xs', ∃ x ∈ xs, ren x = u) :
    ∀ u ∈ ren src :: xs', ∃ x ∈ src :: xs, ren x = u := fun u hu =>
  (List.mem_cons.mp hu).elim (fun he => ⟨src, List.mem_cons_self, he.symm⟩)
    (fun hr => let ⟨x, hx, he⟩ := h u hr; ⟨x, List.mem_cons_of_mem _ hx, he⟩)

private theorem fvs_img_append {ren : VarRen} {xs xs' ys ys' : List Var}
    (hx : ∀ u ∈ xs', ∃ x ∈ xs, ren x = u) (hy : ∀ u ∈ ys', ∃ x ∈ ys, ren x = u) :
    ∀ u ∈ xs' ++ ys', ∃ x ∈ xs ++ ys, ren x = u := fun u hu =>
  (List.mem_append.mp hu).elim
    (fun h => let ⟨x, hm, he⟩ := hx u h; ⟨x, List.mem_append_left _ hm, he⟩)
    (fun h => let ⟨x, hm, he⟩ := hy u h; ⟨x, List.mem_append_right _ hm, he⟩)

private theorem deshadow_copyStmt_fvs {ren : VarRen} {src dst : Var} {srcX : List Expr}
    {dstX : List Var} {pad? : Option Var} :
    ∀ u ∈ ([ren src, ren dst] ++ (pad?.map ren).toList) ++
      (exprListFreeVars (renameExprList (dstX.foldl (fun r v => r.set v v) ren) srcX)).filter (fun v => !(v ∈ dstX)),
      ∃ x ∈ ([src, dst] ++ pad?.toList) ++ (exprListFreeVars srcX).filter (fun v => !(v ∈ dstX)), ren x = u := by
  have hFoldNe : ∀ (ds : List Var) (r : VarRen) (x : Var), x ∉ ds →
      ds.foldl (fun acc v => acc.set v v) r x = r x := by
    intro ds; induction ds with
    | nil => intros; rfl
    | cons d rs ih =>
      intro r x hx; simp only [List.mem_cons, not_or] at hx
      rw [List.foldl_cons, ih _ x hx.2, VarRen.set_ne r d hx.1]
  have hFoldMem : ∀ (ds : List Var) (r : VarRen) (x : Var), x ∈ ds →
      ds.foldl (fun acc v => acc.set v v) r x = x := by
    intro ds; induction ds with
    | nil => intro _ _ h; simp at h
    | cons d rs ih =>
      intro r x hx; simp only [List.mem_cons] at hx; rw [List.foldl_cons]
      by_cases hxr : x ∈ rs
      · exact ih _ x hxr
      · rcases hx with rfl | hr
        · rw [hFoldNe rs _ x hxr, VarRen.set_self]
        · exact absurd hr hxr
  intro u hu
  simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    List.mem_filter, Bool.not_eq_true', decide_eq_false_iff_not] at hu ⊢
  rcases hu with ((rfl | rfl) | hPad) | ⟨hSrc, hNotDst⟩
  · exact ⟨src, Or.inl (Or.inl (Or.inl rfl)), rfl⟩
  · exact ⟨dst, Or.inl (Or.inl (Or.inr rfl)), rfl⟩
  · cases pad? with
    | none => simp at hPad
    | some p =>
      simp only [Option.map_some, Option.toList_some, List.mem_singleton] at hPad; subst hPad
      exact ⟨p, Or.inl (Or.inr (by simp)), rfl⟩
  · obtain ⟨x, hx, he⟩ := renameExprList_freeVars hSrc
    by_cases hxD : x ∈ dstX
    · rw [hFoldMem dstX ren x hxD] at he; subst he; exact absurd hxD hNotDst
    · rw [hFoldNe dstX ren x hxD] at he; exact ⟨x, Or.inr ⟨hx, hxD⟩, he⟩

private theorem deshadowAux_bind1_step {baseId : Nat} {ren : VarRen} {st : DeshadowSt}
    {sym : Var} {body : Stmt} {extra extra' : List Var}
    (hPre : DeshadowPre baseId ren st (extra ++ (stmtFreeVars body).filter (· != sym)))
    (hSymLt : sym.id < baseId)
    (hExtra : ∀ u ∈ extra', ∃ x ∈ extra, ren x = u)
    (hBody : ∀ {ren' st1}, DeshadowPre baseId ren' st1 (stmtFreeVars body) →
      let (body', st2) := deshadowAux ren' st1 body
      DeshadowPost ren' st1 st2 (stmtBinders body') (stmtFreeVars body) (stmtFreeVars body') ∧
      stmtHasNoClosures body' = true) :
    let (sym', st1) := allocBinder st sym
    let (body', st2) := deshadowAux (ren.set sym sym') st1 body
    DeshadowPost ren st st2 (sym' :: stmtBinders body')
      (extra ++ (stmtFreeVars body).filter (· != sym))
      (extra' ++ (stmtFreeVars body').filter (· != sym')) ∧
    stmtHasNoClosures body' = true := by
  have hStep := deshadowPre_alloc hPre.base_le hPre.seen_lt hPre.ren_safe hSymLt
    (fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx))
  rcases hAl : allocBinder st sym with ⟨sym', st1⟩; rw [hAl] at hStep
  obtain ⟨hFr, hSt1, hN1, hPre1⟩ := hStep
  have hBP := hBody hPre1
  rcases hB : deshadowAux (ren.set sym sym') st1 body with ⟨body', st2⟩; rw [hB] at hBP
  simp only [hB]
  exact ⟨deshadowPost_bind1 hFr hSt1 hN1 hExtra hBP.1, hBP.2⟩

private theorem deshadowListAux_props_step {baseId n : Nat}
    (ih : ∀ (s : Stmt), sizeOf s < n → ∀ {ren st},
      stmtHasNoClosures s = true → stmtMaxVarId s < baseId →
      DeshadowPre baseId ren st (stmtFreeVars s) →
      let (s', st') := deshadowAux ren st s
      DeshadowPost ren st st' (stmtBinders s') (stmtFreeVars s) (stmtFreeVars s') ∧ stmtHasNoClosures s' = true)
    {ss : List Stmt} {ren : VarRen} {st : DeshadowSt} (hle : sizeOf ss ≤ n)
    (hNC : stmtListHasNoClosures ss = true) (hLt : stmtListMaxVarId ss < baseId)
    (hPre : DeshadowPre baseId ren st (stmtListFreeVars ss)) :
    let (ss', st') := deshadowListAux ren st ss
    DeshadowPost ren st st' (stmtListBinders ss') (stmtListFreeVars ss) (stmtListFreeVars ss') ∧
    stmtListHasNoClosures ss' = true := by
  induction ss generalizing st with
  | nil => exact ⟨deshadowPost_leaf hPre (fun _ h => by cases h), rfl⟩
  | cons s rest ihL =>
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
    simp only [stmtListMaxVarId, Nat.max_lt] at hLt; simp only [stmtListFreeVars] at hPre
    have hP1 := ih s (by simp at hle; omega) hNC.1 hLt.1 (deshadowPre_left hPre)
    rcases hS : deshadowAux ren st s with ⟨s', st1⟩; rw [hS] at hP1
    obtain ⟨hPS, hNCS'⟩ := hP1
    have hP2 := ihL (by simp at hle; omega) hNC.2 hLt.2 (deshadowPre_next hPre hPS)
    rcases hR : deshadowListAux ren st1 rest with ⟨rest', st2⟩; rw [hR] at hP2
    obtain ⟨hPR, hNCR'⟩ := hP2
    simp only [deshadowListAux, hS, hR, stmtListBinders, stmtListFreeVars, stmtListHasNoClosures,
      hNCS', hNCR', Bool.and_self]
    exact ⟨deshadowPost_seq hPS hPR, trivial⟩

theorem deshadowAux_props_all (baseId : Nat) :
    (∀ (s : Stmt) {ren : VarRen} {st : DeshadowSt},
      stmtHasNoClosures s = true → stmtMaxVarId s < baseId →
      DeshadowPre baseId ren st (stmtFreeVars s) →
      let (s', st') := deshadowAux ren st s
      DeshadowPost ren st st' (stmtBinders s') (stmtFreeVars s) (stmtFreeVars s') ∧
      stmtHasNoClosures s' = true) ∧
    (∀ (ss : List Stmt) {ren : VarRen} {st : DeshadowSt},
      stmtListHasNoClosures ss = true → stmtListMaxVarId ss < baseId →
      DeshadowPre baseId ren st (stmtListFreeVars ss) →
      let (ss', st') := deshadowListAux ren st ss
      DeshadowPost ren st st' (stmtListBinders ss') (stmtListFreeVars ss) (stmtListFreeVars ss') ∧
      stmtListHasNoClosures ss' = true) := by
  suffices h : ∀ (n : Nat) (s : Stmt), sizeOf s < n → ∀ {ren st},
      stmtHasNoClosures s = true → stmtMaxVarId s < baseId →
      DeshadowPre baseId ren st (stmtFreeVars s) →
      let (s', st') := deshadowAux ren st s
      DeshadowPost ren st st' (stmtBinders s') (stmtFreeVars s) (stmtFreeVars s') ∧ stmtHasNoClosures s' = true by
    exact ⟨fun s => h (sizeOf s + 1) s (Nat.lt_succ_self _),
      fun ss => deshadowListAux_props_step (h (sizeOf ss)) le_rfl⟩
  intro n; induction n with
  | zero => intro _ h; omega
  | succ n ih =>
    intro s hle ren st hNC hLt hPre
    cases s with
    | nop => exact ⟨deshadowPost_leaf hPre (fun _ h => by cases h), rfl⟩
    | callStmt opId ins outs scalars attrs =>
      refine ⟨deshadowPost_leaf hPre (fun u hu => ?_), rfl⟩
      simp only [stmtFreeVars, List.mem_append, List.mem_map] at hu ⊢
      rcases hu with (⟨x, hx, rfl⟩ | ⟨x, hx, rfl⟩) | hSc
      · exact ⟨x, Or.inl (Or.inl hx), rfl⟩
      · exact ⟨x, Or.inl (Or.inr hx), rfl⟩
      · obtain ⟨x, hx, he⟩ := renameExprList_freeVars hSc; exact ⟨x, Or.inr hx, he⟩
    | copyStmt copyOp src srcX dst dstX pad? =>
      exact ⟨deshadowPost_leaf hPre deshadow_copyStmt_fvs, rfl⟩
    | check cond =>
      exact ⟨deshadowPost_leaf hPre (fun _ => renameExpr_freeVars), rfl⟩
    | letStmt lets body isCl isCo maxS =>
      simp only [stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hNC
      rcases hNC with ⟨rfl, hNCB⟩
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hPre
      have hLetsLt : ∀ p ∈ lets, p.1.id < baseId ∧ exprMaxVarId p.2 < baseId := fun p hp =>
        Nat.max_lt.mp (Nat.lt_of_le_of_lt (foldl_max_mem (fun q : Var × Expr => max q.1.id (exprMaxVarId q.2)) lets 0 hp) hLt.1)
      have hLP := deshadowLetBindings_props lets (stmtFreeVars body) hPre hLetsLt
      rcases hL : deshadowLetBindings ren st lets with ⟨lets', ren', st1⟩
      rw [hL] at hLP
      obtain ⟨hN1, _, hSub1, hNd1, hFr1, hIn1, hPre1, hFvs1⟩ := hLP
      have hBP := ih body (by simp at hle; omega) hNCB hLt.2 hPre1
      rcases hB : deshadowAux ren' st1 body with ⟨body', st2⟩; rw [hB] at hBP
      obtain ⟨hP2, hNCB'⟩ := hBP
      simp only [deshadowAux, Bool.false_eq_true, ↓reduceIte, hL, hB, stmtBinders, stmtFreeVars,
        stmtHasNoClosures, Bool.not_false, Bool.true_and]
      exact ⟨⟨Nat.le_trans hN1 hP2.nextId_le, hP2.seen_lt, fun u hu => hP2.seen_sub u (hSub1 u hu),
        List.nodup_append.mpr ⟨hNd1, hP2.nodup, fun a ha b hb he => hP2.fresh b hb (he ▸ hIn1 a ha)⟩,
        fun u hu => (List.mem_append.mp hu).elim (hFr1 u) (fun hr hm => hP2.fresh u hr (hSub1 u hm)),
        fun u hu => (List.mem_append.mp hu).elim (fun hl => hP2.seen_sub u (hIn1 u hl)) (hP2.in_seen' u),
        hFvs1 (stmtFreeVars body') hP2.fvs_img⟩, hNCB'⟩
    | block ss => exact deshadowListAux_props_step ih (by simp at hle; omega) hNC hLt hPre
    | loop sym mw bounds step? body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      exact deshadowAux_bind1_step hPre hLt.1.1.1.1
        (fvs_img_append (fvs_img_append (fun _ => renameExpr_freeVars) (fun _ => renameIntervalExpr_freeVars)) (fun _ => renameOptExpr_freeVars))
        (fun hP => ih body (by simp at hle; omega) hNC hLt.2 hP)
    | allocate sym storage es dims body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      have hSymLt : sym.id < baseId := Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge dimExprMaxVarId dims _)) hLt.1
      exact deshadowAux_bind1_step hPre hSymLt
        (fvs_img_append (fun _ => renameExpr_freeVars) (fun _ => renameDimExprs_freeVars))
        (fun hP => ih body (by simp at hle; omega) hNC hLt.2 hP)
    | makeBuffer sym base? es? dims body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      have hSymLt : sym.id < baseId := Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge dimExprMaxVarId dims _)) hLt.1
      exact deshadowAux_bind1_step hPre hSymLt
        (fvs_img_append (fvs_img_append (fun _ => renameOptExpr_freeVars) (fun _ => renameOptExpr_freeVars)) (fun _ => renameDimExprs_freeVars))
        (fun hP => ih body (by simp at hle; omega) hNC hLt.2 hP)
    | cloneBuffer sym src body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      exact deshadowAux_bind1_step (extra := [src]) (extra' := [ren src]) hPre hLt.1.1
        (fvs_img_cons (fun _ h => by cases h)) (fun hP => ih body (by simp at hle; omega) hNC hLt.2 hP)
    | cropBuffer sym src bounds body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      exact deshadowAux_bind1_step (extra := src :: intervalListFreeVars bounds)
        (extra' := ren src :: intervalListFreeVars (renameBoxExpr ren bounds)) hPre hLt.1.1
        (fvs_img_cons (fun _ => renameBoxExpr_freeVars)) (fun hP => ih body (by simp at hle; omega) hNC hLt.2.2 hP)
    | cropDim sym src dim bounds body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      exact deshadowAux_bind1_step (extra := src :: intervalFreeVars bounds)
        (extra' := ren src :: intervalFreeVars (renameIntervalExpr ren bounds)) hPre hLt.1.1
        (fvs_img_cons (fun _ => renameIntervalExpr_freeVars)) (fun hP => ih body (by simp at hle; omega) hNC hLt.2.2 hP)
    | sliceBuffer sym src atCoords body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      have hSymLt : sym.id < baseId := Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge optExprMaxVarId atCoords _)) hLt.1
      exact deshadowAux_bind1_step (extra := src :: exprOptListFreeVars atCoords)
        (extra' := ren src :: exprOptListFreeVars (renameExprOptList ren atCoords)) hPre hSymLt
        (fvs_img_cons (fun _ => renameExprOptList_freeVars)) (fun hP => ih body (by simp at hle; omega) hNC hLt.2 hP)
    | sliceDim sym src dim atCoord body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      exact deshadowAux_bind1_step (extra := src :: exprFreeVars atCoord)
        (extra' := ren src :: exprFreeVars (renameExpr ren atCoord)) hPre hLt.1.1
        (fvs_img_cons (fun _ => renameExpr_freeVars)) (fun hP => ih body (by simp at hle; omega) hNC hLt.2.2 hP)
    | transpose sym src dims body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      exact deshadowAux_bind1_step (extra := [src]) (extra' := [ren src]) hPre hLt.1.1
        (fvs_img_cons (fun _ h => by cases h)) (fun hP => ih body (by simp at hle; omega) hNC hLt.2 hP)
    | async sym? task body =>
      simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre
      have hTP := ih task (by simp at hle; omega) hNC.1 hLt.2.1 (deshadowPre_left hPre)
      rcases hT : deshadowAux ren st task with ⟨task', st1⟩; rw [hT] at hTP
      obtain ⟨hPT, hNCT'⟩ := hTP
      cases sym? with
      | none =>
        have hBP := ih body (by simp at hle; omega) hNC.2 hLt.2.2 (deshadowPre_next hPre hPT)
        rcases hB : deshadowAux ren st1 body with ⟨body', st2⟩; rw [hB] at hBP
        obtain ⟨hPB, hNCB'⟩ := hBP
        simp only [deshadowAux, hT, hB, stmtBinders, Option.toList_none, List.append_nil,
          stmtFreeVars, stmtHasNoClosures, hNCT', hNCB', Bool.and_self]
        exact ⟨deshadowPost_seq hPT hPB, trivial⟩
      | some v =>
        have hP2 := deshadowAux_bind1_step (extra := []) (extra' := [])
          (deshadowPre_next hPre hPT) hLt.1 (fun _ h => by cases h)
          (fun hP => ih body (by simp at hle; omega) hNC.2 hLt.2.2 hP)
        rcases hAl : allocBinder st1 v with ⟨v', st2⟩; rw [hAl] at hP2; dsimp only at hP2
        rcases hB : deshadowAux (ren.set v v') st2 body with ⟨body', st3⟩; rw [hB] at hP2; dsimp only at hP2
        obtain ⟨hPB, hNCB'⟩ := hP2
        simp only [List.nil_append] at hPB
        simp only [deshadowAux, hT, hAl, hB, stmtBinders, Option.toList_some, List.append_assoc,
          List.singleton_append, stmtFreeVars, stmtHasNoClosures, hNCT', hNCB', Bool.and_self]
        exact ⟨deshadowPost_seq hPT hPB, trivial⟩

/-- `deshadow` preserves `stmtHasNoClosures`. -/
theorem deshadow_hasNoClosures {s : Stmt} {extSyms : List Var} (hNC : stmtHasNoClosures s = true) :
    stmtHasNoClosures (deshadow s extSyms) = true := by
  unfold deshadow
  set initSeen := extSyms ++ stmtFreeVars s
  set baseId := max (initSeen.foldl (fun acc v => max acc v.id) 0) (stmtMaxVarId s) + 1
  have hPre : DeshadowPre baseId id { seen := initSeen, nextId := baseId } (stmtFreeVars s) :=
    ⟨Nat.le_refl _, fun v hv => Nat.lt_succ_of_le (Nat.le_trans (foldl_max_mem Var.id initSeen 0 hv) (Nat.le_max_left _ _)),
      renSafe_id baseId, fun v hv => List.mem_append_right _ hv⟩
  exact (deshadowAux_props_all baseId).1 s hNC (Nat.lt_succ_of_le (Nat.le_max_right _ _)) hPre |>.2

/-- `deshadow` establishes `StmtBindersUnique extSyms (deshadow s extSyms)`. -/
theorem deshadow_bindersUnique {s : Stmt} {extSyms : List Var} (hNC : stmtHasNoClosures s = true) :
    StmtBindersUnique extSyms (deshadow s extSyms) := by
  unfold deshadow
  set initSeen := extSyms ++ stmtFreeVars s
  set baseId := max (initSeen.foldl (fun acc v => max acc v.id) 0) (stmtMaxVarId s) + 1
  have hPre : DeshadowPre baseId id { seen := initSeen, nextId := baseId } (stmtFreeVars s) :=
    ⟨Nat.le_refl _, fun v hv => Nat.lt_succ_of_le (Nat.le_trans (foldl_max_mem Var.id initSeen 0 hv) (Nat.le_max_left _ _)),
      renSafe_id baseId, fun v hv => List.mem_append_right _ hv⟩
  have hP := (deshadowAux_props_all baseId).1 s hNC (Nat.lt_succ_of_le (Nat.le_max_right _ _)) hPre |>.1
  refine ⟨hP.nodup, fun v hv hm => hP.fresh v hv (List.mem_append_left _ hm), fun v hv hfv => ?_⟩
  obtain ⟨x, hx, rfl⟩ := hP.fvs_img v hfv
  exact hP.fresh x hv (List.mem_append_right _ hx)

/-- `deshadow` preserves `AllCallsInSpec`. -/
theorem deshadow_allCallsInSpec (spec : PipelineSpec) {s : Stmt} {extSyms : List Var} :
    AllCallsInSpec spec (deshadow s extSyms) ↔ AllCallsInSpec spec s := by
  suffices h : ∀ (n : Nat),
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ ren st,
        AllCallsInSpec spec (deshadowAux ren st s).1 ↔ AllCallsInSpec spec s) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ ren st,
        AllCallsInSpecList spec (deshadowListAux ren st ss).1 ↔ AllCallsInSpecList spec ss) by
    exact (h (sizeOf s)).1 s le_rfl _ _
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle ren st
      cases s with
      | nop | copyStmt _ _ _ _ _ _ | check _ => exact Iff.rfl
      | callStmt opId ins outs scalars attrs =>
        simp [deshadowAux, AllCallsInSpec]
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => exact Iff.rfl
        | false => exact (ih _ (by simp at hle; omega)).1 body le_rfl _ _
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl ren st
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ _
      | async sym? task body =>
        cases sym? with
        | none => exact and_congr ((ih _ (by simp at hle; omega)).1 task le_rfl _ _)
                    ((ih _ (by simp at hle; omega)).1 body le_rfl _ _)
        | some _ => exact and_congr ((ih _ (by simp at hle; omega)).1 task le_rfl _ _)
                      ((ih _ (by simp at hle; omega)).1 body le_rfl _ _)
    · intro ss hle ren st
      cases ss with
      | nil => exact Iff.rfl
      | cons s rest =>
        exact and_congr ((ih _ (by simp at hle; omega)).1 s le_rfl _ _)
          ((ih _ (by simp at hle; omega)).2 rest le_rfl _ _)

/-! ### Section 4: Bidirectional Sequential Evaluation Equivalence (`deshadow_evalStmt_iff`) -/

theorem deshadowLetBindings_eval {fnEnv : PureExprEnv} {td : TaskId → Bool} {baseId : Nat} :
    ∀ (lets : List (Var × Expr)) (bodyFVs : List Var) {ren : VarRen} {dst : DeshadowSt}
      {e₁ e₂ : Env} {st : RuntimeState},
      DeshadowPre baseId ren dst (exprLetsFreeVars lets bodyFVs) →
      (∀ p ∈ lets, p.1.id < baseId ∧ exprMaxVarId p.2 < baseId) →
      EnvRenRel (exprLetsFreeVars lets bodyFVs) ren e₁ e₂ →
      let (lets', ren', dst') := deshadowLetBindings ren dst lets
      match evalLetExprBindings fnEnv td e₁ st lets', evalLetExprBindings fnEnv td e₂ st lets with
      | .ok (e₁', st₁), .ok (e₂', st₂) =>
        st₁ = st₂ ∧ DeshadowPre baseId ren' dst' bodyFVs ∧ EnvRenRel bodyFVs ren' e₁' e₂'
      | .error _, .error _ => True
      | _, _ => False
  | [], bodyFVs, ren, dst, e₁, e₂, st, hPre, _, hRel => by
    simp only [deshadowLetBindings, evalLetExprBindings]; exact ⟨trivial, hPre, hRel⟩
  | (v, e) :: rest, bodyFVs, ren, dst, e₁, e₂, st, hPre, hLt, hRel => by
    simp only [exprLetsFreeVars] at hPre hRel
    have hV := hLt (v, e) List.mem_cons_self
    have hStep := deshadowPre_alloc hPre.base_le hPre.seen_lt hPre.ren_safe hV.1
      (fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx))
    rcases hAlloc : allocBinder dst v with ⟨v', dst1⟩
    rw [hAlloc] at hStep
    obtain ⟨hvFresh, _, _, hPre1⟩ := hStep
    simp only [deshadowLetBindings, hAlloc, evalLetExprBindings]
    have hE := evalExpr_renameExpr_okEq (fnEnv := fnEnv) (td := td) (st := st)
      hPre.ren_safe hV.2 (envRenRel_append_left hRel)
    cases h1 : evalExpr fnEnv td e₁ st (renameExpr ren e) with
    | error _ =>
      cases h2 : evalExpr fnEnv td e₂ st e with
      | error _ => simp [bind, Except.bind]
      | ok _ => simp [h1, h2, ExceptOkEq] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv td e₂ st e with
      | error _ => simp [h1, h2, ExceptOkEq] at hE
      | ok p2 =>
        simp only [h1, h2, ExceptOkEq] at hE; subst hE
        simp only [bind, Except.bind]
        have hRel1 : EnvRenRel (exprLetsFreeVars rest bodyFVs) (ren.set v v') (e₁.set v' p1.1) (e₂.set v p1.1) :=
          envRenRel_set_fresh
            (fun x hx hxv he => hvFresh (he ▸ hPre.fvs_seen x (List.mem_append_right _ (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩))))
            (envRenRel_append_right hRel)
        exact deshadowLetBindings_eval rest bodyFVs hPre1
          (fun p hp => hLt p (List.mem_cons_of_mem _ hp)) hRel1

theorem deshadow_dimExprs_lt {baseId : Nat} {ds : List DimExpr} {init : Nat}
    (h : ds.foldl (fun acc de => max acc (dimExprMaxVarId de)) init < baseId) :
    ∀ d ∈ ds, dimExprMaxVarId d < baseId := fun _ hd =>
  Nat.lt_of_le_of_lt (foldl_max_mem dimExprMaxVarId ds init hd) h

theorem deshadow_boxExpr_lt {baseId : Nat} {bs : BoxExpr}
    (h : boxExprMaxVarId bs < baseId) : ∀ iv ∈ bs, intervalExprMaxVarId iv < baseId := fun _ hiv =>
  Nat.lt_of_le_of_lt (foldl_max_mem intervalExprMaxVarId bs 0 hiv) h

theorem deshadow_optList_lt {baseId : Nat} {es : List (Option Expr)} {init : Nat}
    (h : es.foldl (fun acc o => max acc (optExprMaxVarId o)) init < baseId) :
    exprMaxVarIdOptList es < baseId := by
  induction es generalizing init with
  | nil => simp [exprMaxVarIdOptList]; exact Nat.lt_of_le_of_lt (Nat.zero_le _) h
  | cons o rest ih =>
    simp only [List.foldl_cons] at h
    have hO : optExprMaxVarId o < baseId :=
      Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge optExprMaxVarId rest _)) h
    have hR := ih h
    cases o with | none => exact hR | some _ => exact Nat.max_lt.mpr ⟨hO, hR⟩

section DeshadowEval
variable {rtEnv : RuntimeOpEnv} {baseId : Nat}

private theorem evalLoopIters_deshadow_iff {envOpt envOrig : Env} {sym' sym : Var}
    {body' body : Stmt} {iters : List Int} {st : RuntimeState} {out : EvalOutcome}
    (hBody : ∀ (i : Int) (s : RuntimeState) (o : EvalOutcome),
      EvalStmt rtEnv (envOpt.set sym' (.int i)) s body' o ↔
      EvalStmt rtEnv (envOrig.set sym (.int i)) s body o) :
    EvalLoopIters rtEnv envOpt st sym' body' iters out ↔
    EvalLoopIters rtEnv envOrig st sym body iters out := by
  induction iters generalizing st with
  | nil =>
    exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
  | cons i rest ih =>
    constructor
    · intro h; cases h with
      | cons_ok hb hr => exact .cons_ok ((hBody i st _).mp hb) (ih.mp hr)
      | cons_fail hb => exact .cons_fail ((hBody i st _).mp hb)
    · intro h; cases h with
      | cons_ok hb hr => exact .cons_ok ((hBody i st _).mpr hb) (ih.mpr hr)
      | cons_fail hb => exact .cons_fail ((hBody i st _).mpr hb)

private theorem deshadow_bindStep_eval {ren : VarRen} {dst : DeshadowSt} {envOpt envOrig : Env}
    {sym : Var} {body : Stmt} {extra : List Var}
    (hPre : DeshadowPre baseId ren dst (extra ++ (stmtFreeVars body).filter (· != sym)))
    (hSymLt : sym.id < baseId)
    (hRel : EnvRenRel (extra ++ (stmtFreeVars body).filter (· != sym)) ren envOpt envOrig)
    (hBody : ∀ {ren' dst1 e₁ e₂ s o}, DeshadowPre baseId ren' dst1 (stmtFreeVars body) →
      EnvRenRel (stmtFreeVars body) ren' e₁ e₂ →
      (EvalStmt rtEnv e₁ s (deshadowAux ren' dst1 body).1 o ↔ EvalStmt rtEnv e₂ s body o)) :
    ∀ val s o,
      EvalStmt rtEnv (envOpt.set (allocBinder dst sym).1 val) s
        (deshadowAux (ren.set sym (allocBinder dst sym).1) (allocBinder dst sym).2 body).1 o ↔
      EvalStmt rtEnv (envOrig.set sym val) s body o := by
  have hBS := deshadow_bindStep
    ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx)⟩
    hSymLt (envRenRel_append_right hRel)
  intro val s o
  exact hBody hBS.1 (hBS.2 val)

private theorem evalStmt_deshadow_copyStmt {copyOp : Option CopyOpId} {src dstV : Var} {srcX : List Expr}
    {dstX : List Var} {pad? : Option Var} {ren : VarRen} {dst : DeshadowSt}
    {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome}
    (hLt : stmtMaxVarId (.copyStmt copyOp src srcX dstV dstX pad?) < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtFreeVars (.copyStmt copyOp src srcX dstV dstX pad?)))
    (hRel : EnvRenRel (stmtFreeVars (.copyStmt copyOp src srcX dstV dstX pad?)) ren envOpt envOrig) :
    EvalStmt rtEnv envOpt st (deshadowAux ren dst (.copyStmt copyOp src srcX dstV dstX pad?)).1 out ↔
    EvalStmt rtEnv envOrig st (.copyStmt copyOp src srcX dstV dstX pad?) out := by
  simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hRel
  have hDstLt : ∀ d ∈ dstX, d.id < baseId := fun d hd =>
    Nat.lt_of_le_of_lt (Nat.le_trans (foldl_max_mem Var.id dstX (max src.id dstV.id) hd) (by cases pad? <;> simp)) hLt.1
  have hSrcEq : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src (by simp)]
  have hDstEq : envOpt.lookupBuf (ren dstV) = envOrig.lookupBuf dstV := by simp [Env.lookupBuf, hRel dstV (by simp)]
  have hPadEq : ∀ p, pad? = some p → envOpt.lookupBuf (ren p) = envOrig.lookupBuf p := fun p hp => by
    simp [Env.lookupBuf, hRel p (by simp [hp])]
  have hCp : ∀ sb db pb?, ExceptOkEq
      (execCopyStmt rtEnv.exprFns (fun _ => true) envOpt st sb (renameExprList (dstX.foldl (fun r v => r.set v v) ren) srcX) db dstX pb?)
      (execCopyStmt rtEnv.exprFns (fun _ => true) envOrig st sb srcX db dstX pb?) := fun _ _ _ =>
    execCopyStmt_rename_okEq hPre.ren_safe hLt.2 hDstLt (envRenRel_append_right hRel)
  simp only [deshadowAux]
  constructor
  · intro h; cases h with | copy_ok hS hD hP hE =>
    refine .copy_ok (hSrcEq ▸ hS) (hDstEq ▸ hD) ?_ (((hCp _ _ _).ok_iff _).mp hE)
    cases pad? with | none => exact hP | some p => rcases hP with ⟨pb, hLk, rfl⟩; exact ⟨pb, hPadEq p rfl ▸ hLk, rfl⟩
  · intro h; cases h with | copy_ok hS hD hP hE =>
    refine .copy_ok (hSrcEq.symm ▸ hS) (hDstEq.symm ▸ hD) ?_ (((hCp _ _ _).ok_iff _).mpr hE)
    cases pad? with | none => exact hP | some p => rcases hP with ⟨pb, hLk, rfl⟩; exact ⟨pb, (hPadEq p rfl).symm ▸ hLk, rfl⟩

private theorem evalStmt_deshadow_letStmt {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool}
    {maxS : Option Nat} {ren : VarRen} {dst : DeshadowSt} {envOpt envOrig : Env} {st : RuntimeState}
    {out : EvalOutcome}
    (hNC : stmtHasNoClosures (.letStmt lets body isCl isCo maxS) = true)
    (hLt : stmtMaxVarId (.letStmt lets body isCl isCo maxS) < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtFreeVars (.letStmt lets body isCl isCo maxS)))
    (hRel : EnvRenRel (stmtFreeVars (.letStmt lets body isCl isCo maxS)) ren envOpt envOrig)
    (hBody : ∀ {ren' dst1 e₁ e₂ s o}, stmtHasNoClosures body = true → stmtMaxVarId body < baseId →
      DeshadowPre baseId ren' dst1 (stmtFreeVars body) → EnvRenRel (stmtFreeVars body) ren' e₁ e₂ →
      (EvalStmt rtEnv e₁ s (deshadowAux ren' dst1 body).1 o ↔ EvalStmt rtEnv e₂ s body o)) :
    EvalStmt rtEnv envOpt st (deshadowAux ren dst (.letStmt lets body isCl isCo maxS)).1 out ↔
    EvalStmt rtEnv envOrig st (.letStmt lets body isCl isCo maxS) out := by
  simp only [stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hNC
  rcases hNC with ⟨rfl, hNCB⟩
  simp only [stmtMaxVarId, Nat.max_lt] at hLt
  simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hPre hRel
  have hLetsLt : ∀ p ∈ lets, p.1.id < baseId ∧ exprMaxVarId p.2 < baseId := fun p hp =>
    Nat.max_lt.mp (Nat.lt_of_le_of_lt (foldl_max_mem (fun q : Var × Expr => max q.1.id (exprMaxVarId q.2)) lets 0 hp) hLt.1)
  have hM := deshadowLetBindings_eval (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) lets (stmtFreeVars body) hPre hLetsLt hRel
  rcases hL : deshadowLetBindings ren dst lets with ⟨lets', ren', dst1⟩
  rw [hL] at hM; dsimp only at hM
  simp only [deshadowAux, Bool.false_eq_true, ↓reduceIte, hL]
  constructor
  · intro h; cases h with | let_stmt hLets hB =>
    rw [hLets] at hM
    cases hL2 : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOrig st lets with
    | error _ => simp [hL2] at hM
    | ok q =>
      simp only [hL2] at hM; rcases hM with ⟨rfl, hPre1, hRel1⟩
      exact .let_stmt hL2 ((hBody hNCB hLt.2 hPre1 hRel1).mp (by simpa [applyLetEnv] using hB))
  · intro h; cases h with | let_stmt hLets hB =>
    rw [hLets] at hM
    cases hL1 : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOpt st lets' with
    | error _ => simp [hL1] at hM
    | ok q =>
      simp only [hL1] at hM; rcases hM with ⟨rfl, hPre1, hRel1⟩
      exact .let_stmt hL1 (by simpa [applyLetEnv] using (hBody hNCB hLt.2 hPre1 hRel1).mpr hB)

private theorem evalStmt_deshadow_makeBuffer {sym : Var} {base? es? : Option Expr} {dims : List DimExpr}
    {body : Stmt} {ren : VarRen} {dst : DeshadowSt} {envOpt envOrig : Env} {st : RuntimeState}
    {out : EvalOutcome}
    (hLt : stmtMaxVarId (.makeBuffer sym base? es? dims body) < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtFreeVars (.makeBuffer sym base? es? dims body)))
    (hRel : EnvRenRel (stmtFreeVars (.makeBuffer sym base? es? dims body)) ren envOpt envOrig)
    (hBody : ∀ {ren' dst1 e₁ e₂ s o}, DeshadowPre baseId ren' dst1 (stmtFreeVars body) →
      EnvRenRel (stmtFreeVars body) ren' e₁ e₂ →
      (EvalStmt rtEnv e₁ s (deshadowAux ren' dst1 body).1 o ↔ EvalStmt rtEnv e₂ s body o)) :
    EvalStmt rtEnv envOpt st (deshadowAux ren dst (.makeBuffer sym base? es? dims body)).1 out ↔
    EvalStmt rtEnv envOrig st (.makeBuffer sym base? es? dims body) out := by
  simp only [stmtMaxVarId, Nat.max_lt] at hLt
  have hM1 : max sym.id (max (optExprMaxVarId base?) (optExprMaxVarId es?)) < baseId :=
    Nat.lt_of_le_of_lt (foldl_max_ge dimExprMaxVarId dims _) hLt.1
  simp only [Nat.max_lt] at hM1; simp only [stmtFreeVars] at hPre hRel
  have hEs := fun s0 d p => (evalOptIntExpr_renameOptExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (d := d) hPre.ren_safe hM1.2.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff p
  have hDm := fun s0 dS dF p => (evalDimExprs_renameDimExprs_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (dS := dS) (dF := dF) hPre.ren_safe (deshadow_dimExprs_lt hLt.1) (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff p
  have hBd := deshadow_bindStep_eval hPre hM1.1 hRel hBody
  dsimp only [deshadowAux]
  cases base? with
  | none =>
    exact ⟨fun h => by cases h with | makeBuffer_ok a b c d e f => exact .makeBuffer_ok ((hEs _ _ _).mp a) b ((hDm _ _ _ _).mp c) d e ((hBd _ _ _).mp f) | makeBuffer_fail a b c d e => exact .makeBuffer_fail ((hEs _ _ _).mp a) b ((hDm _ _ _ _).mp c) d e,
           fun h => by cases h with | makeBuffer_ok a b c d e f => exact .makeBuffer_ok ((hEs _ _ _).mpr a) b ((hDm _ _ _ _).mpr c) d e ((hBd _ _ _).mpr f) | makeBuffer_fail a b c d e => exact .makeBuffer_fail ((hEs _ _ _).mpr a) b ((hDm _ _ _ _).mpr c) d e⟩
  | some be =>
    have hBe := fun s0 p => (evalExpr_renameExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) hPre.ren_safe hM1.2.1 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff p
    exact ⟨fun h => by cases h with | makeBuffer_ok a b c d e f => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_ok ((hEs _ _ _).mp a) ⟨bv, (hBe _ _).mp hbv, rfl⟩ ((hDm _ _ _ _).mp c) d e ((hBd _ _ _).mp f) | makeBuffer_fail a b c d e => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_fail ((hEs _ _ _).mp a) ⟨bv, (hBe _ _).mp hbv, rfl⟩ ((hDm _ _ _ _).mp c) d e,
           fun h => by cases h with | makeBuffer_ok a b c d e f => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_ok ((hEs _ _ _).mpr a) ⟨bv, (hBe _ _).mpr hbv, rfl⟩ ((hDm _ _ _ _).mpr c) d e ((hBd _ _ _).mpr f) | makeBuffer_fail a b c d e => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_fail ((hEs _ _ _).mpr a) ⟨bv, (hBe _ _).mpr hbv, rfl⟩ ((hDm _ _ _ _).mpr c) d e⟩

private theorem evalStmt_deshadow_async {sym? : Option Var} {task body : Stmt} {ren : VarRen}
    {dst : DeshadowSt} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome}
    (hNC : stmtHasNoClosures (.async sym? task body) = true)
    (hLt : stmtMaxVarId (.async sym? task body) < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtFreeVars (.async sym? task body)))
    (hRel : EnvRenRel (stmtFreeVars (.async sym? task body)) ren envOpt envOrig)
    (hTask : ∀ {o}, DeshadowPre baseId ren dst (stmtFreeVars task) → EnvRenRel (stmtFreeVars task) ren envOpt envOrig →
      (EvalStmt rtEnv envOpt st (deshadowAux ren dst task).1 o ↔ EvalStmt rtEnv envOrig st task o))
    (hBody : ∀ {ren' dst1 e₁ e₂ s o}, DeshadowPre baseId ren' dst1 (stmtFreeVars body) →
      EnvRenRel (stmtFreeVars body) ren' e₁ e₂ →
      (EvalStmt rtEnv e₁ s (deshadowAux ren' dst1 body).1 o ↔ EvalStmt rtEnv e₂ s body o)) :
    EvalStmt rtEnv envOpt st (deshadowAux ren dst (.async sym? task body)).1 out ↔
    EvalStmt rtEnv envOrig st (.async sym? task body) out := by
  simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC
  simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
  have hPreT := deshadowPre_left hPre
  have hPT := (deshadowAux_props_all baseId).1 task hNC.1 hLt.2.1 hPreT |>.1
  have hTk : ∀ o, EvalStmt rtEnv envOpt st (deshadowAux ren dst task).1 o ↔ EvalStmt rtEnv envOrig st task o :=
    fun _ => hTask hPreT (envRenRel_append_left hRel)
  rcases hT : deshadowAux ren dst task with ⟨task', dst1⟩; rw [hT] at hPT hTk
  cases sym? with
  | none =>
    have hBd : ∀ s o, EvalStmt rtEnv envOpt s (deshadowAux ren dst1 body).1 o ↔ EvalStmt rtEnv envOrig s body o :=
      fun _ _ => hBody (deshadowPre_next hPre hPT) (envRenRel_append_right hRel)
    simp only [deshadowAux, hT]
    exact ⟨fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mp a) ((hBd _ _).mp b),
           fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mpr a) ((hBd _ _).mpr b)⟩
  | some v =>
    have hBd := deshadow_bindStep_eval (extra := []) (deshadowPre_next hPre hPT) hLt.1 (envRenRel_append_right hRel) hBody
    dsimp only [deshadowAux]; rw [hT]
    exact ⟨fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mp a) ((hBd _ _ _).mp b),
           fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mpr a) ((hBd _ _ _).mpr b)⟩

private theorem deshadowListAux_eval_step {n : Nat}
    (ih : ∀ (s : Stmt), sizeOf s < n → ∀ {ren dst envOpt envOrig st out},
      stmtHasNoClosures s = true → stmtMaxVarId s < baseId →
      DeshadowPre baseId ren dst (stmtFreeVars s) → EnvRenRel (stmtFreeVars s) ren envOpt envOrig →
      (EvalStmt rtEnv envOpt st (deshadowAux ren dst s).1 out ↔ EvalStmt rtEnv envOrig st s out))
    {ss : List Stmt} {ren : VarRen} {dst : DeshadowSt} {envOpt envOrig : Env}
    {st : RuntimeState} {out : EvalOutcome} (hle : sizeOf ss ≤ n)
    (hNC : stmtListHasNoClosures ss = true) (hLt : stmtListMaxVarId ss < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtListFreeVars ss))
    (hRel : EnvRenRel (stmtListFreeVars ss) ren envOpt envOrig) :
    EvalStmts rtEnv envOpt st (deshadowListAux ren dst ss).1 out ↔ EvalStmts rtEnv envOrig st ss out := by
  induction ss generalizing dst st with
  | nil => exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
  | cons s rest ihL =>
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
    simp only [stmtListMaxVarId, Nat.max_lt] at hLt; simp only [stmtListFreeVars] at hPre hRel
    have hPre1 := deshadowPre_left hPre
    have hP1 := (deshadowAux_props_all baseId).1 s hNC.1 hLt.1 hPre1 |>.1
    have hS : ∀ o, EvalStmt rtEnv envOpt st (deshadowAux ren dst s).1 o ↔ EvalStmt rtEnv envOrig st s o :=
      fun _ => ih s (by simp at hle; omega) hNC.1 hLt.1 hPre1 (envRenRel_append_left hRel)
    rcases hSq : deshadowAux ren dst s with ⟨s', dst1⟩; rw [hSq] at hP1 hS
    have hR : ∀ s0, EvalStmts rtEnv envOpt s0 (deshadowListAux ren dst1 rest).1 out ↔ EvalStmts rtEnv envOrig s0 rest out :=
      fun _ => ihL (by simp at hle; omega) hNC.2 hLt.2 (deshadowPre_next hPre hP1) (envRenRel_append_right hRel)
    simp only [deshadowListAux, hSq]
    exact ⟨fun h => by cases h with | cons_ok a b => exact .cons_ok ((hS _).mp a) ((hR _).mp b) | cons_fail a => exact .cons_fail ((hS _).mp a),
           fun h => by cases h with | cons_ok a b => exact .cons_ok ((hS _).mpr a) ((hR _).mpr b) | cons_fail a => exact .cons_fail ((hS _).mpr a)⟩

private theorem deshadowAux_eval_iff_all :
    ∀ (n : Nat) (s : Stmt), sizeOf s < n →
      ∀ {ren : VarRen} {dst : DeshadowSt} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
        stmtHasNoClosures s = true → stmtMaxVarId s < baseId →
        DeshadowPre baseId ren dst (stmtFreeVars s) →
        EnvRenRel (stmtFreeVars s) ren envOpt envOrig →
        (EvalStmt rtEnv envOpt st (deshadowAux ren dst s).1 out ↔ EvalStmt rtEnv envOrig st s out)
  | 0, _, h, _, _, _, _, _, _, _, _, _, _ => by omega
  | n + 1, s, hle, ren, dst, envOpt, envOrig, st, out, hNC, hLt, hPre, hRel => by
    have ih := deshadowAux_eval_iff_all n
    cases s with
    | nop => exact ⟨fun h => by cases h; exact .nop .., fun h => by cases h; exact .nop ..⟩
    | callStmt opId ins outs scalars attrs =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hRel
      have hIn := (lookupBuffers_map_ren_okEq (envRenRel_append_left (envRenRel_append_left hRel))).ok_iff
      have hOut := (lookupBuffers_map_ren_okEq (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff
      have hSc := (evalIntExprList_renameExprList_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe hLt.2 (envRenRel_append_right hRel)).ok_iff
      simp only [deshadowAux]
      exact ⟨fun h => by cases h with | call_ok a b c d e => exact .call_ok ((hIn _).mp a) ((hOut _).mp b) ((hSc _).mp c) d e | call_fail a b c d e f => exact .call_fail ((hIn _).mp a) ((hOut _).mp b) ((hSc _).mp c) d e f,
             fun h => by cases h with | call_ok a b c d e => exact .call_ok ((hIn _).mpr a) ((hOut _).mpr b) ((hSc _).mpr c) d e | call_fail a b c d e f => exact .call_fail ((hIn _).mpr a) ((hOut _).mpr b) ((hSc _).mpr c) d e f⟩
    | copyStmt copyOp src srcX dstV dstX pad? =>
      exact evalStmt_deshadow_copyStmt hLt hPre hRel
    | letStmt lets body isCl isCo maxS =>
      exact evalStmt_deshadow_letStmt hNC hLt hPre hRel (fun hN hL hP hR => ih body (by simp at hle; omega) hN hL hP hR)
    | block ss =>
      have hSS := deshadowListAux_eval_step ih (st := st) (out := out) (by simp at hle; omega) hNC hLt hPre hRel
      simp only [deshadowAux]
      exact ⟨fun h => by cases h with | block hS => exact .block (hSS.mp hS),
             fun h => by cases h with | block hS => exact .block (hSS.mpr hS)⟩
    | loop sym mw bounds step? body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
      have hMw := (evalIntExpr_renameExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe hLt.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff
      have hBnd := fun s0 p => (evalIntervalExpr_renameIntervalExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) hPre.ren_safe hLt.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff p
      have hStp := fun s0 d p => (evalOptIntExpr_renameOptExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (d := d) hPre.ren_safe hLt.1.2 (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff p
      have hBd := deshadow_bindStep_eval hPre hLt.1.1.1.1 hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | loop a b c d e => exact .loop ((hMw _).mp a) ((hBnd _ _).mp b) ((hStp _ _ _).mp c) d ((evalLoopIters_deshadow_iff (fun i => hBd (.int i))).mp e),
             fun h => by cases h with | loop a b c d e => exact .loop ((hMw _).mpr a) ((hBnd _ _).mpr b) ((hStp _ _ _).mpr c) d ((evalLoopIters_deshadow_iff (fun i => hBd (.int i))).mpr e)⟩
    | allocate sym storage es dims body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      have hSymLt : sym.id < baseId := Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge dimExprMaxVarId dims _)) hLt.1
      have hEsLt : exprMaxVarId es < baseId := Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge dimExprMaxVarId dims _)) hLt.1
      simp only [stmtFreeVars] at hPre hRel
      have hEs := (evalIntExpr_renameExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe hEsLt (envRenRel_append_left (envRenRel_append_left hRel))).ok_iff
      have hDm := fun s0 dS dF p => (evalDimExprs_renameDimExprs_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (dS := dS) (dF := dF) hPre.ren_safe (deshadow_dimExprs_lt hLt.1) (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff p
      have hBd := deshadow_bindStep_eval hPre hSymLt hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | allocate_ok a b c d e f => exact .allocate_ok ((hEs _).mp a) ((hDm _ _ _ _).mp b) c d e ((hBd _ _ _).mp f) | allocate_fail a b c => exact .allocate_fail ((hEs _).mp a) ((hDm _ _ _ _).mp b) c,
             fun h => by cases h with | allocate_ok a b c d e f => exact .allocate_ok ((hEs _).mpr a) ((hDm _ _ _ _).mpr b) c d e ((hBd _ _ _).mpr f) | allocate_fail a b c => exact .allocate_fail ((hEs _).mpr a) ((hDm _ _ _ _).mpr b) c⟩
    | makeBuffer sym base? es? dims body =>
      exact evalStmt_deshadow_makeBuffer hLt hPre hRel (fun hP hR => ih body (by simp at hle; omega) hNC (Nat.max_lt.mp hLt).2 hP hR)
    | cloneBuffer sym src body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src List.mem_cons_self]
      have hBd := deshadow_bindStep_eval (extra := [src]) hPre hLt.1.1 hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | cloneBuffer a b => exact .cloneBuffer (hSrc ▸ a) ((hBd _ _ _).mp b),
             fun h => by cases h with | cloneBuffer a b => exact .cloneBuffer (hSrc.symm ▸ a) ((hBd _ _ _).mpr b)⟩
    | cropBuffer sym src bounds body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src List.mem_cons_self]
      have hBI := (evalOptIntervalList_renameBoxExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe (deshadow_boxExpr_lt hLt.2.1) (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff
      have hBd := deshadow_bindStep_eval (extra := src :: intervalListFreeVars bounds) hPre hLt.1.1 hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | cropBuffer a b c => exact .cropBuffer (hSrc ▸ a) ((hBI _).mp b) ((hBd _ _ _).mp c),
             fun h => by cases h with | cropBuffer a b c => exact .cropBuffer (hSrc.symm ▸ a) ((hBI _).mpr b) ((hBd _ _ _).mpr c)⟩
    | cropDim sym src dim bounds body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src List.mem_cons_self]
      have hBI := fun d p => (evalIntervalExprWithDefault_renameIntervalExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (defIv := d) hPre.ren_safe hLt.2.1 (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff p
      have hBd := deshadow_bindStep_eval (extra := src :: intervalFreeVars bounds) hPre hLt.1.1 hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | cropDim a b c => exact .cropDim (hSrc ▸ a) ((hBI _ _).mp b) ((hBd _ _ _).mp c),
             fun h => by cases h with | cropDim a b c => exact .cropDim (hSrc.symm ▸ a) ((hBI _ _).mpr b) ((hBd _ _ _).mpr c)⟩
    | sliceBuffer sym src atCoords body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt
      have hSymLt : sym.id < baseId := Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge optExprMaxVarId atCoords _)) hLt.1
      simp only [stmtFreeVars] at hPre hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src List.mem_cons_self]
      have hAtI := (evalOptIntExprList_renameExprOptList_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe (deshadow_optList_lt hLt.1) (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff
      have hBd := deshadow_bindStep_eval (extra := src :: exprOptListFreeVars atCoords) hPre hSymLt hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | sliceBuffer a b c => exact .sliceBuffer (hSrc ▸ a) ((hAtI _).mp b) ((hBd _ _ _).mp c),
             fun h => by cases h with | sliceBuffer a b c => exact .sliceBuffer (hSrc.symm ▸ a) ((hAtI _).mpr b) ((hBd _ _ _).mpr c)⟩
    | sliceDim sym src dim atCoord body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src List.mem_cons_self]
      have hAtI := (evalIntExpr_renameExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe hLt.2.1 (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff
      have hBd := deshadow_bindStep_eval (extra := src :: exprFreeVars atCoord) hPre hLt.1.1 hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | sliceDim a b c => exact .sliceDim (hSrc ▸ a) ((hAtI _).mp b) ((hBd _ _ _).mp c),
             fun h => by cases h with | sliceDim a b c => exact .sliceDim (hSrc.symm ▸ a) ((hAtI _).mpr b) ((hBd _ _ _).mpr c)⟩
    | transpose sym src dims body =>
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp [Env.lookupBuf, hRel src List.mem_cons_self]
      have hBd := deshadow_bindStep_eval (extra := [src]) hPre hLt.1.1 hRel (fun hP hR => ih body (by simp at hle; omega) hNC hLt.2 hP hR)
      dsimp only [deshadowAux]
      exact ⟨fun h => by cases h with | transpose a b => exact .transpose (hSrc ▸ a) ((hBd _ _ _).mp b),
             fun h => by cases h with | transpose a b => exact .transpose (hSrc.symm ▸ a) ((hBd _ _ _).mpr b)⟩
    | async sym? task body =>
      have hN := Bool.and_eq_true _ _ |>.mp hNC; have hL := Nat.max_lt.mp hLt
      exact evalStmt_deshadow_async hNC hLt hPre hRel
        (fun hP hR => ih task (by simp at hle; omega) hN.1 (Nat.max_lt.mp hL.2).1 hP hR)
        (fun hP hR => ih body (by simp at hle; omega) hN.2 (Nat.max_lt.mp hL.2).2 hP hR)
    | check cond =>
      have hEvI := (evalExpr_renameExpr_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hPre.ren_safe hLt hRel).ok_iff
      simp only [deshadowAux]
      exact ⟨fun h => by cases h with | check_pass a b => exact .check_pass ((hEvI _).mp a) b | check_fail a b => exact .check_fail ((hEvI _).mp a) b,
             fun h => by cases h with | check_pass a b => exact .check_pass ((hEvI _).mpr a) b | check_fail a b => exact .check_fail ((hEvI _).mpr a) b⟩

end DeshadowEval

/-- Bidirectional sequential evaluation equivalence for `deshadow`. -/
theorem deshadow_evalStmt_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState}
    {s : Stmt} {extSyms : List Var} {out : EvalOutcome}
    (hNC : stmtHasNoClosures s = true) :
    EvalStmt rtEnv env st (deshadow s extSyms) out ↔ EvalStmt rtEnv env st s out := by
  unfold deshadow
  set initSeen := extSyms ++ stmtFreeVars s
  set baseId := max (initSeen.foldl (fun acc v => max acc v.id) 0) (stmtMaxVarId s) + 1
  have hPre : DeshadowPre baseId id { seen := initSeen, nextId := baseId } (stmtFreeVars s) :=
    ⟨Nat.le_refl _, fun v hv => Nat.lt_succ_of_le (Nat.le_trans (foldl_max_mem Var.id initSeen 0 hv) (Nat.le_max_left _ _)),
      renSafe_id baseId, fun v hv => List.mem_append_right _ hv⟩
  exact deshadowAux_eval_iff_all (sizeOf s + 1) s (Nat.lt_succ_self _) hNC (Nat.lt_succ_of_le (Nat.le_max_right _ _)) hPre (fun _ _ => rfl)

end Slinky.Builder
