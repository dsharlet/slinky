/-
Statement-execution specification (`ExecStmtSpec`, `KontFrameOuterOk`, `TaskOuterInv`,
`WorkerOuterTaskInv`) and per-phase transition lemmas for the concurrent adjacent-inversion
disjointness oracle.
-/

module

public import Slinky.Builder.Concurrency.OracleBufEnv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Loop Context, Mode-2 Stage Tags, `DeadStmt`, `stmtNoHeap`, & `CopyEdgeMeta` -/

/-- Fixed loop-level context for tracking all workers of a parallel or pipelined loop `rRoot`. -/
structure OracleLoopCtx where
  ctx : SimCtx
  N₀ : Nat
  φ : AllocId → Option AllocId
  live : LiveMap
  stRaw : RuntimeState
  rRoot : LoopRef
  fuelRoot : Nat
  saRoot : ScopeAnalysis
  sfiRoot : ScopeFoldInfo
  hSaRoot : ctx.ap.findScope? rRoot = some saRoot
  hSfiRoot : ctx.fp.findScopeFold? rRoot = some sfiRoot
  pipe? : Option PipeSemSpec
  hPipeStage : ∀ ps, pipe? = some ps →
    ∀ s < ps.S, ∃ (items : List ScopeItem) (nxtS : Nat),
      (if s + 1 < ps.S then
         ∃ it, (ctx.ap.resolved.scopeItems rRoot)[s]? = some it ∧ items = [it]
       else
         items = (ctx.ap.resolved.scopeItems rRoot).drop (ps.S - 1)) ∧
      ps.stageStmts s = (implementCopiesListAux ((items.map (scopeItemFn ctx.al fuelRoot)).flatMap flatStmtItem) nxtS).1 ∧
      stmtListMaxVarId ((items.map (scopeItemFn ctx.al fuelRoot)).flatMap flatStmtItem) < nxtS
  hPipeSems : ∀ ps, pipe? = some ps → ps.semId.id + 1 = N₀
  hPipeSemSym : ∀ ps, pipe? = some ps → ∃ sci, ctx.fp.findScopeConc? rRoot = some sci ∧ sci.semSym? = some ps.semSym
  hRoot1 : 1 ≤ rRoot
  hRootLt : rRoot < ctx.spec.loops.size
  hRootFuel : ctx.spec.loops.size - rRoot < fuelRoot + 1

/-- Mode-2 stage tag `(s, topIdx)` recording which pipeline stage `s < ps.S` and top-level
    `scopeItems rRoot` entry `topIdx` an executing statement belongs to. -/
structure StageTag (oc : OracleLoopCtx) where
  ps : PipeSemSpec
  hPipe : oc.pipe? = some ps
  s : Nat
  hs : s < ps.S
  topIdx : Nat
  it : ScopeItem
  hAt : (oc.ctx.ap.resolved.scopeItems oc.rRoot)[topIdx]? = some it
  hRange : if s + 1 < ps.S then topIdx = s else ps.S - 1 ≤ topIdx

/-- Connects a Mode-2 `StageTag`'s top-level `ScopeItem` to the current scope `rCur` and
    (when executing a direct func at `rRoot`) its `FuncId`. -/
def StageTagMatches (oc : OracleLoopCtx) (rCur : LoopRef) (it : ScopeItem) : Prop :=
  match it with
  | .directFunc _ => rCur = oc.rRoot
  | .childLoop c => oc.ctx.spec.loops.Ancestor c rCur

/-- Stricter match at an actual `.callStmt` / `.copyStmt` execution site for func `fid`. -/
def StageTagMatchesFunc (oc : OracleLoopCtx) (rCur : LoopRef) (it : ScopeItem) (fid : FuncId) : Prop :=
  match it with
  | .directFunc fid0 => rCur = oc.rRoot ∧ fid = fid0
  | .childLoop c => oc.ctx.spec.loops.Ancestor c rCur

/-- Mode-2 stage tag requirement for a scope `rCur`: whenever `oc.pipe?` is `some _`, `tag?` MUST
    be `some tag`, and any present tag matches `rCur`. -/
def StageTagOk (oc : OracleLoopCtx) (rCur : LoopRef) (tag? : Option (StageTag oc)) : Prop :=
  (oc.pipe?.isSome = true → tag?.isSome = true) ∧
  (∀ tag, tag? = some tag → StageTagMatches oc rCur tag.it)

/-- Stricter Mode-2 stage tag requirement at an actual `.callStmt` / `.copyStmt` execution site for `fid`. -/
def StageTagFuncOk (oc : OracleLoopCtx) (rCur : LoopRef) (tag? : Option (StageTag oc)) (fid : FuncId) : Prop :=
  (oc.pipe?.isSome = true → tag?.isSome = true) ∧
  (∀ tag, tag? = some tag → StageTagMatchesFunc oc rCur tag.it fid)

/-- Syntactic predicate: `s` is not any top-level Mode-2 `ps.sigStmt stg`. -/
def notPipeSig (oc : OracleLoopCtx) (s : Stmt) : Prop :=
  ∀ ps stg, oc.pipe? = some ps → stg < ps.S → s ≠ ps.sigStmt stg

theorem notPipeSig_sameOuter {oc : OracleLoopCtx} {loc : LocalAllocMap} {raw opt : Stmt}
    (hSO : SameOuterStmt loc raw opt) (h : notPipeSig oc raw) : notPipeSig oc opt := by
  intro ps stg hP hs hEq
  cases hSO with
  | check => exact h ps stg hP hs hEq
  | _ => unfold PipeSemSpec.sigStmt at hEq; cases hEq

theorem notPipeSig_implementCopies {oc : OracleLoopCtx} {s : Stmt} {nxt : Nat}
    (h : notPipeSig oc s) : notPipeSig oc (implementCopiesAux s nxt).1 := by
  intro ps stg hP hs hEq
  cases s with
  | check _ => exact h ps stg hP hs hEq
  | copyStmt copyOp src srcX dst dstX pad? =>
    unfold implementCopiesAux lowerCopyStmt at hEq
    split at hEq
    · unfold PipeSemSpec.sigStmt at hEq; cases hEq
    · cases dstX with
      | nil => unfold PipeSemSpec.sigStmt at hEq; cases hEq
      | cons d0 restX =>
        dsimp only at hEq; split at hEq
        · unfold PipeSemSpec.sigStmt at hEq; cases hEq
        · cases pad? <;> (dsimp only at hEq; unfold PipeSemSpec.sigStmt at hEq; cases hEq)
  | _ => simp only [implementCopiesAux] at hEq; unfold PipeSemSpec.sigStmt at hEq; cases hEq

/-- Statement that cannot take any `NoFailStep` in environment `env` (e.g. a dynamic `0 < step`
    check whose step evaluates non-positively). -/
def DeadStmt (opEnv : OpEnv) (s : Stmt) (env : Env) : Prop :=
  ∀ (tid : TaskId) (isPar : Bool) (cs cs' : ConcState) (k : List KontFrame),
    cs.tasks[tid.id]? = some (.running s env k) → ¬ NoFailStep opEnv tid isPar cs cs'

mutual
/-- Syntactic predicate: `s` contains no `.callStmt`, `.copyStmt`, or `.async` (hence performs
    zero heap reads or writes, though it may allocate/init local semaphores or run `.check`s). -/
def stmtNoHeap : Stmt → Bool
  | .nop | .check _ => true
  | .callStmt _ _ _ _ _ | .copyStmt _ _ _ _ _ _ | .async _ _ _ => false
  | .block xs => stmtListNoHeap xs
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body
  | .transpose _ _ _ body => stmtNoHeap body

def stmtListNoHeap : List Stmt → Bool
  | [] => true
  | s :: rest => stmtNoHeap s && stmtListNoHeap rest
end

theorem stmtListNoHeap_iff_all : ∀ {xs : List Stmt}, stmtListNoHeap xs = xs.all stmtNoHeap
  | [] => rfl
  | _ :: _ => by simp only [stmtListNoHeap, List.all_cons, stmtListNoHeap_iff_all]

theorem stmtNoHeap_mkBlock {xs : List Stmt} (h : xs.all stmtNoHeap = true) :
    stmtNoHeap (Stmt.mkBlock xs) = true := by
  rw [mkBlock_eq_match_flat]
  have hFlat : (xs.flatMap flatStmtItem).all stmtNoHeap = true := by
    rw [List.all_eq_true]; intro u hu
    obtain ⟨x, hx, hux⟩ := List.mem_flatMap.mp hu
    have hX := List.all_eq_true.mp h x hx
    cases x with
    | nop => simp [flatStmtItem] at hux
    | block ys =>
      simp only [flatStmtItem] at hux
      simp only [stmtNoHeap, stmtListNoHeap_iff_all] at hX
      exact List.all_eq_true.mp hX u hux
    | _ => simp only [flatStmtItem, List.mem_singleton] at hux; exact hux ▸ hX
  cases hL : xs.flatMap flatStmtItem with
  | nil => rfl
  | cons a rest =>
    cases rest with
    | nil => exact List.all_eq_true.mp (hL ▸ hFlat) a List.mem_cons_self
    | cons b rs =>
      simp only [stmtNoHeap, stmtListNoHeap_iff_all]
      exact hL ▸ hFlat

theorem stmtNoHeap_sameOuter {loc : LocalAllocMap} {raw opt : Stmt}
    (hSO : SameOuterStmt loc raw opt) (hNH : stmtNoHeap raw = true) :
    stmtNoHeap opt = true := by
  suffices ∀ n,
      (∀ {loc raw opt}, sizeOf raw ≤ n → SameOuterStmt loc raw opt → stmtNoHeap raw = true → stmtNoHeap opt = true) ∧
      (∀ {loc xs ys}, sizeOf xs ≤ n → SameOuterStmtList loc xs ys → xs.all stmtNoHeap = true → ys.all stmtNoHeap = true) from
    (this (sizeOf raw)).1 le_rfl hSO hNH
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro loc raw opt hle hSO hNH
      cases hSO with
      | nop | check => rfl
      | callStmt | copyStmt | async _ _ => simp [stmtNoHeap] at hNH
      | block hL =>
        simp only [stmtNoHeap, stmtListNoHeap_iff_all] at hNH ⊢
        exact (ih _ (by simp at hle; omega)).2 le_rfl hL hNH
      | letStmt hB | loop hB | allocate hB | allocate_clone _ _ _ _ _ hB | allocate_crop _ _ _ _ _ hB
      | makeBuffer hB | cloneBuffer hB | cropBuffer hB | cropDim hB | sliceBuffer hB | sliceDim hB
      | transpose hB =>
        simp only [stmtNoHeap] at hNH ⊢
        exact (ih _ (by simp only [Stmt.letStmt.sizeOf_spec, Stmt.loop.sizeOf_spec, Stmt.allocate.sizeOf_spec,
          Stmt.makeBuffer.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec, Stmt.cropBuffer.sizeOf_spec,
          Stmt.cropDim.sizeOf_spec, Stmt.sliceBuffer.sizeOf_spec, Stmt.sliceDim.sizeOf_spec,
          Stmt.transpose.sizeOf_spec] at hle; omega)).1 le_rfl hB hNH
    · intro loc xs ys hle hL hNH
      cases hL with
      | nil => rfl
      | cons hx hr =>
        simp only [List.all_cons, Bool.and_eq_true] at hNH ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 le_rfl hx hNH.1,
          (ih _ (by simp at hle; omega)).2 le_rfl hr hNH.2⟩

theorem stmtNoHeap_implementCopies :
    (∀ s nxt, stmtNoHeap s = true → stmtNoHeap (implementCopiesAux s nxt).1 = true) ∧
    (∀ xs nxt, xs.all stmtNoHeap = true → (implementCopiesListAux xs nxt).1.all stmtNoHeap = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ nxt, stmtNoHeap s = true → stmtNoHeap (implementCopiesAux s nxt).1 = true) ∧
      (∀ xs, sizeOf xs ≤ n → ∀ nxt, xs.all stmtNoHeap = true → (implementCopiesListAux xs nxt).1.all stmtNoHeap = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun xs => (this (sizeOf xs)).2 xs le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle nxt hNH
      cases s with
      | nop | check _ => rfl
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | async _ _ _ => simp [stmtNoHeap] at hNH
      | block xs =>
        simp only [stmtNoHeap, stmtListNoHeap_iff_all, implementCopiesAux] at hNH ⊢
        exact (ih _ (by simp at hle; omega)).2 xs le_rfl nxt hNH
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body
      | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        simp only [stmtNoHeap, implementCopiesAux] at hNH ⊢
        exact (ih _ (by simp at hle; omega)).1 body le_rfl nxt hNH
    · intro xs hle nxt hNH
      cases xs with
      | nil => rfl
      | cons x rest =>
        simp only [List.all_cons, Bool.and_eq_true] at hNH
        simp only [implementCopiesListAux, List.all_cons, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 x le_rfl nxt hNH.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl (implementCopiesAux x nxt).2 hNH.2⟩

/-- Every mutable `loopCropNodes` buffer at `oc.rRoot` that has already been cropped by `emitLoopCrops`
    evaluates `curBoundsAt oc.rRoot n.sym` cleanly in `envRawRoot`. -/
def RootCropsEvalOk (oc : OracleLoopCtx) (envRawRoot : Env) (rCur : LoopRef)
    (remEmitCrops : List BufferNode) : Prop :=
  ∀ n ∈ loopCropNodes oc.ctx.ap oc.rRoot, (rCur = oc.rRoot → n ∉ remEmitCrops) →
    IsMutableRoot oc.ctx n.sym →
    ∃ curBox eCur, oc.ctx.fp.curBoundsAt oc.rRoot n.sym = some curBox ∧
      evalPureBox oc.ctx.opEnv.exprFns envRawRoot curBox = .ok eCur

/-- Every declared mutable buffer `u` stored inside `oc.rRoot` (`Ancestor oc.rRoot (storeAt u)`)
    evaluates `rawBoundsAt (storeAt u) u` cleanly in `envRaw`. -/
def OwnedRawEvalOk (oc : OracleLoopCtx) (rCur : LoopRef) (remOwned : List BufferNode)
    (envRaw : Env) : Prop :=
  ∀ u, isDeclaredBuf oc.ctx rCur remOwned u →
    oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt u) →
    IsMutableRoot oc.ctx u →
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt u) u = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns envRaw rawB = .ok eRaw

theorem rootCropsEvalOk_of_enter (oc : OracleLoopCtx) (envRawRoot : Env) :
    RootCropsEvalOk oc envRawRoot oc.rRoot (loopCropNodes oc.ctx.ap oc.rRoot) :=
  fun _ hn hNot _ => absurd hn (hNot rfl)

theorem rootCropsEvalOk_step_emitCrop {oc : OracleLoopCtx} {envRawRoot envRaw : Env}
    {rCur : LoopRef} {n : BufferNode} {rest : List BufferNode}
    (h : RootCropsEvalOk oc envRawRoot rCur (n :: rest))
    (hAgRoot : ∀ w, OkVarAtFoldScope oc.ctx.fp oc.rRoot w → envRaw w = envRawRoot w)
    (hStep : oc.ctx.al.isExtReadOnlyRoot n.sym = true ∨
      ∃ curBox eCur, oc.ctx.fp.curBoundsAt rCur n.sym = some curBox ∧
        evalPureBox oc.ctx.opEnv.exprFns envRaw curBox = .ok eCur) :
    RootCropsEvalOk oc envRawRoot rCur rest := fun n' hn' hNot hMut => by
  by_cases hEqR : rCur = oc.rRoot
  · subst hEqR
    by_cases hEqN : n' = n
    · subst hEqN
      rcases hStep with hRo | ⟨curBox, eCur, hCB, hEvC⟩
      · unfold AliasedPipeline.isExtReadOnlyRoot at hRo
        cases hfn : oc.ctx.ap.findNode? (oc.ctx.al.forest.findRoot n'.sym) with
        | none => rw [hfn] at hRo; cases hRo
        | some rn =>
          rw [hfn, Bool.or_eq_true] at hRo
          have hB := findNode?_basic oc.ctx.hf hfn
          have hfb : oc.ctx.spec.findBuffer? (oc.ctx.al.forest.findRoot n'.sym) = some rn.expr :=
            (findBuffer?_eq_some_iff oc.ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩
          rcases hRo with hIn | hConst
          · exact False.elim (hMut.1 (decide_eq_true_eq.mp (hB.isInput_eq.symm.trans hIn)))
          · have hNone := hMut.2 rn.expr hfb
            rw [hB.isConstant_eq] at hConst; cases hc : rn.expr.constant <;> simp [hc] at hConst hNone
      · obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf oc.ctx.ha (List.mem_filter.mp hn').1
        obtain ⟨_, curB', _, hCB', _, _, _, hSafeC, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt n'.expr hbM
        rw [hbS, hCB, Option.some.injEq] at hCB'; subst curB'
        exact ⟨curBox, eCur, hCB, (evalPureBox_agreeOn_foldScope hSafeC (fun w hw => (hAgRoot w hw).symm)).trans hEvC⟩
    · exact h n' hn' (fun _ hMem => (List.mem_cons.mp hMem).elim hEqN (hNot rfl)) hMut
  · exact h n' hn' (fun hR => absurd hR hEqR) hMut

theorem rootCropsEvalOk_enter_child {oc : OracleLoopCtx} {envRawRoot : Env} {rCur c : LoopRef}
    (h : RootCropsEvalOk oc envRawRoot rCur [])
    (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size) (hPar : oc.ctx.spec.loops.parentOf c = rCur)
    (hAncRoot : oc.ctx.spec.loops.Ancestor oc.rRoot rCur) :
    RootCropsEvalOk oc envRawRoot c (loopCropNodes oc.ctx.ap c) := fun n hn _ hMut => by
  have hNe : c ≠ oc.rRoot := fun hEq => by
    subst hEq
    have hParLt := LoopNest.parentOf_lt oc.ctx.ha.resolved_valid.tree_wf (Nat.ne_of_gt hc1) hcLt
    have hLe := LoopNest.Ancestor_le oc.ctx.ha.resolved_valid.tree_wf (hPar ▸ Nat.lt_trans hParLt hcLt) hAncRoot
    rw [hPar] at hParLt; exact Nat.not_lt_of_le hLe hParLt
  exact h n hn (fun _ hMem => by cases hMem) hMut

theorem ownedRawEvalOk_of_enter (oc : OracleLoopCtx) (envRaw : Env) :
    OwnedRawEvalOk oc oc.rRoot (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap oc.rRoot)) envRaw := by
  intro u hd hAncRoot _
  have hv := oc.ctx.ha.resolved_valid
  exfalso
  rcases hd with hIn | hOut | ⟨b, hfb, hcb⟩ | ⟨b, hfb, hInt, hStAnc, hNotOwned⟩
  · obtain ⟨b, hfb, _⟩ := hv.inputs_valid u hIn
    have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hSt0 : oc.ctx.ap.resolved.storeAt u = 0 := hM.2 ▸ hv.storeAt_ext_zero b hM.1 (.inl (hM.2 ▸ hIn))
    have hLe := LoopNest.Ancestor_le hv.tree_wf (by rw [hSt0]; exact Nat.zero_lt_of_lt oc.hRootLt) hAncRoot
    rw [hSt0] at hLe; exact Nat.not_lt_of_le hLe oc.hRoot1
  · obtain ⟨b, hfb, _⟩ := hv.outputs_valid u hOut
    have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hSt0 : oc.ctx.ap.resolved.storeAt u = 0 := hM.2 ▸ hv.storeAt_ext_zero b hM.1 (.inr (.inl (hM.2 ▸ hOut)))
    have hLe := LoopNest.Ancestor_le hv.tree_wf (by rw [hSt0]; exact Nat.zero_lt_of_lt oc.hRootLt) hAncRoot
    rw [hSt0] at hLe; exact Nat.not_lt_of_le hLe oc.hRoot1
  · have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hSt0 : oc.ctx.ap.resolved.storeAt u = 0 := hM.2 ▸ hv.storeAt_ext_zero b hM.1 (.inr (.inr hcb))
    have hLe := LoopNest.Ancestor_le hv.tree_wf (by rw [hSt0]; exact Nat.zero_lt_of_lt oc.hRootLt) hAncRoot
    rw [hSt0] at hLe; exact Nat.not_lt_of_le hLe oc.hRoot1
  · have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hStEq : oc.ctx.ap.resolved.storeAt u = oc.rRoot :=
      Nat.le_antisymm (LoopNest.Ancestor_le hv.tree_wf oc.hRootLt hStAnc)
        (LoopNest.Ancestor_le hv.tree_wf (LoopNest.Ancestor_lt_size hv.tree_wf oc.hRootLt hStAnc) hAncRoot)
    obtain ⟨n, hn, hnS⟩ := scopeOwnedNodes_props.2 b hInt (hM.2.symm ▸ hStEq)
    exact hNotOwned n ((List.Perm.mem_iff (List.mergeSort_perm _ _)).mpr hn) (hnS.trans hM.2)

theorem ownedRawEvalOk_step_owned {oc : OracleLoopCtx} {rCur : LoopRef} {n : BufferNode}
    {restOwned : List BufferNode} {envRaw : Env} {curBuf : BufferVal}
    (h : OwnedRawEvalOk oc rCur (n :: restOwned) envRaw)
    (hrLt : rCur < oc.ctx.spec.loops.size)
    (hNOwn : n ∈ scopeOwnedNodes oc.ctx.ap rCur)
    (hCurP : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym curBuf) :
    OwnedRawEvalOk oc rCur restOwned envRaw := fun u hd hAncRoot hMut => by
  have hv := oc.ctx.ha.resolved_valid
  by_cases hEq : u = n.sym
  · subst hEq
    have hNMem : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hNOwn).1
    obtain ⟨hbM, hbS, hfnN⟩ := mem_nodes_spec_buf oc.ctx.ha hNMem
    have hNB := findNode?_basic oc.ctx.hf hfnN
    have hOwnSpec : n ∈ oc.ctx.ap.nodes ∧ ((((!n.isInput) = true ∧ (!n.isOutput) = true) ∧ (!n.isConstant) = true) ∧
        (oc.ctx.ap.spec.findProducer? n.sym).isSome = true) ∧ n.storeAt = rCur := by
      simpa [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, beq_iff_eq] using hNOwn
    have hStEq : oc.ctx.ap.resolved.storeAt n.sym = rCur := hNB.storeAt_eq.symm.trans hOwnSpec.2.2
    obtain ⟨f, hProd⟩ := Option.isSome_iff_exists.mp (oc.ctx.ha.spec_eq ▸ hOwnSpec.2.1.2)
    have hAncF : oc.ctx.spec.loops.Ancestor rCur (oc.ctx.ap.resolved.computeAt f.id) :=
      hStEq ▸ hbS ▸ resolved_storeAt_encloses_computeAt hv hbM (hbS.symm ▸ hProd)
    obtain ⟨curBox, eCur, hCB, hEvC, _⟩ := hCurP.hCurDom hMut ⟨f, hProd, hAncF⟩
    simp only [Bool.false_eq_true, ↓reduceIte] at hCB
    have hEqBox := curBoundsAt_eq_rawBoundsAt_of_storeAt hrLt hbM (hbS ▸ hStEq)
    exact ⟨curBox, eCur, by rw [hStEq, ← hbS, ← hEqBox, hbS]; exact hCB, hEvC⟩
  · have hdPrev : isDeclaredBuf oc.ctx rCur (n :: restOwned) u := by
      rcases hd with h1 | h2 | h3 | ⟨b, hfb, hInt, hAnc, hNR⟩
      · exact .inl h1
      · exact .inr (.inl h2)
      · exact .inr (.inr (.inl h3))
      · exact .inr (.inr (.inr ⟨b, hfb, hInt, hAnc, fun n' hn' =>
          (List.mem_cons.mp hn').elim (fun e => e ▸ Ne.symm hEq) (hNR n')⟩))
    exact h u hdPrev hAncRoot hMut

theorem ownedRawEvalOk_change_envRaw {oc : OracleLoopCtx} {rCur : LoopRef} {remOwned : List BufferNode}
    {envRaw envRaw' : Env}
    (h : OwnedRawEvalOk oc rCur remOwned envRaw)
    (hrLt : rCur < oc.ctx.spec.loops.size)
    (hAg : ∀ w, OkVarAtFoldScope oc.ctx.fp rCur w → envRaw' w = envRaw w) :
    OwnedRawEvalOk oc rCur remOwned envRaw' := fun u hd hAncRoot hMut => by
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨rawB, eRaw, hRB, hEvR⟩ := h u hd hAncRoot hMut
  obtain ⟨bExpr, hfb⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hStAnc := isDeclaredBuf_storeAt_anc hrLt hd
  have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf hrLt hStAnc
  obtain ⟨rb', _, hRB', _, _, _, hSafe, _, _⟩ := oc.ctx.hf.bounds_complete (oc.ctx.ap.resolved.storeAt u) hStLt bExpr hbM.1
  rw [hbM.2, hRB, Option.some.injEq] at hRB'; subst rb'
  exact ⟨rawB, eRaw, hRB, (evalPureBox_agreeOn_foldScope hSafe fun w hw => hAg w (okVarAtFoldScope_mono oc.ctx.ha.spec_eq hStAnc hw)).trans hEvR⟩

theorem ownedRawEvalOk_enter_child {oc : OracleLoopCtx} {rCur c : LoopRef} {saC : ScopeAnalysis}
    {envRaw : Env} {iterVal : Int}
    (h : OwnedRawEvalOk oc rCur [] envRaw)
    (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size) (hPar : oc.ctx.spec.loops.parentOf c = rCur)
    (hSaC : oc.ctx.ap.findScope? c = some saC) :
    OwnedRawEvalOk oc c (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap c))
      (envRaw.set saC.loopVar (.int iterVal)) := fun u hd hAncRoot hMut => by
  have hv := oc.ctx.ha.resolved_valid
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt) hcLt
  obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find hc1 hcLt hSaC
  have hLvEq : saC.loopVar = oc.ctx.ap.resolved.loopVar c := hScV.loopVar_eq
  have hLvFr := resolved_loopVars_fresh hv hc1 hcLt
  have hdPar : isDeclaredBuf oc.ctx rCur [] u := by
    rcases hd with h1 | h2 | h3 | ⟨b, hfb, hInt, hAnc, hNotOwned⟩
    · exact .inl h1
    · exact .inr (.inl h2)
    · exact .inr (.inr (.inl h3))
    · have hStNeC : oc.ctx.ap.resolved.storeAt u ≠ c := fun hEq => by
        have hM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨n, hn, hnS⟩ := scopeOwnedNodes_props.2 b hInt (hM.2.symm ▸ hEq)
        exact hNotOwned n ((List.Perm.mem_iff (List.mergeSort_perm _ _)).mpr hn) (hnS.trans hM.2)
      exact .inr (.inr (.inr ⟨b, hfb, hInt, hPar ▸ (LoopNest.Ancestor_parentOf_of_ne hStNeC hAnc).2, fun _ hm => by cases hm⟩))
  have hAgPar : ∀ w, OkVarAtFoldScope oc.ctx.fp rCur w → (envRaw.set saC.loopVar (.int iterVal)) w = envRaw w := fun w hw => by
    refine Env.set_ne envRaw _ fun hEq => ?_
    subst hEq; rw [hLvEq] at hw
    rcases hw with hBase | ⟨a, sfiA, mv, _, _, hFA, hOA, hEqV⟩
    · rcases hBase.2.2 with h1 | ⟨anc, _, haLt, haAnc, hEqL⟩ | h3
      · change (oc.ctx.ap.resolved.loopVar c).id < oc.ctx.ap.resolved.baseVarId at h1; omega
      · have hEqA := resolved_loopVars_inj hv hcLt (oc.ctx.ha.spec_eq ▸ haLt) hEqL
        subst hEqA; have h1 := LoopNest.Ancestor_le hv.tree_wf (hPar ▸ hParLt) (oc.ctx.ha.spec_eq ▸ haAnc)
        have hPlt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt; rw [hPar] at hPlt
        exact Nat.not_lt_of_le h1 hPlt
      · change oc.ctx.ap.resolved.nextVarId ≤ (oc.ctx.ap.resolved.loopVar c).id at h3; omega
    · have hGe := (oc.ctx.hf.origMinVars_range sfiA (List.mem_of_find?_eq_some hFA) mv hOA).1
      change oc.ctx.ap.nextVarId ≤ mv.id at hGe
      have := oc.ctx.ha.san_init; have := oc.ctx.ha.san_wf.init_le; have := oc.ctx.ha.san_next_le
      rw [← hEqV] at hGe; omega
  exact ownedRawEvalOk_change_envRaw h (hPar ▸ hParLt) hAgPar u hdPar hAncRoot hMut

/-- Bundled per-task scalar, buffer, and local-allocation invariants at scope `rCur`. -/
structure ScopeEnvInv (oc : OracleLoopCtx) (envRawRoot : Env) (rCur : LoopRef) (fuel : Nat)
    (env envRaw : Env) (loc : LocalAllocMap)
    (remCrops : List (Var × Nat)) (remEmitCrops remOwned : List BufferNode)
    (M : Var → Bool) : Prop where
  hr1 : 1 ≤ rCur
  hrLt : rCur < oc.ctx.spec.loops.size
  hFuel : oc.ctx.spec.loops.size - rCur < fuel + 1
  hSc : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur env envRaw M
  hBuf : ScopeBufEnvOk oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur env envRaw remCrops remEmitCrops remOwned M
  hLoc : LocalLocPairOk oc.N₀ oc.ctx.opEnv.exprFns loc env envRaw
  hRootCrops : RootCropsEvalOk oc envRawRoot rCur remEmitCrops
  hOwnedRaw : OwnedRawEvalOk oc rCur remOwned envRaw

theorem ScopeEnvInv.mono {oc : OracleLoopCtx} {envRawRoot : Env} {rCur : LoopRef} {fuel : Nat}
    {env envRaw : Env} {loc : LocalAllocMap}
    {remCrops : List (Var × Nat)} {remEmitCrops remOwned : List BufferNode} {M M' : Var → Bool}
    (h : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc remCrops remEmitCrops remOwned M)
    (hSub : ∀ v, M' v = true → M v = true) :
    ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc remCrops remEmitCrops remOwned M' where
  hr1 := h.hr1
  hrLt := h.hrLt
  hFuel := h.hFuel
  hSc := h.hSc.mono hSub
  hBuf := h.hBuf.mono hSub
  hLoc := h.hLoc
  hRootCrops := h.hRootCrops
  hOwnedRaw := h.hOwnedRaw

/-- Semantic metadata for an executing copy edge (both before and during `lowerCopyStmt`),
    relating `origSrcBuf`, `origDstBuf`, and `origPadBuf?` back to `dstBuf0` (`CurBufProps`),
    `sinp.outputCrop`, `sinp.outputSlice`, and `envRaw`. -/
structure CopyEdgeMeta (oc : OracleLoopCtx) (envRawRoot : Env) (rCur : LoopRef) (envRaw : Env)
    (origEnv : Env) (origSrcBuf origDstBuf : BufferVal) (origPadBuf? : Option BufferVal) : Type where
  sf : SanitizedFunc
  hSfMem : sf ∈ oc.ctx.ap.sanFuncs
  hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur
  hAncRoot : oc.ctx.spec.loops.Ancestor oc.rRoot rCur
  hFoldInt : FoldIntEnv oc.ctx.fp rCur envRaw
  hAg0 : ∀ v, OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0 v → envRaw v = oc.ctx.sanEnv v
  hAncLV : AncLoopEnvOk oc.ctx.spec oc.ctx.fp oc.ctx.opEnv.exprFns rCur envRaw
  hAgRoot : ∀ v, OkVarAtFoldScope oc.ctx.fp oc.rRoot v → envRaw v = envRawRoot v
  hRootCrops : RootCropsEvalOk oc envRawRoot rCur []
  hOwnedRaw : OwnedRawEvalOk oc rCur [] envRaw
  o : FuncOutput
  hOut : sf.orig.outputs = [o]
  sinp : SanitizedFuncInput
  idx : Nat
  hInp : sf.inputs[idx]? = some sinp
  isPadded : Bool
  copyOp : Option CopyOpId
  hKind : sf.orig.kind = .copy copyOp isPadded
  hNotElim : isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false
  hPadSpec : match isPadded, origPadBuf? with
    | false, none => True
    | true, some padBuf => idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧
        OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw padInp.orig.buffer padBuf
    | _, _ => False
  hSrcView : OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer origSrcBuf
  hSrcInCrop : IsMutableRoot oc.ctx sinp.orig.buffer →
    !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
    ∀ cSrc, origSrcBuf.ContainsCoord cSrc →
      ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
        MathBuf.CoordInOptBox inCropBox cSrc
  dstBuf0 : BufferVal
  hDstCur : CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false o.buffer dstBuf0
  outCropBox : List (Option Int × Option Int)
  hEvOC : evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok outCropBox
  sliceVals : List (Option Int)
  hEvOS : evalOptIntExprList oc.ctx.opEnv.exprFns (fun _ => false) oc.ctx.sanEnv {} sinp.outputSlice = .ok (sliceVals, {})
  hDstLift : ∀ (cF : Coord),
    origDstBuf.isNull = false → origDstBuf.ContainsCoord cF →
    let cOut := if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cF else cF
    dstBuf0.backing = origDstBuf.backing ∧
    origDstBuf.toAllocCoord cF = dstBuf0.toAllocCoord cOut ∧
    dstBuf0.ContainsCoord cOut ∧
    MathBuf.CoordInOptBox outCropBox cOut ∧
    (∀ d v, sliceVals[d]? = some (some v) → cOut.getD d 0 = v) ∧
    (∀ cSrc,
      (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
        (evalPureInt oc.ctx.opEnv.exprFns (bindOutputCoords origEnv o.dims cF)) = .ok cSrc →
      (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
        (evalPureInt oc.ctx.opEnv.exprFns (bindOutputCoords envRaw o.dims (dropSlicedCoords sinp.outputSlice cOut))) = .ok cSrc)
  hPadLift : isPadded = true → ∀ (padBuf : BufferVal), origPadBuf? = some padBuf →
    ∀ (cF : Coord), origDstBuf.ContainsCoord cF → dstBuf0.ContainsCoord cF

/-! ### Section 2: `RawFlatSeq`, `DeclMid`, `LowerCopyStage`, `ExecStmtSpec`, & `KontFrameOuterOk` -/

/-- Exact body of a `makeLoop` scope `rCur` after `loopCrops`, `emitLoopCrops`, and `ownedDecls`. -/
def scopeBody0 (oc : OracleLoopCtx) (rCur : LoopRef) (fuel : Nat) (sa : ScopeAnalysis) (sfi : ScopeFoldInfo) : Stmt :=
  let itemStmts := (oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel)
  match oc.ctx.fp.findScopeConc? rCur with
  | some sci =>
    if 2 ≤ sci.syncStages then
      match sci.semSym? with
      | some semSym =>
        let stages := partitionSyncStages sci.syncStages itemStmts
        Stmt.mkBlock ((stages.zipIdx).map fun (stgs, s) =>
          emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
      | none => Stmt.mkBlock itemStmts
    else Stmt.mkBlock itemStmts
  | none => Stmt.mkBlock itemStmts

/-- Raw statement for a child loop `c`'s body (loopCrops → emitLoopCrops → ownedDecls → scopeBody0). -/
def childLoopBody3 (oc : OracleLoopCtx) (fuelChild : Nat) (c : LoopRef)
    (saC : ScopeAnalysis) (sfiC : ScopeFoldInfo) : Stmt :=
  let body0 := scopeBody0 oc c fuelChild saC sfiC
  let ownedSorted := sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap c)
  let body1 := ownedSorted.foldr (emitBufferDecl oc.ctx.al) body0
  let tile : IntervalExpr := ⟨some (.var saC.loopVar), some (.sub (.add (.var saC.loopVar) saC.step) (.const 1))⟩
  let body2 := emitLoopCrops oc.ctx.al c body1
  (oc.ctx.ap.resolved.loopCrops c).foldr (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body2

/-- Raw `.loop` statement for child loop `c`. -/
def childLoopStmt (oc : OracleLoopCtx) (fuelChild : Nat) (c : LoopRef)
    (saC : ScopeAnalysis) (sfiC : ScopeFoldInfo) : Stmt :=
  .loop saC.loopVar (oc.ctx.fp.effectiveMaxWorkersAt c) sfiC.loopBounds (some saC.step)
    (childLoopBody3 oc fuelChild c saC sfiC)

/-- Raw `withSync` statement for child loop `c` (wrapping `childLoopStmt` in `emitSyncBuffers` when pipelined). -/
def childLoopWithSync (oc : OracleLoopCtx) (fuelChild : Nat) (c : LoopRef)
    (saC : ScopeAnalysis) (sfiC : ScopeFoldInfo) : Stmt :=
  match oc.ctx.fp.findScopeConc? c with
  | some sci => emitSyncBuffers sci saC sfiC (childLoopStmt oc fuelChild c saC sfiC)
  | none => childLoopStmt oc fuelChild c saC sfiC

/-- Raw statement for a child loop `c` after its optional dynamic `0 < step` check. -/
def childLoopWithOrigMin (oc : OracleLoopCtx) (fuelChild : Nat) (c : LoopRef)
    (saC : ScopeAnalysis) (sfiC : ScopeFoldInfo) : Stmt :=
  match sfiC.origMinVar? with
  | some mv => .letStmt [(mv, sfiC.loopBounds.min.getD (.const 0))] (childLoopWithSync oc fuelChild c saC sfiC) false false none
  | none => childLoopWithSync oc fuelChild c saC sfiC

/-- Helper statements inside `emitCopyEdge` at each peeling stage (`s0`, `s1`, `s2`, `s3`). -/
def copyEdgeS0 (oc : OracleLoopCtx) (copyOp : Option CopyOpId) (o : FuncOutput)
    (sinp : SanitizedFuncInput) (padSym? : Option Var) : Stmt :=
  let dstRank := (oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
  let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  let hasOutSlice := sinp.outputSlice.any Option.isSome
  let srcFinal := if hasInCrop then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer
  let dstAfterCrop := if hasOutCrop then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer
  let dstFinal := if hasOutSlice then ⟨oc.ctx.al.nextVarId + 2⟩ else dstAfterCrop
  .copyStmt copyOp srcFinal (sinp.bounds.map fun iv => iv.min.getD (.const 0))
    dstFinal o.dims (padSym?.map (inputSymForUse oc.ctx.ap))

def copyEdgeS1 (oc : OracleLoopCtx) (copyOp : Option CopyOpId) (o : FuncOutput)
    (sinp : SanitizedFuncInput) (padSym? : Option Var) : Stmt :=
  let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  let hasOutSlice := sinp.outputSlice.any Option.isSome
  let dstAfterCrop := if hasOutCrop then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer
  let s0 := copyEdgeS0 oc copyOp o sinp padSym?
  if hasOutSlice then .sliceBuffer ⟨oc.ctx.al.nextVarId + 2⟩ dstAfterCrop sinp.outputSlice s0 else s0

def copyEdgeS2 (oc : OracleLoopCtx) (copyOp : Option CopyOpId) (o : FuncOutput)
    (sinp : SanitizedFuncInput) (padSym? : Option Var) : Stmt :=
  let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  let s1 := copyEdgeS1 oc copyOp o sinp padSym?
  if hasOutCrop then .cropBuffer ⟨oc.ctx.al.nextVarId + 1⟩ o.buffer sinp.outputCrop s1 else s1

/-- Raw statement for a single flattened item within scope `rCur` (carrying its optional `StageTag`). -/
inductive RawScopeElem (oc : OracleLoopCtx) (rCur : LoopRef) (fuel : Nat) :
    Option (StageTag oc) → Stmt → Prop where
  | noHeap {tag? s} : stmtNoHeap s = true → notPipeSig oc s → RawScopeElem oc rCur fuel tag? s
  | callFunc {tag?} (sf : SanitizedFunc) (opId : OpId) (scalars : List Expr) (attrs : CallAttrs) :
      sf ∈ oc.ctx.ap.sanFuncs →
      oc.ctx.ap.resolved.computeAt sf.orig.id = rCur →
      sf.orig.kind = .call opId scalars attrs →
      StageTagFuncOk oc rCur tag? sf.orig.id →
      RawScopeElem oc rCur fuel tag?
        (.callStmt opId
          (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sf.orig.outputs.map (·.buffer))
          (sf.scalarVars.map fun (v, _) => Expr.var v) attrs)
  | copyEdge {tag?} (sf : SanitizedFunc) (copyOp : Option CopyOpId) (isPadded : Bool)
      (o : FuncOutput) (sinp : SanitizedFuncInput) (idx : Nat) (padSym? : Option Var) :
      sf ∈ oc.ctx.ap.sanFuncs →
      oc.ctx.ap.resolved.computeAt sf.orig.id = rCur →
      sf.orig.kind = .copy copyOp isPadded →
      sf.orig.outputs = [o] →
      sf.inputs[idx]? = some sinp →
      (isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none) →
      (isPadded = true → idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ padSym? = some padInp.orig.buffer) →
      StageTagFuncOk oc rCur tag? sf.orig.id →
      RawScopeElem oc rCur fuel tag? (emitCopyEdge oc.ctx.al copyOp o sinp padSym?)
  | childLoop {tag?} (c : LoopRef) (fuelChild : Nat) (saC : ScopeAnalysis) (sfiC : ScopeFoldInfo) :
      fuel = fuelChild + 1 →
      .childLoop c ∈ oc.ctx.ap.resolved.scopeItems rCur →
      1 ≤ c → c < oc.ctx.spec.loops.size →
      oc.ctx.spec.loops.parentOf c = rCur →
      oc.ctx.ap.findScope? c = some saC →
      oc.ctx.fp.findScopeFold? c = some sfiC →
      (∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv) →
      StageTagOk oc c tag? →
      RawScopeElem oc rCur fuel tag? (childLoopWithOrigMin oc fuelChild c saC sfiC)

/-- A list of flattened raw statements in scope `rCur`, with optional stopping at a dead
    dynamic `0 < step` check. -/
inductive RawFlatSeq (oc : OracleLoopCtx) (rCur : LoopRef) (fuel : Nat)
    (tag? : Option (StageTag oc)) : List Stmt → Prop where
  | nil : RawFlatSeq oc rCur fuel tag? []
  | deadCheck {c : LoopRef} {saC : ScopeAnalysis} {rest : List Stmt} :
      1 ≤ c → c < oc.ctx.spec.loops.size →
      oc.ctx.ap.findScope? c = some saC →
      (¬ ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv) →
      RawFlatSeq oc rCur fuel tag? (.check (.lt (.const 0) saC.step) :: rest)
  | cons {s : Stmt} {rest : List Stmt} {tagElem? : Option (StageTag oc)} :
      (∀ tagE, tagElem? = some tagE → ∃ tag, tag? = some tag ∧ tagE.s = tag.s) →
      RawScopeElem oc rCur fuel tagElem? s →
      RawFlatSeq oc rCur fuel tag? rest →
      RawFlatSeq oc rCur fuel tag? (s :: rest)

theorem rawFlatSeq_append {oc : OracleLoopCtx} {rCur : LoopRef} {fuel : Nat}
    {tag? : Option (StageTag oc)} {xs ys : List Stmt}
    (hx : RawFlatSeq oc rCur fuel tag? xs) (hy : RawFlatSeq oc rCur fuel tag? ys) :
    RawFlatSeq oc rCur fuel tag? (xs ++ ys) := by
  induction hx with
  | nil => exact hy
  | deadCheck hc1 hcLt hSa hDead => exact .deadCheck hc1 hcLt hSa hDead
  | cons hTag hEl _ ih => exact .cons hTag hEl ih

/-- Helper: `DeadStmt` for a failing dynamic `0 < saC.step` check under `ScopeScalarEnvOk`. -/
theorem deadStmt_of_stepCheck {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {rCur c : LoopRef} {saC : ScopeAnalysis} {M : Var → Bool}
    (hSc : ScopeScalarEnvOk oc.ctx oc.φ oc.rRoot envRawRoot rCur env envRaw M)
    (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size)
    (hSaC : oc.ctx.ap.findScope? c = some saC)
    (hM : ∀ v, exprMentionsVar v (.lt (.const 0) saC.step) = true → M v = true)
    (hNotPos : ¬ ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv) :
    DeadStmt oc.ctx.opEnv (.check (.lt (.const 0) saC.step)) env := by
  intro tid isPar cs cs' k hAt hStep
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find hc1 hcLt hSaC
  have hStepSafeR : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) saC.step :=
    exprSafe_mono (fun _ hv0 => Or.inl (okVarAtScope_mono
      (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hSc.hrCur)
      (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
  cases hStep with
  | step_check_pass hA hEv hTr =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    have hLtSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (.lt (.const 0) saC.step) :=
      ⟨by simp [Expr.lt, isPureExpr, hStepSafeR.1],
       by simp [Expr.lt, exprHasNoBufField, hStepSafeR.2.1],
       fun v hvM => hStepSafeR.2.2 v (by simpa [Expr.lt, exprMentionsVar] using hvM)⟩
    obtain ⟨_, rvRaw, hVR, hEvRaw⟩ := hSc.evalExpr_to_raw hLtSafe hM hEv
    have hPure : evalPureExpr oc.ctx.opEnv.exprFns envRaw (.lt (.const 0) saC.step) = .ok rvRaw := hEvRaw
    unfold Expr.lt evalPureExpr at hPure
    simp only [evalExpr, bind, Except.bind] at hPure
    cases hS : evalExpr oc.ctx.opEnv.exprFns (fun _ => false) envRaw {} saC.step with
    | error _ => rw [hS] at hPure; cases hPure
    | ok p =>
      rcases p with ⟨rvS, stS⟩; rw [hS] at hPure; dsimp only at hPure
      cases rvS with
      | int sv =>
        simp only [evalBinOp, Except.map] at hPure
        cases hPure
        unfold ValRel at hVR
        split at hVR
        · rename_i hEqInt; injection hEqInt with hEqY
          rw [hVR, ← hEqY] at hTr
          have hPos : 0 < sv := by
            by_contra hLe; simp [evalIntBinOp, hLe, RuntimeVal.isTruthy, ofBool] at hTr
          have hEvRawS : evalPureInt oc.ctx.opEnv.exprFns envRaw saC.step = .ok sv := by
            have h1 := ((evalExpr_of_pure_ok_iff hStepSafeR.1).mp hS).1
            unfold evalPureInt; rw [h1]; rfl
          have hEvSanS : evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv :=
            (evalPureInt_agreeOn_scope hScV.step_safe hSc.hAg0).symm.trans hEvRawS
          exact hNotPos ⟨sv, hEvSanS, hPos⟩
        · contradiction
        · contradiction
        · contradiction
        · exact False.elim hVR
      | buf _ | ptr _ | task _ => simp [evalBinOp, Except.map] at hPure
  | _ => simp [hAt] at *

/-- Build `RawFlatSeq` for any list of `ScopeItem`s at scope `rCur` (uniformly covering Mode 1,
    Mode 2 stages, and serial/parallel/pipelined child scopes). -/
theorem rawFlatSeq_of_scopeItems {oc : OracleLoopCtx} {rCur : LoopRef} {fuel : Nat}
    {tag? : Option (StageTag oc)}
    (hrLt : rCur < oc.ctx.spec.loops.size)
    (hFuel : oc.ctx.spec.loops.size - rCur < fuel + 1)
    (hTagPipe : oc.pipe?.isSome = true → tag?.isSome = true)
    {items : List ScopeItem}
    (hItems : ∀ it ∈ items, it ∈ oc.ctx.ap.resolved.scopeItems rCur ∧
      (∀ tag, tag? = some tag →
        (rCur ≠ oc.rRoot ∧ StageTagMatches oc rCur tag.it) ∨
        ∃ topIdx, (oc.ctx.ap.resolved.scopeItems oc.rRoot)[topIdx]? = some it ∧
          (if tag.s + 1 < tag.ps.S then topIdx = tag.s else tag.ps.S - 1 ≤ topIdx))) :
    RawFlatSeq oc rCur fuel tag? ((items.map (scopeItemFn oc.ctx.al fuel)).flatMap flatStmtItem) := by
  have hv := oc.ctx.ha.resolved_valid
  induction items with
  | nil => exact .nil
  | cons it rest ih =>
    simp only [List.map_cons, List.flatMap_cons]
    refine rawFlatSeq_append ?_ (ih fun x hx => hItems x (List.mem_cons_of_mem _ hx))
    obtain ⟨hItMem, hItTag⟩ := hItems it List.mem_cons_self
    have mkTag : (tag? : Option (StageTag oc)) →
        (oc.pipe?.isSome = true → tag?.isSome = true) →
        (∀ tag, tag? = some tag →
          (rCur ≠ oc.rRoot ∧ StageTagMatches oc rCur tag.it) ∨
          ∃ topIdx, (oc.ctx.ap.resolved.scopeItems oc.rRoot)[topIdx]? = some it ∧
            (if tag.s + 1 < tag.ps.S then topIdx = tag.s else tag.ps.S - 1 ≤ topIdx)) →
        ∃ tagE? : Option (StageTag oc),
          (∀ tE, tagE? = some tE → ∃ tag, tag? = some tag ∧ tE.s = tag.s) ∧
          (oc.pipe?.isSome = true → tagE?.isSome = true) ∧
          (∀ tE, tagE? = some tE →
            match it with
            | .directFunc fid => StageTagMatchesFunc oc rCur tE.it fid
            | .childLoop c => (1 ≤ c → c < oc.ctx.spec.loops.size → oc.ctx.spec.loops.parentOf c = rCur → StageTagMatches oc c tE.it)) := by
      intro t? hTP hT
      cases t? with
      | none => exact ⟨none, (fun _ h => by cases h), hTP, (fun _ h => by cases h)⟩
      | some tag =>
        rcases hT tag rfl with ⟨hNeRoot, hMatchR⟩ | ⟨topIdx, hAtTop, hRngTop⟩
        · refine ⟨some tag, fun tE h => ⟨tag, rfl, by cases h; rfl⟩, fun _ => rfl, fun tE h => ?_⟩
          cases h
          cases hTagIt : tag.it with
          | directFunc _ =>
            rw [hTagIt] at hMatchR; exact absurd hMatchR hNeRoot
          | childLoop cTop =>
            rw [hTagIt] at hMatchR
            cases it with
            | directFunc fid => exact hMatchR
            | childLoop c =>
              intro hc1 _ hPar
              exact .trans hMatchR (hPar ▸ .step (Nat.ne_of_gt hc1) (.refl _))
        · let tagE : StageTag oc := ⟨tag.ps, tag.hPipe, tag.s, tag.hs, topIdx, it, hAtTop, hRngTop⟩
          refine ⟨some tagE, fun tE h => ⟨tag, rfl, by cases h; rfl⟩, fun _ => rfl, fun tE h => ?_⟩
          cases h
          cases it with
          | directFunc fid =>
            -- Since `hAtTop : (scopeItems rRoot)[topIdx]? = some (.directFunc fid)` AND `hItMem : .directFunc fid ∈ scopeItems rCur`:
            have hComp1 := hv.scopeItems_sound oc.rRoot oc.hRootLt (.directFunc fid) (List.mem_of_getElem? hAtTop)
            have hComp2 := hv.scopeItems_sound rCur hrLt (.directFunc fid) hItMem
            exact ⟨hComp2.2.symm.trans hComp1.2, rfl⟩
          | childLoop c => intro _ _ _; exact .refl c
    obtain ⟨tagE?, hTagE_s, hTagE_p, hTagE_m⟩ := mkTag tag? hTagPipe hItTag
    cases it with
    | directFunc fid =>
      simp only [scopeItemFn]
      cases hsf : oc.ctx.ap.findSanFunc? fid with
      | none => exact .nil
      | some sf =>
        dsimp only
        have hSfM := List.mem_of_find?_eq_some hsf
        have hFidEq : sf.orig.id = fid := by
          have := List.find?_some (p := fun s : SanitizedFunc => s.orig.id == fid) hsf
          exact beq_iff_eq.mp this
        have hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur :=
          hFidEq ▸ (hv.scopeItems_sound rCur hrLt (.directFunc fid) hItMem).2
        have hTagF : StageTagFuncOk oc rCur tagE? sf.orig.id :=
          ⟨hTagE_p, fun tE ht => hFidEq.symm ▸ hTagE_m tE ht⟩
        unfold emitFunc
        cases hk : sf.orig.kind with
        | call opId scalars attrs =>
          dsimp only [flatStmtItem]
          exact .cons hTagE_s (.callFunc sf opId scalars attrs hSfM hComp hk hTagF) .nil
        | copy copyOp isPadded =>
          dsimp only
          cases ho : sf.orig.outputs with
          | nil => exact .nil
          | cons o os =>
            cases os with
            | cons _ _ => exact .nil
            | nil =>
              dsimp only
              cases isPadded with
              | true =>
                simp only [↓reduceIte]
                cases hInps : sf.inputs with
                | nil => exact .nil
                | cons srcInp restI =>
                  cases restI with
                  | nil => exact .nil
                  | cons padInp restI2 =>
                    cases restI2 with
                    | cons _ _ => exact .nil
                    | nil =>
                      dsimp only
                      have hNotBlk : flatStmtItem (emitCopyEdge oc.ctx.al copyOp o srcInp (some padInp.orig.buffer)) =
                          [emitCopyEdge oc.ctx.al copyOp o srcInp (some padInp.orig.buffer)] := by
                        unfold emitCopyEdge; dsimp only; split <;> split <;> split <;> rfl
                      rw [hNotBlk]
                      exact .cons hTagE_s (.copyEdge sf copyOp true o srcInp 0 (some padInp.orig.buffer)
                        hSfM hComp hk ho (by simp [hInps]) (fun h => by cases h)
                        (fun _ => ⟨rfl, padInp, hInps, rfl⟩) hTagF) .nil
              | false =>
                simp only [Bool.false_eq_true, ↓reduceIte]
                set edges := (sf.inputs.zipIdx).filterMap fun (sinp, idx) =>
                  if oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx then none
                  else some (emitCopyEdge oc.ctx.al copyOp o sinp none)
                have hAllFlat : ∀ e ∈ edges, flatStmtItem e = [e] := fun e he => by
                  obtain ⟨⟨sinp, idx⟩, _, hEq⟩ := List.mem_filterMap.mp he
                  cases hEl : oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx with
                  | true => simp [hEl] at hEq
                  | false =>
                    simp only [hEl, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hEq
                    rw [← hEq]; unfold emitCopyEdge; dsimp only; split <;> split <;> split <;> rfl
                have hFlatMk : flatStmtItem (Stmt.mkBlock edges) = edges := by
                  rw [mkBlock_eq_match_flat]
                  have hF : ∀ xs : List Stmt, (∀ e ∈ xs, flatStmtItem e = [e]) → xs.flatMap flatStmtItem = xs := by
                    intro xs hX; induction xs with
                    | nil => rfl
                    | cons e rs ihE =>
                      simp only [List.flatMap_cons, hX e List.mem_cons_self, List.singleton_append]
                      exact congrArg (e :: ·) (ihE fun x hx => hX x (List.mem_cons_of_mem _ hx))
                  rw [hF edges hAllFlat]
                  cases hE : edges with
                  | nil => rfl
                  | cons e rs =>
                    cases rs with
                    | nil => exact hAllFlat e (hE ▸ List.mem_cons_self)
                    | cons _ _ => rfl
                rw [hFlatMk]
                suffices ∀ xs, (∀ e ∈ xs, ∃ sinp idx, sf.inputs[idx]? = some sinp ∧
                    oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧
                    e = emitCopyEdge oc.ctx.al copyOp o sinp none) → RawFlatSeq oc rCur fuel tag? xs by
                  refine this edges fun e he => ?_
                  obtain ⟨⟨sinp, idx⟩, hMem, hEq⟩ := List.mem_filterMap.mp he
                  cases hEl : oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx with
                  | true => simp [hEl] at hEq
                  | false =>
                    simp only [hEl, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hEq
                    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMem
                    have hkI : k < sf.inputs.length := by simpa using hk
                    rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgk
                    exact ⟨sinp, idx, by rw [← hgk.2, List.getElem?_eq_getElem hkI, hgk.1], hEl, hEq.symm⟩
                intro xs hXs; induction xs with
                | nil => exact .nil
                | cons e rs ihX =>
                  obtain ⟨sinp, idx, hAtI, hNE, rfl⟩ := hXs e List.mem_cons_self
                  exact .cons hTagE_s (.copyEdge sf copyOp false o sinp idx none
                    hSfM hComp hk ho hAtI (fun _ => ⟨hNE, rfl⟩) (fun h => by cases h) hTagF)
                    (ihX fun x hx => hXs x (List.mem_cons_of_mem _ hx))
    | childLoop c =>
      simp only [scopeItemFn]
      obtain ⟨hc1, hcLt, hParC⟩ := hv.scopeItems_sound rCur hrLt (.childLoop c) hItMem
      have hPosSub : 0 < oc.ctx.spec.loops.size - rCur := Nat.sub_pos_of_lt hrLt
      obtain ⟨fuelC, rfl⟩ : ∃ fuelC, fuel = fuelC + 1 := ⟨fuel - 1, by omega⟩
      obtain ⟨saC, _, hSaC, _, _⟩ := oc.ctx.ha.scopes_complete c hc1 hcLt
      obtain ⟨sfiC, _, hSfiC, _, _⟩ := oc.ctx.hf.scopeFolds_complete c hc1 hcLt
      have hCNe0 : (c == 0) = false := beq_false_of_ne (Nat.ne_of_gt hc1)
      have hMakeEq : makeLoop oc.ctx.al (fuelC + 1) c =
          if isStaticPosConst saC.step then childLoopWithOrigMin oc fuelC c saC sfiC
          else Stmt.mkBlock [.check (.lt (.const 0) saC.step), childLoopWithOrigMin oc fuelC c saC sfiC] := by
        simp only [makeLoop, hCNe0, Bool.false_eq_true, ↓reduceIte, hSaC, hSfiC]; rfl
      rw [hMakeEq]
      have hChildNotBlk : flatStmtItem (childLoopWithOrigMin oc fuelC c saC sfiC) =
          [childLoopWithOrigMin oc fuelC c saC sfiC] := by
        unfold childLoopWithOrigMin childLoopWithSync
        cases sfiC.origMinVar? with
        | some _ => rfl
        | none =>
          cases oc.ctx.fp.findScopeConc? c with
          | none => rfl
          | some sci =>
            dsimp only; unfold emitSyncBuffers; split
            · cases sci.semSym? <;> cases sci.semInitVar? <;> rfl
            · rfl
      by_cases hStat : isStaticPosConst saC.step = true
      · simp only [hStat, ↓reduceIte, hChildNotBlk]
        have hStepPos : ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv := by
          cases hSt : saC.step with
          | const k =>
            rw [hSt] at hStat; simp only [isStaticPosConst, decide_eq_true_eq] at hStat
            exact ⟨k, evalPureInt_const_sync _ _ k, hStat⟩
          | _ => rw [hSt] at hStat; simp [isStaticPosConst] at hStat
        exact .cons hTagE_s (.childLoop c fuelC saC sfiC rfl hItMem hc1 hcLt hParC hSaC hSfiC hStepPos
          ⟨hTagE_p, fun tE ht => hTagE_m tE ht hc1 hcLt hParC⟩) .nil
      · simp only [hStat, Bool.false_eq_true, ↓reduceIte]
        have hMk2 : Stmt.mkBlock [.check (.lt (.const 0) saC.step), childLoopWithOrigMin oc fuelC c saC sfiC] =
            .block [.check (.lt (.const 0) saC.step), childLoopWithOrigMin oc fuelC c saC sfiC] := by
          rw [mkBlock_eq_match_flat]
          simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, hChildNotBlk]; rfl
        rw [hMk2]; simp only [flatStmtItem]
        by_cases hStepPos : ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv
        · exact .cons (tagElem? := none) (fun _ h => by cases h)
            (.noHeap rfl fun ps stg _ _ h => by unfold PipeSemSpec.sigStmt at h; cases h)
            (.cons hTagE_s (.childLoop c fuelC saC sfiC rfl hItMem hc1 hcLt hParC hSaC hSfiC hStepPos
              ⟨hTagE_p, fun tE ht => hTagE_m tE ht hc1 hcLt hParC⟩) .nil)
        · exact .deadCheck hc1 hcLt hSaC hStepPos

/-- Build `RawFlatSeq` for `scopeBody0 oc rCur fuel sa sfi` whenever `rCur` is NOT the top-level
    Mode-2 pipelined loop (handles Mode 1, serial/parallel child loops, AND pipelined child loops!). -/
theorem rawFlatSeq_of_scopeBody0 {oc : OracleLoopCtx} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {tag? : Option (StageTag oc)}
    (hrLt : rCur < oc.ctx.spec.loops.size)
    (hFuel : oc.ctx.spec.loops.size - rCur < fuel + 1)
    (hNePipeRoot : oc.pipe?.isSome = true → rCur ≠ oc.rRoot)
    (hTagOk : StageTagOk oc rCur tag?) :
    ∃ rawFlat : List Stmt,
      scopeBody0 oc rCur fuel sa sfi =
        (match rawFlat with | [] => .nop | [s] => s | ys => .block ys) ∧
      RawFlatSeq oc rCur fuel tag? rawFlat := by
  have hBase : RawFlatSeq oc rCur fuel tag?
      (((oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel)).flatMap flatStmtItem) :=
    rawFlatSeq_of_scopeItems hrLt hFuel hTagOk.1 fun it hit => ⟨hit, fun tag ht =>
      Or.inl ⟨hNePipeRoot (by simp [tag.hPipe]), hTagOk.2 tag ht⟩⟩
  unfold scopeBody0; dsimp only
  cases hSci : oc.ctx.fp.findScopeConc? rCur with
  | none =>
    exact ⟨_, mkBlock_eq_match_flat _, hBase⟩
  | some sci =>
    dsimp only
    by_cases hS2 : 2 ≤ sci.syncStages
    · simp only [hS2, ↓reduceIte]
      cases hSem : sci.semSym? with
      | none => exact ⟨_, mkBlock_eq_match_flat _, hBase⟩
      | some semSym =>
        dsimp only
        let stages := partitionSyncStages sci.syncStages
          ((oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel))
        let stageBlocks := (stages.zipIdx).map fun (stgs, s) =>
          emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs
        refine ⟨stageBlocks.flatMap flatStmtItem, mkBlock_eq_match_flat stageBlocks, ?_⟩
        -- Each `emitSyncStage` produces `.block (wait :: stgs.flatMap flatStmtItem ++ [sig])`,
        -- where every `stgs` comes from a slice of `scopeItems rCur`!
        have hPartSlices : ∀ s < stages.length, ∃ slice : List ScopeItem,
            (∀ it ∈ slice, it ∈ oc.ctx.ap.resolved.scopeItems rCur) ∧
            stages[s]? = some (slice.map (scopeItemFn oc.ctx.al fuel)) := by
          intro s hs
          have hBeq : (sci.syncStages == 0) = false := beq_false_of_ne (by omega)
          have hStgDef : stages =
              ((((oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel)).take (sci.syncStages - 1)).map fun x => [x]) ++
              [(((oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel)).drop (sci.syncStages - 1))] := by
            simp [stages, partitionSyncStages, hBeq]
          rw [hStgDef] at hs ⊢
          simp only [List.length_append, List.length_map, List.length_take, List.length_singleton] at hs
          set tLen := min (sci.syncStages - 1) (oc.ctx.ap.resolved.scopeItems rCur).length
          by_cases hLt : s < tLen
          · have hsItems : s < (oc.ctx.ap.resolved.scopeItems rCur).length := by omega
            refine ⟨[(oc.ctx.ap.resolved.scopeItems rCur)[s]'hsItems],
              fun it hit => by simp only [List.mem_singleton] at hit; exact hit ▸ List.getElem_mem hsItems, ?_⟩
            rw [List.getElem?_append_left (by simp; omega), List.getElem?_map,
              List.getElem?_take_of_lt (by omega), List.getElem?_map, List.getElem?_eq_getElem hsItems]
            simp
          · have hEq : s = tLen := by omega
            refine ⟨(oc.ctx.ap.resolved.scopeItems rCur).drop (sci.syncStages - 1),
              fun it hit => List.mem_of_mem_drop hit, ?_⟩
            rw [List.getElem?_append_right (by simp; omega)]
            simp [tLen, hEq, List.map_drop]
        suffices ∀ (ps : List (List Stmt × Nat)),
            (∀ p ∈ ps, ∃ slice : List ScopeItem,
              (∀ it ∈ slice, it ∈ oc.ctx.ap.resolved.scopeItems rCur) ∧
              p.1 = slice.map (scopeItemFn oc.ctx.al fuel)) →
            RawFlatSeq oc rCur fuel tag?
              ((ps.map fun (stgs, s) =>
                emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs).flatMap flatStmtItem) by
          refine this stages.zipIdx fun p hp => ?_
          obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hp
          have hiS : i < stages.length := by simpa using hi
          rw [List.getElem_zipIdx, Nat.zero_add] at hgi
          obtain ⟨slice, hSlSub, hSlAt⟩ := hPartSlices i hiS
          rw [List.getElem?_eq_getElem hiS, Option.some.injEq] at hSlAt
          exact ⟨slice, hSlSub, (congrArg Prod.fst hgi).symm.trans hSlAt⟩
        intro ps hPs; induction ps with
        | nil => exact .nil
        | cons p rest ihP =>
          rcases p with ⟨stgs, s⟩
          simp only [List.map_cons, List.flatMap_cons]
          refine rawFlatSeq_append ?_ (ihP fun q hq => hPs q (List.mem_cons_of_mem _ hq))
          obtain ⟨slice, hSlSub, rfl⟩ := hPs (stgs, s) List.mem_cons_self
          unfold emitSyncStage; rw [mkBlock_eq_match_flat]
          set wS : Stmt := .check (.intrinsic .semaphoreWait _)
          set sS : Stmt := .check (.intrinsic .semaphoreSignal _)
          have hFlatE : ([wS] ++ slice.map (scopeItemFn oc.ctx.al fuel) ++ [sS]).flatMap flatStmtItem =
              wS :: ((slice.map (scopeItemFn oc.ctx.al fuel)).flatMap flatStmtItem ++ [sS]) := by
            simp [flatStmtItem, wS, sS, List.flatMap_append]
          rw [hFlatE]
          cases hL : (slice.map (scopeItemFn oc.ctx.al fuel)).flatMap flatStmtItem ++ [sS] with
          | nil => have := congrArg List.length hL; simp at this
          | cons a as =>
            simp only [flatStmtItem]; rw [← hL]
            have hWNotSig : notPipeSig oc wS := fun ps stg _ _ h => by
              unfold PipeSemSpec.sigStmt at h; simp [wS] at h
            have hSNotSig : notPipeSig oc sS := fun ps stg hP _ h => by
              obtain ⟨sciR, hSciR, hSemR⟩ := oc.hPipeSemSym ps hP
              have hNeR : rCur ≠ oc.rRoot := hNePipeRoot (by simp [hP])
              have hSciNe : sci ≠ sciR := fun hEq => by
                have h1 : sci.ref = rCur := beq_iff_eq.mp (List.find?_some (p := fun sc : ScopeConcInfo => sc.ref == rCur) hSci)
                have h2 : sciR.ref = oc.rRoot := beq_iff_eq.mp (List.find?_some (p := fun sc : ScopeConcInfo => sc.ref == oc.rRoot) hSciR)
                rw [hEq] at h1; exact hNeR (h1.symm.trans h2)
              have hSemNe : semSym ≠ ps.semSym := fun hEq => by
                have hNd := oc.ctx.hf.semVars_nodup
                have h1 := List.mem_of_find?_eq_some hSci
                have h2 := List.mem_of_find?_eq_some hSciR
                obtain ⟨i1, hi1, hg1⟩ := List.getElem_of_mem h1
                obtain ⟨i2, hi2, hg2⟩ := List.getElem_of_mem h2
                have hNeIdx : i1 ≠ i2 := fun hI => hSciNe (hg1.symm.trans (hI ▸ hg2))
                -- Both `semSym` at `i1` and `ps.semSym` at `i2` appear in `flatMap`, contradicting `Nodup`:
                have hFlat := List.pairwise_flatMap.mp hNd
                have hPair : List.Pairwise (fun x y => ∀ a ∈ (x.semSym?.toList ++ x.semInitVar?.toList),
                    ∀ b ∈ (y.semSym?.toList ++ y.semInitVar?.toList), a ≠ b) oc.ctx.fp.scopeConcs := hFlat.2
                have hMem1 : semSym ∈ sci.semSym?.toList ++ sci.semInitVar?.toList := by simp [hSem]
                have hMem2 : ps.semSym ∈ sciR.semSym?.toList ++ sciR.semInitVar?.toList := by simp [hSemR]
                rcases Nat.lt_or_gt_of_ne hNeIdx with hLt | hGt
                · exact List.pairwise_iff_getElem.mp hPair i1 i2 hi1 hi2 hLt semSym (hg1.symm ▸ hMem1) ps.semSym (hg2.symm ▸ hMem2) hEq
                · exact List.pairwise_iff_getElem.mp hPair i2 i1 hi2 hi1 hGt ps.semSym (hg2.symm ▸ hMem2) semSym (hg1.symm ▸ hMem1) hEq.symm
              unfold PipeSemSpec.sigStmt at h; simp only [sS] at h
              split at h <;> split at h <;> simp [semPtrExpr, Expr.bufferAt] at h <;>
                first | exact hSemNe h.1 | exact hSemNe h.1.1
            refine .cons (tagElem? := none) (fun _ h => by cases h) (.noHeap (by rfl) hWNotSig)
              (rawFlatSeq_append (rawFlatSeq_of_scopeItems hrLt hFuel hTagOk.1 fun it hit => ⟨hSlSub it hit, fun tag ht =>
                Or.inl ⟨hNePipeRoot (by simp [tag.hPipe]), hTagOk.2 tag ht⟩⟩)
                (.cons (tagElem? := none) (fun _ h => by cases h) (.noHeap (by rfl) hSNotSig) .nil))
    · simp only [hS2, ↓reduceIte]
      exact ⟨_, mkBlock_eq_match_flat _, hBase⟩

/-- Mid-declaration states inside a single `emitBufferDecl ctx.al n restBody`. -/
inductive DeclMidKind (oc : OracleLoopCtx) (rCur : LoopRef) (env envRaw : Env)
    (n : BufferNode) (withClone : Stmt) : Stmt → Prop where
  /-- Grown root buffer: `sh` already allocated locally (`≥ N₀`), waiting on
      `.cropBuffer n.sym sh origBox withClone`. -/
  | rootCrop (sh : Var) (shBuf : BufferVal) (origBox : BoxExpr) :
      oc.ctx.al.forest.parentOf? n.sym = none →
      oc.ctx.al.forest.sharedSym? n.sym = some sh →
      oc.ctx.fp.rawBoundsAt rCur n.sym = some origBox →
      origBox = (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds →
      env.lookupBuf sh = some shBuf →
      (∀ id, shBuf.backing = .alloc id → oc.N₀ ≤ id.id) →
      NonBroadcast shBuf → shBuf.rank = n.expr.dims.length → CoordMapInRange shBuf →
      DeclMidKind oc rCur env envRaw n withClone (.cropBuffer n.sym sh origBox withClone)
  /-- Aliased child with temporary view symbol `tmp`: `tmp` holds `baseBuf.sliceBuffer sliceVals`
      or `baseBuf.transpose perm`, waiting on `.cropBuffer n.sym tmp childBox withClone`. -/
  | aliasCrop (p : Var) (tr : AliasTransform) (tmp : Var) (baseBuf tmpBuf : BufferVal) (childBox : BoxExpr) :
      (n.sym, p, tr) ∈ oc.ctx.al.forest.parentOf →
      oc.ctx.al.forest.viewTmpSym? n.sym = some tmp →
      oc.ctx.fp.rawBoundsAt rCur n.sym = some childBox →
      childBox = (oc.ctx.fp.rawBoundsAt n.storeAt n.sym).getD n.allocBounds →
      OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw p baseBuf →
      env.lookupBuf tmp = some tmpBuf →
      ((∃ slices sliceVals, tr.emitKind = .sliceView slices ∧
          (slices.mapM fun s? => match s? with
            | none => (.ok none : Except EvalError (Option Int))
            | some e => (evalPureInt oc.ctx.opEnv.exprFns envRaw e).map some) = .ok sliceVals ∧
          tmpBuf = baseBuf.sliceBuffer sliceVals) ∨
       (∃ perm, tr.emitKind = .transposeView perm false ∧
          tmpBuf = baseBuf.transpose perm)) →
      DeclMidKind oc rCur env envRaw n withClone (.cropBuffer n.sym tmp childBox withClone)
  /-- Final optional `.cloneBuffer u n.sym restBody` after `n.sym` has been bound to `curBuf`
      (and `sh` has `OuterBackingProps` when grown, or `curBuf` itself has `OuterBackingProps` when un-grown). -/
  | uncropped (u : Var) (curBuf : BufferVal) (restBody : Stmt) :
      n.uncroppedSym = some u →
      withClone = .cloneBuffer u n.sym restBody →
      env.lookupBuf n.sym = some curBuf →
      CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false n.sym curBuf →
      (oc.ctx.al.forest.parentOf.any (fun (_, p, _) => p == n.sym) = true →
        match oc.ctx.al.forest.sharedSym? n.sym with
        | some sh => ∃ backBuf, env.lookupBuf sh = some backBuf ∧
            OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym backBuf
        | none => OuterBackingProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw envRaw n.sym curBuf) →
      DeclMidKind oc rCur env envRaw n withClone (.cloneBuffer u n.sym restBody)

/-- Peeling phase inside `emitCopyEdge oc.ctx.al copyOp o sinp padSym?` down to `.copyStmt`. -/
inductive CopyEdgePhase (oc : OracleLoopCtx) (rCur : LoopRef) (env envRaw : Env)
    (sf : SanitizedFunc) (copyOp : Option CopyOpId) (isPadded : Bool)
    (o : FuncOutput) (sinp : SanitizedFuncInput) (idx : Nat) (padSym? : Option Var) :
    Stmt → Prop where
  | atInCrop :
      CopyEdgePhase oc rCur env envRaw sf copyOp isPadded o sinp idx padSym?
        (emitCopyEdge oc.ctx.al copyOp o sinp padSym?)
  | atOutCrop (srcBuf : BufferVal) :
      env.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf →
      OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf →
      (IsMutableRoot oc.ctx sinp.orig.buffer →
        !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
        ∀ cSrc, srcBuf.ContainsCoord cSrc →
          ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
            MathBuf.CoordInOptBox inCropBox cSrc) →
      CopyEdgePhase oc rCur env envRaw sf copyOp isPadded o sinp idx padSym?
        (copyEdgeS2 oc copyOp o sinp padSym?)
  | atOutSlice (srcBuf dstBuf0 dstAC : BufferVal) (outCropBox : List (Option Int × Option Int)) :
      env.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf →
      OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf →
      (IsMutableRoot oc.ctx sinp.orig.buffer →
        !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true →
        ∀ cSrc, srcBuf.ContainsCoord cSrc →
          ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
            MathBuf.CoordInOptBox inCropBox cSrc) →
      CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false o.buffer dstBuf0 →
      env.lookupBuf (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
          then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer) = some dstAC →
      evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok outCropBox →
      (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
          then dstAC = dstBuf0.cropBuffer outCropBox else dstAC = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c) →
      CopyEdgePhase oc rCur env envRaw sf copyOp isPadded o sinp idx padSym?
        (copyEdgeS1 oc copyOp o sinp padSym?)

/-- Peeling phase inside `lowerCopyStmt copyOp src srcX dst dstX pad? nxt`. -/
inductive LowerCopyPhase (copyOp : Option CopyOpId) (srcX : List Expr) (origEnv : Env)
    (origSrcBuf origDstBuf : BufferVal) (origPadBuf? : Option BufferVal) (origDstX : List Var) :
    Stmt → Env → Prop where
  | start {src dst : Var} {dstX : List Var} {pad? : Option Var} {nxt : Nat} {env : Env} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf origPadBuf? srcX origDstX src dst dstX pad? nxt env →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 env
  | afterSrcCloneNone {src dst d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf none srcX origDstX src dst (d0 :: restX) none nxt env →
      origPadBuf? = none →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (.loop d0 Stmt.loopSerial ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩ (some (.const 1))
          (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0) (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)).1))
        (env.set ⟨nxt⟩ (.buf origSrcBuf))
  | afterSrcClonePad {src dst pv d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf origPadBuf? srcX origDstX src dst (d0 :: restX) (some pv) nxt env →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (.cloneBuffer ⟨nxt + 2⟩ pv
          (.loop d0 Stmt.loopSerial ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩ (some (.const 1))
            (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
              (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
                (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1))))
        (env.set ⟨nxt⟩ (.buf origSrcBuf))
  | afterPadClone {src dst pv d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {padBuf : BufferVal} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf origPadBuf? srcX origDstX src dst (d0 :: restX) (some pv) nxt env →
      env.lookupBuf pv = some padBuf →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (.loop d0 Stmt.loopSerial ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩ (some (.const 1))
          (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
            (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
              (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1)))
        ((env.set ⟨nxt⟩ (.buf origSrcBuf)).set ⟨nxt + 2⟩ (.buf padBuf))
  | atLoopBodyNone {src dst d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {x : Int} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf none srcX origDstX src dst (d0 :: restX) none nxt env →
      origPadBuf? = none →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0) (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)).1)
        ((env.set ⟨nxt⟩ (.buf origSrcBuf)).set d0 (.int x))
  | atLoopBodyPad {src dst pv d0 : Var} {restX : List Var} {nxt : Nat} {env : Env} {padBuf : BufferVal} {x : Int} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf origPadBuf? srcX origDstX src dst (d0 :: restX) (some pv) nxt env →
      env.lookupBuf pv = some padBuf →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
          (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
            (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1))
        (((env.set ⟨nxt⟩ (.buf origSrcBuf)).set ⟨nxt + 2⟩ (.buf padBuf)).set d0 (.int x))
  | afterDstSlicePad {src dst pv d0 : Var} {restX : List Var} {nxt : Nat} {env : Env}
      {dstBuf padBuf : BufferVal} {x : Int} :
      LoweredCopySpec origEnv origSrcBuf origDstBuf origPadBuf? srcX origDstX src dst (d0 :: restX) (some pv) nxt env →
      env.lookupBuf dst = some dstBuf →
      CoordMapInRange dstBuf →
      env.lookupBuf pv = some padBuf →
      LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX
        (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
          (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1)
        ((((env.set ⟨nxt⟩ (.buf origSrcBuf)).set ⟨nxt + 2⟩ (.buf padBuf)).set d0 (.int x)).set ⟨nxt + 1⟩ (.buf (dstBuf.sliceDim 0 x)))

/-- Peeling phase for a child loop `c` (`atOrigMin` → `atSync` → `atSyncBlock` → `atLoop`). -/
inductive ChildPrePhase (oc : OracleLoopCtx) (fuelC : Nat) (c : LoopRef)
    (saC : ScopeAnalysis) (sfiC : ScopeFoldInfo) (env envRaw : Env) : Stmt → Prop where
  | atOrigMin :
      ChildPrePhase oc fuelC c saC sfiC env envRaw (childLoopWithOrigMin oc fuelC c saC sfiC)
  | atSync :
      (∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
        evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
        ValRel oc.φ rv rvRaw ∧ env mv = some rv ∧ envRaw mv = some rvRaw) →
      ChildPrePhase oc fuelC c saC sfiC env envRaw (childLoopWithSync oc fuelC c saC sfiC)
  | atSyncBlock (inits : List Stmt) :
      (∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
        evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
        ValRel oc.φ rv rvRaw ∧ env mv = some rv ∧ envRaw mv = some rvRaw) →
      (∀ u ∈ inits, stmtNoHeap u = true ∧ notPipeSig oc u) →
      inits ≠ [] →
      ChildPrePhase oc fuelC c saC sfiC env envRaw (.block (inits ++ [childLoopStmt oc fuelC c saC sfiC]))
  | atLoop :
      (∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
        evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
        ValRel oc.φ rv rvRaw ∧ env mv = some rv ∧ envRaw mv = some rvRaw) →
      ChildPrePhase oc fuelC c saC sfiC env envRaw (childLoopStmt oc fuelC c saC sfiC)

/-- Top-level execution specification for a worker statement `stmt` running in `env`.
    `tag? = some tag` iff executing strictly inside Mode-2 pipeline stage `tag.s` (so `phase w = 2 * tag.s + 1`). -/
inductive ExecStmtSpec (oc : OracleLoopCtx) (envRawRoot : Env) :
    Option (StageTag oc) → Stmt → Env → Prop where
  | noHeap {tag? stmt env} :
      stmtNoHeap stmt = true →
      ExecStmtSpec oc envRawRoot tag? stmt env
  | dead {tag? stmt env} :
      DeadStmt oc.ctx.opEnv stmt env →
      ExecStmtSpec oc envRawRoot tag? stmt env
  | loopCrops {tag? rCur fuel sa sfi env envRaw loc remCrops rawS s1 nxt}
      (isTopPipe : Bool) :
      oc.ctx.ap.findScope? rCur = some sa →
      oc.ctx.fp.findScopeFold? rCur = some sfi →
      remCrops <:+ oc.ctx.ap.resolved.loopCrops rCur →
      (isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
          s1 = rawS) →
      (isTopPipe = false →
        (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
        StageTagOk oc rCur tag?) →
      rawS = remCrops.foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops oc.ctx.al rCur
          ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) →
      SameOuterStmt loc rawS s1 →
      stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc remCrops (loopCropNodes oc.ctx.ap rCur)
        (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1) →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env
  | emitLoopCrops {tag? rCur fuel sa sfi env envRaw loc remEmit rawS s1 nxt}
      (isTopPipe : Bool) :
      oc.ctx.ap.findScope? rCur = some sa →
      oc.ctx.fp.findScopeFold? rCur = some sfi →
      remEmit <:+ loopCropNodes oc.ctx.ap rCur →
      (isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
          s1 = rawS) →
      (isTopPipe = false →
        (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
        StageTagOk oc rCur tag?) →
      rawS = remEmit.foldr (fun n acc => if oc.ctx.al.isExtReadOnlyRoot n.sym then acc
        else match oc.ctx.fp.curBoundsAt rCur n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
        ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) →
      SameOuterStmt loc rawS s1 →
      stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] remEmit
        (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1) →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env
  | ownedDecls {tag? rCur fuel sa sfi env envRaw loc remOwned rawS s1 nxt}
      (isTopPipe : Bool) :
      oc.ctx.ap.findScope? rCur = some sa →
      oc.ctx.fp.findScopeFold? rCur = some sfi →
      remOwned <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur) →
      (isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
          s1 = rawS) →
      (isTopPipe = false →
        (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
        StageTagOk oc rCur tag?) →
      rawS = remOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi) →
      SameOuterStmt loc rawS s1 →
      stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] remOwned (stmtMentionsVar · s1) →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env
  | declMid {tag? rCur fuel sa sfi env envRaw loc n restOwned withClone rawMid s1 nxt}
      (isTopPipe : Bool) :
      oc.ctx.ap.findScope? rCur = some sa →
      oc.ctx.fp.findScopeFold? rCur = some sfi →
      (n :: restOwned) <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur) →
      (isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
          s1 = rawMid) →
      (isTopPipe = false →
        (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
        StageTagOk oc rCur tag?) →
      withClone = (match n.uncroppedSym with
        | some u => .cloneBuffer u n.sym (restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
        | none => restOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) →
      DeclMidKind oc rCur env envRaw n withClone rawMid →
      SameOuterStmt loc rawMid s1 →
      stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] (n :: restOwned) (stmtMentionsVar · s1) →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env
  | pipeBlock {ps env envRaw} :
      oc.pipe? = some ps →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      ScopeEnvInv oc envRawRoot oc.rRoot oc.fuelRoot env envRaw (fun _ => none) [] [] []
        (stmtMentionsVar · (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot)) →
      ExecStmtSpec oc envRawRoot none (.block (ps.stagesFrom 0)) env
  | pipeWait {ps s env} :
      oc.pipe? = some ps → s < ps.S →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      ExecStmtSpec oc envRawRoot none (ps.waitStmt s) env
  | pipeSig {ps s env} :
      oc.pipe? = some ps → s < ps.S →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      ExecStmtSpec oc envRawRoot none (ps.sigStmt s) env
  | itemsBlock {tag? rCur fuel env envRaw loc rawStmts s1s nxt} :
      RawFlatSeq oc rCur fuel tag? rawStmts →
      SameOuterStmtList loc rawStmts s1s →
      stmtListMaxVarId s1s < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtListMentionsVar · s1s) →
      ExecStmtSpec oc envRawRoot tag? (.block (implementCopiesListAux s1s nxt).1) env
  | childPre {tag? rCur fuel fuelC c saC sfiC env envRaw loc rawS s1 nxt} :
      fuel = fuelC + 1 →
      .childLoop c ∈ oc.ctx.ap.resolved.scopeItems rCur →
      1 ≤ c → c < oc.ctx.spec.loops.size →
      oc.ctx.spec.loops.parentOf c = rCur →
      oc.ctx.ap.findScope? c = some saC →
      oc.ctx.fp.findScopeFold? c = some sfiC →
      (∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv) →
      StageTagOk oc c tag? →
      ChildPrePhase oc fuelC c saC sfiC env envRaw rawS →
      SameOuterStmt loc rawS s1 →
      stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1) →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env
  | call {tag? rCur fuel sf opId scalars attrs env envRaw loc} :
      sf ∈ oc.ctx.ap.sanFuncs →
      oc.ctx.ap.resolved.computeAt sf.orig.id = rCur →
      sf.orig.kind = .call opId scalars attrs →
      StageTagFuncOk oc rCur tag? sf.orig.id →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] []
        (stmtMentionsVar · (.callStmt opId
          (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sf.orig.outputs.map (·.buffer))
          (sf.scalarVars.map fun (v, _) => Expr.var v) attrs)) →
      ExecStmtSpec oc envRawRoot tag?
        (.callStmt opId
          (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sf.orig.outputs.map (·.buffer))
          (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) env
  | copyEdge {tag? rCur fuel sf copyOp isPadded o sinp idx padSym? env envRaw loc rawS nxt} :
      sf ∈ oc.ctx.ap.sanFuncs →
      oc.ctx.ap.resolved.computeAt sf.orig.id = rCur →
      sf.orig.kind = .copy copyOp isPadded →
      sf.orig.outputs = [o] →
      sf.inputs[idx]? = some sinp →
      (isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none) →
      (isPadded = true → idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ padSym? = some padInp.orig.buffer) →
      StageTagFuncOk oc rCur tag? sf.orig.id →
      CopyEdgePhase oc rCur env envRaw sf copyOp isPadded o sinp idx padSym? rawS →
      stmtMaxVarId rawS < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · rawS) →
      ExecStmtSpec oc envRawRoot tag? (implementCopiesAux rawS nxt).1 env
  | lowerCopy {tag? rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf? stmt env}
      (cm : CopyEdgeMeta oc envRawRoot rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf?) :
      StageTagFuncOk oc rCur tag? cm.sf.orig.id →
      LowerCopyPhase cm.copyOp (cm.sinp.bounds.map fun iv => iv.min.getD (.const 0))
        origEnv origSrcBuf origDstBuf origPadBuf? cm.o.dims stmt env →
      ExecStmtSpec oc envRawRoot tag? stmt env

/-- Continuation-frame invariant parameterized by the worker's current optional Mode-2 phase.
    Cleanup frames (`restoreEnv`, `freeOnExit`, `joinLoop`, `joinAsync`) are unconditionally `True`. -/
inductive KontFrameOuterOk (oc : OracleLoopCtx) (envRawRoot : Env) (phaseW? : Option Nat) :
    KontFrame → Prop where
  | cleanup {f : KontFrame} :
      ((∃ e, f = .restoreEnv e) ∨ (∃ id e, f = .freeOnExit id e) ∨
       (∃ ch e, f = .joinLoop ch e) ∨ (∃ t e, f = .joinAsync t e)) →
      KontFrameOuterOk oc envRawRoot phaseW? f
  | seqNoHeap {stmts env} :
      stmts.all stmtNoHeap = true →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq stmts env)
  | seqDead {x rest env} :
      DeadStmt oc.ctx.opEnv x env →
      notPipeSig oc x →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq (x :: rest) env)
  | seqItems {tag? : Option (StageTag oc)} {rCur fuel env envRaw loc rawStmts s1s nxt} :
      (∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1)) →
      RawFlatSeq oc rCur fuel tag? rawStmts →
      SameOuterStmtList loc rawStmts s1s →
      stmtListMaxVarId s1s < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtListMentionsVar · s1s) →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq (implementCopiesListAux s1s nxt).1 env)
  | seqSyncInitTail {tag? : Option (StageTag oc)} {rCur fuel fuelC c saC sfiC env envRaw loc initOpt rawLoop s1Loop nxtLoop} :
      (∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1)) →
      (∀ u ∈ initOpt, stmtNoHeap u = true ∧ notPipeSig oc u) →
      fuel = fuelC + 1 →
      .childLoop c ∈ oc.ctx.ap.resolved.scopeItems rCur →
      1 ≤ c → c < oc.ctx.spec.loops.size →
      oc.ctx.spec.loops.parentOf c = rCur →
      oc.ctx.ap.findScope? c = some saC →
      oc.ctx.fp.findScopeFold? c = some sfiC →
      (∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv) →
      StageTagOk oc c tag? →
      ChildPrePhase oc fuelC c saC sfiC env envRaw rawLoop →
      SameOuterStmt loc rawLoop s1Loop →
      stmtMaxVarId s1Loop < nxtLoop →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1Loop) →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq (initOpt ++ [(implementCopiesAux s1Loop nxtLoop).1]) env)
  | seqPipeStages {ps s env envRaw} :
      oc.pipe? = some ps → s ≤ ps.S →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      ScopeEnvInv oc envRawRoot oc.rRoot oc.fuelRoot env envRaw (fun _ => none) [] [] []
        (stmtMentionsVar · (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot)) →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq (ps.stagesFrom s) env)
  | seqPipeAfterWait {ps s env envRaw} :
      oc.pipe? = some ps → s < ps.S →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      ScopeEnvInv oc envRawRoot oc.rRoot oc.fuelRoot env envRaw (fun _ => none) [] [] []
        (stmtMentionsVar · (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot)) →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env)
  | seqPipeInStage {ps s env envRaw rawStage nxtStage} {tag : StageTag oc} :
      oc.pipe? = some ps → s < ps.S →
      tag.ps = ps → tag.s = s →
      phaseW? = some (2 * s + 1) →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      RawFlatSeq oc oc.rRoot oc.fuelRoot (some tag) rawStage →
      stmtListMaxVarId rawStage < nxtStage →
      (∀ v, stmtListMentionsVar v rawStage = true →
        stmtMentionsVar v (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot) = true) →
      ScopeEnvInv oc envRawRoot oc.rRoot oc.fuelRoot env envRaw (fun _ => none) [] [] []
        (stmtMentionsVar · (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot)) →
      KontFrameOuterOk oc envRawRoot phaseW?
        (.seq ((implementCopiesListAux rawStage nxtStage).1 ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env)
  | seqPipeAtSig {ps s env envRaw} :
      oc.pipe? = some ps → s < ps.S →
      phaseW? = some (2 * s + 1) →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) →
      ScopeEnvInv oc envRawRoot oc.rRoot oc.fuelRoot env envRaw (fun _ => none) [] [] []
        (stmtMentionsVar · (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot)) →
      KontFrameOuterOk oc envRawRoot phaseW? (.seq (ps.sigStmt s :: ps.stagesFrom (s + 1)) env)
  | loopNextNoHeap {sym iters body env} :
      stmtNoHeap body = true →
      KontFrameOuterOk oc envRawRoot phaseW? (.loopNext sym iters body env)
  | loopNextSpec {tag? : Option (StageTag oc)} {sym iters body env} :
      (∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1)) →
      (∀ x ∈ iters, ExecStmtSpec oc envRawRoot tag? body (env.set sym (.int x))) →
      KontFrameOuterOk oc envRawRoot phaseW? (.loopNext sym iters body env)

/-- A continuation frame whose `KontFrameOuterOk` does not depend on `phaseW?` (i.e., outside any Mode-2 stage). -/
def KontFramePhaseIndep (oc : OracleLoopCtx) (envRawRoot : Env) (f : KontFrame) : Prop :=
  ∀ ph?, KontFrameOuterOk oc envRawRoot ph? f

theorem kontFrameOuterOk_of_phaseIndep {oc : OracleLoopCtx} {envRawRoot : Env} {ph? : Option Nat} {f : KontFrame}
    (h : KontFramePhaseIndep oc envRawRoot f) : KontFrameOuterOk oc envRawRoot ph? f := h ph?

/-- Any `KontFrameOuterOk` holding at an even phase `2 * s` is automatically `KontFramePhaseIndep`! -/
theorem kontFrameOuterOk_even_phaseIndep {oc : OracleLoopCtx} {envRawRoot : Env} {s : Nat} {f : KontFrame}
    (h : KontFrameOuterOk oc envRawRoot (some (2 * s)) f) : KontFramePhaseIndep oc envRawRoot f := by
  intro ph?
  cases h with
  | cleanup hC => exact .cleanup hC
  | seqNoHeap hNH => exact .seqNoHeap hNH
  | seqDead hD hNS => exact .seqDead hD hNS
  | seqItems hPh hR hSO hN hS =>
    exact .seqItems (fun tag ht => by have := hPh tag ht; injection this with hEq; omega) hR hSO hN hS
  | seqSyncInitTail hPh hI hF hM h1 hL hP hSa hSf hSt hT hC hSO hN hS =>
    exact .seqSyncInitTail (fun tag ht => by have := hPh tag ht; injection this with hEq; omega)
      hI hF hM h1 hL hP hSa hSf hSt hT hC hSO hN hS
  | seqPipeStages hP hS hL hSc => exact .seqPipeStages hP hS hL hSc
  | seqPipeAfterWait hP hS hL hSc => exact .seqPipeAfterWait hP hS hL hSc
  | seqPipeInStage _ _ _ _ hPh _ _ _ _ _ => injection hPh with hEq; omega
  | seqPipeAtSig _ _ hPh _ _ => injection hPh with hEq; omega
  | loopNextNoHeap hNH => exact .loopNextNoHeap hNH
  | loopNextSpec hPh hAll =>
    exact .loopNextSpec (fun tag ht => by have := hPh tag ht; injection this with hEq; omega) hAll

/-- Per-task outer invariant bundling `ExecStmtSpec`, Mode-2 phase coupling, and `KontFrameOuterOk`. -/
def TaskOuterInv (oc : OracleLoopCtx) (envRawRoot : Env) (phaseW? : Option Nat) : TaskStatus → Prop
  | .running stmt env k =>
      DeadStmt oc.ctx.opEnv stmt env ∨
      ((∃ tag?, (∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1)) ∧
          ExecStmtSpec oc envRawRoot tag? stmt env) ∧
        (∀ f ∈ k, KontFrameOuterOk oc envRawRoot phaseW? f) ∧
        -- When running `pipeSig s` with continuation `.seq (ps.stagesFrom (s + 1)) envBody :: kWrap`,
        -- the head `.seq` frame is phase-independent (and `WorkerRootPhase.atSig` gives `OnlyCleanupKont kWrap`).
        (∀ ps s envBody kWrap, oc.pipe? = some ps → s < ps.S → stmt = ps.sigStmt s →
          k = .seq (ps.stagesFrom (s + 1)) envBody :: kWrap →
          KontFramePhaseIndep oc envRawRoot (.seq (ps.stagesFrom (s + 1)) envBody)))
  | .returnOk k => ∀ f ∈ k, KontFrameOuterOk oc envRawRoot phaseW? f
  | .unwindFail _ _ => False
  | .done _ => True

/-- Whole-state outer invariant across all worker tasks `j ≥ 1`. -/
def WorkerOuterTaskInv (oc : OracleLoopCtx) (envRawOf : Nat → Env)
    (owner : TaskId → Nat) (phase? : Option (Nat → Nat)) (cs : ConcState) : Prop :=
  ∀ j ts, 1 ≤ j → cs.tasks[j]? = some ts →
    TaskOuterInv oc (envRawOf (owner ⟨j⟩)) (phase?.map fun ph => ph (owner ⟨j⟩)) ts

end Slinky.Builder

