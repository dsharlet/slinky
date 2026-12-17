/-
Soundness-only refinement (RefinesSound), canonical spec env, EvalStmtValid, HeapRel, and EnvRel.
-/

module

public import Slinky.Builder.InPlace.Defs
public import Slinky.Builder.Tactics

@[expose] public section

namespace Slinky.Builder

/-! ### Section 2: Soundness-Only Refinement (`RefinesSound`), Canonical Spec Environment (`rtEnvSpec`) & `EvalStmtValid` -/

/-- Soundness half of `RuntimeOpEnv.Refines` (omitting `CallbackTotalOnValid`). -/
structure RefinesSound (rtEnv : RuntimeOpEnv) (opEnv : OpEnv) (spec : PipelineSpec) : Prop where
  exprFns_eq : rtEnv.exprFns = opEnv.exprFns
  ops_refine :
    ∀ f ∈ spec.funcs, ∀ opId scalarExprs attrs, f.kind = .call opId scalarExprs attrs →
      ∃ (opSpec : OpSpec) (cb : RuntimeCallback),
        opEnv.ops opId = some opSpec ∧ rtEnv.ops opId = some cb ∧ CallbackMatchesSpec cb opSpec ∧
        (∀ (ρ : Env) (scalars : List Int),
          scalarExprs.mapM (evalPureInt opEnv.exprFns ρ) = .ok scalars →
          RespectsBounds opEnv.exprFns opSpec f ρ scalars) ∧
        (∀ minRank, attrs.minRank = some minRank → ShiftInvariantAbove minRank opSpec)

theorem refinesSound_of_refines {rtEnv : RuntimeOpEnv} {opEnv : OpEnv} {spec : PipelineSpec}
    (h : rtEnv.Refines opEnv spec) : RefinesSound rtEnv opEnv spec where
  exprFns_eq := h.exprFns_eq
  ops_refine f hf opId se attrs hk :=
    let ⟨os, cb, h1, h2, h3, _, h5, h6⟩ := h.ops_refine f hf opId se attrs hk
    ⟨os, cb, h1, h2, h3, h5, h6⟩

/-- Postcondition of `CallbackMatchesSpec` packaged as a single `Prop`. -/
def CallbackPost (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h h' : Heap) : Prop :=
  (∀ (j : Nat) (ob : BufferVal), outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
    ∀ c : Coord, ob.ContainsCoord c → h'.readBuf ob c = opSpec scalars (inBufs.map (readMathBuf h)) j c) ∧
  (∀ (ob : BufferVal) (id : AllocId) (a : Alloc), ob ∈ outBufs → ob.backing = .alloc id → h.get? id = some a →
    ∃ a' : Alloc, h'.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
      a'.storage = a.storage ∧ a'.alive = a.alive ∧
      ∀ key : Coord, ¬ CellInWrittenRegion outBufs id a.dims key → a'.cells key = a.cells key) ∧
  Heap.SameOutside (outBufs.filterMap BufferVal.allocId?) h h'

/-- Deterministic cell-update operator applying `opSpec` over every written cell of `outBufs`. -/
noncomputable def applySpecWrites (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h : Heap) : Heap :=
  let inMath := inBufs.map (readMathBuf h)
  ⟨(h.allocs.zipIdx).map fun (a, idx) =>
    if a.alive then
      let id : AllocId := ⟨idx⟩
      { a with cells := fun key =>
          letI := Classical.propDecidable
          if hw : ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord, outBufs[j]? = some ob ∧
              ob.backing = .alloc id ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
              foldCoord a.dims (ob.toAllocCoord c) = key then
            opSpec scalars inMath hw.choose hw.choose_spec.choose_spec.choose else a.cells key }
    else a⟩

/-- Canonical `AllocId`-invariant runtime callback induced by `opSpec`. -/
noncomputable def cbSpec (opSpec : OpSpec) : RuntimeCallback := fun inBufs outBufs scalars h =>
  letI := Classical.propDecidable
  let h' := applySpecWrites opSpec inBufs outBufs scalars h
  if CallbackPost opSpec inBufs outBufs scalars h h' then .ok h' else .error (-1)

/-- Canonical specification `RuntimeOpEnv` used as the soundness target of `aliasInPlace`. -/
noncomputable def rtEnvSpec (opEnv : OpEnv) : RuntimeOpEnv :=
  { exprFns := opEnv.exprFns, ops := fun opId => (opEnv.ops opId).map cbSpec }

theorem cbSpec_matchesSpec (opSpec : OpSpec) : CallbackMatchesSpec (cbSpec opSpec) opSpec := by
  intro _ _ _ _ _ hOk; simp only [cbSpec] at hOk
  split at hOk <;> [exact (Except.ok.inj hOk ▸ ‹_›); cases hOk]

theorem rtEnvSpec_refinesSound {rtEnv : RuntimeOpEnv} {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound rtEnv opEnv spec) : RefinesSound (rtEnvSpec opEnv) opEnv spec where
  exprFns_eq := rfl
  ops_refine f hf opId se attrs hk := by
    obtain ⟨os, _, hOp, _, _, hBnd, hSh⟩ := hRef.ops_refine f hf opId se attrs hk
    exact ⟨os, cbSpec os, hOp, by simp only [rtEnvSpec, hOp, Option.map_some], cbSpec_matchesSpec os, hBnd, hSh⟩

theorem applySpecWrites_length (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h : Heap) :
    (applySpecWrites opSpec inBufs outBufs scalars h).allocs.length = h.allocs.length := by
  simp only [applySpecWrites, List.length_map, List.length_zipIdx]

theorem applySpecWrites_get? (opSpec : OpSpec) (inBufs outBufs : List BufferVal)
    (scalars : List Int) (h : Heap) (id : AllocId) :
    (applySpecWrites opSpec inBufs outBufs scalars h).get? id =
      (h.get? id).map fun a =>
        if a.alive then
          { a with cells := fun key =>
              letI := Classical.propDecidable
              if hw : ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord, outBufs[j]? = some ob ∧
                  ob.backing = .alloc id ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
                  foldCoord a.dims (ob.toAllocCoord c) = key then
                opSpec scalars (inBufs.map (readMathBuf h)) hw.choose hw.choose_spec.choose_spec.choose else a.cells key }
        else a := by
  unfold applySpecWrites Heap.get?; simp only [List.getElem?_map, List.getElem?_zipIdx]
  cases h.allocs[id.id]? <;> simp only [Option.map_none, Option.map_some, Nat.zero_add]

/- Validated big-step evaluation relation carrying `ValidCallArgs` and `opSpec` definedness. -/
mutual
inductive EvalStmtValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → Stmt → EvalOutcome → Prop where
  | nop (env : Env) (st : RuntimeState) : EvalStmtValid opEnv spec rtEnv env st .nop (.ok st)
  | call_ok {env st st₁ opId inSyms outSyms scalarExprs attrs inBufs outBufs scalars cb h'} :
      lookupBuffers env inSyms = .ok inBufs → lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList rtEnv.exprFns (fun _ => true) env st scalarExprs = .ok (scalars, st₁) →
      rtEnv.ops opId = some cb → cb inBufs outBufs scalars st₁.heap = .ok h' →
      (∃ f ∈ spec.funcs, ∃ se opSpec, f.kind = .call opId se attrs ∧ opEnv.ops opId = some opSpec ∧
        ValidCallArgs f attrs inBufs outBufs st₁.heap ∧
        (∀ (j : Nat) (ob : BufferVal), outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
          ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufs.map (readMathBuf st₁.heap)) j c).isSome)) →
      EvalStmtValid opEnv spec rtEnv env st (.callStmt opId inSyms outSyms scalarExprs attrs) (.ok { st₁ with heap := h' })
  | copy_ok {env st st' copyOpId src dst srcX dstX pad? srcBuf dstBuf padBuf?} :
      env.lookupBuf src = some srcBuf → env.lookupBuf dst = some dstBuf →
      (match pad? with | none => padBuf? = none | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) →
      execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf dstX padBuf? = .ok st' →
      EvalStmtValid opEnv spec rtEnv env st (.copyStmt copyOpId src srcX dst dstX pad?) (.ok st')
  | let_stmt {env env₁ st st₁ lets body isClosure isConst maxSym out} :
      evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env₁, st₁) →
      EvalStmtValid opEnv spec rtEnv (applyLetEnv lets env₁ isClosure) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.letStmt lets body isClosure isConst maxSym) out
  | block {env st stmts out} :
      EvalStmtsValid opEnv spec rtEnv env st stmts out → EvalStmtValid opEnv spec rtEnv env st (.block stmts) out
  | loop {env st st₁ st₂ st₃ sym maxWorkers bounds stepE? body mw step iv iters out} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st maxWorkers = .ok (mw, st₁) →
      evalIntervalExpr rtEnv.exprFns (fun _ => true) env st₁ bounds = .ok (iv, st₂) →
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st₂ stepE? 1 = .ok (step, st₃) →
      loopIters iv step = some iters → EvalLoopItersValid opEnv spec rtEnv env st₃ sym body iters out →
      EvalStmtValid opEnv spec rtEnv env st (.loop sym maxWorkers bounds stepE? body) out
  | allocate_ok {env st st₁ st₂ sym storage elemSizeE dimExprs body elemSize rawDims id buf hAlloc out} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE = .ok (elemSize, st₁) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs 1 DimVal.unfolded = .ok (rawDims, st₂) →
      elemSize ≥ 0 → (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      st₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf buf)) { st₂ with heap := hAlloc } body out →
      EvalStmtValid opEnv spec rtEnv env st (.allocate sym storage elemSizeE dimExprs body) (out.freeOnExit id)
  | makeBuffer_ok {env st st₁ st₂ st₃ sym baseE? elemSizeE? dimExprs body elemSize baseVal? rawDims buf out} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE? 0 = .ok (elemSize, st₁) →
      (match baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st₁ be = .ok (bv, st₂) ∧ baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs 1 DimVal.unfolded = .ok (rawDims, st₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf → buf.validate = true →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf buf)) st₃ body out →
      EvalStmtValid opEnv spec rtEnv env st (.makeBuffer sym baseE? elemSizeE? dimExprs body) out
  | cloneBuffer {env st sym src body srcBuf out} : env.lookupBuf src = some srcBuf →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf srcBuf.clone)) st body out →
      EvalStmtValid opEnv spec rtEnv env st (.cloneBuffer sym src body) out
  | cropBuffer {env st st₁ sym src bounds body srcBuf evalBounds out} : env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds = .ok (evalBounds, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.cropBuffer sym src bounds body) out
  | cropDim {env st st₁ sym src dim bounds body srcBuf iv out} : env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) env st bounds (srcBuf.dim dim).bounds = .ok (iv, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.cropDim sym src dim bounds body) out
  | sliceBuffer {env st st₁ sym src atCoords body srcBuf vals out} : env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atCoords = .ok (vals, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.sliceBuffer vals))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.sliceBuffer sym src atCoords body) out
  | sliceDim {env st st₁ sym src dim atCoord body srcBuf atVal out} : env.lookupBuf src = some srcBuf →
      evalIntExpr rtEnv.exprFns (fun _ => true) env st atCoord = .ok (atVal, st₁) →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.sliceDim dim atVal))) st₁ body out →
      EvalStmtValid opEnv spec rtEnv env st (.sliceDim sym src dim atCoord body) out
  | transpose {env st sym src dims body srcBuf out} : env.lookupBuf src = some srcBuf →
      EvalStmtValid opEnv spec rtEnv (env.set sym (.buf (srcBuf.transpose dims))) st body out →
      EvalStmtValid opEnv spec rtEnv env st (.transpose sym src dims body) out
  | check_ok {env st st₁ cond v} :
      evalExpr rtEnv.exprFns (fun _ => true) env st cond = .ok (v, st₁) → v.isTruthy = true →
      EvalStmtValid opEnv spec rtEnv env st (.check cond) (.ok st₁)

inductive EvalStmtsValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → List Stmt → EvalOutcome → Prop where
  | nil (env : Env) (st : RuntimeState) : EvalStmtsValid opEnv spec rtEnv env st [] (.ok st)
  | cons_ok {env st st₁ s rest out} :
      EvalStmtValid opEnv spec rtEnv env st s (.ok st₁) → EvalStmtsValid opEnv spec rtEnv env st₁ rest out →
      EvalStmtsValid opEnv spec rtEnv env st (s :: rest) out

inductive EvalLoopItersValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → Var → Stmt → List Int → EvalOutcome → Prop where
  | nil (env : Env) (st : RuntimeState) (sym : Var) (body : Stmt) :
      EvalLoopItersValid opEnv spec rtEnv env st sym body [] (.ok st)
  | cons_ok {env st st₁ sym body i rest out} :
      EvalStmtValid opEnv spec rtEnv (env.set sym (.int i)) st body (.ok st₁) →
      EvalLoopItersValid opEnv spec rtEnv env st₁ sym body rest out →
      EvalLoopItersValid opEnv spec rtEnv env st sym body (i :: rest) out
end

section
variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
mutual
theorem EvalStmtValid.toEvalStmt {env : Env} {st : RuntimeState} {s : Stmt} {out : EvalOutcome} :
    EvalStmtValid opEnv spec rtEnv env st s out → EvalStmt rtEnv env st s out
  | .nop env st => .nop env st
  | .call_ok h1 h2 h3 h4 h5 _ => .call_ok h1 h2 h3 h4 h5
  | .copy_ok h1 h2 h3 h4 => .copy_ok h1 h2 h3 h4
  | .let_stmt h1 h2 => .let_stmt h1 h2.toEvalStmt
  | .block h => .block h.toEvalStmts
  | .loop h1 h2 h3 h4 h5 => .loop h1 h2 h3 h4 h5.toEvalLoopIters
  | .allocate_ok h1 h2 h3 h4 h5 h6 => .allocate_ok h1 h2 h3 h4 h5 h6.toEvalStmt
  | .makeBuffer_ok h1 h2 h3 h4 h5 h6 => .makeBuffer_ok h1 h2 h3 h4 h5 h6.toEvalStmt
  | .cloneBuffer h1 h2 => .cloneBuffer h1 h2.toEvalStmt
  | .cropBuffer h1 h2 h3 => .cropBuffer h1 h2 h3.toEvalStmt
  | .cropDim h1 h2 h3 => .cropDim h1 h2 h3.toEvalStmt
  | .sliceBuffer h1 h2 h3 => .sliceBuffer h1 h2 h3.toEvalStmt
  | .sliceDim h1 h2 h3 => .sliceDim h1 h2 h3.toEvalStmt
  | .transpose h1 h2 => .transpose h1 h2.toEvalStmt
  | .check_ok h1 h2 => .check_pass h1 h2

theorem EvalStmtsValid.toEvalStmts {env : Env} {st : RuntimeState} {ss : List Stmt} {out : EvalOutcome} :
    EvalStmtsValid opEnv spec rtEnv env st ss out → EvalStmts rtEnv env st ss out
  | .nil env st => .nil env st
  | .cons_ok h1 h2 => .cons_ok h1.toEvalStmt h2.toEvalStmts

theorem EvalLoopItersValid.toEvalLoopIters {env : Env} {st : RuntimeState} {sym : Var} {body : Stmt}
    {iters : List Int} {out : EvalOutcome} :
    EvalLoopItersValid opEnv spec rtEnv env st sym body iters out → EvalLoopIters rtEnv env st sym body iters out
  | .nil env st sym body => .nil env st sym body
  | .cons_ok h1 h2 => .cons_ok h1.toEvalStmt h2.toEvalLoopIters
end
end

/-! ### Section 3: Injective `AllocId`-Renaming Bisimulation & Lockstep Transport -/

/-- Allocation metadata compatibility: identical metadata/liveness, and either identical `dims`
    or same-rank unfolded non-broadcast `dims`. -/
def AllocCompat (aOpt aOrig : Alloc) : Prop :=
  aOpt.elemSize = aOrig.elemSize ∧ aOpt.storage = aOrig.storage ∧ aOpt.alive = aOrig.alive ∧
  (aOpt.dims = aOrig.dims ∨ (aOpt.dims.length = aOrig.dims.length ∧
    (∀ d ∈ aOpt.dims, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) ∧
    (∀ d ∈ aOrig.dims, d.stride ≠ 0 ∧ d.foldFactor ≤ 0)))

theorem allocCompat_refl (a : Alloc) : AllocCompat a a := ⟨rfl, rfl, rfl, Or.inl rfl⟩

theorem allocCompat_foldCoord_eq {aOpt aOrig : Alloc} (h : AllocCompat aOpt aOrig) (c : Coord) :
    foldCoord aOpt.dims c = foldCoord aOrig.dims c := by
  rcases h.2.2.2 with hEq | ⟨hLen, hOpt, hOrig⟩
  · rw [hEq]
  · apply List.ext_getElem?; intro d
    simp only [foldCoord, List.getElem?_map, List.getElem?_zipIdx]
    by_cases hd : d < aOpt.dims.length
    · have hd' : d < aOrig.dims.length := hLen ▸ hd
      have ⟨hs1, hf1⟩ := hOpt _ (List.getElem_mem hd); have ⟨hs2, hf2⟩ := hOrig _ (List.getElem_mem hd')
      simp [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem hd', DimVal.slotCoord,
        hs1, hs2, Int.not_lt.mpr hf1, Int.not_lt.mpr hf2]
    · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]

/-- Backing correspondence induced by injective partial map `φ : AllocId → Option AllocId`. -/
def BackingRel (φ : AllocId → Option AllocId) : BufBacking → BufBacking → Prop
  | .none, .none => True | .const c₁, .const c₂ => c₁ = c₂
  | .alloc id₁, .alloc id₂ => φ id₁ = some id₂ | _, _ => False

def BufRel (φ : AllocId → Option AllocId) (bOpt bOrig : BufferVal) : Prop :=
  bOpt.elemSize = bOrig.elemSize ∧ bOpt.dims = bOrig.dims ∧
  bOpt.coordMap = bOrig.coordMap ∧ BackingRel φ bOpt.backing bOrig.backing

def ValRel (φ : AllocId → Option AllocId) : RuntimeVal → RuntimeVal → Prop
  | .int x, .int y => x = y | .task t₁, .task t₂ => t₁ = t₂
  | .ptr p₁, .ptr p₂ => match p₁, p₂ with
    | none, none => True | some q₁, some q₂ => q₁.coord = q₂.coord ∧ BackingRel φ q₁.backing q₂.backing | _, _ => False
  | .buf b₁, .buf b₂ => BufRel φ b₁ b₂ | _, _ => False

def ValHasAllocId (id : AllocId) : RuntimeVal → Prop
  | .ptr (some p) => p.backing = .alloc id | .buf b => b.backing = .alloc id | _ => False

/-- Every coordinate inside `b.ContainsCoord` maps to a storage key covered by `mask id`. -/
def BufMaskOk (mask : AllocId → Coord → Prop) (hOpt : Heap) (b : BufferVal) : Prop :=
  ∀ id a, b.backing = .alloc id → hOpt.get? id = some a →
    ∀ c, b.ContainsCoord c → mask id (foldCoord a.dims (b.toAllocCoord c))

/-- Heap bisimulation invariant linking `hOpt` and `hOrig` under partial bijection `φ` and `mask`. -/
structure HeapRel (n₀ : Nat) (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (hOpt hOrig : Heap) : Prop where
  n0_le_opt : n₀ ≤ hOpt.allocs.length
  n0_le_orig : n₀ ≤ hOrig.allocs.length
  init_fixed : ∀ id : AllocId, id.id < n₀ → φ id = some id ∧ (∀ k, mask id k) ∧ hOpt.get? id = hOrig.get? id
  dom_lt : ∀ idOpt idOrig, φ idOpt = some idOrig → idOpt.id < hOpt.allocs.length ∧ idOrig.id < hOrig.allocs.length
  inj : ∀ id₁ id₂ idOrig, φ id₁ = some idOrig → φ id₂ = some idOrig → id₁ = id₂
  mask_fresh : ∀ id : AllocId, hOpt.allocs.length ≤ id.id → ∀ k, mask id k
  alloc_rel : ∀ idOpt idOrig aOpt aOrig,
    φ idOpt = some idOrig → hOpt.get? idOpt = some aOpt → hOrig.get? idOrig = some aOrig →
    AllocCompat aOpt aOrig ∧ (aOpt.alive = true → ∀ k, mask idOpt k → aOpt.cells k = aOrig.cells k)

/-- RuntimeState bisimulation: heaps satisfy `HeapRel`, non-heap state fields match identically. -/
def StateRel (n₀ : Nat) (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (stOpt stOrig : RuntimeState) : Prop :=
  HeapRel n₀ φ mask stOpt.heap stOrig.heap ∧
  stOpt.sems = stOrig.sems ∧ stOpt.trace = stOrig.trace ∧ stOpt.nextTraceToken = stOrig.nextTraceToken

/-- Environment bisimulation invariant: pointwise `ValRel`, `BufMaskOk`, `EnvCoordMapInRange`,
    and every masked allocation is referenced only through variables in `tracked`. -/
structure EnvRel (n₀ : Nat) (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop)
    (tracked : List Var) (hOpt : Heap) (envOpt envOrig : Env) : Prop where
  val_rel : ∀ v, match envOpt v, envOrig v with
    | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False
  mask_ok : ∀ v b, envOpt v = some (.buf b) → BufMaskOk mask hOpt b
  tracked_ok : ∀ v rv, envOpt v = some rv → v ∉ tracked → ∀ id, ValHasAllocId id rv → ∀ k, mask id k
  range_ok : EnvCoordMapInRange envOpt
  init_live : ∀ v rv id a, envOpt v = some rv → ValHasAllocId id rv →
    id.id < n₀ → hOpt.get? id = some a → a.alive = true

theorem heapRel_init (h : Heap) :
    HeapRel h.allocs.length (fun id => if id.id < h.allocs.length then some id else none) (fun _ _ => True) h h where
  n0_le_opt := Nat.le_refl _
  n0_le_orig := Nat.le_refl _
  init_fixed id hid := ⟨by simp only [hid, ↓reduceIte], fun _ => trivial, rfl⟩
  dom_lt _ _ hφ := by split at hφ <;> [exact (Option.some.inj hφ ▸ ⟨‹_›, ‹_›⟩); cases hφ]
  inj _ _ _ h1 h2 := by
    split at h1 <;> [((split at h2 <;> [exact (Option.some.inj h1).trans (Option.some.inj h2).symm; cases h2])); cases h1]
  mask_fresh _ _ _ := trivial
  alloc_rel _ _ _ _ hφ h1 h2 := by
    split at hφ <;> [((cases hφ; rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨allocCompat_refl _, fun _ _ _ => rfl⟩)); cases hφ]

section
variable {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
theorem bufRel_isNull (h : BufRel φ bOpt bOrig) : bOpt.isNull = bOrig.isNull := by
  have hB := h.2.2.2; unfold BufferVal.isNull
  cases hb1 : bOpt.backing <;> cases hb2 : bOrig.backing <;> simp only [hb1, hb2, BackingRel, BufBacking.isNone] at hB ⊢
theorem bufRel_isEmpty (h : BufRel φ bOpt bOrig) : bOpt.isEmpty = bOrig.isEmpty := by simp only [BufferVal.isEmpty, h.2.1]
theorem bufRel_rank (h : BufRel φ bOpt bOrig) : bOpt.rank = bOrig.rank := by simp only [BufferVal.rank, h.2.1]
theorem bufRel_containsCoord (h : BufRel φ bOpt bOrig) (c : Coord) :
    bOpt.containsCoord c = bOrig.containsCoord c := by simp only [BufferVal.containsCoord, h.2.1]
theorem bufRel_ContainsCoord_iff (h : BufRel φ bOpt bOrig) (c : Coord) :
    bOpt.ContainsCoord c ↔ bOrig.ContainsCoord c := by simp only [BufferVal.ContainsCoord, h.2.1]
theorem bufRel_toAllocCoord (h : BufRel φ bOpt bOrig) (c : Coord) :
    bOpt.toAllocCoord c = bOrig.toAllocCoord c := by simp only [BufferVal.toAllocCoord, h.2.2.1]
end

section
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {hOpt hOrig : Heap}

theorem heapRel_init_id_ge (hH : HeapRel n₀ φ mask hOpt hOrig)
    {idOpt idOrig : AllocId} (hφ : φ idOpt = some idOrig) (hGe : n₀ ≤ idOpt.id) : n₀ ≤ idOrig.id := by
  by_contra hLt
  have hEq := hH.inj idOpt idOrig idOrig hφ (hH.init_fixed idOrig (by omega)).1; subst hEq; omega

theorem bufRel_readBuf (hH : HeapRel n₀ φ mask hOpt hOrig)
    {bOpt bOrig : BufferVal} (hB : BufRel φ bOpt bOrig) (hM : BufMaskOk mask hOpt bOpt) (c : Coord) :
    hOpt.readBuf bOpt c = hOrig.readBuf bOrig c := by
  unfold Heap.readBuf; rw [bufRel_containsCoord hB c, bufRel_toAllocCoord hB c]
  cases hCont : bOrig.containsCoord c with | false => rfl | true =>
  have hBack := hB.2.2.2
  cases hb1 : bOpt.backing <;> cases hb2 : bOrig.backing <;>
    simp only [hb1, hb2, BackingRel, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hBack ⊢
  · rename_i id1 id2; obtain ⟨hLt1, hLt2⟩ := hH.dom_lt id1 id2 hBack
    have ha1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
    have ha2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
    obtain ⟨hComp, hCells⟩ := hH.alloc_rel id1 id2 _ _ hBack ha1 ha2
    simp only [ha1, ha2, hComp.2.2.1]
    cases hAl : hOrig.allocs[id2.id].alive with | false => rfl | true =>
    simp only [↓reduceIte, Alloc.read, allocCompat_foldCoord_eq hComp]
    have hMask := hM id1 _ hb1 ha1 c <| (bufRel_ContainsCoord_iff hB c).mpr fun i d hd => by
      obtain ⟨hi, hEq⟩ := List.getElem?_eq_some_iff.mp hd
      exact (DimVal.contains_iff d _).mp <| List.all_eq_true.mp hCont (d, i) <|
        List.mem_iff_getElem.mpr ⟨i, by simp [hi], by simp [hEq]⟩
    rw [bufRel_toAllocCoord hB c, allocCompat_foldCoord_eq hComp] at hMask
    exact hCells (hComp.2.2.1.trans hAl) _ hMask
  · subst hBack; rfl

theorem bufRel_readMathBuf (hH : HeapRel n₀ φ mask hOpt hOrig)
    {bOpt bOrig : BufferVal} (hB : BufRel φ bOpt bOrig) (hM : BufMaskOk mask hOpt bOpt) :
    readMathBuf hOpt bOpt = readMathBuf hOrig bOrig := by
  unfold readMathBuf; simp only [bufRel_rank hB, hB.1, hB.2.1]; congr 1; funext c; exact bufRel_readBuf hH hB hM c

theorem bufRel_writeBuf (hH : HeapRel n₀ φ mask hOpt hOrig)
    {bOpt bOrig : BufferVal} (hB : BufRel φ bOpt bOrig) (c : Coord) (v : Val) :
    match hOpt.writeBuf bOpt c v, hOrig.writeBuf bOrig c v with
    | some hOpt', some hOrig' =>
      HeapRel n₀ φ mask hOpt' hOrig' ∧
      hOpt'.allocs.length = hOpt.allocs.length ∧ hOrig'.allocs.length = hOrig.allocs.length ∧
      (∀ id aOpt, hOpt.get? id = some aOpt → ∃ aOpt', hOpt'.get? id = some aOpt' ∧ aOpt'.dims = aOpt.dims)
    | none, none => True | _, _ => False := by
  unfold Heap.writeBuf; rw [bufRel_containsCoord hB c, bufRel_toAllocCoord hB c]
  cases bOrig.containsCoord c with | false => trivial | true =>
  have hBack := hB.2.2.2
  cases hb1 : bOpt.backing <;> cases hb2 : bOrig.backing <;>
    simp only [hb1, hb2, BackingRel, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hBack ⊢
  rename_i id1 id2; obtain ⟨hLt1, hLt2⟩ := hH.dom_lt id1 id2 hBack
  have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
  have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
  obtain ⟨hComp, hCells⟩ := hH.alloc_rel id1 id2 _ _ hBack hG1 hG2
  simp only [hG1, hG2, hComp.2.2.1]
  cases hAl : hOrig.allocs[id2.id].alive with | false => trivial | true =>
  have hFoldEq := allocCompat_foldCoord_eq hComp (bOrig.toAllocCoord c)
  have hNe {x y : AllocId} (h : x ≠ y) : y.id ≠ x.id := fun e => h ((allocId_eq_iff _ _).mpr e.symm)
  simp only [↓reduceIte]
  refine ⟨{
    n0_le_opt := by simpa only [List.length_set] using hH.n0_le_opt
    n0_le_orig := by simpa only [List.length_set] using hH.n0_le_orig
    init_fixed id hid := by
      obtain ⟨hφId, hMaskId, hGetId⟩ := hH.init_fixed id hid; refine ⟨hφId, hMaskId, ?_⟩; unfold Heap.get? at hGetId ⊢
      by_cases h1 : id = id1
      · subst h1; cases hφId.symm.trans hBack
        have ha : hOpt.allocs[id2.id] = hOrig.allocs[id2.id] := Option.some.inj (hG1.symm.trans (hGetId.trans hG2))
        simp only [List.getElem?_set_self hLt1, List.getElem?_set_self hLt2, ha]
      · have h2 : id ≠ id2 := fun h => h1 (hH.inj _ _ _ (h ▸ hφId) hBack)
        rw [List.getElem?_set_ne (hNe h1), List.getElem?_set_ne (hNe h2)]; exact hGetId
    dom_lt _ _ hφ := by simpa only [List.length_set] using hH.dom_lt _ _ hφ
    inj := hH.inj
    mask_fresh id hid := hH.mask_fresh id (by simpa only [List.length_set] using hid)
    alloc_rel i1 i2 b1 b2 hφ hg1 hg2 := by
      unfold Heap.get? at hg1 hg2
      by_cases h1 : i1 = id1
      · subst h1; cases hφ.symm.trans hBack
        rw [List.getElem?_set_self hLt1, Option.some.injEq] at hg1; rw [List.getElem?_set_self hLt2, Option.some.injEq] at hg2; subst b1 b2
        exact ⟨hComp, fun _ k hk => by simp only [Alloc.write, hFoldEq]; split <;> [rfl; exact hCells (hComp.2.2.1.trans hAl) k hk]⟩
      · have h2 : i2 ≠ id2 := fun h => h1 (hH.inj _ _ _ (h ▸ hφ) hBack)
        rw [List.getElem?_set_ne (hNe h1)] at hg1; rw [List.getElem?_set_ne (hNe h2)] at hg2; exact hH.alloc_rel _ _ _ _ hφ hg1 hg2 },
    List.length_set, List.length_set, fun id a hId => by
      unfold Heap.get? at hId ⊢
      by_cases hEq : id1.id = id.id
      · rw [← hEq, List.getElem?_set_self hLt1]
        exact ⟨_, rfl, by rw [← hEq, List.getElem?_eq_getElem hLt1, Option.some.injEq] at hId; subst hId; rfl⟩
      · rw [List.getElem?_set_ne hEq]; exact ⟨a, hId, rfl⟩⟩
end

section
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
  {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env}

theorem envRel_lookupBuf (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) (v : Var) :
    match envOpt.lookupBuf v, envOrig.lookupBuf v with
    | some bOpt, some bOrig =>
      BufRel φ bOpt bOrig ∧ BufMaskOk mask hOpt bOpt ∧ BufCoordMapInRange bOpt ∧
      (∀ id a, bOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
    | none, none => True | _, _ => False := by
  have hv := hE.val_rel v; unfold Env.lookupBuf
  cases h1 : envOpt v <;> cases h2 : envOrig v <;> simp only [h1, h2, Option.bind_none, Option.bind_some] at hv ⊢
  rename_i r1 r2; cases r1 <;> cases r2 <;> simp only [ValRel, RuntimeVal.asBuf?] at hv ⊢
  exact ⟨hv, hE.mask_ok v _ h1, hE.range_ok v _ h1, fun id a hBk => hE.init_live v _ id a h1 hBk⟩

theorem lookupBuffers_cons (env : Env) (v : Var) (rest : List Var) :
    lookupBuffers env (v :: rest) =
      match env.lookupBuf v with
      | none => .error (.unboundVar v)
      | some b => match lookupBuffers env rest with | .error e => .error e | .ok bs => .ok (b :: bs) := by
  rw [lookupBuffers_cons_map]; cases env.lookupBuf v <;> [rfl; cases lookupBuffers env rest <;> rfl]

theorem envRel_lookupBuffers (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    ∀ syms : List Var,
      match lookupBuffers envOpt syms, lookupBuffers envOrig syms with
      | .ok bsOpt, .ok bsOrig =>
        bsOpt.length = bsOrig.length ∧
        ∀ (i : Nat) b1 b2, bsOpt[i]? = some b1 → bsOrig[i]? = some b2 →
          BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1 ∧ BufCoordMapInRange b1 ∧
          (∀ id a, b1.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)
      | .error e1, .error e2 => e1 = e2 | _, _ => False
  | [] => ⟨rfl, fun _ _ _ h1 _ => by cases h1⟩
  | v :: rest => by
    have hv := envRel_lookupBuf hE v; have hr := envRel_lookupBuffers hE rest
    rw [lookupBuffers_cons, lookupBuffers_cons]
    cases h1 : envOpt.lookupBuf v <;> cases h2 : envOrig.lookupBuf v <;> simp only [h1, h2] at hv ⊢
    cases hR1 : lookupBuffers envOpt rest <;> cases hR2 : lookupBuffers envOrig rest <;> simp only [hR1, hR2] at hr ⊢
    · exact hr
    · refine ⟨congrArg (· + 1) hr.1, fun i x1 x2 hx1 hx2 => ?_⟩
      cases i with | zero => cases hx1; cases hx2; exact hv | succ i' => exact hr.2 i' x1 x2 hx1 hx2
end

theorem valRel_isTruthy {φ : AllocId → Option AllocId} {r1 r2 : RuntimeVal} (h : ValRel φ r1 r2) :
    r1.isTruthy = r2.isTruthy := by
  cases r1 <;> cases r2 <;> simp only [ValRel, RuntimeVal.isTruthy] at h ⊢
  · subst h; rfl
  · rename_i p1 p2; cases p1 <;> cases p2 <;> [rfl; cases h; cases h; rfl]

theorem evalBinOp_and (a b : RuntimeVal) : evalBinOp .and a b = .ok (.int (ofBool (a.isTruthy && b.isTruthy))) := by
  cases a <;> cases b <;> try rfl
  all_goals (rename_i n _; by_cases hn : n = 0 <;> simp [evalBinOp, hn])

theorem evalBinOp_or (a b : RuntimeVal) : evalBinOp .or a b = .ok (.int (ofBool (a.isTruthy || b.isTruthy))) := by
  cases a <;> cases b <;> try rfl
  all_goals (rename_i n _; by_cases hn : n = 0 <;> simp [evalBinOp, hn])

private def toCanonVal : RuntimeVal → RuntimeVal
  | .int n => .int n | .buf _ => .buf ⟨.none, 0, [], .identity 0⟩
  | .ptr none => .ptr none | .ptr (some _) => .ptr (some ⟨.none, []⟩) | .task _ => .task ⟨0⟩

private theorem valRel_toCanonVal {φ : AllocId → Option AllocId} {r1 r2 : RuntimeVal} (h : ValRel φ r1 r2) :
    toCanonVal r1 = toCanonVal r2 := by
  cases r1 <;> cases r2 <;> simp only [ValRel, toCanonVal] at h ⊢
  · subst h; rfl
  · rename_i p1 p2; cases p1 <;> cases p2 <;> [rfl; cases h; cases h; rfl]

local macro "canon_int " x:term " : " op:term " , " hA:ident " , " hO:ident : tactic =>
  `(tactic| (
    rcases eq_or_ne $x 0 with h0__ | h0__
    · subst h0__; cases $op:term <;> first | exact absurd rfl $hA | exact absurd rfl $hO | rfl
    · cases $op:term with
      | and => exact absurd rfl $hA | or => exact absurd rfl $hO
      | eq | ne => simp [evalBinOp, toCanonVal, h0__]
      | _ => simp only [evalBinOp, toCanonVal, h0__]))

private theorem evalBinOp_toCanonVal (op : BinOp) (a b : RuntimeVal) :
    evalBinOp op a b = evalBinOp op (toCanonVal a) (toCanonVal b) := by
  have hT (v : RuntimeVal) : (toCanonVal v).isTruthy = v.isTruthy := by cases v with | ptr p => cases p <;> rfl | _ => rfl
  by_cases hA : op = .and; · subst hA; rw [evalBinOp_and, evalBinOp_and, hT, hT]
  by_cases hO : op = .or; · subst hO; rw [evalBinOp_or, evalBinOp_or, hT, hT]
  cases a <;> cases b <;> (try cases ‹Option BufPtr›) <;> (try cases ‹Option BufPtr›)
  all_goals first
    | rfl | (cases op <;> first | exact absurd rfl hA | exact absurd rfl hO | rfl)
    | (rename_i x _; canon_int x : op , hA , hO) | (rename_i _ y; canon_int y : op , hA , hO)

theorem evalBinOp_rel {φ : AllocId → Option AllocId} (op : BinOp) {a1 a2 b1 b2 : RuntimeVal}
    (ha : ValRel φ a1 a2) (hb : ValRel φ b1 b2) :
    match evalBinOp op a1 b1, evalBinOp op a2 b2 with
    | .ok r1, .ok r2 => ValRel φ r1 r2 | .error e1, .error e2 => e1 = e2 | _, _ => False := by
  rw [evalBinOp_toCanonVal op a1 b1, evalBinOp_toCanonVal op a2 b2,
      valRel_toCanonVal ha, valRel_toCanonVal hb]
  cases h : evalBinOp op (toCanonVal a2) (toCanonVal b2) with
  | error _ => rfl
  | ok r => unfold evalBinOp at h; split at h <;> cases h <;> rfl

theorem bufRel_bufferAt {φ : AllocId → Option AllocId} {bOpt bOrig : BufferVal}
    (hB : BufRel φ bOpt bOrig) (coords : List (Option Int)) :
    ValRel φ (.ptr (bOpt.bufferAt coords)) (.ptr (bOrig.bufferAt coords)) := by
  have hNull := bufRel_isNull hB
  rcases bOpt with ⟨bk1, es1, ds1, cm1⟩; rcases bOrig with ⟨bk2, es2, ds2, cm2⟩; rcases hB with ⟨rfl, rfl, rfl, hBk⟩
  unfold BufferVal.bufferAt BufferVal.dim BufferVal.rank BufferVal.toAllocCoord
  dsimp only [BufferVal.isNull] at hNull ⊢; rw [hNull]; split <;> [simp [ValRel]; (split <;> simp [ValRel, hBk])]

private theorem valRel_lookupBuf {φ : AllocId → Option AllocId} {envOpt envOrig : Env}
    (hV : ∀ v, match envOpt v, envOrig v with
      | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) (sym : Var) :
    match envOpt.lookupBuf sym, envOrig.lookupBuf sym with
    | some b1, some b2 => BufRel φ b1 b2 | none, none => True | _, _ => False := by
  have hv := hV sym; unfold Env.lookupBuf
  cases h1 : envOpt sym <;> cases h2 : envOrig sym <;> simp only [h1, h2, Option.bind_none, Option.bind_some] at hv ⊢
  rename_i r1 r2; cases r1 <;> cases r2 <;> simp only [ValRel, RuntimeVal.asBuf?] at hv ⊢; exact hv

/-- Peel a pair-valued monadic step in lockstep relation goals via a recursive hypothesis `h`. -/
local macro "peel_rel " h:term " => " v1:Lean.binderIdent v2:Lean.binderIdent hr:ident : tactic =>
  `(tactic| (
    have h__ := $h; split at h__
    on_goal 3 => contradiction
    on_goal 2 => simp only [*, bind, Except.bind]
    rename_i $v1 _ $v2 _ heq1__ heq2__ hok__
    rcases hok__ with ⟨$hr, hs1__, hs2__⟩
    simp only [heq1__, heq2__, hs1__, hs2__, bind, Except.bind]))

/- Lockstep transport for pure `evalExpr` under `EnvRel` (no state mutation). -/
section
variable {φ : AllocId → Option AllocId} (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
mutual
theorem evalExpr_rel :
    ∀ (e : Expr) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState), isPureExpr e = true →
      (∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) →
      match evalExpr fnEnv taskDone envOpt stOpt e, evalExpr fnEnv taskDone envOrig stOrig e with
      | .ok (r1, s1), .ok (r2, s2) => ValRel φ r1 r2 ∧ s1 = stOpt ∧ s2 = stOrig
      | .error e1, .error e2 => e1 = e2 | _, _ => False
  | .var sym, envOpt, envOrig, stOpt, stOrig, _, hV => by
    have hv := hV sym; simp only [evalExpr]
    cases h1 : envOpt sym <;> cases h2 : envOrig sym <;> simp only [h1, h2] at hv ⊢; exact ⟨hv, trivial, trivial⟩
  | .bufField sym field, envOpt, envOrig, stOpt, stOrig, _, hV => by
    have hv := valRel_lookupBuf hV sym; simp only [evalExpr]
    cases h1 : envOpt.lookupBuf sym <;> cases h2 : envOrig.lookupBuf sym <;> simp only [h1, h2] at hv ⊢
    simp only [evalBufField, bufRel_rank hv, hv.1, BufferVal.dim, hv.2.1]; cases field <;> exact ⟨rfl, trivial, trivial⟩
  | .const _, _, _, _, _, _, _ => by simp only [evalExpr, ValRel]; exact ⟨trivial, trivial, trivial⟩
  | .constBuf _, _, _, _, _, _, _ => by simp only [evalExpr, ValRel, BufRel, BackingRel, BufferVal.ofConst]; exact ⟨⟨trivial, trivial, trivial, trivial⟩, trivial, trivial⟩
  | .letE lets body, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr]
    peel_rel evalLetExprBindings_rel lets envOpt envOrig stOpt stOrig hP.1 hV => e1' e2' hV'
    exact evalExpr_rel body e1' e2' stOpt stOrig hP.2 hV'
  | .binOp op a b, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr]
    peel_rel evalExpr_rel a envOpt envOrig stOpt stOrig hP.1 hV => va1 va2 hVA
    peel_rel evalExpr_rel b envOpt envOrig stOpt stOrig hP.2 hV => vb1 vb2 hVB
    have hOp := evalBinOp_rel op hVA hVB
    cases ho1 : evalBinOp op va1 vb1 <;> cases ho2 : evalBinOp op va2 vb2 <;> simp only [ho1, ho2] at hOp ⊢ <;>
      [exact hOp; exact ⟨hOp, trivial, trivial⟩]
  | .not a, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [evalExpr]; peel_rel evalExpr_rel a envOpt envOrig stOpt stOrig hP hV => v1 v2 hVA
    simp only [valRel_isTruthy hVA, ValRel]; exact ⟨trivial, trivial, trivial⟩
  | .select c t f, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr]
    peel_rel evalExpr_rel c envOpt envOrig stOpt stOrig hP.1.1 hV => v1 v2 hVC
    simp only [valRel_isTruthy hVC]
    by_cases hTr : v2.isTruthy = true <;> simp only [hTr, ↓reduceIte] <;>
      [exact evalExpr_rel t envOpt envOrig stOpt stOrig hP.1.2 hV;
       exact evalExpr_rel f envOpt envOrig stOpt stOrig hP.2 hV]
  | .call fnId args, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [evalExpr]; peel_rel evalIntExprList_rel args envOpt envOrig stOpt stOrig hP hV => xs1 xs2 hEq
    subst hEq; cases fnEnv fnId xs1 <;> [rfl; exact ⟨rfl, rfl, rfl⟩]
  | .intrinsic fn args, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExpr, Bool.and_eq_true] at hP
    cases fn with
    | abs =>
      rcases args with _ | ⟨_ | e, _ | _⟩ <;> [simp only [evalExpr]; simp only [evalExpr]; simp only [evalExpr]; skip; simp only [evalExpr]]
      simp only [isPureExprOptList, Bool.and_true] at hP; simp only [evalExpr]
      peel_rel evalExpr_rel e envOpt envOrig stOpt stOrig hP.2 hV => v1 v2 hVE
      cases v1 <;> cases v2 <;> simp only [ValRel] at hVE ⊢; subst hVE; exact ⟨rfl, trivial, trivial⟩
    | andThen => simp only [evalExpr]; exact evalShortCircuit_rel args true envOpt envOrig stOpt stOrig hP.2 hV
    | orElse => simp only [evalExpr]; exact evalShortCircuit_rel args false envOpt envOrig stOpt stOrig hP.2 hV
    | bufferAt =>
      rcases args with _ | ⟨_ | e0, r⟩ <;> [simp only [evalExpr]; simp only [evalExpr]; skip]
      cases e0 with
      | var sym =>
        simp only [isPureExprOptList, isPureExpr, Bool.true_and] at hP; have hv := valRel_lookupBuf hV sym; simp only [evalExpr]
        cases h1 : envOpt.lookupBuf sym <;> cases h2 : envOrig.lookupBuf sym <;> simp only [h1, h2] at hv ⊢
        peel_rel evalOptIntExprList_rel r envOpt envOrig stOpt stOrig hP.2 hV => xs1 xs2 hEq
        subst hEq; exact ⟨bufRel_bufferAt hv xs1, trivial, trivial⟩
      | _ => simp only [evalExpr]
    | bufferSizeBytes | validateBuffer =>
      rcases args with _ | ⟨_ | e0, _ | _⟩ <;> [simp only [evalExpr]; simp only [evalExpr]; simp only [evalExpr]; skip; simp only [evalExpr]]
      cases e0 with
      | var sym =>
        have hv := valRel_lookupBuf hV sym; simp only [evalExpr]
        cases h1 : envOpt.lookupBuf sym <;> cases h2 : envOrig.lookupBuf sym <;> simp only [h1, h2, ValRel, and_self] at hv ⊢
        first | simp only [BufferVal.sizeBytes, hv.1, hv.2.1, and_self] | simp only [BufferVal.validate, hv.1, hv.2.1, and_self]
      | _ => simp only [evalExpr]
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp only [isPureIntrinsic] at hP; cases hP.1

theorem evalLetExprBindings_rel :
    ∀ (lets : List (Var × Expr)) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState), isPureExprLets lets = true →
      (∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) →
      match evalLetExprBindings fnEnv taskDone envOpt stOpt lets, evalLetExprBindings fnEnv taskDone envOrig stOrig lets with
      | .ok (e1', s1'), .ok (e2', s2') =>
        (∀ v, match e1' v, e2' v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) ∧ s1' = stOpt ∧ s2' = stOrig
      | .error e1, .error e2 => e1 = e2 | _, _ => False
  | [], _, _, _, _, _, hV => by simp only [evalLetExprBindings]; exact ⟨hV, trivial, trivial⟩
  | (w, e) :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprLets, Bool.and_eq_true] at hP; simp only [evalLetExprBindings]
    peel_rel evalExpr_rel e envOpt envOrig stOpt stOrig hP.1 hV => v1 v2 hVE
    refine evalLetExprBindings_rel rest _ _ stOpt stOrig hP.2 fun v => ?_
    by_cases hvw : v = w <;> [((subst hvw; simp only [Env.set_same]; exact hVE)); ((rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact hV v))]

theorem evalIntExprList_rel :
    ∀ (es : List Expr) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState), isPureExprList es = true →
      (∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) →
      match evalIntExprList fnEnv taskDone envOpt stOpt es, evalIntExprList fnEnv taskDone envOrig stOrig es with
      | .ok (xs1, s1), .ok (xs2, s2) => xs1 = xs2 ∧ s1 = stOpt ∧ s2 = stOrig | .error e1, .error e2 => e1 = e2 | _, _ => False
  | [], _, _, _, _, _, _ => by simp only [evalIntExprList]; exact ⟨trivial, trivial, trivial⟩
  | e :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprList, Bool.and_eq_true] at hP; simp only [evalIntExprList]
    peel_rel evalExpr_rel e envOpt envOrig stOpt stOrig hP.1 hV => v1 v2 hVE
    cases v1 <;> cases v2 <;> simp only [ValRel] at hVE ⊢; subst hVE
    peel_rel evalIntExprList_rel rest envOpt envOrig stOpt stOrig hP.2 hV => xs1 xs2 hEq
    exact ⟨congrArg _ hEq, trivial, trivial⟩

theorem evalOptIntExprList_rel :
    ∀ (es : List (Option Expr)) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState), isPureExprOptList es = true →
      (∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) →
      match evalOptIntExprList fnEnv taskDone envOpt stOpt es, evalOptIntExprList fnEnv taskDone envOrig stOrig es with
      | .ok (xs1, s1), .ok (xs2, s2) => xs1 = xs2 ∧ s1 = stOpt ∧ s2 = stOrig | .error e1, .error e2 => e1 = e2 | _, _ => False
  | [], _, _, _, _, _, _ => by simp only [evalOptIntExprList]; exact ⟨trivial, trivial, trivial⟩
  | none :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [evalOptIntExprList]; peel_rel evalOptIntExprList_rel rest envOpt envOrig stOpt stOrig hP hV => xs1 xs2 hEq
    exact ⟨congrArg _ hEq, trivial, trivial⟩
  | some e :: rest, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP; simp only [evalOptIntExprList]
    peel_rel evalExpr_rel e envOpt envOrig stOpt stOrig hP.1 hV => v1 v2 hVE
    cases v1 <;> cases v2 <;> simp only [ValRel] at hVE ⊢; subst hVE
    peel_rel evalOptIntExprList_rel rest envOpt envOrig stOpt stOrig hP.2 hV => xs1 xs2 hEq
    exact ⟨congrArg _ hEq, trivial, trivial⟩

theorem evalShortCircuit_rel :
    ∀ (es : List (Option Expr)) (isAnd : Bool) (envOpt envOrig : Env) (stOpt stOrig : RuntimeState), isPureExprOptList es = true →
      (∀ v, match envOpt v, envOrig v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False) →
      match evalShortCircuit fnEnv taskDone envOpt stOpt isAnd es, evalShortCircuit fnEnv taskDone envOrig stOrig isAnd es with
      | .ok (r1, s1), .ok (r2, s2) => ValRel φ r1 r2 ∧ s1 = stOpt ∧ s2 = stOrig | .error e1, .error e2 => e1 = e2 | _, _ => False
  | [], _, _, _, _, _, _, _ => by simp only [evalShortCircuit, ValRel]; exact ⟨trivial, trivial, trivial⟩
  | none :: _, _, _, _, _, _, _, _ => by simp only [evalShortCircuit]
  | some e :: rest, isAnd, envOpt, envOrig, stOpt, stOrig, hP, hV => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP; simp only [evalShortCircuit]
    peel_rel evalExpr_rel e envOpt envOrig stOpt stOrig hP.1 hV => v1 v2 hVE
    simp only [valRel_isTruthy hVE]
    by_cases hA : (isAnd && !v2.isTruthy) = true
    · simp only [hA, ↓reduceIte, ValRel]; exact ⟨trivial, trivial, trivial⟩
    · simp only [hA]; by_cases hB : (!isAnd && v2.isTruthy) = true
      · simp only [hB, ↓reduceIte]; exact ⟨rfl, rfl, rfl⟩
      · simp only [hB]; exact evalShortCircuit_rel rest isAnd envOpt envOrig stOpt stOrig hP.2 hV
end
end

end Slinky.Builder
