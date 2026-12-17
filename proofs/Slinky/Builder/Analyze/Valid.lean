/-
Stage 2 correctness specifications: OkVarAtScope, BoxEvalSub, BoxEvalCovers, and AnalyzedValid.
-/

module

public import Slinky.Builder.Analyze.Defs

@[expose] public section

namespace Slinky.Builder

/-- Variable-bound predicate for expressions valid at scope `r` (`0` = root):
    every variable is either a user var (`< baseVarId`), an ancestor loop's induction var,
    or a sanitizer replacement (`∈ [sched.nextVarId, san.nextVarId)`), and NEVER any buffer
    symbol declared in `spec.buffers` (including external inputs/outputs, internal buffers,
    and constant buffers). -/
def OkVarAtScope (spec : PipelineSpec) (sched : ResolvedSchedule) (san : Sanitizer)
    (r : LoopRef) (v : Var) : Prop :=
  v.id < san.nextVarId ∧
  v ∉ spec.buffers.map (·.sym) ∧
  (v.id < sched.baseVarId ∨
    (∃ anc, 1 ≤ anc ∧ anc < spec.loops.size ∧ spec.loops.Ancestor anc r ∧ v = sched.loopVar anc) ∨
    sched.nextVarId ≤ v.id)

@[slinky_safe]
theorem okVarAtScope_mono {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {r₁ r₂ : LoopRef} (hAnc : spec.loops.Ancestor r₁ r₂) {v : Var}
    (hv : OkVarAtScope spec sched san r₁ v) :
    OkVarAtScope spec sched san r₂ v := by
  refine ⟨hv.1, hv.2.1, ?_⟩
  rcases hv.2.2 with h1 | ⟨anc, ha1, haLt, haAnc, hEq⟩ | h3
  · exact Or.inl h1
  · exact Or.inr (Or.inl ⟨anc, ha1, haLt, LoopNest.Ancestor.trans haAnc hAnc, hEq⟩)
  · exact Or.inr (Or.inr h3)

theorem okVarAtScope_of_sanitized {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId) {r : LoopRef} {v : Var}
    (hLt : v.id < san.nextVarId) (hNotBuf : v ∉ spec.buffers.map (·.sym))
    (hSrc : v.id < sched.baseVarId ∨ ∃ rhs, (v, rhs) ∈ san.replacements) :
    OkVarAtScope spec sched san r v := by
  refine ⟨hLt, hNotBuf, ?_⟩
  rcases hSrc with hUser | ⟨rhs, hmem⟩
  · exact Or.inl hUser
  · exact Or.inr (Or.inr (hInit ▸ (hwf.repl_bounds (v, rhs) hmem).1))

@[slinky_safe]
theorem okVarAtScope_loopVar {spec : PipelineSpec} {sched : ResolvedSchedule}
    {san : Sanitizer} (hv : ResolvedValid spec sched) (hwf : san.WellFormed)
    (hInit : san.initVarId = sched.nextVarId)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) :
    OkVarAtScope spec sched san r (sched.loopVar r) := by
  have hfr := resolved_loopVars_fresh hv hr1 hrLt
  refine ⟨Nat.lt_of_lt_of_le hfr.2 (hInit ▸ hwf.init_le), ?_,
    Or.inr (Or.inl ⟨r, hr1, hrLt, LoopNest.Ancestor.refl r, rfl⟩)⟩
  intro hmem
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hmem
  have hbLe : b.sym.id ≤ specMaxVarId spec := by
    have h1 := mem_buffers_le_specMaxVarId hbMem
    unfold bufferExprMaxVarId at h1
    exact Nat.le_trans (Nat.le_max_left _ _) h1
  rw [hbSym] at hbLe
  rw [hv.baseVarId_eq] at hfr
  omega

theorem okVarAtScope_not_ext {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    (hv : ResolvedValid spec sched) (hExt : san.externalSyms = spec.inputs ++ spec.outputs)
    {r : LoopRef} {v : Var} (hok : OkVarAtScope spec sched san r v) :
    v ∉ san.externalSyms := by
  rw [hExt]
  intro hmem
  have hNotBuf := hok.2.1
  rcases List.mem_append.mp hmem with hIn | hOut
  · obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hIn
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact hNotBuf (List.mem_map.mpr ⟨b, hbMem.1, hbMem.2⟩)
  · obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hOut
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact hNotBuf (List.mem_map.mpr ⟨b, hbMem.1, hbMem.2⟩)

/-- Strong symbolic box containment at `(fnEnv, env)`: whenever `sup` evaluates cleanly
    to `eSup`, `sub` also evaluates cleanly to `eSub` whose coordinates all lie in `eSup`. -/
def BoxEvalSub (fnEnv : PureExprEnv) (env : Env) (sub sup : BoxExpr) : Prop :=
  ∀ eSup, evalPureBox fnEnv env sup = .ok eSup →
    ∃ eSub, evalPureBox fnEnv env sub = .ok eSub ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eSub c → MathBuf.CoordInOptBox eSup c

/-- Weak symbolic box containment at `(fnEnv, env)` (for possibly unbounded external input boxes). -/
def BoxEvalCovers (fnEnv : PureExprEnv) (env : Env) (sub sup : BoxExpr) : Prop :=
  ∀ eSub eSup, evalPureBox fnEnv env sub = .ok eSub → evalPureBox fnEnv env sup = .ok eSup →
    ∀ c : Coord, MathBuf.CoordInOptBox eSub c → MathBuf.CoordInOptBox eSup c

theorem boxEvalSub_refl (fnEnv : PureExprEnv) (env : Env) (b : BoxExpr) :
    BoxEvalSub fnEnv env b b :=
  fun eB h => ⟨eB, h, fun _ hc => hc⟩

theorem boxEvalSub_trans {fnEnv : PureExprEnv} {env : Env} {a b c : BoxExpr}
    (hab : BoxEvalSub fnEnv env a b) (hbc : BoxEvalSub fnEnv env b c) :
    BoxEvalSub fnEnv env a c := by
  intro eC heC
  obtain ⟨eB, heB, hSubBC⟩ := hbc eC heC
  obtain ⟨eA, heA, hSubAB⟩ := hab eB heB
  exact ⟨eA, heA, fun pt hpt => hSubBC pt (hSubAB pt hpt)⟩

/-- Per-input invariants for a sanitized `FuncInput` in `AnalyzedValid`. -/
structure SanFuncInputProps (spec : PipelineSpec) (ap : AnalyzedPipeline)
    (sf : SanitizedFunc) (sinp : SanitizedFuncInput) (inp : FuncInput) : Prop where
  orig_eq : sinp.orig = inp
  bounds_len : sinp.bounds.length = inp.bounds.length
  inputCrop_len : sinp.inputCrop.length = inp.inputCrop.length
  outputCrop_len : sinp.outputCrop.length = inp.outputCrop.length
  outputSlice_len : sinp.outputSlice.length = inp.outputSlice.length
  outputSlice_isSome : ∀ (d : Nat), (sinp.outputSlice[d]?.bind id).isSome = (inp.outputSlice[d]?.bind id).isSome
  inputCrop_safe : BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sinp.inputCrop
  outputCrop_safe : BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sinp.outputCrop
  outputSlice_safe :
    isPureExprOptList sinp.outputSlice = true ∧
    exprHasNoBufFieldOptList sinp.outputSlice = true ∧
    ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → OkVarAtScope spec ap.resolved ap.sanitizer 0 v
  bounds_safe : BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sinp.bounds
  eval_bounds : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
    evalPureBox fnEnv curEnv sinp.bounds = evalPureBox fnEnv rootEnv inp.bounds
  eval_inputCrop : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv inp.inputCrop
  eval_outputCrop : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv inp.outputCrop
  eval_outputSlice : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice =
      evalOptIntExprList fnEnv (fun _ => false) rootEnv {} inp.outputSlice
  eval_inputCrop_dim : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    ∀ (d : Nat) (icS icO : IntervalExpr),
      sinp.inputCrop[d]? = some icS → inp.inputCrop[d]? = some icO →
      icS.min.isSome = icO.min.isSome ∧ icS.max.isSome = icO.max.isSome ∧
      evalPureInterval fnEnv curEnv icS = evalPureInterval fnEnv rootEnv icO
  orig_outputSlice_pure : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    isPureExprOptList inp.outputSlice = true
  orig_outputCrop_pure : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    ∀ iv ∈ inp.outputCrop,
      (∀ e, iv.min = some e → isPureExpr e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true)
  eval_intervalBounds : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {dimBounds : Var → Option Interval},
    ap.sanitizer.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD []) rootEnv sanEnv curEnv →
    (∀ v, (dimBounds v).isSome = true →
      v ∈ ((sf.orig.outputs.head?.map (·.dims)).getD []) ∧
      v.id < ap.sanitizer.initVarId ∧ v ∉ ap.sanitizer.externalSyms) →
    ∀ (d : Nat) (ivS ivO : IntervalExpr),
      sinp.bounds[d]? = some ivS → inp.bounds[d]? = some ivO →
      evalIntervalBounds fnEnv curEnv dimBounds ivS = evalIntervalBounds fnEnv rootEnv dimBounds ivO

/-- Call-specific scalar & hoisted scalar var invariants in `SanFuncProps`. -/
structure SanCallProps (ap : AnalyzedPipeline) (sf : SanitizedFunc) (origScalars : List Expr) : Prop where
  scalars_len : sf.scalars.length = origScalars.length
  scalarVars_len : sf.scalarVars.length = origScalars.length
  scalarVars_mem : ∀ p ∈ sf.scalarVars, p ∈ ap.hoistedScalars
  scalarVars_expr : ∀ (k : Nat) (p : Var × Expr) (es : Expr),
    sf.scalarVars[k]? = some p → sf.scalars[k]? = some es → p.2 = es
  eval_scalars : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    sf.scalars.mapM (evalPureInt fnEnv curEnv) = origScalars.mapM (evalPureInt fnEnv rootEnv)

/-- Copy-specific point-expression, source-rank, and external-cover invariants in `SanFuncProps`. -/
structure SanCopyProps (spec : PipelineSpec) (sf : SanitizedFunc) (isPadded : Bool) : Prop where
  point_bounds : ∀ sinp ∈ sf.inputs, ∀ iv ∈ sinp.bounds,
    ∃ e, iv.min = some e ∧ iv.max = some e ∧ isCopyPointExpr e = true
  padded_inputs : isPadded = true →
    ∃ srcInp padInp sb, sf.inputs = [srcInp, padInp] ∧
      spec.findBuffer? srcInp.orig.buffer = some sb ∧
      srcInp.bounds.length = sb.dims.length
  unpadded_extOut : isPadded = false → ∀ o db, sf.orig.outputs = [o] → o.buffer ∈ spec.outputs →
    spec.findBuffer? o.buffer = some db →
    (∀ sinp ∈ sf.inputs, ∀ ib, spec.findBuffer? sinp.orig.buffer = some ib →
      sinp.bounds.length = ib.dims.length) ∧
    ∃ cov, sf.extCover? = some cov ∧
      classifyExtOutputCopy o db.dims.length (sf.inputs.map SanitizedFuncInput.toFuncInput) = some cov

/-- Per-function invariants for each `SanitizedFunc` in `AnalyzedValid`. -/
structure SanFuncProps (spec : PipelineSpec) (ap : AnalyzedPipeline) (sf : SanitizedFunc) : Prop where
  orig_mem : sf.orig ∈ spec.funcs
  inputs_len : sf.inputs.length = sf.orig.inputs.length
  inputProps : ∀ (i : Nat) (sinp : SanitizedFuncInput) (inp : FuncInput),
    sf.inputs[i]? = some sinp → sf.orig.inputs[i]? = some inp →
    SanFuncInputProps spec ap sf sinp inp
  callProps : ∀ opId origScalars attrs, sf.orig.kind = .call opId origScalars attrs →
    SanCallProps ap sf origScalars
  copyProps : ∀ copyOp isPadded, sf.orig.kind = .copy copyOp isPadded →
    SanCopyProps spec sf isPadded

/-- Per-scope invariants for each `ScopeAnalysis` in `AnalyzedValid`. -/
structure ScopeAnalysisValid (spec : PipelineSpec) (ap : AnalyzedPipeline)
    (r : LoopRef) (sa : ScopeAnalysis) (node : LoopNode) : Prop where
  ref_eq : sa.ref = r
  loopVar_eq : sa.loopVar = ap.resolved.loopVar r
  step_safe : ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sa.step
  maxWorkers_safe : ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) sa.maxWorkers
  loopBounds_safe : IntervalSafe (OkVarAtScope spec ap.resolved ap.sanitizer (spec.loops.parentOf r)) sa.loopBounds
  loopBounds_bounded : isBoundedInterval sa.loopBounds = true
  eval_step : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    evalPureInt fnEnv curEnv sa.step = evalPureInt fnEnv rootEnv node.step
  eval_maxWorkers : ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
    ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
    evalPureInt fnEnv curEnv sa.maxWorkers = evalPureInt fnEnv rootEnv node.maxWorkers

/-- Exact parent-child relationship of `scopeBoundsAt` for loop `r` and buffer `b`. -/
structure ScopeBoundsRelParent (spec : PipelineSpec) (ap : AnalyzedPipeline)
    (r : LoopRef) (sa : ScopeAnalysis) (b : BufferExpr) (parBox curBox : BoxExpr) : Prop where
  covers_parent : b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curBox parBox
  tiled_eq : ∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
    ∃ piv, parBox[dim]? = some piv ∧
      let tile : IntervalExpr :=
        ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
      curBox = parBox.set dim (IntervalExpr.intersect piv tile)
  untiled_outside_eq : (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
    (b.sym ∈ spec.outputs ∨
      ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
    curBox = parBox
  untiled_consumer_input : b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
    ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
      ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
        ∀ outBoxes, sg.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxes →
          ∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
            let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
            rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
            ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
              ∃ eRaw ePar, evalPureBox fnEnv env rawIn = .ok eRaw ∧
                evalPureBox fnEnv env parBox = .ok ePar ∧
                ∀ c : Coord, MathBuf.CoordInOptBox eRaw c → MathBuf.CoordInOptBox ePar c →
                  MathBuf.CoordInOptBox eCur c
  untiled_consumer_pad : b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
    ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
      ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
        ∀ outBoxes, sg.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxes →
          ∀ copyOp o ob padInp,
            sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
            sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
            ∀ fnEnv env eCur, evalPureBox fnEnv env curBox = .ok eCur →
              ∃ ePad ePar, evalPureBox fnEnv env (ob.take b.dims.length) = .ok ePad ∧
                evalPureBox fnEnv env parBox = .ok ePar ∧
                ∀ c : Coord, MathBuf.CoordInOptBox ePad c → MathBuf.CoordInOptBox ePar c →
                  MathBuf.CoordInOptBox eCur c
  untiled_unconsumed : b.sym ∉ spec.outputs → (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
    (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
    curBox = parBox ∨ curBox = List.replicate b.dims.length emptyIntervalExpr

/-- Per-buffer metadata invariants for each `BufferNode` in `AnalyzedValid`. -/
structure BufferNodeValid (spec : PipelineSpec) (ap : AnalyzedPipeline)
    (b : BufferExpr) (n : BufferNode) : Prop where
  sym_eq : n.sym = b.sym
  expr_eq : n.expr = b
  isInput_eq : n.isInput = decide (b.sym ∈ spec.inputs)
  isOutput_eq : n.isOutput = decide (b.sym ∈ spec.outputs)
  isConstant_eq : n.isConstant = b.constant.isSome
  storeAt_eq : n.storeAt = ap.resolved.storeAt b.sym
  allocBounds_eq : ap.scopeBoundsAt n.storeAt b.sym = some n.allocBounds
  elemSize_safe : b.sym ∉ spec.inputs → b.sym ∉ spec.outputs →
    ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) n.elemSize
  eval_elemSize : b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env},
      ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
      evalPureInt fnEnv curEnv n.elemSize = evalPureInt fnEnv rootEnv b.elemSize
  needsUncropped_iff : n.needsUncropped = true ↔
    b.sym ∉ spec.inputs ∧ b.sym ∉ spec.outputs ∧ b.constant.isNone = true ∧
    ∃ f, spec.findProducer? b.sym = some f ∧ ap.resolved.computeAt f.id ≠ n.storeAt
  uncroppedSym_isSome : n.uncroppedSym.isSome = n.needsUncropped

/-- Complete Stage 2 semantic & structural invariant bundle certified for `analyzePipeline`. -/
structure AnalyzedValid (spec : PipelineSpec) (ap : AnalyzedPipeline) : Prop where
  spec_eq : ap.spec = spec
  resolved_valid : ResolvedValid spec ap.resolved
  san_wf : ap.sanitizer.WellFormed
  san_ext : ap.sanitizer.externalSyms = spec.inputs ++ spec.outputs
  san_init : ap.sanitizer.initVarId = ap.resolved.nextVarId
  san_next_le : ap.sanitizer.nextVarId ≤ ap.nextVarId
  san_total : ∀ p ∈ ap.sanitizer.replacements, isTotalSanReplacement ap.sanitizer.externalSyms p.2 = true
  /-- Disjoint ID bands: `san.nextVarId ≤ hoistedScalars < uncroppedSyms < ap.nextVarId`. -/
  hoisted_ids_nodup : (ap.hoistedScalars.map Prod.fst).Nodup
  hoisted_ids_range : ∀ p ∈ ap.hoistedScalars,
    ap.sanitizer.nextVarId ≤ p.1.id ∧ p.1.id < ap.nextVarId ∧
    ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.2 ∧
    ∃ sf ∈ ap.sanFuncs, (∃ opId origS attrs, sf.orig.kind = .call opId origS attrs) ∧ p.2 ∈ sf.scalars
  nodes_map : ap.nodes.map (·.sym) = spec.buffers.map (·.sym)
  nodes_nodup : (ap.nodes.map (·.sym)).Nodup
  uncropped_ids_nodup : (ap.nodes.filterMap (·.uncroppedSym)).Nodup
  uncropped_disjoint_hoisted : ∀ n ∈ ap.nodes, ∀ u, n.uncroppedSym = some u →
    ap.sanitizer.nextVarId ≤ u.id ∧ u.id < ap.nextVarId ∧
    ∀ p ∈ ap.hoistedScalars, p.1 ≠ u
  /-- Every `Func` in `spec.funcs` has a matching `SanitizedFunc` in `ap.sanFuncs`. -/
  sanFuncs_nodup : (ap.sanFuncs.map (fun sf => sf.orig.id)).Nodup
  sanFuncs_complete : ∀ f ∈ spec.funcs, ∃ sf, ap.findSanFunc? f.id = some sf ∧ sf.orig = f
  sanFuncs_props : ∀ sf ∈ ap.sanFuncs, SanFuncProps spec ap sf
  /-- Scope analysis completeness and safety for every `r < spec.loops.size`. -/
  scopes_complete : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∃ sa node, ap.findScope? r = some sa ∧ spec.loops.get? r = some node ∧
      ScopeAnalysisValid spec ap r sa node
  /-- Dense buffer bounds at every scope `r < spec.loops.size` (`0` = root). -/
  scopeBounds_complete : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
    ∃ box, ap.scopeBoundsAt r b.sym = some box ∧
      box.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer r) box ∧
      (b.sym ∉ spec.inputs → isBoundedBox box = true)
  /-- Root external output bounds evaluate to the exact runtime output buffer bounds `[min, max]`. -/
  rootBounds_extOut : ∀ v ∈ spec.outputs, ∀ b, spec.findBuffer? v = some b →
    ∃ box, ap.scopeBoundsAt 0 v = some box ∧
      ∀ {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {ob : BufferVal},
        ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv →
        rootEnv.lookupBuf v = some ob →
        evalPureBox fnEnv curEnv box =
          .ok ((List.range b.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max))
  /-- Root constant buffer bounds match `cb.dims`. -/
  rootBounds_const : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb →
    b.dims.length = cb.dims.length ∧
    ap.scopeBoundsAt 0 b.sym = some (cb.dims.map fun d => ⟨some (.const d.min), some (.const d.max)⟩)
  /-- Unconsumed internal buffers have empty root bounds. -/
  rootBounds_unconsumed : ∀ b ∈ spec.buffers,
    b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
    ap.scopeBoundsAt 0 b.sym = some (List.replicate b.dims.length emptyIntervalExpr)
  /-- Root required demand bounds for external inputs and constant buffers. -/
  rootReqBounds_extOrConst : ∀ b ∈ spec.buffers,
    (b.sym ∈ spec.inputs ∨ b.constant.isSome = true) →
    ∃ reqBox, getBoxAssoc ap.rootReqBounds b.sym = some reqBox ∧
      reqBox.length = b.dims.length ∧
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) reqBox ∧
      (b.sym ∈ spec.inputs → ap.scopeBoundsAt 0 b.sym = some reqBox)
  /-- Root bounds cover every consumer func's internal `computeInputBounds` and internal padded-copy
      pad demand (with converse evaluation), and every unpadded external-output copy has bounded `rawIn`. -/
  rootBounds_covers_inputs : ∀ sf ∈ ap.sanFuncs,
    ∀ outBoxes, sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
      (∀ sinp ∈ sf.inputs, ∀ inBuf, spec.findBuffer? sinp.orig.buffer = some inBuf →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
        (inBuf.sym ∉ spec.inputs → inBuf.constant.isNone = true →
          rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
          ∀ rootInBox, ap.scopeBoundsAt 0 inBuf.sym = some rootInBox →
            ∀ fnEnv env, BoxEvalSub fnEnv env rawIn rootInBox) ∧
        (∀ copyOp o, sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
          o.buffer ∈ spec.outputs →
          rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true)) ∧
      (∀ copyOp o ob padInp padBuf,
        sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
        sf.inputs[1]? = some padInp → spec.findBuffer? padInp.orig.buffer = some padBuf →
        padBuf.sym ∉ spec.inputs → padBuf.constant.isNone = true →
        ∀ rootPadBox, ap.scopeBoundsAt 0 padBuf.sym = some rootPadBox →
          ∀ fnEnv env, BoxEvalSub fnEnv env (ob.take padBuf.dims.length) rootPadBox)
  /-- Loop bounds cover every cropped dimension in `loopCrops r` (with converse evaluation). -/
  loopBounds_covers_crops : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ sa, ap.findScope? r = some sa →
      ∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
        ∀ parBox piv, ap.scopeBoundsAt (spec.loops.parentOf r) buf = some parBox →
          parBox[dim]? = some piv →
          ∀ fnEnv env lbLo lbHi,
            evalPureInterval fnEnv env sa.loopBounds = .ok (some lbLo, some lbHi) →
            ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
              OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)
  /-- Exact parent-child relationship of `scopeBoundsAt` for every loop `r` and buffer `b`. -/
  scopeBounds_rel_parent : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ sa, ap.findScope? r = some sa →
      ∀ b ∈ spec.buffers, ∀ parBox curBox,
        ap.scopeBoundsAt (spec.loops.parentOf r) b.sym = some parBox →
        ap.scopeBoundsAt r b.sym = some curBox →
        ScopeBoundsRelParent spec ap r sa b parBox curBox
  /-- Every buffer in `spec.buffers` has a matching `BufferNode` in `ap.nodes`. -/
  nodes_complete : ∀ b ∈ spec.buffers,
    ∃ n, ap.findNode? b.sym = some n ∧ BufferNodeValid spec ap b n
  /-- Constants list matches `spec.buffers.filter (·.constant.isSome)`. -/
  constants_eq : ap.constants = spec.buffers.filter (fun b => b.constant.isSome)

/-- Direct `BufferNodeValid` lookup when `ap.findNode? b.sym = some n` is already known. -/
theorem AnalyzedValid.nodeValid {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers) {n : BufferNode}
    (hfn : ap.findNode? b.sym = some n) : BufferNodeValid spec ap b n := by
  obtain ⟨n', hfn', hnv⟩ := ha.nodes_complete b hb
  rw [hfn'] at hfn; cases hfn; exact hnv

/-- Direct `ScopeAnalysisValid` lookup when `findScope?` and `loops.get?` are already known. -/
theorem AnalyzedValid.scopeValid {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    {sa : ScopeAnalysis} {node : LoopNode}
    (hsa : ap.findScope? r = some sa) (hnd : spec.loops.get? r = some node) :
    ScopeAnalysisValid spec ap r sa node := by
  obtain ⟨sa', nd', hsa', hnd', hsv⟩ := ha.scopes_complete r hr1 hrLt
  rw [hsa'] at hsa; cases hsa; rw [hnd'] at hnd; cases hnd; exact hsv

/-- Direct `ScopeAnalysisValid` lookup when only `ap.findScope? r = some sa` is known. -/
theorem AnalyzedValid.scopeValid_of_find {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    {sa : ScopeAnalysis} (hsa : ap.findScope? r = some sa) :
    ∃ node, spec.loops.get? r = some node ∧ ScopeAnalysisValid spec ap r sa node := by
  obtain ⟨sa', nd', hsa', hnd', hsv⟩ := ha.scopes_complete r hr1 hrLt
  rw [hsa'] at hsa; cases hsa; exact ⟨nd', hnd', hsv⟩

/-- Named properties deduced solely from `ap.findNode? sym = some n` under `AnalyzedValid`. -/
structure FoundNodeInfo (spec : PipelineSpec) (ap : AnalyzedPipeline) (sym : Var) (n : BufferNode) : Prop where
  sym_eq : n.sym = sym
  expr_sym_eq : n.expr.sym = sym
  expr_mem : n.expr ∈ spec.buffers
  valid : BufferNodeValid spec ap n.expr n
  isInput_eq : n.isInput = decide (sym ∈ spec.inputs)
  isOutput_eq : n.isOutput = decide (sym ∈ spec.outputs)
  isConstant_eq : n.isConstant = n.expr.constant.isSome
  storeAt_eq : n.storeAt = ap.resolved.storeAt sym

/-- Extract `FoundNodeInfo` from `ap.findNode? sym = some n` under `AnalyzedValid`. -/
theorem AnalyzedValid.findNode?_info {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sym : Var} {n : BufferNode}
    (hFind : ap.findNode? sym = some n) : FoundNodeInfo spec ap sym n := by
  unfold AnalyzedPipeline.findNode? at hFind
  have hMem : n ∈ ap.nodes := List.mem_of_find?_eq_some hFind
  have hSym : n.sym = sym := by
    have h := List.find?_some hFind
    exact beq_iff_eq.mp h
  have hSymIn : sym ∈ spec.buffers.map (·.sym) := by
    rw [← ha.nodes_map]; exact List.mem_map.mpr ⟨n, hMem, hSym⟩
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hSymIn
  obtain ⟨n', hFind', hnv⟩ := ha.nodes_complete b hbMem
  unfold AnalyzedPipeline.findNode? at hFind'
  rw [hbSym, hFind, Option.some.injEq] at hFind'
  subst hFind'
  have hExprEq : n.expr = b := hnv.expr_eq
  refine
    { sym_eq := hSym
      expr_sym_eq := hExprEq.symm ▸ hbSym
      expr_mem := hExprEq.symm ▸ hbMem
      valid := hExprEq.symm ▸ hnv
      isInput_eq := hbSym ▸ hnv.isInput_eq
      isOutput_eq := hbSym ▸ hnv.isOutput_eq
      isConstant_eq := hExprEq.symm ▸ hnv.isConstant_eq
      storeAt_eq := hbSym ▸ hnv.storeAt_eq }

end Slinky.Builder
