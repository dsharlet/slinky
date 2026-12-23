/-
Mathematical slice invariance lemmas and `UnitDimsEnvOk` preservation for `removePureDims`.

Proves:
- `unitDimsEnvOk_*` update lemmas across all `Stmt` constructors (`allocate`, `makeBuffer`,
  `cloneBuffer`, `cropDim`, `cropBuffer`, `sliceDim`)
- `SliceStep` / `SliceRel` / `SliceRelList` invariance for:
  - `CellInWrittenRegion`
  - `CallbackPost` (`callbackPost_of_sliceRelList`)
  - `cbSpec` (`cbSpec_of_sliceRelList`, used by `RemovePureDimsConc`)
  - `ValidCallArgs` (`validCallArgs_of_sliceRelList`, used by `RemovePureDimsComplete`)
  - `opSpec` definedness (`opSpec_def_of_sliceRelList`, used by `RemovePureDimsComplete`)
-/

module

public import Slinky.Builder.StmtOpt.RemovePureDims
public import Slinky.Builder.ViewLemmas.Basic
public import Slinky.Builder.InPlace.Refines

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `UnitDimProp`, `UnitDimsEnvOk`, and Update Lemmas -/

/-- A buffer dimension `d` is provably unit-extent (and non-broadcast) whenever `d < b.rank`
    implies either `(b.dim d).min = (b.dim d).max ∧ (b.dim d).stride ≠ 0` or the buffer is already null. -/
def UnitDimProp (b : BufferVal) (d : Nat) : Prop :=
  d < b.rank → ((b.dim d).min = (b.dim d).max ∧ (b.dim d).stride ≠ 0) ∨ b.backing = .none

/-- Every explicit dimension of `b` has non-zero stride (non-broadcast). -/
def NonBroadcastProp (b : BufferVal) : Prop :=
  ∀ dv ∈ b.dims, dv.stride ≠ 0

/-- Runtime soundness invariant for `UnitDimsEnv`: every tracked `(v, d)` refers to a live
    buffer binding in `env` satisfying `UnitDimProp b d`. -/
def UnitDimsEnvOk (env : Env) (uenv : UnitDimsEnv) : Prop :=
  ∀ v d, d ∈ uenv v → ∃ b : BufferVal, env.lookupBuf v = some b ∧ UnitDimProp b d

/-- Runtime soundness invariant for `NonBroadcastEnv`: every tracked `v` refers to a live
    buffer binding in `env` satisfying `NonBroadcastProp b`. -/
def NonBroadcastEnvOk (env : Env) (nb : NonBroadcastEnv) : Prop :=
  ∀ v, nb v = true → ∃ b : BufferVal, env.lookupBuf v = some b ∧ NonBroadcastProp b

theorem unitDimsEnvOk_empty (env : Env) : UnitDimsEnvOk env UnitDimsEnv.empty := by
  intro _ _ h; cases h

theorem nonBroadcastEnvOk_empty (env : Env) : NonBroadcastEnvOk env NonBroadcastEnv.empty := by
  intro _ h; cases h

theorem unitDimsEnvOk_clear {env : Env} {uenv : UnitDimsEnv} (hOk : UnitDimsEnvOk env uenv)
    (v : Var) (val : RuntimeVal) : UnitDimsEnvOk (env.set v val) (uenv.clear v) := by
  intro w d hd
  simp only [UnitDimsEnv.clear] at hd
  by_cases hEq : w = v
  · subst hEq; simp at hd
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hd
    obtain ⟨b, hb, hu⟩ := hOk w d hd
    exact ⟨b, by unfold Env.lookupBuf at hb ⊢; simp [Env.set, hEq, hb], hu⟩

theorem nonBroadcastEnvOk_clear {env : Env} {nb : NonBroadcastEnv} (hOk : NonBroadcastEnvOk env nb)
    (v : Var) (val : RuntimeVal) : NonBroadcastEnvOk (env.set v val) (nb.clear v) := by
  intro w hw
  simp only [NonBroadcastEnv.clear, NonBroadcastEnv.set] at hw
  by_cases hEq : w = v
  · subst hEq; simp at hw
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hw
    obtain ⟨b, hb, hnb⟩ := hOk w hw
    exact ⟨b, by unfold Env.lookupBuf at hb ⊢; simp [Env.set, hEq, hb], hnb⟩

theorem unitDimsEnvOk_set {env : Env} {uenv : UnitDimsEnv} (hOk : UnitDimsEnvOk env uenv)
    (v : Var) (b : BufferVal) (ds : List Nat) (hDs : ∀ d ∈ ds, UnitDimProp b d) :
    UnitDimsEnvOk (env.set v (.buf b)) (uenv.set v ds) := by
  intro w d hd
  simp only [UnitDimsEnv.set] at hd
  by_cases hEq : w = v
  · subst hEq; simp only [beq_self_eq_true, ↓reduceIte] at hd
    exact ⟨b, by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], hDs d hd⟩
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hd
    obtain ⟨b', hb', hu⟩ := hOk w d hd
    exact ⟨b', by unfold Env.lookupBuf at hb' ⊢; simp [Env.set, hEq, hb'], hu⟩

theorem nonBroadcastEnvOk_set {env : Env} {nb : NonBroadcastEnv} (hOk : NonBroadcastEnvOk env nb)
    (v : Var) (b : BufferVal) (flag : Bool) (hFlag : flag = true → NonBroadcastProp b) :
    NonBroadcastEnvOk (env.set v (.buf b)) (nb.set v flag) := by
  intro w hw
  simp only [NonBroadcastEnv.set] at hw
  by_cases hEq : w = v
  · subst hEq; simp only [beq_self_eq_true, ↓reduceIte] at hw
    exact ⟨b, by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], hFlag hw⟩
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hw
    obtain ⟨b', hb', hnb⟩ := hOk w hw
    exact ⟨b', by unfold Env.lookupBuf at hb' ⊢; simp [Env.set, hEq, hb'], hnb⟩

theorem unitDimsEnvOk_clearList_evalLets {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env env₁ : Env} {st st₁ : RuntimeState} {lets : List (Var × Expr)} {uenv : UnitDimsEnv}
    (hOk : UnitDimsEnvOk env uenv)
    (hEv : evalLetExprBindings fnEnv td env st lets = .ok (env₁, st₁)) :
    UnitDimsEnvOk env₁ (uenv.clearList (lets.map Prod.fst)) := by
  induction lets generalizing env st uenv with
  | nil => simp [evalLetExprBindings] at hEv; rcases hEv with ⟨rfl, _⟩; exact hOk
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [evalLetExprBindings, bind, Except.bind] at hEv
    cases h1 : evalExpr fnEnv td env st e with
    | error _ => rw [h1] at hEv; cases hEv
    | ok q =>
      rw [h1] at hEv
      simpa [UnitDimsEnv.clearList, List.map_cons, List.foldl_cons] using ih (unitDimsEnvOk_clear hOk v q.1) hEv

theorem nonBroadcastEnvOk_clearList_evalLets {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env env₁ : Env} {st st₁ : RuntimeState} {lets : List (Var × Expr)} {nb : NonBroadcastEnv}
    (hOk : NonBroadcastEnvOk env nb)
    (hEv : evalLetExprBindings fnEnv td env st lets = .ok (env₁, st₁)) :
    NonBroadcastEnvOk env₁ (nb.clearList (lets.map Prod.fst)) := by
  induction lets generalizing env st nb with
  | nil => simp [evalLetExprBindings] at hEv; rcases hEv with ⟨rfl, _⟩; exact hOk
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [evalLetExprBindings, bind, Except.bind] at hEv
    cases h1 : evalExpr fnEnv td env st e with
    | error _ => rw [h1] at hEv; cases hEv
    | ok q =>
      rw [h1] at hEv
      simpa [NonBroadcastEnv.clearList, List.map_cons, List.foldl_cons] using ih (nonBroadcastEnvOk_clear hOk v q.1) hEv

private theorem dropTrailingBroadcasts_prefix (ds : List DimVal) :
    ∃ suf, ds = dropTrailingBroadcasts ds ++ suf := by
  unfold dropTrailingBroadcasts
  refine ⟨(ds.reverse.takeWhile DimVal.isBroadcast).reverse, ?_⟩
  have h := (List.takeWhile_append_dropWhile (p := DimVal.isBroadcast) (l := ds.reverse)).symm
  have hr := congrArg List.reverse h
  rw [List.reverse_append, List.reverse_reverse] at hr
  exact hr

private theorem dropTrailingBroadcasts_getElem?_eq (ds : List DimVal) {i : Nat}
    (hi : i < (dropTrailingBroadcasts ds).length) :
    (dropTrailingBroadcasts ds)[i]? = ds[i]? := by
  obtain ⟨suf, hEq⟩ := dropTrailingBroadcasts_prefix ds
  conv_rhs => rw [hEq]
  rw [List.getElem?_append_left hi]

private theorem evalIntervalExpr_of_point {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {ivE : IntervalExpr} {iv : Interval}
    (hPt : intervalIsPoint ivE = true)
    (hEv : evalIntervalExpr fnEnv td env st ivE = .ok (iv, st')) :
    iv.min = iv.max := by
  unfold intervalIsPoint at hPt
  rcases ivE with ⟨_ | lo, _ | hi⟩ <;> try (simp at hPt; done)
  simp only [Bool.and_eq_true, exprEq_iff] at hPt; rcases hPt with ⟨rfl, hP⟩
  unfold evalIntervalExpr at hEv; dsimp only [bind, Except.bind] at hEv
  cases h1 : evalIntExpr fnEnv td env st lo with
  | error _ => rw [h1] at hEv; cases hEv
  | ok q1 =>
    rw [h1] at hEv; dsimp only at hEv
    have h2 : evalIntExpr fnEnv td env q1.2 lo = .ok (q1.1, q1.2) :=
      eval_pure_ok_transfer (evalIntExpr_of_isPure (td₁ := td) (st₁ := q1.2) hP) h1
    rw [h2] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩; rfl

private theorem evalIntervalExprWithDefault_of_point {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {ivE : IntervalExpr} {defIv iv : Interval}
    (hPt : intervalIsPoint ivE = true)
    (hEv : evalIntervalExprWithDefault fnEnv td env st ivE defIv = .ok (iv, st')) :
    iv.min = iv.max := by
  unfold intervalIsPoint at hPt
  rcases ivE with ⟨_ | lo, _ | hi⟩ <;> try (simp at hPt; done)
  simp only [Bool.and_eq_true, exprEq_iff] at hPt; rcases hPt with ⟨rfl, hP⟩
  unfold evalIntervalExprWithDefault evalOptIntExpr at hEv; dsimp only [bind, Except.bind] at hEv
  cases h1 : evalIntExpr fnEnv td env st lo with
  | error _ => rw [h1] at hEv; cases hEv
  | ok q1 =>
    rw [h1] at hEv; dsimp only at hEv
    have h2 : evalIntExpr fnEnv td env q1.2 lo = .ok (q1.1, q1.2) :=
      eval_pure_ok_transfer (evalIntExpr_of_isPure (td₁ := td) (st₁ := q1.2) hP) h1
    rw [h2] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩; rfl

private theorem evalDimExprs_point_spec {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {dims : List DimExpr} {rawDims : List DimVal}
    {defSt defFold : Int} (hDefSt : defSt ≠ 0)
    (hEv : evalDimExprs fnEnv td env st dims defSt defFold = .ok (rawDims, st')) :
    rawDims.length = dims.length ∧
    ∀ (i : Nat) (de : DimExpr) (dv : DimVal),
      dims[i]? = some de → rawDims[i]? = some dv →
      (intervalIsPoint de.bounds = true → dv.min = dv.max) ∧
      (dimHasNonZeroStride de = true → dv.stride ≠ 0) := by
  unfold evalDimExprs at hEv
  suffices ∀ (acc : List DimVal) (ds : List DimExpr) (s s' : RuntimeState) (res : List DimVal),
      ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td env s d defSt defFold; .ok (a ++ [dv], s')) (acc, s) = .ok (res, s') →
      res.length = acc.length + ds.length ∧
      (∀ i, i < acc.length → res[i]? = acc[i]?) ∧
      (∀ i de dv, ds[i]? = some de → res[acc.length + i]? = some dv →
        (intervalIsPoint de.bounds = true → dv.min = dv.max) ∧
        (dimHasNonZeroStride de = true → dv.stride ≠ 0)) by
    obtain ⟨hLen, _, hPt⟩ := this [] dims st st' rawDims hEv
    exact ⟨by simpa using hLen, fun i de dv h1 h2 => hPt i de dv h1 (by simpa using h2)⟩
  intro acc ds; induction ds generalizing acc with
  | nil =>
    intro s s' res h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, _⟩; exact ⟨by simp, fun _ _ => rfl, fun _ _ _ h1 => by cases h1⟩
  | cons d rest ih =>
    intro s s' res h; simp only [List.foldlM_cons, bind, Except.bind] at h
    cases hd : evalDimExpr fnEnv td env s d defSt defFold with
    | error _ => rw [hd] at h; cases h
    | ok q =>
      rw [hd] at h; dsimp only at h
      obtain ⟨hLen, hAcc, hRest⟩ := ih (acc ++ [q.1]) q.2 s' res h
      have hLen' : res.length = acc.length + (d :: rest).length := by simp at hLen ⊢; omega
      refine ⟨hLen', fun i hi => ?_, fun i de dv h1 h2 => ?_⟩
      · have := hAcc i (by simp; omega); rwa [List.getElem?_append_left hi] at this
      · cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at h1; subst h1
          have hAt := hAcc acc.length (by simp)
          simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero] at hAt
          rw [Nat.add_zero, hAt, Option.some.injEq] at h2; subst h2
          unfold evalDimExpr at hd; dsimp only [bind, Except.bind] at hd
          cases hIv : evalIntervalExpr fnEnv td env s d.bounds with
          | error _ => rw [hIv] at hd; cases hd
          | ok q1 =>
            rw [hIv] at hd; dsimp only at hd
            cases hSt : evalOptIntExpr fnEnv td env q1.2 d.stride defSt with
            | error _ => rw [hSt] at hd; cases hd
            | ok q2 =>
              rw [hSt] at hd; dsimp only at hd
              cases hF : evalOptIntExpr fnEnv td env q2.2 d.foldFactor defFold with
              | error _ => rw [hF] at hd; cases hd
              | ok q3 =>
                rw [hF] at hd; simp only [Except.ok.injEq] at hd
                have hQ : q = ({ min := q1.1.min, max := q1.1.max, stride := q2.1, foldFactor := q3.1 }, q3.2) := hd.symm
                rw [hQ]; dsimp only
                constructor
                · intro hPt; exact evalIntervalExpr_of_point hPt hIv
                · intro hNz; unfold dimHasNonZeroStride at hNz
                  cases hDs : d.stride with
                  | none =>
                    rw [hDs] at hSt; simp only [evalOptIntExpr, Except.ok.injEq] at hSt
                    have hFst := congrArg Prod.fst hSt; rw [← hFst]; exact hDefSt
                  | some se =>
                    rw [hDs] at hNz hSt
                    cases se with
                    | const k =>
                      simp only [bne_iff_ne, ne_eq] at hNz
                      simp only [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind, Except.ok.injEq] at hSt
                      have hFst := congrArg Prod.fst hSt; rw [← hFst]; exact hNz
                    | _ => simp at hNz
        | succ k =>
          simp only [List.getElem?_cons_succ] at h1
          have h2' : res[(acc ++ [q.1]).length + k]? = some dv := by
            simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using h2
          exact hRest k de dv h1 h2'

theorem nonBroadcastProp_of_evalDimExprs {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {dims : List DimExpr} {rawDims : List DimVal}
    {defFold : Int} {b : BufferVal}
    (hEv : evalDimExprs fnEnv td env st dims 1 defFold = .ok (rawDims, st'))
    (hDims : b.dims = dropTrailingBroadcasts rawDims)
    (hAll : dims.all dimHasNonZeroStride = true) :
    NonBroadcastProp b := by
  obtain ⟨hLen, hSpec⟩ := evalDimExprs_point_spec (by omega) hEv
  intro dv hdv
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdv
  have hDropLt : i < (dropTrailingBroadcasts rawDims).length := by rwa [← hDims]
  have hRawLt : i < rawDims.length := by
    obtain ⟨suf, hEq⟩ := dropTrailingBroadcasts_prefix rawDims
    have := congrArg List.length hEq; simp at this; omega
  have hDimLt : i < dims.length := by omega
  have hGet : b.dims[i]? = rawDims[i]? := by
    rw [hDims, dropTrailingBroadcasts_getElem?_eq rawDims hDropLt]
  rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hRawLt, Option.some.injEq] at hGet
  rw [hGet]
  exact (hSpec i dims[i] rawDims[i] (List.getElem?_eq_getElem hDimLt) (List.getElem?_eq_getElem hRawLt)).2
    (List.all_eq_true.mp hAll _ (List.getElem_mem hDimLt))

theorem unitDimProp_of_pointDimIndices {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {dims : List DimExpr} {rawDims : List DimVal}
    {defFold : Int} {b : BufferVal}
    (hEv : evalDimExprs fnEnv td env st dims 1 defFold = .ok (rawDims, st'))
    (hDims : b.dims = dropTrailingBroadcasts rawDims) :
    ∀ d ∈ pointDimIndices dims, UnitDimProp b d := by
  obtain ⟨hLen, hPt⟩ := evalDimExprs_point_spec (by omega) hEv
  intro d hd hLt
  unfold pointDimIndices at hd
  rw [List.mem_filterMap] at hd
  rcases hd with ⟨⟨de, i⟩, hMem, hSome⟩
  dsimp only at hSome
  split at hSome
  · rename_i hCond
    injection hSome with hEq
    subst hEq
    simp only [Bool.and_eq_true] at hCond
    have hZ := List.mem_zipIdx hMem
    have hiLt : i < dims.length := by omega
    have hDeEq : de = dims[i] := by
      have hGet : dims.zipIdx[i]'(by simp; omega) = (dims[i], i) := by simp [List.getElem_zipIdx]
      rcases List.getElem_of_mem hMem with ⟨j, hj, hAt⟩
      have hjIdx : (dims.zipIdx[j]'hj).2 = j := by simp [List.getElem_zipIdx]
      rw [hAt] at hjIdx; subst hjIdx
      rw [hGet] at hAt; exact (Prod.mk.inj hAt).1.symm
    subst hDeEq
    left
    have hDropLt : i < (dropTrailingBroadcasts rawDims).length := by unfold BufferVal.rank at hLt; rwa [hDims] at hLt
    have hRawLt : i < rawDims.length := by omega
    have hDimGet : b.dims[i]? = some rawDims[i] := by
      rw [hDims, dropTrailingBroadcasts_getElem?_eq rawDims hDropLt, List.getElem?_eq_getElem hRawLt]
    have hEqDim : b.dim i = rawDims[i] := by
      unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, hDimGet]; rfl
    rw [hEqDim]
    have hS := hPt i dims[i] rawDims[i] (List.getElem?_eq_getElem hiLt) (List.getElem?_eq_getElem hRawLt)
    exact ⟨hS.1 hCond.1, hS.2 hCond.2⟩
  · cases hSome

theorem nonBroadcastProp_cropDim {b : BufferVal} {dim : Nat} {lo hi : Int}
    (hNb : NonBroadcastProp b) : NonBroadcastProp (b.cropDim dim lo hi) := by
  intro dv hdv
  by_cases hDimLt : dim < b.dims.length
  · simp only [BufferVal.cropDim, hDimLt, ↓reduceDIte] at hdv
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdv
    by_cases hEq : i = dim
    · subst hEq; simp only [List.getElem_set_self]
      exact hNb _ (List.getElem_mem hDimLt)
    · rw [List.getElem_set_ne (Ne.symm hEq)]
      exact hNb _ (List.getElem_mem (by simp at hi; omega))
  · simp only [BufferVal.cropDim, hDimLt, ↓reduceDIte] at hdv
    exact hNb dv hdv

theorem nonBroadcastProp_cropBuffer {b : BufferVal} {bounds : List (Option Int × Option Int)}
    (hNb : NonBroadcastProp b) : NonBroadcastProp (b.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      NonBroadcastProp cur →
      NonBroadcastProp (xs.foldl (fun c ((lo?, hi?), i) =>
        if lo?.isSome || hi?.isSome then c.cropDim i (lo?.getD (c.dim i).min) (hi?.getD (c.dim i).max) else c) cur) from
    this bounds.zipIdx b hNb
  intro xs; induction xs with
  | nil => exact fun _ h => h
  | cons p rest ih =>
    intro cur hCur; rcases p with ⟨⟨lo?, hi?⟩, i⟩; simp only [List.foldl_cons]
    split
    · exact ih _ (nonBroadcastProp_cropDim hCur)
    · exact ih _ hCur

theorem nonBroadcastProp_sliceDim {b : BufferVal} {dim : Nat} {atVal : Int}
    (hNb : NonBroadcastProp b) : NonBroadcastProp (b.sliceDim dim atVal) := by
  intro dv hdv
  by_cases hDimLt : dim < b.dims.length
  · simp only [BufferVal.sliceDim, hDimLt, ↓reduceDIte] at hdv
    exact hNb dv (List.mem_of_mem_eraseIdx hdv)
  · simp only [BufferVal.sliceDim, hDimLt, ↓reduceDIte] at hdv
    exact hNb dv hdv

theorem nonBroadcastProp_sliceBuffer {b : BufferVal} {vals : List (Option Int)}
    (hNb : NonBroadcastProp b) : NonBroadcastProp (b.sliceBuffer vals) := by
  unfold BufferVal.sliceBuffer
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      NonBroadcastProp cur →
      NonBroadcastProp (xs.foldl (fun c (at?, d) => match at? with | some v => c.sliceDim d v | none => c) cur) from
    this vals.zipIdx.reverse b hNb
  intro xs; induction xs with
  | nil => exact fun _ h => h
  | cons p rest ih =>
    intro cur hCur; rcases p with ⟨at?, d⟩; simp only [List.foldl_cons]
    cases at? with
    | none => exact ih cur hCur
    | some v => exact ih _ (nonBroadcastProp_sliceDim hCur)

theorem unitDimProp_cropDim_preserved {b : BufferVal} {dim d : Nat} {lo hi : Int}
    (hU : UnitDimProp b d) : UnitDimProp (b.cropDim dim lo hi) d := by
  intro hLt
  by_cases hDimLt : dim < b.dims.length
  · simp only [BufferVal.cropDim, BufferVal.rank, hDimLt, ↓reduceDIte, List.length_set] at hLt ⊢
    rcases hU hLt with ⟨hEq, hNz⟩ | hNull
    · by_cases hEqD : d = dim
      · subst hEqD
        have hDimEq : b.dims[d].min = b.dims[d].max ∧ b.dims[d].stride ≠ 0 := by
          unfold BufferVal.dim at hEq hNz
          rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hDimLt] at hEq hNz
          exact ⟨hEq, hNz⟩
        by_cases hIn : lo ≤ b.dims[d].min ∧ b.dims[d].min ≤ hi
        · left
          have hGet : (b.dims.set d { b.dims[d] with min := max lo b.dims[d].min, max := min hi b.dims[d].max })[d]? =
              some { b.dims[d] with min := max lo b.dims[d].min, max := min hi b.dims[d].max } := by
            simp [List.getElem?_set_self hDimLt]
          simp only [BufferVal.dim, List.getD_eq_getElem?_getD, hGet, Option.getD_some]
          exact ⟨by omega, hDimEq.2⟩
        · right
          have hEmp : min hi b.dims[d].max < max lo b.dims[d].min := by omega
          simp [hEmp]
      · left
        have hGet : (b.dims.set dim { b.dims[dim] with min := max lo b.dims[dim].min, max := min hi b.dims[dim].max })[d]? = b.dims[d]? :=
          List.getElem?_set_ne (Ne.symm hEqD)
        unfold BufferVal.dim at hEq hNz ⊢
        rw [List.getD_eq_getElem?_getD, hGet, ← List.getD_eq_getElem?_getD]
        exact ⟨hEq, hNz⟩
    · right; simp [hNull]
  · simp only [BufferVal.cropDim, hDimLt, ↓reduceDIte] at hLt ⊢
    exact hU hLt

theorem unitDimProp_cropDim_point {b : BufferVal} {dim : Nat} {v : Int}
    (hNb : NonBroadcastProp b) :
    UnitDimProp (b.cropDim dim v v) dim := by
  intro hLt
  by_cases hDimLt : dim < b.dims.length
  · simp only [BufferVal.cropDim, BufferVal.rank, hDimLt, ↓reduceDIte, List.length_set] at hLt ⊢
    by_cases hIn : b.dims[dim].min ≤ v ∧ v ≤ b.dims[dim].max
    · left
      have hGet : (b.dims.set dim { b.dims[dim] with min := max v b.dims[dim].min, max := min v b.dims[dim].max })[dim]? =
          some { b.dims[dim] with min := max v b.dims[dim].min, max := min v b.dims[dim].max } := by
        simp [List.getElem?_set_self hDimLt]
      simp only [BufferVal.dim, List.getD_eq_getElem?_getD, hGet, Option.getD_some]
      exact ⟨by omega, hNb _ (List.getElem_mem hDimLt)⟩
    · right
      have hEmp : min v b.dims[dim].max < max v b.dims[dim].min := by omega
      simp [hEmp]
  · simp only [BufferVal.cropDim, BufferVal.rank, hDimLt, ↓reduceDIte] at hLt

theorem unitDimProp_cropDim_step {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st₁ : RuntimeState} {b : BufferVal} {dim : Nat}
    {bounds : IntervalExpr} {iv : Interval} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv} {src : Var}
    (hSrc : env.lookupBuf src = some b) (hOk : UnitDimsEnvOk env uenv) (hNbOk : NonBroadcastEnvOk env nb)
    (hEv : evalIntervalExprWithDefault fnEnv td env st bounds (b.dim dim).bounds = .ok (iv, st₁)) :
    ∀ d ∈ (if intervalIsPoint bounds && nb src then dim :: uenv src else uenv src),
      UnitDimProp (b.cropDim dim iv.min iv.max) d := by
  intro d hd
  split at hd
  · rename_i hCond
    simp only [Bool.and_eq_true] at hCond
    have hEq := evalIntervalExprWithDefault_of_point hCond.1 hEv
    rcases List.mem_cons.mp hd with rfl | hOld
    · obtain ⟨b', hb', hNb⟩ := hNbOk src hCond.2
      rw [hSrc, Option.some.injEq] at hb'; subst hb'
      rw [hEq]; exact unitDimProp_cropDim_point hNb
    · obtain ⟨b', hb', hU⟩ := hOk src d hOld
      rw [hSrc, Option.some.injEq] at hb'; subst hb'
      exact unitDimProp_cropDim_preserved hU
  · obtain ⟨b', hb', hU⟩ := hOk src d hd
    rw [hSrc, Option.some.injEq] at hb'; subst hb'
    exact unitDimProp_cropDim_preserved hU

private theorem evalOptIntervalExpr_of_point {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {ivE : IntervalExpr} {p : Option Int × Option Int}
    (hPt : intervalIsPoint ivE = true)
    (hEv : evalOptIntervalExpr fnEnv td env st ivE = .ok (p, st')) :
    ∃ v : Int, p = (some v, some v) := by
  unfold intervalIsPoint at hPt
  rcases ivE with ⟨_ | lo, _ | hi⟩ <;> try (simp at hPt; done)
  simp only [Bool.and_eq_true, exprEq_iff] at hPt; rcases hPt with ⟨rfl, hP⟩
  unfold evalOptIntervalExpr at hEv; dsimp only [bind, Except.bind] at hEv
  cases h1 : evalIntExpr fnEnv td env st lo with
  | error _ => rw [h1] at hEv; cases hEv
  | ok q1 =>
    rw [h1] at hEv; dsimp only at hEv
    have h2 : evalIntExpr fnEnv td env q1.2 lo = .ok (q1.1, q1.2) :=
      eval_pure_ok_transfer (evalIntExpr_of_isPure (td₁ := td) (st₁ := q1.2) hP) h1
    rw [h2] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, _⟩; exact ⟨q1.1, rfl⟩

private theorem evalOptIntervalList_point_spec {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {bounds : BoxExpr} {evalBounds : List (Option Int × Option Int)}
    (hEv : evalOptIntervalList fnEnv td env st bounds = .ok (evalBounds, st')) :
    evalBounds.length = bounds.length ∧
    ∀ (i : Nat) (ivE : IntervalExpr) (p : Option Int × Option Int),
      bounds[i]? = some ivE → evalBounds[i]? = some p → intervalIsPoint ivE = true →
      ∃ v : Int, p = (some v, some v) := by
  unfold evalOptIntervalList at hEv
  suffices ∀ (acc : List (Option Int × Option Int)) (bs : BoxExpr) (s s' : RuntimeState) (res : List (Option Int × Option Int)),
      bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td env s iv; .ok (a ++ [p], s')) (acc, s) = .ok (res, s') →
      res.length = acc.length + bs.length ∧
      (∀ i, i < acc.length → res[i]? = acc[i]?) ∧
      (∀ i ivE p, bs[i]? = some ivE → res[acc.length + i]? = some p → intervalIsPoint ivE = true →
        ∃ v : Int, p = (some v, some v)) by
    obtain ⟨hLen, _, hPt⟩ := this [] bounds st st' evalBounds hEv
    exact ⟨by simpa using hLen, fun i ivE p h1 h2 h3 => hPt i ivE p h1 (by simpa using h2) h3⟩
  intro acc bs; induction bs generalizing acc with
  | nil =>
    intro s s' res h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, _⟩; exact ⟨by simp, fun _ _ => rfl, fun _ _ _ h1 => by cases h1⟩
  | cons b rest ih =>
    intro s s' res h; simp only [List.foldlM_cons, bind, Except.bind] at h
    cases hb : evalOptIntervalExpr fnEnv td env s b with
    | error _ => rw [hb] at h; cases h
    | ok q =>
      rw [hb] at h; dsimp only at h
      obtain ⟨hLen, hAcc, hRest⟩ := ih (acc ++ [q.1]) q.2 s' res h
      have hLen' : res.length = acc.length + (b :: rest).length := by simp at hLen ⊢; omega
      refine ⟨hLen', fun i hi => ?_, fun i ivE p h1 h2 hPt => ?_⟩
      · have := hAcc i (by simp; omega); rwa [List.getElem?_append_left hi] at this
      · cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at h1; subst h1
          have hAt := hAcc acc.length (by simp)
          simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero] at hAt
          rw [Nat.add_zero, hAt, Option.some.injEq] at h2; subst h2
          exact evalOptIntervalExpr_of_point hPt hb
        | succ k =>
          simp only [List.getElem?_cons_succ] at h1
          have h2' : res[(acc ++ [q.1]).length + k]? = some p := by
            simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using h2
          exact hRest k ivE p h1 h2' hPt

theorem unitDimProp_cropBuffer_step {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st₁ : RuntimeState} {b : BufferVal} {bounds : BoxExpr}
    {evalBounds : List (Option Int × Option Int)} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv} {src : Var}
    (hSrc : env.lookupBuf src = some b) (hOk : UnitDimsEnvOk env uenv) (hNbOk : NonBroadcastEnvOk env nb)
    (hEv : evalOptIntervalList fnEnv td env st bounds = .ok (evalBounds, st₁)) :
    ∀ d ∈ (if nb src then pointBoxIndices bounds ++ uenv src else uenv src),
      UnitDimProp (b.cropBuffer evalBounds) d := by
  have hFoldPres : ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal) (d : Nat),
      UnitDimProp cur d →
      UnitDimProp (xs.foldl (fun c ((lo?, hi?), i) =>
        if lo?.isSome || hi?.isSome then c.cropDim i (lo?.getD (c.dim i).min) (hi?.getD (c.dim i).max) else c) cur) d := by
    intro xs; induction xs with
    | nil => exact fun _ _ h => h
    | cons p rest ih =>
      intro cur d hU; rcases p with ⟨⟨lo?, hi?⟩, i⟩; simp only [List.foldl_cons]
      split
      · exact ih _ d (unitDimProp_cropDim_preserved hU)
      · exact ih _ d hU
  have hFoldHit : ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal) (d : Nat) (v : Int),
      NonBroadcastProp cur →
      ((some v, some v), d) ∈ xs →
      UnitDimProp (xs.foldl (fun c ((lo?, hi?), i) =>
        if lo?.isSome || hi?.isSome then c.cropDim i (lo?.getD (c.dim i).min) (hi?.getD (c.dim i).max) else c) cur) d := by
    intro xs; induction xs with
    | nil => intro _ _ _ _ h; cases h
    | cons p rest ih =>
      intro cur d v hNb hMem; rcases p with ⟨⟨lo?, hi?⟩, i⟩; simp only [List.foldl_cons]
      rcases List.mem_cons.mp hMem with hEq | hTail
      · injection hEq with hP hI; injection hP with hLo hHi; subst hLo; subst hHi; subst hI
        simp only [Option.isSome_some, Bool.or_self, ↓reduceIte, Option.getD_some]
        exact hFoldPres rest _ d (unitDimProp_cropDim_point hNb)
      · split
        · exact ih _ d v (nonBroadcastProp_cropDim hNb) hTail
        · exact ih _ d v hNb hTail
  intro d hd
  split at hd
  · rename_i hNbFlag
    rcases List.mem_append.mp hd with hPtMem | hOld
    · obtain ⟨b', hb', hNb⟩ := hNbOk src hNbFlag
      rw [hSrc, Option.some.injEq] at hb'; subst hb'
      unfold pointBoxIndices at hPtMem; rw [List.mem_filterMap] at hPtMem
      rcases hPtMem with ⟨⟨ivE, i⟩, hMem, hSome⟩
      dsimp only at hSome
      split at hSome
      · rename_i hPtIv
        injection hSome with hEq
        subst hEq
        have hZ := List.mem_zipIdx hMem
        have hiLt : i < bounds.length := by omega
        have hIvEq : ivE = bounds[i] := by
          rcases List.getElem_of_mem hMem with ⟨j, hj, hAt⟩
          have hjIdx : (bounds.zipIdx[j]'hj).2 = j := by simp [List.getElem_zipIdx]
          rw [hAt] at hjIdx; subst hjIdx
          have hGet : bounds.zipIdx[i]'(by simp; omega) = (bounds[i], i) := by simp [List.getElem_zipIdx]
          rw [hGet] at hAt; exact (Prod.mk.inj hAt).1.symm
        subst hIvEq
        obtain ⟨hLen, hPt⟩ := evalOptIntervalList_point_spec hEv
        have hiE : i < evalBounds.length := by omega
        obtain ⟨v, hv⟩ := hPt i bounds[i] evalBounds[i] (List.getElem?_eq_getElem hiLt) (List.getElem?_eq_getElem hiE) hPtIv
        have hInZip : ((some v, some v), i) ∈ evalBounds.zipIdx := by
          have hG : evalBounds.zipIdx[i]'(by simp; omega) = (evalBounds[i], i) := by
            simp [List.getElem_zipIdx]
          rw [← hv]
          exact hG ▸ List.getElem_mem (l := evalBounds.zipIdx) (n := i) (by simp; omega)
        exact hFoldHit evalBounds.zipIdx b i v hNb hInZip
      · cases hSome
    · obtain ⟨b', hb', hU⟩ := hOk src d hOld
      rw [hSrc, Option.some.injEq] at hb'; subst hb'
      exact hFoldPres evalBounds.zipIdx b d hU
  · obtain ⟨b', hb', hU⟩ := hOk src d hd
    rw [hSrc, Option.some.injEq] at hb'; subst hb'
    exact hFoldPres evalBounds.zipIdx b d hU

theorem unitDimProp_sliceDim_lt {b : BufferVal} {dim d : Nat} {atVal : Int}
    (hLtDim : d < dim) (hU : UnitDimProp b d) : UnitDimProp (b.sliceDim dim atVal) d := by
  intro hLt
  by_cases hDimLt : dim < b.dims.length
  · simp only [BufferVal.sliceDim, BufferVal.rank, hDimLt, ↓reduceDIte] at hLt ⊢
    have hLtOrig : d < b.rank := by unfold BufferVal.rank; omega
    rcases hU hLtOrig with ⟨hEq, hNz⟩ | hNull
    · left
      unfold BufferVal.dim at hEq hNz ⊢
      rw [List.getD_eq_getElem?_getD, List.getElem?_eraseIdx_of_lt hLtDim, ← List.getD_eq_getElem?_getD]
      exact ⟨hEq, hNz⟩
    · right; simp [hNull]
  · simp only [BufferVal.sliceDim, hDimLt, ↓reduceDIte] at hLt ⊢
    exact hU hLt

private theorem eraseDups_props {α : Type _} [BEq α] [LawfulBEq α] (l : List α) :
    l.eraseDups.Nodup ∧ ∀ x ∈ l.eraseDups, x ∈ l := by
  unfold List.eraseDups List.eraseDupsBy
  suffices ∀ (xs acc : List α), acc.Nodup →
      (List.eraseDupsBy.loop (fun x1 x2 => x1 == x2) xs acc).Nodup ∧
      ∀ x ∈ List.eraseDupsBy.loop (fun x1 x2 => x1 == x2) xs acc, x ∈ xs ∨ x ∈ acc by
    have ⟨hN, hM⟩ := this l [] List.nodup_nil
    exact ⟨hN, fun x hx => (hM x hx).resolve_right (by simp)⟩
  intro xs; induction xs with
  | nil =>
    intro acc hAcc
    simp only [List.eraseDupsBy.loop]
    exact ⟨List.nodup_reverse.mpr hAcc, fun x hx => Or.inr (List.mem_reverse.mp hx)⟩
  | cons x rest ih =>
    intro acc hAcc
    rw [List.eraseDupsBy.loop]
    split
    · have ⟨hN, hM⟩ := ih acc hAcc
      exact ⟨hN, fun z hz => (hM z hz).elim (fun h => Or.inl (List.mem_cons_of_mem _ h)) Or.inr⟩
    · rename_i hNotAny
      have hNotMem : x ∉ acc := fun hm => by
        have hT := List.any_eq_true.mpr ⟨x, hm, beq_self_eq_true x⟩
        rw [hNotAny] at hT; cases hT
      have ⟨hN, hM⟩ := ih (x :: acc) (List.nodup_cons.mpr ⟨hNotMem, hAcc⟩)
      refine ⟨hN, fun z hz => ?_⟩
      rcases hM z hz with hr | ha
      · exact Or.inl (List.mem_cons_of_mem _ hr)
      · rcases List.mem_cons.mp ha with rfl | ha'
        · exact Or.inl List.mem_cons_self
        · exact Or.inr ha'

theorem sliceableDims_spec (uenv : UnitDimsEnv) (mr : Nat) (o : Var) :
    (∀ d ∈ sliceableDims uenv mr o, d ∈ uenv o ∧ mr ≤ d) ∧
    (sliceableDims uenv mr o).Pairwise (· < ·) := by
  unfold sliceableDims
  have hEd := eraseDups_props ((uenv o).filter (· ≥ mr))
  have hPerm : (((uenv o).filter (· ≥ mr)).eraseDups.mergeSort (· ≤ ·)).Perm
      (((uenv o).filter (· ≥ mr)).eraseDups) := List.mergeSort_perm _ _
  have hNodup : (((uenv o).filter (· ≥ mr)).eraseDups.mergeSort (· ≤ ·)).Nodup :=
    hPerm.nodup_iff.mpr hEd.1
  have hLe : (((uenv o).filter (· ≥ mr)).eraseDups.mergeSort (· ≤ ·)).Pairwise (fun a b => decide (a ≤ b) = true) :=
    List.pairwise_mergeSort (le := fun a b => decide (a ≤ b))
      (fun a b c hab hbc => by simp only [decide_eq_true_eq] at hab hbc ⊢; omega)
      (fun a b => by simp only [decide_eq_true_eq, Bool.or_eq_true]; omega) _
  constructor
  · intro d hd
    have hMem := hEd.2 d (hPerm.subset hd)
    simpa [List.mem_filter, ge_iff_le] using hMem
  · exact (hLe.and hNodup).imp fun ⟨hle, hne⟩ => by
      simp only [decide_eq_true_eq] at hle; omega

/-! ### Section 2: `SliceStep`, `SliceRel`, and Mathematical Invariance -/

/-- Single provably-unit dimension slice at `d ≥ mr`. -/
inductive SliceStep (mr : Nat) : BufferVal → BufferVal → Prop where
  | mk {b : BufferVal} {d : Nat} :
      mr ≤ d → UnitDimProp b d → SliceStep mr b (b.sliceDim d (b.dim d).min)

/-- Reflexive-transitive multi-dimension unit slicing above `mr`. -/
abbrev SliceRel (mr : Nat) (bOrig bOpt : BufferVal) : Prop :=
  Relation.ReflTransGen (SliceStep mr) bOrig bOpt

/-- Pointwise `SliceRel` on two output buffer lists. -/
def SliceRelList (mr : Nat) (outOrig outOpt : List BufferVal) : Prop :=
  outOrig.length = outOpt.length ∧
  ∀ (j : Nat) (bOrig bOpt : BufferVal),
    outOrig[j]? = some bOrig → outOpt[j]? = some bOpt → SliceRel mr bOrig bOpt

theorem sliceStep_backing {mr : Nat} {b b' : BufferVal} (h : SliceStep mr b b') :
    b'.backing = b.backing := by
  cases h with
  | @mk d _ hU =>
    by_cases hd : d < b.dims.length
    · rw [sliceDim_backing_eq_iff hd]
      rcases hU hd with ⟨hEq, _⟩ | hNull
      · have hMinMax : b.dims[d].min = b.dims[d].max := by
          unfold BufferVal.dim at hEq; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd] at hEq; exact hEq
        have hCont : b.dims[d].contains (b.dim d).min = true := by
          unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]
          simp [DimVal.contains, hMinMax]
        simp [hCont]
      · simp [hNull]
    · simp [BufferVal.sliceDim, hd]

theorem sliceRel_backing {mr : Nat} {b b' : BufferVal} (h : SliceRel mr b b') :
    b'.backing = b.backing := by
  induction h with
  | refl => rfl
  | tail _ hs ih => exact (sliceStep_backing hs).trans ih

theorem sliceStep_isEmpty {mr : Nat} {b b' : BufferVal} (h : SliceStep mr b b')
    (hNN : b.backing ≠ .none) : b'.isEmpty = b.isEmpty := by
  cases h with
  | @mk d _ hU =>
    by_cases hd : d < b.dims.length
    · have ⟨hEq, _⟩ := (hU hd).resolve_right hNN
      have hNotEmp : b.dims[d].isEmpty = false := by
        have : b.dims[d].min = b.dims[d].max := by
          unfold BufferVal.dim at hEq; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd] at hEq; exact hEq
        simp [DimVal.isEmpty]; omega
      unfold BufferVal.isEmpty BufferVal.sliceDim; simp only [hd, ↓reduceDIte]
      apply Bool.eq_iff_iff.mpr
      simp only [List.any_eq_true]
      constructor
      · rintro ⟨dv, hdv, he⟩; exact ⟨dv, List.mem_of_mem_eraseIdx hdv, he⟩
      · rintro ⟨dv, hdv, he⟩
        obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdv
        have hLenEr : (b.dims.eraseIdx d).length = b.dims.length - 1 := List.length_eraseIdx_of_lt hd
        by_cases hid : i = d
        · subst hid; rw [hNotEmp] at he; cases he
        · by_cases hlt : i < d
          · refine ⟨b.dims[i], ?_, he⟩
            have hGet := List.getElem_eraseIdx_of_lt (l := b.dims) (i := d) (j := i) (by omega) hlt
            exact hGet ▸ List.getElem_mem (by omega)
          · refine ⟨b.dims[i], ?_, he⟩
            have hGet := List.getElem_eraseIdx_of_ge (l := b.dims) (i := d) (j := i - 1) (by omega) (by omega)
            have hEqI : i - 1 + 1 = i := by omega
            simp only [hEqI] at hGet
            exact hGet ▸ List.getElem_mem (by omega)
    · simp [BufferVal.sliceDim, hd]

theorem sliceRel_isEmpty {mr : Nat} {b b' : BufferVal} (h : SliceRel mr b b')
    (hNN : b.backing ≠ .none) : b'.isEmpty = b.isEmpty := by
  induction h with
  | refl => rfl
  | @tail bMid _ hPre hs ih => exact (sliceStep_isEmpty hs (by rw [sliceRel_backing hPre]; exact hNN)).trans ih

theorem sliceStep_nonSelfAliased {mr : Nat} {b b' : BufferVal} (h : SliceStep mr b b')
    (hNsa : NonSelfAliased b) : NonSelfAliased b' := by
  cases h with
  | @mk d _ _ =>
    unfold BufferVal.sliceDim; split
    · intro dv hdv; exact hNsa dv (List.mem_of_mem_eraseIdx hdv)
    · exact hNsa

theorem sliceRel_nonSelfAliased {mr : Nat} {b b' : BufferVal} (h : SliceRel mr b b')
    (hNsa : NonSelfAliased b) : NonSelfAliased b' := by
  induction h with
  | refl => exact hNsa
  | tail _ hs ih => exact sliceStep_nonSelfAliased hs ih

/-- Forward coordinate witness: for `c` inside `b`, erasing dim `d` yields a coordinate `c'`
    inside `b.sliceDim d (b.dim d).min` with `insertCoordAt d (b.dim d).min c'` agreeing with `c`
    at every index. -/
private theorem sliceStep_coord_fwd {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (hMinMax : (b.dim d).min = (b.dim d).max) (hNz : (b.dim d).stride ≠ 0) {c : Coord} (hC : b.ContainsCoord c) :
    let c' := c.eraseIdx d
    (b.sliceDim d (b.dim d).min).ContainsCoord c' ∧
    (∀ k, (insertCoordAt d (b.dim d).min c').getD k 0 = c.getD k 0) := by
  have hAt : c.getD d 0 = (b.dim d).min := by
    have hIn := hC d b.dims[d] (List.getElem?_eq_getElem hd)
    simp only [DimVal.Contains] at hIn
    have hDimEq : b.dims[d].min = b.dims[d].max ∧ b.dims[d].stride ≠ 0 := by
      unfold BufferVal.dim at hMinMax hNz
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd] at hMinMax hNz
      exact ⟨hMinMax, hNz⟩
    rcases hIn with hZ | ⟨hLo, hHi⟩
    · exact absurd hZ hDimEq.2
    · simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd, Option.getD_some] at hLo hHi ⊢
      omega
  have hAgree : ∀ k, (insertCoordAt d (b.dim d).min (c.eraseIdx d)).getD k 0 = c.getD k 0 := by
    intro k
    by_cases hlt : k < d
    · rw [insertCoordAt_getD_lt hlt]
      simp only [List.getD_eq_getElem?_getD, List.getElem?_eraseIdx_of_lt hlt]
    · by_cases heq : k = d
      · subst heq; rw [insertCoordAt_getD_eq, hAt]
      · rw [insertCoordAt_getD_gt (by omega)]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_eraseIdx_of_ge (show d ≤ k - 1 by omega),
          show k - 1 + 1 = k by omega]
  have hCIns : b.ContainsCoord (insertCoordAt d (b.dim d).min (c.eraseIdx d)) :=
    (ContainsCoord_congr b fun k _ => hAgree k).mpr hC
  exact ⟨((sliceDim_containsCoord_iff hd (b.dim d).min (c.eraseIdx d)).mpr hCIns).1, hAgree⟩

private theorem foldl_axisTerms_congr (ts : List (Nat × Int)) {c₁ c₂ : Coord}
    (hAg : ∀ k, c₁.getD k 0 = c₂.getD k 0) (init : Int) :
    ts.foldl (fun acc (k, s) => acc + s * c₁.getD k 0) init =
    ts.foldl (fun acc (k, s) => acc + s * c₂.getD k 0) init := by
  induction ts generalizing init with
  | nil => rfl
  | cons p rest ih => simp only [List.foldl_cons, hAg p.1]; exact ih _

/-- For any single `SliceStep`, every coordinate of `b` corresponds to a coordinate of `b'` with
    the exact same `toAllocCoord`, `readBuf`, and prefix `< mr` (and vice versa). -/
theorem sliceStep_coord_bijection {mr : Nat} {b b' : BufferVal} (h : SliceStep mr b b')
    (hNN : b.backing ≠ .none) :
    (∀ c : Coord, b.ContainsCoord c →
      ∃ c' : Coord, b'.ContainsCoord c' ∧ b'.toAllocCoord c' = b.toAllocCoord c ∧
        (∀ k < mr, c'.getD k 0 = c.getD k 0)) ∧
    (∀ c' : Coord, b'.ContainsCoord c' →
      ∃ c : Coord, b.ContainsCoord c ∧ b.toAllocCoord c = b'.toAllocCoord c' ∧
        (∀ k < mr, c.getD k 0 = c'.getD k 0)) := by
  cases h with
  | @mk d hMr hU =>
    by_cases hd : d < b.dims.length
    · have ⟨hMinMax, hNz⟩ := (hU hd).resolve_right hNN
      have hContD : b.dims[d].Contains (b.dim d).min := by
        have hEq : b.dims[d].min = b.dims[d].max := by
          unfold BufferVal.dim at hMinMax; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd] at hMinMax; exact hMinMax
        simp only [DimVal.Contains, BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd, Option.getD_some]
        right; omega
      constructor
      · intro c hC
        obtain ⟨hC', hAg⟩ := sliceStep_coord_fwd hd hMinMax hNz hC
        refine ⟨c.eraseIdx d, hC', ?_, fun k hk => ?_⟩
        · rw [sliceDim_toAllocCoord hd]
          unfold BufferVal.toAllocCoord CoordMap.eval
          apply List.map_congr_left; intro ae _
          unfold AxisExpr.eval; congr 1
          exact foldl_axisTerms_congr ae.terms hAg 0
        · have hlt : k < d := by omega
          simp only [List.getD_eq_getElem?_getD, List.getElem?_eraseIdx_of_lt hlt]
      · intro c' hC'
        refine ⟨insertCoordAt d (b.dim d).min c',
          (sliceDim_containsCoord_iff hd (b.dim d).min c').mp ⟨hC', hContD⟩,
          (sliceDim_toAllocCoord hd (b.dim d).min c').symm,
          fun k hk => insertCoordAt_getD_lt (by omega) _ _⟩
    · have hEq : b.sliceDim d (b.dim d).min = b := by simp [BufferVal.sliceDim, hd]
      rw [hEq]
      exact ⟨fun c hc => ⟨c, hc, rfl, fun _ _ => rfl⟩, fun c' hc' => ⟨c', hc', rfl, fun _ _ => rfl⟩⟩

theorem sliceRel_coord_bijection {mr : Nat} {b b' : BufferVal} (h : SliceRel mr b b')
    (hNN : b.backing ≠ .none) :
    (∀ c : Coord, b.ContainsCoord c →
      ∃ c' : Coord, b'.ContainsCoord c' ∧ b'.toAllocCoord c' = b.toAllocCoord c ∧
        (∀ k < mr, c'.getD k 0 = c.getD k 0)) ∧
    (∀ c' : Coord, b'.ContainsCoord c' →
      ∃ c : Coord, b.ContainsCoord c ∧ b.toAllocCoord c = b'.toAllocCoord c' ∧
        (∀ k < mr, c.getD k 0 = c'.getD k 0)) := by
  induction h with
  | refl => exact ⟨fun c hc => ⟨c, hc, rfl, fun _ _ => rfl⟩, fun c' hc' => ⟨c', hc', rfl, fun _ _ => rfl⟩⟩
  | @tail bMid _ hPre hs ih =>
    have hNNm : bMid.backing ≠ BufBacking.none := by rw [sliceRel_backing hPre]; exact hNN
    obtain ⟨hF1, hB1⟩ := ih
    obtain ⟨hF2, hB2⟩ := sliceStep_coord_bijection hs hNNm
    refine ⟨fun c hc => ?_, fun c'' hc'' => ?_⟩
    · obtain ⟨cm, hcm, htc1, hpr1⟩ := hF1 c hc
      obtain ⟨c', hc', htc2, hpr2⟩ := hF2 cm hcm
      exact ⟨c', hc', htc2.trans htc1, fun k hk => (hpr2 k hk).trans (hpr1 k hk)⟩
    · obtain ⟨cm, hcm, htc2, hpr2⟩ := hB2 c'' hc''
      obtain ⟨c, hc, htc1, hpr1⟩ := hB1 cm hcm
      exact ⟨c, hc, htc1.trans htc2, fun k hk => (hpr1 k hk).trans (hpr2 k hk)⟩

theorem sliceRel_readBuf_of_toAllocCoord {mr : Nat} {b b' : BufferVal} {h : Heap}
    (hR : SliceRel mr b b') {c c' : Coord}
    (hC : b.ContainsCoord c) (hC' : b'.ContainsCoord c')
    (hAlloc : b'.toAllocCoord c' = b.toAllocCoord c) :
    h.readBuf b' c' = h.readBuf b c := by
  unfold Heap.readBuf
  rw [(containsCoord_iff b c).mpr hC, (containsCoord_iff b' c').mpr hC',
    sliceRel_backing hR, hAlloc]

theorem sliceRelList_allocIds_eq {mr : Nat} {outOrig outOpt : List BufferVal}
    (hR : SliceRelList mr outOrig outOpt) :
    outOpt.filterMap BufferVal.allocId? = outOrig.filterMap BufferVal.allocId? := by
  rcases hR with ⟨hLen, hAt⟩
  have hMap : outOpt.map BufferVal.allocId? = outOrig.map BufferVal.allocId? := by
    apply List.ext_getElem (by simp [hLen])
    intro i hi1 hi2
    simp only [List.getElem_map, BufferVal.allocId?]
    rw [sliceRel_backing (hAt i _ _ (List.getElem?_eq_getElem (by simpa using hi2))
      (List.getElem?_eq_getElem (by simpa using hi1)))]
  have hFM : ∀ xs : List BufferVal, xs.filterMap BufferVal.allocId? = (xs.map BufferVal.allocId?).filterMap id := by
    intro xs; induction xs with | nil => rfl | cons x rest ih =>
      simp only [List.map_cons, List.filterMap_cons, ih]; cases x.allocId? <;> rfl
  rw [hFM outOpt, hFM outOrig, hMap]

theorem sliceRelList_cellInWrittenRegion_iff {mr : Nat} {outOrig outOpt : List BufferVal}
    (hR : SliceRelList mr outOrig outOpt) (id : AllocId) (allocDims : List DimVal) (key : Coord) :
    CellInWrittenRegion outOpt id allocDims key ↔ CellInWrittenRegion outOrig id allocDims key := by
  rcases hR with ⟨hLen, hAt⟩
  constructor
  · rintro ⟨ob', hob', hBk', hNe', c', hC', hKey'⟩
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob'
    have hjO : j < outOrig.length := by omega
    have hSr := hAt j _ _ (List.getElem?_eq_getElem hjO) (List.getElem?_eq_getElem hj)
    have hBk : outOrig[j].backing = .alloc id := (sliceRel_backing hSr).symm.trans hBk'
    have hNN : outOrig[j].backing ≠ .none := by simp [hBk]
    obtain ⟨c, hC, hTc, _⟩ := (sliceRel_coord_bijection hSr hNN).2 c' hC'
    exact ⟨outOrig[j], List.getElem_mem hjO, hBk, (sliceRel_isEmpty hSr hNN).symm.trans hNe', c, hC, by rw [hTc]; exact hKey'⟩
  · rintro ⟨ob, hob, hBk, hNe, c, hC, hKey⟩
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
    have hjP : j < outOpt.length := by omega
    have hSr := hAt j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hjP)
    have hNN : outOrig[j].backing ≠ .none := by simp [hBk]
    obtain ⟨c', hC', hTc', _⟩ := (sliceRel_coord_bijection hSr hNN).1 c hC
    exact ⟨outOpt[j], List.getElem_mem hjP, (sliceRel_backing hSr).trans hBk,
      (sliceRel_isEmpty hSr hNN).trans hNe, c', hC', by rw [hTc']; exact hKey⟩

/-- Core mathematical theorem: `CallbackPost` is invariant under unit-dimension slicing above `mr`
    whenever `ShiftInvariantAbove mr opSpec` holds. -/
theorem callbackPost_of_sliceRelList {mr : Nat} {opSpec : OpSpec}
    {inBufs outOrig outOpt : List BufferVal} {scalars : List Int} {h h' : Heap}
    (hShift : ShiftInvariantAbove mr opSpec) (hR : SliceRelList mr outOrig outOpt) :
    CallbackPost opSpec inBufs outOpt scalars h h' ↔
    CallbackPost opSpec inBufs outOrig scalars h h' := by
  have hIds := sliceRelList_allocIds_eq hR
  have hWr := sliceRelList_cellInWrittenRegion_iff hR
  rcases hR with ⟨hLen, hAt⟩
  constructor
  · rintro ⟨h1, h2, h3⟩
    refine ⟨?_, ?_, by rw [← hIds]; exact h3⟩
    · intro j ob hj hNull hNe c hC
      have hjP : j < outOpt.length := by have := (List.getElem?_eq_some_iff.mp hj).1; omega
      have hSr := hAt j _ _ hj (List.getElem?_eq_getElem hjP)
      have hNN : ob.backing ≠ .none := by cases hbk : ob.backing <;> simp [BufferVal.isNull, BufBacking.isNone, hbk] at hNull ⊢
      obtain ⟨c', hC', hTc', hPr⟩ := (sliceRel_coord_bijection hSr hNN).1 c hC
      have hRead := h1 j _ (List.getElem?_eq_getElem hjP)
        (by unfold BufferVal.isNull; rw [sliceRel_backing hSr]; exact hNull)
        ((sliceRel_isEmpty hSr hNN).trans hNe) c' hC'
      rw [← sliceRel_readBuf_of_toAllocCoord hSr hC hC' hTc', hRead]
      exact hShift scalars (inBufs.map (readMathBuf h)) j c' c hPr
    · intro ob id a hob hBk ha
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
      have hjP : j < outOpt.length := by omega
      have hSr := hAt j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hjP)
      obtain ⟨a', ha', hd, he, hs, hal, hCells⟩ :=
        h2 outOpt[j] id a (List.getElem_mem hjP) ((sliceRel_backing hSr).trans hBk) ha
      exact ⟨a', ha', hd, he, hs, hal, fun key hNot => hCells key (fun hm => hNot ((hWr id a.dims key).mp hm))⟩
  · rintro ⟨h1, h2, h3⟩
    refine ⟨?_, ?_, by rw [hIds]; exact h3⟩
    · intro j ob' hj' hNull' hNe' c' hC'
      have hjO : j < outOrig.length := by have := (List.getElem?_eq_some_iff.mp hj').1; omega
      have hSr := hAt j _ _ (List.getElem?_eq_getElem hjO) hj'
      have hNull : outOrig[j].isNull = false := by unfold BufferVal.isNull at hNull' ⊢; rw [← sliceRel_backing hSr]; exact hNull'
      have hNN : outOrig[j].backing ≠ .none := by cases hbk : outOrig[j].backing <;> simp [BufferVal.isNull, BufBacking.isNone, hbk] at hNull ⊢
      obtain ⟨c, hC, hTc, hPr⟩ := (sliceRel_coord_bijection hSr hNN).2 c' hC'
      have hRead := h1 j _ (List.getElem?_eq_getElem hjO) hNull ((sliceRel_isEmpty hSr hNN).symm.trans hNe') c hC
      rw [sliceRel_readBuf_of_toAllocCoord hSr hC hC' hTc.symm, hRead]
      exact hShift scalars (inBufs.map (readMathBuf h)) j c c' hPr
    · intro ob' id a hob' hBk' ha
      obtain ⟨j, hj', rfl⟩ := List.getElem_of_mem hob'
      have hjO : j < outOrig.length := by omega
      have hSr := hAt j _ _ (List.getElem?_eq_getElem hjO) (List.getElem?_eq_getElem hj')
      obtain ⟨a', ha', hd, he, hs, hal, hCells⟩ :=
        h2 outOrig[j] id a (List.getElem_mem hjO) ((sliceRel_backing hSr).symm.trans hBk') ha
      exact ⟨a', ha', hd, he, hs, hal, fun key hNot => hCells key (fun hm => hNot ((hWr id a.dims key).mpr hm))⟩

/-- Canonical `cbSpec` invariance: if `cbSpec opSpec` succeeds on `outOpt` yielding `h'`,
    it succeeds on `outOrig` yielding the exact same `Heap` `h'`. -/
theorem cbSpec_of_sliceRelList {mr : Nat} {opSpec : OpSpec}
    {inBufs outOrig outOpt : List BufferVal} {scalars : List Int} {h h' : Heap}
    (hShift : ShiftInvariantAbove mr opSpec) (hR : SliceRelList mr outOrig outOpt)
    (hCb : cbSpec opSpec inBufs outOpt scalars h = .ok h') :
    cbSpec opSpec inBufs outOrig scalars h = .ok h' := by
  unfold cbSpec at hCb ⊢
  dsimp only at hCb ⊢
  split at hCb
  · rename_i hPostOpt
    injection hCb with hEqH; subst hEqH
    have hPostOrig : CallbackPost opSpec inBufs outOrig scalars h (applySpecWrites opSpec inBufs outOpt scalars h) :=
      (callbackPost_of_sliceRelList hShift hR).mp hPostOpt
    have hHeapEq : applySpecWrites opSpec inBufs outOrig scalars h =
        applySpecWrites opSpec inBufs outOpt scalars h := by
      cases h1 : applySpecWrites opSpec inBufs outOrig scalars h with | mk a1 =>
      cases h2 : applySpecWrites opSpec inBufs outOpt scalars h with | mk a2 =>
      congr 1
      apply List.ext_getElem?
      intro idx
      have hg1 : (applySpecWrites opSpec inBufs outOrig scalars h).get? ⟨idx⟩ = a1[idx]? := by simp [Heap.get?, h1]
      have hg2 : (applySpecWrites opSpec inBufs outOpt scalars h).get? ⟨idx⟩ = a2[idx]? := by simp [Heap.get?, h2]
      rw [← hg1, ← hg2, applySpecWrites_get?, applySpecWrites_get?]
      cases hg : h.get? ⟨idx⟩ with
      | none => rfl
      | some a =>
        simp only [Option.map_some, Option.some.injEq]
        cases hAl : a.alive with
        | false => rfl
        | true =>
          simp only [↓reduceIte]; congr 1; funext key
          let POrig := ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord, outOrig[j]? = some ob ∧
            ob.backing = .alloc ⟨idx⟩ ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
            foldCoord a.dims (ob.toAllocCoord c) = key
          let POpt := ∃ j : Nat, ∃ ob : BufferVal, ∃ c : Coord, outOpt[j]? = some ob ∧
            ob.backing = .alloc ⟨idx⟩ ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
            foldCoord a.dims (ob.toAllocCoord c) = key
          have hIff : POrig ↔ POpt := by
            have hW := sliceRelList_cellInWrittenRegion_iff hR ⟨idx⟩ a.dims key
            constructor
            · rintro ⟨j, ob, c, hj, hbk, hne, hc, hk⟩
              obtain ⟨ob', hob', hbk', hne', c', hc', hk'⟩ := hW.mpr ⟨ob, List.mem_of_getElem? hj, hbk, hne, c, hc, hk⟩
              obtain ⟨j', hj', rfl⟩ := List.getElem_of_mem hob'
              exact ⟨j', outOpt[j'], c', List.getElem?_eq_getElem hj', hbk', hne', hc', hk'⟩
            · rintro ⟨j', ob', c', hj', hbk', hne', hc', hk'⟩
              obtain ⟨ob, hob, hbk, hne, c, hc, hk⟩ := hW.mp ⟨ob', List.mem_of_getElem? hj', hbk', hne', c', hc', hk'⟩
              obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
              exact ⟨j, outOrig[j], c, List.getElem?_eq_getElem hj, hbk, hne, hc, hk⟩
          by_cases hw1 : POrig
          · have hw2 : POpt := hIff.mp hw1
            dsimp only [POrig, POpt] at hw1 hw2
            simp only [hw1, hw2, ↓reduceDIte]
            have hRead : ∀ {hp : Heap} {ob : BufferVal} {c : Coord} {a' : Alloc},
                ob.backing = .alloc ⟨idx⟩ → ob.ContainsCoord c →
                hp.get? ⟨idx⟩ = some a' → a'.alive = true →
                hp.readBuf ob c = a'.read (ob.toAllocCoord c) := by
              intro hp ob c a' hbk hc hga haAl
              unfold Heap.readBuf
              simp only [(containsCoord_iff _ _).mpr hc, hbk, hga, haAl, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            have hNotNull : ∀ {ob : BufferVal}, ob.backing = .alloc ⟨idx⟩ → ob.isNull = false := by
              intro ob hbk; simp [BufferVal.isNull, BufBacking.isNone, hbk]
            rcases hw1.choose_spec.choose_spec.choose_spec with ⟨hj1, hbk1, hne1, hc1, hk1⟩
            rcases hw2.choose_spec.choose_spec.choose_spec with ⟨hj2, hbk2, hne2, hc2, hk2⟩
            have hR1 := hPostOrig.1 hw1.choose _ hj1 (hNotNull hbk1) hne1 _ hc1
            have hR2 := hPostOpt.1 hw2.choose _ hj2 (hNotNull hbk2) hne2 _ hc2
            rw [← hR1, ← hR2]
            cases hgOpt : (applySpecWrites opSpec inBufs outOpt scalars h).get? ⟨idx⟩ with
            | none => simp [applySpecWrites_get?, hg] at hgOpt
            | some aOpt =>
              have hEqA : aOpt.alive = true ∧ aOpt.dims = a.dims := by
                simp only [applySpecWrites_get?, hg, Option.map_some, Option.some.injEq, hAl, ↓reduceIte] at hgOpt
                subst hgOpt; exact ⟨rfl, rfl⟩
              rw [hRead hbk1 hc1 hgOpt hEqA.1, hRead hbk2 hc2 hgOpt hEqA.1]
              simp only [Alloc.read, hEqA.2, hk1, hk2]
          · have hw2 : ¬ POpt := fun h2 => hw1 (hIff.mpr h2)
            dsimp only [POrig, POpt] at hw1 hw2
            simp only [hw1, hw2, ↓reduceDIte]
    rw [hHeapEq]; simp [hPostOrig]
  · cases hCb

theorem validCallArgs_of_sliceRelList {mr : Nat} {f : Func} {attrs : CallAttrs}
    {inBufs outOrig outOpt : List BufferVal} {h : Heap}
    (hR : SliceRelList mr outOrig outOpt) (hVal : ValidCallArgs f attrs inBufs outOrig h) :
    ValidCallArgs f attrs inBufs outOpt h := by
  rcases hR with ⟨hLen, hAt⟩
  rcases hVal with ⟨hIL, hOL, hInL, hOutL, hNSA, hOutDisj, hInOut⟩
  refine ⟨hIL, hLen.symm.trans hOL, hInL, ?_, ?_, ?_, ?_⟩
  · intro b hb id hBk
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb
    have hSr := hAt j _ _ (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hj)
    exact hOutL _ (List.getElem_mem (by omega)) id ((sliceRel_backing hSr).symm.trans hBk)
  · intro b hb
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb
    have hSr := hAt j _ _ (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hj)
    exact sliceRel_nonSelfAliased hSr (hNSA _ (List.getElem_mem (by omega)))
  · intro j1 j2 o1 o2 id hne hj1 hj2 hNe1 hNe2 hBk1 hBk2
    have hlt1 : j1 < outOrig.length := by have := (List.getElem?_eq_some_iff.mp hj1).1; omega
    have hlt2 : j2 < outOrig.length := by have := (List.getElem?_eq_some_iff.mp hj2).1; omega
    have hS1 := hAt j1 _ _ (List.getElem?_eq_getElem hlt1) hj1
    have hS2 := hAt j2 _ _ (List.getElem?_eq_getElem hlt2) hj2
    have hB1 : outOrig[j1].backing = .alloc id := (sliceRel_backing hS1).symm.trans hBk1
    have hB2 : outOrig[j2].backing = .alloc id := (sliceRel_backing hS2).symm.trans hBk2
    exact hOutDisj j1 j2 _ _ id hne (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
      ((sliceRel_isEmpty hS1 (by simp [hB1])).symm.trans hNe1)
      ((sliceRel_isEmpty hS2 (by simp [hB2])).symm.trans hNe2) hB1 hB2
  · intro i j ib ob id hi hj hNeI hNeO hBkI hBkO
    have hlt : j < outOrig.length := by have := (List.getElem?_eq_some_iff.mp hj).1; omega
    have hS := hAt j _ _ (List.getElem?_eq_getElem hlt) hj
    have hB : outOrig[j].backing = .alloc id := (sliceRel_backing hS).symm.trans hBkO
    exact hInOut i j ib _ id hi (List.getElem?_eq_getElem hlt) hNeI
      ((sliceRel_isEmpty hS (by simp [hB])).symm.trans hNeO) hBkI hB

theorem opSpec_def_of_sliceRelList {mr : Nat} {opSpec : OpSpec}
    {inBufs outOrig outOpt : List BufferVal} {scalars : List Int} {h : Heap}
    (hShift : ShiftInvariantAbove mr opSpec) (hR : SliceRelList mr outOrig outOpt)
    (hDef : ∀ (j : Nat) (ob : BufferVal), outOrig[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufs.map (readMathBuf h)) j c).isSome) :
    ∀ (j : Nat) (ob : BufferVal), outOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufs.map (readMathBuf h)) j c).isSome := by
  rcases hR with ⟨hLen, hAt⟩
  intro j ob' hj' hNull' hNe' c' hC'
  have hjO : j < outOrig.length := by have := (List.getElem?_eq_some_iff.mp hj').1; omega
  have hSr := hAt j _ _ (List.getElem?_eq_getElem hjO) hj'
  have hNull : outOrig[j].isNull = false := by unfold BufferVal.isNull at hNull' ⊢; rw [← sliceRel_backing hSr]; exact hNull'
  have hNN : outOrig[j].backing ≠ .none := by cases hbk : outOrig[j].backing <;> simp [BufferVal.isNull, BufBacking.isNone, hbk] at hNull ⊢
  obtain ⟨c, hC, _, hPr⟩ := (sliceRel_coord_bijection hSr hNN).2 c' hC'
  rw [← hShift scalars (inBufs.map (readMathBuf h)) j c c' hPr]
  exact hDef j _ (List.getElem?_eq_getElem hjO) hNull ((sliceRel_isEmpty hSr hNN).symm.trans hNe') c hC

/-! ### Section 3: Helper Lemmas for `wrapSliceDims` / `wrapCallSlices` -/

/-- Applying `sliceDim` along a strictly ascending list `ds` (highest first via `foldr`)
    preserves `UnitDimProp` for lower dims and yields `SliceRel mr b (foldSlice b ds)`. -/
def foldSliceDims (b : BufferVal) (ds : List Nat) : BufferVal :=
  ds.foldr (fun d cur => cur.sliceDim d (cur.dim d).min) b

theorem foldSliceDims_spec {mr : Nat} :
    ∀ (ds : List Nat) (b : BufferVal),
      (∀ d ∈ ds, mr ≤ d ∧ UnitDimProp b d) →
      ds.Pairwise (· < ·) →
      SliceRel mr b (foldSliceDims b ds)
  | [], _, _, _ => .refl
  | d :: rest, b, hAll, hPair => by
    simp only [foldSliceDims, List.foldr_cons]
    simp only [List.pairwise_cons] at hPair
    have hRest : ∀ x ∈ rest, mr ≤ x ∧ UnitDimProp b x := fun x hx => hAll x (List.mem_cons_of_mem _ hx)
    have hPre := foldSliceDims_spec rest b hRest hPair.2
    -- Every step in `rest` only sliced dimensions `> d`, so `UnitDimProp` at `d` is preserved!
    have hPresD : ∀ (rs : List Nat) (cur : BufferVal),
        (∀ x ∈ rs, d < x) → UnitDimProp cur d → UnitDimProp (foldSliceDims cur rs) d := by
      intro rs; induction rs with
      | nil => exact fun _ _ h => h
      | cons x xs ih =>
        intro cur hGt hU
        simp only [foldSliceDims, List.foldr_cons]
        exact unitDimProp_sliceDim_lt (hGt x List.mem_cons_self) (ih cur (fun y hy => hGt y (List.mem_cons_of_mem _ hy)) hU)
    have hUd : UnitDimProp (foldSliceDims b rest) d := hPresD rest b hPair.1 (hAll d List.mem_cons_self).2
    exact hPre.tail (.mk (hAll d List.mem_cons_self).1 hUd)

/-- Lookup in an environment updated by `callPureSlices` leaves inputs untouched and slices
    each selected output buffer via `foldSliceDims`. -/
def applyCallSlicesEnv (env : Env) (slices : List (Var × List Nat)) : Env :=
  slices.foldl (fun e (o, ds) =>
    match e.lookupBuf o with
    | some b => e.set o (.buf (foldSliceDims b ds))
    | none => e) env

theorem callPureSlices_nodup_vars (uenv : UnitDimsEnv) (inSyms outSyms : List Var)
    (sc : List Expr) (attrs : CallAttrs) :
    ((callPureSlices uenv inSyms outSyms sc attrs).map Prod.fst).Nodup ∧
    (∀ p ∈ callPureSlices uenv inSyms outSyms sc attrs,
      p.1 ∈ outSyms ∧ p.1 ∉ inSyms ∧ outSyms.count p.1 = 1 ∧ exprListHasVar p.1 sc = false ∧
      ∃ mr, attrs.minRank = some mr ∧ p.2 = sliceableDims uenv mr p.1) := by
  unfold callPureSlices
  cases hmr : attrs.minRank with
  | none => simp
  | some mr =>
    have hProp : ∀ p ∈ outSyms.filterMap (fun o => if canSliceCallOut inSyms outSyms sc o then
        let ds := sliceableDims uenv mr o; if ds.isEmpty then none else some (o, ds) else none),
        p.1 ∈ outSyms ∧ p.1 ∉ inSyms ∧ outSyms.count p.1 = 1 ∧ exprListHasVar p.1 sc = false ∧
        p.2 = sliceableDims uenv mr p.1 := by
      intro p hp; rw [List.mem_filterMap] at hp; rcases hp with ⟨o, ho, hSome⟩
      split at hSome
      · rename_i hCan; dsimp only at hSome; split at hSome
        · cases hSome
        · injection hSome with hEq; subst hEq
          simp only [canSliceCallOut, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, beq_iff_eq] at hCan
          exact ⟨ho, hCan.1.1, hCan.1.2, hCan.2, rfl⟩
      · cases hSome
    refine ⟨?_, fun p hp => let ⟨a, b, c, d, e⟩ := hProp p hp; ⟨a, b, c, d, mr, rfl, e⟩⟩
    -- Nodup follows because every selected `o` has `outSyms.count o = 1`.
    suffices ∀ (xs : List Var),
        (∀ o ∈ xs, canSliceCallOut inSyms outSyms sc o = true → xs.count o = 1) →
        ((xs.filterMap fun o => if canSliceCallOut inSyms outSyms sc o then
          let ds := sliceableDims uenv mr o; if ds.isEmpty then none else some (o, ds) else none).map Prod.fst).Nodup by
      exact this outSyms fun o _ hCan => by
        simp only [canSliceCallOut, Bool.and_eq_true, beq_iff_eq] at hCan; exact hCan.1.2
    intro xs; induction xs with
    | nil => intro _; simp
    | cons x rest ih =>
      intro hCnt
      simp only [List.filterMap_cons]
      have hRestCnt : ∀ o ∈ rest, canSliceCallOut inSyms outSyms sc o = true → rest.count o = 1 := fun o ho hc => by
        have h1 := hCnt o (List.mem_cons_of_mem _ ho) hc
        by_cases hEq : o = x
        · subst hEq
          have hPos : 0 < rest.count o := List.count_pos_iff.mpr ho
          rw [List.count_cons_self] at h1; omega
        · rw [List.count_cons_of_ne (Ne.symm hEq)] at h1; exact h1
      by_cases hCan : canSliceCallOut inSyms outSyms sc x = true
      · simp only [hCan, ↓reduceIte]
        by_cases hEmp : (sliceableDims uenv mr x).isEmpty = true
        · simp only [hEmp, ↓reduceIte]; exact ih hRestCnt
        · simp only [hEmp, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.nodup_cons]
          refine ⟨?_, ih hRestCnt⟩
          intro hMem; rw [List.mem_map] at hMem; rcases hMem with ⟨q, hq, hq1⟩
          rw [List.mem_filterMap] at hq; rcases hq with ⟨o, ho, hSome⟩
          split at hSome
          · split at hSome
            · cases hSome
            · injection hSome with hEq; subst hEq; dsimp only at hq1; subst hq1
              have h1 := hCnt o List.mem_cons_self hCan
              have hPos : 0 < rest.count o := List.count_pos_iff.mpr ho
              rw [List.count_cons_self] at h1; omega
          · cases hSome
      · simp only [hCan, Bool.false_eq_true, ↓reduceIte]; exact ih hRestCnt

/-! ### Section 4: Flattened Call-Wrapper Invariant (`FlatSliceInv`) -/

/-- Flatten `(var, ascendingDims)` pairs into the exact outermost-to-innermost `(var, dim)`
    sequence of `.sliceDim` wrappers produced by `wrapCallSlices`. -/
def flattenSlices : List (Var × List Nat) → List (Var × Nat)
  | [] => []
  | (o, ds) :: rest => ds.reverse.map (fun d => (o, d)) ++ flattenSlices rest

/-- Wrap `body` in `.sliceDim o o d (.bufField o (.min d))` for each `(o, d)` outermost-first. -/
def wrapFlatSlices : List (Var × Nat) → Stmt → Stmt
  | [], body => body
  | (o, d) :: rest, body => .sliceDim o o d (.bufField o (.min d)) (wrapFlatSlices rest body)

private theorem wrapSliceDims_eq_wrapFlatSlices (o : Var) (ds : List Nat) (body : Stmt) :
    wrapSliceDims o ds body = wrapFlatSlices (ds.reverse.map fun d => (o, d)) body := by
  unfold wrapSliceDims
  have hApp : ∀ (l₁ l₂ : List (Var × Nat)) (s : Stmt),
      wrapFlatSlices (l₁ ++ l₂) s = wrapFlatSlices l₁ (wrapFlatSlices l₂ s) := by
    intro l₁; induction l₁ with
    | nil => intros; rfl
    | cons p rest ih => intro l₂ s; simp only [List.cons_append, wrapFlatSlices, ih]
  induction ds generalizing body with
  | nil => rfl
  | cons d rest ih =>
    simp only [List.foldl_cons, List.reverse_cons, List.map_append, List.map_singleton, hApp, wrapFlatSlices]
    exact ih (.sliceDim o o d (.bufField o (.min d)) body)

theorem wrapCallSlices_eq_wrapFlatSlices (slices : List (Var × List Nat)) (call : Stmt) :
    wrapCallSlices slices call = wrapFlatSlices (flattenSlices slices) call := by
  have hApp : ∀ (l₁ l₂ : List (Var × Nat)) (s : Stmt),
      wrapFlatSlices (l₁ ++ l₂) s = wrapFlatSlices l₁ (wrapFlatSlices l₂ s) := by
    intro l₁; induction l₁ with
    | nil => intros; rfl
    | cons p rest ih => intro l₂ s; simp only [List.cons_append, wrapFlatSlices, ih]
  induction slices with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨o, ds⟩
    simp only [wrapCallSlices, List.foldr_cons, flattenSlices, hApp]
    rw [wrapSliceDims_eq_wrapFlatSlices, ← ih]; rfl

theorem not_mem_exprListFreeVars_of_hasVar_false {v : Var} {es : List Expr}
    (h : exprListHasVar v es = false) : v ∉ exprListFreeVars es := by
  have hSt : stmtHasVar v (.callStmt ⟨0⟩ [] [] es {}) = false := by
    simp [stmtHasVar, h]
  have hFv := not_mem_stmtFreeVars_of_mentionsAnyVar_false.1 (.callStmt ⟨0⟩ [] [] es {}) hSt
  simpa [stmtFreeVars] using hFv

/-- Shared simulation invariant while stepping through `wrapFlatSlices flat (.callStmt ...)`
    in both `RemovePureDimsConc` and `RemovePureDimsComplete`. -/
structure FlatSliceInv (mr : Nat) (inSyms outSyms : List Var) (sc : List Expr)
    (origEnv curEnv : Env) (flat : List (Var × Nat)) : Prop where
  in_agree : ∀ v ∈ inSyms, curEnv v = origEnv v
  sc_agree : EnvAgreeOn (exprListFreeVars sc) curEnv origEnv
  out_rel : ∀ v ∈ outSyms,
    curEnv v = origEnv v ∨
    ∃ bO bC, origEnv.lookupBuf v = some bO ∧ curEnv.lookupBuf v = some bC ∧ SliceRel mr bO bC
  flat_ok : ∀ p ∈ flat,
    p.1 ∈ outSyms ∧ p.1 ∉ inSyms ∧ exprListHasVar p.1 sc = false ∧ mr ≤ p.2 ∧
    ∃ bC, curEnv.lookupBuf p.1 = some bC ∧ UnitDimProp bC p.2
  flat_desc : flat.Pairwise fun p q => p.1 = q.1 → q.2 < p.2

theorem flatSliceInv_init {uenv : UnitDimsEnv} {inSyms outSyms : List Var}
    {sc : List Expr} {attrs : CallAttrs} {mr : Nat} {env : Env}
    (hOk : UnitDimsEnvOk env uenv) (hMr : attrs.minRank = some mr) :
    FlatSliceInv mr inSyms outSyms sc env env (flattenSlices (callPureSlices uenv inSyms outSyms sc attrs)) := by
  obtain ⟨hNodup, hMemSpec⟩ := callPureSlices_nodup_vars uenv inSyms outSyms sc attrs
  refine ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => Or.inl rfl, ?_, ?_⟩
  · suffices ∀ (sl : List (Var × List Nat)),
        (∀ p ∈ sl, p.1 ∈ outSyms ∧ p.1 ∉ inSyms ∧ exprListHasVar p.1 sc = false ∧ p.2 = sliceableDims uenv mr p.1) →
        ∀ q ∈ flattenSlices sl,
          q.1 ∈ outSyms ∧ q.1 ∉ inSyms ∧ exprListHasVar q.1 sc = false ∧ mr ≤ q.2 ∧
          ∃ bC, env.lookupBuf q.1 = some bC ∧ UnitDimProp bC q.2 by
      exact this _ fun p hp => by
        obtain ⟨h1, h2, _, h4, mr', hMr', hDs⟩ := hMemSpec p hp
        rw [hMr, Option.some.injEq] at hMr'; subst hMr'
        exact ⟨h1, h2, h4, hDs⟩
    intro sl; induction sl with
    | nil => intro _ _ h; cases h
    | cons p rest ih =>
      intro hAll q hq
      rcases p with ⟨o, ds⟩
      simp only [flattenSlices, List.mem_append, List.mem_map, List.mem_reverse] at hq
      rcases hq with ⟨d, hd, rfl⟩ | hTail
      · obtain ⟨hIn, hNotIn, hSc, hDs⟩ := hAll (o, ds) List.mem_cons_self
        dsimp only at hIn hNotIn hSc hDs
        rw [hDs] at hd
        obtain ⟨hMemU, hGeMr⟩ := (sliceableDims_spec uenv mr o).1 d hd
        exact ⟨hIn, hNotIn, hSc, hGeMr, hOk o d hMemU⟩
      · exact ih (fun x hx => hAll x (List.mem_cons_of_mem _ hx)) q hTail
  · suffices ∀ (sl : List (Var × List Nat)),
        (sl.map Prod.fst).Nodup →
        (∀ p ∈ sl, p.2.Pairwise (· < ·)) →
        (flattenSlices sl).Pairwise fun p q => p.1 = q.1 → q.2 < p.2 by
      exact this _ hNodup fun p hp => by
        obtain ⟨_, _, _, _, mr', hMr', hDs⟩ := hMemSpec p hp
        rw [hMr, Option.some.injEq] at hMr'; subst hMr'; rw [hDs]
        exact (sliceableDims_spec uenv mr p.1).2
    intro sl; induction sl with
    | nil => intro _ _; exact .nil
    | cons p rest ih =>
      intro hNd hPw
      rcases p with ⟨o, ds⟩
      simp only [List.map_cons, List.nodup_cons] at hNd
      simp only [flattenSlices]
      rw [List.pairwise_append]
      refine ⟨?_, ih hNd.2 (fun x hx => hPw x (List.mem_cons_of_mem _ hx)), ?_⟩
      · have hRev : ds.reverse.Pairwise (fun a b => b < a) :=
          List.pairwise_reverse.mpr (hPw (o, ds) List.mem_cons_self)
        exact List.pairwise_map.mpr (hRev.imp fun {a b} h (_ : (o, a).1 = (o, b).1) => h)
      · intro a ha b hb hEq
        simp only [List.mem_map] at ha; rcases ha with ⟨d, _, rfl⟩
        dsimp only at hEq
        have hMemRest : b.1 ∈ rest.map Prod.fst := by
          clear hNd hPw ih
          induction rest with
          | nil => cases hb
          | cons r rs ihr =>
            rcases r with ⟨o', ds'⟩
            simp only [flattenSlices, List.mem_append, List.mem_map] at hb
            rcases hb with ⟨_, _, rfl⟩ | hT
            · exact List.mem_cons_self
            · exact List.mem_cons_of_mem _ (ihr hT)
        rw [← hEq] at hMemRest
        exact absurd hMemRest hNd.1

theorem flatSliceInv_step {mr : Nat} {inSyms outSyms : List Var} {sc : List Expr}
    {origEnv curEnv : Env} {o : Var} {d : Nat} {rest : List (Var × Nat)} {bC : BufferVal}
    (hInv : FlatSliceInv mr inSyms outSyms sc origEnv curEnv ((o, d) :: rest))
    (hLk : curEnv.lookupBuf o = some bC) :
    FlatSliceInv mr inSyms outSyms sc origEnv (curEnv.set o (.buf (bC.sliceDim d (bC.dim d).min))) rest := by
  obtain ⟨hOOut, hONotIn, hOSc, hMrD, bC', hLk', hUd⟩ := hInv.flat_ok (o, d) List.mem_cons_self
  rw [hLk, Option.some.injEq] at hLk'; subst hLk'
  have hStep : SliceStep mr bC (bC.sliceDim d (bC.dim d).min) := .mk hMrD hUd
  have hDesc := List.pairwise_cons.mp hInv.flat_desc
  refine ⟨?_, ?_, ?_, ?_, hDesc.2⟩
  · intro v hv
    have hNe : v ≠ o := fun h => hONotIn (h ▸ hv)
    simp only [Env.set, beq_false_of_ne hNe, Bool.false_eq_true, ↓reduceIte]
    exact hInv.in_agree v hv
  · intro v hv
    have hNe : v ≠ o := fun h => not_mem_exprListFreeVars_of_hasVar_false hOSc (h ▸ hv)
    simp only [Env.set, beq_false_of_ne hNe, Bool.false_eq_true, ↓reduceIte]
    exact hInv.sc_agree v hv
  · intro v hv
    by_cases hEq : v = o
    · subst hEq; right
      rcases hInv.out_rel v hv with hSame | ⟨bO, bC2, hO, hC2, hSr⟩
      · refine ⟨bC, bC.sliceDim d (bC.dim d).min, ?_, by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], .single hStep⟩
        unfold Env.lookupBuf at hLk ⊢; rwa [← hSame]
      · rw [hLk, Option.some.injEq] at hC2; subst hC2
        exact ⟨bO, bC.sliceDim d (bC.dim d).min, hO, by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], hSr.tail hStep⟩
    · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]
      rcases hInv.out_rel v hv with hSame | ⟨bO, bC2, hO, hC2, hSr⟩
      · exact Or.inl hSame
      · exact Or.inr ⟨bO, bC2, hO, by unfold Env.lookupBuf at hC2 ⊢; simp [Env.set, hEq, hC2], hSr⟩
  · intro q hq
    obtain ⟨h1, h2, h3, h4, bQ, hLkQ, hUq⟩ := hInv.flat_ok q (List.mem_cons_of_mem _ hq)
    refine ⟨h1, h2, h3, h4, ?_⟩
    by_cases hEq : q.1 = o
    · have hLtD : q.2 < d := hDesc.1 q hq hEq.symm
      rw [hEq, hLk, Option.some.injEq] at hLkQ; subst hLkQ
      exact ⟨bC.sliceDim d (bC.dim d).min, by rw [hEq]; simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?],
        unitDimProp_sliceDim_lt hLtD hUq⟩
    · exact ⟨bQ, by unfold Env.lookupBuf at hLkQ ⊢; simp [Env.set, hEq, hLkQ], hUq⟩

theorem lookupBuffers_agree {e₁ e₂ : Env} :
    ∀ {syms : List Var}, (∀ v ∈ syms, e₁ v = e₂ v) → lookupBuffers e₁ syms = lookupBuffers e₂ syms
  | [], _ => rfl
  | v :: rest, h => by
    have hv := h v List.mem_cons_self
    have hLk : e₁.lookupBuf v = e₂.lookupBuf v := by unfold Env.lookupBuf; rw [hv]
    simp only [lookupBuffers, List.mapM_cons, hLk]
    cases e₂.lookupBuf v with
    | none => rfl
    | some b =>
      dsimp only [bind, Except.bind]
      have hR := lookupBuffers_agree (e₁ := e₁) (e₂ := e₂) (syms := rest) (fun w hw => h w (List.mem_cons_of_mem _ hw))
      unfold lookupBuffers at hR; rw [hR]

theorem lookupBuffers_sliceRelList_to_orig {mr : Nat} {origEnv curEnv : Env} :
    ∀ {syms : List Var} {outOpt : List BufferVal},
      (∀ v ∈ syms, curEnv v = origEnv v ∨
        ∃ bO bC, origEnv.lookupBuf v = some bO ∧ curEnv.lookupBuf v = some bC ∧ SliceRel mr bO bC) →
      lookupBuffers curEnv syms = .ok outOpt →
      ∃ outOrig, lookupBuffers origEnv syms = .ok outOrig ∧ SliceRelList mr outOrig outOpt
  | [], outOpt, _, hLk => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hLk
    subst hLk; exact ⟨[], rfl, rfl, fun _ _ _ h => by cases h⟩
  | v :: rest, outOpt, hRel, hLk => by
    simp only [lookupBuffers, List.mapM_cons, bind, Except.bind] at hLk ⊢
    have ⟨bO, bC, hO, hC, hSr⟩ : ∃ bO bC, origEnv.lookupBuf v = some bO ∧ curEnv.lookupBuf v = some bC ∧ SliceRel mr bO bC := by
      cases hCv : curEnv.lookupBuf v with
      | none => rw [hCv] at hLk; cases hLk
      | some bC =>
        rcases hRel v List.mem_cons_self with hEq | ⟨bO, bC', hO, hC', hSr⟩
        · exact ⟨bC, bC, by unfold Env.lookupBuf at hCv ⊢; rwa [← hEq], rfl, .refl⟩
        · rw [hCv, Option.some.injEq] at hC'; subst hC'; exact ⟨bO, bC, hO, rfl, hSr⟩
    rw [hC] at hLk; dsimp only at hLk
    cases hRest : lookupBuffers curEnv rest with
    | error _ => unfold lookupBuffers at hRest; rw [hRest] at hLk; cases hLk
    | ok bsOpt =>
      have hRest' := hRest; unfold lookupBuffers at hRest'
      rw [hRest'] at hLk; simp only [pure, Except.pure, Except.ok.injEq] at hLk; subst hLk
      obtain ⟨bsOrig, hROrig, hLen, hAt⟩ := lookupBuffers_sliceRelList_to_orig (fun w hw => hRel w (List.mem_cons_of_mem _ hw)) hRest
      unfold lookupBuffers at hROrig
      rw [hO, hROrig]
      refine ⟨bO :: bsOrig, rfl, by simp [hLen], ?_⟩
      intro j a b ha hb
      cases j with
      | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb; exact hSr
      | succ k => exact hAt k a b ha hb

theorem lookupBuffers_sliceRelList_to_opt {mr : Nat} {origEnv curEnv : Env} :
    ∀ {syms : List Var} {outOrig : List BufferVal},
      (∀ v ∈ syms, curEnv v = origEnv v ∨
        ∃ bO bC, origEnv.lookupBuf v = some bO ∧ curEnv.lookupBuf v = some bC ∧ SliceRel mr bO bC) →
      lookupBuffers origEnv syms = .ok outOrig →
      ∃ outOpt, lookupBuffers curEnv syms = .ok outOpt ∧ SliceRelList mr outOrig outOpt
  | [], outOrig, _, hLk => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hLk
    subst hLk; exact ⟨[], rfl, rfl, fun _ _ _ h => by cases h⟩
  | v :: rest, outOrig, hRel, hLk => by
    simp only [lookupBuffers, List.mapM_cons, bind, Except.bind] at hLk ⊢
    have ⟨bO, bC, hO, hC, hSr⟩ : ∃ bO bC, origEnv.lookupBuf v = some bO ∧ curEnv.lookupBuf v = some bC ∧ SliceRel mr bO bC := by
      cases hOv : origEnv.lookupBuf v with
      | none => rw [hOv] at hLk; cases hLk
      | some bO =>
        rcases hRel v List.mem_cons_self with hEq | ⟨bO', bC, hO', hC, hSr⟩
        · exact ⟨bO, bO, rfl, by unfold Env.lookupBuf at hOv ⊢; rwa [hEq], .refl⟩
        · rw [hOv, Option.some.injEq] at hO'; subst hO'; exact ⟨bO, bC, rfl, hC, hSr⟩
    rw [hO] at hLk; dsimp only at hLk
    cases hRest : lookupBuffers origEnv rest with
    | error _ => unfold lookupBuffers at hRest; rw [hRest] at hLk; cases hLk
    | ok bsOrig =>
      have hRest' := hRest; unfold lookupBuffers at hRest'
      rw [hRest'] at hLk; simp only [pure, Except.pure, Except.ok.injEq] at hLk; subst hLk
      obtain ⟨bsOpt, hROpt, hLen, hAt⟩ := lookupBuffers_sliceRelList_to_opt (fun w hw => hRel w (List.mem_cons_of_mem _ hw)) hRest
      unfold lookupBuffers at hROpt
      rw [hC, hROpt]
      refine ⟨bC :: bsOpt, rfl, by simp [hLen], ?_⟩
      intro j a b ha hb
      cases j with
      | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb; exact hSr
      | succ k => exact hAt k a b ha hb

end Slinky.Builder
