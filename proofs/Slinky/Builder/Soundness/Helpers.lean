/-
Pure expression, buffer, and EvalStmt / EvalStmtValid helpers.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.IR
public import Slinky.Input.Semantics
public import Slinky.Output.IR
public import Slinky.Output.Semantics
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Sanitize
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze
public import Slinky.Builder.SlideFold
public import Slinky.Builder.Alias.Helpers
public import Slinky.Builder.InPlace.Refines
public import Slinky.Builder.Emit
public import Slinky.Builder.ViewLemmas
public import Slinky.Builder.Tactics

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure Expression, Buffer & Statement Evaluation Helpers -/

private theorem mem_of_mem_zipIdx {α : Type} {xs : List α} {n : Nat} {x : α} {d : Nat}
    (h : (x, d) ∈ xs.zipIdx n) : x ∈ xs := by
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem h
  have hk' : k < xs.length := by simpa using hk
  rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk; exact hgk.1 ▸ List.getElem_mem hk'

private theorem foldlM_pure_ok_iff {α β : Type}
    {f : RuntimeState → α → Except EvalError (β × RuntimeState)} {P : α → Prop} {R : α → β → Prop}
    (hstep : ∀ s s' x y, P x → (f s x = .ok (y, s') ↔ R x y ∧ s' = s)) :
    ∀ {xs : List α} {acc res : List β} {s s' : RuntimeState}, (∀ x ∈ xs, P x) →
      (xs.foldlM (fun (a, st) x => do let (y, st') ← f st x; .ok (a ++ [y], st')) (acc, s) = .ok (res, s') ↔
        ∃ tail, tail.length = xs.length ∧
          (∀ (i : Nat) x y, xs[i]? = some x → tail[i]? = some y → R x y) ∧
          res = acc ++ tail ∧ s' = s)
  | [], _, _, _, _, _ => by
    simp only [List.foldlM_nil]; peel_monad
    exact ⟨fun ⟨h1, h2⟩ => ⟨[], rfl, fun _ _ _ h => by simp at h, by simpa using h1.symm, h2.symm⟩,
      fun ⟨t, hl, _, h1, h2⟩ => by cases t <;> simp_all⟩
  | x :: xs, acc, _, _, _, hP => by
    simp only [List.foldlM_cons]; peel_monad
    simp only [Prod.exists, hstep _ _ x _ (hP x List.mem_cons_self),
      foldlM_pure_ok_iff hstep (fun y hy => hP y (List.mem_cons_of_mem _ hy))]
    constructor
    · rintro ⟨_, _, ⟨y, _, ⟨hxy, rfl⟩, rfl, rfl⟩, tail, hlen, hall, rfl, rfl⟩
      exact ⟨y :: tail, by simp [hlen], fun i a b ha hb => by
        cases i with | zero => simp_all | succ j => exact hall j a b ha hb, by simp, rfl⟩
    · rintro ⟨tail, hlen, hall, rfl, rfl⟩
      cases tail with
      | nil => simp at hlen
      | cons y ys =>
        exact ⟨acc ++ [y], _, ⟨y, _, ⟨hall 0 x y rfl rfl, rfl⟩, rfl⟩, ys, by simpa using hlen,
          fun j a b ha hb => hall (j + 1) a b ha hb, by simp, rfl⟩

theorem dropTrailingBroadcasts_of_nonBroadcast {dims : List DimVal}
    (hNb : ∀ d ∈ dims, d.stride ≠ 0) : dropTrailingBroadcasts dims = dims := by
  unfold dropTrailingBroadcasts
  suffices dims.reverse.dropWhile DimVal.isBroadcast = dims.reverse by rw [this, List.reverse_reverse]
  cases hr : dims.reverse with
  | nil => rfl
  | cons d _ =>
    simp [DimVal.isBroadcast, beq_false_of_ne (hNb d (List.mem_reverse.mp (hr ▸ List.mem_cons_self)))]

section
variable {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st st' : RuntimeState}

theorem evalExpr_of_evalPureExpr {e : Expr} {v : RuntimeVal}
    (hp : isPureExpr e = true) (h : evalPureExpr fnEnv env e = .ok v) :
    evalExpr fnEnv td env st e = .ok (v, st) := by
  rw [evalExpr_eq_evalPureExpr hp, h]; rfl

theorem evalExpr_of_pure_ok_iff {e : Expr} {v : RuntimeVal} (hp : isPureExpr e = true) :
    evalExpr fnEnv td env st e = .ok (v, st') ↔ evalPureExpr fnEnv env e = .ok v ∧ st' = st := by
  rw [evalExpr_eq_evalPureExpr hp]; peel_monad; grind

theorem evalIntExpr_of_pure_ok_iff {e : Expr} {n : Int} (hp : isPureExpr e = true) :
    evalIntExpr fnEnv td env st e = .ok (n, st') ↔ evalPureInt fnEnv env e = .ok n ∧ st' = st :=
  evalIntExpr_ok_iff_evalPureInt_ok hp

theorem evalPureInt_of_evalExpr_int {e : Expr} {n : Int}
    (hp : isPureExpr e = true) (h : evalExpr fnEnv td env st e = .ok (.int n, st)) :
    evalPureInt fnEnv env e = .ok n := by
  rw [evalPureInt_eq_ok_iff]; exact ((evalExpr_of_pure_ok_iff hp).mp h).1

theorem evalOptIntExpr_of_pure_ok_iff {e? : Option Expr} {dflt n : Int}
    (hp : ∀ e, e? = some e → isPureExpr e = true) :
    evalOptIntExpr fnEnv td env st e? dflt = .ok (n, st') ↔
      (match e? with | some e => evalPureInt fnEnv env e = .ok n | none => n = dflt) ∧ st' = st := by
  cases e? with
  | none => simp [evalOptIntExpr, eq_comm]
  | some e => simpa [evalOptIntExpr] using evalIntExpr_of_pure_ok_iff (hp e rfl)

theorem evalIntervalExpr_of_pure_ok_iff {iv : IntervalExpr} {cIv : Interval}
    (hSafe : IntervalSafe (fun _ => True) iv) :
    evalIntervalExpr fnEnv td env st iv = .ok (cIv, st') ↔
      evalPureInterval fnEnv env iv = .ok (some cIv.min, some cIv.max) ∧ st' = st := by
  rcases iv with ⟨mMin, mMax⟩; rcases cIv with ⟨lo, hi⟩
  cases mMin <;> cases mMax <;> simp only [evalIntervalExpr, evalPureInterval] <;> peel_monad
  · simp
  · simp
  · simp
  · simp only [Prod.exists, evalIntExpr_of_pure_ok_iff (hSafe.1 _ rfl).1,
      evalIntExpr_of_pure_ok_iff (hSafe.2 _ rfl).1, Interval.mk.injEq]; grind

theorem evalOptIntervalExpr_of_pure_ok_iff {iv : IntervalExpr} {oi : Option Int × Option Int}
    (hSafe : IntervalSafe (fun _ => True) iv) :
    evalOptIntervalExpr fnEnv td env st iv = .ok (oi, st') ↔
      evalPureInterval fnEnv env iv = .ok oi ∧ st' = st := by
  rcases iv with ⟨mMin, mMax⟩; rcases oi with ⟨lo?, hi?⟩
  cases mMin <;> cases mMax <;> simp only [evalOptIntervalExpr, evalPureInterval] <;> peel_monad
  · grind
  · simp only [Prod.exists, evalIntExpr_of_pure_ok_iff (hSafe.2 _ rfl).1]; grind
  · simp only [Prod.exists, evalIntExpr_of_pure_ok_iff (hSafe.1 _ rfl).1]; grind
  · simp only [Prod.exists, evalIntExpr_of_pure_ok_iff (hSafe.1 _ rfl).1,
      evalIntExpr_of_pure_ok_iff (hSafe.2 _ rfl).1]; grind

theorem evalOptIntervalList_of_pure_ok_iff :
    ∀ {box : BoxExpr} {st st' : RuntimeState} {eBox : List (Option Int × Option Int)},
      BoxSafe (fun _ => True) box →
      (evalOptIntervalList fnEnv td env st box = .ok (eBox, st') ↔
        evalPureBox fnEnv env box = .ok eBox ∧ st' = st) := by
  intro box st st' eBox hSafe; unfold evalOptIntervalList
  rw [foldlM_pure_ok_iff (P := IntervalSafe (fun _ => True))
    (R := fun iv oi => evalPureInterval fnEnv env iv = .ok oi)
    (fun _ _ _ _ h => evalOptIntervalExpr_of_pure_ok_iff h) hSafe, evalPureBox_eq_ok_iff]
  simp [and_assoc]

private def evalPureOptInt (fnEnv : PureExprEnv) (env : Env) : Option Expr → Except EvalError (Option Int)
  | none => .ok none
  | some e => (evalPureInt fnEnv env e).map some

private theorem evalOptIntExprList_eq_mapM_iff :
    ∀ {xs : List (Option Expr)} {st st' : RuntimeState} {vals : List (Option Int)},
      isPureExprOptList xs = true →
      (evalOptIntExprList fnEnv td env st xs = .ok (vals, st') ↔
        xs.mapM (evalPureOptInt fnEnv env) = .ok vals ∧ st' = st)
  | [], _, _, _, _ => by simp [evalOptIntExprList, pure, Except.pure, eq_comm]
  | none :: rest, _, _, _, hp => by
    simp only [isPureExprOptList] at hp
    simp only [evalOptIntExprList, List.mapM_cons, evalPureOptInt]; peel_monad
    simp only [Prod.exists, evalOptIntExprList_eq_mapM_iff hp]; grind
  | some e :: rest, _, _, _, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalOptIntExprList, List.mapM_cons, evalPureOptInt]; peel_monad
    simp only [Prod.exists, evalExpr_of_pure_ok_iff hp.1]
    constructor
    · rintro ⟨v, _, ⟨h1, rfl⟩, hR⟩
      cases v with
      | buf _ | ptr _ | task _ => simp at hR
      | int n => peel_monad at hR; simp only [Prod.exists, evalOptIntExprList_eq_mapM_iff hp.2] at hR; grind
    · rintro ⟨⟨_, ⟨n, h1, rfl⟩, ns, hR, rfl⟩, rfl⟩
      refine ⟨.int n, _, ⟨h1, rfl⟩, ?_⟩
      peel_monad; simp only [Prod.exists, evalOptIntExprList_eq_mapM_iff hp.2]; grind

theorem evalOptIntExprList_of_pure_ok_iff :
    ∀ {xs : List (Option Expr)} {st st' : RuntimeState} {vals : List (Option Int)},
      isPureExprOptList xs = true →
      (evalOptIntExprList fnEnv td env st xs = .ok (vals, st') ↔
        evalOptIntExprList fnEnv (fun _ => false) env {} xs = .ok (vals, {}) ∧ st' = st) := by
  intro xs st st' vals hp
  rw [evalOptIntExprList_eq_mapM_iff hp, evalOptIntExprList_eq_mapM_iff hp]; simp

theorem evalOptIntExprList_getElem_iff :
    ∀ {xs : List (Option Expr)} {vals : List (Option Int)},
      isPureExprOptList xs = true →
      (evalOptIntExprList fnEnv (fun _ => false) env {} xs = .ok (vals, {}) ↔
        vals.length = xs.length ∧
        ∀ (d : Nat) (oe : Option Expr) (ov : Option Int),
          xs[d]? = some oe → vals[d]? = some ov →
          match oe, ov with
          | none, none => True
          | some e, some v => evalPureInt fnEnv env e = .ok v
          | _, _ => False) := by
  intro xs vals hp
  rw [evalOptIntExprList_eq_mapM_iff hp]; simp only [and_true, list_mapM_except_ok_iff]
  refine and_congr_right fun _ => forall_congr' fun _ => forall_congr' fun oe =>
    forall_congr' fun ov => imp_congr_right fun _ => imp_congr_right fun _ => ?_
  cases oe <;> cases ov <;> simp [evalPureOptInt, except_map_eq_ok]

theorem evalDimExprs_alloc_iff {box : BoxExpr} {rawDims : List DimVal} {foldFactors : Nat → Option Int}
    (hSafe : BoxSafe (fun _ => True) box) (hBnd : isBoundedBox box = true) :
    evalDimExprs fnEnv td env st
      ((box.zipIdx).map fun (iv, d) =>
        { bounds := iv, stride := none, foldFactor := (foldFactors d).map Expr.const })
      1 DimVal.unfolded = .ok (rawDims, st') ↔
    st' = st ∧ ∃ eBox, evalPureBox fnEnv env box = .ok eBox ∧ rawDims.length = eBox.length ∧
      (∀ (d : Nat) (dv : DimVal) (oi : Option Int × Option Int),
        rawDims[d]? = some dv → eBox[d]? = some oi →
        oi = (some dv.min, some dv.max) ∧ dv.stride = 1 ∧
        dv.foldFactor = (foldFactors d).getD DimVal.unfolded) := by
  have _ := hBnd
  have hFoldEv : ∀ (s : RuntimeState) (d : Nat),
      evalOptIntExpr fnEnv td env s ((foldFactors d).map Expr.const) DimVal.unfolded =
        .ok ((foldFactors d).getD DimVal.unfolded, s) := fun s d => by
    cases foldFactors d <;> simp [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind]
  have hStep : ∀ (s s1 : RuntimeState) (p : IntervalExpr × Nat) (dv : DimVal),
      IntervalSafe (fun _ => True) p.1 →
      (evalDimExpr fnEnv td env s
          { bounds := p.1, stride := none, foldFactor := (foldFactors p.2).map Expr.const }
          1 DimVal.unfolded = .ok (dv, s1) ↔
        (evalPureInterval fnEnv env p.1 = .ok (some dv.min, some dv.max) ∧
          dv.stride = 1 ∧ dv.foldFactor = (foldFactors p.2).getD DimVal.unfolded) ∧ s1 = s) := by
    rintro s s1 ⟨iv, d⟩ ⟨lo, hi, str, fld⟩ hIvS
    unfold evalDimExpr; peel_monad
    simp only [Prod.exists, evalIntervalExpr_of_pure_ok_iff hIvS,
      evalOptIntExpr_of_pure_ok_iff (e? := none) (fun _ h => by cases h), hFoldEv,
      Except.ok.injEq, Prod.mk.injEq, DimVal.mk.injEq]
    constructor
    · rintro ⟨cIv, _, ⟨h1, rfl⟩, _, _, ⟨rfl, rfl⟩, _, _, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩, rfl⟩
      exact ⟨⟨h1, rfl, rfl⟩, rfl⟩
    · rintro ⟨⟨h1, rfl, rfl⟩, rfl⟩
      exact ⟨⟨lo, hi⟩, _, ⟨h1, rfl⟩, 1, _, ⟨rfl, rfl⟩, _, _, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩, rfl⟩
  rw [evalDimExprs, List.foldlM_map,
    foldlM_pure_ok_iff (P := fun p : IntervalExpr × Nat => IntervalSafe (fun _ => True) p.1)
      hStep (fun p hp => hSafe p.1 (mem_of_mem_zipIdx hp))]
  simp only [List.nil_append, List.length_zipIdx]
  constructor
  · rintro ⟨_, hlen, hall, rfl, rfl⟩
    refine ⟨rfl, rawDims.map (fun dv => (some dv.min, some dv.max)), ?_, by simp, ?_⟩
    · rw [evalPureBox_eq_ok_iff]
      refine ⟨by simp [hlen], fun d iv oi hiv hoi => ?_⟩
      have hd : d < rawDims.length := by have := (List.getElem?_eq_some_iff.mp hiv).1; omega
      have hdv := hall d (iv, d) rawDims[d] (by simp [List.getElem?_zipIdx, hiv]) (List.getElem?_eq_getElem hd)
      simp only [List.getElem?_map, List.getElem?_eq_getElem hd, Option.map_some, Option.some.injEq] at hoi
      exact hoi ▸ hdv.1
    · intro d dv oi hdv hoi
      simp only [List.getElem?_map, hdv, Option.map_some, Option.some.injEq] at hoi
      have hd : d < box.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
      exact ⟨hoi.symm, (hall d (box[d], d) dv (by simp [List.getElem?_zipIdx, List.getElem?_eq_getElem hd]) hdv).2⟩
  · rintro ⟨rfl, eBox, hP, hlen, hall⟩
    obtain ⟨hELen, hEGet⟩ := evalPureBox_eq_ok_iff.mp hP
    refine ⟨rawDims, by omega, fun d ⟨iv, k⟩ dv hzip hdv => ?_, rfl, rfl⟩
    have hd : d < box.length := by have := (List.getElem?_eq_some_iff.mp hzip).1; simp at this; omega
    simp only [List.getElem?_zipIdx, List.getElem?_eq_getElem hd, Option.map_some, Option.some.injEq,
      Prod.mk.injEq, Nat.zero_add] at hzip
    rcases hzip with ⟨rfl, rfl⟩
    have hdE : d < eBox.length := by omega
    obtain ⟨hOi, hStr, hFld⟩ := hall d dv eBox[d] hdv (List.getElem?_eq_getElem hdE)
    exact ⟨hOi ▸ hEGet d box[d] eBox[d] (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem hdE), hStr, hFld⟩

theorem evalDimExprs_alloc_props {box : BoxExpr} {rawDims : List DimVal} {foldFactors : Nat → Option Int}
    (hSafe : BoxSafe (fun _ => True) box) (hBnd : isBoundedBox box = true)
    (hFoldPos : ∀ d k, foldFactors d = some k → 0 < k)
    (hEv : evalDimExprs fnEnv td env st
      ((box.zipIdx).map fun (iv, d) =>
        { bounds := iv, stride := none, foldFactor := (foldFactors d).map Expr.const })
      1 DimVal.unfolded = .ok (rawDims, st')) :
    st' = st ∧ dropTrailingBroadcasts rawDims = rawDims ∧
    rawDims.all (fun d => d.allocExtent ≥ 0) = true ∧
    (∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.foldFactor = (foldFactors d).getD DimVal.unfolded) ∧
    ∃ eBox, evalPureBox fnEnv env box = .ok eBox ∧ rawDims.length = box.length ∧
      (∀ (d : Nat) (dv : DimVal) (oi : Option Int × Option Int),
        rawDims[d]? = some dv → eBox[d]? = some oi → oi = (some dv.min, some dv.max)) ∧
      ∀ c : Coord,
        (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔
        MathBuf.CoordInOptBox eBox c := by
  obtain ⟨rfl, eBox, hP, hlen, hall⟩ := (evalDimExprs_alloc_iff hSafe hBnd).mp hEv
  have hLenBox : eBox.length = box.length := (evalPureBox_getElem?_ok hP).1
  have hAllD : ∀ (d : Nat) (dv : DimVal), rawDims[d]? = some dv →
      dv.stride = 1 ∧ dv.foldFactor = (foldFactors d).getD DimVal.unfolded := fun d dv hdv => by
    have hdE : d < eBox.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
    exact (hall d dv eBox[d] hdv (List.getElem?_eq_getElem hdE)).2
  refine ⟨rfl, dropTrailingBroadcasts_of_nonBroadcast (fun dv hdv => by
      obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hdv
      have := (hAllD d _ (List.getElem?_eq_getElem hd)).1; omega),
    ?_, hAllD, eBox, hP, by omega, fun d dv oi h1 h2 => (hall d dv oi h1 h2).1, fun c => ⟨?_, ?_⟩⟩
  · rw [List.all_eq_true]; intro dv hdv
    obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hdv
    simp only [DimVal.allocExtent, (hAllD d _ (List.getElem?_eq_getElem hd)).2, decide_eq_true_eq]
    cases hff : foldFactors d with
    | none => simp [DimVal.unfolded, DimVal.extent]; split <;> omega
    | some k => have := hFoldPos d k hff; simp [this]; omega
  · intro hCont i lo? hi? hiE
    have hiR : i < rawDims.length := by have := (List.getElem?_eq_some_iff.mp hiE).1; omega
    obtain ⟨hOiEq, hStr, _⟩ := hall i rawDims[i] (lo?, hi?) (List.getElem?_eq_getElem hiR) hiE
    rcases Prod.mk.inj hOiEq with ⟨rfl, rfl⟩
    rcases hCont i rawDims[i] (List.getElem?_eq_getElem hiR) with hZ | ⟨h1, h2⟩
    · omega
    · exact ⟨fun _ h => by cases h; exact h1, fun _ h => by cases h; exact h2⟩
  · intro hIn i d hiR
    have hiE : i < eBox.length := by have := (List.getElem?_eq_some_iff.mp hiR).1; omega
    obtain ⟨hOiEq, _, _⟩ := hall i d eBox[i] hiR (List.getElem?_eq_getElem hiE)
    obtain ⟨h1, h2⟩ := hIn i (some d.min) (some d.max) (by rw [List.getElem?_eq_getElem hiE, hOiEq])
    exact Or.inr ⟨h1 d.min rfl, h2 d.max rfl⟩

theorem evalLetExprBindings_pure_iff :
    ∀ {lets : List (Var × Expr)} {env env' : Env} {st st' : RuntimeState},
      (∀ p ∈ lets, isPureExpr p.2 = true) →
      (evalLetExprBindings fnEnv td env st lets = .ok (env', st') ↔
        lets.foldlM (fun e (v, expr) => do
          let rv ← evalPureExpr fnEnv e expr
          .ok (e.set v rv)) env = .ok env' ∧ st' = st)
  | [], _, _, _, _, _ => by simp [evalLetExprBindings, pure, Except.pure, eq_comm]
  | (v, e) :: rest, _, _, _, _, hp => by
    simp only [evalLetExprBindings, List.foldlM_cons]; peel_monad
    simp only [Prod.exists, evalExpr_of_pure_ok_iff (hp _ List.mem_cons_self),
      evalLetExprBindings_pure_iff (fun p h => hp p (List.mem_cons_of_mem _ h))]; grind

theorem evalExpr_constBuf_readBuf_eq (h : Heap) (cb : ConstBuffer) {c : Coord}
    (hCont : (BufferVal.ofConst cb).ContainsCoord c) :
    h.readBuf (BufferVal.ofConst cb) c = cb.read c := by
  have hContB := (containsCoord_iff (BufferVal.ofConst cb) c).mpr hCont
  simp only [Heap.readBuf, hContB, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  simp only [BufferVal.ofConst, BufferVal.toAllocCoord, ConstBuffer.read]
  have hFold : foldCoord cb.dims ((CoordMap.identity cb.dims.length).eval c) = foldCoord cb.dims c := by
    unfold foldCoord; apply List.map_congr_left; rintro ⟨d, i⟩ hp
    have hi : i < cb.dims.length := by
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk; simp only [List.length_zipIdx] at hk; omega
    simp [CoordMap.identity, CoordMap.eval, List.getD_eq_getElem?_getD, List.getElem?_range hi]
  rw [hFold]

theorem evalExpr_binOp_int_inv {op : BinOp} {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (h : evalExpr fnEnv td env st (.binOp op a b) = .ok (v, st')) :
    st' = st ∧ ∃ va vb, evalExpr fnEnv td env st a = .ok (va, st) ∧
      evalExpr fnEnv td env st b = .ok (vb, st) ∧ evalBinOp op va vb = .ok v := by
  simp only [evalExpr] at h; peel_monad at h; simp only [Prod.exists] at h
  rcases h with ⟨va, st1, ha, vb, st2, hb, r, hbin, rfl, rfl⟩
  obtain ⟨_, rfl⟩ := (evalExpr_of_pure_ok_iff hpa).mp ha
  obtain ⟨_, rfl⟩ := (evalExpr_of_pure_ok_iff hpb).mp hb
  exact ⟨rfl, va, vb, ha, hb, hbin⟩

theorem evalExpr_or_truthy_inv {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (h : evalExpr fnEnv td env st (.or a b) = .ok (v, st')) (ht : v.isTruthy = true) :
    st' = st ∧ ∃ va vb, evalExpr fnEnv td env st a = .ok (va, st) ∧
      evalExpr fnEnv td env st b = .ok (vb, st) ∧ (va.isTruthy = true ∨ vb.isTruthy = true) := by
  obtain ⟨rfl, va, vb, ha, hb, hbin⟩ := evalExpr_binOp_int_inv hpa hpb h
  refine ⟨rfl, va, vb, ha, hb, ?_⟩
  have hbin' : v = .int (ofBool (va.isTruthy || vb.isTruthy)) := by
    cases va <;> cases vb <;> simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin <;> exact hbin.symm
  cases h1 : va.isTruthy <;> cases h2 : vb.isTruthy <;> simp_all [RuntimeVal.isTruthy, ofBool]

theorem evalExpr_and_truthy_inv {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (h : evalExpr fnEnv td env st (.and a b) = .ok (v, st')) (ht : v.isTruthy = true) :
    st' = st ∧ ∃ va vb, evalExpr fnEnv td env st a = .ok (va, st) ∧
      evalExpr fnEnv td env st b = .ok (vb, st) ∧ va.isTruthy = true ∧ vb.isTruthy = true := by
  obtain ⟨rfl, va, vb, ha, hb, hbin⟩ := evalExpr_binOp_int_inv hpa hpb h
  refine ⟨rfl, va, vb, ha, hb, ?_⟩
  have hbin' : v = .int (ofBool (va.isTruthy && vb.isTruthy)) := by
    cases va <;> cases vb <;> simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin <;> exact hbin.symm
  cases h1 : va.isTruthy <;> cases h2 : vb.isTruthy <;> simp_all [RuntimeVal.isTruthy, ofBool]

theorem isPureExpr_intervalEmptyGuardExpr {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun _ => True) iv) : isPureExpr (intervalEmptyGuardExpr iv) = true := by
  unfold intervalEmptyGuardExpr
  cases hm : iv.min <;> cases hM : iv.max <;> simp [Expr.lt, isPureExpr]
  exact ⟨(hSafe.2 _ hM).1, (hSafe.1 _ hm).1⟩

theorem isPureExpr_boxIsEmptyExpr {box : BoxExpr} (hSafe : BoxSafe (fun _ => True) box) :
    isPureExpr (boxIsEmptyExpr box) = true := by
  induction box with
  | nil => rfl
  | cons iv rest ih =>
    simp only [boxIsEmptyExpr, List.foldr_cons, Expr.or, isPureExpr, Bool.and_eq_true]
    exact ⟨isPureExpr_intervalEmptyGuardExpr (hSafe iv List.mem_cons_self),
      ih (fun x hx => hSafe x (List.mem_cons_of_mem _ hx))⟩

theorem isPureExpr_exprAll {es : List Expr} (h : ∀ e ∈ es, isPureExpr e = true) :
    isPureExpr (exprAll es) = true := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [exprAll, List.foldr_cons, Expr.and, isPureExpr, Bool.and_eq_true]
    exact ⟨h e List.mem_cons_self, ih (fun x hx => h x (List.mem_cons_of_mem _ hx))⟩

theorem isPureExpr_exprAny {es : List Expr} (h : ∀ e ∈ es, isPureExpr e = true) :
    isPureExpr (exprAny es) = true := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [exprAny, List.foldr_cons, Expr.or, isPureExpr, Bool.and_eq_true]
    exact ⟨h e List.mem_cons_self, ih (fun x hx => h x (List.mem_cons_of_mem _ hx))⟩

theorem isPureExpr_boxCoveredByExtBufExpr (v : Var) {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) : isPureExpr (boxCoveredByExtBufExpr v box) = true := by
  apply isPureExpr_exprAll; intro e he; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp he
  have hIvS := hSafe iv (mem_of_mem_zipIdx hmem)
  simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
  exact ⟨by cases hm : iv.min with | none => rfl | some eLo => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 eLo hm).1],
         by cases hM : iv.max with | none => rfl | some eHi => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 eHi hM).1]⟩

theorem isPureExpr_boxCoveredByConstBufExpr (cb : ConstBuffer) {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) : isPureExpr (boxCoveredByConstBufExpr cb box) = true := by
  apply isPureExpr_exprAll; intro e he; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp he
  have hIvS := hSafe iv (mem_of_mem_zipIdx hmem)
  dsimp only; split
  · rfl
  · simp only [Expr.and, isPureExpr, Bool.and_eq_true]
    exact ⟨by cases hm : iv.min with | none => rfl | some eLo => simp [Expr.le, isPureExpr, (hIvS.1 eLo hm).1],
           by cases hM : iv.max with | none => rfl | some eHi => simp [Expr.le, isPureExpr, (hIvS.2 eHi hM).1]⟩

private theorem evalExpr_intCmp_inv {op : BinOp} {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true) (hop : op = .lt ∨ op = .le)
    (h : evalExpr fnEnv td env st (.binOp op a b) = .ok (v, st')) :
    st' = st ∧ ∃ x y : Int, evalExpr fnEnv td env st a = .ok (.int x, st) ∧
      evalExpr fnEnv td env st b = .ok (.int y, st) ∧ v = .int (evalIntBinOp op x y) := by
  obtain ⟨rfl, va, vb, ha, hb, hbin⟩ := evalExpr_binOp_int_inv hpa hpb h
  rcases hop with rfl | rfl <;> cases va <;> cases vb <;> simp [evalBinOp] at hbin
  all_goals exact ⟨rfl, _, _, ha, hb, hbin.symm⟩

private theorem evalExpr_exprAll_truthy_inv {es : List Expr} {v : RuntimeVal}
    (hp : isPureExpr (exprAll es) = true)
    (h : evalExpr fnEnv td env st (exprAll es) = .ok (v, st')) (ht : v.isTruthy = true) :
    st' = st ∧ ∀ (i : Nat) (e : Expr), es[i]? = some e →
      isPureExpr e = true ∧ ∃ vi, evalExpr fnEnv td env st e = .ok (vi, st) ∧ vi.isTruthy = true := by
  induction es generalizing v st' with
  | nil =>
    simp only [exprAll, List.foldr_nil, evalExpr, Except.ok.injEq, Prod.mk.injEq] at h
    exact ⟨h.2.symm, fun _ _ hi => by simp at hi⟩
  | cons e rest ih =>
    simp only [exprAll, List.foldr_cons, Expr.and, isPureExpr, Bool.and_eq_true] at hp
    obtain ⟨rfl, v0, vr, h0, hr, ht0, htr⟩ := evalExpr_and_truthy_inv hp.1 hp.2 h ht
    obtain ⟨_, hallR⟩ := ih hp.2 hr htr
    refine ⟨rfl, fun i e' hi => ?_⟩
    cases i with | zero => simp at hi; subst hi; exact ⟨hp.1, v0, h0, ht0⟩ | succ i' => exact hallR i' e' hi

private theorem evalExpr_ivBounds_truthy_inv {iv : IntervalExpr} {loE hiE : Expr}
    {minB maxB : Int} {v1 v2 : RuntimeVal} (hSafe : IntervalSafe (fun _ => True) iv)
    (hpLo : isPureExpr loE = true) (hpHi : isPureExpr hiE = true)
    (hLoE : evalExpr fnEnv td env st loE = .ok (.int minB, st))
    (hHiE : evalExpr fnEnv td env st hiE = .ok (.int maxB, st))
    {eLo eHi : Expr} (hm : iv.min = some eLo) (hM : iv.max = some eHi)
    (h1 : evalExpr fnEnv td env st (.le loE eLo) = .ok (v1, st))
    (h2 : evalExpr fnEnv td env st (.le eHi hiE) = .ok (v2, st))
    (ht1 : v1.isTruthy = true) (ht2 : v2.isTruthy = true) :
    ∃ lo hi : Int, evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧ minB ≤ lo ∧ hi ≤ maxB := by
  obtain ⟨_, c1, vLo, hc1, heLo, rfl⟩ := evalExpr_intCmp_inv hpLo (hSafe.1 eLo hm).1 (Or.inr rfl) h1
  obtain ⟨_, vHi, c2, heHi, hc2, rfl⟩ := evalExpr_intCmp_inv (hSafe.2 eHi hM).1 hpHi (Or.inr rfl) h2
  rw [hLoE] at hc1; rw [hHiE] at hc2
  simp only [Except.ok.injEq, Prod.mk.injEq, RuntimeVal.int.injEq] at hc1 hc2
  simp [evalIntBinOp, RuntimeVal.isTruthy, ofBool] at ht1 ht2
  exact ⟨vLo, vHi, by simp [evalPureInterval, hm, hM,
    evalPureInt_of_evalExpr_int (hSafe.1 eLo hm).1 heLo,
    evalPureInt_of_evalExpr_int (hSafe.2 eHi hM).1 heHi, bind, Except.bind, Except.map],
    hc1.1 ▸ ht1, hc2.1 ▸ ht2⟩

theorem evalExpr_boxIsEmptyExpr_truthy_inv :
    ∀ {box : BoxExpr} {v : RuntimeVal}, BoxSafe (fun _ => True) box →
      evalExpr fnEnv td env st (boxIsEmptyExpr box) = .ok (v, st') → v.isTruthy = true →
      st' = st ∧ ∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int),
        box[d]? = some iv ∧ evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧ hi < lo := by
  intro box; induction box generalizing st' with
  | nil =>
    intro v _ h ht; simp only [boxIsEmptyExpr, List.foldr_nil, evalExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [RuntimeVal.isTruthy] at ht
  | cons iv rest ih =>
    intro v hSafe h ht
    have hIvS := hSafe iv List.mem_cons_self
    have hRestS : BoxSafe (fun _ => True) rest := fun x hx => hSafe x (List.mem_cons_of_mem _ hx)
    obtain ⟨rfl, v1, v2, h1, h2, ht1 | ht2⟩ :=
      evalExpr_or_truthy_inv (isPureExpr_intervalEmptyGuardExpr hIvS) (isPureExpr_boxIsEmptyExpr hRestS) h ht
    · refine ⟨rfl, 0, iv, ?_⟩
      cases hm : iv.min <;> cases hM : iv.max <;> simp only [intervalEmptyGuardExpr, hm, hM] at h1
      case some.some eLo eHi =>
        obtain ⟨_, vHi, vLo, ha, hb, rfl⟩ :=
          evalExpr_intCmp_inv (hIvS.2 eHi hM).1 (hIvS.1 eLo hm).1 (Or.inl rfl) h1
        simp [evalIntBinOp, RuntimeVal.isTruthy, ofBool] at ht1
        exact ⟨vLo, vHi, rfl, by simp [evalPureInterval, hm, hM,
          evalPureInt_of_evalExpr_int (hIvS.1 eLo hm).1 hb,
          evalPureInt_of_evalExpr_int (hIvS.2 eHi hM).1 ha, bind, Except.bind, Except.map], ht1⟩
      all_goals (simp [evalExpr] at h1; rcases h1 with ⟨rfl, _⟩; simp [RuntimeVal.isTruthy] at ht1)
    · obtain ⟨_, d, iv', lo, hi, hget, hEv, hlt⟩ := ih hRestS h2 ht2
      exact ⟨rfl, d + 1, iv', lo, hi, by simpa using hget, hEv, hlt⟩

theorem evalExpr_boxCoveredByConstBufExpr_truthy_inv (cb : ConstBuffer) {box : BoxExpr} {v : RuntimeVal}
    (hSafe : BoxSafe (fun _ => True) box)
    (h : evalExpr fnEnv td env st (boxCoveredByConstBufExpr cb box) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∀ (d : Nat) (iv : IntervalExpr), box[d]? = some iv →
      (cb.dim d).stride = 0 ∨ ∃ lo hi : Int,
        evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧
        (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max := by
  obtain ⟨rfl, hall⟩ := evalExpr_exprAll_truthy_inv (isPureExpr_boxCoveredByConstBufExpr cb hSafe) h ht
  refine ⟨rfl, fun d iv hd => ?_⟩
  obtain ⟨hP, vi, hvi, htvi⟩ := hall d _ (by simp [List.getElem?_map, List.getElem?_zipIdx, hd]; rfl)
  by_cases hStr : (cb.dim d).stride = 0
  · exact Or.inl hStr
  · right
    simp only [hStr, ↓reduceIte, Expr.and, isPureExpr, Bool.and_eq_true] at hvi hP
    obtain ⟨_, v1, v2, h1, h2, ht1, ht2⟩ := evalExpr_and_truthy_inv hP.1 hP.2 hvi htvi
    cases hm : iv.min with
    | none => simp [hm, evalExpr] at h1; rcases h1 with ⟨rfl, _⟩; simp [RuntimeVal.isTruthy] at ht1
    | some eLo =>
      cases hM : iv.max with
      | none => simp [hM, evalExpr] at h2; rcases h2 with ⟨rfl, _⟩; simp [RuntimeVal.isTruthy] at ht2
      | some eHi =>
        rw [hm] at h1; rw [hM] at h2
        exact evalExpr_ivBounds_truthy_inv (hSafe iv (List.mem_of_getElem? hd)) rfl rfl
          (by simp [evalExpr]) (by simp [evalExpr]) hm hM h1 h2 ht1 ht2

theorem evalExpr_boxCoveredByExtBufExpr_truthy_inv {vBuf : Var} {bv : BufferVal}
    (hlk : env.lookupBuf vBuf = some bv) {box : BoxExpr} {v : RuntimeVal}
    (hSafe : BoxSafe (fun _ => True) box) (hBnd : isBoundedBox box = true)
    (h : evalExpr fnEnv td env st (boxCoveredByExtBufExpr vBuf box) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∀ (d : Nat) (iv : IntervalExpr), box[d]? = some iv →
      (bv.dim d).stride = 0 ∨ ∃ lo hi : Int,
        evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧
        (bv.dim d).min ≤ lo ∧ hi ≤ (bv.dim d).max := by
  obtain ⟨rfl, hall⟩ := evalExpr_exprAll_truthy_inv (isPureExpr_boxCoveredByExtBufExpr vBuf hSafe) h ht
  refine ⟨rfl, fun d iv hd => ?_⟩
  have hIvMem := List.mem_of_getElem? hd
  obtain ⟨⟨eLo, hm⟩, ⟨eHi, hM⟩⟩ := by
    simpa [isBoundedInterval, Option.isSome_iff_exists] using List.all_eq_true.mp hBnd iv hIvMem
  obtain ⟨hP, vi, hvi, htvi⟩ := hall d _ (by simp [List.getElem?_map, List.getElem?_zipIdx, hd]; rfl)
  rw [hm, hM] at hvi hP
  simp only [Expr.or, Expr.and, isPureExpr, Bool.and_eq_true] at hP
  obtain ⟨_, vBc, vLH, hBc, hLH, htBc | htLH⟩ := evalExpr_or_truthy_inv hP.1
    (by simp [Expr.and, isPureExpr, hP.2]) hvi htvi
  · left
    simp only [Expr.eq, Expr.bufStride, evalExpr, hlk, evalBufField, bind, Except.bind,
      evalBinOp, evalIntBinOp, Except.ok.injEq, Prod.mk.injEq] at hBc
    rw [← hBc.1] at htBc; simp [RuntimeVal.isTruthy, ofBool] at htBc; exact htBc
  · right
    obtain ⟨_, v1, v2, h1, h2, ht1, ht2⟩ := evalExpr_and_truthy_inv hP.2.1 hP.2.2 hLH htLH
    exact evalExpr_ivBounds_truthy_inv (hSafe iv hIvMem) (by simp [Expr.bufMin, isPureExpr])
      (by simp [Expr.bufMax, isPureExpr]) (by simp [Expr.bufMin, evalExpr, hlk, evalBufField])
      (by simp [Expr.bufMax, evalExpr, hlk, evalBufField]) hm hM h1 h2 ht1 ht2

private theorem isPureExpr_pointCoveredByIntervalsExpr {e : Expr} {ivs : List (Expr × Expr)}
    (hpe : isPureExpr e = true) (hpIvs : ∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true) :
    isPureExpr (pointCoveredByIntervalsExpr e ivs) = true :=
  isPureExpr_exprAny fun _ hx => by
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
    simp [Expr.and, Expr.le, isPureExpr, (hpIvs p hp).1, (hpIvs p hp).2, hpe]

theorem evalExpr_pointCoveredByIntervalsExpr_pure {xE : Expr} {x : Int}
    (hpx : isPureExpr xE = true) (hx : evalExpr fnEnv td env st xE = .ok (.int x, st)) :
    ∀ {ivs : List (Expr × Expr)} {v : RuntimeVal},
      (∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true) →
      evalExpr fnEnv td env st (pointCoveredByIntervalsExpr xE ivs) = .ok (v, st') →
      st' = st ∧ ∃ evalIvs : List (Int × Int), ivs.length = evalIvs.length ∧
        ∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
          evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧
          evalExpr fnEnv td env st p.2 = .ok (.int q.2, st) := by
  intro ivs; induction ivs generalizing st' with
  | nil =>
    intro v _ h
    simp only [pointCoveredByIntervalsExpr, List.map_nil, exprAny, List.foldr_nil,
      evalExpr, Except.ok.injEq, Prod.mk.injEq] at h
    exact ⟨h.2.symm, [], rfl, fun _ _ _ hk => by simp at hk⟩
  | cons ab rest ih =>
    intro v hp h; rcases ab with ⟨a, b⟩
    have ⟨hpa, hpb⟩ := hp (a, b) List.mem_cons_self
    have hpR : ∀ p ∈ rest, isPureExpr p.1 = true ∧ isPureExpr p.2 = true :=
      fun p hm => hp p (List.mem_cons_of_mem _ hm)
    simp only [pointCoveredByIntervalsExpr, List.map_cons, exprAny, List.foldr_cons] at h
    obtain ⟨rfl, _, _, hHead, hRest, _⟩ := evalExpr_binOp_int_inv
      (by simp [Expr.and, Expr.le, isPureExpr, hpa, hpb, hpx])
      (isPureExpr_pointCoveredByIntervalsExpr hpx hpR) h
    obtain ⟨_, _, _, h1, h2, _⟩ := evalExpr_binOp_int_inv
      (by simp [Expr.le, isPureExpr, hpa, hpx]) (by simp [Expr.le, isPureExpr, hpx, hpb]) hHead
    obtain ⟨_, qa, _, ha, _, _⟩ := evalExpr_intCmp_inv hpa hpx (Or.inr rfl) h1
    obtain ⟨_, _, qb, _, hb, _⟩ := evalExpr_intCmp_inv hpx hpb (Or.inr rfl) h2
    obtain ⟨_, eRest, hlR, hEvR⟩ := ih hpR hRest
    refine ⟨rfl, (qa, qb) :: eRest, by simp [hlR], fun i p q hp' hq' => ?_⟩
    cases i with | zero => simp at hp' hq'; subst hp'; subst hq'; exact ⟨ha, hb⟩ | succ i' => exact hEvR i' p q hp' hq'

theorem evalExpr_finiteIntervalCoverCheck_truthy_inv {L R : Expr} {vL vR : Int}
    {ivs : List (Expr × Expr)} {v : RuntimeVal}
    (hpL : isPureExpr L = true) (hpR : isPureExpr R = true)
    (hL : evalExpr fnEnv td env st L = .ok (.int vL, st))
    (hR : evalExpr fnEnv td env st R = .ok (.int vR, st))
    (hpIvs : ∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true)
    (h : evalExpr fnEnv td env st (finiteIntervalCoverCheck L R ivs) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∃ evalIvs : List (Int × Int), ivs.length = evalIvs.length ∧
      (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ivs[i]? = some p → evalIvs[i]? = some q →
        evalPureInt fnEnv env p.1 = .ok q.1 ∧ evalPureInt fnEnv env p.2 = .ok q.2) ∧
      ∀ x : Int, vL ≤ x → x ≤ vR → ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2 := by
  have hpSuccs : isPureExpr (exprAll (ivs.map fun (_, b) =>
      .or (.le R b) (.or (.lt b L) (pointCoveredByIntervalsExpr (.add b (.const 1)) ivs)))) = true :=
    isPureExpr_exprAll fun _ he => by
      obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp he
      have hpb : isPureExpr b = true := (hpIvs (a, b) hab).2
      simp only [Expr.or, Expr.le, Expr.lt, isPureExpr, Bool.and_eq_true, hpR, hpL, hpb, true_and, and_true]
      exact isPureExpr_pointCoveredByIntervalsExpr (by simp [Expr.add, isPureExpr, hpb]) hpIvs
  have hpCovL := isPureExpr_pointCoveredByIntervalsExpr hpL hpIvs
  unfold finiteIntervalCoverCheck at h
  obtain ⟨rfl, _, _, _, hAnd, _⟩ := evalExpr_or_truthy_inv
    (by simp [Expr.lt, isPureExpr, hpR, hpL]) (by simp [Expr.and, isPureExpr, hpCovL, hpSuccs]) h ht
  obtain ⟨_, _, _, hCovL, _, _⟩ := evalExpr_binOp_int_inv hpCovL hpSuccs hAnd
  obtain ⟨_, evalIvs, hLen, hEv⟩ := evalExpr_pointCoveredByIntervalsExpr_pure hpL hL hpIvs hCovL
  obtain ⟨b, hCheck, hIff⟩ := evalExpr_finiteIntervalCoverCheck hL hR hLen hEv
  unfold finiteIntervalCoverCheck at hCheck
  rw [hCheck, Except.ok.injEq, Prod.mk.injEq] at h
  have hbTrue : b = true := by rw [← h.1] at ht; cases b <;> simp [RuntimeVal.isTruthy, ofBool] at ht ⊢
  refine ⟨rfl, evalIvs, hLen, fun i p q hp' hq' => ?_, hIff.mp hbTrue⟩
  have ⟨h1, h2⟩ := hEv i p q hp' hq'
  have hp'M := hpIvs p (List.mem_of_getElem? hp')
  exact ⟨evalPureInt_of_evalExpr_int hp'M.1 h1, evalPureInt_of_evalExpr_int hp'M.2 h2⟩

end

end Slinky.Builder
