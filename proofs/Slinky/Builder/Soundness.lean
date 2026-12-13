/-
End-to-end soundness and completeness proofs for the verified DAG-based `buildPipeline`:

- `buildPipeline_sound : BuildPipelineSound buildPipeline`
- `buildPipeline_complete : BuildPipelineComplete buildPipeline`

Zero `sorry`, zero extra axioms (standard Lean axioms only).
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
public import Slinky.Builder.Emit
public import Slinky.Builder.ViewLemmas

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure Expression, Buffer & Statement Evaluation Helpers -/

theorem dropTrailingBroadcasts_of_nonBroadcast {dims : List DimVal}
    (hNb : ∀ d ∈ dims, d.stride ≠ 0) :
    dropTrailingBroadcasts dims = dims := by
  unfold dropTrailingBroadcasts
  have hDrop : dims.reverse.dropWhile DimVal.isBroadcast = dims.reverse := by
    cases hr : dims.reverse with
    | nil => rfl
    | cons d rest =>
      have hdMem : d ∈ dims := List.mem_reverse.mp (hr ▸ List.mem_cons_self)
      have hne : d.stride ≠ 0 := hNb d hdMem
      have hF : d.isBroadcast = false := by
        unfold DimVal.isBroadcast
        simp [beq_false_of_ne hne]
      simp [List.dropWhile, hF]
  rw [hDrop, List.reverse_reverse]

theorem evalExpr_of_evalPureExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} {v : RuntimeVal}
    (hp : isPureExpr e = true) (h : evalPureExpr fnEnv env e = .ok v) :
    evalExpr fnEnv td env st e = .ok (v, st) := by
  rw [evalExpr_eq_evalPureExpr hp, h]; rfl

theorem evalExpr_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {e : Expr} {v : RuntimeVal}
    (hp : isPureExpr e = true) :
    evalExpr fnEnv td env st e = .ok (v, st') ↔
      evalPureExpr fnEnv env e = .ok v ∧ st' = st := by
  rw [evalExpr_eq_evalPureExpr hp]
  cases h : evalPureExpr fnEnv env e with
  | error _ => simp [Except.map]
  | ok w =>
    simp only [Except.map, Except.ok.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩

theorem evalIntExpr_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {e : Expr} {n : Int}
    (hp : isPureExpr e = true) :
    evalIntExpr fnEnv td env st e = .ok (n, st') ↔
      evalPureInt fnEnv env e = .ok n ∧ st' = st :=
  evalIntExpr_ok_iff_evalPureInt_ok hp

theorem evalPureInt_of_evalExpr_int {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} {n : Int}
    (hp : isPureExpr e = true)
    (h : evalExpr fnEnv td env st e = .ok (.int n, st)) :
    evalPureInt fnEnv env e = .ok n := by
  have hP := ((evalExpr_of_pure_ok_iff hp).mp h).1
  unfold evalPureInt; simp [hP, bind, Except.bind]

theorem evalOptIntExpr_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {e? : Option Expr} {dflt n : Int}
    (hp : ∀ e, e? = some e → isPureExpr e = true) :
    evalOptIntExpr fnEnv td env st e? dflt = .ok (n, st') ↔
      (match e? with | some e => evalPureInt fnEnv env e = .ok n | none => n = dflt) ∧ st' = st := by
  cases e? with
  | none =>
    simp only [evalOptIntExpr, Except.ok.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
  | some e =>
    simpa [evalOptIntExpr] using evalIntExpr_of_pure_ok_iff (hp e rfl)

theorem evalIntervalExpr_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {iv : IntervalExpr} {cIv : Interval}
    (hSafe : IntervalSafe (fun _ => True) iv) :
    evalIntervalExpr fnEnv td env st iv = .ok (cIv, st') ↔
      evalPureInterval fnEnv env iv = .ok (some cIv.min, some cIv.max) ∧ st' = st := by
  rcases iv with ⟨mMin, mMax⟩
  rcases cIv with ⟨lo, hi⟩
  cases mMin with
  | none =>
    cases mMax with
    | none => simp [evalIntervalExpr, evalPureInterval, bind, Except.bind]
    | some eHi =>
      simp only [evalIntervalExpr, evalPureInterval, bind, Except.bind]
      cases evalPureInt fnEnv env eHi <;> simp [Except.map]
  | some eLo =>
    cases mMax with
    | none =>
      simp only [evalIntervalExpr, evalPureInterval, bind, Except.bind]
      cases evalPureInt fnEnv env eLo <;> simp [Except.map]
    | some eHi =>
      have hpLo := (hSafe.1 eLo rfl).1
      have hpHi := (hSafe.2 eHi rfl).1
      simp only [evalIntervalExpr, evalPureInterval, bind, Except.bind, Except.map]
      constructor
      · intro h
        cases h1 : evalIntExpr fnEnv td env st eLo with
        | error _ => simp [h1] at h
        | ok p1 =>
          rcases p1 with ⟨vLo, st1⟩
          obtain ⟨hPLo, hst1⟩ := (evalIntExpr_of_pure_ok_iff hpLo).mp h1
          subst st1
          simp only [h1] at h
          cases h2 : evalIntExpr fnEnv td env st eHi with
          | error _ => simp [h2] at h
          | ok p2 =>
            rcases p2 with ⟨vHi, st2⟩
            obtain ⟨hPHi, hst2⟩ := (evalIntExpr_of_pure_ok_iff hpHi).mp h2
            subst st2
            simp only [h2, Except.ok.injEq, Prod.mk.injEq, Interval.mk.injEq] at h
            rcases h with ⟨⟨rfl, rfl⟩, hst'⟩
            subst st'
            exact ⟨by simp [hPLo, hPHi], rfl⟩
      · rintro ⟨hP, hst'⟩
        subst st'
        cases h1 : evalPureInt fnEnv env eLo with
        | error _ => simp [h1] at hP
        | ok vLo =>
          simp only [h1] at hP
          cases h2 : evalPureInt fnEnv env eHi with
          | error _ => simp [h2] at hP
          | ok vHi =>
            simp only [h2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hP
            rcases hP with ⟨rfl, rfl⟩
            have he1 := (evalIntExpr_of_pure_ok_iff (td := td) (st := st) hpLo).mpr ⟨h1, rfl⟩
            have he2 := (evalIntExpr_of_pure_ok_iff (td := td) (st := st) hpHi).mpr ⟨h2, rfl⟩
            simp [he1, he2]

theorem evalOptIntervalExpr_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {iv : IntervalExpr} {oi : Option Int × Option Int}
    (hSafe : IntervalSafe (fun _ => True) iv) :
    evalOptIntervalExpr fnEnv td env st iv = .ok (oi, st') ↔
      evalPureInterval fnEnv env iv = .ok oi ∧ st' = st := by
  rcases iv with ⟨mMin, mMax⟩
  rcases oi with ⟨lo?, hi?⟩
  unfold evalOptIntervalExpr evalPureInterval
  simp only [bind, Except.bind, Except.map]
  cases mMin with
  | none =>
    cases mMax with
    | none =>
      simp only [Except.ok.injEq, Prod.mk.injEq]
      constructor
      · rintro ⟨⟨rfl, rfl⟩, rfl⟩; exact ⟨⟨rfl, rfl⟩, rfl⟩
      · rintro ⟨⟨rfl, rfl⟩, rfl⟩; exact ⟨⟨rfl, rfl⟩, rfl⟩
    | some eHi =>
      have hpHi := (hSafe.2 eHi rfl).1
      constructor
      · intro h
        cases h2 : evalIntExpr fnEnv td env st eHi with
        | error _ => simp [h2] at h
        | ok p2 =>
          rcases p2 with ⟨vHi, st2⟩
          obtain ⟨hPHi, hst2⟩ := (evalIntExpr_of_pure_ok_iff hpHi).mp h2
          subst st2
          simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
          rcases h with ⟨⟨rfl, rfl⟩, hst'⟩
          subst st'
          exact ⟨by simp [hPHi], rfl⟩
      · rintro ⟨hP, hst'⟩
        subst st'
        cases h2 : evalPureInt fnEnv env eHi with
        | error _ => simp [h2] at hP
        | ok vHi =>
          simp only [h2, Except.ok.injEq, Prod.mk.injEq] at hP
          rcases hP with ⟨rfl, rfl⟩
          have he2 := (evalIntExpr_of_pure_ok_iff (td := td) (st := st) hpHi).mpr ⟨h2, rfl⟩
          simp [he2]
  | some eLo =>
    have hpLo := (hSafe.1 eLo rfl).1
    cases mMax with
    | none =>
      constructor
      · intro h
        cases h1 : evalIntExpr fnEnv td env st eLo with
        | error _ => simp [h1] at h
        | ok p1 =>
          rcases p1 with ⟨vLo, st1⟩
          obtain ⟨hPLo, hst1⟩ := (evalIntExpr_of_pure_ok_iff hpLo).mp h1
          subst st1
          simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
          rcases h with ⟨⟨rfl, rfl⟩, hst'⟩
          subst st'
          exact ⟨by simp [hPLo], rfl⟩
      · rintro ⟨hP, hst'⟩
        subst st'
        cases h1 : evalPureInt fnEnv env eLo with
        | error _ => simp [h1] at hP
        | ok vLo =>
          simp only [h1, Except.ok.injEq, Prod.mk.injEq] at hP
          rcases hP with ⟨rfl, rfl⟩
          have he1 := (evalIntExpr_of_pure_ok_iff (td := td) (st := st) hpLo).mpr ⟨h1, rfl⟩
          simp [he1]
    | some eHi =>
      have hpHi := (hSafe.2 eHi rfl).1
      constructor
      · intro h
        cases h1 : evalIntExpr fnEnv td env st eLo with
        | error _ => simp [h1] at h
        | ok p1 =>
          rcases p1 with ⟨vLo, st1⟩
          obtain ⟨hPLo, hst1⟩ := (evalIntExpr_of_pure_ok_iff hpLo).mp h1
          subst st1
          simp only [h1] at h
          cases h2 : evalIntExpr fnEnv td env st eHi with
          | error _ => simp [h2] at h
          | ok p2 =>
            rcases p2 with ⟨vHi, st2⟩
            obtain ⟨hPHi, hst2⟩ := (evalIntExpr_of_pure_ok_iff hpHi).mp h2
            subst st2
            simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨⟨rfl, rfl⟩, hst'⟩
            subst st'
            exact ⟨by simp [hPLo, hPHi], rfl⟩
      · rintro ⟨hP, hst'⟩
        subst st'
        cases h1 : evalPureInt fnEnv env eLo with
        | error _ => simp [h1] at hP
        | ok vLo =>
          simp only [h1] at hP
          cases h2 : evalPureInt fnEnv env eHi with
          | error _ => simp [h2] at hP
          | ok vHi =>
            simp only [h2, Except.ok.injEq, Prod.mk.injEq] at hP
            rcases hP with ⟨rfl, rfl⟩
            have he1 := (evalIntExpr_of_pure_ok_iff (td := td) (st := st) hpLo).mpr ⟨h1, rfl⟩
            have he2 := (evalIntExpr_of_pure_ok_iff (td := td) (st := st) hpHi).mpr ⟨h2, rfl⟩
            simp [he1, he2]

theorem evalOptIntervalList_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} :
    ∀ {box : BoxExpr} {st st' : RuntimeState} {eBox : List (Option Int × Option Int)},
      BoxSafe (fun _ => True) box →
      (evalOptIntervalList fnEnv td env st box = .ok (eBox, st') ↔
        evalPureBox fnEnv env box = .ok eBox ∧ st' = st) := by
  suffices ∀ (box : BoxExpr) (acc : List (Option Int × Option Int))
      (st st' : RuntimeState) (eBox : List (Option Int × Option Int)),
      BoxSafe (fun _ => True) box →
      (box.foldlM (fun (a, s) iv => do
          let (pair, s') ← evalOptIntervalExpr fnEnv td env s iv
          .ok (a ++ [pair], s')) (acc, st) = .ok (eBox, st') ↔
        ∃ tail, evalPureBox fnEnv env box = .ok tail ∧ eBox = acc ++ tail ∧ st' = st) by
    intro box st st' eBox hSafe
    have h := this box [] st st' eBox hSafe
    unfold evalOptIntervalList
    simpa using h
  intro box
  induction box with
  | nil =>
    intro acc st st' eBox _
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq,
      evalPureBox, List.mapM_nil]
    constructor
    · rintro ⟨rfl, hst'⟩; subst st'; exact ⟨[], rfl, by simp, rfl⟩
    · rintro ⟨_, rfl, rfl, hst'⟩; subst st'; exact ⟨by simp, rfl⟩
  | cons iv rest ih =>
    intro acc st st' eBox hSafe
    simp only [List.foldlM_cons, bind, Except.bind, evalPureBox, List.mapM_cons, pure, Except.pure]
    have hIvS := hSafe iv List.mem_cons_self
    have hRestS : BoxSafe (fun _ => True) rest := fun x hx => hSafe x (List.mem_cons_of_mem _ hx)
    constructor
    · intro h
      cases h1 : evalOptIntervalExpr fnEnv td env st iv with
      | error _ => simp [h1] at h
      | ok p1 =>
        rcases p1 with ⟨oi, st1⟩
        obtain ⟨hP1, hst1⟩ := (evalOptIntervalExpr_of_pure_ok_iff hIvS).mp h1
        subst st1
        simp only [h1] at h
        obtain ⟨tail, hPTail, rfl, hst'⟩ := (ih (acc ++ [oi]) st st' eBox hRestS).mp h
        subst st'
        simp only [evalPureBox] at hPTail
        exact ⟨oi :: tail, by simp [hP1, hPTail], by simp, rfl⟩
    · rintro ⟨tail, hP, rfl, hst'⟩
      subst st'
      cases h1 : evalPureInterval fnEnv env iv with
      | error _ => simp [h1] at hP
      | ok oi =>
        simp only [h1] at hP
        cases h2 : rest.mapM (evalPureInterval fnEnv env) with
        | error _ => simp [h2] at hP
        | ok erest =>
          simp only [h2, Except.ok.injEq] at hP; subst hP
          have he1 := (evalOptIntervalExpr_of_pure_ok_iff (td := td) (st := st) hIvS).mpr ⟨h1, rfl⟩
          simp only [he1]
          exact (ih (acc ++ [oi]) st st (acc ++ oi :: erest) hRestS).mpr
            ⟨erest, h2, by simp, rfl⟩

theorem evalOptIntExprList_of_pure_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} :
    ∀ {xs : List (Option Expr)} {st st' : RuntimeState} {vals : List (Option Int)},
      isPureExprOptList xs = true →
      (evalOptIntExprList fnEnv td env st xs = .ok (vals, st') ↔
        evalOptIntExprList fnEnv (fun _ => false) env {} xs = .ok (vals, {}) ∧ st' = st)
  | [], st, st', vals, _ => by
    simp only [evalOptIntExprList, Except.ok.injEq, Prod.mk.injEq, and_true]
    constructor
    · rintro ⟨rfl, hst'⟩; subst st'; exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, hst'⟩; subst st'; exact ⟨rfl, rfl⟩
  | none :: rest, st, st', vals, hp => by
    simp only [isPureExprOptList] at hp
    simp only [evalOptIntExprList, bind, Except.bind]
    constructor
    · intro h
      cases hR : evalOptIntExprList fnEnv td env st rest with
      | error _ => simp [hR] at h
      | ok p =>
        rcases p with ⟨vs, st1⟩
        obtain ⟨hR0, hst1⟩ := (evalOptIntExprList_of_pure_ok_iff hp).mp hR
        subst st1
        simp only [hR, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, hst'⟩
        subst st'
        exact ⟨by simp [hR0], rfl⟩
    · rintro ⟨h0, hst'⟩
      subst st'
      cases hR0 : evalOptIntExprList fnEnv (fun _ => false) env {} rest with
      | error _ => simp [hR0] at h0
      | ok p =>
        rcases p with ⟨vs, st0⟩
        simp only [hR0, Except.ok.injEq, Prod.mk.injEq] at h0
        rcases h0 with ⟨rfl, hst0⟩
        subst st0
        have hR := (evalOptIntExprList_of_pure_ok_iff (td := td) (st := st) hp).mpr ⟨hR0, rfl⟩
        simp [hR]
  | some e :: rest, st, st', vals, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalOptIntExprList, bind, Except.bind]
    constructor
    · intro h
      cases h1 : evalExpr fnEnv td env st e with
      | error _ => simp [h1] at h
      | ok p1 =>
        rcases p1 with ⟨v, st1⟩
        obtain ⟨hP1, hst1⟩ := (evalExpr_of_pure_ok_iff hp.1).mp h1
        subst st1
        simp only [h1] at h
        cases v with
        | buf _ | ptr _ | task _ => simp at h
        | int n =>
          cases hR : evalOptIntExprList fnEnv td env st rest with
          | error _ => simp [hR] at h
          | ok p2 =>
            rcases p2 with ⟨vs, st2⟩
            obtain ⟨hR0, hst2⟩ := (evalOptIntExprList_of_pure_ok_iff hp.2).mp hR
            subst st2
            simp only [hR, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, hst'⟩
            subst st'
            have he1 := evalExpr_of_evalPureExpr (td := fun _ => false) (st := {}) hp.1 hP1
            exact ⟨by simp [he1, hR0], rfl⟩
    · rintro ⟨h0, hst'⟩
      subst st'
      cases h1 : evalExpr fnEnv (fun _ => false) env {} e with
      | error _ => simp [h1] at h0
      | ok p1 =>
        rcases p1 with ⟨v, st1⟩
        obtain ⟨hP1, hst1⟩ := (evalExpr_of_pure_ok_iff hp.1).mp h1
        subst st1
        simp only [h1] at h0
        cases v with
        | buf _ | ptr _ | task _ => simp at h0
        | int n =>
          cases hR0 : evalOptIntExprList fnEnv (fun _ => false) env {} rest with
          | error _ => simp [hR0] at h0
          | ok p2 =>
            rcases p2 with ⟨vs, st2⟩
            simp only [hR0, Except.ok.injEq, Prod.mk.injEq] at h0
            rcases h0 with ⟨rfl, hst2⟩
            subst st2
            have he1 := evalExpr_of_evalPureExpr (td := td) (st := st) hp.1 hP1
            have hR := (evalOptIntExprList_of_pure_ok_iff (td := td) (st := st) hp.2).mpr ⟨hR0, rfl⟩
            simp [he1, hR]

theorem evalOptIntExprList_getElem_iff {fnEnv : PureExprEnv} {env : Env} :
    ∀ {xs : List (Option Expr)} {vals : List (Option Int)},
      isPureExprOptList xs = true →
      (evalOptIntExprList fnEnv (fun _ => false) env {} xs = .ok (vals, {}) ↔
        vals.length = xs.length ∧
        ∀ (d : Nat) (oe : Option Expr) (ov : Option Int),
          xs[d]? = some oe → vals[d]? = some ov →
          match oe, ov with
          | none, none => True
          | some e, some v => evalPureInt fnEnv env e = .ok v
          | _, _ => False)
  | [], vals, _ => by
    simp only [evalOptIntExprList, Except.ok.injEq, Prod.mk.injEq, and_true]
    constructor
    · rintro rfl; exact ⟨rfl, fun _ _ _ h => by simp at h⟩
    · rintro ⟨hlen, _⟩; cases vals with | nil => rfl | cons _ _ => simp at hlen
  | none :: rest, vals, hp => by
    simp only [isPureExprOptList] at hp
    simp only [evalOptIntExprList, bind, Except.bind]
    constructor
    · intro h
      cases hR : evalOptIntExprList fnEnv (fun _ => false) env {} rest with
      | error _ => simp [hR] at h
      | ok p =>
        rcases p with ⟨vs, st1⟩
        simp only [hR, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hlR, hallR⟩ := (evalOptIntExprList_getElem_iff hp).mp hR
        refine ⟨by simp [hlR], fun d oe ov h1 h2 => ?_⟩
        cases d with
        | zero => simp at h1 h2; subst h1; subst h2; trivial
        | succ d' => simp only [List.getElem?_cons_succ] at h1 h2; exact hallR d' oe ov h1 h2
    · rintro ⟨hlen, hall⟩
      cases vals with
      | nil => simp at hlen
      | cons v0 vs =>
        have h0 := hall 0 none v0 rfl rfl
        cases v0 with
        | some _ => exact False.elim h0
        | none =>
          have hR := (evalOptIntExprList_getElem_iff (env := env) hp).mpr
            ⟨by simpa using hlen, fun d oe ov h1 h2 => hall (d + 1) oe ov (by simpa using h1) (by simpa using h2)⟩
          simp [hR]
  | some e :: rest, vals, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalOptIntExprList, bind, Except.bind]
    constructor
    · intro h
      cases h1 : evalExpr fnEnv (fun _ => false) env {} e with
      | error _ => simp [h1] at h
      | ok p1 =>
        rcases p1 with ⟨v, st1⟩
        obtain ⟨hP1, rfl⟩ := (evalExpr_of_pure_ok_iff hp.1).mp h1
        simp only [h1] at h
        cases v with
        | buf _ | ptr _ | task _ => simp at h
        | int n =>
          cases hR : evalOptIntExprList fnEnv (fun _ => false) env {} rest with
          | error _ => simp [hR] at h
          | ok p2 =>
            rcases p2 with ⟨vs, st2⟩
            simp only [hR, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl⟩
            obtain ⟨hlR, hallR⟩ := (evalOptIntExprList_getElem_iff hp.2).mp hR
            refine ⟨by simp [hlR], fun d oe ov h1' h2' => ?_⟩
            cases d with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at h1' h2'
              subst h1'; subst h2'
              unfold evalPureInt; simp [hP1, bind, Except.bind]
            | succ d' => simp only [List.getElem?_cons_succ] at h1' h2'; exact hallR d' oe ov h1' h2'
    · rintro ⟨hlen, hall⟩
      cases vals with
      | nil => simp at hlen
      | cons v0 vs =>
        have h0 := hall 0 (some e) v0 rfl rfl
        cases v0 with
        | none => exact False.elim h0
        | some n =>
          have he1 := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hp.1 h0
          have hR := (evalOptIntExprList_getElem_iff (env := env) hp.2).mpr
            ⟨by simpa using hlen, fun d oe ov h1 h2 => hall (d + 1) oe ov (by simpa using h1) (by simpa using h2)⟩
          simp [he1, hR]

theorem evalDimExprs_alloc_iff {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {box : BoxExpr} {rawDims : List DimVal}
    (hSafe : BoxSafe (fun _ => True) box)
    (hBnd : isBoundedBox box = true) :
    evalDimExprs fnEnv td env st
      (box.map fun iv => { bounds := iv, stride := none, foldFactor := none })
      1 DimVal.unfolded = .ok (rawDims, st') ↔
    st' = st ∧
    ∃ eBox, evalPureBox fnEnv env box = .ok eBox ∧
      rawDims.length = eBox.length ∧
      (∀ (d : Nat) (dv : DimVal) (oi : Option Int × Option Int),
        rawDims[d]? = some dv → eBox[d]? = some oi →
        oi = (some dv.min, some dv.max) ∧ dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded) := by
  suffices ∀ (xs : BoxExpr) (acc : List DimVal) (s s' : RuntimeState) (res : List DimVal),
      BoxSafe (fun _ => True) xs → isBoundedBox xs = true →
      ((xs.map fun iv => { bounds := iv, stride := none, foldFactor := none }).foldlM
        (fun (a, st0) d => do
          let (dv, st1) ← evalDimExpr fnEnv td env st0 d 1 DimVal.unfolded
          .ok (a ++ [dv], st1)) (acc, s) = .ok (res, s') ↔
        s' = s ∧
        ∃ tail eBox, evalPureBox fnEnv env xs = .ok eBox ∧
          res = acc ++ tail ∧
          tail.length = eBox.length ∧
          ∀ (d : Nat) (dv : DimVal) (oi : Option Int × Option Int),
            tail[d]? = some dv → eBox[d]? = some oi →
            oi = (some dv.min, some dv.max) ∧ dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded) by
    have h := this box [] st st' rawDims hSafe hBnd
    unfold evalDimExprs
    rw [h]
    constructor
    · rintro ⟨rfl, tail, eBox, hP, rfl, hlen, hall⟩; exact ⟨rfl, eBox, hP, hlen, hall⟩
    · rintro ⟨rfl, eBox, hP, hlen, hall⟩; exact ⟨rfl, rawDims, eBox, hP, rfl, hlen, hall⟩
  intro xs
  induction xs with
  | nil =>
    intro acc s s' res _ _
    simp only [List.map_nil, List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq,
      evalPureBox, List.mapM_nil]
    constructor
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, [], [], rfl, by simp, rfl, fun _ _ _ h => by simp at h⟩
    · rintro ⟨rfl, tail, _, rfl, rfl, hlen, _⟩
      cases tail with | nil => exact ⟨by simp, rfl⟩ | cons _ _ => simp at hlen
  | cons iv rest ih =>
    intro acc s s' res hS hB
    have hIvS := hS iv List.mem_cons_self
    have hRestS : BoxSafe (fun _ => True) rest := fun x hx => hS x (List.mem_cons_of_mem _ hx)
    simp only [isBoundedBox, List.all_cons, Bool.and_eq_true] at hB
    have hIvB := hB.1
    have hRestB : isBoundedBox rest = true := hB.2
    simp only [List.map_cons, List.foldlM_cons, bind, Except.bind, evalPureBox, List.mapM_cons, pure, Except.pure]
    have hStep : ∀ (dv : DimVal) (s1 : RuntimeState),
        evalDimExpr fnEnv td env s { bounds := iv, stride := none, foldFactor := none } 1 DimVal.unfolded = .ok (dv, s1) ↔
        s1 = s ∧ evalPureInterval fnEnv env iv = .ok (some dv.min, some dv.max) ∧
          dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded := by
      intro dv s1
      unfold evalDimExpr
      simp only [evalOptIntExpr, bind, Except.bind]
      constructor
      · intro h
        cases h1 : evalIntervalExpr fnEnv td env s iv with
        | error _ => simp [h1] at h
        | ok p1 =>
          rcases p1 with ⟨cIv, s0⟩
          obtain ⟨hPIv, hs0⟩ := (evalIntervalExpr_of_pure_ok_iff hIvS).mp h1
          subst s0
          simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, hs1⟩
          subst s1
          exact ⟨rfl, hPIv, rfl, rfl⟩
      · rintro ⟨hs1, hPIv, hStr, hFld⟩
        subst s1
        have h1 := (evalIntervalExpr_of_pure_ok_iff (td := td) (st := s) (cIv := ⟨dv.min, dv.max⟩) hIvS).mpr ⟨hPIv, rfl⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq]
        cases dv; simp_all
    constructor
    · intro h
      cases h1 : evalDimExpr fnEnv td env s { bounds := iv, stride := none, foldFactor := none } 1 DimVal.unfolded with
      | error _ => simp [h1] at h
      | ok p1 =>
        rcases p1 with ⟨dv, s1⟩
        obtain ⟨hs1, hPIv, hStr, hFld⟩ := (hStep dv s1).mp h1
        subst s1
        simp only [h1] at h
        obtain ⟨hs', tail, eRest, hPRest, rfl, hlenR, hallR⟩ := (ih (acc ++ [dv]) s s' res hRestS hRestB).mp h
        subst s'
        simp only [evalPureBox] at hPRest
        refine ⟨rfl, dv :: tail, (some dv.min, some dv.max) :: eRest, by simp [hPIv, hPRest],
          by simp, by simp [hlenR], fun d dv' oi' h1' h2' => ?_⟩
        cases d with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at h1' h2'
          subst h1'; subst h2'; exact ⟨rfl, hStr, hFld⟩
        | succ d' =>
          simp only [List.getElem?_cons_succ] at h1' h2'
          exact hallR d' dv' oi' h1' h2'
    · rintro ⟨hs', tail, eBox, hP, rfl, hlen, hall⟩
      subst s'
      cases h1 : evalPureInterval fnEnv env iv with
      | error _ => simp [h1] at hP
      | ok oi =>
        simp only [h1] at hP
        cases h2 : rest.mapM (evalPureInterval fnEnv env) with
        | error _ => simp [h2] at hP
        | ok eRest =>
          simp only [h2, Except.ok.injEq] at hP; subst hP
          cases tail with
          | nil => simp at hlen
          | cons dv tRest =>
            obtain ⟨hOiEq, hStr, hFld⟩ := hall 0 dv oi rfl rfl
            subst hOiEq
            have hd1 := (hStep dv s).mpr ⟨rfl, h1, hStr, hFld⟩
            simp only [hd1]
            exact (ih (acc ++ [dv]) s s (acc ++ dv :: tRest) hRestS hRestB).mpr
              ⟨rfl, tRest, eRest, h2, by simp, by simpa using hlen,
               fun d dv' oi' h1' h2' => hall (d + 1) dv' oi' (by simpa using h1') (by simpa using h2')⟩

theorem evalDimExprs_alloc_props {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {box : BoxExpr} {rawDims : List DimVal}
    (hSafe : BoxSafe (fun _ => True) box)
    (hBnd : isBoundedBox box = true)
    (hEv : evalDimExprs fnEnv td env st
      (box.map fun iv => { bounds := iv, stride := none, foldFactor := none })
      1 DimVal.unfolded = .ok (rawDims, st')) :
    st' = st ∧
    dropTrailingBroadcasts rawDims = rawDims ∧
    rawDims.all (fun d => d.allocExtent ≥ 0) = true ∧
    (∀ d ∈ rawDims, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded) ∧
    ∃ eBox, evalPureBox fnEnv env box = .ok eBox ∧
      rawDims.length = box.length ∧
      ∀ c : Coord,
        (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔
        MathBuf.CoordInOptBox eBox c := by
  obtain ⟨hst', eBox, hP, hlen, hall⟩ := (evalDimExprs_alloc_iff hSafe hBnd).mp hEv
  subst hst'
  have hLenBox : eBox.length = box.length := (evalPureBox_getElem?_ok hP).1
  have hAllD : ∀ d ∈ rawDims, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded := by
    intro d hd
    obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hd
    have hiE : i < eBox.length := by omega
    have hP' := hall i d eBox[i] (by rw [List.getElem?_eq_getElem hi, hgi]) (List.getElem?_eq_getElem hiE)
    exact hP'.2
  refine ⟨rfl, dropTrailingBroadcasts_of_nonBroadcast (fun d hd => by rw [(hAllD d hd).1]; omega),
    ?_, hAllD, eBox, hP, by omega, fun c => ?_⟩
  · rw [List.all_eq_true]
    intro d hd
    have hFld := (hAllD d hd).2
    simp only [DimVal.allocExtent, hFld, DimVal.unfolded, decide_eq_true_eq]
    split
    · omega
    · unfold DimVal.extent; split <;> omega
  · constructor
    · intro hCont i lo? hi? hiE
      have hiR : i < rawDims.length := by have := (List.getElem?_eq_some_iff.mp hiE).1; omega
      obtain ⟨hOiEq, hStr, _⟩ := hall i rawDims[i] (lo?, hi?) (List.getElem?_eq_getElem hiR) hiE
      rcases Prod.mk.inj hOiEq with ⟨rfl, rfl⟩
      have hD := hCont i rawDims[i] (List.getElem?_eq_getElem hiR)
      rcases hD with hZ | ⟨h1, h2⟩
      · omega
      · exact ⟨fun _ h => by simp at h; subst h; exact h1, fun _ h => by simp at h; subst h; exact h2⟩
    · intro hIn i d hiR
      have hiE : i < eBox.length := by have := (List.getElem?_eq_some_iff.mp hiR).1; omega
      obtain ⟨hOiEq, _, _⟩ := hall i d eBox[i] hiR (List.getElem?_eq_getElem hiE)
      have hE' : eBox[i]? = some (some d.min, some d.max) := by rw [List.getElem?_eq_getElem hiE, hOiEq]
      obtain ⟨h1, h2⟩ := hIn i (some d.min) (some d.max) hE'
      exact Or.inr ⟨h1 d.min rfl, h2 d.max rfl⟩

theorem evalLetExprBindings_pure_iff {fnEnv : PureExprEnv} {td : TaskId → Bool} :
    ∀ {lets : List (Var × Expr)} {env env' : Env} {st st' : RuntimeState},
      (∀ p ∈ lets, isPureExpr p.2 = true) →
      (evalLetExprBindings fnEnv td env st lets = .ok (env', st') ↔
        lets.foldlM (fun e (v, expr) => do
          let rv ← evalPureExpr fnEnv e expr
          .ok (e.set v rv)) env = .ok env' ∧ st' = st)
  | [], env, env', st, st', _ => by
    simp only [evalLetExprBindings, List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq]
    constructor
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
    · rintro ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
  | (v, e) :: rest, env, env', st, st', hp => by
    have hpE := hp (v, e) List.mem_cons_self
    have hpR : ∀ p ∈ rest, isPureExpr p.2 = true := fun p h => hp p (List.mem_cons_of_mem _ h)
    simp only [evalLetExprBindings, List.foldlM_cons, bind, Except.bind]
    constructor
    · intro h
      cases h1 : evalExpr fnEnv td env st e with
      | error _ => simp [h1] at h
      | ok p1 =>
        rcases p1 with ⟨rv, st1⟩
        obtain ⟨hP1, hst1⟩ := (evalExpr_of_pure_ok_iff hpE).mp h1
        subst st1
        simp only [h1] at h
        obtain ⟨hR, hst'⟩ := (evalLetExprBindings_pure_iff hpR).mp h
        subst st'
        exact ⟨by simp only [hP1]; exact hR, rfl⟩
    · rintro ⟨hF, hst'⟩
      subst st'
      cases h1 : evalPureExpr fnEnv env e with
      | error _ => simp [h1] at hF
      | ok rv =>
        simp only [h1] at hF
        have he1 := evalExpr_of_evalPureExpr (td := td) (st := st) hpE h1
        simp only [he1]
        exact (evalLetExprBindings_pure_iff hpR).mpr ⟨hF, rfl⟩

theorem evalExpr_constBuf_readBuf_eq (h : Heap) (cb : ConstBuffer) {c : Coord}
    (hCont : (BufferVal.ofConst cb).ContainsCoord c) :
    h.readBuf (BufferVal.ofConst cb) c = cb.read c := by
  have hContB : (BufferVal.ofConst cb).containsCoord c = true :=
    (containsCoord_iff (BufferVal.ofConst cb) c).mpr hCont
  simp only [Heap.readBuf, hContB, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  simp only [BufferVal.ofConst, BufferVal.toAllocCoord]
  have hFold : foldCoord cb.dims ((CoordMap.identity cb.dims.length).eval c) = foldCoord cb.dims c := by
    unfold foldCoord
    apply List.map_congr_left
    intro p hp
    rcases p with ⟨d, i⟩
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
    have hk' : k < cb.dims.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
    have hi : i < cb.dims.length := by omega
    have hGet : ((CoordMap.identity cb.dims.length).eval c).getD i 0 = c.getD i 0 := by
      simp [CoordMap.identity, CoordMap.eval, List.getD_eq_getElem?_getD, List.getElem?_range hi]
    dsimp only
    rw [hGet]
  unfold ConstBuffer.read
  rw [hFold]

theorem lookupBuffers_ok_iff {env : Env} :
    ∀ {syms : List Var} {bufs : List BufferVal},
      lookupBuffers env syms = .ok bufs ↔
        bufs.length = syms.length ∧
        ∀ (i : Nat) (v : Var) (b : BufferVal),
          syms[i]? = some v → bufs[i]? = some b → env.lookupBuf v = some b
  | [], bufs => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq]
    constructor
    · rintro rfl; exact ⟨rfl, fun _ _ _ h => by simp at h⟩
    · rintro ⟨hlen, _⟩; cases bufs with | nil => rfl | cons _ _ => simp at hlen
  | v :: rest, bufs => by
    simp only [lookupBuffers, List.mapM_cons, bind, Except.bind, pure, Except.pure]
    constructor
    · intro h
      cases h1 : env.lookupBuf v with
      | none => simp [h1] at h
      | some b0 =>
        simp only [h1] at h
        cases h2 : lookupBuffers env rest with
        | error _ => unfold lookupBuffers at h2; simp [h2] at h
        | ok brest =>
          have h2' := h2
          unfold lookupBuffers at h2'
          simp only [h2', Except.ok.injEq] at h; subst h
          obtain ⟨hlenR, hallR⟩ := lookupBuffers_ok_iff.mp h2
          refine ⟨by simp [hlenR], fun i w b hw hb => ?_⟩
          cases i with
          | zero => simp at hw hb; subst hw; subst hb; exact h1
          | succ i' => simp only [List.getElem?_cons_succ] at hw hb; exact hallR i' w b hw hb
    · rintro ⟨hlen, hall⟩
      cases bufs with
      | nil => simp at hlen
      | cons b0 brest =>
        have h0 := hall 0 v b0 rfl rfl
        have hR : lookupBuffers env rest = .ok brest :=
          lookupBuffers_ok_iff.mpr ⟨by simpa using hlen, fun i w b hw hb => hall (i + 1) w b (by simpa using hw) (by simpa using hb)⟩
        unfold lookupBuffers at hR
        simp [h0, hR]

theorem evalExpr_binOp_int_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {op : BinOp} {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (h : evalExpr fnEnv td env st (.binOp op a b) = .ok (v, st')) :
    st' = st ∧ ∃ va vb,
      evalExpr fnEnv td env st a = .ok (va, st) ∧
      evalExpr fnEnv td env st b = .ok (vb, st) ∧
      evalBinOp op va vb = .ok v := by
  simp only [evalExpr, bind, Except.bind] at h
  cases ha : evalExpr fnEnv td env st a with
  | error _ => simp [ha] at h
  | ok pa =>
    rcases pa with ⟨va, st1⟩
    obtain ⟨_, hst1⟩ := (evalExpr_of_pure_ok_iff hpa).mp ha
    subst st1
    simp only [ha] at h
    cases hb : evalExpr fnEnv td env st b with
    | error _ => simp [hb] at h
    | ok pb =>
      rcases pb with ⟨vb, st2⟩
      obtain ⟨_, hst2⟩ := (evalExpr_of_pure_ok_iff hpb).mp hb
      subst st2
      simp only [hb] at h
      cases hbin : evalBinOp op va vb with
      | error _ => simp [hbin] at h
      | ok res =>
        simp only [hbin, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, hst'⟩
        subst st'
        exact ⟨rfl, va, vb, rfl, rfl, hbin⟩

theorem evalExpr_or_truthy_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (h : evalExpr fnEnv td env st (.or a b) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∃ va vb,
      evalExpr fnEnv td env st a = .ok (va, st) ∧
      evalExpr fnEnv td env st b = .ok (vb, st) ∧
      (va.isTruthy = true ∨ vb.isTruthy = true) := by
  obtain ⟨hst', va, vb, ha, hb, hbin⟩ := evalExpr_binOp_int_inv hpa hpb h
  subst st'
  refine ⟨rfl, va, vb, ha, hb, ?_⟩
  have hbin' : v = .int (ofBool (va.isTruthy || vb.isTruthy)) := by
    cases va <;> cases vb <;> simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin <;>
      exact hbin.symm
  rw [hbin'] at ht
  cases h1 : va.isTruthy <;> cases h2 : vb.isTruthy <;>
    simp_all [RuntimeVal.isTruthy, ofBool]

theorem evalExpr_and_truthy_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {a b : Expr} {v : RuntimeVal}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (h : evalExpr fnEnv td env st (.and a b) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∃ va vb,
      evalExpr fnEnv td env st a = .ok (va, st) ∧
      evalExpr fnEnv td env st b = .ok (vb, st) ∧
      va.isTruthy = true ∧ vb.isTruthy = true := by
  obtain ⟨hst', va, vb, ha, hb, hbin⟩ := evalExpr_binOp_int_inv hpa hpb h
  subst st'
  refine ⟨rfl, va, vb, ha, hb, ?_⟩
  have hbin' : v = .int (ofBool (va.isTruthy && vb.isTruthy)) := by
    cases va <;> cases vb <;> simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin <;>
      exact hbin.symm
  rw [hbin'] at ht
  cases h1 : va.isTruthy <;> cases h2 : vb.isTruthy <;>
    simp_all [RuntimeVal.isTruthy, ofBool]

theorem isPureExpr_intervalEmptyGuardExpr {iv : IntervalExpr}
    (hSafe : IntervalSafe (fun _ => True) iv) :
    isPureExpr (intervalEmptyGuardExpr iv) = true := by
  unfold intervalEmptyGuardExpr
  cases hm : iv.min with
  | none => rfl
  | some eLo =>
    cases hM : iv.max with
    | none => rfl
    | some eHi => simp [Expr.lt, isPureExpr, (hSafe.1 eLo hm).1, (hSafe.2 eHi hM).1]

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
    (hSafe : BoxSafe (fun _ => True) box) :
    isPureExpr (boxCoveredByExtBufExpr v box) = true := by
  unfold boxCoveredByExtBufExpr
  apply isPureExpr_exprAll
  intro e he
  obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp he
  have hiv : iv ∈ box := by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
    have hk' : k < box.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
    rw [← hgk.1]; exact List.getElem_mem hk'
  have hIvS := hSafe iv hiv
  simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
  refine ⟨?_, ?_⟩
  · cases hm : iv.min with
    | none => rfl
    | some eLo => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 eLo hm).1]
  · cases hM : iv.max with
    | none => rfl
    | some eHi => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 eHi hM).1]

theorem isPureExpr_boxCoveredByConstBufExpr (cb : ConstBuffer) {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) :
    isPureExpr (boxCoveredByConstBufExpr cb box) = true := by
  unfold boxCoveredByConstBufExpr
  apply isPureExpr_exprAll
  intro e he
  obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp he
  have hiv : iv ∈ box := by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
    have hk' : k < box.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
    rw [← hgk.1]; exact List.getElem_mem hk'
  have hIvS := hSafe iv hiv
  dsimp only
  split
  · rfl
  · simp only [Expr.and, isPureExpr, Bool.and_eq_true]
    constructor
    · cases hm : iv.min with
      | none => rfl
      | some eLo => simp [Expr.le, isPureExpr, (hIvS.1 eLo hm).1]
    · cases hM : iv.max with
      | none => rfl
      | some eHi => simp [Expr.le, isPureExpr, (hIvS.2 eHi hM).1]

theorem evalExpr_boxIsEmptyExpr_truthy_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} :
    ∀ {box : BoxExpr} {v : RuntimeVal},
      BoxSafe (fun _ => True) box →
      evalExpr fnEnv td env st (boxIsEmptyExpr box) = .ok (v, st') →
      v.isTruthy = true →
      st' = st ∧ ∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int),
        box[d]? = some iv ∧ evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧ hi < lo
  | [], v, _, h, ht => by
    simp only [boxIsEmptyExpr, List.foldr_nil, evalExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [RuntimeVal.isTruthy] at ht
  | iv :: rest, v, hSafe, h, ht => by
    have hIvS := hSafe iv List.mem_cons_self
    have hRestS : BoxSafe (fun _ => True) rest := fun x hx => hSafe x (List.mem_cons_of_mem _ hx)
    simp only [boxIsEmptyExpr, List.foldr_cons] at h
    obtain ⟨hst', v1, v2, h1, h2, hdisj⟩ :=
      evalExpr_or_truthy_inv (isPureExpr_intervalEmptyGuardExpr hIvS) (isPureExpr_boxIsEmptyExpr hRestS) h ht
    subst hst'
    rcases hdisj with ht1 | ht2
    · refine ⟨rfl, 0, iv, ?_⟩
      unfold intervalEmptyGuardExpr at h1
      cases hm : iv.min with
      | none =>
        rw [hm] at h1; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at h1
        rw [← h1.1] at ht1; simp [RuntimeVal.isTruthy] at ht1
      | some eLo =>
        cases hM : iv.max with
        | none =>
          rw [hm, hM] at h1; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at h1
          rw [← h1.1] at ht1; simp [RuntimeVal.isTruthy] at ht1
        | some eHi =>
          rw [hm, hM] at h1
          obtain ⟨_, va, vb, ha, hb, hbin⟩ := evalExpr_binOp_int_inv (hIvS.2 eHi hM).1 (hIvS.1 eLo hm).1 h1
          cases va with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin | int vHi =>
          cases vb with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin | int vLo =>
          simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin
          rw [← hbin] at ht1
          have hLt : vHi < vLo := by simp [RuntimeVal.isTruthy, ofBool] at ht1; exact ht1
          have hPLo : evalPureInt fnEnv env eLo = .ok vLo :=
            evalPureInt_of_evalExpr_int (hIvS.1 eLo hm).1 hb
          have hPHi : evalPureInt fnEnv env eHi = .ok vHi :=
            evalPureInt_of_evalExpr_int (hIvS.2 eHi hM).1 ha
          exact ⟨vLo, vHi, rfl, by simp [evalPureInterval, hm, hM, hPLo, hPHi, bind, Except.bind, Except.map], hLt⟩
    · obtain ⟨_, d, iv', lo, hi, hget, hEv, hlt⟩ := evalExpr_boxIsEmptyExpr_truthy_inv hRestS h2 ht2
      exact ⟨rfl, d + 1, iv', lo, hi, by simpa using hget, hEv, hlt⟩

theorem evalExpr_boxCoveredByConstBufExpr_truthy_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} (cb : ConstBuffer) {box : BoxExpr} {v : RuntimeVal}
    (hSafe : BoxSafe (fun _ => True) box)
    (h : evalExpr fnEnv td env st (boxCoveredByConstBufExpr cb box) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∀ (d : Nat) (iv : IntervalExpr), box[d]? = some iv →
      (cb.dim d).stride = 0 ∨
      ∃ lo hi : Int,
        evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧
        (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max := by
  suffices ∀ (offset : Nat) (xs : BoxExpr) (v : RuntimeVal),
      BoxSafe (fun _ => True) xs →
      evalExpr fnEnv td env st (exprAll ((xs.zipIdx offset).map fun (iv, d) =>
        let dv := cb.dim d
        if dv.stride == 0 then .const 1
        else
          let loOk := match iv.min with | some lo => Expr.le (.const dv.min) lo | none => .const 0
          let hiOk := match iv.max with | some hi => Expr.le hi (.const dv.max) | none => .const 0
          .and loOk hiOk)) = .ok (v, st') →
      v.isTruthy = true →
      st' = st ∧ ∀ (k : Nat) (iv : IntervalExpr), xs[k]? = some iv →
        (cb.dim (offset + k)).stride = 0 ∨
        ∃ lo hi : Int,
          evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧
          (cb.dim (offset + k)).min ≤ lo ∧ hi ≤ (cb.dim (offset + k)).max by
    simpa [boxCoveredByConstBufExpr] using this 0 box v hSafe h ht
  intro offset xs
  induction xs generalizing offset with
  | nil =>
    intro v _ h0 _
    simp only [List.zipIdx_nil, List.map_nil, exprAll, List.foldr_nil, evalExpr, Except.ok.injEq, Prod.mk.injEq] at h0
    exact ⟨h0.2.symm, fun _ _ hk => by simp at hk⟩
  | cons iv rest ih =>
    intro v hS h0 ht0
    have hIvS := hS iv List.mem_cons_self
    have hRestS : BoxSafe (fun _ => True) rest := fun x hx => hS x (List.mem_cons_of_mem _ hx)
    simp only [List.zipIdx_cons, List.map_cons, exprAll, List.foldr_cons] at h0
    have hPRest : isPureExpr (exprAll ((rest.zipIdx (offset + 1)).map fun (iv, d) =>
        let dv := cb.dim d
        if dv.stride == 0 then .const 1
        else
          let loOk := match iv.min with | some lo => Expr.le (.const dv.min) lo | none => .const 0
          let hiOk := match iv.max with | some hi => Expr.le hi (.const dv.max) | none => .const 0
          .and loOk hiOk)) = true := by
      apply isPureExpr_exprAll
      intro e he
      obtain ⟨⟨iv', d'⟩, hmem, rfl⟩ := List.mem_map.mp he
      have hiv' : iv' ∈ rest := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
        have hk' : k < rest.length := by simpa using hk
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        rw [← hgk.1]; exact List.getElem_mem hk'
      have hIvS' := hRestS iv' hiv'
      dsimp only; split
      · rfl
      · simp only [Expr.and, isPureExpr, Bool.and_eq_true]
        exact ⟨by cases hm : iv'.min with | none => rfl | some eLo => simp [Expr.le, isPureExpr, (hIvS'.1 eLo hm).1],
               by cases hM : iv'.max with | none => rfl | some eHi => simp [Expr.le, isPureExpr, (hIvS'.2 eHi hM).1]⟩
    have hPHead : isPureExpr (let dv := cb.dim offset
        if dv.stride == 0 then .const 1
        else
          let loOk := match iv.min with | some lo => Expr.le (.const dv.min) lo | none => .const 0
          let hiOk := match iv.max with | some hi => Expr.le hi (.const dv.max) | none => .const 0
          .and loOk hiOk) = true := by
      dsimp only; split
      · rfl
      · simp only [Expr.and, isPureExpr, Bool.and_eq_true]
        exact ⟨by cases hm : iv.min with | none => rfl | some eLo => simp [Expr.le, isPureExpr, (hIvS.1 eLo hm).1],
               by cases hM : iv.max with | none => rfl | some eHi => simp [Expr.le, isPureExpr, (hIvS.2 eHi hM).1]⟩
    obtain ⟨hst', vHead, vRest, hHead, hRest, htHead, htRest⟩ :=
      evalExpr_and_truthy_inv hPHead hPRest h0 ht0
    subst hst'
    obtain ⟨_, hRestAll⟩ := ih (offset + 1) vRest hRestS hRest htRest
    refine ⟨rfl, fun k iv' hk => ?_⟩
    cases k with
    | succ k' =>
      simp only [List.getElem?_cons_succ] at hk
      have hEq : offset + (k' + 1) = (offset + 1) + k' := by omega
      rw [hEq]; exact hRestAll k' iv' hk
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
      simp only [Nat.add_zero]
      by_cases hStr0 : (cb.dim offset).stride = 0
      · exact Or.inl hStr0
      · right
        have hStrF : ((cb.dim offset).stride == 0) = false := beq_false_of_ne hStr0
        simp only [hStrF, Bool.false_eq_true, ↓reduceIte] at hHead
        have hpLoE : isPureExpr (match iv.min with | some lo => Expr.le (.const (cb.dim offset).min) lo | none => .const 0) = true := by
          cases hm : iv.min with | none => rfl | some eLo => simp [Expr.le, isPureExpr, (hIvS.1 eLo hm).1]
        have hpHiE : isPureExpr (match iv.max with | some hi => Expr.le hi (.const (cb.dim offset).max) | none => .const 0) = true := by
          cases hM : iv.max with | none => rfl | some eHi => simp [Expr.le, isPureExpr, (hIvS.2 eHi hM).1]
        obtain ⟨_, vLoB, vHiB, hLoB, hHiB, htLoB, htHiB⟩ :=
          evalExpr_and_truthy_inv hpLoE hpHiE hHead htHead
        cases hm : iv.min with
        | none =>
          rw [hm] at hLoB; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hLoB
          rw [← hLoB.1] at htLoB; simp [RuntimeVal.isTruthy] at htLoB
        | some eLo =>
          cases hM : iv.max with
          | none =>
            rw [hM] at hHiB; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hHiB
            rw [← hHiB.1] at htHiB; simp [RuntimeVal.isTruthy] at htHiB
          | some eHi =>
            rw [hm] at hLoB; rw [hM] at hHiB
            obtain ⟨_, va1, vb1, ha1, hb1, hbin1⟩ := evalExpr_binOp_int_inv rfl (hIvS.1 eLo hm).1 hLoB
            obtain ⟨_, va2, vb2, ha2, hb2, hbin2⟩ := evalExpr_binOp_int_inv (hIvS.2 eHi hM).1 rfl hHiB
            simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at ha1 hb2
            rw [← ha1.1] at hbin1; rw [← hb2.1] at hbin2
            cases vb1 with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin1 | int vLo =>
            cases va2 with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin2 | int vHi =>
            simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin1 hbin2
            rw [← hbin1] at htLoB; rw [← hbin2] at htHiB
            have hLeLo : (cb.dim offset).min ≤ vLo := by simp [RuntimeVal.isTruthy, ofBool] at htLoB; exact htLoB
            have hLeHi : vHi ≤ (cb.dim offset).max := by simp [RuntimeVal.isTruthy, ofBool] at htHiB; exact htHiB
            have hPLo : evalPureInt fnEnv env eLo = .ok vLo :=
              evalPureInt_of_evalExpr_int (hIvS.1 eLo hm).1 hb1
            have hPHi : evalPureInt fnEnv env eHi = .ok vHi :=
              evalPureInt_of_evalExpr_int (hIvS.2 eHi hM).1 ha2
            exact ⟨vLo, vHi, by simp [evalPureInterval, hm, hM, hPLo, hPHi, bind, Except.bind, Except.map], hLeLo, hLeHi⟩

theorem evalExpr_boxCoveredByExtBufExpr_truthy_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {vBuf : Var} {bv : BufferVal}
    (hlk : env.lookupBuf vBuf = some bv)
    {box : BoxExpr} {v : RuntimeVal}
    (hSafe : BoxSafe (fun _ => True) box)
    (hBnd : isBoundedBox box = true)
    (h : evalExpr fnEnv td env st (boxCoveredByExtBufExpr vBuf box) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∀ (d : Nat) (iv : IntervalExpr), box[d]? = some iv →
      (bv.dim d).stride = 0 ∨
      ∃ lo hi : Int,
        evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧
        (bv.dim d).min ≤ lo ∧ hi ≤ (bv.dim d).max := by
  suffices ∀ (offset : Nat) (xs : BoxExpr) (v : RuntimeVal),
      BoxSafe (fun _ => True) xs → isBoundedBox xs = true →
      evalExpr fnEnv td env st (exprAll ((xs.zipIdx offset).map fun (iv, d) =>
        let bcast := Expr.eq (.bufStride vBuf d) (.const 0)
        let loOk := match iv.min with | some lo => Expr.le (.bufMin vBuf d) lo | none => .const 1
        let hiOk := match iv.max with | some hi => Expr.le hi (.bufMax vBuf d) | none => .const 1
        .or bcast (.and loOk hiOk))) = .ok (v, st') →
      v.isTruthy = true →
      st' = st ∧ ∀ (k : Nat) (iv : IntervalExpr), xs[k]? = some iv →
        (bv.dim (offset + k)).stride = 0 ∨
        ∃ lo hi : Int,
          evalPureInterval fnEnv env iv = .ok (some lo, some hi) ∧
          (bv.dim (offset + k)).min ≤ lo ∧ hi ≤ (bv.dim (offset + k)).max by
    simpa [boxCoveredByExtBufExpr] using this 0 box v hSafe hBnd h ht
  intro offset xs
  induction xs generalizing offset with
  | nil =>
    intro v _ _ h0 _
    simp only [List.zipIdx_nil, List.map_nil, exprAll, List.foldr_nil, evalExpr, Except.ok.injEq, Prod.mk.injEq] at h0
    exact ⟨h0.2.symm, fun _ _ hk => by simp at hk⟩
  | cons iv rest ih =>
    intro v hS hB h0 ht0
    have hIvS := hS iv List.mem_cons_self
    have hRestS : BoxSafe (fun _ => True) rest := fun x hx => hS x (List.mem_cons_of_mem _ hx)
    simp only [isBoundedBox, List.all_cons, Bool.and_eq_true] at hB
    have hIvB := hB.1
    have hRestB : isBoundedBox rest = true := hB.2
    simp only [List.zipIdx_cons, List.map_cons, exprAll, List.foldr_cons] at h0
    have hPRest : isPureExpr (exprAll ((rest.zipIdx (offset + 1)).map fun (iv, d) =>
        let bcast := Expr.eq (.bufStride vBuf d) (.const 0)
        let loOk := match iv.min with | some lo => Expr.le (.bufMin vBuf d) lo | none => .const 1
        let hiOk := match iv.max with | some hi => Expr.le hi (.bufMax vBuf d) | none => .const 1
        .or bcast (.and loOk hiOk))) = true := by
      apply isPureExpr_exprAll
      intro e he
      obtain ⟨⟨iv', d'⟩, hmem, rfl⟩ := List.mem_map.mp he
      have hiv' : iv' ∈ rest := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
        have hk' : k < rest.length := by simpa using hk
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        rw [← hgk.1]; exact List.getElem_mem hk'
      have hIvS' := hRestS iv' hiv'
      simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
      exact ⟨by cases hm : iv'.min with | none => rfl | some eLo => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS'.1 eLo hm).1],
             by cases hM : iv'.max with | none => rfl | some eHi => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS'.2 eHi hM).1]⟩
    have hpLoE : isPureExpr (match iv.min with | some lo => Expr.le (.bufMin vBuf offset) lo | none => .const 1) = true := by
      cases hm : iv.min with | none => rfl | some eLo => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 eLo hm).1]
    have hpHiE : isPureExpr (match iv.max with | some hi => Expr.le hi (.bufMax vBuf offset) | none => .const 1) = true := by
      cases hM : iv.max with | none => rfl | some eHi => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 eHi hM).1]
    have hPHead : isPureExpr (Expr.or (Expr.eq (.bufStride vBuf offset) (.const 0))
        (Expr.and (match iv.min with | some lo => Expr.le (.bufMin vBuf offset) lo | none => .const 1)
                  (match iv.max with | some hi => Expr.le hi (.bufMax vBuf offset) | none => .const 1))) = true := by
      simp [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, hpLoE, hpHiE]
    obtain ⟨hst', vHead, vRest, hHead, hRest, htHead, htRest⟩ :=
      evalExpr_and_truthy_inv hPHead hPRest h0 ht0
    subst hst'
    obtain ⟨_, hRestAll⟩ := ih (offset + 1) vRest hRestS hRestB hRest htRest
    refine ⟨rfl, fun k iv' hk => ?_⟩
    cases k with
    | succ k' =>
      simp only [List.getElem?_cons_succ] at hk
      have hEq : offset + (k' + 1) = (offset + 1) + k' := by omega
      rw [hEq]; exact hRestAll k' iv' hk
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
      simp only [Nat.add_zero]
      obtain ⟨_, vBc, vLH, hBc, hLH, hDisj⟩ :=
        evalExpr_or_truthy_inv (by simp [Expr.eq, Expr.bufStride, isPureExpr])
          (by simp [Expr.and, isPureExpr, hpLoE, hpHiE]) hHead htHead
      rcases hDisj with htBc | htLH
      · simp only [Expr.eq, Expr.bufStride, evalExpr, hlk, evalBufField, bind, Except.bind,
          evalBinOp, evalIntBinOp, Except.ok.injEq, Prod.mk.injEq] at hBc
        rw [← hBc.1] at htBc
        left; simp [RuntimeVal.isTruthy, ofBool] at htBc; exact htBc
      · right
        obtain ⟨_, vLoB, vHiB, hLoB, hHiB, htLoB, htHiB⟩ :=
          evalExpr_and_truthy_inv hpLoE hpHiE hLH htLH
        simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hIvB
        rcases hIvB with ⟨⟨eLo, hm⟩, ⟨eHi, hM⟩⟩
        rw [hm] at hLoB; rw [hM] at hHiB
        obtain ⟨_, va1, vb1, ha1, hb1, hbin1⟩ := evalExpr_binOp_int_inv rfl (hIvS.1 eLo hm).1 hLoB
        obtain ⟨_, va2, vb2, ha2, hb2, hbin2⟩ := evalExpr_binOp_int_inv (hIvS.2 eHi hM).1 rfl hHiB
        simp only [Expr.bufMin, evalExpr, hlk, evalBufField, Except.ok.injEq, Prod.mk.injEq] at ha1
        simp only [Expr.bufMax, evalExpr, hlk, evalBufField, Except.ok.injEq, Prod.mk.injEq] at hb2
        rw [← ha1.1] at hbin1; rw [← hb2.1] at hbin2
        cases vb1 with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin1 | int vLo =>
        cases va2 with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin2 | int vHi =>
        simp only [evalBinOp, evalIntBinOp, Except.ok.injEq] at hbin1 hbin2
        rw [← hbin1] at htLoB; rw [← hbin2] at htHiB
        have hLeLo : (bv.dim offset).min ≤ vLo := by simp [RuntimeVal.isTruthy, ofBool] at htLoB; exact htLoB
        have hLeHi : vHi ≤ (bv.dim offset).max := by simp [RuntimeVal.isTruthy, ofBool] at htHiB; exact htHiB
        have hPLo : evalPureInt fnEnv env eLo = .ok vLo :=
          evalPureInt_of_evalExpr_int (hIvS.1 eLo hm).1 hb1
        have hPHi : evalPureInt fnEnv env eHi = .ok vHi :=
          evalPureInt_of_evalExpr_int (hIvS.2 eHi hM).1 ha2
        exact ⟨vLo, vHi, by simp [evalPureInterval, hm, hM, hPLo, hPHi, bind, Except.bind, Except.map], hLeLo, hLeHi⟩

theorem evalExpr_pointCoveredByIntervalsExpr_pure {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {xE : Expr} {x : Int}
    (hpx : isPureExpr xE = true)
    (hx : evalExpr fnEnv td env st xE = .ok (.int x, st)) :
    ∀ {ivs : List (Expr × Expr)} {v : RuntimeVal},
      (∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true) →
      evalExpr fnEnv td env st (pointCoveredByIntervalsExpr xE ivs) = .ok (v, st') →
      st' = st ∧ ∃ evalIvs : List (Int × Int),
        ivs.length = evalIvs.length ∧
        ∀ (i : Nat) (p : Expr × Expr) (q : Int × Int),
          ivs[i]? = some p → evalIvs[i]? = some q →
          evalExpr fnEnv td env st p.1 = .ok (.int q.1, st) ∧
          evalExpr fnEnv td env st p.2 = .ok (.int q.2, st)
  | [], v, _, h => by
    simp only [pointCoveredByIntervalsExpr, List.map_nil, exprAny, List.foldr_nil,
      evalExpr, Except.ok.injEq, Prod.mk.injEq] at h
    exact ⟨h.2.symm, [], rfl, fun _ _ _ hk => by simp at hk⟩
  | (a, b) :: rest, v, hp, h => by
    have hpa := (hp (a, b) List.mem_cons_self).1
    have hpb := (hp (a, b) List.mem_cons_self).2
    have hpR : ∀ p ∈ rest, isPureExpr p.1 = true ∧ isPureExpr p.2 = true :=
      fun p hm => hp p (List.mem_cons_of_mem _ hm)
    simp only [pointCoveredByIntervalsExpr, List.map_cons, exprAny, List.foldr_cons] at h
    have hpHead : isPureExpr (.and (.le a xE) (.le xE b)) = true := by
      simp [Expr.and, Expr.le, isPureExpr, hpa, hpb, hpx]
    have hpRest : isPureExpr (pointCoveredByIntervalsExpr xE rest) = true := by
      unfold pointCoveredByIntervalsExpr
      apply isPureExpr_exprAny
      intro e he
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp he
      simp [Expr.and, Expr.le, isPureExpr, (hpR q hq).1, (hpR q hq).2, hpx]
    obtain ⟨hst', vHead, vRest, hHead, hRest, _⟩ := evalExpr_binOp_int_inv hpHead hpRest h
    subst hst'
    obtain ⟨_, v1, v2, h1, h2, _⟩ :=
      evalExpr_binOp_int_inv (by simp [Expr.le, isPureExpr, hpa, hpx]) (by simp [Expr.le, isPureExpr, hpx, hpb]) hHead
    obtain ⟨_, va, vx1, ha, hx1, hbin1⟩ := evalExpr_binOp_int_inv hpa hpx h1
    obtain ⟨_, vx2, vb, hx2, hb, hbin2⟩ := evalExpr_binOp_int_inv hpx hpb h2
    rw [hx] at hx1 hx2; simp only [Except.ok.injEq, Prod.mk.injEq] at hx1 hx2
    rw [← hx1.1] at hbin1; rw [← hx2.1] at hbin2
    cases va with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin1 | int qa =>
    cases vb with | buf _ | ptr _ | task _ => simp [evalBinOp] at hbin2 | int qb =>
    obtain ⟨_, eRest, hlR, hEvR⟩ := evalExpr_pointCoveredByIntervalsExpr_pure hpx hx hpR hRest
    refine ⟨rfl, (qa, qb) :: eRest, by simp [hlR], fun i p q hp' hq' => ?_⟩
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hp' hq'
      subst hp'; subst hq'; exact ⟨ha, hb⟩
    | succ i' =>
      simp only [List.getElem?_cons_succ] at hp' hq'
      exact hEvR i' p q hp' hq'

theorem evalExpr_finiteIntervalCoverCheck_truthy_inv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {L R : Expr} {vL vR : Int}
    {ivs : List (Expr × Expr)} {v : RuntimeVal}
    (hpL : isPureExpr L = true) (hpR : isPureExpr R = true)
    (hL : evalExpr fnEnv td env st L = .ok (.int vL, st))
    (hR : evalExpr fnEnv td env st R = .ok (.int vR, st))
    (hpIvs : ∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true)
    (h : evalExpr fnEnv td env st (finiteIntervalCoverCheck L R ivs) = .ok (v, st'))
    (ht : v.isTruthy = true) :
    st' = st ∧ ∃ evalIvs : List (Int × Int),
      ivs.length = evalIvs.length ∧
      (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int),
        ivs[i]? = some p → evalIvs[i]? = some q →
        evalPureInt fnEnv env p.1 = .ok q.1 ∧ evalPureInt fnEnv env p.2 = .ok q.2) ∧
      ∀ x : Int, vL ≤ x → x ≤ vR → ∃ q ∈ evalIvs, q.1 ≤ x ∧ x ≤ q.2 := by
  have hpPt : ∀ e, isPureExpr e = true → isPureExpr (pointCoveredByIntervalsExpr e ivs) = true := by
    intro e hpe; unfold pointCoveredByIntervalsExpr; apply isPureExpr_exprAny
    intro x hx; obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
    simp [Expr.and, Expr.le, isPureExpr, (hpIvs p hp).1, (hpIvs p hp).2, hpe]
  have hpSuccs : isPureExpr (exprAll (ivs.map fun (_, b) =>
      .or (.le R b) (.or (.lt b L) (pointCoveredByIntervalsExpr (.add b (.const 1)) ivs)))) = true := by
    apply isPureExpr_exprAll
    intro e he; obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp he
    have hpb := (hpIvs (a, b) hab).2
    simp only [Expr.or, Expr.le, Expr.lt, isPureExpr, Bool.and_eq_true, hpR, hpL, hpb, true_and, and_true]
    exact hpPt (.add b (.const 1)) (by simp [Expr.add, isPureExpr, hpb])
  have hpCovL : isPureExpr (pointCoveredByIntervalsExpr L ivs) = true := hpPt L hpL
  unfold finiteIntervalCoverCheck at h
  obtain ⟨hst', vEmp, vAnd, hEmp, hAnd, _⟩ :=
    evalExpr_or_truthy_inv (by simp [Expr.lt, isPureExpr, hpR, hpL])
      (by simp [Expr.and, isPureExpr, hpCovL, hpSuccs]) h ht
  subst hst'
  obtain ⟨_, vCovL, _, hCovL, _, _⟩ := evalExpr_binOp_int_inv hpCovL hpSuccs hAnd
  obtain ⟨_, evalIvs, hLen, hEv⟩ := evalExpr_pointCoveredByIntervalsExpr_pure hpL hL hpIvs hCovL
  obtain ⟨b, hCheck, hIff⟩ := evalExpr_finiteIntervalCoverCheck hL hR hLen hEv
  unfold finiteIntervalCoverCheck at hCheck
  rw [hCheck, Except.ok.injEq, Prod.mk.injEq] at h
  have hbTrue : b = true := by
    rw [← h.1] at ht; cases b <;> simp [RuntimeVal.isTruthy, ofBool] at ht ⊢
  refine ⟨rfl, evalIvs, hLen, fun i p q hp' hq' => ?_, hIff.mp hbTrue⟩
  obtain ⟨h1, h2⟩ := hEv i p q hp' hq'
  have hp'M := hpIvs p (List.mem_of_getElem? hp')
  exact ⟨evalPureInt_of_evalExpr_int hp'M.1 h1, evalPureInt_of_evalExpr_int hp'M.2 h2⟩

/-! ### Section 2: Functional Witness Construction (`buildWitnessValMap`) -/

/-- Default empty `MathBuf` fallback (never observed for declared buffers). -/
def emptyMathBuf : MathBuf :=
  { rank := 0, elemSize := 0, dims := [], data := fun _ => none }

/-- Validity of a functional valuation `valMap` for `spec` on `(rootEnv, inBufs, h₀)`. -/
def ValMapValid (opEnv : OpEnv) (spec : PipelineSpec) (rootEnv : Env)
    (inBufs : List BufferVal) (h₀ : Heap) (valMap : Var → Option MathBuf) : Prop :=
  (∀ (i : Nat) (v : Var) (ib : BufferVal),
    spec.inputs[i]? = some v → inBufs[i]? = some ib →
    valMap v = some (readMathBuf h₀ ib)) ∧
  (∀ (bExpr : BufferExpr) (cb : ConstBuffer),
    bExpr ∈ spec.buffers → bExpr.constant = some cb →
    valMap bExpr.sym = some (MathBuf.ofConst cb)) ∧
  (∀ f ∈ spec.funcs, FuncSatisfied opEnv rootEnv f valMap)

/-- Construct a witnessing functional valuation `valMap` by folding over `sched.order.reverse`
    (producers strictly before consumers). Sets internal/output `MathBuf.dims := []`. -/
def buildWitnessValMap (opEnv : OpEnv) (spec : PipelineSpec) (sched : ResolvedSchedule)
    (rootEnv : Env) (inBufs : List BufferVal) (h₀ : Heap) : Var → Option MathBuf :=
  let initVM : Var → Option MathBuf := fun sym =>
    match (spec.inputs.zip inBufs).find? (fun p => p.1 == sym) with
    | some (_, ib) => some (readMathBuf h₀ ib)
    | none =>
      match spec.findBuffer? sym with
      | some b => b.constant.map MathBuf.ofConst
      | none => none
  sched.order.reverse.foldl (fun vm fid =>
    match spec.findFunc? fid with
    | none => vm
    | some f =>
      let inMBs : List MathBuf := f.inputs.map fun inp => (vm inp.buffer).getD emptyMathBuf
      match f.kind with
      | .call opId scalarExprs _ =>
        match opEnv.ops opId, scalarExprs.mapM (evalPureInt opEnv.exprFns rootEnv) with
        | some opSpec, .ok scalars =>
          (f.outputs.zipIdx).foldl (fun vm' (o, j) =>
            let mb : MathBuf :=
              { rank := o.dims.length
                elemSize := 0
                dims := []
                data := fun c => opSpec scalars inMBs j c }
            fun x => if x == o.buffer then some mb else vm' x) vm
        | _, _ => vm
      | .copy _ isPadded =>
        f.outputs.foldl (fun vm' o =>
          let mb : MathBuf :=
            { rank := o.dims.length
              elemSize := 0
              dims := []
              data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c }
          fun x => if x == o.buffer then some mb else vm' x) vm
  ) initVM

private theorem nodup_reverse {α : Type} {l : List α} (h : l.Nodup) : l.reverse.Nodup := by
  induction l with
  | nil => simp
  | cons a rest ih =>
    simp only [List.nodup_cons] at h
    rw [List.reverse_cons, List.nodup_append]
    exact ⟨ih h.2, by simp, fun x hx y hy heq => by
      simp only [List.mem_singleton] at hy; subst hy; subst heq
      exact h.1 (List.mem_reverse.mp hx)⟩

theorem idxOf?_reverse_lt {α : Type} [BEq α] [LawfulBEq α] {l : List α} {a b : α}
    {ia ib : Nat} (hnd : l.Nodup)
    (ha : idxOf? l a = some ia) (hb : idxOf? l b = some ib) (hlt : ia < ib) :
    ∃ ja jb : Nat, idxOf? l.reverse b = some jb ∧ idxOf? l.reverse a = some ja ∧ jb < ja := by
  have hga := idxOf?_some_getElem? ha
  have hgb := idxOf?_some_getElem? hb
  have hiaLt : ia < l.length := (List.getElem?_eq_some_iff.mp hga).1
  have hibLt : ib < l.length := (List.getElem?_eq_some_iff.mp hgb).1
  have hndRev : l.reverse.Nodup := nodup_reverse hnd
  have hRevA : l.reverse[l.length - 1 - ia]? = some a := by
    have hlt' : l.length - 1 - ia < l.reverse.length := by simp; omega
    rw [List.getElem?_eq_getElem hlt', List.getElem_reverse]
    have hIdx : l.length - 1 - (l.length - 1 - ia) = ia := by omega
    simp only [hIdx]
    exact Option.some.inj (by rw [← List.getElem?_eq_getElem hiaLt, hga])
  have hRevB : l.reverse[l.length - 1 - ib]? = some b := by
    have hlt' : l.length - 1 - ib < l.reverse.length := by simp; omega
    rw [List.getElem?_eq_getElem hlt', List.getElem_reverse]
    have hIdx : l.length - 1 - (l.length - 1 - ib) = ib := by omega
    simp only [hIdx]
    exact Option.some.inj (by rw [← List.getElem?_eq_getElem hibLt, hgb])
  exact ⟨l.length - 1 - ia, l.length - 1 - ib,
    idxOf?_eq_some_of_nodup hndRev hRevB, idxOf?_eq_some_of_nodup hndRev hRevA, by omega⟩

theorem buildWitnessValMap_valid {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (href : rtEnv.Refines opEnv spec)
    {rootEnv : Env} {inBufs : List BufferVal} {h₀ : Heap}
    (hInLen : inBufs.length = spec.inputs.length)
    (hCallScalars : ∀ f ∈ spec.funcs, ∀ opId scalarExprs attrs,
      f.kind = .call opId scalarExprs attrs →
      ∃ scalars, scalarExprs.mapM (evalPureInt opEnv.exprFns rootEnv) = .ok scalars) :
    let vm := buildWitnessValMap opEnv spec sched rootEnv inBufs h₀
    ValMapValid opEnv spec rootEnv inBufs h₀ vm ∧
    (∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, ∃ mb, vm o.buffer = some mb ∧ mb.dims = []) := by
  have hInNodup : spec.inputs.Nodup := (List.nodup_append.mp (List.nodup_append.mp hv.ext_nodup).1).2.1
  let initVM : Var → Option MathBuf := fun sym =>
    match (spec.inputs.zip inBufs).find? (fun p => p.1 == sym) with
    | some (_, ib) => some (readMathBuf h₀ ib)
    | none =>
      match spec.findBuffer? sym with
      | some b => b.constant.map MathBuf.ofConst
      | none => none
  have hInitIn : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → initVM v = some (readMathBuf h₀ ib) := by
    intro i v ib hvi hib
    dsimp only [initVM]
    have hltI : i < spec.inputs.length := (List.getElem?_eq_some_iff.mp hvi).1
    have hltZ : i < (spec.inputs.zip inBufs).length := by simp [hInLen, hltI]
    have hgetZ : (spec.inputs.zip inBufs)[i] = (v, ib) := by
      rw [List.getElem_zip]; simp only [Prod.mk.injEq]
      exact ⟨Option.some.inj (by rw [← List.getElem?_eq_getElem hltI, hvi]),
             Option.some.inj (by rw [← List.getElem?_eq_getElem (by omega), hib])⟩
    have hmemZ : (v, ib) ∈ spec.inputs.zip inBufs := hgetZ ▸ List.getElem_mem hltZ
    cases hf : (spec.inputs.zip inBufs).find? (fun p => p.1 == v) with
    | none =>
      have := List.find?_eq_none.mp hf (v, ib) hmemZ; simp at this
    | some p =>
      have hpmem := List.mem_of_find?_eq_some hf
      have hp1 : p.1 = v := beq_iff_eq.mp (by simpa using List.find?_some hf)
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hpmem
      have hkI : k < spec.inputs.length := by simp [hInLen] at hk; exact hk
      rw [List.getElem_zip] at hgk
      have hki : k = i := by
        by_contra hne
        have hpair := List.pairwise_iff_getElem.mp hInNodup
        have hEqK : spec.inputs[k] = v := by rw [← hp1, ← hgk]
        have hEqI : spec.inputs[i] = v := Option.some.inj (by rw [← List.getElem?_eq_getElem hltI, hvi])
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · exact hpair k i hkI hltI hlt (hEqK.trans hEqI.symm)
        · exact hpair i k hltI hkI hgt (hEqI.trans hEqK.symm)
      subst hki
      have hibEq : p.2 = ib := by
        have hEq2 : p.2 = inBufs[k]'(by omega) := by rw [← hgk]
        rw [hEq2]
        exact Option.some.inj (by rw [← List.getElem?_eq_getElem (by omega), hib])
      simp [hibEq]
  have hInitConst : ∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb → initVM bExpr.sym = some (MathBuf.ofConst cb) := by
    intro bExpr cb hb hcb
    dsimp only [initVM]
    have hNotIn : (spec.inputs.zip inBufs).find? (fun p => p.1 == bExpr.sym) = none := by
      rw [List.find?_eq_none]
      intro p hp heq
      have hp1 : p.1 = bExpr.sym := beq_iff_eq.mp heq
      have hvIn : bExpr.sym ∈ spec.inputs := hp1 ▸ (List.of_mem_zip hp).1
      obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid bExpr.sym hvIn
      have hbEq : b' = bExpr := Option.some.inj (hfb'.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
      subst hbEq; simp [hcb] at hnc'
    have hfb := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩
    simp [hNotIn, hfb, hcb]
  let stepFn (vm : Var → Option MathBuf) (fid : FuncId) : Var → Option MathBuf :=
    match spec.findFunc? fid with
    | none => vm
    | some f =>
      let inMBs : List MathBuf := f.inputs.map fun inp => (vm inp.buffer).getD emptyMathBuf
      match f.kind with
      | .call opId scalarExprs _ =>
        match opEnv.ops opId, scalarExprs.mapM (evalPureInt opEnv.exprFns rootEnv) with
        | some opSpec, .ok scalars =>
          (f.outputs.zipIdx).foldl (fun vm' (o, j) =>
            let mb : MathBuf :=
              { rank := o.dims.length, elemSize := 0, dims := [],
                data := fun c => opSpec scalars inMBs j c }
            fun x => if x == o.buffer then some mb else vm' x) vm
        | _, _ => vm
      | .copy _ isPadded =>
        f.outputs.foldl (fun vm' o =>
          let mb : MathBuf :=
            { rank := o.dims.length, elemSize := 0, dims := [],
              data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c }
          fun x => if x == o.buffer then some mb else vm' x) vm
  let P (done : List FuncId) (vm : Var → Option MathBuf) : Prop :=
    (∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → vm v = some (readMathBuf h₀ ib)) ∧
    (∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb → vm bExpr.sym = some (MathBuf.ofConst cb)) ∧
    (∀ f ∈ spec.funcs, f.id ∈ done →
      FuncSatisfied opEnv rootEnv f vm ∧
      ∀ o ∈ f.outputs, ∃ mb, vm o.buffer = some mb ∧ mb.dims = [])
  have hInv : P sched.order.reverse (sched.order.reverse.foldl stepFn initVM) := by
    apply foldl_inv (P := P) sched.order.reverse initVM
    · exact ⟨hInitIn, hInitConst, by simp⟩
    · intro done fid rem vm hSplit hP0
      dsimp only [P] at hP0
      obtain ⟨hIn0, hConst0, hDone0⟩ := hP0
      have hFidInRev : fid ∈ sched.order.reverse := by rw [hSplit]; simp
      have hFidInOrd : fid ∈ sched.order := List.mem_reverse.mp hFidInRev
      obtain ⟨f, hfMem, hfId⟩ := (resolved_order_mem_iff hv fid).mp hFidInOrd
      have hFindF : spec.findFunc? fid = some f := (findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hfMem, hfId⟩
      have hOutsNodup : (f.outputs.map (·.buffer)).Nodup := by
        have hnd := hv.all_out_bufs_nodup
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hfMem
        have hSp : spec.funcs = spec.funcs.take k ++ f :: spec.funcs.drop (k + 1) := by
          conv_lhs => rw [← List.take_append_drop k spec.funcs]
          rw [List.drop_eq_getElem_cons hk, hgk]
        rw [hSp, List.flatMap_append, List.flatMap_cons] at hnd
        exact (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
      -- Every input of `f` is ALREADY defined in `vm`!
      have hInDefined : ∀ inp ∈ f.inputs, ∃ b, vm inp.buffer = some b := by
        intro inp hinp
        obtain ⟨bExpr, hfb, _, _, _, _, hSrc⟩ := hv.funcs_inputs_valid f hfMem inp hinp
        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        rcases hSrc with hIn | hConst | ⟨g, hg, og, hog, hogEq⟩
        · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hIn
          have hgi' : spec.inputs[i]? = some inp.buffer := by rw [List.getElem?_eq_getElem hi, hgi]
          have hib' : inBufs[i]? = some (inBufs[i]'(by omega)) := List.getElem?_eq_getElem (by omega)
          exact ⟨_, hIn0 i inp.buffer _ hgi' hib'⟩
        · cases hcb : bExpr.constant with
          | none => simp [hcb] at hConst
          | some cb => exact ⟨_, hbMem.2 ▸ hConst0 bExpr cb hbMem.1 hcb⟩
        · have hProd : spec.findProducer? inp.buffer = some g :=
            (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, hogEq⟩
          obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep g hg f hfMem ⟨inp, hinp, hProd⟩
          obtain ⟨j2, j1, hj1, hj2, hjlt⟩ := idxOf?_reverse_lt hv.order_nodup hi2 hi1 hlt
          have hRevNd := nodup_reverse hv.order_nodup
          have hj2Eq : j2 = done.length := by
            have hgF : sched.order.reverse[done.length]? = some f.id := by rw [hSplit, hfId]; simp
            exact Option.some.inj ((idxOf?_eq_some_of_nodup hRevNd hgF).symm.trans hj2).symm
          have hgInDone : g.id ∈ done := by
            have hgG := idxOf?_some_getElem? hj1
            rw [hSplit, List.getElem?_append_left (by omega)] at hgG
            exact List.mem_of_getElem? hgG
          obtain ⟨_, hOutG⟩ := hDone0 g hg hgInDone
          obtain ⟨mb, hmb, _⟩ := hOutG og hog
          exact ⟨mb, hogEq ▸ hmb⟩
      -- Helper: folding output updates over `os` preserves variables not in `os` and sets every `o ∈ os`.
      have hFoldOutPres : ∀ (pairs : List (FuncOutput × MathBuf)) (v0 : Var → Option MathBuf) (x : Var),
          (∀ p ∈ pairs, p.1.buffer ≠ x) →
          (pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) v0) x = v0 x := by
        intro pairs
        induction pairs with
        | nil => intro _ _ _; rfl
        | cons p rest ih =>
          intro v0 x hne
          simp only [List.foldl_cons]
          rw [ih _ x (fun q hq => hne q (List.mem_cons_of_mem _ hq))]
          have hnx : (x == p.1.buffer) = false := beq_false_of_ne (Ne.symm (hne p List.mem_cons_self))
          simp [hnx]
      have hFoldOutGet : ∀ (pairs : List (FuncOutput × MathBuf)) (v0 : Var → Option MathBuf),
          (pairs.map (fun p => p.1.buffer)).Nodup →
          ∀ p ∈ pairs, (pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) v0) p.1.buffer = some p.2 := by
        intro pairs
        induction pairs with
        | nil => intro _ _ _ h; simp at h
        | cons hd rest ih =>
          intro v0 hnd p hp
          simp only [List.map_cons, List.nodup_cons] at hnd
          simp only [List.foldl_cons]
          rcases List.mem_cons.mp hp with rfl | hmr
          · rw [hFoldOutPres rest _ p.1.buffer (fun q hq heq => hnd.1 (List.mem_map.mpr ⟨q, hq, heq⟩))]
            simp
          · exact ih _ hnd.2 p hmr
      -- Helper: no output of `f` can be an input, constant, input of `f`, or output of any `g ∈ done`.
      have hOutNotIn : ∀ o ∈ f.outputs, ∀ v ∈ spec.inputs, o.buffer ≠ v := by
        intro o ho v hvIn
        obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid v hvIn
        exact hNoOut f hfMem o ho
      have hOutNotConst : ∀ o ∈ f.outputs, ∀ b ∈ spec.buffers, b.constant.isSome = true → o.buffer ≠ b.sym :=
        fun o ho b hb hcb => (hv.buffers_disjoint_args_lets b hb).2.2 hcb f hfMem o ho
      have hOutNotSelfIn : ∀ o ∈ f.outputs, ∀ inp ∈ f.inputs, o.buffer ≠ inp.buffer := by
        intro o ho inp hinp heq
        have hProd : spec.findProducer? inp.buffer = some f :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩
        obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep f hfMem f hfMem ⟨inp, hinp, hProd⟩
        rw [hi2, Option.some.injEq] at hi1; omega
      have hOutNotDoneOut : ∀ o ∈ f.outputs, ∀ g ∈ spec.funcs, g.id ∈ done → ∀ og ∈ g.outputs, o.buffer ≠ og.buffer := by
        intro o ho g hg hgd og hog heq
        have hfg : f = g := Option.some.inj
          (((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩).symm.trans
            ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, heq.symm⟩))
        subst hfg
        have hRevNd := nodup_reverse hv.order_nodup
        rw [hSplit, List.nodup_append] at hRevNd
        exact hRevNd.2.2 f.id hgd fid List.mem_cons_self hfId
      have hOutNotDoneIn : ∀ o ∈ f.outputs, ∀ g ∈ spec.funcs, g.id ∈ done → ∀ inp ∈ g.inputs, o.buffer ≠ inp.buffer := by
        intro o ho g hg hgd inp hinp heq
        have hProd : spec.findProducer? inp.buffer = some f :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩
        obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep f hfMem g hg ⟨inp, hinp, hProd⟩
        obtain ⟨j2, j1, hj1, hj2, hjlt⟩ := idxOf?_reverse_lt hv.order_nodup hi2 hi1 hlt
        have hRevNd := nodup_reverse hv.order_nodup
        have hj1Eq : j1 = done.length := by
          have hgF : sched.order.reverse[done.length]? = some f.id := by rw [hSplit, hfId]; simp
          exact Option.some.inj ((idxOf?_eq_some_of_nodup hRevNd hgF).symm.trans hj1).symm
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hgd
        have hgG : sched.order.reverse[k]? = some g.id := by
          rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]
        have hj2Eq : j2 = k := Option.some.inj ((idxOf?_eq_some_of_nodup hRevNd hgG).symm.trans hj2).symm
        omega
      -- Common helper lifting `FuncSatisfied` across `vm → vm'` when `vm'` agrees with `vm` on all `g`'s inputs & outputs!
      have hPresSat : ∀ (vm' : Var → Option MathBuf) (g : Func),
          (∀ inp ∈ g.inputs, vm' inp.buffer = vm inp.buffer) →
          (∀ og ∈ g.outputs, vm' og.buffer = vm og.buffer) →
          FuncSatisfied opEnv rootEnv g vm → FuncSatisfied opEnv rootEnv g vm' := by
        intro vm' g hInEq hOutEq ⟨inBs, hlen, hInG, hKind⟩
        refine ⟨inBs, hlen, fun i inp hi => ?_, ?_⟩
        · rw [hInEq inp (List.mem_of_getElem? hi)]; exact hInG i inp hi
        · cases hk : g.kind with
          | call opId scs attrs =>
            rw [hk] at hKind
            obtain ⟨opSpec, scalars, hop, hsc, hOuts⟩ := hKind
            exact ⟨opSpec, scalars, hop, hsc, fun j og hj => by
              rw [hOutEq og (List.mem_of_getElem? hj)]; exact hOuts j og hj⟩
          | copy cOp isPad =>
            rw [hk] at hKind
            exact fun og hog => by rw [hOutEq og hog]; exact hKind og hog
      set inMBs : List MathBuf := f.inputs.map fun inp => (vm inp.buffer).getD emptyMathBuf
      have hInMBs : inMBs.length = f.inputs.length ∧
          ∀ (i : Nat) (inp : FuncInput), f.inputs[i]? = some inp →
            ∃ b, vm inp.buffer = some b ∧ inMBs[i]? = some b := by
        refine ⟨by simp [inMBs], fun i inp hi => ?_⟩
        obtain ⟨b, hb⟩ := hInDefined inp (List.mem_of_getElem? hi)
        exact ⟨b, hb, by simp [inMBs, hi, hb]⟩
      dsimp only [stepFn]
      rw [hFindF]
      cases hk : f.kind with
      | call opId scalarExprs attrs =>
        obtain ⟨opSpec, _, hop, _, _⟩ := href.ops_refine f hfMem opId scalarExprs attrs hk
        obtain ⟨scalars, hsc⟩ := hCallScalars f hfMem opId scalarExprs attrs hk
        simp only [hk, hop, hsc]
        let pairs : List (FuncOutput × MathBuf) :=
          (f.outputs.zipIdx).map fun (o, j) =>
            (o, { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => opSpec scalars inMBs j c })
        have hFoldEq : (f.outputs.zipIdx).foldl (fun vm' (o, j) =>
            fun x => if x == o.buffer then some { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => opSpec scalars inMBs j c } else vm' x) vm =
          pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) vm := by
          dsimp only [pairs]
          rw [List.foldl_map]
        change P (done ++ [fid]) ((f.outputs.zipIdx).foldl (fun vm' (o, j) =>
            fun x => if x == o.buffer then some { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => opSpec scalars inMBs j c } else vm' x) vm)
        rw [hFoldEq]
        have hPairsNd : (pairs.map fun p => p.1.buffer).Nodup := by
          have hMap : pairs.map (fun p => p.1.buffer) = f.outputs.map (·.buffer) := by
            simp only [pairs, List.map_map]
            apply List.ext_getElem (by simp)
            intro i h1 h2; simp
          rw [hMap]; exact hOutsNodup
        have hPres : ∀ x, (∀ o ∈ f.outputs, o.buffer ≠ x) →
            (pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) vm) x = vm x := by
          intro x hx
          apply hFoldOutPres pairs vm x
          intro p hp
          obtain ⟨⟨o, j⟩, hmem, rfl⟩ := List.mem_map.mp hp
          have ho : o ∈ f.outputs := by
            obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hmem
            have hk'' : k < f.outputs.length := by simpa using hk'
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
            rw [← hgk.1]; exact List.getElem_mem hk''
          exact hx o ho
        refine ⟨fun i v ib hvi hib => ?_, fun bExpr cb hb hcb => ?_, fun g hg hgMem => ?_⟩
        · rw [hPres v (fun o ho => hOutNotIn o ho v (List.mem_of_getElem? hvi))]; exact hIn0 i v ib hvi hib
        · rw [hPres bExpr.sym (fun o ho => hOutNotConst o ho bExpr hb (by simp [hcb]))]; exact hConst0 bExpr cb hb hcb
        · rcases List.mem_append.mp hgMem with hgOld | hgNew
          · obtain ⟨hSatG, hDimsG⟩ := hDone0 g hg hgOld
            refine ⟨hPresSat _ g
              (fun inp hinp => hPres inp.buffer (fun o ho => hOutNotDoneIn o ho g hg hgOld inp hinp))
              (fun og hog => hPres og.buffer (fun o ho => hOutNotDoneOut o ho g hg hgOld og hog))
              hSatG, fun og hog => ?_⟩
            rw [hPres og.buffer (fun o ho => hOutNotDoneOut o ho g hg hgOld og hog)]
            exact hDimsG og hog
          · simp only [List.mem_singleton] at hgNew
            have hgf : g = f := Option.some.inj
              (((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hg, hgNew⟩).symm.trans hFindF)
            subst g
            have hGetOut : ∀ (j : Nat) (o : FuncOutput), f.outputs[j]? = some o →
                (pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) vm) o.buffer =
                  some { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => opSpec scalars inMBs j c } := by
              intro j o hj
              have hjLt : j < f.outputs.length := (List.getElem?_eq_some_iff.mp hj).1
              have hmemZ : (o, j) ∈ f.outputs.zipIdx := by
                rw [List.mem_iff_getElem]; refine ⟨j, by simp [hjLt], ?_⟩
                rw [List.getElem_zipIdx]
                have hEq : f.outputs[j] = o := Option.some.inj (by rw [← List.getElem?_eq_getElem hjLt, hj])
                simp [hEq]
              exact hFoldOutGet pairs vm hPairsNd _ (List.mem_map.mpr ⟨(o, j), hmemZ, rfl⟩)
            refine ⟨⟨inMBs, hInMBs.1, fun i inp hi => ?_, ?_⟩, fun o ho => ?_⟩
            · rw [hPres inp.buffer (fun o ho => hOutNotSelfIn o ho inp (List.mem_of_getElem? hi))]
              exact hInMBs.2 i inp hi
            · rw [hk]
              exact ⟨opSpec, scalars, hop, hsc, fun j o hj => ⟨_, hGetOut j o hj, fun _ => rfl⟩⟩
            · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem ho
              exact ⟨_, hGetOut j o (by rw [List.getElem?_eq_getElem hj, hgj]), rfl⟩
      | copy copyOp isPadded =>
        simp only [hk]
        let pairs : List (FuncOutput × MathBuf) :=
          f.outputs.map fun o =>
            (o, { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c })
        have hFoldEq : f.outputs.foldl (fun vm' o =>
            fun x => if x == o.buffer then some { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c } else vm' x) vm =
          pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) vm := by
          dsimp only [pairs]
          rw [List.foldl_map]
        change P (done ++ [fid]) (f.outputs.foldl (fun vm' o =>
            fun x => if x == o.buffer then some { rank := o.dims.length, elemSize := 0, dims := [], data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c } else vm' x) vm)
        rw [hFoldEq]
        have hPairsNd : (pairs.map fun p => p.1.buffer).Nodup := by
          have hMap : pairs.map (fun p => p.1.buffer) = f.outputs.map (·.buffer) := by
            simp only [pairs, List.map_map]; rfl
          rw [hMap]; exact hOutsNodup
        have hPres : ∀ x, (∀ o ∈ f.outputs, o.buffer ≠ x) →
            (pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) vm) x = vm x := by
          intro x hx
          apply hFoldOutPres pairs vm x
          intro p hp; obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hp; exact hx o ho
        refine ⟨fun i v ib hvi hib => ?_, fun bExpr cb hb hcb => ?_, fun g hg hgMem => ?_⟩
        · rw [hPres v (fun o ho => hOutNotIn o ho v (List.mem_of_getElem? hvi))]; exact hIn0 i v ib hvi hib
        · rw [hPres bExpr.sym (fun o ho => hOutNotConst o ho bExpr hb (by simp [hcb]))]; exact hConst0 bExpr cb hb hcb
        · rcases List.mem_append.mp hgMem with hgOld | hgNew
          · obtain ⟨hSatG, hDimsG⟩ := hDone0 g hg hgOld
            refine ⟨hPresSat _ g
              (fun inp hinp => hPres inp.buffer (fun o ho => hOutNotDoneIn o ho g hg hgOld inp hinp))
              (fun og hog => hPres og.buffer (fun o ho => hOutNotDoneOut o ho g hg hgOld og hog))
              hSatG, fun og hog => ?_⟩
            rw [hPres og.buffer (fun o ho => hOutNotDoneOut o ho g hg hgOld og hog)]
            exact hDimsG og hog
          · simp only [List.mem_singleton] at hgNew
            have hgf : g = f := Option.some.inj
              (((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hg, hgNew⟩).symm.trans hFindF)
            subst g
            have hGetOut : ∀ o ∈ f.outputs,
                (pairs.foldl (fun vm' (o, mb) y => if y == o.buffer then some mb else vm' y) vm) o.buffer =
                  some { rank := o.dims.length, elemSize := 0, dims := [],
                         data := fun c => evalCopyFuncAt opEnv.exprFns rootEnv isPadded (f.inputs.zip inMBs) o c } :=
              fun o ho => hFoldOutGet pairs vm hPairsNd _ (List.mem_map.mpr ⟨o, ho, rfl⟩)
            refine ⟨⟨inMBs, hInMBs.1, fun i inp hi => ?_, ?_⟩, fun o ho => ⟨_, hGetOut o ho, rfl⟩⟩
            · rw [hPres inp.buffer (fun o ho => hOutNotSelfIn o ho inp (List.mem_of_getElem? hi))]
              exact hInMBs.2 i inp hi
            · rw [hk]
              exact fun o ho => ⟨_, hGetOut o ho, fun _ => rfl⟩
  dsimp only [P] at hInv
  obtain ⟨hInF, hConstF, hDoneF⟩ := hInv
  refine ⟨⟨hInF, hConstF, fun f hf => (hDoneF f hf (List.mem_reverse.mpr (hv.order_mem f hf))).1⟩,
    fun f hf => (hDoneF f hf (List.mem_reverse.mpr (hv.order_mem f hf))).2⟩

/-! ### Section 3: Root Wrapper Soundness, Completeness & Ancestor Box Lemmas -/

/-- Exact facts established by `emitExtCopyCoverChecks` at root. -/
structure RootChecksOk (ap : AnalyzedPipeline) (fnEnv : PureExprEnv)
    (sanEnv : Env) (inBufs outBufs : List BufferVal) : Prop where
  extCopy_stack :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o d sliceExprs,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → sf.extCover? = some (.stackDim d sliceExprs) →
      ∀ obRoot L R, ap.scopeBoundsAt 0 o.buffer = some obRoot →
        obRoot[d]? = some ⟨some L, some R⟩ →
        ∀ (j : Nat) (ob : BufferVal), ap.spec.outputs[j]? = some o.buffer → outBufs[j]? = some ob →
          ob.isEmpty = false →
          ∃ vals : List Int, sliceExprs.length = vals.length ∧
            (∀ (i : Nat) (e : Expr) (v : Int), sliceExprs[i]? = some e → vals[i]? = some v →
              evalPureInt fnEnv sanEnv e = .ok v) ∧
            ∀ x : Int, (ob.dim d).min ≤ x → x ≤ (ob.dim d).max → x ∈ vals
  extCopy_concat :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o d ranges,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → sf.extCover? = some (.concatDim d ranges) →
      ∀ obRoot L R, ap.scopeBoundsAt 0 o.buffer = some obRoot →
        obRoot[d]? = some ⟨some L, some R⟩ →
        ∀ (j : Nat) (ob : BufferVal), ap.spec.outputs[j]? = some o.buffer → outBufs[j]? = some ob →
          ob.isEmpty = false →
          ∃ evalRanges : List (Int × Int), ranges.length = evalRanges.length ∧
            (∀ (i : Nat) (p : Expr × Expr) (q : Int × Int), ranges[i]? = some p → evalRanges[i]? = some q →
              evalPureInt fnEnv sanEnv p.1 = .ok q.1 ∧ evalPureInt fnEnv sanEnv p.2 = .ok q.2) ∧
            ∀ x : Int, (ob.dim d).min ≤ x → x ≤ (ob.dim d).max →
              ∃ q ∈ evalRanges, q.1 ≤ x ∧ x ≤ q.2
  extCopy_srcExt :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o obRoot,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ sinp ∈ sf.inputs, ∀ (i : Nat) (ib : BufferVal),
        ap.spec.inputs[i]? = some sinp.orig.buffer → inBufs[i]? = some ib →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        (ib.isNull = false ∧
          ∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv →
            (ib.dim d).stride = 0 ∨
            ∃ lo hi, evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧
              (ib.dim d).min ≤ lo ∧ hi ≤ (ib.dim d).max)
  extCopy_srcConst :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o obRoot,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ ap.spec.outputs → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ sinp ∈ sf.inputs, ∀ b cb,
        ap.spec.findBuffer? sinp.orig.buffer = some b → b.constant = some cb →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        (∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv →
          (cb.dim d).stride = 0 ∨
          ∃ lo hi, evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧
            (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max)
  paddedCopy_srcExt :
    ∀ sf ∈ ap.sanFuncs, ∀ copyOp o obRoot srcInp padInp,
      sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] →
      sf.inputs = [srcInp, padInp] → ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ (i : Nat) (ib : BufferVal), ap.spec.inputs[i]? = some srcInp.orig.buffer → inBufs[i]? = some ib →
        let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot]
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        ib.isNull = false
  call_srcConst :
    ∀ sf ∈ ap.sanFuncs, ∀ opId origS attrs outBoxes,
      sf.orig.kind = .call opId origS attrs →
      sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
      ∀ sinp ∈ sf.inputs, ∀ b cb,
        ap.spec.findBuffer? sinp.orig.buffer = some b → b.constant = some cb →
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
        (∃ (d : Nat) (iv : IntervalExpr) (lo hi : Int), rawIn[d]? = some iv ∧ evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧ hi < lo) ∨
        (∀ (d : Nat) (iv : IntervalExpr), rawIn[d]? = some iv →
          (cb.dim d).stride = 0 ∨
          ∃ lo hi, evalPureInterval fnEnv sanEnv iv = .ok (some lo, some hi) ∧
            (cb.dim d).min ≤ lo ∧ hi ≤ (cb.dim d).max)

theorem evalStmts_checks_sound {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {checks : List Stmt} {st st' : RuntimeState},
      (∀ s ∈ checks, ∃ c, s = .check c ∧ isPureExpr c = true) →
      EvalStmts rtEnv env st checks (.ok st') →
      st' = st ∧ ∀ c, Stmt.check c ∈ checks →
        ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true
  | [], st, st', _, h => by
    cases h; exact ⟨rfl, by simp⟩
  | s :: rest, st, st', hPure, h => by
    obtain ⟨c0, rfl, hp0⟩ := hPure s List.mem_cons_self
    cases h with
    | cons_ok h0 hR =>
      cases h0 with
      | check_pass hev htr =>
        obtain ⟨_, hst1⟩ := (evalExpr_of_pure_ok_iff hp0).mp hev
        subst hst1
        obtain ⟨hst', hallR⟩ := evalStmts_checks_sound
          (fun x hx => hPure x (List.mem_cons_of_mem _ hx)) hR
        subst hst'
        refine ⟨rfl, fun c hc => ?_⟩
        rcases List.mem_cons.mp hc with hEq | hMemR
        · cases hEq; exact ⟨_, hev, htr⟩
        · exact hallR c hMemR

theorem evalStmts_checks_complete {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {checks : List Stmt} (st : RuntimeState),
      (∀ s ∈ checks, ∃ c v, s = .check c ∧
        evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true) →
      EvalStmts rtEnv env st checks (.ok st)
  | [], st, _ => EvalStmts.nil env st
  | s :: rest, st, h => by
    obtain ⟨c0, v0, rfl, hev0, htr0⟩ := h s List.mem_cons_self
    exact EvalStmts.cons_ok (EvalStmt.check_pass hev0 htr0)
      (evalStmts_checks_complete st (fun x hx => h x (List.mem_cons_of_mem _ hx)))

/-- Lift `BoxSafe (OkVarAtScope spec sched san r)` to `BoxSafe (fun _ => True)`. -/
theorem boxSafe_true_of_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {r : LoopRef} {box : BoxExpr} (h : BoxSafe (OkVarAtScope spec sched san r) box) :
    BoxSafe (fun _ => True) box :=
  fun iv hiv =>
    ⟨fun e he => exprSafe_mono (fun _ _ => trivial) ((h iv hiv).1 e he),
     fun e he => exprSafe_mono (fun _ _ => trivial) ((h iv hiv).2 e he)⟩

/-- Lift `IntervalSafe (OkVarAtScope ...)` to `IntervalSafe (fun _ => True)`. -/
theorem intervalSafe_true_of_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {r : LoopRef} {iv : IntervalExpr} (h : IntervalSafe (OkVarAtScope spec sched san r) iv) :
    IntervalSafe (fun _ => True) iv :=
  ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (h.1 e he),
   fun e he => exprSafe_mono (fun _ _ => trivial) (h.2 e he)⟩

/-- Helper: `computeInputBounds` at scope `r` is `BoxSafe (OkVarAtScope ... r)`. -/
theorem computeInputBounds_safe_scope {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {outBoxes : List BoxExpr}
    (hOB : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer r) ob) :
    BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer r)
      (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) := by
  have hsfr : SanFuncsReady spec ap.resolved ap.sanitizer ap.sanFuncs :=
    { nodup := ha.sanFuncs_nodup
      complete := ha.sanFuncs_complete
      mem_spec := fun sf' h => (ha.sanFuncs_props sf' h).1
      inputs_len := fun sf' h => (ha.sanFuncs_props sf' h).2.1
      inputs_safe := fun sf' h i si oi h1 h2 => by
        obtain ⟨p1, p2, p3, _, p5, p6, p7, _, _, p10, _⟩ := (ha.sanFuncs_props sf' h).2.2.1 i si oi h1 h2
        exact ⟨p1, p2, p3, p5, p6, p7, p10⟩ }
  exact computeInputBounds_safe_at_scope ha.resolved_valid hsfr hr hsf hsinp hOB

/-- Helper: `evalPureBox` agrees on environments agreeing on `OkVarAtScope ... r`. -/
theorem evalPureBox_agreeOn_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {fnEnv : PureExprEnv} {r : LoopRef} {e₁ e₂ : Env} {box : BoxExpr}
    (hSafe : BoxSafe (OkVarAtScope spec sched san r) box)
    (hAg : ∀ v, OkVarAtScope spec sched san r v → e₁ v = e₂ v) :
    evalPureBox fnEnv e₁ box = evalPureBox fnEnv e₂ box := by
  induction box with
  | nil => rfl
  | cons iv rest ih =>
    have hIvS : IntervalSafe (fun v => e₁ v = e₂ v) iv :=
      ⟨fun e he => exprSafe_mono (fun v hv => hAg v hv) ((hSafe iv List.mem_cons_self).1 e he),
       fun e he => exprSafe_mono (fun v hv => hAg v hv) ((hSafe iv List.mem_cons_self).2 e he)⟩
    have hEqIv := evalPureInterval_agreeOn (fnEnv := fnEnv) hIvS
    have hEqRest := ih (fun x hx => hSafe x (List.mem_cons_of_mem _ hx))
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure, hEqIv]
    cases evalPureInterval fnEnv e₂ iv with
    | error _ => rfl
    | ok oi => simp only [evalPureBox] at hEqRest; rw [hEqRest]

/-- Helper: for any `b ∈ spec.buffers` (`b.sym ∉ spec.inputs`) and `r < spec.loops.size`,
    if `evalPureBox fnEnv curEnv (scopeBoundsAt r b.sym) = .ok eCur`, then for EVERY ancestor
    `anc` of `r` (including `0`), `scopeBoundsAt anc b.sym` ALSO evaluates cleanly (whenever `b` is
    an external output, a constant, or consumed by some `Func`) and covers `eCur`! -/
theorem scopeBounds_to_anc {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers) (hni : b.sym ∉ spec.inputs) :
    ∀ {r anc : LoopRef}, r < spec.loops.size →
      spec.loops.Ancestor anc r →
      (b.sym ∈ spec.outputs ∨ b.constant.isSome = true ∨
        ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ∀ curBox eCur, ap.scopeBoundsAt r b.sym = some curBox →
        evalPureBox fnEnv curEnv curBox = .ok eCur →
        ∃ ancBox eAnc, ap.scopeBoundsAt anc b.sym = some ancBox ∧
          evalPureBox fnEnv curEnv ancBox = .ok eAnc ∧
          ∀ c : Coord, MathBuf.CoordInOptBox eCur c → MathBuf.CoordInOptBox eAnc c := by
  have hv := ha.resolved_valid
  intro r
  induction r using Nat.strong_induction_on with
  | ind r ih =>
    intro anc hr hAnc hLive curBox eCur hCur hEvCur
    by_cases hEq : anc = r
    · subst hEq; exact ⟨curBox, eCur, hCur, hEvCur, fun _ hc => hc⟩
    · obtain ⟨hr0, hAncPar⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hAnc
      have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      have hParLtR : spec.loops.parentOf r < r := LoopNest.parentOf_lt hv.tree_wf hr0 hr
      have hParLt : spec.loops.parentOf r < spec.loops.size := Nat.lt_trans hParLtR hr
      obtain ⟨sa, _, hFindSa, _, _, _, _, _, _, _, _⟩ := ha.scopes_complete r hr1 hr
      obtain ⟨parBox, hPar, hParLen, hParSafe, hParBnd⟩ := ha.scopeBounds_complete (spec.loops.parentOf r) hParLt b hb
      obtain ⟨hCov, hTiled, hUnch, hUntiled, _⟩ := ha.scopeBounds_rel_parent r hr1 hr sa hFindSa b hb parBox curBox hPar hCur
      have hParEv : ∃ ePar, evalPureBox fnEnv curEnv parBox = .ok ePar := by
        by_cases hIsTiled : ∃ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r
        · obtain ⟨dim, hDimMem⟩ := hIsTiled
          obtain ⟨piv, hpiv, hCurEq⟩ := hTiled dim hDimMem
          have hdimLt : dim < parBox.length := (List.getElem?_eq_some_iff.mp hpiv).1
          apply evalPureBox_of_getElem?_ok
          intro d iv hd
          obtain ⟨_, hMapCur⟩ := evalPureBox_getElem?_ok hEvCur
          by_cases hdd : d = dim
          · subst d
            rw [hpiv, Option.some.injEq] at hd; subst piv
            have hGetCur : curBox[dim]? = some (IntervalExpr.intersect iv
                ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩) := by
              rw [hCurEq, List.getElem?_set_self hdimLt]
            obtain ⟨oiC, _, hEvC⟩ := hMapCur dim _ hGetCur
            have hIvBnd : isBoundedInterval iv = true := List.all_eq_true.mp (hParBnd hni) iv (List.mem_of_getElem? hpiv)
            have hIvSafeT : IntervalSafe (fun _ => True) iv :=
              intervalSafe_true_of_scope (hParSafe iv (List.mem_of_getElem? hpiv))
            have hTileSafeT : IntervalSafe (fun _ => True)
                ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ := by
              obtain ⟨_, _, hFS', _, _, _, hStSafe, _⟩ := ha.scopes_complete r hr1 hr
              rw [hFindSa, Option.some.injEq] at hFS'; subst hFS'
              refine ⟨fun e he => by simp at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
                fun e he => by
                  simp at he; subst he
                  have hStP := exprSafe_mono (fun _ _ => trivial) hStSafe
                  exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStP.1],
                         by simp [Expr.sub, Expr.add, exprHasNoBufField, hStP.2.1],
                         fun _ _ => trivial⟩⟩
            obtain ⟨loA, hiA, _, _, hEvIv, _, _⟩ :=
              evalPureInterval_intersect_inv hIvBnd (by simp [isBoundedInterval]) hIvSafeT hTileSafeT hEvC
            exact ⟨(some loA, some hiA), hEvIv⟩
          · have hGetCur : curBox[d]? = some iv := by rw [hCurEq, List.getElem?_set_ne (Ne.symm hdd), hd]
            obtain ⟨oiC, _, hEvC⟩ := hMapCur d iv hGetCur
            exact ⟨oiC, hEvC⟩
        · push Not at hIsTiled
          by_cases hOutOrNotProd : b.sym ∈ spec.outputs ∨
              ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)
          · rw [hUnch hIsTiled hOutOrNotProd] at hEvCur
            exact ⟨eCur, hEvCur⟩
          · push Not at hOutOrNotProd
            obtain ⟨hno, f, hProd, hFAnc⟩ := hOutOrNotProd
            by_cases hnc : b.constant.isNone = true
            · have hHasCons : ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym := by
                rcases hLive with h1 | h2 | h3
                · exact absurd h1 hno
                · cases hc : b.constant <;> simp_all
                · exact h3
              obtain ⟨g, hg, inp, hinp, hbuf⟩ := hHasCons
              have hGAnc : spec.loops.Ancestor r (ap.resolved.computeAt g.id) := by
                by_contra hNotG
                obtain ⟨hfMem, o, ho, hobEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
                obtain ⟨_, d, hdMem⟩ := hv.escaping_tiled r hr1 hr f hfMem hFAnc o ho
                  (Or.inr ⟨g, hg, ⟨inp, hinp, hbuf.trans hobEq.symm⟩, hNotG⟩)
                exact hIsTiled d (hobEq ▸ hdMem)
              obtain ⟨sg, hsgFind, hsgOrig⟩ := ha.sanFuncs_complete g hg
              have hsgMem := List.mem_of_find?_eq_some hsgFind
              have hsgLF : sg.orig.id ∈ ap.resolved.loopFuncs r := by
                rw [hv.loopFuncs_eq r hr, List.mem_filter]
                refine ⟨hv.order_mem sg.orig (hsgOrig ▸ hg), ?_⟩
                rw [hsgOrig]
                exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid g hg).2.1).mpr hGAnc
              have hOBEx : ∃ outBoxes, sg.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxes := by
                have hAux : ∀ (os : List FuncOutput), (∀ o ∈ os, ∃ ob, ap.scopeBoundsAt r o.buffer = some ob) →
                    ∃ obs, os.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some obs := by
                  intro os; induction os with
                  | nil => intro _; exact ⟨[], rfl⟩
                  | cons o ro iho =>
                    intro hall
                    obtain ⟨ob, hob⟩ := hall o List.mem_cons_self
                    obtain ⟨obs, hobs⟩ := iho (fun x hx => hall x (List.mem_cons_of_mem _ hx))
                    exact ⟨ob :: obs, by simp [List.mapM_cons, hob, hobs, bind, Option.bind, pure]⟩
                apply hAux
                intro o ho
                obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid g hg o (hsgOrig ▸ ho)
                have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
                obtain ⟨ob, hob, _⟩ := ha.scopeBounds_complete r hr bo hboMem.1
                exact ⟨ob, hboMem.2 ▸ hob⟩
              obtain ⟨outBoxes, hOB⟩ := hOBEx
              obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem (hsgOrig ▸ hinp)
              have hLenI := (ha.sanFuncs_props sg hsgMem).2.1
              have hkS : k < sg.inputs.length := by omega
              have hOrigK := ((ha.sanFuncs_props sg hsgMem).2.2.1 k sg.inputs[k] inp
                (List.getElem?_eq_getElem hkS) (by rw [List.getElem?_eq_getElem hk, hgk])).1
              obtain ⟨_, _, hStep⟩ :=
                (hUntiled hni hno hnc hIsTiled f hProd hFAnc sg hsgMem hsgLF outBoxes hOB).1
                  sg.inputs[k] (List.getElem_mem hkS) ((congrArg FuncInput.buffer hOrigK).trans hbuf)
              obtain ⟨_, ePar, _, hEvPar, _⟩ := hStep fnEnv curEnv eCur hEvCur
              exact ⟨ePar, hEvPar⟩
            · obtain ⟨hfMem, o, ho, hobEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
              have hcs : b.constant.isSome = true := by cases hc : b.constant <;> simp_all
              exact absurd hobEq ((hv.buffers_disjoint_args_lets b hb).2.2 hcs f hfMem o ho)
      obtain ⟨ePar, hEvPar⟩ := hParEv
      have hSubPar : ∀ c, MathBuf.CoordInOptBox eCur c → MathBuf.CoordInOptBox ePar c :=
        hCov hni fnEnv curEnv eCur ePar hEvCur hEvPar
      obtain ⟨ancBox, eAnc, hAncB, hEvAnc, hSubAnc⟩ :=
        ih (spec.loops.parentOf r) hParLtR hParLt hAncPar hLive parBox ePar hPar hEvPar
      exact ⟨ancBox, eAnc, hAncB, hEvAnc, fun c hc => hSubAnc c (hSubPar c hc)⟩

/-- `b.isEmpty = false` iff every dimension `d < b.rank` satisfies `(b.dim d).min ≤ (b.dim d).max`. -/
theorem bufferVal_isEmpty_false_iff (b : BufferVal) :
    b.isEmpty = false ↔ ∀ d < b.rank, (b.dim d).min ≤ (b.dim d).max := by
  unfold BufferVal.isEmpty BufferVal.rank
  simp only [List.any_eq_false, DimVal.isEmpty, decide_eq_true_eq, not_lt]
  constructor
  · intro h d hd
    have hD : b.dim d = b.dims[d] := by
      unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; rfl
    rw [hD]; exact h b.dims[d] (List.getElem_mem hd)
  · intro h dv hdv
    obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hdv
    have hD : b.dim d = b.dims[d] := by
      unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; rfl
    rw [← hD]; exact h d hd

/-- If an unpadded copy func evaluates to `some v` at `c`, some input edge evaluates to `some _`. -/
theorem evalCopyFuncAt_unpadded_some_inv {fnEnv : PureExprEnv} {ρ : Env}
    {inputs : List (FuncInput × MathBuf)} {o : FuncOutput} {c : Coord} {v : Val}
    (h : evalCopyFuncAt fnEnv ρ false inputs o c = some v) :
    ∃ p ∈ inputs, (evalCopyInputAt fnEnv ρ o p.1 p.2 none c).isSome = true := by
  unfold evalCopyFuncAt at h
  simp only [Bool.false_eq_true, ↓reduceIte] at h
  suffices ∀ (xs : List (FuncInput × MathBuf)) (acc : Option Val),
      xs.foldl (fun a (inp, srcBuf) =>
        match evalCopyInputAt fnEnv ρ o inp srcBuf none c with
        | some w => some w
        | none => a) acc = some v →
      acc = some v ∨ ∃ p ∈ xs, (evalCopyInputAt fnEnv ρ o p.1 p.2 none c).isSome = true by
    rcases this inputs none h with hNone | hEx
    · simp at hNone
    · exact hEx
  intro xs
  induction xs with
  | nil => intro acc h0; exact Or.inl h0
  | cons p rest ih =>
    intro acc h0
    simp only [List.foldl_cons] at h0
    cases hEv : evalCopyInputAt fnEnv ρ o p.1 p.2 none c with
    | some w => exact Or.inr ⟨p, List.mem_cons_self, by simp [hEv]⟩
    | none =>
      rw [hEv] at h0
      rcases ih acc h0 with hAcc | ⟨q, hq, hqS⟩
      · exact Or.inl hAcc
      · exact Or.inr ⟨q, List.mem_cons_of_mem _ hq, hqS⟩

/-- Helper: `evalPureInt` agrees on environments agreeing on `OkVarAtScope ... r`. -/
theorem evalPureInt_agreeOn_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {fnEnv : PureExprEnv} {r : LoopRef} {e₁ e₂ : Env} {expr : Expr}
    (hSafe : ExprSafe (OkVarAtScope spec sched san r) expr)
    (hAg : ∀ v, OkVarAtScope spec sched san r v → e₁ v = e₂ v) :
    evalPureInt fnEnv e₁ expr = evalPureInt fnEnv e₂ expr := by
  unfold evalPureInt
  rw [evalPureExpr_agreeOn fnEnv expr (fun v hm => hAg v (hSafe.2.2 v hm))]

/-- Helper: `evalPureInterval` agrees on environments agreeing on `OkVarAtScope ... r`. -/
theorem evalPureInterval_agreeOn_scope {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {fnEnv : PureExprEnv} {r : LoopRef} {e₁ e₂ : Env} {iv : IntervalExpr}
    (hSafe : IntervalSafe (OkVarAtScope spec sched san r) iv)
    (hAg : ∀ v, OkVarAtScope spec sched san r v → e₁ v = e₂ v) :
    evalPureInterval fnEnv e₁ iv = evalPureInterval fnEnv e₂ iv :=
  evalPureInterval_agreeOn (fnEnv := fnEnv)
    ⟨fun e he => exprSafe_mono (fun v hv => hAg v hv) (hSafe.1 e he),
     fun e he => exprSafe_mono (fun v hv => hAg v hv) (hSafe.2 e he)⟩

/-- Helper: every check emitted by `emitExtCopyCoverChecks` is `.check c` with `isPureExpr c = true`. -/
theorem emitExtCopyCoverChecks_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {rtEnv : RuntimeOpEnv} {rootEnv sanEnv env : Env}
    {inBufs outBufs : List BufferVal} {body : Stmt} {st st' : RuntimeState}
    (hSan : ap.sanitizer.EnvSoundAt rtEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
    (hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib)
    (hOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob)
    (hOutRank : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
      spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob →
      ob.rank = b.dims.length)
    (hEval : EvalStmt rtEnv env st (emitExtCopyCoverChecks ap body) (.ok st')) :
    RootChecksOk ap rtEnv.exprFns sanEnv inBufs outBufs ∧
    EvalStmt rtEnv env st body (.ok st') := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  -- Extract the exact checks list from `emitExtCopyCoverChecks`.
  let perFunc (sf : SanitizedFunc) : List Stmt :=
    match sf.orig.kind, sf.orig.outputs with
    | .copy _ false, [o] =>
      if o.buffer ∈ ap.spec.outputs then
        let obRoot := (ap.scopeBoundsAt 0 o.buffer).getD []
        let coverChecks : List Stmt :=
          match sf.extCover? with
          | some .direct | none => []
          | some (.stackDim d sliceExprs) =>
            match obRoot[d]? with
            | some ⟨some L, some R⟩ =>
              let ivs := sliceExprs.map fun e => (e, e)
              [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ivs))]
            | _ => []
          | some (.concatDim d ranges) =>
            match obRoot[d]? with
            | some ⟨some L, some R⟩ =>
              [.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ranges))]
            | _ => []
        let srcChecks : List Stmt := sf.inputs.flatMap fun sinp =>
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
          if sinp.orig.buffer ∈ ap.spec.inputs then
            let v := sinp.orig.buffer
            [.check (.or (boxIsEmptyExpr rawIn)
              (.and (.ne (.bufferAt v []) (.const 0)) (boxCoveredByExtBufExpr v rawIn)))]
          else
            match ap.spec.findBuffer? sinp.orig.buffer with
            | some b =>
              match b.constant with
              | some cb =>
                [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))]
              | none => []
            | none => []
        coverChecks ++ srcChecks
      else []
    | .copy _ true, [o] =>
      match sf.inputs with
      | [srcInp, _] =>
        if srcInp.orig.buffer ∈ ap.spec.inputs then
          let obRoot := (ap.scopeBoundsAt 0 o.buffer).getD []
          let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot]
          [.check (.or (boxIsEmptyExpr rawIn) (.ne (.bufferAt srcInp.orig.buffer []) (.const 0)))]
        else []
      | _ => []
    | .call _ _ _, _ =>
      match sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) with
      | none => []
      | some outBoxes =>
        sf.inputs.flatMap fun sinp =>
          match ap.spec.findBuffer? sinp.orig.buffer with
          | some b =>
            match b.constant with
            | some cb =>
              let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
              [.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn))]
            | none => []
          | none => []
    | _, _ => []
  let checks : List Stmt := ap.sanFuncs.flatMap perFunc
  -- Helper: purity of `finiteIntervalCoverCheck`.
  have hPureFIC : ∀ (L R : Expr) (ivs : List (Expr × Expr)),
      isPureExpr L = true → isPureExpr R = true →
      (∀ p ∈ ivs, isPureExpr p.1 = true ∧ isPureExpr p.2 = true) →
      isPureExpr (finiteIntervalCoverCheck L R ivs) = true := by
    intro L R ivs hpL hpR hpIvs
    have hpPt : ∀ e, isPureExpr e = true → isPureExpr (pointCoveredByIntervalsExpr e ivs) = true := by
      intro e hpe; unfold pointCoveredByIntervalsExpr; apply isPureExpr_exprAny
      intro x hx; obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
      simp [Expr.and, Expr.le, isPureExpr, (hpIvs p hp).1, (hpIvs p hp).2, hpe]
    unfold finiteIntervalCoverCheck
    simp only [Expr.or, Expr.and, Expr.lt, isPureExpr, Bool.and_eq_true, hpR, hpL, true_and, and_true]
    refine ⟨hpPt L hpL, isPureExpr_exprAll fun e he => ?_⟩
    obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp he
    have hpb := (hpIvs (a, b) hab).2
    simp only [Expr.le, isPureExpr, Bool.and_eq_true, hpR, hpL, hpb, true_and, and_true]
    exact hpPt (.add b (.const 1)) (by simp [Expr.add, isPureExpr, hpb])
  -- Helper: safety of `obRoot` for an output `o` of `sf`.
  have hObSafe : ∀ sf ∈ ap.sanFuncs, ∀ o ∈ sf.orig.outputs, ∀ obRoot,
      ap.scopeBoundsAt 0 o.buffer = some obRoot →
      BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) obRoot := by
    intro sf hsf o ho obRoot hOb
    have hfMem := (ha.sanFuncs_props sf hsf).1
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨box, hbox, _, hSafe, _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
    rw [hboMem.2, hOb, Option.some.injEq] at hbox; subst hbox; exact hSafe
  -- Helper: safety of `extCover?` expressions.
  have hStackSafe : ∀ sf ∈ ap.sanFuncs, ∀ copyOp o d sliceExprs,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ spec.outputs → sf.extCover? = some (.stackDim d sliceExprs) →
      ∀ e ∈ sliceExprs, ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) e := by
    intro sf hsf copyOp o d sliceExprs hk ho hOut hCov e he
    have hfMem := (ha.sanFuncs_props sf hsf).1
    obtain ⟨db, hfdb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
    obtain ⟨_, cov, hCovEq, hCls⟩ := (ha.sanFuncs_props sf hsf).2.2.2.2 copyOp false hk |>.2.2 rfl o db ho hOut hfdb
    rw [hCov, Option.some.injEq] at hCovEq; subst hCovEq
    obtain ⟨_, hLenS, hAllS⟩ := classifyExtOutputCopy_spec hCls
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem he
    have hkI : k < sf.inputs.length := by simp at hLenS; omega
    obtain ⟨_, _, hExt⟩ := hAllS k (sf.inputs[k].toFuncInput) e
      (by simp [List.getElem?_eq_getElem hkI]) (by rw [List.getElem?_eq_getElem hk, hgk])
    obtain ⟨_, hSlD, _⟩ := extractSingleSlice_spec hExt
    have hOrigLen := (ha.sanFuncs_props sf hsf).2.1
    have hkO : k < sf.orig.inputs.length := by omega
    obtain ⟨_, _, _, _, _, _, _, _, hSlSafe, _⟩ :=
      (ha.sanFuncs_props sf hsf).2.2.1 k sf.inputs[k] sf.orig.inputs[k]
        (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem hkO)
    have hPureE : isPureExpr e = true := by
      have hAux : ∀ (xs : List (Option Expr)), isPureExprOptList xs = true →
          ∀ (idx : Nat), xs[idx]? = some (some e) → isPureExpr e = true := by
        intro xs; induction xs with
        | nil => intro _ _ h; simp at h
        | cons x rest ih =>
          intro hp idx hget
          cases idx with
          | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp only [isPureExprOptList, Bool.and_eq_true] at hp; exact hp.1
          | succ idx' =>
            simp only [List.getElem?_cons_succ] at hget
            cases x with
            | none => exact ih hp idx' hget
            | some _ => simp only [isPureExprOptList, Bool.and_eq_true] at hp; exact ih hp.2 idx' hget
      exact hAux _ hSlSafe.1 d hSlD
    have hNbE : exprHasNoBufField e = true := by
      have hAux : ∀ (xs : List (Option Expr)), exprHasNoBufFieldOptList xs = true →
          ∀ (idx : Nat), xs[idx]? = some (some e) → exprHasNoBufField e = true := by
        intro xs; induction xs with
        | nil => intro _ _ h; simp at h
        | cons x rest ih =>
          intro hp idx hget
          cases idx with
          | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
            simp only [exprHasNoBufFieldOptList, Bool.and_eq_true] at hp; exact hp.1
          | succ idx' =>
            simp only [List.getElem?_cons_succ] at hget
            cases x with
            | none => exact ih hp idx' hget
            | some _ => simp only [exprHasNoBufFieldOptList, Bool.and_eq_true] at hp; exact ih hp.2 idx' hget
      exact hAux _ hSlSafe.2.1 d hSlD
    refine ⟨hPureE, hNbE, fun v hvM => hSlSafe.2.2 v ?_⟩
    have hAux : ∀ (xs : List (Option Expr)) (idx : Nat),
        xs[idx]? = some (some e) → exprMentionsVarOptList v xs = true := by
      intro xs; induction xs with
      | nil => intro _ h; simp at h
      | cons x rest ih =>
        intro idx hget
        cases idx with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hget; subst hget
          simp [exprMentionsVarOptList, hvM]
        | succ idx' =>
          simp only [List.getElem?_cons_succ] at hget
          cases x with
          | none => exact ih idx' hget
          | some _ => simp [exprMentionsVarOptList, ih idx' hget]
    exact hAux _ d hSlD
  have hConcatSafe : ∀ sf ∈ ap.sanFuncs, ∀ copyOp o d ranges,
      sf.orig.kind = .copy copyOp false → sf.orig.outputs = [o] →
      o.buffer ∈ spec.outputs → sf.extCover? = some (.concatDim d ranges) →
      ∀ p ∈ ranges, ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.1 ∧
                    ExprSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) p.2 := by
    intro sf hsf copyOp o d ranges hk ho hOut hCov p hp
    have hfMem := (ha.sanFuncs_props sf hsf).1
    obtain ⟨db, hfdb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
    obtain ⟨_, cov, hCovEq, hCls⟩ := (ha.sanFuncs_props sf hsf).2.2.2.2 copyOp false hk |>.2.2 rfl o db ho hOut hfdb
    rw [hCov, Option.some.injEq] at hCovEq; subst hCovEq
    obtain ⟨_, hLenR, _, _, hAllR⟩ := classifyExtOutputCopy_spec hCls
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
    have hkI : k < sf.inputs.length := by simp at hLenR; omega
    obtain ⟨_, hExt, _⟩ := hAllR k (sf.inputs[k].toFuncInput) p
      (by simp [List.getElem?_eq_getElem hkI]) (by rw [List.getElem?_eq_getElem hk, hgk])
    obtain ⟨_, hCropD, _⟩ := extractSingleCrop_spec hExt
    have hOrigLen := (ha.sanFuncs_props sf hsf).2.1
    have hkO : k < sf.orig.inputs.length := by omega
    obtain ⟨_, _, _, _, _, _, _, hOutCropSafe, _⟩ :=
      (ha.sanFuncs_props sf hsf).2.2.1 k sf.inputs[k] sf.orig.inputs[k]
        (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem hkO)
    have hIvS := hOutCropSafe ⟨some p.1, some p.2⟩ (List.mem_of_getElem? hCropD)
    exact ⟨hIvS.1 p.1 rfl, hIvS.2 p.2 rfl⟩
  -- Every check in `checks` is `.check c` with `isPureExpr c = true`.
  have hChecksPure : ∀ s ∈ checks, ∃ c, s = .check c ∧ isPureExpr c = true := by
    intro s hs
    obtain ⟨sf, hsf, hsF⟩ := List.mem_flatMap.mp hs
    dsimp only [perFunc] at hsF
    cases hk : sf.orig.kind with
    | copy copyOp isPadded =>
      rw [hk] at hsF
      cases ho : sf.orig.outputs with
      | nil => simp [ho] at hsF
      | cons o orest =>
        cases orest with
        | cons _ _ => simp [ho] at hsF
        | nil =>
          rw [ho] at hsF
          cases isPadded with
          | false =>
            by_cases hOut : o.buffer ∈ ap.spec.outputs
            · simp only [hOut, ↓reduceIte, List.mem_append] at hsF
              have hOutS : o.buffer ∈ spec.outputs := hSpec ▸ hOut
              obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).1 o (by simp [ho])
              have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
              obtain ⟨obRoot, hOb, _, hObS, _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
              have hOb' : ap.scopeBoundsAt 0 o.buffer = some obRoot := hboMem.2 ▸ hOb
              have hObSafeT : BoxSafe (fun _ => True) obRoot := boxSafe_true_of_scope hObS
              rcases hsF with hCovMem | hSrcMem
              · simp only [hOb', Option.getD_some] at hCovMem
                cases hCov : sf.extCover? with
                | none => simp [hCov] at hCovMem
                | some cov =>
                  rw [hCov] at hCovMem
                  cases cov with
                  | direct => simp at hCovMem
                  | stackDim d sliceExprs =>
                    cases hget : obRoot[d]? with
                    | none => simp [hget] at hCovMem
                    | some iv =>
                      rcases iv with ⟨mL, mR⟩
                      cases mL with
                      | none => simp [hget] at hCovMem
                      | some L =>
                        cases mR with
                        | none => simp [hget] at hCovMem
                        | some R =>
                          simp only [hget, List.mem_singleton] at hCovMem
                          have hIvS := hObS ⟨some L, some R⟩ (List.mem_of_getElem? hget)
                          refine ⟨_, hCovMem, ?_⟩
                          simp only [Expr.or, isPureExpr, Bool.and_eq_true]
                          refine ⟨isPureExpr_boxIsEmptyExpr hObSafeT,
                            hPureFIC L R _ (hIvS.1 L rfl).1 (hIvS.2 R rfl).1 fun p hp => ?_⟩
                          obtain ⟨e, he, rfl⟩ := List.mem_map.mp hp
                          have heS := hStackSafe sf hsf copyOp o d sliceExprs hk ho hOutS hCov e he
                          exact ⟨heS.1, heS.1⟩
                  | concatDim d ranges =>
                    cases hget : obRoot[d]? with
                    | none => simp [hget] at hCovMem
                    | some iv =>
                      rcases iv with ⟨mL, mR⟩
                      cases mL with
                      | none => simp [hget] at hCovMem
                      | some L =>
                        cases mR with
                        | none => simp [hget] at hCovMem
                        | some R =>
                          simp only [hget, List.mem_singleton] at hCovMem
                          have hIvS := hObS ⟨some L, some R⟩ (List.mem_of_getElem? hget)
                          refine ⟨_, hCovMem, ?_⟩
                          simp only [Expr.or, isPureExpr, Bool.and_eq_true]
                          refine ⟨isPureExpr_boxIsEmptyExpr hObSafeT,
                            hPureFIC L R ranges (hIvS.1 L rfl).1 (hIvS.2 R rfl).1 fun p hp => ?_⟩
                          have hpS := hConcatSafe sf hsf copyOp o d ranges hk ho hOutS hCov p hp
                          exact ⟨hpS.1.1, hpS.2.1⟩
              · obtain ⟨sinp, hsinp, hsm⟩ := List.mem_flatMap.mp hSrcMem
                simp only [hOb', Option.getD_some] at hsm
                have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha h0Lt hsf hsinp (outBoxes := [obRoot])
                  (fun ob hob => by simp at hob; subst hob; exact hObS))
                by_cases hIn : sinp.orig.buffer ∈ ap.spec.inputs
                · simp only [hIn, ↓reduceIte, List.mem_singleton] at hsm
                  refine ⟨_, hsm, ?_⟩
                  simp [Expr.or, Expr.and, Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList,
                    isPureExpr_boxIsEmptyExpr hRawS, isPureExpr_boxCoveredByExtBufExpr _ hRawS]
                · simp only [hIn, ↓reduceIte] at hsm
                  cases hfb : ap.spec.findBuffer? sinp.orig.buffer with
                  | none => simp [hfb] at hsm
                  | some b =>
                    rw [hfb] at hsm
                    cases hcb : b.constant with
                    | none => simp [hcb] at hsm
                    | some cb =>
                      simp only [hcb, List.mem_singleton] at hsm
                      refine ⟨_, hsm, ?_⟩
                      simp [Expr.or, isPureExpr, isPureExpr_boxIsEmptyExpr hRawS,
                        isPureExpr_boxCoveredByConstBufExpr cb hRawS]
            · simp [hOut] at hsF
          | true =>
            cases hInps : sf.inputs with
            | nil => simp [hInps] at hsF
            | cons srcInp restI =>
              cases restI with
              | nil => simp [hInps] at hsF
              | cons padInp restI2 =>
                cases restI2 with
                | cons _ _ => simp [hInps] at hsF
                | nil =>
                  rw [hInps] at hsF
                  by_cases hIn : srcInp.orig.buffer ∈ ap.spec.inputs
                  · simp only [hIn, ↓reduceIte, List.mem_singleton] at hsF
                    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).1 o (by simp [ho])
                    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
                    obtain ⟨obRoot, hOb, _, hObS, _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
                    have hOb' : ap.scopeBoundsAt 0 o.buffer = some obRoot := hboMem.2 ▸ hOb
                    simp only [hOb', Option.getD_some] at hsF
                    have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha h0Lt hsf (sinp := srcInp) (outBoxes := [obRoot])
                      (by simp [hInps]) (fun ob hob => by simp at hob; subst hob; exact hObS))
                    refine ⟨_, hsF, ?_⟩
                    simp [Expr.or, Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList,
                      isPureExpr_boxIsEmptyExpr hRawS]
                  · simp [hIn] at hsF
    | call opId origS attrs =>
      rw [hk] at hsF
      cases hOB : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) with
      | none => simp [hOB] at hsF
      | some outBoxes =>
        rw [hOB] at hsF
        obtain ⟨sinp, hsinp, hsm⟩ := List.mem_flatMap.mp hsF
        cases hfb : ap.spec.findBuffer? sinp.orig.buffer with
        | none => simp [hfb] at hsm
        | some b =>
          rw [hfb] at hsm
          cases hcb : b.constant with
          | none => simp [hcb] at hsm
          | some cb =>
            simp only [hcb, List.mem_singleton] at hsm
            have hOBSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) ob := by
              intro ob hob
              obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hob
              have hLenOB : sf.orig.outputs.length = outBoxes.length := by
                have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
                    xs.mapM g = some ys → xs.length = ys.length := by
                  intro α β g xs; induction xs with
                  | nil => intro ys h; simp [List.mapM_nil, pure] at h; subst h; rfl
                  | cons x xr ih =>
                    intro ys h; simp only [List.mapM_cons, bind, Option.bind, pure] at h
                    cases hx : g x with | none => simp [hx] at h | some y =>
                    simp only [hx] at h
                    cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
                    simp only [hxr, Option.some.injEq] at h; subst h; simp [ih hxr]
                exact hAux hOB
              have hkO : k < sf.orig.outputs.length := by omega
              have hGetOB : ap.scopeBoundsAt 0 sf.orig.outputs[k].buffer = some ob := by
                have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
                    xs.mapM g = some ys → ∀ (i : Nat) (x : α) (y : β), xs[i]? = some x → ys[i]? = some y → g x = some y := by
                  intro α β g xs; induction xs with
                  | nil => intro ys _ _ _ _ h; simp at h
                  | cons x xr ih =>
                    intro ys h i a b ha' hb'
                    simp only [List.mapM_cons, bind, Option.bind, pure] at h
                    cases hx : g x with | none => simp [hx] at h | some y =>
                    simp only [hx] at h
                    cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
                    simp only [hxr, Option.some.injEq] at h; subst h
                    cases i with
                    | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
                    | succ i' => exact ih hxr i' a b (by simpa using ha') (by simpa using hb')
                exact hAux hOB k _ ob (List.getElem?_eq_getElem hkO) (by rw [List.getElem?_eq_getElem hk', hgk])
              exact hObSafe sf hsf _ (List.getElem_mem hkO) ob hGetOB
            have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha h0Lt hsf hsinp hOBSafe)
            refine ⟨_, hsm, ?_⟩
            simp [Expr.or, isPureExpr, isPureExpr_boxIsEmptyExpr hRawS,
              isPureExpr_boxCoveredByConstBufExpr cb hRawS]
  -- Extract `hAllChecks` and `hBody` from `hEval`.
  have hSplitEval : (∀ c, Stmt.check c ∈ checks →
      ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st c = .ok (v, st) ∧ v.isTruthy = true) ∧
      EvalStmt rtEnv env st body (.ok st') := by
    unfold emitExtCopyCoverChecks at hEval
    change EvalStmt rtEnv env st (if checks.isEmpty then body else Stmt.mkBlock (checks ++ [body])) (.ok st') at hEval
    by_cases hEmp : checks.isEmpty = true
    · simp only [hEmp, ↓reduceIte] at hEval
      have hNil : checks = [] := List.isEmpty_iff.mp hEmp
      exact ⟨fun _ hc => by simp [hNil] at hc, hEval⟩
    · simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hEval
      obtain ⟨st₁, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
      obtain ⟨hst₁, hAll⟩ := evalStmts_checks_sound hChecksPure hChks
      subst st₁
      exact ⟨hAll, hBody⟩
  obtain ⟨hAllChecks, hBody⟩ := hSplitEval
  -- Helper: evaluate `boxIsEmptyExpr` on external output `obRoot` → `false` when `ob.isEmpty = false`.
  have hExtOutEval : ∀ sf ∈ ap.sanFuncs, ∀ o ∈ sf.orig.outputs,
      o.buffer ∈ spec.outputs → ∀ obRoot, ap.scopeBoundsAt 0 o.buffer = some obRoot →
      ∀ (j : Nat) (ob : BufferVal), spec.outputs[j]? = some o.buffer → outBufs[j]? = some ob →
        ob.isEmpty = false →
        (∀ d < ob.rank, ∃ iv, obRoot[d]? = some iv ∧
          evalPureInterval rtEnv.exprFns env iv = .ok (some (ob.dim d).min, some (ob.dim d).max)) ∧
        ∀ v, evalExpr rtEnv.exprFns (fun _ => true) env st (boxIsEmptyExpr obRoot) = .ok (v, st) →
          v.isTruthy = false := by
    intro sf hsf o ho hOut obRoot hOb j ob hj hob hNE
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).1 o ho
    obtain ⟨box, hbox, hEvalOut⟩ := ha.rootBounds_extOut o.buffer hOut bo hfbo
    rw [hOb, Option.some.injEq] at hbox; subst box
    have hObS := hObSafe sf hsf o ho obRoot hOb
    have hRank := hOutRank j o.buffer bo ob hj hfbo hob
    have hEvSan : evalPureBox rtEnv.exprFns sanEnv obRoot =
        .ok ((List.range bo.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max)) :=
      hEvalOut hSan (hOutLk j o.buffer ob hj hob)
    have hEvEnv : evalPureBox rtEnv.exprFns env obRoot =
        .ok ((List.range bo.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max)) := by
      rw [evalPureBox_agreeOn_scope hObS hAg0]; exact hEvSan
    have hDims := (bufferVal_isEmpty_false_iff ob).mp hNE
    obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvEnv
    have hLenR : obRoot.length = bo.dims.length := by simpa using hLenE.symm
    refine ⟨fun d hd => ?_, fun v hvEv => ?_⟩
    · have hd' : d < obRoot.length := by omega
      obtain ⟨oi, hGetE, hEvIv⟩ := hMapE d obRoot[d] (List.getElem?_eq_getElem hd')
      have hGetR : ((List.range bo.dims.length).map fun k => (some (ob.dim k).min, some (ob.dim k).max))[d]? =
          some (some (ob.dim d).min, some (ob.dim d).max) := by
        rw [List.getElem?_map, List.getElem?_range (by omega)]; rfl
      rw [hGetR, Option.some.injEq] at hGetE; subst oi
      exact ⟨obRoot[d], List.getElem?_eq_getElem hd', hEvIv⟩
    · obtain ⟨b, hbEv, hbIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st)
        (boxSafe_true_of_scope hObS) hEvEnv
      rw [hbEv, Except.ok.injEq, Prod.mk.injEq] at hvEv
      rw [← hvEv.1, evalExpr_ofBool_truthy]
      cases hb : b with
      | false => rfl
      | true =>
        obtain ⟨d, lo, hi, hGetE, hlt⟩ := hbIff.mp hb
        rw [List.getElem?_map] at hGetE
        cases hRg : (List.range bo.dims.length)[d]? with
        | none => simp [hRg] at hGetE
        | some k =>
          have hdB : d < bo.dims.length := by
            have := (List.getElem?_eq_some_iff.mp hRg).1; simpa using this
          rw [List.getElem?_range hdB, Option.some.injEq] at hRg; subst k
          simp only [List.getElem?_range hdB, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hGetE
          rcases hGetE with ⟨rfl, rfl⟩
          have := hDims d (by omega); omega
  -- Helper: discharge `rawIn` check disjunction (empty ∨ covered).
  refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, hBody⟩
  · -- extCopy_stack
    intro sf hsf copyOp o d sliceExprs hk ho hOut hCov obRoot L R hOb hGetD j ob hj hob hNE
    have hOutS : o.buffer ∈ spec.outputs := hSpec ▸ hOut
    have hMem : Stmt.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R (sliceExprs.map fun e => (e, e)))) ∈ checks := by
      rw [List.mem_flatMap]; refine ⟨sf, hsf, ?_⟩
      dsimp only [perFunc]
      simp [hk, ho, hOut, hOb, hCov, hGetD]
    obtain ⟨v, hvEv, htr⟩ := hAllChecks _ hMem
    have hObS := hObSafe sf hsf o (by simp [ho]) obRoot hOb
    have hIvS := hObS ⟨some L, some R⟩ (List.mem_of_getElem? hGetD)
    have hSlSafe : ∀ p ∈ sliceExprs.map fun e => (e, e), isPureExpr p.1 = true ∧ isPureExpr p.2 = true := by
      intro p hp; obtain ⟨e, he, rfl⟩ := List.mem_map.mp hp
      have heS := hStackSafe sf hsf copyOp o d sliceExprs hk ho hOutS hCov e he
      exact ⟨heS.1, heS.1⟩
    obtain ⟨_, vEmp, vCov, hEmp, hCovEv, hDisj⟩ := evalExpr_or_truthy_inv
      (isPureExpr_boxIsEmptyExpr (boxSafe_true_of_scope hObS))
      (hPureFIC L R _ (hIvS.1 L rfl).1 (hIvS.2 R rfl).1 hSlSafe) hvEv htr
    obtain ⟨hDimsEv, hEmpFalse⟩ := hExtOutEval sf hsf o (by simp [ho]) hOutS obRoot hOb j ob (hSpec ▸ hj) hob hNE
    have hEmpF := hEmpFalse vEmp hEmp
    have htrCov : vCov.isTruthy = true := by
      rcases hDisj with h1 | h2
      · simp [hEmpF] at h1
      · exact h2
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).1 o (by simp [ho])
    have hRank := hOutRank j o.buffer bo ob (hSpec ▸ hj) hfbo hob
    have hdLt : d < ob.rank := by
      have hLen := (ha.scopeBounds_complete 0 h0Lt bo ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo).1)
      obtain ⟨box', hbox', hlen', _⟩ := hLen
      rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo).2, hOb, Option.some.injEq] at hbox'
      subst box'; have := (List.getElem?_eq_some_iff.mp hGetD).1; omega
    obtain ⟨iv', hGetD', hEvD'⟩ := hDimsEv d hdLt
    rw [hGetD, Option.some.injEq] at hGetD'; subst iv'
    obtain ⟨hPL, hPR⟩ := (evalPureInterval_iff rtEnv.exprFns env ⟨some L, some R⟩ _ _).mp hEvD'
    dsimp only [OptEndpointEval] at hPL hPR
    have hLEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.1 L rfl).1 hPL
    have hREv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.2 R rfl).1 hPR
    obtain ⟨_, evalIvs, hLenI, hEvI, hCovPts⟩ :=
      evalExpr_finiteIntervalCoverCheck_truthy_inv (hIvS.1 L rfl).1 (hIvS.2 R rfl).1
        hLEv hREv hSlSafe hCovEv htrCov
    refine ⟨evalIvs.map Prod.fst, by simp [← hLenI], fun i e val hi hval => ?_, fun x hx1 hx2 => ?_⟩
    · have hiLt : i < evalIvs.length := by
        have := (List.getElem?_eq_some_iff.mp hval).1; simpa using this
      have hGetP : (sliceExprs.map fun e => (e, e))[i]? = some (e, e) := by rw [List.getElem?_map, hi]; rfl
      have hGetQ : evalIvs[i]? = some evalIvs[i] := List.getElem?_eq_getElem hiLt
      have hValEq : evalIvs[i].1 = val := by
        rw [List.getElem?_map, hGetQ] at hval; simp at hval; exact hval
      have heS := hStackSafe sf hsf copyOp o d sliceExprs hk ho hOutS hCov e (List.mem_of_getElem? hi)
      rw [← evalPureInt_agreeOn_scope heS hAg0, ← hValEq]
      exact (hEvI i (e, e) evalIvs[i] hGetP hGetQ).1
    · obtain ⟨q, hqMem, hq1, hq2⟩ := hCovPts x hx1 hx2
      obtain ⟨k, hkI, hgk⟩ := List.getElem_of_mem hqMem
      have hkS : k < sliceExprs.length := by simp at hLenI; omega
      have hGetP : (sliceExprs.map fun e => (e, e))[k]? = some (sliceExprs[k], sliceExprs[k]) := by
        rw [List.getElem?_map, List.getElem?_eq_getElem hkS]; rfl
      obtain ⟨h1, h2⟩ := hEvI k _ q hGetP (by rw [List.getElem?_eq_getElem hkI, hgk])
      rw [h1, Except.ok.injEq] at h2
      have hxeq : q.1 = x := by omega
      rw [← hxeq]; exact List.mem_map.mpr ⟨q, hqMem, rfl⟩
  · -- extCopy_concat
    intro sf hsf copyOp o d ranges hk ho hOut hCov obRoot L R hOb hGetD j ob hj hob hNE
    have hOutS : o.buffer ∈ spec.outputs := hSpec ▸ hOut
    have hMem : Stmt.check (.or (boxIsEmptyExpr obRoot) (finiteIntervalCoverCheck L R ranges)) ∈ checks := by
      rw [List.mem_flatMap]; refine ⟨sf, hsf, ?_⟩
      dsimp only [perFunc]
      simp [hk, ho, hOut, hOb, hCov, hGetD]
    obtain ⟨v, hvEv, htr⟩ := hAllChecks _ hMem
    have hObS := hObSafe sf hsf o (by simp [ho]) obRoot hOb
    have hIvS := hObS ⟨some L, some R⟩ (List.mem_of_getElem? hGetD)
    have hRgSafe : ∀ p ∈ ranges, isPureExpr p.1 = true ∧ isPureExpr p.2 = true := fun p hp =>
      let h := hConcatSafe sf hsf copyOp o d ranges hk ho hOutS hCov p hp; ⟨h.1.1, h.2.1⟩
    obtain ⟨_, vEmp, vCov, hEmp, hCovEv, hDisj⟩ := evalExpr_or_truthy_inv
      (isPureExpr_boxIsEmptyExpr (boxSafe_true_of_scope hObS))
      (hPureFIC L R ranges (hIvS.1 L rfl).1 (hIvS.2 R rfl).1 hRgSafe) hvEv htr
    obtain ⟨hDimsEv, hEmpFalse⟩ := hExtOutEval sf hsf o (by simp [ho]) hOutS obRoot hOb j ob (hSpec ▸ hj) hob hNE
    have hEmpF := hEmpFalse vEmp hEmp
    have htrCov : vCov.isTruthy = true := by
      rcases hDisj with h1 | h2
      · simp [hEmpF] at h1
      · exact h2
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hsf).1 o (by simp [ho])
    have hRank := hOutRank j o.buffer bo ob (hSpec ▸ hj) hfbo hob
    have hdLt : d < ob.rank := by
      obtain ⟨box', hbox', hlen', _⟩ := ha.scopeBounds_complete 0 h0Lt bo ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo).1
      rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo).2, hOb, Option.some.injEq] at hbox'
      subst box'; have := (List.getElem?_eq_some_iff.mp hGetD).1; omega
    obtain ⟨iv', hGetD', hEvD'⟩ := hDimsEv d hdLt
    rw [hGetD, Option.some.injEq] at hGetD'; subst iv'
    obtain ⟨hPL, hPR⟩ := (evalPureInterval_iff rtEnv.exprFns env ⟨some L, some R⟩ _ _).mp hEvD'
    dsimp only [OptEndpointEval] at hPL hPR
    have hLEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.1 L rfl).1 hPL
    have hREv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.2 R rfl).1 hPR
    obtain ⟨_, evalIvs, hLenI, hEvI, hCovPts⟩ :=
      evalExpr_finiteIntervalCoverCheck_truthy_inv (hIvS.1 L rfl).1 (hIvS.2 R rfl).1
        hLEv hREv hRgSafe hCovEv htrCov
    refine ⟨evalIvs, hLenI, fun i p q hp hq => ?_, hCovPts⟩
    have hpS := hConcatSafe sf hsf copyOp o d ranges hk ho hOutS hCov p (List.mem_of_getElem? hp)
    rw [← evalPureInt_agreeOn_scope hpS.1 hAg0, ← evalPureInt_agreeOn_scope hpS.2 hAg0]
    exact hEvI i p q hp hq
  · -- extCopy_srcExt
    intro sf hsf copyOp o obRoot hk ho hOut hOb sinp hsinp i ib hi hib
    have hInMem : sinp.orig.buffer ∈ ap.spec.inputs := List.mem_of_getElem? hi
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
    have hMem : Stmt.check (.or (boxIsEmptyExpr rawIn)
        (.and (.ne (.bufferAt sinp.orig.buffer []) (.const 0)) (boxCoveredByExtBufExpr sinp.orig.buffer rawIn))) ∈ checks := by
      rw [List.mem_flatMap]; refine ⟨sf, hsf, ?_⟩
      dsimp only [perFunc]
      simp only [hk, ho, hOut, ↓reduceIte, hOb, Option.getD_some, List.mem_append]
      right; rw [List.mem_flatMap]; refine ⟨sinp, hsinp, ?_⟩
      simp [hInMem, rawIn]
    obtain ⟨v, hvEv, htr⟩ := hAllChecks _ hMem
    have hObS := hObSafe sf hsf o (by simp [ho]) obRoot hOb
    have hRawS := computeInputBounds_safe_scope ha h0Lt hsf hsinp (outBoxes := [obRoot]) (fun ob hob => by simp at hob; subst hob; exact hObS)
    have hRawST := boxSafe_true_of_scope hRawS
    have hRawBnd : isBoundedBox rawIn = true := by
      have hfMem := (ha.sanFuncs_props sf hsf).1
      obtain ⟨inBuf, hfin, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig
        (by
          obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hsinp
          have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
          have hEq := ((ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
            (by rw [List.getElem?_eq_getElem hk', hgk]) (List.getElem?_eq_getElem hkO)).1
          rw [hEq]; exact List.getElem_mem hkO)
      have hMapOB : sf.orig.outputs.mapM (fun o' => ap.scopeBoundsAt 0 o'.buffer) = some [obRoot] := by
        simp [ho, hOb, bind, Option.bind, pure]
      exact ((ha.rootBounds_covers_inputs sf hsf [obRoot] hMapOB).1 sinp hsinp inBuf hfin).2
        copyOp o hk ho (hSpec ▸ hOut) |>.2
    obtain ⟨_, vEmp, vCov, hEmp, hCovEv, hDisj⟩ := evalExpr_or_truthy_inv
      (isPureExpr_boxIsEmptyExpr hRawST)
      (by
        simp only [Expr.and, isPureExpr, Bool.and_eq_true]
        exact ⟨rfl, isPureExpr_boxCoveredByExtBufExpr sinp.orig.buffer hRawST⟩) hvEv htr
    rcases hDisj with htEmp | htCov
    · left
      obtain ⟨_, d, iv, lo, hi, hget, hEvIv, hlt⟩ := evalExpr_boxIsEmptyExpr_truthy_inv hRawST hEmp htEmp
      rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
      exact ⟨d, iv, lo, hi, hget, hEvIv, hlt⟩
    · right
      obtain ⟨_, vNN, vBox, hNN, hBox, htNN, htBox⟩ := evalExpr_and_truthy_inv
        (by simp [Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList])
        (isPureExpr_boxCoveredByExtBufExpr _ hRawST) hCovEv htCov
      have hLk := hInLk i sinp.orig.buffer ib (hSpec ▸ hi) hib
      have hNN' := evalExpr_bufferAt_ne_zero (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hLk
      rw [hNN', Except.ok.injEq, Prod.mk.injEq] at hNN
      have hNotNull : ib.isNull = false := by
        rw [← hNN.1, evalExpr_ofBool_truthy] at htNN; cases hb : ib.isNull <;> simp_all
      obtain ⟨_, hCovAll⟩ := evalExpr_boxCoveredByExtBufExpr_truthy_inv hLk hRawST hRawBnd hBox htBox
      refine ⟨hNotNull, fun d iv hget => ?_⟩
      rcases hCovAll d iv hget with hStr0 | ⟨lo, hi, hEvIv, h1, h2⟩
      · exact Or.inl hStr0
      · rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
        exact Or.inr ⟨lo, hi, hEvIv, h1, h2⟩
  · -- extCopy_srcConst
    intro sf hsf copyOp o obRoot hk ho hOut hOb sinp hsinp b cb hfb hcb
    have hNotIn : sinp.orig.buffer ∉ ap.spec.inputs := by
      intro hIn
      obtain ⟨b', hfb', hnc', _⟩ := hv.inputs_valid sinp.orig.buffer (hSpec ▸ hIn)
      rw [hSpec] at hfb
      rw [hfb, Option.some.injEq] at hfb'; subst b'; simp [hcb] at hnc'
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]
    have hMem : Stmt.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn)) ∈ checks := by
      rw [List.mem_flatMap]; refine ⟨sf, hsf, ?_⟩
      dsimp only [perFunc]
      simp only [hk, ho, hOut, ↓reduceIte, hOb, Option.getD_some, List.mem_append]
      right; rw [List.mem_flatMap]; refine ⟨sinp, hsinp, ?_⟩
      simp [hNotIn, hfb, hcb, rawIn]
    obtain ⟨v, hvEv, htr⟩ := hAllChecks _ hMem
    have hObS := hObSafe sf hsf o (by simp [ho]) obRoot hOb
    have hRawS := computeInputBounds_safe_scope ha h0Lt hsf hsinp (outBoxes := [obRoot]) (fun ob hob => by simp at hob; subst hob; exact hObS)
    have hRawST := boxSafe_true_of_scope hRawS
    obtain ⟨_, vEmp, vCov, hEmp, hCovEv, hDisj⟩ := evalExpr_or_truthy_inv
      (isPureExpr_boxIsEmptyExpr hRawST) (isPureExpr_boxCoveredByConstBufExpr cb hRawST) hvEv htr
    rcases hDisj with htEmp | htCov
    · left
      obtain ⟨_, d, iv, lo, hi, hget, hEvIv, hlt⟩ := evalExpr_boxIsEmptyExpr_truthy_inv hRawST hEmp htEmp
      rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
      exact ⟨d, iv, lo, hi, hget, hEvIv, hlt⟩
    · right
      obtain ⟨_, hCovAll⟩ := evalExpr_boxCoveredByConstBufExpr_truthy_inv cb hRawST hCovEv htCov
      intro d iv hget
      rcases hCovAll d iv hget with hStr0 | ⟨lo, hi, hEvIv, h1, h2⟩
      · exact Or.inl hStr0
      · rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
        exact Or.inr ⟨lo, hi, hEvIv, h1, h2⟩
  · -- paddedCopy_srcExt
    intro sf hsf copyOp o obRoot srcInp padInp hk ho hInps hOb i ib hi hib
    have hInMem : srcInp.orig.buffer ∈ ap.spec.inputs := List.mem_of_getElem? hi
    let rawIn := computeInputBounds sf.toFunc srcInp.toFuncInput [obRoot]
    have hMem : Stmt.check (.or (boxIsEmptyExpr rawIn) (.ne (.bufferAt srcInp.orig.buffer []) (.const 0))) ∈ checks := by
      rw [List.mem_flatMap]; refine ⟨sf, hsf, ?_⟩
      dsimp only [perFunc]
      simp [hk, ho, hInps, hInMem, hOb, rawIn]
    obtain ⟨v, hvEv, htr⟩ := hAllChecks _ hMem
    have hObS := hObSafe sf hsf o (by simp [ho]) obRoot hOb
    have hRawS := computeInputBounds_safe_scope ha h0Lt hsf (sinp := srcInp) (outBoxes := [obRoot]) (by simp [hInps])
      (fun ob hob => by simp at hob; subst hob; exact hObS)
    have hRawST := boxSafe_true_of_scope hRawS
    obtain ⟨_, vEmp, vNN, hEmp, hNN, hDisj⟩ := evalExpr_or_truthy_inv
      (isPureExpr_boxIsEmptyExpr hRawST)
      (by simp [Expr.ne, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList]) hvEv htr
    rcases hDisj with htEmp | htNN
    · left
      obtain ⟨_, d, iv, lo, hi, hget, hEvIv, hlt⟩ := evalExpr_boxIsEmptyExpr_truthy_inv hRawST hEmp htEmp
      rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
      exact ⟨d, iv, lo, hi, hget, hEvIv, hlt⟩
    · right
      have hLk := hInLk i srcInp.orig.buffer ib (hSpec ▸ hi) hib
      have hNN' := evalExpr_bufferAt_ne_zero (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hLk
      rw [hNN', Except.ok.injEq, Prod.mk.injEq] at hNN
      rw [← hNN.1, evalExpr_ofBool_truthy] at htNN
      cases hb : ib.isNull <;> simp_all
  · -- call_srcConst
    intro sf hsf opId origS attrs outBoxes hk hOB sinp hsinp b cb hfb hcb
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
    have hMem : Stmt.check (.or (boxIsEmptyExpr rawIn) (boxCoveredByConstBufExpr cb rawIn)) ∈ checks := by
      rw [List.mem_flatMap]; refine ⟨sf, hsf, ?_⟩
      dsimp only [perFunc]
      simp only [hk, hOB]
      rw [List.mem_flatMap]; refine ⟨sinp, hsinp, ?_⟩
      simp [hfb, hcb, rawIn]
    obtain ⟨v, hvEv, htr⟩ := hAllChecks _ hMem
    have hOBSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) ob := by
      intro ob hob
      obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hob
      have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
          xs.mapM g = some ys → xs.length = ys.length ∧
            ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
        intro α β g xs; induction xs with
        | nil => intro ys h; simp [List.mapM_nil, pure] at h; subst h; exact ⟨rfl, fun _ _ _ h => by simp at h⟩
        | cons x xr ih =>
          intro ys h; simp only [List.mapM_cons, bind, Option.bind, pure] at h
          cases hx : g x with | none => simp [hx] at h | some y =>
          simp only [hx] at h
          cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
          simp only [hxr, Option.some.injEq] at h; subst h
          obtain ⟨hlr, hallr⟩ := ih hxr
          refine ⟨by simp [hlr], fun idx a b' ha' hb' => ?_⟩
          cases idx with
          | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
          | succ idx' => exact hallr idx' a b' (by simpa using ha') (by simpa using hb')
      obtain ⟨hLenOB, hAllOB⟩ := hAux hOB
      have hkO : k < sf.orig.outputs.length := by omega
      exact hObSafe sf hsf _ (List.getElem_mem hkO) ob
        (hAllOB k _ ob (List.getElem?_eq_getElem hkO) (by rw [List.getElem?_eq_getElem hk', hgk]))
    have hRawS := computeInputBounds_safe_scope ha h0Lt hsf hsinp hOBSafe
    have hRawST := boxSafe_true_of_scope hRawS
    obtain ⟨_, vEmp, vCov, hEmp, hCovEv, hDisj⟩ := evalExpr_or_truthy_inv
      (isPureExpr_boxIsEmptyExpr hRawST) (isPureExpr_boxCoveredByConstBufExpr cb hRawST) hvEv htr
    rcases hDisj with htEmp | htCov
    · left
      obtain ⟨_, d, iv, lo, hi, hget, hEvIv, hlt⟩ := evalExpr_boxIsEmptyExpr_truthy_inv hRawST hEmp htEmp
      rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
      exact ⟨d, iv, lo, hi, hget, hEvIv, hlt⟩
    · right
      obtain ⟨_, hCovAll⟩ := evalExpr_boxCoveredByConstBufExpr_truthy_inv cb hRawST hCovEv htCov
      intro d iv hget
      rcases hCovAll d iv hget with hStr0 | ⟨lo, hi, hEvIv, h1, h2⟩
      · exact Or.inl hStr0
      · rw [evalPureInterval_agreeOn_scope (hRawS iv (List.mem_of_getElem? hget)) hAg0] at hEvIv
        exact Or.inr ⟨lo, hi, hEvIv, h1, h2⟩

/-- Equivalence between computable `MathBuf.coordInOptBox` and propositional `MathBuf.CoordInOptBox`. -/
theorem coordInOptBox_iff (box : List (Option Int × Option Int)) (c : Coord) :
    MathBuf.coordInOptBox box c = true ↔ MathBuf.CoordInOptBox box c := by
  unfold MathBuf.coordInOptBox MathBuf.CoordInOptBox
  rw [List.all_eq_true]
  constructor
  · intro hAll d lo? hi? hd
    have hdLt : d < box.length := (List.getElem?_eq_some_iff.mp hd).1
    have hMem : ((lo?, hi?), d) ∈ box.zipIdx := by
      rw [List.mem_iff_getElem]
      refine ⟨d, by simp [hdLt], ?_⟩
      rw [List.getElem_zipIdx]
      have hEq : box[d] = (lo?, hi?) := Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hd])
      simp [hEq]
    have hD := hAll ((lo?, hi?), d) hMem
    simp only [Bool.and_eq_true] at hD
    refine ⟨fun lo hlo => ?_, fun hi hhi => ?_⟩
    · rw [hlo] at hD; simpa using hD.1
    · rw [hhi] at hD; simpa using hD.2
  · intro hP p hp
    obtain ⟨d, hd, hgp⟩ := List.getElem_of_mem hp
    have hdLt : d < box.length := by simpa using hd
    rw [List.getElem_zipIdx] at hgp
    rcases p with ⟨⟨lo?, hi?⟩, idx⟩
    simp only [Nat.zero_add, Prod.mk.injEq] at hgp
    rcases hgp with ⟨hEq, rfl⟩
    obtain ⟨hLo, hHi⟩ := hP d lo? hi? (by rw [List.getElem?_eq_getElem hdLt, hEq])
    simp only [Bool.and_eq_true]
    constructor
    · cases lo? with | none => rfl | some lo => simpa using hLo lo rfl
    · cases hi? with | none => rfl | some hi => simpa using hHi hi rfl

/-- Completeness of `emitExtCopyCoverChecks`: under `FunctionalInputsSufficient`, every check
    emitted by `emitExtCopyCoverChecks` evaluates cleanly to `1`. -/
theorem emitExtCopyCoverChecks_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    (hRun : analyzePipeline spec ap.resolved = .ok ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env : Env} {inBufs outBufs : List BufferVal}
    {valMap : Var → Option MathBuf} {outMathBufs : List MathBuf} {reqBox : Var → Box}
    {body : Stmt} {st st' : RuntimeState}
    (hSan : ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hOutMBLen : outMathBufs.length = spec.outputs.length)
    (hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib)
    (hOutLkRoot : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob)
    (hOutRank : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
      spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob →
      ob.rank = b.dims.length)
    (hReq : ReqBoxValid opEnv.exprFns spec rootEnv reqBox)
    (hValMap : ValMapValid opEnv spec rootEnv inBufs st.heap valMap)
    (hOutAgree : ∀ (j : Nat) (v : Var) (ob : BufferVal) (om : MathBuf),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → outMathBufs[j]? = some om →
      ∃ mb, valMap v = some mb ∧ MathBuf.AgreeOnDomain ob.dims mb om)
    (hInCov : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib →
      ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
        BufferCoversOptInterval ib d (some iv.min, some iv.max))
    (hConstCov : ∀ (bExpr : BufferExpr) (cb : ConstBuffer),
      bExpr ∈ spec.buffers → bExpr.constant = some cb →
      ∀ (d : Nat) (iv : Interval), (reqBox bExpr.sym)[d]? = some iv →
        BufferCoversOptInterval (BufferVal.ofConst cb) d (some iv.min, some iv.max))
    (hDef : ∀ (bExpr : BufferExpr), bExpr ∈ spec.buffers →
      ∃ mb, valMap bExpr.sym = some mb ∧
        ∀ c : Coord, Box.ContainsCoord (reqBox bExpr.sym) c →
          mb.ContainsCoord c ∧ (mb.data c).isSome)
    (hOutDef : ∀ (j : Nat) (ob : BufferVal) (om : MathBuf),
      outBufs[j]? = some ob → outMathBufs[j]? = some om →
      ∀ c : Coord, ob.ContainsCoord c → (om.data c).isSome)
    (hCopyPure : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      ∀ inp ∈ f.inputs,
        (∃ b, evalPureBox opEnv.exprFns rootEnv inp.outputCrop = .ok b) ∧
        (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt opEnv.exprFns rootEnv e = .ok v))
    (hBody : EvalStmt rtEnv env st body (.ok st')) :
    EvalStmt rtEnv env st (emitExtCopyCoverChecks ap body) (.ok st') := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have hFnEq : rtEnv.exprFns = opEnv.exprFns := hRef.exprFns_eq
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  have hExtOutBufs : ∀ v ∈ spec.outputs, ∃ ob, rootEnv.lookupBuf v = some ob := by
    intro v hvOut
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
    exact ⟨outBufs[j]'(by omega), hOutLkRoot j v _ (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem (by omega))⟩
  have hMono := analyze_mono_reqBox hv hRun hSan hExtOutBufs hReq
  have hRawMono := hMono.2.2.1
  -- Helper: evaluate `rawIn` cleanly and relate it to `reqBox sinp.orig.buffer`.
  have hRawEvalSub : ∀ sf ∈ ap.sanFuncs, ∀ outBoxes,
      sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) = some outBoxes →
      ∀ sinp ∈ sf.inputs,
        let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
        ∃ eRaw, evalPureBox opEnv.exprFns env rawIn = .ok eRaw ∧
          eRaw.length = sinp.bounds.length ∧
          ∀ (d : Nat) (oi : Option Int × Option Int) (civ : Interval),
            eRaw[d]? = some oi → (reqBox sinp.orig.buffer)[d]? = some civ →
            OptIntervalSubset oi (some civ.min, some civ.max) := by
    intro sf hsf outBoxes hOB sinp hsinp
    have hfMem := (ha.sanFuncs_props sf hsf).1
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
    have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
    obtain ⟨hOrigK, hLenB, _⟩ := (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
    obtain ⟨inBuf, hfin, hLeLen, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sf.orig.inputs[k] (List.getElem_mem hkO)
    have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfin
    have hReqLen : (reqBox sinp.orig.buffer).length = inBuf.dims.length := by
      rw [hOrigK, ← hInBufMem.2]; exact hReq.1 inBuf hInBufMem.1
    have hOBSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) ob := by
      intro ob hob
      obtain ⟨m, hm, hgm⟩ := List.getElem_of_mem hob
      have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
          xs.mapM g = some ys → xs.length = ys.length ∧
            ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
        intro α β g xs; induction xs with
        | nil => intro ys h; simp [List.mapM_nil, pure] at h; subst h; exact ⟨rfl, fun _ _ _ h => by simp at h⟩
        | cons x xr ih =>
          intro ys h; simp only [List.mapM_cons, bind, Option.bind, pure] at h
          cases hx : g x with | none => simp [hx] at h | some y =>
          simp only [hx] at h
          cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
          simp only [hxr, Option.some.injEq] at h; subst h
          obtain ⟨hlr, hallr⟩ := ih hxr
          refine ⟨by simp [hlr], fun idx a b' ha' hb' => ?_⟩
          cases idx with
          | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
          | succ idx' => exact hallr idx' a b' (by simpa using ha') (by simpa using hb')
      obtain ⟨hLenOB, hAllOB⟩ := hAux hOB
      have hmO : m < sf.orig.outputs.length := by omega
      obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hmO)
      have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
      obtain ⟨box', hbox', _, hSafe', _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
      have hEqOb := hAllOB m _ ob (List.getElem?_eq_getElem hmO) (by rw [List.getElem?_eq_getElem hm, hgm])
      rw [hboMem.2, hEqOb, Option.some.injEq] at hbox'; subst box'; exact hSafe'
    have hRawS := computeInputBounds_safe_scope ha h0Lt hsf hsinp hOBSafe
    have hRawLen : (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes).length = sinp.bounds.length := by
      simp [computeInputBounds, SanitizedFuncInput.toFuncInput]
    have hEvBox : ∃ eRaw, evalPureBox opEnv.exprFns sanEnv (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) = .ok eRaw := by
      apply evalPureBox_of_getElem?_ok
      intro d siv hget
      have hdLt : d < (reqBox sinp.orig.buffer).length := by
        have := (List.getElem?_eq_some_iff.mp hget).1; omega
      obtain ⟨oi, hEv, _⟩ := hRawMono sf hsf outBoxes hOB sinp hsinp d siv _ hget (List.getElem?_eq_getElem hdLt)
      exact ⟨oi, hEv⟩
    obtain ⟨eRaw, hEvSan⟩ := hEvBox
    have hEvEnv : evalPureBox opEnv.exprFns env (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) = .ok eRaw := by
      rw [evalPureBox_agreeOn_scope hRawS hAg0]; exact hEvSan
    obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvSan
    refine ⟨eRaw, hEvEnv, by omega, fun d oi civ hGetE hGetC => ?_⟩
    have hdLt : d < (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes).length := by
      have := (List.getElem?_eq_some_iff.mp hGetE).1; omega
    obtain ⟨oi', hGetE', hEvIv'⟩ := hMapE d _ (List.getElem?_eq_getElem hdLt)
    rw [hGetE, Option.some.injEq] at hGetE'; subst oi'
    obtain ⟨oi'', hEvIv'', hSub⟩ := hRawMono sf hsf outBoxes hOB sinp hsinp d _ civ (List.getElem?_eq_getElem hdLt) hGetC
    rw [hEvIv', Except.ok.injEq] at hEvIv''; subst oi''
    exact hSub
  -- Helper: if `eRaw ⊆ reqBox v` and `eRaw.length = (reqBox v).length` and `eRaw` is non-empty,
  -- then `reqBox v` is non-empty, so `ib.isNull = false`!
  have hNonNullOfNonEmpty : ∀ (v : Var) (ib : BufferVal) (eRaw : List (Option Int × Option Int)),
      (∃ i : Nat, spec.inputs[i]? = some v ∧ inBufs[i]? = some ib) →
      eRaw.length = (reqBox v).length →
      (∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo) →
      (∀ (d : Nat) (oi : Option Int × Option Int) (civ : Interval),
        eRaw[d]? = some oi → (reqBox v)[d]? = some civ →
        OptIntervalSubset oi (some civ.min, some civ.max)) →
      ib.isNull = false := by
    intro v ib eRaw ⟨i, hvi, hibi⟩ hLenEq hNoEmp hSub
    have hReqNE : ∀ (d : Nat) (civ : Interval), (reqBox v)[d]? = some civ → civ.min ≤ civ.max := by
      intro d civ hGetC
      have hdLt : d < eRaw.length := by have := (List.getElem?_eq_some_iff.mp hGetC).1; omega
      rcases hSub d eRaw[d] civ (List.getElem?_eq_getElem hdLt) hGetC with
        ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLo, hHi⟩
      · exfalso
        have hEqE : eRaw[d] = (some lo, some hi) := by
          cases h : eRaw[d] with | mk a b => rw [h] at h1 h2; simp at h1 h2; rw [h1, h2]
        exact hNoEmp d lo hi (by rw [List.getElem?_eq_getElem hdLt, hEqE]) hlt
      · obtain ⟨loA, h1, hle1⟩ := hLo civ.min rfl
        obtain ⟨hiA, h2, hle2⟩ := hHi civ.max rfl
        have hEqE : eRaw[d] = (some loA, some hiA) := by
          cases h : eRaw[d] with | mk a b => rw [h] at h1 h2; simp at h1 h2; rw [h1, h2]
        have hNotLt := hNoEmp d loA hiA (by rw [List.getElem?_eq_getElem hdLt, hEqE])
        omega
    let c : Coord := (reqBox v).map Interval.min
    have hcIn : Box.ContainsCoord (reqBox v) c := by
      intro d iv hGetC
      have hGetD : c.getD d 0 = iv.min := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, hGetC]; rfl
      rw [hGetD]
      exact ⟨Int.le_refl _, hReqNE d iv hGetC⟩
    obtain ⟨bExpr, hfb, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi)
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    obtain ⟨mb, hmb, hmbDef⟩ := hDef bExpr hbMem.1
    rw [hbMem.2] at hmb
    have hInVM := hValMap.1 i v ib hvi hibi
    rw [hInVM, Option.some.injEq] at hmb; subst mb
    have hSome := (hmbDef c (hbMem.2.symm ▸ hcIn)).2
    cases hNull : ib.isNull with
    | false => rfl
    | true =>
      have hBack : ib.backing = .none := by
        unfold BufferVal.isNull at hNull
        cases hbk : ib.backing <;> simp [hbk, BufBacking.isNone] at hNull ⊢
      simp [readMathBuf, Heap.readBuf, hBack] at hSome
  -- Now prove completeness for every check in `emitExtCopyCoverChecks`.
  unfold emitExtCopyCoverChecks
  dsimp only
  split
  · exact hBody
  · rw [evalStmt_mkBlock_ok_snoc_iff]
    refine ⟨st, evalStmts_checks_complete st ?_, hBody⟩
    intro s hs
    obtain ⟨sf, hsf, hsF⟩ := List.mem_flatMap.mp hs
    have hfMem := (ha.sanFuncs_props sf hsf).1
    cases hk : sf.orig.kind with
    | copy copyOp isPadded =>
      rw [hk] at hsF
      cases ho : sf.orig.outputs with
      | nil => simp [ho] at hsF
      | cons o orest =>
        cases orest with
        | cons _ _ => simp [ho] at hsF
        | nil =>
          rw [ho] at hsF
          obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
          have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
          obtain ⟨obRoot, hOb, _, hObS, _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
          have hOb' : ap.scopeBoundsAt 0 o.buffer = some obRoot := hboMem.2 ▸ hOb
          have hMapOB : sf.orig.outputs.mapM (fun o' => ap.scopeBoundsAt 0 o'.buffer) = some [obRoot] := by
            simp [ho, hOb', bind, Option.bind, pure]
          cases isPadded with
          | false =>
            by_cases hOut : o.buffer ∈ ap.spec.outputs
            · simp only [hOut, ↓reduceIte, hOb', Option.getD_some, List.mem_append] at hsF
              have hOutS : o.buffer ∈ spec.outputs := hSpec ▸ hOut
              obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOutS
              have hj' : spec.outputs[j]? = some o.buffer := by rw [List.getElem?_eq_getElem hj, hgj]
              have hjb : outBufs[j]? = some (outBufs[j]'(by omega)) := List.getElem?_eq_getElem (by omega)
              have hjmb : outMathBufs[j]? = some (outMathBufs[j]'(by omega)) := List.getElem?_eq_getElem (by omega)
              set ob := outBufs[j]'(by omega)
              set om := outMathBufs[j]'(by omega)
              have hRank := hOutRank j o.buffer bo ob hj' hfbo hjb
              obtain ⟨box', hbox', hEvalOut⟩ := ha.rootBounds_extOut o.buffer hOutS bo hfbo
              rw [hOb', Option.some.injEq] at hbox'; subst box'
              have hEvOb : evalPureBox opEnv.exprFns env obRoot =
                  .ok ((List.range bo.dims.length).map fun d => (some (ob.dim d).min, some (ob.dim d).max)) := by
                rw [evalPureBox_agreeOn_scope hObS hAg0]
                exact hEvalOut hSan (hOutLkRoot j o.buffer ob hj' hjb)
              obtain ⟨bEmp, hEmpEv, hEmpIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st)
                (boxSafe_true_of_scope hObS) hEvOb
              rcases hsF with hCovMem | hSrcMem
              · -- coverChecks: stackDim or concatDim
                obtain ⟨_, cov, hCovEq, hCls⟩ :=
                  (ha.sanFuncs_props sf hsf).2.2.2.2 copyOp false hk |>.2.2 rfl o bo ho hOutS hfbo
                cases hCov : sf.extCover? with
                | none => simp [hCov] at hCovMem
                | some cov' =>
                  rw [hCov] at hCovMem hCovEq
                  simp only [Option.some.injEq] at hCovEq; subst cov'
                  cases cov with
                  | direct => simp at hCovMem
                  | stackDim d sliceExprs =>
                    cases hGetD : obRoot[d]? with
                    | none => simp [hGetD] at hCovMem
                    | some iv =>
                      rcases iv with ⟨mL, mR⟩
                      cases mL with
                      | none => simp [hGetD] at hCovMem
                      | some L =>
                        cases mR with
                        | none => simp [hGetD] at hCovMem
                        | some R =>
                          simp only [hGetD, List.mem_singleton] at hCovMem
                          obtain ⟨hdLt, hLenS, hAllS⟩ := classifyExtOutputCopy_spec hCls
                          have hIvS := hObS ⟨some L, some R⟩ (List.mem_of_getElem? hGetD)
                          obtain ⟨_, hMapE⟩ := evalPureBox_getElem?_ok hEvOb
                          obtain ⟨oiD, hGetE, hEvIvD⟩ := hMapE d _ hGetD
                          rw [List.getElem?_map, List.getElem?_range hdLt] at hGetE
                          simp only [Option.map_some, Option.some.injEq] at hGetE; subst oiD
                          obtain ⟨hPL, hPR⟩ := (evalPureInterval_iff opEnv.exprFns env ⟨some L, some R⟩ _ _).mp hEvIvD
                          dsimp only [OptEndpointEval] at hPL hPR
                          have hLEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.1 L rfl).1 hPL
                          have hREv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.2 R rfl).1 hPR
                          -- Evaluate every `sliceExprs[k]` to an integer `val` via `hCopyPure` + `hSlEq`.
                          have hAux : ∀ (k : Nat) (hk' : k < sliceExprs.length),
                              ∃ val : Int,
                                evalExpr opEnv.exprFns (fun _ => true) env st (sliceExprs[k]'hk') = .ok (.int val, st) ∧
                                (∀ inp, sf.orig.inputs[k]? = some inp →
                                  ∃ eOrig, inp.outputSlice[d]? = some (some eOrig) ∧
                                    evalPureInt opEnv.exprFns rootEnv eOrig = .ok val) := by
                            intro k hk'
                            have hkI : k < sf.inputs.length := by simp at hLenS; omega
                            have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
                            obtain ⟨_, _, hExt⟩ := hAllS k sf.inputs[k].toFuncInput sliceExprs[k]
                              (by simp [List.getElem?_eq_getElem hkI]) (List.getElem?_eq_getElem hk')
                            obtain ⟨_, hSlD, _⟩ := extractSingleSlice_spec hExt
                            dsimp only [SanitizedFuncInput.toFuncInput] at hSlD
                            obtain ⟨hOrigK, _, _, _, _, hSlShape, _, _, hSlSafe, _, _, hSlEq, _⟩ :=
                              (ha.sanFuncs_props sf hsf).2.2.1 k sf.inputs[k] sf.orig.inputs[k]
                                (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem hkO)
                            obtain ⟨_, _, hSlListEq, _, hpOrigOS, _⟩ := hSlEq hSan
                            have hSlShapeD := hSlShape d
                            rw [hSlD] at hSlShapeD
                            cases hOrigD : sf.orig.inputs[k].outputSlice[d]? with
                            | none => simp [hOrigD] at hSlShapeD
                            | some s? =>
                              cases s? with
                              | none => simp [hOrigD] at hSlShapeD
                              | some eOrig =>
                                obtain ⟨val, hVal⟩ := (hCopyPure sf.orig hfMem copyOp false hk
                                  sf.orig.inputs[k] (List.getElem_mem hkO)).2 (some eOrig)
                                    (List.mem_of_getElem? hOrigD) eOrig rfl
                                have hOrigListOk : ∃ oVals, evalOptIntExprList opEnv.exprFns (fun _ => false) rootEnv {}
                                    sf.orig.inputs[k].outputSlice = .ok (oVals, {}) := by
                                  have hAuxL : ∀ (xs : List (Option Expr)),
                                      (∀ s? ∈ xs, ∀ e', s? = some e' → ∃ v, evalPureInt opEnv.exprFns rootEnv e' = .ok v) →
                                      isPureExprOptList xs = true →
                                      ∃ vs, evalOptIntExprList opEnv.exprFns (fun _ => false) rootEnv {} xs = .ok (vs, {}) := by
                                    intro xs; induction xs with
                                    | nil => intro _ _; exact ⟨[], by simp [evalOptIntExprList]⟩
                                    | cons x xr ih =>
                                      intro hEvX hPX
                                      cases x with
                                      | none =>
                                        obtain ⟨vs, hvs⟩ := ih (fun a ha => hEvX a (List.mem_cons_of_mem _ ha)) hPX
                                        exact ⟨none :: vs, by simp [evalOptIntExprList, hvs, bind, Except.bind]⟩
                                      | some ex =>
                                        simp only [isPureExprOptList, Bool.and_eq_true] at hPX
                                        obtain ⟨vx, hvx⟩ := hEvX (some ex) List.mem_cons_self ex rfl
                                        obtain ⟨vs, hvs⟩ := ih (fun a ha => hEvX a (List.mem_cons_of_mem _ ha)) hPX.2
                                        have hex := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hPX.1 hvx
                                        exact ⟨some vx :: vs, by simp [evalOptIntExprList, hex, hvs, bind, Except.bind]⟩
                                  exact hAuxL _ (hCopyPure sf.orig hfMem copyOp false hk sf.orig.inputs[k] (List.getElem_mem hkO)).2 hpOrigOS
                                obtain ⟨oVals, hOVals⟩ := hOrigListOk
                                obtain ⟨hLenOV, hGetOV⟩ := (evalOptIntExprList_getElem_iff hpOrigOS).mp hOVals
                                have hdOV : d < oVals.length := by
                                  have := (List.getElem?_eq_some_iff.mp hOrigD).1; omega
                                have hOvD : oVals[d]? = some (some val) := by
                                  have h0 := hGetOV d (some eOrig) oVals[d] hOrigD (List.getElem?_eq_getElem hdOV)
                                  cases hv0 : oVals[d] with
                                  | none => rw [hv0] at h0; exact False.elim h0
                                  | some v0 =>
                                    rw [hv0] at h0; dsimp only at h0; rw [hVal, Except.ok.injEq] at h0; subst v0
                                    rw [List.getElem?_eq_getElem hdOV, hv0]
                                have hSanListOk : evalOptIntExprList opEnv.exprFns (fun _ => false) env {}
                                    sf.inputs[k].outputSlice = .ok (oVals, {}) := by
                                  rw [evalOptIntExprList_agreeOn opEnv.exprFns (fun _ => false) {} sf.inputs[k].outputSlice
                                        (fun v hvm => hAg0 v (hSlSafe.2.2 v hvm)),
                                    hSlListEq, hOVals]
                                obtain ⟨_, hGetSan⟩ := (evalOptIntExprList_getElem_iff hSlSafe.1).mp hSanListOk
                                have hSanVal : evalPureInt opEnv.exprFns env sliceExprs[k] = .ok val :=
                                  hGetSan d (some sliceExprs[k]) (some val) hSlD hOvD
                                have hpSlK : isPureExpr sliceExprs[k] = true := by
                                  have hAuxP : ∀ (xs : List (Option Expr)) (idx : Nat),
                                      isPureExprOptList xs = true → xs[idx]? = some (some sliceExprs[k]) →
                                      isPureExpr sliceExprs[k] = true := by
                                    intro xs; induction xs with
                                    | nil => intro _ _ h; simp at h
                                    | cons x xr ih =>
                                      intro idx hpx hg
                                      cases idx with
                                      | zero =>
                                        simp only [List.getElem?_cons_zero, Option.some.injEq] at hg; subst hg
                                        simp only [isPureExprOptList, Bool.and_eq_true] at hpx; exact hpx.1
                                      | succ idx' =>
                                        simp only [List.getElem?_cons_succ] at hg
                                        cases x with
                                        | none => exact ih idx' hpx hg
                                        | some _ => simp only [isPureExprOptList, Bool.and_eq_true] at hpx; exact ih idx' hpx.2 hg
                                  exact hAuxP _ d hSlSafe.1 hSlD
                                refine ⟨val, evalExpr_of_evalPureInt (td := fun _ => true) (st := st) hpSlK hSanVal, ?_⟩
                                intro inp hinp
                                have hinpEq : inp = sf.orig.inputs[k] :=
                                  Option.some.inj (hinp.symm.trans (List.getElem?_eq_getElem hkO))
                                subst inp
                                exact ⟨eOrig, hOrigD, hVal⟩
                          let vals : List Int := (List.range sliceExprs.length).attach.map fun ⟨k, hk'⟩ =>
                            Classical.choose (hAux k (List.mem_range.mp hk'))
                          have hValsLen : (sliceExprs.map fun e => (e, e)).length = (vals.map fun v => (v, v)).length := by
                            simp [vals]
                          have hValsEv : ∀ (k : Nat) (p : Expr × Expr) (q : Int × Int),
                              (sliceExprs.map fun e => (e, e))[k]? = some p →
                              (vals.map fun v => (v, v))[k]? = some q →
                              evalExpr opEnv.exprFns (fun _ => true) env st p.1 = .ok (.int q.1, st) ∧
                              evalExpr opEnv.exprFns (fun _ => true) env st p.2 = .ok (.int q.2, st) := by
                            intro k p q hp hq
                            have hk' : k < sliceExprs.length := by
                              have := (List.getElem?_eq_some_iff.mp hp).1; simpa using this
                            have hpEq : p = (sliceExprs[k], sliceExprs[k]) := by
                              rw [List.getElem?_map, List.getElem?_eq_getElem hk'] at hp; simp at hp; exact hp.symm
                            have hqEq : q = (Classical.choose (hAux k hk'), Classical.choose (hAux k hk')) := by
                              rw [List.getElem?_map, List.getElem?_eq_getElem (by simp [vals, hk'])] at hq
                              simp only [vals, List.getElem_map, List.getElem_attach, List.getElem_range,
                                Option.map_some, Option.some.injEq] at hq
                              exact hq.symm
                            subst p; subst q
                            have hSp := (Classical.choose_spec (hAux k hk')).1
                            exact ⟨hSp, hSp⟩
                          obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_finiteIntervalCoverCheck hLEv hREv hValsLen hValsEv
                          have hOr := evalExpr_or_bool hEmpEv hCovEv
                          have hTrue : (bEmp || bCov) = true := by
                            cases hbE : bEmp with
                            | true => rfl
                            | false =>
                              simp only [Bool.false_or]
                              rw [hCovIff]
                              intro x hx1 hx2
                              have hObNE : ob.isEmpty = false := by
                                rw [bufferVal_isEmpty_false_iff]
                                intro k hkR
                                by_contra hlt
                                push Not at hlt
                                have hEmpT : bEmp = true := hEmpIff.mpr ⟨k, (ob.dim k).min, (ob.dim k).max,
                                  by rw [List.getElem?_map, List.getElem?_range (by omega)]; rfl, hlt⟩
                                rw [hbE] at hEmpT; simp at hEmpT
                              let c : Coord := (List.range ob.rank).map fun k => if k == d then x else (ob.dim k).min
                              have hcIn : ob.ContainsCoord c := by
                                intro k dv hkd
                                have hkR : k < ob.rank := (List.getElem?_eq_some_iff.mp hkd).1
                                have hdvEq : dv = ob.dim k := by
                                  unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, hkd]; rfl
                                subst dv
                                have hcGet : c.getD k 0 = if k == d then x else (ob.dim k).min := by
                                  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hkR]; rfl
                                rw [hcGet]
                                right
                                by_cases hkd' : k = d
                                · subst k; simp [hx1, hx2]
                                · have hne : (k == d) = false := beq_false_of_ne hkd'
                                  simp only [hne, Bool.false_eq_true, ↓reduceIte]
                                  exact ⟨Int.le_refl _, (bufferVal_isEmpty_false_iff ob).mp hObNE k hkR⟩
                              have hOmSome := hOutDef j ob om hjb hjmb c hcIn
                              obtain ⟨mb, hmbVM, hAgree⟩ := hOutAgree j o.buffer ob om hj' hjb hjmb
                              have hMbEq : mb.data c = om.data c := hAgree c hcIn
                              obtain ⟨inMBs, hInMBLen, _, hKindSat⟩ := hValMap.2.2 sf.orig hfMem
                              rw [hk] at hKindSat
                              obtain ⟨outMB, hOutVM, hOutData⟩ := hKindSat o (by simp [ho])
                              rw [hmbVM, Option.some.injEq] at hOutVM; subst outMB
                              have hCopySome : (evalCopyFuncAt opEnv.exprFns rootEnv false (sf.orig.inputs.zip inMBs) o c).isSome = true := by
                                rw [← hOutData c, hMbEq]; exact hOmSome
                              cases hCF : evalCopyFuncAt opEnv.exprFns rootEnv false (sf.orig.inputs.zip inMBs) o c with
                              | none => simp [hCF] at hCopySome
                              | some w =>
                                obtain ⟨⟨inp, srcMB⟩, hPairMem, hEdgeSome⟩ := evalCopyFuncAt_unpadded_some_inv hCF
                                obtain ⟨k, hkZ, hgkZ⟩ := List.getElem_of_mem hPairMem
                                have hkO : k < sf.orig.inputs.length := by simp [hInMBLen] at hkZ; omega
                                have hkS : k < sliceExprs.length := by
                                  have := (ha.sanFuncs_props sf hsf).2.1; simp at hLenS; omega
                                have hInpEq : sf.orig.inputs[k] = inp := by
                                  rw [List.getElem_zip, Prod.mk.injEq] at hgkZ; exact hgkZ.1
                                obtain ⟨eOrig, hOrigD, hValOrig⟩ := (Classical.choose_spec (hAux k hkS)).2 inp
                                  (by rw [List.getElem?_eq_getElem hkO, hInpEq])
                                -- From `hEdgeSome`, `sliceOk` must be true, so `c.getD d 0 = Classical.choose (hAux k hkS)`!
                                unfold evalCopyInputAt at hEdgeSome
                                dsimp only at hEdgeSome
                                split at hEdgeSome
                                · simp at hEdgeSome
                                rename_i hSlB
                                simp only [Bool.not_eq_true'] at hSlB
                                have hSlOk : ((inp.outputSlice.zipIdx).all fun p =>
                                    match p.1 with
                                    | none => true
                                    | some e => match evalPureInt opEnv.exprFns rootEnv e with | .ok v => c.getD p.2 0 == v | .error _ => false) = true :=
                                  Bool.eq_true_of_not_eq_false hSlB
                                have hdLen : d < inp.outputSlice.length := (List.getElem?_eq_some_iff.mp hOrigD).1
                                have hMemZ : (some eOrig, d) ∈ inp.outputSlice.zipIdx := by
                                  rw [List.mem_iff_getElem]; refine ⟨d, by simp [hdLen], ?_⟩
                                  rw [List.getElem_zipIdx]
                                  have hEq : inp.outputSlice[d] = some eOrig :=
                                    Option.some.inj ((List.getElem?_eq_getElem hdLen).symm.trans hOrigD)
                                  simp [hEq]
                                have hAllD := List.all_eq_true.mp hSlOk (some eOrig, d) hMemZ
                                simp only [hValOrig, beq_iff_eq] at hAllD
                                have hcD : c.getD d 0 = x := by
                                  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega)]; simp
                                rw [hcD] at hAllD
                                refine ⟨(Classical.choose (hAux k hkS), Classical.choose (hAux k hkS)), ?_, by omega, by omega⟩
                                rw [List.mem_map]; refine ⟨Classical.choose (hAux k hkS), ?_, rfl⟩
                                simp only [vals, List.mem_map]
                                exact ⟨⟨k, List.mem_range.mpr hkS⟩, List.mem_attach _ _, rfl⟩
                          rw [hTrue] at hOr
                          exact ⟨_, _, hCovMem, by rw [hFnEq]; exact hOr, by simp [evalExpr_ofBool_truthy]⟩
                  | concatDim d ranges =>
                    cases hGetD : obRoot[d]? with
                    | none => simp [hGetD] at hCovMem
                    | some iv =>
                      rcases iv with ⟨mL, mR⟩
                      cases mL with
                      | none => simp [hGetD] at hCovMem
                      | some L =>
                        cases mR with
                        | none => simp [hGetD] at hCovMem
                        | some R =>
                          simp only [hGetD, List.mem_singleton] at hCovMem
                          obtain ⟨hdLt, hLenR, _, _, hAllR⟩ := classifyExtOutputCopy_spec hCls
                          have hIvS := hObS ⟨some L, some R⟩ (List.mem_of_getElem? hGetD)
                          obtain ⟨_, hMapE⟩ := evalPureBox_getElem?_ok hEvOb
                          obtain ⟨oiD, hGetE, hEvIvD⟩ := hMapE d _ hGetD
                          rw [List.getElem?_map, List.getElem?_range hdLt] at hGetE
                          simp only [Option.map_some, Option.some.injEq] at hGetE; subst oiD
                          obtain ⟨hPL, hPR⟩ := (evalPureInterval_iff opEnv.exprFns env ⟨some L, some R⟩ _ _).mp hEvIvD
                          dsimp only [OptEndpointEval] at hPL hPR
                          have hLEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.1 L rfl).1 hPL
                          have hREv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.2 R rfl).1 hPR
                          have hAux : ∀ (k : Nat) (hk' : k < ranges.length),
                              ∃ q : Int × Int,
                                evalExpr opEnv.exprFns (fun _ => true) env st (ranges[k]'hk').1 = .ok (.int q.1, st) ∧
                                evalExpr opEnv.exprFns (fun _ => true) env st (ranges[k]'hk').2 = .ok (.int q.2, st) ∧
                                (∀ inp eOC, sf.orig.inputs[k]? = some inp →
                                  evalPureBox opEnv.exprFns rootEnv inp.outputCrop = .ok eOC →
                                  eOC[d]? = some (some q.1, some q.2)) := by
                            intro k hk'
                            have hkI : k < sf.inputs.length := by simp at hLenR; omega
                            have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
                            obtain ⟨_, hExt, _⟩ := hAllR k sf.inputs[k].toFuncInput ranges[k]
                              (by simp [List.getElem?_eq_getElem hkI]) (List.getElem?_eq_getElem hk')
                            obtain ⟨_, hCropD, _⟩ := extractSingleCrop_spec hExt
                            obtain ⟨_, _, _, _, _, _, _, hOCSafe, _, _, _, hEqC, _⟩ :=
                              (ha.sanFuncs_props sf hsf).2.2.1 k sf.inputs[k] sf.orig.inputs[k]
                                (List.getElem?_eq_getElem hkI) (List.getElem?_eq_getElem hkO)
                            obtain ⟨_, hOCEq, _⟩ := hEqC hSan
                            obtain ⟨eOC, hEvOCOrig⟩ := (hCopyPure sf.orig hfMem copyOp false hk
                              sf.orig.inputs[k] (List.getElem_mem hkO)).1
                            have hEvOCSan : evalPureBox opEnv.exprFns env sf.inputs[k].outputCrop = .ok eOC := by
                              rw [evalPureBox_agreeOn_scope hOCSafe hAg0, hOCEq, hEvOCOrig]
                            obtain ⟨_, hMapOC⟩ := evalPureBox_getElem?_ok hEvOCSan
                            obtain ⟨oiC, hGetOC, hEvIvC⟩ := hMapOC d _ hCropD
                            rcases oiC with ⟨lo?, hi?⟩
                            obtain ⟨hLoC, hHiC⟩ := (evalPureInterval_iff opEnv.exprFns env ⟨some ranges[k].1, some ranges[k].2⟩ lo? hi?).mp hEvIvC
                            cases lo? with | none => simp [OptEndpointEval] at hLoC | some vLo =>
                            cases hi? with | none => simp [OptEndpointEval] at hHiC | some vHi =>
                            dsimp only [OptEndpointEval] at hLoC hHiC
                            have hIvCS := hOCSafe ⟨some ranges[k].1, some ranges[k].2⟩ (List.mem_of_getElem? hCropD)
                            refine ⟨(vLo, vHi),
                              evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvCS.1 ranges[k].1 rfl).1 hLoC,
                              evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvCS.2 ranges[k].2 rfl).1 hHiC,
                              fun inp eOC' hinp hEv' => ?_⟩
                            have hinpEq : inp = sf.orig.inputs[k] :=
                              Option.some.inj (hinp.symm.trans (List.getElem?_eq_getElem hkO))
                            subst inp
                            rw [hEvOCOrig, Except.ok.injEq] at hEv'; subst eOC'
                            exact hGetOC
                          let evalRanges : List (Int × Int) := (List.range ranges.length).attach.map fun ⟨k, hk'⟩ =>
                            Classical.choose (hAux k (List.mem_range.mp hk'))
                          have hRgLen : ranges.length = evalRanges.length := by simp [evalRanges]
                          have hRgEv : ∀ (k : Nat) (p : Expr × Expr) (q : Int × Int),
                              ranges[k]? = some p → evalRanges[k]? = some q →
                              evalExpr opEnv.exprFns (fun _ => true) env st p.1 = .ok (.int q.1, st) ∧
                              evalExpr opEnv.exprFns (fun _ => true) env st p.2 = .ok (.int q.2, st) := by
                            intro k p q hp hq
                            have hk' : k < ranges.length := (List.getElem?_eq_some_iff.mp hp).1
                            have hpEq : p = ranges[k] := Option.some.inj (hp.symm.trans (List.getElem?_eq_getElem hk'))
                            have hqEq : q = Classical.choose (hAux k hk') := by
                              rw [List.getElem?_eq_getElem (by simp [evalRanges, hk'])] at hq
                              simp only [evalRanges, List.getElem_map, List.getElem_attach, List.getElem_range,
                                Option.some.injEq] at hq
                              exact hq.symm
                            subst p; subst q
                            have hSp := Classical.choose_spec (hAux k hk')
                            exact ⟨hSp.1, hSp.2.1⟩
                          obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_finiteIntervalCoverCheck hLEv hREv hRgLen hRgEv
                          have hOr := evalExpr_or_bool hEmpEv hCovEv
                          have hTrue : (bEmp || bCov) = true := by
                            cases hbE : bEmp with
                            | true => rfl
                            | false =>
                              simp only [Bool.false_or]
                              rw [hCovIff]
                              intro x hx1 hx2
                              have hObNE : ob.isEmpty = false := by
                                rw [bufferVal_isEmpty_false_iff]
                                intro k hkR
                                by_contra hlt
                                push Not at hlt
                                have hEmpT : bEmp = true := hEmpIff.mpr ⟨k, (ob.dim k).min, (ob.dim k).max,
                                  by rw [List.getElem?_map, List.getElem?_range (by omega)]; rfl, hlt⟩
                                rw [hbE] at hEmpT; simp at hEmpT
                              let c : Coord := (List.range ob.rank).map fun k => if k == d then x else (ob.dim k).min
                              have hcIn : ob.ContainsCoord c := by
                                intro k dv hkd
                                have hkR : k < ob.rank := (List.getElem?_eq_some_iff.mp hkd).1
                                have hdvEq : dv = ob.dim k := by
                                  unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, hkd]; rfl
                                subst dv
                                have hcGet : c.getD k 0 = if k == d then x else (ob.dim k).min := by
                                  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hkR]; rfl
                                rw [hcGet]
                                right
                                by_cases hkd' : k = d
                                · subst k; simp [hx1, hx2]
                                · have hne : (k == d) = false := beq_false_of_ne hkd'
                                  simp only [hne, Bool.false_eq_true, ↓reduceIte]
                                  exact ⟨Int.le_refl _, (bufferVal_isEmpty_false_iff ob).mp hObNE k hkR⟩
                              have hOmSome := hOutDef j ob om hjb hjmb c hcIn
                              obtain ⟨mb, hmbVM, hAgree⟩ := hOutAgree j o.buffer ob om hj' hjb hjmb
                              have hMbEq : mb.data c = om.data c := hAgree c hcIn
                              obtain ⟨inMBs, hInMBLen, _, hKindSat⟩ := hValMap.2.2 sf.orig hfMem
                              rw [hk] at hKindSat
                              obtain ⟨outMB, hOutVM, hOutData⟩ := hKindSat o (by simp [ho])
                              rw [hmbVM, Option.some.injEq] at hOutVM; subst outMB
                              have hCopySome : (evalCopyFuncAt opEnv.exprFns rootEnv false (sf.orig.inputs.zip inMBs) o c).isSome = true := by
                                rw [← hOutData c, hMbEq]; exact hOmSome
                              cases hCF : evalCopyFuncAt opEnv.exprFns rootEnv false (sf.orig.inputs.zip inMBs) o c with
                              | none => simp [hCF] at hCopySome
                              | some w =>
                                obtain ⟨⟨inp, srcMB⟩, hPairMem, hEdgeSome⟩ := evalCopyFuncAt_unpadded_some_inv hCF
                                obtain ⟨k, hkZ, hgkZ⟩ := List.getElem_of_mem hPairMem
                                have hkO : k < sf.orig.inputs.length := by simp [hInMBLen] at hkZ; omega
                                have hkS : k < ranges.length := by
                                  have := (ha.sanFuncs_props sf hsf).2.1; simp at hLenR; omega
                                have hInpEq : sf.orig.inputs[k] = inp := by
                                  rw [List.getElem_zip, Prod.mk.injEq] at hgkZ; exact hgkZ.1
                                unfold evalCopyInputAt at hEdgeSome
                                dsimp only at hEdgeSome
                                split at hEdgeSome; · simp at hEdgeSome
                                cases hOCEv : evalPureBox opEnv.exprFns rootEnv inp.outputCrop with
                                | error _ => simp [hOCEv] at hEdgeSome
                                | ok eOC =>
                                  simp only [hOCEv] at hEdgeSome
                                  have hOCOk : MathBuf.coordInOptBox eOC c = true := by
                                    cases hOCB : MathBuf.coordInOptBox eOC c
                                    · simp [hOCB] at hEdgeSome
                                    · rfl
                                  have hOCProp : MathBuf.CoordInOptBox eOC c :=
                                    (coordInOptBox_iff eOC c).mp hOCOk
                                  have hGetD' := (Classical.choose_spec (hAux k hkS)).2.2 inp eOC
                                    (by rw [List.getElem?_eq_getElem hkO, hInpEq]) hOCEv
                                  obtain ⟨h1, h2⟩ := hOCProp d _ _ hGetD'
                                  have hcD : c.getD d 0 = x := by
                                    rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega)]; simp
                                  rw [hcD] at h1 h2
                                  refine ⟨Classical.choose (hAux k hkS), ?_, h1 _ rfl, h2 _ rfl⟩
                                  simp only [evalRanges, List.mem_map]
                                  exact ⟨⟨k, List.mem_range.mpr hkS⟩, List.mem_attach _ _, rfl⟩
                          rw [hTrue] at hOr
                          exact ⟨_, _, hCovMem, by rw [hFnEq]; exact hOr, by simp [evalExpr_ofBool_truthy]⟩
              · -- srcChecks for unpadded external-output copy
                obtain ⟨sinp, hsinp, hsm⟩ := List.mem_flatMap.mp hSrcMem
                have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha h0Lt hsf hsinp (outBoxes := [obRoot])
                  (fun ob' hob' => by simp at hob'; subst hob'; exact hObS))
                obtain ⟨eRaw, hEvRaw, hLenRaw, hSubRaw⟩ := hRawEvalSub sf hsf [obRoot] hMapOB sinp hsinp
                obtain ⟨bEmpR, hEmpREv, hEmpRIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st) hRawS hEvRaw
                have hSrcRank := (ha.sanFuncs_props sf hsf).2.2.2.2 copyOp false hk |>.2.2 rfl o bo ho hOutS hfbo |>.1
                by_cases hIn : sinp.orig.buffer ∈ ap.spec.inputs
                · simp only [hIn, ↓reduceIte, List.mem_singleton] at hsm
                  have hInS : sinp.orig.buffer ∈ spec.inputs := hSpec ▸ hIn
                  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hInS
                  have hi' : spec.inputs[i]? = some sinp.orig.buffer := by rw [List.getElem?_eq_getElem hi, hgi]
                  have hib' : inBufs[i]? = some (inBufs[i]'(by omega)) := List.getElem?_eq_getElem (by omega)
                  set ib := inBufs[i]'(by omega)
                  have hLk := hInLk i sinp.orig.buffer ib hi' hib'
                  have hNN := evalExpr_bufferAt_ne_zero (fnEnv := opEnv.exprFns) (td := fun _ => true) (st := st) hLk
                  obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_boxCoveredByExtBufExpr (td := fun _ => true) (st := st) hLk hRawS hEvRaw
                  have hAll := evalExpr_or_bool hEmpREv (evalExpr_and_bool hNN hCovEv)
                  have hTrue : (bEmpR || ((!ib.isNull) && bCov)) = true := by
                    cases hbE : bEmpR with
                    | true => rfl
                    | false =>
                      simp only [Bool.false_or, Bool.and_eq_true]
                      have hNoEmp : ∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo := by
                        intro d lo hi hget hlt
                        have := hEmpRIff.mpr ⟨d, lo, hi, hget, hlt⟩; rw [hbE] at this; simp at this
                      obtain ⟨inB, hfinB, _⟩ := hv.inputs_valid sinp.orig.buffer hInS
                      have hInBMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfinB
                      have hLenEq : eRaw.length = (reqBox sinp.orig.buffer).length := by
                        rw [hLenRaw, hSrcRank sinp hsinp inB hfinB, ← hInBMem.2, hReq.1 inB hInBMem.1]
                      refine ⟨by simp [hNonNullOfNonEmpty sinp.orig.buffer ib eRaw ⟨i, hi', hib'⟩ hLenEq hNoEmp hSubRaw], ?_⟩
                      rw [hCovIff]
                      intro d oi hGetD
                      have hdLt : d < (reqBox sinp.orig.buffer).length := by
                        have := (List.getElem?_eq_some_iff.mp hGetD).1; omega
                      have hGetC := List.getElem?_eq_getElem hdLt
                      set civ := (reqBox sinp.orig.buffer)[d]
                      rcases hSubRaw d oi civ hGetD hGetC with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
                      · exfalso
                        have hEqO : oi = (some lo, some hi) := by
                          rcases oi with ⟨a, b⟩; simp at h1 h2; rw [h1, h2]
                        exact hNoEmp d lo hi (hEqO ▸ hGetD) hlt
                      · rcases hInCov i sinp.orig.buffer ib hi' hib' d civ hGetC with
                          ⟨lo', hi', h1, h2, hlt⟩ | hStr0 | ⟨hCovLo, hCovHi⟩
                        · simp only [Option.some.injEq] at h1 h2; subst lo'; subst hi'
                          obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl
                          obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
                          have hEqO : oi = (some loA, some hiA) := by
                            rcases oi with ⟨a, b⟩; simp at h1' h2'; rw [h1', h2']
                          exact False.elim (hNoEmp d loA hiA (hEqO ▸ hGetD) (by omega))
                        · exact Or.inl hStr0
                        · right
                          refine ⟨fun lo hlo => ?_, fun hi hhi => ?_⟩
                          · obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl
                            rw [hlo, Option.some.injEq] at h1'; subst loA
                            exact Int.le_trans (hCovLo civ.min rfl) hle1
                          · obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
                            rw [hhi, Option.some.injEq] at h2'; subst hiA
                            exact Int.le_trans hle2 (hCovHi civ.max rfl)
                  rw [hTrue] at hAll
                  exact ⟨_, _, hsm, by rw [hFnEq]; exact hAll, by simp [evalExpr_ofBool_truthy]⟩
                · simp only [hIn, ↓reduceIte] at hsm
                  cases hfb : ap.spec.findBuffer? sinp.orig.buffer with
                  | none => simp [hfb] at hsm
                  | some b =>
                    rw [hfb] at hsm
                    cases hcb : b.constant with
                    | none => simp [hcb] at hsm
                    | some cb =>
                      simp only [hcb, List.mem_singleton] at hsm
                      obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_boxCoveredByConstBufExpr (td := fun _ => true) (st := st) cb hRawS hEvRaw
                      have hAll := evalExpr_or_bool hEmpREv hCovEv
                      have hTrue : (bEmpR || bCov) = true := by
                        cases hbE : bEmpR with
                        | true => rfl
                        | false =>
                          simp only [Bool.false_or]
                          have hNoEmp : ∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo := by
                            intro d lo hi hget hlt
                            have := hEmpRIff.mpr ⟨d, lo, hi, hget, hlt⟩; rw [hbE] at this; simp at this
                          rw [hSpec] at hfb
                          have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                          have hLenEq : eRaw.length = (reqBox sinp.orig.buffer).length := by
                            rw [hLenRaw, hSrcRank sinp hsinp b hfb, ← hbMem.2, hReq.1 b hbMem.1]
                          rw [hCovIff]
                          intro d oi hGetD
                          have hdLt : d < (reqBox sinp.orig.buffer).length := by
                            have := (List.getElem?_eq_some_iff.mp hGetD).1; omega
                          have hGetC := List.getElem?_eq_getElem hdLt
                          set civ := (reqBox sinp.orig.buffer)[d]
                          rcases hSubRaw d oi civ hGetD hGetC with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
                          · exfalso
                            have hEqO : oi = (some lo, some hi) := by
                              rcases oi with ⟨a, b'⟩; simp at h1 h2; rw [h1, h2]
                            exact hNoEmp d lo hi (hEqO ▸ hGetD) hlt
                          · obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl
                            obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
                            have hEqO : oi = (some loA, some hiA) := by
                              rcases oi with ⟨a, b'⟩; simp at h1' h2'; rw [h1', h2']
                            have hNotLt := hNoEmp d loA hiA (hEqO ▸ hGetD)
                            have hCB := hConstCov b cb hbMem.1 hcb d civ (hbMem.2.symm ▸ hGetC)
                            simp only [BufferCoversOptInterval, BufferVal.ofConst, BufferVal.dim] at hCB
                            rcases hCB with ⟨lo', hi', ha1, ha2, hlt⟩ | hStr0 | ⟨hCovLo, hCovHi⟩
                            · simp at ha1 ha2; subst lo'; subst hi'; omega
                            · exact Or.inl hStr0
                            · right
                              exact ⟨⟨loA, h1', Int.le_trans (hCovLo civ.min rfl) hle1⟩,
                                     ⟨hiA, h2', Int.le_trans hle2 (hCovHi civ.max rfl)⟩⟩
                      rw [hTrue] at hAll
                      exact ⟨_, _, hsm, by rw [hFnEq]; exact hAll, by simp [evalExpr_ofBool_truthy]⟩
            · simp [hOut] at hsF
          | true =>
            cases hInps : sf.inputs with
            | nil => simp [hInps] at hsF
            | cons srcInp restI =>
              cases restI with
              | nil => simp [hInps] at hsF
              | cons padInp restI2 =>
                cases restI2 with
                | cons _ _ => simp [hInps] at hsF
                | nil =>
                  rw [hInps] at hsF
                  by_cases hIn : srcInp.orig.buffer ∈ ap.spec.inputs
                  · simp only [hIn, ↓reduceIte, hOb', Option.getD_some, List.mem_singleton] at hsF
                    have hInS : srcInp.orig.buffer ∈ spec.inputs := hSpec ▸ hIn
                    obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hInS
                    have hi' : spec.inputs[i]? = some srcInp.orig.buffer := by rw [List.getElem?_eq_getElem hi, hgi]
                    have hib' : inBufs[i]? = some (inBufs[i]'(by omega)) := List.getElem?_eq_getElem (by omega)
                    set ib := inBufs[i]'(by omega)
                    have hLk := hInLk i srcInp.orig.buffer ib hi' hib'
                    have hSrcMem : srcInp ∈ sf.inputs := by simp [hInps]
                    have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha h0Lt hsf hSrcMem (outBoxes := [obRoot])
                      (fun ob' hob' => by simp at hob'; subst hob'; exact hObS))
                    obtain ⟨eRaw, hEvRaw, hLenRaw, hSubRaw⟩ := hRawEvalSub sf hsf [obRoot] hMapOB srcInp hSrcMem
                    obtain ⟨bEmpR, hEmpREv, hEmpRIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st) hRawS hEvRaw
                    have hNN := evalExpr_bufferAt_ne_zero (fnEnv := opEnv.exprFns) (td := fun _ => true) (st := st) hLk
                    have hAll := evalExpr_or_bool hEmpREv hNN
                    have hTrue : (bEmpR || !ib.isNull) = true := by
                      cases hbE : bEmpR with
                      | true => rfl
                      | false =>
                        simp only [Bool.false_or]
                        have hNoEmp : ∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo := by
                          intro d lo hi hget hlt
                          have := hEmpRIff.mpr ⟨d, lo, hi, hget, hlt⟩; rw [hbE] at this; simp at this
                        obtain ⟨s1, p1, sb, hInps', hfsb, hSBlen⟩ :=
                          (ha.sanFuncs_props sf hsf).2.2.2.2 copyOp true hk |>.2.1 rfl
                        rw [hInps, List.cons.injEq] at hInps'
                        rcases hInps' with ⟨rfl, _⟩
                        have hsbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfsb
                        have hLenEq : eRaw.length = (reqBox srcInp.orig.buffer).length := by
                          rw [hLenRaw, hSBlen, ← hsbMem.2, hReq.1 sb hsbMem.1]
                        simp [hNonNullOfNonEmpty srcInp.orig.buffer ib eRaw ⟨i, hi', hib'⟩ hLenEq hNoEmp hSubRaw]
                    rw [hTrue] at hAll
                    exact ⟨_, _, hsF, by rw [hFnEq]; exact hAll, by simp [evalExpr_ofBool_truthy]⟩
                  · simp [hIn] at hsF
    | call opId origS attrs =>
      rw [hk] at hsF
      cases hOB : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt 0 o.buffer) with
      | none => simp [hOB] at hsF
      | some outBoxes =>
        rw [hOB] at hsF
        obtain ⟨sinp, hsinp, hsm⟩ := List.mem_flatMap.mp hsF
        cases hfb : ap.spec.findBuffer? sinp.orig.buffer with
        | none => simp [hfb] at hsm
        | some b =>
          rw [hfb] at hsm
          cases hcb : b.constant with
          | none => simp [hcb] at hsm
          | some cb =>
            simp only [hcb, List.mem_singleton] at hsm
            have hOBSafe : ∀ ob ∈ outBoxes, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) ob := by
              intro ob hob
              obtain ⟨m, hm, hgm⟩ := List.getElem_of_mem hob
              have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
                  xs.mapM g = some ys → xs.length = ys.length ∧
                    ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
                intro α β g xs; induction xs with
                | nil => intro ys h; simp [List.mapM_nil, pure] at h; subst h; exact ⟨rfl, fun _ _ _ h => by simp at h⟩
                | cons x xr ih =>
                  intro ys h; simp only [List.mapM_cons, bind, Option.bind, pure] at h
                  cases hx : g x with | none => simp [hx] at h | some y =>
                  simp only [hx] at h
                  cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
                  simp only [hxr, Option.some.injEq] at h; subst h
                  obtain ⟨hlr, hallr⟩ := ih hxr
                  refine ⟨by simp [hlr], fun idx a b' ha' hb' => ?_⟩
                  cases idx with
                  | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
                  | succ idx' => exact hallr idx' a b' (by simpa using ha') (by simpa using hb')
              obtain ⟨hLenOB, hAllOB⟩ := hAux hOB
              have hmO : m < sf.orig.outputs.length := by omega
              obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hmO)
              have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
              obtain ⟨box', hbox', _, hSafe', _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
              have hEqOb := hAllOB m _ ob (List.getElem?_eq_getElem hmO) (by rw [List.getElem?_eq_getElem hm, hgm])
              rw [hboMem.2, hEqOb, Option.some.injEq] at hbox'; subst box'; exact hSafe'
            have hRawS := boxSafe_true_of_scope (computeInputBounds_safe_scope ha h0Lt hsf hsinp hOBSafe)
            obtain ⟨eRaw, hEvRaw, hLenRaw, hSubRaw⟩ := hRawEvalSub sf hsf outBoxes hOB sinp hsinp
            obtain ⟨bEmpR, hEmpREv, hEmpRIff⟩ := evalExpr_boxIsEmptyExpr (td := fun _ => true) (st := st) hRawS hEvRaw
            obtain ⟨bCov, hCovEv, hCovIff⟩ := evalExpr_boxCoveredByConstBufExpr (td := fun _ => true) (st := st) cb hRawS hEvRaw
            have hAll := evalExpr_or_bool hEmpREv hCovEv
            have hTrue : (bEmpR || bCov) = true := by
              cases hbE : bEmpR with
              | true => rfl
              | false =>
                simp only [Bool.false_or]
                have hNoEmp : ∀ (d : Nat) (lo hi : Int), eRaw[d]? = some (some lo, some hi) → ¬ hi < lo := by
                  intro d lo hi hget hlt
                  have := hEmpRIff.mpr ⟨d, lo, hi, hget, hlt⟩; rw [hbE] at this; simp at this
                rw [hSpec] at hfb
                have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
                obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hsinp
                have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
                obtain ⟨hOrigK, hLenB, _⟩ := (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
                  (by rw [List.getElem?_eq_getElem hk', hgk]) (List.getElem?_eq_getElem hkO)
                obtain ⟨b', hfb', hLeLen, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sf.orig.inputs[k] (List.getElem_mem hkO)
                rw [← hOrigK, hfb, Option.some.injEq] at hfb'; subst b'
                have hReqLen : (reqBox sinp.orig.buffer).length = b.dims.length := by
                  rw [← hbMem.2]; exact hReq.1 b hbMem.1
                rw [hCovIff]
                intro d oi hGetD
                have hdLt : d < (reqBox sinp.orig.buffer).length := by
                  have := (List.getElem?_eq_some_iff.mp hGetD).1; omega
                have hGetC := List.getElem?_eq_getElem hdLt
                set civ := (reqBox sinp.orig.buffer)[d]
                rcases hSubRaw d oi civ hGetD hGetC with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
                · exfalso
                  have hEqO : oi = (some lo, some hi) := by
                    rcases oi with ⟨a, b'⟩; simp at h1 h2; rw [h1, h2]
                  exact hNoEmp d lo hi (hEqO ▸ hGetD) hlt
                · obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl
                  obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
                  have hEqO : oi = (some loA, some hiA) := by
                    rcases oi with ⟨a, b'⟩; simp at h1' h2'; rw [h1', h2']
                  have hNotLt := hNoEmp d loA hiA (hEqO ▸ hGetD)
                  have hCB := hConstCov b cb hbMem.1 hcb d civ (hbMem.2.symm ▸ hGetC)
                  simp only [BufferCoversOptInterval, BufferVal.ofConst, BufferVal.dim] at hCB
                  rcases hCB with ⟨lo', hi', ha1, ha2, hlt⟩ | hStr0 | ⟨hCovLo, hCovHi⟩
                  · simp at ha1 ha2; subst lo'; subst hi'; omega
                  · exact Or.inl hStr0
                  · right
                    exact ⟨⟨loA, h1', Int.le_trans (hCovLo civ.min rfl) hle1⟩,
                           ⟨hiA, h2', Int.le_trans hle2 (hCovHi civ.max rfl)⟩⟩
            rw [hTrue] at hAll
            exact ⟨_, _, hsm, by rw [hFnEq]; exact hAll, by simp [evalExpr_ofBool_truthy]⟩

/-- Soundness of `addInputChecks`: all checks are pure, so `body` runs from the same state `st`. -/
theorem addInputChecks_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {rtEnv : RuntimeOpEnv} {env : Env}
    {body : Stmt} {st st' : RuntimeState}
    (hEval : EvalStmt rtEnv env st (addInputChecks ap body) (.ok st')) :
    EvalStmt rtEnv env st body (.ok st') := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  unfold addInputChecks at hEval
  by_cases hNC : ap.spec.options.noChecks = true
  · simp only [hNC, ↓reduceIte] at hEval; exact hEval
  · simp only [hNC, Bool.false_eq_true, ↓reduceIte] at hEval
    split at hEval
    · exact hEval
    · obtain ⟨st₁, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
      have hPure : ∀ s ∈ (ap.spec.inputs.flatMap fun v =>
          match getBoxAssoc ap.rootReqBounds v with
          | none => []
          | some rqBox =>
            (rqBox.zipIdx).map fun (iv, d) =>
              let emptyG := intervalEmptyGuardExpr iv
              let bcastG := Expr.eq (.bufStride v d) (.const 0)
              let loOk := match iv.min with | some lo => Expr.le (.bufMin v d) lo | none => .const 1
              let hiOk := match iv.max with | some hi => Expr.le hi (.bufMax v d) | none => .const 1
              Stmt.check (.or emptyG (.or bcastG (.and loOk hiOk)))),
          ∃ c, s = .check c ∧ isPureExpr c = true := by
        intro s hs
        obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
        cases hRq : getBoxAssoc ap.rootReqBounds v with
        | none => simp [hRq] at hsV
        | some rqBox =>
          rw [hRq] at hsV
          obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
          obtain ⟨b, hfb, _⟩ := hv.inputs_valid v (hSpec ▸ hvIn)
          have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          obtain ⟨rqBox', hRq', _, hSafe, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ (hSpec ▸ hvIn)))
          rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
          have hiv : iv ∈ rqBox := by
            obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
            have hk' : k < rqBox.length := by simpa using hk
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
            rw [← hgk.1]; exact List.getElem_mem hk'
          have hIvS := intervalSafe_true_of_scope (hSafe iv hiv)
          refine ⟨_, rfl, ?_⟩
          simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
          refine ⟨isPureExpr_intervalEmptyGuardExpr hIvS, ?_, ?_⟩
          · cases hm : iv.min with | none => rfl | some eLo => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 eLo hm).1]
          · cases hM : iv.max with | none => rfl | some eHi => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 eHi hM).1]
      obtain ⟨hst₁, _⟩ := evalStmts_checks_sound hPure hChks
      subst st₁; exact hBody

/-- Completeness of `addInputChecks`: under `ReqBoxValid` and `BufferCoversOptInterval`, every
    input bounds check evaluates cleanly to `1`. -/
theorem addInputChecks_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    (hRun : analyzePipeline spec ap.resolved = .ok ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv sanEnv env : Env} {inBufs outBufs : List BufferVal} {reqBox : Var → Box}
    {body : Stmt} {st st' : RuntimeState}
    (hSan : ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v)
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hInLk : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env.lookupBuf v = some ib)
    (hOutLkRoot : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → rootEnv.lookupBuf v = some ob)
    (hReq : ReqBoxValid opEnv.exprFns spec rootEnv reqBox)
    (hInCov : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib →
      ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
        BufferCoversOptInterval ib d (some iv.min, some iv.max))
    (hBody : EvalStmt rtEnv env st body (.ok st')) :
    EvalStmt rtEnv env st (addInputChecks ap body) (.ok st') := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have hFnEq : rtEnv.exprFns = opEnv.exprFns := hRef.exprFns_eq
  unfold addInputChecks
  by_cases hNC : ap.spec.options.noChecks = true
  · simp only [hNC, ↓reduceIte]; exact hBody
  · simp only [hNC, Bool.false_eq_true, ↓reduceIte]
    split
    · exact hBody
    · rw [evalStmt_mkBlock_ok_snoc_iff]
      refine ⟨st, evalStmts_checks_complete st ?_, hBody⟩
      have hExtOutBufs : ∀ v ∈ spec.outputs, ∃ ob, rootEnv.lookupBuf v = some ob := by
        intro v hvOut
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
        exact ⟨outBufs[j]'(by omega), hOutLkRoot j v _ (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem (by omega))⟩
      have hRqMono := (analyze_mono_reqBox hv hRun hSan hExtOutBufs hReq).2.1
      intro s hs
      obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
      cases hRq : getBoxAssoc ap.rootReqBounds v with
      | none => simp [hRq] at hsV
      | some rqBox =>
        rw [hRq] at hsV
        obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
        have hvInS : v ∈ spec.inputs := hSpec ▸ hvIn
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hvInS
        have hi' : spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
        have hib' : inBufs[i]? = some (inBufs[i]'(by omega)) := List.getElem?_eq_getElem (by omega)
        set ib := inBufs[i]'(by omega)
        have hLk := hInLk i v ib hi' hib'
        obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hvInS
        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        obtain ⟨rqBox', hRq', hLenRq, hSafeRq, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ hvInS))
        rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
        have hk' : k < rqBox.length := by simpa using hk
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        rcases hgk with ⟨hivEq, hdEq⟩; simp only [Nat.zero_add] at hdEq; subst hdEq
        have hGetRq : rqBox[k]? = some iv := by rw [List.getElem?_eq_getElem hk', hivEq]
        have hReqLen : (reqBox v).length = b.dims.length := by rw [← hbMem.2]; exact hReq.1 b hbMem.1
        have hkReq : k < (reqBox v).length := by omega
        have hGetC := List.getElem?_eq_getElem hkReq
        set civ := (reqBox v)[k]
        obtain ⟨oi, hEvSan, hSub⟩ := (hRqMono b hbMem.1 (Or.inl (hbMem.2 ▸ hvInS)) rqBox (hbMem.2 ▸ hRq)).2 k iv civ
          hGetRq (hbMem.2.symm ▸ hGetC)
        have hIvS := hSafeRq iv (List.mem_of_getElem? hGetRq)
        have hEvEnv : evalPureInterval opEnv.exprFns env iv = .ok oi := by
          rw [evalPureInterval_agreeOn_scope hIvS hAg0]; exact hEvSan
        obtain ⟨bEmpI, hEmpEv, hEmpIff⟩ := evalExpr_intervalEmptyGuardExpr (td := fun _ => true) (st := st)
          (intervalSafe_true_of_scope hIvS) hEvEnv
        have hBcast : evalExpr opEnv.exprFns (fun _ => true) env st (.eq (.bufStride v k) (.const 0)) =
            .ok (.int (ofBool (decide ((ib.dim k).stride = 0))), st) := by
          simp [Expr.eq, Expr.bufStride, evalExpr, hLk, evalBufField, evalBinOp, evalIntBinOp, bind, Except.bind]
          congr 1
        rcases oi with ⟨lo?, hi?⟩
        obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff opEnv.exprFns env iv lo? hi?).mp hEvEnv
        have hLoE : ∃ bLo : Bool,
            evalExpr opEnv.exprFns (fun _ => true) env st
              (match iv.min with | some lo => Expr.le (.bufMin v k) lo | none => .const 1) =
              .ok (.int (ofBool bLo), st) ∧
            (bLo = true ↔ ∀ lo, lo? = some lo → (ib.dim k).min ≤ lo) := by
          cases hm : iv.min with
          | none =>
            rw [hm] at hLo; cases lo? with
            | none => exact ⟨true, by simp [evalExpr, ofBool], by simp⟩
            | some _ => simp [OptEndpointEval] at hLo
          | some eLo =>
            rw [hm] at hLo; cases lo? with
            | none => simp [OptEndpointEval] at hLo
            | some vLo =>
              dsimp only [OptEndpointEval] at hLo
              have heLo := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.1 eLo hm).1 hLo
              refine ⟨decide ((ib.dim k).min ≤ vLo), ?_, by simp⟩
              simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le)
                (by simp [Expr.bufMin, evalExpr, hLk, evalBufField]) heLo
        have hHiE : ∃ bHi : Bool,
            evalExpr opEnv.exprFns (fun _ => true) env st
              (match iv.max with | some hi => Expr.le hi (.bufMax v k) | none => .const 1) =
              .ok (.int (ofBool bHi), st) ∧
            (bHi = true ↔ ∀ hi, hi? = some hi → hi ≤ (ib.dim k).max) := by
          cases hM : iv.max with
          | none =>
            rw [hM] at hHi; cases hi? with
            | none => exact ⟨true, by simp [evalExpr, ofBool], by simp⟩
            | some _ => simp [OptEndpointEval] at hHi
          | some eHi =>
            rw [hM] at hHi; cases hi? with
            | none => simp [OptEndpointEval] at hHi
            | some vHi =>
              dsimp only [OptEndpointEval] at hHi
              have heHi := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hIvS.2 eHi hM).1 hHi
              refine ⟨decide (vHi ≤ (ib.dim k).max), ?_, by simp⟩
              simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) heHi
                (by simp [Expr.bufMax, evalExpr, hLk, evalBufField])
        obtain ⟨bLo, heLo, hIffLo⟩ := hLoE
        obtain ⟨bHi, heHi, hIffHi⟩ := hHiE
        have hAll := evalExpr_or_bool hEmpEv (evalExpr_or_bool hBcast (evalExpr_and_bool heLo heHi))
        have hTrue : (bEmpI || (decide ((ib.dim k).stride = 0) || (bLo && bHi))) = true := by
          rcases hSub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
          · have hE := hEmpIff.mpr ⟨lo, hi, h1, h2, hlt⟩; simp [hE]
          · rcases hInCov i v ib hi' hib' k civ hGetC with ⟨lo', hi', ha1, ha2, hlt⟩ | hStr0 | ⟨hCovLo, hCovHi⟩
            · simp at ha1 ha2; subst lo'; subst hi'
              obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl
              obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
              have hE := hEmpIff.mpr ⟨loA, hiA, h1', h2', by omega⟩; simp [hE]
            · simp [hStr0]
            · have hbLo : bLo = true := hIffLo.mpr fun lo hlo => by
                obtain ⟨loA, h1', hle1⟩ := hLoS civ.min rfl
                rw [hlo, Option.some.injEq] at h1'; subst loA
                exact Int.le_trans (hCovLo civ.min rfl) hle1
              have hbHi : bHi = true := hIffHi.mpr fun hi hhi => by
                obtain ⟨hiA, h2', hle2⟩ := hHiS civ.max rfl
                rw [hhi, Option.some.injEq] at h2'; subst hiA
                exact Int.le_trans hle2 (hCovHi civ.max rfl)
              simp [hbLo, hbHi]
        rw [hTrue] at hAll
        exact ⟨_, _, rfl, by rw [hFnEq]; exact hAll, by simp [evalExpr_ofBool_truthy]⟩

/-- Every statement emitted by `checkBufferStmts` is a pure `.check`. -/
theorem checkBufferStmts_pure (spec : PipelineSpec) (v : Var) :
    ∀ s ∈ checkBufferStmts spec v, ∃ c, s = .check c ∧ isPureExpr c = true := by
  intro s hs
  unfold checkBufferStmts at hs
  cases hfb : spec.findBuffer? v with
  | none => simp [hfb] at hs
  | some b =>
    simp only [hfb, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl
    · exact ⟨_, rfl, rfl⟩
    · exact ⟨_, rfl, rfl⟩
    · exact ⟨_, rfl, rfl⟩

/-- Completeness of `checkBufferStmts`: succeeds without changing state when `env.lookupBuf v = some bv`
    with matching rank and `bv.validate = true`. -/
theorem checkBufferStmts_complete {rtEnv : RuntimeOpEnv} {spec : PipelineSpec} {env : Env}
    {st : RuntimeState} {v : Var} {b : BufferExpr} {bv : BufferVal}
    (hfb : spec.findBuffer? v = some b)
    (hlk : env.lookupBuf v = some bv)
    (hrank : bv.rank = b.dims.length)
    (hval : bv.validate = true) :
    EvalStmts rtEnv env st (checkBufferStmts spec v) (.ok st) := by
  unfold checkBufferStmts
  rw [hfb]
  apply evalStmts_checks_complete st
  intro s hs
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
  rcases hs with rfl | rfl | rfl
  · refine ⟨_, .int 1, rfl, ?_, rfl⟩
    have hvE : env v = some (.buf bv) := by
      unfold Env.lookupBuf at hlk
      cases h : env v with
      | none => simp [h] at hlk
      | some val => cases val <;> simp_all [RuntimeVal.asBuf?]
    simp [Expr.ne, evalExpr, hvE, evalBinOp, bind, Except.bind]
  · refine ⟨_, .int 1, rfl, ?_, rfl⟩
    simp [Expr.eq, Expr.bufRank, evalExpr, hlk, evalBufField, evalBinOp, evalIntBinOp, hrank, ofBool, bind, Except.bind]
  · refine ⟨_, .int 1, rfl, ?_, rfl⟩
    simp [Expr.validateBuffer, evalExpr, hlk, hval, ofBool]

/-- Every statement emitted by `checkBufferConstraintStmts` for an external buffer is a pure `.check`. -/
theorem checkBufferConstraintStmts_pure {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {v : Var} (hvExt : v ∈ spec.inputs ++ spec.outputs) (isOut : Bool) :
    ∀ s ∈ checkBufferConstraintStmts spec v isOut, ∃ c, s = .check c ∧ isPureExpr c = true := by
  intro s hs
  unfold checkBufferConstraintStmts at hs
  cases hfb : spec.findBuffer? v with
  | none => simp [hfb] at hs
  | some b =>
    simp only [hfb, List.mem_append, List.mem_singleton] at hs
    obtain ⟨hpES, hpDims⟩ := hv.ext_buf_exprs_pure v hvExt b hfb
    rcases hs with rfl | hsDim
    · exact ⟨_, rfl, by simp [Expr.eq, Expr.bufElemSize, isPureExpr, hpES]⟩
    · obtain ⟨⟨de, d⟩, hmem, hsD⟩ := List.mem_flatMap.mp hsDim
      have hde : de ∈ b.dims := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
        have hk' : k < b.dims.length := by simpa using hk
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        rw [← hgk.1]; exact List.getElem_mem hk'
      obtain ⟨hpMin, hpMax, hpStr, hpFold⟩ := hpDims de hde
      simp only [List.mem_append] at hsD
      rcases hsD with (((h1 | h2) | h3) | h4) | h5
      · cases hm : de.bounds.min with
        | none => simp [hm] at h1
        | some e => simp only [hm, List.mem_singleton] at h1; exact ⟨_, h1, by simp [Expr.eq, Expr.bufMin, isPureExpr, hpMin e hm]⟩
      · cases hM : de.bounds.max with
        | none => simp [hM] at h2
        | some e => simp only [hM, List.mem_singleton] at h2; exact ⟨_, h2, by simp [Expr.eq, Expr.bufMax, isPureExpr, hpMax e hM]⟩
      · cases hS : de.stride with
        | none => simp [hS] at h3
        | some e =>
          simp only [hS, List.mem_singleton] at h3
          exact ⟨_, h3, by simp [Expr.orElse, List.map, Expr.eq, Expr.bufExtent, Expr.add, Expr.sub, Expr.bufMax, Expr.bufMin, Expr.bufStride, isPureExpr, isPureIntrinsic, isPureExprOptList, hpStr e hS]⟩
      · cases hF : de.foldFactor with
        | none => simp [hF] at h4
        | some e =>
          simp only [hF, List.mem_singleton] at h4
          exact ⟨_, h4, by simp [Expr.orElse, List.map, Expr.eq, Expr.bufExtent, Expr.add, Expr.sub, Expr.bufMax, Expr.bufMin, Expr.bufFoldFactor, isPureExpr, isPureIntrinsic, isPureExprOptList, hpFold e hF]⟩
      · cases isOut with
        | false => simp at h5
        | true => simp only [↓reduceIte, List.mem_singleton] at h5; exact ⟨_, h5, rfl⟩

/-- Completeness of `checkBufferConstraintStmts`: succeeds without changing state under
    `SatisfiesBufferConstraint`. -/
theorem checkBufferConstraintStmts_complete {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {sched : ResolvedSchedule} (hv : ResolvedValid spec sched)
    {env : Env} {st : RuntimeState} {v : Var} {b : BufferExpr} {bv : BufferVal} {isOut : Bool}
    (hvExt : v ∈ spec.inputs ++ spec.outputs)
    (hfb : spec.findBuffer? v = some b)
    (hlk : env.lookupBuf v = some bv)
    (hSat : SatisfiesBufferConstraint rtEnv.exprFns env b bv isOut) :
    EvalStmts rtEnv env st (checkBufferConstraintStmts spec v isOut) (.ok st) := by
  obtain ⟨_, _, hES, hDims⟩ := hSat
  obtain ⟨hpES, hpDims⟩ := hv.ext_buf_exprs_pure v hvExt b hfb
  unfold checkBufferConstraintStmts
  rw [hfb]
  apply evalStmts_checks_complete st
  intro s hs
  simp only [List.mem_append, List.mem_singleton] at hs
  rcases hs with rfl | hsDim
  · have hEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) hpES hES
    refine ⟨_, .int 1, rfl, ?_, rfl⟩
    have hA : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufElemSize v) = .ok (.int bv.elemSize, st) := by
      simp [Expr.bufElemSize, evalExpr, hlk, evalBufField]
    have hBin := evalExpr_binOp_int (op := .eq) hA hEv
    simpa [Expr.eq, evalIntBinOp, ofBool] using hBin
  · obtain ⟨⟨de, d⟩, hmem, hsD⟩ := List.mem_flatMap.mp hsDim
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem
    have hk' : k < b.dims.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
    rcases hgk with ⟨hdeEq, hdEq⟩; simp only [Nat.zero_add] at hdEq; subst hdEq
    have hGetD : b.dims[k]? = some de := by rw [List.getElem?_eq_getElem hk', hdeEq]
    obtain ⟨hMin, hMax, hStr, hFold, hOutF⟩ := hDims k de hGetD
    obtain ⟨hpMin, hpMax, hpStr, hpFold⟩ := hpDims de (List.mem_of_getElem? hGetD)
    have hEvExt : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufExtent v k) =
        .ok (.int ((bv.dim k).max - (bv.dim k).min + 1), st) := by
      have h1 : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufMax v k) = .ok (.int (bv.dim k).max, st) := by
        simp [Expr.bufMax, evalExpr, hlk, evalBufField]
      have h2 : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufMin v k) = .ok (.int (bv.dim k).min, st) := by
        simp [Expr.bufMin, evalExpr, hlk, evalBufField]
      have h3 := evalExpr_binOp_int (op := .sub) h1 h2
      have h4 := evalExpr_binOp_int (op := .add) h3 (b := .const 1) (y := 1) (by simp [evalExpr])
      simpa [Expr.bufExtent, Expr.add, Expr.sub, evalIntBinOp] using h4
    have hExtEq1Iff : ((bv.dim k).max - (bv.dim k).min + 1 = 1) ↔ (bv.dim k).extent = 1 := by
      unfold DimVal.extent; split <;> omega
    have hExtLe : (bv.dim k).max - (bv.dim k).min + 1 ≤ (bv.dim k).extent := by
      unfold DimVal.extent; split <;> omega
    simp only [List.mem_append] at hsD
    rcases hsD with (((h1 | h2) | h3) | h4) | h5
    · cases hm : de.bounds.min with
      | none => simp [hm] at h1
      | some e =>
        simp only [hm, List.mem_singleton] at h1
        have hEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hpMin e hm) (hMin e hm)
        refine ⟨_, .int 1, h1, ?_, rfl⟩
        have hA : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufMin v k) = .ok (.int (bv.dim k).min, st) := by
          simp [Expr.bufMin, evalExpr, hlk, evalBufField]
        have hBin := evalExpr_binOp_int (op := .eq) hA hEv
        simpa [Expr.eq, evalIntBinOp, ofBool] using hBin
    · cases hM : de.bounds.max with
      | none => simp [hM] at h2
      | some e =>
        simp only [hM, List.mem_singleton] at h2
        have hEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hpMax e hM) (hMax e hM)
        refine ⟨_, .int 1, h2, ?_, rfl⟩
        have hA : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufMax v k) = .ok (.int (bv.dim k).max, st) := by
          simp [Expr.bufMax, evalExpr, hlk, evalBufField]
        have hBin := evalExpr_binOp_int (op := .eq) hA hEv
        simpa [Expr.eq, evalIntBinOp, ofBool] using hBin
    · cases hS : de.stride with
      | none => simp [hS] at h3
      | some e =>
        simp only [hS, List.mem_singleton] at h3
        refine ⟨_, .int 1, h3, ?_, rfl⟩
        have hEqExt := evalExpr_binOp_int (op := .eq) hEvExt (b := .const 1) (y := 1) (by simp [evalExpr])
        by_cases hExt1 : (bv.dim k).extent = 1
        · have hM1 : (bv.dim k).max - (bv.dim k).min + 1 = 1 := hExtEq1Iff.mpr hExt1
          simp only [Expr.orElse, List.map, evalExpr, evalShortCircuit, bind, Except.bind]
          rw [show Expr.eq (.bufExtent v k) (.const 1) = .binOp .eq (.bufExtent v k) (.const 1) from rfl, hEqExt]
          simp [evalIntBinOp, hM1, ofBool, RuntimeVal.isTruthy]
        · have hMNe1 : ((bv.dim k).max - (bv.dim k).min + 1 == 1) = false :=
            beq_false_of_ne (fun h => hExt1 (hExtEq1Iff.mp h))
          have hEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hpStr e hS) (hStr hExt1 e hS)
          have hA : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufStride v k) = .ok (.int (bv.dim k).stride, st) := by
            simp [Expr.bufStride, evalExpr, hlk, evalBufField]
          have hEqStr := evalExpr_binOp_int (op := .eq) hA hEv
          simp only [Expr.orElse, List.map, evalExpr, evalShortCircuit, bind, Except.bind]
          rw [show Expr.eq (.bufExtent v k) (.const 1) = .binOp .eq (.bufExtent v k) (.const 1) from rfl, hEqExt]
          simp only [evalIntBinOp, hMNe1, ofBool, RuntimeVal.isTruthy, Bool.false_eq_true, Bool.not_false,
            ↓reduceIte]
          rw [show Expr.eq (.bufStride v k) e = .binOp .eq (.bufStride v k) e from rfl, hEqStr]
          simp [evalIntBinOp, ofBool]
    · cases hF : de.foldFactor with
      | none => simp [hF] at h4
      | some e =>
        simp only [hF, List.mem_singleton] at h4
        refine ⟨_, .int 1, h4, ?_, rfl⟩
        have hEqExt := evalExpr_binOp_int (op := .eq) hEvExt (b := .const 1) (y := 1) (by simp [evalExpr])
        by_cases hExt1 : (bv.dim k).extent = 1
        · have hM1 : (bv.dim k).max - (bv.dim k).min + 1 = 1 := hExtEq1Iff.mpr hExt1
          simp only [Expr.orElse, List.map, evalExpr, evalShortCircuit, bind, Except.bind]
          rw [show Expr.eq (.bufExtent v k) (.const 1) = .binOp .eq (.bufExtent v k) (.const 1) from rfl, hEqExt]
          simp [evalIntBinOp, hM1, ofBool, RuntimeVal.isTruthy]
        · have hMNe1 : ((bv.dim k).max - (bv.dim k).min + 1 == 1) = false :=
            beq_false_of_ne (fun h => hExt1 (hExtEq1Iff.mp h))
          have hEv := evalExpr_of_evalPureInt (td := fun _ => true) (st := st) (hpFold e hF) (hFold hExt1 e hF)
          have hA : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufFoldFactor v k) = .ok (.int (bv.dim k).foldFactor, st) := by
            simp [Expr.bufFoldFactor, evalExpr, hlk, evalBufField]
          have hEqFold := evalExpr_binOp_int (op := .eq) hA hEv
          simp only [Expr.orElse, List.map, evalExpr, evalShortCircuit, bind, Except.bind]
          rw [show Expr.eq (.bufExtent v k) (.const 1) = .binOp .eq (.bufExtent v k) (.const 1) from rfl, hEqExt]
          simp only [evalIntBinOp, hMNe1, ofBool, RuntimeVal.isTruthy, Bool.false_eq_true, Bool.not_false,
            ↓reduceIte]
          rw [show Expr.eq (.bufFoldFactor v k) e = .binOp .eq (.bufFoldFactor v k) e from rfl, hEqFold]
          simp [evalIntBinOp, ofBool]
    · cases isOut with
      | false => simp at h5
      | true =>
        simp only [↓reduceIte, List.mem_singleton] at h5
        have hOF := hOutF rfl
        have hEv1 : evalExpr rtEnv.exprFns (fun _ => true) env st (.le (.bufFoldFactor v k) (.const 0)) =
            .ok (.int (ofBool (decide ((bv.dim k).foldFactor ≤ 0))), st) := by
          simp [Expr.le, Expr.bufFoldFactor, evalExpr, hlk, evalBufField, evalBinOp, evalIntBinOp, bind, Except.bind]
        have hEv2 : evalExpr rtEnv.exprFns (fun _ => true) env st (.le (.bufExtent v k) (.bufFoldFactor v k)) =
            .ok (.int (ofBool (decide ((bv.dim k).max - (bv.dim k).min + 1 ≤ (bv.dim k).foldFactor))), st) := by
          have hF : evalExpr rtEnv.exprFns (fun _ => true) env st (.bufFoldFactor v k) = .ok (.int (bv.dim k).foldFactor, st) := by
            simp [Expr.bufFoldFactor, evalExpr, hlk, evalBufField]
          simpa [Expr.le, evalIntBinOp] using evalExpr_binOp_int (op := .le) hEvExt hF
        have hOr := evalExpr_or_bool hEv1 hEv2
        have hTr : (decide ((bv.dim k).foldFactor ≤ 0) || decide ((bv.dim k).max - (bv.dim k).min + 1 ≤ (bv.dim k).foldFactor)) = true := by
          simp only [Bool.or_eq_true, decide_eq_true_eq]
          rcases hOF with hLe0 | hLeF
          · exact Or.inl hLe0
          · exact Or.inr (Int.le_trans hExtLe hLeF)
        rw [hTr] at hOr
        exact ⟨_, _, h5, hOr, by simp [evalExpr_ofBool_truthy]⟩

/-- Helper: binding output coords of `o` preserves `Sanitizer.EnvSoundAt` (from `[]` to `o.dims`). -/
theorem sanEnv_bindOutputCoords_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv : Env}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    {f : Func} (hf : f ∈ spec.funcs) {o : FuncOutput} (ho : o ∈ f.outputs) (c : Coord) :
    ap.sanitizer.EnvSoundAt fnEnv o.dims (bindOutputCoords rootEnv o.dims c) sanEnv (bindOutputCoords sanEnv o.dims c) := by
  have hv := ha.resolved_valid
  obtain ⟨_, _, _, hDisj, _⟩ := hv.funcs_outputs_valid f hf o ho
  have hDimVars : ∀ dv ∈ o.dims, dv.id < ap.sanitizer.initVarId ∧ dv ∉ ap.sanitizer.externalSyms := by
    intro dv hdv
    have hD := hDisj dv hdv
    refine ⟨?_, ?_⟩
    · rw [ha.san_init, hv.nextVarId_eq]; unfold LoopNest.size
      have h1 : dv.id ≤ funcOutputMaxVarId o := by
        unfold funcOutputMaxVarId
        exact foldl_max_mem_le (fun v : Var => v.id) hdv
      have h2 : funcOutputMaxVarId o ≤ funcMaxVarId f := by
        unfold funcMaxVarId
        exact Nat.le_trans (foldl_max_mem_le funcOutputMaxVarId ho)
          (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
      have h3 : funcMaxVarId f ≤ specMaxVarId spec := mem_funcs_le_specMaxVarId hf
      omega
    · rw [ha.san_ext, List.mem_append]; push Not; exact ⟨hD.1, hD.2.1⟩
  -- Fold `Sanitizer.EnvSoundAt.set_local` over `o.dims.zipIdx`.
  suffices ∀ (ps : List (Var × Nat)) (locs : List Var) (rE cE : Env),
      (∀ p ∈ ps, p.1.id < ap.sanitizer.initVarId ∧ p.1 ∉ ap.sanitizer.externalSyms) →
      ap.sanitizer.EnvSoundAt fnEnv locs rE sanEnv cE →
      ap.sanitizer.EnvSoundAt fnEnv (ps.map Prod.fst ++ locs)
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) rE)
        sanEnv
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) cE) by
    have h := this (o.dims.zipIdx) [] rootEnv sanEnv
      (fun p hp => by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
        have hk' : k < o.dims.length := by simpa using hk
        rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        exact hDimVars p.1 (hgk.1 ▸ List.getElem_mem hk')) hSan
    have hMap : (o.dims.zipIdx).map Prod.fst ++ [] = o.dims := by
      simp only [List.append_nil]
      apply List.ext_getElem (by simp)
      intro i h1 h2; simp
    rw [hMap] at h
    exact h
  intro ps
  induction ps with
  | nil => intro locs rE cE _ hs; simpa using hs
  | cons p rest ih =>
    intro locs rE cE hps hs
    have hp := hps p List.mem_cons_self
    have hs1 := hs.set_local hp.1 hp.2 (.int (c.getD p.2 0))
    have hNext := ih (p.1 :: locs) (rE.set p.1 (.int (c.getD p.2 0))) (cE.set p.1 (.int (c.getD p.2 0)))
      (fun q hq => hps q (List.mem_cons_of_mem _ hq)) hs1
    -- Permute `rest.map Prod.fst ++ (p.1 :: locs)` vs `p.1 :: rest.map Prod.fst ++ locs`:
    -- `EnvSoundAt` depends on `locals` only up to membership!
    obtain ⟨hwf, hExtL, hCR, hSR, hRepl⟩ := hNext
    refine ⟨hwf, fun x hx hmem => hExtL x hx (by simp_all), hCR, fun v hvLt hvNL => hSR v hvLt (by simp_all), hRepl⟩

/-- Helper: `bindOutputCoords curEnv o.dims c` agrees with `bindOutputCoords sanEnv o.dims c`
    on every variable in `OkVarAtScope spec sched san 0`. -/
theorem bindOutputCoords_agreeOn_scope0 {spec : PipelineSpec} {sched : ResolvedSchedule} {san : Sanitizer}
    {curEnv sanEnv : Env}
    (hAg0 : ∀ v, OkVarAtScope spec sched san 0 v → curEnv v = sanEnv v)
    (dims : List Var) (c : Coord) :
    ∀ v, OkVarAtScope spec sched san 0 v →
      (bindOutputCoords curEnv dims c) v = (bindOutputCoords sanEnv dims c) v := by
  suffices ∀ (ps : List (Var × Nat)) (e₁ e₂ : Env),
      (∀ v, OkVarAtScope spec sched san 0 v → e₁ v = e₂ v) →
      ∀ v, OkVarAtScope spec sched san 0 v →
        (ps.foldl (fun e (w, i) => e.set w (.int (c.getD i 0))) e₁) v =
        (ps.foldl (fun e (w, i) => e.set w (.int (c.getD i 0))) e₂) v from
    this (dims.zipIdx) curEnv sanEnv hAg0
  intro ps
  induction ps with
  | nil => intro e₁ e₂ h v hv; exact h v hv
  | cons p rest ih =>
    intro e₁ e₂ h v hv
    apply ih
    intro w hw
    by_cases hwp : w = p.1
    · subst w; simp [Env.set]
    · simp [Env.set, beq_false_of_ne hwp, h w hw]
    exact hv

/-- Bridge sanitized `sinp.bounds` evaluated at `bindOutputCoords curEnv o.dims c` to original
    `sinp.orig.bounds` evaluated at `bindOutputCoords rootEnv o.dims c` (for ANY output `o` of `sf`). -/
theorem evalPureBox_sanBounds_eq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {o : FuncOutput} (ho : o ∈ sf.orig.outputs) (c : Coord) :
    evalPureBox fnEnv (bindOutputCoords curEnv o.dims c) sinp.bounds =
      evalPureBox fnEnv (bindOutputCoords rootEnv o.dims c) sinp.orig.bounds := by
  have hv := ha.resolved_valid
  have hfMem := (ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, _, _, _, _, _, _, _, _, hBSafe, hBEq, _, _⟩ :=
    (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
  have hSanO := sanEnv_bindOutputCoords_sound ha hSan hfMem ho c
  -- Transfer `EnvSoundAt` from `o.dims` to `(sf.orig.outputs.head?.map (·.dims)).getD []` via `hv.funcs_dims_homog`!
  have hSanHead : ap.sanitizer.EnvSoundAt fnEnv ((sf.orig.outputs.head?.map (·.dims)).getD [])
      (bindOutputCoords rootEnv o.dims c) sanEnv (bindOutputCoords sanEnv o.dims c) := by
    cases hOuts : sf.orig.outputs with
    | nil => exact False.elim (hv.funcs_outputs_nonempty sf.orig hfMem hOuts)
    | cons o0 orest =>
      have ho0 : o0 ∈ sf.orig.outputs := by simp [hOuts]
      obtain ⟨hwf, hExtL, hCR, hSR, hRepl⟩ := hSanO
      refine ⟨hwf, fun x hx hmem => hExtL x hx (hv.funcs_dims_homog sf.orig hfMem o ho o0 ho0 x hmem),
        hCR, fun v hvLt hvNL => hSR v hvLt (fun hmem => hvNL (hv.funcs_dims_homog sf.orig hfMem o0 ho0 o ho v hmem)),
        hRepl⟩
  rw [evalPureBox_agreeOn_scope hBSafe (bindOutputCoords_agreeOn_scope0 hAg0 o.dims c)]
  rw [hOrigK]
  exact hBEq hSanHead

/-- Per-dimension soundness of `computeInputBounds` (does not require other dimensions of
    `computeInputBounds` to evaluate cleanly — critical for constant buffers with broadcast dims). -/
theorem computeInputBounds_dim_sound {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {inp : FuncInput} {outBoxes : List BoxExpr}
    {evalOutBoxes : List (List (Option Int × Option Int))}
    (hLen : outBoxes.length = f.outputs.length)
    (hEvalLen : evalOutBoxes.length = outBoxes.length)
    (hBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesEval : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxes[k]? = some ob → evalOutBoxes[k]? = some eob →
      evalPureBox fnEnv ρ ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi))
    (hBoundsSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hCropSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {j : Nat} {o : FuncOutput} {eob : List (Option Int × Option Int)}
    (ho : f.outputs[j]? = some o)
    (heob : evalOutBoxes[j]? = some eob)
    (hDimsUnique : o.dims.Nodup)
    (hAllDimVarsInO : ∀ o' ∈ f.outputs, ∀ v ∈ o'.dims, v ∈ o.dims)
    (hDimsInRange : ∀ d < o.dims.length, unslicedDim inp.outputSlice d < eob.length)
    {c : Coord} (hc : MathBuf.CoordInOptBox eob c)
    {d : Nat} {ib compIv : IntervalExpr} {reqIv outIv : Option Int × Option Int} {x : Int}
    (hib : inp.bounds[d]? = some ib)
    (hcomp : (computeInputBounds f inp outBoxes)[d]? = some compIv)
    (hReq : evalPureInterval fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) ib = .ok reqIv)
    (hCrop : ∀ ic, inp.inputCrop[d]? = some ic → (ic.min.isSome || ic.max.isSome) = true →
      ∃ cropIv, evalPureInterval fnEnv ρ ic = .ok cropIv ∧ OptIntervalContains cropIv x)
    (hxReq : OptIntervalContains reqIv x)
    (hOut : evalPureInterval fnEnv ρ compIv = .ok outIv) :
    OptIntervalContains outIv x := by
  let dimEnv := collectSymOutputDimEnv f inp.outputSlice outBoxes
  let ρ' := bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)
  have hNodup := collectSymOutputDimEnv_nodup f inp.outputSlice outBoxes
  have hDimSafe := collectSymOutputDimEnv_safe hBoxesSafe (f := f) (slices := inp.outputSlice)
  -- Every dim variable in `dimEnv` is bound in `ρ'` to a value inside its `dimEnv` interval.
  -- Prove by lifting through a 1-dim dummy `FuncInput` calling `computeInputBounds_sound`!
  let dummyInp : FuncInput :=
    { buffer := inp.buffer
      bounds := [ib]
      inputCrop := match inp.inputCrop[d]? with | some ic => [ic] | none => []
      outputCrop := []
      outputSlice := inp.outputSlice }
  have hCompEq : compIv = boundsOfIntervalWithCrop dimEnv ib inp.inputCrop[d]? := by
    unfold computeInputBounds at hcomp
    have hdLt : d < inp.bounds.length := (List.getElem?_eq_some_iff.mp hib).1
    rw [List.getElem?_map, List.getElem?_eq_getElem (by simp [hdLt]), List.getElem_zipIdx] at hcomp
    have hIbEq : inp.bounds[d] = ib := Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hib])
    simp only [Nat.zero_add, hIbEq, Option.map_some, Option.some.injEq] at hcomp
    exact hcomp.symm
  have hDummyComp : evalPureBox fnEnv ρ (computeInputBounds f dummyInp outBoxes) = .ok [outIv] := by
    have hEq : computeInputBounds f dummyInp outBoxes = [compIv] := by
      unfold computeInputBounds
      simp only [dummyInp, List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, List.cons.injEq, and_true]
      rw [hCompEq]
      cases hcd : inp.inputCrop[d]? <;> rfl
    rw [hEq]; simp [evalPureBox, List.mapM_cons, List.mapM_nil, hOut, bind, Except.bind, pure, Except.pure]
  have hDummyCrop : ∃ cropBox, evalPureBox fnEnv ρ dummyInp.inputCrop = .ok cropBox ∧
      MathBuf.CoordInOptBox cropBox [x] := by
    cases hcd : inp.inputCrop[d]? with
    | none => exact ⟨[], by simp [dummyInp, hcd, evalPureBox, pure, Except.pure], fun _ _ _ h => by simp at h⟩
    | some ic =>
      by_cases hCon : (ic.min.isSome || ic.max.isSome) = true
      · obtain ⟨cropIv, hEvC, hxC⟩ := hCrop ic hcd hCon
        refine ⟨[cropIv], by simp [dummyInp, hcd, evalPureBox, List.mapM_cons, List.mapM_nil, hEvC, bind, Except.bind, pure, Except.pure], ?_⟩
        intro k lo? hi? hk
        cases k with
        | zero => simp at hk; rcases hk with rfl; exact hxC
        | succ _ => simp at hk
      · have hMinN : ic.min = none := by cases hm : ic.min <;> simp_all
        have hMaxN : ic.max = none := by cases hM : ic.max <;> simp_all
        refine ⟨[(none, none)], by simp [dummyInp, hcd, evalPureBox, List.mapM_cons, List.mapM_nil, evalPureInterval, hMinN, hMaxN, bind, Except.bind, pure, Except.pure], ?_⟩
        intro k lo? hi? hk
        cases k with
        | zero => simp at hk; rcases hk with ⟨rfl, rfl⟩; simp
        | succ _ => simp at hk
  obtain ⟨cropBox, hEvCrop, hxCrop⟩ := hDummyCrop
  have hRes := computeInputBounds_sound hLen hEvalLen hBoxesSafe hBoxesEval
    (inp := dummyInp)
    (fun iv hiv => by simp [dummyInp] at hiv; subst iv; exact hBoundsSafe ib (List.mem_of_getElem? hib))
    (fun ic hic => by
      cases hcd : inp.inputCrop[d]? with
      | none => simp [dummyInp, hcd] at hic
      | some ic' => simp [dummyInp, hcd] at hic; subst ic; exact hCropSafe ic' (List.mem_of_getElem? hcd))
    ho heob hDimsUnique hAllDimVarsInO hDimsInRange hc
    (reqBox := [reqIv]) (by simp [dummyInp, evalPureBox, List.mapM_cons, List.mapM_nil, hReq, bind, Except.bind, pure, Except.pure])
    hEvCrop hDummyComp (cIn := [x])
    (fun k lo? hi? hk => by cases k with | zero => simp at hk; subst hk; exact hxReq | succ _ => simp at hk)
    hxCrop
  exact hRes 0 outIv.1 outIv.2 rfl

/-- Helper: `evalPureBox` on `List.replicate n emptyIntervalExpr` always succeeds cleanly. -/
theorem evalPureBox_replicate_empty (fnEnv : PureExprEnv) (env : Env) :
    ∀ n : Nat, evalPureBox fnEnv env (List.replicate n emptyIntervalExpr) =
      .ok (List.replicate n (some 1, some 0))
  | 0 => rfl
  | n + 1 => by
    simp only [List.replicate_succ, evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure]
    have hE : evalPureInterval fnEnv env emptyIntervalExpr = .ok (some 1, some 0) := by
      simp [emptyIntervalExpr, evalPureInterval, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
    have ih := evalPureBox_replicate_empty fnEnv env n
    simp only [evalPureBox] at ih
    rw [hE, ih]

/-- Helper: for an unconsumed internal buffer `b`, `scopeBoundsAt s b.sym` evaluates cleanly
    at every ancestor `s` of `r` (when `curEnv` binds loop vars & evaluates steps for ancestors of `r`). -/
theorem scopeBounds_unconsumed_eval {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hni : b.sym ∉ spec.inputs) (hno : b.sym ∉ spec.outputs) (hnc : b.constant.isNone = true)
    (hUncon : ∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hAncLV : ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
      (∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ap.findScope? a = some sa → ∃ stp : Int, evalPureInt fnEnv curEnv sa.step = .ok stp) :
    ∀ s, spec.loops.Ancestor s r →
      ∀ box, ap.scopeBoundsAt s b.sym = some box → ∃ eBox, evalPureBox fnEnv curEnv box = .ok eBox := by
  have hv := ha.resolved_valid
  intro s
  induction s using Nat.strong_induction_on with
  | ind s ih =>
    intro hSAnc box hBox
    by_cases hs0 : s = 0
    · subst s
      have h0 := ha.rootBounds_unconsumed b hb hni hno hnc hUncon
      rw [h0, Option.some.injEq] at hBox; subst box
      exact ⟨_, evalPureBox_replicate_empty fnEnv curEnv b.dims.length⟩
    · have hs1 : 1 ≤ s := Nat.pos_of_ne_zero hs0
      have hsLt : s < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hSAnc
      have hParLtS : spec.loops.parentOf s < s := LoopNest.parentOf_lt hv.tree_wf hs0 hsLt
      have hParLt : spec.loops.parentOf s < spec.loops.size := Nat.lt_trans hParLtS hsLt
      have hParAncR : spec.loops.Ancestor (spec.loops.parentOf s) r :=
        LoopNest.Ancestor.trans (LoopNest.Ancestor.step hs0 (LoopNest.Ancestor.refl _)) hSAnc
      obtain ⟨sa, _, hFindSa, _, _, hLvEq, _, _, _, _, _⟩ := ha.scopes_complete s hs1 hsLt
      obtain ⟨parBox, hPar, _, hParSafe, hParBnd⟩ := ha.scopeBounds_complete (spec.loops.parentOf s) hParLt b hb
      obtain ⟨_, hTiled, _, _, hUnconLoop⟩ := ha.scopeBounds_rel_parent s hs1 hsLt sa hFindSa b hb parBox box hPar hBox
      obtain ⟨ePar, hEvPar⟩ := ih (spec.loops.parentOf s) hParLtS hParAncR parBox hPar
      by_cases hIsTiled : ∃ dim, (b.sym, dim) ∈ ap.resolved.loopCrops s
      · obtain ⟨dim, hDim⟩ := hIsTiled
        obtain ⟨piv, hpiv, hBoxEq⟩ := hTiled dim hDim
        rw [hBoxEq]
        obtain ⟨⟨lvVal, hLv⟩, hStp⟩ := hAncLV s hs1 hSAnc
        obtain ⟨stpVal, hStpEv⟩ := hStp sa hFindSa
        have hTileEv : evalPureInterval fnEnv curEnv
            ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ =
            .ok (some lvVal, some (lvVal + stpVal - 1)) := by
          rw [evalPureInterval_iff]
          have hLvEv : evalPureInt fnEnv curEnv (.var sa.loopVar) = .ok lvVal := by
            simp [evalPureInt, evalPureExpr, evalExpr, hLvEq, hLv, Except.map, bind, Except.bind]
          have hHiEv : evalPureInt fnEnv curEnv (.sub (.add (.var sa.loopVar) sa.step) (.const 1)) =
              .ok (lvVal + stpVal - 1) := by
            obtain ⟨_, _, hFS', _, _, _, hStSafe, _⟩ := ha.scopes_complete s hs1 hsLt
            rw [hFindSa, Option.some.injEq] at hFS'; subst hFS'
            have h1 := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) rfl hLvEv
            have h2 := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hStSafe.1 hStpEv
            have h3 := evalExpr_binOp_int (op := .add) h1 h2
            have h4 := evalExpr_binOp_int (op := .sub) h3 (b := .const 1) (y := 1) (by simp [evalExpr])
            simp [evalPureInt, evalPureExpr, Expr.sub, Expr.add, h4, evalIntBinOp, Except.map, bind, Except.bind]
          exact ⟨hLvEv, hHiEv⟩
        obtain ⟨_, hMapPar⟩ := evalPureBox_getElem?_ok hEvPar
        obtain ⟨oiP, _, hEvPiv⟩ := hMapPar dim piv hpiv
        have hPivBnd := List.all_eq_true.mp (hParBnd hni) piv (List.mem_of_getElem? hpiv)
        simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hPivBnd
        rcases hPivBnd with ⟨⟨eLo, hm⟩, ⟨eHi, hM⟩⟩
        rcases oiP with ⟨lo?, hi?⟩
        obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv curEnv piv lo? hi?).mp hEvPiv
        rw [hm] at hLo; rw [hM] at hHi
        cases lo? with | none => simp [OptEndpointEval] at hLo | some pLo =>
        cases hi? with | none => simp [OptEndpointEval] at hHi | some pHi =>
        have hIntEv : evalPureInterval fnEnv curEnv
            (IntervalExpr.intersect piv ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩) =
            .ok (some (max pLo lvVal), some (min pHi (lvVal + stpVal - 1))) := by
          have hTileST : IntervalSafe (fun _ => True)
              ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ := by
            obtain ⟨_, _, hFS', _, _, _, hStSafe, _⟩ := ha.scopes_complete s hs1 hsLt
            rw [hFindSa, Option.some.injEq] at hFS'; subst hFS'
            refine ⟨fun e he => by simp at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
              fun e he => by
                simp at he; subst he
                exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStSafe.1],
                       by simp [Expr.sub, Expr.add, exprHasNoBufField, hStSafe.2.1],
                       fun _ _ => trivial⟩⟩
          simpa [optIntervalIntersect] using evalPureInterval_intersect hTileST hEvPiv hTileEv
        apply evalPureBox_of_getElem?_ok
        intro d iv hd
        by_cases hdd : d = dim
        · subst d
          have hdimLt : dim < parBox.length := (List.getElem?_eq_some_iff.mp hpiv).1
          rw [List.getElem?_set_self hdimLt, Option.some.injEq] at hd; subst iv
          exact ⟨_, hIntEv⟩
        · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd
          obtain ⟨oi', _, hEv'⟩ := hMapPar d iv hd
          exact ⟨oi', hEv'⟩
      · push Not at hIsTiled
        rcases hUnconLoop hno hIsTiled hUncon with rfl | rfl
        · exact ⟨ePar, hEvPar⟩
        · exact ⟨_, evalPureBox_replicate_empty fnEnv curEnv b.dims.length⟩

/-- Helper: lift `evalPureBox` of all outputs of `sf` at scope `r` up to any ancestor `anc` of `r`
    (handling both used buffers via `scopeBounds_to_anc` and unused dead outputs via
    `scopeBounds_unconsumed_eval` + `scopeBounds_rel_parent`). -/
theorem evalOutBoxes_to_anc {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {curEnv : Env}
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {r anc : LoopRef} (hr : r < spec.loops.size) (hAnc : spec.loops.Ancestor anc r)
    (hAncLV : ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
      (∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ap.findScope? a = some sa → ∃ stp : Int, evalPureInt fnEnv curEnv sa.step = .ok stp)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    (hOBR : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob) :
    ∃ (outBoxesA : List BoxExpr) (eOutBoxesA : List (List (Option Int × Option Int))),
      sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt anc o.buffer) = some outBoxesA ∧
      outBoxesA.length = sf.orig.outputs.length ∧
      eOutBoxesA.length = outBoxesA.length ∧
      (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
        outBoxesA[k]? = some ob → eOutBoxesA[k]? = some eob →
        evalPureBox fnEnv curEnv ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi)) ∧
      (∀ (k : Nat) (eobR eobA : List (Option Int × Option Int)),
        eOutBoxesR[k]? = some eobR → eOutBoxesA[k]? = some eobA →
        ∀ c : Coord, MathBuf.CoordInOptBox eobR c → MathBuf.CoordInOptBox eobA c) := by
  have hv := ha.resolved_valid
  have hfMem := (ha.sanFuncs_props sf hsf).1
  have hAncLt : anc < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hAnc
  have hMapM_props : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
      xs.mapM g = some ys → xs.length = ys.length ∧
        ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
    intro α β g xs; induction xs with
    | nil => intro ys h; simp [List.mapM_nil, pure] at h; subst h; exact ⟨rfl, fun _ _ _ h => by simp at h⟩
    | cons x xr ih =>
      intro ys h; simp only [List.mapM_cons, bind, Option.bind, pure] at h
      cases hx : g x with | none => simp [hx] at h | some y =>
      simp only [hx] at h
      cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
      simp only [hxr, Option.some.injEq] at h; subst h
      obtain ⟨hlr, hallr⟩ := ih hxr
      refine ⟨by simp [hlr], fun idx a b' ha' hb' => ?_⟩
      cases idx with
      | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
      | succ idx' => exact hallr idx' a b' (by simpa using ha') (by simpa using hb')
  obtain ⟨hLenOBR, hAllOBR⟩ := hMapM_props hOBR
  have hPerOut : ∀ (k : Nat) (hk : k < sf.orig.outputs.length),
      ∃ obA eobA,
        ap.scopeBoundsAt anc (sf.orig.outputs[k]'hk).buffer = some obA ∧
        evalPureBox fnEnv curEnv obA = .ok eobA ∧
        (∀ oi ∈ eobA, ∃ lo hi, oi = (some lo, some hi)) ∧
        ∀ eobR, eOutBoxesR[k]? = some eobR →
          ∀ c : Coord, MathBuf.CoordInOptBox eobR c → MathBuf.CoordInOptBox eobA c := by
    intro k hk
    set o := sf.orig.outputs[k]
    have ho : o ∈ sf.orig.outputs := List.getElem_mem hk
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    have hni : bo.sym ∉ spec.inputs := by
      intro hIn
      obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bo.sym hIn
      exact hNoOut sf.orig hfMem o ho hboMem.2.symm
    have hnc : bo.constant.isNone = true := by
      cases hcb : bo.constant with
      | none => rfl
      | some cb =>
        exact absurd hboMem.2.symm ((hv.buffers_disjoint_args_lets bo hboMem.1).2.2 (by simp [hcb]) sf.orig hfMem o ho)
    have hkR : k < outBoxesR.length := by omega
    have hGetR := hAllOBR k o outBoxesR[k] (List.getElem?_eq_getElem hk) (List.getElem?_eq_getElem hkR)
    have hEvK := hEvR k outBoxesR[k] (eOutBoxesR[k]'(by omega)) (List.getElem?_eq_getElem hkR) (List.getElem?_eq_getElem (by omega))
    obtain ⟨obA, hObA, _, _, hBndA⟩ := ha.scopeBounds_complete anc hAncLt bo hboMem.1
    have hBoundedEv : ∀ eobA, evalPureBox fnEnv curEnv obA = .ok eobA →
        ∀ oi ∈ eobA, ∃ lo hi, oi = (some lo, some hi) := by
      intro eobA hEvA oi hoi
      obtain ⟨hLenA, hMapA⟩ := evalPureBox_getElem?_ok hEvA
      obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hoi
      have hdO : d < obA.length := by omega
      obtain ⟨oi', hGetE', hEvIv'⟩ := hMapA d obA[d] (List.getElem?_eq_getElem hdO)
      rw [List.getElem?_eq_getElem hd, hgd, Option.some.injEq] at hGetE'; subst oi'
      have hBndIv := List.all_eq_true.mp (hBndA hni) obA[d] (List.getElem_mem hdO)
      simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBndIv
      rcases hBndIv with ⟨⟨eLo, hm⟩, ⟨eHi, hM⟩⟩
      rcases oi with ⟨lo?, hi?⟩
      obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv curEnv obA[d] lo? hi?).mp hEvIv'
      rw [hm] at hLo; rw [hM] at hHi
      cases lo? with | none => simp [OptEndpointEval] at hLo | some lo =>
      cases hi? with | none => simp [OptEndpointEval] at hHi | some hi =>
      exact ⟨lo, hi, rfl⟩
    by_cases hLive : bo.sym ∈ spec.outputs ∨ bo.constant.isSome = true ∨
        ∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = bo.sym
    · obtain ⟨ancBox, eAnc, hAncB, hEvAnc, hSubAnc⟩ :=
        scopeBounds_to_anc ha hboMem.1 hni hr hAnc hLive outBoxesR[k] (eOutBoxesR[k]'(by omega))
          (hboMem.2.symm ▸ hGetR) hEvK
      rw [hObA, Option.some.injEq] at hAncB; subst ancBox
      refine ⟨obA, eAnc, hboMem.2 ▸ hObA, hEvAnc, hBoundedEv eAnc hEvAnc, fun eobR heobR c hc => ?_⟩
      have heq : eobR = eOutBoxesR[k]'(by omega) := Option.some.inj (heobR.symm.trans (List.getElem?_eq_getElem (by omega)))
      subst eobR; exact hSubAnc c hc
    · push Not at hLive
      obtain ⟨hno, _, hUncon⟩ := hLive
      have hEvAll := scopeBounds_unconsumed_eval ha hboMem.1 hni hno hnc hUncon hr hAncLV
      have hChain : ∀ s, spec.loops.Ancestor anc s → spec.loops.Ancestor s r →
          ∀ boxS eS, ap.scopeBoundsAt s bo.sym = some boxS → evalPureBox fnEnv curEnv boxS = .ok eS →
          ∃ eA, evalPureBox fnEnv curEnv obA = .ok eA ∧
            ∀ c : Coord, MathBuf.CoordInOptBox eS c → MathBuf.CoordInOptBox eA c := by
        intro s
        induction s using Nat.strong_induction_on with
        | ind s ih =>
          intro hAncS hSR boxS eS hBoxS hEvS
          by_cases hEq : anc = s
          · subst s; rw [hObA, Option.some.injEq] at hBoxS; subst boxS
            exact ⟨eS, hEvS, fun _ hc => hc⟩
          · obtain ⟨hs0, hAncPar⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hAncS
            have hs1 : 1 ≤ s := Nat.pos_of_ne_zero hs0
            have hsLt : s < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hSR
            have hParLtS : spec.loops.parentOf s < s := LoopNest.parentOf_lt hv.tree_wf hs0 hsLt
            have hParLt : spec.loops.parentOf s < spec.loops.size := Nat.lt_trans hParLtS hsLt
            have hParAncR : spec.loops.Ancestor (spec.loops.parentOf s) r :=
              LoopNest.Ancestor.trans (LoopNest.Ancestor.step hs0 (LoopNest.Ancestor.refl _)) hSR
            obtain ⟨sa, _, hFindSa, _⟩ := ha.scopes_complete s hs1 hsLt
            obtain ⟨parBox, hPar, _⟩ := ha.scopeBounds_complete (spec.loops.parentOf s) hParLt bo hboMem.1
            obtain ⟨ePar, hEvPar⟩ := hEvAll (spec.loops.parentOf s) hParAncR parBox hPar
            have hCov := (ha.scopeBounds_rel_parent s hs1 hsLt sa hFindSa bo hboMem.1 parBox boxS hPar hBoxS).1
              hni fnEnv curEnv eS ePar hEvS hEvPar
            obtain ⟨eA, hEvA, hSubA⟩ := ih (spec.loops.parentOf s) hParLtS hAncPar hParAncR parBox ePar hPar hEvPar
            exact ⟨eA, hEvA, fun c hc => hSubA c (hCov c hc)⟩
      obtain ⟨eA, hEvA, hSubA⟩ := hChain r hAnc (LoopNest.Ancestor.refl r) outBoxesR[k] (eOutBoxesR[k]'(by omega))
        (hboMem.2.symm ▸ hGetR) hEvK
      refine ⟨obA, eA, hboMem.2 ▸ hObA, hEvA, hBoundedEv eA hEvA, fun eobR heobR c hc => ?_⟩
      have heq : eobR = eOutBoxesR[k]'(by omega) := Option.some.inj (heobR.symm.trans (List.getElem?_eq_getElem (by omega)))
      subst eobR; exact hSubA c hc
  let outBoxesA : List BoxExpr :=
    (List.range sf.orig.outputs.length).attach.map fun ⟨k, hk⟩ =>
      Classical.choose (hPerOut k (List.mem_range.mp hk))
  let eOutBoxesA : List (List (Option Int × Option Int)) :=
    (List.range sf.orig.outputs.length).attach.map fun ⟨k, hk⟩ =>
      Classical.choose (Classical.choose_spec (hPerOut k (List.mem_range.mp hk)))
  have hMapMA : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt anc o.buffer) = some outBoxesA := by
    have hAux : ∀ (xs : List FuncOutput) (ys : List BoxExpr),
        xs.length = ys.length →
        (∀ (k : Nat) (o : FuncOutput) (b : BoxExpr), xs[k]? = some o → ys[k]? = some b →
          ap.scopeBoundsAt anc o.buffer = some b) →
        xs.mapM (fun o => ap.scopeBoundsAt anc o.buffer) = some ys := by
      intro xs; induction xs with
      | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => simp at hl
      | cons x xr ih =>
        intro ys hl hall
        cases ys with
        | nil => simp at hl
        | cons y yr =>
          have h0 := hall 0 x y rfl rfl
          have hr' := ih yr (by simpa using hl) (fun k o b ho hb => hall (k + 1) o b (by simpa using ho) (by simpa using hb))
          simp [List.mapM_cons, h0, hr', bind, Option.bind, pure]
    apply hAux sf.orig.outputs outBoxesA (by simp [outBoxesA])
    intro k o b ho hb
    have hk : k < sf.orig.outputs.length := (List.getElem?_eq_some_iff.mp ho).1
    have hoEq : o = sf.orig.outputs[k] := Option.some.inj (ho.symm.trans (List.getElem?_eq_getElem hk))
    have hbEq : b = Classical.choose (hPerOut k hk) := by
      rw [List.getElem?_eq_getElem (by simp [outBoxesA, hk])] at hb
      simp only [outBoxesA, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hb
      exact hb.symm
    subst o; subst b
    exact (Classical.choose_spec (Classical.choose_spec (hPerOut k hk))).1
  refine ⟨outBoxesA, eOutBoxesA, hMapMA, by simp [outBoxesA], by simp [eOutBoxesA, outBoxesA], ?_, ?_⟩
  · intro k ob eob hob heob
    have hk : k < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hob).1; simpa [outBoxesA] using this
    have hobEq : ob = Classical.choose (hPerOut k hk) := by
      rw [List.getElem?_eq_getElem (by simp [outBoxesA, hk])] at hob
      simp only [outBoxesA, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hob
      exact hob.symm
    have heobEq : eob = Classical.choose (Classical.choose_spec (hPerOut k hk)) := by
      rw [List.getElem?_eq_getElem (by simp [eOutBoxesA, hk])] at heob
      simp only [eOutBoxesA, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at heob
      exact heob.symm
    subst ob; subst eob
    have hSp := Classical.choose_spec (Classical.choose_spec (hPerOut k hk))
    exact ⟨hSp.2.1, hSp.2.2.1⟩
  · intro k eobR eobA heobR heobA c hc
    have hk : k < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp heobA).1; simpa [eOutBoxesA] using this
    have heobAEq : eobA = Classical.choose (Classical.choose_spec (hPerOut k hk)) := by
      rw [List.getElem?_eq_getElem (by simp [eOutBoxesA, hk])] at heobA
      simp only [eOutBoxesA, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at heobA
      exact heobA.symm
    subst eobA
    exact (Classical.choose_spec (Classical.choose_spec (hPerOut k hk))).2.2.2 eobR heobR c hc

/-- Core soundness bridge for internal inputs: if `sf` runs at scope `r` with output coord `c`
    in `eOutBoxesR[j]`, and `cSrc` lies in `sinp`'s required input box (and `sinp.inputCrop`),
    then for EVERY ancestor `r_anc` of `r` with `Ancestor r_anc (computeAt prod.id)` (where `prod`
    produces `sinp.orig.buffer`), `cSrc` lies in `scopeBoundsAt r_anc sinp.orig.buffer`! -/
theorem input_in_scopeBounds_of_anc {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {curEnv : Env}
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hSfAnc : spec.loops.Ancestor r (ap.resolved.computeAt sf.orig.id))
    (hAncLV : ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
      (∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ap.findScope? a = some sa → ∃ stp : Int, evalPureInt fnEnv curEnv sa.step = .ok stp)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    (hOBR : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob)
    {j : Nat} {o : FuncOutput} {eobR : List (Option Int × Option Int)}
    (ho : sf.orig.outputs[j]? = some o) (heobR : eOutBoxesR[j]? = some eobR)
    {c : Coord} (hc : MathBuf.CoordInOptBox eobR c)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {inBuf : BufferExpr} (hfin : spec.findBuffer? sinp.orig.buffer = some inBuf)
    (hni : inBuf.sym ∉ spec.inputs) (hnc : inBuf.constant.isNone = true)
    {prod : Func} (hProd : spec.findProducer? inBuf.sym = some prod)
    {reqBox cropBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice c)) sinp.bounds = .ok reqBox)
    (hCrop : evalPureBox fnEnv curEnv sinp.inputCrop = .ok cropBox)
    {cSrc : Coord} (hcReq : MathBuf.CoordInOptBox reqBox cSrc) (hcCrop : MathBuf.CoordInOptBox cropBox cSrc) :
    ∀ r_anc, spec.loops.Ancestor r_anc r →
      spec.loops.Ancestor r_anc (ap.resolved.computeAt prod.id) →
      ∀ inBox eIn, ap.scopeBoundsAt r_anc inBuf.sym = some inBox →
        evalPureBox fnEnv curEnv inBox = .ok eIn →
        MathBuf.CoordInOptBox eIn cSrc := by
  have hv := ha.resolved_valid
  have hfMem := (ha.sanFuncs_props sf hsf).1
  have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfin
  have hInNoOut : inBuf.sym ∉ spec.outputs := by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
    have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
    have hOrigK := ((ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)).1
    rw [hInBufMem.2, hOrigK]
    exact hv.outputs_sinks sf.orig hfMem _ (List.getElem_mem hkO)
  have hRawAtAnc : ∀ a, spec.loops.Ancestor a r →
      ∀ (outBoxesA : List BoxExpr) (eOutBoxesA : List (List (Option Int × Option Int))),
        sf.orig.outputs.mapM (fun o' => ap.scopeBoundsAt a o'.buffer) = some outBoxesA →
        outBoxesA.length = sf.orig.outputs.length →
        eOutBoxesA.length = outBoxesA.length →
        (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
          outBoxesA[k]? = some ob → eOutBoxesA[k]? = some eob →
          evalPureBox fnEnv curEnv ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi)) →
        (∀ (k : Nat) (e1 e2 : List (Option Int × Option Int)),
          eOutBoxesR[k]? = some e1 → eOutBoxesA[k]? = some e2 →
          ∀ x : Coord, MathBuf.CoordInOptBox e1 x → MathBuf.CoordInOptBox e2 x) →
        ∀ eRaw, evalPureBox fnEnv curEnv (computeInputBounds sf.toFunc sinp.toFuncInput outBoxesA) = .ok eRaw →
          MathBuf.CoordInOptBox eRaw cSrc := by
    intro a hAncA outBoxesA eOutBoxesA hOBA hLenA hLenEA hEvA hSubA eRaw hEvRaw
    have haLt : a < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hAncA
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
    have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
    obtain ⟨hOrigK, _, _, _, hLenOS, hSlShape, hICSafe, _, _, hBSafe, _, _⟩ :=
      (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
        (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)
    obtain ⟨bo, hfbo, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (List.mem_of_getElem? ho)
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    have hjLt : j < eOutBoxesA.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
    set eobA := eOutBoxesA[j]
    have hcA : MathBuf.CoordInOptBox eobA c := hSubA j eobR eobA heobR (List.getElem?_eq_getElem hjLt) c hc
    have hBoxesSafe : ∀ ob ∈ outBoxesA, BoxSafe (fun _ => True) ob := by
      intro ob hob
      obtain ⟨m, hm, hgm⟩ := List.getElem_of_mem hob
      have hmO : m < sf.orig.outputs.length := by omega
      obtain ⟨bm, hfbm, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hmO)
      have hbmMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbm
      obtain ⟨box', hbox', _, hSafe', _⟩ := ha.scopeBounds_complete a haLt bm hbmMem.1
      have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
          xs.mapM g = some ys → ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
        intro α β g xs; induction xs with
        | nil => intro ys _ _ _ _ h; simp at h
        | cons x xr ih =>
          intro ys h idx x0 y0 hx0 hy0
          simp only [List.mapM_cons, bind, Option.bind, pure] at h
          cases hx : g x with | none => simp [hx] at h | some y =>
          simp only [hx] at h
          cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
          simp only [hxr, Option.some.injEq] at h; subst h
          cases idx with
          | zero => simp at hx0 hy0; subst hx0; subst hy0; exact hx
          | succ idx' => exact ih hxr idx' x0 y0 (by simpa using hx0) (by simpa using hy0)
      have hMapGet := hAux hOBA m _ ob (List.getElem?_eq_getElem hmO) (by rw [List.getElem?_eq_getElem hm, hgm])
      rw [hbmMem.2, hMapGet, Option.some.injEq] at hbox'; subst box'
      exact boxSafe_true_of_scope hSafe'
    have hEobALen : eobA.length = bo.dims.length := by
      obtain ⟨ob', hOb', hLenOb', _, _⟩ := ha.scopeBounds_complete a haLt bo hboMem.1
      have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
          xs.mapM g = some ys → ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
        intro α β g xs; induction xs with
        | nil => intro ys _ _ _ _ h; simp at h
        | cons x xr ih =>
          intro ys h idx x0 y0 hx0 hy0
          simp only [List.mapM_cons, bind, Option.bind, pure] at h
          cases hx : g x with | none => simp [hx] at h | some y =>
          simp only [hx] at h
          cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
          simp only [hxr, Option.some.injEq] at h; subst h
          cases idx with
          | zero => simp at hx0 hy0; subst hx0; subst hy0; exact hx
          | succ idx' => exact ih hxr idx' x0 y0 (by simpa using hx0) (by simpa using hy0)
      have hMapGet := hAux hOBA j o _ ho (List.getElem?_eq_getElem (by omega))
      have hObEq : ob' = outBoxesA[j]'(by omega) := Option.some.inj (hOb'.symm.trans (hboMem.2 ▸ hMapGet))
      rw [hObEq] at hLenOb'
      have hEvJ := (hEvA j _ eobA (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hjLt)).1
      have hL := (evalPureBox_getElem?_ok hEvJ).1; omega
    have hUnslEq : ∀ d, unslicedDim sinp.outputSlice d = unslicedDim sinp.orig.outputSlice d :=
      unslicedDim_eq_of_isSome_eq (by rw [hOrigK]; exact hLenOS) (fun idx => by rw [hOrigK]; exact hSlShape idx)
    exact computeInputBounds_sound (f := sf.toFunc) (inp := sinp.toFuncInput)
      hLenA hLenEA hBoxesSafe hEvA
      (fun iv hiv => ⟨fun e he => let h := (hBSafe iv hiv).1 e he; ⟨h.1, h.2.1⟩,
                      fun e he => let h := (hBSafe iv hiv).2 e he; ⟨h.1, h.2.1⟩⟩)
      (boxSafe_true_of_scope hICSafe)
      ho (List.getElem?_eq_getElem hjLt) hDimsNd
      (fun o' ho' v hv' => hv.funcs_dims_homog sf.orig hfMem o (List.mem_of_getElem? ho) o' ho' v hv')
      (fun d hd => by
        rw [SanitizedFuncInput.toFuncInput, hUnslEq d, hEobALen]
        exact (hInOutValid sinp.orig (hOrigK ▸ List.getElem_mem hkO)).2.2 d hd)
      hcA hReq hCrop hEvRaw hcReq hcCrop
  intro r_anc
  induction r_anc using Nat.strong_induction_on with
  | ind r_anc ih =>
    intro hAncR hAncP inBox eIn hInBox hEvIn
    by_cases hr0 : r_anc = 0
    · subst r_anc
      obtain ⟨outBoxes0, eOutBoxes0, hOB0, hLen0, hLenE0, hEv0, hSub0⟩ :=
        evalOutBoxes_to_anc ha hsf hr hAncR hAncLV hOBR hLenER hEvR
      have hCov0 := ((ha.rootBounds_covers_inputs sf hsf outBoxes0 hOB0).1 sinp hsinp inBuf hfin).1 hni hnc
      obtain ⟨eRaw0, hEvRaw0, hSubRaw0⟩ := hCov0.2.2 inBox hInBox fnEnv curEnv eIn hEvIn
      exact hSubRaw0 cSrc (hRawAtAnc 0 hAncR outBoxes0 eOutBoxes0 hOB0 hLen0 hLenE0 hEv0 hSub0 eRaw0 hEvRaw0)
    · have hr1 : 1 ≤ r_anc := Nat.pos_of_ne_zero hr0
      have hrALt : r_anc < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hAncR
      have hParLtA : spec.loops.parentOf r_anc < r_anc := LoopNest.parentOf_lt hv.tree_wf hr0 hrALt
      have hParLt : spec.loops.parentOf r_anc < spec.loops.size := Nat.lt_trans hParLtA hrALt
      have hParStep : spec.loops.Ancestor (spec.loops.parentOf r_anc) r_anc :=
        LoopNest.Ancestor.step hr0 (LoopNest.Ancestor.refl _)
      have hParAncR : spec.loops.Ancestor (spec.loops.parentOf r_anc) r := LoopNest.Ancestor.trans hParStep hAncR
      have hParAncP : spec.loops.Ancestor (spec.loops.parentOf r_anc) (ap.resolved.computeAt prod.id) :=
        LoopNest.Ancestor.trans hParStep hAncP
      have hNotTiled : ∀ dim, (inBuf.sym, dim) ∉ ap.resolved.loopCrops r_anc := by
        intro dim hDim
        obtain ⟨_, _, _, _, _, _, _, hNoCons⟩ := (hv.loopCrops_valid r_anc hr1 hrALt).2.2 inBuf.sym dim hDim
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hsinp
        have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
        have hOrigK := ((ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
          (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkO)).1
        exact hNoCons sf.orig hfMem ⟨sf.orig.inputs[k], List.getElem_mem hkO, by rw [← hOrigK, hInBufMem.2]⟩
          (LoopNest.Ancestor.trans hAncR hSfAnc)
      obtain ⟨sa, _, hFindSa, _⟩ := ha.scopes_complete r_anc hr1 hrALt
      obtain ⟨parBox, hPar, _⟩ := ha.scopeBounds_complete (spec.loops.parentOf r_anc) hParLt inBuf hInBufMem.1
      have hSfLF : sf.orig.id ∈ ap.resolved.loopFuncs r_anc := by
        rw [hv.loopFuncs_eq r_anc hrALt, List.mem_filter]
        exact ⟨hv.order_mem sf.orig hfMem,
          (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mpr
            (LoopNest.Ancestor.trans hAncR hSfAnc)⟩
      obtain ⟨outBoxesA, eOutBoxesA, hOBA, hLenA, hLenEA, hEvA, hSubA⟩ :=
        evalOutBoxes_to_anc ha hsf hr hAncR hAncLV hOBR hLenER hEvR
      have hUntiled := (ha.scopeBounds_rel_parent r_anc hr1 hrALt sa hFindSa inBuf hInBufMem.1 parBox inBox hPar hInBox).2.2.2.1
        hni hInNoOut hnc hNotTiled prod hProd hAncP sf hsf hSfLF outBoxesA hOBA |>.1
        sinp hsinp hInBufMem.2.symm
      obtain ⟨eRawA, ePar, hEvRawA, hEvPar, hComb⟩ := hUntiled.2.2 fnEnv curEnv eIn hEvIn
      have hcPar : MathBuf.CoordInOptBox ePar cSrc :=
        ih (spec.loops.parentOf r_anc) hParLtA hParAncR hParAncP parBox ePar hPar hEvPar
      have hcRawA : MathBuf.CoordInOptBox eRawA cSrc :=
        hRawAtAnc r_anc hAncR outBoxesA eOutBoxesA hOBA hLenA hLenEA hEvA hSubA eRawA hEvRawA
      exact hComb cSrc hcRawA hcPar

/-- Same bridge as `input_in_scopeBounds_of_anc`, specialized to the `padBuf` input of a padded copy! -/
theorem pad_in_scopeBounds_of_anc {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {curEnv : Env}
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {copyOp : Option CopyOpId} {o : FuncOutput} {srcInp padInp : SanitizedFuncInput}
    (hk : sf.orig.kind = .copy copyOp true) (ho : sf.orig.outputs = [o])
    (hInps : sf.inputs = [srcInp, padInp])
    {r : LoopRef} (hr : r < spec.loops.size)
    (hSfAnc : spec.loops.Ancestor r (ap.resolved.computeAt sf.orig.id))
    (hAncLV : ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
      (∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ap.findScope? a = some sa → ∃ stp : Int, evalPureInt fnEnv curEnv sa.step = .ok stp)
    {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hObR : ap.scopeBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox fnEnv curEnv obR = .ok eobR)
    {c : Coord} (hc : MathBuf.CoordInOptBox eobR c)
    {padBuf : BufferExpr} (hfp : spec.findBuffer? padInp.orig.buffer = some padBuf)
    (hni : padBuf.sym ∉ spec.inputs) (hnc : padBuf.constant.isNone = true)
    {prod : Func} (hProd : spec.findProducer? padBuf.sym = some prod) :
    ∀ r_anc, spec.loops.Ancestor r_anc r →
      spec.loops.Ancestor r_anc (ap.resolved.computeAt prod.id) →
      ∀ padBox ePad, ap.scopeBoundsAt r_anc padBuf.sym = some padBox →
        evalPureBox fnEnv curEnv padBox = .ok ePad →
        MathBuf.CoordInOptBox ePad c := by
  have hv := ha.resolved_valid
  have hfMem := (ha.sanFuncs_props sf hsf).1
  have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfp
  have hOBR : sf.orig.outputs.mapM (fun o' => ap.scopeBoundsAt r o'.buffer) = some [obR] := by
    simp [ho, hObR, bind, Option.bind, pure]
  have hPadNoOut : padBuf.sym ∉ spec.outputs := by
    have hPadMem : padInp ∈ sf.inputs := by simp [hInps]
    obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hPadMem
    have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
    have hOrigK := ((ha.sanFuncs_props sf hsf).2.2.1 k padInp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hk', hgk]) (List.getElem?_eq_getElem hkO)).1
    rw [hPadBufMem.2, hOrigK]
    exact hv.outputs_sinks sf.orig hfMem _ (List.getElem_mem hkO)
  have hTakeIn : ∀ (ob : BoxExpr) (eob eTake : List (Option Int × Option Int)),
      evalPureBox fnEnv curEnv ob = .ok eob →
      evalPureBox fnEnv curEnv (ob.take padBuf.dims.length) = .ok eTake →
      MathBuf.CoordInOptBox eob c → MathBuf.CoordInOptBox eTake c := by
    intro ob eob eTake hEv1 hEv2 hc1
    obtain ⟨hLen1, hMap1⟩ := evalPureBox_getElem?_ok hEv1
    obtain ⟨hLen2, hMap2⟩ := evalPureBox_getElem?_ok hEv2
    intro d lo? hi? hd
    have hdLt : d < (ob.take padBuf.dims.length).length := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
    have hdLtP : d < padBuf.dims.length := by simp at hdLt; omega
    have hdLtO : d < ob.length := by simp at hdLt; omega
    have hGetT : (ob.take padBuf.dims.length)[d]? = some ob[d] := by
      rw [List.getElem?_take_of_lt hdLtP, List.getElem?_eq_getElem hdLtO]
    obtain ⟨oi2, hGetE2, hEvIv2⟩ := hMap2 d ob[d] hGetT
    rw [hd, Option.some.injEq] at hGetE2; subst oi2
    obtain ⟨oi1, hGetE1, hEvIv1⟩ := hMap1 d ob[d] (List.getElem?_eq_getElem hdLtO)
    rw [hEvIv1, Except.ok.injEq] at hEvIv2; subst oi1
    exact hc1 d lo? hi? hGetE1
  intro r_anc
  induction r_anc using Nat.strong_induction_on with
  | ind r_anc ih =>
    intro hAncR hAncP padBox ePad hPadBox hEvPad
    by_cases hr0 : r_anc = 0
    · subst r_anc
      obtain ⟨outBoxes0, eOutBoxes0, hOB0, hLen0, hLenE0, hEv0, hSub0⟩ :=
        evalOutBoxes_to_anc ha hsf hr hAncR hAncLV hOBR (eOutBoxesR := [eobR]) rfl
          (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst h1; subst h2; exact hEvObR | succ _ => simp at h1)
      cases outBoxes0 with | nil => simp [ho] at hLen0 | cons ob0 rest0 =>
      cases rest0 with | cons _ _ => simp [ho] at hLen0 | nil =>
      cases eOutBoxes0 with | nil => simp at hLenE0 | cons eob0 erest0 =>
      cases erest0 with | cons _ _ => simp at hLenE0 | nil =>
      have hCov0 := (ha.rootBounds_covers_inputs sf hsf [ob0] hOB0).2 copyOp o ob0 padInp padBuf
        hk ho rfl (by simp [hInps]) hfp hni hnc padBox hPadBox fnEnv curEnv ePad hEvPad
      obtain ⟨eTake0, hEvTake0, hSubTake0⟩ := hCov0
      have hc0 : MathBuf.CoordInOptBox eob0 c := hSub0 0 eobR eob0 rfl rfl c hc
      exact hSubTake0 c (hTakeIn ob0 eob0 eTake0 (hEv0 0 ob0 eob0 rfl rfl).1 hEvTake0 hc0)
    · have hr1 : 1 ≤ r_anc := Nat.pos_of_ne_zero hr0
      have hrALt : r_anc < spec.loops.size := LoopNest.Ancestor_lt_size hv.tree_wf hr hAncR
      have hParLtA : spec.loops.parentOf r_anc < r_anc := LoopNest.parentOf_lt hv.tree_wf hr0 hrALt
      have hParLt : spec.loops.parentOf r_anc < spec.loops.size := Nat.lt_trans hParLtA hrALt
      have hParStep : spec.loops.Ancestor (spec.loops.parentOf r_anc) r_anc :=
        LoopNest.Ancestor.step hr0 (LoopNest.Ancestor.refl _)
      have hParAncR : spec.loops.Ancestor (spec.loops.parentOf r_anc) r := LoopNest.Ancestor.trans hParStep hAncR
      have hParAncP : spec.loops.Ancestor (spec.loops.parentOf r_anc) (ap.resolved.computeAt prod.id) :=
        LoopNest.Ancestor.trans hParStep hAncP
      have hNotTiled : ∀ dim, (padBuf.sym, dim) ∉ ap.resolved.loopCrops r_anc := by
        intro dim hDim
        obtain ⟨_, _, _, _, _, _, _, hNoCons⟩ := (hv.loopCrops_valid r_anc hr1 hrALt).2.2 padBuf.sym dim hDim
        have hPadMem : padInp ∈ sf.inputs := by simp [hInps]
        obtain ⟨k, hk', hgk⟩ := List.getElem_of_mem hPadMem
        have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
        have hOrigK := ((ha.sanFuncs_props sf hsf).2.2.1 k padInp sf.orig.inputs[k]
          (by rw [List.getElem?_eq_getElem hk', hgk]) (List.getElem?_eq_getElem hkO)).1
        exact hNoCons sf.orig hfMem ⟨sf.orig.inputs[k], List.getElem_mem hkO, by rw [← hOrigK, hPadBufMem.2]⟩
          (LoopNest.Ancestor.trans hAncR hSfAnc)
      obtain ⟨sa, _, hFindSa, _⟩ := ha.scopes_complete r_anc hr1 hrALt
      obtain ⟨parBox, hPar, _⟩ := ha.scopeBounds_complete (spec.loops.parentOf r_anc) hParLt padBuf hPadBufMem.1
      have hSfLF : sf.orig.id ∈ ap.resolved.loopFuncs r_anc := by
        rw [hv.loopFuncs_eq r_anc hrALt, List.mem_filter]
        exact ⟨hv.order_mem sf.orig hfMem,
          (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mpr
            (LoopNest.Ancestor.trans hAncR hSfAnc)⟩
      obtain ⟨outBoxesA, eOutBoxesA, hOBA, hLenA, hLenEA, hEvA, hSubA⟩ :=
        evalOutBoxes_to_anc ha hsf hr hAncR hAncLV hOBR (eOutBoxesR := [eobR]) rfl
          (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst h1; subst h2; exact hEvObR | succ _ => simp at h1)
      cases outBoxesA with | nil => simp [ho] at hLenA | cons obA restA =>
      cases restA with | cons _ _ => simp [ho] at hLenA | nil =>
      cases eOutBoxesA with | nil => simp at hLenEA | cons eobA erestA =>
      cases erestA with | cons _ _ => simp at hLenEA | nil =>
      have hUntiled := (ha.scopeBounds_rel_parent r_anc hr1 hrALt sa hFindSa padBuf hPadBufMem.1 parBox padBox hPar hPadBox).2.2.2.1
        hni hPadNoOut hnc hNotTiled prod hProd hAncP sf hsf hSfLF [obA] hOBA |>.2
        copyOp o obA padInp hk ho rfl (by simp [hInps]) hPadBufMem.2.symm
      obtain ⟨eTakeA, ePar, hEvTakeA, hEvPar, hComb⟩ := hUntiled fnEnv curEnv ePad hEvPad
      have hcPar : MathBuf.CoordInOptBox ePar c :=
        ih (spec.loops.parentOf r_anc) hParLtA hParAncR hParAncP parBox ePar hPar hEvPar
      have hcA : MathBuf.CoordInOptBox eobA c := hSubA 0 eobR eobA rfl rfl c hc
      exact hComb c (hTakeIn obA eobA eTakeA (hEvA 0 obA eobA rfl rfl).1 hEvTakeA hcA) hcPar

/-- Soundness bridge for constant buffer inputs to `.call` funcs: using `RootChecksOk.call_srcConst`,
    `computeInputBounds_dim_sound`, and `hv.funcs_inputs_valid`, every required source coordinate
    `cSrc` lies within `(BufferVal.ofConst cb).ContainsCoord`. -/
theorem call_const_in_bounds {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}
    {inBufs outBufs : List BufferVal}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hChecks : RootChecksOk ap fnEnv sanEnv inBufs outBufs)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {opId : OpId} {origS : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origS attrs)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hAncLV : ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
      (∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ap.findScope? a = some sa → ∃ stp : Int, evalPureInt fnEnv curEnv sa.step = .ok stp)
    {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))}
    (hOBR : sf.orig.outputs.mapM (fun o => ap.scopeBoundsAt r o.buffer) = some outBoxesR)
    (hLenER : eOutBoxesR.length = outBoxesR.length)
    (hEvR : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox fnEnv curEnv ob = .ok eob)
    {j : Nat} {o : FuncOutput} {eobR : List (Option Int × Option Int)}
    (ho : sf.orig.outputs[j]? = some o) (heobR : eOutBoxesR[j]? = some eobR)
    {c : Coord} (hc : MathBuf.CoordInOptBox eobR c)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {b : BufferExpr} {cb : ConstBuffer}
    (hfb : spec.findBuffer? sinp.orig.buffer = some b) (hcb : b.constant = some cb)
    {reqBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords sanEnv o.dims c) sinp.bounds = .ok reqBox)
    {cSrc : Coord} (hcReq : MathBuf.CoordInOptBox reqBox cSrc) :
    (BufferVal.ofConst cb).ContainsCoord cSrc := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have hfMem := (ha.sanFuncs_props sf hsf).1
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  have h0Anc : spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hr
  obtain ⟨outBoxes0, eOutBoxes0, hOB0, hLen0, hLenE0, hEv0, hSub0⟩ :=
    evalOutBoxes_to_anc ha hsf hr h0Anc hAncLV hOBR hLenER hEvR
  have hBoxes0SafeScope : ∀ ob ∈ outBoxes0, BoxSafe (OkVarAtScope spec ap.resolved ap.sanitizer 0) ob := by
    intro ob hob
    obtain ⟨m, hm, hgm⟩ := List.getElem_of_mem hob
    have hmO : m < sf.orig.outputs.length := by omega
    obtain ⟨bm, hfbm, _⟩ := hv.funcs_outputs_valid sf.orig hfMem _ (List.getElem_mem hmO)
    have hbmMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbm
    obtain ⟨box', hbox', _, hSafe', _⟩ := ha.scopeBounds_complete 0 h0Lt bm hbmMem.1
    have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
        xs.mapM g = some ys → ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
      intro α β g xs; induction xs with
      | nil => intro ys _ _ _ _ h; simp at h
      | cons x xr ih =>
        intro ys h idx x0 y0 hx0 hy0
        simp only [List.mapM_cons, bind, Option.bind, pure] at h
        cases hx : g x with | none => simp [hx] at h | some y =>
        simp only [hx] at h
        cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
        simp only [hxr, Option.some.injEq] at h; subst h
        cases idx with
        | zero => simp at hx0 hy0; subst hx0; subst hy0; exact hx
        | succ idx' => exact ih hxr idx' x0 y0 (by simpa using hx0) (by simpa using hy0)
    have hMapGet := hAux hOB0 m _ ob (List.getElem?_eq_getElem hmO) (by rw [List.getElem?_eq_getElem hm, hgm])
    rw [hbmMem.2, hMapGet, Option.some.injEq] at hbox'; subst box'; exact hSafe'
  have hEv0San : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxes0[k]? = some ob → eOutBoxes0[k]? = some eob →
      evalPureBox fnEnv sanEnv ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi) := by
    intro k ob eob hob heob
    obtain ⟨h1, h2⟩ := hEv0 k ob eob hob heob
    rw [evalPureBox_agreeOn_scope (hBoxes0SafeScope ob (List.mem_of_getElem? hob)) hAg0] at h1
    exact ⟨h1, h2⟩
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, hLenB, hLenIC, _, hLenOS, hSlShape, hICSafe, _, _, hBSafe, _, hEqC⟩ :=
    (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  obtain ⟨hInCropPlain, _, hOutSlicePlain⟩ := hv.call_inputs_plain sf.orig hfMem opId origS attrs hk
    sinp.orig (hOrigK ▸ List.getElem_mem hkO)
  have hSinpSlicePlain : sinp.outputSlice.all Option.isNone = true := by
    rw [List.all_eq_true]
    intro s? hs?
    obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
    have hSh := hSlShape d
    rw [List.getElem?_eq_getElem hd, hgd] at hSh
    cases hOrigD : sf.orig.inputs[k].outputSlice[d]? with
    | none => simp [hOrigD] at hSh; cases s? <;> simp_all
    | some os? =>
      have hNone := List.all_eq_true.mp hOutSlicePlain os? (hOrigK ▸ List.mem_of_getElem? hOrigD)
      cases os? with | some _ => simp at hNone | none =>
      simp [hOrigD] at hSh; cases s? <;> simp_all
  have hDropId : dropSlicedCoords sinp.outputSlice c = c := dropSlicedCoords_of_all_none hSinpSlicePlain c
  obtain ⟨bo, hfbo, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (List.mem_of_getElem? ho)
  have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hjLt : j < eOutBoxes0.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
  set eob0 := eOutBoxes0[j]
  have hc0 : MathBuf.CoordInOptBox eob0 c := hSub0 j eobR eob0 heobR (List.getElem?_eq_getElem hjLt) c hc
  have hEob0Len : eob0.length = bo.dims.length := by
    obtain ⟨ob', hOb', hLenOb', _, _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
    have hAux : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
        xs.mapM g = some ys → ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
      intro α β g xs; induction xs with
      | nil => intro ys _ _ _ _ h; simp at h
      | cons x xr ih =>
        intro ys h idx x0 y0 hx0 hy0
        simp only [List.mapM_cons, bind, Option.bind, pure] at h
        cases hx : g x with | none => simp [hx] at h | some y =>
        simp only [hx] at h
        cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
        simp only [hxr, Option.some.injEq] at h; subst h
        cases idx with
        | zero => simp at hx0 hy0; subst hx0; subst hy0; exact hx
        | succ idx' => exact ih hxr idx' x0 y0 (by simpa using hx0) (by simpa using hy0)
    have hMapGet := hAux hOB0 j o _ ho (List.getElem?_eq_getElem (by omega))
    have hObEq : ob' = outBoxes0[j]'(by omega) := Option.some.inj (hOb'.symm.trans (hboMem.2 ▸ hMapGet))
    rw [hObEq] at hLenOb'
    have hL := (evalPureBox_getElem?_ok (hEv0San j _ eob0 (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hjLt)).1).1
    omega
  have hSinpICUncon : ∀ (d : Nat) (ic : IntervalExpr), sinp.inputCrop[d]? = some ic →
      (ic.min.isSome || ic.max.isSome) = false := by
    intro d ic hget
    have hdO : d < sf.orig.inputs[k].inputCrop.length := by have := (List.getElem?_eq_some_iff.mp hget).1; omega
    obtain ⟨hMinEq, hMaxEq, _⟩ := (hEqC.1 hSan).2.2.2.1 d ic sf.orig.inputs[k].inputCrop[d] hget (List.getElem?_eq_getElem hdO)
    have hU := List.all_eq_true.mp (hOrigK ▸ hInCropPlain) _ (List.getElem_mem hdO)
    simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
    rw [hMinEq, hMaxEq, hU.1, hU.2]; rfl
  let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes0
  have hDimSound : ∀ (d : Nat) (compIv : IntervalExpr) (outIv : Option Int × Option Int),
      rawIn[d]? = some compIv → evalPureInterval fnEnv sanEnv compIv = .ok outIv →
      OptIntervalContains outIv (cSrc.getD d 0) := by
    intro d compIv outIv hcomp hOut
    have hdB : d < sinp.bounds.length := by
      have := (List.getElem?_eq_some_iff.mp hcomp).1
      simpa [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput] using this
    obtain ⟨_, hMapReq⟩ := evalPureBox_getElem?_ok hReq
    obtain ⟨reqIv, hGetReq, hEvReq⟩ := hMapReq d sinp.bounds[d] (List.getElem?_eq_getElem hdB)
    have hUnslEq : ∀ d', unslicedDim sinp.outputSlice d' = unslicedDim sinp.orig.outputSlice d' :=
      unslicedDim_eq_of_isSome_eq (by rw [hOrigK]; exact hLenOS) (fun idx => by rw [hOrigK]; exact hSlShape idx)
    exact computeInputBounds_dim_sound (f := sf.toFunc) (inp := sinp.toFuncInput)
      hLen0 hLenE0 (fun ob hob => boxSafe_true_of_scope (hBoxes0SafeScope ob hob)) hEv0San
      (fun iv hiv => ⟨fun e he => let h := (hBSafe iv hiv).1 e he; ⟨h.1, h.2.1⟩,
                      fun e he => let h := (hBSafe iv hiv).2 e he; ⟨h.1, h.2.1⟩⟩)
      (boxSafe_true_of_scope hICSafe)
      ho (List.getElem?_eq_getElem hjLt) hDimsNd
      (fun o' ho' v hv' => hv.funcs_dims_homog sf.orig hfMem o (List.mem_of_getElem? ho) o' ho' v hv')
      (fun d' hd' => by
        rw [SanitizedFuncInput.toFuncInput, hUnslEq d', hEob0Len]
        exact (hInOutValid sinp.orig (hOrigK ▸ List.getElem_mem hkO)).2.2 d' hd')
      hc0 (List.getElem?_eq_getElem hdB) hcomp
      (by rw [SanitizedFuncInput.toFuncInput, hDropId]; exact hEvReq)
      (fun ic hic hcon => by rw [hSinpICUncon d ic hic] at hcon; simp at hcon)
      (hcReq d reqIv.1 reqIv.2 hGetReq) hOut
  -- Apply `RootChecksOk.call_srcConst`!
  have hChk := hChecks.call_srcConst sf hsf opId origS attrs outBoxes0 hk hOB0 sinp hsinp b cb (hSpec.symm ▸ hfb) hcb
  rcases hChk with ⟨d0, iv0, lo0, hi0, hget0, hEv0', hlt0⟩ | hCovAll
  · -- Empty rawIn contradicts `hDimSound` on `d0`!
    obtain ⟨h1, h2⟩ := hDimSound d0 iv0 (some lo0, some hi0) hget0 hEv0'
    have hle1 := h1 lo0 rfl
    have hle2 := h2 hi0 rfl
    omega
  · -- Check `(BufferVal.ofConst cb).ContainsCoord cSrc` across all dims `d < cb.dims.length`!
    intro d dv hd
    dsimp only [BufferVal.ofConst] at hd
    have hRankEq : b.dims.length = cb.dims.length := (ha.rootBounds_const b ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).1 cb hcb).1
    have hdLt : d < cb.dims.length := (List.getElem?_eq_some_iff.mp hd).1
    have hdvEq : dv = cb.dim d := by
      unfold ConstBuffer.dim; rw [List.getD_eq_getElem?_getD, hd]; rfl
    subst dv
    by_cases hdRaw : d < rawIn.length
    · rcases hCovAll d rawIn[d] (List.getElem?_eq_getElem hdRaw) with hStr0 | ⟨lo, hi, hEvD, hLoLe, hHiLe⟩
      · exact Or.inl hStr0
      · obtain ⟨h1, h2⟩ := hDimSound d rawIn[d] (some lo, some hi) (List.getElem?_eq_getElem hdRaw) hEvD
        exact Or.inr ⟨Int.le_trans hLoLe (h1 lo rfl), Int.le_trans (h2 hi rfl) hHiLe⟩
    · -- `d ≥ rawIn.length = sinp.orig.bounds.length`: `hv.funcs_inputs_valid` clause 4 guarantees `(cb.dim d).stride = 0`!
      have hRawLen : rawIn.length = sf.orig.inputs[k].bounds.length := by
        simp [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput, hLenB]
      obtain ⟨b', hfb', _, _, hConstRankCov, _, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sf.orig.inputs[k] (List.getElem_mem hkO)
      rw [← hOrigK, hfb, Option.some.injEq] at hfb'; subst b'
      rcases hConstRankCov cb hcb d (by omega) with hlt | hStr0
      · omega
      · exact Or.inl hStr0

/-- Bridge sanitized `evalCopyInputAt` (using `sinp.toFuncInput` and `curEnv`) to original
    `evalCopyInputAt` (using `sinp.orig` and `rootEnv`)! -/
theorem evalCopyInputAt_san_eq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env}
    (hSan : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {o : FuncOutput} (ho : o ∈ sf.orig.outputs)
    (hSliceOk : ∃ sliceVals, evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice = .ok (sliceVals, {}))
    (srcBuf : MathBuf) (padBuf? : Option MathBuf) (c : Coord) :
    evalCopyInputAt fnEnv curEnv o sinp.toFuncInput srcBuf padBuf? c =
      evalCopyInputAt fnEnv rootEnv o sinp.orig srcBuf padBuf? c := by
  have hv := ha.resolved_valid
  have hfMem := (ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, _, _, _, hLenOS, hSlShape, hICSafe, hOCSafe, hSlSafe, _, _, hEqC⟩ :=
    (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  obtain ⟨hICEq, hOCEq, hSlEq, _, hpOrigOS, _⟩ := hEqC.1 hSan
  have hDropEq : dropSlicedCoords sinp.outputSlice c = dropSlicedCoords sinp.orig.outputSlice c := by
    unfold dropSlicedCoords
    congr 1; funext ⟨x, d⟩
    have hSh := hSlShape d
    rw [← hOrigK] at hSh
    cases h1 : sinp.outputSlice[d]? with
    | none =>
      cases h2 : sinp.orig.outputSlice[d]? with
      | none => simp [h1, h2]
      | some o2 => cases o2 with | none => simp [h1, h2] | some _ => simp [h1, h2] at hSh
    | some o1 =>
      cases o1 with
      | none =>
        cases h2 : sinp.orig.outputSlice[d]? with
        | none => simp [h1, h2]
        | some o2 => cases o2 with | none => simp [h1, h2] | some _ => simp [h1, h2] at hSh
      | some _ =>
        cases h2 : sinp.orig.outputSlice[d]? with
        | none => simp [h1, h2] at hSh
        | some o2 => cases o2 with | none => simp [h1, h2] at hSh | some _ => simp [h1, h2]
  have hICEqCur : evalPureBox fnEnv curEnv sinp.inputCrop = evalPureBox fnEnv rootEnv sinp.orig.inputCrop := by
    rw [evalPureBox_agreeOn_scope hICSafe hAg0, hOrigK]; exact hICEq
  have hOCEqCur : evalPureBox fnEnv curEnv sinp.outputCrop = evalPureBox fnEnv rootEnv sinp.orig.outputCrop := by
    rw [evalPureBox_agreeOn_scope hOCSafe hAg0, hOrigK]; exact hOCEq
  have hSlOkEq : ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv curEnv e with | .ok v => c.getD d 0 == v | .error _ => false) =
    ((sinp.orig.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv rootEnv e with | .ok v => c.getD d 0 == v | .error _ => false) := by
    obtain ⟨sliceVals, hSlCurOk⟩ := hSliceOk
    have hSlCurEq : evalOptIntExprList fnEnv (fun _ => false) curEnv {} sinp.outputSlice =
        evalOptIntExprList fnEnv (fun _ => false) rootEnv {} sinp.orig.outputSlice := by
      rw [evalOptIntExprList_agreeOn fnEnv (fun _ => false) {} sinp.outputSlice
            (fun v hvm => hAg0 v (hSlSafe.2.2 v hvm)), hOrigK]
      exact hSlEq
    have hSlOrigOk : evalOptIntExprList fnEnv (fun _ => false) rootEnv {} sinp.orig.outputSlice = .ok (sliceVals, {}) :=
      hSlCurEq.symm.trans hSlCurOk
    obtain ⟨hLenS, hGetS⟩ := (evalOptIntExprList_getElem_iff hSlSafe.1).mp hSlCurOk
    obtain ⟨hLenO, hGetO⟩ := (evalOptIntExprList_getElem_iff (hOrigK ▸ hpOrigOS)).mp hSlOrigOk
    have hElemEq : ∀ (d : Nat) (hdS : d < sinp.outputSlice.length) (hdO : d < sinp.orig.outputSlice.length),
        (match sinp.outputSlice[d]'hdS with
         | none => true
         | some e => match evalPureInt fnEnv curEnv e with | .ok v => c.getD d 0 == v | .error _ => false) =
        (match sinp.orig.outputSlice[d]'hdO with
         | none => true
         | some e => match evalPureInt fnEnv rootEnv e with | .ok v => c.getD d 0 == v | .error _ => false) := by
      intro d hdS hdO
      cases hvD : sliceVals[d]? with
      | none => exact False.elim (by have := (List.getElem?_eq_none_iff.mp hvD); omega)
      | some ov =>
        have hS := hGetS d (sinp.outputSlice[d]'hdS) ov (List.getElem?_eq_getElem hdS) hvD
        have hO := hGetO d (sinp.orig.outputSlice[d]'hdO) ov (List.getElem?_eq_getElem hdO) hvD
        cases ov with
        | none =>
          cases h1 : sinp.outputSlice[d]'hdS with
          | some _ => rw [h1] at hS; exact False.elim hS
          | none =>
            cases h2 : sinp.orig.outputSlice[d]'hdO with
            | some _ => rw [h2] at hO; exact False.elim hO
            | none => rfl
        | some v =>
          cases h1 : sinp.outputSlice[d]'hdS with
          | none => rw [h1] at hS; exact False.elim hS
          | some eS =>
            cases h2 : sinp.orig.outputSlice[d]'hdO with
            | none => rw [h2] at hO; exact False.elim hO
            | some eO =>
              rw [h1] at hS; rw [h2] at hO
              dsimp only at hS hO ⊢
              rw [hS, hO]
    apply Bool.eq_iff_iff.mpr
    simp only [List.all_eq_true]
    constructor
    · intro hAll p hp
      obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
      have hidxLt : idx < sinp.orig.outputSlice.length := by simpa using hidx
      rw [List.getElem_zipIdx] at hgp
      rcases p with ⟨sliceE?, d⟩
      simp only [Nat.zero_add, Prod.mk.injEq] at hgp
      rcases hgp with ⟨hE, rfl⟩
      have hEqD := hElemEq idx (by omega) hidxLt
      have hMemS : (sinp.outputSlice[idx]'(by omega), idx) ∈ sinp.outputSlice.zipIdx := by
        have hlt : idx < sinp.outputSlice.zipIdx.length := by simp; omega
        have := List.getElem_mem hlt
        rwa [List.getElem_zipIdx, Nat.zero_add] at this
      have hTrue := hAll _ hMemS
      dsimp only at hTrue ⊢
      rw [← hE, ← hEqD]; exact hTrue
    · intro hAll p hp
      obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
      have hidxLt : idx < sinp.outputSlice.length := by simpa using hidx
      rw [List.getElem_zipIdx] at hgp
      rcases p with ⟨sliceE?, d⟩
      simp only [Nat.zero_add, Prod.mk.injEq] at hgp
      rcases hgp with ⟨hE, rfl⟩
      have hEqD := hElemEq idx hidxLt (by omega)
      have hMemO : (sinp.orig.outputSlice[idx]'(by omega), idx) ∈ sinp.orig.outputSlice.zipIdx := by
        have hlt : idx < sinp.orig.outputSlice.zipIdx.length := by simp; omega
        have := List.getElem_mem hlt
        rwa [List.getElem_zipIdx, Nat.zero_add] at this
      have hTrue := hAll _ hMemO
      dsimp only at hTrue ⊢
      rw [← hE, hEqD]; exact hTrue
  have hPointMapM : ∀ (ρ : Env) (bs : BoxExpr),
      (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ iv.max = some e) →
      bs.mapM (fun iv => match iv.min with | some e => (evalPureInt fnEnv ρ e).toOption | none => none) =
        (evalPureBox fnEnv ρ bs).toOption.map (List.map fun p => p.1.getD 0) := by
    intro ρ bs
    induction bs with
    | nil => intro _; rfl
    | cons iv rest ih =>
      intro hPts
      obtain ⟨e, hmin, hmax⟩ := hPts iv List.mem_cons_self
      have hRest := ih (fun x hx => hPts x (List.mem_cons_of_mem _ hx))
      simp only [List.mapM_cons, evalPureBox, evalPureInterval, hmin, hmax, bind, Option.bind,
        Except.bind, pure, Except.pure] at hRest ⊢
      cases he : evalPureInt fnEnv ρ e with
      | error err => rfl
      | ok v =>
        rw [hRest]
        cases hBox : List.mapM (evalPureInterval fnEnv ρ) rest <;> rfl
  have hSanPts : ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e := by
    intro iv hiv
    obtain ⟨e, h1, h2, _⟩ := ((ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp iv hiv
    exact ⟨e, h1, h2⟩
  have hOrigPts : ∀ iv ∈ sinp.orig.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
    (hv.copy_struct sf.orig hfMem copyOp isPadded hk).2.1 sinp.orig (hOrigK ▸ List.getElem_mem hkO)
  have hSrcCoordEq :
      (sinp.bounds.mapM fun iv =>
        match iv.min with
        | some e => (evalPureInt fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice c)) e).toOption
        | none => none) =
      (sinp.orig.bounds.mapM fun iv =>
        match iv.min with
        | some e => (evalPureInt fnEnv (bindOutputCoords rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice c)) e).toOption
        | none => none) := by
    rw [hPointMapM _ _ hSanPts, hPointMapM _ _ hOrigPts, hDropEq]
    rw [evalPureBox_sanBounds_eq ha hSan hAg0 hsf hsinp ho (dropSlicedCoords sinp.orig.outputSlice c)]
  unfold evalCopyInputAt
  change
    (let sliceOk := (sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
        match sliceE? with
        | none => true
        | some e => match evalPureInt fnEnv curEnv e with | .ok v => c.getD d 0 == v | .error _ => false
      if !sliceOk then none
      else
        let outCropOk := match evalPureBox fnEnv curEnv sinp.outputCrop with | .ok box => MathBuf.coordInOptBox box c | .error _ => false
        if !outCropOk then none
        else
          match sinp.bounds.mapM fun iv => match iv.min with | some e => (evalPureInt fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice c)) e).toOption | none => none with
          | none => none
          | some cSrc =>
            let inCropOk := match evalPureBox fnEnv curEnv sinp.inputCrop with | .ok box => MathBuf.coordInOptBox box cSrc | .error _ => false
            if inCropOk && srcBuf.containsCoord cSrc then srcBuf.data cSrc
            else match padBuf? with | some padBuf => padBuf.data c | none => none) =
    (let sliceOk := (sinp.orig.outputSlice.zipIdx).all fun (sliceE?, d) =>
        match sliceE? with
        | none => true
        | some e => match evalPureInt fnEnv rootEnv e with | .ok v => c.getD d 0 == v | .error _ => false
      if !sliceOk then none
      else
        let outCropOk := match evalPureBox fnEnv rootEnv sinp.orig.outputCrop with | .ok box => MathBuf.coordInOptBox box c | .error _ => false
        if !outCropOk then none
        else
          match sinp.orig.bounds.mapM fun iv => match iv.min with | some e => (evalPureInt fnEnv (bindOutputCoords rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice c)) e).toOption | none => none with
          | none => none
          | some cSrc =>
            let inCropOk := match evalPureBox fnEnv rootEnv sinp.orig.inputCrop with | .ok box => MathBuf.coordInOptBox box cSrc | .error _ => false
            if inCropOk && srcBuf.containsCoord cSrc then srcBuf.data cSrc
            else match padBuf? with | some padBuf => padBuf.data c | none => none)
  dsimp only
  rw [hSlOkEq, hOCEqCur, hSrcCoordEq, hICEqCur]

/-! ### Section 4: Simulation Invariant & `emitFunc` Soundness / Completeness -/

/-- Per-buffer cell completion predicate tracked across execution. -/
abbrev DonePred := Var → Coord → Prop

/-- Runtime state for an allocated live internal buffer at the current scope. -/
structure LiveBufInfo where
  allocId   : AllocId
  allocDims : List DimVal
  elemSize  : Int
  storage   : MemoryType
  fullBuf   : BufferVal
  curBuf    : BufferVal

/-- Partial map tracking currently live internal buffers by symbol. -/
abbrev LiveMap := Var → Option LiveBufInfo

/-- Predicate characterizing an allocated internal buffer in `spec`. -/
def IsInternalBuf (spec : PipelineSpec) (b : BufferExpr) : Prop :=
  b ∈ spec.buffers ∧
  b.sym ∉ spec.inputs ∧
  b.sym ∉ spec.outputs ∧
  b.constant.isNone = true ∧
  (spec.findProducer? b.sym).isSome = true

/-- Immutable simulation context fixed after top-level checks & setup (before `makeLoop 0`). -/
structure SimCtx where
  spec      : PipelineSpec
  ap        : AnalyzedPipeline
  ha        : AnalyzedValid spec ap
  opEnv     : OpEnv
  rtEnv     : RuntimeOpEnv
  hRef      : rtEnv.Refines opEnv spec
  argVals   : List Int
  inBufs    : List BufferVal
  outBufs   : List BufferVal
  st₀       : RuntimeState
  hExt      : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap
  rootEnv   : Env
  hRootEnv  : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv
  sanEnv    : Env
  hSan      : ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv
  hInRank   : ∀ (i : Nat) (v : Var) (b : BufferExpr) (ib : BufferVal),
    spec.inputs[i]? = some v → spec.findBuffer? v = some b → inBufs[i]? = some ib → ib.rank = b.dims.length
  hOutRank  : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
    spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob → ob.rank = b.dims.length
  hOutNsa   : ∀ ob ∈ outBufs, NonSelfAliased ob
  hChecks   : RootChecksOk ap opEnv.exprFns sanEnv inBufs outBufs
  valMap    : Var → Option MathBuf
  hValMap   : ValMapValid opEnv spec rootEnv inBufs st₀.heap valMap
  hIntDom   : ∀ b, IsInternalBuf spec b →
    ∃ mb, valMap b.sym = some mb ∧
      ∀ box0 eBox0, ap.scopeBoundsAt 0 b.sym = some box0 →
        evalPureBox opEnv.exprFns sanEnv box0 = .ok eBox0 →
        ∀ c : Coord, MathBuf.CoordInOptBox eBox0 c → mb.ContainsCoord c
  hHoisted  : ∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val

/-- Additional completeness hypotheses unpacked from `FunctionalInputsSufficient`. -/
structure CompleteCtx (ctx : SimCtx) where
  hRun        : analyzePipeline ctx.spec ctx.ap.resolved = .ok ctx.ap
  outMathBufs : List MathBuf
  reqBox      : Var → Box
  hOutMBLen   : outMathBufs.length = ctx.spec.outputs.length
  hOutAgree   : ∀ (j : Nat) (v : Var) (ob : BufferVal) (om : MathBuf),
    ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob → outMathBufs[j]? = some om →
    ∃ mb, ctx.valMap v = some mb ∧ MathBuf.AgreeOnDomain ob.dims mb om
  hReq        : ReqBoxValid ctx.opEnv.exprFns ctx.spec ctx.rootEnv reqBox
  hInCov      : ∀ (i : Nat) (v : Var) (ib : BufferVal),
    ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib →
    ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv →
      BufferCoversOptInterval ib d (some iv.min, some iv.max)
  hConstCov   : ∀ (bExpr : BufferExpr) (cb : ConstBuffer),
    bExpr ∈ ctx.spec.buffers → bExpr.constant = some cb →
    ∀ (d : Nat) (iv : Interval), (reqBox bExpr.sym)[d]? = some iv →
      BufferCoversOptInterval (BufferVal.ofConst cb) d (some iv.min, some iv.max)
  hDef        : ∀ bExpr ∈ ctx.spec.buffers,
    ∃ mb, ctx.valMap bExpr.sym = some mb ∧
      ∀ c : Coord, Box.ContainsCoord (reqBox bExpr.sym) c →
        mb.ContainsCoord c ∧ (mb.data c).isSome
  hOutDef     : ∀ (j : Nat) (ob : BufferVal) (om : MathBuf),
    ctx.outBufs[j]? = some ob → outMathBufs[j]? = some om →
    ∀ c : Coord, ob.ContainsCoord c → (om.data c).isSome
  hIntElemSz  : ∀ bExpr ∈ ctx.spec.buffers,
    bExpr.sym ∉ ctx.spec.inputs → bExpr.sym ∉ ctx.spec.outputs → bExpr.constant.isNone →
    ∃ sz : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv bExpr.elemSize = .ok sz ∧ sz ≥ 0
  hLoopsPure  : ∀ node ∈ ctx.spec.loops.loops,
    (∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s ∧ s > 0) ∧
    (∃ mw : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.maxWorkers = .ok mw)
  hCopyPure   : ∀ f ∈ ctx.spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    (∀ inp ∈ f.inputs,
      (∃ b, evalPureBox ctx.opEnv.exprFns ctx.rootEnv inp.inputCrop = .ok b) ∧
      (∃ b, evalPureBox ctx.opEnv.exprFns ctx.rootEnv inp.outputCrop = .ok b) ∧
      (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt ctx.opEnv.exprFns ctx.rootEnv e = .ok v) ∧
      (∀ o ∈ f.outputs, ∀ c : Coord, Box.ContainsCoord (reqBox o.buffer) c →
        ∀ iv ∈ inp.bounds, ∀ e, iv.min = some e →
          ∃ v : Int, evalPureInt ctx.opEnv.exprFns
            (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords inp.outputSlice c)) e = .ok v)) ∧
    (isPadded = true →
      ∀ o ∈ f.outputs, ∀ padInp, f.inputs[1]? = some padInp →
        ∀ (d : Nat) (ivO ivP : Interval),
          (reqBox o.buffer)[d]? = some ivO → (reqBox padInp.buffer)[d]? = some ivP →
          OptIntervalSubset (some ivO.min, some ivO.max) (some ivP.min, some ivP.max))

/-- Core simulation invariant maintained across `emitFunc`, `emitBufferDecl`, `emitLoopCrops`,
    `loopCrops`, and `makeLoop` at scope `r`. -/
structure SimInv (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap)
    (done : DonePred) (st : RuntimeState) : Prop where
  hr : r < ctx.spec.loops.size
  hHeapLen : ctx.st₀.heap.allocs.length ≤ st.heap.allocs.length
  hFrame : HeapFrame ctx.outBufs ctx.st₀.heap st.heap
  hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v
  hAncLV : ∀ a, 1 ≤ a → ctx.spec.loops.Ancestor a r →
    (∃ v : Int, env (ctx.ap.resolved.loopVar a) = some (.int v)) ∧
    ∀ sa, ctx.ap.findScope? a = some sa → ∃ stp : Int, evalPureInt ctx.opEnv.exprFns env sa.step = .ok stp
  hHoist : ∀ p ∈ ctx.ap.hoistedScalars,
    ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ env p.1 = some (.int val)
  hExtIn : ∀ (i : Nat) (v : Var) (ib : BufferVal),
    ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib → env.lookupBuf v = some ib
  hConst : ∀ b ∈ ctx.spec.buffers, ∀ cb, b.constant = some cb →
    env.lookupBuf b.sym = some (BufferVal.ofConst cb)
  hExtOut : ∀ (j : Nat) (v : Var) (ob0 : BufferVal),
    ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 →
    ∃ curOb : BufferVal,
      env.lookupBuf v = some curOb ∧
      curOb.rank = ob0.rank ∧
      (curOb.backing = ob0.backing ∨ curOb.backing = .none) ∧
      (∀ c : Coord, curOb.ContainsCoord c →
        curOb.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ curOb.toAllocCoord c = ob0.toAllocCoord c) ∧
      NonBroadcast curOb ∧
      NonSelfAliased curOb ∧
      CoordMapInRange curOb ∧
      (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage curOb a.dims) ∧
      ((∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
        ∃ curBox eCurBox, ctx.ap.scopeBoundsAt r v = some curBox ∧
          evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox ∧
          ∀ c : Coord, curOb.ContainsCoord c ↔ MathBuf.CoordInOptBox eCurBox c) ∧
      (∀ mb, ctx.valMap v = some mb →
        ∀ c : Coord, ob0.ContainsCoord c → done v c → st.heap.readBuf ob0 c = mb.data c)
  hLiveSound : ∀ v info, live v = some info →
    ∃ b, ctx.spec.findBuffer? v = some b ∧ IsInternalBuf ctx.spec b ∧
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt v) r
  hLiveProps : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info →
    ctx.st₀.heap.allocs.length ≤ info.allocId.id ∧
    info.allocId.id < st.heap.allocs.length ∧
    (∃ a, st.heap.get? info.allocId = some a ∧ a.alive = true ∧
      a.dims = info.allocDims ∧ a.elemSize = info.elemSize ∧ a.storage = info.storage) ∧
    info.fullBuf.rank = b.dims.length ∧
    info.fullBuf.backing = .alloc info.allocId ∧
    NonBroadcast info.fullBuf ∧
    NonSelfAliased info.fullBuf ∧
    CoordMapInRange info.fullBuf ∧
    InjectiveStorage info.fullBuf info.allocDims ∧
    (∃ allocBox eAllocBox,
      ctx.ap.scopeBoundsAt (ctx.ap.resolved.storeAt b.sym) b.sym = some allocBox ∧
      evalPureBox ctx.opEnv.exprFns env allocBox = .ok eAllocBox ∧
      ∀ c : Coord, info.fullBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eAllocBox c) ∧
    env.lookupBuf b.sym = some info.curBuf ∧
    env.lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf ∧
    (∀ n u, ctx.ap.findNode? b.sym = some n → n.uncroppedSym = some u → env.lookupBuf u = some info.fullBuf) ∧
    info.curBuf.rank = b.dims.length ∧
    (info.curBuf.backing = .alloc info.allocId ∨ info.curBuf.backing = .none) ∧
    (∀ c : Coord, info.curBuf.ContainsCoord c →
      info.curBuf.backing = .alloc info.allocId ∧
      info.fullBuf.ContainsCoord c ∧
      info.curBuf.toAllocCoord c = info.fullBuf.toAllocCoord c) ∧
    NonBroadcast info.curBuf ∧
    NonSelfAliased info.curBuf ∧
    CoordMapInRange info.curBuf ∧
    InjectiveStorage info.curBuf info.allocDims ∧
    ((∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      ∃ curBox eCurBox, ctx.ap.scopeBoundsAt r b.sym = some curBox ∧
        evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox ∧
        ∀ c : Coord, info.curBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eCurBox c) ∧
    (∀ mb, ctx.valMap b.sym = some mb →
      (∀ c : Coord, info.fullBuf.ContainsCoord c →
        st.heap.readBuf info.fullBuf c = none ∨ st.heap.readBuf info.fullBuf c = mb.data c) ∧
      (∀ c : Coord, info.fullBuf.ContainsCoord c → done b.sym c →
        st.heap.readBuf info.fullBuf c = mb.data c))
  hLiveDisj : ∀ v₁ v₂ info₁ info₂, v₁ ≠ v₂ → live v₁ = some info₁ → live v₂ = some info₂ →
    info₁.allocId ≠ info₂.allocId

/-- Precondition on `done` needed to execute `emitFunc ap sf` at scope `r`:
    every internal buffer read by `sf` is already `done` throughout some common ancestor `r_anc`
    of `r` and its producer's `computeAt`, with its evaluated scope bounds `eIn` witnessed. -/
def PreFuncInputsDone (ctx : SimCtx) (r : LoopRef) (env : Env) (done : DonePred) (f : Func) : Prop :=
  ∀ inp ∈ f.inputs, ∀ inBuf prod,
    ctx.spec.findBuffer? inp.buffer = some inBuf →
    IsInternalBuf ctx.spec inBuf →
    ctx.spec.findProducer? inBuf.sym = some prod →
    ∃ r_anc inBox eIn,
      ctx.spec.loops.Ancestor r_anc r ∧
      ctx.spec.loops.Ancestor r_anc (ctx.ap.resolved.computeAt prod.id) ∧
      ctx.ap.scopeBoundsAt r_anc inBuf.sym = some inBox ∧
      evalPureBox ctx.opEnv.exprFns env inBox = .ok eIn ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eIn c → done inBuf.sym c

/-- Postcondition on `done'` after executing `emitFunc ap sf` at scope `r`. -/
def FuncPostDone (ctx : SimCtx) (r : LoopRef) (env : Env) (f : Func) (done done' : DonePred) : Prop :=
  (∀ v c, done v c → done' v c) ∧
  ∀ o ∈ f.outputs, ∃ ob eob,
    ctx.ap.scopeBoundsAt r o.buffer = some ob ∧
    evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
    ∀ c : Coord, MathBuf.CoordInOptBox eob c → done' o.buffer c

/-- `buildSpecEnv` binds every external output buffer symbol `spec.outputs[j]` to `outBufs[j]`. -/
theorem buildSpecEnv_lookupBuf_out {fnEnv : PureExprEnv} {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {ρ : Env}
    (hLenO : outBufs.length = spec.outputs.length)
    (hRoot : buildSpecEnv fnEnv spec argVals inBufs outBufs = .ok ρ)
    (j : Nat) (v : Var) (ob : BufferVal)
    (hvj : spec.outputs[j]? = some v) (hobj : outBufs[j]? = some ob) :
    ρ.lookupBuf v = some ob := by
  unfold buildSpecEnv at hRoot
  have hLetsPres : ∀ (ls : List (Var × Expr)) (e0 e1 : Env),
      (∀ p ∈ ls, p.1 ≠ v) →
      ls.foldlM (fun e (w, ex) => do let rv ← evalPureExpr fnEnv e ex; .ok (e.set w rv)) e0 = .ok e1 →
      e1 v = e0 v := by
    intro ls; induction ls with
    | nil => intro e0 e1 _ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
    | cons p rest ih =>
      intro e0 e1 hne h
      simp only [List.foldlM_cons, bind, Except.bind] at h
      cases he : evalPureExpr fnEnv e0 p.2 with
      | error _ => simp [he] at h
      | ok rv =>
        simp only [he] at h
        rw [ih _ e1 (fun q hq => hne q (List.mem_cons_of_mem _ hq)) h,
            Env.set_ne e0 rv (hne p List.mem_cons_self).symm]
  have hNoLet : ∀ p ∈ spec.lets, p.1 ≠ v := by
    intro p hp heq
    obtain ⟨b, hfb, _, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hvj)
    have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact (hv.buffers_disjoint_args_lets b hbm.1).2.1 (by rw [hbm.2, ← heq]; exact List.mem_map.mpr ⟨p, hp, rfl⟩)
  have hEnvEq : ρ v = ((spec.outputs.zip outBufs).foldl (fun e (w, b) => e.set w (.buf b))
      ((spec.inputs.zip inBufs).foldl (fun e (w, b) => e.set w (.buf b))
        ((spec.args.zip argVals).foldl (fun e (w, x) => e.set w (.int x)) Env.empty))) v :=
    hLetsPres spec.lets _ ρ hNoLet hRoot
  have hZipFold : ∀ (vs : List Var) (bs : List BufferVal) (e0 : Env),
      vs.Nodup → bs.length = vs.length →
      ∀ (k : Nat), vs[k]? = some v → bs[k]? = some ob →
      ((vs.zip bs).foldl (fun e (w, b) => e.set w (.buf b)) e0) v = some (.buf ob) := by
    intro vs; induction vs with
    | nil => intro _ _ _ _ _ hk _; simp at hk
    | cons w wr ih =>
      intro bs e0 hnd hlen k hk hbk
      cases bs with
      | nil => simp at hlen
      | cons b0 br =>
        obtain ⟨hwNot, hndR⟩ := List.nodup_cons.mp hnd
        simp only [List.zip_cons_cons, List.foldl_cons]
        cases k with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hk hbk; subst hk; subst hbk
          have hPres : ∀ (xs : List Var) (ys : List BufferVal) (e : Env),
              w ∉ xs → ((xs.zip ys).foldl (fun e' (u, b) => e'.set u (.buf b)) e) w = e w := by
            intro xs; induction xs with
            | nil => intro _ _ _; rfl
            | cons u ur ihu =>
              intro ys e hnu
              cases ys with
              | nil => rfl
              | cons y yr =>
                simp only [List.zip_cons_cons, List.foldl_cons]
                rw [ihu yr _ (fun h => hnu (List.mem_cons_of_mem _ h)),
                    Env.set_ne e _ (fun h => hnu (by rw [h]; exact List.mem_cons_self))]
          rw [hPres wr br _ hwNot]
          simp [Env.set]
        | succ k' =>
          simp only [List.getElem?_cons_succ] at hk hbk
          exact ih br _ hndR (by simpa using hlen) k' hk hbk
  have hOutNd : spec.outputs.Nodup := (List.nodup_append.mp hv.ext_nodup).2.1
  unfold Env.lookupBuf
  rw [hEnvEq, hZipFold spec.outputs outBufs _ hOutNd hLenO j hvj hobj]; rfl

/-- External input buffers are never modified by `HeapFrame`, so `readMathBuf` matches `st₀.heap`. -/
theorem SimCtx.inBuf_read_eq (ctx : SimCtx) {h : Heap} (hFrame : HeapFrame ctx.outBufs ctx.st₀.heap h)
    {ib : BufferVal} (hib : ib ∈ ctx.inBufs) :
    readMathBuf h ib = readMathBuf ctx.st₀.heap ib := by
  apply readMathBuf_sameOutside hFrame.1
  intro id hback
  refine ⟨?_, ?_⟩
  · intro hmem
    obtain ⟨ob, hob, hid⟩ := List.mem_filterMap.mp hmem
    unfold BufferVal.allocId? BufBacking.allocId? at hid
    cases hbk : ob.backing with
    | none | const _ => simp [hbk] at hid
    | alloc id' =>
      simp only [hbk, Option.some.injEq] at hid; subst id'
      exact ctx.hExt.2.2.2.2.2.2.2.2.2.1 ib hib ob hob id hback hbk
  · have hLive := ctx.hExt.2.2.2.1 ib hib id hback
    unfold Heap.isLive at hLive
    cases hg : ctx.st₀.heap.get? id with
    | none => simp [hg] at hLive
    | some _ => rfl

/-- Any live internal allocation is disjoint from all external inputs and outputs (it has `id ≥ st₀.heap.allocs.length`). -/
theorem SimInv.live_alloc_disj_ext {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo}
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hLive : live b.sym = some info) :
    (∀ ib ∈ ctx.inBufs, ib.backing ≠ .alloc info.allocId) ∧
    (∀ ob ∈ ctx.outBufs, ob.backing ≠ .alloc info.allocId) := by
  have hGe := (hInv.hLiveProps b info hfb hLive).1
  constructor
  · intro ib hib hbk
    have hL := ctx.hExt.2.2.2.1 ib hib info.allocId hbk
    unfold Heap.isLive Heap.get? at hL
    cases hg : ctx.st₀.heap.allocs[info.allocId.id]? with
    | none => simp [hg] at hL
    | some _ => have := (List.getElem?_eq_some_iff.mp hg).1; omega
  · intro ob hob hbk
    have hL := ctx.hExt.2.2.2.2.1 ob hob info.allocId hbk
    unfold Heap.isLive Heap.get? at hL
    cases hg : ctx.st₀.heap.allocs[info.allocId.id]? with
    | none => simp [hg] at hL
    | some _ => have := (List.getElem?_eq_some_iff.mp hg).1; omega

/-- Helper: `inputSymForUse ap v = v` whenever `v` is an external input, external output, or constant buffer. -/
theorem inputSymForUse_eq_self_of_extOrConst {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers)
    (h : b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) :
    inputSymForUse ap b.sym = b.sym := by
  unfold inputSymForUse
  obtain ⟨n, hfn, _, _, _, _, _, _, _, _, _, hNeeds, _⟩ := ha.nodes_complete b hb
  rw [hfn]
  have hF : n.needsUncropped = false := by
    cases hn : n.needsUncropped with
    | false => rfl
    | true =>
      obtain ⟨hni, hno, hnc, _⟩ := hNeeds.mp hn
      rcases h with h1 | h2 | h3
      · exact absurd h1 hni
      · exact absurd h2 hno
      · cases hcb : b.constant <;> simp [hcb] at hnc h3
  simp [hF]

/-- Helper: reading `BufferVal.ofConst cb` agrees with `MathBuf.ofConst cb` wherever `ContainsCoord` holds. -/
theorem readBuf_ofConst_eq (h : Heap) (cb : ConstBuffer) {c : Coord}
    (hc : (BufferVal.ofConst cb).ContainsCoord c) :
    h.readBuf (BufferVal.ofConst cb) c = (MathBuf.ofConst cb).data c := by
  have hCont : (BufferVal.ofConst cb).containsCoord c = true := (containsCoord_iff _ _).mpr hc
  have hToA : (BufferVal.ofConst cb).toAllocCoord c = canonCoord cb.dims.length c := by
    unfold BufferVal.toAllocCoord BufferVal.ofConst CoordMap.identity canonCoord
    apply List.ext_getElem
    · simp [CoordMap.eval]
    · intro i hi1 hi2
      simp [CoordMap.eval, AxisExpr.eval, AxisExpr.var]
  unfold Heap.readBuf
  rw [hCont]
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hToA]
  simp only [BufferVal.ofConst, MathBuf.ofConst, ConstBuffer.read]
  have hFoldEq : foldCoord cb.dims (canonCoord cb.dims.length c) = foldCoord cb.dims c := by
    unfold foldCoord
    apply List.map_congr_left
    intro p hp
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
    have hk' : k < cb.dims.length := by simpa using hk
    rw [List.getElem_zipIdx] at hgk; rw [← hgk]
    simp only [Nat.zero_add]
    rw [canonCoord_getD hk']
  rw [hFoldEq]

/-- Helper: `readBuf` equality between a cropped view `curBuf` and its base `baseBuf` on any coord
    contained in `curBuf`. -/
theorem readBuf_view_eq (h : Heap) {curBuf baseBuf : BufferVal} {c : Coord}
    (hc : curBuf.ContainsCoord c)
    (hBack : curBuf.backing = baseBuf.backing)
    (hBaseC : baseBuf.ContainsCoord c)
    (hMap : curBuf.toAllocCoord c = baseBuf.toAllocCoord c) :
    h.readBuf curBuf c = h.readBuf baseBuf c := by
  unfold Heap.readBuf
  rw [(containsCoord_iff curBuf c).mpr hc, (containsCoord_iff baseBuf c).mpr hBaseC, hBack, hMap]

/-- Helper: `Heap.isLive` for any allocation of `ctx.outBufs` in a framed heap `h`. -/
theorem SimCtx.outBuf_isLive (ctx : SimCtx) {h : Heap} (hFrame : HeapFrame ctx.outBufs ctx.st₀.heap h)
    {ob : BufferVal} (hob : ob ∈ ctx.outBufs) {id : AllocId} (hbk : ob.backing = .alloc id) :
    h.isLive id = true := by
  have hL0 := ctx.hExt.2.2.2.2.1 ob hob id hbk
  unfold Heap.isLive at hL0 ⊢
  cases hg0 : ctx.st₀.heap.get? id with
  | none => simp [hg0] at hL0
  | some a0 =>
    simp only [hg0] at hL0
    obtain ⟨a1, hg1, _, _, _, hAl, _⟩ := hFrame.2 ob id a0 hob hbk hg0
    rw [hg1]; simp [hAl, hL0]

/-- Helper: `Heap.isLive` for any allocation of `ctx.inBufs` in a framed heap `h`. -/
theorem SimCtx.inBuf_isLive (ctx : SimCtx) {h : Heap} (hFrame : HeapFrame ctx.outBufs ctx.st₀.heap h)
    {ib : BufferVal} (hib : ib ∈ ctx.inBufs) {id : AllocId} (hbk : ib.backing = .alloc id) :
    h.isLive id = true := by
  have hL0 := ctx.hExt.2.2.2.1 ib hib id hbk
  unfold Heap.isLive at hL0 ⊢
  cases hg0 : ctx.st₀.heap.get? id with
  | none => simp [hg0] at hL0
  | some a0 =>
    simp only [hg0] at hL0
    have hNotMod : id ∉ ctx.outBufs.filterMap BufferVal.allocId? := by
      intro hm
      obtain ⟨ob, hob, hid⟩ := List.mem_filterMap.mp hm
      unfold BufferVal.allocId? BufBacking.allocId? at hid
      cases hbk' : ob.backing with
      | none | const _ => simp [hbk'] at hid
      | alloc id' =>
        simp only [hbk', Option.some.injEq] at hid; subst id'
        exact ctx.hExt.2.2.2.2.2.2.2.2.2.1 ib hib ob hob id hbk hbk'
    have hg1 := hFrame.1 id a0 hNotMod hg0
    rw [hg1]; exact hL0

/-- Helper: `evalPureBox` of all outputs of `sf` at `r` from `SimInv` (when `computeAt sf.orig.id = r`). -/
theorem SimInv.evalOutBoxes_at_r {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r) :
    ∃ (outBoxesR : List BoxExpr) (eOutBoxesR : List (List (Option Int × Option Int))) (outBufsC : List BufferVal),
      sf.orig.outputs.mapM (fun o => ctx.ap.scopeBoundsAt r o.buffer) = some outBoxesR ∧
      outBoxesR.length = sf.orig.outputs.length ∧
      eOutBoxesR.length = outBoxesR.length ∧
      lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufsC ∧
      outBufsC.length = sf.orig.outputs.length ∧
      (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
        outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob →
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob) ∧
      (∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (eob : List (Option Int × Option Int)),
        sf.orig.outputs[k]? = some o → outBufsC[k]? = some curB → eOutBoxesR[k]? = some eob →
        ∀ c : Coord, curB.ContainsCoord c ↔ MathBuf.CoordInOptBox eob c) := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  have hPerOut : ∀ (k : Nat) (hk : k < sf.orig.outputs.length),
      ∃ (ob : BoxExpr) (eob : List (Option Int × Option Int)) (curB : BufferVal),
        ctx.ap.scopeBoundsAt r (sf.orig.outputs[k]'hk).buffer = some ob ∧
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        env.lookupBuf (sf.orig.outputs[k]'hk).buffer = some curB ∧
        (∀ c : Coord, curB.ContainsCoord c ↔ MathBuf.CoordInOptBox eob c) := by
    intro k hk
    set o := sf.orig.outputs[k]
    have ho : o ∈ sf.orig.outputs := List.getElem_mem hk
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    have hProd : ctx.spec.findProducer? o.buffer = some sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩
    have hAncF : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt sf.orig.id) := by
      rw [hComp]; exact LoopNest.Ancestor.refl r
    by_cases hOut : o.buffer ∈ ctx.spec.outputs
    · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
      have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
      obtain ⟨curOb, hLk, _, _, _, _, _, _, _, hDom, _⟩ :=
        hInv.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
      obtain ⟨curBox, eCurBox, hBox, hEv, hIff⟩ := hDom ⟨sf.orig, hProd, hAncF⟩
      exact ⟨curBox, eCurBox, curOb, hBox, hEv, hLk, hIff⟩
    · have hni : bo.sym ∉ ctx.spec.inputs := by
        intro hIn
        obtain ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bo.sym hIn
        exact hNoOut sf.orig hfMem o ho hboMem.2.symm
      have hnc : bo.constant.isNone = true := by
        cases hcb : bo.constant with
        | none => rfl
        | some cb =>
          exact absurd hboMem.2.symm ((hv.buffers_disjoint_args_lets bo hboMem.1).2.2 (by simp [hcb]) sf.orig hfMem o ho)
      have hInt : IsInternalBuf ctx.spec bo :=
        ⟨hboMem.1, hni, hboMem.2 ▸ hOut, hnc, by rw [hboMem.2, hProd]; rfl⟩
      have hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bo.sym) r := by
        have hStV := hv.storeAt_internal_valid bo hboMem.1 hni (hboMem.2 ▸ hOut) hnc sf.orig (hboMem.2 ▸ hProd)
        have hDefC := (hv.func_scopes_valid sf.orig hfMem).2.2
        rw [hComp] at hDefC
        exact LoopNest.Ancestor.trans hStV.2.1 hDefC
      have hSome := hLiveComp bo hInt hStAnc
      cases hLv : live bo.sym with
      | none => simp [hLv] at hSome
      | some info =>
        have hLP := hInv.hLiveProps bo info (hboMem.2 ▸ hfbo) hLv
        obtain ⟨curBox, eCurBox, hBox, hEv, hIff⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          ⟨sf.orig, hboMem.2 ▸ hProd, hAncF⟩
        exact ⟨curBox, eCurBox, info.curBuf, hboMem.2 ▸ hBox, hEv, hboMem.2 ▸ hLP.2.2.2.2.2.2.2.2.2.2.1, hIff⟩
  let outBoxesR : List BoxExpr :=
    (List.range sf.orig.outputs.length).attach.map fun ⟨k, hk⟩ =>
      Classical.choose (hPerOut k (List.mem_range.mp hk))
  let eOutBoxesR : List (List (Option Int × Option Int)) :=
    (List.range sf.orig.outputs.length).attach.map fun ⟨k, hk⟩ =>
      Classical.choose (Classical.choose_spec (hPerOut k (List.mem_range.mp hk)))
  let outBufsC : List BufferVal :=
    (List.range sf.orig.outputs.length).attach.map fun ⟨k, hk⟩ =>
      Classical.choose (Classical.choose_spec (Classical.choose_spec (hPerOut k (List.mem_range.mp hk))))
  have hMapM : sf.orig.outputs.mapM (fun o => ctx.ap.scopeBoundsAt r o.buffer) = some outBoxesR := by
    have hAux : ∀ (xs : List FuncOutput) (ys : List BoxExpr),
        xs.length = ys.length →
        (∀ (k : Nat) (o : FuncOutput) (b : BoxExpr), xs[k]? = some o → ys[k]? = some b →
          ctx.ap.scopeBoundsAt r o.buffer = some b) →
        xs.mapM (fun o => ctx.ap.scopeBoundsAt r o.buffer) = some ys := by
      intro xs; induction xs with
      | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => simp at hl
      | cons x xr ih =>
        intro ys hl hall; cases ys with | nil => simp at hl | cons y yr =>
        have h0 := hall 0 x y rfl rfl
        have hr' := ih yr (by simpa using hl) (fun k o b ho hb => hall (k + 1) o b (by simpa using ho) (by simpa using hb))
        simp [List.mapM_cons, h0, hr', bind, Option.bind, pure]
    apply hAux sf.orig.outputs outBoxesR (by simp [outBoxesR])
    intro k o ob ho hob
    have hk : k < sf.orig.outputs.length := (List.getElem?_eq_some_iff.mp ho).1
    have hoEq : o = sf.orig.outputs[k] := Option.some.inj (ho.symm.trans (List.getElem?_eq_getElem hk))
    have hobEq : ob = Classical.choose (hPerOut k hk) := by
      rw [List.getElem?_eq_getElem (by simp [outBoxesR, hk])] at hob
      simp only [outBoxesR, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hob
      exact hob.symm
    subst o; subst ob
    exact (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (hPerOut k hk)))).1
  have hLkBufs : lookupBuffers env (sf.orig.outputs.map (·.buffer)) = .ok outBufsC := by
    rw [lookupBuffers_ok_iff]
    refine ⟨by simp [outBufsC], fun k v bv hv' hbv => ?_⟩
    have hk : k < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hv').1; simpa using this
    have hvEq : v = sf.orig.outputs[k].buffer := by
      rw [List.getElem?_map, List.getElem?_eq_getElem hk] at hv'; simp at hv'; exact hv'.symm
    have hbvEq : bv = Classical.choose (Classical.choose_spec (Classical.choose_spec (hPerOut k hk))) := by
      rw [List.getElem?_eq_getElem (by simp [outBufsC, hk])] at hbv
      simp only [outBufsC, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hbv
      exact hbv.symm
    subst v; subst bv
    exact (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (hPerOut k hk)))).2.2.1
  refine ⟨outBoxesR, eOutBoxesR, outBufsC, hMapM, by simp [outBoxesR], by simp [eOutBoxesR, outBoxesR],
    hLkBufs, by simp [outBufsC], ?_, ?_⟩
  · intro k ob eob hob heob
    have hk : k < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hob).1; simpa [outBoxesR] using this
    have hobEq : ob = Classical.choose (hPerOut k hk) := by
      rw [List.getElem?_eq_getElem (by simp [outBoxesR, hk])] at hob
      simp only [outBoxesR, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hob
      exact hob.symm
    have heobEq : eob = Classical.choose (Classical.choose_spec (hPerOut k hk)) := by
      rw [List.getElem?_eq_getElem (by simp [eOutBoxesR, hk])] at heob
      simp only [eOutBoxesR, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at heob
      exact heob.symm
    subst ob; subst eob
    exact (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (hPerOut k hk)))).2.1
  · intro k o curB eob ho hcur heob
    have hk : k < sf.orig.outputs.length := (List.getElem?_eq_some_iff.mp ho).1
    have hcurEq : curB = Classical.choose (Classical.choose_spec (Classical.choose_spec (hPerOut k hk))) := by
      rw [List.getElem?_eq_getElem (by simp [outBufsC, hk])] at hcur
      simp only [outBufsC, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hcur
      exact hcur.symm
    have heobEq : eob = Classical.choose (Classical.choose_spec (hPerOut k hk)) := by
      rw [List.getElem?_eq_getElem (by simp [eOutBoxesR, hk])] at heob
      simp only [eOutBoxesR, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at heob
      exact heob.symm
    subst curB; subst eob
    exact (Classical.choose_spec (Classical.choose_spec (Classical.choose_spec (hPerOut k hk)))).2.2.2

/-- Helper: lookup all runtime input buffers of `sf` via `inputSymForUse`, plus agreement with `inMBs`
    under `RespectsBounds` for `.call` funcs. -/
theorem SimInv.lookupCallInputs {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ inBufsC : List BufferVal,
      lookupBuffers env (sf.inputs.map fun sinp => inputSymForUse ctx.ap sinp.orig.buffer) = .ok inBufsC ∧
      inBufsC.length = sf.orig.inputs.length ∧
      (∀ b ∈ inBufsC, ∀ id, b.backing = .alloc id → st.heap.isLive id = true) ∧
      (∀ (i : Nat) (ib : BufferVal) (sinp : SanitizedFuncInput),
        inBufsC[i]? = some ib → sf.inputs[i]? = some sinp →
        (∃ k : Nat, ctx.spec.inputs[k]? = some sinp.orig.buffer ∧ ctx.inBufs[k]? = some ib) ∨
        (∃ b cb, ctx.spec.findBuffer? sinp.orig.buffer = some b ∧ b.constant = some cb ∧ ib = BufferVal.ofConst cb) ∨
        (∃ b info, ctx.spec.findBuffer? sinp.orig.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
          live b.sym = some info ∧ ib = info.fullBuf)) ∧
      (∀ {outBoxesR : List BoxExpr} {eOutBoxesR : List (List (Option Int × Option Int))},
        sf.orig.outputs.mapM (fun o => ctx.ap.scopeBoundsAt r o.buffer) = some outBoxesR →
        eOutBoxesR.length = outBoxesR.length →
        (∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
          outBoxesR[k]? = some ob → eOutBoxesR[k]? = some eob → evalPureBox ctx.opEnv.exprFns env ob = .ok eob) →
        ∀ (inMBs : List MathBuf),
          inMBs.length = sf.orig.inputs.length →
          (∀ (i : Nat) (inp : FuncInput), sf.orig.inputs[i]? = some inp →
            ∃ b, ctx.valMap inp.buffer = some b ∧ inMBs[i]? = some b) →
          ∀ (j : Nat) (o : FuncOutput) (eobR : List (Option Int × Option Int)),
            sf.orig.outputs[j]? = some o → eOutBoxesR[j]? = some eobR →
            ∀ c : Coord, MathBuf.CoordInOptBox eobR c →
              ∀ (i : Nat) (inp : FuncInput) (b₁ b₂ : MathBuf) (reqBox : List (Option Int × Option Int)),
                sf.orig.inputs[i]? = some inp →
                (inBufsC.map (readMathBuf st.heap))[i]? = some b₁ →
                inMBs[i]? = some b₂ →
                evalPureBox ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims c) inp.bounds = .ok reqBox →
                MathBuf.AgreeOnOptBox reqBox b₁ b₂) := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  have hLenI : sf.inputs.length = sf.orig.inputs.length := (ctx.ha.sanFuncs_props sf hsf).2.1
  have hPerIn : ∀ (i : Nat) (hi : i < sf.inputs.length),
      ∃ ib : BufferVal,
        env.lookupBuf (inputSymForUse ctx.ap (sf.inputs[i]'hi).orig.buffer) = some ib ∧
        (∀ id, ib.backing = .alloc id → st.heap.isLive id = true) ∧
        ((∃ k : Nat, ctx.spec.inputs[k]? = some (sf.inputs[i]'hi).orig.buffer ∧ ctx.inBufs[k]? = some ib) ∨
         (∃ b cb, ctx.spec.findBuffer? (sf.inputs[i]'hi).orig.buffer = some b ∧ b.constant = some cb ∧ ib = BufferVal.ofConst cb) ∨
         (∃ b info, ctx.spec.findBuffer? (sf.inputs[i]'hi).orig.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
           live b.sym = some info ∧ ib = info.fullBuf)) := by
    intro i hi
    set sinp := sf.inputs[i]
    have hiO : i < sf.orig.inputs.length := by omega
    have hOrigI : sinp.orig = sf.orig.inputs[i] :=
      ((ctx.ha.sanFuncs_props sf hsf).2.2.1 i sinp sf.orig.inputs[i]
        (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hiO)).1
    have hOrigMem : sinp.orig ∈ sf.orig.inputs := hOrigI ▸ List.getElem_mem hiO
    obtain ⟨b, hfb, _, _, _, _, hSrcCase⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hOrigMem
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    by_cases hIn : sinp.orig.buffer ∈ ctx.spec.inputs
    · obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hIn
      have hkB : k < ctx.inBufs.length := by have := ctx.hExt.2.1; omega
      have hSymEq : inputSymForUse ctx.ap sinp.orig.buffer = sinp.orig.buffer := by
        rw [← hbMem.2]; exact inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inl (hbMem.2 ▸ hIn))
      refine ⟨ctx.inBufs[k], ?_, ?_, Or.inl ⟨k, by rw [List.getElem?_eq_getElem hkI, hgkI], List.getElem?_eq_getElem hkB⟩⟩
      · rw [hSymEq]
        exact hInv.hExtIn k sinp.orig.buffer ctx.inBufs[k] (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkB)
      · intro id hbk
        exact ctx.inBuf_isLive hInv.hFrame (List.getElem_mem hkB) hbk
    · cases hcb : b.constant with
      | some cb =>
        have hSymEq : inputSymForUse ctx.ap sinp.orig.buffer = sinp.orig.buffer := by
          rw [← hbMem.2]; exact inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inr (Or.inr (by simp [hcb])))
        refine ⟨BufferVal.ofConst cb, ?_, ?_, Or.inr (Or.inl ⟨b, cb, hfb, hcb, rfl⟩)⟩
        · rw [hSymEq, ← hbMem.2]; exact hInv.hConst b hbMem.1 cb hcb
        · intro id hbk; simp [BufferVal.ofConst] at hbk
      | none =>
        have hno : b.sym ∉ ctx.spec.outputs := hbMem.2 ▸ hv.outputs_sinks sf.orig hfMem sinp.orig hOrigMem
        have hProdEx : ∃ g ∈ ctx.spec.funcs, ∃ o ∈ g.outputs, o.buffer = sinp.orig.buffer := by
          rcases hSrcCase with h1 | h2 | h3
          · exact absurd h1 hIn
          · simp [hcb] at h2
          · exact h3
        obtain ⟨prod, hProdMem, oP, hoP, hProdBuf⟩ := hProdEx
        have hProd : ctx.spec.findProducer? b.sym = some prod :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hProdMem, oP, hoP, hProdBuf.trans hbMem.2.symm⟩
        have hInt : IsInternalBuf ctx.spec b :=
          ⟨hbMem.1, hbMem.2 ▸ hIn, hno, by simp [hcb], by rw [hProd]; rfl⟩
        have hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r := by
          have hStV := hv.storeAt_internal_valid b hbMem.1 (hbMem.2 ▸ hIn) hno (by simp [hcb]) prod hProd
          rw [← hComp]
          exact hStV.2.2 sf.orig hfMem ⟨sinp.orig, hOrigMem, hbMem.2.symm⟩
        have hSome := hLiveComp b hInt hStAnc
        cases hLv : live b.sym with
        | none => simp [hLv] at hSome
        | some info =>
          have hLP := hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
          refine ⟨info.fullBuf, hbMem.2 ▸ hLP.2.2.2.2.2.2.2.2.2.2.2.1, ?_, Or.inr (Or.inr ⟨b, info, hfb, hInt, hLv, rfl⟩)⟩
          intro id hbk
          rw [hLP.2.2.2.2.1, BufBacking.alloc.injEq] at hbk; subst id
          obtain ⟨a, hga, hal, _⟩ := hLP.2.2.1
          simp [Heap.isLive, hga, hal]
  let inBufsC : List BufferVal :=
    (List.range sf.inputs.length).attach.map fun ⟨i, hi⟩ => Classical.choose (hPerIn i (List.mem_range.mp hi))
  have hLk : lookupBuffers env (sf.inputs.map fun sinp => inputSymForUse ctx.ap sinp.orig.buffer) = .ok inBufsC := by
    rw [lookupBuffers_ok_iff]
    refine ⟨by simp [inBufsC], fun i v bv hv' hbv => ?_⟩
    have hi : i < sf.inputs.length := by have := (List.getElem?_eq_some_iff.mp hv').1; simpa using this
    have hvEq : v = inputSymForUse ctx.ap sf.inputs[i].orig.buffer := by
      rw [List.getElem?_map, List.getElem?_eq_getElem hi] at hv'; simp at hv'; exact hv'.symm
    have hbvEq : bv = Classical.choose (hPerIn i hi) := by
      rw [List.getElem?_eq_getElem (by simp [inBufsC, hi])] at hbv
      simp only [inBufsC, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hbv
      exact hbv.symm
    subst v; subst bv
    exact (Classical.choose_spec (hPerIn i hi)).1
  have hCases : ∀ (i : Nat) (ib : BufferVal) (sinp : SanitizedFuncInput),
      inBufsC[i]? = some ib → sf.inputs[i]? = some sinp →
      (∃ k : Nat, ctx.spec.inputs[k]? = some sinp.orig.buffer ∧ ctx.inBufs[k]? = some ib) ∨
      (∃ b cb, ctx.spec.findBuffer? sinp.orig.buffer = some b ∧ b.constant = some cb ∧ ib = BufferVal.ofConst cb) ∨
      (∃ b info, ctx.spec.findBuffer? sinp.orig.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
        live b.sym = some info ∧ ib = info.fullBuf) := by
    intro i ib sinp hib hsinp
    have hi : i < sf.inputs.length := (List.getElem?_eq_some_iff.mp hsinp).1
    have hSEq : sinp = sf.inputs[i] := Option.some.inj (hsinp.symm.trans (List.getElem?_eq_getElem hi))
    have hBEq : ib = Classical.choose (hPerIn i hi) := by
      rw [List.getElem?_eq_getElem (by simp [inBufsC, hi])] at hib
      simp only [inBufsC, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hib
      exact hib.symm
    subst sinp; subst ib
    exact (Classical.choose_spec (hPerIn i hi)).2.2
  refine ⟨inBufsC, hLk, by simp [inBufsC, hLenI], ?_, hCases, ?_⟩
  · intro b hb id hbk
    obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hb
    have hiS : i < sf.inputs.length := by simpa [inBufsC] using hi
    have hbEq : b = Classical.choose (hPerIn i hiS) := by
      rw [← hgi]; simp [inBufsC]
    rw [hbEq] at hbk; exact (Classical.choose_spec (hPerIn i hiS)).2.1 id hbk
  · intro outBoxesR eOutBoxesR hOBR hLenER hEvR inMBs hInMBLen hInMBs j o eobR ho heobR c hc
      i inp b₁ b₂ reqBox hinp hb₁ hb₂ hReqOrig cSrc hcSrc
    have hiO : i < sf.orig.inputs.length := (List.getElem?_eq_some_iff.mp hinp).1
    have hiS : i < sf.inputs.length := by omega
    set sinp := sf.inputs[i]
    have hsinp : sinp ∈ sf.inputs := List.getElem_mem hiS
    have hOrigI : sinp.orig = inp := by
      have := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 i sinp inp
        (List.getElem?_eq_getElem hiS) hinp).1
      exact this
    have hiIB : i < inBufsC.length := by simp [inBufsC, hiS]
    set ib := inBufsC[i]
    have hb₁Eq : b₁ = readMathBuf st.heap ib := by
      rw [List.getElem?_map, List.getElem?_eq_getElem hiIB] at hb₁; simp at hb₁; exact hb₁.symm
    subst b₁
    obtain ⟨bVM, hVM, hMB2⟩ := hInMBs i inp hinp
    rw [hb₂, Option.some.injEq] at hMB2; subst bVM
    rcases hCases i ib sinp (List.getElem?_eq_getElem hiIB) (List.getElem?_eq_getElem hiS) with
      ⟨k, hkV, hkB⟩ | ⟨b, cb, hfb, hcb, hibEq⟩ | ⟨b, info, hfb, hInt, hLv, hibEq⟩
    · -- External input
      have hVMIn := ctx.hValMap.1 k sinp.orig.buffer ib hkV hkB
      rw [hOrigI] at hVMIn
      rw [hVMIn, Option.some.injEq] at hVM; subst b₂
      rw [ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hkB)]
    · -- Constant buffer
      rw [hibEq]
      have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      have hVMC := ctx.hValMap.2.1 b cb hbMem.1 hcb
      rw [hbMem.2, hOrigI] at hVMC
      rw [hVMC, Option.some.injEq] at hVM; subst b₂
      have hReqSan : evalPureBox ctx.opEnv.exprFns (bindOutputCoords ctx.sanEnv o.dims c) sinp.bounds = .ok reqBox := by
        rw [evalPureBox_sanBounds_eq ctx.ha ctx.hSan (fun _ _ => rfl) hsf hsinp (List.mem_of_getElem? ho) c, hOrigI]
        exact hReqOrig
      have hCont := call_const_in_bounds ctx.ha ctx.hSan ctx.hChecks hInv.hAg0 hsf hk
        hInv.hr hInv.hAncLV hOBR hLenER hEvR ho heobR hc hsinp hfb hcb hReqSan hcSrc
      exact readBuf_ofConst_eq st.heap cb hCont
    · -- Live internal buffer
      rw [hibEq]
      have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      have hLP := hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
      have hProdSome := hInt.2.2.2.2
      cases hProd : ctx.spec.findProducer? b.sym with
      | none => simp [hProd] at hProdSome
      | some prod =>
        obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ :=
          hPre inp (List.mem_of_getElem? hinp) b prod (hOrigI ▸ hfb) hInt hProd
        have hInCropPlain := (hv.call_inputs_plain sf.orig hfMem opId origScalars attrs hk inp
          (List.mem_of_getElem? hinp)).1
        have hOutSlicePlain := (hv.call_inputs_plain sf.orig hfMem opId origScalars attrs hk inp
          (List.mem_of_getElem? hinp)).2.2
        have hSinpSlicePlain : sinp.outputSlice.all Option.isNone = true := by
          have hSlShape := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 i sinp inp
            (List.getElem?_eq_getElem hiS) hinp).2.2.2.2.2.1
          rw [List.all_eq_true]; intro s? hs?
          obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
          have hSh := hSlShape d; rw [List.getElem?_eq_getElem hd, hgd] at hSh
          cases hOD : inp.outputSlice[d]? with
          | none => simp [hOD] at hSh; cases s? <;> simp_all
          | some os? =>
            have hN := List.all_eq_true.mp hOutSlicePlain os? (List.mem_of_getElem? hOD)
            cases os? with | some _ => simp at hN | none => simp [hOD] at hSh; cases s? <;> simp_all
        have hDropId : dropSlicedCoords sinp.outputSlice c = c := dropSlicedCoords_of_all_none hSinpSlicePlain c
        have hReqCur : evalPureBox ctx.opEnv.exprFns
            (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c)) sinp.bounds = .ok reqBox := by
          rw [hDropId, evalPureBox_sanBounds_eq ctx.ha ctx.hSan hInv.hAg0 hsf hsinp (List.mem_of_getElem? ho) c, hOrigI]
          exact hReqOrig
        have hCropCur : ∃ cropBox, evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok cropBox ∧
            MathBuf.CoordInOptBox cropBox cSrc := by
          have hAllU : ∀ box : BoxExpr, box.all isUnconstrainedInterval = true →
              ∃ eB, evalPureBox ctx.opEnv.exprFns env box = .ok eB ∧ ∀ x, MathBuf.CoordInOptBox eB x := by
            intro box; induction box with
            | nil => intro _; exact ⟨[], by simp [evalPureBox, pure, Except.pure], fun _ _ _ _ h => by simp at h⟩
            | cons iv rest ih =>
              intro hu; simp only [List.all_cons, Bool.and_eq_true, isUnconstrainedInterval,
                Option.isNone_iff_eq_none] at hu
              obtain ⟨eR, heR, hallR⟩ := ih hu.2
              refine ⟨(none, none) :: eR, ?_, fun x d lo? hi? hd => ?_⟩
              · simp only [evalPureBox, List.mapM_cons, evalPureInterval, hu.1.1, hu.1.2, bind, Except.bind,
                  pure, Except.pure] at heR ⊢
                rw [heR]
              · cases d with
                | zero => simp at hd; rcases hd with ⟨rfl, rfl⟩; simp
                | succ d' =>
                  have hTail : x.tail.getD d' 0 = x.getD (d' + 1) 0 := by cases x <;> rfl
                  simpa [hTail] using hallR x.tail d' lo? hi? (by simpa using hd)
          have hICSinp : sinp.inputCrop.all isUnconstrainedInterval = true := by
            have hSP := (ctx.ha.sanFuncs_props sf hsf).2.2.1 i sinp inp (List.getElem?_eq_getElem hiS) hinp
            have hLenIC := hSP.2.2.1
            have hEqIC := (hSP.2.2.2.2.2.2.2.2.2.2.2.1 ctx.hSan).2.2.2.1
            rw [List.all_eq_true]; intro iv hiv
            obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hiv
            have hdO : d < inp.inputCrop.length := by omega
            obtain ⟨h1, h2, _⟩ := hEqIC d iv inp.inputCrop[d] (by rw [List.getElem?_eq_getElem hd, hgd]) (List.getElem?_eq_getElem hdO)
            have hU := List.all_eq_true.mp hInCropPlain _ (List.getElem_mem hdO)
            simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU ⊢
            rw [hU.1] at h1; rw [hU.2] at h2
            exact ⟨Option.isNone_iff_eq_none.mp (by cases hm : iv.min <;> simp_all),
                   Option.isNone_iff_eq_none.mp (by cases hM : iv.max <;> simp_all)⟩
          obtain ⟨eB, hEB, hAllC⟩ := hAllU sinp.inputCrop hICSinp
          exact ⟨eB, hEB, hAllC cSrc⟩
        obtain ⟨cropBox, hEvCrop, hcCrop⟩ := hCropCur
        have hInAnc := input_in_scopeBounds_of_anc ctx.ha hsf hInv.hr (by rw [hComp]; exact LoopNest.Ancestor.refl r)
          hInv.hAncLV hOBR hLenER hEvR ho heobR hc hsinp hfb hInt.2.1 hInt.2.2.2.1 hProd hReqCur hEvCrop hcSrc hcCrop
        -- 1. `cSrc` is in `info.fullBuf` (apply `hInAnc` at `storeAt b.sym`)!
        obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff⟩ := hLP.2.2.2.2.2.2.2.2.2.1
        obtain ⟨_, _, _, hStAncR⟩ := hInv.hLiveSound b.sym info hLv
        have hStAncP : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) (ctx.ap.resolved.computeAt prod.id) := by
          have hStV := hv.storeAt_internal_valid b hInt.1 hInt.2.1 hInt.2.2.1 hInt.2.2.2.1 prod hProd
          exact LoopNest.Ancestor.trans hStV.2.1 (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.2
        have hcInFull : info.fullBuf.ContainsCoord cSrc :=
          (hFullIff cSrc).mpr (hInAnc (ctx.ap.resolved.storeAt b.sym) hStAncR hStAncP allocBox eAllocBox hAllocBox hEvAlloc)
        -- 2. `done b.sym cSrc` holds directly from `hDoneAnc`!
        have hDoneC : done b.sym cSrc :=
          hDoneAnc cSrc (hInAnc r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc)
        exact (hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 b₂ (by rw [hbMem.2, hOrigI]; exact hVM)).2 cSrc hcInFull hDoneC

/-- Helper: evaluate hoisted scalar references `sf.scalarVars.map (fun (v, _) => Expr.var v)`
    to the exact original scalar values of a `.call` func. -/
theorem SimInv.evalCallScalars {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs) :
    ∃ scalars : List Int,
      evalIntExprList ctx.rtEnv.exprFns (fun _ => true) env st (sf.scalarVars.map fun (v, _) => Expr.var v) =
        .ok (scalars, st) ∧
      origScalars.mapM (evalPureInt ctx.opEnv.exprFns ctx.rootEnv) = .ok scalars := by
  obtain ⟨hLenS, hLenSV, hMemHoist, hMatch, hEvEq⟩ :=
    (ctx.ha.sanFuncs_props sf hsf).2.2.2.1 opId origScalars attrs hk
  have hPure : isPureExprList (sf.scalarVars.map fun (v, _) => Expr.var v) = true := by
    suffices ∀ xs : List (Var × Expr), isPureExprList (xs.map fun (v, _) => Expr.var v) = true from this _
    intro xs; induction xs with | nil => rfl | cons _ _ ih => simp [isPureExprList, isPureExpr, ih]
  -- Evaluate `sf.scalars.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv)` using `hInv.hHoist`!
  have hPerSc : ∀ (k : Nat) (hk' : k < sf.scalarVars.length),
      ∃ val : Int,
        evalPureInt ctx.opEnv.exprFns ctx.sanEnv (sf.scalarVars[k]'hk').2 = .ok val ∧
        env (sf.scalarVars[k]'hk').1 = some (.int val) := fun k hk' =>
    hInv.hHoist (sf.scalarVars[k]'hk') (hMemHoist _ (List.getElem_mem hk'))
  let scalars : List Int :=
    (List.range sf.scalarVars.length).attach.map fun ⟨k, hk'⟩ => Classical.choose (hPerSc k (List.mem_range.mp hk'))
  have hSanSc : sf.scalars.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok scalars := by
    have hAux : ∀ (xs : List Expr) (ys : List Int),
        xs.length = ys.length →
        (∀ (k : Nat) (e : Expr) (v : Int), xs[k]? = some e → ys[k]? = some v →
          evalPureInt ctx.opEnv.exprFns ctx.sanEnv e = .ok v) →
        xs.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok ys := by
      intro xs; induction xs with
      | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => simp at hl
      | cons x xr ih =>
        intro ys hl hall; cases ys with | nil => simp at hl | cons y yr =>
        have h0 := hall 0 x y rfl rfl
        have hr := ih yr (by simpa using hl) (fun k e v he hv => hall (k + 1) e v (by simpa using he) (by simpa using hv))
        simp [List.mapM_cons, h0, hr, bind, Except.bind, pure, Except.pure]
    apply hAux sf.scalars scalars (by simp [scalars, hLenS, hLenSV])
    intro k e v he hv'
    have hk' : k < sf.scalarVars.length := by have := (List.getElem?_eq_some_iff.mp he).1; omega
    have hP := hMatch k sf.scalarVars[k] e (List.getElem?_eq_getElem hk') he
    have hvEq : v = Classical.choose (hPerSc k hk') := by
      rw [List.getElem?_eq_getElem (by simp [scalars, hk'])] at hv'
      simp only [scalars, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hv'
      exact hv'.symm
    subst v; rw [← hP]; exact (Classical.choose_spec (hPerSc k hk')).1
  have hOrigSc : origScalars.mapM (evalPureInt ctx.opEnv.exprFns ctx.rootEnv) = .ok scalars :=
    (hEvEq ctx.hSan).symm.trans hSanSc
  have hPureMap : (sf.scalarVars.map fun (v, _) => Expr.var v).mapM (evalPureInt ctx.rtEnv.exprFns env) = .ok scalars := by
    have hAux : ∀ (xs : List (Var × Expr)) (ys : List Int),
        xs.length = ys.length →
        (∀ (k : Nat) (p : Var × Expr) (v : Int), xs[k]? = some p → ys[k]? = some v →
          env p.1 = some (.int v)) →
        (xs.map fun (v, _) => Expr.var v).mapM (evalPureInt ctx.rtEnv.exprFns env) = .ok ys := by
      intro xs; induction xs with
      | nil => intro ys hl _; cases ys with | nil => rfl | cons _ _ => simp at hl
      | cons x xr ih =>
        intro ys hl hall; cases ys with | nil => simp at hl | cons y yr =>
        have h0 := hall 0 x y rfl rfl
        have hr := ih yr (by simpa using hl) (fun k p v hp hv => hall (k + 1) p v (by simpa using hp) (by simpa using hv))
        have hEv0 : evalPureInt ctx.rtEnv.exprFns env (.var x.1) = .ok y := by
          simp [evalPureInt, evalPureExpr, evalExpr, h0, Except.map, bind, Except.bind]
        simp [List.map_cons, List.mapM_cons, hEv0, hr, bind, Except.bind, pure, Except.pure]
    apply hAux sf.scalarVars scalars (by simp [scalars])
    intro k p v hp hv'
    have hk' : k < sf.scalarVars.length := (List.getElem?_eq_some_iff.mp hp).1
    have hpEq : p = sf.scalarVars[k] := Option.some.inj (hp.symm.trans (List.getElem?_eq_getElem hk'))
    have hvEq : v = Classical.choose (hPerSc k hk') := by
      rw [List.getElem?_eq_getElem (by simp [scalars, hk'])] at hv'
      simp only [scalars, List.getElem_map, List.getElem_attach, List.getElem_range, Option.some.injEq] at hv'
      exact hv'.symm
    subst p; subst v; exact (Classical.choose_spec (hPerSc k hk')).2
  refine ⟨scalars, ?_, hOrigSc⟩
  exact (evalIntExprList_of_pure_ok_iff hPure).mpr ⟨hPureMap, rfl⟩

/-- **Soundness of `emitFunc` for `.call`**. -/
theorem emitCall_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    (hEval : EvalStmt ctx.rtEnv env st (emitFunc ctx.ap sf) (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  unfold emitFunc at hEval
  rw [hk] at hEval
  cases hEval with
  | @call_ok _ _ _ _ _ _ _ _ inBufs outBufs scalars cb h' hLkIn hLkOut hEvSc hOps hCB =>
    obtain ⟨outBoxesR, eOutBoxesR, outBufsC, hOBR, hLenOBR, hLenER, hLkOut', hLenOutC, hEvR, hOutDom⟩ :=
      hInv.evalOutBoxes_at_r hLiveComp hsf hComp
    rw [hLkOut', Except.ok.injEq] at hLkOut; subst outBufsC
    obtain ⟨inBufsC, hLkIn', hLenInC, _, _, hInAgree⟩ :=
      hInv.lookupCallInputs hLiveComp hsf hk hComp hPre
    rw [hLkIn', Except.ok.injEq] at hLkIn; subst inBufsC
    obtain ⟨scalars', hEvSc', hOrigSc⟩ := hInv.evalCallScalars hsf hk
    rw [hEvSc', Except.ok.injEq, Prod.mk.injEq] at hEvSc
    rcases hEvSc with ⟨rfl, rfl⟩
    obtain ⟨opSpec, cb', hOpSpec, hRtOp, hMatches, _, hResp, _⟩ :=
      ctx.hRef.ops_refine sf.orig hfMem opId origScalars attrs hk
    rw [hRtOp, Option.some.injEq] at hOps; subst cb'
    obtain ⟨hCBPost, hCBAlloc, hCBSameOut⟩ := hMatches _ _ _ _ _ hCB
    -- Extract `FuncSatisfied` for `sf.orig`!
    obtain ⟨inMBs, hInMBLen, hInMBs, hKindSat⟩ := ctx.hValMap.2.2 sf.orig hfMem
    rw [hk] at hKindSat
    obtain ⟨opSpec', scalars'', hOpSpec', hOrigSc', hOutData⟩ := hKindSat
    rw [hOpSpec, Option.some.injEq] at hOpSpec'; subst opSpec'
    rw [hOrigSc, Except.ok.injEq] at hOrigSc'; subst scalars''
    -- Helper: classify any `ob ∈ outBufs` (either an external output view or a live internal buffer view).
    have hOutClassify : ∀ (k : Nat) (ob : BufferVal), outBufs[k]? = some ob →
        ∃ o : FuncOutput, sf.orig.outputs[k]? = some o ∧
          ((∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
              (ob.backing = ob0.backing ∨ ob.backing = .none) ∧
              (∀ c, ob.ContainsCoord c → ob.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ ob.toAllocCoord c = ob0.toAllocCoord c)) ∨
           (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
              live b.sym = some info ∧ ob = info.curBuf)) := by
      intro k ob hob
      have hkO : k < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hob).1; omega
      set o := sf.orig.outputs[k]
      have ho : o ∈ sf.orig.outputs := List.getElem_mem hkO
      have hLkK : env.lookupBuf o.buffer = some ob := by
        have := (lookupBuffers_ok_iff.mp hLkOut').2 k o.buffer ob (by rw [List.getElem?_map, List.getElem?_eq_getElem hkO]; rfl) hob
        exact this
      refine ⟨o, List.getElem?_eq_getElem hkO, ?_⟩
      by_cases hOut : o.buffer ∈ ctx.spec.outputs
      · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
        have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
        obtain ⟨curOb, hLkO, _, hBkC, hContP, _⟩ :=
          hInv.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
        rw [hLkO, Option.some.injEq] at hLkK; subst ob
        exact Or.inl ⟨j, ctx.outBufs[j], by rw [List.getElem?_eq_getElem hj, hgj], List.getElem?_eq_getElem hjB, hBkC, hContP⟩
      · obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
        have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
        have hni : bo.sym ∉ ctx.spec.inputs := fun hIn =>
          let ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bo.sym hIn; hNoOut sf.orig hfMem o ho hboMem.2.symm
        have hnc : bo.constant.isNone = true := by
          cases hcb : bo.constant with | none => rfl | some _ =>
          exact absurd hboMem.2.symm ((hv.buffers_disjoint_args_lets bo hboMem.1).2.2 (by simp [hcb]) sf.orig hfMem o ho)
        have hProd : ctx.spec.findProducer? bo.sym = some sf.orig :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, hboMem.2.symm⟩
        have hInt : IsInternalBuf ctx.spec bo := ⟨hboMem.1, hni, hboMem.2 ▸ hOut, hnc, by rw [hProd]; rfl⟩
        have hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bo.sym) r := by
          have hStV := hv.storeAt_internal_valid bo hboMem.1 hni (hboMem.2 ▸ hOut) hnc sf.orig hProd
          have hDC := (hv.func_scopes_valid sf.orig hfMem).2.2; rw [hComp] at hDC
          exact LoopNest.Ancestor.trans hStV.2.1 hDC
        have hSome := hLiveComp bo hInt hStAnc
        cases hLv : live bo.sym with
        | none => simp [hLv] at hSome
        | some info =>
          have hLP := hInv.hLiveProps bo info (hboMem.2 ▸ hfbo) hLv
          have hLkI := hboMem.2 ▸ hLP.2.2.2.2.2.2.2.2.2.2.1
          rw [hLkI, Option.some.injEq] at hLkK; subst ob
          exact Or.inr ⟨bo, info, hfbo, hInt, hLv, rfl⟩
    -- Helper: heap allocs length doesn't shrink (`h'` has `get?` for every `id < st.heap.allocs.length`).
    have hHeapLen' : st.heap.allocs.length ≤ h'.allocs.length := by
      by_cases h0 : st.heap.allocs.length = 0
      · omega
      · have hLastLt : st.heap.allocs.length - 1 < st.heap.allocs.length := by omega
        set lastId : AllocId := ⟨st.heap.allocs.length - 1⟩
        have hGetLast : st.heap.get? lastId = some st.heap.allocs[st.heap.allocs.length - 1] :=
          List.getElem?_eq_getElem hLastLt
        by_cases hInMod : lastId ∈ outBufs.filterMap BufferVal.allocId?
        · obtain ⟨ob, hob, hid⟩ := List.mem_filterMap.mp hInMod
          unfold BufferVal.allocId? BufBacking.allocId? at hid
          cases hbk : ob.backing with | none | const _ => simp [hbk] at hid | alloc id' =>
          simp only [hbk, Option.some.injEq] at hid; subst id'
          obtain ⟨a', hg', _⟩ := hCBAlloc ob lastId _ hob hbk hGetLast
          unfold Heap.get? at hg'
          have := (List.getElem?_eq_some_iff.mp hg').1; simp only [lastId] at this; omega
        · have hg' := hCBSameOut lastId _ hInMod hGetLast
          unfold Heap.get? at hg'
          have := (List.getElem?_eq_some_iff.mp hg').1; simp only [lastId] at this; omega
    -- Helper: `h'` preserves `HeapFrame ctx.outBufs ctx.st₀.heap h'`!
    have hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap h' := by
      constructor
      · intro id a hNotOut hg0
        have hgSt := hInv.hFrame.1 id a hNotOut hg0
        have hNotCB : id ∉ outBufs.filterMap BufferVal.allocId? := by
          intro hm
          obtain ⟨ob, hob, hid⟩ := List.mem_filterMap.mp hm
          obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob
          unfold BufferVal.allocId? BufBacking.allocId? at hid
          cases hbk : ob.backing with | none | const _ => simp [hbk] at hid | alloc id' =>
          simp only [hbk, Option.some.injEq] at hid; subst id'
          obtain ⟨o, _, hCls⟩ := hOutClassify k ob (by rw [List.getElem?_eq_getElem hkB, hgkB])
          rcases hCls with ⟨j, ob0, _, hob0, hBkC, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
          · rcases hBkC with hEqBk | hNone
            · exact hNotOut (List.mem_filterMap.mpr ⟨ob0, List.mem_of_getElem? hob0, by simp [BufferVal.allocId?, BufBacking.allocId?, ← hEqBk, hbk]⟩)
            · rw [hNone] at hbk; simp at hbk
          · have hBkI := (hInv.hLiveProps b info (by rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2]; exact hfb) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
            rcases hBkI with hEq | hNone
            · rw [hEq, BufBacking.alloc.injEq] at hbk; subst id
              have hGe := (hInv.hLiveProps b info (by rw [((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2]; exact hfb) hLv).1
              have hLt0 : info.allocId.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
              omega
            · rw [hNone] at hbk; simp at hbk
        exact hCBSameOut id a hNotCB hgSt
      · intro ob0 id a0 hob0 hbk0 hg0
        obtain ⟨aSt, hgSt, hD1, hE1, hS1, hA1, hC1⟩ := hInv.hFrame.2 ob0 id a0 hob0 hbk0 hg0
        by_cases hInMod : id ∈ outBufs.filterMap BufferVal.allocId?
        · obtain ⟨ob, hob, hid⟩ := List.mem_filterMap.mp hInMod
          unfold BufferVal.allocId? BufBacking.allocId? at hid
          cases hbk : ob.backing with | none | const _ => simp [hbk] at hid | alloc id' =>
          simp only [hbk, Option.some.injEq] at hid; subst id'
          obtain ⟨a', hg', hD2, hE2, hS2, hA2, hC2⟩ := hCBAlloc ob id aSt hob hbk hgSt
          refine ⟨a', hg', hD2.trans hD1, hE2.trans hE1, hS2.trans hS1, hA2.trans hA1, fun key hNotW => ?_⟩
          have hNotWCB : ¬ CellInWrittenRegion outBufs id aSt.dims key := by
            rintro ⟨ob', hob', hbk', hNE', c', hc', hKey⟩
            obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob'
            obtain ⟨o', _, hCls⟩ := hOutClassify k ob' (by rw [List.getElem?_eq_getElem hkB, hgkB])
            rcases hCls with ⟨j', ob0', _, hob0', _, hContP⟩ | ⟨b', info', hfb', _, hLv', rfl⟩
            · obtain ⟨hBkEq, hc0', hMapEq⟩ := hContP c' hc'
              have hNE0' : ob0'.isEmpty = false := by
                have hNb0' : NonBroadcast ob0' := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0' (List.mem_of_getElem? hob0') d hd
                cases hE : ob0'.isEmpty with | false => rfl | true =>
                exact False.elim ((isEmpty_iff_no_coord hNb0').mp hE c' hc0')
              exact hNotW ⟨ob0', List.mem_of_getElem? hob0', hBkEq.symm.trans hbk', hNE0', c', hc0',
                by rw [← hMapEq, ← hD1]; exact hKey⟩
            · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
              have hLP := hInv.hLiveProps b' info' (hbM.2 ▸ hfb') hLv'
              have hBkEq := (hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 c' hc').1
              rw [hBkEq, BufBacking.alloc.injEq] at hbk'; subst id
              have hLt0 : info'.allocId.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
              omega
          rw [hC2 key hNotWCB, hC1 key hNotW]
        · have hg' := hCBSameOut id aSt hInMod hgSt
          exact ⟨aSt, hg', hD1, hE1, hS1, hA1, hC1⟩
    -- Helper: `opSpec` agreement on any output `k` and coordinate `c` in `curB`!
    have hOpEq : ∀ (k : Nat) (o : FuncOutput) (curB : BufferVal) (eobR : List (Option Int × Option Int)),
        sf.orig.outputs[k]? = some o → outBufs[k]? = some curB → eOutBoxesR[k]? = some eobR →
        ∀ c : Coord, curB.ContainsCoord c →
          opSpec scalars' (inBufs.map (readMathBuf st.heap)) k c = opSpec scalars' inMBs k c := by
      intro k o curB eobR ho hcur heobR c hc
      have hcE : MathBuf.CoordInOptBox eobR c := (hOutDom k o curB eobR ho hcur heobR c).mp hc
      exact hResp ctx.rootEnv scalars' hOrigSc (inBufs.map (readMathBuf st.heap)) inMBs k o c ho
        (by simp [hLenInC]) hInMBLen
        (hInAgree hOBR hLenER hEvR inMBs hInMBLen hInMBs k o eobR ho heobR c hcE)
    -- Define `done'` extending `done` on all coordinates of `curB` for every `o ∈ sf.orig.outputs`!
    let done' : DonePred := fun v c =>
      done v c ∨ ∃ (k : Nat) (o : FuncOutput) (eobR : List (Option Int × Option Int)),
        sf.orig.outputs[k]? = some o ∧ eOutBoxesR[k]? = some eobR ∧
        o.buffer = v ∧ MathBuf.CoordInOptBox eobR c
    refine ⟨done', ?_, ?_, hHeapLen'⟩
    · -- Prove `SimInv ctx r env live done' { st with heap := h' }`!
      refine
        { hr := hInv.hr
          hHeapLen := Nat.le_trans hInv.hHeapLen hHeapLen'
          hFrame := hFrame'
          hAg0 := hInv.hAg0
          hAncLV := hInv.hAncLV
          hHoist := hInv.hHoist
          hExtIn := hInv.hExtIn
          hConst := hInv.hConst
          hExtOut := ?_
          hLiveSound := hInv.hLiveSound
          hLiveProps := ?_
          hLiveDisj := hInv.hLiveDisj }
      · -- `hExtOut`
        intro j v ob0 hj hob0
        obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, hDoneOld⟩ :=
          hInv.hExtOut j v ob0 hj hob0
        refine ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, ?_⟩
        intro mb hmb c hcOb0 hDone'
        rcases hDone' with hOld | ⟨k, o, eobR, ho, heobR, hoV, hcE⟩
        · -- Either `curOb` was written by `sf` at `c`, OR `c`'s cell was untouched!
          by_cases hIsOut : ∃ (k' : Nat) (o' : FuncOutput), sf.orig.outputs[k']? = some o' ∧ o'.buffer = v
          · obtain ⟨k', o', ho', hoV'⟩ := hIsOut
            have hk'B : k' < outBufs.length := by have := (List.getElem?_eq_some_iff.mp ho').1; omega
            have hLkK' := (lookupBuffers_ok_iff.mp hLkOut').2 k' o'.buffer outBufs[k']
              (by rw [List.getElem?_map, ho']; rfl) (List.getElem?_eq_getElem hk'B)
            rw [hoV', hLk, Option.some.injEq] at hLkK'
            by_cases hcCur : curOb.ContainsCoord c
            · -- `sf` overwrote `c` with `mb.data c`!
              have hNE : curOb.isEmpty = false := by
                cases hE : curOb.isEmpty with | false => rfl | true =>
                exact False.elim ((isEmpty_iff_no_coord hNb).mp hE c hcCur)
              obtain ⟨hBkEq, _, hMapEq⟩ := hContP c hcCur
              have hOb0NE : ob0.isEmpty = false := by
                have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
                cases hE : ob0.isEmpty with | false => rfl | true =>
                exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE c hcOb0)
              obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hOb0NE
              have hNN : curOb.isNull = false := by simp [BufferVal.isNull, hBkEq, hId0, BufBacking.isNone]
              have hR := hCBPost k' curOb (by rw [List.getElem?_eq_getElem hk'B, ← hLkK']) hNN hNE c hcCur
              rw [← readBuf_view_eq h' hcCur hBkEq hcOb0 hMapEq, hR]
              have heobK' : k' < eOutBoxesR.length := by omega
              rw [hOpEq k' o' curOb eOutBoxesR[k'] ho' (by rw [List.getElem?_eq_getElem hk'B, ← hLkK']) (List.getElem?_eq_getElem heobK') c hcCur]
              obtain ⟨outMB, hOutMB, hDataK'⟩ := hOutData k' o' ho'
              rw [hoV', hmb, Option.some.injEq] at hOutMB; subst outMB
              exact (hDataK' c).symm
            · -- `c ∉ curOb`, so `c`'s cell in `ob0` is outside `CellInWrittenRegion outBufs`!
              have hOb0NE : ob0.isEmpty = false := by
                have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
                cases hE : ob0.isEmpty with | false => rfl | true =>
                exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE c hcOb0)
              obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hOb0NE
              have hL0 := ctx.hExt.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id0 hId0
              cases hg0 : ctx.st₀.heap.get? id0 with
              | none => simp [Heap.isLive, hg0] at hL0
              | some a0 =>
                obtain ⟨aSt, hgSt, hD1, _, _, hAl1, _⟩ := hInv.hFrame.2 ob0 id0 a0 (List.mem_of_getElem? hob0) hId0 hg0
                have hReadEq : h'.readBuf ob0 c = st.heap.readBuf ob0 c := by
                  by_cases hInM : id0 ∈ outBufs.filterMap BufferVal.allocId?
                  · obtain ⟨obM, hobM, hidM⟩ := List.mem_filterMap.mp hInM
                    unfold BufferVal.allocId? BufBacking.allocId? at hidM
                    cases hbkM : obM.backing with | none | const _ => simp [hbkM] at hidM | alloc id' =>
                    simp only [hbkM, Option.some.injEq] at hidM; subst id'
                    obtain ⟨a', hg', hD2, _, _, hAl2, hC2⟩ := hCBAlloc obM id0 aSt hobM hbkM hgSt
                    have hNotW : ¬ CellInWrittenRegion outBufs id0 aSt.dims (foldCoord aSt.dims (ob0.toAllocCoord c)) := by
                      rintro ⟨obW, hobW, hbkW, _, cW, hcW, hFoldEq⟩
                      obtain ⟨kW, hkW, hgkW⟩ := List.getElem_of_mem hobW
                      obtain ⟨oW, hoW, hClsW⟩ := hOutClassify kW obW (by rw [List.getElem?_eq_getElem hkW, hgkW])
                      rcases hClsW with ⟨jW, ob0W, hjW, hob0W, _, hContPW⟩ | ⟨bW, infoW, hfbW, _, hLvW, rfl⟩
                      · obtain ⟨hBkEqW, hc0W, hMapEqW⟩ := hContPW cW hcW
                        have hjEq : jW = j := by
                          by_contra hne
                          exact ctx.hExt.2.2.2.2.2.2.2.2.2.2.1 jW j ob0W ob0 id0 hne hob0W hob0 (hBkEqW.symm.trans hbkW) hId0
                        subst jW
                        rw [hob0, Option.some.injEq] at hob0W; subst ob0W
                        rw [hj, Option.some.injEq] at hjW
                        have hLkW := (lookupBuffers_ok_iff.mp hLkOut').2 kW oW.buffer obW
                          (by rw [List.getElem?_map, hoW]; rfl) (by rw [List.getElem?_eq_getElem hkW, hgkW])
                        rw [hjW.symm, hLk, Option.some.injEq] at hLkW; rw [← hLkW] at hcW
                        rw [hMapEqW, hD1] at hFoldEq
                        have hEqCoords := ctx.hExt.2.2.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id0 a0 hId0 hg0 cW c hc0W hcOb0 hFoldEq
                        have hcW' : curOb.ContainsCoord c := (ContainsCoord_congr curOb (fun d hd => hEqCoords d (hRk ▸ hd))).mp hcW
                        exact hcCur hcW'
                      · have hbMW := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbW
                        have hLPW := hInv.hLiveProps bW infoW (hbMW.2 ▸ hfbW) hLvW
                        have hBkEqW := (hLPW.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW).1
                        rw [hBkEqW, BufBacking.alloc.injEq] at hbkW; subst id0
                        have hLt0 : infoW.allocId.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
                        omega
                    unfold Heap.readBuf
                    rw [(containsCoord_iff ob0 c).mpr hcOb0, hId0]
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg', hgSt, hAl2]
                    cases aSt.alive with
                    | false => rfl
                    | true =>
                      simp only [Alloc.read, hD2]
                      exact hC2 (foldCoord aSt.dims (ob0.toAllocCoord c)) hNotW
                  · have hg' := hCBSameOut id0 aSt hInM hgSt
                    unfold Heap.readBuf
                    rw [(containsCoord_iff ob0 c).mpr hcOb0, hId0]
                    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg', hgSt]
                rw [hReadEq]
                exact hDoneOld mb hmb c hcOb0 hOld
          · -- `v` is NOT an output of `sf`, so `ob0`'s allocation is completely untouched!
            have hOb0NE : ob0.isEmpty = false := by
              have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
              cases hE : ob0.isEmpty with | false => rfl | true =>
              exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE c hcOb0)
            obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hOb0NE
            have hL0 := ctx.hExt.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id0 hId0
            cases hg0 : ctx.st₀.heap.get? id0 with
            | none => simp [Heap.isLive, hg0] at hL0
            | some a0 =>
              obtain ⟨aSt, hgSt, _⟩ := hInv.hFrame.2 ob0 id0 a0 (List.mem_of_getElem? hob0) hId0 hg0
              have hNotMod : id0 ∉ outBufs.filterMap BufferVal.allocId? := by
                intro hm
                obtain ⟨obM, hobM, hidM⟩ := List.mem_filterMap.mp hm
                unfold BufferVal.allocId? BufBacking.allocId? at hidM
                cases hbkM : obM.backing with | none | const _ => simp [hbkM] at hidM | alloc id' =>
                simp only [hbkM, Option.some.injEq] at hidM; subst id'
                obtain ⟨kM, hkM, hgkM⟩ := List.getElem_of_mem hobM
                obtain ⟨oM, hoM, hClsM⟩ := hOutClassify kM obM (by rw [List.getElem?_eq_getElem hkM, hgkM])
                rcases hClsM with ⟨jM, ob0M, hjM, hob0M, hBkCM, _⟩ | ⟨bM, infoM, hfbM, _, hLvM, rfl⟩
                · rcases hBkCM with hEqBk | hNone
                  · have hjEq : jM = j := by
                      by_contra hne
                      exact ctx.hExt.2.2.2.2.2.2.2.2.2.2.1 jM j ob0M ob0 id0 hne hob0M hob0 (hEqBk.symm.trans hbkM) hId0
                    subst jM; rw [hj, Option.some.injEq] at hjM
                    exact hIsOut ⟨kM, oM, hoM, hjM.symm⟩
                  · rw [hNone] at hbkM; simp at hbkM
                · have hbMM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbM
                  have hLPM := hInv.hLiveProps bM infoM (hbMM.2 ▸ hfbM) hLvM
                  rcases hLPM.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 with hEq | hNone
                  · rw [hEq, BufBacking.alloc.injEq] at hbkM; subst id0
                    have hLt0 : infoM.allocId.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
                    omega
                  · rw [hNone] at hbkM; simp at hbkM
              have hg' := hCBSameOut id0 aSt hNotMod hgSt
              have hReadEq : h'.readBuf ob0 c = st.heap.readBuf ob0 c := by
                unfold Heap.readBuf; rw [(containsCoord_iff ob0 c).mpr hcOb0, hId0]
                simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg', hgSt]
              rw [hReadEq]; exact hDoneOld mb hmb c hcOb0 hOld
        · -- Newly written by `sf` at `k`: `c ∈ eobR ↔ curOb.ContainsCoord c`!
          have hkB : k < outBufs.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
          have hLkK := (lookupBuffers_ok_iff.mp hLkOut').2 k o.buffer outBufs[k]
            (by rw [List.getElem?_map, ho]; rfl) (List.getElem?_eq_getElem hkB)
          rw [hoV, hLk, Option.some.injEq] at hLkK
          have hcCur : curOb.ContainsCoord c :=
            (hOutDom k o curOb eobR ho (by rw [List.getElem?_eq_getElem hkB, ← hLkK]) heobR c).mpr hcE
          have hNE : curOb.isEmpty = false := by
            cases hE : curOb.isEmpty with | false => rfl | true =>
            exact False.elim ((isEmpty_iff_no_coord hNb).mp hE c hcCur)
          obtain ⟨hBkEq, _, hMapEq⟩ := hContP c hcCur
          have hOb0NE : ob0.isEmpty = false := by
            have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
            cases hE : ob0.isEmpty with | false => rfl | true =>
            exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE c hcOb0)
          obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hOb0NE
          have hNN : curOb.isNull = false := by simp [BufferVal.isNull, hBkEq, hId0, BufBacking.isNone]
          have hR := hCBPost k curOb (by rw [List.getElem?_eq_getElem hkB, ← hLkK]) hNN hNE c hcCur
          rw [← readBuf_view_eq h' hcCur hBkEq hcOb0 hMapEq, hR]
          rw [hOpEq k o curOb eobR ho (by rw [List.getElem?_eq_getElem hkB, ← hLkK]) heobR c hcCur]
          obtain ⟨outMB, hOutMB, hDataK⟩ := hOutData k o ho
          rw [hoV, hmb, Option.some.injEq] at hOutMB; subst outMB
          exact (hDataK c).symm
      · -- `hLiveProps`
        intro b info hfb hLv
        have hLP := hInv.hLiveProps b info hfb hLv
        obtain ⟨aSt, hgSt, hAlSt, hDSt, hESt, hSSt⟩ := hLP.2.2.1
        have hAlloc' : ∃ a', h'.get? info.allocId = some a' ∧ a'.alive = true ∧
            a'.dims = info.allocDims ∧ a'.elemSize = info.elemSize ∧ a'.storage = info.storage := by
          by_cases hInM : info.allocId ∈ outBufs.filterMap BufferVal.allocId?
          · obtain ⟨obM, hobM, hidM⟩ := List.mem_filterMap.mp hInM
            unfold BufferVal.allocId? BufBacking.allocId? at hidM
            cases hbkM : obM.backing with | none | const _ => simp [hbkM] at hidM | alloc id' =>
            simp only [hbkM, Option.some.injEq] at hidM; subst id'
            obtain ⟨a', hg', hD', hE', hS', hAl', _⟩ := hCBAlloc obM info.allocId aSt hobM hbkM hgSt
            exact ⟨a', hg', hAl'.trans hAlSt, hD'.trans hDSt, hE'.trans hESt, hS'.trans hSSt⟩
          · exact ⟨aSt, hCBSameOut info.allocId aSt hInM hgSt, hAlSt, hDSt, hESt, hSSt⟩
        refine ⟨hLP.1, Nat.lt_of_lt_of_le hLP.2.1 hHeapLen', hAlloc', hLP.2.2.2.1, hLP.2.2.2.2.1,
          hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.1,
          hLP.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.1,
          hLP.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ?_⟩
        intro mb hmb
        obtain ⟨hValOld, hDoneOld⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 mb hmb
        -- Helper: for any `c` in `info.fullBuf`:
        -- - If `b.sym` is an output `k` of `sf` AND `info.curBuf.ContainsCoord c`, then `h'.readBuf info.fullBuf c = mb.data c`!
        -- - Otherwise, `h'.readBuf info.fullBuf c = st.heap.readBuf info.fullBuf c`!
        have hCellCases : ∀ c : Coord, info.fullBuf.ContainsCoord c →
            ((∃ (k : Nat) (o : FuncOutput), sf.orig.outputs[k]? = some o ∧ o.buffer = b.sym) ∧ info.curBuf.ContainsCoord c →
              h'.readBuf info.fullBuf c = mb.data c) ∧
            (¬ ((∃ (k : Nat) (o : FuncOutput), sf.orig.outputs[k]? = some o ∧ o.buffer = b.sym) ∧ info.curBuf.ContainsCoord c) →
              h'.readBuf info.fullBuf c = st.heap.readBuf info.fullBuf c) := by
          intro c hcFull
          constructor
          · rintro ⟨⟨k, o, ho, hoB⟩, hcCur⟩
            have hkB : k < outBufs.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
            have hLkK := (lookupBuffers_ok_iff.mp hLkOut').2 k o.buffer outBufs[k]
              (by rw [List.getElem?_map, ho]; rfl) (List.getElem?_eq_getElem hkB)
            rw [hoB, hLP.2.2.2.2.2.2.2.2.2.2.1, Option.some.injEq] at hLkK
            have hNE : info.curBuf.isEmpty = false := by
              cases hE : info.curBuf.isEmpty with | false => rfl | true =>
              exact False.elim ((isEmpty_iff_no_coord hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1).mp hE c hcCur)
            obtain ⟨hBkEq, _, hMapEq⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 c hcCur
            have hNN : info.curBuf.isNull = false := by simp [BufferVal.isNull, hBkEq, BufBacking.isNone]
            have hR := hCBPost k info.curBuf (by rw [List.getElem?_eq_getElem hkB, ← hLkK]) hNN hNE c hcCur
            rw [← readBuf_view_eq h' hcCur (hBkEq.trans hLP.2.2.2.2.1.symm) hcFull hMapEq, hR]
            have heobK : k < eOutBoxesR.length := by omega
            rw [hOpEq k o info.curBuf eOutBoxesR[k] ho (by rw [List.getElem?_eq_getElem hkB, ← hLkK]) (List.getElem?_eq_getElem heobK) c hcCur]
            obtain ⟨outMB, hOutMB, hDataK⟩ := hOutData k o ho
            rw [hoB, hmb, Option.some.injEq] at hOutMB; subst outMB
            exact (hDataK c).symm
          · intro hNotCur
            by_cases hInM : info.allocId ∈ outBufs.filterMap BufferVal.allocId?
            · obtain ⟨obM, hobM, hidM⟩ := List.mem_filterMap.mp hInM
              unfold BufferVal.allocId? BufBacking.allocId? at hidM
              cases hbkM : obM.backing with | none | const _ => simp [hbkM] at hidM | alloc id' =>
              simp only [hbkM, Option.some.injEq] at hidM; subst id'
              obtain ⟨a', hg', hD', _, _, hAl', hC'⟩ := hCBAlloc obM info.allocId aSt hobM hbkM hgSt
              have hNotW : ¬ CellInWrittenRegion outBufs info.allocId aSt.dims (foldCoord aSt.dims (info.fullBuf.toAllocCoord c)) := by
                rintro ⟨obW, hobW, hbkW, _, cW, hcW, hFoldEq⟩
                obtain ⟨kW, hkW, hgkW⟩ := List.getElem_of_mem hobW
                obtain ⟨oW, hoW, hClsW⟩ := hOutClassify kW obW (by rw [List.getElem?_eq_getElem hkW, hgkW])
                rcases hClsW with ⟨jW, ob0W, _, hob0W, _, hContPW⟩ | ⟨bW, infoW, hfbW, _, hLvW, rfl⟩
                · obtain ⟨hBkEqW, _, _⟩ := hContPW cW hcW
                  exact (hInv.live_alloc_disj_ext hfb hLv).2 ob0W (List.mem_of_getElem? hob0W) (hBkEqW.symm.trans hbkW)
                · have hbMW := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbW
                  have hLPW := hInv.hLiveProps bW infoW (hbMW.2 ▸ hfbW) hLvW
                  have hBkEqW := (hLPW.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW).1
                  rw [hBkEqW, BufBacking.alloc.injEq] at hbkW
                  have hSymEq : bW.sym = b.sym := by
                    by_contra hne
                    exact hInv.hLiveDisj bW.sym b.sym infoW info hne hLvW hLv hbkW
                  rw [hSymEq, hLv, Option.some.injEq] at hLvW; subst infoW
                  obtain ⟨_, hcFullW, hMapEqW⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW
                  rw [hMapEqW, hDSt] at hFoldEq
                  have hEqC := hLP.2.2.2.2.2.2.2.2.1 cW c hcFullW hcFull hFoldEq
                  have hcCur' : info.curBuf.ContainsCoord c :=
                    (ContainsCoord_congr info.curBuf (fun d hd => hEqC d (by rw [hLP.2.2.2.1, ← hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hd))).mp hcW
                  exact hNotCur ⟨⟨kW, oW, hoW, hbMW.2.symm.trans hSymEq⟩, hcCur'⟩
              unfold Heap.readBuf
              rw [(containsCoord_iff info.fullBuf c).mpr hcFull, hLP.2.2.2.2.1]
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg', hgSt, hAl', hAlSt, Alloc.read, hD']
              exact hC' (foldCoord aSt.dims (info.fullBuf.toAllocCoord c)) hNotW
            · have hg' := hCBSameOut info.allocId aSt hInM hgSt
              unfold Heap.readBuf
              rw [(containsCoord_iff info.fullBuf c).mpr hcFull, hLP.2.2.2.2.1]
              simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg', hgSt]
        constructor
        · intro c hcFull
          by_cases hW : (∃ (k : Nat) (o : FuncOutput), sf.orig.outputs[k]? = some o ∧ o.buffer = b.sym) ∧ info.curBuf.ContainsCoord c
          · exact Or.inr ((hCellCases c hcFull).1 hW)
          · rw [(hCellCases c hcFull).2 hW]; exact hValOld c hcFull
        · intro c hcFull hDone'
          rcases hDone' with hOld | ⟨k, o, eobR, ho, heobR, hoB, hcE⟩
          · by_cases hW : (∃ (k : Nat) (o : FuncOutput), sf.orig.outputs[k]? = some o ∧ o.buffer = b.sym) ∧ info.curBuf.ContainsCoord c
            · exact (hCellCases c hcFull).1 hW
            · rw [(hCellCases c hcFull).2 hW]; exact hDoneOld c hcFull hOld
          · have hkB : k < outBufs.length := by have := (List.getElem?_eq_some_iff.mp ho).1; omega
            have hLkK := (lookupBuffers_ok_iff.mp hLkOut').2 k o.buffer outBufs[k]
              (by rw [List.getElem?_map, ho]; rfl) (List.getElem?_eq_getElem hkB)
            rw [hoB, hLP.2.2.2.2.2.2.2.2.2.2.1, Option.some.injEq] at hLkK
            have hcCur : info.curBuf.ContainsCoord c :=
              (hOutDom k o info.curBuf eobR ho (by rw [List.getElem?_eq_getElem hkB, ← hLkK]) heobR c).mpr hcE
            exact (hCellCases c hcFull).1 ⟨⟨k, o, ho, hoB⟩, hcCur⟩
    · -- `FuncPostDone`
      refine ⟨fun _ _ h => Or.inl h, fun o ho => ?_⟩
      obtain ⟨k, hkO, hgkO⟩ := List.getElem_of_mem ho
      have hkOB : k < outBoxesR.length := by omega
      have hkER : k < eOutBoxesR.length := by omega
      have hMapGet : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
          xs.mapM g = some ys → ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
        intro α β g xs; induction xs with
        | nil => intro ys _ _ _ _ h; simp at h
        | cons x xr ih =>
          intro ys h idx a b' ha' hb'
          simp only [List.mapM_cons, bind, Option.bind, pure] at h
          cases hx : g x with | none => simp [hx] at h | some y =>
          simp only [hx] at h
          cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
          simp only [hxr, Option.some.injEq] at h; subst h
          cases idx with
          | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
          | succ idx' => exact ih hxr idx' a b' (by simpa using ha') (by simpa using hb')
      exact ⟨outBoxesR[k], eOutBoxesR[k],
        hMapGet hOBR k o outBoxesR[k] (by rw [List.getElem?_eq_getElem hkO, hgkO]) (List.getElem?_eq_getElem hkOB),
        hEvR k outBoxesR[k] eOutBoxesR[k] (List.getElem?_eq_getElem hkOB) (List.getElem?_eq_getElem hkER),
        fun c hc => Or.inr ⟨k, o, eOutBoxesR[k], by rw [List.getElem?_eq_getElem hkO, hgkO], List.getElem?_eq_getElem hkER, rfl, hc⟩⟩

/-- **Completeness / Progress of `emitFunc` for `.call`**. -/
theorem emitCall_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {opId : OpId} {origScalars : List Expr} {attrs : CallAttrs}
    (hk : sf.orig.kind = .call opId origScalars attrs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ st' : RuntimeState, EvalStmt ctx.rtEnv env st (emitFunc ctx.ap sf) (.ok st') := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  unfold emitFunc; rw [hk]
  obtain ⟨outBoxesR, eOutBoxesR, outBufsC, hOBR, hLenOBR, hLenER, hLkOut, hLenOutC, hEvR, hOutDom⟩ :=
    hInv.evalOutBoxes_at_r hLiveComp hsf hComp
  obtain ⟨inBufsC, hLkIn, hLenInC, hInLive, hInCls, hInAgree⟩ :=
    hInv.lookupCallInputs hLiveComp hsf hk hComp hPre
  obtain ⟨scalars, hEvSc, hOrigSc⟩ := hInv.evalCallScalars hsf hk
  obtain ⟨opSpec, cb, hOpSpec, hRtOp, _, hTotal, hResp, _⟩ :=
    ctx.hRef.ops_refine sf.orig hfMem opId origScalars attrs hk
  obtain ⟨inMBs, hInMBLen, hInMBs, hKindSat⟩ := ctx.hValMap.2.2 sf.orig hfMem
  rw [hk] at hKindSat
  obtain ⟨opSpec', scalars', hOpSpec', hOrigSc', hOutData⟩ := hKindSat
  rw [hOpSpec, Option.some.injEq] at hOpSpec'; subst opSpec'
  rw [hOrigSc, Except.ok.injEq] at hOrigSc'; subst scalars'
  -- Helper: classify each output buffer in `outBufsC`.
  have hOutCls : ∀ (k : Nat) (ob : BufferVal), outBufsC[k]? = some ob →
      ∃ o : FuncOutput, sf.orig.outputs[k]? = some o ∧
        ((∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
            (ob.backing = ob0.backing ∨ ob.backing = .none) ∧ NonSelfAliased ob) ∨
         (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
            live b.sym = some info ∧ ob = info.curBuf ∧ NonSelfAliased ob)) := by
    intro k ob hob
    have hkO : k < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hob).1; omega
    set o := sf.orig.outputs[k]
    have ho : o ∈ sf.orig.outputs := List.getElem_mem hkO
    have hLkK := (lookupBuffers_ok_iff.mp hLkOut).2 k o.buffer ob (by rw [List.getElem?_map, List.getElem?_eq_getElem hkO]; rfl) hob
    refine ⟨o, List.getElem?_eq_getElem hkO, ?_⟩
    by_cases hOut : o.buffer ∈ ctx.spec.outputs
    · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
      have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
      obtain ⟨curOb, hLkO, _, hBkC, _, _, hNsa, _⟩ :=
        hInv.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
      rw [hLkO, Option.some.injEq] at hLkK; subst ob
      exact Or.inl ⟨j, ctx.outBufs[j], by rw [List.getElem?_eq_getElem hj, hgj], List.getElem?_eq_getElem hjB, hBkC, hNsa⟩
    · obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
      have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
      have hni : bo.sym ∉ ctx.spec.inputs := fun hIn =>
        let ⟨_, _, _, hNoOut⟩ := hv.inputs_valid bo.sym hIn; hNoOut sf.orig hfMem o ho hboMem.2.symm
      have hnc : bo.constant.isNone = true := by
        cases hcb : bo.constant with | none => rfl | some _ =>
        exact absurd hboMem.2.symm ((hv.buffers_disjoint_args_lets bo hboMem.1).2.2 (by simp [hcb]) sf.orig hfMem o ho)
      have hProd : ctx.spec.findProducer? bo.sym = some sf.orig :=
        (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, hboMem.2.symm⟩
      have hInt : IsInternalBuf ctx.spec bo := ⟨hboMem.1, hni, hboMem.2 ▸ hOut, hnc, by rw [hProd]; rfl⟩
      have hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bo.sym) r := by
        have hStV := hv.storeAt_internal_valid bo hboMem.1 hni (hboMem.2 ▸ hOut) hnc sf.orig hProd
        have hDC := (hv.func_scopes_valid sf.orig hfMem).2.2; rw [hComp] at hDC
        exact LoopNest.Ancestor.trans hStV.2.1 hDC
      have hSome := hLiveComp bo hInt hStAnc
      cases hLv : live bo.sym with
      | none => simp [hLv] at hSome
      | some info =>
        have hLP := hInv.hLiveProps bo info (hboMem.2 ▸ hfbo) hLv
        have hLkB : env.lookupBuf o.buffer = some info.curBuf := hboMem.2 ▸ hLP.2.2.2.2.2.2.2.2.2.2.1
        rw [hLkB, Option.some.injEq] at hLkK; subst ob
        exact Or.inr ⟨bo, info, hfbo, hInt, hLv, rfl, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1⟩
  -- Check `ValidCallArgs sf.orig attrs inBufsC outBufsC st.heap`!
  have hValid : ValidCallArgs sf.orig attrs inBufsC outBufsC st.heap := by
    refine ⟨hLenInC, hLenOutC, hInLive, ?_, ?_, ?_, ?_⟩
    · -- All output allocations live
      intro ob hob id hbk
      obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob
      obtain ⟨_, _, hCls⟩ := hOutCls k ob (by rw [List.getElem?_eq_getElem hkB, hgkB])
      rcases hCls with ⟨j, ob0, _, hob0, hBkC, _⟩ | ⟨b, info, hfb, _, hLv, rfl, _⟩
      · rcases hBkC with hEq | hNone
        · exact ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) (hEq.symm.trans hbk)
        · rw [hNone] at hbk; simp at hbk
      · have hLP := hInv.hLiveProps b info (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv
        rcases hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 with hEq | hNone
        · rw [hEq, BufBacking.alloc.injEq] at hbk; subst id
          obtain ⟨a, hga, hal, _⟩ := hLP.2.2.1; simp [Heap.isLive, hga, hal]
        · rw [hNone] at hbk; simp at hbk
    · -- NonSelfAliased on all outputs
      intro ob hob
      obtain ⟨k, hkB, hgkB⟩ := List.getElem_of_mem hob
      obtain ⟨_, _, hCls⟩ := hOutCls k ob (by rw [List.getElem?_eq_getElem hkB, hgkB])
      rcases hCls with ⟨_, _, _, _, _, hNsa⟩ | ⟨_, _, _, _, _, _, hNsa⟩ <;> exact hNsa
    · -- Distinct outputs have distinct allocations
      intro j₁ j₂ o₁ o₂ id hne ho₁ ho₂ _ _ hbk₁ hbk₂
      obtain ⟨fo₁, hfo₁, hCls₁⟩ := hOutCls j₁ o₁ ho₁
      obtain ⟨fo₂, hfo₂, hCls₂⟩ := hOutCls j₂ o₂ ho₂
      have hBufNe : fo₁.buffer ≠ fo₂.buffer := by
        have hNdF : (sf.orig.outputs.map (·.buffer)).Nodup := by
          have hAll := hv.all_out_bufs_nodup
          have hSub : ∀ fs : List Func, (fs.flatMap fun f => f.outputs.map (·.buffer)).Nodup →
              ∀ f ∈ fs, (f.outputs.map (·.buffer)).Nodup := by
            intro fs; induction fs with
            | nil => intro _ _ h; simp at h
            | cons x xr ih =>
              intro hnd f hf
              simp only [List.flatMap_cons, List.nodup_append] at hnd
              rcases List.mem_cons.mp hf with rfl | hmr
              · exact hnd.1
              · exact ih hnd.2.1 f hmr
          exact hSub ctx.spec.funcs hAll sf.orig hfMem
        have h1Lt : j₁ < (sf.orig.outputs.map (·.buffer)).length := by simp; exact (List.getElem?_eq_some_iff.mp hfo₁).1
        have h2Lt : j₂ < (sf.orig.outputs.map (·.buffer)).length := by simp; exact (List.getElem?_eq_some_iff.mp hfo₂).1
        have h1Eq : (sf.orig.outputs.map (·.buffer))[j₁] = fo₁.buffer := by
          simp only [List.getElem_map]
          have h1Lt' : j₁ < sf.orig.outputs.length := by simpa using h1Lt
          exact congrArg FuncOutput.buffer (Option.some.inj (by rw [← List.getElem?_eq_getElem h1Lt', hfo₁]))
        have h2Eq : (sf.orig.outputs.map (·.buffer))[j₂] = fo₂.buffer := by
          simp only [List.getElem_map]
          have h2Lt' : j₂ < sf.orig.outputs.length := by simpa using h2Lt
          exact congrArg FuncOutput.buffer (Option.some.inj (by rw [← List.getElem?_eq_getElem h2Lt', hfo₂]))
        have hpair := List.pairwise_iff_getElem.mp hNdF
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · rw [← h1Eq, ← h2Eq]; exact hpair j₁ j₂ h1Lt h2Lt hlt
        · rw [← h1Eq, ← h2Eq]; exact Ne.symm (hpair j₂ j₁ h2Lt h1Lt hgt)
      rcases hCls₁ with ⟨k₁, ob0₁, hk₁, hob0₁, hBk₁, _⟩ | ⟨b₁, info₁, hfb₁, _, hLv₁, rfl, _⟩
      · have hEq₁ : o₁.backing = ob0₁.backing := hBk₁.resolve_right (fun hN => by rw [hN] at hbk₁; simp at hbk₁)
        rcases hCls₂ with ⟨k₂, ob0₂, hk₂, hob0₂, hBk₂, _⟩ | ⟨b₂, info₂, hfb₂, _, hLv₂, rfl, _⟩
        · have hEq₂ : o₂.backing = ob0₂.backing := hBk₂.resolve_right (fun hN => by rw [hN] at hbk₂; simp at hbk₂)
          have hkNe : k₁ ≠ k₂ := fun h => hBufNe (by rw [h] at hk₁; rw [hk₁, Option.some.injEq] at hk₂; exact hk₂)
          exact ctx.hExt.2.2.2.2.2.2.2.2.2.2.1 k₁ k₂ ob0₁ ob0₂ id hkNe hob0₁ hob0₂ (hEq₁.symm.trans hbk₁) (hEq₂.symm.trans hbk₂)
        · have hbM₂ := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₂
          have hLP₂ := hInv.hLiveProps b₂ info₂ (hbM₂.2 ▸ hfb₂) hLv₂
          rcases hLP₂.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 with hEq₂ | hN₂
          · rw [hEq₂, BufBacking.alloc.injEq] at hbk₂; subst id
            exact (hInv.live_alloc_disj_ext (hbM₂.2 ▸ hfb₂) hLv₂).2 ob0₁ (List.mem_of_getElem? hob0₁) (hEq₁.symm.trans hbk₁)
          · rw [hN₂] at hbk₂; simp at hbk₂
      · have hbM₁ := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₁
        have hLP₁ := hInv.hLiveProps b₁ info₁ (hbM₁.2 ▸ hfb₁) hLv₁
        have hEq₁ : info₁.curBuf.backing = .alloc info₁.allocId :=
          hLP₁.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hbk₁; simp at hbk₁)
        rw [hEq₁, BufBacking.alloc.injEq] at hbk₁; subst id
        rcases hCls₂ with ⟨k₂, ob0₂, _, hob0₂, hBk₂, _⟩ | ⟨b₂, info₂, hfb₂, _, hLv₂, rfl, _⟩
        · rcases hBk₂ with hEq₂ | hN₂
          · exact (hInv.live_alloc_disj_ext (hbM₁.2 ▸ hfb₁) hLv₁).2 ob0₂ (List.mem_of_getElem? hob0₂) (hEq₂.symm.trans hbk₂)
          · rw [hN₂] at hbk₂; simp at hbk₂
        · have hbM₂ := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₂
          have hLP₂ := hInv.hLiveProps b₂ info₂ (hbM₂.2 ▸ hfb₂) hLv₂
          rcases hLP₂.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 with hEq₂ | hN₂
          · rw [hEq₂, BufBacking.alloc.injEq] at hbk₂
            exact hInv.hLiveDisj b₁.sym b₂.sym info₁ info₂ (by rw [hbM₁.2, hbM₂.2]; exact hBufNe) hLv₁ hLv₂ hbk₂.symm
          · rw [hN₂] at hbk₂; simp at hbk₂
    · -- No input-output aliasing (impossible by DAG acyclicity + distinct allocations)!
      intro i j ib ob id hib hob _ _ hbkI hbkO
      exfalso
      have hiS : i < sf.inputs.length := by have := (List.getElem?_eq_some_iff.mp hib).1; have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
      obtain ⟨fo, hfo, hClsO⟩ := hOutCls j ob hob
      rcases hInCls i ib sf.inputs[i] hib (List.getElem?_eq_getElem hiS) with
        ⟨kI, _, hkB⟩ | ⟨_, cb, _, _, rfl⟩ | ⟨bI, infoI, hfbI, _, hLvI, rfl⟩
      · -- External input vs output
        rcases hClsO with ⟨_, ob0, _, hob0, hBkO, _⟩ | ⟨bO, infoO, hfbO, _, hLvO, rfl, _⟩
        · rcases hBkO with hEqO | hNO
          · exact ctx.hExt.2.2.2.2.2.2.2.2.2.1 ib (List.mem_of_getElem? hkB) ob0 (List.mem_of_getElem? hob0) id hbkI (hEqO.symm.trans hbkO)
          · rw [hNO] at hbkO; simp at hbkO
        · have hbMO := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
          have hLPO := hInv.hLiveProps bO infoO (hbMO.2 ▸ hfbO) hLvO
          rcases hLPO.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 with hEqO | hNO
          · rw [hEqO, BufBacking.alloc.injEq] at hbkO; subst id
            exact (hInv.live_alloc_disj_ext (hbMO.2 ▸ hfbO) hLvO).1 ib (List.mem_of_getElem? hkB) hbkI
          · rw [hNO] at hbkO; simp at hbkO
      · simp [BufferVal.ofConst] at hbkI
      · -- Internal input vs output
        have hbMI := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbI
        have hLPI := hInv.hLiveProps bI infoI (hbMI.2 ▸ hfbI) hLvI
        rw [hLPI.2.2.2.2.1, BufBacking.alloc.injEq] at hbkI; subst id
        rcases hClsO with ⟨_, ob0, _, hob0, hBkO, _⟩ | ⟨bO, infoO, hfbO, _, hLvO, rfl, _⟩
        · rcases hBkO with hEqO | hNO
          · exact (hInv.live_alloc_disj_ext (hbMI.2 ▸ hfbI) hLvI).2 ob0 (List.mem_of_getElem? hob0) (hEqO.symm.trans hbkO)
          · rw [hNO] at hbkO; simp at hbkO
        · have hbMO := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
          have hLPO := hInv.hLiveProps bO infoO (hbMO.2 ▸ hfbO) hLvO
          rcases hLPO.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 with hEqO | hNO
          · rw [hEqO, BufBacking.alloc.injEq] at hbkO
            have hSymEq : bI.sym = bO.sym := by
              by_contra hne
              exact hInv.hLiveDisj bI.sym bO.sym infoI infoO hne hLvI hLvO hbkO.symm
            -- Self-loop in DAG contradicts `hv.order_dep`!
            have hiO : i < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
            have hOrigI : sf.inputs[i].orig = sf.orig.inputs[i] :=
              ((ctx.ha.sanFuncs_props sf hsf).2.2.1 i sf.inputs[i] sf.orig.inputs[i]
                (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiO)).1
            have hProd : ctx.spec.findProducer? sf.orig.inputs[i].buffer = some sf.orig :=
              (findProducer?_some_iff hv.all_out_bufs_nodup).mpr
                ⟨hfMem, fo, List.mem_of_getElem? hfo, by rw [← hbMO.2, ← hSymEq, hbMI.2, hOrigI]⟩
            obtain ⟨i₁, i₂, hi₁, hi₂, hlt⟩ := hv.order_dep sf.orig hfMem sf.orig hfMem ⟨sf.orig.inputs[i], List.getElem_mem hiO, hProd⟩
            rw [hi₁, Option.some.injEq] at hi₂; omega
          · rw [hNO] at hbkO; simp at hbkO
  -- Check totality (`(opSpec ...).isSome = true` on every `c` in `outBufsC[j]`) using `analyze_mono_reqBox`!
  have hExtOutBufs : ∀ v ∈ ctx.spec.outputs, ∃ ob, ctx.rootEnv.lookupBuf v = some ob := by
    intro v hvOut
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
    have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
    exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.hExt.2.2.1 ctx.hRootEnv j v ctx.outBufs[j]
      (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
  have hLoopSteps : ∀ s, 1 ≤ s → s < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? s = some node →
      ∃ stp : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok stp := by
    intro s hs1 hsLt node hnd
    rw [loopNest_get?_eq hs1] at hnd
    obtain ⟨⟨stp, hStp, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hnd)
    exact ⟨stp, hStp⟩
  have hMonoR := (analyze_mono_reqBox hv cctx.hRun ctx.hSan hExtOutBufs cctx.hReq).2.2.2 hLoopSteps |>.1
    r hInv.hr env hInv.hAg0 (fun a ha1 hAnc => (hInv.hAncLV a ha1 hAnc).1)
  have hTotPre : ∀ (j : Nat) (ob : BufferVal),
      outBufsC[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c →
        (opSpec scalars (inBufsC.map (readMathBuf st.heap)) j c).isSome = true := by
    intro j ob hob _ _ c hc
    have hjO : j < sf.orig.outputs.length := by have := (List.getElem?_eq_some_iff.mp hob).1; omega
    set o := sf.orig.outputs[j]
    have ho : sf.orig.outputs[j]? = some o := List.getElem?_eq_getElem hjO
    have hjER : j < eOutBoxesR.length := by omega
    have hcE : MathBuf.CoordInOptBox eOutBoxesR[j] c :=
      (hOutDom j o ob eOutBoxesR[j] ho hob (List.getElem?_eq_getElem hjER) c).mp hc
    rw [hResp ctx.rootEnv scalars hOrigSc (inBufsC.map (readMathBuf st.heap)) inMBs j o c ho
      (by simp [hLenInC]) hInMBLen
      (hInAgree hOBR hLenER hEvR inMBs hInMBLen hInMBs j o eOutBoxesR[j] ho (List.getElem?_eq_getElem hjER) c hcE)]
    obtain ⟨outMB, hOutMB, hDataJ⟩ := hOutData j o ho
    rw [← hDataJ c]
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (List.getElem_mem hjO)
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    have hnc : bo.constant.isNone = true := by
      cases hcb : bo.constant with | none => rfl | some _ =>
      exact absurd hboMem.2.symm ((hv.buffers_disjoint_args_lets bo hboMem.1).2.2 (by simp [hcb]) sf.orig hfMem o (List.getElem_mem hjO))
    obtain ⟨mb', hmb', hDefB⟩ := cctx.hDef bo hboMem.1
    rw [hboMem.2, hOutMB, Option.some.injEq] at hmb'; subst mb'
    -- `c ∈ eOutBoxesR[j] ⊆ reqBox bo.sym` via `hMonoR`!
    have hjOB : j < outBoxesR.length := by omega
    have hAuxM : ∀ {α β : Type} {g : α → Option β} {xs : List α} {ys : List β},
        xs.mapM g = some ys → ∀ (idx : Nat) (x : α) (y : β), xs[idx]? = some x → ys[idx]? = some y → g x = some y := by
      intro α β g xs; induction xs with
      | nil => intro ys _ _ _ _ h; simp at h
      | cons x xr ih =>
        intro ys h idx a b' ha' hb'
        simp only [List.mapM_cons, bind, Option.bind, pure] at h
        cases hx : g x with | none => simp [hx] at h | some y =>
        simp only [hx] at h
        cases hxr : xr.mapM g with | none => simp [hxr] at h | some yr =>
        simp only [hxr, Option.some.injEq] at h; subst h
        cases idx with
        | zero => simp at ha' hb'; subst ha'; subst hb'; exact hx
        | succ idx' => exact ih hxr idx' a b' (by simpa using ha') (by simpa using hb')
    have hScopeO := hAuxM hOBR j o outBoxesR[j] ho (List.getElem?_eq_getElem hjOB)
    have hDimSub := hMonoR bo hboMem.1 hnc outBoxesR[j] (hboMem.2 ▸ hScopeO)
    have hEvJ := hEvR j outBoxesR[j] eOutBoxesR[j] (List.getElem?_eq_getElem hjOB) (List.getElem?_eq_getElem hjER)
    obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvJ
    have hcReq : Box.ContainsCoord (cctx.reqBox bo.sym) c := by
      intro d civ hGetC
      have hdLt : d < outBoxesR[j].length := by
        have := (List.getElem?_eq_some_iff.mp hGetC).1
        have := hDimSub.1
        omega
      obtain ⟨oi, hGetO, hEvIv⟩ := hMapE d outBoxesR[j][d] (List.getElem?_eq_getElem hdLt)
      obtain ⟨oi', hEvIv', hSub⟩ := hDimSub.2 d outBoxesR[j][d] civ (List.getElem?_eq_getElem hdLt) hGetC
      rw [hEvIv, Except.ok.injEq] at hEvIv'; subst oi'
      obtain ⟨hLoC, hHiC⟩ := hcE d oi.1 oi.2 hGetO
      rcases hSub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
      · have hle1 := hLoC lo h1; have hle2 := hHiC hi h2; omega
      · obtain ⟨loA, h1, hle1⟩ := hLoS civ.min rfl
        obtain ⟨hiA, h2, hle2⟩ := hHiS civ.max rfl
        exact ⟨Int.le_trans hle1 (hLoC loA h1), Int.le_trans (hHiC hiA h2) hle2⟩
    exact (hDefB c hcReq).2
  obtain ⟨h', hCB⟩ := hTotal inBufsC outBufsC scalars st.heap hValid hTotPre
  exact ⟨{ st with heap := h' }, EvalStmt.call_ok hLkIn hLkOut hEvSc hRtOp hCB⟩

/-! ### Section 4b: `emitCopyEdge`, `emitCopy`, and `emitFunc` Soundness & Completeness -/

/-- Every variable in `OkVarAtScope spec ap.resolved ap.sanitizer r` has `v.id < ap.nextVarId`. -/
theorem var_lt_nextVarId_of_okVar {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} {v : Var}
    (h : OkVarAtScope spec ap.resolved ap.sanitizer r v) : v.id < ap.nextVarId :=
  Nat.lt_of_lt_of_le h.1 ha.san_next_le

/-- Every buffer symbol `b.sym` has `b.sym.id < ap.nextVarId`. -/
theorem bufSym_lt_nextVarId {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    b.sym.id < ap.nextVarId := by
  have h1 := (mem_buffers_sym_lt_nextVarId ha.resolved_valid hb).2
  have h2 := ha.san_wf.init_le
  rw [ha.san_init] at h2
  exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le h1 h2) ha.san_next_le

/-- `inputSymForUse ap b.sym` always has `.id < ap.nextVarId`. -/
theorem inputSymForUse_lt_nextVarId {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers) :
    (inputSymForUse ap b.sym).id < ap.nextVarId := by
  unfold inputSymForUse
  obtain ⟨n, hfn, _⟩ := ha.nodes_complete b hb
  have hmem : n ∈ ap.nodes := List.mem_of_find?_eq_some hfn
  rw [hfn]; dsimp only
  cases hn : n.needsUncropped with
  | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact bufSym_lt_nextVarId ha hb
  | true =>
    simp only [↓reduceIte]
    cases hu : n.uncroppedSym with
    | none => simp only [Option.getD]; exact bufSym_lt_nextVarId ha hb
    | some u => simp only [Option.getD]; exact (ha.uncropped_disjoint_hoisted n hmem u hu).2.1

/-- Helper: setting any fresh variable `w` with `ap.nextVarId ≤ w.id` preserves any lookup
    or pure evaluation of variables strictly below `ap.nextVarId`. -/
theorem env_set_fresh_eq {env : Env} {w : Var} {rv : RuntimeVal} {v : Var} {bound : Nat}
    (hw : bound ≤ w.id) (hv : v.id < bound) : (env.set w rv) v = env v :=
  Env.set_ne env rv (by intro h; subst h; omega)

/-- Helper: looking up a single copy source/pad buffer via `inputSymForUse` in `SimInv`. -/
theorem SimInv.lookupCopyBuf {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    {inp : FuncInput} (hinp : inp ∈ sf.orig.inputs) :
    ∃ (b : BufferExpr) (bv : BufferVal),
      ctx.spec.findBuffer? inp.buffer = some b ∧
      env.lookupBuf (inputSymForUse ctx.ap inp.buffer) = some bv ∧
      bv.rank = b.dims.length ∧
      CoordMapInRange bv ∧
      (∀ id, bv.backing = .alloc id → st.heap.isLive id = true) ∧
      ((∃ k : Nat, ctx.spec.inputs[k]? = some inp.buffer ∧ ctx.inBufs[k]? = some bv) ∨
       (∃ cb : ConstBuffer, b.constant = some cb ∧ bv = BufferVal.ofConst cb) ∨
       (IsInternalBuf ctx.spec b ∧ ∃ info, live b.sym = some info ∧ bv = info.fullBuf)) := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨b, hfb, _, _, _, _, hKind⟩ := hv.funcs_inputs_valid sf.orig hfMem inp hinp
  have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hNotOut : inp.buffer ∉ ctx.spec.outputs := hv.outputs_sinks sf.orig hfMem inp hinp
  by_cases hIn : inp.buffer ∈ ctx.spec.inputs
  · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hIn
    have hkB : k < ctx.inBufs.length := by have := ctx.hExt.2.1; omega
    have hSym : inputSymForUse ctx.ap inp.buffer = inp.buffer := by
      rw [← hbMem.2]; exact inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inl (hbMem.2 ▸ hIn))
    have hLk := hInv.hExtIn k inp.buffer ctx.inBufs[k] (by rw [List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkB)
    have hRk : ctx.inBufs[k].rank = b.dims.length := by
      obtain ⟨ρ', hρ', hCIn, _⟩ := ctx.hExt.2.2.2.2.2.2.2.2.2.2.2
      exact (hCIn k inp.buffer b ctx.inBufs[k] (by rw [List.getElem?_eq_getElem hk, hgk]) hfb (List.getElem?_eq_getElem hkB)).1
    have hCM : CoordMapInRange ctx.inBufs[k] := fun ae hae p hp =>
      ctx.hExt.2.2.2.2.2.2.2.1 ctx.inBufs[k] (List.mem_append_left _ (List.getElem_mem hkB)) ae hae p hp
    exact ⟨b, ctx.inBufs[k], hfb, by rw [hSym]; exact hLk, hRk, hCM,
      fun id hbk => ctx.inBuf_isLive hInv.hFrame (List.getElem_mem hkB) hbk,
      Or.inl ⟨k, by rw [List.getElem?_eq_getElem hk, hgk], List.getElem?_eq_getElem hkB⟩⟩
  · cases hcb : b.constant with
    | some cb =>
      have hSym : inputSymForUse ctx.ap inp.buffer = inp.buffer := by
        rw [← hbMem.2]; exact inputSymForUse_eq_self_of_extOrConst ctx.ha hbMem.1 (Or.inr (Or.inr (by simp [hcb])))
      have hLk := hInv.hConst b hbMem.1 cb hcb
      have hRk : (BufferVal.ofConst cb).rank = b.dims.length :=
        (ctx.ha.rootBounds_const b hbMem.1 cb hcb).1.symm
      exact ⟨b, BufferVal.ofConst cb, hfb, by rw [hSym, ← hbMem.2]; exact hLk, hRk,
        coordMapInRange_ofConst cb, fun _ hbk => by simp [BufferVal.ofConst] at hbk,
        Or.inr (Or.inl ⟨cb, hcb, rfl⟩)⟩
    | none =>
      rcases hKind with hIn' | hC' | ⟨g, hg, og, hog, hgb⟩
      · exact absurd hIn' hIn
      · simp [hcb] at hC'
      · have hProd : ctx.spec.findProducer? b.sym = some g :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hg, og, hog, hgb.trans hbMem.2.symm⟩
        have hInt : IsInternalBuf ctx.spec b :=
          ⟨hbMem.1, hbMem.2 ▸ hIn, hbMem.2 ▸ hNotOut, by simp [hcb], by rw [hProd]; rfl⟩
        have hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r := by
          have hStV := hv.storeAt_internal_valid b hbMem.1 (hbMem.2 ▸ hIn) (hbMem.2 ▸ hNotOut) (by simp [hcb]) g hProd
          have hAncC := hStV.2.2 sf.orig hfMem ⟨inp, hinp, hbMem.2.symm⟩
          rw [hComp] at hAncC; exact hAncC
        have hSome := hLiveComp b hInt hStAnc
        cases hLv : live b.sym with
        | none => simp [hLv] at hSome
        | some info =>
          have hLP := hInv.hLiveProps b info (hbMem.2 ▸ hfb) hLv
          exact ⟨b, info.fullBuf, hfb, hbMem.2 ▸ hLP.2.2.2.2.2.2.2.2.2.2.2.1,
            hLP.2.2.2.1, hLP.2.2.2.2.2.2.2.1,
            fun id hbk => by
              rw [hLP.2.2.2.2.1, BufBacking.alloc.injEq] at hbk; subst id
              obtain ⟨a, hga, hal, _⟩ := hLP.2.2.1; simp [Heap.isLive, hga, hal],
            Or.inr (Or.inr ⟨hInt, info, hLv, rfl⟩)⟩

/-- Helper: every coordinate `cSrc` produced by copy edge `sinp` at `cFull ∈ eobR` (matching `inCrop`)
    lies inside `rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [obRoot]` evaluated at `sanEnv`. -/
theorem copyEdge_src_in_rawIn {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {sanEnv curEnv : Env}
    (hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {r : LoopRef} (hr : r < spec.loops.size)
    (hAncLV : ∀ a, 1 ≤ a → spec.loops.Ancestor a r →
      (∃ v : Int, curEnv (ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ap.findScope? a = some sa → ∃ stp : Int, evalPureInt fnEnv curEnv sa.step = .ok stp)
    {obR ob0 : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hObR : ap.scopeBoundsAt r o.buffer = some obR)
    (hOb0 : ap.scopeBoundsAt 0 o.buffer = some ob0)
    (hEvR : evalPureBox fnEnv curEnv obR = .ok eobR)
    {cFull cSrc : Coord} (hcR : MathBuf.CoordInOptBox eobR cFull)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    (hSrcEv : (sinp.bounds.mapM fun iv =>
      evalPureInt fnEnv (bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice cFull))
        (iv.min.getD (.const 0))) = .ok cSrc)
    {inCropBox : List (Option Int × Option Int)}
    (hEvIC : evalPureBox fnEnv curEnv sinp.inputCrop = .ok inCropBox)
    (hcIC : MathBuf.CoordInOptBox inCropBox cSrc) :
    let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput [ob0]
    ∀ (d : Nat) (compIv : IntervalExpr) (outIv : Option Int × Option Int),
      rawIn[d]? = some compIv → evalPureInterval fnEnv sanEnv compIv = .ok outIv →
      OptIntervalContains outIv (cSrc.getD d 0) := by
  have hv := ha.resolved_valid
  have hfMem := (ha.sanFuncs_props sf hsf).1
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  have h0Anc : spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hr
  have hOBR : sf.orig.outputs.mapM (fun o' => ap.scopeBoundsAt r o'.buffer) = some [obR] := by
    simp [ho, hObR, bind, Option.bind, pure]
  obtain ⟨outBoxes0, eOutBoxes0, hOB0, hLen0, hLenE0, hEv0, hSub0⟩ :=
    evalOutBoxes_to_anc ha hsf hr h0Anc hAncLV hOBR (eOutBoxesR := [eobR]) rfl
      (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst h1; subst h2; exact hEvR | succ _ => simp at h1)
  cases outBoxes0 with | nil => simp [ho] at hLen0 | cons ob0' rest0 =>
  cases rest0 with | cons _ _ => simp [ho] at hLen0 | nil =>
  cases eOutBoxes0 with | nil => simp at hLenE0 | cons eob0 erest0 =>
  cases erest0 with | cons _ _ => simp at hLenE0 | nil =>
  have hOb0Eq : ob0' = ob0 := by
    simp only [ho, List.mapM_cons, List.mapM_nil, bind, Option.bind, pure, hOb0, Option.some.injEq, List.cons.injEq] at hOB0
    exact hOB0.1.symm
  subst ob0'
  obtain ⟨bo, hfbo, hDimsNd, _, _, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  obtain ⟨ob0S, hOb0S, hLenOb0S, hSafeOb0S, _⟩ := ha.scopeBounds_complete 0 h0Lt bo hboMem.1
  have hOb0SEq : ob0S = ob0 := Option.some.inj (hOb0S.symm.trans (hboMem.2 ▸ hOb0))
  subst ob0S
  have hEv0San : evalPureBox fnEnv sanEnv ob0 = .ok eob0 ∧ ∀ oi ∈ eob0, ∃ lo hi, oi = (some lo, some hi) := by
    obtain ⟨h1, h2⟩ := hEv0 0 ob0 eob0 rfl rfl
    rw [evalPureBox_agreeOn_scope hSafeOb0S hAg0] at h1
    exact ⟨h1, h2⟩
  have hc0 : MathBuf.CoordInOptBox eob0 cFull := hSub0 0 eobR eob0 rfl rfl cFull hcR
  have hEob0Len : eob0.length = bo.dims.length := by
    have := (evalPureBox_getElem?_ok hEv0San.1).1; omega
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, _, _, _, hLenOS, hSlShape, hICSafe, _, _, hBSafe, _, _⟩ :=
    (ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  have hPts := ((ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
  have hUnslEq : ∀ d', unslicedDim sinp.outputSlice d' = unslicedDim sinp.orig.outputSlice d' :=
    unslicedDim_eq_of_isSome_eq (by rw [hOrigK]; exact hLenOS) (fun idx => by rw [hOrigK]; exact hSlShape idx)
  have hEvICSan : evalPureBox fnEnv sanEnv sinp.inputCrop = .ok inCropBox := by
    rw [← evalPureBox_agreeOn_scope hICSafe hAg0]; exact hEvIC
  obtain ⟨_, hMapIC⟩ := evalPureBox_getElem?_ok hEvICSan
  have hMapMOk : ∀ {α β : Type} {g : α → Except EvalError β} {xs : List α} {ys : List β},
      xs.mapM g = .ok ys → ∀ (idx : Nat) (x : α), xs[idx]? = some x →
        ∃ y, ys[idx]? = some y ∧ g x = .ok y := by
    intro α β g xs; induction xs with
    | nil => intro ys _ idx x hx; simp at hx
    | cons x0 xr ih =>
      intro ys h idx x hx
      simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
      cases hx0 : g x0 with | error _ => simp [hx0] at h | ok y0 =>
      simp only [hx0] at h
      cases hxr : xr.mapM g with | error _ => simp [hxr] at h | ok yr =>
      simp only [hxr, Except.ok.injEq] at h; subst h
      cases idx with
      | zero => simp at hx; subst hx; exact ⟨y0, rfl, hx0⟩
      | succ idx' => exact ih hxr idx' x (by simpa using hx)
  intro rawIn d compIv outIv hcomp hOut
  have hdB : d < sinp.bounds.length := by
    have := (List.getElem?_eq_some_iff.mp hcomp).1
    simpa [rawIn, computeInputBounds, SanitizedFuncInput.toFuncInput] using this
  obtain ⟨eD, hMinD, hMaxD, _⟩ := hPts sinp.bounds[d] (List.getElem_mem hdB)
  obtain ⟨vD, hGetV, hEvD⟩ := hMapMOk hSrcEv d sinp.bounds[d] (List.getElem?_eq_getElem hdB)
  rw [hMinD] at hEvD; simp only [Option.getD_some] at hEvD
  have hEvDSan : evalPureInt fnEnv (bindOutputCoords sanEnv o.dims (dropSlicedCoords sinp.outputSlice cFull)) eD = .ok vD := by
    have hAgB : ∀ w, exprMentionsVar w eD = true →
        bindOutputCoords curEnv o.dims (dropSlicedCoords sinp.outputSlice cFull) w =
        bindOutputCoords sanEnv o.dims (dropSlicedCoords sinp.outputSlice cFull) w := by
      intro w hw
      by_cases hMemD : w ∈ o.dims
      · obtain ⟨idx, hidx, hgw⟩ := List.getElem_of_mem hMemD
        rw [bindOutputCoords_getElem curEnv hDimsNd _ (by rw [List.getElem?_eq_getElem hidx, hgw]),
            bindOutputCoords_getElem sanEnv hDimsNd _ (by rw [List.getElem?_eq_getElem hidx, hgw])]
      · rw [bindOutputCoords_not_mem curEnv o.dims _ hMemD, bindOutputCoords_not_mem sanEnv o.dims _ hMemD]
        exact hAg0 w (((hBSafe sinp.bounds[d] (List.getElem_mem hdB)).1 eD hMinD).2.2 w hw)
    unfold evalPureInt at hEvD ⊢
    rw [← evalPureExpr_agreeOn fnEnv eD hAgB]; exact hEvD
  have hEvIvD : evalPureInterval fnEnv (bindOutputCoords sanEnv o.dims (dropSlicedCoords sinp.outputSlice cFull))
      sinp.bounds[d] = .ok (some vD, some vD) := by
    rw [evalPureInterval_iff]; exact ⟨by simp [hMinD, OptEndpointEval, hEvDSan], by simp [hMaxD, OptEndpointEval, hEvDSan]⟩
  have hCSrcD : cSrc.getD d 0 = vD := by simp [List.getD_eq_getElem?_getD, hGetV]
  exact computeInputBounds_dim_sound (f := sf.toFunc) (inp := sinp.toFuncInput)
    (outBoxes := [ob0]) (evalOutBoxes := [eob0]) (j := 0) (o := o) (eob := eob0)
    (by simp [SanitizedFunc.toFunc, ho]) rfl
    (fun ob hob => by simp at hob; subst hob; exact boxSafe_true_of_scope hSafeOb0S)
    (fun k ob eob h1 h2 => by cases k with | zero => simp at h1 h2; subst h1; subst h2; exact hEv0San | succ _ => simp at h1)
    (fun iv hiv => ⟨fun e he => let h := (hBSafe iv hiv).1 e he; ⟨h.1, h.2.1⟩,
                    fun e he => let h := (hBSafe iv hiv).2 e he; ⟨h.1, h.2.1⟩⟩)
    (boxSafe_true_of_scope hICSafe)
    (by simp [SanitizedFunc.toFunc, ho]) rfl hDimsNd
    (fun o' ho' v hv' => by simp [SanitizedFunc.toFunc, ho] at ho'; subst ho'; exact hv')
    (fun d' hd' => by
      rw [SanitizedFuncInput.toFuncInput, hUnslEq d', hEob0Len]
      exact (hInOutValid sinp.orig (hOrigK ▸ List.getElem_mem hkO)).2.2 d' hd')
    hc0 (List.getElem?_eq_getElem hdB) hcomp hEvIvD
    (fun ic hic _ => by
      obtain ⟨oi, hGetO, hEvO⟩ := hMapIC d ic hic
      exact ⟨oi, hEvO, hcIC d oi.1 oi.2 hGetO⟩)
    ⟨fun lo h => by simp at h; subst h; rw [hCSrcD],
     fun hi h => by simp at h; subst h; rw [hCSrcD]⟩
    hOut

/-- Helper: unpack an all-unconstrained `BoxExpr` into `evalPureBox = .ok ...` containing all coords. -/
theorem evalPureBox_of_all_unconstrained {fnEnv : PureExprEnv} {env : Env} {box : BoxExpr}
    (h : box.all isUnconstrainedInterval = true) :
    ∃ eBox : List (Option Int × Option Int),
      evalPureBox fnEnv env box = .ok eBox ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eBox c := by
  induction box with
  | nil => exact ⟨[], by simp [evalPureBox, pure, Except.pure], fun _ _ _ _ h' => by simp at h'⟩
  | cons iv rest ih =>
    simp only [List.all_cons, Bool.and_eq_true, isUnconstrainedInterval, Option.isNone_iff_eq_none] at h
    obtain ⟨eR, heR, hAllR⟩ := ih h.2
    refine ⟨(none, none) :: eR, ?_, fun c d lo? hi? hd => ?_⟩
    · simp only [evalPureBox, List.mapM_cons, evalPureInterval, h.1.1, h.1.2, bind, Except.bind,
        pure, Except.pure] at heR ⊢
      rw [heR]
    · cases d with
      | zero => simp at hd; rcases hd with ⟨rfl, rfl⟩; simp
      | succ d' =>
        have hTail : c.tail.getD d' 0 = c.getD (d' + 1) 0 := by cases c <;> rfl
        simpa [hTail] using hAllR c.tail d' lo? hi? (by simpa using hd)

/-- Helper: unpack `any (fun iv => iv.min.isSome || iv.max.isSome) = false` into `all isUnconstrainedInterval = true`. -/
theorem all_unconstrained_of_any_false {box : BoxExpr}
    (h : box.any (fun iv => iv.min.isSome || iv.max.isSome) = false) :
    box.all isUnconstrainedInterval = true := by
  rw [List.all_eq_true]
  intro iv hiv
  have hF : (iv.min.isSome || iv.max.isSome) = false := by
    by_contra hT
    have hT' : (iv.min.isSome || iv.max.isSome) = true := Bool.eq_true_of_not_eq_false hT
    have := (List.any_eq_true (p := fun iv : IntervalExpr => iv.min.isSome || iv.max.isSome)).mpr ⟨iv, hiv, hT'⟩
    rw [this] at h; simp at h
  simp only [Bool.or_eq_false_iff, Option.isSome_eq_false_iff] at hF
  simp [isUnconstrainedInterval, hF.1, hF.2]

/-- Helper: unpack `any Option.isSome = false` into `all Option.isNone = true`. -/
theorem all_isNone_of_any_isSome_false {xs : List (Option Expr)}
    (h : xs.any Option.isSome = false) :
    xs.all Option.isNone = true := by
  rw [List.all_eq_true]
  intro x hx
  cases x with
  | none => rfl
  | some e =>
    have := (List.any_eq_true (p := Option.isSome)).mpr ⟨some e, hx, rfl⟩
    rw [this] at h; simp at h

/-- Helper: `evalOptIntExprList` on an all-`none` slice list evaluates to `List.replicate n none`. -/
theorem evalOptIntExprList_of_all_none {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} :
    ∀ {xs : List (Option Expr)},
      xs.all Option.isNone = true →
      evalOptIntExprList fnEnv td env st xs = .ok (List.replicate xs.length none, st)
  | [], _ => by simp [evalOptIntExprList]
  | x :: rest, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    cases x with
    | some _ => simp at h
    | none =>
      simp only [evalOptIntExprList, bind, Except.bind, List.length_cons, List.replicate_succ]
      rw [evalOptIntExprList_of_all_none h.2]

/-- Helper: `sliceBuffer` rank formula `(b.sliceBuffer vals).rank = b.rank - (vals.filter Option.isSome).length`. -/
theorem sliceBuffer_rank {b : BufferVal} {vals : List (Option Int)} (hLen : vals.length ≤ b.rank) :
    (b.sliceBuffer vals).rank = b.rank - (vals.filter Option.isSome).length := by
  suffices ∀ (n : Nat) (vs : List (Option Int)) (b0 : BufferVal), vs.length = n → vs.length ≤ b0.rank →
      (b0.sliceBuffer vs).rank = b0.rank - (vs.filter Option.isSome).length from this vals.length vals b rfl hLen
  intro n
  induction n with
  | zero => intro vs b0 hlen _; cases vs with | cons _ _ => simp at hlen | nil => simp [BufferVal.sliceBuffer]
  | succ n' ih =>
    intro vs b0 hlen hle
    have hNe : vs ≠ [] := by intro h; subst h; simp at hlen
    obtain ⟨init, last, rfl⟩ : ∃ init last, vs = init ++ [last] := by
      rcases List.eq_nil_or_concat vs with rfl | ⟨init, last, h⟩
      · exact absurd rfl hNe
      · exact ⟨init, last, by simpa [List.concat_eq_append] using h⟩
    have hInitLen : init.length = n' := by simp at hlen; omega
    have hLastLt : init.length < b0.dims.length := by
      simp only [List.length_append, List.length_singleton] at hle; unfold BufferVal.rank at hle; omega
    have hZipRev : ((init ++ [last]).zipIdx).reverse = (last, init.length) :: (init.zipIdx).reverse := by
      rw [List.zipIdx_append, List.reverse_append]; simp
    have hStep : b0.sliceBuffer (init ++ [last]) =
        (match last with | some v => b0.sliceDim init.length v | none => b0).sliceBuffer init := by
      cases last <;> simp [BufferVal.sliceBuffer, hZipRev]
    rw [hStep]
    cases last with
    | none => rw [ih init b0 hInitLen (by simp at hle; omega)]; simp
    | some v =>
      have hRank1 : (b0.sliceDim init.length v).rank = b0.rank - 1 := by
        unfold BufferVal.sliceDim BufferVal.rank; simp [hLastLt, List.length_eraseIdx_of_lt hLastLt]
      rw [ih init _ hInitLen (by rw [hRank1]; simp at hle; omega), hRank1]; simp; omega

/-- Helper: `(xs.filter Option.isSome).length = (ys.filter Option.isSome).length` when lengths and
    `isSome` masks match. -/
theorem filter_isSome_length_eq {α β : Type} :
    ∀ (xs : List (Option α)) (ys : List (Option β)),
      xs.length = ys.length →
      (∀ d : Nat, (xs[d]?.bind id).isSome = (ys[d]?.bind id).isSome) →
      (xs.filter Option.isSome).length = (ys.filter Option.isSome).length
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | x :: xr, y :: yr, hlen, hsh => by
    have h0 := hsh 0; simp only [List.getElem?_cons_zero, Option.bind_some, id_eq] at h0
    have hRest := filter_isSome_length_eq xr yr (by simpa using hlen) (fun d => by simpa using hsh (d + 1))
    cases x <;> cases y <;> simp_all

/-- Helper: `execCopyStmt` agrees under two environments whose `evalIntExprList` agrees on `srcX`. -/
theorem execCopyStmt_agreeOn {fnEnv : PureExprEnv} {td : TaskId → Bool} {env₁ env₂ : Env}
    {st : RuntimeState} {src dst : BufferVal} {srcX : List Expr} {dstX : List Var}
    {pad? : Option BufferVal}
    (hAg : ∀ c s, evalIntExprList fnEnv td (bindOutputCoords env₁ dstX c) s srcX =
                  evalIntExprList fnEnv td (bindOutputCoords env₂ dstX c) s srcX) :
    execCopyStmt fnEnv td env₁ st src srcX dst dstX pad? =
    execCopyStmt fnEnv td env₂ st src srcX dst dstX pad? := by
  unfold execCopyStmt
  split
  · rfl
  · apply congrArg (fun f => List.foldlM f st _)
    funext curSt c; simp only [bind, Except.bind, hAg c curSt]

/-- Helper: unfold `evalCopyInputAt` when slice, outputCrop, bounds, and inputCrop all evaluate cleanly. -/
theorem evalCopyInputAt_eq_of_hit {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    (hSl : ((inp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv ρ e with | .ok v => c.getD d 0 == v | .error _ => false) = true)
    {outBox : List (Option Int × Option Int)}
    (hOC : evalPureBox fnEnv ρ inp.outputCrop = .ok outBox)
    (hInOC : MathBuf.coordInOptBox outBox c = true)
    {cSrc : Coord}
    (hSrc : inp.bounds.mapM (fun iv => match iv.min with
      | some e => (evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) e).toOption
      | none => none) = some cSrc)
    {inBox : List (Option Int × Option Int)}
    (hIC : evalPureBox fnEnv ρ inp.inputCrop = .ok inBox) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c =
      if MathBuf.coordInOptBox inBox cSrc && srcBuf.containsCoord cSrc then srcBuf.data cSrc
      else match padBuf? with | some pm => pm.data c | none => none := by
  unfold evalCopyInputAt
  dsimp only
  split
  · rename_i hF
    rw [Bool.not_eq_true'] at hF
    exact False.elim (Bool.false_ne_true (hF.symm.trans hSl))
  · rw [hOC]; dsimp only
    split
    · rename_i hF
      rw [Bool.not_eq_true'] at hF
      exact False.elim (Bool.false_ne_true (hF.symm.trans hInOC))
    · split
      · rename_i hN
        exact False.elim (by cases (hN.symm.trans hSrc))
      · rename_i cSrc' hS
        have hEq : cSrc' = cSrc := Option.some.inj (hS.symm.trans hSrc)
        subst hEq
        rw [hIC]; rfl

/-- Helper: `evalCopyInputAt` returns `none` when slice check is false. -/
theorem evalCopyInputAt_none_of_slice_false {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    (hSl : ((inp.outputSlice.zipIdx).all fun (sliceE?, d) =>
      match sliceE? with
      | none => true
      | some e => match evalPureInt fnEnv ρ e with | .ok v => c.getD d 0 == v | .error _ => false) = false) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c = none := by
  unfold evalCopyInputAt
  dsimp only
  split
  · rfl
  · rename_i hT
    exact False.elim (hT (Eq.trans (congrArg (! ·) hSl) rfl))

/-- Helper: `evalCopyInputAt` returns `none` when outputCrop check is false. -/
theorem evalCopyInputAt_none_of_outCrop_false {fnEnv : PureExprEnv} {ρ : Env} {o : FuncOutput}
    {inp : FuncInput} {srcBuf : MathBuf} {padBuf? : Option MathBuf} {c : Coord}
    {outBox : List (Option Int × Option Int)}
    (hOC : evalPureBox fnEnv ρ inp.outputCrop = .ok outBox)
    (hOutOC : MathBuf.coordInOptBox outBox c = false) :
    evalCopyInputAt fnEnv ρ o inp srcBuf padBuf? c = none := by
  unfold evalCopyInputAt
  dsimp only
  split
  · rfl
  · rw [hOC]; dsimp only
    split
    · rfl
    · rename_i hT; exact False.elim (hT (by rw [hOutOC]; rfl))

/-- Inversion of `EvalStmt ... (emitCopyEdge ...) (.ok st')`: peels the 3 optional view wrappers
    (`hasInCrop`, `hasOutCrop`, `hasOutSlice`) cleanly, yielding `execCopyStmt = .ok st'`. -/
theorem emitCopyEdge_inv {ctx : SimCtx} {env : Env} {st st' : RuntimeState}
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {padSym? : Option Var}
    {srcBuf0 dstBuf0 : BufferVal} {padBuf? : Option BufferVal}
    (hLkSrc : env.lookupBuf (inputSymForUse ctx.ap sinp.orig.buffer) = some srcBuf0)
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hLkPad : match padSym? with
      | none => padBuf? = none
      | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
          (inputSymForUse ctx.ap pv).id < ctx.ap.nextVarId)
    (hEval : EvalStmt ctx.rtEnv env st (emitCopyEdge ctx.ap copyOp o sinp padSym?) (.ok st')) :
    let dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
    let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
    let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
    let hasOutSlice := sinp.outputSlice.any Option.isSome
    let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
    ∃ (inCropBox? : Option (List (Option Int × Option Int)))
      (outCropBox : List (Option Int × Option Int))
      (sliceVals : List (Option Int))
      (srcFinalBuf dstAfterCropBuf dstFinalBuf : BufferVal),
      (if hasInCrop then
        ∃ ib, inCropBox? = some ib ∧ evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok ib ∧
          srcFinalBuf = srcBuf0.cropBuffer ib
       else inCropBox? = none ∧ srcFinalBuf = srcBuf0) ∧
      evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox ∧
      (if hasOutCrop then dstAfterCropBuf = dstBuf0.cropBuffer outCropBox
       else dstAfterCropBuf = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c) ∧
      evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}) ∧
      (if hasOutSlice then dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals
       else dstFinalBuf = dstAfterCropBuf ∧ sinp.outputSlice.all Option.isNone = true ∧
         sliceVals = List.replicate sinp.outputSlice.length none) ∧
      execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st' := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, _, _, _, _, _, hICSafe, hOCSafe, hSlSafe, hBSafe, _, _⟩ :=
    (ctx.ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  obtain ⟨bs, hfbs, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig (hOrigK ▸ List.getElem_mem hkO)
  have hbsMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  obtain ⟨bd, hfbd, hDimsNd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hSrcLt : (inputSymForUse ctx.ap sinp.orig.buffer).id < ctx.ap.nextVarId := by
    rw [← hbsMem.2]; exact inputSymForUse_lt_nextVarId ctx.ha hbsMem.1
  have hDstLt : o.buffer.id < ctx.ap.nextVarId := by
    rw [← hbdMem.2]; exact bufSym_lt_nextVarId ctx.ha hbdMem.1
  have hRtExpr := ctx.hRef.exprFns_eq
  unfold emitCopyEdge at hEval
  dsimp only at hEval
  set dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  set hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
  set hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  set hasOutSlice := sinp.outputSlice.any Option.isSome
  set srcView : Var := ⟨ctx.ap.nextVarId⟩
  set dstCropView : Var := ⟨ctx.ap.nextVarId + 1⟩
  set dstSliceView : Var := ⟨ctx.ap.nextVarId + 2⟩
  set src0 := inputSymForUse ctx.ap sinp.orig.buffer
  set dst0 := o.buffer
  set srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
  -- Step 1: Peel `hasInCrop` wrapper.
  have hStep1 : ∃ (env1 : Env) (inCropBox? : Option (List (Option Int × Option Int))) (srcFinalBuf : BufferVal),
      (∀ v : Var, v.id < ctx.ap.nextVarId → env1 v = env v) ∧
      env1.lookupBuf (if hasInCrop then srcView else src0) = some srcFinalBuf ∧
      (if hasInCrop then
        ∃ ib, inCropBox? = some ib ∧ evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok ib ∧
          srcFinalBuf = srcBuf0.cropBuffer ib
       else inCropBox? = none ∧ srcFinalBuf = srcBuf0) ∧
      EvalStmt ctx.rtEnv env1 st
        (if hasOutCrop then .cropBuffer dstCropView dst0 sinp.outputCrop
          (if hasOutSlice then .sliceBuffer dstSliceView dstCropView sinp.outputSlice
            (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstSliceView o.dims (padSym?.map (inputSymForUse ctx.ap)))
           else .copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstCropView o.dims (padSym?.map (inputSymForUse ctx.ap)))
         else
          if hasOutSlice then .sliceBuffer dstSliceView dst0 sinp.outputSlice
            (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstSliceView o.dims (padSym?.map (inputSymForUse ctx.ap)))
          else .copyStmt copyOp (if hasInCrop then srcView else src0) srcX dst0 o.dims (padSym?.map (inputSymForUse ctx.ap)))
        (.ok st') := by
    cases hIC : hasInCrop with
    | false =>
      simp only [hIC, Bool.false_eq_true, ↓reduceIte] at hEval ⊢
      refine ⟨env, none, srcBuf0, fun _ _ => rfl, hLkSrc, ⟨rfl, rfl⟩, ?_⟩
      cases hOC : hasOutCrop <;> cases hOS : hasOutSlice <;>
        simp only [hOC, hOS, Bool.false_eq_true, ↓reduceIte] at hEval ⊢ <;> exact hEval
    | true =>
      simp only [hIC, ↓reduceIte] at hEval ⊢
      cases hEval with
      | cropBuffer hLk hEvB hBody =>
        rw [hLkSrc, Option.some.injEq] at hLk; subst hLk
        rw [hRtExpr] at hEvB
        obtain ⟨hPureB, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hICSafe)).mp hEvB
        cases hEB : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop with
        | error _ => rw [hEB] at hPureB; cases hPureB
        | ok eb =>
          rw [hEB, Except.ok.injEq] at hPureB; subst hPureB
          refine ⟨env.set srcView (.buf (srcBuf0.cropBuffer eb)), some eb, srcBuf0.cropBuffer eb,
            fun v hvLt => env_set_fresh_eq (bound := ctx.ap.nextVarId) (Nat.le_refl _) hvLt,
            by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], ⟨eb, rfl, rfl, rfl⟩, ?_⟩
          cases hOC : hasOutCrop <;> cases hOS : hasOutSlice <;>
            simp only [hOC, hOS, Bool.false_eq_true, ↓reduceIte] at hBody ⊢ <;> exact hBody
  obtain ⟨env1, inCropBox?, srcFinalBuf, hAg1, hLkSrc1, hICSpec, hEval1⟩ := hStep1
  -- Step 2: Peel `hasOutCrop` wrapper.
  have hStep2 : ∃ (env2 : Env) (outCropBox : List (Option Int × Option Int)) (dstAfterCropBuf : BufferVal),
      (∀ v : Var, v.id < ctx.ap.nextVarId → env2 v = env v) ∧
      env2.lookupBuf (if hasInCrop then srcView else src0) = some srcFinalBuf ∧
      env2.lookupBuf (if hasOutCrop then dstCropView else dst0) = some dstAfterCropBuf ∧
      evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox ∧
      (if hasOutCrop then dstAfterCropBuf = dstBuf0.cropBuffer outCropBox
       else dstAfterCropBuf = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c) ∧
      EvalStmt ctx.rtEnv env2 st
        (if hasOutSlice then .sliceBuffer dstSliceView (if hasOutCrop then dstCropView else dst0) sinp.outputSlice
          (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstSliceView o.dims (padSym?.map (inputSymForUse ctx.ap)))
         else .copyStmt copyOp (if hasInCrop then srcView else src0) srcX (if hasOutCrop then dstCropView else dst0) o.dims (padSym?.map (inputSymForUse ctx.ap)))
        (.ok st') := by
    cases hOC : hasOutCrop with
    | false =>
      simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hEval1 ⊢
      obtain ⟨eOC, hEvOC, hAllOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env)
        (all_unconstrained_of_any_false hOC)
      exact ⟨env1, eOC, dstBuf0, hAg1, hLkSrc1, by unfold Env.lookupBuf; rw [hAg1 dst0 hDstLt]; exact hLkDst,
        hEvOC, ⟨rfl, hAllOC⟩, hEval1⟩
    | true =>
      simp only [hOC, ↓reduceIte] at hEval1 ⊢
      cases hEval1 with
      | cropBuffer hLk hEvB hBody =>
        have hLkD1 : env1.lookupBuf dst0 = some dstBuf0 := by
          unfold Env.lookupBuf; rw [hAg1 dst0 hDstLt]; exact hLkDst
        rw [hLkD1, Option.some.injEq] at hLk; subst hLk
        rw [hRtExpr] at hEvB
        obtain ⟨hPureB, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hOCSafe)).mp hEvB
        cases hEB : evalPureBox ctx.opEnv.exprFns env1 sinp.outputCrop with
        | error _ => rw [hEB] at hPureB; cases hPureB
        | ok eb =>
          rw [hEB, Except.ok.injEq] at hPureB; subst hPureB
          have hPureB0 : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok eb := by
            rw [← evalPureBox_agreeOn_scope hOCSafe (fun v hv0 => hAg1 v (var_lt_nextVarId_of_okVar ctx.ha hv0))]
            exact hEB
          have hSrcNeDC : (if hasInCrop then srcView else src0) ≠ dstCropView := by
            split
            · intro h; simp [srcView, dstCropView] at h
            · intro h; have : src0.id = ctx.ap.nextVarId + 1 := congrArg Var.id h; omega
          refine ⟨env1.set dstCropView (.buf (dstBuf0.cropBuffer eb)), eb, dstBuf0.cropBuffer eb,
            fun v hvLt => by rw [env_set_fresh_eq (bound := ctx.ap.nextVarId) (by simp [dstCropView]) hvLt]; exact hAg1 v hvLt,
            by unfold Env.lookupBuf; rw [Env.set_ne env1 _ hSrcNeDC]; exact hLkSrc1,
            by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], hPureB0, rfl, hBody⟩
  obtain ⟨env2, outCropBox, dstAfterCropBuf, hAg2, hLkSrc2, hLkDst2, hEvOC, hOCSpec, hEval2⟩ := hStep2
  -- Step 3: Peel `hasOutSlice` wrapper.
  have hStep3 : ∃ (env3 : Env) (sliceVals : List (Option Int)) (dstFinalBuf : BufferVal),
      (∀ v : Var, v.id < ctx.ap.nextVarId → env3 v = env v) ∧
      env3.lookupBuf (if hasInCrop then srcView else src0) = some srcFinalBuf ∧
      env3.lookupBuf (if hasOutSlice then dstSliceView else (if hasOutCrop then dstCropView else dst0)) = some dstFinalBuf ∧
      evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}) ∧
      (if hasOutSlice then dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals
       else dstFinalBuf = dstAfterCropBuf ∧ sinp.outputSlice.all Option.isNone = true ∧
         sliceVals = List.replicate sinp.outputSlice.length none) ∧
      EvalStmt ctx.rtEnv env3 st
        (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX
          (if hasOutSlice then dstSliceView else (if hasOutCrop then dstCropView else dst0))
          o.dims (padSym?.map (inputSymForUse ctx.ap)))
        (.ok st') := by
    cases hOS : hasOutSlice with
    | false =>
      simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hEval2 ⊢
      have hAllN := all_isNone_of_any_isSome_false hOS
      exact ⟨env2, List.replicate sinp.outputSlice.length none, dstAfterCropBuf, hAg2, hLkSrc2, hLkDst2,
        evalOptIntExprList_of_all_none hAllN, ⟨rfl, hAllN, rfl⟩, hEval2⟩
    | true =>
      simp only [hOS, ↓reduceIte] at hEval2 ⊢
      cases hEval2 with
      | sliceBuffer hLk hEvS hBody =>
        rw [hLkDst2, Option.some.injEq] at hLk; subst hLk
        rw [hRtExpr] at hEvS
        obtain ⟨hPureS, rfl⟩ := (evalOptIntExprList_of_pure_ok_iff hSlSafe.1).mp hEvS
        cases hSV : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env2 {} sinp.outputSlice with
        | error _ => rw [hSV] at hPureS; cases hPureS
        | ok pSV =>
          rcases pSV with ⟨sv, stSV⟩
          rw [hSV, Except.ok.injEq, Prod.mk.injEq] at hPureS
          rcases hPureS with ⟨rfl, rfl⟩
          have hPureS0 : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sv, {}) := by
            rw [← evalOptIntExprList_agreeOn ctx.opEnv.exprFns (fun _ => false) {} sinp.outputSlice
              (fun v hv0 => hAg2 v (var_lt_nextVarId_of_okVar ctx.ha (hSlSafe.2.2 v hv0)))]
            exact hSV
          have hSrcNeDS : (if hasInCrop then srcView else src0) ≠ dstSliceView := by
            split
            · intro h; simp [srcView, dstSliceView] at h
            · intro h; have : src0.id = ctx.ap.nextVarId + 2 := congrArg Var.id h; omega
          exact ⟨env2.set dstSliceView (.buf (dstAfterCropBuf.sliceBuffer sv)), sv, dstAfterCropBuf.sliceBuffer sv,
            fun v hvLt => by rw [env_set_fresh_eq (bound := ctx.ap.nextVarId) (by simp [dstSliceView]) hvLt]; exact hAg2 v hvLt,
            by unfold Env.lookupBuf; rw [Env.set_ne env2 _ hSrcNeDS]; exact hLkSrc2,
            by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?], hPureS0, rfl, hBody⟩
  obtain ⟨env3, sliceVals, dstFinalBuf, hAg3, hLkSrc3, hLkDst3, hEvOS, hOSSpec, hEval3⟩ := hStep3
  -- Step 4: Invert `.copyStmt` and replace `env3` by `env` inside `execCopyStmt`!
  cases hEval3 with
  | copy_ok hLS hLD hLP hExec =>
    rw [hLkSrc3, Option.some.injEq] at hLS; subst hLS
    rw [hLkDst3, Option.some.injEq] at hLD; subst hLD
    have hPadEq : ∀ pb3,
        (match padSym?.map (inputSymForUse ctx.ap) with
         | none => pb3 = none
         | some pv => ∃ b, env3.lookupBuf pv = some b ∧ pb3 = some b) →
        padBuf? = pb3 := by
      intro pb3 hLP'
      cases padSym? with
      | none => simp at hLkPad hLP'; exact hLkPad.trans hLP'.symm
      | some pv =>
        obtain ⟨pb, hpb, rfl, hpvLt⟩ := hLkPad
        simp only [Option.map_some] at hLP'
        obtain ⟨pb', hpb', rfl⟩ := hLP'
        have hpb3 : env3.lookupBuf (inputSymForUse ctx.ap pv) = some pb := by
          unfold Env.lookupBuf; rw [hAg3 _ hpvLt]; exact hpb
        rw [hpb3, Option.some.injEq] at hpb'; subst pb'; rfl
    rw [← hPadEq _ hLP, hRtExpr] at hExec
    -- `srcX` mentions only vars `< ctx.ap.nextVarId`, so `execCopyStmt` agrees between `env3` and `env`!
    have hPureSrcX : isPureExprList srcX = true := by
      have hPts := ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
      have hAux : ∀ bs : BoxExpr, (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ isPureExpr e = true) →
          isPureExprList (bs.map fun iv => iv.min.getD (.const 0)) = true := by
        intro bs; induction bs with
        | nil => intro _; rfl
        | cons iv br ih =>
          intro hp
          obtain ⟨e, hm, hpe⟩ := hp iv List.mem_cons_self
          simp only [List.map_cons, hm, Option.getD_some, isPureExprList, Bool.and_eq_true]
          exact ⟨hpe, ih (fun x hx => hp x (List.mem_cons_of_mem _ hx))⟩
      exact hAux sinp.bounds (fun iv hiv => by
        obtain ⟨e, hm, _, _⟩ := hPts iv hiv
        exact ⟨e, hm, ((hBSafe iv hiv).1 e hm).1⟩)
    have hAgSrcX : ∀ (c : Coord) (s : RuntimeState),
        evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env3 o.dims c) s srcX =
        evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s srcX := by
      intro c s
      have hPts := ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
      have hAgE : ∀ e ∈ srcX, ∀ w, exprMentionsVar w e = true →
          bindOutputCoords env3 o.dims c w = bindOutputCoords env o.dims c w := by
        intro e he w hw
        obtain ⟨iv, hiv, rfl⟩ := List.mem_map.mp he
        obtain ⟨e0, hm, _, _⟩ := hPts iv hiv
        rw [hm] at hw; simp only [Option.getD_some] at hw
        have hOkW := ((hBSafe iv hiv).1 e0 hm).2.2 w hw
        by_cases hInD : w ∈ o.dims
        · obtain ⟨idx, hidx, hgw⟩ := List.getElem_of_mem hInD
          rw [bindOutputCoords_getElem env3 hDimsNd c (by rw [List.getElem?_eq_getElem hidx, hgw]),
              bindOutputCoords_getElem env hDimsNd c (by rw [List.getElem?_eq_getElem hidx, hgw])]
        · rw [bindOutputCoords_not_mem env3 o.dims c hInD, bindOutputCoords_not_mem env o.dims c hInD]
          exact hAg3 w (var_lt_nextVarId_of_okVar ctx.ha hOkW)
      -- Prove `evalIntExprList` agrees on `srcX` by induction on `srcX`!
      suffices ∀ (es : List Expr) (s0 : RuntimeState),
          isPureExprList es = true →
          (∀ e ∈ es, ∀ w, exprMentionsVar w e = true →
            bindOutputCoords env3 o.dims c w = bindOutputCoords env o.dims c w) →
          evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env3 o.dims c) s0 es =
          evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s0 es from
        this srcX s hPureSrcX hAgE
      intro es
      induction es with
      | nil => intro _ _ _; simp [evalIntExprList]
      | cons e er ih =>
        intro s0 hp hag
        simp only [isPureExprList, Bool.and_eq_true] at hp
        have hHead : evalExpr ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env3 o.dims c) s0 e =
            evalExpr ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s0 e :=
          evalExpr_agreeOn ctx.opEnv.exprFns (fun _ => true) s0 e (hag e List.mem_cons_self)
        simp only [evalIntExprList, bind, Except.bind, hHead]
        cases evalExpr ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s0 e with
        | error _ => rfl
        | ok p =>
          dsimp only
          cases p.1 with
          | int n =>
            dsimp only
            rw [ih p.2 hp.2 (fun x hx => hag x (List.mem_cons_of_mem _ hx))]
          | _ => rfl
    have hExecEnv : execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st' := by
      rw [← execCopyStmt_agreeOn hAgSrcX]
      exact hExec
    exact ⟨inCropBox?, outCropBox, sliceVals, srcFinalBuf, dstAfterCropBuf, dstFinalBuf,
      hICSpec, hEvOC, hOCSpec, hEvOS, hOSSpec, hExecEnv⟩

/-- Helper: `dropSlicedCoords` depends only on which indices are `some _`. -/
theorem dropSlicedCoords_eq_of_shape {s₁ s₂ : List (Option Expr)} (c : Coord)
    (hSh : ∀ d : Nat, (s₁[d]?.bind id).isSome = (s₂[d]?.bind id).isSome) :
    dropSlicedCoords s₁ c = dropSlicedCoords s₂ c := by
  unfold dropSlicedCoords; congr 1; funext ⟨x, d⟩; dsimp only
  have h := hSh d
  cases h1 : s₁[d]? with
  | none =>
    rw [h1] at h
    cases h2 : s₂[d]? with
    | none => rfl
    | some o2 => rw [h2] at h; cases o2 with | none => rfl | some _ => simp at h
  | some o1 =>
    rw [h1] at h
    cases h2 : s₂[d]? with
    | none => rw [h2] at h; cases o1 with | none => rfl | some _ => simp at h
    | some o2 => rw [h2] at h; cases o1 <;> cases o2 <;> simp at h ⊢

/-- Helper: `(xs.map g).mapM f = xs.mapM (fun x => f (g x))` for `Except`. -/
theorem mapM_map_except {α β γ ε : Type} (f : β → Except ε γ) (g : α → β) :
    ∀ xs : List α, (xs.map g).mapM f = xs.mapM (fun x => f (g x))
  | [] => rfl
  | x :: rest => by
    simp only [List.map_cons, List.mapM_cons, bind, Except.bind, pure, Except.pure]
    cases f (g x) with
    | error _ => rfl
    | ok y => simp only [mapM_map_except f g rest]

/-- Helper: point-box `evalPureBox` agrees with `(bs.map (·.min.getD 0)).mapM (evalPureInt ...)`. -/
theorem pointBox_eval_iff_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {bs : BoxExpr} {cs : Coord},
      (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ iv.max = some e) →
      (evalPureBox fnEnv ρ bs = .ok (cs.map fun v => (some v, some v)) ↔
       (bs.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) = .ok cs)
  | [], cs, _ => by
    cases cs with
    | nil => simp [evalPureBox, pure, Except.pure]
    | cons _ _ => simp [evalPureBox, pure, Except.pure]
  | iv :: br, cs, hp => by
    obtain ⟨e, hm, hM⟩ := hp iv List.mem_cons_self
    have hpR : ∀ x ∈ br, ∃ e', x.min = some e' ∧ x.max = some e' := fun x hx => hp x (List.mem_cons_of_mem _ hx)
    simp only [evalPureBox, List.map_cons, hm, Option.getD_some, List.mapM_cons,
      evalPureInterval, hM, bind, Except.bind, pure, Except.pure, Except.map]
    cases he : evalPureInt fnEnv ρ e with
    | error err => simp
    | ok v =>
      simp only []
      cases cs with
      | nil =>
        constructor
        · intro h; cases hr : br.mapM (evalPureInterval fnEnv ρ) <;> simp [hr] at h
        · intro h; cases hr : (br.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) <;> simp [hr] at h
      | cons c0 cr =>
        simp only [List.map_cons]
        have ih := pointBox_eval_iff_mapM (fnEnv := fnEnv) (ρ := ρ) (bs := br) (cs := cr) hpR
        unfold evalPureBox at ih
        constructor
        · intro h
          cases hr : br.mapM (evalPureInterval fnEnv ρ) with
          | error _ => simp [hr] at h
          | ok er =>
            simp only [hr, Except.ok.injEq, List.cons.injEq, Prod.mk.injEq, Option.some.injEq] at h
            rcases h with ⟨⟨rfl, _⟩, rfl⟩
            rw [ih.mp hr]
        · intro h
          cases hr : (br.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) with
          | error _ => simp [hr] at h
          | ok xr =>
            simp only [hr, Except.ok.injEq, List.cons.injEq] at h
            rcases h with ⟨rfl, rfl⟩
            rw [ih.mpr hr]

/-- Helper: every point box `[v_d, v_d]` evaluated from `cs` contains `cs`. -/
theorem pointBox_coordInOptBox (cs : Coord) :
    MathBuf.CoordInOptBox (cs.map fun v => (some v, some v)) cs := by
  intro d lo? hi? hget
  rw [List.getElem?_map] at hget
  cases hc : cs[d]? with
  | none => simp [hc] at hget
  | some v =>
    simp only [hc, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hget
    rcases hget with ⟨rfl, rfl⟩
    simp [List.getD_eq_getElem?_getD, hc]

/-- Helper: bridge `mapM (evalPureInt ...)` to the `Option`-returning `mapM` in `evalCopyInputAt`. -/
theorem pointBox_optMapM_of_mapM {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {bs : BoxExpr} {cs : Coord},
      (∀ iv ∈ bs, ∃ e, iv.min = some e) →
      (bs.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) = .ok cs →
      bs.mapM (fun iv => match iv.min with | some e => (evalPureInt fnEnv ρ e).toOption | none => none) = some cs
  | [], cs, _, h => by simp only [List.map_nil, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
  | iv :: br, cs, hp, h => by
    obtain ⟨e, hm⟩ := hp iv List.mem_cons_self
    simp only [List.map_cons, hm, Option.getD_some, List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
    cases he : evalPureInt fnEnv ρ e with
    | error _ => simp [he] at h
    | ok v =>
      simp only [he] at h
      cases hr : (br.map fun iv => iv.min.getD (.const 0)).mapM (evalPureInt fnEnv ρ) with
      | error _ => simp [hr] at h
      | ok cr =>
        simp only [hr, Except.ok.injEq] at h; subst cs
        have ih := pointBox_optMapM_of_mapM (fun x hx => hp x (List.mem_cons_of_mem _ hx)) hr
        simp only [List.mapM_cons, hm, he, bind, Option.bind, pure]
        rw [ih]; rfl

/-- Construction counterpart of `emitCopyEdge_inv` for Completeness: given evaluated crops/slices and
    `execCopyStmt = .ok st'`, builds `EvalStmt ... (emitCopyEdge ...) (.ok st')`. -/
theorem emitCopyEdge_mk {ctx : SimCtx} {env : Env} {st st' : RuntimeState}
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {padSym? : Option Var}
    {srcBuf0 dstBuf0 : BufferVal} {padBuf? : Option BufferVal}
    (hLkSrc : env.lookupBuf (inputSymForUse ctx.ap sinp.orig.buffer) = some srcBuf0)
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hLkPad : match padSym? with
      | none => padBuf? = none
      | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
          (inputSymForUse ctx.ap pv).id < ctx.ap.nextVarId)
    {inCropBox : List (Option Int × Option Int)}
    {outCropBox : List (Option Int × Option Int)}
    {sliceVals : List (Option Int)}
    (hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok inCropBox)
    (hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok outCropBox)
    (hEvOS : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}))
    (hExec :
      let dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
      let hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
      let hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
      let hasOutSlice := sinp.outputSlice.any Option.isSome
      let srcFinalBuf := if hasInCrop then srcBuf0.cropBuffer inCropBox else srcBuf0
      let dstAfterCropBuf := if hasOutCrop then dstBuf0.cropBuffer outCropBox else dstBuf0
      let dstFinalBuf := if hasOutSlice then dstAfterCropBuf.sliceBuffer sliceVals else dstAfterCropBuf
      let srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
      execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st') :
    EvalStmt ctx.rtEnv env st (emitCopyEdge ctx.ap copyOp o sinp padSym?) (.ok st') := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, _, _, _, _, _, hICSafe, hOCSafe, hSlSafe, hBSafe, _, _⟩ :=
    (ctx.ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  obtain ⟨bs, hfbs, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig (hOrigK ▸ List.getElem_mem hkO)
  have hbsMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  obtain ⟨bd, hfbd, hDimsNd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hSrcLt : (inputSymForUse ctx.ap sinp.orig.buffer).id < ctx.ap.nextVarId := by
    rw [← hbsMem.2]; exact inputSymForUse_lt_nextVarId ctx.ha hbsMem.1
  have hDstLt : o.buffer.id < ctx.ap.nextVarId := by
    rw [← hbdMem.2]; exact bufSym_lt_nextVarId ctx.ha hbdMem.1
  have hRtExpr := ctx.hRef.exprFns_eq
  unfold emitCopyEdge; dsimp only
  set dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  set hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
  set hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  set hasOutSlice := sinp.outputSlice.any Option.isSome
  set srcView : Var := ⟨ctx.ap.nextVarId⟩
  set dstCropView : Var := ⟨ctx.ap.nextVarId + 1⟩
  set dstSliceView : Var := ⟨ctx.ap.nextVarId + 2⟩
  set src0 := inputSymForUse ctx.ap sinp.orig.buffer
  set dst0 := o.buffer
  set srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
  set srcFinalBuf := if hasInCrop then srcBuf0.cropBuffer inCropBox else srcBuf0
  set dstAfterCropBuf := if hasOutCrop then dstBuf0.cropBuffer outCropBox else dstBuf0
  set dstFinalBuf := if hasOutSlice then dstAfterCropBuf.sliceBuffer sliceVals else dstAfterCropBuf
  -- Helper: transport `execCopyStmt` from `env` to any `env'` agreeing on `< ctx.ap.nextVarId`.
  have hExecTrans : ∀ (env' : Env), (∀ v : Var, v.id < ctx.ap.nextVarId → env' v = env v) →
      execCopyStmt ctx.rtEnv.exprFns (fun _ => true) env' st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st' := by
    intro env' hAg
    rw [hRtExpr]
    have hPts := ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
    have hPureSrcX : isPureExprList srcX = true := by
      have hAux : ∀ bs : BoxExpr, (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ isPureExpr e = true) →
          isPureExprList (bs.map fun iv => iv.min.getD (.const 0)) = true := by
        intro bs; induction bs with
        | nil => intro _; rfl
        | cons iv br ih =>
          intro hp; obtain ⟨e, hm, hpe⟩ := hp iv List.mem_cons_self
          simp only [List.map_cons, hm, Option.getD_some, isPureExprList, Bool.and_eq_true]
          exact ⟨hpe, ih (fun x hx => hp x (List.mem_cons_of_mem _ hx))⟩
      exact hAux sinp.bounds (fun iv hiv => by obtain ⟨e, hm, _, _⟩ := hPts iv hiv; exact ⟨e, hm, ((hBSafe iv hiv).1 e hm).1⟩)
    have hAgSrcX : ∀ (c : Coord) (s : RuntimeState),
        evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env' o.dims c) s srcX =
        evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s srcX := by
      intro c s
      have hAgE : ∀ e ∈ srcX, ∀ w, exprMentionsVar w e = true →
          bindOutputCoords env' o.dims c w = bindOutputCoords env o.dims c w := by
        intro e he w hw
        obtain ⟨iv, hiv, heEq⟩ := List.mem_map.mp he
        subst e
        obtain ⟨e0, hm, _, _⟩ := hPts iv hiv
        rw [hm] at hw; simp only [Option.getD_some] at hw
        have hOkW := ((hBSafe iv hiv).1 e0 hm).2.2 w hw
        by_cases hInD : w ∈ o.dims
        · obtain ⟨idx, hidx, hgw⟩ := List.getElem_of_mem hInD
          rw [bindOutputCoords_getElem env' hDimsNd c (by rw [List.getElem?_eq_getElem hidx, hgw]),
              bindOutputCoords_getElem env hDimsNd c (by rw [List.getElem?_eq_getElem hidx, hgw])]
        · rw [bindOutputCoords_not_mem env' o.dims c hInD, bindOutputCoords_not_mem env o.dims c hInD]
          exact hAg w (var_lt_nextVarId_of_okVar ctx.ha hOkW)
      suffices ∀ (es : List Expr) (s0 : RuntimeState), isPureExprList es = true →
          (∀ e ∈ es, ∀ w, exprMentionsVar w e = true →
            bindOutputCoords env' o.dims c w = bindOutputCoords env o.dims c w) →
          evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env' o.dims c) s0 es =
          evalIntExprList ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s0 es from
        this srcX s hPureSrcX hAgE
      intro es; induction es with
      | nil => intro _ _ _; simp [evalIntExprList]
      | cons e er ih =>
        intro s0 hp hag; simp only [isPureExprList, Bool.and_eq_true] at hp
        have hHead : evalExpr ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env' o.dims c) s0 e =
            evalExpr ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s0 e :=
          evalExpr_agreeOn ctx.opEnv.exprFns (fun _ => true) s0 e (hag e List.mem_cons_self)
        simp only [evalIntExprList, bind, Except.bind, hHead]
        cases evalExpr ctx.opEnv.exprFns (fun _ => true) (bindOutputCoords env o.dims c) s0 e with
        | error _ => rfl
        | ok p =>
          dsimp only
          cases p.1 with
          | int n =>
            dsimp only
            rw [ih p.2 hp.2 (fun x hx => hag x (List.mem_cons_of_mem _ hx))]
          | _ => rfl
    change execCopyStmt ctx.opEnv.exprFns (fun _ => true) env st srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok st' at hExec
    rw [execCopyStmt_agreeOn hAgSrcX]
    exact hExec
  -- Build from inside out: s0 (copyStmt) → s1 (sliceBuffer) → s2 (cropBuffer dst) → s3 (cropBuffer src).
  have hBuildS1 : ∀ (env2 : Env),
      (∀ v : Var, v.id < ctx.ap.nextVarId → env2 v = env v) →
      env2.lookupBuf (if hasInCrop then srcView else src0) = some srcFinalBuf →
      env2.lookupBuf (if hasOutCrop then dstCropView else dst0) = some dstAfterCropBuf →
      EvalStmt ctx.rtEnv env2 st
        (if hasOutSlice then
          .sliceBuffer dstSliceView (if hasOutCrop then dstCropView else dst0) sinp.outputSlice
            (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstSliceView o.dims (padSym?.map (inputSymForUse ctx.ap)))
         else
          .copyStmt copyOp (if hasInCrop then srcView else src0) srcX (if hasOutCrop then dstCropView else dst0) o.dims (padSym?.map (inputSymForUse ctx.ap)))
        (.ok st') := by
    intro env2 hAg2 hSrc2 hDst2
    have hMkCopy : ∀ (env3 : Env),
        (∀ v : Var, v.id < ctx.ap.nextVarId → env3 v = env v) →
        env3.lookupBuf (if hasInCrop then srcView else src0) = some srcFinalBuf →
        env3.lookupBuf (if hasOutSlice then dstSliceView else (if hasOutCrop then dstCropView else dst0)) = some dstFinalBuf →
        EvalStmt ctx.rtEnv env3 st
          (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX
            (if hasOutSlice then dstSliceView else (if hasOutCrop then dstCropView else dst0))
            o.dims (padSym?.map (inputSymForUse ctx.ap)))
          (.ok st') := by
      intro env3 hAg3 hSrc3 hDst3
      apply EvalStmt.copy_ok hSrc3 hDst3
      · cases padSym? with
        | none => exact hLkPad
        | some pv =>
          obtain ⟨pb, hpb, rfl, hpvLt⟩ := hLkPad
          exact ⟨pb, by unfold Env.lookupBuf; rw [hAg3 _ hpvLt]; exact hpb, rfl⟩
      · exact hExecTrans env3 hAg3
    cases hOS : hasOutSlice with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hDstF : dstFinalBuf = dstAfterCropBuf := by simp [dstFinalBuf, hOS]
      simpa [hOS] using hMkCopy env2 hAg2 hSrc2 (by simp [hOS, hDstF, hDst2])
    | true =>
      simp only [↓reduceIte]
      have hEvS2 : evalOptIntExprList ctx.rtEnv.exprFns (fun _ => true) env2 st sinp.outputSlice = .ok (sliceVals, st) := by
        rw [hRtExpr]
        refine (evalOptIntExprList_of_pure_ok_iff hSlSafe.1).mpr ⟨?_, rfl⟩
        rw [evalOptIntExprList_agreeOn ctx.opEnv.exprFns (fun _ => false) {} sinp.outputSlice
          (fun v hv0 => hAg2 v (var_lt_nextVarId_of_okVar ctx.ha (hSlSafe.2.2 v hv0)))]
        exact hEvOS
      have hSrcNeDS : (if hasInCrop then srcView else src0) ≠ dstSliceView := by
        split
        · intro h; simp [srcView, dstSliceView] at h
        · intro h; have : src0.id = ctx.ap.nextVarId + 2 := congrArg Var.id h; omega
      have hDstF : dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals := by simp [dstFinalBuf, hOS]
      apply EvalStmt.sliceBuffer hDst2 hEvS2
      simpa [hOS] using hMkCopy (env2.set dstSliceView (.buf (dstAfterCropBuf.sliceBuffer sliceVals)))
        (fun v hvLt => by rw [env_set_fresh_eq (bound := ctx.ap.nextVarId) (by simp [dstSliceView]) hvLt]; exact hAg2 v hvLt)
        (by unfold Env.lookupBuf; rw [Env.set_ne env2 _ hSrcNeDS]; exact hSrc2)
        (by simp [hOS, hDstF, Env.lookupBuf, Env.set, RuntimeVal.asBuf?])
  have hBuildS2 : ∀ (env1 : Env),
      (∀ v : Var, v.id < ctx.ap.nextVarId → env1 v = env v) →
      env1.lookupBuf (if hasInCrop then srcView else src0) = some srcFinalBuf →
      EvalStmt ctx.rtEnv env1 st
        (if hasOutCrop then
          .cropBuffer dstCropView dst0 sinp.outputCrop
            (if hasOutSlice then .sliceBuffer dstSliceView dstCropView sinp.outputSlice
              (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstSliceView o.dims (padSym?.map (inputSymForUse ctx.ap)))
             else .copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstCropView o.dims (padSym?.map (inputSymForUse ctx.ap)))
         else
          if hasOutSlice then .sliceBuffer dstSliceView dst0 sinp.outputSlice
            (.copyStmt copyOp (if hasInCrop then srcView else src0) srcX dstSliceView o.dims (padSym?.map (inputSymForUse ctx.ap)))
          else .copyStmt copyOp (if hasInCrop then srcView else src0) srcX dst0 o.dims (padSym?.map (inputSymForUse ctx.ap)))
        (.ok st') := by
    intro env1 hAg1 hSrc1
    cases hOC : hasOutCrop with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hDAC : dstAfterCropBuf = dstBuf0 := by simp [dstAfterCropBuf, hOC]
      simpa [hOC] using hBuildS1 env1 hAg1 hSrc1 (by simp [hOC, hDAC]; unfold Env.lookupBuf; rw [hAg1 dst0 hDstLt]; exact hLkDst)
    | true =>
      simp only [↓reduceIte]
      have hEvC1 : evalOptIntervalList ctx.rtEnv.exprFns (fun _ => true) env1 st sinp.outputCrop = .ok (outCropBox, st) := by
        rw [hRtExpr]
        refine (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hOCSafe)).mpr ⟨?_, rfl⟩
        rw [evalPureBox_agreeOn_scope hOCSafe (fun v hv0 => hAg1 v (var_lt_nextVarId_of_okVar ctx.ha hv0))]
        exact hEvOC
      have hLkD1 : env1.lookupBuf dst0 = some dstBuf0 := by
        unfold Env.lookupBuf; rw [hAg1 dst0 hDstLt]; exact hLkDst
      have hSrcNeDC : (if hasInCrop then srcView else src0) ≠ dstCropView := by
        split
        · intro h; simp [srcView, dstCropView] at h
        · intro h; have : src0.id = ctx.ap.nextVarId + 1 := congrArg Var.id h; omega
      have hDAC : dstAfterCropBuf = dstBuf0.cropBuffer outCropBox := by simp [dstAfterCropBuf, hOC]
      apply EvalStmt.cropBuffer hLkD1 hEvC1
      simpa [hOC] using hBuildS1 (env1.set dstCropView (.buf (dstBuf0.cropBuffer outCropBox)))
        (fun v hvLt => by rw [env_set_fresh_eq (bound := ctx.ap.nextVarId) (by simp [dstCropView]) hvLt]; exact hAg1 v hvLt)
        (by unfold Env.lookupBuf; rw [Env.set_ne env1 _ hSrcNeDC]; exact hSrc1)
        (by simp [hOC, hDAC, Env.lookupBuf, Env.set, RuntimeVal.asBuf?])
  cases hIC : hasInCrop with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hSF : srcFinalBuf = srcBuf0 := by simp [srcFinalBuf, hIC]
    have hRes := hBuildS2 env (fun _ _ => rfl) (by simp [hIC, hSF, hLkSrc])
    cases hOC : hasOutCrop <;> cases hOS : hasOutSlice <;>
      simp only [hIC, hOC, hOS, Bool.false_eq_true, ↓reduceIte] at hRes ⊢ <;> exact hRes
  | true =>
    simp only [↓reduceIte]
    have hEvIC' : evalOptIntervalList ctx.rtEnv.exprFns (fun _ => true) env st sinp.inputCrop = .ok (inCropBox, st) := by
      rw [hRtExpr]
      exact (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hICSafe)).mpr ⟨hEvIC, rfl⟩
    have hSF : srcFinalBuf = srcBuf0.cropBuffer inCropBox := by simp [srcFinalBuf, hIC]
    apply EvalStmt.cropBuffer hLkSrc hEvIC'
    have hRes := hBuildS2 (env.set srcView (.buf (srcBuf0.cropBuffer inCropBox)))
      (fun v hvLt => env_set_fresh_eq (bound := ctx.ap.nextVarId) (Nat.le_refl _) hvLt)
      (by simp [hIC, hSF, Env.lookupBuf, Env.set, RuntimeVal.asBuf?])
    cases hOC : hasOutCrop <;> cases hOS : hasOutSlice <;>
      simp only [hIC, hOC, hOS, Bool.false_eq_true, ↓reduceIte] at hRes ⊢ <;> exact hRes

/-- Helper: `cropBuffer` properties for copy-edge source buffer `srcBuf0` when `edgeInputCropImplied = false`. -/
theorem srcBuf_cropBuffer_props {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {bd : BufferExpr} (hfbd : ctx.spec.findBuffer? o.buffer = some bd)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    (hNotImp : edgeInputCropImplied o bd.dims.length sinp.orig = false)
    {bs : BufferExpr} {srcBuf0 : BufferVal}
    (hfbs : ctx.spec.findBuffer? sinp.orig.buffer = some bs)
    (hSrcRk : srcBuf0.rank = bs.dims.length)
    (hSrcCls :
      (∃ k : Nat, ctx.spec.inputs[k]? = some sinp.orig.buffer ∧ ctx.inBufs[k]? = some srcBuf0) ∨
      (∃ cb : ConstBuffer, bs.constant = some cb ∧ srcBuf0 = BufferVal.ofConst cb) ∨
      (IsInternalBuf ctx.spec bs ∧ ∃ info, live bs.sym = some info ∧ srcBuf0 = info.fullBuf))
    {icBox : List (Option Int × Option Int)}
    (hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok icBox) :
    icBox.length ≤ srcBuf0.rank ∧
    (∀ (d : Nat) (lo? hi? : Option Int), icBox[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (srcBuf0.dim d).stride ≠ 0) ∧
    (∀ x, (srcBuf0.cropBuffer icBox).ContainsCoord x ↔ srcBuf0.ContainsCoord x ∧ MathBuf.CoordInOptBox icBox x) ∧
    (∀ x, (srcBuf0.cropBuffer icBox).ContainsCoord x →
      (srcBuf0.cropBuffer icBox).backing = srcBuf0.backing ∧
      ∀ h : Heap, h.readBuf (srcBuf0.cropBuffer icBox) x = h.readBuf srcBuf0 x) := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, _, hLenIC, _, _, _, _, _, _, _, _, hEqC⟩ :=
    (ctx.ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  have hSinpMemOrig : sinp.orig ∈ sf.orig.inputs := hOrigK ▸ List.getElem_mem hkO
  have hbsMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  have hICLen : icBox.length ≤ srcBuf0.rank := by
    have h1 := (evalPureBox_getElem?_ok hEvIC).1
    obtain ⟨bs', hfbs', _, _, _, hICLe, _⟩ := hv.funcs_inputs_valid sf.orig hfMem sinp.orig hSinpMemOrig
    rw [hfbs, Option.some.injEq] at hfbs'; subst bs'
    rw [← hOrigK] at hLenIC; omega
  have hICStr : ∀ (d : Nat) (lo? hi? : Option Int), icBox[d]? = some (lo?, hi?) →
      (lo?.isSome || hi?.isSome) = true → (srcBuf0.dim d).stride ≠ 0 := by
    intro d lo? hi? hd hCon
    rcases hSrcCls with ⟨kIn, hkIn, _⟩ | ⟨cb, hcb, rfl⟩ | ⟨_, info, hLv, rfl⟩
    · have hImp := (hv.copy_inCrop_valid sf.orig hfMem copyOp isPadded hk o bd ho hfbd sinp.orig hSinpMemOrig).1
        (List.mem_of_getElem? hkIn)
      rw [hImp] at hNotImp; simp at hNotImp
    · rcases (hv.copy_inCrop_valid sf.orig hfMem copyOp isPadded hk o bd ho hfbd sinp.orig hSinpMemOrig).2 bs cb hfbs hcb with hImp | hStrCb
      · rw [hImp] at hNotImp; simp at hNotImp
      · have hdLt : d < sinp.inputCrop.length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := (evalPureBox_getElem?_ok hEvIC).1; omega
        have hdOrig : d < sinp.orig.inputCrop.length := by rw [hOrigK]; omega
        rcases hStrCb d sinp.orig.inputCrop[d] (List.getElem?_eq_getElem hdOrig) with hU | hNe0
        · have hEqD := (hEqC.1 ctx.hSan).2.2.2.1 d sinp.inputCrop[d] sinp.orig.inputCrop[d]
            (List.getElem?_eq_getElem hdLt) (by rw [← hOrigK]; exact List.getElem?_eq_getElem hdOrig)
          simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
          have hMinN : sinp.inputCrop[d].min = none := by
            have h1 := hEqD.1; rw [hU.1] at h1; cases hm : sinp.inputCrop[d].min <;> simp_all
          have hMaxN : sinp.inputCrop[d].max = none := by
            have h2 := hEqD.2.1; rw [hU.2] at h2; cases hM : sinp.inputCrop[d].max <;> simp_all
          obtain ⟨oi, hGetO, hEvO⟩ := (evalPureBox_getElem?_ok hEvIC).2 d sinp.inputCrop[d] (List.getElem?_eq_getElem hdLt)
          rw [hd, Option.some.injEq] at hGetO; subst oi
          simp [evalPureInterval, hMinN, hMaxN, bind, Except.bind] at hEvO
          rcases hEvO with ⟨rfl, rfl⟩; simp at hCon
        · exact hNe0
    · have hLP := hInv.hLiveProps bs info (hbsMem.2 ▸ hfbs) hLv
      have hdLt : d < info.fullBuf.dims.length := by
        have := (List.getElem?_eq_some_iff.mp hd).1; unfold BufferVal.rank at hICLen; omega
      unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt]
      exact hLP.2.2.2.2.2.1 _ (List.getElem_mem hdLt)
  obtain ⟨hCont, hBk⟩ := cropBuffer_containsCoord_and_backing hICLen hICStr
  exact ⟨hICLen, hICStr, hCont, fun x hx => ⟨hBk x hx, fun h => cropBuffer_readBuf_eq h hICLen hICStr hx⟩⟩

/-- Helper: evaluate a pure `List (Option Expr)` whenever every `some e` evaluates to an `Int`. -/
theorem evalOptIntExprList_of_all_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : List (Option Expr)},
      isPureExprOptList xs = true →
      (∀ s? ∈ xs, ∀ e, s? = some e → ∃ v : Int, evalPureInt fnEnv ρ e = .ok v) →
      ∃ vs : List (Option Int), evalOptIntExprList fnEnv (fun _ => false) ρ {} xs = .ok (vs, {})
  | [], _, _ => ⟨[], by simp [evalOptIntExprList]⟩
  | none :: rest, hp, hall => by
    simp only [isPureExprOptList] at hp
    obtain ⟨vr, hvr⟩ := evalOptIntExprList_of_all_ok hp (fun x hx => hall x (List.mem_cons_of_mem _ hx))
    exact ⟨none :: vr, by simp [evalOptIntExprList, hvr, bind, Except.bind]⟩
  | some e :: rest, hp, hall => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    obtain ⟨v, hv'⟩ := hall (some e) List.mem_cons_self e rfl
    obtain ⟨vr, hvr⟩ := evalOptIntExprList_of_all_ok hp.2 (fun x hx => hall x (List.mem_cons_of_mem _ hx))
    have heR := evalExpr_of_evalPureInt (td := fun _ => false) (st := {}) hp.1 hv'
    exact ⟨some v :: vr, by simp [evalOptIntExprList, heR, hvr, bind, Except.bind]⟩

/-- Single copy-edge soundness (heap-framed on `[dstBuf0]`):
    relates `curSt` → `curSt'` when `curSt` agrees with `st` outside `dstBuf0`. -/
theorem emitCopyEdge_step_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st curSt curSt' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {padSym? : Option Var}
    (hPadSpec : match padSym? with
      | none => isPadded = false
      | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer)
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hObR : ctx.ap.scopeBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR)
    (hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c)
    (hDstProps :
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
        dstBuf0.rank = ob0.rank ∧
        (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
        (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
        NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
        (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
      (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
        live b.sym = some info ∧ dstBuf0 = info.curBuf))
    (hCurFrame :
      curSt.sems = st.sems ∧ curSt.trace = st.trace ∧ curSt.nextTraceToken = st.nextTraceToken ∧
      curSt.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
      ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
        ∃ a_c, curSt.heap.get? dstId = some a_c ∧
          a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
          ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key)
    (hEval : EvalStmt ctx.rtEnv env curSt (emitCopyEdge ctx.ap copyOp o sinp padSym?) (.ok curSt')) :
    curSt'.sems = st.sems ∧ curSt'.trace = st.trace ∧ curSt'.nextTraceToken = st.nextTraceToken ∧
    curSt'.heap.allocs.length = st.heap.allocs.length ∧
    Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt'.heap ∧
    (∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
      ∃ a₁, curSt'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key) ∧
    ∀ (srcMB : MathBuf) (padMB? : Option MathBuf),
      ctx.valMap sinp.orig.buffer = some srcMB →
      (match padSym? with
       | none => padMB? = none
       | some pv => ∃ pm, ctx.valMap pv = some pm ∧ padMB? = some pm) →
      ∀ c : Coord, dstBuf0.ContainsCoord c →
        let ev := evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c
        (match padSym? with
         | some _ => curSt'.heap.readBuf dstBuf0 c = ev
         | none =>
           (∀ v, ev = some v → curSt'.heap.readBuf dstBuf0 c = some v) ∧
           (ev = none → curSt'.heap.readBuf dstBuf0 c = curSt.heap.readBuf dstBuf0 c) ∧
           (o.buffer ∈ ctx.spec.outputs →
             ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
               match sliceE? with
               | none => true
               | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true →
             (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with
              | .ok box => MathBuf.coordInOptBox box c
              | .error _ => false) = true →
             edgeInputCropImplied o dstBuf0.rank sinp.toFuncInput = true →
             ev.isSome = true)) := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, hLenB, hLenIC, hLenOC, hLenOS, hSlShape, hICSafe, hOCSafe, hSlSafe, hBSafe, _, hEqC⟩ :=
    (ctx.ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  obtain ⟨hICEq, hOCEq, _, _, hpOrigOS, hpOrigOC⟩ := hEqC.1 ctx.hSan
  have hSinpMemOrig : sinp.orig ∈ sf.orig.inputs := hOrigK ▸ List.getElem_mem hkO
  obtain ⟨bd, hfbd, hDimsNd, _, hDimsLe, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hDstRankEq : dstBuf0.rank = bd.dims.length := by
    rcases hDstProps with ⟨j, ob0, hj, hob0, hRk, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
    · obtain ⟨_, _, _, hCOut⟩ := ctx.hExt.2.2.2.2.2.2.2.2.2.2.2
      rw [hRk]; exact (hCOut j o.buffer bd ob0 hj hfbd hob0).1
    · rw [hfbd, Option.some.injEq] at hfb; subst b
      exact (hInv.hLiveProps bd info (hbdMem.2 ▸ hfbd) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  -- Lookup `srcBuf0` and optional `padBuf?` via `lookupCopyBuf`!
  obtain ⟨bs, srcBuf0, hfbs, hLkSrc, hSrcRk, hSrcCM, hSrcLive, hSrcCls⟩ :=
    hInv.lookupCopyBuf hLiveComp hsf hComp hSinpMemOrig
  have hbsMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  have hPadLookup : ∃ padBuf? : Option BufferVal,
      (match padSym? with
       | none => padBuf? = none
       | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
           (inputSymForUse ctx.ap pv).id < ctx.ap.nextVarId ∧
           ∃ (bp : BufferExpr), ctx.spec.findBuffer? pv = some bp ∧ pb.rank = bp.dims.length ∧
             CoordMapInRange pb ∧
             ((∃ k : Nat, ctx.spec.inputs[k]? = some pv ∧ ctx.inBufs[k]? = some pb) ∨
              (∃ cb : ConstBuffer, bp.constant = some cb ∧ pb = BufferVal.ofConst cb) ∨
              (IsInternalBuf ctx.spec bp ∧ ∃ info, live bp.sym = some info ∧ pb = info.fullBuf))) := by
    cases padSym? with
    | none => exact ⟨none, rfl⟩
    | some pv =>
      obtain ⟨hIsPad, padInp, hInpsEq, rfl⟩ := hPadSpec
      have hPadMemS : padInp ∈ sf.inputs := by simp [hInpsEq]
      have hPadMemO : padInp.orig ∈ sf.orig.inputs := by
        have hL := (ctx.ha.sanFuncs_props sf hsf).2.1
        have h1Lt : 1 < sf.inputs.length := by simp [hInpsEq]
        have h1O : 1 < sf.orig.inputs.length := by omega
        have hEq1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp sf.orig.inputs[1]
          (by simp [hInpsEq]) (List.getElem?_eq_getElem h1O)).1
        exact hEq1 ▸ List.getElem_mem h1O
      obtain ⟨bp, pb, hfbp, hLkP, hPRk, hPCM, _, hPCls⟩ := hInv.lookupCopyBuf hLiveComp hsf hComp hPadMemO
      have hbpMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
      have hPLt : (inputSymForUse ctx.ap padInp.orig.buffer).id < ctx.ap.nextVarId := by
        rw [← hbpMem.2]; exact inputSymForUse_lt_nextVarId ctx.ha hbpMem.1
      exact ⟨some pb, pb, hLkP, rfl, hPLt, bp, hfbp, hPRk, hPCM, hPCls⟩
  obtain ⟨padBuf?, hPadInfo⟩ := hPadLookup
  have hLkPadSimple : match (generalizing := false) padSym? with
      | none => padBuf? = none
      | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
          (inputSymForUse ctx.ap pv).id < ctx.ap.nextVarId := by
    cases padSym? with
    | none => exact hPadInfo
    | some pv => obtain ⟨pb, h1, h2, h3, _⟩ := hPadInfo; exact ⟨pb, h1, h2, h3⟩
  -- Peel `emitCopyEdge` wrappers using `emitCopyEdge_inv`!
  obtain ⟨inCropBox?, outCropBox, sliceVals, srcFinalBuf, dstAfterCropBuf, dstFinalBuf,
    hICSpec, hEvOC, hOCSpec, hEvOS, hOSSpec, hExec⟩ :=
    emitCopyEdge_inv hsf hk ho hsinp hLkSrc hLkDst hLkPadSimple hEval
  -- Disjointness: neither `srcBuf0` nor `padBuf?` aliases `dstBuf0` (by DAG acyclicity & `hExt` / `hLiveDisj`)!
  have hBufDisj : ∀ (inp' : FuncInput) (bv : BufferVal) (b' : BufferExpr),
      inp' ∈ sf.orig.inputs → ctx.spec.findBuffer? inp'.buffer = some b' →
      ((∃ k : Nat, ctx.spec.inputs[k]? = some inp'.buffer ∧ ctx.inBufs[k]? = some bv) ∨
       (∃ cb : ConstBuffer, b'.constant = some cb ∧ bv = BufferVal.ofConst cb) ∨
       (IsInternalBuf ctx.spec b' ∧ ∃ info, live b'.sym = some info ∧ bv = info.fullBuf)) →
      ∀ dstId, dstBuf0.backing = .alloc dstId → bv.backing ≠ .alloc dstId := by
    intro inp' bv b' hinp' hfb' hCls' dstId hDstBk hSrcBk
    have hbM' := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
    rcases hDstProps with ⟨j, ob0, hj, hob0, _, hBkC, _, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
    · have hOb0Bk : ob0.backing = .alloc dstId :=
        (hBkC.resolve_right (fun hN => by rw [hN] at hDstBk; simp at hDstBk)).symm.trans hDstBk
      rcases hCls' with ⟨k', _, hInK⟩ | ⟨cb, _, rfl⟩ | ⟨_, info', hLv', rfl⟩
      · exact ctx.hExt.2.2.2.2.2.2.2.2.2.1 bv (List.mem_of_getElem? hInK) ob0 (List.mem_of_getElem? hob0) dstId hSrcBk hOb0Bk
      · simp [BufferVal.ofConst] at hSrcBk
      · have hLP' := hInv.hLiveProps b' info' (hbM'.2 ▸ hfb') hLv'
        rw [hLP'.2.2.2.2.1, BufBacking.alloc.injEq] at hSrcBk; subst dstId
        exact (hInv.live_alloc_disj_ext (hbM'.2 ▸ hfb') hLv').2 ob0 (List.mem_of_getElem? hob0) hOb0Bk
    · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
      have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
      have hIdEq : infoD.allocId = dstId := by
        have hEq := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hDstBk; simp at hDstBk)
        rw [hEq, BufBacking.alloc.injEq] at hDstBk; exact hDstBk
      subst dstId
      rcases hCls' with ⟨k', _, hInK⟩ | ⟨cb, _, rfl⟩ | ⟨_, info', hLv', rfl⟩
      · exact (hInv.live_alloc_disj_ext (hbMD.2 ▸ hfbD) hLvD).1 bv (List.mem_of_getElem? hInK) hSrcBk
      · simp [BufferVal.ofConst] at hSrcBk
      · have hLP' := hInv.hLiveProps b' info' (hbM'.2 ▸ hfb') hLv'
        rw [hLP'.2.2.2.2.1, BufBacking.alloc.injEq] at hSrcBk
        have hSymEq : b'.sym = bD.sym := by
          by_contra hne
          exact hInv.hLiveDisj b'.sym bD.sym info' infoD hne hLv' hLvD hSrcBk
        have hProd : ctx.spec.findProducer? inp'.buffer = some sf.orig :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [ho], by rw [← hbMD.2, ← hSymEq, hbM'.2]⟩
        obtain ⟨i₁, i₂, hi₁, hi₂, hlt⟩ := hv.order_dep sf.orig hfMem sf.orig hfMem ⟨inp', hinp', hProd⟩
        rw [hi₁, Option.some.injEq] at hi₂; omega
  -- `srcFinalBuf` backing is either `srcBuf0.backing` or `.none`, so disjoint from `dstBuf0` too!
  have hSrcFinalBkCases : srcFinalBuf.backing = srcBuf0.backing ∨ srcFinalBuf.backing = .none := by
    split at hICSpec
    · obtain ⟨ib, _, _, rfl⟩ := hICSpec; exact cropBuffer_backing_cases srcBuf0 ib
    · exact Or.inl (congrArg BufferVal.backing hICSpec.2)
  have hDstAfterBkCases : dstAfterCropBuf.backing = dstBuf0.backing ∨ dstAfterCropBuf.backing = .none := by
    split at hOCSpec
    · rw [hOCSpec]; exact cropBuffer_backing_cases dstBuf0 outCropBox
    · exact Or.inl (congrArg BufferVal.backing hOCSpec.1)
  have hDstFinalBkCases : dstFinalBuf.backing = dstBuf0.backing ∨ dstFinalBuf.backing = .none := by
    have hSlCases : dstFinalBuf.backing = dstAfterCropBuf.backing ∨ dstFinalBuf.backing = .none := by
      split at hOSSpec
      · rw [hOSSpec]
        have hSLen : sliceVals.length ≤ dstAfterCropBuf.rank := by
          have h1 := (evalOptIntExprList_getElem_iff hSlSafe.1).mp hEvOS |>.1
          have h2 : dstAfterCropBuf.rank = dstBuf0.rank := by
            split at hOCSpec
            · rw [hOCSpec]; exact cropBuffer_rank dstBuf0 outCropBox
            · rw [hOCSpec.1]
          have h3 := (hInOutValid sinp.orig hSinpMemOrig).2.1
          rw [← hOrigK] at hLenOS; omega
        have hCMAC : CoordMapInRange dstAfterCropBuf := by
          have hCM0 : CoordMapInRange dstBuf0 := by
            rcases hDstProps with ⟨_, _, _, _, _, _, _, _, hCM, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
            · exact hCM
            · exact (hInv.hLiveProps b info (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          split at hOCSpec
          · rw [hOCSpec]; exact coordMapInRange_cropBuffer hCM0 outCropBox
          · rw [hOCSpec.1]; exact hCM0
        have hB := (sliceBuffer_props hSLen hCMAC).2.2.1
        split at hB <;> [exact Or.inl hB; exact Or.inr hB]
      · exact Or.inl (congrArg BufferVal.backing hOSSpec.1)
    rcases hSlCases with h1 | h2
    · rcases hDstAfterBkCases with h3 | h4
      · exact Or.inl (h1.trans h3)
      · exact Or.inr (h1.trans h4)
    · exact Or.inr h2
  -- Purity of `srcX`!
  have hPureSrcX : isPureExprList (sinp.bounds.map fun iv => iv.min.getD (.const 0)) = true := by
    have hPts := ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
    have hAux : ∀ bs : BoxExpr, (∀ iv ∈ bs, ∃ e, iv.min = some e ∧ isPureExpr e = true) →
        isPureExprList (bs.map fun iv => iv.min.getD (.const 0)) = true := by
      intro bs; induction bs with
      | nil => intro _; rfl
      | cons iv br ih =>
        intro hp; obtain ⟨e, hm, hpe⟩ := hp iv List.mem_cons_self
        simp only [List.map_cons, hm, Option.getD_some, isPureExprList, Bool.and_eq_true]
        exact ⟨hpe, ih (fun x hx => hp x (List.mem_cons_of_mem _ hx))⟩
    exact hAux sinp.bounds (fun iv hiv => by obtain ⟨e, hm, _, _⟩ := hPts iv hiv; exact ⟨e, hm, ((hBSafe iv hiv).1 e hm).1⟩)
  -- Apply `execCopyStmt_sound`!
  obtain ⟨hSems', hTrace', hTok', hLen', hSO', hWriteDetail⟩ := execCopyStmt_sound hPureSrcX hExec
  -- Lift `SameOutside` from `dstFinalBuf` to `dstBuf0`!
  have hSO_dst0 : Heap.SameOutside (dstBuf0.allocId?.toList) curSt.heap curSt'.heap := by
    intro id a hNot hget
    apply hSO' id a _ hget
    intro hm
    apply hNot
    rcases hDstFinalBkCases with hEq | hNone
    · simpa [BufferVal.allocId?, hEq] using hm
    · simp [BufferVal.allocId?, BufBacking.allocId?, hNone] at hm
  have hSO_fromSt : Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt'.heap :=
    Heap.sameOutside_trans hCurFrame.2.2.2.2.1 hSO_dst0
  -- Useful properties of `dstBuf0`, `dstAfterCropBuf`, `dstFinalBuf`!
  have hDstNb : NonBroadcast dstBuf0 := by
    rcases hDstProps with ⟨_, _, _, _, _, _, _, hNb, _, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
    · exact hNb
    · exact (hInv.hLiveProps b info (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have hDstCM : CoordMapInRange dstBuf0 := by
    rcases hDstProps with ⟨_, _, _, _, _, _, _, _, hCM, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
    · exact hCM
    · exact (hInv.hLiveProps b info (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have hDstInj : ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ → InjectiveStorage dstBuf0 a₀.dims := by
    intro dstId a₀ hBk hG
    rcases hDstProps with ⟨j, ob0, hj, hob0, _, hBkC, _, _, _, hInj⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
    · have hOb0Bk : ob0.backing = .alloc dstId :=
        (hBkC.resolve_right (fun hN => by rw [hN] at hBk; simp at hBk)).symm.trans hBk
      have hL0 := ctx.hExt.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) dstId hOb0Bk
      cases hg0 : ctx.st₀.heap.get? dstId with
      | none => simp [Heap.isLive, hg0] at hL0
      | some aInit =>
        obtain ⟨aSt, hgSt, hD, _⟩ := hInv.hFrame.2 ob0 dstId aInit (List.mem_of_getElem? hob0) hOb0Bk hg0
        rw [hgSt, Option.some.injEq] at hG; subst aSt
        rw [hD]; exact hInj dstId aInit hOb0Bk hg0
    · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      have hLP := hInv.hLiveProps b info (hbM.2 ▸ hfb) hLv
      have hIdEq : info.allocId = dstId := by
        have hEq := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hBk; simp at hBk)
        rw [hEq, BufBacking.alloc.injEq] at hBk; exact hBk
      subst dstId
      obtain ⟨aSt, hgSt, _, hD, _⟩ := hLP.2.2.1
      rw [hgSt, Option.some.injEq] at hG; subst aSt
      rw [hD]; exact hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  -- Properties of `dstAfterCropBuf`!
  have hOCLen : outCropBox.length ≤ dstBuf0.rank := by
    have h1 := (evalPureBox_getElem?_ok hEvOC).1
    have h2 := (hInOutValid sinp.orig hSinpMemOrig).1
    rw [← hOrigK] at hLenOC; omega
  have hDACProps :
      dstAfterCropBuf.rank = dstBuf0.rank ∧
      NonBroadcast dstAfterCropBuf ∧
      CoordMapInRange dstAfterCropBuf ∧
      (∀ c, dstAfterCropBuf.ContainsCoord c ↔ dstBuf0.ContainsCoord c ∧ MathBuf.CoordInOptBox outCropBox c) ∧
      (∀ c, dstAfterCropBuf.ContainsCoord c →
        dstAfterCropBuf.backing = dstBuf0.backing ∧ dstAfterCropBuf.toAllocCoord c = dstBuf0.toAllocCoord c) ∧
      (∀ allocDims, InjectiveStorage dstBuf0 allocDims → InjectiveStorage dstAfterCropBuf allocDims) := by
    split at hOCSpec
    · rw [hOCSpec]
      have hNbC := cropBuffer_nonBroadcast hDstNb outCropBox
      have hCMC := coordMapInRange_cropBuffer hDstCM outCropBox
      obtain ⟨hContC, hBkC⟩ := cropBuffer_containsCoord_and_backing hOCLen (fun d _ _ hgd _ => by
        by_cases hd : d < dstBuf0.dims.length
        · unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hDstNb _ (List.getElem_mem hd)
        · have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega)
      refine ⟨cropBuffer_rank dstBuf0 outCropBox, hNbC, hCMC, hContC,
        fun c hc => ⟨hBkC c hc, by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]⟩,
        fun allocDims hInj => injectiveStorage_cropBuffer hInj hDstNb outCropBox hOCLen⟩
    · rcases hOCSpec with ⟨rfl, hAllC⟩
      exact ⟨rfl, hDstNb, hDstCM, fun c => by simp [hAllC c], fun _ _ => ⟨rfl, rfl⟩, fun _ h => h⟩
  obtain ⟨hDACRk, hDACNb, hDACCM, hDACCont, hDACMap, hDACInj⟩ := hDACProps
  -- Properties of `sliceVals` vs `sinp.outputSlice`!
  obtain ⟨hSVLen, hSVGet⟩ := (evalOptIntExprList_getElem_iff hSlSafe.1).mp hEvOS
  have hSVShape : ∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome := by
    intro d
    by_cases hd : d < sinp.outputSlice.length
    · have hdV : d < sliceVals.length := by omega
      have hG := hSVGet d sinp.outputSlice[d] sliceVals[d] (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem hdV)
      rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem hdV]
      cases h1 : sinp.outputSlice[d] with
      | none => rw [h1] at hG; cases h2 : sliceVals[d] with | none => rfl | some _ => rw [h2] at hG; exact False.elim hG
      | some e => rw [h1] at hG; cases h2 : sliceVals[d] with | none => rw [h2] at hG; exact False.elim hG | some _ => rfl
    · simp only [List.getElem?_eq_none (by omega : sinp.outputSlice.length ≤ d),
          List.getElem?_eq_none (by omega : sliceVals.length ≤ d)]; rfl
  have hSVLenLe : sliceVals.length ≤ dstAfterCropBuf.rank := by
    have := (hInOutValid sinp.orig hSinpMemOrig).2.1
    rw [← hOrigK] at hLenOS; omega
  -- Rank bound: `o.dims.length ≤ dstFinalBuf.rank`!
  have hODimsLeFinal : o.dims.length ≤ dstFinalBuf.rank := by
    have hUnsl : ∀ d < o.dims.length, unslicedDim sinp.outputSlice d < dstAfterCropBuf.rank := by
      intro d hd
      have hLenOS' : sinp.outputSlice.length = sinp.orig.outputSlice.length := hOrigK ▸ hLenOS
      have hSlShape' : ∀ idx, (sinp.outputSlice[idx]?.bind id).isSome = (sinp.orig.outputSlice[idx]?.bind id).isSome :=
        fun idx => hOrigK ▸ hSlShape idx
      rw [unslicedDim_eq_of_isSome_eq hLenOS' hSlShape' d]
      rw [hDACRk, hDstRankEq]
      exact (hInOutValid sinp.orig hSinpMemOrig).2.2 d hd
    have hBnd := unslicedDim_bound_rank (by omega : sinp.outputSlice.length ≤ dstAfterCropBuf.rank) hUnsl
    split at hOSSpec
    · rw [hOSSpec, sliceBuffer_rank hSVLenLe]
      rw [← filter_isSome_length_eq sinp.outputSlice sliceVals hSVLen.symm hSVShape]
      exact hBnd
    · rw [hOSSpec.1]; omega
  -- Properties of `dstFinalBuf`!
  have hDFProps :
      NonBroadcast dstFinalBuf ∧
      CoordMapInRange dstFinalBuf ∧
      (∀ dstId, dstFinalBuf.backing = .alloc dstId →
        dstAfterCropBuf.backing = .alloc dstId ∧
        (∀ d v, sliceVals[d]? = some (some v) → (dstAfterCropBuf.dim d).Contains v) ∧
        (∀ c, dstFinalBuf.ContainsCoord c →
          dstFinalBuf.toAllocCoord c = dstAfterCropBuf.toAllocCoord (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals c else c) ∧
          dstAfterCropBuf.ContainsCoord (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals c else c)) ∧
        (∀ allocDims, InjectiveStorage dstAfterCropBuf allocDims → InjectiveStorage dstFinalBuf allocDims)) := by
    split at hOSSpec
    · rename_i hOS
      rw [hOSSpec]
      obtain ⟨hSlCM, hSlNb, hSlBk, hSlMap, hSlCont⟩ := sliceBuffer_props hSVLenLe hDACCM
      refine ⟨hSlNb hDACNb, hSlCM, fun dstId hBkId => ?_⟩
      split at hSlBk
      · rename_i hAllOk
        have hSlDimOk : ∀ d v, sliceVals[d]? = some (some v) → (dstAfterCropBuf.dim d).Contains v := by
          intro d v hdv
          have hdLt : d < sliceVals.length := (List.getElem?_eq_some_iff.mp hdv).1
          have hMem : (some v, d) ∈ sliceVals.zipIdx := by
            rw [List.mem_iff_getElem]; refine ⟨d, by simp [hdLt], ?_⟩
            rw [List.getElem_zipIdx, Nat.zero_add]
            have hEq : sliceVals[d] = some v := Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hdv])
            simp [hEq]
          exact (DimVal.contains_iff _ _).mp (List.all_eq_true.mp hAllOk _ hMem)
        exact ⟨hSlBk.symm.trans hBkId, hSlDimOk,
          fun c hc => ⟨by simp [hOS, hSlMap c], by simp [hOS]; exact (hSlCont c).mp ⟨hc, hSlDimOk⟩⟩,
          fun allocDims hInj => injectiveStorage_sliceBuffer hSVLenLe hDACCM hInj hSlDimOk⟩
      · rw [hSlBk] at hBkId; simp at hBkId
    · rcases hOSSpec with ⟨rfl, hAllN, rfl⟩
      rename_i hOS
      have hOSF : sinp.outputSlice.any Option.isSome = false := Bool.eq_false_iff.mpr hOS
      refine ⟨hDACNb, hDACCM, fun dstId hBkId => ⟨hBkId, fun d v hdv => by
        rw [List.getElem?_replicate] at hdv; split at hdv <;> simp at hdv,
        fun c hc => by simp [hOSF, hc], fun _ h => h⟩⟩
  obtain ⟨hDFNb, hDFCM, hDFAlloc⟩ := hDFProps
  -- Helper: liveness of `dstBuf0` allocation in `st`!
  have hDstAlive : ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ → a₀.alive = true := by
    intro dstId a₀ hBk hG
    rcases hDstProps with ⟨j, ob0, _, hob0, _, hBkC, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
    · have hOb0Bk : ob0.backing = .alloc dstId :=
        (hBkC.resolve_right (fun hN => by rw [hN] at hBk; simp at hBk)).symm.trans hBk
      have hL := ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) hOb0Bk
      simp [Heap.isLive, hG] at hL; exact hL
    · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
      have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
      have hIdEq : infoD.allocId = dstId := by
        have hEq := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hBk; simp at hBk)
        rw [hEq, BufBacking.alloc.injEq] at hBk; exact hBk
      subst dstId
      obtain ⟨a', hg', hal', _⟩ := hLPD.2.2.1
      rw [hg', Option.some.injEq] at hG; subst a'; exact hal'
  -- Helper: when `dstFinalBuf.backing = .alloc dstId`, invoke `hWriteDetail` on `curSt`!
  have hAllocUpdate : ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
      ∃ a₁, curSt'.heap.get? dstId = some a₁ ∧
        a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
        (∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key) ∧
        (dstFinalBuf.backing = .alloc dstId →
          ∀ cF : Coord, dstFinalBuf.ContainsCoord cF →
            let cCanon := canonCoord dstFinalBuf.rank cF
            ∃ cSrc : Coord,
              (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
                (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims cCanon)) = .ok cSrc ∧
              CopyCellPost curSt curSt' srcFinalBuf dstFinalBuf padBuf? cF cCanon cSrc) := by
    intro dstId a₀ hDstBk hGetSt
    obtain ⟨aC, hGetC, hDC, hEC, hSC, hAlC, hUntC⟩ := hCurFrame.2.2.2.2.2 dstId a₀ hDstBk hGetSt
    have hAl0 := hDstAlive dstId a₀ hDstBk hGetSt
    by_cases hDFBk : dstFinalBuf.backing = .alloc dstId
    · obtain ⟨_, _, hDFMap, hDFInj⟩ := hDFAlloc dstId hDFBk
      have hDisjS : srcFinalBuf.backing ≠ .alloc dstId := by
        rcases hSrcFinalBkCases with hEq | hNone
        · rw [hEq]; exact hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls dstId hDstBk
        · rw [hNone]; simp
      have hDisjP : ∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId := by
        intro pb hpb
        cases padSym? with
        | none => rw [hPadInfo] at hpb; simp at hpb
        | some pv =>
          obtain ⟨pb', _, hEqP, _, bp, hfbp, _, _, hPCls⟩ := hPadInfo
          rw [hEqP, Option.some.injEq] at hpb; subst pb'
          obtain ⟨_, padInp, hInpsEq, rfl⟩ := hPadSpec
          have hPadMemO : padInp.orig ∈ sf.orig.inputs := by
            have hL := (ctx.ha.sanFuncs_props sf hsf).2.1
            have h1O : 1 < sf.orig.inputs.length := by simp [hInpsEq] at hL; omega
            have hEq1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp sf.orig.inputs[1]
              (by simp [hInpsEq]) (List.getElem?_eq_getElem h1O)).1
            exact hEq1 ▸ List.getElem_mem h1O
          exact hBufDisj padInp.orig pb bp hPadMemO hfbp hPCls dstId hDstBk
      have hInjDF : InjectiveStorage dstFinalBuf aC.dims := by
        rw [hDC]; exact hDFInj a₀.dims (hDACInj a₀.dims (hDstInj dstId a₀ hDstBk hGetSt))
      obtain ⟨a₁, hGet1, hD1, hE1, hS1, hAl1, hUnt1, hPost1⟩ :=
        hWriteDetail dstId aC hDFBk hGetC (hAlC.trans hAl0) hDFNb hDFCM hInjDF hDisjS hDisjP
      refine ⟨a₁, hGet1, hD1.trans hDC, hE1.trans hEC, hS1.trans hSC, hAl1.trans hAlC, ?_, fun _ => hPost1⟩
      intro key hNotW0
      have hNotWF : ¬ CellInWrittenRegion [dstFinalBuf] dstId aC.dims key := by
        rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩
        simp only [List.mem_singleton] at hbW; subst bW
        obtain ⟨hMapW, hcDACW⟩ := hDFMap cW hcW
        have hCont0W : dstBuf0.ContainsCoord (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cW else cW) :=
          ((hDACCont _).mp hcDACW).1
        have hMap0W := (hDACMap _ hcDACW).2
        have hNE0 : dstBuf0.isEmpty = false := by
          cases hE : dstBuf0.isEmpty with | false => rfl | true =>
          exact False.elim ((isEmpty_iff_no_coord hDstNb).mp hE _ hCont0W)
        apply hNotW0
        exact ⟨dstBuf0, List.mem_cons_self, hDstBk, hNE0, _, hCont0W, by rw [← hDC, ← hMap0W, ← hMapW]; exact hFoldW⟩
      rw [hUnt1 key hNotWF]; exact hUntC key hNotW0
    · -- `dstFinalBuf.backing ≠ .alloc dstId` ⇒ `dstFinalBuf.backing = .none` ⇒ `SameOutside` leaves `dstId` untouched!
      have hDFNone : dstFinalBuf.backing = .none := by
        rcases hDstFinalBkCases with hEq | hN
        · exact absurd (hEq.trans hDstBk) hDFBk
        · exact hN
      have hNotInDF : dstId ∉ dstFinalBuf.allocId?.toList := by
        simp [BufferVal.allocId?, BufBacking.allocId?, hDFNone]
      have hGet1 := hSO' dstId aC hNotInDF hGetC
      exact ⟨aC, hGet1, hDC, hEC, hSC, hAlC, hUntC, fun h => absurd h hDFBk⟩
  -- Helper: when `dstFinalBuf.ContainsCoord cF` is FALSE (or `dstFinalBuf.backing = .none`), `curSt'.heap.readBuf dstBuf0 c = curSt.heap.readBuf dstBuf0 c`!
  have hUnchangedCell : ∀ (c : Coord), dstBuf0.ContainsCoord c →
      (dstFinalBuf.backing = .none ∨
        ¬ (MathBuf.CoordInOptBox outCropBox c ∧
           ∀ d v, sliceVals[d]? = some (some v) → c.getD d 0 = v)) →
      curSt'.heap.readBuf dstBuf0 c = curSt.heap.readBuf dstBuf0 c := by
    intro c hc0 hMiss
    -- Obtain `dstId` backing `dstBuf0` (if `dstBuf0.backing = .none`, both sides are `none`).
    cases hBk0 : dstBuf0.backing with
    | none => simp [Heap.readBuf, hBk0]
    | const cb => simp [Heap.readBuf, hBk0]
    | alloc dstId =>
      have hL0 : st.heap.isLive dstId = true := by
        rcases hDstProps with ⟨_, ob0, _, hob0, _, hBkC, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
        · have hOb0Bk := (hBkC.resolve_right (fun hN => by rw [hN] at hBk0; simp at hBk0)).symm.trans hBk0
          exact ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) hOb0Bk
        · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
          have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
          have hIdEq : infoD.allocId = dstId := by
            have hEq := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hBk0; simp at hBk0)
            rw [hEq, BufBacking.alloc.injEq] at hBk0; exact hBk0
          subst dstId
          obtain ⟨a', hg', hal', _⟩ := hLPD.2.2.1; simp [Heap.isLive, hg', hal']
      cases hGetSt : st.heap.get? dstId with
      | none => simp [Heap.isLive, hGetSt] at hL0
      | some a₀ =>
        obtain ⟨aC, hGetC, hDC, _, _, hAlC, _⟩ := hCurFrame.2.2.2.2.2 dstId a₀ hBk0 hGetSt
        by_cases hDFBk : dstFinalBuf.backing = .alloc dstId
        · rcases hMiss with hN | hNotHit
          · rw [hN] at hDFBk; simp at hDFBk
          · obtain ⟨_, hSlDimOk, hDFMap, hDFInj⟩ := hDFAlloc dstId hDFBk
            have hDisjS : srcFinalBuf.backing ≠ .alloc dstId := by
              rcases hSrcFinalBkCases with hEq | hNone
              · rw [hEq]; exact hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls dstId hBk0
              · rw [hNone]; simp
            have hDisjP : ∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId := by
              intro pb hpb
              cases padSym? with
              | none => rw [hPadInfo] at hpb; simp at hpb
              | some pv =>
                obtain ⟨pb', _, hEqP, _, bp, hfbp, _, _, hPCls⟩ := hPadInfo
                rw [hEqP, Option.some.injEq] at hpb; subst pb'
                obtain ⟨_, padInp, hInpsEq, rfl⟩ := hPadSpec
                have hPadMemO : padInp.orig ∈ sf.orig.inputs := by
                  have hL := (ctx.ha.sanFuncs_props sf hsf).2.1
                  have h1O : 1 < sf.orig.inputs.length := by simp [hInpsEq] at hL; omega
                  have hEq1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp sf.orig.inputs[1]
                    (by simp [hInpsEq]) (List.getElem?_eq_getElem h1O)).1
                  exact hEq1 ▸ List.getElem_mem h1O
                exact hBufDisj padInp.orig pb bp hPadMemO hfbp hPCls dstId hBk0
            have hInjDF : InjectiveStorage dstFinalBuf aC.dims := by
              rw [hDC]; exact hDFInj a₀.dims (hDACInj a₀.dims (hDstInj dstId a₀ hBk0 hGetSt))
            obtain ⟨a₁, hGet1, hD1, _, _, hAl1, hUnt1, _⟩ :=
              hWriteDetail dstId aC hDFBk hGetC (hAlC.trans (hDstAlive dstId a₀ hBk0 hGetSt)) hDFNb hDFCM hInjDF hDisjS hDisjP
            have hNotW : ¬ CellInWrittenRegion [dstFinalBuf] dstId aC.dims (foldCoord aC.dims (dstBuf0.toAllocCoord c)) := by
              rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩
              simp only [List.mem_singleton] at hbW; subst bW
              obtain ⟨hMapW, hcDACW⟩ := hDFMap cW hcW
              set cFullW := if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cW else cW
              have hCont0W : dstBuf0.ContainsCoord cFullW := ((hDACCont cFullW).mp hcDACW).1
              have hMap0W := (hDACMap cFullW hcDACW).2
              rw [hMapW, hMap0W, hDC] at hFoldW
              have hEqC := hDstInj dstId a₀ hBk0 hGetSt cFullW c hCont0W hc0 hFoldW
              apply hNotHit
              constructor
              · have hOCW := ((hDACCont cFullW).mp hcDACW).2
                intro d lo? hi? hd
                have hdLt : d < dstBuf0.rank := by have := (List.getElem?_eq_some_iff.mp hd).1; omega
                rw [← hEqC d hdLt]; exact hOCW d lo? hi? hd
              · intro d v hdv
                have hdLt : d < dstBuf0.rank := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
                rw [← hEqC d hdLt]
                by_cases hOS : sinp.outputSlice.any Option.isSome = true
                · simp only [cFullW, hOS, ↓reduceIte]
                  exact insertSlicedCoords_getD_some sliceVals cW d v hdv
                · have hOSF : sinp.outputSlice.any Option.isSome = false := Bool.eq_false_iff.mpr hOS
                  simp only [hOSF, Bool.false_eq_true, ↓reduceIte] at hOSSpec
                  rw [hOSSpec.2.2, List.getElem?_replicate] at hdv; split at hdv <;> simp at hdv
            unfold Heap.readBuf
            rw [(containsCoord_iff dstBuf0 c).mpr hc0, hBk0]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGet1, hGetC, hAl1]
            cases aC.alive with
            | false => rfl
            | true => simp only [Alloc.read, hD1]; exact hUnt1 _ hNotW
        · have hDFNone : dstFinalBuf.backing = .none := by
            rcases hDstFinalBkCases with hEq | hN
            · exact absurd (hEq.trans hBk0) hDFBk
            · exact hN
          have hGet1 := hSO' dstId aC (by simp [BufferVal.allocId?, BufBacking.allocId?, hDFNone]) hGetC
          unfold Heap.readBuf
          rw [(containsCoord_iff dstBuf0 c).mpr hc0, hBk0]
          simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGet1, hGetC]
  -- Assemble the final conjunction!
  refine ⟨hSems'.trans hCurFrame.1, hTrace'.trans hCurFrame.2.1, hTok'.trans hCurFrame.2.2.1,
    hLen'.trans hCurFrame.2.2.2.1, hSO_fromSt,
    fun dstId a₀ hBk hG => let ⟨a₁, h1, h2, h3, h4, h5, h6, _⟩ := hAllocUpdate dstId a₀ hBk hG; ⟨a₁, h1, h2, h3, h4, h5, h6⟩,
    ?_⟩
  -- Prove the cell postcondition on every `c` with `dstBuf0.ContainsCoord c`!
  intro srcMB padMB? hSrcVM hPadVM c hc0
  have hDstRankMatch : ((ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length)).getD 0 = dstBuf0.rank := by
    rw [ctx.ha.spec_eq, hfbd, hDstRankEq]; rfl
  -- Bridge `evalCopyInputAt` from `rootEnv`/`sinp.orig` to `env`/`sinp.toFuncInput` via `evalCopyInputAt_san_eq`!
  have hEvSanEq : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c =
      evalCopyInputAt ctx.opEnv.exprFns env o sinp.toFuncInput srcMB padMB? c :=
    (evalCopyInputAt_san_eq ctx.ha ctx.hSan hInv.hAg0 hsf hk hsinp (by simp [ho]) ⟨sliceVals, hEvOS⟩ srcMB padMB? c).symm
  -- Helper: `sliceOk` boolean iff `∀ d v, sliceVals[d]? = some (some v) → c.getD d 0 = v`!
  have hSliceOkIff :
      ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
        match sliceE? with
        | none => true
        | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true ↔
      ∀ d v, sliceVals[d]? = some (some v) → c.getD d 0 = v := by
    rw [List.all_eq_true]
    constructor
    · intro hall d v hdv
      have hdV : d < sliceVals.length := (List.getElem?_eq_some_iff.mp hdv).1
      have hdS : d < sinp.outputSlice.length := by omega
      have hG := hSVGet d sinp.outputSlice[d] (some v) (List.getElem?_eq_getElem hdS) hdv
      cases h1 : sinp.outputSlice[d] with
      | none => rw [h1] at hG; exact False.elim hG
      | some e =>
        rw [h1] at hG; dsimp only at hG
        have hMem : (some e, d) ∈ sinp.outputSlice.zipIdx := by
          rw [List.mem_iff_getElem]; refine ⟨d, by simp [hdS], ?_⟩
          rw [List.getElem_zipIdx, Nat.zero_add, h1]
        have hT := hall _ hMem
        dsimp only at hT; rw [hG] at hT; exact beq_iff_eq.mp hT
    · intro hMatch p hp
      rcases p with ⟨sliceE?, d⟩
      obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
      have hidxS : idx < sinp.outputSlice.length := by simpa using hidx
      rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp
      rcases hgp with ⟨hE, rfl⟩
      cases sliceE? with
      | none => rfl
      | some e =>
        have hdV : idx < sliceVals.length := by omega
        have hG := hSVGet idx (some e) sliceVals[idx] (by rw [List.getElem?_eq_getElem hidxS, hE]) (List.getElem?_eq_getElem hdV)
        cases h2 : sliceVals[idx] with
        | none => rw [h2] at hG; exact False.elim hG
        | some v =>
          rw [h2] at hG; dsimp only at hG ⊢
          rw [hG]; exact beq_iff_eq.mpr (hMatch idx v (by rw [List.getElem?_eq_getElem hdV, h2]))
  -- Check whether `c` hits `outCropBox` AND `sliceVals`!
  by_cases hHitDst : MathBuf.CoordInOptBox outCropBox c ∧ ∀ d v, sliceVals[d]? = some (some v) → c.getD d 0 = v
  · rcases hHitDst with ⟨hcOC, hcSl⟩
    have hSlTrue : ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
        match sliceE? with
        | none => true
        | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true :=
      hSliceOkIff.mpr hcSl
    have hOCTrue : MathBuf.coordInOptBox outCropBox c = true := (coordInOptBox_iff outCropBox c).mpr hcOC
    -- `dstAfterCropBuf.ContainsCoord c`, and `dstBuf0` has an active allocation `dstId`!
    have hcDAC : dstAfterCropBuf.ContainsCoord c := (hDACCont c).mpr ⟨hc0, hcOC⟩
    have hDstBkAlloc : ∃ dstId a₀, dstBuf0.backing = .alloc dstId ∧ st.heap.get? dstId = some a₀ := by
      have hNE0 : dstBuf0.isEmpty = false := by
        cases hE : dstBuf0.isEmpty with | false => rfl | true =>
        exact False.elim ((isEmpty_iff_no_coord hDstNb).mp hE c hc0)
      rcases hDstProps with ⟨_, ob0, _, hob0, _, _, hContP, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
      · obtain ⟨hBkEq, hcOb0, _⟩ := hContP c hc0
        have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
        have hNEOb0 : ob0.isEmpty = false := by
          cases hE : ob0.isEmpty with | false => rfl | true =>
          exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE c hcOb0)
        obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hNEOb0
        have hLive := ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) hId0
        cases hG : st.heap.get? id0 with
        | none => simp [Heap.isLive, hG] at hLive
        | some a₀ => exact ⟨id0, a₀, hBkEq.trans hId0, hG⟩
      · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
        have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
        obtain ⟨a₀, hG, _⟩ := hLPD.2.2.1
        exact ⟨infoD.allocId, a₀, (hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 c hc0).1, hG⟩
    obtain ⟨dstId, a₀, hDstBk, hGetSt⟩ := hDstBkAlloc
    have hDACBk : dstAfterCropBuf.backing = .alloc dstId := (hDACMap c hcDAC).1.trans hDstBk
    -- Compute `cSub := if hasOutSlice then dropSlicedCoords sinp.outputSlice c else c`!
    let cSub := if sinp.outputSlice.any Option.isSome then dropSlicedCoords sinp.outputSlice c else c
    -- Show `dstFinalBuf.backing = .alloc dstId`, `dstFinalBuf.ContainsCoord cSub`, AND `dstFinalBuf.toAllocCoord cSub = dstBuf0.toAllocCoord c`!
    have hDFHit : dstFinalBuf.backing = .alloc dstId ∧ dstFinalBuf.ContainsCoord cSub ∧
        dstFinalBuf.toAllocCoord cSub = dstBuf0.toAllocCoord c := by
      have hInsAgree : ∀ d < dstAfterCropBuf.rank,
          (if sinp.outputSlice.any Option.isSome then insertSlicedCoords sliceVals cSub else cSub).getD d 0 = c.getD d 0 := by
        intro d _
        by_cases hOS : sinp.outputSlice.any Option.isSome = true
        · simp only [cSub, hOS, ↓reduceIte]
          exact insertSlicedCoords_dropSlicedCoords_getD sinp.outputSlice sliceVals c hSVLen.symm hSVShape hcSl d
        · simp only [cSub, hOS, Bool.false_eq_true, ↓reduceIte]
      split at hOSSpec
      · rename_i hOS
        rw [hOSSpec]
        obtain ⟨_, _, hSlBk, hSlMap, hSlCont⟩ := sliceBuffer_props hSVLenLe hDACCM
        have hSlDimOk : ∀ d v, sliceVals[d]? = some (some v) → (dstAfterCropBuf.dim d).Contains v := by
          intro d v hdv
          have hdLt : d < dstAfterCropBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; unfold BufferVal.rank at hSVLenLe; omega
          rw [← hcSl d v hdv]
          have hC := hcDAC d dstAfterCropBuf.dims[d] (List.getElem?_eq_getElem hdLt)
          simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt] using hC
        have hAllOk : (sliceVals.zipIdx).all (fun (v?, d) => match v? with | some v => (dstAfterCropBuf.dim d).contains v | none => true) = true := by
          rw [List.all_eq_true]; intro p hp
          obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
          have hidxV : idx < sliceVals.length := by simpa using hidx
          rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp
          rcases p with ⟨v?, d⟩; rcases hgp with ⟨hvEq, rfl⟩
          cases v? with
          | none => rfl
          | some v => exact (DimVal.contains_iff _ _).mpr (hSlDimOk idx v (by rw [List.getElem?_eq_getElem hidxV, hvEq]))
        have hSlBkEq : (dstAfterCropBuf.sliceBuffer sliceVals).backing = dstAfterCropBuf.backing := by
          split at hSlBk
          · exact hSlBk
          · rename_i hNotAll; exact False.elim (hNotAll hAllOk)
        have hcIns : dstAfterCropBuf.ContainsCoord (insertSlicedCoords sliceVals cSub) :=
          (ContainsCoord_congr dstAfterCropBuf (fun d hd => by simpa [hOS] using hInsAgree d hd)).mpr hcDAC
        refine ⟨hSlBkEq.trans hDACBk, ((hSlCont cSub).mpr hcIns).1, ?_⟩
        rw [hSlMap cSub, toAllocCoord_congr hDACCM (fun d hd => by simpa [hOS] using hInsAgree d hd)]
        exact (hDACMap c hcDAC).2
      · rename_i hOS
        rcases hOSSpec with ⟨rfl, _, _⟩
        have hOSF : sinp.outputSlice.any Option.isSome = false := Bool.eq_false_iff.mpr hOS
        simp only [cSub, hOSF, Bool.false_eq_true, ↓reduceIte]
        exact ⟨hDACBk, hcDAC, (hDACMap c hcDAC).2⟩
    obtain ⟨hDFBk, hcSub, hDFMapEq⟩ := hDFHit
    -- Extract `CopyCellPost` at `cSub` from `hAllocUpdate`!
    obtain ⟨_, _, _, _, _, _, _, hPostAll⟩ := hAllocUpdate dstId a₀ hDstBk hGetSt
    obtain ⟨cSrc, hEvSrcCanon, hCellPost⟩ := hPostAll hDFBk cSub hcSub
    -- Bridge `bindOutputCoords env o.dims (canonCoord dstFinalBuf.rank cSub)` to `bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c)`!
    have hBindEq : bindOutputCoords env o.dims (canonCoord dstFinalBuf.rank cSub) =
        bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c) := by
      apply bindOutputCoords_congr
      intro d hd
      rw [canonCoord_getD (Nat.lt_of_lt_of_le hd hODimsLeFinal)]
      by_cases hOS : sinp.outputSlice.any Option.isSome = true
      · simp only [cSub, hOS, ↓reduceIte]
      · have hOSF : sinp.outputSlice.any Option.isSome = false := Bool.eq_false_iff.mpr hOS
        simp only [cSub, hOSF, Bool.false_eq_true, ↓reduceIte]
        rw [dropSlicedCoords_of_all_none (all_isNone_of_any_isSome_false hOSF)]
    rw [hBindEq] at hEvSrcCanon
    -- Bridge `hEvSrcCanon` to the `Option`-returning `mapM` inside `evalCopyInputAt`!
    have hPts := ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
    have hSrcOptEq : (sinp.bounds.mapM fun iv =>
        match iv.min with
        | some e => (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice c)) e).toOption
        | none => none) = some cSrc :=
      pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, hm, _, _⟩ := hPts iv hiv; ⟨e, hm⟩) hEvSrcCanon
    -- Helper: `readBuf dstFinalBuf cSub = readBuf dstBuf0 c` for both `curSt.heap` and `curSt'.heap`!
    have hReadDst' : curSt'.heap.readBuf dstFinalBuf cSub = curSt'.heap.readBuf dstBuf0 c := by
      unfold Heap.readBuf
      rw [(containsCoord_iff dstFinalBuf cSub).mpr hcSub, (containsCoord_iff dstBuf0 c).mpr hc0, hDFBk, hDstBk, hDFMapEq]
    have hReadDst : curSt.heap.readBuf dstFinalBuf cSub = curSt.heap.readBuf dstBuf0 c := by
      unfold Heap.readBuf
      rw [(containsCoord_iff dstFinalBuf cSub).mpr hcSub, (containsCoord_iff dstBuf0 c).mpr hc0, hDFBk, hDstBk, hDFMapEq]
    -- Helper: `curSt.heap.readBuf srcBuf0 = st.heap.readBuf srcBuf0` (since `srcBuf0` is disjoint from `dstBuf0`)!
    have hReadSrcSame : curSt.heap.readBuf srcBuf0 cSrc = st.heap.readBuf srcBuf0 cSrc :=
      readBuf_eq_of_sameOutside_len
        (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hCurFrame.2.2.2.2.1)
        hCurFrame.2.2.2.1
        (hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls dstId hDstBk) cSrc
    -- Analyze `srcFinalBuf` containment vs `inCropOk ∧ srcMB.containsCoord cSrc`!
    -- Obtain `inCropBox` evaluated at `env` (for BOTH `hasInCrop = true` and `hasInCrop = false`)!
    have hInCropEval : ∃ inCropBox : List (Option Int × Option Int),
        evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok inCropBox ∧
        (if !edgeInputCropImplied o dstBuf0.rank sinp.orig then
          (∀ x, srcFinalBuf.ContainsCoord x ↔ srcBuf0.ContainsCoord x ∧ MathBuf.CoordInOptBox inCropBox x) ∧
          (∀ x, srcFinalBuf.ContainsCoord x →
            srcFinalBuf.backing = srcBuf0.backing ∧ curSt.heap.readBuf srcFinalBuf x = st.heap.readBuf srcBuf0 x)
         else
          srcFinalBuf = srcBuf0 ∧ MathBuf.CoordInOptBox inCropBox cSrc) := by
      rw [hDstRankMatch] at hICSpec
      by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
      · simp only [hHasIC, ↓reduceIte] at hICSpec ⊢
        obtain ⟨ib, _, hEvIB, rfl⟩ := hICSpec
        have hNotImp : edgeInputCropImplied o bd.dims.length sinp.orig = false := by
          rw [← hDstRankEq]; cases hE : edgeInputCropImplied o dstBuf0.rank sinp.orig
          · rfl
          · rw [hE] at hHasIC; cases hHasIC
        obtain ⟨_, _, hContIB, hBkRdIB⟩ :=
          srcBuf_cropBuffer_props hInv hsf hk ho hfbd hsinp hNotImp hfbs hSrcRk hSrcCls hEvIB
        refine ⟨ib, hEvIB, hContIB, fun x hx => ⟨(hBkRdIB x hx).1, ?_⟩⟩
        rw [(hBkRdIB x hx).2 curSt.heap]
        exact readBuf_eq_of_sameOutside_len
          (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hCurFrame.2.2.2.2.1)
          hCurFrame.2.2.2.1
          (hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls dstId hDstBk) x
      · have hImp : edgeInputCropImplied o dstBuf0.rank sinp.orig = true := by
          cases hE : edgeInputCropImplied o dstBuf0.rank sinp.orig
          · rw [hE] at hHasIC; exact absurd rfl hHasIC
          · rfl
        simp only [hHasIC] at hICSpec ⊢
        -- Use `edgeInputCropImplied_sound` at `rootEnv` then bridge via `hICEq`!
        have hOCRoot : evalPureBox ctx.opEnv.exprFns ctx.rootEnv sinp.orig.outputCrop = .ok outCropBox := by
          rw [hOrigK, ← hOCEq, ← evalPureBox_agreeOn_scope hOCSafe hInv.hAg0]; exact hEvOC
        have hSrcOptOrig : (sinp.orig.bounds.mapM fun iv =>
            match iv.min with
            | some e => (evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice c)) e).toOption
            | none => none) = some cSrc := by
          have hDropEq : dropSlicedCoords sinp.outputSlice c = dropSlicedCoords sinp.orig.outputSlice c :=
            dropSlicedCoords_eq_of_shape c (fun idx => by rw [← hOrigK] at hSlShape; exact hSlShape idx)
          have hSanP : ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
            fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩
          have hOrigP : ∀ iv ∈ sinp.orig.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
            (hv.copy_struct sf.orig hfMem copyOp isPadded hk).2.1 sinp.orig hSinpMemOrig
          have hEvSanBox := (pointBox_eval_iff_mapM hSanP).mpr hEvSrcCanon
          rw [hDropEq, evalPureBox_sanBounds_eq ctx.ha ctx.hSan hInv.hAg0 hsf hsinp (by simp [ho]) (dropSlicedCoords sinp.orig.outputSlice c)] at hEvSanBox
          exact pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hOrigP iv hiv; ⟨e, h1⟩)
            ((pointBox_eval_iff_mapM hOrigP).mp hEvSanBox)
        obtain ⟨inCropOrig, hEvICOrig, hcICOrig⟩ :=
          edgeInputCropImplied_sound hImp hDimsNd (hOrigK ▸ hpOrigOC) hOCRoot hcOC hSrcOptOrig
        have hEvICEnv : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok inCropOrig := by
          rw [evalPureBox_agreeOn_scope hICSafe hInv.hAg0, hICEq, ← hOrigK]; exact hEvICOrig
        exact ⟨inCropOrig, hEvICEnv, hICSpec.2, hcICOrig⟩
    obtain ⟨inCropBox, hEvIC, hICRel⟩ := hInCropEval
    -- Helper: `srcBuf0` vs `srcMB` agreement!
    have hSrcReadBridge :
        ∀ (hInIC : MathBuf.CoordInOptBox inCropBox cSrc),
          (srcBuf0.isNull = false → srcBuf0.ContainsCoord cSrc →
            srcMB.ContainsCoord cSrc ∧ st.heap.readBuf srcBuf0 cSrc = srcMB.data cSrc) ∧
          (srcBuf0.isNull = true → srcMB.data cSrc = none) ∧
          (¬ srcBuf0.ContainsCoord cSrc → ¬ srcMB.ContainsCoord cSrc) := by
      intro hInIC
      rcases hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntS, infoS, hLvS, rfl⟩
      · have hVMIn := ctx.hValMap.1 kIn sinp.orig.buffer srcBuf0 hkIn hInK
        rw [hSrcVM, Option.some.injEq] at hVMIn; subst srcMB
        refine ⟨fun _ hcS => ⟨hcS, congrArg (fun m => m.data cSrc) (ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hInK))⟩,
          fun hN => by
            unfold readMathBuf Heap.readBuf; simp only [BufferVal.isNull] at hN
            cases hbk : srcBuf0.backing with | none => simp | const _ => simp [hbk, BufBacking.isNone] at hN | alloc _ => simp [hbk, BufBacking.isNone] at hN,
          fun hnc => hnc⟩
      · have hVMC := ctx.hValMap.2.1 bs cb hbsMem.1 hcb
        rw [hbsMem.2, hSrcVM, Option.some.injEq] at hVMC; subst srcMB
        exact ⟨fun _ hcS => ⟨hcS, readBuf_ofConst_eq st.heap cb hcS⟩,
          fun hN => by simp [BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone] at hN,
          fun hnc => hnc⟩
      · -- Live internal buffer `infoS.fullBuf`: `input_in_scopeBounds_of_anc` guarantees BOTH `infoS.fullBuf.ContainsCoord cSrc`, `done bs.sym cSrc`, AND `srcMB.ContainsCoord cSrc`!
        have hLP := hInv.hLiveProps bs infoS (hbsMem.2 ▸ hfbs) hLvS
        have hProdSome := hIntS.2.2.2.2
        cases hProd : ctx.spec.findProducer? bs.sym with
        | none => simp [hProd] at hProdSome
        | some prod =>
          obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ :=
            hPre sinp.orig hSinpMemOrig bs prod hfbs hIntS hProd
          -- Build `evalPureBox ... sinp.bounds = .ok reqPtBox` for `input_in_scopeBounds_of_anc`!
          have hReqCur := (pointBox_eval_iff_mapM (fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩)).mpr hEvSrcCanon
          have hcReq := pointBox_coordInOptBox cSrc
          have hOBR : sf.orig.outputs.mapM (fun o' => ctx.ap.scopeBoundsAt r o'.buffer) = some [obR] := by
            simp [ho, hObR, bind, Option.bind, pure]
          have hInAnc := input_in_scopeBounds_of_anc ctx.ha hsf hInv.hr (by rw [hComp]; exact LoopNest.Ancestor.refl r)
            hInv.hAncLV hOBR (eOutBoxesR := [eobR]) rfl
            (fun k' ob eob h1 h2 => by cases k' with | zero => simp at h1 h2; subst h1; subst h2; exact hEvObR | succ _ => simp at h1)
            (j := 0) (by simp [ho]) rfl ((hDstDom c).mp hc0) hsinp hfbs hIntS.2.1 hIntS.2.2.2.1 hProd hReqCur hEvIC hcReq hInIC
          obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff⟩ := hLP.2.2.2.2.2.2.2.2.2.1
          obtain ⟨_, _, _, hStAncR⟩ := hInv.hLiveSound bs.sym infoS hLvS
          have hStAncP : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bs.sym) (ctx.ap.resolved.computeAt prod.id) :=
            LoopNest.Ancestor.trans (hv.storeAt_internal_valid bs hIntS.1 hIntS.2.1 hIntS.2.2.1 hIntS.2.2.2.1 prod hProd).2.1
              (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.2
          have hcInFull : infoS.fullBuf.ContainsCoord cSrc :=
            (hFullIff cSrc).mpr (hInAnc (ctx.ap.resolved.storeAt bs.sym) hStAncR hStAncP allocBox eAllocBox hAllocBox hEvAlloc)
          have hDoneS : done bs.sym cSrc :=
            hDoneAnc cSrc (hInAnc r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc)
          -- `srcMB.ContainsCoord cSrc` from `ctx.hIntDom` at `r_anc = 0`!
          have hSrcMBCont : srcMB.ContainsCoord cSrc := by
            have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
            have h0AncR : ctx.spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hInv.hr
            have h0AncP : ctx.spec.loops.Ancestor 0 (ctx.ap.resolved.computeAt prod.id) :=
              LoopNest.root_ancestor hv.tree_wf (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
            have hStLt : ctx.ap.resolved.storeAt bs.sym < ctx.spec.loops.size :=
              LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr hStAncR
            obtain ⟨box0, eBox0, hBox0, hEvBox0, _⟩ := scopeBounds_to_anc ctx.ha hIntS.1 hIntS.2.1 hStLt
              (LoopNest.root_ancestor hv.tree_wf hStLt)
              (Or.inr (Or.inr ⟨sf.orig, hfMem, sinp.orig, hSinpMemOrig, hbsMem.2.symm⟩))
              allocBox eAllocBox hAllocBox hEvAlloc
            obtain ⟨box0', hBox0', _, hSafe0, _⟩ := ctx.ha.scopeBounds_complete 0 h0Lt bs hIntS.1
            rw [hBox0, Option.some.injEq] at hBox0'; subst box0'
            have hc0S := hInAnc 0 h0AncR h0AncP box0 eBox0 hBox0 hEvBox0
            obtain ⟨mb0, hmb0, hDom0⟩ := ctx.hIntDom bs hIntS
            rw [hbsMem.2, hSrcVM, Option.some.injEq] at hmb0; subst mb0
            exact hDom0 box0 eBox0 hBox0 (by rw [← evalPureBox_agreeOn_scope hSafe0 hInv.hAg0]; exact hEvBox0) cSrc hc0S
          have hRdEq := (hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 srcMB (hbsMem.2 ▸ hSrcVM)).2 cSrc hcInFull hDoneS
          exact ⟨fun _ _ => ⟨hSrcMBCont, hRdEq⟩,
            fun hN => by simp [BufferVal.isNull, hLP.2.2.2.2.1, BufBacking.isNone] at hN,
            fun hnc => absurd hcInFull hnc⟩
    -- Unfold `evalCopyInputAt` in `env`/`sinp.toFuncInput`!
    have hEvUnfold : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c =
        if MathBuf.coordInOptBox inCropBox cSrc && srcMB.containsCoord cSrc then srcMB.data cSrc
        else match (generalizing := false) padMB? with | some pm => pm.data c | none => none :=
      hEvSanEq.trans (evalCopyInputAt_eq_of_hit (inp := sinp.toFuncInput) hSlTrue hEvOC hOCTrue hSrcOptEq hEvIC)
    -- Now analyze the two branches of `CopyCellPost`!
    unfold CopyCellPost at hCellPost
    rw [hReadDst', hReadDst] at hCellPost
    -- Check `!srcFinalBuf.isNull && srcFinalBuf.containsCoord cSrc`!
    by_cases hInSF : (!srcFinalBuf.isNull && srcFinalBuf.containsCoord cSrc) = true
    · simp only [hInSF, ↓reduceIte] at hCellPost
      obtain ⟨v, hRdSF, hWrC⟩ := hCellPost
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hInSF
      have hcSF : srcFinalBuf.ContainsCoord cSrc := (containsCoord_iff srcFinalBuf cSrc).mp hInSF.2
      -- Deduce `MathBuf.CoordInOptBox inCropBox cSrc`, `srcBuf0.isNull = false`, `srcBuf0.ContainsCoord cSrc`, and `st.heap.readBuf srcBuf0 cSrc = some v`!
      have hSrcHit : MathBuf.CoordInOptBox inCropBox cSrc ∧ srcBuf0.isNull = false ∧
          srcBuf0.ContainsCoord cSrc ∧ st.heap.readBuf srcBuf0 cSrc = some v := by
        by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
        · simp only [hHasIC, ↓reduceIte] at hICRel
          obtain ⟨hcS0, hcIC⟩ := (hICRel.1 cSrc).mp hcSF
          obtain ⟨hBkSF, hRdEqSF⟩ := hICRel.2 cSrc hcSF
          have hNN0 : srcBuf0.isNull = false := by
            have := hInSF.1; simp only [BufferVal.isNull] at this ⊢; rwa [hBkSF] at this
          exact ⟨hcIC, hNN0, hcS0, hRdEqSF.symm.trans hRdSF⟩
        · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel
          rcases hICRel with ⟨rfl, hcIC⟩
          exact ⟨hcIC, hInSF.1, hcSF, hReadSrcSame.symm.trans hRdSF⟩
      obtain ⟨hcIC, hNN0, hcS0, hRdS0⟩ := hSrcHit
      obtain ⟨hcMB, hRdMB⟩ := (hSrcReadBridge hcIC).1 hNN0 hcS0
      have hEvVal : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c = some v := by
        rw [hEvUnfold, (coordInOptBox_iff inCropBox cSrc).mpr hcIC, (mathBuf_containsCoord_iff srcMB cSrc).mpr hcMB]
        simp only [Bool.and_self, ↓reduceIte]; exact hRdMB.symm.trans hRdS0
      cases padSym? with
      | some _ => dsimp only; rw [hEvVal, hWrC]
      | none =>
        dsimp only; rw [hEvVal]
        refine ⟨fun v' hv' => by simp only [Option.some.injEq] at hv'; subst v'; exact hWrC,
          fun h => by simp at h, fun _ _ _ _ => rfl⟩
    · -- Source missed (`!srcFinalBuf.isNull && srcFinalBuf.containsCoord cSrc = false`)!
      simp only [hInSF, Bool.false_eq_true, ↓reduceIte] at hCellPost
      -- First prove `srcMB` branch of `evalCopyInputAt` is FALSE (or `srcMB.data cSrc = none`)!
      have hSrcMiss : (MathBuf.coordInOptBox inCropBox cSrc && srcMB.containsCoord cSrc) = false ∨ srcMB.data cSrc = none := by
        by_cases hcIC : MathBuf.CoordInOptBox inCropBox cSrc
        · by_cases hNull0 : srcBuf0.isNull = true
          · exact Or.inr ((hSrcReadBridge hcIC).2.1 hNull0)
          · have hNN0 : srcBuf0.isNull = false := Bool.eq_false_iff.mpr hNull0
            have hNotS0 : ¬ srcBuf0.ContainsCoord cSrc := by
              intro hcS0
              apply hInSF
              by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
              · simp only [hHasIC, ↓reduceIte] at hICRel
                have hcSF : srcFinalBuf.ContainsCoord cSrc := (hICRel.1 cSrc).mpr ⟨hcS0, hcIC⟩
                have hBkSF := (hICRel.2 cSrc hcSF).1
                have hNNSF : srcFinalBuf.isNull = false := by simp only [BufferVal.isNull, hBkSF]; exact hNN0
                simp [hNNSF, (containsCoord_iff srcFinalBuf cSrc).mpr hcSF]
              · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel
                rw [hICRel.1]; simp [hNN0, (containsCoord_iff srcBuf0 cSrc).mpr hcS0]
            have hNotMB : ¬ srcMB.ContainsCoord cSrc := (hSrcReadBridge hcIC).2.2 hNotS0
            have hF : srcMB.containsCoord cSrc = false := by
              cases hB : srcMB.containsCoord cSrc with | false => rfl | true =>
              exact absurd ((mathBuf_containsCoord_iff srcMB cSrc).mp hB) hNotMB
            exact Or.inl (by simp [hF])
        · have hF : MathBuf.coordInOptBox inCropBox cSrc = false := by
            cases hB : MathBuf.coordInOptBox inCropBox cSrc with | false => rfl | true =>
            exact absurd ((coordInOptBox_iff inCropBox cSrc).mp hB) hcIC
          exact Or.inl (by simp [hF])
      cases padSym? with
      | some pv =>
        obtain ⟨pb, _, hEqP, _, bp, hfbp, hPRk, hPCM, hPCls⟩ := hPadInfo
        obtain ⟨hIsPad, padInp, hInpsEq, rfl⟩ := hPadSpec
        obtain ⟨pm, hPMVM, rfl⟩ := hPadVM
        simp only [hEqP] at hCellPost
        obtain ⟨hInP, v, hRdP, hWrC⟩ := hCellPost
        -- In padded copy, `srcInp.outputSlice.all Option.isNone = true`, so `cSub = c` and `pb.rank ≤ dstBuf0.rank = dstFinalBuf.rank`!
        obtain ⟨srcI0, padI0, o0, pb0, db0, hInps0, ho0, hSrcSl0, _, _, _, _, hfp0, hfd0, hPLeD⟩ :=
          (hv.copy_struct sf.orig hfMem copyOp true (hIsPad ▸ hk)).2.2.1 rfl
        rw [ho, List.cons.injEq] at ho0; rcases ho0 with ⟨rfl, _⟩
        have hSinpIsSrc0 : sinp.orig = srcI0 := by
          have h0O : 0 < sf.orig.inputs.length := by simp [hInps0]
          have h0S : 0 < sf.inputs.length := by simp [hInpsEq]
          have := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 0 sinp srcI0 (by simp [hInpsEq]) (by simp [hInps0])).1
          exact this
        have hPadIsPad0 : padInp.orig = padI0 := by
          have := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp padI0 (by simp [hInpsEq]) (by simp [hInps0])).1
          exact this
        have hSinpSlNone : sinp.outputSlice.all Option.isNone = true := by
          rw [List.all_eq_true]; intro s? hs?
          obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hs?
          have hSh := hSlShape d; rw [List.getElem?_eq_getElem hd, hgd, ← hOrigK, hSinpIsSrc0] at hSh
          cases hOD : srcI0.outputSlice[d]? with
          | none => rw [hOD] at hSh; cases s? with | none => rfl | some _ => simp at hSh
          | some os? =>
            have hN := List.all_eq_true.mp hSrcSl0 os? (List.mem_of_getElem? hOD)
            cases os? with
            | some _ => simp at hN
            | none => rw [hOD] at hSh; cases s? with | none => rfl | some _ => simp at hSh
        have hOSF : sinp.outputSlice.any Option.isSome = false := by
          cases hA : sinp.outputSlice.any Option.isSome with | false => rfl | true =>
          obtain ⟨x, hx, hxs⟩ := List.any_eq_true.mp hA
          have hN := List.all_eq_true.mp hSinpSlNone x hx
          cases x with | none => simp at hxs | some _ => simp at hN
        have hCSubEq : cSub = c := by simp [cSub, hOSF]
        have hPRkLeDF : pb.rank ≤ dstFinalBuf.rank := by
          rw [hPadIsPad0] at hfbp; rw [hfp0, Option.some.injEq] at hfbp; subst pb0
          rw [hfbd, Option.some.injEq] at hfd0; subst db0
          simp only [hOSF, Bool.false_eq_true, ↓reduceIte] at hOSSpec
          rw [hOSSpec.1, hDACRk, hDstRankEq, hPRk]; exact hPLeD
        -- `cCanon` agrees with `c` on `< pb.rank`!
        have hCanonAgP : ∀ d < pb.rank, (canonCoord dstFinalBuf.rank cSub).getD d 0 = c.getD d 0 := by
          intro d hd; rw [canonCoord_getD (Nat.lt_of_lt_of_le hd hPRkLeDF), hCSubEq]
        have hRdPEqC : curSt.heap.readBuf pb (canonCoord dstFinalBuf.rank cSub) = st.heap.readBuf pb c := by
          rw [readBuf_congr curSt.heap hPCM hCanonAgP]
          have hPadMemO : padInp.orig ∈ sf.orig.inputs := by rw [hInps0, hPadIsPad0]; simp
          exact readBuf_eq_of_sameOutside_len
            (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hCurFrame.2.2.2.2.1)
            hCurFrame.2.2.2.1
            (hBufDisj padInp.orig pb bp hPadMemO hfbp hPCls dstId hDstBk) c
        have hcPad : pb.ContainsCoord c := by
          simp only [Bool.and_eq_true] at hInP
          exact (ContainsCoord_congr pb hCanonAgP).mp ((containsCoord_iff pb _).mp hInP.2)
        have hPadReadMB : st.heap.readBuf pb c = pm.data c := by
          rcases hPCls with ⟨kP, hkP, hPK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntP, infoP, hLvP, rfl⟩
          · have hVMP := ctx.hValMap.1 kP padInp.orig.buffer pb hkP hPK
            rw [hPMVM, Option.some.injEq] at hVMP; subst pm
            exact congrArg (fun m => m.data c) (ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hPK))
          · have hbpMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
            have hVMC := ctx.hValMap.2.1 bp cb hbpMem.1 hcb
            rw [hbpMem.2, hPMVM, Option.some.injEq] at hVMC; subst pm
            exact readBuf_ofConst_eq st.heap cb hcPad
          · have hbpMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
            have hLPP := hInv.hLiveProps bp infoP (hbpMem.2 ▸ hfbp) hLvP
            have hProdSome := hIntP.2.2.2.2
            cases hProdP : ctx.spec.findProducer? bp.sym with
            | none => simp [hProdP] at hProdSome
            | some prodP =>
              have hPadMemO : padInp.orig ∈ sf.orig.inputs := by rw [hInps0, hPadIsPad0]; simp
              obtain ⟨r_anc, padBoxAnc, ePadAnc, hAncR, hAncP, hPadBoxAnc, hEvPadAnc, hDoneAnc⟩ :=
                hPre padInp.orig hPadMemO bp prodP hfbp hIntP hProdP
              have hPadAnc := pad_in_scopeBounds_of_anc ctx.ha hsf (hIsPad ▸ hk) ho hInpsEq hInv.hr
                (by rw [hComp]; exact LoopNest.Ancestor.refl r) hInv.hAncLV hObR hEvObR
                ((hDstDom c).mp hc0) hfbp hIntP.2.1 hIntP.2.2.2.1 hProdP
              have hDoneP : done bp.sym c := hDoneAnc c (hPadAnc r_anc hAncR hAncP padBoxAnc ePadAnc hPadBoxAnc hEvPadAnc)
              exact (hLPP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 pm (hbpMem.2 ▸ hPMVM)).2 c hcPad hDoneP
        -- Crucially: for padded copy, `srcBuf0.isNull = true` is IMPOSSIBLE by `RootChecksOk.paddedCopy_srcExt`!
        have hSrcBranchF : (MathBuf.coordInOptBox inCropBox cSrc && srcMB.containsCoord cSrc) = false := by
          rcases hSrcMiss with hF | hNoneData
          · exact hF
          · -- Only possible if `srcBuf0.isNull = true` (external input)! Contradict via `RootChecksOk.paddedCopy_srcExt`!
            by_cases hcIC : MathBuf.CoordInOptBox inCropBox cSrc
            · rcases hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntS, infoS, hLvS, rfl⟩
              · have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
                obtain ⟨ob0, hOb0, _, _, _⟩ := ctx.ha.scopeBounds_complete 0 h0Lt bd hbdMem.1
                have hInRaw := copyEdge_src_in_rawIn ctx.ha hInv.hAg0 hsf (hIsPad ▸ hk) ho hInv.hr hInv.hAncLV
                  hObR (hbdMem.2 ▸ hOb0) hEvObR ((hDstDom c).mp hc0) hsinp (by rw [← mapM_map_except]; exact hEvSrcCanon) hEvIC hcIC
                have hPChk := ctx.hChecks.paddedCopy_srcExt sf hsf copyOp o ob0 sinp padInp
                  (hIsPad ▸ hk) ho hInpsEq (hbdMem.2 ▸ hOb0) kIn srcBuf0 (ctx.ha.spec_eq.symm ▸ hkIn) hInK
                rcases hPChk with ⟨d0, iv0, lo0, hi0, hget0, hEv0, hlt0⟩ | hNN0
                · obtain ⟨h1, h2⟩ := hInRaw d0 iv0 (some lo0, some hi0) hget0 hEv0
                  have := h1 lo0 rfl; have := h2 hi0 rfl; omega
                · -- `srcBuf0.isNull = false`, so `¬ srcBuf0.ContainsCoord cSrc`!
                  have hNotS0 : ¬ srcBuf0.ContainsCoord cSrc := by
                    intro hcS0; apply hInSF
                    by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
                    · simp only [hHasIC, ↓reduceIte] at hICRel
                      have hcSF := (hICRel.1 cSrc).mpr ⟨hcS0, hcIC⟩
                      have hBkSF := (hICRel.2 cSrc hcSF).1
                      have hNNSF : srcFinalBuf.isNull = false := by simp only [BufferVal.isNull, hBkSF]; exact hNN0
                      simp [hNNSF, (containsCoord_iff srcFinalBuf cSrc).mpr hcSF]
                    · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel
                      rw [hICRel.1]; simp [hNN0, (containsCoord_iff srcBuf0 cSrc).mpr hcS0]
                  have hNotMB := (hSrcReadBridge hcIC).2.2 hNotS0
                  have hF : srcMB.containsCoord cSrc = false := by
                    cases hB : srcMB.containsCoord cSrc with | false => rfl | true =>
                    exact absurd ((mathBuf_containsCoord_iff srcMB cSrc).mp hB) hNotMB
                  simp [hF]
              · have hNN0 : (BufferVal.ofConst cb).isNull = false := by simp [BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone]
                have hNotS0 : ¬ (BufferVal.ofConst cb).ContainsCoord cSrc := by
                  intro hcS0; apply hInSF
                  by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
                  · simp only [hHasIC, ↓reduceIte] at hICRel
                    have hcSF := (hICRel.1 cSrc).mpr ⟨hcS0, hcIC⟩
                    have hBkSF := (hICRel.2 cSrc hcSF).1
                    have hNNSF : srcFinalBuf.isNull = false := by simp only [BufferVal.isNull, hBkSF]; exact hNN0
                    simp [hNNSF, (containsCoord_iff srcFinalBuf cSrc).mpr hcSF]
                  · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel
                    rw [hICRel.1]; simp [hNN0, (containsCoord_iff _ cSrc).mpr hcS0]
                have hNotMB := (hSrcReadBridge hcIC).2.2 hNotS0
                have hF : srcMB.containsCoord cSrc = false := by
                  cases hB : srcMB.containsCoord cSrc with | false => rfl | true =>
                  exact absurd ((mathBuf_containsCoord_iff srcMB cSrc).mp hB) hNotMB
                simp [hF]
              · have hLP := hInv.hLiveProps bs infoS (hbsMem.2 ▸ hfbs) hLvS
                have hNN0 : infoS.fullBuf.isNull = false := by simp [BufferVal.isNull, hLP.2.2.2.2.1, BufBacking.isNone]
                have hNotS0 : ¬ infoS.fullBuf.ContainsCoord cSrc := by
                  intro hcS0; apply hInSF
                  by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
                  · simp only [hHasIC, ↓reduceIte] at hICRel
                    have hcSF := (hICRel.1 cSrc).mpr ⟨hcS0, hcIC⟩
                    have hBkSF := (hICRel.2 cSrc hcSF).1
                    have hNNSF : srcFinalBuf.isNull = false := by simp only [BufferVal.isNull, hBkSF]; exact hNN0
                    simp [hNNSF, (containsCoord_iff srcFinalBuf cSrc).mpr hcSF]
                  · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel
                    rw [hICRel.1]; simp [hNN0, (containsCoord_iff _ cSrc).mpr hcS0]
                have hNotMB := (hSrcReadBridge hcIC).2.2 hNotS0
                have hF : srcMB.containsCoord cSrc = false := by
                  cases hB : srcMB.containsCoord cSrc with | false => rfl | true =>
                  exact absurd ((mathBuf_containsCoord_iff srcMB cSrc).mp hB) hNotMB
                simp [hF]
            · have hF : MathBuf.coordInOptBox inCropBox cSrc = false := by
                cases hB : MathBuf.coordInOptBox inCropBox cSrc with | false => rfl | true =>
                exact absurd ((coordInOptBox_iff inCropBox cSrc).mp hB) hcIC
              simp [hF]
        dsimp only
        rw [hEvUnfold, hSrcBranchF]; simp only [Bool.false_eq_true, ↓reduceIte]
        rw [hWrC, ← hRdP, hRdPEqC, hPadReadMB]
      | none =>
        rw [hPadInfo] at hCellPost
        rcases hPadVM with rfl
        have hEvNone : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB none c = none := by
          rw [hEvUnfold]
          rcases hSrcMiss with hF | hNoneData
          · simp [hF]
          · split <;> [exact hNoneData; rfl]
        dsimp only
        rw [hEvNone]
        refine ⟨fun _ h => by simp at h, fun _ => hCellPost, fun hExtOut _ _ hImpSan => ?_⟩
        -- Contradiction! When `o.buffer ∈ spec.outputs` and `edgeInputCropImplied ... sinp.toFuncInput = true`, `hInSF` MUST have been `true`!
        exfalso; apply hInSF
        have hPureOCSan : ∀ iv ∈ sinp.outputCrop,
            (∀ e, iv.min = some e → isPureExpr e = true) ∧ (∀ e, iv.max = some e → isPureExpr e = true) :=
          fun iv hiv => ⟨fun e he => ((hOCSafe iv hiv).1 e he).1, fun e he => ((hOCSafe iv hiv).2 e he).1⟩
        obtain ⟨inCropImp, hEvImp, hcIC⟩ :=
          edgeInputCropImplied_sound hImpSan hDimsNd hPureOCSan hEvOC hcOC hSrcOptEq
        dsimp only [SanitizedFuncInput.toFuncInput] at hEvImp
        rw [hEvIC, Except.ok.injEq] at hEvImp; subst inCropImp
        have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
        obtain ⟨ob0, hOb0, _, _, _⟩ := ctx.ha.scopeBounds_complete 0 h0Lt bd hbdMem.1
        have hInRaw := copyEdge_src_in_rawIn ctx.ha hInv.hAg0 hsf (hPadSpec ▸ hk) ho hInv.hr hInv.hAncLV
          hObR (hbdMem.2 ▸ hOb0) hEvObR ((hDstDom c).mp hc0) hsinp (by rw [← mapM_map_except]; exact hEvSrcCanon) hEvIC hcIC
        have hSrc0Covers : srcBuf0.isNull = false ∧ srcBuf0.ContainsCoord cSrc := by
          rcases hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntS, infoS, hLvS, rfl⟩
          · have hEChk := ctx.hChecks.extCopy_srcExt sf hsf copyOp o ob0 (hPadSpec ▸ hk) ho
              (ctx.ha.spec_eq.symm ▸ hExtOut) (hbdMem.2 ▸ hOb0) sinp hsinp kIn srcBuf0 (ctx.ha.spec_eq.symm ▸ hkIn) hInK
            rcases hEChk with ⟨d0, iv0, lo0, hi0, hget0, hEv0, hlt0⟩ | ⟨hNN0, hCovAll⟩
            · obtain ⟨h1, h2⟩ := hInRaw d0 iv0 (some lo0, some hi0) hget0 hEv0
              have := h1 lo0 rfl; have := h2 hi0 rfl; omega
            · refine ⟨hNN0, fun d dv hd => ?_⟩
              have hdLt : d < srcBuf0.dims.length := (List.getElem?_eq_some_iff.mp hd).1
              have hRawLen : (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length = bs.dims.length := by
                have hBL := (hv.copy_srcBounds_len sf.orig hfMem copyOp false (hPadSpec ▸ hk)).2 rfl sinp.orig hSinpMemOrig bs hfbs
                simp [computeInputBounds, SanitizedFuncInput.toFuncInput, hLenB, ← hOrigK, hBL]
              have hdRaw : d < (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length := by
                have : srcBuf0.rank = bs.dims.length := hSrcRk; unfold BufferVal.rank at this; omega
              have hdvEq : dv = srcBuf0.dim d := by unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, hd]; rfl
              subst dv
              rcases hCovAll d _ (List.getElem?_eq_getElem hdRaw) with hStr0 | ⟨lo, hi, hEvD, hLoLe, hHiLe⟩
              · exact Or.inl hStr0
              · obtain ⟨h1, h2⟩ := hInRaw d _ (some lo, some hi) (List.getElem?_eq_getElem hdRaw) hEvD
                exact Or.inr ⟨Int.le_trans hLoLe (h1 lo rfl), Int.le_trans (h2 hi rfl) hHiLe⟩
          · have hCChk := ctx.hChecks.extCopy_srcConst sf hsf copyOp o ob0 (hPadSpec ▸ hk) ho
              (ctx.ha.spec_eq.symm ▸ hExtOut) (hbdMem.2 ▸ hOb0) sinp hsinp bs cb (ctx.ha.spec_eq.symm ▸ hfbs) hcb
            rcases hCChk with ⟨d0, iv0, lo0, hi0, hget0, hEv0, hlt0⟩ | hCovAll
            · obtain ⟨h1, h2⟩ := hInRaw d0 iv0 (some lo0, some hi0) hget0 hEv0
              have := h1 lo0 rfl; have := h2 hi0 rfl; omega
            · refine ⟨by simp [BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone], fun d dv hd => ?_⟩
              dsimp only [BufferVal.ofConst] at hd
              have hdLt : d < cb.dims.length := (List.getElem?_eq_some_iff.mp hd).1
              have hRawLen : (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length = bs.dims.length := by
                have hBL := (hv.copy_srcBounds_len sf.orig hfMem copyOp false (hPadSpec ▸ hk)).2 rfl sinp.orig hSinpMemOrig bs hfbs
                simp [computeInputBounds, SanitizedFuncInput.toFuncInput, hLenB, ← hOrigK, hBL]
              have hdRaw : d < (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length := by
                have := (ctx.ha.rootBounds_const bs hbsMem.1 cb hcb).1; omega
              have hdvEq : dv = cb.dim d := by unfold ConstBuffer.dim; rw [List.getD_eq_getElem?_getD, hd]; rfl
              subst dv
              rcases hCovAll d _ (List.getElem?_eq_getElem hdRaw) with hStr0 | ⟨lo, hi, hEvD, hLoLe, hHiLe⟩
              · exact Or.inl hStr0
              · obtain ⟨h1, h2⟩ := hInRaw d _ (some lo, some hi) (List.getElem?_eq_getElem hdRaw) hEvD
                exact Or.inr ⟨Int.le_trans hLoLe (h1 lo rfl), Int.le_trans (h2 hi rfl) hHiLe⟩
          · have hLP := hInv.hLiveProps bs infoS (hbsMem.2 ▸ hfbs) hLvS
            refine ⟨by simp [BufferVal.isNull, hLP.2.2.2.2.1, BufBacking.isNone], ?_⟩
            have hProdSome := hIntS.2.2.2.2
            cases hProd : ctx.spec.findProducer? bs.sym with
            | none => simp [hProd] at hProdSome
            | some prod =>
              have hReqCur := (pointBox_eval_iff_mapM (fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩)).mpr hEvSrcCanon
              have hcReq := pointBox_coordInOptBox cSrc
              have hOBR : sf.orig.outputs.mapM (fun o' => ctx.ap.scopeBoundsAt r o'.buffer) = some [obR] := by
                simp [ho, hObR, bind, Option.bind, pure]
              have hInAnc := input_in_scopeBounds_of_anc ctx.ha hsf hInv.hr (by rw [hComp]; exact LoopNest.Ancestor.refl r)
                hInv.hAncLV hOBR (eOutBoxesR := [eobR]) rfl
                (fun k' ob eob h1 h2 => by cases k' with | zero => simp at h1 h2; subst h1; subst h2; exact hEvObR | succ _ => simp at h1)
                (j := 0) (by simp [ho]) rfl ((hDstDom c).mp hc0) hsinp hfbs hIntS.2.1 hIntS.2.2.2.1 hProd hReqCur hEvIC hcReq hcIC
              obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff⟩ := hLP.2.2.2.2.2.2.2.2.2.1
              obtain ⟨_, _, _, hStAncR⟩ := hInv.hLiveSound bs.sym infoS hLvS
              have hStAncP : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bs.sym) (ctx.ap.resolved.computeAt prod.id) :=
                LoopNest.Ancestor.trans (hv.storeAt_internal_valid bs hIntS.1 hIntS.2.1 hIntS.2.2.1 hIntS.2.2.2.1 prod hProd).2.1
                  (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.2
              exact (hFullIff cSrc).mpr (hInAnc (ctx.ap.resolved.storeAt bs.sym) hStAncR hStAncP allocBox eAllocBox hAllocBox hEvAlloc)
        by_cases hHasIC : (!edgeInputCropImplied o dstBuf0.rank sinp.orig) = true
        · simp only [hHasIC, ↓reduceIte] at hICRel
          have hcSF := (hICRel.1 cSrc).mpr ⟨hSrc0Covers.2, hcIC⟩
          have hBkSF := (hICRel.2 cSrc hcSF).1
          have hNNSF : srcFinalBuf.isNull = false := by simp only [BufferVal.isNull, hBkSF]; exact hSrc0Covers.1
          simp [hNNSF, (containsCoord_iff srcFinalBuf cSrc).mpr hcSF]
        · simp only [hHasIC, Bool.false_eq_true, ↓reduceIte] at hICRel
          rw [hICRel.1]; simp [hSrc0Covers.1, (containsCoord_iff srcBuf0 cSrc).mpr hSrc0Covers.2]
  · -- `c` does NOT hit `outCropBox ∧ sliceVals`!
    -- Both `evalCopyInputAt` = `none` AND `curSt'.heap.readBuf dstBuf0 c = curSt.heap.readBuf dstBuf0 c`!
    have hUnch := hUnchangedCell c hc0 (Or.inr hHitDst)
    have hEvNone : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB padMB? c = none := by
      rw [hEvSanEq]
      by_cases hSl : ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
          match sliceE? with
          | none => true
          | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true
      · have hcSl := hSliceOkIff.mp hSl
        have hNotOC : ¬ MathBuf.CoordInOptBox outCropBox c := fun h => hHitDst ⟨h, hcSl⟩
        have hOCF : MathBuf.coordInOptBox outCropBox c = false := by
          cases hB : MathBuf.coordInOptBox outCropBox c with | false => rfl | true =>
          exact absurd ((coordInOptBox_iff outCropBox c).mp hB) hNotOC
        exact evalCopyInputAt_none_of_outCrop_false (inp := sinp.toFuncInput) hEvOC hOCF
      · exact evalCopyInputAt_none_of_slice_false (inp := sinp.toFuncInput) (Bool.eq_false_iff.mpr hSl)
    cases padSym? with
    | some pv =>
      -- Impossible for padded copy! (`srcInp.outputSlice` all none and `srcInp.outputCrop` all unconstrained!)
      exfalso; apply hHitDst
      obtain ⟨hIsPad, padInp, hInpsEq, _⟩ := hPadSpec
      obtain ⟨srcI0, _, o0, _, _, hInps0, ho0, hSrcSl0, hSrcOC0, _, _, _, _, _, _⟩ :=
        (hv.copy_struct sf.orig hfMem copyOp true (hIsPad ▸ hk)).2.2.1 rfl
      have hSinpIsSrc0 : sinp.orig = srcI0 :=
        ((ctx.ha.sanFuncs_props sf hsf).2.2.1 0 sinp srcI0 (by simp [hInpsEq]) (by simp [hInps0])).1
      constructor
      · have hOCRoot : evalPureBox ctx.opEnv.exprFns ctx.rootEnv srcI0.outputCrop = .ok outCropBox := by
          rw [← hSinpIsSrc0, hOrigK, ← hOCEq, ← evalPureBox_agreeOn_scope hOCSafe hInv.hAg0]; exact hEvOC
        obtain ⟨eU, hEvU, hAllU⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := ctx.rootEnv) hSrcOC0
        rw [hEvU, Except.ok.injEq] at hOCRoot; subst eU; exact hAllU c
      · intro d v hdv
        have hdV : d < sliceVals.length := (List.getElem?_eq_some_iff.mp hdv).1
        have hdS : d < sinp.outputSlice.length := by omega
        have hG := hSVGet d sinp.outputSlice[d] (some v) (List.getElem?_eq_getElem hdS) hdv
        have hSh := hSlShape d; rw [← hOrigK, hSinpIsSrc0] at hSh
        cases h1 : sinp.outputSlice[d] with
        | none => rw [h1] at hG; exact False.elim hG
        | some e =>
          rw [List.getElem?_eq_getElem hdS, h1] at hSh
          cases h2 : srcI0.outputSlice[d]? with
          | none => simp [h2] at hSh
          | some os? =>
            have hN := List.all_eq_true.mp hSrcSl0 os? (List.mem_of_getElem? h2)
            rw [h2] at hSh; cases os? with | none => simp at hSh | some _ => simp at hN
    | none =>
      dsimp only; rw [hEvNone]
      refine ⟨fun _ h => by simp at h, fun _ => hUnch, fun _ hSlSan hOCSan _ => ?_⟩
      exfalso; apply hHitDst
      rw [hEvOC] at hOCSan
      exact ⟨(coordInOptBox_iff outCropBox c).mp hOCSan, hSliceOkIff.mp hSlSan⟩

/-- Single copy-edge completeness (progress): given `CompleteCtx`, `PreFuncInputsDone`, and a
    heap `curSt` framed on `dstBuf0` relative to `st`, `emitCopyEdge` terminates with `.ok curSt'`. -/
theorem emitCopyEdge_step_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st curSt : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {padSym? : Option Var}
    (hPadSpec : match padSym? with
      | none => isPadded = false
      | some pv => isPadded = true ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ pv = padInp.orig.buffer)
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hObR : ctx.ap.scopeBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR)
    (hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c)
    (hDstProps :
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
        dstBuf0.rank = ob0.rank ∧
        (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
        (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
        NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
        (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
      (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
        live b.sym = some info ∧ dstBuf0 = info.curBuf))
    (hCurFrame :
      curSt.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
      ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
        ∃ a_c, curSt.heap.get? dstId = some a_c ∧ a_c.alive = a₀.alive) :
    ∃ curSt' : RuntimeState, EvalStmt ctx.rtEnv env curSt (emitCopyEdge ctx.ap copyOp o sinp padSym?) (.ok curSt') := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨k, hkI, hgkI⟩ := List.getElem_of_mem hsinp
  have hkO : k < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
  obtain ⟨hOrigK, hLenB, hLenIC, hLenOC, hLenOS, hSlShape, hICSafe, hOCSafe, hSlSafe, hBSafe, _, hEqC⟩ :=
    (ctx.ha.sanFuncs_props sf hsf).2.2.1 k sinp sf.orig.inputs[k]
      (by rw [List.getElem?_eq_getElem hkI, hgkI]) (List.getElem?_eq_getElem hkO)
  obtain ⟨hICEq, hOCEq, hSlEq, _, hpOrigOS, hpOrigOC⟩ := hEqC.1 ctx.hSan
  have hSinpMemOrig : sinp.orig ∈ sf.orig.inputs := hOrigK ▸ List.getElem_mem hkO
  obtain ⟨bd, hfbd, hDimsNd, _, hDimsLe, hInOutValid⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hDstRankEq : dstBuf0.rank = bd.dims.length := by
    rcases hDstProps with ⟨j, ob0, hj, hob0, hRk, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
    · obtain ⟨_, _, _, hCOut⟩ := ctx.hExt.2.2.2.2.2.2.2.2.2.2.2
      rw [hRk]; exact (hCOut j o.buffer bd ob0 hj hfbd hob0).1
    · rw [hfbd, Option.some.injEq] at hfb; subst b
      exact (hInv.hLiveProps bd info (hbdMem.2 ▸ hfbd) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  -- Evaluate `sinp.inputCrop`, `sinp.outputCrop`, `sinp.outputSlice` at `env` from `cctx.hCopyPure`!
  obtain ⟨hCopyInputs, hCopyPad⟩ := cctx.hCopyPure sf.orig hfMem copyOp isPadded hk
  obtain ⟨⟨icOrig, hICOrig⟩, ⟨ocOrig, hOCOrig⟩, hSlOrigEv, hBndOrigEv⟩ := hCopyInputs sinp.orig hSinpMemOrig
  have hEvIC : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok icOrig := by
    rw [evalPureBox_agreeOn_scope hICSafe hInv.hAg0, hICEq, ← hOrigK]; exact hICOrig
  have hEvOC : evalPureBox ctx.opEnv.exprFns env sinp.outputCrop = .ok ocOrig := by
    rw [evalPureBox_agreeOn_scope hOCSafe hInv.hAg0, hOCEq, ← hOrigK]; exact hOCOrig
  obtain ⟨sliceVals, hEvOSOrig⟩ := evalOptIntExprList_of_all_ok (hOrigK ▸ hpOrigOS) hSlOrigEv
  have hEvOS : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} sinp.outputSlice = .ok (sliceVals, {}) := by
    rw [evalOptIntExprList_agreeOn ctx.opEnv.exprFns (fun _ => false) {} sinp.outputSlice
      (fun v hv0 => hInv.hAg0 v (hSlSafe.2.2 v hv0)), hSlEq, ← hOrigK]
    exact hEvOSOrig
  -- Lookup `srcBuf0` and optional `padBuf?`!
  obtain ⟨bs, srcBuf0, hfbs, hLkSrc, hSrcRk, hSrcCM, _, hSrcCls⟩ :=
    hInv.lookupCopyBuf hLiveComp hsf hComp hSinpMemOrig
  have hbsMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbs
  have hPadLookup : ∃ padBuf? : Option BufferVal,
      (match padSym? with
       | none => padBuf? = none
       | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
           (inputSymForUse ctx.ap pv).id < ctx.ap.nextVarId ∧
           ∃ (bp : BufferExpr), ctx.spec.findBuffer? pv = some bp ∧ pb.rank = bp.dims.length ∧
             CoordMapInRange pb ∧
             ((∃ k : Nat, ctx.spec.inputs[k]? = some pv ∧ ctx.inBufs[k]? = some pb) ∨
              (∃ cb : ConstBuffer, bp.constant = some cb ∧ pb = BufferVal.ofConst cb) ∨
              (IsInternalBuf ctx.spec bp ∧ ∃ info, live bp.sym = some info ∧ pb = info.fullBuf))) := by
    cases padSym? with
    | none => exact ⟨none, rfl⟩
    | some pv =>
      obtain ⟨_, padInp, hInpsEq, rfl⟩ := hPadSpec
      have hPadMemO : padInp.orig ∈ sf.orig.inputs := by
        have hL := (ctx.ha.sanFuncs_props sf hsf).2.1
        have h1O : 1 < sf.orig.inputs.length := by simp [hInpsEq] at hL; omega
        have hEq1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp sf.orig.inputs[1]
          (by simp [hInpsEq]) (List.getElem?_eq_getElem h1O)).1
        exact hEq1 ▸ List.getElem_mem h1O
      obtain ⟨bp, pb, hfbp, hLkP, hPRk, hPCM, _, hPCls⟩ := hInv.lookupCopyBuf hLiveComp hsf hComp hPadMemO
      have hbpMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
      have hPLt : (inputSymForUse ctx.ap padInp.orig.buffer).id < ctx.ap.nextVarId := by
        rw [← hbpMem.2]; exact inputSymForUse_lt_nextVarId ctx.ha hbpMem.1
      exact ⟨some pb, pb, hLkP, rfl, hPLt, bp, hfbp, hPRk, hPCM, hPCls⟩
  obtain ⟨padBuf?, hPadInfo⟩ := hPadLookup
  have hLkPadSimple : match (generalizing := false) padSym? with
      | none => padBuf? = none
      | some pv => ∃ pb, env.lookupBuf (inputSymForUse ctx.ap pv) = some pb ∧ padBuf? = some pb ∧
          (inputSymForUse ctx.ap pv).id < ctx.ap.nextVarId := by
    cases padSym? with | none => exact hPadInfo | some pv => obtain ⟨pb, h1, h2, h3, _⟩ := hPadInfo; exact ⟨pb, h1, h2, h3⟩
  -- Define the view buffers matching `emitCopyEdge_mk`!
  set dstRank := (ctx.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
  set hasInCrop := !edgeInputCropImplied o dstRank sinp.orig
  set hasOutCrop := sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
  set hasOutSlice := sinp.outputSlice.any Option.isSome
  set srcFinalBuf := if hasInCrop then srcBuf0.cropBuffer icOrig else srcBuf0
  set dstAfterCropBuf := if hasOutCrop then dstBuf0.cropBuffer ocOrig else dstBuf0
  set dstFinalBuf := if hasOutSlice then dstAfterCropBuf.sliceBuffer sliceVals else dstAfterCropBuf
  set srcX := sinp.bounds.map (fun iv => iv.min.getD (.const 0))
  -- Build `execCopyStmt_complete`!
  have hPts := ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp isPadded hk).1 sinp hsinp
  have hPureSrcX : isPureExprList srcX = true := by
    have hAux : ∀ bs' : BoxExpr, (∀ iv ∈ bs', ∃ e, iv.min = some e ∧ isPureExpr e = true) →
        isPureExprList (bs'.map fun iv => iv.min.getD (.const 0)) = true := by
      intro bs'; induction bs' with
      | nil => intro _; rfl
      | cons iv br ih =>
        intro hp; obtain ⟨e, hm, hpe⟩ := hp iv List.mem_cons_self
        simp only [List.map_cons, hm, Option.getD_some, isPureExprList, Bool.and_eq_true]
        exact ⟨hpe, ih (fun x hx => hp x (List.mem_cons_of_mem _ hx))⟩
    exact hAux sinp.bounds (fun iv hiv => by obtain ⟨e, hm, _, _⟩ := hPts iv hiv; exact ⟨e, hm, ((hBSafe iv hiv).1 e hm).1⟩)
  suffices ∃ curSt', execCopyStmt ctx.opEnv.exprFns (fun _ => true) env curSt srcFinalBuf srcX dstFinalBuf o.dims padBuf? = .ok curSt' by
    obtain ⟨curSt', hExec⟩ := this
    exact ⟨curSt', emitCopyEdge_mk hsf hk ho hsinp hLkSrc hLkDst hLkPadSimple hEvIC hEvOC hEvOS hExec⟩
  apply execCopyStmt_complete hPureSrcX
  by_cases hSkip : (dstFinalBuf.isEmpty || dstFinalBuf.isNull) = true
  · exact Or.inl hSkip
  · right
    simp only [Bool.or_eq_true, not_or] at hSkip
    have hDFNE : dstFinalBuf.isEmpty = false := Bool.eq_false_iff.mpr hSkip.1
    have hDFNN : dstFinalBuf.isNull = false := Bool.eq_false_iff.mpr hSkip.2
    -- Since `dstFinalBuf.isNull = false`, its backing must be `.alloc dstId` matching `dstBuf0`!
    have hDstNb : NonBroadcast dstBuf0 := by
      rcases hDstProps with ⟨_, _, _, _, _, _, _, hNb, _, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
      · exact hNb
      · exact (hInv.hLiveProps b info (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hDstCM : CoordMapInRange dstBuf0 := by
      rcases hDstProps with ⟨_, _, _, _, _, _, _, _, hCM, _⟩ | ⟨b, info, hfb, _, hLv, rfl⟩
      · exact hCM
      · exact (hInv.hLiveProps b info (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb).2 ▸ hfb) hLv).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hOCLen : ocOrig.length ≤ dstBuf0.rank := by
      have := (evalPureBox_getElem?_ok hEvOC).1
      have := (hInOutValid sinp.orig hSinpMemOrig).1
      rw [← hOrigK] at hLenOC; omega
    have hDACNb : NonBroadcast dstAfterCropBuf := by
      dsimp only [dstAfterCropBuf]; split
      · exact cropBuffer_nonBroadcast hDstNb ocOrig
      · exact hDstNb
    have hDACCM : CoordMapInRange dstAfterCropBuf := by
      dsimp only [dstAfterCropBuf]; split
      · exact coordMapInRange_cropBuffer hDstCM ocOrig
      · exact hDstCM
    have hDACRk : dstAfterCropBuf.rank = dstBuf0.rank := by
      dsimp only [dstAfterCropBuf]; split
      · exact cropBuffer_rank dstBuf0 ocOrig
      · rfl
    obtain ⟨hSVLen, hSVGet⟩ := (evalOptIntExprList_getElem_iff hSlSafe.1).mp hEvOS
    have hSVShape : ∀ d : Nat, (sinp.outputSlice[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome := by
      intro d
      by_cases hd : d < sinp.outputSlice.length
      · have hdV : d < sliceVals.length := by omega
        have hG := hSVGet d sinp.outputSlice[d] sliceVals[d] (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem hdV)
        rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem hdV]
        cases h1 : sinp.outputSlice[d] with
        | none => rw [h1] at hG; cases h2 : sliceVals[d] with | none => rfl | some _ => rw [h2] at hG; exact False.elim hG
        | some e => rw [h1] at hG; cases h2 : sliceVals[d] with | none => rw [h2] at hG; exact False.elim hG | some _ => rfl
      · simp only [List.getElem?_eq_none (by omega : sinp.outputSlice.length ≤ d),
            List.getElem?_eq_none (by omega : sliceVals.length ≤ d)]; rfl
    have hSVLenLe : sliceVals.length ≤ dstAfterCropBuf.rank := by
      have := (hInOutValid sinp.orig hSinpMemOrig).2.1
      rw [← hOrigK] at hLenOS; omega
    have hDFNb : NonBroadcast dstFinalBuf := by
      dsimp only [dstFinalBuf]; split
      · exact (sliceBuffer_props hSVLenLe hDACCM).2.1 hDACNb
      · exact hDACNb
    -- Extract `dstId` from `dstFinalBuf.isNull = false`!
    have hDFBkEqDAC : dstFinalBuf.backing = dstAfterCropBuf.backing ∧
        (hasOutSlice = true → ∀ d v, sliceVals[d]? = some (some v) → (dstAfterCropBuf.dim d).Contains v) := by
      cases hOS : hasOutSlice with
      | false => simp [dstFinalBuf, hOS]
      | true =>
        have hDFEq : dstFinalBuf = dstAfterCropBuf.sliceBuffer sliceVals := by simp [dstFinalBuf, hOS]
        rw [hDFEq]
        have hBk := (sliceBuffer_props hSVLenLe hDACCM).2.2.1
        split at hBk
        · rename_i hAll
          refine ⟨hBk, fun _ d v hdv => ?_⟩
          have hdLt : d < sliceVals.length := (List.getElem?_eq_some_iff.mp hdv).1
          have hMem : (some v, d) ∈ sliceVals.zipIdx := by
            rw [List.mem_iff_getElem]; refine ⟨d, by simp [hdLt], ?_⟩
            rw [List.getElem_zipIdx, Nat.zero_add]
            have hEq : sliceVals[d] = some v := Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hdv])
            simp [hEq]
          exact (DimVal.contains_iff _ _).mp (List.all_eq_true.mp hAll _ hMem)
        · have : dstFinalBuf.backing = .none := by rw [hDFEq, hBk]
          simp [BufferVal.isNull, this, BufBacking.isNone] at hDFNN
    have hDACBkEq0 : dstAfterCropBuf.backing = dstBuf0.backing := by
      have hCases : dstAfterCropBuf.backing = dstBuf0.backing ∨ dstAfterCropBuf.backing = .none := by
        dsimp only [dstAfterCropBuf]; split
        · exact cropBuffer_backing_cases dstBuf0 ocOrig
        · exact Or.inl rfl
      exact hCases.resolve_right (fun hN => by
        have : dstFinalBuf.backing = .none := hDFBkEqDAC.1.trans hN
        simp [BufferVal.isNull, this, BufBacking.isNone] at hDFNN)
    have hDFBkEq0 : dstFinalBuf.backing = dstBuf0.backing := hDFBkEqDAC.1.trans hDACBkEq0
    -- `dstBuf0.backing` must be `.alloc dstId` (cannot be `.none` since `hDFNN`, nor `.const` by `hDstProps`)!
    have hDstBkAlloc : ∃ dstId a₀, dstBuf0.backing = .alloc dstId ∧ st.heap.get? dstId = some a₀ ∧ a₀.alive = true := by
      have h0NN : dstBuf0.backing ≠ .none := fun hN => by
        have : dstFinalBuf.backing = .none := hDFBkEq0.trans hN
        simp [BufferVal.isNull, this, BufBacking.isNone] at hDFNN
      rcases hDstProps with ⟨_, ob0, _, hob0, _, hBkC, hContP, _, _, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
      · have hBkEq := hBkC.resolve_right h0NN
        have hOb0NE : ob0.isEmpty = false := by
          have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
          cases hE : ob0.isEmpty with | false => rfl | true =>
          have hEx : ∃ cF, dstFinalBuf.ContainsCoord cF := by
            by_contra hNo; push Not at hNo
            have := (isEmpty_iff_no_coord hDFNb).mpr hNo; rw [this] at hDFNE; simp at hDFNE
          obtain ⟨cF, hcF⟩ := hEx
          have hcDAC : dstAfterCropBuf.ContainsCoord (if hasOutSlice then insertSlicedCoords sliceVals cF else cF) := by
            cases hOS : hasOutSlice with
            | false => dsimp only [dstFinalBuf] at hcF; simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hcF ⊢; exact hcF
            | true =>
              dsimp only [dstFinalBuf] at hcF; simp only [hOS, ↓reduceIte] at hcF ⊢
              exact ((sliceBuffer_props hSVLenLe hDACCM).2.2.2.2 cF).mp ⟨hcF, hDFBkEqDAC.2 hOS⟩
          have hc0 : dstBuf0.ContainsCoord (if hasOutSlice then insertSlicedCoords sliceVals cF else cF) := by
            dsimp only [dstAfterCropBuf] at hcDAC; split at hcDAC
            · exact ((cropBuffer_containsCoord_and_backing hOCLen (fun d _ _ hgd _ => by
                by_cases hd : d < dstBuf0.dims.length
                · unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hDstNb _ (List.getElem_mem hd)
                · have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega)).1 _).mp hcDAC |>.1
            · exact hcDAC
          exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE _ (hContP _ hc0).2.1)
        obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hOb0NE
        have hLive := ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hob0) hId0
        cases hG : st.heap.get? id0 with
        | none => simp [Heap.isLive, hG] at hLive
        | some a₀ => exact ⟨id0, a₀, hBkEq.trans hId0, hG, by simpa [Heap.isLive, hG] using hLive⟩
      · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
        have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
        have hBkEq := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right h0NN
        obtain ⟨a₀, hG, hAl, _⟩ := hLPD.2.2.1
        exact ⟨infoD.allocId, a₀, hBkEq, hG, hAl⟩
    obtain ⟨dstId, a₀, hDstBk, hGetSt, hAlSt⟩ := hDstBkAlloc
    obtain ⟨aC, hGetC, hAlC⟩ := hCurFrame.2.2 dstId a₀ hDstBk hGetSt
    -- Disjointness of `srcBuf0` and `padBuf?` from `dstId`!
    have hBufDisj : ∀ (inp' : FuncInput) (bv : BufferVal) (b' : BufferExpr),
        inp' ∈ sf.orig.inputs → ctx.spec.findBuffer? inp'.buffer = some b' →
        ((∃ k : Nat, ctx.spec.inputs[k]? = some inp'.buffer ∧ ctx.inBufs[k]? = some bv) ∨
         (∃ cb : ConstBuffer, b'.constant = some cb ∧ bv = BufferVal.ofConst cb) ∨
         (IsInternalBuf ctx.spec b' ∧ ∃ info, live b'.sym = some info ∧ bv = info.fullBuf)) →
        bv.backing ≠ .alloc dstId := by
      intro inp' bv b' hinp' hfb' hCls' hSrcBk
      have hbM' := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
      rcases hDstProps with ⟨j, ob0, _, hob0, _, hBkC, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
      · have hOb0Bk := (hBkC.resolve_right (fun hN => by rw [hN] at hDstBk; simp at hDstBk)).symm.trans hDstBk
        rcases hCls' with ⟨k', _, hInK⟩ | ⟨cb, _, rfl⟩ | ⟨_, info', hLv', rfl⟩
        · exact ctx.hExt.2.2.2.2.2.2.2.2.2.1 bv (List.mem_of_getElem? hInK) ob0 (List.mem_of_getElem? hob0) dstId hSrcBk hOb0Bk
        · simp [BufferVal.ofConst] at hSrcBk
        · have hLP' := hInv.hLiveProps b' info' (hbM'.2 ▸ hfb') hLv'
          rw [hLP'.2.2.2.2.1, BufBacking.alloc.injEq] at hSrcBk; subst dstId
          exact (hInv.live_alloc_disj_ext (hbM'.2 ▸ hfb') hLv').2 ob0 (List.mem_of_getElem? hob0) hOb0Bk
      · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
        have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
        have hIdEq : infoD.allocId = dstId := by
          have hEq := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hDstBk; simp at hDstBk)
          rw [hEq, BufBacking.alloc.injEq] at hDstBk; exact hDstBk
        subst dstId
        rcases hCls' with ⟨k', _, hInK⟩ | ⟨cb, _, rfl⟩ | ⟨_, info', hLv', rfl⟩
        · exact (hInv.live_alloc_disj_ext (hbMD.2 ▸ hfbD) hLvD).1 bv (List.mem_of_getElem? hInK) hSrcBk
        · simp [BufferVal.ofConst] at hSrcBk
        · have hLP' := hInv.hLiveProps b' info' (hbM'.2 ▸ hfb') hLv'
          rw [hLP'.2.2.2.2.1, BufBacking.alloc.injEq] at hSrcBk
          have hSymEq : b'.sym = bD.sym := by
            by_contra hne; exact hInv.hLiveDisj b'.sym bD.sym info' infoD hne hLv' hLvD hSrcBk
          have hProd : ctx.spec.findProducer? inp'.buffer = some sf.orig :=
            (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [ho], by rw [← hbMD.2, ← hSymEq, hbM'.2]⟩
          obtain ⟨i₁, i₂, hi₁, hi₂, hlt⟩ := hv.order_dep sf.orig hfMem sf.orig hfMem ⟨inp', hinp', hProd⟩
          rw [hi₁, Option.some.injEq] at hi₂; omega
    have hDisjS : srcFinalBuf.backing ≠ .alloc dstId := by
      have hC : srcFinalBuf.backing = srcBuf0.backing ∨ srcFinalBuf.backing = .none := by
        by_cases hIC : hasInCrop = true
        · simp only [srcFinalBuf, hIC, ↓reduceIte]; exact cropBuffer_backing_cases srcBuf0 icOrig
        · simp only [srcFinalBuf, hIC]; exact Or.inl rfl
      rcases hC with hEq | hN
      · rw [hEq]; exact hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls
      · rw [hN]; simp
    have hDisjP : ∀ pb, padBuf? = some pb → pb.backing ≠ .alloc dstId := by
      intro pb hpb
      cases padSym? with
      | none => rw [hPadInfo] at hpb; simp at hpb
      | some pv =>
        obtain ⟨pb', _, hEqP, _, bp, hfbp, _, _, hPCls⟩ := hPadInfo
        rw [hEqP, Option.some.injEq] at hpb; subst pb'
        obtain ⟨_, padInp, hInpsEq, rfl⟩ := hPadSpec
        have hPadMemO : padInp.orig ∈ sf.orig.inputs := by
          have hL := (ctx.ha.sanFuncs_props sf hsf).2.1
          have h1O : 1 < sf.orig.inputs.length := by simp [hInpsEq] at hL; omega
          have hEq1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp sf.orig.inputs[1]
            (by simp [hInpsEq]) (List.getElem?_eq_getElem h1O)).1
          exact hEq1 ▸ List.getElem_mem h1O
        exact hBufDisj padInp.orig pb bp hPadMemO hfbp hPCls
    -- Prepare `analyze_mono_reqBox` to prove `cFull ∈ reqBox o.buffer` AND `cSrc ∈ reqBox sinp.orig.buffer`!
    have hExtOutBufs : ∀ v ∈ ctx.spec.outputs, ∃ ob, ctx.rootEnv.lookupBuf v = some ob := by
      intro v hvOut; obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
      have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
      exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.hExt.2.2.1 ctx.hRootEnv j v ctx.outBufs[j]
        (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
    have hLoopSteps : ∀ s, 1 ≤ s → s < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? s = some node →
        ∃ stp : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok stp := by
      intro s hs1 hsLt node hnd; rw [loopNest_get?_eq hs1] at hnd
      obtain ⟨⟨stp, hStp, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hnd); exact ⟨stp, hStp⟩
    have hMonoAll := analyze_mono_reqBox hv cctx.hRun ctx.hSan hExtOutBufs cctx.hReq
    have hMonoR := hMonoAll.2.2.2 hLoopSteps |>.1 r hInv.hr env hInv.hAg0 (fun a ha1 hAnc => (hInv.hAncLV a ha1 hAnc).1)
    have hMonoRaw := hMonoAll.2.2.1 sf hsf
    have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
    obtain ⟨ob0, hOb0, _, _, _⟩ := ctx.ha.scopeBounds_complete 0 h0Lt bd hbdMem.1
    have hOB0M : sf.orig.outputs.mapM (fun o' => ctx.ap.scopeBoundsAt 0 o'.buffer) = some [ob0] := by
      simp [ho, hbdMem.2 ▸ hOb0, bind, Option.bind, pure]
    have hMonoEdge := hMonoRaw [ob0] hOB0M sinp hsinp
    -- Obtain `bd.constant.isNone = true` (since `bd` is produced by `sf`)!
    have hBdNC : bd.constant.isNone = true := by
      cases hcb : bd.constant with | none => rfl | some _ =>
      exact absurd hbdMem.2.symm ((hv.buffers_disjoint_args_lets bd hbdMem.1).2.2 (by simp [hcb]) sf.orig hfMem o (by simp [ho]))
    have hDimSubO := hMonoR bd hbdMem.1 hBdNC obR (hbdMem.2 ▸ hObR)
    -- `srcBuf0.cropBuffer icOrig` properties when `hasInCrop = true`!
    have hDstRankMatch : dstRank = dstBuf0.rank := by
      dsimp only [dstRank]; rw [ctx.ha.spec_eq, hfbd, hDstRankEq]; rfl
    have hSrcICProps : hasInCrop = true →
        (∀ x, (srcBuf0.cropBuffer icOrig).ContainsCoord x ↔ srcBuf0.ContainsCoord x ∧ MathBuf.CoordInOptBox icOrig x) ∧
        (∀ x, (srcBuf0.cropBuffer icOrig).ContainsCoord x →
          (srcBuf0.cropBuffer icOrig).backing = srcBuf0.backing ∧
          curSt.heap.readBuf (srcBuf0.cropBuffer icOrig) x = st.heap.readBuf srcBuf0 x) := by
      intro hHasIC
      have hNotImp : edgeInputCropImplied o bd.dims.length sinp.orig = false := by
        rw [← hDstRankEq, ← hDstRankMatch]; cases hE : edgeInputCropImplied o dstRank sinp.orig
        · rfl
        · dsimp only [hasInCrop] at hHasIC; rw [hE] at hHasIC; cases hHasIC
      obtain ⟨_, _, hContIB, hRdIB⟩ := srcBuf_cropBuffer_props hInv hsf hk ho hfbd hsinp hNotImp hfbs hSrcRk hSrcCls hEvIC
      refine ⟨hContIB, fun x hx => ⟨(hRdIB x hx).1, ?_⟩⟩
      rw [(hRdIB x hx).2 curSt.heap]
      exact readBuf_eq_of_sameOutside_len
        (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hCurFrame.2.1)
        hCurFrame.1 (hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls) x
    -- Now supply the `execCopyStmt_complete` witness!
    refine ⟨dstId, aC, hDFBkEq0.trans hDstBk, hGetC, hAlC.trans hAlSt, hDFNb, hDisjS, hDisjP, ?_⟩
    intro cF hcFAll
    have hcF : dstFinalBuf.ContainsCoord cF :=
      (containsCoord_iff_domain hDFNb cF).mpr ((Box.mem_allCoords_iff _ _).mp hcFAll).2
    let cFull := if hasOutSlice then insertSlicedCoords sliceVals cF else cF
    have hcDAC : dstAfterCropBuf.ContainsCoord cFull := by
      cases hOS : hasOutSlice with
      | false => dsimp only [dstFinalBuf, cFull] at hcF ⊢; simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hcF ⊢; exact hcF
      | true =>
        dsimp only [dstFinalBuf, cFull] at hcF ⊢; simp only [hOS, ↓reduceIte] at hcF ⊢
        exact ((sliceBuffer_props hSVLenLe hDACCM).2.2.2.2 cF).mp ⟨hcF, hDFBkEqDAC.2 hOS⟩
    have hc0 : dstBuf0.ContainsCoord cFull ∧ MathBuf.CoordInOptBox ocOrig cFull := by
      dsimp only [dstAfterCropBuf] at hcDAC
      cases hOC : hasOutCrop with
      | false =>
        simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hcDAC
        obtain ⟨eU, hEvU, hAllU⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) (all_unconstrained_of_any_false hOC)
        rw [hEvU, Except.ok.injEq] at hEvOC; subst eU
        exact ⟨hcDAC, hAllU cFull⟩
      | true =>
        simp only [hOC, ↓reduceIte] at hcDAC
        exact ((cropBuffer_containsCoord_and_backing hOCLen (fun d _ _ hgd _ => by
          by_cases hd : d < dstBuf0.dims.length
          · unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd]; exact hDstNb _ (List.getElem_mem hd)
          · have := (List.getElem?_eq_some_iff.mp hgd).1; unfold BufferVal.rank at hOCLen; omega)).1 cFull).mp hcDAC
    have hcEobR : MathBuf.CoordInOptBox eobR cFull := (hDstDom cFull).mp hc0.1
    -- Show `Box.ContainsCoord (cctx.reqBox o.buffer) cFull` via `hDimSubO`!
    have hcReqO : Box.ContainsCoord (cctx.reqBox o.buffer) cFull := by
      rw [← hbdMem.2]
      obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvObR
      intro d civ hGetC
      have hdLt : d < obR.length := by have := (List.getElem?_eq_some_iff.mp hGetC).1; have := hDimSubO.1; omega
      obtain ⟨oi, hGetO, hEvIv⟩ := hMapE d obR[d] (List.getElem?_eq_getElem hdLt)
      obtain ⟨oi', hEvIv', hSub⟩ := hDimSubO.2 d obR[d] civ (List.getElem?_eq_getElem hdLt) hGetC
      rw [hEvIv, Except.ok.injEq] at hEvIv'; subst oi'
      obtain ⟨hLoC, hHiC⟩ := hcEobR d oi.1 oi.2 hGetO
      rcases hSub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
      · have := hLoC lo h1; have := hHiC hi h2; omega
      · obtain ⟨loA, h1, hle1⟩ := hLoS civ.min rfl; obtain ⟨hiA, h2, hle2⟩ := hHiS civ.max rfl
        exact ⟨Int.le_trans hle1 (hLoC loA h1), Int.le_trans (hHiC hiA h2) hle2⟩
    -- Evaluate `srcX` cleanly at `bindOutputCoords env o.dims cF` using `hBndOrigEv`!
    have hDropCFull : ∀ d : Nat, (dropSlicedCoords sinp.outputSlice cFull).getD d 0 = cF.getD d 0 := by
      intro d
      cases hOS : hasOutSlice with
      | false =>
        simp only [cFull, hOS, Bool.false_eq_true, ↓reduceIte]
        rw [dropSlicedCoords_of_all_none (all_isNone_of_any_isSome_false hOS)]
      | true =>
        simp only [cFull, hOS, ↓reduceIte]
        exact dropSlicedCoords_insertSlicedCoords sinp.outputSlice sliceVals cF hSVLen.symm hSVShape d
    have hDropOrigEq : dropSlicedCoords sinp.outputSlice cFull = dropSlicedCoords sinp.orig.outputSlice cFull :=
      dropSlicedCoords_eq_of_shape cFull (fun idx => by rw [← hOrigK] at hSlShape; exact hSlShape idx)
    have hBindCF : bindOutputCoords env o.dims cF = bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice cFull) :=
      bindOutputCoords_congr env o.dims (fun d _ => (hDropCFull d).symm)
    -- Obtain `cSrc` from `hBndOrigEv` + `evalPureBox_sanBounds_eq`!
    have hOrigBndOk : ∃ cSrc : Coord,
        (sinp.orig.bounds.map fun iv => iv.min.getD (.const 0)).mapM
          (evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice cFull))) = .ok cSrc := by
      have hOrigPts := (hv.copy_struct sf.orig hfMem copyOp isPadded hk).2.1 sinp.orig hSinpMemOrig
      suffices ∀ bs' : BoxExpr, (∀ iv ∈ bs', ∃ e, iv.min = some e) →
          (∀ iv ∈ bs', ∀ e, iv.min = some e → ∃ v : Int,
            evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice cFull)) e = .ok v) →
          ∃ cs, (bs'.map fun iv => iv.min.getD (.const 0)).mapM
            (evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice cFull))) = .ok cs from
        this sinp.orig.bounds (fun iv hiv => let ⟨e, h1, _⟩ := hOrigPts iv hiv; ⟨e, h1⟩) (hBndOrigEv o (by simp [ho]) cFull hcReqO)
      intro bs'; induction bs' with
      | nil => intro _ _; exact ⟨[], by simp [pure, Except.pure]⟩
      | cons iv br ih =>
        intro hp hev; obtain ⟨e, hm⟩ := hp iv List.mem_cons_self
        obtain ⟨v, hv'⟩ := hev iv List.mem_cons_self e hm
        obtain ⟨cr, hcr⟩ := ih (fun x hx => hp x (List.mem_cons_of_mem _ hx)) (fun x hx => hev x (List.mem_cons_of_mem _ hx))
        exact ⟨v :: cr, by simp [hm, hv', hcr, bind, Except.bind, pure, Except.pure]⟩
    obtain ⟨cSrc, hSrcOrigEv⟩ := hOrigBndOk
    -- Bridge `hSrcOrigEv` to `srcX.mapM (evalPureInt ... (bindOutputCoords env o.dims cF)) = .ok cSrc`!
    have hSrcSanEv : srcX.mapM (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims cF)) = .ok cSrc := by
      have hOrigPts := (hv.copy_struct sf.orig hfMem copyOp isPadded hk).2.1 sinp.orig hSinpMemOrig
      have hEvBoxOrig := (pointBox_eval_iff_mapM hOrigPts).mpr hSrcOrigEv
      have hEvBoxSan : evalPureBox ctx.opEnv.exprFns (bindOutputCoords env o.dims cF) sinp.bounds =
          .ok (cSrc.map fun v => (some v, some v)) := by
        rw [hBindCF, hDropOrigEq, evalPureBox_sanBounds_eq ctx.ha ctx.hSan hInv.hAg0 hsf hsinp (by simp [ho]) (dropSlicedCoords sinp.orig.outputSlice cFull)]
        exact hEvBoxOrig
      exact (pointBox_eval_iff_mapM (fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩)).mp hEvBoxSan
    refine ⟨cSrc, hSrcSanEv, ?_⟩
    -- Prove `CopyCellPre curSt srcFinalBuf padBuf? cF cSrc`!
    unfold CopyCellPre
    by_cases hInSF : (!srcFinalBuf.isNull && srcFinalBuf.containsCoord cSrc) = true
    · simp only [hInSF, ↓reduceIte]
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hInSF
      have hcSF : srcFinalBuf.ContainsCoord cSrc := (containsCoord_iff srcFinalBuf cSrc).mp hInSF.2
      -- Obtain `MathBuf.CoordInOptBox icOrig cSrc`, `srcBuf0.ContainsCoord cSrc`, and `curSt.heap.readBuf srcFinalBuf cSrc = st.heap.readBuf srcBuf0 cSrc`!
      have hSrcHit : MathBuf.CoordInOptBox icOrig cSrc ∧ srcBuf0.ContainsCoord cSrc ∧
          curSt.heap.readBuf srcFinalBuf cSrc = st.heap.readBuf srcBuf0 cSrc := by
        cases hIC : hasInCrop with
        | true =>
          dsimp only [srcFinalBuf] at hcSF ⊢; simp only [hIC, ↓reduceIte] at hcSF ⊢
          obtain ⟨hContIB, hRdIB⟩ := hSrcICProps hIC
          exact ⟨((hContIB cSrc).mp hcSF).2, ((hContIB cSrc).mp hcSF).1, (hRdIB cSrc hcSF).2⟩
        | false =>
          dsimp only [srcFinalBuf] at hcSF ⊢; simp only [hIC, Bool.false_eq_true, ↓reduceIte] at hcSF ⊢
          have hImp : edgeInputCropImplied o dstRank sinp.orig = true := by
            cases hE : edgeInputCropImplied o dstRank sinp.orig
            · dsimp only [hasInCrop] at hIC; rw [hE] at hIC; cases hIC
            · rfl
          have hOCRoot : evalPureBox ctx.opEnv.exprFns ctx.rootEnv sinp.orig.outputCrop = .ok ocOrig := by
            rw [hOrigK, ← hOCEq, ← evalPureBox_agreeOn_scope hOCSafe hInv.hAg0]; exact hEvOC
          have hSrcOptOrig : (sinp.orig.bounds.mapM fun iv => match iv.min with
              | some e => (evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice cFull)) e).toOption
              | none => none) = some cSrc :=
            pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := (hv.copy_struct sf.orig hfMem copyOp isPadded hk).2.1 sinp.orig hSinpMemOrig iv hiv; ⟨e, h1⟩) hSrcOrigEv
          obtain ⟨icImp, hEvImp, hcImp⟩ := edgeInputCropImplied_sound hImp hDimsNd (hOrigK ▸ hpOrigOC) hOCRoot hc0.2 hSrcOptOrig
          rw [hICOrig, Except.ok.injEq] at hEvImp; subst icImp
          refine ⟨hcImp, hcSF, readBuf_eq_of_sameOutside_len
            (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hCurFrame.2.1)
            hCurFrame.1 (hBufDisj sinp.orig srcBuf0 bs hSinpMemOrig hfbs hSrcCls) cSrc⟩
      obtain ⟨hcIC, hcS0, hRdSF⟩ := hSrcHit
      rw [hRdSF]
      -- Show `Box.ContainsCoord (cctx.reqBox bs.sym) cSrc` via `copyEdge_src_in_rawIn` + `hMonoEdge`!
      have hInRaw := copyEdge_src_in_rawIn ctx.ha hInv.hAg0 hsf hk ho hInv.hr hInv.hAncLV
        hObR (hbdMem.2 ▸ hOb0) hEvObR hcEobR hsinp
        (by rw [← mapM_map_except]; rw [← hBindCF]; exact hSrcSanEv) hEvIC hcIC
      have hcReqS : Box.ContainsCoord (cctx.reqBox bs.sym) cSrc := by
        intro d civ hGetC
        have hdLt : d < bs.dims.length := by
          have := (List.getElem?_eq_some_iff.mp hGetC).1
          have := cctx.hReq.ranks bs hbsMem.1; omega
        have hRawLen : (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length = bs.dims.length := by
          have hBL : sinp.orig.bounds.length = bs.dims.length := by
            cases isPadded with
            | true =>
              cases padSym? with
              | none => simp at hPadSpec
              | some pv =>
                obtain ⟨_, padInp, hInpsEq, _⟩ := hPadSpec
                have hInpsO : sf.orig.inputs = [sinp.orig, padInp.orig] := by
                  have hL := (ctx.ha.sanFuncs_props sf hsf).2.1
                  rw [hInpsEq] at hL
                  cases hO : sf.orig.inputs with
                  | nil => simp [hO] at hL
                  | cons i0 r0 =>
                    cases r0 with
                    | nil => simp [hO] at hL
                    | cons i1 r1 =>
                      cases r1 with
                      | cons _ _ => simp [hO] at hL
                      | nil =>
                        have h0 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 0 sinp i0 (by simp [hInpsEq]) (by simp [hO])).1
                        have h1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp i1 (by simp [hInpsEq]) (by simp [hO])).1
                        simp [h0, h1]
                exact (hv.copy_srcBounds_len sf.orig hfMem copyOp true hk).1 rfl sinp.orig padInp.orig bs hInpsO hfbs
            | false =>
              exact (hv.copy_srcBounds_len sf.orig hfMem copyOp false hk).2 rfl sinp.orig hSinpMemOrig bs hfbs
          simp [computeInputBounds, SanitizedFuncInput.toFuncInput, hLenB, ← hOrigK, hBL]
        have hdRaw : d < (computeInputBounds sf.toFunc sinp.toFuncInput [ob0]).length := by omega
        obtain ⟨oi, hEvOi, hSubOi⟩ := hMonoEdge d _ civ (List.getElem?_eq_getElem hdRaw) (hbsMem.2.symm ▸ hGetC)
        obtain ⟨h1, h2⟩ := hInRaw d _ oi (List.getElem?_eq_getElem hdRaw) hEvOi
        rcases hSubOi with ⟨lo, hi, hlo, hhi, hlt⟩ | ⟨hLoS, hHiS⟩
        · have := h1 lo hlo; have := h2 hi hhi; omega
        · obtain ⟨loA, hloA, hle1⟩ := hLoS civ.min rfl; obtain ⟨hiA, hhiA, hle2⟩ := hHiS civ.max rfl
          exact ⟨Int.le_trans hle1 (h1 loA hloA), Int.le_trans (h2 hiA hhiA) hle2⟩
      obtain ⟨srcMB, hSrcVM, hDefS⟩ := cctx.hDef bs hbsMem.1
      have hSomeS := (hDefS cSrc hcReqS).2
      -- Match `st.heap.readBuf srcBuf0 cSrc = srcMB.data cSrc` across all 3 source kinds!
      rcases hSrcCls with ⟨kIn, hkIn, hInK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntS, infoS, hLvS, rfl⟩
      · have hVMIn := ctx.hValMap.1 kIn sinp.orig.buffer srcBuf0 hkIn hInK
        rw [← hbsMem.2, hSrcVM, Option.some.injEq] at hVMIn; subst srcMB
        have hRd : st.heap.readBuf srcBuf0 cSrc = (readMathBuf ctx.st₀.heap srcBuf0).data cSrc :=
          congrArg (fun m => m.data cSrc) (ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hInK))
        rw [hRd]; exact hSomeS
      · have hVMC := ctx.hValMap.2.1 bs cb hbsMem.1 hcb
        rw [hSrcVM, Option.some.injEq] at hVMC; subst srcMB
        rw [readBuf_ofConst_eq st.heap cb hcS0]; exact hSomeS
      · have hLP := hInv.hLiveProps bs infoS (hbsMem.2 ▸ hfbs) hLvS
        have hProdSome := hIntS.2.2.2.2
        cases hProd : ctx.spec.findProducer? bs.sym with
        | none => simp [hProd] at hProdSome
        | some prod =>
          obtain ⟨r_anc, inBoxAnc, eInAnc, hAncR, hAncP, hInBoxAnc, hEvInAnc, hDoneAnc⟩ :=
            hPre sinp.orig hSinpMemOrig bs prod hfbs hIntS hProd
          have hReqCur := (pointBox_eval_iff_mapM (fnEnv := ctx.opEnv.exprFns)
            (ρ := bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice cFull))
            (fun iv hiv => let ⟨e, h1, h2, _⟩ := hPts iv hiv; ⟨e, h1, h2⟩)).mpr
            (by rw [← hBindCF]; exact hSrcSanEv)
          have hcReq := pointBox_coordInOptBox cSrc
          have hOBR : sf.orig.outputs.mapM (fun o' => ctx.ap.scopeBoundsAt r o'.buffer) = some [obR] := by
            simp [ho, hObR, bind, Option.bind, pure]
          have hInAnc := input_in_scopeBounds_of_anc ctx.ha hsf hInv.hr (by rw [hComp]; exact LoopNest.Ancestor.refl r)
            hInv.hAncLV hOBR (eOutBoxesR := [eobR]) rfl
            (fun k' ob eob h1 h2 => by cases k' with | zero => simp at h1 h2; subst h1; subst h2; exact hEvObR | succ _ => simp at h1)
            (j := 0) (by simp [ho]) rfl hcEobR hsinp hfbs hIntS.2.1 hIntS.2.2.2.1 hProd hReqCur hEvIC hcReq hcIC
          have hDoneS : done bs.sym cSrc := hDoneAnc cSrc (hInAnc r_anc hAncR hAncP inBoxAnc eInAnc hInBoxAnc hEvInAnc)
          rw [(hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 srcMB hSrcVM).2 cSrc hcS0 hDoneS]; exact hSomeS
    · -- Source missed! If `padBuf? = none`, `True`; if `padBuf? = some pb`, check `pb`!
      simp only [hInSF, Bool.false_eq_true, ↓reduceIte]
      cases padSym? with
      | none => rw [hPadInfo]; trivial
      | some pv =>
        obtain ⟨pb, _, hEqP, _, bp, hfbp, hPRk, hPCM, hPCls⟩ := hPadInfo
        obtain ⟨hIsPad, padInp, hInpsEq, rfl⟩ := hPadSpec
        simp only [hEqP]
        have hbpMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbp
        obtain ⟨srcI0, padI0, o0, pb0, db0, hInps0, ho0, hSrcSl0, _, _, _, _, hfp0, hfd0, hPLeD⟩ :=
          (hv.copy_struct sf.orig hfMem copyOp true (hIsPad ▸ hk)).2.2.1 rfl
        rw [ho, List.cons.injEq] at ho0; rcases ho0 with ⟨rfl, _⟩
        have hSinpIsSrc0 : sinp.orig = srcI0 :=
          ((ctx.ha.sanFuncs_props sf hsf).2.2.1 0 sinp srcI0 (by simp [hInpsEq]) (by simp [hInps0])).1
        have hPadIsPad0 : padInp.orig = padI0 :=
          ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp padI0 (by simp [hInpsEq]) (by simp [hInps0])).1
        have hOSF : hasOutSlice = false := by
          cases hA : hasOutSlice with | false => rfl | true =>
          obtain ⟨x, hx, hxs⟩ := List.any_eq_true.mp hA
          obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hx
          have hSh := hSlShape d; rw [List.getElem?_eq_getElem hd, hgd, ← hOrigK, hSinpIsSrc0] at hSh
          cases hOD : srcI0.outputSlice[d]? with
          | none => rw [hOD] at hSh; cases x with | none => simp at hxs | some _ => simp at hSh
          | some os? =>
            have hN := List.all_eq_true.mp hSrcSl0 os? (List.mem_of_getElem? hOD)
            rw [hOD] at hSh; cases os? with
            | some _ => simp at hN
            | none => cases x with | none => simp at hxs | some _ => simp at hSh
        have hCFullEqCF : cFull = cF := by simp [cFull, hOSF]
        rw [hCFullEqCF] at hcReqO hcEobR
        -- Prove `Box.ContainsCoord (cctx.reqBox bp.sym) cF` from `hCopyPad`!
        have hcReqP : Box.ContainsCoord (cctx.reqBox bp.sym) cF := by
          intro d ivP hGetP
          have hdLt : d < bp.dims.length := by have := (List.getElem?_eq_some_iff.mp hGetP).1; have := cctx.hReq.ranks bp hbpMem.1; omega
          have hdLtO : d < (cctx.reqBox o.buffer).length := by
            have hR := cctx.hReq.ranks bd hbdMem.1; rw [hbdMem.2] at hR
            rw [hPadIsPad0] at hfbp; rw [hfp0, Option.some.injEq] at hfbp; subst pb0
            rw [hfbd, Option.some.injEq] at hfd0; subst db0; omega
          have hSub := hCopyPad hIsPad o (by simp [ho]) padInp.orig (by simp [hInps0, hPadIsPad0])
            d (cctx.reqBox o.buffer)[d] ivP (List.getElem?_eq_getElem hdLtO) (hbpMem.2.symm ▸ hGetP)
          obtain ⟨hLoO, hHiO⟩ := hcReqO d (cctx.reqBox o.buffer)[d] (List.getElem?_eq_getElem hdLtO)
          rcases hSub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hLoS, hHiS⟩
          · simp at h1 h2; subst lo; subst hi; omega
          · obtain ⟨loA, h1, hle1⟩ := hLoS ivP.min rfl; obtain ⟨hiA, h2, hle2⟩ := hHiS ivP.max rfl
            simp at h1 h2; subst loA; subst hiA; exact ⟨Int.le_trans hle1 hLoO, Int.le_trans hHiO hle2⟩
        obtain ⟨padMB, hPadVM, hDefP⟩ := cctx.hDef bp hbpMem.1
        obtain ⟨hcPM, hSomeP⟩ := hDefP cF hcReqP
        have hRdSameP : curSt.heap.readBuf pb cF = st.heap.readBuf pb cF :=
          readBuf_eq_of_sameOutside_len
            (by simpa [BufferVal.allocId?, BufBacking.allocId?, hDstBk] using hCurFrame.2.1)
            hCurFrame.1 (hBufDisj padInp.orig pb bp (by rw [hInps0, hPadIsPad0]; simp) hfbp hPCls) cF
        rcases hPCls with ⟨kP, hkP, hPK⟩ | ⟨cb, hcb, rfl⟩ | ⟨hIntP, infoP, hLvP, rfl⟩
        · have hVMP := ctx.hValMap.1 kP padInp.orig.buffer pb hkP hPK
          rw [← hbpMem.2, hPadVM, Option.some.injEq] at hVMP; subst padMB
          have hRdEq : curSt.heap.readBuf pb cF = (readMathBuf ctx.st₀.heap pb).data cF :=
            hRdSameP.trans (congrArg (fun m => m.data cF) (ctx.inBuf_read_eq hInv.hFrame (List.mem_of_getElem? hPK)))
          rw [hRdEq]
          have hNNP : pb.isNull = false := by
            cases hN : pb.isNull with | false => rfl | true =>
            have hBkN : pb.backing = .none := by
              cases hB : pb.backing with
              | none => rfl
              | const _ => simp [BufferVal.isNull, hB, BufBacking.isNone] at hN
              | alloc _ => simp [BufferVal.isNull, hB, BufBacking.isNone] at hN
            simp [readMathBuf, Heap.readBuf, hBkN] at hSomeP
          exact ⟨by simp [hNNP, (containsCoord_iff pb cF).mpr hcPM], hSomeP⟩
        · have hVMC := ctx.hValMap.2.1 bp cb hbpMem.1 hcb
          rw [hPadVM, Option.some.injEq] at hVMC; subst padMB
          have hcCB : (BufferVal.ofConst cb).ContainsCoord cF := hcPM
          have hcCBb : (BufferVal.ofConst cb).containsCoord cF = true := (containsCoord_iff (BufferVal.ofConst cb) cF).mpr hcCB
          rw [hRdSameP, readBuf_ofConst_eq st.heap cb hcCB]
          exact ⟨by rw [hcCBb]; simp [BufferVal.isNull, BufferVal.ofConst, BufBacking.isNone], hSomeP⟩
        · have hLPP := hInv.hLiveProps bp infoP (hbpMem.2 ▸ hfbp) hLvP
          have hProdSome := hIntP.2.2.2.2
          cases hProdP : ctx.spec.findProducer? bp.sym with
          | none => simp [hProdP] at hProdSome
          | some prodP =>
            have hPadMemO : padInp.orig ∈ sf.orig.inputs := by rw [hInps0, hPadIsPad0]; simp
            obtain ⟨r_anc, padBoxAnc, ePadAnc, hAncR, hAncP, hPadBoxAnc, hEvPadAnc, hDoneAnc⟩ :=
              hPre padInp.orig hPadMemO bp prodP hfbp hIntP hProdP
            have hPadAnc := pad_in_scopeBounds_of_anc ctx.ha hsf (hIsPad ▸ hk) ho hInpsEq hInv.hr
              (by rw [hComp]; exact LoopNest.Ancestor.refl r) hInv.hAncLV hObR hEvObR
              hcEobR hfbp hIntP.2.1 hIntP.2.2.2.1 hProdP
            obtain ⟨allocBox, eAllocBox, hAllocBox, hEvAlloc, hFullIff⟩ := hLPP.2.2.2.2.2.2.2.2.2.1
            obtain ⟨_, _, _, hStAncR⟩ := hInv.hLiveSound bp.sym infoP hLvP
            have hStAncP : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bp.sym) (ctx.ap.resolved.computeAt prodP.id) :=
              LoopNest.Ancestor.trans (hv.storeAt_internal_valid bp hIntP.1 hIntP.2.1 hIntP.2.2.1 hIntP.2.2.2.1 prodP hProdP).2.1
                (hv.func_scopes_valid prodP ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP).1).2.2
            have hcFullP : infoP.fullBuf.ContainsCoord cF :=
              (hFullIff cF).mpr (hPadAnc (ctx.ap.resolved.storeAt bp.sym) hStAncR hStAncP allocBox eAllocBox hAllocBox hEvAlloc)
            have hDoneP : done bp.sym cF := hDoneAnc cF (hPadAnc r_anc hAncR hAncP padBoxAnc ePadAnc hPadBoxAnc hEvPadAnc)
            have hNNP : infoP.fullBuf.isNull = false := by simp [BufferVal.isNull, hLPP.2.2.2.2.1, BufBacking.isNone]
            rw [hRdSameP, (hLPP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 padMB hPadVM).2 cF hcFullP hDoneP]
            exact ⟨by simp [hNNP, (containsCoord_iff infoP.fullBuf cF).mpr hcFullP], hSomeP⟩

/-! ### Section 4b Part 2: `emitCopy` & `emitFunc` Soundness and Completeness -/

/-- Helper: look up the destination buffer view and its `SimInv` domain/classification
    for any single-output copy `SanitizedFunc` computed at scope `r`. -/
theorem SimInv.lookupCopyDst {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r) :
    ∃ (dstBuf0 : BufferVal) (obR : BoxExpr) (eobR : List (Option Int × Option Int)),
      env.lookupBuf o.buffer = some dstBuf0 ∧
      ctx.ap.scopeBoundsAt r o.buffer = some obR ∧
      evalPureBox ctx.opEnv.exprFns env obR = .ok eobR ∧
      (∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c) ∧
      ((∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
          dstBuf0.rank = ob0.rank ∧
          (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
          (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
          NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
          (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
        (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
          live b.sym = some info ∧ dstBuf0 = info.curBuf)) := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  obtain ⟨bd, hfbd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hProd : ctx.spec.findProducer? o.buffer = some sf.orig :=
    (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, by simp [ho], rfl⟩
  by_cases hExt : o.buffer ∈ ctx.spec.outputs
  · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hExt
    have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
    obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, _, hCM, hInj, hDom, _⟩ :=
      hInv.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
    obtain ⟨obR, eobR, hObR, hEvObR, hIff⟩ := hDom ⟨sf.orig, hProd, by rw [hComp]; exact LoopNest.Ancestor.refl r⟩
    exact ⟨curOb, obR, eobR, hLk, hObR, hEvObR, hIff,
      Or.inl ⟨j, ctx.outBufs[j], by rw [List.getElem?_eq_getElem hj, hgj], List.getElem?_eq_getElem hjB,
        hRk, hBkC, hContP, hNb, hCM, hInj⟩⟩
  · have hNotIn : bd.sym ∉ ctx.spec.inputs := fun hin =>
      let ⟨_, _, _, hNoProd⟩ := hv.inputs_valid bd.sym hin
      hNoProd sf.orig hfMem o (by simp [ho]) hbdMem.2.symm
    have hNotConst : bd.constant.isNone = true := by
      cases hcb : bd.constant with | none => rfl | some _ =>
      exact absurd hbdMem.2.symm ((hv.buffers_disjoint_args_lets bd hbdMem.1).2.2 (by simp [hcb]) sf.orig hfMem o (by simp [ho]))
    have hInt : IsInternalBuf ctx.spec bd :=
      ⟨hbdMem.1, hNotIn, hbdMem.2.symm ▸ hExt, hNotConst, by simp [hbdMem.2, hProd]⟩
    have hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bd.sym) r := by
      rw [← hComp]
      exact LoopNest.Ancestor.trans
        (hv.storeAt_internal_valid bd hbdMem.1 hNotIn (hbdMem.2.symm ▸ hExt) hNotConst sf.orig (hbdMem.2.symm ▸ hProd)).2.1
        (hv.func_scopes_valid sf.orig hfMem).2.2
    have hLvSome := hLiveComp bd hInt hStAnc
    cases hLv : live bd.sym with
    | none => simp [hLv] at hLvSome
    | some info =>
      have hLP := hInv.hLiveProps bd info (hbdMem.2 ▸ hfbd) hLv
      obtain ⟨obR, eobR, hObR, hEvObR, hIff⟩ :=
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 ⟨sf.orig, hbdMem.2.symm ▸ hProd, by rw [hComp]; exact LoopNest.Ancestor.refl r⟩
      exact ⟨info.curBuf, obR, eobR, hbdMem.2 ▸ hLP.2.2.2.2.2.2.2.2.2.2.1,
        hbdMem.2 ▸ hObR, hEvObR, hIff, Or.inr ⟨bd, info, hfbd, hInt, hLv, rfl⟩⟩

/-- Post-copy `SimInv` + `FuncPostDone` update: given a final state `st'` framed on `[dstBuf0]`
    relative to `st` where every coordinate in `dstBuf0` reads `outMB.data c`, restores `SimInv`
    with `done'` extended across `eobR` for `o.buffer`. -/
theorem SimInv.afterCopyUpdate {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (_hsf : sf ∈ ctx.ap.sanFuncs)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {dstBuf0 : BufferVal} {obR : BoxExpr} {eobR : List (Option Int × Option Int)}
    (hLkDst : env.lookupBuf o.buffer = some dstBuf0)
    (hObR : ctx.ap.scopeBoundsAt r o.buffer = some obR)
    (hEvObR : evalPureBox ctx.opEnv.exprFns env obR = .ok eobR)
    (hDstDom : ∀ c : Coord, dstBuf0.ContainsCoord c ↔ MathBuf.CoordInOptBox eobR c)
    (hDstProps :
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some o.buffer ∧ ctx.outBufs[j]? = some ob0 ∧
        dstBuf0.rank = ob0.rank ∧
        (dstBuf0.backing = ob0.backing ∨ dstBuf0.backing = .none) ∧
        (∀ c, dstBuf0.ContainsCoord c → dstBuf0.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ dstBuf0.toAllocCoord c = ob0.toAllocCoord c) ∧
        NonBroadcast dstBuf0 ∧ CoordMapInRange dstBuf0 ∧
        (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage dstBuf0 a.dims)) ∨
      (∃ b info, ctx.spec.findBuffer? o.buffer = some b ∧ IsInternalBuf ctx.spec b ∧
        live b.sym = some info ∧ dstBuf0 = info.curBuf))
    (hFrameSt :
      st'.heap.allocs.length = st.heap.allocs.length ∧
      Heap.SameOutside (dstBuf0.allocId?.toList) st.heap st'.heap ∧
      ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
        ∃ a₁, st'.heap.get? dstId = some a₁ ∧
          a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
          ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key)
    (hOutMatch : ∀ outMB : MathBuf, ctx.valMap o.buffer = some outMB →
      ∀ c : Coord, dstBuf0.ContainsCoord c → st'.heap.readBuf dstBuf0 c = outMB.data c) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hLen', hSO', hAllocUpd⟩ := hFrameSt
  -- Update `HeapFrame ctx.outBufs ctx.st₀.heap st'.heap`!
  have hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap st'.heap := by
    constructor
    · intro id a0 hNotOut hg0
      have hgSt := hInv.hFrame.1 id a0 hNotOut hg0
      apply hSO' id a0 _ hgSt
      intro hInDst
      cases hbkD : dstBuf0.backing with
      | none | const _ => simp [BufferVal.allocId?, BufBacking.allocId?, hbkD] at hInDst
      | alloc dstId =>
        simp only [BufferVal.allocId?, BufBacking.allocId?, hbkD, Option.toList_some, List.mem_singleton] at hInDst
        subst dstId
        rcases hDstProps with ⟨_, ob0, _, hob0, _, hBkC, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
        · have hOb0Bk : ob0.backing = .alloc id :=
            (hBkC.resolve_right (fun hN => by rw [hN] at hbkD; simp at hbkD)).symm.trans hbkD
          exact hNotOut (List.mem_filterMap.mpr ⟨ob0, List.mem_of_getElem? hob0, by simp [BufferVal.allocId?, BufBacking.allocId?, hOb0Bk]⟩)
        · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
          have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
          have hIdEq : infoD.allocId = id := by
            have hEq := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1.resolve_right (fun hN => by rw [hN] at hbkD; simp at hbkD)
            rw [hEq, BufBacking.alloc.injEq] at hbkD; exact hbkD
          have hLt0 : id.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
          rw [← hIdEq] at hLt0; have := hLPD.1; omega
    · intro ob id a0 hob hbkOb hg0
      obtain ⟨aSt, hgSt, hD1, hE1, hS1, hAl1, hC1⟩ := hInv.hFrame.2 ob id a0 hob hbkOb hg0
      by_cases hDstId : dstBuf0.backing = .alloc id
      · obtain ⟨a₁, hg1, hD2, hE2, hS2, hAl2, hC2⟩ := hAllocUpd id aSt hDstId hgSt
        refine ⟨a₁, hg1, hD2.trans hD1, hE2.trans hE1, hS2.trans hS1, hAl2.trans hAl1, fun key hNotW => ?_⟩
        have hNotW0 : ¬ CellInWrittenRegion [dstBuf0] id aSt.dims key := by
          rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩
          simp only [List.mem_singleton] at hbW; subst bW
          rcases hDstProps with ⟨_, ob0, _, hob0, _, _, hContP, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
          · obtain ⟨hBkEq, hcOb0, hMapEq⟩ := hContP cW hcW
            have hOb0NE : ob0.isEmpty = false := by
              have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
              cases hE : ob0.isEmpty with | false => rfl | true =>
              exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE cW hcOb0)
            exact hNotW ⟨ob0, List.mem_of_getElem? hob0, hBkEq.symm.trans hDstId, hOb0NE, cW, hcOb0, by rw [← hD1, ← hMapEq]; exact hFoldW⟩
          · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
            have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
            have hBkEq := (hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW).1
            rw [hBkEq, BufBacking.alloc.injEq] at hDstId
            have hLt0 : id.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
            rw [← hDstId] at hLt0; have := hLPD.1; omega
        rw [hC2 key hNotW0]; exact hC1 key hNotW
      · have hNotInD : id ∉ dstBuf0.allocId?.toList := by
          cases hbkD : dstBuf0.backing with
          | none | const _ => simp [BufferVal.allocId?, BufBacking.allocId?, hbkD]
          | alloc id' =>
            simp only [BufferVal.allocId?, BufBacking.allocId?, hbkD, Option.toList_some, List.mem_singleton]
            intro hEq; subst hEq; exact hDstId hbkD
        exact ⟨aSt, hSO' id aSt hNotInD hgSt, hD1, hE1, hS1, hAl1, hC1⟩
  let done' : DonePred := fun v c => done v c ∨ (o.buffer = v ∧ MathBuf.CoordInOptBox eobR c)
  refine ⟨done', ?_, ?_, by omega⟩
  · refine
      { hr := hInv.hr
        hHeapLen := by have := hInv.hHeapLen; omega
        hFrame := hFrame'
        hAg0 := hInv.hAg0
        hAncLV := hInv.hAncLV
        hHoist := hInv.hHoist
        hExtIn := hInv.hExtIn
        hConst := hInv.hConst
        hExtOut := ?_
        hLiveSound := hInv.hLiveSound
        hLiveProps := ?_
        hLiveDisj := hInv.hLiveDisj }
    · -- `hExtOut`
      intro j v ob0 hj hob0
      obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, hDoneOld⟩ :=
        hInv.hExtOut j v ob0 hj hob0
      refine ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, fun mb hmb c hcOb0 hDone' => ?_⟩
      -- Helper: if `o.buffer = v ∧ curOb.ContainsCoord c`, `st'.heap.readBuf ob0 c = mb.data c`!
      have hWriteHit : o.buffer = v → curOb.ContainsCoord c → st'.heap.readBuf ob0 c = mb.data c := by
        intro hoV hcCur
        rw [hoV, hLk, Option.some.injEq] at hLkDst; subst dstBuf0
        obtain ⟨hBkEq, _, hMapEq⟩ := hContP c hcCur
        rw [← readBuf_view_eq st'.heap hcCur hBkEq hcOb0 hMapEq]
        exact hOutMatch mb (hoV.symm ▸ hmb) c hcCur
      -- Helper: if `¬ (o.buffer = v ∧ curOb.ContainsCoord c)`, `st'.heap.readBuf ob0 c = st.heap.readBuf ob0 c`!
      have hReadSame : ¬ (o.buffer = v ∧ curOb.ContainsCoord c) → st'.heap.readBuf ob0 c = st.heap.readBuf ob0 c := by
        intro hNotHit
        have hOb0NE : ob0.isEmpty = false := by
          have hNb0 : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
          cases hE : ob0.isEmpty with | false => rfl | true =>
          exact False.elim ((isEmpty_iff_no_coord hNb0).mp hE c hcOb0)
        obtain ⟨id0, hId0⟩ := ctx.hExt.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) hOb0NE
        have hL0 := ctx.hExt.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id0 hId0
        cases hg0 : ctx.st₀.heap.get? id0 with
        | none => simp [Heap.isLive, hg0] at hL0
        | some a0 =>
          obtain ⟨aSt, hgSt, hD1, _, _, _, _⟩ := hInv.hFrame.2 ob0 id0 a0 (List.mem_of_getElem? hob0) hId0 hg0
          by_cases hDstId : dstBuf0.backing = .alloc id0
          · obtain ⟨a₁, hg1, hD2, _, _, hAl2, hC2⟩ := hAllocUpd id0 aSt hDstId hgSt
            have hNotW : ¬ CellInWrittenRegion [dstBuf0] id0 aSt.dims (foldCoord aSt.dims (ob0.toAllocCoord c)) := by
              rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩
              simp only [List.mem_singleton] at hbW; subst bW
              rcases hDstProps with ⟨jD, ob0D, hjD, hob0D, _, _, hContPD, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
              · obtain ⟨hBkEqD, hc0D, hMapEqD⟩ := hContPD cW hcW
                have hjEq : jD = j := by
                  by_contra hne
                  exact ctx.hExt.2.2.2.2.2.2.2.2.2.2.1 jD j ob0D ob0 id0 hne hob0D hob0 (hBkEqD.symm.trans hDstId) hId0
                subst jD
                rw [hob0, Option.some.injEq] at hob0D; subst ob0D
                rw [hj, Option.some.injEq] at hjD
                rw [← hjD, hLk, Option.some.injEq] at hLkDst; subst dstBuf0
                rw [hMapEqD, hD1] at hFoldW
                have hEqC := ctx.hExt.2.2.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id0 a0 hId0 hg0 cW c hc0D hcOb0 hFoldW
                exact hNotHit ⟨hjD.symm, (ContainsCoord_congr curOb (fun d hd => hEqC d (hRk ▸ hd))).mp hcW⟩
              · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
                have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
                have hBkEq := (hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW).1
                rw [hBkEq, BufBacking.alloc.injEq] at hDstId
                have hLt0 : id0.id < ctx.st₀.heap.allocs.length := (List.getElem?_eq_some_iff.mp hg0).1
                rw [← hDstId] at hLt0; have := hLPD.1; omega
            unfold Heap.readBuf
            rw [(containsCoord_iff ob0 c).mpr hcOb0, hId0]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg1, hgSt, hAl2]
            cases aSt.alive with
            | false => rfl
            | true => simp only [Alloc.read, hD2]; exact hC2 _ hNotW
          · have hNotInD : id0 ∉ dstBuf0.allocId?.toList := by
              cases hbkD : dstBuf0.backing with
              | none | const _ => simp [BufferVal.allocId?, BufBacking.allocId?, hbkD]
              | alloc id' =>
                simp only [BufferVal.allocId?, BufBacking.allocId?, hbkD, Option.toList_some, List.mem_singleton]
                intro hEq; subst hEq; exact hDstId hbkD
            have hg1 := hSO' id0 aSt hNotInD hgSt
            unfold Heap.readBuf
            rw [(containsCoord_iff ob0 c).mpr hcOb0, hId0]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg1, hgSt]
      rcases hDone' with hOld | ⟨hoV, hcE⟩
      · by_cases hHit : o.buffer = v ∧ curOb.ContainsCoord c
        · exact hWriteHit hHit.1 hHit.2
        · rw [hReadSame hHit]; exact hDoneOld mb hmb c hcOb0 hOld
      · have hcCur : curOb.ContainsCoord c := by
          rw [hoV, hLk, Option.some.injEq] at hLkDst; subst dstBuf0; exact (hDstDom c).mpr hcE
        exact hWriteHit hoV hcCur
    · -- `hLiveProps`
      intro b info hfb hLv
      have hLP := hInv.hLiveProps b info hfb hLv
      obtain ⟨aSt, hgSt, hAlSt, hDSt, hESt, hSSt⟩ := hLP.2.2.1
      have hAlloc' : ∃ a₁, st'.heap.get? info.allocId = some a₁ ∧ a₁.alive = true ∧
          a₁.dims = info.allocDims ∧ a₁.elemSize = info.elemSize ∧ a₁.storage = info.storage := by
        by_cases hDstId : dstBuf0.backing = .alloc info.allocId
        · obtain ⟨a₁, hg1, hD2, hE2, hS2, hAl2, _⟩ := hAllocUpd info.allocId aSt hDstId hgSt
          exact ⟨a₁, hg1, hAl2.trans hAlSt, hD2.trans hDSt, hE2.trans hESt, hS2.trans hSSt⟩
        · have hNotInD : info.allocId ∉ dstBuf0.allocId?.toList := by
            cases hbkD : dstBuf0.backing with
            | none | const _ => simp [BufferVal.allocId?, BufBacking.allocId?, hbkD]
            | alloc id' =>
              simp only [BufferVal.allocId?, BufBacking.allocId?, hbkD, Option.toList_some, List.mem_singleton]
              intro hEq; subst hEq; exact hDstId hbkD
          exact ⟨aSt, hSO' info.allocId aSt hNotInD hgSt, hAlSt, hDSt, hESt, hSSt⟩
      refine ⟨hLP.1, by have := hLP.2.1; omega, hAlloc', hLP.2.2.2.1, hLP.2.2.2.2.1,
        hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ?_⟩
      intro mb hmb
      obtain ⟨hValOld, hDoneOld⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 mb hmb
      have hCellCases : ∀ c : Coord, info.fullBuf.ContainsCoord c →
          (o.buffer = b.sym ∧ info.curBuf.ContainsCoord c → st'.heap.readBuf info.fullBuf c = mb.data c) ∧
          (¬ (o.buffer = b.sym ∧ info.curBuf.ContainsCoord c) → st'.heap.readBuf info.fullBuf c = st.heap.readBuf info.fullBuf c) := by
        intro c hcFull
        constructor
        · rintro ⟨hoB, hcCur⟩
          rw [hoB, hLP.2.2.2.2.2.2.2.2.2.2.1, Option.some.injEq] at hLkDst; subst dstBuf0
          obtain ⟨hBkEq, _, hMapEq⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 c hcCur
          rw [← readBuf_view_eq st'.heap hcCur (hBkEq.trans hLP.2.2.2.2.1.symm) hcFull hMapEq]
          exact hOutMatch mb (hoB.symm ▸ hmb) c hcCur
        · intro hNotHit
          by_cases hDstId : dstBuf0.backing = .alloc info.allocId
          · obtain ⟨a₁, hg1, hD2, _, _, hAl2, hC2⟩ := hAllocUpd info.allocId aSt hDstId hgSt
            have hNotW : ¬ CellInWrittenRegion [dstBuf0] info.allocId aSt.dims (foldCoord aSt.dims (info.fullBuf.toAllocCoord c)) := by
              rintro ⟨bW, hbW, _, _, cW, hcW, hFoldW⟩
              simp only [List.mem_singleton] at hbW; subst bW
              rcases hDstProps with ⟨_, ob0D, _, hob0D, _, _, hContPD, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
              · obtain ⟨hBkEqD, _, _⟩ := hContPD cW hcW
                exact (hInv.live_alloc_disj_ext hfb hLv).2 ob0D (List.mem_of_getElem? hob0D) (hBkEqD.symm.trans hDstId)
              · have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
                have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
                have hBkEq := (hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW).1
                rw [hBkEq, BufBacking.alloc.injEq] at hDstId
                have hSymEq : bD.sym = b.sym := by
                  by_contra hne; exact hInv.hLiveDisj bD.sym b.sym infoD info hne hLvD hLv hDstId
                rw [hSymEq, hLv, Option.some.injEq] at hLvD; subst infoD
                obtain ⟨_, hcFullW, hMapEqW⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 cW hcW
                rw [hMapEqW, hDSt] at hFoldW
                have hEqC := hLP.2.2.2.2.2.2.2.2.1 cW c hcFullW hcFull hFoldW
                have hcCur' : info.curBuf.ContainsCoord c :=
                  (ContainsCoord_congr info.curBuf (fun d hd => hEqC d (by rw [hLP.2.2.2.1, ← hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hd))).mp hcW
                exact hNotHit ⟨hbMD.2.symm.trans hSymEq, hcCur'⟩
            unfold Heap.readBuf
            rw [(containsCoord_iff info.fullBuf c).mpr hcFull, hLP.2.2.2.2.1]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg1, hgSt, hAl2, hAlSt, Alloc.read, hD2]
            exact hC2 _ hNotW
          · have hNotInD : info.allocId ∉ dstBuf0.allocId?.toList := by
              cases hbkD : dstBuf0.backing with
              | none | const _ => simp [BufferVal.allocId?, BufBacking.allocId?, hbkD]
              | alloc id' =>
                simp only [BufferVal.allocId?, BufBacking.allocId?, hbkD, Option.toList_some, List.mem_singleton]
                intro hEq; subst hEq; exact hDstId hbkD
            have hg1 := hSO' info.allocId aSt hNotInD hgSt
            unfold Heap.readBuf
            rw [(containsCoord_iff info.fullBuf c).mpr hcFull, hLP.2.2.2.2.1]
            simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, hg1, hgSt]
      constructor
      · intro c hcFull
        by_cases hW : o.buffer = b.sym ∧ info.curBuf.ContainsCoord c
        · exact Or.inr ((hCellCases c hcFull).1 hW)
        · rw [(hCellCases c hcFull).2 hW]; exact hValOld c hcFull
      · intro c hcFull hDone'
        rcases hDone' with hOld | ⟨hoB, hcE⟩
        · by_cases hW : o.buffer = b.sym ∧ info.curBuf.ContainsCoord c
          · exact (hCellCases c hcFull).1 hW
          · rw [(hCellCases c hcFull).2 hW]; exact hDoneOld c hcFull hOld
        · have hcCur : info.curBuf.ContainsCoord c := by
            rw [hoB, hLP.2.2.2.2.2.2.2.2.2.2.1, Option.some.injEq] at hLkDst; subst dstBuf0; exact (hDstDom c).mpr hcE
          exact (hCellCases c hcFull).1 ⟨hoB, hcCur⟩
  · -- `FuncPostDone`
    refine ⟨fun _ _ h => Or.inl h, fun o' ho' => ?_⟩
    rw [ho, List.mem_singleton] at ho'; subst o'
    exact ⟨obR, eobR, hObR, hEvObR, fun c hc => Or.inr ⟨rfl, hc⟩⟩

/-- Helper: evaluate a single-dim cropped `BoxExpr` (all other dims unconstrained) when the cropped
    dim `[lo, hi]` evaluates to `[vLo, vHi]` containing `c.getD d 0`. -/
theorem evalPureBox_singleCrop_contains {fnEnv : PureExprEnv} {ρ : Env} {c : Coord} :
    ∀ (offset d : Nat) (crop : BoxExpr) (vLo vHi : Int),
      (∀ k iv, crop[k]? = some iv → offset + k ≠ d → isUnconstrainedInterval iv = true) →
      (∀ k iv, crop[k]? = some iv → offset + k = d →
        evalPureInterval fnEnv ρ iv = .ok (some vLo, some vHi) ∧ vLo ≤ c.getD d 0 ∧ c.getD d 0 ≤ vHi) →
      ∃ eBox : List (Option Int × Option Int),
        evalPureBox fnEnv ρ crop = .ok eBox ∧
        ∀ (k : Nat) (lo? hi? : Option Int), eBox[k]? = some (lo?, hi?) →
          (∀ lo, lo? = some lo → lo ≤ c.getD (offset + k) 0) ∧
          (∀ hi, hi? = some hi → c.getD (offset + k) 0 ≤ hi)
  | _, _, [], _, _, _, _ => ⟨[], by simp [evalPureBox, pure, Except.pure], fun _ _ _ h => by simp at h⟩
  | offset, d, iv :: rest, vLo, vHi, hUnc, hAtD => by
    obtain ⟨eR, hEvR, hInR⟩ := evalPureBox_singleCrop_contains (offset + 1) d rest vLo vHi
      (fun k iv' hk hne => hUnc (k + 1) iv' (by simpa using hk) (by omega))
      (fun k iv' hk heq => hAtD (k + 1) iv' (by simpa using hk) (by omega))
    by_cases hEq : offset = d
    · obtain ⟨hEv0, hLo, hHi⟩ := hAtD 0 iv rfl (by omega)
      refine ⟨(some vLo, some vHi) :: eR, ?_, fun k lo? hi? hk => ?_⟩
      · simp only [evalPureBox, List.mapM_cons, hEv0, bind, Except.bind, pure, Except.pure] at hEvR ⊢; rw [hEvR]
      · cases k with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hk
          rcases hk with ⟨rfl, rfl⟩
          subst hEq
          simp only [Nat.add_zero, Option.some.injEq]
          exact ⟨fun _ h => h ▸ hLo, fun _ h => h ▸ hHi⟩
        | succ k' =>
          have hStep : offset + (k' + 1) = offset + 1 + k' := by omega
          rw [hStep]; exact hInR k' lo? hi? (by simpa using hk)
    · have hU := hUnc 0 iv rfl (by omega)
      simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
      have hEv0 : evalPureInterval fnEnv ρ iv = .ok (none, none) := by
        simp [evalPureInterval, hU.1, hU.2, bind, Except.bind]
      refine ⟨(none, none) :: eR, ?_, fun k lo? hi? hk => ?_⟩
      · simp only [evalPureBox, List.mapM_cons, hEv0, bind, Except.bind, pure, Except.pure] at hEvR ⊢; rw [hEvR]
      · cases k with
        | zero => simp at hk; rcases hk with ⟨rfl, rfl⟩; simp
        | succ k' =>
          have hStep : offset + (k' + 1) = offset + 1 + k' := by omega
          rw [hStep]; exact hInR k' lo? hi? (by simpa using hk)

/-- For an unpadded external-output copy, `RootChecksOk` + `classifyExtOutputCopy_spec`
    guarantee that every coordinate `c` in `ob0` is covered by some sanitized input edge `sinp ∈ sf.inputs`
    satisfying slice, outputCrop, and `edgeInputCropImplied` at `env`. -/
theorem classifyExtOutputCopy_cover_edge {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} (hInv : SimInv ctx r env live done st)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} (hk : sf.orig.kind = .copy copyOp false)
    {o : FuncOutput} (ho : sf.orig.outputs = [o])
    {j : Nat} {ob0 : BufferVal}
    (hj : ctx.spec.outputs[j]? = some o.buffer) (hob0 : ctx.outBufs[j]? = some ob0)
    {c : Coord} (hcOb0 : ob0.ContainsCoord c) :
    ∃ sinp ∈ sf.inputs,
      ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
        match sliceE? with
        | none => true
        | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true ∧
      (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with
       | .ok box => MathBuf.coordInOptBox box c
       | .error _ => false) = true ∧
      edgeInputCropImplied o ob0.rank sinp.toFuncInput = true := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  have hExtO : o.buffer ∈ ctx.spec.outputs := List.mem_of_getElem? hj
  obtain ⟨bd, hfbd, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o (by simp [ho])
  have hbdMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbd
  have hOb0Rk : ob0.rank = bd.dims.length := by
    obtain ⟨_, _, _, hCOut⟩ := ctx.hExt.2.2.2.2.2.2.2.2.2.2.2
    exact (hCOut j o.buffer bd ob0 hj hfbd hob0).1
  have hOb0Nb : NonBroadcast ob0 := fun d hd => ctx.hExt.2.2.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) d hd
  have hOb0NE : ob0.isEmpty = false := by
    cases hE : ob0.isEmpty with | false => rfl | true =>
    exact False.elim ((isEmpty_iff_no_coord hOb0Nb).mp hE c hcOb0)
  obtain ⟨_, cov, hCovEq, hCls⟩ :=
    ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp false hk).2.2 rfl o bd ho hExtO hfbd
  have hProp := classifyExtOutputCopy_spec hCls
  -- Helper: root bounds `obRoot` for `o.buffer` evaluate to `[(ob0.dim d).min, (ob0.dim d).max]`,
  -- and are bounded (`some L, some R`) at every `d < bd.dims.length`.
  have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
  have hBdNotIn : bd.sym ∉ ctx.spec.inputs := fun hin =>
    let ⟨_, _, _, hNoProd⟩ := hv.inputs_valid bd.sym hin
    hNoProd sf.orig hfMem o (by simp [ho]) hbdMem.2.symm
  obtain ⟨obRoot, hObRoot, hLenRoot, hSafeRoot, hBndRoot⟩ := ctx.ha.scopeBounds_complete 0 h0Lt bd hbdMem.1
  cases cov with
  | direct =>
    obtain ⟨inp0, hMapEq, hOCUnc, hSlNone, hICUnc⟩ := hProp
    cases hInps : sf.inputs with
    | nil => simp [hInps] at hMapEq
    | cons sinp rest =>
      cases rest with
      | cons _ _ => simp [hInps] at hMapEq
      | nil =>
        simp only [hInps, List.map_cons, List.map_nil, List.cons.injEq, and_true] at hMapEq
        subst inp0
        obtain ⟨eOC, hEvOC, hAllOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) hOCUnc
        dsimp only [SanitizedFuncInput.toFuncInput] at hEvOC hSlNone
        refine ⟨sinp, by simp, ?_, ?_, ?_⟩
        · rw [List.all_eq_true]; intro p hp
          obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
          have hidx' : idx < sinp.outputSlice.length := by simpa using hidx
          rcases p with ⟨s?, d'⟩
          rw [List.getElem_zipIdx, Prod.mk.injEq] at hgp
          have hN := List.all_eq_true.mp hSlNone s? (by rw [← hgp.1]; exact List.getElem_mem hidx')
          cases s? with | none => rfl | some _ => simp at hN
        · rw [hEvOC]; exact (coordInOptBox_iff eOC c).mpr (hAllOC c)
        · simp [edgeInputCropImplied, hICUnc]
  | stackDim d sliceExprs =>
    obtain ⟨hdLt, hMapLen, hAllSt⟩ := hProp
    have hdRoot : d < obRoot.length := by omega
    have hBndD := List.all_eq_true.mp (hBndRoot hBdNotIn) obRoot[d] (List.getElem_mem hdRoot)
    simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBndD
    obtain ⟨⟨L, hL⟩, ⟨R, hR⟩⟩ := hBndD
    have hRootD : obRoot[d]? = some ⟨some L, some R⟩ := by
      rw [List.getElem?_eq_getElem hdRoot]
      rcases hIv : obRoot[d] with ⟨m1, m2⟩
      rw [hIv] at hL hR; dsimp only at hL hR; rw [hL, hR]
    obtain ⟨vals, hValsLen, hValsEv, hValsCov⟩ :=
      ctx.hChecks.extCopy_stack sf hsf copyOp o d sliceExprs hk ho (ctx.ha.spec_eq.symm ▸ hExtO) hCovEq
        obRoot L R (hbdMem.2 ▸ hObRoot) hRootD j ob0 (ctx.ha.spec_eq.symm ▸ hj) hob0 hOb0NE
    have hdOb0 : d < ob0.dims.length := by unfold BufferVal.rank at hOb0Rk; omega
    have hCD : (ob0.dim d).min ≤ c.getD d 0 ∧ c.getD d 0 ≤ (ob0.dim d).max := by
      have hC := hcOb0 d ob0.dims[d] (List.getElem?_eq_getElem hdOb0)
      have hNe0 : ob0.dims[d].stride ≠ 0 := hOb0Nb _ (List.getElem_mem hdOb0)
      have hDimEq : ob0.dim d = ob0.dims[d] := by unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdOb0]; rfl
      rw [hDimEq]; exact hC.resolve_left hNe0
    obtain ⟨i, hiV, hgiV⟩ := List.getElem_of_mem (hValsCov (c.getD d 0) hCD.1 hCD.2)
    have hiS : i < sf.inputs.length := by simp at hMapLen; omega
    have hiE : i < sliceExprs.length := by omega
    let sinp := sf.inputs[i]
    obtain ⟨hOCUnc, hICUnc, hExSl⟩ := hAllSt i sinp.toFuncInput sliceExprs[i]
      (by rw [List.getElem?_map, List.getElem?_eq_getElem hiS]; rfl) (List.getElem?_eq_getElem hiE)
    obtain ⟨_, hSlD, hSlOther⟩ := extractSingleSlice_spec hExSl
    dsimp only [SanitizedFuncInput.toFuncInput] at hSlD hSlOther
    have hEvSanE : evalPureInt ctx.opEnv.exprFns ctx.sanEnv sliceExprs[i] = .ok (c.getD d 0) :=
      hValsEv i sliceExprs[i] (c.getD d 0) (List.getElem?_eq_getElem hiE) (by rw [List.getElem?_eq_getElem hiV, hgiV])
    have hiO : i < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
    obtain ⟨_, _, _, _, _, _, _, _, hSlSafe, _, _, _⟩ :=
      (ctx.ha.sanFuncs_props sf hsf).2.2.1 i sinp sf.orig.inputs[i] (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiO)
    have hEvEnvE : evalPureInt ctx.opEnv.exprFns env sliceExprs[i] = .ok (c.getD d 0) := by
      have hPureE : isPureExpr sliceExprs[i] = true ∧ exprHasNoBufField sliceExprs[i] = true ∧
          ∀ v, exprMentionsVar v sliceExprs[i] = true → OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v := by
        have hMem : some sliceExprs[i] ∈ sinp.outputSlice := List.mem_of_getElem? hSlD
        have hAuxP : ∀ xs : List (Option Expr), isPureExprOptList xs = true → some sliceExprs[i] ∈ xs → isPureExpr sliceExprs[i] = true := by
          intro xs; induction xs with
          | nil => intro _ h; simp at h
          | cons a r ih => intro hp hm; cases a with
            | none => simp only [isPureExprOptList] at hp; exact ih hp (by simp at hm; exact hm)
            | some e =>
              simp only [isPureExprOptList, Bool.and_eq_true] at hp
              simp only [List.mem_cons, Option.some.injEq] at hm
              rcases hm with hEq | hr
              · rw [hEq]; exact hp.1
              · exact ih hp.2 hr
        have hAuxNB : ∀ xs : List (Option Expr), exprHasNoBufFieldOptList xs = true → some sliceExprs[i] ∈ xs → exprHasNoBufField sliceExprs[i] = true := by
          intro xs; induction xs with
          | nil => intro _ h; simp at h
          | cons a r ih => intro hp hm; cases a with
            | none => simp only [exprHasNoBufFieldOptList] at hp; exact ih hp (by simp at hm; exact hm)
            | some e =>
              simp only [exprHasNoBufFieldOptList, Bool.and_eq_true] at hp
              simp only [List.mem_cons, Option.some.injEq] at hm
              rcases hm with hEq | hr
              · rw [hEq]; exact hp.1
              · exact ih hp.2 hr
        have hAuxM : ∀ xs : List (Option Expr), some sliceExprs[i] ∈ xs → ∀ v, exprMentionsVar v sliceExprs[i] = true → exprMentionsVarOptList v xs = true := by
          intro xs; induction xs with
          | nil => intro h; simp at h
          | cons a r ih => intro hm v hv'; cases a with
            | none => simp only [exprMentionsVarOptList]; exact ih (by simp at hm; exact hm) v hv'
            | some e =>
              simp only [exprMentionsVarOptList, Bool.or_eq_true]
              simp only [List.mem_cons, Option.some.injEq] at hm
              rcases hm with hEq | hr
              · rw [← hEq]; exact Or.inl hv'
              · exact Or.inr (ih hr v hv')
        exact ⟨hAuxP _ hSlSafe.1 hMem, hAuxNB _ hSlSafe.2.1 hMem, fun v hv' => hSlSafe.2.2 v (hAuxM _ hMem v hv')⟩
      rw [evalPureInt_agreeOn_scope hPureE hInv.hAg0]; exact hEvSanE
    obtain ⟨eOC, hEvOC, hAllOC⟩ := evalPureBox_of_all_unconstrained (fnEnv := ctx.opEnv.exprFns) (env := env) hOCUnc
    dsimp only [SanitizedFuncInput.toFuncInput] at hEvOC
    refine ⟨sinp, List.getElem_mem hiS, ?_, ?_, ?_⟩
    · rw [List.all_eq_true]; intro p hp
      obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
      have hidx' : idx < sinp.outputSlice.length := by simpa using hidx
      rcases p with ⟨s?, idx'⟩
      rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq] at hgp
      rcases hgp with ⟨hsEq, rfl⟩
      by_cases hEq : idx = d
      · subst hEq
        have hsSome : s? = some sliceExprs[i] := Option.some.inj (by rw [← hsEq, ← List.getElem?_eq_getElem hidx', hSlD])
        rw [hsSome]; dsimp only; rw [hEvEnvE]; exact beq_self_eq_true _
      · have hsN := hSlOther idx s? (by rw [List.getElem?_eq_getElem hidx', hsEq]) hEq
        rw [hsN]
    · rw [hEvOC]; exact (coordInOptBox_iff eOC c).mpr (hAllOC c)
    · simp [edgeInputCropImplied, hICUnc]
  | concatDim d ranges =>
    obtain ⟨hdLt, hMapLen, vd, hVd, hAllCc⟩ := hProp
    have hdRoot : d < obRoot.length := by omega
    have hBndD := List.all_eq_true.mp (hBndRoot hBdNotIn) obRoot[d] (List.getElem_mem hdRoot)
    simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBndD
    obtain ⟨⟨L, hL⟩, ⟨R, hR⟩⟩ := hBndD
    have hRootD : obRoot[d]? = some ⟨some L, some R⟩ := by
      rw [List.getElem?_eq_getElem hdRoot]
      rcases hIv : obRoot[d] with ⟨m1, m2⟩
      rw [hIv] at hL hR; dsimp only at hL hR; rw [hL, hR]
    obtain ⟨evalRanges, hRLen, hREv, hRCov⟩ :=
      ctx.hChecks.extCopy_concat sf hsf copyOp o d ranges hk ho (ctx.ha.spec_eq.symm ▸ hExtO) hCovEq
        obRoot L R (hbdMem.2 ▸ hObRoot) hRootD j ob0 (ctx.ha.spec_eq.symm ▸ hj) hob0 hOb0NE
    have hdOb0 : d < ob0.dims.length := by unfold BufferVal.rank at hOb0Rk; omega
    have hCD : (ob0.dim d).min ≤ c.getD d 0 ∧ c.getD d 0 ≤ (ob0.dim d).max := by
      have hC := hcOb0 d ob0.dims[d] (List.getElem?_eq_getElem hdOb0)
      have hNe0 : ob0.dims[d].stride ≠ 0 := hOb0Nb _ (List.getElem_mem hdOb0)
      have hDimEq : ob0.dim d = ob0.dims[d] := by unfold BufferVal.dim; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdOb0]; rfl
      rw [hDimEq]; exact hC.resolve_left hNe0
    obtain ⟨q, hqMem, hqLo, hqHi⟩ := hRCov (c.getD d 0) hCD.1 hCD.2
    obtain ⟨i, hiQ, hgiQ⟩ := List.getElem_of_mem hqMem
    have hiS : i < sf.inputs.length := by simp at hMapLen; omega
    have hiR : i < ranges.length := by omega
    let sinp := sf.inputs[i]
    obtain ⟨hSlNone, hExCr, hCcImp⟩ := hAllCc i sinp.toFuncInput ranges[i]
      (by rw [List.getElem?_map, List.getElem?_eq_getElem hiS]; rfl) (List.getElem?_eq_getElem hiR)
    obtain ⟨_, hCrD, hCrOther⟩ := extractSingleCrop_spec hExCr
    dsimp only [SanitizedFuncInput.toFuncInput] at hCrD hCrOther
    obtain ⟨hEvSanLo, hEvSanHi⟩ := hREv i ranges[i] q (List.getElem?_eq_getElem hiR) (by rw [List.getElem?_eq_getElem hiQ, hgiQ])
    have hiO : i < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
    obtain ⟨_, _, _, _, _, _, _, hOCSafe, _, _, _, _⟩ :=
      (ctx.ha.sanFuncs_props sf hsf).2.2.1 i sinp sf.orig.inputs[i] (List.getElem?_eq_getElem hiS) (List.getElem?_eq_getElem hiO)
    have hSafeD := hOCSafe ⟨some ranges[i].1, some ranges[i].2⟩ (List.mem_of_getElem? hCrD)
    have hEvEnvLo : evalPureInt ctx.opEnv.exprFns env ranges[i].1 = .ok q.1 := by
      rw [evalPureInt_agreeOn_scope (hSafeD.1 _ rfl) hInv.hAg0]; exact hEvSanLo
    have hEvEnvHi : evalPureInt ctx.opEnv.exprFns env ranges[i].2 = .ok q.2 := by
      rw [evalPureInt_agreeOn_scope (hSafeD.2 _ rfl) hInv.hAg0]; exact hEvSanHi
    obtain ⟨eOC, hEvOC, hInOC⟩ := evalPureBox_singleCrop_contains (fnEnv := ctx.opEnv.exprFns) (ρ := env) (c := c)
      0 d sinp.outputCrop q.1 q.2
      (fun k iv hk' hne => hCrOther k iv hk' (by omega))
      (fun k iv hk' heq => by
        have hkd : k = d := by omega
        subst hkd; rw [hCrD, Option.some.injEq] at hk'; subst iv
        exact ⟨by simp [evalPureInterval, hEvEnvLo, hEvEnvHi, bind, Except.bind, Except.map], hqLo, hqHi⟩)
    refine ⟨sinp, List.getElem_mem hiS, ?_, ?_, ?_⟩
    · rw [List.all_eq_true]; intro p hp
      obtain ⟨idx, hidx, hgp⟩ := List.getElem_of_mem hp
      have hidx' : idx < sinp.outputSlice.length := by simpa using hidx
      rcases p with ⟨s?, d'⟩
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgp
      have hSlNone' : sinp.outputSlice.all Option.isNone = true := hSlNone
      have hN := List.all_eq_true.mp hSlNone' s? (by rw [← hgp.1]; exact List.getElem_mem hidx')
      cases s? with | none => rfl | some _ => simp at hN
    · rw [hEvOC]; exact (coordInOptBox_iff eOC c).mpr (fun k lo? hi? hk' => by simpa using hInOC k lo? hi? hk')
    · unfold edgeInputCropImplied
      split
      · rfl
      · rw [hOb0Rk, hExCr]; dsimp only; rw [hVd]; simp [hSlNone, hCcImp]

/-- **Soundness of `emitFunc` for `.copy` (both padded and unpadded / multi-input)**. -/
theorem emitCopy_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    (hEval : EvalStmt ctx.rtEnv env st (emitFunc ctx.ap sf) (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  have hOutLen := (hv.copy_struct sf.orig hfMem copyOp isPadded hk).1
  cases hOuts : sf.orig.outputs with
  | nil => simp [hOuts] at hOutLen
  | cons o restO =>
    cases restO with
    | cons _ _ => simp [hOuts] at hOutLen
    | nil =>
      obtain ⟨dstBuf0, obR, eobR, hLkDst, hObR, hEvObR, hDstDom, hDstProps⟩ :=
        hInv.lookupCopyDst hLiveComp hsf hOuts hComp
      -- Extract functional valuation `inMBs` and `outMB` from `ctx.hValMap`!
      obtain ⟨inMBs, hInMBLen, hInMBGet, hOutFunc⟩ := ctx.hValMap.2.2 sf.orig hfMem
      rw [hk] at hOutFunc
      obtain ⟨outMB0, hOutMB0, hOutData0⟩ := hOutFunc o (by simp [hOuts])
      have hTrivFrame :
          st.sems = st.sems ∧ st.trace = st.trace ∧ st.nextTraceToken = st.nextTraceToken ∧
          st.heap.allocs.length = st.heap.allocs.length ∧
          Heap.SameOutside (dstBuf0.allocId?.toList) st.heap st.heap ∧
          ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
            ∃ a_c, st.heap.get? dstId = some a_c ∧
              a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
              ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key :=
        ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _, fun _ a₀ _ hg => ⟨a₀, hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩⟩
      cases isPadded with
      | true =>
        obtain ⟨srcInp, padInp, sb, hInpsEq, _, _⟩ :=
          ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp true hk).2.1 rfl
        have hEmitEq : emitFunc ctx.ap sf = emitCopyEdge ctx.ap copyOp o srcInp (some padInp.orig.buffer) := by
          unfold emitFunc; simp [hk, hOuts, hInpsEq]
        rw [hEmitEq] at hEval
        obtain ⟨_, _, _, hLen', hSO', hAllocUpd, hCellPost⟩ :=
          emitCopyEdge_step_sound hInv hLiveComp hsf hk hOuts hComp hPre (by simp [hInpsEq])
            (padSym? := some padInp.orig.buffer) ⟨rfl, padInp, hInpsEq, rfl⟩
            hLkDst hObR hEvObR hDstDom hDstProps hTrivFrame hEval
        -- Unpack `sf.orig.inputs = [srcInp.orig, padInp.orig]` and `inMBs = [srcMB, padMB]`!
        have hOrigLen : sf.orig.inputs.length = 2 := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; simp [hInpsEq] at this; omega
        cases hInO : sf.orig.inputs with
        | nil => simp [hInO] at hOrigLen
        | cons i0 r0 =>
          cases r0 with
          | nil => simp [hInO] at hOrigLen
          | cons i1 r1 =>
            cases r1 with
            | cons _ _ => simp [hInO] at hOrigLen
            | nil =>
              have hEq0 : srcInp.orig = i0 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 0 srcInp i0 (by simp [hInpsEq]) (by simp [hInO])).1
              have hEq1 : padInp.orig = i1 := ((ctx.ha.sanFuncs_props sf hsf).2.2.1 1 padInp i1 (by simp [hInpsEq]) (by simp [hInO])).1
              obtain ⟨srcMB, hSrcVM, hMB0⟩ := hInMBGet 0 i0 (by simp [hInO])
              obtain ⟨padMB, hPadVM, hMB1⟩ := hInMBGet 1 i1 (by simp [hInO])
              cases hMBs : inMBs with
              | nil => simp [hMBs] at hInMBLen; omega
              | cons m0 rm0 =>
                cases rm0 with
                | nil => simp [hMBs] at hInMBLen; omega
                | cons m1 rm1 =>
                  cases rm1 with
                  | cons _ _ => simp [hMBs] at hInMBLen; omega
                  | nil =>
                    simp only [hMBs, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.some.injEq] at hMB0 hMB1
                    subst m0; subst m1
                    apply hInv.afterCopyUpdate hsf hOuts hLkDst hObR hEvObR hDstDom hDstProps ⟨hLen', hSO', hAllocUpd⟩
                    intro outMB hOutMB c hc0
                    rw [hOutMB0, Option.some.injEq] at hOutMB; subst outMB
                    have hP := hCellPost srcMB (some padMB) (hEq0.symm ▸ hSrcVM) ⟨padMB, hEq1.symm ▸ hPadVM, rfl⟩ c hc0
                    rw [hOutData0 c, hInO, hMBs]
                    simpa [evalCopyFuncAt, hEq0, hEq1] using hP
      | false =>
        have hEmitEq : emitFunc ctx.ap sf = Stmt.mkBlock (sf.inputs.map fun sinp => emitCopyEdge ctx.ap copyOp o sinp none) := by
          unfold emitFunc; simp [hk, hOuts]
        rw [hEmitEq, evalStmt_mkBlock_iff] at hEval
        -- Induct over prefix/suffix split `sf.inputs = pref ++ suff`!
        -- State the fold invariant parameterized over `pref`, `suff`, `curSt`!
        have hFold : ∀ (pref suff : List SanitizedFuncInput) (curSt : RuntimeState),
            sf.inputs = pref ++ suff →
            (curSt.sems = st.sems ∧ curSt.trace = st.trace ∧ curSt.nextTraceToken = st.nextTraceToken ∧
             curSt.heap.allocs.length = st.heap.allocs.length ∧
             Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
             ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
               ∃ a_c, curSt.heap.get? dstId = some a_c ∧
                 a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
                 ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key) →
            (∀ c : Coord, dstBuf0.ContainsCoord c →
              let accPref := ((sf.orig.inputs.zip inMBs).take pref.length).foldl (fun acc (inp, mb) =>
                match evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp mb none c with | some v => some v | none => acc) none
              (∀ v, accPref = some v → curSt.heap.readBuf dstBuf0 c = some v) ∧
              (accPref = none → curSt.heap.readBuf dstBuf0 c = st.heap.readBuf dstBuf0 c) ∧
              (o.buffer ∈ ctx.spec.outputs →
                (∃ sinp ∈ pref,
                  ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
                    match sliceE? with
                    | none => true
                    | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true ∧
                  (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with
                   | .ok box => MathBuf.coordInOptBox box c
                   | .error _ => false) = true ∧
                  edgeInputCropImplied o dstBuf0.rank sinp.toFuncInput = true) →
                accPref.isSome = true)) →
            EvalStmts ctx.rtEnv env curSt (suff.map fun sinp => emitCopyEdge ctx.ap copyOp o sinp none) (.ok st') →
            (st'.heap.allocs.length = st.heap.allocs.length ∧
             Heap.SameOutside (dstBuf0.allocId?.toList) st.heap st'.heap ∧
             ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
               ∃ a₁, st'.heap.get? dstId = some a₁ ∧
                 a₁.dims = a₀.dims ∧ a₁.elemSize = a₀.elemSize ∧ a₁.storage = a₀.storage ∧ a₁.alive = a₀.alive ∧
                 ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a₁.cells key = a₀.cells key) ∧
            ∀ c : Coord, dstBuf0.ContainsCoord c →
              let accAll := (sf.orig.inputs.zip inMBs).foldl (fun acc (inp, mb) =>
                match evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp mb none c with | some v => some v | none => acc) none
              (∀ v, accAll = some v → st'.heap.readBuf dstBuf0 c = some v) ∧
              (accAll = none → st'.heap.readBuf dstBuf0 c = st.heap.readBuf dstBuf0 c) ∧
              (o.buffer ∈ ctx.spec.outputs →
                (∃ sinp ∈ sf.inputs,
                  ((sinp.outputSlice.zipIdx).all fun (sliceE?, d) =>
                    match sliceE? with
                    | none => true
                    | some e => match evalPureInt ctx.opEnv.exprFns env e with | .ok v => c.getD d 0 == v | .error _ => false) = true ∧
                  (match evalPureBox ctx.opEnv.exprFns env sinp.outputCrop with
                   | .ok box => MathBuf.coordInOptBox box c
                   | .error _ => false) = true ∧
                  edgeInputCropImplied o dstBuf0.rank sinp.toFuncInput = true) →
                accAll.isSome = true) := by
          intro pref suff
          induction suff generalizing pref with
          | nil =>
            intro curSt hSplit hFr hAcc hEvS
            cases hEvS
            have hLenEq : (sf.orig.inputs.zip inMBs).length = pref.length := by
              have h1 := (ctx.ha.sanFuncs_props sf hsf).2.1
              rw [List.length_zip, hInMBLen, Nat.min_self, ← h1, hSplit]; simp
            have hTakeAll : (sf.orig.inputs.zip inMBs).take pref.length = sf.orig.inputs.zip inMBs := by
              rw [← hLenEq, List.take_length]
            refine ⟨⟨hFr.2.2.2.1, hFr.2.2.2.2.1, hFr.2.2.2.2.2⟩, fun c hc0 => ?_⟩
            have hA := hAcc c hc0
            simpa only [hTakeAll, hSplit, List.append_nil] using hA
          | cons sinp rest ih =>
            intro curSt hSplit hFr hAcc hEvS
            cases hEvS with
            | cons_ok hEdge hRest =>
              have hSinpMem : sinp ∈ sf.inputs := by rw [hSplit]; simp
              obtain ⟨hS1, hT1, hTok1, hL1, hSO1, hUpd1, hStepPost⟩ :=
                emitCopyEdge_step_sound hInv hLiveComp hsf hk hOuts hComp hPre hSinpMem
                  (padSym? := none) rfl hLkDst hObR hEvObR hDstDom hDstProps hFr hEdge
              have hIdxLtI : pref.length < sf.inputs.length := by rw [hSplit]; simp
              have hIdxLtO : pref.length < sf.orig.inputs.length := by have := (ctx.ha.sanFuncs_props sf hsf).2.1; omega
              have hIdxLtZ : pref.length < (sf.orig.inputs.zip inMBs).length := by rw [List.length_zip, hInMBLen, Nat.min_self]; omega
              have hGetI : sf.inputs[pref.length]? = some sinp := by
                rw [hSplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
              have hOrigEq : sinp.orig = sf.orig.inputs[pref.length] :=
                ((ctx.ha.sanFuncs_props sf hsf).2.2.1 pref.length sinp sf.orig.inputs[pref.length]
                  hGetI (List.getElem?_eq_getElem hIdxLtO)).1
              obtain ⟨srcMB, hSrcVM, hSrcMBGet⟩ := hInMBGet pref.length sf.orig.inputs[pref.length] (List.getElem?_eq_getElem hIdxLtO)
              have hGetZip : (sf.orig.inputs.zip inMBs)[pref.length]? = some (sinp.orig, srcMB) := by
                rw [List.getElem?_eq_getElem hIdxLtZ, List.getElem_zip]
                have h2 : inMBs[pref.length]'(by omega) = srcMB :=
                  Option.some.inj (by rw [← List.getElem?_eq_getElem (by omega), hSrcMBGet])
                simp [hOrigEq, h2]
              have hTakeSucc : (sf.orig.inputs.zip inMBs).take (pref ++ [sinp]).length =
                  (sf.orig.inputs.zip inMBs).take pref.length ++ [(sinp.orig, srcMB)] := by
                rw [List.length_append, List.length_singleton, List.take_add_one, hGetZip]; simp
              apply ih (pref ++ [sinp]) _ (by rw [hSplit]; simp) ⟨hS1, hT1, hTok1, hL1, hSO1, hUpd1⟩ ?_ hRest
              intro c hc0
              dsimp only
              rw [hTakeSucc, List.foldl_append, List.foldl_cons, List.foldl_nil]
              obtain ⟨hPrevSome, hPrevNone, hPrevCov⟩ := hAcc c hc0
              obtain ⟨hNowSome, hNowNone, hNowCov⟩ := hStepPost srcMB none (hOrigEq.symm ▸ hSrcVM) rfl c hc0
              cases hEvNow : evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o sinp.orig srcMB none c with
              | some v =>
                exact ⟨fun v' hv' => by simp only [Option.some.injEq] at hv'; subst v'; exact hNowSome v hEvNow,
                  fun h => by simp at h, fun _ _ => rfl⟩
              | none =>
                refine ⟨fun v hv => (hNowNone hEvNow).trans (hPrevSome v hv),
                  fun hN => (hNowNone hEvNow).trans (hPrevNone hN), fun hExtO ⟨sinp', hMem', hSl', hOC', hImp'⟩ => ?_⟩
                simp only [List.mem_append, List.mem_singleton] at hMem'
                rcases hMem' with hInP | rfl
                · exact hPrevCov hExtO ⟨sinp', hInP, hSl', hOC', hImp'⟩
                · have hIsSome := hNowCov hExtO hSl' hOC' hImp'
                  rw [hEvNow] at hIsSome; simp at hIsSome
        obtain ⟨hFrAll, hAccAll⟩ := hFold [] sf.inputs st rfl hTrivFrame
          (fun c _ => ⟨fun _ h => by simp at h, fun _ => rfl, fun _ ⟨_, hM, _⟩ => by simp at hM⟩) hEval
        apply hInv.afterCopyUpdate hsf hOuts hLkDst hObR hEvObR hDstDom hDstProps hFrAll
        intro outMB hOutMB c hc0
        rw [hOutMB0, Option.some.injEq] at hOutMB; subst outMB
        obtain ⟨hSome, hNone, hCov⟩ := hAccAll c hc0
        have hDataEq : outMB0.data c = (sf.orig.inputs.zip inMBs).foldl (fun acc (inp, mb) =>
            match evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp mb none c with | some v => some v | none => acc) none := by
          rw [hOutData0 c]; rfl
        rw [hDataEq]
        cases hVal : (sf.orig.inputs.zip inMBs).foldl (fun acc (inp, mb) =>
            match evalCopyInputAt ctx.opEnv.exprFns ctx.rootEnv o inp mb none c with | some v => some v | none => acc) none with
        | some v => exact hSome v hVal
        | none =>
          rcases hDstProps with ⟨j, ob0, hj, hob0, hRk, _, hContP, _⟩ | ⟨bD, infoD, hfbD, _, hLvD, rfl⟩
          · -- External output: impossible for `hVal = none` by `classifyExtOutputCopy_cover_edge`!
            obtain ⟨sinp, hSinpMem, hSl', hOC', hImp'⟩ :=
              classifyExtOutputCopy_cover_edge hInv hsf hk hOuts hj hob0 (hContP c hc0).2.1
            have hIsS := hCov (List.mem_of_getElem? hj) ⟨sinp, hSinpMem, hSl', hOC', hRk ▸ hImp'⟩
            rw [hVal] at hIsS; simp at hIsS
          · -- Internal buffer: `st'.heap.readBuf = st.heap.readBuf`, and `SimInv` guarantees `none ∨ outMB0.data c = none`!
            rw [hNone hVal]
            have hbMD := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbD
            have hLPD := hInv.hLiveProps bD infoD (hbMD.2 ▸ hfbD) hLvD
            obtain ⟨hBkEq, hcFull, hMapEq⟩ := hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 c hc0
            rw [readBuf_view_eq st.heap hc0 (hBkEq.trans hLPD.2.2.2.2.1.symm) hcFull hMapEq]
            rcases (hLPD.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 outMB0 (hbMD.2 ▸ hOutMB0)).1 c hcFull with hN | hEq
            · exact hN
            · rw [hEq, hDataEq, hVal]

/-- **Completeness / Progress of `emitFunc` for `.copy` (both padded and unpadded / multi-input)**. -/
theorem emitCopy_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    {copyOp : Option CopyOpId} {isPadded : Bool} (hk : sf.orig.kind = .copy copyOp isPadded)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ st' : RuntimeState, EvalStmt ctx.rtEnv env st (emitFunc ctx.ap sf) (.ok st') := by
  have hv := ctx.ha.resolved_valid
  have hfMem := (ctx.ha.sanFuncs_props sf hsf).1
  have hOutLen := (hv.copy_struct sf.orig hfMem copyOp isPadded hk).1
  cases hOuts : sf.orig.outputs with
  | nil => simp [hOuts] at hOutLen
  | cons o restO =>
    cases restO with
    | cons _ _ => simp [hOuts] at hOutLen
    | nil =>
      obtain ⟨dstBuf0, obR, eobR, hLkDst, hObR, hEvObR, hDstDom, hDstProps⟩ :=
        hInv.lookupCopyDst hLiveComp hsf hOuts hComp
      have hTrivFrame :
          st.sems = st.sems ∧ st.trace = st.trace ∧ st.nextTraceToken = st.nextTraceToken ∧
          st.heap.allocs.length = st.heap.allocs.length ∧
          Heap.SameOutside (dstBuf0.allocId?.toList) st.heap st.heap ∧
          ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
            ∃ a_c, st.heap.get? dstId = some a_c ∧
              a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
              ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key :=
        ⟨rfl, rfl, rfl, rfl, Heap.sameOutside_refl _ _, fun _ a₀ _ hg => ⟨a₀, hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩⟩
      cases isPadded with
      | true =>
        obtain ⟨srcInp, padInp, _, hInpsEq, _, _⟩ :=
          ((ctx.ha.sanFuncs_props sf hsf).2.2.2.2 copyOp true hk).2.1 rfl
        have hEmitEq : emitFunc ctx.ap sf = emitCopyEdge ctx.ap copyOp o srcInp (some padInp.orig.buffer) := by
          unfold emitFunc; simp [hk, hOuts, hInpsEq]
        rw [hEmitEq]
        exact emitCopyEdge_step_complete cctx hInv hLiveComp hsf hk hOuts hComp hPre (by simp [hInpsEq])
          (padSym? := some padInp.orig.buffer) ⟨rfl, padInp, hInpsEq, rfl⟩
          hLkDst hObR hEvObR hDstDom hDstProps
          ⟨rfl, Heap.sameOutside_refl _ _, fun _ a₀ _ hg => ⟨a₀, hg, rfl⟩⟩
      | false =>
        have hEmitEq : emitFunc ctx.ap sf = Stmt.mkBlock (sf.inputs.map fun sinp => emitCopyEdge ctx.ap copyOp o sinp none) := by
          unfold emitFunc; simp [hk, hOuts]
        rw [hEmitEq]
        suffices ∀ (suff : List SanitizedFuncInput) (curSt : RuntimeState),
            (∀ sinp ∈ suff, sinp ∈ sf.inputs) →
            (curSt.sems = st.sems ∧ curSt.trace = st.trace ∧ curSt.nextTraceToken = st.nextTraceToken ∧
             curSt.heap.allocs.length = st.heap.allocs.length ∧
             Heap.SameOutside (dstBuf0.allocId?.toList) st.heap curSt.heap ∧
             ∀ dstId a₀, dstBuf0.backing = .alloc dstId → st.heap.get? dstId = some a₀ →
               ∃ a_c, curSt.heap.get? dstId = some a_c ∧
                 a_c.dims = a₀.dims ∧ a_c.elemSize = a₀.elemSize ∧ a_c.storage = a₀.storage ∧ a_c.alive = a₀.alive ∧
                 ∀ key, ¬ CellInWrittenRegion [dstBuf0] dstId a₀.dims key → a_c.cells key = a₀.cells key) →
            ∃ st', EvalStmts ctx.rtEnv env curSt (suff.map fun sinp => emitCopyEdge ctx.ap copyOp o sinp none) (.ok st') by
          obtain ⟨st', hStmts⟩ := this sf.inputs st (fun _ h => h) hTrivFrame
          exact ⟨st', evalStmt_mkBlock_iff.mpr hStmts⟩
        intro suff
        induction suff with
        | nil => intro curSt _ _; exact ⟨curSt, EvalStmts.nil env curSt⟩
        | cons sinp rest ih =>
          intro curSt hSub hFr
          have hSinpMem := hSub sinp List.mem_cons_self
          obtain ⟨curSt₁, hEdge⟩ := emitCopyEdge_step_complete cctx hInv hLiveComp hsf hk hOuts hComp hPre hSinpMem
            (padSym? := none) rfl hLkDst hObR hEvObR hDstDom hDstProps
            ⟨hFr.2.2.2.1, hFr.2.2.2.2.1, fun dstId a₀ hbk hg =>
              let ⟨a_c, hgC, _, _, _, hAlC, _⟩ := hFr.2.2.2.2.2 dstId a₀ hbk hg; ⟨a_c, hgC, hAlC⟩⟩
          obtain ⟨hS1, hT1, hTok1, hL1, hSO1, hUpd1, _⟩ :=
            emitCopyEdge_step_sound hInv hLiveComp hsf hk hOuts hComp hPre hSinpMem
              (padSym? := none) rfl hLkDst hObR hEvObR hDstDom hDstProps hFr hEdge
          obtain ⟨st', hRest⟩ := ih curSt₁ (fun x hx => hSub x (List.mem_cons_of_mem _ hx)) ⟨hS1, hT1, hTok1, hL1, hSO1, hUpd1⟩
          exact ⟨st', EvalStmts.cons_ok hEdge hRest⟩

/-- **Unified Soundness of `emitFunc`** (dispatches `.call` and `.copy`). -/
theorem emitFunc_sound {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig)
    (hEval : EvalStmt ctx.rtEnv env st (emitFunc ctx.ap sf) (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      FuncPostDone ctx r env sf.orig done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length := by
  cases hk : sf.orig.kind with
  | call opId scalars attrs =>
    exact emitCall_sound hInv hLiveComp hsf hk hComp hPre hEval
  | copy copyOp isPadded =>
    exact emitCopy_sound hInv hLiveComp hsf hk hComp hPre hEval

/-- **Unified Completeness / Progress of `emitFunc`** (dispatches `.call` and `.copy`). -/
theorem emitFunc_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hLiveComp : ∀ b, IsInternalBuf ctx.spec b →
      ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true)
    {sf : SanitizedFunc} (hsf : sf ∈ ctx.ap.sanFuncs)
    (hComp : ctx.ap.resolved.computeAt sf.orig.id = r)
    (hPre : PreFuncInputsDone ctx r env done sf.orig) :
    ∃ st' : RuntimeState, EvalStmt ctx.rtEnv env st (emitFunc ctx.ap sf) (.ok st') := by
  cases hk : sf.orig.kind with
  | call opId scalars attrs =>
    exact emitCall_complete cctx hInv hLiveComp hsf hk hComp hPre
  | copy copyOp isPadded =>
    exact emitCopy_complete cctx hInv hLiveComp hsf hk hComp hPre

/-! ### Section 5: Scope Tree Invariants, `emitBufferDecl`, Loop Crops, and `makeLoop` -/

/-! #### Section 5a: LoopNest LCA, Node Lookup, `ScopePreDone`, and `ScopePostDone` -/

theorem LoopNest.Ancestor_zero_of_lt {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {r : LoopRef}, r < nest.size → nest.Ancestor 0 r := by
  intro r
  induction r using Nat.strong_induction_on with
  | ind r ih =>
    intro hr
    by_cases hr0 : r = 0
    · subst hr0; exact LoopNest.Ancestor.refl 0
    · have hplt : nest.parentOf r < r := LoopNest.parentOf_lt hwf hr0 hr
      exact LoopNest.Ancestor.step hr0 (ih (nest.parentOf r) hplt (Nat.lt_trans hplt hr))

theorem LoopNest.exists_lca {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {u v : LoopRef}, u < nest.size → v < nest.size →
      ∃ a : LoopRef, a < nest.size ∧ nest.Ancestor a u ∧ nest.Ancestor a v ∧
        (a ≠ u → a ≠ v → nest.directChildOf a u ≠ nest.directChildOf a v) := by
  intro u
  induction u using Nat.strong_induction_on with
  | ind u ih =>
    intro v hu hv
    by_cases huv : nest.isAncestor u v = true
    · have hAnc : nest.Ancestor u v := (LoopNest.isAncestor_iff_Ancestor hwf hv).mp huv
      exact ⟨u, hu, LoopNest.Ancestor.refl u, hAnc, fun hne _ => absurd rfl hne⟩
    · have hNotAnc : ¬ nest.Ancestor u v := fun h => huv ((LoopNest.isAncestor_iff_Ancestor hwf hv).mpr h)
      have hu0 : u ≠ 0 := fun h0 => hNotAnc (h0 ▸ LoopNest.Ancestor_zero_of_lt hwf hv)
      have hplt : nest.parentOf u < u := LoopNest.parentOf_lt hwf hu0 hu
      obtain ⟨a, haLt, haP, haV, haMax⟩ := ih (nest.parentOf u) hplt (Nat.lt_trans hplt hu) hv
      refine ⟨a, haLt, LoopNest.Ancestor.step hu0 haP, haV, fun hau hav hEq => ?_⟩
      obtain ⟨c, hcu, hc0, _, hcp, hcaU⟩ := LoopNest.directChildOf_exists hwf hu hau (LoopNest.Ancestor.step hu0 haP)
      have hcv : nest.directChildOf a v = some c := hEq.symm.trans hcu
      obtain ⟨_, _, _, hcaV⟩ := LoopNest.directChildOf_spec hwf hv hcv
      have hcuNe : c ≠ u := fun h => hNotAnc (h ▸ hcaV)
      have hcaP : nest.Ancestor c (nest.parentOf u) := (LoopNest.Ancestor_parentOf_of_ne hcuNe hcaU).2
      have haNeP : a ≠ nest.parentOf u := by
        intro hEqP
        have hcLe : c ≤ nest.parentOf u := LoopNest.Ancestor_le hwf (Nat.lt_trans hplt hu) hcaP
        have haLtC : a < c := by rw [← hcp]; exact LoopNest.parentOf_lt hwf hc0 (LoopNest.Ancestor_lt_size hwf hu hcaU)
        rw [hEqP] at haLtC; exact Nat.not_lt.mpr hcLe haLtC
      obtain ⟨c', hc'P, hc'0, _, hc'p, hc'a⟩ := LoopNest.directChildOf_exists hwf (Nat.lt_trans hplt hu) haNeP haP
      have hcc' : c' = c := LoopNest.directChildOf_unique hwf (Nat.lt_trans hplt hu) hc'0 hc'p hc'a hc0 hcp hcaP
      subst c'
      exact haMax haNeP hav (hc'P.trans hcv.symm)

theorem findNode?_eq_some_iff {ap : AnalyzedPipeline} (hnd : (ap.nodes.map (·.sym)).Nodup)
    {v : Var} {n : BufferNode} :
    ap.findNode? v = some n ↔ n ∈ ap.nodes ∧ n.sym = v := by
  unfold AnalyzedPipeline.findNode?
  constructor
  · intro h
    exact ⟨List.mem_of_find?_eq_some h, beq_iff_eq.mp (by simpa using List.find?_some h)⟩
  · rintro ⟨hmem, rfl⟩
    cases hf : ap.nodes.find? (fun x => x.sym == n.sym) with
    | none =>
      have := List.find?_eq_none.mp hf n hmem; simp at this
    | some n' =>
      have hmem' := List.mem_of_find?_eq_some hf
      have heq' : n'.sym = n.sym := beq_iff_eq.mp (by simpa using List.find?_some hf)
      have hnEq : n' = n := by
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hmem
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem'
        have hij : i = j := by
          by_contra hne
          have hpair := List.pairwise_iff_getElem.mp hnd
          have hm1 : (ap.nodes.map (·.sym))[i]'(by simp [hi]) = n.sym := by simp [hgi]
          have hm2 : (ap.nodes.map (·.sym))[j]'(by simp [hj]) = n'.sym := by simp [hgj]
          rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
          · exact hpair i j (by simp [hi]) (by simp [hj]) hlt (by rw [hm1, hm2, heq'])
          · exact hpair j i (by simp [hj]) (by simp [hi]) hgt (by rw [hm1, hm2, heq'])
        subst hij
        rw [← hgj, hgi]
      rw [hnEq]

theorem mem_nodes_spec_buf {spec : PipelineSpec} {ap : AnalyzedPipeline} (ha : AnalyzedValid spec ap)
    {n : BufferNode} (hn : n ∈ ap.nodes) :
    n.expr ∈ spec.buffers ∧ n.expr.sym = n.sym ∧ ap.findNode? n.sym = some n := by
  have hSymIn : n.sym ∈ spec.buffers.map (·.sym) := by
    rw [← ha.nodes_map]; exact List.mem_map.mpr ⟨n, hn, rfl⟩
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hSymIn
  obtain ⟨n', hfn', _, hExpr', _⟩ := ha.nodes_complete b hbMem
  have hfn : ap.findNode? n.sym = some n := (findNode?_eq_some_iff ha.nodes_nodup).mpr ⟨hn, rfl⟩
  rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
  exact ⟨hExpr' ▸ hbMem, hExpr' ▸ hbSym, hfn⟩

/-- Buffer `v` escapes scope `r` iff it is an external output or consumed by some func outside `r`. -/
def EscapesScope (ctx : SimCtx) (r : LoopRef) (v : Var) : Prop :=
  v ∈ ctx.spec.outputs ∨
  ∃ g ∈ ctx.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = v) ∧
    ¬ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt g.id)

/-- Every internal buffer stored at an ancestor of `r` is live in `live`. -/
def LiveComplete (ctx : SimCtx) (r : LoopRef) (live : LiveMap) : Prop :=
  ∀ b, IsInternalBuf ctx.spec b →
    ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true

/-- Live-map precondition immediately before allocating `scopeOwnedNodes ap r` at scope `r`. -/
def LiveBeforeScope (ctx : SimCtx) (r : LoopRef) (live : LiveMap) : Prop :=
  (∀ b : BufferExpr, IsInternalBuf ctx.spec b →
    ctx.ap.resolved.storeAt b.sym ≠ r →
    ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r → (live b.sym).isSome = true) ∧
  (∀ b : BufferExpr, ctx.ap.resolved.storeAt b.sym = r → live b.sym = none)

theorem liveBeforeScope_of_parent {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hInv : SimInv ctx (ctx.spec.loops.parentOf r) env live done st)
    (hLC : LiveComplete ctx (ctx.spec.loops.parentOf r) live) :
    LiveBeforeScope ctx r live := by
  have hv := ctx.ha.resolved_valid
  constructor
  · intro b hb hne hAnc
    exact hLC b hb (LoopNest.Ancestor_parentOf_of_ne hne hAnc).2
  · intro b hStEq
    cases hLv : live b.sym with
    | none => rfl
    | some info =>
      obtain ⟨_, _, _, hStAnc⟩ := hInv.hLiveSound b.sym info hLv
      have hParLt : ctx.spec.loops.parentOf r < r := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
      have hLe : ctx.ap.resolved.storeAt b.sym ≤ ctx.spec.loops.parentOf r :=
        LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hrLt) hStAnc
      rw [hStEq] at hLe
      exact absurd hParLt (Nat.not_lt.mpr hLe)

/-- Ancestor-and-prefix completion invariant at scope `r` after executing `doneItems`. -/
def ScopePreDone (ctx : SimCtx) (r : LoopRef) (env : Env) (done : DonePred)
    (doneItems : List ScopeItem) : Prop :=
  (∀ f₁ ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f₁.id) →
    ∀ it₁, scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁ →
    it₁ ∈ doneItems →
    ∀ o ∈ f₁.outputs,
      (it₁ = .directFunc f₁.id ∨ ∃ c, it₁ = .childLoop c ∧ EscapesScope ctx c o.buffer) →
      ∃ ob eob, ctx.ap.scopeBoundsAt r o.buffer = some ob ∧
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x) ∧
  (∀ a, a < ctx.spec.loops.size → a ≠ r → ctx.spec.loops.Ancestor a r →
    ∀ c_r, ctx.spec.loops.directChildOf a r = some c_r →
    ∀ f₁ ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor a (ctx.ap.resolved.computeAt f₁.id) →
    ∀ it₁, scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt f₁.id) f₁.id = some it₁ →
    (∃ idx₁ idx₂, idxOf? (ctx.ap.resolved.scopeItems a) it₁ = some idx₁ ∧
      idxOf? (ctx.ap.resolved.scopeItems a) (.childLoop c_r) = some idx₂ ∧ idx₁ < idx₂) →
    ∀ o ∈ f₁.outputs,
      (it₁ = .directFunc f₁.id ∨ ∃ c₁, it₁ = .childLoop c₁ ∧ EscapesScope ctx c₁ o.buffer) →
      ∃ ob eob, ctx.ap.scopeBoundsAt a o.buffer = some ob ∧
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done o.buffer x)

/-- Escaping-output postcondition after completing scope `r` (`makeLoop ap fuel r`). -/
def ScopePostDone (ctx : SimCtx) (r : LoopRef) (env : Env) (done done' : DonePred) : Prop :=
  (∀ v c, done v c → done' v c) ∧
  ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
    ∀ o ∈ f.outputs,
      EscapesScope ctx r o.buffer →
      ∃ ob eob, ctx.ap.scopeBoundsAt r o.buffer = some ob ∧
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done' o.buffer x

/-- Postcondition after completing child loop `c` (`parentOf c = r`) observed at parent scope `r`. -/
def ChildLoopPostDone (ctx : SimCtx) (r c : LoopRef) (env : Env) (done done' : DonePred) : Prop :=
  (∀ v x, done v x → done' v x) ∧
  ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt f.id) →
    ∀ o ∈ f.outputs,
      EscapesScope ctx c o.buffer →
      ∃ ob eob, ctx.ap.scopeBoundsAt r o.buffer = some ob ∧
        evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
        ∀ x : Coord, MathBuf.CoordInOptBox eob x → done' o.buffer x

theorem ScopePreDone.mono_done {ctx : SimCtx} {r : LoopRef} {env : Env}
    {done done' : DonePred} {items : List ScopeItem}
    (hMono : ∀ v c, done v c → done' v c)
    (hPre : ScopePreDone ctx r env done items) :
    ScopePreDone ctx r env done' items :=
  ⟨fun f hf hA it hit hM o ho hE =>
    let ⟨ob, eob, h1, h2, h3⟩ := hPre.1 f hf hA it hit hM o ho hE
    ⟨ob, eob, h1, h2, fun x hx => hMono _ _ (h3 x hx)⟩,
   fun a ha hne hAr c_r hcr f hf hAf it hit hIdx o ho hE =>
    let ⟨ob, eob, h1, h2, h3⟩ := hPre.2 a ha hne hAr c_r hcr f hf hAf it hit hIdx o ho hE
    ⟨ob, eob, h1, h2, fun x hx => hMono _ _ (h3 x hx)⟩⟩

theorem ScopePreDone.env_congr {ctx : SimCtx} {r : LoopRef} {env env' : Env}
    {done : DonePred} {items : List ScopeItem}
    (hr : r < ctx.spec.loops.size)
    (hAg : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → env' v = env v)
    (hPre : ScopePreDone ctx r env done items) :
    ScopePreDone ctx r env' done items := by
  have hv := ctx.ha.resolved_valid
  constructor
  · intro f hf hA it hit hM o ho hE
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.1 f hf hA it hit hM o ho hE
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r hr bo hboMem.1
    rw [hboMem.2, hOb, Option.some.injEq] at hOb'; subst ob'
    exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_scope hSafe hAg).trans hEv, hD⟩
  · intro a ha hne hAr c_r hcr f hf hAf it hit hIdx o ho hE
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha hne hAr c_r hcr f hf hAf it hit hIdx o ho hE
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete a ha bo hboMem.1
    rw [hboMem.2, hOb, Option.some.injEq] at hOb'; subst ob'
    have hAgA : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → env' v = env v :=
      fun v hvA => hAg v (okVarAtScope_mono hAr hvA)
    exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_scope hSafe hAgA).trans hEv, hD⟩

theorem ScopePreDone.reset_owned_nil {ctx : SimCtx} {r : LoopRef} {env : Env}
    {done : DonePred} (hr : r < ctx.spec.loops.size)
    (hPre : ScopePreDone ctx r env done [])
    {b : BufferExpr} (hInt : IsInternalBuf ctx.spec b)
    (hStEq : ctx.ap.resolved.storeAt b.sym = r) :
    ScopePreDone ctx r env (fun v c => if v = b.sym then False else done v c) [] := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun _ _ _ _ _ hM => by simp at hM, ?_⟩
  intro a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
  obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
  have hNeSym : o.buffer ≠ b.sym := by
    intro hEq
    have hProd : ctx.spec.findProducer? b.sym = some f₁ :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf₁, o, ho, hEq⟩
    have hStAncF : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f₁.id) := by
      rw [← hStEq]
      exact LoopNest.Ancestor.trans
        (hv.storeAt_internal_valid b hInt.1 hInt.2.1 hInt.2.2.1 hInt.2.2.2.1 f₁ hProd).2.1
        (hv.func_scopes_valid f₁ hf₁).2.2
    obtain ⟨hcr0, hcrLt, hcrP, hcrAncR⟩ := LoopNest.directChildOf_spec hv.tree_wf hr hcr
    have hcrAncF : ctx.spec.loops.Ancestor c_r (ctx.ap.resolved.computeAt f₁.id) :=
      LoopNest.Ancestor.trans hcrAncR hStAncF
    have hCompNeA : ctx.ap.resolved.computeAt f₁.id ≠ a := by
      intro hEqA
      have hLe : r ≤ a := LoopNest.Ancestor_le hv.tree_wf ha (hEqA ▸ hStAncF)
      have hLe2 : a ≤ r := LoopNest.Ancestor_le hv.tree_wf hr hAr
      exact hne (Nat.le_antisymm hLe2 hLe)
    have hCompLt := (hv.func_scopes_valid f₁ hf₁).2.1
    obtain ⟨c₁, hc1, hc10, _, hc1P, hc1A⟩ := LoopNest.directChildOf_exists hv.tree_wf hCompLt hCompNeA.symm hAf₁
    have hcEq : c₁ = c_r := LoopNest.directChildOf_unique hv.tree_wf hCompLt hc10 hc1P hc1A hcr0 hcrP hcrAncF
    subst c₁
    have hitEq : it₁ = .childLoop c_r := by
      unfold scopeItemOf at hit₁
      rw [beq_false_of_ne hCompNeA] at hit₁
      simp only [Bool.false_eq_true, ↓reduceIte, hc1, Option.map_some, Option.some.injEq] at hit₁
      exact hit₁.symm
    subst it₁
    obtain ⟨i1, i2, h1, h2, hlt⟩ := hIdx
    rw [h1, Option.some.injEq] at h2; omega
  exact ⟨ob, eob, hOb, hEv, fun x hx => by simp [hNeSym, hD x hx]⟩

theorem ScopePreDone.to_preFuncInputsDone {ctx : SimCtx} {r : LoopRef} {env : Env}
    {done : DonePred} {doneItems rest : List ScopeItem} {f : Func}
    (hr : r < ctx.spec.loops.size)
    (hf : f ∈ ctx.spec.funcs)
    (hSplit : ctx.ap.resolved.scopeItems r = doneItems ++ .directFunc f.id :: rest)
    (hPre : ScopePreDone ctx r env done doneItems) :
    PreFuncInputsDone ctx r env done f := by
  have hv := ctx.ha.resolved_valid
  have hCompF : ctx.ap.resolved.computeAt f.id = r := by
    have hMem : ScopeItem.directFunc f.id ∈ ctx.ap.resolved.scopeItems r := by rw [hSplit]; simp
    exact (hv.scopeItems_directFunc_iff r hr f hf).mp hMem
  intro inp hinp inBuf prod hfb _ hProd
  obtain ⟨hProdMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hCompPLt := (hv.func_scopes_valid prod hProdMem).2.1
  obtain ⟨a, haLt, haP, haR, haMax⟩ := LoopNest.exists_lca hv.tree_wf hCompPLt hr
  have hDep : ∃ inp' ∈ f.inputs, ctx.spec.findProducer? inp'.buffer = some prod :=
    ⟨inp, hinp, hInBufMem.2 ▸ hProd⟩
  have hProdNeF : prod.id ≠ f.id := by
    intro hEqId
    obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep prod hProdMem f hf hDep
    rw [hEqId, hi2, Option.some.injEq] at hi1; omega
  -- Helper: get `scopeItemOf` at `a` for any func `g` with `Ancestor a (computeAt g.id)`.
  have hGetIt : ∀ (g : Func), g ∈ ctx.spec.funcs → ctx.spec.loops.Ancestor a (ctx.ap.resolved.computeAt g.id) →
      ∃ it, scopeItemOf ctx.spec.loops a (ctx.ap.resolved.computeAt g.id) g.id = some it ∧
        ((ctx.ap.resolved.computeAt g.id = a ∧ it = .directFunc g.id) ∨
         (ctx.ap.resolved.computeAt g.id ≠ a ∧
          ∃ c, ctx.spec.loops.directChildOf a (ctx.ap.resolved.computeAt g.id) = some c ∧
            it = .childLoop c ∧ c ≠ 0 ∧ c < ctx.spec.loops.size ∧
            ctx.spec.loops.parentOf c = a ∧ ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt g.id))) := by
    intro g hg hAg
    unfold scopeItemOf
    by_cases hEq : ctx.ap.resolved.computeAt g.id = a
    · exact ⟨.directFunc g.id, by simp [hEq], Or.inl ⟨hEq, rfl⟩⟩
    · obtain ⟨c, hc, hc0, hcLt, hcp, hca⟩ :=
        LoopNest.directChildOf_exists hv.tree_wf (hv.func_scopes_valid g hg).2.1 (Ne.symm hEq) hAg
      exact ⟨.childLoop c, by simp [beq_false_of_ne hEq, hc], Or.inr ⟨hEq, c, hc, rfl, hc0, hcLt, hcp, hca⟩⟩
  obtain ⟨it1, hit1, hIt1Cases⟩ := hGetIt prod hProdMem haP
  obtain ⟨it2, hit2, hIt2Cases⟩ := hGetIt f hf (hCompF.symm ▸ haR)
  have hItNe : it1 ≠ it2 := by
    rcases hIt1Cases with ⟨_, rfl⟩ | ⟨hNe1, c1, hc1, rfl, _⟩
    · rcases hIt2Cases with ⟨_, rfl⟩ | ⟨_, _, _, rfl, _⟩
      · intro h; exact hProdNeF (ScopeItem.directFunc.inj h)
      · intro h; cases h
    · rcases hIt2Cases with ⟨_, rfl⟩ | ⟨hNe2, c2, hc2, rfl, _⟩
      · intro h; cases h
      · intro h
        have hEqC : c1 = c2 := ScopeItem.childLoop.inj h
        subst hEqC
        exact haMax (Ne.symm hNe1) (Ne.symm (hCompF ▸ hNe2)) (hc1.trans (hCompF ▸ hc2).symm)
  obtain ⟨idx1, idx2, hIdx1, hIdx2, hIdxLt⟩ :=
    hv.scopeItems_dep a haLt prod hProdMem f hf hDep haP (hCompF.symm ▸ haR) it1 it2 hit1 hit2 hItNe
  have hEscOrDir : it1 = .directFunc prod.id ∨ ∃ c1, it1 = .childLoop c1 ∧ EscapesScope ctx c1 o.buffer := by
    rcases hIt1Cases with ⟨_, rfl⟩ | ⟨_, c1, hc1, rfl, hc10, hc1Lt, hc1p, _⟩
    · exact Or.inl rfl
    · refine Or.inr ⟨c1, rfl, Or.inr ⟨f, hf, ⟨inp, hinp, hInBufMem.2.symm.trans hoEq.symm⟩, ?_⟩⟩
      intro hAncC1F
      rw [hCompF] at hAncC1F
      rcases hIt2Cases with ⟨hEq2, _⟩ | ⟨_, c2, hc2, hIt2Eq, hc20, _, hc2p, hc2a⟩
      · rw [hCompF] at hEq2
        have hLt : ctx.spec.loops.parentOf c1 < c1 := LoopNest.parentOf_lt hv.tree_wf hc10 hc1Lt
        rw [hc1p] at hLt
        subst hEq2
        have hLe := LoopNest.Ancestor_le hv.tree_wf hr hAncC1F
        exact absurd hLt (Nat.not_lt.mpr hLe)
      · rw [hCompF] at hc2a
        have hcEq : c1 = c2 := LoopNest.directChildOf_unique hv.tree_wf hr hc10 hc1p hAncC1F hc20 hc2p hc2a
        exact hItNe (by rw [hIt2Eq, hcEq])
  by_cases haEqR : a = r
  · subst haEqR
    have hit2Eq : it2 = .directFunc f.id := by
      rcases hIt2Cases with ⟨_, h⟩ | ⟨hNe, _⟩
      · exact h
      · exact absurd hCompF hNe
    subst it2
    have hNd := hv.scopeItems_nodup a haLt
    have hGetF : (ctx.ap.resolved.scopeItems a)[doneItems.length]? = some (.directFunc f.id) := by
      rw [hSplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
    have hIdx2Eq : idx2 = doneItems.length :=
      Option.some.inj (hIdx2.symm.trans (idxOf?_eq_some_of_nodup hNd hGetF))
    have hIt1InDone : it1 ∈ doneItems := by
      have hGet1 := idxOf?_some_getElem? hIdx1
      rw [hSplit, List.getElem?_append_left (by omega)] at hGet1
      exact List.mem_of_getElem? hGet1
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.1 prod hProdMem haP it1 hit1 hIt1InDone o ho hEscOrDir
    exact ⟨a, ob, eob, LoopNest.Ancestor.refl a, haP, hoEq ▸ hOb, hEv, fun c hc => hoEq ▸ hD c hc⟩
  · rcases hIt2Cases with ⟨hEq2, _⟩ | ⟨_, c_r, hcr, rfl, _⟩
    · exact absurd (hCompF.symm.trans hEq2).symm haEqR
    · rw [hCompF] at hcr
      obtain ⟨ob, eob, hOb, hEv, hD⟩ :=
        hPre.2 a haLt haEqR haR c_r hcr prod hProdMem haP it1 hit1 ⟨idx1, idx2, hIdx1, hIdx2, hIdxLt⟩ o ho hEscOrDir
      exact ⟨a, ob, eob, haR, haP, hoEq ▸ hOb, hEv, fun c hc => hoEq ▸ hD c hc⟩

theorem ScopePreDone.to_childLoop {ctx : SimCtx} {r c : LoopRef} {env env_c : Env}
    {done : DonePred} {doneItems rest : List ScopeItem}
    (hr : r < ctx.spec.loops.size) (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size)
    (hPar : ctx.spec.loops.parentOf c = r)
    (hSplit : ctx.ap.resolved.scopeItems r = doneItems ++ .childLoop c :: rest)
    (hAg : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → env_c v = env v)
    (hPre : ScopePreDone ctx r env done doneItems) :
    ScopePreDone ctx c env_c done [] := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun _ _ _ _ _ hM => by simp at hM, ?_⟩
  intro a ha hne hAc c_c hcc f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
  have hAr : ctx.spec.loops.Ancestor a r := hPar ▸ (LoopNest.Ancestor_parentOf_of_ne hne hAc).2
  obtain ⟨hcc0, _, hccP, hccAncC⟩ := LoopNest.directChildOf_spec hv.tree_wf hcLt hcc
  by_cases haEqR : a = r
  · subst haEqR
    have hccEq : c_c = c := LoopNest.directChildOf_unique hv.tree_wf hcLt hcc0 hccP hccAncC
      (Nat.ne_of_gt hc1) hPar (LoopNest.Ancestor.refl c)
    subst c_c
    obtain ⟨idx1, idx2, hIdx1, hIdx2, hIdxLt⟩ := hIdx
    have hNd := hv.scopeItems_nodup a ha
    have hGetC : (ctx.ap.resolved.scopeItems a)[doneItems.length]? = some (.childLoop c) := by
      rw [hSplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
    have hIdx2Eq : idx2 = doneItems.length :=
      Option.some.inj (hIdx2.symm.trans (idxOf?_eq_some_of_nodup hNd hGetC))
    have hIt1InDone : it₁ ∈ doneItems := by
      have hGet1 := idxOf?_some_getElem? hIdx1
      rw [hSplit, List.getElem?_append_left (by omega)] at hGet1
      exact List.mem_of_getElem? hGet1
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.1 f₁ hf₁ hAf₁ it₁ hit₁ hIt1InDone o ho hE
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete a ha bo hboMem.1
    rw [hboMem.2, hOb, Option.some.injEq] at hOb'; subst ob'
    exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_scope hSafe hAg).trans hEv, hD⟩
  · obtain ⟨c_r, hcr, hcr0, _, hcrP, hcrAncR⟩ := LoopNest.directChildOf_exists hv.tree_wf hr haEqR hAr
    have hcrAncC : ctx.spec.loops.Ancestor c_r c :=
      LoopNest.Ancestor.step (Nat.ne_of_gt hc1) (hPar.symm ▸ hcrAncR)
    have hccEq : c_c = c_r := LoopNest.directChildOf_unique hv.tree_wf hcLt hcc0 hccP hccAncC hcr0 hcrP hcrAncC
    subst c_c
    obtain ⟨ob, eob, hOb, hEv, hD⟩ := hPre.2 a ha haEqR hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete a ha bo hboMem.1
    rw [hboMem.2, hOb, Option.some.injEq] at hOb'; subst ob'
    have hAgA : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → env_c v = env v :=
      fun v hvA => hAg v (okVarAtScope_mono hAr hvA)
    exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_scope hSafe hAgA).trans hEv, hD⟩

theorem ScopePreDone.step_directFunc {ctx : SimCtx} {r : LoopRef} {env : Env}
    {done done' : DonePred} {doneItems : List ScopeItem} {f : Func}
    (hf : f ∈ ctx.spec.funcs)
    (hPre : ScopePreDone ctx r env done doneItems)
    (hPost : FuncPostDone ctx r env f done done') :
    ScopePreDone ctx r env done' (doneItems ++ [.directFunc f.id]) := by
  have hv := ctx.ha.resolved_valid
  have hPre' := hPre.mono_done hPost.1
  refine ⟨fun f₁ hf₁ hAf₁ it₁ hit₁ hMem o ho hE => ?_, hPre'.2⟩
  simp only [List.mem_append, List.mem_singleton] at hMem
  rcases hMem with hOld | rfl
  · exact hPre'.1 f₁ hf₁ hAf₁ it₁ hit₁ hOld o ho hE
  · have hEqId : f₁.id = f.id := by
      unfold scopeItemOf at hit₁
      split at hit₁
      · simp only [Option.some.injEq, ScopeItem.directFunc.injEq] at hit₁; exact hit₁
      · cases hdc : ctx.spec.loops.directChildOf r (ctx.ap.resolved.computeAt f₁.id) <;> simp [hdc] at hit₁
    have hEqF : f₁ = f := Option.some.inj
      (((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hf₁, hEqId⟩).symm.trans
       ((findFunc?_eq_some_iff hv.func_ids_nodup).mpr ⟨hf, rfl⟩))
    subst f₁
    exact hPost.2 o ho

theorem ScopePreDone.step_childLoop {ctx : SimCtx} {r c : LoopRef} {env : Env}
    {done done' : DonePred} {doneItems : List ScopeItem}
    (hPre : ScopePreDone ctx r env done doneItems)
    (hPost : ChildLoopPostDone ctx r c env done done') :
    ScopePreDone ctx r env done' (doneItems ++ [.childLoop c]) := by
  have hv := ctx.ha.resolved_valid
  have hPre' := hPre.mono_done hPost.1
  refine ⟨fun f₁ hf₁ hAf₁ it₁ hit₁ hMem o ho hE => ?_, hPre'.2⟩
  simp only [List.mem_append, List.mem_singleton] at hMem
  rcases hMem with hOld | rfl
  · exact hPre'.1 f₁ hf₁ hAf₁ it₁ hit₁ hOld o ho hE
  · have hcAncF : ctx.spec.loops.Ancestor c (ctx.ap.resolved.computeAt f₁.id) := by
      unfold scopeItemOf at hit₁
      split at hit₁
      · simp at hit₁
      · cases hdc : ctx.spec.loops.directChildOf r (ctx.ap.resolved.computeAt f₁.id) with
        | none => simp [hdc] at hit₁
        | some c' =>
          simp only [hdc, Option.map_some, Option.some.injEq, ScopeItem.childLoop.injEq] at hit₁
          subst c'
          exact (LoopNest.directChildOf_spec hv.tree_wf (hv.func_scopes_valid f₁ hf₁).2.1 hdc).2.2.2
    rcases hE with hDir | ⟨c', hEqC, hEsc⟩
    · cases hDir
    · cases hEqC
      exact hPost.2 f₁ hf₁ hcAncF o ho hEsc

theorem ScopePreDone.to_scopePostDone {ctx : SimCtx} {r : LoopRef} {env : Env}
    {done done' : DonePred}
    (hr : r < ctx.spec.loops.size)
    (hMono : ∀ v c, done v c → done' v c)
    (hAll : ScopePreDone ctx r env done' (ctx.ap.resolved.scopeItems r)) :
    ScopePostDone ctx r env done done' := by
  have hv := ctx.ha.resolved_valid
  refine ⟨hMono, fun f hf hAf o ho hEsc => ?_⟩
  by_cases hEq : ctx.ap.resolved.computeAt f.id = r
  · have hit : scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt f.id) f.id = some (.directFunc f.id) := by
      simp [scopeItemOf, hEq]
    have hMem : ScopeItem.directFunc f.id ∈ ctx.ap.resolved.scopeItems r :=
      (hv.scopeItems_directFunc_iff r hr f hf).mpr hEq
    exact hAll.1 f hf hAf (.directFunc f.id) hit hMem o ho (Or.inl rfl)
  · obtain ⟨c, hc, hc0, hcLt, hcp, hca⟩ :=
      LoopNest.directChildOf_exists hv.tree_wf (hv.func_scopes_valid f hf).2.1 (Ne.symm hEq) hAf
    have hit : scopeItemOf ctx.spec.loops r (ctx.ap.resolved.computeAt f.id) f.id = some (.childLoop c) := by
      simp [scopeItemOf, beq_false_of_ne hEq, hc]
    have hMem : ScopeItem.childLoop c ∈ ctx.ap.resolved.scopeItems r :=
      (hv.scopeItems_childLoop_iff r hr c (Nat.pos_of_ne_zero hc0) hcLt).mpr hcp
    have hEscC : EscapesScope ctx c o.buffer := by
      rcases hEsc with hOut | ⟨g, hg, hCons, hNotAncR⟩
      · exact Or.inl hOut
      · refine Or.inr ⟨g, hg, hCons, fun hAncC => hNotAncR ?_⟩
        exact LoopNest.Ancestor.trans (LoopNest.Ancestor.step hc0 (hcp.symm ▸ LoopNest.Ancestor.refl r)) hAncC
    exact hAll.1 f hf hAf (.childLoop c) hit hMem o ho (Or.inr ⟨c, rfl, hEscC⟩)

/-! #### Section 5b: `emitBufferDecl` & `scopeOwnedNodes` Soundness and Completeness -/

/-- Helper: `Heap.freeIfAlive` preserves `allocs.length` and every allocation `id' ≠ id`. -/
theorem Heap.freeIfAlive_props (h : Heap) (id : AllocId) :
    (h.freeIfAlive id).allocs.length = h.allocs.length ∧
    ∀ id', id' ≠ id → (h.freeIfAlive id).get? id' = h.get? id' := by
  unfold Heap.freeIfAlive
  cases hg : h.allocs[id.id]? with
  | none => exact ⟨rfl, fun _ _ => rfl⟩
  | some a =>
    dsimp only
    split
    · refine ⟨by simp, fun id' hne => ?_⟩
      have hIdNe : id.id ≠ id'.id := fun heq => hne (by cases id; cases id'; simp_all)
      simp [Heap.get?, List.getElem?_set_ne hIdNe]
    · exact ⟨rfl, fun _ _ => rfl⟩

/-- Helper: `BufferVal.clone` is the identity on `BufferVal`. -/
theorem BufferVal.clone_eq (b : BufferVal) : b.clone = b := rfl

/-- Helper: variables touched by `emitBufferDecl n` (`n.sym` and `n.uncroppedSym`) are never in
    `OkVarAtScope ... r` and never collide with external/hoisted/other-live bindings. -/
theorem emitBufferDecl_vars_fresh {ctx : SimCtx} {r : LoopRef} {n : BufferNode}
    (hn : n ∈ ctx.ap.nodes) :
    (∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → v ≠ n.sym) ∧
    (∀ u, n.uncroppedSym = some u → ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → v ≠ u) ∧
    (∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ n.sym) ∧
    (∀ u, n.uncroppedSym = some u → ∀ a, 1 ≤ a → a < ctx.spec.loops.size → ctx.ap.resolved.loopVar a ≠ u) ∧
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ n.sym) ∧
    (∀ u, n.uncroppedSym = some u → ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ u) ∧
    (∀ b ∈ ctx.spec.buffers, b.sym ≠ n.sym → ∀ u, n.uncroppedSym = some u → b.sym ≠ u) ∧
    (∀ u, n.uncroppedSym = some u → u ≠ n.sym) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha hn
  have hSymLt := mem_buffers_sym_lt_nextVarId hv hbMem
  have hSanInit := ctx.ha.san_init
  have hSanLe := ctx.ha.san_wf.init_le
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro v hvOk hEq
    exact hvOk.2.1 (hEq ▸ List.mem_map.mpr ⟨n.expr, hbMem, hbSym⟩)
  · intro u hu v hvOk hEq
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1
    have hLt := hvOk.1
    rw [hEq] at hLt; omega
  · intro a ha1 haLt hEq
    have hFr := resolved_loopVars_fresh hv ha1 haLt
    have h1 := hSymLt.1; rw [hbSym, ← hEq] at h1; omega
  · intro u hu a ha1 haLt hEq
    have hFr := resolved_loopVars_fresh hv ha1 haLt
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1
    rw [← hEq] at hGe; omega
  · intro p hp hEq
    have hGe := (ctx.ha.hoisted_ids_range p hp).1
    have h2 := hSymLt.2; rw [hbSym, ← hEq] at h2; omega
  · intro u hu p hp
    exact (ctx.ha.uncropped_disjoint_hoisted n hn u hu).2.2 p hp
  · intro b hb _ u hu hEq
    have hLt := (mem_buffers_sym_lt_nextVarId hv hb).2
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1
    rw [← hEq] at hGe; omega
  · intro u hu hEq
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1
    have h2 := hSymLt.2; rw [hbSym, ← hEq] at h2; omega

/-- Helper: extending `SimInv` with a freshly allocated internal buffer `n` at scope `r`
    (with `done` reset to `False` on `n.sym`). -/
theorem SimInv.afterAlloc {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {n : BufferNode} (hn : n ∈ ctx.ap.nodes)
    (hInt : IsInternalBuf ctx.spec n.expr)
    (hStEq : ctx.ap.resolved.storeAt n.sym = r)
    (_hLiveNone : live n.sym = none)
    {elemSize : Int} {rawDims : List DimVal} {eAllocBox : List (Option Int × Option Int)}
    (hAllD : ∀ d ∈ rawDims, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded)
    (hEvAlloc : evalPureBox ctx.opEnv.exprFns env n.allocBounds = .ok eAllocBox)
    (hLenRaw : rawDims.length = n.expr.dims.length)
    (hContIff : ∀ c : Coord,
      (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔
      MathBuf.CoordInOptBox eAllocBox c) :
    let (id, buf, hAlloc) := st.heap.alloc rawDims elemSize n.expr.storage
    let env1 := match n.uncroppedSym with
      | some u => (env.set n.sym (.buf buf)).set u (.buf buf)
      | none => env.set n.sym (.buf buf)
    let info : LiveBufInfo :=
      { allocId := id, allocDims := rawDims, elemSize := elemSize,
        storage := n.expr.storage, fullBuf := buf, curBuf := buf }
    let live1 : LiveMap := fun v => if v == n.sym then some info else live v
    let done1 : DonePred := fun v c => if v = n.sym then False else done v c
    id.id = st.heap.allocs.length ∧
    hAlloc.allocs.length = st.heap.allocs.length + 1 ∧
    SimInv ctx r env1 live1 done1 { st with heap := hAlloc } ∧
    (∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → env1 v = env v) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hn
  obtain ⟨n', hfn', _, _, _, _, _, hStNode, hAllocEq, _, _, _, hUncIsSome⟩ := ctx.ha.nodes_complete n.expr hbMem
  rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
  have hStNodeR : n.storeAt = r := hStNode.trans (hbSym ▸ hStEq)
  obtain ⟨hNotOkS, hNotOkU, hNotLVS, hNotLVU, hNotHoistS, hNotHoistU, hNotBufU, hUncNeS⟩ :=
    emitBufferDecl_vars_fresh (r := r) hn
  -- Unpack `st.heap.alloc rawDims elemSize n.expr.storage`.
  dsimp only [Heap.alloc]
  set id : AllocId := ⟨st.heap.allocs.length⟩
  set buf : BufferVal :=
    { backing := .alloc id, elemSize := elemSize, dims := rawDims,
      coordMap := CoordMap.identity rawDims.length }
  set hAlloc : Heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩
  set env1 : Env := match n.uncroppedSym with
    | some u => (env.set n.sym (.buf buf)).set u (.buf buf)
    | none => env.set n.sym (.buf buf)
  set info : LiveBufInfo :=
    { allocId := id, allocDims := rawDims, elemSize := elemSize,
      storage := n.expr.storage, fullBuf := buf, curBuf := buf }
  set live1 : LiveMap := fun v => if v == n.sym then some info else live v
  set done1 : DonePred := fun v c => if v = n.sym then False else done v c
  have hEnvPres : ∀ v, v ≠ n.sym → (∀ u, n.uncroppedSym = some u → v ≠ u) → env1 v = env v := by
    intro v hns hnu
    dsimp only [env1]
    cases hu : n.uncroppedSym with
    | none => exact Env.set_ne env _ hns
    | some u => simp only [Env.set, beq_false_of_ne (hnu u hu), beq_false_of_ne hns, Bool.false_eq_true, ↓reduceIte]
  have hAgR : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → env1 v = env v :=
    fun v hvOk => hEnvPres v (hNotOkS v hvOk) (fun u hu => hNotOkU u hu v hvOk)
  have hAg0' : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env1 v = ctx.sanEnv v :=
    fun v hv0 => (hAgR v (okVarAtScope_mono (LoopNest.Ancestor_zero_of_lt hv.tree_wf hInv.hr) hv0)).trans (hInv.hAg0 v hv0)
  have hGetOld : ∀ id' : AllocId, id'.id < st.heap.allocs.length → hAlloc.get? id' = st.heap.get? id' := by
    intro id' hlt; simp [hAlloc, Heap.get?, List.getElem?_append_left hlt]
  have hGetSelf : hAlloc.get? id = some (Alloc.empty rawDims elemSize n.expr.storage) := by
    simp [hAlloc, id, Heap.get?]
  have hBufNb : NonBroadcast buf := fun d hd => by rw [(hAllD d hd).1]; omega
  have hBufNsa : NonSelfAliased buf := fun d hd => by
    rw [(hAllD d hd).2]; exact Or.inr (Or.inl (by decide : DimVal.unfolded ≤ 0))
  have hBufCM : CoordMapInRange buf := coordMapInRange_identity rawDims (.alloc id) elemSize
  have hBufInj : InjectiveStorage buf rawDims :=
    injectiveStorage_identity_unfolded rawDims (.alloc id) elemSize
      (fun d hd => by rw [(hAllD d hd).1]; omega)
      (fun d hd => by rw [(hAllD d hd).2]; decide)
  have hBufDom : ∀ c : Coord, buf.ContainsCoord c ↔ MathBuf.CoordInOptBox eAllocBox c := hContIff
  have hEvAlloc1 : evalPureBox ctx.opEnv.exprFns env1 n.allocBounds = .ok eAllocBox := by
    obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r hInv.hr n.expr hbMem
    rw [← hStNodeR, hAllocEq, Option.some.injEq] at hbox'; subst box'
    exact (evalPureBox_agreeOn_scope hSafe hAgR).trans hEvAlloc
  have hAllocLen : hAlloc.allocs.length = st.heap.allocs.length + 1 := by simp [hAlloc]
  have hReadOld : ∀ b' : BufferVal, (∀ id', b'.backing = .alloc id' → id'.id < st.heap.allocs.length) →
      ∀ c, hAlloc.readBuf b' c = st.heap.readBuf b' c := by
    intro b' hlt c
    unfold Heap.readBuf
    split
    · rfl
    · cases hbk : b'.backing with
      | none | const _ => rfl
      | alloc id' => dsimp only; rw [hGetOld id' (hlt id' hbk)]
  refine ⟨rfl, hAllocLen, ?_, hAgR⟩
  refine
    { hr := hInv.hr
      hHeapLen := by dsimp only; rw [hAllocLen]; have := hInv.hHeapLen; omega
      hFrame := ?_
      hAg0 := hAg0'
      hAncLV := ?_
      hHoist := ?_
      hExtIn := ?_
      hConst := ?_
      hExtOut := ?_
      hLiveSound := ?_
      hLiveProps := ?_
      hLiveDisj := ?_ }
  · -- `hFrame`
    constructor
    · intro id0 a0 hNotOut hg0
      have hlt0 : id0.id < st.heap.allocs.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv.hHeapLen
      rw [hGetOld id0 hlt0]; exact hInv.hFrame.1 id0 a0 hNotOut hg0
    · intro ob id0 a0 hob hbk hg0
      have hlt0 : id0.id < st.heap.allocs.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv.hHeapLen
      obtain ⟨aSt, hgSt, rest⟩ := hInv.hFrame.2 ob id0 a0 hob hbk hg0
      exact ⟨aSt, (hGetOld id0 hlt0).trans hgSt, rest⟩
  · -- `hAncLV`
    intro a ha1 haAnc
    have haLt := LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr haAnc
    obtain ⟨⟨v, hvE⟩, hStp⟩ := hInv.hAncLV a ha1 haAnc
    refine ⟨⟨v, (hEnvPres _ (hNotLVS a ha1 haLt) (fun u hu => hNotLVU u hu a ha1 haLt)).trans hvE⟩, fun sa hFind => ?_⟩
    obtain ⟨sa', _, hFind', _, _, _, hStSafe, _⟩ := ctx.ha.scopes_complete a ha1 haLt
    rw [hFind, Option.some.injEq] at hFind'; subst sa'
    obtain ⟨stp, hEvStp⟩ := hStp sa hFind
    have hAg0Eq : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → env1 w = env w :=
      fun w hw0 => hAgR w (okVarAtScope_mono (LoopNest.Ancestor_zero_of_lt hv.tree_wf hInv.hr) hw0)
    exact ⟨stp, (evalPureInt_agreeOn_scope hStSafe hAg0Eq).trans hEvStp⟩
  · -- `hHoist`
    intro p hp
    obtain ⟨val, hEv, hP⟩ := hInv.hHoist p hp
    exact ⟨val, hEv, (hEnvPres p.1 (hNotHoistS p hp) (fun u hu => hNotHoistU u hu p hp)).trans hP⟩
  · -- `hExtIn`
    intro i v ib hvi hib
    have hNe : v ≠ n.sym := fun hEq => hInt.2.1 (by rw [hbSym, ← hEq]; exact List.mem_of_getElem? hvi)
    obtain ⟨bi, hfbi, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi)
    have hbiMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbi
    have hEq := hEnvPres v hNe (fun u hu => hbiMem.2 ▸ hNotBufU bi hbiMem.1 (hbiMem.2.symm ▸ hNe) u hu)
    simpa [Env.lookupBuf, hEq] using hInv.hExtIn i v ib hvi hib
  · -- `hConst`
    intro b hb cb hcb
    have hNe : b.sym ≠ n.sym := fun hEq => by
      have hbEq : b = n.expr := Option.some.inj
        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans
         ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩))
      have hnc := hInt.2.2.2.1
      rw [← hbEq, hcb] at hnc; simp at hnc
    have hEq := hEnvPres b.sym hNe (hNotBufU b hb hNe)
    simpa [Env.lookupBuf, hEq] using hInv.hConst b hb cb hcb
  · -- `hExtOut`
    intro j v ob0 hj hob0
    have hNe : v ≠ n.sym := fun hEq => hInt.2.2.1 (by rw [hbSym, ← hEq]; exact List.mem_of_getElem? hj)
    obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj)
    have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, hDoneOld⟩ := hInv.hExtOut j v ob0 hj hob0
    have hEq := hEnvPres v hNe (fun u hu => hboMem.2 ▸ hNotBufU bo hboMem.1 (hboMem.2.symm ▸ hNe) u hu)
    refine ⟨curOb, by simpa [Env.lookupBuf, hEq] using hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, ?_, ?_⟩
    · intro hEx
      obtain ⟨curBox, eCurBox, hCur, hEv, hIff⟩ := hDom hEx
      obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r hInv.hr bo hboMem.1
      rw [hboMem.2, hCur, Option.some.injEq] at hbox'; subst box'
      exact ⟨curBox, eCurBox, hCur, (evalPureBox_agreeOn_scope hSafe hAgR).trans hEv, hIff⟩
    · intro mb hmb c hcOb0 hD1
      have hD0 : done v c := by simpa [done1, hNe] using hD1
      have hLtOb0 : ∀ id', ob0.backing = .alloc id' → id'.id < st.heap.allocs.length := by
        intro id' hbk
        have hL0 := ctx.hExt.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id' hbk
        cases hg0 : ctx.st₀.heap.get? id' with
        | none => simp [Heap.isLive, hg0] at hL0
        | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv.hHeapLen
      rw [hReadOld ob0 hLtOb0 c]; exact hDoneOld mb hmb c hcOb0 hD0
  · -- `hLiveSound`
    intro v info' hLv1
    dsimp only [live1] at hLv1
    by_cases hvN : v = n.sym
    · subst v; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hLv1; subst info'
      exact ⟨n.expr, (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩, hInt,
        by rw [hStEq]; exact LoopNest.Ancestor.refl r⟩
    · simp only [beq_false_of_ne hvN, Bool.false_eq_true, ↓reduceIte] at hLv1
      exact hInv.hLiveSound v info' hLv1
  · -- `hLiveProps`
    intro b info' hfb hLv1
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    dsimp only [live1] at hLv1
    by_cases hEq : b.sym = n.sym
    · simp only [beq_iff_eq.mpr hEq, ↓reduceIte, Option.some.injEq] at hLv1; subst info'
      have hbEq : b = n.expr := Option.some.inj
        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbM.1, hEq⟩).symm.trans
         ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩))
      subst b
      have hLkSym : env1.lookupBuf n.sym = some buf := by
        cases hu : n.uncroppedSym with
        | none => simp [env1, hu, Env.lookupBuf, RuntimeVal.asBuf?]
        | some u =>
          simp [env1, hu, Env.lookupBuf, Env.set, beq_false_of_ne (hUncNeS u hu).symm, RuntimeVal.asBuf?]
      have hLkUnc : ∀ n'' u, ctx.ap.findNode? n.sym = some n'' → n''.uncroppedSym = some u →
          env1.lookupBuf u = some buf := by
        intro n'' u hfn'' hu
        rw [hfn, Option.some.injEq] at hfn''; subst n''
        simp [env1, hu, Env.lookupBuf, RuntimeVal.asBuf?]
      have hLkIn : env1.lookupBuf (inputSymForUse ctx.ap n.sym) = some buf := by
        unfold inputSymForUse; rw [hfn]; dsimp only
        cases hNeed : n.needsUncropped with
        | false => exact hLkSym
        | true =>
          rw [hNeed] at hUncIsSome
          cases hu : n.uncroppedSym with
          | none => simp [hu] at hUncIsSome
          | some u => exact hLkUnc n u hfn hu
      refine ⟨hInv.hHeapLen, by dsimp only [info, id]; rw [hAllocLen]; omega,
        ⟨Alloc.empty rawDims elemSize n.expr.storage, hGetSelf, rfl, rfl, rfl, rfl⟩,
        hLenRaw, rfl, hBufNb, hBufNsa, hBufCM, hBufInj,
        ⟨n.allocBounds, eAllocBox, hStNode ▸ hAllocEq, hEvAlloc1, hBufDom⟩,
        hbSym.symm ▸ hLkSym, hbSym.symm ▸ hLkIn,
        fun n'' u hfn'' hu => hLkUnc n'' u (hbSym ▸ hfn'') hu,
        hLenRaw, Or.inl rfl, fun c hc => ⟨rfl, hc, rfl⟩, hBufNb, hBufNsa, hBufCM, hBufInj,
        fun _ => ⟨n.allocBounds, eAllocBox, by rw [← hStNodeR]; exact hAllocEq, hEvAlloc1, hBufDom⟩,
        fun mb _ => ⟨fun c hc => Or.inl ?_, fun c _ hD => by simp [done1, hbSym] at hD⟩⟩
      unfold Heap.readBuf
      rw [(containsCoord_iff buf c).mpr hc]
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, info, buf, hGetSelf]
      rfl
    · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hLv1
      have hLP := hInv.hLiveProps b info' hfb hLv1
      have hLtOld : info'.allocId.id < st.heap.allocs.length := hLP.2.1
      obtain ⟨aSt, hgSt, hAl, hDm, hEl, hSg⟩ := hLP.2.2.1
      have hEnvB : env1 b.sym = env b.sym := hEnvPres b.sym hEq (hNotBufU b hbM.1 hEq)
      have hUncNe : ∀ n'' u', ctx.ap.findNode? b.sym = some n'' → n''.uncroppedSym = some u' →
          u' ≠ n.sym ∧ ∀ u, n.uncroppedSym = some u → u' ≠ u := by
        intro n'' u' hfn'' hu'
        have hn''Mem : n'' ∈ ctx.ap.nodes := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn'').1
        have hn''Sym : n''.sym = b.sym := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn'').2
        have hGe := (ctx.ha.uncropped_disjoint_hoisted n'' hn''Mem u' hu').1
        refine ⟨fun heq => by
          have h2 := (mem_buffers_sym_lt_nextVarId hv hbMem).2
          have hSanInit := ctx.ha.san_init
          have hSanLe := ctx.ha.san_wf.init_le
          rw [hbSym, ← heq] at h2; omega, fun u hu heq => ?_⟩
        -- `n'' ≠ n` (since `n''.sym = b.sym ≠ n.sym`) contradicts `ha.uncropped_ids_nodup`!
        have hnNe : n'' ≠ n := fun h => hEq (hn''Sym ▸ congrArg BufferNode.sym h)
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hn''Mem
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hn
        have hij : i ≠ j := fun h => by subst h; exact hnNe (hgi.symm.trans hgj)
        -- Both `n''` and `n` appear in `ap.nodes` with `uncroppedSym = some u`.
        have hAuxNd : ∀ (l : List BufferNode), (l.filterMap (·.uncroppedSym)).Nodup →
            ∀ (a1 a2 : BufferNode), a1 ∈ l → a2 ∈ l → a1.uncroppedSym = some u → a2.uncroppedSym = some u →
            ∀ (i1 i2 : Nat), l[i1]? = some a1 → l[i2]? = some a2 → i1 = i2 := by
          intro l; induction l with
          | nil => intro _ _ _ _ _ _ _ _ _ h1 _; simp at h1
          | cons hd tl ih =>
            intro hnd a1 a2 _ _ hu1 hu2 i1 i2 h1 h2
            cases i1 with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at h1; subst h1
              cases i2 with
              | zero => rfl
              | succ j2 =>
                simp only [List.getElem?_cons_succ] at h2
                simp only [List.filterMap_cons, hu1, List.nodup_cons] at hnd
                exact False.elim (hnd.1 (List.mem_filterMap.mpr ⟨a2, List.mem_of_getElem? h2, hu2⟩))
            | succ j1 =>
              simp only [List.getElem?_cons_succ] at h1
              cases i2 with
              | zero =>
                simp only [List.getElem?_cons_zero, Option.some.injEq] at h2; subst h2
                simp only [List.filterMap_cons, hu2, List.nodup_cons] at hnd
                exact False.elim (hnd.1 (List.mem_filterMap.mpr ⟨a1, List.mem_of_getElem? h1, hu1⟩))
              | succ j2 =>
                simp only [List.getElem?_cons_succ] at h2
                have hndTl : (tl.filterMap (·.uncroppedSym)).Nodup := by
                  cases hhd : hd.uncroppedSym with
                  | none => simpa [List.filterMap_cons, hhd] using hnd
                  | some _ => exact (List.nodup_cons.mp (by simpa [List.filterMap_cons, hhd] using hnd)).2
                exact congrArg Nat.succ (ih hndTl a1 a2 (List.mem_of_getElem? h1) (List.mem_of_getElem? h2) hu1 hu2 j1 j2 h1 h2)
        exact hij (hAuxNd ctx.ap.nodes ctx.ha.uncropped_ids_nodup n'' n hn''Mem hn (heq ▸ hu') hu i j
          (by rw [List.getElem?_eq_getElem hi, hgi]) (by rw [List.getElem?_eq_getElem hj, hgj]))
      have hLkIn1 : env1.lookupBuf (inputSymForUse ctx.ap b.sym) = some info'.fullBuf := by
        have hOld := hLP.2.2.2.2.2.2.2.2.2.2.2.1
        unfold inputSymForUse at hOld ⊢
        cases hfnB : ctx.ap.findNode? b.sym with
        | none => rw [hfnB] at hOld; dsimp only at hOld ⊢; simpa [Env.lookupBuf, hEnvB] using hOld
        | some nB =>
          rw [hfnB] at hOld; dsimp only at hOld ⊢
          cases hNeedB : nB.needsUncropped with
          | false => rw [hNeedB] at hOld; simpa [Env.lookupBuf, hEnvB] using hOld
          | true =>
            rw [hNeedB] at hOld
            cases huB : nB.uncroppedSym with
            | none => simpa [huB, Env.lookupBuf, hEnvB] using hOld
            | some uB =>
              obtain ⟨hne1, hne2⟩ := hUncNe nB uB hfnB huB
              have hEqU := hEnvPres uB hne1 hne2
              simpa [huB, Env.lookupBuf, hEqU] using hOld
      obtain ⟨allocBox, eAllocB, hAlBox, hEvAlB, hAlIff⟩ := hLP.2.2.2.2.2.2.2.2.2.1
      obtain ⟨_, _, _, hStAncB⟩ := hInv.hLiveSound b.sym info' hLv1
      have hStLtB := LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr hStAncB
      have hEvAlB1 : evalPureBox ctx.opEnv.exprFns env1 allocBox = .ok eAllocB := by
        obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete (ctx.ap.resolved.storeAt b.sym) hStLtB b hbM.1
        rw [hAlBox, Option.some.injEq] at hbox'; subst box'
        exact (evalPureBox_agreeOn_scope hSafe (fun v hvA => hAgR v (okVarAtScope_mono hStAncB hvA))).trans hEvAlB
      have hReadFull : ∀ c, hAlloc.readBuf info'.fullBuf c = st.heap.readBuf info'.fullBuf c :=
        hReadOld info'.fullBuf (fun id' hbk => by rw [hLP.2.2.2.2.1, BufBacking.alloc.injEq] at hbk; subst id'; exact hLtOld)
      refine ⟨hLP.1, by rw [hAllocLen]; omega, ⟨aSt, (hGetOld info'.allocId hLtOld).trans hgSt, hAl, hDm, hEl, hSg⟩,
        hLP.2.2.2.1, hLP.2.2.2.2.1, hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.1,
        ⟨allocBox, eAllocB, hAlBox, hEvAlB1, hAlIff⟩,
        by simpa [Env.lookupBuf, hEnvB] using hLP.2.2.2.2.2.2.2.2.2.2.1,
        hLkIn1,
        fun n'' u' hfn'' hu' => by
          obtain ⟨hne1, hne2⟩ := hUncNe n'' u' hfn'' hu'
          simpa [Env.lookupBuf, hEnvPres u' hne1 hne2] using hLP.2.2.2.2.2.2.2.2.2.2.2.2.1 n'' u' hfn'' hu',
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ?_, ?_⟩
      · intro hEx
        obtain ⟨curBox, eCurBox, hCur, hEv, hIff⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 hEx
        obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r hInv.hr b hbM.1
        rw [hCur, Option.some.injEq] at hbox'; subst box'
        exact ⟨curBox, eCurBox, hCur, (evalPureBox_agreeOn_scope hSafe hAgR).trans hEv, hIff⟩
      · intro mb hmb
        obtain ⟨hV, hD⟩ := hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 mb hmb
        exact ⟨fun c hc => by rw [hReadFull c]; exact hV c hc,
               fun c hc hd1 => by rw [hReadFull c]; exact hD c hc (by simpa [done1, hEq] using hd1)⟩
  · -- `hLiveDisj`
    intro v₁ v₂ i₁ i₂ hne h1 h2
    dsimp only [live1] at h1 h2
    by_cases hv1 : v₁ = n.sym
    · subst v₁
      simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst i₁
      simp only [beq_false_of_ne hne.symm, Bool.false_eq_true, ↓reduceIte] at h2
      obtain ⟨b₂, hfb₂, _, _⟩ := hInv.hLiveSound v₂ i₂ h2
      have hbm2 := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₂
      have hLt2 := (hInv.hLiveProps b₂ i₂ (hbm2.2 ▸ hfb₂) (hbm2.2.symm ▸ h2)).2.1
      intro hEq; rw [← hEq] at hLt2; dsimp only [info, id] at hLt2; omega
    · simp only [beq_false_of_ne hv1, Bool.false_eq_true, ↓reduceIte] at h1
      by_cases hv2 : v₂ = n.sym
      · subst v₂
        simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2; subst i₂
        obtain ⟨b₁, hfb₁, _, _⟩ := hInv.hLiveSound v₁ i₁ h1
        have hbm1 := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₁
        have hLt1 := (hInv.hLiveProps b₁ i₁ (hbm1.2 ▸ hfb₁) (hbm1.2.symm ▸ h1)).2.1
        intro hEq; rw [hEq] at hLt1; dsimp only [info, id] at hLt1; omega
      · simp only [beq_false_of_ne hv2, Bool.false_eq_true, ↓reduceIte] at h2
        exact hInv.hLiveDisj v₁ v₂ i₁ i₂ hne h1 h2

/-- Helper: restoring `SimInv` after exiting `emitBufferDecl n` (freeing `id` and dropping `n.sym`
    from `live1` back to `live`, restoring `done` on `n.sym`). -/
theorem SimInv.afterFree {ctx : SimCtx} {r : LoopRef} {env env1 : Env} {live : LiveMap}
    {done done_out : DonePred} {st st_out : RuntimeState}
    (hInv0 : SimInv ctx r env live done st)
    {n : BufferNode} (hInt : IsInternalBuf ctx.spec n.expr) (hbSym : n.expr.sym = n.sym)
    (hLiveNone : live n.sym = none)
    {info : LiveBufInfo} (hIdEq : info.allocId.id = st.heap.allocs.length)
    (hLenOut : st.heap.allocs.length + 1 ≤ st_out.heap.allocs.length)
    (hInvOut : SimInv ctx r env1 (fun v => if v == n.sym then some info else live v) done_out st_out) :
    let st_exit := { st_out with heap := st_out.heap.freeIfAlive info.allocId }
    let done_exit : DonePred := fun v c => if v = n.sym then done v c else done_out v c
    SimInv ctx r env live done_exit st_exit ∧
    st.heap.allocs.length ≤ st_exit.heap.allocs.length := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hFreeLen, hFreeGet⟩ := Heap.freeIfAlive_props st_out.heap info.allocId
  set st_exit := { st_out with heap := st_out.heap.freeIfAlive info.allocId }
  set done_exit : DonePred := fun v c => if v = n.sym then done v c else done_out v c
  have hReadPres : ∀ b' : BufferVal, (∀ id', b'.backing = .alloc id' → id'.id < st.heap.allocs.length) →
      ∀ c, st_exit.heap.readBuf b' c = st_out.heap.readBuf b' c := by
    intro b' hlt c
    unfold Heap.readBuf
    split
    · rfl
    · cases hbk : b'.backing with
      | none | const _ => rfl
      | alloc id' =>
        have hne : id' ≠ info.allocId := fun hEq => by have := hlt id' hbk; rw [hEq, hIdEq] at this; omega
        exact congrArg (fun x => match x with | some a => if a.alive then a.read (b'.toAllocCoord c) else none | none => none)
          (hFreeGet id' hne)
  refine ⟨?_, by dsimp only [st_exit]; omega⟩
  refine
    { hr := hInv0.hr
      hHeapLen := by dsimp only [st_exit]; have := hInv0.hHeapLen; omega
      hFrame := ?_
      hAg0 := hInv0.hAg0
      hAncLV := hInv0.hAncLV
      hHoist := hInv0.hHoist
      hExtIn := hInv0.hExtIn
      hConst := hInv0.hConst
      hExtOut := ?_
      hLiveSound := hInv0.hLiveSound
      hLiveProps := ?_
      hLiveDisj := hInv0.hLiveDisj }
  · -- `hFrame`
    constructor
    · intro id0 a0 hNotOut hg0
      have hne : id0 ≠ info.allocId := fun hEq => by
        have hlt := (List.getElem?_eq_some_iff.mp hg0).1
        rw [hEq, hIdEq] at hlt; have := hInv0.hHeapLen; omega
      dsimp only [st_exit]; rw [hFreeGet id0 hne]; exact hInvOut.hFrame.1 id0 a0 hNotOut hg0
    · intro ob id0 a0 hob hbk hg0
      have hne : id0 ≠ info.allocId := fun hEq => by
        have hlt := (List.getElem?_eq_some_iff.mp hg0).1
        rw [hEq, hIdEq] at hlt; have := hInv0.hHeapLen; omega
      obtain ⟨a1, hg1, rest⟩ := hInvOut.hFrame.2 ob id0 a0 hob hbk hg0
      exact ⟨a1, (hFreeGet id0 hne).trans hg1, rest⟩
  · -- `hExtOut`
    intro j v ob0 hj hob0
    obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, _⟩ := hInv0.hExtOut j v ob0 hj hob0
    obtain ⟨_, _, _, _, _, _, _, _, _, _, hDoneOut⟩ := hInvOut.hExtOut j v ob0 hj hob0
    have hNe : v ≠ n.sym := fun hEq => hInt.2.2.1 (by rw [hbSym, ← hEq]; exact List.mem_of_getElem? hj)
    refine ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, fun mb hmb c hcOb0 hDE => ?_⟩
    have hDO : done_out v c := by simpa [done_exit, hNe] using hDE
    have hLtOb0 : ∀ id', ob0.backing = .alloc id' → id'.id < st.heap.allocs.length := by
      intro id' hbk
      have hL0 := ctx.hExt.2.2.2.2.1 ob0 (List.mem_of_getElem? hob0) id' hbk
      cases hg0 : ctx.st₀.heap.get? id' with
      | none => simp [Heap.isLive, hg0] at hL0
      | some _ => exact Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hg0).1 hInv0.hHeapLen
    rw [hReadPres ob0 hLtOb0 c]; exact hDoneOut mb hmb c hcOb0 hDO
  · -- `hLiveProps`
    intro b info0 hfb hLv0
    have hNe : b.sym ≠ n.sym := fun hEq => by rw [hEq, hLiveNone] at hLv0; simp at hLv0
    have hLP0 := hInv0.hLiveProps b info0 hfb hLv0
    have hLv1 : (if b.sym == n.sym then some info else live b.sym) = some info0 := by
      simp [beq_false_of_ne hNe, hLv0]
    have hLPOut := hInvOut.hLiveProps b info0 hfb hLv1
    have hIdNe : info0.allocId ≠ info.allocId := fun hEq => by
      have hlt := hLP0.2.1; rw [hEq, hIdEq] at hlt; omega
    obtain ⟨a1, hg1, hAl1, hDm1, hEl1, hSg1⟩ := hLPOut.2.2.1
    have hReadFull : ∀ c, st_exit.heap.readBuf info0.fullBuf c = st_out.heap.readBuf info0.fullBuf c :=
      hReadPres info0.fullBuf (fun id' hbk => by rw [hLP0.2.2.2.2.1, BufBacking.alloc.injEq] at hbk; subst id'; exact hLP0.2.1)
    refine ⟨hLP0.1, by dsimp only [st_exit]; omega,
      ⟨a1, (hFreeGet info0.allocId hIdNe).trans hg1, hAl1, hDm1, hEl1, hSg1⟩,
      hLP0.2.2.2.1, hLP0.2.2.2.2.1, hLP0.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.1,
      hLP0.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP0.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, ?_⟩
    intro mb hmb
    obtain ⟨hV, hD⟩ := hLPOut.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2 mb hmb
    exact ⟨fun c hc => by rw [hReadFull c]; exact hV c hc,
           fun c hc hde => by rw [hReadFull c]; exact hD c hc (by simpa [done_exit, hNe] using hde)⟩

/-- Helper: every `n ∈ scopeOwnedNodes ap r` is an internal buffer stored at `r` whose symbol
    never escapes scope `r`. -/
theorem mem_scopeOwnedNodes_props {ctx : SimCtx} {r : LoopRef} {n : BufferNode}
    (_hr : r < ctx.spec.loops.size)
    (hn : n ∈ scopeOwnedNodes ctx.ap r) :
    n ∈ ctx.ap.nodes ∧ IsInternalBuf ctx.spec n.expr ∧ n.expr.sym = n.sym ∧
    ctx.ap.resolved.storeAt n.sym = r ∧ ¬ EscapesScope ctx r n.sym := by
  have hv := ctx.ha.resolved_valid
  simp only [scopeOwnedNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hn
  obtain ⟨hnMem, ⟨⟨⟨⟨hni, hno⟩, hnc⟩, hProdSome⟩, hStEq⟩⟩ := hn
  obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hnMem
  obtain ⟨n', hfn', _, _, hIsIn, hIsOut, hIsConst, hStNode, _⟩ := ctx.ha.nodes_complete n.expr hbMem
  rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
  have hNotIn : n.expr.sym ∉ ctx.spec.inputs := fun h => by
    have h1 : n.isInput = true := by rw [hIsIn]; simpa using h
    rw [hni] at h1; cases h1
  have hNotOut : n.expr.sym ∉ ctx.spec.outputs := fun h => by
    have h1 : n.isOutput = true := by rw [hIsOut]; simpa using h
    rw [hno] at h1; cases h1
  have hConstNone : n.expr.constant.isNone = true := by
    rw [hnc] at hIsConst
    cases hcb : n.expr.constant <;> simp [hcb] at hIsConst ⊢
  have hInt : IsInternalBuf ctx.spec n.expr :=
    ⟨hbMem, hNotIn, hNotOut, hConstNone, by rw [hbSym, ← ctx.ha.spec_eq]; exact hProdSome⟩
  have hStEq' : ctx.ap.resolved.storeAt n.sym = r := by rw [← hbSym, ← hStNode, hStEq]
  have hNotEsc : ¬ EscapesScope ctx r n.sym := by
    rintro (hOut | ⟨g, hg, ⟨inp, hinp, hEq⟩, hNotAncR⟩)
    · exact hNotOut (hbSym.symm ▸ hOut)
    · cases hProd : ctx.spec.findProducer? n.expr.sym with
      | none => have hPS := hInt.2.2.2.2; rw [hProd] at hPS; simp at hPS
      | some f =>
        have hAnc := (hv.storeAt_internal_valid n.expr hbMem hNotIn hNotOut hConstNone f hProd).2.2 g hg ⟨inp, hinp, hEq.trans hbSym.symm⟩
        rw [hbSym, hStEq'] at hAnc
        exact hNotAncR hAnc
  exact ⟨hnMem, hInt, hbSym, hStEq', hNotEsc⟩

/-- **Soundness of `(scopeOwnedNodes ap r).foldr emitBufferDecl body`** (CPS-style over any `nodes`). -/
theorem scopeOwnedNodes_sound {ctx : SimCtx} {r : LoopRef} {body : Stmt} :
    ∀ (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState},
      (∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) →
      (nodes.map (·.sym)).Nodup →
      (∀ n ∈ nodes, live n.sym = none) →
      SimInv ctx r env live done st →
      ScopePreDone ctx r env done [] →
      (∀ env_f live_f done_in st_in st_out,
        SimInv ctx r env_f live_f done_in st_in →
        ScopePreDone ctx r env_f done_in [] →
        (∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → env_f v = env v) →
        (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
        (∀ n ∈ nodes, (live_f n.sym).isSome = true) →
        (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) →
        st.heap.allocs.length ≤ st_in.heap.allocs.length →
        EvalStmt ctx.rtEnv env_f st_in body (.ok st_out) →
        ∃ done_out,
          SimInv ctx r env_f live_f done_out st_out ∧
          ScopePostDone ctx r env_f done_in done_out ∧
          st_in.heap.allocs.length ≤ st_out.heap.allocs.length) →
      EvalStmt ctx.rtEnv env st (nodes.foldr emitBufferDecl body) (.ok st') →
      ∃ done',
        SimInv ctx r env live done' st' ∧
        ScopePostDone ctx r env done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length
  | [], env, live, done, st, st', _, _, _, hInv, hPre, hBody, hEv =>
    hBody env live done st st' hInv hPre (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => by simp at h)
      (fun _ _ _ => Iff.rfl) (Nat.le_refl _) hEv
  | n :: rest, env, live, done, st, st', hSub, hNd, hNone, hInv, hPre, hBody, hEv => by
    have hv := ctx.ha.resolved_valid
    obtain ⟨hnNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    obtain ⟨hnMem, hInt, hbSym, hStEq, hNotEsc⟩ :=
      mem_scopeOwnedNodes_props hInv.hr (hSub n List.mem_cons_self)
    obtain ⟨n', hfn', _, _, _, _, _, hStNode, hAllocEq, hElemSafe, _, _, _⟩ :=
      ctx.ha.nodes_complete n.expr hInt.1
    have hfn : ctx.ap.findNode? n.sym = some n := (findNode?_eq_some_iff ctx.ha.nodes_nodup).mpr ⟨hnMem, rfl⟩
    rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
    have hStNodeR : n.storeAt = r := hStNode.trans (hbSym ▸ hStEq)
    obtain ⟨box', hbox', _, hAllocSafe, hAllocBnd⟩ := ctx.ha.scopeBounds_complete r hInv.hr n.expr hInt.1
    rw [← hStNodeR, hAllocEq, Option.some.injEq] at hbox'; subst box'
    -- Peel `.allocate` from `emitBufferDecl n ...`.
    simp only [List.foldr_cons, emitBufferDecl] at hEv
    generalize hOutEq : EvalOutcome.ok st' = outFinal at hEv
    cases hEv with
    | allocate_fail _ _ _ => simp at hOutEq
    | @allocate_ok _ _ st₁ st₂ _ _ _ _ _ elemSize rawDims id buf hAlloc out hEvEl hEvDims _ _ hAllocEqS hWithClone =>
      cases out with
      | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok st_out =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq
        subst st'
        have hElemPure := (hElemSafe hInt.2.1 hInt.2.2.1).1
        have hSt1Eq : st₁ = st := ((evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hElemPure).mp hEvEl).2
        subst st₁
        obtain ⟨hst2, hDrop, _, hAllD, eAllocBox, hEvAlloc, hLenRaw, hContIff⟩ :=
          evalDimExprs_alloc_props (boxSafe_true_of_scope hAllocSafe) (hAllocBnd hInt.2.1) hEvDims
        subst st₂
        rw [hDrop] at hAllocEqS
        -- Unpack `st.heap.alloc rawDims elemSize n.expr.storage = (id, buf, hAlloc)`.
        have hAllocDef := hInv.afterAlloc (elemSize := elemSize) hnMem hInt hStEq (hNone n List.mem_cons_self) hAllD (ctx.hRef.exprFns_eq ▸ hEvAlloc) (by omega) hContIff
        unfold Heap.alloc at hAllocEqS
        simp only [Prod.mk.injEq] at hAllocEqS
        rcases hAllocEqS with ⟨rfl, rfl, rfl⟩
        dsimp only [Heap.alloc] at hAllocDef
        obtain ⟨hIdEq, hAllocLen, hInv1, hAgR⟩ := hAllocDef
        set id : AllocId := ⟨st.heap.allocs.length⟩
        set buf : BufferVal :=
          { backing := .alloc id, elemSize := elemSize, dims := rawDims,
            coordMap := CoordMap.identity rawDims.length }
        set hAlloc : Heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩
        set env1 : Env := match n.uncroppedSym with
          | some u => (env.set n.sym (.buf buf)).set u (.buf buf)
          | none => env.set n.sym (.buf buf)
        set info : LiveBufInfo :=
          { allocId := id, allocDims := rawDims, elemSize := elemSize,
            storage := n.expr.storage, fullBuf := buf, curBuf := buf }
        set live1 : LiveMap := fun v => if v == n.sym then some info else live v
        set done1 : DonePred := fun v c => if v = n.sym then False else done v c
        -- Peel optional `.cloneBuffer`.
        have hEvRest : EvalStmt ctx.rtEnv env1 { st with heap := hAlloc } (rest.foldr emitBufferDecl body) (.ok st_out) := by
          cases hu : n.uncroppedSym with
          | none =>
            simp only [hu] at hWithClone
            simpa [env1, hu] using hWithClone
          | some u =>
            simp only [hu] at hWithClone
            cases hWithClone with
            | cloneBuffer hLkC hBodyC =>
              simp only [Env.lookupBuf, Env.set, beq_self_eq_true, ↓reduceIte, Option.bind_some, RuntimeVal.asBuf?, Option.some.injEq] at hLkC
              subst hLkC
              simpa [env1, hu, BufferVal.clone_eq] using hBodyC
        have hPre1 : ScopePreDone ctx r env1 done1 [] := by
          have hRst := hPre.reset_owned_nil hInv.hr hInt (hbSym ▸ hStEq)
          rw [hbSym] at hRst
          exact hRst.env_congr hInv.hr hAgR
        have hNone1 : ∀ m ∈ rest, live1 m.sym = none := by
          intro m hm
          have hne : m.sym ≠ n.sym := fun heq => hnNotInR (List.mem_map.mpr ⟨m, hm, heq⟩)
          simp only [live1, beq_false_of_ne hne, Bool.false_eq_true, ↓reduceIte]
          exact hNone m (List.mem_cons_of_mem _ hm)
        obtain ⟨done_out, hInvOut, hPostOut, hLenOut⟩ :=
          scopeOwnedNodes_sound rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) hNdR hNone1 hInv1 hPre1
            (fun env_f live_f done_in st_in st_o hInvF hPreF hAgF hLvOut hLvIn hDoneIn hLenIn hEvB =>
              hBody env_f live_f done_in st_in st_o hInvF hPreF
                (fun v hvOk => (hAgF v hvOk).trans (hAgR v hvOk))
                (fun v hvNot => by
                  simp only [List.map_cons, List.mem_cons, not_or] at hvNot
                  rw [hLvOut v hvNot.2]
                  simp only [live1, beq_false_of_ne hvNot.1, Bool.false_eq_true, ↓reduceIte])
                (fun m hm => by
                  rcases List.mem_cons.mp hm with hmEq | hmR
                  · rw [hmEq, hLvOut n.sym hnNotInR]; simp [live1]
                  · exact hLvIn m hmR)
                (fun v c hvNot => by
                  simp only [List.map_cons, List.mem_cons, not_or] at hvNot
                  exact (hDoneIn v c hvNot.2).trans (by simp [done1, hvNot.1]))
                (by dsimp only [hAlloc] at hLenIn; simp only [List.length_append, List.length_singleton] at hLenIn; omega) hEvB)
            hEvRest
        have hLenOut' : st.heap.allocs.length + 1 ≤ st_out.heap.allocs.length := by
          dsimp only [hAlloc] at hLenOut; simp only [List.length_append, List.length_singleton] at hLenOut; omega
        obtain ⟨hInvExit, hLenExit⟩ :=
          hInv.afterFree hInt hbSym (hNone n List.mem_cons_self) hIdEq hLenOut' hInvOut
        refine ⟨fun v c => if v = n.sym then done v c else done_out v c, hInvExit, ?_, hLenExit⟩
        -- Build `ScopePostDone ctx r env done done_exit` from `hPostOut`!
        refine ⟨fun v c hd => ?_, fun f hf hAf o ho hEsc => ?_⟩
        · by_cases hEq : v = n.sym
          · subst v; simp [hd]
          · simp only [hEq, ↓reduceIte]; exact hPostOut.1 v c (by simp [done1, hEq, hd])
        · have hNeO : o.buffer ≠ n.sym := fun hEq => hNotEsc (hEq ▸ hEsc)
          obtain ⟨ob, eob, hOb, hEvOb, hDOut⟩ := hPostOut.2 f hf hAf o ho hEsc
          obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho
          have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
          obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r hInv.hr bo hboMem.1
          rw [hboMem.2, hOb, Option.some.injEq] at hOb'; subst ob'
          have hEvEnv : evalPureBox ctx.opEnv.exprFns env ob = .ok eob := by
            rw [← evalPureBox_agreeOn_scope hSafe hAgR]; exact hEvOb
          exact ⟨ob, eob, hOb, hEvEnv, fun x hx => by simp [hNeO, hDOut x hx]⟩

/-- Helper: in `CompleteCtx`, any bounded analyzed box at scope `r` evaluates cleanly under `env`
    when `SimInv ctx r env live done st` holds. -/
theorem CompleteCtx.evalScopeBounds_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} (hb : b ∈ ctx.spec.buffers) (hnc : b.constant.isNone = true)
    {box : BoxExpr} (hbox : ctx.ap.scopeBoundsAt r b.sym = some box) :
    ∃ eBox, evalPureBox ctx.opEnv.exprFns env box = .ok eBox := by
  have hv := ctx.ha.resolved_valid
  have hExtOutBufs : ∀ v ∈ ctx.spec.outputs, ∃ ob, ctx.rootEnv.lookupBuf v = some ob := by
    intro v hvOut
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
    have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
    exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.hExt.2.2.1 ctx.hRootEnv j v ctx.outBufs[j]
      (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
  have hSteps : ∀ a, 1 ≤ a → a < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? a = some node →
      ∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s := by
    intro a ha1 haLt node hget
    rw [loopNest_get?_eq ha1] at hget
    obtain ⟨⟨s, hs, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hget)
    exact ⟨s, hs⟩
  have hMono := (analyze_mono_reqBox hv cctx.hRun ctx.hSan hExtOutBufs cctx.hReq).2.2.2 hSteps
  have hSub := hMono.1 r hInv.hr env hInv.hAg0 (fun a ha1 haAnc => (hInv.hAncLV a ha1 haAnc).1)
    b hb hnc box hbox
  apply evalPureBox_of_getElem?_ok
  intro d iv hd
  obtain ⟨box', hbox', hLenBox, _, _⟩ := ctx.ha.scopeBounds_complete r hInv.hr b hb
  rw [hbox, Option.some.injEq] at hbox'; subst box'
  have hdLt : d < (cctx.reqBox b.sym).length := by
    have h1 := (List.getElem?_eq_some_iff.mp hd).1
    have h2 := cctx.hReq.ranks b hb
    omega
  obtain ⟨oi, hEv, _⟩ := hSub.2 d iv (cctx.reqBox b.sym)[d] hd (List.getElem?_eq_getElem hdLt)
  exact ⟨oi, hEv⟩

/-- **Completeness / Progress of `(scopeOwnedNodes ap r).foldr emitBufferDecl body`** (CPS-style). -/
theorem scopeOwnedNodes_complete {ctx : SimCtx} (cctx : CompleteCtx ctx) {r : LoopRef} {body : Stmt} :
    ∀ (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      (∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) →
      (nodes.map (·.sym)).Nodup →
      (∀ n ∈ nodes, live n.sym = none) →
      SimInv ctx r env live done st →
      ScopePreDone ctx r env done [] →
      (∀ env_f live_f done_in st_in,
        SimInv ctx r env_f live_f done_in st_in →
        ScopePreDone ctx r env_f done_in [] →
        (∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v → env_f v = env v) →
        (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
        (∀ n ∈ nodes, (live_f n.sym).isSome = true) →
        (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) →
        st.heap.allocs.length ≤ st_in.heap.allocs.length →
        ∃ st_out, EvalStmt ctx.rtEnv env_f st_in body (.ok st_out)) →
      ∃ st', EvalStmt ctx.rtEnv env st (nodes.foldr emitBufferDecl body) (.ok st')
  | [], env, live, done, st, _, _, _, hInv, hPre, hBody =>
    hBody env live done st hInv hPre (fun _ _ => rfl) (fun _ _ => rfl) (fun _ h => by simp at h)
      (fun _ _ _ => Iff.rfl) (Nat.le_refl _)
  | n :: rest, env, live, done, st, hSub, hNd, hNone, hInv, hPre, hBody => by
    have hv := ctx.ha.resolved_valid
    obtain ⟨hnNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    obtain ⟨hnMem, hInt, hbSym, hStEq, _⟩ :=
      mem_scopeOwnedNodes_props hInv.hr (hSub n List.mem_cons_self)
    obtain ⟨n', hfn', _, _, _, _, _, hStNode, hAllocEq, hElemSafe, hElemEq, _, _⟩ :=
      ctx.ha.nodes_complete n.expr hInt.1
    have hfn : ctx.ap.findNode? n.sym = some n := (findNode?_eq_some_iff ctx.ha.nodes_nodup).mpr ⟨hnMem, rfl⟩
    rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
    have hStNodeR : n.storeAt = r := hStNode.trans (hbSym ▸ hStEq)
    obtain ⟨box', hbox', hAllocLenB, hAllocSafe, hAllocBnd⟩ := ctx.ha.scopeBounds_complete r hInv.hr n.expr hInt.1
    rw [← hStNodeR, hAllocEq, Option.some.injEq] at hbox'; subst box'
    -- Evaluate `n.elemSize ≥ 0` in `env`.
    obtain ⟨elemSize, hElRoot, hElNonneg⟩ := cctx.hIntElemSz n.expr hInt.1 hInt.2.1 hInt.2.2.1 hInt.2.2.2.1
    have hElEnv : evalPureInt ctx.opEnv.exprFns env n.elemSize = .ok elemSize := by
      rw [evalPureInt_agreeOn_scope (hElemSafe hInt.2.1 hInt.2.2.1) hInv.hAg0]
      rw [hElemEq hInt.2.1 hInt.2.2.1 hInt.2.2.2.1 ctx.hSan]; exact hElRoot
    have hEvEl : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) env st n.elemSize = .ok (elemSize, st) := by
      rw [ctx.hRef.exprFns_eq]
      exact (evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) (hElemSafe hInt.2.1 hInt.2.2.1).1).mpr ⟨hElEnv, rfl⟩
    -- Evaluate `n.allocBounds` cleanly via `CompleteCtx.evalScopeBounds_ok`.
    obtain ⟨eAllocBox, hEvAlloc⟩ := cctx.evalScopeBounds_ok hInv hInt.1 hInt.2.2.2.1 (by rw [← hStNodeR]; exact hAllocEq)
    have hBndAll : ∀ oi ∈ eAllocBox, ∃ lo hi, oi = (some lo, some hi) := by
      obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvAlloc
      intro oi hoi
      obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hoi
      have hdB : d < n.allocBounds.length := by omega
      obtain ⟨oi', hoi', hEvD⟩ := hMapE d n.allocBounds[d] (List.getElem?_eq_getElem hdB)
      rw [List.getElem?_eq_getElem hd, hgd, Option.some.injEq] at hoi'; subst oi'
      have hIvB := List.all_eq_true.mp (hAllocBnd hInt.2.1) n.allocBounds[d] (List.getElem_mem hdB)
      simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hIvB
      obtain ⟨⟨eL, hL⟩, ⟨eH, hH⟩⟩ := hIvB
      unfold evalPureInterval at hEvD; rw [hL, hH] at hEvD
      cases h1 : evalPureInt ctx.opEnv.exprFns env eL with | error _ => simp [h1, Except.map, bind, Except.bind] at hEvD | ok lo =>
      cases h2 : evalPureInt ctx.opEnv.exprFns env eH with | error _ => simp [h1, h2, Except.map, bind, Except.bind] at hEvD | ok hi =>
      simp only [h1, h2, Except.map, bind, Except.bind, Except.ok.injEq] at hEvD
      exact ⟨lo, hi, hEvD.symm⟩
    let rawDims : List DimVal := eAllocBox.map fun p =>
      { min := p.1.getD 0, max := p.2.getD 0, stride := 1, foldFactor := DimVal.unfolded }
    have hEvDims : evalDimExprs ctx.rtEnv.exprFns (fun _ => true) env st
        (n.allocBounds.map fun iv => { bounds := iv, stride := none, foldFactor := none })
        1 DimVal.unfolded = .ok (rawDims, st) := by
      rw [ctx.hRef.exprFns_eq]
      refine (evalDimExprs_alloc_iff (boxSafe_true_of_scope hAllocSafe) (hAllocBnd hInt.2.1)).mpr
        ⟨rfl, eAllocBox, hEvAlloc, by simp [rawDims], fun d dv oi hdR hdE => ?_⟩
      obtain ⟨lo, hi, hEqOi⟩ := hBndAll oi (List.mem_of_getElem? hdE)
      rw [List.getElem?_map, hdE, hEqOi] at hdR
      simp only [Option.map_some, Option.some.injEq] at hdR; subst dv
      exact ⟨hEqOi, rfl, rfl⟩
    obtain ⟨_, hDrop, hExtNonneg, hAllD, eAllocBox', hEvAlloc', hLenRaw, hContIff⟩ :=
      evalDimExprs_alloc_props (boxSafe_true_of_scope hAllocSafe) (hAllocBnd hInt.2.1) (ctx.hRef.exprFns_eq ▸ hEvDims)
    rw [hEvAlloc, Except.ok.injEq] at hEvAlloc'; subst eAllocBox'
    obtain ⟨_, hAllocLen, hInv1, hAgR⟩ :=
      hInv.afterAlloc hnMem hInt hStEq (hNone n List.mem_cons_self) hAllD hEvAlloc (by omega) hContIff
    dsimp only [Heap.alloc] at hAllocLen hInv1 hAgR
    set id : AllocId := ⟨st.heap.allocs.length⟩
    set buf : BufferVal :=
      { backing := .alloc id, elemSize := elemSize, dims := rawDims,
        coordMap := CoordMap.identity rawDims.length }
    set hAlloc : Heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩
    set env1 : Env := match n.uncroppedSym with
      | some u => (env.set n.sym (.buf buf)).set u (.buf buf)
      | none => env.set n.sym (.buf buf)
    set info : LiveBufInfo :=
      { allocId := id, allocDims := rawDims, elemSize := elemSize,
        storage := n.expr.storage, fullBuf := buf, curBuf := buf }
    set live1 : LiveMap := fun v => if v == n.sym then some info else live v
    set done1 : DonePred := fun v c => if v = n.sym then False else done v c
    have hPre1 : ScopePreDone ctx r env1 done1 [] := by
      have hRst := hPre.reset_owned_nil hInv.hr hInt (hbSym ▸ hStEq)
      rw [hbSym] at hRst
      exact hRst.env_congr hInv.hr hAgR
    have hNone1 : ∀ m ∈ rest, live1 m.sym = none := by
      intro m hm
      have hne : m.sym ≠ n.sym := fun heq => hnNotInR (List.mem_map.mpr ⟨m, hm, heq⟩)
      simp only [live1, beq_false_of_ne hne, Bool.false_eq_true, ↓reduceIte]
      exact hNone m (List.mem_cons_of_mem _ hm)
    obtain ⟨st_out, hEvRest⟩ :=
      scopeOwnedNodes_complete cctx rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) hNdR hNone1 hInv1 hPre1
        (fun env_f live_f done_in st_in hInvF hPreF hAgF hLvOut hLvIn hDoneIn hLenIn =>
          hBody env_f live_f done_in st_in hInvF hPreF
            (fun v hvOk => (hAgF v hvOk).trans (hAgR v hvOk))
            (fun v hvNot => by
              simp only [List.map_cons, List.mem_cons, not_or] at hvNot
              rw [hLvOut v hvNot.2]
              simp only [live1, beq_false_of_ne hvNot.1, Bool.false_eq_true, ↓reduceIte])
            (fun m hm => by
              rcases List.mem_cons.mp hm with hmEq | hmR
              · rw [hmEq, hLvOut n.sym hnNotInR]; simp [live1]
              · exact hLvIn m hmR)
            (fun v c hvNot => by
              simp only [List.map_cons, List.mem_cons, not_or] at hvNot
              exact (hDoneIn v c hvNot.2).trans (by simp [done1, hvNot.1]))
            (by dsimp only [hAlloc] at hLenIn; simp only [List.length_append, List.length_singleton] at hLenIn; omega))
    have hWithClone : EvalStmt ctx.rtEnv (env.set n.sym (.buf buf)) { st with heap := hAlloc }
        (match n.uncroppedSym with | some u => .cloneBuffer u n.sym (rest.foldr emitBufferDecl body) | none => rest.foldr emitBufferDecl body)
        (.ok st_out) := by
      cases hu : n.uncroppedSym with
      | none => simpa [env1, hu] using hEvRest
      | some u =>
        exact EvalStmt.cloneBuffer (srcBuf := buf)
          (by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?])
          (by simpa [env1, hu, BufferVal.clone_eq] using hEvRest)
    exact ⟨{ st_out with heap := st_out.heap.freeIfAlive id },
      EvalStmt.allocate_ok hEvEl hEvDims hElNonneg (hDrop.symm ▸ hExtNonneg) (by rw [hDrop]; rfl) hWithClone⟩

/-! #### Section 5c: Loop Entry (`loopCrops` + `emitLoopCrops`) & `makeLoop` Soundness/Completeness -/

/-- Helper: in `CompleteCtx`, evaluate `scopeBoundsAt r b.sym` cleanly under any `env` agreeing
    with `sanEnv` on scope 0 and binding all ancestor loop vars of `r`. -/
theorem CompleteCtx.evalScopeBounds_ok_env {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env}
    (hr : r < ctx.spec.loops.size)
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    (hAncLV : ∀ a, 1 ≤ a → ctx.spec.loops.Ancestor a r → ∃ v : Int, env (ctx.ap.resolved.loopVar a) = some (.int v))
    {b : BufferExpr} (hb : b ∈ ctx.spec.buffers) (hnc : b.constant.isNone = true)
    {box : BoxExpr} (hbox : ctx.ap.scopeBoundsAt r b.sym = some box) :
    ∃ eBox, evalPureBox ctx.opEnv.exprFns env box = .ok eBox := by
  have hv := ctx.ha.resolved_valid
  have hExtOutBufs : ∀ v ∈ ctx.spec.outputs, ∃ ob, ctx.rootEnv.lookupBuf v = some ob := by
    intro v hvOut
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
    have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
    exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.hExt.2.2.1 ctx.hRootEnv j v ctx.outBufs[j]
      (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
  have hSteps : ∀ a, 1 ≤ a → a < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? a = some node →
      ∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s := by
    intro a ha1 haLt node hget
    rw [loopNest_get?_eq ha1] at hget
    obtain ⟨⟨s, hs, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hget)
    exact ⟨s, hs⟩
  have hMono := (analyze_mono_reqBox hv cctx.hRun ctx.hSan hExtOutBufs cctx.hReq).2.2.2 hSteps
  have hSub := hMono.1 r hr env hAg0 hAncLV b hb hnc box hbox
  apply evalPureBox_of_getElem?_ok
  intro d iv hd
  obtain ⟨box', hbox', hLenBox, _, _⟩ := ctx.ha.scopeBounds_complete r hr b hb
  rw [hbox, Option.some.injEq] at hbox'; subst box'
  have hdLt : d < (cctx.reqBox b.sym).length := by
    have h1 := (List.getElem?_eq_some_iff.mp hd).1
    have h2 := cctx.hReq.ranks b hb
    omega
  obtain ⟨oi, hEv, _⟩ := hSub.2 d iv (cctx.reqBox b.sym)[d] hd (List.getElem?_eq_getElem hdLt)
  exact ⟨oi, hEv⟩

/-- Helper: in `CompleteCtx`, evaluate `sa.loopBounds` cleanly under `parEnv` at `parentOf r`. -/
theorem CompleteCtx.evalLoopBounds_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {parEnv : Env} {parLive : LiveMap} {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa)
    (hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st) :
    ∃ lo hi, evalPureInterval ctx.opEnv.exprFns parEnv sa.loopBounds = .ok (some lo, some hi) := by
  have hv := ctx.ha.resolved_valid
  have hExtOutBufs : ∀ v ∈ ctx.spec.outputs, ∃ ob, ctx.rootEnv.lookupBuf v = some ob := by
    intro v hvOut
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
    have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
    exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.hExt.2.2.1 ctx.hRootEnv j v ctx.outBufs[j]
      (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
  have hSteps : ∀ a, 1 ≤ a → a < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? a = some node →
      ∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s := by
    intro a ha1 haLt node hget
    rw [loopNest_get?_eq ha1] at hget
    obtain ⟨⟨s, hs, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hget)
    exact ⟨s, hs⟩
  have hMono := (analyze_mono_reqBox hv cctx.hRun ctx.hSan hExtOutBufs cctx.hReq).2.2.2 hSteps
  exact hMono.2 r hr1 hrLt sa hFind parEnv hInvPar.hAg0 (fun a ha1 haAnc => (hInvPar.hAncLV a ha1 haAnc).1)

/-- Helper: evaluate the loop tile interval `[loopVar, loopVar + step - 1]` cleanly. -/
theorem evalTileInterval_ok {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st : RuntimeState} {lv : Var} {stepE : Expr} {i step : Int}
    (hpStep : isPureExpr stepE = true)
    (hLV : env lv = some (.int i))
    (hStep : evalPureInt fnEnv env stepE = .ok step) :
    let tile : IntervalExpr := ⟨some (.var lv), some (.sub (.add (.var lv) stepE) (.const 1))⟩
    (∀ defIv, evalIntervalExprWithDefault fnEnv td env st tile defIv = .ok (⟨i, i + step - 1⟩, st)) ∧
    evalPureInterval fnEnv env tile = .ok (some i, some (i + step - 1)) := by
  have hEvLvP : evalPureInt fnEnv env (.var lv) = .ok i := by
    simp [evalPureInt, evalPureExpr, evalExpr, hLV, Except.map, bind, Except.bind]
  have hEvAddP : evalPureInt fnEnv env (.add (.var lv) stepE) = .ok (i + step) := by
    simpa [Expr.add, evalIntBinOp] using evalPureInt_binOp (op := .add) (fnEnv := fnEnv) (ρ := env) hpStep hEvLvP hStep
  have hEvSubP : evalPureInt fnEnv env (.sub (.add (.var lv) stepE) (.const 1)) = .ok (i + step - 1) := by
    have hC1 : evalPureInt fnEnv env (.const 1) = .ok 1 := by
      simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
    simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) (fnEnv := fnEnv) (ρ := env) rfl hEvAddP hC1
  have hPureHi : isPureExpr (.sub (.add (.var lv) stepE) (.const 1)) = true := by
    simp [Expr.sub, Expr.add, isPureExpr, hpStep]
  have hEvLo : evalIntExpr fnEnv td env st (.var lv) = .ok (i, st) :=
    (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st) rfl).mpr ⟨hEvLvP, rfl⟩
  have hEvHi : evalIntExpr fnEnv td env st (.sub (.add (.var lv) stepE) (.const 1)) = .ok (i + step - 1, st) :=
    (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st) hPureHi).mpr ⟨hEvSubP, rfl⟩
  refine ⟨fun defIv => ?_, ?_⟩
  · simp [evalIntervalExprWithDefault, evalOptIntExpr, hEvLo, hEvHi, bind, Except.bind]
  · simp [evalPureInterval, hEvLvP, hEvSubP, bind, Except.bind, Except.map]

/-- Helper: `evalPureBox` on `parBox.set dim (IntervalExpr.intersect piv tile)` and its coordinate characterization. -/
theorem evalPureBox_set_intersect {fnEnv : PureExprEnv} {env : Env}
    {parBox : BoxExpr} {eParBox : List (Option Int × Option Int)}
    {dim : Nat} {piv tile : IntervalExpr} {pLo pHi lo hi : Int}
    (hEvPar : evalPureBox fnEnv env parBox = .ok eParBox)
    (hPiv : parBox[dim]? = some piv)
    (hEvPiv : eParBox[dim]? = some (some pLo, some pHi))
    (hTileSafe : IntervalSafe (fun _ => True) tile)
    (hEvTile : evalPureInterval fnEnv env tile = .ok (some lo, some hi)) :
    let eCurBox := eParBox.set dim (some (max pLo lo), some (min pHi hi))
    evalPureBox fnEnv env (parBox.set dim (IntervalExpr.intersect piv tile)) = .ok eCurBox ∧
    ∀ c : Coord, MathBuf.CoordInOptBox eCurBox c ↔
      MathBuf.CoordInOptBox eParBox c ∧ lo ≤ c.getD dim 0 ∧ c.getD dim 0 ≤ hi := by
  obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvPar
  have hdimLtP : dim < parBox.length := (List.getElem?_eq_some_iff.mp hPiv).1
  have hdimLtE : dim < eParBox.length := by omega
  obtain ⟨oiP, hGetP, hEvPiv'⟩ := hMapE dim piv hPiv
  rw [hEvPiv, Option.some.injEq] at hGetP; subst oiP
  have hEvInt : evalPureInterval fnEnv env (IntervalExpr.intersect piv tile) =
      .ok (some (max pLo lo), some (min pHi hi)) := by
    simpa [optIntervalIntersect] using evalPureInterval_intersect hTileSafe hEvPiv' hEvTile
  have hEvSet : evalPureBox fnEnv env (parBox.set dim (IntervalExpr.intersect piv tile)) =
      .ok (eParBox.set dim (some (max pLo lo), some (min pHi hi))) := by
    -- Build via `evalPureBox_of_getElem?_ok` + elementwise equality!
    obtain ⟨eNew, hEvNew⟩ : ∃ eNew, evalPureBox fnEnv env (parBox.set dim (IntervalExpr.intersect piv tile)) = .ok eNew := by
      apply evalPureBox_of_getElem?_ok
      intro d iv hd
      by_cases hdd : d = dim
      · subst d
        rw [List.getElem?_set_self hdimLtP, Option.some.injEq] at hd; subst iv
        exact ⟨_, hEvInt⟩
      · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd
        obtain ⟨oi, _, hEvD⟩ := hMapE d iv hd
        exact ⟨oi, hEvD⟩
    obtain ⟨hLenN, hMapN⟩ := evalPureBox_getElem?_ok hEvNew
    have hEq : eNew = eParBox.set dim (some (max pLo lo), some (min pHi hi)) := by
      apply List.ext_getElem (by simp [hLenN, hLenE])
      intro d hd1 hd2
      have hdP : d < parBox.length := by simp at hd2; omega
      by_cases hdd : d = dim
      · subst d
        obtain ⟨oi, hoi, hEvD⟩ := hMapN dim (IntervalExpr.intersect piv tile) (List.getElem?_set_self hdimLtP)
        rw [hEvInt, Except.ok.injEq] at hEvD; subst oi
        rw [List.getElem_set_self]
        exact Option.some.inj (by rw [← List.getElem?_eq_getElem hd1, hoi])
      · obtain ⟨oi1, hoi1, hEv1⟩ := hMapN d parBox[d] (by rw [List.getElem?_set_ne (Ne.symm hdd), List.getElem?_eq_getElem hdP])
        obtain ⟨oi2, hoi2, hEv2⟩ := hMapE d parBox[d] (List.getElem?_eq_getElem hdP)
        rw [hEv1, Except.ok.injEq] at hEv2; subst oi2
        rw [List.getElem_set_ne (Ne.symm hdd)]
        have h1 : eNew[d] = oi1 := Option.some.inj (by rw [← List.getElem?_eq_getElem hd1, hoi1])
        have h2 : eParBox[d]'(by omega) = oi1 := Option.some.inj (by rw [← List.getElem?_eq_getElem (by omega), hoi2])
        rw [h1, h2]
    rw [hEq] at hEvNew; exact hEvNew
  refine ⟨hEvSet, fun c => ?_⟩
  constructor
  · intro hc
    have hAtDim := hc dim (some (max pLo lo)) (some (min pHi hi)) (List.getElem?_set_self hdimLtE)
    have hGe := hAtDim.1 (max pLo lo) rfl
    have hLe := hAtDim.2 (min pHi hi) rfl
    refine ⟨fun d lo? hi? hd => ?_, by omega, by omega⟩
    by_cases hdd : d = dim
    · subst d
      rw [hEvPiv, Option.some.injEq, Prod.mk.injEq] at hd
      rcases hd with ⟨rfl, rfl⟩
      exact ⟨fun _ h => by simp at h; subst h; omega, fun _ h => by simp at h; subst h; omega⟩
    · exact hc d lo? hi? (by rw [List.getElem?_set_ne (Ne.symm hdd)]; exact hd)
  · rintro ⟨hc, hLo, hHi⟩ d lo? hi? hd
    by_cases hdd : d = dim
    · subst d
      rw [List.getElem?_set_self hdimLtE, Option.some.injEq, Prod.mk.injEq] at hd
      rcases hd with ⟨rfl, rfl⟩
      have hOld := hc dim (some pLo) (some pHi) hEvPiv
      have hp1 := hOld.1 pLo rfl; have hp2 := hOld.2 pHi rfl
      exact ⟨fun _ h => by simp at h; subst h; omega, fun _ h => by simp at h; subst h; omega⟩
    · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd
      exact hc d lo? hi? hd

/-- Intermediate simulation invariant during entry into loop `r ≥ 1` (`par := parentOf r`),
    after binding `sa.loopVar ↦ iterVal` (with step `stepVal`) and cropping the subset `cropped` of buffers. -/
structure EnterLoopInv (ctx : SimCtx) (r : LoopRef) (iterVal stepVal : Int) (parEnv env : Env)
    (parLive live : LiveMap) (done : DonePred) (st : RuntimeState) (cropped : List Var) : Prop where
  hr1 : 1 ≤ r
  hrLt : r < ctx.spec.loops.size
  hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st
  hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) parLive
  hAgR : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer r v →
    v ≠ ctx.ap.resolved.loopVar r → env v = parEnv v
  hLV : env (ctx.ap.resolved.loopVar r) = some (.int iterVal)
  hStep : ∀ sa, ctx.ap.findScope? r = some sa → evalPureInt ctx.opEnv.exprFns env sa.step = .ok stepVal
  hHoist : ∀ p ∈ ctx.ap.hoistedScalars,
    ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ env p.1 = some (.int val)
  hExtIn : ∀ (i : Nat) (v : Var) (ib : BufferVal),
    ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib → env.lookupBuf v = some ib
  hConst : ∀ b ∈ ctx.spec.buffers, ∀ cb, b.constant = some cb →
    env.lookupBuf b.sym = some (BufferVal.ofConst cb)
  hLiveDom : ∀ v, (live v).isSome = (parLive v).isSome
  hLiveSameBase : ∀ v info0 info1, parLive v = some info0 → live v = some info1 →
    info1.allocId = info0.allocId ∧ info1.allocDims = info0.allocDims ∧
    info1.elemSize = info0.elemSize ∧ info1.storage = info0.storage ∧
    info1.fullBuf = info0.fullBuf
  hExtOut : ∀ (j : Nat) (v : Var) (ob0 : BufferVal),
    ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 →
    ∃ curOb : BufferVal,
      env.lookupBuf v = some curOb ∧
      curOb.rank = ob0.rank ∧
      (curOb.backing = ob0.backing ∨ curOb.backing = .none) ∧
      (∀ c : Coord, curOb.ContainsCoord c →
        curOb.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ curOb.toAllocCoord c = ob0.toAllocCoord c) ∧
      NonBroadcast curOb ∧ NonSelfAliased curOb ∧ CoordMapInRange curOb ∧
      (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage curOb a.dims) ∧
      ((∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
        ∃ box eBox, ctx.ap.scopeBoundsAt (if v ∈ cropped then r else ctx.spec.loops.parentOf r) v = some box ∧
          evalPureBox ctx.opEnv.exprFns env box = .ok eBox ∧
          ∀ c : Coord, curOb.ContainsCoord c ↔ MathBuf.CoordInOptBox eBox c)
  hLiveProps : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info →
    env.lookupBuf b.sym = some info.curBuf ∧
    env.lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf ∧
    (∀ n u, ctx.ap.findNode? b.sym = some n → n.uncroppedSym = some u → env.lookupBuf u = some info.fullBuf) ∧
    info.curBuf.rank = b.dims.length ∧
    (info.curBuf.backing = .alloc info.allocId ∨ info.curBuf.backing = .none) ∧
    (∀ c : Coord, info.curBuf.ContainsCoord c →
      info.curBuf.backing = .alloc info.allocId ∧
      info.fullBuf.ContainsCoord c ∧
      info.curBuf.toAllocCoord c = info.fullBuf.toAllocCoord c) ∧
    NonBroadcast info.curBuf ∧ NonSelfAliased info.curBuf ∧ CoordMapInRange info.curBuf ∧
    InjectiveStorage info.curBuf info.allocDims ∧
    ((∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      ∃ box eBox, ctx.ap.scopeBoundsAt (if b.sym ∈ cropped then r else ctx.spec.loops.parentOf r) b.sym = some box ∧
        evalPureBox ctx.opEnv.exprFns env box = .ok eBox ∧
        ∀ c : Coord, info.curBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eBox c)

theorem EnterLoopInv.hAgPar {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer (ctx.spec.loops.parentOf r) v →
      env v = parEnv v := by
  have hv := ctx.ha.resolved_valid
  intro v hvPar
  have hNeLV : v ≠ ctx.ap.resolved.loopVar r := by
    intro hEq; subst v
    have hFr := resolved_loopVars_fresh hv h.hr1 h.hrLt
    rcases hvPar.2.2 with hLow | ⟨anc, ha1, haLt, haAnc, hEqA⟩ | hHigh
    · omega
    · have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt
      have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt h.hrLt) haAnc
      have hIdR := congrArg Var.id (hv.loopVar_eq r h.hrLt)
      have hIdA := congrArg Var.id (hv.loopVar_eq anc haLt)
      have hIdEq := congrArg Var.id hEqA
      dsimp only at hIdR hIdA
      have hLtR : anc < r := Nat.lt_of_le_of_lt hLe hParLt
      omega
    · omega
  have hParAncR : ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf r) r :=
    LoopNest.Ancestor.step (Nat.ne_of_gt h.hr1) (LoopNest.Ancestor.refl _)
  exact h.hAgR v (okVarAtScope_mono hParAncR hvPar) hNeLV

theorem EnterLoopInv.hAg0 {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v := by
  have hv := ctx.ha.resolved_valid
  have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
  intro v hv0
  exact (h.hAgPar v (okVarAtScope_mono (LoopNest.Ancestor_zero_of_lt hv.tree_wf hParLt) hv0)).trans (h.hInvPar.hAg0 v hv0)

theorem EnterLoopInv.hAncLV {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    ∀ a, 1 ≤ a → ctx.spec.loops.Ancestor a r →
      (∃ v : Int, env (ctx.ap.resolved.loopVar a) = some (.int v)) ∧
      ∀ sa, ctx.ap.findScope? a = some sa → ∃ stp : Int, evalPureInt ctx.opEnv.exprFns env sa.step = .ok stp := by
  have hv := ctx.ha.resolved_valid
  intro a ha1 haAnc
  by_cases haR : a = r
  · subst a; exact ⟨⟨iterVal, h.hLV⟩, fun sa hF => ⟨stepVal, h.hStep sa hF⟩⟩
  · have haAncPar := (LoopNest.Ancestor_parentOf_of_ne haR haAnc).2
    have haLt := LoopNest.Ancestor_lt_size hv.tree_wf h.hrLt haAnc
    obtain ⟨⟨v, hvE⟩, hStp⟩ := h.hInvPar.hAncLV a ha1 haAncPar
    have hOkA : OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer (ctx.spec.loops.parentOf r) (ctx.ap.resolved.loopVar a) :=
      okVarAtScope_mono haAncPar (okVarAtScope_loopVar hv ctx.ha.san_wf ctx.ha.san_init ha1 haLt)
    refine ⟨⟨v, (h.hAgPar _ hOkA).trans hvE⟩, fun sa hFind => ?_⟩
    obtain ⟨sa', _, hFind', _, _, _, hStSafe, _⟩ := ctx.ha.scopes_complete a ha1 haLt
    rw [hFind, Option.some.injEq] at hFind'; subst sa'
    obtain ⟨stp, hEvStp⟩ := hStp sa hFind
    have hAg0Par : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → env w = parEnv w :=
      fun w hw0 => (h.hAg0 w hw0).trans (h.hInvPar.hAg0 w hw0).symm
    exact ⟨stp, (evalPureInt_agreeOn_scope hStSafe hAg0Par).trans hEvStp⟩

/-- Initialize `EnterLoopInv` on entering loop `r ≥ 1` with iteration value `i` and step `step`. -/
theorem EnterLoopInv.init {ctx : SimCtx} {r : LoopRef} {parEnv : Env} {parLive : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa)
    (hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st)
    (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) parLive)
    (i : Int) {step : Int} (hStepPar : evalPureInt ctx.opEnv.exprFns parEnv sa.step = .ok step) :
    EnterLoopInv ctx r i step parEnv (parEnv.set sa.loopVar (.int i)) parLive parLive done st [] := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨sa', _, hFind', _, _, hLvEq, hStSafe, _⟩ := ctx.ha.scopes_complete r hr1 hrLt
  rw [hFind, Option.some.injEq] at hFind'; subst sa'
  have hFr := resolved_loopVars_fresh hv hr1 hrLt
  have hSanInit := ctx.ha.san_init
  have hSanLe := ctx.ha.san_wf.init_le
  have hNotBuf : ∀ b ∈ ctx.spec.buffers, b.sym ≠ sa.loopVar := fun b hb hEq => by
    have hLt := (mem_buffers_sym_lt_nextVarId hv hb).1
    rw [hEq, hLvEq] at hLt; omega
  have hNotHoist : ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ sa.loopVar := fun p hp hEq => by
    have hGe := (ctx.ha.hoisted_ids_range p hp).1
    rw [hEq, hLvEq] at hGe; omega
  have hNotUnc : ∀ n ∈ ctx.ap.nodes, ∀ u, n.uncroppedSym = some u → u ≠ sa.loopVar := fun n hn u hu hEq => by
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1
    rw [hEq, hLvEq] at hGe; omega
  have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hAgPar : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer (ctx.spec.loops.parentOf r) v →
      (parEnv.set sa.loopVar (.int i)) v = parEnv v := by
    intro v hvPar
    have hNe : v ≠ sa.loopVar := by
      intro hEq; subst v; rw [hLvEq] at hvPar
      rcases hvPar.2.2 with h1 | ⟨anc, ha1, haLt, haAnc, hEqA⟩ | h3
      · omega
      · have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
        have hLe := LoopNest.Ancestor_le hv.tree_wf hParLt haAnc
        have hIdR := congrArg Var.id (hv.loopVar_eq r hrLt)
        have hIdA := congrArg Var.id (hv.loopVar_eq anc haLt)
        have hIdEq := congrArg Var.id hEqA
        dsimp only at hIdR hIdA
        have hLtR : anc < r := Nat.lt_of_le_of_lt hLe hParLtR
        omega
      · omega
    exact Env.set_ne parEnv _ hNe
  have hAg0Eq : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v →
      (parEnv.set sa.loopVar (.int i)) v = parEnv v :=
    fun v hv0 => hAgPar v (okVarAtScope_mono (LoopNest.Ancestor_zero_of_lt hv.tree_wf hParLt) hv0)
  refine
    { hr1 := hr1
      hrLt := hrLt
      hInvPar := hInvPar
      hLCPar := hLCPar
      hAgR := fun v _ hne => Env.set_ne parEnv _ (hLvEq.symm ▸ hne)
      hLV := by rw [← hLvEq]; simp [Env.set]
      hStep := fun sa'' hF'' => by
        rw [hFind, Option.some.injEq] at hF''; subst sa''
        exact (evalPureInt_agreeOn_scope hStSafe hAg0Eq).trans hStepPar
      hHoist := fun p hp => by
        obtain ⟨val, hEv, hP⟩ := hInvPar.hHoist p hp
        exact ⟨val, hEv, (Env.set_ne parEnv _ (hNotHoist p hp)).trans hP⟩
      hExtIn := fun k v ib hvk hib => by
        obtain ⟨bi, hfbi, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvk)
        have hbiM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbi
        simpa [Env.lookupBuf, Env.set_ne parEnv _ (hbiM.2 ▸ hNotBuf bi hbiM.1)] using hInvPar.hExtIn k v ib hvk hib
      hConst := fun b hb cb hcb => by
        simpa [Env.lookupBuf, Env.set_ne parEnv _ (hNotBuf b hb)] using hInvPar.hConst b hb cb hcb
      hLiveDom := fun _ => rfl
      hLiveSameBase := fun _ _ _ h1 h2 => by rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
      hExtOut := ?_
      hLiveProps := ?_ }
  · intro j v ob0 hj hob0
    obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj)
    have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, _⟩ := hInvPar.hExtOut j v ob0 hj hob0
    refine ⟨curOb, by simpa [Env.lookupBuf, Env.set_ne parEnv _ (hboM.2 ▸ hNotBuf bo hboM.1)] using hLk,
      hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun ⟨f, hProd, hAncR⟩ => ?_⟩
    have hAncPar : ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf r) (ctx.ap.resolved.computeAt f.id) :=
      LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAncR
    obtain ⟨parBox, eParBox, hParB, hEvParB, hIff⟩ := hDom ⟨f, hProd, hAncPar⟩
    obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete (ctx.spec.loops.parentOf r) hParLt bo hboM.1
    rw [hboM.2, hParB, Option.some.injEq] at hbox'; subst box'
    exact ⟨parBox, eParBox, hParB, (evalPureBox_agreeOn_scope hSafe hAgPar).trans hEvParB, hIff⟩
  · intro b info hfb hLv
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hLP := hInvPar.hLiveProps b info hfb hLv
    have hNeB := hNotBuf b hbM.1
    have hLkIn : (parEnv.set sa.loopVar (.int i)).lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf := by
      have hOld := hLP.2.2.2.2.2.2.2.2.2.2.2.1
      unfold inputSymForUse at hOld ⊢
      cases hfnB : ctx.ap.findNode? b.sym with
      | none => simp only [hfnB] at hOld ⊢; simpa [Env.lookupBuf, Env.set_ne parEnv _ hNeB] using hOld
      | some nB =>
        simp only [hfnB] at hOld ⊢
        cases hNeedB : nB.needsUncropped with
        | false => simp only [hNeedB, Bool.false_eq_true, ↓reduceIte] at hOld ⊢; simpa [Env.lookupBuf, Env.set_ne parEnv _ hNeB] using hOld
        | true =>
          simp only [hNeedB, ↓reduceIte] at hOld ⊢
          cases huB : nB.uncroppedSym with
          | none => simpa [huB, Env.lookupBuf, Env.set_ne parEnv _ hNeB] using hOld
          | some uB =>
            have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
            simpa [huB, Env.lookupBuf, Env.set_ne parEnv _ (hNotUnc nB hnBMem uB huB)] using hOld
    refine ⟨by simpa [Env.lookupBuf, Env.set_ne parEnv _ hNeB] using hLP.2.2.2.2.2.2.2.2.2.2.1,
      hLkIn,
      fun nB uB hfnB huB => by
        have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
        simpa [Env.lookupBuf, Env.set_ne parEnv _ (hNotUnc nB hnBMem uB huB)] using
          hLP.2.2.2.2.2.2.2.2.2.2.2.2.1 nB uB hfnB huB,
      hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, fun ⟨f, hProd, hAncR⟩ => ?_⟩
    have hAncPar : ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf r) (ctx.ap.resolved.computeAt f.id) :=
      LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAncR
    obtain ⟨parBox, eParBox, hParB, hEvParB, hIff⟩ :=
      hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 ⟨f, hProd, hAncPar⟩
    obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete (ctx.spec.loops.parentOf r) hParLt b hbM.1
    rw [hParB, Option.some.injEq] at hbox'; subst box'
    exact ⟨parBox, eParBox, hParB, (evalPureBox_agreeOn_scope hSafe hAgPar).trans hEvParB, hIff⟩

/-- Helper: for any internal buffer `b` stored at an ancestor of `parentOf r` (`r ≥ 1`) and
    produced at/inside `r`, `inputSymForUse ctx.ap b.sym ≠ b.sym`. -/
theorem inputSymForUse_ne_self_of_loopCrop {ctx : SimCtx} {r : LoopRef}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    {b : BufferExpr} (hInt : IsInternalBuf ctx.spec b)
    {f : Func} (hProd : ctx.spec.findProducer? b.sym = some f)
    (hAncR : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id))
    (hStPar : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) (ctx.spec.loops.parentOf r)) :
    inputSymForUse ctx.ap b.sym ≠ b.sym := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨n, hfn, _, _, _, _, _, hStN, _, _, _, hNeedIff, hUncIs⟩ := ctx.ha.nodes_complete b hInt.1
  have hnMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1
  have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
  have hCompLt := (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
  have hStLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLtR hrLt) hStPar
  have hRLe := LoopNest.Ancestor_le hv.tree_wf hCompLt hAncR
  have hCompNeSt : ctx.ap.resolved.computeAt f.id ≠ n.storeAt := by
    rw [hStN]; exact Nat.ne_of_gt (Nat.lt_of_le_of_lt hStLe (Nat.lt_of_lt_of_le hParLtR hRLe))
  have hNeed : n.needsUncropped = true := hNeedIff.mpr ⟨hInt.2.1, hInt.2.2.1, hInt.2.2.2.1, f, hProd, hCompNeSt⟩
  rw [hNeed] at hUncIs
  cases hu : n.uncroppedSym with
  | none => simp [hu] at hUncIs
  | some u =>
    have hEqIn : inputSymForUse ctx.ap b.sym = u := by simp [inputSymForUse, hfn, hNeed, hu]
    rw [hEqIn]
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hnMem u hu).1
    have hLt := (mem_buffers_sym_lt_nextVarId hv hInt.1).2
    have hSanInit := ctx.ha.san_init
    have hSanLe := ctx.ha.san_wf.init_le
    intro hEq; rw [hEq] at hGe; omega

/-- Helper: advance `EnterLoopInv` across one `.cropDim buf buf dim tile` step for `(buf, dim) ∈ loopCrops r`. -/
theorem EnterLoopInv.cropDimStep {ctx : SimCtx} {r : LoopRef} {i step : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa)
    {buf : Var} {dim : Nat} (hCropMem : (buf, dim) ∈ ctx.ap.resolved.loopCrops r)
    (hNotCropped : buf ∉ cropped) :
    ∃ (srcBuf : BufferVal) (live' : LiveMap),
      env.lookupBuf buf = some srcBuf ∧
      EnterLoopInv ctx r i step parEnv (env.set buf (.buf (srcBuf.cropDim dim i (i + step - 1))))
        parLive live' done st (buf :: cropped) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨f, b, hProd, hfb, hDimLt, hAncR, hStPar, _⟩ :=
    (hv.loopCrops_valid r h.hr1 h.hrLt).2.2 buf dim hCropMem
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
  obtain ⟨sa', _, hFind', _, _, hLvEq, hStSafe, _⟩ := ctx.ha.scopes_complete r h.hr1 h.hrLt
  rw [hFind, Option.some.injEq] at hFind'; subst sa'
  have hLV : env sa.loopVar = some (.int i) := hLvEq.symm ▸ h.hLV
  have hStep : evalPureInt ctx.opEnv.exprFns env sa.step = .ok step := h.hStep sa hFind
  have hNotOk : ∀ a, ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → v ≠ buf := by
    intro a v hvOk hEq; subst v
    exact hvOk.2.1 (List.mem_map.mpr ⟨b, hbM.1, hbM.2⟩)
  have hNotLV : ctx.ap.resolved.loopVar r ≠ buf := fun hEq => by
    have hFr := resolved_loopVars_fresh hv h.hr1 h.hrLt
    have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).1
    rw [hbM.2, ← hEq] at hLt; omega
  have hNotHoist : ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ buf := fun p hp hEq => by
    have hGe := (ctx.ha.hoisted_ids_range p hp).1
    have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
    have hSanInit := ctx.ha.san_init; have hSanLe := ctx.ha.san_wf.init_le
    rw [hbM.2, ← hEq] at hLt; omega
  have hNotUnc : ∀ n ∈ ctx.ap.nodes, ∀ u, n.uncroppedSym = some u → u ≠ buf := fun n hn u hu hEq => by
    have hGe := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).1
    have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
    have hSanInit := ctx.ha.san_init; have hSanLe := ctx.ha.san_wf.init_le
    rw [hbM.2, ← hEq] at hLt; omega
  have hNotIn : buf ∉ ctx.spec.inputs := fun hin => by
    obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid buf hin
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    exact hNoP f hfM o ho hoEq
  have hNotConst : b.constant.isNone = true := by
    cases hcb : b.constant with | none => rfl | some _ =>
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hcb]) f hfM o ho)
  -- Helper: evaluate `curBox` at `r` from `parBox` at `par` for `buf`.
  have hCurBoxProps : ∀ parBox eParBox,
      ctx.ap.scopeBoundsAt (ctx.spec.loops.parentOf r) buf = some parBox →
      evalPureBox ctx.opEnv.exprFns env parBox = .ok eParBox →
      ∃ curBox eCurBox, ctx.ap.scopeBoundsAt r buf = some curBox ∧
        evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox ∧
        ∀ c : Coord, MathBuf.CoordInOptBox eCurBox c ↔
          MathBuf.CoordInOptBox eParBox c ∧ i ≤ c.getD dim 0 ∧ c.getD dim 0 ≤ i + step - 1 := by
    intro parBox eParBox hParB hEvParB
    obtain ⟨curBox, hCurB, _, _, _⟩ := ctx.ha.scopeBounds_complete r h.hrLt b hbM.1
    obtain ⟨parBox', hParB', _, _, hParBnd⟩ := ctx.ha.scopeBounds_complete (ctx.spec.loops.parentOf r) hParLt b hbM.1
    rw [hbM.2, hParB, Option.some.injEq] at hParB'; subst parBox'
    obtain ⟨_, hTiled, _, _, _⟩ :=
      ctx.ha.scopeBounds_rel_parent r h.hr1 h.hrLt sa hFind b hbM.1 parBox curBox (hbM.2.symm ▸ hParB) hCurB
    obtain ⟨piv, hpiv, hCurEq⟩ := hTiled dim (hbM.2.symm ▸ hCropMem)
    obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvParB
    obtain ⟨oiP, hGetE, hEvPiv⟩ := hMapE dim piv hpiv
    have hPivBnd := List.all_eq_true.mp (hParBnd (hbM.2.symm ▸ hNotIn)) piv (List.mem_of_getElem? hpiv)
    simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hPivBnd
    obtain ⟨⟨eL, hL⟩, ⟨eH, hH⟩⟩ := hPivBnd
    have ⟨pLo, pHi, hOiEq⟩ : ∃ pLo pHi, oiP = (some pLo, some pHi) := by
      unfold evalPureInterval at hEvPiv; rw [hL, hH] at hEvPiv
      cases h1 : evalPureInt ctx.opEnv.exprFns env eL with | error _ => simp [h1, Except.map, bind, Except.bind] at hEvPiv | ok lo =>
      cases h2 : evalPureInt ctx.opEnv.exprFns env eH with | error _ => simp [h1, h2, Except.map, bind, Except.bind] at hEvPiv | ok hi =>
      simp only [h1, h2, Except.map, bind, Except.bind, Except.ok.injEq] at hEvPiv
      exact ⟨lo, hi, hEvPiv.symm⟩
    subst oiP
    let tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
    have hTileSafe : IntervalSafe (fun _ => True) tile := by
      have hStP := exprSafe_mono (fun _ _ => trivial) hStSafe
      exact ⟨fun e he => by simp [tile] at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
             fun e he => by simp [tile] at he; subst he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStP.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hStP.2.1], fun _ _ => trivial⟩⟩
    have hEvTile := (evalTileInterval_ok (td := fun _ => true) (st := st) hStSafe.1 hLV hStep).2
    obtain ⟨hEvCur, hIffCur⟩ := evalPureBox_set_intersect hEvParB hpiv hGetE hTileSafe hEvTile
    exact ⟨curBox, _, hbM.2 ▸ hCurB, hCurEq.symm ▸ hEvCur, hIffCur⟩
  -- Split on whether `buf` is an external output or an internal buffer!
  by_cases hExtO : buf ∈ ctx.spec.outputs
  · obtain ⟨j0, hj0, hgj0⟩ := List.getElem_of_mem hExtO
    have hj0B : j0 < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
    obtain ⟨curOb0, hLk0, hRk0, hBkC0, hContP0, hNb0, hNsa0, hCM0, hInj0, hDom0⟩ :=
      h.hExtOut j0 buf ctx.outBufs[j0] (by rw [List.getElem?_eq_getElem hj0, hgj0]) (List.getElem?_eq_getElem hj0B)
    have hDimLtOb : dim < curOb0.dims.length := by
      have h1 : curOb0.dims.length = curOb0.rank := rfl
      have h2 := ctx.hOutRank j0 buf b ctx.outBufs[j0] (by rw [List.getElem?_eq_getElem hj0, hgj0]) hfb (List.getElem?_eq_getElem hj0B)
      omega
    have hStr0 : curOb0.dims[dim].stride ≠ 0 := hNb0 _ (List.getElem_mem hDimLtOb)
    set env1 := env.set buf (.buf (curOb0.cropDim dim i (i + step - 1)))
    have hAg1 : ∀ a v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → env1 v = env v :=
      fun a v hvOk => Env.set_ne env _ (hNotOk a v hvOk)
    refine ⟨curOb0, live, hLk0, ?_⟩
    refine
      { hr1 := h.hr1
        hrLt := h.hrLt
        hInvPar := h.hInvPar
        hLCPar := h.hLCPar
        hAgR := fun v hvOk hne => (hAg1 r v hvOk).trans (h.hAgR v hvOk hne)
        hLV := (Env.set_ne env _ hNotLV).trans h.hLV
        hStep := fun sa'' hF'' => by
          rw [hFind, Option.some.injEq] at hF''; subst sa''
          exact (evalPureInt_agreeOn_scope hStSafe (hAg1 0)).trans hStep
        hHoist := fun p hp => by
          obtain ⟨val, hEv, hP⟩ := h.hHoist p hp
          exact ⟨val, hEv, (Env.set_ne env _ (hNotHoist p hp)).trans hP⟩
        hExtIn := fun k v ib hvk hib => by
          have hne : v ≠ buf := fun hEq => hNotIn (hEq ▸ List.mem_of_getElem? hvk)
          simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using h.hExtIn k v ib hvk hib
        hConst := fun b' hb' cb hcb => by
          have hne : b'.sym ≠ buf := fun hEq => by
            have hbEq : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEq⟩).symm.trans hfb)
            rw [← hbEq, hcb] at hNotConst; simp at hNotConst
          simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using h.hConst b' hb' cb hcb
        hLiveDom := h.hLiveDom
        hLiveSameBase := h.hLiveSameBase
        hExtOut := ?_
        hLiveProps := ?_ }
    · intro j v ob0 hj hob0
      by_cases hvB : v = buf
      · subst v
        have hjj : j = j0 := by
          have hNdO : ctx.spec.outputs.Nodup := (List.nodup_append.mp hv.ext_nodup).2.1
          have hjLt : j < ctx.spec.outputs.length := (List.getElem?_eq_some_iff.mp hj).1
          by_contra hne
          have hpair := List.pairwise_iff_getElem.mp hNdO
          have hEqJ : ctx.spec.outputs[j] = buf := Option.some.inj (by rw [← List.getElem?_eq_getElem hjLt, hj])
          rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
          · exact hpair j j0 hjLt hj0 hlt (hEqJ.trans hgj0.symm)
          · exact hpair j0 j hj0 hjLt hgt (hgj0.trans hEqJ.symm)
        subst j
        rw [List.getElem?_eq_getElem hj0B, Option.some.injEq] at hob0; subst ob0
        set croppedOb := curOb0.cropDim dim i (i + step - 1)
        refine ⟨croppedOb, by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?, croppedOb],
          (BufferVal.cropDim_rank ..).trans hRk0, ?_, ?_,
          cropDim_nonBroadcast hNb0 dim i (i + step - 1),
          cropDim_nonSelfAliased hNsa0 dim i (i + step - 1),
          coordMapInRange_cropDim hCM0 dim i (i + step - 1),
          fun id a hbk hg => injectiveStorage_cropDim (hInj0 id a hbk hg) hNb0 dim i (i + step - 1),
          fun hEx => ?_⟩
        · rcases cropDim_backing_cases curOb0 dim i (i + step - 1) with h1 | h2
          · rw [h1]; exact hBkC0
          · exact Or.inr h2
        · intro c hc
          have hOrig := ((cropDim_containsCoord_iff hDimLtOb hStr0 i (i + step - 1) c).mp hc).1
          obtain ⟨hBkE, hc0, hMapE⟩ := hContP0 c hOrig
          have hBkC := cropDim_backing_eq_of_contains hDimLtOb hStr0 i (i + step - 1) hc
          exact ⟨hBkC.trans hBkE, hc0, by unfold BufferVal.toAllocCoord; rw [BufferVal.cropDim_coordMap]; exact hMapE⟩
        · have hDom0' := hDom0 hEx
          simp only [hNotCropped, ↓reduceIte] at hDom0'
          obtain ⟨parBox, eParBox, hParB, hEvParB, hIffPar⟩ := hDom0'
          obtain ⟨curBox, eCurBox, hCurB, hEvCurB, hIffCur⟩ := hCurBoxProps parBox eParBox hParB hEvParB
          obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r h.hrLt b hbM.1
          rw [hbM.2, hCurB, Option.some.injEq] at hbox'; subst box'
          refine ⟨curBox, eCurBox, by simp [hCurB], (evalPureBox_agreeOn_scope hSafe (hAg1 r)).trans hEvCurB, fun c => ?_⟩
          rw [cropDim_containsCoord_iff hDimLtOb hStr0 i (i + step - 1) c, hIffPar c, hIffCur c]
      · obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom⟩ := h.hExtOut j v ob0 hj hob0
        obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj)
        have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
        refine ⟨curOb, by simpa [env1, Env.lookupBuf, Env.set_ne env _ hvB] using hLk,
          hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun hEx => ?_⟩
        obtain ⟨box, eBox, hBox, hEvBox, hIff⟩ := hDom hEx
        have hMemIff : (v ∈ buf :: cropped) ↔ (v ∈ cropped) := by simp [hvB]
        have hScopeLt : (if v ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := by
          split <;> [exact h.hrLt; exact hParLt]
        obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete _ hScopeLt bo hboM.1
        rw [hboM.2, hBox, Option.some.injEq] at hbox'; subst box'
        refine ⟨box, eBox, by simpa [hMemIff] using hBox,
          (evalPureBox_agreeOn_scope hSafe (hAg1 _)).trans hEvBox, hIff⟩
    · intro b' info hfb' hLv
      have hb'M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
      have hne : b'.sym ≠ buf := by
        intro hEq
        have hParSome : (parLive b'.sym).isSome = true := by rw [← h.hLiveDom, hLv]; rfl
        cases hPL : parLive b'.sym with
        | none => simp [hPL] at hParSome
        | some info0 =>
          obtain ⟨b0, hfb0, hInt0, _⟩ := h.hInvPar.hLiveSound b'.sym info0 hPL
          have hb0M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb0
          exact hInt0.2.2.1 (hb0M.2.symm ▸ hEq.symm ▸ hExtO)
      have hLP := h.hLiveProps b' info hfb' hLv
      have hLkIn1 : env1.lookupBuf (inputSymForUse ctx.ap b'.sym) = some info.fullBuf := by
        have hOld := hLP.2.1
        unfold inputSymForUse at hOld ⊢
        cases hfnB : ctx.ap.findNode? b'.sym with
        | none => simp only [hfnB] at hOld ⊢; simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using hOld
        | some nB =>
          simp only [hfnB] at hOld ⊢
          cases hNeedB : nB.needsUncropped with
          | false => simp only [hNeedB, Bool.false_eq_true, ↓reduceIte] at hOld ⊢; simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using hOld
          | true =>
            simp only [hNeedB, ↓reduceIte] at hOld ⊢
            cases huB : nB.uncroppedSym with
            | none => simpa [huB, env1, Env.lookupBuf, Env.set_ne env _ hne] using hOld
            | some uB =>
              have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
              simpa [huB, env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc nB hnBMem uB huB)] using hOld
      refine ⟨by simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using hLP.1, hLkIn1,
        fun nB uB hfnB huB => by
          have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
          simpa [env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc nB hnBMem uB huB)] using hLP.2.2.1 nB uB hfnB huB,
        hLP.2.2.2.1, hLP.2.2.2.2.1, hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.1,
        hLP.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.1, fun hEx => ?_⟩
      obtain ⟨box, eBox, hBox, hEvBox, hIff⟩ := hLP.2.2.2.2.2.2.2.2.2.2 hEx
      have hMemIff : (b'.sym ∈ buf :: cropped) ↔ (b'.sym ∈ cropped) := by simp [hne]
      have hScopeLt : (if b'.sym ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := by
        split <;> [exact h.hrLt; exact hParLt]
      obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete _ hScopeLt b' hb'M.1
      rw [hBox, Option.some.injEq] at hbox'; subst box'
      exact ⟨box, eBox, by simpa [hMemIff] using hBox, (evalPureBox_agreeOn_scope hSafe (hAg1 _)).trans hEvBox, hIff⟩
  · -- Internal buffer case (`buf ∉ ctx.spec.outputs`).
    have hInt : IsInternalBuf ctx.spec b :=
      ⟨hbM.1, hbM.2.symm ▸ hNotIn, hbM.2.symm ▸ hExtO, hNotConst, by simp [hbM.2, hProd]⟩
    have hParLvSome := h.hLCPar b hInt (hbM.2.symm ▸ hStPar)
    have hCurLvSome : (live b.sym).isSome = true := by rw [h.hLiveDom]; exact hParLvSome
    cases hLv0 : live b.sym with
    | none => simp [hLv0] at hCurLvSome
    | some info0 =>
      have hLP0 := h.hLiveProps b info0 (hbM.2 ▸ hfb) hLv0
      have hInSymNe := inputSymForUse_ne_self_of_loopCrop h.hr1 h.hrLt hInt (hbM.2.symm ▸ hProd) hAncR (hbM.2.symm ▸ hStPar)
      have hDimLtCur : dim < info0.curBuf.dims.length := by
        have h1 : info0.curBuf.dims.length = info0.curBuf.rank := rfl
        have h2 := hLP0.2.2.2.1
        omega
      have hStr0 : info0.curBuf.dims[dim].stride ≠ 0 := hLP0.2.2.2.2.2.2.1 _ (List.getElem_mem hDimLtCur)
      set newCur := info0.curBuf.cropDim dim i (i + step - 1)
      set info1 : LiveBufInfo := { info0 with curBuf := newCur }
      set env1 := env.set buf (.buf newCur)
      set live1 : LiveMap := fun v => if v == buf then some info1 else live v
      have hAg1 : ∀ a v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → env1 v = env v :=
        fun a v hvOk => Env.set_ne env _ (hNotOk a v hvOk)
      refine ⟨info0.curBuf, live1, hbM.2 ▸ hLP0.1, ?_⟩
      refine
        { hr1 := h.hr1
          hrLt := h.hrLt
          hInvPar := h.hInvPar
          hLCPar := h.hLCPar
          hAgR := fun v hvOk hne => (hAg1 r v hvOk).trans (h.hAgR v hvOk hne)
          hLV := (Env.set_ne env _ hNotLV).trans h.hLV
          hStep := fun sa'' hF'' => by
            rw [hFind, Option.some.injEq] at hF''; subst sa''
            exact (evalPureInt_agreeOn_scope hStSafe (hAg1 0)).trans hStep
          hHoist := fun p hp => by
            obtain ⟨val, hEv, hP⟩ := h.hHoist p hp
            exact ⟨val, hEv, (Env.set_ne env _ (hNotHoist p hp)).trans hP⟩
          hExtIn := fun k v ib hvk hib => by
            have hne : v ≠ buf := fun hEq => hNotIn (hEq ▸ List.mem_of_getElem? hvk)
            simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using h.hExtIn k v ib hvk hib
          hConst := fun b' hb' cb hcb => by
            have hne : b'.sym ≠ buf := fun hEq => by
              have hbEq : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEq⟩).symm.trans hfb)
              rw [← hbEq, hcb] at hNotConst; simp at hNotConst
            simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using h.hConst b' hb' cb hcb
          hLiveDom := fun v => by
            dsimp only [live1]
            by_cases hvb : v = buf
            · subst v; rw [beq_self_eq_true]; simp [← hbM.2, hParLvSome]
            · simp [beq_false_of_ne hvb, h.hLiveDom v]
          hLiveSameBase := fun v ia ib' hpa hlb => by
            dsimp only [live1] at hlb
            by_cases hvb : v = buf
            · subst v; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hlb; subst ib'
              exact h.hLiveSameBase buf ia info0 hpa (hbM.2 ▸ hLv0)
            · simp only [beq_false_of_ne hvb, Bool.false_eq_true, ↓reduceIte] at hlb
              exact h.hLiveSameBase v ia ib' hpa hlb
          hExtOut := ?_
          hLiveProps := ?_ }
      · intro j v ob0 hj hob0
        have hvB : v ≠ buf := fun hEq => hExtO (hEq ▸ List.mem_of_getElem? hj)
        obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom⟩ := h.hExtOut j v ob0 hj hob0
        obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj)
        have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
        refine ⟨curOb, by simpa [env1, Env.lookupBuf, Env.set_ne env _ hvB] using hLk,
          hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun hEx => ?_⟩
        obtain ⟨box, eBox, hBox, hEvBox, hIff⟩ := hDom hEx
        have hMemIff : (v ∈ buf :: cropped) ↔ (v ∈ cropped) := by simp [hvB]
        have hScopeLt : (if v ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := by
          split <;> [exact h.hrLt; exact hParLt]
        obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete _ hScopeLt bo hboM.1
        rw [hboM.2, hBox, Option.some.injEq] at hbox'; subst box'
        exact ⟨box, eBox, by simpa [hMemIff] using hBox, (evalPureBox_agreeOn_scope hSafe (hAg1 _)).trans hEvBox, hIff⟩
      · intro b' info hfb' hLv1
        have hb'M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
        dsimp only [live1] at hLv1
        by_cases hEq : b'.sym = buf
        · simp only [beq_iff_eq.mpr hEq, ↓reduceIte, Option.some.injEq] at hLv1; subst info
          have hbEq : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb'M.1, hEq⟩).symm.trans hfb)
          subst b'
          refine ⟨by rw [hbM.2]; simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?, info1, newCur],
            by simpa [Env.lookupBuf, Env.set_ne env _ (fun hEq2 => hInSymNe (hEq2.trans hbM.2.symm))] using hLP0.2.1,
            fun nB uB hfnB huB => by
              have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
              simpa [env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc nB hnBMem uB huB)] using hLP0.2.2.1 nB uB hfnB huB,
            (BufferVal.cropDim_rank ..).trans hLP0.2.2.2.1, ?_, ?_,
            cropDim_nonBroadcast hLP0.2.2.2.2.2.2.1 dim i (i + step - 1),
            cropDim_nonSelfAliased hLP0.2.2.2.2.2.2.2.1 dim i (i + step - 1),
            coordMapInRange_cropDim hLP0.2.2.2.2.2.2.2.2.1 dim i (i + step - 1),
            injectiveStorage_cropDim hLP0.2.2.2.2.2.2.2.2.2.1 hLP0.2.2.2.2.2.2.1 dim i (i + step - 1),
            fun hEx => ?_⟩
          · rcases cropDim_backing_cases info0.curBuf dim i (i + step - 1) with h1 | h2
            · rw [h1]; exact hLP0.2.2.2.2.1
            · exact Or.inr h2
          · intro c hc
            have hOrig := ((cropDim_containsCoord_iff hDimLtCur hStr0 i (i + step - 1) c).mp hc).1
            obtain ⟨hBkE, hcF, hMapE⟩ := hLP0.2.2.2.2.2.1 c hOrig
            have hBkC := cropDim_backing_eq_of_contains hDimLtCur hStr0 i (i + step - 1) hc
            exact ⟨hBkC.trans hBkE, hcF, by unfold BufferVal.toAllocCoord; rw [BufferVal.cropDim_coordMap]; exact hMapE⟩
          · have hDom0 := hLP0.2.2.2.2.2.2.2.2.2.2 hEx
            simp only [hbM.2, hNotCropped, ↓reduceIte] at hDom0
            obtain ⟨parBox, eParBox, hParB, hEvParB, hIffPar⟩ := hDom0
            obtain ⟨curBox, eCurBox, hCurB, hEvCurB, hIffCur⟩ := hCurBoxProps parBox eParBox hParB hEvParB
            obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete r h.hrLt b hbM.1
            rw [hbM.2, hCurB, Option.some.injEq] at hbox'; subst box'
            refine ⟨curBox, eCurBox, by simp [hbM.2, hCurB], (evalPureBox_agreeOn_scope hSafe (hAg1 r)).trans hEvCurB, fun c => ?_⟩
            rw [cropDim_containsCoord_iff hDimLtCur hStr0 i (i + step - 1) c, hIffPar c, hIffCur c]
        · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hLv1
          have hLP := h.hLiveProps b' info hfb' hLv1
          have hLkIn1 : env1.lookupBuf (inputSymForUse ctx.ap b'.sym) = some info.fullBuf := by
            have hOld := hLP.2.1
            unfold inputSymForUse at hOld ⊢
            cases hfnB : ctx.ap.findNode? b'.sym with
            | none => simp only [hfnB] at hOld ⊢; simpa [env1, Env.lookupBuf, Env.set_ne env _ hEq] using hOld
            | some nB =>
              simp only [hfnB] at hOld ⊢
              cases hNeedB : nB.needsUncropped with
              | false => simp only [hNeedB, Bool.false_eq_true, ↓reduceIte] at hOld ⊢; simpa [env1, Env.lookupBuf, Env.set_ne env _ hEq] using hOld
              | true =>
                simp only [hNeedB, ↓reduceIte] at hOld ⊢
                cases huB : nB.uncroppedSym with
                | none => simpa [huB, env1, Env.lookupBuf, Env.set_ne env _ hEq] using hOld
                | some uB =>
                  have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
                  simpa [huB, env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc nB hnBMem uB huB)] using hOld
          refine ⟨by simpa [env1, Env.lookupBuf, Env.set_ne env _ hEq] using hLP.1, hLkIn1,
            fun nB uB hfnB huB => by
              have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
              simpa [env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc nB hnBMem uB huB)] using hLP.2.2.1 nB uB hfnB huB,
            hLP.2.2.2.1, hLP.2.2.2.2.1, hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.1,
            hLP.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.1, fun hEx => ?_⟩
          obtain ⟨box, eBox, hBox, hEvBox, hIff⟩ := hLP.2.2.2.2.2.2.2.2.2.2 hEx
          have hMemIff : (b'.sym ∈ buf :: cropped) ↔ (b'.sym ∈ cropped) := by simp [hEq]
          have hScopeLt : (if b'.sym ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := by
            split <;> [exact h.hrLt; exact hParLt]
          obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete _ hScopeLt b' hb'M.1
          rw [hBox, Option.some.injEq] at hbox'; subst box'
          exact ⟨box, eBox, by simpa [hMemIff] using hBox, (evalPureBox_agreeOn_scope hSafe (hAg1 _)).trans hEvBox, hIff⟩

/-- Helper: advance `EnterLoopInv` across one `.cropBuffer n.sym n.sym curBox` step for `n ∈ loopCropNodes ap r`. -/
theorem EnterLoopInv.cropBufStep {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa)
    {n : BufferNode} (hn : n ∈ loopCropNodes ctx.ap r)
    (hNotCropped : n.sym ∉ cropped)
    {curBox : BoxExpr} {eCurBox : List (Option Int × Option Int)}
    (hCurB : ctx.ap.scopeBoundsAt r n.sym = some curBox)
    (hEvCurB : evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox) :
    ∃ (srcBuf : BufferVal) (live' : LiveMap),
      env.lookupBuf n.sym = some srcBuf ∧
      EnterLoopInv ctx r iterVal stepVal parEnv (env.set n.sym (.buf (srcBuf.cropBuffer eCurBox)))
        parLive live' done st (n.sym :: cropped) := by
  have hv := ctx.ha.resolved_valid
  simp only [loopCropNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hn
  obtain ⟨hnMem, ⟨⟨⟨⟨⟨hni, hno⟩, hnc⟩, _⟩, hStParB⟩, hProdAncB⟩⟩ := hn
  obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hnMem
  obtain ⟨n', hfn', _, _, hIsIn, hIsOut, hIsConst, hStN, _⟩ := ctx.ha.nodes_complete n.expr hbMem
  rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
  have hNotIn : n.expr.sym ∉ ctx.spec.inputs := fun hin => by
    have h1 : n.isInput = true := by rw [hIsIn]; simpa using hin
    rw [hni] at h1; cases h1
  have hNotOut : n.expr.sym ∉ ctx.spec.outputs := fun hout => by
    have h1 : n.isOutput = true := by rw [hIsOut]; simpa using hout
    rw [hno] at h1; cases h1
  have hConstNone : n.expr.constant.isNone = true := by
    rw [hnc] at hIsConst; cases hcb : n.expr.constant <;> simp [hcb] at hIsConst ⊢
  cases hProd : ctx.spec.findProducer? n.sym with
  | none => rw [ctx.ha.spec_eq, hProd] at hProdAncB; simp at hProdAncB
  | some f =>
    rw [ctx.ha.spec_eq, hProd] at hProdAncB
    have hCompLt := (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
    have hAncR : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) :=
      (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mp (by simpa [ctx.ha.spec_eq] using hProdAncB)
    have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
      Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
    have hStPar : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt n.expr.sym) (ctx.spec.loops.parentOf r) := by
      rw [← hStN]
      exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mp (by simpa [ctx.ha.spec_eq] using hStParB)
    have hInt : IsInternalBuf ctx.spec n.expr := ⟨hbMem, hNotIn, hNotOut, hConstNone, by simp [hbSym, hProd]⟩
    have hParLvSome := h.hLCPar n.expr hInt hStPar
    have hCurLvSome : (live n.expr.sym).isSome = true := by rw [h.hLiveDom]; exact hParLvSome
    cases hLv0 : live n.expr.sym with
    | none => simp [hLv0] at hCurLvSome
    | some info0 =>
      have hLP0 := h.hLiveProps n.expr info0 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, rfl⟩) hLv0
      have hInSymNe := inputSymForUse_ne_self_of_loopCrop h.hr1 h.hrLt hInt (hbSym.symm ▸ hProd) hAncR hStPar
      obtain ⟨curBox', hCurB', hCurLen, hCurSafe, _⟩ := ctx.ha.scopeBounds_complete r h.hrLt n.expr hbMem
      rw [hbSym, hCurB, Option.some.injEq] at hCurB'; subst curBox'
      have hLenECur : eCurBox.length ≤ info0.curBuf.rank := by
        have h1 := (evalPureBox_getElem?_ok hEvCurB).1
        have h2 := hLP0.2.2.2.1
        omega
      have hStrAll : ∀ (d : Nat) (lo? hi? : Option Int), eCurBox[d]? = some (lo?, hi?) →
          (lo?.isSome || hi?.isSome) = true → (info0.curBuf.dim d).stride ≠ 0 := by
        intro d _ _ hd _
        have hdLt : d < info0.curBuf.dims.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hd).1 hLenECur
        simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt] using
          hLP0.2.2.2.2.2.2.1 _ (List.getElem_mem hdLt)
      obtain ⟨hCBCont, hCBBack⟩ := cropBuffer_containsCoord_and_backing hLenECur hStrAll
      have hNotOk : ∀ a, ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → v ≠ n.sym := by
        intro a v hvOk hEq; subst v
        exact hvOk.2.1 (List.mem_map.mpr ⟨n.expr, hbMem, hbSym⟩)
      have hNotLV : ctx.ap.resolved.loopVar r ≠ n.sym := fun hEq => by
        have hFr := resolved_loopVars_fresh hv h.hr1 h.hrLt
        have hLt := (mem_buffers_sym_lt_nextVarId hv hbMem).1
        rw [hbSym, ← hEq] at hLt; omega
      have hNotHoist : ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ n.sym := fun p hp hEq => by
        have hGe := (ctx.ha.hoisted_ids_range p hp).1
        have hLt := (mem_buffers_sym_lt_nextVarId hv hbMem).2
        have hSanInit := ctx.ha.san_init; have hSanLe := ctx.ha.san_wf.init_le
        rw [hbSym, ← hEq] at hLt; omega
      have hNotUnc : ∀ m ∈ ctx.ap.nodes, ∀ u, m.uncroppedSym = some u → u ≠ n.sym := fun m hm u hu hEq => by
        have hGe := (ctx.ha.uncropped_disjoint_hoisted m hm u hu).1
        have hLt := (mem_buffers_sym_lt_nextVarId hv hbMem).2
        have hSanInit := ctx.ha.san_init; have hSanLe := ctx.ha.san_wf.init_le
        rw [hbSym, ← hEq] at hLt; omega
      set newCur := info0.curBuf.cropBuffer eCurBox
      set info1 : LiveBufInfo := { info0 with curBuf := newCur }
      set env1 := env.set n.sym (.buf newCur)
      set live1 : LiveMap := fun v => if v == n.sym then some info1 else live v
      have hAg1 : ∀ a v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → env1 v = env v :=
        fun a v hvOk => Env.set_ne env _ (hNotOk a v hvOk)
      refine ⟨info0.curBuf, live1, hbSym ▸ hLP0.1, ?_⟩
      refine
        { hr1 := h.hr1
          hrLt := h.hrLt
          hInvPar := h.hInvPar
          hLCPar := h.hLCPar
          hAgR := fun v hvOk hne => (hAg1 r v hvOk).trans (h.hAgR v hvOk hne)
          hLV := (Env.set_ne env _ hNotLV).trans h.hLV
          hStep := fun sa'' hF'' => by
            obtain ⟨sa', _, hFind', _, _, _, hStSafe, _⟩ := ctx.ha.scopes_complete r h.hr1 h.hrLt
            rw [hF'', Option.some.injEq] at hFind'; subst sa'
            exact (evalPureInt_agreeOn_scope hStSafe (hAg1 0)).trans (h.hStep sa'' hF'')
          hHoist := fun p hp => by
            obtain ⟨val, hEv, hP⟩ := h.hHoist p hp
            exact ⟨val, hEv, (Env.set_ne env _ (hNotHoist p hp)).trans hP⟩
          hExtIn := fun k v ib hvk hib => by
            have hne : v ≠ n.sym := fun hEq => hNotIn (hbSym.symm ▸ hEq ▸ List.mem_of_getElem? hvk)
            simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using h.hExtIn k v ib hvk hib
          hConst := fun b' hb' cb hcb => by
            have hne : b'.sym ≠ n.sym := fun hEq => by
              have hbEq : b' = n.expr := Option.some.inj
                (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEq⟩).symm.trans
                 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩))
              rw [← hbEq, hcb] at hConstNone; simp at hConstNone
            simpa [env1, Env.lookupBuf, Env.set_ne env _ hne] using h.hConst b' hb' cb hcb
          hLiveDom := fun v => by
            dsimp only [live1]
            by_cases hvn : v = n.sym
            · subst v; rw [beq_self_eq_true]; simp [← hbSym, hParLvSome]
            · simp [beq_false_of_ne hvn, h.hLiveDom v]
          hLiveSameBase := fun v ia ib' hpa hlb => by
            dsimp only [live1] at hlb
            by_cases hvn : v = n.sym
            · subst v; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hlb; subst ib'
              exact h.hLiveSameBase n.sym ia info0 hpa (hbSym ▸ hLv0)
            · simp only [beq_false_of_ne hvn, Bool.false_eq_true, ↓reduceIte] at hlb
              exact h.hLiveSameBase v ia ib' hpa hlb
          hExtOut := ?_
          hLiveProps := ?_ }
      · intro j v ob0 hj hob0
        have hvN : v ≠ n.sym := fun hEq => hNotOut (hbSym.symm ▸ hEq ▸ List.mem_of_getElem? hj)
        obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom⟩ := h.hExtOut j v ob0 hj hob0
        obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj)
        have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
        refine ⟨curOb, by simpa [env1, Env.lookupBuf, Env.set_ne env _ hvN] using hLk,
          hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun hEx => ?_⟩
        obtain ⟨box, eBox, hBox, hEvBox, hIff⟩ := hDom hEx
        have hMemIff : (v ∈ n.sym :: cropped) ↔ (v ∈ cropped) := by simp [hvN]
        have hScopeLt : (if v ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := by
          split <;> [exact h.hrLt; exact hParLt]
        obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete _ hScopeLt bo hboM.1
        rw [hboM.2, hBox, Option.some.injEq] at hbox'; subst box'
        exact ⟨box, eBox, by simpa [hMemIff] using hBox, (evalPureBox_agreeOn_scope hSafe (hAg1 _)).trans hEvBox, hIff⟩
      · intro b' info hfb' hLv1
        have hb'M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
        dsimp only [live1] at hLv1
        by_cases hEq : b'.sym = n.sym
        · simp only [beq_iff_eq.mpr hEq, ↓reduceIte, Option.some.injEq] at hLv1; subst info
          have hbEq : b' = n.expr := Option.some.inj
            (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb'M.1, hEq⟩).symm.trans
             ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, hbSym⟩))
          subst b'
          refine ⟨by rw [hbSym]; simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?, info1, newCur],
            by simpa [Env.lookupBuf, Env.set_ne env _ (fun hEq2 => hInSymNe (hEq2.trans hbSym.symm))] using hLP0.2.1,
            fun mB uB hfnB huB => by
              have hmBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
              simpa [env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc mB hmBMem uB huB)] using hLP0.2.2.1 mB uB hfnB huB,
            (cropBuffer_rank ..).trans hLP0.2.2.2.1, ?_, ?_,
            cropBuffer_nonBroadcast hLP0.2.2.2.2.2.2.1 eCurBox,
            cropBuffer_nonSelfAliased hLP0.2.2.2.2.2.2.2.1 eCurBox,
            coordMapInRange_cropBuffer hLP0.2.2.2.2.2.2.2.2.1 eCurBox,
            injectiveStorage_cropBuffer hLP0.2.2.2.2.2.2.2.2.2.1 hLP0.2.2.2.2.2.2.1 eCurBox hLenECur,
            fun hEx => ?_⟩
          · rcases cropBuffer_backing_cases info0.curBuf eCurBox with h1 | h2
            · rw [h1]; exact hLP0.2.2.2.2.1
            · exact Or.inr h2
          · intro c hc
            have hOrig := ((hCBCont c).mp hc).1
            obtain ⟨hBkE, hcF, hMapE⟩ := hLP0.2.2.2.2.2.1 c hOrig
            exact ⟨(hCBBack c hc).trans hBkE, hcF, by unfold BufferVal.toAllocCoord; rw [cropBuffer_coordMap]; exact hMapE⟩
          · have hDom0 := hLP0.2.2.2.2.2.2.2.2.2.2 hEx
            simp only [hbSym, hNotCropped, ↓reduceIte] at hDom0
            obtain ⟨parBox, eParBox, hParB, hEvParB, hIffPar⟩ := hDom0
            have hCov := (ctx.ha.scopeBounds_rel_parent r h.hr1 h.hrLt sa hFind n.expr hbMem parBox curBox
              (hbSym.symm ▸ hParB) (hbSym.symm ▸ hCurB)).1 hNotIn ctx.opEnv.exprFns env eCurBox eParBox hEvCurB hEvParB
            refine ⟨curBox, eCurBox, by simp [hbSym, hCurB], (evalPureBox_agreeOn_scope hCurSafe (hAg1 r)).trans hEvCurB, fun c => ?_⟩
            rw [hCBCont c, hIffPar c]
            exact ⟨fun p => p.2, fun hc => ⟨hCov c hc, hc⟩⟩
        · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hLv1
          have hLP := h.hLiveProps b' info hfb' hLv1
          have hLkIn1 : env1.lookupBuf (inputSymForUse ctx.ap b'.sym) = some info.fullBuf := by
            have hOld := hLP.2.1
            unfold inputSymForUse at hOld ⊢
            cases hfnB : ctx.ap.findNode? b'.sym with
            | none => simp only [hfnB] at hOld ⊢; simpa [env1, Env.lookupBuf, Env.set_ne env _ hEq] using hOld
            | some nB =>
              simp only [hfnB] at hOld ⊢
              cases hNeedB : nB.needsUncropped with
              | false => simp only [hNeedB, Bool.false_eq_true, ↓reduceIte] at hOld ⊢; simpa [env1, Env.lookupBuf, Env.set_ne env _ hEq] using hOld
              | true =>
                simp only [hNeedB, ↓reduceIte] at hOld ⊢
                cases huB : nB.uncroppedSym with
                | none => simpa [huB, env1, Env.lookupBuf, Env.set_ne env _ hEq] using hOld
                | some uB =>
                  have hnBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
                  simpa [huB, env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc nB hnBMem uB huB)] using hOld
          refine ⟨by simpa [env1, Env.lookupBuf, Env.set_ne env _ hEq] using hLP.1, hLkIn1,
            fun mB uB hfnB huB => by
              have hmBMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1
              simpa [env1, Env.lookupBuf, Env.set_ne env _ (hNotUnc mB hmBMem uB huB)] using hLP.2.2.1 mB uB hfnB huB,
            hLP.2.2.2.1, hLP.2.2.2.2.1, hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.1,
            hLP.2.2.2.2.2.2.2.2.1, hLP.2.2.2.2.2.2.2.2.2.1, fun hEx => ?_⟩
          obtain ⟨box, eBox, hBox, hEvBox, hIff⟩ := hLP.2.2.2.2.2.2.2.2.2.2 hEx
          have hMemIff : (b'.sym ∈ n.sym :: cropped) ↔ (b'.sym ∈ cropped) := by simp [hEq]
          have hScopeLt : (if b'.sym ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := by
            split <;> [exact h.hrLt; exact hParLt]
          obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete _ hScopeLt b' hb'M.1
          rw [hBox, Option.some.injEq] at hbox'; subst box'
          exact ⟨box, eBox, by simpa [hMemIff] using hBox, (evalPureBox_agreeOn_scope hSafe (hAg1 _)).trans hEvBox, hIff⟩

/-- Promote a finished `EnterLoopInv` (where every external output and live internal buffer produced
    at/inside `r` has been cropped) to a full `SimInv ctx r env live done st` + `LiveBeforeScope ctx r live`. -/
theorem EnterLoopInv.to_simInv {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hAllCropped :
      (∀ v ∈ ctx.spec.outputs, (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) → v ∈ cropped) ∧
      (∀ b, IsInternalBuf ctx.spec b → (parLive b.sym).isSome = true →
        (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) → b.sym ∈ cropped)) :
    SimInv ctx r env live done st ∧ LiveBeforeScope ctx r live := by
  have hv := ctx.ha.resolved_valid
  have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
  have hLBS_par := liveBeforeScope_of_parent h.hr1 h.hrLt h.hInvPar h.hLCPar
  have hLBS : LiveBeforeScope ctx r live :=
    ⟨fun b hb hne hAnc => by rw [h.hLiveDom]; exact hLBS_par.1 b hb hne hAnc,
     fun b hStEq => by
       have hNone := hLBS_par.2 b hStEq
       cases hLv : live b.sym with
       | none => rfl
       | some _ => have := h.hLiveDom b.sym; simp [hLv, hNone] at this⟩
  refine ⟨?_, hLBS⟩
  refine
    { hr := h.hrLt
      hHeapLen := h.hInvPar.hHeapLen
      hFrame := h.hInvPar.hFrame
      hAg0 := h.hAg0
      hAncLV := h.hAncLV
      hHoist := h.hHoist
      hExtIn := h.hExtIn
      hConst := h.hConst
      hExtOut := ?_
      hLiveSound := ?_
      hLiveProps := ?_
      hLiveDisj := ?_ }
  · intro j v ob0 hj hob0
    obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom⟩ := h.hExtOut j v ob0 hj hob0
    obtain ⟨_, _, _, _, _, _, _, _, _, _, hDoneOld⟩ := h.hInvPar.hExtOut j v ob0 hj hob0
    refine ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun hEx => ?_, hDoneOld⟩
    have hvC := hAllCropped.1 v (List.mem_of_getElem? hj) hEx
    simpa [hvC] using hDom hEx
  · intro v info hLv
    have hParSome : (parLive v).isSome = true := by rw [← h.hLiveDom, hLv]; rfl
    cases hPL : parLive v with
    | none => simp [hPL] at hParSome
    | some info0 =>
      obtain ⟨b, hfb, hInt, hStAnc⟩ := h.hInvPar.hLiveSound v info0 hPL
      exact ⟨b, hfb, hInt, LoopNest.Ancestor.step (Nat.ne_of_gt h.hr1) hStAnc⟩
  · intro b info hfb hLv
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hParSome : (parLive b.sym).isSome = true := by rw [← h.hLiveDom, hLv]; rfl
    cases hPL : parLive b.sym with
    | none => simp [hPL] at hParSome
    | some info0 =>
      obtain ⟨hId, hDims, hEl, hSg, hFull⟩ := h.hLiveSameBase b.sym info0 info hPL hLv
      have hLPPar := h.hInvPar.hLiveProps b info0 hfb hPL
      have hLPEnt := h.hLiveProps b info hfb hLv
      obtain ⟨b', hfb', hInt', hStAncPar⟩ := h.hInvPar.hLiveSound b.sym info0 hPL
      have hbEq : b' = b := Option.some.inj (hfb'.symm.trans hfb)
      have hInt : IsInternalBuf ctx.spec b := hbEq ▸ hInt'
      obtain ⟨allocBox, eAllocB, hAlBox, hEvAlPar, hAlIff⟩ := hLPPar.2.2.2.2.2.2.2.2.2.1
      have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf hParLt hStAncPar
      have hEvAl : evalPureBox ctx.opEnv.exprFns env allocBox = .ok eAllocB := by
        obtain ⟨box', hbox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete (ctx.ap.resolved.storeAt b.sym) hStLt b hbM.1
        rw [hAlBox, Option.some.injEq] at hbox'; subst box'
        exact (evalPureBox_agreeOn_scope hSafe (fun v hvA => h.hAgPar v (okVarAtScope_mono hStAncPar hvA))).trans hEvAlPar
      refine ⟨hId ▸ hLPPar.1, hId ▸ hLPPar.2.1, hId ▸ hDims ▸ hEl ▸ hSg ▸ hLPPar.2.2.1,
        hFull ▸ hLPPar.2.2.2.1, hId ▸ hFull ▸ hLPPar.2.2.2.2.1, hFull ▸ hLPPar.2.2.2.2.2.1,
        hFull ▸ hLPPar.2.2.2.2.2.2.1, hFull ▸ hLPPar.2.2.2.2.2.2.2.1, hFull ▸ hDims ▸ hLPPar.2.2.2.2.2.2.2.2.1,
        ⟨allocBox, eAllocB, hAlBox, hEvAl, hFull ▸ hAlIff⟩,
        hLPEnt.1, hLPEnt.2.1, hLPEnt.2.2.1, hLPEnt.2.2.2.1, hLPEnt.2.2.2.2.1,
        hLPEnt.2.2.2.2.2.1, hLPEnt.2.2.2.2.2.2.1, hLPEnt.2.2.2.2.2.2.2.1, hLPEnt.2.2.2.2.2.2.2.2.1,
        hLPEnt.2.2.2.2.2.2.2.2.2.1, fun hEx => ?_, hFull ▸ hLPPar.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩
      have hbC := hAllCropped.2 b hInt hParSome hEx
      simpa [hbC] using hLPEnt.2.2.2.2.2.2.2.2.2.2 hEx
  · intro v₁ v₂ i₁ i₂ hne h1 h2
    have hP1 : (parLive v₁).isSome = true := by rw [← h.hLiveDom, h1]; rfl
    have hP2 : (parLive v₂).isSome = true := by rw [← h.hLiveDom, h2]; rfl
    cases hp1 : parLive v₁ with | none => simp [hp1] at hP1 | some j1 =>
    cases hp2 : parLive v₂ with | none => simp [hp2] at hP2 | some j2 =>
    have hEq1 := (h.hLiveSameBase v₁ j1 i₁ hp1 h1).1
    have hEq2 := (h.hLiveSameBase v₂ j2 i₂ hp2 h2).1
    rw [hEq1, hEq2]
    exact h.hInvPar.hLiveDisj v₁ v₂ j1 j2 hne hp1 hp2

/-- Transfer `SimInv` back from child scope `r ≥ 1` (`env_r`, `live_r`, `done₁`, `st₁`)
    to parent scope `parentOf r` (`parEnv`, `parLive`, `done₁`, `st₁`) after one loop iteration. -/
theorem SimInv.backToParent {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env_r : Env}
    {parLive live_r : LiveMap} {done₀ done₁ : DonePred} {st₀ st₁ : RuntimeState} {cropped : List Var}
    (hEnt : EnterLoopInv ctx r iterVal stepVal parEnv env_r parLive live_r done₀ st₀ cropped)
    (hInv1 : SimInv ctx r env_r live_r done₁ st₁) :
    SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done₁ st₁ := by
  refine
    { hr := hEnt.hInvPar.hr
      hHeapLen := hInv1.hHeapLen
      hFrame := hInv1.hFrame
      hAg0 := hEnt.hInvPar.hAg0
      hAncLV := hEnt.hInvPar.hAncLV
      hHoist := hEnt.hInvPar.hHoist
      hExtIn := hEnt.hInvPar.hExtIn
      hConst := hEnt.hInvPar.hConst
      hExtOut := ?_
      hLiveSound := hEnt.hInvPar.hLiveSound
      hLiveProps := ?_
      hLiveDisj := hEnt.hInvPar.hLiveDisj }
  · intro j v ob0 hj hob0
    obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, _⟩ := hEnt.hInvPar.hExtOut j v ob0 hj hob0
    obtain ⟨_, _, _, _, _, _, _, _, _, _, hDone1⟩ := hInv1.hExtOut j v ob0 hj hob0
    exact ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom, hDone1⟩
  · intro b info0 hfb hLv0
    have hLP0 := hEnt.hInvPar.hLiveProps b info0 hfb hLv0
    have hSome1 : (live_r b.sym).isSome = true := by rw [hEnt.hLiveDom, hLv0]; rfl
    cases hLv1 : live_r b.sym with
    | none => simp [hLv1] at hSome1
    | some info1 =>
      obtain ⟨hId, hDims, hEl, hSg, hFull⟩ := hEnt.hLiveSameBase b.sym info0 info1 hLv0 hLv1
      have hLP1 := hInv1.hLiveProps b info1 hfb hLv1
      exact ⟨hLP0.1, hId ▸ hLP1.2.1, hId ▸ hDims ▸ hEl ▸ hSg ▸ hLP1.2.2.1,
        hLP0.2.2.2.1, hLP0.2.2.2.2.1, hLP0.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.1,
        hLP0.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.1,
        hLP0.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1,
        hLP0.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hFull ▸ hLP1.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩

/-- Exact bidirectional unfolding of `(crops.foldr (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body)`
    under `EnterLoopInv`. -/
theorem loopCrops_enter_iff {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis}
    (hFind : ctx.ap.findScope? r = some sa) {i step : Int} {body : Stmt} :
    ∀ (crops : List (Var × Nat)) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ p ∈ crops, p ∈ ctx.ap.resolved.loopCrops r) →
      (crops.map Prod.fst).Nodup →
      (∀ p ∈ crops, p.1 ∉ cropped) →
      EnterLoopInv ctx r i step parEnv env parLive live done st cropped →
      ∃ env' live',
        EnterLoopInv ctx r i step parEnv env' parLive live' done st (crops.map Prod.fst ++ cropped) ∧
        (∀ out : EvalOutcome,
          EvalStmt ctx.rtEnv env st
            (crops.foldr (fun (buf, dim) acc =>
              .cropDim buf buf dim
                ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) body) out ↔
          EvalStmt ctx.rtEnv env' st body out)
  | [], _, env, _, live, _, _, _, _, _, _, hEnt =>
    ⟨env, live, by simpa using hEnt, fun _ => Iff.rfl⟩
  | (buf, dim) :: rest, parEnv, env, parLive, live, done, st, cropped,
      hSub, hNd, hNotIn, hEnt => by
    obtain ⟨hNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    obtain ⟨sa', _, hFind', _, _, hLvEq, hStSafe, _⟩ := ctx.ha.scopes_complete r hEnt.hr1 hEnt.hrLt
    rw [hFind, Option.some.injEq] at hFind'; subst sa'
    obtain ⟨srcBuf, live1, hLk, hEnt1⟩ :=
      hEnt.cropDimStep hFind (hSub (buf, dim) List.mem_cons_self) (hNotIn (buf, dim) List.mem_cons_self)
    set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
    have hTileEv : ∀ defIv, evalIntervalExprWithDefault ctx.rtEnv.exprFns (fun _ => true) env st tile defIv =
        .ok (⟨i, i + step - 1⟩, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalTileInterval_ok hStSafe.1 (hLvEq.symm ▸ hEnt.hLV) (hEnt.hStep sa hFind)).1
    have hNotIn1 : ∀ p ∈ rest, p.1 ∉ buf :: cropped := by
      intro p hp
      simp only [List.mem_cons, not_or]
      exact ⟨fun hEq => hNotInR (List.mem_map.mpr ⟨p, hp, hEq⟩), hNotIn p (List.mem_cons_of_mem _ hp)⟩
    obtain ⟨env', live', hEnt', hIffRest⟩ :=
      loopCrops_enter_iff hFind rest (fun p hp => hSub p (List.mem_cons_of_mem _ hp)) hNdR hNotIn1 hEnt1
    -- Permute `rest.map Prod.fst ++ (buf :: cropped)` vs `(buf :: rest.map Prod.fst) ++ cropped` inside `EnterLoopInv`.
    have hPerm : ∀ v, (v ∈ ((buf, dim) :: rest).map Prod.fst ++ cropped) ↔ (v ∈ rest.map Prod.fst ++ buf :: cropped) := by
      intro v; simp [or_left_comm]
    have hEntPerm : EnterLoopInv ctx r i step parEnv env' parLive live' done st (((buf, dim) :: rest).map Prod.fst ++ cropped) :=
      { hr1 := hEnt'.hr1, hrLt := hEnt'.hrLt, hInvPar := hEnt'.hInvPar, hLCPar := hEnt'.hLCPar,
        hAgR := hEnt'.hAgR, hLV := hEnt'.hLV, hStep := hEnt'.hStep, hHoist := hEnt'.hHoist,
        hExtIn := hEnt'.hExtIn, hConst := hEnt'.hConst, hLiveDom := hEnt'.hLiveDom, hLiveSameBase := hEnt'.hLiveSameBase,
        hExtOut := fun j v ob0 hj hob0 => by
          obtain ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, hD⟩ := hEnt'.hExtOut j v ob0 hj hob0
          exact ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, fun hEx => by simpa only [hPerm v] using hD hEx⟩,
        hLiveProps := fun b info hfb hLv => by
          obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, hD⟩ := hEnt'.hLiveProps b info hfb hLv
          exact ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, fun hEx => by simpa only [hPerm b.sym] using hD hEx⟩ }
    refine ⟨env', live', hEntPerm, fun out => ?_⟩
    simp only [List.foldr_cons]
    constructor
    · intro hEv
      cases hEv with
      | cropDim hLk' hEvIv hBody =>
        rw [hLk, Option.some.injEq] at hLk'; subst hLk'
        rw [hTileEv _, Except.ok.injEq, Prod.mk.injEq] at hEvIv
        rcases hEvIv with ⟨rfl, rfl⟩
        exact (hIffRest out).mp hBody
    · intro hEv
      exact EvalStmt.cropDim hLk (hTileEv _) ((hIffRest out).mpr hEv)

/-- Soundness of `emitLoopCrops` fold over any `nodes` subset of `loopCropNodes ap r`. -/
theorem emitLoopCrops_enter_sound {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis}
    (hFind : ctx.ap.findScope? r = some sa) {body : Stmt} :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var} {out : EvalOutcome},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) →
      (nodes.map (·.sym)).Nodup →
      (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      EvalStmt ctx.rtEnv env st
        (nodes.foldr (fun n acc =>
          match ctx.ap.scopeBoundsAt r n.sym with
          | some curBox => .cropBuffer n.sym n.sym curBox acc
          | none => acc) body) out →
      ∃ env' live',
        EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧
        EvalStmt ctx.rtEnv env' st body out
  | [], _, env, _, live, _, _, _, _, _, _, _, hEnt, hEv =>
    ⟨env, live, by simpa using hEnt, hEv⟩
  | n :: rest, parEnv, env, parLive, live, done, st, cropped, out, hSub, hNd, hNotIn, hEnt, hEv => by
    have hv := ctx.ha.resolved_valid
    obtain ⟨hNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    have hnMemLC := hSub n List.mem_cons_self
    have hnMem : n ∈ ctx.ap.nodes := (List.mem_filter.mp hnMemLC).1
    obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha hnMem
    obtain ⟨curBox, hCurB, _, hCurSafe, _⟩ := ctx.ha.scopeBounds_complete r hEnt.hrLt n.expr hbMem
    simp only [List.foldr_cons, hbSym ▸ hCurB] at hEv
    cases hEv with
    | cropBuffer hLk hEvList hBody =>
      rename_i st1 _ _
      obtain ⟨hEvPure, hStEq⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hCurSafe)).mp hEvList
      subst st1
      obtain ⟨srcBuf, live1, hLk1, hEnt1⟩ :=
        hEnt.cropBufStep hFind hnMemLC (hNotIn n List.mem_cons_self) (hbSym ▸ hCurB) (ctx.hRef.exprFns_eq ▸ hEvPure)
      rw [hLk1, Option.some.injEq] at hLk; subst hLk
      have hNotIn1 : ∀ m ∈ rest, m.sym ∉ n.sym :: cropped := by
        intro m hm; simp only [List.mem_cons, not_or]
        exact ⟨fun hEq => hNotInR (List.mem_map.mpr ⟨m, hm, hEq⟩), hNotIn m (List.mem_cons_of_mem _ hm)⟩
      obtain ⟨env', live', hEnt', hBody'⟩ :=
        emitLoopCrops_enter_sound hFind rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) hNdR hNotIn1 hEnt1 hBody
      have hPerm : ∀ v, (v ∈ (n :: rest).map (·.sym) ++ cropped) ↔ (v ∈ rest.map (·.sym) ++ n.sym :: cropped) := by
        intro v; simp [or_left_comm]
      have hEntPerm : EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st ((n :: rest).map (·.sym) ++ cropped) :=
        { hr1 := hEnt'.hr1, hrLt := hEnt'.hrLt, hInvPar := hEnt'.hInvPar, hLCPar := hEnt'.hLCPar,
          hAgR := hEnt'.hAgR, hLV := hEnt'.hLV, hStep := hEnt'.hStep, hHoist := hEnt'.hHoist,
          hExtIn := hEnt'.hExtIn, hConst := hEnt'.hConst, hLiveDom := hEnt'.hLiveDom, hLiveSameBase := hEnt'.hLiveSameBase,
          hExtOut := fun j v ob0 hj hob0 => by
            obtain ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, hD⟩ := hEnt'.hExtOut j v ob0 hj hob0
            exact ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, fun hEx => by simpa only [hPerm v] using hD hEx⟩,
          hLiveProps := fun b info hfb hLv => by
            obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, hD⟩ := hEnt'.hLiveProps b info hfb hLv
            exact ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, fun hEx => by simpa only [hPerm b.sym] using hD hEx⟩ }
      exact ⟨env', live', hEntPerm, hBody'⟩

/-- Completeness of `emitLoopCrops` fold over any `nodes` subset of `loopCropNodes ap r`. -/
theorem emitLoopCrops_enter_complete {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa) {body : Stmt} :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) →
      (nodes.map (·.sym)).Nodup →
      (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      ∃ env' live',
        EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧
        ∀ out : EvalOutcome,
          EvalStmt ctx.rtEnv env' st body out →
          EvalStmt ctx.rtEnv env st
            (nodes.foldr (fun n acc =>
              match ctx.ap.scopeBoundsAt r n.sym with
              | some curBox => .cropBuffer n.sym n.sym curBox acc
              | none => acc) body) out
  | [], _, env, _, live, _, _, _, _, _, _, hEnt =>
    ⟨env, live, by simpa using hEnt, fun _ h => h⟩
  | n :: rest, parEnv, env, parLive, live, done, st, cropped, hSub, hNd, hNotIn, hEnt => by
    obtain ⟨hNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    have hnMemLC := hSub n List.mem_cons_self
    have hnMem : n ∈ ctx.ap.nodes := (List.mem_filter.mp hnMemLC).1
    obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hnMem
    obtain ⟨n', hfn', _, _, _, _, hIsConst, _⟩ := ctx.ha.nodes_complete n.expr hbMem
    rw [hbSym, hfn, Option.some.injEq] at hfn'; subst n'
    have hnc : n.expr.constant.isNone = true := by
      have hF := (List.mem_filter.mp hnMemLC).2
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hF
      rw [hF.1.1.1.2] at hIsConst
      cases hcb : n.expr.constant <;> simp [hcb] at hIsConst ⊢
    obtain ⟨curBox, hCurB, _, hCurSafe, _⟩ := ctx.ha.scopeBounds_complete r hEnt.hrLt n.expr hbMem
    obtain ⟨eCurBox, hEvCurB⟩ :=
      cctx.evalScopeBounds_ok_env hEnt.hrLt hEnt.hAg0 (fun a ha1 haAnc => (hEnt.hAncLV a ha1 haAnc).1) hbMem hnc hCurB
    obtain ⟨srcBuf, live1, hLk1, hEnt1⟩ :=
      hEnt.cropBufStep hFind hnMemLC (hNotIn n List.mem_cons_self) (hbSym ▸ hCurB) hEvCurB
    have hEvList : evalOptIntervalList ctx.rtEnv.exprFns (fun _ => true) env st curBox = .ok (eCurBox, st) := by
      rw [ctx.hRef.exprFns_eq]
      exact (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_scope hCurSafe)).mpr ⟨hEvCurB, rfl⟩
    have hNotIn1 : ∀ m ∈ rest, m.sym ∉ n.sym :: cropped := by
      intro m hm; simp only [List.mem_cons, not_or]
      exact ⟨fun hEq => hNotInR (List.mem_map.mpr ⟨m, hm, hEq⟩), hNotIn m (List.mem_cons_of_mem _ hm)⟩
    obtain ⟨env', live', hEnt', hLift⟩ :=
      emitLoopCrops_enter_complete cctx hFind rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) hNdR hNotIn1 hEnt1
    have hPerm : ∀ v, (v ∈ (n :: rest).map (·.sym) ++ cropped) ↔ (v ∈ rest.map (·.sym) ++ n.sym :: cropped) := by
      intro v; simp [or_left_comm]
    have hEntPerm : EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st ((n :: rest).map (·.sym) ++ cropped) :=
      { hr1 := hEnt'.hr1, hrLt := hEnt'.hrLt, hInvPar := hEnt'.hInvPar, hLCPar := hEnt'.hLCPar,
        hAgR := hEnt'.hAgR, hLV := hEnt'.hLV, hStep := hEnt'.hStep, hHoist := hEnt'.hHoist,
        hExtIn := hEnt'.hExtIn, hConst := hEnt'.hConst, hLiveDom := hEnt'.hLiveDom, hLiveSameBase := hEnt'.hLiveSameBase,
        hExtOut := fun j v ob0 hj hob0 => by
          obtain ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, hD⟩ := hEnt'.hExtOut j v ob0 hj hob0
          exact ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, fun hEx => by simpa only [hPerm v] using hD hEx⟩,
        hLiveProps := fun b info hfb hLv => by
          obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, hD⟩ := hEnt'.hLiveProps b info hfb hLv
          exact ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, fun hEx => by simpa only [hPerm b.sym] using hD hEx⟩ }
    refine ⟨env', live', hEntPerm, fun out hBody => ?_⟩
    simp only [List.foldr_cons, hbSym ▸ hCurB]
    exact EvalStmt.cropBuffer hLk1 hEvList (hLift out hBody)

/-- Helper: `loopCropNodes ap r` has `Nodup` symbols and is disjoint from `(loopCrops r).map Prod.fst`,
    and together they cover every external output and live-at-parent internal buffer produced at/inside `r`. -/
theorem loopCropNodes_cover_props {ctx : SimCtx} {r : LoopRef} {parEnv : Env} {parLive : LiveMap}
    {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st) :
    ((loopCropNodes ctx.ap r).map (·.sym)).Nodup ∧
    (∀ n ∈ loopCropNodes ctx.ap r, n.sym ∉ (ctx.ap.resolved.loopCrops r).map Prod.fst) ∧
    (∀ v ∈ ctx.spec.outputs,
      (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      v ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ (ctx.ap.resolved.loopCrops r).map Prod.fst) ∧
    (∀ b, IsInternalBuf ctx.spec b → (parLive b.sym).isSome = true →
      (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      b.sym ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ (ctx.ap.resolved.loopCrops r).map Prod.fst) := by
  have hv := ctx.ha.resolved_valid
  have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hFilterMapNd : ∀ (p : BufferNode → Bool), ((ctx.ap.nodes.filter p).map (·.sym)).Nodup := by
    intro p
    suffices ∀ (l : List BufferNode), (l.map (·.sym)).Nodup → ((l.filter p).map (·.sym)).Nodup from
      this ctx.ap.nodes ctx.ha.nodes_nodup
    intro l; induction l with
    | nil => intro _; simp
    | cons hd tl ih =>
      intro hnd
      obtain ⟨hNot, hNdT⟩ := List.nodup_cons.mp hnd
      simp only [List.filter_cons]
      split
      · simp only [List.map_cons, List.nodup_cons]
        refine ⟨fun hm => ?_, ih hNdT⟩
        obtain ⟨x, hx, hEq⟩ := List.mem_map.mp hm
        exact hNot (List.mem_map.mpr ⟨x, (List.mem_filter.mp hx).1, hEq⟩)
      · exact ih hNdT
  refine ⟨hFilterMapNd _, ?_, ?_, ?_⟩
  · intro n hn hIn
    have hF := (List.mem_filter.mp hn).2
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq] at hF
    obtain ⟨q, hq, hqEq⟩ := List.mem_map.mp hIn
    exact hF.1.1.2 q hq hqEq
  · intro v hvOut ⟨f, hProd, hAncR⟩
    obtain ⟨hfMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    obtain ⟨_, d, hd⟩ := hv.escaping_tiled r hr1 hrLt f hfMem hAncR o ho (Or.inl (hoEq ▸ hvOut))
    exact List.mem_append_right _ (List.mem_map.mpr ⟨(o.buffer, d), hd, hoEq⟩)
  · intro b hInt hParSome ⟨f, hProd, hAncR⟩
    by_cases hTiled : b.sym ∈ (ctx.ap.resolved.loopCrops r).map Prod.fst
    · exact List.mem_append_right _ hTiled
    · apply List.mem_append_left
      obtain ⟨n, hfn, hnSym, _, hIsIn, hIsOut, hIsConst, hStN, _⟩ := ctx.ha.nodes_complete b hInt.1
      have hnMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1
      cases hPL : parLive b.sym with
      | none => simp [hPL] at hParSome
      | some info0 =>
        obtain ⟨_, _, _, hStPar⟩ := hInvPar.hLiveSound b.sym info0 hPL
        refine List.mem_map.mpr ⟨n, List.mem_filter.mpr ⟨hnMem, ?_⟩, hnSym⟩
        have hCompLt := (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
        have hni : n.isInput = false := by
          cases h1 : n.isInput with | false => rfl | true => exact absurd (by rw [← hIsIn]; exact h1) hInt.2.1
        have hno : n.isOutput = false := by
          cases h1 : n.isOutput with | false => rfl | true => exact absurd (by rw [← hIsOut]; exact h1) hInt.2.2.1
        have hnc : n.isConstant = false := by
          rw [hIsConst]; cases hcb : b.constant with | none => rfl | some _ => have := hInt.2.2.2.1; simp [hcb] at this
        have hStAncB : ctx.spec.loops.isAncestor n.storeAt (ctx.spec.loops.parentOf r) = true :=
          (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mpr (hStN.symm ▸ hStPar)
        have hProdAncB : ctx.spec.loops.isAncestor r (ctx.ap.resolved.computeAt f.id) = true :=
          (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mpr hAncR
        simp only [ctx.ha.spec_eq, hni, hno, hnc, hStAncB, hnSym, hProd, hProdAncB,
          Bool.not_false, Bool.true_and, Bool.and_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq]
        intro p hp hEq
        exact hTiled (List.mem_map.mpr ⟨p, hp, hEq⟩)

/-- Helper: `scopeOwnedNodes ap r` has `Nodup` symbols and covers every internal buffer stored at `r`. -/
theorem scopeOwnedNodes_props {ctx : SimCtx} {r : LoopRef} :
    ((scopeOwnedNodes ctx.ap r).map (·.sym)).Nodup ∧
    ∀ b, IsInternalBuf ctx.spec b → ctx.ap.resolved.storeAt b.sym = r →
      ∃ n ∈ scopeOwnedNodes ctx.ap r, n.sym = b.sym := by
  have hFilterMapNd : ∀ (p : BufferNode → Bool), ((ctx.ap.nodes.filter p).map (·.sym)).Nodup := by
    intro p
    suffices ∀ (l : List BufferNode), (l.map (·.sym)).Nodup → ((l.filter p).map (·.sym)).Nodup from
      this ctx.ap.nodes ctx.ha.nodes_nodup
    intro l; induction l with
    | nil => intro _; simp
    | cons hd tl ih =>
      intro hnd
      obtain ⟨hNot, hNdT⟩ := List.nodup_cons.mp hnd
      simp only [List.filter_cons]
      split
      · simp only [List.map_cons, List.nodup_cons]
        refine ⟨fun hm => ?_, ih hNdT⟩
        obtain ⟨x, hx, hEq⟩ := List.mem_map.mp hm
        exact hNot (List.mem_map.mpr ⟨x, (List.mem_filter.mp hx).1, hEq⟩)
      · exact ih hNdT
  refine ⟨hFilterMapNd _, fun b hInt hStEq => ?_⟩
  obtain ⟨n, hfn, hnSym, _, hIsIn, hIsOut, hIsConst, hStN, _⟩ := ctx.ha.nodes_complete b hInt.1
  have hnMem := ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1
  have hni : n.isInput = false := by
    cases h1 : n.isInput with | false => rfl | true => exact absurd (by rw [← hIsIn]; exact h1) hInt.2.1
  have hno : n.isOutput = false := by
    cases h1 : n.isOutput with | false => rfl | true => exact absurd (by rw [← hIsOut]; exact h1) hInt.2.2.1
  have hnc : n.isConstant = false := by
    rw [hIsConst]; cases hcb : b.constant with | none => rfl | some _ => have := hInt.2.2.2.1; simp [hcb] at this
  refine ⟨n, List.mem_filter.mpr ⟨hnMem, ?_⟩, hnSym⟩
  simp [ctx.ha.spec_eq, hni, hno, hnc, hnSym, hInt.2.2.2.2, hStN, hStEq]

/-- **Main Scope Recursion Soundness (`makeLoop_sound`)**:
    handles both root (`r = 0`, where `parentOf 0 = 0`) and loop scopes (`r ≥ 1`, executed at `parentOf r`). -/
theorem makeLoop_sound {ctx : SimCtx} :
    ∀ (fuel : Nat) (r : LoopRef) {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState},
      r < ctx.spec.loops.size →
      ctx.spec.loops.size - r < fuel →
      SimInv ctx (ctx.spec.loops.parentOf r) env live done st →
      (r = 0 → LiveBeforeScope ctx 0 live) →
      (1 ≤ r → LiveComplete ctx (ctx.spec.loops.parentOf r) live) →
      ScopePreDone ctx r env done [] →
      EvalStmt ctx.rtEnv env st (makeLoop ctx.ap fuel r) (.ok st') →
      ∃ done' : DonePred,
        SimInv ctx (ctx.spec.loops.parentOf r) env live done' st' ∧
        ChildLoopPostDone ctx (ctx.spec.loops.parentOf r) r env done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length
  | 0, r, _, _, _, _, _, _, hFuel, _, _, _, _, _ => by omega
  | fuel + 1, r, env, live, done, st, st', hrLt, hFuel, hInvIn, hLBS0, hLCPar, hPreIn, hEv => by
    have hv := ctx.ha.resolved_valid
    -- Shared helper for executing `body1 = (scopeOwnedNodes ap r).foldr emitBufferDecl (Stmt.mkBlock itemStmts)`
    -- at scope `r` once we have `SimInv ctx r env_r live_r done_r st_r`, `LiveBeforeScope ctx r live_r`,
    -- and `ScopePreDone ctx r env_r done_r []`!
    let itemFn : ScopeItem → Stmt := fun item =>
      match item with
      | .directFunc fid => match ctx.ap.findSanFunc? fid with | some sf => emitFunc ctx.ap sf | none => .nop
      | .childLoop childRef => makeLoop ctx.ap fuel childRef
    have hBody1Sound : ∀ (env_r : Env) (live_r : LiveMap) (done_r : DonePred) (st_r st_o : RuntimeState),
        SimInv ctx r env_r live_r done_r st_r →
        LiveBeforeScope ctx r live_r →
        ScopePreDone ctx r env_r done_r [] →
        EvalStmt ctx.rtEnv env_r st_r
          ((scopeOwnedNodes ctx.ap r).foldr emitBufferDecl (Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map itemFn)))
          (.ok st_o) →
        ∃ done_o : DonePred,
          SimInv ctx r env_r live_r done_o st_o ∧
          ScopePostDone ctx r env_r done_r done_o ∧
          st_r.heap.allocs.length ≤ st_o.heap.allocs.length := by
      intro env_r live_r done_r st_r st_o hInvR hLBSR hPreR hEvB1
      obtain ⟨hOwnedNd, hOwnedCov⟩ := scopeOwnedNodes_props (ctx := ctx) (r := r)
      have hNoneOwned : ∀ n ∈ scopeOwnedNodes ctx.ap r, live_r n.sym = none := by
        intro n hn
        obtain ⟨_, _, hbSym, hStEq, _⟩ := mem_scopeOwnedNodes_props hrLt hn
        exact hbSym ▸ hLBSR.2 n.expr (hbSym ▸ hStEq)
      apply scopeOwnedNodes_sound (scopeOwnedNodes ctx.ap r) (fun _ h => h) hOwnedNd hNoneOwned hInvR hPreR _ hEvB1
      intro env_f live_f done_in st_in st_out hInvF hPreF _ hLvOut hLvIn _ _ hEvItems
      have hLCF : LiveComplete ctx r live_f := by
        intro b hInt hStAnc
        by_cases hStEq : ctx.ap.resolved.storeAt b.sym = r
        · obtain ⟨n, hn, hnSym⟩ := hOwnedCov b hInt hStEq
          exact hnSym ▸ hLvIn n hn
        · have hNotOwned : b.sym ∉ (scopeOwnedNodes ctx.ap r).map (·.sym) := by
            intro hm
            obtain ⟨n, hn, hnSym⟩ := List.mem_map.mp hm
            have hEq := (mem_scopeOwnedNodes_props hrLt hn).2.2.2.1
            exact hStEq (hnSym ▸ hEq)
          rw [hLvOut b.sym hNotOwned]
          exact hLBSR.1 b hInt hStEq hStAnc
      rw [evalStmt_mkBlock_iff] at hEvItems
      -- Induct over prefix/suffix split `scopeItems r = pref ++ suff`.
      suffices ∀ (pref suff : List ScopeItem) (curDone : DonePred) (curSt : RuntimeState),
          ctx.ap.resolved.scopeItems r = pref ++ suff →
          SimInv ctx r env_f live_f curDone curSt →
          ScopePreDone ctx r env_f curDone pref →
          (∀ v c, done_in v c → curDone v c) →
          EvalStmts ctx.rtEnv env_f curSt (suff.map itemFn) (.ok st_out) →
          ∃ done_out,
            SimInv ctx r env_f live_f done_out st_out ∧
            ScopePostDone ctx r env_f done_in done_out ∧
            curSt.heap.allocs.length ≤ st_out.heap.allocs.length by
        exact this [] (ctx.ap.resolved.scopeItems r) done_in st_in rfl hInvF hPreF (fun _ _ h => h) hEvItems
      intro pref suff
      induction suff generalizing pref with
      | nil =>
        intro curDone curSt hSplit hInvC hPreC hMono hEvS
        cases hEvS
        rw [List.append_nil] at hSplit
        exact ⟨curDone, hInvC, (hSplit ▸ hPreC).to_scopePostDone hrLt hMono, Nat.le_refl _⟩
      | cons it rest ih =>
        intro curDone curSt hSplit hInvC hPreC hMono hEvS
        cases hEvS with
        | cons_ok hIt hRest =>
          have hItMem : it ∈ ctx.ap.resolved.scopeItems r := by rw [hSplit]; simp
          have hItSnd := hv.scopeItems_sound r hrLt it hItMem
          cases it with
          | directFunc fid =>
            obtain ⟨⟨f, hfMem, rfl⟩, hCompF⟩ := hItSnd
            obtain ⟨sf, hFindSf, hOrigEq⟩ := ctx.ha.sanFuncs_complete f hfMem
            have hsfMem : sf ∈ ctx.ap.sanFuncs := List.mem_of_find?_eq_some hFindSf
            dsimp only [itemFn] at hIt
            rw [hFindSf] at hIt
            have hPreF' : PreFuncInputsDone ctx r env_f curDone sf.orig :=
              hOrigEq.symm ▸ hPreC.to_preFuncInputsDone hrLt hfMem hSplit
            obtain ⟨done1, hInv1, hPost1, hLen1⟩ :=
              emitFunc_sound hInvC hLCF hsfMem (hOrigEq.symm ▸ hCompF) hPreF' hIt
            have hPre1 := hPreC.step_directFunc hfMem (hOrigEq ▸ hPost1)
            obtain ⟨done_out, hInvO, hPostO, hLenO⟩ :=
              ih (pref ++ [.directFunc f.id]) done1 _ (by rw [hSplit]; simp) hInv1 hPre1
                (fun v c h => hPost1.1 v c (hMono v c h)) hRest
            exact ⟨done_out, hInvO, hPostO, Nat.le_trans hLen1 hLenO⟩
          | childLoop c =>
            obtain ⟨hc1, hcLt, hParC⟩ := hItSnd
            dsimp only [itemFn] at hIt
            have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
            have hFuelC : ctx.spec.loops.size - c < fuel :=
              Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
            have hPreC' : ScopePreDone ctx c env_f curDone [] :=
              hPreC.to_childLoop hrLt hc1 hcLt hParC hSplit (fun _ _ => rfl)
            obtain ⟨done1, hInv1, hPost1, hLen1⟩ :=
              makeLoop_sound fuel c hcLt hFuelC (hParC.symm ▸ hInvC)
                (fun hc0 => absurd hc0 (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCF) hPreC' hIt
            rw [hParC] at hInv1 hPost1
            have hPre1 := hPreC.step_childLoop hPost1
            obtain ⟨done_out, hInvO, hPostO, hLenO⟩ :=
              ih (pref ++ [.childLoop c]) done1 _ (by rw [hSplit]; simp) hInv1 hPre1
                (fun v c h => hPost1.1 v c (hMono v c h)) hRest
            exact ⟨done_out, hInvO, hPostO, Nat.le_trans hLen1 hLenO⟩
    -- Now dispatch `r = 0` vs `r ≥ 1`!
    by_cases hr0 : r = 0
    · subst hr0
      have hPar0 : ctx.spec.loops.parentOf 0 = 0 := rfl
      simp only [makeLoop, beq_self_eq_true, ↓reduceIte] at hEv
      obtain ⟨done', hInv', hPost', hLen'⟩ := hBody1Sound env live done st st' hInvIn (hLBS0 rfl) hPreIn hEv
      exact ⟨done', hInv', hPost', hLen'⟩
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      have hne0 : (r == 0) = false := beq_false_of_ne hr0
      obtain ⟨sa, _, hFind, _, _, hLvEq, hStSafe, hMwSafe, hLBSafe, _, _⟩ := ctx.ha.scopes_complete r hr1 hrLt
      simp only [makeLoop, hne0, Bool.false_eq_true, ↓reduceIte, hFind] at hEv
      -- Unwrap optional `.check (.lt (.const 0) sa.step)` and extract `step > 0`!
      set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
      set body1 := (scopeOwnedNodes ctx.ap r).foldr emitBufferDecl (Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map itemFn))
      set body2 := emitLoopCrops ctx.ap r body1
      set body3 := (ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body2
      set loopStmt : Stmt := .loop sa.loopVar sa.maxWorkers sa.loopBounds (some sa.step) body3
      have hLoopAndPos : EvalStmt ctx.rtEnv env st loopStmt (.ok st') ∧
          ∀ step : Int, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step := by
        by_cases hStat : isStaticPosConst sa.step = true
        · simp only [hStat, ↓reduceIte] at hEv
          refine ⟨hEv, fun step hEvS => ?_⟩
          cases hSE : sa.step with
          | const k =>
            simp only [isStaticPosConst, hSE, decide_eq_true_eq] at hStat
            simp only [hSE, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind, Except.ok.injEq] at hEvS
            omega
          | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _ | select _ _ _ | intrinsic _ _ | call _ _ =>
            simp [isStaticPosConst, hSE] at hStat
        · simp only [hStat, Bool.false_eq_true, ↓reduceIte] at hEv
          obtain ⟨st1, hChks, hLoop⟩ :=
            (evalStmt_mkBlock_ok_snoc_iff (xs := [.check (.lt (.const 0) sa.step)]) (body := loopStmt)).mp hEv
          have hChk := evalStmts_singleton_iff.mp hChks
          cases hChk with
          | check_pass hEvC hTr =>
            have hPureC : isPureExpr (.lt (.const 0) sa.step) = true := by simp [Expr.lt, isPureExpr, hStSafe.1]
            obtain ⟨hPureEv, hSt1Eq⟩ := (evalExpr_of_pure_ok_iff hPureC).mp hEvC
            subst st1
            refine ⟨hLoop, fun step hEvS => ?_⟩
            have hC0 : evalPureInt ctx.opEnv.exprFns env (.const 0) = .ok 0 := by
              simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
            have hLtEv := evalPureInt_binOp (op := .lt) (fnEnv := ctx.opEnv.exprFns) (ρ := env) hStSafe.1 hC0 hEvS
            have hEqV : evalPureExpr ctx.opEnv.exprFns env (.lt (.const 0) sa.step) = .ok (.int (ofBool (decide (0 < step)))) := by
              unfold evalPureInt at hLtEv
              cases hE : evalPureExpr ctx.opEnv.exprFns env (.binOp .lt (.const 0) sa.step) with
              | error _ => simp [hE, bind, Except.bind] at hLtEv
              | ok rv => cases rv with
                | int n =>
                  simp only [hE, bind, Except.bind, Except.ok.injEq] at hLtEv
                  simp only [Expr.lt, hE, Except.ok.injEq, RuntimeVal.int.injEq]
                  simpa [evalIntBinOp] using hLtEv
                | buf _ | ptr _ | task _ => simp [hE, bind, Except.bind] at hLtEv
            rw [ctx.hRef.exprFns_eq, hEqV, Except.ok.injEq] at hPureEv
            subst hPureEv
            simp only [evalExpr_ofBool_truthy, decide_eq_true_eq] at hTr
            exact hTr
      obtain ⟨hLoop, hStepPosFn⟩ := hLoopAndPos
      dsimp only [loopStmt] at hLoop
      cases hLoop with
      | loop hEvMw hEvLB hEvStp hIters hLoopIters =>
        rename_i st1 st2 st3 mw step iv iters
        have hSt1Eq : st1 = st := ((evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hMwSafe.1).mp hEvMw).2
        subst st1
        obtain ⟨hEvLBPure, hSt2Eq⟩ := (evalIntervalExpr_of_pure_ok_iff (intervalSafe_true_of_scope hLBSafe)).mp hEvLB
        subst st2
        have hEvStp' : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) env st sa.step = .ok (step, st3) := hEvStp
        obtain ⟨hEvStpPure, hSt3Eq⟩ := (evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hStSafe.1).mp hEvStp'
        subst st3
        have hEvStpOp : evalPureInt ctx.opEnv.exprFns env sa.step = .ok step := ctx.hRef.exprFns_eq ▸ hEvStpPure
        have hStepPos : 0 < step := hStepPosFn step hEvStpOp
        have hParLt : ctx.spec.loops.parentOf r < ctx.spec.loops.size :=
          Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
        -- Induct over `EvalLoopIters` tracking `doneIters`!
        obtain ⟨hLCNNd, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInvIn
        have hIterSound : ∀ (pref suff : List Int) (curDone : DonePred) (curSt : RuntimeState),
            iters = pref ++ suff →
            SimInv ctx (ctx.spec.loops.parentOf r) env live curDone curSt →
            (∀ v c, done v c → curDone v c) →
            (∀ i ∈ pref, ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
              ∀ o ∈ f.outputs, EscapesScope ctx r o.buffer →
                ∀ d, (o.buffer, d) ∈ ctx.ap.resolved.loopCrops r →
                  ∀ parBox eParBox, ctx.ap.scopeBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox →
                    evalPureBox ctx.opEnv.exprFns env parBox = .ok eParBox →
                    ∀ c : Coord, MathBuf.CoordInOptBox eParBox c →
                      i ≤ c.getD d 0 → c.getD d 0 ≤ i + step - 1 → curDone o.buffer c) →
            EvalLoopIters ctx.rtEnv env curSt sa.loopVar body3 suff (.ok st') →
            ∃ done' : DonePred,
              SimInv ctx (ctx.spec.loops.parentOf r) env live done' st' ∧
              (∀ v c, done v c → done' v c) ∧
              (∀ i ∈ iters, ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
                ∀ o ∈ f.outputs, EscapesScope ctx r o.buffer →
                  ∀ d, (o.buffer, d) ∈ ctx.ap.resolved.loopCrops r →
                    ∀ parBox eParBox, ctx.ap.scopeBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox →
                      evalPureBox ctx.opEnv.exprFns env parBox = .ok eParBox →
                      ∀ c : Coord, MathBuf.CoordInOptBox eParBox c →
                        i ≤ c.getD d 0 → c.getD d 0 ≤ i + step - 1 → done' o.buffer c) ∧
              curSt.heap.allocs.length ≤ st'.heap.allocs.length := by
          intro pref suff
          induction suff generalizing pref with
          | nil =>
            intro curDone curSt hSplit hInvC hMono hPrefDone hEvL
            cases hEvL
            rw [List.append_nil] at hSplit
            exact ⟨curDone, hInvC, hMono, hSplit ▸ hPrefDone, Nat.le_refl _⟩
          | cons i rest ih =>
            intro curDone curSt hSplit hInvC hMono hPrefDone hEvL
            cases hEvL with
            | cons_ok hIterBody hRestL =>
              have hEnt0 := EnterLoopInv.init hr1 hrLt hFind hInvC (hLCPar hr1) i hEvStpOp
              obtain ⟨envC, liveC, hEntC, hIffC⟩ :=
                loopCrops_enter_iff hFind (ctx.ap.resolved.loopCrops r) (fun _ h => h)
                  (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp) hEnt0
              have hEvBody2 := (hIffC _).mp hIterBody
              obtain ⟨envR, liveR, hEntR, hEvBody1⟩ :=
                emitLoopCrops_enter_sound hFind (loopCropNodes ctx.ap r) (fun _ h => h) hLCNNd
                  (fun n hn => by simp only [List.append_nil]; exact hLCNDisj n hn) hEntC hEvBody2
              have hAllCov :
                  (∀ v ∈ ctx.spec.outputs, (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
                    v ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ ((ctx.ap.resolved.loopCrops r).map Prod.fst ++ [])) ∧
                  (∀ b, IsInternalBuf ctx.spec b → (live b.sym).isSome = true →
                    (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
                    b.sym ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ ((ctx.ap.resolved.loopCrops r).map Prod.fst ++ [])) := by
                simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩
              obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv hAllCov
              -- Build `ScopePreDone ctx r envR curDone []` from `hPreIn`!
              have hPreR : ScopePreDone ctx r envR curDone [] := by
                have hPreC := hPreIn.mono_done hMono
                refine ⟨fun _ _ _ _ _ hM => by simp at hM, ?_⟩
                intro a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
                obtain ⟨ob, eob, hOb, hEvOb, hD⟩ := hPreC.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
                obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho
                have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
                obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete a ha bo hboM.1
                rw [hboM.2, hOb, Option.some.injEq] at hOb'; subst ob'
                have hAncPar : ctx.spec.loops.Ancestor a (ctx.spec.loops.parentOf r) :=
                  (LoopNest.Ancestor_parentOf_of_ne hne hAr).2
                have hAgA : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → envR v = env v :=
                  fun v hvA => hEntR.hAgPar v (okVarAtScope_mono hAncPar hvA)
                exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_scope hSafe hAgA).trans hEvOb, hD⟩
              obtain ⟨done1, hInvR1, hPostR1, hLen1⟩ := hBody1Sound envR liveR curDone curSt _ hInvR hLBSR hPreR hEvBody1
              have hInvPar1 := hInvR1.backToParent hEntR
              -- Update `hPrefDone` with iteration `i`!
              have hPref1 : ∀ i' ∈ pref ++ [i], ∀ f ∈ ctx.spec.funcs, ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) →
                  ∀ o ∈ f.outputs, EscapesScope ctx r o.buffer →
                    ∀ d, (o.buffer, d) ∈ ctx.ap.resolved.loopCrops r →
                      ∀ parBox eParBox, ctx.ap.scopeBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox →
                        evalPureBox ctx.opEnv.exprFns env parBox = .ok eParBox →
                        ∀ c : Coord, MathBuf.CoordInOptBox eParBox c →
                          i' ≤ c.getD d 0 → c.getD d 0 ≤ i' + step - 1 → done1 o.buffer c := by
                intro i' hi' f hf hAf o ho hEsc d hdCrop parBox eParBox hParB hEvParB c hcPar hLoI hHiI
                simp only [List.mem_append, List.mem_singleton] at hi'
                rcases hi' with hOldI | hEqI
                · exact hPostR1.1 _ _ (hPrefDone i' hOldI f hf hAf o ho hEsc d hdCrop parBox eParBox hParB hEvParB c hcPar hLoI hHiI)
                · subst i'
                  obtain ⟨curBox, eCurBox, hCurB, hEvCurB, hD1⟩ := hPostR1.2 f hf hAf o ho hEsc
                  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho
                  have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
                  obtain ⟨parBox', hParB', _, hParSafe, hParBnd⟩ := ctx.ha.scopeBounds_complete (ctx.spec.loops.parentOf r) hParLt bo hboM.1
                  rw [hboM.2, hParB, Option.some.injEq] at hParB'; subst parBox'
                  have hEvParR : evalPureBox ctx.opEnv.exprFns envR parBox = .ok eParBox :=
                    (evalPureBox_agreeOn_scope hParSafe hEntR.hAgPar).trans hEvParB
                  obtain ⟨_, hTiled, _, _, _⟩ :=
                    ctx.ha.scopeBounds_rel_parent r hr1 hrLt sa hFind bo hboM.1 parBox curBox (hboM.2.symm ▸ hParB) (hboM.2.symm ▸ hCurB)
                  obtain ⟨piv, hpiv, hCurEq⟩ := hTiled d (hboM.2.symm ▸ hdCrop)
                  obtain ⟨_, hMapE⟩ := evalPureBox_getElem?_ok hEvParR
                  obtain ⟨oiP, hGetE, hEvPiv⟩ := hMapE d piv hpiv
                  have hNotInO : bo.sym ∉ ctx.spec.inputs := fun hin =>
                    let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bo.sym hin
                    hNoP f hf o ho hboM.2.symm
                  have hPivBnd := List.all_eq_true.mp (hParBnd hNotInO) piv (List.mem_of_getElem? hpiv)
                  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hPivBnd
                  obtain ⟨⟨eL, hL⟩, ⟨eH, hH⟩⟩ := hPivBnd
                  have ⟨pLo, pHi, hOiEq⟩ : ∃ pLo pHi, oiP = (some pLo, some pHi) := by
                    unfold evalPureInterval at hEvPiv; rw [hL, hH] at hEvPiv
                    cases h1 : evalPureInt ctx.opEnv.exprFns envR eL with | error _ => simp [h1, Except.map, bind, Except.bind] at hEvPiv | ok lo =>
                    cases h2 : evalPureInt ctx.opEnv.exprFns envR eH with | error _ => simp [h1, h2, Except.map, bind, Except.bind] at hEvPiv | ok hi =>
                    simp only [h1, h2, Except.map, bind, Except.bind, Except.ok.injEq] at hEvPiv
                    exact ⟨lo, hi, hEvPiv.symm⟩
                  subst oiP
                  have hLVR : envR sa.loopVar = some (.int i) := hLvEq.symm ▸ hEntR.hLV
                  have hStpR : evalPureInt ctx.opEnv.exprFns envR sa.step = .ok step := hEntR.hStep sa hFind
                  have hTileSafe : IntervalSafe (fun _ => True) tile := by
                    have hStP := exprSafe_mono (fun _ _ => trivial) hStSafe
                    exact ⟨fun e he => by simp [tile] at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
                           fun e he => by simp [tile] at he; subst he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStP.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hStP.2.1], fun _ _ => trivial⟩⟩
                  have hEvTile := (evalTileInterval_ok (td := fun _ => true) (st := curSt) hStSafe.1 hLVR hStpR).2
                  obtain ⟨hEvSet, hIffCur⟩ := evalPureBox_set_intersect hEvParR hpiv hGetE hTileSafe hEvTile
                  rw [← hCurEq, hEvCurB, Except.ok.injEq] at hEvSet
                  exact hD1 c (hEvSet ▸ (hIffCur c).mpr ⟨hcPar, hLoI, hHiI⟩)
              obtain ⟨done', hInv', hMono', hAll', hLen'⟩ :=
                ih (pref ++ [i]) done1 _ (by rw [hSplit]; simp) hInvPar1
                  (fun v c h => hPostR1.1 v c (hMono v c h)) hPref1 hRestL
              exact ⟨done', hInv', hMono', hAll', Nat.le_trans hLen1 hLen'⟩
        obtain ⟨done', hInv', hMono', hAll', hLen'⟩ :=
          hIterSound [] iters done st rfl hInvIn (fun _ _ h => h) (fun _ h => by simp at h) hLoopIters
        refine ⟨done', hInv', ⟨hMono', ?_⟩, hLen'⟩
        intro f hf hAf o ho hEsc
        obtain ⟨hStPar, d, hdCrop⟩ := hv.escaping_tiled r hr1 hrLt f hf hAf o ho hEsc
        obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho
        have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
        have hProdO : ctx.spec.findProducer? o.buffer = some f :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, rfl⟩
        have hAncParF : ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf r) (ctx.ap.resolved.computeAt f.id) :=
          LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAf
        -- Obtain `parBox, eParBox` from `hInvIn` (external output vs internal buffer).
        obtain ⟨parBox, eParBox, hParB, hEvParB⟩ :
            ∃ parBox eParBox, ctx.ap.scopeBoundsAt (ctx.spec.loops.parentOf r) o.buffer = some parBox ∧
              evalPureBox ctx.opEnv.exprFns env parBox = .ok eParBox := by
          by_cases hOutO : o.buffer ∈ ctx.spec.outputs
          · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOutO
            have hjB : j < ctx.outBufs.length := by have := ctx.hExt.2.2.1; omega
            obtain ⟨_, _, _, _, _, _, _, _, _, hDom, _⟩ :=
              hInvIn.hExtOut j o.buffer ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
            obtain ⟨parBox, eParBox, hParB, hEvParB, _⟩ := hDom ⟨f, hProdO, hAncParF⟩
            exact ⟨parBox, eParBox, hParB, hEvParB⟩
          · have hNotInO : bo.sym ∉ ctx.spec.inputs := fun hin =>
              let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bo.sym hin
              hNoP f hf o ho hboM.2.symm
            have hNotConstO : bo.constant.isNone = true := by
              cases hcb : bo.constant with | none => rfl | some _ =>
              exact absurd hboM.2.symm ((hv.buffers_disjoint_args_lets bo hboM.1).2.2 (by simp [hcb]) f hf o ho)
            have hIntO : IsInternalBuf ctx.spec bo :=
              ⟨hboM.1, hNotInO, hboM.2.symm ▸ hOutO, hNotConstO, by simp [hboM.2, hProdO]⟩
            have hLvSome := hLCPar hr1 bo hIntO (hboM.2.symm ▸ hStPar)
            cases hLv : live bo.sym with
            | none => simp [hLv] at hLvSome
            | some info =>
              have hLP := hInvIn.hLiveProps bo info (hboM.2 ▸ hfbo) hLv
              obtain ⟨parBox, eParBox, hParB, hEvParB, _⟩ :=
                hLP.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 ⟨f, hboM.2.symm ▸ hProdO, hAncParF⟩
              exact ⟨parBox, eParBox, hboM.2 ▸ hParB, hEvParB⟩
        refine ⟨parBox, eParBox, hParB, hEvParB, fun c hcPar => ?_⟩
        obtain ⟨_, _, _, _, hDimLt, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 o.buffer d hdCrop
        obtain ⟨parBox', hParB', hParLen, _, _⟩ := ctx.ha.scopeBounds_complete (ctx.spec.loops.parentOf r) hParLt bo hboM.1
        rw [hboM.2, hParB, Option.some.injEq] at hParB'; subst parBox'
        have hdLtP : d < parBox.length := by
          obtain ⟨_, b2, _, hfb2, hDimLt2, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 o.buffer d hdCrop
          have hEqB : bo = b2 := Option.some.inj (hfbo.symm.trans hfb2)
          rw [hParLen, hEqB]; exact hDimLt2
        have hpiv : parBox[d]? = some parBox[d] := List.getElem?_eq_getElem hdLtP
        obtain ⟨pLo, pHi, hEvPiv, hSubLB⟩ :=
          ctx.ha.loopBounds_covers_crops r hr1 hrLt sa hFind o.buffer d hdCrop parBox parBox[d] hParB hpiv
            ctx.opEnv.exprFns env iv.min iv.max (ctx.hRef.exprFns_eq ▸ hEvLBPure)
        obtain ⟨oiP, hGetE, hEvPiv2⟩ := (evalPureBox_getElem?_ok hEvParB).2 d parBox[d] hpiv
        rw [hEvPiv, Except.ok.injEq] at hEvPiv2; subst oiP
        have hInPiv : OptIntervalContains (some pLo, some pHi) (c.getD d 0) :=
          hcPar d (some pLo) (some pHi) hGetE
        have hInLB := optIntervalSubset_contains hSubLB hInPiv
        have hCont : iv.Contains (c.getD d 0) := ⟨hInLB.1 iv.min rfl, hInLB.2 iv.max rfl⟩
        obtain ⟨iters', hIters', i, hiMem, hLoI, hHiI⟩ := loopIters_covers_interval hStepPos hCont
        rw [hIters, Option.some.injEq] at hIters'; subst iters'
        exact hAll' i hiMem f hf hAf o ho hEsc d hdCrop parBox eParBox hParB hEvParB c hcPar hLoI hHiI

/-- Corollary of `makeLoop_sound`: soundness of the inner `body1` (scope-owned allocs + items)
    at scope `r`, used by `makeLoop_complete` to advance `SimInv` across loop iterations. -/
theorem makeLoop_body1_sound {ctx : SimCtx} (fuel : Nat) (r : LoopRef)
    {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState}
    (hrLt : r < ctx.spec.loops.size)
    (hFuel : ctx.spec.loops.size - r < fuel + 1)
    (hInv : SimInv ctx r env live done st)
    (hLBS : LiveBeforeScope ctx r live)
    (hPre : ScopePreDone ctx r env done [])
    (hEv : EvalStmt ctx.rtEnv env st
      ((scopeOwnedNodes ctx.ap r).foldr emitBufferDecl
        (Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map fun item =>
          match item with
          | .directFunc fid => match ctx.ap.findSanFunc? fid with | some sf => emitFunc ctx.ap sf | none => .nop
          | .childLoop childRef => makeLoop ctx.ap fuel childRef)))
      (.ok st')) :
    ∃ done' : DonePred,
      SimInv ctx r env live done' st' ∧
      ScopePostDone ctx r env done done' ∧
      st.heap.allocs.length ≤ st'.heap.allocs.length := by
  have hv := ctx.ha.resolved_valid
  let itemFn : ScopeItem → Stmt := fun item =>
    match item with
    | .directFunc fid => match ctx.ap.findSanFunc? fid with | some sf => emitFunc ctx.ap sf | none => .nop
    | .childLoop childRef => makeLoop ctx.ap fuel childRef
  obtain ⟨hOwnedNd, hOwnedCov⟩ := scopeOwnedNodes_props (ctx := ctx) (r := r)
  have hNoneOwned : ∀ n ∈ scopeOwnedNodes ctx.ap r, live n.sym = none := by
    intro n hn
    obtain ⟨_, _, hbSym, hStEq, _⟩ := mem_scopeOwnedNodes_props hrLt hn
    exact hbSym ▸ hLBS.2 n.expr (hbSym ▸ hStEq)
  apply scopeOwnedNodes_sound (scopeOwnedNodes ctx.ap r) (fun _ h => h) hOwnedNd hNoneOwned hInv hPre _ hEv
  intro env_f live_f done_in st_in st_out hInvF hPreF _ hLvOut hLvIn _ _ hEvItems
  have hLCF : LiveComplete ctx r live_f := by
    intro b hInt hStAnc
    by_cases hStEq : ctx.ap.resolved.storeAt b.sym = r
    · obtain ⟨n, hn, hnSym⟩ := hOwnedCov b hInt hStEq
      exact hnSym ▸ hLvIn n hn
    · have hNotOwned : b.sym ∉ (scopeOwnedNodes ctx.ap r).map (·.sym) := by
        intro hm
        obtain ⟨n, hn, hnSym⟩ := List.mem_map.mp hm
        exact hStEq (hnSym ▸ (mem_scopeOwnedNodes_props hrLt hn).2.2.2.1)
      rw [hLvOut b.sym hNotOwned]
      exact hLBS.1 b hInt hStEq hStAnc
  rw [evalStmt_mkBlock_iff] at hEvItems
  suffices ∀ (pref suff : List ScopeItem) (curDone : DonePred) (curSt : RuntimeState),
      ctx.ap.resolved.scopeItems r = pref ++ suff →
      SimInv ctx r env_f live_f curDone curSt →
      ScopePreDone ctx r env_f curDone pref →
      (∀ v c, done_in v c → curDone v c) →
      EvalStmts ctx.rtEnv env_f curSt (suff.map itemFn) (.ok st_out) →
      ∃ done_out,
        SimInv ctx r env_f live_f done_out st_out ∧
        ScopePostDone ctx r env_f done_in done_out ∧
        curSt.heap.allocs.length ≤ st_out.heap.allocs.length by
    exact this [] (ctx.ap.resolved.scopeItems r) done_in st_in rfl hInvF hPreF (fun _ _ h => h) hEvItems
  intro pref suff
  induction suff generalizing pref with
  | nil =>
    intro curDone curSt hSplit hInvC hPreC hMono hEvS
    cases hEvS
    rw [List.append_nil] at hSplit
    exact ⟨curDone, hInvC, (hSplit ▸ hPreC).to_scopePostDone hrLt hMono, Nat.le_refl _⟩
  | cons it rest ih =>
    intro curDone curSt hSplit hInvC hPreC hMono hEvS
    cases hEvS with
    | cons_ok hIt hRest =>
      have hItMem : it ∈ ctx.ap.resolved.scopeItems r := by rw [hSplit]; simp
      have hItSnd := hv.scopeItems_sound r hrLt it hItMem
      cases it with
      | directFunc fid =>
        obtain ⟨⟨f, hfMem, rfl⟩, hCompF⟩ := hItSnd
        obtain ⟨sf, hFindSf, hOrigEq⟩ := ctx.ha.sanFuncs_complete f hfMem
        have hsfMem : sf ∈ ctx.ap.sanFuncs := List.mem_of_find?_eq_some hFindSf
        dsimp only [itemFn] at hIt
        rw [hFindSf] at hIt
        have hPreF' : PreFuncInputsDone ctx r env_f curDone sf.orig :=
          hOrigEq.symm ▸ hPreC.to_preFuncInputsDone hrLt hfMem hSplit
        obtain ⟨done1, hInv1, hPost1, hLen1⟩ :=
          emitFunc_sound hInvC hLCF hsfMem (hOrigEq.symm ▸ hCompF) hPreF' hIt
        have hPre1 := hPreC.step_directFunc hfMem (hOrigEq ▸ hPost1)
        obtain ⟨done_out, hInvO, hPostO, hLenO⟩ :=
          ih (pref ++ [.directFunc f.id]) done1 _ (by rw [hSplit]; simp) hInv1 hPre1
            (fun v c h => hPost1.1 v c (hMono v c h)) hRest
        exact ⟨done_out, hInvO, hPostO, Nat.le_trans hLen1 hLenO⟩
      | childLoop c =>
        obtain ⟨hc1, hcLt, hParC⟩ := hItSnd
        dsimp only [itemFn] at hIt
        have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
        have hFuelC : ctx.spec.loops.size - c < fuel :=
          Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
        have hPreC' : ScopePreDone ctx c env_f curDone [] :=
          hPreC.to_childLoop hrLt hc1 hcLt hParC hSplit (fun _ _ => rfl)
        obtain ⟨done1, hInv1, hPost1, hLen1⟩ :=
          makeLoop_sound fuel c hcLt hFuelC (hParC.symm ▸ hInvC)
            (fun hc0 => absurd hc0 (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCF) hPreC' hIt
        rw [hParC] at hInv1 hPost1
        have hPre1 := hPreC.step_childLoop hPost1
        obtain ⟨done_out, hInvO, hPostO, hLenO⟩ :=
          ih (pref ++ [.childLoop c]) done1 _ (by rw [hSplit]; simp) hInv1 hPre1
            (fun v c h => hPost1.1 v c (hMono v c h)) hRest
        exact ⟨done_out, hInvO, hPostO, Nat.le_trans hLen1 hLenO⟩

/-- **Main Scope Recursion Completeness (`makeLoop_complete`)**:
    under `CompleteCtx`, `makeLoop ap fuel r` always evaluates cleanly to `.ok st'`. -/
theorem makeLoop_complete {ctx : SimCtx} (cctx : CompleteCtx ctx) :
    ∀ (fuel : Nat) (r : LoopRef) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      r < ctx.spec.loops.size →
      ctx.spec.loops.size - r < fuel →
      SimInv ctx (ctx.spec.loops.parentOf r) env live done st →
      (r = 0 → LiveBeforeScope ctx 0 live) →
      (1 ≤ r → LiveComplete ctx (ctx.spec.loops.parentOf r) live) →
      ScopePreDone ctx r env done [] →
      ∃ st' : RuntimeState, EvalStmt ctx.rtEnv env st (makeLoop ctx.ap fuel r) (.ok st')
  | 0, r, _, _, _, _, _, hFuel, _, _, _, _ => by omega
  | fuel + 1, r, env, live, done, st, hrLt, hFuel, hInvIn, hLBS0, hLCPar, hPreIn => by
    have hv := ctx.ha.resolved_valid
    let itemFn : ScopeItem → Stmt := fun item =>
      match item with
      | .directFunc fid => match ctx.ap.findSanFunc? fid with | some sf => emitFunc ctx.ap sf | none => .nop
      | .childLoop childRef => makeLoop ctx.ap fuel childRef
    have hBody1Complete : ∀ (env_r : Env) (live_r : LiveMap) (done_r : DonePred) (st_r : RuntimeState),
        SimInv ctx r env_r live_r done_r st_r →
        LiveBeforeScope ctx r live_r →
        ScopePreDone ctx r env_r done_r [] →
        ∃ st_o : RuntimeState,
          EvalStmt ctx.rtEnv env_r st_r
            ((scopeOwnedNodes ctx.ap r).foldr emitBufferDecl (Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map itemFn)))
            (.ok st_o) := by
      intro env_r live_r done_r st_r hInvR hLBSR hPreR
      obtain ⟨hOwnedNd, hOwnedCov⟩ := scopeOwnedNodes_props (ctx := ctx) (r := r)
      have hNoneOwned : ∀ n ∈ scopeOwnedNodes ctx.ap r, live_r n.sym = none := by
        intro n hn
        obtain ⟨_, _, hbSym, hStEq, _⟩ := mem_scopeOwnedNodes_props hrLt hn
        exact hbSym ▸ hLBSR.2 n.expr (hbSym ▸ hStEq)
      apply scopeOwnedNodes_complete cctx (scopeOwnedNodes ctx.ap r) (fun _ h => h) hOwnedNd hNoneOwned hInvR hPreR
      intro env_f live_f done_in st_in hInvF hPreF _ hLvOut hLvIn _ _
      have hLCF : LiveComplete ctx r live_f := by
        intro b hInt hStAnc
        by_cases hStEq : ctx.ap.resolved.storeAt b.sym = r
        · obtain ⟨n, hn, hnSym⟩ := hOwnedCov b hInt hStEq
          exact hnSym ▸ hLvIn n hn
        · have hNotOwned : b.sym ∉ (scopeOwnedNodes ctx.ap r).map (·.sym) := by
            intro hm
            obtain ⟨n, hn, hnSym⟩ := List.mem_map.mp hm
            exact hStEq (hnSym ▸ (mem_scopeOwnedNodes_props hrLt hn).2.2.2.1)
          rw [hLvOut b.sym hNotOwned]
          exact hLBSR.1 b hInt hStEq hStAnc
      suffices ∀ (pref suff : List ScopeItem) (curDone : DonePred) (curSt : RuntimeState),
          ctx.ap.resolved.scopeItems r = pref ++ suff →
          SimInv ctx r env_f live_f curDone curSt →
          ScopePreDone ctx r env_f curDone pref →
          ∃ st_out : RuntimeState, EvalStmts ctx.rtEnv env_f curSt (suff.map itemFn) (.ok st_out) by
        obtain ⟨st_out, hEvS⟩ := this [] (ctx.ap.resolved.scopeItems r) done_in st_in rfl hInvF hPreF
        exact ⟨st_out, (evalStmt_mkBlock_iff ..).mpr hEvS⟩
      intro pref suff
      induction suff generalizing pref with
      | nil =>
        intro _ curSt _ _ _
        exact ⟨curSt, EvalStmts.nil _ _⟩
      | cons it rest ih =>
        intro curDone curSt hSplit hInvC hPreC
        have hItMem : it ∈ ctx.ap.resolved.scopeItems r := by rw [hSplit]; simp
        have hItSnd := hv.scopeItems_sound r hrLt it hItMem
        cases it with
        | directFunc fid =>
          obtain ⟨⟨f, hfMem, rfl⟩, hCompF⟩ := hItSnd
          obtain ⟨sf, hFindSf, hOrigEq⟩ := ctx.ha.sanFuncs_complete f hfMem
          have hsfMem : sf ∈ ctx.ap.sanFuncs := List.mem_of_find?_eq_some hFindSf
          have hPreF' : PreFuncInputsDone ctx r env_f curDone sf.orig :=
            hOrigEq.symm ▸ hPreC.to_preFuncInputsDone hrLt hfMem hSplit
          obtain ⟨st1, hEv1⟩ := emitFunc_complete cctx hInvC hLCF hsfMem (hOrigEq.symm ▸ hCompF) hPreF'
          obtain ⟨done1, hInv1, hPost1, _⟩ := emitFunc_sound hInvC hLCF hsfMem (hOrigEq.symm ▸ hCompF) hPreF' hEv1
          have hPre1 := hPreC.step_directFunc hfMem (hOrigEq ▸ hPost1)
          obtain ⟨st_out, hEvRest⟩ := ih (pref ++ [.directFunc f.id]) done1 st1 (by rw [hSplit]; simp) hInv1 hPre1
          exact ⟨st_out, EvalStmts.cons_ok (by dsimp only [itemFn]; rw [hFindSf]; exact hEv1) hEvRest⟩
        | childLoop c =>
          obtain ⟨hc1, hcLt, hParC⟩ := hItSnd
          have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
          have hFuelC : ctx.spec.loops.size - c < fuel :=
            Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
          have hPreC' : ScopePreDone ctx c env_f curDone [] :=
            hPreC.to_childLoop hrLt hc1 hcLt hParC hSplit (fun _ _ => rfl)
          obtain ⟨st1, hEv1⟩ := makeLoop_complete cctx fuel c hcLt hFuelC (hParC.symm ▸ hInvC)
            (fun hc0 => absurd hc0 (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCF) hPreC'
          obtain ⟨done1, hInv1, hPost1, _⟩ := makeLoop_sound fuel c hcLt hFuelC (hParC.symm ▸ hInvC)
            (fun hc0 => absurd hc0 (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCF) hPreC' hEv1
          rw [hParC] at hInv1 hPost1
          have hPre1 := hPreC.step_childLoop hPost1
          obtain ⟨st_out, hEvRest⟩ := ih (pref ++ [.childLoop c]) done1 st1 (by rw [hSplit]; simp) hInv1 hPre1
          exact ⟨st_out, EvalStmts.cons_ok hEv1 hEvRest⟩
    -- Dispatch `r = 0` vs `r ≥ 1`!
    by_cases hr0 : r = 0
    · subst hr0
      simp only [makeLoop, beq_self_eq_true, ↓reduceIte]
      exact hBody1Complete env live done st hInvIn (hLBS0 rfl) hPreIn
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      have hne0 : (r == 0) = false := beq_false_of_ne hr0
      obtain ⟨sa, node, hFind, hGetNode, _, hLvEq, hStSafe, hMwSafe, hLBSafe, _, hEvEq⟩ :=
        ctx.ha.scopes_complete r hr1 hrLt
      simp only [makeLoop, hne0, Bool.false_eq_true, ↓reduceIte, hFind]
      set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
      set body1 := (scopeOwnedNodes ctx.ap r).foldr emitBufferDecl (Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map itemFn))
      set body2 := emitLoopCrops ctx.ap r body1
      set body3 := (ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc => .cropDim buf buf dim tile acc) body2
      set loopStmt : Stmt := .loop sa.loopVar sa.maxWorkers sa.loopBounds (some sa.step) body3
      -- Evaluate `sa.step > 0`, `sa.maxWorkers`, and `sa.loopBounds`!
      rw [loopNest_get?_eq hr1] at hGetNode
      obtain ⟨⟨step, hEvStpRoot, hStepPos⟩, ⟨mw, hEvMwRoot⟩⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hGetNode)
      obtain ⟨hStpEq, hMwEq⟩ := hEvEq ctx.hSan
      have hEvStp : evalPureInt ctx.opEnv.exprFns env sa.step = .ok step :=
        (evalPureInt_agreeOn_scope hStSafe hInvIn.hAg0).trans (hStpEq.trans hEvStpRoot)
      have hEvMw : evalPureInt ctx.opEnv.exprFns env sa.maxWorkers = .ok mw :=
        (evalPureInt_agreeOn_scope hMwSafe hInvIn.hAg0).trans (hMwEq.trans hEvMwRoot)
      obtain ⟨lbLo, lbHi, hEvLB⟩ := cctx.evalLoopBounds_ok hr1 hrLt hFind hInvIn
      have hEvMwSt : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) env st sa.maxWorkers = .ok (mw, st) := by
        rw [ctx.hRef.exprFns_eq]
        exact (evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hMwSafe.1).mpr ⟨hEvMw, rfl⟩
      have hEvLBSt : evalIntervalExpr ctx.rtEnv.exprFns (fun _ => true) env st sa.loopBounds = .ok (⟨lbLo, lbHi⟩, st) := by
        rw [ctx.hRef.exprFns_eq]
        exact (evalIntervalExpr_of_pure_ok_iff (intervalSafe_true_of_scope hLBSafe)).mpr ⟨hEvLB, rfl⟩
      have hEvStpSt : evalOptIntExpr ctx.rtEnv.exprFns (fun _ => true) env st (some sa.step) 1 = .ok (step, st) := by
        rw [ctx.hRef.exprFns_eq]
        exact (evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hStSafe.1).mpr ⟨hEvStp, rfl⟩
      obtain ⟨iters, hIters, _⟩ := mem_loopIters_pos (iv := ⟨lbLo, lbHi⟩) hStepPos 0
      obtain ⟨hLCNNd, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInvIn
      -- Execute all iterations in `iters`!
      have hExecIters : ∀ (suff : List Int) (curDone : DonePred) (curSt : RuntimeState),
          SimInv ctx (ctx.spec.loops.parentOf r) env live curDone curSt →
          (∀ v c, done v c → curDone v c) →
          ∃ st' : RuntimeState, EvalLoopIters ctx.rtEnv env curSt sa.loopVar body3 suff (.ok st') := by
        intro suff
        induction suff with
        | nil => intro _ curSt _ _; exact ⟨curSt, EvalLoopIters.nil ..⟩
        | cons i rest ih =>
          intro curDone curSt hInvC hMono
          have hEnt0 := EnterLoopInv.init hr1 hrLt hFind hInvC (hLCPar hr1) i hEvStp
          obtain ⟨envC, liveC, hEntC, hIffC⟩ :=
            loopCrops_enter_iff hFind (ctx.ap.resolved.loopCrops r) (fun _ h => h)
              (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp) hEnt0
          obtain ⟨envR, liveR, hEntR, hLiftR⟩ :=
            emitLoopCrops_enter_complete cctx hFind (loopCropNodes ctx.ap r) (fun _ h => h) hLCNNd
              (fun n hn => by simp only [List.append_nil]; exact hLCNDisj n hn) hEntC
          have hAllCov :
              (∀ v ∈ ctx.spec.outputs, (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
                v ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ ((ctx.ap.resolved.loopCrops r).map Prod.fst ++ [])) ∧
              (∀ b, IsInternalBuf ctx.spec b → (live b.sym).isSome = true →
                (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
                b.sym ∈ (loopCropNodes ctx.ap r).map (·.sym) ++ ((ctx.ap.resolved.loopCrops r).map Prod.fst ++ [])) := by
            simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩
          obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv hAllCov
          have hPreR : ScopePreDone ctx r envR curDone [] := by
            have hPreC := hPreIn.mono_done hMono
            refine ⟨fun _ _ _ _ _ hM => by simp at hM, ?_⟩
            intro a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
            obtain ⟨ob, eob, hOb, hEvOb, hD⟩ := hPreC.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hE
            obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho
            have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
            obtain ⟨ob', hOb', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete a ha bo hboM.1
            rw [hboM.2, hOb, Option.some.injEq] at hOb'; subst ob'
            have hAncPar : ctx.spec.loops.Ancestor a (ctx.spec.loops.parentOf r) :=
              (LoopNest.Ancestor_parentOf_of_ne hne hAr).2
            have hAgA : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer a v → envR v = env v :=
              fun v hvA => hEntR.hAgPar v (okVarAtScope_mono hAncPar hvA)
            exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_scope hSafe hAgA).trans hEvOb, hD⟩
          obtain ⟨st1, hEvBody1⟩ := hBody1Complete envR liveR curDone curSt hInvR hLBSR hPreR
          have hEvBody2 := hLiftR (.ok st1) hEvBody1
          have hEvBody3 := (hIffC (.ok st1)).mpr hEvBody2
          obtain ⟨done1, hInvR1, hPostR1, _⟩ := makeLoop_body1_sound fuel r hrLt hFuel hInvR hLBSR hPreR hEvBody1
          have hInvPar1 := hInvR1.backToParent hEntR
          obtain ⟨st', hRest⟩ := ih done1 st1 hInvPar1 (fun v c h => hPostR1.1 v c (hMono v c h))
          exact ⟨st', EvalLoopIters.cons_ok hEvBody3 hRest⟩
      obtain ⟨st', hEvIters⟩ := hExecIters iters done st hInvIn (fun _ _ h => h)
      have hEvLoop : EvalStmt ctx.rtEnv env st loopStmt (.ok st') :=
        EvalStmt.loop hEvMwSt hEvLBSt hEvStpSt hIters hEvIters
      by_cases hStat : isStaticPosConst sa.step = true
      · simp only [hStat, ↓reduceIte]
        exact ⟨st', hEvLoop⟩
      · simp only [hStat, Bool.false_eq_true, ↓reduceIte]
        refine ⟨st', (evalStmt_mkBlock_ok_snoc_iff (xs := [.check (.lt (.const 0) sa.step)]) (body := loopStmt)).mpr ⟨st, ?_, hEvLoop⟩⟩
        rw [evalStmts_singleton_iff]
        have hPureC : isPureExpr (.lt (.const 0) sa.step) = true := by simp [Expr.lt, isPureExpr, hStSafe.1]
        have hC0 : evalPureInt ctx.opEnv.exprFns env (.const 0) = .ok 0 := by
          simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
        have hLtEv := evalPureInt_binOp (op := .lt) (fnEnv := ctx.opEnv.exprFns) (ρ := env) hStSafe.1 hC0 hEvStp
        have hEqV : evalPureExpr ctx.opEnv.exprFns env (.lt (.const 0) sa.step) = .ok (.int (ofBool (decide (0 < step)))) := by
          unfold evalPureInt at hLtEv
          cases hE : evalPureExpr ctx.opEnv.exprFns env (.binOp .lt (.const 0) sa.step) with
          | error _ => simp [hE, bind, Except.bind] at hLtEv
          | ok rv => cases rv with
            | int n =>
              simp only [hE, bind, Except.bind, Except.ok.injEq] at hLtEv
              simp only [Expr.lt, hE, Except.ok.injEq, RuntimeVal.int.injEq]
              simpa [evalIntBinOp] using hLtEv
            | buf _ | ptr _ | task _ => simp [hE, bind, Except.bind] at hLtEv
        have hEvC : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st (.lt (.const 0) sa.step) =
            .ok (.int (ofBool (decide (0 < step))), st) := by
          rw [ctx.hRef.exprFns_eq]
          exact (evalExpr_of_pure_ok_iff hPureC).mpr ⟨hEqV, rfl⟩
        exact EvalStmt.check_pass hEvC (by simp [evalExpr_ofBool_truthy, hStepPos])

/-! ### Section 6: Top-Level `emitPipeline` / `buildPipeline` Soundness & Completeness -/

/-- `analyzePipeline spec sched = .ok ap` preserves `ap.resolved = sched`. -/
theorem analyzePipeline_resolved_eq {spec : PipelineSpec} {sched : ResolvedSchedule}
    {ap : AnalyzedPipeline} (h : analyzePipeline spec sched = .ok ap) :
    ap.resolved = sched := by
  unfold analyzePipeline at h
  simp only [bind, Except.bind] at h
  cases h1 : sanitizeExtOutputBoxes spec (Sanitizer.init (spec.inputs ++ spec.outputs) sched.nextVarId) spec.outputs with
  | error _ => simp [h1] at h
  | ok p1 =>
    rcases p1 with ⟨extOutBoxes, san1⟩; simp only [h1] at h
    cases h2 : sanitizeFuncs spec san1 spec.funcs with
    | error _ => simp [h2] at h
    | ok p2 =>
      rcases p2 with ⟨rawSanFuncs, sanCur⟩; simp only [h2] at h
      cases h3 : sanitizeLoopNodes sanCur spec.loops.loops with
      | error _ => simp [h3] at h
      | ok p3 =>
        rcases p3 with ⟨sanLoops, san2⟩; simp only [h3] at h
        cases h4 : sanitizeInternalElemSizes spec san2 spec.buffers with
        | error _ => simp [h4] at h
        | ok p4 =>
          rcases p4 with ⟨intElemSizes, san3⟩; simp only [h4] at h
          split at h
          · cases h
          · split at h
            · cases h
            · split at h
              · cases h
              · split at h
                · cases h
                · split at h
                  · cases h
                  · cases h; rfl

/-- Generic lookup lemma for `List.zip` buffer bindings with `Nodup` keys. -/
private theorem foldl_set_buf_lookup {vs : List Var} {bs : List BufferVal} {e0 : Env}
    (hnd : vs.Nodup) (hlen : bs.length = vs.length)
    {k : Nat} {v : Var} {bv : BufferVal}
    (hvk : vs[k]? = some v) (hbk : bs[k]? = some bv) :
    ((vs.zip bs).foldl (fun e (w, b) => e.set w (.buf b)) e0) v = some (.buf bv) := by
  induction vs generalizing bs e0 k with
  | nil => simp at hvk
  | cons w wr ih =>
    cases bs with
    | nil => simp at hlen
    | cons b0 br =>
      obtain ⟨hwNot, hndR⟩ := List.nodup_cons.mp hnd
      simp only [List.zip_cons_cons, List.foldl_cons]
      cases k with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hvk hbk
        subst v; subst bv
        have hPres : ∀ (ps : List (Var × BufferVal)) (e : Env),
            (∀ p ∈ ps, p.1 ≠ w) →
            (ps.foldl (fun e (x, y) => e.set x (.buf y)) e) w = e w := by
          intro ps; induction ps with
          | nil => intro _ _; rfl
          | cons p pr ihp =>
            rcases p with ⟨x, y⟩
            intro e hne
            rw [List.foldl_cons, ihp _ (fun q hq => hne q (List.mem_cons_of_mem _ hq))]
            exact Env.set_ne e _ (hne (x, y) List.mem_cons_self).symm
        rw [hPres (wr.zip br) _ (fun p hp heq => hwNot (heq ▸ (List.of_mem_zip hp).1))]
        simp [Env.set]
      | succ k' =>
        simp only [List.getElem?_cons_succ] at hvk hbk
        exact ih hndR (by simpa using hlen) hvk hbk

private theorem foldl_set_buf_preserves {vs : List Var} {bs : List BufferVal} {e0 : Env} {v : Var}
    (hnot : v ∉ vs) :
    ((vs.zip bs).foldl (fun e (w, b) => e.set w (.buf b)) e0) v = e0 v := by
  have hPres : ∀ (ps : List (Var × BufferVal)) (e : Env),
      (∀ p ∈ ps, p.1 ≠ v) →
      (ps.foldl (fun e (x, y) => e.set x (.buf y)) e) v = e v := by
    intro ps; induction ps with
    | nil => intro _ _; rfl
    | cons p pr ihp =>
      rcases p with ⟨x, y⟩
      intro e hne
      rw [List.foldl_cons, ihp _ (fun q hq => hne q (List.mem_cons_of_mem _ hq))]
      exact Env.set_ne e _ (hne (x, y) List.mem_cons_self).symm
  exact hPres (vs.zip bs) e0 (fun p hp heq => hnot (heq ▸ (List.of_mem_zip hp).1))

/-- External buffer lookups in `setupPipelineEnv` (which equals the pre-`lets` env of `buildSpecEnv`). -/
theorem setupPipelineEnv_lookupBuf_in_out {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {argVals : List Int} {inBufs outBufs : List BufferVal}
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length) :
    let setupEnv := setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs
    (∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → setupEnv.lookupBuf v = some ib) ∧
    (∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → setupEnv.lookupBuf v = some ob) := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have hNd := hv.ext_nodup
  obtain ⟨hNdAI, hNdO, hDisjAIO⟩ := List.nodup_append.mp hNd
  obtain ⟨_, hNdI, _⟩ := List.nodup_append.mp hNdAI
  refine ⟨fun i v ib hvi hib => ?_, fun j v ob hvj hob => ?_⟩
  · have hvNotO : v ∉ spec.outputs := fun hmo =>
      hDisjAIO v (List.mem_append_right _ (List.mem_of_getElem? hvi)) v hmo rfl
    simp only [setupPipelineEnv, emitPipeline, hSpec, Env.lookupBuf]
    rw [foldl_set_buf_preserves hvNotO, foldl_set_buf_lookup hNdI hInLen hvi hib]
    rfl
  · simp only [setupPipelineEnv, emitPipeline, hSpec, Env.lookupBuf]
    rw [foldl_set_buf_lookup hNdO hOutLen hvj hob]
    rfl

/-- `buildSpecEnv` binds every external input buffer symbol `spec.inputs[i]` to `inBufs[i]`. -/
theorem buildSpecEnv_lookupBuf_in {fnEnv : PureExprEnv} {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {ρ : Env}
    (hInLen : inBufs.length = spec.inputs.length)
    (hRoot : buildSpecEnv fnEnv spec argVals inBufs outBufs = .ok ρ)
    (i : Nat) (v : Var) (ib : BufferVal)
    (hvi : spec.inputs[i]? = some v) (hib : inBufs[i]? = some ib) :
    ρ.lookupBuf v = some ib := by
  unfold buildSpecEnv at hRoot
  have hLetsPres : ∀ (ls : List (Var × Expr)) (e0 e1 : Env),
      (∀ p ∈ ls, p.1 ≠ v) →
      ls.foldlM (fun e (w, ex) => do let rv ← evalPureExpr fnEnv e ex; .ok (e.set w rv)) e0 = .ok e1 →
      e1 v = e0 v := by
    intro ls; induction ls with
    | nil => intro e0 e1 _ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
    | cons p rest ih =>
      intro e0 e1 hne h
      simp only [List.foldlM_cons, bind, Except.bind] at h
      cases he : evalPureExpr fnEnv e0 p.2 with
      | error _ => simp [he] at h
      | ok rv =>
        simp only [he] at h
        rw [ih _ e1 (fun q hq => hne q (List.mem_cons_of_mem _ hq)) h,
            Env.set_ne e0 rv (hne p List.mem_cons_self).symm]
  have hNoLet : ∀ p ∈ spec.lets, p.1 ≠ v := by
    intro p hp heq
    obtain ⟨b, hfb, _, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi)
    have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact (hv.buffers_disjoint_args_lets b hbm.1).2.1 (by rw [hbm.2, ← heq]; exact List.mem_map.mpr ⟨p, hp, rfl⟩)
  obtain ⟨hNdAI, _, hDisjAIO⟩ := List.nodup_append.mp hv.ext_nodup
  obtain ⟨_, hNdI, _⟩ := List.nodup_append.mp hNdAI
  have hvNotO : v ∉ spec.outputs := fun hmo =>
    hDisjAIO v (List.mem_append_right _ (List.mem_of_getElem? hvi)) v hmo rfl
  have hEnvEq := hLetsPres spec.lets _ ρ hNoLet hRoot
  simp only [Env.lookupBuf, hEnvEq]
  rw [foldl_set_buf_preserves hvNotO, foldl_set_buf_lookup hNdI hInLen hvi hib]
  rfl

/-- Bidirectional equivalence between `evalLetExprBindings` on pure expressions and
    `List.foldlM` with `evalPureExpr` (matching `buildSpecEnv`). -/
theorem evalLetExprBindings_pure_foldlM {fnEnv : PureExprEnv} {td : TaskId → Bool} :
    ∀ (ls : List (Var × Expr)) {env env' : Env} {st st' : RuntimeState},
      (∀ p ∈ ls, isPureExpr p.2 = true) →
      (evalLetExprBindings fnEnv td env st ls = .ok (env', st') ↔
        ls.foldlM (fun e (v, ex) => do let rv ← evalPureExpr fnEnv e ex; .ok (e.set v rv)) env = .ok env' ∧
        st' = st)
  | [], env, env', st, st', _ => by
    simp [evalLetExprBindings, pure, Except.pure, eq_comm]
  | (v, ex) :: rest, env, env', st, st', hPure => by
    have hpEx := hPure (v, ex) List.mem_cons_self
    have hpRest := fun q hq => hPure q (List.mem_cons_of_mem _ hq)
    simp only [evalLetExprBindings, List.foldlM_cons, bind, Except.bind]
    constructor
    · intro h
      cases hE : evalExpr fnEnv td env st ex with
      | error _ => simp [hE] at h
      | ok p =>
        rcases p with ⟨rv, st1⟩
        simp only [hE] at h
        obtain ⟨hPureE, hSt1⟩ := (evalExpr_of_pure_ok_iff hpEx).mp hE
        subst st1
        obtain ⟨hFold, hSt'⟩ := (evalLetExprBindings_pure_foldlM rest hpRest).mp h
        exact ⟨by simp only [hPureE]; exact hFold, hSt'⟩
    · rintro ⟨hFold, hStEq⟩
      subst st'
      cases hP : evalPureExpr fnEnv env ex with
      | error _ => simp [hP] at hFold
      | ok rv =>
        simp only [hP] at hFold
        have hE : evalExpr fnEnv td env st ex = .ok (rv, st) :=
          (evalExpr_of_pure_ok_iff hpEx).mpr ⟨hP, rfl⟩
        rw [hE]
        exact (evalLetExprBindings_pure_foldlM rest hpRest).mpr ⟨hFold, rfl⟩

/-- Layer `s7` (`defineSpecLets`): exact bidirectional bridge from `setupPipelineEnv` to `rootEnv`. -/
theorem defineSpecLets_iff {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {rootEnv : Env}
    (hRoot : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv)
    {body : Stmt} {st : RuntimeState} {out : EvalOutcome} :
    EvalStmt rtEnv (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) st
      (defineSpecLets spec body) out ↔
    EvalStmt rtEnv rootEnv st body out := by
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have hFoldRoot : spec.lets.foldlM
      (fun e (v, ex) => do let rv ← evalPureExpr opEnv.exprFns e ex; .ok (e.set v rv))
      (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) = .ok rootEnv := by
    simpa [buildSpecEnv, setupPipelineEnv, emitPipeline, hSpec] using hRoot
  unfold defineSpecLets
  cases hEmp : spec.lets.isEmpty with
  | true =>
    have hNil : spec.lets = [] := List.isEmpty_iff.mp hEmp
    simp only [hNil, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hFoldRoot
    simp only [↓reduceIte, hFoldRoot]
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hEvalLets : evalLetExprBindings rtEnv.exprFns (fun _ => true)
        (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) st spec.lets = .ok (rootEnv, st) := by
      rw [hRef.exprFns_eq]
      exact (evalLetExprBindings_pure_foldlM spec.lets hv.lets_pure).mpr ⟨hFoldRoot, rfl⟩
    constructor
    · intro h
      cases h with
      | let_stmt hEvL hBody =>
        rw [hEvalLets, Except.ok.injEq, Prod.mk.injEq] at hEvL
        rcases hEvL with ⟨rfl, rfl⟩
        simpa [applyLetEnv] using hBody
    · intro hBody
      exact EvalStmt.let_stmt hEvalLets (by simpa [applyLetEnv] using hBody)

/-- Layer `s8` soundness: structural buffer checks are pure. -/
theorem s8_checkBuffers_sound {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {s7 : Stmt} {st st' : RuntimeState}
    (hEval : EvalStmt rtEnv env st
      (if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) (.ok st')) :
    EvalStmt rtEnv env st s7 (.ok st') := by
  by_cases hNC : spec.options.noChecks = true
  · simp only [hNC, ↓reduceIte] at hEval; exact hEval
  · simp only [hNC, Bool.false_eq_true, ↓reduceIte] at hEval
    split at hEval
    · exact hEval
    · obtain ⟨st1, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
      have hPure : ∀ s ∈ (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec),
          ∃ c, s = .check c ∧ isPureExpr c = true := by
        intro s hs
        obtain ⟨v, _, hsV⟩ := List.mem_flatMap.mp hs
        exact checkBufferStmts_pure spec v s hsV
      obtain ⟨hst1, _⟩ := evalStmts_checks_sound hPure hChks
      subst st1; exact hBody

/-- Layer `s8` completeness: structural buffer checks pass under `ExternalInputsValid`. -/
theorem s8_checkBuffers_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    {s7 : Stmt}
    (hBody : EvalStmt rtEnv (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) st₀ s7 (.ok st₁)) :
    EvalStmt rtEnv (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) st₀
      (if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) (.ok st₁) := by
  have hv := ha.resolved_valid
  obtain ⟨_, hInLen, hOutLen, _, _, _, _, _, _, _, _, ρ, _, hSatIn, hSatOut⟩ := hExt
  obtain ⟨hLkIn, hLkOut⟩ := setupPipelineEnv_lookupBuf_in_out ha hInLen hOutLen
  by_cases hNC : spec.options.noChecks = true
  · simp only [hNC, ↓reduceIte]; exact hBody
  · simp only [hNC, Bool.false_eq_true, ↓reduceIte]
    split
    · exact hBody
    · apply evalStmt_mkBlock_ok_snoc_iff.mpr
      refine ⟨st₀, ?_, hBody⟩
      suffices ∀ (vs : List Var), (∀ v ∈ vs, v ∈ spec.inputs ∨ v ∈ spec.outputs) →
          EvalStmts rtEnv (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) st₀
            (vs.flatMap (checkBufferStmts spec)) (.ok st₀) from
        this (spec.inputs ++ spec.outputs) (fun v hvM => List.mem_append.mp hvM)
      intro vs hvs
      induction vs with
      | nil => exact EvalStmts.nil _ _
      | cons v rest ih =>
        rw [List.flatMap_cons]
        apply (evalStmts_append_iff ..).mpr
        refine Or.inl ⟨st₀, ?_, ih (fun w hw => hvs w (List.mem_cons_of_mem _ hw))⟩
        rcases hvs v List.mem_cons_self with hvIn | hvOut
        · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hvIn
          have hiB : i < inBufs.length := by omega
          obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hvIn
          have hvi : spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
          have hib : inBufs[i]? = some inBufs[i] := List.getElem?_eq_getElem hiB
          have hSat := hSatIn i v b inBufs[i] hvi hfb hib
          exact checkBufferStmts_complete hfb (hLkIn i v inBufs[i] hvi hib) hSat.1 hSat.2.1
        · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
          have hjB : j < outBufs.length := by omega
          obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hvOut
          have hvj : spec.outputs[j]? = some v := by rw [List.getElem?_eq_getElem hj, hgj]
          have hob : outBufs[j]? = some outBufs[j] := List.getElem?_eq_getElem hjB
          have hSat := hSatOut j v b outBufs[j] hvj hfb hob
          exact checkBufferStmts_complete hfb (hLkOut j v outBufs[j] hvj hob) hSat.1 hSat.2.1

/-- Layer `s6` soundness: external buffer constraint checks are pure. -/
theorem s6_checkConstraints_sound {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {rtEnv : RuntimeOpEnv}
    {env : Env} {s5 : Stmt} {st st' : RuntimeState}
    (hEval : EvalStmt rtEnv env st
      (if spec.options.noChecks then s5
       else
         let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
         let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
         let cs := cIn ++ cOut
         if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])) (.ok st')) :
    EvalStmt rtEnv env st s5 (.ok st') := by
  by_cases hNC : spec.options.noChecks = true
  · simp only [hNC, ↓reduceIte] at hEval; exact hEval
  · simp only [hNC, Bool.false_eq_true, ↓reduceIte] at hEval
    split at hEval
    · exact hEval
    · obtain ⟨st1, hChks, hBody⟩ := evalStmt_mkBlock_ok_snoc_iff.mp hEval
      have hPure : ∀ s ∈ (spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false) ++
          (spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true),
          ∃ c, s = .check c ∧ isPureExpr c = true := by
        intro s hs
        rcases List.mem_append.mp hs with hsIn | hsOut
        · obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hsIn
          exact checkBufferConstraintStmts_pure hv (List.mem_append_left _ hvIn) false s hsV
        · obtain ⟨v, hvOut, hsV⟩ := List.mem_flatMap.mp hsOut
          exact checkBufferConstraintStmts_pure hv (List.mem_append_right _ hvOut) true s hsV
      obtain ⟨hst1, _⟩ := evalStmts_checks_sound hPure hChks
      subst st1; exact hBody

/-- Layer `s6` completeness: external buffer constraint checks pass under `ExternalInputsValid`. -/
theorem s6_checkConstraints_complete {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {rootEnv : Env}
    {st₀ st₁ : RuntimeState}
    (hInLen : inBufs.length = spec.inputs.length)
    (hOutLen : outBufs.length = spec.outputs.length)
    (hRoot : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv)
    (hSatIn : ∀ (i : Nat) (sym : Var) (bExpr : BufferExpr) (bVal : BufferVal),
      spec.inputs[i]? = some sym → spec.findBuffer? sym = some bExpr → inBufs[i]? = some bVal →
      SatisfiesBufferConstraint opEnv.exprFns rootEnv bExpr bVal false)
    (hSatOut : ∀ (j : Nat) (sym : Var) (bExpr : BufferExpr) (bVal : BufferVal),
      spec.outputs[j]? = some sym → spec.findBuffer? sym = some bExpr → outBufs[j]? = some bVal →
      SatisfiesBufferConstraint opEnv.exprFns rootEnv bExpr bVal true)
    {s5 : Stmt}
    (hBody : EvalStmt rtEnv rootEnv st₀ s5 (.ok st₁)) :
    EvalStmt rtEnv rootEnv st₀
      (if spec.options.noChecks then s5
       else
         let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
         let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
         let cs := cIn ++ cOut
         if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])) (.ok st₁) := by
  by_cases hNC : spec.options.noChecks = true
  · simp only [hNC, ↓reduceIte]; exact hBody
  · simp only [hNC, Bool.false_eq_true, ↓reduceIte]
    split
    · exact hBody
    · apply evalStmt_mkBlock_ok_snoc_iff.mpr
      refine ⟨st₀, (evalStmts_append_iff ..).mpr (Or.inl ⟨st₀, ?_, ?_⟩), hBody⟩
      · suffices ∀ (vs : List Var), (∀ v ∈ vs, v ∈ spec.inputs) →
            EvalStmts rtEnv rootEnv st₀ (vs.flatMap fun v => checkBufferConstraintStmts spec v false) (.ok st₀) from
          this spec.inputs (fun _ h => h)
        intro vs hvs
        induction vs with
        | nil => exact EvalStmts.nil _ _
        | cons v rest ih =>
          rw [List.flatMap_cons]
          apply (evalStmts_append_iff ..).mpr
          refine Or.inl ⟨st₀, ?_, ih (fun w hw => hvs w (List.mem_cons_of_mem _ hw))⟩
          have hvIn := hvs v List.mem_cons_self
          obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hvIn
          have hiB : i < inBufs.length := by omega
          obtain ⟨b, hfb, _⟩ := hv.inputs_valid v hvIn
          have hvi : spec.inputs[i]? = some v := by rw [List.getElem?_eq_getElem hi, hgi]
          have hib : inBufs[i]? = some inBufs[i] := List.getElem?_eq_getElem hiB
          exact checkBufferConstraintStmts_complete hv (List.mem_append_left _ hvIn) hfb
            (buildSpecEnv_lookupBuf_in hv hInLen hRoot i v inBufs[i] hvi hib)
            (hRef.exprFns_eq.symm ▸ hSatIn i v b inBufs[i] hvi hfb hib)
      · suffices ∀ (vs : List Var), (∀ v ∈ vs, v ∈ spec.outputs) →
            EvalStmts rtEnv rootEnv st₀ (vs.flatMap fun v => checkBufferConstraintStmts spec v true) (.ok st₀) from
          this spec.outputs (fun _ h => h)
        intro vs hvs
        induction vs with
        | nil => exact EvalStmts.nil _ _
        | cons v rest ih =>
          rw [List.flatMap_cons]
          apply (evalStmts_append_iff ..).mpr
          refine Or.inl ⟨st₀, ?_, ih (fun w hw => hvs w (List.mem_cons_of_mem _ hw))⟩
          have hvOut := hvs v List.mem_cons_self
          obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
          have hjB : j < outBufs.length := by omega
          obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hvOut
          have hvj : spec.outputs[j]? = some v := by rw [List.getElem?_eq_getElem hj, hgj]
          have hob : outBufs[j]? = some outBufs[j] := List.getElem?_eq_getElem hjB
          exact checkBufferConstraintStmts_complete hv (List.mem_append_right _ hvOut) hfb
            (buildSpecEnv_lookupBuf_out hv hOutLen hRoot j v outBufs[j] hvj hob)
            (hRef.exprFns_eq.symm ▸ hSatOut j v b outBufs[j] hvj hfb hob)

/-- Layer `s5` soundness (`ap.sanitizer.defineReplacements`): produces `sanEnv` with
    `Sanitizer.EnvSoundAt`, preserving all vars `< initVarId` and state `st₀`. -/
theorem defineReplacements_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv : Env} {s4 : Stmt} {st₀ st₁ : RuntimeState}
    (hEval : EvalStmt rtEnv rootEnv st₀ (ap.sanitizer.defineReplacements s4) (.ok st₁)) :
    ∃ sanEnv : Env,
      ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv ∧
      (∀ v : Var, v.id < ap.sanitizer.initVarId → sanEnv v = rootEnv v) ∧
      EvalStmt rtEnv sanEnv st₀ s4 (.ok st₁) := by
  have hPureAll : isPureExprLets ap.sanitizer.replacements = true := by
    suffices ∀ l : List (Var × Expr), (∀ p ∈ l, isPureExpr p.2 = true) → isPureExprLets l = true from
      this ap.sanitizer.replacements (fun p hp => (ha.san_wf.repl_bounds p hp).2.2.1)
    intro l hl
    induction l with
    | nil => rfl
    | cons hd tl ih =>
      simp only [isPureExprLets, Bool.and_eq_true]
      exact ⟨hl hd List.mem_cons_self, ih (fun q hq => hl q (List.mem_cons_of_mem _ hq))⟩
  unfold Sanitizer.defineReplacements at hEval
  cases hEmp : ap.sanitizer.replacements.isEmpty with
  | true =>
    have hNil : ap.sanitizer.replacements = [] := List.isEmpty_iff.mp hEmp
    simp only [hEmp, ↓reduceIte] at hEval
    have hEv0 : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} ap.sanitizer.replacements = .ok (rootEnv, {}) := by
      simp [hNil, evalLetExprBindings]
    have hSan := Sanitizer.EnvSoundAt.of_eval ha.san_wf hEv0 (fun _ _ _ => rfl) (fun _ _ => rfl)
    exact ⟨rootEnv, hSan, fun _ _ => rfl, hEval⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hEval
    cases hEval with
    | let_stmt hEvLets hBody =>
      rename_i sanEnv st1
      obtain ⟨hStEq, hRootAg, _⟩ := evalSanitizerReplacements_props ha.san_wf hEvLets
      subst st1
      have hEvPure : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} ap.sanitizer.replacements = .ok (sanEnv, {}) := by
        rw [hRef.exprFns_eq] at hEvLets
        have hP := evalLetExprBindings_of_isPure opEnv.exprFns (fun _ => true) (fun _ => false) rootEnv st₀ {} ap.sanitizer.replacements hPureAll
        rw [hP] at hEvLets
        cases h0 : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} ap.sanitizer.replacements with
        | error _ => simp [h0, Except.map] at hEvLets
        | ok q =>
          rcases q with ⟨e0, s0⟩
          simp only [h0, Except.map, Except.ok.injEq, Prod.mk.injEq] at hEvLets
          obtain ⟨rfl, _⟩ := hEvLets
          have hs0 : s0 = {} := (evalSanitizerReplacements_props ha.san_wf h0).1
          subst s0; rfl
      have hSan := Sanitizer.EnvSoundAt.of_eval ha.san_wf hEvPure
        (fun v hv _ => hRootAg v hv) (fun _ _ => rfl)
      exact ⟨sanEnv, hSan, hRootAg, by simpa [applyLetEnv] using hBody⟩

/-- Layer `s5` completeness (`ap.sanitizer.defineReplacements`): unconditionally succeeds when
    all external buffers are bound in `rootEnv`. -/
theorem defineReplacements_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {rootEnv : Env} (st₀ : RuntimeState)
    (hExtBuf : ∀ v ∈ spec.inputs ++ spec.outputs, ∃ b, rootEnv.lookupBuf v = some b) :
    ∃ sanEnv : Env,
      ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv ∧
      (∀ v : Var, v.id < ap.sanitizer.initVarId → sanEnv v = rootEnv v) ∧
      ∀ {s4 : Stmt} {out : EvalOutcome},
        EvalStmt rtEnv sanEnv st₀ s4 out →
        EvalStmt rtEnv rootEnv st₀ (ap.sanitizer.defineReplacements s4) out := by
  have hPureAll : isPureExprLets ap.sanitizer.replacements = true := by
    suffices ∀ l : List (Var × Expr), (∀ p ∈ l, isPureExpr p.2 = true) → isPureExprLets l = true from
      this ap.sanitizer.replacements (fun p hp => (ha.san_wf.repl_bounds p hp).2.2.1)
    intro l hl
    induction l with
    | nil => rfl
    | cons hd tl ih =>
      simp only [isPureExprLets, Bool.and_eq_true]
      exact ⟨hl hd List.mem_cons_self, ih (fun q hq => hl q (List.mem_cons_of_mem _ hq))⟩
  obtain ⟨sanEnv, hEvLets⟩ := evalSanitizerReplacements_total (fnEnv := rtEnv.exprFns) (td := fun _ => true)
    ha.san_wf ha.san_total (by rw [ha.san_ext]; exact hExtBuf) st₀
  obtain ⟨_, hRootAg, _⟩ := evalSanitizerReplacements_props ha.san_wf hEvLets
  have hEvPure : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} ap.sanitizer.replacements = .ok (sanEnv, {}) := by
    have hEvOp : evalLetExprBindings opEnv.exprFns (fun _ => true) rootEnv st₀ ap.sanitizer.replacements = .ok (sanEnv, st₀) :=
      hRef.exprFns_eq ▸ hEvLets
    have hP := evalLetExprBindings_of_isPure opEnv.exprFns (fun _ => true) (fun _ => false) rootEnv st₀ {} ap.sanitizer.replacements hPureAll
    rw [hP] at hEvOp
    cases h0 : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} ap.sanitizer.replacements with
    | error _ => simp [h0, Except.map] at hEvOp
    | ok q =>
      rcases q with ⟨e0, s0⟩
      simp only [h0, Except.map, Except.ok.injEq, Prod.mk.injEq] at hEvOp
      obtain ⟨rfl, _⟩ := hEvOp
      have hs0 : s0 = {} := (evalSanitizerReplacements_props ha.san_wf h0).1
      subst s0; rfl
  have hSan := Sanitizer.EnvSoundAt.of_eval ha.san_wf hEvPure
    (fun v hv _ => hRootAg v hv) (fun _ _ => rfl)
  refine ⟨sanEnv, hSan, hRootAg, fun hBody => ?_⟩
  unfold Sanitizer.defineReplacements
  cases hEmp : ap.sanitizer.replacements.isEmpty with
  | true =>
    have hNil : ap.sanitizer.replacements = [] := List.isEmpty_iff.mp hEmp
    simp only [hNil, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEvLets
    obtain ⟨rfl, _⟩ := hEvLets
    simpa using hBody
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact EvalStmt.let_stmt hEvLets (by simpa [applyLetEnv] using hBody)

/-- Helper: unfolding `evalLetExprBindings` on hoisted scalar pairs `(v, .add e (.const 0))`. -/
private theorem evalHoistedScalars_sound_aux {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {fnEnv : PureExprEnv} {td : TaskId → Bool} {sanEnv : Env} :
    ∀ (ps : List (Var × Expr)) {env env' : Env} {st st' : RuntimeState},
      (∀ p ∈ ps, p ∈ ap.hoistedScalars) →
      (ps.map Prod.fst).Nodup →
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v) →
      evalLetExprBindings fnEnv td env st (ps.map fun (v, e) => (v, .add e (.const 0))) = .ok (env', st') →
      st' = st ∧
      (∀ v, v ∉ ps.map Prod.fst → env' v = env v) ∧
      (∀ p ∈ ps, ∃ val : Int, evalPureInt fnEnv sanEnv p.2 = .ok val ∧ env' p.1 = some (.int val))
  | [], env, env', st, st', _, _, _, h => by
    simp only [List.map_nil, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨rfl, fun _ _ => rfl, fun _ hm => by simp at hm⟩
  | (v, e) :: rest, env, env', st, st', hSub, hNd, hAg, h => by
    obtain ⟨hvNotR, hNdR⟩ := List.nodup_cons.mp hNd
    obtain ⟨hVGe, _, hSafe, _⟩ := ha.hoisted_ids_range (v, e) (hSub (v, e) List.mem_cons_self)
    dsimp only at hVGe
    simp only [List.map_cons, evalLetExprBindings, bind, Except.bind] at h
    have hPureAdd : isPureExpr (.add e (.const 0)) = true := by simp [Expr.add, isPureExpr, hSafe.1]
    cases hEv : evalExpr fnEnv td env st (.add e (.const 0)) with
    | error _ => simp [hEv] at h
    | ok q =>
      rcases q with ⟨rv, st1⟩
      simp only [hEv] at h
      obtain ⟨hPureEv, hSt1⟩ := (evalExpr_of_pure_ok_iff hPureAdd).mp hEv
      subst st1
      -- Extract `val : Int` such that `evalPureInt fnEnv env e = .ok val` and `rv = .int val`.
      simp only [Expr.add, evalExpr, bind, Except.bind] at hEv
      cases h1 : evalExpr fnEnv td env st e with
      | error _ => simp [h1] at hEv
      | ok q1 =>
        rcases q1 with ⟨rv1, s1⟩
        obtain ⟨hPure1, hs1⟩ := (evalExpr_of_pure_ok_iff hSafe.1).mp h1
        subst s1
        simp only [h1] at hEv
        cases rv1 with
        | buf _ | ptr _ | task _ => simp [evalBinOp] at hEv
        | int val =>
          simp only [evalBinOp, evalIntBinOp, Int.add_zero, Except.ok.injEq, Prod.mk.injEq] at hEv
          rcases hEv with ⟨rfl, _⟩
          have hEvIntEnv : evalPureInt fnEnv env e = .ok val := by
            simp [evalPureInt, hPure1, bind, Except.bind]
          have hEvIntSan : evalPureInt fnEnv sanEnv e = .ok val :=
            (evalPureInt_agreeOn_scope hSafe hAg).symm.trans hEvIntEnv
          have hAg1 : ∀ w, OkVarAtScope spec ap.resolved ap.sanitizer 0 w → (env.set v (.int val)) w = sanEnv w := by
            intro w hw
            have hwLt := hw.1
            have hne : w ≠ v := fun heq => by rw [heq] at hwLt; omega
            exact (Env.set_ne env _ hne).trans (hAg w hw)
          obtain ⟨hSt', hPresR, hRestProps⟩ :=
            evalHoistedScalars_sound_aux ha rest (fun q hq => hSub q (List.mem_cons_of_mem _ hq)) hNdR hAg1 h
          refine ⟨hSt', fun w hwNot => ?_, fun p hp => ?_⟩
          · simp only [List.map_cons, List.mem_cons, not_or] at hwNot
            exact (hPresR w hwNot.2).trans (Env.set_ne env _ hwNot.1)
          · rcases List.mem_cons.mp hp with rfl | hpR
            · exact ⟨val, hEvIntSan, (hPresR v hvNotR).trans (by simp [Env.set])⟩
            · exact hRestProps p hpR

/-- Layer `s4` soundness (`defineHoistedScalars`). -/
theorem defineHoistedScalars_sound {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {sanEnv : Env} {s3 : Stmt} {st₀ st₁ : RuntimeState}
    (hEval : EvalStmt rtEnv sanEnv st₀ (defineHoistedScalars ap s3) (.ok st₁)) :
    ∃ env4 : Env,
      (∀ v : Var, v.id < ap.sanitizer.nextVarId → env4 v = sanEnv v) ∧
      (∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)) ∧
      EvalStmt rtEnv env4 st₀ s3 (.ok st₁) := by
  unfold defineHoistedScalars at hEval
  cases hEmp : ap.hoistedScalars.isEmpty with
  | true =>
    have hNil : ap.hoistedScalars = [] := List.isEmpty_iff.mp hEmp
    simp only [hEmp, ↓reduceIte] at hEval
    exact ⟨sanEnv, fun _ _ => rfl, fun _ hm => by simp [hNil] at hm, hEval⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hEval
    cases hEval with
    | let_stmt hEvLets hBody =>
      obtain ⟨hStEq, hPres, hProps⟩ :=
        evalHoistedScalars_sound_aux ha ap.hoistedScalars (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl)
          (hRef.exprFns_eq ▸ hEvLets)
      subst hStEq
      refine ⟨_, fun v hvLt => hPres v (fun hm => ?_), hProps, by simpa [applyLetEnv] using hBody⟩
      obtain ⟨p, hp, hpEq⟩ := List.mem_map.mp hm
      have hGe := (ha.hoisted_ids_range p hp).1
      rw [hpEq] at hGe; omega

/-- Layer `s4` completeness (`defineHoistedScalars`): whenever every hoisted scalar evaluates in `sanEnv`. -/
theorem defineHoistedScalars_complete {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {sanEnv : Env} (st₀ : RuntimeState)
    (hAllEval : ∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val) :
    ∃ env4 : Env,
      (∀ v : Var, v.id < ap.sanitizer.nextVarId → env4 v = sanEnv v) ∧
      (∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)) ∧
      ∀ {s3 : Stmt} {out : EvalOutcome},
        EvalStmt rtEnv env4 st₀ s3 out →
        EvalStmt rtEnv sanEnv st₀ (defineHoistedScalars ap s3) out := by
  have hAux : ∀ (ps : List (Var × Expr)) (env : Env),
      (∀ p ∈ ps, p ∈ ap.hoistedScalars) →
      (ps.map Prod.fst).Nodup →
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env v = sanEnv v) →
      ∃ env', evalLetExprBindings rtEnv.exprFns (fun _ => true) env st₀
        (ps.map fun (v, e) => (v, .add e (.const 0))) = .ok (env', st₀) := by
    intro ps
    induction ps with
    | nil => intro env _ _ _; exact ⟨env, by simp [evalLetExprBindings]⟩
    | cons p rest ih =>
      rcases p with ⟨v, e⟩
      intro env hSub hNd hAg
      obtain ⟨_, hNdR⟩ := List.nodup_cons.mp hNd
      obtain ⟨hVGe, _, hSafe, _⟩ := ha.hoisted_ids_range (v, e) (hSub (v, e) List.mem_cons_self)
      dsimp only at hVGe
      obtain ⟨val, hValSan⟩ := hAllEval (v, e) (hSub (v, e) List.mem_cons_self)
      have hValEnv : evalPureInt opEnv.exprFns env e = .ok val :=
        (evalPureInt_agreeOn_scope hSafe hAg).trans hValSan
      have hEvE : evalExpr rtEnv.exprFns (fun _ => true) env st₀ e = .ok (.int val, st₀) := by
        rw [hRef.exprFns_eq]; exact evalExpr_of_evalPureInt hSafe.1 hValEnv
      have hEvAdd : evalExpr rtEnv.exprFns (fun _ => true) env st₀ (.add e (.const 0)) = .ok (.int val, st₀) := by
        simpa [Expr.add, evalIntBinOp, Int.add_zero] using
          evalExpr_binOp_int (op := .add) (b := .const 0) (y := 0) hEvE (by simp [evalExpr])
      have hAg1 : ∀ w, OkVarAtScope spec ap.resolved ap.sanitizer 0 w → (env.set v (.int val)) w = sanEnv w := by
        intro w hw
        have hwLt := hw.1
        have hne : w ≠ v := fun heq => by rw [heq] at hwLt; omega
        exact (Env.set_ne env _ hne).trans (hAg w hw)
      obtain ⟨env', hRest⟩ := ih (env.set v (.int val)) (fun q hq => hSub q (List.mem_cons_of_mem _ hq)) hNdR hAg1
      exact ⟨env', by simp only [List.map_cons, evalLetExprBindings, hEvAdd, bind, Except.bind, hRest]⟩
  obtain ⟨env4, hEvLets⟩ := hAux ap.hoistedScalars sanEnv (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl)
  obtain ⟨_, hPres, hProps⟩ :=
    evalHoistedScalars_sound_aux ha ap.hoistedScalars (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl)
      (hRef.exprFns_eq ▸ hEvLets)
  refine ⟨env4, fun v hvLt => hPres v (fun hm => ?_), hProps, fun hBody => ?_⟩
  · obtain ⟨p, hp, hpEq⟩ := List.mem_map.mp hm
    have hGe := (ha.hoisted_ids_range p hp).1
    rw [hpEq] at hGe; omega
  · unfold defineHoistedScalars
    cases hEmp : ap.hoistedScalars.isEmpty with
    | true =>
      have hNil : ap.hoistedScalars = [] := List.isEmpty_iff.mp hEmp
      simp only [hNil, List.map_nil, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEvLets
      obtain ⟨rfl, _⟩ := hEvLets
      simpa using hBody
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact EvalStmt.let_stmt hEvLets (by simpa [applyLetEnv] using hBody)

/-- Layer `s3` (`defineConstants`): exact bidirectional unfolding of constant buffer bindings. -/
theorem defineConstants_iff {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {rtEnv : RuntimeOpEnv} {env4 : Env} (st₀ : RuntimeState) (s2 : Stmt) :
    ∃ env3 : Env,
      (∀ v, v ∉ ap.constants.map (·.sym) → env3 v = env4 v) ∧
      (∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → env3.lookupBuf b.sym = some (BufferVal.ofConst cb)) ∧
      (∀ out : EvalOutcome,
        EvalStmt rtEnv env4 st₀ (defineConstants ap s2) out ↔ EvalStmt rtEnv env3 st₀ s2 out) := by
  have hv := ha.resolved_valid
  set bindings : List (Var × Expr) := ap.constants.filterMap fun b => b.constant.map fun cb => (b.sym, .constBuf cb)
  have hConstNd : (ap.constants.map (·.sym)).Nodup := by
    rw [ha.constants_eq]
    suffices ∀ (l : List BufferExpr), (l.map (·.sym)).Nodup → ((l.filter (fun b => b.constant.isSome)).map (·.sym)).Nodup from
      this spec.buffers hv.buf_syms_nodup
    intro l; induction l with
    | nil => intro _; simp
    | cons hd tl ih =>
      intro hnd
      obtain ⟨hNot, hNdT⟩ := List.nodup_cons.mp hnd
      simp only [List.filter_cons]
      split
      · simp only [List.map_cons, List.nodup_cons]
        refine ⟨fun hm => ?_, ih hNdT⟩
        obtain ⟨x, hx, hEq⟩ := List.mem_map.mp hm
        exact hNot (List.mem_map.mpr ⟨x, (List.mem_filter.mp hx).1, hEq⟩)
      · exact ih hNdT
  have hBindAux : ∀ (bs : List BufferExpr) (env : Env),
      (bs.map (·.sym)).Nodup →
      let ls := bs.filterMap fun b => b.constant.map fun cb => (b.sym, .constBuf cb)
      ∃ env', evalLetExprBindings rtEnv.exprFns (fun _ => true) env st₀ ls = .ok (env', st₀) ∧
        (∀ v, v ∉ bs.map (·.sym) → env' v = env v) ∧
        (∀ b ∈ bs, ∀ cb, b.constant = some cb → env' b.sym = some (.buf (BufferVal.ofConst cb))) := by
    intro bs
    induction bs with
    | nil => intro env _; exact ⟨env, by simp [evalLetExprBindings], fun _ _ => rfl, fun _ hm => by simp at hm⟩
    | cons b rest ih =>
      intro env hNd
      obtain ⟨hbNot, hNdR⟩ := List.nodup_cons.mp hNd
      cases hcb : b.constant with
      | none =>
        obtain ⟨env', hEv, hPres, hSet⟩ := ih env hNdR
        refine ⟨env', by simpa [List.filterMap_cons, hcb] using hEv, fun v hv => hPres v (fun hm => hv (List.mem_cons_of_mem _ hm)),
          fun b' hb' cb' hcb' => ?_⟩
        rcases List.mem_cons.mp hb' with rfl | hb'R
        · rw [hcb] at hcb'; cases hcb'
        · exact hSet b' hb'R cb' hcb'
      | some cb =>
        have hEvHead : evalExpr rtEnv.exprFns (fun _ => true) env st₀ (.constBuf cb) = .ok (.buf (BufferVal.ofConst cb), st₀) := by
          simp [evalExpr]
        obtain ⟨env', hEvR, hPresR, hSetR⟩ := ih (env.set b.sym (.buf (BufferVal.ofConst cb))) hNdR
        refine ⟨env', by simp only [List.filterMap_cons, hcb, Option.map_some, evalLetExprBindings, hEvHead, bind, Except.bind, hEvR],
          fun v hv => ?_, fun b' hb' cb' hcb' => ?_⟩
        · simp only [List.map_cons, List.mem_cons, not_or] at hv
          exact (hPresR v hv.2).trans (Env.set_ne env _ hv.1)
        · rcases List.mem_cons.mp hb' with hEqB | hb'R
          · subst b'
            rw [hcb, Option.some.injEq] at hcb'; subst cb'
            exact (hPresR b.sym hbNot).trans (by simp [Env.set])
          · exact hSetR b' hb'R cb' hcb'
  obtain ⟨env3, hEvLets, hPres, hSet⟩ := hBindAux ap.constants env4 hConstNd
  refine ⟨env3, hPres, fun b hb cb hcb => ?_, fun out => ?_⟩
  · have hbConst : b ∈ ap.constants := by
      rw [ha.constants_eq]; exact List.mem_filter.mpr ⟨hb, by simp [hcb]⟩
    simp only [Env.lookupBuf, hSet b hbConst cb hcb, Option.bind_some, RuntimeVal.asBuf?]
  · unfold defineConstants
    have hEvLets' : evalLetExprBindings rtEnv.exprFns (fun _ => true) env4 st₀ bindings = .ok (env3, st₀) := hEvLets
    change EvalStmt rtEnv env4 st₀ (if bindings.isEmpty then s2 else .letStmt bindings s2 false true none) out ↔ _
    cases hEmp : bindings.isEmpty with
    | true =>
      have hNil : bindings = [] := List.isEmpty_iff.mp hEmp
      simp only [hNil, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEvLets'
      obtain ⟨rfl, _⟩ := hEvLets'
      simp only [↓reduceIte]
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      constructor
      · intro h
        cases h with
        | let_stmt hEvL hBody =>
          rw [hEvLets', Except.ok.injEq, Prod.mk.injEq] at hEvL
          rcases hEvL with ⟨rfl, rfl⟩
          simpa [applyLetEnv] using hBody
      · intro hBody
        exact EvalStmt.let_stmt hEvLets' (by simpa [applyLetEnv] using hBody)

/-- Extract `hInRank`, `hOutRank`, and `hOutNsa` from `ExternalInputsValid` and `ResolvedValid`. -/
theorem ext_ranks_and_nsa {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {opEnv : OpEnv}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {h₀ : Heap}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs h₀) :
    (∀ (i : Nat) (v : Var) (b : BufferExpr) (ib : BufferVal),
      spec.inputs[i]? = some v → spec.findBuffer? v = some b → inBufs[i]? = some ib → ib.rank = b.dims.length) ∧
    (∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
      spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob → ob.rank = b.dims.length) ∧
    (∀ ob ∈ outBufs, NonSelfAliased ob) := by
  obtain ⟨_, _, hOutLen, _, _, _, _, _, _, _, _, ρ, _, hSatIn, hSatOut⟩ := hExt
  refine ⟨fun i v b ib hvi hfb hib => (hSatIn i v b ib hvi hfb hib).1,
    fun j v b ob hvj hfb hob => (hSatOut j v b ob hvj hfb hob).1, fun ob hob => ?_⟩
  obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
  have hjO : j < spec.outputs.length := by omega
  obtain ⟨b, hfb, _⟩ := hv.outputs_valid spec.outputs[j] (List.getElem_mem hjO)
  obtain ⟨hRk, _, _, hDims⟩ := hSatOut j spec.outputs[j] b ob
    (List.getElem?_eq_getElem hjO) hfb (by rw [List.getElem?_eq_getElem hj, hgj])
  intro d hd
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hd
  have hkB : k < b.dims.length := by have : ob.rank = ob.dims.length := rfl; omega
  have hF := (hDims k b.dims[k] (List.getElem?_eq_getElem hkB)).2.2.2.2 rfl
  have hDimEq : ob.dim k = d := by
    simp only [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk, Option.getD_some, hgk]
  rw [hDimEq] at hF
  exact Or.inr hF

/-- Initial simulation invariants at root scope `r = 0` immediately before `makeLoop ap (size + 1) 0`. -/
theorem init_simInv_root (ctx : SimCtx) {env3 : Env}
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env3 v = ctx.sanEnv v)
    (hHoist : ∀ p ∈ ctx.ap.hoistedScalars,
      ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ env3 p.1 = some (.int val))
    (hExtIn : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib → env3.lookupBuf v = some ib)
    (hExtOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob → env3.lookupBuf v = some ob)
    (hConst : ∀ b ∈ ctx.spec.buffers, ∀ cb, b.constant = some cb →
      env3.lookupBuf b.sym = some (BufferVal.ofConst cb)) :
    SimInv ctx 0 env3 (fun _ => none) (fun _ _ => False) ctx.st₀ ∧
    LiveBeforeScope ctx 0 (fun _ => none) ∧
    ScopePreDone ctx 0 env3 (fun _ _ => False) [] := by
  have hv := ctx.ha.resolved_valid
  have h0Lt : 0 < ctx.spec.loops.size := by unfold LoopNest.size; omega
  refine ⟨?_, ?_, ?_⟩
  · refine
      { hr := h0Lt
        hHeapLen := Nat.le_refl _
        hFrame := ⟨fun _ _ _ hg => hg, fun _ _ a _ _ hg => ⟨a, hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩⟩
        hAg0 := hAg0
        hAncLV := fun a ha1 haAnc => by
          have hLe := LoopNest.Ancestor_le hv.tree_wf h0Lt haAnc
          exact absurd (Nat.le_zero.mp hLe) (Nat.ne_of_gt ha1)
        hHoist := hHoist
        hExtIn := hExtIn
        hConst := hConst
        hExtOut := ?_
        hLiveSound := fun _ _ h => by cases h
        hLiveProps := fun _ _ _ h => by cases h
        hLiveDisj := fun _ _ _ _ _ h => by cases h }
    intro j v ob0 hvj hob0
    have hObMem : ob0 ∈ ctx.outBufs := List.mem_of_getElem? hob0
    refine ⟨ob0, hExtOutLk j v ob0 hvj hob0, rfl, Or.inl rfl,
      fun c hc => ⟨rfl, hc, rfl⟩,
      ctx.hExt.2.2.2.2.2.2.1 ob0 hObMem,
      ctx.hOutNsa ob0 hObMem,
      ctx.hExt.2.2.2.2.2.2.2.1 ob0 (List.mem_append_right _ hObMem),
      fun id a hbk hg => ctx.hExt.2.2.2.2.2.2.2.2.1 ob0 hObMem id a hbk hg,
      fun _ => ?_,
      fun _ _ _ _ hf => False.elim hf⟩
    have hvOut : v ∈ ctx.spec.outputs := List.mem_of_getElem? hvj
    obtain ⟨b, hfb, _⟩ := hv.outputs_valid v hvOut
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    obtain ⟨box, hBox, hEvRootOut⟩ := ctx.ha.rootBounds_extOut v hvOut b hfb
    obtain ⟨box', hBox', _, hSafe, _⟩ := ctx.ha.scopeBounds_complete 0 h0Lt b hbM.1
    rw [hbM.2, hBox, Option.some.injEq] at hBox'; subst box'
    have hLkRoot := buildSpecEnv_lookupBuf_out hv ctx.hExt.2.2.1 ctx.hRootEnv j v ob0 hvj hob0
    have hEvSan := hEvRootOut ctx.hSan hLkRoot
    have hRk := ctx.hOutRank j v b ob0 hvj hfb hob0
    refine ⟨box, (List.range b.dims.length).map fun d => (some (ob0.dim d).min, some (ob0.dim d).max),
      hBox, (evalPureBox_agreeOn_scope hSafe hAg0).trans hEvSan, fun c => ?_⟩
    constructor
    · intro hc d lo? hi? hd
      rw [List.getElem?_map] at hd
      by_cases hdLt : d < b.dims.length
      · rw [List.getElem?_range hdLt] at hd
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hd
        rcases hd with ⟨rfl, rfl⟩
        have hdOb : d < ob0.dims.length := by have : ob0.rank = ob0.dims.length := rfl; omega
        have hcD := hc d ob0.dims[d] (List.getElem?_eq_getElem hdOb)
        have hDimEq : ob0.dim d = ob0.dims[d] := by
          simp [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdOb]
        rw [hDimEq]
        have hStr : ob0.dims[d].stride ≠ 0 := ctx.hExt.2.2.2.2.2.2.1 ob0 hObMem _ (List.getElem_mem hdOb)
        rcases hcD with h0 | ⟨h1, h2⟩
        · exact absurd h0 hStr
        · exact ⟨fun lo h => by cases h; exact h1, fun hi h => by cases h; exact h2⟩
      · rw [List.getElem?_eq_none (by simp; omega)] at hd; cases hd
    · intro hc d dv hd
      have hdLt : d < ob0.dims.length := (List.getElem?_eq_some_iff.mp hd).1
      have hdB : d < b.dims.length := by have : ob0.rank = ob0.dims.length := rfl; omega
      have hGet : ((List.range b.dims.length).map fun k => (some (ob0.dim k).min, some (ob0.dim k).max))[d]? =
          some (some (ob0.dim d).min, some (ob0.dim d).max) := by
        rw [List.getElem?_map, List.getElem?_range hdB]; rfl
      have hB := hc d _ _ hGet
      have hDimEq : ob0.dim d = dv := by simp [BufferVal.dim, List.getD_eq_getElem?_getD, hd]
      rw [hDimEq] at hB
      exact Or.inr ⟨hB.1 dv.min rfl, hB.2 dv.max rfl⟩
  · refine ⟨fun b _ hne hAnc => ?_, fun _ _ => rfl⟩
    have hLe := LoopNest.Ancestor_le hv.tree_wf h0Lt hAnc
    exact absurd (Nat.le_zero.mp hLe) hne
  · refine ⟨fun _ _ _ _ _ hM => by simp at hM, fun a _ hne hAr => ?_⟩
    have hLe := LoopNest.Ancestor_le hv.tree_wf h0Lt hAr
    exact absurd (Nat.le_zero.mp hLe) hne

/-- Extract `OutputsMatchFunctional ∧ HeapFrame` from root `makeLoop_sound` postconditions. -/
theorem rootPost_to_outputsMatchFunctional (ctx : SimCtx) {env3 : Env} {done' : DonePred}
    {st₁ : RuntimeState}
    (hExtOutLk : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob → env3.lookupBuf v = some ob)
    (hInv1 : SimInv ctx 0 env3 (fun _ => none) done' st₁)
    (hPost : ChildLoopPostDone ctx 0 0 env3 (fun _ _ => False) done') :
    OutputsMatchFunctional ctx.opEnv ctx.spec ctx.argVals ctx.inBufs ctx.outBufs ctx.st₀.heap st₁.heap ∧
    HeapFrame ctx.outBufs ctx.st₀.heap st₁.heap := by
  have hv := ctx.ha.resolved_valid
  refine ⟨?_, hInv1.hFrame⟩
  refine ⟨ctx.hExt.2.1, by simp [ctx.hExt.2.1], ctx.hExt.2.2.1, by simp [ctx.hExt.2.2.1],
    ctx.rootEnv, ctx.valMap, ctx.hRootEnv, ?_, ctx.hValMap.2.1, ctx.hValMap.2.2, ?_⟩
  · intro i v mb hvi hmb
    rw [List.getElem?_map] at hmb
    cases hib : ctx.inBufs[i]? with
    | none => simp [hib] at hmb
    | some ib =>
      simp only [hib, Option.map_some, Option.some.injEq] at hmb
      subst mb
      exact ctx.hValMap.1 i v ib hvi hib
  · intro j v ob0 om hvj hob0 hom
    rw [List.getElem?_map, hob0, Option.map_some, Option.some.injEq] at hom
    subst om
    have hvOut : v ∈ ctx.spec.outputs := List.mem_of_getElem? hvj
    obtain ⟨_, _, _, f, hf, o, ho, hoEq⟩ := hv.outputs_valid v hvOut
    have hProd : ctx.spec.findProducer? v = some f :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf, o, ho, hoEq⟩
    have hCompLt := (hv.func_scopes_valid f hf).2.1
    have hAnc0 : ctx.spec.loops.Ancestor 0 (ctx.ap.resolved.computeAt f.id) :=
      LoopNest.Ancestor_zero_of_lt hv.tree_wf hCompLt
    -- Get `mb` with `ctx.valMap v = some mb` from `FuncSatisfied`.
    obtain ⟨mb, hmb⟩ : ∃ mb, ctx.valMap v = some mb := by
      obtain ⟨inMBs, _, _, hSat⟩ := ctx.hValMap.2.2 f hf
      cases hKind : f.kind with
      | call opId scs attrs =>
        rw [hKind] at hSat
        obtain ⟨opSpec, scalars, _, _, hOuts⟩ := hSat
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem ho
        obtain ⟨mb, hmb, _⟩ := hOuts k o (by rw [List.getElem?_eq_getElem hk, hgk])
        exact ⟨mb, hoEq ▸ hmb⟩
      | copy copyOp isPadded =>
        rw [hKind] at hSat
        obtain ⟨mb, hmb, _⟩ := hSat o ho
        exact ⟨mb, hoEq ▸ hmb⟩
    obtain ⟨ob, eob, hOb, hEvOb, hDone'⟩ := hPost.2 f hf hAnc0 o ho (Or.inl (hoEq.symm ▸ hvOut))
    obtain ⟨curOb, hLk, _, _, _, _, _, _, _, hDom, hReadEq⟩ := hInv1.hExtOut j v ob0 hvj hob0
    have hLk3 := hExtOutLk j v ob0 hvj hob0
    rw [hLk3, Option.some.injEq] at hLk; subst curOb
    obtain ⟨curBox, eCurBox, hCurB, hEvCurB, hIff⟩ := hDom ⟨f, hProd, hAnc0⟩
    rw [hoEq, hCurB, Option.some.injEq] at hOb; subst ob
    rw [hEvCurB, Except.ok.injEq] at hEvOb; subst eob
    refine ⟨mb, hmb, fun c hc => ?_⟩
    have hcCont : ob0.ContainsCoord c := hc
    have hD : done' v c := hoEq ▸ hDone' c ((hIff c).mp hcCont)
    exact (hReadEq mb hmb c hcCont hD).symm

/-- **Main Soundness Theorem (`buildPipeline_sound`)**:
    every succeeding sequential execution of a compiled pipeline matches the schedule-independent
    functional semantics `EvalFuncGraph` and satisfies `HeapFrame`. -/
theorem buildPipeline_sound : BuildPipelineSound buildPipeline := by
  intro spec pipe _hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ st₁ hExt hEvalPipe
  obtain ⟨sched, ap, _hRes, hAna, _hv0, ha, rfl⟩ := buildPipeline_ok_inv hBuild
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  obtain ⟨_, _, _, hEvS8⟩ := hEvalPipe
  have ⟨_, hInLen, hOutLen, _, _, _, _, _, _, _, _, rootEnv, hRootEnv, _, _⟩ := hExt
  obtain ⟨hInRank, hOutRank, hOutNsa⟩ := ext_ranks_and_nsa hv hExt
  -- Peel `s8` → `s7` → `s6` → `s5` → `s4` → `s3` → `s2` → `s1` → `s0`.
  have hEvS8' : EvalStmt rtEnv (setupPipelineEnv (emitPipeline ap) argVals inBufs outBufs) st₀
      (let s0 := makeLoop ap (spec.loops.size + 1) 0
       let s1 := emitExtCopyCoverChecks ap s0
       let s2 := addInputChecks ap s1
       let s3 := defineConstants ap s2
       let s4 := defineHoistedScalars ap s3
       let s5 := ap.sanitizer.defineReplacements s4
       let s6 :=
         if spec.options.noChecks then s5
         else
           let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
           let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
           let cs := cIn ++ cOut
           if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
       let s7 := defineSpecLets spec s6
       if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) (.ok st₁) := by
    have hBodyEq : (emitPipeline ap).body =
      (let s0 := makeLoop ap (spec.loops.size + 1) 0
       let s1 := emitExtCopyCoverChecks ap s0
       let s2 := addInputChecks ap s1
       let s3 := defineConstants ap s2
       let s4 := defineHoistedScalars ap s3
       let s5 := ap.sanitizer.defineReplacements s4
       let s6 :=
         if spec.options.noChecks then s5
         else
           let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
           let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
           let cs := cIn ++ cOut
           if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
       let s7 := defineSpecLets spec s6
       if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) := by
      unfold emitPipeline; rw [hSpec]
    rw [← hBodyEq]; exact hEvS8
  have hEvS7 := s8_checkBuffers_sound hEvS8'
  have hEvS6 := (defineSpecLets_iff ha hRef hRootEnv).mp hEvS7
  have hEvS5 := s6_checkConstraints_sound hv hEvS6
  obtain ⟨sanEnv, hSan, hSanAgRoot, hEvS4⟩ := defineReplacements_sound ha hRef hEvS5
  obtain ⟨env4, hEnv4AgSan, hHoisted4, hEvS3⟩ := defineHoistedScalars_sound ha hRef hEvS4
  obtain ⟨env3, hEnv3Pres, hConst3, hIffS3⟩ := defineConstants_iff ha st₀ (addInputChecks ap (emitExtCopyCoverChecks ap (makeLoop ap (spec.loops.size + 1) 0)))
  have hEvS2 := (hIffS3 (.ok st₁)).mp hEvS3
  have hEvS1 := addInputChecks_sound ha hEvS2
  -- Key environment preservation properties on `env3`.
  have hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env3 v = sanEnv v := by
    intro v hv0
    have hNotC : v ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hbC
      exact hv0.2.1 (List.mem_map.mpr ⟨b, (List.mem_filter.mp hbC).1, hbSym⟩)
    exact (hEnv3Pres v hNotC).trans (hEnv4AgSan v hv0.1)
  have hHoist3 : ∀ p ∈ ap.hoistedScalars,
      ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env3 p.1 = some (.int val) := by
    intro p hp
    obtain ⟨val, hEv, hP4⟩ := hHoisted4 p hp
    have hNotC : p.1 ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hbC
      have hLt := (mem_buffers_sym_lt_nextVarId hv (List.mem_filter.mp hbC).1).2
      have hGe := (ha.hoisted_ids_range p hp).1
      have hSanInit := ha.san_init; have hSanLe := ha.san_wf.init_le
      rw [hbSym] at hLt; omega
    exact ⟨val, hEv, (hEnv3Pres p.1 hNotC).trans hP4⟩
  have hExtIn3 : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env3.lookupBuf v = some ib := by
    intro i v ib hvi hib
    obtain ⟨b, hfb, hConstNone, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotC : v ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b', hb'C, hb'Sym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hb'C
      have hbEq : b' = b := Option.some.inj
        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(List.mem_filter.mp hb'C).1, hb'Sym⟩).symm.trans hfb)
      have hIsSome := (List.mem_filter.mp hb'C).2
      rw [hbEq] at hIsSome; cases hcb : b.constant <;> simp [hcb] at hConstNone hIsSome
    have hvLtInit : v.id < ap.sanitizer.initVarId := by
      have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
      rw [hbM.2] at hLt; rw [ha.san_init]; exact hLt
    have hEqV : env3 v = rootEnv v :=
      (hEnv3Pres v hNotC).trans ((hEnv4AgSan v (Nat.lt_of_lt_of_le hvLtInit ha.san_wf.init_le)).trans (hSanAgRoot v hvLtInit))
    simpa [Env.lookupBuf, hEqV] using buildSpecEnv_lookupBuf_in hv hInLen hRootEnv i v ib hvi hib
  have hExtOut3 : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → env3.lookupBuf v = some ob := by
    intro j v ob hvj hob
    obtain ⟨b, hfb, hConstNone, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hvj)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotC : v ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b', hb'C, hb'Sym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hb'C
      have hbEq : b' = b := Option.some.inj
        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(List.mem_filter.mp hb'C).1, hb'Sym⟩).symm.trans hfb)
      have hIsSome := (List.mem_filter.mp hb'C).2
      rw [hbEq] at hIsSome; cases hcb : b.constant <;> simp [hcb] at hConstNone hIsSome
    have hvLtInit : v.id < ap.sanitizer.initVarId := by
      have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
      rw [hbM.2] at hLt; rw [ha.san_init]; exact hLt
    have hEqV : env3 v = rootEnv v :=
      (hEnv3Pres v hNotC).trans ((hEnv4AgSan v (Nat.lt_of_lt_of_le hvLtInit ha.san_wf.init_le)).trans (hSanAgRoot v hvLtInit))
    simpa [Env.lookupBuf, hEqV] using buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j v ob hvj hob
  obtain ⟨hChecksRt, hEvS0⟩ := emitExtCopyCoverChecks_sound ha (hRef.exprFns_eq.symm ▸ hSan) hAg0 hExtIn3
    (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank hEvS1
  have hChecks : RootChecksOk ap opEnv.exprFns sanEnv inBufs outBufs := hRef.exprFns_eq ▸ hChecksRt
  -- Construct witness `valMap` via `buildWitnessValMap_valid` using hoisted call scalars!
  have hCallScalars : ∀ f ∈ spec.funcs, ∀ opId scalarExprs attrs,
      f.kind = .call opId scalarExprs attrs →
      ∃ scalars, scalarExprs.mapM (evalPureInt opEnv.exprFns rootEnv) = .ok scalars := by
    intro f hf opId scalarExprs attrs hKind
    obtain ⟨sf, hFindSf, hOrigEq⟩ := ha.sanFuncs_complete f hf
    have hsfMem := List.mem_of_find?_eq_some hFindSf
    obtain ⟨_, _, _, hCallP, _⟩ := ha.sanFuncs_props sf hsfMem
    obtain ⟨hLenSc, hLenSV, hSubHoist, hEq2, hMapMEq⟩ := hCallP opId scalarExprs attrs (hOrigEq.symm ▸ hKind)
    have hSanEv : ∃ vals, sf.scalars.mapM (evalPureInt opEnv.exprFns sanEnv) = .ok vals := by
      suffices ∀ (es : List Expr), (∀ e ∈ es, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv e = .ok val) →
          ∃ vals, es.mapM (evalPureInt opEnv.exprFns sanEnv) = .ok vals by
        apply this sf.scalars
        intro e he
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem he
        have hkSV : k < sf.scalarVars.length := by omega
        have hpEq : sf.scalarVars[k].2 = e :=
          hEq2 k sf.scalarVars[k] e (List.getElem?_eq_getElem hkSV) (by rw [List.getElem?_eq_getElem hk, hgk])
        obtain ⟨val, hVal, _⟩ := hHoisted4 sf.scalarVars[k] (hSubHoist _ (List.getElem_mem hkSV))
        exact ⟨val, hpEq ▸ hVal⟩
      intro es hes
      induction es with
      | nil => exact ⟨[], rfl⟩
      | cons e rest ih =>
        obtain ⟨v, hvE⟩ := hes e List.mem_cons_self
        obtain ⟨vs, hvs⟩ := ih (fun e' he' => hes e' (List.mem_cons_of_mem _ he'))
        exact ⟨v :: vs, by simp [hvE, hvs, bind, Except.bind, pure, Except.pure]⟩
    obtain ⟨vals, hVals⟩ := hSanEv
    exact ⟨vals, (hMapMEq hSan).symm.trans hVals⟩
  obtain ⟨hValMap, hWitnessDims⟩ := buildWitnessValMap_valid hv hRef hInLen hCallScalars
  let ctx : SimCtx :=
    { spec := spec
      ap := ap
      ha := ha
      opEnv := opEnv
      rtEnv := rtEnv
      hRef := hRef
      argVals := argVals
      inBufs := inBufs
      outBufs := outBufs
      st₀ := st₀
      hExt := hExt
      rootEnv := rootEnv
      hRootEnv := hRootEnv
      sanEnv := sanEnv
      hSan := hSan
      hInRank := hInRank
      hOutRank := hOutRank
      hOutNsa := hOutNsa
      hChecks := hChecks
      valMap := buildWitnessValMap opEnv spec ap.resolved rootEnv inBufs st₀.heap
      hValMap := hValMap
      hIntDom := fun b hInt => by
        cases hProd : spec.findProducer? b.sym with
        | none => have := hInt.2.2.2.2; simp [hProd] at this
        | some f =>
          obtain ⟨hf, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
          obtain ⟨mb, hmb, hDimsNil⟩ := hWitnessDims f hf o ho
          exact ⟨mb, hoEq ▸ hmb, fun _ _ _ _ c _ _ _ hd => by simp [hDimsNil] at hd⟩
      hHoisted := fun p hp => let ⟨val, hEv, _⟩ := hHoisted4 p hp; ⟨val, hEv⟩ }
  obtain ⟨hInv0, hLBS0, hPre0⟩ := init_simInv_root ctx hAg0 hHoist3 hExtIn3 hExtOut3 hConst3
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  obtain ⟨done', hInv1, hPost1, _⟩ :=
    makeLoop_sound (ctx := ctx) (spec.loops.size + 1) 0 h0Lt (Nat.lt_succ_of_le (Nat.sub_le _ _)) hInv0 (fun _ => hLBS0)
      (fun h => absurd h (Nat.not_le_of_lt Nat.zero_lt_one)) hPre0 hEvS0
  exact rootPost_to_outputsMatchFunctional ctx hExtOut3 hInv1 hPost1

/-- **Main Completeness Theorem (`buildPipeline_complete`)**:
    under `ExternalInputsValid` and `FunctionalInputsSufficient`, the compiled pipeline
    evaluates cleanly to `.ok st₁` with outputs matching `EvalFuncGraph` and `HeapFrame`. -/
theorem buildPipeline_complete : BuildPipelineComplete buildPipeline := by
  intro spec pipe hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ hExt hSuff
  obtain ⟨sched, ap, _hRes, hAna, _hv0, ha, rfl⟩ := buildPipeline_ok_inv hBuild
  have hResEq : ap.resolved = sched := analyzePipeline_resolved_eq hAna
  have hRun : analyzePipeline spec ap.resolved = .ok ap := hResEq.symm ▸ hAna
  have hv := ha.resolved_valid
  have hSpec := ha.spec_eq
  have ⟨hArgLen, hInLen, hOutLen, _, _, _, _, _, _, _, _, rootEnv0, hRootEnv0, hSatIn0, hSatOut0⟩ := hExt
  obtain ⟨hInRank, hOutRank, hOutNsa⟩ := ext_ranks_and_nsa hv hExt
  obtain ⟨rootEnv, valMap, outMathBufs, reqBox, hRootEnv, hEFG,
    hVMIn, hVMConst, hVMFuncs, hOutAgree, hReqRanks, hReqOuts, hReqClosed,
    hInCov, hConstCov, hDef, hOutDef, hIntElemSz, hLoopsPure, hCopyPure⟩ := hSuff
  have hRootEq : rootEnv0 = rootEnv := Option.some.inj (by
    have h1 := hRootEnv0.symm.trans hRootEnv
    exact congrArg some (Except.ok.inj h1))
  subst rootEnv0
  have hOutMBLen : outMathBufs.length = spec.outputs.length := hEFG.2.2.2.1
  have hReq : ReqBoxValid opEnv.exprFns spec rootEnv reqBox :=
    { ranks := hReqRanks
      extOut_cov := fun v hvOut ob hLk d iv hd => by
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
        have hjB : j < outBufs.length := by omega
        have hvj : spec.outputs[j]? = some v := by rw [List.getElem?_eq_getElem hj, hgj]
        have hob : outBufs[j]? = some outBufs[j] := List.getElem?_eq_getElem hjB
        have hLkJ := buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j v outBufs[j] hvj hob
        rw [hLk, Option.some.injEq] at hLkJ; subst ob
        exact (hReqOuts j v outBufs[j] hvj hob).2 d iv hd
      backward_closed := hReqClosed
      padded_cov := fun f hf copyOp hKind => (hCopyPure f hf copyOp true hKind).2 rfl }
  have hValMap : ValMapValid opEnv spec rootEnv inBufs st₀.heap valMap := ⟨hVMIn, hVMConst, hVMFuncs⟩
  -- Build `sanEnv` (layer `s5`), `env4` (layer `s4`), `env3` (layer `s3`).
  have hExtBufRoot : ∀ v ∈ spec.inputs ++ spec.outputs, ∃ b, rootEnv.lookupBuf v = some b := by
    intro v hvExt
    rcases List.mem_append.mp hvExt with hvIn | hvOut
    · obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hvIn
      have hiB : i < inBufs.length := by omega
      exact ⟨inBufs[i], buildSpecEnv_lookupBuf_in hv hInLen hRootEnv i v inBufs[i]
        (by rw [List.getElem?_eq_getElem hi, hgi]) (List.getElem?_eq_getElem hiB)⟩
    · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut
      have hjB : j < outBufs.length := by omega
      exact ⟨outBufs[j], buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j v outBufs[j]
        (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
  obtain ⟨sanEnv, hSan, hSanAgRoot, hLiftS5⟩ := defineReplacements_complete ha hRef st₀ hExtBufRoot
  -- Every hoisted scalar evaluates in `sanEnv` from `FuncSatisfied`!
  have hHoistAllEval : ∀ p ∈ ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val := by
    intro p hp
    obtain ⟨_, _, _, sf, hsf, ⟨opId, origScalars, attrs, hKind⟩, hp2Mem⟩ := ha.hoisted_ids_range p hp
    obtain ⟨hOrigMem, _, _, hCallP, _⟩ := ha.sanFuncs_props sf hsf
    obtain ⟨_, _, _, _, hMapMEq⟩ := hCallP opId origScalars attrs hKind
    obtain ⟨_, _, _, hSat⟩ := hVMFuncs sf.orig hOrigMem
    rw [hKind] at hSat
    obtain ⟨_, scalars, _, hEvOrig, _⟩ := hSat
    have hEvSan : sf.scalars.mapM (evalPureInt opEnv.exprFns sanEnv) = .ok scalars :=
      (hMapMEq hSan).trans hEvOrig
    -- Extract evaluation of `p.2 ∈ sf.scalars` from `mapM = .ok scalars`!
    suffices ∀ (es : List Expr) (vs : List Int), es.mapM (evalPureInt opEnv.exprFns sanEnv) = .ok vs →
        ∀ e ∈ es, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv e = .ok val from
      this sf.scalars scalars hEvSan p.2 hp2Mem
    intro es; induction es with
    | nil => intro _ _ _ hm; simp at hm
    | cons e rest ih =>
      intro vs hM e' he'
      simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at hM
      cases h1 : evalPureInt opEnv.exprFns sanEnv e with
      | error _ => simp [h1] at hM
      | ok v1 =>
        simp only [h1] at hM
        cases h2 : rest.mapM (evalPureInt opEnv.exprFns sanEnv) with
        | error _ => simp [h2] at hM
        | ok vr =>
          rcases List.mem_cons.mp he' with rfl | he'R
          · exact ⟨v1, h1⟩
          · exact ih vr h2 e' he'R
  obtain ⟨env4, hEnv4AgSan, hHoisted4, hLiftS4⟩ := defineHoistedScalars_complete ha hRef st₀ hHoistAllEval
  obtain ⟨env3, hEnv3Pres, hConst3, hIffS3⟩ :=
    defineConstants_iff ha st₀ (addInputChecks ap (emitExtCopyCoverChecks ap (makeLoop ap (spec.loops.size + 1) 0)))
  -- Key environment preservation properties on `env3` (same as soundness).
  have hAg0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → env3 v = sanEnv v := by
    intro v hv0
    have hNotC : v ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hbC
      exact hv0.2.1 (List.mem_map.mpr ⟨b, (List.mem_filter.mp hbC).1, hbSym⟩)
    exact (hEnv3Pres v hNotC).trans (hEnv4AgSan v hv0.1)
  have hHoist3 : ∀ p ∈ ap.hoistedScalars,
      ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env3 p.1 = some (.int val) := by
    intro p hp
    obtain ⟨val, hEv, hP4⟩ := hHoisted4 p hp
    have hNotC : p.1 ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hbC
      have hLt := (mem_buffers_sym_lt_nextVarId hv (List.mem_filter.mp hbC).1).2
      have hGe := (ha.hoisted_ids_range p hp).1
      have hSanInit := ha.san_init; have hSanLe := ha.san_wf.init_le
      rw [hbSym] at hLt; omega
    exact ⟨val, hEv, (hEnv3Pres p.1 hNotC).trans hP4⟩
  have hExtIn3 : ∀ (i : Nat) (v : Var) (ib : BufferVal),
      spec.inputs[i]? = some v → inBufs[i]? = some ib → env3.lookupBuf v = some ib := by
    intro i v ib hvi hib
    obtain ⟨b, hfb, hConstNone, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotC : v ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b', hb'C, hb'Sym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hb'C
      have hbEq : b' = b := Option.some.inj
        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(List.mem_filter.mp hb'C).1, hb'Sym⟩).symm.trans hfb)
      have hIsSome := (List.mem_filter.mp hb'C).2
      rw [hbEq] at hIsSome; cases hcb : b.constant <;> simp [hcb] at hConstNone hIsSome
    have hvLtInit : v.id < ap.sanitizer.initVarId := by
      have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
      rw [hbM.2] at hLt; rw [ha.san_init]; exact hLt
    have hEqV : env3 v = rootEnv v :=
      (hEnv3Pres v hNotC).trans ((hEnv4AgSan v (Nat.lt_of_lt_of_le hvLtInit ha.san_wf.init_le)).trans (hSanAgRoot v hvLtInit))
    simpa [Env.lookupBuf, hEqV] using buildSpecEnv_lookupBuf_in hv hInLen hRootEnv i v ib hvi hib
  have hExtOut3 : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → env3.lookupBuf v = some ob := by
    intro j v ob hvj hob
    obtain ⟨b, hfb, hConstNone, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hvj)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotC : v ∉ ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b', hb'C, hb'Sym⟩ := List.mem_map.mp hm
      rw [ha.constants_eq] at hb'C
      have hbEq : b' = b := Option.some.inj
        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(List.mem_filter.mp hb'C).1, hb'Sym⟩).symm.trans hfb)
      have hIsSome := (List.mem_filter.mp hb'C).2
      rw [hbEq] at hIsSome; cases hcb : b.constant <;> simp [hcb] at hConstNone hIsSome
    have hvLtInit : v.id < ap.sanitizer.initVarId := by
      have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
      rw [hbM.2] at hLt; rw [ha.san_init]; exact hLt
    have hEqV : env3 v = rootEnv v :=
      (hEnv3Pres v hNotC).trans ((hEnv4AgSan v (Nat.lt_of_lt_of_le hvLtInit ha.san_wf.init_le)).trans (hSanAgRoot v hvLtInit))
    simpa [Env.lookupBuf, hEqV] using buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv j v ob hvj hob
  -- Derive `RootChecksOk` in 2 lines by running `emitExtCopyCoverChecks_complete` + `_sound` on `.nop`!
  have hCopyPureExt : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
      ∀ inp ∈ f.inputs,
        (∃ b, evalPureBox opEnv.exprFns rootEnv inp.outputCrop = .ok b) ∧
        (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt opEnv.exprFns rootEnv e = .ok v) :=
    fun f hf copyOp isPadded hKind inp hinp =>
      let hP := (hCopyPure f hf copyOp isPadded hKind).1 inp hinp
      ⟨hP.2.1, hP.2.2.1⟩
  have hNopExtCov := emitExtCopyCoverChecks_complete ha hRun hRef hSan hAg0 hInLen hOutLen hOutMBLen
    hExtIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank hReq hValMap hOutAgree
    hInCov hConstCov hDef hOutDef hCopyPureExt (EvalStmt.nop env3 st₀)
  have hChecks : RootChecksOk ap opEnv.exprFns sanEnv inBufs outBufs :=
    hRef.exprFns_eq ▸ (emitExtCopyCoverChecks_sound ha (hRef.exprFns_eq.symm ▸ hSan) hAg0 hExtIn3
      (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank hNopExtCov).1
  -- Derive `hIntDom` from `analyze_mono_reqBox` + `hDef`!
  have hExtOutBufs : ∀ v ∈ spec.outputs, ∃ ob, rootEnv.lookupBuf v = some ob :=
    fun v hvOut => hExtBufRoot v (List.mem_append_right _ hvOut)
  have hSteps : ∀ a, 1 ≤ a → a < spec.loops.size → ∀ node, spec.loops.get? a = some node →
      ∃ s : Int, evalPureInt opEnv.exprFns rootEnv node.step = .ok s := by
    intro a ha1 _ node hget
    rw [loopNest_get?_eq ha1] at hget
    obtain ⟨⟨s, hs, _⟩, _⟩ := hLoopsPure node (List.mem_of_getElem? hget)
    exact ⟨s, hs⟩
  have hMono := (analyze_mono_reqBox hv hRun hSan hExtOutBufs hReq).2.2.2 hSteps
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  let ctx : SimCtx :=
    { spec := spec
      ap := ap
      ha := ha
      opEnv := opEnv
      rtEnv := rtEnv
      hRef := hRef
      argVals := argVals
      inBufs := inBufs
      outBufs := outBufs
      st₀ := st₀
      hExt := hExt
      rootEnv := rootEnv
      hRootEnv := hRootEnv
      sanEnv := sanEnv
      hSan := hSan
      hInRank := hInRank
      hOutRank := hOutRank
      hOutNsa := hOutNsa
      hChecks := hChecks
      valMap := valMap
      hValMap := hValMap
      hIntDom := fun b hInt => by
        obtain ⟨mb, hmb, hDefB⟩ := hDef b hInt.1
        refine ⟨mb, hmb, fun box0 eBox0 hBox0 hEvBox0 c hc => ?_⟩
        have hSub := hMono.1 0 h0Lt sanEnv (fun _ _ => rfl)
          (fun a ha1 haAnc => by have hLe := LoopNest.Ancestor_le hv.tree_wf h0Lt haAnc; exact absurd (Nat.le_zero.mp hLe) (Nat.ne_of_gt ha1))
          b hInt.1 hInt.2.2.2.1 box0 hBox0
        have hcReq : Box.ContainsCoord (reqBox b.sym) c := by
          intro d iv hd
          have hdLt : d < box0.length := by
            obtain ⟨box0', hBox0', hLen0, _, _⟩ := ha.scopeBounds_complete 0 h0Lt b hInt.1
            rw [hBox0, Option.some.injEq] at hBox0'; subst box0'
            have h1 := (List.getElem?_eq_some_iff.mp hd).1
            have h2 := hReqRanks b hInt.1
            omega
          obtain ⟨oi, hEvD, hSubD⟩ := hSub.2 d box0[d] iv (List.getElem?_eq_getElem hdLt) hd
          obtain ⟨oi2, hGetE, hEvD2⟩ := (evalPureBox_getElem?_ok hEvBox0).2 d box0[d] (List.getElem?_eq_getElem hdLt)
          rw [hEvD, Except.ok.injEq] at hEvD2; subst oi2
          have hIn := optIntervalSubset_contains hSubD (hc d oi.1 oi.2 hGetE)
          exact ⟨hIn.1 iv.min rfl, hIn.2 iv.max rfl⟩
        exact (hDefB c hcReq).1
      hHoisted := hHoistAllEval }
  let cctx : CompleteCtx ctx :=
    { hRun := hRun
      outMathBufs := outMathBufs
      reqBox := reqBox
      hOutMBLen := hOutMBLen
      hOutAgree := hOutAgree
      hReq := hReq
      hInCov := hInCov
      hConstCov := hConstCov
      hDef := hDef
      hOutDef := hOutDef
      hIntElemSz := hIntElemSz
      hLoopsPure := hLoopsPure
      hCopyPure := hCopyPure }
  obtain ⟨hInv0, hLBS0, hPre0⟩ := init_simInv_root ctx hAg0 hHoist3 hExtIn3 hExtOut3 hConst3
  obtain ⟨st₁, hEvS0⟩ :=
    makeLoop_complete cctx (spec.loops.size + 1) 0 h0Lt (Nat.lt_succ_of_le (Nat.sub_le _ _)) hInv0 (fun _ => hLBS0)
      (fun h => absurd h (Nat.not_le_of_lt Nat.zero_lt_one)) hPre0
  -- Lift `s0` → `s1` → `s2` → `s3` → `s4` → `s5` → `s6` → `s7` → `s8`!
  have hEvS1 := emitExtCopyCoverChecks_complete ha hRun hRef hSan hAg0 hInLen hOutLen hOutMBLen
    hExtIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hOutRank hReq hValMap hOutAgree
    hInCov hConstCov hDef hOutDef hCopyPureExt hEvS0
  have hEvS2 := addInputChecks_complete ha hRun hRef hSan hAg0 hInLen hOutLen
    hExtIn3 (buildSpecEnv_lookupBuf_out hv hOutLen hRootEnv) hReq hInCov hEvS1
  have hEvS3 := (hIffS3 (.ok st₁)).mpr hEvS2
  have hEvS4 := hLiftS4 hEvS3
  have hEvS5 := hLiftS5 hEvS4
  have hEvS6 := s6_checkConstraints_complete hv hRef hInLen hOutLen hRootEnv hSatIn0 hSatOut0 hEvS5
  have hEvS7 := (defineSpecLets_iff ha hRef hRootEnv).mpr hEvS6
  have hEvS8 := s8_checkBuffers_complete ha hExt hEvS7
  have hEvalPipe : EvalPipeline rtEnv (emitPipeline ap) argVals inBufs outBufs st₀ (.ok st₁) := by
    refine ⟨by simp [emitPipeline, hSpec, hArgLen], by simp [emitPipeline, hSpec, hInLen],
      by simp [emitPipeline, hSpec, hOutLen], ?_⟩
    have hBodyEq : (emitPipeline ap).body =
      (let s0 := makeLoop ap (spec.loops.size + 1) 0
       let s1 := emitExtCopyCoverChecks ap s0
       let s2 := addInputChecks ap s1
       let s3 := defineConstants ap s2
       let s4 := defineHoistedScalars ap s3
       let s5 := ap.sanitizer.defineReplacements s4
       let s6 :=
         if spec.options.noChecks then s5
         else
           let cIn := spec.inputs.flatMap fun v => checkBufferConstraintStmts spec v false
           let cOut := spec.outputs.flatMap fun v => checkBufferConstraintStmts spec v true
           let cs := cIn ++ cOut
           if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
       let s7 := defineSpecLets spec s6
       if spec.options.noChecks then s7
       else
         let bChecks := (spec.inputs ++ spec.outputs).flatMap (checkBufferStmts spec)
         if bChecks.isEmpty then s7 else Stmt.mkBlock (bChecks ++ [s7])) := by
      unfold emitPipeline; rw [hSpec]
    rw [hBodyEq]; exact hEvS8
  obtain ⟨hMatch, hFrame⟩ := buildPipeline_sound spec (emitPipeline ap) hWF hBuild opEnv rtEnv hRef
    argVals inBufs outBufs st₀ st₁ hExt hEvalPipe
  exact ⟨st₁, hEvalPipe, hMatch, hFrame⟩

end Slinky.Builder
