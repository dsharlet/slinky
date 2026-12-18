/-
Core `@[grind]`, `@[slinky_frame]`, `@[slinky_safe]`, `@[aesop]` lemmas and shared
list / lookup / environment / heap framing utilities for `Slinky.Builder`.
-/

module

public import Aesop
public import Mathlib.Data.List.Nodup
public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Output.Semantics
public import Slinky.Builder.Fresh
public import Slinky.Builder.Tactics.Attrs

@[expose] public section

namespace Slinky.Builder

/-! ### Identifier & Equality Bridges -/

@[slinky_safe, slinky_frame, slinky_arith]
theorem var_eq_iff (a b : Var) : a = b ↔ a.id = b.id := by
  cases a; cases b; simp

@[slinky_safe, slinky_frame, slinky_arith]
theorem var_ne_iff (a b : Var) : a ≠ b ↔ a.id ≠ b.id := by
  simp [var_eq_iff]

@[slinky_safe, slinky_frame, slinky_arith]
theorem allocId_eq_iff (a b : AllocId) : a = b ↔ a.id = b.id := by
  cases a; cases b; simp

@[slinky_safe, slinky_frame, slinky_arith]
theorem funcId_eq_iff (a b : FuncId) : a = b ↔ a.id = b.id := by
  cases a; cases b; simp

/-! ### Monadic `Except` / `Option` & Eval Inversion Rules -/

@[slinky_inv]
theorem except_bind_eq_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {r : β} :
    Except.bind x f = .ok r ↔ ∃ a, x = .ok a ∧ f a = .ok r := by
  cases x <;> simp [Except.bind]

@[slinky_inv]
theorem bind_except_eq_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {r : β} :
    (x >>= f) = .ok r ↔ ∃ a, x = .ok a ∧ f a = .ok r := by
  cases x <;> simp [bind, Except.bind]

@[slinky_inv]
theorem except_map_eq_ok {ε α β : Type} {f : α → β} {x : Except ε α} {r : β} :
    Except.map f x = .ok r ↔ ∃ a, x = .ok a ∧ f a = r := by
  cases x <;> simp [Except.map]

@[slinky_inv]
theorem map_except_eq_ok {ε α β : Type} {f : α → β} {x : Except ε α} {r : β} :
    (f <$> x) = .ok r ↔ ∃ a, x = .ok a ∧ f a = r := by
  cases x <;> simp [Functor.map, Except.map]

@[slinky_inv]
theorem option_bind_eq_some {α β : Type} {x : Option α} {f : α → Option β} {r : β} :
    Option.bind x f = some r ↔ ∃ a, x = some a ∧ f a = some r := by
  cases x <;> simp

@[slinky_inv]
theorem bind_option_eq_some {α β : Type} {x : Option α} {f : α → Option β} {r : β} :
    (x >>= f) = some r ↔ ∃ a, x = some a ∧ f a = some r := by
  cases x <;> simp [bind]

@[slinky_inv]
theorem option_map_eq_some {α β : Type} {f : α → β} {x : Option α} {r : β} :
    Option.map f x = some r ↔ ∃ a, x = some a ∧ f a = r := by
  cases x <;> simp

@[slinky_inv]
theorem map_option_eq_some {α β : Type} {f : α → β} {x : Option α} {r : β} :
    (f <$> x) = some r ↔ ∃ a, x = some a ∧ f a = r := by
  cases x <;> simp

@[slinky_inv, grind =]
theorem evalPureInt_eq_ok_iff {fnEnv : PureExprEnv} {env : Env} {e : Expr} {n : Int} :
    evalPureInt fnEnv env e = .ok n ↔ evalPureExpr fnEnv env e = .ok (.int n) := by
  unfold evalPureInt
  cases h : evalPureExpr fnEnv env e with
  | error _ => simp [bind, Except.bind]
  | ok v => cases v <;> simp [bind, Except.bind]

@[slinky_inv, grind =]
theorem evalIntExpr_eq_ok_iff {fnEnv : PureExprEnv} {taskDone : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {e : Expr} {n : Int} :
    evalIntExpr fnEnv taskDone env st e = .ok (n, st') ↔
      evalExpr fnEnv taskDone env st e = .ok (.int n, st') := by
  unfold evalIntExpr
  cases h : evalExpr fnEnv taskDone env st e with
  | error _ => simp [bind, Except.bind]
  | ok p => rcases p with ⟨v, s⟩; cases v <;> simp [bind, Except.bind]

/-! ### Environment Framing Lemmas -/

@[slinky_frame, grind =]
theorem env_set_same (env : Env) (v : Var) (val : RuntimeVal) :
    (env.set v val) v = some val :=
  Env.set_same env v val

@[slinky_frame, grind =]
theorem env_set_ne (env : Env) {v x : Var} (val : RuntimeVal) (hne : x ≠ v) :
    (env.set v val) x = env x :=
  Env.set_ne env val hne

@[slinky_frame, grind =]
theorem env_lookupBuf_set_same (env : Env) (v : Var) (b : BufferVal) :
    (env.set v (.buf b)).lookupBuf v = some b := by
  simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]

@[slinky_frame, grind =]
theorem env_lookupBuf_set_int_same (env : Env) (v : Var) (n : Int) :
    (env.set v (.int n)).lookupBuf v = none := by
  simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?]

@[slinky_frame, grind =]
theorem env_lookupBuf_set_ne (env : Env) {v x : Var} (val : RuntimeVal) (hne : x ≠ v) :
    (env.set v val).lookupBuf x = env.lookupBuf x := by
  simp [Env.lookupBuf, Env.set_ne env val hne]

@[slinky_frame, grind =]
theorem env_lookupInt_set_same (env : Env) (v : Var) (n : Int) :
    (env.set v (.int n)).lookupInt v = some n := by
  simp [Env.lookupInt, Env.set_same, RuntimeVal.asInt?]

@[slinky_frame, grind =]
theorem env_lookupInt_set_ne (env : Env) {v x : Var} (val : RuntimeVal) (hne : x ≠ v) :
    (env.set v val).lookupInt x = env.lookupInt x := by
  simp [Env.lookupInt, Env.set_ne env val hne]

@[slinky_frame, grind =]
theorem env_lookupBuf_eq_some_iff {env : Env} {v : Var} {b : BufferVal} :
    env.lookupBuf v = some b ↔ env v = some (.buf b) := by
  unfold Env.lookupBuf
  cases hv : env v with
  | none => simp
  | some rv => cases rv <;> simp [RuntimeVal.asBuf?]

@[slinky_frame, grind =]
theorem env_lookupInt_eq_some_iff {env : Env} {v : Var} {n : Int} :
    env.lookupInt v = some n ↔ env v = some (.int n) := by
  unfold Env.lookupInt
  cases hv : env v with
  | none => simp
  | some rv => cases rv <;> simp [RuntimeVal.asInt?]

theorem env_eq_some_buf_of_lookupBuf {env : Env} {v : Var} {b : BufferVal}
    (h : env.lookupBuf v = some b) : env v = some (.buf b) :=
  env_lookupBuf_eq_some_iff.mp h

theorem env_eq_some_int_of_lookupInt {env : Env} {v : Var} {n : Int}
    (h : env.lookupInt v = some n) : env v = some (.int n) :=
  env_lookupInt_eq_some_iff.mp h

/-! ### Heap Framing Lemmas -/

@[slinky_frame, aesop safe (rule_sets := [SlinkyFrame])]
theorem heap_sameOutside_refl (modified : List AllocId) (h : Heap) :
    Heap.SameOutside modified h h :=
  Heap.sameOutside_refl modified h

@[aesop unsafe (rule_sets := [SlinkyFrame])]
theorem heap_sameOutside_trans {modified : List AllocId} {h₁ h₂ h₃ : Heap}
    (h12 : Heap.SameOutside modified h₁ h₂) (h23 : Heap.SameOutside modified h₂ h₃) :
    Heap.SameOutside modified h₁ h₃ :=
  Heap.sameOutside_trans h12 h23

theorem heap_sameOutside_mono {m₁ m₂ : List AllocId} {h₁ h₂ : Heap}
    (hsub : ∀ id, id ∈ m₁ → id ∈ m₂) (h : Heap.SameOutside m₁ h₁ h₂) :
    Heap.SameOutside m₂ h₁ h₂ :=
  Heap.sameOutside_mono hsub h

theorem heap_get?_of_sameOutside {modified : List AllocId} {h₁ h₂ : Heap}
    (hSO : Heap.SameOutside modified h₁ h₂) {id : AllocId} {a : Alloc}
    (hNotMem : id ∉ modified) (hGet : h₁.get? id = some a) :
    h₂.get? id = some a :=
  hSO id a hNotMem hGet

theorem heap_readBuf_of_sameOutside {modified : List AllocId} {h₁ h₂ : Heap}
    (hSO : Heap.SameOutside modified h₁ h₂) {b : BufferVal}
    (hDisj : ∀ id, b.backing = .alloc id → id ∉ modified)
    (hExists : ∀ id, b.backing = .alloc id → (h₁.get? id).isSome = true) (c : Coord) :
    h₂.readBuf b c = h₁.readBuf b c := by
  unfold Heap.readBuf
  split
  · rfl
  · cases hbk : b.backing with
    | none => rfl
    | const _ => rfl
    | alloc id =>
      have hEx := hExists id hbk
      cases hg : h₁.get? id with
      | none => simp [hg] at hEx
      | some a =>
        have hg2 := hSO id a (hDisj id hbk) hg
        simp [hg, hg2]

theorem heap_isLive_of_sameOutside {modified : List AllocId} {h₁ h₂ : Heap}
    (hSO : Heap.SameOutside modified h₁ h₂) {id : AllocId}
    (hNotMem : id ∉ modified) (hLive : h₁.isLive id = true) :
    h₂.isLive id = true := by
  unfold Heap.isLive at hLive ⊢
  cases hg : h₁.get? id with
  | none => simp [hg] at hLive
  | some a => rw [hSO id a hNotMem hg]; simpa [hg] using hLive

/-! ### `lookupBuffers` & Shared `List.mapM` Lemmas -/

@[slinky_frame]
theorem lookupBuffers_nil (env : Env) :
    lookupBuffers env [] = .ok [] := rfl

@[slinky_frame]
theorem lookupBuffers_cons_map (env : Env) (v : Var) (rest : List Var) :
    lookupBuffers env (v :: rest) =
      (match env.lookupBuf v with
       | some b => (lookupBuffers env rest).map (b :: ·)
       | none => .error (.unboundVar v)) := by
  unfold lookupBuffers
  rw [List.mapM_cons]
  cases h : env.lookupBuf v with
  | none => rfl
  | some b =>
    cases hr : List.mapM (fun v => match env.lookupBuf v with | some b => Except.ok b | none => Except.error (EvalError.unboundVar v)) rest <;> rfl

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
    rw [lookupBuffers_cons_map]
    constructor
    · intro h
      cases h1 : env.lookupBuf v with
      | none => simp [h1] at h
      | some b0 =>
        simp only [h1] at h
        cases h2 : lookupBuffers env rest with
        | error _ => simp [h2, Except.map] at h
        | ok brest =>
          simp only [h2, Except.map, Except.ok.injEq] at h; subst h
          obtain ⟨hlenR, hallR⟩ := lookupBuffers_ok_iff.mp h2
          refine ⟨by simp [hlenR], fun i w b hw hb => ?_⟩
          cases i with
          | zero => simp at hw hb; subst hw; subst hb; exact h1
          | succ i' => exact hallR i' w b hw hb
    · rintro ⟨hlen, hall⟩
      cases bufs with
      | nil => simp at hlen
      | cons b0 brest =>
        have h1 : env.lookupBuf v = some b0 := hall 0 v b0 rfl rfl
        have h2 : lookupBuffers env rest = .ok brest :=
          lookupBuffers_ok_iff.mpr ⟨by simpa using hlen, fun i w b hw hb => hall (i + 1) w b hw hb⟩
        simp [h1, h2, Except.map]

theorem lookupBuffers_ok_getElem? {env : Env} {vs : List Var} {bs : List BufferVal}
    (h : lookupBuffers env vs = .ok bs) :
    bs.length = vs.length ∧
    ∀ (i : Nat) (v : Var) (b : BufferVal),
      vs[i]? = some v → bs[i]? = some b → env.lookupBuf v = some b :=
  lookupBuffers_ok_iff.mp h

theorem lookupBuffers_env_congr_shared {env₁ env₂ : Env} :
    ∀ {vs : List Var},
      (∀ v ∈ vs, env₁.lookupBuf v = env₂.lookupBuf v) →
      lookupBuffers env₁ vs = lookupBuffers env₂ vs
  | [], _ => rfl
  | v :: rest, hAg => by
    rw [lookupBuffers_cons_map, lookupBuffers_cons_map, hAg v List.mem_cons_self,
      lookupBuffers_env_congr_shared (fun w hw => hAg w (List.mem_cons_of_mem v hw))]

theorem list_mapM_option_eq_some_iff {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM f = some ys ↔
        ys.length = xs.length ∧
        ∀ (i : Nat) (x : α) (y : β), xs[i]? = some x → ys[i]? = some y → f x = some y
  | [], ys => by
    cases ys <;> simp [List.mapM_nil, pure]
  | x :: xs, ys => by
    rw [List.mapM_cons]
    constructor
    · intro h
      cases hfx : f x with
      | none => simp [hfx, bind, Option.bind] at h
      | some y =>
        simp only [hfx, bind, Option.bind] at h
        cases hxs : xs.mapM f with
        | none => simp [hxs] at h
        | some ys' =>
          simp only [hxs, pure, Option.some.injEq] at h
          subst h
          have ih := (list_mapM_option_eq_some_iff (f := f)).mp hxs
          refine ⟨by simp [ih.1], fun i a b ha hb => ?_⟩
          cases i with
          | zero => simp at ha hb; subst ha; subst hb; exact hfx
          | succ j => exact ih.2 j a b ha hb
    · rintro ⟨hLen, hGet⟩
      cases ys with
      | nil => simp at hLen
      | cons y ys' =>
        have hfx : f x = some y := hGet 0 x y rfl rfl
        have hxs : xs.mapM f = some ys' :=
          (list_mapM_option_eq_some_iff (f := f)).mpr
            ⟨by simpa using hLen, fun j a b ha hb => hGet (j + 1) a b ha hb⟩
        simp [hfx, hxs, bind, Option.bind, pure]

theorem list_mapM_except_ok_iff {α β ε : Type} {f : α → Except ε β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM f = .ok ys ↔
        ys.length = xs.length ∧ ∀ (i : Nat) (x : α) (y : β), xs[i]? = some x → ys[i]? = some y → f x = .ok y
  | [], ys => by
    cases ys with
    | nil => simp [List.mapM_nil, pure, Except.pure]
    | cons _ _ => simp [List.mapM_nil, pure, Except.pure]
  | x :: xs, ys => by
    rw [List.mapM_cons]
    constructor
    · intro h
      cases hfx : f x with
      | error e => simp [hfx, bind, Except.bind] at h
      | ok y =>
        simp only [hfx, bind, Except.bind] at h
        cases hxs : xs.mapM f with
        | error e => simp [hxs] at h
        | ok ys' =>
          simp only [hxs, pure, Except.pure, Except.ok.injEq] at h
          subst h
          have ih := (list_mapM_except_ok_iff (f := f)).mp hxs
          refine ⟨by simp [ih.1], fun i a b ha hb => ?_⟩
          cases i with
          | zero => simp at ha hb; subst ha; subst hb; exact hfx
          | succ j => exact ih.2 j a b ha hb
    · rintro ⟨hLen, hGet⟩
      cases ys with
      | nil => simp at hLen
      | cons y ys' =>
        have hfx : f x = .ok y := hGet 0 x y rfl rfl
        have hxs : xs.mapM f = .ok ys' :=
          (list_mapM_except_ok_iff (f := f)).mpr
            ⟨by simpa using hLen, fun j a b ha hb => hGet (j + 1) a b ha hb⟩
        simp [hfx, hxs, bind, Except.bind, pure, Except.pure]

theorem list_mapM_map_except {α β γ ε : Type} (f : β → Except ε γ) (g : α → β) :
    ∀ (xs : List α), (xs.map g).mapM f = xs.mapM (fun a => f (g a))
  | [] => rfl
  | x :: xs => by
    simp only [List.map_cons, List.mapM_cons]
    rw [list_mapM_map_except f g xs]

/-! ### Shared `List.Nodup` Helpers -/

theorem list_nodup_zipIdx {α : Type _} (l : List α) (n : Nat) : (l.zipIdx n).Nodup := by
  rw [List.nodup_iff_injective_getElem]
  intro ⟨i, hi⟩ ⟨j, hj⟩ heq
  simp only [List.getElem_zipIdx, Prod.mk.injEq] at heq
  exact Fin.ext (by dsimp only at heq ⊢; omega)

theorem nodup_getElem?_inj {α : Type _} {xs : List α} (hnd : xs.Nodup) {i j : Nat} {x : α}
    (hi : xs[i]? = some x) (hj : xs[j]? = some x) : i = j := by
  obtain ⟨hi', hxi⟩ := List.getElem?_eq_some_iff.mp hi
  obtain ⟨hj', hxj⟩ := List.getElem?_eq_some_iff.mp hj
  exact (hnd.getElem_inj_iff (hi := hi') (hj := hj')).mp (hxi.trans hxj.symm)

@[grind →]
theorem list_all_mem {α : Type _} {xs : List α} {p : α → Bool}
    (hAll : xs.all p = true) {x : α} (hx : x ∈ xs) : p x = true :=
  List.all_eq_true.mp hAll x hx

@[grind →]
theorem list_mem_of_getElem? {α : Type _} {xs : List α} {i : Nat} {x : α}
    (h : xs[i]? = some x) : x ∈ xs :=
  List.mem_of_getElem? h

@[grind →]
theorem list_mem_of_find?_eq_some {α : Type _} {xs : List α} {p : α → Bool} {x : α}
    (h : xs.find? p = some x) : x ∈ xs :=
  List.mem_of_find?_eq_some h

@[grind →]
theorem list_find?_pred_of_eq_some {α : Type _} {xs : List α} {p : α → Bool} {x : α}
    (h : xs.find? p = some x) : p x = true :=
  List.find?_some h

theorem list_find?_eq_some_of_nodup_key {α κ : Type _} [BEq κ] [LawfulBEq κ]
    {key : α → κ} {xs : List α} (hnd : (xs.map key).Nodup) {k : κ} {x : α} :
    xs.find? (fun a => key a == k) = some x ↔ x ∈ xs ∧ key x = k := by
  constructor
  · intro h
    exact ⟨List.mem_of_find?_eq_some h, beq_iff_eq.mp (List.find?_some (p := fun a => key a == k) h)⟩
  · rintro ⟨hmem, hkey⟩
    induction xs with
    | nil => cases hmem
    | cons y ys ih =>
      simp only [List.map_cons, List.nodup_cons] at hnd
      simp only [List.find?_cons]
      rcases List.mem_cons.mp hmem with rfl | hmem'
      · simp [hkey]
      · have hne : key y ≠ k := fun heq => hnd.1 (List.mem_map.mpr ⟨x, hmem', hkey.trans heq.symm⟩)
        simp [beq_false_of_ne hne, ih hnd.2 hmem']

theorem evalPureBox_eq_ok_iff {fnEnv : PureExprEnv} {env : Env}
    {box : BoxExpr} {ivs : List (Option Int × Option Int)} :
    evalPureBox fnEnv env box = .ok ivs ↔
      ivs.length = box.length ∧
      ∀ (i : Nat) (iv : IntervalExpr) (eiv : Option Int × Option Int),
        box[i]? = some iv → ivs[i]? = some eiv → evalPureInterval fnEnv env iv = .ok eiv :=
  list_mapM_except_ok_iff

/-! ### `LoopNest.Ancestor` Automation Rules -/

@[slinky_safe, grind ., aesop safe (rule_sets := [SlinkySafe])]
theorem loopNest_ancestor_refl (nest : LoopNest) (r : LoopRef) :
    nest.Ancestor r r :=
  LoopNest.Ancestor.refl r

@[aesop unsafe 50% (rule_sets := [SlinkySafe])]
theorem loopNest_ancestor_trans {nest : LoopNest} {a b c : LoopRef}
    (hab : nest.Ancestor a b) (hbc : nest.Ancestor b c) :
    nest.Ancestor a c :=
  LoopNest.Ancestor.trans hab hbc

end Slinky.Builder
