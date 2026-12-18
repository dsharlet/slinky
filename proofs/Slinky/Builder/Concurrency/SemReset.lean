/-
Initial-semaphore reset (`noFailTrace_preWrapPipe_empty_sems`): proves that every
semaphore waited on or signaled during execution of `preWrapPipe` was initialized by
`semaphoreInit` earlier along the execution, so replacing the initial semaphore map
`st₀.sems` with `Semaphores.empty` preserves the exact trace, final task array, and
final heap.
-/

module

public import Slinky.Builder.Concurrency.PreWrapProps
public import Slinky.Builder.Concurrency.StepInv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure Semaphore Pair Evaluation & `SemReadyStmt` -/

section SemReadyDefs

/-- Two semaphore maps agree on every pointer in `P`. -/
def SemsAgreeOn (P : BufPtr → Prop) (s₁ s₂ : Semaphores) : Prop :=
  ∀ p, P p → s₁ p = s₂ p

/-- Pure pointer evaluation via `evalPureExpr`. -/
def evalPurePtr (fnEnv : PureExprEnv) (env : Env) (e : Expr) : Option BufPtr :=
  match evalPureExpr fnEnv env e with
  | .ok (.ptr (some p)) => some p
  | _ => none

/-- Pure evaluation of `(ptr, count)` semaphore argument lists, matching `evalSemPairs`. -/
def evalSemPairsPure (fnEnv : PureExprEnv) (env : Env) :
    List (Option Expr) → Except EvalError (List (BufPtr × Int))
  | [] => .ok []
  | some semE :: countE? :: rest => do
    let p ← match evalPureExpr fnEnv env semE with
      | .ok (.ptr (some p)) => .ok p
      | .ok _ => .error (.typeMismatch "semaphore expects non-null pointer")
      | .error e => .error e
    let c ← match countE? with
      | none => .ok 1
      | some ce => evalPureInt fnEnv env ce
    let rs ← evalSemPairsPure fnEnv env rest
    .ok ((p, c) :: rs)
  | _ => .error (.badIntrinsicArgs .semaphoreWait)

private theorem evalSemPairs_eq_pure {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st : RuntimeState} {fn : Intrinsic} :
    ∀ {xs : List (Option Expr)}, isPureExprOptList xs = true →
      ∀ {pairs st'}, evalSemPairs fnEnv td env st fn xs = .ok (pairs, st') →
        evalSemPairsPure fnEnv env xs = .ok pairs ∧ st' = st
  | [], _, _, _, h => by simp [evalSemPairs] at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
  | [none], _, _, _, h | [some _], _, _, _, h | none :: _ :: _, _, _, _, h => by
    simp [evalSemPairs] at h
  | some semE :: cntE? :: rest, hp, pairs, st', h => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalSemPairs, bind, Except.bind] at h
    cases he : evalExpr fnEnv td env st semE with
    | error _ => rw [he] at h; cases h
    | ok v =>
      rcases v with ⟨sv, st₁⟩; rw [he] at h; dsimp only at h
      obtain ⟨hP, hSt1⟩ := (evalExpr_of_pure_ok_iff hp.1).mp he; rw [hSt1] at h
      cases sv with
      | ptr op =>
        cases op with
        | none => cases h
        | some p =>
          dsimp only at h
          cases cntE? with
          | none =>
            simp only [isPureExprOptList] at hp; dsimp only at h
            cases hr : evalSemPairs fnEnv td env st fn rest with
            | error _ => rw [hr] at h; cases h
            | ok r =>
              rcases r with ⟨rP, st₃⟩; rw [hr] at h; simp only [Except.ok.injEq, Prod.mk.injEq] at h
              rcases h with ⟨rfl, rfl⟩
              obtain ⟨hPR, hSt3⟩ := evalSemPairs_eq_pure hp.2 hr
              exact ⟨by simp [evalSemPairsPure, hP, hPR, bind, Except.bind], hSt3⟩
          | some ce =>
            simp only [isPureExprOptList, Bool.and_eq_true] at hp; dsimp only at h
            cases hc : evalExpr fnEnv td env st ce with
            | error _ => rw [hc] at h; cases h
            | ok cv =>
              rcases cv with ⟨cval, st₂⟩; rw [hc] at h; dsimp only at h
              obtain ⟨hPc, hSt2⟩ := (evalExpr_of_pure_ok_iff hp.2.1).mp hc; rw [hSt2] at h
              cases cval with
              | int n =>
                dsimp only at h
                cases hr : evalSemPairs fnEnv td env st fn rest with
                | error _ => rw [hr] at h; cases h
                | ok r =>
                  rcases r with ⟨rP, st₃⟩; rw [hr] at h; simp only [Except.ok.injEq, Prod.mk.injEq] at h
                  rcases h with ⟨rfl, rfl⟩
                  obtain ⟨hPR, hSt3⟩ := evalSemPairs_eq_pure hp.2.2 hr
                  exact ⟨by simp [evalSemPairsPure, hP, evalPureInt_eq_ok_iff.mpr hPc, hPR, bind, Except.bind], hSt3⟩
              | _ => cases h
      | _ => cases h

private theorem evalSemPairs_retarget {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st' : RuntimeState} {fn : Intrinsic} {xs : List (Option Expr)} {pairs : List (BufPtr × Int)}
    (hp : isPureExprOptList xs = true)
    (h : evalSemPairs fnEnv td env st fn xs = .ok (pairs, st')) (sems₂ : Semaphores) :
    evalSemPairs fnEnv td env { st with sems := sems₂ } fn xs = .ok (pairs, { st with sems := sems₂ }) := by
  have hPure := (evalSemPairs_eq_pure hp h).1
  clear h st'
  exact go xs hp hPure
where
  go : ∀ (ys : List (Option Expr)) {ps : List (BufPtr × Int)},
      isPureExprOptList ys = true → evalSemPairsPure fnEnv env ys = .ok ps →
      evalSemPairs fnEnv td env { st with sems := sems₂ } fn ys = .ok (ps, { st with sems := sems₂ })
    | [], ps, _, hP => by simp [evalSemPairsPure] at hP; subst ps; simp [evalSemPairs]
    | [none], _, _, hP | [some _], _, _, hP | none :: _ :: _, _, _, hP => by simp [evalSemPairsPure] at hP
    | some semE :: cntE? :: rest, ps, hpY, hP => by
      simp only [isPureExprOptList, Bool.and_eq_true] at hpY
      simp only [evalSemPairsPure, bind, Except.bind] at hP
      cases he : evalPureExpr fnEnv env semE with
      | error _ => rw [he] at hP; cases hP
      | ok sv =>
        rw [he] at hP; cases sv with
        | ptr op =>
          cases op with
          | none => cases hP
          | some p =>
            dsimp only at hP
            have hEv1 := (evalExpr_of_pure_ok_iff (td := td) (st := { st with sems := sems₂ }) hpY.1).mpr ⟨he, rfl⟩
            cases cntE? with
            | none =>
              simp only [isPureExprOptList] at hpY; dsimp only at hP
              cases hr : evalSemPairsPure fnEnv env rest with
              | error _ => rw [hr] at hP; cases hP
              | ok rP =>
                rw [hr, Except.ok.injEq] at hP; subst ps
                have hR := go rest hpY.2 hr
                simp [evalSemPairs, hEv1, hR, bind, Except.bind]
            | some ce =>
              simp only [isPureExprOptList, Bool.and_eq_true] at hpY; dsimp only at hP
              cases hc : evalPureInt fnEnv env ce with
              | error _ => rw [hc] at hP; cases hP
              | ok n =>
                rw [hc] at hP; dsimp only at hP
                cases hr : evalSemPairsPure fnEnv env rest with
                | error _ => rw [hr] at hP; cases hP
                | ok rP =>
                  rw [hr, Except.ok.injEq] at hP; subst ps
                  have hEv2 := (evalExpr_of_pure_ok_iff (td := td) (st := { st with sems := sems₂ }) hpY.2.1).mpr ⟨evalPureInt_eq_ok_iff.mp hc, rfl⟩
                  have hR := go rest hpY.2.2 hr
                  simp [evalSemPairs, hEv1, hEv2, hR, bind, Except.bind]
        | _ => cases hP

/-- Check whether `s` is a pure positivity check `.check (.lt (.const 0) e)`. -/
def checkPosExpr : Stmt → Option Expr
  | .check (.binOp .lt (.const 0) e) => if isPureExpr e then some e else none
  | _ => none

/-- Post-fact established when `s` finishes cleanly via `NoFailStep`. -/
def CheckPosPost (fnEnv : PureExprEnv) (env : Env) (s : Stmt) : Prop :=
  ∀ e, checkPosExpr s = some e → ∃ v : Int, evalPureInt fnEnv env e = .ok v ∧ 0 < v

-- Pointers guaranteed to have been `semaphoreInit`-ed whenever `s` / `xs` completes `.returnOk`.
mutual
def stmtGuaranteedInits (fnEnv : PureExprEnv) (env : Env) : Stmt → BufPtr → Prop
  | .check (.intrinsic .semaphoreInit [some ptrE, _]) =>
      fun p => evalPurePtr fnEnv env ptrE = some p
  | .block xs => listGuaranteedInits fnEnv env xs
  | .loop sym (.const 1) ⟨some (.const 0), some hiE⟩ (some (.const 1)) body =>
      fun p => ∃ hi : Int, evalPureInt fnEnv env hiE = .ok hi ∧
        ∃ c : Int, 0 ≤ c ∧ c ≤ hi ∧ stmtGuaranteedInits fnEnv (env.set sym (.int c)) body p
  | _ => fun _ => False

def listGuaranteedInits (fnEnv : PureExprEnv) (env : Env) : List Stmt → BufPtr → Prop
  | [] => fun _ => False
  | s :: rest => fun p => stmtGuaranteedInits fnEnv env s p ∨ listGuaranteedInits fnEnv env rest p
end

private theorem listGuaranteedInits_iff {fnEnv : PureExprEnv} {env : Env} {p : BufPtr} :
    ∀ {xs : List Stmt}, listGuaranteedInits fnEnv env xs p ↔ ∃ s ∈ xs, stmtGuaranteedInits fnEnv env s p
  | [] => ⟨False.elim, fun ⟨_, h, _⟩ => nomatch h⟩
  | s :: rest => by
    simp only [listGuaranteedInits, listGuaranteedInits_iff, List.mem_cons, exists_eq_or_imp]

def loopItersGuaranteedInits (fnEnv : PureExprEnv) (env : Env) (sym : Var)
    (body : Stmt) (iters : List Int) (p : BufPtr) : Prop :=
  ∃ i ∈ iters, stmtGuaranteedInits fnEnv (env.set sym (.int i)) body p

/-- Exact `BufferVal` constructed by `Heap.alloc` for a given `id`, `dims`, `elemSize`. -/
def mkAllocBuf (id : AllocId) (dims : List DimVal) (elemSize : Int) : BufferVal :=
  { backing := .alloc id, elemSize := elemSize, dims := dims, coordMap := CoordMap.identity dims.length }

def SemReadyLoopIters (fnEnv : PureExprEnv) (P : (BufPtr → Prop) → Env → Prop)
    (env : Env) (sym : Var) (body : Stmt) : (BufPtr → Prop) → List Int → Prop
  | _, [] => True
  | I, i :: rest =>
      P I (env.set sym (.int i)) ∧
      SemReadyLoopIters fnEnv P env sym body
        (fun p => I p ∨ stmtGuaranteedInits fnEnv (env.set sym (.int i)) body p) rest

-- Compositional init-before-use predicate (structural on `Stmt` / `List Stmt`).
mutual
/-- Compositional init-before-use predicate on a `Stmt`. -/
def SemReadyStmt (fnEnv : PureExprEnv) (I : BufPtr → Prop) (env : Env) : Stmt → Prop
  | .nop => True
  | .callStmt _ _ _ scalars _ => isPureExprList scalars = true
  | .copyStmt _ _ srcX _ _ _ => isPureExprList srcX = true
  | .check cond =>
      isPureExpr cond = true ∨
      match cond with
      | .intrinsic .semaphoreInit [some ptrE, cntE?] => isPureExpr ptrE = true ∧ isPureOptExpr cntE? = true
      | .intrinsic .semaphoreWait args =>
          isPureExprOptList args = true ∧
          ∀ pairs, evalSemPairsPure fnEnv env args = .ok pairs → ∀ p ∈ pairs, I p.1
      | .intrinsic .semaphoreSignal args =>
          isPureExprOptList args = true ∧
          ∀ pairs, evalSemPairsPure fnEnv env args = .ok pairs → ∀ p ∈ pairs, I p.1
      | _ => False
  | .letStmt lets body isCl _ _ =>
      isCl = false ∧ isPureExprLets lets = true ∧
      ∀ env' st, evalLetExprBindings fnEnv (fun _ => true) env st lets = .ok (env', st) →
        SemReadyStmt fnEnv I (applyLetEnv lets env' isCl) body
  | .block xs => SemReadyList fnEnv I env xs
  | .loop sym mw bounds step? body =>
      isPureExpr mw = true ∧ isPureIntervalExpr bounds = true ∧ isPureOptExpr step? = true ∧
      ∀ mwV iv step iters,
        evalPureInt fnEnv env mw = .ok mwV →
        evalPureInterval fnEnv env bounds = .ok (some iv.min, some iv.max) →
        (match step? with | none => step = 1 | some e => evalPureInt fnEnv env e = .ok step) →
        loopIters iv step = some iters →
        SemReadyLoopIters fnEnv (fun I' e' => SemReadyStmt fnEnv I' e' body) env sym body I iters ∧
        (mwV > 1 → iters.length > 1 → ∀ i ∈ iters, SemReadyStmt fnEnv I (env.set sym (.int i)) body)
  | .allocate sym _ es dims body =>
      isPureExpr es = true ∧ dims.all isPureDimExpr = true ∧
      ∀ id elemSize rawDims st,
        evalPureInt fnEnv env es = .ok elemSize →
        evalDimExprs fnEnv (fun _ => true) env st dims 1 DimVal.unfolded = .ok (rawDims, st) →
        elemSize ≥ 0 →
        (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
        SemReadyStmt fnEnv I (env.set sym (.buf (mkAllocBuf id (dropTrailingBroadcasts rawDims) elemSize))) body
  | .makeBuffer sym base? es? dims body =>
      isPureOptExpr base? = true ∧ isPureOptExpr es? = true ∧ dims.all isPureDimExpr = true ∧
      ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .cloneBuffer sym _ body => ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .cropBuffer sym _ bounds body =>
      bounds.all isPureIntervalExpr = true ∧ ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .cropDim sym _ _ bounds body =>
      isPureIntervalExpr bounds = true ∧ ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .sliceBuffer sym _ atC body =>
      isPureExprOptList atC = true ∧ ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .sliceDim sym _ _ atC body =>
      isPureExpr atC = true ∧ ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .transpose sym _ _ body => ∀ b : BufferVal, SemReadyStmt fnEnv I (env.set sym (.buf b)) body
  | .async _ _ _ => False

def SemReadyList (fnEnv : PureExprEnv) (I : BufPtr → Prop) (env : Env) : List Stmt → Prop
  | [] => True
  | s :: rest =>
      SemReadyStmt fnEnv I env s ∧
      (CheckPosPost fnEnv env s →
        SemReadyList fnEnv (fun p => I p ∨ stmtGuaranteedInits fnEnv env s p) env rest)
end

private theorem semReadyLoopIters_mono {fnEnv : PureExprEnv}
    {P Q : (BufPtr → Prop) → Env → Prop}
    (hPQ : ∀ (I J : BufPtr → Prop) (e : Env), (∀ p, I p → J p) → P I e → Q J e)
    {env : Env} {sym : Var} {body : Stmt} :
    ∀ {iters : List Int} {I J : BufPtr → Prop},
      (∀ p, I p → J p) →
      SemReadyLoopIters fnEnv P env sym body I iters →
      SemReadyLoopIters fnEnv Q env sym body J iters
  | [], _, _, _, _ => trivial
  | i :: _, I, J, hIJ, ⟨h1, h2⟩ =>
    ⟨hPQ I J _ hIJ h1, semReadyLoopIters_mono (I := fun p => I p ∨ stmtGuaranteedInits fnEnv (env.set sym (.int i)) body p)
      (J := fun p => J p ∨ stmtGuaranteedInits fnEnv (env.set sym (.int i)) body p)
      hPQ (fun p hp => hp.elim (fun h => Or.inl (hIJ p h)) Or.inr) h2⟩

private theorem semReady_mono {fnEnv : PureExprEnv} :
    (∀ s {I J env}, (∀ p, I p → J p) → SemReadyStmt fnEnv I env s → SemReadyStmt fnEnv J env s) ∧
    (∀ xs {I J env}, (∀ p, I p → J p) → SemReadyList fnEnv I env xs → SemReadyList fnEnv J env xs) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ {I J env}, (∀ p, I p → J p) → SemReadyStmt fnEnv I env s → SemReadyStmt fnEnv J env s) ∧
      (∀ xs, sizeOf xs ≤ n → ∀ {I J env}, (∀ p, I p → J p) → SemReadyList fnEnv I env xs → SemReadyList fnEnv J env xs) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun xs => (this (sizeOf xs)).2 xs le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle I J env hIJ h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | async _ _ _ => exact h
      | check cond =>
        simp only [SemReadyStmt] at h ⊢
        rcases h with hp | hS
        · exact Or.inl hp
        · right; cases cond with
          | intrinsic fn args =>
            cases fn with
            | semaphoreInit =>
              rcases args with _ | ⟨_ | _, _ | ⟨_, _ | _⟩⟩ <;> exact hS
            | semaphoreWait | semaphoreSignal => exact ⟨hS.1, fun ps hps p hp => hIJ _ (hS.2 ps hps p hp)⟩
            | _ => exact hS
          | _ => exact hS
      | letStmt _ body _ _ _ => exact ⟨h.1, h.2.1, fun e' st hL => (ih _ (by simp at hle; omega)).1 body le_rfl hIJ (h.2.2 e' st hL)⟩
      | block xs => exact (ih _ (by simp at hle; omega)).2 xs le_rfl hIJ h
      | loop sym _ _ _ body =>
        refine ⟨h.1, h.2.1, h.2.2.1, fun mwV iv stp its h1 h2 h3 h4 => ?_⟩
        obtain ⟨hSeq, hPar⟩ := h.2.2.2 mwV iv stp its h1 h2 h3 h4
        exact ⟨semReadyLoopIters_mono (P := fun I' e' => SemReadyStmt fnEnv I' e' body)
            (Q := fun I' e' => SemReadyStmt fnEnv I' e' body)
            (fun _ _ e hSub => (ih _ (by simp at hle; omega)).1 body le_rfl (env := e) hSub) hIJ hSeq,
          fun hm hl i hi => (ih _ (by simp at hle; omega)).1 body le_rfl hIJ (hPar hm hl i hi)⟩
      | allocate _ _ _ _ body =>
        exact ⟨h.1, h.2.1, fun id es rd st h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hIJ (h.2.2 id es rd st h1 h2 h3 h4)⟩
      | makeBuffer _ _ _ _ body =>
        exact ⟨h.1, h.2.1, h.2.2.1, fun b => (ih _ (by simp at hle; omega)).1 body le_rfl hIJ (h.2.2.2 b)⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact fun b => (ih _ (by simp at hle; omega)).1 body le_rfl hIJ (h b)
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        exact ⟨h.1, fun b => (ih _ (by simp at hle; omega)).1 body le_rfl hIJ (h.2 b)⟩
    · intro xs hle I J env hIJ h
      cases xs with
      | nil => trivial
      | cons s rest =>
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hIJ h.1,
          fun hp => (ih _ (by simp at hle; omega)).2 rest le_rfl (fun p hp' => hp'.elim (Or.inl ∘ hIJ p) Or.inr) (h.2 hp)⟩

private theorem semReadyLoopIters_of_forall {fnEnv : PureExprEnv} {env : Env} {sym : Var} {body : Stmt} :
    ∀ {iters : List Int} {I : BufPtr → Prop},
      (∀ i ∈ iters, SemReadyStmt fnEnv I (env.set sym (.int i)) body) →
      SemReadyLoopIters fnEnv (fun I' e' => SemReadyStmt fnEnv I' e' body) env sym body I iters
  | [], _, _ => trivial
  | i :: _, _, h =>
    ⟨h i List.mem_cons_self,
      semReadyLoopIters_of_forall fun j hj =>
        semReady_mono.1 body (fun _ => Or.inl) (h j (List.mem_cons_of_mem _ hj))⟩

private theorem semReadyList_of_forall {fnEnv : PureExprEnv} {env : Env} :
    ∀ {xs : List Stmt} {I : BufPtr → Prop},
      (∀ s ∈ xs, SemReadyStmt fnEnv I env s) → SemReadyList fnEnv I env xs
  | [], _, _ => trivial
  | s :: _, _, h =>
    ⟨h s List.mem_cons_self, fun _ =>
      semReadyList_of_forall fun u hu => semReady_mono.1 u (fun _ => Or.inl) (h u (List.mem_cons_of_mem _ hu))⟩

private theorem semReadyStmt_of_pureSeq {fnEnv : PureExprEnv} :
    (∀ s {I env}, stmtIsPureSeq s = true → stmtHasNoClosures s = true → SemReadyStmt fnEnv I env s) ∧
    (∀ xs {I env}, stmtListIsPureSeq xs = true → stmtListHasNoClosures xs = true → SemReadyList fnEnv I env xs) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ {I env}, stmtIsPureSeq s = true → stmtHasNoClosures s = true → SemReadyStmt fnEnv I env s) ∧
      (∀ xs, sizeOf xs ≤ n → ∀ {I env}, stmtListIsPureSeq xs = true → stmtListHasNoClosures xs = true → SemReadyList fnEnv I env xs) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun xs => (this (sizeOf xs)).2 xs le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle I env hP hNC
      cases s with
      | nop => trivial
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => exact hP
      | check _ => exact Or.inl hP
      | async _ _ _ => simp [stmtIsPureSeq] at hP
      | block xs => exact (ih _ (by simp at hle; omega)).2 xs le_rfl hP hNC
      | letStmt _ body isCl _ _ =>
        simp only [stmtIsPureSeq, stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hP hNC
        exact ⟨hNC.1, hP.1, fun _ _ _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC.2⟩
      | loop _ _ _ _ body =>
        simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
        refine ⟨hP.1.1.1, hP.1.1.2, hP.1.2, fun _ _ _ _ _ _ _ _ => ?_⟩
        exact ⟨semReadyLoopIters_of_forall fun _ _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC,
          fun _ _ _ _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC⟩
      | allocate _ _ _ _ body =>
        simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
        exact ⟨hP.1.1, hP.1.2, fun _ _ _ _ _ _ _ _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC⟩
      | makeBuffer _ _ _ _ body =>
        simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
        exact ⟨hP.1.1.1, hP.1.1.2, hP.1.2, fun _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact fun _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP hNC
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
        exact ⟨hP.1, fun _ => (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC⟩
    · intro xs hle I env hP hNC
      cases xs with
      | nil => trivial
      | cons s rest =>
        simp only [stmtListIsPureSeq, stmtListHasNoClosures, Bool.and_eq_true] at hP hNC
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hP.1 hNC.1,
          fun _ => (ih _ (by simp at hle; omega)).2 rest le_rfl hP.2 hNC.2⟩

private theorem semReadyList_append {fnEnv : PureExprEnv} {env : Env} :
    ∀ {xs ys : List Stmt} {I : BufPtr → Prop},
      SemReadyList fnEnv I env xs →
      ((∀ s ∈ xs, CheckPosPost fnEnv env s) →
        SemReadyList fnEnv (fun p => I p ∨ listGuaranteedInits fnEnv env xs p) env ys) →
      SemReadyList fnEnv I env (xs ++ ys)
  | [], _, _, _, hY =>
    semReady_mono.2 _ (fun p hp => hp.elim id False.elim) (hY (fun _ h => by cases h))
  | x :: xr, ys, I, ⟨hX, hXr⟩, hY => by
    refine ⟨hX, fun hpX => semReadyList_append (hXr hpX) fun hpXr => ?_⟩
    refine semReady_mono.2 _ (fun p hp => ?_) (hY fun s hs =>
      (List.mem_cons.mp hs).elim (fun e => e ▸ hpX) (hpXr s))
    rcases hp with hI | hL
    · exact Or.inl (Or.inl hI)
    · rcases hL with h1 | h2
      · exact Or.inl (Or.inr h1)
      · exact Or.inr h2

private theorem semReadyStmt_mkBlock {fnEnv : PureExprEnv} {I : BufPtr → Prop} {env : Env}
    {xs : List Stmt} (h : SemReadyList fnEnv I env xs) :
    SemReadyStmt fnEnv I env (Stmt.mkBlock xs) := by
  have hFlat : ∀ (f : Stmt → List Stmt),
      f .nop = [] → (∀ zs, f (.block zs) = zs) →
      (∀ s, (s ≠ .nop) → (∀ zs, s ≠ .block zs) → f s = [s]) →
      ∀ (ys : List Stmt) (I0 : BufPtr → Prop), SemReadyList fnEnv I0 env ys →
        SemReadyList fnEnv I0 env (ys.flatMap f) := by
    intro f hNop hBlk hOther ys; induction ys with
    | nil => intro _ _; trivial
    | cons y yr ih =>
      intro I0 ⟨hY, hYr⟩
      simp only [List.flatMap_cons]
      cases y with
      | nop =>
        rw [hNop, List.nil_append]
        have h1 := ih (fun p => I0 p ∨ stmtGuaranteedInits fnEnv env .nop p) (hYr fun _ hc => by cases hc)
        exact semReady_mono.2 _ (fun p hp => hp.elim id False.elim) h1
      | block zs =>
        rw [hBlk zs]
        refine semReadyList_append hY fun _ => ?_
        exact ih _ (hYr fun _ hc => by cases hc)
      | _ =>
        rw [hOther _ (by intro h; cases h) (fun _ h => by cases h), List.singleton_append]
        exact ⟨hY, fun hp => ih _ (hYr hp)⟩
  unfold Stmt.mkBlock; dsimp only
  suffices ∀ ys : List Stmt, SemReadyList fnEnv I env ys →
      SemReadyStmt fnEnv I env (match ys with | [] => .nop | [s] => s | xs => .block xs) from
    this _ (hFlat _ rfl (fun _ => rfl)
      (fun s h1 h2 => by cases s <;> first | rfl | exact absurd rfl h1 | exact absurd rfl (h2 _)) xs I h)
  intro ys hYs
  cases ys with
  | nil => trivial
  | cons a r =>
    cases r with
    | nil => exact hYs.1
    | cons _ _ => exact hYs

private theorem semReadyStmt_implementCopies {fnEnv : PureExprEnv} :
    (∀ s {I env nxt}, SemReadyStmt fnEnv I env s → SemReadyStmt fnEnv I env (implementCopiesAux s nxt).1) ∧
    (∀ xs {I env nxt}, SemReadyList fnEnv I env xs → SemReadyList fnEnv I env (implementCopiesListAux xs nxt).1) := by
  have hGuar : ∀ s env p nxt, stmtGuaranteedInits fnEnv env s p →
      stmtGuaranteedInits fnEnv env (implementCopiesAux s nxt).1 p := by
    suffices ∀ n,
        (∀ s, sizeOf s ≤ n → ∀ env p nxt, stmtGuaranteedInits fnEnv env s p →
          stmtGuaranteedInits fnEnv env (implementCopiesAux s nxt).1 p) ∧
        (∀ xs, sizeOf xs ≤ n → ∀ env p nxt, listGuaranteedInits fnEnv env xs p →
          listGuaranteedInits fnEnv env (implementCopiesListAux xs nxt).1 p) from
      fun s => (this (sizeOf s)).1 s le_rfl
    intro n; induction n using Nat.strong_induction_on with
    | ind n ih =>
      constructor
      · intro s hle env p nxt hg
        cases s with
        | check _ => exact hg
        | block xs => exact (ih _ (by simp at hle; omega)).2 xs le_rfl env p nxt hg
        | loop sym mw bounds step? body =>
          cases mw with
          | const mwC =>
            cases mwC with
            | negSucc _ => exact False.elim hg
            | ofNat k =>
              cases k with | zero => exact False.elim hg | succ k' =>
              cases k' with | succ _ => exact False.elim hg | zero =>
              rcases bounds with ⟨lo?, hi?⟩
              cases lo? with
              | none => exact False.elim hg
              | some loE =>
                cases loE with
                | const loC =>
                  cases loC with | negSucc _ => exact False.elim hg | ofNat m =>
                  cases m with | succ _ => exact False.elim hg | zero =>
                  cases hi? with
                  | none => exact False.elim hg
                  | some hiE =>
                    cases step? with
                    | none => exact False.elim hg
                    | some stpE =>
                      cases stpE with
                      | const stpC =>
                        cases stpC with | negSucc _ => exact False.elim hg | ofNat sN =>
                        cases sN with | zero => exact False.elim hg | succ sN' =>
                        cases sN' with | succ _ => exact False.elim hg | zero =>
                        obtain ⟨hi, hHi, c, hc0, hc1, hB⟩ := hg
                        exact ⟨hi, hHi, c, hc0, hc1, (ih _ (by simp at hle; omega)).1 body le_rfl _ p nxt hB⟩
                      | _ => exact False.elim hg
                | _ => exact False.elim hg
          | _ => exact False.elim hg
        | _ => exact False.elim hg
      · intro xs hle env p nxt hg
        cases xs with
        | nil => exact False.elim hg
        | cons a r =>
          simp only [implementCopiesListAux, listGuaranteedInits] at hg ⊢
          rcases hg with h1 | h2
          · exact Or.inl ((ih _ (by simp at hle; omega)).1 a le_rfl env p nxt h1)
          · exact Or.inr ((ih _ (by simp at hle; omega)).2 r le_rfl env p (implementCopiesAux a nxt).2 h2)
  have hCheckPos : ∀ s nxt, checkPosExpr (implementCopiesAux s nxt).1 = checkPosExpr s := fun s nxt => by
    cases s with
    | copyStmt copyOp src srcX dst dstX pad? =>
      rw [implementCopiesAux, lowerCopyStmt.eq_def]
      split
      · rfl
      · cases dstX with
        | nil => rfl
        | cons d0 restX =>
          dsimp only; split
          · rfl
          · cases pad? <;> rfl
    | _ => rfl
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ {I env nxt}, SemReadyStmt fnEnv I env s → SemReadyStmt fnEnv I env (implementCopiesAux s nxt).1) ∧
      (∀ xs, sizeOf xs ≤ n → ∀ {I env nxt}, SemReadyList fnEnv I env xs → SemReadyList fnEnv I env (implementCopiesListAux xs nxt).1) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun xs => (this (sizeOf xs)).2 xs le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle I env nxt h
      cases s with
      | nop | callStmt _ _ _ _ _ | check _ => exact h
      | copyStmt copyOp src srcX dst dstX pad? =>
        exact semReadyStmt_of_pureSeq.1 _ (lowerCopyStmt_isPureSeq copyOp src srcX dst h dstX pad? nxt)
          (implementCopies_hasNoClosures (s := .copyStmt copyOp src srcX dst dstX pad?) (startVarId := nxt) rfl)
      | block xs => exact (ih _ (by simp at hle; omega)).2 xs le_rfl h
      | letStmt _ body _ _ _ => exact ⟨h.1, h.2.1, fun e' st hL => (ih _ (by simp at hle; omega)).1 body le_rfl (h.2.2 e' st hL)⟩
      | loop sym _ _ _ body =>
        refine ⟨h.1, h.2.1, h.2.2.1, fun mwV iv stp its h1 h2 h3 h4 => ?_⟩
        obtain ⟨hSeq, hPar⟩ := h.2.2.2 mwV iv stp its h1 h2 h3 h4
        have hLiftSeq : ∀ {iters' I'},
            SemReadyLoopIters fnEnv (fun I0 e0 => SemReadyStmt fnEnv I0 e0 body) env sym body I' iters' →
            SemReadyLoopIters fnEnv (fun I0 e0 => SemReadyStmt fnEnv I0 e0 (implementCopiesAux body nxt).1) env sym (implementCopiesAux body nxt).1 I' iters' := by
          intro iters'; induction iters' with
          | nil => intro _ _; trivial
          | cons i r ihI =>
            intro I' ⟨hB, hR⟩
            exact ⟨(ih _ (by simp at hle; omega)).1 body le_rfl hB,
              semReadyLoopIters_mono
                (P := fun I0 e0 => SemReadyStmt fnEnv I0 e0 (implementCopiesAux body nxt).1)
                (Q := fun I0 e0 => SemReadyStmt fnEnv I0 e0 (implementCopiesAux body nxt).1)
                (fun _ _ e hSub => semReady_mono.1 _ (env := e) hSub)
                (fun p (hp : I' p ∨ _) => hp.elim Or.inl (fun hg => Or.inr (hGuar body _ p nxt hg))) (ihI hR)⟩
        exact ⟨hLiftSeq hSeq, fun hm hl i hi => (ih _ (by simp at hle; omega)).1 body le_rfl (hPar hm hl i hi)⟩
      | allocate _ _ _ _ body =>
        exact ⟨h.1, h.2.1, fun id es rd st h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl (h.2.2 id es rd st h1 h2 h3 h4)⟩
      | makeBuffer _ _ _ _ body =>
        exact ⟨h.1, h.2.1, h.2.2.1, fun b => (ih _ (by simp at hle; omega)).1 body le_rfl (h.2.2.2 b)⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact fun b => (ih _ (by simp at hle; omega)).1 body le_rfl (h b)
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        exact ⟨h.1, fun b => (ih _ (by simp at hle; omega)).1 body le_rfl (h.2 b)⟩
      | async _ _ _ => exact h
    · intro xs hle I env nxt h
      cases xs with
      | nil => trivial
      | cons s rest =>
        refine ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1, fun hp => ?_⟩
        have hp' : CheckPosPost fnEnv env s := fun e he => hp e (by rwa [hCheckPos])
        exact semReady_mono.2 _ (fun p hp0 => hp0.elim Or.inl (fun hg => Or.inr (hGuar s env p nxt hg)))
          ((ih _ (by simp at hle; omega)).2 rest le_rfl (h.2 hp'))

end SemReadyDefs

/-! ### Section 2: `emitRawPipeline` Satisfies `SemReadyStmt` -/

section EmitSemReady

/-- Domain of pointers initialized by `emitSyncBuffers` before `loopStmt` starts. -/
def SemBox (semId : AllocId) (S : Nat) (numItersM1 : Int) (p : BufPtr) : Prop :=
  ∃ r c : Int, p = ⟨.alloc semId, [r, c]⟩ ∧
    ((0 ≤ r ∧ r < (S : Int) ∧ c = -1) ∨
     (r = (S : Int) ∧ -(S : Int) ≤ c ∧ c ≤ -1) ∨
     (0 ≤ r ∧ r ≤ (S : Int) ∧ 0 ≤ c ∧ c ≤ numItersM1))

private theorem semBox_of_init_guaranteed {fnEnv : PureExprEnv} {semSym initVar : Var}
    {semId : AllocId} {S : Nat} {numVal colMaxVal : Int} {numE : Expr} {env : Env}
    (hS : 2 ≤ S) (hNe : semSym ≠ initVar) (hCol : colMaxVal = max numVal (-1))
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hNum : evalPureInt fnEnv env numE = .ok numVal) :
    let initStageUnblocks : List Stmt := (List.range S).map fun (s : Nat) =>
      .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])
    let initBackpressure : List Stmt := (List.range S).map fun (j : Nat) =>
      .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])
    let initIterBody : Stmt := Stmt.mkBlock ((List.range (S + 1)).map fun (s : Nat) =>
      .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))
    let initLoop : Stmt := .loop initVar (.const 1) ⟨some (.const 0), some numE⟩ (some (.const 1)) initIterBody
    ∀ p, SemBox semId S numVal p → listGuaranteedInits fnEnv env (initStageUnblocks ++ initBackpressure ++ [initLoop]) p := by
  intro initStageUnblocks initBackpressure initIterBody initLoop p ⟨r, c, hPEq, hCase⟩
  subst p
  have hPtrConst : ∀ (e : Env) (rV cV : Int), e.lookupBuf semSym = some (mkSemBuf semId S colMaxVal) →
      0 ≤ rV → rV ≤ (S : Int) → -(S : Int) ≤ cV → cV ≤ colMaxVal →
      evalPurePtr fnEnv e (semPtrExpr semSym (.const rV) (.const cV)) = some ⟨.alloc semId, [rV, cV]⟩ := by
    intro e rV cV hL hr0 hrS hc0 hcM
    simp [evalPurePtr, evalPureExpr, semPtrExpr, Expr.bufferAt, evalExpr, hL, evalOptIntExprList,
      Except.map, bind, Except.bind, mkSemBuf_bufferAt hr0 hrS hc0 hcM]
  have hPtrVar : ∀ (rV cV : Int), 0 ≤ rV → rV ≤ (S : Int) → -(S : Int) ≤ cV → cV ≤ colMaxVal →
      evalPurePtr fnEnv (env.set initVar (.int cV)) (semPtrExpr semSym (.const rV) (.var initVar)) = some ⟨.alloc semId, [rV, cV]⟩ := by
    intro rV cV hr0 hrS hc0 hcM
    have hL' : (env.set initVar (.int cV)).lookupBuf semSym = some (mkSemBuf semId S colMaxVal) := by
      rw [env_lookupBuf_set_ne _ _ hNe]; exact hLk
    simp [evalPurePtr, evalPureExpr, semPtrExpr, Expr.bufferAt, evalExpr, hL', evalOptIntExprList,
      Env.set_same, Except.map, bind, Except.bind, mkSemBuf_bufferAt hr0 hrS hc0 hcM]
  rw [listGuaranteedInits_iff]
  rcases hCase with ⟨hr0, hrS, rfl⟩ | ⟨rfl, hc0, hc1⟩ | ⟨hr0, hrS, hc0, hcM⟩
  · refine ⟨.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (r.toNat : Int)) (.const (-1))), some (.const 1)]), ?_, ?_⟩
    · exact List.mem_append_left _ (List.mem_append_left _ (List.mem_map.mpr ⟨r.toNat, List.mem_range.mpr (by omega), rfl⟩))
    · have hR : (r.toNat : Int) = r := Int.toNat_of_nonneg hr0
      rw [hR]; exact hPtrConst env r (-1) hLk hr0 (by omega) (by omega) (by rw [hCol]; omega)
  · set j : Nat := (-c - 1).toNat
    have hjLt : j < S := by omega
    have hjEq : -((j + 1 : Nat) : Int) = c := by omega
    refine ⟨.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)]), ?_, ?_⟩
    · exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨j, List.mem_range.mpr hjLt, rfl⟩))
    · rw [hjEq]; exact hPtrConst env (S : Int) c hLk (by omega) (le_refl _) hc0 (by rw [hCol]; omega)
  · refine ⟨initLoop, List.mem_append_right _ List.mem_cons_self, numVal, hNum, c, hc0, hcM, ?_⟩
    have hBodyEq : initIterBody = .block ((List.range (S + 1)).map fun (s : Nat) =>
        .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)])) := by
      unfold initIterBody Stmt.mkBlock; dsimp only
      have hFlat : ∀ (f : Stmt → List Stmt), (∀ c, f (.check c) = [.check c]) →
          ∀ (ns : List Nat),
            (ns.map fun (s : Nat) =>
              Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)])).flatMap f =
            ns.map fun (s : Nat) =>
              Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]) := by
        intro f hf ns; induction ns with | nil => rfl | cons a r ih => simp [hf, ih]
      rw [hFlat _ (fun _ => rfl)]
      cases hL : List.range (S + 1) with
      | nil => have := congrArg List.length hL; simp at this
      | cons a r1 =>
        cases r1 with
        | nil => have := congrArg List.length hL; simp at this; omega
        | cons b r2 => rfl
    rw [hBodyEq, stmtGuaranteedInits, listGuaranteedInits_iff]
    refine ⟨.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (r.toNat : Int)) (.var initVar)), some (.const 0)]),
      List.mem_map.mpr ⟨r.toNat, List.mem_range.mpr (by omega), rfl⟩, ?_⟩
    have hR : (r.toNat : Int) = r := Int.toNat_of_nonneg hr0
    rw [hR]; exact hPtrVar r c hr0 hrS (by omega) (by rw [hCol]; omega)

private theorem emitSyncStage_semReady {fnEnv : PureExprEnv} {I : BufPtr → Prop} {env : Env}
    {semSym lv : Var} {lbMinE stepE : Expr} {semId : AllocId} {S s : Nat}
    {lbLo stepVal iVal numVal colMaxVal : Int} {stgs : List Stmt}
    (hpMin : isPureExpr lbMinE = true) (hpStep : isPureExpr stepE = true)
    (hS : 2 ≤ S) (hSLt : s < S) (hCol : colMaxVal = max numVal (-1))
    (hLk : env.lookupBuf semSym = some (mkSemBuf semId S colMaxVal))
    (hLv : env lv = some (.int iVal))
    (hEvMin : evalPureInt fnEnv env lbMinE = .ok lbLo)
    (hEvStep : evalPureInt fnEnv env stepE = .ok stepVal)
    (hk0 : 0 ≤ slinkyDiv (iVal - lbLo) stepVal) (hkLe : slinkyDiv (iVal - lbLo) stepVal ≤ numVal)
    (hBoxIn : ∀ p, SemBox semId S numVal p → I p)
    (hStgs : ∀ u ∈ stgs, SemReadyStmt fnEnv I env u) :
    SemReadyStmt fnEnv I env (emitSyncStage semSym lv lbMinE stepE S s stgs) := by
  set kE : Expr := Expr.div (.sub (.var lv) lbMinE) stepE
  set kVal : Int := slinkyDiv (iVal - lbLo) stepVal
  have hpK : isPureExpr kE = true := by simp [kE, Expr.div, Expr.sub, isPureExpr, hpMin, hpStep]
  have hEvK : evalPureInt fnEnv env kE = .ok kVal := by
    have hLvE : evalPureInt fnEnv env (.var lv) = .ok iVal := by
      simp [evalPureInt, evalPureExpr, evalExpr, hLv, Except.map, bind, Except.bind]
    have hSub : evalPureInt fnEnv env (.sub (.var lv) lbMinE) = .ok (iVal - lbLo) := by
      simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) hpMin hLvE hEvMin
    simpa [kE, kVal, Expr.div, evalIntBinOp] using evalPureInt_binOp (op := .div) hpStep hSub hEvStep
  have hEvPtr : ∀ {rE cE : Expr} {rV cV : Int}, isPureExpr rE = true → isPureExpr cE = true →
      evalPureInt fnEnv env rE = .ok rV → evalPureInt fnEnv env cE = .ok cV →
      0 ≤ rV → rV ≤ (S : Int) → -(S : Int) ≤ cV → cV ≤ colMaxVal →
      evalPureExpr fnEnv env (semPtrExpr semSym rE cE) = .ok (.ptr (some ⟨.alloc semId, [rV, cV]⟩)) := by
    intro rE cE rV cV hpR hpC hR hC hr0 hrS hc0 hcM
    have h1 := (evalExpr_of_pure_ok_iff (td := fun _ => false) (st := {}) hpR).mpr ⟨evalPureInt_eq_ok_iff.mp hR, rfl⟩
    have h2 := (evalExpr_of_pure_ok_iff (td := fun _ => false) (st := {}) hpC).mpr ⟨evalPureInt_eq_ok_iff.mp hC, rfl⟩
    simp [evalPureExpr, semPtrExpr, Expr.bufferAt, evalExpr, hLk, evalOptIntExprList, h1, h2,
      Except.map, bind, Except.bind, mkSemBuf_bufferAt hr0 hrS hc0 hcM]
  have hConstI : ∀ x : Int, evalPureInt fnEnv env (.const x) = .ok x := fun _ => by
    simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]
  have hEvKm1 : evalPureInt fnEnv env (.sub kE (.const 1)) = .ok (kVal - 1) := by
    simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl hEvK (hConstI 1)
  have hEvKmS : evalPureInt fnEnv env (.sub kE (.const (S : Int))) = .ok (kVal - (S : Int)) := by
    simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl hEvK (hConstI (S : Int))
  have hPtrIn : ∀ {rV cV : Int}, ((0 ≤ rV ∧ rV < (S : Int) ∧ cV = -1) ∨
      (rV = (S : Int) ∧ -(S : Int) ≤ cV ∧ cV ≤ -1) ∨
      (0 ≤ rV ∧ rV ≤ (S : Int) ∧ 0 ≤ cV ∧ cV ≤ numVal)) → I ⟨.alloc semId, [rV, cV]⟩ :=
    fun h => hBoxIn _ ⟨_, _, rfl, h⟩
  have hpKm1 : isPureExpr (.sub kE (.const 1)) = true := by simp [Expr.sub, isPureExpr, hpK]
  have hpKmS : isPureExpr (.sub kE (.const (S : Int))) = true := by simp [Expr.sub, isPureExpr, hpK]
  unfold emitSyncStage; refine semReadyStmt_mkBlock (semReadyList_of_forall fun u hu => ?_)
  simp only [List.mem_append, List.mem_singleton] at hu
  rcases hu with (rfl | hm) | rfl
  · right; dsimp only
    by_cases hs0 : s = 0
    · subst hs0; simp only [beq_self_eq_true, ↓reduceIte]
      have hP1 := hEvPtr rfl hpKm1 (hConstI 0) hEvKm1 (le_refl _) (by omega) (by omega) (by rw [hCol]; omega)
      have hP2 := hEvPtr rfl hpKmS (hConstI (S : Int)) hEvKmS (by omega) (le_refl _) (by omega) (by rw [hCol]; omega)
      dsimp only [kE] at hP1 hP2
      refine ⟨by simp only [isPureExprOptList, isPureExpr, Bool.and_true, Bool.and_eq_true, true_and]; exact ⟨isPureExpr_semPtrExpr rfl hpKm1, isPureExpr_semPtrExpr rfl hpKmS⟩, fun pairs hPairs p hp => ?_⟩
      simp only [evalSemPairsPure, hP1, hP2, hConstI, bind, Except.bind, Except.ok.injEq] at hPairs
      cases hPairs; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl
      · exact hPtrIn (by by_cases hk : kVal = 0 <;> [exact Or.inl ⟨le_refl _, by omega, by omega⟩; exact Or.inr (Or.inr ⟨le_refl _, by omega, by omega, by omega⟩)])
      · exact hPtrIn (by by_cases hk : kVal < (S : Int) <;> [exact Or.inr (Or.inl ⟨rfl, by omega, by omega⟩); exact Or.inr (Or.inr ⟨by omega, le_refl _, by omega, by omega⟩)])
    · simp only [beq_false_of_ne hs0, Bool.false_eq_true, ↓reduceIte]
      have hP1 := hEvPtr rfl hpKm1 (hConstI (s : Int)) hEvKm1 (by omega) (by omega) (by omega) (by rw [hCol]; omega)
      dsimp only [kE] at hP1
      refine ⟨by simp only [isPureExprOptList, isPureExpr, Bool.and_true]; exact isPureExpr_semPtrExpr rfl hpKm1, fun pairs hPairs p hp => ?_⟩
      simp only [evalSemPairsPure, hP1, hConstI, bind, Except.bind, Except.ok.injEq] at hPairs
      cases hPairs; simp only [List.mem_singleton] at hp; subst p
      exact hPtrIn (by by_cases hk : kVal = 0 <;> [exact Or.inl ⟨by omega, by omega, by omega⟩; exact Or.inr (Or.inr ⟨by omega, by omega, by omega, by omega⟩)])
  · exact hStgs u hm
  · right; dsimp only
    by_cases hsLast : s + 1 = S
    · simp only [beq_iff_eq.mpr hsLast, ↓reduceIte]
      have hP1 := hEvPtr rfl hpK (hConstI (s : Int)) hEvK (by omega) (by omega) (by omega) (by rw [hCol]; omega)
      have hP2 := hEvPtr rfl hpK (hConstI (S : Int)) hEvK (by omega) (le_refl _) (by omega) (by rw [hCol]; omega)
      dsimp only [kE] at hP1 hP2
      refine ⟨by simp only [isPureExprOptList, isPureExpr, Bool.and_true, Bool.and_eq_true, true_and]; exact ⟨isPureExpr_semPtrExpr rfl hpK, isPureExpr_semPtrExpr rfl hpK⟩, fun pairs hPairs p hp => ?_⟩
      simp only [evalSemPairsPure, hP1, hP2, hConstI, bind, Except.bind, Except.ok.injEq] at hPairs
      cases hPairs; simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl
      · exact hPtrIn (Or.inr (Or.inr ⟨by omega, by omega, hk0, hkLe⟩))
      · exact hPtrIn (Or.inr (Or.inr ⟨by omega, le_refl _, hk0, hkLe⟩))
    · simp only [beq_false_of_ne hsLast, Bool.false_eq_true, ↓reduceIte]
      have hP1 := hEvPtr rfl hpK (hConstI (s : Int)) hEvK (by omega) (by omega) (by omega) (by rw [hCol]; omega)
      dsimp only [kE] at hP1
      refine ⟨by simp only [isPureExprOptList, isPureExpr, Bool.and_true]; exact isPureExpr_semPtrExpr rfl hpK, fun pairs hPairs p hp => ?_⟩
      simp only [evalSemPairsPure, hP1, hConstI, bind, Except.bind, Except.ok.injEq] at hPairs
      cases hPairs; simp only [List.mem_singleton] at hp; subst p
      exact hPtrIn (Or.inr (Or.inr ⟨by omega, by omega, hk0, hkLe⟩))

private theorem foldr_emitBufferDecl_semReady {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {fnEnv : PureExprEnv} (I1 : BufPtr → Prop) (P : Env → Prop)
    (b0 : Stmt) (hB0 : ∀ e, P e → SemReadyStmt fnEnv I1 e b0)
    (hPresNode : ∀ e, P e → ∀ n ∈ al.ap.nodes, ∀ v rv,
      (v = n.sym ∨ n.uncroppedSym = some v ∨ al.forest.sharedSym? n.sym = some v ∨ al.forest.viewTmpSym? n.sym = some v) → P (e.set v rv)) :
    ∀ ns : List BufferNode,
      (∀ n ∈ ns, n ∈ al.ap.nodes ∧ n.storeAt < spec.loops.size ∧ n.isInput = false ∧ n.isOutput = false) →
      ∀ e, P e → SemReadyStmt fnEnv I1 e (ns.foldr (emitBufferDecl al) b0)
  | [], _, e, hPe => hB0 e hPe
  | n :: rest, hSub, e, hPe => by
    obtain ⟨hnM, hStLt, hNotIn, hNotOut⟩ := hSub n List.mem_cons_self
    obtain ⟨hElem, hRaw, hNone, hSome⟩ := emitBufferDecl_pureExprs hal hnM hStLt hNotIn hNotOut
    have hNext := foldr_emitBufferDecl_semReady hal I1 P b0 hB0 hPresNode rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm))
    have hClone : ∀ e1, P e1 → SemReadyStmt fnEnv I1 e1 (match n.uncroppedSym with | some u => .cloneBuffer u n.sym (rest.foldr (emitBufferDecl al) b0) | none => rest.foldr (emitBufferDecl al) b0) := by
      intro e1 hP1; cases hu : n.uncroppedSym with
      | none => exact hNext e1 hP1
      | some u => exact fun buf => hNext _ (hPresNode e1 hP1 n hnM u (.buf buf) (Or.inr (Or.inl hu)))
    dsimp only [List.foldr_cons]; unfold emitBufferDecl; dsimp only
    cases hPar : al.forest.parentOf? n.sym with
    | none =>
      cases hSh : al.forest.sharedSym? n.sym with
      | none => exact ⟨hElem, hNone hPar, fun _ _ _ _ _ _ _ _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))⟩
      | some sh => exact ⟨hElem, hNone hPar, fun _ _ _ _ _ _ _ _ => ⟨hRaw, fun _ => hClone _ (hPresNode _ (hPresNode e hPe n hnM sh _ (Or.inr (Or.inr (Or.inl hSh)))) n hnM n.sym _ (Or.inl rfl))⟩⟩
    | some p =>
      rcases p with ⟨parentSym, tr⟩; obtain ⟨hSl, hSh⟩ := hSome parentSym tr hPar
      cases hKind : tr.emitKind with
      | cropOnly noCrop =>
        simp only [hKind]; cases noCrop with
        | true => simp only [↓reduceIte]; exact fun _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))
        | false => simp only [Bool.false_eq_true, ↓reduceIte]; exact ⟨hRaw, fun _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))⟩
      | sliceView slices =>
        simp only [hKind]; cases hTmp : al.forest.viewTmpSym? n.sym with
        | none => exact ⟨hSl slices hKind, fun _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))⟩
        | some tmp => exact ⟨hSl slices hKind, fun _ => ⟨hRaw, fun _ => hClone _ (hPresNode _ (hPresNode e hPe n hnM tmp _ (Or.inr (Or.inr (Or.inr hTmp)))) n hnM n.sym _ (Or.inl rfl))⟩⟩
      | transposeView _ noCrop =>
        simp only [hKind]; cases noCrop with
        | true => simp only [↓reduceIte]; exact fun _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          cases hTmp : al.forest.viewTmpSym? n.sym with
          | none => exact fun _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))
          | some tmp => exact fun _ => ⟨hRaw, fun _ => hClone _ (hPresNode _ (hPresNode e hPe n hnM tmp _ (Or.inr (Or.inr (Or.inr hTmp)))) n hnM n.sym _ (Or.inl rfl))⟩
      | shiftedMakeBuffer offs inh =>
        simp only [hKind]; obtain ⟨hAt, hMb⟩ := hSh offs inh hKind
        exact ⟨by simpa [isPureOptExpr, Expr.bufferAt, isPureExpr, isPureIntrinsic, isPureExprOptList,
            List.getD_eq_getElem?_getD] using hAt, hElem, hMb,
          fun _ => hClone _ (hPresNode e hPe n hnM n.sym _ (Or.inl rfl))⟩

private theorem liftBody3_semReady {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {fnEnv : PureExprEnv} {r : LoopRef} {sa : ScopeAnalysis}
    (hrLt : r < spec.loops.size) (hpStep : isPureExpr sa.step = true)
    (I1 : BufPtr → Prop) (P : Env → Prop) (b0 : Stmt)
    (hB0 : ∀ e, P e → SemReadyStmt fnEnv I1 e b0)
    (hPresNode : ∀ e, P e → ∀ n ∈ al.ap.nodes, ∀ v rv,
      (v = n.sym ∨ n.uncroppedSym = some v ∨ al.forest.sharedSym? n.sym = some v ∨ al.forest.viewTmpSym? n.sym = some v) → P (e.set v rv))
    (hPresCrop : ∀ e, P e → ∀ p ∈ al.ap.resolved.loopCrops r, ∀ rv, P (e.set p.1 rv)) :
    ∀ e, P e → SemReadyStmt fnEnv I1 e
      ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b0))) := by
  have ha := hal.folded_valid.base_valid
  set body1 := (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b0
  have hB1 : ∀ e, P e → SemReadyStmt fnEnv I1 e body1 :=
    foldr_emitBufferDecl_semReady hal I1 P b0 hB0 hPresNode _ fun n hn => by
      obtain ⟨hM, hIn, hOut, _, hSt⟩ := mem_sortOwnedNodes_props hn
      exact ⟨hM, hSt ▸ hrLt, hIn, hOut⟩
  have hB2 : ∀ e, P e → SemReadyStmt fnEnv I1 e (emitLoopCrops al r body1) := by
    unfold emitLoopCrops
    suffices ∀ ns : List BufferNode, (∀ n ∈ ns, n ∈ al.ap.nodes) → ∀ e, P e →
        SemReadyStmt fnEnv I1 e (ns.foldr (fun n acc => if al.isExtReadOnlyRoot n.sym then acc
          else match al.folded.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body1) from
      this (loopCropNodes al.ap r) fun n hn => (List.mem_filter.mp hn).1
    intro ns; induction ns with
    | nil => intro _ e hPe; exact hB1 e hPe
    | cons n rest ih =>
      intro hSub e hPe; dsimp only [List.foldr_cons]
      have hNext := ih fun m hm => hSub m (List.mem_cons_of_mem _ hm)
      split; · exact hNext e hPe
      cases hC : al.folded.curBoundsAt r n.sym with
      | none => exact hNext e hPe
      | some curBox =>
        obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ha (hSub n List.mem_cons_self)
        exact ⟨curBoundsAt_pure hal hrLt hbMem (hbSym ▸ hC),
          fun buf => hNext _ (hPresNode e hPe n (hSub n List.mem_cons_self) n.sym (.buf buf) (Or.inl rfl))⟩
  suffices ∀ cs : List (Var × Nat), (∀ p ∈ cs, p ∈ al.ap.resolved.loopCrops r) → ∀ e, P e →
      SemReadyStmt fnEnv I1 e (cs.foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) (emitLoopCrops al r body1)) from
    this _ (fun _ h => h)
  intro cs; induction cs with
  | nil => intro _ e hPe; exact hB2 e hPe
  | cons p rest ih =>
    intro hSub e hPe; dsimp only [List.foldr_cons]
    exact ⟨by simp [isPureIntervalExpr, isPureOptExpr, Expr.sub, Expr.add, isPureExpr, hpStep],
      fun buf => ih (fun q hq => hSub q (List.mem_cons_of_mem _ hq)) _ (hPresCrop e hPe p (hSub p List.mem_cons_self) (.buf buf))⟩

private theorem syncScope_iter_semReady {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {fnEnv : PureExprEnv} {r : LoopRef} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {sci : ScopeConcInfo} {semSym : Var} {semId : AllocId}
    {eMin : Expr} {lbLo lbHi stepVal numVal colMaxVal i : Int}
    {itemStmts : List Stmt} {I1 : BufPtr → Prop} {envAlloc : Env}
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hFind : al.ap.findScope? r = some sa) (hSfi : al.folded.findScopeFold? r = some sfi)
    (hSci : al.folded.findScopeConc? r = some sci)
    (hS2 : 2 ≤ sci.syncStages) (hSLe : sci.syncStages ≤ itemStmts.length)
    (hSem : sci.semSym? = some semSym) (hEMin : sfi.loopBounds.min = some eMin)
    (hColEq : colMaxVal = max numVal (-1)) (hNumEq : numVal = slinkyDiv (lbHi - lbLo) stepVal)
    (hStepPos : 0 < stepVal) (hLoLeI : lbLo ≤ i) (hILeHi : i ≤ lbHi)
    (hLk : envAlloc.lookupBuf semSym = some (mkSemBuf semId sci.syncStages colMaxVal))
    (hEvMinA : evalPureInt fnEnv envAlloc eMin = .ok lbLo)
    (hEvStpA : evalPureInt fnEnv envAlloc sa.step = .ok stepVal)
    (hBoxIn : ∀ p, SemBox semId sci.syncStages numVal p → I1 p)
    (hItemsAll : ∀ s ∈ itemStmts, ∀ (I0 : BufPtr → Prop) (e0 : Env), SemReadyStmt fnEnv I0 e0 s) :
    SemReadyStmt fnEnv I1 (envAlloc.set sa.loopVar (.int i))
      ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
          (Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
            emitSyncStage semSym sa.loopVar eMin sa.step sci.syncStages s stgs))))) := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ha.scopeValid_of_find hr1 hrLt hFind
  have hSFV := hf.scopeFoldValid hr1 hrLt hSfi
  have hParLt : spec.loops.parentOf r < spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hSemRange := hf.semVars_range sci (List.mem_of_find?_eq_some hSci) semSym (by simp [hSem])
  have hpStep : isPureExpr sa.step = true := hScV.step_safe.1
  have hpEMin : isPureExpr eMin = true := (hSFV.loopBounds_safe.1 eMin hEMin).1
  have hk0 : 0 ≤ slinkyDiv (i - lbLo) stepVal := by
    rw [slinkyDiv_eq_ediv _ (by omega)]; exact Int.ediv_nonneg (by omega) (by omega)
  have hkLe : slinkyDiv (i - lbLo) stepVal ≤ numVal := by
    rw [hNumEq, slinkyDiv_eq_ediv _ (by omega), slinkyDiv_eq_ediv _ (by omega)]
    exact Int.ediv_le_ediv hStepPos (by omega)
  let P : Env → Prop := fun e =>
    e.lookupBuf semSym = some (mkSemBuf semId sci.syncStages colMaxVal) ∧
    e sa.loopVar = some (.int i) ∧
    evalPureInt fnEnv e eMin = .ok lbLo ∧
    evalPureInt fnEnv e sa.step = .ok stepVal
  have hLvFr := resolved_loopVars_fresh hv hr1 hrLt
  have hLvEq := hScV.loopVar_eq
  have hPresVar : ∀ (e : Env) (v : Var) (rv : RuntimeVal), P e →
      v ≠ semSym → v ≠ sa.loopVar → ¬ OkVarAtFoldScope al.folded (spec.loops.parentOf r) v → P (e.set v rv) :=
    fun e v rv ⟨hL, hLv, hMn, hSt⟩ hvS hvL hvOk =>
    ⟨by rw [env_lookupBuf_set_ne _ _ hvS.symm]; exact hL,
     by rw [Env.set_ne e rv hvL.symm]; exact hLv,
     (evalPureInt_agreeOn_foldScope (hSFV.loopBounds_safe.1 eMin hEMin) fun w hw =>
       Env.set_ne (v := v) e rv fun hEq => hvOk (hEq ▸ hw)).trans hMn,
     (evalPureInt_agreeOn_scope hScV.step_safe fun w hw =>
       Env.set_ne (v := v) e rv fun hEq => hvOk (hEq ▸ okVarAtFoldScope_mono ha.spec_eq
         (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff hf).mpr hw))).trans hSt⟩
  have hLvNeSem : sa.loopVar ≠ semSym := by
    have h1 := ha.san_init; have h2 := ha.san_wf.init_le; have h3 := ha.san_next_le
    rw [hLvEq]; var_omega
  have hLvNotPar : ¬ OkVarAtFoldScope al.folded (spec.loops.parentOf r) sa.loopVar := fun hOk =>
    loopVar_ne_of_okVarAtFoldScope_par hf hr1 hrLt hOk hLvEq
  have hP0 : P (envAlloc.set sa.loopVar (.int i)) :=
    ⟨by rw [env_lookupBuf_set_ne _ _ hLvNeSem.symm]; exact hLk,
     Env.set_same ..,
     (evalPureInt_agreeOn_foldScope (hSFV.loopBounds_safe.1 eMin hEMin) fun w hw =>
       Env.set_ne (v := sa.loopVar) envAlloc _ fun hEq => hLvNotPar (hEq ▸ hw)).trans hEvMinA,
     (evalPureInt_agreeOn_scope hScV.step_safe fun w hw =>
       Env.set_ne (v := sa.loopVar) envAlloc _ fun hEq => hLvNotPar (hEq ▸ okVarAtFoldScope_mono ha.spec_eq
         (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff hf).mpr hw))).trans hEvStpA⟩
  have hBufNotBad : ∀ b ∈ spec.buffers, b.sym ≠ semSym ∧ b.sym ≠ sa.loopVar ∧
      ¬ OkVarAtFoldScope al.folded (spec.loops.parentOf r) b.sym := fun b hb => by
    have ⟨hBLtBase, hBLtNext⟩ := mem_buffers_sym_lt_nextVarId hv hb
    have h1 := ha.san_init; have h2 := ha.san_wf.init_le; have h3 := ha.san_next_le
    refine ⟨by var_omega, by rw [hLvEq]; var_omega, fun hOk => buf_ne_of_okVarAtFoldScope hf hParLt hb hOk rfl⟩
  have hFreshNotBad : ∀ v, al.folded.nextVarId ≤ v.id → v ≠ semSym ∧ v ≠ sa.loopVar ∧
      ¬ OkVarAtFoldScope al.folded (spec.loops.parentOf r) v := fun v hvGe => by
    have h1 := ha.san_init; have h2 := ha.san_wf.init_le
    have h3 := ha.san_next_le; have h4 := hf.nextVarId_ge
    refine ⟨by var_omega, by rw [hLvEq]; var_omega, fun hOk => ?_⟩
    rcases hOk with hSc | ⟨_, sfi', mv', _, _, hF', hOmv', hEq⟩
    · have := hSc.1; omega
    · have := (hf.origMinVars_range sfi' (List.mem_of_find?_eq_some hF') mv' hOmv').2; rw [← hEq] at this; omega
  refine liftBody3_semReady hal hrLt hpStep I1 P _ (fun e0 ⟨hL0, hLv0, hMn0, hSt0⟩ => ?_)
    (fun e0 hPe0 n hnM v rv hV => ?_) (fun e0 hPe0 p hpM rv => ?_) _ hP0
  · refine semReadyStmt_mkBlock (semReadyList_of_forall fun st hst => ?_)
    obtain ⟨⟨stgs, s⟩, hm, rfl⟩ := List.mem_map.mp hst
    have hSLt : s < sci.syncStages := by
      obtain ⟨idx, hidx, hEq⟩ := List.getElem_of_mem hm
      rw [List.getElem_zipIdx] at hEq
      have hSnd := congrArg Prod.snd hEq; dsimp only at hSnd; subst hSnd
      have hLenSt := partitionSyncStages_length (stmts := itemStmts) (by omega) hSLe
      simpa [List.length_zipIdx, hLenSt] using hidx
    refine emitSyncStage_semReady hpEMin hpStep hS2 hSLt hColEq hL0 hLv0 hMn0 hSt0 hk0 hkLe hBoxIn fun u hu => ?_
    refine hItemsAll u ?_ I1 e0
    have hFlat : u ∈ (partitionSyncStages sci.syncStages itemStmts).flatten :=
      List.mem_flatten.mpr ⟨stgs, mem_of_mem_zipIdx hm, hu⟩
    rwa [partitionSyncStages_flatten (by omega)] at hFlat
  · obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ha hnM
    rcases hV with rfl | hU | hSh | hTmp
    · obtain ⟨h1, h2, h3⟩ := hBufNotBad n.expr hbMem
      exact hPresVar e0 n.sym rv hPe0 (hbSym ▸ h1) (hbSym ▸ h2) (hbSym ▸ h3)
    · obtain ⟨hUGe, hULt, _⟩ := ha.uncropped_disjoint_hoisted n hnM v hU
      have h1 := ha.san_init; have h2 := ha.san_wf.init_le
      exact hPresVar e0 v rv hPe0 (by var_omega) (by rw [hLvEq]; var_omega)
        (fun hOk => uncropped_ne_of_okVarAtFoldScope hf hParLt hnM hU hOk rfl)
    · have hRange := hal.fresh_syms_range v (by
        unfold AliasForest.sharedSym? at hSh; obtain ⟨⟨_, s'⟩, hF, hE⟩ := Option.map_eq_some_iff.mp hSh
        dsimp only at hE; subst s'; exact List.mem_append_left _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))
      obtain ⟨h1, h2, h3⟩ := hFreshNotBad v hRange.1; exact hPresVar e0 v rv hPe0 h1 h2 h3
    · have hRange := hal.fresh_syms_range v (by
        unfold AliasForest.viewTmpSym? at hTmp; obtain ⟨⟨_, s'⟩, hF, hE⟩ := Option.map_eq_some_iff.mp hTmp
        dsimp only at hE; subst s'; exact List.mem_append_right _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))
      obtain ⟨h1, h2, h3⟩ := hFreshNotBad v hRange.1; exact hPresVar e0 v rv hPe0 h1 h2 h3
  · obtain ⟨_, b, _, hfb, _, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 p.1 p.2 hpM
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    obtain ⟨h1, h2, h3⟩ := hBufNotBad b hbM.1
    exact hPresVar e0 p.1 rv hPe0 (hbM.2 ▸ h1) (hbM.2 ▸ h2) (hbM.2 ▸ h3)

private theorem syncScope_semReady {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {fnEnv : PureExprEnv} {r : LoopRef} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {sci : ScopeConcInfo} {semSym initVar : Var}
    {itemStmts : List Stmt} {I : BufPtr → Prop} {loopEnv : Env} {stepVal : Int}
    (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hFind : al.ap.findScope? r = some sa) (hSfi : al.folded.findScopeFold? r = some sfi)
    (hSci : al.folded.findScopeConc? r = some sci)
    (hS2 : 2 ≤ sci.syncStages) (hSLe : sci.syncStages ≤ itemStmts.length)
    (hSem : sci.semSym? = some semSym) (hInit : sci.semInitVar? = some initVar) (hNeVar : semSym ≠ initVar)
    (hEvStep : evalPureInt fnEnv loopEnv sa.step = .ok stepVal) (hStepPos : 0 < stepVal)
    (hItemsAll : ∀ s ∈ itemStmts, ∀ (I0 : BufPtr → Prop) (e0 : Env), SemReadyStmt fnEnv I0 e0 s) :
    SemReadyStmt fnEnv I loopEnv
      (emitSyncBuffers sci sa sfi
        (.loop sa.loopVar sci.effectiveMaxWorkers sfi.loopBounds (some sa.step)
          ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
            .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
            (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
              (Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
                emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs))))))) := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ha.scopeValid_of_find hr1 hrLt hFind
  have hSFV := hf.scopeFoldValid hr1 hrLt hSfi
  have hScCV := hf.scopeConcValid hr1 hrLt hFind hSfi hSci
  have hSciMem : sci ∈ al.folded.scopeConcs := List.mem_of_find?_eq_some hSci
  have hParLt : spec.loops.parentOf r < spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  obtain ⟨eMin, hEMin, eMax, hEMax⟩ : ∃ eMin, sfi.loopBounds.min = some eMin ∧ ∃ eMax, sfi.loopBounds.max = some eMax := by
    have hB := hSFV.loopBounds_bounded; simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hB
    obtain ⟨⟨a, ha'⟩, ⟨b, hb'⟩⟩ := hB; exact ⟨a, ha', b, hb'⟩
  have hpStep : isPureExpr sa.step = true := hScV.step_safe.1
  have hpLB : isPureIntervalExpr sfi.loopBounds = true := isPureIntervalExpr_of_safe hSFV.loopBounds_safe
  have hpEMin : isPureExpr eMin = true := (hSFV.loopBounds_safe.1 eMin hEMin).1
  have hpEMax : isPureExpr eMax = true := (hSFV.loopBounds_safe.2 eMax hEMax).1
  have hpNum : isPureExpr (Expr.div (.sub eMax eMin) sa.step) = true := by
    simp [Expr.div, Expr.sub, isPureExpr, hpEMax, hpEMin, hpStep]
  have hpCol : isPureExpr (Expr.max (Expr.div (.sub eMax eMin) sa.step) (.const (-1))) = true := by
    simp [Expr.max, isPureExpr, hpNum]
  simp only [emitSyncBuffers, hS2, ↓reduceIte, hSem, hInit, hEMin, hEMax, Option.getD_some]
  refine ⟨rfl, by simp [isPureDimExpr, isPureIntervalExpr, isPureOptExpr, isPureExpr, hpCol],
    fun semId esVal rawDims stAlloc hEs hDims _ _ => ?_⟩
  have hEs1 : esVal = 1 := by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hEs; exact hEs.symm
  subst hEs1
  simp only [evalDimExprs, List.foldlM_cons, List.foldlM_nil, evalDimExpr, evalIntervalExpr,
    evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind, pure, Except.pure] at hDims
  cases hEvCol : evalExpr fnEnv (fun _ => true) loopEnv stAlloc (Expr.max (Expr.div (.sub eMax eMin) sa.step) (.const (-1))) with
  | error _ => rw [hEvCol] at hDims; cases hDims
  | ok pCol =>
    rcases pCol with ⟨vCol, stCol⟩; rw [hEvCol] at hDims; dsimp only at hDims
    cases vCol with
    | int colMaxVal =>
      simp only [Except.ok.injEq, Prod.mk.injEq] at hDims; obtain ⟨rfl, _⟩ := hDims
      obtain ⟨hColPure, _⟩ := (evalExpr_of_pure_ok_iff hpCol).mp hEvCol
      have hColInt : evalPureInt fnEnv loopEnv (Expr.max (Expr.div (.sub eMax eMin) sa.step) (.const (-1))) = .ok colMaxVal :=
        evalPureInt_eq_ok_iff.mpr hColPure
      obtain ⟨numVal', m1Val, hEvNum0, hEvM1, hMaxEq⟩ :=
        evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) rfl hColInt
      have hM1 : m1Val = -1 := by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hEvM1; exact hEvM1.symm
      subst hM1
      obtain ⟨subVal, stpVal', hEvSub0, hEvStp0, hDivEq⟩ :=
        evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inl rfl)))) hpStep hEvNum0
      rw [hEvStep, Except.ok.injEq] at hEvStp0; subst stpVal'
      obtain ⟨lbHi, lbLo, hEvMax0, hEvMin0, hSubEq⟩ :=
        evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hpEMin hEvSub0
      set numVal : Int := slinkyDiv (lbHi - lbLo) stepVal
      have hNumEq' : numVal' = numVal := by
        simp only [evalIntBinOp] at hSubEq hDivEq; rw [hDivEq, hSubEq]
      have hColEq : colMaxVal = max numVal (-1) := by
        simp only [evalIntBinOp] at hMaxEq; rw [hMaxEq, hNumEq']
      have hBufEq : mkAllocBuf semId (dropTrailingBroadcasts
          ([] ++ [{ min := 0, max := (sci.syncStages : Int), stride := 1, foldFactor := DimVal.unfolded }] ++
           [{ min := -(sci.syncStages : Int), max := colMaxVal, stride := 1, foldFactor := DimVal.unfolded }])) 1 =
          mkSemBuf semId sci.syncStages colMaxVal := by
        simp [dropTrailingBroadcasts, DimVal.isBroadcast]; rfl
      rw [hBufEq]
      set envAlloc : Env := loopEnv.set semSym (.buf (mkSemBuf semId sci.syncStages colMaxVal))
      have hAgSem : ∀ w, OkVarAtFoldScope al.folded (spec.loops.parentOf r) w → envAlloc w = loopEnv w := fun w hw =>
        Env.set_ne (v := semSym) loopEnv _ fun hEq => hf.semVar_not_okVarAtFoldScope hSciMem (by simp [hSem]) (hEq ▸ hw)
      have hEvMinA : evalPureInt fnEnv envAlloc eMin = .ok lbLo :=
        (evalPureInt_agreeOn_foldScope (hSFV.loopBounds_safe.1 eMin hEMin) hAgSem).trans hEvMin0
      have hEvMaxA : evalPureInt fnEnv envAlloc eMax = .ok lbHi :=
        (evalPureInt_agreeOn_foldScope (hSFV.loopBounds_safe.2 eMax hEMax) hAgSem).trans hEvMax0
      have hEvStpA : evalPureInt fnEnv envAlloc sa.step = .ok stepVal :=
        (evalPureInt_agreeOn_scope hScV.step_safe fun w hw =>
          hAgSem w (okVarAtFoldScope_mono ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt)
            ((okVarAtFoldScope_zero_iff hf).mpr hw))).trans hEvStep
      have hEvNumA : evalPureInt fnEnv envAlloc (Expr.div (.sub eMax eMin) sa.step) = .ok numVal := by
        simpa [Expr.div, Expr.sub, numVal, evalIntBinOp] using
          evalPureInt_binOp (op := .div) hpStep
            (by simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) hpEMin hEvMaxA hEvMinA) hEvStpA
      set initPrefix : List Stmt :=
        ((List.range sci.syncStages).map fun (s : Nat) =>
          .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])) ++
        ((List.range sci.syncStages).map fun (j : Nat) =>
          .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (sci.syncStages : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])) ++
        [.loop initVar (.const 1) ⟨some (.const 0), some (Expr.div (.sub eMax eMin) sa.step)⟩ (some (.const 1))
          (Stmt.mkBlock ((List.range (sci.syncStages + 1)).map fun (s : Nat) =>
            .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)])))]
      set mainLoop : Stmt := .loop sa.loopVar sci.effectiveMaxWorkers sfi.loopBounds (some sa.step)
        ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
          (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
            (Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
              emitSyncStage semSym sa.loopVar eMin sa.step sci.syncStages s stgs)))))
      have hListSplit :
          ((List.range sci.syncStages).map fun (s : Nat) =>
            Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])) ++
          ((List.range sci.syncStages).map fun (j : Nat) =>
            Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (sci.syncStages : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])) ++
          [.loop initVar (.const 1) ⟨some (.const 0), some (Expr.div (.sub eMax eMin) sa.step)⟩ (some (.const 1))
            (Stmt.mkBlock ((List.range (sci.syncStages + 1)).map fun (s : Nat) =>
              .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))),
           mainLoop] =
          initPrefix ++ [mainLoop] := by
        simp [initPrefix, List.append_assoc]
      rw [hListSplit]
      refine semReadyStmt_mkBlock (semReadyList_append ?_ fun _ => ⟨?_, fun _ => trivial⟩)
      · refine semReadyList_of_forall fun st hst => ?_
        simp only [initPrefix, List.mem_append, List.mem_singleton] at hst
        rcases hst with (hm | hm) | rfl
        · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩; exact Or.inr ⟨isPureExpr_semPtrExpr rfl rfl, rfl⟩
        · rcases List.mem_map.mp hm with ⟨_, _, rfl⟩; exact Or.inr ⟨isPureExpr_semPtrExpr rfl rfl, rfl⟩
        · refine ⟨rfl, by simp [isPureIntervalExpr, isPureOptExpr, isPureExpr, hpNum], rfl, fun mwV _ _ its hMw _ _ _ => ?_⟩
          have hMw1 : mwV = 1 := by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hMw; exact hMw.symm
          exact ⟨semReadyLoopIters_of_forall fun i _ =>
            semReadyStmt_mkBlock (semReadyList_of_forall fun u hu => by
              rcases List.mem_map.mp hu with ⟨_, _, rfl⟩; exact Or.inr ⟨isPureExpr_semPtrExpr rfl rfl, rfl⟩),
            fun hm _ => by omega⟩
      · set I1 : BufPtr → Prop := fun p => I p ∨ listGuaranteedInits fnEnv envAlloc initPrefix p
        have hBoxIn : ∀ p, SemBox semId sci.syncStages numVal p → I1 p := fun p hp =>
          Or.inr (semBox_of_init_guaranteed hS2 hNeVar hColEq (by simp [envAlloc, env_lookupBuf_set_same]) hEvNumA p hp)
        refine ⟨hScCV.effectiveMaxWorkers_safe.1, hpLB, hpStep, fun _ iv stp its _ hEvLB' hEvStp' hIters => ?_⟩
        have hEvLBA : evalPureInterval fnEnv envAlloc sfi.loopBounds = .ok (some lbLo, some lbHi) :=
          (evalPureInterval_iff ..).mpr ⟨by rw [hEMin]; exact hEvMinA, by rw [hEMax]; exact hEvMaxA⟩
        rw [hEvLBA, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvLB'
        rcases iv with ⟨lo', hi'⟩; simp only at hEvLB'; rcases hEvLB' with ⟨rfl, rfl⟩
        dsimp only at hEvStp'; rw [hEvStpA, Except.ok.injEq] at hEvStp'; subst stp
        have hEachIter : ∀ i ∈ its, SemReadyStmt fnEnv I1 (envAlloc.set sa.loopVar (.int i))
            ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
              .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
              (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
                (Stmt.mkBlock (((partitionSyncStages sci.syncStages itemStmts).zipIdx).map fun (stgs, s) =>
                  emitSyncStage semSym sa.loopVar eMin sa.step sci.syncStages s stgs))))) := by
          intro i hiMem
          obtain ⟨its', hIt', hMemIff⟩ := mem_loopIters_pos (iv := ⟨lbLo, lbHi⟩) hStepPos i
          rw [hIters, Option.some.injEq] at hIt'; subst its'
          obtain ⟨k, rfl, hILeHi⟩ := hMemIff.mp hiMem
          exact syncScope_iter_semReady hal hr1 hrLt hFind hSfi hSci hS2 hSLe hSem hEMin hColEq rfl
            hStepPos (by nlinarith) hILeHi (by simp [envAlloc, env_lookupBuf_set_same]) hEvMinA hEvStpA hBoxIn hItemsAll
        exact ⟨semReadyLoopIters_of_forall hEachIter, fun _ _ i hi => hEachIter i hi⟩
    | _ => cases hDims

private theorem makeLoop_semReady {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) (fnEnv : PureExprEnv) :
    ∀ (fuel : Nat) (r : LoopRef), r < spec.loops.size →
      ∀ (I : BufPtr → Prop) (env : Env), SemReadyStmt fnEnv I env (makeLoop al fuel r)
  | 0, _, _, _, _ => trivial
  | fuel + 1, r, hrLt, I, env => by
    have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
    unfold makeLoop; dsimp only
    set itemStmts := (al.ap.resolved.scopeItems r).map fun item => match item with
      | .directFunc fid => match al.ap.findSanFunc? fid with | some sf => emitFunc al sf | none => .nop
      | .childLoop childRef => makeLoop al fuel childRef
    have hItemsAll : ∀ s ∈ itemStmts, ∀ (I0 : BufPtr → Prop) (e0 : Env), SemReadyStmt fnEnv I0 e0 s := by
      intro s hs I0 e0; obtain ⟨item, hItem, rfl⟩ := List.mem_map.mp hs
      cases item with
      | directFunc fid =>
        dsimp only
        cases hsf : al.ap.findSanFunc? fid with
        | none => trivial
        | some sf => exact semReadyStmt_of_pureSeq.1 _ (emitFunc_isPureSeq hal (List.mem_of_find?_eq_some hsf)) stmtHasNoClosures_emitFunc
      | childLoop childRef =>
        exact makeLoop_semReady hal fnEnv fuel childRef (hv.scopeItems_sound r hrLt (.childLoop childRef) hItem).2.1 I0 e0
    by_cases hr0 : r = 0
    · subst hr0; simp only [beq_self_eq_true, ↓reduceIte]
      exact foldr_emitBufferDecl_semReady hal I (fun _ => True) _
        (fun e _ => semReadyStmt_mkBlock (semReadyList_of_forall fun s hs => hItemsAll s hs I e))
        (fun _ _ _ _ _ _ _ => trivial) (sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap 0))
        (fun n hn => by
          obtain ⟨hM, hIn, hOut, _, hSt⟩ := mem_sortOwnedNodes_props hn
          exact ⟨hM, hSt ▸ hrLt, hIn, hOut⟩)
        env trivial
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      obtain ⟨sa, sfi, sci, hFind, hSfi, hSci, hScCV⟩ := hf.scopeConcs_complete r hr1 hrLt
      obtain ⟨_, _, hScV⟩ := ha.scopeValid_of_find hr1 hrLt hFind
      have hSFV := hf.scopeFoldValid hr1 hrLt hSfi
      have hEffMW : al.folded.effectiveMaxWorkersAt r = sci.effectiveMaxWorkers := by
        unfold FoldedPipeline.effectiveMaxWorkersAt; rw [hSci]
      simp only [beq_false_of_ne hr0, Bool.false_eq_true, ↓reduceIte, hFind, hSfi, hSci, hEffMW]
      have hpStep : isPureExpr sa.step = true := hScV.step_safe.1
      have hpLB : isPureIntervalExpr sfi.loopBounds = true := isPureIntervalExpr_of_safe hSFV.loopBounds_safe
      have hpMin : isPureExpr (sfi.loopBounds.min.getD (.const 0)) = true := by
        cases hm : sfi.loopBounds.min with | none => rfl | some e => exact (hSFV.loopBounds_safe.1 e hm).1
      have hWrapOMVStep : ∀ (P : Env → Prop) (s : Stmt),
          (∀ e, (∃ sv, evalPureInt fnEnv e sa.step = .ok sv ∧ 0 < sv) → P e) →
          (∀ e, P e → ∀ mv, sfi.origMinVar? = some mv → ∀ val, P (e.set mv val)) →
          (∀ e, P e → SemReadyStmt fnEnv I e s) →
          SemReadyStmt fnEnv I env (if isStaticPosConst sa.step then
            (match sfi.origMinVar? with | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] s false false none | none => s)
          else Stmt.mkBlock [.check (.lt (.const 0) sa.step),
            (match sfi.origMinVar? with | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] s false false none | none => s)]) := by
        intro P s hPosP hOmvP hS
        have hOmv : ∀ e, P e → SemReadyStmt fnEnv I e (match sfi.origMinVar? with
            | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] s false false none | none => s) := by
          intro e hPe; cases hO : sfi.origMinVar? with
          | none => exact hS e hPe
          | some mv =>
            refine ⟨rfl, by simp [isPureExprLets, hpMin], fun e' st hL => ?_⟩
            simp only [evalLetExprBindings, bind, Except.bind] at hL
            cases hEv : evalExpr fnEnv (fun _ => true) e st (sfi.loopBounds.min.getD (.const 0)) with
            | error _ => rw [hEv] at hL; cases hL
            | ok pv =>
              rw [hEv] at hL; simp only [Except.ok.injEq, Prod.mk.injEq] at hL
              rcases hL with ⟨rfl, _⟩; exact hS _ (hOmvP e hPe mv hO pv.1)
        by_cases hStat : isStaticPosConst sa.step = true
        · simp only [hStat, ↓reduceIte]
          cases hs : sa.step with
          | const k =>
            rw [hs] at hStat; simp only [isStaticPosConst, decide_eq_true_eq] at hStat
            exact hOmv env (hPosP env ⟨k, by simp [hs, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind], hStat⟩)
          | _ => simp [hs, isStaticPosConst] at hStat
        · simp only [hStat, Bool.false_eq_true, ↓reduceIte]
          refine semReadyStmt_mkBlock ⟨Or.inl (by simp [Expr.lt, isPureExpr, hpStep]), fun hPost => ⟨?_, fun _ => trivial⟩⟩
          exact semReady_mono.1 _ (fun _ => Or.inl) (hOmv env (hPosP env (hPost sa.step (by simp [checkPosExpr, Expr.lt, hpStep]))))
      rcases hScCV.mode_trichotomy with ⟨_, hS0, _, _, _⟩ | ⟨_, hS0, _, _, _, _⟩ | ⟨_, hS2, hSLe, _, semSym, initVar, hSem, hInit, hNeVar⟩
      · simp only [hS0, show ¬ (2 ≤ (0 : Nat)) by omega, ↓reduceIte, emitSyncBuffers]
        refine hWrapOMVStep (fun _ => True) _ (fun _ _ => trivial) (fun _ _ _ _ _ => trivial) fun e _ =>
          ⟨hScCV.effectiveMaxWorkers_safe.1, hpLB, hpStep, fun _ _ _ _ _ _ _ _ => by
            have hEach : ∀ i, SemReadyStmt fnEnv I (e.set sa.loopVar (.int i)) _ := fun i =>
              liftBody3_semReady hal hrLt hpStep I (fun _ => True) _
                (fun e0 _ => semReadyStmt_mkBlock (semReadyList_of_forall fun s hs => hItemsAll s hs I e0))
                (fun _ _ _ _ _ _ _ => trivial) (fun _ _ _ _ _ => trivial) _ trivial
            exact ⟨semReadyLoopIters_of_forall fun i _ => hEach i, fun _ _ i _ => hEach i⟩⟩
      · simp only [hS0, show ¬ (2 ≤ (0 : Nat)) by omega, ↓reduceIte, emitSyncBuffers]
        refine hWrapOMVStep (fun _ => True) _ (fun _ _ => trivial) (fun _ _ _ _ _ => trivial) fun e _ =>
          ⟨hScCV.effectiveMaxWorkers_safe.1, hpLB, hpStep, fun _ _ _ _ _ _ _ _ => by
            have hEach : ∀ i, SemReadyStmt fnEnv I (e.set sa.loopVar (.int i)) _ := fun i =>
              liftBody3_semReady hal hrLt hpStep I (fun _ => True) _
                (fun e0 _ => semReadyStmt_mkBlock (semReadyList_of_forall fun s hs => hItemsAll s hs I e0))
                (fun _ _ _ _ _ _ _ => trivial) (fun _ _ _ _ _ => trivial) _ trivial
            exact ⟨semReadyLoopIters_of_forall fun i _ => hEach i, fun _ _ i _ => hEach i⟩⟩
      · simp only [hS2, ↓reduceIte, hSem]
        have hStepAgOMV : ∀ (e : Env) mv (val : RuntimeVal), sfi.origMinVar? = some mv →
            evalPureInt fnEnv (e.set mv val) sa.step = evalPureInt fnEnv e sa.step := fun e mv val hOmv =>
          evalPureInt_agreeOn_scope hScV.step_safe fun w hw => Env.set_ne e val fun hEq => by
            subst hEq
            have h1 := (hf.origMinVars_range sfi (List.mem_of_find?_eq_some hSfi) w hOmv).1
            have h2 := hw.1; have h3 := ha.san_next_le; omega
        refine hWrapOMVStep (fun e => ∃ sv, evalPureInt fnEnv e sa.step = .ok sv ∧ 0 < sv) _
          (fun _ h => h) (fun e ⟨sv, hEv, hPos⟩ mv hO val => ⟨sv, (hStepAgOMV e mv val hO).trans hEv, hPos⟩)
          fun loopEnv ⟨stepVal, hEvStep, hStepPos⟩ =>
            syncScope_semReady hal hr1 hrLt hFind hSfi hSci hS2 (by simpa [itemStmts] using hSLe)
              hSem hInit hNeVar hEvStep hStepPos hItemsAll

private theorem emitRawPipeline_semReady {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) (fnEnv : PureExprEnv) (I : BufPtr → Prop) (env : Env) :
    SemReadyStmt fnEnv I env (emitRawPipeline al).body := by
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have hWrapChecks : ∀ {cs : List Stmt} {b : Stmt},
      (∀ s ∈ cs, ∃ c, s = .check c ∧ isPureExpr c = true) → (∀ e, SemReadyStmt fnEnv I e b) →
      ∀ e, SemReadyStmt fnEnv I e (if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) := by
    intro cs b hC hb e; split; · exact hb e
    refine semReadyStmt_mkBlock (semReadyList_of_forall fun s hs => ?_)
    simp only [List.mem_append, List.mem_singleton] at hs
    rcases hs with h1 | rfl
    · obtain ⟨c, rfl, hp⟩ := hC s h1; exact Or.inl hp
    · exact hb e
  have hOptChecks : ∀ {p : Bool} {cs : List Stmt} {b : Stmt},
      (∀ s ∈ cs, ∃ c, s = .check c ∧ isPureExpr c = true) → (∀ e, SemReadyStmt fnEnv I e b) →
      ∀ e, SemReadyStmt fnEnv I e (if p then b else if cs.isEmpty then b else Stmt.mkBlock (cs ++ [b])) := by
    intro p cs b hC hb e; split
    · exact hb e
    · exact hWrapChecks hC hb e
  set s0 := makeLoop al (al.ap.spec.loops.size + 1) 0
  have hS0 : ∀ e, SemReadyStmt fnEnv I e s0 :=
    makeLoop_semReady hal fnEnv (al.ap.spec.loops.size + 1) 0 (Nat.zero_lt_succ _) I
  set s0' := emitExtOutAliasClones al s0
  have hS0' : ∀ e, SemReadyStmt fnEnv I e s0' := by
    dsimp only [s0']; unfold emitExtOutAliasClones
    suffices ∀ xs : List (Var × Nat), ∀ e, SemReadyStmt fnEnv I e (xs.foldr (fun (outSym, k) acc =>
        if al.forest.parentOf.any (fun (_, p, _) => p == outSym) then .cloneBuffer ⟨al.nextVarId + 3 + k⟩ outSym acc else acc)
        s0) from this _
    intro xs; induction xs with
    | nil => exact hS0
    | cons p r ih => intro e; dsimp only [List.foldr_cons]; split; · exact fun _ => ih _
                     · exact ih e
  set s0'' := emitAliasCropChecks al s0'
  have hS0'' : ∀ e, SemReadyStmt fnEnv I e s0'' := by
    dsimp only [s0'']; unfold emitAliasCropChecks; dsimp only; refine hWrapChecks (fun s hs => ?_) hS0'
    obtain ⟨⟨_, _, tr⟩, _, hTr⟩ := List.mem_flatMap.mp hs; dsimp only at hTr
    cases hsf : al.ap.findSanFunc? tr.copyFunc <;> simp [hsf] at hTr; rename_i sf
    cases hsi : sf.inputs[tr.inputIdx]? <;> simp [hsi] at hTr; rename_i sinp
    have hSfP := ha.sanFuncs_props sf (List.mem_of_find?_eq_some hsf)
    have hkLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hsi).1; have := hSfP.inputs_len; omega
    have hIP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hsi (List.getElem?_eq_getElem hkLt)
    rcases hTr with ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheck (boxSafe_true_of_scope hIP.outputCrop_safe)⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheck (boxSafe_true_of_scope hIP.inputCrop_safe)⟩
  set s1 := emitExtCopyCoverChecks al.ap s0''
  have hS1 : ∀ e, SemReadyStmt fnEnv I e s1 := by
    dsimp only [s1]; rw [emitExtCopyCoverChecks_eq]; exact hWrapChecks (extCopyCoverChecks_pure ha) hS0''
  set s2 := addInputChecks al.ap s1
  have hS2 : ∀ e, SemReadyStmt fnEnv I e s2 := by
    dsimp only [s2]; unfold addInputChecks; refine hOptChecks (fun s hs => ?_) hS1
    obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
    cases hRq : getBoxAssoc al.ap.rootReqBounds v with | none => simp [hRq] at hsV | some rqBox =>
    rw [hRq] at hsV; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
    obtain ⟨b, hfb, _⟩ := hv.inputs_valid v (ha.spec_eq ▸ hvIn)
    have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    obtain ⟨rqBox', hRq', _, hSafe, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ ha.spec_eq ▸ hvIn))
    rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
    have hIvS := intervalSafe_true_of_scope (hSafe iv (mem_of_mem_zipIdx hmem))
    refine ⟨_, rfl, ?_⟩
    simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
    exact ⟨isPureExpr_intervalEmptyGuardExpr hIvS,
      by cases hm : iv.min with | none => rfl | some e => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 e hm).1],
      by cases hM : iv.max with | none => rfl | some e => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 e hM).1]⟩
  set s3 := defineConstants al.ap s2
  have hS3 : ∀ e, SemReadyStmt fnEnv I e s3 := fun e => by
    dsimp only [s3]; unfold defineConstants; dsimp only; split; · exact hS2 e
    refine ⟨rfl, isPureExprLets_of_forall' fun p hp => ?_, fun _ _ _ => hS2 _⟩
    obtain ⟨b, _, hEq⟩ := List.mem_filterMap.mp hp; cases hb : b.constant <;> simp [hb] at hEq; rcases hEq with ⟨_, rfl⟩; rfl
  set s4 := defineHoistedScalars al.ap s3
  have hS4 : ∀ e, SemReadyStmt fnEnv I e s4 := fun e => by
    dsimp only [s4]; unfold defineHoistedScalars; split; · exact hS3 e
    refine ⟨rfl, isPureExprLets_of_forall' fun p hp => ?_, fun _ _ _ => hS3 _⟩
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp; simp [Expr.add, isPureExpr, (ha.hoisted_ids_range q hq).2.2.1.1]
  set s5 := al.ap.sanitizer.defineReplacements s4
  have hS5 : ∀ e, SemReadyStmt fnEnv I e s5 := fun e => by
    dsimp only [s5]; unfold Sanitizer.defineReplacements; split; · exact hS4 e
    exact ⟨rfl, isPureExprLets_of_forall' fun p hp => (ha.san_wf.repl_bounds p hp).2.2.1, fun _ _ _ => hS4 _⟩
  set s6 := if al.ap.spec.options.noChecks then s5 else
    let cs := (al.ap.spec.inputs.flatMap fun v => checkBufferConstraintStmts al.ap.spec v false) ++
      (al.ap.spec.outputs.flatMap fun v => checkBufferConstraintStmts al.ap.spec v true)
    if cs.isEmpty then s5 else Stmt.mkBlock (cs ++ [s5])
  have hS6 : ∀ e, SemReadyStmt fnEnv I e s6 := by
    dsimp only [s6]; refine hOptChecks (fun s hs => ?_) hS5
    rcases List.mem_append.mp hs with h1 | h2
    · obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp h1
      exact checkBufferConstraintStmts_pure hv (List.mem_append_left _ (ha.spec_eq ▸ hvIn)) false s (ha.spec_eq ▸ hsV)
    · obtain ⟨v, hvOut, hsV⟩ := List.mem_flatMap.mp h2
      exact checkBufferConstraintStmts_pure hv (List.mem_append_right _ (ha.spec_eq ▸ hvOut)) true s (ha.spec_eq ▸ hsV)
  set s7 := defineSpecLets al.ap.spec s6
  have hS7 : ∀ e, SemReadyStmt fnEnv I e s7 := fun e => by
    dsimp only [s7]; unfold defineSpecLets; split; · exact hS6 e
    exact ⟨rfl, isPureExprLets_of_forall' fun p hp => hv.lets_pure p (ha.spec_eq ▸ hp), fun _ _ _ => hS6 _⟩
  unfold emitRawPipeline; dsimp only
  exact hOptChecks (fun s hs => let ⟨v, _, hsV⟩ := List.mem_flatMap.mp hs; checkBufferStmts_pure al.ap.spec v s hsV) hS7 env

end EmitSemReady

/-! ### Section 3: Trace-Level Semaphore Replacement -/

section TraceSemReset

/-- Continuation and task-level init-before-use invariants. -/
def SemReadyKont (fnEnv : PureExprEnv) : (BufPtr → Prop) → Prop → List KontFrame → Prop
  | _, _, [] => True
  | I, post, .seq rest env :: k =>
      (post → SemReadyList fnEnv I env rest) ∧
      SemReadyKont fnEnv (fun p => I p ∨ listGuaranteedInits fnEnv env rest p) True k
  | I, _, .restoreEnv _ :: k => SemReadyKont fnEnv I True k
  | I, _, .freeOnExit _ _ :: k => SemReadyKont fnEnv I True k
  | I, _, .loopNext sym iters body env :: k =>
      SemReadyLoopIters fnEnv (fun I' e' => SemReadyStmt fnEnv I' e' body) env sym body I iters ∧
      SemReadyKont fnEnv (fun p => I p ∨ loopItersGuaranteedInits fnEnv env sym body iters p) True k
  | I, _, .joinLoop _ _ :: k => SemReadyKont fnEnv I True k
  | _, _, .joinAsync _ _ :: _ => False

def SemReadyTask (fnEnv : PureExprEnv) (I : BufPtr → Prop) : TaskStatus → Prop
  | .running s env k =>
      SemReadyStmt fnEnv I env s ∧
      SemReadyKont fnEnv (fun p => I p ∨ stmtGuaranteedInits fnEnv env s p) (CheckPosPost fnEnv env s) k
  | .returnOk k => SemReadyKont fnEnv I True k
  | .done _ => True
  | .unwindFail _ _ => False

private theorem semReadyKont_mono {fnEnv : PureExprEnv} :
    ∀ {k : List KontFrame} {I J : BufPtr → Prop} {p₁ p₂ : Prop},
      (∀ p, I p → J p) → (p₂ → p₁) →
      SemReadyKont fnEnv I p₁ k → SemReadyKont fnEnv J p₂ k := by
  intro k; induction k with
  | nil => intros; trivial
  | cons f k ih =>
    intro I J p₁ p₂ hIJ hP h
    cases f with
    | seq rest env =>
      exact ⟨fun hp2 => semReady_mono.2 rest hIJ (h.1 (hP hp2)),
        ih (fun p hp => hp.elim (Or.inl ∘ hIJ p) Or.inr) id h.2⟩
    | restoreEnv _ | freeOnExit _ _ | joinLoop _ _ => exact ih hIJ id h
    | loopNext sym iters body env =>
      exact ⟨semReadyLoopIters_mono
          (P := fun I' e' => SemReadyStmt fnEnv I' e' body)
          (Q := fun I' e' => SemReadyStmt fnEnv I' e' body)
          (fun _ _ e hSub => semReady_mono.1 body (env := e) hSub) hIJ h.1,
        ih (fun p hp => hp.elim (fun h' => Or.inl (hIJ p h')) Or.inr) id h.2⟩
    | joinAsync _ _ => exact h

private theorem semReadyTask_mono {fnEnv : PureExprEnv} {I J : BufPtr → Prop}
    (hIJ : ∀ p, I p → J p) {ts : TaskStatus} (h : SemReadyTask fnEnv I ts) :
    SemReadyTask fnEnv J ts := by
  cases ts with
  | running s env k =>
    exact ⟨semReady_mono.1 s hIJ h.1, semReadyKont_mono (fun p hp => hp.elim (Or.inl ∘ hIJ p) Or.inr) id h.2⟩
  | returnOk k => exact semReadyKont_mono hIJ id h
  | done _ => trivial
  | unwindFail _ _ => exact h

private theorem evalSemPairs_foldl_agree {I : BufPtr → Prop} {s₁ s₂ : Semaphores}
    (hAg : SemsAgreeOn I s₁ s₂) (f : Int → Int) :
    ∀ (pairs : List (BufPtr × Int)), (∀ p ∈ pairs, I p.1) →
      SemsAgreeOn I (pairs.foldl (fun s (p, c) => s.add p (f c)) s₁)
        (pairs.foldl (fun s (p, c) => s.add p (f c)) s₂)
  | [], _ => hAg
  | (ptr, cnt) :: rest, hIn => by
    simp only [List.foldl_cons]
    refine evalSemPairs_foldl_agree (fun q hq => ?_) f rest (fun x hx => hIn x (List.mem_cons_of_mem _ hx))
    unfold Semaphores.add; split
    · rename_i hEq; simp only [beq_iff_eq] at hEq; subst hEq; rw [hAg q hq]
    · exact hAg q hq

private theorem eval_checkPosPost {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st₁ : RuntimeState} {cond : Expr} {v : RuntimeVal}
    (hEv : evalExpr fnEnv td env st cond = .ok (v, st₁)) (hTr : v.isTruthy = true) :
    CheckPosPost fnEnv env (.check cond) := by
  intro e he
  cases cond with
  | binOp op a b =>
    cases op with
    | lt =>
      cases a with
      | const c =>
        by_cases h0 : c = 0
        · subst h0; simp only [checkPosExpr] at he
          split at he
          · rename_i hpB; simp only [Option.some.injEq] at he; subst e
            simp only [evalExpr, bind, Except.bind] at hEv
            cases hb : evalExpr fnEnv td env st b with
            | error _ => rw [hb] at hEv; cases hEv
            | ok pb =>
              rcases pb with ⟨vb, stb⟩; rw [hb] at hEv; dsimp only at hEv
              obtain ⟨hPB, _⟩ := (evalExpr_of_pure_ok_iff hpB).mp hb
              cases vb with
              | int n =>
                simp only [evalBinOp, evalIntBinOp, Except.ok.injEq, Prod.mk.injEq] at hEv
                rcases hEv with ⟨rfl, _⟩
                simp only [RuntimeVal.isTruthy, ofBool, bne_iff_ne, ne_eq] at hTr
                refine ⟨n, evalPureInt_eq_ok_iff.mpr hPB, ?_⟩
                by_contra hLe; have : decide ((0 : Int) < n) = false := decide_eq_false hLe; simp [this] at hTr
              | _ => cases hEv
          · cases he
        · cases c with
          | negSucc _ => dsimp [checkPosExpr] at he; cases he
          | ofNat m =>
            cases m with
            | zero => exact absurd rfl h0
            | succ _ => dsimp [checkPosExpr] at he; cases he
      | _ => simp [checkPosExpr] at he
    | _ => simp [checkPosExpr] at he
  | _ => simp [checkPosExpr] at he

private theorem evalIntExpr_to_evalPureInt {fnEnv : PureExprEnv} {env : Env} {e : Expr}
    {n : Int} {st' : RuntimeState} (hp : isPureExpr e = true)
    (h : evalIntExpr fnEnv (fun _ => false) env {} e = .ok (n, st')) :
    evalPureInt fnEnv env e = .ok n := by
  unfold evalIntExpr at h
  cases he : evalExpr fnEnv (fun _ => false) env {} e with
  | error _ => rw [he] at h; cases h
  | ok pv =>
    rcases pv with ⟨v, s'⟩; rw [he] at h
    cases v with
    | int m =>
      simp only [bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, _⟩
      exact evalPureInt_eq_ok_iff.mpr (evalExpr_of_pure_ok_iff hp |>.mp he).1
    | _ => simp [bind, Except.bind] at h

private theorem evalLoopHeader_pure {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st sh₁ sh₂ sh₃ : RuntimeState} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr}
    {mw step : Int} {iv : Interval}
    (hpMw : isPureExpr mwE = true) (hpBnd : isPureIntervalExpr bounds = true) (hpStp : isPureOptExpr stepE? = true)
    (hMw : evalIntExpr fnEnv td env st mwE = .ok (mw, sh₁))
    (hBnd : evalIntervalExpr fnEnv td env sh₁ bounds = .ok (iv, sh₂))
    (hStp : evalOptIntExpr fnEnv td env sh₂ stepE? 1 = .ok (step, sh₃)) :
    sh₁ = st ∧ sh₂ = st ∧ sh₃ = st ∧
    evalPureInt fnEnv env mwE = .ok mw ∧
    evalPureInterval fnEnv env bounds = .ok (some iv.min, some iv.max) ∧
    (match (generalizing := false) stepE? with | none => step = 1 | some e => evalPureInt fnEnv env e = .ok step) := by
  have h1 := evalIntExpr_rel_ok hpMw (envValRel_refl _) hMw
  rcases h1 with ⟨rfl, hMwA⟩
  have h2 := evalIntervalExpr_rel_ok hpBnd (envValRel_refl _) hBnd
  rcases h2 with ⟨rfl, hBndA⟩
  have h3 := evalOptIntExpr_rel_ok hpStp (envValRel_refl _) hStp
  rcases h3 with ⟨rfl, hStpA⟩
  have hPMw : evalPureInt fnEnv env mwE = .ok mw :=
    evalIntExpr_to_evalPureInt hpMw ((evalIntExpr_td fnEnv (fun _ => false) td hpMw).trans (hMwA {}))
  have hPBnd : evalPureInterval fnEnv env bounds = .ok (some iv.min, some iv.max) := by
    have h0 := (evalIntervalExpr_td fnEnv (fun _ => false) td hpBnd).trans (hBndA {})
    simp only [isPureIntervalExpr, Bool.and_eq_true] at hpBnd
    unfold evalIntervalExpr at h0; rcases bounds with ⟨lo?, hi?⟩; dsimp only at hpBnd h0 ⊢
    cases lo? with
    | none => simp at h0
    | some eLo =>
      cases hi? with
      | none => simp at h0
      | some eHi =>
        simp only [bind, Except.bind] at h0
        cases hLo : evalIntExpr fnEnv (fun _ => false) env {} eLo with
        | error _ => rw [hLo] at h0; cases h0
        | ok pLo =>
          rcases pLo with ⟨loV, sLo⟩; rw [hLo] at h0; dsimp only at h0
          obtain ⟨hLoSt, _⟩ := evalIntExpr_rel_ok hpBnd.1 (envValRel_refl _) hLo; rw [hLoSt] at h0
          cases hHi : evalIntExpr fnEnv (fun _ => false) env {} eHi with
          | error _ => rw [hHi] at h0; cases h0
          | ok pHi =>
            rcases pHi with ⟨hiV, sHi⟩; rw [hHi] at h0
            simp only [Except.ok.injEq, Prod.mk.injEq] at h0
            rcases h0 with ⟨hIvEq, _⟩; subst iv
            exact (evalPureInterval_iff ..).mpr
              ⟨evalIntExpr_to_evalPureInt hpBnd.1 hLo, evalIntExpr_to_evalPureInt hpBnd.2 hHi⟩
  have hPStp : match (generalizing := false) stepE? with | none => step = 1 | some e => evalPureInt fnEnv env e = .ok step := by
    cases stepE? with
    | none => simp [evalOptIntExpr] at hStp; exact hStp.symm
    | some e =>
      exact evalIntExpr_to_evalPureInt hpStp ((evalOptIntExpr_td fnEnv (fun _ => false) td hpStp).trans (hStpA {}))
  exact ⟨rfl, rfl, rfl, hPMw, hPBnd, hPStp⟩

private theorem loop_guaranteedInits_to_iters {fnEnv : PureExprEnv} {env : Env}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
    {mw step : Int} {iv : Interval} {iters : List Int} {p : BufPtr}
    (hPMw : evalPureInt fnEnv env mwE = .ok mw)
    (hPBnd : evalPureInterval fnEnv env bounds = .ok (some iv.min, some iv.max))
    (hPStp : match stepE? with | none => step = 1 | some e => evalPureInt fnEnv env e = .ok step)
    (hIt : loopIters iv step = some iters)
    (hG : stmtGuaranteedInits fnEnv env (.loop sym mwE bounds stepE? body) p) :
    loopItersGuaranteedInits fnEnv env sym body iters p ∧ mw = 1 := by
  cases mwE with
  | const mwC =>
    cases mwC with
    | negSucc _ => exact False.elim hG
    | ofNat k =>
      cases k with | zero => exact False.elim hG | succ k' =>
      cases k' with | succ _ => exact False.elim hG | zero =>
      rcases bounds with ⟨lo?, hi?⟩
      cases lo? with
      | none => exact False.elim hG
      | some loE =>
        cases loE with
        | const loC =>
          cases loC with | negSucc _ => exact False.elim hG | ofNat m =>
          cases m with | succ _ => exact False.elim hG | zero =>
          cases hi? with
          | none => exact False.elim hG
          | some hiE =>
            cases stepE? with
            | none => exact False.elim hG
            | some stpE =>
              cases stpE with
              | const stpC =>
                cases stpC with | negSucc _ => exact False.elim hG | ofNat sN =>
                cases sN with | zero => exact False.elim hG | succ sN' =>
                cases sN' with | succ _ => exact False.elim hG | zero =>
                obtain ⟨hi, hHi, c, hc0, hc1, hB⟩ := hG
                have hMw1 : mw = 1 := by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hPMw; exact hPMw.symm
                have hStp1 : step = 1 := by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hPStp; exact hPStp.symm
                obtain ⟨hLoEq, hHiEq⟩ := (evalPureInterval_iff ..).mp hPBnd
                unfold OptEndpointEval at hLoEq hHiEq; dsimp only at hLoEq hHiEq
                have hMin0 : iv.min = 0 := by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hLoEq; exact hLoEq.symm
                have hMaxEq : iv.max = hi := by rw [hHi, Except.ok.injEq] at hHiEq; exact hHiEq.symm
                subst hStp1
                have hIvEq : iv = ⟨0, hi⟩ := by cases iv; dsimp only at hMin0 hMaxEq; subst hMin0; subst hMaxEq; rfl
                subst hIvEq
                obtain ⟨its', hIt', hMem⟩ := mem_loopIters_pos (iv := ⟨0, hi⟩) (by omega : (0 : Int) < 1) c
                rw [hIt, Option.some.injEq] at hIt'; subst its'
                exact ⟨⟨c, hMem.mpr ⟨c.toNat, by omega, hc1⟩, hB⟩, hMw1⟩
              | _ => exact False.elim hG
        | _ => exact False.elim hG
  | _ => exact False.elim hG

private theorem noFailStep_replace_sems_check {opEnv : OpEnv} {tid : TaskId}
    {I : BufPtr → Prop} {cs : ConcState} {sems₂ : Semaphores}
    {env : Env} {k : List KontFrame} {cond : Expr} {v : RuntimeVal} {sh₁ : RuntimeState}
    (hReady : ∀ t ∈ cs.tasks, SemReadyTask opEnv.exprFns I t)
    (hAg : SemsAgreeOn I cs.shared.sems sems₂)
    (hAt : cs.tasks[tid.id]? = some (.running (.check cond) env k))
    (hEv : evalExpr opEnv.exprFns cs.isTaskDone env cs.shared cond = .ok (v, sh₁))
    (hTr : v.isTruthy = true) :
    ∃ (I' : BufPtr → Prop) (sems₂' : Semaphores),
      NoFailStep opEnv tid false
        { cs with shared := { cs.shared with sems := sems₂ } }
        { (cs.setTask tid (.returnOk k)) with shared := { sh₁ with sems := sems₂' } } ∧
      (∀ t ∈ (cs.setTask tid (.returnOk k)).tasks, SemReadyTask opEnv.exprFns I' t) ∧
      SemsAgreeOn I' sh₁.sems sems₂' := by
  have hSetReady : ∀ {I' : BufPtr → Prop} {tsNew : TaskStatus},
      (∀ p, I p → I' p) → SemReadyTask opEnv.exprFns I' tsNew →
      ∀ t ∈ (cs.setTask tid tsNew).tasks, SemReadyTask opEnv.exprFns I' t := by
    intro I' tsNew hSub hNew t ht
    obtain ⟨idx, hidx, rfl⟩ := List.getElem_of_mem ht; simp only [ConcState.setTask, List.length_set] at hidx
    by_cases hEq : idx = tid.id
    · subst hEq; simp only [ConcState.setTask, List.getElem_set_self]; exact hNew
    · simp only [ConcState.setTask, List.getElem_set_ne (Ne.symm hEq)]
      exact semReadyTask_mono hSub (hReady _ (List.getElem_mem hidx))
  obtain ⟨hSR, hK⟩ := hReady _ (List.mem_of_getElem? hAt)
  have hPost : CheckPosPost opEnv.exprFns env (.check cond) := eval_checkPosPost hEv hTr
  rcases hSR with hpC | hSemC
  · obtain ⟨hP, rfl⟩ := (evalExpr_of_pure_ok_iff hpC).mp hEv
    have hEv2 := (evalExpr_of_pure_ok_iff (td := cs.isTaskDone) (st := { cs.shared with sems := sems₂ }) hpC).mpr ⟨hP, rfl⟩
    have hNoGuar : ∀ p, ¬ stmtGuaranteedInits opEnv.exprFns env (.check cond) p := fun p hg => by
      cases cond with
      | intrinsic fn args =>
        cases fn with
        | semaphoreInit => simp [isPureExpr, isPureIntrinsic] at hpC
        | _ => exact hg
      | _ => exact hg
    refine ⟨I, sems₂, .step_check_pass hAt hEv2 hTr,
      hSetReady (fun _ h => h) (semReadyKont_mono (fun p hp => hp.elim id (fun hg => False.elim (hNoGuar p hg))) (fun _ => hPost) hK), hAg⟩
  · cases cond with
    | intrinsic fn args =>
      cases fn with
      | semaphoreInit =>
        cases args with
        | nil => cases hSemC
        | cons a rest =>
          cases a with
          | none => cases hSemC
          | some ptrE =>
            cases rest with
            | nil => cases hSemC
            | cons cntE? rest2 =>
              cases rest2 with
              | cons _ _ => cases hSemC
              | nil =>
                rcases hSemC with ⟨hpPtr, hpCnt⟩
                simp only [evalExpr, bind, Except.bind] at hEv
                cases hP : evalExpr opEnv.exprFns cs.isTaskDone env cs.shared ptrE with
                | error _ => rw [hP] at hEv; cases hEv
                | ok p1 =>
                  rcases p1 with ⟨sv, st₁⟩; rw [hP] at hEv; dsimp only at hEv
                  obtain ⟨hPPtr, rfl⟩ := (evalExpr_of_pure_ok_iff hpPtr).mp hP
                  cases sv with
                  | ptr op =>
                    cases op with
                    | none => cases hEv
                    | some ptr =>
                      dsimp only at hEv
                      have hEvPtr2 := (evalExpr_of_pure_ok_iff (td := cs.isTaskDone) (st := { cs.shared with sems := sems₂ }) hpPtr).mpr ⟨hPPtr, rfl⟩
                      have hFinish : ∀ (cnt : Int), sh₁ = { cs.shared with sems := cs.shared.sems.set ptr cnt } →
                          evalExpr opEnv.exprFns cs.isTaskDone env { cs.shared with sems := sems₂ }
                            (.intrinsic .semaphoreInit [some ptrE, cntE?]) =
                            .ok (.int 1, { cs.shared with sems := sems₂.set ptr cnt }) →
                          ∃ (I' : BufPtr → Prop) (sems₂' : Semaphores),
                            NoFailStep opEnv tid false
                              { cs with shared := { cs.shared with sems := sems₂ } }
                              { (cs.setTask tid (.returnOk k)) with shared := { sh₁ with sems := sems₂' } } ∧
                            (∀ t ∈ (cs.setTask tid (.returnOk k)).tasks, SemReadyTask opEnv.exprFns I' t) ∧
                            SemsAgreeOn I' sh₁.sems sems₂' := by
                        intro cnt hSh1 hEv2; subst hSh1
                        refine ⟨fun q => I q ∨ q = ptr, sems₂.set ptr cnt, .step_check_pass hAt hEv2 (by decide),
                          hSetReady (fun _ => Or.inl) (semReadyKont_mono (fun q hq => ?_) (fun _ => hPost) hK), fun q hq => ?_⟩
                        · rcases hq with hI | hG
                          · exact Or.inl hI
                          · simp only [stmtGuaranteedInits, evalPurePtr, hPPtr, Option.some.injEq] at hG; exact Or.inr hG.symm
                        · unfold Semaphores.set
                          by_cases hqp : q = ptr
                          · subst hqp; simp
                          · simp only [beq_false_of_ne hqp, Bool.false_eq_true, ↓reduceIte]
                            rcases hq with hI | hEq
                            · exact hAg q hI
                            · exact False.elim (hqp hEq)
                      cases cntE? with
                      | none =>
                        simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                        exact hFinish 0 rfl (by simp [evalExpr, hEvPtr2, bind, Except.bind])
                      | some ce =>
                        dsimp only at hEv
                        cases hC : evalExpr opEnv.exprFns cs.isTaskDone env cs.shared ce with
                        | error _ => rw [hC] at hEv; cases hEv
                        | ok p2 =>
                          rcases p2 with ⟨cv, st₂⟩; rw [hC] at hEv; dsimp only at hEv
                          obtain ⟨hPCnt, rfl⟩ := (evalExpr_of_pure_ok_iff hpCnt).mp hC
                          cases cv with
                          | int cnt =>
                            simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                            have hEvCnt2 := (evalExpr_of_pure_ok_iff (td := cs.isTaskDone) (st := { cs.shared with sems := sems₂ }) hpCnt).mpr ⟨hPCnt, rfl⟩
                            exact hFinish cnt rfl (by simp [evalExpr, hEvPtr2, hEvCnt2, bind, Except.bind])
                          | _ => cases hEv
                  | _ => cases hEv
      | semaphoreSignal =>
        rcases hSemC with ⟨hpArgs, hAllIn⟩
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hP : evalSemPairs opEnv.exprFns cs.isTaskDone env cs.shared .semaphoreSignal args with
        | error _ => rw [hP] at hEv; cases hEv
        | ok pp =>
          rcases pp with ⟨pairs, st₁⟩; rw [hP] at hEv
          simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
          obtain ⟨hPP, rfl⟩ := evalSemPairs_eq_pure hpArgs hP
          have hIn := hAllIn pairs hPP
          have hP2 := evalSemPairs_retarget hpArgs hP sems₂
          let sems₂' := pairs.foldl (fun s (p, c) => s.add p c) sems₂
          have hEv2 : evalExpr opEnv.exprFns cs.isTaskDone env { cs.shared with sems := sems₂ }
              (.intrinsic .semaphoreSignal args) = .ok (.int 1, { cs.shared with sems := sems₂' }) := by
            simp only [evalExpr, bind, Except.bind, hP2, sems₂']
          refine ⟨I, sems₂', .step_check_pass hAt hEv2 (by decide),
            hSetReady (fun _ h => h) (semReadyKont_mono (fun p hp => hp.elim id False.elim) (fun _ => hPost) hK),
            evalSemPairs_foldl_agree hAg id pairs hIn⟩
      | semaphoreWait =>
        rcases hSemC with ⟨hpArgs, hAllIn⟩
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hP : evalSemPairs opEnv.exprFns cs.isTaskDone env cs.shared .semaphoreWait args with
        | error _ => rw [hP] at hEv; cases hEv
        | ok pp =>
          rcases pp with ⟨pairs, st₁⟩; rw [hP] at hEv; dsimp only at hEv
          obtain ⟨hPP, rfl⟩ := evalSemPairs_eq_pure hpArgs hP
          have hIn := hAllIn pairs hPP
          split at hEv; swap; · cases hEv
          rename_i hAllGe
          simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
          have hP2 := evalSemPairs_retarget hpArgs hP sems₂
          have hAllGe2 : pairs.all (fun (p, c) => decide (sems₂ p ≥ c)) = true := by
            rw [List.all_eq_true] at hAllGe ⊢
            intro ⟨p, c⟩ hx; dsimp only at *; rw [← hAg p (hIn (p, c) hx)]; exact hAllGe (p, c) hx
          let sems₂' := pairs.foldl (fun s (p, c) => s.add p (-c)) sems₂
          have hEv2 : evalExpr opEnv.exprFns cs.isTaskDone env { cs.shared with sems := sems₂ }
              (.intrinsic .semaphoreWait args) = .ok (.int 1, { cs.shared with sems := sems₂' }) := by
            simp only [evalExpr, bind, Except.bind, hP2, hAllGe2, ↓reduceIte, sems₂']
          refine ⟨I, sems₂', .step_check_pass hAt hEv2 (by decide),
            hSetReady (fun _ h => h) (semReadyKont_mono (fun p hp => hp.elim id False.elim) (fun _ => hPost) hK),
            evalSemPairs_foldl_agree hAg Neg.neg pairs hIn⟩
      | _ => cases hSemC
    | _ => cases hSemC

private theorem semReadyKont_push_restore {fnEnv : PureExprEnv} {I J : BufPtr → Prop}
    {p₁ p₂ : Prop} {env : Env} {k : List KontFrame}
    (hIJ : ∀ p, I p → J p) (hp₁ : p₁) (hK : SemReadyKont fnEnv I p₁ k) :
    SemReadyKont fnEnv J p₂ (.restoreEnv env :: k) :=
  semReadyKont_mono (k := k) hIJ (fun _ => hp₁) hK

private theorem semReadyKont_push_free {fnEnv : PureExprEnv} {I J : BufPtr → Prop}
    {p₁ p₂ : Prop} {id : AllocId} {env : Env} {k : List KontFrame}
    (hIJ : ∀ p, I p → J p) (hp₁ : p₁) (hK : SemReadyKont fnEnv I p₁ k) :
    SemReadyKont fnEnv J p₂ (.freeOnExit id env :: k) :=
  semReadyKont_mono (k := k) hIJ (fun _ => hp₁) hK

private theorem semReadyKont_push_joinLoop {fnEnv : PureExprEnv} {I J : BufPtr → Prop}
    {p₁ p₂ : Prop} {ws : List TaskId} {env : Env} {k : List KontFrame}
    (hIJ : ∀ p, I p → J p) (hp₁ : p₁) (hK : SemReadyKont fnEnv I p₁ k) :
    SemReadyKont fnEnv J p₂ (.joinLoop ws env :: k) :=
  semReadyKont_mono (k := k) hIJ (fun _ => hp₁) hK

private theorem noFailStep_replace_sems {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {I : BufPtr → Prop} {cs cs' : ConcState} {sems₂ : Semaphores}
    (hReady : ∀ t ∈ cs.tasks, SemReadyTask opEnv.exprFns I t)
    (hAg : SemsAgreeOn I cs.shared.sems sems₂)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∃ (I' : BufPtr → Prop) (sems₂' : Semaphores),
      NoFailStep opEnv tid isPar
        { cs with shared := { cs.shared with sems := sems₂ } }
        { cs' with shared := { cs'.shared with sems := sems₂' } } ∧
      (∀ t ∈ cs'.tasks, SemReadyTask opEnv.exprFns I' t) ∧
      SemsAgreeOn I' cs'.shared.sems sems₂' := by
  have hReadyAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → SemReadyTask opEnv.exprFns I ts :=
    fun h => hReady _ (List.mem_of_getElem? h)
  have hSetReady : ∀ {I' : BufPtr → Prop} {tsNew : TaskStatus},
      (∀ p, I p → I' p) → SemReadyTask opEnv.exprFns I' tsNew →
      ∀ t ∈ (cs.setTask tid tsNew).tasks, SemReadyTask opEnv.exprFns I' t := by
    intro I' tsNew hSub hNew t ht
    obtain ⟨idx, hidx, rfl⟩ := List.getElem_of_mem ht; simp only [ConcState.setTask, List.length_set] at hidx
    by_cases hEq : idx = tid.id
    · subst hEq; simp only [ConcState.setTask, List.getElem_set_self]; exact hNew
    · simp only [ConcState.setTask, List.getElem_set_ne (Ne.symm hEq)]
      exact semReadyTask_mono hSub (hReady _ (List.getElem_mem hidx))
  cases hStep with
  | ret_done hAt =>
    exact ⟨I, sems₂, .ret_done hAt, hSetReady (fun _ h => h) trivial, hAg⟩
  | ret_seq_nil hAt =>
    exact ⟨I, sems₂, .ret_seq_nil hAt, hSetReady (fun _ h => h)
      (semReadyKont_mono (fun p hp => hp.elim id False.elim) id (hReadyAt hAt).2), hAg⟩
  | ret_seq_cons hAt =>
    obtain ⟨hL, hK⟩ := hReadyAt hAt; obtain ⟨hS, hRest⟩ := hL trivial
    refine ⟨I, sems₂, .ret_seq_cons hAt, hSetReady (fun _ h => h) ⟨hS, hRest, ?_⟩, hAg⟩
    refine semReadyKont_mono (fun p hp => ?_) id hK
    rcases hp with hI | hL'
    · exact Or.inl (Or.inl hI)
    · rcases hL' with h1 | h2
      · exact Or.inl (Or.inr h1)
      · exact Or.inr h2
  | ret_restoreEnv hAt =>
    exact ⟨I, sems₂, .ret_restoreEnv hAt, hSetReady (fun _ h => h) (by simpa [SemReadyTask, SemReadyKont] using hReadyAt hAt), hAg⟩
  | ret_freeOnExit hAt =>
    exact ⟨I, sems₂, .ret_freeOnExit hAt, hSetReady (fun _ h => h) (by simpa [SemReadyTask, SemReadyKont] using hReadyAt hAt), hAg⟩
  | ret_loopNext_nil hAt =>
    exact ⟨I, sems₂, .ret_loopNext_nil hAt, hSetReady (fun _ h => h)
      (semReadyKont_mono (fun p hp => hp.elim id fun ⟨_, h, _⟩ => nomatch h) id (hReadyAt hAt).2), hAg⟩
  | ret_loopNext_cons hAt =>
    obtain ⟨⟨hB, hR⟩, hK⟩ := hReadyAt hAt
    refine ⟨I, sems₂, .ret_loopNext_cons hAt, hSetReady (fun _ h => h) ⟨hB, ?_⟩, hAg⟩
    refine ⟨hR, semReadyKont_mono (fun p hp => ?_) id hK⟩
    rcases hp with hI | ⟨j, hj, hg⟩
    · exact Or.inl (Or.inl hI)
    · rcases List.mem_cons.mp hj with rfl | hjr
      · exact Or.inl (Or.inr hg)
      · exact Or.inr ⟨j, hjr, hg⟩
  | ret_joinLoop hAt hAll hFc =>
    exact ⟨I, sems₂, .ret_joinLoop hAt hAll hFc, hSetReady (fun _ h => h) (by simpa [SemReadyTask, SemReadyKont] using hReadyAt hAt), hAg⟩
  | step_nop hAt =>
    exact ⟨I, sems₂, .step_nop hAt, hSetReady (fun _ h => h)
      (semReadyKont_mono (fun p hp => hp.elim id False.elim) (fun _ _ h => nomatch h) (hReadyAt hAt).2), hAg⟩
  | step_block hAt =>
    obtain ⟨hL, hK⟩ := hReadyAt hAt
    exact ⟨I, sems₂, .step_block hAt, hSetReady (fun _ h => h) ⟨fun _ => hL, semReadyKont_mono (fun _ h => h) (fun _ _ h => nomatch h) hK⟩, hAg⟩
  | step_call_ok hAt hIn hOut hSc hOp hCb =>
    obtain ⟨hP, hK⟩ := hReadyAt hAt
    obtain ⟨hPure, rfl⟩ := (evalIntExprList_of_pure_ok_iff hP).mp hSc
    have hSc2 := (evalIntExprList_of_pure_ok_iff (td := cs.isTaskDone) (st := { cs.shared with sems := sems₂ }) hP).mpr ⟨hPure, rfl⟩
    exact ⟨I, sems₂, .step_call_ok (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt hIn hOut hSc2 hOp hCb,
      hSetReady (fun _ h => h) (semReadyKont_mono (fun p hp => hp.elim id False.elim) (fun _ _ h => nomatch h) hK), hAg⟩
  | @step_copy _ _ _ _ _ _ _ _ _ _ _ _ _ sh' hAt hSrc hDst hPad hCopy =>
    obtain ⟨hP, hK⟩ := hReadyAt hAt
    obtain ⟨⟨hSemEq, hTrEq, hNtEq⟩, hRet⟩ := execCopyStmt_nonHeap_and_retarget hP hCopy
    have hCopy2 := hRet sems₂ cs.shared.trace cs.shared.nextTraceToken
    have hShEq : ({ sh' with sems := sems₂ } : RuntimeState) = ⟨sh'.heap, sems₂, cs.shared.trace, cs.shared.nextTraceToken⟩ := by
      cases sh'; simp only at hTrEq hNtEq ⊢; subst hTrEq; subst hNtEq; rfl
    exact ⟨I, sems₂, .step_copy (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt hSrc hDst hPad (hShEq ▸ hCopy2),
      hSetReady (fun _ h => h) (semReadyKont_mono (fun p hp => hp.elim id False.elim) (fun _ _ h => nomatch h) hK), hSemEq.symm ▸ hAg⟩
  | step_let hAt hLets =>
    obtain ⟨⟨_, hP, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, _, _, hAll⟩ := evalLetExprBindings_rel_ok hP (envValRel_refl _) hLets
    have hEq := hAll cs.shared; rw [hLets, Except.ok.injEq, Prod.mk.injEq] at hEq; cases hEq.1
    have hLTrue := (evalLetExprBindings_td opEnv.exprFns (fun _ => true) cs.isTaskDone hP).trans (hAll cs.shared)
    exact ⟨I, sems₂, .step_let (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt (hAll { cs.shared with sems := sems₂ }),
      hSetReady (fun _ h => h) ⟨hBody _ cs.shared hLTrue,
        semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    obtain ⟨⟨hpMw, hpBnd, hpStp, hLoop⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, rfl, rfl, hPMw, hPBnd, hPStp⟩ := evalLoopHeader_pure hpMw hpBnd hpStp hMw hBnd hStp
    obtain ⟨_, hMwA⟩ := evalIntExpr_rel_ok hpMw (envValRel_refl _) hMw
    obtain ⟨_, hBndA⟩ := evalIntervalExpr_rel_ok hpBnd (envValRel_refl _) hBnd
    obtain ⟨_, hStpA⟩ := evalOptIntExpr_rel_ok hpStp (envValRel_refl _) hStp
    obtain ⟨hSeq, _⟩ := hLoop _ _ _ _ hPMw hPBnd hPStp hIt
    refine ⟨I, sems₂, .step_loop_serial (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt (hMwA { cs.shared with sems := sems₂ }) (hBndA { cs.shared with sems := sems₂ }) (hStpA { cs.shared with sems := sems₂ }) hIt,
      hSetReady (fun _ h => h) ⟨hSeq, semReadyKont_mono (fun p hp => ?_) (fun _ _ h => nomatch h) hK⟩, hAg⟩
    exact hp.elim Or.inl fun hg => Or.inr (loop_guaranteedInits_to_iters hPMw hPBnd hPStp hIt hg).1
  | @step_loop_parallel _ _ env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃ hAt hMw hBnd hStp hIt hMwGt hItGt =>
    obtain ⟨⟨hpMw, hpBnd, hpStp, hLoop⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, rfl, rfl, hPMw, hPBnd, hPStp⟩ := evalLoopHeader_pure hpMw hpBnd hpStp hMw hBnd hStp
    obtain ⟨_, hMwA⟩ := evalIntExpr_rel_ok hpMw (envValRel_refl _) hMw
    obtain ⟨_, hBndA⟩ := evalIntervalExpr_rel_ok hpBnd (envValRel_refl _) hBnd
    obtain ⟨_, hStpA⟩ := evalOptIntExpr_rel_ok hpStp (envValRel_refl _) hStp
    obtain ⟨_, hPar⟩ := hLoop _ _ _ _ hPMw hPBnd hPStp hIt
    have hNoGuar : ∀ p, ¬ stmtGuaranteedInits opEnv.exprFns env (.loop sym mwE bounds stepE? body) p := fun p hg => by
      have hMw1 := (loop_guaranteedInits_to_iters hPMw hPBnd hPStp hIt hg).2; omega
    refine ⟨I, sems₂, .step_loop_parallel (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt (hMwA { cs.shared with sems := sems₂ }) (hBndA { cs.shared with sems := sems₂ }) (hStpA { cs.shared with sems := sems₂ }) hIt hMwGt hItGt, fun t ht => ?_, hAg⟩
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at ht
    obtain ⟨idx, hidx, rfl⟩ := List.getElem_of_mem ht; simp only [List.length_set, List.length_append] at hidx
    by_cases hEq : idx = tid.id
    · subst hEq; simp only [List.getElem_set_self]
      change SemReadyKont opEnv.exprFns I True k
      exact semReadyKont_mono (k := k)
        (fun p (hp : I p ∨ stmtGuaranteedInits opEnv.exprFns env (.loop sym mwE bounds stepE? body) p) =>
          hp.elim id (fun hg => False.elim (hNoGuar p hg)))
        (fun _ _ h => nomatch h) hK
    · rw [List.getElem_set_ne (Ne.symm hEq)]
      by_cases hOld : idx < cs.tasks.length
      · rw [List.getElem_append_left hOld]; exact hReady _ (List.getElem_mem hOld)
      · rw [List.getElem_append_right (Nat.le_of_not_lt hOld), List.getElem_map]
        have hLtIt : idx - cs.tasks.length < iters.length := by simp only [List.length_map] at hidx; omega
        have hi : iters[idx - cs.tasks.length] ∈ iters := List.getElem_mem hLtIt
        have hWReady := hPar hMwGt hItGt _ hi
        have hInit : initWorkerTask env body (some sym) = (body, env) := by
          cases body with
          | letStmt lets b2 isCl isCo maxS =>
            rcases hWReady with ⟨rfl, _⟩; rfl
          | _ => rfl
        simp only [hInit]; exact ⟨hWReady, trivial⟩
  | @step_allocate_ok _ _ env k sym stg esE dimExprs body elemSize rawDims id buf hAlloc sh₁ sh₂ hAt hEs hDs hGe hExt hAl =>
    obtain ⟨⟨hpEs, hpDs, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, hEsA⟩ := evalIntExpr_rel_ok hpEs (envValRel_refl _) hEs
    obtain ⟨rfl, hDsA⟩ := evalDimExprs_rel_ok hpDs (envValRel_refl _) hDs
    have hPEs : evalPureInt opEnv.exprFns env esE = .ok elemSize :=
      evalIntExpr_to_evalPureInt hpEs ((evalIntExpr_td opEnv.exprFns (fun _ => false) cs.isTaskDone hpEs).trans (hEsA {}))
    have hDsTrue := (evalDimExprs_td opEnv.exprFns (fun _ => true) cs.isTaskDone hpDs).trans (hDsA cs.shared)
    have hBufEq : buf = mkAllocBuf id (dropTrailingBroadcasts rawDims) elemSize := by
      unfold Heap.alloc at hAl; rcases Prod.mk.inj hAl with ⟨rfl, h2⟩; exact (Prod.mk.inj h2).1.symm
    exact ⟨I, sems₂, .step_allocate_ok (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt (hEsA { cs.shared with sems := sems₂ }) (hDsA { cs.shared with sems := sems₂ }) hGe hExt hAl,
      hSetReady (fun _ h => h) ⟨hBufEq ▸ hBody id elemSize rawDims cs.shared hPEs hDsTrue hGe hExt,
        semReadyKont_push_free (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld hVal =>
    obtain ⟨⟨hpBase, hpEs, hpDs, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, hEsA⟩ := evalOptIntExpr_rel_ok hpEs (envValRel_refl _) hEs
    have hBaseA : sh₂ = cs.shared ∧
        match (generalizing := false) baseE? with
        | none => baseVal? = none ∧ ({ cs.shared with sems := sems₂ } : RuntimeState) = { cs.shared with sems := sems₂ }
        | some be => ∃ bv, evalExpr opEnv.exprFns cs.isTaskDone env { cs.shared with sems := sems₂ } be = .ok (bv, { cs.shared with sems := sems₂ }) ∧ baseVal? = some bv := by
      cases baseE? with
      | none => exact ⟨hBase.2, hBase.1, rfl⟩
      | some be =>
        obtain ⟨bv, hEv, hEq⟩ := hBase
        obtain ⟨hP, rfl⟩ := (evalExpr_of_pure_ok_iff hpBase).mp hEv
        exact ⟨rfl, bv, (evalExpr_of_pure_ok_iff hpBase).mpr ⟨hP, rfl⟩, hEq⟩
    rcases hBaseA with ⟨rfl, hBA⟩
    obtain ⟨rfl, hDsA⟩ := evalDimExprs_rel_ok hpDs (envValRel_refl _) hDs
    exact ⟨I, sems₂, .step_makeBuffer_ok (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt (hEsA { cs.shared with sems := sems₂ }) hBA (hDsA { cs.shared with sems := sems₂ }) hBld hVal,
      hSetReady (fun _ h => h) ⟨hBody buf,
        semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_cloneBuffer hAt hLk =>
    obtain ⟨hBody, hK⟩ := hReadyAt hAt
    exact ⟨I, sems₂, .step_cloneBuffer hAt hLk,
      hSetReady (fun _ h => h) ⟨hBody _, semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_cropBuffer hAt hLk hEv =>
    obtain ⟨⟨hpB, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, hEvA⟩ := evalOptIntervalList_rel_ok hpB (envValRel_refl _) hEv
    exact ⟨I, sems₂, .step_cropBuffer (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt hLk (hEvA { cs.shared with sems := sems₂ }),
      hSetReady (fun _ h => h) ⟨hBody _, semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_cropDim hAt hLk hEv =>
    obtain ⟨⟨hpB, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, hEvA⟩ := evalIntervalExprWithDefault_rel_ok hpB (envValRel_refl _) hEv
    exact ⟨I, sems₂, .step_cropDim (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt hLk (hEvA { cs.shared with sems := sems₂ }),
      hSetReady (fun _ h => h) ⟨hBody _, semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_sliceBuffer hAt hLk hEv =>
    obtain ⟨⟨hpA, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, hEvA⟩ := evalOptIntExprList_rel_ok hpA (envValRel_refl _) hEv
    exact ⟨I, sems₂, .step_sliceBuffer (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt hLk (hEvA { cs.shared with sems := sems₂ }),
      hSetReady (fun _ h => h) ⟨hBody _, semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_sliceDim hAt hLk hEv =>
    obtain ⟨⟨hpA, hBody⟩, hK⟩ := hReadyAt hAt
    obtain ⟨rfl, hEvA⟩ := evalIntExpr_rel_ok hpA (envValRel_refl _) hEv
    exact ⟨I, sems₂, .step_sliceDim (cs := { cs with shared := { cs.shared with sems := sems₂ } }) hAt hLk (hEvA { cs.shared with sems := sems₂ }),
      hSetReady (fun _ h => h) ⟨hBody _, semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_transpose hAt hLk =>
    obtain ⟨hBody, hK⟩ := hReadyAt hAt
    exact ⟨I, sems₂, .step_transpose hAt hLk,
      hSetReady (fun _ h => h) ⟨hBody _, semReadyKont_push_restore (fun p hp => hp.elim Or.inl False.elim) (fun _ h => nomatch h) hK⟩, hAg⟩
  | step_check_pass hAt hEv hTr =>
    exact noFailStep_replace_sems_check hReady hAg hAt hEv hTr

private theorem noFailTrace_replace_sems {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {I : BufPtr → Prop} {cs₀ csEnd : ConcState} {sems₂ : Semaphores}
    (hReady : ∀ t ∈ cs₀.tasks, SemReadyTask opEnv.exprFns I t)
    (hAg : SemsAgreeOn I cs₀.shared.sems sems₂)
    (hTr : NoFailTrace opEnv steps cs₀ csEnd) :
    ∃ semsEnd' : Semaphores,
      NoFailTrace opEnv steps
        { cs₀ with shared := { cs₀.shared with sems := sems₂ } }
        { csEnd with shared := { csEnd.shared with sems := semsEnd' } } := by
  induction hTr generalizing I sems₂ with
  | nil _ => exact ⟨sems₂, .nil _⟩
  | @cons tid isPar rest csA csB csC hStep _ ih =>
    obtain ⟨I', semsB', hStep2, hReadyB, hAgB⟩ := noFailStep_replace_sems hReady hAg hStep
    obtain ⟨semsEnd', hRest2⟩ := ih hReadyB hAgB
    exact ⟨semsEnd', .cons hStep2 hRest2⟩

/-- Replacing `st₀.sems` with `Semaphores.empty` at the start of `preWrapPipe` preserves
    the exact `NoFailTrace` steps, final tasks, and final heap. -/
theorem noFailTrace_preWrapPipe_empty_sems {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {initEnv : Env} {st₀ : RuntimeState} {csEnd : ConcState} :
    let rawBody := (emitRawPipeline al).body
    let s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
    let nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
    let body := implementCopies s1 nextId
    NoFailTrace opEnv steps ⟨[.running body initEnv []], st₀⟩ csEnd →
    ∃ semsEnd' : Semaphores,
      NoFailTrace opEnv steps
        ⟨[.running body initEnv []], { st₀ with sems := Semaphores.empty }⟩
        { csEnd with shared := { csEnd.shared with sems := semsEnd' } } := by
  intro rawBody s1 nextId body hTr
  have hSR1 : SemReadyStmt opEnv.exprFns (fun _ => False) initEnv s1 := by
    dsimp only [s1]
    by_cases hNoAl : spec.options.noAliasBuffers = true
    · simp only [hNoAl, ↓reduceIte]
      exact emitRawPipeline_semReady hal opEnv.exprFns (fun _ => False) initEnv
    · simp only [Bool.not_eq_true] at hNoAl; simp only [hNoAl, Bool.false_eq_true, ↓reduceIte]
      unfold aliasInPlace
      split
      · rename_i hPure
        exact semReadyStmt_of_pureSeq.1 _
          ((aliasInPlaceLoop_preserves spec (countAllocates rawBody) rawBody).2.1 hPure)
          (by have hNC := aliasInPlace_hasNoClosures (emitRawPipeline_hasNoClosures al)
              unfold aliasInPlace at hNC; dsimp only [rawBody] at hPure; simp only [hPure, ↓reduceIte] at hNC; exact hNC)
      · exact emitRawPipeline_semReady hal opEnv.exprFns (fun _ => False) initEnv
  have hSR : SemReadyStmt opEnv.exprFns (fun _ => False) initEnv body :=
    semReadyStmt_implementCopies.1 s1 hSR1
  exact noFailTrace_replace_sems (I := fun _ => False)
    (fun t ht => by simp only [List.mem_singleton] at ht; subst ht; exact ⟨hSR, trivial⟩)
    (fun _ h => False.elim h) hTr

end TraceSemReset

end Slinky.Builder
