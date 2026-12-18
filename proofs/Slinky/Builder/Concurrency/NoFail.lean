/-
Concurrency foundations: lightweight ID permutations (`IdPerm`), syntactic sync well-formedness
(`stmtSyncWellFormed`), explicit-task failure-free transitions (`NoFailStep` / `NoFailTrace`),
the async-free no-fail invariant (`concSteps_noFail_of_root_done_zero`), and lifting
`ConcEvalPipeline rtEnv` to `NoFailTrace` under the canonical `rtEnvSpec opEnv`.
-/

module

public import Slinky.Output.Concurrent
public import Slinky.Builder.InPlace.LockstepHelpers
public import Slinky.Builder.InPlace.TopLevel
public import Slinky.Builder.Emit

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Lightweight Bijections (`IdPerm`) on `AllocId` / `TaskId` -/

/-- Lightweight total bijection on `α` (avoids heavy Mathlib group-theory imports). -/
structure IdPerm (α : Type) where
  toFun : α → α
  invFun : α → α
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ y, toFun (invFun y) = y

namespace IdPerm

def refl (α : Type) : IdPerm α where
  toFun := id
  invFun := id
  left_inv _ := rfl
  right_inv _ := rfl

def symm {α : Type} (p : IdPerm α) : IdPerm α where
  toFun := p.invFun
  invFun := p.toFun
  left_inv := p.right_inv
  right_inv := p.left_inv

def comp {α : Type} (q p : IdPerm α) : IdPerm α where
  toFun x := q.toFun (p.toFun x)
  invFun y := p.invFun (q.invFun y)
  left_inv x := by simp [q.left_inv, p.left_inv]
  right_inv y := by simp [p.right_inv, q.right_inv]

theorem inj {α : Type} (p : IdPerm α) {x y : α} (h : p.toFun x = p.toFun y) : x = y := by
  have := congrArg p.invFun h; simpa [p.left_inv] using this

theorem inv_inj {α : Type} (p : IdPerm α) {x y : α} (h : p.invFun x = p.invFun y) : x = y := by
  have := congrArg p.toFun h; simpa [p.right_inv] using this

theorem toFun_eq_iff {α : Type} (p : IdPerm α) (x y : α) :
    p.toFun x = y ↔ x = p.invFun y :=
  ⟨fun h => by rw [← h, p.left_inv], fun h => by rw [h, p.right_inv]⟩

def swap {α : Type} [DecidableEq α] (a b : α) : IdPerm α where
  toFun x := if x = a then b else if x = b then a else x
  invFun x := if x = a then b else if x = b then a else x
  left_inv x := by
    by_cases h1 : x = a
    · subst x; by_cases h2 : a = b <;> simp [h2]
    · by_cases h2 : x = b
      · subst x; simp [h1]
      · simp [h1, h2]
  right_inv x := by
    by_cases h1 : x = a
    · subst x; by_cases h2 : a = b <;> simp [h2]
    · by_cases h2 : x = b
      · subst x; simp [h1]
      · simp [h1, h2]

/-- Swap two adjacent contiguous `Nat` blocks `[base, base + m₁)` and `[base + m₁, base + m₁ + m₂)`. -/
def natBlockSwap (base m₁ m₂ : Nat) : IdPerm Nat where
  toFun x :=
    if base ≤ x ∧ x < base + m₁ then x + m₂
    else if base + m₁ ≤ x ∧ x < base + m₁ + m₂ then x - m₁
    else x
  invFun y :=
    if base ≤ y ∧ y < base + m₂ then y + m₁
    else if base + m₂ ≤ y ∧ y < base + m₁ + m₂ then y - m₂
    else y
  left_inv x := by
    by_cases h1 : base ≤ x ∧ x < base + m₁
    · have h2 : ¬ (base ≤ x + m₂ ∧ x + m₂ < base + m₂) := by omega
      have h3 : base + m₂ ≤ x + m₂ ∧ x + m₂ < base + m₁ + m₂ := by omega
      simp only [h1, and_self, ↓reduceIte, h2, h3]; omega
    · by_cases h2 : base + m₁ ≤ x ∧ x < base + m₁ + m₂
      · have h3 : base ≤ x - m₁ ∧ x - m₁ < base + m₂ := by omega
        simp only [h1, h2, and_self, ↓reduceIte, h3]; omega
      · have h3 : ¬ (base ≤ x ∧ x < base + m₂) := by omega
        have h4 : ¬ (base + m₂ ≤ x ∧ x < base + m₁ + m₂) := by omega
        simp only [h1, h2, h3, h4, ↓reduceIte]
  right_inv y := by
    by_cases h1 : base ≤ y ∧ y < base + m₂
    · have h2 : ¬ (base ≤ y + m₁ ∧ y + m₁ < base + m₁) := by omega
      have h3 : base + m₁ ≤ y + m₁ ∧ y + m₁ < base + m₁ + m₂ := by omega
      simp only [h1, and_self, ↓reduceIte, h2, h3]; omega
    · by_cases h2 : base + m₂ ≤ y ∧ y < base + m₁ + m₂
      · have h3 : base ≤ y - m₂ ∧ y - m₂ < base + m₁ := by omega
        simp only [h1, h2, and_self, ↓reduceIte, h3]; omega
      · have h3 : ¬ (base ≤ y ∧ y < base + m₁) := by omega
        have h4 : ¬ (base + m₁ ≤ y ∧ y < base + m₁ + m₂) := by omega
        simp only [h1, h2, h3, h4, ↓reduceIte]

def taskBlockSwap (base m₁ m₂ : Nat) : IdPerm TaskId where
  toFun t := ⟨(natBlockSwap base m₁ m₂).toFun t.id⟩
  invFun t := ⟨(natBlockSwap base m₁ m₂).invFun t.id⟩
  left_inv t := by cases t; simp [(natBlockSwap base m₁ m₂).left_inv]
  right_inv t := by cases t; simp [(natBlockSwap base m₁ m₂).right_inv]

theorem swap_outside {α : Type} [DecidableEq α] {a b x : α} (h1 : x ≠ a) (h2 : x ≠ b) :
    (swap a b).toFun x = x := by simp [swap, h1, h2]

theorem taskBlockSwap_lt {base m₁ m₂ : Nat} {t : TaskId} (h : t.id < base) :
    (taskBlockSwap base m₁ m₂).toFun t = t := by
  cases t with | mk id =>
    dsimp only at h
    simp only [taskBlockSwap, natBlockSwap, TaskId.mk.injEq]
    have h1 : ¬ (base ≤ id ∧ id < base + m₁) := by omega
    have h2 : ¬ (base + m₁ ≤ id ∧ id < base + m₁ + m₂) := by omega
    simp [h1, h2]

theorem taskBlockSwap_ge {base m₁ m₂ : Nat} {t : TaskId} (h : base + m₁ + m₂ ≤ t.id) :
    (taskBlockSwap base m₁ m₂).toFun t = t := by
  cases t with | mk id =>
    dsimp only at h
    simp only [taskBlockSwap, natBlockSwap, TaskId.mk.injEq]
    have h1 : ¬ (base ≤ id ∧ id < base + m₁) := by omega
    have h2 : ¬ (base + m₁ ≤ id ∧ id < base + m₁ + m₂) := by omega
    simp [h1, h2]

end IdPerm

/-! ### Section 2: Sync-Well-Formed Statements & `AllCallsInSpec` Preservation -/

def isSemIntrinsic : Intrinsic → Bool
  | .semaphoreInit | .semaphoreSignal | .semaphoreWait => true
  | _ => false

/-- Check expressions allowed in compiled pipelines: either pure expressions or a top-level
    semaphore intrinsic (`semaphore_init`, `semaphore_signal`, `semaphore_wait`) with pure arguments. -/
def isSyncCheckExpr (e : Expr) : Bool :=
  isPureExpr e ||
  match e with
  | .intrinsic fn args => isSemIntrinsic fn && isPureExprOptList args
  | _ => false

mutual
/-- Whether `s` contains no `Stmt.async` and only pure expressions (except top-level semaphore
    intrinsics inside `.check`). Every statement emitted by `emitRawPipeline`, `aliasInPlace`,
    and `implementCopies` satisfies `stmtSyncWellFormed s = true`. -/
def stmtSyncWellFormed : Stmt → Bool
  | .nop => true
  | .callStmt _ _ _ scalars _ => isPureExprList scalars
  | .copyStmt _ _ srcX _ _ _ => isPureExprList srcX
  | .letStmt lets body _ _ _ => isPureExprLets lets && stmtSyncWellFormed body
  | .block stmts => stmtListSyncWellFormed stmts
  | .loop _ mw bounds step? body =>
    isPureExpr mw && isPureIntervalExpr bounds && isPureOptExpr step? && stmtSyncWellFormed body
  | .allocate _ _ elemSize dims body =>
    isPureExpr elemSize && dims.all isPureDimExpr && stmtSyncWellFormed body
  | .makeBuffer _ base? elemSize? dims body =>
    isPureOptExpr base? && isPureOptExpr elemSize? && dims.all isPureDimExpr && stmtSyncWellFormed body
  | .cloneBuffer _ _ body => stmtSyncWellFormed body
  | .cropBuffer _ _ bounds body => bounds.all isPureIntervalExpr && stmtSyncWellFormed body
  | .cropDim _ _ _ bounds body => isPureIntervalExpr bounds && stmtSyncWellFormed body
  | .sliceBuffer _ _ atCoords body => isPureExprOptList atCoords && stmtSyncWellFormed body
  | .sliceDim _ _ _ atCoord body => isPureExpr atCoord && stmtSyncWellFormed body
  | .transpose _ _ _ body => stmtSyncWellFormed body
  | .async _ _ _ => false
  | .check cond => isSyncCheckExpr cond

def stmtListSyncWellFormed : List Stmt → Bool
  | [] => true
  | s :: rest => stmtSyncWellFormed s && stmtListSyncWellFormed rest
end

/-- Check expressions allowed after `insertEarlyFree`: pure expressions, semaphore intrinsics
    with pure arguments, or `free(sym)`. -/
def isSyncOrFreeCheckExpr (e : Expr) : Bool :=
  isSyncCheckExpr e ||
  match e with
  | .intrinsic .free [some (.var _)] => true
  | _ => false

mutual
/-- Async-free statement well-formedness allowing `free(sym)` checks inserted by `insertEarlyFree`. -/
def stmtSyncFreeWellFormed : Stmt → Bool
  | .nop => true
  | .callStmt _ _ _ scalars _ => isPureExprList scalars
  | .copyStmt _ _ srcX _ _ _ => isPureExprList srcX
  | .letStmt lets body _ _ _ => isPureExprLets lets && stmtSyncFreeWellFormed body
  | .block stmts => stmtListSyncFreeWellFormed stmts
  | .loop _ mw bounds step? body =>
    isPureExpr mw && isPureIntervalExpr bounds && isPureOptExpr step? && stmtSyncFreeWellFormed body
  | .allocate _ _ elemSize dims body =>
    isPureExpr elemSize && dims.all isPureDimExpr && stmtSyncFreeWellFormed body
  | .makeBuffer _ base? elemSize? dims body =>
    isPureOptExpr base? && isPureOptExpr elemSize? && dims.all isPureDimExpr && stmtSyncFreeWellFormed body
  | .cloneBuffer _ _ body => stmtSyncFreeWellFormed body
  | .cropBuffer _ _ bounds body => bounds.all isPureIntervalExpr && stmtSyncFreeWellFormed body
  | .cropDim _ _ _ bounds body => isPureIntervalExpr bounds && stmtSyncFreeWellFormed body
  | .sliceBuffer _ _ atCoords body => isPureExprOptList atCoords && stmtSyncFreeWellFormed body
  | .sliceDim _ _ _ atCoord body => isPureExpr atCoord && stmtSyncFreeWellFormed body
  | .transpose _ _ _ body => stmtSyncFreeWellFormed body
  | .async _ _ _ => false
  | .check cond => isSyncOrFreeCheckExpr cond

def stmtListSyncFreeWellFormed : List Stmt → Bool
  | [] => true
  | s :: rest => stmtSyncFreeWellFormed s && stmtListSyncFreeWellFormed rest
end

theorem stmtSyncWellFormed_to_syncFree :
    (∀ s, stmtSyncWellFormed s = true → stmtSyncFreeWellFormed s = true) ∧
    (∀ ss, stmtListSyncWellFormed ss = true → stmtListSyncFreeWellFormed ss = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → stmtSyncWellFormed s = true → stmtSyncFreeWellFormed s = true) ∧
      (∀ ss, sizeOf ss ≤ n → stmtListSyncWellFormed ss = true → stmtListSyncFreeWellFormed ss = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => exact h
      | async _ _ _ => simp [stmtSyncWellFormed] at h
      | check cond => simp only [stmtSyncFreeWellFormed, isSyncOrFreeCheckExpr, stmtSyncWellFormed] at h ⊢; simp [h]
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl h
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtSyncWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl h
    · intro ss hle h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, stmtListSyncFreeWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1, (ih _ (by simp at hle; omega)).2 rest le_rfl h.2⟩

mutual
/-- Static scoping check guaranteeing every `free(sym)` inside `s` refers to a variable `sym`
    bound by an enclosing `.allocate sym .heap` (and not shadowed or crossed by a closure). -/
def stmtFreeVarsBound (bound : List Var) : Stmt → Bool
  | .nop | .callStmt _ _ _ _ _ | .copyStmt _ _ _ _ _ _ => true
  | .letStmt lets body isCl _ _ =>
    stmtFreeVarsBound (if isCl then [] else bound.filter fun v => !(lets.any fun p => p.1 == v)) body
  | .block stmts => stmtListFreeVarsBound bound stmts
  | .loop sym _ _ _ body => stmtFreeVarsBound (bound.filter (· != sym)) body
  | .allocate sym storage _ _ body =>
    stmtFreeVarsBound (if storage == .heap then sym :: bound else bound.filter (· != sym)) body
  | .makeBuffer sym _ _ _ body | .cloneBuffer sym _ body | .cropBuffer sym _ _ body
  | .cropDim sym _ _ _ body | .sliceBuffer sym _ _ body | .sliceDim sym _ _ _ body
  | .transpose sym _ _ body =>
    stmtFreeVarsBound (bound.filter (· != sym)) body
  | .async _ _ _ => false
  | .check (.intrinsic .free [some (.var sym)]) => bound.contains sym
  | .check _ => true

def stmtListFreeVarsBound (bound : List Var) : List Stmt → Bool
  | [] => true
  | s :: rest => stmtFreeVarsBound bound s && stmtListFreeVarsBound bound rest
end

theorem stmtSyncWellFormed_to_freeVarsBound :
    (∀ s bound, stmtSyncWellFormed s = true → stmtFreeVarsBound bound s = true) ∧
    (∀ ss bound, stmtListSyncWellFormed ss = true → stmtListFreeVarsBound bound ss = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ bound, stmtSyncWellFormed s = true → stmtFreeVarsBound bound s = true) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ bound, stmtListSyncWellFormed ss = true → stmtListFreeVarsBound bound ss = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle bound h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => rfl
      | async _ _ _ => simp [stmtSyncWellFormed] at h
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl bound h
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ h.2
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ h
      | check cond =>
        cases cond with
        | intrinsic fn args =>
          cases fn with
          | free =>
            simp [stmtSyncWellFormed, isSyncCheckExpr, isPureExpr, isPureIntrinsic, isSemIntrinsic] at h
          | _ => rfl
        | _ => rfl
    · intro ss hle bound h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at h
        simp only [stmtListFreeVarsBound, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl bound h.1, (ih _ (by simp at hle; omega)).2 rest le_rfl bound h.2⟩

theorem stmtSyncWellFormed_of_pureSeq :
    (∀ s, stmtIsPureSeq s = true → stmtSyncWellFormed s = true) ∧
    (∀ ss, stmtListIsPureSeq ss = true → stmtListSyncWellFormed ss = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → stmtIsPureSeq s = true → stmtSyncWellFormed s = true) ∧
      (∀ ss, sizeOf ss ≤ n → stmtListIsPureSeq ss = true → stmtListSyncWellFormed ss = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => exact h
      | async _ _ _ => simp [stmtIsPureSeq] at h
      | check cond => simp only [stmtSyncWellFormed, isSyncCheckExpr, stmtIsPureSeq] at h ⊢; simp [h]
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl h
      | letStmt lets body isCl isCo maxS =>
        simp only [stmtIsPureSeq, stmtSyncWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | loop _ _ _ _ body =>
        simp only [stmtIsPureSeq, stmtSyncWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | allocate _ _ _ _ body =>
        simp only [stmtIsPureSeq, stmtSyncWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | makeBuffer _ _ _ _ body =>
        simp only [stmtIsPureSeq, stmtSyncWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl h
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtIsPureSeq, stmtSyncWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
    · intro ss hle h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListIsPureSeq, stmtListSyncWellFormed, Bool.and_eq_true] at h ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1, (ih _ (by simp at hle; omega)).2 rest le_rfl h.2⟩

private theorem lowerCopyStmt_allCallsInSpec (spec : PipelineSpec) (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) :
    ∀ (dstX : List Var) (pad? : Option Var) (nxt : Nat),
      AllCallsInSpec spec (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1
  | [], _, _ => by unfold lowerCopyStmt; split <;> trivial
  | _ :: restX, pad?, nxt => by
    rw [lowerCopyStmt]; split; · trivial
    dsimp only; split; · trivial
    cases pad? with
    | none => exact lowerCopyStmt_allCallsInSpec spec copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)
    | some _ => exact lowerCopyStmt_allCallsInSpec spec copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)

theorem implementCopies_allCallsInSpec {spec : PipelineSpec} {s : Stmt} {startVarId : Nat}
    (h : AllCallsInSpec spec s) : AllCallsInSpec spec (implementCopies s startVarId) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ nxt, AllCallsInSpec spec s → AllCallsInSpec spec (implementCopiesAux s nxt).1) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ nxt, AllCallsInSpecList spec ss → AllCallsInSpecList spec (implementCopiesListAux ss nxt).1) from
    (this (sizeOf s)).1 s le_rfl startVarId h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle nxt hC
      cases s with
      | nop | callStmt _ _ _ _ _ | check _ => exact hC
      | copyStmt copyOp src srcX dst dstX pad? => exact lowerCopyStmt_allCallsInSpec spec copyOp src srcX dst dstX pad? nxt
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl nxt hC
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl nxt hC
      | async _ task body =>
        exact ⟨(ih _ (by simp at hle; omega)).1 task le_rfl nxt hC.1,
               (ih _ (by simp at hle; omega)).1 body le_rfl (implementCopiesAux task nxt).2 hC.2⟩
    · intro ss hle nxt hC
      cases ss with
      | nil => trivial
      | cons s rest =>
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl nxt hC.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl (implementCopiesAux s nxt).2 hC.2⟩

private theorem lowerCopyStmt_syncWellFormed (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) (hP : isPureExprList srcX = true) :
    ∀ (dstX : List Var) (pad? : Option Var) (nxt : Nat),
      stmtSyncWellFormed (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 = true
  | [], _, _ => by unfold lowerCopyStmt; split <;> simpa [stmtSyncWellFormed]
  | _ :: restX, pad?, nxt => by
    rw [lowerCopyStmt]; split; · simpa [stmtSyncWellFormed]
    dsimp only; split; · simpa [stmtSyncWellFormed]
    cases pad? with
    | none =>
      simpa [stmtSyncWellFormed, Stmt.loopSerial, isPureIntervalExpr, isPureOptExpr, isPureExpr] using
        lowerCopyStmt_syncWellFormed copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ hP restX none (nxt + 2)
    | some _ =>
      simpa [stmtSyncWellFormed, Stmt.loopSerial, isPureIntervalExpr, isPureOptExpr, isPureExpr] using
        lowerCopyStmt_syncWellFormed copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ hP restX (some ⟨nxt + 3⟩) (nxt + 4)

theorem implementCopies_syncWellFormed {s : Stmt} {startVarId : Nat}
    (h : stmtSyncWellFormed s = true) : stmtSyncWellFormed (implementCopies s startVarId) = true := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ nxt, stmtSyncWellFormed s = true → stmtSyncWellFormed (implementCopiesAux s nxt).1 = true) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ nxt, stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (implementCopiesListAux ss nxt).1 = true) from
    (this (sizeOf s)).1 s le_rfl startVarId h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle nxt hW
      cases s with
      | nop | callStmt _ _ _ _ _ | check _ => exact hW
      | async _ _ _ => simp [stmtSyncWellFormed] at hW
      | copyStmt copyOp src srcX dst dstX pad? =>
        exact lowerCopyStmt_syncWellFormed copyOp src srcX dst hW dstX pad? nxt
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl nxt hW
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [implementCopiesAux, stmtSyncWellFormed, Bool.and_eq_true] at hW ⊢
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl nxt hW.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl nxt hW
    · intro ss hle nxt hW
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [implementCopiesListAux, stmtListSyncWellFormed, Bool.and_eq_true] at hW ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl nxt hW.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl (implementCopiesAux s nxt).2 hW.2⟩

/-! ### Section 3: Explicit-Task Failure-Free Transitions (`NoFailStep` & `NoFailTrace`) -/

/-- Single failure-free, async-free concurrent transition under `rtEnvSpec opEnv`, tagged with the
    executing `tid` and `isPar : Bool` (`true` iff `step_loop_parallel`). -/
inductive NoFailStep (opEnv : OpEnv) : TaskId → Bool → ConcState → ConcState → Prop where
  | ret_done {cs : ConcState} {tid : TaskId} :
      cs.tasks[tid.id]? = some (.returnOk []) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.done 0))
  | ret_seq_nil {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.seq [] env :: k)) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk k))
  | ret_seq_cons {cs : ConcState} {tid : TaskId} {s : Stmt} {rest : List Stmt}
      {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.seq (s :: rest) env :: k)) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.running s env (.seq rest env :: k)))
  | ret_restoreEnv {cs : ConcState} {tid : TaskId} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.restoreEnv saved :: k)) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk k))
  | ret_freeOnExit {cs : ConcState} {tid : TaskId} {id : AllocId}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.freeOnExit id saved :: k)) →
      NoFailStep opEnv tid false cs ((cs.setTask tid (.returnOk k)).freeOnShared id)
  | ret_loopNext_nil {cs : ConcState} {tid : TaskId} {sym : Var} {body : Stmt}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.loopNext sym [] body saved :: k)) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk k))
  | ret_loopNext_cons {cs : ConcState} {tid : TaskId} {sym : Var} {i : Int}
      {rest : List Int} {body : Stmt} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.loopNext sym (i :: rest) body saved :: k)) →
      NoFailStep opEnv tid false cs
        (cs.setTask tid (.running body (saved.set sym (.int i)) (.loopNext sym rest body saved :: k)))
  | ret_joinLoop {cs : ConcState} {tid : TaskId} {children : List TaskId}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.joinLoop children saved :: k)) →
      cs.allDone children = true →
      cs.firstFailureCode children = 0 →
      NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk k))
  | step_nop {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.running .nop env k) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk k))
  | step_block {cs : ConcState} {tid : TaskId} {stmts : List Stmt}
      {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.running (.block stmts) env k) →
      NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk (.seq stmts env :: k)))
  | step_call_ok {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {opId : OpId} {inSyms outSyms : List Var} {scalarExprs : List Expr} {attrs : CallAttrs}
      {inBufs outBufs : List BufferVal} {scalars : List Int} {sh₁ : RuntimeState}
      {opSpec : OpSpec} {h' : Heap} :
      cs.tasks[tid.id]? = some (.running (.callStmt opId inSyms outSyms scalarExprs attrs) env k) →
      lookupBuffers env inSyms = .ok inBufs →
      lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList opEnv.exprFns cs.isTaskDone env cs.shared scalarExprs = .ok (scalars, sh₁) →
      opEnv.ops opId = some opSpec →
      cbSpec opSpec inBufs outBufs scalars sh₁.heap = .ok h' →
      NoFailStep opEnv tid false cs { (cs.setTask tid (.returnOk k)) with shared := { sh₁ with heap := h' } }
  | step_copy {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {copyOpId : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var}
      {pad? : Option Var} {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
      {sh' : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.copyStmt copyOpId src srcX dst dstX pad?) env k) →
      env.lookupBuf src = some srcBuf →
      env.lookupBuf dst = some dstBuf →
      (match pad? with
        | none => padBuf? = none
        | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) →
      execCopyStmt opEnv.exprFns cs.isTaskDone env cs.shared srcBuf srcX dstBuf dstX padBuf? = .ok sh' →
      NoFailStep opEnv tid false cs { (cs.setTask tid (.returnOk k)) with shared := sh' }
  | step_let {cs : ConcState} {tid : TaskId} {env env₁ : Env} {k : List KontFrame}
      {lets : List (Var × Expr)} {body : Stmt}
      {isClosure isConst : Bool} {maxSym : Option Nat} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.letStmt lets body isClosure isConst maxSym) env k) →
      evalLetExprBindings opEnv.exprFns cs.isTaskDone env cs.shared lets = .ok (env₁, sh₁) →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (applyLetEnv lets env₁ isClosure) (.restoreEnv env :: k)))
          with shared := sh₁ }
  | step_loop_serial {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
      {mw step : Int} {iv : Interval} {iters : List Int} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.loop sym maxWorkers bounds stepE? body) env k) →
      evalIntExpr opEnv.exprFns cs.isTaskDone env cs.shared maxWorkers = .ok (mw, sh₁) →
      evalIntervalExpr opEnv.exprFns cs.isTaskDone env sh₁ bounds = .ok (iv, sh₂) →
      evalOptIntExpr opEnv.exprFns cs.isTaskDone env sh₂ stepE? 1 = .ok (step, sh₃) →
      loopIters iv step = some iters →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.returnOk (.loopNext sym iters body env :: k))) with shared := sh₃ }
  | step_loop_parallel {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
      {mw step : Int} {iv : Interval} {iters : List Int} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.loop sym maxWorkers bounds stepE? body) env k) →
      evalIntExpr opEnv.exprFns cs.isTaskDone env cs.shared maxWorkers = .ok (mw, sh₁) →
      evalIntervalExpr opEnv.exprFns cs.isTaskDone env sh₁ bounds = .ok (iv, sh₂) →
      evalOptIntExpr opEnv.exprFns cs.isTaskDone env sh₂ stepE? 1 = .ok (step, sh₃) →
      loopIters iv step = some iters →
      mw > 1 → iters.length > 1 →
      NoFailStep opEnv tid true cs (spawnParallelLoop cs sh₃ tid env k sym body iters)
  | step_allocate_ok {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {storage : MemoryType} {elemSizeE : Expr} {dimExprs : List DimExpr}
      {body : Stmt} {elemSize : Int} {rawDims : List DimVal}
      {id : AllocId} {buf : BufferVal} {hAlloc : Heap} {sh₁ sh₂ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.allocate sym storage elemSizeE dimExprs body) env k) →
      evalIntExpr opEnv.exprFns cs.isTaskDone env cs.shared elemSizeE = .ok (elemSize, sh₁) →
      evalDimExprs opEnv.exprFns cs.isTaskDone env sh₁ dimExprs 1 DimVal.unfolded = .ok (rawDims, sh₂) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      sh₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k)))
          with shared := { sh₂ with heap := hAlloc } }
  | step_makeBuffer_ok {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {baseE? elemSizeE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal}
      {buf : BufferVal} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.makeBuffer sym baseE? elemSizeE? dimExprs body) env k) →
      evalOptIntExpr opEnv.exprFns cs.isTaskDone env cs.shared elemSizeE? 0 = .ok (elemSize, sh₁) →
      (match baseE? with
        | none => baseVal? = none ∧ sh₂ = sh₁
        | some be => ∃ bv, evalExpr opEnv.exprFns cs.isTaskDone env sh₁ be = .ok (bv, sh₂) ∧
            baseVal? = some bv) →
      evalDimExprs opEnv.exprFns cs.isTaskDone env sh₂ dimExprs 1 DimVal.unfolded = .ok (rawDims, sh₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (env.set sym (.buf buf)) (.restoreEnv env :: k)))
          with shared := sh₃ }
  | step_cloneBuffer {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {body : Stmt} {srcBuf : BufferVal} :
      cs.tasks[tid.id]? = some (.running (.cloneBuffer sym src body) env k) →
      env.lookupBuf src = some srcBuf →
      NoFailStep opEnv tid false cs
        (cs.setTask tid (.running body (env.set sym (.buf srcBuf.clone)) (.restoreEnv env :: k)))
  | step_cropBuffer {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {bounds : List IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {evalBounds : List (Option Int × Option Int)} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.cropBuffer sym src bounds body) env k) →
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList opEnv.exprFns cs.isTaskDone env cs.shared bounds = .ok (evalBounds, sh₁) →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) (.restoreEnv env :: k)))
          with shared := sh₁ }
  | step_cropDim {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {iv : Interval} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.cropDim sym src dim bounds body) env k) →
      env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault opEnv.exprFns cs.isTaskDone env cs.shared bounds
        (srcBuf.dim dim).bounds = .ok (iv, sh₁) →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) (.restoreEnv env :: k)))
          with shared := sh₁ }
  | step_sliceBuffer {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
      {srcBuf : BufferVal} {vals : List (Option Int)} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.sliceBuffer sym src atCoords body) env k) →
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList opEnv.exprFns cs.isTaskDone env cs.shared atCoords = .ok (vals, sh₁) →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (env.set sym (.buf (srcBuf.sliceBuffer vals))) (.restoreEnv env :: k)))
          with shared := sh₁ }
  | step_sliceDim {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
      {srcBuf : BufferVal} {atVal : Int} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.sliceDim sym src dim atCoord body) env k) →
      env.lookupBuf src = some srcBuf →
      evalIntExpr opEnv.exprFns cs.isTaskDone env cs.shared atCoord = .ok (atVal, sh₁) →
      NoFailStep opEnv tid false cs
        { (cs.setTask tid (.running body (env.set sym (.buf (srcBuf.sliceDim dim atVal))) (.restoreEnv env :: k)))
          with shared := sh₁ }
  | step_transpose {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {dims : List (Option Nat)} {body : Stmt} {srcBuf : BufferVal} :
      cs.tasks[tid.id]? = some (.running (.transpose sym src dims body) env k) →
      env.lookupBuf src = some srcBuf →
      NoFailStep opEnv tid false cs
        (cs.setTask tid (.running body (env.set sym (.buf (srcBuf.transpose dims))) (.restoreEnv env :: k)))
  | step_check_pass {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {cond : Expr} {v : RuntimeVal} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.check cond) env k) →
      evalExpr opEnv.exprFns cs.isTaskDone env cs.shared cond = .ok (v, sh₁) →
      v.isTruthy = true →
      NoFailStep opEnv tid false cs { (cs.setTask tid (.returnOk k)) with shared := sh₁ }

/-- Explicit trace of `NoFailStep` transitions recording `(tid, isPar)` at every step. -/
inductive NoFailTrace (opEnv : OpEnv) : List (TaskId × Bool) → ConcState → ConcState → Prop where
  | nil (cs : ConcState) : NoFailTrace opEnv [] cs cs
  | cons {tid : TaskId} {isPar : Bool} {rest : List (TaskId × Bool)} {cs₀ cs₁ cs₂ : ConcState} :
      NoFailStep opEnv tid isPar cs₀ cs₁ →
      NoFailTrace opEnv rest cs₁ cs₂ →
      NoFailTrace opEnv ((tid, isPar) :: rest) cs₀ cs₂

def parCount (steps : List (TaskId × Bool)) : Nat :=
  steps.countP Prod.snd

theorem NoFailTrace.append {opEnv : OpEnv} {s₁ s₂ : List (TaskId × Bool)} {cs₀ cs₁ cs₂ : ConcState} :
    NoFailTrace opEnv s₁ cs₀ cs₁ → NoFailTrace opEnv s₂ cs₁ cs₂ → NoFailTrace opEnv (s₁ ++ s₂) cs₀ cs₂
  | .nil _, h2 => h2
  | .cons hs hr, h2 => .cons hs (hr.append h2)

theorem NoFailTrace.single {opEnv : OpEnv} {tid : TaskId} {isPar : Bool} {cs₀ cs₁ : ConcState}
    (h : NoFailStep opEnv tid isPar cs₀ cs₁) : NoFailTrace opEnv [(tid, isPar)] cs₀ cs₁ :=
  .cons h (.nil cs₁)

theorem parCount_append (s₁ s₂ : List (TaskId × Bool)) :
    parCount (s₁ ++ s₂) = parCount s₁ + parCount s₂ := by
  simp [parCount, List.countP_append]

/-! ### Section 4: Async-Free No-Fail Invariant -/

def _root_.Slinky.KontFrame.syncWellFormed : KontFrame → Bool
  | .seq rest _ => stmtListSyncWellFormed rest
  | .restoreEnv _ | .freeOnExit _ _ | .joinLoop _ _ => true
  | .loopNext _ _ body _ => stmtSyncWellFormed body
  | .joinAsync _ _ => false

def _root_.Slinky.KontFrame.allCallsInSpec (spec : PipelineSpec) : KontFrame → Prop
  | .seq rest _ => AllCallsInSpecList spec rest
  | .restoreEnv _ | .freeOnExit _ _ | .joinLoop _ _ | .joinAsync _ _ => True
  | .loopNext _ _ body _ => AllCallsInSpec spec body

def _root_.Slinky.TaskStatus.syncWellFormed : TaskStatus → Bool
  | .running s _ k => stmtSyncWellFormed s && k.all KontFrame.syncWellFormed
  | .returnOk k | .unwindFail _ k => k.all KontFrame.syncWellFormed
  | .done _ => true

def _root_.Slinky.KontFrame.syncFreeWellFormed : KontFrame → Bool
  | .seq rest _ => stmtListSyncFreeWellFormed rest
  | .restoreEnv _ | .freeOnExit _ _ | .joinLoop _ _ => true
  | .loopNext _ _ body _ => stmtSyncFreeWellFormed body
  | .joinAsync _ _ => false

def _root_.Slinky.TaskStatus.syncFreeWellFormed : TaskStatus → Bool
  | .running s _ k => stmtSyncFreeWellFormed s && k.all KontFrame.syncFreeWellFormed
  | .returnOk k | .unwindFail _ k => k.all KontFrame.syncFreeWellFormed
  | .done _ => true

def _root_.Slinky.TaskStatus.allCallsInSpec (spec : PipelineSpec) : TaskStatus → Prop
  | .running s _ k => AllCallsInSpec spec s ∧ ∀ f ∈ k, f.allCallsInSpec spec
  | .returnOk k | .unwindFail _ k => ∀ f ∈ k, f.allCallsInSpec spec
  | .done _ => True

def _root_.Slinky.TaskStatus.kontOf : TaskStatus → List KontFrame
  | .running _ _ k | .returnOk k | .unwindFail _ k => k
  | .done _ => []

def _root_.Slinky.TaskStatus.isNonZeroError : TaskStatus → Prop
  | .unwindFail c _ => c ≠ 0
  | .done c => c ≠ 0
  | _ => False

/-- Structural machine invariant for async-free executions:
    - every task is sync-well-formed (no `async` / `joinAsync`) and `AllCallsInSpec`,
    - every `.unwindFail c _` carries `c ≠ 0`,
    - every child task `tid > 0` either still appears in a strictly older parent `p < tid`'s
      `joinLoop` frame or is already `.done c` (and if `c ≠ 0`, some `p < tid` already recorded
      a non-zero error). -/
structure ConcMachineInv (spec : PipelineSpec) (cs : ConcState) : Prop where
  wf : ∀ t ∈ cs.tasks, t.syncFreeWellFormed = true
  calls : ∀ t ∈ cs.tasks, t.allCallsInSpec spec
  unwind_nz : ∀ t ∈ cs.tasks, ∀ c k, t = .unwindFail c k → c ≠ 0
  parent_tree : ∀ tid : Nat, 0 < tid → tid < cs.tasks.length →
    (∃ p < tid, ∃ ts children saved,
      cs.tasks[p]? = some ts ∧ KontFrame.joinLoop children saved ∈ ts.kontOf ∧ ⟨tid⟩ ∈ children) ∨
    (∃ c, cs.tasks[tid]? = some (.done c) ∧
      (c ≠ 0 → ∃ p < tid, ∃ ts, cs.tasks[p]? = some ts ∧ ts.isNonZeroError))

private theorem list_getElem?_set_mem {α : Type} {l : List α} {i : Nat} {x : α} {y : α}
    (hy : y ∈ l.set i x) : y = x ∨ y ∈ l := by
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hy
  simp only [List.length_set] at hk
  by_cases hki : k = i
  · subst hki; left; simp [List.getElem_set_self hk]
  · right; rw [List.getElem_set_ne (Ne.symm hki)]; exact List.getElem_mem hk

private theorem firstFailureCode_ne_zero_of_mem {cs : ConcState} {children : List TaskId}
    {t : TaskId} {c : Int} (hm : t ∈ children) (hDone : cs.tasks[t.id]? = some (.done c)) (hNz : c ≠ 0) :
    cs.firstFailureCode children ≠ 0 := by
  unfold ConcState.firstFailureCode
  suffices ∀ (xs : List TaskId) (acc : Int), (acc ≠ 0 ∨ t ∈ xs) →
      xs.foldl (fun a tid => if a != 0 then a else match cs.taskReturnCode? tid with | some c => c | none => 0) acc ≠ 0 from
    this children 0 (Or.inr hm)
  intro xs; induction xs with
  | nil => intro acc h; rcases h with h | h; exact h; cases h
  | cons x rest ih =>
    intro acc h; simp only [List.foldl_cons]; apply ih
    by_cases ha : acc = 0
    · subst ha; simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      rcases h with h | hm'
      · exact absurd rfl h
      · rcases List.mem_cons.mp hm' with rfl | hr
        · left; simp [ConcState.taskReturnCode?, hDone, hNz]
        · cases hrc : cs.taskReturnCode? x with
          | none => exact Or.inr hr
          | some c' => by_cases hc' : c' = 0 <;> [exact Or.inr hr; exact Or.inl hc']
    · left; simp [ha]

private theorem initWorkerTask_syncFreeWF {env : Env} {s : Stmt} {ex : Option Var}
    (h : stmtSyncFreeWellFormed s = true) : stmtSyncFreeWellFormed (initWorkerTask env s ex).1 = true := by
  unfold initWorkerTask; cases s with
  | letStmt lets body isCl isCo maxS =>
    cases isCl with
    | false => exact h
    | true => simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at h; exact h.2
  | _ => exact h

private theorem initWorkerTask_allCalls {spec : PipelineSpec} {env : Env} {s : Stmt} {ex : Option Var}
    (h : AllCallsInSpec spec s) : AllCallsInSpec spec (initWorkerTask env s ex).1 := by
  unfold initWorkerTask; cases s with
  | letStmt lets body isCl isCo maxS => cases isCl <;> exact h
  | _ => exact h

private theorem concMachineInv_setTask {spec : PipelineSpec} {cs : ConcState} {tid : TaskId}
    {tsOld tsNew : TaskStatus} {sh' : RuntimeState}
    (hInv : ConcMachineInv spec cs) (hAt : cs.tasks[tid.id]? = some tsOld)
    (hNotDone : ∀ c, tsOld ≠ .done c)
    (hWf : tsNew.syncFreeWellFormed = true) (hCalls : tsNew.allCallsInSpec spec)
    (hUnw : ∀ c k, tsNew = .unwindFail c k → c ≠ 0)
    (hKeepJoin : ∀ ch sv, KontFrame.joinLoop ch sv ∈ tsOld.kontOf → KontFrame.joinLoop ch sv ∈ tsNew.kontOf)
    (hKeepErr : tsOld.isNonZeroError → tsNew.isNonZeroError) :
    ConcMachineInv spec { cs.setTask tid tsNew with shared := sh' } := by
  have hLen : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  refine ⟨fun t ht => ?_, fun t ht => ?_, fun t ht c k heq => ?_, fun j hj0 hjLt => ?_⟩
  · rcases list_getElem?_set_mem ht with rfl | hm; exact hWf; exact hInv.wf t hm
  · rcases list_getElem?_set_mem ht with rfl | hm; exact hCalls; exact hInv.calls t hm
  · rcases list_getElem?_set_mem ht with rfl | hm; exact hUnw c k heq; exact hInv.unwind_nz t hm c k heq
  · simp only [ConcState.setTask, List.length_set] at hjLt ⊢
    rcases hInv.parent_tree j hj0 hjLt with ⟨p, hpLt, tsP, ch, sv, hAtP, hMemJ, hInCh⟩ | ⟨c, hDoneJ, hNzImp⟩
    · left
      by_cases hpEq : p = tid.id
      · subst hpEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP
        exact ⟨tid.id, hpLt, tsNew, ch, sv, by simp [List.getElem?_set_self hLen], hKeepJoin ch sv hMemJ, hInCh⟩
      · exact ⟨p, hpLt, tsP, ch, sv, by rw [List.getElem?_set_ne (Ne.symm hpEq)]; exact hAtP, hMemJ, hInCh⟩
    · right
      have hjNe : j ≠ tid.id := fun hEq => by
        subst hEq; rw [hAt, Option.some.injEq] at hDoneJ; exact hNotDone c hDoneJ
      refine ⟨c, by rw [List.getElem?_set_ne (Ne.symm hjNe)]; exact hDoneJ, fun hcNz => ?_⟩
      obtain ⟨p, hpLt, tsP, hAtP, hErrP⟩ := hNzImp hcNz
      by_cases hpEq : p = tid.id
      · subst hpEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP
        exact ⟨tid.id, hpLt, tsNew, by simp [List.getElem?_set_self hLen], hKeepErr hErrP⟩
      · exact ⟨p, hpLt, tsP, by rw [List.getElem?_set_ne (Ne.symm hpEq)]; exact hAtP, hErrP⟩

theorem concStep_preserves_machineInv {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {cs cs' : ConcState} (hInv : ConcMachineInv spec cs) (hStep : ConcStep rtEnv cs cs') :
    ConcMachineInv spec cs' := by
  have hWfAt : ∀ {tid : TaskId} {ts}, cs.tasks[tid.id]? = some ts → ts.syncFreeWellFormed = true := fun h =>
    hInv.wf _ (List.mem_of_getElem? h)
  have hCallsAt : ∀ {tid : TaskId} {ts}, cs.tasks[tid.id]? = some ts → ts.allCallsInSpec spec := fun h =>
    hInv.calls _ (List.mem_of_getElem? h)
  have hUnwAt : ∀ {tid : TaskId} {c k}, cs.tasks[tid.id]? = some (.unwindFail c k) → c ≠ 0 := fun h =>
    hInv.unwind_nz _ (List.mem_of_getElem? h) _ _ rfl
  cases hStep with
  | ret_done hAt =>
    exact concMachineInv_setTask hInv hAt (by simp) rfl trivial (by simp) (by simp [TaskStatus.kontOf]) (by simp [TaskStatus.isNonZeroError])
  | ret_seq_nil hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 (fun f hf => hc f (List.mem_cons_of_mem _ hf)) (by simp)
      (fun ch sv hm => (List.mem_cons.mp hm).resolve_left (by simp)) (by simp [TaskStatus.isNonZeroError])
  | ret_seq_cons hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, KontFrame.syncFreeWellFormed, stmtListSyncFreeWellFormed, Bool.and_eq_true] at hw
    have hcHead := hc _ List.mem_cons_self
    exact concMachineInv_setTask hInv hAt (by simp) (by simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed, hw])
      ⟨hcHead.1, fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ hcHead.2) (fun h => hc f (List.mem_cons_of_mem _ h))⟩
      (by simp) (fun ch sv hm => List.mem_cons_of_mem _ ((List.mem_cons.mp hm).resolve_left (by simp)))
      (by simp [TaskStatus.isNonZeroError])
  | ret_restoreEnv hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 (fun f hf => hc f (List.mem_cons_of_mem _ hf)) (by simp)
      (fun ch sv hm => (List.mem_cons.mp hm).resolve_left (by simp)) (by simp [TaskStatus.isNonZeroError])
  | ret_freeOnExit hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 (fun f hf => hc f (List.mem_cons_of_mem _ hf)) (by simp)
      (fun ch sv hm => (List.mem_cons.mp hm).resolve_left (by simp)) (by simp [TaskStatus.isNonZeroError])
  | ret_loopNext_nil hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 (fun f hf => hc f (List.mem_cons_of_mem _ hf)) (by simp)
      (fun ch sv hm => (List.mem_cons.mp hm).resolve_left (by simp)) (by simp [TaskStatus.isNonZeroError])
  | ret_loopNext_cons hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, KontFrame.syncFreeWellFormed, Bool.and_eq_true] at hw
    have hBodyC : AllCallsInSpec spec _ := hc _ List.mem_cons_self
    exact concMachineInv_setTask hInv hAt (by simp) (by simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed, hw])
      ⟨hBodyC, fun f hf => (List.mem_cons.mp hf).elim (fun h => by subst h; exact hBodyC) (fun h => hc f (List.mem_cons_of_mem _ h))⟩ (by simp)
      (fun ch sv hm => List.mem_cons_of_mem _ ((List.mem_cons.mp hm).resolve_left (by simp))) (by simp [TaskStatus.isNonZeroError])
  | ret_joinLoop hAt hAll =>
    rename_i tid children saved k
    have hLen : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    set fc := cs.firstFailureCode children
    set tsNew : TaskStatus := if fc == 0 then .returnOk k else .unwindFail fc k
    refine ⟨fun t ht => ?_, fun t ht => ?_, fun t ht c k' heq => ?_, fun j hj0 hjLt => ?_⟩
    · rcases list_getElem?_set_mem ht with rfl | hm
      · dsimp only [tsNew]; split <;> exact hw.2
      · exact hInv.wf t hm
    · rcases list_getElem?_set_mem ht with rfl | hm
      · dsimp only [tsNew]; split <;> exact fun f hf => hc f (List.mem_cons_of_mem _ hf)
      · exact hInv.calls t hm
    · rcases list_getElem?_set_mem ht with rfl | hm
      · dsimp only [tsNew] at heq; split at heq
        · cases heq
        · cases heq; rename_i hNe; simpa using hNe
      · exact hInv.unwind_nz t hm c k' heq
    · simp only [ConcState.setTask, List.length_set] at hjLt ⊢
      rcases hInv.parent_tree j hj0 hjLt with ⟨p, hpLt, tsP, ch, sv, hAtP, hMemJ, hInCh⟩ | ⟨c, hDoneJ, hNzImp⟩
      · by_cases hpEq : p = tid.id
        · subst hpEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP
          rcases List.mem_cons.mp hMemJ with hEqF | hTail
          · cases hEqF
            have hDoneB : cs.isTaskDone ⟨j⟩ = true := List.all_eq_true.mp hAll ⟨j⟩ hInCh
            unfold ConcState.isTaskDone at hDoneB
            cases hGj : cs.tasks[j]? with
            | none => simp [hGj] at hDoneB
            | some tsj =>
              cases tsj with
              | done cj =>
                have hjNe : j ≠ tid.id := by omega
                right; refine ⟨cj, by rw [List.getElem?_set_ne (Ne.symm hjNe)]; exact hGj, fun hcjNz => ?_⟩
                have hFcNz : fc ≠ 0 := firstFailureCode_ne_zero_of_mem hInCh hGj hcjNz
                refine ⟨tid.id, hpLt, tsNew, by simp [List.getElem?_set_self hLen], ?_⟩
                simp [tsNew, hFcNz, TaskStatus.isNonZeroError]
              | _ => simp [hGj] at hDoneB
          · left; refine ⟨tid.id, hpLt, tsNew, ch, sv, by simp [List.getElem?_set_self hLen], ?_, hInCh⟩
            dsimp only [tsNew]; split <;> exact hTail
        · left; exact ⟨p, hpLt, tsP, ch, sv, by rw [List.getElem?_set_ne (Ne.symm hpEq)]; exact hAtP, hMemJ, hInCh⟩
      · right
        have hjNe : j ≠ tid.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hDoneJ; cases hDoneJ
        refine ⟨c, by rw [List.getElem?_set_ne (Ne.symm hjNe)]; exact hDoneJ, fun hcNz => ?_⟩
        obtain ⟨p, hpLt, tsP, hAtP, hErrP⟩ := hNzImp hcNz
        have hpNe : p ≠ tid.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP; simp [TaskStatus.isNonZeroError] at hErrP
        exact ⟨p, hpLt, tsP, by rw [List.getElem?_set_ne (Ne.symm hpNe)]; exact hAtP, hErrP⟩
  | ret_joinAsync hAt _ =>
    have hw := hWfAt hAt; simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed] at hw
  | fail_done hAt =>
    have hNz := hUnwAt hAt
    exact concMachineInv_setTask hInv hAt (by simp) rfl trivial (by simp) (by simp [TaskStatus.kontOf]) (fun _ => hNz)
  | fail_skip_seq hAt | fail_skip_restoreEnv hAt | fail_skip_loopNext hAt | fail_freeOnExit hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt; have hNz := hUnwAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 (fun f hf => hc f (List.mem_cons_of_mem _ hf))
      (fun _ _ h => by cases h; exact hNz) (fun ch sv hm => (List.mem_cons.mp hm).resolve_left (by simp)) (fun _ => hNz)
  | fail_joinLoop hAt hAll =>
    rename_i tid code children saved k
    have hLen : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
    have hw := hWfAt hAt; have hc := hCallsAt hAt; have hNz := hUnwAt hAt
    simp only [TaskStatus.syncFreeWellFormed, List.all_cons, Bool.and_eq_true] at hw
    refine ⟨fun t ht => ?_, fun t ht => ?_, fun t ht c k' heq => ?_, fun j hj0 hjLt => ?_⟩
    · rcases list_getElem?_set_mem ht with rfl | hm; exact hw.2; exact hInv.wf t hm
    · rcases list_getElem?_set_mem ht with rfl | hm; exact fun f hf => hc f (List.mem_cons_of_mem _ hf); exact hInv.calls t hm
    · rcases list_getElem?_set_mem ht with rfl | hm; cases heq; exact hNz; exact hInv.unwind_nz t hm c k' heq
    · simp only [ConcState.setTask, List.length_set] at hjLt ⊢
      rcases hInv.parent_tree j hj0 hjLt with ⟨p, hpLt, tsP, ch, sv, hAtP, hMemJ, hInCh⟩ | ⟨c, hDoneJ, hNzImp⟩
      · by_cases hpEq : p = tid.id
        · subst hpEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP
          rcases List.mem_cons.mp hMemJ with hEqF | hTail
          · cases hEqF
            have hDoneB : cs.isTaskDone ⟨j⟩ = true := List.all_eq_true.mp hAll ⟨j⟩ hInCh
            unfold ConcState.isTaskDone at hDoneB
            cases hGj : cs.tasks[j]? with
            | none => simp [hGj] at hDoneB
            | some tsj =>
              cases tsj with
              | done cj =>
                have hjNe : j ≠ tid.id := by omega
                right; exact ⟨cj, by rw [List.getElem?_set_ne (Ne.symm hjNe)]; exact hGj,
                  fun _ => ⟨tid.id, hpLt, .unwindFail code k, by simp [List.getElem?_set_self hLen], hNz⟩⟩
              | _ => simp [hGj] at hDoneB
          · left; exact ⟨tid.id, hpLt, .unwindFail code k, ch, sv, by simp [List.getElem?_set_self hLen], hTail, hInCh⟩
        · left; exact ⟨p, hpLt, tsP, ch, sv, by rw [List.getElem?_set_ne (Ne.symm hpEq)]; exact hAtP, hMemJ, hInCh⟩
      · right
        have hjNe : j ≠ tid.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hDoneJ; cases hDoneJ
        refine ⟨c, by rw [List.getElem?_set_ne (Ne.symm hjNe)]; exact hDoneJ, fun hcNz => ?_⟩
        obtain ⟨p, hpLt, tsP, hAtP, hErrP⟩ := hNzImp hcNz
        by_cases hpEq : p = tid.id
        · subst hpEq; exact ⟨tid.id, hpLt, .unwindFail code k, by simp [List.getElem?_set_self hLen], hNz⟩
        · exact ⟨p, hpLt, tsP, by rw [List.getElem?_set_ne (Ne.symm hpEq)]; exact hAtP, hErrP⟩
  | fail_joinAsync hAt _ =>
    have hw := hWfAt hAt; simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed] at hw
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 hc.2 (by simp) (fun _ _ hm => hm) (by simp [TaskStatus.isNonZeroError])
  | step_block hAt =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) (by simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed, hw])
      (fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ hc.1) (hc.2 f)) (by simp)
      (fun _ _ hm => List.mem_cons_of_mem _ hm) (by simp [TaskStatus.isNonZeroError])
  | step_call_fail hAt _ _ _ _ _ hNz =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 hc.2 (fun _ _ h => by cases h; exact hNz) (fun _ _ hm => hm) (by simp [TaskStatus.isNonZeroError])
  | step_allocate_fail hAt _ _ _ | step_makeBuffer_fail hAt _ _ _ _ _ =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 hc.2 (fun _ _ h => by cases h; omega) (fun _ _ hm => hm) (by simp [TaskStatus.isNonZeroError])
  | step_check_fail hAt _ _ =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp) hw.2 hc.2 (fun _ _ h => by cases h; omega) (fun _ _ hm => hm) (by simp [TaskStatus.isNonZeroError])
  | step_let hAt _ | step_allocate_ok hAt _ _ _ _ _ | step_makeBuffer_ok hAt _ _ _ _ _
  | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _ | step_cropDim hAt _ _
  | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _ =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp)
      (by simp only [TaskStatus.syncFreeWellFormed, List.all_cons, KontFrame.syncFreeWellFormed, Bool.and_eq_true, Bool.true_and]; exact ⟨by tauto, by tauto⟩)
      ⟨hc.1, fun f hf => (List.mem_cons.mp hf).elim (fun h => by subst h; trivial) (hc.2 f)⟩ (by simp)
      (fun _ _ hm => List.mem_cons_of_mem _ hm) (by simp [TaskStatus.isNonZeroError])
  | step_loop_serial hAt _ _ _ _ _ =>
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    exact concMachineInv_setTask hInv hAt (by simp)
      (by simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed, hw])
      (fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ hc.1) (hc.2 f)) (by simp)
      (fun _ _ hm => List.mem_cons_of_mem _ hm) (by simp [TaskStatus.isNonZeroError])
  | @step_loop_parallel tid env k sym _ _ _ body _ _ _ iters _ _ _ hAt _ _ _ _ _ _ =>
    have hLen : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
    have hw := hWfAt hAt; have hc := hCallsAt hAt
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    unfold spawnParallelLoop ConcState.spawnTasks ConcState.setTask
    dsimp only
    set wb := (initWorkerTask env body (some sym)).1
    set be := (initWorkerTask env body (some sym)).2
    set wStats := iters.map fun i => TaskStatus.running wb (be.set sym (.int i)) []
    set chIds := (List.range wStats.length).map fun j => (⟨cs.tasks.length + j⟩ : TaskId)
    have hWbWf : stmtSyncFreeWellFormed wb = true := initWorkerTask_syncFreeWF hw.1.2
    have hWbC : AllCallsInSpec spec wb := initWorkerTask_allCalls hc.1
    refine ⟨fun t ht => ?_, fun t ht => ?_, fun t ht c k' heq => ?_, fun j hj0 hjLt => ?_⟩
    · rcases list_getElem?_set_mem ht with rfl | hm
      · simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed, hw.2]
      · rcases List.mem_append.mp hm with hOld | hNew
        · exact hInv.wf t hOld
        · rcases List.mem_map.mp hNew with ⟨_, _, rfl⟩; simp [TaskStatus.syncFreeWellFormed, hWbWf]
    · rcases list_getElem?_set_mem ht with rfl | hm
      · intro f hf; rcases List.mem_cons.mp hf with rfl | htl; trivial; exact hc.2 f htl
      · rcases List.mem_append.mp hm with hOld | hNew
        · exact hInv.calls t hOld
        · rcases List.mem_map.mp hNew with ⟨_, _, rfl⟩; exact ⟨hWbC, fun _ h => by cases h⟩
    · rcases list_getElem?_set_mem ht with rfl | hm
      · cases heq
      · rcases List.mem_append.mp hm with hOld | hNew
        · exact hInv.unwind_nz t hOld c k' heq
        · rcases List.mem_map.mp hNew with ⟨_, _, rfl⟩; cases heq
    · simp only [List.length_set, List.length_append] at hjLt
      by_cases hjOld : j < cs.tasks.length
      · rcases hInv.parent_tree j hj0 hjOld with ⟨p, hpLt, tsP, ch, sv, hAtP, hMemJ, hInCh⟩ | ⟨c, hDoneJ, hNzImp⟩
        · left
          by_cases hpEq : p = tid.id
          · subst hpEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP
            exact ⟨tid.id, hpLt, .returnOk (.joinLoop chIds env :: k), ch, sv,
              by simp [List.getElem?_set_self (show tid.id < (cs.tasks ++ wStats).length by simp; omega)],
              List.mem_cons_of_mem _ hMemJ, hInCh⟩
          · exact ⟨p, hpLt, tsP, ch, sv,
              by rw [List.getElem?_set_ne (Ne.symm hpEq), List.getElem?_append_left (by omega)]; exact hAtP,
              hMemJ, hInCh⟩
        · right
          have hjNe : j ≠ tid.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hDoneJ; cases hDoneJ
          refine ⟨c, by rw [List.getElem?_set_ne (Ne.symm hjNe), List.getElem?_append_left hjOld]; exact hDoneJ, fun hcNz => ?_⟩
          obtain ⟨p, hpLt, tsP, hAtP, hErrP⟩ := hNzImp hcNz
          have hpNe : p ≠ tid.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hAtP; subst tsP; simp [TaskStatus.isNonZeroError] at hErrP
          exact ⟨p, hpLt, tsP, by rw [List.getElem?_set_ne (Ne.symm hpNe), List.getElem?_append_left (by omega)]; exact hAtP, hErrP⟩
      · left
        refine ⟨tid.id, by omega, .returnOk (.joinLoop chIds env :: k), chIds, env,
          by simp [List.getElem?_set_self (show tid.id < (cs.tasks ++ wStats).length by simp; omega)],
          List.mem_cons_self, ?_⟩
        exact List.mem_map.mpr ⟨j - cs.tasks.length, List.mem_range.mpr (by omega), by simp only [TaskId.mk.injEq]; omega⟩
  | step_async hAt =>
    have hw := hWfAt hAt; simp [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed] at hw

private theorem nonZero_setTask_ne {cs : ConcState} {tid : Nat} {tidS : TaskId}
    {ts tsS tsNew : TaskStatus} {sh' : RuntimeState}
    (hAt : cs.tasks[tid]? = some ts) (hErr : ts.isNonZeroError)
    (hA : cs.tasks[tidS.id]? = some tsS) (hNotErr : ¬ tsS.isNonZeroError) :
    ∃ ts', ({ cs.setTask tidS tsNew with shared := sh' }).tasks[tid]? = some ts' ∧ ts'.isNonZeroError := by
  have hNe : tid ≠ tidS.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hA; subst ts; exact hNotErr hErr
  exact ⟨ts, by simp only [ConcState.setTask, List.getElem?_set_ne (Ne.symm hNe)]; exact hAt, hErr⟩

private theorem nonZero_setTask_fail {cs : ConcState} {tid : Nat} {tidS : TaskId}
    {ts tsNew : TaskStatus} {code : Int} {k : List KontFrame} {sh' : RuntimeState}
    (hAt : cs.tasks[tid]? = some ts) (hErr : ts.isNonZeroError)
    (hA : cs.tasks[tidS.id]? = some (.unwindFail code k)) (hNewErr : code ≠ 0 → tsNew.isNonZeroError) :
    ∃ ts', ({ cs.setTask tidS tsNew with shared := sh' }).tasks[tid]? = some ts' ∧ ts'.isNonZeroError := by
  have hLen : tid < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  by_cases hEq : tid = tidS.id
  · subst hEq; rw [hAt, Option.some.injEq] at hA; subst ts
    exact ⟨tsNew, by simp [ConcState.setTask, List.getElem?_set_self hLen], hNewErr hErr⟩
  · exact ⟨ts, by simp [ConcState.setTask, List.getElem?_set_ne (Ne.symm hEq), hAt], hErr⟩

private theorem concStep_nonZeroError_mono {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {cs cs' : ConcState} (hInv : ConcMachineInv spec cs) (hStep : ConcStep rtEnv cs cs')
    {tid : Nat} {ts : TaskStatus} (hAt : cs.tasks[tid]? = some ts) (hErr : ts.isNonZeroError) :
    ∃ ts', cs'.tasks[tid]? = some ts' ∧ ts'.isNonZeroError := by
  have hLen : tid < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hStep with
  | ret_done hA | ret_seq_nil hA | ret_seq_cons hA | ret_restoreEnv hA | ret_freeOnExit hA
  | ret_loopNext_nil hA | ret_loopNext_cons hA | ret_joinLoop hA _ | ret_joinAsync hA _
  | step_nop hA | step_block hA | step_call_ok hA _ _ _ _ _ | step_call_fail hA _ _ _ _ _ _
  | step_copy hA _ _ _ _ | step_let hA _ | step_loop_serial hA _ _ _ _ _
  | step_allocate_ok hA _ _ _ _ _ | step_allocate_fail hA _ _ _
  | step_makeBuffer_ok hA _ _ _ _ _ | step_makeBuffer_fail hA _ _ _ _ _
  | step_cloneBuffer hA _ | step_cropBuffer hA _ _ | step_cropDim hA _ _
  | step_sliceBuffer hA _ _ | step_sliceDim hA _ _ | step_transpose hA _
  | step_check_pass hA _ _ | step_check_fail hA _ _ =>
    exact nonZero_setTask_ne hAt hErr hA (by simp [TaskStatus.isNonZeroError])
  | @step_loop_parallel tidS _ _ _ _ _ _ _ _ _ _ _ _ _ _ hA _ _ _ _ _ _ =>
    have hNe : tid ≠ tidS.id := fun hEq => by subst hEq; rw [hAt, Option.some.injEq] at hA; subst ts; simp [TaskStatus.isNonZeroError] at hErr
    exact ⟨ts, by simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set_ne (Ne.symm hNe), List.getElem?_append_left hLen]; exact hAt, hErr⟩
  | step_async hA =>
    have hw := hInv.wf _ (List.mem_of_getElem? hA); simp [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed] at hw
  | fail_done hA | fail_skip_seq hA | fail_skip_restoreEnv hA | fail_skip_loopNext hA
  | fail_freeOnExit hA | fail_joinLoop hA _ =>
    exact nonZero_setTask_fail hAt hErr hA fun h => h
  | fail_joinAsync hA _ =>
    have hw := hInv.wf _ (List.mem_of_getElem? hA); simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed] at hw

theorem concSteps_preserves_machineInv {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {cs cs' : ConcState} (hInv : ConcMachineInv spec cs) (hSteps : ConcSteps rtEnv cs cs') :
    ConcMachineInv spec cs' := by
  induction hSteps with
  | refl => exact hInv
  | tail _ hs ih => exact concStep_preserves_machineInv ih hs

private theorem concSteps_nonZeroError_mono {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {cs cs' : ConcState} (hInv : ConcMachineInv spec cs) (hSteps : ConcSteps rtEnv cs cs')
    {tid : Nat} {ts : TaskStatus} (hAt : cs.tasks[tid]? = some ts) (hErr : ts.isNonZeroError) :
    ∃ ts', cs'.tasks[tid]? = some ts' ∧ ts'.isNonZeroError := by
  induction hSteps with
  | refl => exact ⟨ts, hAt, hErr⟩
  | tail hPre hStep ih =>
    obtain ⟨ts1, hAt1, hErr1⟩ := ih
    exact concStep_nonZeroError_mono (concSteps_preserves_machineInv hInv hPre) hStep hAt1 hErr1

theorem concMachineInv_end_all_zero {spec : PipelineSpec} {csEnd : ConcState}
    (hInv : ConcMachineInv spec csEnd)
    (hRoot : csEnd.tasks[0]? = some (.done 0))
    (hAllDone : ∀ t ∈ csEnd.tasks, ∃ c, t = .done c) :
    ∀ t ∈ csEnd.tasks, t = .done 0 := by
  suffices h : ∀ tid < csEnd.tasks.length, csEnd.tasks[tid]? = some (.done 0) by
    intro t ht; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
    have h1 := h i hi; rw [List.getElem?_eq_getElem hi, Option.some.injEq] at h1; exact h1
  intro tid; induction tid using Nat.strong_induction_on with
  | ind tid ih =>
    intro hLt
    obtain ⟨c, hc⟩ := hAllDone csEnd.tasks[tid] (List.getElem_mem hLt)
    have hAt : csEnd.tasks[tid]? = some (.done c) := by rw [List.getElem?_eq_getElem hLt, hc]
    by_cases h0 : tid = 0
    · subst h0; rw [hRoot, Option.some.injEq, TaskStatus.done.injEq] at hAt; subst c; exact hRoot
    · rcases hInv.parent_tree tid (Nat.pos_of_ne_zero h0) hLt with ⟨p, _, tsP, ch, sv, hAtP, hMemJ, _⟩ | ⟨c', hAt', hImp⟩
      · obtain ⟨cp, rfl⟩ := hAllDone tsP (List.mem_of_getElem? hAtP); simp [TaskStatus.kontOf] at hMemJ
      · rw [hAt, Option.some.injEq, TaskStatus.done.injEq] at hAt'; subst c'
        by_cases hc0 : c = 0
        · subst hc0; exact hAt
        · obtain ⟨p, hpLt, tsP, hAtP, hErrP⟩ := hImp hc0
          have hp0 := ih p hpLt (Nat.lt_trans hpLt hLt)
          rw [hp0, Option.some.injEq] at hAtP; subst tsP; simp [TaskStatus.isNonZeroError] at hErrP

/-- Every intermediate state of a root-`done 0` async-free execution has zero failing tasks. -/
theorem concSteps_no_nonZeroError {rtEnv : RuntimeOpEnv} {spec : PipelineSpec}
    {cs₀ csMid csEnd : ConcState}
    (hInv₀ : ConcMachineInv spec cs₀)
    (hPre : ConcSteps rtEnv cs₀ csMid) (hPost : ConcSteps rtEnv csMid csEnd)
    (hRoot : csEnd.tasks[0]? = some (.done 0))
    (hAllDone : ∀ t ∈ csEnd.tasks, ∃ c, t = .done c) :
    ∀ t ∈ csMid.tasks, ¬ t.isNonZeroError := by
  have hInvMid := concSteps_preserves_machineInv hInv₀ hPre
  have hInvEnd := concSteps_preserves_machineInv hInvMid hPost
  have hEndZero := concMachineInv_end_all_zero hInvEnd hRoot hAllDone
  intro t ht hErr
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
  obtain ⟨tEnd, hAtEnd, hErrEnd⟩ := concSteps_nonZeroError_mono hInvMid hPost (List.getElem?_eq_getElem hi) hErr
  have hZ := hEndZero tEnd (List.mem_of_getElem? hAtEnd); subst hZ; exact hErrEnd rfl

end Slinky.Builder
