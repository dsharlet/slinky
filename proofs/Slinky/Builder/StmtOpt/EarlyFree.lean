/-
Verified early-free insertion pass (`insertEarlyFree`).

Mirrors C++ `early_free_inserter` / `insert_free_into_allocate`
(`slinky/builder/optimizations.cc`): for every `.allocate sym .heap _ _ body`, recursively
optimizes inner allocations and then inserts a single `.check (.intrinsic .free [some (.var sym)])`
immediately after the last statement in `body` (along a spine of `.block` / view / `makeBuffer`
nodes where `sym` is not shadowed) that references `sym` or any view/buffer derived from `sym`,
whenever at least one non-referencing statement follows it inside the allocation scope.

Proves structural preservation (`insertFreeAux_notFound_spec`, `insertFreeAux_foundNotInserted_eq`,
`insertEarlyFree_hasNoClosures`, `insertEarlyFree_allCallsInSpec`) here below `Emit.lean`.
Semantic completeness (`EarlyFreeProof.lean`) and concurrent soundness (`EarlyFreeConc.lean`)
live above `Emit.lean`.
-/

module

public import Slinky.Builder.StmtOpt.RemovePureDims

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Variable-Set Mention Predicates & Pass Definition -/

/-- Whether an expression is an early-free check `free(sym)`. -/
def isFreeCheckExpr : Expr → Bool
  | .intrinsic .free [some (.var _)] => true
  | _ => false

/-- The early-free statement inserted after the last use of a heap allocation `sym`. -/
def freeCheckStmt (sym : Var) : Stmt :=
  .check (.intrinsic .free [some (.var sym)])

/-- Result status of `insertFreeAux`:
    - `notFound`: no variable in `names` occurs in the statement (unchanged).
    - `foundNotInserted`: a variable in `names` occurred, but no `.free` was inserted (unchanged).
    - `inserted`: exactly one `freeCheckStmt sym` was inserted after the last use. -/
inductive FreeInsertStatus where
  | notFound
  | foundNotInserted
  | inserted
  deriving DecidableEq, Repr

/-- Terminal handler for `insertFreeAux`: if `s` mentions any variable in `names`, wrap it with
    `freeCheckStmt sym` when `vis = true` (there is subsequent code in the allocation scope). -/
def insertFreeTerminal (sym : Var) (names : List Var) (vis : Bool) (s : Stmt) :
    Stmt × FreeInsertStatus :=
  if stmtMentionsAny names s then
    if vis then (.block [s, freeCheckStmt sym], .inserted)
    else (s, .foundNotInserted)
  else (s, .notFound)

mutual
/-- Walks `s` backwards along `.block` and non-shadowing buffer-view / `makeBuffer` spines to
    insert at most one `freeCheckStmt sym` immediately after the last use of `names`. -/
def insertFreeAux (sym : Var) (names : List Var) (vis : Bool) : Stmt → Stmt × FreeInsertStatus
  | .block ss =>
    let (ss', st) := insertFreeList sym names vis ss
    (.block ss', st)
  | s@(.makeBuffer symV base? es? dims body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := optExprMentionsAny names base? || optExprMentionsAny names es? ||
        dims.any (dimExprMentionsAny names)
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.makeBuffer symV base? es? dims body', stOut)
  | s@(.cloneBuffer symV src body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := names.contains src
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.cloneBuffer symV src body', stOut)
  | s@(.cropBuffer symV src bounds body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := names.contains src || bounds.any (intervalMentionsAny names)
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.cropBuffer symV src bounds body', stOut)
  | s@(.cropDim symV src dim bounds body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := names.contains src || intervalMentionsAny names bounds
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.cropDim symV src dim bounds body', stOut)
  | s@(.sliceBuffer symV src atCoords body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := names.contains src || exprOptListMentionsAny names atCoords
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.sliceBuffer symV src atCoords body', stOut)
  | s@(.sliceDim symV src dim atCoord body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := names.contains src || exprMentionsAnyVar names atCoord
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.sliceDim symV src dim atCoord body', stOut)
  | s@(.transpose symV src dims body) =>
    if names.contains symV then insertFreeTerminal sym names vis s
    else
      let hdrUses := names.contains src
      if hdrUses && vis then (.block [s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis body
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (.transpose symV src dims body', stOut)
  | s => insertFreeTerminal sym names vis s

def insertFreeList (sym : Var) (names : List Var) (vis : Bool) :
    List Stmt → List Stmt × FreeInsertStatus
  | [] => ([], .notFound)
  | s :: rest =>
    let (rest', stRest) := insertFreeList sym names vis rest
    match stRest with
    | .notFound =>
      let vis1 := vis || !rest.isEmpty
      let (s', st1) := insertFreeAux sym names vis1 s
      (s' :: rest', st1)
    | _ => (s :: rest', stRest)
end

/-- Inserts at most one early free for heap allocation `sym` inside `body`. -/
def insertFreeIntoAllocate (sym : Var) (body : Stmt) : Stmt :=
  (insertFreeAux sym [sym] false body).1

mutual
/-- Inserts early `free(sym)` checks into every heap `.allocate` node of `s`. -/
def insertEarlyFree : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId ins outs sc attrs => .callStmt opId ins outs sc attrs
  | .copyStmt copyOp src srcX dst dstX pad? => .copyStmt copyOp src srcX dst dstX pad?
  | .letStmt lets body isCl isCo maxS => .letStmt lets (insertEarlyFree body) isCl isCo maxS
  | .block ss => .block (insertEarlyFreeList ss)
  | .loop sym mw bounds step? body => .loop sym mw bounds step? (insertEarlyFree body)
  | .allocate sym storage es dims body =>
    let body' := insertEarlyFree body
    let body'' := if storage == .heap then insertFreeIntoAllocate sym body' else body'
    .allocate sym storage es dims body''
  | .makeBuffer sym base? es? dims body => .makeBuffer sym base? es? dims (insertEarlyFree body)
  | .cloneBuffer sym src body => .cloneBuffer sym src (insertEarlyFree body)
  | .cropBuffer sym src bounds body => .cropBuffer sym src bounds (insertEarlyFree body)
  | .cropDim sym src dim bounds body => .cropDim sym src dim bounds (insertEarlyFree body)
  | .sliceBuffer sym src atCoords body => .sliceBuffer sym src atCoords (insertEarlyFree body)
  | .sliceDim sym src dim atCoord body => .sliceDim sym src dim atCoord (insertEarlyFree body)
  | .transpose sym src dims body => .transpose sym src dims (insertEarlyFree body)
  | .async sym task body => .async sym (insertEarlyFree task) (insertEarlyFree body)
  | .check cond => .check cond

def insertEarlyFreeList : List Stmt → List Stmt
  | [] => []
  | s :: rest => insertEarlyFree s :: insertEarlyFreeList rest
end

/-! ### Section 2: Mention-Predicate Lemmas -/

theorem stmtMentionsAny_false_iff {names : List Var} {s : Stmt} :
    stmtMentionsAny names s = false ↔ ∀ v ∈ names, stmtMentionsVar v s = false := by
  simp [stmtMentionsAny]

theorem stmtListMentionsAny_false_iff {names : List Var} {ss : List Stmt} :
    stmtListMentionsAny names ss = false ↔ ∀ v ∈ names, stmtListMentionsVar v ss = false := by
  simp [stmtListMentionsAny]

theorem exprMentionsAnyVar_false_iff {names : List Var} {e : Expr} :
    exprMentionsAnyVar names e = false ↔ ∀ v ∈ names, exprMentionsVar v e = false := by
  simp [exprMentionsAnyVar]

theorem optExprMentionsAny_false_iff {names : List Var} {oe : Option Expr} :
    optExprMentionsAny names oe = false ↔
      ∀ v ∈ names, (match oe with | some e => exprMentionsVar v e | none => false) = false := by
  cases oe with
  | none => simp [optExprMentionsAny]
  | some e => simp [optExprMentionsAny, exprMentionsAnyVar]

theorem exprOptListMentionsAny_false_iff {names : List Var} {es : List (Option Expr)} :
    exprOptListMentionsAny names es = false ↔ ∀ v ∈ names, exprMentionsVarOptList v es = false := by
  simp [exprOptListMentionsAny]

theorem intervalMentionsAny_false_iff {names : List Var} {iv : IntervalExpr} :
    intervalMentionsAny names iv = false ↔ ∀ v ∈ names, intervalMentionsVar v iv = false := by
  simp [intervalMentionsAny]

private theorem any_list_mentionsAny_false {α : Type} {p : Var → α → Bool} {names : List Var}
    {xs : List α} (h : xs.any (fun x => names.any (fun v => p v x)) = false) :
    ∀ v ∈ names, xs.any (p v) = false := by
  intro v hv
  rw [List.any_eq_false] at h ⊢
  intro x hx
  have h1 := h x hx
  simp only [List.any_eq_true, not_exists, not_and] at h1
  cases hp : p v x with
  | false => simp
  | true => exact absurd hp (h1 v hv)

/-! ### Section 3: Status Invariants & Structural Preservation -/

private theorem insertFreeTerminal_notFound {sym : Var} {names : List Var} {vis : Bool} {s : Stmt}
    (h : (insertFreeTerminal sym names vis s).2 = .notFound) :
    (insertFreeTerminal sym names vis s).1 = s ∧ stmtMentionsAny names s = false := by
  unfold insertFreeTerminal at h ⊢
  cases hm : stmtMentionsAny names s with
  | true => rw [hm] at h; cases vis <;> simp at h
  | false => simp

private theorem insertFreeTerminal_foundNotInserted {sym : Var} {names : List Var} {vis : Bool}
    {s : Stmt} (h : (insertFreeTerminal sym names vis s).2 = .foundNotInserted) :
    (insertFreeTerminal sym names vis s).1 = s := by
  unfold insertFreeTerminal at h ⊢
  cases hm : stmtMentionsAny names s with
  | false => rw [hm] at h; simp at h
  | true => cases vis <;> simp [hm] at h ⊢

theorem insertFreeAux_status_specs :
    (∀ (s : Stmt) (sym : Var) (names : List Var) (vis : Bool),
      ((insertFreeAux sym names vis s).2 = .notFound →
        (insertFreeAux sym names vis s).1 = s ∧ stmtMentionsAny names s = false) ∧
      ((insertFreeAux sym names vis s).2 = .foundNotInserted →
        (insertFreeAux sym names vis s).1 = s)) ∧
    (∀ (ss : List Stmt) (sym : Var) (names : List Var) (vis : Bool),
      ((insertFreeList sym names vis ss).2 = .notFound →
        (insertFreeList sym names vis ss).1 = ss ∧ stmtListMentionsAny names ss = false) ∧
      ((insertFreeList sym names vis ss).2 = .foundNotInserted →
        (insertFreeList sym names vis ss).1 = ss)) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ sym names vis,
        ((insertFreeAux sym names vis s).2 = .notFound →
          (insertFreeAux sym names vis s).1 = s ∧ stmtMentionsAny names s = false) ∧
        ((insertFreeAux sym names vis s).2 = .foundNotInserted →
          (insertFreeAux sym names vis s).1 = s)) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ sym names vis,
        ((insertFreeList sym names vis ss).2 = .notFound →
          (insertFreeList sym names vis ss).1 = ss ∧ stmtListMentionsAny names ss = false) ∧
        ((insertFreeList sym names vis ss).2 = .foundNotInserted →
          (insertFreeList sym names vis ss).1 = ss)) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle sym names vis
      have hView : ∀ (symV : Var) (hdrUses : Bool) (body : Stmt) (mk : Stmt → Stmt),
          sizeOf body < n →
          (names.contains symV = false → hdrUses = false → stmtMentionsAny names body = false →
            stmtMentionsAny names (mk body) = false) →
          let res :=
            if names.contains symV then insertFreeTerminal sym names vis (mk body)
            else if hdrUses && vis then (.block [mk body, freeCheckStmt sym], .inserted)
            else
              let names' := if hdrUses then symV :: names else names
              let (body', stB) := insertFreeAux sym names' vis body
              let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
              (mk body', stOut)
          (res.2 = .notFound → res.1 = mk body ∧ stmtMentionsAny names (mk body) = false) ∧
          (res.2 = .foundNotInserted → res.1 = mk body) := by
        intro symV hdrUses body mk hlt hNoM
        dsimp only
        cases hSh : names.contains symV with
        | true =>
          simp only [↓reduceIte]
          exact ⟨insertFreeTerminal_notFound, insertFreeTerminal_foundNotInserted⟩
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          cases hHV : (hdrUses && vis) with
          | true => simp
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            have hIH := (ih _ hlt).1 body le_rfl sym (if hdrUses then symV :: names else names) vis
            cases hRes : insertFreeAux sym (if hdrUses then symV :: names else names) vis body with
            | mk body' stB =>
              rw [hRes] at hIH; dsimp only at hIH ⊢
              constructor
              · intro hNF
                cases hdrUses with
                | true => cases stB <;> simp at hNF
                | false =>
                  simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hNF hIH ⊢
                  obtain ⟨rfl, hBM⟩ := hIH.1 hNF
                  exact ⟨rfl, hNoM hSh rfl hBM⟩
              · intro hFNI
                cases hdrUses with
                | true =>
                  cases stB with
                  | notFound => rw [(hIH.1 rfl).1]
                  | foundNotInserted => rw [hIH.2 rfl]
                  | inserted => simp at hFNI
                | false =>
                  simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hFNI
                  rw [hIH.2 hFNI]
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
        exact ⟨insertFreeTerminal_notFound, insertFreeTerminal_foundNotInserted⟩
      | block ss =>
        have hIH := (ih _ (by simp at hle; omega)).2 ss le_rfl sym names vis
        simp only [insertFreeAux]
        constructor
        · intro h; obtain ⟨h1, h2⟩ := hIH.1 h; exact ⟨congrArg Stmt.block h1, h2⟩
        · intro h; exact congrArg Stmt.block (hIH.2 h)
      | makeBuffer symV base? es? dims body =>
        exact hView symV _ body (.makeBuffer symV base? es? dims) (by simp at hle; omega)
          fun hSh hHdr hB => by
            simp only [Bool.or_eq_false_iff] at hHdr
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe : (symV == v) = false := by
              cases hEq : (symV == v) with
              | false => rfl
              | true =>
                have : v = symV := (beq_iff_eq.mp hEq).symm; subst this
                simp [List.contains_eq_mem, hv] at hSh
            have h1 := optExprMentionsAny_false_iff.mp hHdr.1.1 v hv
            have h2 := optExprMentionsAny_false_iff.mp hHdr.1.2 v hv
            have h3 := any_list_mentionsAny_false (p := dimExprMentionsVar) hHdr.2 v hv
            simp only [stmtMentionsVar, hNe, h3, hB v hv, Bool.false_or, Bool.or_false]
            exact Bool.or_eq_false_iff.mpr ⟨h1, h2⟩
      | cloneBuffer symV src body =>
        exact hView symV _ body (.cloneBuffer symV src) (by simp at hle; omega)
          fun hSh hHdr hB => by
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe1 : (symV == v) = false := by
              cases hEq : (symV == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hSh)]
            have hNe2 : (src == v) = false := by
              cases hEq : (src == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hHdr)]
            simp [stmtMentionsVar, hNe1, hNe2, hB v hv]
      | cropBuffer symV src bounds body =>
        exact hView symV _ body (.cropBuffer symV src bounds) (by simp at hle; omega)
          fun hSh hHdr hB => by
            simp only [Bool.or_eq_false_iff] at hHdr
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe1 : (symV == v) = false := by
              cases hEq : (symV == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hSh)]
            have hNe2 : (src == v) = false := by
              cases hEq : (src == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hHdr)]
            have h3 := any_list_mentionsAny_false (p := intervalMentionsVar) hHdr.2 v hv
            simp [stmtMentionsVar, hNe1, hNe2, h3, hB v hv]
      | cropDim symV src dim bounds body =>
        exact hView symV _ body (.cropDim symV src dim bounds) (by simp at hle; omega)
          fun hSh hHdr hB => by
            simp only [Bool.or_eq_false_iff] at hHdr
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe1 : (symV == v) = false := by
              cases hEq : (symV == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hSh)]
            have hNe2 : (src == v) = false := by
              cases hEq : (src == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hHdr)]
            have h3 := intervalMentionsAny_false_iff.mp hHdr.2 v hv
            simp [stmtMentionsVar, hNe1, hNe2, h3, hB v hv]
      | sliceBuffer symV src atCoords body =>
        exact hView symV _ body (.sliceBuffer symV src atCoords) (by simp at hle; omega)
          fun hSh hHdr hB => by
            simp only [Bool.or_eq_false_iff] at hHdr
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe1 : (symV == v) = false := by
              cases hEq : (symV == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hSh)]
            have hNe2 : (src == v) = false := by
              cases hEq : (src == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hHdr)]
            have h3 := exprOptListMentionsAny_false_iff.mp hHdr.2 v hv
            simp [stmtMentionsVar, hNe1, hNe2, h3, hB v hv]
      | sliceDim symV src dim atCoord body =>
        exact hView symV _ body (.sliceDim symV src dim atCoord) (by simp at hle; omega)
          fun hSh hHdr hB => by
            simp only [Bool.or_eq_false_iff] at hHdr
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe1 : (symV == v) = false := by
              cases hEq : (symV == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hSh)]
            have hNe2 : (src == v) = false := by
              cases hEq : (src == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hHdr)]
            have h3 := exprMentionsAnyVar_false_iff.mp hHdr.2 v hv
            simp [stmtMentionsVar, hNe1, hNe2, h3, hB v hv]
      | transpose symV src dims body =>
        exact hView symV _ body (.transpose symV src dims) (by simp at hle; omega)
          fun hSh hHdr hB => by
            rw [stmtMentionsAny_false_iff] at hB ⊢; intro v hv
            have hNe1 : (symV == v) = false := by
              cases hEq : (symV == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hSh)]
            have hNe2 : (src == v) = false := by
              cases hEq : (src == v) <;> [rfl; (have := (beq_iff_eq.mp hEq).symm; subst this; simp [List.contains_eq_mem, hv] at hHdr)]
            simp [stmtMentionsVar, hNe1, hNe2, hB v hv]
    · intro ss hle sym names vis
      cases ss with
      | nil => simp [insertFreeList, stmtListMentionsAny, stmtListMentionsVar]
      | cons s rest =>
        simp only [insertFreeList]
        have hIHR := (ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis
        have hIHS := (ih _ (by simp at hle; omega)).1 s le_rfl sym names (vis || !rest.isEmpty)
        cases hR : insertFreeList sym names vis rest with
        | mk rest' stR =>
          rw [hR] at hIHR; dsimp only at hIHR ⊢
          cases stR with
          | notFound =>
            obtain ⟨hEq, hRM⟩ := hIHR.1 rfl; subst hEq
            cases hS : insertFreeAux sym names (vis || !rest'.isEmpty) s with
            | mk s' st1 =>
              rw [hS] at hIHS; dsimp only at hIHS ⊢
              constructor
              · intro hNF
                obtain ⟨rfl, hSM⟩ := hIHS.1 hNF
                refine ⟨rfl, ?_⟩
                rw [stmtListMentionsAny_false_iff] at hRM ⊢
                rw [stmtMentionsAny_false_iff] at hSM
                intro v hv; simp [stmtListMentionsVar, hSM v hv, hRM v hv]
              · intro hFNI; rw [hIHS.2 hFNI]
          | foundNotInserted =>
            constructor
            · intro h; cases h
            · intro _; rw [hIHR.2 rfl]
          | inserted =>
            constructor <;> (intro h; cases h)

theorem insertFreeAux_notFound_spec {sym : Var} {names : List Var} {vis : Bool} {s : Stmt}
    (h : (insertFreeAux sym names vis s).2 = .notFound) :
    (insertFreeAux sym names vis s).1 = s ∧ stmtMentionsAny names s = false :=
  (insertFreeAux_status_specs.1 s sym names vis).1 h

theorem insertFreeAux_foundNotInserted_eq {sym : Var} {names : List Var} {vis : Bool} {s : Stmt}
    (h : (insertFreeAux sym names vis s).2 = .foundNotInserted) :
    (insertFreeAux sym names vis s).1 = s :=
  (insertFreeAux_status_specs.1 s sym names vis).2 h

theorem insertFreeList_notFound_spec {sym : Var} {names : List Var} {vis : Bool} {ss : List Stmt}
    (h : (insertFreeList sym names vis ss).2 = .notFound) :
    (insertFreeList sym names vis ss).1 = ss ∧ stmtListMentionsAny names ss = false :=
  (insertFreeAux_status_specs.2 ss sym names vis).1 h

private theorem insertFreeTerminal_hasNoClosures {sym : Var} {names : List Var} {vis : Bool}
    {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (insertFreeTerminal sym names vis s).1 = true := by
  unfold insertFreeTerminal; split
  · split
    · simp [stmtHasNoClosures, stmtListHasNoClosures, freeCheckStmt, h]
    · exact h
  · exact h

theorem insertFreeAux_hasNoClosures_all :
    (∀ s sym names vis, stmtHasNoClosures s = true →
      stmtHasNoClosures (insertFreeAux sym names vis s).1 = true) ∧
    (∀ ss sym names vis, stmtListHasNoClosures ss = true →
      stmtListHasNoClosures (insertFreeList sym names vis ss).1 = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ sym names vis, stmtHasNoClosures s = true →
        stmtHasNoClosures (insertFreeAux sym names vis s).1 = true) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ sym names vis, stmtListHasNoClosures ss = true →
        stmtListHasNoClosures (insertFreeList sym names vis ss).1 = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle sym names vis h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
        exact insertFreeTerminal_hasNoClosures h
      | block ss =>
        exact (ih _ (by simp at hle; omega)).2 ss le_rfl sym names vis h
      | makeBuffer _ _ _ _ body | cloneBuffer _ _ body | cropBuffer _ _ _ body
      | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body =>
        simp only [insertFreeAux]
        split
        · exact insertFreeTerminal_hasNoClosures h
        · split
          · simpa [stmtHasNoClosures, stmtListHasNoClosures, freeCheckStmt] using h
          · exact (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis h
    · intro ss hle sym names vis h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at h
        simp only [insertFreeList]
        have hR := (ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis h.2
        split
        · simp only [stmtListHasNoClosures, Bool.and_eq_true]
          exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl sym names _ h.1, hR⟩
        · simp only [stmtListHasNoClosures, Bool.and_eq_true]; exact ⟨h.1, hR⟩

theorem insertEarlyFree_hasNoClosures {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (insertEarlyFree s) = true := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → stmtHasNoClosures s = true → stmtHasNoClosures (insertEarlyFree s) = true) ∧
      (∀ ss, sizeOf ss ≤ n → stmtListHasNoClosures ss = true → stmtListHasNoClosures (insertEarlyFreeList ss) = true) from
    (this (sizeOf s)).1 s le_rfl h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact h
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl h
      | letStmt _ body _ _ _ =>
        simp only [insertEarlyFree, stmtHasNoClosures, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | loop _ _ _ _ body | makeBuffer _ _ _ _ body | cloneBuffer _ _ body | cropBuffer _ _ _ body
      | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl h
      | allocate sym storage _ _ body =>
        have hb := (ih _ (by simp at hle; omega)).1 body le_rfl h
        simp only [insertEarlyFree, stmtHasNoClosures]; split
        · exact insertFreeAux_hasNoClosures_all.1 _ sym [sym] false hb
        · exact hb
      | async _ task body =>
        simp only [insertEarlyFree, stmtHasNoClosures, Bool.and_eq_true] at h ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 task le_rfl h.1,
               (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
    · intro ss hle h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [insertEarlyFreeList, stmtListHasNoClosures, Bool.and_eq_true] at h ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl h.2⟩

private theorem insertFreeTerminal_allCallsInSpec {spec : PipelineSpec} {sym : Var}
    {names : List Var} {vis : Bool} {s : Stmt} (h : AllCallsInSpec spec s) :
    AllCallsInSpec spec (insertFreeTerminal sym names vis s).1 := by
  unfold insertFreeTerminal; split
  · split
    · exact ⟨h, trivial, trivial⟩
    · exact h
  · exact h

theorem insertFreeAux_allCallsInSpec_all {spec : PipelineSpec} :
    (∀ s sym names vis, AllCallsInSpec spec s →
      AllCallsInSpec spec (insertFreeAux sym names vis s).1) ∧
    (∀ ss sym names vis, AllCallsInSpecList spec ss →
      AllCallsInSpecList spec (insertFreeList sym names vis ss).1) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ sym names vis, AllCallsInSpec spec s →
        AllCallsInSpec spec (insertFreeAux sym names vis s).1) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ sym names vis, AllCallsInSpecList spec ss →
        AllCallsInSpecList spec (insertFreeList sym names vis ss).1) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle sym names vis h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
        exact insertFreeTerminal_allCallsInSpec h
      | block ss =>
        exact (ih _ (by simp at hle; omega)).2 ss le_rfl sym names vis h
      | makeBuffer _ _ _ _ body | cloneBuffer _ _ body | cropBuffer _ _ _ body
      | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body =>
        simp only [insertFreeAux]
        split
        · exact insertFreeTerminal_allCallsInSpec h
        · split
          · exact ⟨h, trivial, trivial⟩
          · exact (ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis h
    · intro ss hle sym names vis h
      cases ss with
      | nil => trivial
      | cons s rest =>
        simp only [insertFreeList]
        have hR := (ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis h.2
        split
        · exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl sym names _ h.1, hR⟩
        · exact ⟨h.1, hR⟩

theorem insertEarlyFree_allCallsInSpec {spec : PipelineSpec} {s : Stmt}
    (h : AllCallsInSpec spec s) : AllCallsInSpec spec (insertEarlyFree s) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → AllCallsInSpec spec s → AllCallsInSpec spec (insertEarlyFree s)) ∧
      (∀ ss, sizeOf ss ≤ n → AllCallsInSpecList spec ss → AllCallsInSpecList spec (insertEarlyFreeList ss)) from
    (this (sizeOf s)).1 s le_rfl h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact h
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl h
      | letStmt _ body _ _ _ | loop _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl h
      | allocate sym storage _ _ body =>
        have hb := (ih _ (by simp at hle; omega)).1 body le_rfl h
        simp only [insertEarlyFree, AllCallsInSpec]; split
        · exact insertFreeAux_allCallsInSpec_all.1 _ sym [sym] false hb
        · exact hb
      | async _ task body =>
        exact ⟨(ih _ (by simp at hle; omega)).1 task le_rfl h.1,
               (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
    · intro ss hle h
      cases ss with
      | nil => trivial
      | cons s rest =>
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl h.2⟩

private theorem insertFreeTerminal_mentionsVar_mono {sym : Var} {names : List Var} {vis : Bool}
    {s : Stmt} {v : Var} (h : stmtMentionsVar v s = true) :
    stmtMentionsVar v (insertFreeTerminal sym names vis s).1 = true := by
  unfold insertFreeTerminal; split
  · split
    · simp [stmtMentionsVar, stmtListMentionsVar, h]
    · exact h
  · exact h

theorem insertFreeAux_mentionsVar_mono :
    (∀ s sym names vis v, stmtMentionsVar v s = true →
      stmtMentionsVar v (insertFreeAux sym names vis s).1 = true) ∧
    (∀ ss sym names vis v, stmtListMentionsVar v ss = true →
      stmtListMentionsVar v (insertFreeList sym names vis ss).1 = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ sym names vis v, stmtMentionsVar v s = true →
        stmtMentionsVar v (insertFreeAux sym names vis s).1 = true) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ sym names vis v, stmtListMentionsVar v ss = true →
        stmtListMentionsVar v (insertFreeList sym names vis ss).1 = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle sym names vis v h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
      | loop _ _ _ _ _ | allocate _ _ _ _ _ | async _ _ _ | check _ =>
        exact insertFreeTerminal_mentionsVar_mono h
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl sym names vis v h
      | makeBuffer _ _ _ _ body | cloneBuffer _ _ body | cropBuffer _ _ _ body
      | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body =>
        simp only [insertFreeAux]
        split
        · exact insertFreeTerminal_mentionsVar_mono h
        · split
          · rw [stmtMentionsVar, stmtListMentionsVar, h]; rfl
          · simp only [stmtMentionsVar, Bool.or_eq_true] at h ⊢
            rcases h with hHdr | hB
            · exact Or.inl hHdr
            · exact Or.inr ((ih _ (by simp at hle; omega)).1 body le_rfl sym _ vis v hB)
    · intro ss hle sym names vis v h
      cases ss with
      | nil => simp [stmtListMentionsVar] at h
      | cons s rest =>
        simp only [stmtListMentionsVar, Bool.or_eq_true] at h
        simp only [insertFreeList]
        split
        · simp only [stmtListMentionsVar, Bool.or_eq_true]
          rcases h with h1 | h2
          · exact Or.inl ((ih _ (by simp at hle; omega)).1 s le_rfl sym names _ v h1)
          · exact Or.inr ((ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis v h2)
        · simp only [stmtListMentionsVar, Bool.or_eq_true]
          rcases h with h1 | h2
          · exact Or.inl h1
          · exact Or.inr ((ih _ (by simp at hle; omega)).2 rest le_rfl sym names vis v h2)

theorem insertEarlyFree_mentionsVar_mono :
    (∀ s v, stmtMentionsVar v s = true → stmtMentionsVar v (insertEarlyFree s) = true) ∧
    (∀ ss v, stmtListMentionsVar v ss = true → stmtListMentionsVar v (insertEarlyFreeList ss) = true) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ v, stmtMentionsVar v s = true → stmtMentionsVar v (insertEarlyFree s) = true) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ v, stmtListMentionsVar v ss = true → stmtListMentionsVar v (insertEarlyFreeList ss) = true) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle v h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact h
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl v h
      | letStmt _ body _ _ _ | loop _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        simp only [insertEarlyFree, stmtMentionsVar, Bool.or_eq_true] at h ⊢
        rcases h with h1 | h2
        · exact Or.inl h1
        · exact Or.inr ((ih _ (by simp at hle; omega)).1 body le_rfl v h2)
      | allocate sym storage _ _ body =>
        simp only [insertEarlyFree, stmtMentionsVar, Bool.or_eq_true] at h ⊢
        rcases h with h1 | h2
        · exact Or.inl h1
        · right
          have hb := (ih _ (by simp at hle; omega)).1 body le_rfl v h2
          split
          · exact insertFreeAux_mentionsVar_mono.1 _ sym [sym] false v hb
          · exact hb
      | async _ task body =>
        simp only [insertEarlyFree, stmtMentionsVar, Bool.or_eq_true] at h ⊢
        rcases h with (h1 | h2) | h3
        · exact Or.inl (Or.inl h1)
        · exact Or.inl (Or.inr ((ih _ (by simp at hle; omega)).1 task le_rfl v h2))
        · exact Or.inr ((ih _ (by simp at hle; omega)).1 body le_rfl v h3)
    · intro ss hle v h
      cases ss with
      | nil => simp [stmtListMentionsVar] at h
      | cons s rest =>
        simp only [insertEarlyFreeList, stmtListMentionsVar, Bool.or_eq_true] at h ⊢
        rcases h with h1 | h2
        · exact Or.inl ((ih _ (by simp at hle; omega)).1 s le_rfl v h1)
        · exact Or.inr ((ih _ (by simp at hle; omega)).2 rest le_rfl v h2)

theorem insertEarlyFree_mentionsVar_false {s : Stmt} {v : Var}
    (h : stmtMentionsVar v (insertEarlyFree s) = false) : stmtMentionsVar v s = false := by
  cases hm : stmtMentionsVar v s with
  | false => rfl
  | true => have := insertEarlyFree_mentionsVar_mono.1 s v hm; simp [h] at this

theorem insertEarlyFreeList_mentionsVar_false {ss : List Stmt} {v : Var}
    (h : stmtListMentionsVar v (insertEarlyFreeList ss) = false) : stmtListMentionsVar v ss = false := by
  cases hm : stmtListMentionsVar v ss with
  | false => rfl
  | true => have := insertEarlyFree_mentionsVar_mono.2 ss v hm; simp [h] at this

end Slinky.Builder
