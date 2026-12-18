/-
Verified statement simplifier (`simplifyStmt`) mirroring Slinky's `simplify(stmt)`.

Simplifies all sub-expressions using `simplifyExpr` (tracking `TypeEnv` across binders),
eliminates provably true constant checks (`check (const c)` for `c ≠ 0`), drops empty
non-closure `letStmt`s, eliminates provably empty constant loops (`step > 0 ∧ hi < lo`),
and flattens/prunes `block`s (`nop` removal, nested block flattening, singleton unwrapping).

Proves:
- `simplifyStmt_hasNoClosures` & `simplifyStmt_allCallsInSpec`
- `simplifyStmt_evalStmt_iff`: exact bidirectional sequential equivalence under `IntBufEnvOk te env`.
-/

module

public import Slinky.Builder.Simplify.RulesProof
public import Slinky.Builder.Concurrency.FreeVars

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Statement Simplifier Definitions -/

/-- Whether a simplified loop header has constant bounds & positive step with `hi < lo`. -/
def isEmptyConstLoop (mw : Expr) (bounds : IntervalExpr) (step? : Option Expr) : Bool :=
  match mw, bounds.min, bounds.max, step? with
  | .const _, some (.const lo), some (.const hi), none => hi < lo
  | .const _, some (.const lo), some (.const hi), some (.const s) => s > 0 && hi < lo
  | _, _, _, _ => false

/-- Normalize a list of statements into a single `Stmt`. -/
def blockOf : List Stmt → Stmt
  | [] => .nop
  | [s] => s
  | ss => .block ss

/-- Prepend a simplified statement onto a flattened statement list (dropping `nop` and flattening `block`). -/
def pushSimpStmt (s : Stmt) (acc : List Stmt) : List Stmt :=
  match s with
  | .nop => acc
  | .block ss => ss ++ acc
  | _ => s :: acc

mutual

/-- Simplify a statement under static variable-type environment `te`. -/
def simplifyStmt (te : TypeEnv) : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId inSyms outSyms scalars attrs =>
    .callStmt opId inSyms outSyms (simplifyExprList te scalars) attrs
  | .copyStmt cid src srcX dst dstX pad? =>
    let teCopy := dstX.foldl TypeEnv.bindInt te
    .copyStmt cid src (simplifyExprList teCopy srcX) dst dstX pad?
  | .letStmt lets body isCl isCo maxS =>
    let (lets', te') := simplifyExprLets te lets
    let teBody := if isCl then {} else te'
    let body' := simplifyStmt teBody body
    if !isCl && lets'.isEmpty then body'
    else .letStmt lets' body' isCl isCo maxS
  | .block stmts => blockOf (simplifyStmtList te stmts)
  | .loop sym mw bounds step? body =>
    let mw' := simplifyExpr te mw
    let bounds' := simplifyIntervalExpr te bounds
    let step'? := simplifyOptExpr te step?
    if isEmptyConstLoop mw' bounds' step'? then .nop
    else .loop sym mw' bounds' step'? (simplifyStmt (te.bindInt sym) body)
  | .allocate sym storage elemSize dims body =>
    .allocate sym storage (simplifyExpr te elemSize) (dims.map (simplifyDimExpr te))
      (simplifyStmt (te.bindBuf sym) body)
  | .makeBuffer sym base? elemSize? dims body =>
    .makeBuffer sym (simplifyOptExpr te base?) (simplifyOptExpr te elemSize?)
      (dims.map (simplifyDimExpr te)) (simplifyStmt (te.bindBuf sym) body)
  | .cloneBuffer sym src body =>
    .cloneBuffer sym src (simplifyStmt (te.bindBuf sym) body)
  | .cropBuffer sym src bounds body =>
    .cropBuffer sym src (bounds.map (simplifyIntervalExpr te)) (simplifyStmt (te.bindBuf sym) body)
  | .cropDim sym src dim bounds body =>
    .cropDim sym src dim (simplifyIntervalExpr te bounds) (simplifyStmt (te.bindBuf sym) body)
  | .sliceBuffer sym src atCoords body =>
    .sliceBuffer sym src (simplifyOptExprList te atCoords) (simplifyStmt (te.bindBuf sym) body)
  | .sliceDim sym src dim atCoord body =>
    .sliceDim sym src dim (simplifyExpr te atCoord) (simplifyStmt (te.bindBuf sym) body)
  | .transpose sym src dims body =>
    .transpose sym src dims (simplifyStmt (te.bindBuf sym) body)
  | .async sym? task body =>
    let teBody := match sym? with | some v => te.bindUnknown v | none => te
    .async sym? (simplifyStmt te task) (simplifyStmt teBody body)
  | .check cond =>
    let cond' := simplifyExpr te cond
    match cond' with
    | .const c => if c != 0 then .nop else .check cond'
    | _ => .check cond'

def simplifyStmtList (te : TypeEnv) : List Stmt → List Stmt
  | [] => []
  | s :: rest => pushSimpStmt (simplifyStmt te s) (simplifyStmtList te rest)

end

/-! ### Section 2: Syntactic Preservation (`stmtHasNoClosures`, `AllCallsInSpec`) -/

private theorem stmtListHasNoClosures_append {xs ys : List Stmt} :
    stmtListHasNoClosures (xs ++ ys) = (stmtListHasNoClosures xs && stmtListHasNoClosures ys) := by
  induction xs with
  | nil => simp [stmtListHasNoClosures]
  | cons x xs ih => simp [stmtListHasNoClosures, ih, Bool.and_assoc]

private theorem stmtHasNoClosures_blockOf {ss : List Stmt} (h : stmtListHasNoClosures ss = true) :
    stmtHasNoClosures (blockOf ss) = true := by
  match ss with
  | [] => rfl
  | [s] => simpa [blockOf, stmtListHasNoClosures] using h
  | s1 :: s2 :: rest => exact h

private theorem stmtListHasNoClosures_pushSimpStmt {s : Stmt} {acc : List Stmt}
    (hs : stmtHasNoClosures s = true) (ha : stmtListHasNoClosures acc = true) :
    stmtListHasNoClosures (pushSimpStmt s acc) = true := by
  cases s with
  | nop => exact ha
  | block ss => simp only [pushSimpStmt, stmtListHasNoClosures_append, ha, Bool.and_true]; exact hs
  | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
  | async _ _ _ | check _ => simp [pushSimpStmt, stmtListHasNoClosures, hs, ha]

theorem simplifyStmt_hasNoClosures_all :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (s : Stmt), sizeOf s ≤ n →
        stmtHasNoClosures s = true → stmtHasNoClosures (simplifyStmt te s) = true) ∧
      (∀ (te : TypeEnv) (ss : List Stmt), sizeOf ss ≤ n →
        stmtListHasNoClosures ss = true → stmtListHasNoClosures (simplifyStmtList te ss) = true) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro te s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => rfl
      | check cond =>
        simp only [simplifyStmt]; split
        · split <;> rfl
        · rfl
      | letStmt lets body isCl isCo maxS =>
        simp only [stmtHasNoClosures, Bool.and_eq_true] at h
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1
          (if isCl then {} else (simplifyExprLets te lets).2) body le_rfl h.2
        simp only [simplifyStmt]; split
        · exact hB
        · simp [stmtHasNoClosures, h.1, hB]
      | block ss =>
        exact stmtHasNoClosures_blockOf
          ((ih (sizeOf ss) (by simp at hle; omega)).2 te ss le_rfl h)
      | loop sym mw bounds step? body =>
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindInt sym) body le_rfl h
        simp only [simplifyStmt]; split
        · rfl
        · exact hB
      | allocate sym _ _ _ body | makeBuffer sym _ _ _ body | cloneBuffer sym _ body
      | cropBuffer sym _ _ body | cropDim sym _ _ _ body | sliceBuffer sym _ _ body
      | sliceDim sym _ _ _ body | transpose sym _ _ body =>
        exact (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h
      | async sym? task body =>
        simp only [stmtHasNoClosures, Bool.and_eq_true] at h
        simp only [simplifyStmt, stmtHasNoClosures, Bool.and_eq_true]
        exact ⟨(ih (sizeOf task) (by simp at hle; omega)).1 te task le_rfl h.1,
               (ih (sizeOf body) (by simp at hle; omega)).1 _ body le_rfl h.2⟩
    · intro te ss hle h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at h
        exact stmtListHasNoClosures_pushSimpStmt
          ((ih (sizeOf s) (by simp at hle; omega)).1 te s le_rfl h.1)
          ((ih (sizeOf rest) (by simp at hle; omega)).2 te rest le_rfl h.2)

theorem simplifyStmt_hasNoClosures (te : TypeEnv) {s : Stmt}
    (h : stmtHasNoClosures s = true) : stmtHasNoClosures (simplifyStmt te s) = true :=
  (simplifyStmt_hasNoClosures_all (sizeOf s)).1 te s le_rfl h

private theorem allCallsInSpecList_append {spec : PipelineSpec} {xs ys : List Stmt} :
    AllCallsInSpecList spec (xs ++ ys) ↔ AllCallsInSpecList spec xs ∧ AllCallsInSpecList spec ys := by
  induction xs with
  | nil => simp [AllCallsInSpecList]
  | cons x xs ih => simp [AllCallsInSpecList, ih, and_assoc]

private theorem allCallsInSpec_blockOf {spec : PipelineSpec} {ss : List Stmt}
    (h : AllCallsInSpecList spec ss) : AllCallsInSpec spec (blockOf ss) := by
  match ss with
  | [] => trivial
  | [s] => exact h.1
  | s1 :: s2 :: rest => exact h

private theorem allCallsInSpecList_pushSimpStmt {spec : PipelineSpec} {s : Stmt} {acc : List Stmt}
    (hs : AllCallsInSpec spec s) (ha : AllCallsInSpecList spec acc) :
    AllCallsInSpecList spec (pushSimpStmt s acc) := by
  cases s with
  | nop => exact ha
  | block ss => exact allCallsInSpecList_append.mpr ⟨hs, ha⟩
  | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
  | async _ _ _ | check _ => exact ⟨hs, ha⟩

theorem simplifyStmt_allCallsInSpec_all (spec : PipelineSpec) :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (s : Stmt), sizeOf s ≤ n →
        AllCallsInSpec spec s → AllCallsInSpec spec (simplifyStmt te s)) ∧
      (∀ (te : TypeEnv) (ss : List Stmt), sizeOf ss ≤ n →
        AllCallsInSpecList spec ss → AllCallsInSpecList spec (simplifyStmtList te ss)) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro te s hle h
      cases s with
      | nop | copyStmt _ _ _ _ _ _ => trivial
      | callStmt _ _ _ _ _ => exact h
      | check cond =>
        simp only [simplifyStmt]; split
        · split <;> trivial
        · trivial
      | letStmt lets body isCl isCo maxS =>
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1
          (if isCl then {} else (simplifyExprLets te lets).2) body le_rfl h
        simp only [simplifyStmt]; split
        · exact hB
        · exact hB
      | block ss =>
        exact allCallsInSpec_blockOf ((ih (sizeOf ss) (by simp at hle; omega)).2 te ss le_rfl h)
      | loop sym mw bounds step? body =>
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindInt sym) body le_rfl h
        simp only [simplifyStmt]; split
        · trivial
        · exact hB
      | allocate sym _ _ _ body | makeBuffer sym _ _ _ body | cloneBuffer sym _ body
      | cropBuffer sym _ _ body | cropDim sym _ _ _ body | sliceBuffer sym _ _ body
      | sliceDim sym _ _ _ body | transpose sym _ _ body =>
        exact (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h
      | async sym? task body =>
        exact ⟨(ih (sizeOf task) (by simp at hle; omega)).1 te task le_rfl h.1,
               (ih (sizeOf body) (by simp at hle; omega)).1 _ body le_rfl h.2⟩
    · intro te ss hle h
      cases ss with
      | nil => trivial
      | cons s rest =>
        exact allCallsInSpecList_pushSimpStmt
          ((ih (sizeOf s) (by simp at hle; omega)).1 te s le_rfl h.1)
          ((ih (sizeOf rest) (by simp at hle; omega)).2 te rest le_rfl h.2)

theorem simplifyStmt_allCallsInSpec {spec : PipelineSpec} (te : TypeEnv) {s : Stmt}
    (h : AllCallsInSpec spec s) : AllCallsInSpec spec (simplifyStmt te s) :=
  (simplifyStmt_allCallsInSpec_all spec (sizeOf s)).1 te s le_rfl h

/-! ### Section 3: Helper Lemmas for `copyStmt`, Empty Loops, and Block Flattening -/

theorem intBufEnvOk_bindOutputCoords {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (dims : List Var) (c : Coord) :
    IntBufEnvOk (dims.foldl TypeEnv.bindInt te) (bindOutputCoords env dims c) := by
  unfold bindOutputCoords
  suffices ∀ (k : Nat) (te0 : TypeEnv) (env0 : Env),
      IntBufEnvOk te0 env0 →
      IntBufEnvOk (dims.foldl TypeEnv.bindInt te0)
        ((dims.zipIdx k).foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) env0) from
    this 0 te env hOk
  induction dims with
  | nil => intro _ _ _ h; exact h
  | cons v rest ih =>
    intro k te0 env0 h
    simp only [List.zipIdx_cons, List.foldl_cons]
    exact ih (k + 1) (te0.bindInt v) (env0.set v (.int (c.getD k 0)))
      (intBufEnvOk_bindInt h v (c.getD k 0))

theorem simplifyExprList_execCopyStmt_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState)
    (srcBuf : BufferVal) (srcX : List Expr) (dstBuf : BufferVal) (dstX : List Var)
    (padBuf? : Option BufferVal) :
    execCopyStmt fnEnv td env st srcBuf (simplifyExprList (dstX.foldl TypeEnv.bindInt te) srcX)
        dstBuf dstX padBuf? =
      execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? := by
  unfold execCopyStmt
  split
  · rfl
  · suffices ∀ (coords : List Coord) (s : RuntimeState),
        coords.foldlM (fun curSt c => do
          let envC := bindOutputCoords env dstX c
          let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt
            (simplifyExprList (dstX.foldl TypeEnv.bindInt te) srcX)
          if !srcBuf.isNull && srcBuf.containsCoord cSrc then
            match st₁.heap.readBuf srcBuf cSrc with
            | some v =>
              match st₁.heap.writeBuf dstBuf c v with
              | some h' => .ok { st₁ with heap := h' }
              | none => .error .outOfBounds
            | none => .error .outOfBounds
          else
            match padBuf? with
            | some padBuf =>
              if !padBuf.isNull && padBuf.containsCoord c then
                match st₁.heap.readBuf padBuf c with
                | some v =>
                  match st₁.heap.writeBuf dstBuf c v with
                  | some h' => .ok { st₁ with heap := h' }
                  | none => .error .outOfBounds
                | none => .error .outOfBounds
              else .error .outOfBounds
            | none => .ok st₁) s =
        coords.foldlM (fun curSt c => do
          let envC := bindOutputCoords env dstX c
          let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt srcX
          if !srcBuf.isNull && srcBuf.containsCoord cSrc then
            match st₁.heap.readBuf srcBuf cSrc with
            | some v =>
              match st₁.heap.writeBuf dstBuf c v with
              | some h' => .ok { st₁ with heap := h' }
              | none => .error .outOfBounds
            | none => .error .outOfBounds
          else
            match padBuf? with
            | some padBuf =>
              if !padBuf.isNull && padBuf.containsCoord c then
                match st₁.heap.readBuf padBuf c with
                | some v =>
                  match st₁.heap.writeBuf dstBuf c v with
                  | some h' => .ok { st₁ with heap := h' }
                  | none => .error .outOfBounds
                | none => .error .outOfBounds
              else .error .outOfBounds
            | none => .ok st₁) s from this (Box.allCoords dstBuf.domain) st
    intro coords
    induction coords with
    | nil => intro s; rfl
    | cons c rest ih =>
      intro s
      simp only [List.foldlM_cons, bind, Except.bind]
      rw [simplifyExprList_eval_eq (intBufEnvOk_bindOutputCoords hOk dstX c)]
      cases evalIntExprList fnEnv td (bindOutputCoords env dstX c) s srcX with
      | error _ => rfl
      | ok p =>
        rcases p with ⟨cSrc, st₁⟩
        dsimp only
        by_cases hIn : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
        · simp only [hIn, ↓reduceIte]
          cases st₁.heap.readBuf srcBuf cSrc with
          | none => rfl
          | some v =>
            dsimp only
            cases st₁.heap.writeBuf dstBuf c v with | none => rfl | some h' => exact ih _
        · simp only [hIn, Bool.false_eq_true, ↓reduceIte]
          cases padBuf? with
          | none => exact ih _
          | some padBuf =>
            by_cases hPad : (!padBuf.isNull && padBuf.containsCoord c) = true
            · simp only [hPad, ↓reduceIte]
              cases st₁.heap.readBuf padBuf c with
              | none => rfl
              | some v =>
                dsimp only
                cases st₁.heap.writeBuf dstBuf c v with | none => rfl | some h' => exact ih _
            · simp only [hPad, Bool.false_eq_true, ↓reduceIte]

theorem isEmptyConstLoop_eval {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState}
    {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr}
    (h : isEmptyConstLoop mw bounds step? = true) :
    ∃ (mwVal stepVal : Int) (iv : Interval),
      evalIntExpr fnEnv td env st mw = .ok (mwVal, st) ∧
      evalIntervalExpr fnEnv td env st bounds = .ok (iv, st) ∧
      evalOptIntExpr fnEnv td env st step? 1 = .ok (stepVal, st) ∧
      loopIters iv stepVal = some [] := by
  unfold isEmptyConstLoop at h
  cases bounds with
  | mk bMin bMax =>
    dsimp only at h
    cases mw with
    | const mwVal =>
      cases bMin with
      | none => cases h
      | some loE =>
        cases loE <;> try cases h
        rename_i lo
        cases bMax with
        | none => cases h
        | some hiE =>
          cases hiE <;> try cases h
          rename_i hi
          cases step? with
          | none =>
            simp only [decide_eq_true_eq] at h
            refine ⟨mwVal, 1, ⟨lo, hi⟩, ?_, ?_, ?_, ?_⟩
            · simp [evalIntExpr, evalExpr, bind, Except.bind]
            · simp [evalIntervalExpr, evalIntExpr, evalExpr, bind, Except.bind]
            · simp [evalOptIntExpr]
            · simp [loopIters, show ¬ (lo ≤ hi) by omega]
          | some sE =>
            cases sE <;> try cases h
            rename_i sVal
            simp only [Bool.and_eq_true, decide_eq_true_eq] at h
            refine ⟨mwVal, sVal, ⟨lo, hi⟩, ?_, ?_, ?_, ?_⟩
            · simp [evalIntExpr, evalExpr, bind, Except.bind]
            · simp [evalIntervalExpr, evalIntExpr, evalExpr, bind, Except.bind]
            · simp [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind]
            · have hne : (sVal == 0) = false := by simp [show sVal ≠ 0 by omega]
              simp [loopIters, hne, h.1, show ¬ (lo ≤ hi) by omega]
    | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
    | select _ _ _ | intrinsic _ _ | call _ _ => cases h

private theorem evalStmts_append_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {ss₁ ss₂ : List Stmt} {st : RuntimeState} {out : EvalOutcome} :
    EvalStmts rtEnv env st (ss₁ ++ ss₂) out ↔
      (∃ st₁, EvalStmts rtEnv env st ss₁ (.ok st₁) ∧ EvalStmts rtEnv env st₁ ss₂ out) ∨
      (∃ c st₁, out = .failed c st₁ ∧ EvalStmts rtEnv env st ss₁ (.failed c st₁)) := by
  induction ss₁ generalizing st with
  | nil =>
    simp only [List.nil_append]
    constructor
    · intro h; exact Or.inl ⟨st, EvalStmts.nil env st, h⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1; exact h2
      · cases h1
  | cons s rest ih =>
    simp only [List.cons_append]
    constructor
    · intro h
      cases h with
      | cons_ok hs hRest =>
        rcases ih.mp hRest with ⟨st₂, hr1, hr2⟩ | ⟨c, st₂, rfl, hr1⟩
        · exact Or.inl ⟨st₂, EvalStmts.cons_ok hs hr1, hr2⟩
        · exact Or.inr ⟨c, st₂, rfl, EvalStmts.cons_ok hs hr1⟩
      | cons_fail hs =>
        exact Or.inr ⟨_, _, rfl, EvalStmts.cons_fail hs⟩
    · rintro (⟨st₂, h1, h2⟩ | ⟨c, st₂, rfl, h1⟩)
      · cases h1 with
        | cons_ok hs hr1 => exact EvalStmts.cons_ok hs (ih.mpr (Or.inl ⟨st₂, hr1, h2⟩))
      · cases h1 with
        | cons_ok hs hr1 => exact EvalStmts.cons_ok hs (ih.mpr (Or.inr ⟨c, st₂, rfl, hr1⟩))
        | cons_fail hs => exact EvalStmts.cons_fail hs

private theorem evalStmt_blockOf_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {st : RuntimeState} {ss : List Stmt} {out : EvalOutcome} :
    EvalStmt rtEnv env st (blockOf ss) out ↔ EvalStmts rtEnv env st ss out := by
  match ss with
  | [] =>
    constructor
    · intro h; cases h; exact EvalStmts.nil env st
    · intro h; cases h; exact EvalStmt.nop env st
  | [s] =>
    simp only [blockOf]
    constructor
    · intro h
      cases out with
      | ok st₁ => exact EvalStmts.cons_ok h (EvalStmts.nil env st₁)
      | failed c st₁ => exact EvalStmts.cons_fail h
    · intro h
      cases h with
      | cons_ok hs hNil => cases hNil; exact hs
      | cons_fail hs => exact hs
  | s1 :: s2 :: rest =>
    simp only [blockOf]
    exact ⟨fun h => by cases h with | block hs => exact hs, EvalStmt.block⟩

private theorem evalStmts_pushSimpStmt_iff {rtEnv : RuntimeOpEnv} {env : Env}
    {st : RuntimeState} {s : Stmt} {rest : List Stmt} {out : EvalOutcome} :
    EvalStmts rtEnv env st (pushSimpStmt s rest) out ↔ EvalStmts rtEnv env st (s :: rest) out := by
  cases s with
  | nop =>
    simp only [pushSimpStmt]
    constructor
    · intro h; exact EvalStmts.cons_ok (EvalStmt.nop env st) h
    · intro h; cases h with
      | cons_ok hs hr => cases hs; exact hr
      | cons_fail hs => cases hs
  | block ss =>
    simp only [pushSimpStmt, evalStmts_append_iff]
    constructor
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · exact EvalStmts.cons_ok (EvalStmt.block h1) h2
      · exact EvalStmts.cons_fail (EvalStmt.block h1)
    · intro h; cases h with
      | cons_ok hs hr => cases hs with | block h1 => exact Or.inl ⟨_, h1, hr⟩
      | cons_fail hs => cases hs with | block h1 => exact Or.inr ⟨_, _, rfl, h1⟩
  | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
  | async _ _ _ | check _ => rfl

/-! ### Section 4: Bidirectional Sequential Equivalence (`simplifyStmt_evalStmt_iff`) -/

private theorem evalLoopIters_congr {rtEnv : RuntimeOpEnv} {env : Env} {sym : Var}
    {b₁ b₂ : Stmt} {iters : List Int} {st : RuntimeState} {out : EvalOutcome}
    (hBody : ∀ (i : Int) (s : RuntimeState) (o : EvalOutcome),
      EvalStmt rtEnv (env.set sym (.int i)) s b₁ o ↔ EvalStmt rtEnv (env.set sym (.int i)) s b₂ o) :
    EvalLoopIters rtEnv env st sym b₁ iters out ↔ EvalLoopIters rtEnv env st sym b₂ iters out := by
  induction iters generalizing st with
  | nil =>
    exact ⟨fun h => by cases h; exact EvalLoopIters.nil .., fun h => by cases h; exact EvalLoopIters.nil ..⟩
  | cons i rest ih =>
    constructor
    · intro h; cases h with
      | cons_ok hb hr => exact EvalLoopIters.cons_ok ((hBody i st _).mp hb) (ih.mp hr)
      | cons_fail hb => exact EvalLoopIters.cons_fail ((hBody i st _).mp hb)
    · intro h; cases h with
      | cons_ok hb hr => exact EvalLoopIters.cons_ok ((hBody i st _).mpr hb) (ih.mpr hr)
      | cons_fail hb => exact EvalLoopIters.cons_fail ((hBody i st _).mpr hb)

section SimpEvalCases
variable {rtEnv : RuntimeOpEnv} {te : TypeEnv} {env : Env} {st : RuntimeState} {out : EvalOutcome}

private theorem simplifyStmt_eval_let_case {lets : List (Var × Expr)} {body : Stmt}
    {isCl isCo : Bool} {maxS : Option Nat} (hOk : IntBufEnvOk te env)
    (hBody : ∀ (te' : TypeEnv) (env' : Env) (s : RuntimeState) (o : EvalOutcome),
      IntBufEnvOk te' env' →
      (EvalStmt rtEnv env' s (simplifyStmt te' body) o ↔ EvalStmt rtEnv env' s body o)) :
    EvalStmt rtEnv env st (simplifyStmt te (.letStmt lets body isCl isCo maxS)) out ↔
      EvalStmt rtEnv env st (.letStmt lets body isCl isCo maxS) out := by
  have hEmpty : (simplifyExprLets te lets).1.isEmpty = lets.isEmpty := by
    cases lets with
    | nil => rfl
    | cons p rest => rcases p with ⟨v, e⟩; rfl
  have hKeys : (simplifyExprLets te lets).1.map Prod.fst = lets.map Prod.fst := by
    clear hOk hEmpty hBody
    induction lets generalizing te with
    | nil => rfl
    | cons p rest ih => rcases p with ⟨v, e⟩; simp [simplifyExprLets, ih]
  simp only [simplifyStmt]
  by_cases hDrop : (!isCl && (simplifyExprLets te lets).1.isEmpty) = true
  · simp only [hDrop, ↓reduceIte]
    simp only [Bool.and_eq_true, Bool.not_eq_true', hEmpty] at hDrop
    have hNil : lets = [] := List.isEmpty_iff.mp hDrop.2
    subst hNil; rcases hDrop with ⟨rfl, _⟩
    have hB := hBody te env st out hOk
    simp only [simplifyExprLets, Bool.false_eq_true, ↓reduceIte] at hB ⊢
    constructor
    · intro h
      exact EvalStmt.let_stmt (env₁ := env) (st₁ := st) (by simp [evalLetExprBindings])
        (by simpa [applyLetEnv] using hB.mp h)
    · intro h; cases h with
      | let_stmt hL hS =>
        simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hL
        rcases hL with ⟨rfl, rfl⟩
        simpa [applyLetEnv] using hB.mpr hS
  · simp only [hDrop, Bool.false_eq_true, ↓reduceIte]
    have hApply : ∀ env₁, applyLetEnv (simplifyExprLets te lets).1 env₁ isCl = applyLetEnv lets env₁ isCl :=
      fun env₁ => by simp [applyLetEnv, hKeys]
    have hOkOf : ∀ {env₁ st₁},
        evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env₁, st₁) →
        IntBufEnvOk (if isCl then {} else (simplifyExprLets te lets).2) (applyLetEnv lets env₁ isCl) := by
      intro env₁ st₁ hL
      cases isCl with
      | true => exact intBufEnvOk_empty _
      | false => simpa [applyLetEnv] using simplifyExprLets_intBufEnvOk hOk hL
    constructor
    · intro h; cases h with
      | @let_stmt _ env₁ _ st₁ _ _ _ _ _ _ hL hS =>
        rw [simplifyExprLets_eval_eq hOk] at hL
        rw [hApply] at hS
        exact EvalStmt.let_stmt hL ((hBody _ _ _ _ (hOkOf hL)).mp hS)
    · intro h; cases h with
      | @let_stmt _ env₁ _ st₁ _ _ _ _ _ _ hL hS =>
        have hL' : evalLetExprBindings rtEnv.exprFns (fun _ => true) env st (simplifyExprLets te lets).1 = .ok (env₁, st₁) := by
          rw [simplifyExprLets_eval_eq hOk]; exact hL
        have hS' := (hBody _ _ _ _ (hOkOf hL)).mpr hS
        rw [← hApply] at hS'
        exact EvalStmt.let_stmt hL' hS'

private theorem simplifyStmt_eval_loop_case {sym : Var} {mw : Expr} {bounds : IntervalExpr}
    {step? : Option Expr} {body : Stmt} (hOk : IntBufEnvOk te env)
    (hBody : ∀ (i : Int) (s : RuntimeState) (o : EvalOutcome),
      EvalStmt rtEnv (env.set sym (.int i)) s (simplifyStmt (te.bindInt sym) body) o ↔
      EvalStmt rtEnv (env.set sym (.int i)) s body o) :
    EvalStmt rtEnv env st (simplifyStmt te (.loop sym mw bounds step? body)) out ↔
      EvalStmt rtEnv env st (.loop sym mw bounds step? body) out := by
  have hMw : ∀ s, evalIntExpr rtEnv.exprFns (fun _ => true) env s (simplifyExpr te mw) =
      evalIntExpr rtEnv.exprFns (fun _ => true) env s mw := fun s => by
    simp [evalIntExpr, simplifyExpr_evalExpr_eq hOk]
  have hBnd : ∀ s, evalIntervalExpr rtEnv.exprFns (fun _ => true) env s (simplifyIntervalExpr te bounds) =
      evalIntervalExpr rtEnv.exprFns (fun _ => true) env s bounds := fun s =>
    simplifyIntervalExpr_eval_eq hOk ..
  have hStp : ∀ s, evalOptIntExpr rtEnv.exprFns (fun _ => true) env s (simplifyOptExpr te step?) 1 =
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env s step? 1 := fun s =>
    simplifyOptExpr_eval_eq hOk ..
  simp only [simplifyStmt]
  by_cases hE : isEmptyConstLoop (simplifyExpr te mw) (simplifyIntervalExpr te bounds) (simplifyOptExpr te step?) = true
  · simp only [hE, ↓reduceIte]
    obtain ⟨mwV, stpV, iv, h1, h2, h3, hIt⟩ :=
      isEmptyConstLoop_eval (fnEnv := rtEnv.exprFns) (td := fun _ => true) (env := env) (st := st) hE
    rw [hMw] at h1; rw [hBnd] at h2; rw [hStp] at h3
    constructor
    · intro h; cases h
      exact EvalStmt.loop h1 h2 h3 hIt (EvalLoopIters.nil env st sym body)
    · intro h; cases h with
      | loop hm hb hs hi hIters =>
        rw [h1] at hm; injection hm with hm'; injection hm' with _ hs1; subst hs1
        rw [h2] at hb; injection hb with hb'; injection hb' with hiv hs2; subst hiv; subst hs2
        rw [h3] at hs; injection hs with hs'; injection hs' with hst hs3; subst hst; subst hs3
        rw [hIt] at hi; injection hi with hit; subst hit
        cases hIters; exact EvalStmt.nop env st
  · simp only [hE, Bool.false_eq_true, ↓reduceIte]
    constructor
    · intro h; cases h with
      | loop hm hb hs hi hIters =>
        rw [hMw] at hm; rw [hBnd] at hb; rw [hStp] at hs
        exact EvalStmt.loop hm hb hs hi ((evalLoopIters_congr hBody).mp hIters)
    · intro h; cases h with
      | loop hm hb hs hi hIters =>
        rw [← hMw] at hm; rw [← hBnd] at hb; rw [← hStp] at hs
        exact EvalStmt.loop hm hb hs hi ((evalLoopIters_congr hBody).mpr hIters)

private theorem simplifyStmt_eval_allocate_case {sym : Var} {storage : MemoryType}
    {elemSize : Expr} {dims : List DimExpr} {body : Stmt} (hOk : IntBufEnvOk te env)
    (hB : ∀ (b : BufferVal) (s : RuntimeState) (o : EvalOutcome),
      EvalStmt rtEnv (env.set sym (.buf b)) s (simplifyStmt (te.bindBuf sym) body) o ↔
      EvalStmt rtEnv (env.set sym (.buf b)) s body o) :
    EvalStmt rtEnv env st (simplifyStmt te (.allocate sym storage elemSize dims body)) out ↔
      EvalStmt rtEnv env st (.allocate sym storage elemSize dims body) out := by
  have hE : evalIntExpr rtEnv.exprFns (fun _ => true) env st (simplifyExpr te elemSize) =
      evalIntExpr rtEnv.exprFns (fun _ => true) env st elemSize := by
    simp [evalIntExpr, simplifyExpr_evalExpr_eq hOk]
  have hD : ∀ s, evalDimExprs rtEnv.exprFns (fun _ => true) env s (dims.map (simplifyDimExpr te)) 1 DimVal.unfolded =
      evalDimExprs rtEnv.exprFns (fun _ => true) env s dims 1 DimVal.unfolded := fun s =>
    simplifyDimExprs_eval_eq hOk ..
  constructor
  · intro h; cases h with
    | allocate_ok h1 h2 h3 h4 h5 h6 =>
      rw [hE] at h1; rw [hD] at h2
      exact EvalStmt.allocate_ok h1 h2 h3 h4 h5 ((hB _ _ _).mp h6)
    | allocate_fail h1 h2 h3 =>
      rw [hE] at h1; rw [hD] at h2; exact EvalStmt.allocate_fail h1 h2 h3
  · intro h; cases h with
    | allocate_ok h1 h2 h3 h4 h5 h6 =>
      rw [← hE] at h1; rw [← hD] at h2
      exact EvalStmt.allocate_ok h1 h2 h3 h4 h5 ((hB _ _ _).mpr h6)
    | allocate_fail h1 h2 h3 =>
      rw [← hE] at h1; rw [← hD] at h2; exact EvalStmt.allocate_fail h1 h2 h3

private theorem simplifyStmt_eval_makeBuffer_case {sym : Var} {base? elemSize? : Option Expr}
    {dims : List DimExpr} {body : Stmt} (hOk : IntBufEnvOk te env)
    (hB : ∀ (b : BufferVal) (s : RuntimeState) (o : EvalOutcome),
      EvalStmt rtEnv (env.set sym (.buf b)) s (simplifyStmt (te.bindBuf sym) body) o ↔
      EvalStmt rtEnv (env.set sym (.buf b)) s body o) :
    EvalStmt rtEnv env st (simplifyStmt te (.makeBuffer sym base? elemSize? dims body)) out ↔
      EvalStmt rtEnv env st (.makeBuffer sym base? elemSize? dims body) out := by
  have hE := simplifyOptExpr_eval_eq hOk rtEnv.exprFns (fun _ => true) st elemSize? 0
  have hD : ∀ s, evalDimExprs rtEnv.exprFns (fun _ => true) env s (dims.map (simplifyDimExpr te)) 1 DimVal.unfolded =
      evalDimExprs rtEnv.exprFns (fun _ => true) env s dims 1 DimVal.unfolded := fun s =>
    simplifyDimExprs_eval_eq hOk ..
  have hBase : ∀ s bv? s2,
      (match simplifyOptExpr te base? with
        | none => bv? = none ∧ s2 = s
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env s be = .ok (bv, s2) ∧ bv? = some bv) ↔
      (match base? with
        | none => bv? = none ∧ s2 = s
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env s be = .ok (bv, s2) ∧ bv? = some bv) := by
    intro s bv? s2; cases base? with
    | none => rfl
    | some be => simp [simplifyOptExpr, simplifyExpr_evalExpr_eq hOk]
  constructor
  · intro h; cases h with
    | makeBuffer_ok h1 h2 h3 h4 h5 h6 =>
      rw [hE] at h1; rw [hD] at h3
      exact EvalStmt.makeBuffer_ok h1 ((hBase _ _ _).mp h2) h3 h4 h5 ((hB _ _ _).mp h6)
    | makeBuffer_fail h1 h2 h3 h4 h5 =>
      rw [hE] at h1; rw [hD] at h3
      exact EvalStmt.makeBuffer_fail h1 ((hBase _ _ _).mp h2) h3 h4 h5
  · intro h; cases h with
    | makeBuffer_ok h1 h2 h3 h4 h5 h6 =>
      rw [← hE] at h1; rw [← hD] at h3
      exact EvalStmt.makeBuffer_ok h1 ((hBase _ _ _).mpr h2) h3 h4 h5 ((hB _ _ _).mpr h6)
    | makeBuffer_fail h1 h2 h3 h4 h5 =>
      rw [← hE] at h1; rw [← hD] at h3
      exact EvalStmt.makeBuffer_fail h1 ((hBase _ _ _).mpr h2) h3 h4 h5

private theorem simplifyStmt_eval_check_case {cond : Expr} (hOk : IntBufEnvOk te env) :
    EvalStmt rtEnv env st (simplifyStmt te (.check cond)) out ↔
      EvalStmt rtEnv env st (.check cond) out := by
  have hC := simplifyExpr_evalExpr_eq hOk rtEnv.exprFns (fun _ => true) st cond
  have hSame : ∀ e', evalExpr rtEnv.exprFns (fun _ => true) env st e' =
      evalExpr rtEnv.exprFns (fun _ => true) env st cond →
      (EvalStmt rtEnv env st (.check e') out ↔ EvalStmt rtEnv env st (.check cond) out) := by
    intro e' hEq
    constructor
    · intro h; cases h with
      | check_pass h1 h2 => rw [hEq] at h1; exact EvalStmt.check_pass h1 h2
      | check_fail h1 h2 => rw [hEq] at h1; exact EvalStmt.check_fail h1 h2
    · intro h; cases h with
      | check_pass h1 h2 => rw [← hEq] at h1; exact EvalStmt.check_pass h1 h2
      | check_fail h1 h2 => rw [← hEq] at h1; exact EvalStmt.check_fail h1 h2
  simp only [simplifyStmt]
  cases hEq : simplifyExpr te cond with
  | const c =>
    rw [hEq] at hC
    by_cases hNz : (c != 0) = true
    · simp only [hNz, ↓reduceIte]
      constructor
      · intro h; cases h
        exact EvalStmt.check_pass (v := .int c)
          (by rw [← hC]; simp [evalExpr]) (by simp [RuntimeVal.isTruthy, hNz])
      · intro h; cases h with
        | check_pass h1 _ =>
          rw [← hC] at h1; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨_, rfl⟩; exact EvalStmt.nop env st
        | check_fail h1 h2 =>
          rw [← hC] at h1; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, _⟩; simp [RuntimeVal.isTruthy, hNz] at h2
    · simp only [hNz, Bool.false_eq_true, ↓reduceIte]; exact hSame _ hC
  | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
  | select _ _ _ | intrinsic _ _ | call _ _ =>
    rw [hEq] at hC; exact hSame _ hC

end SimpEvalCases

private theorem simplifyStmt_eval_all (rtEnv : RuntimeOpEnv) :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (env : Env) (st : RuntimeState) (s : Stmt) (out : EvalOutcome),
        sizeOf s ≤ n → IntBufEnvOk te env →
        (EvalStmt rtEnv env st (simplifyStmt te s) out ↔ EvalStmt rtEnv env st s out)) ∧
      (∀ (te : TypeEnv) (env : Env) (st : RuntimeState) (ss : List Stmt) (out : EvalOutcome),
        sizeOf ss ≤ n → IntBufEnvOk te env →
        (EvalStmts rtEnv env st (simplifyStmtList te ss) out ↔ EvalStmts rtEnv env st ss out)) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro te env st s out hle hOk
      have hBufB : ∀ (sym : Var) (body : Stmt), sizeOf body < n →
          ∀ (b : BufferVal) (s : RuntimeState) (o : EvalOutcome),
            EvalStmt rtEnv (env.set sym (.buf b)) s (simplifyStmt (te.bindBuf sym) body) o ↔
            EvalStmt rtEnv (env.set sym (.buf b)) s body o :=
        fun sym body hlt b s o =>
          (ih (sizeOf body) hlt).1 (te.bindBuf sym) (env.set sym (.buf b)) s body o le_rfl
            (intBufEnvOk_bindBuf hOk sym b)
      cases s with
      | nop => rfl
      | callStmt opId inSyms outSyms sc attrs =>
        have hSc := simplifyExprList_eval_eq hOk rtEnv.exprFns (fun _ => true) st sc
        constructor
        · intro h; cases h with
          | call_ok h1 h2 h3 h4 h5 => rw [hSc] at h3; exact EvalStmt.call_ok h1 h2 h3 h4 h5
          | call_fail h1 h2 h3 h4 h5 h6 => rw [hSc] at h3; exact EvalStmt.call_fail h1 h2 h3 h4 h5 h6
        · intro h; cases h with
          | call_ok h1 h2 h3 h4 h5 => rw [← hSc] at h3; exact EvalStmt.call_ok h1 h2 h3 h4 h5
          | call_fail h1 h2 h3 h4 h5 h6 => rw [← hSc] at h3; exact EvalStmt.call_fail h1 h2 h3 h4 h5 h6
      | copyStmt cid src srcX dst dstX pad? =>
        constructor
        · intro h; cases h with
          | copy_ok h1 h2 h3 h4 =>
            rw [simplifyExprList_execCopyStmt_eq hOk] at h4; exact EvalStmt.copy_ok h1 h2 h3 h4
        · intro h; cases h with
          | copy_ok h1 h2 h3 h4 =>
            rw [← simplifyExprList_execCopyStmt_eq hOk] at h4; exact EvalStmt.copy_ok h1 h2 h3 h4
      | letStmt lets body isCl isCo maxS =>
        exact simplifyStmt_eval_let_case hOk fun te' env' s o hOk' =>
          (ih (sizeOf body) (by simp at hle; omega)).1 te' env' s body o le_rfl hOk'
      | block ss =>
        simp only [simplifyStmt, evalStmt_blockOf_iff]
        rw [(ih (sizeOf ss) (by simp at hle; omega)).2 te env st ss out le_rfl hOk]
        exact ⟨EvalStmt.block, fun h => by cases h with | block hs => exact hs⟩
      | loop sym mw bounds step? body =>
        exact simplifyStmt_eval_loop_case hOk fun i s o =>
          (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindInt sym)
            (env.set sym (.int i)) s body o le_rfl (intBufEnvOk_bindInt hOk sym i)
      | allocate sym storage elemSize dims body =>
        exact simplifyStmt_eval_allocate_case hOk (hBufB sym body (by simp at hle; omega))
      | makeBuffer sym base? elemSize? dims body =>
        exact simplifyStmt_eval_makeBuffer_case hOk (hBufB sym body (by simp at hle; omega))
      | cloneBuffer sym src body =>
        have hB := hBufB sym body (by simp at hle; omega)
        constructor
        · intro h; cases h with | cloneBuffer h1 h2 => exact EvalStmt.cloneBuffer h1 ((hB _ _ _).mp h2)
        · intro h; cases h with | cloneBuffer h1 h2 => exact EvalStmt.cloneBuffer h1 ((hB _ _ _).mpr h2)
      | cropBuffer sym src bounds body =>
        have hC := simplifyOptIntervalList_eval_eq hOk rtEnv.exprFns (fun _ => true) st bounds
        have hB := hBufB sym body (by simp at hle; omega)
        constructor
        · intro h; cases h with
          | cropBuffer h1 h2 h3 => rw [hC] at h2; exact EvalStmt.cropBuffer h1 h2 ((hB _ _ _).mp h3)
        · intro h; cases h with
          | cropBuffer h1 h2 h3 => rw [← hC] at h2; exact EvalStmt.cropBuffer h1 h2 ((hB _ _ _).mpr h3)
      | cropDim sym src dim bounds body =>
        have hB := hBufB sym body (by simp at hle; omega)
        constructor
        · intro h; cases h with
          | cropDim h1 h2 h3 =>
            rw [simplifyIntervalExpr_evalWithDefault_eq hOk] at h2
            exact EvalStmt.cropDim h1 h2 ((hB _ _ _).mp h3)
        · intro h; cases h with
          | cropDim h1 h2 h3 =>
            rw [← simplifyIntervalExpr_evalWithDefault_eq hOk] at h2
            exact EvalStmt.cropDim h1 h2 ((hB _ _ _).mpr h3)
      | sliceBuffer sym src atCoords body =>
        have hS := simplifyOptExprList_eval_eq hOk rtEnv.exprFns (fun _ => true) st atCoords
        have hB := hBufB sym body (by simp at hle; omega)
        constructor
        · intro h; cases h with
          | sliceBuffer h1 h2 h3 => rw [hS] at h2; exact EvalStmt.sliceBuffer h1 h2 ((hB _ _ _).mp h3)
        · intro h; cases h with
          | sliceBuffer h1 h2 h3 => rw [← hS] at h2; exact EvalStmt.sliceBuffer h1 h2 ((hB _ _ _).mpr h3)
      | sliceDim sym src dim atCoord body =>
        have hS : evalIntExpr rtEnv.exprFns (fun _ => true) env st (simplifyExpr te atCoord) =
            evalIntExpr rtEnv.exprFns (fun _ => true) env st atCoord := by
          simp [evalIntExpr, simplifyExpr_evalExpr_eq hOk]
        have hB := hBufB sym body (by simp at hle; omega)
        constructor
        · intro h; cases h with
          | sliceDim h1 h2 h3 => rw [hS] at h2; exact EvalStmt.sliceDim h1 h2 ((hB _ _ _).mp h3)
        · intro h; cases h with
          | sliceDim h1 h2 h3 => rw [← hS] at h2; exact EvalStmt.sliceDim h1 h2 ((hB _ _ _).mpr h3)
      | transpose sym src dims body =>
        have hB := hBufB sym body (by simp at hle; omega)
        constructor
        · intro h; cases h with | transpose h1 h2 => exact EvalStmt.transpose h1 ((hB _ _ _).mp h2)
        · intro h; cases h with | transpose h1 h2 => exact EvalStmt.transpose h1 ((hB _ _ _).mpr h2)
      | async sym? task body =>
        have hT := fun o => (ih (sizeOf task) (by simp at hle; omega)).1 te env st task o le_rfl hOk
        have hOkB : IntBufEnvOk (match (generalizing := false) sym? with | some v => te.bindUnknown v | none => te)
            (match (generalizing := false) sym? with | some v => env.set v (.task ⟨0⟩) | none => env) := by
          cases sym? with | none => exact hOk | some v => exact intBufEnvOk_bindUnknown hOk v (.task ⟨0⟩)
        have hB := fun s o => (ih (sizeOf body) (by simp at hle; omega)).1 _ _ s body o le_rfl hOkB
        constructor
        · intro h; cases h with | async_seq h1 h2 => exact EvalStmt.async_seq ((hT _).mp h1) ((hB _ _).mp h2)
        · intro h; cases h with | async_seq h1 h2 => exact EvalStmt.async_seq ((hT _).mpr h1) ((hB _ _).mpr h2)
      | check cond => exact simplifyStmt_eval_check_case hOk
    · intro te env st ss out hle hOk
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [simplifyStmtList, evalStmts_pushSimpStmt_iff]
        have hs := fun o => (ih (sizeOf s) (by simp at hle; omega)).1 te env st s o le_rfl hOk
        have hr := fun s1 o => (ih (sizeOf rest) (by simp at hle; omega)).2 te env s1 rest o le_rfl hOk
        constructor
        · intro h; cases h with
          | cons_ok h1 h2 => exact EvalStmts.cons_ok ((hs _).mp h1) ((hr _ _).mp h2)
          | cons_fail h1 => exact EvalStmts.cons_fail ((hs _).mp h1)
        · intro h; cases h with
          | cons_ok h1 h2 => exact EvalStmts.cons_ok ((hs _).mpr h1) ((hr _ _).mpr h2)
          | cons_fail h1 => exact EvalStmts.cons_fail ((hs _).mpr h1)

/-- Exact bidirectional sequential semantics equivalence for `simplifyStmt`. -/
theorem simplifyStmt_evalStmt_iff {rtEnv : RuntimeOpEnv} {te : TypeEnv} {env : Env}
    {st : RuntimeState} {s : Stmt} {out : EvalOutcome} (hOk : IntBufEnvOk te env) :
    EvalStmt rtEnv env st (simplifyStmt te s) out ↔ EvalStmt rtEnv env st s out :=
  (simplifyStmt_eval_all rtEnv (sizeOf s)).1 te env st s out le_rfl hOk

end Slinky.Builder
