/-
Pure-sequential guards, syntactic helpers, aliasInPlace algorithm, and syntactic preservation.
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
public import Slinky.Builder.Alias.Valid
public import Slinky.Builder.LowerCopy

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure-Sequential Guards, Syntactic Helpers & `aliasInPlace` Algorithm -/

def varIn (vs : List Var) (v : Var) : Bool :=
  vs.any (· == v)

@[simp]
theorem varIn_eq_true {vs : List Var} {v : Var} : varIn vs v = true ↔ v ∈ vs := by
  unfold varIn
  simp only [List.any_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨w, hw, rfl⟩; exact hw
  · intro hv; exact ⟨v, hv, rfl⟩

@[simp]
theorem varIn_eq_false {vs : List Var} {v : Var} : varIn vs v = false ↔ v ∉ vs := by
  cases h : varIn vs v with
  | false => simp [← varIn_eq_true, h]
  | true => simp [varIn_eq_true.mp h]

def isPureOptExpr : Option Expr → Bool
  | none => true
  | some e => isPureExpr e

def isPureIntervalExpr (iv : IntervalExpr) : Bool :=
  isPureOptExpr iv.min && isPureOptExpr iv.max

def isPureDimExpr (de : DimExpr) : Bool :=
  isPureIntervalExpr de.bounds && isPureOptExpr de.stride && isPureOptExpr de.foldFactor

/- Whether `s` contains only pure expressions (`isPureExpr = true`) and no `Stmt.async`.
   Every `Stmt` emitted by Stage 4 (`Emit.lean`) satisfies `stmtIsPureSeq s = true`. -/
mutual

def stmtIsPureSeq : Stmt → Bool
  | .nop => true
  | .callStmt _ _ _ scalars _ => isPureExprList scalars
  | .copyStmt _ _ srcX _ _ _ => isPureExprList srcX
  | .letStmt lets body _ _ _ => isPureExprLets lets && stmtIsPureSeq body
  | .block stmts => stmtListIsPureSeq stmts
  | .loop _ mw bounds step? body =>
    isPureExpr mw && isPureIntervalExpr bounds && isPureOptExpr step? && stmtIsPureSeq body
  | .allocate _ _ elemSize dims body =>
    isPureExpr elemSize && dims.all isPureDimExpr && stmtIsPureSeq body
  | .makeBuffer _ base? elemSize? dims body =>
    isPureOptExpr base? && isPureOptExpr elemSize? && dims.all isPureDimExpr && stmtIsPureSeq body
  | .cloneBuffer _ _ body => stmtIsPureSeq body
  | .cropBuffer _ _ bounds body => bounds.all isPureIntervalExpr && stmtIsPureSeq body
  | .cropDim _ _ _ bounds body => isPureIntervalExpr bounds && stmtIsPureSeq body
  | .sliceBuffer _ _ atCoords body => isPureExprOptList atCoords && stmtIsPureSeq body
  | .sliceDim _ _ _ atCoord body => isPureExpr atCoord && stmtIsPureSeq body
  | .transpose _ _ _ body => stmtIsPureSeq body
  | .async _ _ _ => false
  | .check cond => isPureExpr cond

def stmtListIsPureSeq : List Stmt → Bool
  | [] => true
  | s :: rest => stmtIsPureSeq s && stmtListIsPureSeq rest

end

theorem stmtIsPureSeq_call (opId : OpId) (ins outs : List Var) (scalars : List Expr) (attrs : CallAttrs) :
    stmtIsPureSeq (.callStmt opId ins outs scalars attrs) = isPureExprList scalars := rfl

theorem stmtIsPureSeq_let (lets : List (Var × Expr)) (body : Stmt) (isCl isCo : Bool) (maxS : Option Nat) :
    stmtIsPureSeq (.letStmt lets body isCl isCo maxS) = (isPureExprLets lets && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_block (stmts : List Stmt) :
    stmtIsPureSeq (.block stmts) = stmtListIsPureSeq stmts := rfl

theorem stmtIsPureSeq_loop (sym : Var) (mw : Expr) (bounds : IntervalExpr) (step? : Option Expr) (body : Stmt) :
    stmtIsPureSeq (.loop sym mw bounds step? body) =
      (isPureExpr mw && isPureIntervalExpr bounds && isPureOptExpr step? && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_allocate (sym : Var) (st : MemoryType) (es : Expr) (dims : List DimExpr) (body : Stmt) :
    stmtIsPureSeq (.allocate sym st es dims body) =
      (isPureExpr es && dims.all isPureDimExpr && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_makeBuffer (sym : Var) (base? es? : Option Expr) (dims : List DimExpr) (body : Stmt) :
    stmtIsPureSeq (.makeBuffer sym base? es? dims body) =
      (isPureOptExpr base? && isPureOptExpr es? && dims.all isPureDimExpr && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_cloneBuffer (sym src : Var) (body : Stmt) :
    stmtIsPureSeq (.cloneBuffer sym src body) = stmtIsPureSeq body := rfl

theorem stmtIsPureSeq_cropBuffer (sym src : Var) (bounds : BoxExpr) (body : Stmt) :
    stmtIsPureSeq (.cropBuffer sym src bounds body) =
      (bounds.all isPureIntervalExpr && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_cropDim (sym src : Var) (dim : Nat) (bounds : IntervalExpr) (body : Stmt) :
    stmtIsPureSeq (.cropDim sym src dim bounds body) =
      (isPureIntervalExpr bounds && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_sliceBuffer (sym src : Var) (atCoords : List (Option Expr)) (body : Stmt) :
    stmtIsPureSeq (.sliceBuffer sym src atCoords body) =
      (isPureExprOptList atCoords && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_sliceDim (sym src : Var) (dim : Nat) (atCoord : Expr) (body : Stmt) :
    stmtIsPureSeq (.sliceDim sym src dim atCoord body) =
      (isPureExpr atCoord && stmtIsPureSeq body) := rfl

theorem stmtIsPureSeq_transpose (sym src : Var) (perm : List (Option Nat)) (body : Stmt) :
    stmtIsPureSeq (.transpose sym src perm body) = stmtIsPureSeq body := rfl

def exprMentionsAnyVar (vs : List Var) (e : Expr) : Bool :=
  vs.any (fun v => exprMentionsVar v e)

def optExprMentionsAny (vs : List Var) : Option Expr → Bool
  | none => false
  | some e => exprMentionsAnyVar vs e

def exprListMentionsAny (vs : List Var) (es : List Expr) : Bool :=
  vs.any (fun v => exprMentionsVarList v es)

def exprOptListMentionsAny (vs : List Var) (es : List (Option Expr)) : Bool :=
  vs.any (fun v => exprMentionsVarOptList v es)

def exprLetsMentionsAny (vs : List Var) (lets : List (Var × Expr)) : Bool :=
  vs.any (fun v => exprMentionsVarLets v lets)

def intervalMentionsAny (vs : List Var) (iv : IntervalExpr) : Bool :=
  vs.any (fun v => intervalMentionsVar v iv)

def dimExprMentionsAny (vs : List Var) (de : DimExpr) : Bool :=
  vs.any (fun v => dimExprMentionsVar v de)

def stmtMentionsAny (vs : List Var) (s : Stmt) : Bool :=
  vs.any (fun v => stmtMentionsVar v s)

def stmtListMentionsAny (vs : List Var) (ss : List Stmt) : Bool :=
  vs.any (fun v => stmtListMentionsVar v ss)

/- Syntactic check ensuring no variable in `tracked` (or any view derived from `tracked`)
   escapes via `transpose`, `makeBuffer`, or `letStmt`, preserving `BufMaskOk` and
   `MaskedIdsTracked` in `after`. -/
mutual

def stmtNoMaskEscape (tracked : List Var) : Stmt → Bool
  | .nop => true
  | .callStmt _ _ _ _ _ => true
  | .copyStmt _ _ _ _ _ _ => true
  | .check _ => true
  | .letStmt lets body isCl _ _ =>
    !exprLetsMentionsAny tracked lets &&
    let tracked' := if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v))
    stmtNoMaskEscape tracked' body
  | .block stmts => stmtListNoMaskEscape tracked stmts
  | .loop sym _ _ _ body =>
    stmtNoMaskEscape (tracked.filter (· != sym)) body
  | .allocate sym _ _ _ body =>
    stmtNoMaskEscape (tracked.filter (· != sym)) body
  | .makeBuffer sym base? _ _ body =>
    !optExprMentionsAny tracked base? &&
    stmtNoMaskEscape (tracked.filter (· != sym)) body
  | .cloneBuffer sym src body
  | .cropBuffer sym src _ body
  | .cropDim sym src _ _ body
  | .sliceBuffer sym src _ body
  | .sliceDim sym src _ _ body =>
    let tracked' :=
      if varIn tracked src then sym :: tracked.filter (· != sym)
      else tracked.filter (· != sym)
    stmtNoMaskEscape tracked' body
  | .transpose sym src _ body =>
    !varIn tracked src && stmtNoMaskEscape (tracked.filter (· != sym)) body
  | .async _ _ _ => false

def stmtListNoMaskEscape (tracked : List Var) : List Stmt → Bool
  | [] => true
  | s :: rest => stmtNoMaskEscape tracked s && stmtListNoMaskEscape tracked rest

end

theorem stmtNoMaskEscape_let (tracked : List Var) (lets : List (Var × Expr)) (body : Stmt)
    (isCl isCo : Bool) (maxS : Option Nat) :
    stmtNoMaskEscape tracked (.letStmt lets body isCl isCo maxS) =
      (!exprLetsMentionsAny tracked lets &&
       stmtNoMaskEscape (if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v))) body) := rfl

theorem stmtNoMaskEscape_block (tracked : List Var) (stmts : List Stmt) :
    stmtNoMaskEscape tracked (.block stmts) = stmtListNoMaskEscape tracked stmts := rfl

theorem stmtNoMaskEscape_loop (tracked : List Var) (sym : Var) (mw : Expr) (bounds : IntervalExpr)
    (step? : Option Expr) (body : Stmt) :
    stmtNoMaskEscape tracked (.loop sym mw bounds step? body) =
      stmtNoMaskEscape (tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_allocate (tracked : List Var) (sym : Var) (st : MemoryType) (es : Expr)
    (dims : List DimExpr) (body : Stmt) :
    stmtNoMaskEscape tracked (.allocate sym st es dims body) =
      stmtNoMaskEscape (tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_makeBuffer (tracked : List Var) (sym : Var) (base? es? : Option Expr)
    (dims : List DimExpr) (body : Stmt) :
    stmtNoMaskEscape tracked (.makeBuffer sym base? es? dims body) =
      (!optExprMentionsAny tracked base? && stmtNoMaskEscape (tracked.filter (· != sym)) body) := rfl

theorem stmtNoMaskEscape_cloneBuffer (tracked : List Var) (sym src : Var) (body : Stmt) :
    stmtNoMaskEscape tracked (.cloneBuffer sym src body) =
      stmtNoMaskEscape (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_cropBuffer (tracked : List Var) (sym src : Var) (bounds : BoxExpr) (body : Stmt) :
    stmtNoMaskEscape tracked (.cropBuffer sym src bounds body) =
      stmtNoMaskEscape (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_cropDim (tracked : List Var) (sym src : Var) (dim : Nat) (bounds : IntervalExpr) (body : Stmt) :
    stmtNoMaskEscape tracked (.cropDim sym src dim bounds body) =
      stmtNoMaskEscape (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_sliceBuffer (tracked : List Var) (sym src : Var) (atCoords : List (Option Expr)) (body : Stmt) :
    stmtNoMaskEscape tracked (.sliceBuffer sym src atCoords body) =
      stmtNoMaskEscape (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_sliceDim (tracked : List Var) (sym src : Var) (dim : Nat) (atCoord : Expr) (body : Stmt) :
    stmtNoMaskEscape tracked (.sliceDim sym src dim atCoord body) =
      stmtNoMaskEscape (if varIn tracked src then sym :: tracked.filter (· != sym) else tracked.filter (· != sym)) body := rfl

theorem stmtNoMaskEscape_transpose (tracked : List Var) (sym src : Var) (perm : List (Option Nat)) (body : Stmt) :
    stmtNoMaskEscape tracked (.transpose sym src perm body) =
      (!varIn tracked src && stmtNoMaskEscape (tracked.filter (· != sym)) body) := rfl

/-- How an eliminated `allocate B` is rewritten to alias `A`. -/
inductive InPlaceKind where
  | clone
  | crop (bounds : BoxExpr)
  deriving Repr

/-- Per-dimension sub-box compatibility check for `.crop` in-place reuse:
    both dims are unfolded with default stride `none` and bounded pure intervals
    satisfying `loA ≤ loB ≤ hiB ≤ hiA`. -/
def checkDimCropCompat (dA dB : DimExpr) : Bool :=
  dA.stride.isNone && dA.foldFactor.isNone &&
  dB.stride.isNone && dB.foldFactor.isNone &&
  match dA.bounds.min, dA.bounds.max, dB.bounds.min, dB.bounds.max with
  | some loA, some hiA, some loB, some hiB =>
    proveLe loA loB && proveLe hiB hiA && proveLe loB hiB
  | _, _, _, _ => false

/-- Repeatedly peel redundant outer self-empty-guard wrappers (`guardEmpty (guardEmpty iv) ≡ guardEmpty iv`)
    while preserving exact pointwise `evalDimExpr` semantics. -/
def stripIdemEmptyGuardAux : Nat → IntervalExpr → IntervalExpr
  | 0, iv => iv
  | fuel + 1, iv =>
    match isSelfEmptyGuard? iv with
    | some (lo, hi) =>
      match isSelfEmptyGuard? ⟨some lo, some hi⟩ with
      | some _ => stripIdemEmptyGuardAux fuel ⟨some lo, some hi⟩
      | none => iv
    | none => iv

def intervalExprEquiv (a b : IntervalExpr) : Bool :=
  intervalExprBeq (stripIdemEmptyGuardAux 16 a) (stripIdemEmptyGuardAux 16 b)

def dimExprEquiv (a b : DimExpr) : Bool :=
  intervalExprEquiv a.bounds b.bounds &&
  optExprBeq a.stride b.stride &&
  optExprBeq a.foldFactor b.foldFactor

def dimExprListEquiv : List DimExpr → List DimExpr → Bool
  | [], [] => true
  | a :: ar, b :: br => dimExprEquiv a b && dimExprListEquiv ar br
  | _, _ => false

/-- Check whether `allocate B storageB esB dimsB` can safely reuse `allocate A storageA esA dimsA`
    when `shadowed` variables have been bound between `A` and `B`. -/
def checkInPlaceCompat (storageA : MemoryType) (esA : Expr) (dimsA : List DimExpr)
    (storageB : MemoryType) (esB : Expr) (dimsB : List DimExpr)
    (shadowed : List Var) : Option InPlaceKind :=
  if storageA == storageB && exprBeq esA esB &&
     isPureExpr esA && dimsA.all isPureDimExpr && dimsB.all isPureDimExpr &&
     !exprMentionsAnyVar shadowed esA &&
     !dimsA.any (dimExprMentionsAny shadowed) &&
     !dimsB.any (dimExprMentionsAny shadowed) then
    if dimsA.all (fun d => d.stride.isNone) && dimExprListEquiv dimsB dimsA then
      some .clone
    else if dimsA.length == dimsB.length &&
            (dimsA.zip dimsB).all (fun (dA, dB) => checkDimCropCompat dA dB) then
      some (.crop (dimsB.map (·.bounds)))
    else
      none
  else
    none

/-- Check whether `callStmt opId inSyms outSyms _ attrs` is a valid in-place transition point
    from `aliasesA` to `aliasesB`. -/
def checkCallForInPlace (aliasesA aliasesB : List Var)
    (inSyms outSyms : List Var) (attrs : CallAttrs) : Bool :=
  !outSyms.any (varIn aliasesA) &&
  !inSyms.any (varIn aliasesB) &&
  inSyms.any (varIn aliasesA) &&
  match (outSyms.zipIdx).filter (fun (v, _) => varIn aliasesB v) with
  | [(_, j0)] =>
    (inSyms.zipIdx).all fun (v, i) =>
      if varIn aliasesA v then attrs.allowsInPlace j0 i inSyms.length else true
  | _ => false

/-- Scan a statement list (`Stmt.block`) for a valid in-place split `before ++ [callStmt] ++ after`:
    `before` never mentions `aliasesB`, `callStmt` satisfies `checkCallForInPlace`, and `after`
    never mentions `aliasesA` and does not let `aliasesB` escape the written-region mask. -/
def checkStmtsForInPlace (aliasesA aliasesB : List Var) : List Stmt → Bool
  | [] => false
  | s :: rest =>
    match s with
    | .callStmt _ inSyms outSyms scalars attrs =>
      if checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs &&
         !exprListMentionsAny aliasesB scalars &&
         !stmtListMentionsAny aliasesA rest &&
         stmtListNoMaskEscape aliasesB rest then
        true
      else if !stmtMentionsAny aliasesB s then
        checkStmtsForInPlace aliasesA aliasesB rest
      else
        false
    | _ =>
      if !stmtMentionsAny aliasesB s then
        checkStmtsForInPlace aliasesA aliasesB rest
      else
        false

/-- Verify that `bodyB` (walking any enclosing pure buffer-declaration wrappers down to a
    `Stmt.block` or bare `callStmt`) cleanly separates `before` (no `B`), in-place `callStmt`,
    and `after` (no `A` aliases, no mask escape on `B` aliases). -/
def checkBodyBForInPlace (aliasesA aliasesB : List Var) : Stmt → Bool
  | .callStmt _ inSyms outSyms scalars attrs =>
    checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs &&
    !exprListMentionsAny aliasesB scalars
  | .block stmts =>
    checkStmtsForInPlace aliasesA aliasesB stmts
  | .allocate sym _ es dims body =>
    !varIn aliasesA sym && !varIn aliasesB sym &&
    !exprMentionsAnyVar aliasesB es && !dims.any (dimExprMentionsAny aliasesB) &&
    checkBodyBForInPlace aliasesA aliasesB body
  | .makeBuffer sym base? es? dims body =>
    !varIn aliasesA sym && !varIn aliasesB sym &&
    !optExprMentionsAny aliasesB base? && !optExprMentionsAny aliasesB es? &&
    !dims.any (dimExprMentionsAny aliasesB) &&
    !optExprMentionsAny aliasesA base? &&
    checkBodyBForInPlace aliasesA aliasesB body
  | .cloneBuffer sym src body =>
    if varIn aliasesA src then
      !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
    else if varIn aliasesB src then
      !varIn aliasesA sym && checkBodyBForInPlace aliasesA (sym :: aliasesB.filter (· != sym)) body
    else
      !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body
  | .cropBuffer sym src bounds body =>
    !varIn aliasesB src && !bounds.any (intervalMentionsAny aliasesB) &&
    if varIn aliasesA src then
      !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
    else
      !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body
  | .cropDim sym src _ bounds body =>
    !varIn aliasesB src && !intervalMentionsAny aliasesB bounds &&
    if varIn aliasesA src then
      !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
    else
      !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body
  | .sliceBuffer sym src atCoords body =>
    !varIn aliasesB src && !exprOptListMentionsAny aliasesB atCoords &&
    if varIn aliasesA src then
      !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
    else
      !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body
  | .sliceDim sym src _ atCoord body =>
    !varIn aliasesB src && !exprMentionsAnyVar aliasesB atCoord &&
    if varIn aliasesA src then
      !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
    else
      !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body
  | .transpose sym src _ body =>
    !varIn aliasesB src &&
    if varIn aliasesA src then
      !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
    else
      !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body
  | .letStmt lets body isCl _ _ =>
    !isCl &&
    !lets.any (fun (w, _) => varIn aliasesA w || varIn aliasesB w) &&
    !exprLetsMentionsAny aliasesA lets && !exprLetsMentionsAny aliasesB lets &&
    checkBodyBForInPlace aliasesA aliasesB body
  | _ => false

/-- Search the wrapper chain directly inside `allocate symA storageA esA dimsA` for ONE eligible
    same-scope `allocate symB` to rewrite into `cloneBuffer symB symA` or `cropBuffer symB symA`. -/
def tryAliasTarget (symA : Var) (storageA : MemoryType) (esA : Expr) (dimsA : List DimExpr)
    (aliasesA shadowed : List Var) : Stmt → Option Stmt
  | .allocate symB storageB esB dimsB bodyB =>
    let direct : Option Stmt :=
      if !varIn aliasesA symB && !varIn shadowed symB then
        match checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed with
        | some .clone =>
          if checkBodyBForInPlace aliasesA [symB] bodyB then
            some (.cloneBuffer symB symA bodyB)
          else none
        | some (.crop bounds) =>
          if checkBodyBForInPlace aliasesA [symB] bodyB then
            some (.cropBuffer symB symA bounds bodyB)
          else none
        | none => none
      else none
    match direct with
    | some s' => some s'
    | none =>
      if symB == symA then none
      else
        (tryAliasTarget symA storageA esA dimsA
          (aliasesA.filter (· != symB)) (symB :: shadowed) bodyB).map
          (.allocate symB storageB esB dimsB)
  | .makeBuffer sym base? es? dims body =>
    if sym == symA || optExprMentionsAny aliasesA base? then none
    else
      (tryAliasTarget symA storageA esA dimsA
        (aliasesA.filter (· != sym)) (sym :: shadowed) body).map
        (.makeBuffer sym base? es? dims)
  | .cloneBuffer sym src body =>
    if sym == symA then none
    else
      let aliasesA' :=
        if varIn aliasesA src then sym :: aliasesA.filter (· != sym)
        else aliasesA.filter (· != sym)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (sym :: shadowed) body).map
        (.cloneBuffer sym src)
  | .cropBuffer sym src bounds body =>
    if sym == symA then none
    else
      let aliasesA' :=
        if varIn aliasesA src then sym :: aliasesA.filter (· != sym)
        else aliasesA.filter (· != sym)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (sym :: shadowed) body).map
        (.cropBuffer sym src bounds)
  | .cropDim sym src dim bounds body =>
    if sym == symA then none
    else
      let aliasesA' :=
        if varIn aliasesA src then sym :: aliasesA.filter (· != sym)
        else aliasesA.filter (· != sym)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (sym :: shadowed) body).map
        (.cropDim sym src dim bounds)
  | .sliceBuffer sym src atCoords body =>
    if sym == symA then none
    else
      let aliasesA' :=
        if varIn aliasesA src then sym :: aliasesA.filter (· != sym)
        else aliasesA.filter (· != sym)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (sym :: shadowed) body).map
        (.sliceBuffer sym src atCoords)
  | .sliceDim sym src dim atCoord body =>
    if sym == symA then none
    else
      let aliasesA' :=
        if varIn aliasesA src then sym :: aliasesA.filter (· != sym)
        else aliasesA.filter (· != sym)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (sym :: shadowed) body).map
        (.sliceDim sym src dim atCoord)
  | .transpose sym src perm body =>
    if sym == symA then none
    else
      let aliasesA' :=
        if varIn aliasesA src then sym :: aliasesA.filter (· != sym)
        else aliasesA.filter (· != sym)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (sym :: shadowed) body).map
        (.transpose sym src perm)
  | .letStmt lets body isCl isCo maxS =>
    if isCl || lets.any (fun (w, _) => w == symA) || exprLetsMentionsAny aliasesA lets then none
    else
      let boundVars := lets.map Prod.fst
      let aliasesA' := aliasesA.filter (fun v => !varIn boundVars v)
      (tryAliasTarget symA storageA esA dimsA aliasesA' (boundVars ++ shadowed) body).map
        (fun b' => .letStmt lets b' isCl isCo maxS)
  | _ => none

/- Single-step in-place rewrite eliminating at most one `Stmt.allocate` anywhere in `s`. -/
mutual

def aliasInPlaceStep : Stmt → Option Stmt
  | .allocate sym storage es dims body =>
    match tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' => some (.allocate sym storage es dims body')
    | none => (aliasInPlaceStep body).map (.allocate sym storage es dims)
  | .letStmt lets body isCl isCo maxS =>
    (aliasInPlaceStep body).map (fun b' => .letStmt lets b' isCl isCo maxS)
  | .block stmts =>
    (aliasInPlaceStepList stmts).map .block
  | .loop sym mw bounds step? body =>
    (aliasInPlaceStep body).map (.loop sym mw bounds step?)
  | .makeBuffer sym base? es? dims body =>
    (aliasInPlaceStep body).map (.makeBuffer sym base? es? dims)
  | .cloneBuffer sym src body =>
    (aliasInPlaceStep body).map (.cloneBuffer sym src)
  | .cropBuffer sym src bounds body =>
    (aliasInPlaceStep body).map (.cropBuffer sym src bounds)
  | .cropDim sym src dim bounds body =>
    (aliasInPlaceStep body).map (.cropDim sym src dim bounds)
  | .sliceBuffer sym src atCoords body =>
    (aliasInPlaceStep body).map (.sliceBuffer sym src atCoords)
  | .sliceDim sym src dim atCoord body =>
    (aliasInPlaceStep body).map (.sliceDim sym src dim atCoord)
  | .transpose sym src perm body =>
    (aliasInPlaceStep body).map (.transpose sym src perm)
  | _ => none

def aliasInPlaceStepList : List Stmt → Option (List Stmt)
  | [] => none
  | s :: rest =>
    match aliasInPlaceStep s with
    | some s' => some (s' :: rest)
    | none => (aliasInPlaceStepList rest).map (s :: ·)

end

/- Count `Stmt.allocate` nodes in `s` (fuel bound for `aliasInPlace`). -/
mutual

def countAllocates : Stmt → Nat
  | .allocate _ _ _ _ body => 1 + countAllocates body
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .makeBuffer _ _ _ _ body
  | .cloneBuffer _ _ body | .cropBuffer _ _ _ body | .cropDim _ _ _ _ body
  | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body | .transpose _ _ _ body =>
    countAllocates body
  | .block stmts => countAllocatesList stmts
  | .async _ task body => countAllocates task + countAllocates body
  | _ => 0

def countAllocatesList : List Stmt → Nat
  | [] => 0
  | s :: rest => countAllocates s + countAllocatesList rest

end

def aliasInPlaceLoop : Nat → Stmt → Stmt
  | 0, s => s
  | fuel + 1, s =>
    match aliasInPlaceStep s with
    | some s' => aliasInPlaceLoop fuel s'
    | none => s

/-- Top-level verified in-place buffer reuse pass (`alias_in_place` in `optimizations.cc`).
    Iterates `aliasInPlaceStep` to a fixed point, eliminating chains `A → B → C`. -/
def aliasInPlace (s : Stmt) : Stmt :=
  if stmtIsPureSeq s then aliasInPlaceLoop (countAllocates s) s else s

/-! #### Syntactic Preservation Properties of `aliasInPlace` -/

/- Every `Stmt.callStmt` appearing in `s` corresponds to a `.call` func in `spec.funcs`. -/
mutual

def AllCallsInSpec (spec : PipelineSpec) : Stmt → Prop
  | .nop | .copyStmt _ _ _ _ _ _ | .check _ => True
  | .callStmt opId _ _ _ attrs =>
    ∃ f ∈ spec.funcs, ∃ scalarExprs, f.kind = .call opId scalarExprs attrs
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body
  | .transpose _ _ _ body => AllCallsInSpec spec body
  | .block stmts => AllCallsInSpecList spec stmts
  | .async _ task body => AllCallsInSpec spec task ∧ AllCallsInSpec spec body

def AllCallsInSpecList (spec : PipelineSpec) : List Stmt → Prop
  | [] => True
  | s :: rest => AllCallsInSpec spec s ∧ AllCallsInSpecList spec rest

end

theorem allCallsInSpec_let (spec : PipelineSpec) (lets : List (Var × Expr)) (body : Stmt)
    (isCl isCo : Bool) (maxS : Option Nat) :
    AllCallsInSpec spec (.letStmt lets body isCl isCo maxS) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_block (spec : PipelineSpec) (stmts : List Stmt) :
    AllCallsInSpec spec (.block stmts) = AllCallsInSpecList spec stmts := rfl

theorem allCallsInSpec_loop (spec : PipelineSpec) (sym : Var) (mw : Expr) (bounds : IntervalExpr)
    (step? : Option Expr) (body : Stmt) :
    AllCallsInSpec spec (.loop sym mw bounds step? body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_allocate (spec : PipelineSpec) (sym : Var) (st : MemoryType) (es : Expr)
    (dims : List DimExpr) (body : Stmt) :
    AllCallsInSpec spec (.allocate sym st es dims body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_makeBuffer (spec : PipelineSpec) (sym : Var) (base? es? : Option Expr)
    (dims : List DimExpr) (body : Stmt) :
    AllCallsInSpec spec (.makeBuffer sym base? es? dims body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_cloneBuffer (spec : PipelineSpec) (sym src : Var) (body : Stmt) :
    AllCallsInSpec spec (.cloneBuffer sym src body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_cropBuffer (spec : PipelineSpec) (sym src : Var) (bounds : BoxExpr) (body : Stmt) :
    AllCallsInSpec spec (.cropBuffer sym src bounds body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_cropDim (spec : PipelineSpec) (sym src : Var) (dim : Nat)
    (bounds : IntervalExpr) (body : Stmt) :
    AllCallsInSpec spec (.cropDim sym src dim bounds body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_sliceBuffer (spec : PipelineSpec) (sym src : Var)
    (atCoords : List (Option Expr)) (body : Stmt) :
    AllCallsInSpec spec (.sliceBuffer sym src atCoords body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_sliceDim (spec : PipelineSpec) (sym src : Var) (dim : Nat)
    (atCoord : Expr) (body : Stmt) :
    AllCallsInSpec spec (.sliceDim sym src dim atCoord body) = AllCallsInSpec spec body := rfl

theorem allCallsInSpec_transpose (spec : PipelineSpec) (sym src : Var)
    (perm : List (Option Nat)) (body : Stmt) :
    AllCallsInSpec spec (.transpose sym src perm body) = AllCallsInSpec spec body := rfl

theorem boxExprMaxVarId_map_bounds_le (dims : List DimExpr) (m0 : Nat) :
    boxExprMaxVarId (dims.map (·.bounds)) ≤
      dims.foldl (fun acc de => max acc (dimExprMaxVarId de)) m0 := by
  unfold boxExprMaxVarId
  suffices ∀ (ds : List DimExpr) (a b : Nat), a ≤ b →
      (ds.map (·.bounds)).foldl (fun acc iv => max acc (intervalExprMaxVarId iv)) a ≤
      ds.foldl (fun acc de => max acc (dimExprMaxVarId de)) b from
    this dims 0 m0 (Nat.zero_le _)
  intro ds; induction ds with
  | nil => intro _ _ h; exact h
  | cons d rest ih =>
    intro a b hab
    simp only [List.map_cons, List.foldl_cons]
    apply ih
    have hD : intervalExprMaxVarId d.bounds ≤ dimExprMaxVarId d := by
      unfold dimExprMaxVarId; exact Nat.le_max_left _ _
    omega

theorem checkInPlaceCompat_crop_bounds {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {storageB : MemoryType} {esB : Expr} {dimsB : List DimExpr} {shadowed : List Var} {bounds : BoxExpr}
    (h : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed = some (.crop bounds)) :
    bounds = dimsB.map (·.bounds) := by
  unfold checkInPlaceCompat at h
  split at h
  · split at h
    · cases h
    · split at h
      · simp only [Option.some.injEq, InPlaceKind.crop.injEq] at h; exact h.symm
      · cases h
  · cases h

theorem tryAliasTarget_stmtMaxVarId_le (symA : Var) (storageA : MemoryType) (esA : Expr)
    (dimsA : List DimExpr) :
    ∀ (aliasesA shadowed : List Var) (s s' : Stmt),
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      stmtMaxVarId s' ≤ max symA.id (stmtMaxVarId s)
  | aliasesA, shadowed, .allocate symB storageB esB dimsB bodyB, s', h => by
    unfold tryAliasTarget at h
    dsimp only at h
    split at h
    · rename_i s0 hDir
      simp only [Option.some.injEq] at h; subst h
      split at hDir
      · cases hComp : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed with
        | none => simp [hComp] at hDir
        | some kind =>
          rw [hComp] at hDir
          cases kind with
          | clone =>
            dsimp only at hDir
            split at hDir
            · simp only [Option.some.injEq] at hDir; subst s0
              unfold stmtMaxVarId; dsimp only
              have hFoldGe : ∀ (ds : List DimExpr) (m : Nat), m ≤ ds.foldl (fun acc de => max acc (dimExprMaxVarId de)) m := by
                intro ds; induction ds with | nil => intro _; exact Nat.le_refl _ | cons _ _ ih => intro m; exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
              have := hFoldGe dimsB (max symB.id (exprMaxVarId esB))
              omega
            · cases hDir
          | crop bounds =>
            have hB := checkInPlaceCompat_crop_bounds hComp
            subst hB
            dsimp only at hDir
            split at hDir
            · simp only [Option.some.injEq] at hDir; subst s0
              unfold stmtMaxVarId; dsimp only
              have hFoldGe : ∀ (ds : List DimExpr) (m : Nat), m ≤ ds.foldl (fun acc de => max acc (dimExprMaxVarId de)) m := by
                intro ds; induction ds with | nil => intro _; exact Nat.le_refl _ | cons _ _ ih => intro m; exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
              have hBnd := boxExprMaxVarId_map_bounds_le dimsB (max symB.id (exprMaxVarId esB))
              have hGe := hFoldGe dimsB (max symB.id (exprMaxVarId esB))
              omega
            · cases hDir
      · cases hDir
    · split at h
      · cases h
      · rw [Option.map_eq_some_iff] at h
        rcases h with ⟨b', hb', rfl⟩
        have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ bodyB b' hb'
        unfold stmtMaxVarId; dsimp only; omega
  | aliasesA, shadowed, .makeBuffer sym base? es? dims body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; dsimp only; omega
  | aliasesA, shadowed, .cloneBuffer sym src body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; omega
  | aliasesA, shadowed, .cropBuffer sym src bounds body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; omega
  | aliasesA, shadowed, .cropDim sym src dim bounds body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; omega
  | aliasesA, shadowed, .sliceBuffer sym src atCoords body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; dsimp only; omega
  | aliasesA, shadowed, .sliceDim sym src dim atCoord body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; omega
  | aliasesA, shadowed, .transpose sym src perm body, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; omega
  | aliasesA, shadowed, .letStmt lets body isCl isCo maxS, s', h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := tryAliasTarget_stmtMaxVarId_le symA storageA esA dimsA _ _ body b' hb'
    unfold stmtMaxVarId; dsimp only; omega
  | _, _, .nop, _, h | _, _, .callStmt _ _ _ _ _, _, h | _, _, .copyStmt _ _ _ _ _ _, _, h
  | _, _, .block _, _, h | _, _, .loop _ _ _ _ _, _, h | _, _, .async _ _ _, _, h
  | _, _, .check _, _, h => by simp [tryAliasTarget] at h

theorem tryAliasTarget_preserves_pureSeq (symA : Var) (storageA : MemoryType) (esA : Expr)
    (dimsA : List DimExpr) :
    ∀ (aliasesA shadowed : List Var) (s s' : Stmt),
      stmtIsPureSeq s = true →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      stmtIsPureSeq s' = true
  | aliasesA, shadowed, .allocate symB storageB esB dimsB bodyB, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; dsimp only at h
    split at h
    · rename_i s0 hDir
      simp only [Option.some.injEq] at h; subst h
      split at hDir
      · cases hComp : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed with
        | none => simp [hComp] at hDir
        | some kind =>
          rw [hComp] at hDir
          cases kind with
          | clone =>
            dsimp only at hDir
            split at hDir
            · simp only [Option.some.injEq] at hDir; subst s0; exact hP.2
            · cases hDir
          | crop bounds =>
            have hB := checkInPlaceCompat_crop_bounds hComp
            subst hB
            dsimp only at hDir
            split at hDir
            · simp only [Option.some.injEq] at hDir; subst s0
              simp only [stmtIsPureSeq, Bool.and_eq_true]
              refine ⟨?_, hP.2⟩
              rw [List.all_eq_true] at hP ⊢
              intro iv hiv
              rw [List.mem_map] at hiv
              rcases hiv with ⟨de, hde, rfl⟩
              have hd := hP.1.2 de hde
              simp only [isPureDimExpr, Bool.and_eq_true] at hd
              exact hd.1.1
            · cases hDir
      · cases hDir
    · split at h; · cases h
      rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
      simp only [stmtIsPureSeq, Bool.and_eq_true]
      exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ bodyB b' hP.2 hb'⟩
  | aliasesA, shadowed, .makeBuffer sym base? es? dims body, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true]
    exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP.2 hb'⟩
  | aliasesA, shadowed, .cloneBuffer sym src body, s', hP, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP hb'
  | aliasesA, shadowed, .cropBuffer sym src bounds body, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true]
    exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP.2 hb'⟩
  | aliasesA, shadowed, .cropDim sym src dim bounds body, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true]
    exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP.2 hb'⟩
  | aliasesA, shadowed, .sliceBuffer sym src atCoords body, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true]
    exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP.2 hb'⟩
  | aliasesA, shadowed, .sliceDim sym src dim atCoord body, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true]
    exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP.2 hb'⟩
  | aliasesA, shadowed, .transpose sym src perm body, s', hP, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP hb'
  | aliasesA, shadowed, .letStmt lets body isCl isCo maxS, s', hP, h => by
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true]
    exact ⟨hP.1, tryAliasTarget_preserves_pureSeq symA storageA esA dimsA _ _ body b' hP.2 hb'⟩
  | _, _, .nop, _, _, h | _, _, .callStmt _ _ _ _ _, _, _, h | _, _, .copyStmt _ _ _ _ _ _, _, _, h
  | _, _, .block _, _, _, h | _, _, .loop _ _ _ _ _, _, _, h | _, _, .async _ _ _, _, _, h
  | _, _, .check _, _, _, h => by simp [tryAliasTarget] at h

theorem tryAliasTarget_preserves_copyDisj (symA : Var) (storageA : MemoryType) (esA : Expr)
    (dimsA : List DimExpr) :
    ∀ (aliasesA shadowed : List Var) (s s' : Stmt),
      CopyDstVarsDisjoint s →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      CopyDstVarsDisjoint s'
  | aliasesA, shadowed, .allocate symB storageB esB dimsB bodyB, s', hD, h => by
    unfold tryAliasTarget at h; dsimp only at h
    split at h
    · rename_i s0 hDir; simp only [Option.some.injEq] at h; subst h
      split at hDir
      · split at hDir
        · split at hDir; · simp only [Option.some.injEq] at hDir; subst s0; exact hD
          · cases hDir
        · split at hDir; · simp only [Option.some.injEq] at hDir; subst s0; exact hD
          · cases hDir
        · cases hDir
      · cases hDir
    · split at h; · cases h
      rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
      exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ bodyB b' hD hb'
  | aliasesA, shadowed, .makeBuffer sym base? es? dims body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .cloneBuffer sym src body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .cropBuffer sym src bounds body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .cropDim sym src dim bounds body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .sliceBuffer sym src atCoords body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .sliceDim sym src dim atCoord body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .transpose sym src perm body, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | aliasesA, shadowed, .letStmt lets body isCl isCo maxS, s', hD, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_copyDisj symA storageA esA dimsA _ _ body b' hD hb'
  | _, _, .nop, _, _, h | _, _, .callStmt _ _ _ _ _, _, _, h | _, _, .copyStmt _ _ _ _ _ _, _, _, h
  | _, _, .block _, _, _, h | _, _, .loop _ _ _ _ _, _, _, h | _, _, .async _ _ _, _, _, h
  | _, _, .check _, _, _, h => by simp [tryAliasTarget] at h

theorem tryAliasTarget_preserves_allCalls (spec : PipelineSpec)
    (symA : Var) (storageA : MemoryType) (esA : Expr) (dimsA : List DimExpr) :
    ∀ (aliasesA shadowed : List Var) (s s' : Stmt),
      AllCallsInSpec spec s →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      AllCallsInSpec spec s'
  | aliasesA, shadowed, .allocate symB storageB esB dimsB bodyB, s', hC, h => by
    unfold tryAliasTarget at h; dsimp only at h
    split at h
    · rename_i s0 hDir; simp only [Option.some.injEq] at h; subst h
      split at hDir
      · split at hDir
        · split at hDir; · simp only [Option.some.injEq] at hDir; subst s0; exact hC
          · cases hDir
        · split at hDir; · simp only [Option.some.injEq] at hDir; subst s0; exact hC
          · cases hDir
        · cases hDir
      · cases hDir
    · split at h; · cases h
      rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
      exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ bodyB b' hC hb'
  | aliasesA, shadowed, .makeBuffer sym base? es? dims body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .cloneBuffer sym src body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .cropBuffer sym src bounds body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .cropDim sym src dim bounds body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .sliceBuffer sym src atCoords body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .sliceDim sym src dim atCoord body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .transpose sym src perm body, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | aliasesA, shadowed, .letStmt lets body isCl isCo maxS, s', hC, h => by
    unfold tryAliasTarget at h; split at h; · cases h
    rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    exact tryAliasTarget_preserves_allCalls spec symA storageA esA dimsA _ _ body b' hC hb'
  | _, _, .nop, _, _, h | _, _, .callStmt _ _ _ _ _, _, _, h | _, _, .copyStmt _ _ _ _ _ _, _, _, h
  | _, _, .block _, _, _, h | _, _, .loop _ _ _ _ _, _, _, h | _, _, .async _ _ _, _, _, h
  | _, _, .check _, _, _, h => by simp [tryAliasTarget] at h

mutual

theorem aliasInPlaceStep_preserves (spec : PipelineSpec) :
    ∀ (s s' : Stmt),
      aliasInPlaceStep s = some s' →
      stmtMaxVarId s' ≤ stmtMaxVarId s ∧
      (stmtIsPureSeq s = true → stmtIsPureSeq s' = true) ∧
      (CopyDstVarsDisjoint s → CopyDstVarsDisjoint s') ∧
      (AllCallsInSpec spec s → AllCallsInSpec spec s')
  | .allocate sym storage es dims body, s', h => by
    unfold aliasInPlaceStep at h
    have hFoldGe : ∀ (ds : List DimExpr) (m : Nat), m ≤ ds.foldl (fun acc de => max acc (dimExprMaxVarId de)) m := by
      intro ds; induction ds with | nil => intro _; exact Nat.le_refl _ | cons _ _ ih => intro m; exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
    have hSymLe := hFoldGe dims (max sym.id (exprMaxVarId es))
    cases hT : tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' =>
      simp only [hT, Option.some.injEq] at h; subst h
      refine ⟨?_, fun hP => ?_, fun hD => ?_, fun hC => ?_⟩
      · have hM := tryAliasTarget_stmtMaxVarId_le sym storage es dims [sym] [sym] body body' hT
        unfold stmtMaxVarId; dsimp only; omega
      · simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢
        exact ⟨hP.1, tryAliasTarget_preserves_pureSeq sym storage es dims [sym] [sym] body body' hP.2 hT⟩
      · exact tryAliasTarget_preserves_copyDisj sym storage es dims [sym] [sym] body body' hD hT
      · exact tryAliasTarget_preserves_allCalls spec sym storage es dims [sym] [sym] body body' hC hT
    | none =>
      simp only [hT, Option.map_eq_some_iff] at h
      rcases h with ⟨body', hb', rfl⟩
      have ih := aliasInPlaceStep_preserves spec body body' hb'
      refine ⟨by unfold stmtMaxVarId; dsimp only; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
      simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢
      exact ⟨hP.1, ih.2.1 hP.2⟩
  | .letStmt lets body isCl isCo maxS, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; dsimp only; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .block stmts, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨ss', hss', rfl⟩
    exact aliasInPlaceStepList_preserves spec stmts ss' hss'
  | .loop sym mw bounds step? body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; dsimp only; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .makeBuffer sym base? es? dims body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; dsimp only; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .cloneBuffer sym src body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    exact ⟨by unfold stmtMaxVarId; omega, ih.2.1, ih.2.2.1, ih.2.2.2⟩
  | .cropBuffer sym src bounds body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .cropDim sym src dim bounds body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .sliceBuffer sym src atCoords body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; dsimp only; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .sliceDim sym src dim atCoord body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    refine ⟨by unfold stmtMaxVarId; omega, fun hP => ?_, ih.2.2.1, ih.2.2.2⟩
    simp only [stmtIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩
  | .transpose sym src perm body, s', h => by
    unfold aliasInPlaceStep at h; rw [Option.map_eq_some_iff] at h; rcases h with ⟨b', hb', rfl⟩
    have ih := aliasInPlaceStep_preserves spec body b' hb'
    exact ⟨by unfold stmtMaxVarId; omega, ih.2.1, ih.2.2.1, ih.2.2.2⟩
  | .nop, _, h | .callStmt _ _ _ _ _, _, h | .copyStmt _ _ _ _ _ _, _, h
  | .async _ _ _, _, h | .check _, _, h => by simp [aliasInPlaceStep] at h

theorem aliasInPlaceStepList_preserves (spec : PipelineSpec) :
    ∀ (ss ss' : List Stmt),
      aliasInPlaceStepList ss = some ss' →
      stmtListMaxVarId ss' ≤ stmtListMaxVarId ss ∧
      (stmtListIsPureSeq ss = true → stmtListIsPureSeq ss' = true) ∧
      (CopyDstVarsDisjointList ss → CopyDstVarsDisjointList ss') ∧
      (AllCallsInSpecList spec ss → AllCallsInSpecList spec ss')
  | [], _, h => by simp [aliasInPlaceStepList] at h
  | s :: rest, ss', h => by
    unfold aliasInPlaceStepList at h
    cases hs : aliasInPlaceStep s with
    | some s' =>
      simp only [hs, Option.some.injEq] at h; subst h
      have ih := aliasInPlaceStep_preserves spec s s' hs
      refine ⟨by unfold stmtListMaxVarId; omega, fun hP => ?_, fun hD => ⟨ih.2.2.1 hD.1, hD.2⟩,
              fun hC => ⟨ih.2.2.2 hC.1, hC.2⟩⟩
      simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨ih.2.1 hP.1, hP.2⟩
    | none =>
      simp only [hs, Option.map_eq_some_iff] at h
      rcases h with ⟨rest', hr', rfl⟩
      have ih := aliasInPlaceStepList_preserves spec rest rest' hr'
      refine ⟨by unfold stmtListMaxVarId; omega, fun hP => ?_, fun hD => ⟨hD.1, ih.2.2.1 hD.2⟩,
              fun hC => ⟨hC.1, ih.2.2.2 hC.2⟩⟩
      simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP ⊢; exact ⟨hP.1, ih.2.1 hP.2⟩

end

theorem aliasInPlaceLoop_preserves (spec : PipelineSpec) :
    ∀ (fuel : Nat) (s : Stmt),
      stmtMaxVarId (aliasInPlaceLoop fuel s) ≤ stmtMaxVarId s ∧
      (stmtIsPureSeq s = true → stmtIsPureSeq (aliasInPlaceLoop fuel s) = true) ∧
      (CopyDstVarsDisjoint s → CopyDstVarsDisjoint (aliasInPlaceLoop fuel s)) ∧
      (AllCallsInSpec spec s → AllCallsInSpec spec (aliasInPlaceLoop fuel s))
  | 0, _ => ⟨Nat.le_refl _, id, id, id⟩
  | fuel + 1, s => by
    unfold aliasInPlaceLoop
    cases hs : aliasInPlaceStep s with
    | none => exact ⟨Nat.le_refl _, id, id, id⟩
    | some s' =>
      have h1 := aliasInPlaceStep_preserves spec s s' hs
      have h2 := aliasInPlaceLoop_preserves spec fuel s'
      exact ⟨Nat.le_trans h2.1 h1.1, fun hP => h2.2.1 (h1.2.1 hP),
             fun hD => h2.2.2.1 (h1.2.2.1 hD), fun hC => h2.2.2.2 (h1.2.2.2 hC)⟩

def dummyPipelineSpec : PipelineSpec :=
  { args := [], inputs := [], outputs := [], buffers := [], funcs := [], lets := [], loops := {} }

theorem aliasInPlace_stmtMaxVarId_le (s : Stmt) :
    stmtMaxVarId (aliasInPlace s) ≤ stmtMaxVarId s := by
  unfold aliasInPlace
  split
  · exact (aliasInPlaceLoop_preserves dummyPipelineSpec (countAllocates s) s).1
  · exact Nat.le_refl _

theorem aliasInPlace_preserves_copyDisj {s : Stmt} (h : CopyDstVarsDisjoint s) :
    CopyDstVarsDisjoint (aliasInPlace s) := by
  unfold aliasInPlace
  split
  · exact (aliasInPlaceLoop_preserves dummyPipelineSpec (countAllocates s) s).2.2.1 h
  · exact h

theorem dropTrailingBroadcasts_of_all_nonzero {ds : List DimVal}
    (h : ∀ d ∈ ds, d.stride ≠ 0) : dropTrailingBroadcasts ds = ds := by
  unfold dropTrailingBroadcasts
  cases hRev : ds.reverse with
  | nil => simp [List.reverse_eq_nil_iff.mp hRev]
  | cons last rest =>
    have hMem : last ∈ ds := List.mem_reverse.mp (by rw [hRev]; exact List.mem_cons_self)
    have hNe : last.stride ≠ 0 := h last hMem
    have hNotBc : last.isBroadcast = false := by
      unfold DimVal.isBroadcast; simp [beq_false_of_ne hNe]
    simp only [List.dropWhile_cons, hNotBc, Bool.false_eq_true, ↓reduceIte]
    rw [← hRev, List.reverse_reverse]

end Slinky.Builder
